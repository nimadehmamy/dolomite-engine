#!/bin/bash
# Generate a WSD cosine-cooldown config for a saved milestone checkpoint and submit cooldown_and_eval.sbatch.
# Safe to call BOTH from the training process's milestone hook (LT_ON_MILESTONE_CMD) AND from the login-node watchdog!
#
# Idempotent:
#   - Skips if <cd_save_path>/unsharded_step*/harness_results*.json already exists.
#   - Skips if SLURM job cd_<arm>_<tag> is already R/PD/CG (ignores DependencyNeverSatisfied).
#   - Scales gradient_accumulation_steps automatically so 1-GPU (or 4-GPU) cooldown matches the exact
#     global batch size of the 8-GPU main run, loading model + AdamW optimizer states via world-size-agnostic DCP!
#
# Usage:
#   launch_cooldown_and_eval.sh <main_config.yml> <milestone_dir> <step> <tag> [options]
#   launch_cooldown_and_eval.sh <main_config.yml> [options] --from-hook <milestone_dir> <step> <tok_b>
#
# Options:
#   --cd-gpus <1|2|4|8>       GPUs for cooldown+eval job (default: 1)
#   --main-gpus <N>           Main training job GPU count for GA scaling (default: 8)
#   --cd-tokens-b <float>     Cooldown length in cl100k-equivalent B tokens (default: 6.0)
#   --partition <part>        SLURM partition (default: gpu-mid)
#   --qos <qos>               SLURM QoS (default: slurm_grp_ebm_medium)
#   --walltime <HH:MM:SS>     SLURM walltime (default: 24:00:00)
#   --dry-run                 Generate nothing & print sbatch command only

set -euo pipefail

MAIN_CONFIG=${1:?Usage: $0 <main_config.yml> <milestone_dir> <step> <tag> [options]}
shift

CD_GPUS=1
MAIN_GPUS=8
CD_TOKENS_B=6.0
PARTITION="gpu-mid"
QOS="slurm_grp_ebm_medium"
WALLTIME="24:00:00"
DRY_RUN=0
POSITIONAL=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --cd-gpus)      CD_GPUS="$2"; shift 2 ;;
        --main-gpus)    MAIN_GPUS="$2"; shift 2 ;;
        --cd-tokens-b)  CD_TOKENS_B="$2"; shift 2 ;;
        --partition)    PARTITION="$2"; shift 2 ;;
        --qos)          QOS="$2"; shift 2 ;;
        --walltime)     WALLTIME="$2"; shift 2 ;;
        --dry-run)      DRY_RUN=1; shift ;;
        --from-hook)    shift ;;
        *)              POSITIONAL+=("$1"); shift ;;
    esac
done

MILESTONE_DIR="${POSITIONAL[0]:?Missing milestone_dir}"
STEP="${POSITIONAL[1]:?Missing step}"
RAW_TAG="${POSITIONAL[2]:?Missing tag}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
SBATCH_SCRIPT="${SCRIPT_DIR}/cooldown_and_eval.sbatch"
MAIN_CONFIG=$(realpath "$MAIN_CONFIG")
MILESTONE_DIR=$(realpath "$MILESTONE_DIR")

# Compute clean cl100k-eq tag (e.g. 56B, 84B, 100B) from raw milestone tokens & bytes_per_token
read -r ARM MAIN_SAVE_PATH TAG CD_STEPS <<< "$(python3 - "$MAIN_CONFIG" "$RAW_TAG" "$CD_TOKENS_B" "$MAIN_GPUS" <<'PY'
import os, sys, yaml
cfg_path, raw_tag, cd_toks_b, main_gpus = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
cfg = yaml.safe_load(open(cfg_path))
arm = os.path.splitext(os.path.basename(cfg_path))[0]
save_path = cfg["save_args"]["save_path"]
bpt = float(cfg["model_args"]["pretrained_config"].get("bytes_per_token", 4.4105))
BPT_CL100K = 4.4105

# Convert raw token tag (e.g. "82.06" compact4k pcs or "246.99" bytes) -> cl100k-eq integer B tag (56B/84B/100B)
try:
    raw_val = float(raw_tag.rstrip("Bb"))
    cl100k_eq = raw_val * bpt / BPT_CL100K
    # Snap within 1.5B of canonical milestones 28/56/84/100 for clean names
    snapped = cl100k_eq
    for canon in (28, 56, 84, 100):
        if abs(cl100k_eq - canon) <= 1.5:
            snapped = canon
            break
    tag = f"{int(round(snapped))}B"
except ValueError:
    tag = raw_tag

seq_len = int(cfg["datasets"][0]["class_args"]["sequence_length"])
mbs = int(cfg["training_parameters"]["micro_batch_size"])
ga = int(cfg["training_parameters"]["gradient_accumulation_steps"])
tps_global = main_gpus * mbs * ga * seq_len
target_cd_bytes = cd_toks_b * 1e9 * BPT_CL100K
cd_steps = max(100, int(round(target_cd_bytes / (tps_global * bpt))))
print(arm, save_path, tag, cd_steps)
PY
)"

CD_ARM="${ARM}_cd${TAG}"
CD_SAVE_PATH="${MAIN_SAVE_PATH}/cooldowns/${CD_ARM}"
JOB_NAME="cd_${CD_ARM}"

# 1) Already completed + evaluated?
if ls "${CD_SAVE_PATH}"/unsharded_step*/harness_results*.json >/dev/null 2>&1; then
    echo "[SKIP DONE] ${CD_ARM}: eval results already present under ${CD_SAVE_PATH}"
    exit 0
fi

# 2) Already active in squeue (excluding DependencyNeverSatisfied)?
if command -v squeue >/dev/null 2>&1; then
    EXISTING=$(squeue -u "$USER" -h -o "%i %j %t %R" 2>/dev/null | awk -v n="$JOB_NAME" '$2==n && $4 !~ /DependencyNeverSatisfied/ {print $1"("$3")"; exit}' || true)
    if [[ -n "$EXISTING" ]]; then
        echo "[SKIP ACTIVE] ${JOB_NAME} already in squeue: ${EXISTING}"
        exit 0
    fi
fi

CPUS=$((CD_GPUS * 16))
[[ "$CPUS" -gt 64 ]] && CPUS=64
MEM=$((CD_GPUS * 80))G
[[ "$CD_GPUS" -ge 8 ]] && MEM="400G"

EXTRA_ARGS=()
if [[ -n "$QOS" ]]; then
    EXTRA_ARGS+=(--qos="$QOS")
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[DRY-RUN] ${CD_ARM} (from ${MILESTONE_DIR}, step=${STEP}, cd_steps=${CD_STEPS}, gpus=${CD_GPUS}, part=${PARTITION}${QOS:+, qos=$QOS})"
    echo "[DRY-RUN] sbatch --account=slurm_grp_ebm --partition=${PARTITION} --job-name=${JOB_NAME} --nodes=1 --gres=gpu:${CD_GPUS} --cpus-per-task=${CPUS} --mem=${MEM} --time=${WALLTIME} ${EXTRA_ARGS[*]:-} ${SBATCH_SCRIPT} ${CD_SAVE_PATH}/cooldown_config.yml"
    exit 0
fi

# 3) Prepare seed symlink + self-contained WSD cosine cooldown YAML
mkdir -p "${CD_SAVE_PATH}/_seed_ckpt" "${HOME}/slurm_logs"
ln -sfn "${MILESTONE_DIR}" "${CD_SAVE_PATH}/_seed_ckpt/global_step${STEP}"

CD_CONFIG="${CD_SAVE_PATH}/cooldown_config.yml"
python3 - "$MAIN_CONFIG" "$CD_CONFIG" "$CD_SAVE_PATH" "$CD_ARM" "$STEP" "$CD_STEPS" "$MAIN_GPUS" "$CD_GPUS" "$TAG" <<'PY'
import hashlib, sys, yaml

(
    main_cfg_path,
    cd_cfg_path,
    cd_save_path,
    cd_arm,
    step_str,
    cd_steps_str,
    main_gpus_str,
    cd_gpus_str,
    tag,
) = sys.argv[1:]

step = int(step_str)
cd_steps = int(cd_steps_str)
main_gpus = int(main_gpus_str)
cd_gpus = int(cd_gpus_str)

cfg = yaml.safe_load(open(main_cfg_path))
mbs = int(cfg["training_parameters"]["micro_batch_size"])
ga_main = int(cfg["training_parameters"]["gradient_accumulation_steps"])
total_ga_prod = ga_main * main_gpus
assert total_ga_prod % cd_gpus == 0, f"Cannot exact-scale ga={ga_main} from {main_gpus} -> {cd_gpus} GPUs"
ga_cd = total_ga_prod // cd_gpus

# Distinct data cache path per cooldown job to avoid concurrent Megatron cache races
for ds in cfg.get("datasets", []):
    cargs = ds.get("class_args", {})
    if "data_cache_path" in cargs:
        cargs["data_cache_path"] = f"{cargs['data_cache_path']}_cd{tag}"

# Deterministic fresh seed per milestone tag so cooldown reads fresh data rather than step-0 slice
seed = 42000 + (int(hashlib.md5(f"{cd_arm}:{step}".encode()).hexdigest()[:6], 16) % 9000)
cfg["random_args"] = {"seed": seed}

cfg["save_args"] = {
    "save_path": cd_save_path,
    "save_interval": min(1000, max(250, cd_steps // 4)),
    "max_to_keep": 1,
    "token_milestones_b": None,
}
cfg["load_args"] = {
    "load_path": f"{cd_save_path}/_seed_ckpt",
    "iteration": step,
    "load_optimizer": True,
    "load_lr_scheduler": False,
    "resume_learning_rate": False,
    "load_rng_state": False,
    "load_dataloader_state": False,
    "load_experiments_tracker_state": False,
    "load_starting_iteration": False,
}
if isinstance(cfg.get("logging_args"), dict) and isinstance(cfg["logging_args"].get("wandb_args"), dict):
    cfg["logging_args"]["wandb_args"]["name"] = cd_arm
cfg["training_parameters"]["num_training_steps"] = cd_steps
cfg["training_parameters"]["gradient_accumulation_steps"] = ga_cd
cfg["training_parameters"]["eval_interval"] = max(500, cd_steps // 4)
cfg["lr_scheduler_args"] = {
    "lr_decay_style": "cosine",
    "lr_decay_factor": 0.1,
    "num_warmup_steps": 0,
    "num_constant_steps": 0,
    "num_decay_steps": cd_steps,
}

with open(cd_cfg_path, "w") as f:
    f.write(f"# Auto-generated WSD cosine cooldown for {cd_arm} from step {step} ({cd_gpus} GPUs, mbs={mbs}, ga={ga_cd}, steps={cd_steps})\n")
    yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False)
print(f"Wrote {cd_cfg_path} (cd_gpus={cd_gpus}, mbs={mbs}, ga={ga_cd}, steps={cd_steps}, seed={seed})")
PY

if ! command -v sbatch >/dev/null 2>&1; then
    echo "[DEFERRED] sbatch not available on $(hostname); cooldown_config.yml prepared for login-node watchdog!"
    exit 0
fi

echo "Submitting ${JOB_NAME}: gpus=${CD_GPUS}, cpus=${CPUS}, mem=${MEM}, time=${WALLTIME}, partition=${PARTITION} ${QOS:+(qos=$QOS)}"
sbatch \
    --account=slurm_grp_ebm \
    --partition="$PARTITION" \
    --job-name="$JOB_NAME" \
    --nodes=1 \
    --gres="gpu:${CD_GPUS}" \
    --cpus-per-task="$CPUS" \
    --mem="$MEM" \
    --time="$WALLTIME" \
    --output="${HOME}/slurm_logs/%x_%j.out" \
    --error="${HOME}/slurm_logs/%x_%j.err" \
    "${EXTRA_ARGS[@]}" \
    "$SBATCH_SCRIPT" "$CD_CONFIG"
