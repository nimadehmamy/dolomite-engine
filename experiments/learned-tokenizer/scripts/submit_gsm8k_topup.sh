#!/bin/bash
# Submit fast 1-GPU KV-cached GSM8K + GSM8K-CoT top-up job(s) (~10-15 min per arm).
#
# Modes:
#   1) Auto-find EVERY completed unsharded checkpoint under $CKPT_ROOT that has Avg11
#      but is missing `gsm8k_cot` (and not already queued):
#        experiments/learned-tokenizer/scripts/submit_gsm8k_topup.sh --all-missing [partition=gpu-mid] [qos=""] [batch_size=8]
#        experiments/learned-tokenizer/scripts/submit_gsm8k_topup.sh --dry-run --all-missing gpu-mid burst
#
#   2) Submit for a specific checkpoint (optionally overriding max_gen_toks and gpus, e.g. 1024 bytes on 8x gpu-high!):
#        experiments/learned-tokenizer/scripts/submit_gsm8k_topup.sh <save_path> [step=latest] [partition=gpu-low] [qos=burst] [batch_size=8] [max_gen_toks=256] [gpus=1]

set -euo pipefail

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=1
    shift
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SBATCH_SCRIPT="${SCRIPT_DIR}/eval_gsm8k_topup.sbatch"
CKPT_ROOT="${CKPT_ROOT:-/proj/dmfexp/nima/checkpoints/learned_tokenizer_32B}"
mkdir -p "${HOME}/slurm_logs"

submit_one() {
    local save_path="$1"
    local step="${2:-latest}"
    local partition="${3:-gpu-low}"
    local qos="${4-}"
    local batch_size="${5:-8}"
    local max_gen_toks="${6:-256}"
    local gpus="${7:-1}"
    if [[ "$#" -lt 4 && "$partition" == "gpu-low" ]]; then
        qos="burst"
    fi
    local arm
    arm=$(basename "$save_path")
    local job_name="gsm_${arm}"
    local walltime="01:30:00"
    local mem="64G"
    local cpus=16
    if [[ "$max_gen_toks" != "256" ]]; then
        job_name="gsm${max_gen_toks}_${arm}"
        walltime="02:30:00"
    fi
    if [[ "$gpus" -gt 1 ]]; then
        mem="256G"
        cpus=$((gpus * 8))
        walltime="01:00:00"
    fi

    local extra_args=()
    if [[ -n "$qos" ]]; then
        extra_args+=(--qos="$qos")
    fi

    if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "[DRY-RUN] sbatch --account=slurm_grp_ebm --partition=${partition} --job-name=${job_name} --gres=gpu:${gpus} --cpus-per-task=${cpus} --mem=${mem} --time=${walltime} ${extra_args[*]:-} ${SBATCH_SCRIPT} ${save_path} ${step} ${batch_size} ${max_gen_toks} ${gpus}"
        return 0
    fi

    echo "Submitting GSM8K top-up ${job_name} (step=${step}, gpus=${gpus}, partition=${partition}${qos:+, qos=${qos}}, bs=${batch_size}, max_gen_toks=${max_gen_toks})"
    sbatch \
        --account=slurm_grp_ebm \
        --partition="$partition" \
        --job-name="$job_name" \
        --nodes=1 \
        --gres="gpu:${gpus}" \
        --cpus-per-task="$cpus" \
        --mem="$mem" \
        --time="$walltime" \
        --output="${HOME}/slurm_logs/%x_%j.out" \
        --error="${HOME}/slurm_logs/%x_%j.err" \
        "${extra_args[@]}" \
        "$SBATCH_SCRIPT" "$save_path" "$step" "$batch_size" "$max_gen_toks" "$gpus"
}

if [[ "${1:-}" == "--all-missing" ]]; then
    shift
    PARTITION="${1:-gpu-mid}"
    QOS="${2:-}"
    BATCH_SIZE="${3:-8}"
    REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
    FOUND=0

    for arm_dir in "${CKPT_ROOT}"/lt_400M_*; do
        [[ -d "$arm_dir" ]] || continue
        arm=$(basename "$arm_dir")
        # Pick highest unsharded_step* directory
        latest_unsh=$(ls -d "${arm_dir}"/unsharded_step* 2>/dev/null | sort -V | tail -n 1 || true)
        [[ -n "$latest_unsh" ]] || continue
        step="${latest_unsh##*unsharded_step}"

        # Check if gsm8k_cot is already present in unsharded or mirrored results
        has_gsm=$(python3 - "$latest_unsh" "${REPO_ROOT}/experiments/learned-tokenizer/results/${arm}/step${step}" <<'PY'
import glob, json, sys
for d in sys.argv[1:]:
    for f in sorted(glob.glob(f"{d}/harness_results*.json")):
        try:
            res = json.load(open(f)).get("results", {})
            if "gsm8k_cot" in res and "gsm8k" in res:
                print("YES")
                sys.exit(0)
        except Exception:
            pass
print("NO")
PY
)
        if [[ "$has_gsm" == "YES" ]]; then
            echo "  SKIP ${arm} step=${step}: already has gsm8k + gsm8k_cot"
            continue
        fi
        # Check if harness_results exists at all (either unsharded or mirrored); if not, user should run full eval
        has_any=$(python3 - "$latest_unsh" "${REPO_ROOT}/experiments/learned-tokenizer/results/${arm}/step${step}" <<'PY'
import glob, sys
for d in sys.argv[1:]:
    if glob.glob(f"{d}/harness_results*.json"):
        print("YES")
        sys.exit(0)
print("NO")
PY
)
        if [[ "$has_any" != "YES" ]]; then
            echo "  SKIP ${arm} step=${step}: no base Avg11 yet (use submit_eval_learned_tokenizer.sh for full 15-task eval)"
            continue
        fi
        if squeue -u "$USER" -h -o "%j" 2>/dev/null | grep -qx "gsm_${arm}"; then
            echo "  SKIP ${arm}: gsm_${arm} already in queue"
            continue
        fi
        submit_one "$arm_dir" "$step" "$PARTITION" "$QOS" "$BATCH_SIZE"
        FOUND=$((FOUND + 1))
        [[ "$DRY_RUN" -eq 0 ]] && sleep 4
    done
    echo "Done (${FOUND} GSM8K top-up job(s) matched)."
    exit 0
fi

SAVE_PATH=${1:?Usage: $0 [--dry-run] --all-missing [partition] [qos] [bs]  OR  $0 <save_path> [step=latest] [partition=gpu-low] [qos=""] [bs=8] [max_gen_toks=256] [gpus=1]}
STEP=${2:-latest}
PARTITION=${3:-gpu-low}
if [[ "$#" -ge 4 ]]; then
    QOS="$4"
elif [[ "$PARTITION" == "gpu-low" ]]; then
    QOS="burst"
else
    QOS=""
fi
BATCH_SIZE=${5:-8}
MAX_GEN_TOKS=${6:-256}
GPUS=${7:-1}
submit_one "$SAVE_PATH" "$STEP" "$PARTITION" "$QOS" "$BATCH_SIZE" "$MAX_GEN_TOKS" "$GPUS"
