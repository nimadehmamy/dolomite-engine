#!/bin/bash
#SBATCH --account=slurm_grp_ebm
#SBATCH --partition=gpu-mid
#SBATCH --job-name=lt-cd-eval
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/u/ndehmamy/slurm_logs/%x_%j.out
#SBATCH --error=/u/ndehmamy/slurm_logs/%x_%j.err
#
# Self-contained parallel WSD Cosine Cooldown + Full Evaluation job (works on 1, 2, 4, or 8 GPUs!).
# Loads model weights + AdamW optimizer states from a pre-cooldown milestone via world-size-agnostic
# PyTorch DCP, runs a cosine decay (1.0 -> 0.1x peak LR), auto-resumes cleanly if preempted mid-cooldown,
# and immediately runs full unshard + Shared BPB + Avg11 + MMLU + GSM8K + WT-PPL eval into W&B!
#
# Usage: sbatch cooldown_and_eval.sbatch <cooldown_config.yml>

set -euo pipefail
unset TMPDIR TEMP TMP

CD_CONFIG=${1:?Usage: sbatch cooldown_and_eval.sbatch <cooldown_config.yml>}

REPO="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-/proj/dmfexp/nima/Code/dolomite-engine}}"
if [[ ! -d "${REPO}/lm_engine" ]]; then
    REPO="/proj/dmfexp/nima/Code/dolomite-engine"
fi
cd "$REPO"
CD_CONFIG=$(realpath "$CD_CONFIG")

if [[ -n "${ENV_ACTIVATE:-}" ]]; then
    source "$ENV_ACTIVATE"
elif [[ -f "${DOLOMITE_VENV:-/proj/dmfexp/nima/Code/nanoGPT-og/.venv}/bin/activate" ]]; then
    source "${DOLOMITE_VENV:-/proj/dmfexp/nima/Code/nanoGPT-og/.venv}/bin/activate"
fi

export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="/tmp/inductor_cd_${SLURM_JOB_ID:-local}"
export TRITON_CACHE_DIR="/tmp/triton_cd_${SLURM_JOB_ID:-local}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
# Never fire nested milestone hooks from inside a cooldown run
unset LT_ON_MILESTONE_CMD || true

GPUS_PER_NODE=$(nvidia-smi -L | wc -l)
CD_SAVE_PATH=$(awk '/save_path:/ {print $2; exit}' "$CD_CONFIG" | tr -d '"'\''')
TARGET_STEPS=$(awk '/num_training_steps:/ {print $2; exit}' "$CD_CONFIG")

# Check current cooldown progress (supports clean auto-resume if preempted mid-cooldown!)
CUR_STEP=0
if [[ -f "${CD_SAVE_PATH}/latest_checkpointed_iteration.json" ]]; then
    CUR_STEP=$(python -c "import json; print(int(json.load(open('${CD_SAVE_PATH}/latest_checkpointed_iteration.json'))['latest_checkpointed_iteration']))" 2>/dev/null || echo 0)
fi

echo "============================================================"
echo "Cooldown+Eval : ${SLURM_JOB_NAME:-local} (ID=${SLURM_JOB_ID:-0}, partition=${SLURM_JOB_PARTITION:-local})"
echo "Host          : $(hostname) (${GPUS_PER_NODE} GPUs)"
echo "Config        : ${CD_CONFIG}"
echo "SavePath      : ${CD_SAVE_PATH} (cur_step=${CUR_STEP}/${TARGET_STEPS})"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
echo "============================================================"

if [[ "$CUR_STEP" -lt "$TARGET_STEPS" ]]; then
    RUN_CONFIG="$CD_CONFIG"
    if [[ "$CUR_STEP" -gt 0 ]]; then
        # Mid-cooldown resume: switch load_args to reload full cooldown state from CD_SAVE_PATH
        RUN_CONFIG="${CD_SAVE_PATH}/_runtime_resume_${SLURM_JOB_ID:-$$}.yml"
        python - "$CD_CONFIG" "$RUN_CONFIG" "$CD_SAVE_PATH" <<'PY'
import sys, yaml
src, dst, save_path = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = yaml.safe_load(open(src))
cfg["load_args"] = {
    "load_path": save_path,
    "load_optimizer": True,
    "load_lr_scheduler": True,
    "resume_learning_rate": True,
    "load_rng_state": True,
    "load_dataloader_state": True,
    "load_experiments_tracker_state": True,
    "load_starting_iteration": True,
}
with open(dst, "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
print(f"RESUME COOLDOWN: wrote {dst} reloading full cooldown state from {save_path}")
PY
    fi

    torchrun \
        --standalone \
        --nnodes=1 \
        --nproc_per_node="${GPUS_PER_NODE}" \
        -m lm_engine.pretrain \
        --config "${RUN_CONFIG}"

    CUR_STEP=$(python -c "import json; print(int(json.load(open('${CD_SAVE_PATH}/latest_checkpointed_iteration.json'))['latest_checkpointed_iteration']))" 2>/dev/null || echo 0)
fi

if [[ "$CUR_STEP" -lt "$TARGET_STEPS" ]]; then
    echo "ERROR: cooldown ended early at step ${CUR_STEP}/${TARGET_STEPS}; skipping eval." >&2
    exit 1
fi

echo "=== Cooldown reached ${CUR_STEP}/${TARGET_STEPS} -> starting full evaluation on GPU 0 ==="
CUDA_VISIBLE_DEVICES=0 bash "${REPO}/experiments/learned-tokenizer/scripts/eval_learned_tokenizer.sbatch" \
    "${CD_SAVE_PATH}" "${CUR_STEP}" 4
