#!/bin/bash
#SBATCH --account=slurm_grp_ebm
#SBATCH --partition=gpu-mid
#SBATCH --job-name=lt-400m
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=400G
#SBATCH --time=48:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/u/ndehmamy/slurm_logs/%x_%j.out
#SBATCH --error=/u/ndehmamy/slurm_logs/%x_%j.err
#
# BlueVela SLURM launch script for Learned-Tokenizer 400M runs (1-32x H100/H200).
# Preferred entry point: experiments/learned-tokenizer/scripts/submit_learned_tokenizer.sh

set -euo pipefail
unset TMPDIR TEMP TMP

CONFIG=${1:?Usage: sbatch experiments/learned-tokenizer/scripts/pretrain_learned_tokenizer.sbatch <config.yml>}

# Locate repo root safely (SLURM copies the script to /var/spool/slurmd, so never use $0)
REPO="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-/proj/dmfexp/nima/Code/dolomite-engine}}"
if [[ ! -d "${REPO}/lm_engine" ]]; then
    REPO="/proj/dmfexp/nima/Code/dolomite-engine"
fi
cd "$REPO"
CONFIG=$(realpath "$CONFIG")

# Activate Python environment (matches dolomite-engine/experiments/paths.sh)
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

# Per-job local caches to avoid shared-FS Triton/Inductor lock contention across concurrent arms
export TORCHINDUCTOR_CACHE_DIR="/tmp/inductor_${SLURM_JOB_ID:-local}"
export TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID:-local}"
export TRITON_PRINT_AUTOTUNING=1
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

# Battle-tested BlueVela NCCL / fabric settings (from experiments/boltzmann-moe/scripts/bsub/submit_train.sh)
export NCCL_NVLS_ENABLE=0
export NCCL_SOCKET_IFNAME="ib,bond"
export NCCL_IB_CUDA_SUPPORT=1
export NCCL_IB_TIMEOUT=22
export NCCL_IB_RETRY_CNT=13
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_TIMEOUT_WAIT_SEC=600
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=600

NNODES=${SLURM_NNODES:-1}
GPUS_PER_NODE=$(nvidia-smi -L | wc -l)
MASTER_ADDR=$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)
MASTER_PORT=$((25000 + (${SLURM_JOB_ID:-1000} % 10000)))

# Multi-node InfiniBand HCA hygiene: restrict to majority-SM-lid compute rails
if [[ "$NNODES" -gt 1 ]]; then
    if [[ "${FORCE_TCP:-0}" = "1" ]] || [[ "${ALLOW_IB:-1}" = "0" ]]; then
        echo "  NCCL: TCP fallback requested (FORCE_TCP=1 / ALLOW_IB=0)."
        export NCCL_IB_DISABLE=1
    else
        unset NCCL_IB_DISABLE
        if command -v ibstat >/dev/null 2>&1; then
            _maj=$(for d in $(ibstat -l 2>/dev/null); do ibstat "$d" 2>/dev/null | grep -m1 'SM lid:' | awk '{print $3}'; done | sort | uniq -c | sort -rn | head -1 | awk '{print $2}')
            _hcas=$(for d in $(ibstat -l 2>/dev/null); do _s=$(ibstat "$d" 2>/dev/null | grep -m1 'SM lid:' | awk '{print $3}'); [[ "$_s" = "$_maj" ]] && printf '%s,' "$d"; done | sed 's/,$//')
            if [[ -n "$_hcas" ]]; then
                export NCCL_IB_HCA="$_hcas"
                echo "  NCCL_IB_HCA=${NCCL_IB_HCA} (majority IB subnet, SM lid ${_maj})"
            fi
        fi
    fi
fi

# Belt-and-suspenders runtime auto-resume for --requeue if YAML lacks load_args,
# plus optional AUTO_SCALE_GA=1 so running an 8-GPU YAML on 4/2/1 GPUs keeps exact 32B budget & batch size!
SAVE_PATH=$(awk '/save_path:/ {print $2; exit}' "$CONFIG" | tr -d '"'\''')
RUN_CONFIG="$CONFIG"
TOTAL_GPUS=$((NNODES * GPUS_PER_NODE))
if [[ "${AUTO_SCALE_GA:-0}" == "1" ]] && [[ "$TOTAL_GPUS" -gt 0 ]] && [[ "$TOTAL_GPUS" -ne 8 ]]; then
    mkdir -p "${SAVE_PATH:-/tmp}"
    SCALED_CFG="${SAVE_PATH:-/tmp}/runtime_ga_${TOTAL_GPUS}gpu_${SLURM_JOB_ID:-$$}.yml"
    python - "$RUN_CONFIG" "$SCALED_CFG" "$TOTAL_GPUS" <<'PY'
import sys, yaml
src, dst, ngpu = sys.argv[1], sys.argv[2], int(sys.argv[3])
cfg = yaml.safe_load(open(src))
old_ga = int(cfg["training_parameters"]["gradient_accumulation_steps"])
num = old_ga * 8
assert num % ngpu == 0, f"Cannot exact-scale 8-GPU GA={old_ga} to {ngpu} GPUs"
new_ga = num // ngpu
cfg["training_parameters"]["gradient_accumulation_steps"] = new_ga
with open(dst, "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
print(f"AUTO_SCALE_GA: scaled gradient_accumulation_steps {old_ga} -> {new_ga} for {ngpu} GPUs (preserves exact token budget)")
PY
    RUN_CONFIG="$SCALED_CFG"
fi
if [[ "${AUTO_COOLDOWN_ON_MILESTONE:-0}" == "1" ]]; then
    CD_GPUS="${COOLDOWN_GPUS:-1}"
    CD_TOKS_B="${COOLDOWN_TOKENS_B:-6.0}"
    CD_PART="${COOLDOWN_PARTITION:-gpu-mid}"
    CD_QOS="${COOLDOWN_QOS:-slurm_grp_ebm_medium}"
    export LT_ON_MILESTONE_CMD="bash ${REPO}/experiments/learned-tokenizer/scripts/launch_cooldown_and_eval.sh ${CONFIG} --cd-gpus ${CD_GPUS} --cd-tokens-b ${CD_TOKS_B} --partition ${CD_PART} --qos ${CD_QOS} --from-hook"
    echo "MILESTONE HOOK ENABLED: ${LT_ON_MILESTONE_CMD}"
fi
if [[ -n "$SAVE_PATH" ]] && [[ -f "${SAVE_PATH}/latest_checkpointed_iteration.json" ]]; then
    if grep -qE "^load_args:" "$RUN_CONFIG"; then
        echo "RESUME: config already specifies load_args; resuming from ${SAVE_PATH}"
    else
        RESUME_CFG="${SAVE_PATH}/runtime_resume_${SLURM_JOB_ID:-$$}.yml"
        cp "$RUN_CONFIG" "$RESUME_CFG"
        printf "\nload_args:\n  load_path: %s\n" "$SAVE_PATH" >> "$RESUME_CFG"
        RUN_CONFIG="$RESUME_CFG"
        echo "RESUME: injected load_path=${SAVE_PATH} into ${RUN_CONFIG}"
    fi
fi

export DOLOMITE_LAUNCH_CMD="sbatch --account=slurm_grp_ebm --partition=${SLURM_JOB_PARTITION:-gpu-mid} --nodes=${NNODES} --gres=gpu:${GPUS_PER_NODE} pretrain_learned_tokenizer.sbatch ${CONFIG}"

echo "============================================================"
echo "Job       : ${SLURM_JOB_NAME:-local} (ID=${SLURM_JOB_ID:-0}, partition=${SLURM_JOB_PARTITION:-local})"
echo "Host      : $(hostname)"
echo "Repo      : ${REPO}"
echo "Python    : $(which python) ($(python --version 2>&1))"
echo "Config    : ${RUN_CONFIG}"
echo "Nodes     : ${NNODES} x ${GPUS_PER_NODE} GPUs (MASTER=${MASTER_ADDR}:${MASTER_PORT})"
echo "Hostlist  : ${SLURM_JOB_NODELIST:-localhost}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
echo "============================================================"

if [[ "$NNODES" -eq 1 ]]; then
    torchrun \
        --standalone \
        --nnodes=1 \
        --nproc_per_node="${GPUS_PER_NODE}" \
        -m lm_engine.pretrain \
        --config "${RUN_CONFIG}"
else
    srun --kill-on-bad-exit=1 bash -c "
        mkdir -p '${TORCHINDUCTOR_CACHE_DIR}' '${TRITON_CACHE_DIR}'
        torchrun \
            --nnodes=${NNODES} \
            --nproc_per_node=${GPUS_PER_NODE} \
            --node_rank=\${SLURM_NODEID:-0} \
            --rdzv_id=${SLURM_JOB_ID:-101} \
            --rdzv_backend=c10d \
            --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT} \
            -m lm_engine.pretrain \
            --config ${RUN_CONFIG}
    "
fi
