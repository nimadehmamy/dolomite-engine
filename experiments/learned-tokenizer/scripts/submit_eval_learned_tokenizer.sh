#!/bin/bash
# Submit 1-GPU BlueVela SLURM evaluation job(s) (unshard + shared BPB + canonical Avg11 lm-eval).
#
# Modes:
#   1) Attach automatically to EVERY running/pending `lt_400M_*` training job via --dependency=afterok:
#        experiments/learned-tokenizer/scripts/submit_eval_learned_tokenizer.sh --attach-running [partition=gpu-mid] [qos=""]
#        experiments/learned-tokenizer/scripts/submit_eval_learned_tokenizer.sh --dry-run --attach-running gpu-mid
#
#   2) Submit for a specific save_path (optionally waiting on a training JobID):
#        experiments/learned-tokenizer/scripts/submit_eval_learned_tokenizer.sh <save_path> [step=latest] [partition=gpu-mid] [afterok_jobid=""] [qos=""]
#
# Examples:
#   # Queue 1-GPU evals to auto-fire after each currently running lt_400M_* job finishes:
#   experiments/learned-tokenizer/scripts/submit_eval_learned_tokenizer.sh --attach-running gpu-mid
#   # Or on burst / low-priority partition (replace <PARTITION> with your BlueVela burst partition name):
#   experiments/learned-tokenizer/scripts/submit_eval_learned_tokenizer.sh --attach-running <PARTITION>
#   # Evaluate a specific completed milestone checkpoint directly:
#   experiments/learned-tokenizer/scripts/submit_eval_learned_tokenizer.sh /proj/dmfexp/nima/checkpoints/learned_tokenizer_32B/lt_400M_bpe_cl100k 61070 gpu-mid

set -euo pipefail

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=1
    shift
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SBATCH_SCRIPT="${SCRIPT_DIR}/eval_learned_tokenizer.sbatch"
CKPT_ROOT="${CKPT_ROOT:-/proj/dmfexp/nima/checkpoints/learned_tokenizer_32B}"
mkdir -p "${HOME}/slurm_logs"

submit_one() {
    local save_path="$1"
    local step="${2:-latest}"
    local partition="${3:-gpu-mid}"
    local afterok="${4:-}"
    local qos="${5:-}"
    local arm
    arm=$(basename "$save_path")
    local job_name="ev_${arm}"

    local extra_args=()
    if [[ -n "$afterok" ]]; then
        extra_args+=(--dependency="afterok:${afterok}")
    fi
    if [[ -n "$qos" ]]; then
        extra_args+=(--qos="$qos")
    fi

    if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "[DRY-RUN] sbatch --account=slurm_grp_ebm --partition=${partition} --job-name=${job_name} --gres=gpu:1 --cpus-per-task=16 --mem=64G --time=06:00:00 ${extra_args[*]:-} ${SBATCH_SCRIPT} ${save_path} ${step}"
        return 0
    fi

    echo "Submitting eval ${job_name} (step=${step}, partition=${partition}${afterok:+, afterok=${afterok}}${qos:+, qos=${qos}})"
    sbatch \
        --account=slurm_grp_ebm \
        --partition="$partition" \
        --job-name="$job_name" \
        --nodes=1 \
        --gres=gpu:1 \
        --cpus-per-task=16 \
        --mem=64G \
        --time=06:00:00 \
        --output="${HOME}/slurm_logs/%x_%j.out" \
        --error="${HOME}/slurm_logs/%x_%j.err" \
        "${extra_args[@]}" \
        "$SBATCH_SCRIPT" "$save_path" "$step"
}

if [[ "${1:-}" == "--attach-running" ]]; then
    shift
    PARTITION="${1:-gpu-mid}"
    QOS="${2:-}"
    # Find every active (R/PD) lt_400M_* training job for current user
    mapfile -t JOBS < <(squeue -u "$USER" -h -o "%i %j %t" | awk '$2 ~ /^lt_400M_/ && ($3=="R" || $3=="PD") {print $1, $2}')
    if [[ "${#JOBS[@]}" -eq 0 ]]; then
        echo "No running or pending lt_400M_* jobs found in squeue for ${USER}."
        exit 0
    fi
    echo "Attaching 1-GPU post-training evals (${#JOBS[@]} jobs, partition=${PARTITION})..."
    for line in "${JOBS[@]}"; do
        jid=$(awk '{print $1}' <<< "$line")
        jname=$(awk '{print $2}' <<< "$line")
        # Skip if an ev_<arm> job is already queued/running
        if squeue -u "$USER" -h -o "%j" | grep -qx "ev_${jname}"; then
            echo "  SKIP ${jname}: ev_${jname} already in queue"
            continue
        fi
        submit_one "${CKPT_ROOT}/${jname}" "latest" "$PARTITION" "$jid" "$QOS"
        # 4s stagger (matches boltzmann-moe HF-offline discipline)
        [[ "$DRY_RUN" -eq 0 ]] && sleep 4
    done
    exit 0
fi

SAVE_PATH=${1:?Usage: $0 [--dry-run] --attach-running [partition] [qos]  OR  $0 <save_path> [step=latest] [partition=gpu-mid] [afterok_jobid] [qos]}
STEP=${2:-latest}
PARTITION=${3:-gpu-mid}
AFTEROK=${4:-}
QOS=${5:-}
submit_one "$SAVE_PATH" "$STEP" "$PARTITION" "$AFTEROK" "$QOS"
