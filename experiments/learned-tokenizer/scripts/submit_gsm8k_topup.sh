#!/bin/bash
# Submit fast 1-GPU KV-cached GSM8K + GSM8K-CoT top-up job(s) (~10-15 min per arm).
#
# Modes:
#   1) Auto-find EVERY completed unsharded checkpoint under $CKPT_ROOT that has Avg11
#      but is missing `gsm8k_cot` (and not already queued):
#        experiments/learned-tokenizer/scripts/submit_gsm8k_topup.sh --all-missing [partition=gpu-mid] [qos=""] [batch_size=8]
#        experiments/learned-tokenizer/scripts/submit_gsm8k_topup.sh --dry-run --all-missing gpu-mid burst
#
#   2) Submit for a specific checkpoint:
#        experiments/learned-tokenizer/scripts/submit_gsm8k_topup.sh <save_path> [step=latest] [partition=gpu-mid] [qos=""] [batch_size=8]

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
    local partition="${3:-gpu-mid}"
    local qos="${4:-}"
    local batch_size="${5:-8}"
    local arm
    arm=$(basename "$save_path")
    local job_name="gsm_${arm}"

    local extra_args=()
    if [[ -n "$qos" ]]; then
        extra_args+=(--qos="$qos")
    fi

    if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "[DRY-RUN] sbatch --account=slurm_grp_ebm --partition=${partition} --job-name=${job_name} --gres=gpu:1 --cpus-per-task=16 --mem=64G --time=01:30:00 ${extra_args[*]:-} ${SBATCH_SCRIPT} ${save_path} ${step} ${batch_size}"
        return 0
    fi

    echo "Submitting GSM8K top-up ${job_name} (step=${step}, partition=${partition}${qos:+, qos=${qos}}, bs=${batch_size})"
    sbatch \
        --account=slurm_grp_ebm \
        --partition="$partition" \
        --job-name="$job_name" \
        --nodes=1 \
        --gres=gpu:1 \
        --cpus-per-task=16 \
        --mem=64G \
        --time=01:30:00 \
        --output="${HOME}/slurm_logs/%x_%j.out" \
        --error="${HOME}/slurm_logs/%x_%j.err" \
        "${extra_args[@]}" \
        "$SBATCH_SCRIPT" "$save_path" "$step" "$batch_size"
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

SAVE_PATH=${1:?Usage: $0 [--dry-run] --all-missing [partition] [qos] [bs]  OR  $0 <save_path> [step=latest] [partition=gpu-mid] [qos] [bs]}
STEP=${2:-latest}
PARTITION=${3:-gpu-mid}
QOS=${4:-}
BATCH_SIZE=${5:-8}
submit_one "$SAVE_PATH" "$STEP" "$PARTITION" "$QOS" "$BATCH_SIZE"
