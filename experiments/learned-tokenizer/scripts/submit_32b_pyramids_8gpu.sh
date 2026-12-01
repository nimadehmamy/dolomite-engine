#!/bin/bash
# Submit full 32.0B-token (152 GB UTF-8) runs of Compact-4k Stride-2 Hybrid & Continuous s=(2,2) Pyramid
# on 8 GPUs each (or 4 GPUs with automatic gradient_accumulation_steps scaling -> exact 32B!),
# and immediately chain 1-GPU Avg11 + shared-BPB evals via --dependency=afterok:<TRAIN_JOBID>.
#
# Preserves the earlier completed 4-GPU 16B checkpoints by writing to dedicated `*_8g32B` paths.
#
# Usage:
#   experiments/learned-tokenizer/scripts/submit_32b_pyramids_8gpu.sh [--dry-run] [gpus=8] [partition=gpu-mid] [qos=""] [eval_partition=gpu-mid]
#
# Examples:
#   experiments/learned-tokenizer/scripts/submit_32b_pyramids_8gpu.sh --dry-run
#   experiments/learned-tokenizer/scripts/submit_32b_pyramids_8gpu.sh 8 gpu-mid
#   experiments/learned-tokenizer/scripts/submit_32b_pyramids_8gpu.sh 4 gpu-mid   # auto-scales GA x2 -> still exact 32B!

set -euo pipefail

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=1
    shift
fi

GPUS=${1:-8}
PARTITION=${2:-gpu-mid}
QOS=${3:-}
EVAL_PARTITION=${4:-$PARTITION}
WALLTIME="48:00:00"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUBMIT_TRAIN="${SCRIPT_DIR}/submit_learned_tokenizer.sh"
SUBMIT_EVAL="${SCRIPT_DIR}/submit_eval_learned_tokenizer.sh"
CKPT_ROOT="${CKPT_ROOT:-/proj/dmfexp/nima/checkpoints/learned_tokenizer_32B}"

CONFIGS=(
    "configs/learned_tokenizer/lt_400M_compact4k_s4_pyramid_8g32B.yml"
    "configs/learned_tokenizer/lt_400M_compact4k_s2_hybrid_8g32B.yml"
)

# If running on <8 GPUs, enable exact GA auto-scaling in pretrain_learned_tokenizer.sbatch
if [[ "$GPUS" -lt 8 ]]; then
    export AUTO_SCALE_GA=1
    echo "NOTE: GPUS=${GPUS} < 8 -> exporting AUTO_SCALE_GA=1 (preserves exact 32.0B token budget & global batch size)"
fi

echo "=== Full 32B Pyramid Suite (${#CONFIGS[@]} arms x ${GPUS} GPUs = $(( ${#CONFIGS[@]} * GPUS )) GPUs, part=${PARTITION}) ==="
for cfg in "${CONFIGS[@]}"; do
    arm=$(basename "$cfg" .yml)
    save_path="${CKPT_ROOT}/${arm}"
    if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "[DRY-RUN] AUTO_SCALE_GA=${AUTO_SCALE_GA:-0} $SUBMIT_TRAIN $cfg $GPUS 1 $PARTITION \"$QOS\" $WALLTIME"
        echo "[DRY-RUN] $SUBMIT_EVAL $save_path latest $EVAL_PARTITION <TRAIN_JOBID>"
    else
        out=$("$SUBMIT_TRAIN" "$cfg" "$GPUS" 1 "$PARTITION" "$QOS" "$WALLTIME")
        echo "$out"
        jid=$(echo "$out" | awk '/Submitted batch job/ {print $NF}')
        if [[ -n "$jid" ]]; then
            "$SUBMIT_EVAL" "$save_path" "latest" "$EVAL_PARTITION" "$jid"
            sleep 4
        else
            echo "WARN: could not parse SLURM job ID for ${arm}; submit eval manually later." >&2
        fi
    fi
done
