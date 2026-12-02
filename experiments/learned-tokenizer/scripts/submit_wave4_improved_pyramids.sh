#!/bin/bash
# Submit Wave 4: Improved Slim-768 (512->512->768) & Pure-Discrete Contrastive FSQ-16k Heavy-Decoder Pyramids
# plus the key Wave 3 factorized cl100k ablation baseline, with auto-chained 1-GPU KV-cached Avg11 + GSM8K evals.
#
# Groups:
#   pyramids (2 arms):
#     - lt_400M_compact4k_s4_fsq16k_contrastive_heavydec_32B.yml (397.65M, 36L d=768, pure-discrete FSQ-16k + contrastive=0.2 + dec_post=6)
#     - lt_400M_compact4k_s4_slim768_heavydec_32B.yml            (401.18M, 37L d=768, continuous 512->512->768 + dec_post=6)
#
#   contrastive (1 arm):
#     - lt_400M_compact4k_s4_fsq16k_contrastive_heavydec_32B.yml
#
#   crossattn (2 arms — Flash-GQA Direct Global Cross-Attention Pyramids):
#     - lt_400M_compact4k_s2_crossattn_32B.yml                 (397.95M, 21L d=1024 + 4L s=1 W=64/conv Global Cross-Attn, s=2)
#     - lt_400M_compact4k_s4_crossattn_32B.yml                 (405.83M, 21L d=1024 + 4L s=1 W=64/conv Global Cross-Attn, s=4)
#
#   all (5 arms — pyramids + crossattn + factorized cl100k paper control)
#
# Usage:
#   experiments/learned-tokenizer/scripts/submit_wave4_improved_pyramids.sh [--dry-run] [group=crossattn|pyramids|contrastive|all] [gpus=8] [partition=gpu-mid] [qos=""] [eval_partition=gpu-low] [eval_qos=burst]

set -euo pipefail

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=1
    shift
fi

GROUP=${1:-pyramids}
GPUS=${2:-8}
PARTITION=${3:-gpu-mid}
QOS=${4:-}
EVAL_PARTITION=${5:-gpu-low}
EVAL_QOS=${6:-burst}
WALLTIME="48:00:00"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUBMIT_TRAIN="${SCRIPT_DIR}/submit_learned_tokenizer.sh"
SUBMIT_EVAL="${SCRIPT_DIR}/submit_eval_learned_tokenizer.sh"
CKPT_ROOT="${CKPT_ROOT:-/proj/dmfexp/nima/checkpoints/learned_tokenizer_32B}"

CONTRASTIVE_CONFIGS=(
    "configs/learned_tokenizer/lt_400M_compact4k_s4_fsq16k_contrastive_heavydec_32B.yml"
)

PYRAMID_CONFIGS=(
    "configs/learned_tokenizer/lt_400M_compact4k_s4_fsq16k_contrastive_heavydec_32B.yml"
    "configs/learned_tokenizer/lt_400M_compact4k_s4_slim768_heavydec_32B.yml"
)

CROSSATTN_CONFIGS=(
    "configs/learned_tokenizer/lt_400M_compact4k_s2_crossattn_32B.yml"
    "configs/learned_tokenizer/lt_400M_compact4k_s4_crossattn_32B.yml"
)

ALL_CONFIGS=(
    "${PYRAMID_CONFIGS[@]}"
    "${CROSSATTN_CONFIGS[@]}"
    "configs/learned_tokenizer/lt_400M_bpe_cl100k_factorized_32B.yml"
)

case "$GROUP" in
    contrastive) CONFIGS=("${CONTRASTIVE_CONFIGS[@]}") ;;
    pyramids)    CONFIGS=("${PYRAMID_CONFIGS[@]}") ;;
    crossattn)   CONFIGS=("${CROSSATTN_CONFIGS[@]}") ;;
    all)         CONFIGS=("${ALL_CONFIGS[@]}") ;;
    *)
        echo "ERROR: unknown group '$GROUP' (expected: crossattn, contrastive, pyramids, or all)" >&2
        exit 1
        ;;
esac

if [[ "$GPUS" -lt 8 ]]; then
    export AUTO_SCALE_GA=1
    echo "NOTE: GPUS=${GPUS} < 8 -> exporting AUTO_SCALE_GA=1 (preserves exact 32.0B token budget & global batch size)"
fi

echo "=== Wave 4 (${GROUP}: ${#CONFIGS[@]} arms x ${GPUS} GPUs = $(( ${#CONFIGS[@]} * GPUS )) GPUs, part=${PARTITION}, eval=${EVAL_PARTITION}/${EVAL_QOS}) ==="
for cfg in "${CONFIGS[@]}"; do
    arm=$(basename "$cfg" .yml)
    save_path="${CKPT_ROOT}/${arm}"
    if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "[DRY-RUN] AUTO_SCALE_GA=${AUTO_SCALE_GA:-0} $SUBMIT_TRAIN $cfg $GPUS 1 $PARTITION \"$QOS\" $WALLTIME"
        echo "[DRY-RUN] $SUBMIT_EVAL $save_path latest $EVAL_PARTITION <TRAIN_JOBID> \"$EVAL_QOS\""
    else
        out=$("$SUBMIT_TRAIN" "$cfg" "$GPUS" 1 "$PARTITION" "$QOS" "$WALLTIME")
        echo "$out"
        jid=$(echo "$out" | awk '/Submitted batch job/ {print $NF}')
        if [[ -n "$jid" ]]; then
            "$SUBMIT_EVAL" "$save_path" "latest" "$EVAL_PARTITION" "$jid" "$EVAL_QOS"
            sleep 4
        else
            echo "WARN: could not parse SLURM job ID for ${arm}" >&2
        fi
    fi
done
