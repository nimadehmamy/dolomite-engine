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
#   crossattn (2 arms — Compact-4k Flash-GQA Direct Global Cross-Attention Pyramids):
#     - lt_400M_compact4k_s2_crossattn_32B.yml                 (397.95M, 21L d=1024 + 4L s=1 W=64/conv Global Cross-Attn, s=2)
#     - lt_400M_compact4k_s4_crossattn_32B.yml                 (405.83M, 21L d=1024 + 4L s=1 W=64/conv Global Cross-Attn, s=4)
#
#   crossattn_ext (3 arms — cl100k s=2 & Pure-Byte s=4/s=8 Flash-GQA Cross-Attention):
#     - lt_400M_bpe_cl100k_s2_crossattn_32B.yml                (396.90M, 18L d=1024 + 4L Cross-Attn, 2.00x KV vs BPE, ~5 MB/s)
#     - lt_400M_byte_s4_crossattn_32B.yml                      (403.86M, V=256 zero-tok, 21L d=1024 + 4L Cross-Attn, s=4)
#     - lt_400M_byte_s8_crossattn_32B.yml                      (396.01M, V=256 zero-tok, 20L d=1024 + 4L Cross-Attn, 1.81x KV vs BPE)
#
#   bpe_crossattn (1 arm):  lt_400M_bpe_cl100k_s2_crossattn_32B.yml
#   byte_crossattn (2 arms): lt_400M_byte_s4_crossattn_32B.yml + lt_400M_byte_s8_crossattn_32B.yml
#
#   crossattn_v2 (3 arms — Wave 5 Upsampler-Free + Multi-Depth Backbone Cross-Attn + Training-Only MTP):
#     - lt_400M_compact4k_s4_crossattn_v2_32B.yml              (400.6M, 21L d=1024 + 4L Multi-Depth XA + MTP, 2.73x KV, ~6.2 MB/s)
#     - lt_400M_compact4k_s2_crossattn_v2_32B.yml              (395.3M, 21L d=1024 + 4L Multi-Depth XA + MTP, 1.36x KV, ~3.8 MB/s)
#     - lt_400M_bpe_cl100k_s2_crossattn_v2_32B.yml             (394.3M, 18L d=1024 + 4L Multi-Depth XA + MTP, 2.00x KV, ~5.1 MB/s)
#
#   all (11 arms — pyramids + crossattn + crossattn_ext + crossattn_v2 + factorized cl100k paper control)
#
# Usage:
#   experiments/learned-tokenizer/scripts/submit_wave4_improved_pyramids.sh [--dry-run] [group=crossattn_v2|crossattn_ext|bpe_crossattn|byte_crossattn|crossattn|pyramids|contrastive|all] [gpus=8] [partition=gpu-mid] [qos=""] [eval_partition=gpu-low] [eval_qos=burst]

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

BPE_CROSSATTN_CONFIGS=(
    "configs/learned_tokenizer/lt_400M_bpe_cl100k_s2_crossattn_32B.yml"
)

BYTE_CROSSATTN_CONFIGS=(
    "configs/learned_tokenizer/lt_400M_byte_s4_crossattn_32B.yml"
    "configs/learned_tokenizer/lt_400M_byte_s8_crossattn_32B.yml"
)

CROSSATTN_EXT_CONFIGS=(
    "${BPE_CROSSATTN_CONFIGS[@]}"
    "${BYTE_CROSSATTN_CONFIGS[@]}"
)

CROSSATTN_V2_CONFIGS=(
    "configs/learned_tokenizer/lt_400M_compact4k_s4_crossattn_v2_32B.yml"
    "configs/learned_tokenizer/lt_400M_compact4k_s2_crossattn_v2_32B.yml"
    "configs/learned_tokenizer/lt_400M_bpe_cl100k_s2_crossattn_v2_32B.yml"
)

ALL_CONFIGS=(
    "${PYRAMID_CONFIGS[@]}"
    "${CROSSATTN_CONFIGS[@]}"
    "${CROSSATTN_EXT_CONFIGS[@]}"
    "${CROSSATTN_V2_CONFIGS[@]}"
    "configs/learned_tokenizer/lt_400M_bpe_cl100k_factorized_32B.yml"
)

case "$GROUP" in
    contrastive)    CONFIGS=("${CONTRASTIVE_CONFIGS[@]}") ;;
    pyramids)       CONFIGS=("${PYRAMID_CONFIGS[@]}") ;;
    crossattn)      CONFIGS=("${CROSSATTN_CONFIGS[@]}") ;;
    bpe_crossattn)  CONFIGS=("${BPE_CROSSATTN_CONFIGS[@]}") ;;
    byte_crossattn) CONFIGS=("${BYTE_CROSSATTN_CONFIGS[@]}") ;;
    crossattn_ext)  CONFIGS=("${CROSSATTN_EXT_CONFIGS[@]}") ;;
    crossattn_v2)   CONFIGS=("${CROSSATTN_V2_CONFIGS[@]}") ;;
    all)            CONFIGS=("${ALL_CONFIGS[@]}") ;;
    *)
        echo "ERROR: unknown group '$GROUP' (expected: crossattn_v2, crossattn_ext, bpe_crossattn, byte_crossattn, crossattn, contrastive, pyramids, or all)" >&2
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
