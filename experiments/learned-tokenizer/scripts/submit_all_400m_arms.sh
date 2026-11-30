#!/bin/bash
# Batch-submit the 32B-token (~152 GB UTF-8) 400M Learned-Tokenizer comparison suite on BlueVela.
#
# Wave 1 (4 x 8 GPUs = 32 GPUs — fills BlueVela gpu-mid 32-GPU cap cleanly):
#   1. lt_400M_bpe_cl100k.yml            (100k BPE anchor, 4.75 B/tok, 1.0x KV)
#   2. lt_400M_compact4k_conv_s1.yml     (Compact-4k Conv s=1, #1 BPC + tiny vocab)
#   3. lt_400M_compact4k_s2_hybrid.yml   (Compact-4k s=2, 6.65 B/latent = 1.4x KV compression)
#   4. lt_400M_compact4k_s4_pyramid.yml  (Compact-4k Continuous Pyramid s=(2,2), 13.3 B/latent = 2.8x KV compression)
#
# Wave 2 (2 x 8 GPUs = 16 GPUs):
#   5. lt_400M_compact4k_s4_fsq16k_pyramid.yml (Compact-4k FSQ-16k Pyramid s=(2,2), 16,384 codes/level, 2.8x KV)
#   6. lt_400M_byte_s4_hybrid_unet.yml         (Pure UTF-8 Byte s=(2,2) U-Net, V=256, universal/multimodal)
#
# Usage:
#   experiments/learned-tokenizer/scripts/submit_all_400m_arms.sh [--dry-run] [wave=wave1|wave2|all] [gpus=8] [partition=gpu-mid] [qos=""] [time=48:00:00]
#
# Examples:
#   experiments/learned-tokenizer/scripts/submit_all_400m_arms.sh --dry-run wave1
#   experiments/learned-tokenizer/scripts/submit_all_400m_arms.sh wave1 8 gpu-mid
#   experiments/learned-tokenizer/scripts/submit_all_400m_arms.sh wave2 8 gpu-mid
#   experiments/learned-tokenizer/scripts/submit_all_400m_arms.sh all 8 gpu-mid

set -euo pipefail

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=1
    shift
fi

WAVE=${1:-wave1}
GPUS=${2:-8}
PARTITION=${3:-gpu-mid}
QOS=${4:-}
WALLTIME=${5:-48:00:00}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUBMIT="${SCRIPT_DIR}/submit_learned_tokenizer.sh"

WAVE1_CONFIGS=(
    "configs/learned_tokenizer/lt_400M_bpe_cl100k.yml"
    "configs/learned_tokenizer/lt_400M_compact4k_conv_s1.yml"
    "configs/learned_tokenizer/lt_400M_compact4k_s2_hybrid.yml"
    "configs/learned_tokenizer/lt_400M_compact4k_s4_pyramid.yml"
)

WAVE2_CONFIGS=(
    "configs/learned_tokenizer/lt_400M_compact4k_s4_fsq16k_pyramid.yml"
    "configs/learned_tokenizer/lt_400M_byte_s4_hybrid_unet.yml"
)

case "$WAVE" in
    wave1) CONFIGS=("${WAVE1_CONFIGS[@]}") ;;
    wave2) CONFIGS=("${WAVE2_CONFIGS[@]}") ;;
    all)   CONFIGS=("${WAVE1_CONFIGS[@]}" "${WAVE2_CONFIGS[@]}") ;;
    *)
        echo "ERROR: unknown wave '$WAVE' (expected: wave1, wave2, or all)" >&2
        exit 1
        ;;
esac

echo "=== Learned-Tokenizer 32B Suite (${WAVE}: ${#CONFIGS[@]} arms x ${GPUS} GPUs = $(( ${#CONFIGS[@]} * GPUS )) GPUs) ==="
for cfg in "${CONFIGS[@]}"; do
    if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "[DRY-RUN] $SUBMIT $cfg $GPUS 1 $PARTITION \"$QOS\" $WALLTIME"
    else
        "$SUBMIT" "$cfg" "$GPUS" 1 "$PARTITION" "$QOS" "$WALLTIME"
    fi
done
