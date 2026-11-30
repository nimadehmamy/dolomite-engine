#!/bin/bash
# Batch-submit the core 400M parameter-matched Learned-Tokenizer comparison suite on BlueVela.
#
# Usage:
#   experiments/learned-tokenizer/scripts/submit_all_400m_arms.sh [--dry-run] [gpus=8] [partition=gpu-mid] [qos=""]
#
# Examples:
#   experiments/learned-tokenizer/scripts/submit_all_400m_arms.sh --dry-run
#   experiments/learned-tokenizer/scripts/submit_all_400m_arms.sh 8 gpu-mid
#   experiments/learned-tokenizer/scripts/submit_all_400m_arms.sh 8 gpu-high slurm_grp_ebm_high_1n

set -euo pipefail

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=1
    shift
fi

GPUS=${1:-8}
PARTITION=${2:-gpu-mid}
QOS=${3:-}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUBMIT="${SCRIPT_DIR}/submit_learned_tokenizer.sh"

CONFIGS=(
    "configs/learned_tokenizer/lt_400M_bpe_cl100k.yml"
    "configs/learned_tokenizer/lt_400M_bpe_gpt2.yml"
    "configs/learned_tokenizer/lt_400M_compact4k_conv_s1.yml"
    "configs/learned_tokenizer/lt_400M_compact4k_s2_hybrid.yml"
    "configs/learned_tokenizer/lt_400M_byte_s4_hybrid_unet.yml"
)

for cfg in "${CONFIGS[@]}"; do
    if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "[DRY-RUN] $SUBMIT $cfg $GPUS 1 $PARTITION $QOS"
    else
        "$SUBMIT" "$cfg" "$GPUS" 1 "$PARTITION" "$QOS"
    fi
done
