#!/bin/bash
# Quick 1-GPU smoke submission (2h walltime, 64G RAM) to verify data loading, BF16 compile, and BPB logging.
#
# Usage:
#   experiments/learned-tokenizer/scripts/submit_smoke_1gpu.sh [config.yml]

set -euo pipefail

CONFIG=${1:-configs/learned_tokenizer/lt_400M_compact4k_conv_s1.yml}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
"${SCRIPT_DIR}/submit_learned_tokenizer.sh" "$CONFIG" 1 1 gpu-mid "" 02:00:00
