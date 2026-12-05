#!/usr/bin/env bash
# Submit Unforgetful 400M / 32B-token runs on BlueVela (8x H100/H200),
# reusing the battle-tested pretrain_learned_tokenizer.sbatch infrastructure.
#
# Usage:
#   bash experiments/unforgetful/scripts/submit_unforgetful_400m.sh <config.yml> [extra sbatch args...]
#   bash experiments/unforgetful/scripts/submit_unforgetful_400m.sh all-cl100k
#   bash experiments/unforgetful/scripts/submit_unforgetful_400m.sh all-compact4k

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SBATCH_SCRIPT="${REPO}/experiments/learned-tokenizer/scripts/pretrain_learned_tokenizer.sbatch"
CFG_DIR="${REPO}/configs/unforgetful"

submit_one() {
    local cfg="$1"
    shift || true
    local base
    base="$(basename "$cfg" .yml)"
    echo "Submitting ${base} (${cfg})..."
    sbatch \
        --job-name="${base:0:32}" \
        "$@" \
        "${SBATCH_SCRIPT}" "${cfg}"
}

ARG="${1:?Usage: $0 <config.yml | all-cl100k | all-compact4k> [sbatch args...]}"
shift || true

case "${ARG}" in
    all-cl100k)
        for c in \
            "${CFG_DIR}/uf_400M_bpe_cl100k_swa_lstm_W256_32B.yml" \
            "${CFG_DIR}/uf_400M_bpe_cl100k_swa_lstm_W512_32B.yml" \
            "${CFG_DIR}/uf_400M_bpe_cl100k_swa_W256_32B.yml"; do
            submit_one "$c" "$@"
        done
        ;;
    all-compact4k)
        for c in \
            "${CFG_DIR}/uf_400M_compact4k_swa_lstm_W256_32B.yml" \
            "${CFG_DIR}/uf_400M_compact4k_swa_lstm_W512_32B.yml"; do
            submit_one "$c" "$@"
        done
        ;;
    *)
        submit_one "${ARG}" "$@"
        ;;
esac
