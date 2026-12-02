#!/bin/bash
# Submit Wave 3: Heavy Local-Decoder Context-Compression arms & Main Paper Baselines (all 32.0B, WSD 28B pre-decay milestone)
# with auto-chained 1-GPU Avg11 + exact shared-BPB + W&B eval jobs (--dependency=afterok).
#
# Groups:
#   heavydec  (3 arms):
#     - lt_400M_compact4k_s2_heavydec_32B.yml   (404.6M, dec_post=6, 1.37x KV compression)
#     - lt_400M_compact4k_s4_heavydec_32B.yml   (398.2M, dec_post=6, stage_post=2, 2.73x KV compression)
#     - lt_400M_bpe_cl100k_s2_heavydec_32B.yml  (403.5M, dec_post=6, 2.00x KV compression directly on cl100k BPE!)
#
#   baselines (3 arms):
#     - lt_400M_bpe_cl100k_factorized_32B.yml   (404.8M, d_local=512, NO conv, 21L — isolates freed layers vs local conv!)
#     - lt_400M_bpe_gpt2.yml                    (403.9M, 50k GPT-2 BPE standard dense baseline)
#     - lt_400M_byte_s8_heavydec_32B.yml        (403.7M, V=256, s=(2,2,2)=8, dec_post=6, 1.81x KV compression, zero tokenizer!)
#
#   all       (all 6 arms)
#
# Usage:
#   experiments/learned-tokenizer/scripts/submit_wave3_compression_and_baselines.sh [--dry-run] [group=heavydec|baselines|all] [gpus=8] [partition=gpu-mid] [qos=""] [eval_partition=gpu-mid]

set -euo pipefail

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=1
    shift
fi

GROUP=${1:-heavydec}
GPUS=${2:-8}
PARTITION=${3:-gpu-mid}
QOS=${4:-}
EVAL_PARTITION=${5:-$PARTITION}
WALLTIME="48:00:00"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUBMIT_TRAIN="${SCRIPT_DIR}/submit_learned_tokenizer.sh"
SUBMIT_EVAL="${SCRIPT_DIR}/submit_eval_learned_tokenizer.sh"
CKPT_ROOT="${CKPT_ROOT:-/proj/dmfexp/nima/checkpoints/learned_tokenizer_32B}"

HEAVYDEC_CONFIGS=(
    "configs/learned_tokenizer/lt_400M_compact4k_s2_heavydec_32B.yml"
    "configs/learned_tokenizer/lt_400M_compact4k_s4_heavydec_32B.yml"
    "configs/learned_tokenizer/lt_400M_bpe_cl100k_s2_heavydec_32B.yml"
)

BASELINE_CONFIGS=(
    "configs/learned_tokenizer/lt_400M_bpe_cl100k_factorized_32B.yml"
    "configs/learned_tokenizer/lt_400M_bpe_gpt2.yml"
    "configs/learned_tokenizer/lt_400M_byte_s8_heavydec_32B.yml"
)

case "$GROUP" in
    heavydec)  CONFIGS=("${HEAVYDEC_CONFIGS[@]}") ;;
    baselines) CONFIGS=("${BASELINE_CONFIGS[@]}") ;;
    all)       CONFIGS=("${HEAVYDEC_CONFIGS[@]}" "${BASELINE_CONFIGS[@]}") ;;
    *)
        echo "ERROR: unknown group '$GROUP' (expected: heavydec, baselines, or all)" >&2
        exit 1
        ;;
esac

if [[ "$GPUS" -lt 8 ]]; then
    export AUTO_SCALE_GA=1
    echo "NOTE: GPUS=${GPUS} < 8 -> exporting AUTO_SCALE_GA=1 (preserves exact 32.0B token budget & global batch size)"
fi

echo "=== Wave 3 (${GROUP}: ${#CONFIGS[@]} arms x ${GPUS} GPUs = $(( ${#CONFIGS[@]} * GPUS )) GPUs, part=${PARTITION}) ==="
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
            echo "WARN: could not parse SLURM job ID for ${arm}" >&2
        fi
    fi
done
