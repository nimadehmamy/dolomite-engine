#!/bin/bash
# Convenience wrapper to submit Learned-Tokenizer runs on BlueVela SLURM with safe defaults.
# Automatically creates $HOME/slurm_logs and matches --gres, --cpus-per-task, and --mem.
#
# Usage:
#   scripts/slurm/submit_learned_tokenizer.sh <config.yml> [gpus_per_node=8] [nodes=1] [partition=gpu-mid] [qos=""]
#
# Examples:
#   scripts/slurm/submit_learned_tokenizer.sh configs/learned_tokenizer/lt_400M_compact4k_conv_s1.yml
#   scripts/slurm/submit_learned_tokenizer.sh configs/learned_tokenizer/lt_400M_compact4k_conv_s1.yml 8 1 gpu-high slurm_grp_ebm_high_1n
#   scripts/slurm/submit_learned_tokenizer.sh configs/learned_tokenizer/lt_400M_byte_s4_hybrid_unet.yml 4 1 gpu-mid

set -euo pipefail

CONFIG=${1:?Usage: $0 <config.yml> [gpus_per_node=8] [nodes=1] [partition=gpu-mid] [qos]}
GPUS=${2:-8}
NODES=${3:-1}
PARTITION=${4:-gpu-mid}
QOS=${5:-}

mkdir -p "${HOME}/slurm_logs"

JOB_NAME=$(basename "$CONFIG" .yml)
CPUS=$((GPUS * 8))
MEM=$((GPUS * 50))G
if [[ "$GPUS" -eq 1 ]]; then
    CPUS=16
    MEM=64G
fi

EXTRA_ARGS=()
if [[ -n "$QOS" ]]; then
    EXTRA_ARGS+=(--qos="$QOS")
fi

echo "Submitting ${JOB_NAME}: nodes=${NODES}, gres=gpu:${GPUS}, cpus=${CPUS}, mem=${MEM}, partition=${PARTITION} ${QOS:+(qos=$QOS)}"
sbatch \
    --account=slurm_grp_ebm \
    --partition="$PARTITION" \
    --job-name="$JOB_NAME" \
    --nodes="$NODES" \
    --gres="gpu:${GPUS}" \
    --cpus-per-task="$CPUS" \
    --mem="$MEM" \
    --output="${HOME}/slurm_logs/%x_%j.out" \
    --error="${HOME}/slurm_logs/%x_%j.err" \
    "${EXTRA_ARGS[@]}" \
    scripts/slurm/pretrain_learned_tokenizer.sbatch "$CONFIG"
