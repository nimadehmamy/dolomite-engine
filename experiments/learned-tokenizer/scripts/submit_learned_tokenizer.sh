#!/bin/bash
# Submit a single Learned-Tokenizer run on BlueVela SLURM (--account=slurm_grp_ebm).
# Automatically creates $HOME/slurm_logs and matches --gres, --cpus-per-task, and --mem.
#
# Usage:
#   experiments/learned-tokenizer/scripts/submit_learned_tokenizer.sh <config.yml> [gpus=8] [nodes=1] [partition=gpu-mid] [qos=""] [time=48:00:00]
#
# Examples:
#   experiments/learned-tokenizer/scripts/submit_learned_tokenizer.sh configs/learned_tokenizer/lt_400M_compact4k_conv_s1.yml
#   experiments/learned-tokenizer/scripts/submit_learned_tokenizer.sh configs/learned_tokenizer/lt_400M_compact4k_s4_pyramid.yml 8 1 gpu-high slurm_grp_ebm_high_1n
#   experiments/learned-tokenizer/scripts/submit_learned_tokenizer.sh configs/learned_tokenizer/lt_400M_compact4k_conv_s1.yml 1 1 gpu-mid "" 02:00:00

set -euo pipefail

CONFIG=${1:?Usage: $0 <config.yml> [gpus=8] [nodes=1] [partition=gpu-mid] [qos] [time=48:00:00]}
GPUS=${2:-8}
NODES=${3:-1}
PARTITION=${4:-gpu-mid}
QOS=${5:-}
WALLTIME=${6:-48:00:00}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SBATCH_SCRIPT="${SCRIPT_DIR}/pretrain_learned_tokenizer.sbatch"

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

echo "Submitting ${JOB_NAME}: nodes=${NODES}, gres=gpu:${GPUS}, cpus=${CPUS}, mem=${MEM}, time=${WALLTIME}, partition=${PARTITION} ${QOS:+(qos=$QOS)}"
sbatch \
    --account=slurm_grp_ebm \
    --partition="$PARTITION" \
    --job-name="$JOB_NAME" \
    --nodes="$NODES" \
    --gres="gpu:${GPUS}" \
    --cpus-per-task="$CPUS" \
    --mem="$MEM" \
    --time="$WALLTIME" \
    --output="${HOME}/slurm_logs/%x_%j.out" \
    --error="${HOME}/slurm_logs/%x_%j.err" \
    "${EXTRA_ARGS[@]}" \
    "$SBATCH_SCRIPT" "$CONFIG"
