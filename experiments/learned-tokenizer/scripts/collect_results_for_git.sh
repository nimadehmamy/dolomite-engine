#!/bin/bash
# Mirror all lightweight eval JSONs (shared_bpb.json, harness_results*.json, avg11_summary.txt)
# from cluster checkpoint storage into git-trackable `experiments/learned-tokenizer/results/`,
# log eval metrics to each arm's SAME W&B training run, and attempt `git push` at the end.
# ZERO model weights or checkpoints are ever copied.
#
# Usage:
#   experiments/learned-tokenizer/scripts/collect_results_for_git.sh [--no-push] [--no-wandb] [ckpt_root]

set -uo pipefail

DO_PUSH=1
DO_WANDB=1
CKPT_ROOT=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-push)  DO_PUSH=0; shift ;;
        --no-wandb) DO_WANDB=0; shift ;;
        *)          CKPT_ROOT="$1"; shift ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
SD="${REPO}/experiments/eval_scripts"
CKPT_ROOT="${CKPT_ROOT:-/proj/dmfexp/nima/checkpoints/learned_tokenizer_32B}"
OUT_ROOT="${REPO}/experiments/learned-tokenizer/results"

# Activate venv if available (so wandb + python deps work when run from login node / cron)
if [[ -f "${DOLOMITE_VENV:-/proj/dmfexp/nima/Code/nanoGPT-og/.venv}/bin/activate" ]]; then
    source "${DOLOMITE_VENV:-/proj/dmfexp/nima/Code/nanoGPT-og/.venv}/bin/activate"
fi

mkdir -p "$OUT_ROOT"
shopt -s nullglob

count=0
for ud in "${CKPT_ROOT}"/*/unsharded_step*; do
    [[ -d "$ud" ]] || continue
    save_path=$(dirname "$ud")
    arm=$(basename "$save_path")
    step_dir=$(basename "$ud")
    step="${step_dir#unsharded_}"
    step_num="${step#step}"
    dst="${OUT_ROOT}/${arm}/${step}"
    mkdir -p "$dst"

    copied=0
    if [[ -f "${ud}/shared_bpb.json" ]]; then
        cp -f "${ud}/shared_bpb.json" "${dst}/"
        copied=1
    fi
    for hj in "${ud}"/harness_results*.json; do
        cp -f "$hj" "${dst}/"
        copied=1
    done

    if [[ "$copied" -eq 1 ]]; then
        count=$((count + 1))
        echo "============================================================"
        echo "Collected: ${arm} (${step}) -> ${dst}"
        if [[ -f "${dst}/shared_bpb.json" ]]; then
            python3 -c "import json; d=json.load(open('${dst}/shared_bpb.json')); print(f\"  Shared BPB: overall={d['overall_bpb']:.4f}  bpt={d['bytes_per_token']:.3f}  KB/s={d['throughput_kb_per_sec']:.1f}\")" 2>/dev/null || true
        fi
        if ls "${dst}"/harness_results*.json >/dev/null 2>&1; then
            python3 "${SD}/compute_avg11.py" "${dst}" | tee "${dst}/avg11_summary.txt" || true
        fi
        if [[ "$DO_WANDB" -eq 1 ]]; then
            python3 "${SCRIPT_DIR}/log_eval_to_wandb.py" "${dst}" \
                --save-path "${save_path}" --step "${step_num}" --arm "${arm}" || \
                echo "  [WARN] W&B eval upload skipped for ${arm}"
        fi
    fi
done

echo "============================================================"
echo "Mirrored ${count} evaluated checkpoint(s) into ${OUT_ROOT}."

if [[ "$DO_PUSH" -eq 1 ]]; then
    cd "$REPO"
    git add experiments/learned-tokenizer/results
    if git diff --cached --quiet; then
        echo "Git: no new changes under experiments/learned-tokenizer/results/ — skipping commit/push."
    else
        branch=$(git rev-parse --abbrev-ref HEAD)
        echo "Git: committing & attempting push on branch '${branch}'..."
        git commit -m "Update 32B eval results (${count} checkpoints)" || true
        git pull --rebase --autostash origin "$branch" || echo "WARN: git pull --rebase failed; attempting push anyway"
        git push origin "$branch" || echo "WARN: git push failed (results remain committed locally on ${branch})"
    fi
fi
