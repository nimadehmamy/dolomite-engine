#!/bin/bash
# Mirror all lightweight eval JSONs (shared_bpb.json, harness_results*.json, avg11_summary.txt)
# from cluster checkpoint storage into git-trackable `experiments/learned-tokenizer/results/`.
# ZERO model weights or checkpoints are ever copied.
#
# Usage:
#   experiments/learned-tokenizer/scripts/collect_results_for_git.sh [ckpt_root]

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
SD="${REPO}/experiments/eval_scripts"
CKPT_ROOT="${1:-/proj/dmfexp/nima/checkpoints/learned_tokenizer_32B}"
OUT_ROOT="${REPO}/experiments/learned-tokenizer/results"

mkdir -p "$OUT_ROOT"
shopt -s nullglob

count=0
for ud in "${CKPT_ROOT}"/*/unsharded_step*; do
    [[ -d "$ud" ]] || continue
    arm=$(basename "$(dirname "$ud")")
    step_dir=$(basename "$ud")
    step="${step_dir#unsharded_}"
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
    fi
done

echo "============================================================"
echo "Mirrored ${count} evaluated checkpoint(s) into ${OUT_ROOT}."
echo "To share with your local agent, run:"
echo "  git add experiments/learned-tokenizer/results && git commit -m 'Add 32B eval results' && git push origin nima-learned-tokenizer"
