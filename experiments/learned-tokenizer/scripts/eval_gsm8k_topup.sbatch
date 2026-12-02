#!/bin/bash
#SBATCH --account=slurm_grp_ebm
#SBATCH --partition=gpu-mid
#SBATCH --job-name=lt-gsm8k
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/u/ndehmamy/slurm_logs/%x_%j.out
#SBATCH --error=/u/ndehmamy/slurm_logs/%x_%j.err
#
# Fast 1-GPU KV-cached GSM8K + GSM8K-CoT top-up for checkpoints that already have Avg11.
# Merges gsm8k & gsm8k_cot cleanly into <unsharded>/harness_results*.json, updates
# avg11_summary.txt + git-trackable results/ mirror, and logs eval/gsm8k* to W&B.
#
# Usage:
#   sbatch eval_gsm8k_topup.sbatch <save_path> [step=latest] [batch_size=8] [max_gen_toks=256] [gpus=1]

set -uo pipefail
unset TMPDIR TEMP TMP

SAVE_PATH=${1:?Usage: $0 <save_path> [step=latest] [batch_size=8] [max_gen_toks=256] [gpus=1]}
STEP_ARG=${2:-latest}
BATCH_SIZE=${3:-8}
MAX_GEN_TOKS=${4:-256}
NUM_GPUS=${5:-1}

REPO="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-/proj/dmfexp/nima/Code/dolomite-engine}}"
if [[ ! -d "${REPO}/lm_engine" ]]; then
    REPO="/proj/dmfexp/nima/Code/dolomite-engine"
fi
cd "$REPO"

if [[ -n "${ENV_ACTIVATE:-}" ]]; then
    source "$ENV_ACTIVATE"
elif [[ -f "${DOLOMITE_VENV:-/proj/dmfexp/nima/Code/nanoGPT-og/.venv}/bin/activate" ]]; then
    source "${DOLOMITE_VENV:-/proj/dmfexp/nima/Code/nanoGPT-og/.venv}/bin/activate"
fi

SD="${REPO}/experiments/eval_scripts"
LT_SD="${REPO}/experiments/learned-tokenizer/scripts"
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [[ "$STEP_ARG" == "latest" ]]; then
    LATEST_JSON="${SAVE_PATH}/latest_checkpointed_iteration.json"
    if [[ ! -f "$LATEST_JSON" ]]; then
        echo "FATAL: ${LATEST_JSON} not found!" >&2
        exit 1
    fi
    STEP=$(python -c "import json; print(json.load(open('${LATEST_JSON}'))['latest_checkpointed_iteration'])")
else
    STEP="$STEP_ARG"
fi

UNSHARDED="${SAVE_PATH}/unsharded_step${STEP}"
ARM_NAME=$(basename "$SAVE_PATH")
TOPUP_DIR="${UNSHARDED}/gsm8k_topup_tmp"

echo "============================================================"
echo "GSM8K Top-Up : ${SLURM_JOB_NAME:-local} (ID=${SLURM_JOB_ID:-0}, partition=${SLURM_JOB_PARTITION:-local})"
echo "Host         : $(hostname)"
echo "Arm          : ${ARM_NAME}  step=${STEP}"
echo "Unsharded    : ${UNSHARDED}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
echo "============================================================"

if [[ ! -f "${UNSHARDED}/model.safetensors" ]] && [[ ! -f "${UNSHARDED}/pytorch_model.bin" ]]; then
    echo "=== [${ARM_NAME}] Unsharding global_step${STEP} -> ${UNSHARDED}"
    UCFG="/tmp/unshard_${ARM_NAME}_${STEP}_${SLURM_JOB_ID:-$$}.yml"
    printf "load_args:\n  load_path: %s\n  iteration: %s\nunsharded_path: %s\nmixed_precision_args:\n  dtype: bf16\n" \
        "${SAVE_PATH}" "${STEP}" "${UNSHARDED}" > "${UCFG}"
    python -m lm_engine.unshard --config "${UCFG}" || { echo "FATAL: unshard failed"; rm -f "${UCFG}"; exit 1; }
    rm -f "${UCFG}"
fi

# Restore mirrored harness_results*.json into UNSHARDED if an interrupted FORCE_REEVAL wiped it
RESULTS_MIRROR="${REPO}/experiments/learned-tokenizer/results/${ARM_NAME}/step${STEP}"
if ! ls "${UNSHARDED}"/harness_results*.json >/dev/null 2>&1; then
    if ls "${RESULTS_MIRROR}"/harness_results*.json >/dev/null 2>&1; then
        echo "=== [${ARM_NAME}] Restoring base harness_results*.json from ${RESULTS_MIRROR}"
        cp -f "${RESULTS_MIRROR}"/harness_results*.json "${UNSHARDED}/"
    fi
fi

source "${SD}/eval_tasks.sh"
eval_env
eval_assert_pin

MAX_LEN=$(python -c "import json, math; c=json.load(open('${UNSHARDED}/config.json')); print(int(c.get('max_position_embeddings', 4096)) * int(math.prod(c.get('strides', [1]))))")
TOPUP_DIR="${UNSHARDED}/gsm8k_topup_mg${MAX_GEN_TOKS}_tmp"
rm -rf "${TOPUP_DIR}"
mkdir -p "${TOPUP_DIR}"

GEN_KWARGS_ARGS=()
if [[ "${MAX_GEN_TOKS}" != "256" ]]; then
    GEN_KWARGS_ARGS=(--gen_kwargs "max_gen_toks=${MAX_GEN_TOKS}")
fi

echo "=== [${ARM_NAME}] Running KV-cached gsm8k,gsm8k_cot (gpus=${NUM_GPUS}, max_length=${MAX_LEN}, batch_size=${BATCH_SIZE}, max_gen_toks=${MAX_GEN_TOKS})"
if [[ "${NUM_GPUS}" -gt 1 ]]; then
    MAIN_PORT=$((29500 + (${SLURM_JOB_ID:-1234} % 1000)))
    accelerate launch --num_processes="${NUM_GPUS}" --main_process_port="${MAIN_PORT}" \
        "${LT_SD}/eval_harness_lt.py" \
        --model hf \
        --model_args "pretrained=${UNSHARDED},dtype=bfloat16,trust_remote_code=True,max_length=${MAX_LEN}" \
        --tasks "gsm8k,gsm8k_cot" \
        --batch_size "${BATCH_SIZE}" \
        --trust_remote_code \
        "${GEN_KWARGS_ARGS[@]}" \
        --output_path "${TOPUP_DIR}/topup_gsm8k.json" || { echo "FATAL: multi-GPU gsm8k top-up failed"; exit 1; }
else
    python "${LT_SD}/eval_harness_lt.py" \
        --model hf \
        --model_args "pretrained=${UNSHARDED},dtype=bfloat16,trust_remote_code=True,max_length=${MAX_LEN}" \
        --tasks "gsm8k,gsm8k_cot" \
        --device cuda:0 \
        --batch_size "${BATCH_SIZE}" \
        --trust_remote_code \
        "${GEN_KWARGS_ARGS[@]}" \
        --output_path "${TOPUP_DIR}/topup_gsm8k.json" || { echo "FATAL: gsm8k top-up failed"; exit 1; }
fi

mkdir -p "${RESULTS_MIRROR}"
if [[ "${MAX_GEN_TOKS}" != "256" ]]; then
    # Keep canonical 256-tok harness_results*.json intact; save separate byte-matched max_gen_toks JSON & log extra W&B keys
    OUT_JSON=$(find "${TOPUP_DIR}" -name "*.json" | head -n 1)
    cp -f "${OUT_JSON}" "${UNSHARDED}/gsm8k_maxgen${MAX_GEN_TOKS}.json"
    cp -f "${OUT_JSON}" "${RESULTS_MIRROR}/gsm8k_maxgen${MAX_GEN_TOKS}.json"
    rm -rf "${TOPUP_DIR}"
    python - "${UNSHARDED}/gsm8k_maxgen${MAX_GEN_TOKS}.json" "${SAVE_PATH}" "${ARM_NAME}" "${MAX_GEN_TOKS}" <<'PY'
import json, os, sys
from pathlib import Path
res_path, save_path, arm_name, mg = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
d = json.load(open(res_path)).get("results", {})
g_strict = d.get("gsm8k", {}).get("exact_match,strict-match")
g_flex = d.get("gsm8k", {}).get("exact_match,flexible-extract")
g_cot = d.get("gsm8k_cot", {}).get("exact_match,flexible-extract")
print(f"=== [{arm_name}] Byte-Matched GSM8K (max_gen_toks={mg}) ===")
print(f"  gsm8k strict  : {g_strict*100:.2f}%" if g_strict is not None else "  gsm8k strict  : -")
print(f"  gsm8k flex    : {g_flex*100:.2f}%" if g_flex is not None else "  gsm8k flex    : -")
print(f"  gsm8k_cot     : {g_cot*100:.2f}%" if g_cot is not None else "  gsm8k_cot     : -")
try:
    import wandb
    run_id_file = Path(save_path) / "wandb_run_id.txt"
    run_id = run_id_file.read_text().strip() if run_id_file.exists() else None
    if not run_id:
        api = wandb.Api()
        runs = [r for r in api.runs(f"{api.default_entity}/learned-tokenizer-400m-32B", filters={"display_name": arm_name}) if r.state != "crashed"]
        if runs:
            run_id = runs[0].id
    if run_id:
        run = wandb.init(project="learned-tokenizer-400m-32B", id=run_id, resume="must")
        if g_strict is not None:
            run.summary[f"eval/gsm8k_strict_mg{mg}"] = g_strict * 100.0
        if g_flex is not None:
            run.summary[f"eval/gsm8k_flex_mg{mg}"] = g_flex * 100.0
        if g_cot is not None:
            run.summary[f"eval/gsm8k_cot_mg{mg}"] = g_cot * 100.0
        run.finish()
        print(f"Logged eval/gsm8k_*_mg{mg} to W&B run {run_id}")
except Exception as e:
    print(f"WARN: W&B logging skipped: {e}")
PY
    echo "=== [${ARM_NAME}] GSM8K (max_gen_toks=${MAX_GEN_TOKS}) COMPLETE ==="
    exit 0
fi

# Merge into canonical harness_results*.json (note: TOPUP_DIR is cleaned up so compute_avg11 glob stays clean)
python "${LT_SD}/merge_harness_results.py" "${UNSHARDED}" "${TOPUP_DIR}" || { echo "FATAL: merge failed"; exit 1; }
rm -rf "${TOPUP_DIR}"

echo "=== [${ARM_NAME}] Updated Canonical Avg11 + GSM8K Summary ==="
python "${SD}/compute_avg11.py" "${UNSHARDED}" | tee "${RESULTS_MIRROR}/avg11_summary.txt" || true

for hf_json in "${UNSHARDED}"/harness_results*.json; do
    [[ -f "$hf_json" ]] && cp -f "$hf_json" "${RESULTS_MIRROR}/"
done
echo "=== [${ARM_NAME}] Mirrored merged JSON to ${RESULTS_MIRROR} ==="

python "${LT_SD}/log_eval_to_wandb.py" "${UNSHARDED}" \
    --save-path "${SAVE_PATH}" --step "${STEP}" --arm "${ARM_NAME}" || \
    echo "WARN: log_eval_to_wandb.py skipped/failed"
echo "=== [${ARM_NAME}] GSM8K TOP-UP COMPLETE ==="
