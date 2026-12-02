#!/bin/bash
#SBATCH --account=slurm_grp_ebm
#SBATCH --partition=gpu-mid
#SBATCH --job-name=lt-eval
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/u/ndehmamy/slurm_logs/%x_%j.out
#SBATCH --error=/u/ndehmamy/slurm_logs/%x_%j.err
#
# BlueVela 1-GPU SLURM evaluation pipeline for Learned-Tokenizer 400M checkpoints.
# Mirrors experiments/eval_scripts/eval_sharded_iclr_avg11_20260915.sh (canonical Avg11):
#   1. python -m lm_engine.unshard   ->  <save_path>/unsharded_step<STEP>
#   2. Verify exact HF tokenizer round-trip (guards against silent UNK!)
#   3. eval_harness.py over canonical 15-task $EVAL_TASKS (vendored pinned harness, HF offline)
#   4. compute_avg11.py (canonical Avg11 + MMLU + GSM8K-CoT + WikiText-PPL)
#   5. eval_shared_bpb.py (exact tokenizer-agnostic held-out BPB on 4-shard cmix test split)
#
# Usage:
#   sbatch eval_learned_tokenizer.sbatch <save_path> [step=latest] [batch_size=4]

set -uo pipefail
unset TMPDIR TEMP TMP

SAVE_PATH=${1:?Usage: $0 <save_path> [step=latest] [batch_size=4]}
STEP_ARG=${2:-latest}
BATCH_SIZE=${3:-4}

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

# Resolve checkpoint step from latest_checkpointed_iteration.json if STEP_ARG == latest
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

echo "============================================================"
echo "Eval Job  : ${SLURM_JOB_NAME:-local} (ID=${SLURM_JOB_ID:-0}, partition=${SLURM_JOB_PARTITION:-local})"
echo "Host      : $(hostname)"
echo "Arm       : ${ARM_NAME}  step=${STEP}"
echo "SavePath  : ${SAVE_PATH}"
echo "Unsharded : ${UNSHARDED}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
echo "============================================================"

# ---- 1. Unshard (idempotent; supports pruned milestones/*_step<STEP>_* too!) -
if [[ ! -f "${UNSHARDED}/model.safetensors" ]] && [[ ! -f "${UNSHARDED}/pytorch_model.bin" ]]; then
    echo "=== [${ARM_NAME}] Step 1/4: unsharding global_step${STEP} -> ${UNSHARDED}"
    CREATED_MILESTONE_LINK=0
    if [[ ! -d "${SAVE_PATH}/global_step${STEP}" ]]; then
        M_MATCH=$(ls -d "${SAVE_PATH}"/milestones/*_step"${STEP}"_* 2>/dev/null | head -n 1 || true)
        if [[ -n "$M_MATCH" ]]; then
            echo "=== [${ARM_NAME}] Temporarily linking milestone ${M_MATCH} -> global_step${STEP}"
            ln -s "$M_MATCH" "${SAVE_PATH}/global_step${STEP}"
            CREATED_MILESTONE_LINK=1
        fi
    fi
    UCFG="/tmp/unshard_${ARM_NAME}_${STEP}_${SLURM_JOB_ID:-$$}.yml"
    printf "load_args:\n  load_path: %s\n  iteration: %s\nunsharded_path: %s\nmixed_precision_args:\n  dtype: bf16\n" \
        "${SAVE_PATH}" "${STEP}" "${UNSHARDED}" > "${UCFG}"
    python -m lm_engine.unshard --config "${UCFG}"
    URC=$?
    rm -f "${UCFG}"
    if [[ "$CREATED_MILESTONE_LINK" -eq 1 ]]; then
        rm -f "${SAVE_PATH}/global_step${STEP}"
    fi
    if [[ "$URC" -ne 0 ]]; then
        echo "FATAL: unshard failed"
        exit 1
    fi
    echo "=== [${ARM_NAME}] unshard done"
else
    echo "=== [${ARM_NAME}] Step 1/4: already unsharded at ${UNSHARDED}"
fi

# ---- 2. Verify exact training-matched HF tokenizer lossless round-trip -------
echo "=== [${ARM_NAME}] Step 2/4: verifying tokenizer round-trip"
python - <<PY
import sys
sys.path.insert(0, "${LT_SD}")
from exact_compact4k_tokenizer import load_eval_tokenizer
tok = load_eval_tokenizer("${UNSHARDED}")
probe = "Hello world! 2 + 2 = 4."
ids = tok.encode(probe, add_special_tokens=False)
dec = tok.decode(ids)
assert dec == probe, f"Tokenizer round-trip FAILED at ${UNSHARDED}: got {dec!r} (ids={ids})"
print(f"  tokenizer OK ({type(tok).__name__}): vocab={len(tok)}, probe_len={len(ids)}, eos={tok.eos_token_id}")
PY
if [[ $? -ne 0 ]]; then
    echo "FATAL: tokenizer sanity check failed!" >&2
    exit 1
fi

# ---- 3. Exact tokenizer-agnostic held-out BPB on 4-shard cmix test split -----
if [[ "${FORCE_REEVAL:-0}" == "1" ]] || [[ ! -f "${UNSHARDED}/shared_bpb.json" ]]; then
    echo "=== [${ARM_NAME}] Step 3/4: computing exact shared-text BPB (2 MB cmix test split)"
    python "${LT_SD}/eval_shared_bpb.py" "${UNSHARDED}" --target-bytes 2000000 --device cuda:0 || {
        echo "WARN: shared_bpb failed (continuing to lm-eval-harness)" >&2
    }
else
    echo "=== [${ARM_NAME}] Step 3/4: shared_bpb.json already exists"
fi

# ---- 4. Full canonical 15-task lm-eval-harness (Avg11 + MMLU + GSM8K + PPL) --
source "${SD}/eval_tasks.sh"
eval_env
eval_assert_pin

if [[ "${FORCE_REEVAL:-0}" == "1" ]]; then
    rm -f "${UNSHARDED}"/harness_results*.json
fi

if ls "${UNSHARDED}"/harness_results*.json >/dev/null 2>&1; then
    echo "=== [${ARM_NAME}] Step 4/4: harness_results*.json already exists — skipping harness"
else
    # Compute true token/byte max_length = max_position_embeddings * prod(strides)
    # so strided byte/compact4k models do NOT truncate 8-shot GSM8K-CoT prompts at 3840 bytes!
    MAX_LEN=$(python -c "import json, math; c=json.load(open('${UNSHARDED}/config.json')); print(int(c.get('max_position_embeddings', 4096)) * int(math.prod(c.get('strides', [1]))))")
    echo "=== [${ARM_NAME}] Step 4/4: running eval_harness_lt.py (max_length=${MAX_LEN}, batch_size=${BATCH_SIZE}) over: ${EVAL_TASKS}"
    python "${LT_SD}/eval_harness_lt.py" \
        --model hf \
        --model_args "pretrained=${UNSHARDED},dtype=bfloat16,trust_remote_code=True,max_length=${MAX_LEN}" \
        --tasks "${EVAL_TASKS}" \
        --device cuda:0 \
        --batch_size "${BATCH_SIZE}" \
        --trust_remote_code \
        --output_path "${UNSHARDED}/harness_results.json" || { echo "FATAL: eval_harness_lt failed"; exit 1; }
fi

echo "=== [${ARM_NAME}] Canonical Avg11 Summary ==="
RESULTS_MIRROR="${REPO}/experiments/learned-tokenizer/results/${ARM_NAME}/step${STEP}"
mkdir -p "${RESULTS_MIRROR}"
python "${SD}/compute_avg11.py" "${UNSHARDED}" | tee "${RESULTS_MIRROR}/avg11_summary.txt" || true

# Mirror lightweight eval JSONs (NO model weights!) into git-trackable results/ folder
cp -f "${UNSHARDED}/shared_bpb.json" "${RESULTS_MIRROR}/" 2>/dev/null || true
for hf_json in "${UNSHARDED}"/harness_results*.json; do
    [[ -f "$hf_json" ]] && cp -f "$hf_json" "${RESULTS_MIRROR}/"
done
echo "=== [${ARM_NAME}] Mirrored JSON results to ${RESULTS_MIRROR} ==="

# Log eval metrics (Avg11, per-task, WT-PPL, shared BPB) to the SAME W&B training run (non-fatal).
# Skip overwriting the final run's W&B summary when evaluating an intermediate iso-FLOPs milestone!
LATEST_STEP=""
if [[ -f "${SAVE_PATH}/latest_checkpointed_iteration.json" ]]; then
    LATEST_STEP=$(python -c "import json; print(json.load(open('${SAVE_PATH}/latest_checkpointed_iteration.json'))['latest_checkpointed_iteration'])" 2>/dev/null || true)
fi
if [[ "${SKIP_WANDB:-0}" == "1" ]] || { [[ -n "$LATEST_STEP" ]] && [[ "$STEP" != "$LATEST_STEP" ]]; }; then
    echo "=== [${ARM_NAME}] Intermediate milestone step=${STEP} (latest=${LATEST_STEP}) — skipping W&B summary overwrite (results saved in ${RESULTS_MIRROR}) ==="
else
    python "${LT_SD}/log_eval_to_wandb.py" "${UNSHARDED}" \
        --save-path "${SAVE_PATH}" --step "${STEP}" --arm "${ARM_NAME}" || \
        echo "WARN: log_eval_to_wandb.py skipped/failed (eval JSONs still saved locally)"
fi
echo "=== [${ARM_NAME}] COMPLETE ==="
