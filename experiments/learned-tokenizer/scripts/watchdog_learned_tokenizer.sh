#!/bin/bash
# BlueVela SLURM auto-resubmit & auto-eval watchdog for Learned-Tokenizer 400M 32B runs.
#
# Monitors each tracked arm:
#   - If cur_step >= target_steps: marks arm DONE and (if --auto-eval) submits 1-GPU canonical Avg11 + shared BPB eval!
#   - If cur_step < target_steps AND no job named <arm> is R/PD/CG in squeue: auto-resubmits it on its
#     configured GPU count & partition (resuming seamlessly via load_args.load_path!).
#
# Usage (run inside tmux/screen on login node, or via cron with --once):
#   experiments/learned-tokenizer/scripts/watchdog_learned_tokenizer.sh --dry-run --once
#   experiments/learned-tokenizer/scripts/watchdog_learned_tokenizer.sh --interval 300 --eval-partition gpu-mid
#
# Override arm GPU/partition layout by editing ARMS below or passing --arms-file <file>.

set -uo pipefail

DRY_RUN=0
ONCE=0
AUTO_EVAL=1
INTERVAL=300
EVAL_PARTITION="gpu-mid"
EVAL_QOS=""
ARMS_FILE=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)        DRY_RUN=1; shift ;;
        --once)           ONCE=1; shift ;;
        --no-eval)        AUTO_EVAL=0; shift ;;
        --interval)       INTERVAL="$2"; shift 2 ;;
        --eval-partition) EVAL_PARTITION="$2"; shift 2 ;;
        --eval-qos)       EVAL_QOS="$2"; shift 2 ;;
        --arms-file)      ARMS_FILE="$2"; shift 2 ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
SUBMIT_TRAIN="${SCRIPT_DIR}/submit_learned_tokenizer.sh"
SUBMIT_EVAL="${SCRIPT_DIR}/submit_eval_learned_tokenizer.sh"
LOG_FILE="${HOME}/slurm_logs/lt_watchdog.log"
mkdir -p "${HOME}/slurm_logs"

# Format: config_relpath | gpus | partition | qos | walltime
# Matches the exact active Wave 1 + Wave 2 GPU allocation so resumed checkpoints keep identical world_size!
DEFAULT_ARMS=(
    "configs/learned_tokenizer/lt_400M_bpe_cl100k.yml|8|gpu-mid||48:00:00"
    "configs/learned_tokenizer/lt_400M_compact4k_conv_s1.yml|8|gpu-mid||48:00:00"
    "configs/learned_tokenizer/lt_400M_compact4k_s2_hybrid.yml|4|gpu-mid||48:00:00"
    "configs/learned_tokenizer/lt_400M_compact4k_s4_pyramid.yml|4|gpu-mid||48:00:00"
    "configs/learned_tokenizer/lt_400M_compact4k_s2_hybrid_8g32B.yml|8|gpu-mid||48:00:00"
    "configs/learned_tokenizer/lt_400M_compact4k_s4_pyramid_8g32B.yml|8|gpu-mid||48:00:00"
    "configs/learned_tokenizer/lt_400M_compact4k_s4_fsq16k_pyramid.yml|8|gpu-mid||48:00:00"
    "configs/learned_tokenizer/lt_400M_byte_s4_hybrid_unet.yml|8|gpu-high|slurm_grp_ebm_high_1n|48:00:00"
)

if [[ -n "$ARMS_FILE" ]]; then
    mapfile -t ARMS < <(grep -vE '^\s*(#|$)' "$ARMS_FILE")
else
    ARMS=("${DEFAULT_ARMS[@]}")
fi

log() {
    local msg="[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] $*"
    echo "$msg" | tee -a "$LOG_FILE"
}

check_once() {
    cd "$REPO"
    local active_jobs
    active_jobs=$(squeue -u "$USER" -h -o "%j %t %i" 2>/dev/null || true)

    local all_done=1
    log "=== Watchdog sweep (${#ARMS[@]} arms, dry_run=${DRY_RUN}, auto_eval=${AUTO_EVAL}, eval_part=${EVAL_PARTITION}) ==="

    for row in "${ARMS[@]}"; do
        IFS='|' read -r cfg_rel gpus part qos wall <<< "$row"
        local cfg="${REPO}/${cfg_rel}"
        local arm
        arm=$(basename "$cfg" .yml)
        local save_path target_steps
        save_path=$(awk '/save_path:/ {print $2; exit}' "$cfg" | tr -d '"'\''')
        target_steps=$(awk '/num_training_steps:/ {print $2; exit}' "$cfg")

        local cur_step=0
        if [[ -f "${save_path}/latest_checkpointed_iteration.json" ]]; then
            cur_step=$(python3 -c "import json; print(json.load(open('${save_path}/latest_checkpointed_iteration.json'))['latest_checkpointed_iteration'])" 2>/dev/null || echo 0)
        fi

        local train_line eval_line
        train_line=$(awk -v n="$arm" '$1==n {print $2"("$3")"; exit}' <<< "$active_jobs")
        eval_line=$(awk -v n="ev_${arm}" '$1==n {print $2"("$3")"; exit}' <<< "$active_jobs")

        if [[ "$cur_step" -ge "$target_steps" ]]; then
            local ud="${save_path}/unsharded_step${cur_step}"
            if ls "${ud}"/harness_results*.json >/dev/null 2>&1; then
                log "  [DONE+EVAL] ${arm}: step ${cur_step}/${target_steps} (results ready)"
            elif [[ -n "$eval_line" ]]; then
                log "  [DONE|EVQ ] ${arm}: step ${cur_step}/${target_steps} (eval ${eval_line})"
                all_done=0
            elif [[ "$AUTO_EVAL" -eq 1 ]]; then
                all_done=0
                if [[ "$DRY_RUN" -eq 1 ]]; then
                    log "  [DRY-EVAL ] ${arm}: would submit 1-GPU eval at step ${cur_step} on ${EVAL_PARTITION}"
                else
                    log "  [SUB-EVAL ] ${arm}: finished ${cur_step}/${target_steps} -> submitting 1-GPU eval on ${EVAL_PARTITION}"
                    "$SUBMIT_EVAL" "$save_path" "$cur_step" "$EVAL_PARTITION" "" "$EVAL_QOS" >> "$LOG_FILE" 2>&1 || log "  [WARN] eval submit failed for ${arm}"
                    sleep 4
                fi
            else
                log "  [DONE     ] ${arm}: step ${cur_step}/${target_steps}"
            fi
            continue
        fi

        all_done=0
        if [[ -n "$train_line" ]]; then
            log "  [ACTIVE   ] ${arm}: step ${cur_step}/${target_steps} (${train_line}, ${gpus}g ${part})"
        else
            if [[ "$DRY_RUN" -eq 1 ]]; then
                log "  [DRY-RESUB] ${arm}: step ${cur_step}/${target_steps} NOT in queue -> would resubmit ${gpus}g ${part} ${qos:+qos=$qos}"
            else
                log "  [RESUBMIT ] ${arm}: step ${cur_step}/${target_steps} NOT in queue -> resubmitting ${gpus}g ${part} ${qos:+qos=$qos}"
                "$SUBMIT_TRAIN" "$cfg_rel" "$gpus" 1 "$part" "$qos" "$wall" >> "$LOG_FILE" 2>&1 || log "  [WARN] train resubmit failed for ${arm}"
                sleep 2
            fi
        fi
    done

    # Auto-collect, log evals to W&B, and push any newly landed eval JSONs (serialized on login node -> zero git race!)
    if [[ "$DRY_RUN" -eq 0 ]] && [[ "$AUTO_EVAL" -eq 1 ]]; then
        "${SCRIPT_DIR}/collect_results_for_git.sh" >> "$LOG_FILE" 2>&1 || log "  [WARN] collect_results_for_git.sh failed"
    fi

    [[ "$all_done" -eq 1 ]] && return 0 || return 1
}

if [[ "$ONCE" -eq 1 ]]; then
    check_once || true
    exit 0
fi

while true; do
    if check_once; then
        log "All tracked arms are DONE and evaluated. Watchdog exiting cleanly."
        exit 0
    fi
    sleep "$INTERVAL"
done
