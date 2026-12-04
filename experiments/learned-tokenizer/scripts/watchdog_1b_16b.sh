#!/bin/bash
# BlueVela SLURM monitor, auto-resubmit, and auto-eval watchdog for the 1B / 16B-token suite.
#
# What it does every --interval seconds (default 180s):
#   1. Checks each tracked 1B arm in priority order:
#      - Reads latest_checkpointed_iteration.json vs num_training_steps from its YAML.
#      - If cur_step >= target_steps:
#          * Marks DONE; if --auto-eval and harness_results*.json is missing and ev_<arm> is
#            not in squeue, automatically submits a 1-GPU eval job!
#      - If cur_step < target_steps and <arm> is NOT in squeue (e.g., evicted/preempted/failed):
#          * Respects --max-active-train (default 2 = 32 GPUs) so queued/running jobs stay within quota.
#          * Tracks consecutive stalls at the exact same cur_step (halts arm after --max-stalls=3
#            so a hard bug never causes an infinite resubmit loop!).
#          * Otherwise resubmits via submit_learned_tokenizer.sh (auto-resumes via load_args!).
#
# Usage (run in tmux/screen or with nohup on a BlueVela login node):
#   bash experiments/learned-tokenizer/scripts/watchdog_1b_16b.sh --dry-run --once
#   nohup bash experiments/learned-tokenizer/scripts/watchdog_1b_16b.sh --interval 180 \
#       --max-active-train 2 --eval-partition gpu-low --eval-qos burst \
#       > ~/slurm_logs/watchdog_1b_nohup.log 2>&1 &

set -uo pipefail

DRY_RUN=0
ONCE=0
AUTO_EVAL=1
INTERVAL=180
MAX_ACTIVE_TRAIN=2
MAX_STALLS=3
EVAL_PARTITION="gpu-low"
EVAL_QOS="burst"
ARMS_FILE=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)          DRY_RUN=1; shift ;;
        --once)             ONCE=1; shift ;;
        --no-eval)          AUTO_EVAL=0; shift ;;
        --interval)         INTERVAL="$2"; shift 2 ;;
        --max-active-train) MAX_ACTIVE_TRAIN="$2"; shift 2 ;;
        --max-stalls)       MAX_STALLS="$2"; shift 2 ;;
        --eval-partition)   EVAL_PARTITION="$2"; shift 2 ;;
        --eval-qos)         EVAL_QOS="$2"; shift 2 ;;
        --arms-file)        ARMS_FILE="$2"; shift 2 ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
SUBMIT_TRAIN="${SCRIPT_DIR}/submit_learned_tokenizer.sh"
SUBMIT_EVAL="${SCRIPT_DIR}/submit_eval_learned_tokenizer.sh"
LOG_FILE="${HOME}/slurm_logs/lt_watchdog_1b.log"
STATE_DIR="${HOME}/slurm_logs/.lt_watchdog_1b_state"
mkdir -p "${HOME}/slurm_logs" "$STATE_DIR"

# Format: config_relpath | gpus_per_node | nodes | partition | qos | walltime
# Ordered by priority: completed arms are skipped/evaluated first, then remaining arms fill up to MAX_ACTIVE_TRAIN.
DEFAULT_ARMS=(
    "configs/learned_tokenizer/lt_1B_bpe_cl100k_16B.yml|8|2|gpu-mid|slurm_grp_ebm_medium|24:00:00"
    "configs/learned_tokenizer/lt_1B_compact4k_conv_s1_16B.yml|8|2|gpu-mid|slurm_grp_ebm_medium|24:00:00"
    "configs/learned_tokenizer/lt_1B_bpe_cl100k_factorized_16B.yml|8|2|gpu-mid|slurm_grp_ebm_medium|24:00:00"
    "configs/learned_tokenizer/lt_1B_bpe_cl100k_s2_crossattn_16B.yml|8|2|gpu-mid|slurm_grp_ebm_medium|24:00:00"
    "configs/learned_tokenizer/lt_1B_byte_s4_hybrid_unet_16B.yml|8|2|gpu-mid|slurm_grp_ebm_medium|24:00:00"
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

read_cur_step() {
    local save_path="$1"
    local ckpt_json="${save_path}/latest_checkpointed_iteration.json"
    if [[ -f "$ckpt_json" ]]; then
        python3 -c "import json,sys; print(int(json.load(open(sys.argv[1]))['latest_checkpointed_iteration']))" "$ckpt_json" 2>/dev/null || echo 0
    else
        echo 0
    fi
}

check_once() {
    cd "$REPO"
    local active_jobs
    active_jobs=$(squeue -u "$USER" -h -o "%j %t %i" 2>/dev/null || true)

    # Count how many tracked 1B training jobs are currently R/PD/CG/CF in squeue
    local active_train_count=0
    for row in "${ARMS[@]}"; do
        IFS='|' read -r cfg_rel _ _ _ _ _ <<< "$row"
        local arm
        arm=$(basename "$cfg_rel" .yml)
        if awk -v n="$arm" '$1==n {found=1} END {exit !found}' <<< "$active_jobs"; then
            active_train_count=$((active_train_count + 1))
        fi
    done

    local all_done=1
    log "=== 1B Watchdog sweep (${#ARMS[@]} arms, active_train=${active_train_count}/${MAX_ACTIVE_TRAIN}, dry_run=${DRY_RUN}) ==="

    for row in "${ARMS[@]}"; do
        IFS='|' read -r cfg_rel gpus nodes part qos wall <<< "$row"
        local cfg="${REPO}/${cfg_rel}"
        if [[ ! -f "$cfg" ]]; then
            log "  [MISSING  ] ${cfg_rel} not found (run git pull?)"
            all_done=0
            continue
        fi
        local arm save_path target_steps cur_step
        arm=$(basename "$cfg" .yml)
        save_path=$(awk '/save_path:/ {print $2; exit}' "$cfg" | tr -d '"'\''')
        target_steps=$(awk '/num_training_steps:/ {print $2; exit}' "$cfg")
        cur_step=$(read_cur_step "$save_path")

        local train_line eval_line
        train_line=$(awk -v n="$arm" '$1==n {print $2"("$3")"; exit}' <<< "$active_jobs")
        eval_line=$(awk -v n="ev_${arm}" '$1==n {print $2"("$3")"; exit}' <<< "$active_jobs")

        # 1) Finished training -> handle eval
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
                    log "  [DRY-EVAL ] ${arm}: would submit 1-GPU eval at step ${cur_step} on ${EVAL_PARTITION} (${EVAL_QOS})"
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

        # 2) Currently running or pending in SLURM
        if [[ -n "$train_line" ]]; then
            log "  [ACTIVE   ] ${arm}: step ${cur_step}/${target_steps} (${train_line}, ${nodes}x${gpus}g ${part})"
            # Update last observed step while active (clears stall counter if progress was made)
            local st_file="${STATE_DIR}/${arm}.state"
            if [[ -f "$st_file" ]]; then
                read -r prev_step prev_stalls < "$st_file" || true
                if [[ "$cur_step" -gt "${prev_step:-0}" ]]; then
                    echo "${cur_step} 0" > "$st_file"
                fi
            fi
            continue
        fi

        # 3) Not in squeue & unfinished -> check stall guard & concurrency cap before resubmitting
        local st_file="${STATE_DIR}/${arm}.state"
        local prev_step=-1 prev_stalls=0
        if [[ -f "$st_file" ]]; then
            read -r prev_step prev_stalls < "$st_file" || true
        fi
        if [[ "$cur_step" -eq "$prev_step" ]]; then
            if [[ "$prev_stalls" -ge "$MAX_STALLS" ]]; then
                log "  [HALTED   ] ${arm}: stuck at step ${cur_step}/${target_steps} after ${prev_stalls} resubmits — inspect ~/slurm_logs/${arm}_*.err (rm ${st_file} to reset)"
                continue
            fi
            prev_stalls=$((prev_stalls + 1))
        else
            prev_stalls=1
        fi

        if [[ "$active_train_count" -ge "$MAX_ACTIVE_TRAIN" ]]; then
            log "  [QUEUED   ] ${arm}: step ${cur_step}/${target_steps} waiting for slot (active=${active_train_count}/${MAX_ACTIVE_TRAIN})"
            continue
        fi

        if [[ "$DRY_RUN" -eq 1 ]]; then
            log "  [DRY-RESUB] ${arm}: step ${cur_step}/${target_steps} NOT in queue -> would submit ${nodes}x${gpus}g ${part} qos=${qos} (attempt ${prev_stalls}/${MAX_STALLS})"
            active_train_count=$((active_train_count + 1))
        else
            log "  [RESUBMIT ] ${arm}: step ${cur_step}/${target_steps} NOT in queue -> submitting ${nodes}x${gpus}g ${part} qos=${qos} (attempt ${prev_stalls}/${MAX_STALLS})"
            if "$SUBMIT_TRAIN" "$cfg_rel" "$gpus" "$nodes" "$part" "$qos" "$wall" >> "$LOG_FILE" 2>&1; then
                echo "${cur_step} ${prev_stalls}" > "$st_file"
                active_train_count=$((active_train_count + 1))
                sleep 3
            else
                log "  [WARN] train resubmit failed for ${arm}"
            fi
        fi
    done

    [[ "$all_done" -eq 1 ]] && return 0 || return 1
}

if [[ "$ONCE" -eq 1 ]]; then
    check_once || true
    exit 0
fi

while true; do
    if check_once; then
        log "All tracked 1B arms are DONE and evaluated. Watchdog exiting cleanly."
        exit 0
    fi
    sleep "$INTERVAL"
done
