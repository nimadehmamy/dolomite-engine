#!/bin/bash
# BlueVela SLURM monitor, auto-resubmit, AND parallel milestone cooldown+eval watchdog for 400M / 100B runs.
#
# Every --interval seconds (default 180s), this login-node watchdog:
#   1. Keeps up to --max-active-train (default 3 = 24 GPUs) main 8-GPU 100B runs active,
#      auto-resubmitting evicted/preempted jobs from latest_checkpointed_iteration.json
#      (with a --max-stalls=3 guard so a hard bug never infinite-loops).
#   2. Scans <save_path>/milestones/tok* for EVERY tracked 100B arm:
#      Whenever a 56B, 84B, or 100B milestone checkpoint appears on disk (even while the main
#      8-GPU run is still cruising to 100B!), automatically submits a parallel 1-GPU (or --cd-gpus)
#      WSD cosine cooldown + full evaluation job via launch_cooldown_and_eval.sh!
#   3. Also auto-resubmits any evicted cooldown+eval job cleanly from its mid-cooldown checkpoint!
#   4. Ignores DependencyNeverSatisfied jobs when checking squeue.
#
# Usage (login node, inside tmux or via nohup):
#   bash experiments/learned-tokenizer/scripts/watchdog_400m_100b.sh --dry-run --once
#   nohup bash experiments/learned-tokenizer/scripts/watchdog_400m_100b.sh \
#       --interval 180 --max-active-train 3 --cd-gpus 1 --max-active-cd 4 \
#       --cd-partition gpu-mid --cd-qos slurm_grp_ebm_medium \
#       > ~/slurm_logs/watchdog_100b_nohup.log 2>&1 &

set -uo pipefail

DRY_RUN=0
ONCE=0
INTERVAL=180
MAX_ACTIVE_TRAIN=3
MAX_ACTIVE_CD=4
MAX_STALLS=3
CD_GPUS=1
CD_TOKENS_B=6.0
CD_PARTITION="gpu-mid"
CD_QOS="slurm_grp_ebm_medium"
CD_WALLTIME="24:00:00"
ARMS_FILE=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)          DRY_RUN=1; shift ;;
        --once)             ONCE=1; shift ;;
        --interval)         INTERVAL="$2"; shift 2 ;;
        --max-active-train) MAX_ACTIVE_TRAIN="$2"; shift 2 ;;
        --max-active-cd)    MAX_ACTIVE_CD="$2"; shift 2 ;;
        --max-stalls)       MAX_STALLS="$2"; shift 2 ;;
        --cd-gpus)          CD_GPUS="$2"; shift 2 ;;
        --cd-tokens-b)      CD_TOKENS_B="$2"; shift 2 ;;
        --cd-partition)     CD_PARTITION="$2"; shift 2 ;;
        --cd-qos)           CD_QOS="$2"; shift 2 ;;
        --cd-walltime)      CD_WALLTIME="$2"; shift 2 ;;
        --arms-file)        ARMS_FILE="$2"; shift 2 ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
SUBMIT_TRAIN="${SCRIPT_DIR}/submit_learned_tokenizer.sh"
LAUNCH_CD="${SCRIPT_DIR}/launch_cooldown_and_eval.sh"
LOG_FILE="${HOME}/slurm_logs/lt_watchdog_100b.log"
STATE_DIR="${HOME}/slurm_logs/.lt_watchdog_100b_state"
mkdir -p "${HOME}/slurm_logs" "$STATE_DIR"

# Format: config_relpath | gpus_per_node | nodes | partition | qos | walltime
# Priority order: core 4-way scientific comparison first, then pure-byte s4 & s8!
DEFAULT_ARMS=(
    "configs/learned_tokenizer/lt_400M_bpe_cl100k_100B.yml|8|1|gpu-mid|slurm_grp_ebm_medium|48:00:00"
    "configs/learned_tokenizer/lt_400M_compact4k_conv_s1_100B.yml|8|1|gpu-mid|slurm_grp_ebm_medium|48:00:00"
    "configs/learned_tokenizer/lt_400M_bpe_cl100k_s2_crossattn_100B.yml|8|1|gpu-mid|slurm_grp_ebm_medium|48:00:00"
    "configs/learned_tokenizer/lt_400M_bpe_cl100k_factorized_100B.yml|8|1|gpu-mid|slurm_grp_ebm_medium|48:00:00"
    "configs/learned_tokenizer/lt_400M_byte_s4_hybrid_unet_100B.yml|8|1|gpu-mid|slurm_grp_ebm_medium|48:00:00"
    "configs/learned_tokenizer/lt_400M_byte_s8_crossattn_100B.yml|8|1|gpu-mid|slurm_grp_ebm_medium|48:00:00"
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
    active_jobs=$(squeue -u "$USER" -h -o "%j %t %i %R" 2>/dev/null | awk '$4 !~ /DependencyNeverSatisfied/' || true)

    local active_train_count=0
    local active_cd_count=0
    for row in "${ARMS[@]}"; do
        IFS='|' read -r cfg_rel _ _ _ _ _ <<< "$row"
        local arm
        arm=$(basename "$cfg_rel" .yml)
        if awk -v n="$arm" '$1==n {found=1} END {exit !found}' <<< "$active_jobs"; then
            active_train_count=$((active_train_count + 1))
        fi
    done
    active_cd_count=$(awk '$1 ~ /^cd_lt_400M_/ {c++} END {print c+0}' <<< "$active_jobs")

    local all_done=1
    log "=== 100B Watchdog sweep (${#ARMS[@]} arms, train=${active_train_count}/${MAX_ACTIVE_TRAIN}, cd=${active_cd_count}/${MAX_ACTIVE_CD}, dry_run=${DRY_RUN}) ==="

    for row in "${ARMS[@]}"; do
        IFS='|' read -r cfg_rel gpus nodes part qos wall <<< "$row"
        local cfg="${REPO}/${cfg_rel}"
        if [[ ! -f "$cfg" ]]; then
            log "  [MISSING  ] ${cfg_rel} not found"
            all_done=0
            continue
        fi
        local arm save_path target_steps cur_step total_main_gpus
        arm=$(basename "$cfg" .yml)
        save_path=$(awk '/save_path:/ {print $2; exit}' "$cfg" | tr -d '"'\''')
        target_steps=$(awk '/num_training_steps:/ {print $2; exit}' "$cfg")
        cur_step=$(read_cur_step "$save_path")
        total_main_gpus=$((gpus * nodes))

        local train_line
        train_line=$(awk -v n="$arm" '$1==n {print $2"("$3")"; exit}' <<< "$active_jobs")

        # --- A) Main 100B plateau training management ---
        if [[ "$cur_step" -ge "$target_steps" ]]; then
            log "  [MAIN-DONE] ${arm}: step ${cur_step}/${target_steps}"
        else
            all_done=0
            if [[ -n "$train_line" ]]; then
                log "  [ACTIVE   ] ${arm}: step ${cur_step}/${target_steps} (${train_line}, ${nodes}x${gpus}g ${part})"
                local st_file="${STATE_DIR}/${arm}.state"
                if [[ -f "$st_file" ]]; then
                    read -r prev_step prev_stalls < "$st_file" || true
                    [[ "$cur_step" -gt "${prev_step:-0}" ]] && echo "${cur_step} 0" > "$st_file"
                fi
            else
                local st_file="${STATE_DIR}/${arm}.state"
                local prev_step=-1 prev_stalls=0
                [[ -f "$st_file" ]] && read -r prev_step prev_stalls < "$st_file" || true
                if [[ "$cur_step" -eq "$prev_step" ]] && [[ "$prev_stalls" -ge "$MAX_STALLS" ]]; then
                    log "  [HALTED   ] ${arm}: stuck at step ${cur_step}/${target_steps} after ${prev_stalls} resubmits (rm ${st_file} to reset)"
                elif [[ "$active_train_count" -ge "$MAX_ACTIVE_TRAIN" ]]; then
                    log "  [QUEUED   ] ${arm}: step ${cur_step}/${target_steps} waiting for train slot (${active_train_count}/${MAX_ACTIVE_TRAIN})"
                else
                    local next_stalls=1
                    [[ "$cur_step" -eq "$prev_step" ]] && next_stalls=$((prev_stalls + 1))
                    if [[ "$DRY_RUN" -eq 1 ]]; then
                        log "  [DRY-MAIN ] ${arm}: step ${cur_step}/${target_steps} -> would submit ${nodes}x${gpus}g ${part} qos=${qos} (attempt ${next_stalls}/${MAX_STALLS})"
                        active_train_count=$((active_train_count + 1))
                    else
                        log "  [SUB-MAIN ] ${arm}: step ${cur_step}/${target_steps} -> submitting ${nodes}x${gpus}g ${part} qos=${qos} (attempt ${next_stalls}/${MAX_STALLS})"
                        if AUTO_COOLDOWN_ON_MILESTONE=1 COOLDOWN_GPUS="$CD_GPUS" COOLDOWN_TOKENS_B="$CD_TOKENS_B" COOLDOWN_PARTITION="$CD_PARTITION" COOLDOWN_QOS="$CD_QOS" \
                            "$SUBMIT_TRAIN" "$cfg_rel" "$gpus" "$nodes" "$part" "$qos" "$wall" >> "$LOG_FILE" 2>&1; then
                            echo "${cur_step} ${next_stalls}" > "$st_file"
                            active_train_count=$((active_train_count + 1))
                            sleep 3
                        else
                            log "  [WARN] train submit failed for ${arm}"
                        fi
                    fi
                fi
            fi
        fi

        # --- B) Parallel milestone cooldown + eval scan (56B / 84B / 100B) ---
        local mdir="${save_path}/milestones"
        if [[ -d "$mdir" ]]; then
            for mpath in "${mdir}"/tok*B_step*; do
                [[ -d "$mpath" ]] || continue
                local mbase raw_tok mstep
                mbase=$(basename "$mpath")
                raw_tok=$(sed -nE 's/^tok([0-9.]+B)_step([0-9]+)_.*/\1/p' <<< "$mbase")
                mstep=$(sed -nE 's/^tok([0-9.]+B)_step([0-9]+)_.*/\2/p' <<< "$mbase")
                [[ -n "$raw_tok" && -n "$mstep" ]] || continue

                # Resolve canonical cooldown dir & job name via dry-run helper logic
                local cd_tag
                cd_tag=$(python3 - "$cfg" "$raw_tok" <<'PY'
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1]))
bpt = float(cfg["model_args"]["pretrained_config"].get("bytes_per_token", 4.4105))
val = float(sys.argv[2].rstrip("Bb")) * bpt / 4.4105
for canon in (28, 56, 84, 100):
    if abs(val - canon) <= 1.5:
        val = canon
        break
print(f"{int(round(val))}B")
PY
)
                local cd_arm="${arm}_cd${cd_tag}"
                local cd_save="${save_path}/cooldowns/${cd_arm}"
                local cd_jname="cd_${cd_arm}"
                local cd_line
                cd_line=$(awk -v n="$cd_jname" '$1==n {print $2"("$3")"; exit}' <<< "$active_jobs")

                if ls "${cd_save}"/unsharded_step*/harness_results*.json >/dev/null 2>&1; then
                    log "    [CD-DONE] ${cd_arm} (step ${mstep} -> cooled & evaluated)"
                    continue
                fi
                all_done=0
                if [[ -n "$cd_line" ]]; then
                    log "    [CD-ACTV] ${cd_arm} (${cd_line}, ${CD_GPUS}g ${CD_PARTITION})"
                    continue
                fi
                if [[ "$active_cd_count" -ge "$MAX_ACTIVE_CD" ]]; then
                    log "    [CD-WAIT] ${cd_arm} (step ${mstep}) waiting for cooldown slot (${active_cd_count}/${MAX_ACTIVE_CD})"
                    continue
                fi
                if [[ "$DRY_RUN" -eq 1 ]]; then
                    log "    [DRY-CD ] ${cd_arm}: would submit ${CD_GPUS}g cooldown+eval (${CD_TOKENS_B}B tok, ${CD_PARTITION})"
                    active_cd_count=$((active_cd_count + 1))
                else
                    log "    [SUB-CD ] ${cd_arm}: submitting ${CD_GPUS}g parallel cooldown+eval from ${mbase}"
                    if "$LAUNCH_CD" "$cfg" "$mpath" "$mstep" "$raw_tok" \
                        --cd-gpus "$CD_GPUS" --main-gpus "$total_main_gpus" \
                        --cd-tokens-b "$CD_TOKENS_B" --partition "$CD_PARTITION" \
                        --qos "$CD_QOS" --walltime "$CD_WALLTIME" >> "$LOG_FILE" 2>&1; then
                        active_cd_count=$((active_cd_count + 1))
                        sleep 3
                    else
                        log "    [WARN] cooldown submit failed for ${cd_arm}"
                    fi
                fi
            done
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
        log "All 100B arms and all milestone cooldown+evals are DONE. Watchdog exiting cleanly."
        exit 0
    fi
    sleep "$INTERVAL"
done
