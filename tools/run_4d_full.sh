#!/usr/bin/env bash
# Archived SCMF + PCF recipe, following experiment_reports/FINAL_MODEL_ep10.md section 5.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
py="${PYTHON:-python}"
wd="${WORK_DIR:-work_dirs/priorocc_4d_full}"
init="${INIT:-ckpts/priorocc-singleframe-ep21_4dcompat.pth}"
base=projects/configs/priorocc/priorocc-4d-r50-final-p1
prefix=data/nuscenes/bevdetv2-nuscenes_infos
fail() { echo "$*" >&2; exit 1; }
require_file() { [[ -s "$1" ]] || fail "Missing or empty file $1"; }
train_full() {
    local phase="$1" start="$2" max=8 cfg="$base.py"
    local args=(--work-dir "$wd" --seed 0 --gpu-id 0)
    local opts=(device=cuda cudnn_benchmark=True data.samples_per_gpu=2 data.workers_per_gpu=4)
    require_file "${prefix}_train_forecast.pkl"
    if [[ "$phase" == 2 ]]; then
        max=10
        cfg="$base-depth.py"
    fi
    if [[ "$start" == 0 ]]; then
        require_file "$init"
        opts+=("load_from=$init")
    else
        require_file "$wd/epoch_$start.pth"
        args+=(--resume-from "$wd/epoch_$start.pth")
        opts+=(load_from=None)
    fi
    "$py" tools/train.py "$cfg" "${args[@]}" --cfg-options "${opts[@]}" "runner.max_epochs=$max"
}
case "${1:-help}" in
    help|-h|--help)
        echo "Archived full model, 1/2/3 s. Use run_4d_next.sh for Next."
        echo "Usage: bash tools/run_4d_full.sh prepare | train | resume | eval [limit=0] [checkpoint]"
        ;;
    prepare)
        if [[ ! -e "${prefix}_train_forecast.pkl" && ! -e "${prefix}_val_forecast.pkl" ]]; then
            require_file "${prefix}_train.pkl"
            require_file "${prefix}_val.pkl"
            "$py" tools/create_4d_forecast_infos.py --root-path data/nuscenes --legacy
        fi
        require_file "${prefix}_train_forecast.pkl"
        require_file "${prefix}_val_forecast.pkl"
        ;;
    train|resume)
        last=0
        for i in 10 9 8 7 6 5 4 3 2 1; do
            if [[ -e "$wd/epoch_$i.pth" ]]; then last="$i"; break; fi
        done
        if [[ "$1" == train ]]; then
            if [[ -e "$wd/latest.pth" ]] || compgen -G "$wd/epoch_*.pth" >/dev/null; then
                fail "Checkpoints exist. Use resume or a different WORK_DIR."
            fi
        elif [[ "$last" == 0 ]]; then
            fail "No training checkpoint in $wd"
        fi
        [[ "$last" != 10 ]] || fail "Training is complete. Use eval."
        if (( last < 8 )); then
            train_full 1 "$last"
            last=8
        fi
        train_full 2 "$last"
        ;;
    eval)
        limit="${2:-0}"
        [[ "$limit" =~ ^(0|[1-9][0-9]*)$ ]] || fail "Expected a nonnegative integer limit"
        default="$wd/epoch_10_ema.pth"
        [[ -e "$default" ]] || default=released_ckpts/final-p1-depth_phase2_ep10_ema.pth
        ckpt="${3:-$default}"
        require_file "$ckpt"
        require_file "${prefix}_val_forecast.pkl"
        mkdir -p "$wd"
        exec "$py" tools/eval/eval_b_baseline.py "$ckpt" --cfg "$base-depth.py" --limit "$limit" \
            --report "$wd/$(basename "$ckpt" .pth)_val_${limit}.json"
        ;;
    *) fail "Unknown command $1. Use help." ;;
esac
