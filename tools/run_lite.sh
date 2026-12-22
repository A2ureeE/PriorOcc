#!/usr/bin/env bash
# From a configured PriorOcc Linux environment. All paths relative to repo root.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
cfg=projects/configs/priorocc/priorocc-4d-r50-lite.py
old=projects/configs/priorocc/priorocc-4d-r50-final-p1-depth.py
init="${INIT:-released_ckpts/final-p1-depth_phase2_ep10_ema.pth}"
wd="${WORK_DIR:-work_dirs/priorocc_lite_2s}"
mode="${1:-help}"
case "$mode" in
  train-surface|train-current|train-prior|train-global|compare-prior|study)
    cfg=projects/configs/priorocc/priorocc-4d-r50-prior.py
    wd="${WORK_DIR:-work_dirs/priorocc_prior_2s}"
    ;;
esac
case "$mode" in
  verify)
    python tools/eval/eval_b_baseline.py "$init" --cfg "$old" --verify-reuse --limit "${2:-40}"
    ;;
  stream)
    python tools/eval/eval_b_baseline.py "$init" --cfg "$old" --reuse --profile --limit "${2:-300}"
    ;;
  train|train-global|train-surface|train-current|train-prior|train-no-direct|train-no-change|train-plus)
    options=(device=cuda "load_from=$init")
    if [[ "$mode" == train-global ]]; then
      wd="${wd}_global"
      cfg=projects/configs/priorocc/priorocc-4d-r50-global.py
    elif [[ "$mode" == train-surface ]]; then
      wd="${wd}_surface"
      options+=(model.align_weight=0.0 model.transport_weight=0.0)
    elif [[ "$mode" == train-current ]]; then
      wd="${wd}_current"
      options+=(model.transport_weight=0.0)
    fi
    if [[ "$mode" == train-no-direct ]]; then
      wd="${wd}_no_direct"
      options+=(model.direct_prior=False)
    fi
    if [[ "$mode" == train-no-change ]]; then
      wd="${wd}_no_change"
      options+=(model.change_extra=0.0)
    elif [[ "$mode" == train-plus ]]; then
      wd="${wd}_plus"
      cfg=projects/configs/priorocc/priorocc-4d-r50-ep10-plus.py
    fi
    test -f "$init" || { echo "Missing initialization checkpoint: $init" >&2; exit 1; }
    python tools/train.py "$cfg" --seed 0 --gpu-id 0 --work-dir "$wd" \
      --cfg-options "${options[@]}"
    ;;
  study)
    limit="${2:-600}"
    epoch="${EPOCH:-6}"
    reports=()
    for tag in lite surface current prior global; do
      folder="${wd}_${tag}"
      variant=prior
      case "$tag" in
        lite) folder="${LITE_DIR:-work_dirs/priorocc_lite_2s}"; variant=lite ;;
        prior) folder="$wd" ;;
        global) variant=global ;;
      esac
      ckpt="$folder/epoch_${epoch}_ema.pth"
      test -f "$ckpt" || { echo "Missing $ckpt" >&2; exit 1; }
      report="$folder/study_${epoch}_${limit}.json"
      python tools/eval/eval_b_baseline.py "$ckpt" --forecast-history --limit "$limit" \
        --cfg "projects/configs/priorocc/priorocc-4d-r50-${variant}.py" --report "$report"
      reports+=("$report")
    done
    python tools/eval/check_4d.py --study "${reports[@]}"
    ;;
  compare|compare-prior)
    lite="${2:?Pass an EMA checkpoint from the Lite run}"
    limit="${3:-0}"
    mkdir -p "$wd"
    eval_one() {
      local name="$1"
      shift
      python tools/eval/eval_b_baseline.py "$@" --limit "$limit" --forecast-history --report "$wd/${name}_${limit}.json" \
        | tee "$wd/${name}_${limit}.txt"
    }
    eval_one ep10 "$init" --cfg "$old" --profile --legacy-on-2s
    eval_one lite "$lite" --cfg "$cfg" --profile
    eval_one no_direct "$lite" --cfg "$cfg" --no-direct-prior
    eval_one ego_only "$lite" --cfg "$cfg" --ego-only
    if [[ "$mode" == compare-prior ]]; then
      eval_one shifted "$lite" --cfg "$cfg" --shift-prior
      python tools/eval/check_4d.py --diagnose "$wd"/{lite,ep10,shifted,no_direct,ego_only}_"$limit".json
    fi
    if [[ "$limit" == 0 ]]; then
      python tools/eval/check_4d.py "$wd/ep10_${limit}.json" "$wd/lite_${limit}.json"
    fi
    ;;
  *)
    echo "Usage: bash tools/run_lite.sh verify | stream | train | train-no-direct | train-no-change | train-plus | train-surface | train-current | train-prior | train-global | study [limit] | compare[-prior] EMA [limit=0]"
    exit 2
    ;;
esac
