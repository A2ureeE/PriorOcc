#!/usr/bin/env bash
# Single-GPU, same anchors, same camera history, same initialization.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
init="${INIT:-released_ckpts/final-p1-depth_phase2_ep10_ema.pth}"
wd="${WORK_DIR:-work_dirs/priorocc_track_2s}"
v2="${V2_DIR:-work_dirs/priorocc_prior_2s}"
cfg=projects/configs/priorocc/priorocc-4d-r50
epoch="${EPOCH:-6}"
seed="${SEED:-0}"

train_one() {
  local variant="$1" folder="$2"
  shift 2
  test -f "$init" || { echo "Missing ep10 checkpoint $init" >&2; exit 1; }
  python tools/train.py "$cfg-$variant.py" --seed "$seed" --gpu-id 0 --work-dir "$folder" \
    --cfg-options device=cuda "load_from=$init" "$@"
}

evaluate() {
  local name="$1" variant="$2" ckpt="$3"
  shift 3
  test -f "$ckpt" || { echo "Missing $ckpt" >&2; exit 1; }
  python tools/eval/eval_b_baseline.py "$ckpt" --cfg "$cfg-$variant.py" --forecast-history \
    --report "$out/$name.json" --limit "$limit" "$@" | tee "$out/$name.txt"
}

case "${1:-help}" in
  train) train_one track "$wd" ;;
  train-guard) train_one guard "${wd}_guard" ;;
  train-hole) train_one guard "${wd}_hole" model.free_weight=0.0 ;;
  train-free) train_one guard "${wd}_free" model.hole_weight=0.0 ;;
  guard|guard-experiment)
    limit="${2:-600}"
    if [[ "$1" == guard-experiment ]]; then
      train_one height "${wd}_height"
      train_one guard "${wd}_guard"
    fi
    out="${wd}_guard/compare_${epoch}_${limit}"
    mkdir -p "$out"
    evaluate height height "${wd}_height/epoch_${epoch}_ema.pth" --profile --surface-metrics
    evaluate guard guard "${wd}_guard/epoch_${epoch}_ema.pth" --profile --surface-metrics
    python tools/eval/check_4d.py --guards "$out/height.json" "$out/guard.json"
    ;;
  train-height) train_one height "${wd}_height" ;;
  train-anchor) train_one height "${wd}_anchor" model.img_view_transformer.height_strength=0.0 ;;
  train-pooled) train_one height "${wd}_pooled" model.img_view_transformer.anonymous_height=True ;;
  train-combined) train_one combined "${wd}_combined" ;;
  static|static-experiment)
    limit="${2:-600}"
    if [[ "$1" == static-experiment ]]; then
      train_one prior "$v2"
      train_one height "${wd}_height"
    fi
    out="${wd}_height/compare_${epoch}_${limit}"
    mkdir -p "$out"
    candidate="${wd}_height/epoch_${epoch}_ema.pth"
    evaluate height height "$candidate" --profile
    evaluate off height "$candidate" --height-control off
    evaluate pooled height "$candidate" --height-control pooled
    evaluate v2 prior "$v2/epoch_${epoch}_ema.pth" --profile
    evaluate ep10 final-p1-depth "$init" --profile --legacy-on-2s
    files=("$out"/{height,off,pooled,v2,ep10}.json)
    if [[ -f "${wd}_center/epoch_${epoch}_ema.pth" ]]; then
      evaluate center track "${wd}_center/epoch_${epoch}_ema.pth" --no-tracks
      files+=("$out/center.json")
    fi
    if [[ -f "${wd}_pooled/epoch_${epoch}_ema.pth" ]]; then
      evaluate retrained_pooled height "${wd}_pooled/epoch_${epoch}_ema.pth" --height-control pooled
      files+=("$out/retrained_pooled.json")
    fi
    if [[ -f "${wd}_anchor/epoch_${epoch}_ema.pth" ]]; then
      evaluate anchor height "${wd}_anchor/epoch_${epoch}_ema.pth" --height-control off
      files+=("$out/anchor.json")
    fi
    python tools/eval/check_4d.py --height "${files[@]}"
    ;;
  train-v2) train_one prior "$v2" ;;
  train-anonymous) train_one track "${wd}_anonymous" model.class_history=False ;;
  train-center) train_one track "${wd}_center" model.track_gain=0.0 ;;
  compare|paired|combined)
    variant=track
    if [[ "$1" == combined ]]; then
      variant=combined
      wd="${wd}_combined"
    fi
    limit="${2:-600}"
    out="$wd/compare_${epoch}_${limit}"
    mkdir -p "$out"
    candidate="$wd/epoch_${epoch}_ema.pth"
    evaluate v2 prior "$v2/epoch_${epoch}_ema.pth" --profile
    evaluate track "$variant" "$candidate" --profile
    evaluate off "$variant" "$candidate" --no-tracks
    evaluate anonymous "$variant" "$candidate" --anonymous-history
    if [[ "$1" != paired ]]; then
      evaluate ep10 final-p1-depth "$init" --profile --legacy-on-2s
      evaluate shift "$variant" "$candidate" --shift-prior
    fi
    files=("$out"/{v2,track,off,anonymous}.json)
    if [[ "$1" != paired ]]; then
      files+=("$out"/{ep10,shift}.json)
    fi
    if [[ -f "${wd}_center/epoch_${epoch}_ema.pth" ]]; then
      evaluate center track "${wd}_center/epoch_${epoch}_ema.pth" --no-tracks
      files+=("$out/center.json")
    fi
    if [[ -f "${wd}_anonymous/epoch_${epoch}_ema.pth" ]]; then
      evaluate retrained_anonymous track "${wd}_anonymous/epoch_${epoch}_ema.pth" --anonymous-history
      files+=("$out/retrained_anonymous.json")
    fi
    python tools/eval/check_4d.py --tracks "${files[@]}"
    ;;
  experiment)
    train_one prior "$v2"
    train_one track "$wd"
    bash tools/run_tracks.sh compare "${2:-0}"
    ;;
  *) echo "Usage: bash tools/run_tracks.sh train | train-guard | train-hole | train-free | guard [limit] | guard-experiment [limit] | train-v2 | train-height | train-anchor | train-pooled | train-combined | static [limit] | static-experiment [limit] | combined [limit] | train-center | train-anonymous | paired [limit] | compare [limit] | experiment [limit]" >&2
     exit 2 ;;
esac
