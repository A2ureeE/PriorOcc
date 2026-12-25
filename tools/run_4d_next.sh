#!/usr/bin/env bash
# Single GPU. Check and train exactly one Next model. Never sweep or auto-evaluate.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
py="${PYTHON:-python}"
case "${NEXT_VARIANT:-base}" in
    base) suffix="" ;;
    ordered|directional|footprint|footprint-mass|footprint-fast|footprint-nucleus|footprint-ground|footprint-clipped|footprint-bregman|footprint-coherent|kinematic|ovvr|unified|3b|v4|ground-lift|depth-rows) suffix="-$NEXT_VARIANT" ;;
    split|no-sgdm|split-no-sgdm|local|subcell|subcell-lean|register|passage|distance|root|balanced|returns|regions|links|links-uniform) suffix="-$NEXT_VARIANT" ;;
    *) echo "Unknown NEXT_VARIANT: $NEXT_VARIANT" >&2; exit 1 ;;
esac
wd="${WORK_DIR:-work_dirs/priorocc_4d_next$suffix}"
init="${INIT:-released_ckpts/final-p1-depth_phase2_ep10_ema.pth}"
cfg="projects/configs/priorocc/priorocc-4d-next$suffix.py"
prefix=data/nuscenes/bevdetv2-nuscenes_infos
mode="${1:-help}"

fail() { echo "$*" >&2; exit 1; }
require_file() { [[ -s "$1" ]] || fail "Missing or empty file $1"; }
prepare_next() {
    local train="${prefix}_train_forecast_2s.pkl" val="${prefix}_val_forecast_2s.pkl"
    if [[ ! -e "$train" && ! -e "$val" ]]; then
        require_file "${prefix}_train.pkl"
        require_file "${prefix}_val.pkl"
        "$py" tools/create_4d_forecast_infos.py --root-path data/nuscenes
    fi
    require_file "$train"
    require_file "$val"
}
check_next() {
    require_file "$1"
    prepare_next
    "$py" tools/check_4d_next.py "$cfg" "$@"
}
case "$mode" in
    help|-h|--help)
        echo "Usage: bash tools/run_4d_next.sh prepare | check | train | resume | eval [limit=0] [checkpoint]"
        echo "3D full val: 3d [limit=0] [checkpoint]. Optional controls: 3d-independent, 3d-reverse"
        echo "Select NEXT_VARIANT=base (default), split, local, subcell, subcell-lean, register, passage, balanced, distance, root, no-sgdm or split-no-sgdm."
        echo "Depth training controls on balanced use NEXT_VARIANT=returns or regions."
        echo "NEXT_VARIANT=footprint uses 29 depths and three BEV sites. Compare directional and footprint-mass. Evaluate the same weights with footprint-fast."
        echo "NEXT_VARIANT=depth-rows reuses four subrows. Compare 3d, 3d-rows-flat and 3d-rows-flip on one checkpoint."
        echo "footprint-clipped, footprint-bregman and footprint-coherent support 3d-rows-sharp, 3d-rows-flat and 3d-rows-flip on one checkpoint."
        echo "Experimental three-frame ground queries use NEXT_VARIANT=ground-lift, compared to directional."
        echo "Matched XYZ with NEXT_VARIANT=ordered or directional. Use 3d-ordered, 3d-directional, 3d-independent or 3d-reverse on the same weights."
        echo "Experimental pixel supervision on returns uses NEXT_VARIANT=links or links-uniform."
        echo "For passage, balanced, returns, regions and both links variants use {3d,eval}-pass-{off,distance,front} at fixed weights."
        echo "For register, 3d-reg-{off,align,sharpen,spatial,regional} or eval-reg-off use fixed weights."
        echo "Compare {3d,eval}-recover-{scene,local} with the unchanged model on the same checkpoint."
        echo "Use {3d,eval}-recover-source with balanced surface readout for separate frame gains."
        echo "Profile balanced at fixed weights with {3d,eval}-pool-{dense,compact,joint,bounded}."
        echo "subcell-lean skips final XYZ correction. 3d-flat-prior and eval-flat-prior erase 2D spatial layout."
        echo "At fixed weights: 3d-subcell enables within-cell placement, 3d-center disables it."
        echo "Use 3d-local to test local order at fixed learned Next weights."
        echo "Fixed-weight controls on a gated model: 3d-sgdm-off, 3d-sgdm-shift, eval-sgdm-off, eval-sgdm-shift"
        echo "Optional: vru [limit=0] | verify [limit=8] | stream [limit=300] | voxel-off [limit] | voxel-swap [limit]"
        echo "Config $cfg, init $init, output $wd"
        echo "One GPU, batch 1, 3 epochs, no automatic evaluation. check runs one backward pass."
        ;;
    prepare) prepare_next ;;
    check) check_next "$init" ;;
    train)
        if [[ -e "$wd/latest.pth" ]] || compgen -G "$wd/epoch_*.pth" >/dev/null; then
            fail "Checkpoints already exist in $wd. Use resume or a different WORK_DIR."
        fi
        check_next "$init"
        exec "$py" tools/train.py "$cfg" --seed 0 --gpu-id 0 --work-dir "$wd" \
            --cfg-options device=cuda "load_from=$init"
        ;;
    resume)
        for epoch in 3 2 1; do
            base="$wd/epoch_${epoch}"
            if [[ -e "$base.pth" || -e "${base}_ema.pth" ]]; then
                require_file "$base.pth"
                require_file "${base}_ema.pth"
                [[ "$epoch" != 3 ]] || fail "Training is complete. Use eval."
                check_next "$base.pth" --resume
                exec "$py" tools/train.py "$cfg" --seed 0 --gpu-id 0 --work-dir "$wd" \
                    --resume-from "$base.pth" --cfg-options device=cuda load_from=None \
                    "custom_hooks.0.resume=${base}_ema.pth"
            fi
        done
        fail "No saved training epoch in $wd"
        ;;
    vru)
        # Explicit paired evaluation only. Both checkpoints use the new anchors.
        limit="${2:-0}"
        ckpt="${3:-$wd/epoch_3_ema.pth}"
        require_file "$init"
        require_file "$ckpt"
        bash tools/run_4d_next.sh eval "$limit" "$ckpt"
        "$py" tools/eval/eval_b_baseline.py "$init" --legacy-on-2s --limit "$limit" \
            --cfg projects/configs/priorocc/priorocc-4d-r50-final-p1-depth.py \
            --report "$wd/ep10_shared_${limit}.json"
        exec "$py" tools/eval/check_4d.py --vru "$wd/ep10_shared_${limit}.json" \
            "$wd/$(basename "$ckpt" .pth)_eval_${limit}.json"
        ;;
    3d|3d-independent|3d-reverse|3d-local|3d-subcell|3d-center|3d-sgdm-off|3d-sgdm-shift|3d-flat-prior|\
    3d-recover-scene|3d-recover-local|eval-recover-scene|eval-recover-local|\
    3d-recover-source|eval-recover-source|\
    3d-rows-flat|3d-rows-flip|3d-rows-sharp|eval-rows-flat|eval-rows-flip|eval-rows-sharp|3d-ordered|3d-directional|\
    3d-ground-base|3d-ground-along|3d-ground-across|3d-ground-context|3d-ground-local|3d-ground-reverse|\
    eval-ground-base|eval-ground-along|eval-ground-across|eval-ground-context|eval-ground-local|eval-ground-reverse|\
    3d-pool-dense|3d-pool-compact|3d-pool-joint|3d-pool-bounded|\
    eval-pool-dense|eval-pool-compact|eval-pool-joint|eval-pool-bounded|\
    3d-reg-off|3d-reg-align|3d-reg-sharpen|3d-reg-spatial|3d-reg-regional|eval-reg-off|\
    3d-pass-off|3d-pass-distance|3d-pass-front|eval-pass-off|eval-pass-distance|eval-pass-front|\
    eval|eval-sgdm-off|eval-sgdm-shift|eval-flat-prior|verify|stream|voxel-off|voxel-swap)
        default=0
        if [[ "$mode" == verify ]]; then default=8; fi
        if [[ "$mode" == stream ]]; then default=300; fi
        limit="${2:-$default}"
        [[ "$limit" =~ ^(0|[1-9][0-9]*)$ ]] || fail "Expected a nonnegative integer limit"
        ckpt="${3:-$wd/epoch_3_ema.pth}"
        require_file "$ckpt"
        if [[ "$mode" == 3d* ]]; then
            require_file "${prefix}_val.pkl"
            args=(--current-only --surface-metrics)
        else
            require_file "${prefix}_val_forecast_2s.pkl"
            args=(--forecast-history --surface-metrics)
        fi
        if [[ "$suffix" =~ ^-(subcell-lean|passage|distance|root|balanced|ordered|directional|footprint|footprint-mass|footprint-fast|footprint-nucleus|footprint-ground|footprint-clipped|footprint-bregman|footprint-coherent|kinematic|ovvr|unified|v4|ground-lift|depth-rows|returns|regions|links(-uniform)?)$ ]]; then
            [[ "$mode" != voxel-* ]] || fail "This variant has no final XYZ correction"
        elif [[ "$mode" == 3d* || "$mode" == eval* ]]; then
            args+=(--voxel-audit)
        fi
        mkdir -p "$wd"
        case "$mode" in
            3d-independent|3d-reverse|3d-local|3d-subcell|3d-center) args+=(--ray-control "${mode#3d-}") ;;
            3d-ordered|3d-directional)
                [[ "$suffix" =~ ^-(ordered|directional)$ ]] || fail "Select matching ordered or directional coordinates"
                args+=(--ray-control "${mode#3d-}") ;;
            3d-flat-prior|eval-flat-prior) args+=(--flat-prior) ;;
            3d-rows-*|eval-rows-*)
                [[ "$suffix" == -depth-rows || "$suffix" == -footprint-clipped || "$suffix" == -footprint-bregman || "$suffix" == -footprint-coherent || "$suffix" == -ovvr || "$suffix" == -unified || "$suffix" == -v4 ]] || fail "Select depth-rows, footprint-clipped, footprint-bregman, footprint-coherent, ovvr, unified or v4 for row controls"
                args+=(--row-control "${mode##*-}") ;;
            3d-recover-*|eval-recover-*)
                [[ "$suffix" != -ground-lift && "$suffix" != -depth-rows && "$suffix" != -footprint-ground && "$suffix" != -footprint-clipped && "$suffix" != -footprint-bregman && "$suffix" != -footprint-coherent && "$suffix" != -ovvr && "$suffix" != -unified && "$suffix" != -v4 ]] || fail "Recovery and ground queries are separate experiments"
                args+=(--prior-recovery "${mode##*-}") ;;
            3d-ground-*|eval-ground-*)
                [[ "$suffix" == -balanced ]] || fail "Use NEXT_VARIANT=balanced"
                args+=(--ground-policy "${mode##*-}" --profile)
                if (( limit > 0 && limit <= 10 )); then args+=(--warmup 0); fi ;;
            3d-pool-*|eval-pool-*)
                [[ "$suffix" =~ ^-(passage|balanced|returns|regions|links(-uniform)?)$ ]] || fail "Use a signed lean variant such as NEXT_VARIANT=balanced"
                args+=(--pool-policy "${mode##*-}" --profile)
                if (( limit > 0 && limit <= 10 )); then args+=(--warmup 0); fi ;;
            3d-pass-*|eval-pass-*)
                [[ "$suffix" =~ ^-(passage|balanced|returns|regions|links(-uniform)?)$ ]] || fail "Select a variant with signed passage"
                args+=(--passage-control "${mode##*-}") ;;
            3d-reg-*|eval-reg-*)
                [[ "$suffix" == -register ]] || fail "Use NEXT_VARIANT=register for registration controls"
                args+=(--registration-control "${mode##*-}") ;;
            verify)
                [[ "$limit" != 1 ]] || fail "Verification needs overlapping frames"
                args+=(--verify-reuse) ;;
            stream)
                args+=(--reuse --profile)
                if (( limit > 0 && limit <= 10 )); then args+=(--warmup 0); fi ;;
            voxel-off) args+=(--voxel-control off) ;;
            voxel-swap) args+=(--voxel-control swap) ;;
        esac
        if [[ "$mode" == *-sgdm-* ]]; then
            [[ "$suffix" != *-no-sgdm ]] || fail "This variant has no SGDM"
            args+=(--sgdm-control "${mode##*-}")
        fi
        exec "$py" tools/eval/eval_b_baseline.py "$ckpt" --cfg "$cfg" --limit "$limit" \
            "${args[@]}" --report "$wd/$(basename "$ckpt" .pth)_${mode}_${limit}.json"
        ;;
    *) fail "Unknown command $mode. Use help." ;;
esac
