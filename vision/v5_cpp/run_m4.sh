#!/usr/bin/env bash
# Usage: bash run_m4.sh /abs/v5_native /abs/station.onnx /abs/roi.onnx /abs/arena /abs/output [--m5]
set -euo pipefail
bin=$1 station=$2 roi=$3 arena=$4 out=$5
compare=${6:---m4}
case "$compare" in
    --m4) modes=(m3 rec raw4 m4) ;;
    --m5) modes=(m4 m5) ;;
    *) echo "Expected --m4 or --m5" >&2; exit 2 ;;
esac
cd "$(dirname "$0")"
mkdir -p "$out"
echo '1280 592 930 930 639.5 295.5 0 0 0 0 0' > "$out/camera.txt"
ffmpeg -loglevel error -y -i "$arena/crossing.mp4" -vf "select='not(mod(n,2))',setpts=N/(30*TB)" \
    -c:v ffv1 -threads 2 "$out/fast.mkv"
for scene in crossing approach glare benchmark sample empty fast; do
    camera="$out/camera.txt"
    case "$scene" in
        benchmark|sample) video="../fusion/$scene.mp4"; camera=--approx ;;
        empty) video=../cad/empty.mp4; camera=--approx ;;
        fast) video="$out/fast.mkv" ;;
        *) video="$arena/$scene.mp4" ;;
    esac
    for mode in "${modes[@]}"; do
        case "$mode" in
            m3) flags=() ;;
            rec) flags=(--recover) ;;
            raw4) if [[ "$camera" == --approx ]]; then continue; fi; flags=(--recover --no-stabilize) ;;
            m4) flags=(--m4) ;;
            m5) flags=(--m5) ;;
        esac
        "$bin" ../v4/station_geometry.json "$station" "$video" "$camera" \
            --roi "$roi" --plus --mask-hud --threads 1 "${flags[@]}" --count-search \
            > "$out/$scene-$mode.dat" 2> "$out/$scene-$mode.search"
    done
done
python filter_eval.py "$arena" "$out" "$compare" > "$out/common.csv"
python filter_eval.py "$arena" "$out" "$compare" --full > "$out/full.csv"
