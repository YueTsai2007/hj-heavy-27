#!/usr/bin/env bash
# Stress abrupt target entry after independently selected negative prefixes.
# Use the same absolute path arguments as run_m4.sh, omitting ARENA.
set -euo pipefail
bin=$1 station=$2 roi=$3 out=$4
cd "$(dirname "$0")"
mkdir -p "$out"
echo 'prefix,mode,delay_frames,poses,negative_poses' > "$out/cut.csv"
for n in 8 12 16; do
    ffmpeg -y -loglevel error -threads 1 -i ../cad/empty.mp4 -threads 1 -i ../fusion/benchmark.mp4 \
        -filter_complex_threads 1 -filter_complex "[0:v]trim=end_frame=$n,scale=1280:592,setsar=1,setpts=N/(30*TB)[a];[1:v]trim=end_frame=18,setsar=1,setpts=N/(30*TB)[b];[a][b]concat=n=2:v=1:a=0,fps=30" \
        -threads 1 -c:v ffv1 "$out/late$n.mkv"
    for mode in m4 m5; do
        log="$out/late$n-$mode.dat"
        "$bin" ../v4/station_geometry.json "$station" "$out/late$n.mkv" --approx \
            --roi "$roi" --mask-hud --threads 1 "--$mode" > "$log"
        awk -v n="$n" -v mode="$mode" '
            NF>8 && $1<n {neg++}
            NF>8 && $1>=n {if(!count) delay=$1-n; count++}
            END{if(NR!=n+18) exit 1; print n "," mode "," (count?delay:-1) "," count+0 "," neg+0}
        ' "$log" >> "$out/cut.csv"
    done
done
