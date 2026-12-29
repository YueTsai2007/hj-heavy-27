#!/usr/bin/env bash
set -euo pipefail
root=$(pwd)
clips=$(realpath "${1:?provide clips directory}")
work=$(realpath -m "${2:-work9}")
python prepare9.py "$work"
cd "$work"
export OMP_NUM_THREADS=2
for mode in free prior single;do
 for k in f9e 09d;do
  src=("$clips"/*/"$k"*.mp4)
  test "${#src[@]}" = 1 && test -f "${src[0]}" || exit 1
  ./replay "${src[0]}" "$k.txt" "$k-$mode.csv" "$mode"
  gzip -c "$k-$mode.csv" > "$root/${k}9$mode.csv.gz"
 done
done
cd "$root"
python compare9.py 9free 9prior 9single
python fuse9.py "$clips"
python lock9.py
python audit9.py 9lock
python jitter9.py
python gap9.py "$clips"
