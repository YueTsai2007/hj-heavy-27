#!/usr/bin/env bash
set -euo pipefail
root=$(pwd)
clips=$(realpath "${1:?provide clips directory}")
export M3T_VARIANT=${M3T_VARIANT:-9}
[[ "$M3T_VARIANT" == 9 || "$M3T_VARIANT" == 91 ]] || exit 2
work=$(realpath -m "${2:-work$M3T_VARIANT}")
if [[ -e "$work/inlays.bin" ]]; then
  echo 'Use a new work directory without an existing M3T model.' >&2
  exit 1
fi
python prepare9.py "$work"
if [[ "$M3T_VARIANT" == 91 ]];then python mesh91.py front91.npz "$work";fi
cd "$work"
export OMP_NUM_THREADS=2
for mode in free prior single;do
 for k in f9e 09d;do
  src=("$clips"/*/"$k"*.mp4)
  test "${#src[@]}" = 1 && test -f "${src[0]}" || exit 1
  ./replay "${src[0]}" "$k.txt" "$k-$mode.csv" "$mode"
  gzip -c "$k-$mode.csv" > "$root/${k}${M3T_VARIANT}$mode.csv.gz"
 done
done
cd "$root"
python compare9.py "${M3T_VARIANT}free" "${M3T_VARIANT}prior" "${M3T_VARIANT}single"
python fuse9.py "$clips"
python lock9.py
python audit9.py "${M3T_VARIANT}lock"
python jitter9.py
python gap9.py "$clips"
if [[ "$M3T_VARIANT" == 91 ]];then python recover91.py "$clips" front91.npz;fi
