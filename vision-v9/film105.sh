#!/bin/bash
set -euo pipefail
P=${P:-python}
for n in 0 3 6 9; do
    "$P" movie105.py "$n" "$((n+1))" "$((n+2))"
    mv demo105.mp4 "/dev/shm/movie105-$n.mp4"
done
printf 'file /dev/shm/movie105-%s.mp4\n' 0 3 6 9 > /dev/shm/clips105.txt
ffmpeg -loglevel error -y -f concat -safe 0 -i /dev/shm/clips105.txt -c copy -movflags +faststart demo105.mp4
