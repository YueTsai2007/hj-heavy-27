#!/usr/bin/env bash
set -euo pipefail
# Linux, g++, OpenCV4, Eigen3, GLFW3, GLEW, Mesa GL, OpenMP.
root=$(pwd)
m=$(realpath "${1:?provide DLR 3DObjectTracking/M3T}")
work=$(realpath -m "${2:-work9}")
mkdir -p "$work";cd "$work"
flags=(-std=c++17 -O2 -fopenmp -include map -include set "-I$m/include" "-I$m/third_party")
read -ra cflags <<< "$(pkg-config --cflags eigen3 opencv4 glew glfw3)"
read -ra libs <<< "$(pkg-config --libs opencv4 glew glfw3)"
objects=()
for f in common body camera color_histograms region_modality modality model region_model renderer renderer_geometry silhouette_renderer normal_renderer basic_depth_renderer;do
 g++ "${flags[@]}" "${cflags[@]}" -c "$m/src/$f.cpp" -o "$f.o"
 objects+=("$f.o")
done
g++ "${flags[@]}" "${cflags[@]}" "$root/m3t9.cpp" "${objects[@]}" "${libs[@]}" -lGL -o replay
