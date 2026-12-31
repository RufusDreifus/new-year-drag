#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p obj bin
printf '%s\n' src/*.cpp wake.cpp | xargs -n1 -P"${COMPILE_JOBS:-4}" bash -c 'g++ -std=c++17 -pthread -fopenmp -O2 -Wno-comment -I./src/OpenCL/include -c "$0" -o "obj/$(basename "$0" .cpp).o"'
g++ -pthread -fopenmp obj/*.o -l:libOpenCL.so.1 -o bin/wind_gpu
g++ -std=c++17 -O3 -march=native -fopenmp -fno-math-errno -fPIC -shared wake.cpp -o wake.so
