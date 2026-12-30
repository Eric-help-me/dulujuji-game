#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
cmake -S cpp -B build-cpu -DNO_GIT_REVISION=1 -DUSE_BACKEND=EIGEN -DDULU_REACH_AUX=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu -j "${JOBS:-4}"
cp build-cpu/katago ./katago
