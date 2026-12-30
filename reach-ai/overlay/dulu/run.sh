#!/usr/bin/env bash
# Build and exercise the pinned KataGomo sources. No purchase or cloud API.
set -euo pipefail
root=$(cd "$(dirname "$0")"/.. && pwd)
cd "$root"
what=${1:-help}
mode=${2:-base}
case "$mode" in
  base) aux=OFF ;;
  reach) aux=ON ;;
  *) echo 'Use base or reach' >&2; exit 2 ;;
esac
out=${DULU_OUT:-"$root/work"}
mkdir -p "$out"
out=$(cd "$out" && pwd)
data="$out/$mode"
build="$out/build-$mode"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
py=${PYTHON:-python3}
compile() {
    local backend="$1"
    local arch=""
    if [[ "$backend" == CUDA ]]; then
        arch=$("$py" -c 'import torch, packaging.version, numpy; assert torch.cuda.is_available(); print("%d%d" % torch.cuda.get_device_capability(0))')
        command -v nvcc >/dev/null
    fi
    local dest="$build-${backend:-CPU}"
    cmake -S cpp -B "$dest" -DUSE_BACKEND="$backend" -DDULU_REACH_AUX="$aux" -DNO_GIT_REVISION=1 -DDULU_CUDA_ARCH="$arch" -DCMAKE_BUILD_TYPE=Release
    if grep -E '^LIBZIP_.*NOTFOUND' "$dest/CMakeCache.txt"; then
        echo 'Install libzip-dev before generating training data' >&2
        exit 1
    fi
    cmake --build "$dest" -j "${JOBS:-4}"
    engine="$dest/katago"
}
shuffle() {
    local src=$1
    local dst=$2
    local min_rows=$3
    mkdir -p "$dst/val" "$dst/tmp"
    "$py" python/shuffle.py "$src" -expand-window-per-row 0.4 -taper-window-exponent 0.65 \
        -out-dir "$dst/train" -out-tmp-dir "$dst/tmp" -approx-rows-per-out-file 4096 \
        -num-processes 2 -batch-size 128 -min-rows "$min_rows" -keep-target-rows 300000 -output-npz
    test -s "$dst/train.json" && test -s "$dst/train/data0.npz" || { echo 'Too little selfplay data. Increase GAMES.' >&2; exit 1; }
}
case "$what" in
  check)
    if [[ -n "${ENGINE:-}" ]]; then engine=$ENGINE; else compile ""; fi
    trial=$(mktemp -d "$out/test-$mode-XXXXXXXX")
    mkdir -p "$trial/models" "$trial/selfplay"
    "$engine" selfplay -models-dir "$trial/models" -output-dir "$trial/selfplay" -config dulu/smoke.cfg -max-games-total 32
    "$py" dulu/verify.py "$trial/selfplay" "$mode"
    shuffle "$trial/selfplay" "$trial/shuffled" 256
    echo "Check complete: $trial"
    ;;
  round)
    compile CUDA
    mkdir -p "$data"/{models,selfplay,train}
    run=$(mktemp -d "$data/round-XXXXXXXX")
    "$engine" selfplay -models-dir "$data/models" -output-dir "$data/selfplay" -config dulu/selfplay.cfg -max-games-total "${GAMES:-512}" 2>&1 | tee "$run/selfplay.log"
    shuffle "$data/selfplay" "$run/shuffled" 8192
    "$py" python/train.py -traindir "$data/train" -datadir "$run/shuffled" \
        -exportdir "$run/export" -exportprefix "dulu-$mode" -pos-len 10 -batch-size 128 \
        -model-kind b4c32 -max-epochs-this-instance 1 -samples-per-epoch 32768 \
        -epochs-per-export 1 -swa-scale 1.5 -lr-scale 2.0 2>&1 | tee "$run/train.log"
    ckpts=("$run"/export/*/model.ckpt)
    [[ ${#ckpts[@]} == 1 && -s "${ckpts[0]}" ]] || { echo 'Expected one model.ckpt' >&2; exit 1; }
    name=$(basename "$(dirname "${ckpts[0]}")")
    test ! -e "$data/models/$name"
    "$py" python/export_model_pytorch.py -checkpoint "${ckpts[0]}" -export-dir "$run/model" \
        -model-name "$name" -filename-prefix model -use-swa
    test -s "$run/model/model.bin"
    gzip "$run/model/model.bin"
    mkdir -p "$run/verify-play"
    # Require the engine to load this exact candidate before adding to models/.
    "$engine" selfplay -models-dir "$run/model" -output-dir "$run/verify-play" \
        -config dulu/smoke.cfg -max-games-total 4 2>&1 | tee "$run/reload.log"
    grep 'Found new neural net' "$run/reload.log" | grep -v 'net random'
    "$py" dulu/verify.py "$run/verify-play" "$mode"
    mv -T "$run/model" "$data/models/$name"
    echo "Completed one round. Model $data/models/$name/model.bin.gz"
    ;;
  replay)
    mkdir -p "$out/replay"
    g++ -O2 -std=c++17 -fopenmp -ffunction-sections -fdata-sections -Icpp \
       dulu/check_dulu.cpp cpp/game/{board,boardhistory,gamelogic,rules,graphhash}.cpp \
       cpp/core/{global,hash,rand,sha2,md5,timer,bsearch}.cpp -Wl,--gc-sections -lz -o "$out/replay/check"
    if [[ -z "${REPS:-}" ]]; then "$out/replay/check"
    else "$out/replay/check" "$REPS" "$out/replay/e4-$(date +%s).csv"; fi
    ;;
  *) printf '%s\n' 'bash dulu/run.sh replay' 'bash dulu/run.sh check [base|reach]' 'bash dulu/run.sh round [base|reach]' ;;
esac
