#!/bin/bash
# Run in reach-live. Stage a single training step separately from the committed checkpoint.
set -euo pipefail
r=$1
prefix=$2
nrows=$3
parent=$4
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=5 OMP_NUM_THREADS=5 OMP_WAIT_POLICY=PASSIVE PYTHONDONTWRITEBYTECODE=1
if test -d "$PWD/../torchcpu/torch"; then export PYTHONPATH="$PWD/../torchcpu${PYTHONPATH:+:$PYTHONPATH}"; fi
mkdir -p "$r"/{shuffle/tmp,shuffle/val,train,export,model,verify}
cp "$parent" "$r/train/checkpoint.ckpt"
python3 python/shuffle.py work/reach/selfplay -expand-window-per-row 0.8 -taper-window-exponent 0.85 -out-dir "$r/shuffle/train" -out-tmp-dir "$r/shuffle/tmp" -approx-rows-per-out-file 4096 -num-processes 2 -batch-size 128 -min-rows 16000 -keep-target-rows 100000 -output-npz > "$r/shuffle.log" 2>&1
python3 - "$r/shuffle/train.json" "$nrows" <<'PY'
import sys,json
p=sys.argv[1]
d=json.load(open(p))
offset=int(sys.argv[2])-d["range"][1]
assert offset>=0
d['range']=[i+offset for i in d['range']]
json.dump(d,open(p,'w'))
PY
python3 -u python/train.py -traindir "$r/train" -datadir "$r/shuffle" -exportdir "$r/export" -exportprefix "$prefix" -pos-len 10 -batch-size 128 -model-kind b4c32 -max-epochs-this-instance 1 -samples-per-epoch 32768 -epochs-per-export 1 -swa-scale 1.5 -lr-scale 2.0 > "$r/train.log" 2>&1
test -s "$r/train/checkpoint.ckpt"
files=("$r"/export/*/model.ckpt)
test "${#files[@]}" = 1
python3 python/export_model_pytorch.py -checkpoint "${files[0]}" -export-dir "$r/model" -model-name "$prefix" -filename-prefix model -use-swa > "$r/export.log" 2>&1
gzip "$r/model/model.bin"
./katago selfplay -models-dir "$r/model" -output-dir "$r/verify" -config cpuverify.cfg -max-games-total 4 > "$r/reload.log" 2>&1
grep -F "Model name: $prefix" "$r/reload.log" >/dev/null
python3 dulu/verify.py "$r/verify" reach >> "$r/reload.log" 2>&1
python3 dotdata.py "$r"
touch "$r/trained"
