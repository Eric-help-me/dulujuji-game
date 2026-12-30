#!/bin/bash
# Bounded candidate-only iteration. Never accesses the original main training directory.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/deps${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
prev="$1"; next="$2"; replay="$3"; games="${4:-16}"; seed="${5:-9912701}"
[[ "$prev" =~ ^[[:alnum:]_.-]+$ && "$next" =~ ^[[:alnum:]_.-]+$ && "$replay" =~ ^[[:alnum:]_.-]+$ && "$prev" != "$next" ]] || exit 2
[[ "$games" =~ ^[0-9]+$ && "$seed" =~ ^[0-9]+$ ]] && ((games>0 && games<=128)) || exit 2
test -s "$prev.ckpt"
if ! test -s "$prev-inference.pt2"; then python3 export_torch.py "$prev.ckpt" "$prev-inference.pt2"; fi
if ! test -s libnative_board.so; then bash build_native_board.sh; fi
if ! test -s libnative_spatial.so; then g++ -shared -fPIC -O3 native_spatial.cpp -o libnative_spatial.so; fi
# Sequential bounded run, safe resume by matching immutable model/seed/visit tuple.
python3 -u generate_selfplay.py --model "$prev-inference.pt2" --out "$replay" --games "$games" --seed "$seed" --visits 100
# Don't repeat optimization if committed checkpoint exists. If graph export was interrupted, recover from checkpoint.
if ! test -s "$next.ckpt"; then
 fresh_args=(--fresh "$replay")
 for historical in "${@:6}"; do
  [[ "$historical" =~ ^[[:alnum:]_.-]+$ && "$historical" != "$replay" ]] || exit 2
  test -d "$historical" || exit 2
  fresh_args+=(--fresh "$historical")
 done
 python3 -u train_candidate.py --epochs 1 --resume "$prev.ckpt" "${fresh_args[@]}" --fresh-repeat 4 --output-prefix "$next"
elif ! test -s "$next-inference.pt2"; then
 python3 export_torch.py "$next.ckpt" "$next-inference.pt2"
fi
test -s "$next.ckpt"; test -s "$next-inference.pt2"
echo "Candidate round $next committed. STOP for evaluation; do not replace main training."
