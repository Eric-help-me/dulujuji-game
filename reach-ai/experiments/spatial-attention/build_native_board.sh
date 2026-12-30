#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
src=reach-live/cpp
g++ -std=c++17 -O2 -fPIC -shared -pthread -DCOMPILE_MAX_BOARD_LEN=10 -I"$src" \
native_board.cpp "$src"/game/{board,boardhistory,gamelogic,rules}.cpp \
"$src"/neuralnet/nninputs.cpp "$src"/core/{global,hash,rand,md5,sha2,test,timer,bsearch}.cpp \
-Wl,--no-undefined -o libnative_board.so
