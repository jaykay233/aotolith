#!/bin/bash
# Slot-bank residency sweep for B=1 decode.
# The bank is sized PER LAYER (docs say so), and moe_decode_window is off unless
# LLAMA_MOE_DECODE_WINDOW is set. Each layer uses n_expert_used=8 experts per
# token, so a window near 8 leaves almost no room for cross-token reuse.
cd /home/bianbu/models/v47 || exit 1
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
export LD_LIBRARY_PATH=$BIN
export SPACEMIT_DISABLE_TCM=1
export LLAMA_MOE_IO_THREADS=6

run() {
  local win=$1 bank=$2 tag=$3
  echo "===== $tag window=$win bank=$bank ====="
  if [ "$win" = "off" ]; then
    unset LLAMA_MOE_DECODE_WINDOW
  else
    export LLAMA_MOE_DECODE_WINDOW=$win
  fi
  timeout 300 $BIN/llama-completion -m les-core-real.gguf \
    --moe-experts experts-q4-real --mmap --moe-slot-bank $bank \
    -c 2048 -t 8 -n 32 --temp 0 --seed 1 -p "The capital of France is" \
    2>&1 | grep -aE "hit=[1-9]|eval time =|total\[decode\]|per token" | tail -5
}

run off 384  "control"
run 16  640  "win16"
run 32  1280 "win32"
run 64  2560 "win64"
echo "SWEEP DONE"
