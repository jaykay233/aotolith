#!/bin/bash
# Interleaved A/B: decode-window residency off vs 16. Adjacent runs only,
# because this board drifts between sessions (FINDINGS section 41.5).
cd /home/bianbu/models/v47 || exit 1
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
export LD_LIBRARY_PATH=$BIN
export SPACEMIT_DISABLE_TCM=1
export LLAMA_MOE_IO_THREADS=6

one() {
  local tag=$1
  if [ "$tag" = off ]; then
    unset LLAMA_MOE_DECODE_WINDOW
  else
    export LLAMA_MOE_DECODE_WINDOW=$tag
  fi
  local out
  out=$($BIN/llama-completion -m les-core-real.gguf --moe-experts experts-q4-real \
    --moe-slot-bank 640 --mmap -c 2048 -t 8 -n 64 -no-cnv --temp 0 --seed 1 \
    -p "The capital of France is" 2>&1)
  local ms tok
  ms=$(echo "$out" | grep -a "eval time =" | sed -E 's/.*eval time = +([0-9.]+) ms.*/\1/')
  tok=$(echo "$out" | grep -a "eval time =" | sed -E 's/.*msec per token, +([0-9.]+) tokens.*/\1/')
  echo "$tag ms=$ms t/s=$tok"
}

for r in 1 2; do
  one off
  one 16
done
echo "AB DONE"
