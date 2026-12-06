#!/bin/bash
# Is MAP_CUSTOM2's 20.8 ms CPU bookkeeping or a wait for expert I/O?
# LLAMA_MOE_SKIP_READ=1 keeps every structure and drops only the disk read, so the
# difference in decode ms/token is exactly the I/O share.
cd /home/bianbu/models/v47 || exit 1
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
export LD_LIBRARY_PATH=$BIN SPACEMIT_DISABLE_TCM=1 LLAMA_MOE_IO_THREADS=6
for src in 0 1; do
  echo "########## LLAMA_MOE_SKIP_READ=$src"
  LLAMA_MOE_SKIP_READ=$src $BIN/llama-completion -m les-core-real.gguf --moe-experts experts-q4-real \
    --moe-slot-bank 640 --mmap -t 8 -c 2048 -n 320 -no-cnv --temp 0 --seed 1 \
    -p "The capital of France is" 2>&1 | grep -aE "eval time|Generation:" | sed 's/^/  /'
done
