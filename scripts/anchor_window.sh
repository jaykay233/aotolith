#!/bin/bash
# Exact reference-anchor check, with and without the decode-window residency.
# Reference command is quoted verbatim from FINDINGS_V47.md section 21:
#   llama-completion -m les-core-real.gguf --moe-experts experts-q4-real \
#       --moe-slot-bank 640 --mmap -c 2048 -t 8 -n 60 -no-cnv --temp 0 --seed 1 \
#       -p "The capital of France is" 2>/dev/null | md5sum
cd /home/bianbu/models/v47 || exit 1
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
export LD_LIBRARY_PATH=$BIN
export SPACEMIT_DISABLE_TCM=1
export LLAMA_MOE_IO_THREADS=6

anchor() {
  $BIN/llama-completion -m les-core-real.gguf --moe-experts experts-q4-real \
    --moe-slot-bank 640 --mmap -c 2048 -t 8 -n 60 -no-cnv --temp 0 --seed 1 \
    -p "The capital of France is" 2>/dev/null | md5sum
}

echo -n "window off : "; unset LLAMA_MOE_DECODE_WINDOW; anchor
echo -n "window 16  : "; export LLAMA_MOE_DECODE_WINDOW=16; anchor
echo -n "window 32  : "; export LLAMA_MOE_DECODE_WINDOW=32; anchor
