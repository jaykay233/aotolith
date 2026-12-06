#!/bin/bash
# Verify the new default window keeps every anchor, and measure what it changed.
cd /home/bianbu/models/v47 || exit 1
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
export LD_LIBRARY_PATH=$BIN SPACEMIT_DISABLE_TCM=1 LLAMA_MOE_IO_THREADS=6
unset LLAMA_MOE_DECODE_WINDOW
C="-m les-core-real.gguf --moe-experts experts-q4-real --moe-slot-bank 640 --mmap -t 8 -no-cnv --temp 0 --seed 1"
echo -n "window resolution : "; $BIN/llama-completion $C -c 2048 -n 4 -p hi 2>&1 | grep -a "decode-cache" | head -1
echo -n "A : "; $BIN/llama-completion $C -c 2048 -n 60 -p "The capital of France is" 2>/dev/null | md5sum
echo -n "B : "; $BIN/llama-completion $C -c 2048 -b 1024 -ub 1024 -n 32 -f /tmp/p512.txt 2>/dev/null | md5sum
echo "=== decode 320, new default ==="
$BIN/llama-completion $C -c 2048 -n 320 -p "The capital of France is" >/tmp/def_dec.txt 2>&1
grep -aE "eval time" /tmp/def_dec.txt | sed 's/^/  /'
grep -a "total\[decode\]" /tmp/def_dec.txt | tail -1 | sed 's/^/  /'
