#!/bin/bash
# Anchor check with lookahead prefetch on.
#
# Prefetching issues reads ahead of use; it must not change arithmetic, because the
# experts it installs are the same bytes into the same slots. The one way it could
# move the reference stream is via slot-allocation order: a prefetched expert can
# occupy a slot the main path would have chosen, and if any kernel's summation
# order depended on slot index the stream would move. That is why this runs all
# three anchors rather than the quick one.
cd /home/bianbu/models/v47 || exit 1
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
export LD_LIBRARY_PATH=$BIN
export SPACEMIT_DISABLE_TCM=1
export LLAMA_MOE_IO_THREADS=4
export LLAMA_MOE_DECODE_WINDOW=32
export LLAMA_MOE_LOOKAHEAD_PREFETCH=1
export LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=8

echo "--- standard -n 60 (expect 538a01ea67932df3700293ec90255be0) ---"
$BIN/llama-completion -m les-core-real.gguf --moe-experts experts-q4-real --mmap \
  --moe-slot-bank 768 -c 512 -t 4 -n 60 -no-cnv --temp 0 --seed 1 \
  -p "The capital of France is" 2>/dev/null | md5sum

echo "--- masked 435w (expect 9df75ffe92613a3f028587a53f6e69da) ---"
$BIN/llama-completion -m les-core-real.gguf --moe-experts experts-q4-real --mmap \
  --moe-slot-bank 768 -c 1024 -t 4 -ub 1024 -n 32 -no-cnv --temp 0 --seed 1 \
  -f /tmp/p512.txt 2>/dev/null | md5sum

echo ALLDONE
