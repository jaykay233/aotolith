#!/bin/bash
# Thread scaling on decode.
#
# The barrier figure is thread 0's wait for the slowest worker, measured per
# node (ggml-cpu.c:3200), so 3911 ms of 11681 ms means the slowest thread does
# 1.50x the average work. Whether that is fixable depends on whether adding
# threads still helps at all: if -t 4 is as fast as -t 8 the machine is already
# out of parallelism and the answer is to rebalance, not to add workers.
cd /home/bianbu/models/v47 || exit 1
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
export LD_LIBRARY_PATH=$BIN
export SPACEMIT_DISABLE_TCM=1
export LLAMA_MOE_IO_THREADS=6

for T in 4 6 8; do
  echo "===== threads=$T start $(date +%H:%M:%S) ====="
  timeout 600 "$BIN/llama-completion" \
    -m les-core-real.gguf --moe-experts experts-q4-real --mmap \
    --moe-slot-bank 768 -c 512 -t $T -n 16 -no-cnv --temp 0 --seed 1 \
    -p "The capital of France is" > /tmp/th_$T.out 2>&1
  grep -a "eval time" /tmp/th_$T.out | tail -1 | sed 's/.*eval time = *//'
done
echo ALLDONE
