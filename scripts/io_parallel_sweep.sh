#!/bin/bash
# Expert install parallelism during decode.
#
# Decode reports pread_wall ~107 ms for 540 MiB with LLAMA_MOE_IO_THREADS=6, and
# par=2.00-2.19 (wall = sum/par). Raising the thread count is the cheap test of
# whether that parity is a thread-count limit or a serialisation in the issue
# path: if par stays at 2 with more threads, the reads are being issued in a way
# that cannot overlap, and the 113 ms/token is structural rather than a sizing
# choice.
#
# Also sweeps the window, because hits remove the copy entirely rather than
# speeding it up.
cd /home/bianbu/models/v47 || exit 1
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
export LD_LIBRARY_PATH=$BIN
export SPACEMIT_DISABLE_TCM=1

for TH in 3 6 9 12; do
  echo "===== io_threads=$TH start $(date +%H:%M:%S) ====="
  LLAMA_MOE_IO_THREADS=$TH timeout 600 "$BIN/llama-completion" \
    -m les-core-real.gguf --moe-experts experts-q4-real --mmap \
    --moe-slot-bank 768 -c 512 -t 8 -n 16 -no-cnv --temp 0 --seed 1 \
    -p "The capital of France is" > /tmp/io_$TH.out 2>&1
  grep -a "eval time" /tmp/io_$TH.out | tail -1 | sed 's/.*eval time = *//'
  # The last decode lines carry the steady-state pread/par figures.
  grep -a "moe-ssd\] decode" /tmp/io_$TH.out | tail -2 |
    sed -E 's/.*(pread_wall=[0-9]+ms).*(par=[0-9.]+).*(io=[0-9]+MiB\/s).*/  \1 \2 \3/'
done
echo ALLDONE
