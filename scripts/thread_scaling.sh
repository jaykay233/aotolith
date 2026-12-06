#!/bin/bash
# Thread scaling on the current default config (window 64 on).
#
# Decode is ~1200 graph nodes per token, so it takes ~1200 barriers per token. If the
# 17.7% of cycles that perf attributes to libgomp is barrier overhead rather than thread
# imbalance, throughput should scale smoothly and saturate below the core count. If it is
# imbalance, adding threads past the slowest op's parallelism does nothing.
#
# -t 1 has no barrier at all, so it is the serial floor and bounds how much parallel
# headroom exists in the first place.
cd /home/bianbu/models/v47 || exit 1
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
export LD_LIBRARY_PATH=$BIN SPACEMIT_DISABLE_TCM=1 LLAMA_MOE_IO_THREADS=6
export LLAMA_DECODE_THREAD_CAP=0    # measure the raw count, not the -2 cap
unset LLAMA_MOE_DECODE_WINDOW

printf '%-4s %-12s %-10s %s\n' thr ms/token tok/s note
for t in 1 2 4 6 8; do
  $BIN/llama-completion -m les-core-real.gguf --moe-experts experts-q4-real \
    --moe-slot-bank 640 --mmap -t $t -c 2048 -n 320 -no-cnv --temp 0 --seed 1 \
    -p "The capital of France is" >/tmp/sc_$t.txt 2>&1
  line=$(grep -aE "eval time" /tmp/sc_$t.txt | tail -1)
  ms=$(printf '%s' "$line" | grep -oE "\\( *[0-9.]+ ms per token" | grep -oE "[0-9.]+")
  ts=$(printf '%s' "$line" | grep -oE "[0-9.]+ tokens per second" | grep -oE "[0-9.]+")
  printf '%-4s %-12s %-10s %s\n' "$t" "$ms" "$ts" ""
done
