#!/bin/bash
# Is the 17.7% libgomp cost spin-tuning or structure?
#
# perf attributes 17.7% of decode cycles to libgomp, and ggml's own barrier timer only
# reports 8.4 ms/token, so part of that is libgomp's spin/wakeup behaviour rather than
# the barrier itself. libgomp exposes both knobs at runtime, so this needs no rebuild:
#   OMP_WAIT_POLICY  active = spin (default), passive = sleep/yield
#   GOMP_SPINCOUNT   how many times to spin before sleeping
# If tuning these moves decode, the cost is spin policy. If nothing moves, the cost is
# real thread imbalance and no barrier setting can recover it.
cd /home/bianbu/models/v47 || exit 1
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
export LD_LIBRARY_PATH=$BIN SPACEMIT_DISABLE_TCM=1 LLAMA_MOE_IO_THREADS=6
unset LLAMA_MOE_DECODE_WINDOW

one() {
  local label="$1"; shift
  env "$@" $BIN/llama-completion -m les-core-real.gguf --moe-experts experts-q4-real \
    --moe-slot-bank 640 --mmap -t 8 -c 2048 -n 320 -no-cnv --temp 0 --seed 1 \
    -p "The capital of France is" >/tmp/wp_$label.txt 2>&1
  local line ms
  line=$(grep -aE "eval time" /tmp/wp_$label.txt | tail -1)
  ms=$(printf '%s' "$line" | grep -oE "\( *[0-9.]+ ms per token" | grep -oE "[0-9.]+")
  printf '%-16s %s ms/token\n' "$label" "$ms"
}

one default   X=1
one passive   OMP_WAIT_POLICY=passive
one spin100   GOMP_SPINCOUNT=100
one spin10k   GOMP_SPINCOUNT=10000
one spininf   GOMP_SPINCOUNT=infinite
