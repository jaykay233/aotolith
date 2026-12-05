#!/bin/bash
# A/B the lookahead expert prefetch at 10k prefill.
#
# The 10k profile shows pread_wall=15475ms at io=1032 MiB/s (the device ceiling)
# but pfskip=0 pfhit=0 usedpf=0, i.e. every expert read is issued at layer start
# and blocks the compute threads. MAP_CUSTOM1 is 16.1 s, which is that stall paid
# inline. The device delivers 15.9 GB in 15.5 s, and the run spends 296 s, so the
# read duty cycle is 5%; a real pipeline should hide nearly all of it.
#
# Section 27 falsified posix_fadvise prefetch (205.6 -> 207.8 s), but fadvise is
# advisory and does not issue the read on a worker. This tests the built-in
# lookahead path, which does.
#
# Decode-window knobs are deliberately absent: window x 40 layers of 1.69 MB
# experts projects past host RAM and the run gets killed.
cd /home/bianbu/models/v47 || exit 1
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
export LD_LIBRARY_PATH=$BIN
export SPACEMIT_DISABLE_TCM=1
export LLAMA_MOE_IO_THREADS=6

one() {
  local tag=$1 round=$2
  if [ "$tag" = pf1 ]; then
    export LLAMA_MOE_LOOKAHEAD_PREFETCH=1
  else
    unset LLAMA_MOE_LOOKAHEAD_PREFETCH
  fi
  local out
  out=$($BIN/llama-completion -no-cnv -m les-core-real.gguf --moe-experts experts-q4-real \
    --mmap --moe-slot-bank 640 -c 10240 -t 8 -b 10240 -ub 10240 -n 1 --temp 0 --seed 1 \
    -f /tmp/p10k.txt 2>&1)
  local ms tps
  ms=$(echo "$out"  | grep -a "prompt eval time" | sed -E 's/.*= +([0-9.]+) ms.*/\1/')
  tps=$(echo "$out" | grep -a "prompt eval time" | sed -E 's/.*, +([0-9.]+) tokens per second.*/\1/')
  local moe
  moe=$(echo "$out" | grep -a "prefill #2" | sed -E 's/.*pread_wall=([0-9]+)ms.*par=([0-9.]+).*pfhit=([0-9]+).*/pread_wall=\1 par=\2 pfhit=\3/')
  printf "round=%s tag=%s ms=%s tok/s=%s %s\n" "$round" "$tag" "$ms" "$tps" "$moe"
}

for r in 1 2; do
  one pf0 "$r"
  one pf1 "$r"
done
echo "PF AB DONE"
