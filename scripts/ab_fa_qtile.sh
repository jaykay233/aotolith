#!/bin/bash
# Interleaved A/B: GGML_FA_TILE_Q 512 vs 256 at 10k prefill.
#
# The only library that differs between the two builds is libggml-cpu.so (the
# flash-attention code lives there); every other .so is byte-identical, so the
# A/B is a single-file swap. Both variants are kept in /tmp.
#
# Why this is worth re-testing: section 53.2 paired two KV tiles so QK runs at
# N=128, which widened the per-thread KQ and mask buffers by 256 KB each. The
# per-thread working set is now Q_q+2*KQ+2*mask+VKQ32+V32+K_f32 ~ 1.77 MB, so
# eight threads hold 14 MB against 4 MB of shared L2. Section 43.3 picked
# Q_TILE=512 when that was not true.
#
# Adjacent runs only: the board drifts between sessions (section 41.5).
cd /home/bianbu/models/v47 || exit 1
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
export LD_LIBRARY_PATH=$BIN
export SPACEMIT_DISABLE_TCM=1
export LLAMA_MOE_IO_THREADS=6

one() {
  local q=$1 round=$2
  cp -f /tmp/ggmlcpu-q$q.so $BIN/libggml-cpu.so || { echo "swap failed"; return 1; }
  local out
  out=$($BIN/llama-completion -no-cnv -m les-core-real.gguf --moe-experts experts-q4-real \
    --mmap --moe-slot-bank 640 -c 10240 -t 8 -b 10240 -ub 10240 -n 1 --temp 0 --seed 1 \
    -f /tmp/p10k.txt 2>&1)
  local ms tok tps
  ms=$(echo "$out"  | grep -a "prompt eval time" | sed -E 's/.*= +([0-9.]+) ms.*/\1/')
  tok=$(echo "$out" | grep -a "prompt eval time" | sed -E 's/.*ms \/ +([0-9]+) tokens.*/\1/')
  tps=$(echo "$out" | grep -a "prompt eval time" | sed -E 's/.*, +([0-9.]+) tokens per second.*/\1/')
  printf "round=%s Q=%s ms=%s tokens=%s tok/s=%s\n" "$round" "$q" "$ms" "$tok" "$tps"
}

for r in 1 2; do
  one 512 "$r"
  one 256 "$r"
done
cp -f /tmp/ggmlcpu-q512.so $BIN/libggml-cpu.so
echo "AB DONE (restored Q=512)"
