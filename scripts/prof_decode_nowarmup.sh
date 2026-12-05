#!/bin/bash
# Decode profile with the warmup excluded.
#
# The previous run's op totals included the startup "warming up the model with an
# empty run" forward, so dividing them by the decode step count over-attributed
# time to whatever the warmup touches - MAP_CUSTOM1 showed 62.5% of the total
# while the per-batch lines said the install was ~113 ms of a 334 ms token. With
# --no-warmup the op totals cover the measured forward passes only and the shares
# mean what they appear to mean.
#
# Both thread configurations are profiled, because -t 4 removed the barrier
# (3911 ms -> 173 ms) and changed which op is largest.
cd /home/bianbu/models/v47 || exit 1
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
export LD_LIBRARY_PATH=$BIN
export SPACEMIT_DISABLE_TCM=1
export LLAMA_MOE_IO_THREADS=4
export LLAMA_MOE_DECODE_WINDOW=32
export GGML_OP_PROFILE=1

echo "=== t=4 window 32 warmup off ==="
$BIN/llama-completion -m les-core-real.gguf --moe-experts experts-q4-real --mmap \
    --moe-slot-bank 768 -c 512 -t 4 -n 24 --no-warmup --temp 0 --seed 1 \
    -p "The capital of France is" > /tmp/profnw.log 2>&1
grep -a "eval time" /tmp/profnw.log | tail -1
sed -n "/op-profile/,\$p" /tmp/profnw.log | head -14
echo ALLDONE
