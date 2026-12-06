#!/bin/bash
# Canonical 10k prefill + decode measurement and the three reference anchors.
#
# The one non-obvious flag is `-b 10240`. Without it the prompt is chunked into
# 2048-token batches and every batch re-reads the expert pool from NVMe - 76.8 GB
# instead of 22.8 GB for one 10k prefill, 62 s of it (FINDINGS 76). The batch is a
# scheduling decision, so the reference hashes are unchanged.
set -u
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
export LD_LIBRARY_PATH=$BIN
export SPACEMIT_DISABLE_TCM=1
export LLAMA_MOE_IO_THREADS=4
export LLAMA_MOE_LOOKAHEAD_PREFETCH=1
export LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=8
cd /home/bianbu/models/v47 || exit 1

C=(-m les-core-real.gguf --moe-experts experts-q4-real --mmap --moe-slot-bank 2560
   -t 8 -no-cnv --temp 0 --seed 1)

echo "--- standard -n 60   want 538a01ea67932df3700293ec90255be0"
"$BIN/llama-completion" "${C[@]}" -c 512 -n 60 -p "The capital of France is" 2>/dev/null | md5sum

echo "--- masked 435w      want 9df75ffe92613a3f028587a53f6e69da"
"$BIN/llama-completion" "${C[@]}" -c 2048 -ub 1024 -n 32 -f /tmp/p512.txt 2>/dev/null | md5sum

echo "--- 10k              want 35abb48ddafd70f4e11bf3b063dbd7ba"
"$BIN/llama-completion" "${C[@]}" -c 12288 -b 10240 -ub 10240 -n 32 -f /tmp/p10k.txt \
    2>/tmp/bench_10k.err | md5sum
grep -aE "prompt eval time|: *eval time" /tmp/bench_10k.err
grep -a "total\[final\]" /tmp/bench_10k.err | tail -1
