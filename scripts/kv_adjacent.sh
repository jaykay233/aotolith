#!/bin/bash
# Compare KV tile heights in one adjacent sequence: 256, then 64, then 128.
#
# The point of larger tiles is the per-tile accumulator traffic: the PV GEMM loads and
# stores VKQ32 in full (Q_TILE * DV floats = 512 KB) on every KV tile, and the softmax
# rescale sweeps the same buffer whenever the running max grows, so both costs halve each
# time the tile height doubles. The 64 and 128 runs are kept adjacent and last so the
# comparison that decides adoption is not a cross-build one.
set -u
SRC=/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/common.h
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
cd /home/bianbu/models/v47 || exit 1
export LD_LIBRARY_PATH=$BIN SPACEMIT_DISABLE_TCM=1 LLAMA_MOE_IO_THREADS=6

for kv in 256 64 128; do
    sed -i "s/^#define GGML_FA_TILE_KV .*/#define GGML_FA_TILE_KV $kv/" "$SRC"
    if ! (cd /home/bianbu/workspace/llama.cpp-omni/build-smt && ninja llama-cli >/tmp/build_kv.log 2>&1); then
        echo "=== KV=$kv BUILD FAILED"; tail -5 /tmp/build_kv.log; continue
    fi
    GGML_OP_PROFILE=1 "$BIN/llama-completion" -no-cnv -m les-core-real.gguf \
        --moe-experts experts-q4-real --mmap --moe-slot-bank 640 \
        -c 10240 -t 8 -b 10240 -ub 10240 -n 32 --temp 0 --seed 1 -f /tmp/p10k.txt \
        > "/tmp/kvx_$kv.out" 2> "/tmp/kvx_$kv.err"
    echo "=== KV=$kv"
    grep -aE "prompt eval time|FLASH_ATTN_EXT" "/tmp/kvx_$kv.err"
    md5sum "/tmp/kvx_$kv.out"
done
