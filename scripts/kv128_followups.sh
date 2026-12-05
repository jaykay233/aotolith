#!/bin/bash
# Follow-ups on the adopted KV = 128 tile height.
#
# 1. KV = 256, with the K-pack scratch bound raised to match. The per-tile accumulator
#    traffic halves again, but KQ, mask32 and VKQ32 each become 512 KB per thread, so the
#    working set grows from 1.8 MB to 2.6 MB per thread and L2 may stop covering it.
# 2. Q_TILE = 256 at KV = 128. The §32 sweep that chose Q_TILE = 512 ran at KV = 64, where
#    a larger Q tile amortised the K pack. Doubling the KV tile changed that trade, so the
#    choice is re-measured rather than assumed.
set -u
HDR=/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/common.h
KPK=/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/ssm_conv_rvv.cpp
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
cd /home/bianbu/models/v47 || exit 1
export LD_LIBRARY_PATH=$BIN SPACEMIT_DISABLE_TCM=1 LLAMA_MOE_IO_THREADS=6

run() {
    label=$1
    GGML_OP_PROFILE=1 "$BIN/llama-completion" -no-cnv -m les-core-real.gguf \
        --moe-experts experts-q4-real --mmap --moe-slot-bank 640 \
        -c 10240 -t 8 -b 10240 -ub 10240 -n 32 --temp 0 --seed 1 -f /tmp/p10k.txt \
        > "/tmp/f_$label.out" 2> "/tmp/f_$label.err"
    echo "=== $label"
    grep -aE "prompt eval time|FLASH_ATTN_EXT" "/tmp/f_$label.err"
    md5sum "/tmp/f_$label.out"
}

build() {
    (cd /home/bianbu/workspace/llama.cpp-omni/build-smt && ninja llama-cli >/tmp/build_f.log 2>&1) \
        || { echo "BUILD FAILED"; tail -5 /tmp/build_f.log; return 1; }
}

# 1. KV = 256
sed -i "s/float scratch\[128 \* BLK_D\];/float scratch[256 * BLK_D];/" "$KPK"
sed -i "s/GGML_ASSERT(kv_tile <= 128 \&\&/GGML_ASSERT(kv_tile <= 256 \&\&/" "$KPK"
sed -i "s/^#define GGML_FA_TILE_KV .*/#define GGML_FA_TILE_KV 256/" "$HDR"
build && run kv256

# 2. KV = 128, Q_TILE = 256
sed -i "s/float scratch\[256 \* BLK_D\];/float scratch[128 * BLK_D];/" "$KPK"
sed -i "s/GGML_ASSERT(kv_tile <= 256 \&\&/GGML_ASSERT(kv_tile <= 128 \&\&/" "$KPK"
sed -i "s/^#define GGML_FA_TILE_KV .*/#define GGML_FA_TILE_KV 128/" "$HDR"
sed -i "s/^#define GGML_FA_TILE_Q  .*/#define GGML_FA_TILE_Q  256/" "$HDR"
build && run q256kv128

# 3. restated reference: Q_TILE back to 512 at KV = 128
sed -i "s/^#define GGML_FA_TILE_Q  .*/#define GGML_FA_TILE_Q  512/" "$HDR"
build && run q512kv128
