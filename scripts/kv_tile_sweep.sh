#!/bin/bash
# Sweep GGML_FA_TILE_KV: the QK GEMM's B tile is exactly the size of L1D.
#
# L1D is 64 KB and K_f32 = GGML_FA_TILE_KV * DK * 4 = 64 * 256 * 4 = 64 KB, so B fills
# L1 by itself and the 7 KB A row block evicts it. N = GGML_FA_TILE_KV also sets how many
# 32-lane passes the QK GEMM makes over the 512 KB Q_q: ceil(KV/32), so 64 costs two
# passes over Q and 32 costs one.
#
# Each value is a rebuild plus a 10k run, and the output md5 is checked because fewer or
# more online-softmax tiles can change the renormalisation order.
set -u
SRC=/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/common.h
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
cd /home/bianbu/models/v47 || exit 1
export LD_LIBRARY_PATH=$BIN SPACEMIT_DISABLE_TCM=1 LLAMA_MOE_IO_THREADS=6

orig=$(sed -n 's/^#define GGML_FA_TILE_KV \(.*\)$/\1/p' "$SRC")
echo "=== original GGML_FA_TILE_KV=$orig"

for kv in "$@"; do
    sed -i "s/^#define GGML_FA_TILE_KV .*/#define GGML_FA_TILE_KV $kv/" "$SRC"
    if ! (cd /home/bianbu/workspace/llama.cpp-omni/build-smt && ninja llama-cli >/tmp/build_kv.log 2>&1); then
        echo "=== KV=$kv BUILD FAILED"; tail -5 /tmp/build_kv.log; break
    fi
    "$BIN/llama-completion" -no-cnv -m les-core-real.gguf --moe-experts experts-q4-real \
        --mmap --moe-slot-bank 640 -c 10240 -t 8 -b 10240 -ub 10240 -n 32 \
        --temp 0 --seed 1 -f /tmp/p10k.txt > "/tmp/kv_$kv.out" 2> "/tmp/kv_$kv.err"
    echo "=== KV=$kv"
    grep -aE "prompt eval time|FLASH_ATTN_EXT" "/tmp/kv_$kv.err"
    md5sum "/tmp/kv_$kv.out"
done

sed -i "s/^#define GGML_FA_TILE_KV .*/#define GGML_FA_TILE_KV $orig/" "$SRC"
echo "=== restored GGML_FA_TILE_KV=$orig"
(cd /home/bianbu/workspace/llama.cpp-omni/build-smt && ninja llama-cli >/dev/null 2>&1 && echo "=== rebuilt with $orig")
