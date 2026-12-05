#!/bin/bash
# A/B the LMUL=8 attention GEMM at 10k: timing plus byte comparison of the output.
cd /home/bianbu/models/v47 || exit 1
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
export LD_LIBRARY_PATH=$BIN SPACEMIT_DISABLE_TCM=1 LLAMA_MOE_IO_THREADS=6

go() {
    label=$1; shift
    env "$@" GGML_OP_PROFILE=1 "$BIN/llama-completion" -no-cnv \
        -m les-core-real.gguf --moe-experts experts-q4-real --mmap --moe-slot-bank 640 \
        -c 10240 -t 8 -b 10240 -ub 10240 -n 32 --temp 0 --seed 1 -f /tmp/p10k.txt \
        > "/tmp/out_$label.txt" 2> "/tmp/err_$label.txt"
    echo "=== $label"
    grep -aE "prompt eval time|FLASH_ATTN_EXT|MUL_MAT_ID" "/tmp/err_$label.txt"
}

go base BASE=1
go m8r3 GGML_FA_GEMM_M8=1
go m8r2 GGML_FA_GEMM_M8=1 GGML_FA_GEMM_RM=2

echo "=== output md5"
md5sum /tmp/out_base.txt /tmp/out_m8r3.txt /tmp/out_m8r2.txt
