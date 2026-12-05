#!/bin/bash
# A/B the jj-outer loop interchange at 10k, adjacent so the comparison is valid.
set -u
cd /home/bianbu/models/v47 || exit 1
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
export LD_LIBRARY_PATH=$BIN SPACEMIT_DISABLE_TCM=1 LLAMA_MOE_IO_THREADS=6

go() {
    label=$1; shift
    env "$@" GGML_OP_PROFILE=1 "$BIN/llama-completion" -no-cnv \
        -m les-core-real.gguf --moe-experts experts-q4-real --mmap --moe-slot-bank 640 \
        -c 10240 -t 8 -b 10240 -ub 10240 -n 32 --temp 0 --seed 1 -f /tmp/p10k.txt \
        > "/tmp/jj_$label.out" 2> "/tmp/jj_$label.err"
    echo "=== $label"
    grep -aE "prompt eval time|FLASH_ATTN_EXT" "/tmp/jj_$label.err"
    md5sum "/tmp/jj_$label.out"
}

go base BASE=1
go jjouter GGML_FA_GEMM_JJ_OUTER=1
