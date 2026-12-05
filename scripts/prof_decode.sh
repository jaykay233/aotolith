#!/bin/bash
# Where do the ~250 ms/token of decode compute actually go?
#
# The I/O story is settled: expert loads run at 4.3-9.3 GB/s from page cache
# (spec_io.py), i.e. ~40 ms/token, while a decode token costs ~300 ms. So decode
# is compute bound and the op profile is the place to look.
#
# No decode window here on purpose: the window changes residency, not compute,
# and this run wants a clean per-op breakdown of a plain 24-token decode.
cd /home/bianbu/models/v47 || exit 1
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
export LD_LIBRARY_PATH=$BIN
export SPACEMIT_DISABLE_TCM=1
export LLAMA_MOE_IO_THREADS=6
export GGML_OP_PROFILE=1
$BIN/llama-completion -no-cnv -m les-core-real.gguf --moe-experts experts-q4-real --mmap \
    --moe-slot-bank 384 -c 512 -t 8 -n 24 --temp 0 --seed 1 \
    -p "The capital of France is" > /tmp/profdec.log 2>&1
echo "DEC_DONE wall=$?" >> /tmp/profdec.log
echo READY
