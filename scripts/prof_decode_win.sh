#!/bin/bash
# Re-profile decode at the configuration that actually wins.
#
# The 1.50x imbalance and the 470 ms/token budget in section 62 were both
# measured at bank 384, no decode window, -t 8. The winning configuration is
# -t 4, io 4, bank 768, window 32, and it runs at 255 ms/token, so the budget has
# changed shape. Any next lever has to be chosen from this profile, not that one.
cd /home/bianbu/models/v47 || exit 1
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
export LD_LIBRARY_PATH=$BIN
export SPACEMIT_DISABLE_TCM=1
export LLAMA_MOE_IO_THREADS=4
export LLAMA_MOE_DECODE_WINDOW=32
export GGML_OP_PROFILE=1
$BIN/llama-completion -m les-core-real.gguf --moe-experts experts-q4-real --mmap \
    --moe-slot-bank 768 -c 512 -t 4 -n 24 --temp 0 --seed 1 \
    -p "The capital of France is" > /tmp/profwin.log 2>&1
echo "DONE" >> /tmp/profwin.log
echo READY
