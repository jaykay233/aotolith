#!/bin/bash
# Full op profile at 10k on the current build, to establish the time budget and
# what the floors actually are before choosing the next lever.
#
# -n 1 so this is prompt eval only. Decode cache knobs are dropped for the same
# reason fa_sec_10k.sh drops them: a 64-wide window over 40 layers of 1.69 MB
# experts projects past host RAM and the run gets killed.
cd /home/bianbu/models/v47 || exit 1
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
export LD_LIBRARY_PATH=$BIN
export SPACEMIT_DISABLE_TCM=1
export LLAMA_MOE_IO_THREADS=6
export GGML_OP_PROFILE=1
START=$(date +%s)
$BIN/llama-completion -no-cnv -m les-core-real.gguf --moe-experts experts-q4-real --mmap \
    --moe-slot-bank 640 -c 10240 -t 8 -b 10240 -ub 10240 -n 1 --temp 0 --seed 1 \
    -f /tmp/p10k.txt > /tmp/prof10k.log 2>&1
END=$(date +%s)
echo "PP_DONE wall=$((END-START))s" >> /tmp/prof10k.log
