#!/bin/bash
# 10k prefill with the tiled-attention section timers on.
#
# Compared with /tmp/pp10k.sh, two knobs are dropped and both are deliberate:
#
#   LLAMA_MOE_DECODE_WINDOW=64 / LLAMA_MOE_LOOKAHEAD_PREFETCH=1
#       The decode cache sizes itself per layer, and at 64 slots over 40 layers of
#       1.69 MB experts it is 4.4 GB. With both set the memory projection is
#       16061 MiB against 15997 MiB of host, so the run is killed; without them
#       it is 11633 MiB. A prefill measurement does not use the decode cache.
#
#   GGML_OP_PROFILE
#       Not needed: the FA section timers answer the question on their own.
#
# -c 10240 because the 10k prompt tokenises to 8511.
cd /home/bianbu/models/v47 || exit 1
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
export LD_LIBRARY_PATH=$BIN SPACEMIT_DISABLE_TCM=1 LLAMA_MOE_IO_THREADS=6
export GGML_FA_TILED_SECTIONS=1
START=$(date +%s)
$BIN/llama-completion -no-cnv -m les-core-real.gguf --moe-experts experts-q4-real --mmap \
    --moe-slot-bank 640 -c 10240 -t 8 -b 10240 -ub 10240 -n 1 --temp 0 --seed 1 \
    -f /tmp/p10k.txt > /tmp/fa_sec_10k.log 2>&1
END=$(date +%s)
echo "PP_DONE wall=$((END-START))s" >> /tmp/fa_sec_10k.log
