#!/bin/bash
# Resident expert cache: does a bigger slot bank move hits off NVMe?
#
# Decode reads 8 experts x 40 layers x 1.66 MB = 531 MiB per token. At the
# measured 1.05 GB/s device ceiling that is 0.51 s/token, i.e. ~2 tok/s, which
# is what decode delivers. The only way past it is for those experts to be
# resident, so this sweeps the slot bank ceiling.
#
# The bank is a hard-capped shared bank: llama-model.cpp throws above
# 32 * n_moe_layers = 1280 slots at 40 MoE layers. Each slot is 1.66 MB, so
# 1280 slots is ~2.1 GB of RAM. That RAM comes out of the page cache, which is
# what is currently holding ~12.8 GB of the 17 GB expert set, so a larger bank
# is not automatically a win - hence the measurement.
cd /home/bianbu/models/v47 || exit 1
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
export LD_LIBRARY_PATH=$BIN
export SPACEMIT_DISABLE_TCM=1
export LLAMA_MOE_IO_THREADS=6

for BANK in 1280 768 384; do
  for WIN in 32 16; do
    label="b${BANK}w${WIN}"
    echo "===== $label start $(date +%H:%M:%S) ====="
    LLAMA_MOE_DECODE_WINDOW=$WIN timeout 600 "$BIN/llama-completion" \
      -m les-core-real.gguf --moe-experts experts-q4-real --mmap \
      --moe-slot-bank $BANK -c 512 -t 8 -n 24 -no-cnv --temp 0 --seed 1 \
      -p "The capital of France is" > /tmp/bank_$label.out 2>&1
    echo "exit=$? $(date +%H:%M:%S)"
    grep -a "eval time" /tmp/bank_$label.out | tail -1 | sed 's/.*eval time = *//'
    grep -a "total\[final\]" /tmp/bank_$label.out | tail -1
  done
done
echo ALLDONE
