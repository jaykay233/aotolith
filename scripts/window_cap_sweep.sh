#!/bin/bash
# Does a longer decode window pay? The bank cap is now liftable.
#
# Section 65 established the trade precisely: the window's misses are NVMe reads
# at 0.86 GB/s while the experts it displaces would have been page-cache reads at
# 5.0 GB/s. So a bigger window cuts miss count (good) while shrinking the page
# cache and the bank is sized in RAM (bad). At 1.69 MB per slot:
#
#   window  slots   resident
#     32    1280    2.1 GB   <- current, capped here
#     64    2560    4.3 GB
#     96    3840    6.4 GB
#    128    5120    8.6 GB
#
# 8.6 GB against 16 GB of RAM with 12.8 GB currently in page cache means the last
# arms will start evicting everything, which is the point of measuring rather than
# extrapolating. Interleaved rounds so drift cannot be mistaken for an effect.
cd /home/bianbu/models/v47 || exit 1
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
export LD_LIBRARY_PATH=$BIN
export SPACEMIT_DISABLE_TCM=1
export LLAMA_MOE_IO_THREADS=4
export LLAMA_MOE_SLOT_BANK_CAP=128

one() {
  local win=$1 bank=$2
  LLAMA_MOE_DECODE_WINDOW=$win timeout 600 "$BIN/llama-completion" \
    -m les-core-real.gguf --moe-experts experts-q4-real --mmap \
    --moe-slot-bank $bank -c 512 -t 4 -n 16 --no-warmup --temp 0 --seed 1 \
    -p "The capital of France is" > /tmp/w_${win}.out 2>&1
  local ms tok
  ms=$(grep -a "eval time" /tmp/w_${win}.out | tail -1 | sed -E 's/.*\( *([0-9.]+) ms per token.*/\1/')
  # Misses and bytes are per decode step, which is what the window governs.
  local st
  st=$(grep -a "moe-ssd\] decode" /tmp/w_${win}.out | tail -1 |
       sed -E 's/.*miss=([0-9]+) hit=([0-9]+).*bytes=([0-9]+)MiB.*par=([0-9.]+) io=([0-9]+)MiB\/s.*/miss=\1 hit=\2 \3MiB par=\4 io=\5/')
  echo "win=$win bank=$bank  ${ms} ms/tok  $st"
}

for r in 1 2; do
  echo "--- round $r $(date +%H:%M:%S) ---"
  one 32 1280
  one 64 2560
  one 96 3840
done
echo ALLDONE
