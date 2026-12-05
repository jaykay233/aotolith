#!/bin/bash
# Is -t 8 really 2.2x slower than -t 4, or is that drift?
#
# A single-shot sweep said -t 4 = 253 ms/token and -t 8 = 558 ms/token on
# identical work, while an earlier -t 8 run of the same shape reported 326-354
# ms. Those cannot all be true, and section 42 already established that only
# adjacent interleaved measurements survive this board. So: three rounds, all
# three thread counts inside each round, and compare within rounds.
#
# LLAMA_MOE_IO_THREADS is held at 6 across arms, so if -t 8 loses it is because
# 8 compute workers plus 6 io workers oversubscribe the 8 A100 harts that
# cpu_mask=ff00 binds, not because the io side changed.
cd /home/bianbu/models/v47 || exit 1
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
export LD_LIBRARY_PATH=$BIN
export SPACEMIT_DISABLE_TCM=1
export LLAMA_MOE_IO_THREADS=6
export LLAMA_MOE_DECODE_WINDOW=32

one() {
  local t=$1
  timeout 600 "$BIN/llama-completion" \
    -m les-core-real.gguf --moe-experts experts-q4-real --mmap \
    --moe-slot-bank 768 -c 512 -t $t -n 16 -no-cnv --temp 0 --seed 1 \
    -p "The capital of France is" 2>&1 |
    grep -a "eval time" | tail -1 |
    sed -E "s/.*\( *([0-9.]+) ms per token.*/t=$t \1 ms\/tok/"
}

for r in 1 2 3; do
  echo "--- round $r $(date +%H:%M:%S) ---"
  one 8
  one 4
  one 6
done
echo ALLDONE
