#!/bin/bash
# After -t 4 wins, how many io threads does it want?
#
# 4 compute workers plus 6 io workers is 10 runnable threads on the 8 A100 harts
# bound by cpu_mask=ff00, so the same oversubscription argument that made -t 4
# beat -t 8 applies to the io side. Interleaved rounds again, because a single
# pass cannot separate an effect from drift on this board.
#
# The anchor check runs last: a thread-count change must not move the reference
# token stream, and if some kernel's accumulation order depends on the worker
# count this is where it would show.
cd /home/bianbu/models/v47 || exit 1
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
export LD_LIBRARY_PATH=$BIN
export SPACEMIT_DISABLE_TCM=1
export LLAMA_MOE_DECODE_WINDOW=32

one() {
  local io=$1
  LLAMA_MOE_IO_THREADS=$io timeout 600 "$BIN/llama-completion" \
    -m les-core-real.gguf --moe-experts experts-q4-real --mmap \
    --moe-slot-bank 768 -c 512 -t 4 -n 16 -no-cnv --temp 0 --seed 1 \
    -p "The capital of France is" 2>&1 |
    grep -a "eval time" | tail -1 |
    sed -E "s/.*\( *([0-9.]+) ms per token.*/io=$io \1 ms\/tok/"
}

for r in 1 2 3; do
  echo "--- round $r $(date +%H:%M:%S) ---"
  one 2
  one 4
  one 6
done

echo "=== anchor at t=4 io=4 ==="
LLAMA_MOE_IO_THREADS=4 timeout 600 "$BIN/llama-completion" \
  -m les-core-real.gguf --moe-experts experts-q4-real --mmap \
  --moe-slot-bank 768 -c 512 -t 4 -n 60 -no-cnv --temp 0 --seed 1 \
  -p "The capital of France is" 2>/dev/null | md5sum
echo ALLDONE
