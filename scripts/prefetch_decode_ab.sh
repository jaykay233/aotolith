#!/bin/bash
# Turn the lookahead prefetch on and measure whether the install overlaps compute.
#
# Section 67: every prefetch counter was zero because LLAMA_MOE_LOOKAHEAD_PREFETCH
# is unset, so arm() returns at its enabled guard. The predictor already works
# (pevsave=39), so this is a flag rather than a code change.
#
# The prize is real if it works: install ~125 ms and everything else ~139 ms per
# token, so perfect overlap is 264 -> 139 ms/token, 3.79 -> ~7.2 tok/s. It is
# numerically free because prefetching issues reads, not arithmetic.
#
# Depth is the number of experts read ahead per arm. 8 matches n_expert_used, so
# read_n follows depth by default. Interleaved rounds against prefetch-off,
# because the whole point is a timing claim on a board that drifts.
cd /home/bianbu/models/v47 || exit 1
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
export LD_LIBRARY_PATH=$BIN
export SPACEMIT_DISABLE_TCM=1
export LLAMA_MOE_IO_THREADS=4
export LLAMA_MOE_DECODE_WINDOW=32

one() {
  local tag=$1; shift
  env "$@" timeout 600 "$BIN/llama-completion" \
    -m les-core-real.gguf --moe-experts experts-q4-real --mmap \
    --moe-slot-bank 768 -c 512 -t 4 -n 16 --no-warmup --temp 0 --seed 1 \
    -p "The capital of France is" > /tmp/pf_$tag.out 2>&1
  local ms st
  ms=$(grep -a "eval time" /tmp/pf_$tag.out | tail -1 | sed -E 's/.*\( *([0-9.]+) ms per token.*/\1/')
  st=$(grep -a "moe-ssd\] decode" /tmp/pf_$tag.out | tail -1 | grep -aoE "pmgmt=[0-9.]+ms|inst=[0-9.]+ms|pfskip=[0-9]+|pfread=[0-9]+|pfpub=[0-9]+|pfhit=[0-9]+|pfpredict=[0-9]+" | tr '\n' ' ')
  echo "$tag  ${ms} ms/tok  $st"
}

for r in 1 2; do
  echo "--- round $r $(date +%H:%M:%S) ---"
  one off LLAMA_MOE_LOOKAHEAD_PREFETCH=0
  one d8  LLAMA_MOE_LOOKAHEAD_PREFETCH=1 LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=8
  one d4  LLAMA_MOE_LOOKAHEAD_PREFETCH=1 LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=4
done
echo ALLDONE
