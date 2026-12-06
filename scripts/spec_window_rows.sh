#!/bin/bash
# Let verification batches use the decode window.
#
# LLAMA_MOE_WINDOW_MAX_ROWS defaults to 1, so a speculative verification batch leaves
# window_mode, takes the shared prefill view, and clear_layer_cache() wipes every layer
# it touches -- hit=0 and unique/l 14 -> 37 in the D=8 logs. That is a configurable
# exclusion, not a law, so test whether letting the batch into the window changes the
# verdict. Capacity allows it: 64 cache slots per layer hold min(rows*8, 256) worst case.
cd /home/bianbu/models/v47 || exit 1
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
export LD_LIBRARY_PATH=$BIN SPACEMIT_DISABLE_TCM=1 LLAMA_MOE_IO_THREADS=6
unset LLAMA_MOE_DECODE_WINDOW

run() {
  local label="$1"; shift
  printf '/exit\n' | timeout 900 script -qec "$BIN/llama-cli $*" /dev/null > /tmp/sr_$label.out 2>&1
  printf '%-10s %s\n' "$label" \
    "$(sed -e 's/\x1b\[[0-9;]*m//g' /tmp/sr_$label.out | grep -a 'Generation:' | tail -1)"
  sed -e 's/\x1b\[[0-9;]*m//g' /tmp/sr_$label.out | grep -a "窗口覆盖批宽" | tail -1
}

COMMON="-m les-core-real.gguf --moe-experts experts-q4-real --mmap --moe-slot-bank 640 -c 2048 -t 8 -n 32 --temp 0 --seed 1 -p \"The capital of France is\""
DRAFT="--spec-draft-model dspark-real.gguf"

export LLAMA_MOE_WINDOW_MAX_ROWS=8
echo "### rows=8, Paris"
run w_base "$COMMON"
run w_d2   "$COMMON $DRAFT --spec-draft-n-max 2"
run w_d4   "$COMMON $DRAFT --spec-draft-n-max 4"
echo "### rows=8, prose"
P="One two three four five six seven eight nine ten"
run w_pbase "$COMMON -n 128 -p \"$P\""
run w_pd4   "$COMMON -n 128 -p \"$P\" $DRAFT --spec-draft-n-max 4"
echo ALLDONE
