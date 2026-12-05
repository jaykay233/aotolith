#!/bin/bash
# DSpark decode sweep under a real pty.
#
# Why the pty and /exit: llama-cli rejects --no-conversation with an error but
# does not return (tools/cli/cli.cpp:360), so it falls into the chat loop. Once
# -p is consumed and n_predict reaches 0, each further iteration generates
# nothing and prints "> " forever - a 500 MB log that never reaches the timing
# print. A pty puts linenoise on a real terminal, and /exit then breaks the loop.
#
# Baseline arm has no draft model so the comparison is same-binary, same-prompt.
cd /home/bianbu/models/v47 || exit 1
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
export LD_LIBRARY_PATH=$BIN
export SPACEMIT_DISABLE_TCM=1
export LLAMA_MOE_IO_THREADS=6

run() {
  local label="$1"; shift
  echo "===== $label start $(date +%H:%M:%S) ====="
  printf "/exit\n" | timeout 600 script -qec "$BIN/llama-cli $*" /dev/null > /tmp/sw_$label.out 2>&1
  echo "exit=$? size=$(stat -c%s /tmp/sw_$label.out) $(date +%H:%M:%S)"
  sed -e 's/\x1b\[[0-9;]*m//g' /tmp/sw_$label.out | grep -a "Generation:" | tail -1
}

COMMON="-m les-core-real.gguf --moe-experts experts-q4-real --mmap --moe-slot-bank 384 \
        -c 2048 -t 8 -n 32 --temp 0 --seed 1 -p \"The capital of France is\""

run base "$COMMON"

for D in 2 4 8; do
  run d$D "$COMMON --spec-draft-model dspark-real.gguf --spec-draft-n-max $D"
done

echo "=== summary ==="
for f in /tmp/sw_base.out /tmp/sw_d2.out /tmp/sw_d4.out /tmp/sw_d8.out; do
  [ -f "$f" ] || continue
  printf "%-12s %s\n" "$(basename "$f" .out)" \
    "$(sed -e 's/\x1b\[[0-9;]*m//g' "$f" | grep -a 'Generation:' | tail -1)"
done
echo ALLDONE
