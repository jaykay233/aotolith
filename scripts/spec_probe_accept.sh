#!/bin/bash
# Direct acceptance measurement. LLAMA_SPEC_PROBE=1 makes server-context print
# `[spec] draft=<K> acc=<accepted>` per round, which is the authoritative number;
# the batch widths in the moe log are only a proxy for it.
#
# Run with the window ON (default) and off, on both prompts, so acceptance and
# throughput can be attributed separately: acceptance is a property of the draft
# model, throughput is acceptance times the cost of a round.
cd /home/bianbu/models/v47 || exit 1
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
export LD_LIBRARY_PATH=$BIN SPACEMIT_DISABLE_TCM=1 LLAMA_MOE_IO_THREADS=6
export LLAMA_SPEC_PROBE=1
unset LLAMA_MOE_DECODE_WINDOW LLAMA_MOE_WINDOW_MAX_ROWS

COMMON="-m les-core-real.gguf --moe-experts experts-q4-real --mmap --moe-slot-bank 640 -c 2048 -t 8 --temp 0 --seed 1"

run() {
  local label="$1"; shift
  printf '/exit\n' | timeout 900 script -qec "$BIN/llama-cli $*" /dev/null > /tmp/pr_$label.out 2>&1
  local gen
  gen=$(sed -e 's/\x1b\[[0-9;]*m//g' /tmp/pr_$label.out | grep -a "Generation:" | tail -1)
  # [spec] draft=K acc=A -> acceptance rate and accepted-per-round
  local spec
  spec=$(sed -e 's/\x1b\[[0-9;]*m//g' /tmp/pr_$label.out | grep -aoE "draft=[0-9]+ acc=[0-9]+" \
         | sed -E 's/draft=([0-9]+) acc=([0-9]+)/\1 \2/' \
         | awk '{d+=$1; a+=$2; n++; if($1>0) dd+=$1} END{printf "rounds=%d drafted=%d accepted=%d acc/round=%.2f accept_rate=%.1f%%", n, d, a, (n?a/n:0), (dd?100*a/dd:0)}')
  printf '%-10s %-46s %s\n' "$label" "$gen" "$spec"
}

P="One two three four five six seven eight nine ten"
for D in 2 4 8 10; do
  run d$D "$COMMON -n 128 -p \"$P\" --spec-draft-model dspark-real.gguf --spec-draft-n-max $D"
done
echo "--- Paris (high-acceptance control) ---"
run paris "$COMMON -n 32 -p \"The capital of France is\" --spec-draft-model dspark-real.gguf --spec-draft-n-max 10"
echo ALLDONE
