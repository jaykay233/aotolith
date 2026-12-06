#!/bin/bash
# Re-measure DSpark under the current default decode config.
#
# Every speculative number in FINDINGS (61, 30.2, 30.5) was taken when the per-layer
# decode window was still off, i.e. at 275-303 ms/token with ~425 expert misses and
# 541 MB/token of expert re-reads. That was speculative decoding's whole argument: a
# wide verification batch shares experts, so it amortises a traffic cost that no longer
# exists now that window 64 leaves ~29 misses. The mechanism needs re-measuring, not
# re-arguing.
#
# Same binary, same prompt, temp 0, window on by default, bank 640.
cd /home/bianbu/models/v47 || exit 1
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
export LD_LIBRARY_PATH=$BIN SPACEMIT_DISABLE_TCM=1 LLAMA_MOE_IO_THREADS=6
unset LLAMA_MOE_DECODE_WINDOW

run() {
  local label="$1"; shift
  # llama-cli falls into its chat loop when given --no-conversation, so it needs a real
  # pty and /exit to reach the timing print (FINDINGS 61).
  printf '/exit\n' | timeout 900 script -qec "$BIN/llama-cli $*" /dev/null > /tmp/sp_$label.out 2>&1
  local ms
  ms=$(sed -e 's/\x1b\[[0-9;]*m//g' /tmp/sp_$label.out | grep -a "Generation:" | tail -1)
  printf '%-8s %s\n' "$label" "$ms"
  # Acceptance is visible in the batch widths: a K+1 verification batch followed by a
  # batch of 2 means each round of K drafts yielded one token.
  sed -e 's/\x1b\[[0-9;]*m//g' /tmp/sp_$label.out \
    | grep -aoE 'moe-ssd\] (prefill|decode) #[0-9]+ tok=[0-9]+' | tail -4 | tr '\n' ' '
  echo
}

COMMON="-m les-core-real.gguf --moe-experts experts-q4-real --mmap --moe-slot-bank 640 -c 2048 -t 8 -n 32 --temp 0 --seed 1"

echo "### Paris prompt (the high-acceptance case)"
run base "$COMMON -p \"The capital of France is\""
for D in 2 4 8; do
  run p$D "$COMMON -p \"The capital of France is\" --spec-draft-model dspark-real.gguf --spec-draft-n-max $D"
done

echo "### open-ended prose (the case that decides the default)"
P="One two three four five six seven eight nine ten"
run pbase "$COMMON -n 128 -p \"$P\""
for D in 2 4 8; do
  run n$D "$COMMON -n 128 -p \"$P\" --spec-draft-model dspark-real.gguf --spec-draft-n-max $D"
done
echo ALLDONE
