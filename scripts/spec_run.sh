#!/bin/bash
# DSpark speculative decode benchmark. Runs under a pty (script) so llama-cli
# does not spin printing "> " when stdin is not a TTY.
cd /home/bianbu/models/v47 || exit 1
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
export LD_LIBRARY_PATH=$BIN
export SPACEMIT_DISABLE_TCM=1
export LLAMA_MOE_IO_THREADS=6

for D in "$@"; do
  echo "===== n-max=$D start $(date +%H:%M:%S) ====="
  timeout 600 script -qec "$BIN/llama-cli -no-cnv -m les-core-real.gguf \
    --moe-experts experts-q4-real --mmap --moe-slot-bank 384 \
    --spec-draft-model dspark-real.gguf --spec-draft-n-max $D \
    -c 2048 -t 8 -n 32 --temp 0 --seed 1 -p 'The capital of France is'" \
    /dev/null > /tmp/spec_$D.out 2>&1
  echo "exit=$? size=$(stat -c%s /tmp/spec_$D.out) $(date +%H:%M:%S)"
  grep -aE "eval time|accept|draft" /tmp/spec_$D.out | tail -3
done
echo "ALL DONE"
