#!/bin/bash
# Split the thread pools: decode wants 4, prefill wants 8.
#
# -t 8 loses to -t 4 on decode because 8 compute workers plus io workers
# oversubscribe the 8 A100 harts. Prefill is a different regime - long GEMMs with
# no per-token expert install - so it should still want the full cluster.
# llama.cpp already separates the two: -t is decode, -tb is batch/prefill.
#
# Also re-checks the masked 435-word anchor at -t 4, since the standard anchor
# passing does not by itself cover the masked path.
cd /home/bianbu/models/v47 || exit 1
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
export LD_LIBRARY_PATH=$BIN
export SPACEMIT_DISABLE_TCM=1
export LLAMA_MOE_DECODE_WINDOW=32

echo "=== masked 435w anchor, t=4 io=4 ==="
LLAMA_MOE_IO_THREADS=4 timeout 600 "$BIN/llama-completion" \
  -m les-core-real.gguf --moe-experts experts-q4-real --mmap \
  --moe-slot-bank 768 -c 1024 -t 4 -ub 1024 -n 32 -no-cnv --temp 0 --seed 1 \
  -f /tmp/p512.txt 2>/dev/null | md5sum

echo "=== 10k prefill, t=4 tb=8 ==="
S=$(date +%s)
LLAMA_MOE_IO_THREADS=4 timeout 900 "$BIN/llama-completion" \
  -m les-core-real.gguf --moe-experts experts-q4-real --mmap \
  --moe-slot-bank 768 -c 10240 -t 4 -tb 8 -b 10240 -ub 10240 -n 1 -no-cnv \
  --temp 0 --seed 1 -f /tmp/p10k.txt > /tmp/pp_t4.log 2>&1
E=$(date +%s)
grep -a "prompt eval time" /tmp/pp_t4.log | tail -1
echo "wall=$((E-S))s"

echo "=== 10k anchor, t=4 tb=8 ==="
LLAMA_MOE_IO_THREADS=4 timeout 900 "$BIN/llama-completion" \
  -m les-core-real.gguf --moe-experts experts-q4-real --mmap \
  --moe-slot-bank 768 -c 10240 -t 4 -tb 8 -b 10240 -ub 10240 -n 32 -no-cnv \
  --temp 0 --seed 1 -f /tmp/p10k.txt 2>/dev/null | md5sum
echo ALLDONE
