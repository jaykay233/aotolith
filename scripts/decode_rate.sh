#!/bin/bash
# Steady-state decode rate, by difference of two generation lengths.
#
# Timing a single short run measures model load plus window warm-up as much as
# steady-state decode: a first pass showed 33.75 s for 64 tokens, most of it load,
# and 237 MiB/token of expert reads against the 111 MiB steady-state figure
# because the per-layer windows start empty.
#
# Running the same arm at two lengths and taking the slope cancels everything that
# is fixed per process. The slope is the number to compare against "257.4 ms/token".
#
# Usage: decode_rate.sh <window> [short] [long]      default 64 and 160
set -uo pipefail

W=${1:?window}
N1=${2:-64}
N2=${3:-160}

cd /home/bianbu/models/v47 || exit 1
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
export LD_LIBRARY_PATH=$BIN
export SPACEMIT_DISABLE_TCM=1
export LLAMA_MOE_IO_THREADS=4
export LLAMA_MOE_LOOKAHEAD_PREFETCH=1
export LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=8

BANK=$((40 * W))

run() {
    local n=$1
    local s e
    s=$(date +%s.%N)
    LLAMA_MOE_DECODE_WINDOW=$W LLAMA_MOE_SLOT_BANK_CAP=$W \
        "$BIN/llama-completion" -m les-core-real.gguf --moe-experts experts-q4-real \
        --mmap --moe-slot-bank "$BANK" -c 1024 -t 8 -n "$n" -no-cnv \
        --temp 0 --seed 1 -p "The capital of France is" \
        > "/tmp/dr_${W}_${n}.txt" 2> "/tmp/dr_${W}_${n}.log"
    e=$(date +%s.%N)
    echo "$(echo "$e - $s" | bc)"
}

T1=$(run "$N1")
T2=$(run "$N2")

python3 - "$W" "$N1" "$T1" "$N2" "$T2" <<'PY'
import sys, hashlib
w, n1, t1, n2, t2 = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
dn = n2 - n1
dt = t2 - t1
print("window=%s  %d tok in %.3fs   %d tok in %.3fs" % (w, n1, t1, n2, t2))
print("  marginal: %.3f ms/token -> %.3f tok/s   (drops load + window warm-up)" % (dt / dn * 1000.0, dn / dt))
PY

MD=$(md5sum < "/tmp/dr_${W}_${N1}.txt" | cut -d' ' -f1)
echo "  md5(-n $N1) = $MD"
grep -a "total\[decode\]" "/tmp/dr_${W}_${N2}.log" | tail -1 | sed 's/^/  /'
