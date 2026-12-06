#!/bin/bash
# Decode: does a larger per-layer window buy anything now that prefetch is on?
#
# Section 73 leaves decode at 257.4 ms/token (3.89 tok/s) with lookahead prefetch
# at depth 8, window 32. The decode profile bills install at 47% of that, and the
# miss set is 111 MiB at 0.86 GB/s = 129 ms, so install is at the device ceiling and
# the only way to move it is to miss fewer bytes.
#
# The earlier window sweep (16/32/64) predates prefetch and predates the RAM cap
# being lifted, and it was run with bank = 40*window which at window 64 needs
# 40*64*1.69 MiB = 4.3 GiB resident. free -g shows about 10 GiB available, so this
# time 64 fits. 96 would be 6.5 GiB and is the last arm that plausibly fits.
#
# Bit-exactness is not at risk: the window only decides which experts are resident,
# and every expert is the same bytes whichever slot it lands in. The standard anchor
# is checked on each arm anyway because that claim has been wrong before.
#
# Usage: decode_window2.sh [arm ...]   arms: 32 64 96
set -uo pipefail

cd /home/bianbu/models/v47 || exit 1
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
export LD_LIBRARY_PATH=$BIN
export SPACEMIT_DISABLE_TCM=1
export LLAMA_MOE_IO_THREADS=4
export LLAMA_MOE_LOOKAHEAD_PREFETCH=1
export LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=8

ARMS=${*:-"32 64 96"}
NGEN=64
OUT=/tmp/decode_window2.txt
: > "$OUT"

for W in $ARMS; do
    BANK=$((40 * W))
    echo "########## window=$W bank=$BANK resident=$((BANK * 1769472 / 1024 / 1024))MiB"
    S=$(date +%s.%N)
    LLAMA_MOE_DECODE_WINDOW=$W \
    LLAMA_MOE_SLOT_BANK_CAP=$W \
        $BIN/llama-completion -m les-core-real.gguf --moe-experts experts-q4-real \
        --mmap --moe-slot-bank "$BANK" -c 512 -t 8 -n $NGEN -no-cnv \
        --temp 0 --seed 1 -p "The capital of France is" \
        > /tmp/dw_${W}.txt 2> /tmp/dw_${W}.log
    E=$(date +%s.%N)
    EL=$(echo "$E - $S" | bc)
    MD=$(md5sum < /tmp/dw_${W}.txt | cut -d' ' -f1)
    # hit/miss from the last decode summary the slot manager prints
    HM=$(grep -a "total\[decode\]" /tmp/dw_${W}.log | tail -1)
    printf 'window=%-3s elapsed=%8.3fs tok/s=%6.3f md5=%s\n' \
        "$W" "$EL" "$(echo "scale=6; $NGEN / $EL" | bc)" "$MD" | tee -a "$OUT"
    echo "    $HM" | tee -a "$OUT"
done

echo
echo "=== summary ==="
grep -a "window=" "$OUT"
