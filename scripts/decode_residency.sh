#!/bin/bash
# Decode throughput vs expert residency. Every decode read is currently a miss
# ("hit=0" at every layer), so a token re-reads 40 layers x 8 experts x 1.69 MB ~= 540 MB,
# which at the measured page-cache bandwidth caps decode near 6 tok/s. The levers that
# reduce bytes per token are the slot bank and the decode cache window, both runtime knobs.
set -uo pipefail
cd /home/bianbu/models/v47 || exit 1
BIN=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
export LD_LIBRARY_PATH=$BIN SPACEMIT_DISABLE_TCM=1 LLAMA_MOE_IO_THREADS=4

N=${N:-48}
for cfg in "640::" "640:1:" "1024:1:" "1536:1:" "2048:1:"; do
    bank=$(echo "$cfg" | cut -d: -f1)
    win=$(echo "$cfg" | cut -d: -f2)
    envs=()
    [ -n "$win" ] && envs+=("LLAMA_MOE_DECODE_WINDOW=$win")

    # warm the page cache and the bank, then measure the second pass
    for pass in 1 2; do
        t0=$(date +%s%N)
        out=$(env "${envs[@]}" "$BIN/llama-completion" \
            -m les-core-real.gguf --moe-experts experts-q4-real --mmap \
            --moe-slot-bank "$bank" -c 4096 -t 8 -no-cnv --temp 0 --seed 1 \
            -p "The capital of France is" -n "$N" 2>&1)
        t1=$(date +%s%N)
        ms=$(( (t1 - t0) / 1000000 ))
        summ=$(echo "$out" | grep -aE "total\[decode\]" | tail -1)
        cache=$(echo "$out" | grep -a "decode-cache:" | head -1 | sed 's/.*decode-cache: *//')
        if [ "$pass" = "2" ]; then
            # prefill of the 6-token prompt is subtracted via the reported prompt eval time
            pp=$(echo "$out" | grep -a "prompt eval time" | sed -E 's/.*= *([0-9.]+) ms.*/\1/' | head -1)
            pp=${pp:-0}
            dec=$(( ms - ${pp%.*} ))
            tps=$(awk -v n="$N" -v d="$dec" 'BEGIN{ if (d>0) printf "%.2f", n*1000/d; else print "n/a" }')
            echo "bank=$bank window=${win:-off} wall=${ms}ms prompt=${pp%.*}ms decode=${dec}ms -> $tps tok/s"
            echo "   $summ"
            echo "   cache: $cache"
        fi
    done
done
