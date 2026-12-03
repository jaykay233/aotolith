#!/bin/bash
# 真权重基准。分四档跑，把 I/O、算力、缓存命中三者分开。
#
# 用法: bench_real.sh [les-core] [experts-dir]
#
# 注意 LLAMA_MOE_* 都是环境变量；槽位总量是 CLI 参数 --moe-slot-bank。
# 关键指标不只是 tok/s，还有 hit 率 —— 零权重的路由近似均匀（最坏情况），
# 真权重的专家分布是偏斜的，热缓存下 miss 会显著少于 320/token。
set -uo pipefail

V47=/home/bianbu/models/v47
MODEL="${1:-$V47/les-core-real.gguf}"
EXPERTS="${2:-$V47/experts-q4-real}"
BUILD=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin
OUT=${OUT:-/tmp/bench_real.txt}
BANK=${BANK:-640}
NGEN=${NGEN:-48}
PROMPT="The capital of France is"

export LD_LIBRARY_PATH=$BUILD
export SPACEMIT_DISABLE_TCM=1
export LLAMA_MOE_IO_THREADS=4

# 固定条件：贪心解码 + 固定 seed，避免采样噪声干扰计时。
run() {
    local tag="$1" desc="$2" bank="$3"; shift 3
    {
        echo "########## $tag : $desc"
        echo "  bank=$bank  extra: $*"
        env "$@" $BUILD/llama-completion \
            -m "$MODEL" --moe-experts "$EXPERTS" --mmap \
            --moe-slot-bank "$bank" \
            -c 4096 -t 8 -no-cnv --temp 0 --seed 1 \
            -p "$PROMPT" -n "$NGEN" 2>&1
        echo
    } >> "$OUT"
}

: > "$OUT"
{
    echo "model   : $MODEL"
    echo "experts : $EXPERTS"
    echo "bank    : $BANK"
    echo "date    : $(date)"
    echo
} >> "$OUT"

# 1. 小 bank：缓存少，看 miss 对速度的支配程度
run bank128 "小缓存 128 槽" 128

# 2. 默认 bank + 正常读盘：第一次，专家基本全 miss
run cold "$BANK 槽，冷缓存" "$BANK"

# 3. 同 bank 再跑：专家已驻留，hit 率体现真实路由偏斜
run warm "$BANK 槽，热缓存（第二次）" "$BANK"

# 4. 空读：完全不落盘，把「结构 + 算力」和「I/O」分开
run noread "$BANK 槽，空读（只算结构+算力）" "$BANK" LLAMA_MOE_SKIP_READ=1

{
    echo "########## 汇总"
    grep -aE "Generation:|Prompt eval time" "$OUT" | sed 's/^/  /'
    echo
    grep -aE "^\[moe-ssd\] decode #1 |^\[moe-ssd\] total\[decode\]" "$OUT" | sed 's/^/  /'
} >> "$OUT" 2>/dev/null

echo "=========== 结果 ($OUT)"
grep -aE "Generation:" "$OUT"
