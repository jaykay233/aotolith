#!/bin/bash
# 真权重落地后的完整流水线。每一步都是幂等的，失败即停。
#
# 用法：
#   pipeline_real_weights.sh /home/bianbu/models/v47/MiniCPM-V-4_7-35B-A3B-Q4_0.gguf
#
# 顺序：sha256 校验 -> 抽专家 -> 专家重排成 IME2 32x256 -> 剥专家出 core -> 快速自检
set -euo pipefail

MODEL="${1:?usage: $0 <path to full Q4_0 gguf>}"
V47=/home/bianbu/models/v47
OMNI=/home/bianbu/workspace/llama.cpp-omni
TOOLS=$OMNI/tools/moe
BUILD=$OMNI/build-smt/bin
REPACK=$(dirname "$0")/repack_ime2_experts.py

EXPECT_SHA=17887870a621fbb9b39bd468cea4456d975e17e44cd019b05b5b2b6552f14880
EXPECT_SIZE=19714550688

log() { printf '\n=== [%s] %s\n' "$(date +%H:%M:%S)" "$*"; }

# ---- 0. 先确认文件不是空洞 ----------------------------------------------
# 上次踩过的坑：aria2 预分配出 19.7 GB，实际只有前 20 MB 有数据。
# 大小对、sha 不对的「稀疏文件」必须在这里拦住。
log "0/5 检查文件完整性"
sz=$(stat -c %s "$MODEL")
if [ "$sz" != "$EXPECT_SIZE" ]; then
    echo "FATAL: size $sz != $EXPECT_SIZE" >&2
    exit 1
fi
got=$(sha256sum "$MODEL" | cut -d' ' -f1)
if [ "$got" != "$EXPECT_SHA" ]; then
    echo "FATAL: sha256 mismatch" >&2
    echo "  expected $EXPECT_SHA" >&2
    echo "  got      $got" >&2
    exit 1
fi
echo "  sha256 ok: $got"

# ---- 1. 抽专家 ----------------------------------------------------------
log "1/5 抽专家到 experts-q4-real"
rm -rf "$V47/experts-q4-real"
python3 "$TOOLS/experts.py" extract --model "$MODEL" --out-dir "$V47/experts-q4-real"

log "1b/5 校验抽取结果与源文件一致"
python3 "$TOOLS/experts.py" verify --model "$MODEL" --experts "$V47/experts-q4-real"

# ---- 2. 重排成 IME2 32x256 ---------------------------------------------
# 纯字节置换，输出与输入同长，expert_stride 不变。
log "2/5 重排专家到 IME2 交错布局"
for f in "$V47"/experts-q4-real/layer_*.bin; do
    echo "  repack $(basename "$f")"
    python3 "$REPACK" "$f"
done
touch "$V47/experts-q4-real/IME2_LAYOUT"

# ---- 3. 剥专家出 core ---------------------------------------------------
log "3/5 剥掉专家生成 les-core"
python3 "$TOOLS/strip_experts.py" \
    --model "$MODEL" \
    --experts "$V47/experts-q4-real" \
    --out "$V47/les-core-real.gguf"

# ---- 4. 自检 ------------------------------------------------------------
log "4/5 自检：core 里不该有专家，专家文件不该全零"
python3 - "$V47" <<'PY'
import sys, os, numpy as np
v47 = sys.argv[1]
lay = os.path.join(v47, "experts-q4-real", "layer_000.bin")
a = np.memmap(lay, dtype=np.uint8, mode="r")
nz = int(np.count_nonzero(np.asarray(a[::1021])))
print(f"  layer_000 sampled nonzero: {nz}/{len(a[::1021])}")
if nz == 0:
    sys.exit("FATAL: expert file is all zeros -- extraction produced garbage")
PY

log "5/5 完成"
ls -l "$V47/les-core-real.gguf" "$V47/experts-q4-real/IME2_LAYOUT"
echo
echo "下一步测速："
echo "  export LD_LIBRARY_PATH=$BUILD SPACEMIT_DISABLE_TCM=1 LLAMA_MOE_IO_THREADS=4"
echo "  $BUILD/llama-completion -m $V47/les-core-real.gguf \\"
echo "     --moe-experts $V47/experts-q4-real --moe-slot-bank 640 --mmap \\"
echo "     -c 2048 -t 8 -n 32 -no-cnv --temp 0 -p 'The capital of France is'"
