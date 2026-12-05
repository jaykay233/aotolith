import sys

IME = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/ime.cpp"
RVH = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/rvv_kernels.h"
RVK = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/rvv_kernels.cpp"

ime = open(IME).read()
rvh = open(RVH).read()
rvk = open(RVK).read()

# 1. the four-row group inside the MoE row loop
b = "                    // MMID_HP_M4_ROWS_BEGIN (see mmid_hp_m4.py)\n"
if b in ime:
    i = ime.index(b)
    e = "                    // MMID_HP_M4_ROWS_END\n\n"
    j = ime.index(e) + len(e)
    ime = ime[:i] + ime[j:]
    print("rows block removed")

# 2. the env flag
b = "        // MMID_HP_M4_ENV_BEGIN (see mmid_hp_m4.py)\n"
if b in ime:
    i = ime.index(b)
    e = "        // MMID_HP_M4_ENV_END\n\n"
    j = ime.index(e) + len(e)
    ime = ime[:i] + ime[j:]
    print("env block removed")

# 3. includes added for it
ime = ime.replace("#include <thread>\n#include <vector>\n", "#include <thread>\n", 1)
ime = ime.replace("#include <cstdio>  // for GGML_ASSERT\n#include <cstdlib>\n",
                  "#include <cstdio>  // for GGML_ASSERT\n", 1)
open(IME, "w").write(ime)

if "MMID_HP_M4_BEGIN" in rvh:
    i = rvh.index("\n\n// MMID_HP_M4_BEGIN")
    j = rvh.index("// MMID_HP_M4_END") + len("// MMID_HP_M4_END")
    rvh = rvh[:i] + rvh[j:]
    open(RVH, "w").write(rvh)
    print("rvh cleared")

if "MMID_HP_M4_BEGIN" in rvk:
    i = rvk.index("// MMID_HP_M4_BEGIN")
    j = rvk.index("// MMID_HP_M4_END\n\n") + len("// MMID_HP_M4_END\n\n")
    rvk = rvk[:i] + rvk[j:]
    open(RVK, "w").write(rvk)
    print("rvk cleared")

print("done")
