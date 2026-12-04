#!/usr/bin/env python3
"""Wire spacemit/ssm_conv_rvv.cpp into the build and dispatch to it from ops.cpp.

Installs:
  - ggml/src/ggml-cpu/spacemit/ssm_conv_rvv.cpp   (cross-row RVV kernel)
  - one source line plus a per-source COMPILE_OPTIONS in ggml-cpu/CMakeLists.txt
    so only that file gets -ffp-contract=off (setting it globally would change
    every other op in ops.cpp)
  - a dispatch branch in ggml_compute_forward_ssm_conv_f32 for nc == 4

Usage: patch_ssm_conv_rvv.py [--revert]
"""
import os
import shutil
import sys

ROOT = "/home/bianbu/workspace/llama.cpp-omni"
OPS = os.path.join(ROOT, "ggml/src/ggml-cpu/ops.cpp")
CMAKE = os.path.join(ROOT, "ggml/src/ggml-cpu/CMakeLists.txt")
NEW_CPP = os.path.join(ROOT, "ggml/src/ggml-cpu/spacemit/ssm_conv_rvv.cpp")
HERE = os.path.dirname(os.path.abspath(__file__))

CMAKE_SRC_ANCHOR = "                ggml-cpu/spacemit/rvv_kernels.cpp\n"
CMAKE_SRC_ADD = ("                ggml-cpu/spacemit/rvv_kernels.cpp\n"
                 "                ggml-cpu/spacemit/ssm_conv_rvv.cpp\n")
CMAKE_PROP = """            # Only this kernel needs contraction off: it must reproduce the
            # generic loop's mul-then-add order bit for bit. Applying the flag to
            # the whole of ops.cpp would change every other operator.
            set_source_files_properties(ggml-cpu/spacemit/ssm_conv_rvv.cpp
                PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
"""
CMAKE_PROP_ANCHOR = "                ggml-cpu/spacemit/rvv_kernels.h\n            )\n"

DECL = """#if defined(GGML_USE_CPU_RISCV64_SPACEMIT) && defined(__riscv_v_intrinsic)
namespace spacemit_kernels::rvv {
void ssm_conv_nc4(const float * s, const float * c, float * x, int64_t ir, int64_t ncs);
}
#define GGML_SSM_CONV_NC4_RVV 1
#endif

"""

ANCHOR = "static void ggml_compute_forward_ssm_conv_f32("

OLD_DISPATCH = """            // TODO: transpose the output for smaller strides for big batches?
            // d_inner
            for (int i1 = 0; i1 < ir; ++i1) {"""

NEW_DISPATCH = """            // TODO: transpose the output for smaller strides for big batches?
            // d_inner
#if defined(GGML_SSM_CONV_NC4_RVV)
            if (nc == 4) {
                spacemit_kernels::rvv::ssm_conv_nc4(s, c, x, ir, ncs);
            } else
#endif
            for (int i1 = 0; i1 < ir; ++i1) {"""


def main():
    revert = "--revert" in sys.argv

    if revert:
        for p, marker in ((OPS, DECL), (CMAKE, CMAKE_PROP)):
            s = open(p).read()
            if marker in s:
                s = s.replace(marker, "", 1)
                open(p, "w").write(s)
        s = open(OPS).read()
        s = s.replace(NEW_DISPATCH, OLD_DISPATCH, 1)
        open(OPS, "w").write(s)
        s = open(CMAKE).read()
        s = s.replace(CMAKE_SRC_ADD, CMAKE_SRC_ANCHOR, 1)
        open(CMAKE, "w").write(s)
        if os.path.exists(NEW_CPP):
            os.remove(NEW_CPP)
        print("reverted")
        return 0

    if NEW_DISPATCH in open(OPS).read():
        print("already installed")
        return 0

    shutil.copy(os.path.join(HERE, "ssm_conv_rvv.cpp"), NEW_CPP)

    s = open(CMAKE).read()
    assert s.count(CMAKE_SRC_ANCHOR) == 1, "cmake source anchor not unique"
    assert s.count(CMAKE_PROP_ANCHOR) == 1, "cmake property anchor not unique"
    s = s.replace(CMAKE_SRC_ANCHOR, CMAKE_SRC_ADD, 1)
    s = s.replace(CMAKE_PROP_ANCHOR, CMAKE_PROP_ANCHOR + CMAKE_PROP, 1)
    open(CMAKE, "w").write(s)

    s = open(OPS).read()
    assert s.count(ANCHOR) == 1, "ops.cpp anchor not unique"
    assert s.count(OLD_DISPATCH) == 1, "dispatch site not unique"
    s = s.replace(ANCHOR, DECL + ANCHOR, 1)
    s = s.replace(OLD_DISPATCH, NEW_DISPATCH, 1)
    open(OPS, "w").write(s)

    print("installed ssm_conv_rvv.cpp, cmake wiring and nc==4 dispatch")
    return 0


sys.exit(main())
