"""Print the vector width the GEMM path actually runs with, from inside that path.

Section 50 recorded a contradiction that has to be settled before any further work on
vector width: `__riscv_vlenb()` printed 128 from a probe in the GDN op inside
libggml-cpu, and 32 from a standalone binary built with the exact flags out of
compile_commands.json, on all eight CPUs.

    hardware, raw CSR      csrr vlenb = 32 bytes (VLEN = 256)
    standalone, same flags  __riscv_vlenb() = 32
    library, GDN probe      vlenb = 128, e32m4 = 128, e32m8 = 256

The three numbers from the library are mutually consistent with VLEN = 1024, so either
the library's builtin is folding to a constant, or something is different about the
translation unit. This probe answers it three ways at once, in the translation unit that
matters, on the thread that runs the GEMM:

  - the raw `csrr vlenb`, through inline asm, which no compiler can fold;
  - `__riscv_vlenb()` as the builtin;
  - the `KN` the loop is about to use, which is `__riscv_vlenb()` in simd-gemm.h and is
    what decides whether N=64 takes one vector or two.

It also reports `qk_n` so the same print shows whether a tile was called with N=64.

Usage: vlenb_probe.py [--revert]
"""
import sys

SG = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/simd-gemm.h"

ANCHOR = """    const int KN = (int)__riscv_vlenb();
    int64_t ii = 0;"""

PROBE = """    // VLENB_PROBE_BEGIN (see vlenb_probe.py)
    {
        static const bool on = getenv("GGML_VLENB_PROBE") != nullptr;
        static bool done = false;
        if (on && !done) {
            done = true;
            unsigned long hw = 0;
            __asm__ volatile("csrr %0, vlenb" : "=r"(hw));
            int ith = 0;
            __asm__ volatile("" ::: "memory");
            fprintf(stderr, "VLENB_PROBE raw_csrr=%lu builtin=%d e32m4=%d e32m8=%d KN=%d M=%d K=%d N=%d\\n",
                    hw, (int) __riscv_vlenb(), (int) __riscv_vsetvlmax_e32m4(),
                    (int) __riscv_vsetvlmax_e32m8(), (int) __riscv_vlenb(), M, K, N);
            (void) ith;
            fflush(stderr);
        }
    }
    // VLENB_PROBE_END

    const int KN = (int)__riscv_vlenb();
    int64_t ii = 0;"""

HDR = ("// VLENB_PROBE_HDR_BEGIN (see vlenb_probe.py)\n"
       "#include <cstdio>\n#include <cstdlib>\n"
       "// VLENB_PROBE_HDR_END\n")


def main():
    src = open(SG).read()
    if "--revert" in sys.argv:
        if "VLENB_PROBE_HDR_BEGIN" in src:
            i = src.index("// VLENB_PROBE_HDR_BEGIN")
            j = src.index("// VLENB_PROBE_HDR_END\n") + len("// VLENB_PROBE_HDR_END\n")
            src = src[:i] + src[j:]
        src = src.replace(PROBE, ANCHOR, 1)
        open(SG, "w").write(src)
        print("vlenb probe removed")
        return 0

    if "VLENB_PROBE_BEGIN" in src:
        print("already applied")
        return 0
    if src.count(ANCHOR) != 1:
        print("anchor count %d" % src.count(ANCHOR))
        return 1
    src = HDR + src
    src = src.replace(ANCHOR, PROBE, 1)
    open(SG, "w").write(src)
    print("vlenb probe applied")
    return 0


sys.exit(main())
