#!/usr/bin/env python3
"""One-shot diagnostic for the MoE GEMM path in forward_mul_mat_id.

Reading the kernel table suggests every Q4_0 expert tensor selects
`tensor_traits<block_q4_0, 256, 32>` because its `ne[0]` (the K dimension) is a
multiple of 256. That matters because `forward_mul_mat_id` only installs
`moe_gemm_kernel_m2` in the INTER_SIZE != 256 branch, so with INTER_SIZE = 256
the whole MoE runs on m = 1 GEMM calls. At 4k there are ~153 rows per expert, so
that is 153 m1 calls where the engine's m4 path could take 38.

The inference is easy to get wrong (the tensor could take the 32x32 branch, or
the LES expert path could bypass this function), so this prints the facts once,
under GGML_MMID_DIAG=1.

Usage: mmid_diag.py [--revert]
"""
import sys

SRC = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/ime.cpp"

ANCHOR = """        const size_t a_k_blks = spacemit_kernels::div_round_up(ne10, a_blk_len);
        const size_t b_k_blks = spacemit_kernels::div_round_up(ne10, b_blk_len);
"""

INC_ANCHOR = "#include <cstdio>  // for GGML_ASSERT\n"
INC_NEW = "#include <cstdio>  // for GGML_ASSERT\n#include <cstdlib>  // getenv, for GGML_MMID_DIAG\n"

DIAG = """        if (getenv("GGML_MMID_DIAG") && ith == 0) {
            static bool once = false;
            if (!once) {
                once = true;
                fprintf(stderr,
                        "MMID_DIAG INTER_SIZE=%lld NB_COLS=%lld a_blk_len=%zu "
                        "ne10=%lld ne11=%lld ne12=%lld ne01=%lld ne02=%lld n_ids=%d "
                        "m2_kernel=%d tcm=%zu\\n",
                        (long long) INTER_SIZE, (long long) NB_COLS, a_blk_len,
                        (long long) ne10, (long long) ne11, (long long) ne12,
                        (long long) ne01, (long long) ne02, n_ids,
                        (int) (moe_gemm_kernel_m2 != nullptr),
                        ggml::cpu::riscv64_spacemit::tls_context.tcm_buffer_size);
            }
        }
"""

ANCHOR2 = """        const auto valid_ep_count_t  = valid_ep_count[0];
        const auto valid_act_count_t = valid_act_count[0];
"""

DIAG2 = """        if (getenv("GGML_MMID_DIAG") && ith == 0) {
            static bool once2 = false;
            if (!once2) {
                once2 = true;
                fprintf(stderr, "MMID_DIAG valid_ep=%d valid_act=%d n_as=%lld fast_path=%d\\n",
                        (int) valid_ep_count_t, (int) valid_act_count_t, (long long) n_as,
                        (int) (valid_ep_count_t % nth == 0 &&
                               ggml::cpu::riscv64_spacemit::tls_context.tcm_buffer != nullptr &&
                               valid_ep_count_t == n_as && valid_act_count_t == n_as));
            }
        }
"""


def main():
    src = open(SRC).read()

    if "--revert" in sys.argv:
        if DIAG not in src:
            print("not applied")
            return 0
        src = src.replace(DIAG, "", 1)
        src = src.replace(DIAG2, "", 1)
        src = src.replace(INC_NEW, INC_ANCHOR, 1)
        open(SRC, "w").write(src)
        print("reverted")
        return 0

    if DIAG in src:
        print("already applied")
        return 0
    if src.count(ANCHOR) != 1:
        print("anchor count %d" % src.count(ANCHOR))
        return 1
    if src.count(ANCHOR2) != 1:
        print("anchor2 count %d" % src.count(ANCHOR2))
        return 1

    src = src.replace(ANCHOR, ANCHOR + DIAG, 1)
    src = src.replace(ANCHOR2, ANCHOR2 + DIAG2, 1)
    if src.count(INC_ANCHOR) != 1:
        print("include anchor count %d" % src.count(INC_ANCHOR))
        return 1
    src = src.replace(INC_ANCHOR, INC_NEW, 1)
    open(SRC, "w").write(src)
    print("mmid diag added")
    return 0


sys.exit(main())
