"""Compare the four-row kernel against m1 inside one process, row by row.

The four-row kernel reproduces the 131-word prompt exactly but not the 435-word one, and
the mismatch is length dependent, so it is not the store or the group induction. Rather
than infer the cause from end-to-end hashes one 11-minute run at a time, this makes the
game's own comparison: for every group it also computes the four rows through the m1
kernel and reports the first differing element, with the expert id, the row indices, the
column and both values.

`MMID_HP_M4R_VERIFY=1` turns it on. The extra m1 work is only worth paying on a prompt
that forms groups, so this is for debugging, not for measurements.

Usage: mmid_hp_m4r_verify.py [--revert]
"""
import sys

IME = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/ime.cpp"

OLD = """                            spacemit_kernels::ime2::gemm_kernel_i8i4_hp_m4_perrow(b_blk_len, rp, src0_cur, dp, count_n,
                                                                            b_k_blks, ne01);"""

NEW = """                            spacemit_kernels::ime2::gemm_kernel_i8i4_hp_m4_perrow(b_blk_len, rp, src0_cur, dp, count_n,
                                                                            b_k_blks, ne01);

                            // MMID_HP_M4R_VERIFY_BEGIN (see mmid_hp_m4r_verify.py)
                            if (mmid_hp_m4r_verify) {
                                static std::atomic<long> shown{ 0 };
                                float ref[4 * 2048];
                                GGML_ASSERT(count_n <= 2048);
                                for (int g = 0; g < 4; ++g) {
                                    gemm_kernel(b_blk_len, rp[g], src0_cur, b_col_zp, ref + (size_t) g * count_n, 1,
                                                count_n, b_k_blks, ne01);
                                }
                                for (int g = 0; g < 4; ++g) {
                                    for (int64_t ci = 0; ci < count_n; ++ci) {
                                        const float a = dp[g][ci];
                                        const float b = ref[(size_t) g * count_n + ci];
                                        if (memcmp(&a, &b, sizeof(float)) != 0 &&
                                            shown.fetch_add(1) < 12) {
                                            fprintf(stderr,
                                                    "M4R_MISMATCH expert=%d row=%d grp=%d col=%lld m4r=%.9g m1=%.9g\\n",
                                                    (int) cur_a, (int) (ir1 + g), g, (long long) ci, a, b);
                                        }
                                    }
                                }
                            }
                            // MMID_HP_M4R_VERIFY_END"""

OLD_ENV = """        static const bool mmid_hp_m4r = [] {
            const char * s = getenv("MMID_HP_M4R");
            return s != nullptr && atoi(s) != 0;
        }();"""

NEW_ENV = OLD_ENV + """
        static const bool mmid_hp_m4r_verify = [] {
            const char * s = getenv("MMID_HP_M4R_VERIFY");
            return s != nullptr && atoi(s) != 0;
        }();
        if (mmid_hp_m4r_verify) {
            fprintf(stderr, "M4R_VERIFY on\\n");
        }"""


def main():
    s = open(IME).read()
    if "--revert" in sys.argv:
        s = s.replace(NEW, OLD, 1).replace(NEW_ENV, OLD_ENV, 1)
        open(IME, "w").write(s)
        print("verify removed")
        return 0
    if "MMID_HP_M4R_VERIFY_BEGIN" in s:
        print("already applied")
        return 0
    if s.count(OLD) != 1 or s.count(OLD_ENV) != 1:
        print("anchors %d %d" % (s.count(OLD), s.count(OLD_ENV)))
        return 1
    s = s.replace(OLD_ENV, NEW_ENV, 1).replace(OLD, NEW, 1)
    open(IME, "w").write(s)
    print("verify applied")
    return 0


sys.exit(main())
