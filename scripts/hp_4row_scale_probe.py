import sys

P = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/ime2_kernels.cpp"

s = open(P).read()

MARK_B = "// HP_4ROW_GEMM_BEGIN"
i = s.find(MARK_B)
assert i > 0
j = s.find("// HP_4ROW_GEMM_END")
assert j > i

NEW = r'''// HP_4ROW_GEMM_BEGIN
//
// Pins down which scale slots hp_m4 actually applies, given that the natural
// per-row pack puts rows 1..3 wrong (bad=[0 64 64 64], maxrel 0.93..0.97).
//
// The asm reads only `0(t6)` (subblock scale) and `64(t2)` (superblock scale),
// then derives the second row group with `fmul.h fa2, fa0, 16.0`. If that is
// the whole story, then four rows whose scales are exactly 1 : 16 : 256 : 4096
// would have row 1 correct (fa0 * 16 == its own scale) and rows 2, 3 wrong.
// If instead the kernel reads all four slots, every row is correct.
//
// Row r's scale is max|a_r| / 127, so amplitude ratio m gives scale ratio m.
void hp_4row_gemm_check() {
    static thread_local bool in_check = false;
    static std::atomic<int> claimed { 0 };
    if (in_check) {
        return;
    }
    if (claimed.exchange(1) != 0) {
        return;
    }
    struct guard {
        bool * f;
        explicit guard(bool * p) : f(p) { *f = true; }
        ~guard() { *f = false; }
    } g(&in_check);

    constexpr size_t K      = 256;
    constexpr size_t nk     = 2;
    constexpr size_t ntiles = 2;
    const size_t     count_n = ntiles * 32;

    std::vector<uint8_t> b(ntiles * nk * 8 * 576, 0);
    for (size_t ni = 0; ni < ntiles; ++ni) {
        for (size_t ki = 0; ki < nk; ++ki) {
            const size_t tile_off = (ni * nk + ki) * 8 * 576;
            for (size_t sb = 0; sb < 8; ++sb) {
                const size_t sb_off = tile_off + sb * 576;
                for (size_t c = 0; c < 32; ++c) {
                    _Float16 sc = (_Float16) (0.01f * (float) (1 + ((ni * 5 + c) % 7)));
                    memcpy(b.data() + sb_off + c * 2, &sc, sizeof(sc));
                }
                for (size_t i = 0; i < 512; ++i) {
                    b[sb_off + 64 + i] = (uint8_t) ((ni * 3 + ki * 11 + sb * 7 + i * 3) & 0xFF);
                }
            }
        }
    }

    for (const float amp1 : { 1.0f, 16.0f }) {
        // amp[r] = amp1^r, i.e. 1,1,1,1 (all equal) or 1,16,256,4096.
        std::vector<float> src(4 * nk * K);
        float amp = 1.0f;
        for (size_t r = 0; r < 4; ++r) {
            for (size_t i = 0; i < nk * K; ++i) {
                src[r * nk * K + i] = std::sin((float) (i * 0.31 + r * 1.7)) * amp;
            }
            amp *= amp1;
        }

        std::vector<float>   ref(4 * count_n, 0.0f);
        std::vector<uint8_t> a1(nk * 290, 0);
        for (size_t r = 0; r < 4; ++r) {
            spacemit_kernels::rvv::quantize_a_row_i8_hp(K, src.data() + r * nk * K, nk * K, a1.data());
            gemm_kernel_i8i4_hp(K, a1.data(), b.data(), nullptr, ref.data() + r * count_n, 1, count_n, nk, count_n);
        }

        std::vector<uint8_t> a4(nk * 1160, 0);
        spacemit_kernels::rvv::quantize_a_4row_i8_hp_perrow(K, src.data(), nk * K, a4.data());
        std::vector<float> got(4 * count_n, 0.0f);
        gemm_kernel_i8i4_hp(K, a4.data(), b.data(), nullptr, got.data(), 4, count_n, nk, count_n);

        size_t bad[4]     = { 0, 0, 0, 0 };
        double maxrel[4]  = { 0.0, 0.0, 0.0, 0.0 };
        double ratio[4]   = { 0.0, 0.0, 0.0, 0.0 };
        for (size_t r = 0; r < 4; ++r) {
            for (size_t i = 0; i < count_n; ++i) {
                const float x = ref[r * count_n + i];
                const float y = got[r * count_n + i];
                if (memcmp(&x, &y, sizeof(float)) != 0) {
                    bad[r]++;
                    const double d = std::fabs((double) x - (double) y);
                    const double s = std::fabs((double) x) > 1e-9 ? std::fabs((double) x) : 1e-9;
                    maxrel[r] = std::max(maxrel[r], d / s);
                }
                if (i == 0 && std::fabs((double) x) > 1e-9) {
                    ratio[r] = (double) y / (double) x;
                }
            }
        }

        fprintf(stderr, "[hp-4row] amp=%-5.0f bad=[%zu %zu %zu %zu]/%zu maxrel=[%.3g %.3g %.3g %.3g] "
                        "got/ref[0]=[%.4g %.4g %.4g %.4g]\n",
                (double) amp1, bad[0], bad[1], bad[2], bad[3], count_n,
                maxrel[0], maxrel[1], maxrel[2], maxrel[3],
                ratio[0], ratio[1], ratio[2], ratio[3]);
        fflush(stderr);
    }
    exit(0);
}
// HP_4ROW_GEMM_END
'''

s = s[:i] + NEW + s[j + len("// HP_4ROW_GEMM_END") + 1:]

# Milestone prints were diagnostics; drop them now that the check runs.
for name in ("M1_ENTER", "M2_AFTER_B", "M3_AFTER_REF", "M4_AFTER_M4"):
    s = s.replace('    fprintf(stderr, "[hp4] %s\\n");\n' % name, "")

open(P, "w").write(s)
print("scale-mapping probe installed")
