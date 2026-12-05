"""Re-time the tiled attention sections after the QK pairing change.

Section 49's section timers were built against the pre-pairing tile loop, which had one
KV tile per iteration. `scripts/fa_qk_pair.py` restructured it to two, so the anchors moved
and the split has to be re-derived: QK halved, which changes every other section's share.

Sections, per the loop as it now stands:

    0 mask      both halves' mask build
    1 kpack     both halves' K transpose
    2 qk        the single N=128 GEMM and the scale
    3 post      padding to -inf, softcap, mask add
    4 softmax   per-row max, running-state rescale, exp-sum
    5 vpack     V tile to F32
    6 pv        the strided PV GEMM

Timing is clock_gettime(CLOCK_MONOTONIC), vDSO backed, 45 ns a call; rdcycle traps in user
space on this kernel (section 49.1). Slot cost is 2 calls per section per tile per thread.

Usage: fa_sections2.py [--revert]
"""
import re
import sys

OPS = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/ops.cpp"
BAK = "/tmp/ops.cpp.sections2"

HDR_ANCHOR = "static void ggml_compute_forward_flash_attn_ext_tiled(\n"

HDR = r'''// FA_SECTIONS2_BEGIN (see scripts/fa_sections2.py)
namespace {
const bool g_fa2_on = [] {
    const char * s = getenv("GGML_FA_SECTIONS2");
    return s != nullptr && atoi(s) != 0;
}();
unsigned long long g_fa2_ns[12] = { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
unsigned long long g_fa2_tiles = 0;
unsigned long long g_fa2_rescales = 0;
inline unsigned long long fa2_now() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (unsigned long long) ts.tv_sec * 1000000000ull + (unsigned long long) ts.tv_nsec;
}
inline void fa2_add(int slot, unsigned long long t0) {
    if (g_fa2_on) {
        __atomic_fetch_add(&g_fa2_ns[slot], fa2_now() - t0, __ATOMIC_RELAXED);
    }
}
// Printed once at exit, so the numbers cover the whole run rather than one layer.
void fa2_report() {
    static const char * names[12] = { "mask", "kpack", "qk", "post", "softmax",
                                      "vpack", "pv", "sm_max", "sm_rescale", "sm_exp",
                                      "vstack_gather", "skip_zero" };
    unsigned long long tot = 0;
    for (int i = 0; i < 7; i++) { tot += g_fa2_ns[i]; }
    fprintf(stderr, "FA2 kv_tiles=%llu rescales=%llu total_thread_ns=%llu\n",
            g_fa2_tiles, g_fa2_rescales, tot);
    for (int i = 0; i < 7; i++) {
        fprintf(stderr, "  FA2 %-10s %8.3f s %5.1f%%\n", names[i], g_fa2_ns[i] / 1e9,
                100.0 * (double) g_fa2_ns[i] / (double) (tot ? tot : 1));
    }
    unsigned long long sm = g_fa2_ns[7] + g_fa2_ns[8] + g_fa2_ns[9];
    for (int i = 7; i < 10; i++) {
        fprintf(stderr, "    FA2 %-8s %8.3f s %5.1f%% of softmax\n", names[i],
                g_fa2_ns[i] / 1e9,
                100.0 * (double) g_fa2_ns[i] / (double) (sm ? sm : 1));
    }
    unsigned long long vp = g_fa2_ns[10] + g_fa2_ns[11];
    for (int i = 10; i < 12; i++) {
        fprintf(stderr, "    FA2 %-8s %8.3f s %5.1f%% of vpack\n", names[i],
                g_fa2_ns[i] / 1e9,
                100.0 * (double) g_fa2_ns[i] / (double) (vp ? vp : 1));
    }
    fflush(stderr);
}
struct fa2_atexit_t { fa2_atexit_t() { if (g_fa2_on) { atexit(fa2_report); } } };
fa2_atexit_t g_fa2_atexit;
}  // namespace
// FA_SECTIONS2_END

'''

# (unique anchor, replacement) applied in order. Each marks a section boundary.
STEPS = [
    # 0 mask start
    ("""            bool pair_skip[2] = { false, false };
            if (mask) {""",
     """            unsigned long long fa2_t = fa2_now();
            bool pair_skip[2] = { false, false };
            if (mask) {"""),
    # 0 -> 1 mask done, kpack start
    ("""            memset(K_f32, 0, DK * QK_COLS * sizeof(float));
            for (int t2 = 0; t2 < n_tiles; t2++) {""",
     """            fa2_add(0, fa2_t);
            fa2_t = fa2_now();
            memset(K_f32, 0, DK * QK_COLS * sizeof(float));
            for (int t2 = 0; t2 < n_tiles; t2++) {"""),
    # 1 -> 2 kpack done, qk start
    ("""            simd_gemm_nc(KQ, (const float *)Q_q, K_f32, Q_TILE_SZ, DK, QK_COLS);""",
     """            fa2_add(1, fa2_t);
            fa2_t = fa2_now();
            __atomic_fetch_add(&g_fa2_tiles, 1, __ATOMIC_RELAXED);
            simd_gemm_nc(KQ, (const float *)Q_q, K_f32, Q_TILE_SZ, DK, QK_COLS);"""),
    # 2 -> 3 qk done (through the scale), post start
    ("""            ggml_vec_scale_f32(Q_TILE_SZ * QK_COLS, KQ, scale);
""",
     """            ggml_vec_scale_f32(Q_TILE_SZ * QK_COLS, KQ, scale);
            fa2_add(2, fa2_t);
            fa2_t = fa2_now();
"""),
    # 3 -> 4 post done, softmax start
    ("""            for (int t2 = 0; t2 < n_tiles; t2++) {
                if (pair_skip[t2]) {
                    continue;
                }
""",
     """            fa2_add(3, fa2_t);
            fa2_t = fa2_now();
            for (int t2 = 0; t2 < n_tiles; t2++) {
                if (pair_skip[t2]) {
                    continue;
                }
"""),
    # 4 -> 5 softmax done, vpack start
    ("""                // V accumulation: VKQ32 += softmax(KQ) * V
                // Pack V tile to contiguous F32, zero-padded
                for (int tk = 0; tk < kv_tile; tk++) {""",
     """                fa2_add(4, fa2_t);
                fa2_t = fa2_now();
                // V accumulation: VKQ32 += softmax(KQ) * V
                // Pack V tile to contiguous F32, zero-padded
                for (int tk = 0; tk < kv_tile; tk++) {"""),
    # 5 -> 6 vpack done, pv start
    ("""                simd_gemm_lda(VKQ32, KQt, QK_COLS, V32, Q_TILE_SZ, KV_TILE_SZ, DV);""",
     """                fa2_add(5, fa2_t);
                fa2_t = fa2_now();
                simd_gemm_lda(VKQ32, KQt, QK_COLS, V32, Q_TILE_SZ, KV_TILE_SZ, DV);
                fa2_add(6, fa2_t);"""),
    # split vpack into the V gather and the skip-zeroing that trails it
    ("""                for (int tq = 0; tq < Q_TILE_SZ; tq++) {
                    if (skip[tq]) {
                        memset(KQt + tq * QK_COLS, 0, KV_TILE_SZ * sizeof(float));
                    }
                }""",
     """                fa2_add(10, fa2_t);
                fa2_t = fa2_now();
                for (int tq = 0; tq < Q_TILE_SZ; tq++) {
                    if (skip[tq]) {
                        memset(KQt + tq * QK_COLS, 0, KV_TILE_SZ * sizeof(float));
                    }
                }
                fa2_add(11, fa2_t);"""),
    # sub-timers inside the softmax row loop: max / rescale / exp-sum
    ("""                    float tile_max;
                    ggml_vec_max_f32(KV_TILE_SZ, &tile_max, kq_row);
""",
     """                    unsigned long long fa2_s = fa2_now();
                    float tile_max;
                    ggml_vec_max_f32(KV_TILE_SZ, &tile_max, kq_row);
                    fa2_add(7, fa2_s);
"""),
    ("""                    if (Mnew > Mold) {
                        const float ms = expf(Mold - Mnew);
                        ggml_vec_scale_f32(DV, VKQ32 + tq * DV, ms);
                        S[tq] *= ms;
                    }
                    M[tq] = Mnew;
""",
     """                    fa2_s = fa2_now();
                    if (Mnew > Mold) {
                        const float ms = expf(Mold - Mnew);
                        ggml_vec_scale_f32(DV, VKQ32 + tq * DV, ms);
                        S[tq] *= ms;
                        __atomic_fetch_add(&g_fa2_rescales, 1, __ATOMIC_RELAXED);
                    }
                    M[tq] = Mnew;
                    fa2_add(8, fa2_s);
"""),
    ("""                    S[tq] += ggml_vec_soft_max_f32(KV_TILE_SZ, kq_row, kq_row, Mnew);
""",
     """                    fa2_s = fa2_now();
                    S[tq] += ggml_vec_soft_max_f32(KV_TILE_SZ, kq_row, kq_row, Mnew);
                    fa2_add(9, fa2_s);
"""),
]


def main():
    src = open(OPS).read()
    if "--revert" in sys.argv:
        open(OPS, "w").write(open(BAK).read())
        print("restored from %s" % BAK)
        return 0

    with open(BAK, "w") as f:
        f.write(src)

    i = src.index(HDR_ANCHOR)
    src = src[:i] + HDR + src[i:]
    src = src.replace("// FA_SECTIONS2_BEGIN", "#include <ctime>\n// FA_SECTIONS2_BEGIN", 1)

    for old, new in STEPS:
        if src.count(old) != 1:
            raise SystemExit("anchor count %d for %r" % (src.count(old), old[:60]))
        src = src.replace(old, new, 1)

    open(OPS, "w").write(src)
    print("section timers applied")
    return 0


sys.exit(main())
