"""Attribute the tiled flash-attention time by section, on the current ops.cpp.

The earlier `fa_tiled_sections.py` no longer applies: the code it instrumented has
moved (the QK call now pairs two KV tiles, the mask scan is a kernel, the -inf pad
loop changed shape), so its anchors are stale and it refuses to install.

This version anchors on the present text and splits the loop into seven sections:

    0 mask     the mask scan / pack into mask32, including the all-masked test
    1 kpack    the K_f32 clear and the transposed K pack
    2 qk       simd_gemm_nc, the QK^T product over two KV tiles
    3 post     the scale, the -inf padding of a partial tile, softcap, mask add
    4 softmax  per-row max, the running-state rescale, exp-sum
    5 vpack    the V tile widened to f32
    6 pv       simd_gemm_lda, the softmax*V product

`clock_gettime(CLOCK_MONOTONIC)` via vDSO, 45 ns a call measured, so at the roughly
380k calls a 10k prefill makes it adds about 17 ms to a 390 s run.

Counters are process-wide and printed from thread 0 at the end of each tiled call,
so the last line of output is the whole op. Times are summed across threads: compare
them to the op's thread-seconds, not to wall time.

`GGML_FA_TILED_SECTIONS=1` enables accumulation; with the variable unset the clocks
are still read but nothing accumulates.

Usage: fa_sections_now.py [--revert]
"""
import sys

OPS = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/ops.cpp"

MARK_BEGIN = "// FA_SECTIONS_NOW_BEGIN"
MARK_END = "// FA_SECTIONS_NOW_END"

HEADER = r'''// FA_SECTIONS_NOW_BEGIN (see fa_sections_now.py, FINDINGS 74)
//
// Seven-section attribution of the tiled flash attention, per thread.
//
// The first version of this used plain globals for the timestamp and the
// counters, and every thread overwrote the other's `t0` before it read it, so
// the reported total came out at 84 thread-seconds for an op the op profile
// bills at roughly 600 - the deltas were mostly other threads' work. Counters
// are now indexed by `ith`, which the tiled function already has.
//
// Diagnostic only: with GGML_FA_TILED_SECTIONS unset the clocks are read but
// nothing is accumulated.
#include <time.h>
namespace fa_sec_now {
enum { MASK = 0, KPACK, QK, POST, SOFTMAX, VPACK, PV, NSEC };
static constexpr int MAXT = 64;
static inline long long now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long) ts.tv_sec * 1000000000LL + ts.tv_nsec;
}
inline long long t0[MAXT] = { 0 };
inline long long acc[MAXT][NSEC] = { { 0 } };
inline long long iters[MAXT] = { 0 };
static inline bool on() {
    static const bool e = getenv("GGML_FA_TILED_SECTIONS") != nullptr;
    return e;
}
static inline void start(int ith) {
    if (!on()) return;
    t0[ith] = now_ns();
}
static inline void hit(int ith, int s) {
    if (!on()) return;
    acc[ith][s] += now_ns() - t0[ith];
}
static inline void flush() {
    if (!on()) return;
    double tot[NSEC] = { 0 };
    double all = 0;
    long long it = 0;
    for (int t = 0; t < MAXT; ++t) {
        for (int i = 0; i < NSEC; ++i) {
            tot[i] += (double) acc[t][i] / 1e9;
            all += (double) acc[t][i] / 1e9;
        }
        it += iters[t];
    }
    // Cumulative across the whole process: the last line of a run is the op.
    fprintf(stderr,
            "[fa-sec] iters=%lld mask=%.2f kpack=%.2f qk=%.2f post=%.2f softmax=%.2f vpack=%.2f pv=%.2f total=%.2f\\n",
            it, tot[MASK], tot[KPACK], tot[QK], tot[POST], tot[SOFTMAX], tot[VPACK], tot[PV], all);
    fflush(stderr);
}
} // namespace fa_sec_now
// FA_SECTIONS_NOW_END
'''

# --- the seven instrumented edits, each an exact unique span of the current file ---

E_MASK_OLD = """            bool pair_skip[2] = { false, false };
            if (mask) {"""
E_MASK_NEW = """            bool pair_skip[2] = { false, false };
            fa_sec_now::start(ith);
            if (mask) {"""
E_MASK_END_OLD = """                    pair_skip[t2] = can_skip;
                }

                if (pair_skip[0] && pair_skip[1]) {
                    continue;
                }
            }
"""
E_MASK_END_NEW = """                    pair_skip[t2] = can_skip;
                }

                fa_sec_now::hit(ith, fa_sec_now::MASK);
                if (pair_skip[0] && pair_skip[1]) {
                    continue;
                }
            }
"""

E_KPACK_OLD = """            // Pack K for both halves transposed: K_f32[dk * QK_COLS + col]. Zero-pad the
            // tail of the last tile so the GEMM always works on QK_COLS columns.
            memset(K_f32, 0, DK * QK_COLS * sizeof(float));"""
E_KPACK_NEW = """            // Pack K for both halves transposed: K_f32[dk * QK_COLS + col]. Zero-pad the
            // tail of the last tile so the GEMM always works on QK_COLS columns.
            fa_sec_now::start(ith);
            memset(K_f32, 0, DK * QK_COLS * sizeof(float));"""

E_QK_OLD = """            // No clear: simd_gemm_nc seeds its accumulators at zero, which is the
            // same bits as loading a zeroed tile. See FA_DROP_KQ_CLEAR.
            simd_gemm_nc(KQ, (const float *)Q_q, K_f32, Q_TILE_SZ, DK, QK_COLS);
            ggml_vec_scale_f32(Q_TILE_SZ * QK_COLS, KQ, scale);"""
E_QK_NEW = """            fa_sec_now::hit(ith, fa_sec_now::KPACK);
            fa_sec_now::start(ith);
            // No clear: simd_gemm_nc seeds its accumulators at zero, which is the
            // same bits as loading a zeroed tile. See FA_DROP_KQ_CLEAR.
            simd_gemm_nc(KQ, (const float *)Q_q, K_f32, Q_TILE_SZ, DK, QK_COLS);
            fa_sec_now::hit(ith, fa_sec_now::QK);
            fa_sec_now::start(ith);
            ggml_vec_scale_f32(Q_TILE_SZ * QK_COLS, KQ, scale);"""

E_PRE_SOFTMAX_OLD = """            for (int t2 = 0; t2 < n_tiles; t2++) {
                if (pair_skip[t2]) {
                    continue;
                }
"""
E_PRE_SOFTMAX_NEW = """            fa_sec_now::hit(ith, fa_sec_now::POST);
            fa_sec_now::start(ith);
            for (int t2 = 0; t2 < n_tiles; t2++) {
                if (pair_skip[t2]) {
                    continue;
                }
"""

E_VPACK_OLD = """                // V accumulation: VKQ32 += softmax(KQ) * V
                // Pack V tile to contiguous F32, zero-padded
                for (int tk = 0; tk < kv_tile; tk++) {"""
E_VPACK_NEW = """                fa_sec_now::hit(ith, fa_sec_now::SOFTMAX);
                fa_sec_now::start(ith);
                // V accumulation: VKQ32 += softmax(KQ) * V
                // Pack V tile to contiguous F32, zero-padded
                for (int tk = 0; tk < kv_tile; tk++) {"""

E_PV_OLD = """                simd_gemm_lda(VKQ32, KQt, QK_COLS, V32, Q_TILE_SZ, KV_TILE_SZ, DV);
"""
E_PV_NEW = """                fa_sec_now::hit(ith, fa_sec_now::VPACK);
                fa_sec_now::start(ith);
                simd_gemm_lda(VKQ32, KQt, QK_COLS, V32, Q_TILE_SZ, KV_TILE_SZ, DV);
                fa_sec_now::hit(ith, fa_sec_now::PV);
"""

E_LOOPEND_OLD = """            }
        }

        // sinks (apply only to valid rows in the tile)"""
E_LOOPEND_NEW = """            }
            fa_sec_now::iters[ith] += 1;
        }
        fa_sec_now::flush();

        // sinks (apply only to valid rows in the tile)"""

EDITS = [
    (E_MASK_OLD, E_MASK_NEW),
    (E_MASK_END_OLD, E_MASK_END_NEW),
    (E_KPACK_OLD, E_KPACK_NEW),
    (E_QK_OLD, E_QK_NEW),
    (E_PRE_SOFTMAX_OLD, E_PRE_SOFTMAX_NEW),
    (E_VPACK_OLD, E_VPACK_NEW),
    (E_PV_OLD, E_PV_NEW),
    (E_LOOPEND_OLD, E_LOOPEND_NEW),
]

FUNC_ANCHOR = "static void ggml_compute_forward_flash_attn_ext_tiled("


def apply():
    s = open(OPS).read()
    if MARK_BEGIN in s:
        print("already applied")
        return 0
    assert s.count(FUNC_ANCHOR) == 1, "tiled FA function anchor not unique"
    s = s.replace(FUNC_ANCHOR, HEADER + "\n" + FUNC_ANCHOR, 1)
    for old, new in EDITS:
        n = s.count(old)
        assert n == 1, "edit anchor not unique (%d): %r" % (n, old[:70])
        s = s.replace(old, new, 1)
    open(OPS, "w").write(s)
    print("applied 8 instrumentation edits")
    return 0


def revert():
    s = open(OPS).read()
    if MARK_BEGIN not in s:
        print("not applied")
        return 0
    i = s.find(MARK_BEGIN)
    j = s.find(MARK_END)
    s = s[:i] + s[j + len(MARK_END) + 2:]
    for old, new in EDITS:
        s = s.replace(new, old)
    open(OPS, "w").write(s)
    # The section 72 lesson: a revert that only removes the inserted header leaves
    # the body edits in place and silently changes behaviour. Assert nothing
    # remains rather than trusting the replacement.
    residue = [t for t in ("FA_SECTIONS_NOW", "fa_sec_now", "fa_sec_now::hit(ith") if t in s]
    assert not residue, "instrumentation residue survived revert: %r" % (residue,)
    print("reverted, no residue")
    return 0


sys.exit(revert() if "--revert" in sys.argv else apply())
