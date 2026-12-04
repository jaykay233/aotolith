#!/usr/bin/env python3
"""Diagnostic: is GATED_DELTA_NET's dot cost the call, or the memory?

Section counters put dot_k at 24.4 us per token-iteration for 128 dots, i.e.
190 ns per 128-element ggml_vec_dot_f32. The same function, linked from the real
libggml-cpu.so and timed on hot buffers, costs 64 ns; mad is 67 ns in the op
against 37 ns in isolation. Everything else that differed has been ruled out
with a measurement (function body, core type, inlining of the call site,
L1 capacity, thread count, 8-thread contention, tensor streaming, IO threads,
buffer alignment).

What has not been varied is whether the call crosses a translation unit. This
puts an identical RVV m8 dot in ops.cpp itself, so the compiler sees the body
and inlines it, and switches the delta and attn passes to it. If dot_k falls to
roughly the isolated 64 ns/call cost, the gap is the call; if it does not move,
the gap is the way the state is touched and the call is innocent.

Both passes are switched: dot_k to the local body, dot_q left on the library
call, so one run measures both sides of the comparison.

Diagnostic only. Usage: gdn_local_dot.py [--revert]
"""
import sys

OPS = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/ops.cpp"

ANCHOR = "static void ggml_compute_forward_gated_delta_net_one_chunk(\n"

LOCAL = """#if defined(__riscv_v_intrinsic)
// Diagnostic: same body as the riscv branch of ggml_vec_dot_f32 in vec.cpp, but
// in this TU so the compiler can inline it. Compare dot_k against dot_q.
static inline float gdn_dot_local(int n, const float * x, const float * y) {
    int vl = __riscv_vsetvlmax_e32m8();
    vfloat32m8_t vsum = __riscv_vfmv_v_f_f32m8(0.0f, vl);
    for (int i = 0; i < n; i += vl) {
        vl = __riscv_vsetvl_e32m8((size_t) (n - i));
        vfloat32m8_t ax = __riscv_vle32_v_f32m8(&x[i], vl);
        vfloat32m8_t ay = __riscv_vle32_v_f32m8(&y[i], vl);
        vsum = __riscv_vfmacc_vv_f32m8(vsum, ax, ay, vl);
    }
    vl = __riscv_vsetvlmax_e32m8();
    vfloat32m1_t vs = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vs = __riscv_vfredusum_vs_f32m8_f32m1(vsum, vs, vl);
    return __riscv_vfmv_f_s_f32m1_f32(vs);
}
#endif

"""

DOTK_OLD = """                float sum = 0.0f;
                ggml_vec_dot_f32(S_v, &sum, 0, &s_out[j * S_v], 0, k_d, 0, 1);
                delta[j] = (v_d[j] - sum) * beta_val;"""

DOTK_NEW = """                float sum = 0.0f;
#if defined(__riscv_v_intrinsic)
                sum = gdn_dot_local((int) S_v, &s_out[j * S_v], k_d);
#else
                ggml_vec_dot_f32(S_v, &sum, 0, &s_out[j * S_v], 0, k_d, 0, 1);
#endif
                delta[j] = (v_d[j] - sum) * beta_val;"""


def main():
    src = open(OPS).read()

    if "--revert" in sys.argv:
        if LOCAL not in src:
            print("not applied")
            return 0
        src = src.replace(LOCAL, "", 1)
        src = src.replace(DOTK_NEW, DOTK_OLD, 1)
        open(OPS, "w").write(src)
        print("reverted")
        return 0

    if LOCAL in src:
        print("already applied")
        return 0
    if src.count(ANCHOR) != 1:
        print("anchor count %d" % src.count(ANCHOR))
        return 1
    if src.count(DOTK_OLD) != 1:
        print("dot_k anchor count %d" % src.count(DOTK_OLD))
        return 1

    src = src.replace(ANCHOR, LOCAL + ANCHOR, 1)
    src = src.replace(DOTK_OLD, DOTK_NEW, 1)
    open(OPS, "w").write(src)
    print("local dot wired into dot_k")
    return 0


sys.exit(main())
