#!/usr/bin/env python3
"""Wire the verified 2-row paired dot into the GDN row walk.

Rationale is in FINDINGS 84: ggml_vec_dot_f32 uses LMUL=8, an m8 value occupies 8 of the 32
vector registers, so a sum + x + y leaves no room for a second accumulator and each row's
vfredusum waits out its full latency. Pairing two rows shares one y load and gives two
independent chains (measured 1.51x), with the reduction untouched so each row stays
bit-identical to the single-row call.
"""
import sys

p = "ggml/src/ggml-cpu/ops.cpp"
s = open(p).read()

HELPER = r'''
// Two rows at a time through the delta-net row walk. See FINDINGS 84.
//
// The shipped loop calls ggml_vec_dot_f32 once per row, and that function uses LMUL=8. An
// m8 value occupies 8 of the 32 vector registers, so a sum, an x and a y already fill the
// file and there is no room for a second independent accumulator: each row's vfredusum has
// to wait out its full latency before the next row can start. Pairing two rows shares one
// y load and gives two independent chains, which measured 1.51x on the dot loops.
//
// Admissible because the reduction is untouched: each row still accumulates into its own m8
// register over vl=max chunks in ascending i and is reduced by one vfredusum over the same
// lane count, so row r of the pair is bit-identical to the single-row call on row r. That was
// verified against the shipped function over 128 random rows, for dots and for mads.
#if defined(GGML_SIMD) && defined(__riscv_v_intrinsic) && defined(GGML_USE_CPU_RISCV64_SPACEMIT)
#define GGML_GDN_PAIR_DOT 1
static inline void gdn_dot_pair(int n, const float * x0, const float * x1, const float * y, float * out) {
    const int vlmax = (int) __riscv_vsetvlmax_e32m8();
    vfloat32m1_t s0 = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m1_t s1 = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m8_t a0 = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);
    vfloat32m8_t a1 = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);
    for (int i = 0; i < n; i += vlmax) {
        const size_t vl = __riscv_vsetvl_e32m8((size_t) (n - i));
        const vfloat32m8_t yv = __riscv_vle32_v_f32m8(y + i, vl);
        const vfloat32m8_t xa = __riscv_vle32_v_f32m8(x0 + i, vl);
        const vfloat32m8_t xb = __riscv_vle32_v_f32m8(x1 + i, vl);
        a0 = __riscv_vfmacc_vv_f32m8(a0, xa, yv, vl);
        a1 = __riscv_vfmacc_vv_f32m8(a1, xb, yv, vl);
    }
    s0 = __riscv_vfredusum_vs_f32m8_f32m1(a0, s0, vlmax);
    s1 = __riscv_vfredusum_vs_f32m8_f32m1(a1, s1, vlmax);
    out[0] = __riscv_vfmv_f_s_f32m1_f32(s0);
    out[1] = __riscv_vfmv_f_s_f32m1_f32(s1);
}
#endif

// ggml_compute_forward_gated_delta_net
static void ggml_compute_forward_gated_delta_net_one_chunk('''

OLD_HEAD = '''
// ggml_compute_forward_gated_delta_net
static void ggml_compute_forward_gated_delta_net_one_chunk('''

OLD_DOT1 = '''            for (int64_t j = 0; j < S_v; ++j) {
                float sum = 0.0f;
                ggml_vec_dot_f32(S_v, &sum, 0, &s_out[j * S_v], 0, k_d, 0, 1);
                delta[j] = (v_d[j] - sum) * beta_val;
            }'''

NEW_DOT1 = '''            {
                int64_t j = 0;
#ifdef GGML_GDN_PAIR_DOT
                for (; j + 1 < S_v; j += 2) {
                    float sum[2];
                    gdn_dot_pair((int) S_v, &s_out[j * S_v], &s_out[(j + 1) * S_v], k_d, sum);
                    delta[j]     = (v_d[j]     - sum[0]) * beta_val;
                    delta[j + 1] = (v_d[j + 1] - sum[1]) * beta_val;
                }
#endif
                for (; j < S_v; ++j) {
                    float sum = 0.0f;
                    ggml_vec_dot_f32(S_v, &sum, 0, &s_out[j * S_v], 0, k_d, 0, 1);
                    delta[j] = (v_d[j] - sum) * beta_val;
                }
            }'''

OLD_DOT2 = '''            for (int64_t j = 0; j < S_v; ++j) {
                float sum = 0.0f;
                ggml_vec_dot_f32(S_v, &sum, 0, &s_out[j * S_v], 0, q_d, 0, 1);
                attn_data[j] = sum * scale;
            }'''

NEW_DOT2 = '''            {
                int64_t j = 0;
#ifdef GGML_GDN_PAIR_DOT
                for (; j + 1 < S_v; j += 2) {
                    float sum[2];
                    gdn_dot_pair((int) S_v, &s_out[j * S_v], &s_out[(j + 1) * S_v], q_d, sum);
                    attn_data[j]     = sum[0] * scale;
                    attn_data[j + 1] = sum[1] * scale;
                }
#endif
                for (; j < S_v; ++j) {
                    float sum = 0.0f;
                    ggml_vec_dot_f32(S_v, &sum, 0, &s_out[j * S_v], 0, q_d, 0, 1);
                    attn_data[j] = sum * scale;
                }
            }'''

for old, new, name in ((OLD_HEAD, HELPER, "helper"), (OLD_DOT1, NEW_DOT1, "dot1"), (OLD_DOT2, NEW_DOT2, "dot2")):
    n = s.count(old)
    if n != 1:
        sys.exit("expected exactly 1 occurrence of %s, found %d" % (name, n))
    s = s.replace(old, new)

open(p, "w").write(s)
print("patched ops.cpp: helper + 2 dot loops")
