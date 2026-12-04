#!/usr/bin/env python3
"""Cut GDN's helper-call count from 512 to 4 per token-head without serialising it.

The delta-rule recurrence, per (head, sequence, token):

    row_j  *= exp(g)                              for every j
    delta_j = (v[j] - dot(row_j, k)) * beta
    row_j  += k * delta_j
    attn[j] = dot(row_j, q) * scale

§29.3 established that this is call-bound, not bandwidth-bound. At `S_v = 128`
each `ggml_vec_*` helper moves 128 floats, so prologue, `vsetvl`, and - for the
two dots - `vfredusum` dominate the work.

Two kernels were measured, and the first one is the interesting failure:

| form | calls/token-head | `GDN` 4k |
|---|---|---|
| generic four loops | 512 | 35.86 s |
| one call, row-serial | 1 | **54.70 s** |
| four calls, one per pass (this) | 4 | see below |

The one-call form fused the four steps per row to keep the row in registers,
which made each row a serial chain: `dot` -> `vfredusum` -> `vfmv_f_s` (scalar
extract) -> `dj` -> `vfmadd` -> `dot` -> `vfredusum`. Those two reductions are
~40-60 cycles of pure latency each, and 128 rows of that chain is 7 680 cycles
per token-head with nothing to overlap. 32 heads x 4096 tokens over 8 threads at
1.8 GHz predicts ~70 s, against 54.7 measured: the arithmetic matches.

The generic code is fast for the reason the fused one is slow - it runs four
separate loops, so the 128 dots inside a pass are independent and the out-of-order
core overlaps their reductions. The fix is therefore not to merge the passes but
to keep them separate and remove the per-row call overhead. Each pass becomes one
call: 4 per token-head instead of 512.

Arithmetic is reproduced from the helpers' own intrinsics:

| step | helper | RVV body | reproduced as |
|---|---|---|---|
| scale (kda) | `ggml_vec_mul_f32` | `vfmul_vv_f32m8` | `vfmul_vv_f32m8` |
| scale (!kda) | `ggml_vec_scale_f32` | `vfmul_vf_f32m8` | `vfmul_vf_f32m8` |
| dot | `ggml_vec_dot_f32` | `vfmacc_vv_f32m8_tu` into one `vsum` + `vfredusum` | same, same chunk order |
| rank-1 update | `ggml_vec_mad_f32` | `vfmadd_vf_f32m8` | `vfmadd_vf_f32m8` |

`exp(g)` stays a scalar `expf` loop in ops.cpp because a vector `expf` would not
match libm.

Usage: gdn_fused_kernel.py [--revert]
"""
import sys

RVVC = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/ssm_conv_rvv.cpp"
OPS  = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/ops.cpp"

KERNEL_ANCHOR = """} // namespace spacemit_kernels::rvv
"""

KERNEL_NEW = """// GDN delta-rule passes, one call per pass, see gdn_fused_kernel.py.
// Each reproduces the matching ggml_vec_* helper with that helper's own
// intrinsics and chunk order, so results are bit-identical. The passes are kept
// separate on purpose: merging them per row serialises two vfredusum chains and
// measured 35.86 -> 54.70 s.
static inline float gdn_dot(const float * x, const float * y, int64_t n) {
    int64_t vl = __riscv_vsetvlmax_e32m8();
    vfloat32m1_t vs = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m8_t vsum;
    vfloat32m8_t ax;
    vfloat32m8_t ay;
    vsum = __riscv_vfmv_v_f_f32m8_tu(vsum, 0.0f, vl);
    for (int64_t i = 0; i < n; i += vl) {
        vl = __riscv_vsetvl_e32m8((size_t) (n - i));
        ax = __riscv_vle32_v_f32m8_tu(ax, &x[i], vl);
        ay = __riscv_vle32_v_f32m8_tu(ay, &y[i], vl);
        vsum = __riscv_vfmacc_vv_f32m8_tu(vsum, ax, ay, vl);
    }
    vl = __riscv_vsetvlmax_e32m8();
    vs = __riscv_vfredusum_vs_f32m8_f32m1(vsum, vs, vl);
    return __riscv_vfmv_f_s_f32m1_f32(vs);
}

// state *= exp(g), row by row. No reduction involved, so this has no latency
// chain and the row loop is safe to keep intact.
void gdn_scale(float * state, int64_t S_v, const float * ge, float g_scalar) {
    for (int64_t j = 0; j < S_v; ++j) {
        float * row = state + j * S_v;
        for (int64_t i = 0; i < S_v; ) {
            const size_t vl = __riscv_vsetvl_e32m8((size_t) (S_v - i));
            const vfloat32m8_t ay = __riscv_vle32_v_f32m8(row + i, vl);
            const vfloat32m8_t ny = ge
                ? __riscv_vfmul_vv_f32m8(ay, __riscv_vle32_v_f32m8(ge + i, vl), vl)
                : __riscv_vfmul_vf_f32m8(ay, g_scalar, vl);
            __riscv_vse32_v_f32m8(row + i, ny, vl);
            i += (int64_t) vl;
        }
    }
}

// delta[j] = (vd[j] - dot(row_j, k)) * beta
void gdn_dot_delta(const float * state, int64_t S_v, const float * k,
                   const float * vd, float beta, float * delta) {
    for (int64_t j = 0; j < S_v; ++j) {
        delta[j] = (vd[j] - gdn_dot(state + j * S_v, k, S_v)) * beta;
    }
}

// row_j += k * delta[j]
void gdn_mad(float * state, int64_t S_v, const float * k, const float * delta) {
    for (int64_t j = 0; j < S_v; ++j) {
        float * row = state + j * S_v;
        const float dj = delta[j];
        for (int64_t i = 0; i < S_v; ) {
            const size_t vl = __riscv_vsetvl_e32m8((size_t) (S_v - i));
            const vfloat32m8_t ax = __riscv_vle32_v_f32m8(k + i, vl);
            const vfloat32m8_t ay = __riscv_vle32_v_f32m8(row + i, vl);
            __riscv_vse32_v_f32m8(row + i, __riscv_vfmadd_vf_f32m8(ax, dj, ay, vl), vl);
            i += (int64_t) vl;
        }
    }
}

// attn[j] = dot(row_j, q) * scale
void gdn_dot_attn(const float * state, int64_t S_v, const float * q,
                  float scale, float * attn) {
    for (int64_t j = 0; j < S_v; ++j) {
        attn[j] = gdn_dot(state + j * S_v, q, S_v) * scale;
    }
}

} // namespace spacemit_kernels::rvv
"""

DECL_ANCHOR = """void ssm_conv_nc4_blk(const float * s, const float * c, float * x,
                      int64_t n_c, int64_t n_t, int64_t ncs,
                      int64_t row_stride, float * scratch);
}
#define GGML_SSM_CONV_NC4_RVV 1"""

DECL_NEW = """void ssm_conv_nc4_blk(const float * s, const float * c, float * x,
                      int64_t n_c, int64_t n_t, int64_t ncs,
                      int64_t row_stride, float * scratch);
void gdn_scale(float * state, int64_t S_v, const float * ge, float g_scalar);
void gdn_dot_delta(const float * state, int64_t S_v, const float * k,
                   const float * vd, float beta, float * delta);
void gdn_mad(float * state, int64_t S_v, const float * k, const float * delta);
void gdn_dot_attn(const float * state, int64_t S_v, const float * q,
                  float scale, float * attn);
}
#define GGML_SSM_CONV_NC4_RVV 1"""

OLD = """            if (kda) {
                // precompute exp(g) into delta scratch (reused below)
                for (int64_t i = 0; i < S_v; ++i) {
                    delta[i] = expf(g_d[i]);
                }
                // S[i][:] *= exp(g[i]) => for each row j of M: M[j][i] *= exp(g[i])
                for (int64_t j = 0; j < S_v; ++j) {
                    ggml_vec_mul_f32(S_v, &s_out[j * S_v], &s_out[j * S_v], delta);
                }
            } else {
                ggml_vec_scale_f32(S_v * S_v, s_out, expf(g_d[0]));
            }

            // delta[j] = sum_i S[i][j] * k[i] = dot(row j of M, k)
            for (int64_t j = 0; j < S_v; ++j) {
                float sum = 0.0f;
                ggml_vec_dot_f32(S_v, &sum, 0, &s_out[j * S_v], 0, k_d, 0, 1);
                delta[j] = (v_d[j] - sum) * beta_val;
            }

            // outer product: S[i][j] += k[i] * delta[j] => M[j][i] += delta[j] * k[i]
            for (int64_t j = 0; j < S_v; ++j) {
                ggml_vec_mad_f32(S_v, &s_out[j * S_v], k_d, delta[j]);
            }

            // attn_out[j] = sum_i S[i][j] * q[i] = dot(row j of M, q)
            for (int64_t j = 0; j < S_v; ++j) {
                float sum = 0.0f;
                ggml_vec_dot_f32(S_v, &sum, 0, &s_out[j * S_v], 0, q_d, 0, 1);
                attn_data[j] = sum * scale;
            }
"""

NEW = """            // Same four passes, one kernel call each instead of 512 helper
            // calls. Kept as four passes because merging them serialises two
            // vfredusum chains; see gdn_fused_kernel.py.
            const float g_scalar = expf(g_d[0]);
            if (kda) {
                // exp(g) is per column and stays a scalar expf loop so it
                // matches libm exactly
                for (int64_t i = 0; i < S_v; ++i) {
                    delta[i] = expf(g_d[i]);
                }
            }

            spacemit_kernels::rvv::gdn_scale(s_out, S_v, kda ? delta : nullptr, g_scalar);

            spacemit_kernels::rvv::gdn_dot_delta(s_out, S_v, k_d, v_d, beta_val, delta);

            spacemit_kernels::rvv::gdn_mad(s_out, S_v, k_d, delta);

            spacemit_kernels::rvv::gdn_dot_attn(s_out, S_v, q_d, scale, attn_data);
"""


def main():
    rvvc = open(RVVC).read()
    ops = open(OPS).read()

    if "--revert" in sys.argv:
        rvvc = rvvc.replace(KERNEL_NEW, KERNEL_ANCHOR)
        ops = ops.replace(NEW, OLD, 1)
        ops = ops.replace(DECL_NEW, DECL_ANCHOR, 1)
        open(RVVC, "w").write(rvvc)
        open(OPS, "w").write(ops)
        print("reverted")
        return 0

    if KERNEL_NEW in rvvc:
        print("already applied")
        return 0
    if rvvc.count(KERNEL_ANCHOR) != 2:
        print("kernel anchor count %d" % rvvc.count(KERNEL_ANCHOR))
        return 1
    if ops.count(DECL_ANCHOR) != 1:
        print("decl anchor count %d" % ops.count(DECL_ANCHOR))
        return 1
    if ops.count(OLD) != 1:
        print("ops anchor count %d" % ops.count(OLD))
        return 1

    idx = rvvc.rfind(KERNEL_ANCHOR)
    rvvc = rvvc[:idx] + KERNEL_NEW + rvvc[idx + len(KERNEL_ANCHOR):]
    ops = ops.replace(DECL_ANCHOR, DECL_NEW, 1)
    ops = ops.replace(OLD, NEW, 1)
    open(RVVC, "w").write(rvvc)
    open(OPS, "w").write(ops)
    print("gdn four-pass kernels applied")
    return 0


sys.exit(main())
