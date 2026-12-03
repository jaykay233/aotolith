#!/usr/bin/env python3
"""Tile spacemit_kernels::rvv::forward_concat for the delta-net conv_input shape.

The K3 backend intercepts GGML_OP_CONCAT with dim == 0 and F32 in
ggml-cpu/spacemit/ime.cpp, so ops.cpp's concat is not on this path at all. What
runs is forward_concat in rvv_kernels.cpp, and its inner loop is

    *y = *x;

with the source address rebuilt from four indices and a branch per element. For
the concat that delta-net-base.cpp:473 builds, src1 is a transposed view, so
nb10 = 32768: every step of i0 jumps a whole cache line and uses 4 bytes of it.
That is the 13.6% of prefill (25.3 s of 185.8 s).

The two regions in that call, with dst contiguous along dim 0:

    dst[i1*ne0 + i0]           = src0[i1*ne00 + i0]    i0 < ne00   -- contiguous
    dst[i1*ne0 + ne00 + i0]    = src1[i0*ne11 + i1]                -- a transpose

The first is ne00 floats contiguous on both sides, so one memcpy per row. The
second is tiled 4x4 so four contiguous floats move per access per side.

A copy performs no arithmetic, so the result cannot change.

Usage: patch_concat_rvv.py [--revert]
"""
import sys

RVK = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/rvv_kernels.cpp"

HELPER = r'''// Blocked transpose for the concat fast path below.
//
//   dst[i1 * ldd + off + i0] = src[i0 * lds + i1]
//
// 4x4 tiles read four contiguous floats from each of four source rows and write
// four contiguous floats into each of four destination rows. The scalar loop it
// replaces moves one float per iteration, and for the delta-net conv_input the
// source stride is 32768 bytes, so a scalar walk uses 4 bytes out of every cache
// line it pulls.
//
// Threads split over destination rows (i1), so each thread writes contiguous
// runs and no two threads share a cache line.
static void concat_transpose_f32(float * dst, size_t ldd, size_t off,
                                 const float * src, size_t lds,
                                 int64_t nrows, int64_t ncols, int ith, int nth) {
    const int64_t T = 4;
    const int64_t nc_tiles = (ncols + T - 1) / T;

    for (int64_t ct = ith; ct < nc_tiles; ct += nth) {
        const int64_t c0 = ct * T;
        const int64_t c1 = MIN(c0 + T, ncols);

        int64_t r0 = 0;
        for (; r0 + T <= nrows; r0 += T) {
            const float * s0 = src + (size_t) (r0 + 0) * lds + c0;
            const float * s1 = src + (size_t) (r0 + 1) * lds + c0;
            const float * s2 = src + (size_t) (r0 + 2) * lds + c0;
            const float * s3 = src + (size_t) (r0 + 3) * lds + c0;

            const float a0 = s0[0], a1 = s0[1], a2 = s0[2], a3 = s0[3];
            const float b0 = s1[0], b1 = s1[1], b2 = s1[2], b3 = s1[3];
            const float d0 = s2[0], d1 = s2[1], d2 = s2[2], d3 = s2[3];
            const float e0 = s3[0], e1 = s3[1], e2 = s3[2], e3 = s3[3];

            if (c1 - c0 == T) {
                float * t0 = dst + (size_t) (c0 + 0) * ldd + off + r0;
                float * t1 = dst + (size_t) (c0 + 1) * ldd + off + r0;
                float * t2 = dst + (size_t) (c0 + 2) * ldd + off + r0;
                float * t3 = dst + (size_t) (c0 + 3) * ldd + off + r0;

                // t_k walks the destination along r, so it takes one element from
                // each source row at a fixed column: a for r0, b for r0+1, and so on.
                t0[0] = a0; t0[1] = b0; t0[2] = d0; t0[3] = e0;
                t1[0] = a1; t1[1] = b1; t1[2] = d1; t1[3] = e1;
                t2[0] = a2; t2[1] = b2; t2[2] = d2; t2[3] = e2;
                t3[0] = a3; t3[1] = b3; t3[2] = d3; t3[3] = e3;
            } else {
                for (int64_t c = c0; c < c1; ++c) {
                    float * t = dst + (size_t) c * ldd + off + r0;
                    t[0] = src[(size_t) (r0 + 0) * lds + c];
                    t[1] = src[(size_t) (r0 + 1) * lds + c];
                    t[2] = src[(size_t) (r0 + 2) * lds + c];
                    t[3] = src[(size_t) (r0 + 3) * lds + c];
                }
            }
        }

        for (; r0 < nrows; ++r0) {
            for (int64_t c = c0; c < c1; ++c) {
                dst[(size_t) c * ldd + off + r0] = src[(size_t) r0 * lds + c];
            }
        }
    }
}

'''

ANCHOR = "template <typename T> void forward_concat(ggml_compute_params * params, ggml_tensor * op) {\n"

OLD = """    const int64_t nr = ggml_nrows(dst);
    const int64_t nc = ne0;

    const int ith = params->ith;
    const int nth = params->nth;
"""

NEW = """    const int64_t nr = ggml_nrows(dst);
    const int64_t nc = ne0;

    const int ith = params->ith;
    const int nth = params->nth;

    // Fast path for the shape delta-net-base.cpp:473 builds: dst contiguous along
    // dim 0, src0 already in that order with narrow columns, src1 row major and
    // so needing a transpose. Both regions are pure copies.
    if (sizeof(T) == sizeof(float) &&
        nb0 == sizeof(float) &&
        nb00 == sizeof(float) && nb01 == (size_t) ne00 * sizeof(float) &&
        nb11 == sizeof(float) && nb10 == (size_t) ne11 * sizeof(float) &&
        ne2 == 1 && ne3 == 1 && ne02 == 1 && ne03 == 1 &&
        ne01 == ne1 && ne11 == ne1) {
        float *       d  = (float *) dst->data;
        const float * p0 = (const float *) src0->data;
        const float * p1 = (const float *) src1->data;

        for (int64_t i1 = ith; i1 < ne1; i1 += nth) {
            memcpy(d + (size_t) i1 * ne0, p0 + (size_t) i1 * ne00,
                   (size_t) ne00 * sizeof(float));
        }

        concat_transpose_f32(d, (size_t) ne0, (size_t) ne00,
                             p1, (size_t) ne11,
                             ne10, ne1, ith, nth);
        return;
    }
"""


def main():
    revert = "--revert" in sys.argv
    s = open(RVK).read()

    if revert:
        if s.count(NEW) != 1:
            print("revert: patched text not found")
            return 1
        s = s.replace(HELPER, "", 1).replace(NEW, OLD, 1)
        open(RVK, "w").write(s)
        print("reverted")
        return 0

    if s.count(NEW) == 1:
        print("already applied")
        return 0
    if s.count(ANCHOR) != 1:
        print("anchor not found (count=%d)" % s.count(ANCHOR))
        return 1
    if s.count(OLD) != 1:
        print("body not found (count=%d)" % s.count(OLD))
        return 1

    s = s.replace(ANCHOR, HELPER + ANCHOR, 1)
    s = s.replace(OLD, NEW, 1)
    open(RVK, "w").write(s)
    print("installed blocked transpose in forward_concat")
    return 0


sys.exit(main())
