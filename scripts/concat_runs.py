"""Make CONCAT's contiguous case copy runs instead of elements.

`ggml_compute_forward_concat_any` walks four nested loops and issues one `memcpy` per
element, `len` bytes each (4 for f32). It also parallels only `i2`, so a concat whose
`ne2` is 1 - which is the gated-delta-net conv state, shape [d_conv-1+n_t, d_inner] -
runs entirely on one thread.

Measured at 10k prefill: 60 calls, 7.78 s, 0.130 s each (FINDINGS 78). The tensors are
17.4M f32 elements, so per-element copying at ~5 ns is the whole cost.

The fast path applies only when the concat is along dim 0 and a row is contiguous in
both operands and in the destination (`nb00 == nb10 == nb0 == len`). Then each row is
two `memcpy` calls, and the copy is split over the flattened (i1, i2, i3) space so all
threads participate. This is pure data movement: the bytes and their positions are
unchanged, so no anchor can move.

Usage: concat_runs.py [--revert]
"""
import sys

OPS = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/ops.cpp"
MARK = "CONCAT_RUNS_BEGIN"

OLD = """    int64_t o[4] = {0, 0, 0, 0};
    o[dim] = src0->ne[dim];

    const char * x;

    // TODO: smarter multi-theading
    for (int i3 = 0; i3 < ne3; i3++) {
        for (int i2 = ith; i2 < ne2; i2 += nth) {
            for (int i1 = 0; i1 < ne1; i1++) {
                for (int i0 = 0; i0 < ne0; i0++) {
                    if (i0 < ne00 && i1 < ne01 && i2 < ne02 && i3 < ne03) {
                        x = (const char *)src0->data + (i0       )*nb00 + (i1       )*nb01 + (i2       )*nb02 + (i3       )*nb03;
                    } else {
                        x = (const char *)src1->data + (i0 - o[0])*nb10 + (i1 - o[1])*nb11 + (i2 - o[2])*nb12 + (i3 - o[3])*nb13;
                    }

                    char * y = (char *)dst->data + i0*nb0 + i1*nb1 + i2*nb2 + i3*nb3;

                    memcpy(y, x, len);
                }
            }
        }
    }
}"""

NEW = """    int64_t o[4] = {0, 0, 0, 0};
    o[dim] = src0->ne[dim];

    // CONCAT_RUNS_BEGIN
    //
    // Contiguous-row case. The row is `len`-strided in both operands and in dst, so it
    // is one memcpy per source instead of `ne0` memcpys of `len` bytes. The copy is also
    // spread over the flattened (i1, i2, i3) space; the loops below only parallelise
    // `i2`, which for the MoE concat is 8511 but for the conv state is 1, leaving
    // `nth - 1` threads idle in the latter.
    //
    // Same bytes to the same addresses either way, so this cannot move an anchor.
    //
    // Two shapes cover the graph: the MoE expert concat, [n_embd, 8, n_tokens] along
    // dim 1 - 60 calls, 7.5 s of the 10k prefill - and dim-0 concats such as the
    // conv state. In both, the i0 run is contiguous in the operands and in dst.
    if (nb00 == len && nb10 == len && nb0 == len && ne00 == ne0 && ne10 == ne0) {
        const int64_t total = ne1 * ne2 * ne3;

        for (int64_t idx = ith; idx < total; idx += nth) {
            const int64_t i1 = idx % ne1;
            const int64_t i2 = (idx / ne1) % ne2;
            const int64_t i3 = idx / (ne1 * ne2);

            char * y = (char *) dst->data + i1*nb1 + i2*nb2 + i3*nb3;

            if (dim == 0) {
                // split at o[0] = ne00 rows; o[1..3] are zero, so src1's indices are
                // the loop's own.
                const int64_t n0 = std::min<int64_t>(ne0, ne00);
                if (n0 > 0) {
                    const char * x0 = (const char *) src0->data + i1*nb01 + i2*nb02 + i3*nb03;
                    memcpy(y, x0, (size_t) n0 * len);
                }
                if (ne0 > n0) {
                    const char * x1 = (const char *) src1->data + (i1 - o[1])*nb11 + (i2 - o[2])*nb12 + (i3 - o[3])*nb13;
                    memcpy(y + n0 * len, x1, (size_t) (ne0 - n0) * len);
                }
            } else {
                // Whole row comes from one source, selected exactly as the scalar loop
                // selects it. ne00 == ne0 was checked above so no row is mixed.
                const char * x;
                if (i1 < ne01 && i2 < ne02 && i3 < ne03) {
                    x = (const char *) src0->data + i1*nb01 + i2*nb02 + i3*nb03;
                } else {
                    x = (const char *) src1->data + (i1 - o[1])*nb11 + (i2 - o[2])*nb12 + (i3 - o[3])*nb13;
                }
                memcpy(y, x, (size_t) ne0 * len);
            }
        }
        return;
    }
    // CONCAT_RUNS_END

    const char * x;

    // TODO: smarter multi-theading
    for (int i3 = 0; i3 < ne3; i3++) {
        for (int i2 = ith; i2 < ne2; i2 += nth) {
            for (int i1 = 0; i1 < ne1; i1++) {
                for (int i0 = 0; i0 < ne0; i0++) {
                    if (i0 < ne00 && i1 < ne01 && i2 < ne02 && i3 < ne03) {
                        x = (const char *)src0->data + (i0       )*nb00 + (i1       )*nb01 + (i2       )*nb02 + (i3       )*nb03;
                    } else {
                        x = (const char *)src1->data + (i0 - o[0])*nb10 + (i1 - o[1])*nb11 + (i2 - o[2])*nb12 + (i3 - o[3])*nb13;
                    }

                    char * y = (char *)dst->data + i0*nb0 + i1*nb1 + i2*nb2 + i3*nb3;

                    memcpy(y, x, len);
                }
            }
        }
    }
}"""


def apply():
    s = open(OPS).read()
    if MARK in s:
        print("already applied")
        return 0
    assert s.count(OLD) == 1, "anchor not unique: %d" % s.count(OLD)
    open(OPS, "w").write(s.replace(OLD, NEW, 1))
    print("applied: contiguous CONCAT copies runs, spread over all threads")
    return 0


def revert():
    s = open(OPS).read()
    if MARK not in s:
        print("not applied")
        return 0
    assert s.count(NEW) == 1, "reverse anchor not unique: %d" % s.count(NEW)
    s = s.replace(NEW, OLD, 1)
    open(OPS, "w").write(s)
    assert MARK not in s and "CONCAT_RUNS_END" not in s, "residue survived revert"
    print("reverted, no residue")
    return 0


sys.exit(revert() if "--revert" in sys.argv else apply())
