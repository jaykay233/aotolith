#!/usr/bin/env python3
"""Print the shapes and types of the CONCAT ops so the 53.8 s can be attributed.

The 10k profile on the adopted tree puts CONCAT at 53.76 s over 60 calls, 14.3% of
the pass - the third largest item and pure data movement. `qwen35.cpp` has exactly
one `ggml_concat` call site (the MTP `concat(e_norm, h_norm, 0)`), so the calls and
their size cannot be inferred from the graph source alone; this prints them.

The two implementations differ enough that the type decides everything:
`concat_f16` is a per-element scalar loop with a bounds branch and four multiplies of
address arithmetic per 2-byte copy, parallelised only over `i2`; `concat_f32` has a
row-copy fast path for contiguous dim-0 concat.

Usage: probe_concat.py [--revert]
"""
import sys

OPS = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/ops.cpp"

ANCHOR = """void ggml_compute_forward_concat(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
"""

PROBE = """void ggml_compute_forward_concat(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    // CONCAT_PROBE_BEGIN (measurement only, see probe_concat.py)
    if (getenv("GGML_CONCAT_PROBE") != nullptr && params->ith == 0) {
        static int probe_n = 0;
        if (probe_n < 24) {
            probe_n++;
            const ggml_tensor * s1 = dst->src[1];
            fprintf(stderr,
                    "[concat] %s dim=%d dst=[%lld %lld %lld %lld] s0=[%lld %lld %lld %lld] "
                    "s1=[%lld %lld %lld %lld] nb0=%zu nb00=%zu nb10=%zu nb01=%zu nb11=%zu nth=%d\\n",
                    ggml_type_name(src0->type), ggml_get_op_params_i32(dst, 0),
                    (long long) dst->ne[0], (long long) dst->ne[1], (long long) dst->ne[2], (long long) dst->ne[3],
                    (long long) src0->ne[0], (long long) src0->ne[1], (long long) src0->ne[2], (long long) src0->ne[3],
                    (long long) s1->ne[0], (long long) s1->ne[1], (long long) s1->ne[2], (long long) s1->ne[3],
                    dst->nb[0], src0->nb[0], s1->nb[0], src0->nb[1], s1->nb[1], params->nth);
        }
    }
    // CONCAT_PROBE_END
"""


def main():
    src = open(OPS).read()
    if "--revert" in sys.argv:
        if PROBE not in src:
            print("probe not present")
            return 0
        src = src.replace(PROBE, ANCHOR, 1)
        open(OPS, "w").write(src)
        print("concat probe removed")
        return 0

    if "CONCAT_PROBE_BEGIN" in src:
        print("already applied")
        return 0
    if src.count(ANCHOR) != 1:
        print("anchor count %d" % src.count(ANCHOR))
        return 1
    src = src.replace(ANCHOR, PROBE, 1)
    if "#include <cstdio>" not in src:
        src = src.replace("#include <cstdint>\n", "#include <cstdint>\n#include <cstdio>\n", 1)
    if "#include <cstdlib>" not in src:
        src = src.replace("#include <cstdint>\n", "#include <cstdint>\n#include <cstdlib>\n", 1)
    open(OPS, "w").write(src)
    print("concat probe applied")
    return 0


sys.exit(main())
