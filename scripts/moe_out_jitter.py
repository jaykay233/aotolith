"""Inject noise into the MoE output to bound how sensitive the anchors are to it.

Section 71 leaves one big reachable win: `MUL_MAT_ID` at 68.2 s, which a four-row
kernel takes to ~29.6 s. Section 70.1 showed the only implementable four-row form
is the one whose packer gives four rows a *shared* subblock scale, so the question
that decides the whole 42 s is a precision question: does extra quantisation noise
in the MoE branch move the anchored greedy stream?

Guessing at that from error arithmetic is unreliable, because the noise that
matters is not per element but per 256-term dot product after forty layers of
compounding. So measure it instead: add a deterministic pseudo-random relative
perturbation to every MoE output element, inside `forward_mul_mat_id`, and see
whether the reference hashes survive.

The injected magnitude is chosen to be *larger* than the real effect. A shared
subblock scale coarsens the quantiser for the rows that are quieter than the
group max; on activations whose per-row magnitudes differ by under 2x that is a
few tenths of a percent, and most of it cancels in the dot product. The default
here is 0.5% per element with a random sign, which after summation is already at
the pessimistic end of what a shared scale could produce.

Interpretation:
  - anchors hold at 0.5%   -> the shared-scale four-row path is precision-safe,
                              build it (42 s, 28.07 -> ~33 tok/s)
  - anchors move at 0.5%   -> 42 s is not available under the invariant; record it
                              and go to the FA non-GEMM overhead instead

`LLAMA_MOE_OUT_JITTER` is the magnitude (e.g. 0.005). Unset means the pass does
not run at all, so the shipping path is untouched.

Usage: moe_out_jitter.py [--revert]
"""
import sys

SRC = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/ime.cpp"

MARK_BEGIN = "// MOE_OUT_JITTER_BEGIN"
MARK_END = "// MOE_OUT_JITTER_END"

OLD = """                        //case GGML_TYPE_MXFP4:
                        forward_mul_mat_id(params, op);
                        return true;"""

NEW = """                        //case GGML_TYPE_MXFP4:
                        forward_mul_mat_id(params, op);
                        // MOE_OUT_JITTER_BEGIN (see moe_out_jitter.py, FINDINGS 71.1)
                        //
                        // Diagnostic only: this is not a numerically acceptable
                        // production path. It perturbs the MoE output so the anchor
                        // hashes can say whether the shared-scale four-row packer's
                        // extra noise would survive. Unset the variable to disable.
                        if (const char * jit = std::getenv("LLAMA_MOE_OUT_JITTER")) {
                            const float mag = (float) std::atof(jit);
                            if (mag > 0.0f) {
                                ggml_barrier(params->threadpool);
                                float * out = (float *) op->data;
                                const size_t n = (size_t) ggml_nelements(op);
                                const int ith = params->ith;
                                const int nth = params->nth;
                                for (size_t i = (size_t) ith; i < n; i += (size_t) nth) {
                                    // A cheap integer hash: deterministic across runs
                                    // and across thread counts, so two runs of the same
                                    // binary see the same perturbation.
                                    uint32_t h = (uint32_t) i * 2654435761u;
                                    h ^= h >> 13;
                                    h *= 2246822519u;
                                    h ^= h >> 16;
                                    const float s = (h & 1u) ? 1.0f : -1.0f;
                                    out[i] += s * mag * std::fabs(out[i]);
                                }
                                ggml_barrier(params->threadpool);
                            }
                        }
                        // MOE_OUT_JITTER_END
                        return true;"""


def apply():
    s = open(SRC).read()
    if MARK_BEGIN in s:
        print("already applied")
        return 1
    assert s.count(OLD) == 1, "MUL_MAT_ID dispatch site not found uniquely (%d)" % s.count(OLD)
    s = s.replace(OLD, NEW)
    open(SRC, "w").write(s)
    print("applied")
    return 0


def revert():
    s = open(SRC).read()
    if MARK_BEGIN not in s:
        print("not applied")
        return
    # Replace the whole block rather than slicing between the markers: the
    # markers sit inside the case arm, so slicing leaves the leading indentation
    # of MARK_BEGIN in front of `return true;`.
    assert s.count(NEW) == 1, "jitter block does not match NEW; revert by hand"
    s = s.replace(NEW, OLD)
    open(SRC, "w").write(s)
    print("reverted")


if __name__ == "__main__":
    revert() if "--revert" in sys.argv else apply()
