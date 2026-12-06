"""Give the MoE GEMM a four-row path on the hp kernel.

Section 69 root-caused the MoE throughput gap: for `INTER_SIZE == 256` (this model)
`moe_gemm_kernel_m2` is left null, so `forward_mul_mat_id` calls `gemm_kernel` one row
at a time with `count_m = 1`, which selects `gemm_kernel_i8i4_hp_m1` at 18.1 GMAC/s/core
instead of the four-row `hp_m4` at 47.0.

Section 70.1 showed the four-row kernel cannot be paired with the per-row packer: the
second scale register in the asm is a shift cofactor, not a row slot, so `hp_m4` only
ever reads one scale per four-row group. The packer it matches is
`quantize_a_4row_i8_hp`, the shared-scale one that dense `MUL_MAT` already uses in
prefill, so this is the same trade in the same place in the numeric tree.

Two things this had to get right, both learned the hard way (FINDINGS 77.1, 77.2):

  * the row loop that actually runs here is the *non-TCM* one. With
    `SPACEMIT_DISABLE_TCM=1` - the configuration every measurement in this tree uses -
    `tcm_buffer` is null and control goes to the `else` branch at the bottom of
    `forward_mul_mat_id`, whose rows are addressed as
    `quant_a_buffer + (i11 * nbw1 + i12 * nbw2)` rather than through a contiguous tile.
    Patching the TCM branch compiles, produces the reference anchors, and does nothing.
  * `ne11` is `n_expert_used` (8), not 1: for `MUL_MAT_ID` src1 is
    `[n_embd, n_expert_used, n_tokens]`. A guard of `ne11 == 1` excludes every prefill
    call.

The counters behind `LLAMA_MOE_HP_M4_STATS` exist because of those two: without them a
neutral A/B is indistinguishable from a path that never runs.

Usage: moe_hp_m4.py [--revert]
"""
import sys

IME = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/ime.cpp"

MARK = "MOE_HP_M4_BEGIN"

# 1. file-scope scratch and counters
SCRATCH_OLD = """class tensor_traits_base : public ggml::cpu::tensor_traits {"""
SCRATCH_NEW = """// MOE_HP_M4_BEGIN
// Per-thread scratch and process-wide counters for the staged four-row MoE path.
namespace moe_hp_m4 {
static thread_local std::vector<float> gather;  // 4 float activation rows to pack
static thread_local std::vector<float> stage;   // 4 x (thread panel) output rows to scatter
static thread_local std::vector<uint8_t> packed;  // 4 rows packed into the hp q8 layout
static std::atomic<int64_t>            rows4 { 0 };
static std::atomic<int64_t>            rows1 { 0 };
static std::atomic<int64_t>            ns4 { 0 };
static std::atomic<int64_t>            ns1 { 0 };
static std::atomic<int64_t>            calls4 { 0 };

static inline void reserve(size_t ne10, size_t panel_cols, size_t packed_bytes) {
    if (gather.size() < 4 * ne10) {
        gather.resize(4 * ne10);
    }
    if (stage.size() < 4 * panel_cols) {
        stage.resize(4 * panel_cols);
    }
    if (packed.size() < packed_bytes) {
        packed.resize(packed_bytes);
    }
}
} // namespace moe_hp_m4
// MOE_HP_M4_END

class tensor_traits_base : public ggml::cpu::tensor_traits {"""

# 2. the hp branch publishes the shared-scale packer
HP_OLD = """                if constexpr (INTER_SIZE == 256) {
                    gemm_kernel       = spacemit_kernels::ime2::gemm_kernel_i8i4_hp;
                    quantize_a_row_i8 = spacemit_kernels::rvv::quantize_a_row_i8_hp;
                    block_stride_a    = spacemit_kernels::q8_hp_blk_size(a_blk_len, true, true);
                    set_kernel_impl   = true;
                } else {"""

HP_NEW = """                if constexpr (INTER_SIZE == 256) {
                    gemm_kernel       = spacemit_kernels::ime2::gemm_kernel_i8i4_hp;
                    quantize_a_row_i8 = spacemit_kernels::rvv::quantize_a_row_i8_hp;
                    block_stride_a    = spacemit_kernels::q8_hp_blk_size(a_blk_len, true, true);
                    // MOE_HP_M4_BEGIN
                    // No moe_m2 kernel exists for hp, and one is not needed: gemm_kernel
                    // already dispatches count_m >= 4 to hp_m4. What was missing is a way
                    // to reach it from the row loop, and the shared-scale packer it reads
                    // (FINDINGS 69, 70.1).
                    quantize_a_4row_i8_hp_moe = &spacemit_kernels::rvv::quantize_a_4row_i8_hp;
                    hp_m4_available           = true;
                    // MOE_HP_M4_END
                    set_kernel_impl   = true;
                } else {"""

# 3. locals of forward_mul_mat_id (the dense forward_mul_mat declares the same
#    member names earlier in the file, so the anchor has to be the signature)
DECL_OLD = """    void forward_mul_mat_id(ggml_compute_params * params, ggml_tensor * op) {
        constexpr size_t a_blk_len = INTER_SIZE;
        constexpr size_t b_blk_len = INTER_SIZE;"""
DECL_NEW = """    void forward_mul_mat_id(ggml_compute_params * params, ggml_tensor * op) {
        constexpr size_t a_blk_len = INTER_SIZE;
        constexpr size_t b_blk_len = INTER_SIZE;
        // MOE_HP_M4_BEGIN
        spacemit_kernels::quantize_a_row_def quantize_a_4row_i8_hp_moe = nullptr;
        bool                                 hp_m4_available         = false;
        // MOE_HP_M4_END"""

# 4. the switch
ENV_OLD = """        const size_t a_k_blks = spacemit_kernels::div_round_up(ne10, a_blk_len);
        const size_t b_k_blks = spacemit_kernels::div_round_up(ne10, b_blk_len);"""
ENV_NEW = """        // MOE_HP_M4_BEGIN
        // Off unless asked for, so the shipping path stays untouched (FINDINGS 77).
        const bool moe_hp_m4_enabled = [] {
            static const bool e = [] {
                const char * s = getenv("LLAMA_MOE_HP_M4");
                return s && *s && *s != '0';
            }();
            return e;
        }();
        // MOE_HP_M4_END
        const size_t a_k_blks = spacemit_kernels::div_round_up(ne10, a_blk_len);
        const size_t b_k_blks = spacemit_kernels::div_round_up(ne10, b_blk_len);

        // MOE_HP_M4_BEGIN
        if (moe_hp_m4_enabled) {
            moe_hp_m4::reserve((size_t) ne10, (size_t) ne01, (size_t) 4 * a_k_blks * block_stride_a);
            if (ith == 0 && getenv("LLAMA_MOE_HP_M4_STATS")) {
                fprintf(stderr, "[moe-hp-m4] avail=%d ne11=%lld cols=%lld rows4=%lld t4=%.1fms rows1=%lld t1=%.1fms\\n",
                        (int) hp_m4_available, (long long) ne11, (long long) (4 * a_k_blks * block_stride_a),
                        (long long) moe_hp_m4::rows4.load(), moe_hp_m4::ns4.load() / 1e6,
                        (long long) moe_hp_m4::rows1.load(), moe_hp_m4::ns1.load() / 1e6);
            }
        }
        // MOE_HP_M4_END"""

# 5. the four-row loop, prepended to the non-TCM per-row loop
LOOP_OLD = """                    for (; ir1 < src1_cur_end; ir1++) {
                        mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, ir1);

                        const int id = row_mapping.i1;  // selected expert index

                        const int64_t i11 = id % ne11;
                        const int64_t i12 = row_mapping.i2;  // row index in src1

                        const int64_t i1 = id;               // selected expert index
                        const int64_t i2 = i12;              // row

                        auto * src1_col = quant_a_buffer + (i11 * nbw1 + i12 * nbw2);

                        gemm_kernel(b_blk_len, src1_col, src0_cur, b_col_zp,
                                    (float *) ((char *) dst->data + (i1 * nb1 + i2 * nb2)) + src0_cur_start, 1,
                                    src0_cur_end - src0_cur_start, b_k_blks, ne01);
                    }"""

LOOP_NEW = """                    // MOE_HP_M4_BEGIN
                    //
                    // Four rows at a time through the count_m >= 4 dispatcher. Only the
                    // shared-scale packer can feed hp_m4 (FINDINGS 70.1), and the rows this
                    // loop walks were packed per-row by the parallel pass above with each
                    // row scaled to its own block average, which is not the quantity hp_m4
                    // reads. So the four rows are re-packed from their float source into
                    // scratch. The four results are contiguous by construction but land at
                    // i1 * nb1 + i2 * nb2 in dst, so they are computed into scratch and
                    // scattered rather than written at a stride.
                    if (hp_m4_available && moe_hp_m4_enabled && src0_cur_end > src0_cur_start) {
                        const int64_t cnt_n = src0_cur_end - src0_cur_start;
                        const int64_t t4_beg = ggml_time_us() * 1000;
                        // No grouping test is needed: the outer loop has already fixed the
                        // expert (cur_a), so any four consecutive rows of this segment share
                        // it. What varies is i1, which is the slot the expert occupies in
                        // that token's top-8, and that only decides where each result is
                        // scattered. Checking i1 for equality rejected almost every group
                        // (FINDINGS 77.3).
                        for (; ir1 + 3 < src1_cur_end; ir1 += 4) {
                            mmid_row_mapping rm[4];
                            for (int q = 0; q < 4; ++q) {
                                rm[q] = MMID_MATRIX_ROW(cur_a, ir1 + q);
                            }
                            float * a_f32 = moe_hp_m4::gather.data();
                            for (int q = 0; q < 4; ++q) {
                                const int64_t slot = rm[q].i1 % ne11;
                                memcpy(a_f32 + (size_t) q * ne10,
                                       (const float *) ((const char *) src1->data + rm[q].i2 * nb12 + slot * nb11),
                                       (size_t) ne10 * sizeof(float));
                            }
                            quantize_a_4row_i8_hp_moe(a_blk_len, a_f32, ne10, moe_hp_m4::packed.data());

                            float * staged = moe_hp_m4::stage.data();
                            gemm_kernel(b_blk_len, moe_hp_m4::packed.data(), src0_cur, b_col_zp, staged, 4,
                                        cnt_n, b_k_blks, cnt_n);

                            for (int q = 0; q < 4; ++q) {
                                memcpy((float *) ((char *) dst->data + (rm[q].i1 * nb1 + rm[q].i2 * nb2)) +
                                           src0_cur_start,
                                       staged + (size_t) q * cnt_n, (size_t) cnt_n * sizeof(float));
                            }
                            moe_hp_m4::rows4 += 4;
                            moe_hp_m4::calls4 += 1;
                        }
                        moe_hp_m4::ns4 += ggml_time_us() * 1000 - t4_beg;
                    }
                    // MOE_HP_M4_END

                    for (; ir1 < src1_cur_end; ir1++) {
                        mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, ir1);

                        const int id = row_mapping.i1;  // selected expert index

                        const int64_t i11 = id % ne11;
                        const int64_t i12 = row_mapping.i2;  // row index in src1

                        const int64_t i1 = id;               // selected expert index
                        const int64_t i2 = i12;              // row

                        auto * src1_col = quant_a_buffer + (i11 * nbw1 + i12 * nbw2);

                        const int64_t t1_beg = moe_hp_m4_enabled ? ggml_time_us() * 1000 : 0;
                        gemm_kernel(b_blk_len, src1_col, src0_cur, b_col_zp,
                                    (float *) ((char *) dst->data + (i1 * nb1 + i2 * nb2)) + src0_cur_start, 1,
                                    src0_cur_end - src0_cur_start, b_k_blks, ne01);
                        if (moe_hp_m4_enabled) {
                            moe_hp_m4::ns1 += ggml_time_us() * 1000 - t1_beg;
                            moe_hp_m4::rows1 += 1;
                        }
                    }"""


EDITS = [
    (SCRATCH_OLD, SCRATCH_NEW),
    (DECL_OLD, DECL_NEW),
    (HP_OLD, HP_NEW),
    (ENV_OLD, ENV_NEW),
    (LOOP_OLD, LOOP_NEW),
]


def apply():
    s = open(IME).read()
    if MARK in s:
        print("already applied")
        return 0
    for old, new in EDITS:
        n = s.count(old)
        assert n == 1, "anchor not unique (%d): %r" % (n, old[:90])
        s = s.replace(old, new, 1)
    open(IME, "w").write(s)
    print("applied 5 edits: staged four-row MoE path behind LLAMA_MOE_HP_M4")
    return 0


def revert():
    s = open(IME).read()
    if MARK not in s:
        print("not applied")
        return 0
    for old, new in reversed(EDITS):
        assert s.count(new) == 1, "reverse anchor not unique: %r" % (new[:90],)
        s = s.replace(new, old, 1)
    open(IME, "w").write(s)
    residue = [t for t in (MARK, "moe_hp_m4", "hp_m4_available", "quantize_a_4row_i8_hp_moe") if t in s]
    assert not residue, "residue survived revert: %r" % (residue,)
    print("reverted, no residue")
    return 0


sys.exit(revert() if "--revert" in sys.argv else apply())
