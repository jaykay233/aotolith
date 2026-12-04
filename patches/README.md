# Board patches

The measurements in `FINDINGS_V47.md` come from a build of
`llama.cpp-omni` on the K3 board (`/home/bianbu/workspace/llama.cpp-omni`,
forked from OpenBMB and based on `e503ca1`). That tree is not published, so the
full working-tree diff is kept here instead.

`v47-35b-a3b-llama-omni.diff` is `git diff` of the board's working tree against
`e503ca1` at the end of the session that added the `Q_TILE = 512` result (§32).
Apply from the repository root:

```
git checkout e503ca1
git apply patches/v47-35b-a3b-llama-omni.diff
```

13 files, 607 insertions, 56 deletions. What is in it, by finding:

- `ggml/src/ggml-cpu/common.h` - `GGML_FA_TILE_Q` 512 and the `GGML_FA_TILE_Q_MIN`
  dispatch threshold decoupled from tile height (§28.4, §32).
- `ggml/src/ggml-cpu/spacemit/rvv_kernels.cpp` - tiled flash attention: Q tile,
  vectorised mask packing, and the F16 K transpose (§28).
- `ggml/src/ggml-cpu/spacemit/ssm_conv_rvv.cpp` - `ssm_conv_nc4_blk`, the 32x32
  blocked transposition (§29.2, §30.6).
- `ggml/src/ggml-cpu/simd-gemm.h` - `simd_gemm_nc` / `simd_gemm_impl<CLEAR>` so
  the FA KQ tile no longer needs a per-tile `memset` (§28.6).
- `ggml/src/ggml-cpu/ops.cpp` - the SSM_CONV hook and the tiled FA dispatch.
- `ggml/src/ggml-cpu/ggml-cpu.c`, `ggml-cpu.cpp` - `GGML_OP_PROFILE` and
  `GGML_OP_PROFILE_SHAPE` (§29.1).
- `ggml/src/ggml-cpu/vec.h` - RVV `ggml_vec_mad_f16` (§17).
- `src/llama-model-loader.cpp`, `src/llama-model.cpp`, `src/llama-moe-slot.cpp`,
  `tools/moe/experts.py`, `ggml/src/ggml-cpu/spacemit/ime.h` - the LES expert
  loader, the slot bank and the per-expert I/O thread pool (§26, §27).

Everything the diff adds is arithmetic-preserving. The three output hashes in
`FINDINGS_V47.md` §30.8 are the check: each change in this diff was required to
reproduce all three before its timing was recorded.
