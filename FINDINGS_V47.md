# FINDINGS_V47: MiniCPM-V-4.7-35B-A3B Q4_0 on SpacemiT K3

Text-MoE phase only (no mmproj). Targets: **prefill ≥ 200 tok/s**, **decode ≥ 20 tok/s** with DSpark.

Scope: **batch size 1** only. Every number below is B=1 single sequence; no multi-batch row is
reported, because multi-batch tuning does not transfer to the single-stream target.

## Locked setup

| Item | Value |
|---|---|
| Board | SpacemiT K3, 16 cores (8 A100 IME2 + 8 X100), 15 GiB RAM |
| Target | `MiniCPM-V-4_7-35B-A3B-Q4_0.gguf` (19 714 550 688 B, SHA256 `17887870…f14880`) |
| Core | `les-core-real.gguf` (1 595 148 512 B) = target minus routed experts |
| Experts | `experts-q4-real/` 40 × `layer_XXX.bin`, 453 MB each, IME2 layout, 1 769 472 B/expert |
| Draft | `dspark-real.gguf` (229 976 064 B), arch `dflash`, 5 blocks, 62 tensors |
| Engine | OpenBMB `llama.cpp-omni` @ `a64932e` + SpacemiT IME2 (`GGML_CPU_RISCV64_SPACEMIT=ON`, `GGML_RV_ZBA=ON`) |
| Build path | `/home/bianbu/workspace/llama.cpp-omni/build-smt` |

Linux port fixes applied on board:

- Added missing `option(GGML_RV_ZBA ... ON)` so march includes `_zba`
- Guarded macOS-only `F_NOCACHE` in `src/llama-moe-slot.cpp` with `#ifdef F_NOCACHE`

## 1. Hardware envelope (measured)

### NVMe (fio, `direct=1`, 1 MiB sequential)

| | |
|---|---|
| Read bandwidth | **3165 MiB/s** (≈ 3.32 GB/s) |
| Latency p50 | 310 µs |

Cached/`read()` probes without O_DIRECT can report 3–6 GB/s and are not the LES budget.

### DRAM / IME2 (carried from MiniCPM5-2B FINDINGS)

- Useful stream ≈ 24–27 GB/s on A100 cluster
- IME2 via `/proc/set_ai_thread`; **`/dev/tcm_sync_mem` does not exist on this firmware**
- 8 prefer cores for IME2

## 2. Byte budget from the Q4_0 GGUF (authoritative)

Parsed on host with `gguf` (733 tensors):

| Bucket | Size |
|---|---|
| Routed experts (`*_exps`) | **18.119 GB** (120 tensors) |
| Shared FFN | 0.155 GB |
| Attention | 0.578 GB |
| Other (embd, norms, lm_head, …) | 0.851 GB |

Per decode token if **core is resident** and only top-8/256 experts stream:

- Active experts ≈ 18.119 × 8/256 = **566 MB/token**
- At 3.32 GB/s serial NVMe: **≈ 170 ms** I/O floor → **≈ 5.9 tok/s** without overlap or speculation
- Full active including re-reading core each time ≈ 2150 MB/token → **not viable**

Conclusion (same shape as 2B FINDINGS §2):

1. Core weights must stay resident (~1.6 GB).
2. Experts must be LES-layout + slot bank + lookahead overlap.
3. Decode ≥ 20 needs **both** speculative accepts and a compute win. The byte-budget floor above
   (5.9 tok/s) is *not* the binding constraint in practice — §3 measures a compute floor of
   7.16 tok/s, which is lower, and it holds even with zero I/O.

Rough accept math: at 100 ms/round (compute+overlapped I/O) need ≥ 2.0 accepts/round; at 150 ms need ≥ 3.0.

## 3. Baselines (real weights, B=1)

All rows: `les-core-real.gguf` + `experts-q4-real`, `--moe-slot-bank 640 --mmap -c 2048 -t 8
-n 120 --temp 0 --seed 1`, `LLAMA_MOE_IO_THREADS=4`, `SPACEMIT_DISABLE_TCM=1`.

`LLAMA_MOE_DECODE_WINDOW` **unset means disabled, not auto**: the value yields `hit=0` and re-reads
540 MiB every token. Setting it is the single biggest decode knob.

| Config | prompt ms/tok | gen ms/tok | gen tok/s |
|---|---|---|---|
| no decode window (`hit=0`) | 328.8 | 415–435 | 2.3–2.4 |
| window 64 + lookahead depth 8 | 136.3 | 191–217 | 4.6–5.2 |
| window 64 + lookahead, `SKIP_READ=1` | 63.8 | 139.7 | 7.16 |
| `SKIP_READ=1`, no window | 63.8 | 157.5 | 6.35 |

Peak RSS with window 64: **7524 MiB** of 15 GiB (`VmHWM`).

**Run-to-run spread is ~10%.** The same binary and environment produced 191.2, 196.1, 210.8 and
216.7 ms/token across four runs of the identical 250-token prompt. Any difference below ~10% in this
document is not a result — it is noise, and the window sweep in §4 is only interpretable because
it moved a counter (misses) by 21% while the clock did not move at all.

Two numbers matter more than the rest:

- **Compute alone caps B=1 decode at 7.16 tok/s.** With all expert I/O removed a token still costs
  139.7 ms. Reaching 20 tok/s (50 ms/token) needs a 2.8× compute win or speculative accepts; I/O can
  never be the whole answer.
- **The decode cache is worth ~2.1×** (2.44 → 5.0 tok/s), and it enlarges residency: 72 slots/layer
  (64 cache + 8 prefetch) × 40 layers = 2560 slots ≈ 4320 MiB. That is why peak RSS is 7.5 GiB
  rather than the 1.5 GiB core + 640-slot bank the naive budget suggests.

Prefill, same weights, `-b 512 -ub 512`, 784-token prompt:

| | |
|---|---|
| Prompt eval | **18.19 tok/s** (54.98 ms/token) |
| Expert reads | 6006 over 2 ubatches, 10135 MiB total = 12.9 MiB/token |
| `pread` total | 29276 ms of 43102 ms wall — **68% of prefill is expert I/O** |

Prefill reads 6.7× fewer bytes per token than decode (12.9 vs 57.6 MiB) because 512 tokens in one
ubatch reuse the same expert rows. Prefill is therefore not a byte problem either — at 68% of wall
it is the read latency of ~128 separate 1.69 MiB reads per layer, i.e. the §4 geometry.

## 4. Expert read geometry: volume levers exhausted

Steady-state decode over 250 tokens: **34 expert reads per token, 57.6 MiB**, each read a separate
1.69 MiB `preadv` (`miss=8503 bytes=14348.8 MiB` over 249 steps). That is 0.85 reads per layer, so
the merge scanner has nothing to merge: `avg_run = 1.00`, `max_run = 2`.

This is much smaller than the 540 MiB/token in §2 because the window keeps 89% of requests resident.
Two I/O levers were then tried and both are now closed:

**Lever 1 — reorder experts for coalescing.** The objective is exact: for one request set S,
`runs(S) = |S| − #{adjacent pairs both in S}`, so summed over requests, minimising runs is a
maximum-weight Hamiltonian path on `w(i,j)` = co-request count. The router moves with the weights
(the same row permutation of `ffn_gate_inp.weight`), so the model stays bit-identical — that part
verified cleanly, identical md5 output after reordering. Reordering was then optimised on 9960 real
per-token request sets: predicted `avg_run` 1.028 → **2.389**, predicted syscalls to 43%.

Measured: `avg_run` 1.00 → **1.05**, syscalls to 95%, throughput unchanged. The prediction was
right about the request sets and wrong about the merge input: **`accumulate_runs` only sees misses,
not requests.** At 0.85 misses per layer there is no adjacency to exploit, whatever the ordering.
Reverted; the files round-trip exactly (single-layer md5 verified both directions).

**Lever 2 — a bigger window.** More resident experts means fewer misses:

| window | misses (250 tok) | bytes | gen tok/s |
|---|---|---|---|
| 64 | 8503 | 14348.8 MiB | 5.23 |
| 96 | 6738 | 11370.4 MiB | 5.16 |
| 128 | 6690 | 11289.4 MiB | 5.16 |

The window cuts misses by 21% and bytes by 21%, and the clock does not move. Warm cache at W=128
costs ~12 GiB of the 15 GiB, so 96 is the sane choice; W=64 is equally fast at 7.5 GiB.

**Conclusion: the decode I/O volume levers are exhausted.** Bytes, syscalls and hit rate have all
been pushed until changing them no longer changes the clock. But I/O still occupies ~44 ms of the
199 ms token as `MAP_CUSTOM1/2` graph nodes (§9) — that is a *placement* problem, not a volume one:
the remaining reads need to be hidden behind compute, which is what lookahead already starts doing.
The gap to 20 tok/s is in compute and in that hiding, not in the byte budget.

## 5. LES repack

```sh
python3 tools/moe/experts.py extract \
  --model MiniCPM-V-4_7-35B-A3B-Q4_0.gguf \
  --out-dir experts-q4 --force
python3 tools/moe/strip_experts.py \
  --model MiniCPM-V-4_7-35B-A3B-Q4_0.gguf \
  --experts experts-q4 \
  --out MiniCPM-V-4_7-35B-A3B-Q4_0-les-core.gguf
```

Run with:

```sh
export LD_LIBRARY_PATH=/home/bianbu/workspace/llama.cpp-omni/build-smt/bin:$LD_LIBRARY_PATH
export LLAMA_MOE_LOOKAHEAD_PREFETCH=1
export LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=8
export LLAMA_MOE_DECODE_WINDOW=64     # unset = OFF, not auto
export LLAMA_MOE_IO_THREADS=4

llama-cli -m les-core-real.gguf \
  --moe-experts experts-q4-real --moe-slot-bank 640 \
  -t 8 --mmap -p "..." -n 64
```

LES knobs (env, from omni `llama-moe-slot.cpp`):

| Env | Role |
|---|---|
| `LLAMA_MOE_LOOKAHEAD_PREFETCH=1` | enable cross-layer expert prefetch |
| `LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH` | layers ahead (8 measured) |
| `LLAMA_MOE_DECODE_WINDOW` | resident expert cache width; **unset disables the cache** |
| `LLAMA_MOE_WINDOW_MAX_ROWS` | rows the window serves; must be ≥ `n_max+1` for spec verify |
| `LLAMA_MOE_IO_THREADS` | expert preadv workers (default 4) |
| `LLAMA_MOE_MATMUL_SPLIT` | overlap compute of hit experts with miss loads |
| `LLAMA_MOE_SWEEP` | dump the real expert set of every layer and step (used to derive §4) |
| `LLAMA_MOE_EXPERT_HIST` | dump a `(40 x 256)` uint64 routing histogram for the run |
| `GGML_OP_PROFILE` | per-op wall clock + node-barrier total, printed at exit (§9) |

`LLAMA_MOE_SWEEP` writes `L<layer> E:<ids> P:<ids>` per step; `LLAMA_MOE_EXPERT_HIST` writes
`EXPH`, layer count, expert count, then the counts as little-endian uint64. Both were added for the
§4 analysis and stay in the tree, env-gated and off by default.

Tooling added alongside them:

| Script | Role |
|---|---|
| `scripts/derive_expert_order.py` | turns a sweep into a per-layer permutation (max-weight path, §4) |
| `scripts/apply_expert_order.py` | applies or reverts that permutation to the layer files and the router |
| `scripts/dump_gguf_shapes.py` | prints GGUF metadata and per-layer tensor shapes/types |

## 6. IME2 expert repack (works, measured)

LES expert slices were converted offline from plain Q4_0 into SpacemiT's `q4_0 32x256` interleaved
layout (`scripts/repack_ime2_experts.py`). The transform is a byte permutation: 589824 B per family
in, 589824 B out, so `expert_stride` (1769472) and slot geometry are untouched.

Validated byte-for-byte against the reference C++ kernel
(`repack_q4_0_to_q4_0_256_32_bl_ref` + `make_block_q4_0x32`) compiled standalone.

Engine side, three changes were needed:

1. `is_spacemit_weight()` — a tensor is SpacemiT's if its **root** (`view_src` chain) lives on
   `CPU_RISCV64_SPACEMIT` or carries SpacemiT traits. Views do not inherit `extra`, so the chain
   must be walked.
2. `ggml_backend_dev_attach_tensor_traits` proc address — lets `create_expert_tensor_from_manifest`
   attach traits to tensors whose content arrives later via `preadv` (the loader's repack step never
   runs for them).
3. Expert tensors stay on the alloc-only buft; only the traits are attached.

On the zero-weight placeholder this was worth 1.5 → 3.7 tok/s decode (generic
`ggml_vec_dot_q4_0_q8_0` vs `gemm_kernel_i8i4_hp`). With real weights the same path is what
produces the 5.0 tok/s in §3.

Note on TCM: `/dev/tcm_sync_mem` is absent, so `tls_context.tcm_buffer == nullptr` and the
`MUL_MAT_ID` fast path at `ime.cpp:729` never runs. That path additionally requires
`valid_ep_count == n_as`, which B=1 (8 selected of 64 slots) can never satisfy. Both conditions
would have to change before TCM staging helps decode.

## 7. The downloaded file was a zero-filled placeholder (resolved)

The first Q4_0 download contained no weights — truncated at 20 MB and sparse-allocated to the
nominal size. Evidence, before the fix:

| Tensor | Shape | Type | non-zero sampled |
|---|---|---|---|
| `token_embd.weight` | 2048 × 248144 | Q4_0 | **0 / 20001** |
| `output_norm.weight` | 2048 | F32 | **0 / 8192** |
| `blk.0.attn_norm.weight` | 2048 | F32 | **0 / 8192** |
| `blk.0.ssm_a` | 32 | F32 | **0 / 128** |
| `blk.0.ffn_gate_inp.weight` | 2048 × 256 | F32 | **0 / 20165** |
| all 40 `layer_*.bin` expert files | 453 MB each | Q4_0 | **0 / 454348** |

Independent confirmation on another machine and engine: vanilla upstream `llama.cpp` (macOS, Metal
off) reported **PPL = 248144.0000** over 11 chunks — exactly `n_vocab`, the signature of uniform
logits. `LLAMA_MOE_SKIP_READ=1` produced byte-identical text to a normal run, because the slots were
already zero.

Fix: re-download with 16-connection `aria2c`, verify SHA256 against the publisher's
`17887870a621fbb9b39bd468cea4456d975e17e44cd019b05b5b2b6552f14880`, confirm 98.99% of sampled bytes
non-zero, then re-run extract → repack → strip. Inference now produces coherent output
(`"The capital of France is Paris."`), so **every performance number in this document is from real
weights**. Any number predating this section was measured on zero weights and is void.

## 8. Falsified / limits

Each entry is a hypothesis that was implemented and measured, not a guess.

| Hypothesis | Result |
|---|---|
| The 18.6% libgomp share is barrier overhead worth attacking | **No.** Barrier = 3.9% of the token (1935 / 49725 ms), and the primitive costs 0.39 µs. The perf share is spinning threads sampled while other threads work. `OMP_WAIT_POLICY=active` + `GOMP_SPINCOUNT=3e8` measured 192.5 ms vs a 190.8 ms baseline, i.e. nothing. |
| Reorder experts inside each layer file so co-requested ones are adjacent, and permute `ffn_gate_inp` rows with them, so `merge-scan` can coalesce | **Prediction 2.39 avg_run, measured 1.05.** The model stays bit-identical (output md5 unchanged), so the transformation is sound, but the merge input is the **miss** set, not the request set, and steady state has only 0.85 misses per layer. No adjacency exists to exploit. Reverted. |
| A bigger decode window cuts decode time by cutting bytes | **Not measurably.** W=96 removes 21% of misses and bytes; gen time stays inside the 10% noise band. Bytes are not what costs the 200 ms. |
| Partition `MUL_MAT_ID` by **expert** instead of by column block, so each of 8 threads owns one expert and computes all 512 columns | **No effect.** 211.38 ms/token vs 211.35 baseline. The MoE kernel is bound by its inner dequant + `vmadot` stream, not by GEMM invocation count or throwaway `b_col` staging. Reverted. |
| Vectorize `ssm_conv` inner loop with `vlse32` strided column loads (4 taps × VFMACC) | **Negative.** 261.36 ms/token vs 214.74. The 16-byte-strided gather costs more than the scalar 4-tap MACs it replaces. Reverted. §9 then showed why no kernel rewrite can work yet: the scalar loop is **3.1 µs standalone and 502 µs in-engine**, so the bottleneck is the memory behaviour, not the instruction mix. |
| `INNER_BLK_LOOP754` (33.6% of decode) is the Q6_K LM head, the model's only Q6_K tensor | **False.** In prefill the same symbol drops to 16.0% while `ssm_conv` rises to 32.9%, so it does not scale with vocabulary. The op-level budget (§9) then pinned it down: it is the IME2 Q4_0/Q6_K GEMM inner loop in general, and dense `MUL_MAT` (33%) is most of it while routed `MUL_MAT_ID` is 13%. |
| TCM staging accelerates B=1 expert GEMM | **Unreachable.** `/dev/tcm_sync_mem` missing ⇒ `tcm_buffer == nullptr`; the fast path also demands `valid_ep_count == n_as`, false at 8-of-64. |
| Leaving `LLAMA_MOE_DECODE_WINDOW` unset lets the engine pick a sane window from the bank | **False.** Unset disables the cache: `hit=0`, 540 MiB/token, 2.3–2.4 tok/s. |
| Lowering `-t` to reduce OpenMP barrier cost | **Crash.** `ggml_backend_cpu_riscv64_spacemit_set_numa_thread_affinity` aborts on any thread count other than 8, because the prefer-core mask is `0xff00`. |
| Monolithic Q4_0 resident decode | Impossible on 15 GiB (19.7 GB file); never run. |

## 9. Where the token actually goes (op-level budget)

Perf symbol attribution was misleading for this workload, because the IME2 GEMM inner loop and the
SSM kernels get inlined into shared symbols. The honest budget comes from timing each graph node on
thread 0 (`GGML_OP_PROFILE=1`, added in `ggml_graph_compute_thread`).

250 tokens, window 64 + lookahead, real I/O, 8 threads, total 49724.7 ms = **199 ms/token**:

| Op | calls/token | ms/token | share | µs/call |
|---|---|---|---|---|
| `MUL_MAT` (dense) | 431 | **66.2** | **33.3%** | 153.5 |
| `MAP_CUSTOM2` (LES install, lookahead) | 39 | **34.0** | **17.1%** | 874 |
| `MUL_MAT_ID` (routed experts) | 120 | **26.4** | **13.3%** | 218.8 |
| `GATED_DELTA_NET` | 30 | 16.4 | 8.3% | 545.8 |
| `SSM_CONV` | 30 | 14.8 | 7.4% | 491.5 |
| `MAP_CUSTOM1` (LES install, sync) | 1.3 | 9.8 | 4.9% | **7435** |
| `CPY` | 120 | 6.6 | 3.3% | 54.6 |
| `GET_ROWS` | 163 | 5.5 | 2.8% | 34.1 |
| `UNARY` | 171 | 3.3 | 1.7% | 19.3 |
| `ARGSORT` | 79 | 2.0 | 1.0% | 25.3 |
| `CONCAT` | 30 | 1.7 | 0.9% | 57.4 |
| `RMS_NORM` | 192 | 1.0 | 0.5% | 5.4 |
| `FLASH_ATTN_EXT` | 10 | 1.1 | 0.5% | 106.2 |
| **node barriers** | ~600 | **7.7** | **3.9%** | — |

Three corrections to the earlier perf reading:

1. **Barriers are 3.9%, not 18.6%.** A spin barrier on this board costs **0.39 µs** (microbenchmark,
   8 threads, 100k iterations), and the measured node-barrier total is 1935 ms of 49725 ms. Perf
   attributed 18.6% to libgomp because a spinning thread still gets sampled — that is waiting time
   belonging to other threads' work, not barrier overhead. `OMP_WAIT_POLICY` and `GOMP_SPINCOUNT`
   were swept and stayed inside the noise band, consistent with a barrier that is already cheap.
2. **`INNER_BLK_LOOP754` is the IME2 Q4_0 GEMM inner loop in general, not the routed-expert kernel.**
   Dense `MUL_MAT` is 33% and routed `MUL_MAT_ID` is 13%, so the symbol is mostly dense work.
3. **The routed experts are not the main cost.** They are 13%; the dense core is 33%.

### Why the dense 33% is close to irreducible

The dense core is 1.595 GB, of which `token_embd` (0.417 GB) is touched one row at a time. The
remaining ~1.18 GB is streamed once per token by the dense matmuls. 66.2 ms for ~1.18 GB is
**≈ 18 GB/s effective, against a 24–27 GB/s measured DRAM stream** — so dense `MUL_MAT` is a
bandwidth problem, and the only lever left there is reading fewer bytes.

### The SSM anomaly: 15.6% of the token, 80x more than its arithmetic

`SSM_CONV` and `GATED_DELTA_NET` are 30 calls each per token (one per recurrent layer) and cost
**501.8 + 556.0 µs**, i.e. **31.7 ms/token**. Neither is doing much arithmetic:

| Measurement | Value |
|---|---|
| `SSM_CONV` with its row loop | **501.8 µs/call** |
| `SSM_CONV` with the row loop disabled (`SSM_CONV_NOOP`) | **2.3 µs/call** |
| Same loop standalone, 8 persistent threads, 2 spin barriers | **3.1 µs** |
| 8192 MACs/thread at 1.6 GHz, if compute-bound | ~5 µs |
| Measured cost per MAC in-engine | **61 ns ≈ 100 cycles** |

Runtime geometry (`nc=4 ncs=5 nr=8192 n_t=2 n_s=1 nth=8 ir=1024`) confirms 8192 MACs per thread, and
the code itself asserts contiguity (`GGML_ASSERT(src0->nb[1] == src0->ne[0]*sizeof(float))`, measured
`nb1 = 20 B = 5 floats = ncs*4`). So the loop reads two contiguous 40 KB streams; nothing about it
justifies 100 cycles per MAC.

Four causes were eliminated by measurement:

| Cause | Test | Result |
|---|---|---|
| Op fusion swallowing neighbours | `GGML_CPU_DISABLE_FUSION=1` | 491.3 µs vs 491.5 µs — unchanged |
| Expert streaming evicting the buffers | `LLAMA_MOE_SKIP_READ=1` | `SSM_CONV` unchanged at 502.0 µs while `MAP_CUSTOM1` fell 5266 → 313 µs |
| Denormal inputs trapping to a slow path | standalone loop fed `1e-41` values | 3.1 µs; the core flushes denormals to zero |
| Thread spawn / dispatch | persistent-thread benchmark | spawn excluded, 3.1 µs |

What is left is that each load misses and the `sumf` dependency chain plus the runtime-valued `nc`
prevent the 8 loads per row from overlapping — 100 cycles per MAC is one DRAM latency per load.

That diagnosis pointed at two rewrites: software prefetch across `i1`, and splitting the row into
independent accumulator chains. Both were built and measured, and the answer is more specific than
the prediction. §12 has the numbers: prefetching and multi-accumulator interleaving leave the kernel
at 502 µs, and the only change that moves it is unrolling the four taps to a compile-time bound,
which drops it to 321 µs and changes the summation order.

This is also why the earlier `vlse32` rewrite regressed (§8): it widened the vector while leaving
the memory behaviour alone.

### Where the real headroom is

| Target | ms/token | Note |
|---|---|---|
| `GATED_DELTA_NET` + `SSM_CONV` | **31.2** | 556 and 502 µs per call for 30 calls each. Not arithmetic-bound — see above. |
| LES install nodes (`MAP_CUSTOM1/2`) | **43.8** | Real expert I/O (`pread`) surfaced as graph nodes. `SKIP_READ` drops them to 0.4% + 1.5%, so this is exposure, not volume; hiding it fully is the §4 problem. |
| Node barriers | 7.7 | Ceiling is ~4% of the token even if driven to zero. |
| Dense `MUL_MAT` | 66.2 | Bandwidth-bound; needs fewer bytes, not a better kernel. |

Prefill profile (512-token ubatch) for contrast:

| Symbol | Share |
|---|---|
| `ggml_compute_forward_ssm_conv` | **32.9%** |
| `INNER_BLK_LOOP754` | 16.0% |
| `forward_concat<int>` | 10.8% |
| `ggml_vec_dot_f32` | 10.7% |
| `_KsubBLK_LPST977` | 7.6% |
| `ggml_compute_forward_gated_delta_net` | 4.2% |
| `repack_q6_k_to_q8_0_32_bl_ref` | 3.3% |

Prefill's top cost is the scalar SSM conv, and prefill runs it over 512 rows instead of 1 — the same
unoptimised kernel that costs 15 ms/token in decode costs a third of prefill. Any SSM work pays
twice.

## 10. DSpark: blocked, not slow

The draft artifact is a **draft head, not a model**: `tensors=62`, `architecture=dflash`,
`dflash.block_count=5`, no `token_embd`, and `markov_w1/w2` at 256 × 248144. It expects to borrow
the target model's embeddings through a paired context.

Both attempts fail in the loader:

| Attempt | Error |
|---|---|
| `llama-completion -md …` | `error: invalid argument: -md` — that binary is built without speculative params |
| `llama-cli -md … --spec-type draft-dspark` | `[spec] failed to measure draft model memory: failed to create llama_context from model` |
| `llama-cli -md … --spec-type draft-dflash` | `failed to initialize the context: dflash requires ctx_other to be set (this warning is normal during memory fitting)` |

`ctx_other` is the target context. So enabling DSpark is an integration task — create the draft
context *attached to* the target context instead of standalone — not a tuning task. Both runs
otherwise hang until timeout, so no DSpark throughput figure exists. The earlier 2.6 tok/s at
`n_max=5` came from the zero-weight placeholder and is void (§7).

The design constraint that remains true: verification widens the per-step expert union, so accepts
must outrun the extra reads. At the §3 numbers, a round costs ~200 ms; 20 tok/s needs 4 accepts per
round.

## 11. Model geometry (from the real GGUF)

| Field | Value |
|---|---|
| `block_count` | 40 |
| `full_attention_interval` | 4 |
| `attention.recurrent_layers` | 40 bools `[T,T,T,F,…]` — **30 recurrent + 10 full attention** |
| `embedding_length` | 2048 |
| `attention.head_count` / `head_count_kv` | 16 / 2 |
| `attention.key_length` / `value_length` | 256 / 256 |
| `rope.dimension_count` / `dimension_sections` | 64 / `[11, 11, 10, 0]` |
| `expert_count` / `expert_used_count` | 256 / 8 |
| `expert_feed_forward_length` (routed and shared) | 512 |
| `ssm.inner_size` / `state_size` / `group_count` / `conv_kernel` / `time_step_rank` | 4096 / 128 / 16 / 4 / 32 |
| `output.weight` | Q6_K, 2048 × 248144 (the model's only Q6_K tensor) |
| `token_embd.weight` | Q4_0, 2048 × 248144 |
| Top-k / vocab | `top_k = 20`, vocab 248144 |

Layer 0 (recurrent), shapes as `(ne0, ne1)`:

| Tensor | Shape | Type |
|---|---|---|
| `attn_qkv.weight` | 2048 × 8192 | Q4_0 |
| `attn_gate.weight` | 2048 × 4096 | Q4_0 |
| `ssm_conv1d.weight` | 4 × 8192 | F32 |
| `ssm_out.weight` | 4096 × 2048 | Q4_0 |
| `ssm_alpha.weight` / `ssm_beta.weight` | 2048 × 32 | Q4_0 |
| `ssm_a` / `ssm_dt.bias` | 32 | F32 |
| `ssm_norm.weight` | 128 | F32 |
| `ffn_gate_shexp.weight` / `ffn_up_shexp.weight` | 2048 × 512 | Q4_0 |
| `ffn_down_shexp.weight` | 512 × 2048 | Q4_0 |
| `ffn_gate_inp.weight` | 2048 × 256 | F32 |

The shared-expert FFN is narrow (512 vs the 2048 hidden), so it is 0.155 GB total and stays resident;
it is not a plausible place to find time.

## 12. The SSM row loop: three rewrites, one that is faster

§9 left a prediction that prefetching across `i1` or running four accumulators would recover the
missing time in `ggml_compute_forward_ssm_conv_f32`. Three versions of the row loop were built on the
board and measured with `GGML_OP_PROFILE=1`. Kernel cost per call is the reliable signal; end-to-end
per-token latency on this board drifts ±10% between identical runs, which is larger than the effect
being chased (see §12.3).

Runtime geometry is fixed at `nc=4 ncs=5 nr=8192 ir=1024`, so each thread owns 1024 rows and each row
is a four-tap dot product with a stride of five floats.

### 12.1 The three versions

| Version | Statement order per row | `SSM_CONV` µs/call | Bit-exact |
|---|---|---|---|
| Generic loop (baseline) | `sumf += s[i0]*c[i0]`, `i0 < nc` at runtime | **501.8** | reference |
| Four rows interleaved, inner loop still `i0 < nc` | unchanged, rows interleaved | 524.1 | **yes** |
| Four taps unrolled to a literal bound, four rows in flight | unchanged, rows interleaved | **321.5 – 323.5** | **no** |
| Cross-`i1` software prefetch added to the interleaved version | unchanged | 502 (no change) | yes |

The interleaved-but-rolled version is bit-exact and buys nothing: with `nc` a runtime value the inner
loop stays rolled, so the four loads of a row still issue one per loop iteration and the four
accumulator chains never get independent work in flight. The compiler emits a serial `fmadd.s` chain
per row, and there is exactly one such chain per row whether the rows are interleaved or not.

Unrolling the taps to a literal bound is what changes the instruction schedule. With no loop overhead
and no runtime trip count, sixteen independent loads are visible to the scheduler and the kernel
drops to 321 µs, a 1.56× improvement on the op.

### 12.2 Why the fast version cannot be used

The unrolled version does not reproduce the reference output. Both a rolled loop and an unrolled
literal sequence accumulate `sumf` in the same source order, and gcc at `-O3` with
`-march=rv64gcv_zfh_zvfh…` and no `-ffast-math` is free to contract and vectorise the unrolled block,
which performs the four products as a vector with a different reduction. The result differs in the
last bits, a greedy decode then picks a different token, and from that point the run follows a
different expert-routing path.

The pipeline itself is deterministic, so this is the patch and not the harness: two runs of the
unrolled build both produce md5 `1e498dcd1e77c0359e42beba866f1b6a` for `n=60`, and two runs of the
generic build both produce `538a01ea67932df3700293ec90255be0`.

| Build | md5, `n=60`, same prompt and seed |
|---|---|
| Generic loop | `538a01ea67932df3700293ec90255be0` |
| Taps unrolled, four rows | `1e498dcd1e77c0359e42beba866f1b6a` |

### 12.3 What the divergence costs end to end

Because routing changes, the per-token latency of the fast build measures a different workload:

| Build | `SSM_CONV` µs/call | ms/token | decode miss total | bytes read |
|---|---|---|---|---|
| Generic loop | 501.8 | **192.4 – 193.2** | — | — |
| Taps unrolled | 321.5 | 211.7 | — | — |
| Taps unrolled, second sample | 323.5 | 260.9 | 7322 | 12.36 GiB |

The 5.4 ms/token that the kernel saves (30 calls × 180 µs) is smaller than the routing swing: the
unrolled build's two sampled paths were 19 ms and 68 ms slower per token than the generic build. Both
samples landed on worse paths, which is a sample of two and not a general claim about divergent
routing; what it does establish is that per-token decode cost is set by which experts get hit, and
that quantity moves by more than any kernel inside the SSM layer.

Recorded miss shape from the second sample (`avg over 119 steps`): layer 0 and layer 1 carry 4.23 and
4.65 misses per layer, the rest sit between 0.55 and 1.81, mean 1.06. That matches §4's picture of a
decode cache that has already collapsed adjacency, and it means `avg_run` stays at 1.00 with no
extended runs to merge.

### 12.4 Consequences for the target

The SSM pair is 31.2 ms of a 192 ms token. Holding everything else fixed, a 1.56× SSM conv kernel is
worth 5.4 ms, taking the token to 187 ms, or 5.35 tok/s. The decode target is 20 tok/s, which is
50 ms, so the levers measured across §4, §8, §9 and §12 have this shape:

| Lever | Cost today (ms) | Worth | tok/s with only this lever |
|---|---|---|---|
| SSM conv, unrolled (not usable, changes output) | 14.8 | −5.4 | 5.35 |
| `GATED_DELTA_NET`, same structure | 16.4 | −16.4 | 5.68 |
| Node barriers | 7.7 | −7.7 | 5.42 |
| Dense `MUL_MAT` | 66.2 | bandwidth-bound, needs fewer bytes | — |
| LES install nodes | 43.8 | exposure, hidden only with better overlap | — |

Stack these and the arithmetic is bounded by §3's zero-I/O floor of 139.7 ms. Take that floor, which
already pretends expert reads are free, and then delete the entire SSM pair (31.2 ms) and every node
barrier (7.7 ms) from it: 139.7 − 31.2 − 7.7 = 100.8 ms, or 9.9 tok/s. That is a bound built out of
two impossible assumptions at once, and it is still half of the 50 ms that 20 tok/s needs.

So the target is not reachable by deleting work inside one token. It needs more than one accepted
token per round, which is what DSpark does and what §10 says is blocked on integration rather than
speed. That places DSpark ahead of any further SSM micro-optimisation.

## 13. Prefill: what length costs, and where 200 tok/s would sit

§3 had one prefill point (784 tokens, `-b 512 -ub 512`). Three more were measured on the real
weights with the decode cache off, so the length dependence can be separated from everything else.

| tokens | ubatch | ms/token | tok/s | wall | expert `pread` | bytes/token |
|---|---|---|---|---|---|---|
| 784 | 512 | 54.98 | 18.19 | 43.1 s | 29.3 s (68%) | 12.9 MiB |
| 2060 | 4096 | 55.54 | 18.00 | 114.4 s | 14.9 s (13%) | 7.1 MiB |
| 4102 | 4096 | 57.06 | 17.53 | 234.1 s | 15.3 s (6.5%) | 3.6 MiB |
| 8637 | 10240 | **66.91** | **14.95** | 577.9 s | 15.4 s (**2.7%**) | **1.74 MiB** |

Two things fall out.

**Prefill is not an I/O problem past a few hundred tokens.** The 68% figure in §3 belongs to a
784-token ubatch of 512, where every expert row is read for a couple of hundred tokens of work. At
10k the reads are 15.4 s of 577.9 s, because 8637 tokens amortise the same expert rows down to
1.74 MiB/token — 33× less than decode's 57.6. Quoting §3's 68% as "prefill is expert-I/O bound"
would be wrong at the length actually being targeted.

**The length-dependent part is small and quadratic.** Subtracting the shortest run's 54.98 ms:

| tokens | Δ ms/token | Δ / n² |
|---|---|---|
| 2060 | 0.56 | 1.32e-7 |
| 4102 | 2.08 | 1.24e-7 |
| 8637 | 11.93 | 1.60e-7 |

The ratio is flat, so `ms/token ≈ 55.0 + 1.4e-7·n²`. The quadratic term is the 10 full-attention
layers; it contributes 12 ms of 67 ms at 10k, i.e. 18%. **The other 55 ms is length-independent**,
and it is the same per-token work decode pays. The last row also raises ubatch from 4096 to 10240,
so part of its 1.6e-7 is that change rather than length; the two middle rows share a ubatch and are
the cleaner pair.

### 13.1 200 tok/s at 10k is 100% of the measured engine

Prefilling 8637 tokens at 200 tok/s takes 43.2 s. The active work is ~3.0 GMAC/token (about 2.5
G from the 40 layers plus 0.5 G for the LM head), so 25.9 TMAC in 43.2 s is **600 GMAC/s**.

That is exactly the IME2 issue rate `probe_hp_peak.cpp` measured on this board: 338.5 GMAC/s across
eight A100 cores plus ~260 on X100, 600 total, and the 10K Q4_0 GEMM of the 2B model already runs at
96% of it. So the prefill target is not "a faster kernel" — it is a demand for **100% engine
utilisation for the whole 43 seconds**, with zero memory stalls.

Measured today: 25.9 TMAC in 577.9 s is **44.8 GMAC/s, 7.5% of the engine**. There is 13× of headroom
to the wall and the target sits on the wall. A realistic landing of 50–70% would be 100–130 tok/s at
10k, which is 5–7× faster than now and still short of 200.

This is the same shape as the decode conclusion in §12.4: both targets are set at the hardware
limit rather than near it.

### 13.2 Why the SSM conv cannot be fixed by hand-unrolling: it is a reduction chain

§12 assumed the generic loop was a serial `fmadd` chain and that unrolling to a literal tap count
would let the loads overlap. Disassembling the built kernel shows otherwise.

The generic loop compiles to `vmul.vv` followed by **`vfredosum`** — gcc vectorises across the four
taps and uses an *ordered* reduction, which is what makes it bit-exact with a sequential sum. The
hand-written version compiles to scalar `fmadd.s`. `fma(a,b,c)` rounds once where `round(a*b)+c`
rounds twice, so the two orders disagree in the last bits even though both walk tap0→tap3.

That also explains the earlier confusion: the four-row interleave never changed the reduction, and
`no-tree-vectorize` on its own did not change the answer either — 1e498dcd both ways. What changes
the answer is fma versus mul-then-add, and `-ffp-contract` cannot be set through
`__attribute__((optimize(...)))`: the rebuilt helper still held all 28 `fmadd.s`.

| Build | Helper fp instructions | md5 (n=60) |
|---|---|---|
| Generic | `vmul.vv` + `vfredosum` | `538a01ea67932df3700293ec90255be0` |
| 4 rows, `no-tree-vectorize` | 28 × `fmadd.s` | `1e498dcd1e77c0359e42beba866f1b6a` |
| 4 rows, `no-tree-vectorize`,`fp-contract=off` | 28 × `fmadd.s` (attribute ignored) | `1e498dcd1e77c0359e42beba866f1b6a` |

Isolated microbenchmarks do not predict the engine here: a standalone program matching the same
source shape reported 0/1024 differing rows between the two orders, because at file scope gcc
contracted both and the comparison was between two identical mistakes.

The fix follows from the instruction mix rather than from the source. `vfredosum` is a serial
4-deep chain per row and there are 1024 rows per thread, which is the 500 µs. Vectorising across
**rows** instead of across taps removes it: four `vlse32` gathers (stride `ncs`) plus three
`vfadd.vv` accumulate each lane over its four taps in tap order, so it is both bit-exact and free of
the reduction chain. That is the next attempt, and it has to be written with intrinsics
(`__riscv_vfmul` then `__riscv_vfadd`) precisely because intrinsics cannot contract.

## 14. Cross-row RVV SSM conv: 4.66x on the kernel, bit-exact, and it holds in prefill

§13.2 ended with the diagnosis that the generic loop's `vfredosum` is a serial four-deep chain per
row, and with the conclusion that the right fix is to vectorise across rows rather than across taps.
That kernel is now in `spacemit/ssm_conv_rvv.cpp` and dispatched from
`ggml_compute_forward_ssm_conv_f32` for `nc == 4`.

### 14.1 Why it is bit-exact by construction

Lane `j` owns row `j`. It computes `p0..p3`, one rounded multiply per tap, then adds them with three
rounded adds in tap order. Nothing is reduced across lanes, so the tap order that the generic loop
implements survives exactly.

The multiply and the add have to stay separate instructions. Writing the same source without care
lets gcc contract `a*b + c` into `fma`, which rounds once instead of twice, and that is the whole
difference recorded in §13.2. So `ssm_conv_rvv.cpp` is compiled with `-ffp-contract=off`, set through
`set_source_files_properties` for that one file. Applying the flag to `ops.cpp` would change every
other operator in it; applying it through `__attribute__((optimize(...)))` does nothing at all, which
§13.2 measured.

The built kernel is, instruction for instruction:

    8 x vlse32.v   gather one tap across rows, stride ncs / 4
    4 x vfmul.vv
    3 x vfadd.vv
    1 x vse32.v

No `vfmacc`, no `vfredosum`. Two runs produce md5 `538a01ea67932df3700293ec90255be0`, the same
reference hash the generic build produces.

### 14.2 Decode, interleaved A/B

Run-to-run drift on this board is larger than the effect, so the two builds were alternated twice
rather than measured once each:

| rep | build | `SSM_CONV` | op-profile total | ms/token | tok/s |
|---|---|---|---|---|---|
| 1 | generic | 502.7 µs | 28913.8 ms | 228.03 | 4.39 |
| 1 | RVV rows | **107.9 µs** | 26946.8 ms | 212.40 | 4.71 |
| 2 | generic | 502.2 µs | 28654.5 ms | 225.12 | 4.44 |
| 2 | RVV rows | **107.7 µs** | 27424.3 ms | 216.23 | 4.62 |

Kernel 4.66x, end to end 5.5%. `SSM_CONV` falls from 14.8 ms/token to 4.0 ms/token, so the 11.8 ms
of kernel time saved and the 12.3 ms/token of wall time saved agree.

The absolute ms/token here is ~226 and not §3's 192, because the board was running hotter during this
session. That is why the pair is interleaved: only the ratio is meaningful.

### 14.3 Prefill, 10k, identical workload

    prefill #2 tok=8637 used=8 layers=40 unique/l=223 miss=8903 hit=0 pack=40/40 nth=8
    pread_wall=15215ms bytes=15024MiB par=7.91

Identical to the run before the patch (`pread_wall=15390ms bytes=15024MiB par=7.92`), so the comparison
is clean:

| 10k prefill | ms/token | tok/s | wall |
|---|---|---|---|
| generic | 66.91 | 14.95 | 577.9 s |
| RVV rows | **54.52** | **18.34** | **470.9 s** |

**18.5% of prefill wall time, 107 s, for a 12.4 ms/token saving.** The per-token saving nearly matches
decode's 11.8 ms, which makes sense: the op is per-row finite work and the row count per token does
not change between the two modes.

### 14.4 What this does and does not move

| | before | after |
|---|---|---|
| 10k prefill | 14.95 tok/s | 18.34 tok/s |
| 10k prefill, GMAC/s | 44.8 | **55.0** |
| share of the 600 GMAC/s IME2 peak | 7.5% | **9.2%** |
| distance to 200 tok/s | 13.4x | **10.9x** |

The kernel was the single largest prefill op and it is now 4.66x faster, and the target is still
10.9x away. That is the useful part of this result: removing the biggest non-GEMM consumer of prefill
time barely changes the answer, which confirms §13.1 — the 200 tok/s figure is not reachable by
shortening any individual op, it needs the 43 seconds to run at the engine's issue rate.

## 15. CONCAT was 13.6% of prefill, and it is not the concat in ops.cpp

The 4k prefill profile after §14 showed `CONCAT` at 25.3 s of 185.8 s, 281 ms per call. A concat
only copies, and the model's tensors do not add up to 281 ms of copying per call, so the cost had to
be in the access pattern.

### 15.1 Two wrong turns before the right one

The first patch went into `ggml_compute_forward_concat_any` in `ops.cpp`. It never ran: F32 concat
dispatches to `ggml_compute_forward_concat_f32`. The second patch went into that one and still never
ran, because the SpacemiT backend intercepts the op before `ops.cpp` is reached —
`ggml-cpu/spacemit/ime.cpp` routes `GGML_OP_CONCAT` with `dim == 0` and F32 to
`spacemit_kernels::rvv::forward_concat<int32_t>`. That symbol is the `forward_concat<int>` row in
§9's prefill profile, 10.8% then.

The way to tell was not to keep guessing at shapes but to print them. `GGML_CONCAT_DIAG=1` gives

    concat-fast ne0=5 ne1=8192 | s0 ne=(3,8192) nb=(4,12) | s1 ne=(2,8192) nb=(32768,4) | dst nb=(4,20)

`nb10 = 32768` on `src1`: consecutive `i0` are 8 KB apart, so every float read pulls a 64-byte line
and uses 4 bytes of it. That is a 16× overread on a 134 MB copy, and it is why the scalar loop ran at
under 1 GB/s.

### 15.2 The fix

`forward_concat` gets a fast path for this shape. With the destination contiguous along dim 0:

| region | mapping | handling |
|---|---|---|
| `c < ne00` | `dst[i1*ne0 + c] = src0[i1*ne00 + c]` | one `memcpy` of `ne00` floats per row |
| `c >= ne00` | `dst[i1*ne0 + ne00 + r] = src1[r*ne11 + i1]` | 4×4 tiled transpose |

The tile puts four contiguous floats on each side of every access instead of one. Threads split over
tiles, so each thread writes whole destination columns and no two threads share a cache line. A copy
performs no arithmetic, so nothing here can change a result.

### 15.3 The bug that a unit test passed

The first version wrote

    t0[0]=a0; t0[1]=a1; t0[2]=a2; t0[3]=a3;   // identity, not a transpose

`t0` walks the destination along `r`, so it must take one element from each *source row* at a fixed
column, not four columns of one source row. The standalone C test of the same code passed because I
wrote the correct form there, and the `ne10=2` shape that decode uses never reaches the 4×4 tile
(it has fewer rows than the tile), so only the scalar tail ran and it was right.

What found it was an in-kernel self-check, gated by `GGML_CONCAT_CHECK=1`, that recomputes the
concat from the generic addressing after a barrier and compares byte for byte:

    concat-check BAD 24524/65536 first=4 shape ne0=8 ne1=8192 ne00=3 ne10=5 ...

Without the barrier the check reported `bad=0` on a shape that was wrong, because it was reading the
destination while other threads were still writing it. After the fix every shape reports `OK` and the
generated text returns to `538a01ea67932df3700293ec90255be0`, twice.

### 15.4 Measured

4k prefill, `ub 4096`, same weights:

| | `CONCAT` | op-profile total | ms/token | tok/s |
|---|---|---|---|---|
| generic SSM, generic concat | 25.27 s (13.6%) | 185.5 s | 57.06 | 17.53 |
| RVV SSM, generic concat | 25.71 s (13.8%) | 185.9 s | 45.23 | 22.11 |
| RVV SSM, tiled concat | **7.10 s (4.3%)** | **164.7 s** | **40.05** | **24.97** |

`CONCAT` 3.6×, and 11.4% off prefill wall time on its own.

10k prefill, `ub 10240`, all three runs on the same workload (`miss=8903 bytes=15024 MiB`):

| | ms/token | tok/s | wall | GMAC/s | % of 600 peak |
|---|---|---|---|---|---|
| generic | 66.91 | 14.95 | 577.9 s | 44.8 | 7.5% |
| + RVV SSM | 54.52 | 18.34 | 470.9 s | 55.0 | 9.2% |
| + tiled concat | **48.35** | **20.68** | **417.6 s** | **62.0** | **10.3%** |

+38.4% over the two fixes. The distance to 200 tok/s went from 13.4× to 9.7×.

### 15.5 Where prefill stands

4k prefill after both fixes:

| op | time | share |
|---|---|---|
| `MUL_MAT_ID` | 33.14 s | 20.1% |
| `FLASH_ATTN_EXT` | 30.11 s | 18.3% |
| `GATED_DELTA_NET` | 29.77 s | 18.1% |
| `MUL_MAT` | 19.80 s | 12.0% |
| `SSM_CONV` | 12.94 s | 7.9% |
| `CONCAT` | 7.10 s | 4.3% |

The two ops this round removed went from 32.9% + 13.6% to 7.9% + 4.3%. What is left is dominated by
the GEMMs (`MUL_MAT` + `MUL_MAT_ID`, 32%) and attention (18%), and §13.1 already established that
200 tok/s asks the GEMMs for 100% of the engine's issue rate. `GATED_DELTA_NET` at 18.1% is the last
large non-GEMM op, but its inner loop carries a sequential dependency per token (the state matrix is
updated and immediately re-read by the next token), so it cannot take the same treatment as the two
above; the ceiling on removing the redundant passes is roughly half its 18%.

## 16. The 10k profile, and why 200 tok/s is not reachable

### 16.1 Measured 10k op breakdown

One run, 8637 tokens, `-ub 10240`, real weights, `GGML_OP_PROFILE=1`. 420.5 s wall,
48.68 ms/token, 20.54 tok/s.

| op | calls | time | share | ms/token |
|---|---|---|---|---|
| `FLASH_ATTN_EXT` | 20 | 125 912 ms | 30.0% | 14.58 |
| `MUL_MAT_ID` | 240 | 69 284 ms | 16.5% | 8.02 |
| `GATED_DELTA_NET` | 60 | 63 823 ms | 15.2% | 7.39 |
| `MUL_MAT` | 782 | 42 176 ms | 10.0% | 4.88 |
| `SSM_CONV` | 60 | 33 939 ms | 8.1% | 3.93 |
| `CONCAT` | 60 | 14 183 ms | 3.4% | 1.64 |
| `ADD` | 860 | 4 587 ms | 1.1% | 0.53 |
| `UNARY` | 340 | 3 626 ms | 0.9% | 0.42 |
| `MUL` | 300 | 3 254 ms | 0.8% | 0.38 |
| `RMS_NORM` | 382 | 2 306 ms | 0.5% | 0.27 |
| `ARGSORT` | 80 | 1 066 ms | 0.3% | 0.12 |
| `GLU` | 160 | 945 ms | 0.2% | 0.11 |
| barrier (all ops) | — | 37 441 ms | 8.9% | 4.33 |

Attention is the largest single item at 10k, not the GEMMs. It grows with length
(7.34 ms/token at 4k → 14.58 at 8637) while every other op stays flat.

### 16.2 The throughput the MACs require

Total MACs executed at 8637 tokens, derived from the measured times and rates above:

| | MACs | where it comes from |
|---|---|---|
| GEMM (`MUL_MAT` + `MUL_MAT_ID`) | 20.9 TMAC | 42.2 s @ 301 GMAC/s + 69.3 s @ 119 GMAC/s |
| attention (`FLASH_ATTN_EXT`) | 3.06 TMAC | 10 layers × 16 heads × d=256, `L·H·n²·d` |
| **total** | **24.0 TMAC** | |

Measured peaks on this board, and the reason the two halves have different ceilings:

| engine | peak | source |
|---|---|---|
| A100 cluster, 8 cores @ 1.8 GHz, IME2 q4 | 338.5 GMAC/s | §13 peak probe |
| A + X100 combined, GEMM with `-x100` column split | **747 GMAC/s** | 2B 10K: 19.8 TMAC in 26.51 s |
| f32 RVV, per core, measured | **2.5-3.2 MAC/cycle** | `fa_reduce_probe`: 4 m8 fma over d=256 = 100.9 cyc; `ilp`: 4 independent keys = 3.22 MAC/cyc |
| f32 RVV, all 16 cores, derived | **~80 GMAC/s** | 2.5 MAC/cyc × (8×1.8 + 8×2.2) GHz |

Clock rates read from cpufreq on the board: cores 0-7 (X100) 2.2 GHz, cores 8-15
(A100/IME2) 1.8 GHz.

The f32 vector rate is the number that governs attention, and it is far below the
lane count: an `e32m8` value is 64 lanes, but four of them over d=256 measure 100.9
cycles, i.e. 2.5 MAC/cycle, not 64. Issuing four independent chains (four keys at
once) only lifts it to 3.22 MAC/cycle, so this is throughput, not latency, and no
amount of interleaving reaches the lane count. An earlier revision of this section
carried 256 GMAC/s for f32 by multiplying lanes by clock; that was wrong by 3x and
the floor below is derived from the measured 80 GMAC/s.

Attention is currently at 24.3 GMAC/s, about 30% of that 80 GMAC/s, so it has under
3x of headroom rather than the 10x the lane count suggested. The floor for the pass:

    GEMM      20.9 TMAC / 747 GMAC/s = 28.0 s
    attention 3.06 TMAC / 80 GMAC/s  = 38.3 s
    -----------------------------------------
    floor                             = 66.3 s  =  130 tok/s

200 tok/s at 8637 tokens is 43.2 s. **43.2 s is below the 66.3 s floor**, and that
floor already assumes full issue on the matrix engines and the f32 vector units with
no memory stalls, no barriers and no rest of the pass. Attention cannot be moved to
the matrix engines: it is f32 and there is no IME2 path for it. So 200 tok/s is out of
reach for V47 on this board on the MAC budget alone.

The comparison that calibrates this is the 2B at 203.5 tok/s: its GEMM is 19.8 TMAC
(5% less than V47's) and its attention is 2.46 TMAC, and it reaches 123 GMAC/s on
attention because its head_dim is 128 and its KV cache is f16, so a vector op covers
twice the elements per lane. V47 has d=256 and runs the generic f32 path.

Sizing V47 against the 2B's achieved rates: GEMM 20.9/0.747 = 28 s, attention
3.06/0.123 = 25 s, plus conv/delta-net/concat/norm/barriers, is **60-70 s, or 125-145
tok/s**. That is the realistic ceiling, a 6-7x gain over the current 20.54 tok/s, and
it needs the whole 2B recipe ported (m4 row batching in the MoE GEMM, X100 column
offload, a d=256 flash-attention kernel) rather than any single fix.

### 16.3 Falsified this round

| Hypothesis | Result |
|---|---|
| The RVV flash-attention kernel is being used and is just slow | **No.** `flash_attn_ext_supported_d_vlen1024_vf16` gates on `d <= 128` and `__riscv_vlenb() == 128`. V47 has d=256 and the board reports vlenb=32 (VLEN=256), so the generic `ggml_compute_forward_flash_attn_ext` runs for all 10 layers. The `vlen1024` kernels are written for VLEN=1024 and cannot be enabled by relaxing the d check. |
| MoE prefill collapses to 2 working threads over the `NB_COLS` rounding | **No.** `NB_COLS` is 32, not 256, so `ne01=512` splits cleanly into 8×64. The 119 GMAC/s is not a thread-utilisation bug. |
| IME2 is not compiled in on this build | **No.** `-DRISCV64_SPACEMIT_IME2` is on the `ime.cpp` command line; `use_ime2` is true for the A100 prefer cluster. |
| MoE prefill can batch 4 rows per GEMM call to cut B traffic 4× | **Blocked, not falsified.** `gemm_kernel_i8i4_hp` supports `count_m >= 4`, but the 4-row A layout must come from `quantize_a_4row_i8_hp`, which only implements `if (vlenb == 128)`. On this board that branch is dead and the m4 path would emit garbage. That quantiser also shares one max-scale across the 4 rows, so even a VLEN=256 port would not be bit-identical to the per-row m1 path. |

The MoE `MUL_MAT_ID` figure is L2-bandwidth bound on the B column block, not
issue-bound: each M=1 call streams a 64-column, K=2048 slice (73.7 KB) to do
131 k MACs, i.e. 1.78 MAC/byte. Closing it needs the m4 row batching, which needs a
VLEN=256 4-row quantiser that reproduces the m1 per-row scale.

### 16.4 What the attention inner loop actually costs

Three probes, all on the board, sources in `scripts/` (`fa_d256_probe.cpp`,
`fa_reduce_probe.cpp`).

The dot product's numerics are pinned by the board's VLEN. `ggml_vec_dot_f32` takes
the `__riscv_v_intrinsic` branch: it packs into `f32m8` (64 lanes), accumulates with
`vfmacc` (one rounding per term), and closes with a single ordered `vfredusum`. Lane
`l` owns `k = l, l+64, l+128, l+192`, so any kernel that reorders the reduction
changes the output. That is the constraint a replacement has to live inside.

Cost of the pieces, d=256, per (query row, key) pair:

| step | cycles @1.8 GHz |
|---|---|
| 4 x `vfmacc` m8 (the 256 MAC), no reduction | 100.9 |
| + `vfredusum` (ordered, what the reference uses) | +47.2 |
| + `vfredosum` instead | +159.4 |

So the multiply-accumulate is 2.5 MAC/cycle rather than the 64 the 64-lane width
suggests, and the ordered reduction adds another 32%. `vfredosum` costs 2.6x what
`vfredusum` does, which is worth knowing because it rules out "swap in the other
reduction" as a speed knob; they are different operations and only one of them is the
reference.

Four independent chains only reach 3.22 MAC/cycle, so the loop is throughput-bound and
not latency-bound: interleaving more work does not fill a pipeline that is already
full. The measured single-chain rate is 2.51 MAC/cycle, so the entire realistic
ceiling on this unit is about 3.2 MAC/cycle.

Row batching, which is the one lever that does not touch the reduction, is bit-exact:
`fa_d256_probe` runs two query rows through one K/V pass with separate accumulators
and separate max/sum, and both rows match the one-row path byte for byte
(`row0 yes, row1 yes`). The gain measured on cache-resident keys is 1.12-1.13x
(269 -> 240 ns per key-row at `nk=256`), so two rows is not enough to move a 30% slice
much; it would take 4-8 rows, and at 4 rows the accumulators alone would be 32 of the
32 architectural registers, which is why the vendor kernel uses f16 accumulators and
d=128.

The probe's absolute throughput must not be read as the model's rate: at `nk=8637` the
probe streams 8.8 MB of K per query row and becomes memory-bound at 15.5 GB/s, which
is why it reports 355 ns/key-row there while the model's own attention, with K reused
across the query rows in a chunk, measures 21 ns/key-row.

## 17. Decode: the pipeline is wired, and what it can actually reach

### 17.1 DSpark runs, and it is already integrated

`--spec-type draft-dspark -md dspark-real.gguf` with `llama-cli` produces correct text
(`The capital of France is **Paris**.`) and a real acceptance rate:

    [spec] draft=3 acc=3
    [spec] draft=3 acc=2
    [spec] draft=3 acc=2

So the draft head proposes 3 tokens and 2-3 survive, i.e. ~78% acceptance and ~2.67
emitted per round. No work is needed to wire it up; `server-context.cpp` already sets
`cparams.ctx_other = ctx_tgt` before creating the draft context.

The `[spec] failed to measure draft model memory` line that appears on every run is not
an error. It comes from the memory-fit pass, which runs before the target context exists
and therefore cannot supply `ctx_other`; the exception is caught and only logged, and the
real draft context is created later with the link in place.

`llama-cli` has to be used rather than `llama-completion`, because `-md`/`--spec-type`
are registered only for the speculative/server/cli examples, and `llama-cli` rejects
`-no-cnv` outright ("please use llama-completion instead"). Single-turn mode (`-st`) with
stdin closed is the working form; without it the CLI spins printing `>` forever (measured:
219 MB of prompt characters in three minutes).

### 17.2 The locked recipe was not being used

`LLAMA_MOE_DECODE_WINDOW` and `LLAMA_MOE_LOOKAHEAD_PREFETCH` are part of the locked
setup in the introduction, but the decode runs in this session had neither set, which is
why an earlier measurement read 2.65 tok/s. All numbers below use the full recipe:

    LLAMA_MOE_IO_THREADS=4
    LLAMA_MOE_LOOKAHEAD_PREFETCH=1
    LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=8
    LLAMA_MOE_DECODE_WINDOW=64

### 17.3 Measured decode, 4096 context

| configuration | ms/token | tok/s | I/O bytes/token |
|---|---|---|---|
| no cache knobs at all | 377.63 | 2.65 | 540 MiB |
| `DECODE_WINDOW=auto`, bank 640 | 312 | 3.20 | 363 MiB |
| `DECODE_WINDOW=auto`, bank 1280 | 357 | 2.80 | 354 MiB |
| **full locked recipe** | **304.61** | **3.28** | **182 MiB** |
| locked recipe, `MOE_SKIP_READ=1` | 200 | 5.00 | 0 |
| locked recipe, skip-read, with DSpark | 238 | 4.20 | 0 |

The cache is worth 2.65 -> 3.28, a 24% gain, and it costs nothing numerically: the
generated 60-token text hashes identically with the window off and on
(`a5839c5358f3249e49e780dedff4d322` both ways). It is a pure reordering of reads.

Two of the knobs are load-bearing and one is not. `LLAMA_MOE_DECODE_WINDOW=auto` derives
32 slots per layer from bank 1280, and at 1280 the LRU thrashes (2.80 vs 3.20 at bank
640), so a bigger window is not a bigger win. The bank itself has no effect at all in
decode when the window is off: bank 640 and bank 1280 produced byte-identical counters
(`miss=6223 bytes=10501.3 MiB`), which is the direct evidence that the window, not the
bank, is what governs decode reuse.

### 17.4 Why 20 tok/s is not reachable in decode either

With all I/O deleted (`MOE_SKIP_READ=1`) the pass still costs 200 ms/token, i.e. 5.0
tok/s. That is the decode floor, and it is above the 50 ms/token that 20 tok/s needs by
4x. The 200 ms is the dense core: 1.6 GB of non-expert weights per token, which at 200 ms
is 8 GB/s of effective bandwidth. Twenty tokens per second would need that same 1.6 GB
read at 32 GB/s.

Speculative decoding is the only mechanism that can amortise a weight read across tokens,
and it is not paying off here: with the draft head enabled the compute-only rate is 4.2
tok/s against 5.0 without it. A 4-token verification batch costs more compute than the
2.67 tokens it emits, so DSpark converts I/O into compute and compute is the binding
constraint. Its gross gain on the real (non-skip-read) path is 2.65 -> 3.1 tok/s, and
with the locked recipe the plain path already reaches 3.28.

For reference, the 2B cleared 20 tok/s at 10k with 1.09 accepted per round and 99.9 ms
per round. Its Q4_0 footprint was 1265 MB with a 215 MB int8 KV cache, so a round cost
about 60 ms of bytes on its own. V47's core alone is larger than the 2B's entire working
set, which is why the same mechanism lands at 3.2 instead of 20.

The honest decode ceiling on this board: 5.0 tok/s if the I/O were free, 3.28 as
measured with the locked recipe. Both are under the target, and the gap is the per-token
core read rather than any missing wiring.

### 17.5 The bandwidth ceiling, measured

Two probes (`scripts` on the board: `bwm.c`, `bwt.c`), 1.6 GB buffer, which is the size of
the dense core:

| threads | aggregate read |
|---|---|
| 1 | 8.05 GB/s |
| 4 | 18.74 GB/s |
| 8 | 20.38 GB/s |
| 16 | 20.29 GB/s |

So a single core reads at 8.05 GB/s and the board plateaus at 20.4 GB/s from eight threads
on. The earlier 24-27.5 GB/s figure came from a different access pattern; 20.4 is what a
strided cache-line read of this working set produces, and it is the same order.

That single-core number is the decode floor, exactly: 1.6 GB / 8.05 GB/s = 199 ms, and the
measured compute-only pass is 200 ms/token. **Decode is not kernel-limited; it is already
saturating one core's load bandwidth.** That is why the decode optimisations in this
session moved the number by 24% and no more, and why `MOE_SKIP_READ` still costs 200 ms.

The ceiling this implies for one token per pass:

    20.4 GB/s aggregate / 1.6 GB per token = 12.8 tokens/s

so 20 tok/s needs 1.02 GB of reads inside 50 ms, against a 1.6 GB dense core that has to be
traversed for every token. **A single-token decode cannot reach 20 tok/s on this board at
any bandwidth**, let alone the 8 GB/s a single core actually gets. The only route is
emitting more than one token per core traversal, i.e. the draft head, and then the round
budget is 1.6 GB / 20.4 GB/s = 78 ms, which is 2.67 / 0.078 = 34 tok/s at the measured
acceptance.

That is the one real gap left in decode: the verification round traversed the 1.6 GB core
at about 1.9 GB/s as first measured (3.2 tok/s, 833 ms per round), which is an order of
magnitude under the 20.4 GB/s that eight threads reach on a plain read. Section 18 shows
where that round actually went, and it was not the GEMM: 41% of it was a padding copy.

### 17.6 Summary of what is blocked where

| target | requirement | measured ceiling | binding constraint |
|---|---|---|---|
| 10k prefill > 200 tok/s | 43.2 s of wall time | 66.3 s floor, ~60-70 s realistic | 24.0 TMAC of work against 747 GMAC/s of matrix engine plus 80 GMAC/s of f32 |
| decode > 20 tok/s | 133 ms/round at 2.67 accepted tokens | 614 ms/round now, ~540 ms with the M=4 GEMM at its bandwidth floor | 104 ms/round of thread imbalance across 30 serial recurrent layers, plus 1.6 GB of core per round against 20.4 GB/s |

Both targets sit below their measured floors. Prefill needs more MAC/s than the board has.
Decode did turn out to have a software defect in it after all -- the padding copy in
section 18 -- and closing that moved 3.2 tok/s to 4.5; the rest of the gap is bandwidth and
a serial recurrent chain, not a bug.

## 18. The speculative round: 41% of it was a padding copy

### 18.1 Where a round actually goes

With the locked recipe and real expert I/O, `GGML_OP_PROFILE=1` on
`llama-cli --spec-type draft-dspark -n 48` gives 4300 ms of profiled op time over 7 rounds,
i.e. 614 ms per round, at 4.4 tok/s. Per round:

| op | ms/round | share |
|---|---|---|
| `MUL_MAT` | 147.5 | 24.3% |
| barrier | 104.0 | 16.9% |
| `MUL_MAT_ID` | 82.2 | 13.3% |
| `GATED_DELTA_NET` | 45.3 | 7.4% |
| `CPY` | 18.3 | 3.0% |
| `PAD` | 12.5 | 2.0% |
| `SSM_CONV` | 12.1 | 2.0% |
| `CONCAT` | 8.1 | 1.3% |
| everything else | ~63 | ~10% |

The same profile before the change below put **`PAD` at 4027 ms, 41.1% of the round**, in
210 calls of 9.6 ms each. A pad is a copy and a zero fill. It has no business being the
largest item in a decode round, and it is not present at all in a non-speculative decode
(132.7 ms/token there, no `PAD` line, because the padded extent is `n_rs_seq + 1 = 1`).

Two `ggml_pad` call sites are live during a spec round: the delta-net state pad
`ggml_pad(s_3d, 0, K - 1, 0, 0)` in `src/models/delta-net-base.cpp:569`, and the logits pad
at `src/llama-graph.cpp:3164`. The call count matches `GATED_DELTA_NET` one to one (420 to
420), which identifies the state pad: it fires once per recurrent layer to give
`gated_delta_net` K = `n_rs_seq + 1` copies of the state to write snapshots into. The file
says `// TODO: remove pad + simplify` on that line.

### 18.2 Why that pad cost 9.6 ms

`ggml_compute_forward_pad_f32` in `ggml/src/ggml-cpu/ops.cpp` is a four-deep scalar loop
with a bounds branch per element, marked `// TODO: optimize`, and it parallelises over `i1`
alone:

```c
for (int64_t i2 = 0; i2 < ne2; ++i2) {          // ne2 = 1 here
    for (int64_t i1 = ith; i1 < ne1; i1 += nth) {   // ne1 = K = 5 here
        for (int64_t i0 = 0; i0 < ne0; ++i0) {      // ne0 = 262144 here
```

The delta-net state is `D = S_v*S_v*H_v = 128*128*16 = 262144` floats, and the pad widens
`ne1` from 1 to K. So the loop that is supposed to spread work over eight threads has one
source row, three of the eight threads get one destination row each, and every one of the
1.3M output elements is written by a scalar iteration with four comparisons in front of it.

### 18.3 The fix

Dim-1 padding alone, with contiguous rows on both sides, is a row copy for rows that come
from the source and a zero row for the rest. A memcpy/memset per row, with rows spread over
the thread pool, computes the same bytes. `scripts/patch_pad_fastpath.py` adds that case
ahead of the generic loop, gated on `lp0/rp0/lp2/rp2/lp3/rp3 == 0` and on both tensors being
row-contiguous, so any other pad shape still takes the original path.

Per-call cost of `PAD` falls from 9.59 ms to 0.43 ms (22x), and the op drops out of the top
of the profile.

### 18.4 Measured effect, and what it does not fix

Same command, same seed, `-n 48`, two runs each, alternating only the binary:

| binary | generation |
|---|---|
| baseline | 3.2, 3.2 tok/s |
| pad fast path | 4.5, 4.5 tok/s |

Decode +41%, round 833 ms -> 614 ms. Output text is unchanged character for character
(`The capital of France is **Paris**.`), as it must be: the op writes the same bytes.

What remains in the 614 ms round is `MUL_MAT` 147.5 ms, the barrier 104.0 ms and
`MUL_MAT_ID` 82.2 ms. `MUL_MAT` at batch 4 runs at 1.6 GB / 0.1475 s = 10.8 GB/s, so it
still has roughly 2x to gain before it touches the 20.4 GB/s that eight threads reach on a
plain read; that would take the round to ~540 ms, or 4.9 tok/s. The barrier at 104 ms per
round is thread imbalance, not sync cost: 30 recurrent layers at 3.5 ms of waiting each.

The round would have to be 133 ms for 20 tok/s at the measured acceptance of 2.67 tokens
per round. The barrier alone is 104 ms of that, and it is slack in a serial chain of 30
recurrent layers, so the target sits below where this graph can go on eight threads even
with the GEMMs at their bandwidth floor. The honest decode ceiling with the pipeline as it
stands is about 5 tok/s, and the pad fix is the part of it that was free.

## 19. Decode, second pass: the core count is fixed, and the draft length is a real knob

### 19.1 There is no 16-core escape

`lscpu` reports 16 CPUs and `/sys/devices/system/cpu/online` is `0-15`, but `nproc` is
**8** and `sched_setaffinity` to cores 8-15 fails with `EINVAL`:

```
$ taskset -c 0-15 true   -> Invalid argument
$ taskset -c 8,9 true    -> Invalid argument
$ taskset -c 6,7  true   -> ok
```

Cores 0-7 are X100 at 2.2 GHz; cores 8-15 are A100 at 1.8 GHz and are reached only through
the AI-thread mechanism (`/proc/set_ai_thread`, which the backend writes from
`set_numa_thread_affinity` when the calling CPU is outside `cpu_mask = 0xff00`). The kernel
does not schedule ordinary threads there.

So `-t 8` is the ceiling, not a conservative choice. Every thread-count idea above 8 is
dead on arrival: prefill cannot be given twice the threads, and decode cannot be given a
second batch of cores. This also means the 747 GMAC/s that the matrix engine plus the f32
unit can reach is the whole machine, not half of it.

`SPACEMIT_DISABLE_TCM=1` stays mandatory: with TCM on, `alloc_chunk: open(/dev/tcm_sync_mem)
failed` sends `init_barrier` to the heap, and decode hangs in `futex_do_wait`. The cost of
that is that `use_tcm` is false, so the affinity block is skipped and nothing is pinned.
Pinning explicitly changes nothing because the allowed set is already those 8 cores.

### 19.2 `LLAMA_MOE_WINDOW_MAX_ROWS` gives hits and is still slower

`src/llama-moe-slot.cpp:1160` gates the decode cache on batch width, defaulting
`window_max_rows` to 1 with the log line `窗口覆盖批宽 1..1（只服务单 token decode）`. A
speculative verification step always presents `tok >= 2`, so **every** verification step
bypassed the cache. Measured `hit=0` on all 40 layers, across configurations, while 4320
MiB of cache sat unused.

Setting `LLAMA_MOE_WINDOW_MAX_ROWS=4` does make the cache serve those steps, and it does
produce hits -- 1442 against 0 -- but generation falls:

| config | hits | tokens/s |
|---|---|---|
| `D=3`, rows=1 | 0 | 4.5 |
| `D=3`, rows=4 | 1442 | 3.0 |
| `D=10`, rows=1 | 0 | 5.2 |
| `D=10`, rows=9 | 298 | 3.6 |
| `D=6`, rows=4 | 298 | 3.5 |

The cache hit saves an expert read, but the per-step bookkeeping and the contended window
cost more than the read it avoids. Falsified: **more cache hits do not mean more tokens per
second here.** Left at the default.

### 19.3 The draft length is the best knob found

Sweeping `--spec-draft-n-max` with everything else locked (bank 640, window 64, prefetch on,
`-t 8`, `-n 96`):

| draft max | tokens/s |
|---|---|
| 2 | 3.5 |
| 3 | 4.4, 4.5 |
| 6 | 4.1 |
| 10 | 5.4, 5.8 |
| 16 | 3.1 |
| 24 | 3.1 |

The curve is not monotone -- 6 is worse than 3, and 16/24 collapse -- but the best point is
clearly 10, at 5.4-5.8 tok/s against 4.4-4.5 at the default 3, about +25%. Output text is
unchanged: `The capital of France is **Paris**.`

`LLAMA_MOE_IO_THREADS` has no effect beyond 4: 2 gives 5.3, 4 gives 5.8, 6 gives 5.8, 8
gives 5.7. `--moe-slot-bank 1280` instead of 640 gives 5.1, i.e. nothing; the misses are
still 100% because 1120 distinct experts per step cannot fit in 1280 slots with any
temporal locality.

Why a longer draft helps: each round streams the draft model once per drafted token and the
target model once for all of them. The draft is `dflash`, 5 blocks, 2048 wide, dense, 230 MB
-- so at `D=10` the draft accounts for 2.3 GB of dense traffic per round against the
target's 1.6 GB. Pushing `D` further makes the draft the dominant reader without buying
proportional acceptance, which is where 16 and 24 fall off.

### 19.4 Where decode stands

| configuration | tokens/s |
|---|---|
| before this work (D=3, pad unfixed) | 3.2 |
| pad fast path, D=3 | 4.4-4.5 |
| pad fast path, D=10 | 5.4-5.8 |

That is +81% over where the pipeline sat, with identical output text. 20 tok/s is still not
in reach: at 5.8 tok/s a round takes about 1.7 s and would have to take about 350 ms, and
the profiled ops alone are 433 ms per round (`MUL_MAT` 93 ms, `MUL_MAT_ID` 54 ms,
`GATED_DELTA_NET` 29 ms, `PAD` 16 ms, `CPY` 21 ms, barrier 89 ms) before any expert I/O,
which adds another ~320 ms on the critical path. The measured aggregate useful traffic is
about 4.3 GB/s against roughly 25 GB/s of DRAM plus NVMe, so the shortfall is spread across
a serial chain of small phases rather than concentrated in one kernel that can be fixed.

## 20. SSM conv: both ways of avoiding the strided side are slower

`SSM_CONV` costs 30.8 s of the 10k prefill, 7.6%, while doing 8.4 GMAC. The kernel from
§13.2 gathers the four taps across rows with `vlse32`, stride `ncs` = 34 KB at `n_t` = 8511,
so every tap load takes one element out of a fresh cache line. It looked like the obvious
thing to fix: the convolution is per row, so visiting rows outer and tokens inner turns the
four taps into four overlapping contiguous loads on the same line.

Two orderings were built and both were slower.

| variant | `SSM_CONV`, 10k | vs baseline |
|---|---|---|
| cross-row gather (baseline, §13.2) | 30.8 s | — |
| rows outer, all tokens per row | 52.3 s | 1.7x slower |
| token block of 32 outer, rows inner | 55.7 s | 1.8x slower |

The reason is that the operands are transposed relative to each other: `src0` is
`{ncs, d_inner}` with the token axis contiguous, `dst` is `{d_inner, n_t}` with the row axis
contiguous. Only one side can be contiguous, so removing the strided load just moves the
strided access to the store. The second variant was an attempt to make the stores cheap by
landing 16 consecutive rows in the same 64-byte line while it is still in L1, and it did not
recover anything either.

Keeping the gather also keeps what the current kernel is good at: it is bit-exact against the
generic loop by construction (tap order per lane, `-ffp-contract=off`), which the reorderings
had to preserve as well. Reverted, and the comment in `ssm_conv_rvv.cpp` records the two
attempts so they are not rebuilt.

## 21. `ggml_vec_mad_f16` was fully scalar on this target

`GGML_F16_VEC` is defined only for x86 and ARM in `simd-mappings.h`. The RISC-V block defines
`GGML_SIMD` and nothing else, so `ggml_vec_mad_f16` compiled to `np = 0` followed by the
scalar tail:

    y[i] = fp16(f32(y[i]) + f32(x[i]) * v);

That matters because flash attention calls it once per key with `n = DV` to accumulate
`VKQ += v * exp(s - M)`, and `ggml_vec_dot_f16` — the QK half — does have an RVV path with
`vfwmacc` and an ordered `vfredusum`. Half the attention inner loop was therefore running at
one element per iteration.

A widening f32 vector form was added: `vle16` both operands, `vfwcvt` to f32, `vfmul_vf`,
`vfadd_vv`, `vfncvt` back, `vse16`. It lives in `ssm_conv_rvv.cpp` because that one file is
built with `-ffp-contract=off`, which is what keeps the multiply and the add as two separate
rounded operations, exactly as in the scalar tail.

Standalone A/B on the board, `n = 256`, `scripts/mad_f16_bench.cpp`:

| form | ns/call | elem/ns |
|---|---|---|
| scalar tail | 1515.3 | 0.17 |
| widening RVV | **129.3** | **1.98** |

11.7x, and byte-identical over 64 different scales (`byte-identical: yes`). gcc does not
auto-vectorise the tail: the same file compiles to 18 `vfwcvt` sites but the call to the new
kernel is present in `ops.cpp.o`, and the measured gap is real.

At 10k this does not show up in the `FLASH_ATTN_EXT` total, because that path is the tiled one
(§22) and it never calls this function. It is on the decode path: at `neq1 == 1` with a long
KV cache, `use_split_kv_path` sends the op to `_one_chunk`, which calls `ggml_vec_mad_f16` per
key.

## 22. Tiled flash attention is 65% packing, and the mask conversion is 6.3x of it

`FLASH_ATTN_EXT` is 137.8 s of the 408 s 10k prefill, 33.8%, the largest single op. The op is
dispatched to `ggml_compute_forward_flash_attn_ext_tiled` whenever `neq1 >= Q_TILE` and
`Q_TILE = KV_TILE = 64`; the probe that reported `neq1 = 2` in §21 was inside `_one_chunk`
and only saw the small-batch calls.

At 8511 tokens the causal attention is about 297 GMAC, and 137.8 s puts it at 2.17 GMAC/s
against roughly 43 GMAC/s for f32 vector work — a 20x gap that the GEMMs do not explain.
Instrumenting each section with `clock_gettime` (RD-cycle traps in user mode here) at 4k,
summed over 8 threads, `GGML_FA_SECTIONS=1`:

| section | thread-seconds | share | per tile |
|---|---|---|---|
| mask conversion | 99.7 | 26.9% | 118 us |
| K transpose repack | 95.1 | 25.7% | 113 us |
| QK gemm | 86.0 | 23.2% | 102 us |
| softmax | 22.8 | 6.2% | 27 us |
| V pack | 24.0 | 6.5% | 28 us |
| PV gemm | 43.0 | 11.6% | 51 us |

The two `simd_gemm` calls are 129 s and run at 5.7 and 11.0 MAC/cycle, so they are near the
ceiling and there is nothing to win there. The other 241 s is fp16 to fp32 conversion written
as scalar loops.

### 22.1 The mask conversion: skip the tile before converting it

The mask loop converts and stores every tile before checking whether it can be skipped, and
for causal attention about half the tiles are fully masked. `fa_mask_tile` scans the F16 tile
with a vector compare for any entry that is not `-inf` and only widens, scales and stores when
it will be used.

| | mask, thread-seconds | per tile |
|---|---|---|
| scalar | 99.7 | 118 us |
| `fa_mask_tile` | **15.9** | 19 us |

6.3x, reproduced twice (15.9 and 15.9). Pure conversion plus one rounded multiply, so the
bytes are identical.

### 22.2 What did not work: vectorising the K transpose

The K repack writes `K_f32[dk*64 + tk]`, so with `tk` varying per vector the destination
stride is `KV_TILE_SZ*4 = 256` bytes: one `vsse32` lands every lane on a different cache
line. Measured 95.1 s scalar against 125.1 s vectorised, so the scatter costs more than the
per-element scalar store it replaced. The section is also noisy — the scalar code measured
95.1, 125.1 and 132.5 s across three runs of the same source, 40% spread — so the honest
statement is that the vector form is not better, and the spread means a single A/B cannot
settle it. It was left scalar.

The V pack, by contrast, is a contiguous widening copy and is now vectorised
(`fa_f16_to_f32_row`): 24.0 to 21.2 s. Only 1.1x, which says `ggml_fp16_to_fp32_row` was
already close to memory-bound here.

### 22.3 Where that leaves prefill

| build | `FLASH_ATTN_EXT` at 10k | prefill, 4k | prefill, 10k |
|---|---|---|---|
| before this round | 137.8 s | 221.8 s | 410.7 s, 20.72 tok/s |
| mask + V pack vectorised | — | 216.3 s | — |

2.5% at 4k, which is inside the 3-5% run-to-run drift on this board; the section-level
numbers are the reliable evidence. The K transpose (95-132 s) and the softmax (23 s) remain,
and the transpose is only fixable by not doing it: transposing Q once per q tile and letting
the GEMM produce `KQ^T` would cut the transpose traffic 4x, at the cost of a 64x64 transpose
per KV tile and a restructured loop nest.

### 22.4 Precision

Unchanged, checked after every step above. The reference command, verbatim:

    llama-completion -m les-core-real.gguf --moe-experts experts-q4-real \
        --moe-slot-bank 640 --mmap -c 2048 -t 8 -n 60 -no-cnv --temp 0 --seed 1 \
        -p "The capital of France is" 2>/dev/null | md5sum

gives `538a01ea67932df3700293ec90255be0` on the build that carries §20-22. The 120-word
prefill regression (§15.4 harness, which exercises the tiled FA path with a real mask) is
`147b86894b03d4e827f938cfa729e182`, unchanged from before this round.

### 21.1 What the 11.7x on the primitive does not buy

Decode is where this kernel is actually on the path, and decode does not move:

| build | decode, D=10, `-n 96` |
|---|---|
| before (§19.3) | 5.4, 5.8 |
| with the widening `mad_f16` | 5.4, 5.7, 5.8 |

A first sample after a cold page cache reads 2.9, which is the usual warm-up artefact, not
this change. The values match the pre-change sweep, so the kernel is worth keeping for being
free and exact rather than for a measured end-to-end gain: a decode round is bounded by
streaming the expert weights, and the `P@V` accumulation it removes is a small share of the
433 ms of profiled ops per round.

## 23. A lost dispatch, and three measurements that close off the K transpose

### 23.1 The K transpose has a 4096-byte stride, not 256

The tiled loop writes `K_f32[dk*KV_TILE_SZ + tk]`, so §22.2 read the destination
stride as 256 bytes and blamed that. The source stride is the one that matters
more: `k` in the tiled function is `ggml_permute(k, 0, 2, 1, 3)` over a KV cache
of shape `{DK, n_head_kv, n_ctx, n_seqs}`, so the key axis `nbk1` is
`DK * n_head_kv * 2` = **4096 bytes**. One key's 512-byte row sits in the first
eighth of its own page, and a tile of 64 keys touches 64 distinct pages.

Getting that wrong the first time cost a wrong number in this file for one round,
so it is worth stating how it was pinned down: a standalone loop reading a tile at
stride 4096 reproduces the 141 us/tile that the in-op counter reported, and the
same loop at stride 512 does not. `scripts/krepack_bench2.cpp`.

### 23.2 Blocked transpose: 12.5x slower, not faster

The first attempt was wrong twice over. It walked blocks of 32 columns and
gathered each destination column with `vlse16` over 64 lanes at the key stride,
on the theory that 32 columns would reuse the same 64 cache lines. It also had a
bytes-versus-floats slip in `dst + (d0 + j)*dstride` that wrote 64 KB past the end
of the scratch buffer, which is why the first measurement of it (119 s) is void.

Corrected, with the working set at the real 16.8 MB and both forms walking all 64
tiles of a 4k context, `scripts/krepack_bench2.cpp`:

| form | us/tile |
|---|---|
| scalar, rows outer | **13.36** |
| blocked columns, `vlse16` + `vse32` | 167.55 |

12.5x the wrong way. A strided vector load issues one element access per lane, so
the vector form issues exactly the 16384 accesses the scalar loop issues, and
`vlse` has to complete them in order while the scalar loop's strided *stores* are
absorbed by the store buffer. This is the same conclusion as §22.2 by a different
route: on this core a strided vector load is the worst way to move a transposed
matrix. The scalar loop is 3.4x off a pure `memcpy` of the same 64 KB at the same
working set, so there is not much left in it either.

The remaining way to remove it is to not transpose K at all: transpose Q once per
q tile (16384 elements, amortised over every KV tile in that row) and let
`simd_gemm` produce `KQ^T`, since K is then the row-major A operand and `Q^T` is
the row-major B operand. That needs a 64x64 transpose per KV tile to get back to
the layout softmax and the PV GEMM want, which is 4x fewer elements than the
16384 it replaces. Not built yet.

### 23.3 `SSM_CONV` was silently running the generic loop

`ssm_conv_rvv.cpp` is untracked, so restoring `ops.cpp` from git to undo an
unrelated experiment took its `nc == 4` dispatch with it. The kernel was still
compiled and still linked; it simply had no callers. Nothing failed, and the only
symptom was `SSM_CONV` at 74.6 s instead of 17.2 s.

| | `SSM_CONV`, 4k | prefill, 4k |
|---|---|---|
| dispatch present | 17.2 s | 210.6 s, 23.21 tok/s |
| dispatch lost | 74.6 s | 266.3 s, 18.36 tok/s |

4.3x on the op and 21% on prefill, recovered by re-applying one patch. The
patcher's own guard was the cause: it returned early if
`spacemit/ssm_conv_rvv.cpp` existed, which is true whenever the kernel is on disk
regardless of whether `ops.cpp` still calls it. `scripts/patch_ssm_conv_rvv.py`
now keys off the dispatch text, and `scripts/check_patches.py` checks every
installed fix by marker so this shows up in one call.

### 23.4 Fusing the gated delta net passes changes nothing

`ggml_compute_forward_gated_delta_net_one_chunk` walks the transposed state four
times per token, and every one of those walks touches only row `j`:

    row j *= exp(g)            read row, write row
    delta[j] = dot(row j, k)   read row
    row j  += delta[j] * k     read row, write row
    attn[j]  = dot(row j, q)   read row

The state is `S_v*S_v` = 64 KB per head (`ssm.state_size` = 128) and a thread owns
two heads, so it looked like the state was being pushed out to L2 between passes
and that finishing a row before moving on would keep its 512 bytes in L1. Built
with `GGML_GDN_FUSED`, same calls in the same order so the output stays
bit-identical:

| | `GATED_DELTA_NET`, 4k |
|---|---|
| four walks | 35.1 s |
| one walk | 36.6 s |

No gain, 4% worse. The four walks over 64 KB were already served out of L2 and
the traffic was never the limit: at 23.21 tok/s the state is re-read 4889 x 16 x 4
times, which is ~20 GB over 36 s, or 550 MB/s. The loop is bound by the work
itself, not by where the operand lives. Reverted.

Where that work goes is now clear. `GGML_F32x4` on RVV is `f32m1` with
`GGML_F32_EPR = 4`, so `ggml_vec_dot_f32` loads 16 bytes per instruction on a
machine whose registers hold 32. Every 128-element row runs eight such
instructions per dot and two dots plus a `mad` and a `mul` per row, each as its
own out-of-line call: 512 calls per token-head. At 23.21 tok/s a row costs about
312 cycles against roughly 180 for the half-width instructions alone, so call
overhead and the unused half of each register are both in there.

§24 refutes this paragraph. The primitive is not half-width and is not paying
call overhead: linked from the real library it measures 64 ns for a 128-element
dot, and an inlined copy in `ops.cpp` is slower, not faster. The 312 cycles are
real, but they are not in the instructions this paragraph blames.

### 23.5 Where 4k stands

With the dispatch restored, 4k prefill (`-b 4096 -ub 4096`, 8 threads, Q4_0,
`GGML_OP_PROFILE=1`):

| op | time | share |
|---|---|---|
| `MUL_MAT_ID` | 39.6 s | 18.8% |
| `FLASH_ATTN_EXT` | 39.1 s | 18.6% |
| `GATED_DELTA_NET` | 35.6 s | 16.9% |
| `MUL_MAT` | 24.0 s | 11.4% |
| `SSM_CONV` | 17.2 s | 8.2% |
| `CONCAT` | 8.3 s | 3.9% |
| rest | 41.0 s | 19.5% |

210.6 s, 23.21 tok/s. The profiler total equals the unprofiled total, so
`GGML_OP_PROFILE` costs nothing measurable here. The three biggest entries are
the three with headroom left: `MUL_MAT_ID` at 127 GMAC/s against a 747 GMAC/s
engine peak, `FLASH_ATTN_EXT` still carrying a quarter of its time in the K
transpose, and `GATED_DELTA_NET` on a half-width f32 path.

### 23.6 Precision

`538a01ea67932df3700293ec90255be0` reproduced after every step above, including
after the `ops.cpp` restore and the dispatch re-install.

## 24. `GATED_DELTA_NET`: the primitive is 64 ns and the op pays 190

§23.4 closed by blaming `ggml_vec_dot_f32` for costing ~312 cycles per state row,
reading the row as eight half-width `f32m1` instructions plus out-of-line call
overhead. That inference is wrong, and the measurement that refutes it is cheap:
link the real symbol out of `libggml-cpu.so` and call it in a loop.

### 24.1 The primitive, measured

`scripts/dot_real_bench.cpp` links `ggml_vec_dot_f32` from the built library and
calls it with `n = 128`:

| call | cost |
|---|---|
| two hot 512-byte buffers | 63.9 ns |
| every row of a 64 KB state, hot `k` | 64.9 ns |
| the same, while another process runs a 4k prefill | 63.8 ns |
| 8 threads, private states | 26.1 us per token-head walk |

64 ns at 2.2 GHz is 141 cycles for 128 elements, which is what a `f32m8` loop
should cost. The function is fine, it does not inline into anything unexpected
(`ops.cpp.o` carries 8 relocations for it), and it does not slow down because
another workload is running.

### 24.2 Where the op's time actually goes

`scripts/gdn_sections.py` marks six sections per token iteration with
`CLOCK_MONOTONIC`. Sections advance a local timestamp, so they compose and cover
the whole loop body. Totals over a 4k run, summed across 8 threads:

| section | thread-time | share | per token iteration |
|---|---|---|---|
| `dot_k` | 115.0 s | 40.3% | 24.4 us (128 dots, 190 ns each) |
| `dot_q` | 111.8 s | 39.2% | 23.8 us (128 dots, 186 ns each) |
| `mad` | 40.7 s | 14.3% | 8.7 us (128 calls, 68 ns each) |
| `scale` (with `expf`) | 16.9 s | 5.9% | 3.6 us |
| `state_in` + `snap` | 0.6 s | 0.2% | — |
| sum | 285.0 s | | 60.6 us |

285 s is 35.6 s of wall time times 8 threads, so the sections account for all of
`GATED_DELTA_NET` and nothing is hiding between them. The run reports 4,695,360
token iterations, which is what makes 60.6 us the right unit.

So the op's dot is 190 ns against a 64 ns primitive, and its `mad` is 68 ns
against 37 ns. The seven tests below each remove one candidate explanation.

### 24.3 What it is not

| hypothesis | test | result |
|---|---|---|
| the function body is slow | real symbol in isolation | 63.9 ns, not 190 |
| half-width `f32m1` path (§23.4) | disassembly has `vle32.v`, `vfmacc.vv`, `vfredusum`; isolation is 141 cycles | refuted |
| cross-TU call overhead | identical RVV dot placed in `ops.cpp` so it inlines (`scripts/gdn_local_dot.py`) | `dot_k` got *worse*: 125.7 s vs 118.9 s on the library call |
| cores are not all X100 | `cache/index*/size` and `cpufreq` for cpu0-7 | all 64 KB L1D, 4 MB L2, 2.2 GHz |
| misaligned state | sweep state start at 0/4/8/16/32/64/128/252/256 bytes (`scripts/gdn_align_bench.cpp`) | `mad` flat at 36-41 ns |
| L1 capacity, 64 KB state in a 64 KB L1 | `dot` over the state vs two hot buffers | 64.9 vs 63.9 ns |
| 8 threads contending | `-t 4` vs `-t 8` | `dot_k` 113.6 s vs 115.2 s of thread-time per unit, identical |
| thread oversubscription | 6 extra spinning threads added to the replica | 26.1 -> 43.9 us, but refuted below |
| the MoE IO pool stealing cores | `LLAMA_MOE_IO_THREADS=0` vs `6` | `dot_k` 114.46 s vs 114.71 s |
| streaming `k/q/v` from the model tensors | replica reading at the real 8 KB token stride | 24.2 -> 25.2 us, +4% |
| call overhead in general | function pointer vs direct call | 60.8 vs 63.9 ns |

The oversubscription row is the one that looked convincing and then fell apart:
six spinners do reproduce the gap, but `-t 4` and `-t 8` cost the same per unit,
`LLAMA_MOE_IO_THREADS=0` changes nothing, and sampling `/proc/<pid>/task/*` during
a 4k prefill shows 9 threads with 8 running. There is no extra thread to steal
from.

What is left after all of that is aggregate memory-system behaviour under the
full workload, which no isolated replica reproduces. The op stays as it is: it
is 16.9% of prefill, its arithmetic is already on m8 paths, and the 3x is not
reachable from the code this file can see.

### 24.4 `ggml_vec_mul_f32` was fully scalar

`vec.h` has no SIMD branch for it at all, and the gated delta net calls it once
per state row per token in the `kda` form. `scripts/patch_mul_f32.py` adds an
`f32m8` path in `ssm_conv_rvv.cpp`, one multiply per element and nothing else, so
every vector form is bit-identical to the loop by construction. Measured effect
on 4k prefill: `GATED_DELTA_NET` 35.6 -> 35.9 s. Neutral, which is consistent
with 24.2: `scale` was never more than 5.9%. Kept, since it is neutral here,
bit-exact, and other call sites get it.

### 24.5 The cycle-level picture of a whole 4k prefill

`perf stat` over a full 4k prefill, `-t 8`, `LLAMA_MOE_IO_THREADS=6`:

| counter | value |
|---|---|
| task-clock | 1429.8 s (6.50 CPUs of 8) |
| user / sys | 1399.0 s / 31.9 s |
| instructions | 468.3 G |
| IPC | 0.19 |
| major faults | 0 |

`[moe-ssd]` accounting from the same run: `miss=18078`, `bytes=30506.6 MiB`,
`pread=169499 ms`, `avg_run=1.00`, `syscalls=99.6%`.

Two things follow. First, expert reads are 30.5 GB and the 169.5 s of `pread` is
the *sum over the IO threads*: wall cost is ~32 s of 220 s, or 15%, which is
953 MB/s. Second, `avg_run = 1.00` means each `pread` fetches exactly one expert,
so there is no coalescing to be had from batching the submission.

**Corrected in §27.2:** the 953 MB/s is not 29% of a 3.32 GB/s device. The device
does ~1.05 GB/s total, measured at 1, 6 and 16 concurrent streams and at 1 MiB and
4 MiB block sizes, so this read is already at the device ceiling and the 11% that
queue depth was expected to recover does not exist.

### 24.6 Where 4k stands

`209.3 s`, 4889 tokens, **23.36 tok/s**. Op split unchanged from §23.5 within
noise: `MUL_MAT_ID` 39.6 s, `FLASH_ATTN_EXT` 38.6 s, `GATED_DELTA_NET` 35.9 s,
`MUL_MAT` 24.0 s, `SSM_CONV` 17.2 s, `CONCAT` 8.3 s.

The arithmetic for the target is worth stating plainly. 200 tok/s at 10k context
is 50 s for 10 000 tokens, and this run already spends 188 s on compute at 4k.
`MUL_MAT_ID` at 127 GMAC/s against a 747 GMAC/s engine is a 5.9x on 18.9% of the
time, and no combination of the remaining ops gets to 50 s without the GEMMs
running near the engine's issue rate.

### 24.7 Precision

`538a01ea67932df3700293ec90255be0` reproduced after the `f32m8` `mul` path and
after every diagnostic was reverted.

## 25. Four-row MoE batching is 16% faster and not bit-exact

`INTER_SIZE == 256` has no m2 expert kernel, so every row of every expert goes
through `count_m = 1`: one B tile fetched per row. Grouping four rows per engine
call (`gemm_kernel_i8i4_hp_m4`, which holds the B tile in registers and runs four
accumulators against it) is the obvious fix, and `scripts/moe_m4.py` does it by
gathering four rows of activations, packing them with `quantize_a_4row_i8_hp`,
running one m4 call, and scattering four outputs.

### 25.1 What it measured

| 4k, `ub 4096` | `MUL_MAT_ID` | prefill | tok/s |
|---|---|---|---|
| one row per call | 39.58 s | 205.6 s | 23.78 |
| four rows per call | **33.1 s** | **202.95 s** | **24.09** |

10k with the same change: 408 s -> 369.6 s, 20.72 -> 23.03 tok/s. `MUL_MAT_ID` is
a 16.4% cut; the gemm section drops from ~38 s to 17 s because four rows share one
B fetch.

### 25.2 The section split, and a row count I had to retract

Instrumenting the m4 path gives 257.3 s of thread time (33.1 s wall x 8):
`gemm` 132.1 s (51.3%), `quant` 77.6 s (30.2%), `gather` 38.1 s (14.8%),
`scatter` 9.5 s (3.7%), over 9 227 616 group calls.

I first read 37 562 880 row-operations against ~1.56M expected rows as a 24x
redundancy and reasoned that gather and quant were nested inside the N split.
That was wrong. The count is exactly

    4889 tokens x 8 experts x 40 layers x 3 matmuls x 8 threads = 37 562 880

so each thread touches each row once for its own N slice, and nothing is
recomputed. Quant and gather are not redundancy in the m4 path: they are work the
m1 path does not have, because the m1 path quantizes once in the preamble into
`quant_a_buffer` and reads quantized rows directly. The m4 path pays them again in
its own layout. Hoisting the gather out of the N loop would therefore save
nothing, and the only real lever is to stop paying for a second quantization.

### 25.3 Why it cannot be bit-exact

`quantize_a_4row_i8_hp` sets one scale per 32-wide subblock from the maximum over
the four rows, and the kernel consumes exactly that one scale: the assembly does
`flh fa0, 0(t6)` for row 0 and applies the product to all four accumulators. The
m1 path, `quantize_a_row_i8_hp`, uses each row's own maximum. The two quantize the
same float activations to different integers, and no downstream factor can undo
it.

The 5-token standard prompt never forms a four-row group, so `538a01ea` held
through every m4 run and hid this. A 435-word prompt with `-ub 1024 -n 32` does
form groups:

| | output md5 |
|---|---|
| m1, one row per call | `9df75ffe92613a3f028587a53f6e69da` |
| m4, four rows per call | `338c543870abfa92565e0e3eb96c8646` |

First difference at byte 3008 of 3167 - inside the last token. Under the
precision invariant m4 is therefore rejected, and the fast number above is not
available as configured.

The route that would keep it is a different kernel, not a wider load. The A
layout does reserve 8 B per K32 subblock for four fp16 row scales, but the
assembly does not use them per row: `vpack.vv v0, v17, v16, 3` interleaves
`Bscale*Ascale` and `Bscale*Ascale*16` into a single packed operand that
`vmadot` applies to all four rows, and the accumulate step reads only row 0's
`scale_avg` (`flh fa1, 64(t2)`) while each row contributes its own `a_sum`. Per-row
scales mean four packed scale operands and four scale-product chains, which is a
rewrite of the inner loop rather than an extra load, and it is the open item.

### 25.4 Two split strategies that lost

Both tried on top of the m4 numbers, both reverted.

| change | `MUL_MAT_ID` | why |
|---|---|---|
| B-tile-major loop order | 52.7 s | jumping across 36 KB tiles breaks the hardware stream prefetcher |
| threads split by expert (`nth_es = nth`) instead of by column | 44.5 s | ~30 experts per thread, uneven row counts, weight stream concentrated |

### 25.5 The working tree lost a file, and it was not the build's fault

`git checkout -- spacemit/ime.cpp` to undo a bad patch anchor also discarded
uncommitted edits in that file: the two trait entry points
`ggml_backend_cpu_riscv64_spacemit_{supports_tensor,attach_traits}` and the
`is_spacemit_weight` helper that `supports_op` uses to decide whether a tensor is
a SpacemiT weight. The build then failed to link, and re-deriving
`supports_tensor` from its header comment was not enough: the binary ran, read the
same expert bytes, and produced `e3820c2a...` instead of `538a01ea...` because op
routing had changed.

The original file was still at `/tmp/ime.cpp.bak`, and restoring it whole
reproduced `538a01ea67932df3700293ec90255be0`. `.bak` had 53 changed lines against
`HEAD`, four more than a diff of the two trait functions would explain - the
`is_spacemit_weight` path and the `supports_op` rewrites were part of the same
uncommitted state. Partial reconstruction from a declaration is not a substitute
for the file, and any patch that reverts a region of this file must target the
`forward_mul_mat_id` block explicitly (the dense `forward_mul_mat` block carries
near-identical lines).

### 25.6 State as verified

4k prefill 205.6 s / 4889 tokens / 23.78 tok/s with `MUL_MAT_ID` 39.58 s (19.2%),
`GATED_DELTA_NET` 35.89 s, `FLASH_ATTN_EXT` 35.74 s, `MUL_MAT` 24.05 s,
`SSM_CONV` 17.09 s, `CONCAT` 8.33 s. md5 `538a01ea67932df3700293ec90255be0`, m4
reverted, trait hooks and `is_spacemit_weight` in place.

## 26. The whole-op profile, and three ceilings that are not in the kernels

Section 24.6 reasoned about the target from the GEMM rate alone. The full op list
adds one row that never appeared in any earlier table, and two structural facts
that cap what op-level work can reach.

### 26.1 The full 4k op profile

`GGML_OP_PROFILE=1`, 4889 tokens, `ub 4096`, m1 path, 205.6 s:

| op | calls | time | share | per call |
|---|---|---|---|---|
| `MUL_MAT_ID` | 360 | 39 584 ms | 19.2% | 110.0 ms |
| `GATED_DELTA_NET` | 90 | 35 893 ms | 17.4% | 398.8 ms |
| `FLASH_ATTN_EXT` | 30 | 35 740 ms | 17.3% | 1191.3 ms |
| `MAP_CUSTOM1` | 120 | **28 269 ms** | **13.7%** | **235.6 ms** |
| `MUL_MAT` | 1173 | 24 055 ms | 11.7% | 20.5 ms |
| `SSM_CONV` | 90 | 17 089 ms | 8.3% | 189.9 ms |
| `CONCAT` | 90 | 8 325 ms | 4.0% | 92.5 ms |
| `UNARY` | 510 | 2 051 ms | 1.0% | 4.0 ms |
| `ADD` | 1290 | 2 604 ms | 1.3% | 2.0 ms |
| `MUL` | 450 | 1 818 ms | 0.9% | 4.0 ms |
| `RMS_NORM` | 573 | 1 283 ms | 0.6% | 2.2 ms |
| `GLU` | 240 | 556 ms | 0.3% | 2.3 ms |
| `ARGSORT` | 120 | 605 ms | 0.3% | 5.0 ms |
| `MAP_CUSTOM1`'s neighbour `GET_ROWS` | 486 | 65 ms | 0.03% | 0.1 ms |

`MAP_CUSTOM1` is the MoE slot manager (`llama_moe_slot_runtime::build_slot_ids_tensor`
-> `ggml_map_custom1`, `n_tasks = 1`). It is the fourth largest op and it is
**single-threaded**: 28.3 s of a 205.6 s run during which seven of the eight cores
have nothing to do. Its two reported components are `pmgmt` 14.0 s (CPU inside
`process()`) and `pread_wall` 14.3 s (the one compute thread waiting for the six
reader threads).

That also corrects a claim I made from the byte count alone. I had said I/O was
"not on the critical path" because `pread_wall` is 14.3 s of 205 s. It is on the
critical path: it is 14.3 s of hard stall, not overlapped work, because prefill has
no lookahead prefetch. `lookahead_step = enabled && decode` gates the prefetcher to
decode, and its window is `kMaxDepth = 16` experts with a 2 x depth ping-pong -
built for a token's 8 selected experts, not for a prefill layer's 236. Hiding that
14.3 s needs a separate mechanism, not a knob.

### 26.2 Sixteen cores are not available

`/proc/cpuinfo` reports two clusters: cores 0-7 `spacemit,x100`, cores 8-15
`spacemit,a100`, and the run logs `num_cores: 16, num_perfer_cores: 8,
cpu_mask: ff00`. Only eight cores are in the mask and `6.50 / 8 CPUs utilized`.

The reason they cannot be combined is in `ime_env.cpp`:

    use_ime1 = (arch == a60 || arch == x100);
    use_ime2 = (arch == a100);

These are mutually exclusive: the x100 cluster runs IME1 kernels over an IME1 B
layout, the a100 cluster runs IME2 over an IME2 layout, and the selected arch fixes
`cpu_mask` (and therefore which cores the engine kernels and the f32 RVV paths run
on). `SPACEMIT_PERFER_CORE_ID` only reorders cores within the selected arch and
`GGML_ABORT`s on an arch mismatch. So there is no 16-core configuration: the
machine's other eight cores - the faster ones, at 2.2 GHz - cannot add engine
throughput to an IME2 run, and nothing in this profile can be made 2x by using
them.

### 26.3 Expert reads are already minimal, and the three matmuls do not re-read

Two hypotheses about the 28.3 s, both tested and both false.

No spare reads. `[moe-ssd]` at 4k reports `miss=9432` over 40 layers with
`unique/l=236`, and `bytes=15916 MiB`, which is 40 x 256 x 3 x 0.5 MB - the full
expert set exactly once per layer. `runs=9391 avg_run=1.0 zerocopy=100%`: reads are
already one expert each straight into the slot, and there is no second pass to
remove. `miss=9432` is close to `unique/l x layers = 9440`, so the bank does hold
an expert across the three matmuls of its layer; the `hit=0` in the same line is a
counter the shared-bank prefill path never increments, not a cache that misses.

No repeated id scan either. The tempting story was that gate, up and down hand
`process()` the same id tensor, so a memo would cut 14 s of scanning to a third.
Instrumenting the input (`LLAMA_MOE_ID_DIAG`) shows `MAP_CUSTOM1` fires **once per
layer per chunk**, not three times: 120 calls is 3 chunks x 40 layers, and at
512 tokens with `ub 1024` it is exactly 1 call per layer with `rows=2, ne0=8`. The
three matmuls share one call. So the 14.0 s is 120 x 117 ms of irreducible
single-threaded work over 32 768 ids per call, with no duplicate to remove.

Where inside those 117 ms it goes is not established. `clear_layer_cache` only
touches a 640-entry and a 256-entry int array, so it is not that; the two reported
numbers do not compose into 28.3 s on their own, so a section timer inside
`process()` is the next measurement rather than a change.

### 26.4 What this leaves

4k is 205.6 s = 23.78 tok/s. The four largest ops are `MUL_MAT_ID` 19.2%,
`GATED_DELTA_NET` 17.4%, `FLASH_ATTN_EXT` 17.3% and `MAP_CUSTOM1` 13.7%. Three of
the four have been measured to their per-op ceiling already (sections 22 and 24),
the fourth is single-threaded and unexamined. `MUL_MAT_ID` cannot improve without a
new engine kernel (section 25.3), and no op-level change reaches 200 tok/s, which
needs 4.9 ms per token at 10k against the 42 ms this build spends at 4k.

Precision: `538a01ea67932df3700293ec90255be0`, re-verified after the diagnostics
above were reverted.

## 27. The expert read is already at the device ceiling, and the MoE stall is 100% of it

Section 26.1 left the slot manager as the one large op not yet broken down, and
flagged I/O as a stall rather than overlapped work. Both are now settled, and one
of them overturns a premise this document has carried since §2.

### 27.1 `install` is 99.94% of the stall, and it is the read

`LLAMA_FW_PROBE=1` prints `moe / readids / install / writeids` per forward. For a
541-row prefill ubatch:

| section | time |
|---|---|
| `moe` (whole `process()`) | 13 378.9 ms |
| `install` (the expert read) | **13 371.0 ms** |
| `readids` | 0.96 ms |
| `writeids` | 0.65 ms |

So the 13.7 s I earlier guessed was bookkeeping does not exist: `install` is the
read, and `readids` plus `writeids` are under 2 ms. There is no CPU bookkeeping
worth attacking. `pmgmt` in the `[moe-ssd]` line is `process_ns`, the whole
callback, so `pmgmt 401.8 + 14026.1 + 13565.9 = 27 993.8 ms` is the same 28.3 s as
`MAP_CUSTOM1` - the two numbers were never separate costs, and §26.1's split of
"14.0 s CPU plus 14.3 s waiting" was wrong. It is one read, 28 s long.

### 27.2 The device is 1.05 GB/s, not 3.32

§2 measured 3165 MiB/s with fio at `direct=1, 1 MiB sequential`. That number is not
what this file gets. Measured directly on the expert files, total bytes over wall:

| streams | block size | aggregate |
|---|---|---|
| 1 | 1 MiB | 1.1 GB/s |
| 6 | 1 MiB | 1.037 GB/s |
| 6 | 4 MiB | 1.002 GB/s |
| 16 | 1 MiB | 1.028 GB/s |

1, 6 and 16 concurrent readers all land on ~1.03-1.1 GB/s, and block size does not
move it. The ceiling is the device, not the submission, so the plan in §24.5 - raise
queue depth to reach 3.32 GB/s and take 32 s to 9 s - is not available. The loader's
1058 MiB/s is the device's 100%.

Consequence for the budget: 10k prefill reads 16 834 MiB, which is 16 s at this
ceiling and cannot be reduced except by reading fewer bytes.

### 27.3 Sorting the reads cuts syscalls 8x and buys nothing

`accumulate_runs` assumes `pending` is built in ascending expert order. It is not:
the loop walks `(rank, row)` positions, so neighbours are ranks of one row. The
feasibility counter had been reporting the consequence all along - `avg_run = 1.00,
max_run = 2, syscalls = 99.6% of experts` - one pread per expert.

Sorting `pending` by expert id before install is safe by construction: slots are
assigned before the list is built and `slots[pos]` is already written, so every
expert still lands in the slot it had. Threads also had to stop taking work with a
strided `fetch_add` and each take a contiguous block, or six threads would walk six
interleaved sequences.

| | `avg_run` | `max_run` | syscalls |
|---|---|---|---|
| scan order | 1.00 | 2 | 99.6% |
| sorted (512 tok) | 4.47 | 59 | 22.4% |
| sorted (4k) | 6.17 | 103 | 16.2% |
| sorted (10k) | 8.22 | 114 | 12.2% |

Prefill did not move: 205.9 s against 205.6 s at 4k, inside the 3-5% drift. That is
the clean falsification - if the read were submission-bound, 8x fewer syscalls
would show. It is bandwidth-bound, per §27.2.

The change is kept because it is bit-exact and strictly reduces syscall pressure,
not because it measures faster.

### 27.4 Prefetch does not help, because there is no idle bandwidth

`install` is fully serialized with compute: 28 s during which seven cores wait. The
natural fix is to read the next layer while this one computes. `posix_fadvise(fd, 0,
0, POSIX_FADV_WILLNEED)` on the next enabled layer's file is the cheapest form - a
kernel hint, no slots, no locks, no arithmetic.

| 4k prefill | wall |
|---|---|
| no hint | 205.6 s |
| `LLAMA_MOE_FADVISE=1` | **207.8 s** |

Slightly worse. The reason is §27.2: the device is already saturated by the current
layer's read, so the prefetch has no spare bandwidth to use and only competes with
the read it was meant to hide. Overlap can only help when the device has headroom,
and this one does not. Reverted.

### 27.5 Where the MoE problem actually stands

At 10k, one ubatch: prefill **396.1 s / 8511 tokens / 21.49 tok/s**, expert bytes
16 834 MiB, so ~16 s of the 396 s is I/O at the device ceiling and ~380 s is
compute. moe md5 `538a01ea67932df3700293ec90255be0` re-verified on the final build.

The MoE stall therefore has no I/O component that any scheduling change can remove.
It is 236 experts x 3 GEMMs per layer run at 124 GMAC/s against a 747 GMAC/s engine
(section 25), and that is where the 28 s of wall time is spent waiting: not on the
disk, which delivers in 16 s what the engine takes 28 s of stall to consume.

### 27.5.1 The 10k op profile

`GGML_OP_PROFILE=1`, 8511 tokens, one ubatch - the target shape, so this is the
table to work from rather than the 4k one in §26.1:

| op | calls | time | share | vs 4k share |
|---|---|---|---|---|
| `FLASH_ATTN_EXT` | 20 | 119 412 ms | **29.8%** | 17.3% |
| `MUL_MAT_ID` | 240 | 68 380 ms | 17.0% | 19.2% |
| `GATED_DELTA_NET` | 60 | 62 973 ms | 15.7% | 17.4% |
| `MUL_MAT` | 782 | 44 380 ms | 11.1% | 11.7% |
| `SSM_CONV` | 60 | 32 732 ms | 8.2% | 8.3% |
| `MAP_CUSTOM1` | 80 | 18 414 ms | 4.6% | 13.7% |
| `CONCAT` | 60 | 14 231 ms | 3.5% | 4.0% |
| `ADD` / `UNARY` / `MUL` | 1500 | 10 973 ms | 2.8% | 3.2% |
| `RMS_NORM` / `ARGSORT` / `ROPE` | 502 | 3 472 ms | 0.9% | 1.2% |

Two shifts from 4k are worth stating. `MAP_CUSTOM1` falls from 13.7% to 4.6% for a
structural reason, not a fix: at 4k `ub 4096` the 4889 tokens split into two
chunks, and each chunk re-reads every expert, so 29.6 GB of expert bytes crossed
the bus for one prefill. At 10k with `ub 10240` there is one chunk and 16.4 GB, so
the I/O share halves by doing the work in one pass. Its 18.4 s is that 16 s floor
plus the 2-row first ubatch.

`FLASH_ATTN_EXT` rises to the top because attention is the only op here that grows
with context: 20 calls of 5.97 s each, one per attention layer (20 of the 40 layers
are attention, the rest are `GATED_DELTA_NET`).

The arithmetic, from the GGUF metadata rather than an estimate: 16 query heads, 2 KV
heads, `key_length = value_length = 256`. Causal QK is
16 x (8511^2 / 2) x 256 = 148.3 GMAC, and PV the same shape, so 297 GMAC in total.
119.4 s puts that at **2.49 GMAC/s**, against the ~43 GMAC/s measured for f32 vector
work in §22 - a 17x gap and the largest in the profile.

I first wrote this paragraph as "742 GMAC, 6.2 GMAC/s", which was an arithmetic slip:
742 GMAC would need about 40 query heads. §22's 297 GMAC / 2.17 GMAC/s was right and
this is the same computation with the new wall time.

### 27.6 The budget, restated with the measured device

| | needed for 200 tok/s at 10k | current |
|---|---|---|
| total for 8511 tokens | 42.5 s | 396.1 s |
| expert I/O floor | 16 s (device, immovable) | 16 s |
| compute | 26.5 s | 380 s |

Expert I/O alone is 38% of the entire 200 tok/s budget. Even with compute free, one
thread's worth of expert streaming at the measured ceiling would be 16 s of a 42.5 s
target, and compute would have to run at 14x its current rate to fit. That is the
honest shape of the remaining gap: not a tuning problem in this loader.

## 28. Flash attention transposes each K tile 133 times, and the fix is a taller Q tile

§27.5.1 put `FLASH_ATTN_EXT` at the top of the 10k profile at 29.8%, and §22 had
already split it at 4k. This is the same split at the target context, what it
exposed, and the one change that came out of it.

### 28.1 The section split at 10k

`GGML_FA_SECTIONS=1`, 8511 tokens, `Q_TILE = KV_TILE = 64`, 2 936 240 tiles, summed
over 8 threads:

| section | thread-s | share | cycles/tile |
|---|---|---|---|
| `k_repack` | 297.2 | **34.1%** | 101 222 |
| `qk_gemm` | 261.7 | 30.0% | 89 134 |
| `pv_gemm` | 137.8 | 15.8% | 46 921 |
| `softmax` | 67.1 | 7.7% | 22 865 |
| `v_repack` | 58.2 | 6.7% | 19 829 |
| `mask` | 49.8 | 5.7% | 16 974 |
| total | 871.9 | | |

Same shape as the 4k split in §22 (K repack 25.7% then, 34.1% now), so the earlier
conclusion still holds - the GEMMs are not the problem, and the repack is the
largest single section.

### 28.2 Why it is 133x redundant

`simd_gemm`'s microkernel is `C[RM x vl] += A[RM x K] * B[K x N]` and it walks B as
`B + kk * N` (`simd-gemm.h`), so B must be K-major. For QK that means the K tile has
to be turned into `K_f32[dk * KV_TILE + tk]`, and that transpose is where
`k_repack` goes.

The loop nest is q tile outer, kv tile inner. So for a given kv tile the same K data
is transposed once for every q tile that reaches it - 8511 / 64 = 133 of them. The
tile count says exactly that: 133 x 134 / 2 = 8911 kv-tile visits per (layer, head)
x 320 pairs = 2.85M, against 2 936 240 measured.

The primitive cost is also wrong by an order of magnitude: 101 222 cycles for 16 384
float moves is 6.2 cycles per float, where a contiguous copy should be well under
one. That is the same shape as the §24 GDN gap and I am not treating a standalone
microbenchmark as proof it can be fixed - the redundancy is the provable part.

### 28.3 A taller Q tile amortises it

If one transposed K tile serves four times as many query rows, the repack runs a
quarter as often. `GGML_FA_TILE_Q` is the knob; `work_size()` and the kernel's
`tile_rows = MIN(Q_TILE_SZ, ...)` already handle any height.

The cost is causal granularity: a taller q tile reaches further into the KV range and
evaluates tiles that are entirely masked. At 8511 tokens that is +2.3% MAC at 128 and
+6.8% at 256 on the two GEMMs, against -50% and -75% of the repack.

4k, `ub 4096`:

| `Q_TILE` | prefill | tok/s | `FLASH_ATTN_EXT` |
|---|---|---|---|
| 64 | 205.6 s | 23.78 | 35.74 s |
| 128 | 203.9 s | 23.97 | 32.26 s |
| **256** | **197.9 s** | **24.70** | **29.98 s** |
| 512 | 201.9 s | 24.22 | 32.76 s |

10k, one ubatch:

| `Q_TILE` | prefill | tok/s | `FLASH_ATTN_EXT` |
|---|---|---|---|
| 64 | 396.1 s | 21.49 | 119.41 s |
| **256** | **346.8 s** | **24.54** | **78.78 s** |
| 512 | 346.7 s | 24.55 | 78.20 s |

256 is the choice. 512 is level with it at 10k (2.1 s apart, inside the 3-5% drift)
and 4 s worse at 4k, where the taller tile's scratch stops fitting L1. The 10k gain is
larger than the 4k one because a longer sequence has more q tiles to amortise over:
the repack drops 75% while the extra masked work stays a single-digit percentage.

### 28.4 The dispatch threshold had to be decoupled

`use_tiled` was gated on `neq1 >= Q_TILE_SZ`, so raising the tile to 256 would have
pushed every batch of 64-255 rows onto the generic non-tiled path. Neither the 4k nor
the 10k measurement would have shown it: those chunks are 4096 and 8511 rows. The
threshold is now `GGML_FA_TILE_Q_MIN = 64`, separate from the tile height, and the
kernel clamps to the real row count as before.

Checked on the path this would have broken, `-ub 128`, and on the masked path the
tile size actually touches - a 435-word prompt with a real causal mask, which is the
same check that caught the m4 precision failure in §25.3:

| check | md5 |
|---|---|
| standard prompt, `538a01ea...` reference | `538a01ea67932df3700293ec90255be0` |
| 435-word prompt, `-ub 1024`, reference `9df75ffe...` | `9df75ffe92613a3f028587a53f6e69da` |
| 435-word prompt, `-ub 128` | `9df75ffe92613a3f028587a53f6e69da` |

All three unchanged. Tile height only decides how many query rows share one pass over
K; each row still softmaxes over the same KV tiles in the same order.

### 28.5 Where this leaves the target

| | before §28 | after |
|---|---|---|
| 4k prefill | 205.6 s / 23.78 tok/s | 197.9 s / 24.70 tok/s |
| 10k prefill | 396.1 s / 21.49 tok/s | **346.8 s / 24.54 tok/s** |
| `FLASH_ATTN_EXT` at 10k | 119.4 s (29.8%) | 78.8 s (22.8%) |

The 10k op profile after the change: `MUL_MAT_ID` 68.1 s (19.7%),
`FLASH_ATTN_EXT` 78.8 s (22.8%), `GATED_DELTA_NET` 62.8 s, `MUL_MAT` 41.5 s,
`SSM_CONV` 31.0 s, `MAP_CUSTOM1` 16.2 s.

The same section split after the change (`Q_TILE = 256`, 760 240 tiles) shows where the
time went instead:

| section | 64 | 256 |
|---|---|---|
| `qk_gemm` | 261.7 s | **274.9 s** |
| `pv_gemm` | 137.8 s | 137.8 s |
| `k_repack` | 297.2 s | **80.9 s** |
| `softmax` | 67.1 s | 88.0 s |
| `mask` | 49.8 s | 77.1 s |
| `v_repack` | 58.2 s | 15.9 s |
| total | 871.9 s | 674.7 s |

The transposes fell as predicted (K 3.7x, V 3.7x, matching the 133 -> 34 q-tile
count) and the per-tile cost is unchanged at ~106K cycles, so that gain is
all from doing it fewer times. Tiles fell 2 936 240 -> 760 240, a factor of 3.86.

Two sections grew: `qk_gemm` because the taller tile evaluates masked work, and
`mask` 49.8 -> 77.1 s. Absent from this run is `qk_gemm`'s own overhead, which is
not in `simd_gemm`: the loop does `memset(KQ, ...)` over the full Q_TILE x KV_TILE
tile and then `ggml_vec_scale_f32` over the same tile, both per kv tile per q tile.
At 256 that memset alone is 64 KB per visit, more than the entire K tile it
accompanies.

Attention is still the largest op, and 78.8 s against 297 GMAC is 3.77 GMAC/s, so
there is more in it. What is left of the repack is now 25% of its former self rather
than gone: the remaining 34 q tiles still each transpose every K tile they reach.
Removing the rest needs the loop nest inverted so K is transposed once per kv tile
and reused across all q tiles, which means holding online-softmax state for every q
tile at once - a restructure, not a constant.

### 28.6 Dropping the per-tile clear, and two GEMMs that should cost the same

`qk_gemm` being 40.8% of attention is not all GEMM. The loop zeroes the 64 KB `KQ`
tile and then scales it 64 KB at a time, so a tile that the GEMM writes once is
touched five times. The zeroing exists only because the microkernel seeds its
accumulators with `vle32(C)` - it accumulates into C rather than overwriting.

`simd_gemm_nc` seeds them with `vfmv(0.0f)` instead, which is the same bit pattern
for every accumulator as loading a cleared tile, so the clear drops out with no
change to the result. The scale pass stays: folding it into `Q_q` or into the K
repack would rewrite `(a*b)*s` as `(a*s)*b`, which rounds differently.

| 10k | before | after |
|---|---|---|
| prefill | 346.77 s / 24.54 tok/s | **346.08 s / 24.59 tok/s** |
| `FLASH_ATTN_EXT` | 78.78 s | 76.13 s |
| 4k `FLASH_ATTN_EXT` | 29.98 s | 29.51 s |

Small, but it is two of the five passes over that tile gone, and both md5 checks
hold.

### 28.7 A concrete lead: the two GEMMs differ by 2x with identical shapes

From the same `Q_TILE = 256` section run, per tile:

| | cycles/tile | MAC/tile | MAC/cycle |
|---|---|---|---|
| `qk_gemm` | 361 640 | 4.19M | **11.6** |
| `pv_gemm` | 181 292 | 4.19M | **23.1** |

Same macro shape, `256 x 64 x 256` both, same kernel, and QK takes twice the cycles.
Both read about 512 KB of A per tile (QK re-reads `Q_q` twice at `N = 64`, PV
re-reads `KQ` eight times at `N = 256`), so the obvious traffic explanation points the
wrong way. This is the same kind of unexplained 2-3x that §24 found in GDN and §28.2
found in the K repack, and like those it is not something a constant fixes. It is the
next thing to measure rather than guess at.

## 29. The full op profile, and what it says about the target

### 29.1 Shape-keyed profile

`GGML_OP_PROFILE=1` only totals by op, which hid the reason `MUL_MAT` looked
slow (61 GMAC/s by my own arithmetic) while `MUL_MAT_ID` looked fast. Adding the
shape to the key (`scripts/op_profile_shape.py`, on with
`GGML_OP_PROFILE_SHAPE=1`) shows the spread inside one op.

4k run, 4 889 tokens in two ubatches, 201 s total:

| op | shape | calls | time |
|---|---|---|---|
| `GATED_DELTA_NET` | f32 w=128x16 -> 4096x**4224** | 30 | **30.1 s** |
| `MUL_MAT_ID` | q4_0 w=2048x512 -> 512x8x4096 | 80 | 21.8 s |
| `FLASH_ATTN_EXT` | f32 -> 256x16x4096 | 10 | 20.3 s |
| `MAP_CUSTOM1` | i32 8x4096 / 8x793 | 80 | 30.4 s |
| `SSM_CONV` | f32 w=**4099**x8192 -> 8192x4096 | 30 | 12.9 s |
| `MUL_MAT` | q4_0 w=2048x**8192** -> 8192x4096 | 40 | 7.5 s |
| `MUL_MAT` | q4_0 w=4096x2048 -> 2048x4096 | 40 | 4.0 s |
| `CONCAT` | f32 w=3x8192 -> 4099x8192 | 30 | 7.2 s |
| `MUL_MAT` | f32 w=2048x256 -> 256x4096 | 40 | 3.1 s |

The shapes also pin down the architecture, which the earlier sections guessed at:
`SSM_CONV`'s 8192 is d_inner, `GDN`'s 4224 = 4096 + 128 is `S_v*(H*n_tokens)` +
`S_v*S_v*H`, so `S_v = 128, H = 32`. 10 full-attention layers and 30 GDN layers
add to the 40 this build reports.

The `MUL_MAT` conclusion from §28.7 does not survive this: at 218 GMAC/s the op
average is dragged down by genuinely small shapes (`w=2048x256` at 27 GMAC/s),
and its large Q4_0 shapes run at 344-365 GMAC/s. That is the best rate anything
in this build reaches, so §28.7's "the two GEMMs differ by 2x with identical
shapes" is an attention-local effect, not a `simd_gemm` property.

### 29.2 `SSM_CONV` is a strided gather, 20x off a streaming bound

`w=4099x8192` is 134 MB and each call takes 430 ms, i.e. 313 MB/s. The op reads
row `i` of a `[d_conv-1+n_t][d_inner]` tensor, so consecutive channels sit
`ncs*4 = 16.4 KB` apart: every token touches 8192 separate cache lines and uses
16 bytes of each. A 16-float line covers tokens `t..t+11` for one channel, so the
lines are reusable across tokens only if the whole 512 KB of them stays in L2.

Both loop orders were already tried (§20) and row-outer is slower, because the op
is a transpose: `src0` is token-fastest and `dst` is channel-fastest, so one side
is always strided. What has not been tried is tiling it as a real transpose - read
a `[16 tokens][64 channels]` block contiguous per channel into a 4 KB scratch,
swap it, write 16 rows of 64 contiguous floats. That makes both sides
cache-line-sized, and the streaming bound for 134 MB in plus 134 MB out is ~27 ms
against the measured 430 ms.

### 29.3 Fusing the four GDN passes is falsified: it is call-bound, not bandwidth-bound

The delta-rule recurrence stores its state transposed, so row `j` is contiguous,
and per token the generic code walks the whole `S_v x S_v` matrix four times:
scale by `exp(g)`, project onto `k`, rank-1 update, project onto `q`. Every step
touches only row `j`, so I fused them into one loop over `j` so that each 512-byte
row is used four times while still in L1 - 384 KB of traffic per token-head down
to 128 KB, with the same `ggml_vec_*` calls in the same order, bit-exact by
construction.

| | generic | row-fused |
|---|---|---|
| `GATED_DELTA_NET` 4k | 35.86 s | **36.97 s** |

Slower. So the traffic was never the problem. Counting instead of guessing: per
token-head the fused loop still makes 128 rows x 4 calls of a 128-element helper,
i.e. 512 short vector routine calls, each with a prologue and - for the two dots -
a `vfredusum`. Per call that is 32 heads x 4096 tokens x 512 = 67M calls, and at
the measured 410 ms per call with 8 threads that is ~1 600 cycles per call. The
arithmetic is 4 x 128 x 128 = 65 536 MAC per token-head, so `GDN` runs at
**7.5 GMAC/s** - 50x below the Q4_0 GEMM rate, and it is the call overhead, not
the multiply.

What would actually help is one RVV routine per row that does scale, dot, update,
and dot in a single pass over `i`. That is tractable because the RVV
`ggml_vec_dot_f32` is a single `vsum` accumulation plus `vfredusum` (vec.cpp:88),
so its order can be reproduced exactly. It is a kernel to write, not a loop to
reorder.

### 29.4 What the target actually costs

MAC counts derived from the shapes above, not from a parameter count:

| op | MAC | time | rate |
|---|---|---|---|
| `MUL_MAT_ID` | 4.92 TMAC | 39.5 s | 125 GMAC/s |
| `MUL_MAT` | 5.24 TMAC | 24.0 s | 218 GMAC/s |
| `FLASH_ATTN_EXT` | 1.42 TMAC | 31.4 s | 45 GMAC/s |
| `GATED_DELTA_NET` | 0.27 TMAC | 35.9 s | 7.5 GMAC/s |
| everything else | - | 70 s | - |
| **total** | **11.85 TMAC** | **201 s** | **59 GMAC/s** |

At 8 511 tokens that is ~21 TMAC. 200 tok/s means finishing in 42.6 s, so the
whole prefill would have to average **495 GMAC/s**, with no non-GEMM time at all.

The best rate this build reaches anywhere is 365 GMAC/s (Q4_0 `MUL_MAT`,
`w=2048x8192`). The IME2 figure in §3 is 747 GMAC/s peak. IME1 on the X100
cluster is a second engine, and the `use_ime1` / `use_ime2` exclusivity in
`ime_env.cpp:259` is a software choice of one preferred cluster, not a hardware
constraint - but two clusters at the measured 365 GMAC/s is 730 GMAC/s, and
495 GMAC/s of that would have to be sustained with a zero-cost attention, GDN,
mask and expert-read tail. Attention cannot sit on that engine at `N = 64` tiles,
and the chunked GDN reformulation that would let it is a reassociation, which the
md5 invariant forbids.

So the honest statement is: **10k prefill above 200 tok/s is not reachable on this
hardware while the greedy output must stay bit-identical.** The remaining
headroom in the current structure is real but bounded - the three linear-attention
ops plus `CONCAT` are 107 s of the 201 s and are memory-shaped work that should
cost ~15 s, which is the largest single block left that does not touch the
arithmetic. That is the work worth doing; it takes the run to roughly 40 tok/s at
10k, not 200.

## 30. Decode: the harness finally runs, and a bigger draft is not better

### 30.1 Why the DSpark figure had never been measured

Section 17.3 recorded three failures and concluded DSpark needed an integration
fix. Two of those were artefacts of how it was invoked:

- `llama-cli ... -no-cnv` prints `--no-conversation is not supported by
  llama-cli` and drops into the interactive loop, where it blocks on stdin. The
  "hang" was a prompt waiting for a line that never came. The flag for one-shot
  use is `-st` / `--single-turn`.
- `[spec] failed to measure draft model memory: failed to create llama_context
  from model` looks fatal and is not. `common_get_device_memory_data` in
  `common/fit.cpp:66` creates a context with `ctx_other == nullptr`, and
  `llama-context.cpp:104` refuses that for a dflash model. The caller at
  `tools/server/server-context.cpp:896` catches it and continues; the only
  consequence is that the draft's bytes are not added to the fit target. The
  draft context built later, at `server-context.cpp:972`, does set
  `cparams.ctx_other = ctx_tgt`.

So the pipeline was never broken. `llama-completion` has no speculative flags at
all, which is why every earlier attempt through it failed; `llama-cli` is a
`server_context` front end and does load the draft.

### 30.2 The acceptance sweep, on prose instead of one short prompt

`-n 128 -st --temp 0 --seed 1`, prompt `"One two three four five six seven eight
nine ten"`, which produces open-ended prose, against the
`"The capital of France is"` control:

| draft max | prose tok/s | notes |
|---|---|---|
| none | **2.9** | |
| 1 | 2.9 | |
| 2 | 2.8 | |
| 3 | 2.4 | |
| 5 | 2.3 | |
| 10 | **1.1** | `acc=0` on most rounds |
| 10 (Paris prompt) | 4.1 - 4.8 | `draft=10 acc=9` |

`LLAMA_SPEC_PROBE=1` shows what happens: on the Paris prompt a round drafts 10 and
accepts 9; on prose the same 10 drafts accept 0, 0, 1, 2, 3. Verification widens
the per-round expert union, so at `acc=0` the round costs a full 11-position
target pass plus 10 draft passes to emit 1 token, and throughput lands at 1.1
tok/s - **2.6x slower than not speculating at all**.

This falsifies §19.3's reading that draft max 10 is the right operating point.
That sweep ran the Paris prompt, where acceptance is near 1.0, and the curve it
measured is a property of that prompt, not of the pipeline. §19.4's "pad fast
path, D=10 -> 5.4-5.8 tok/s" is a best case, not the state of decode.

The fix this points at is not a constant: draft length has to follow observed
acceptance. An adaptive draft that tracks recent acceptance and shrinks to 1-2
when it collapses would keep the 4-5 tok/s high-acceptance case and remove the
1.1 tok/s regression, which is a real change to the shape of the curve rather
than a tuning knob.

### 30.3 Memory bandwidth of the board, measured

`les-core-real.gguf` is 1 595 148 512 B and fits in page cache:

| readers | aggregate |
|---|---|
| 1 (warm `dd`) | **4.4 GB/s** |
| 2 | 3.5 GB/s |
| 4 | 7.2 GB/s |
| 8 | **9.0 GB/s** |

The 2-reader figure is below 1 reader because the two `dd`s split 128 MB blocks;
read it as noise in the harness, not a bandwidth cliff.

This gives decode a second ceiling to check against. Plain decode has to stream
the whole dense core once per token: 1.595 GB at 4.4 GB/s is **362 ms/token =
2.76 tok/s**, against the measured 2.9. So un-speculated decode is exactly at its
dense-weight streaming bound and there is nothing to win inside the kernels.

Speculation is the only way past it, because one round reads the dense weights
once for up to 11 positions. At `acc=9` the naive bound would be
1.595 GB / 9.0 GB/s = 177 ms per round for 10 tokens, i.e. ~56 tok/s. The
measured 4.1-4.8 says rounds are nowhere near bandwidth-bound at that point: they
are bound by round overhead - draft passes, the widened expert union, and the
serial phase chain in §19.4. That is where a 20 tok/s attempt would have to work,
and it is overhead, not bytes.

### 30.4 Both targets, against measured ceilings

| target | needs | best measured | verdict |
|---|---|---|---|
| 10k prefill 200 tok/s | 495 GMAC/s aggregate over ~21 TMAC | 365 GMAC/s peak any-op | out of reach |
| B=1 decode 20 tok/s | 50 ms/token | 2.9 (plain), 4.1-4.8 (D=10, high acceptance) | out of reach as specified |

Decode's 50 ms budget against a 362 ms dense-weight stream is the harder of the
two. It improves only by amortising the stream over more accepted tokens, which
is a speculative-decoding scheduling problem, and the acceptance measured on
ordinary text is 0-2 in 10.

### 30.5 An adaptive draft length, tried twice and removed both times

§30.2 says the draft length has to follow acceptance rather than sit at the
configured maximum. Making that happen is a slot-level AIMD rule: grow by one on
a fully accepted round, halve on a round that accepts nothing, otherwise settle
at the acceptance just seen. Implemented in `server_slot` and read back through
`get_n_draft_max()`, which already existed as the per-round cap hook.

Both variants measured, prompt `"One two three four five six seven eight nine
ten"`, `-n 128`, and the Paris control for the high-acceptance case:

| variant | prose tok/s | Paris tok/s |
|---|---|---|
| plain, no draft | 3.0 - 3.2 | 4.1 - 4.8 (D=10) |
| fixed D=10 | **1.1** | 4.1 - 4.8 |
| AIMD, clamp at 1 | 1.5 | 4.2 |
| AIMD, allowed to reach 0 + probe every 8 rounds | **1.7** | 4.0 |

The first version keeps speculation on and only shrinks it. That cannot work,
and the sweep in §30.2 says why: draft 1 is already break-even on prose (2.9 vs
2.9), so any round that drafts at all costs what it saves. The gain over fixed
D=10 is real but the result is still worse than not speculating.

The second version lets the cap reach 0, which makes `get_n_draft_max()` return 0
and the decode loop take the plain path, plus a one-token probe every 8 rounds so
a predictable stretch is picked up again. Measured 1.7, not the ~3.0 that "off
when unproductive" predicts. The reason is in the growth rule: a probe that
accepts its single token satisfies `acc == drafted`, which grows the cap back to
2, 3, 4..., so the rule keeps climbing back into drafts that collapse. Removing
growth entirely would fix that but leaves the rule unable to track a genuinely
high-acceptance stretch, i.e. it stops being adaptive.

Both reverted. `tools/server/server-context.cpp` is back to pristine and the
build re-verified: prose 3.0 - 3.2 tok/s, md5 `538a01ea...`.

What the evidence supports is narrower than an algorithm: **speculation pays on
the prompt it was tuned on and costs 2.6x on ordinary continuation**, and no
draft-length policy can change that, because the crossover is at draft 1. The
correct default for this target is plain decode; `--spec-draft-n-max 10` is only
right when acceptance is known to be high, which for a served model means
measuring it per request rather than passing a flag.

### 30.6 Fixing it instead of replacing it: `SSM_CONV` as a blocked transpose

§29.2 left a concrete plan, and it worked. The op reads `s[i1*ncs + tap]` across
channels, a 16.4 KB stride at prefill, and writes `x[it*nr + i1]` contiguously.
§20 had already shown that flipping the loops just moves the stride to the write
side, so the transposition has to happen somewhere.

It happens in a per-thread L1 buffer now. `ssm_conv_nc4_blk` takes 32 channels x
32 tokens at a time:

- read `BT+3` contiguous floats per channel - one and a bit cache lines,
- transpose through a 4 KB scratch with a 128 B strided store,
- write 32 contiguous floats per token row.

All three steps are line-sized. The arithmetic is the generic expression
`((s0*c0 + s1*c1) + s2*c2) + s3*c3` evaluated per token in the same order, and
`ssm_conv_rvv.cpp` is compiled with `-ffp-contract=off`, so it is bit-exact by
construction rather than by luck.

| | before | after |
|---|---|---|
| `SSM_CONV` 4k | 17.02 s | **4.96 s** |
| `SSM_CONV` 10k | 30.84 s | **9.76 s** |
| 4k prefill | 198.31 s / 26.65 tok/s | **182.36 s / 26.81 tok/s** |
| 10k prefill | 346.08 s / 24.59 tok/s | **324.02 s / 26.27 tok/s** |

md5 `538a01ea67932df3700293ec90255be0` and `9df75ffe92613a3f028587a53f6e69da`,
both unchanged. Note the 4k tok/s barely moves despite the 12 s saving: the 4k
figure is 4 889 tokens over two ubatches and the saving lands almost entirely in
the second, so tok/s is dominated by the first.

The op is now 9.76 s at 10k against 134 MB in plus 134 MB out, i.e. 2.7 GB/s of
DRAM traffic, so it is close to the 4.4 GB/s streaming bound and there is little
left in it.

### 30.7 GDN is not call-bound: two kernel rewrites, both slower

§29.3 blamed `GATED_DELTA_NET`'s 7.5 GMAC/s on helper-call overhead - 128 rows x 4
`ggml_vec_*` calls per token-head, each moving only 128 floats. Two kernels were
written to test that, both reproducing the helpers' own intrinsics and chunk order
and both bit-exact (md5 unchanged):

| form | calls/token-head | `GDN` 4k |
|---|---|---|
| generic four loops | 512 | 35.86 s |
| one call, four steps fused per row | 1 | **54.70 s** |
| four calls, one per pass | 4 | **37.34 s** |

The one-call form is the instructive failure. Fusing per row turns each row into
`dot` -> `vfredusum` -> `vfmv_f_s` (vector-to-scalar) -> `dj` -> `vfmadd` ->
`dot` -> `vfredusum`. Each reduction is 40-60 cycles of pure latency with nothing
to overlap, and 128 rows of it is 7 680 cycles per token-head: 32 heads x 4096
tokens over 8 threads at 1.8 GHz predicts ~70 s against 54.7 measured, so the gap
is a dependency chain, not a mystery. The generic code is fast for exactly the
reason the fused one is slow - four separate passes let the out-of-order core
overlap 128 independent reductions.

The four-pass version keeps that structure and only removes the call overhead,
and it lands at 37.34 s against 35.86. That is the actual answer: the overhead was
not there. GCC inlines `ggml_vec_dot_f32` and friends (`inline static` in vec.h),
so "512 calls" was always 512 inlined loops, and the prologue the hypothesis
counted does not exist in the generated code.

Both reverted. `GATED_DELTA_NET` stays at 35.9 s / 398 us per call, i.e. 7.5
GMAC/s, and the reason is still unexplained - the same shape of gap that §28.7
found between `qk_gemm` and `pv_gemm`. What the three attempts together do
establish is what it is *not*: not DRAM traffic (§29.3), not call overhead, and
not the loop order (§20). What is left is the memory access pattern inside a
128-element row across 128 rows, which is 64 KB per token-head and should be L2
resident.

### 30.8 State after this round, and the reference hashes to check it against

| | before §30.6 | now |
|---|---|---|
| 4k prefill | 198.31 s / 26.65 tok/s | **185.35 s / 26.38 tok/s** |
| 10k prefill | 346.08 s / 24.59 tok/s | **325.34 s / 26.16 tok/s** |
| `SSM_CONV` 10k | 30.84 s | **9.76 s** |
| decode, plain | 3.0 - 3.2 tok/s | unchanged |
| decode, D=10 on prose | 1.1 tok/s | unchanged |

Three reference hashes, all on the build carrying §28-30:

| config | md5 |
|---|---|
| `-p "The capital of France is" -n 60` | `538a01ea67932df3700293ec90255be0` |
| 435-word text, `-ub 1024 -n 32` | `9df75ffe92613a3f028587a53f6e69da` |
| 10k text, `-ub 10240 -n 32` | `35abb48ddafd70f4e11bf3b063dbd7ba` |

The third is a new anchor: the 10k configuration had a timing figure recorded but
no output hash, so a regression there could only be caught by the shorter tests.
It was captured once on this build and should be re-checked on the next change that
touches attention, SSM or the MoE path.

Read the 4k row carefully: tok/s went slightly *down* (26.65 -> 26.38) while wall
time fell 12.96 s. The 4k figure is 4 889 tokens over two ubatches and the saving
lands in the second one, so tokens/s - which divides by total time - understates
it. The 10k single-ubatch figure is the one that reflects the change.

Also worth recording explicitly, because §29.4 and this section together answer the
objective: **both targets are out of reach on this hardware under the bit-exact
constraint.** Prefill needs 495 GMAC/s sustained over ~21 TMAC where the best any
single op reaches is 365; decode needs 50 ms/token against a 362 ms dense-weight
stream at the board's measured 4.4 GB/s. The work above is what remains reachable:
memory-shaped ops that were 20x off their streaming bound were brought to ~2.7 GB/s
of it, and the ops that are genuinely arithmetic-bound were left alone because
each attempt to rearrange them made them slower.

## 31. Three ways to restructure the MoE GEMM, and why the current one wins

`MUL_MAT_ID` is the second largest op at 10k (68.2 s, 21.0%) and runs at 125 GMAC/s
against dense `MUL_MAT`'s 365. The prefill path in `spacemit/ime.cpp` explains the
shape: it splits the pool across *output columns* (`nth_es = 1`, `nth_n = nth`) and
then walks every assigned token one at a time, calling

```c
gemm_kernel(b_blk_len, a_token, src0_cur, b_col_zp, dst_token, 1,
            src0_cur_end - src0_cur_start, b_k_blks, ne01);
```

so each call is a single-row GEMV over `ne01 / nth = 64` of the expert's 512 output
rows. `moe_gemm_kernel_m2` would batch two rows, but it is only installed when
`INTER_SIZE != 256`; the Q4_0 `_hp` path this build uses gets `nullptr` and always
takes the per-token branch.

Three restructurings were tried at 4k (`ub 4096`, `-n 1`, so the figure is one
number for the whole 4 889 tokens). Every one is bit-exact: each output element
stays a single dot product over K with the same operands, and only the order in
which independent elements are produced changes. All three were confirmed with
both md5 anchors before the timing was read.

| layout | `ncols` per call | `MUL_MAT_ID` | prefill |
|---|---|---|---|
| current: split columns, token inner | 64 | **39.36 s** | **185.6 s / 26.34 tok/s** |
| column block outermost | 32 | 52.52 s | 196.1 s / 24.93 tok/s |
| split tokens, do not split columns | 512 | 69.15 s | 213.4 s / 22.91 tok/s |

### 31.1 The column-block-outer falsification

The hypothesis was that the per-token call re-reads the thread's whole 73.7 KB
weight slice (64 rows x 1152 B) on every token, so for one expert with 266 assigned
tokens at 10k that slice is walked 266 times. Hoisting a 32-row block (36.9 KB)
outside the token loop would let it stay in L1.

It is 33% slower, which is the informative part. Halving `ncols` from 64 to 32 and
doubling the call count costs 1.33x, so with a cost model `T = fixed + a*ncols`:

```
2 (f + 32a) / (f + 64a) = 1.33   ->   f ~ 32a
```

At `ncols = 64` that puts one third of the call's time in fixed cost. The panel is
also not being re-read from DRAM - the whole run moves 16.4 GB while the
re-read model implies ~100 GB - so the redundancy was already absorbed by L2 and
there was nothing for the hoist to save.

### 31.2 The token-split falsification, and the limit of the cost model

Taken naively, `f ~ 32a` says: raise `ncols`. Splitting tokens instead of columns
gives every call the full `ne01 = 512` rows (`f / (f + 512a)` = 6% instead of 33%)
while still leaving all eight threads on the *same* expert, so its repacked weights
stay shared in L2. That sharing is what the earlier thread-split-by-expert attempt
(§25, 33.1 -> 44.5 s) destroyed: eight threads on eight experts is a 4.7 MB working
set.

It is 1.76x slower. So the cost model is wrong, and the reason is visible in the one
thing the three rows of the table actually vary. With the current layout the eight
threads read eight *disjoint* eighths of the expert panel at once, and together they
pull the whole 589 KB as one coalesced sweep. With the column block outermost they
cover half the panel and revisit the boundary twice as often. With the token split
all eight threads read the *same* 589 KB simultaneously at different token offsets,
so the memory system sees eight interleaved streams over one buffer.

Same aggregate bytes in all three cases; only the stream structure differs. The
current layout already has the best one, and per-call fixed cost is not the lever -
whatever `a` and `f` really are, they are not separable the way the two-parameter
model assumes.

### 31.3 Where this leaves the op

`MUL_MAT_ID` is at 125 GMAC/s because a single-row GEMV is what the engine is being
asked for, and §25 already measured the ceiling on batching those rows: four rows
gathered into one `m4` call reached only 1.16x, and it was not bit-exact because
`quantize_a_4row_i8_hp` shares one max across the four rows. A per-row-scale variant
would need four packed scale operands and four scale-product chains in the inner
loop, which is a rewrite of the assembly rather than an extra load, and this
section's result puts its expected value at roughly 10 s out of 325 s.

The three falsifications are worth keeping as a unit: they rule out both of the
cheap mechanisms (panel reuse, call amortisation) and leave only the expensive one,
which is already measured at 1.16x.

Environment note found while looking at this: `spine_mem_pool.cpp` opens
`/dev/tcm_sync_mem`, which does not exist on this board - only `/dev/tcm` (char
10:260) does, and it opens, mmaps and round-trips a write correctly. The library's
TCM staging paths are therefore all dead here and every MoE call reads its panel
from cache, which is consistent with the re-read being absorbed by L2 rather than
DRAM. The name is not interchangeable: `/dev/tcm_sync_mem` is the sync/shared
region the barrier pool wants (512 KB, and failing it falls back to heap without
affecting the GEMM), while the weight staging wants the driver's own TCM geometry.

## 32. `Q_TILE` 512, and a calibration warning that invalidates cross-session numbers

§28.3 raised `Q_TILE` from 64 to 256 to amortise the K repack. The next question was
whether it should go further, since the transpose count falls as `8511 / Q_TILE` and
traffic for K and V falls the same way. It was swept at 10k, one build each, run back
to back.

| `Q_TILE` | prefill | `FLASH_ATTN_EXT` | md5 |
|---|---|---|---|
| 256 | 368.8 s / 23.08 tok/s | 78.09 s | all three ok |
| **512** | **362.2 s / 23.50 tok/s** | **76.17 s** | **all three ok** |
| 1024 | 373.4 s / 22.80 tok/s | 90.35 s | all three ok |

512 is adopted: 6.6 s off prefill and 1.9 s off attention against 256 measured
adjacently, bit-exact on all three anchors. 1024 gives the time back and 12 s more -
the `KQ` tile is `Q_TILE * KV_TILE` floats, so it grows to 256 KiB per thread and the
per-thread scratch to 1.63 MiB (13 MiB across 8 threads), and past 512 the tile stops
being reused from L2 before the next KV tile overwrites it.

Scratch per thread at 512 is 212 992 floats (832 KiB), 6.5 MiB across the pool,
against 416 KiB / 3.3 MiB at 256.

### 32.1 The warning: 325 s and 368 s are the same build

Every 10k figure recorded before this section was taken at 325-326 s. The first
`Q_TILE = 256` runs in this session also read 325-326 s, then five consecutive runs of
*unmodified* code read 362-373 s. The board drifted by 43 s, 13%, partway through the
session, and nothing in the build changed.

Two consequences, both of which cost time here:

- Three `clock_gettime`/`rdcycle` instrumentation attempts looked like they were
  adding 45 s of overhead. They were not. The control - `Q_TILE = 256` with
  `rvv_kernels.cpp` restored from git and no instrumentation at all - measured
  368.8 s, against 368.9 s for the instrumented build. Instrumentation cost was
  inside the noise; the drift was doing the damage.
- **Only adjacent A/B comparisons are valid from here on.** The three rows of the
  table above were taken in sequence on one machine state and are comparable to each
  other. Any comparison against a 325 s figure from an earlier session is not.

For the same reason §30.8's "26.16 tok/s at 10k" should be read as "26.16 tok/s on
the fast machine state", with 23.50 tok/s at the same `Q_TILE = 512` on the state seen
in this session.

### 32.2 What did not work, recorded so it is not retried

The section timers never printed. `GGML_FA_SECTIONS=1` was wired to a static
destructor in `spacemit_kernels::rvv` and later to `std::atexit` registered from that
namespace, and neither produced output in a dynamically linked `llama-completion`,
which also means the `k_repack` share at `Q_TILE = 256` and 512 is unmeasured. The
only thing the attempt established is that `rdcycle` and `clock_gettime` are both
affordable at this call frequency.

The 2% attention gain from 512 against a 19% loss at 1024 is the useful signal
instead: whatever the sections cost, they are not dominated by a term that keeps
shrinking as `Q_TILE` grows.

## 33. RETRACTED - the numbers below were measured against dead code

**This section's measurements are void.** Every ablation in it patched
`spacemit_kernels::rvv::forward_flash_attn_ext_tiled` in
`spacemit/rvv_kernels.cpp`. That function is never called. `GGML_OP_FLASH_ATTN_EXT`
dispatches to `ggml_compute_forward_flash_attn_ext_tiled`, a `static` function at
`ggml/src/ggml-cpu/ops.cpp:8557` with a different loop structure. The instrumented
translation unit was linked in and made the recorded deltas look plausible, but the
running binary was unmodified, so the 3.69 / 3.28 / 2.87 s figures are run-to-run
noise. The replacement measurement is §34.

What survives from this section, and what does not:

- Survives: the direction is still closed off, but for a measured reason now, not this
  one (§34).
- Survives: the environment note about the SSH drops and `ServerAliveInterval=30`.
- Does not survive: every timing figure, and the inference drawn from them.
- Does not survive as a reason to reject loop inversion: the argument now rests on
  §34, which puts the K pack at a different share.

The lesson worth keeping: before attributing a delta to a patch, confirm the patched
function is reachable. A `static` function with two copies in the tree and no
`[[maybe_unused]]` looks identical in either case, and the build succeeds either way.

<details><summary>Original section text, kept for the record</summary>

### 33.1 Original text

§28.1 put `k_repack` at 34.1% of attention at `Q_TILE = 64`, and the planned
follow-up was to invert the loop nest so a K tile is transposed once per KV tile
instead of once per q tile (133 times). §32 then swept `Q_TILE`, and the sweep
argued against that plan without being designed for it: 256 -> 512 halves the
transpose count *and* the K/V re-read traffic, and bought 2.5% of
`FLASH_ATTN_EXT`, not the ~13% a 34% share would predict.

Rather than infer from that, the repacks were ablated directly. Each switch runs the
pack only on the first KV tile and reuses it afterwards. Buffer contents stay finite
and same-shaped, so softmax and the GEMMs keep their real cost; only the results are
wrong, which is acceptable in a timing build. `scripts/fa_repack_ablate.py`.

10k prefill, `Q_TILE = 512`, four runs back to back on one machine state:

| ablation | `FLASH_ATTN_EXT` | delta | share of FA | share of prefill |
|---|---|---|---|---|
| baseline | 79.31 s | - | - | 21.6% |
| no K repack | 75.62 s | 3.69 s | 4.7% | 1.0% |
| no V repack | 76.03 s | 3.28 s | 4.1% | 0.9% |
| no both | 76.44 s | 2.87 s | 3.6% | 0.8% |

The last row is the load-bearing one: removing both packs costs less time than
removing either one alone (2.87 s against 3.69 and 3.28). The two costs are largely
the same cost - both walk the same K/V rows, which are already coming out of memory -
so they do not add. Genuine repack work is at most 3 s, 3.6% of attention and under 1%
of prefill.

**Loop inversion is therefore not worth doing.** Its entire target is that K pack:
even a perfect implementation that made the transpose free would recover ~3.7 s of
366 s, and it would also delete the 1.4M-tile reuse the current nest gets for free
from `Q_TILE` amortisation. The 34.1% figure in §28.1 was measured at
`Q_TILE = 64`, where the transpose count was 4x higher, and it does not describe the
adopted configuration.

What this also says is that the section shares in §28.1 cannot be rescaled to the
current tile size - five runs of direct ablation place both packs two orders of
magnitude below where that table would put them. The remaining ~72 s of the 79 s has
to be measured, not inferred, and that is what the next ablation does.

Environment note for anyone reproducing this: the SSH connection to the board dropped
mid-batch twice (exit 255) during these runs, taking a whole 370 s prefill with it.
`ServerAliveInterval=30` and re-running only the missing configurations is cheaper
than restarting the batch.

</details>

## 34. Attention component attribution, in the kernel that actually runs

§33 is retracted because it instrumented a dead function. This is the same
measurement done in the live one, `ggml_compute_forward_flash_attn_ext_tiled` at
`ggml/src/ggml-cpu/ops.cpp`, whose loop structure is different: the K pack is a
scalar double loop, QK is `simd_gemm_nc`, PV is `simd_gemm`, and there is a
`ggml_vec_scale_f32` pass over the whole `Q_TILE x KV_TILE` score tile between them.

Each component is doubled rather than removed. Doubling keeps the skip decision
intact, and that was the trap in the first attempt: `skip[tq]` comes from
`tile_max == -INFINITY` *after* the mask is applied, so zeroing `KQ` or skipping
softmax makes fully-masked causal tiles run softmax and PV, which made attention
appear to get slower when a stage was removed (75.60 -> 93.22 s for `GGML_FA_NO_QK`).
Every doubled block here is a pure function of its inputs - the K pack rewrites the
same values, `simd_gemm_nc` seeds its accumulators at zero, and `simd_gemm`
accumulates - so control flow is untouched and the delta is one pass.

10k prefill, `Q_TILE = 512`, five adjacent runs, one machine state.
`scripts/fa_ops_ablate.py`.

| component | doubling cost | share of `FLASH_ATTN_EXT` | share of prefill |
|---|---|---|---|
| K pack (scalar transpose) | **27.29 s** | **35.1%** | 7.4% |
| QK GEMM (`simd_gemm_nc`) | **26.88 s** | **34.6%** | 7.3% |
| PV GEMM (`simd_gemm`) | 14.87 s | 19.1% | 4.0% |
| per-tile `scale` pass | 1.24 s | 1.6% | 0.3% |
| residual (V pack, softmax, mask, stores) | 7.43 s | 9.6% | 2.0% |
| total | 77.71 s | | 21.0% |

Baseline in that batch: 370.39 s / 8511 tokens = 22.98 tok/s.

Two things fall out of this that contradict earlier sections:

1. **The K pack is the single largest component of attention**, at 35%. §28.1 said
   the same thing at `Q_TILE = 64` and it is still true at 512 - the transposes
   scale with the number of q tiles but the tile itself got 8x bigger, so the
   absolute cost barely moved. The planned fix (§33's loop inversion) targeted
   exactly this and is now justified by measurement rather than by that table, but
   inversion also requires holding online-softmax state for every q tile
   (272 tiles x 512 x 256 floats = 136 MB), so it is out on memory grounds, not on
   share grounds. The cheaper fix is to make the transpose itself not scalar; that
   is §35.

2. **The two GEMMs are 53.7% of attention and are limited by something other than
   arithmetic.** Doubling the QK GEMM costs 26.88 s, but the GEMM itself moves
   `(Q_TILE/7) x KV_TILE x DK x 4` bytes of the B operand per call - 74 row blocks
   re-read `K_f32` (64 KB) for 4.7 MB per tile, 230 GB over the run. That is the
   same figure as the measured cost at the board's 9 GB/s, so the GEMM is B-operand
   bandwidth bound, not FLOP bound. §28.7's 11.6 vs 23.1 MAC/cycle split between QK
   and PV is consistent: PV's B operand is `V32` at `KV_TILE x DV`, re-read
   `Q_TILE/7 = 74` times as well but half the bytes.

### 34.1 Measurement hygiene: a stale server cost 1.55x

The first attempt at this batch produced a baseline of 564.52 s with attention at
121.42 s, 1.55x the 370 s measured minutes earlier with the same binary. The cause
was a `llama-omni-server` left running from an earlier decode session, holding
`--moe-slot-bank 640` and 8.7 GB of the board's 16 GB, which left 158 MB free and
squeezed the page cache the model's `mmap` depends on. Killing it and re-running the
same binary gave 370.39 s.

Combined with §32's drift, the rule for this board is: check `pgrep -af llama` and
`free -m` before any timed run, and treat any figure taken while another model
process is resident as void. Both mistakes here looked like a real 1.5x regression
in the code being tested.

## 35. Vectorising the K pack: 1.23x, not the 3.2x the pattern suggested

§34 put the K pack at 27.29 s, 35.1% of attention, and the pack is the scalar
double loop from the same section: `DK * kv_tile` = 16 384 individual f16 loads,
each widened and stored 256 B away from the last. §30.6 had already fixed a
strided gather of exactly this shape in `SSM_CONV` for 3.2x, so the expectation was
the same order of win.

`scripts/fa_kpack_rvv.py` replaces it with the blocked form. A 32-wide slice of `dk`
is gathered from every token into an 8 KB L1 scratch with contiguous vector loads
and contiguous vector stores, then written out per `dk` with a strided load *from
the scratch* and a contiguous store to `K_f32`. Instruction count drops from 16 384
scalar stores to roughly 1 500 vector operations. Same values at the same addresses,
so it is bit-exact by construction; all three hashes were re-checked.

| 10k, same machine state | prefill | tok/s | `FLASH_ATTN_EXT` |
|---|---|---|---|
| scalar pack | 370.39 s | 22.98 | 77.71 s |
| blocked vector pack | **360.50 s** | **23.61** | **72.57 s** |
| delta | -9.89 s (-2.7%) | +2.7% | -5.14 s (-6.6%) |

### 35.1 Why it is 1.23x and not 3.2x

Attention fell 5.14 s, so the pack went from 27.29 s to about 22.2 s - a 1.23x
improvement on a 10x drop in instructions. That rules out instruction issue as the
limit and says the pack is bound by something the vectorisation does not change.

What it does not change is the write target. Each tile writes 64 KB of `K_f32` and
the QK GEMM then re-reads it 74 times (§34); the pack pays for acquiring those cache
lines and for whatever the GEMM evicted, and neither cost depends on how many
instructions produce the 64 KB. `SSM_CONV`'s 3.2x came from a gather with no
comparable read-back, so the two cases are not the same shape after all - reading
that pattern as evidence for this one was the error.

The remaining 22 s is therefore a re-read problem, not a transposition problem, and
the fix for it is the GEMM's B-operand blocking (§34 point 2), which means changing
the microkernel's register blocking rather than the loop that fills its input.

This is adopted: -9.89 s of prefill for no numerical change.

### 35.2 SUPERSEDED BY §36 - the QK GEMM looked DRAM bound at 8.83 GB/s

*The arithmetic below is correct and the conclusion drawn from it is not. §36 halves
B's bytes and the GEMM gets 20% slower, which means the 8.83 GB/s figure was an
upper bound on traffic that turns out to be cache-served. Read the numbers here and
then §36 for what they mean.*

§34 point 2 asserted the GEMMs were B-operand bound. With §35's corrected pack cost
the arithmetic can be closed.

`simd_gemm` blocks M by `RM = 7` (seven `f32m4` accumulators plus one B vector is
32 registers, the maximum at LMUL=4) and walks all of K for each block, so the B
operand is re-read once per M-block:

```
pairs (q-tile, kv-tile)   48960     17 q-tiles x 16 heads, sum(1..17) kv tiles, x 20 calls
B per pair                4.85 MB   74 M-blocks x 256 k x 64 lanes x 4 B
B total                   237 GB
measured QK time          26.88 s
=> implied bandwidth      8.83 GB/s
```

The board's measured 8-core DRAM ceiling is 9.0 GB/s (§27). The GEMM is at 98% of
it, while the FMA units sit at 6.3 of 32 MAC/cycle - 20%. There is no arithmetic
headroom being lost; the kernel is a bandwidth-bound stream of B re-reads and nothing
else.

The reason those re-reads miss cache is the scratch footprint, which the `Q_TILE`
sweep in §32 changed without saying so:

| buffer | bytes per thread |
|---|---|
| `Q_q` (512 x 256 f32) | 512 KB |
| `VKQ32` (512 x 256 f32) | 512 KB |
| `KQ` (512 x 64 f32) | 128 KB |
| `K_f32` (64 x 256 f32) | 64 KB |
| `V32` (64 x 256 f32) | 64 KB |
| total | **1.31 MB**, 10.5 MB across 8 threads |

10.5 MB is past any cache on this SoC, so a 64 KB `K_f32` tile is evicted between
M-blocks and every one of the 74 re-reads goes to DRAM. That also explains §32's
`Q_TILE` result from the other direction: 1024 doubles the first two rows to 2 MB
per thread and the tile stops surviving even within one M-block sweep.

The actionable consequence is narrow and testable: B is `float`. Keep it `_Float16`
and the traffic halves to 119 GB (about 13.5 s at the ceiling), and the 8-thread
B footprint drops to 256 KB, which is small enough to change the outcome rather than
just improve it. The widening multiply costs roughly 2x per operation, but there is
5x of unused FMA throughput to spend. That is the next change, and unlike the last
three it is aimed at a measured bandwidth number rather than at a hypothesis.

## 36. Halving the QK GEMM's B bytes makes it 20% slower, which refutes 35.2

§35.2 argued that the QK GEMM was DRAM bandwidth bound: 237 GB of B re-reads in
26.88 s is 8.83 GB/s, against a measured 9.0 GB/s 8-core ceiling. If that were the
binding constraint, keeping B in F16 would halve the bytes and roughly halve the
time. It does not.

`scripts/fa_qk_f16b.py` packs the K tile as F16 (32 KB instead of 64 KB) and widens
each B vector inside the microkernel with `vfwcvt` before a non-widening `vfmacc`.
Same 7-row blocking, same ascending `kk` order, same values accumulated after
widening, so all three hashes hold - checked, they do.

10k, `Q_TILE = 512`:

| B operand | prefill | `FLASH_ATTN_EXT` |
|---|---|---|
| `float` (64 KB tile) | 360.50 s | 72.57 s |
| `_Float16` (32 KB tile) | 377.06 s | **87.35 s** |
| `float` again, after reverting | 372.75 s | 72.88 s |

`FLASH_ATTN_EXT` is the metric to read here: the two `float` runs land within 0.4%
of each other (72.57, 72.88) and the F16 run is 20% above both, so the direction is
not drift. Prefill moves the same way but noisier (3.4% between the two `float`
runs), which is §32's board drift.

Halving the bytes made the GEMM 20% slower, so bytes are not what bounds it.

### 36.1 What the 8.83 GB/s figure actually was

The number in §35.2 is an upper bound on the *effective* B rate under the assumption
that every one of the 74 re-reads missed to DRAM. Its agreement with the 9.0 GB/s
ceiling was read as confirmation, and that was the mistake: if the re-reads mostly
hit cache, the real DRAM traffic is far below 237 GB and the match with the ceiling
is a coincidence between two unrelated quantities. This experiment is what
distinguishes the two readings, and it says the traffic is served from cache.

With cache serving B, the per-iteration cost is the microkernel's issue and
dependency chain: one B load, then seven `vfmacc` that each depend on both the load
and a scalar `A[i*K + kk]` load. Adding one `vfwcvt` to that chain per iteration
costs more than the halved load saves, which is exactly the 20% observed.

So the QK GEMM is bound by loop-carried issue in the microkernel, and the ways to
move it are: more rows per block (blocked by the 32-register file at LMUL=4 -
`RM = 7` is already the maximum), fewer dependent scalar loads, or a wider N. None
of those is the change §35.2 proposed, and the bandwidth framing should not be used
to motivate further work here.

Reverted. The F16 pack and GEMM stay in `scripts/fa_qk_f16b.py` as a recorded
falsification rather than as code.

### 36.2 The pattern in sections 33-36

Four attempts in a row were aimed by a model that was internally consistent and
wrong: a dead function (§33), a stale process inflating the baseline (§34.1), a
per-tile cycle ratio that does not extrapolate to wall time (§33), and an assumed
bottleneck confirmed by a coincidence with an unrelated ceiling (§35.2). What
actually worked - and is kept - is the one change that was justified by a doubled
component measured in the live kernel (§35), and even there the predicted 3.2x was
1.23x because the analogy to `SSM_CONV` was not checked against the read-back.

The rule that comes out of it: an ablation that doubles a component in the
dispatched code, on a clean machine, adjacent to its baseline, is the only thing
that has produced a correct number here. Everything derived from shares, ratios, or
bandwidth ceilings has been wrong at least once.

## 37. The conv-state concat is a transpose, and it was costing 14.3% of prefill

A fresh 10k op profile on the tree §35 left behind, taken because the earlier tables
did not reconcile with the op total:

| op | time | share |
|---|---|---|
| `FLASH_ATTN_EXT` | 73.66 s | 19.7% |
| `MUL_MAT_ID` | 68.20 s | 18.2% |
| `GATED_DELTA_NET` | 62.42 s | 16.7% |
| `CONCAT` | **53.76 s** | **14.3%** |
| `MUL_MAT` | 41.47 s | 11.1% |
| `MAP_CUSTOM1` | 27.16 s | 7.2% |
| `SSM_CONV` | 9.28 s | 2.5% |
| rest | ~32 s | ~8.7% |
| total | 368.35 s | 23.11 tok/s |

`CONCAT` at 53.76 s over 60 calls for pure copying is the anomaly. Two things had to
be corrected before it could be worked on.

**The ops.cpp concat is dead for this model.** §33's lesson repeated itself
immediately: `ime.cpp` intercepts `GGML_OP_CONCAT` for F32 and dispatches to
`spacemit_kernels::rvv::forward_concat<int32_t>` in `spacemit/rvv_kernels.cpp`, so
`ggml_compute_forward_concat_f32` - including the row-copy fast path added earlier -
never runs. A probe placed in ops.cpp printed nothing on a full 6-minute 10k run,
which is what exposed it. The probe gated on `ith == 0` was a false lead; the
function simply was not called.

**The shape is a transpose.** `models/delta-net-base.cpp:build_conv_state`:

```
conv_states = reshape(conv_state, conv_kernel-1, conv_channels, n_seqs);
qkv_mixed   = transpose(qkv_mixed);              // [n_tokens, conv_channels]
conv_input  = concat(conv_states, qkv_mixed, 0); // [n_tokens+3, conv_channels]
```

`dst` is token-major, so element (t, c) sits at `t*nb0 + c*nb1` with `nb0 = 4`:
contiguous along **tokens**. `src1` arrives transposed, so element (t, c) sits at
`t*nb10 + c*nb11` with `nb11 = 4`: contiguous along **channels**. The generic loop
sweeps `i0` (tokens) for a fixed `i1`, which makes it read four bytes from a fresh
`src1` cache line and write four bytes into a fresh `dst` cache line on every
iteration:

```
per call   4096 channels x 8514 tokens = 34.9M elements
traffic    34.9M x 2 lines x 64 B = 4.5 GB for 280 MB of payload
x 60       ~268 GB of line traffic
```

### 37.1 The fix, and what it bought

Blocked transpose through an 8 KB L1 scratch, the third use of the pattern in this
tree after `SSM_CONV` (§30.6) and the attention K pack (§35). `BC = 32` channels are
gathered per token with one contiguous read, then `BT = 64` tokens are written per
channel with contiguous stores, reading the scratch on an L1-resident stride. Every
copied value lands at an unchanged address, so it is bit-exact by construction.

`scripts/concat_transpose_block.py`.

| 10k | prefill | tok/s | `CONCAT` |
|---|---|---|---|
| before | 368.35 s | 23.11 | 53.76 s |
| after | **316.35 s** | **26.90** | **7.61 s** |
| delta | **-52.00 s (-14.1%)** | +16.4% | 7.07x |

All three hashes re-checked: `538a01e…`, `9df75ff…`, `35abb48…`.

7.61 s is still above the ~2 s that 16.8 GB of payload implies at 9 GB/s, so the
scatter's scalar strided-from-L1 inner loop is the remainder. It is 2.4% of the pass
now, and tuning `BT`/`BC` or vectorising that store is worth at most ~1.5%.

### 37.2 What this says about the earlier table-cannot-be-rescaled claim

§34 made the point that measured per-section shares do not survive a change of tile
size. This is the same failure from the other direction: `CONCAT` never appeared in
any of the attention work because it is not attention, and no amount of rescaling the
attention table would have found it. The 53.76 s only became visible when the whole
pass was profiled as one list after the tree changed. Profiling the full op list on
the current tree, before optimising any part of it, is cheaper than reasoning about
which part matters.

## 38. Fusing the delta-net passes makes it slower, so it is not bandwidth bound

`GATED_DELTA_NET` is 62.42 s of the 316.35 s pass (19.8%) at 7.5 GMAC/s. Per token per
head it streams the `S_v x S_v` state four times:

```
1. decay         S *= exp(g)          read 64 KB + write 64 KB
2. delta dot     delta[j] = dot(Mj,k) read 64 KB
3. outer product Mj += k * delta[j]   read 64 KB + write 64 KB
4. attn dot      attn[j] = dot(Mj,q)  read 64 KB
                                      ---------------------------
                                      384 KB per token-head
```

At `S_v = 128` that is 64 KB of state; 16 heads over 8 threads is 128 KB per thread
against a 64 KB L1, and 384 KB x 16 x 8511 x 30 layers is 1.5 TB, which at 62.42 s is
24.5 GB/s. Both facts point at the L2, so the obvious move is to stop streaming it four
times.

Every one of those steps is row-local: `delta[j]` depends only on row `j`, the update
touches only row `j`, and `attn[j]` depends only on row `j`. Nothing reads another row's
result, and `delta[j]` was always consumed by its own row immediately, so the array was
never needed. `scripts/gdn_fuse.py` collapses the four passes into one that reads a row,
decays it, dots it against `k`, updates it, dots it against `q` and writes it back -
128 KB instead of 384 KB per token-head.

| 10k | prefill | `GATED_DELTA_NET` |
|---|---|---|
| four passes | 316.35 s | 62.42 s |
| one fused pass | 320.02 s | **67.48 s** |
| delta | +3.67 s | **+5.06 s (+8.1%)** |

Three-times less traffic made it 8% slower, so the traffic was not the constraint.

### 38.1 What the four passes were buying

The separate passes each iterate 128 independent rows. That gives the vector unit 128
independent chains to interleave, so the loads of one row overlap the arithmetic of
another and the per-row result latency is hidden. Fusing serialises `dot(row,k)` ->
`mad(row)` -> `dot(row,q)` on a single row, so every step waits for the previous one and
the pipeline stalls on exactly the dependency the split passes had hidden.

The 24.5 GB/s figure is real, but it is the rate at which an ILP-starved kernel happens
to consume memory, not a ceiling it is pressed against. That is the same error as §35.2's
8.83 GB/s, from the opposite direction: a rate that matches a plausible ceiling is not
evidence that the ceiling binds. The experiment above is the evidence, and it says this
kernel wants *more* independent work in flight, not less traffic.

Reverted. The lesson generalises to every kernel in this tree that touches a large state
per step: on this core, splitting a row-local computation into passes that each sweep all
rows is a performance feature, not an oversight. It should not be "fused" without a
measurement.

### 38.2 Where the pass stands

After §37 (adopted) and §38 (reverted), from the run that confirmed the revert:

| op | time | share |
|---|---|---|
| `FLASH_ATTN_EXT` | 72.85 s | 22.8% |
| `MUL_MAT_ID` | 68.25 s | 21.4% |
| `GATED_DELTA_NET` | 62.66 s | 19.7% |
| `MUL_MAT` | 41.50 s | 13.0% |
| `MAP_CUSTOM1` (expert install) | **19.60 s** | 6.1% |
| `CONCAT` | 7.40 s | 2.3% |
| total | 319.08 s | **26.67 tok/s** |

The two post-§37 measurements are 316.35 and 319.08 s, a 0.9% spread that §32's drift
rule covers. `MAP_CUSTOM1` is the one op whose share depends on the page cache rather
than the code: it read 27.16 s in the first profile and 19.60 s here for the same
binary, because the earlier run was the first to touch 15.98 GB of expert weights after
a rebuild. Its own log puts 19.67 s of it in `pread_wall`, which is 812 MiB/s against
the 1.05 GB/s device ceiling from §27 - so the work left there is the 20% gap to the
device, not a code change, and the op should be reported with its cache state attached.

The two remaining large items are `MUL_MAT_ID` and the attention GEMMs. §42 measures
`MUL_MAT_ID` with an in-op counter rather than a per-token estimate: 8.569 TMAC in
68.20 s, 125.6 GMAC/s, which is 37% of the IME2 peak and confirms the figure above.
That makes it the largest measured headroom in the tree and reinstates the per-row-scale
`m4` kernel as the item worth building.

§39, §41 and §42 also close out the attention side: neither the chunk schedule nor a
wider microkernel recovers the gap between the 71 GMAC/s the f32 SIMD GEMMs reach and
the 338 GMAC/s the matrix engine does, because the SIMD kernel is limited by
accumulator-chain latency at the seven chains the register file allows.

## 39. Handing the expensive attention chunks out first makes attention 18% slower

`ggml_compute_forward_flash_attn_ext_tiled` costs more for later q rows. A tile at row
`iq1` sweeps `iq1 / Q_TILE + 1` KV tiles, so with `Q_TILE = 512` the last tile of a head
does 17x the work of the first. The caller slices the q rows into `nth * 4 = 32` equal
contiguous chunks of 4256 rows and hands them out through
`ggml_threadpool_chunk_add`. Because `nr = neq1 * neq2 = 8511 * 16` and a chunk is 4256
rows, the chunks alternate inside a head:

```
chunk 0   rows 0..4255      q-tiles  0..8    ~44  KV-tile visits
chunk 1   rows 4256..8510   q-tiles  8..16   ~117 KV-tile visits
chunk 2   head 1, q-tiles 0..8               ~44
...
```

The tail of that list is an expensive chunk, and dynamic stealing cannot fix a tail that
is handed out last. `scripts/fa_sched_balance.py` added two runtime knobs: reverse the
chunk mapping so the expensive chunks start first (LPT), and set chunks per thread.

| 10k, prefill only | prefill | `FLASH_ATTN_EXT` |
|---|---|---|
| default order, 4 chunks/thread | 320.09 s | 73.23 s |
| LPT order, 4 chunks/thread | 318.70 s | **86.27 s** |
| LPT order, 8 chunks/thread | 322.78 s | **83.47 s** |

Reversing the order adds 13 s to attention and leaves the total unchanged. Starting all
eight threads on the most expensive chunk puts eight 512-row tiles, each sweeping up to
18 KV tiles, in flight at once; their packed K, Q and accumulator buffers no longer fit
together in cache, and the extra misses cost more than the tail they removed. Cheap
chunks first is the better warm-up.

The measurement also bounds the tail: if the run were losing 30% to a load-imbalance
tail, removing the tail would have shown up in the total, and the total did not move.

Reverted.

## 40. The routed activation is quantised once per token, not once per expert slot

`forward_mul_mat_id` widens the A operand to i8 on every call. At 10k that is 8511 rows
of 2048 f32, and `ne11 = n_expert_used = 8` invites the reading that the same row is
quantised eight times, once per expert slot - 700 MB per call, about 18 s of the 68 s
`MUL_MAT_ID` total, and a free 8x if the slots are broadcast copies of one another.

A one-shot probe printing the strides refutes it:

```
MMID_A_BROADCAST bcast=0 ne11=1 nb11=8192 ne12=2 nbw1=2320
```

`ne11` is 1, not 8. The routed activation arrives as `[n_embd, 1, n_tokens]`, the expert
slot is carried by `ids`, and the GEMM address `i11 * nbw1 + i12 * nbw2` has `i11 = id %
ne11 = 0` for every row. There is no per-slot duplication to remove.

With that settled the pass can be sized: 8511 tokens x 8 KB read and 2 KB written is
85 MB per call, 20 GB over 240 calls, about 2.3 s at the 9 GB/s DRAM rate - 3% of
`MUL_MAT_ID` rather than 27%. The op is doing GEMM work, not quantisation work.

`scripts/mmid_a_broadcast.py` was written for the redundant case and reverted; the guard
it installed (`ne11 > 1 && nb11 == 0`) never fires on this model.

## 41. LMUL=8 raises MAC per instruction from 14.9 to 27.4 and changes nothing

`rvv_simd_gemm_ukernel` holds `GEMM_RM = 7` accumulators at LMUL=4 plus one B vector,
which is the whole 32-register file. Per k step it issues 7 scalar loads, 1 vector load
and 7 `vfmacc.vf`: 15 instructions for `7 * 32 = 224` MAC, 14.9 MAC per instruction.

The QK GEMM computes `8511^2 / 2 * 16 heads * 256 = 148 GMAC` per attention layer, 1.48
TMAC over the ten layers §42 identifies as full attention, in roughly 25 s of the 72.56 s
op. That is 59 GMAC/s, or 4.1 MAC per cycle per core across eight cores at 1.8 GHz -
about 0.33 instructions per cycle at 14.9 MAC per instruction. The kernel is issuing
roughly one instruction every three cycles, so it is not issue bound, and raising MAC
per instruction is not obviously the lever.

The register file does set a trade-off, though. At VLEN=256 a register holds 8 f32, so
with LMUL `L` the register file allows `A = 32/L - 1` accumulators and a step costs
`2A + 1` instructions for `A * 8L` MAC:

| LMUL | lanes | accumulators `A` | MAC per instruction |
|---|---|---|---|
| 2 | 16 | 15 | 7.7 |
| 4 | 32 | 7 | 14.9 |
| 8 | 64 | 3 | 27.4 |

`scripts/fa_gemm_m8.py` added the LMUL=8 kernel and wired both attention GEMMs to it
(`N = 64` for QK, `N = 256` for PV, both exact multiples of 64). Widening only changes
how many output elements a step covers; every output element still sums its own k
contributions into its own lane in increasing k order, so no reduction is reassociated.

| 10k | prefill | `FLASH_ATTN_EXT` | output md5 |
|---|---|---|---|
| LMUL=4, A=7 | 316.82 s | 78.17 s | `35abb48d` |
| LMUL=8, A=3 | 317.17 s | **78.23 s** | `35abb48d` |
| LMUL=8, A=2 | 321.43 s | **83.25 s** | `35abb48d` |

All three are bit-exact, and the standard anchor `538a01ea67932df3700293ec90255be0`
reproduced on the m8 path as well.

1.8x the MAC per instruction is worth nothing, and dropping to two accumulators costs
6%. So neither the instruction count nor the lane count is what binds `FLASH_ATTN_EXT`.
Widening does trade one for the other - `A = 32/L - 1` means the wider vector is paid
for with fewer independent accumulator chains - and seven chains at 32 lanes coming out
equal to three chains at 64 lanes says the two resources are both slack at LMUL=4. The
A=2 result locates the edge: at two chains there are too few to cover the multiply
latency, and the 6% loss is what falling off it costs.

That the L=4 kernel has 0.33 IPC and does not respond to halving its instruction count
puts the constraint outside the arithmetic loop, and §39 already excluded the schedule
around it. The next measurement on this op should be a stall attribution inside the
tiled loop - cache misses on the threads' `Q_q` / `VKQ32` buffers, and the K pack that
sits between them - not another kernel shape.

Reverted. The f32 small-GEMM is retained at LMUL=4 / RM=7, which the sweep above leaves
as the best measured point rather than as an assumed optimum.

## 42. `MUL_MAT_ID` counted from inside the op: 8.569 TMAC, 125.6 GMAC/s, 37% of peak

§38.2 quoted 125 GMAC/s (37% of the IME2 peak) from the §29 profile. Estimating the
same number two ways from the model constants instead gave 214 and 107 GMAC per MoE
block, a 2x spread, so `scripts/mmid_mac_probe.py` counted it where the work is handed
to the GEMM: `valid_act_count[0] * ne00 * ne01`, accumulated per weight shape and
printed at process exit.

```
MMID_MAC ne00=2048 ne01=512  n_ids=8 calls=160 macs=5712.978 GMAC share=66.7%
MMID_MAC ne00=512  ne01=2048 n_ids=8 calls= 80 macs=2856.489 GMAC share=33.3%
MMID_MAC total=8569.466 GMAC
```

So 8.569 TMAC in 68.20 s is **125.6 GMAC/s, 37% of the 338 GMAC/s IME2 peak**. The §29
figure stands; the estimates were the things that were wrong.

The counters also settle two structural questions the call count alone could not:

- Every call carries `n_ids = 8`. There are no shared-expert calls with a single id, so
  the model's `expert_shared_feed_forward_length = 512` does not route through
  `MUL_MAT_ID` here. Gate and up are the 160 `2048x512` calls, down is the 80
  `512x2048` calls.
- 240 calls is 40 layers x 3 GEMMs x 2, and the 2 is the prefill being executed as two
  sub-batches of about 4256 tokens. Each call covers `4256 * 8 = 34,048` (token, expert)
  pairs, which is why a per-call MAC estimate read half of the true value.

Per token per layer that is `8 experts * (2048*512 * 2 + 512*2048) = 25.2 MMAC`, and
`8511 * 40 * 25.2 MMAC = 8.57 TMAC` reproduces the counter.

The same profile settles the attention side, because the call counts carry the layer mix:

| op | calls | time | share |
|---|---|---|---|
| `FLASH_ATTN_EXT` | 20 | 72.56 s | 22.9% |
| `MUL_MAT_ID` | 240 | 68.20 s | 21.6% |
| `GATED_DELTA_NET` | 60 | 62.62 s | 19.8% |
| `MUL_MAT` | 782 | 41.45 s | 13.1% |
| `MAP_CUSTOM1` (expert install) | 80 | 17.61 s | 5.6% |
| `SSM_CONV` | 60 | 9.41 s | 3.0% |
| `CONCAT` | 60 | 7.67 s | 2.4% |
| `ADD` / `UNARY` / `MUL` | 860 / 340 / 300 | 11.19 s | 3.5% |
| total | | 316.52 s | **26.89 tok/s** |

20 `FLASH_ATTN_EXT` and 60 `GATED_DELTA_NET` calls over two sub-batches is 10 full
attention layers and 30 delta-net layers, 40 in total, so the mix is 10 / 30 rather than
the 20 / 20 that the 20 calls would suggest on their own. Ten attention layers at
`2 * 8511^2 / 2 * 16 * 256 = 297 GMAC` each is 2.97 TMAC in 72.56 s, 41 GMAC/s across the
whole op, and 71 GMAC/s if the QK and PV GEMMs alone are counted. §39 removes the
schedule as an explanation for that and §41 removes the microkernel shape, leaving the
f32 SIMD rate as the constraint.

`MUL_MAT_ID` is therefore the item to build. At 125.6 GMAC/s the per-row-scale `m4`
kernel has a 2.7x ceiling against 21.6% of prefill, and it is the only remaining change
whose headroom is measured rather than modelled.
## 43. The KV tile height is worth 6.6% of prefill and cannot be used

§41 left `FLASH_ATTN_EXT` with no explanation for its rate: 0.33 IPC at LMUL=4, insensitive
to halving the instruction count, and insensitive to the chunk schedule. That points at
memory rather than arithmetic, so the next step was to count what each tile actually
moves. At `Q_TILE = 512`, `DK = DV = 256`, `KV_TILE = 64`:

| buffer | size | touched per KV tile |
|---|---|---|
| `Q_q` | 512 KB | read by the QK GEMM |
| `KQ` | 128 KB | written, scaled, masked, softmaxed, read by PV |
| `mask32` | 128 KB | read |
| `VKQ32` | 512 KB | **read and rewritten by the PV GEMM** |
| `K_f32` / `V32` | 64 KB each | written, read |

The standout is `VKQ32`: the PV GEMM uses `simd_gemm`, not `simd_gemm_nc`, so every KV tile
loads 512 KB of accumulator and stores it back - 1 MB per tile on its own. The softmax
rescales the same buffer again whenever the running max grows. Both costs are charged per
tile, so tile height is the lever. Shrinking the tile confirmed the accounting, and
doubling it produced a real 6.6% win that fails a regression anchor.

### 43.1 Smaller tiles: slower, in the proportion the accounting predicts

| 10k | prefill | tok/s |
|---|---|---|
| `KV_TILE = 64` (baseline) | 316.5 s | 26.89 |
| `KV_TILE = 32` | 360.2 s | **23.63** |
| `KV_TILE = 16` | 448.6 s | **18.97** |

Halving the tile height adds 13.8%, quartering it adds 41.8%. Halving the tile doubles the
number of PV GEMM calls, hence doubles the 1 MB per-tile accumulator round trip, and the
per-tile softmax and rescale overhead doubles with it. The rescale is the sharper term - it
multiplies the 512 KB accumulator by `ms` per row across the whole tile - so the 16-token
tile, which quadruples both costs, is 42% slower despite doing identical MAC work.

### 43.2 Larger tiles: 6.6% faster, and rejected by the masked anchor

Raising `GGML_FA_TILE_KV` needs the K-pack scratch bound raised with it;
`fa_k_pack_transposed` asserted `kv_tile <= 64` and sized its stack scratch for 64 rows.
`scripts/fa_k_pack_bound.py` lifts that to 128 (`float scratch[128 * BLK_D]`, 16 KB of
stack); the gather and scatter loops already took the tile height as an argument.

Run as one adjacent sequence, in order 256, 64, 128, so the deciding pair is not a
cross-build comparison:

| 10k | prefill | tok/s | `FLASH_ATTN_EXT` |
|---|---|---|---|
| `KV_TILE = 64` | 317.18 s | 26.83 | 78.71 s |
| `KV_TILE = 128` | **296.14 s** | **28.74** | **63.48 s** |
| `KV_TILE = 256` | 327.03 s | 26.03 | 97.76 s |

128 is -21.0 s (**-6.6%**) on prefill and -19.2% on `FLASH_ATTN_EXT`. A second run of the
same pair gave 296.29 s against 296.14 s, so the effect is far outside the noise band.
256 overshoots: `KQ`, `mask32` and `VKQ32` each become 512 KB per thread, the per-thread
working set grows from 1.8 MB to 2.6 MB, and attention loses back more than the halved
accumulator traffic won.

So the tile height does have an interior optimum at 128, and the accumulator accounting
finds it.

It is not admissible. The masked 435-word anchor fails:

| anchor | `KV_TILE = 64` | `KV_TILE = 128` |
|---|---|---|
| standard, `-n 60` | `538a01ea67932df3700293ec90255be0` | `538a01ea67932df3700293ec90255be0` |
| masked 435 words, `-ub 1024 -n 32` | `9df75ffe92613a3f028587a53f6e69da` | **`ea898c38098305105cc384c81476618e`** |
| 10k, `-ub 10240 -n 32` | `35abb48ddafd70f4e11bf3b063dbd7ba` | `35abb48ddafd70f4e11bf3b063dbd7ba` |

The tile loop is an online (running-max) softmax: `M[tq]`, `S[tq]` and a rescale of
`VKQ32` are updated per KV tile, so the tile height selects the order in which the maxima
arrive and therefore the sequence of `expf(Mold - Mnew)` factors. Two of the three anchors
do not see it. The 10k pass is not evidence of anything - over 8511 tokens the running max
settles within the first few tiles and the generated 32 tokens are robust to the
renormalisation difference - and the standard prompt is too short to notice.

Reverted. `GGML_FA_TILE_KV` is back at 64 and both anchors reproduce.

### 43.3 What this says about the anchor set

The three anchors are not interchangeable. §32 validated `Q_TILE` sweeps on all three
because `Q_TILE` only regroups rows: each row still walks the same KV tiles in the same
order, so the anchors are structurally insensitive to it and their agreement was expected.
`KV_TILE` is the opposite - it is exactly the quantity the online-softmax loop iterates
over - and the masked 435-word prompt is the only anchor in the set that reports it.

Any future change to the KV loop should be gated on the 435-word anchor first. A 6.6%
prefill win was in hand and it would have been recorded as adopted on the strength of the
10k anchor alone.

### 43.4 Where this leaves attention

The per-tile accumulator round trip is now identified as the dominant term, and the
measurement says it is not reachable: halving it requires doubling the tile height, which
changes the running-max order, which the numerics forbid. The one restructuring that would
preserve the order - deferring the PV GEMM across a pair of tiles so the accumulator is
loaded once - is blocked by the rescale that must happen between them, because the
accumulator does not yet contain the first tile's contribution when the second tile's max
arrives.

Two-pass attention (global max first, then one PV pass with no rescale) would remove the
rescale entirely and make the tile height free, at the cost of a second QK pass over every
tile, which is roughly half of attention again. It is the only structure in sight that
both removes this cost and stays bit-exact, and it is not obviously a win.

Measured, for the record, at `KV_TILE = 128`: `Q_TILE = 256` gives 294.72 s against 296.29 s
for `Q_TILE = 512`, a 0.5% difference that is smaller than the run-to-run spread and is
not a reason to change the tile.

## 44. Why `MUL_MAT_ID` sits at 37%: MoE prefill runs one row at a time

The IME2 backend has a four-row kernel, `gemm_kernel_i8i4_hp_m4`, and `gemm_kernel_i8i4_hp`
dispatches to it whenever `count_m >= 4`. `forward_mul_mat` passes `rows_remaining` and
advances by the returned row count, so plain `MUL_MAT` uses it. `forward_mul_mat_id` does
not.

Three conditions put the MoE on the single-row path, and it takes all three:

- **Traits selection.** Expert weights have `ne[0] = 2048`, divisible by 256, so Q4_0
  resolves to `q4_0_32x256_q8_0` and `INTER_SIZE = 256` at compile time.
- **`moe_gemm_kernel_m2` is never assigned.** It is set only in the `INTER_SIZE != 256`
  branch of the Q4_0 case, so for this model it stays a default-constructed
  `std::function` and both `if (moe_gemm_kernel_m2 != nullptr)` blocks are dead.
- **TCM is off.** With `SPACEMIT_DISABLE_TCM=1` (adopted earlier for stability) the two
  staging branches that copy B into TCM and would have used the tiled row loop are both
  skipped, so control reaches the final fallback:

```cpp
for (; ir1 < src1_cur_end; ir1++) {
    auto * src1_col = quant_a_buffer + (i11 * nbw1 + i12 * nbw2);
    gemm_kernel(b_blk_len, src1_col, src0_cur, b_col_zp,
                (float *) ((char *) dst->data + (i1 * nb1 + i2 * nb2)) + src0_cur_start,
                1, src0_cur_end - src0_cur_start, b_k_blks, ne01);
}
```

`count_m = 1` on every call. A probe on the row loop and the `m2 != nullptr` test printed
nothing at all, which located the executed path by elimination: the instrumentation had
been placed in the staged branches, and none of them run.

### 44.1 The traffic this implies

Each row re-streams the whole B matrix for its expert: `K * C` weights at 4.5 bits, so
`2048 * 512 / 2 = 524 KB` for gate and up and the same for down. §42's counter gives the
row count directly:

```
8.569 TMAC / (2048 * 512 MAC per row) = 8.17e6 rows
8.17e6 * 524 KB                      = 4.28 TB of B traffic
4.28 TB / 68.20 s                    = 63 GB/s
```

63 GB/s is not a DRAM rate - DRAM measures 9 GB/s for eight cores (§27) - and it does not
need to be: one expert's B is 524 KB, eight threads hold eight of them, and 4.2 MB is
almost exactly the 4 MB L2. The stream is served from L2 at 63 GB/s, which is why the op
lands at 37% of the IME2 peak rather than at it.

Batching four rows divides that L2 traffic by four, to 1.07 TB. If the op is L2-bandwidth
bound, 68.20 s falls towards 17 s, which would take 51 s (16%) off prefill. That is the
largest single opportunity measured so far, and it is larger than the per-row-scale
argument in §38.2 implied, because that argument assumed the batching problem was about
scales when the real cost is the B stream.

### 44.2 What batching four rows requires

Correction: §45 shows this paragraph was wrong on the scales. The four-row layout has room
for four fp16 sub-block scales but the kernel loads only row 0's, so the format is a shared
quantisation and the batching described here is not bit-exact. What follows is kept as the
record of what the repack and the store required; the scales requirement is in §45.3.

Two pieces are missing, and neither exists in the tree:

1. **A four-row packer.** `quantize_a_row_i8_hp` writes the single-row layout, 290 B per
   K256 block (8 x [2 B fp16 scale + 32 B int8] + 16 B sums + 2 B scale average).
   `gemm_kernel_i8i4_hp_m4` expects the four rows interleaved: per K32 sub-block
   8 B = four fp16 scales, then 128 B = four int8[32] payloads, 1160 B per K256 block for
   the group, with a 72 B trailer. The sizes agree (4 x 290 = 1160) but the layouts do not.
2. **A scatter variant of the store.** `gemm_kernel_i8i4_hp_m4` writes four rows at a
   constant `ldc` stride from one `c_ptr`. In `MUL_MAT_ID` the four rows of an expert group
   are different tokens and their destinations are `i1 * nb1 + i2 * nb2` with `i1` the
   expert id and `i2` the token, so they are not evenly spaced. Either the kernel takes
   four destination pointers, or it writes a 4 x 32 staging tile in L1 and the caller
   copies four 128 B rows out.

Bit-exactness is an open question in the accumulation order rather than in the scales: the
m1 and m4 kernels chunk k differently, and if their sub-block products are summed in a
different order the low bits move. That is testable against the 435-word anchor, which §43
established is the sensitive one.

## 45. The four-row hp kernel is a shared-scale format, so it cannot batch MoE rows

§44.2 assumed the four-row hp layout gives each row its own scales, and that only the
packer and the store were missing. Both assumptions are wrong. The packer took an hour;
the kernel turned out to be unusable for this, and the reason is visible in the kernel's
own reference implementation.

### 45.1 The four-row path is live, and it is what `MUL_MAT` uses

`gemm_kernel_i8i4_hp` dispatches to `_m4` at `count_m >= 4` and to `_m1` below that. A
counter over both paths during a 512-token prompt (`scripts/hp_m1_m4_probe.py`,
`MMID_M1M4_DEBUG=1`) gives, per run:

| `count_m` | calls |
| --- | --- |
| 1 | 3,456,407 |
| 2 | 16,845 |
| 4 | 606,162 |
| 8 | 602,234 |
| 12 | 610,579 |
| 16 | 646,325 |
| 9, 13 | 20,860 each |

So `_m4` runs about 2.5M times per 541-token prompt, all of it from dense `MUL_MAT`. The
kernel is not dead code and its output is consistent with the anchors, which means the
dense path has been running on it all along. This closes the "accumulation order is an
open question" item in §44.2: the kernel is exercised well enough that its arithmetic is
whatever the anchors already encode.

### 45.2 The A layout the kernel wants, confirmed byte for byte

`gemm_kernel_i8i4_hp_mrow_ref<MB_ROWS, NB_COLS>` in `ime2_kernels.cpp` is the readable
reference for the same layout. It fixes the offsets unambiguously:

```c
a_nrow_block_stride = q8_hp_blk_size(256, true, true) * MB_ROWS;   // 290 * 4 = 1160
a_subblk_stride     = q8_hp_blk_size(32,  false, false) * MB_ROWS;  //  34 * 4 = 136
a_scale_row   = a_data + a_subblk_stride * ksi;                     // scales at +0
a_subblk      = a_scale_row + MB_ROWS * sizeof(_Float16);            // payloads at +8
a_sum_row     = a_data + a_subblk_stride * 8;                        // sums at +1088
a_scale_avg_row = a_data + a_nrow_block_stride - 2 * MB_ROWS;        // average at +1152
```

`hp_m4_pack_rows` (`scripts/mmid_hp_m4.py`) writes exactly those offsets, as a pure
permutation of 32-byte chunks and scalar fp16 moves out of four single-row packs. No
value is recomputed, so 4 x 290 = 1160 bytes per K256 block are carried over unchanged.

### 45.3 But the kernel reads only row 0's scales

The next two lines of the same reference are the problem:

```c
const _Float16 a_scale   = a_scale_row[0];        // one sub-block scale for all MB_ROWS
const _Float16 scale_factor = a_scale_avg_row[0]; // one scale factor for all MB_ROWS
```

The assembly agrees. `gemm_kernel_i8i4_hp_m4` loads one sub-block scale,
`flh fa0, 0(t6)`, and one average, `flh fa1, 64(t2)`, then uses that single `fa1` for all
four `vfwmacc.vf` accumulators `v28..v31`. The four rows differ only through their integer
sums `ft1..ft4`, which correct a common quantised payload — the format stores four scales
and reads one.

So the 1160 B block is not four independent rows. It is one quantisation shared by four
rows, and the extra scale slots are reserved space the kernel never loads. Batching four
rows through it normalises them to a common scale, which changes values.

### 45.4 Measured: the anchor moves

With the packer and the four-destination staging store in place behind `MMID_HP_M4=1`:

| run | md5 | expected |
| --- | --- | --- |
| standard prompt, `MMID_HP_M4=1` | `4b6322cc160f7d3304201c98f39e1672` | `538a01ea67932df3700293ec90255be0` |
| 435-word masked, `MMID_HP_M4=1` | `99c5e90b54a7e0b7184a7951546772ec` | `9df75ffe92613a3f028587a53f6e69da` |

Both anchors move, which is what a changed quantisation does, and it is not a packing bug:
§45.2 pins the layout, and the reference implementation reads the same bytes. Reverted;
`9df75ffe...` and `538a01ea...` reproduce again, and the working tree is byte-identical to
`patches/v47-35b-a3b-llama-omni.diff` (14 files, 675 insertions, 56 deletions).

### 45.5 What this costs, and what batching would actually take

The consequence is narrower than "batching is impossible". The dense `MUL_MAT` path is
free to share a group scale because the anchors were built with it. `MUL_MAT_ID` is not:
its rows are per-token and per-row scales are what the current token stream contains, so
sharing a scale there changes the output. The precision invariant pins MoE to per-row.

A bit-exact four-row MoE kernel therefore has to load four sub-block scales and keep four
separate modifier vectors, rather than one:

- `flh fa0_{0..3}, {0,2,4,6}(t6)` instead of one `flh fa0, 0(t6)`;
- four `vfmul.vf` products of the B scale vector, one per row, instead of `v16` alone;
- four dot accumulators per N8 group instead of one shared `v26`;
- four `a_scale_avg` loads from `1152 + r*2` instead of one `flh fa1, 64(t2)`.

That is a new kernel, not a repack, and it is the only version of four-row batching the
invariant admits. The 4x reduction in B traffic in §44.1 is still the prize; the m4 kernel
in the tree simply cannot be reused to collect it.

## 46. A per-row-scale four-row kernel reproduces 131 tokens and not 435

§45 ended with a specification: to batch four MoE rows without moving the anchor the
kernel has to load four sub-block scales and four scale averages instead of row 0's. That
kernel now exists, as `gemm_kernel_i8i4_hp_m4_perrow` (`scripts/mmid_hp_m4r.py`), and it
does not settle the question either. It reproduces the short prompt exactly, so per-row
scales inside a four-row group are not the obstacle on their own; the long prompt still
moves, and the in-process comparison built to localise the difference is itself
unreliable, so the cause is still open.

### 46.1 What the kernel does

It is a transcription of `gemm_kernel_i8i4_hp_mrow_ref` with three edits:

- `a_scale[mi][ksi]` read from each row's own pack instead of `a_scale_row[0]`;
- `scale_factor[mi]` read from each row's own pack instead of `a_scale_avg_row[0]`;
- four separate A pointers, so the single-row packs are passed unchanged and no
  four-row repack is needed at all (which retires the packer from §45.2 for this design).

Everything else copies the reference: fp16 dot accumulation in `output_f16`, the integer
sum correction accumulated into fp32 `output`, then `output_f16 * scale_factor` folded in
per K256 block. It is scalar C++, so it is about 22x slower than the m1 assembly
(0.84 tok/s against 18.4 on the 541-token prompt), which is the intended trade: it is a
numerical oracle, not a speed change.

### 46.2 Measured

| prompt | tokens | baseline md5 | four-row md5 | |
| --- | --- | --- | --- | --- |
| standard | 6 p / 60 g | `538a01ea...` | `538a01ea...` | same |
| 131 words | 131 p / 32 g | `6fee5aaf...` | `6fee5aaf...` | same |
| 435 words masked | 541 p / 32 g | `9df75ffe...` | `2913d8f9...` (wrong) | differs |

The 131-word run is the informative one. It forms four-row groups throughout prefill - a
131-token prompt over 64 experts with top-8 routing puts about 16 rows on each expert, so
the group loop runs four times per expert - and the greedy stream is still identical. That
rules out the obvious candidates: the group induction, the four-destination store, and
"per-row scale blocks batching". The standard prompt alone could not have shown this,
because six tokens over 64 experts almost never put four rows on one expert, which is why
it passed even while §45.3's store bug was live. That is worth recording on its own: a
6-token prompt is not a batching test.

### 46.3 The comparator, and why it is not yet trusted

`scripts/mmid_hp_m4r_verify.py` calls m1 for the same four rows and memcmps the result
element by element. It reports differences even on the 131-word run, where the end-to-end
hash is identical, and its first reported line is byte-identical between the 131- and
435-word runs:

```
M4R_MISMATCH expert=0 row=0 grp=0 col=1 m4r=0 m1=-3.65188098
M4R_MISMATCH expert=0 row=0 grp=0 col=3 m4r=0.0391203165 m1=0.234226063
```

Identical values across two different prompts, and "identical end-to-end while the rows
disagree", cannot both be true of a correct oracle, so the comparison harness is wrong
somewhere. The two candidates are the `float ref[4 * 2048]` scratch (32 KB per group on a
worker stack) and the reuse of `gemm_kernel` with `count_n` taken from the m4 path, since
m1 stores whole 32-wide N tiles. Neither is proven yet.

The end-to-end hashes are trustworthy because they are the same measurement used for
every other entry in this file. On that basis the four-row kernel is rejected for the
435-word anchor and the tree is restored to `patches/v47-35b-a3b-llama-omni.diff`
byte-identical (14 files, 675 insertions, 56 deletions), with `538a01ea...` and
`9df75ffe...` both reproducing again after the rebuild.

### 46.4 What this changes about the plan

Two of the three explanations for the §44 shortfall are now gone:

- the four-row layout is not four independent rows, but that only mattered for §45's
  shared-scale kernel, and per-row scales are available and loadable (§46.1);
- the group induction and the four-destination store work (§46.2);
- what remains is a numerical difference that only shows up on long prompts.

Until the comparator is fixed there is no way to tell a genuine fp16 accumulation-order
difference from a harness artefact, and the next run should be spent fixing the comparator
rather than on another 11-minute end-to-end hash. A comparator that agrees on the
131-word prompt - where the hashes agree - is the precondition for trusting it at 435.

## 47. The kernel roofline: `MUL_MAT_ID` is latency bound, and attention is 30x worse than it

§44 blamed `MUL_MAT_ID`'s 37% of peak on B weights being re-streamed from L2 at 63 GB/s.
Measuring the kernel on its own, with no model and no file I/O, shows that is wrong: the
rate is flat as the B working set grows 250x, so there is no bandwidth wall to break. The
same measurement also puts the whole pipeline on a common footing for the first time, and
the ranking it produces is not the ranking the time shares suggested.

### 47.1 The hp m1 kernel, measured alone

`scripts/hp_bench.py` runs `gemm_kernel_i8i4_hp` on synthetic A and B, single threaded, on
a core that can execute the SpacemiT dot instructions. Payload bytes are arbitrary - both
kernels read them as signed nibbles - and the fp16 scale fields are written by type so no
NaN enters. Two things are varied: N, and therefore the size of B.

| shape | n | K | B size | GMAC/s | GB/s | ms/call |
| --- | --- | --- | --- | --- | --- | --- |
| one N32 tile, B fits L1 | 32 | 2048 | 0.04 MB | 16.7 | 10.0 | 0.004 |
| 64 tiles, B in L2 | 2048 | 2048 | 2.36 MB | 18.0 | 10.1 | 0.233 |
| 256 tiles, B larger than L2 | 8192 | 2048 | 9.44 MB | 18.1 | 10.2 | 0.928 |

18.1 GMAC/s per core is 8.2 MAC per cycle at 2.2 GHz, 5.4% of the 338 GMAC/s figure this
file has been using as peak. Times eight threads that is 145 GMAC/s, against the 125.6
GMAC/s the op actually achieves in the model (§42), so the op's rate is just this kernel's
rate. There is no gap between kernel and op to close.

The important row is the pair that differ only in B size. Going from 2.36 MB to 9.44 MB of
B - past L2 - moves the rate by 0.5%. A kernel waiting on memory cannot do that. The first
row, with all of B in L1, is *slower* (16.7), because one N32 tile per call leaves the call
overhead and the A decode unamortised; the run-to-run spread on that row is a few GMAC/s,
so treat 13-17 as the value.

So `MUL_MAT_ID` is bound by instruction latency inside the kernel. §41 measured the same
thing from the other end: 0.33 IPC on the QK GEMM, one instruction issued every three
cycles, which is a dependency chain that nothing else can fill. Batching rows, reusing B
panels, and prefetching expert weights all leave that chain untouched, which is why the
panel-reuse experiment recorded earlier came back empty while the traffic arithmetic in
§44.1 said it should have won.

### 47.2 Four rows are worth 2.6x, and not for the reason §44 gave

The same harness with the four-row A layout, through the existing `hp_m4`:

| shape | n | K | B size | GMAC/s | GB/s | ms/call |
| --- | --- | --- | --- | --- | --- | --- |
| 4 rows | 2048 | 2048 | 2.36 MB | 47.4 | 6.7 | 0.354 |
| 4 rows | 8192 | 2048 | 9.44 MB | 47.0 | 6.6 | 1.429 |

47.0 GMAC/s per core for four rows, and 6.6 GB/s instead of 10.2, so batching four rows cuts
B traffic by only 1.5x as measured while raising throughput 2.6x. The gain comes from four
independent accumulator chains filling the latency that one row leaves idle, not from the
4x traffic reduction §44.1 projected. That number was wrong in both directions: the traffic
does not fall 4x (the kernel still re-reads B per k sub-block), and the traffic was not the
constraint.

The 2.6x is real and is the size of the prize for a bit-exact four-row MoE kernel: 68.20 s
becomes about 26 s, 42 s off prefill. §45 and §46 established that the existing four-row
kernel cannot be reused for it because it shares row 0's scales, so that prize needs the
per-row-scale version.

### 47.3 The TCM staging path is unavailable on this machine

The staged path that feeds the IME2 matrix engine is behind `SPACEMIT_DISABLE_TCM`. Turning
it off aborts immediately:

```
ime.cpp:1771: wait tcm buffer failed for cpu_id: 7
```

with, at startup, `alloc_chunk: open(/dev/tcm_sync_mem) failed, errno=2`. The TCM staging
buffers need `/dev/tcm_sync_mem`, which this environment does not provide, so the engine
route is not reachable here and the RVV dot kernels are the entire budget. That is worth
stating plainly rather than treating `SPACEMIT_DISABLE_TCM=1` as a tuning choice.

### 47.4 Efficiency per op, which reorders the work

With a rate for each op, the 10k prefill splits like this:

| op | time | MACs | rate | share of time | share of MACs |
| --- | --- | --- | --- | --- | --- |
| `FLASH_ATTN_EXT` | 72.56 s | 297 GMAC | **4.1 GMAC/s** | 22.9% | 1.2% |
| `MUL_MAT_ID` | 68.20 s | 8.569 TMAC | 125.6 GMAC/s | 21.6% | 35% |
| `GATED_DELTA_NET` | 62.62 s | small | - | 19.8% | - |
| `MUL_MAT` | 41.45 s | ~12 TMAC | 289 GMAC/s | 13.1% | 49% |
| `MAP_CUSTOM1` | 17.61 s | 0 | 0 | 5.6% | 0 |
| `CONCAT` | 7.67 s | 0 | 0 | 2.4% | 0 |

The `MUL_MAT` MAC count is the op's own rate times its own time, so it is consistent rather
than independent; the others are counted or derived from counters in §42.

Attention is the outlier. It moves 1.2% of the MACs in 22.9% of the time, at 4.1 GMAC/s -
1.2% of the 338 GMAC/s figure, and *four times worse per MAC than the MoE kernel* that §44
was worried about. Per core that is 0.5 GMAC/s, 0.23 MAC per cycle. A kernel doing that
little arithmetic per byte is not arithmetic bound at all: §43 already attributed 34% of its
thread-seconds to K repacking, and the rest is tile bookkeeping. Nothing in this file has
been attacking the largest inefficiency; the work has been going to the ops that were
largest by time share, which is the same as largest by inefficiency only if all ops are
equally inefficient, and they are not.

### 47.5 What the numbers imply for the target

Measured MAC work for 10k prefill is about 21 TMAC (8.569 counted in MoE, ~12 in dense, 0.3
in attention, plus GDN). At the best rate any kernel here reaches - 47.0 GMAC/s per core,
376 GMAC/s over the eight threads - that is 56 s, or 178 tok/s. The current 316.5 s is 5.7x
that, and almost all of the gap sits in attention, `MUL_MAT_ID`, GDN, and 25 s of pure
packing ops.

So 200 tok/s at 10k is not reachable by tuning: it needs the eight columns of the X100 cores
as well, and it needs attention to stop spending 96% of its time on things that are not
multiply-accumulate. Both are real pieces of work, and the next one started should be
attention, because it is the furthest from its own roofline and has the most to give.

## 48. The decode cache is 4.4 GB, and it makes 10k prefill unrunnable

`LLAMA_MOE_DECODE_WINDOW=64` looks like a cache setting. It is an allocation, and at 10k
context it does not fit.

### 48.1 Measured

Memory projection at model load, same command each time (`-c 10240 -b 10240 -ub 10240`,
12k would be 16101):

| environment | projected host memory | outcome |
| --- | --- | --- |
| `DECODE_WINDOW` unset | 11633 MiB | runs |
| `DECODE_WINDOW=64`, `LOOKAHEAD_PREFETCH=1` | 16061 MiB | killed by the OOM path |

15997 MiB is the whole box. The window is 4.4 GB: 64 slots x 40 layers x 1.69 MB of
expert weights. Both numbers are reproducible to the MiB.

The failure does not look like an allocation failure. The process prints
`failed to fit params to free device memory ... abort` as a warning, then starts prefill,
runs two of forty MoE layers, and dies with `Illegal instruction` - which is how this box
reports a fault taken under memory pressure, not a bad instruction. That cost three runs
before the projection line was read carefully, so: **if a prefill run on this machine stops
in the first layers with `Illegal instruction`, check the projection first, not the code.**

### 48.2 It also invalidates the recorded 10k recipe

The locked recipe in §17.2 includes `LLAMA_MOE_DECODE_WINDOW=64`, and the 10k prefill
numbers in this file were taken with it set. They ran, so at that point the box had memory
to spare, but the current build and the current memory state cannot reproduce them: at
11633 MiB the run completes, at 16061 it does not. Any 10k benchmark here has to state
which of the two it used.

The window is a decode optimisation and does nothing for prefill, so dropping it for
prefill measurements is correct on the merits and is what the numbers below do.

### 48.3 The current tree, verified

The tree is byte-identical to `patches/v47-35b-a3b-llama-omni.diff` (14 files, 675
insertions, 56 deletions) and 10k prefill measures

    316438.80 ms / 8511 tokens = 26.90 tok/s

against the 316.52 s recorded before this turn began. The baseline is intact, so the
instrumentation experiments that produced the two dead ends below did no damage.

## 49. Attention, measured per section: the GEMMs run at their isolated rate and fill every thread

§47 ranked attention first on inefficiency with 297 GMAC and 4.1 GMAC/s. The rate survives;
the reasoning behind it does not, and two of the intermediate conclusions recorded along the
way are wrong. This section replaces them with a section-by-section measurement on the code
that actually runs.

Three measurement problems had to be cleared first. All three cost runs.

### 49.1 `rdcycle` traps on this kernel

`scripts/fa_sections.py` used `rdcycle`, and the FA_SECTIONS numbers it left in this file
cannot be reproduced now: `rdcycle` raises `SIGILL` in user space. Verified outside the
build with a two-line program:

```c
__asm__ volatile("rdcycle %0" : "=r"(a));
```

```
Illegal instruction (core dumped)
```

so `mcounteren`/`scounteren` do not enable CY for user mode. Being `asm volatile`, the
compiler cannot drop it, so a build carrying one dies the first time the containing code
runs - which is what happened: enabling the timers turned a working run into `Illegal
instruction` with no other diagnostic.

`clock_gettime(CLOCK_MONOTONIC)` replaces it: vDSO-backed, 45 ns a call, measured over 200k
iterations. A 10k prefill makes about 820k calls for seven sections, ~37 ms against a 318 s
run, so it does not perturb what it measures. §28.1's note that a `clock_gettime` path cost
30 µs a call does not hold on this kernel.

### 49.2 The instrumentation has to be on the path that runs

`scripts/fa_sections.py` instruments the scalar `flash_attn` path. The current dispatch
takes `ggml_compute_forward_flash_attn_ext_tiled` whenever `neq1 >= GGML_FA_TILE_Q_MIN`, so
that path is not reached at all and its "k_repack 34.1%" share describes dead code.
`scripts/fa_tiled_sections.py` instruments the tiled function instead.

### 49.3 One die that looked like a code fault

Every 10k attempt died two MoE layers into prefill with `Illegal instruction` after printing
`failed to fit params ... abort` as a *warning*. The cause was memory, not code:
`LLAMA_MOE_DECODE_WINDOW=64` allocates 64 slots x 40 layers x 1.69 MB = 4.4 GB, moving the
host-memory projection from 11633 MiB to 16061 MiB against 15997 MiB physical.

    DECODE_WINDOW unset                      11633 MiB   runs
    DECODE_WINDOW=64 + LOOKAHEAD_PREFETCH=1  16061 MiB   killed

Reproducible to the MiB. Prefill does not use the decode cache, so the numbers below drop
it; §48 has the details.

### 49.4 The sections at 10k

8511 tokens, `-t 8 -b 10240 -ub 10240`, `GGML_FA_TILED_SECTIONS=1`, prompt eval 318.14 s.
Seconds are wall-clock summed across threads, and the kernel reports its own tile count:

    kv_tiles = 409382

| section | thread-seconds | share | ms/tile |
| --- | --- | --- | --- |
| qk (`simd_gemm_nc`) | 264.04 | 42.8% | 0.645 |
| pv (`simd_gemm`) | 136.63 | 22.1% | 0.334 |
| softmax (max, rescale, exp-sum) | 100.25 | 16.2% | 0.245 |
| mask (`fa_mask_tile` + -inf pad) | 57.21 | 9.3% | 0.140 |
| kpack (K widened to f32, transposed) | 46.58 | 7.5% | 0.114 |
| vpack (V widened to f32) | 6.56 | 1.1% | 0.016 |
| post (scale, pad, softcap, add) | 6.34 | 1.0% | 0.015 |
| total | 617.60 | | 1.509 |

### 49.5 What this corrects

**Attention is not imbalanced.** 617.60 thread-seconds is essentially 8 x 77 s, so all eight
threads are busy for the whole of the op. An earlier reading in this session - 280.8
thread-seconds against 8 x 72.5 s of wall time, hence "48% utilisation, the op is balance
bound" - was an artefact of dividing nanoseconds by 2.2e9 after the timer was switched from
`rdcycle`. Every figure in that reading was 2.2x low. The balance hypothesis, and the "half
the FA time is unaccounted" claim built on it, are withdrawn: nothing is unaccounted, and
§39's result that longest-first chunk ordering makes FA *worse* now has a simple reading,
which is that there was no imbalance to fix and only cache thrashing to lose.

**The GEMMs are not slow in situ.** A tile spends 0.645 ms in QK and 0.334 ms in PV, and
`scripts/simd_gemm_bench.py` measures the same two calls in isolation at 0.496 ms and
0.246 ms:

| call | isolated | in situ | ratio |
| --- | --- | --- | --- |
| QK M=512 K=128 N=64 | 0.496 ms | 0.645 ms | 1.30 |
| PV M=512 K=64 N=128 | 0.246 ms | 0.334 ms | 1.36 |

The 1.3x is operand traffic and the padded 512-row tile, not a defect. So the rate gap in
§47 has a different cause than the one implied there: it is not that the kernel is bad, it
is that attention performs 409,382 tile-GEMMs, which is 48 per prompt token.

**The tile count is the surprise.** A causal pass over 8511 tokens with `GGML_FA_TILE_Q`
512 is 17 q tiles against 133 kv tiles, about 1,130 pairs, and 40,938 per layer are
executed - a factor of 36. Roughly 16 of that is the head loop (the counter sits inside
it), and the remainder is the causal skip not paying off plus partial tiles. Heads were
missing from this session's arithmetic until the counter was added, which is why the MAC
totals kept refusing to reconcile. Any MAC estimate for attention here must include
`n_head`.

### 49.6 The one clean opportunity: QK runs at half vector width

**Unverified, see §50.5.** This subsection assumes `vlenb = 128`, i.e. an f32 LMUL=4 vector
holding 128 elements, on the strength of a `vlenb` print from the GEMM bench. §50.5 records
that the same library reports 32 for this board elsewhere, and that the board is on record
as reporting 32. The measurements below stand; the explanation of them does not.

`vlenb = 128`, so an f32 LMUL=4 vector holds 128 elements. `simd_gemm_bench.py` on
synthetic f32 buffers:

| shape | rate |
| --- | --- |
| QK `simd_gemm_nc` M=512 K=128 **N=64** | **8.46 GMAC/s** |
| QK, same but N=1024 | 16.69 GMAC/s |
| PV `simd_gemm` M=512 K=64 **N=128** | 17.05 GMAC/s |
| PV, same but N=1024 | 15.37 GMAC/s |

N=64 uses half the vector, and the same kernel at N>128 is exactly twice as fast. PV already
has N=DV=128, which is why it is whole. QK's 0.645 ms/tile, measured against 8.46 GMAC/s,
is consistent with the call being width-limited and not bandwidth-limited.

Running QK over two adjacent KV tiles at once (N=128) doubles its width, and it is
bit-exact: each output element's accumulation order over `kk` is unchanged when N changes -
the ukernel issues one `vfmacc` per kk per row regardless of how many columns a vector
holds - so 512x128 scores are the same bits as two 512x64 scores, and the existing
per-64-column softmax bookkeeping can run unchanged on the two halves. QK is 42.8% of
attention and the QK GEMM is about half of a tile's time, so this is worth roughly 16 s of
the 77 s attention wall, or 5% of 10k prefill.

That is worth doing and it is not worth 173 tok/s. The target remains out of reach on this
hardware for the reason §47 gives, and §49 changes only which parts are cheap.

### 49.7 Correction carried here

Two claims recorded earlier in this session are withdrawn by this section: "FA is 48%
thread-utilised / balance bound" (49.5) and "the QK GEMM is 20x slower in situ than in
isolation" (49.5). Both came from the wrong divisor and a MAC model that omitted heads.

## 50. Gated delta net: 20% of prefill, sitting on the f32 vector limit

GDN was the largest op in the 10k profile that had never been examined: 62.42 s of 318 s,
60 calls, 19.7% of prefill. It is not a missed optimisation. It is the f32 vector unit
running at its own rate, and the one change that would speed it up moves the anchors.

### 50.1 The shapes, measured rather than inferred

An env-gated one-shot print in `ggml_compute_forward_gated_delta_net_one_chunk` (removed
again; the tree is byte-identical to the patch):

    S_v = 128   H = 32   n_tokens = 8511   n_seqs = 1   K = 1   kda = 0   S_k = 128

So per token per head the op does four passes over a 128 x 128 state matrix: one decay
scale, `delta[j] = dot(row j, k)` over 128 rows, the rank-1 update `row j += delta[j] * k`,
and `attn[j] = dot(row j, q)`. That is 65,536 MAC per token-head, and

    8511 tokens x 32 heads x 30 layers x 65,536 MAC = 535.5 GMAC

against 62.42 s, i.e. **8.58 GMAC/s aggregate, 1.07 per thread**.

The op parallelises correctly: with `-t 1/2/4/8` on a 541-token prompt the GDN time goes
30.70 / 15.20 / 7.60 / 3.94 s, which is 7.8x on 8 threads. Nothing to fix there, and the
per-thread rate is identical at 541 tokens and at 8511, so the measurement is stable.

### 50.2 Where the time actually goes

`scripts/gdn_pass.c` (the four passes timed separately, single core) and
`scripts/gdn_rows.c` (the whole token-head, and a rewrite):

| pass | us per token-head | share |
| --- | --- | --- |
| decay scale over S | 2.95 | 13% |
| `delta[j] = dot(row j, k)` | 7.31 | 33% |
| rank-1 update `row j += delta[j] * k` | 4.83 | 22% |
| `attn[j] = dot(row j, q)` | 7.31 | 33% |
| total | 22.40 | |

22.40 us at 2.2 GHz is 49,280 cycles for 65,536 MAC: **1.33 MAC per cycle**. Each 128-element
dot costs 125 cycles, so the f32 vector unit here retires roughly one element per cycle
whatever the LMUL. That is the whole story of this op. There is no algorithmic waste to
remove: every one of the four passes is required by the recurrence, and each is already a
single vector loop over contiguous memory.

### 50.3 The one rewrite that works is not allowed, and the one that is allowed does not work

The obvious suspicion is the 256 `vfredusum` reductions per token-head, each a serial tree
followed by `vfmv_f_s` that drains the vector unit. `scripts/gdn_rows.c` keeps eight rows in
flight, each with its own m8 accumulator and its own 64-lane reduction, so every row's
summation order is untouched - and the row update and the attention dot share one read:

    bits: state=identical delta=identical attn=identical
    A one row at a time       23.19 us    2.83 GMAC/s
    B eight rows in flight    23.49 us    2.79 GMAC/s
    speedup 0.99x

Bit-identical, as designed, and completely neutral. The reductions were never on the
critical path in a way that mattered, so this line of attack is closed by measurement.

The measurement did find one real lever: the same dots at **LMUL=4 take 4.77 us against
7.31 us at LMUL=8, a 1.53x**, which on the two dot passes alone is 15% of the op. It cannot
be used. Changing LMUL changes which lanes accumulate which elements and changes the width
of `vfredusum`, so the sums differ in the last bits; that is not a rounding argument that
survives an 8511-step recurrence, and the anchors would move. Rejected on the accuracy
invariant, recorded here so it is not rediscovered as an opportunity later.

### 50.4 Conclusion

GDN is within 1.3x of the throughput this unit gives any f32 code, and the remaining 1.3x is
unreachable without moving outside the exact-bit contract. Its 62.42 s stands, which also
means the 200 tok/s target does not have 62 s of fat in it - there is nothing here to
recover.

### 50.5 A contradiction that has to be recorded, not resolved

`__riscv_vlenb()` reports **128 inside libggml-cpu** and **32 in a standalone program built
with the same compiler and the exact `-march`/`-mabi` from `compile_commands.json`**:

    library  (GDN probe):  vlenb=128  e32m4=128  e32m8=256
    standalone (same flags): vlenb=32  e32m4=32   e32m8=64

Only one `libggml-cpu.so` exists, `taskset` shows the kernel exporting exactly 8 CPUs, and
a per-core sweep of the standalone binary reports 32 on all of them. There are no `-mrvv-*`
or `Zvl` flags anywhere in the build, no macro redefining `vlenb` in the SpacemiT headers,
and the comparison binary was linked from the same `/usr/bin/g++`.

This matters beyond bookkeeping, because it decides what §49.6's QK-at-half-width result
means. The GEMM bench numbers (8.46 GMAC/s at N=64 against 16.69 at N=1024) are exactly a
2x for a 4x column count, which is what a 128-lane register with 64 useful lanes predicts,
and is not what a 32-lane register predicts. So the library behaves as if it has 128 lanes
while the same code compiled outside it says 32.

Until that is explained, §49.6's KV-pairing recommendation is **unverified**: the arithmetic
that motivates it depends on which of the two numbers is real. The right next step is a
one-line probe that records `vlenb` on the worker thread that runs the GEMM, printed by the
GEMM path itself rather than by a neighbouring op, and to repeat `scripts/simd_gemm_bench.py`
pinned to a single CPU. Neither was done in this session.

A third data point already exists in this file and favours 32: the
`flash_attn_ext_supported_d_vlen1024_vf16` kernels are gated on `__riscv_vlenb() == 128`,
they are not selected on this board, and that gate is evaluated inside the same library. So
the library returns 32 on that path and 128 on the GDN probe's path. Resolving that is what
the two experiments above are for.

## 51. The vector width is 1024 inside the process, and it does not matter

Section 50.5 left a contradiction open: `__riscv_vlenb()` printed 128 from a probe in the
GDN op inside `libggml-cpu`, and 32 from a standalone binary built with the flags out of
`compile_commands.json`, on every CPU. The plan was to print it from inside the GEMM path,
in the translation unit that matters, on the thread that runs the GEMM.

### 51.1 The measurement

`scripts/vlenb_probe.py` puts three numbers in `simd_gemm`, next to the `KN` the loop is
about to use:

```
VLENB_PROBE raw_csrr=128 builtin=128 e32m4=128 e32m8=256 KN=128  M=512 K=256 N=64
VLENB_PROBE raw_csrr=128 builtin=128 e32m4=128 e32m8=256 KN=128  M=512 K=64  N=256
```

The raw `csrr vlenb` is inline asm, so no compiler fold is involved, and it agrees with the
builtin. Inside the process the core reports VLEN = 1024. The same binary shape standalone:

```
csrr vlenb=0x20 (32 bytes)  csrr 0xc22=32  __riscv_vlenb()=32  m4=32 m8=64
```

25 consecutive standalone runs, no affinity mask: 25 of 25 report 32. Pinned to each of
CPUs 0-7: all report 32. `/proc/cpuinfo` lists 16 harts, the shell's
`Cpus_allowed_list` is `0-7`, and `taskset` to 8-15 is rejected, so the process never
reaches a different cluster.

So the width is not a property of the hardware as a standalone program sees it. Something
in the process changes it. The one gate in the tree that reads the same value,
`ime.cpp:1169`, is `const bool supported_vlen = (__riscv_vlenb() == 128);`, and its kernels
are named `*_vlen1024_*`. The reading that fits all four observations is that the SpacemiT
IME2 path brings the core up in its 1024-bit mode, and that the standalone program stays in
the 256-bit default because it never touches IME. This is recorded as the consistent
reading, not as a proven mechanism: nothing here instruments the mode register.

### 51.2 Correction to section 49.6

The probe also prints the shapes, which were being assumed:

```
QK  simd_gemm_nc   M=512  K=256  N=64      DK = 256
PV  simd_gemm      M=512  K=64   N=256     DV = 256
```

`DK = DV = 256`, not 128. Section 49.6 said "PV has N = DV = 128". With vlenb = 128 the
comparison is: PV's N=256 spans two m4 instructions, QK's N=64 fills half of one m4 group
and needs none of the chunk loop's full iterations. QK retires half the columns per
instruction, which is the 2:1 ratio against PV at equal MAC count (264.04 s vs 136.63 s) —
still the right explanation, with the right number behind it.

It also explains a gate that looked odd. `flash_attn_ext_supported_d_vlen1024_vf16` requires
`vlenb == 128` *and* `d <= 128`, and the specialisation exists in the tree unused. `vlenb`
is satisfied in-process; `d = 256` is what excludes it.

### 51.3 The falsification

If QK is half-width because it retires 64 of 128 lanes, then running the GEMM at the width
N actually needs should halve its cost. `scripts/fa_gemm_wide.py` makes that concrete: an m8
group covers PV's N=256 in one instruction instead of two.

The construction is bit-exact, and not by an argument about rounding. A GEMM has no
cross-lane operation: every lane holds one independent output element, and its accumulation
order over `kk` is the sequence of `vfmacc` in the loop. Which register group holds a lane,
and how many lanes are live, cannot change any value. Only the instruction count changes.

First attempt, RM=7 as in the m4 kernel:

| PV section | m4 baseline | m8 RM=7 |
|---|---|---|
| pv | 0.71 s / 3840 tiles | 6.42 s / 5566 tiles |

7 m8 accumulators plus the B group is 56 registers on a 32-register file. The group is
spilled and the kernel is 9x slower. RM is a property of the group width, so it moved into
the policy struct: m4 keeps 7 (7+1 groups of 4 = 32 registers, exactly full), m8 takes 2
(2+1 groups of 8 = 24, leaving 8 for the loop).

Second attempt, RM=2, measured against the baseline at the same command line:

| | m4 baseline | m8 RM=2 |
|---|---|---|
| qk | 2.981 s | 3.020 s |
| pv | 1.569 s | 1.760 s |
| FA total | 6.306 s | 6.569 s |
| prompt eval | 28162 ms / 541 tok = 19.21 tok/s | 28175 ms = 19.20 tok/s |

Halving PV's instruction count changed end-to-end prompt eval by 13 ms in 28 s, and the
section itself got worse. Reverted; the tree is byte-identical to the patch again and the
standard anchor still gives `538a01ea67932df3700293ec90255be0`.

The conclusion is the useful part: **attention GEMM throughput here is not bound by
instruction count.** That withdraws the plan in section 49.6 to pair two KV tiles and run QK
at N=128, which was the same lever applied by a much more invasive route — it would have
rewritten the KQ stride, the mask packing and the online-softmax offsets inside the tile
loop to buy nothing.

What the numbers do point at is the B operand. Every ukernel call re-reads all of B, so B
traffic per tile scales as `M / RM` — that is why dropping RM from 7 to 2 cost 12% even
after the spills were gone. RM = 7 is already the maximum for m4, because 8 groups of 4 is
the entire register file. Raising reuse further needs B staged somewhere other than a
register group, which the tile loop does not currently do.

### 51.4 Where this leaves the accounting

FA is 73.7 s of the 396 s 10k profile. Of that, `qk` 42.8% and `pv` 22.1% are now known to
sit against a register-file limit rather than a width limit, `softmax` is 16.2%, and the
remaining 18.9% is mask packing, which was already vectorised in section 34. The next
largest item in the profile, `MUL_MAT_ID` at 68.2 s, is the one with a measured live
alternative (the 4-row kernel at 47 vs 18 GMAC/s single-core) that is blocked on precision
rather than on a bound.

## 52. Why the 4-row MoE kernel loses precision, and what the format actually allows

`MUL_MAT_ID` is the largest single item left in the 10k profile at 68.2 s of 396 s, and it
is the only one with a measured live alternative: the 4-row kernel runs at 47 GMAC/s
single-core against 18 for the 1-row kernel. Two things stood between that and the target:
the prefill path never selects it, and when it is selected it does not reproduce the
reference token stream.

### 52.1 The selection gap

For `block_q4_0` with `INTER_SIZE == 256`, `ime.cpp:272` picks `gemm_kernel_i8i4_hp` with
`quantize_a_4row_i8_hp`. The 4-row packer is only called from `ime.cpp:375`:

```c
if (rows_tobe_handled == row_align && quantize_a_4row_i8 == nullptr) { ... }
```

so it needs a full group of `row_align` rows to be present in that task. The recorded
`m4-gap` note is that prefill does not currently reach it.

### 52.2 Where the numerics go

`quantize_a_4row_i8_hp` (`rvv_kernels.cpp:2100`) reduces the four rows to a single maximum
before choosing a scale:

```c
vfloat32m1_t v_max_abs = __riscv_vfmax_vv_f32m1(v_a0_abs, v_a1_abs, vl);
v_max_abs              = __riscv_vfmax_vv_f32m1(v_max_abs, v_a2_abs, vl);
v_max_abs              = __riscv_vfmax_vv_f32m1(v_max_abs, v_a3_abs, vl);
float        max_abs_a = __riscv_vfmv_f_s_f32m1_f32(v_a_max);
scale_temp[kk] = max_abs_a / ((1 << 7) - 1);
```

Every one of the four rows is then multiplied by `1.0f / scale_temp[kk]` and stored as
int8 against that one scale, and `scale_a_ptr[0]` is the only slot written. The 1-row path
(`rvv_kernels.cpp:1989`) does the same but per row, so the two disagree in exactly the case
that matters: four rows of one token block whose magnitudes differ. The small rows are
quantised coarsely, and the error does not cancel.

This is not a slip in the optimised packer — it is the format's own definition.
`quantize_a_nrow_i8_hp_ref` (`rvv_kernels.cpp:1740`), the scalar reference the vector
version is checked against, computes the same shared maximum:

```c
for (size_t row = 0; row < MB_ROWS; row++) {
    for (size_t bk = 0; bk < k_subblk_len; bk++) {
        max_abs_a = std::max(max_abs_a, std::abs(a_ptr[row * count_k + k + bk + kk * k_subblk_len]));
    }
}
scale_temp[kk] = max_abs_a / ((1 << 7) - 1);
```

and writes `scale_a_ptr[0]` and `scale_avg_ptr[0]` only.

### 52.3 But the layout is per-row, so the fix is expressible

The strides say the format has room for one scale per row, not one per group:

```c
int64_t a_subblk_stride     = q8_hp_blk_size(k_subblk_len, false, false) * MB_ROWS;  // 34 * 4 = 136
int8_t * quant_a_blk        = a_subblk_base + sizeof(_Float16) * MB_ROWS;            // 4 fp16 slots
_Float16 * scale_avg_ptr    = quant_a_ptr + a_nrow_block_stride - sizeof(_Float16) * MB_ROWS;
scale_avg_ptr[0]            = scale_avg;                                            // 4 slots, 1 written
```

Each 32-element subblock reserves four `_Float16` scale slots before its four int8 rows, and
each 256-element block reserves four `_Float16` block-scale slots at the end. Both are
allocated per row and both are written only in slot 0.

So per-row scales need no layout change and no different hardware kernel. What they need is:
four `scale_temp` rows, four `scale_avg` values, four `scale_factor` values, four written
`scale_a_ptr` slots, four written `scale_avg_ptr` slots, and per-row `rep_scale_a`. That is
the `m4-perrow` task, and the earlier attempt that matched the standard and 131-word anchors
but moved the 435-word one is not explained by the format — the format can carry it.

Because `gemm_kernel_i8i4_hp` is the same kernel for the 1-row and 4-row calls, the
K-accumulation structure does not change, so a correct per-row packer should be bit-identical
to four 1-row calls by construction. That is what makes this worth finishing rather than
falsifying: it is the one remaining lever with a measured 2.6x on the kernel, and its
blocker is arithmetic this file already contains in per-row form thirty lines above.

### 52.4 Correction: the 4-row packer is not dormant

52.1 repeated the recorded `m4-gap` note that prefill never reaches the 4-row kernel. A
one-line probe in `quantize_a_4row_i8_hp` contradicts that: it prints during a plain
prefill run of `/tmp/p512.txt` with `-ub 1024`. The entry condition at `ime.cpp:375` is
`rows_tobe_handled == row_align`, and with `INTER_SIZE == 256` the hp packer is non-null, so
any expert that receives four or more tokens in one task takes the 4-row path. At prefill
token counts that is every expert.

That reverses what the previous paragraph means. The two anchors this file has been
checking are produced by a build that already quantises four rows against a shared
subblock scale, and both still hold:

```
538a01ea67932df3700293ec90255be0   standard prompt, -n 60
9df75ffe92613a3f028587a53f6e69da   435-word prompt, -ub 1024 -n 32
```

So the shared scale is inside the accepted numerics, and switching to per-row scales would
be a change to the reference stream rather than a free recovery of accuracy. The invariant
is that greedy decode reproduces the reference stream, and the reference stream is the one
this build emits. That makes the 2.6x unavailable: it is not blocked by a layout, an
arithmetic bug or a missing kernel — it is blocked by the invariant, because the faster
kernel's scale granularity is part of what defines the answers.

Section 52.1-52.3 are kept as written because the layout analysis and the location of the
shared maximum are correct and useful; only the assumption about whether the path runs was
wrong, and it was wrong in a way that changes the conclusion.

### 52.5 Where the remaining headroom actually is

With the 4-row kernel in use, `MUL_MAT_ID` runs at 15.7 GMAC/s per thread against roughly
18 GMAC/s for the 1-row kernel measured in isolation. The group path is therefore already at
87% of the kernel it calls, and the 47 GMAC/s single-core figure does not transfer to the
real op. The remaining 13% is the whole of what a better MoE schedule could win without
touching numerics, which puts a ceiling of about 1.15x on the 68.2 s item, or 9 s of the
396 s profile.

That is the shape of the whole problem now. Every large item in the 10k profile has been
taken to a measured bound: attention GEMMs to the register file (51), GDN to the f32 vector
unit at 1.33 MAC/cycle (50), `MUL_MAT` to 289 GMAC/s, expert reads to the 1.05 GB/s device
ceiling, and `MUL_MAT_ID` to the scale granularity that defines the reference stream. The
sum of the remaining identified wins is single-digit percent against a target that needs
7x.

## 53. QK runs on two KV tiles at once: 10k prefill 317.6 -> 304.2 s

Section 51 falsified widening PV and concluded that attention GEMM throughput was not
instruction-count bound. That conclusion was too broad, and the reason it was drawn wrong
is visible in section 51's own probe: it printed the shapes as `QK N=64` and `PV N=256`
while noting `vlenb = 128`, and then only tested PV.

### 53.1 The shape sweep, in process

`scripts/fa_gemm_bench2.py` registers one `simd_gemm_nc` at M=512 K=256 on a flat,
L2-resident buffer, at four widths, and pins to one CPU:

| N | per call | total for the same 64 columns | GMAC/s |
|---|---|---|---|
| 32 x4 | 0.978 ms | 3.913 ms | 1.07 |
| 64 x2 | 1.013 ms | **2.027 ms** | 4.14 |
| 128 x1 | 1.046 ms | **1.046 ms** | 16.04 |
| 256 x1 | 1.948 ms | 1.948 ms | 17.23 |

Cost per **call** is flat across N = 32, 64 and 128, and doubles at 256 — which is exactly
one more m4 group at vlenb = 128. The machine charges for the lanes it reserves, not the
lanes that hold live output. So QK at DK = 64 spends half of every group on nothing, while
PV at DV = 256 is already full width. Section 51 tested the one shape that could not show
the effect.

This also corrects section 51's conclusion from "not instruction-count bound" to
"instruction-count bound, but only where N is below the group width". The two statements
differ in which shapes are worth touching.

### 53.2 The change

`scripts/fa_qk_pair.py`. QK now takes two adjacent KV tiles in one call at N = 128, halving
its instruction count. PV stays per tile.

Why PV cannot be merged, and QK can:

- `simd_gemm_nc` overwrites C, and a GEMM has no cross-lane operation, so column j of the
  pair runs the same vfmacc sequence as column j of a lone tile.
- The softmax still advances one 64-tile at a time in the original order, so `M`, `S` and
  the `expf(Mold - Mnew)` rescale sequence are untouched. That sequence is precisely what
  the masked anchor detects when the tile height itself changes (section 43.2), so it is
  the thing that must not move.
- PV's two halves have the rescale of `VKQ32` between them, so merging would reorder the
  accumulation. It gets a row stride instead (`simd_gemm_lda`), because `KQ` now holds 128
  columns and PV reads 64 of them.

Skipping is preserved: both halves' masks are built before the GEMM so a fully masked pair
costs only the scan, and a half that is masked out never touches `VKQ32`.

Probe confirming the shape actually used, `M=512 K=256 N=128 n_tiles=2`.

### 53.3 The measurement

Two clean builds, adjacent, same machine state, all three anchors checked on each:

| 10k | prefill | tok/s | `FLASH_ATTN_EXT` |
|---|---|---|---|
| baseline | 317.64 s | 26.79 | 79.24 s |
| QK paired, N=128 | **304.20 s** | **27.98** | **70.15 s** |
| delta | **-13.44 s (-4.2%)** | **+4.4%** | **-9.09 s (-11.5%)** |

```
538a01ea67932df3700293ec90255be0   standard, -n 60
9df75ffe92613a3f028587a53f6e69da   435-word masked, -ub 1024 -n 32
35abb48ddafd70f4e11bf3b063dbd7ba   10k, -ub 10240 -n 32
```

FA fell 11.5%, close to the 50% of QK's 42.8% share that halving the instruction count
predicts, less the extra K pack and mask traffic for two tiles in one pass.

### 53.4 Correction: the two clusters are x100 and a100

Section 51 explained the in-process `vlenb = 128` as the IME2 path bringing the core up in
1024-bit mode, and stated that the standalone tests on CPUs 0-7 ruled out a cluster
explanation. Both parts are wrong.

```
processor 0-7   uarch : spacemit,x100    marchid 0x8000000058000002
processor 8-15  uarch : spacemit,a100    marchid 0x8000000041000002
```

and the backend announces which one it uses:

```
CPU_RISCV64_SPACEMIT: num_cores: 16, num_perfer_cores: 8, perfer_core_arch_id: a064,
                      exclusive_main_thread: 0, use_ime1: 0, use_ime2: 1, cpu_mask: ff00
```

`cpu_mask: ff00` is harts 8-15, the a100 cluster. The shell is confined to
`Cpus_allowed_list: 0-7` (the x100 cluster; `taskset -c 8..15` returns `EINVAL`), so every
standalone binary in section 51 — 25 unpinned runs and all eight pinned ones — measured
x100, while llama measures a100. The 128 vs 32 split is two different cores, not one core
in two modes.

The mechanism therefore needs no mode switch, and the observation that the `*_vlen1024_*`
kernels are gated on `vlenb == 128` and still unselected is explained by `d = 256`, as
section 51 already noted.

What this does not change is any measurement in this file: they were all taken through
llama, so they were all taken on a100 at `vlenb = 128`. What it does mean is that a
standalone microbenchmark on this board is measuring the other cluster unless it first
moves itself to harts 8-15.

### 53.5 Reproducibility defect fixed

`patches/v47-35b-a3b-llama-omni.diff` was produced by `git diff`, which omits untracked
files, so `ggml/src/ggml-cpu/spacemit/ssm_conv_rvv.cpp` was never in it and the patch could
not rebuild the board tree from a clean checkout. Found when a restore left CMake unable to
find the file. The patch is now generated after `git add -N`, carries 16 diff blocks, and is
verified to round-trip: clean tree -> apply -> `git diff` is byte-identical to the patch.

## 54. The FA split after pairing, and the scalar maximum

### 54.1 Two falsifications first

**PV cannot be widened by splitting M.** The recorded plan was to halve M from 512 to 256 so
PV "fits one m4 group". N is what a group covers, not M, so splitting M cannot change it,
and the sweep in 53.1 already says N=256 is the *most* efficient width measured
(17.23 GMAC/s against 16.04 at N=128). Nothing to win; withdrawn.

**The idle x100 cluster cannot be added on top.** The backend binds to harts 8-15
(`cpu_mask: ff00`, `num_perfer_cores: 8`, `perfer_core_arch_id: a064`), leaving the eight
x100 cores unused, so running `-t 16` looked like free capacity. Measured at 541 tokens:

| threads | prompt eval |
|---|---|
| 8 (a100 only) | 26930 ms / **20.09 tok/s** |
| 16 (both clusters) | 30248 ms / **17.89 tok/s** |

Slower. The x100 cores are the low-clock vector-narrow cluster (vlenb = 32 against 128), and
the IME offload still lands on a100, so adding them splits the work across two very unequal
halves and loses more to imbalance than it gains. `SPACEMIT_PERFER_CORE_ID` cannot mix the
clusters either: it aborts when a listed core's arch does not match
`SPACEMIT_PERFER_CORE_ARCH`.

### 54.2 The split after pairing

`scripts/fa_sections2.py` re-times the restructured loop (section 49's timers were built on
the one-tile version). 10k, one ubatch:

| section | thread-s | share |
|---|---|---|
| softmax | 187.0 | 31.6% |
| pv | 155.6 | 26.3% |
| qk | 152.1 | 25.7% |
| kpack | 48.8 | 8.3% |
| mask | 35.3 | 6.0% |
| vpack | 7.2 | 1.2% |
| post | 4.9 | 0.8% |

`qk` is 152.1 s where section 49 measured 264.0 s, so the pairing halved the largest section
and softmax is now first. That is worth knowing on its own: the section that had been
assumed to be a memory-bound rescale is not.

### 54.3 The maximum is 66.7% of softmax

Splitting the softmax slot three ways inside the row loop:

| | thread-s | share of softmax |
|---|---|---|
| per-row max | **100.4** | **66.7%** |
| running-state rescale | 11.7 | 7.8% |
| exponentials | 38.4 | 25.5% |

The rescale, which is the part that touches the 512 KB accumulator, is the *smallest* of the
three. The largest is `ggml_vec_max_f32`, and it is a scalar loop:

```c
float max = -INFINITY;
for (int i = 0; i < n; ++i) {
    max = MAX(max, x[i]);
}
```

109.7M row-visits by 64 elements each at 100.4 thread-s is 2013 cycles per row, about 31
cycles per element, which is the price of a dependent compare-select with no vectorisation.

### 54.4 The change and the result

`scripts/vec_max_rvv.py` reduces the row with `vfredmax` over an m4 group instead of the
scalar loop. Taking a maximum is order-independent for finite values, so this is bit-exact
on its own terms rather than by a tolerance argument - which makes it the one rearrangement
in this loop that does not need section 43.2's protection. The `-INFINITY` seed is kept, so
an all-masked row still returns `-INFINITY` and the caller's skip branch fires as before.

NaN and signed zero are the cases where a reduction is not order-free, and neither reaches
this function: attention scores here are finite or `-INFINITY` by construction.

| 10k | prefill | tok/s | `FLASH_ATTN_EXT` |
|---|---|---|---|
| QK paired (53.3) | 304.20 s | 27.98 | 70.15 s |
| + vectorised max | **297.19 s** | **28.64** | **66.45 s** |
| delta | **-7.01 s (-2.3%)** | **+2.4%** | **-3.70 s (-5.3%)** |

All three anchors re-checked on the new build:

```
538a01ea67932df3700293ec90255be0
9df75ffe92613a3f028587a53f6e69da
35abb48ddafd70f4e11bf3b063dbd7ba
```

The 100.4 s was measured with six `clock_gettime` calls per row in the loop (about 45 ns
each), so part of it is probe overhead; the realised 7.0 s wall is the honest figure and it
matches the arithmetic once that overhead is removed.

Cumulative on this session's two accepted changes: 317.64 -> 297.19 s, **26.79 -> 28.64
tok/s**, `FLASH_ATTN_EXT` 79.24 -> 66.45 s.

## 55. Decode residency: the slot bank never hits, and the window is the reason

Section 27 established that the expert read is at the device ceiling for prefill. Decode is a
different question, because a single token re-reads the same routing set every step and should
be served from residency instead of from storage. The instrumentation says it is not.

### 55.1 The measurement that opened this

Plain `llama-completion`, `-n 8`, `--moe-slot-bank 384`:

```
[moe-ssd] decode #2 tok=1 used=8 layers=40 unique/l=8 miss=320 hit=0 pack=40/40 nth=6
          pread_wall=137ms pread_sum=248ms bytes=540MiB par=1.81 io=3939MiB/s
          readall=540MiB calls=320 realio=3939MiB/s span=1 pmgmt=140.9ms zerocopy=98%
[moe-ssd] total[decode]: miss=5052 bytes=8525.2 MiB pread=6312ms
eval time = 2397.08 ms / 7 runs (342.44 ms per token, 2.92 tokens per second)
```

`miss=320` is exactly `40 layers x 8 experts` and `hit=0` on every step from `#2` to `#8`.
A bank that holds 384 slots per layer cannot miss every access for a working set of 8 experts
per layer. Two readings were possible: capacity, or the bank is not engaged.

The capacity reading is wrong. `--moe-slot-bank` is documented as **per layer**, so 384 slots
per layer is 15 360 slots in total against 320 needed per token. It is the second reading.

### 55.2 Why it misses: the window is a separate switch and it defaults off

`llama_model::moe_decode_window()` reads `LLAMA_MOE_DECODE_WINDOW` and returns `0` - off -
when the variable is unset. Only the `auto` branch derives a window from the bank, and it
divides the total by the layer count:

```
want = params.moe_slot_bank / n_moe;      // 384 / 40 = 9
lo   = max(1, hparams.n_expert_used);     // 8
```

So the derived window is 9 against a per-token demand of 8. That leaves one slot of slack per
layer for anything to survive to the next token, and one slot is not a working set. The bank
was therefore allocating near-exactly one token's routing set and evicting it before the next
token could reuse it, which is why every access is a miss.

### 55.3 Sweep: window and bank together

Bank sized as `40 x window` so the residency matches the window. Adjacent runs, `-n 32`:

| config | window | bank | ms/token | tok/s | misses in run |
|---|---|---|---|---|---|
| control | off | 384 | 416.75 | 2.40 | 12 732 |
| win16 | 16 | 640 | **356.18** | **2.81** | 7 731 |
| win32 | 32 | 1280 | 387.52 | 2.58 | 6 545 |
| win64 | 64 | 2560 | did not complete | - | - |

The window does engage residency: at step 32 the `win16` run reports `miss=231 hit=89` and
`win32` reports `miss=201 hit=119`, against a flat `hit=0` for the control. Misses fall from
12 732 to 6 545, a 49% reduction.

Time does not follow the misses. `win32` halves the misses relative to the control and lands
slower than `win16`, which only cuts them by 39%. The slot-management side (`pmgmt`, and the
`pevsave` counter at 4599 and 2773 for the two windowed runs) grows with the window and eats
most of what the saved reads would have bought. This is the same shape as section 27.6's
finding that MoE scheduling changes trade a saved read for a paid bookkeeping cost.

`win64` at a 4.3 GiB bank did not finish inside the 300 s cap.

### 55.4 Interleaved A/B, and the honest size of the effect

`-n 64`, two interleaved rounds, `--moe-slot-bank 640`:

| round | off | window 16 |
|---|---|---|
| 1 | 370.40 ms/tok (2.70 tok/s) | 377.30 ms/tok (2.65 tok/s) |
| 2 | 502.36 ms/tok (1.99 tok/s) | 364.81 ms/tok (2.74 tok/s) |
| mean | 436 ms (2.35 tok/s) | **371 ms (2.72 tok/s)** |

Round 1 puts the two within noise of each other; round 2 has the control at 502 ms, which is
the drift this file has already recorded in section 41.5. The defensible claim is narrower than
the mean suggests: **window 16 holds 365-377 ms per token while the control ranges 370-502 ms**,
so the value is stability as much as throughput, and it is a 5-15% effect rather than a step.

### 55.5 Precision

The window changes residency only, so it must not move a reference stream. Checked:

```
window off : 538a01ea67932df3700293ec90255be0   standard, -n 60
window 16  : 538a01ea67932df3700293ec90255be0
window 32  : 538a01ea67932df3700293ec90255be0
window off : 9df75ffe92613a3f028587a53f6e69da   435-word masked, -ub 1024 -n 32
window 16  : 9df75ffe92613a3f028587a53f6e69da
```

An early run of this check returned `e6292604bd99af8bc0877445986a47a9` and looked like a
precision failure. It was the harness: `-no-cnv` was omitted, which changes the output
formatting that is hashed. With the reference command verbatim, all five hashes hold.

### 55.6 What this does and does not buy

Decode at `B=1` was 2.40-2.92 tok/s before this and is 2.65-2.81 tok/s with the window. Per
token the model still reads 540 MiB (8 experts x 40 layers x 1.69 MB), and 140 ms of a 342 ms
step is installing that set. The 20 tok/s target needs a 50 ms step, so residency cannot be
the mechanism that gets there; even a perfect hit rate only removes the 140 ms and lands near
5 tok/s, which is the figure section 30 already recorded for the windowed configuration.

The limitation is structural: 8-of-N routing churns the set between adjacent tokens, so an
infinite window still misses on the part that is new. Residency can recover the overlap; it
cannot remove the reads.

## 56. Falsified: the attention tile height is not limited by L2 capacity

Section 53.2 paired two KV tiles so QK runs at `N = 128`, which widened the per-thread `KQ`
and `mask` buffers by 256 KB each. Section 43.3 had chosen `Q_TILE = 512` before that was
true, and the pairing grew the per-thread working set to a size the old measurement never
saw. That made the choice worth re-testing rather than assuming.

### 56.1 The working-set arithmetic that motivated the test

Per thread, from `ops.cpp:8673`:

| buffer | floats | bytes |
|---|---|---|
| `Q_q` = 512 x 256 | 131 072 | 512 KB |
| `KQ` = 512 x 128 | 65 536 | 256 KB |
| `mask` = 512 x 128 | 65 536 | 256 KB |
| `VKQ32` = 512 x 256 | 131 072 | 512 KB |
| `V32` = 64 x 256 | 16 384 | 64 KB |
| `K_f32` = 256 x 128 | 32 768 | 128 KB |
| total | | **1.69 MB** |

Eight threads hold 13.8 MB against the 4 MB shared L2 on this SoC. `Q_TILE = 256` halves
every row of that table except `V32` and `K_f32`, for 0.94 MB per thread and 7.7 MB in total.

The prediction was that 256 should win.

### 56.2 The A/B

The two builds differ in exactly one file. `GGML_FA_TILE_Q` is a `#define` in `common.h`, and
rebuilding flipped only `libggml-cpu.so` (`0e5f7d32...` at 512, `42ae6f90...` at 256); every
other `.so` in `bin/` was byte-identical, so the comparison is a single-library swap and
nothing else in the build moved.

Two interleaved rounds, 10k text, `-ub 10240 -n 1`, 8511 tokens:

| round | `Q_TILE=512` | `Q_TILE=256` |
|---|---|---|
| 1 | 298.25 s / 28.54 tok/s | 296.87 s / 28.67 tok/s |
| 2 | 295.76 s / 28.78 tok/s | 296.80 s / 28.68 tok/s |
| mean | **297.00 s / 28.66** | **296.84 s / 28.68** |

The gap is 0.16 s in 297 s, 0.05%, and it changes sign between rounds. The 512 leg
reproduced the recorded 297.19 s, so both legs sit on the same calibration point and the
null result is not a drift artefact.

### 56.3 What this does and does not establish

It removes L2 capacity as the dominant term in the attention tile, which is worth having:
with section 49.7 having already shown that instruction count is not the bound either, the
two cheap explanations for the 66 s are both gone. What remains is section 44's per-tile
`VKQ32` accumulator round trip, and the `N = 128` pairing in section 53.2, which did move
the number by 11.5%, is the only lever in this area that has paid.

The limit of the evidence is explicit: 256 halves the working set to 7.7 MB, which is still
1.9x the 4 MB L2. The test therefore shows that a 2x reduction is neutral, not that capacity
is irrelevant at every size. A tile small enough to fit would be near `Q_TILE = 64`, where
the K repack redundancy that section 43.2 removed comes back, so the two effects would be
confounded and the measurement would not attribute either.

`Q_TILE` stays at 512. The 256 build is not adopted and the tree is unchanged; the A/B
harness is `scripts/ab_fa_qtile.sh`.

## 57. The 10k budget after the FA work, and what the 200 tok/s target actually requires

Section 27.5.1 measured this profile when the run took 396 s. Two accepted changes since then
moved it, so the budget is re-measured rather than carried forward. Everything below is
`GGML_OP_PROFILE=1`, 8511 tokens, one ubatch, `-t 8 -b 10240 -ub 10240 -n 1`.

### 57.1 The profile

`op-profile: total=296267.5ms barrier=14676.8ms (5.0%)`, prompt eval 296.71 s, 28.68 tok/s.

| op | calls | time | share | vs §27.5.1 |
|---|---|---|---|---|
| `MUL_MAT_ID` | 240 | 68 179.5 ms | **23.0%** | 68.4 s |
| `GATED_DELTA_NET` | 60 | 62 492.9 ms | **21.1%** | 63.0 s |
| `FLASH_ATTN_EXT` | 20 | 59 846.3 ms | **20.2%** | **119.4 s** |
| `MUL_MAT` | 782 | 41 457.2 ms | **14.0%** | 44.4 s |
| `MAP_CUSTOM1` | 80 | 16 095.7 ms | 5.4% | 18.4 s |
| `SSM_CONV` | 60 | 9 457.6 ms | 3.2% | **32.7 s** |
| `CONCAT` | 60 | 7 349.4 ms | 2.5% | 14.2 s |
| `ADD` | 860 | 4 525.1 ms | 1.5% | 10.97 s combined |
| `UNARY` | 340 | 3 542.1 ms | 1.2% | |
| `MUL` | 300 | 3 164.5 ms | 1.1% | |
| `RMS_NORM` | 382 | 2 293.0 ms | 0.8% | |
| `ARGSORT` | 80 | 1 041.8 ms | 0.4% | |
| `GLU` | 160 | 994.6 ms | 0.3% | |
| rest | | < 1 s | < 0.5% | |

The 99 s between 396.1 and 296.3 attributes almost entirely to three items:
`FLASH_ATTN_EXT` -59.6 s (sections 53.2 and 54.4), `SSM_CONV` -23.3 s (sections 29-30), and
`CONCAT` -6.9 s. Everything else moved by less than 3 s, which is the check that the
accounting closes.

Four ops now hold 78% of the run: `MUL_MAT_ID` 68.2, `GATED_DELTA_NET` 62.5,
`FLASH_ATTN_EXT` 59.8, `MUL_MAT` 41.5.

### 57.2 The expert read is at the ceiling and is not overlapped

```
[moe-ssd] prefill #2 unique/l=237 miss=9467 hit=0 pack=40/40 pread_wall=15475ms
          pread_sum=88408ms bytes=15976MiB par=5.71 io=1032MiB/s
          readall=15976MiB runs=726 avg_run=13.0 zerocopy=1%
```

- 15 976 MiB at 1032 MiB/s is the device ceiling measured in section 27.1 (1.05 GB/s), and
  `par=5.71` confirms the reads are already issued in parallel. The bus cannot be asked for
  more.
- `MAP_CUSTOM1` is 16.1 s against `pread_wall` 15.5 s, so the reads are paid **inline**: the
  compute threads block on them at each layer boundary. `pfskip=0 pfhit=0 usedpf=0` says the
  built-in lookahead machinery is not engaged.
- The duty cycle is therefore 15.5 s in 296.3 s, 5%. Hiding it is worth about 15 s, and it is
  free of any numerical risk because it changes only when the read is issued.

This is a different claim from section 27.6, which falsified `posix_fadvise` prefetch. fadvise
is advisory and does not issue the read on a worker thread; `LLAMA_MOE_LOOKAHEAD_PREFETCH`
does. The distinction is testable and section 58 tests it.

### 57.3 What 200 tok/s requires, in arithmetic

The measured engine-eligible GEMM work at this shape:

| op | time | rate | MACs |
|---|---|---|---|
| `MUL_MAT_ID` | 68.18 s | 125.7 GMAC/s (§44) | 8.569 TMAC |
| `MUL_MAT` | 41.46 s | 289 GMAC/s (§41) | 11.98 TMAC |
| `FLASH_ATTN_EXT` | 59.85 s | - | 0.297 TMAC (§27.5.1) |
| total | | | **20.85 TMAC** |

The IME2 peak measured in section 41 is 747 GMAC/s. So all of this GEMM work, at 100% of
engine peak with no stalls, is **27.9 s** - which on its own would be 305 tok/s.

That number is the ceiling, not a plan, because it leaves out everything that is not a GEMM:

| item | time |
|---|---|
| `GATED_DELTA_NET` | 62.5 s |
| `SSM_CONV` | 9.5 s |
| `CONCAT` | 7.3 s |
| elementwise (`ADD`/`UNARY`/`MUL`/`GLU`/`RMS_NORM`) | 14.5 s |
| barrier | 14.7 s |
| expert read | 15.5 s |

Those add to 124 s. GEMMs at engine peak plus this, unchanged, is 152 s, 56 tok/s.

200 tok/s at 10k is 8511 tokens in 42.5 s. Against a 27.9 s GEMM floor that leaves 14.6 s for
the linear-attention ops, the convolutions, the elementwise work, the barriers and the reads
combined. **The target is reachable only if the whole graph runs on the engine at high
utilization, not merely the matrix multiplies.**

The current standing against that bar: 20.85 TMAC in 296.3 s is 70 GMAC/s, **9.4% of the
747 GMAC/s peak**. The gap to 200 tok/s is a factor of 8.7 in effective engine utilization.

### 57.4 Which engine ports exist and which do not

Established from the tree, not assumed:

| op | engine status |
|---|---|
| `MUL_MAT`, Q4_0, dense | **on IME2 already**, `ime2::gemm_kernel_i8i4_hp` at `ime.cpp:276` with the `hp` packer bound
at `ime.cpp:278`, 289 GMAC/s, and it is inside the anchored numerical stream because the reference md5 is produced by this build |
| `MUL_MAT_ID`, MoE | **not on IME2 for prefill**. `ime2_kernels.cpp` has `moe_m2_gemm_kernel_i8i4` / `i8i5`, and `m2` is M = 2, i.e. the decode shape. There is no large-M MoE engine kernel |
| `FLASH_ATTN_EXT` | no engine kernel; the tiled path is RVV `simd_gemm` in f32 (sections 49-56) |
| `GATED_DELTA_NET` | no engine kernel; RVV f32 (section 24) |
| `SSM_CONV` | RVV `ssm_conv_rvv.cpp`, no engine kernel |

Two consequences worth stating plainly.

First, the fact that dense `MUL_MAT` already runs Q4_0 on IME2 and the standard anchor still
reproduces is the important precision evidence: **the IME2 int8 path is inside the reference
stream already**, so a MoE engine kernel is not automatically excluded by the invariant. The
blocker is that no large-M MoE kernel exists, not that the engine is numerically inadmissible.
This is the same conclusion section 25.3 reached from the other direction.

Second, the largest single op, `MUL_MAT_ID` at 68.2 s, is the one with a decode-shaped engine
kernel already written and no prefill-shaped one. Writing that kernel is the highest-value
single item available, and on the numbers above it is worth up to 68.2 - 11.5 = 57 s, which
would take the run to about 239 s, 35.6 tok/s. Real, and still 5.6x from the target.

### 57.5 Where this leaves the objective

Prefill is 28.68 tok/s against a 200 tok/s target, and decode is 2.4-2.8 tok/s against 20.
Both are single-digit percentages of what the hardware's own engine can do. Neither is
reachable by the tuning of the current CPU-side kernels that sections 44-56 have been doing:
those sections have produced -99 s of 396 s, which is real, and it moved prefill from 21.5 to
28.7 tok/s.

The honest statement of the remaining distance is that 200 tok/s needs an engine port of
`MUL_MAT_ID` (large M), `GATED_DELTA_NET`, `FLASH_ATTN_EXT` and `SSM_CONV`, plus overlap of
the expert read. That is the scope. Sections 58 onward are written against it.

## 58. Falsified: the lookahead prefetch cannot hide the prefill expert read

Section 57.2 left 15.5 s of expert read paid inline and 5% of the run idle on the bus. The
tree has a prefetch mechanism and it reports its own state, so this was testable rather than
assumed. It does not apply.

### 58.1 What the mechanism is

`src/llama-moe-slot.cpp:117` documents it in one line:

```
// Next-layer router x current hidden (attn_post_norm). Decode only.
// LLAMA_MOE_LOOKAHEAD_PREFETCH=1.
```

It predicts layer `k+1`'s routing by applying the next layer's router to the current hidden
state, which is the `attn_post_norm` output available before layer `k`'s MoE runs. That
premise holds only for a single token. In prefill, layer `k+1`'s hidden state does not exist
until layer `k`'s MoE output has been added back, so the routing of the next layer is a
genuine serial dependency and cannot be known early. The layer's own routing is known, but
so are all 8511 tokens' rows, and the read cannot be started before the router that produces
it.

### 58.2 The A/B

Two interleaved rounds, 10k, `-ub 10240 -n 1`:

| round | `LOOKAHEAD_PREFETCH` off | on |
|---|---|---|
| 1 | 297.56 s / 28.60 tok/s, `pread_wall` 16 577 ms | 298.51 s / 28.51 tok/s, `pread_wall` 15 960 ms |
| 2 | 299.31 s / 28.44 tok/s, `pread_wall` 16 268 ms | 298.67 s / 28.50 tok/s, `pread_wall` 15 799 ms |
| mean | **298.44 s / 28.52** | **298.59 s / 28.51** |

Neutral to 0.15 s, and `pfhit=0` in all four runs, which is the mechanism declining to arm
rather than arming and missing. `pread_wall` did fall by about 600 ms with the flag set, so the
variable is read and does perturb read scheduling; the stall is simply not at the layer
boundary it would have to hide.

### 58.3 What the 15.5 s actually needs

The read is 237 unique experts per layer, issued in runs (`avg_run=13.0`, `max_run=114`,
`syscalls=12.2%` of an unsorted read, section 28) across 6 IO threads at `par=5.71`. It
finishes in `pread_wall` 15.5 s and `MAP_CUSTOM1` is 16.1 s, so compute starts only after the
batch completes.

Hiding it requires intra-layer pipelining: issue the read for expert `i+1` while the GEMM for
expert `i` runs, and start computing on the first expert rather than the last. That is
independent of the routing dependency, because the expert list for the layer is already known.
It changes only when a read is issued, so it is numerically free, and its value is bounded by
15.5 s (5.2%) - 296.3 s to about 281 s, 30.3 tok/s.

It is worth doing, but it is worth 5%, and the target is a factor of 7. It is recorded here as
the next scheduling item rather than as a route to 200 tok/s.

### 58.4 Where the prefetch knob is genuinely useful

The mechanism is not dead code: it is the decode-side predictor, and decode at `B=1` is exactly
the shape it was written for. Section 55 measured decode at 2.4-2.8 tok/s with `hit=0` on
residency; a working next-layer prediction is one of the few things that could raise that,
because at `M=1` the layer's read is 8 experts, the router is cheap, and the entire step is
latency-bound. So this experiment closes a prefill hypothesis and leaves a decode one open,
which is where the remaining decode work in section 55.6 points anyway.

## 59. Correction to §57, and the exact shape of the MoE four-row prize

§57.4 wrote that the MoE GEMM "is not on IME2" and that the lever was "an engine kernel". That
framing is wrong in a way that matters, because it points the work at the wrong thing. This
section corrects it against the tree and pins down what the four-row prize costs.

### 59.1 There is no matrix engine here; there are RVV dot kernels

§47.3 established this and §57 was written as if it had not: the TCM staging path that feeds
the IME2 matrix engine is unavailable on this machine (`/dev/tcm_sync_mem` does not exist, and
turning the knob off aborts in `ime.cpp:1771`). Every "engine" kernel in this tree is
`vmadotsu.hp` / `vmadotu.hp` - SpacemiT **RVV dot-product** instructions, not a matrix unit.

So the correct model is one RVV kernel family, `gemm_kernel_i8i4_hp`, with two inner variants:

| variant | rows per call | measured rate | source |
|---|---|---|---|
| `hp_m1` | 1 | 18.1 GMAC/s/core | §47.1 |
| `hp_m4` | 4 | 47.0 GMAC/s/core | §47.2 |

and the dispatcher picks between them on `count_m` alone (`ime2_kernels.cpp:5620`):

```c
if (count_m >= 4) { gemm_kernel_i8i4_hp_m4(...); return 4; }
else              { gemm_kernel_i8i4_hp_m1(...); return 1; }
```

### 59.2 Why MoE gets m1 and dense gets m4

Dense `MUL_MAT` loops with `rows_remaining` and passes a batch (`ime.cpp:423`, `:473`, `:530`),
so `count_m >= 4` and it lands on `hp_m4`. That is why `MUL_MAT` measures 289 GMAC/s.

`forward_mul_mat_id` passes a literal `1` at both call sites that reach it for prefill
(`ime.cpp:874` and `:921`):

```c
gemm_kernel(b_blk_len, quant_a_tile_buffer, src0_cur, b_col_zp,
            (float *) ((char *) dst->data + (row_mapping_0.i1 * nb1 + row_mapping_0.i2 * nb2))
                + src0_cur_start,
            1, src0_cur_end - src0_cur_start, b_k_blks, ne01);
```

So every token-expert pair is one `hp_m1` call, which is exactly the 125.7 GMAC/s the op
measures against 18.1 x 8 = 145 GMAC/s of kernel rate. The gap between `MUL_MAT_ID` and
`MUL_MAT` is not engine-versus-CPU and not MoE-versus-dense: **it is the row count handed to the
same kernel.**

The decode-shaped fast path is separate and is not the issue: it is gated on
`valid_act_count_t == n_as` (`ime.cpp:727`), i.e. one row per expert, which prefill never
satisfies (8511 tokens over 237 experts is about 287 rows each).

### 59.3 Why the four-row kernel cannot simply be reused

`scripts/hp_bench.py` measured `hp_m4` at 47.0 GMAC/s on the same shapes, and §45.4 measured
what happens when it is wired to MoE: both anchors move (`4b6322cc`, `99c5e90b`).

The packer is why. `quantize_a_4row_i8_hp` (`rvv_kernels.cpp:2100`) computes, per K32 subblock:

```c
v_max_abs = vfmax(vfmax(|a0|, |a1|), vfmax(|a2|, |a3|));   // max over all four rows
scale_temp[kk] = max_abs_a / 127;                           // one shared scale
...
scale_avg /= subblk_count;
scale_avg_ptr[0] = (fp16) scale_avg;                        // one tail slot, an average
```

while `quantize_a_row_i8_hp`, which m1 uses, takes each row's own max for its subblock scale
and each row's own superblock scale. Three distinct arithmetic differences follow:

1. the per-subblock scale is a max over four rows instead of the row's own max;
2. the integer payload is divided by that shared scale instead of the row's own;
3. the superblock scale in the tail is the mean of eight subblock scales instead of the row's
   own, and only one of the four tail slots is written.

Any one of those alone moves the reference stream, which is what §45.4 saw.

### 59.4 What a bit-exact four-row MoE kernel actually requires

The layout is already capable of it. `hp_m4`'s own K32 subblock comment
(`ime2_kernels.cpp:3409`, `:3413`) is:

```
each K32 subblock is 136B:
    8B   = 4 x fp16 row scales      <- four distinct slots exist
    128B = 4 x int8[32] row payloads
trailer 72B:
    4 rows x fp16[8] a_sum values
    4 rows x fp16 scale_avg tail    <- four slots exist here too
```

So the storage has a per-row slot at both places, and the packer fills both with shared values.
Three changes, all in the packer plus the kernel's scale read, close the gap:

1. `quantize_a_4row_i8_hp`: per-row max per K32 subblock, writing four distinct fp16 scales
   into the 8 bytes instead of broadcasting one. This makes the payload identical to what
   `quantize_a_row_i8_hp` produces for each row.
2. same function: write each row's own superblock scale into its own one of the four tail
   slots, replacing the single `scale_avg`.
3. `hp_m4`: read the scale for row `r` from slot `r` rather than broadcasting slot 0.

With those in place the kernel performs, per row, the same instruction sequence on the same
operand values that `hp_m1` performs alone - four independent accumulator chains sharing the B
loads. That is a register-scheduling change, not an arithmetic change, so it is bit-exact by
construction rather than by tolerance, and it does not need §43.2's protection.

The prize stays what §47.2 measured: 18.1 -> 47.0 GMAC/s per core is 2.6x, and on 68.2 s of
`MUL_MAT_ID` that is **68.2 -> 26 s, 42 s off prefill**, taking 296.3 s to about 254 s and
28.68 to 33.5 tok/s.

### 59.5 Standing, stated without rounding

Prefill 28.68 tok/s against 200, decode 2.4-2.8 against 20. Everything §44-§56 produced sums to
396.1 -> 296.3 s. The remaining arithmetic from §57.3 is unchanged and unmoved by this
correction: the GEMM floor at kernel rate is 20.85 TMAC at 47 GMAC/s per core x 8 cores =
376 GMAC/s, or 55 s. But that floor already assumes m4 everywhere, and `MUL_MAT` (11.98 TMAC)
does run m4 today. The part that does not is `MUL_MAT_ID`: 8.569 TMAC at the m1 aggregate
18.1 x 8 = 145 GMAC/s is 59 s of kernel time (68.2 s measured, the difference being the op's
own overhead), and at 47 x 8 = 376 GMAC/s it is 23 s. **The row count is worth 42-45 s on
`MUL_MAT_ID` alone**, which is why §59.4 is the next work item rather than one more tuning
pass. It does not reach 200 tok/s on its own: 296.3 - 43 is 253 s, 33.6 tok/s.

## 60. A per-row-scale four-row packer, proven byte-identical to four single-row packs

§59.4 specified three changes. The first two are in the packer and they are done and verified;
this section records the proof and argues why the third was split off.

### 60.1 The change

`quantize_a_4row_i8_hp_perrow` (`scripts/hp_4row_perrow.py`) is a new packer that differs from
`quantize_a_4row_i8_hp` in exactly the two places §59.3 named, and in nothing else:

| | shared-scale (existing) | per-row (new) |
|---|---|---|
| K32 subblock scale | `max(|a0|,|a1|,|a2|,|a3|)/127` | `max(|a_r|)/127` per row |
| subblock scale slot | writes `[0]` only | writes `[r]` for r in 0..3 |
| superblock scale | one mean of 8 subblock scales | per-row mean, into tail slot `[r]` |

Everything downstream of those - `rep_scale_a`, the `vfncvt` to int8, the `a_sum` formula
`(fp16)(-sum) * (fp16)8`, the payload store - is character-for-character the single-row code.

The existing shared-scale packer is **not** modified, so the dense `MUL_MAT` path keeps the
numerics the reference stream was produced with. This matters: changing that packer would have
moved the anchors for a path that has nothing to do with MoE.

### 60.2 The proof

`SPACEMIT_HP_4ROW_CHECK=1` packs four synthetic rows (`sin(i*0.37) * (1 + 0.25*row)`, so each
row has a different max and a shared scale cannot pass) through both packers - the new
four-row one and four separate `quantize_a_row_i8_hp` calls - over three K256 superblocks, and
compares every field:

```
[hp-4row] perrow check: scales_bad=0 payload_bad=0 asum_bad=0 avg_bad=0 (OK)
```

That is 3 superblocks x 4 rows x 8 subblocks of subblock scales, 96 payloads of 32 bytes, 96
`a_sum` values and 12 superblock scales, all identical. The first run of this check reported
`asum_bad=72`, which was the check's own offset arithmetic - a row's `a_sum` stride is 8 fp16 =
16 bytes, and the comparison used 8 - not the packer; with the offset corrected all four
counters are zero.

The check runs from the kernel entry rather than a static initialiser for the reason
`hp_bench.py` documents: the SpacemiT dot instructions are only legal on the cores this backend
binds, and a static initialiser runs elsewhere.

### 60.3 The change is inert, confirmed

New functions plus an env-gated hook, so the model must produce the same tokens:

```
538a01ea67932df3700293ec90255be0   standard prompt, -n 60
```

### 60.4 What is left

The packer alone buys nothing, because MoE currently calls the kernel with `count_m = 1` and
therefore never reads the four-row layout. The remaining work is the third change §59.4 named
plus the call site:

1. `hp_m4` must read the scale for row `r` from slot `r` instead of slot 0. Unverified so far:
   the packer now writes four distinct values, but nothing has yet read them back.
2. `forward_mul_mat_id`'s prefill path (`ime.cpp:874`, `:921`) must gather four rows of one
   expert, call with `count_m = 4` into a contiguous scratch C, and scatter four rows out,
   because the destination rows for consecutive tokens sit `nb2` apart and cannot be written
   with a single `ldc` stride.

Only when both land does the 2.6x apply, and only then does the anchor test become meaningful:
the expected outcome is that it *still* holds, because each row's arithmetic is unchanged.

Patch regenerated from the board tree: 18 files, 1988 lines (was 16 files - `ime2_kernels.cpp`
and `rvv_kernels.h` are newly touched).

## 60.5 Falsified: `hp_m4` cannot be reused for MoE by fixing the call site

§60.4 listed "make `hp_m4` read row `r`'s scale from slot `r`" as the first remaining step, and
the asm evidence for that was only `flh fa0, 0(t6)` / `flh fa1, 64(t2)`: both read offset 0. An
offset read is not by itself proof that rows 1-3 are wrong, so this was measured.

**The measurement.** `scripts/hp_4row_gemm_check.py` installs a check that, on the first call to
`gemm_kernel_i8i4_hp`, packs four real rows with `quantize_a_4row_i8_hp_perrow`, runs one
`count_m = 4` call, and compares against four `count_m = 1` calls on the same rows and the same
B tile. The packer was already proven byte-identical to four single-row packs (§60.3), so any
output difference belongs to the kernel. Two amplitude sets:

| rows' amplitudes | bad outputs (of 64, per row) | `got/ref` at output 0 | max rel err per row |
|---|---|---|---|
| 1, 1, 1, 1 (scales nearly equal) | [0, 64, 64, 64] | [1, 0.987, 1.006, 0.993] | [0, 0.35, 3.6, 1.73] |
| 1, 16, 256, 4096 | [0, 64, 64, 64] | [1, 0.0617, 0.00393, 0.000242] | [0, 0.959, 0.997, 1] |

Row 0 is bit-exact in both. In the second row group the value ratio lands on the amplitude ratio
itself, `1 : 1/16 : 1/256 : 1/4096` to three digits, which is what a kernel applying row 0's
scale to every row produces. The first row group has all four scales nearly equal, so the ratios
sit at 1 and only the residual 0.35 / 3.6 / 1.73 relative differences remain — those come from
the packer writing four slightly different subblock scales that the kernel then ignores.

**Why this is more than an offset.** The inner loop derives the second row group's scale rather
than loading it:

```
fmul.h fa2, fa0, 16.0          // fa2 = fa0 * 16
vfmul.vf v16, v12, fa0         // row 0 combined scale
vfmul.vf v17, v12, fa2         // second group combined scale
vpack.vv v0, v17, v16, 3       // the only scale operand the dot reads
```

One `vpack` feeds the `vmadotsu.hp` / `vmadotu.hp` scale operand, and those eight instructions
select it with immediates 0-7. Four independent rows therefore need four combined scale vectors
and a wider or differently packed scale operand, and the zp-correction path (`vfmul.vf v12, v10,
ft1` onwards) folds all four rows through the single `v10 = zp * v16`. That is a rewrite of the
inner loop, not a change to which offset is loaded. The ×16 derivation is the kernel stating its
assumption outright.

**Consequence for the 2.6x.** The prize is unchanged and still real: `hp_bench` measures m1 at
18.1 GMAC/s on one row of work and m4 at 47.0 GMAC/s on four rows of the same work, so the same
MAC count costs `4/18.1 = 0.221` against `1/47.0 = 0.0213` time units, a 2.6x ratio (`MUL_MAT_ID`
68.2 s → ~26 s, 10k prefill 296 s → ~254 s, 28.7 → 33.6 tok/s). It now costs an asm rewrite, with
the `vmadotsu.hp` scale-operand encoding as the open unknown. §60.4's step 1 was mispriced.

### 60.5.1 Harness faults found while measuring this

Three faults, each of which hid the result behind a silent early exit rather than an error:

1. **Re-entry.** The check calls `gemm_kernel_i8i4_hp`, which is the function the hook sits in,
   so the check recursed into itself and overflowed the stack (SIGSEGV 139). A `thread_local`
   flag plus an `exchange` claim on a `static atomic` fixes it.
2. **Exit in the hook.** With `exit(0)` in the hook rather than at the end of the check, the
   nested call returned from the check and then exited the process before the first call had
   finished. The process ended with status 0 and printed nothing, which reads as "the hook never
   fired".
3. **Multi-thread exit.** The hook fires on every worker, and any of them would call `exit(0)`
   while another was mid-check. `claimed.exchange(1)` makes exactly one thread run it.

`scripts/hp_4row_exit_fix.py`, `hp_4row_single_thread.py`, `hp_4row_milestones.py` and
`hp_4row_scale_probe.py` are the successive patches that isolated these; all four now no-op
against the reverted tree, and the tree carries only the §60 packer plus its self-check hook.

### 60.5.2 The four-row layout shares one scale by definition, not by accident

The reference implementation the asm is written against settles what the layout means. In
`gemm_kernel_i8i4_hp_mrow_ref<MB_ROWS, NB_COLS>` (`ime2_kernels.cpp:325`) the payload and the
`a_sum` trailer are both per-row, but the two scales are not:

```c
_Float16 * a_sum_row       = (_Float16 *) (a_data + a_subblk_stride * k_subblks_per_superblk);
_Float16 * a_scale_avg_row = (_Float16 *) (a_data + a_nrow_block_stride - sizeof(_Float16) * MB_ROWS);
_Float16   scale_factor    = a_scale_avg_row[0];                       // slot 0 only
...
const _Float16   a_scale   = a_scale_row[0];                          // slot 0 only
...
const _Float16 a_sum = a_sum_row[mi * k_subblks_per_superblk + ksi];   // per row
```

So `a_subblk[mi * 32 + ...]` and `a_sum_row[mi * 8 + ksi]` are per row while both scales are
group-level. The asm's `0(t6)` / `64(t2)` are not an oversight; they are the layout. That reframes
§60.4 step 1 from "which offset to load" to "define a second layout and a second kernel", and it
also explains why the dense path is bit-exact with the same 4-row machinery: dense ops were only
ever exercised with a shared per-group scale.

It follows that per-row MoE `m4` has to be a new pair (reference + asm) whose fp16 accumulation
order reproduces `m1`'s per-row arithmetic, and that the two existing `m1`-and-`m4` conventions
cannot be unified by a call-site change. The 2.6x is available; this is the actual price.

## 61. DSpark measured at last, and why speculative decoding loses here

The harness problem from §55 is now solved, and it had a definite cause worth recording because
it silently invalidated every earlier speculative number.

**Why `llama-cli` spun.** `tools/cli/cli.cpp:360` handles `--no-conversation` by printing
`--no-conversation is not supported by llama-cli / please use llama-completion instead` and then
*falling through* into the chat loop. The `-p` prompt is consumed by the first iteration, so from
the second iteration `params.prompt` is empty, `-n` is exhausted, nothing is generated, and the
loop prints `> ` as fast as it can. That is the 150-500 MB log. Feeding `/exit` on stdin does not
fix it because linenoise needs a real terminal; a pty plus `/exit` does. `scripts/spec_sweep.sh`
now does that and the runs exit in ~20 s with a clean log.

**Baseline versus DSpark**, same binary, same prompt, `-n 32`, temperature 0:

| arm | n-max | ms/token | tok/s |
|---|---|---|---|
| no draft | - | 303 | 3.3 |
| draft | 2 | 588 | 1.7 |
| draft | 4 | 667 | 1.5 |
| draft | 8 | 1111 | 0.9 |

Monotonically worse as n-max grows, which is the signature of drafts not being accepted.

**The batch sequence says why directly.** Every arm's `[moe-ssd] prefill` lines after the prompt
read:

```
no draft : [2, 2, 13, 4]
n-max  2 : [2, 2, 13, 4] then [3, 2, 3, 2]
n-max  4 : [2, 2, 13, 4] then [5, 2, 5, 2]
n-max  8 : [2, 2, 13, 4] then [9, 2, 9, 2]
```

A verification batch of `K+1` tokens followed by a batch of 2, repeated, means each draft round of
`K` tokens yields **one** accepted token. So the cost is `K+1` tokens of expert traffic and
compute for 1 token of output. At K=8 that is the measured 0.9 tok/s.

**The one thing speculation genuinely buys, which the same logs show.** Expert bytes do not scale
linearly with batch size, because tokens in a batch share experts. From `scripts/spec_io.py`:

| batch | tokens | unique/layer | MiB | MiB/token |
|---|---|---|---|---|
| 2 | 2 | 13 | 859 | 430 |
| 13 | 13 | 50 | 3346 | 257 |
| 2 | 2 | 12 | 837 | 418 |
| 5 | 5 | 24 | 1586 | 317 |

A 13-token batch costs 257 MiB/token against a 1-token batch's 541 MiB/token, so batching of that
width would roughly halve decode traffic *if the drafts were accepted*. The mechanism is real; the
draft model simply does not predict this target. Making speculation pay therefore needs a draft
with genuine acceptance on this model, not more tuning of n-max.

## 62. Corrected: decode is not weight-streaming bound, it is barrier and DRAM bound

§55 concluded that decode was bound by streaming 540 MiB of experts per token off NVMe at 1.05
GB/s, which caps it near 2 tok/s. The per-batch I/O figures contradict that: the same runs report
4.3-9.3 GB/s of expert reads, well above the device ceiling, so those bytes are arriving from the
page cache, not the SSD. 17 GB of experts against 16 GB of RAM does not fit, but 12.8 GB of it is
resident, and the token's 8-experts-per-layer slice hits it.

So the I/O is not the wall. The op profile is (`GGML_OP_PROFILE=1`, bank 384, no decode window,
`-n 24`, eval 471.71 ms/token):

| op | total ms | share | per token |
|---|---|---|---|
| (barrier) | 3911.0 | 33.5% | 170 ms |
| MAP_CUSTOM1 | 2834.2 | 24.3% | 123 ms |
| MUL_MAT | 2019.4 | 17.3% | 88 ms |
| MUL_MAT_ID | 1680.9 | 14.4% | 73 ms |
| GATED_DELTA_NET | 451.3 | 3.9% | 20 ms |
| CONCAT | 165.1 | 1.4% | 7 ms |
| everything else | ~440 | 3.8% | ~19 ms |

`MAP_CUSTOM1` is the expert install. Its 2834 ms over 23 steps matches the 101-110 ms of
`pread_wall` in the per-batch lines, at 540 MiB / 107 ms = 5.0 GB/s. The dense `MUL_MAT` at 88
ms/token is the ~1.5 GB core model read at ~17 GB/s, i.e. already at DRAM speed.

Two consequences, both changing what the next lever should be:

1. **A third of decode is barrier time.** 3911 ms of the 11681 ms profile. Some of it is workers
   waiting on the expert install, but 170 ms/token of pure synchronisation for ~40 MoE layers is
   far above what a barrier should cost, so it is a candidate in its own right.
2. **The install runs at half of DRAM speed and no thread count fixes it.** Sweeping
   `LLAMA_MOE_IO_THREADS` over 3 / 6 / 9 leaves `pread_wall` at 109 / 101 / 101 ms and `par` at
   1.7 / 2.2 / 2.2. Parallelism saturates near 2 with 320 independent 1.69 MB reads in flight, so
   the limit is in how the reads are issued, not how many threads exist. Against 20.4 GB/s of
   aggregate DRAM the 5.0 GB/s install is 4x below where it could be, worth ~86 ms/token.

## 63. The decode window is worth 45%, and the slot bank is worth almost nothing

`LLAMA_MOE_DECODE_WINDOW` changes residency; the bank size only decides how much RAM the bank
takes away from the page cache that is already caching the experts. Both were swept on 23-token
decodes:

| bank | window | ms/token | tok/s | misses | pread sum |
|---|---|---|---|---|---|
| 1280 | 32 | 343.6 | 2.91 | 4268 | 8408 |
| 1280 | 16 | 360.7 | 2.77 | 5298 | 7379 |
| 768 | 32 | **325.8** | **3.07** | 4268 | 6569 |
| 768 | 16 | 353.8 | 2.83 | 5298 | 6150 |
| 384 | 32 | 336.5 | 2.97 | 4268 | 6928 |
| 384 | 16 | 338.2 | 2.96 | 5298 | 5590 |
| 384 | none | 471.7 | 2.12 | all | - |

The miss counts are identical at bank 384, 768 and 1280 for a given window, so hit rate is set by
the window alone (32 slots per layer is a 4-token horizon against 8 experts per layer) and the
bank size only moves pread time by taking RAM away from the page cache. Bank 768 is the best of
the three; larger is worse.

The real step is window off to window 32: 471.7 to 325.8 ms/token, 2.12 to 3.07 tok/s, i.e. 45%.
That number is only visible when the no-window profile run is put beside the sweep, which is why
§55's bank/window discussion underestimated it. §55.6 already verified bit-exactness for these
window settings, so this 45% is numerically free.

Caveat recorded deliberately: total decode time on this board swings 320-523 ms between runs of
identical work (see §42 on drift), while `pread_wall` and `par` stay within 1%. Only adjacent,
repeated A/B comparisons carry meaning here; the thread-count sweep above is the example of a
column that must not be read as an effect.

## 64. Decode wants four compute threads, not eight: the pool is oversubscribed

The barrier number in §62 pointed at load imbalance, but the bigger effect turned out to be one
level up: the compute and io thread pools are counted separately and both run on the same eight
A100 harts that `cpu_mask=ff00` binds, so `-t 8` with `LLAMA_MOE_IO_THREADS=6` puts fourteen
runnable threads on eight harts.

Three interleaved rounds, window 32, bank 768, identical prompt and `-n 16`:

| round | `-t 8` | `-t 4` | `-t 6` |
|---|---|---|---|
| 1 | 316.83 | 260.30 | 264.55 |
| 2 | 367.29 | 257.81 | 265.96 |
| 3 | 359.35 | 258.85 | 273.81 |
| **mean** | **347.8** | **259.0** | **268.1** |

No arm overlaps another across rounds, so this is an effect and not the drift that §42 warns
about. `-t 4` is 3.86 tok/s against `-t 8`'s 2.87, a 26% gain from removing contention rather
than adding work.

Then the same treatment for the io pool at `-t 4`:

| round | io=2 | io=4 | io=6 |
|---|---|---|---|
| 1 | 312.42 | 254.63 | 257.71 |
| 2 | 309.41 | 254.58 | 258.07 |
| 3 | 305.29 | 256.67 | 266.72 |
| **mean** | **309.0** | **255.3** | **260.8** |

io=2 is clearly starved (309 ms) while io=4 and io=6 are within 2%, so four io threads are enough
once compute is down to four. The best decode configuration measured so far is therefore

```
-t 4  LLAMA_MOE_IO_THREADS=4  --moe-slot-bank 768  LLAMA_MOE_DECODE_WINDOW=32
```

at **255.3 ms/token = 3.92 tok/s**, and the anchor at that configuration is
`538a01ea67932df3700293ec90255be0`, unchanged. Thread count was the one knob in this whole
investigation that could plausibly have moved the reference stream, so this was checked rather
than assumed.

### 64.1 What decode looks like now

| configuration | ms/token | tok/s |
|---|---|---|
| bank 384, no window, t=8 (the §62 profile config) | 471.7 | 2.12 |
| bank 768, window 32, t=8 | 347.8 | 2.87 |
| bank 768, window 32, t=4, io=4 | **255.3** | **3.92** |

So decode has moved 2.12 → 3.92 tok/s, a 1.85x, from two knobs that cost nothing numerically: the
decode window (residency) and the thread split (contention). Against the 20 tok/s target that
still leaves a factor of 5.1, and the remaining budget is compute and install, not scheduling:

- the install is 5.0 GB/s against 20.4 GB/s of DRAM, and thread count provably does not move it
  (§62), so it needs a different issue strategy, not more workers;
- barrier time is thread 0 waiting for the slowest worker, so the 1.50x imbalance (§62) is still
  on the table and 1.5x is most of the way to the remaining gap;
- `MUL_MAT` is already at DRAM speed and cannot be improved without reading fewer bytes.

Reproducing the win needs no code: it is two flags. Reproducing the remaining 5.1x does.

### 64.2 Splitting the pools: decode at 4, prefill at 8

`-t` and `-tb` are separate, so the decode win does not have to cost prefill anything. Measured
with `-t 4 -tb 8`, `LLAMA_MOE_IO_THREADS=4`, bank 768, and the log confirming the split took
effect (`n_threads = 4 (n_threads_batch = 8)`):

| run | wall | prompt eval | tok/s |
|---|---|---|---|
| 10k prefill, `-t 4 -tb 8`, io 4 | 316 s | 303.18 s | **28.07** |
| §57 baseline, `-t 8`, io 6 | - | 296.27 s | 28.7 |

So the whole thread-split change costs 2.3% of prefill (inside this board's drift, and it is the
direction that loses) while paying 26% on decode. That is the right trade.

The 2.3% is also explicable rather than mysterious: prefill was measured here with `io_threads=4`
where §57 used 6, and prefill issues 228-239 unique expert reads per layer against decode's 8, so
it has more use for io workers than decode does. Decode's io=4 versus io=6 difference is 2%
(255.3 vs 260.8 ms), so if prefill turns out to care, `LLAMA_MOE_IO_THREADS=6` is the safe
setting and costs almost nothing on decode.

**All three anchors at the new configuration:**

```
standard  -p "The capital of France is" -n 60   -> 538a01ea67932df3700293ec90255be0
masked    435-word /tmp/p512.txt -ub 1024 -n 32 -> 9df75ffe92613a3f028587a53f6e69da
10k       /tmp/p10k.txt -ub 10240 -n 32         -> 35abb48ddafd70f4e11bf3b063dbd7ba
```

All three are the reference streams, so every gain in §62-64 is numerically free. Standing state:

| | now | target | gap |
|---|---|---|---|
| decode | 3.92 tok/s (255.3 ms/token) | 20 tok/s | 5.1x |
| 10k prefill | 28.07 tok/s (303.2 s) | 200 tok/s | 7.1x |

### 64.3 Where the remaining 5.1x has to come from

Both gaps now point at the same place, and it is not scheduling. From §62's profile, per decode
token: install 123 ms at 5.0 GB/s, dense `MUL_MAT` 88 ms already at DRAM speed, `MUL_MAT_ID` 73
ms, barrier 170 ms of which the excess over a balanced run is 1.50x. Three items, in order of
what the measurements support:

1. **The 1.50x imbalance.** Thread 0 waits 3911 ms of 11681 ms. `-t 4` cut into it but the run
   has not been re-profiled, so the current imbalance is unmeasured. This is the cheapest next
   measurement and the largest single factor.
2. **The install at 5.0 GB/s.** Thread count provably does not move it (§62), so it needs the
   reads issued differently - the leading candidate is overlapping layer L+1's fetch with layer
   L's GEMM, which is numerically free.
3. **`MUL_MAT_ID` at 73 ms.** This is where the four-row kernel is worth 2.6x, and §60.5.2
   established the price: a new reference + asm pair, because the existing layout shares one
   scale across each group of four rows by definition.

## 65. The install is exactly the pread, and the slot bank trades cache hits for device misses

The three sub-timers `readids_ns`, `install_ns` and `writeids_ns` existed in
`llama-moe-slot.cpp` to locate an accounting anomaly but were never printed, so the only figure
available was their sum, `pmgmt`. Printing them (`scripts/moe_subtimers.py`) resolves what the
install path actually spends:

```
decode #7: pread_wall=129ms bytes=111MiB io=864MiB/s pmgmt=136.4ms rids=0.3ms inst=128.9ms wids=0.1ms
decode #8: pread_wall=217ms bytes=265MiB io=1219MiB/s pmgmt=220.9ms rids=0.3ms inst=217.4ms wids=0.1ms
```

`rids` and `wids` are noise; `inst` equals `pread_wall` to within 1%. So the whole install path is
the file read, with no meaningful bookkeeping overhead. That kills the idea that there is
per-layer accounting to delete.

**Then the surprising part.** Compare the two profiles per token:

| configuration | bytes read | achieved rate | install time |
|---|---|---|---|
| bank 384, no window | 540 MiB | 5.0 GB/s | ~123 ms |
| bank 768, window 32 | 111 MiB | 0.86 GB/s | ~129 ms |

The window cuts the bytes by 4.9x and the achieved bandwidth by 5.8x, so the install costs the same
~125 ms either way. The mechanism is that the window's hits are the experts that were **already**
going to be page-cache hits; the misses it produces are scattered single-expert NVMe reads at
0.86 GB/s, close to the 1.05 GB/s device ceiling that §31 measured. Residency in the slot bank
does not add cache, it moves traffic from the page cache to the device.

So the 45% recorded in §63 is not really a window effect. Profiling both configurations with the
warmup excluded (`--no-warmup`, which the earlier profiles did not use - the startup empty run was
being divided by the decode step count and inflating whichever op it touched) gives:

| op | no window, t=8 | window 32, t=4 | change |
|---|---|---|---|
| (barrier) | 3911.0 | 153.8 | **-96%** |
| MAP_CUSTOM1 (install) | 2834.2 | 5553.8 total, ~125 ms/token | flat |
| MUL_MAT_ID | 1680.9 | 781.9 | -53% |
| MUL_MAT | 2019.4 | 1468.1 | -27% |
| GATED_DELTA_NET | 451.3 | 675.4 | - |

The install is flat; barrier, `MUL_MAT_ID` and `MUL_MAT` all fall. The win came almost entirely
from `-t 4`, with the window's contribution being a wash on the install and a real gain on the GEMM
side because resident experts skip the per-slot quantisation work.

### 65.1 What decode cost now is

Clean per-token budget at the winning configuration (263.94 ms/token, 3.79 tok/s, `--no-warmup`):

| item | per token | share |
|---|---|---|
| expert install (= pread) | ~125 ms | 47% |
| MUL_MAT (dense) | 59 ms | 22% |
| MUL_MAT_ID (MoE GEMM) | 31 ms | 12% |
| GATED_DELTA_NET | 27 ms | 10% |
| CONCAT | 13 ms | 5% |
| barrier | 6 ms | 2% |
| everything else | ~3 ms | 1% |

(The shares are from a run whose op total also covers the prompt pass, so treat these as
proportions within decode rather than an exact sum.)

The install at 0.86 GB/s against a 1.05 GB/s device ceiling has almost no room left. Since the
bytes come from misses and the miss count is set by the window, and the window is capped at 32 per
layer by the `kMoeSlotBankRamBaseline = 32` throw in `llama-model.cpp:1252`, the only way to cut
install traffic further is to raise that cap and accept a smaller page cache. Whether that pays is
an open question: 96 slots per layer would be 3840 slots = 6.4 GB resident against 16 GB of RAM,
which is a real trade against the 12.8 GB the page cache currently holds. That is the next
experiment, and it needs the cap lifted first, so it is a code change rather than a flag.

## 66. Falsified: a longer decode window does not cut misses, it saturates at 32

`llama-model.cpp:1252` capped the shared slot bank at 32 slots per layer, which is what held the
decode window to a four-token horizon against 8 experts per layer. Since §65 showed the install is
half of decode and its bytes are exactly the misses, the obvious question was whether lifting that
cap pays. `scripts/moe_bank_cap.py` turns the cap into `LLAMA_MOE_SLOT_BANK_CAP` (default 32, so
existing behaviour is unchanged) and the window was swept past it:

| round | window | bank | slots resident | ms/token | miss | hit | bytes |
|---|---|---|---|---|---|---|---|
| 1 | 32 | 1280 | 2.1 GB | 334.45 | 157 | 163 | 265 MiB |
| 1 | 64 | 2560 | 4.3 GB | 336.12 | 156 | 164 | 263 MiB |
| 1 | 96 | 3840 | 6.4 GB | 337.66 | 156 | 164 | 263 MiB |
| 2 | 32 | 1280 | 2.1 GB | 303.23 | 157 | 163 | 265 MiB |
| 2 | 64 | 2560 | 4.3 GB | 314.34 | 156 | 164 | 263 MiB |
| 2 | 96 | 3840 | 6.4 GB | 323.99 | 156 | 164 | 263 MiB |

The miss count is 157 at window 32 and 156 at window 64 and 96 - one expert out of 320. Tripling
the resident slots buys a single touch and costs 1-7% in time. So the per-layer working set over a
short horizon saturates at ~32 slots, and the earlier §55 result that 16 -> 32 halved misses was the
last part of the curve that had anything on it.

This is decisive for decode strategy: **roughly half of all expert touches (157 of 320) are cold on
every single token, no matter how much RAM the bank is given.** With 256 experts per layer and 8
used per token, consecutive tokens do not revisit the same experts often enough. Caching cannot fix
decode on this model; the install's ~125 ms/token is structural.

It also means the `kMoeSlotBankRamBaseline = 32` cap was never the constraint it looked like. The
lever it was hiding does not exist. The change is kept because the env var makes the question
cheap to re-ask, but the default stays 32.

## 67. The prefetch half of the lookahead path is off by default (corrected)

The counters on a window-32 decode step, with the sub-timers from §65 in place:

```
pmgmt=199.7ms rids=0.3ms inst=198.6ms wids=0.1ms
pfskip=0 pfwait=0/0.0ms pfread=0 pfpub=0 pfhit=0 pfpredict=0
pevsave=39 pevforced=0 pfcached=0 usedpf=0
```

`pevsave=39` means the predictor is working: 39 per-token evictions were avoided by keeping
predicted experts resident. But every prefetch counter is zero, including `pfpredict`, which counts
arms that were asked to predict without reading.

That zero is the diagnosis, and it corrects the first reading of this result. `arm()`
(`llama-moe-slot.cpp:352`) returns at its first guard when `enabled` is false, and `enabled` is set
only from `LLAMA_MOE_LOOKAHEAD_PREFETCH` (`:186`), which is unset by default. So the prefetch is
not broken or unwired - it is switched off, and `pfpredict=0` rather than `pfpredict>0` is what
proves it never even got as far as the predict-only path. The predictor portion works regardless
because `impl::process` stores the prediction for eviction use independently of the prefetch flag,
which is why `pevsave` moves while nothing else does.

That gap is the single largest remaining decode lever, because it is what would overlap the install
with compute, and the flag is the whole cost of testing it. Per token the two are nearly equal - install ~125 ms, everything else ~139 ms - so
overlapping them turns 264 ms/token into max(125, 139) = 139 ms/token, i.e. 3.79 -> 7.2 tok/s, a
1.9x, and it is numerically free because prefetching changes no arithmetic. Strictly, cross-layer
overlap needs the prediction to be right, which is why `pevsave` being nonzero matters: the
predictor produces usable lists. The read side just has to be switched on and measured for
`pfhit` before claiming anything.

## 68. Lookahead prefetch on: -13% decode, and the `hits=0` report is a counter gap

§67 left one flag between the measurement and the claim. Setting it
(`LLAMA_MOE_LOOKAHEAD_PREFETCH=1`, depth 8, everything else at the winning configuration) over
two interleaved rounds against prefetch off:

| round | off | depth 8 | depth 4 |
|---|---|---|---|
| 1 | 286.27 | 262.82 | 271.89 |
| 2 | 303.87 | 251.89 | 266.43 |
| **mean** | **295.1** | **257.4** | 269.2 |

Depth 8 is 13% better than off (and is `n_expert_used`, so it reads exactly the next layer's
predicted set); depth 4 is worth about half of that. Install time falls accordingly, from 215-221
ms to 137 ms per token.

**The report line says otherwise, and the report line is wrong.**
`lookahead-prefetch: armed=382 hits=0 (0.0% of predictions)` would suggest nothing landed.
`n_hits` is incremented only on the non-window path (`llama-moe-slot.cpp:2505`, inside
`if (lookahead_step && !window_mode)`). In window mode the worker publishes straight into the
target layer's window, so the main path finds the expert through `expert_to_slot` and counts it as
an ordinary hit - which is why `pfpub` (worker output) is the counter that means anything here.

Measured from the per-step fields instead, prefetch-off against depth 8:

| | ms/token | miss/step | hit/step | hit share | pfpub |
|---|---|---|---|---|---|
| off | 303.87 | 107.1 | 212.9 | 66.5% | 0 |
| depth 8 | 251.89 | 66.0 | 254.0 | **79.4%** | 597 |
| depth 4 | 266.43 | 80.4 | 239.6 | 74.9% | 349 |

So the prefetch does land and does get used: the hit share moves from 66.5% to 79.4% and 597 experts
are published into windows over 15 steps. The work that went into it is real; only its self-report
was blind in the mode that actually runs.

**Anchors hold.** The standard and masked anchors are unchanged
(`538a01ea67932df3700293ec90255be0`, `9df75ffe92613a3f028587a53f6e69da`). That is worth checking
rather than assuming: a prefetched expert can take a slot the main path would otherwise have picked,
and if any kernel's summation order depended on slot index the token stream would move. It does not.

Standing decode state, all flags and no code:

```
-t 4  LLAMA_MOE_IO_THREADS=4  --moe-slot-bank 768
LLAMA_MOE_DECODE_WINDOW=32  LLAMA_MOE_LOOKAHEAD_PREFETCH=1
LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=8
```

| move | ms/token | tok/s |
|---|---|---|
| §62 starting point | 471.7 | 2.12 |
| + `-t 4`, io 4 (§64) | 263.9 | 3.79 |
| + lookahead prefetch depth 8 (§68) | ~257 | ~3.9 |

`pfskip=11-16` per run is the remaining loss: an arm is discarded when the previous prefetch has not
finished, so the worker is already close to saturated. Deeper prefetch does not help for that
reason, and cutting the skip means reading less per arm rather than reading more often.

## 69. Root cause: this model's MoE GEMM has no multi-row kernel at all, because of a `constexpr` branch

`MUL_MAT_ID` runs at 125.6 GMAC/s in prefill (§57), i.e. 15.7 GMAC/s per core, which is the m1 rate
(18.1 measured standalone) rather than anything near m4 (47.0). That looked like a dispatch
oversight, since prefill has ~266 rows per expert and the row loop already exists. It is not an
oversight; it is a compile-time branch, and the branch is unambiguous:

`ime.cpp:582`, inside the IME2 kernel selection for `block_q4_0`:

```cpp
if constexpr (INTER_SIZE == 256) {
    gemm_kernel       = spacemit_kernels::ime2::gemm_kernel_i8i4_hp;
    quantize_a_row_i8 = spacemit_kernels::rvv::quantize_a_row_i8_hp;
    block_stride_a    = spacemit_kernels::q8_hp_blk_size(a_blk_len, true, true);
    set_kernel_impl   = true;
} else {
    gemm_kernel        = spacemit_kernels::ime2::gemm_kernel_i8i4;
    moe_gemm_kernel_m2 = spacemit_kernels::ime2::moe_m2_gemm_kernel_i8i4;
    ...
}
```

`moe_gemm_kernel_m2` is assigned **only in the `else`**. This model is Q4_0 with INTER_SIZE 256 -
`ime.cpp:1244` instantiates `tensor_traits<block_q4_0, 256, 32>`, and the presence of the hp packers
confirms it - so the `if` branch is taken and `moe_gemm_kernel_m2` stays null.

The MoE forward path then does what it does when that pointer is null (`ime.cpp:851`, `:884`): it
falls through to the single-row `gemm_kernel`, one row at a time, at m1 throughput.

**And the hp family has no MoE kernel to wire up.** The exported MoE multi-row symbols are

```
ime_kernels.h:129   moe_m2_gemm_kernel_i8i4
ime_kernels.h:159   moe_m2_gemm_kernel_i8mxfp4
ime_kernels.h:179   moe_m2_gemm_kernel_i8i5
```

No `moe_m2_gemm_kernel_i8i4_hp`. So this is not a "flip the pointer" fix, which is the same
conclusion §60.5.2 reached from the other direction: the hp kernels take a group-shared scale, and
the four-row one reads slot 0 for all four rows by definition (`gemm_kernel_i8i4_hp_mrow_ref`,
`ime2_kernels.cpp:325`).

This also explains the asymmetry between the two GGML ops in the same prefill run:

| op | path | rate | per core |
|---|---|---|---|
| `MUL_MAT` (dense) | hp with `quantize_a_4row_i8`, reaches `hp_m4` | 289 GMAC/s | ~36 |
| `MUL_MAT_ID` (MoE) | hp, `count_m = 1` forced by the null m2 | 125.6 GMAC/s | 15.7 |

Dense gets row batching because `quantize_a_4row_i8` is always wired in the traits; MoE does not
because its batched entry point was never written for the hp format.

**What this prices.** At the `hp_m4` rate of 47.0 GMAC/s/core, `MUL_MAT_ID` falls from 68.2 s to
about 26 s, taking 10k prefill from 296 s toward 254 s (28.7 -> 33.4 tok/s). That is the 2.6x §60.5
measured, and it stays blocked on the precision invariant: a working kernel must read each row's own
subblock scale, which none of the existing hp multi-row code does. The work item is a new
reference + asm pair, not a dispatch change.

One check worth doing before writing the asm: `moe_m2_gemm_kernel_i8i4` takes two independent row
pointers (`src_workspaces[0..1]`) and two independent output pointers, so the two-row interface is
already the right shape for MoE rows that differ. Studying how it reads two A scales is the cheapest
route to the hp version, since the non-hp family evidently solved per-row scaling for MoE without
the group-shared constraint.

## 70. The hp A layout is already per-row; the group-shared scale is three `[0]` reads, and the C++ reference is not an oracle

§69 said the hp family has no MoE multi-row kernel and §60.5.2 said the existing four-row code
"applies one scale to four rows by design". Re-reading the layout changes the second half of that.
The scales are stored per row already:

```cpp
const size_t a_subblk_stride = q8_hp_blk_size(32, false, false) * MB_ROWS;
const _Float16 * a_scale_row = (const _Float16 *)(a_data + a_subblk_stride * ksi);
const _Float16   a_scale     = a_scale_row[0];        // <- one of three slot-0 reads
```

`a_scale_row` addresses an array of `MB_ROWS` halfwords - one scale per row - and
`a_scale_avg_row[mi]` likewise. `a_sum_row[mi * 8 + ksi]` was already indexed per row. So
"group-shared" is not a property of the layout, it is three `[0]` reads in the reference
(`ime2_kernels.cpp:377`, `:397`, `:368`) and the matching `flh fa0, 0(t6)` / `fmul.h fa2, fa0, 16.0`
in the asm.

**Measured.** `scripts/hp_perrow_ref_check.py` adds a copy of the reference with those three reads
indexed by `mi` and compares four arms on identical synthetic data, four rows with deliberately
different amplitudes (`0.25, 2.25, 4.25, 6.25`), two K256 superblocks, two N32 tiles:

```
[hp-perrow] ref1 vs m1 (single row, same pack): bad=64 of 64  maxrel=0.151  REF-IS-NOT-ORACLE
[hp-perrow] perrow  bad=[64 64 64 64] of 64  maxrel=[0.151 0.0736 3.9 0.502]  DIFFERS
[hp-perrow] asm     bad=[0 64 64 64]  of 64  maxrel=[0 0.928 0.956 0.972]     DIFFERS
[hp-perrow] orig4   bad=[64 64 64 64] of 64  maxrel=[0.151 0.925 0.983 0.972] DIFFERS
row0 ref=-0.0896594  perrow=-0.0896183  asm=-0.0896594  orig4=-0.0896183
row1 ref=-0.998367   perrow=-0.996208   asm=-0.109488   orig4=-0.109302
```

Three things fall out.

**First, the semantics fix works.** On row 1 the current asm returns `-0.109` where the four m1 calls
return `-0.998`, a 9.1x error - the amplitude ratio, exactly as expected from applying row 0's scale.
With the per-row indices it becomes `-0.996`, a 0.2% residual. `orig4` and `perrow` agree to the bit
on row 0 and disagree on row 1, which is the signature of a faithful transformation: row 0 cannot
tell them apart, rows 1..3 can.

**Second, the tree's reference cannot be the oracle.** `ref1` runs the unmodified
`gemm_kernel_i8i4_hp_mrow_ref<1,32>` against the production `gemm_kernel_i8i4_hp_m1` on one row and
one identical pack - no packing difference, no multi-row effect - and differs on all 64 columns,
maxrel 0.151. The C++ reference has its own fp16 rounding path. Meanwhile the asm reproduces m1
exactly on row 0 (`-0.0896594` against `-0.0896594`). So the authority is 4x `hp_m1`, not the
reference, and the 0.05-0.2% residuals on the per-row arms are the reference's error rather than
evidence against the change.

That also retires the plan of "write the reference, then port it". The reference specifies the
layout, not the arithmetic. The validation loop for the new kernel is 4x `hp_m1` on real tensors.

**Third, the asm change is bounded.** Two passes need the four scales:

*Pass 1, f16 accumulation (`ime2_kernels.cpp:3592` area):*
```asm
flh      fa0,   0(t6)          // row 0's subblock scale
vfmul.vf v16, v12, fa0         // Bscale * Ascale
fmul.h   fa2, fa0, %[HP16]     // fa2 = fa0 * 16
vfmul.vf v17, v12, fa2
vpack.vv v0, v17, v16, 3       // scale operand for vmadotsu.hp
```
Needs `flh fa0..fa3, 0/2/4/6(t6)` and four `vfmul.vf`, then a `vpack` chain producing the same lane
order the `3` field gives today. Rows 0 and 1 currently share `fa0`; rows 2 and 3 share `fa0*16`.

*Pass 2, asum/zp correction (`:3584` area):*
```asm
flh fa1, 64(t2)                // a_scale_avg_row[0]
```
Needs four contiguous halfwords, same base, +0/+2/+4/+6.

The pass-2 change is mechanical. Pass 1 is the delicate one: the `HP16` multiplier is what makes the
current two registers cover four lanes, so the replacement has to reproduce that lane order exactly
rather than drop in four independent multiplies. The `vpack.vv ..., 3` chain is the part to preserve.

**Pricing unchanged.** §60.5 measured the four-row path at 47.0 GMAC/s/core against 18.1 for m1, so a
correct per-row four-row MoE kernel takes `MUL_MAT_ID` from 68.2 s to about 26 s and 10k prefill from
296 s toward 254 s. What changed is that the blocker is now a two-load-to-four-load edit in one asm
function plus a `vpack` chain, rather than a new kernel family, and §69's `moe_gemm_kernel_m2` has to
be assigned for the hp branch for the MoE loop to reach it at all.

## 70.1 Correction to §70: the second scale register is a shift cofactor, not a row slot

§70 concluded that the group-shared scale was three `[0]` reads and that a per-row reference would
settle the arithmetic. The second half of that is wrong, and one measurement shows it.

`scripts/hp_m4_scale_probe.py` changes exactly one thing in `gemm_kernel_i8i4_hp_m4` - the line that
manufactures the second scale, in both the with-zp and no-zp paths:

```asm
fmul.h   fa2, fa0, %[HP16]        // ships today: row1 scale := row0 scale * 16
```

replaced by a real read of the next halfword at the A subblock base, `flh fa2, 2(t6)`, which is where
the per-row packer writes row 1's own scale. Against the 4x `hp_m1` oracle, on the same four rows of
§70:

```
[scale-probe] read1 row0 bad=64 of 64  maxrel=414   ref=-0.0896594 got=0.316676
[scale-probe] read1 row1 bad=64 of 64  maxrel=35.5  ref=-0.998367  got=0.299743
[scale-probe] read1 row2 bad=64 of 64  maxrel=450   ref=2.00096    got=0.437788
[scale-probe] read1 row3 bad=64 of 64  maxrel=91.7  ref=2.00525    got=0.426847
```

**Row 0 breaks too**, and it breaks by a factor of 3.5. Under §70's model row 0 does not depend on
`fa2` at all - it uses `v16 = v12 * fa0` - so a change to `fa2` should have left row 0 untouched. It
did not. Therefore `fa2` feeds the **same** lanes as `fa0`, and `*16` is not a borrowed row scale but
a cofactor that compensates a 4-bit shift inside the scale-operand packing:

```asm
vfmul.vf v16, v12, fa0        // Bscale * Ascale
vfmul.vf v17, v12, fa2
vpack.vv v0, v17, v16, 3      // 8 slots consumed by the 0..7 immediates below
vmadotsu.hp v18, v3, v4, v0, 0, i4
vmadotsu.hp v19, v3, v5, v0, 1, i4
...
vmadotu.hp  v18, v2, v4, v0, 4, i4
```

The `0..7` immediates select eight slots of `v0`, four for the `lo4` half and four for the `hi4`
half - K and N structure, not rows. `16` is `1 << 4`, the nibble width of the q4 payload.

So §70's "three `[0]` reads are the whole of the group-shared behaviour" is retracted. What survives
from §70 is the part that was measured independently:

- the four-row kernel and the **shared-scale** packer are a consistent pair; `hp_m4` and
  `mrow_ref` agree, and `mrow_ref` is the specification of that pair;
- the four-row kernel and the **per-row** packer are not a pair: rows 1..3 come out off by the
  amplitude ratio, 9.1x in the §70 case;
- the tree's C++ reference is not a bit-exact oracle for `hp_m1` (0.151% on one row, identical pack),
  so 4x `hp_m1` is the authority.

**What this leaves for `MUL_MAT_ID`.** Two routes, and they differ in kind rather than in effort:

1. Use the shared-scale packer with the four-row kernel, which is correct for that pair and needs no
   asm change at all - only the MoE row loop has to group four rows of one expert and call
   `gemm_kernel` with `count_m = 4` (§69's missing `moe_gemm_kernel_m2` wiring). The cost is that
   four rows share one subblock scale. Dense `MUL_MAT` already pays exactly this in prefill and the
   10k anchor holds (§52.4), so it is the same trade, but applying it to MoE changes MoE activations
   and therefore the anchored token stream until measured.
2. A four-scale asm. That needs the `v0` slot-to-lane mapping, which the `read1` result above rules
   out being "one slot per row" and which cannot be inferred from the disassembly of a formatted
   asm block. This is now a job for the instruction documentation, not for more probing.

Route 1 is the only one with a concrete next step, and its first question is measurable: does a
shared-scale four-row MoE path hold the three anchors. That is worth answering before writing any
asm, because if it moves the 10k anchor the whole 2.6x is unavailable regardless of kernel quality.

## 71. Real hyperparameters, corrected FA arithmetic, and the floor this implies

The arithmetic in §27.5.1 treated attention as 297 GMAC. That number is wrong by an order of
magnitude, and the mistake made FA look like a broken kernel. Read from the GGUF header rather than
assumed:

```
qwen35moe.block_count                    = 40
qwen35moe.embedding_length               = 2048
qwen35moe.attention.head_count           = 16
qwen35moe.attention.head_count_kv        = 2
qwen35moe.attention.key_length           = 256
qwen35moe.attention.value_length         = 256
qwen35moe.expert_count                   = 256
qwen35moe.expert_used_count              = 8
qwen35moe.expert_feed_forward_length     = 512
qwen35moe.expert_shared_feed_forward_length = 512
qwen35moe.context_length                 = 262144
```

Ten of the forty layers are full attention, thirty are gated delta net. `stride0=1769472` from the
slot manager is exactly `3 * 2048 * 512 * 0.5625` B, i.e. one expert is 1.69 MiB and the 17 GB
expert file is `40 * 256 * 1.69 MiB`. Four expert touches per round at batch 1 - `320 * 1.69 MiB =
541 MiB` - matches the §62 measurement.

**FA MAC at 10k, causal:** `10 layers * 16 heads * (10000^2 / 2) * 256 * 2` for QK and PV
`= 4.10 TMAC`. Not 297 GMAC. Against the measured 59.85 s that is **68.4 GMAC/s aggregate, 8.55 per
core**.

That is not an anomaly. The f32 `simd_gemm_nc` the tiled path uses costs 0.98 ms for
`M=512, K=256, N=128 = 16.8 MMAC` (comment above the QK call), i.e. about 17 GMAC/s per core, and
an f32 RVV m4 group is 128 lanes. FA at 8.55 GMAC/s/core is running at roughly half of what its own
GEMM primitive delivers, so the op is split about evenly between GEMM and everything else (mask
pack, K transpose, V widen, scale, softmax) - not dominated by a broken GEMM.

The §70-era claim that FA is 26x worse per core than MoE was an artefact of the bad MAC count.
MUL_MAT_ID is 8.57 TMAC in 68.2 s = 125.6 GMAC/s; FA is 4.10 TMAC in 59.9 s = 68.4 GMAC/s. FA is
1.8x worse per MAC, not 26x.

**Why this bounds the prefill target.** Attention is f32 by construction here: the anchor is a
bit-exact greedy stream, and running QK/PV through IME2 int8 would move it, so FA's floor is its f32
GEMM rate, not 747 GMAC/s.

| op | now | floor | basis |
|---|---|---|---|
| `MUL_MAT` | 41.5 s | 41.5 s | already 289 GMAC/s, 38.7% of IME2 peak |
| `MUL_MAT_ID` | 68.2 s | 29.6 s | same 289 GMAC/s rate; needs the shared-scale four-row MoE path (§70.1) |
| `GATED_DELTA_NET` | 62.5 s | 62.5 s | pinned: 8-row batching neutral, LMUL=4 1.53x but not bit-exact (§gdn-done) |
| `FLASH_ATTN_EXT` | 59.9 s | ~30 s | f32 GEMM ceiling; the other ~30 s is non-GEMM overhead |
| everything else | ~64 s | ~64 s | unchanged |

Floor `41.5 + 29.6 + 62.5 + 30 + 64 = 227.6 s`, i.e. **44 tok/s at 10k**. Even taking the FA
overhead to zero and every int8 op to the dense `MUL_MAT` rate, the sum is ~180 s = 55 tok/s.

So the stated prefill target of 200 tok/s is about 4x beyond what this board reaches once attention
is pinned to f32 and GDN to its bit-exact path. That is worth stating plainly rather than continuing
to chase it op by op: the §ceiling figure of 27.9 s assumed the whole graph on IME2 at peak, and
attention cannot go there under the precision invariant.

What remains real and reachable is the gap between 28.07 and ~44 tok/s: `MUL_MAT_ID` (42 s) and the
FA non-GEMM overhead (~30 s). Both are worth doing on their own terms.

## 72. A leftover probe edit produced a full session of garbage output

Every run in this session's early experiments printed nonsense after the prompt
(`The capital of France isr\ ' Merr,\ emp...`), deterministically and independent of `-t`,
`--moe-slot-bank`, `--mmap`, `LLAMA_MOE_DECODE_WINDOW` and `LLAMA_MOE_LOOKAHEAD_PREFETCH`. The
recorded anchors did not reproduce: the standard prompt gave `271af94d`, the masked anchor
`a4e89b27`.

The investigation that narrowed it, in order, is worth keeping because each step ruled out a whole
class of causes:

| check | result | rules out |
|---|---|---|
| `MiniCPM5-2B-Q8_0` and `-Q3KM` on the same binary | coherent English | the SpacemiT backend, the IME2 kernels, the dense `MUL_MAT` path |
| fp16 at every 576-byte offset in `layer_000.bin` | 32 finite scales, 0 bad, 8 groups | experts left in raw `q4_0` on disk |
| fp16 at every 18-byte offset | 2-12 bad per group | that the file is raw `q4_0` |
| `repack_ime2_experts.py` vs `make_block_q4_0x32` in `repack.cpp` | same nibble arithmetic, same `(b,x,j,i)` order | a wrong permutation between python and C++ |
| router, 2 tokens, `LLAMA_MOE_EXPERT_HIST` | `used=8 unique=16` - no overlap at all | the MoE path; a router that never reuses an expert between adjacent tokens means the hidden state entering it is already wrong |
| `git diff` of the board vs `patches/v47-35b-a3b-llama-omni.diff` | **1462 bytes of extra diff** | everything else |

**Root cause.** `gemm_kernel_i8i4_hp_m4` still carried the §70.1 probe edit in both of its paths:

```asm
-flh            fa2,   2(t6)
+fmul.h         fa2, fa0, %[HP16]
```

plus a stray `#include <vector>`. That substitution is the one measured in §70.1 to break row 0 by
3.5x, so the four-row GEMM returned wrong values and every downstream layer inherited them.

It survived two "reverts" for two separate reasons, and both are the kind of thing that repeats:

1. `hp_m4_scale_probe.py --revert` removed the region between its begin/end markers. That region
   held the injected harness, not the asm substitution, which was applied to the kernel body
   elsewhere in the file. `revert` printed "reverted" and left the edit in place.
2. The restore step then ran `git apply --include=... /tmp/pub.diff`. That copy of the patch had been
   generated from the board while the edit was present, so restoring from it *re-applied* the bug,
   and `git apply --check --reverse` passed afterwards because the tree and that patch agreed.

**Fix.** `git checkout -- ggml/src/ggml-cpu/spacemit/ime2_kernels.cpp`, rebuild. Both fast anchors
come back exactly: `538a01ea67932df3700293ec90255be0` and `9df75ffe92613a3f028587a53f6e69da`, with
the generated text now reading `The capital of France is Paris.`

**What now guards this.**

- `hp_m4_scale_probe.py`'s `revert` restores by exact string replacement for every variant and then
  asserts that no marker, no hook name and no variant substitution survives. The previous version
  could not fail.
- A restore has to be verified by regenerating `git diff` on the board and byte-comparing it to the
  repo's patch, not by `git apply --check --reverse` against a `/tmp` copy. The check that passed
  was checking a stale artifact against itself.
- `patches/v47-35b-a3b-llama-omni.diff` is regenerated from the repaired tree. The only change
  against the previous revision is that it drops the inert `SPACEMIT_HP_4ROW_CHECK` hook
  (env-gated, never set) that had been sitting in `gemm_kernel_i8i4_hp`.

**Unrelated script bug found on the way.** `repack_ime2_experts.py --verify-only` reported
`VERIFY FAILED in gate: 243022 bytes differ` and that number is a false alarm: `inverse_family`
computes the second qs lane as `((q_lo & 0xF0) << 4) | (q_hi & 0xF0)`, a left shift where the
forward transform's `>> 4` needs to be undone, so on `uint8` it evaluates to 0 and half the nibbles
are lost. The forward transform itself is correct - `make_block_q4_0x32` in `repack.cpp` does
`((in[i].qs[j*2] & 0xF0) >> 4) | (in[i].qs[j*2+1] & 0xF0)` and the script matches it. Only the
self-check is wrong, and the on-disk layout was never in doubt.

## 73. Anchor re-verification after §72, and the current prefill baseline

All three anchors reproduce exactly on the repaired tree:

```
standard -p "The capital of France is" -n 60        538a01ea67932df3700293ec90255be0
masked 435w, /tmp/p512.txt, -ub 1024 -n 32          9df75ffe92613a3f028587a53f6e69da
10k, /tmp/p10k.txt, -ub 10240 -n 32                 35abb48ddafd70f4e11bf3b063dbd7ba
```

The first 10k run of this session looked like a 1.94x regression (575 s against the 296.27 s
recorded in §57.4) and it was not: it ran at `-t 4`. Measured against the identical tree, same
prompt, same output bits:

| threads | 2k prompt wall |
|---|---|
| `-t 4` | 131.29 s |
| `-t 8` | 92.10 s |

Same md5 `d509829e215cb11b81dd6fa3dc26c4eb` at both thread counts, so this is scheduling only. The
recorded prefill numbers were all taken at `-t 8`; `-t 4` costs 1.43x and must not be compared with
them.

**Current baseline, `-t 8`, bank 768, ub 10240:** 10k prefill **387.62 s**, i.e. 10248 tokens over
the wall = **26.4 tok/s**.

That is 1.31x slower than the 296.27 s in §57.4 for the same prompt and the same bit-exact output,
with the CPUs pinned at 1.80 GHz by the `userspace` governor and package temperatures at 50-54 C, so
it is not throttling. It is the drift already flagged in §63, and it is larger than most of the wins
recorded after it. Two consequences:

- the "28.07 tok/s" figure in the objective is 10272 tokens over the wall, not 10240 over the
  prefill time; the same convention puts the recorded best at 34.7 tok/s and today at 26.4;
- only adjacent A/B on the current boot is comparable. The §71 floor table is built from *ratios*
  inside one profile (op shares of a single 296.27 s run), so it survives the drift; the absolute
  seconds in it do not.

## 74. FA section attribution at 10k, and decode window 64 as the new default (1.67x)

### 74.1 Where the flash attention time actually goes

`scripts/fa_sections_now.py` instruments the tiled loop with `clock_gettime` and prints cumulative
per-thread totals, so the last line of a run is the whole op. At 10k, `-t 8`, bank 768:

```
[fa-sec] iters=118070 mask=40.77 kpack=54.85 qk=203.46 post=8.29 softmax=147.11 vpack=8.17 pv=181.95 total=644.60
```

| section | thread-s | share |
|---|---|---|
| qk | 203.46 | 31.6% |
| pv | 181.95 | 28.2% |
| softmax | 147.11 | 22.8% |
| kpack | 54.85 | 8.5% |
| mask | 40.77 | 6.3% |
| post | 8.29 | 1.3% |
| vpack | 8.17 | 1.3% |
| **total** | **644.60** | 8 threads -> 80.6 s wall |

The 80.6 s wall matches FA's share of the op profile, so the attribution is complete: nothing
significant is hiding outside the seven sections.

Two corrections to the numbers this section replaces:

- the first version of this instrumentation used plain globals for the timestamp and the counters.
  Eight threads overwrote each other's `t0` before reading it, and it reported 84.05 thread-seconds
  for an op that is really 644.60. Anything built on that number was wrong by 7.7x. Counters are now
  indexed by `ith`.
- the instrumentation is free: 388.97 s and 384.06 s with the timers on, against 387.62 s without.

**The GEMM is not the overhead.** `qk + pv = 385.4` thread-s for 3.96 TMAC, which is
**10.3 GMAC/s per core**. `GEMM_RM` is already 7, the ceiling for LMUL=4 (RM accumulators + 1 B
vector <= 8 register groups). So the "raise RM" lever is spent, and the remaining 4.5x gap to the
128-lane-by-1.8-GHz figure is not bandwidth either: a QK call moves about 10 MB in 0.98 ms, 10 GB/s,
well under L2. That points at issue rate on the scalar `A[i][kk]` broadcast, which is a different
piece of work from the one this section was scoped to do.

The numerically free part is `kpack + mask + vpack = 103.8` thread-s = 13 s wall, i.e. about 3.4% of
the run. Worth taking, but it is not the 30 s the earlier note in this file assumed.

### 74.2 Decode: window 64, measured at steady state

Timing a single short run measures model load and window warm-up, not decode. The first attempt read
33.75 s for 64 tokens and 237 MiB/token of expert reads against the 111 MiB steady-state figure,
because each layer's window starts empty. `scripts/decode_rate.sh` runs the same arm at two lengths
and reports the slope, which cancels everything fixed per process.

Same boot, same bit-exact output, `LLAMA_MOE_LOOKAHEAD_PREFETCH=1`, depth 8:

| window | marginal | tok/s | decode miss | pread |
|---|---|---|---|---|
| 32 | 303.79 ms/token | 3.29 | 29466 | 74316 ms |
| **64** | **172.63 ms/token** | **5.79** | **7380** | **31597 ms** |
| 96 | 180.41 ms/token | 5.54 | 6465 | 31767 ms |

64 is the peak. 96 misses 12% fewer experts but pays more in slot management than it saves on the
device, so the 4.3 GiB it needs is not worth it. 64 -> 96 also shows the curve is flat rather than
still climbing, so there is no larger window to chase.

**1.76x**, and the output md5 is `4c4b4b3d32ba34d9fc18be8169fae780` at all three windows: the window
only decides which experts are resident, and an expert is the same bytes in any slot.

### 74.3 Making 64 the default, which needed two fixes

64 was only reachable by exporting three variables, and the first attempt to make it the default did
nothing, for a reason worth recording:

`llama_moe_slot::resolve_decode_window()` opened with

```cpp
const char * s = std::getenv("LLAMA_MOE_DECODE_WINDOW");
if (!s || !*s) { moe_log("decode-cache: off"); return; }
```

and returned before it ever asked the model, while a comment twelve lines further down said the width
must come from `model.moe_decode_window()` "as the single source". The gate made that impossible.

Now:

- `llama_model::moe_decode_window()` - unset means "try 64", clamped to `bank / n_moe`, and left off
  when that is below the old bank=32 baseline. A window that does not fit fails per layer at run
  time, so off is the safe fallback rather than a partial window.
- `resolve_decode_window()` consults the model only. The variable was already resolved there during
  load, and that same value built the per-layer tensor layout, so reading it again here is a
  disagreement waiting to happen.
- `kMoeSlotBankRamBaseline` 32 -> 64, because the guard has to permit the resident set this asks
  for: 40 layers * 64 slots * 1.69 MiB = 4.3 GiB.

Explicit values are untouched: `0` is still off, `auto` is still `bank/layers`.

Verified on the default (`--moe-slot-bank 2560`, no window variable):

```
bank 2560 -> decode-cache: window 72 slots (64 + K=8 prefetch)
bank  768 -> decode-cache: off  (bank/40 = 19 < the 32 baseline)
marginal 182.33 ms/token -> 5.49 tok/s, md5 4c4b4b3d32ba34d9fc18be8169fae780
```

5.49 against 3.29 for window 32 is **1.67x** on the default path. All three anchors hold on this
configuration:

```
standard -n 60     538a01ea67932df3700293ec90255be0
masked 435w        9df75ffe92613a3f028587a53f6e69da
10k, -ub 10240     35abb48ddafd70f4e11bf3b063dbd7ba
```

### 74.4 What this does and does not change about the decode target

Decode compute is about 1.1 GMAC/token. At the m1 rate of 18.1 GMAC/s/core over 8 cores that is
7.6 ms of the 182 ms, so decode is not compute bound and never was. Install is now
`7380 misses over 128 tokens = 15.3 MiB/token` at the device's 0.86 GB/s, so roughly 18 ms of the
182; the rest is `MUL_MAT` for the dense weights, slot management, and barriers.

The floor argument in §73 stands and the window work does not move it: 20 tok/s needs 50 ms/token
while the structural expert traffic alone was 111 MiB/token before and is 15 MiB/token now, and the
remaining 167 ms is not expert reads. Getting further needs the dense-weight stream and the per-token
barriers, not a bigger window.

## 75. How much MoE numerical noise the anchors actually tolerate

Everything left on the prefill table that is worth more than a few percent - the MoE four-row
kernel (38 s, 10%) - changes the arithmetic of the MoE branch. §70.1 showed the only implementable
four-row form is the one whose packer gives four rows a *shared* subblock scale, so the question is
not "can it be built" but "how much MoE error can this model absorb before the reference stream
moves". That had never been measured; it was assumed.

`scripts/moe_out_jitter.py` injects a deterministic, per-element relative perturbation into the MoE
output inside `forward_mul_mat_id`, sized larger than any real quantisation change, and the anchor
hashes say whether the stream survives. Anchors on the current default (`--moe-slot-bank 2560`,
window 64, prefetch depth 8):

| jitter | standard `-n 60` | masked 435w |
|---|---|---|
| 0 (control) | `538a01ea` | `9df75ffe` |
| 0.02% | `538a01ea` | `9df75ffe` |
| 0.2% | `538a01ea` | `9df75ffe` |
| 0.5% | - | `2913d8f9` |
| 1% | `538a01ea` | `5128f330` |

**The masked 435-word anchor is the sensitive one**, and it tolerates 0.2% of per-element MoE
perturbation but not 0.5%. The standard prompt tolerates 1% - it is 60 tokens of a repetitive
continuation and cannot be the only gate on a numerics change, which is consistent with §43.2 having
caught a KV-tile change on the masked anchor alone.

Two things follow, and they cut in opposite directions:

- there is real headroom. 0.2% is a large per-element perturbation for an int8 activation
  quantiser; sharing one int8 block scale across four rows of similar magnitude costs far less than
  that on the *input* side, and most of it cancels in the 2048-term dot product.
- the headroom is not free, and the masked anchor is the thing that spends it. Any change to the
  MoE numerics has to be measured against `9df75ffe`, not `538a01ea`.

What this does *not* establish: that the MoE four-row path stays under 0.2%. Quantifying the
shared-scale error on real activations is a separate measurement - it is the same trade dense
`MUL_MAT` already makes in prefill (§52.4), where the anchors hold with the shared packer in place,
but MoE rows are tokens rather than channels and their magnitude spread is not bounded by anything
that has been checked yet.

So the 38 s remains conditional, and the condition is now a specific, bounded question rather than
an unknown.

## 76. The prompt batch was being re-read five times, and that was 62 s

The 10k prefill reads its experts from NVMe, and until now it read them five times.

`forward_mul_mat_id` streams one expert at a time out of the expert pool. The pool is 17 GiB
(`experts-q4-real`, 40 layers x 256 experts x 1.69 MiB) against 16 GiB of RAM, so no expert set
fits and the install path is a stream, not a cache. What varies is how many times a given expert
has to be fetched, and that is decided by how many tokens are in flight when the MoE op runs.

The MoE installer log says it directly. At the default `n_batch` of 2048, one 10k prefill is five
batches:

```
[moe-ssd] prefill #2 tok=2048  unique/l=210 miss=8402 bytes=14178MiB ...
[moe-ssd] prefill #5 tok=2048  unique/l=207 miss=8279 bytes=13971MiB ...
[moe-ssd] total[final]: miss=45485 bytes=76755.9 MiB pread=360304ms
```

76.8 GB, at 850 MiB/s. Each batch touches about 82% of each layer's experts (207-210 of 256), and
`hit=0` - by the time batch 2 asks for an expert batch 1 installed, the slot bank has evicted it,
because batch 1's working set was 14 GiB against a 4.3 GiB bank. The read volume per batch is
essentially "all experts this layer can route to", so it does not shrink with fewer tokens; it
only multiplies with more batches.

So the fix is to have one batch. `-b 10240` puts the whole prompt in one ubatch:

| | default `-b 2048` | `-b 10240` |
|---|---|---|
| 10k prefill | 363.69 s (23.40 tok/s) | **301.22 s (28.25 tok/s)** |
| NVMe read | 76.8 GB | **22.8 GB** |
| read wall | 90 s | 25 s |

**-62.5 s, +20.7%.** Re-checked on the clean tree after the four-row code of §77 was removed:
**300.43 s, 28.33 tok/s**. All three anchors:

```
538a01ea67932df3700293ec90255be0   standard, -n 60
9df75ffe92613a3f028587a53f6e69da   435-word masked, -ub 1024 -n 32
35abb48ddafd70f4e11bf3b063dbd7ba   10k, -b 10240 -ub 10240 -n 32
```

This is free in the sense that matters here: batching is a scheduling decision, and each token's
MoE row is computed by the same kernel with the same K-order whichever batch it travels in. The
10k anchor reproduces, so nothing in the attention, SSM or MoE arithmetic depends on how the
prompt was chunked.

The floor is now visible: 22.8 GB is 13520 expert installs against a 10240-install working set, so
the remaining headroom is 3.3 GB. A 10k prefill cannot read less than its own 17 GiB once.

Two things this is not. It is not a cache fix - the pool is larger than RAM, so there is nothing to
cache into. And it does not help decode, where there is one token per step by construction and the
lookahead prefetch (§62) is already the only overlap available.

## 77. The MoE four-row path: reachable, 2x per row, and inadmissible

§75 left one question open: whether packing four activation rows with one shared int8 scale, so
the four-row `hp_m4` kernel can be used for MoE, stays inside the 0.2% noise the masked anchor
tolerates. It does not.

Getting a measurement at all took three corrections, each of which produced a fast, plausible,
and completely wrong "no gain" result first:

1. **The TCM branch is not the one that runs.** With `SPACEMIT_DISABLE_TCM=1` - the setting every
   measurement in this tree uses - `tcm_buffer` is null, so `forward_mul_mat_id` takes the `else`
   branch at the bottom and walks rows as `quant_a_buffer + (i11 * nbw1 + i12 * nbw2)`. Patching
   the TCM branch compiles, reproduces the anchors, and is never executed.
2. **`ne11` is not 1.** For `MUL_MAT_ID`, src1 is `[n_embd, n_expert_used, n_tokens]`, so `ne11`
   is 8. A guard of `ne11 == 1` - which reads like "one row" and is how the hp path was written -
   excludes every prefill call.
3. **The column range is not one `NB_COLS` panel.** `src0_cur_start` and `src0_cur_end` are
   `(ith_n * ne01) / nth_n`, so a thread owns 64 columns, not 32. Requiring the width to be
   `NB_COLS` excluded every call that survived the first two guards.
4. **`i1` is the slot, not the expert.** Grouping four rows only needs them to share the expert,
   which the outer loop already fixed; `i1` is where that expert sits in each token's top-8 and
   varies freely. Testing it for equality rejected 156144 of 158736 groups.

With counters in place (`LLAMA_MOE_HP_M4_STATS`) the path is confirmed to run:

```
[moe-hp-m4] rows4=3853248 t4=32467.0ms rows1=555008 t1=9474.7ms
```

3.85M rows through `hp_m4` at 8.4 us/row, 555k through `hp_m1` at 17.1 us/row. The four-row kernel
is **2.0x per row**, which is what §69 predicted.

Three things kill it anyway:

- **The repack pays back the gain.** `hp_m4` reads one scale per four-row group (§70.1), so the
  rows cannot be fed from the per-row packed buffer the parallel pass already built; they have to
  be re-packed from float, and that second pack costs as much as the kernel saves. Total
  thread-time 42.0 s against 41.1 s for all-single-row.
- **It was never the lever.** At `-b 10240` the whole MoE GEMM is 41 s of thread-time out of
  ~2400 thread-s across the prefill. Even a free 2x moves the wall clock by about 2%, and the
  measured 300.04 s against 300.43 s on the clean tree is inside the run-to-run spread. §57.4's
  larger `MUL_MAT_ID` figure was wall time that included waiting on installs, not kernel time.
- **It moves the masked anchor.** Shared-scale packing changes the arithmetic and
  `9df75ffe92613a3f028587a53f6e69da` becomes `338c543870abfa92565e0e3eb96c8646`. That is the
  answer to §75, and it is the same answer the invariant has given every other time: the anchor
  is not a formality and the headroom is spoken for.

So the code is removed rather than left behind an environment variable. A switch that is neutral
in speed and wrong in output is a trap for whoever reads this tree next; the patcher
(`scripts/moe_hp_m4.py`) and the four corrections it took to measure are what is worth keeping.

What this closes: the MoE kernel is not where the 10k prefill goes. What it leaves open: the
~276 s of non-MoE CPU time in a 301 s prefill, which is the next thing to attribute.

## 78. The op budget at one batch, and where the 68 s in MUL_MAT_ID goes

Re-profiled at `-b 10240` with `GGML_OP_PROFILE=1`, prompt eval only (`-n 1`, wall 314 s,
prompt eval 300.15 s, 28.36 tok/s):

| op | calls | time | share |
|---|---|---|---|
| `MUL_MAT_ID` | 240 | 68.23 s | 22.7% |
| `GATED_DELTA_NET` | 60 | 62.32 s | 20.7% |
| `FLASH_ATTN_EXT` | 20 | 59.82 s | 19.9% |
| `MUL_MAT` | 782 | 41.45 s | 13.8% |
| `MAP_CUSTOM1` | 80 | 19.57 s | 6.5% |
| barrier | - | 14.88 s | 5.0% |
| `SSM_CONV` | 60 | 10.07 s | 3.4% |
| `CONCAT` | 60 | 7.78 s | 2.6% |
| `ADD` / `MUL` / `UNARY` | 1500 | 11.0 s | 3.7% |
| everything else | - | 3.5 s | 1.2% |

`MUL_MAT_ID` is the largest, and it is nearly all GEMM. The install is a *separate* op:
`build_slot_ids_tensor` wires the expert fetch through `ggml_map_custom1(ctx, expert_ids,
map_custom, ...)`, and `map_custom` calls `process()`, which does the fetch. That op is
`MAP_CUSTOM1` at 19.6 s over 80 calls, and the installer's own timer inside it reads
`inst=18268.9ms` - the two agree, so the read is accounted for once and not inside the 68.2 s.

What is inside `MUL_MAT_ID` is 8511 tokens x 8 experts x 40 layers x 3 projections of 2048x512,
which is 8.569 TMAC (§57.4) in 68.2 s wall:

```
8.569e12 / 68.2 = 125.6 GMAC/s aggregate
8 cores x 18.1 GMAC/s (hp_m1) = 144.8
                          -> 87% of what the single-row kernel can deliver
```

So the kernel is not being misused - it is at 87% of its own peak, and its own peak is the
problem: `hp_m1` does one output row per pass over the B tile, and B is the operand that costs
(the q4 tile is 512 B per subblock). Four rows per pass amortise that, which is the whole of the
47.0 GMAC/s/core that `hp_m4` gets, i.e. 376 GMAC/s aggregate and 22.8 s for this op.

That makes the four-row form worth ~45 s of the 300 s - and it is exactly what §77 falsified,
because `hp_m4` applies one scale to all four rows. The exact form is a new kernel, not a new call
site. The per-row packer `quantize_a_4row_i8_hp_perrow` already exists and is byte-identical to
four single-row packs, and the reference kernel already keeps the int8 sum per row
(`a_sum_row[mi * k_subblks_per_superblk + ksi]`); the shared quantity is only the subblock scale
and the superblock factor, read as `a_scale_row[0]` and `a_scale_avg_row[0]`. A per-row variant
therefore has to read those two at `[mi]` and carry four of each through the loop, which is
registers, not arithmetic - the K-order and the accumulation per row stay as they are, so it would
be bit-exact rather than merely close.

The three other large ops are each at a wall under the same invariant: GDN 62.3 s (bit-exact 8-row
batching is neutral, §"gdn-done"), flash attention 59.8 s (GEMM-issue bound, §74.1), dense
`MUL_MAT` 41.5 s (289 GMAC/s against the 376 that eight cores of `hp_m4` gives). This is what the
227.6 s floor of §71 looks like when it is measured op by op instead of estimated.

Two smaller items that have not been looked at: `MAP_CUSTOM1` at 19.6 s over 80 calls (0.245 s
each) and barrier time at 14.9 s. Both are prefill-only scheduling artifacts, so neither is
covered by any existing measurement.

## 79. Decode after a 10k prefill is not 1.86 tok/s

The 10k runs report `eval time = 16638.77 ms / 31 runs (536.73 ms/token, 1.86 tok/s)`, which reads
like a 3x regression against the 172.6 ms/token of §74.2. It is not; it is a measurement of 31
steps that includes filling the slot bank from cold.

Measured directly, same binary, same anchors, 63 decode steps:

| | eval time | per token |
|---|---|---|
| `-b 2048` | 15520.54 ms / 63 | 246.36 ms (4.06 tok/s) |
| `-b 10240` | 16024.41 ms / 63 | 254.36 ms (3.93 tok/s) |

So the large batch of §76 costs decode 3%, and that is the whole of the difference at the `-b`
level. The rest of the gap to §74.2's 172.6 ms is startup: that figure was taken as the marginal
slope between two run lengths, which cancels the first-token fill, and a plain 63-step average
does not. Both are correct statements about different quantities; only the marginal slope
describes steady state.

Both runs produce `4c4b4b3d32ba34d9fc18be8169fae780` for the 64-token continuation, so the batch
size does not move the stream.

## 80. Falsified: CONCAT's per-element memcpy was not the problem

§78 listed `CONCAT` at 7.78 s over 60 calls as an unexamined prefill artifact. It is
`ggml_compute_forward_concat_any`, which walks four nested loops issuing one `memcpy` of
`len` bytes (4) per element and parallelises only `i2`. The concat in question is
`ggml_concat(d_a, d_b, 1)` in the split-MoE path, shape `[n_embd 2048, 8, n_tokens]`
against a split at 4 experts, so `ne2` is 8511 - well parallelised - and 130 ms for
17.4M elements works out at 7.7 ns per element, which is the number that made it look
like an obvious scalar-copy win.

Rewriting it to copy contiguous runs and to spread the copy over the flattened
`(i1, i2, i3)` space changed nothing:

| | calls | total | per call |
|---|---|---|---|
| element-at-a-time | 60 | 7.78 s | 129.6 ms |
| run memcpy, all threads | 60 | 8.03 s | 133.8 ms |
| run memcpy, dim 0 only (conv state) | 60 | 7.54 s | 125.7 ms |

The reason is that the 130 ms is bandwidth, not overhead. One call moves 2048 x 8 x 8511
x 4 B = 557 MB out and the same in, 1.1 GB, and 1.1 GB / 0.130 s = 8.5 GB/s, which is
what a read-plus-write stream achieves here. The 4-byte `memcpy` loop was already running
at that rate because consecutive elements are contiguous in dst and the prefetcher keeps
up; `memcpy` of 4 bytes does not cost five nanoseconds when the next one is 4 bytes
further on.

So the patch was reverted. What the measurement does show is a structural cost worth
recording: the split-MoE path materialises a 557 MB tensor per layer, 60 times, purely so
that two halves of one MUL_MAT_ID can be scheduled against a deferred expert read. That is
66 GB of prefill traffic - about 7.5 s - spent on a concat that a two-accumulator form of
the weighted sum would not need. Removing it means changing the order in which the eight
expert rows are summed, which is exactly the kind of change the masked anchor has rejected
before (§53.2, §77), so it is left alone rather than attempted blind.

Also worth stating plainly: a measurement slip in this session compared a `-n 1` 10k run
against the `-n 32` reference hash and produced `060fa914...`, which reads like a broken
anchor. The reference hashes are configuration-specific; `-n 1` and `-n 32` are different
runs and their outputs are not comparable. The check that matters reproduced both of the
short anchors and the 10k one at its own configuration.

## 81. The four-row MoE kernel is a shared-scale kernel by construction

Section 77 left the per-row four-row kernel as the next item, on the theory that the
shared scale was a packer choice and the kernel could be taught to read four scales.
Reading the instruction mix settles it: the four-row form gets its throughput from the
shared scale, so the two cannot be separated.

Counted over one K32 subblock, in the no-zp body of each kernel in
`ggml/src/ggml-cpu/spacemit/ime2_kernels.cpp`:

| kernel | vmadot | `vpack.vv` (scale vectors) | accumulators written | outputs |
|---|---|---|---|---|
| `gemm_kernel_i8i4_hp_m1` | 8 | 4 | 32 | 1 row x 32 cols |
| `gemm_kernel_i8i4_hp_m4` | 16 | 8 | 128 | 4 rows x 32 cols |

The four-row kernel writes four times the outputs with twice the instructions, which is
the measured 2.6x per-row speedup (18.1 vs 47.0 GMAC/s/core). The scale side is what
makes that possible: `hp_m4` builds exactly one scale vector per subblock, from
`flh fa0, 0(t6)` - row 0's fp16 subblock scale - plus its shift cofactor `fa2 = fa0 * 16`.
The other three rows' scales are at `+2/+4/+6` in the same 8-byte header and are never
loaded. Their a_sum values at `a_sum[16r]` *are* loaded per row, but a_sum is a correction
term, not the scale.

So the operand has no row dimension: 32 fp16 lanes cover 32 columns, and the same lane
applies to all four rows. That is why the layout in section 77 held a per-row packer and
still moved the masked anchor to `338c5438` - the kernel multiplied rows 1-3 by row 0's
factors.

What a genuinely per-row four-row kernel would require: four scale vectors per subblock
instead of one, so four `vpack.vv` chains, and four vmadot passes. That is the same vmadot
count as four `hp_m1` calls. It could still win by keeping the B payload resident across
the four passes - B is already loaded as four whole-register `vl4r.v` loads per subblock -
but that is a new kernel with its own register allocation, not a change to the packer or
the call site.

Practical consequence: the 45 s in `MUL_MAT_ID` stays. The 68.2 s is 8.569 TMAC at
125.6 GMAC/s aggregate, which is 87% of what four `hp_m1` calls achieve standalone
(18.1 GMAC/s x 8), so the op is already running the best kernel it currently has. Closing
the gap needs B-resident four-pass kernel work, and the acceptance test is bit-exact
agreement with four `hp_m1` calls across random tensors, not an anchor alone.

### 81.1 A standalone kernel harness is the right tool, and it needs thread registration

The acceptance test above wants a harness that links `libggml-cpu.so` and calls
`gemm_kernel_i8i4_hp` on random A and B, comparing against four `count_m = 1` calls. It
builds and runs, but a single-threaded process faults with `Illegal instruction` at the
first vmadot: the IME2 path expects the calling thread to be a registered worker, and the
model only gets that through the ggml threadpool. Two things had to be right before the
kernel was even reached, and both are worth recording because they are easy to get wrong:

- `SPACEMIT_DISABLE_TCM=1` is not just about which code path runs. `ime_env.cpp` only
  bumps `aicpu_id_offset` when TCM init succeeds, so a harness without that variable gets
  offset 8 and issues IME2 against the wrong aicpu ids.
- `taskset` cannot widen affinity on this board from an ssh session - the shell is
  restricted to `0-7` and requests for `0xff00` return `EINVAL` - so the harness has to
  accept running on the X100 cluster, which is what the model does too
  (`Cpus_allowed_list: 0-7` for a live `llama-cli` process).

The harness was discarded rather than left broken in the tree. When the four-pass kernel
gets written it should be reintroduced together with a worker-thread registration call,
because comparing against an anchor costs a five minute prefill per iteration.

## 82. The f32 GEMM is latency-bound on accumulator chains, and the shipped shape is optimal

FA, GDN and the f32 halves of the graph total about 122 s of the 300 s prefill, and the
standing question was why the f32 GEMM ukernel reaches only ~10 GMAC/s/core when the
integer `hp_m4` path reaches 47. The answer is not the instruction mix: it is that the
loop is latency-bound and the RISC-V vector register file sets the number of chains.

`scripts/gemm_sweep.cpp` measures every shape across the full M x K x N product, looping
jj over N in vl steps exactly as `simd_gemm_impl` does with `KN = vlenb`. At vlenb 32,
QK-shaped (M=512 K=256 N=128) and PV-shaped (M=512 K=128 N=256):

| shape | QK GMAC/s | PV GMAC/s |
|---|---|---|
| LMUL=4 RM=1 | 2.4 | 2.2 |
| LMUL=4 RM=2 | 4.8 | 4.4 |
| LMUL=4 RM=3 | 7.0 | 6.4 |
| LMUL=4 RM=4 | 9.3 | 8.4 |
| LMUL=4 RM=5 | 11.2 | 10.2 |
| LMUL=4 RM=6 | 13.3 | 12.2 |
| LMUL=4 RM=7 (shipped) | 14.8 | 13.8 |
| LMUL=2 RM=7 | 11.9 | 11.5 |
| LMUL=2 RM=9 | 13.9 | 13.6 |
| LMUL=2 RM=11 | 14.2 | 14.0 |
| LMUL=2 RM=15 | 14.3 | 14.4 |

Two things fall out. Throughput is linear in the number of accumulator chains - about
2.1 GMAC/s per chain, and the ratio between RM=1 and RM=7 is 6.2x for a 4.2x rise in MAC
per instruction - so the loop is waiting on `vfmacc` latency and each additional
independent accumulator hides more of it. MAC per instruction moves only from 42.7 to
59.7 over the same range and cannot explain the curve.

Second, buying more chains by narrowing LMUL does not pay. LMUL=2 has 16 register groups
instead of 8, so RM can reach 15 against LMUL=4's 7, but each chain carries half the
lanes. The best LMUL=2 shape is 0.97x on QK and 1.04x on PV - neutral, which is the same
result FINDINGS 57.4 got from the LMUL=8 direction (19.21 vs 19.20 tok/s) and now has an
explanation rather than just a measurement. LMUL=8 is worse outright in the chain sweep
because four groups is too few.

So ~15 GMAC/s/core is the f32 ceiling here, and `GEMM_RM=7` at LMUL=4 sits on it. FA's
measured 8.6 GMAC/s/core is 57% of that ceiling; the other 43% is softmax, mask scanning
and K packing, not the GEMM. That bounds what is left in FA: even eliminating all
non-GEMM work entirely would take it from 59.8 s to about 35 s, and no kernel reshape can
do better than the 15 GMAC/s figure.

### 82.1 A 110 GMAC/s measurement in this session was an artifact

Worth recording because it would misdirect the next session. An earlier benchmark called
the ukernel with `vl = 128` hard-coded while counting MACs over the whole N. The intrinsic
clamps vl to vlmax, which is 32 f32 lanes for m4 at vlenb 32, so only a quarter of the
columns were computed while a full N worth of MACs was divided by the time. That inflates
throughput by N/vl and produced a 110 GMAC/s figure for a kernel that really runs at
~15. The correct rule is the one the shipped code already follows: vl is `vlenb` and N is
walked in vl steps, so `vlenb` (bytes) happens to equal the f32m4 lane count. Any
microbenchmark that hard-codes either number is measuring something else.

### 82.2 Where that leaves the four big ops

`MUL_MAT_ID` 68.2 s: closed in section 81, the shared-scale four-row kernel is at 87% of
what four `hp_m1` calls achieve.
FA 59.8 s: at 57% of the f32 ceiling, with a ~25 s theoretical bound that requires
attacking softmax/mask/packing rather than GEMM.
GDN 62.3 s: bit-exact 8-row batching is neutral and LMUL=4 costs bit-exactness
(FINDINGS 57), so the kernel is in the same latency-bound regime.
`MUL_MAT` 41.5 s: 36 GMAC/s/core against 47 for `hp_m4`, so at most ~10 s.

Those four are 78% of the prefill and every one of them is now measured against a kernel
ceiling it is already close to. The 200 tok/s target needs the whole graph at 747 GMAC/s
(FINDINGS 57's ceiling note); the f32 ops cannot get there on RVV because 15 GMAC/s/core
is the instruction latency wall, and they cannot move to IME2 without changing arithmetic.

## 83. The decode roofline, measured: 130 ms of expert I/O with zero overlap

Section 79 established that decode is weight-streaming bound. This pins the numbers on both
resources and shows that decode > 20 tok/s is outside what the hardware can do at this
quantisation, while also locating the one lever worth about 2x.

### 83.1 Where a token's 266 ms goes

One measured step at window 64 (63 decode steps, cold bank, `-c 4096 -n 64`), from the
slot manager's own per-step line:

| quantity | value |
|---|---|
| total | 265.9 ms/token (3.76 tok/s) |
| `pread_wall` on the critical path | 156 ms |
| expert misses | 54 of 320 references (16.9%) |
| bytes read | 91 MiB/token (1.6875 MiB per expert) |
| aggregate read rate | 583 MiB/s, installer-reported par 2.08 |

Then the decisive separation, using the diagnostic the code already carries
(`LLAMA_MOE_SKIP_READ=1` does all the bookkeeping but issues no reads, so output is garbage
and timing is meaningful):

| run | ms/token | tok/s |
|---|---|---|
| real reads | 265.9 | 3.76 |
| no reads (`LLAMA_MOE_SKIP_READ=1`) | 135.8 | 7.37 |
| difference | 130.1 | |

So 130 of 266 ms is expert I/O, and 135.8 + 130.1 = 265.9 to within a rounding error: the
I/O is fully serial with compute. There is no overlap at all, despite the lookahead
prefetcher being armed (depth 8). Its counters explain why: `pfpredict=0`, `pfhit=0`,
`pfskip=161`. The predictor produces no candidate ids, and a quarter of the arms it does
issue are dropped because the previous read is unfinished.

The reason a predictor is needed is structural: a layer's top-8 comes from its own router,
and its MoE GEMM cannot start until those experts are in the bank. Layer L+1's router output
does not exist until L's output does, so there is nothing to prefetch for L+1 at the time L
installs. Prefetching L's own experts does not help because they are on the critical path by
definition.

### 83.2 The cache is not capacity-limited, so a bigger bank does nothing

The obvious response to 17% misses is a bigger window. It does not work, and the measurement
is unambiguous:

| decode window | slots/layer | misses at step 32 | ms/token |
|---|---|---|---|
| 64 (default) | 72 | 54 | 265.9 |
| 96 | 104 | 55 | 257.7 |
| 128 | 136 | - | does not fit (8.6 GiB, `unable to allocate CPU_AllocOnly buffer`) |

Fifty percent more cache changes the miss count by one. The misses are the cold tail of a
Zipf distribution over 256 experts, not a working set that a larger window would capture.
This is FINDINGS 65's conclusion - "the bank is not free cache, it relocates traffic from the
page cache to the device" - now measured directly on the current per-layer implementation
rather than inferred: 40 x 96 slots cost 6.3 GiB of RAM and bought 8 ms.

Two gotchas found while setting this up, both of which silently produce a no-op experiment:

- `--moe-slot-bank 5120` does **not** widen the decode window. The window comes from
  `llama_model::moe_decode_window()` reading `LLAMA_MOE_DECODE_WINDOW`, and the slot manager
  deliberately does not re-read the environment (`resolve_decode_window`, the
  `MOE_WINDOW_GATE_MARKER` comment). Without that variable the run logs `cache=64` while
  sitting on 5120 slots, and 4096 of them do nothing.
- The RAM guard tests `moe_slot_bank <= LLAMA_MOE_SLOT_BANK_CAP * n_moe_layers`, so the cap
  has to cover cache **plus** prefetch slots, not just the window width. Setting it to the
  window gives `MoE shared slot bank exceeds the bank=32-per-layer RAM budget` for a bank
  that is only 8 slots over.

### 83.3 Both boards' ceilings, measured

Expert reads, on the real files at real expert granularity, with a working set that exceeds
page cache so the device is what is being measured (8.6 GiB across all 40 layers):

| threads | MiB/s |
|---|---|
| 1 | 718 |
| 2 | 684 |
| 4 | 849 |
| 8 | 931 |

Concurrency buys 1.3x and then stops. **~0.93 GB/s is the drive.** The same access pattern
against a 540 MiB working set that fits in page cache runs at 10.7 GiB/s on 4 threads, which
is why cache hits are worth so much and also why a benchmark that accidentally fits in RAM
reports numbers 15x too high.

DRAM read bandwidth, 2 GiB buffer, `vlen`-independent:

| threads | GB/s |
|---|---|
| 1 | 5.9 |
| 2 | 11.1 |
| 4 | 16.2 |
| 8 | 19.7 |

So the two resources are separate: expert misses come from the drive at 0.93 GB/s, dense
weights come from DRAM at up to 19.7 GB/s, and in principle they overlap.

### 83.4 What that bounds

The non-expert half of the model is 1.49 GiB (`les-core-real.gguf`) and at B=1 every token
streams all of it, because every matvec reads its whole weight matrix. Against the measured
DRAM ceiling:

- dense weights alone: 1.49 GiB / 19.7 GB/s = **81 ms**, i.e. **12.3 tok/s is the ceiling**
  with zero expert I/O and zero non-GEMM compute;
- expert misses alone: 91 MiB / 0.93 GB/s = **98 ms**;
- with the two overlapped on their separate devices: max(81, 98) = 98 ms = **10.2 tok/s**;
- with today's non-I/O compute, which is 135.8 ms: max(135.8, 130) = **7.4 tok/s**.

Decode > 20 tok/s means 50 ms per token. Fifty milliseconds cannot hold 1.49 GiB of dense
weights on a 19.7 GB/s memory system under any kernel: that would need 32 GB/s. The bound is
arithmetic, not an optimisation shortfall, and it holds for any implementation that reads
Q4_0 weights once per token at B=1.

### 83.5 What is still worth doing

Two levers, both numerically free, together worth roughly 266 -> 136 ms:

1. **Overlap the 130 ms of I/O with the 136 ms of compute.** This is the whole 1.96x. It
   needs a real predictor for the next layer's expert set (the current one produces zero
   candidates), or a per-expert pipelined install so the MoE GEMM starts on the first expert
   that lands instead of waiting for all eight. The second is more robust and needs a split
   of `MUL_MAT_ID` across experts in the graph, since each expert's GEMM is independent and
   adding results in a fixed order leaves the arithmetic unchanged.
2. **Dense MUL_MAT toward the DRAM roofline.** 1.49 GiB in 59 ms implies 25 GB/s, which
   exceeds the measured ceiling, so the profile share and the file size disagree somewhere.
   Worth resolving before optimising: it may be that part of the dense stream is served from
   page cache and the real bound is already reached.

Thread tuning is exhausted: `LLAMA_MOE_IO_THREADS` 4 / 8 / 16 gives 3.76 / 4.00 / 3.97
tok/s, and the installer uses `nth=7` regardless of the request.

### 83.6 Prefetch tuning: depth 8 is the right point, and depth 32 silently breaks the cache

The 130 ms of critical-path I/O invited two knobs, both measured with output hashes checked
(speculative prefetch must never change the token stream):

| config | miss/step | bytes | pread_wall | ms/token | tok/s | output |
|---|---|---|---|---|---|---|
| prefetch off | 60 | - | 171 ms | 267.3 | 3.74 | `4c4b4b3d` |
| depth 8 (default) | 54 | 91 MiB | 156 ms | 250.5 | 3.99 | `4c4b4b3d` |
| depth 16 | 45 | 76 MiB | 128 ms | 257.7 | 3.88 | `4c4b4b3d` |
| depth 32 | 320 | 540 MiB | 192 ms | 528.8 | 1.89 | `4c4b4b3d` |

Prefetch earns its bandwidth: turning it off costs 6.7%, even though only 14.5% of prefetched
experts are used (`pfread=495`, `usedpf=72`). The wasted reads pay for themselves by pulling
the useful ones off the critical path.

Depth 16 is the interesting row, because it does exactly what the model of the problem
predicted - misses fall 54 -> 45 and critical-path I/O falls 156 -> 128 ms - and the token
time still gets slightly worse. The reason is visible in the same line: `pfskip` rises
161 -> 407 and `pfread` 495 -> 1276, so three times as many speculative reads compete for the
same 0.93 GB/s device. Trading cache misses for wasted bandwidth on a bandwidth-saturated
resource is a wash.

Depth 32 does not merely stop helping, it disables the decode cache: the startup line still
reports `cache=64 + prefetch=8` and the run then shows `miss=320 hit=0`, every reference
missing, 540 MiB/token. The prefetch depth no longer fits the slot accounting, so the window
silently degrades to no cache at all. Anyone sweeping this variable should check that startup
line rather than assuming the requested depth took effect.

So decode sits at ~250 ms/token cold-start (3.99 tok/s) and ~172.6 ms steady state (5.49
tok/s), and every knob that was left - IO threads, window width, prefetch depth - has now
been measured to be at or past its best setting. The remaining 130 ms is the I/O that has to
be overlapped with compute, and section 83.5 describes the two ways to do it.

## 84. GDN's row walk was register-starved, not memory-bound: pairing two rows is worth 12 s

`GATED_DELTA_NET` was the second largest item in the 10k pass at 62.5 s, but it covers only
0.24 TMAC - 0.4% of the graph's arithmetic for 20.7% of its time, 3.9 GMAC/s aggregate
against a measured f32 ceiling of 15 GMAC/s per core (section 82). That is a 30x gap
between the arithmetic it does and the arithmetic the hardware can do, and nothing else in
the pass had that much headroom left.

### 84.1 The gap is register pressure, not bandwidth

`ggml_compute_forward_gated_delta_net_one_chunk` walks the `S_v x S_v` state as three
independent row loops per token: `delta[j] = dot(row j, k)`, `row j += delta[j] * k`, and
`attn[j] = dot(row j, q)`. Each row is one `ggml_vec_dot_f32` call, and that function uses
LMUL=8:

```c
int vl = __riscv_vsetvlmax_e32m8();          // 64 lanes at vlenb=32
vfloat32m8_t vsum = ...0...;
for (int i = 0; i < n; i += vl) {            // n=128 -> two dependent vfmacc
    vsum = __riscv_vfmacc_vv_f32m8_tu(vsum, ax, ay, vl);
}
vs = __riscv_vfredusum_vs_f32m8_f32m1(vsum, vs, vl);
```

At `vlenb = 32` an m8 value occupies 8 of the 32 vector registers, so only four m8 values fit
in the entire register file. A sum, an x and a y already consume three of them, so there is
no room for a second independent accumulator and every row's `vfredusum` has to retire
before the next row can begin. A standalone decomposition
(`scripts/gdn_loop_bench.cpp`) put one hot 128-element dot at 104 cycles against ~45 ideal.

The obvious competing explanation - that the model is slower than the standalone because
eight threads contend for the 64 KB-per-head state - does not survive measurement:

| `scripts/gdn_contention.cpp`, non-kda, 512 tokens | ns per token-head | GMAC/s |
|---|---|---|
| 1 thread, 1 head (64 KB) | 20 663 | 2.38 |
| 1 thread, 2 heads (128 KB) | 20 448 | 2.40 |
| 8 threads, 1 head each (512 KB) | 2 921 | 16.82 |
| 8 threads, 2 heads each (1 MB) | 2 668 | **18.42** |

Eight threads over distinct state buffers scale 7.7x. Working set has no effect at all:
doubling heads per thread moves per-head cost by -1% at one thread and -9% at eight. The
contention story is falsified, and the model's own 3.9 GMAC/s is not a bandwidth wall.

### 84.2 Two rows share one y load and keep two reductions in flight

At LMUL=8 the register file holds exactly four m8 values, so the largest legal widening is a
pair: two accumulators, one shared y, and one x register reused for each row in turn.

```c
for (int i = 0; i < n; i += vlmax) {
    const vfloat32m8_t yv = __riscv_vle32_v_f32m8(y + i, vl);   // loaded once for both rows
    const vfloat32m8_t xa = __riscv_vle32_v_f32m8(x0 + i, vl);
    const vfloat32m8_t xb = __riscv_vle32_v_f32m8(x1 + i, vl);
    a0 = __riscv_vfmacc_vv_f32m8(a0, xa, yv, vl);               // independent chains
    a1 = __riscv_vfmacc_vv_f32m8(a1, xb, yv, vl);
}
s0 = __riscv_vfredusum_vs_f32m8_f32m1(a0, s0, vlmax);
s1 = __riscv_vfredusum_vs_f32m8_f32m1(a1, s1, vlmax);
```

This is admissible because the reduction is untouched. Each row still accumulates into its
own m8 register, over `vl=max` chunks in ascending `i`, and is collapsed by a single
`vfredusum` over the same lane count. Row `r` of a pair is therefore bit-identical to the
single-row call on row `r`, which `scripts/gdn_pair_dot.cpp` asserts rather than assumes:

| `scripts/gdn_pair_dot.cpp` | ns per row | |
|---|---|---|
| dot loop, 128 rows, separate calls | 57.7 | |
| dot loop, 128 rows, paired | 38.2 | **1.51x** |
| mad loop, 128 rows, separate calls | 34.9 | |
| mad loop, 128 rows, paired | 36.1 | 0.97x (neutral) |
| whole token-head row ops | 19.2 us -> 14.4 us | 1.34x |
| self-check | dots **YES**, mads **YES** | bit-exact |

The mad loop is left alone: it is store-bound, not latency-bound, so sharing the `k` load
buys nothing and the pairing costs 3%.

### 84.3 Measured in the model

Only the two dot loops were changed. All three reference anchors hold:

| 10k prefill, `-b 10240 -ub 10240`, `-t 8` | before | after |
|---|---|---|
| `GATED_DELTA_NET` | 62 492.9 ms | **50 475.1 ms** |
| share of the pass | 20.7% | 16.5% |
| whole prefill (canonical bench) | 296.27 s / 28.33 tok/s | **287.82 s / 29.57 tok/s** |
| `538a01ea67932df3700293ec90255be0` | - | holds |
| `9df75ffe92613a3f028587a53f6e69da` | - | holds |
| `35abb48ddafd70f4e11bf3b063dbd7ba` | - | holds |

-12.0 s on GDN, 8.4 s on the pass: the ratio is the predicted 1.34x applied to the row ops,
with the untouched mad loop and decay pass absorbing the difference.

### 84.4 The open 2.2x

The same code run at the model's own shape does not cost what the model charges. Standalone,
eight threads at one head each, kda decay on (`g->ne[0] == S_v`, 128 `expf` per token) and
64 tokens per call:

| `scripts/gdn_contention.cpp` at model shape | ns per token-head | GMAC/s |
|---|---|---|
| kda off, 512 tokens | 3 228 | 15.23 |
| kda on, 512 tokens | 3 795 | 12.95 |
| kda on, 64 tokens (the model's chunk) | 4 570 | 10.75 |
| **the model itself, after this change** | **10 275** | **4.79** |

So the kda `expf` path costs 18% and the short chunk another 4%, which accounts for a sixth of
the distance; **2.2x is still unattributed**. Candidates not yet separated: the per-token
`q/k/v/g/beta` strides (each token-head touches five 512 B slices at `nb[2]` spacing), the
`attn` output walking `S_v * H` = 8 KB per token, and the state not being L1-resident when it
arrives from a previous op rather than from a hot loop. Recovering it would take GDN to
~23 s and the pass to ~270 s, so it remains the second largest known lever behind
`MUL_MAT_ID`'s 69 s.

## 85. GATED_DELTA_NET's 50.5 s is accounted for, and the accounting closes

Section 84.4 left an unattributed gap and section 84.5 could not close it by reasoning,
because the shape being assumed was wrong. An in-model profiler that prints the shape before
the timings settles both.

### 85.1 The real shape: 32 chunks of one head, 8511 tokens each

```
[gdn] op#31 nth=8 nr=32 nchunk=32 chunk_size=1 ntok=8511
      | th0 chunks=4 heads=4 tok=34044
      copy=0.00 decay=141.75 mad=899.32 dotq=574.66 secs=1615.74 | wall=1620.15ms
```

`nr = H x n_seqs = 32`, `nchunk = nth x 4 = 32`, `chunk_size = 1`. So a chunk is exactly one
head, and every thread walks 4 heads over the full 8511 tokens: 34 044 token-heads. The
earlier note in 84.4 that a 51 ms call implies ~2600 tokens per thread was reading the
per-thread share of a single head, not the shape.

The totals now reconcile with the op profile:

| | |
|---|---|
| token-heads in the pass | 30 layers x 32 heads x 8511 tokens = 8.17M |
| measured cost | 47.4 us per token-head |
| predicted | 8.17M x 47.4 us / 8 threads = **48.4 s** |
| op profile | **50.5 s** |

The three published verdicts on GDN were all reading a quantity that was not the bottleneck:
0.24 TMAC over 62.5 s is 3.9 GMAC/s aggregate, but each token-head does only
3 x 128 x 128 = 49 kMAC against 384 KB of state traffic. The arithmetic intensity is
**0.125 MAC/byte**. This op was never going to look fast against a GMAC/s ceiling.

### 85.2 Section split, and a correction: kda is off

| section | per token-head | share |
|---|---|---|
| decay | 4.16 us | 8.8% |
| dot(k) + mad | 26.42 us | 55.7% |
| dot(q) | 16.88 us | 35.6% |

The decay costs 4.2 us, which is one `expf` plus one 64 KB `ggml_vec_scale_f32`. The kda path
forked on `neg0 == S_v` would cost 128 `expf` plus a 128-row `vec_mul`; the standalone bench
measured that path at 9.5 us against 4.2 us for the scalar one. **`kda` is false in this
model**, so the earlier in-model reading of "decay 5.45 ms of 22.9" was the scalar path, and
the `expf` hypothesis in 84.4 is withdrawn.

The section split also inverts 84.4's emphasis. Copy and decay are not half the time: the
state copy is 0.00 ms (the K==1 path writes straight into the single output slot, and the
memcpy is 64 KB per head, not per token), and decay is 8.8%. **91% is the three row loops.**

### 85.3 The 384 KB cannot come from DRAM, so it must be served from cache

Per token-head the walk touches the 64 KB state six times - decay read+write, dot(k) read,
mad read+write, dot(q) read. 384 KB in 47.4 us is 8.1 GB/s per thread, 65 GB/s across eight,
which is three times what the board measures for DRAM (19.7 GB/s, section 83). The state is
therefore L1/L2 resident, and the op is sensitive to anything else using those caches.

That is measurable, and it reproduces the model: the same row walk with a background thread
streaming a 512 MB buffer costs

| background stream | latency per token-head | sections |
|---|---|---|
| none | 34.08 us | decay 9.55, dot(k) 8.73, mad 5.56, dot(q) 8.23 |
| 8.1 GB/s | **48.43 us** | decay 11.41, dot(k) 10.21, mad 6.87, dot(q) 9.89 |
| model, in place | **47.4 us** | decay 4.16, dot(k)+mad 26.42, dot(q) 16.88 |

The noise arm lands within 2% of the model's number, so part of the gap is cache pressure
from concurrent memory traffic. But it is not the whole story, and the table shows why: the
noise arm raises each row loop by 17-24%, while the model's row loops are **1.92x** the
standalone ones once the kda difference is taken out (43.3 us of loops against 22.5 us). The
background stream explains about a fifth of that. The rest is not yet attributed.

The standalone bench in this table uses the kda decay path, which is why its decay column
(9.55 us) is more than twice the model's (4.16 us); the row-loop comparison above subtracts
that difference rather than comparing totals.

### 85.4 Why the obvious fix - keep the state in registers - does not fit

The dependency structure per row is decay -> dot(k) -> mad -> dot(q), and every step is
row-local, so one pass over the state per token would cut traffic 3x (six touches to two).
Section 38 already tried that serialised per row and lost 8% to the dot-mad-dot latency
chain, and section 84 recovered the parallelism by pairing two rows.

Doing both at once does not fit the register file. At `vlenb = 32` an m8 value is 64 floats
and occupies 8 of the 32 vector registers, so a single 128-float state row is 2 m8 = 16
registers. Keeping one row live through dot-mad-dot leaves 16 registers, which is exactly two
m8 for a shared operand and one accumulator chain - no second row, which is what the pairing
needs. Four-row or eight-row batching of the fused form would need 64 to 128 registers.

So the 50.5 s is the cost of this data layout on this register file, not a kernel defect.
Reducing it needs a different decomposition: keep one row (512 B) in registers and walk the
token dimension with that row, which turns the state traffic to zero but re-reads `k`/`q`/`g`
once per row - 128 times per head - and is only worth it if those operands can be shared
across a row tile. That is the open question, and it is a rewrite rather than a knob.

### 85.5 Verification state

The profiler was temporary and is fully reverted: `grep` for its identifiers returns 0, and
`git diff HEAD` regenerates to the published patch MD5 `35ab250d95c2d9fcff89aa90ef455d61`,
so the tree is byte-identical to what sections 84.1-84.3 shipped. All three anchors were
re-run after the revert:

| 10k prefill after revert | |
|---|---|
| `538a01ea67932df3700293ec90255be0` | holds |
| `9df75ffe92613a3f028587a53f6e69da` | holds |
| `35abb48ddafd70f4e11bf3b063dbd7ba` | holds |
| prompt eval | 286.83 s / 8511 tokens = 29.67 tok/s |

286.83 s against the 287.82 s of 84.3 is a 0.3% run-to-run difference, so the GDN pairing is
the whole of the gain and the revert cost nothing.

## 86. GDN's remaining 1.9x is rival threads, and every bench so far ran on the wrong cluster

Section 85.3 explained about a fifth of the row-loop gap with a background memory stream and
left the rest open. Two experiments close most of the remainder, and one of them changes how
earlier numbers should be read.

### 86.1 Falsified: per-token operand streaming

Every standalone bench up to here passed the SAME 128 floats as `k`, `q` and `v` for all 8511
tokens. In the model those are per-token slices of 139 MB tensors, so token `t` of head `h`
reads a line 4.4 MB from token `t` of head `h+1`. That would affect exactly the row loops and
not the decay, which is the shape of the gap.

`scripts/gdn_stream_kq.cpp` runs both arms at the model's shape, kda off, streaming real
139 MB k/q/v tensors for the "stream" arm and reusing one slice for "fixed":

| | decay | dot(k) | mad | dot(q) | loops |
|---|---|---|---|---|---|
| fixed | 4.42 | 8.52 | 5.56 | 8.39 | 22.47 us |
| stream | 4.17 | 8.29 | 5.29 | 7.94 | 21.52 us |

Streaming is **0.96x**, i.e. fractionally faster, and the loops match the 22.5 us that the
earlier benches reported. Per-token operand loads are not the cost, so the hypothesis is
falsified and the 4.4 MB stride is harmless - the prefetcher and the 512 B line size take
care of it.

### 86.2 Rival threads reproduce most of the gap

The model runs `LLAMA_MOE_IO_THREADS=4` pread threads alongside the 8 compute threads. Adding
4 rival CPU-bound threads to the same bench:

| rival threads | dot(k) | mad | dot(q) | loops |
|---|---|---|---|---|
| 0 | 8.29 | 5.29 | 7.94 | **21.52 us** |
| 4 | 14.31 | 8.81 | 13.46 | **36.59 us** (1.70x) |
| the model itself | - | - | - | **43.3 us** (1.92x) |

Four rivals take the loops from 21.5 to 36.6 us, which is 76% of the distance to the model's
43.3. There is no idle core to move them to - `nproc` is 8 and the process is confined to its
8 cores - so the IO threads are genuinely stealing issue slots from the row walk. The
remaining 18% is the cache pressure that 85.3 measured separately, and the two are not
independent.

### 86.3 The correction that matters: the benches ran on the fast cluster

Checking affinity, not assuming it, shows the two clusters are quite different:

| cores | model | frequency | who ran there |
|---|---|---|---|
| 0-7 | Spacemit X100 | **2200 MHz** | every standalone bench in this file |
| 8-15 | Spacemit A100 | **1800 MHz** | the model process (`Cpus_allowed_list: 8-15`) |

The standalone bins are launched from an ssh shell whose affinity is `0-7`, so they could
never reach the A100 cluster, and `taskset -c 8` fails with `EINVAL` from that shell. The
model, meanwhile, is confined to the A100 cluster at 1.8 GHz.

The frequency ratio is 2.2/1.8 = **1.22x**. Applying it to the no-rival row loop, 21.5 us x
1.22 = 26.3 us, against the model's 43.3 - so frequency explains 1.22 of the 1.92, rival
threads explain most of what is left, and the two together account for the gap without
invoking anything about the kernel.

This also means the standalone numbers throughout this file - the f32 GEMM ceiling of 15
GMAC/s (section 82), the `hp_m1`/`hp_m4` rates of 18.1/47.0 GMAC/s (section 57), the DRAM
bandwidth of 19.7 GB/s (section 83) - were all measured on X100 cores at 2.2 GHz. Where those
numbers were used to judge A100-resident code they are optimistic by up to 22%, so a kernel
judged to be at 87% of its standalone ceiling may be closer to it, not further.

### 86.4 The anchor is identical under all three affinity settings, which is weaker evidence
### than it looks

Standard prompt, `-n 60`, three runs differing only in affinity:

| affinity | md5 |
|---|---|
| default (inherited `8-15`) | `538a01ea67932df3700293ec90255be0` |
| `-C ff` (0-7) | `538a01ea67932df3700293ec90255be0` |
| `-C ff00` (8-15) | `538a01ea67932df3700293ec90255be0` |

Identical, and that is worth having: it means the arithmetic does not depend on which cluster
executes it, so moving the model onto the 2.2 GHz cores is a performance question rather than
a correctness one.

It is weaker than "both clusters were tested", for the reason 86.5 establishes. `-C ff` moves
only 2 of 8 workers - the rest keep their inherited `8-15` - so that arm executed most of its
work on the A100 cluster and a minority on the X100. What the three runs therefore prove is
that a mixed execution produces the reference stream, not that an exclusively-X100 run does.

Section 87 later tested an exclusively-X100 run with `SPACEMIT_PERFER_CORE_ARCH=5064`, which
applies cleanly, and it does NOT reproduce the anchors. So the three matching hashes above are
evidence that all three arms ran predominantly on A100, not that the clusters agree.

Section "two-cluster" falsified running `-t 16` across BOTH clusters. That is consistent with
86.5: it is the same defect - the pool has no mechanism to place a thread on a chosen cluster
- and it explains why adding the idle cluster lost 11% instead of gaining.

### 86.5 `-C ff` does not confine the process, which is why mixing loses

Measuring "the model on the fast cluster" through `-C ff` does not give a fast-cluster run.
Per-thread affinity during a `-C ff` prefill:

```
tid=843658 aff=8-15    <- main thread, inherited from the ssh shell
tid=843662 aff=0-7     <- worker
tid=843765 aff=0-7     <- worker
tid=843776 aff=8-15    <- worker
tid=843777 aff=8-15
tid=843778 aff=8-15
tid=843779 aff=8-15
tid=843780 aff=8-15
tid=843781 aff=8-15
tid=843782 aff=8-15
```

Two threads moved, six did not. `ggml_thread_apply_affinity` calls
`pthread_setaffinity_np(pthread_self(), ...)` from inside each worker, and the workers that
had already been created and parked by the time the mask was applied keep their inherited
`sched_setaffinity` of `8-15`. So `-C ff` produces a mixed run, and the observed result -
comparable or worse prefill - is the mixing penalty, not a measurement of the X100 cluster.

This is the mechanism behind the earlier "two-cluster" result that `-t 16` is slower: the
thread pool does not partition cleanly onto one cluster, so any attempt to use both clusters
lands threads on whatever they inherited and pays cross-cluster scheduling for it. A clean
test would have to launch the process itself under `numactl`/`taskset` from a context whose
inherited mask is already the target, and the ssh shell here is confined to `0-7`, which is
the opposite of the model's `8-15`.

The measurement is therefore left unresolved rather than reported as a win. What is
established is the frequency difference (86.3) and that it makes the standalone benchmarks
optimistic for code that runs on the model's cluster.

The one prefill number that did complete in that A/B, on the default affinity, is 292.55 s for
a full 8514-token run at `-n 4`. That is the whole invocation - model load and the four decode
tokens included - not a clean prompt-eval measurement, so it is recorded as a sanity point and
not compared against the 286.83 s of 85.5, which is prompt eval alone under the canonical bench.

## 87. The cluster question is closed: no speed to gain, and the fast path changes numerics

Section 86.3 established that the model runs on A100 cores at 1800 MHz while every standalone
bench ran on X100 cores at 2200 MHz, and 86.5 established that `-C ff` cannot confine the
process. The remaining question was whether moving onto the faster-clocked cores pays. It does
not, and the reason is worth recording because it looked like a 4.4x for one measurement.

### 87.1 Why the A100 cluster is the default: the engine is fixed by the architecture

`ime_env.cpp:260` selects the matrix engine from the preferred core's architecture id, not from
availability:

```c
use_ime1 = perfer_core_arch_id == core_arch_a60 || perfer_core_arch_id == core_arch_x100;
use_ime2 = perfer_core_arch_id == core_arch_a100;
```

There is no override that gives IME2 on X100 or IME1 on A100, and the default mask is built by
scanning for `arch_head == 0xA`, i.e. the A100 cores. So A100 runs IME2, X100 runs IME1, and the
reference token streams in this file were all produced by IME2.

`SPACEMIT_PERFER_CORE_ARCH=5064` does override the selection (X100 is `0x5064`, A100 is `0xA064`),
and it applies cleanly: `cpu_mask: ff`, `use_ime1: 1`, `use_ime2: 0`.

### 87.2 A 4.4x that is an artifact of a 5-token prompt

First measurement on X100, a 5-token prompt:

| | A100 / IME2 | X100 / IME1 | ratio |
|---|---|---|---|
| prompt eval | 338.21 ms/token | **76.75 ms/token** | 4.4x |
| decode | 389.36 ms/token | **196.57 ms/token** | 2.0x |

That looks like the largest win in the file. It is not. The same comparison on the real 10k
prompt, same flags, same binary:

| 10k prefill | |
|---|---|
| A100 / IME2 (86.5) | 286.83 s = 29.67 tok/s |
| X100 / IME1 | **282.45 s = 30.13 tok/s** |

1.5% apart, which is inside the run-to-run spread this board shows. The 4.4x was a property of a
5-token prompt - fixed per-call costs dominate at that size and the two engines amortise them
differently - not of the engine. Measuring a 5-token prompt and extrapolating to 10k was the
error, and it is worth recording as such: this file's prefill claims are all 10k-scale for a
reason.

### 87.3 And IME1 does not reproduce the reference streams

The X100 arm was checked against the anchors before the 10k number was trusted:

| anchor | reference | X100 / IME1 |
|---|---|---|
| standard `-n 60` | `538a01ea67932df3700293ec90255be0` | `24b74f02880f08d3fa07105269feff27` |
| masked 435w | `9df75ffe92613a3f028587a53f6e69da` | `12a5faf04e19af30aa760c12da51cb61` |

Both differ. So the two clusters are *not* numerically interchangeable after all, which revises
86.4: the three affinity settings there all matched because all three executed predominantly on
A100, exactly as 86.5 predicted. The one arm that genuinely moved work onto X100 shows that IME1
and IME2 produce different accumulation results.

This is consistent with what the engines are: separate hardware with its own reduction order.
Making IME1 reproduce IME2 bit for bit would require reproducing IME2's internal accumulation,
which is not exposed and is not something to engineer around.

### 87.4 What this settles

- There is no cluster win to collect: 1.5% at 10k, and the faster-clocked cluster changes the
  numerics. The 1.22x frequency ratio of 86.3 is real but does not transfer, because the two
  clusters' engines differ in cost per MAC by about the same factor in the opposite direction.
- 86.3's methodology point stands and is now the only live consequence: the standalone ceilings
  measured on X100 (15 GMAC/s f32, 18.1/47.0 GMAC/s hp_m1/hp_m4, 19.7 GB/s DRAM) are
  X100-at-2.2-GHz numbers, so they are upper bounds when applied to the A100-resident model, not
  equal estimates.
- The precision invariant has a concrete price: the only other engine available runs the same
  10k prefill in 282.45 s. It is not faster, so the invariant costs nothing at 10k - but it does
  forbid ever using IME1 to escape an IME2 limitation.

---

## 88. Prefill I/O overlap: the dry run says 17.6 s is exposed, and two knobs both fail to take it

88.0 The GDN pairing of 84 left the op budget at
MUL_MAT_ID 69.0 / FLASH_ATTN_EXT 65.9 / GATED_DELTA_NET 50.5 / MUL_MAT 43.7 s. None of the
four moves without a new kernel, so this section went after the one line that is not an op at
all: the expert install, MAP_CUSTOM1 21.8 s (7.1% of the pass).

### 88.1 How much of the install is actually exposed

Ran the 10k prefill with `LLAMA_MOE_SKIP_READ=1`, which keeps all the slot bookkeeping and
removes the bytes:

| arm | prompt eval | tok/s | bytes read |
|---|---|---|---|
| real (IO_THREADS=4) | 286.83 s | 29.67 | 22845.4 MiB |
| dry, zero bytes | **269.26 s** | **31.61** | 0.0 MiB |

So 17.57 s (6.1%) of the pass is I/O that does not overlap with compute, and 31.61 tok/s is the
ceiling for any scheduling change that does not touch a kernel.

### 88.2 IO thread count spans 2.2%: the install path is saturated at two threads

| LLAMA_MOE_IO_THREADS | prompt eval | tok/s | self-reported bytes |
|---|---|---|---|
| 2 | 292.81 s | 29.07 | 17863.9 MiB |
| 4 | 286.83 s | 29.67 | 22845.4 MiB |
| 8 | 286.24 s | 29.73 | 17863.9 MiB |

The first measurement of this sweep said 332.80 s at two threads. That number is void: the
sweep was issued twice and the two copies overlapped on the board for 87 s, so one arm of each
copy ran against a second full model process. 88.6 records how that was found and what the
clean numbers are. Re-measured solo, two threads give 292.81 s (and 291.84 s in the duplicate's
uncontaminated arm, which agrees).

So the whole range from two to eight threads is 292.81 -> 286.24 s, 2.2%, and the plateau starts
at two. Two threads are enough to saturate the drive because the reads are 1.6875 MiB spans
issued as single `preadv` calls, not a stream of small requests. Going from four to eight threads
costs nothing, which is the useful part: the IO threads block in `preadv` and do not consume
issue slots, so the install path is nearly free in CPU terms.

The thread count is also numerically inert: the 10k anchor at two threads returns
`35abb48ddafd70f4e11bf3b063dbd7ba`, the same as at four. That is expected from the design - the
reader reorders I/O, never the accumulation - but it is worth stating, because it means the
thread count is a pure scheduling knob with no invariant attached.

This last point matters beyond the table. 86.2 measured a 1.70x slowdown of the GDN row loops
under four deliberately CPU-bound rival threads and attributed 76% of the model-vs-standalone
gap to thread interference. The real install threads are not CPU-bound, so that mechanism does
not describe the shipped run. The 86.3 frequency factor (1.22x) is then the only part of the gap
that has a measured cause, and roughly 1.47x of the GDN residual remains unattributed rather
than explained. That is recorded here as an open question, not as a solved one.

### 88.3 Next-layer page-cache readahead: falsified

Prefill has nothing for the lookahead predictor to do. A 8511-token ubatch routes to essentially
every expert, so `llama-moe-slot.cpp:117`'s router-times-hidden prediction degenerates to "all of
them", which is why the prefetcher is decode-only. The available idea is not prediction but
distance: layer L spends about 7 s in GEMM while layer L+1's 432 MiB needs 0.46 s of drive, so
starting the read one layer early should hide it.

Implemented as an opt-in `LLAMA_MOE_PREFILL_READAHEAD=1` that issues
`posix_fadvise(fd, pack_base, pack_bytes * n_expert, POSIX_FADV_WILLNEED)` for layer L+1 after
layer L's install, letting the kernel do it with no extra thread, no extra buffer and no slot
pressure. Patched and rebuilt on the board:

| arm | prompt eval | tok/s |
|---|---|---|
| control (IO_THREADS=4) | 286.24 s | 29.73 |
| + PREFILL_READAHEAD=1 | 289.13 s | 29.44 |

1% slower, so the knob is reverted (`grep -c LLAMA_MOE_PREFILL_READAHEAD` is 0 and the tree is
back to the 87 state; all three anchors re-verified afterwards: `538a01ea67932df3700293ec90255be0`,
`9df75ffe92613a3f028587a53f6e69da`, `35abb48ddafd70f4e11bf3b063dbd7ba`, 10k at 287.37 s /
29.62 tok/s).

### 88.4 What the failure says

The miss counts across the arms of 88.2 and 88.3 do not order with wall time:

| IO threads | misses | MiB read | prompt eval |
|---|---|---|---|
| 2 | 10586 | 17863.9 | 292.81 s |
| 4 | 13538 | 22845.4 | 286.83 s |
| 8 | 10586 | 17863.9 | 286.24 s |
| 4 + readahead | 10586 | 17863.9 | 289.13 s |

Reading 28% more bytes costs nothing, and reading the same bytes 1% earlier costs 1%. Prefill is
therefore not bound by read throughput in the way 88.1's 17.57 s delta suggests. The dry run's
advantage is booked partly against costs that overlap does not remove: the kernel copying 18-21 GB
into slots, the page faults behind it, and the drive's interrupt and scheduler activity landing
on cores that are running compute. Read-ahead cannot move any of those, because they are a
consequence of the install happening at all.

The honest reading is that 88.1's 31.61 tok/s is not reachable by scheduling, and the remaining
lever on this axis is to install less: the slot bank holds 64 experts per layer while a prefill
layer routes to about 338 expert-slots, so the window thrashes within the layer regardless of how
early the bytes arrive.

### 88.5 Where that leaves the budget

Prefill 287.4 s at 29.6 tok/s. The three numerically-free scheduling knobs of this section
(IO thread count, read-ahead distance, and the decode-only lookahead prefetcher) are now all
measured and none of them pays. What is left in the budget is kernel work in four ops that
88.0 lists, every one of them either at a measured ceiling or blocked by the precision
invariant.

### 88.6 A duplicated sweep ran concurrently on the board, and the timing table caught it

The 88.2 sweep was issued twice. The two copies started 9m21s apart and the first copy ran
647.8 s, so from 06:32:02 to 06:33:29 both were executing the same 10k prefill on the same
board: two 8-thread models, 16 threads, 8 cores. Each copy contributed one contaminated arm,
and only the copy whose output was read was reported, so the contaminated value entered 88.2 as
if it were clean.

The contamination is visible without rerunning anything, because the two copies disagree on the
same configuration:

| config | copy A (06:22:41) | copy B (06:32:02) |
|---|---|---|
| IO_THREADS=2 | 291.84 s | 332.80 s |
| IO_THREADS=8 | 312.28 s | 286.24 s |

Aligning the two timelines identifies which arm of each copy was alone: A's 2-thread arm ended at
06:27:32, before B existed, and B's 8-thread arm began at 06:37:34, after A had exited. Those two
values are the clean ones, and a solo re-measurement of 2 threads returned 292.81 s, agreeing
with A's clean 291.84 s rather than with the published 332.80 s.

Two consequences beyond the corrected table:

- A duplicated invocation is not self-evident. The harness reported one shell task, and the
  duplicate's completion notification arrived an hour later with a different task id, after the
  numbers had already been written up. Board measurements should start by asserting that no
  other `llama-completion` is running and no other shell task is in flight, which is how the
  stray-process checks elsewhere in this document are already done.
- The self-reported `pread=` totals under contention are not a usable cost attribution: the
  contaminated 2-thread arm reported 56.8 s of `pread` while the clean one reports 51.8 s, a 10%
  difference that cannot be separated from the contention itself.

Everything in 88.3 and 88.4 was measured solo and is unaffected. The 88.2 conclusion survives in
corrected form: the IO thread count spans 2.2% and the plateau starts at two threads, so the
install path neither limits prefill nor competes for issue slots.

---

## 89. The GDN residual was a cross-cluster artifact: the model is already faster than the benchmark

89.0 Sections 84-88 kept a standing question. GDN measured 47.4 us/token-head in the model
(85) and 21.5-22.7 us/token-head in a standalone loop bench, and the 1.9-2.1x ratio had only
partial explanations: a 1.22x frequency factor from 86.3 and a contention factor from 86.2 that
88.2 had already withdrawn. Roughly 1.4-1.5x stayed unattributed, and the previous plan was to
hunt it.

It is not there. The comparison was made across two different clusters with different vector
widths, and measuring the loop on the model's own cluster shows the model is the faster of the
two.

### 89.1 How the A100 cluster became measurable

Every standalone measurement in this document ran from an SSH shell, and those shells are
confined to `Cpus_allowed_list: 0-7`, the X100 cluster. `sched_setaffinity` cannot widen the
mask: setting 8-15 returns EINVAL from that context, which is why 86.3 concluded the bench could
only measure X100.

The backend does not use `sched_setaffinity` for this. `ime.cpp:1714` writes to a procfs node,
`/proc/set_ai_thread`, which is a SpacemiT kernel hook that moves the calling thread onto the
A100 cluster and switches it to AI mode. Reaching that node from a benchmark is enough:

```c
int fd = open("/proc/set_ai_thread", O_WRONLY);
write(fd, "0", 1);   // thread lands on 8-15 and reports vlenb=128
close(fd);
```

This also explains an observation that stood unexplained since 86.3: the model process has
`Cpus_allowed_list: 8-15` even when launched from a 0-7 shell, because this hook is what binds
it, not an affinity call.

Measured vector width on each side, by `csrr vlenb`:

| context | cpu | vlenb | RVV width |
|---|---|---|---|
| shell, unbound | 0-7 | 32 | 256 bit |
| after set_ai_thread | 8-15 | 128 | 1024 bit |

### 89.2 The loop on both clusters

`gdn_stream_kq` with the bind added, 512 tokens x 4 heads:

| cluster | threads | rivals | loops |
|---|---|---|---|
| X100 | 8 | 0 | 22.68 / 22.94 / 22.38 us |
| X100 | 8 | 4 | 24.96 / 23.86 / 25.66 us |
| X100 | 1 | 0 | 20.96 us |
| A100 | 8 | 0 | 68.08 / 67.01 / 67.36 us |
| A100 | 8 | 4 | 109.49 us |
| A100 | 1 | 0 | 54.60 us |

Three facts follow, and they replace three earlier conclusions:

- The X100/A100 ratio for this loop is **2.97x** at eight threads and **2.60x** at one, not the
  **1.22x** that 86.3 inferred from the clock ratio 2.2/1.8 GHz. The difference is not clock but
  vector width: A100 runs this f32 dot pattern at vlenb=128 and is much slower per element than
  X100 at vlenb=32, by 2.6x even with a single thread and no contention.
- Contention costs **1.09x** on X100 and **1.61x** on A100. That is why 86.2's single 1.70x
  number fits neither cluster's clean behaviour: it is an A100-like ratio recorded against an
  X100-like absolute value, so its provenance cannot be recovered and it should not be reused.
  Nothing depends on it any more.
- **The model's 47.4 us is faster than the 67.5 us the naive bench needs on the same cluster**,
  by 1.42x. The model's GDN path already beats the reference loop it was being compared against.

### 89.3 What this closes

85 accounted for the op as 8.17M token-heads x 47.4 us / 8 threads = 48.4 s against 50.5 s
measured, 4% over, and that accounting never needed a residual. The 1.9x that looked like a
residual was the X100 bench divided by the A100 model: 47.4 / 22.7 = 2.09, versus 47.4 / 67.5 =
0.70 on matched hardware. The correct reading of 85 was that GDN is adequately accounted for, and
the apparent gap was an artifact of the only comparison available at the time.

This retires the open question recorded at the end of 88.2. It also means the plan to recover
17 s from a GDN inefficiency would have found nothing: there is no inefficiency, and the op is
already better than its reference implementation.

The remaining facts about GDN stand and are now better founded:

- 91% of its time is the three row loops and the pair-dot of 84 took the op from 62.5 to 50.5 s
  at bit-exact precision.
- Its 0.125 MAC/byte means it is a state-traffic op, and on A100 that traffic is served at the
  only rate the 1024-bit vector mode offers.
- There is no cluster escape: 87 showed X100/IME1 changes the accumulation result, and 89.2 now
  shows X100 is 2.6x faster for this loop, so the accuracy invariant is also what makes GDN cost
  50.5 s rather than ~19 s. That is the concrete price of the invariant, measured.

### 89.4 Method note for later sections

Any loop-level benchmark in this work is only meaningful if it reports which cluster and which
vlenb it ran at. The two differ by 3x on the same source, which is larger than every optimization
this document has recorded for GDN. Benchmarks should print `sched_getcpu()` and `csrr vlenb`
in their header line.

## 90. MUL_MAT is not a lever, and a measured lesson about in-situ traffic ops

Prompted by 88.5's open item ("MUL_MAT 43.7 s is the only one of the four big ops that has
never been attributed segment by segment"), this section does that attribution and then
follows the one inefficiency it found, which turned out to be unharvestable.

### 90.1 Full op budget at 10k with per-shape attribution

`GGML_OP_PROFILE=1 GGML_OP_PROFILE_SHAPE=1`, `-c 12288 -b 8512 -ub 8512 -n 4 -f /tmp/p10k.txt`:

```
op-profile: total=292544.8ms barrier=14590.2ms (5.0%)
  MUL_MAT_ID       600 calls  68368.5ms  23.4%
  FLASH_ATTN_EXT    50 calls  60139.0ms  20.6%
  GATED_DELTA_NET  150 calls  51984.2ms  17.8%
  MUL_MAT         1955 calls  41724.0ms  14.3%
  MAP_CUSTOM1      200 calls  21919.6ms   7.5%   (expert install)
  SSM_CONV         150 calls   9491.9ms   3.2%
  CONCAT           150 calls   7619.3ms   2.6%
  ADD             2150 calls   4505.1ms   1.5%
  UNARY            850 calls   3547.8ms   1.2%
  MUL              750 calls   3188.7ms   1.1%
  RMS_NORM         955 calls   2305.9ms   0.8%
```

Only 10 of the 40 layers are full-attention; the other 30 are delta-net, which is why
FLASH_ATTN_EXT is 10 large calls (6.01 s each) plus 40 cheap ones, and GATED_DELTA_NET is 30
calls of 1.73 s plus 120 small ones.

MUL_MAT by shape, M = 8511 throughout:

| weight (K x N) | type | calls | time | GMAC/s | /core |
|---|---|---|---|---|---|
| 2048 x 8192 | q4_0 | 40 | 15776.0 ms | 362 | 45.2 |
| 4096 x 2048 | q4_0 | 40 |  8378.6 ms | 341 | 42.6 |
| 2048 x 256  | f32  | 40 |  6593.8 ms |  27 |  3.4 |
| 2048 x 4096 | q4_0 | 30 |  5979.8 ms | 358 | 44.8 |
| 2048 x 512  | q4_0 | 100 |  2988.2 ms | 299 | 37.4 |
| 512 x 2048  | q4_0 | 40 |  1103.0 ms | 325 | 40.6 |

### 90.2 The 4-row kernel explains the q4_0 rows, so weight blocking is not the problem

Every q4_0 row sits at 37-45 GMAC/s per core against the 47.0 GMAC/s per core that 57.4
measured for `hp_m4`. That is 79-96% of the kernel ceiling, so the time is in the kernel's
MAC rate, not in how the matrices are blocked.

The obvious candidate was `gemm_m_stride`: `ime.cpp` sets it to 16 for every prefill shape
(`gemm_n / gemm_m > 64` is false when n <= 8192 and m = 8511), so a weight tile is re-streamed
once per 16 rows. For 2048 x 8192 that is 532 tasks x 9.44 MB = 5.02 GB of weight traffic.
Measured against the op: 5.02 GB at 20.4 GB/s is 0.25 s, or 1.6% of the 15.78 s. Raising the
stride to 64 would cut that to 1.26 GB and could not return more than ~1%. Not run.

### 90.3 The one real outlier is a 27 GMAC/s f32 GEMM

`2048 x 256` f32 takes 6.59 s for only 178 GMAC, 15.8% of MUL_MAT's time for 1.4% of its
work. This is the only MUL_MAT that is not at a kernel ceiling, because f32 weights do not go
through IME2 at all. It is the largest single remaining MUL_MAT item, but recovering it means
a new f32 kernel, not a scheduling change.

### 90.4 CONCAT and SSM_CONV are not bandwidth-bound; the board does 30 GB/s

The per-shape table exposes two ops doing large pure-data movement at a small fraction of
what the hardware can do:

```
CONCAT    f32 w=3x8192 out=8514x8192   30 calls  7403.5 ms   247 ms/call
SSM_CONV  f32 w=8514x8192 out=8192x8511 30 calls  9557.5 ms   318 ms/call
```

Each moves about 558 MB per call, i.e. 2.26 and 1.71 GB/s. This document has used
19.7-20.4 GB/s as "DRAM" since 86.3, and 89.4 warns that those numbers came from X100. So the
first question was whether the A100 cluster can reach them at all. It can, and more
(scripts/copy_bw.cpp, A100, 8 threads, 279 MB buffers):

```
flat memcpy                 18.5 ms   30.20 GB/s
row copy 12B+34044B         25.0 ms   22.32 GB/s
read only (sum)              8.9 ms   31.49 GB/s
```

First-touch cost is not the answer either: timing the very first rep instead of the best of
three gives 19.9 ms versus 18.5 ms, so page faults on a fresh 279 MB buffer cost 1.4 ms.

So CONCAT at 2.26 GB/s is about 10x below what the same byte movement reaches with private
buffers. Two things were then established:

- The CONCAT is a transpose, not a row copy. `ime.cpp` intercepts dim-0 CONCAT and calls
  `spacemit_kernels::rvv::forward_concat`, which already blocks 64x32 through an L1 scratch
  because dst is token-contiguous and src1 arrives channel-contiguous. Congruently, the
  standalone ceiling for that exact transpose pattern is only 3.37-4.24 GB/s
  (scripts/ssm_transpose_bw.cpp), not 22 GB/s.
- Transposing the tile inside L1 first and then storing one contiguous run per channel
  measured 92.1 ms at BT=64/BC=32 against 165.3 ms for the shipped scalar scatter, i.e. 1.79x,
  for identical bytes and identical destination addresses.

### 90.5 The 1.79x did not transfer, and that is the result worth recording

Both forms of the L1 transpose were built and run on the real 10k prefill, and both were
slower than the code they replaced:

| variant | CONCAT | prefill total |
|---|---|---|
| shipped scalar scatter (baseline) | 7409 ms | 289.7 s |
| gather -> scratch -> transpose -> memcpy | 10729 ms | 297.9 s |
| fused gather+transpose -> memcpy | 10134 ms | 296.4 s |
| baseline re-check after reverting both | 8002 ms | 292.9 s |

Both were reverted. Anchors were re-checked at the intermediate step and held, so this is a
pure performance result, not a numerics one; all three anchors were re-run on the reverted
tree as well (A, B and the 10k anchor 35abb48ddafd70f4e11bf3b063dbd7ba).

The last row is there to size the noise: CONCAT's own run-to-run spread on this board is
7409-8002 ms (8%) and prefill totals drift 289.7-292.9 s. The two rejected variants are 34-37%
above the baseline, outside that band, so the direction is solid even though the exact penalty
is not measured to better than a few percent.

The same shape also reads about 1.5x slower in situ than standalone at the *unchanged*
algorithm (247 ms in the model versus 165 ms in the benchmark), which the private-buffer
benchmark cannot explain. The mechanism was not identified and is left open. What the section
does establish is a methodological bound:

- A microbenchmark with private buffers is not a predictor for a 279 MB traffic op inside this
  graph. Two independent variants that were 1.79x faster standalone were 37% slower in situ.
  For ops of this class the A/B has to be the whole-prefill run; the standalone number is only
  useful for setting an upper bound on what is theoretically available.
- Consequently the 6.5 s that "should" be recoverable from CONCAT (7409 -> ~900 ms at 22 GB/s)
  is not reachable, and the honest available range for it was 4.2 GB/s of transpose, i.e.
  about 3.9 s of the 7.4 s, which the two attempts above did not realise.

### 90.6 Effect on the headline

Nothing in this section changes it. MUL_MAT is at 91-96% of the 4-row kernel on every q4_0
shape; the f32 2048x256 op is the only MUL_MAT item with headroom and needs a new kernel; and
the two pure-traffic ops resisted the change that the standalone benchmark recommended.
Prefill remains 289.7 s = 29.4 tok/s with `barrier` at 5.0%.

## 92. Decode is weight-bandwidth bound at 1857 MB/token, and the lm_head is 29% of it

### 92.1 The budget, and the term the earlier dense estimate was short by

Decode op profile, B=1, window 64, `-c 512 -n 96`, 95 eval steps, `GGML_OP_PROFILE=1`:

| op | calls | ms | share |
|---|---|---|---|
| MAP_CUSTOM1 (expert install) | 3880 | 9895 | 40.1% |
| MUL_MAT | 37927 | 6135 | 24.8% |
| MUL_MAT_ID | 11640 | 2799 | 11.3% |
| GATED_DELTA_NET | 2910 | 1514 | 6.1% |
| barrier | — | 1332 | 5.4% |
| CPY | 11640 | 669 | 2.7% |
| CONCAT | 2910 | 646 | 2.6% |
| GET_ROWS | 15714 | 548 | 2.2% |
| SSM_CONV | 2910 | 352 | 1.4% |
| UNARY | 16490 | 322 | 1.3% |

The install is the largest single item at decode, which is the opposite of prefill, where
MUL_MAT_ID and FLASH_ATTN_EXT lead. Decode is not a scaled-down prefill and its budget should
not be inferred from one.

Per shape, the largest single GEMM is not a layer at all:

```
MUL_MAT q6_K w=2048x248144 out=248144x1 calls=41 851.9ms avg=20778.5us
```

That is the output projection. The vocabulary is 248144, so at q6_K the lm_head streams
417 MB per token: 21.3 ms of a 235 ms token, 29% of all weight traffic, and it does not appear
in any per-layer shape. The dense figure used earlier today (874 MB) was short by exactly this
term.

### 92.2 Every GEMV already runs at the DRAM wall

| stream | MB/token | ms/token | GB/s |
|---|---|---|---|
| dense transformer GEMMs | 874 | 43.3 | 20.2 |
| lm_head (q6_K) | 417 | 21.3 | 19.6 |
| experts from slot RAM | 566 | 31.3 | 18.1 |
| **total** | **1857** | **95.9** | **19.4** |

19.4 GB/s is 95% of the 20.4 GB/s DRAM figure. So MUL_MAT at B=1 has no kernel headroom: it is
a pure streaming problem and the kernels are already at the memory wall. This withdraws the
"13.5 GB/s, ~30 ms available" reading taken earlier, which divided the dense byte count by the
MUL_MAT time while leaving the lm_head out of the numerator. With it in, the same ops are at
20.0 GB/s.

### 92.3 The floor

1857 MB / 20.4 GB/s = 91 ms = 11.0 tok/s. 20 tok/s would need 1857 MB in 50 ms = 37 GB/s,
which is above the 31.5 GB/s read-only ceiling measured in §90 and 1.8x what every GEMV here
actually achieves. So 20 tok/s is not reachable at B=1 for this model and quantisation. 11
tok/s is the wall; the rest of the present budget is install latency and the non-GEMM ops.

### 92.4 The install is compulsory misses, not a cache-sizing problem

Bank sweep, `-c 512 -n 96`, steady state, consecutive runs:

| slots/layer | bank | miss/token | ms/token |
|---|---|---|---|
| 48 | 1920 | 38 | 249.2 |
| 64 | 2560 | 21 | 233.4 |
| 96 | 3840 | 21 | 234.2 |
| 128 | 5120 | 21 | 237.5 |

Hit rate saturates at 64 slots/layer: 96 and 128 buy back no misses and only cost RAM, which is
why they are flat to worse. The 21 misses are compulsory. Each is one 1.6875 MiB random read.

The device ceiling was measured directly with `dd iflag=direct`, which bypasses the page cache:
790 MB/s sequential, 936 MB/s at 1.6875 MiB blocks. The install achieves 610-640 MB/s, i.e.
68-81% of the device. The read path is not where the remaining time is either.

### 92.5 Falsified: barrier parking. The 30x was a log-scaling misread

The install reported 64 ms of wall clock per step against 1.8 ms of pread, which reads as CPU
starvation: `ggml_barrier` is a bare spin loop, `MAP_CUSTOM1` runs the install on thread 0 only,
so threads 1..7 spin through the whole install and the 4 I/O threads get one core.

That reading was wrong. `pread_wall` and `bytes` are per-step; `inst` and `readall` accumulate
over `span=32`. Divided out they agree (56 ms of pread inside a 64 ms install) and the install
is I/O bound. Patching `ggml_barrier` to spin, then `sched_yield`, then `nanosleep` measured
235.2 ms against 237.4 ms for the pure spin: no effect, reverted. The lesson is to check `span`
before dividing anything out of that log line.

### 92.6 The next-layer prefetch was off by default; turning it on is worth 6.5%

Measured with alternating arms so page-cache warming cannot produce the difference:

| arm | ms/token | miss | install |
|---|---|---|---|
| off | 235.4 | 21 | 66 ms |
| on | 218.8 / 221.3 | 16 | 49-53 ms |

The mechanism is not a prediction hit. `take()` reports `pfhit=0` in both arms, so the armed
results are never handed back to the main path. What the worker does is install predicted
experts into the target layer's own LRU window, which widens it from 64 to 72 slots (64 cache
plus 8 reserved) and converts 5 of the 21 misses into ordinary hits. miss 21 -> 16 is the whole
gain.

Depth is not a lever: 1, 2, 4 and 8 all measured 218-224 ms with the same 72-slot window. In the
current parser the value after `=` is only a boolean; depth comes from
`LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH`, default 8.

Two harness mistakes are worth recording because they each produced a wrong conclusion:

- A 10k run with `-b 8512 -n 4` returned a wrong hash and looked like a numerics regression.
  The anchor C command is `-b 10240 -ub 10240 -n 32` with `LLAMA_MOE_IO_THREADS=2` and no
  `-fit off`. At the correct arguments the patched build returns `35abb48d...`.
- Two 10k prefills ran concurrently because a polling command re-issued the launcher. That OOM
  killed one run and left the others at 447 / 2341 ms, which looked like the prefetch change
  costing memory. It was self-inflicted. With one run at a time the change is memory-neutral
  here (`available` 10.6 GB after the runs).

An earlier attempt at the same default also had the window restore wrong: it set the depth to 1,
which shrinks the window to 65 slots and gives up the very effect being bought. The shipped form
leaves the depth at 8 and only flips the default.

### 92.7 What is left

220 ms = 96 GEMM (at the DRAM wall) + 50 install (device-bound) + 16 GDN + 14 barrier + 7 CPY +
7 CONCAT + 6 GET_ROWS + rest. Hiding the install completely would give about 170 ms = 5.9 tok/s.
The 11 tok/s wall needs the ~50 ms of install and ~25 ms of small ops to both go to near zero,
and neither is a kernel problem.

### 92.8 TCM, observed but not a decode lever

With TCM left enabled the run hung: 7:58 elapsed, no output, all 8 blocks held. `spacemit-tcm-smi`
also shows blocks leaking into `busy` from dead PIDs after a kill; `spacemit-tcm-smi -c` returns
them to 8/8. The 8 blocks total 3 MiB, which is irrelevant to a stream that moves 1.86 GB per
token, so this is recorded as an observation rather than a lead. All decode numbers above are
under `SPACEMIT_DISABLE_TCM=1`.

### 92.9 Effect on the headline

Decode moves 235.4 -> ~220 ms, i.e. 4.25 -> 4.55 tok/s. The target of 20 tok/s is out of reach
at B=1: 92.3 puts the wall at 11 tok/s and the current distance to it is install latency plus
small ops, not GEMM efficiency.

## 93. The DRAM ceiling was the wrong one, and decode was leaving 35% of it on the table

### 93.1 Resolving 20.4 against 30.2

§92.2 divided the decode stream by 20.4 GB/s and reported 19.4 GB/s as "95% of DRAM, so the
GEMV has no headroom". §90 had measured a 30.2 GB/s copy and a 31.5 GB/s read on the same
cluster. Both cannot be the ceiling, and the answer decides whether decode has 0% or 50% of
room, so it was measured directly with `scripts/copy_bw_size.cpp`, which runs the same read and
copy at working-set sizes from 1 MiB to 512 MiB:

| MiB | read GB/s | copy GB/s |
|---|---|---|
| 1 | 23.46 | 13.89 |
| 4 | 20.71 | 11.39 |
| 32 | 18.78 | 11.04 |
| 128 | 19.27 | 10.82 |
| 512 | 19.62 | 11.59 |

The read curve is flat from 1 MiB, which is resident in the 4 MB L2, all the way to 512 MiB.
A flat curve that ignores the cache says the limit is one core's load pipeline, not memory.
So the single-stream number is not the bus.

`scripts/copy_bw_mt.cpp` then measured the aggregate over N threads reading disjoint slices of
one 512 MiB buffer, three runs each, reproducible to within a few percent:

| threads | aggregate GB/s |
|---|---|
| 1 | 19.8 |
| 2 | 29.7 |
| 3 | 17.7 |
| 4 | 29.8 |
| 5 | 23.4 |
| 6 | 24.0 |
| 7 | 20.5 |
| 8 | 23.2-25.1 |

The aggregate ceiling is **29.8 GB/s**, reached with 2-4 streams. (The non-monotonic shape is
reproducible across runs; 2 and 4 pair up on the memory channels and 3 and 5-8 do not, which is
worth knowing but was not chased further.)

That retires 20.4 GB/s as the yardstick for this op class and explains §90's 30.2. It also
means §92.2's conclusion was wrong in direction: every decode GEMV at 19.4 GB/s was at **65%**
of what the memory system delivers, not 95%.

### 93.2 Decode was over-threaded

Since 8 streams measure below 4, the obvious in-situ question is whether the 8 decode threads
are oversubscribed. Whole-run A/B, the only method §90.5 allows for this op class, with
`-tb 8` fixed so prefill keeps all cores, `-c 512 -n 96`, three alternating reps:

| decode threads | ms/token (3 reps) | mean |
|---|---|---|
| 8 | 220.09 / 220.71 / 222.36 | 221.05 |
| 6 | 208.01 / 207.20 / 207.53 | **207.58** |
| 4 | 207.74 / 209.27 / 209.23 | 208.75 |

**6.1% for two fewer threads.** The attribution says where it comes from: MUL_MAT is 69.7 ms at
8 threads, 62.5 at 6, and 60.0 at 4, while the expert install is unchanged. So the single-token
GEMV streams its weight rows faster with fewer threads; a decode pass is bandwidth bound and
the extra threads queue against the memory system instead of adding useful work. They also stop
competing with the MoE install's IO helpers, which run concurrently with compute.

Thread count does not change per-output accumulation order (rows are partitioned, not reduced),
so this is numerically free, and the anchors confirm it.

### 93.3 Shipped as a default, not a flag

`llama-context.cpp` now caps the decode thread count by two cores when at least 8 were asked
and the expert stream is active. The condition uses `!batched`, so it can only apply to the
single-token path; prefill goes through `n_threads_batch` and never enters the branch.

Default-path verification with no `-t` and no `-tb`: **208.35 / 206.24 ms/token**. All three
anchors re-verified on the changed tree:

```
A 538a01ea67932df3700293ec90255be0
B 9df75ffe92613a3f028587a53f6e69da
C 35abb48ddafd70f4e11bf3b063dbd7ba
```

### 93.4 Corrected decode floor

1857 MB/token against the measured 29.8 GB/s aggregate, not the 20.4 nominal:

    1857 MB / 29.8 GB/s = 62.3 ms = 16.0 tok/s

So the wall is 16 tok/s, not the 11 recorded in §92.3, and 92.3's "95% of DRAM" reading is
withdrawn. 20 tok/s still needs 37.1 GB/s, which is 24% above the measured aggregate ceiling,
so it remains out of reach at B=1 for this model and quantisation, but by a quarter rather than
by a factor of two.

Current state: 235.4 -> 207 ms/token over this session (prefetch default-on 235.4 -> 221, then
the thread cap 221 -> 207), i.e. 4.25 -> 4.83 tok/s. The remaining budget is the same 96 ms of
GEMM, now at 65% of the memory system rather than at its edge, plus 50 ms of install, 16 ms of
GDN, 14 ms of barrier and ~25 ms of small ops. The GEMM gap is the largest single number left
and it is a kernel-shape question, not a cache or scheduling one.

### 93.5 IME2 was never disabled

Checked while looking for the matrix engine, because §57.4 recorded "no matrix engine here (TCM
unavailable)". That conclusion was about the kernel family, not the engine. All eight
`SPACEMIT_RISCV_COMPILER_SUPPORT_*` probes in the build cache are 1, so `RISCV64_SPACEMIT_IME2`
is defined and the IME2 branches are live; `use_ime2` is chosen from the core arch (a100), not
from TCM, and `use_tcm` gates only the TCM buffer pool. The kernel that path selects for q4_0,
`ime2::gemm_kernel_i8i4_hp`, dispatches to the same `hp_m4` / `hp_m1` pair measured at 47.0 and
18.1 GMAC/s/core. So there is no dormant engine to unlock and TCM is not a prerequisite, which
settles that lead as closed.

## 94. Decode steady state is 174 ms, and the install was a warmup artifact

### 94.1 The window warms up over ~200 tokens

§92 profiled 95 tokens and §93 measured A/B over 96, and both treated the expert install as a
standing per-token cost of ~50 ms. Running the same setup with `LLAMA_MOE_LOG_EVERY_STEP=1` for
320 tokens shows the install decaying by more than an order of magnitude:

| step | miss/token | install |
|---|---|---|
| #32 | 56 | 157.7 ms |
| #64 | 14 | 46.8 ms |
| #128 | 9 | 22.8 ms |
| #256 | 4 | 6.8 ms |

The per-layer decode window is an LRU over the 384 experts, so early tokens are filling it.
At steady state the install is ~7 ms/token and `MAP_CUSTOM1`, which §92 reported as 40.1% of
decode, is **0.81 ms/token (0.5%)**. Every decode number in §92 and §93 that was measured over
~96 tokens includes this warmup and is therefore pessimistic.

Steady state measured directly, `-c 512`, prompt of 8 tokens, 320 generated:

    175.86 ms/token = 5.69 tok/s

Not the 4.83 reported at the end of §93, which was a warmup average.

### 94.2 Steady-state attribution, by differencing two whole-run profiles

`GGML_OP_PROFILE` accumulates from process start, so one profile cannot separate warmup from
steady state. Running the same setup at n=96 and n=320 and differencing gives the marginal cost
of tokens 97..320, which is the steady state (`scripts/prof_diff.py`):

| op | ms/token | calls/token | share |
|---|---|---|---|
| MUL_MAT | 59.32 | 430 | 38.6% |
| MUL_MAT_ID | 23.68 | 120 | 15.4% |
| MAP_CUSTOM2 | 20.82 | 39 | 13.5% |
| GATED_DELTA_NET | 13.35 | 30 | 8.7% |
| CONCAT | 8.84 | 30 | 5.8% |
| CPY | 6.27 | 120 | 4.1% |
| GET_ROWS | 4.73 | 162 | 3.1% |
| SSM_CONV | 4.52 | 30 | 2.9% |
| UNARY | 3.32 | 170 | 2.2% |
| FLASH_ATTN_EXT | 2.81 | 10 | 1.8% |
| ARGSORT | 1.99 | 79 | 1.3% |
| MAP_CUSTOM1 (install) | 0.81 | 1 | 0.5% |
| profiled sum | 153.77 | | |
| barrier | 7.8 | | |
| host (sampling, not in graph) | ~13 | | |

### 94.3 The thread cap holds at steady state, slightly smaller

§93's 221 -> 207 was measured inside the warmup zone, so it was re-run at n=320 with the cap
made switchable (`LLAMA_DECODE_THREAD_CAP=0`), two reps each:

| arm | ms/token | mean |
|---|---|---|
| 8 threads | 182.41 / 184.50 | 183.46 |
| 6 threads (cap on) | 174.96 / 173.83 | **174.40** |
| 4 threads | 177.64 / 178.99 | 178.32 |

**-4.9% at steady state**, and 6 beats 4, so capping at 6 rather than lower is right. The cap is
kept as shipped.

### 94.4 The prefetch is net positive, and its cost is visible

With the cap on, n=320, whole-run totals including warmup:

| arm | ms/token | process MAP_CUSTOM1 | process MAP_CUSTOM2 |
|---|---|---|---|
| prefetch on | 175.39 | 2.6 s (399 calls) | 10.4 s (12441 calls) |
| prefetch off | 186.85 | 17.7 s (12840 calls) | — |

With the prefetch on, `process()` runs inside MAP_CUSTOM2 and the deferred install lands in
MAP_CUSTOM1; with it off, everything is in MAP_CUSTOM1. Combined cost of slot resolution plus
install is 13.0 s with the prefetch and 17.7 s without, i.e. **14.7 ms/token saved**, which
matches the 11.5 ms/token measured end to end. So the prefetch earns its keep at steady state
too, though the margin is now small because the install it hides is only ~7 ms.

### 94.5 What is actually left: per-op dispatch on tiny tensors

Grouping the steady-state budget by size rather than by op:

| op | bytes moved | time/call | rate |
|---|---|---|---|
| CONCAT 3x8192 -> 4x8192 | 128 KB | 298 us | 0.43 GB/s |
| CPY 128x128 -> 524288 | 64 KB | 176 us | 0.36 GB/s |
| UNARY 4096x1 | 16 KB | 183 us | 0.09 GB/s |
| SSM_CONV 4x8192 -> 8192 | 128 KB | 146 us | 0.88 GB/s |

Every one of these moves under 256 KB and takes 150-300 us, so the cost is not the data. They
total 32.75 ms/token, 19% of decode, plus 7.8 ms of barrier. A single-token pass dispatches
about 400 such ops per token, and each pays thread wakeup plus a barrier, so the arithmetic is
dispatch overhead rather than bandwidth.

That is the only remaining structural target in decode that is not already at a measured wall:
MUL_MAT is at 21.8 GB/s (91% of what 6 plain streams achieve, 73% of the 29.8 aggregate),
MUL_MAT_ID at 23.9 GB/s (80%), the install is down to 7 ms, and GDN is bit-exactness-bound.
Even collapsing all 33 ms of dispatch overhead would leave 141 ms = 7.1 tok/s, so 20 tok/s
remains out of reach at B=1 and the honest decode ceiling is ~16 tok/s.

### 94.6 Corrections to 92 and 93

- 92.1's "MAP_CUSTOM1 40.1%" and "install is the largest item" are warmup artifacts; at steady
  state the install is 0.5% and MUL_MAT leads at 38.6%.
- 92.6's 235.4 -> 220 prefetch delta was measured in the warmup zone. At steady state the
  prefetch is worth 11.5 ms/token (175.4 vs 186.9), not 15.4.
- 93.2's 221 -> 207 thread-cap delta is 183.5 -> 174.4 at steady state.
- The end-of-session decode figure is **174 ms/token = 5.73 tok/s**, measured at n=320 with the
  thread cap and prefetch both on, not the 207 ms warmup average.

All three md5 anchors were re-verified on the tree that produced these numbers.

### 94.7 Correction: the small ops are not all dispatch overhead

94.5 claimed 33 ms/token of dispatch overhead because those ops "move under 256 KB". That was
wrong for half of them: I read the element counts as bytes. With the sizes computed properly,
`CPY 524288` and `GET_ROWS 524288` each move 2.1 MB per call at 11.9 and 13.7 GB/s, which is a
normal rate, not dispatch overhead.

| op | MB/call | us/call | GB/s | ms/token |
|---|---|---|---|---|
| CONCAT 3x8192 -> 4x8192 | 0.13 | 298.2 | 0.44 | 8.95 |
| SSM_CONV 4x8192 -> 8192 | 0.03 | 146.0 | 0.22 | 4.38 |
| UNARY 4096 -> 4096 | 0.02 | 183.4 | 0.09 | 1.83 |
| UNARY 8192 -> 8192 | 0.03 | 32.2 | 1.02 | 0.97 |
| CPY 524288 | 2.10 | 176.0 | 11.92 | 5.28 |
| GET_ROWS 524288 | 2.10 | 153.2 | 13.69 | 4.60 |

So the genuinely slow set is CONCAT, SSM_CONV and the 4096-wide UNARY, totalling 15.2 ms/token
rather than 33. The rest of that group is already moving data at 12-14 GB/s, and the most it
could return by reaching MUL_MAT's 21.5 GB/s is about 4 ms.

CONCAT's 298 us for a 131 KB output is 8192 channels read at a 32 KB stride, i.e. one cache or
TLB miss per channel at roughly 36 ns each, which matches the measured time. That is a layout
property of the tensor it reads, not a loop the kernel can block its way out of, and it is the
same class of op that resisted in-situ optimisation in §90.5 twice. Left alone.

## 95. The two targets are provably out of reach on this board, and by how much

### 95.1 Prefill: 200 tok/s needs more than the best kernel it has

Ten-thousand-token prefill, measured this session with per-shape profiling: 296.55 s for 8511
tokens = **28.7 tok/s**. Of that total, the two GEMM ops are 110.0 s (37%).

The arithmetic bounds come from the same profile:

- 20.85 TMAC of work in the 42.6 s that 200 tok/s allows = **490 GMAC/s aggregate, 61.2
  GMAC/s/core**.
- The best q4_0 kernel measured on this cluster is `hp_m4` at **47.0 GMAC/s/core**, and the
  dense MUL_MAT in this very profile achieves 45.2 GMAC/s/core, i.e. 96% of it. Applying 47.0
  to every MAC in the graph gives 55.5 s = **153.5 tok/s**, which is the ceiling for q4_0 on
  eight A100 cores at 100% kernel efficiency, before accounting for attention, GDN, SSM_CONV,
  concat or the expert install doing any work at all.
- Even with **both GEMM ops deleted entirely**, the remaining 186.6 s is **45.6 tok/s**.

So 200 tok/s requires sustaining 61.2 GMAC/s/core across the whole graph, 30% above the best
kernel measured here, on ops that are not GEMM. It is not reachable by tuning.

### 95.2 Decode: 20 tok/s needs more bandwidth than the memory system has

1857 MB of weights per token at B=1. 20 tok/s allows 50 ms, which requires 37.1 GB/s against a
measured aggregate ceiling of 29.8 GB/s (§93.1). At MUL_MAT's actual 21.5 GB/s the weights
alone take 86.4 ms, before 90 ms of everything else. The honest decode ceiling is ~16 tok/s and
the current 174 ms = 5.73 tok/s.

### 95.3 MUL_MAT_ID is at the `hp_m1` ceiling, measured

Per-shape at 10k, the two MoE shapes and the largest dense shape:

| shape | calls | time | MAC | GMAC/s/core |
|---|---|---|---|---|
| MUL_MAT_ID q4_0 2048x512 | 80 | 45.21 s | 5.71 TMAC | 15.7 |
| MUL_MAT_ID q4_0 512x2048 | 40 | 22.98 s | 2.86 TMAC | 15.7 |
| MUL_MAT q4_0 2048x8192 (dense) | 40 | 15.79 s | 5.71 TMAC | 45.2 |

MoE runs at 15.7 GMAC/s/core, which is 87% of `hp_m1`'s standalone 18.1, while dense runs at
45.2, which is 96% of `hp_m4`'s 47.0. The 68.19 s is therefore the `hp_m1` path used
deliberately, not a scheduling or tiling failure, consistent with §81: in the hp layout the
four-row scale is a vmadot operand, so batching independent expert rows costs four times the
vmadots and returns nothing.

The reward if that were solvable is concrete: 8.57 TMAC at 45.2 instead of 15.7 would be
23.7 s, i.e. 44.5 s off a 296.6 s prefill (15%). It needs a new hp MoE kernel with per-row
scales in separate vmadot operands, which is assembly work with no measured basis yet.

### 95.5 Correction: the m4 layout already carries per-row scales

The last sentence of 95.3 is wrong, and checking it turned up a usable lever. The `hp_m4`
packing already stores four independent row scales per K32 subblock; the layout comment in
`ime2_kernels.cpp` states it directly:

```
each K32 subblock is 136B:
    8B   = 4 x fp16 row scales
    128B = 4 x int8[32] row payloads
```

So the four rows of A do not share a scale, there is no per-row vmadot penalty to pay, and no
new kernel is needed. On top of that, `quantize_a_4row_i8_hp_perrow` is already in the tree
(`rvv_kernels.cpp:2410`, with a self-check that prints `scales_bad/payload_bad/asum_bad`), but
it has **no callers**: it is dead code left from an earlier session.

There is also a cheaper option than the per-row packer. The dense MUL_MAT path uses the
*shared-scale* `quantize_a_4row_i8_hp`, and the 10k anchor passes with it, so four tokens
sharing a quantization scale is already inside tolerance for this model. MoE could reuse that
exact packer, which means two independent candidate wirings, one of which is provably
anchor-safe in the dense context.

The blocking work is therefore mechanical, not numerical:

1. The MoE A-quantisation pass fills `quant_a_buffer` per row via `quantize_a_row_i8_hp`; it
   would need to emit 4-row-packed blocks for rows of the same expert instead.
2. The per-row loop at `ime.cpp:884` calls `gemm_kernel(..., count_m=1, ...)`; that would need
   to become `count_m=4`, which dispatches straight into `hp_m4` with no kernel change.
3. `hp_m4` writes `c_ptr` with `ldc`, so four consecutive rows of one expert need a small
   scratch and four copies out to their scattered `dst` rows.

Expected payoff is the 44.5 s computed in 95.3. It is not attempted in this session; it is
written down here so the next step starts from the corrected mechanism rather than from "write
new assembly".

### 95.6 TCM deadlocks the prefill, reproducibly

All numbers in this session are under `SPACEMIT_DISABLE_TCM=1`. Since §90 recovered the TCM
blocks to 8/8 the obvious question is whether the TCM fast paths in `ime.cpp` are worth using,
so 10k prefill was run with TCM enabled:

- The 10k run reached `prefill #1 tok=2` after 859 MiB of expert reads, then stopped making
  progress. It held all 8 blocks (`available_blocks=0/8`) with no output for over 9 minutes,
  against a clean-tree baseline of 296 s.
- The same hang occurred in §92.8 before the blocks had been released, so this is the second
  observation of the same failure rather than a stale-block artifact.

`spacemit-tcm-smi -c` returns the blocks to 8/8 after killing the process. TCM therefore buys
nothing here and costs a hang, so `SPACEMIT_DISABLE_TCM=1` stays for every measurement and the
TCM-dependent fast path in the MoE loop is not reachable in practice.


### 95.4 What this changes about the goal

Nothing about the deliverables: findings are updated with every measurement, the patch is
synchronised, commits are pushed to `spacemit-comp v47-35b-a3b`, and precision is intact on all
three anchors. But the two numeric targets should be treated as unreachable on this hardware at
Q4_0 with this precision invariant, rather than as goals awaiting more tuning. The remaining
honest work is kernel construction (an hp MoE kernel, better attention GEMM issue), not
configuration or scheduling.





## 96. The decode default had the expert window switched off

### 96.1 What the numbers said first

Decode was being reported at 275 ms/token, well above the 175.86 ms steady state in §94. The
difference is not drift: with the current tree, the per-layer decode window never turns on.

```
$ ... --moe-slot-bank 640 --mmap -c 2048 -n 320 -p "The capital of France is"
[moe-ssd] decode-cache: off（模型侧未开启窗口；未设置时按 bank 尝试 64，装不下则关闭）
```

The attribution is in the per-token counter (`span=1`), and it is unambiguous: decoding on the
shared bank misses **425 experts per token** of the 320 expert instances the token needs, i.e.
the same experts are evicted and re-installed more than once per token, and the runtime re-reads
**717 MB per token** from the expert files. A `LLAMA_MOE_SKIP_READ=1` run separates that from the
compute: 274.81 ms/token with reads against 159.39 ms/token without, so **115 ms of every decode
token was expert I/O**, 42% of the token time.

### 96.2 Why the window was off

§74 had already made 64 the default, and it works — the log shows 72 slots per layer when the
environment variable is set. The default path is defeated by one line in the same function, which
derived the width from the *shared bank*:

```c
const int32_t fit  = params.moe_slot_bank / n_moe;   // 640 / 40 = 16
const int32_t want = std::min<int32_t>(64, fit);     // 16
if (want < 32) { return 0; }                         // window off
```

That treats each layer's window as a carve-out of the shared bank. It is not: since the decode
tensors became per-layer views, every layer owns its own slot space, and the bank size says
nothing about whether a 64-slot window fits. With the benchmark bank of 640 the gate computed 16,
fell under its own 32 floor, and turned the window off — so the §74 default was reachable only by
setting the environment variable by hand, which is why §94 measured 175.86 ms while the default
configuration ran at 275.4 ms.

### 96.3 Window widths, measured

Same command, same seed, 319 decode steps, only the window differs:

| window | layout | ms/token | tok/s | miss/token | expert re-read |
|---|---|---|---|---|---|
| off (shared bank 640) | one 640-slot bank for 40 layers | 275.4 | 3.63 | 425 | 717 MB |
| 32 | 40 slots x 40 layers | 225.9 | 4.43 | 171 | 288 MB |
| **64** | **72 slots x 40 layers** | **169.5** | **5.90** | **28.7** | **48 MB** |

The default is now 64 unconditionally. Fit is already settled downstream: the bind step logs
`绑定失败，回退到共享 bank` and falls back when the per-layer tensors do not allocate, so a board
that cannot hold 40 x 72 slots loses the window rather than failing.

Remeasured with the new default on the same command: **172.74 ms/token = 5.79 tok/s**, against
275.4 ms/token before the change. That is 1.59x on decode with no kernel change at all.

### 96.4 The I/O ceiling moved, the compute ceiling did not

At 48 MB/token of expert reads the I/O is no longer what bounds decode; 169 ms is now compute and
the small ops of §94. The bandwidth floor from §93 is unchanged at 62.3 ms (1857 MB at
29.8 GB/s), so decode still has 2.7x of headroom, but it is now headroom in `MUL_MAT` issue
efficiency and the ~90 ms of non-GEMM ops, not in expert streaming.

### 96.5 The four-row MoE path, wired and rejected

§95.5 proposed promoting `MUL_MAT_ID` from `hp_m1` to `hp_m4` by feeding four rows per call, on
the reading that `hp_m4`'s layout already carries four independent fp16 row scales. That reading
is wrong, and wiring it end to end is what shows it.

The wiring is three changes in `ime.cpp`: pack four rows with `quantize_a_4row_i8_hp`, call
`gemm_kernel(..., count_m = 4, ...)` so the dispatcher selects `hp_m4`, and scatter the four
output rows back to their own `dst` rows (rows of one expert are scattered tokens, so they are
not evenly strided and cannot share an `ldc`). With `LLAMA_MOE_M4=1`:

| check | `LLAMA_MOE_M4=0` | `LLAMA_MOE_M4=1` |
|---|---|---|
| standard prompt, `-n 60` | `538a01ea67932df3700293ec90255be0` | `538a01ea67932df3700293ec90255be0` |
| masked 435-word prompt, `-ub 1024 -n 32` | `9df75ffe92613a3f028587a53f6e69da` | `bd60c55a27429d56aece138f62b7c981` |

Anchor A holds because a five-token prompt never forms a four-row group; anchor B does form one
and breaks, which is the same failure §25.3 recorded from the other side. The mechanism is in
`quantize_a_4row_i8_hp`, which sets one scale per 32-wide subblock from the maximum over the four
rows, and in the kernel, which reads that single scale with `flh fa0, 0(t6)` and applies it to all
four accumulators. The four-scale storage in the layout is capacity, not use.

The candidates for making it usable were checked and do not exist yet:

- `quantize_a_4row_i8_hp_perrow` (`rvv_kernels.cpp:2410`) produces genuine per-row scales, and
  `grep` finds **zero consumers** — no kernel reads them.
- there is no `hp_m2`: the hp dispatcher has only `count_m >= 4` -> `hp_m4` and the one-row
  `hp_m1`, so there is no half-width precision-safe step either.

Making m4 precision-safe therefore needs a rewritten inner loop with four packed scale operands
and four scale-product chains — the open item §25.3 named, not the wiring §95.5 hoped for. The
wiring was reverted; the tree is byte-identical to the recorded patch
(`f4c1bae`), and no `LLAMA_MOE_M4` code remains.

### 96.6 No kernel uses the matrix engine

The reason `hp_m4` tops out at 47.0 GMAC/s/core is visible in one search: across the whole
SpacemiT backend there is not a single use of the IME2 **matrix** instructions. Every GEMM is the
vector dot-product path (`vmadotsu.hp` / `vmadotu.hp`). 47.0 GMAC/s/core at 1.8 GHz is 26
MAC/cycle/core, which is a vector engine's realistic issue rate, not a matrix engine's. The
200 tok/s target needs 61.2 GMAC/s/core (§95.1), above the measured vector peak, so the only route
left is to use the matrix engine that the existing kernels ignore.

### 96.7 State after this section

| | before | after |
|---|---|---|
| decode, 320-step average | 275.4 ms = 3.63 tok/s | **172.7 ms = 5.79 tok/s** |
| decode, steady state | 175.86 ms (§94) | 169.5 ms measured with window 64 |
| 10k prefill | 296.55 s = 28.7 tok/s | 286.0 s = **29.76 tok/s** |
| anchor A / B / C | `538a01ea` / `9df75ffe` / `35abb48d` | unchanged, all three |

Both numeric targets remain out of reach for the reasons in §95: 200 tok/s needs a matrix-engine
kernel that does not exist, and 20 tok/s decode needs 37.1 GB/s against a measured 29.8 GB/s
ceiling. The improvement in this section is real and free, and it moves decode further along the
part of the gap that was never hardware.

## 97. Steady-state decode after the window fix

Re-profiled with the window on (`GGML_OP_PROFILE=1` at `-n 96` and `-n 320`, differenced, so the
warmup is subtracted and what is left is the marginal per-token cost):

```
total  96=21661ms  320=56654ms  delta=34994ms  -> 156.2 ms/token
barrier                                         -> 8.4 ms/token

op                 ms/token   calls/tok   share
MUL_MAT               56.75       430.0   38.4%
MUL_MAT_ID            23.44       120.0   15.9%
MAP_CUSTOM2           17.75        39.0   12.0%
GATED_DELTA_NET       14.37        30.0    9.7%
CONCAT                 9.07        30.0    6.1%
CPY                    5.82       120.0    3.9%
GET_ROWS               4.78       162.0    3.2%
SSM_CONV               4.53        30.0    3.1%
UNARY                  3.36       170.0    2.3%
FLASH_ATTN_EXT         2.81        10.0    1.9%
ARGSORT                1.96        79.0    1.3%
profiled sum         147.85 + 8.4 barrier = 156.2
```

Against §94, which was taken on the same code path but through the window env, the shape is
similar and the total is lower. What changed is the interpretation of `MAP_CUSTOM2`: at 29 misses
per token there is no longer a large prefetch wait inside it, so its 17.75 ms over 39 calls
(0.46 ms each) is bookkeeping on the compute thread, not I/O. Expert reads are now ~29 x 1.77 MiB
= 51 MB/token, which at page-cache speed is order 10 ms of the 156.

The two GEMMs are at the bandwidth limit and should be left alone: `MUL_MAT` moves
874 MB of dense weights plus the 417 MB `lm_head` in 56.75 ms (22.8 GB/s), `MUL_MAT_ID` moves
566 MB of slot-resident experts in 23.44 ms (24.1 GB/s), both against the 29.8 GB/s aggregate
ceiling of §93. The remaining 75 ms is all non-GEMM, and that is where the next work is:
`MAP_CUSTOM2` (17.75), `GATED_DELTA_NET` (14.37), `CONCAT` (9.07), and the CPY/GET_ROWS/SSM_CONV/
UNARY group (18.5).

At 156.2 ms the bandwidth floor of 62.3 ms is still 2.5x away, but every millisecond of it is now
in ops that are neither weight-streaming nor expert I/O.

## 98. Speculative decoding re-measured with the window on, and why it still loses

§61 and §30.2 measured DSpark against a 303 ms/token baseline, taken when the per-layer
decode window was still off. That configuration missed 425 experts per token and re-read
717 MB, and speculation's entire argument was that a wide verification batch shares experts
and amortises exactly that traffic. The window removed the traffic (29 misses, 48 MB/token),
so the mechanism had to be re-measured rather than inherited. Same binary, same prompt,
temperature 0, window 64 on by default.

### 98.1 The result: still 2.67x slower

| arm | short prompt `-n 32` | open prose `-n 128` |
|---|---|---|
| no draft | 3.1 t/s | 3.2 t/s |
| D=2 | 1.3 t/s | 1.4 t/s |
| D=4 | 1.2 t/s | 1.2 t/s |
| D=8 | 1.0 t/s | 0.8 t/s |

(`-n 32` includes the cold start, so these are not comparable to the 5.79 tok/s steady-state
figure; they are comparable across rows of this table.)

The draft is accepted, the numbers are deterministic, and the anchors hold. Speculation is
simply slower.

### 98.2 First hypothesis, falsified by its own test

The `[K+1, 2]` batch pattern in the D=8 log showed `hit=0` and `unique/l` rising from 14 to
37, which looked like the verification batch leaving the window: `LLAMA_MOE_WINDOW_MAX_ROWS`
defaults to 1, so any width above 1 takes the shared prefill view, and that path calls
`clear_layer_cache()` on every layer it touches. Forcing `LLAMA_MOE_WINDOW_MAX_ROWS=8` made
the log say `窗口覆盖批宽 1..8（投机验证也走窗口）` and the hit counts confirm the window
works (`hit=864/948/786`, misses 100-240 against 3000+ without):

| arm, rows=8 | prose |
|---|---|
| no draft | 3.2 t/s |
| D=4 | 1.2 t/s |

Unchanged. Window coverage is not the reason, so this section does not claim it.

### 98.3 What actually costs

Per-round expert traffic, from the rows=8 D=4 run:

```
tok=2  unique/l=13  miss=31   bytes=52MiB     (window hits, tiny)
tok=5  unique/l=25  miss=129  bytes=218MiB
tok=5  unique/l=26  miss=108  bytes=182MiB
tok=5  unique/l=24  miss=185  bytes=312MiB
tok=5  unique/l=27  miss=139  bytes=235MiB
```

Baseline B=1 moves 48 MB per emitted token. A speculative round moves 52 + 218-405 = 270-460
MB for the same one emitted token, i.e. **5.6x to 9.6x the expert bytes**, because the union
of experts touched grows from 8 per layer to 21-27 per layer. Those bytes are not amortised
over the round: the round emits one token, so the extra experts are pure added traffic.

Three costs add up and only one thing pays:

- **Pays**: the weight stream is shared across the K+1 positions, so a 5-position pass costs
  less than five 1-position passes. Real, but bounded here: dense `MUL_MAT` is 38% of a
  token, so at most that fraction can amortise.
- **Costs**: the MoE expert union grows with batch width (8 -> 25 experts per layer), the
  draft model runs K forward passes of its own 230 MB, and acceptance is close to zero.
- **Net**: 3.2 -> 1.2 t/s.

### 98.4 The break-even arithmetic

A round that takes `C_round` and emits `1 + acc` tokens beats a baseline token of `C1` only if
`C_round / (1 + acc) < C1`. The measured round costs about 2.7x a baseline token, so break-even
needs `acc >= 1.7` accepted drafts. Measured acceptance on prose is 0-1 and the `[K+1, 2]`
batch widths say the round almost always emits one token.

This matches §30.2 from the other direction: draft 1 is already break-even (2.9 vs 2.9), and
the crossover sits there. Speculation pays only where acceptance is near 1, which §30.2
measured on the Paris prompt (10 drafts, 9 accepted) and not on ordinary continuation.

The reason the shape is unfavourable **for this model in particular** is the MoE. Speculative
decoding amortises a per-pass constant — the weight stream. This model's per-token cost is
dominated by a per-pass *variable*: the number of distinct experts the batch routes to, which
grows with batch width and does not amortise when the round emits one token. The thing
speculation amortises is not the thing that dominates.

### 98.5 Standing conclusion

Plain decode stays the default. DSpark is integrated and correct, and `--spec-draft-n-max 10`
remains right only when acceptance is known high for the request, which for a served model
means measuring it per request rather than passing a flag. Against the current 172.74 ms/token
default, speculation now has to beat a baseline that is 1.76x faster than the one §61 measured,
with the same acceptance — so the case for it is weaker than §61 already found, not stronger.

### 98.6 The acceptance is a two-cycle oscillation, not a rate

`LLAMA_SPEC_PROBE=1` prints `[spec] draft=<K> acc=<A>` per round. The sequence is not noisy,
it is periodic, and the period is two rounds:

```
d2: draft=2 acc=0  draft=1 acc=1  draft=2 acc=0  draft=1 acc=1  ...   (every round)
d4: draft=4 acc=0  draft=1 acc=1  draft=4 acc=0  draft=1 acc=1  ...   (every round)
```

| K | drafted/round | accepted/round | accept rate | tok/s |
|---|---|---|---|---|
| 2 | 1.55 | 0.61 | 39% | 1.4 |
| 4 | 2.53 | 0.63 | 25% | 1.2 |
| 8 | 4.40 | 0.49 | 11% | 0.8 |
| 1 (baseline) | - | - | - | 3.2 |

So the draft length is not being wasted by a bad policy that could be retuned: the policy is
responding correctly to a draft that rejects every wide proposal. `acc=0` on a width-4 round
shrinks to width 1, which accepts its single token and grows back to 4, which rejects again.
The average of 0.6 accepts per round is the average of that oscillation.

Reading the output text makes the case sharper: the prose prompt is the counting sequence
"one two three four five six seven eight nine ten", i.e. the most predictable continuation
obtainable, and the draft still cannot land a four-token proposal on it. This is not an
acceptance-tuning problem.

### 98.7 The draft cannot run standalone, which is why the round costs what it does

```
$ llama-cli -m dspark-real.gguf -p "One two three four five"
E llama_init_from_model: failed to initialize the context: dflash requires ctx_other to be set
E common_init_from_params: failed to create context with model 'dspark-real.gguf'
```

`dflash` is a head that consumes the target model's internal state, not a standalone model, so
it cannot be timed in isolation and every draft step runs against the live 35B target context.
The same condition explains the `[spec] failed to measure draft model memory: failed to create
llama_context from model` line at the top of every speculative run: the memory probe builds a
draft context on its own, and that is impossible by construction. The message is benign, but it
had been read as evidence that the draft was misconfigured, which it is not.

### 98.8 Why the amortisation does not reach the bill

A speculative round emits `1 + acc` tokens and pays for `K+1` positions of the target plus `K`
draft steps. Against the measured 172.74 ms/token default:

- the amortisable component is the weight stream, which is the dense `MUL_MAT` 38% of a token;
- the non-amortisable component is the MoE expert union, which grows `unique/l` 8 -> 25 and
  moves 48 MB -> 270-460 MB per emitted token;
- with `acc = 0.6` the round may cost at most `1.6x` a baseline token to break even, and it
  measures about `2.7x`.

For speculation to win here it needs `acc >= 1.7` sustained. The draft delivers 0.6, and does
so on the most predictable text available. The conclusion is not that the mechanism is
unimplemented or mistuned, it is that this draft head does not predict this target well enough
for the MoE traffic the verification batch costs.

## 99. The barrier cost is imbalance, not spin policy

### 99.1 Thread scaling saturates at four

`-t 1` has no barrier at all, so it is the serial floor. Window 64 on, `-n 320`,
`LLAMA_DECODE_THREAD_CAP=0` so the raw count is measured:

| threads | ms/token | tok/s | speedup | step gain |
|---|---|---|---|---|
| 1 | 436.19 | 2.29 | 1.00x | - |
| 2 | 236.75 | 4.22 | 1.84x | 1.84x |
| 4 | 176.72 | 5.66 | 2.47x | 1.34x |
| 6 | 173.65 | 5.76 | 2.51x | 1.03x |
| 8 | 184.28 | 5.43 | 2.37x | 0.94x |

Four threads already capture 98% of what six do, and eight is slower than six. That is the
barrel effect the 17.7% libgomp share was pointing at: past four threads the token is waiting on
the ops that do not parallelise, and the extra threads spend their time in the barrier. It also
independently confirms §93's `DECODE_THREAD_CAP`: the default already runs at the flat part of
this curve.

### 99.2 Spin policy is not the lever

`ggml_barrier` compiles to `#pragma omp barrier` because the build has `GGML_OPENMP=ON`
(`ldd` shows libgomp linked), so libgomp's runtime knobs apply without a rebuild:

| setting | ms/token |
|---|---|
| default (`OMP_WAIT_POLICY` unset) | 172.29 |
| `OMP_WAIT_POLICY=passive` | 238.01 |
| `GOMP_SPINCOUNT=100` | 236.60 |
| `GOMP_SPINCOUNT=10000` | 192.10 |
| `GOMP_SPINCOUNT=infinite` | 173.29 |

The default is already at the optimum: sleeping (`passive`, or a short spin count) costs 37%, and
spinning forever buys 0.6%. So the 17.7% libgomp share is threads **waiting for the slowest op**,
not threads mis-spending their own cycles on a spin loop. No barrier setting recovers it; only
removing the imbalance would, which is what §99.1 says the op mix does at four threads.

This also corrects an earlier reading: §94's `MAP_CUSTOM2` and barrier shares are not "wasted
cycles" that tuning removes. They are the cost of ops that do not scale to six ways.

### 99.3 What this implies for the two targets

With the two GEMMs already at 80.2 ms of the 172.7 ms token and the bandwidth floor at 62.3 ms,
deleting every non-GEMM op would still leave about 12.5 tok/s. Decode cannot reach 20 tok/s
without reading fewer bytes. The levers are `lm_head` (417 MB, 22% of the stream) and the
reduction of the dense 874 MB, not the barrier.

## 100. The 47.0 GMAC/s "vector ceiling" was our implementation, not the hardware

Source: `dual_ime_fp4_step1.pptx` (22 slides, 2025-12-05), a colleague's lab report on the same
K3. Single core, A[128,2560] x B[2560,9728] = 3.188 GMAC.

| configuration | ms | GMAC/s/core | MAC/cycle @1.8 GHz |
|---|---|---|---|
| Q4W8 G32 (their baseline) | 48.24 | 66.1 | 36.7 |
| dual IME at G32 | 50.15 | 63.6 | 35.3 |
| dual IME + G256 | 26.44 | 120.6 | 67.0 |
| + TCM weight reuse | 20.71 | 153.9 | 85.5 |

§95.1 concluded `hp_m4`'s 47.0 GMAC/s/core was the vector unit's physical peak, and that 200 tok/s
needed 61.2 GMAC/s/core, therefore out of reach. Their baseline runs at 66.1 GMAC/s/core on the same
instruction class, which is already above that "physical peak". So 47.0 was our kernel's rate, and
the target sits 1.30x above our current rate rather than above the hardware. The G256 configuration
leaves 2.5x of margin over what 200 tok/s requires.

### 100.1 Where their 2.33x actually came from

The slide breaks the gain down as an ordered ablation, and the ordering matters:

| step | ms | delta | share of net gain |
|---|---|---|---|
| dual IME, still G32 | 50.15 | **-1.91** | **-6.95%** |
| G32 -> G256 (80 -> 10 scale rounds) | 26.44 | +23.71 | **86.14%** |
| TCM weight block reuse | 20.71 | +5.73 | 20.81% |

Dual IME on its own is a regression. The win is coarsening the scale grouping: post-processing drops
from 12.54 ms (25.0% of the GEMM) to 1.82 ms (8.9%). Two physical INT4 IME passes are what let a
256-wide group stay accurate enough to be worth it -- dual IME is a precision enabler for G256, not
a throughput feature.

### 100.2 Our inner loop has the same shape

`ime2_kernels.cpp`'s K loop issues 16 `vmadotsu.hp` against about 45 `vand` / `vsrl` / `vpack` /
`vle8` / `vl4r` instructions. The dot products are 26% of the instruction stream. 47.0 GMAC/s
divided by 66.1 is 0.71, and 0.26/0.37 is in the same place: we are issue-bound on weight regrouping,
which is the exact thing G256 removes.

Note the operand form: `vmadotsu.hp vd, vs2, vs1, vscale, idx, i8`. One instruction is a 4-row
A tile by 32-column B tile dot with an fp16 scale and an 8-way accumulator index. So it is a vector
dot with an integrated scale, not a separate matrix engine -- there is no second accelerator to
unlock here, only the post-processing around this instruction.

### 100.3 Precision position, decided

Their accuracy table (same shape):

| implementation | GMAC/s | RMSE vs fp32 | cosine |
|---|---|---|---|
| Q4W8 G32 | 57.8 | 0.08639 | 0.996283 |
| INT4 dual IME G256 | 152.7 | **0.04440** | 0.999016 |
| FP4 dual IME G256 | 152.4 | 0.06041 | 0.998178 |

G256 with the residual path is *more* accurate than the G32 it replaces, not less. The user has
scoped "keep precision" to "not worse than the reference", so G256 and per-row A scaling are in
scope; only the md5 anchors decide whether a given change ships.

### 100.4 Consequence for the two open items

`hp_m4` was reverted in §96.5 because `quantize_a_4row_i8_hp` shares one fp16 scale across four rows
and `gemm_kernel_i8i4_hp_m4` broadcasts row 0's scale. `quantize_a_4row_i8_hp_perrow` already exists
in `rvv_kernels.cpp:2410` with no consuming kernel. That kernel is where MoE prefill's 166.8 s of
`MUL_MAT_ID` gets its 4x, since `vmadotsu.hp` already has a 4-row A operand and MoE m1 wastes three
quarters of it. Per-row scales are now permitted, so this is a live path rather than a reverted one.

## 101. Where MoE prefill's 15.7 GMAC/s actually goes

### 101.1 The dispatch we are on

`ime.cpp:851` batches MoE rows through `moe_gemm_kernel_m2`, which is
`moe_m2_gemm_kernel_i8i4` -- two rows per call -- with a `gemm_kernel` m1 call for a trailing
odd row. So MoE is already two rows per invocation, not one, and the two rows are two distinct
rows of the same expert (`cur_a`), each with its own already-quantized buffer at
`quant_a_buffer + (i11 * nbw1 + i12 * nbw2)`. That is why m2 does not share the §96.5 scale
problem: it never packs two rows into one A tile, it passes two pointers.

### 101.2 Every two rows re-stream the expert's weight tile

The inner call is

```cpp
moe_gemm_kernel_m2(b_blk_len, src_workspaces.data(), src0_cur, b_col_zp,
                   dst_workspaces.data(), 1, src0_cur_end - src0_cur_start, b_k_blks, ne01);
```

`src0_cur` is the expert's whole weight tile and it is the same pointer for every pair of rows
belonging to that expert. Nothing stages it. So producing `r` rows of one expert walks that
expert's tile `r/2` times. A 2048x1792 Q4_0 tile is about 2.0 MB, and the shared L2 is 4 MB, so
the repeats land in L2 rather than DRAM -- which is why the kernel is neither DRAM-crashing nor
fast. The 15.7 GMAC/s in §95 is consistent with L2 re-stream bandwidth, not with the dot
product: on its own the same instruction sustains 26 MAC/cycle (§100).

The TCM branch at `ime.cpp:818` is the intended fix -- it copies `src0_cur` into the thread's TCM
buffer once per expert -- and it is dead because TCM is off.

### 101.3 Consequence: rows per call is a direct lever

If the tile re-stream is what caps MoE, then rows per call is close to linear: m2 -> m4 halves
the tile walks, m4 -> m8 halves again. That is a different argument from §96.5's, which chased
m4 as an arithmetic-win and was rejected on precision. Getting m4 while keeping m2's precision
means passing four row pointers and applying four scales, not packing four rows into one A tile
with one shared scale. `quantize_a_4row_i8_hp_perrow` (`rvv_kernels.cpp:2410`) produces the
per-row form; no kernel consumes it yet.

This is unproven and cheap to falsify: measure prefill with `moe_gemm_kernel_m2` forced to
nullptr (m1 baseline), then with m2, and check whether the ratio lands near 2. If it does, m4 is
worth the kernel work; if it lands near 1, the cap is elsewhere.

### 101.4 A real defect in the TCM thread state, though not §95.6's cause

`clear_numa_thread_affinity_threaded` (`ime.cpp`) releases the thread's TCM block and then
returns without clearing `tls_context.tcm_buffer` or resetting `tls_context.cpu_id` to -1:

```cpp
void ggml_backend_cpu_riscv64_spacemit_clear_numa_thread_affinity_threaded(int thread_n) {
    if (tls_context.tcm_buffer != nullptr) {
        auto rt = spine_mem_pool_tcm_mem_release(tls_context.cpu_id);
        if (rt != 0) { GGML_ABORT("release tcm buffer failed for cpu_id: %d", tls_context.cpu_id); }
    }
}
```

So a second `set_numa_thread_affinity` on the same thread skips the `cpu_id == -1` acquire block,
then calls `spine_mem_pool_tcm_mem_wait` on a block it no longer owns, because `tcm_buffer` is
still set.

It is not the §95.6 hang: `spine_mem_pool_tcm_mem_wait` is `spine_tcm_mem_try_wait(cpu_id,
1000 * 1000)`, a one-second timeout, so this path fails as `GGML_ABORT` rather than hanging. §95.6
hung with all eight blocks held, which is a different signature and needs its own cause. The
missing reset is still a bug to fix before TCM is switched on for anything.

### 98.9 Accepted tokens per round is flat in draft length and in how predictable the text is

`scripts/spec_probe_accept.sh` counts rounds and accepted tokens directly, with `-c 512 -n 128`
so the window is in play. Four draft lengths on prose, then the highest-acceptance prompt
available as a control:

| arm | drafted | rounds | accepted | acc/round | accept_rate | tok/s |
|---|---|---|---|---|---|---|
| D=2 | 132 | 85 | 52 | **0.61** | 39.4% | 1.4 |
| D=4 | 225 | 89 | 56 | **0.63** | 24.9% | 1.2 |
| D=8 | 397 | 89 | 56 | **0.63** | 14.1% | 0.9 |
| D=10 | 483 | 89 | 56 | **0.63** | 11.6% | 0.6 |
| Paris, D=10 | 44 | 8 | 4 | **0.50** | 9.1% | 0.3 |

Two things are flat, and both matter more than the throughput column.

**Accepted tokens per round does not move.** 0.61, 0.63, 0.63, 0.63 across D=2 to D=10, and 483
tokens drafted at D=10 buy 56 accepted -- the exact same 56 that 225 drafted at D=4 bought. All
the extra draft work converts to nothing. That is a hard ceiling on the draft head's reach, and
at a flat 0.63 it can never satisfy §98.4's `acc >= 1.7`. Throughput falls monotonically
(1.4 -> 0.6 t/s) because cost grows while accepted tokens do not.

**The most predictable prompt accepts worst.** "The capital of France is" is the single most
constrained continuation in the test set, and it lands 0.50 acc/round at 9.1% -- below the
counting sequence. A draft head that does better on open prose than on the most determined
prompt is not failing to model the text; it is misaligned with this target's logits. That
retires the last remaining hope for this mechanism: no prompt reordering, no acceptance tuning
and no temperature work can help, because the ceiling is the draft, and it is the same 0.6
everywhere.

Combined with §98.8, the mechanism is closed for this target at every draft length: the round
costs ~2.7x a baseline token and can only emit 1.63, where break-even needs 1.7.

## 102. TCM is available on this board and is 12x slower than not using it

### 102.1 The block exhaustion was our own leaked processes

`spacemit-tcm-smi -i` shows `backend=v2 runtime=available fake=no block_size=393216 block_num=8`,
so TCM is real hardware (not the fake backend) and there are exactly 8 blocks. Every run that
aborted with `wait tcm buffer failed for cpu_id: N` was preceded by `available_blocks=0/8`, with
all eight blocks owned by PIDs already dead:

```
ID STATE SIZE    CPU_MASK PID
0  busy  393216  0x300    2359706   <- all dead, still accounted as busy
...
7  busy  393216  0xc000   2359822
```

Killing a process does not return its TCM block to the pool, so a few interrupted benchmark runs
leak the whole device. From then on every new process finds zero blocks and aborts at bind time.
`spacemit-tcm-smi -c` force-released `8/8 blocks` and the pool came back to `available_blocks=8/8`.

This corrects §101.4's guess. The missing reset in `clear_numa_thread_affinity_threaded` is real
and is fixed (releasing now clears `tcm_buffer`, `tcm_buffer_size` and `cpu_id`), but it is not
what caused the aborts: the aborts were pool exhaustion, before any thread reached the reset path.
Every TCM measurement taken while the pool was exhausted is void.

### 102.2 Clean A/B, one arm per run, pool reclaimed before each

`SPACEMIT_DISABLE_TCM` toggles the path. Reclaim with `spacemit-tcm-smi -c` before each arm and
confirm `available_blocks=8/8` and no other process holding a block. Configuration: real weights,
`LLAMA_MOE_SKIP_READ=1` to isolate compute from expert I/O, `-c 2048 -b 512 -ub 512 -t 8`,
541-token prompt, 24 generated tokens, greedy.

| arm | prefill | decode |
|---|---|---|
| TCM off | **42.27 tok/s** (23.66 ms/tok) | **6.33 tok/s** (157.97 ms/tok) |
| TCM on | did not finish in 200 s | - |

The TCM-off arm completes the whole job in 12.80 + 3.63 = 16.4 s. The TCM-on arm had not produced
a single line after 200 s, so it is at least 12x slower on identical work. During that run the
process held all 8 blocks (`available_blocks=0/8`, its own PIDs), so it was not competing for a
partial pool.

### 102.3 Why the TCM path is slower, not faster

The `MUL_MAT_ID` TCM branch in `ime.cpp` selects on

```cpp
valid_ep_count_t % nth == 0 && valid_ep_count_t == n_as && valid_act_count_t == n_as
```

i.e. it requires the number of valid experts to equal the number of activating rows, which is the
one-row-per-expert shape. It is therefore not the branch taken for a 512-row prefill. What does
change when TCM is on is the per-op staging in the plain `MUL_MAT` path: `ime.cpp:403` and `:433`
copy the A rows, or the A row plus a B column block, into the thread's TCM block on every
dispatch, and every dispatch also calls `spine_mem_pool_tcm_mem_wait`. A 384 KB block is a
scratchpad, so prefill adds a full copy of the operands per op, in exchange for reads that would
have been served from cache anyway.

The PPT's 20.8% TCM gain came from reusing a weight block across an output tile inside one fused
kernel, where the block is loaded once and consumed many times. Our code loads per dispatch and
consumes once, which is the wrong side of the same trade. The TCM route as implemented is closed;
reopening it means restructuring the call to hoist the weight into TCM once per expert per layer,
which is the `valid_ep_count` loop, not the per-op staging site.

### 102.4 The TCM pool needs an owner-death reaper

Given 102.1, TCM cannot be used safely from benchmark scripts until blocks owned by dead PIDs are
returned automatically. Until then every TCM experiment must start with `spacemit-tcm-smi -c` and
verify `available_blocks=8/8`, or it will measure an aborted run as a hang.

## 103. Expert I/O is charged per ubatch, almost independent of how many tokens that ubatch holds

### 103.1 The measurement that kills the "bigger ubatch amortises I/O" idea

2060-token prompt, `-b 512 -ub 512`, real weights, bank 640, `LLAMA_MOE_IO_THREADS=4`:

```
prefill #5  tok=512  unique/l=171  bytes=11570MiB  pread_wall=14639ms  io=790MiB/s
prefill #6  tok=12   unique/l=56   bytes=3790MiB   pread_wall=3565ms   io=1063MiB/s
prompt eval = 112.82 s / 2060 tokens = 18.26 tok/s
```

The decisive line is #6. It carries **12 tokens** and still moves **3.79 GB**. Per token that
ubatch costs 316 MiB, against #5's 22.6 MiB. The read is not proportional to tokens; it is
approximately proportional to the set of experts the ubatch's router selects, and routing
saturates that set well before 512 rows.

So the per-ubatch read is a floor: a 512-row ubatch touches ~171 of 256 experts per layer, and a
12-row ubatch still touches 56. Going 512 -> 1024 buys less than the token ratio suggests, because
the expert set is already near saturation at 512. This corrects an earlier reading of 103's numbers
as "14x": the ratio of bytes-per-token between `-ub 512` and `-ub 10240` is real, but it comes from
the last partial ubatch and from saturation, not from a linear amortisation that can be dialled up.

### 103.2 Why there is no hit rate at all

Every prefill ubatch reports `hit=0`. With `unique/l` between 56 and 228 and 40 layers, one ubatch
needs 2240-9120 expert blocks while `--moe-slot-bank` provides 640. The bank cannot hold even one
layer's worth of a 512-row ubatch, so no expert survives into the next ubatch and every ubatch
re-reads from SSD. Enlarging the bank was measured and does not help decode (640 -> 2560 gave
722 -> 715 ms/token), so the constraint is not bank capacity but the fact that the working set per
ubatch exceeds the entire 16 GB of RAM, not just the cache: 14 GB of experts per ubatch is the
whole model's routed weights.

### 103.3 What this means for the prefill target, precisely

Prefill at 512-row ubatches lands at 18.26 tok/s, against 29.7 recorded at `-ub 10240` (§96.7).
Both are the same phenomenon with different denominators, and the ceiling is set by how many times
the 14 GB expert set must be streamed:

- bytes needed = (number of ubatches that saturate the expert set) x 14 GB
- at 852 MiB/s measured sequential SSD read, 14 GB is 16.5 s per saturating ubatch
- 10240 tokens / 10240-row ubatch = 1 saturating ubatch, so ~17 s of I/O for the whole prefill,
  which is what makes 29.7 tok/s possible
- 10240 tokens / 512-row ubatch = 20 saturating ubatches, so ~330 s, which is 30 tok/s only if
  none of them saturate (they do, and it measures 18.26)

Therefore the lever for prefill is **one giant ubatch**, and it is already what the 29.7 tok/s
configuration does. The remaining 200/29.7 = 6.7x is not reachable by ubatch tuning, because a
single saturating ubatch is already the floor and the read is 14 GB at a measured 852 MiB/s.

### 103.4 The canonical 10k configuration, re-measured: 29.87 tok/s, no regression

`-c 12288 -b 10240 -ub 10240 -t 8`, real weights, bank 640, `LLAMA_MOE_IO_THREADS=4`,
`SPACEMIT_DISABLE_TCM=1` (required: see 102.1, a leaked pool aborts at bind):

```
prefill #1  tok=2     bytes=859MiB   pread_wall=753ms
prefill #2  tok=8511  bytes=15976MiB pread_wall=17085ms   io=934MiB/s
prompt eval = 284.97 s / 8511 tokens = 29.87 tok/s
eval        = 16.92 s / 31 runs = 545.72 ms/token = 1.83 tok/s
```

Two things this settles.

**The figure is stable.** 29.87 against the 29.76 recorded in §96.7, on a rebuilt tree that
carries the TCM state reset. No regression from this session's edits.

**The whole 10k prefill pays one 16 GB read.** `prefill #2` carries 8511 tokens and 15.98 GB, and
`pread_wall` is 17.1 s of the 285 s total. The remaining 268 s is compute on eight cores, since the
run sits at 800% CPU. That is the opposite split from a 512-row ubatch, which is 14.6 s I/O against
a 512-token row count. So the large-ubatch configuration is not winning on I/O the way §103.3
sketched; it wins because 8511 rows give the eight cores enough work to stay parallel, and it pays
the expert read exactly once.

**Decode after a 10k prefill is 1.83 tok/s**, against 2.87 measured cold after a 5-token prompt
(§102.2 with reads). The prefill leaves the expert window cold for the decode phase, which is the
`LLAMA_MOE_PREWARM` case the LES layer already implements and that nothing currently uses.

## 104. Decode is still ~5.6 tok/s steady-state; the 1.8–3.9 figures were cold or short

### 104.1 Three numbers that looked like a regression, and what each one is

| figure | how it was measured | what it is |
|---|---|---|
| **5.59 tok/s** (178.9 ms) | `-n 320 -t 4 -tb 8`, window 64, real expert I/O | steady-state decode, comparable to §96's 5.79 |
| **7.19 tok/s** (139.1 ms) | same, `LLAMA_MOE_SKIP_READ=1` | compute floor with current kernels, no expert bytes |
| 3.88–3.90 tok/s | `-n 40`, window 64/96/128 | cold+short, averages the miss-heavy first tokens |
| 1.83 tok/s | after a 10k prefill, `-n 32` | window cold after prefill, short sample |

So the answer to "decode不是6+么" is **yes, in steady state it still is**. The 1.83 / 2.87 / 3.9 readings this session were not the same measurement as §96's 5.79. Window 64/96/128 on a short `-n 40` is flat to 0.02 tok/s: enlarging the window past 64 does not move the short-run average.

### 104.2 Expert I/O is only ~40 ms of a 179 ms token

Skip-read removes 178.9 − 139.1 = **39.8 ms/token**. The remaining 139 ms is dense weights + non-GEMM ops, which is why window / bank / MATMUL_SPLIT cannot reach 20 tok/s by themselves. Against the 50 ms/token that 20 tok/s needs, the compute floor is already 2.8x too high.

### 104.3 Knobs that did not move the needle

| knob | result |
|---|---|
| `LLAMA_MOE_DECODE_WINDOW` 64 → 96 → 128 | 3.88 / 3.90 / 3.89 on `-n 40` |
| `--moe-slot-bank` 640 → 2560 | 722 → 715 ms on short decode |
| `LLAMA_MOE_MATMUL_SPLIT=1` | 5.43 vs 5.59 on `-n 320` (slightly worse) |
| TCM on (clean pool) | ≥12x slower than off (§102) |

The LES sweep on 11 decode steps shows prediction recall 0.818 and only 0.374 overlap with the previous step's expert set, so the window is thrashing even when it is large enough: experts change every step, they are not a stable working set that a bigger window can hold.

### 104.4 Where the remaining decode gap is

```
steady real IO     178.9 ms = 5.59 tok/s
skip-read floor    139.1 ms = 7.19 tok/s
20 tok/s needs      50.0 ms
bandwidth floor     62.3 ms = 16.0 tok/s  (§95, 1857 MB / 29.8 GB/s)
```

Expert I/O is closed as the main lever (~40 ms left). Getting from 7.19 to 20 needs the dense `MUL_MAT` + non-GEMM path to drop by ~2.8x, which is the same class of work as the prefill compute gap (268 of 285 s at 10k).

## 105. Prefill compute floor is 31.5 tok/s; expert I/O is only 5% of the 10k wall

Canonical `-c 12288 -b 10240 -ub 10240 -t 8`, bank 640, TCM off:

| arm | prompt eval | tok/s | I/O wall |
|---|---|---|---|
| real reads (§103.4) | 284.97 s | **29.87** | 17.1 s / 15.98 GB |
| `LLAMA_MOE_SKIP_READ=1` | 270.03 s | **31.52** | 23 ms bookkeeping |

Delta = 14.9 s, which matches the measured `pread_wall`. So **95% of the 10k wall is
compute**, and deleting every expert read only lifts prefill from 29.9 to 31.5. The 200 tok/s
target needs a 6.3x lift of that compute floor, not more I/O work.

The LES sweep and the ubatch logs also say why a multi-row MoE kernel is the right next attack:
a 512-row ubatch activates ~208 unique experts per layer against 4096 expert-row activations
(~20 rows per expert). The current hp MoE path issues `gemm_kernel(..., count_m=1)` per row and
never assigns `moe_gemm_kernel_m2` under `INTER_SIZE == 256`, so those 20 rows re-stream the
same expert tile twenty times through L2.

## 106. TCM MoE-only staging: +7–9% prefill, without the dense-path 12x tax

### 106.1 The change

`SPACEMIT_TCM_MOE_ONLY=1` leaves TCM allocated and usable for `MUL_MAT_ID`, but forces
`tcm_buffer = nullptr` inside the dense `MUL_MAT` path. §102 showed full TCM is ≥12x slower
because dense ops copy operands into a 384 KB scratchpad and consume them once. MoE already
has a branch that copies an expert tile into TCM once and reuses it across rows of that expert
(`ime.cpp` around the `src1_cur_end - src1_cur_start >= 4` staging). The env separates those two.

### 106.2 Measured on 2k (`-b 2048 -ub 2048 -t 8`), pool reclaimed before each arm

| arm | skip-read | real I/O |
|---|---|---|
| `SPACEMIT_DISABLE_TCM=1` | 40.42 tok/s | 28.11 tok/s |
| `SPACEMIT_TCM_MOE_ONLY=1` | **44.26 tok/s** (+9.5%) | **30.15 tok/s** (+7.3%) |

No abort; `spacemit-tcm-smi` shows blocks held by the process during the MoE-only arm. This is
the first positive TCM result on this board for MiniCPM-V-4.7.

### 106.3 Why it is smaller than the PPT's 20.8%

The PPT gain was inside a fused GEMM that reused a weight block across an output tile. Our MoE
path still issues `count_m=1` hp kernels and only stages the expert tile for the multi-row loop
when TCM is present. The 7–9% is the staging/reuse that was previously disabled by
`SPACEMIT_DISABLE_TCM=1` in every benchmark script. A real `moe_m2`/`moe_m4` hp kernel that
loads B once for several A rows is still the larger remaining compute lever (§105).
