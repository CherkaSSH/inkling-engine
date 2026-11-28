# Inkling 2 Mini engine: Engineering Blueprint (Synthesis Gate)

Inputs:
- W1 hardware/driver;
- W2 workspace;
- W3 checkpoints;
- W4 math spec;
- W5 algorithms;
- W6 microbench, measured 2026-11-27 on battery, `balanced`, GT at 2250 MHz;
- W7 memory.

Figures marked `[INFERENCE]` are derived, not measured.

## 1. Locked decisions

| Decision | Locked choice | Evidence |
|---|---|---|
| Compute backend | **Vulkan on Mesa ANV**, using the existing Rust engine (`rust-rewrite`). No SYCL, OpenCL or Level Zero. | XMX coopmat 8×8×16 F16 is verified. The microbench reached 7.4 TFLOPS peak and 6.0 TFLOPS sustained. A 20 GiB allocation maps under i915. The engine matches HF math exactly (W4). |
| Speed tier weights | `AD-IQ1_S` with `--requant-attn` (labelled lossy) | 21.4–24.1 tok/s plain decode. Published KLD vs BF16 is **0.278** (79.5% top-1), so this tier is a smoke test and speed tier only. |
| Quality tier weights | **`ggml-org/Inkling-2-Mini-GGUF:NVFP4`** (16.42 GiB; NVFP4 + Q8_0; KLD 0.0029) loaded through the **existing GGUF loader** | The engine already parses NVFP4. Using the GGUF avoids a safetensors loader and its w13 de-interleave and static_weight flip hazards. Zero-download bring-up: the cached `UD-Q8_K_XL` (NVFP4 kernel validation, short ctx only, 21.3 GiB) and `Q4_K_M` (16.28 GiB, runs today). |
| Optional quality add-on | Lucebox "Fast" `wo_ud` (24 matrices) | Cuts reasoning tokens by 50% with no arch change. It is a weight swap only. |
| KV | f16 below 16K; **tq4 at 16K and above** on the quality tier; tq3 on all 8 global slots only for 256K | Cross-loop KV papers lose against tq4 at batch 1 (see D7). |
| Prefill chunk | Keep **MAX_T = 1024** on IQ1_S. Make it a runtime value; **512** on the NVFP4 tier at ctx ≥ 64K. | XMX goes 5.1 TFLOPS at M=256 → 7.4 at M=1024. Per-expert M ≈ T·8/128, so MoE tiles fill only at T ≥ 1024. Chunk 512 saves 0.22 GiB. |
| Spec block size B* | **B = 4–5 verify tokens** (n_draft 3–4), adaptive | A dense GEMM costs the same from M=1 to M=16 (cold, 95–110 µs at N=1152). The MoE expert union grows 8 → 26 (B=4) → 52 (B=8) experts, and that sets the limit. |
| Speculative stack | Phase 1: CPU suffix/n-gram proposer. Phase 2: **DFlash2** (base-compatible taps). 2DSD becomes opt-in research only. | See §3. |

## 2. Measured roofline (W6, this laptop)

| Quantity | Value |
|---|---|
| iGPU stream read, 256 MiB, memType 0 / 1 | 88.3 / 91.0 GB/s |
| iGPU read, 2 MiB (GPU L3) | 451 GB/s |
| iGPU read through `VK_EXT_external_memory_host` | 62.3 GB/s. The engine uses it only for readback buffers (logits, ids), so this is acceptable. |
| CPU stream read, 1T / 8T / 16T | 13.9 / 92.4 / 118.2 GB/s |
| UMA contention, iGPU + CPU 4T | iGPU **85.3 → 66.9** GB/s (−22%), total 109 |
| UMA contention, iGPU + CPU 16T | iGPU 48.5, CPU 77.4, total 125.9 GB/s |
| XMX GEMM K=2304 N=2304, M = 1 / 16 / 128 / 256 / 1024 (cold) | 136 / 139 / 321 / 482 / 1465 µs. TFLOPS 0.08 / 1.22 / 4.23 / 5.64 / 7.42 |
| f16 GEMV vs XMX at M=8, N=2304 | 821 vs 136 µs: the scalar GEMV collapses for M > 1 |
| Dispatch cost, no barrier / compute barrier / ALL_COMMANDS barrier | 0.05 / 1.50 / 4.14 µs per dispatch (GPU) |
| Queue submit, synchronous / pipelined | 111.7 / 31.2 µs |
| 96 rank-64 gate steps, fused vs unfused | 26 vs 152 µs. Fusion saves **0.13 ms per token**, about 0.3% of a 45 ms step: **not worth doing**. |
| Plain decode ceiling, IQ1_S requant-attn | 46.1 tok/s (THEORY.md). Measured 21.4–24.1, so 46–52% of DRAM roofline. |

## 3. Speculative and prefill stack, ranked by speedup ÷ effort

| Phase | Item | Expected | Effort | Status |
|---|---|---|---|---|
| P0 | Fix the 2DSD default and the drafter mismatch (D1) | Avoids the 6.4 tok/s cliff | XS | ticket T1 |
| P1 | CPU suffix/n-gram proposer, B ≤ 5, confidence-gated | +15–40% on code, edits and repetitive text; 0% on prose `[INFERENCE, W5]` | S (~300 LOC) | T3 |
| P1 | Runtime MAX_T plus fixes to the memory accounting (D9, D10) | Correct budgets; chunk becomes a lever | S | T2 |
| P2 | DFlash2 port onto `dspark.rs` (Q8_0 repack ~0.5 GiB; 3 hooks; adaptive n_draft 3–4) | 1.4–1.8× on code and math, 1.2–1.4× on prose for IQ1_S `[INFERENCE, W5]` | M | T5. Needs a 990 MB download, so user approval first. |
| P2 | NVFP4 quality tier validation and perf | Quality KLD ≤ 0.01; ≥ 14 tok/s plain `[INFERENCE]` | M | T4. Needs a 17.6 GB download, so user approval first. |
| P3 | 2DSD in `--serve` (opt-in), stage1 k=4 conf 0.5 | Only on repetitive text | S | T6 |
| — | FlashLoop, ResidualQuant, LoopKV, WaveFront/LoopSpec family, FlyingStart, Loopy/LoopQuant, asymmetric pass depth, small-kernel fusion | ≤ 1.05× or negative | — | **Rejected** (W5 D-list, W6 fusion number) |
| — | MXFP8/Trellis kernels, paged KV, continuous batching | Not needed for the single-user target | — | Deferred |

Keep CPU work during decode under 1 thread of sustained bandwidth. CPU traffic takes iGPU bandwidth one-for-one (W6 1C). A suffix trie fits; CPU expert offload does not.

## 4. Discrepancies and how each is resolved

| # | Discrepancy | Resolution |
|---|---|---|
| D1 | The local `minseo25` 2DSD drafter is **varloop-only**: taps `[2,31,36,41,46]`, vocab 200058. The engine accepts it with base IQ1_S without error, which explains the poor natural-text acceptance. | T1: warn on load. Stop recommending 2DSD as a default. Keep it opt-in. |
| D2 | The local DSpark GGUF (402 MB) uses the obsolete pre-mainline layout. Mainline is 503.9 MB with a BF16 Markov head. | Keep it working. DFlash2 supersedes it (T5). Don't build on the DSpark format. |
| D3 | Controller weights are FP16 in the engine, FP32 in HF. | Keep FP16: measured KL impact is at noise level. T4 re-checks KL on the NVFP4 tier with a `--ctrl-f32` A/B only if the KL budget fails. |
| D4 | HF w13 is interleaved; GGUF is chunked. | Resolved by locking to the GGUF route. Any future safetensors loader must de-interleave (spec in W4). |
| D5 | HF dynamic-conv static_weight is lag-ordered; GGUF stores it flipped. | Same as D4. |
| D6 | `hf_quant_config` says the MXFP8 block is [32,32], but the stored tensors are [1,32]. | The GGUF route avoids it. The safetensors loader, if ever built, reads the tensor shape. |
| D7 | ResidualQuant reads +38% more KV than tq4 at batch 1. | Rejected. Use tq4/tq3. |
| D8 | FlashLoop assumptions (fixed-point iteration, no ShortConv) do not hold for Inkling. | Rejected. |
| D9 | `model.rs:2006` hard-codes activations at 456 MiB (real value 445.6 at T=1024). `model.rs:1994` hard-codes `+1024` instead of MAX_T. | T2. |
| D10 | README/HANDOFF say "6.2 GiB on GPU" (real: 7.37) and "~200 MiB checkpoint" (real: 339.5 MiB). Both documents describe the C++ build. | T7. |
| D11 | The varloop checkpoint is rejected (`model.rs:1769`). | Deferred: TML marks it non-production. |
| D12 | ANV SLM is 48 KiB, not 64. ANV runs 128-GRF only. | Shader tiles already fit: Exp 04 uses BM=128 BK=64. Keep tile SLM ≤ 48 KiB. |
| D13 | `Lucebox/Inkling-2-Mini-Fast` returns 404/401. The real repos are `-Fast-GGUF` and `hxyulin/...-Fast-NVFP4`. | Use those names. |
| D14 | W1: the TTM pages_limit of 15.42 GiB would apply under xe. | The current driver is i915, so no action. If the driver moves to xe, set `ttm.pages_limit=6291456`. |

## 5. Memory profiles (W7; IQ1_S rows match the measured 9.94 GiB at 32K)

| Profile | 16K | 32K | 64K | 128K |
|---|---|---|---|---|
| IQ1_S f16 KV | 9.46 | 9.94 | 10.96 | 12.96 |
| IQ1_S tq4 KV | 8.63 | 8.76 | 9.03 | 9.56 |
| NVFP4 tier (16.42 GiB GGUF) + DFlash2 Q8_0, tq4 `[INFERENCE]` | ~18.3 | ~18.6 | ~19.2 | ~20.4 |

The budget is 20.8 GiB. Swap already holds 2.03 GiB, so keep at least 1.5 GiB of MemAvailable free.

## 6. Ordered tickets

Global acceptance for every ticket:
- `cargo clippy -D warnings` passes.
- IQ1_S requant-attn KL vs `/tmp/ref3_cpu.f32` ≤ 0.0090, or ≤ 0.0011 lossless.
- The 22K needle test passes.
- Perf A/B is interleaved (ctl-A / cand / ctl-B) and the candidate must beat both controls.

| # | Ticket | Acceptance |
|---|---|---|
| T1 | Detect a 2DSD drafter/target mismatch (drafter `loop.varying` or tap layout vs base) and warn. The docs default becomes `stage1 k=4 conf=0.5 q4`. | A warning appears with base IQ1_S. Natural-prompt median with `--2dsd` explicitly set ≥ plain decode. Plain decode is unchanged (±2%). |
| T2 | Make MAX_T a runtime value (`--chunk 256/512/1024`). Compute the model.rs budget from the real buffer sum. | The budget estimate is within 1% of the measured peak at chunk 256 and 1024. pp2048 at 1024 is unchanged. Chunk 512 costs ≤ 15% of pp. |
| T3 | CPU suffix proposer (prompt + generation history), adaptive B ≤ 5, through `generate.rs` `decode_tokens`. Greedy output must be identical. | Tokens are bit-identical to plain greedy on 6 prompts. ≥ 1.25× on a code-edit prompt. ≥ 0.98× on prose. |
| T4 | NVFP4 quality tier (after download approval): validate the NVFP4 shaders on UD-Q8_K_XL at ctx 4K, then the ggml-org NVFP4 GGUF. | Top-1 agreement ≥ 97% vs the Q4_K_M/CPU reference on `/tmp/p2.txt`. Decode ≥ 14 tok/s; pp512 ≥ 150 tok/s `[INFERENCE targets]`. Peak ≤ 20.8 GiB at 64K tq4. |
| T5 | DFlash2 drafter (after download approval): Q8_0 repack; taps [5,23,41,48]; `tok_norm` on borrowed embeddings; softcap after selector correction; bidirectional 5L; adaptive n_draft 3–4. | Drafter logits match the HF reference at KL ≤ 1e-3 on 1 block. Greedy output is identical to plain. Mean acceptance ≥ 3.0 at B=5. ≥ 1.3× plain on IQ1_S code prompts and ≥ 1.1× on prose. |
| T6 | 2DSD in `--serve` (remove the `die!` at `main.rs:418-420`), opt-in. | SSE stream parity with CLI tokens. No TTFT regression with it off. |
| T7 | Docs: rewrite README/HANDOFF for the Rust build. Add rustc/cargo to `shell.nix`. Recommend `vm.swappiness=10`. | `nix-shell --pure` builds. The doc numbers match this blueprint. |

Hill-climb continuation (plain decode, prefill hot kernels: `moe_gu_xmx_IQ1_S` at 1029 ms per 1024-token chunk, `attn_prefill_f16` at 655 ms) proceeds in parallel under `opt/PLAN.md` rules.
