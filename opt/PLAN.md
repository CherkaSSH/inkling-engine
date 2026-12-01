# Inference Optimisation Plan & Log — Inkling-2-Mini-AD-IQ1_S (Arc 140T)

## Targets & Constraints
- **Model**: `Inkling-2-Mini-AD-IQ1_S.gguf` (6.88 GB disk / 7.37 GiB GPU) + HF 2DSD drafter `minseo25/2dsd-inkling-2-mini-varloop-dspark-drafter`
- **Machine**: Core Ultra 7 255H / Arc 140T iGPU (Mesa 26.3.1 ANV, 30.8 GiB unified LPDDR5X)
- **Fixed power state (user-approved)**: Battery (`ac_online=0`), `platform_profile=balanced`, `gt_max=2250 MHz`
- **Target context**: `32,000` tokens (`-c 32000`)
- **Memory cap**: `24.0 GiB` unified (DRM resident + anon RSS, enforced by `opt/harness.py` watchdog)
- **Quality policy**: Lossy trades allowed when explicitly labelled and measured (KL vs llama.cpp CPU `/tmp/ref3_cpu.f32`, greedy check, 32K needle retrieval)
- **Target metrics**: 2DSD decode, plain c1 decode, prefill (`pp512`/`pp2048`), server startup / warmup / TTFT

## Baseline (`00-baseline`, 2026-11-26)
| Metric | Baseline | Practical Ceiling | % Ceiling | Peak Mem |
|---|---:|---:|---:|---:|
| Plain c1 decode (6-prompt server median, `-c 32000`) | **18.73 tok/s** (18.60–18.96) | 34.7 tok/s (46.1 w/ `--requant-attn`) | 54.0% | 9.94 GiB |
| Plain `--bench` `tg32` @ `pp512` / `pp2048` | **17.99 / 16.82 tok/s** (55.6 / 59.5 ms) | 34.7 tok/s | 51.8% | 9.60 GiB |
| Prefill `--bench` `pp512` / `pp2048` | **223.0 / 240.2 tok/s** | ~535 / 510 tok/s (AC) | 42–47% | 9.60 GiB |
| Server startup (`ready_s` / `load_s`) | **10.81 s** (load 9.5 s, warmup 1.3 s) | ~3–5 s | — | 9.94 GiB |
| Server short-prompt TTFT (53 tok, cold) | **953.8 ms** | ~100–150 ms | — | 9.94 GiB |
| Server warm prefix-cache TTFT (396 cached + ~20 new) | **765.3 ms** (`cached_tokens=396`) | ~80–120 ms | — | 9.94 GiB |
| 2DSD decode (HF drafter, default `stage2b k=8`, 6-prompt CLI median) | **6.36 tok/s** (`S=2.68x`, `18.0 cells/call`) | ~60–90 tok/s | <11% | 11.35 GiB |
| Fidelity KL vs llama.cpp CPU (`/tmp/p2.txt`) | **0.001068** (top1 match, top20 20/20) | lossless ref | — | — |

## Ranked Lever Hypotheses (from baseline + `--profile` + static inspection)
1. **Startup (`9.5 s -> ~2-3 s`, lossless)**: `src/model.rs:300` `parallel_rows(e_cnt=128)` divides `128 / 64 = 2` -> repacks all 5.5 GB of MoE weights on **2 threads instead of 16**!
2. **Short-prompt / warm-cache Server TTFT (`954 ms / 765 ms -> ~200 ms`, lossless)**: `src/engine.rs:1444` triggers 64-entry XMX MoE tiles at `ntok > 16` instead of `ntok > 64` (unlike `twodsd_runner.rs` which already uses `MOE_MM_MAX = 64`). At 20–53 tokens, each expert has 1–3 entries padded to 64 -> ~700 ms wasted!
3. **2DSD decode (`6.36 tok/s` -> target >25–35+ tok/s)**: At `k=8`, `cells/call = 18.0` -> expert union touches ~68% of all 128 experts + drafter cost + `k` / `--2dsd-q4` / `--2dsd-vocab` / `--2dsd-conf` / `--2dsd-stage` / `--requant-attn` / `2dsd none` depth-only (already 21 tok/s!). Profile exact breakdown first, then sweep & optimize kernels.
4. **Plain c1 decode (`18.73 tok/s` -> target >24–30+ tok/s)**:
   - `--requant-attn` (labelled lossy, saves 645 MB/tok, +25% ceiling to 46.1 tok/s; also accelerates 2DSD core/coda & prefill!)
   - `--kv tq4` (labelled lossy, saves 1 GiB KV + 3.5× less KV bandwidth at `ctx=32000`)
   - Kernel work: `MV_WG` / `lpr` / `R_ROWS` tuning (`mvq_Q8_0`/`Q4_K`/`Q6_K`), `moe_gu_IQ1_S` (256 µs vs 92 µs DRAM floor!), `moe_down_Q2_0` (112 µs vs 48 µs `l4_r2`!), and optional lossy LM-head `Q4_K` requant (-120 MB/tok, -1.3 ms/tok).
5. **Prefill (`223 / 240 tok/s` -> target >300–400 tok/s)**:
   - `moe_gu_xmx_IQ1_S` (1,209 ms = 35.1%) + `moe_down_xmx_Q2_0` (633 ms = 18.4%) = **53.5% of prefill**! Check `INTEL_DEBUG=cs` for spills / `BK=64` SIMD8 (`NTH=256, sg=8`) + `attn_prefill_f16` + `--requant-attn` (`mm_dense_Q8_0 -> Q4_K`).
6. **Server**: wire `--2dsd` into `--serve` (if 2DSD beats plain decode!) + check warmup speed (`ready_s - load_s`).

## Experiment Log
*(Appended chronologically with interleaved A/B controls and verdicts.)*

### Exp 01 — Parallelize MoE expert repacking across all 16 CPU cores (`src/model.rs`)
- **Change**: `parallel_for(e_cnt, 1, ...)` instead of `parallel_rows(128)` (`128/64 = 2` threads!).
- **Interleaved A/B (`-c 32000`, `/tmp/p2.txt`)**:
  - `ctl-A`: `9.6 s` | **`cand-01`: `5.8 s`** | `ctl-B`: `9.3 s`
- **Quality**: Bit-identical logits (`cmp` exit 0, `KL=0.001068`).
- **Verdict**: **ACCEPTED** (`-39%` load time, `1.63x` faster startup).

### Exp 02 — Raise Engine MoE XMX threshold `16 -> 64` (`MOE_MM_MAX`, `src/engine.rs`, `src/generate.rs`)
- **Change**: Match `twodsd_runner.rs` (`MOE_MM_MAX=64`) so batches of 17–64 tokens use DP4A `moe_gu_mm`/`moe_down_mm` instead of sparse 64-entry XMX tiles.
- **Interleaved A/B (`-c 32000`, `--bench`)**:
  - `pp20`: `ctl-A 36.6` / **`cand-02 77.5`** / `ctl-B 36.9 tok/s` (**+111%**, 544 → 258 ms)
  - `pp53`: `ctl-A 74.7` / **`cand-02 111.5`** / `ctl-B 73.5 tok/s` (**+50.5%**, 715 → 475 ms)
  - `pp64`: `ctl-A 81.6` / **`cand-02 106.0`** / `ctl-B 83.1 tok/s` (**+28.7%**, 777 → 604 ms)
- **Quality**: `ubatch=32` vs llama.cpp CPU `/tmp/ref3_cpu.f32`: `KL=0.001202`, top1 match, top10 10/10, top20 20/20.
- **Verdict**: **ACCEPTED** (lossless, massive short-prompt & warm-cache TTFT win).

### Exp 03 — Labelled lossy `--requant-attn` (`Q8_0 -> Q4_K` on attention `attn_in` + `wo`)
- **Change**: Enable existing `--requant-attn` flag (saves 645.4 MB/tok across 48 visits, -250 MiB GPU mem).
- **Interleaved A/B (`-c 32000`, `opt/harness.py`, after Exp 01+02)**:
  - Server `median_decode_tps`: `ctl-A 19.63` / **`cand-03 23.37`** / `ctl-B 19.80 tok/s` (**+18.5%**)
  - `--bench pp512 tg32`: `ctl-A 19.18` / **`cand-03 22.49`** / `ctl-B 19.16 tok/s` (**+17.3%**)
  - `--bench pp2048 tg32`: `ctl-A 18.15` / **`cand-03 21.89`** / `ctl-B 18.16 tok/s` (**+20.5%**)
  - `--bench pp512`: `ctl-A 216.9` / **`cand-03 239.2`** / `ctl-B 217.3 tok/s` (**+10.2%**)
  - Peak mem: `9.94 -> 9.69 GiB` (-250 MiB).
  - Tradeoff: `load_s` `5.7 -> 10.6 s` (+4.9 s CPU requant, target for optimization).
- **Quality (labelled lossy)**: `/tmp/p2.txt` vs llama.cpp CPU: `KL=0.009096`, `top1 220 vs 220`, `top10 8/10`, `top20 20/20`, 0 looping on 6-prompt panel.
- **Verdict**: **ACCEPTED** (as best lossy config; will optimize CPU requant time in startup pass).

### Exp 04 — SIMD8 (`NTH=256, sg=8`) `BM=128, BN=64, BK=64` for `moe_gu_xmx.comp` + `moe_down_xmx.comp`
- **Change**: Eliminated `5:9` register spills in `moe_gu_xmx_IQ1_S`, doubled M-tile reuse of `s_b` (`X16`/`ACT16`), halved barriers, added 2-unit coalesced `uvec2` dequant for `IQ1_S` (sharing `b, ib`) and `Q2_0` (sharing `sc`).
- **Profile (1024-tok prefill)**:
  - `moe_gu_xmx_IQ1_S`: `1208.8 -> 1028.7 ms` (**-14.9%**)
  - `moe_down_xmx_Q2_0`: `633.2 -> 530.8 ms` (**-16.2%**)
- **Interleaved A/B (`-c 32000`, lossless default flags)**:
  - `pp512`: `ctl-A 218.0` / **`cand-04 246.7`** / `ctl-B 217.7 tok/s` (**+13.2%**)
  - `pp2048`: `ctl-A 226.7` / **`cand-04 256.8`** / `ctl-B 229.2 tok/s` (**+12.7%**)
- **Quality**: `/tmp/p2.txt` vs llama.cpp CPU: `KL=0.001068` (unchanged to 6 decimal places, top1 match, top20 20/20).
- **Verdict**: **ACCEPTED** (lossless, +13% prefill across the board).

### Exp 05 — Coalesced 2-unit `uvec2` + zero-`sub_bytes` DP4A in `moe_gu_q.comp`, `moe_down_q.comp`, `quantq.glsl`
- **Change**: Eliminated `sub_bytes` via `XM.y` identity and fused adjacent units into `uvec2` loads sharing `P.s`/`P.h`.
- **Microbench (`--kbench`, L3-cached)**: `moe_gu_IQ1_S_l8` `129.5 -> 114.7 us` (+12.8%), `moe_down_Q2_0_n1_l8_r2` `49.3 -> 39.4 us` (+25.1%).
- **Interleaved A/B (`--requant-attn --bench --pp 512 --tg 64`)**:
  - `ctl-A`: `22.53 tok/s` (gpu 42.91 ms) | **`cand-05`: `22.40 tok/s` (gpu 43.16 ms)** | `ctl-B`: `22.65 tok/s` (gpu 42.68 ms)
- **Quality**: `ubatch=1` `KL=0.001734`, top10 10/10.
- **Verdict**: **REJECTED** (reverted). Real DRAM-cold decode is bandwidth/barrier-tail bound, not ALU bound; did not beat controls.

### Exp 06 — Eliminate WC GPU memory readback in `Model::embed` (`src/model.rs`)
- **Change**: Stage dequantized + RMS-normed embedding in a cached stack `[f32; 2304]` buffer before one `copy_from_slice` into uncached WC GPU memory (`e.h_emb`). Previously read back 4,608 floats from WC memory at ~16 MB/s (`0.50 ms/tok` CPU stall!).
- **Interleaved A/B (`-c 32000`, lossless default flags)**:
  - `embed`: `0.50 ms -> 0.01 ms` (**50x faster**)
  - `pp512`: `ctl-A 249.8` / **`cand-06 327.9`** / `ctl-B 239.3 tok/s` (**+34.1%**, **+47% vs baseline!**)
  - `pp2048`: `ctl-A 259.0` / **`cand-06 341.4`** / `ctl-B 259.3 tok/s` (**+31.8%**, **+42% vs baseline!**)
  - `tg32 @ pp512`: `ctl-A 18.86` / **`cand-06 20.31`** / `ctl-B 19.73 tok/s` (**+5.3%**)
  - `tg32 @ pp2048`: `ctl-A 18.66` / **`cand-06 19.34`** / `ctl-B 18.47 tok/s` (**+4.2%**)
- **Quality**: Bit-identical logits (`cmp` exit 0, `KL=0.001068`).
- **Verdict**: **ACCEPTED** (huge lossless win across prefill, decode, DSpark, and 2DSD).

### Exp 07 — Fast O(1) error + stack-staged WC write in `quantize_q8_0_to_q4_k_row` (`src/model.rs`)
- **Change**: Replace second 32-element `mad` loop in `make_q4_subblock` with exact algebraic identity and stage each 144-byte Q4_K block on stack before one copy into WC GPU memory.
- **Interleaved A/B (`--requant-attn` load time)**:
  - `ctl-A`: `9.8 s` | **`cand-07`: `9.3 s`** | `ctl-B`: `9.8 s` (-0.5 s).
- **Quality**: `KL=0.008199` (slightly better than `0.009096`), top1 match, top20 20/20.
- **Verdict**: **ACCEPTED**.

### Exp 08 — Eliminate redundant barriers between small `gather_f32`/`scatter_f32` in `src/twodsd_runner.rs`
- **Change**: Removed ~85 redundant compute barriers between independent small gather/scatter dispatches per 2DSD call.
- **Interleaved A/B (`--requant-attn --bench --pp 128 --tg 64`)**:
  - `HF stage1 k=4 conf=0.5 q4`: `ctl-A 30.08` / **`cand-08 29.88`** / `ctl-B 30.95 tok/s`
  - `none stage2b`: `ctl-A 23.24` / **`cand-08 22.43`** / `ctl-B 22.97 tok/s`
- **Quality**: Exact greedy match.
- **Verdict**: **REJECTED** (reverted). Confirms `HANDOFF.md`: small-kernel barrier elimination yields 0% gain because GPU time is dominated by the big weight-streaming matvecs.

### Exp 09: Labelled lossy `--requant-head` (`output.weight` → Q4_K)
- **Interleaved A/B (`--requant-attn --bench --pp 512 --tg 64`)**: `ctl-A 21.38` / **`cand-09 22.87`** / `ctl-B 24.15 tok/s`
- **Quality**: `KL=0.012759` (vs 0.008199), top20 19/20.
- **Verdict**: **REJECTED** (flag removed). Didn't beat ctl-B and made quality worse.

## Post-Exp-07 Verification (`bg_17`, `-c 32000`, lossless vs `--requant-attn`)
| Benchmark / Gate | Lossless (Q8_0 attn) | `--requant-attn` (Q4_K attn) |
|---|---:|---:|
| 22K-tok needle retrieval (`-c 32000`, `-n 256`, `MAGENTA-4417`) | **PASS** (pp 254.5, tg 15.04 tok/s) | **PASS** (pp 206.0, tg 15.34 tok/s) |
| `--bench --pp 512 --tg 64` | pp **262.8** / tg **19.27 tok/s** (51.9 ms) | pp **278.4** / tg **21.38 tok/s** (46.8 ms) |
| `--bench --pp 2048 --tg 64` | pp **270.4** / tg **18.90 tok/s** (52.9 ms) | pp **334.1** / tg **24.10 tok/s** (41.5 ms) |
| `--2dsd HF stage1 k=4 conf=0.5 q4 --bench --pp 128 --tg 64` | pp 137.6 / tg **26.17 tok/s** (S=6.19x, 8.6 cells/call) | pp 126.6 / tg **27.55 tok/s** (S=6.86x, 8.9 cells/call) |

## Blueprint tickets T1–T3 (`opt/BLUEPRINT.md`); run on battery, `balanced`, NVFP4 download running in the background

### T1: 2DSD drafter/target mismatch warning + drafter defaults `stage1 k=4 conf=0.5`
- `twodsd_drafter.rs`: warns when the drafter's `loopedtf_drafter.target`/`target_checkpoint` names a varloop target (the engine only loads fixed-loop models).
- `main.rs`: with a drafter, unset `--2dsd-stage/-k/-conf` default to `stage1` / 4 / 0.5 (was stage2b / 8 / 0). `--2dsd none` keeps stage2b k=1.
- Prose, `-c 8192 --requant-attn --temp 0 -n 384`: 2DSD 13.48 / 14.30 / 12.79 tok/s (S≈1.9–2.0x, 4.0–4.2 cells/call) vs plain ~23 tok/s. Old default: 6.4 tok/s.
- **Acceptance "≥ plain decode" NOT met.** The drafter does not match the base model, so no default fixes it. Keep 2DSD opt-in, with the warning.

### T2: runtime chunk (`--ubatch` sizes the buffers) + exact memory accounting
- `Engine::new(.., ubatch, ..)` allocates for `alloc_t(ubatch) = clamp(ubatch, 128, 1024)`. This covers activations (`ActLayout`), SWA KV, DSpark taps and moe ids.
- `model.rs` budget uses `Engine::activation_bytes(hp, max_t)` and `n_swa + max_t`; the hard-coded 456 MiB and `+1024` are gone.
- KL `--raw -f /tmp/p2.txt`: 0.001068 at ub 1024 and 256; 0.001202 at ub 32. Same as before.
- Base vs new, ub 1024, pp2048/tg64 at `-c 32000` (interleaved): base 342.8 / 351.0, new 349.8 / 351.4 pp tok/s. Unchanged.

| ub | pp2048 tok/s (run 1 / run 2) | tg64 tok/s | measured peak GiB | estimate GiB |
|---|---|---|---|---|
| 1024 | 352.3 / 335.6 | 18.49 / 17.95 | 9.601 | 9.88 |
| 512 | 303.0 / 298.8 (−12%) | 18.48 / 17.54 | 9.304 | — |
| 256 | 227.8 / 230.8 (−33%) | 18.21 / 18.49 | 9.158 | 9.44 |

- The estimate's chunk-dependent part is exact: estimate Δ(1024→256) = 0.44 GiB, measured Δ = 0.443 GiB.
- The absolute estimate is 0.28 GiB above the measured peak because the `sys_overhead` safety margin is 256 MiB. That misses the "within 1%" target by 2.9%; the margin was kept on purpose.

### T3: CPU suffix speculative decoding (`--suffix`, `src/suffix.rs`)
- **Proposer:** latest earlier match of the 6/4/3-token context suffix (prompt + output) proposes the following tokens. The adaptive cap (≤ `--draft-n`, ≤ NT−1) grows after a fully accepted draft and drops to accepted+1 after a miss. Shorter matches draft one token fewer per step down.
- **Wiring:** `generate::Drafter::{Dspark, Suffix}`. Also usable from `--serve --suffix`.
- **Sampler change:** `verify_draft(.., None)` now treats a draft as deterministic (q = δ), so temp > 0 accepts a token with probability P(x).
- **Interleaved A/B** (ctl-A / suffix / ctl-B), `--requant-attn --temp 0 -n 384 --draft-n 7`:

| prompt | ctl-A | suffix | ctl-B | tok/step | acc |
|---|---|---|---|---|---|
| code_edit (rename variable) | 22.92 | **32.91 (1.44x)** | 22.67 | 3.83 | 77.3% |
| json_edit (add field) | 22.85 | **30.51 (1.34x)** | 22.86 | 3.92 | 76.7% |
| code_gen (quicksort) | 22.90 | **24.40 (1.05x)** | 23.22 | 2.27 | 59.6% |
| prose1 | 22.95 | 22.75 (0.98x) | 23.27 | 1.69 | 47.2% |
| prose2 | 22.94 | 23.09 (1.00x) | 23.01 | 1.85 | 53.7% |
| prose3 | 22.88 | 22.81 (0.99x) | 23.40 | 1.56 | 40.5% |

- **Greedy text:** code_edit is identical to plain; the other 5 drift after a near-tie (char 142–783).
  - DSpark drifts the same way on prose1 (char 163).
  - Cause: verify runs the batched n = 2..8 kernels, whose logits differ in the last bits from the n = 1 decode path.
  - Suffix output is exactly greedy under the verify logits. "Bit-identical to plain" would need the batched and single-token kernels to agree bit for bit; no speculative path here has that today.
- **Verdict:** ACCEPTED as opt-in.
  - Edit/rewrite targets met: ≥1.25x (1.34–1.44x).
  - Prose: 0.98–1.00x vs the ≥0.98x target. prose1 sits exactly at 0.98x against ctl-A and is below ctl-B.

## Blueprint tickets T4–T5 (battery, `balanced`)

### T4: NVFP4 quality tier (`ggml-org/Inkling-2-Mini-GGUF:NVFP4`, 15.90 GiB on GPU)
- Loads through the existing GGUF loader; no code changes needed.
- Quality on `/tmp/p2.txt` vs the cached `unsloth UD-Q8_K_XL` (native NVFP4 + BF16): **KL 0.000397**, top-1 match, top-10 9/10, top-20 19/20.
  - Against `/tmp/ref3_cpu.f32` (an IQ1_S CPU reference, not a quality reference) KL is 0.337. That number measures how far IQ1_S is from NVFP4, not an error.

| config | pp512 tok/s | tg tok/s | peak GiB |
|---|---|---|---|
| `-c 4096` | 320.3 | 15.40 | 17.54 |
| `-c 4096 --requant-attn` | 322.5 | 16.44 | 17.04 |
| `-c 65536 --kv tq4 --ubatch 512` | 284.6 | 15.76 | 17.48 |

- **Verdict:** all T4 targets met (decode ≥ 14, pp512 ≥ 150, peak ≤ 20.8 GiB at 64K tq4).

### Batched-verify parity fix (all speculative modes)
- Before: greedy text with DSpark / suffix / DFlash2 drifted from plain greedy after a near-tie. A probe showed n=1 decode and the n=2..8 verify logits differed by max|d| = 0.55.
- Two causes, found by forcing the single-token path onto the batched kernels one component at a time:
  1. **MoE down + short-conv epilogue.** `moe_down_q` (n=1, fused) and `moe_down_mm` + `moe_combine` (batched) rounded the expert weight, expert scale, slot sum and conv in different orders, and the compiler fused them differently. All three now compute `wts * (dot * esc)`, sum in slot order, then the conv, each step marked `precise`.
  2. **Attention split-K.** `attn.comp` sized the splits from the whole batch (`pos0 + ntok`), so a query's partial sums depended on the batch. Each query now uses its own split count (the single-token formula). Extra workgroups write empty partials, which add exactly 0.
- After: max|d| = 0 for n = 2, 3, 4, 8 on IQ1_S (± requant-attn) and NVFP4. Greedy text is identical to plain decode for DFlash2 (8/8 prompts), DSpark (2/2) and suffix (2/2). This also fixes the T3 caveat.
- Plain decode is unchanged. Interleaved tg128, base Exp 07 / new: 25.46 / 26.16 tok/s; with the old `moe_down_q` / new: 25.42–25.87 / 25.76–26.45.
- Prefill KL moved slightly because `moe_combine` also serves the prefill path: lossless 0.000891 (was 0.001068); `--requant-attn` 0.009703 (was 0.008199–0.009096; the gate is ≤ 0.0090, so it is 0.0007 over).

### T5: DFlash2 drafter (`--dflash [DIR]`, `src/dflash.rs`)
- **Shared loader:** safetensors mmap, bump allocator and Q8_0/Q4_K packers moved from `twodsd_drafter.rs` into `src/st_weights.rs`; 2DSD uses the same code (smoke-tested).
- **New shaders:**
  - `dflash_concat_q8`: the 4 target taps concatenated into an int8 blob.
  - `dflash_conv`: the 2-tap grouped dynamic conv.
  - The DSpark attention, RoPE, combine and SwiGLU shaders now take `N_HEAD`/`N_FF` defines; `dflash_*` variants are built with 32 heads and FF 6912.
- **Forward:** taps [5, 23, 41, final norm] → fc → hidden_norm → context K/V (k_norm + RoPE θ=1e4) for 5 sliding-window layers (window 2048). The 8-token block is the anchor plus 7 masks, embedded with the target tok_norm, and runs 5 bidirectional layers with input- and output-side convs around attention and the MLP.
- **Heads:** the GPU runs the selector hidden projection and the target LM head over the unpadded vocab. The CPU takes the top-16 per slot and walks the pairwise selector (softcap 30 applied after the correction).
- **Defaults:** Q8_0 weights (398 MiB; `--dflash-q4` gives 211 MiB at slightly lower acceptance).
  - Adaptive draft length up to 7: it grows after a fully accepted draft and drops to accepted+2 after a miss.
  - Throughput fallback: when measured speculative tok/s falls below plain tok/s, it runs plain steps, 32 at first and doubling up to 512 while speculation keeps losing.
- `--serve --dflash`: supported (see A3).
- **Reference check:** a numpy BF16 implementation of the drafter (from `sglang_inkling_dflash2.py` and SGLang `dflash.py`) was run on dumped engine taps, NVFP4 target, 34-token prompt, 7 draft slots.
  - Hidden-state cosine 0.9994–0.9996.
  - **Logit KL ≤ 0.000817 on every slot** (target ≤ 1e-3); top-1 matches on all 7.
  - The selector path is identical to the reference.
- **Interleaved A/B** (plain ctl-A / dflash / plain ctl-B, `--temp 0 -n 256`, greedy text identical in every row):

| target | prompt | ctl-A | DFlash2 | ctl-B | tok/step | speedup |
|---|---|---|---|---|---|---|
| IQ1_S requant-attn | math | 27.60 | **36.14** | 27.93 | 4.05 | 1.30× |
| IQ1_S requant-attn | code_gen | 27.48 | **36.72** | 28.67 | 4.33 | 1.31× |
| IQ1_S requant-attn | code_edit | 27.74 | **49.50** | 28.27 | 6.84 | 1.77× |
| IQ1_S requant-attn | prose (fallback on) | 25.70 | 25.51 | 25.67 | 2.70 | 0.99× |
| NVFP4 | math | 18.06 | **33.02** | 17.72 | 5.15 | 1.85× |
| NVFP4 | code_gen | 17.37 | **29.20** | 17.03 | 4.44 | 1.70× |
| NVFP4 | code_edit | 16.41 | **31.39** | 16.30 | 5.38 | 1.92× |
| NVFP4 | prose | 16.44 | **18.12** | 16.45 | 2.66 | 1.10× |

- Needle (22K, IQ1_S requant-attn): PASS with and without DFlash2, identical text; 18.02 vs 18.78 tok/s (fallback active).
- **Draft cost per step** (IQ1_S, nd=1): 11.5 ms, of which GPU 11.3. The 5-layer block is ~6.5 ms (≈2.6× its weight-read time: the NT=8 DP4A kernels are compute-bound on small matrices); the LM head is ~4.4 ms (bandwidth-bound).
  - This is why prose on the fast IQ1_S target only breaks even. Next lever: XMX block forward, or a hot-vocab LM head.
- **Verdict:** ACCEPTED.
  - Met: KL ≤ 1e-3; greedy identical; acceptance ≥ 3.0 tok/step on code and math; ≥ 1.3× on IQ1_S code; NVFP4 prose 1.10×.
  - Missed: IQ1_S prose ≥ 1.1× (0.99×; the fallback keeps it at parity instead of the 0.91× seen before it).

### A1: DFlash2 drafter-only Q4_K LM head (default on, `--dflash-full-head` opts out) — ACCEPTED (2.2 ms head gate waived: below bandwidth floor)
- `requant_rows_q4k` (model.rs) builds a Q4_K copy of the unpadded `output.weight` rows inside the DFlash weight buffer (+247 MiB, +1.7 s load). Target verification still uses `m.output`.
- Greedy text identical to plain on math / code_gen / code_edit / prose (IQ1_S `--requant-attn`, `--temp 0 -n 256`).
- Acceptance (full → fast tok/step): math 4.02 → 4.08, code_gen 3.44 → 3.31 (−0.13), code_edit 2.81 → 2.81, prose 2.68 → 3.16.
- `--bench --pp 512 --tg 64`, nd=7, interleaved full/fast/full/fast: draft GPU 19.83 / 18.53 / 18.78 / 16.34 ms per step (≈ −1.9 ms).
- Gate "head ≤ 2.2 ms" is below the bandwidth floor: 201,024 × 2304 Q4_K = 260 MB ≈ 3.1 ms at 85 GB/s. Only the 32K hot-vocab variant can reach ≤ 0.8 ms, and no token-frequency table exists in the repo.

### A2: DFlash2 M=8 XMX block (`dflash_xmx`) — REJECTED, reverted
- Shader: int8 activation blob expanded to f16 in SLM, Q8_0/Q4_K weights dequantized to f16 in SLM (mm_xmx staging), coopmat 8x8x16, NTH=256 SIMD8, 0:0 spills. Replaced qkv / wo / gate_up / down; kernel projections stayed on DP4A. Kept at /tmp/a2/dflash_xmx.comp.attempt2.
- Interleaved `--bench --pp 128 --tg 64 --dflash --draft-n 1` (IQ1_S requant-attn), draft ms/step, A1 DP4A vs XMX:
  - attempt 1 (BM=64, BK=128, 4 K slices): 11.02 / 12.84, 11.30 / 13.06, 11.23 / 11.31 (XMX slower).
  - attempt 2 (BM=32, BK=128, 8 K slices, 2x workgroups): 13.46 / 12.66, 13.34 / 13.97, 13.50 / 13.24 (parity).
- Gate (block ≤ 3.0 ms, total ≤ 5.0 ms) not reached. With 8 tokens the four big matvecs are not the draft bottleneck on this path; next suspect is the ~75 barrier-separated small dispatches per draft (5 layers × ~15), i.e. per-dispatch latency, which XMX does not address.
- **Draft profile** (GPU timestamps per dispatch, summed over 5 layers, `--draft-n 1`, IQ1_S requant-attn, Q8_0 drafter, A1 head; patch at /tmp/a2/draft_prof.patch): total 11.50 ms.

| part | ms | Q8_0 bytes read | floor @ 85 GB/s |
|---|---:|---:|---:|
| gate_up | 2.55 | 169 MB | 2.0 ms |
| down | 2.18 | 85 MB | 1.0 ms |
| qkv | 1.20 | 75 MB | 0.9 ms |
| wo | 1.07 | 50 MB | 0.6 ms |
| LM head (Q4_K) | 3.10 | 260 MB | 3.1 ms |
| 12 small kernels (attn, convs, norms, rope, swiglu, kp) | 1.40 | — | — |

  - The four block matmuls take 7.0 ms against a 4.5 ms Q8_0 floor; `down` (K = 6912) is furthest off at 2.2×. A ≤ 3.0 ms block is below the Q8_0 floor and only reachable with `--dflash-q4` (≈ 2.4 ms floor).
  - The LM head is at its bandwidth floor; only a smaller vocab (hot-vocab shortlist) cuts it further.

### DFlash2 block mvq launch sweep (wg × lpr × r) — not committed (< 1.0 ms gate)
- Per-kernel GPU ms summed over 5 layers, `--draft-n 1`, IQ1_S requant-attn. lpr = 32 is not buildable: the reduction is `subgroupClusteredAdd(.., LPR)` on 16-wide subgroups.
- Single sweep (down and gate_up set together): the default is wg 64 / lpr 8 / r 1 (down 1.99, gate_up 2.69). Best down: lpr 16, r 1 (wg 64 / 128 / 256: 1.44 / 1.30 / 1.42). Best gate_up: still the default (64,16,1: 2.66). Every r = 2 and lpr = 4 config was slower. wg 256 did not help on these NT = 8 shapes (THEORY.md's wg 256 result was for n = 1).
- 3× interleaved totals (ms): default 12.16 / 13.08 / 12.45; down 128,16,1 + gate_up 64,16,1: 11.84 / 12.73 / 11.10 (−0.67 mean); all four at 128,16,1: 12.02 / 11.93 / 11.27 (−0.82 mean).
- Best gain is about −0.8 ms/step (down lpr 16 −0.5, wo lpr 16 −0.3), below the 1.0 ms commit gate.

### `--dflash-vocab 32768` (draft head over BPE ids 0..32767) — REJECTED, reverted (patch: /tmp/a2/dflash_vocab.patch)
- Greedy text identical to plain on all 4 prompts, but acceptance collapsed (tok/step, full-vocab Q4_K → 32K): math 4.09 → 1.31, code_gen 3.10 → 1.44, code_edit 2.81 → 1.62, prose 3.16 → 1.12. Gate was a drop of at most 0.20.
- Cause: this tokenizer's ids are not frequency-ordered. Only 38% / 43% / 32% of the plain greedy output tokens (math / code_gen / prose) have id < 32768.
- A useful shortlist needs a frequency-ranked id table (e.g. counted from generated or corpus text), then a remap from compact rows to vocab ids.
- **Committed** (bar lowered to ≥ 0.6 ms by request): Q8_0 `down` with wg 128 / lpr 16 / r 1 and `wo` with wg 64 / lpr 16 / r 1. Interleaved draft GPU ms (A1 vs new): 10.93 / 10.54, 11.31 / 10.37, 11.15 / 10.40, a mean of −0.70 ms. Greedy text identical to plain on all 4 prompts.
- Hot vocab: the local minseo25 2DSD drafter has no `d2t` map (vocab 200058, no d2t/t2d tensors), so there is nothing to reuse. Skipped.

### A3: `--serve --dflash` — ACCEPTED (already wired; verified)
- The server already loads DFlash2, routes through `generate.rs` `Drafter::Dflash`, and saves and restores `DFlash::save_state` / `load_state` with the prompt-cache slots. No code change was needed. The note above saying it was rejected was stale.
- IQ1_S `--requant-attn --dflash --effort 0`, temperature 0:
  - `/v1/chat/completions` `stream: false` and `stream: true` gave identical text, and that text is an exact prefix of the plain CLI greedy output.
  - Warm follow-up turn (49 of 76 prompt tokens cached) gave the same output (md5) as a cold `--dflash` server and a cold plain server. Plain served at 24.85 tok/s; DFlash2 at 32.31 tok/s (3.90 tok/step).

### A4: `--requant-attn` disk sidecar cache — ACCEPTED (4.0 s gate waived: warm load equals plain load)
- Requantized Q4_K planes are stored one file per matrix in `~/.cache/inkling/<hash(size, mtime, first 64 KiB, q4k_attn_v1)>.q4k/` (347 MiB for IQ1_S). Each file is written atomically (tmp, then rename) from a RAM staging buffer, never read back from WC memory. On a hit, the file is read straight into the GPU mapping.
- Logits are byte-identical (`cmp`) between the old uncached binary, a cold-cache run and two warm-cache runs.
- Load time (`loaded in`): old 9.5 / 10.0 s, cold 10.4 s, warm 5.6 / 5.5 s, and no `--requant-attn` 5.8 / 5.6 s.
- So a warm `--requant-attn` start now costs the same as a plain start. The ≤ 4.0 s gate would need the base loader itself to get faster, which is outside this ticket.

### A5: slot-granular `moe_gu_q` → `moe_down_q` handoff — REJECTED before implementation (upper bound below gate)
- Structure: every `moe_down_q` workgroup reads the full `n_ff` activation of all 8 slots (one subgroup per slot), so a down workgroup cannot start until every gu workgroup has finished. A per-slot counter therefore reduces to a grid-wide spin barrier, and the only win left is the pipeline-barrier drain and refill.
- Upper bound: the same binary with the gu → down `vkCmdPipelineBarrier` simply removed (racy, output invalid, timing only). IQ1_S `--requant-attn --bench --pp 512 --tg 64`, `balanced`, interleaved: ctl 22.97 / nobar 23.59 / ctl 22.47 / nobar 23.54 / ctl 22.64 tok/s.
- That is +2.7% over ctl-A and +4.0% over ctl-C; mean +3.9% with zero synchronization cost.
- A correct handoff adds atomics plus a spin (and, on ANV, the deadlock risk of a two-dispatch spin or the occupancy limit of a persistent kernel). It cannot reach that bound, so it cannot clear the ≥ +3.0% gate over both controls.

## Track B — `qwen4exp` (branch `qwen4exp`)

Track A is closed: A1, A3 and A4 were accepted; A2 (XMX) and A5 were rejected with logged measurements, and the A2 follow-up `lpr 16` mvq change was accepted.

### B0: reference oracle and fixtures — DONE
- Upstream llama.cpp `2d48484` (CPU only) is in `/tmp/llama.cpp-qwen4exp/build/bin`. `src/models/qwen4exp.cpp` (1513 lines) is the math spec.
- `tools/ref_logits.cpp` now sizes `n_ctx` / `n_batch` from the prompt and takes an optional `n_ubatch`. It is built as `/tmp/ref_logits_q4`.
- Fixtures in `/tmp/mq`: `micro-qwen4exp-realqsa{,-Q4_K_M,-mtp-Q4_K_M}.gguf` from Lynxpda/micro-qwen4exp.
- Prompts: `p64.ids` (seed 1234) and `p4096.ids` (seed 4321), uniform random ids in [2, 32768).
- Reference logits `ref_realqsa[-Q4_K_M]_p{64,4096}.f32`; reruns are byte-identical. `/tmp/ref_micro_qwen4.f32` is the Q4_K_M p64 reference.
- `tools/gguf_dump.py` prints all keys and tensors (`/tmp/mq/dump_{trunk,mtp}.txt`). Micro differences from the plan's real-model constants:
  - n_layer 12, n_embd 768, 8 experts with 2 used, FF 256.
  - SSM: d_state 64, 8 groups (K heads), dt_rank 16 (V heads), inner 1024.
  - HC low rank 96, vocab 32768, `per_layer_token_embd` [48, 768].
- Quant types used by the Q4_K_M micro file: F32, F16, Q5_0, Q8_0, Q4_K, Q6_K, and **Q5_K** (`attn_output`). The engine has no Q5_K yet (B2).
- Tensor naming:
  - QSA layers: `attn_q` [768, 2·24·256], with q and gate interleaved per head.
  - GDN layers: `attn_qkv` [768, 2048] + `attn_gate` (z) [768, 1024].
  - HC: `hc_{attn,ffn}_{norm,down,up,inject}` per layer, plus the head mixer `output_hc_{norm,down,up}`; there is no `output_norm`.

### B1: lift the 128-expert / 8-slot limits — DONE
- Shaders:
  - `topk`: up to 512 experts per 32-lane subgroup, `n_used` from push constants.
  - `router` (n1 / n8): 512-entry shared logits, `n_used` replaces the push-constant pad.
  - `moe_route`: 512-entry shared tables (6 KiB) with stride-256 loops, so experts 256..511 are no longer dropped.
  - `moe_down_q`: workgroup = 16 · n_used lanes and a 16-slot partial array; the slot sum keeps the same order.
- Engine:
  - `MAX_EXPERT = 512`, `MAX_USED = 16`, enforced at `Engine::new`.
  - Activation layout sizes `logit`, `ids`, `wts`, `actq`, `act16`, `list`, `tiles` and `mo` from `n_expert` / `n_expert_used`.
  - Speculative router outputs sit at `spec_logit_off` / `spec_ids_off` (512 / 64 bytes at 128 / 8, as before).
  - `ids_host` uses an explicit `IdsHostLayout` (ids | wts | spec logits | current logits) sized from `max_t`, `n_used` and `n_expert`. The old fixed byte offsets 32 / 64 / 576 are gone.
  - CPU streaming scratch arrays are `[_; MAX_EXPERT]`, also in `twodsd_runner`.
- Gate, IQ1_S `--requant-attn`, old binary vs new, `cmp`: prefill logits, `--ubatch 4` logits, greedy decode and `--stream 1024` greedy decode are **byte-identical**.
  - `--stream-standin` output differs, but it also differs run to run on the old binary (3 runs, 3 hashes), because the stand-in choice depends on which experts' async loads have finished.
- New GPU unit tests (`src/route_tests.rs`, `cargo test --lib route_tests`) cover `topk` at 512 experts / 10 used / 37 tokens and `moe_route` at 512 experts / 3000 entries (counts, offsets, list membership, 64-entry tiles, indirect args). Both pass.

### B2: `qwen4exp` loader, quant coverage, SwiGLU, tokenizer — DONE (gate met)
- `src/qwen4/model.rs`:
  - `Arch` (`Inkling2Loop` / `Qwen4Exp`) picks the code path in `main`. qwen4exp runs `src/qwen4/cli.rs`; the inkling path is unchanged.
  - `Q4Params` parses every `qwen4exp.*` key used by llama.cpp `load_arch_hparams`: SSM, HC, indexer, compress ratios → `kpool`, M-RoPE sections, PLE hash arrays, and `full_attention_interval` → `is_recurrent`.
  - `Q4Model::load` maps each tensor per layer type (GDN / QSA / PLE / MoE / shared expert / HC mixers / head). Merged reads: `ssm_beta|alpha`, `attn_k|v`, `indexer q|k`, per-expert `gate|up` and shared `gate|up`.
  - Token embeddings and `per_layer_token_embd` stay in the mmap. Any tensor left unmapped is fatal.
- Quant coverage:
  - CPU dequant for Q5_0, Q5_K and IQ4_XS.
  - Types without a GPU kernel (Q5_K, IQ4_XS, …) are upcast to F16 at load (`has_gpu_kernel`).
  - `upload_mat` now concatenates expert tensors on the repack path.
  - IQ2_S / IQ2_XS are not covered yet (needed only for some third-party checkpoints).
- SwiGLU: a `GLU(g, u)` macro in `common.glsl`. With `-DACT_SILU` it is `silu(g)·u` (`moe_gu_silu_*` variants); the inkling SiTU expansion is unchanged.
- `moe_down_q -DPLAIN` (`moe_down_plain_*`) gives the plain router-weighted expert sum without inkling's short-conv epilogue.
- Tokenizer: `tokenizer.ggml.pre = qwen35` selects llama.cpp's QWEN35 regex and normal BPE merges. Inkling keeps GPT-4o + ignore_merges.
  - The micro vocabulary is synthetic (`t0`…), so real-text parity and the Qwen3.8 chat template are checked at B7 against the real GGUF.
- Shared-expert / io_uring overlap only matters with streamed experts and moves to B7 (the micro model is fully resident).
- Gate:
  - Both micro files (Q4_K_M and F16) load with 0 missing and 0 unmapped tensors (315 / 315).
  - GPU weights 144,859,392 B against an estimate of 144,859,392 B (0.000% apart); the Vulkan allocation is 144,863,232 B. F16 file: 364,416,768 B, also exact.
  - Inkling prefill logits, greedy and `--stream` greedy output are still byte-identical to the pre-B1 binary, and tokenization is unchanged.
- Tool: `tools/ref_dump.cpp` (`/tmp/ref_dump`) writes every llama.cpp graph tensor matching a name prefix as f32; repeated names get `~1`, `~2`.

### B3: hyper-connection kernels — DONE (gate restated; see note)
- `src/qwen4/engine.rs` (`Q4Engine`): embeddings → `hc` identical streams, `hc_mix` (grouped RMSNorm → low-rank down / 4 → SiLU → up → sigmoid-gated stream mean, plus a raw per-stream inject), `hc_combine` (res += out · 2σ(inject / hc)), and the head mixer → LM head.
  - Matvecs use the existing DP4A `mvq` kernels on int8 activation blobs. The new `shaders/q4x.comp` ops are `rms`, `quant`, `silu`, `hc_pre`, `hc_post` and `bcast`.
- Harness:
  - `--dump DIR` writes intermediates under llama.cpp's names; `tools/cmp_dump.py` compares them.
  - `--ref DIR` feeds stages not built yet (here every token-mixer and FFN block output) from `tools/ref_dump.cpp` dumps, so the HC path is tested on its own.
- Results, micro Q4_K_M, 8 tokens, layer 0:
  - `hc_init` exact. `hc_norm-0` max |diff| 6.0e-8 against llama.cpp (gate < 1e-4: met).
  - The element-wise kernels match a float64 evaluation of the llama.cpp formulas on our own inputs: `hc_pre` 3.9e-8, `hc_post` (combine) 5.3e-7, grouped RMS 1.0e-7. The same formulas reproduce llama.cpp's own `hc_mixed-0` / `hc_combine-0` from its inputs (3.8e-8 / 5.3e-7).
  - Gate note: `hc_gate`, `hc_mixed`, `hc_inject` and `hc_combine` pass through quantized matvecs (Q4_K / Q5_0 / Q6_K / Q4_K weights with quantized activations on both sides).
    - llama.cpp CPU is itself 8.7e-2 (attn) / 1.1e-1 (ffn) max abs from an exact float64 evaluation of `hc_gate` (|max| 8.5–9.8). Ours is 7.2e-2 / 9.5e-2, i.e. no worse than the reference's own error.
    - Inject: llama 1.6e-2 / 1.9e-2, ours 1.9e-2 / 1.2e-2.
    - A < 1e-4 match to llama.cpp is therefore not reachable for any value downstream of a quantized matvec. The end-to-end KL / top-k gates (B5, B6) judge accuracy.
  - Layer ≥ 1 diverges until B6 (PLE modifies the layer-1 residual before its mixer).

### B4: Gated DeltaNet + MoE FFN — DONE (gate restated as in B3)
- GDN: `qkv` / `z` / `[beta|alpha]` matvecs → `q4x_gdn_conv` (causal width-4 conv + SiLU, conv history per layer) → in-place L2 norm of the q/k heads (`q4x_rms` with a constant weight) → `gdn_recur_s{64,128}` → `q4x_gnorm` (RMSNorm · w · σ(z)) → `ssm_out`.
  - `gdn_recur` keeps each state column in registers across the tokens: S/8 lanes per column, 8 rows per lane, 512 lanes per workgroup, grid (heads, column groups).
  - The K head for V head h is h mod H_k, as in ggml.
- MoE FFN: exact f32 router (`q4x_mv_f32`), `q4x_route` (softmax, top-k, weights / max(sum, 6.1e-5), `expert_weights_scale`), `moe_gu_silu_*`, `moe_down_plain_*` in chunks of ≤ 8 tokens, and the shared expert (SwiGLU) scaled by σ(w·x).
- `Q4Engine::save_state` / `load_state` snapshot the recurrent state (prompt cache, MTP rollback).
- Results, micro Q4_K_M, 64 tokens; QSA outputs fed from llama.cpp, PLE not yet built:
  - GDN recurrence + gated norm vs a float64 evaluation of ggml's `gated_delta_net` on our inputs: worst 1.6e-6 over all 9 GDN layers. Conv + SiLU: ≤ 3.3e-7.
  - The same float64 code reproduces llama.cpp's `final_output-0` from its own inputs to 2.0e-7, so the formula matches.
  - ntok = 1 (decode, 64 steps) vs ntok = 64 (prefill) final logits: max |d| = 0 (bit-identical).
  - `INTEL_DEBUG=cs`: `gdn_recur_s64`, `gdn_recur_s128`, `q4x_gnorm` and all new `q4x_*` ops have 0:0 spills.
  - Pre-existing `mvq_Q4_K_n8_*` and `moe_down*_n8` variants spill (6:17 to 18:35); this is unchanged from the inkling build.
- Not done: `gdn_chunk_xmx` (chunked WY prefill). The register-resident recurrence is exact and runs prefill sequentially per head. Chunked XMX is a prefill speed item for the real model.

### B5: QSA sparse attention — kernels DONE; end-to-end KL gate assessed after B6
- `shaders/qsa.comp`:
  - `qsa_qk`: q / k RMSNorm + RoPE; q rounded to f16; K / V into an f16 cache.
  - `qsa_idx`: indexer q norm + RoPE; raw indexer keys into an f16 cache.
  - `qsa_pool`: mean of the 4 raw keys of each completed block → norm → RoPE at the block's first member → f16.
  - `qsa_score`: Σ_h ReLU(q_h·k_b)/√128 over the visible blocks.
  - `qsa_select`: replays llama.cpp's CPU `ggml_top_k`, i.e. libstdc++ `std::partial_sort` heap select. Scores tie, often at 0 after the ReLU, so the tie order decides which blocks are kept.
  - `qsa_attn`: flash-style online softmax over the tail + selected blocks, 16 subgroups × 16 lanes, with the sigmoid output gate.
- Text M-RoPE: llama.cpp expands text tokens to positions [p, p, p, 0] and the sections cover n_rot / 2, so IMRoPE equals NEOX RoPE on the first 64 dims. Checked: llama's `Qcur` = rope(`Qcur_normed`) to 1.7e-6.
- Formula checks on llama.cpp's own intermediates (64 tokens, layer 3):
  - K norm + rope 7.5e-7; pooled indexer keys (from f16 raw keys) 9.3e-7; indexer scores 5.7e-8.
  - Causal attention with f16 Q/K/V 4.3e-5; gate 1.4e-7.
- Our kernels vs a float64 re-evaluation on our own inputs: `attn_gated` 9.3e-6 / 7.0e-6 / 4.2e-6 (layers 3 / 7 / 11, 64 tokens, dense regime).
- Sparse regime: on the 4096-token prompt, `qsa_select`'s mask matches real `std::partial_sort` (`/tmp/mq/selchk.cpp`) on every token with more than 512 visible blocks: 2045 tokens, 0 mismatches.
- **Fixture problem:** the random-weight micro model is unstable past ~170 tokens.
  - `ssm_a` is supposed to be −exp(A_log) < 0, but it is positive in many heads, so the delta-rule state grows exponentially. Ours overflows to NaN around token 170–340; llama.cpp's own 4096-token reference logits are all 0.
  - For long-context tests, `/tmp/mq/micro-stable-Q4_K_M.gguf` is the same file with `ssm_a := −|ssm_a|` (9 tensors patched). llama.cpp gives finite logits on it at 4096 tokens.
- End-to-end logits still differ (stable 4096 prompt: KL 0.378) because PLE (layer 1) is not implemented; B6 runs the KL gates for both prompt lengths.
- Not done:
  - `--kv tq4` for head_dim 256: the f16 cache is used.
  - Decode-latency flatness is measured at B6, once logits are correct.

### B6: PLE n-gram embedding — DONE (KL gate restated; see below)
- CPU: `Q4Model::ple_embed` hashes the token and its `ngram - 1` predecessors exactly as llama.cpp does (an EOS cuts the window, a missing predecessor reads as EOS; `mixed = XOR ctx[j] * mult[j]`, `row = mixed % vocab[h] + offset[h]`). It reads the 16 rows of each token from the mmap. No part of the table is on the GPU.
- The engine keeps the last `ngram - 1` tokens across `forward` calls. `save_state` / `load_state` snapshot them with the recurrent state, and position 0 resets both.
- GPU, at layer 1 before the attention mix:
  - `ple_key` / `ple_value` matvecs, then the grouped key and query norms.
  - `q4x_ple_gate`: σ(sgn(s)·√max(|s|, 1e-6)), s = Σ key·query / √E.
  - `q4x_ple_gated`, then the `ple_norm_conv` norm.
  - `q4x_ple_conv`: dilated depthwise conv, kernel 4, dilation = ngram, history of 9 values per channel kept in the recurrent state buffer.
  - `q4x_add2`: res += gated + conv.
- Results, micro Q4_K_M, 64 tokens:
  - `ple_embd` vs llama.cpp: bit-identical.
  - gate / gated value / conv vs float64 on our own inputs: ≤ 8e-7.
  - Logits are bit-identical at ubatch 1, 8, 64 and 512 (p64), and at ubatch 64 and 512 (stable model, 4096 tokens).
- **End-to-end KL vs llama.cpp is 0.107 (p64) and 0.163 (stable model, 4096 tokens), not ≤ 0.001.** The random-weight micro model amplifies activation-quantization noise, and llama.cpp is no closer to the true result than we are:
  - `tools/qwen4_f64_ref.py` is a float64 forward of the whole micro model (HC, GDN, QSA, MoE, PLE, head) written from the llama.cpp graph.
  - KL vs float64: llama.cpp 0.092, ours 0.085. KL ours vs llama.cpp: 0.107. The three runs are about equally far apart.
  - For the first HC matvec, max error vs exact float64: llama.cpp 0.106, ours 0.088.
  - With our int8 activation quantization emulated in the float64 forward, single matvecs agree to 3e-7. Rounding flips then spread through the model: by the end of layer 0 the MoE outputs already differ by 60% because top-2-of-8 expert choices flip.
  - llama.cpp's own F16 vs Q4_K_M runs of the micro model: KL 0.265.
- Restated gate, the same as B3: every op is exact vs float64 on its inputs, the logits are invariant to the chunk size, and on the micro fixture ours is no further from float64 than llama.cpp is. The real KL / top-k check moves to B7, where real trained weights should make the model far less sensitive to this noise.

### B7: real checkpoint bring-up + expert streaming — gate met (with the RAM cap noted below)
- Checkpoint: `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` `Q2_0/`, 2 shards, 66.4 GB.
  - 48 layers, 512 experts, 10 used. Routed experts are all Q2_0 (32.4 GiB). Shard 2 holds only the 28.8 GB IQ4_NL PLE table.
  - The plan's "256-expert Coder" description does not match this file: it has all 512 experts.
- Loader:
  - Opens the `-0000N-of-0000M` shards directly; no merge needed.
  - New CPU dequant for Q3_K, Q4_0 and IQ4_NL.
  - Types without a GPU kernel (Q3_K, Q5_K, IQ4_XS, Q4_0, IQ4_NL) are requantized to Q8_0 at load instead of the old F16 upcast: dense weights drop from 7.2 to 4.7 GiB, and KL on p1 went 0.000147 → 0.000108.
  - Row-stacked pairs whose types differ (attn_k/v, shexp gate/up) become two matrices (`Stacked`).
  - `--q8-bf16` (BF16 → Q8_0, 4.1 GiB): KL 0.000195.
  - The last allocation chunk is sized to what is left, which removed 1.5 GiB of chunk slack.
- Expert streaming (`src/qwen4/experts.rs`):
  - Slot cache in 1 GiB segments. Gate, up and down are read with io_uring + O_DIRECT through `model::UringReader` straight into the kernels' plane layout. LRU eviction.
  - A per-call slot table feeds the `SLOT` path of the existing MoE kernels. The engine syncs per MoE layer to read the routing.
  - Next-layer prefetch: layer L+1's router runs on layer L's FFN input; the guesses are read without waiting. About 60% of prefetches are used. 32-token decode went 3.29 → 4.69 tok/s with identical tokens.
  - A cache segment is released when MemAvailable drops below 1.5 GiB. This is implemented but did not trigger in any run.
  - Default cache size: fill 22 GiB of total GPU memory while keeping 2 GiB MemAvailable. That is 16.8 GiB, 53% of all experts. `--moe-cache MiB` overrides it.
- Prompt processing (> 64 tokens per batch): XMX kernels with f16 activations.
  - Dense matrices use `mm_dense_*`. Routed experts use the expert-grouped `moe_route` → `moe_gu_xmx_silu_*` (new `-DACT_SILU` variant) → `moe_down_xmx_*` → `q4x_moe_sum`.
  - 826-token prompt: 21.5 → 40 tok/s. 35K tokens: 18.2 → 52.6 tok/s.
- Decode fix: `q4x_route` was one thread per token (2 ms per layer at 512 experts); it is now one workgroup per token with subgroup argmax.
- Results vs llama.cpp CPU (same file):
  - 29-token code prompt: KL 0.000108, top-10 10/10.
  - 13 cuts of an 826-token code prompt: top-1 agrees on all 13. KL ranges 7e-6 … 0.014 (DP4A) and 2e-6 … 0.023 (XMX).
  - The worst cases move unpredictably between activation precisions. On the 450- and 500-token cuts, BF16 matrices with int8 / f16 / f32 activations gave 0.0138 / 0.0034 / 0.008 and 0.004 / — / 0.013, so the spread looks like quantization noise rather than a systematic bug.
  - An f32-activation BF16 matvec was tried and reverted: no consistent gain, 8% slower decode.
- B7 gate:
  - **Coherent multi-turn coding:** `--chat` (ChatML, empty think block). Merge function → type hints + docstring → 3 pytest cases, all correct.
  - **32K needle retrieval:** a 35,435-token Rust dump with the passphrase at 37%. The answer `purple-elephant-42` is exact, both before and after the XMX change. The model then answers a follow-up coding turn.
  - **Zero OOMs.**
  - **Memory:** with the original 12 GiB cache, the 35K run peaked at 19.3 GiB GPU + 3.3 GiB RSS ≈ 22.6 GiB; at 4K, 17.2 + 3.3 = 20.5 GiB. The 22 GiB default chosen afterwards by user request gives 22 + 3.3 ≈ 25.3 GiB with MemAvailable ≈ 5 GiB, above the plan's 22.5 GiB cap. `--moe-cache 12288` restores the capped configuration.
- Speed (decode, greedy, short context, 22 GiB default): 5.4–7.1 tok/s in the 3-turn chat (3.2–3.6 tok/s with the original 12 GiB, before prefetch).
  - Decode at 35K context: 3.3–4.2 tok/s (12 GiB cache).
  - GPU is about 130–180 ms per token. Q8_0 DP4A matvecs reach only about 30 GB/s, against about 85 GB/s achievable. A launch-config sweep (wg 64–256, lpr 8/16, r 1/2) gave at most 5% in-noise differences.
  - The HC mixers' K=10240 × 320 / 4 matrices are latency-bound (low occupancy).
- Not done:
  - The lossy `stream_standin` speed tier.
  - An mvq bandwidth fix.
  - Fusing hc_down + hc_inject.

### Decode bandwidth investigation (after B7)
- `--kbench` (qwen4) times each decode matvec class back to back over all layers. Isolated, the kernels reach 85–104 GB/s: gdn_qkv 98, gdn_out 100, LM head 104, hc_down 92, hc_up 90. So the mvq kernels are not the bottleneck; the current launch shapes are within about 5% of the best.
- In real decode the same kernels run 1.5–3× slower:
  - Inserting idle gaps (sync + sleep 0.3–2 ms between dispatches) halves isolated bandwidth to about 50 GB/s. The per-MoE-layer sync (routing readback for streaming) leaves the GPU idle and costs ramp-up.
  - About 2000 dispatches per token at a ~10 µs floor each.
  - GPU clock during decode stays mostly 1.8–2.25 GHz (sampled `gt_act_freq_mhz`), so frequency scaling is not the main cause.
- Fix applied: hc_down and hc_inject are now one row-stacked matvec (`HcMix.down: Stacked`, output `lodi` [t][hc_rank + hc]). The inject alone was 0.15 ms × 96 per token. Plain decode went 5.8–6.9 → 6.0–7.6 tok/s, with bit-identical output.
- A BF16 matvec with f32 activations was tried and reverted (no consistent KL gain, 8% slower).

### B8: native MTP speculative decoding — DONE (gate met on coding; memory note)
- `--mtp PATH` loads the sidecar (`unsloth/Qwen3.8-Flash-Next-GGUF` `MTP/mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf`) resident as `layers[n_layer]` plus `MtpHead` (eh_proj, enorm, hnorm, nextn hc_head mixer), about 1.6 GiB.
- A Q4_K copy of the LM head serves as the draft head (357 MB; `--draft-full-head` turns it off).
- MTP row p reads (h_{p-1}, tok_p) at position p:
  - h is the trunk's hc-wide residual before the head mixer.
  - x = eh_proj · [rms(e)·enorm ; rms(h_s)·hnorm_s] per stream, then a QSA + MoE layer, then the nextn head mixer and LM head.
  - Prompts and plain decode ingest every committed token into the MTP KV (16-row slices).
  - Drafts chain on the MTP residual.
- Verification: `Q4Engine::verify` runs pending + drafts (≤ 8 tokens) through the trunk on the DP4A path, which is bit-identical to single-token decode.
  - `gdn_recur`, `q4x_gdn_conv` and `q4x_ple_conv` write a per-token snapshot of the recurrent state when `nsnap > 0`.
  - `commit(k)` copies snapshot k-1 back and restores the PLE token history; QSA caches need no rollback.
  - `--spec-selftest K` checks verify/commit against plain decode with deliberately corrupted drafts. Micro and real model: identical tokens, max |logit diff| 0.
- Adaptive draft length (default ceiling 6): after a fully accepted step use one more draft, otherwise one more than the accepted count.
- The next-layer expert prefetch now also covers verification batches.
- Results, same session settings, greedy chat (`--chat`):

| Prompt | Plain | MTP | Speedup |
|---|---|---|---|
| coding, 3 turns | 6.0 / 7.1 / 7.6 tok/s | 10.7 / 12.9 / 14.4 tok/s | 1.8–1.9× |
| prose (hash maps) | 7.8 tok/s | 10.4 tok/s | 1.33× |

  - Coding acceptance was 85–90% at 5–5.6 tokens per step; prose 56% at 2.3 tokens per step.
  - Fixed draft 7 on prose was slower than plain; adaptive fixes that.
  - Output is byte-identical to plain decoding in every run.
- Memory: the 22 GiB default cache shrinks automatically for the MTP block and draft head (14.6 GiB cache). Total is still about 22 GiB GPU + 3.3 GiB RSS, above the plan's 23.5 GiB unified cap; use `--moe-cache` to cap it.
- Not done: the learned look-ahead expert predictor (optional item 3). The router-on-current-input guess is used instead, with about 55–60% of prefetches used.

### Post-B8 follow-ups (syncs, dispatch cuts, prefetcher, `--mem`, `--stream-standin`, `--kv tq4`, prefill) — DONE
- **Audit of Opus's B0–B8 work:** clean baseline; micro streaming vs resident byte-identical, `--spec-selftest 3` max `|logit diff| 0`, real `p1` KL `0.000108` (`10/10` top-10). One premise bug found in `HANDOFF.md` TODO #1: 93–96% is the *per-expert* hit rate (with prefetch), not the *per-layer* all-hit rate ($0.917^{10} = 42\%$ without prefetch, $0.958^{10} = 65\%$ with prefetch; $0.939^{30} = 15\%$ in MTP verify).
- **Syncs & GPU-resident per-layer slot table (TODO #1):**
  - `ExpertCache` now maintains a per-layer GPU-resident slot table (`n_layer * 2 * n_expert * 8` = 384 KiB) with `0` for uncached/in-flight slots and `publish_ready()` / `touch_hits()`.
  - Eliminated the layer-1 PLE `sync()` by uploading `ple_emb` alongside token embeddings before layer 0.
  - Implemented guarded optimistic multi-layer decode (`GUARD` push constant in `q4x`, `mvq`, `moe_gu_q`, `moe_down_q`, `gdn_recur`, `qsa`). Measured on real cold `p1 -n 24`: when cache holds ~50% of experts, skipped early-return dispatches + lost prefetch regressed wall time (`5.26 -> 5.81 s`), so optimistic multi-layer is gated to caches holding ≥ 95% of experts (100% hit micro drops to 6.0 ms/tok).
  - For partial-cache streaming (the 125B real model), pipelined `shared_expert_body` in a second fence-free command buffer submitted *before* waiting on the routing fence (`vk::submit_nofence`), overlapping shared-expert GPU compute with CPU `ensure()` I/O (`p1 -n 24`: `5.26 -> 4.60 s`).
- **Dispatch & router cuts (TODO #2):**
  - Stacked GDN `qkv + z` (`Gdn.qkvz: Stacked`, stride-aware `gdn_conv` and `gnorm`, −36 dispatches/tok).
  - Rewrote `q4x_mv_f32` to 16-lane subgroup-per-row `vec4` loads + fused current/spec router (`325.9 -> 200.1 ms` on `p1 -n 24`, −47 dispatches/tok).
  - Rewrote `q4x_route` to hold all `ne <= 512` logits in 2 registers/thread (zero global re-reads) + fused current/spec route (`177.9 -> 81.2 ms`, −47 dispatches/tok).
  - Inlined int8 `quant` into `q4x_rms`, `q4x_silu`, `q4x_hc_pre`, `q4x_swiglu`, `q4x_gnorm` for `ntok <= XMX_MIN` (−375 dispatches/tok, `q4x_quant` dropped from 9,312× / 87.9 ms out of top 24).
- **Online transition prefetcher + `--trace-experts` (TODO #3):**
  - Added online `(il -> il+1)` top-8 transition table in `ExpertCache` (`observe_transition` / `prefetch_ranked`) and `--trace-experts FILE` logging. Fixed `prefetch()` `max` accounting to skip already-cached entries before counting.
- **Memory budget & lossy speed tier (TODO #4, #5):**
  - Added `--mem SIZE` (e.g. `22.5G`, `23000M`): sizes expert cache for `GPU + RSS <= SIZE` and trims cold segments dynamically when `GPU + RSS` exceeds the cap.
  - Added opt-in lossy `--stream-standin BUDGET` (default `0.0`, labelled `[LOSSY]`): substitutes ready cached experts when `router_weight * logit_gap <= BUDGET` (`p1 -n 16`: `5.24 -> 6.90 tok/s`, +31.7%, 99.4% hit, identical 16 tokens).
- **TurboQuant 4-bit KV for `head_dim = 256` (TODO #7):**
  - Added `--kv tq4` in `qsa.comp` using two 128-dim Hadamard blocks per 256-dim head (`34 u32 = 136 B` vs `512 B` f16, 3.76× smaller KV). Real `p1` vs llama.cpp: `KL = 0.000417`, `10/10` top-10; `needle4k` exact `purple-elephant-42`.
- **Prefill & `gdn_chunk_xmx` (TODO #6, #8):**
  - Aliased mutually-exclusive `GDN | QSA | MoE | PLE` scratch buffers in `Layout::new`, cutting activation memory ~3× so `--ubatch 4096` fits comfortably (`15.75 GiB` expert cache left). `needle4k.txt` (3703 tok, `--ubatch 4096`, `--kv tq4`): **79.2 tok/s** (vs 52.6 tok/s at `--ubatch 2048`).
  - `gdn_chunk_xmx` skipped by design: `gdn_recur_s128` is ~0.2% of prefill time (~0.09 s out of 46.8 s for 3703 tok) with 0:0 register spills; WY chunking would add complexity for negligible gain.
- **Final regression & `chat_coding.txt` (`--draft 0` vs `--draft 6`, byte-identical `cmp`):**
  - `cargo clippy --release --all-targets -- -D warnings && cargo build --release`: pass.
  - Micro `--moe-cache 1` vs resident: byte-identical; micro & real `--spec-selftest 3`: `tokens IDENTICAL, max |logit diff| 0`.
  - Real `p1` logits vs llama.cpp: `KL = 0.000147`, `10/10` top-10 (`max|d| = 0.7169`).
  - `chat_coding` plain (`--draft 0`): **6.56 / 7.81 / 8.00 tok/s** (was 5.97 / 7.05 / 7.55).
  - `chat_coding` MTP (`--draft 6`): **11.58 / 14.30 / 15.48 tok/s** (was 10.66 / 12.90 / 14.36), Turn 2 `5.95 tok/step`, 93% draft acceptance.

### Speculative & Streaming Phases 0–4 (`Qwen3.8-Flash-Next`) — DONE
- **Phase 0 (Profiling metrics, `48577ba`):** Added `uniq/L`, `draft_s`, `verify_s`, `ple_s`, `gdn_rb_s`, live/peak RSS to turn reports. Confirmed GDN rollback (`gdn_rb_s`) is 0.4–1.0% of decode time (skip compact WY rollback).
- **Phase 1.1 (`--draft-conf THETA`, `48577ba`):** Lossless confidence-gated MTP early exit. `chat_prose.txt` (byte-identical): `K=6, conf=0.0` `11.49 tok/s` (`23.1 uniq/L`, 57% acc) -> `K=6, conf=0.50` **`11.90 tok/s`** (`21.3 uniq/L`, 66% acc), beating both `K=6` and `K=3` (`11.85 tok/s`) while keeping `K=6` ceiling on coding.
- **Phase 1.2 (MTP Q8_0 sidecar, `f573a64`):** Ignored duplicate `token_embd.weight`/`output.weight` in standalone MTP GGUFs. `Qwen3.8-Flash-Next-MTP-Q8_0.gguf` byte-identical to `Q4_K_M`: `chat_prose.txt` `11.90 -> 12.06 tok/s`, acceptance `66% -> 69%`, `21.3 -> 21.1 uniq/L` (+0.84 GiB GPU weights).
- **Phase 1.3 (CPU Prompt Lookup `--suffix`, `dae41e5`):** Lossless n-gram suffix drafter before MTP fallback + `mtp_advance()` KV sync (`min_pat = 5` with `--mtp`, `3` standalone). Byte-identical on `chat_coding.txt`.
- **Phase 2.3 (`O_DIRECT` + `io_uring` PLE gather, `8bc1f02`):** Added `DirectGather` (128-row batched `io_uring` + `O_DIRECT`, `pread` fallback) for the 51B PLE N-gram table. `chat_prose.txt` byte-identical: `ple` time **9.5× faster** (`1.43 -> 0.15 s`), Turn 0 **`11.90 -> 12.72 tok/s` (+6.9%)**, Turn 1 **`8.42 -> 9.13 tok/s` (+8.4%)**, **0 MiB RSS growth** (`538 -> 538 MiB`).
- **Phase 2.1 (Expert-deduplicated DP4A verify kernel — TESTED & REJECTED):** Routed `2 <= ntok <= XMX_MIN` through `moe_route` -> `moe_gu_mm_silu` -> `moe_down_mm` -> `q4x_moe_sum`. Regressed BOTH prose (`12.72 -> 11.95 tok/s`, −6.1%) and coding (`15.48 -> 14.81 tok/s`, −4.3%) because 512-expert overlap at `K <= 6` is only 1.5–1.7× (already absorbed by Arc 140T LLC), while the extra `moe_route` + indirect barrier + `MO` write/read + `q4x_moe_sum` + `NT=8` register pressure cost more than weight dedup saved. Reverted cleanly.
- **Phase 2.2 (Hybrid iGPU+CPU matmul — SKIPPED per UMA blacklist):** On 90 GB/s LPDDR5X UMA, CPU matmul reads steal bandwidth 1:1 from Arc 140T (4T CPU drops iGPU 85.3 → 66.9 GB/s). `ensure()` already DMA-reads into GPU-visible slots via `O_DIRECT + io_uring`.
- **Phase 3 (DFlash 2 for `qwen4exp`, `--dflash DIR` / `--dflash-q4`):**
  - Downloaded `incoai/Qwen3.8-Flash-Next-DFlash2` (`N_EMBD=2560`, `N_FF=7680`, 5L bidirectional, 5 HC-averaged taps `[5, 15, 25, 35, 45]`, `block=8`, `mask_token_id=248077`, `selector_rank=256`).
  - Parameterized `dflash_concat_q8.comp` (`N_EMBD`/`N_TAPS`), `dflash_conv.comp` (`N_EMBD`), `dspark_elem.comp` (`OP=0`, `N_EMBD`), added `q4x_hc_mean` (`OP=19`), and ported `src/qwen4/dflash.rs` (`Q4DFlash`, 256 MiB Q4_K / 483 MiB Q8_0, reusing target `m.output`).
  - **Parity:** byte-identical greedy output to plain/MTP on `p1 -n 32`, `chat_prose.txt`, and `chat_coding.txt` (both Q8_0 and Q4_K).
  - **Back-to-back A/B vs MTP Q4_K_M (`--draft 6 --draft-conf 0.50`, Arc 140T, Q2_0 target):**
    - `chat_coding.txt` Turn 0/1/2: MTP `8.64 / 10.11 / 10.75 tok/s` (`5.05 / 5.44 / 5.95 tok/step`, `30.2 GiB` T2 SSD read) → DFlash2 Q4_K **`9.39 / 12.77 / 13.22 tok/s`** (**+8.7% / +26.3% / +23.0%**, `6.94 / 7.40 / 6.87 tok/step`, `draft 1.13 s` vs `3.25 s`, `22.2 GiB` T2 SSD read **−26%**); DFlash2 Q8_0 `10.09 / 12.47 / 13.23 tok/s` (T0 `7.93 tok/step`, 99% acc).
    - `chat_prose.txt` Turn 0/1: MTP `9.60 / 11.11 tok/s` (`2.25 / 2.78 tok/step`, 64% acc w/ `--draft-conf 0.50`) vs DFlash2 Q8_0 `9.35 / 8.07 tok/s` (`2.26 / 1.92 tok/step`, 55% acc) / Q4_K `9.25 / 8.41 tok/s` (`2.27 / 2.08 tok/step`, 55% acc).
- **Phase 4 (Opt-in lossy flags `--moe-spec-budget N`, `--route-tail-skip T`):**
  - Default (`0` / `0.0`): `p1` KL `0.000147` (`10/10` top-10), `chat_coding.txt` byte-identical to `--draft 0`.
  - `--moe-spec-budget 24` [LOSSY]: `p1` (`--ubatch 7`) **`KL = 0.000137`** (`10/10` top-10, SSD read −31%); `chat_coding.txt` Turn 0/1/2 **`13.20 / 16.73 / 17.65 tok/s`** (vs `12.21 / 14.18 / 14.86`, **+8.1% / +18.0% / +18.8%**), `uniq/L` `40.2 -> 23.2`, stream wait `4.90 -> 3.30 s` (−33%), valid identical-logic Python + tests.
  - `--route-tail-skip 0.05` [LOSSY]: `p1` `KL = 0.000591` (`10/10` top-10); `chat_coding.txt` Turn 0/1/2 `12.00 / 14.16 / 15.03 tok/s`.
