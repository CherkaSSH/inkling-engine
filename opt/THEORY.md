# Theoretical Ceilings — Inkling-2-Mini-AD-IQ1_S on Arc 140T (Core Ultra 7 255H)

## Hardware Inventory (Measured)
- **CPU / SoC**: Intel Core Ultra 7 255H (16 cores, 30.8 GiB unified LPDDR5X-8533, 23 GiB available)
- **GPU**: Intel Arc 140T iGPU (`0x8086:0x7d51`, Xe-LPG / ARL-H, 8 Xe-cores, 128 XVEs, XMX DPAS enabled)
- **Driver**: Mesa 26.3.1 ANV (Vulkan 1.3), Linux Xe DRM driver
- **Clocks**: 800 MHz idle, 2250 MHz max (`gt_RP0_freq_mhz = 2250`)
- **Power state (user-approved baseline)**: Battery (`AC=0`), `platform_profile=balanced` (note: ~20 W SoC package battery cap documented in `HANDOFF.md`)
- **Measured DRAM bandwidth (`--kbench` stream)**: **88.5–93.7 GB/s** (working figure: **90.0 GB/s**; spec LPDDR5X-8533 2-ch = 136.5 GB/s)
- **Measured isolated kernel bandwidth (`--kbench`)**:
  - `moe_gu_IQ1_S_l8` (wg 128): 129.5 µs (**89.7 GB/s**)
  - `moe_down_Q2_0_n1_l4_r2` (wg 128): 47.9 µs (**124.6 GB/s**, LLC-assisted)
  - `attn_in mvq_Q8_0_n1_e0_l4_r1` (wg 256): 196.1 µs (**94.6 GB/s**) — note: **wg 128 drops to 50.5 GB/s (367.3 µs)!**
  - `lm_head mvq_Q6_K_n1_e1_l4_r1` (wg 256): 4224 µs (**90.4 GB/s**)
- **Measured sustained FP16 XMX GEMM**: ~9.7 TFLOPS (from `docs/gpu-arc140t.md` / `HANDOFF.md`; practical 50% ceiling ≈ 4.85 TFLOPS)

## Constraints & Targets
- **Model**: `Inkling-2-Mini-AD-IQ1_S.gguf` (6.88 GB on disk, 7.37 GiB repacked on GPU)
- **2DSD Drafter**: `minseo25/2dsd-inkling-2-mini-varloop-dspark-drafter` (`model.safetensors`, 5 layers, 402 MiB on GPU with 32K hot vocab)
- **Target context**: **32,000 tokens** (must stay stable; needle retrieval verified)
- **Memory cap**: **24 GiB** unified (DRM resident + process anon RSS)
- **Quality policy**: Lossy trades allowed when explicitly labelled and quantified (KL vs llama.cpp CPU + needle check)
- **Metrics**: 2DSD decode, plain c1 decode, prefill (pp512/pp2048/pp4096), server startup / warmup / TTFT

## Model Byte Breakdown (`Inkling-2-Mini-AD-IQ1_S.gguf`)
Architecture: 24 physical layers (`0..5` prelude ×1, `6..17` core loop ×3, `18..23` coda ×1 = **48 layer visits**), `d_model = 2304`, `n_q_heads = 24`, `n_kv_heads = 8`, `head_dim = 128`, 8 full-attention visits + 40 SWA visits (`window = 1024`), 128 experts, top-8 (`d_ff = 1152`), vocab 201,024.

| Component (48 layer visits) | Type | Bytes / token (MB) | Share (ctx=0) |
|---|---|---:|---:|
| Attention projections (`q`, `k`, `v`, `gate`, `output`, `rel`, `sink`) | `Q8_0` | 1,371.5 | 52.8% |
| Other dense (`router`, `loop_ctrl`, norms, convs) | `F32`/`Q8_0` | 160.5 | 6.2% |
| Routed experts (`8/128` active of `10,956.6 MB` visits) | `IQ1_S`/`Q2_0` | 684.8 | 26.4% |
| LM head (`output.weight`) | `Q6_K` | 379.9 | 14.6% |
| **Total (default, ctx=0)** | | **2,596.7** | **100.0%** |
| **With `--requant-attn` (`attn` `Q8_0 → Q4_K`, saves 645.4 MB)** | `Q4_K` | **1,951.3** | **75.1%** |

## KV Cache Sizing & Context Cost (`ctx = 32,000`)
- 8 full-attention slots × `2 (K+V) × 8 heads × 128 dim`:
  - **`f16`**: 32 KiB/tok full + 160 MiB fixed SWA → **1.16 GiB** total KV at 32K; **1,216 MB/tok** KV read at 32K.
  - **`tq4`** (~4.5 bpw): ~9 KiB/tok full + ~45 MiB fixed SWA → **~0.33 GiB** total KV at 32K; **~340 MB/tok** KV read at 32K.
- Memory budget at `ctx = 32,000` (24 GiB cap):
  - Plain `f16`: 7.37 GiB weights + 1.16 GiB KV + 0.45 GiB act ≈ **9.0 GiB** (15 GiB headroom).
  - With 2DSD + drafter (`f16`): 9.0 GiB + ~0.82 GiB drafter + ~0.75 GiB 2DSD tree/extra KV ≈ **~10.6 GiB** (well under 24 GiB cap).

## Practical Ceilings (@ 90.0 GB/s DRAM, 4.85 TFLOPS practical XMX)

| Metric | Bytes or FLOPs / token | Practical Ceiling |
|---|---|---:|
| Plain c1 decode (ctx=0, default) | 2,596.7 MB | **34.7 tok/s** |
| Plain c1 decode (ctx=0, `--requant-attn`) | 1,951.3 MB | **46.1 tok/s** |
| Plain c1 decode (ctx=32K, `f16` KV) | 3,812.7 MB | **23.6 tok/s** |
| Plain c1 decode (ctx=32K, `--requant-attn --kv tq4`) | 2,291.3 MB | **39.3 tok/s** |
| 2DSD depth-only (`--2dsd none`, `S=2.54x`, ~3 cells/call) | ~1,450 MB / emitted tok | **~62 tok/s** (BW) / dispatch-overhead bound |
| 2DSD + drafter (`k=8`, `S=4.65x`, `16 cells/call`) | ~900–1,200 MB / emitted tok (expert union + drafter) | **~75–100 tok/s** (BW), heavily sensitive to `k` / expert union & drafter cost |
| Prefill `pp512` (4.45B active params) | 9.05 GFLOPs/tok | **~535 tok/s** (AC) / lower under 20 W battery cap |
| Prefill `pp2048` | 9.51 GFLOPs/tok | **~510 tok/s** (AC) |
| Prefill `pp32000` | 10.98 GFLOPs/tok | **~442 tok/s** (AC) |
| Startup floor (6.88 GB from page cache + repack) | ~6.88 GB | **~3–5 s** (repack CPU-bound) |
| Short-prompt TTFT floor (cold) | 1 prefill pass + embed | **~60–100 ms** |
