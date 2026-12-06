# Theoretical Ceilings — Qwen4-35B-A3B-GSQ-RCO-IQ2_S on Arc 140T (Core Ultra 7 255H)

## Hardware Inventory (Measured)
- **CPU / SoC**: Intel Core Ultra 7 255H (16 cores, 30.8 GiB unified LPDDR5X-8533)
- **GPU**: Intel Arc 140T iGPU (`0x8086:0x7d51`, ARL-H, 8 Xe-cores, 128 XVEs, XMX DPAS, Vulkan heap 23.13 GiB)
- **Driver**: Mesa 26.3.1 ANV (Vulkan 1.3), Linux Xe KMD
- **Clocks**: 800 MHz idle, 2250 MHz max
- **Measured power state at start**: `ac_online=0` (battery), `platform_profile=balanced` (~20 W package cap on battery; keep fixed across all A/B runs)
- **Measured DRAM bandwidth (`--kbench` peak)**: **89–90 GB/s** (`lm_head` Q5_K `512/8/1`: 90 GB/s; `hc_up` Q8_0 `128/8/1`: 89 GB/s)
- **Measured sustained FP16 XMX GEMM**: ~9.7 TFLOPS (~4.85 TFLOPS practical 50% ceiling)

## Model Inventory (`Qwen4-35B-A3B-GSQ-RCO-IQ2_S`)
- **Files**: `~/models/Qwen4-35B-A3B-GSQ-RCO-GGUF/` (13.39 GB shard 1 + 21.76 GB `ngram-Q8_0.gguf` shard 2 via `O_DIRECT` + `io_uring`, ~0 MB RAM)
- **Architecture**: 40 layers (30 Gated DeltaNet + 10 Qwen Sparse Attention), `d_model=2048`, `hc=4` (`hc_rank=256`), 256 routed experts (top-8, `n_ff=512`), 1 shared expert, `n_vocab=248,320`, embedded MTP `blk.40` (486.8 MB)
- **Resident GPU weights**:
  - Trunk (40 layers + LM head): **11,441.7 MiB** (11.17 GiB)
  - With embedded MTP + Q4_K draft head: **12,178.8 MiB** (11.89 GiB)
  - With DFlash2 Q4_K (`~/models/Qwen4-35B-A3B-Dflash2`): 11,441.7 + 144 MiB → **11.95 GiB** total Vulkan heap at `-c 8192`
- **Memory cap**: **24 GiB** unified (DRM resident + process anon RSS)

## Exact Active Bytes per Token (Trunk, ctx = 0)

| Component | Total on disk (MB) | Active / tok (MB) | Share | Dtype mix |
|---|---:|---:|---:|---|
| Dense attn/GDN (`attn_*`, `ssm_*`, `indexer`) | 993.53 | 993.53 | 47.1% | `IQ4_XS` 347.6, `Q5_K` 224.9, `Q8_0` 179.7, `Q4_K` 146.3, `BF16` 76.1, `Q6_K` 13.8, `F32` 5.3 |
| LM head (`output.weight`) | 349.63 | 349.63 | 16.6% | `Q5_K` 349.6 |
| Routed experts (8 / 256 active) | 10,078.91 | 314.97 | 14.9% | `IQ3_S` 108.1, `IQ2_XXS` 71.4, `IQ2_XS` 67.9, `IQ2_S` 40.3, `IQ1_M` 11.0, `IQ1_S` 9.8, `IQ3_XXS` 6.4 |
| HC mixers (`down`, `up`, `inj`) | 189.38 | 189.38 | 9.0% | `Q8_0` 179.7, `BF16` 8.4, `F32` 1.3 |
| Shared expert | 134.02 | 134.02 | 6.4% | `Q8_0` 133.7, `F32` 0.3 |
| Routers (`ffn_gate_inp`) | 83.89 | 83.89 | 4.0% | `F32` 83.9 |
| Other dense (PLE proj, norms) | 42.11 | 42.11 | 2.0% | `BF16` 42.0, `F32` 0.1 |
| **Total trunk active / tok (ctx = 0)** | **11,871.47** | **2,107.53** | **100.0%** | |

Active bytes/tok by quant type:
- `Q5_K`: 574.55 MB (27.3%)
- `Q8_0`: 492.99 MB (23.4%)
- `IQ4_XS`: 347.60 MB (16.5%)
- `Q4_K`: 146.28 MB (6.9%)
- `BF16`: 126.42 MB (6.0%)
- `IQ3_S`: 108.13 MB (5.1%)
- `F32`: 90.95 MB (4.3%)
- `IQ2_XXS`: 71.37 MB (3.4%)
- `IQ2_XS`: 67.90 MB (3.2%)
- `IQ2_S`: 40.30 MB (1.9%)
- `Q6_K`: 13.76 MB (0.7%)
- `IQ1_M`: 11.01 MB (0.5%)
- `IQ1_S`: 9.83 MB (0.5%)
- `IQ3_XXS`: 6.42 MB (0.3%)

## KV Cache & Context Scaling
- 10 QSA layers (`n_head_kv=2`, `head_dim=256`, `idx_dim=128`, `kpool=16`):
  - `f16`: 23.2 KiB/tok → **186 MiB** at 8K, **742 MiB** at 32K.
  - `tq4`: 8.16 KiB/tok → **65 MiB** at 8K, **261 MiB** at 32K.
- 30 GDN layers recurrent state: **60 MiB** constant (independent of context).

## Practical Ceilings (@ 90.0 GB/s DRAM, 4.85 TFLOPS practical XMX)

| Metric | Bytes or FLOPs / tok | Practical Ceiling |
|---|---|---|
| Plain c1 decode (ctx=0, lossless) | 2,107.5 MB | **42.7 tok/s** |
| Plain c1 decode (`--q8-bf16`, lossy) | 2,048.3 MB | **43.9 tok/s** |
| Speculative decode (DFlash2, `S=2.5x`, ~3.0 GB/verify + 0.15 GB draft) | ~1,260 MB / emitted tok | **~71 tok/s** |
| Speculative decode (Embedded MTP, `S=2.5x`, ~2.5 GB/verify + 0.65 GB drafts) | ~1,260 MB / emitted tok | **~71 tok/s** |
| Prefill `pp512` (~3.2B active params → ~6.4 GFLOPs/tok) | 6.4 GFLOPs/tok | **~750 tok/s** (AC) / lower under 20 W battery cap |

## Initial Profile Bottlenecks (Baseline before edits)
Plain decode (`--profile`, 16 tok = 946.5 ms GPU, ~14.7–15.7 tok/s = **36% of ceiling**):
1. **`IQ4_XS` matvecs** (`mvq_IQ4_XS_n1`): **282.3 ms (29.8%)** — running at **5–26 GB/s** due to `const uint K_IQ4NL[16]` dynamic array scratch spills on Mesa ANV!
2. **IQ2/IQ3 MoE kernels** (`moe_gu_silu_*` / `moe_down_plain_*` and `moe_gu_mm` / `moe_down_mm`): **~16% plain / ~31% DFlash2 verify** — running at **27–40 GB/s** due to global `K_SIGNS_IQ2XS` byte loads, global `Wg` LUT gathers (fit in SLM), 21-op `iq_sign4`, and 2×16-bit `rd_u32_a2` loads.
3. **`mv_bar` dispatch shapes**: `hc_up` (`64/4/2`: 37 → **89 GB/s** at `128/8/1`), `hc_down` (`32/16/2`: 45 → **71 GB/s** at `64/16/1`), `lm_head` (`64/8/2`: 82 → **90 GB/s** at `512/8/1`).
4. **`q4x_hc_post_rms`**: **38.5 ms (4.1%)** — dynamically indexed `float xv[10]` scratch spill + 8 barriers inside `quant_256` loop.
5. **`q4x_mv_f32` (routers) + `mvq_BF16`**: **44.8 ms (4.7%)**.
6. **Speculative config & verify tuning**: DFlash2 Q4 vs Q8, `--draft` sweep, embedded MTP `--draft-conf` / `--draft`, `--suffix`, `moe_down_mm` / `gdn_commit`.
