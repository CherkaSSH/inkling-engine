# Optimization Plan & Experiment Log — Qwen4-35B-A3B-GSQ-RCO-IQ2_S

## Constraints & Targets
- **Model**: `~/models/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf` (+ `ngram-Q8_0.gguf`)
- **Primary metrics**: c1 decode tok/s (plain + best lossless speculative), `pp512` prefill tok/s, unified peak RAM (<= 24 GiB), greedy output equivalence (exact SHA-256 match for lossless changes).
- **Environment**: Intel Arc 140T (ARL-H), `ac_online=0` (battery), `platform_profile=balanced` — verify unchanged before/after every run.
- **Methodology**: One change per experiment; 6-prompt fixed panel (`opt/qwen4-iq2s/bench.py`, median of 6 prompts); A/B against controls; lossless changes verified by exact greedy output hash + unit tests.

## Experiment Log

### 00-baseline (2026-12-06, `/tmp/inkling-base`, `ac_online=0`, `platform_profile=balanced`)
| Config | Median tok/s | Min–Max tok/s | `pp512` tok/s | TTFT | Vulkan heap | Peak RAM |
|---|---:|---:|---:|---:|---:|---:|
| `00-base-plain` (`--draft 0`) | **15.84** | 12.36–16.25 | 190.0 | 0.530s | 12.51 GiB | 12.76 GiB |
| `00-base-dflash-q4` (`--dflash ... --dflash-q4 --draft 5`) | **20.67** | 17.41–26.20 | 203.0 | 0.500s | 11.95 GiB | 12.22 GiB |
| `00-base-mtp` (`--draft 5 --draft-conf 0.50`) | **21.13** | 20.18–22.19 | 178.0 | 0.550s | 12.51 GiB | 12.78 GiB |

Plain hashes: `code_py:57410aa32816 math:8b2a0c20eee5 systems:0ae5e88c3d7e prose:fa11b212e424 sql:4fb15124fc8c debug:6877289743c7`.
DFlash2 hashes: `code_py:3432b25874d9 math:3f4cf5d348dd systems:99056d3dc503 prose:e849a5824bf8 sql:4fb15124fc8c debug:8a9f03957b21`.
MTP hashes: `code_py:6811d0c85339 math:3f4cf5d348dd systems:d8e6b333b2b0 prose:fad0864c860d sql:7649167030ed debug:8e69720fd927`.

### E1: `IQ4_XS` branchless register bitfield LUT (eliminates `K_IQ4NL[16]` scratch spill) — **ACCEPTED**
- **Change**: Replaced dynamically indexed `const uint K_IQ4NL[16]` in `shaders/quantq.glsl` with 4 packed constant `uint`s + bit-shift extract (`iq4nl_one`).
- **Results** (`ac_online=0`, `platform_profile=balanced`, `env_chg=False`):
  - `01-e1-iq4xs-plain`: **19.46 tok/s** vs controls `15.84` / `15.98` (**+22.9%**, `pp512` `190.0 → 194.3`, **6/6 exact hashes**).
  - `01-e1-iq4xs-dflash-q4`: **22.41 tok/s** vs `20.67` (**+8.4%**, `pp512` `203.0 → 215.4`, **6/6 exact hashes**, heap **11.95 GiB**).
  - `01-e1-iq4xs-mtp`: **23.06 tok/s** vs `21.13` (**+9.1%**, `pp512` `178.0 → 199.4`, **6/6 exact hashes**, heap **12.51 GiB**).
- **Profile impact**: Total GPU time (16 tok plain) `946.5 ms → 753.3 ms (-20.4%)`; `mvq_IQ4_XS` `282.3 ms → 107.8 ms (-61.8%)`.
- **Control binary saved**: `/tmp/inkling-e1`.

### E2: Blanket `mv_bar` `r=1`, `wg=64/128/256`, `units==8 -> lpr=8` — **REJECTED (reverted)**
- **Change**: Switched all `mv_bar` dispatches to `r=1`, larger WGs (`128`/`256`), and `lpr=8` for `units==8`.
- **Results** (`ac_online=0`, `platform_profile=balanced`, `env_chg=False`):
  - `02-e2-mvshape-plain`: **19.78 tok/s** vs post-control `02-ctrl-e1-plain` **19.85 tok/s** (no gain, slightly slower; hashes shifted due to `hc_up` `lpr` reduction order).
  - `02-e2-mvshape-dflash-q4`: **22.45 tok/s** vs E1 `22.41` (+0.2%, noise).
  - `02-e2-mvshape-mtp`: **23.23 tok/s** vs E1 `23.06` (+0.7%, noise).
- **Why it failed (`--profile`)**: `hc_down` (`64.7 → 56.1 ms`) and `IQ4_XS` (`107.8 → 97.6 ms`) sped up with `r=1`, but `r=1` + `wg=256` regressed `lm_head` (`58.9 → 69.6 ms`), `Q8_0` (`+9.1 ms`), and `Q4_K` (`+7.4 ms`) under the 20 W battery package cap (`r=2` halves `xload` and subgroup reduction power!). Keep `r=2` for `Q4_K`/`Q5_K`/`Q8_0` large `M`; test targeted `hc_down` `r=1` separately if needed.

### E3: Unrolled `e==2048` + barrier-free `quant_32_sg` in `shaders/q4x.comp` — **REJECTED (reverted)**
- **Change**: Specialized `e==2048` in `q4x_rmsnorm`/`q4x_hc_post_rms` to eliminate dynamic `xv[10]` indexing and cut 10 barriers → 1.
- **Results** (`ac_online=0`, `platform_profile=balanced`, `env_chg=False`):
  - `q4x_hc_post_rms` dropped `31.49 → 22.95 ms (-27.1%, -8.5 ms)`, but end-to-end gain (~1.1%) landed inside noise: plain `19.52` vs post-control `19.55`, DFlash2 `21.82` vs `22.41`, MTP `22.27` vs `23.06`, and shifted `wg_sum` float reduction order.

### E4: `IQ2`/`IQ3` SLM grid LUTs + `bitCount` parity signs + 5-op `iq_sign4` + `PU16x2` aligned-2 loads — **ACCEPTED**
- **Change**: Replaced `K_SIGNS_IQ2XS` global byte loads with `bitCount` parity, simplified `iq_sign4` from 21 → 5 ops (verified all 5 IQ2/IQ3 grid bytes in `[1..62]`, zero-free), added `PU16x2` aligned-2 32-bit loads, and staged `IQ2_XXS` (2 KB), `IQ2_XS` (4 KB), `IQ2_S` (8 KB in GU/MM), `IQ3_XXS` (1 KB), `IQ3_S` (2 KB) grids in workgroup SLM for DP4A kernels (keeping XMX shaders `<= 28 KiB` SLM).
- **Results** (`ac_online=0`, `platform_profile=balanced`, `env_chg=False`):
  - `04-e4-iqslm-plain`: **19.87 tok/s** vs controls `19.55` / `19.25` (**+3.2%** vs post-ctrl, **+25.4%** vs baseline; `ttft` `0.489s → 0.437s`, **6/6 exact hashes**).
  - `04-e4-iqslm-dflash-q4`: **23.29 tok/s** (max `30.76`) vs E1 `22.41` (**+3.9%**, **+12.7%** vs baseline; `ttft` `0.486s → 0.392s`, `pp512` `215.4 → 229.3`, **6/6 exact hashes**, heap **11.95 GiB**).
  - `04-e4-iqslm-mtp`: **24.78 tok/s** (min `24.12`, max `25.75`) vs E1 `23.06` (**+7.5%**, **+17.3%** vs baseline; **6/6 exact hashes**, heap **12.51 GiB**).
- **Profile impact**: `moe_gu_silu_IQ2_XXS` `38.2 → 25.0 ms (-34.6%)`, `IQ3_S` `21.6 → 18.4 ms (-14.8%)`, `IQ2_XS` `26.0 → 23.2 ms (-10.8%)`, `moe_down_plain_IQ2_XS` `13.9 → 11.6 ms (-16.2%)`.
- **Control binary saved**: `/tmp/inkling-e4`.

### E5: `IQ4_XS` 1 KB paired SLM byte-LUT (`s_iq4nl[256]`) — **ACCEPTED**
- **Change**: In `shaders/quantq.glsl`, under `IQ_SLM_LUT`, initialized a 256-entry `shared uint s_iq4nl[256]` (1 KB SLM, pure constant init, 0 extra global reads) mapping each byte `(hi<<4)|lo` to `iq4nl_one(lo) | (iq4nl_one(hi)<<16)`, decoding both `w.a` and `w.b` simultaneously (`iq4nl_pair4`, 16 SLM reads/unit instead of 288 ALU ops/unit).
- **Results** (`ac_online=0`, `platform_profile=balanced`, `env_chg=False`):
  - `05-e5-iq4slm-plain`: **20.55 tok/s** (max `21.03`) vs controls `19.87` / `19.95` (**+3.0%** vs post-ctrl, **+29.7%** vs baseline; `ttft` `0.400s`, **6/6 exact hashes**).
  - `05-e5-iq4slm-dflash-q4`: **24.20 tok/s** (max `32.86`) vs E4 `23.29` (**+3.9%**, **+17.1%** vs baseline; `ttft` `0.329s`, `pp512` `221.2`, **6/6 exact hashes**, heap **11.95 GiB**).
  - `05-e5-iq4slm-mtp`: **25.59 tok/s** (max `27.14`) vs E4 `24.78` (**+3.3%**, **+21.1%** vs baseline; `ttft` `0.369s`, `pp512` `206.5`, **6/6 exact hashes**, heap **12.51 GiB**).
- **Profile impact**: Total GPU time (16 tok plain) `759.4 → 726.5 ms` (`946.5 → 726.5 ms`, **-23.2%** vs baseline); `mvq_IQ4_XS` `K4096 M2048` `17.1 → 14.6 ms`, `K2048 M8192` `16.7 → 15.5 ms`.
- **Control binary saved**: `/tmp/inkling-e5`.

### E6: Speculative config sweep on E5 (`xe` KMD, `ac_online=0`)
| Config | Median tok/s | Min–Max tok/s | Heap | Peak RAM | Notes |
|---|---:|---:|---:|---:|---|
| `05-e5-iq4slm-mtp` (`--draft 5 --draft-conf 0.50`) | **25.59** | 23.26–27.14 | 12.51 GiB | 12.78 GiB | **Best overall on `xe`** |
| `06-mtp-d6-c45-sfx` (`--draft 6 --draft-conf 0.45 --suffix`) | 24.86 | 23.62–26.10 | 12.51 GiB | 12.78 GiB | slightly below `d5 c50` |
| `06-mtp-d5-c50-sfx` (`--draft 5 --draft-conf 0.50 --suffix`) | 24.79 | 24.10–25.46 | 12.51 GiB | 12.78 GiB | suffix neutral on short prose |
| `06-mtp-d6-c40` (`--draft 6 --draft-conf 0.40`) | 24.51 | 24.16–25.52 | 12.51 GiB | 12.77 GiB | lower conf adds wasted drafts |
| `05-e5-iq4slm-dflash-q4` (`--dflash-q4 --draft 5`) | **24.20** | 19.75–32.86 | **11.95 GiB** | **12.22 GiB** | **Best DFlash2 & lowest RAM** |
| `06-dflash-q8-d4` (`--draft 4`, Q8_0) | 23.25 | 18.65–30.32 | 12.07 GiB | 12.33 GiB | Q8 drafter slower than Q4 |
| `06-dflash-q8-d6` (`--draft 6`, Q8_0) | 23.16 | 19.57–30.08 | 12.07 GiB | 12.34 GiB | |
| `06-dflash-q8-d5-sfx` (`--draft 5 --suffix`, Q8_0) | 22.50 | 18.05–29.88 | 12.07 GiB | 12.34 GiB | |
| `06-dflash-q8-d5` (`--draft 5`, Q8_0) | 22.34 | 19.32–30.20 | 12.07 GiB | 12.34 GiB | |
| `06-dflash-q4-d4` (`--dflash-q4 --draft 4`) | 21.45 | 18.29–29.37 | 11.95 GiB | 12.21 GiB | `draft 5` beats `draft 4` on Q4 |

### Driver switch: `xe` → stock `i915` (re-baseline of E5, `ac_online=0`, `platform_profile=balanced`)
- `07-i915-e5-plain`: **21.70 tok/s** (min `21.11`, max `22.13`, `pp512` `181.4`, `ttft` `0.404s`, heap `12.51 GiB`, peak `12.97 GiB`, **6/6 exact hashes**, GPU `711.4 ms / 16 tok`).
- `07-i915-e5-dflash-q4`: **24.30 tok/s** (min `20.45`, max `31.35`, `pp512` `215.7`, `ttft` `0.381s`, heap `11.95 GiB`, peak `12.41 GiB`, **6/6 exact hashes**).
- `07-i915-e5-mtp`: **25.94 tok/s** (min `25.27`, max `27.44`, `pp512` `207.1`, `ttft` `0.393s`, heap `12.51 GiB`, peak `12.99 GiB`, **6/6 exact hashes**).
- Control binary on `i915`: `/tmp/inkling-e5`.

### E7: `moe_down_plain` + `moe_down_mm` `r = 2` — **REJECTED (reverted)**
- **Change**: Switched `moe_down_plain` and `moe_down_mm` from `r = 1` to `r = 2` in `src/qwen4/engine.rs`.
- **Results**:
  - `08-e7-moedn-r2-plain` (`ac=0`, clean): `21.45` vs `07-i915-e5-plain` `21.70` (-1.2%, no gain).
  - `08-ctrl-e5-plain`: **VOIDED** (`env_chg=True`: charger plugged in mid-run, `ac_online: 0 → 1`).
  - `08-e7-moedn-r2-dflash-q4` (`ac=1`): `23.77`; `08-e7-moedn-r2-mtp` (`ac=1`): `24.12` (regressed vs `25.94`; `r=2` in `moe_down_mm` halves WG count and doubles live `WU` registers under `NT=4`).

### Warm `i915 + AC=1` (charging) re-baseline of E5 & labelled `--q8-bf16` check
- `09-ac-e5-plain`: **19.25 tok/s** (`ttft 0.447s`, `pp512 173.2`, **6/6 exact hashes**; lower than cold reboot `21.70` due to charging thermal throttling — always bracket with adjacent controls).
- `09-ac-e5-dflash-q4`: **23.27 tok/s** (max `29.10`, `ttft 0.414s`, `pp512 200.9`, **6/6 exact hashes**).
- `09-ac-e5-mtp`: **23.88 tok/s** (`ttft 0.431s`, `pp512 175.4`, **6/6 exact hashes**).
- `09-ac-e5-mtp-q8bf16` (labelled lossy): **23.26 tok/s** (slower than lossless `23.88` + changes outputs) — **REJECTED**.

### E8: Targeted `hc_down` (`p.m <= 512`, `r=1, wg=64`) — **REJECTED (reverted)**
- **Change**: Forced `r = 1` inside `p.m <= 512` branch of `mv_bar` so `hc_down` ran `64/16/1` instead of `32/16/2`.
- **Results** (`i915`, `ac_online=1`, `env_chg=False`):
  - Plain sandwich: `10-ctrl1` **20.15** → `10-e8` **20.19** → `10-ctrl2` **19.79** (+0.2% vs ctrl1, inside noise).
  - MTP: `10-e8` **24.30** vs `10-ctrl2` **24.36** (neutral; verify already uses `r=1`).

### E9: `moe_gu_mm` `-DNT=4` (vs `-DNT=2`) in `build.rs` — **REJECTED (reverted)**
- **Change**: Compiled `moe_gu_mm` / `moe_gu_mm_silu` with `-DNT=4` instead of `-DNT=2`.
- **Results** (`i915`, `ac_online=1`, `env_chg=False`):
  - DFlash2 Q4 sandwich: `11-ctrl1` **23.79** → `11-e9` **23.46** → `11-ctrl2` **23.73** (-1.3%, slower than both controls; `NT=4` register pressure hurts the majority of experts with 1–2 hits).
  - `11-e9-nt4-mtp` hit spurious SSD streaming (`heap=15.7 GiB`) due to `i915` delayed GEM BO release after the preceding server stopped; added 1.5s post-stop settle in `opt/qwen4-iq2s/bench.py`.

### E10: `Q2_K` MTP draft LM head (167 MB vs 286 MB `Q4_K`) — **REJECTED (reverted)**
- **Change**: Added `requant_rows_q2k` for `Q4Model::draft_head` (saving 119 MiB VRAM and cutting draft head kernel from `91.2 → 56.7 ms`, -38%).
- **Results** (`i915`, `ac_online=1`, `env_chg=False`):
  - MTP sandwich: `12-ctrl1` **24.13** → `12-e10` **23.77** → `12-ctrl2` **23.79** (6/6 exact hashes).
- **Why it failed**: `Q2_K` draft head dropped draft acceptance from `56% (1.78 tok/step)` to `44% (1.60 tok/step)`, adding extra verify passes that erased the `-35 ms` draft-head speedup.

## STATUS — Plateau Reached (Best = E1 + E4 + E5)
- Four consecutive levers (`E7`, `E8`, `E9`, `E10`) landed inside noise or regressed.
- **Accepted lossless optimizations (all 6/6 exact bit-for-bit greedy hashes preserved)**:
  1. **E1**: Replaced `IQ4_XS` `const uint K_IQ4NL[16]` dynamic array with register bitfield unpack (eliminated Mesa ANV scratch spills; `+22.9%` plain, `+8.4%` DFlash2, `+9.1%` MTP).
  2. **E4**: `IQ2`/`IQ3` SLM grid LUTs (`IQ2_XXS` 2 KB, `IQ2_XS` 4 KB, `IQ2_S` 8 KB in GU/MM, `IQ3_XXS` 1 KB, `IQ3_S` 2 KB), `bitCount` parity signs (zero global sign-table loads), 5-op zero-free `iq_sign4`, and `PU16x2` aligned-2 loads (`+3.2%` plain, `+3.9%` DFlash2, `+7.5%` MTP).
  3. **E5**: `IQ4_XS` 1 KB paired SLM byte-LUT `s_iq4nl[256]` decoding `w.a` + `w.b` simultaneously (`+3.0%` plain, `+3.9%` DFlash2, `+3.3%` MTP).
- **Cumulative gains (`xe` same-environment apples-to-apples, 6-prompt median)**:
  - Plain (`--draft 0`): `15.84 → 20.55 tok/s` (**+29.7%**, GPU `946.5 → 726.5 ms`)
  - DFlash2 Q4_K (`--draft 5`): `20.67 → 24.20 tok/s` (max **32.86**, **+17.1%**, `ttft 0.500 → 0.329 s`, heap **11.95 GiB**)
  - Embedded MTP (`--draft 5 --draft-conf 0.50`): `21.13 → 25.59 tok/s` (max **27.14**, **+21.1%**, `ttft 0.550 → 0.369 s`, heap **12.51 GiB**)
- **On stock `i915` (cool start)**:
  - Plain: **21.70 tok/s** (GPU `711.4 ms / 16 tok`)
  - DFlash2 Q4_K: **24.30 tok/s** (max **31.35**, `pp512` **215.7 tok/s**)
  - Embedded MTP: **25.94 tok/s** (max **27.44**, `pp512` **207.1 tok/s**)
- **What limits further gains**:
  1. Laptop sustained SoC power/thermal envelope (~50–55 GB/s sustained multi-layer decode vs 90 GB/s single-kernel burst).
  2. No remaining single hotspot > 9.3% of GPU time; time is evenly distributed across 25+ memory-bound kernels and 40-layer dispatch/barrier overhead.
  3. Further big gains would require invasive architectural changes (e.g. Vulkan command-buffer graph fusion / multi-projection weight merging or custom 3-bit `draft_head` / hot-vocab MTP head).

## Final Qualification (2026-12-06, stock `i915`, `ac_online=1`, `platform_profile=balanced`)
- **Unit tests** (`cargo test --release --lib -- --test-threads=1`): **10 passed, 0 failed** (0.09s), incl. `iq2_s_all_8_quant_types_match_cpu_dequant` and `parses_builtin_presets_toml`.
- **Release build** (`cargo build --release`): clean, 0 errors/warnings.
- **Clippy**: 0 warnings in modified/added code (4 pre-existing unrelated errors in `src/server.rs:1573` and `src/route_tests.rs:52,195,212`).
- **Presets added to `presets.toml`** (`./target/release/inkling --presets` verified): `qwen-iq2s` (embedded MTP `--draft 5 --draft-conf 0.50`), `qwen-iq2s-dflash` (DFlash2 Q4_K `--draft 5`), `qwen-iq2s-plain` (`--draft 0`).
- **8K Long-context needle gate** (`-P qwen-iq2s -c 16384`, 8,633 prompt tokens, needle at middle): **PASS** (`crimson-otter-7931` retrieved exactly), `ttft=55.32s` (`156.1 tok/s`), `ready=5.53s`, unified peak **13.19 GiB** (cap 24 GiB, `killed=False`).
- **Final 6-prompt panel** (`env_chg=False`, `loop=False`, warm sustained right after 8.6K prefill; **6/6 exact baseline SHA-256 hashes** in all 3 modes):
  - `13-qual-plain` (`--draft 0`): **19.63 tok/s** (min 19.48, max 19.74), `ttft=0.441s`, `pp512=190.5 tok/s`, heap 12.51 GiB, peak **12.97 GiB**
  - `13-qual-mtp` (`--draft 5 --draft-conf 0.50`): **24.25 tok/s** (min 23.01, max 24.67), `ttft=0.404s`, `pp512=188.1 tok/s`, heap 12.51 GiB, peak **12.99 GiB**
  - `13-qual-dflash-q4` (`--dflash ... --dflash-q4 --draft 5`): **23.35 tok/s** (min 18.89, max 28.98), `ttft=0.434s`, `pp512=203.6 tok/s`, heap 11.95 GiB, peak **12.41 GiB**
