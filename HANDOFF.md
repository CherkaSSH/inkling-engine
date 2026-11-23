# Handoff

From-scratch Vulkan inference engine for Inkling 2 Mini (GGUF arch `inkling2_loop`) on a Core Ultra 7 255H /
Arc 140T iGPU (Mesa ANV, NixOS, 30.8 GiB RAM). See README.md for usage and design, `docs/gpu-arc140t.md` for
hardware facts.

## Rules of the repo
- Build only inside nix: `nix-shell shell.nix --run "cmake -B build >/dev/null; ninja -C build >/dev/null || exit 1; ..."`
  (the `|| exit 1` stops a failed build from silently running the old binary).
- Memory is limited: use the 6.9 GB IQ1_S model for routine runs:
  `~/.lmstudio/models/AtomicChat/Inkling-2-Mini-GGUF/Inkling-2-Mini-AD-IQ1_S.gguf`.
  Q4_K_M (default, 17.5 GB): `~/.lmstudio/models/lmstudio-community/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_M.gguf`.
- Verify every numeric change against llama.cpp: `./build/inkling -m M --raw -f /tmp/p2.txt --logits out.f32`, then
  `python3 tools/cmp_logits.py /tmp/ref2_cpu.f32 out.f32` (Q4_K_M) or `/tmp/ref3_cpu.f32` (IQ1_S). Target: KL ~1e-3,
  top-10 overlap 10/10. References come from `/tmp/ref_logits` (`tools/ref_logits.cpp`) and upstream llama.cpp built in
  `/tmp/llama.cpp-src/build/bin`. `/tmp` may have been wiped; rebuild them if so.
- Benchmarks are noisy (±10%, thermals, power profile): compare A/B in the same session, run twice.
  `--bench --pp 512 --tg 32`, `--profile` (per-kernel times for a decode step and a 128-token chunk).
- Shader disassembly: `MESA_SHADER_CACHE_DISABLE=1 INTEL_DEBUG=cs ./build/inkling --profile > log` (look for spills,
  `send` counts, `dpas`).

## Current state (commit b8e6ef66)
| | decode tok/s | prefill pp512 tok/s |
|---|---:|---:|
| Q4_K_M, this engine | 16.4 - 17.9 | 103 - 105 |
| AD-IQ1_S, this engine | 17.3 - 18.9 | 101 |
| Q4_K_M, llama.cpp Vulkan | 9.6 | 111 |

- Accuracy vs llama.cpp CPU: KL 0.0003 - 0.0016 on p2 (Q4_K_M), 0.0024 (IQ1_S).
- Decode: int8 activations + DP4A matvecs, token-major MoE. ~706 dispatches per token; a pipeline switch costs ~13 us.
- Prefill: 128-token chunks. Dense projections on XMX (`shaders/mm_xmx.comp`, f16 coopmat 8x8x16, ~1 TFLOPS); MoE on
  DP4A grouped by expert (`moe_gu_mm.comp` ~9 ms, `moe_down_mm.comp` ~6.5 ms per call, ~760 ms of ~1150 ms per chunk).
- KV cache: f16 default; TurboQuant `--kv tq4|tq3`.
- Server: `--serve HOST:PORT`, OpenAI-compatible, prompt caching with `--cache-slots N` checkpoints (~200 MiB each with
  f16 KV). `tools/template_parity.py` checks the C++ chat template against jinja2 (11/11 pass).

## Findings to keep (do not re-try blindly)
- XMX for MoE prefill: 2.5x slower (only ~8 entries per expert per chunk).
- XMX dense kernel: removing the MMA made no difference, removing the dequant saved ~20%. Register prefetch made it
  slower (spills: Mesa keeps ARL at 128 GRF). Larger tiles (34-50 KB SLM) are slower. 64x32x128 is the best tile.
  Subgroup size 8 is the same speed as 16. Mesa lowers coopMatLoad to scalar 32-bit loads (no vectorization).
- moe_down_mm with NT=16 is 2x slower (registers). Batched MoE LPR was not swept properly (the sweep never ran).
- Speculative decoding (DFlash) is not worth it: the expert union cancels the gain. NPU is too slow (485 us/dispatch).
- f32 controllers gave no fidelity gain; the f32 router did (keep it).
- Native Vulkan memory types 2/3 are a 2 GiB pool: use type 0. CPU reads of the "cached" type run at ~16 MB/s, so
  logits use imported host memory.

## To do
1. Prefill above llama.cpp's 111 tok/s:
   - MoE DP4A kernels: sweep LPR for the batched path; cut SLM loads (reuse activations in registers across rows).
   - XMX kernel: larger tile per subgroup so each loaded A/B block feeds more dpas; fewer barriers per K.
   - Optional bigger chunks for MoE (memory cost: activations scale with MAX_T).
2. Decode: fuse small kernels (attn_prep+attn+attn_combine, mix/norm into neighbours) to cut dispatches and pipeline
   switches. IQ1_S: faster grid lookup; try requantizing its Q8_0 attention to Q4_K.
3. Fidelity: prompt 2 of `tools/fidelity.sh` is an outlier (KL 0.027 vs CPU, 0.012 vs llama.cpp Vulkan).
4. Server nice-to-haves: logprobs, multiple concurrent sequences.
