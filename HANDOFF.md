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
  `--bench --pp 512 --tg 32`, `--profile` (per-kernel times for a decode step and one prefill chunk).
- Shader disassembly: `MESA_SHADER_CACHE_DISABLE=1 INTEL_DEBUG=cs ./build/inkling --profile > log` (look for spills,
  `send` counts, `dpas`).

## Current state
| | decode tok/s | prefill pp512 tok/s | prefill pp2048 tok/s |
|---|---:|---:|---:|
| Q4_K_M, this engine | 18.6 - 19.5 | 243 - 246 | 261 |
| AD-IQ1_S, this engine | 18.0 - 20.6 | 231 - 237 | 256 - 260 |
| Q4_K_M, llama.cpp Vulkan | 9.6 | 111 | |

Measured in the `performance` platform profile; power-saver gives ~25% less prefill. GPU power (RAPL uncore, via the
sudo rules in ~/nixos-config): ~9-10 W in decode and prefill, package ~20 W on battery; pinning the minimum GPU clock
to 2250 MHz changed nothing. The GuC SLPC profile is already `base` (`power_saving` is the only alternative).

- Accuracy vs llama.cpp CPU on p2: KL 0.0007 - 0.0009 (ubatch >= 32), 0.0034 - 0.0043 (ubatch 2..8, int8 MoE
  activations), 0.0007 - 0.0028 (ubatch 1); tq4 / tq3 as before. All ubatch values 1..1024 checked; a 7207-token
  prompt gives bit-identical logits at ubatch 1024, 512 and 128.
- Decode: int8 activations + DP4A matvecs, token-major MoE. ~706 dispatches per token; a pipeline switch costs ~13 us.
- Prefill: 1024-token chunks (MAX_T; +14% over 512, 2048 adds only ~3%). Dense projections, MoE (> 16 tokens), f16
  attention and loop controllers on XMX;
  MoE tiles come from a worklist built by `moe_route.comp` and are launched with indirect dispatch.
- KV cache: f16 default; TurboQuant `--kv tq4|tq3`.
- Conv rings keep every position of chunks <= 12 tokens (speculative verify batches roll back), else the last 3.
- Server: `--serve HOST:PORT`, OpenAI-compatible, prompt caching with `--cache-slots N` checkpoints (~200 MiB each with
  f16 KV). `tools/template_parity.py` checks the C++ chat template against jinja2 (11/11 pass).
- DSpark (`--dspark`, opt-in, CLI and server): port verified against Unsloth's llama.cpp build (greedy acceptance on
  /tmp/p1.txt n=3: ours 44% / 21%, theirs 46% / 21% for IQ1_S / Q4_K_M). Net loss on natural text.

## Findings to keep (do not re-try blindly)
- XMX for MoE prefill: slower with 128-token chunks (~8 entries per expert), faster with 512 (~32), fullest tiles at
  1024 (~64 per expert, matching the 64-entry tiles).
- OpenCL hybrid (branch `opencl-hybrid`): prefill matmuls in OpenCL C on Intel's runtime, buffers shared as DMA-bufs,
  CPU waits at each API switch (~1.2 ms each). Per 512 tokens: dense Q4_K 175 vs 305 ms (IGC's 256 GRF + wide
  per-thread loads), MoE gate/up 699-808 vs 631 ms (f16 dequant tile and int8 MMQ variants both lost: MMQ is bound by
  the per-32-block f32 rescale, not XMX). End to end: dense-only +2-4%, everything in OpenCL -9%. Not merged.
- Same-session A/B only: a stale profile (1020 ms Vulkan MoE gate/up, really 631) made the OpenCL work look like a
  2x win before measuring both sides together.
- XMX dense kernel: removing the MMA made no difference, removing the dequant saved ~20%. Register prefetch made it
  slower (spills: Mesa keeps ARL at 128 GRF). Larger tiles (34-50 KB SLM) are slower. The kernel is now 64x64 tokens
  with activations staged in SLM (256 threads); the old best was 64x32x128.
  Subgroup size 8 is the same speed as 16. Mesa lowers coopMatLoad to scalar 32-bit loads (no vectorization).
- moe_down_mm with NT=16 is 2x slower (registers). Batched MoE LPR was not swept properly (the sweep never ran).
- Speculative decoding: DSpark works but loses on natural text (acceptance 20 - 45%, a verify step touches the
  expert union). Unsloth recommends n=2 or 3; n=2 untested. Sampled IQ1_S acceptance was 29% vs the reference's 42%
  in one run (Q4_K_M sampled was higher than the reference): check over several seeds. NPU is too slow (485 us/dispatch).
- f32 controllers gave no fidelity gain; the f32 router did (keep it).
- Native Vulkan memory types 2/3 are a 2 GiB pool: use type 0. CPU reads of the "cached" type run at ~16 MB/s, so
  logits use imported host memory.
- Decode overhead (Q4_K_M, ~50 ms/token): dropping every barrier (wrong results) gives ~37 ms, the bandwidth floor.
  That ~12 ms is the ramp-up/tail of each dependent dispatch, mostly around the big matvecs: in isolation
  (`--kbench`) moe_gu runs 254 us at 94 GB/s and moe_down Q5_0 200 us, in the graph 332 and 241 us. Skipping the
  prep -> attention -> combine barriers (the fusion candidate) gained < 1% (noise is ~5% run to run), so kernel
  fusion of the small kernels is not worth it. Compute-only barriers instead of compute+transfer+indirect: +4%.
- Decode attention split size 32 / 64 / 128 positions per split: no difference at 2K context.

## To do
1. Decode is at the dependency-chain floor: kernels run at bandwidth, small-kernel fusion is bounded at < 1%. What is
   left needs overlapping dependent big kernels (e.g. expert-granular gate/up -> down handoff) or fewer weight bytes.
   IQ1_S: try requantizing its Q8_0 attention to Q4_K.
2. The speculative loop exists twice (`src/main.cpp` generate, `src/server.cpp` session::generate); merge them.
3. Fidelity: prompt 2 of `tools/fidelity.sh` is an outlier (KL 0.027 vs CPU, 0.012 vs llama.cpp Vulkan).
4. Server nice-to-haves: logprobs, multiple concurrent sequences.
