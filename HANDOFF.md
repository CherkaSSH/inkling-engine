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
- Benchmarks are noisy: the same binary varies up to ~7% run to run (thermals), and the power profile matters
  (`cat /sys/firmware/acpi/platform_profile` must say `performance`; power-saver cost ~25% prefill). Compare A/B in
  the same session, alternate the variants, 2-4 reps. Never compare against a profile from an earlier session.
  `--bench --pp 512 --tg 32`, `--profile` (per-kernel times for a decode step and one prefill chunk).
- `--bench` uses a repeated quicksort snippet as the prompt (Gemini changed it from a repeated sentence): fine for
  throughput, but it inflates speculative-decoding acceptance to 89-99%. Judge DSpark on /tmp/p1.txt (natural text).
- Power measurement: `sudo -n cat /sys/class/powercap/intel-rapl:0/energy_uj` (package) and `intel-rapl:0:1` (GPU
  uncore); `sudo -n tee` to `/sys/class/drm/card1/gt/gt0/rps_{min,max,boost}_freq_mhz`. Passwordless only for these
  (rule in ~/nixos-config/configuration.nix, commit cbc1103).
- Shader disassembly: `MESA_SHADER_CACHE_DISABLE=1 INTEL_DEBUG=cs ./build/inkling --profile > log` (look for spills,
  `send` counts, `dpas`).

## Current state
| | decode tok/s | prefill pp512 tok/s | prefill pp2048 tok/s |
|---|---:|---:|---:|
| Q4_K_M, this engine | 19.5 - 20.3 | 255 - 266 | 279 |
| AD-IQ1_S, this engine | 20.1 - 20.9 | 258 - 266 | 272 |
| AD-IQ1_S, `--requant-attn` | 23.6 - 24.4 | 261 - 268 | 273 |
| Q4_K_M, llama.cpp Vulkan | 9.6 | 111 | |

Measured in the `performance` platform profile; power-saver gives ~25% less prefill. GPU power (RAPL uncore, via the
sudo rules in ~/nixos-config): ~9-10 W in decode and prefill, package ~20 W on battery; pinning the minimum GPU clock
to 2250 MHz changed nothing. The GuC SLPC profile is already `base` (`power_saving` is the only alternative).

- Accuracy vs llama.cpp CPU on p2: KL 0.0007 - 0.0009 (ubatch >= 32), 0.0034 - 0.0043 (ubatch 2..8, int8 MoE
  activations), 0.0007 - 0.0028 (ubatch 1); tq4 / tq3 as before. All ubatch values 1..1024 checked; a 7207-token
  prompt gives bit-identical logits at ubatch 1024, 512 and 128.
- Decode: int8 activations + DP4A matvecs, token-major MoE. ~706 dispatches per token; a pipeline switch costs ~13 us.
  Opt-in `--requant-attn` requantizes `T_Q8_0` attention projections (`attn_in`, `wo`) to `Q4_K` at load time (+2.1 s
  load, -300 MiB GPU memory, +15-21% decode on IQ1_S: 20.1-20.9 -> 23.6-24.4 tok/s; fidelity cost KL 0.007-0.009 on
  p2 and 0.06-0.13 on short prompts in `tools/fidelity.sh`).
- Prefill: 1024-token chunks (MAX_T; +14% over 512, 2048 adds only ~3%). Dense projections (`mm_xmx.comp`, SIMD8
  64x128x64, 0 spills), f16 attention (`attn_prefill_f16.comp`, SIMD8, 0 spills), MoE (> 16 tokens), and loop
  controllers on XMX; MoE tiles come from a worklist built by `moe_route.comp` and are launched with indirect dispatch.
- KV cache: f16 default; TurboQuant `--kv tq4|tq3`.
- Conv rings keep every position of chunks <= 12 tokens (speculative verify batches roll back), else the last 3.
- Server: `--serve HOST:PORT`, OpenAI-compatible (`/v1/chat/completions`, `/v1/completions`, `/v1/models`,
  `/apply-template`), prompt caching with `--cache-slots N` checkpoints (~200 MiB each with f16 KV), `logprobs` and
  `top_logprobs` (streaming and non-streaming). `tools/template_parity.py` checks the C++ chat template against
  jinja2 (11/11 pass).
- DSpark (`--dspark`, opt-in, CLI and server sharing `src/generate.h`): port verified against Unsloth's llama.cpp
  build (greedy acceptance on /tmp/p1.txt n=3: ours 44% / 21%, theirs 46% / 21% for IQ1_S / Q4_K_M). Net loss on
  natural text.

## History of this round (commits on main)
- `fdcaf2f` Gemini's work, unmodified: DSpark drafter, MAX_T 128 -> 512, XMX MoE with indirect dispatch,
  attn_prefill_f16, ctrl_xmx, retuned mm_xmx, IQ1_S grid packed to 2 bits/trit in SLM. Review found no correctness
  bugs; fidelity held on every path. Prefill went ~110 -> ~230 tok/s; decode did not change (Gemini's "21 tok/s"
  is IQ1_S on a warm GPU, which HEAD also reaches; its "170 prefill" was measured in power-saver).
- `ebe645f` docs/comment fixes. `f58cfd0` MAX_T 1024 (+14% prefill). `16afbdd` compute-only barriers (+4% decode).
  `8763ec8` decode measurements.
- Branch `opencl-hybrid` (`6d4d6a1`): the OpenCL experiment, not merged (details below).

## Findings to keep (do not re-try blindly)
- XMX for MoE prefill: slower with 128-token chunks (~8 entries per expert), faster with 512 (~32), fullest tiles at
  1024 (~64 per expert, matching the 64-entry tiles).
- OpenCL hybrid (branch `opencl-hybrid`): prefill matmuls in OpenCL C on Intel's runtime, buffers shared as DMA-bufs,
  CPU waits at each API switch (~1.2 ms each). Per 512 tokens: dense Q4_K 175 vs 305 ms (IGC's 256 GRF + wide
  per-thread loads), MoE gate/up 699-808 vs 631 ms (f16 dequant tile and int8 MMQ variants both lost: MMQ is bound by
  the per-32-block f32 rescale, not XMX). End to end: dense-only +2-4%, everything in OpenCL -9%. Not merged.
- Same-session A/B only: a stale profile (1020 ms Vulkan MoE gate/up, really 631) made the OpenCL work look like a
  2x win before measuring both sides together.
- XMX dense kernel (`mm_xmx.comp`) & `attn_prefill_f16.comp` with SIMD8 (`NTH=256, subgroup=8`, 32 HW threads/WG):
  halving subgroup width cuts non-coopmat register pressure in half while keeping native 8-wide DPAS and 100% occupancy.
  - `mm_xmx.comp` at `BM=64, BN=128, BK=64` (128 for Q6_K), `acc[2][2]` = 32 GRFs, 0 spills, coalesced `uvec4` Q8_0/Q4_K
    dequant: closed the entire Vulkan vs IGC dense-matmul gap (`mm_dense_Q4_K` 305 -> 178 ms vs IGC 175 ms;
    `mm_dense_Q8_0` 298 -> 182-191 ms). `NTH=256, sg=16, acc[2][4]` spilled 87:104 and regressed to 443 ms.
  - `attn_prefill_f16.comp` in SIMD8 + 2-pass `s_kv` softmax: eliminated `16:27` spills -> `0:0`, 255-274 -> 203-219 ms.
  - `moe_gu_xmx.comp` / `moe_down_xmx.comp`: keep at `NTH=512, sg=16` (`NTH=256, sg=8` hurt `IQ1_S`/`Q2_0` where
    `UNIT=16` has 512 units/chunk). Coalesced 512-thread `Q8_0` in `moe_down_xmx` helped (158 -> 148 ms); splitting
    `Q4_K`/`Q5_0` across 2 threads duplicated `q` loads and hurt.
- moe_down_mm with NT=16 is 2x slower (registers). Batched MoE LPR was not swept properly (the sweep never ran).
- Speculative decoding: DSpark works but loses on natural text (acceptance 20 - 45%, a verify step touches the
  expert union). Unsloth recommends n=2 or 3; n=2 untested. Sampled IQ1_S acceptance was 29% vs the reference's 42%
  in one run (Q4_K_M sampled was higher than the reference): check over several seeds. NPU is too slow (485 us/dispatch)
  and cannot overlap with the GPU because DSpark requires the target model's hidden-state taps from step t before
  drafting step t+1, and shares the same LPDDR5x memory controller (draft is only ~15 ms vs ~87 ms target verify).
- Fidelity prompt 2 (`tools/fidelity.sh`, "To compute the determinant of a 3x3 matrix, you first"): not a kernel bug.
  Prompt 2 has the highest output entropy of the 4 prompts (H = 2.89 nats IQ1_S / 2.15 nats Q4_K_M; top-5 tokens within
  1.3 logits), so normal +-0.25 logit jitter produces KL ~0.024-0.031. Overall logit RMS error vs CPU on Q4_K_M prompt 2
  is 0.283 (lower than upstream llama.cpp CPU vs Vulkan at 0.503), with top-1 match and 10/10 top-10 overlap.
- f32 controllers gave no fidelity gain; the f32 router did (keep it).
- Native Vulkan memory types 2/3 are a 2 GiB pool: use type 0. CPU reads of the "cached" type run at ~16 MB/s, so
  logits use imported host memory.
- Decode overhead (Q4_K_M, ~50 ms/token): dropping every barrier (wrong results) gives ~37 ms, the bandwidth floor.
  That ~12 ms is the ramp-up/tail of each dependent dispatch, mostly around the big matvecs: in isolation
  (`--kbench`) moe_gu runs 254 us at 94 GB/s and moe_down Q5_0 200 us, in the graph 332 and 241 us. Skipping the
  prep -> attention -> combine barriers (the fusion candidate) gained < 1% (noise is ~5% run to run), so kernel
  fusion of the small kernels is not worth it. Compute-only barriers instead of compute+transfer+indirect: +4%.
- Decode attention split size 32 / 64 / 128 positions per split: no difference at 2K context.
- Decode: the GPU draws ~9-10 W because it waits on memory and on the dependency chain, not because of a power cap.
  Pinning min clock to 2250 MHz: same tok/s, +0.6 W. RAPL limits are 85/115 W, no throttle reasons set. The package
  sat at exactly 20 W in every run on battery (also in prefill): possibly a firmware battery cap; retest on AC.

## OpenCL hybrid details (branch `opencl-hybrid`)
- Setup: hardware.graphics.extraPackages = [ intel-compute-runtime ] (commit e06609d in ~/nixos-config; main does not
  need it). The user session exports LD_LIBRARY_PATH with gcc 15's libstdc++, which Mesa loads first and the runtime
  (needs GLIBCXX_3.4.35) then fails to load; the branch links libstdc++ statically and dlopens the compiler's gcc 16
  copy in a static initializer. ICDs live in /run/opengl-driver/etc/OpenCL/vendors (OCL_ICD_VENDORS).
- Interop: Vulkan exports DMA-bufs (VK_EXT_external_memory_dma_buf), OpenCL imports them (cl_khr_external_memory);
  no external semaphores, so each switch is submit+wait on one side, clFinish on the other. 4 GiB per CL buffer.
- Microbenchmarks: OpenCL kernel launch 18 us GPU-side (worse than Vulkan's ~13 us, so decode must stay on Vulkan);
  stream 69-93 GB/s; plain f16 DPAS GEMM 8704x2304x512 at 9.7 TFLOPS with 32x32 tiles per sub-group and
  -cl-intel-256-GRF-per-thread (128 GRF: spills, 1.4 TFLOPS). DPAS with sub-group 8 takes `int8 a` for f16 (short8
  is wrong and gives bogus peaks).
- In the engine, per 512 tokens: dequant was ~60% of kernel time (ablation). Wide per-thread vector loads were the
  best dequant (coalesced sub-group-per-row loop: 2x slower; packed-half math: no gain and KL 0.0007 -> 0.0013).
  MoE tile width 32: slower (dequant doubles). 128-GRF tiles (RS=16): 5x slower. int8 MMQ (no dequant, u8/i8 DPAS
  k32): KL 0.0003 but gate/up 699 ms, bound by the per-32-block f32 rescale and scale broadcasts, not XMX.
- tq3 KV amplifies tiny numeric differences ~20-300x (deterministic, not a race); judge tq paths on several prompts.

## DSpark details
- Drafter: dspark-Inkling-2-Mini-Q8_0.gguf (arch dflash, 3 layers, block 8, target taps = inputs of layer visits
  5/23/41 + final normed output; 4x4 softmax fuse; NeoX RoPE; recurrent Markov head with output projection folded).
  Checked stage by stage against the llama.cpp DSpark source (gists in /tmp) and end to end against Unsloth's
  prebuilt (github unslothai/llama.cpp releases, linux-x64-vulkan; needs LD_LIBRARY_PATH to gcc16 libstdc++ +
  openssl). Mainline llama.cpp cannot load this drafter (expects unpadded markov_w1).
- Natural prompt, 300 tokens: IQ1_S plain 19.4 (greedy) / 19.8 (t=0.6) vs dspark n=3 21.4 / 17.9; Q4_K_M plain 16.5 /
  16.1 vs n=3 11.0 / 12.3, n=5/7 worse. Greedy spec output diverges from plain greedy after 37-81 tokens: near-ties
  flipped by the batched verify kernels (Unsloth's README says the same); not a bug.

## To do
1. Decode: overlapping dependent big kernels (e.g. expert-granular gate/up -> down handoff) to break the ~12 ms
   dependency-chain ramp-up/tail floor. (`--requant-attn` done for IQ1_S: 20.1-20.9 -> 23.6-24.4 tok/s.)
2. Prefill: dense matmul (`mm_xmx.comp`, 178 ms vs IGC 175 ms) and `attn_prefill_f16.comp` (255 -> 203 ms, 0 spills)
   are done; remaining prefill budget is dominated by `moe_gu_xmx` (~650-680 ms) and `moe_down_xmx` (~300-360 ms).
3. Server nice-to-have: multiple concurrent sequences (continuous batching; `logprobs`/`top_logprobs` and shared
   `src/generate.h` speculative loop are done).
