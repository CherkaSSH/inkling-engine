# Arc 140T (Arrow Lake-H iGPU, PCI 0x7d51) — hardware facts for kernel tuning

Scope: Intel Core Ultra 7 255H laptop, Mesa 26.3.1 ANV on Linux (Xe kernel driver), GLSL compute shaders.
Every number cites a primary source (Intel docs/whitepapers/ARK, oneAPI GPU Optimization Guide, Khronos specs,
Mesa source at gitlab.freedesktop.org, Linux kernel, Intel Graphics Compiler docs). Items not found in primary
sources are marked **not found**; reasoning on top of sources is marked **[inference]**.

## Primary sources used

- [S1] Linux kernel `include/drm/intel/pciids.h` (INTEL_ARL_H_IDS includes 0x7D51): https://github.com/torvalds/linux/blob/master/include/drm/intel/pciids.h
- [S2] Mesa `src/intel/dev/intel_device_info.c` (ARL_H uses MTL_CONFIG; `.has_systolic = true` for ARL_H only; XEHP_FEATURES sets `.verx10 = 125`; `intel_device_info_get_max_slm_size` returns 64 KiB for verx10 < 200): https://gitlab.freedesktop.org/mesa/mesa/-/raw/main/src/intel/dev/intel_device_info.c
- [S3] Mesa `src/intel/vulkan/anv_physical_device.c` (limits: maxComputeSharedMemorySize, subgroup sizes 8..32, coop-matrix props M=8/N=8/K=16|32, has_cooperative_matrix = has_systolic): https://gitlab.freedesktop.org/mesa/mesa/-/raw/main/src/intel/vulkan/anv_physical_device.c
- [S4] Mesa `src/intel/vulkan/anv_shader_compile.c:1488` (`brw_nir_lower_cmat(nir, nir->info.api_subgroup_size)`): https://gitlab.freedesktop.org/mesa/mesa/-/raw/main/src/intel/vulkan/anv_shader_compile.c
- [S5] Mesa `src/intel/compiler/brw/brw_nir_lower_cooperative_matrix.c` (coop-matrix lowering; muladd → `nir_dpas_intel` with systolic_depth=8, repeat_count=8 at lines 878-888): https://gitlab.freedesktop.org/mesa/mesa/-/raw/main/src/intel/compiler/brw/brw_nir_lower_cooperative_matrix.c
- [S6] Mesa `src/intel/compiler/brw/brw_from_nir.cpp` (native DPAS emission, exec size 8 for ver<20 at line 4290; DP4A at 1604-1626; `emit_barrier` at 2778, barrier case at 4188-4203): https://gitlab.freedesktop.org/mesa/mesa/-/raw/main/src/intel/compiler/brw/brw_from_nir.cpp
- [S7] Mesa `src/intel/compiler/brw/brw_compiler.c:99` (`compiler->lower_dpas = !devinfo->has_systolic || ...`) and `src/intel/compiler/brw/brw_lower_dpas.cpp` (emulation: fp16→ALU MUL/MAC, int8→DP4A): https://gitlab.freedesktop.org/mesa/mesa/-/raw/main/src/intel/compiler/brw/brw_compiler.c , https://gitlab.freedesktop.org/mesa/mesa/-/raw/main/src/intel/compiler/brw/brw_lower_dpas.cpp
- [S8] Mesa `src/intel/vulkan/genX_cmd_buffer.c` (PIPE_CONTROL emission with `CommandStreamerStallEnable` / post-sync ops around GPGPU dispatches, lines ~3037-3220, 3063, 3939, 4204): https://gitlab.freedesktop.org/mesa/mesa/-/raw/main/src/intel/vulkan/genX_cmd_buffer.c
- [S9] oneAPI GPU Optimization Guide 2025.2, "Intel Xe GPU Architecture" (Xe-LPG row: 8 Xe-cores, 16 VE/core, 8 threads/VE, GRF 128/256 regular/large, 256-bit registers, L1 160 KB/core, SLM 128 KB/core, max SLM/WG 64 KB, max WG 1024, subgroups 8/16/32, L3 4 MB): https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/intel-xe-gpu-architecture.html
- [S10] oneAPI guide 2025.2, "Thread Mapping and GPU Occupancy" (WG→Xe-core mapping, SLM allocation rounds to [2,4,8,16,24,32,48,64,96,128] KB, 65 KB → 96 KB → only 1 WG/core): https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/thread-mapping-and-gpu-occupancy.html
- [S11] oneAPI guide 2025.2, "Shared Local Memory" (SLM per Xe-core; 64 consecutive bytes in 16 banks at 4-byte granularity → bank conflicts; "The barrier has a cost and the cost may increase with a larger work-group size"): https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/shared-local-memory.html
- [S12] oneAPI guide 2025.2, "Considerations for Selecting Work-Group Size" (pick max work-group size; HW threads per WG = WG/subgroup): https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/considerations-for-selecting-work-group-size.html
- [S13] oneAPI guide 2025.2, "Boost Matrix Multiplication Performance with Intel XMX" + "Programming Intel XMX Using SYCL Joint Matrix": https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/boost-matrix-multiplication-performance-with-intel.html , https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/programming-intel-xmx-using-sycl-joint-matrix.html
- [S14] oneAPI guide 2025.2, "Small Register Mode vs. Large Register Mode" (XVE has 64 KB register space; small = 128 GRF × 64 B with 8 threads, large = 256 GRF with 4 threads; IGC picks small by default outside PVC): https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/small-register-mode-vs-large-register-mode.html
- [S15] oneAPI guide 2023.2, "Intel Xe GPU Architecture" (Xe-HPG Xe-core: 16 XVE + 16 XMX, XVE 256-bit/8 FP32, Xe-core delivers 256 FP32, 4096 INT8, 2048 FP16/BF16 ops/clk, 512 B/clk load/store per Xe-core; Xe-LP EU table: INT8 = 32 ops/clk/EU via DP4A; Xe-LP DSS data port 128 B/cycle): https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2023-2/intel-xe-gpu-architecture.html
- [S16] Intel white paper "Introduction to the Xe-HPG Architecture" (Xe-core = 16 XVE + 16 XMX + L1/SLM; L1/SLM unified up to 192 KB L1 or 128 KB SLM per Xe-core; L2 64 B/clk/bank, 2048 B/clk on 32-core ACM-G10; Table 1 per-XVE rates: INT8 DP4A 64 ops/clk, XMX FP16 128, XMX INT8 256, XMX INT4/2 512 ops/clk/XMX; Table 3: ACM-G10 GRF/XVE 32 KB, INT8 DP4A 32768 ops/clk total; DPAS supports FP16/BF16/INT8/INT4/INT2, 16/32-bit accumulate, co-issuable with ALU): https://cdrdv2-public.intel.com/758302/introduction-to-the-xe-hpg-architecture-white-paper.pdf
- [S17] Intel Graphics Compiler (IGC) VISA doc, DP4A instruction (4-way 8-bit dot product per 32-bit lane, 32-bit accumulate): https://raw.githubusercontent.com/intel/intel-graphics-compiler/master/documentation/visa/instructions/DP4A.md
- [S18] Intel ARK, Core Ultra 7 255H (24M Cache; Arc 140T GPU; Series 2/Arrow Lake): https://www.intel.com/content/www/us/en/products/sku/241751/intel-core-ultra-7-processor-255h-24m-cache-up-to-5-10-ghz/specifications.html ; series chart (255H → Intel Arc 140T GPU): https://www.intel.com/content/www/us/en/ark/products/series/241071/intel-core-ultra-processors-series-2.html ; memory types LPDDR5x up to 8533 MT/s, 2 channels (ARK Memory Specifications, same for Series 2 H SKUs, cf. 155H page): https://ark.intel.com/content/www/us/en/ark/products/236847/intel-core-ultra-7-processor-155h-24m-cache-up-to-4-80-ghz.html
- [S19] TechPowerUp GPU DB, "Intel Arc 140T Mobile" (1024 shading units, 128 EUs, 128 XMX cores, 8 RT cores, 8 MB L2, Xe-LPG+, boost up to 2350 MHz for the 285H variant): https://www.techpowerup.com/gpu-specs/arc-140t-mobile.c4268 ; Notebookcheck Arc 140T (8 cores = 128 CUs = 1024 shaders, 8 MB L2; GPU boost 2250 MHz on Core Ultra 7 255H, 2350 MHz on 285H): https://www.notebookcheck.net/Intel-Arc-140T-Benchmarks-and-Specs.942050.0.html
- [S20] Khronos, VK_KHR_cooperative_matrix + SPV_KHR_cooperative_matrix: https://registry.khronos.org/vulkan/specs/latest/man/html/VK_KHR_cooperative_matrix.html , https://github.khronos.org/SPIRV-Registry/extensions/KHR/SPV_KHR_cooperative_matrix.html
- [S21] JEDEC JESD209-5C (LPDDR5/5X, up to 8533 MT/s): https://www.jedec.org/sites/default/files/docs/JESD209-5C.pdf
- [S22] Phoronix on Mesa 26.3: Large GRF (256-register) mode enabled only for DG2/Alchemist and BMG/Xe2, not MTL/ARL: https://www.phoronix.com/news/Intel-Large-GRF-Mode-Mesa-26.3

## 1. Identity, Gfx IP version, topology, clocks, registers

| Fact | Value | Source |
|---|---|---|
| PCI device ID 0x7d51 | Arrow Lake-H graphics (INTEL_ARL_H_IDS) | [S1] |
| Mesa platform / Gfx IP | `INTEL_PLATFORM_ARL_H` via `MTL_CONFIG(ARL_H)`, `.verx10 = 125` (Gfx 12.5; Intel marketing calls it "Xe-LPG+", TPU "Generation 12.74") | [S2], [S19] |
| Mesa feature flags on ARL_H | `.has_systolic = true` (native DPAS/XMX; MTL is false per BSpec 55414), `.has_bfloat16 = true` | [S2] |
| Xe-cores / XVEs / threads | 8 Xe-cores, 16 XVE (vector engines) per Xe-core = 128 XVE, 8 hardware threads per XVE = **1024 threads** | [S9] (Xe-LPG row), [S19] |
| XMX per Xe-core | 16 matrix engines per Xe-core = 128 XMX total | [S16] p.4, [S19] |
| Threads per XVE / GRF | 8 threads/XVE in regular mode; 128 GRF per thread (256 in "large register" mode, which halves threads/XVE to 4); register width 256 bit (32 B) on Xe-LPG; GRF = 32 KB per XVE | [S9], [S14], [S16] Table 3 |
| ANV GRF mode on ARL with Mesa 26.3.1 | Regular/small mode: **128 GRF per thread** (matches your observation). Large-GRF (256) was enabled in Mesa 26.3 only for DG2 and Xe2/BMG, not MTL/ARL | [S22], [S2], [S14] |
| GPU clocks (255H) | Boost ≈ **2.25 GHz** (2350 MHz on 285H variant); ARK page is JS-rendered, value taken from ARK-derived databases | [S19]; direct ARK number: **not found** |
| SoC LLC | 24 MB Intel Smart Cache, shared between CPU and iGPU | [S18] |

Derived peaks at 2.25 GHz [S15][S16] **[inference: rate × clock × core count]**:
- XMX FP16 DPAS: 8 cores × 2048 ops/clk × 2.25 GHz ≈ **36.9 TFLOPS** (ops, MAC counted as 2)
- XMX INT8 DPAS: 8 × 4096 × 2.25 GHz ≈ **73.7 TOPS**
- XVE FP32: 128 XVE × 8 FMA × 2 × 2.25 GHz ≈ 4.6 TFLOPS
- XVE INT8 DP4A: 128 × 64 ops/clk × 2.25 GHz ≈ **18.4 TOPS** (i.e. XMX int8 DPAS is **4×** DP4A per Xe-core: 4096 vs 1024 ops/clk)

Implication: your coop-matrix f16 kernel at ~1.0 TFLOPS runs at ~3% of the ~37 TFLOPS XMX peak, and your DP4A MoE kernel at ~1.2 TOPS at ~7% of the ~18 TOPS DP4A peak (and ~1.6% of the INT8 DPAS peak). Neither is anywhere near arithmetic-bound, consistent with your "removing the MMA changed nothing" observation.

## 2. Memory hierarchy: SLM, L1, L2/LLC, DRAM

| Fact | Value | Source |
|---|---|---|
| SLM per Xe-core | 128 KB (Xe-LPG; unified L1/SLM pool on Xe-HPG: up to 192 KB L1 or 128 KB SLM per Xe-core) | [S9], [S16] p.7 |
| Max SLM per work-group | **64 KB** on Xe-LPG/Xe-HPG. Mesa: `intel_device_info_get_max_slm_size` → 64 KiB for verx10<200; ANV `maxComputeSharedMemorySize = MIN2(MAX_SLM_SIZE, 64K)` | [S9], [S2], [S3] |
| SLM allocation granularity / occupancy | Allocations round up to [2,4,8,16,24,32,48,64,96,128] KB; with 128 KB SLM per Xe-core, a WG using 65 KB actually takes 96 KB → only 1 WG resident per Xe-core (50% occupancy); 64 KB → 2 WGs | [S10] |
| SLM banking | 64 consecutive bytes stored in 16 consecutive banks at 4-byte granularity (16 banks); same-bank accesses serialize (bank conflict) | [S11] |
| SLM/L1 bandwidth per Xe-core | Xe-HPG Xe-core load/store bandwidth 512 B/clk (Xe-LP DSS data port: 128 B/clk). Xe-LPG-specific bytes/clk: **not found**; **[inference]** same Xe-core design as Xe-HPG → ~512 B/clk | [S15]; [S16] |
| L1 per Xe-core | 160 KB (Xe-LPG, 2025-2 table); Xe-HPG 192 KB unified L1/SLM | [S9], [S16] |
| L2 on ARL-H graphics tile | 8 MB (TPU/Notebookcheck); Xe-HPG L2: 64 B/clk/bank, 2048 B/clk on 32-core ACM-G10 | [S19], [S16] p.8 |
| LLC | oneAPI table lists "L3 4 MB" for the Xe-LPG (MTL 155H) row; SoC-level 24 MB Smart Cache shared with CPU on 255H. Exact GPU LLC topology on ARL-H: partially documented **[inference]** iGPU's last level is the SoC 24 MB LLC via the fabric | [S9], [S18] |
| DRAM | LPDDR5x up to 8533 MT/s (or DDR5-5600), 2 memory channels → theoretical 2 × 64-bit × 8533 MT/s = **136.5 GB/s** **[inference: arithmetic on ARK/JEDEC values]** | [S18], [S21] |
| Max work-group size | 1024 invocations; HW threads needed per WG = WG size / subgroup size; Xe-core has 128 HW threads | [S9], [S3], [S12] |

Implication: your 88 GB/s DRAM stream is ~64% of the 136.5 GB/s theoretical LPDDR5X-8533 peak — normal for streaming, so DRAM bandwidth is not the main suspect for the compute kernels. SLM is 128 KB/core with a hard 64 KB/WG cap; 34–50 KB/WG requests round to 48/64 KB and directly cut the number of resident work-groups per Xe-core ([S10]), which is a plausible reason those variants were much slower.

## 3. XMX/DPAS and how Mesa ANV lowers VK_KHR_cooperative_matrix (key item)

### Hardware
- XMX executes DPAS on a 2D systolic array; supports FP16, BF16, INT8, INT4, INT2 with 16/32-bit accumulate; DPAS co-issues with XVE ALU ops [S16] p.5-6.
- Per-XMX per-clock rates (Xe-HPG, same Xe-core as Xe-LPG): FP16 128 ops, BF16 128, INT8 256, INT4/INT2 512 → per Xe-core 2048 FP16 / 4096 INT8 ops/clk [S16] Table 1/Table 3, [S15].
- Native DPAS execution size on Gfx < 20 (incl. ARL, verx10=125) is **SIMD8** (`dpas_exec_size = ver>=20 ? 16 : 8`) [S6] line 4290.

### ANV exposure
- `VK_KHR_cooperative_matrix` is exposed iff `devinfo->has_systolic` (true on ARL_H) [S3] line ~3219.
- Reported properties: scope = subgroup; MSize=8, NSize=8 (exec size 8 on ver<20), KSize=16 for FP16 (and FP16→FP32 accum), KSize=32 for SINT8/UINT8 → shapes **8x8x16 (f16) and 8x8x32 (int8)** only [S3] `anv_fill_cooperative_matrix_prop` (~lines 3748-3810). Subgroup sizes 8/16/32 (min 8, max 32 on ver<20) [S3] lines ~1520-1523.

### Mesa lowering (brw_nir_lower_cooperative_matrix.c) [S5], called with your requested subgroup size [S4]
- Each coop matrix is distributed across the subgroup: `elements_per_invocation = rows*cols / subgroup_size`, packed `packing_factor = 32/element_bits` per 32-bit dword (2 for f16, 4 for int8). Register layout: for A and accumulator, one register = one matrix row; for B, one register = one matrix column (file header). For an 8x16 f16 A tile at subgroup 16: 8 elements/lane = **4 dwords (4 registers) per lane**; at subgroup 8: 8 dwords per lane.
- `coopMatLoad/Store` has two paths. `memory_layout_matches_register_layout = (layout == ROW_MAJOR) == (use != B)`, i.e. **A/accumulator row-major memory, B col-major memory** take the "dword-at-a-time" path: one scalar 32-bit load per slice component, address = `base + i_step*i`, with `i_stride = stride/packing` and `i_step = i_stride * subgroup_size/cols` (row-major) — **num_components scalar 32-bit loads per lane** (4 for 8x16 f16 @ sg16 — exactly the 4 scalar `load_shared` per lane you saw). The other path (mismatched layout, e.g. B row-major from global) emits `packing_factor` **scalar element-size loads per component** and repacks (8 scalar 16-bit loads per lane for 16x8 f16 B @ sg16), which the backend may merge into partial-width vectors — consistent with your "two 12-byte load_global, only .x/.z used".
- Stride is in elements of the pointer type and converted by bit width; there is no alignment-based vectorization logic in this pass — a load becomes a single wide vector instruction only if the per-lane component addresses happen to be consecutive (`i_step == 1`), which for these 8-wide shapes and normal strides does not happen. So coopMatLoad is inherently *num_components scalar loads per lane*; bandwidth is saved by cross-lane coalescing (SIMD16 × 4 B = 64 B per instruction) and by keeping lanes conflict-free (stride multiple of 16 B keeps the 16 banks covered).
- `coopMatMulAdd` always lowers to `nir_dpas_intel(..., systolic_depth = 8, repeat_count = 8)` [S5] lines 878-888 — matching your NIR dump.
- On ARL (`has_systolic = true`) that becomes a **native hardware DPAS** instruction (exec size 8) [S6] lines 4249-4302; `brw_lower_dpas` (which would expand DPAS to ALU MUL/MAC for f16 or DP4A for int8) runs only when `!has_systolic` (i.e. MTL) or `INTEL_LOWER_DPAS` is set [S7]. So on your 0x7d51 the XMX hardware *is* used; the problem is feeding it.

Implication: per K-step your kernel pays (at sg16) 4 scalar SLM loads for the 8x16 A tile + B loads from global (partial-width if layout mismatched) + dequant writes to SLM + 2 barriers, to feed only one 8x8x16 DPAS per subgroup. The XMX is starved by data movement, not by MMA throughput. Prefer A row-major / B col-major (the "matching" path, 32-bit loads), keep strides 16-byte aligned, load B through SLM if possible, and issue many DPAS per loaded tile (larger per-subgroup tiles, e.g. 32x64x16 as Intel recommends [S13]) instead of one 8x8x16.

## 4. DP4A throughput
- DP4A semantics: per 32-bit lane, dst = src0 + 4×(int8×int8) [S17].
- Throughput: 64 INT8 ops/clk per XVE on Xe-HPG/LPG (ACM-G10: 32768 ops/clk ÷ 512 XVE) [S16] Table 3; Xe-LP EU does 32 ops/clk [S15]. Mesa emits `DP4A` for integer dot-product intrinsics [S6] lines 1604-1626; int8 DPAS on non-systolic parts is also emulated with DP4A [S7].
- Per Xe-core: DP4A = 16 × 64 = 1024 INT8 ops/clk vs XMX DPAS 4096 ops/clk → **XMX is 4× the DP4A path for int8** [S15][S16] **[inference: ratio of published per-core rates]**.

Implication: a DP4A-based int8 MoE kernel can never exceed ~18 TOPS on this GPU (at 2.25 GHz), and with per-iteration SLM activation reads you got 1.2 TOPS. Moving the dot products to XMX (coop matrix 8x8x32 int8) or at least batching SLM reads into wide vector loads is the big lever.

## 5. Barriers, work-group size, SIMD width guidance
- "The barrier has a cost and the cost may increase with a larger work-group size… try different work-group sizes" [S11]. Mesa lowers `barrier()` to a gateway barrier SEND + wait [S6] `emit_barrier` (line 2778, case at 4188-4203). Exact cycle cost: **not found** in primary sources.
- Work-group: pick the max (1024); HW threads per WG = WG/subgroup; Xe-core has 128 HW threads; WG 1024 @ sg16 uses 64 threads → 2 WGs fill a core [S9][S12][S10]. For XMX GEMM Intel recommends subgroup partitioning to 32x64x16 per subgroup (16 DPAS reusing 4 A / 4 B / 16 C), work-group blocking ~256x256 with K-block 32, large register file for GEMM (`-ze-opt-large-register-file` in IGC), and `joint_matrix_prefetch` [S13]. DG2/Xe-HPG int8 joint-matrix combo is 8x8x32 [S13].
- SIMD/subgroup sizes supported: 8, 16, 32 on Xe-LPG [S9]; ANV compute min subgroup 8, max 32 [S3].

Implication: with 128-thread WGs (8 subgroups of 16) and 2 barriers per K step, barrier latency is paid by all 128 threads each K step; amortize by increasing the K-chunk per barrier pair and using larger per-subgroup matrix tiles (more DPAS per load).

## 6. Dispatch / pipeline-switch overhead on ANV
- ANV emits `PIPE_CONTROL` with `PostSyncOperation` and `CommandStreamerStallEnable` (CS stall) around compute dispatches when needed (e.g. `current_pipeline == GPGPU && post_sync_op != NoWrite` → CS stall) [S8] genX_cmd_buffer.c lines ~3037-3220, 3063, 3939, 4204; each submit ends in an execbuf ioctl (anv_queue.c). A pipeline bind with a different SLM size / different pipeline forces full pipeline state reprogram — **[inference]** this is what dominates your ~13 µs switch; the ~2.6 µs trivial dispatch is the same-pipeline case. Exact µs breakdown from Intel docs: **not found**.
- Mitigations (from the code paths above): keep the same pipeline bound across dispatches, avoid changing per-kernel SLM size between dispatches, record secondary command buffers once, and batch many dispatches per `vkQueueSubmit`.

## 7. Memory bandwidth of the 255H
- LPDDR5x up to 8533 MT/s, 2 channels [S18]; JEDEC JESD209-5C defines LPDDR5X up to 8533 MT/s [S21]. Theoretical peak 2 × 64-bit × 8533 MT/s = **136.5 GB/s** **[inference: arithmetic]**. Your 88 GB/s ≈ 64% of that. iGPU shares the SoC 24 MB LLC and the DRAM bus with the CPU [S18].

Implication: DRAM streaming at 88 GB/s is close to practical peak; compute kernels should not be DRAM-bound unless they stream more than they compute.

## 8. Intel guidance for XMX GEMM / int8 dot kernels (summary)
- Keep XMX fed: multiple DPAS per subgroup (32x64x16), K-blocking 256x256x32, SLM staging, prefetch, large register file [S13].
- SLM 128 KB/core, max 64 KB/WG; account for allocation rounding when computing occupancy [S9][S10].
- Bank conflicts: 16 banks × 4 B; pad/swizzle so concurrent lanes hit different banks [S11].
- Barriers cost and grow with WG size [S11]; barriers require the WG to fit one Xe-core's SLM [S15] (Xe-LP DSS text, same rule on Xe).

## Likely explanations (ranked) for the slow kernels

1. **XMX matmul (1.0 TFLOPS ≈ 3% of ~37 TFLOPS peak)**: not MMA-bound (matches "removing MMA changed nothing"). Mesa's coopMatLoad lowers to 4 scalar 32-bit SLM loads per lane for the 8x16 f16 A tile at sg16 [S5], and your B loads from global took the mismatched-layout path (partial 12-byte vectors) — so every K step is dominated by scalar load instructions, SLM dequant stores, and 2 barriers across 128 threads, while each subgroup issues only one 8x8x16 DPAS [S5][S6]. Fix direction: A row-major + B col-major, 16 B-aligned strides, B staged via SLM, bigger per-subgroup tiles (32x64x16 per [S13]), fewer/larger K chunks per barrier.
2. **Register pressure / 128 GRF**: ANV on ARL uses regular 128-GRF mode even in Mesa 26.3 (large GRF enabled only for DG2/Xe2 [S22]); spills from register prefetch explain why prefetch was slower. Intel recommends large register file for GEMM, but on ANV/ARL you can't get 256 GRF — reduce live registers instead.
3. **SLM 34–50 KB variants slower**: SLM allocations round to 48/64 KB and the 128 KB/core SLM then fits fewer work-groups per Xe-core ([S10] rounding table), lowering occupancy — consistent with 17 KB being fine.
4. **DP4A MoE (1.2 TOPS ≈ 7% of the 18 TOPS DP4A peak; DPAS int8 peak is 4× higher at ~74 TOPS)**: DP4A runs on the XVE ALU (64 int8 ops/clk/XVE [S16]) while XMX does 256/XMX/clk; plus per-inner-iteration SLM reads of activations add scalar loads. Use 8x8x32 int8 coop matrices (ANV reports them [S3]) or widen SLM loads.
5. **Dispatch 13 µs switch**: PIPE_CONTROL CS-stall + full pipeline state reprogram on pipeline/SLM change [S8] — **[inference]**; mitigate by reusing one pipeline and batching dispatches (2.6 µs trivial dispatch is the same-pipeline floor).
6. **DRAM 88 GB/s** is ~64% of the 136.5 GB/s LPDDR5X-8533 theoretical peak — normal, not the bottleneck for these kernels.

## Not found in primary sources
- Exact barrier latency in cycles; Xe-LPG-specific SLM bytes/clk (Xe-HPG figure 512 B/clk/Xe-core cited instead); direct ARK "Graphics Max Dynamic Frequency" text for 255H (JS-rendered page; 2.25 GHz taken from ARK-derived databases [S19]); ARL-H slice topology in the kernel driver; Intel-published per-cycle cost of a pipeline switch.
