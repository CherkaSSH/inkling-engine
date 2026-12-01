# Handoff: inkling engine + `qwen4exp` (Qwen3.8-Flash-Next) on Intel Arc 140T

This file is for whoever picks up the work next. It covers:
- the current state;
- how to build, run and check things;
- what was measured and learned;
- the open TODOs.

The detailed log of every ticket is in `opt/PLAN.md`; `opt/THEORY.md` has older bandwidth and ceiling numbers for inkling. The original task plan is `~/Загрузки/opus_plan.md` (Track A = inkling speedups on `main`, Track B = the `qwen4exp` fork).

## 1. Where things stand

- Branch `qwen4exp`. Everything is committed; the last commit is `5c1b600` (B8). `Archive.zip` in the repo root is untracked and is not ours: leave it alone.
- **Track A** (inkling on `main`) is closed: A1, A3 and A4 were accepted; A2 and A5 were rejected with measurements (see PLAN.md).
- **Track B** has B0–B8 done:

  | Ticket | Commit | Content |
  |---|---|---|
  | B0 | c0b1e37 | oracle / fixtures |
  | B1 | d4e0947 | 512 experts / 16 used limits |
  | B2 | 108c652 | loader |
  | B3 | 399255a | hyper-connections |
  | B4 | eba2a28 | GDN + MoE |
  | B5 | 77b718e | QSA |
  | B6 | 00cb73f | PLE |
  | B7 | fa38296 | real checkpoint + SSD expert streaming + XMX prefill + `--chat` |
  | B8 | 5c1b600 | native MTP speculative decoding + merged HC down/inject + `--kbench` |

- The real model runs **coherently and exactly**:
  - Next-token logits match llama.cpp: KL 1e-4 on a 29-token prompt; top-1 agrees on all 13 cuts of an 826-token prompt (KL ranges from 2e-6 up to 0.023).
  - A 32K needle-retrieval test passes (35,435 tokens, exact answer).
  - Multi-turn coding chat works.
  - MTP speculative decoding reaches 10.7–14.4 tok/s on coding vs 6.0–7.6 plain, with byte-identical output.

## 2. Files and paths

| What | Where |
|---|---|
| Trunk GGUF (2 shards, Q2_0 experts) | `~/models/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf` (pass shard 1; shard 2 is found automatically) |
| MTP sidecar (used) | `~/models/Qwen3.8-Flash-Next-MTP-shared-Q4_K_M-GGUF/MTP/mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf` |
| MTP Q8_0 (downloaded, unused) | `~/models/Qwen3.8-Flash-Next-MTP-Q8_0-GGUF/` |
| llama.cpp reference build | `/tmp/llama.cpp-qwen4exp/build/bin` (commit 2d48484); gguf-py in `/tmp/llama.cpp-qwen4exp/gguf-py` |
| Reference tools | `/tmp/ref_logits_q4 MODEL 0 OUT.f32 [n_ubatch] < ids` (last-token logits), `/tmp/ref_dump MODEL OUTDIR n_ubatch PREFIX... < ids` (intermediate tensors); sources in `tools/ref_logits.cpp`, `tools/ref_dump.cpp` |
| Micro test fixtures | `/tmp/mq/` (micro GGUFs, `p64.ids`, `p4096.ids`, refs `ref_realqsa-Q4_K_M_p64.f32`, `ref_stable_p{64,4096}.f32`) |
| Real-model test files | `/tmp/rq/` (`p1.ids` 29-token code prompt + `ref_p1.f32`, `p2*.ids` + `r2_*.f32`, `chat_coding.txt`, `chat_prose.txt`, `needle4k.txt`, `needle32k.txt`) |
| Comparison scripts | `tools/cmp_logits.py REF OURS`, `tools/cmp_dump.py REFDIR OURSDIR [regex]`, `tools/qwen4_f64_ref.py` (float64 forward of the micro model) |

`/tmp` files survive only until reboot. Regenerate refs with the tools above if needed.

## 3. Build and run

- Building needs `nix-shell shell.nix` (glslc + libvulkan). Running also needs it, for libvulkan.
- Shader SPIR-V is cached by content hash in `target/spv-cache`.
- Before declaring anything done:

```sh
nix-shell shell.nix --run 'cargo clippy --release --all-targets -- -D warnings && cargo build --release'
```

Common runs (`M` = trunk shard 1, `T` = MTP sidecar):

```sh
# multi-turn chat with MTP speculation (one user message per line; `-` reads stdin)
./target/release/inkling -m $M --mtp $T --chat /tmp/rq/chat_coding.txt -n 400 -c 4096
# plain greedy generation from token ids, or from text with -p
./target/release/inkling -m $M --ids /tmp/rq/p1.ids -n 48
# last-token logits for comparison against llama.cpp
./target/release/inkling -m $M --ids /tmp/rq/p1.ids --logits /tmp/rq/ours.f32
python3 tools/cmp_logits.py /tmp/rq/ref_p1.f32 /tmp/rq/ours.f32
# long context: raise -c and use big prompt batches (XMX path above 64 tokens)
./target/release/inkling -m $M --chat /tmp/rq/needle32k.txt -c 36864 --ubatch 2048 -n 120
# per-kernel GPU profile of the generation phase / isolated decode matvec bandwidth
./target/release/inkling -m $M --ids /tmp/rq/p1.ids -n 24 --profile
./target/release/inkling -m $M --kbench
# speculative-decoding exactness self-test (needs no MTP; corrupts drafts on purpose)
./target/release/inkling -m $M --ids /tmp/rq/p1.ids -n 48 --spec-selftest 3
```

Other `qwen4exp` CLI options (`src/qwen4/cli.rs` header lists all of them):

| Option | Effect |
|---|---|
| `--moe-cache MiB` | Expert cache size. Default: fill 22 GiB of total GPU memory while keeping ≥ 2 GiB MemAvailable. |
| `--no-direct` | Turn off O_DIRECT. |
| `--q8-bf16` | Store BF16 matrices as Q8_0. |
| `--draft N` | MTP draft ceiling, default 6, adaptive. |
| `--draft-full-head` | Draft with the target LM head instead of the Q4_K copy. |
| `--think` | Let the model think in chat. |
| `--dump DIR` / `--dump-only L` | Write intermediate tensors under llama.cpp's names. |
| `--ids-out FILE` | Write the prompt token ids. |
| `--load-only` | Load, report memory, exit. |

## 4. Architecture of the `qwen4exp` path

Code layout:

| File | Content |
|---|---|
| `src/qwen4/model.rs` | GGUF metadata, shard opening, tensor map, upload |
| `src/qwen4/engine.rs` | Forward pass |
| `src/qwen4/experts.rs` | SSD expert cache |
| `src/qwen4/cli.rs` | CLI, chat, `decode()` loop with MTP, spec self-test |
| `shaders/q4x.comp` | Element-wise ops |
| `shaders/qsa.comp` | QSA |
| `shaders/gdn_recur.comp` | GDN recurrence |

The inkling path is untouched; `main.rs` dispatches on `general.architecture`.

- **Weights.**
  - Dense weights sit on the GPU (about 4.7 GiB). Types without a GPU kernel (Q3_K, Q5_K, IQ4_XS, Q4_0, IQ4_NL) are requantized to Q8_0 at load.
  - Row-stacked pairs (attn_k/v, shared-expert gate/up, ssm beta/alpha, indexer q/k, HC down+inject) are a `Stacked`: one matrix if both parts end up the same type, else two.
  - The token embedding and the 28.8 GB PLE table stay in the mmap. The PLE region is set `MADV_RANDOM`.
- **Routed experts (32.4 GiB, Q2_0)** stream from the SSD into a slot cache (`ExpertCache`):
  - io_uring + O_DIRECT through `model::UringReader`, LRU eviction, 1 GiB segments.
  - A segment is released when MemAvailable < 1.5 GiB.
  - Per MoE layer the engine syncs, reads the routing, `ensure()`s the experts, then the MoE kernels read a slot table (`SLOT` path).
  - Next-layer prefetch: run layer L+1's router on layer L's FFN input and read those experts without waiting. This covers decode and verification batches; about 55–60% of prefetches get used.
- **Batches above 64 tokens** (prompts) use XMX kernels with f16 activations:
  - `mm_dense_*` for dense matrices;
  - expert-grouped `moe_route` → `moe_gu_xmx_silu_*` → `moe_down_xmx_*` → `q4x_moe_sum` for experts.
- **Batches of 64 tokens or fewer** use the DP4A int8 kernels. Per-token results are bit-identical between 1 token and n tokens; MTP relies on this.
- **MTP (B8).**
  - The MTP block is `layers[n_layer]` plus `MtpHead`.
  - Every committed token is ingested into the MTP KV.
  - `draft()` chains drafts on the MTP residual; `verify()` runs pending + drafts with per-token recurrent-state snapshots; `commit(k)` restores snapshot k-1.
  - `cli::decode()` drives it with an adaptive draft length.

## 5. What we learned (read before changing things)

1. **The micro test model cannot gate KL against llama.cpp.**
   - Its random weights amplify activation-quantization noise, and some `ssm_a` are positive, so the GDN state explodes after about 170 tokens.
   - For long-context micro tests use `/tmp/mq/micro-stable-Q4_K_M.gguf` (`ssm_a := -|a|`).
   - Use the micro model for exactness against float64 and chunk-size invariance. Use the real model for KL.
2. **QSA top-k tie order matters.** Scores tie, often at 0 after the ReLU. `qsa_select` replays libstdc++ `std::partial_sort` exactly; verified 0 mismatches over 2045 tokens.
3. **Text M-RoPE in llama.cpp equals NEOX rope** on the first n_rot dims.
4. **Real-model KL vs llama is quantization noise.**
   - Top-1 always agrees, but KL varies by position (up to about 0.02).
   - Changing activation precision (int8 / f16 / f32 for BF16 matrices) moves the outliers around rather than fixing them. Don't chase it without an exact reference.
5. **Decode speed is not limited by kernel bandwidth.**
   - `--kbench` shows the mvq kernels at 85–104 GB/s in isolation; launch-shape sweeps give at most 5%, so don't retune them.
   - In real decode the same kernels run 1.5–3× slower. Causes: GPU idle gaps from the per-MoE-layer CPU sync (an idle gap halves following-kernel bandwidth in `--kbench` experiments) and about 2000 small dispatches per token (≥ 10 µs each).
   - GPU clock stays at 1.8–2.25 GHz during decode (`/sys/class/drm/card1/gt_act_freq_mhz`).
   - Fewer dispatches and syncs are the lever. Merging HC down+inject gave about +9%.
6. **MTP pays off hugely on code**: 85–99% draft acceptance, 5+ tokens per step, 1.8–1.9×. On prose it is 1.33× with the adaptive draft length; a fixed long draft is slower than plain there.
7. **Memory.**
   - With MTP, the GPU holds about 22 GiB: 4.7 dense + 1.6 MTP + 0.36 draft head + KV/activations + about 14.6 expert cache. RSS is about 3.3 GiB.
   - That exceeds the plan's 22.5/23.5 GiB caps. The user asked for the 22 GiB default.
   - At 35K context with 2048-token batches, activations add about 1 GiB.
8. Prompt speed: 35K tokens in 673 s (52.6 tok/s), dominated by streaming nearly every expert once per 2048-token chunk.
9. Inkling Plan blacklist (still respected): no OpenCL/NPU, no small-kernel fusion *as a general approach*, no target LM-head requant, no XMX `NTH=256/sg16 acc[2][4]`. New XMX shaders must show 0:0 spills. The HC merge is a matvec row-stack, not kernel fusion; the Q4_K head is draft-only.

## 6. Open TODOs (priority order)

1. **Fewer per-token syncs in decode.**
   - Today each MoE layer does submit + wait + CPU expert lookup: 48 per token, plus 1 for PLE and 1 at the end.
   - Idea: keep a GPU-resident expert→slot table for all layers so the GPU can proceed when every routed expert is cached (about 93–96% of layers). Only sync on a miss, e.g. GPU writes a miss flag and the CPU polls, or a two-pass "optimistic" submit.
   - Biggest remaining decode lever (est. 1.3–1.8×).
2. **Fewer dispatches per token** (about 2000 now). Candidates that keep bit-exactness:
   - stack gdn qkv+z (both Q8_0 after requant) with stride-aware consumers;
   - drop the separate `quant` when the producer can write the int8 blob;
   - run the router `mv_f32` + `route` for current and spec layers in one dispatch.
3. **Learned look-ahead expert prefetcher** (B8 optional item 3).
   - Prefetch use is only 55–60% with the router-on-current-input guess. Strata-HotRod reports 85–88% with a small learned predictor.
   - Needs routing traces: log `uniq` per layer per token from `ffn()`.
4. **Memory budget mode:** a `--mem SIZE` that sizes the cache so GPU + RSS ≤ SIZE (plan cap 22.5–23.5 GiB). Currently only `--moe-cache` caps it.
5. **Lossy `stream_standin` speed tier** (B7 item, not done): skip or substitute missing experts. Off by default, must be labelled lossy.
6. **Prompt speed**: about 52 tok/s at 35K. Experts are re-read per 2048-token chunk. Larger batches (4096) or expert-major scheduling across chunks would cut SSD traffic; activations grow about 0.6 GB per 1K batch tokens.
7. **`--kv tq4` for head_dim 256** (B5 leftover): KV is f16 now, about 0.8 GB at 32K for 12 + 1 QSA layers.
8. **`gdn_chunk_xmx`** (B4 leftover): a chunked WY form of the GDN prefill. The recurrence is sequential per head today.
9. Optional decode lever: the LM head is 675 MB of Q8_0 per verify step. A hot-vocab head is not allowed for the target (blacklist), only for drafts.
10. Housekeeping:
    - `--spec-selftest` and `--kbench` are development aids; keep them, they are the regression checks for MTP exactness and kernel bandwidth.
    - Re-run the `cmp_logits` p1 check after any numerics change; expect KL ≈ 1e-4.

## 7. Regression checklist after a change

1. Clippy + build (above).
2. Micro, streaming vs resident logits must be **byte-identical**: `--moe-cache 1` vs default on `/tmp/mq/micro-qwen4exp-realqsa-Q4_K_M.gguf --ids /tmp/mq/p64.ids --ubatch 8`.
3. Micro and real `--spec-selftest 3`: `tokens IDENTICAL, max |logit diff| 0`.
4. Real p1 logits vs `/tmp/rq/ref_p1.f32`: KL ≈ 1e-4, top-10 10/10.
5. `chat_coding.txt` with `--draft 0` vs default `--draft`: the stdout files must be identical (`cmp`). Compare tok/s in the `[turn ...]` stderr lines.
6. For streaming or memory changes: the 32K needle (`needle32k.txt`, `-c 36864 --ubatch 2048`) must answer `purple-elephant-42`. Watch MemAvailable in the turn summary.
