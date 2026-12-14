# Inkling and Qwen on Arc 140T: issues and next experiments

Static review of `7f50879`. Measurements below come from existing logs. None of the proposed changes has a measured speedup here.

## Correctness before speed

### Inkling prompt reuse

[InklingSession::eval_prompt](../src/server.rs#L350) can reuse the wrong state in two ways:

- **Multiple checkpoints.** The lookup compares the request to `cell_toks`, then checks only the length of each saved prompt. With `--cache-slots 2`, send unrelated prompt A of length 100, prompt B of length 120, then the first 100 tokens of B. The live cells match B, but the only eligible checkpoint by length is A. The exact-length branch can return A's logits. Require `req.starts_with(&c.toks)` and invalidate checkpoints when a divergent write replaces any part of their full-attention prefix. Matching token IDs alone cannot establish the history that produced a KV row.
- **Rejected drafts, including with the default single slot.** [Verification](../src/generate.rs#L305) writes every row into the [16-position convolution ring](../shaders/attn_prep.comp#L77), then rewinds the logical position. For example, verifying positions 112–119 and committing only 112 leaves `pos = 113`. Rolling back to 100 looks safe by the current 13-token limit, but slots for history 97–99 now contain 113–115. Track the furthest position written, including rejected rows, and bound rollback from there. Reset that bound on a valid restore or fresh prefill.

Compare each follow-up's first logits and greedy continuation against a cold run. Include a request that stops mid-verification and one that diverges and then returns to the original suffix.

### Server output and GPU lifetime

- [Qwen chat](../src/server.rs#L1080) calls [lossy per-token decoding](../src/tokenizer.rs#L239) before buffering bytes. A character split across two BPE tokens becomes replacement characters. Feed `decode_bytes` to the buffer. Check streamed and non-streamed content and reasoning, plus the [CLI](../src/qwen4/cli.rs#L455).
- [`/apply-template`](../src/server.rs#L1451) serializes `(prompt, think)` as an array. Return just the string expected by [template_parity.py](../tools/template_parity.py#L73).
- [Qwen commit](../src/qwen4/engine.rs#L2268) submits without a fence. [Drop](../src/qwen4/engine.rs#L2501) frees pending command buffers without ensuring completion. The final [speculative self-test iteration](../src/qwen4/cli.rs#L670) can exit without another sync. Drain outstanding submissions before teardown, not on every commit. Check with Vulkan validation against [VUID 00047](https://docs.vulkan.org/refpages/latest/refpages/source/vkFreeCommandBuffers.html).
- [Streamed expert pruning](../src/qwen4/engine.rs#L1211) replaces dropped IDs with the best ID at zero weight. If an expert gets over 64 entries in the grouped DP4A path, [routing](../shaders/moe_route.comp#L41) emits multiple tiles, but [gate/up](../shaders/moe_gu_mm.comp#L36) and [down](../shaders/moe_down_mm.comp#L30) ignore their offsets. Workgroups then write the same outputs. Respect each tile's 64-entry slice. Check 64 and 65 entries, including repeated IDs from `--route-tail-skip`.
- [N-gram reads](../src/model.rs#L1273) and [expert reads](../src/model.rs#L1860) clear the submission count even after a short submission. [io_uring_enter](https://man7.org/linux/man-pages/man2/io_uring_enter.2.html#RETURN_VALUE) returns the count consumed. Retain the remainder or the reader can wait for completions that will never arrive. Exercise a short submission followed by an interrupt and verify every requested row completes exactly once.

## Experiments, in order

### 1. Establish a target-only Qwen baseline

[`--draft 0`](../src/qwen4/cli.rs#L190) disables proposals but does not disable embedded MTP. [Loading](../src/qwen4/model.rs#L712) still creates the extra layer and normally a Q4_K draft head. [Forward](../src/qwen4/engine.rs#L2489) still runs MTP ingestion on plain prompt and decode chunks, without projecting draft logits. The [weight inventory](qwen4-iq2s/THEORY.md#L16) puts the difference at **737.1 MiB** before extra KV and scratch. The [six-token profile](ACCELERATION.md#L25) recorded 66 QSA attention calls, consistent with 10 target layers plus one MTP layer per token.

Skip loading and maintaining inactive drafters. Compare plain token IDs, peak memory, prompt throughput and decode time. Expect 60 target QSA calls for six single-token forwards. Recompute the speculative advantage against this control.

### 2. Reduce prompt cost

- **Qwen chat.** [Q4Session](../src/server.rs#L479) reuses the entire current sequence or starts over. Try one prompt-end checkpoint for regenerations and follow-ups that omit prior reasoning. The [state copy](../src/qwen4/engine.rs#L1741) already handles recurrence and n-gram history. Also preserve `mtp_hprev`, relevant draft KV, logits and the exact prefix. Compare cold and cached time to first token, cached-token count and output. The [8,633-token cold run](qwen4-iq2s/PLAN.md#L137) took 55.32 s to first token; that is a cost reference, not a projected saving.
- **Batch size.** Sweep Qwen `--ubatch` 512, 1024, 2048 and 4096 on a fixed long prompt. With 8 of 256 experts active, mean entries per expert rise from 16 to 128 against 64-entry tiles. Track peak memory and whether streaming starts. [Inkling IQ1_S](PLAN.md#L133) benefited from 256 to 1024, but that does not predict Qwen or NVFP4 results.
- **Inkling.** [Prefill](../src/engine.rs#L2166) runs a vocabulary projection on every chunk but returns only the last prediction. Skip intermediate projections while preserving the final normalized feature tap. The [IQ1_S Q6_K head](THEORY.md#L33) alone is 379.9 MB per pass.
- **Both DFlash2 paths.** [Inkling](../src/dflash.rs#L743) and [Qwen](../src/qwen4/dflash.rs#L618) still use DP4A matvecs for the retained prompt window. Compare XMX for large `fc` and KV projections only. Measure injection time, total prefill and draft acceptance. Changing activation precision can change proposals.

### 3. Reduce Qwen decode work

The [local IQ2_S tensor inventory](qwen4-iq2s/THEORY.md#L21) counts 2,107.53 MB of active trunk weights per token before KV traffic. Routed experts account for 314.97 MB (14.9%). Dense projections and the output head deserve separate profiles.

- [MTP](../src/qwen4/engine.rs#L2031) synchronizes before writing embeddings and after projecting logits. The CPU scans up to 248,320 logits and, when deciding whether to chain another draft, may sum their exponentials. Measure host time outside GPU work first. If material, test GPU argmax and confidence reduction, preserving ties and checking decisions near the threshold. [vLLM](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b#small-model-exposed-overhead) groups later MTP steps on NVIDIA. Its CUDA graphs are not a Vulkan benchmark.
- Compare GPU-local scratch and recurrent state against the current [imported host allocations](../src/vk.rs#L396). Keep CPU readback separate. Check whether imported resident pages count in both `vk.allocated()` and `VmRSS` before changing the memory budget. [Mesa](https://gitlab.freedesktop.org/mesa/mesa/-/raw/main/src/intel/vulkan/anv_physical_device.c) exposes different choices by driver; record the active driver.
- Test [GDN convolution plus normalization](../src/qwen4/engine.rs#L1091) as one dispatch, then separately test grouped QSA heads for prefill only. Keep single-token decode at one head as in the [local controls](ACCELERATION.md#L29). [Hazy Research](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles) explains the cost of dependent stages; do not drop synchronization between dependent dispatches.

### 4. Evaluate smaller Inkling weights as a quality tradeoff

[DASLab](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) reports the following results at `xhigh` on AIME25, GPQA-Diamond and LiveCodeBench v6. GPU sizes exclude the BF16 embedding and are not engine memory measurements.

| Build | GPU weights (GB) | Task average relative to base | IQ4_NL down tensors |
|---|---:|---:|---:|
| IQ2_S | 8.05 | 94.3% | 9 |
| Q2_K_XL | 8.86 | 98.0% | 13 |
| IQ3_XXS | 9.68 | 97.7% | 18 |
| IQ3_S | 10.50 | 99.2% | 21 |

All four require **IQ4_NL expert support**. [Inkling expert initialization](../src/model.rs#L2662) calls [mat_plane_sizes](../src/model.rs#L775) directly, which rejects that type. The F16 fallback for dense weights does not apply. Eight of the nine IQ4_NL layers in the [IQ2_S allocation](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/raw/main/tensor-allocation/Inkling-2-Mini-GSQ-RCO-IQ2_S.rco-allocation.txt) run three times per token.

Use the [CPU decoder](../src/model.rs#L402) as the reference for 18-byte blocks of 32 weights. Check packing, shader selection and both DP4A and XMX kernels at K=1152. Compare Q2_K_XL and IQ3_S first for quality. Validate logits against a reference for the same file, then measure KL and long-context retrieval against the current model. No checkpoint was downloaded or loaded for this review.

For each experiment, bracket the candidate with warm controls under fixed power settings, keep peak memory under 24 GiB, and compare greedy output hashes for lossless changes. The [previous Q2_K draft head experiment](qwen4-iq2s/PLAN.md#L103) made a kernel faster but lost acceptance. Use time per emitted token to decide.
