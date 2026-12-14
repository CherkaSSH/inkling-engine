# Inkling and Qwen on Arc 140T

## Local measurements, 2026-12-14

Intel Arc 140T, AC power, balanced profile. One process at a time, 24 GiB watchdog
(DRM resident plus anonymous RSS). An n-gram download shared the SSD. The short
runs below compare settings, not sustained throughput.

| Workload | Control before | Candidate | Control after |
|---|---:|---:|---:|
| Inkling TQ4 prefill, XMX vs split-K (tok/s) | 154.6 | 230.8 | 162.3 |
| Inkling mixed prefill vs split-K TQ4 (tok/s) | 162.3 | 229.9 | 161.9 |
| Qwen IQ2_S decode, December 7 vs original MTP (tok/s) | 20.90 | 23.60 | 22.10 |
| Qwen TQ4 sparse attention, 66 dispatches (ms) | 32.69 | 24.45 | 44.12 |
| Qwen TQ4 prefill, 2,052 tokens (tok/s) | 178.2 | 163.5 | 154.0 |

- Inkling: NVFP4, `--requant-attn`, Q4_K DFlash2, `--mem 18G --ubatch 256`.
  Each prefill processed the same 2,465-token repetition and Python continuation.
  `INKLING_TQ4_XMX=0` selects split-K. All five runs generated the same 12 tokens.
  XMX rounds the unpacked values to F16. On a separate 96-token code prompt, the
  next-token KL vs split-K was 0.000075 with 10/10 top-ten overlap.
- Qwen: `--draft 5 --draft-conf 0.50`, Q8_0 n-grams, F16 KV. Server medians
  over six greedy prompts, 16 tokens each, after warmup. The original and patched
  MTP produced the same six texts. The small difference needs a longer panel.
- The Qwen sparse profile used `--draft 0 --kv tq4 --ubatch 256` and six decode
  steps, comparing the original and updated engines. The new selector fell below
  the profiler's 5.52 ms reporting cutoff, down from 25.60 and 30.57 ms. PLE
  lookup took 28.26 ms including overlapped work. No clear overall prefill win.
  Keep `QWEN_QSA_HEADS=1` for single-token decode. Two heads helped on one
  eight-token TQ4 verification workload at 4K, but hurt at the 2K boundary.
- `--suffix` helped on repeated text. On a 52-token alphabet continuation Qwen
  went from 35.6–36.9 to 53.1 tok/s and Inkling mixed from 28.6–30.7 to 37.6.
  Neither `--draft-auto` nor `--draft-vocab 32768` beat both controls on the
  short general panel. The shortlist needs at least 32 observations before it
  can activate. Leave both options off unless a longer workload benefits.
- The BF16 precision check used all 144 distinct source rows for one fixed
  71-token prompt, not a full-table speed test. Relative to BF16 + F16 KV,
  next-token KL was 0.023521 for Q8_0 + F16, 0.008532 for Q8_0 + TQ4 and
  0.006929 for BF16 + TQ4. All four chose token 5983. One prediction cannot
  establish a quality ranking.

## Long outputs, 2026-12-14 evening

Battery, balanced profile, same watchdog. Three greedy chat prompts (code, B+tree explanation, story),
384 generated tokens each, after warmup. Decode rows give generated tokens over decode time for all three.
The prefill row comes from a separate bracketed run of the same binaries. The control is `7f50879`; the
candidate is the working tree.

| Configuration | Control before | Candidate | Control after |
|---|---:|---:|---:|
| Qwen IQ2_S `--draft 0` | 18.70 | 19.88 | 18.38 |
| Qwen IQ2_S MTP | 23.26 | 24.82 | 22.73 |
| Qwen IQ2_S DFlash2 Q4_K | 21.48 | 22.83 | 21.90 |
| Qwen IQ2_S 513-token prefill | 253.0 | 344.1 | 257.3 |
| Inkling NVFP4 `inkling-mixed` | 16.23 | 16.25 | 16.31 |

- Most of the Qwen gain comes from GPU-local memory. Activations, recurrent state and IQ lookup tables
  no longer live in imported host pages; only logits, the MTP selection and streamed-expert routing stay
  in a small host-cached buffer. Peak memory fell from 12.85 to 11.88 GiB. In a 128-token CLI A/B,
  GPU-local memory alone gave 18.82 tok/s against controls of 18.22 and 18.78, and 289.7 against
  241.3–241.5 tok/s on a 2,001-token prefill. Applying the GDN Q/K L2 norm inside the convolution
  dispatch (batches of 64 tokens or fewer) was within noise on its own; it saves one dispatch per GDN
  layer and stays on. MTP selection now runs on the GPU by default.
- Candidate and control texts matched for all nine Qwen prompt runs. The control emits U+FFFD for
  multibyte characters split across tokens, so those were compared up to the first replacement.
- 16-token panels overstate decode speed. The server counts the first token, which comes from the
  prompt pass, and Inkling slows with position: the CLI gave 15.3–15.8 tok/s at 32 tokens and 14.2–14.5
  at 384, with the GPU at 2,250 MHz throughout.
- Inkling DFlash2 is not reproducible at temperature 0 over long outputs, in either binary. Two runs
  of the candidate differed on two of three prompts. The plain-step fallback in `DFlash::record` compares
  wall-clock rates, so the verification batch shapes vary between runs, and batched verification is not
  bitwise equal to single-token decode.

### DASLab Inkling GSQ weights

| Build | Peak (GiB) | Plain (tok/s) | + DFlash2 Q4_K, `--kv mixed --suffix` (tok/s) | KL vs llama.cpp CPU | KL vs NVFP4 |
|---|---:|---:|---:|---:|---:|
| NVFP4 | 17.10 | 13.89 | 16.25–16.66 | — | — |
| Q2_K_XL | 9.37 / 9.81 | 16.00 | 18.88 | 0.000002, top-10 8/10 | 0.000003, top-10 7/10 |
| IQ3_S | 10.98 / 11.17 | 14.71 | 18.31 | 0.000000, top-10 10/10 | 0.000001, top-10 8/10 |

KL values come from one 46-token code prompt. Both builds retrieved the needle at 1,938 tokens, and
`--stream 4096` produced byte-identical logits to resident weights. Either build beats NVFP4 + DFlash2
while using 6–8 GiB less memory.

### Full BF16 n-gram table

`--ple Qwen4-35B-A3B-ngram-BF16.gguf` on the MTP preset, 16-token panel: 21.93 tok/s against
21.98 for Q8_0 (58.1% vs 61.7% acceptance). With `--kv tq4` it reached 21.02 against 22.26 for Q8_0 + TQ4.
Every variant retrieved a 3,166-token needle. Next-token KL against BF16 + F16 on four prompts:
Q8_0 + F16 0.000002–0.0246, Q8_0 + TQ4 0.000002–0.0506, BF16 + TQ4 0.000001–0.0276. All twelve chose
the reference token. BF16 doesn't make up for TQ4 and isn't faster, so Q8_0 stays the default.

## Research and original hypotheses, 2026-12-13

The engine descriptions below refer to the baseline before these experiments.
See [the current flags](../README.md#drafting-and-long-prompts) and [presets](../presets.toml).

1. **Both models, long prompts: skip obsolete DFlash2 projections.** [Inco's Splash](https://inco.ai/blog/splash/) computes draft state only for generation and retained prefix snapshots. Both installed DFlash2 configs have five sliding layers and a 2,048-token window. [Draft attention](../shaders/dspark_attn.comp#L63) reads only that tail. [Inkling](../src/dflash.rs#L730) and [Qwen](../src/qwen4/dflash.rs#L614) project target features per token. For a cold 32,768-token prompt in 1,024-token chunks with only an end snapshot, 30 of 32 draft injections are unnecessary. This saves draft work, not 94% of total prefill. Keep the target forward pass, absolute positions, boundary chunks and the window before **each** retained checkpoint. Don't apply this to recurrent state or MTP. Check draft IDs and cached rewinds, not just verified text.
2. **Qwen IQ2_S decode: try the updated embedded MTP.** [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B) changed only the draft weights on December 7. The local download metadata records `69d0b85a…`, the old IQ2_S hash in [DASLab's manifest](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/main/mtp-patch/mtp-patch-20261207.json). This identifies the download, not a fresh hash of the current file. The [486.8 MB patch](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF#speculative-decoding) writes in place; use a separate copy and keep the original as control. [A paired RTX 4090 test](https://github.com/adeism/qwen4-35b-a3b-rtx4090-audit/blob/main/MTP-AND-BASALT-2026-12-08.md) saw 6.1% more decode throughput on UD-Q4_K_XL with a Q8 sidecar. Different GPU, quant and drafter. Compare at the [current preset](../presets.toml#L52) first, then retune length and confidence. [Seppia's cutoff](https://github.com/sfumato-ai/seppia/pull/61) is cumulative; [ours](../src/qwen4/engine.rs#L2033) is per token.
3. **Inkling long context: keep sliding windows F16, compress only global KV.** See the budget below. This tests whether preserving fast prefill on 40 of 48 visits is worth the extra fixed memory. For long speculative decode, separately test sharing global KV tiles across verification rows as [Gufo does](https://github.com/gufo-org/gufo/blob/main/docs/internal/models/inkling-2-mini/README.md#speculative-decoding). Our [split-K shader](../shaders/attn.comp#L31) already shares each row among three query heads, but not across tokens. Preserve each query's causal limit, split boundaries and summation order.
4. **Qwen long prefill: overlap n-gram reads.** [NInfer's single-request A/B](https://github.com/ashalliants/ninfer-3090/pull/751) cut a 99K prefill from 65.4–66.2 to 61.4 seconds on a V100 host. Here [forward_out](../src/qwen4/engine.rs#L2230) gathers the current chunk before dispatch. Measure `ple_s` separately from GPU time. If material, deduplicate identical rows in a chunk and read the next known prompt chunk into a second buffer during the current forward. Preserve EOS boundaries and the previous two tokens. Don't assume the next generated token is known.

## BF16 n-grams and 4-bit KV are independent

[DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF#token-embedding-and-n-gram-table) supplies both tables as shard 2. BF16 preserves the checkpoint; the authors didn't benchmark Q8_0. [Unsloth](https://unsloth.ai/docs/models/qwen4.md#engram-table-swaps) measured the same mean KL divergence (0.0352) for both on UD-Q4_K_XL, **not** GSQ IQ2_S. A [community Vulkan comparison](https://www.reddit.com/r/LocalLLaMA/comments/1yfkco4/qwen_4_35b_comparing_q4_q8_and_bf16_ngram/) found overlapping decode ranges on two discrete GPUs. Neither establishes an Arc speedup or shows that BF16 compensates for KV quantization.

| Qwen4 table | Disk (decimal GB) | Bytes per 128-value row | Useful bytes per token (16 rows) |
|---|---:|---:|---:|
| Q8_0, installed GSQ shard | 21.76 | 136 | 2,176 |
| BF16 | 40.96 | 256 | 4,096 |

[PLE](../src/qwen4/model.rs#L790) reads scattered rows and [converts them to floats](../src/model.rs#L229). [DirectGather](../src/model.rs#L1225) already batches reads via io_uring but rounds **each** direct read to 4 KiB boundaries. Sixteen one-page reads request 64 KiB in either format; straddling rows cost an extra page. BF16 avoids Q8 scale multiplication, not the random reads. `--q8-bf16` changes GPU matrix storage, not this table. Keep Q8_0 as control and use the original BF16 file, not an upcast, if comparing fidelity.

### Cache allocation at 65,536 tokens

Derived from [Inkling allocation](../src/engine.rs#L654), [visit counts](THEORY.md#L26), [Qwen allocation](../src/qwen4/engine.rs#L444) and [Qwen's config](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json). These are cache buffers only, not process peaks or bandwidth measurements.

| Configuration | F16 (MiB) | `--kv tq4` (MiB) | Proposed global-only TQ4 (MiB) |
|---|---:|---:|---:|
| Inkling, `--ubatch 512` | 2,288 | 607.75 | 784 |
| Qwen4, 10 QSA layers including indexer storage | 1,480 | 540 | — |
| Qwen4 with one extra MTP QSA layer | 1,628 | 594 | — |

Inkling stores 256 or 68 bytes per head per K or V. The 40 sliding slots each reserve 1,024 + 512 positions. Only F16 uses [XMX attention for large batches](../src/engine.rs#L1394); TQ4 already decodes inside attention. [vLLM](https://docs.vllm.ai/en/stable/api/vllm/config/cache/#vllm.config.cache.CacheConfig.kv_cache_dtype_skip_layers) supports excluding sliding layers. Mixed storage here would require per-slot sizing, shader selection and checkpoint accounting. It isn't a current flag. [BitDecoding](https://arxiv.org/abs/2503.18773) motivates tiled low-bit attention, but CUDA speedups don't predict Intel XMX performance.

Qwen stores 512 or 136 bytes per head per K or V, plus 256 raw and 64 amortized pooled indexer bytes per position per layer. The published pooling ratio is **4**, not the 16 assumed in the old [sizing note](qwen4-iq2s/THEORY.md#L48). K/V alone shrinks 3.76×; with indexers it's 2.74×. The [existing TQ4 retrieval check](PLAN.md#L511) was on Flash-Next, not evidence that IQ2_S matches F16.

### Vulkan kernels to compare

- **Inkling:** [Intel's Vulkan prefill change](https://github.com/ggml-org/llama.cpp/pull/29357) took Qwen3.6-35B-A3B from 248 to 394 prompt tokens/s at 8K on Windows Arc 140T. That's a different model and kernel, not a TQ4 result. For all-TQ4 prefill here, unpack each 64-position K/V tile into the [existing XMX shader's shared storage](../shaders/attn_prefill_f16.comp) once per 32 queries. Keep the rotated basis through attention and undo the rotation before gating. Test rounding error from F16 staging. Intel's [quantized Xe decode](https://github.com/ggml-org/llama.cpp/pull/30641) uses Q4_0/Q8_0, not this nonlinear codebook.
- **Qwen:** eight query heads share each KV head, but [the shader](../shaders/qsa.comp#L296) unpacks the same selected rows separately. Test sharing unpacked tiles across two or four heads before trying all eight, watching register spills and occupancy. [vLLM's grouped TurboQuant experiment](https://github.com/vllm-project/vllm/pull/68834) reports 12.27 to 8.94 ms per output token on Qwen3-8B at 16K, one H200 request. It also changed dot products and rotation, so that is not a measurement of sharing alone.

## Other experiments worth isolating

- **Qwen sparse selection:** [qsa.comp](../shaders/qsa.comp#L225) runs a single-thread heap, writes a dense mask, then scans positions per head. It already skips unselected K/V loads. Compare [Vulkan radix selection](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/vulkan-shaders/topk_radix_select.comp) and [vLLM's compact indices](https://github.com/vllm-project/vllm/blob/main/vllm/models/qwen4_exp/nvidia/ops/qsa.py). Keep the existing heap for ambiguous cutoff ties, the incomplete block, and ascending positions within each original subgroup. Check 2,048–2,052 tokens and batched verification. Scoring pooled keys still scales with context.
- **Both draft heads:** [FR-Spec](https://arxiv.org/abs/2502.14856) and [NanoSpec](https://arxiv.org/abs/2605.26444) suggest a frequency-ranked shortlist augmented with recent prompt and output IDs. Remap to real IDs before selection. Keep full target verification. [Inkling's first-32K-ID trial](PLAN.md#L264) collapsed prose from 3.16 to 1.12 tokens per step; [Qwen's Q2_K draft head](qwen4-iq2s/PLAN.md#L105) saved kernel time but lost acceptance. A smaller vocabulary also changes MTP softmax confidence. Judge by emitted tokens per second, not draft time alone.
- **Inkling edits and copies:** [Gufo](https://github.com/gufo-org/gufo/blob/main/docs/internal/models/inkling-2-mini/BENCHMARKS.md#dflash2) checks for prompt copies before neural drafting and extends periodic matches past the history boundary. [Our proposer](../src/suffix.rs#L59) stops at that boundary, and [Inkling](../src/generate.rs#L10) chooses one drafter. [Qwen already tries lookup first](../src/server.rs#L579). Keep DFlash2 state current on copied spans. [Local NVFP4 DFlash2](PLAN.md#L213) already beat plain decode by 1.92× on code edits but only 1.10× on prose. Compare against DFlash2, not just plain. Keep all three [fixed-loop passes](https://huggingface.co/thinkingmachines/Inkling-2-Mini#3-model-properties).

## How to decide

Bracket each candidate with the same warm control, fixed power state and resident weights. Separate code edits, new code, prose and long retrieval. Track time to first token, prefill and decode rates, tokens per step, and peak unified memory. For precision, cross Q8_0/BF16 n-grams with F16/TQ4 KV at fixed weights and draft settings; measure KL, top-token agreement and retrieval. For scheduling changes compare greedy hashes, accepted prefixes and cached continuation against the unchanged binary. The earlier IQ2_S strict speculative self-test reported identical tokens but nonzero logit error even on the control; don't describe token agreement as bitwise logit equivalence.
