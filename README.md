# inkling

A from-scratch inference engine for **Muse Glimmer 1.5 30B**, **Inkling 2 Mini**, **Qwen** and **Mistral 5 Nano** specialised for one machine:
Intel Core Ultra 7 255H with the Arc 140T iGPU (Xe-LPG+, Vulkan via Mesa ANV), 32 GB LPDDR5X, NixOS.
Everything runs on the iGPU through Vulkan compute; the CPU only tokenizes, looks up embeddings and samples.

## Build and run

```sh
nix-shell                      # shader compiler and Vulkan loader
cargo build --release
export PATH="$PWD/target/release:$PATH"
inkling --presets
inkling -P glimmer --effort low -p 'Explain the Monty Hall problem.'
inkling -P inkling -p "Explain the Monty Hall problem."
inkling -P inkling-mixed -c 65536 -i
inkling -P qwen-iq2s --draft-auto --draft-vocab 32768 --serve 8080
inkling -P inkling-fast --bench --pp 512 --tg 64
```

### Downloads

`-P NAME` fetches missing files for the selected preset under `~/models` before loading. Use
`inkling --download NAME` to fetch without starting Vulkan. Examples: `glimmer`, `glimmer-vision`,
`qwen`, `qwen-iq2s`, `flash`, `nano` and `nano-mtp`. Shards and sidecars follow the effective
flags, so `inkling --download glimmer --draft 0` fetches only the 15.69 GB target.
Downloads use `curl`, resume from `.part` files and check SHA-256 before renaming.
Set `INKLING_OFFLINE=1` to forbid network access. Direct `-m PATH` loads local files only.

### Muse Glimmer 1.5 30B

Use [Meta's INT4 Q4_K GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF).
`glimmer` adds the matching 1.88 GB DFlash-2 drafter and tries prompt copies first.
`glimmer-arc` uses the same weights with `--int8 --draft-tree` on the Arc 140T.
`glimmer-plain` loads only the target. `glimmer-fast` adds adaptive draft lengths,
four-token lookup and lossy INT4 global KV. `glimmer-vision` adds the 1.66 GB projector.

```sh
inkling -P glimmer -i
inkling -P glimmer-arc --temp 0 -i
inkling -P glimmer-fast -c 65536 --serve 8080
inkling -P glimmer-vision --image page.png -p 'Transcribe this page.'
inkling -P glimmer-plain --bench --pp 128 --tg 32
```

- `--effort low|medium|high|xhigh` defaults to `xhigh`. Sampling defaults to temperature 1,
  top-p 0.95 and top-k 64. Use `--temp 0` for greedy decoding. Chat supports tools and
  separates `reasoning_content` from the reply. Images are PNG or JPEG, via `--image`
  or base64 data URLs in chat requests. Video input is not supported.
- Interactive chat (`-i` or `--chat -`) streams Glimmer's reasoning to stderr between
  `<think>` tags. Only the answer goes to stdout and into the next turn's history.
- `--draft 0..15` controls proposals per target pass. Zero skips the drafter and lookup.
  `--suffix`, `--ngram` and `--draft-auto` can be used separately. Only the target samples output tokens.
- `--int8` uses Meta's group-256 INT4 weights with group-256 INT8 activations on Intel
  Arc and Mesa ANV. This is lossy: the default uses FP16 activations for large prompt
  batches and smaller INT8 groups for decoding. Use `-P glimmer` for the original precision.
- `--draft-tree` lets DFlash-2 try a second continuation when two predictions are close.
  Both paths share the same `--draft` budget. The target still chooses every output token.
  To try a linear draft with a confidence cutoff instead, use `-P glimmer --draft-conf 0.45`.
  The cutoff applies to the top 16 candidates after the first proposal.
- `--kv f16` is the default. `--kv mixed` packs the 13 global layers into four bits per
  value plus a scale and offset per 32 values. The 39 local layers retain 2048-token FP16 windows.
  The server can rewind up to 2048 tokens on a branch without copying KV. `--cache-slots 0`
  disables rewinds. As with other models, the context must fit available memory.
- The Vulkan path combines Q/K/V and attention gate projections, fuses residual updates with
  RMSNorm, and uses all 16 queries sharing a KV head in each XMX attention tile, even in decode.

### Inkling 2 Mini

Options: `--temp/--top-k/--top-p/--min-p/--seed`, `--effort 0..0.99` (thinking effort line of the chat
template), `--raw` (prompt fed verbatim, special tokens parsed), `--ubatch N` (prompt tokens per pass),
`--logits FILE` (dump next-token logits), `--tokens` (print token ids), `--dspark [PATH]` / `--draft-n N`
(speculative decoding with the DSpark drafter, see below).

`-P inkling-q2-k-xl` and `-P inkling-iq3-s` use the [DASLab mixed-precision weights](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)
in `~/models/Inkling-2-Mini-GSQ-RCO-GGUF/`, including IQ4_NL down projections. These are lossy alternatives to NVFP4.
Both presets add DFlash2 Q4_K, prompt lookup and `--kv mixed`. Over 384-token replies they ran at 18.9 (Q2_K_XL)
and 18.3 tok/s (IQ3_S) against 16.3 for `inkling-mixed`, with 9.8 and 11.2 GiB peak instead of 17.0
([measurements](opt/ACCELERATION.md#daslab-inkling-gsq-weights)).

Other supported types include Q4_K, Q6_K, Q8_0, Q5_0, Q2_0 and IQ1_S. Tested files:
`lmstudio-community/Inkling-2-Mini-Q4_K_M.gguf` (16.0 GiB on GPU) and `AtomicChat/Inkling-2-Mini-AD-IQ1_S.gguf`
(6.2 GiB on GPU).

### Mistral 5 Nano Preview

Use a `nemochonk` GGUF. The `nano` presets expect the 23.9 GB
[AtomicChat IQ1_S](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-GGUF)
under `~/models/NemoChonk-Nano-95B-A7B-GGUF/`, preserving the download's subdirectory.
The [model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) covers licensing and sampling.

```sh
hf download AtomicChat/NemoChonk-Nano-95B-A7B-GGUF --include '*IQ1_S/*.gguf' --local-dir ~/models/NemoChonk-Nano-95B-A7B-GGUF
inkling -P nano --effort low -p 'Explain why the sky is blue.' -n 256
inkling -P nano-plain --bench --pp 128 --tg 32
inkling -P nano --serve 8080 --mem 20G
inkling -m model.gguf --mmproj mmproj-BF16.gguf --image page.png -p 'Transcribe this page.'
```

- `nano` tries prompt lookup. `nano-plain` disables drafting. `nano-fast` also requantizes Q8_0/Q6_K attention projections to Q4_K and uses TQ4 KV. Both changes are lossy.
- The [ggml-org builds](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF) include an MTP layer. For a target without it, pass a matching [sidecar](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) with `--mtp FILE`. `--draft 0` skips it. Otherwise `--draft N` allows up to seven proposals, three by default. `--draft-conf`, `--draft-vocab`, `--draft-auto` and `--suffix` can reduce drafting work. The target samples every emitted token.
- The loader keeps expert layers resident when they fit and streams the rest through an SSD cache. `--stream MiB` explicitly streams all routed experts. The cache must fit one complete expert layer. `--no-stream` fails if the model won't fit. SSD misses can dominate generation on 32 GB machines.
- `--effort low|high|max` defaults to `high`. The server accepts `reasoning_effort`, tool calls and `response_format` in the prompt. A requested schema guides the model, it does not constrain decoding. `--raw` and raw completions never insert a BOS. Use `--tokens` to inspect the exact input.
- With a matching Pixtral `--mmproj`, chat requests accept PNG/JPEG `image_url` parts as base64 data URLs. The server does not fetch remote URLs or read client-supplied paths. Image requests only reuse cached text preceding the first image.

#### Experimental Nano drafting

```sh
hf download V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf --revision 649a2530021bdb01180685b5c223af1cac309688 --local-dir ~/models/NemoChonk-Nano-95B-A7B-chonk-GGUF
inkling -P nano-mtp --temp 0 -p 'Write a binary search in Rust.'
```

`nano-mtp` pairs IQ1_S with the [V3sr Q2_K draft experts](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF)
and proposes up to two tokens. Compare it with `nano-plain` and `nano` on your own prompts.
Try these switches separately:

- `--prefetch` starts fetching the target's selected experts before attention. It only affects streamed layers.
- `--draft-q4` builds a Q4_K copy of the target vocabulary head for MTP, also used by `--draft-vocab`.
  It needs 432 MiB extra for a Q8_0 target. The target still verifies with its original head.
- `--ngram` chains observed four-token continuations within the current request. It runs after `--suffix`
  and before MTP, or alone without an MTP layer. It does not share prompt data between clients.

### Drafting and long prompts

- Qwen `--draft 0` runs the target alone. It skips the MTP layer and DFlash2, including their weights and caches.
- Qwen MTP picks its proposal and computes confidence on the GPU. `QWEN_MTP_GPU=0` moves that work
  back to the CPU; both give the same drafts.
  `INKLING_DFLASH_XMX=1` uses XMX for DFlash2 prompt projections above 64 tokens on both engines.
  It affects the drafter only. Compare acceptance and generated tokens per second on your workload.
- `--suffix` tries a prompt or output copy before DFlash2 or Qwen MTP. It can also run alone.
  The target verifies every proposal, including runs of repeated tokens.
- `--draft-auto` adjusts the draft length by time per emitted token. `--draft-n` (Inkling) or
  `--draft` (Qwen) sets the upper bound. Leave it off to use the usual acceptance-based policy.
- `--draft-vocab N` restricts the neural draft head, not the target vocabulary. A smaller shortlist
  may lower acceptance or change MTP confidence. `0` keeps the full head. Compare generation speed
  on your own prompts, especially for prose.
- `--kv mixed` (Inkling) keeps sliding windows in F16 and stores global keys and values in TQ4.
  `--kv tq4` compresses all target attention layers. Both are lossy. Use `--kv f16` for comparison.
- `--ple PATH` replaces the dedicated second shard of a two-shard Qwen GSQ model. Use the
  [matching n-gram GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF#token-embedding-and-n-gram-table).
  BF16 needs 40.96 GB of disk space. It does not change KV precision. `--q8-bf16` is a separate
  weight option, not an n-gram selector.

The `qwen-iq2s-1207` preset expects the [updated MTP](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF#speculative-decoding)
in a copy of the IQ2_S first shard under `mtp-1207/` alongside a link to the original second shard.
`qwen-iq2s-bf16` uses that first shard with `ngram/Qwen4-35B-A3B-ngram-BF16.gguf` and TQ4 KV.
See [presets.toml](presets.toml) for paths. Use `-P qwen-iq2s --ple /path/to/table.gguf --kv tq4`
to select a table without making an MTP copy.

### OpenAI-compatible server

```sh
inkling -P inkling --serve 127.0.0.1:8080           # add --cache-slots 2 to keep one more prompt checkpoint
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"low","stream":true}'
```

- Endpoints: `POST /v1/chat/completions`, `POST /v1/completions` (raw prompt, control tokens parsed),
  `GET /v1/models`, `GET /health`, `POST /apply-template` (rendered prompt, as llama.cpp).
- Chat requests are rendered exactly like the GGUF chat template (`src/chat.cpp`; `tools/template_parity.py` checks
  it against jinja2). Supported: `stream` (+ `stream_options.include_usage`), `max_tokens` /
  `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `stop`, `reasoning_effort` (a level
  name or 0..0.99), `tools` / `tool_calls` / `tool` messages. The reply's thinking is returned as
  `reasoning_content`; tool calls as `tool_calls` with `finish_reason: "tool_calls"`. Not supported: `n > 1`,
  images without a matching Nano or Glimmer vision projector.
- **Prompt caching.** Both engines reuse extensions of the current sequence and save prompt boundaries.
  `--cache-slots N` keeps up to N checkpoints on the current conversation branch (default 1, 0 disables snapshots).
  Regenerating a reply or omitting previous reasoning can reuse a saved prompt. Changing its prefix invalidates it.
  Inkling also supports short rollbacks within the generated tail. A checkpoint holds recurrent state and any
  sliding-window KV. Full-attention KV stays in place.
  `usage.prompt_tokens_details.cached_tokens` reports the reuse. Measured on AD-IQ1_S: a 3.8K-token prompt takes
  47 s cold and 3.2 s for the follow-up turn.

## Design

- **Memory.** Weights are repacked once into GPU-friendly planes (`src/model.cpp`) in native device memory;
  the GGUF page cache is dropped after loading, the token embedding stays in the mmap (CPU lookup).
  Readback buffers (logits) are host memory imported with `VK_EXT_external_memory_host` because CPU reads of the
  driver's "cached" memory type run uncached here.
- **No descriptors.** All kernels take raw buffer device addresses through push constants (`src/vk.cpp`).
- **Decode matvecs** (`shaders/mvq.comp`, `moe_gu_q.comp`, `moe_down_q.comp`): activations are quantized to int8 per
  32 elements by the producing kernel; weights are unpacked to packed int8 lanes and multiplied with the 4x8-bit
  dot product (DP4A). Lanes per row and rows per lane group were tuned with `--kbench`.
- **Prefill** processes 1024-token chunks. Dense projections run on the XMX units (`shaders/mm_xmx.comp`): 64x64
  weight tiles are dequantized to f16 in shared memory and multiplied with f16 activations by 8x8x16 cooperative
  matrices (f32 accumulate). The MoE groups (token, slot) entries by expert (`moe_route.comp`), which also writes a
  worklist of 64-entry (expert, offset) tiles and the indirect dispatch arguments, so each expert's weights are read
  once per chunk. With 1024 tokens an expert gets ~64 entries, which fills the XMX kernels' tiles (`moe_gu_xmx.comp`,
  `moe_down_xmx.comp`); batches of 2..16 tokens use the DP4A versions (`moe_gu_mm.comp`, `moe_down_mm.comp`).
  f16-KV attention uses an XMX flash-attention kernel (`attn_prefill_f16.comp`), the loop controllers
  `ctrl_xmx.comp`. The router weighting, short convolution and residual of the MoE and the attention output run in
  `moe_combine.comp`.
- **Model specifics** implemented in kernels: depth attention over block outputs (`mix.comp`), loop message
  controllers (`ctrl.comp`), causal short convolutions with dynamic taps and a 16-position history ring, relative
  position bias + per-query sink logits in split-K attention (`attn*.comp`), SiTU activation, sigmoid router with
  selection bias, logit soft-capping.
- **TurboQuant KV cache** (`--kv tq4|tq3`, `shaders/turboquant.glsl`): each 128-dim K/V head vector is rotated by a
  randomized Hadamard transform, each coordinate coded with the Lloyd-Max quantizer for N(0,1) plus a least-squares
  scale (Zandieh et al., ICLR 2026, MSE variant). Attention runs in the rotated basis: q is rotated once, V sums are
  rotated back once per head.

## Accuracy

Verified against upstream llama.cpp (`tools/ref_logits.cpp`, `tools/fidelity.sh`, `tools/cmp_logits.py`).
KL divergence of the next-token distribution, Q4_K_M:

| | KL vs llama.cpp CPU | note |
|---|---:|---|
| this engine, f16 KV | 0.0006 - 0.027 (4 prompts) | llama.cpp CPU vs llama.cpp Vulkan: 0.000005 - 0.012 |
| this engine, tq4 KV | +0.0015 vs f16 KV | 3.8x smaller KV cache |
| this engine, tq3 KV | +0.013 vs f16 KV | 4.9x smaller KV cache |

## Performance (this laptop)

| | decode tok/s | prefill tok/s | GPU memory |
|---|---:|---:|---:|
| Q4_K_M, this engine | 18.6 - 19.5 | 243 - 246 (pp512), 261 (pp2048) | 16.0 GiB weights + 0.8 GiB KV (16K ctx, f16) |
| AD-IQ1_S, this engine | 18.0 - 20.6 | 231 - 237 (pp512), 256 - 260 (pp2048) | 6.2 GiB weights |
| Q4_K_M, upstream llama.cpp Vulkan | 9.6 | 111 (pp512) | |

Decode is tg32 after the prompt, `performance` power profile (power-saver measured ~25% lower prefill). Numbers move
by up to ~10% with temperature.

The GPU streams ~88 GB/s from this memory (`--kbench` stream probe); a decode step reads ~3.3 GB for Q4_K_M.

## Not used

- **NPU** (Intel AI Boost, NPU 3720): measured 485 us fixed cost per dispatch and ~5 GB/s effective matmul
  bandwidth through OpenVINO; far below the iGPU for a bandwidth-bound decode.
- **OpenCL for the prefill matmuls** (Intel's compute runtime, sharing the Vulkan buffers as DMA-bufs). Its compiler
  gets ~1.7x more out of the dense Q4_K matmul than Mesa, but its MoE kernels were slower than ours, and each switch
  between the two APIs costs ~1.2 ms. Net: +2-4% prefill, not worth a second GPU runtime. Kept on the
  `opencl-hybrid` branch.
- **Speculative decoding** (`--dspark`, opt-in). The DSpark drafter (`dspark-Inkling-2-Mini-Q8_0.gguf`, 3-layer block
  drafter fed by target hidden states at layers 5/23/41 and the final norm) is implemented in `src/dspark.cpp` and
  matches the llama.cpp reference's acceptance (greedy, n=3: 46% IQ1_S, 21% Q4_K_M on a natural prompt). Verifying
  k drafts touches the union of their experts, so a verify step costs much more than a decode step here; at these
  acceptance rates it is a net loss on natural text (Q4_K_M: 11 vs 16.5 tok/s) and only wins on repetitive text.

## Layout

`src/` host code (GGUF reader, loader/repacker, Vulkan layer, forward graph, tokenizer, sampler, CLI),
`shaders/` GLSL compute kernels, `tools/` verification scripts, `third_party/unicode` (llama.cpp's Unicode tables,
MIT) for the GPT-4o pre-tokenizer.
