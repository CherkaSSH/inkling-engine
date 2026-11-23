# inkling

A from-scratch inference engine for **Inkling 2 Mini** (GGUF arch `inkling2_loop`) specialised for one machine:
Intel Core Ultra 7 255H with the Arc 140T iGPU (Xe-LPG+, Vulkan via Mesa ANV), 32 GB LPDDR5X, NixOS.
Everything runs on the iGPU through Vulkan compute; the CPU only tokenizes, looks up embeddings and samples.

## Build and run

```sh
nix-shell                      # shaderc, vulkan headers/loader, cpp-httplib, nlohmann_json, cmake, ninja
cmake -B build -G Ninja && ninja -C build
./build/inkling -p "Explain the Monty Hall problem."            # chat-formatted prompt, streams the reply
./build/inkling -i                                               # interactive chat
./build/inkling -m ~/.lmstudio/models/AtomicChat/Inkling-2-Mini-GGUF/Inkling-2-Mini-AD-IQ1_S.gguf -p "..."
./build/inkling --kv tq4 -c 65536 -p "..."                      # TurboQuant KV cache, long context
./build/inkling --bench --pp 512 --tg 64                         # throughput
./build/inkling --profile                                        # per-kernel GPU time (decode step, prefill chunk)
```

Options: `--temp/--top-k/--top-p/--min-p/--seed`, `--effort 0..0.99` (thinking effort line of the chat
template), `--raw` (prompt fed verbatim, special tokens parsed), `--ubatch N` (prompt tokens per pass),
`--logits FILE` (dump next-token logits), `--tokens` (print token ids).

Supported weight types: Q4_K, Q6_K, Q8_0, Q5_0, Q2_0, IQ1_S (+ f32/f16 small tensors). Tested files:
`lmstudio-community/Inkling-2-Mini-Q4_K_M.gguf` (16.0 GiB on GPU) and `AtomicChat/Inkling-2-Mini-AD-IQ1_S.gguf`
(6.2 GiB on GPU).

### OpenAI-compatible server

```sh
./build/inkling --serve 127.0.0.1:8080              # add --cache-slots 2 to keep one more prompt checkpoint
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
  logprobs, images.
- **Prompt caching.** One request runs at a time. A request reuses the longest prefix of the previous one that
  can be restored: an extension of the previous conversation (send `reasoning_content` back and the whole
  previous reply is reused), a short rollback into the generated tail, or a checkpoint saved at the end of each
  prompt (a follow-up turn without the reasoning, an edited or regenerated last message). A checkpoint holds
  the state later positions overwrite: the conv rings and the sliding-window KV, ~200 MiB with f16 KV.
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
- **Prefill** processes 128-token chunks. Dense projections run on the XMX units (`shaders/mm_xmx.comp`): 64x128
  weight tiles are dequantized to f16 in shared memory and multiplied with f16 activations by 8x8x16 cooperative
  matrices (f32 accumulate). The MoE groups (token, slot) entries by expert (`moe_route.comp`) so each expert's
  weights are read once per chunk; it stays on DP4A (`moe_gu_mm.comp`, `moe_down_mm.comp`), because a chunk gives
  each expert ~8 entries, too few columns to fill XMX tiles (an XMX version measured 2.5x slower).
  The router weighting, short convolution and residual of the MoE and the attention output run in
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
| Q4_K_M, this engine | 16.4 - 17.9 | 103 - 105 | 16.0 GiB weights + 0.7 GiB KV (16K ctx, f16) |
| AD-IQ1_S, this engine | 17.3 - 18.9 | 101 | 6.2 GiB weights |
| Q4_K_M, upstream llama.cpp Vulkan | 9.6 | 111 | |

Prefill is pp512, decode tg32 after it. Numbers move by up to ~10% with the laptop's power profile and temperature.

The GPU streams ~88 GB/s from this memory (`--kbench` stream probe); a decode step reads ~3.3 GB for Q4_K_M.

## Not used

- **NPU** (Intel AI Boost, NPU 3720): measured 485 us fixed cost per dispatch and ~5 GB/s effective matmul
  bandwidth through OpenVINO; far below the iGPU for a bandwidth-bound decode.
- **Speculative decoding** with the DFlash drafter: verifying k draft tokens touches the union of their experts
  (~2.8x the expert bytes for 3 tokens, ~6.4x for 8), which cancels the gain on this bandwidth-bound MoE.

## Layout

`src/` host code (GGUF reader, loader/repacker, Vulkan layer, forward graph, tokenizer, sampler, CLI),
`shaders/` GLSL compute kernels, `tools/` verification scripts, `third_party/unicode` (llama.cpp's Unicode tables,
MIT) for the GPT-4o pre-tokenizer.
