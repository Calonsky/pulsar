# ⚡ Pulsar

**Run any GGUF model — including 400B+ MoE monsters — on the hardware you already own.**

No Python. No PyTorch. No CUDA required. Just a single binary and your model file.

```
pulsar DeepSeek-V3-Flash-Q4_K.gguf tokenizer.json --serve
# → OpenAI-compatible API at http://localhost:8080/v1
```

---

## Why Pulsar

Most LLM runtimes assume you have a 80 GB GPU and infinite patience. Pulsar was built for the opposite: **disk-streamed expert inference** means a 300B MoE model runs on a machine with 24 GB of RAM by streaming only the active experts from NVMe on each token — zero full-model RAM requirement.

| Feature | Pulsar | llama.cpp | colibri |
|---|---|---|---|
| Pure C, zero deps | ✅ | ✅ | ✅ |
| Expert disk streaming (MoE) | ✅ LFRU | ❌ | ✅ |
| OpenAI + Anthropic API | ✅ | partial | ✅ |
| Modular codebase | ✅ | ❌ | ❌ |
| AVX2 + NEON kernels | ✅ | ✅ | ✅ |
| OpenMP parallelism | ✅ | ✅ | ✅ |
| CUDA / Vulkan / Metal | 🔜 | ✅ | partial |

---

## Supported Models

Any GGUF file from HuggingFace works. These are tested:

| Model | Size | RAM (MoE disk stream) |
|---|---|---|
| Qwen3-30B-A3B | Q4\_K | ~8 GB |
| DeepSeek-V3-Flash | Q4\_K | ~18 GB (stream) |
| Qwen3-8B | Q4\_K | ~6 GB |
| OLMoE-7B | Q4\_K | ~6 GB |
| Llama-3.3-70B | Q4\_K | ~40 GB |
| Mistral-7B-v0.3 | Q4\_K | ~5 GB |
| Phi-4-14B | Q4\_K | ~10 GB |
| Qwen2.5-Coder-32B | Q4\_K | ~20 GB |

---

## Installation

### From source (recommended)

```bash
git clone https://github.com/calonsky/pulsar
cd pulsar/engine
make                    # CPU + OpenMP + AVX2
# make CUDA=1           # CUDA backend (coming soon)
# make VULKAN=1         # Vulkan backend (coming soon)
sudo make install       # /usr/local/bin/pulsar
```

**Requirements:** GCC ≥ 11 or Clang ≥ 14, make. That's it.

### Python launcher (optional TUI + model manager)

```bash
pip install -r requirements.txt
python -m launcher setup     # hardware scan + guided setup
python -m launcher models    # browse + download compatible models
python -m launcher tui       # Textual TUI
```

---

## Usage

### Interactive chat

```bash
pulsar model.gguf tokenizer.json --chat
```

### Single prompt

```bash
pulsar model.gguf tokenizer.json -p "Explain the Riemann hypothesis" -n 512
```

### OpenAI-compatible API server

```bash
pulsar model.gguf tokenizer.json --serve --port 8080

# Use with any OpenAI client:
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"auto","messages":[{"role":"user","content":"Hello"}],"stream":true}'
```

Endpoints:
- `POST /v1/chat/completions` — OpenAI Chat
- `POST /v1/completions` — OpenAI legacy
- `GET  /v1/models` — model list
- `POST /v1/messages` — Anthropic Messages API
- `GET  /health` — health check

### Model info

```bash
pulsar model.gguf --info
```

### Generation flags

```
-n <int>              Max tokens              [512]
-t <float>            Temperature             [0.7]
--top-p <float>       Top-p (nucleus)         [0.95]
--top-k <int>         Top-k                   [40]
--min-p <float>       Min-p                   [0.0]
--rep-penalty <float> Repetition penalty      [1.1]
--seed <int>          RNG seed (0=random)     [0]
--ctx <int>           Context length          [4096]
--expert-cache <MB>   Expert RAM budget       [2048]
```

---

## Architecture

```
engine/
├── include/
│   ├── gguf.h      GGUF v2/v3 parser (split shards, all quant types)
│   ├── quant.h     Dequant kernels — Q4_K, Q5_K, Q6_K, Q8_0, Q4_0 (AVX2/NEON)
│   ├── expert.h    Disk-streaming MoE expert cache with LFRU eviction
│   ├── model.h     Model config from GGUF metadata (Llama/Qwen/DeepSeek/Mistral/Phi)
│   └── pulsar.h    Shared types: SampleParams, GenerateParams, PulsarCtx
└── src/
    ├── forward.c   Transformer forward pass — Llama/Qwen2/Qwen3-MoE, GQA, RoPE, SwiGLU
    ├── tok.c       BPE tokenizer — tokenizer.json (HuggingFace), GPT-2/cl100k/o200k
    ├── sample.c    Token samplers — temperature, top-p, top-k, min-p, rep penalty
    ├── serve.c     HTTP server — OpenAI + Anthropic API, SSE streaming
    └── main.c      CLI entry point
```

### Expert disk streaming

For MoE models (DeepSeek, Qwen3-MoE, OLMoE), only the router weights and shared experts live in RAM. The routed expert tensors (gate/up/down projections) stay on disk and are pread'd on demand. An **LFRU cache** (Least-Frequently-and-Recently-Used) keeps the hot experts warm:

```
score = (heat << 8) | max(0, 255 - age_ticks)
```

This outperforms pure LRU on MoE workloads where a small set of experts dominates long-context generation while rare experts should still be evictable quickly.

---

## Quantization support

| Type | Bits | Speed | Quality |
|---|---|---|---|
| F32 | 32 | baseline | reference |
| F16 / BF16 | 16 | 1.9× | ≈ F32 |
| Q8_0 | 8 | 2.8× | excellent |
| Q6_K | 6 | 3.4× | very good |
| Q5_K | 5 | 3.8× | good |
| Q4_K | 4 | 4.5× | good |
| Q4_0 | 4 | 4.5× | good |
| Q2_K | 2 | 6×   | acceptable |

AVX2+FMA kernels apply for `Q8_0` and `Q4_0` on x86-64. NEON kernels apply on ARM64.

---

## Integrations

The Python launcher includes optional integrations:

```python
# RAG pipeline
from integrations.rag import RAGPipeline
rag = RAGPipeline(model_url="http://localhost:8080")

# Telegram bot
from integrations.telegram_bot import PulsarBot
bot = PulsarBot(token="...", model_url="http://localhost:8080")
```

Pulsar's OpenAI-compatible API works with:
- **Open WebUI** — drop-in `OPENAI_API_BASE=http://localhost:8080/v1`
- **LangChain** — `ChatOpenAI(openai_api_base="http://localhost:8080/v1")`
- **LlamaIndex**, **Vercel AI SDK**, **SillyTavern**, **Obsidian Smart Connections**

---

## Roadmap

- [ ] CUDA matmul kernels (`src/cuda/`)
- [ ] Vulkan compute shaders (`src/vulkan/`)
- [ ] Metal backend (macOS, `src/metal/`)
- [ ] KV cache quantization (INT8 KV)
- [ ] Speculative decoding / draft-model acceleration
- [ ] Multi-GPU tensor parallelism
- [ ] Continuous batching for high-throughput serving
- [ ] LoRA adapter support
- [ ] Vision encoder (LLaVA/Qwen-VL)

---

## Contributing

PRs welcome. The codebase is intentionally modular — each subsystem is a single file with a clean public API. No build system complexity, no dependency soup.

**Start here:** [`engine/include/`](engine/include/) for data structures, [`engine/src/forward.c`](engine/src/forward.c) for the core inference loop.

---

## License

Apache 2.0 — see [LICENSE](LICENSE).

---

<p align="center">
  <i>Built for the people who actually want to run models, not configure them.</i>
</p>
