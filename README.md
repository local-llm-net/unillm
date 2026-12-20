# unillm

**A modular LLM inference runtime in Rust — 47 architectures behind one `Model` trait.**

LLaMA is validated end-to-end with real weights. The other 46 architectures are implemented and pass unit tests with
dummy tensors, but are still awaiting validation with real weights. Trying one with a real GGUF file is the most useful
way to help: see [#34](https://github.com/local-llm-net/unillm/issues/34).

[![crates.io](https://img.shields.io/crates/v/unillm-runtime.svg)](https://crates.io/crates/unillm-runtime)
[![docs.rs](https://img.shields.io/docsrs/unillm-runtime)](https://docs.rs/unillm-runtime)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![CI](https://github.com/local-llm-net/unillm/actions/workflows/ci.yml/badge.svg)](https://github.com/local-llm-net/unillm/actions/workflows/ci.yml)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/local-llm-net/unillm/badge)](https://scorecard.dev/viewer/?uri=github.com/local-llm-net/unillm)

**[Docs](https://github.com/local-llm-net/unillm/tree/main/documentation/docs)** · **[GitHub](https://github.com/local-llm-net/unillm)** · **[crates.io](https://crates.io/crates/unillm-runtime)** · **[API docs](https://docs.rs/unillm-runtime)** · [local-llm.net](https://www.local-llm.net) (project site and hosted docs coming soon)

![Terminal output of unillm loading TinyLlama 1.1B from the Ollama cache, detecting the llama architecture, greedily completing "The sun rises in the" with eight tokens on CPU, and printing load, prompt-eval, and generation timings](docs/images/unillm-generate-tinyllama.png)

---

## Why unillm

unillm is a unified, type-safe inference runtime for large language models. Every one of its 47 implemented
architectures implements the same `Model` trait, so a single code path drives them all — no per-model glue, no
framework lock-in. Weights load through one format-agnostic loader (GGUF and SafeTensors today); tensor ops sit
behind a device abstraction (CPU today, with CUDA and Metal backends available through Candle feature flags). The
three-layer design keeps concerns cleanly separated, and adding a new architecture is a matter of a config macro and
a `forward()` pass — not a fork.

- **Modular** — three composable layers (tensor ops, model trait, weight loading) you can extend independently.
- **Type-safe** — one `Model` trait and a `model_config!` macro give every architecture a consistent, checked API.
- **Format-agnostic** — GGUF (including quantized Q4/Q8 files) and SafeTensors weights load through one `UnifiedWeightLoader`.
- **Built to scale** — a hybrid KV cache (RadixAttention + PagedAttention) and a continuous-batching scheduler in the box.
- **Ollama-compatible CLI** — pull models by name from the Ollama registry, run them, or serve an OpenAI-compatible API.

### How unillm compares

[candle](https://github.com/huggingface/candle), which unillm builds on for tensor ops and devices, ships one example
program per model. [mistral.rs](https://github.com/EricLBuehler/mistral.rs) is a mature Rust inference engine with
quantized and GPU inference. unillm is earlier: it runs on CPU and dequantizes GGUF weights to f32. Its focus is
putting every architecture behind one `Model` trait, one weight loader, an Ollama-registry CLI and an OpenAI-compatible
server, so adding an architecture means a config macro and a `forward()` pass.

## Install

Add the runtime to your project:

```bash
cargo add unillm-runtime
```

The crate's library name is `runtime`, so import it as `use runtime::...`. The companion crates
[`unillm-inference`](https://crates.io/crates/unillm-inference), [`unillm-kv`](https://crates.io/crates/unillm-kv), and
[`unillm-scheduler`](https://crates.io/crates/unillm-scheduler) are published too.

The `unillm` command-line tool isn't on crates.io (the `unillm` crate name belongs to another project).
Download a prebuilt binary for Linux x86_64, macOS (Apple Silicon, Intel) or Windows x86_64 from the
[latest GitHub release](https://github.com/local-llm-net/unillm/releases/latest); each release has `SHA256SUMS.txt` and
build provenance (`gh attestation verify <archive> -R local-llm-net/unillm`). Or build it from source:

```bash
git clone https://github.com/local-llm-net/unillm.git
cd unillm
cargo build --release -p unillm-bin       # binary at target/release/unillm
cargo install --path crates/unillm-bin    # or install it onto your PATH
```

## Quick start

`--model` takes either a local `.gguf` file or an Ollama model name. Named models are pulled from the Ollama registry
on first use and cached under `~/.cache/unillm/ollama`.

```bash
# Generate text (pulls TinyLlama on first run, ~640MB); -v prints timing metrics
unillm -m tinyllama:latest -p "Explain gravity" -n 128 -v

# Run a local GGUF file
unillm -m ./models/model.gguf -p "The meaning of life is"

# Interactive chat, with sampling controls
unillm -m tinyllama:latest -i --temp 0.7 --top-p 0.9

# Serve an OpenAI-compatible HTTP API
unillm serve -m tinyllama:latest --port 8080

# Pull a model, then list what is cached
unillm pull tinyllama:latest
unillm list
```

If you haven't installed the binary, run it through Cargo instead: `cargo run --release -p unillm-bin -- <args>`.

`unillm serve` exposes `POST /v1/chat/completions`, `POST /v1/completions`, `GET /v1/models`, and `GET /health`.
Add `--engine` to route requests through the batching/scheduling inference engine.

![Terminal output of `unillm --help`, listing the pull, list, and serve subcommands and the model, prompt, sampling, context-size, thread, seed, interactive, verbose, and device options](docs/images/unillm-cli-help.png)

![curl calls against a running `unillm serve`: GET /v1/models listing tinyllama:latest, and POST /v1/completions greedily completing "The sun rises in the" with token usage](docs/images/unillm-serve-api.png)

*Real output from a CPU-only release build of `unillm` (paths shortened to `~`); the API calls ran against `unillm serve -m tinyllama:latest --port 4412 --host 127.0.0.1`. The generation run is shown at the top of this README.*

## Architecture

unillm is organized into three composable layers:

1. **TensorCore** (`tensor_core.rs`) — Device-agnostic tensor operations behind a `Device` abstraction (CPU, CUDA, Metal), exposed through the `ops_fn` module.
2. **ModelCore** (`model_core.rs`) — Universal `Model` trait with `forward()` and `generate()`. Configuration via the `model_config!` macro.
3. **WeightLoaderCore** (`weight_loader_core.rs`) — Format-agnostic weight loading through `UnifiedWeightLoader` (GGUF and SafeTensors; the PyTorch loader is still a stub).

On top of these, the workspace layers a high-level inference engine, a hybrid KV cache
(RadixAttention + PagedAttention), and a request scheduler with continuous batching.

```
crates/
  runtime/       unillm-runtime: tensor ops, model trait, weight loading, 47 models, HTTP server
  inference/     unillm-inference: high-level inference engine and batching
  kv/            unillm-kv: hybrid KV cache (RadixAttention + PagedAttention)
  scheduler/     unillm-scheduler: request scheduling with continuous batching
  unillm-bin/    unillm-bin: the `unillm` command-line tool
docs/            Architecture docs, API reference, developer guide, roadmap
documentation/   MkDocs source for the documentation site
```

## Supported models

unillm implements 47 model architectures across 10 categories:

| Category | Models |
|---|---|
| Core LLMs | LLaMA, Qwen, Gemma, Phi, DeepSeek, Mistral, Mixtral |
| GPT Family | GPT-2, GPT-J, GPT-NeoX, OPT, BLOOM, MPT |
| Code | StarCoder, CodeLlama |
| MoE | DeepSeek-MoE, DBRX, Grok, Arctic, Jamba |
| RWKV / Linear Attention | RWKV-4, RWKV-6, RecurrentGemma |
| Vision-Language | Qwen2-VL, Phi-3-Vision, InternVL, CogVLM, Idefics, Florence, LLaVA, CLIP |
| Audio / Speech | Wav2Vec2, HuBERT, MusicGen, Encodec, Whisper |
| Encoder | BERT, T5 |
| Specialized | Mamba, MiniCPM, OLMo, Granite |
| Additional | Yi, Falcon, Baichuan, InternLM, ChatGLM |

All models share the same `Model` trait and are configured through the `model_config!` macro.

## Adding a model

A new architecture is a config plus a forward pass — no changes to the core:

```rust
model_config!(MyModelConfig {
    vocab_size: usize = 32000,
    hidden_size: usize = 4096,
    num_hidden_layers: usize = 32,
});

impl Model for MyModel {
    type Config = MyModelConfig;

    fn forward(&self, inputs: &ModelInputs) -> Result<ModelOutputs> {
        // model-specific forward pass
    }

    // ...plus new(), from_weights(), generate(), config(), memory_requirements(), to_device()
}
```

## Development

```bash
cargo check                        # type-check the workspace
cargo test --workspace             # run all tests
cargo test --lib -p unillm-runtime # test the runtime crate
cargo clippy --workspace           # lint
cargo fmt --all                    # format
cargo build --release              # optimized build
```

See [docs/developer_guide.md](docs/developer_guide.md) for a full development setup guide.

## Documentation

- [Architecture](docs/ARCHITECTURE.md) — Three-layer system design
- [API Reference](docs/api_reference.md) — Detailed API docs
- [Developer Guide](docs/developer_guide.md) — Getting started with development
- [Roadmap](docs/ROADMAP.md) — Where unillm is headed

## Status

unillm is at v0.1.0 and still early:

- **Works today:** end-to-end LLaMA-family inference from GGUF files on CPU (pull, load, tokenize, generate, stream),
  interactive chat, and the OpenAI-compatible server. The CLI can dispatch GGUF models of the LLaMA, Qwen, Mistral,
  Gemma, Phi, DeepSeek, Mixtral, and Yi architectures.
- **In progress:** LLaMA is the only architecture validated end-to-end with real weights. The other 46 implement the
  `Model` trait and pass unit tests with dummy tensors. Inference runs on CPU. CUDA and Metal backends are exposed
  through Candle feature flags (`cuda` / `metal` on `unillm-runtime`) but have not been optimized yet. GGUF weights
  are dequantized to f32 before inference.

See the [roadmap](docs/ROADMAP.md) for what's next, and [CONTRIBUTING.md](CONTRIBUTING.md) if you'd like to add an
architecture.

## License

MIT — see [LICENSE](LICENSE) for details.

## Which local-llm.net project should I use?

| If you want to... | Use |
|---|---|
| Run local models today: a production server and in-process bindings, backed by llama.cpp | [mullama](https://github.com/local-llm-net/mullama) |
| Run many model architectures in pure Rust | [unillm](https://github.com/local-llm-net/unillm) |
| Understand GPU serving, with every inference step an inspectable micro-op | [rullur](https://github.com/local-llm-net/rullur) |
| Measure honestly: evaluation methodology and AOT-compiled deployment bundles | [smid](https://github.com/local-llm-net/smid) |
| Run GGUF models from .NET | [llmdot](https://github.com/local-llm-net/llmdot) |
| Run models on-device in a Flutter / mobile app | [llamafu](https://github.com/local-llm-net/llamafu) |
| Use a desktop app to chat with local models and your documents | [clowd](https://github.com/local-llm-net/clowd) |
| Explore an experiment: LLM inference in a bare-metal unikernel | [cllm](https://github.com/local-llm-net/cllm) |
| Learn how LLMs work by building one | [zigllm](https://github.com/local-llm-net/zigllm) |

---

## Part of the local-llm.net stack

**[local-llm.net](https://www.local-llm.net)** builds open-source LLM inference for every language and every device — *LLM inference, everywhere.* This project is one of nine:

| Project | Language | What it does |
|---|---|---|
| [mullama](https://github.com/local-llm-net/mullama) | Python · Node · Go · PHP · Rust · C | Local LLM runtime & server, drop-in Ollama alternative |
| unillm **(this project)** | Rust | Modular pure-Rust inference runtime, 47 architectures implemented (LLaMA validated with real weights) |
| [llamafu](https://github.com/local-llm-net/llamafu) | Dart / Flutter | On-device inference for mobile apps |
| [llmdot](https://github.com/local-llm-net/llmdot) | C# / .NET | Local GGUF inference for the .NET ecosystem |
| [cllm](https://github.com/local-llm-net/cllm) | C | Bare-metal unikernel — boots and serves HTTP; linking inference in is in progress |
| [zigllm](https://github.com/local-llm-net/zigllm) | Zig | Learn LLMs by building one, from tensors to text |
| [clowd](https://github.com/local-llm-net/clowd) | Rust / Tauri | CPU-first desktop AI assistant with document RAG and MCP tools |
| [rullur](https://github.com/local-llm-net/rullur) | Rust | Transparent inference engine, every step an inspectable micro-op |
| [smid](https://github.com/local-llm-net/smid) | Rust | Compile a known LLM deployment into an immutable .smid bundle |

🌐 [www.local-llm.net](https://www.local-llm.net) · 📚 docs.local-llm.net (coming soon) · 🐙 [github.com/local-llm-net](https://github.com/local-llm-net)

---
