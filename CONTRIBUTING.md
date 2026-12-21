# Contributing to unillm

unillm is a modular LLM inference runtime in pure Rust, built on Candle. Every architecture implements one `Model` trait, and the `unillm` CLI can pull Ollama models by name, generate text and serve an OpenAI-compatible API. Only LLaMA has been validated against real weights so far (see the README's Status section), so there is plenty of well-scoped work, and almost all of it runs on a CPU.

This file covers what is specific to unillm. For claiming issues, the Contributors team, mentorship, security reporting and the code of conduct, see the [org-wide contributing guide](https://github.com/local-llm-net/.github/blob/main/CONTRIBUTING.md).

## Dev setup

You need:

- Rust stable with `rustfmt` and `clippy`. `rust-toolchain.toml` pins the `stable` channel, so rustup installs both automatically.
- On Linux, `pkg-config` and the OpenSSL headers (`libssl-dev` on Debian/Ubuntu, `openssl-devel` on Fedora), used by `reqwest` for model pulls.
- No GPU and no model file for the build or the test suite.

```bash
git clone https://github.com/local-llm-net/unillm.git
cd unillm
```

These are the four jobs CI runs (`.github/workflows/ci.yml`), so run them before you push. The `Makefile` has the same commands as `make check`, `make test`, `make fmt-check` and `make clippy`.

```bash
cargo check --workspace
cargo test --workspace                     # about 200 tests, CPU only
cargo fmt --all -- --check
cargo clippy --workspace -- -D warnings
```

All four were run on a fresh clone while writing this guide. The first `cargo test` compiles Candle and takes about 2 minutes on an 8-core laptop (longer on a small machine). After that, incremental runs take seconds. Expect 15 to 20 minutes from a clean machine, including installing Rust.

Optional, not needed for most changes:

- `cargo build --release -p unillm-bin` builds the CLI at `target/release/unillm`. `unillm -m tinyllama:latest -p "Hello" -n 32` downloads about 640 MB on first use.
- `--features cuda` needs an NVIDIA GPU and the CUDA toolkit, and `--features metal` needs a Mac. CI does not build either, so say in your PR if you changed GPU code and could not test it.
- `--features benchmark` builds the llama.cpp comparison backend (needs cmake and a C++ compiler).

## Code map

| Path | What lives there | Start here if you want to... |
|---|---|---|
| `crates/runtime/src/tensor_core.rs` | `Tensor`, `Device` and the `ops_fn` tensor operations over Candle | understand how tensors and devices are abstracted |
| `crates/runtime/src/model_core.rs` | The `Model` and `ModelConfig` traits and the `model_config!` macro | learn the interface every architecture implements |
| `crates/runtime/src/models_v2/` | One file per architecture (`llama.rs`, `qwen.rs`, `mistral.rs`, ...), registered in `mod.rs` | add or fix an architecture, or validate one with real weights (#34) |
| `crates/runtime/src/weight_loader_core.rs` | SafeTensors, GGUF and PyTorch loaders behind `WeightLoader` | change how weights are read (#10) |
| `crates/runtime/src/tokenizer.rs`, `chat_template.rs` | GGUF tokenizer and chat templates | work on tokenizer parity (#36) or prompt formatting |
| `crates/runtime/src/sampler.rs`, `inference.rs`, `kv_cache.rs` | Sampling, the generation loop and the per-model KV cache | change how text is generated |
| `crates/runtime/src/server.rs` | `unillm serve`: axum router, OpenAI-compatible endpoints, SSE streaming | work on the HTTP API (#35) |
| `crates/runtime/src/ollama.rs` | Pulling and caching models from the Ollama registry | work on `unillm pull` |
| `crates/runtime/src/simd/`, `benchmark/` | Hand-written SIMD kernels and the unillm vs llama.cpp benchmark | work on CPU performance |
| `crates/unillm-bin/src/main.rs` | The `unillm` CLI (flags, `pull`, `list`, `serve`) | change the command line (#21) |
| `crates/inference/` | Request and response types, batching, metrics for the serving engine | work on request handling |
| `crates/scheduler/` | Continuous batching, admission control, GPU memory tracking | work on scheduling (#18) |
| `crates/kv/` | Hybrid radix/paged KV cache | work on cache memory management |
| `docs/` | `ARCHITECTURE.md`, `developer_guide.md`, `api_reference.md`, `ROADMAP.md` | get the longer explanation of any of the above |

[CLAUDE.md](CLAUDE.md) shows the pattern a new model follows, step by step.

## Your first change

These are open, unclaimed code tasks that build and test on a CPU. Comment on the issue to claim it first.

- **#18 `GpuMemoryTracker` ignores its `total_memory` argument and assumes 1 GiB.** Start in `GpuMemoryTracker::new` in `crates/scheduler/src/gpu_memory_tracker.rs` and test with `cargo test -p unillm-scheduler`.
- **#10 The PyTorch weight loader returns a placeholder tensor instead of an error.** Start in `PyTorchWeightLoader::load_weights` in `crates/runtime/src/weight_loader_core.rs` and test with `cargo test -p unillm-runtime weight_loader`.
- **#35 Endpoint tests for `unillm serve`.** Start at `create_router` in `crates/runtime/src/server.rs` and drive it with `tower::ServiceExt::oneshot` and a fake `EngineProcessor`. No model download needed.
- **#21 Add `--json` output to `unillm -p` and `unillm list`.** Start with the CLI flags and `list_models` in `crates/unillm-bin/src/main.rs`.

If you have a machine that can run a 1 to 3 GB GGUF, #34 (validate an architecture beyond LLaMA with real weights) is the most valuable contribution you can make. The [roadmap board](https://github.com/orgs/local-llm-net/projects/1) has the rest.

## How to test a change

- Run the four CI commands above. `cargo clippy` runs with `-D warnings`, so a new warning fails CI.
- While iterating, test one crate: `cargo test -p unillm-runtime`, `-p unillm-scheduler`, `-p unillm-inference` or `-p unillm-kv`. Add `-- --nocapture` to see output.
- Put unit tests next to the code in a `#[cfg(test)] mod tests` block, like the existing ones. Tests must not download models or need a GPU, because CI has neither.
- If you changed model code and have a GGUF, say in the PR which model you ran and what it printed.

## What a good PR looks like

- One issue per PR, linked with `Fixes #N`.
- A description that says what changed, why, and which of the commands above you ran.
- A test that fails before the change and passes after it, when the change is a bug fix.
- `cargo fmt` applied, and no unrelated reformatting or dependency bumps.

## Releasing

1. Move the `## [Unreleased]` entries in [CHANGELOG.md](CHANGELOG.md) under a new `## [X.Y.Z] - YYYY-MM-DD` heading and bump the workspace version in `Cargo.toml`.
2. Tag the release commit `vX.Y.Z` and push the tag (`git tag vX.Y.Z && git push origin vX.Y.Z`).
3. The "Release binaries" workflow builds the CLI and creates the GitHub Release; its notes start with that changelog section. If the section is missing, the release job fails and no release is made.

## Everything else

Claiming issues, becoming a member of the Contributors team, mentorship, design discussions and the code of conduct are covered in the [org-wide contributing guide](https://github.com/local-llm-net/.github/blob/main/CONTRIBUTING.md).

Please don't report security problems in a public issue. Use this repository's **Security** tab and choose **Report a vulnerability**. [SECURITY.md](SECURITY.md) says what to include.
