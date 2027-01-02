# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- The scheduler uses the configured GPU memory capacity and reports zero
  available bytes when usage exceeds it.

### Changed

- `unillm-runtime` no longer depends on `chrono`, `prometheus` or `bincode`,
  which it did not use.

### Security

- CI now runs `cargo deny check` (advisories, licenses, sources) and an
  OpenSSF Scorecard analysis.

## [0.1.0] - 2026-12-16

First release.

### Added

- A modular inference runtime: 47 model architectures behind one `Model`
  trait and a `model_config!` macro. LLaMA is validated end-to-end with real
  weights; the others pass unit tests with dummy tensors.
- One weight loader for GGUF (including quantized Q4/Q8 files) and SafeTensors.
- A hybrid KV cache (RadixAttention + PagedAttention) and a
  continuous-batching scheduler.
- The `unillm` CLI: pull models by name from the Ollama registry, run them,
  or serve an OpenAI-compatible API.
- Prebuilt CLI binaries for Linux x86_64, macOS (arm64, x86_64) and
  Windows x86_64, with `SHA256SUMS.txt` and build provenance attestations.
- The `unillm-runtime`, `unillm-inference`, `unillm-kv` and
  `unillm-scheduler` crates on crates.io.

### Fixed

- SentencePiece tokenization applies the highest-scoring merge first.
- LLaMA applies adjacent-pair RoPE to GGUF weights.

[Unreleased]: https://github.com/local-llm-net/unillm/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/local-llm-net/unillm/releases/tag/v0.1.0
