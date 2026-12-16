# How to help test unillm

You don't need to write code to help unillm. Running it on your own machine and telling us what happened is one of the most useful contributions there is: it shows where unillm works, where it breaks, and how fast it is on hardware we don't have.

## What to run

Install unillm with `cargo build --release -p unillm-bin` (see the [README](../README.md#install)). Then:

1. `unillm -m tinyllama:latest -p "Explain gravity" -n 128 -v` (`-v` prints timing)
2. `unillm serve -m tinyllama:latest --port 8080` and `curl http://localhost:8080/v1/models`
3. Optional: a GGUF of another architecture with `-m ./model.gguf`

Write down the tokens/s, peak memory and load time if they're shown, plus every step that didn't work as documented.

## How to report

- **Open a [Test report](https://github.com/local-llm-net/unillm/issues/new?template=test-report.yml)** issue. The form asks for OS, CPU, GPU, RAM, version, model, command, tokens/s, result and logs, and labels it `test-report`.
- Or comment on the **[community test matrix](https://github.com/local-llm-net/unillm/issues/30)** with the same details; it tracks which platforms have been tested.
- If something is clearly a bug (a crash, wrong output, an error message), a bug report with the logs is even better.

Reports that say "it works" are as valuable as failures.

## What we're especially looking for

- Operating systems and CPU architectures that CI doesn't cover (Windows, macOS, ARM64)
- GPU runs (CUDA, Metal, Vulkan, ROCm) next to a CPU-only run on the same machine
- Low-memory machines (8 GB RAM or less)
- Popular models and quantizations not mentioned in the README
- Install friction on a clean machine

Issues labelled [`testing`](https://github.com/local-llm-net/unillm/labels/testing) list specific things to try, and some of them are about writing tests if you'd rather code.
