# RusLlama

Run LLMs locally, sized to your machine. CPU-first; GPU support comes later.

## Status

| Crate | Purpose | State |
|-------|---------|-------|
| `hardware` | CPU arch/features, RAM, disk, memory-bandwidth benchmark (cached) | done |
| `catalog`  | bundled model metadata + quantization table | done |
| `fit`      | memory fit, tok/s estimate, scoring, recommendations | done |
| `cli`      | `system`, `recommend`, `info`, `pull`, `list`, `rm` | done |
| `registry` | Hugging Face downloads (resumable, SHA-256 verified), local model store | done |
| `engine`   | `Backend` trait + llama.cpp backend (KV-cache reuse across turns) | done |
| `server`   | axum, OpenAI-compatible API | next |

## Usage

```sh
cargo build --release
./target/release/rusllama system
./target/release/rusllama recommend --use-case coding --context 8192
./target/release/rusllama info qwen3-8b
./target/release/rusllama recommend --json
```

```sh
./target/release/rusllama pull                      # best fit for this machine
./target/release/rusllama pull llama-3.2-1b-instruct
./target/release/rusllama pull qwen3-4b:Q5_K_M      # explicit quantization
./target/release/rusllama list
./target/release/rusllama rm qwen3-4b
```

Ollama-style names work too: `pull gpt-oss:20b`, `pull qwen3:4b`, `pull llama3.2:1b`.
`RUSLLAMA_BANDWIDTH=<GB/s>` overrides the measured memory bandwidth for what-if runs.

Models live in `~/.rusllama/models/` (override with `RUSLLAMA_HOME`). Downloads resume
automatically (`.part` files), retry on dropped connections, and are verified against the
SHA-256 Hugging Face publishes. Gated models need `HF_TOKEN`. `HF_ENDPOINT` / `RUSLLAMA_HF_ENDPOINT`
point at a mirror. If the catalog's filename is wrong, `pull` searches the repo for a
matching GGUF.

### Chat and benchmark

```sh
rusllama chat llama3.2:1b                 # interactive; /reset, /exit
rusllama chat llama3.2:1b -p "Hello"      # one question, then exit
rusllama chat ~/models/foo.gguf --ctx 8192 --system "Be brief."
rusllama bench llama3.2:1b --calibrate    # measure real tok/s, correct all estimates
```

Build requirements for the llama.cpp backend: `cmake`, a C/C++ compiler and `clang`/libclang
(Arch: `sudo pacman -S --needed cmake base-devel clang`). The first build compiles llama.cpp
(several minutes). Build without it via `cargo build --no-default-features`.

`--rebench` re-runs the memory bandwidth benchmark (cached in the user cache dir).

## Notes

- Speed is estimated as `bandwidth / active_weights × efficiency` (CPU decoding is
  memory-bandwidth bound). Efficiency depends on SIMD support (AVX-512 / AVX2 / NEON).
- MoE models stream only active experts per token but must hold all weights in RAM.
- `catalog/data/models.json`: architecture numbers come from model configs; the HF
  `repo` / `file_pattern` entries must be verified against the Hugging Face API when
  `pull` is implemented.
- `Cargo.lock` is pinned for older toolchains (rustc 1.75); `cargo update` on a current toolchain is fine.
