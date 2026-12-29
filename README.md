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
| `server`   | axum: OpenAI-compatible API, embedded web UI, web-search grounding, idle unload | done |

## Usage

### Install prebuilt binaries

Linux x86_64 (with AVX2) users can install both `rusllama` and `agent` without Rust once a release
exists. Elsewhere, including macOS for now, the script builds from source and needs Rust, git, cmake
and clang.

```sh
curl -fsSL https://raw.githubusercontent.com/malvernbright/rusllama/main/install.sh | bash
```

The installer verifies the release archive's SHA-256 before placing binaries in `~/.local/bin`.
Set `RUSLLAMA_INSTALL_DIR` to choose another destination or `RUSLLAMA_VERSION` to install a tagged
release. Add the install directory to `PATH` if your shell does not already include it. New release
archives are published by pushing a `v*` tag.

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

Any single-file GGUF on Hugging Face works as well, then use the printed `repo:file` name:

```sh
rusllama pull owner/Model-GGUF:Q4_K_M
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

### Ask about your code (read-only)

```sh
cd my-project
rusllama code qwen3-4b                       # interactive
rusllama code qwen3-4b -p "Where is main?"   # one question
```

The model can list, read and search files in that folder only. Hidden files such as `.env` are
skipped. It cannot edit or run anything yet.

### Web UI + API

```sh
rusllama serve                       # http://127.0.0.1:8080  (UI at /, API at /v1)
rusllama serve --port 9000 --idle-secs 120 --no-web
```

- **UI**: a single 20 KB HTML file embedded in the binary: chat history (stored in your browser),
  model picker, download manager with progress, settings, "Free memory" button. No framework, no
  build step, no external requests.
- **API**: `GET /v1/models`, `POST /v1/chat/completions` (streaming and not) work with OpenAI clients:
  set the base URL to `http://127.0.0.1:8080/v1`. Extension field `"web_search": true` grounds the answer.
- **Light by design**: nothing is loaded until the first request; the model is unloaded after
  `--idle-secs` (default 300) of inactivity; idle server is ~25 MB RAM and 0% CPU.
- **Current information**: the model is always told today's date. With the *Web search* toggle on,
  the last question is searched, the top pages are read, and the model answers from the results with
  `[1]` citations. Provider: DuckDuckGo by default; set `RUSLLAMA_SEARXNG_URL=https://your-searx` or
  `BRAVE_API_KEY=...` for something sturdier; `--no-web` disables it. If search fails the chat
  continues without it and says so.
- **Security**: binds to 127.0.0.1; rejects foreign `Host`/`Origin` headers (DNS-rebinding and
  cross-site requests); page fetching refuses local/private addresses. There is no authentication,
  so do not expose it with `--host 0.0.0.0` on an untrusted network.

`--rebench` re-runs the memory bandwidth benchmark (cached in the user cache dir).

## Notes

- Speed is estimated as `bandwidth / active_weights × efficiency` (CPU decoding is
  memory-bandwidth bound). Efficiency depends on SIMD support (AVX-512 / AVX2 / NEON).
- MoE models stream only active experts per token but must hold all weights in RAM.
- `catalog/data/models.json`: architecture numbers come from model configs; the HF
  `repo` / `file_pattern` entries must be verified against the Hugging Face API when
  `pull` is implemented.
- `Cargo.lock` is pinned for older toolchains (rustc 1.75); `cargo update` on a current toolchain is fine.
