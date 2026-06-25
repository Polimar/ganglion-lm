# AGENTS.md

## Cursor Cloud specific instructions

### Repository shape
Two planes, one repo:

- **Training plane** — Python package in [`python/`](python/) (`ganglion_train`):
  `partition` → `train` → `export`. Turns a weighted Q&A JSONL corpus into a
  deployable artifact (`artifacts/v1/`). Run as `python3 -m ganglion_train <cmd>`.
- **Control/inference plane** — Rust binary `ganglion` at the repo root (`src/`,
  `Cargo.toml`): gRPC **somas** (`agent`), the **thalamus** router + OpenAI API
  (`serve`), plus `cluster init`/`deploy`/`doctor`. The unified `ganglion`
  CLI's `partition`/`train`/`export` subcommands shell out to the Python module
  (`python3 -m ganglion_train`), so the Python package must be importable.

The full workflow (build → install → partition/train/export → cluster
init/deploy/doctor → serve → curl) is documented in `README.md` (Quickstart);
don't duplicate those commands here.

### Build / lint / test
- Rust: `cargo build`, `cargo clippy --all-targets -- -D warnings`, `cargo test`.
- Python: `python3 -m ruff check python`, `python3 -m pytest python`.

### Toolchain (non-obvious)
- Rust is pinned via `rust-toolchain.toml` to **1.96.0**. This is required:
  several transitive deps (hashbrown, clap_lex, getrandom, …) need the
  `edition2024` cargo feature, which the VM's default 1.83 toolchain rejects.
  rustup auto-installs the pinned toolchain on the first `cargo` call (needs
  network the first time).
- gRPC codegen uses a **vendored `protoc`** (`protoc-bin-vendored` in `build.rs`),
  so no system protobuf compiler is needed.
- The training plane is installed into the system interpreter with
  `pip install --break-system-packages` (PEP 668). The `ganglion-train` console
  script lands in `~/.local/bin` (often off `PATH`); prefer `python3 -m ganglion_train`.

### Running the cluster (non-obvious gotchas)
- `ganglion deploy` spawns one soma **process per node**; they reparent to init
  and **persist across shell commands**. PIDs are written to `run/somas.pids`.
  Stop them with `kill $(cat run/somas.pids)`. Never use `pkill -f`.
- Default soma base port is `50050`. On this VM **ports 50050–50055 can be taken
  by other processes** (50052 was reliably occupied during setup). If `doctor`
  reports a soma unreachable with `Address already in use`, re-run
  `ganglion cluster init ... --base-port 51000` and redeploy on a free range.
- The thalamus is long-running; start `ganglion serve` in a tmux session (or
  background) so it survives across commands. Default API port is `11434`.
- Cross-plane consistency: the Rust query vectorizer must match sklearn exactly
  (tf × idf, L2-norm, shared `[a-z0-9]+` tokenizer). The contract is locked by
  `python/tests/test_pipeline.py::test_query_vectorization_matches_sklearn` and
  the Rust `tokenize_matches_python_rule` test — keep them in sync if you touch
  tokenization or TF-IDF settings.
- `artifacts/`, `checkpoints/`, `data/`, and `run/` are generated and gitignored;
  `Cargo.lock` is committed.
