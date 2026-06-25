# AGENTS.md

## Cursor Cloud specific instructions

### Repository nature
`ganglion-lm` is currently a **documentation-only repository** (see the status note at the top of `README.md`). There is **no Rust/Python source, no CLI, no build system, and no package manifests** yet. The only tracked content is:

- `README.md` — architecture spec
- `LICENSE`
- `topology/topology.6nodes.yaml`, `topology/topology.24nodes-ha.yaml` — reference cluster topologies
- `examples/corpus.sample.jsonl` — sample weighted Q&A training corpus

The `ganglion` CLI, the `ganglion-*` Rust crates, and the Python training pipeline referenced in `README.md` ("Planned workflow") **do not exist in the codebase**. Do not attempt `cargo build` or `pip install -e .` — there is nothing to build.

### Build / lint / test / run
There is nothing to build, lint, run, or test in the conventional sense. No application or service can be started today. The only meaningful validation is confirming the data/config files are well-formed and schema-conformant:

- Topology files are plain YAML (parse with PyYAML; `deployment.shards * deployment.replicas <= deployment.total_nodes`).
- `examples/corpus.sample.jsonl` is JSONL where every record has `question` (str), `answer` (str), `weight` (number), `tags` (list[str]).

A one-shot validation of both is the closest thing to a "hello world" for this repo.

### Toolchain available in the VM
`python3` (3.12, with PyYAML), `node` (22), and `cargo` (1.83) are preinstalled. Keep these in mind once real source code lands; until then the update script is effectively a no-op because there are no dependencies to install.

### When real code is added
Once Rust/Python sources and manifests (`Cargo.toml`, `pyproject.toml`/`requirements.txt`) are committed, the update script should be expanded to fetch/install those dependencies, and this section should be updated with the actual build/run/test commands.
