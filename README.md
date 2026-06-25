# ganglion-lm

**Topology-aware distributed LLM — every node is a neuron.**

> **Status: Phase A MVP.** The full pipeline is runnable end-to-end on consumer
> hardware with **no GPU**: a Python training plane partitions a corpus into
> semantic shards and exports a deployable artifact, and a Rust control/inference
> plane (`ganglion`) serves it through gRPC somas behind an OpenAI-compatible API.
> Phase A experts are TF-IDF **retrieval specialists**; Phase B will swap in real
> LoRA/MoE experts behind the same artifact contract. See [Quickstart](#quickstart)
> and [Roadmap](#roadmap).

ganglion-lm is an open-source platform to **train, export, and serve** language models distributed across consumer machines. Unlike classic pipeline parallelism (every layer on every query), ganglion-lm trains **semantic experts** that activate only when a question matches their competence zone.

The command-line tool will be named `ganglion` (Rust crates `ganglion-*`). This project is **not affiliated** with the PyPI package [`ganglion`](https://termo.ai/skills/ganglion) (Bittensor mining).

---

## Why ganglion-lm

Standard autoregressive LLMs are not designed for intelligent distribution on modest PCs. Splitting a model by layer forces **every node to participate in every response**. ganglion-lm inverts that:

| Traditional approach | ganglion-lm |
|---------------------|-------------|
| Shard by layer (Petals-style) | Shard by **semantic domain** |
| All nodes active per token | Only **relevant somas** wake up |
| Monolithic training, deploy as afterthought | **Topology declared before training** |
| HA bolted on later | **Myelin replication** in the design |

Each PC is a **soma**: it holds a specialized expert in RAM and stays dormant until the **thalamus** (master node) routes a query to it.

---

## How it works

```
                    ┌─────────────────────────┐
                    │  Thalamus (master)      │
                    │  Query router           │
                    │  OpenAI-compatible API  │
                    └───────────┬─────────────┘
                                │
          ┌─────────────────────┼─────────────────────┐
          │                     │                     │
    ┌─────▼─────┐        ┌──────▼──────┐       ┌──────▼──────┐
    │ Soma 0    │        │ Soma 2      │       │ Soma 5      │
    │ (sleep)   │        │ (ACTIVE)    │       │ (ACTIVE)    │
    └───────────┘        └─────────────┘       └─────────────┘
```

1. **Training** — Q&A corpus partitioned into equidistant semantic buckets; MoE training with domain experts and a supervised router; export into N shards + manifest.
2. **Deploy** — Each soma receives a weight package (`shard_i/`); optional 4× replication for HA (24 PCs, 6 logical shards).
3. **Inference** — Query router activates top-k somas; parallel forward; synaptic merge of logits; stream to client.

### Training phases

| Phase | Goal | Approach |
|-------|------|----------|
| **Phase A** (MVP) | Validate routing + distributed inference fast | 6 independent LoRA specialists + query router |
| **Phase B** | Unified native model | Shared trunk + 6-expert MoE + topology-aware export |

---

## Architecture

```mermaid
flowchart TB
    subgraph training [TrainingPlane_Python]
        Topology[topology.yaml]
        Partition[SemanticPartitioner]
        Train[MoETrainer]
        Export[ShardExporter]
    end

    subgraph control [ControlPlane_Rust]
        CLI[ganglion-cli]
        Master[ganglion-master]
        Agent[ganglion-agent]
    end

    subgraph infer [InferencePlane]
        API[OpenAI_API]
        Router[QueryRouter]
        Merge[SynapseMerge]
    end

    Topology --> Partition --> Train --> Export
    Export --> Agent
    CLI --> Master --> Agent
    API --> Router --> Agent
    Agent --> Merge --> API
```

### Neuron metaphor

| Biology | Software |
|---------|----------|
| Soma | Worker node with expert weights |
| Dendrite | gRPC in — hidden state + synaptic weight |
| Axon | gRPC out — logits to merge |
| Synapse | Weighted merge of active experts |
| Thalamus | Master — routing, cluster, API |
| Myelin | Shard replica for fallback |
| Engram | Data bucket + local semantic index |

---

## Stack

| Layer | Technology |
|-------|------------|
| Cluster, agent, CLI, API | **Rust** (tokio, tonic, axum) |
| Training, partition, export | **Python** (PyTorch, HuggingFace, PEFT) |
| Weight format | safetensors |
| Node communication | gRPC |
| External API | OpenAI-compatible (`/v1/chat/completions`) |

Heavy training runs on a **single GPU node**; consumer nodes (e.g. 6× i3, 16 GB RAM, no GPU) handle **inference** and data storage.

---

## Hardware requirements

### Soma (inference node)
- x64 CPU, **16 GB RAM** recommended
- 10 GB free disk for shard + cache
- Windows 10+ or Linux (Ubuntu 22+)
- Stable LAN (Gigabit)

### Training node (GPU)
- NVIDIA GPU with 12+ GB VRAM recommended
- Python 3.11+, CUDA, PyTorch

### Reference clusters
- **6 nodes** — 6 shards, 1 replica each → see [`topology/topology.6nodes.yaml`](topology/topology.6nodes.yaml)
- **24 nodes** — 6 shards × 4 replicas (HA) → see [`topology/topology.24nodes-ha.yaml`](topology/topology.24nodes-ha.yaml)

---

## Quickstart

**One command** (build + install + train + deploy a local 6-soma cluster):

```bash
git clone https://github.com/Polimar/ganglion-lm.git
cd ganglion-lm
./scripts/setup.sh                 # set GANGLION_BASE_PORT=51000 if 50050+ is busy
# then start the API:
./target/release/ganglion serve --map deploy/6nodes.yaml --host 0.0.0.0 --port 11434
# stop the cluster later: ./scripts/teardown.sh
```

<details>
<summary>Or run each step manually</summary>

```bash
git clone https://github.com/Polimar/ganglion-lm.git
cd ganglion-lm

# 1. Build the control/inference plane (Rust). The pinned toolchain auto-installs.
cargo build --release
export PATH="$PWD/target/release:$PATH"

# 2. Install the training plane (Python).
pip install -e "./python[dev]"      # add --break-system-packages on PEP-668 systems

# 3. Train: partition the corpus, build retrieval specialists, export an artifact.
ganglion partition --data examples/corpus.sample.jsonl --topology topology/topology.6nodes.yaml --out data/
ganglion train all  --topology topology/topology.6nodes.yaml --data data/ --out checkpoints/
ganglion export     --checkpoint checkpoints/ --output artifacts/v1/

# 4. Stand up the cluster: 6 somas + the thalamus.
ganglion cluster init --topology topology/topology.6nodes.yaml --package artifacts/v1 --out deploy/6nodes.yaml
ganglion deploy --map deploy/6nodes.yaml          # spawns one soma process per node
ganglion doctor --package artifacts/v1 --map deploy/6nodes.yaml
ganglion serve  --map deploy/6nodes.yaml --host 0.0.0.0 --port 11434

# 5. Ask a question through the OpenAI-compatible API.
curl -s localhost:11434/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is entropy in thermodynamics?"}]}' | jq
```

</details>

The response carries a `ganglion` extension showing which somas fired:

```json
{
  "choices": [{"message": {"role": "assistant",
    "content": "Entropy measures the disorder or number of microstates ..."}}],
  "ganglion": {"winner_shard": 1, "confidence": 0.58,
    "activated": [{"shard_id": 1, "confidence": 0.58}, {"shard_id": 3, "confidence": 0.13}]}
}
```

The training plane (`partition`/`train`/`export`) is Python and lives in
[`python/`](python/); the cluster/inference plane is the Rust `ganglion` binary
(see [`src/`](src/)). The unified CLI shells out to Python for the training steps.

---

## Training data format

```jsonl
{"question": "What is entropy?", "answer": "...", "weight": 1.0, "tags": ["physics"]}
{"question": "Carbonara recipe", "answer": "...", "weight": 0.8, "tags": ["cooking"]}
```

The partitioner assigns `shard_id` automatically during equidistant semantic clustering.

---

## High availability

With 24 PCs and 6 logical shards, each shard has **1 primary + 3 replicas**. If a soma does not respond within 500 ms, the thalamus routes to a myelin replica. If all replicas of a shard are down, controlled degradation routes to a semantically adjacent shard or trunk-only mode.

---

## Roadmap

- [x] Architectural design and neuron paradigm
- [x] v0.1 — Rust cluster (agent, master/thalamus, cli, doctor)
- [x] v0.2 — Semantic partition + data manifest
- [x] v0.3 — Phase A: retrieval specialists + query router
- [x] v0.4 — Distributed inference + OpenAI API
- [ ] v0.5 — Phase B: unified MoE + shard export (real weights / safetensors)
- [~] v0.6 — HA replicas + fallback (graceful degradation implemented; replica routing pending Phase B weights)

---

## Prior art

ganglion-lm is **not** a fork of these projects; it builds on and differs from them:

| Project | What it does | Difference |
|---------|--------------|------------|
| [Petals](https://github.com/bigscience-workshop/petals) | Layer pipeline inference over P2P | Semantic shards + query-level routing |
| [Branch-Train-MiX](https://openreview.net/forum?id=nqLAuMOF6n) | Parallel expert training + MoE | Deploy product + HA + control plane |
| [College of Experts](https://github.com/JThomas-CoE/College-of-Experts-AI) | Task-level experts on consumer HW | Native topology-aware training |
| [ganglion (PyPI)](https://termo.ai/skills/ganglion) | Bittensor mining | **Not affiliated** |

---

## Contributing

Issues and PRs are welcome. For significant architectural changes, open a discussion first.

## License

Apache-2.0 — see [LICENSE](LICENSE).

## Citation

```bibtex
@software{ganglion_lm2026,
  title = {ganglion-lm: Topology-Aware Distributed LLM Platform},
  author = {Polimar},
  year = {2026},
  url = {https://github.com/Polimar/ganglion-lm}
}
```

---

<p align="center">
  <sub>Not affiliated with Bittensor Ganglion, Petals, DeepSeek Engram, or QVAC.</sub>
</p>
