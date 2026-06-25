# ganglion-train

Python **training plane** for [ganglion-lm](../README.md). It turns a weighted Q&A
corpus into a topology-aware, deployable artifact that the Rust control/inference
plane (`ganglion`) can serve.

This is the **Phase A (MVP)** implementation from the project roadmap: instead of
training six LoRA specialists on a GPU, each semantic shard becomes a lightweight
**retrieval specialist** built on a shared TF-IDF vector space. This makes the full
distributed pipeline runnable end-to-end on consumer hardware with no GPU, while
keeping the exact same topology, routing, and synaptic-merge semantics described in
the architecture spec.

## Install

```bash
cd python
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
```

## Pipeline

```bash
# 1. Partition the corpus into N semantic shards (N = topology.deployment.shards)
ganglion-train partition --data ../examples/corpus.sample.jsonl \
    --topology ../topology/topology.6nodes.yaml --out data/

# 2. Build the per-shard retrieval specialists (Phase A)
ganglion-train train --topology ../topology/topology.6nodes.yaml --data data/ --out checkpoints/

# 3. Export a deployable artifact for the Rust plane
ganglion-train export --checkpoint checkpoints/ --output ../artifacts/v1/
```

The same three steps are exposed through the unified `ganglion` CLI
(`ganglion partition|train|export`), which shells out to this package.

## Artifact layout (`artifacts/v1/`)

```
manifest.json     # topology, shard centroids + tags, routing metadata
vocab.json        # shared TF-IDF vocabulary + idf weights + tokenizer rule
shards/
  shard_00.json   # one semantic expert: its Q&A records + dense TF-IDF vectors
  ...
```

The tokenizer is intentionally simple (`[a-z0-9]+`, drop tokens shorter than 2 chars)
so the Rust plane can reproduce query vectors **exactly** without an ML runtime.
