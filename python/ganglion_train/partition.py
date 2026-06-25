"""Semantic partitioner.

Fits a shared TF-IDF vector space over the whole corpus, then clusters records
into ``topology.deployment.shards`` semantic buckets with K-Means. The output is a
self-contained ``partition.json`` that downstream steps (train/export) reuse so the
vocabulary and idf weights stay identical across the pipeline.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from . import ARTIFACT_VERSION
from .io import Record, Topology, load_corpus, load_topology, write_json
from .tokenizer import TOKENIZER_SPEC, tokenize

# Deterministic clustering keeps artifacts reproducible across runs.
_RANDOM_STATE = 42


def partition_corpus(records: list[Record], num_shards: int) -> tuple[dict, np.ndarray]:
    """Partition ``records`` into ``num_shards`` semantic buckets.

    Returns the serializable partition dict and the dense TF-IDF matrix.
    """
    if num_shards < 1:
        raise ValueError("num_shards must be >= 1")
    if num_shards > len(records):
        raise ValueError(
            f"cannot create {num_shards} shards from {len(records)} records; "
            "add more data or reduce topology.deployment.shards"
        )

    texts = [r.text() for r in records]
    vectorizer = TfidfVectorizer(
        tokenizer=tokenize,
        lowercase=False,
        token_pattern=None,
        norm="l2",
        smooth_idf=True,
        sublinear_tf=False,
    )
    matrix = vectorizer.fit_transform(texts).toarray().astype(np.float64)

    if num_shards == 1:
        labels = np.zeros(len(records), dtype=int)
    else:
        kmeans = KMeans(n_clusters=num_shards, random_state=_RANDOM_STATE, n_init=10)
        labels = kmeans.fit_predict(matrix)

    vocab = {tok: int(idx) for tok, idx in vectorizer.vocabulary_.items()}
    idf = vectorizer.idf_.astype(float).tolist()

    partition = {
        "artifact_version": ARTIFACT_VERSION,
        "num_shards": num_shards,
        "tokenizer": TOKENIZER_SPEC,
        "vocab": vocab,
        "idf": idf,
        "records": [
            {
                "shard_id": int(labels[i]),
                "question": r.question,
                "answer": r.answer,
                "weight": r.weight,
                "tags": r.tags,
                "vector": [round(float(v), 6) for v in matrix[i]],
            }
            for i, r in enumerate(records)
        ],
    }
    return partition, matrix


def run(data: str, topology: str, out: str) -> dict:
    """CLI entry point for ``ganglion-train partition``."""
    topo: Topology = load_topology(topology)
    records = load_corpus(data)
    partition, _ = partition_corpus(records, topo.shards)
    partition["topology"] = topo.raw

    out_path = Path(out)
    write_json(out_path / "partition.json", partition)

    sizes: dict[int, int] = {}
    for rec in partition["records"]:
        sizes[rec["shard_id"]] = sizes.get(rec["shard_id"], 0) + 1
    print(
        f"partitioned {len(records)} records into {topo.shards} shards "
        f"(vocab={len(partition['vocab'])}) -> {out_path / 'partition.json'}"
    )
    for shard_id in range(topo.shards):
        print(f"  shard {shard_id:02d}: {sizes.get(shard_id, 0)} records")
    return partition
