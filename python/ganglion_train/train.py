"""Phase-A specialist 'training'.

For the MVP each semantic shard becomes a **retrieval specialist**: it keeps its
own slice of the corpus in the shared TF-IDF space and answers by nearest-neighbour
lookup at inference time. 'Training' therefore reduces to grouping records per shard
and computing a domain **centroid** (used by the thalamus router to decide which
somas to wake up). This is intentionally GPU-free; Phase B will swap in real
LoRA/MoE experts behind the same artifact contract.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from .io import read_json, write_json


def _normalize(vec: np.ndarray) -> list[float]:
    """L2-normalize a vector; an all-zero vector stays all-zero."""
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        return [0.0] * len(vec)
    return [round(float(v), 6) for v in (vec / norm)]


def run(topology: str, data: str, out: str) -> dict:
    """CLI entry point for ``ganglion-train train``."""
    partition = read_json(Path(data) / "partition.json")
    num_shards = int(partition["num_shards"])
    dim = len(partition["idf"])

    buckets: dict[int, list[dict]] = {i: [] for i in range(num_shards)}
    for rec in partition["records"]:
        buckets[int(rec["shard_id"])].append(rec)

    out_path = Path(out)
    meta = {
        "artifact_version": partition["artifact_version"],
        "num_shards": num_shards,
        "tokenizer": partition["tokenizer"],
        "vocab": partition["vocab"],
        "idf": partition["idf"],
        "topology": partition.get("topology", {}),
    }
    write_json(out_path / "meta.json", meta)

    for shard_id in range(num_shards):
        members = buckets[shard_id]
        if members:
            mat = np.array([m["vector"] for m in members], dtype=np.float64)
            centroid = _normalize(mat.mean(axis=0))
        else:
            centroid = [0.0] * dim
        tag_counts = Counter(tag for m in members for tag in m["tags"])
        write_json(
            out_path / f"shard_{shard_id:02d}.json",
            {
                "shard_id": shard_id,
                "tags": [t for t, _ in tag_counts.most_common()],
                "centroid": centroid,
                "records": [
                    {
                        "question": m["question"],
                        "answer": m["answer"],
                        "weight": m["weight"],
                        "tags": m["tags"],
                        "vector": m["vector"],
                    }
                    for m in members
                ],
            },
        )
        print(
            f"trained shard {shard_id:02d}: {len(members)} records, "
            f"top tags={[t for t, _ in tag_counts.most_common(3)]}"
        )
    print(f"checkpoints written to {out_path}/")
    return meta
