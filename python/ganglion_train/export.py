"""Topology-aware shard exporter.

Assembles the trained checkpoints into the deployable artifact consumed by the
Rust control/inference plane (`ganglion serve` / `ganglion agent`).
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path

from .io import read_json, write_json


def run(checkpoint: str, output: str) -> dict:
    """CLI entry point for ``ganglion-train export``."""
    ckpt = Path(checkpoint)
    meta = read_json(ckpt / "meta.json")
    num_shards = int(meta["num_shards"])
    out_path = Path(output)

    # Shared TF-IDF space: vocabulary + idf + tokenizer rule.
    write_json(
        out_path / "vocab.json",
        {
            "artifact_version": meta["artifact_version"],
            "tokenizer": meta["tokenizer"],
            "vocab": meta["vocab"],
            "idf": meta["idf"],
        },
    )

    shard_meta = []
    total_records = 0
    for shard_id in range(num_shards):
        shard = read_json(ckpt / f"shard_{shard_id:02d}.json")
        rel = f"shards/shard_{shard_id:02d}.json"
        write_json(out_path / rel, shard)
        total_records += len(shard["records"])
        shard_meta.append(
            {
                "shard_id": shard_id,
                "path": rel,
                "size": len(shard["records"]),
                "tags": shard["tags"],
                "centroid": shard["centroid"],
            }
        )

    manifest = {
        "artifact_version": meta["artifact_version"],
        "created_at": _dt.datetime.now(_dt.UTC).isoformat(),
        "num_shards": num_shards,
        "vocab_dim": len(meta["idf"]),
        "total_records": total_records,
        "model": meta.get("topology", {}).get("model", {}),
        "tokenizer": meta["tokenizer"],
        "vocab_path": "vocab.json",
        "shards": shard_meta,
    }
    write_json(out_path / "manifest.json", manifest)

    print(f"exported {num_shards} shards ({total_records} records) -> {out_path}/")
    print(f"  manifest: {out_path / 'manifest.json'}")
    print(f"  vocab:    {out_path / 'vocab.json'} (dim={manifest['vocab_dim']})")
    return manifest
