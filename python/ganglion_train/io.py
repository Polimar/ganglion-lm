"""Corpus and topology I/O helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Record:
    """A single weighted Q&A example from the training corpus."""

    question: str
    answer: str
    weight: float = 1.0
    tags: list[str] = field(default_factory=list)

    def text(self) -> str:
        """Concatenated text used for vectorization (question + answer)."""
        return f"{self.question} {self.answer}"


@dataclass
class Topology:
    """Subset of a ``topology.yaml`` relevant to the training plane."""

    shards: int
    replicas: int
    total_nodes: int
    min_nodes: int
    model: dict[str, Any]
    raw: dict[str, Any]


def load_corpus(path: str | Path) -> list[Record]:
    """Load a weighted Q&A corpus from a JSONL file.

    Raises ``ValueError`` with the offending line number on malformed input.
    """
    path = Path(path)
    records: list[Record] = []
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON ({exc})") from exc
            for required in ("question", "answer"):
                if required not in obj or not isinstance(obj[required], str):
                    raise ValueError(f"{path}:{lineno}: missing/invalid '{required}'")
            records.append(
                Record(
                    question=obj["question"],
                    answer=obj["answer"],
                    weight=float(obj.get("weight", 1.0)),
                    tags=list(obj.get("tags", [])),
                )
            )
    if not records:
        raise ValueError(f"{path}: corpus is empty")
    return records


def load_topology(path: str | Path) -> Topology:
    """Load deployment + model metadata from a topology YAML file."""
    path = Path(path)
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict) or "deployment" not in raw:
        raise ValueError(f"{path}: missing 'deployment' section")
    dep = raw["deployment"]
    return Topology(
        shards=int(dep["shards"]),
        replicas=int(dep.get("replicas", 1)),
        total_nodes=int(dep.get("total_nodes", dep["shards"])),
        min_nodes=int(dep.get("min_nodes", dep["shards"])),
        model=dict(raw.get("model", {})),
        raw=raw,
    )


def write_json(path: str | Path, payload: Any) -> None:
    """Write ``payload`` as UTF-8 JSON, creating parent directories."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.write("\n")


def read_json(path: str | Path) -> Any:
    """Read a JSON document."""
    with Path(path).open(encoding="utf-8") as fh:
        return json.load(fh)
