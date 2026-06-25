import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from ganglion_train import export, partition, train
from ganglion_train.io import load_corpus
from ganglion_train.tokenizer import tokenize

REPO = Path(__file__).resolve().parents[2]
CORPUS = REPO / "examples" / "corpus.sample.jsonl"
TOPOLOGY = REPO / "topology" / "topology.6nodes.yaml"


def _vectorize_query(query: str, vocab: dict[str, int], idf: list[float]) -> np.ndarray:
    """Reference implementation that the Rust plane must match exactly."""
    vec = np.zeros(len(idf), dtype=np.float64)
    for tok in tokenize(query):
        idx = vocab.get(tok)
        if idx is not None:
            vec[idx] += 1.0
    vec *= np.array(idf)
    norm = np.linalg.norm(vec)
    return vec / norm if norm else vec


def test_full_pipeline(tmp_path):
    data_dir = tmp_path / "data"
    ckpt_dir = tmp_path / "checkpoints"
    art_dir = tmp_path / "artifacts" / "v1"

    partition.run(str(CORPUS), str(TOPOLOGY), str(data_dir))
    train.run(str(TOPOLOGY), str(data_dir), str(ckpt_dir))
    manifest = export.run(str(ckpt_dir), str(art_dir))

    assert manifest["num_shards"] == 6
    assert (art_dir / "manifest.json").exists()
    assert (art_dir / "vocab.json").exists()

    total = 0
    for shard in manifest["shards"]:
        shard_file = art_dir / shard["path"]
        assert shard_file.exists()
        data = json.loads(shard_file.read_text())
        assert data["shard_id"] == shard["shard_id"]
        total += len(data["records"])
    assert total == len(load_corpus(CORPUS))


def test_query_vectorization_matches_sklearn():
    """Lock the contract used by the Rust router/soma: tf * idf then L2 norm."""
    records = load_corpus(CORPUS)
    texts = [r.text() for r in records]
    vec = TfidfVectorizer(
        tokenizer=tokenize, lowercase=False, token_pattern=None, norm="l2", smooth_idf=True
    )
    vec.fit(texts)
    vocab = {t: int(i) for t, i in vec.vocabulary_.items()}
    idf = vec.idf_.tolist()

    for query in ["What is entropy?", "carbonara recipe please", "rust error handling"]:
        ref = _vectorize_query(query, vocab, idf)
        sk = vec.transform([query]).toarray()[0]
        assert np.allclose(ref, sk, atol=1e-9), query


def test_partition_rejects_too_many_shards():
    records = load_corpus(CORPUS)
    with pytest.raises(ValueError):
        partition.partition_corpus(records, len(records) + 1)
