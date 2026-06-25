//! End-to-end loader/routing contract test against an on-disk artifact in the
//! exact JSON layout produced by the Python training plane.

use std::fs;
use std::path::PathBuf;

use ganglion::model::{Manifest, Shard, Vocab};
use ganglion::router::Router;

fn write(path: &PathBuf, body: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, body).unwrap();
}

fn fixture() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ganglion-it-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);

    write(
        &dir.join("vocab.json"),
        r#"{
            "artifact_version": 1,
            "tokenizer": {"kind": "ascii_alnum", "min_token_len": 2},
            "vocab": {"entropy": 0, "rust": 1},
            "idf": [1.0, 1.0]
        }"#,
    );
    write(
        &dir.join("manifest.json"),
        r#"{
            "artifact_version": 1,
            "num_shards": 2,
            "vocab_dim": 2,
            "total_records": 2,
            "shards": [
                {"shard_id": 0, "path": "shards/shard_00.json", "size": 1, "tags": ["physics"], "centroid": [1.0, 0.0]},
                {"shard_id": 1, "path": "shards/shard_01.json", "size": 1, "tags": ["rust"], "centroid": [0.0, 1.0]}
            ]
        }"#,
    );
    write(
        &dir.join("shards/shard_00.json"),
        r#"{
            "shard_id": 0, "tags": ["physics"], "centroid": [1.0, 0.0],
            "records": [{"question": "what is entropy", "answer": "disorder", "weight": 1.0, "tags": ["physics"], "vector": [1.0, 0.0]}]
        }"#,
    );
    write(
        &dir.join("shards/shard_01.json"),
        r#"{
            "shard_id": 1, "tags": ["rust"], "centroid": [0.0, 1.0],
            "records": [{"question": "rust errors", "answer": "use Result", "weight": 1.0, "tags": ["rust"], "vector": [0.0, 1.0]}]
        }"#,
    );
    dir
}

#[test]
fn loads_artifact_and_routes_end_to_end() {
    let dir = fixture();
    let vocab = Vocab::load(&dir).unwrap();
    assert_eq!(vocab.dim(), 2);

    let manifest = Manifest::load(&dir).unwrap();
    assert_eq!(manifest.num_shards, 2);

    let router = Router::from_manifest(&manifest);
    let query_vec = vocab.vectorize("entropy entropy");
    let routes = router.route(&query_vec, 2);

    // The physics shard (0) must win; the rust shard (1) stays dormant.
    assert_eq!(routes[0].shard_id, 0);
    assert!(routes.iter().all(|r| r.shard_id != 1));

    let meta = manifest.shards.iter().find(|s| s.shard_id == 0).unwrap();
    let shard = Shard::load(&manifest.shard_path(meta)).unwrap();
    let best = shard.best_match(&query_vec).unwrap();
    assert_eq!(best.record.answer, "disorder");
    assert!((best.similarity - 1.0).abs() < 1e-9);

    fs::remove_dir_all(&dir).ok();
}

#[test]
fn rejects_wrong_artifact_version() {
    let dir = std::env::temp_dir().join(format!("ganglion-itbad-{}", std::process::id()));
    write(
        &dir.join("vocab.json"),
        r#"{"artifact_version": 99, "vocab": {}, "idf": []}"#,
    );
    assert!(Vocab::load(&dir).is_err());
    fs::remove_dir_all(&dir).ok();
}
