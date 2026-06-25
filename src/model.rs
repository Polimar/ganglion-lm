//! Shared TF-IDF vector model and artifact loaders.
//!
//! The tokenizer and vectorization here MUST stay byte-for-byte compatible with
//! the Python training plane (`ganglion_train.tokenizer` /
//! `ganglion_train.partition`), otherwise query vectors would not line up with
//! the exported document vectors. The Python test
//! `test_query_vectorization_matches_sklearn` locks that contract.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::Deserialize;

use crate::ARTIFACT_VERSION;

const MIN_TOKEN_LEN: usize = 2;

/// Canonical ganglion tokenizer: lowercase, split on non-ASCII-alphanumerics,
/// drop tokens shorter than [`MIN_TOKEN_LEN`].
pub fn tokenize(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    for ch in text.to_lowercase().chars() {
        if ch.is_ascii_alphanumeric() {
            current.push(ch);
        } else if current.len() >= MIN_TOKEN_LEN {
            tokens.push(std::mem::take(&mut current));
        } else {
            current.clear();
        }
    }
    if current.len() >= MIN_TOKEN_LEN {
        tokens.push(current);
    }
    tokens
}

/// Cosine similarity between two equally-sized vectors. Returns 0.0 if either
/// vector has zero magnitude.
pub fn cosine(a: &[f64], b: &[f64]) -> f64 {
    let mut dot = 0.0;
    let mut na = 0.0;
    let mut nb = 0.0;
    for i in 0..a.len().min(b.len()) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

#[derive(Debug, Deserialize)]
struct VocabFile {
    artifact_version: u32,
    vocab: HashMap<String, usize>,
    idf: Vec<f64>,
}

/// Shared vocabulary + idf weights defining the TF-IDF space.
#[derive(Debug, Clone)]
pub struct Vocab {
    map: HashMap<String, usize>,
    idf: Vec<f64>,
    dim: usize,
}

impl Vocab {
    /// Load `vocab.json` from an artifact directory.
    pub fn load(package: &Path) -> Result<Self> {
        let path = package.join("vocab.json");
        let raw = std::fs::read_to_string(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        let parsed: VocabFile =
            serde_json::from_str(&raw).with_context(|| format!("parsing {}", path.display()))?;
        if parsed.artifact_version != ARTIFACT_VERSION {
            bail!(
                "artifact version mismatch: vocab is v{}, this build expects v{}",
                parsed.artifact_version,
                ARTIFACT_VERSION
            );
        }
        let dim = parsed.idf.len();
        Ok(Self {
            map: parsed.vocab,
            idf: parsed.idf,
            dim,
        })
    }

    /// Dimensionality of the vector space.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Vectorize free text into an L2-normalized TF-IDF vector.
    ///
    /// Mirrors `TfidfVectorizer.transform`: raw term counts multiplied by idf,
    /// then L2 normalization. Out-of-vocabulary tokens are ignored.
    pub fn vectorize(&self, text: &str) -> Vec<f64> {
        let mut vec = vec![0.0f64; self.dim];
        for token in tokenize(text) {
            if let Some(&idx) = self.map.get(&token) {
                vec[idx] += 1.0;
            }
        }
        for (i, value) in vec.iter_mut().enumerate() {
            *value *= self.idf[i];
        }
        let norm = vec.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm > 0.0 {
            for value in vec.iter_mut() {
                *value /= norm;
            }
        }
        vec
    }
}

/// One weighted Q&A record inside a shard, with its precomputed TF-IDF vector.
#[derive(Debug, Clone, Deserialize)]
pub struct Record {
    pub question: String,
    pub answer: String,
    #[serde(default = "default_weight")]
    pub weight: f64,
    #[serde(default)]
    pub tags: Vec<String>,
    pub vector: Vec<f64>,
}

fn default_weight() -> f64 {
    1.0
}

/// A semantic expert: the slice of the corpus assigned to one shard.
#[derive(Debug, Clone, Deserialize)]
pub struct Shard {
    pub shard_id: u32,
    #[serde(default)]
    pub tags: Vec<String>,
    pub centroid: Vec<f64>,
    pub records: Vec<Record>,
}

/// Result of an in-shard nearest-neighbour lookup.
#[derive(Debug, Clone)]
pub struct Match<'a> {
    pub record: &'a Record,
    pub similarity: f64,
}

impl Shard {
    /// Load a shard file (e.g. `shards/shard_00.json`).
    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("reading shard {}", path.display()))?;
        serde_json::from_str(&raw).with_context(|| format!("parsing shard {}", path.display()))
    }

    /// Best matching record for an already-vectorized query, by cosine similarity.
    pub fn best_match(&self, query_vec: &[f64]) -> Option<Match<'_>> {
        self.records
            .iter()
            .map(|record| Match {
                record,
                similarity: cosine(query_vec, &record.vector),
            })
            .max_by(|a, b| {
                a.similarity
                    .partial_cmp(&b.similarity)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    }
}

/// Per-shard routing metadata stored in `manifest.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct ShardMeta {
    pub shard_id: u32,
    pub path: String,
    pub size: usize,
    #[serde(default)]
    pub tags: Vec<String>,
    pub centroid: Vec<f64>,
}

/// Deployable artifact manifest (`manifest.json`).
#[derive(Debug, Clone, Deserialize)]
pub struct Manifest {
    pub artifact_version: u32,
    pub num_shards: u32,
    pub vocab_dim: usize,
    #[serde(default)]
    pub total_records: usize,
    pub shards: Vec<ShardMeta>,
    #[serde(skip)]
    pub root: PathBuf,
}

impl Manifest {
    /// Load `manifest.json` from an artifact directory and validate its version.
    pub fn load(package: &Path) -> Result<Self> {
        let path = package.join("manifest.json");
        let raw = std::fs::read_to_string(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        let mut manifest: Manifest =
            serde_json::from_str(&raw).with_context(|| format!("parsing {}", path.display()))?;
        if manifest.artifact_version != ARTIFACT_VERSION {
            bail!(
                "artifact version mismatch: manifest is v{}, this build expects v{}",
                manifest.artifact_version,
                ARTIFACT_VERSION
            );
        }
        manifest.root = package.to_path_buf();
        Ok(manifest)
    }

    /// Absolute path to a shard's data file.
    pub fn shard_path(&self, meta: &ShardMeta) -> PathBuf {
        self.root.join(&meta.path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenize_matches_python_rule() {
        assert_eq!(
            tokenize("Hello, World! REST-API"),
            ["hello", "world", "rest", "api"]
        );
        assert_eq!(tokenize("a I/O is ok"), ["is", "ok"]);
        assert_eq!(tokenize("PV = nRT v2"), ["pv", "nrt", "v2"]);
        assert!(tokenize("   ?!  ").is_empty());
    }

    #[test]
    fn cosine_basics() {
        assert!((cosine(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-12);
        assert!(cosine(&[1.0, 0.0], &[0.0, 1.0]).abs() < 1e-12);
        assert_eq!(cosine(&[0.0, 0.0], &[1.0, 1.0]), 0.0);
    }

    #[test]
    fn vectorize_is_l2_normalized() {
        let mut map = HashMap::new();
        map.insert("entropy".to_string(), 0usize);
        map.insert("heat".to_string(), 1usize);
        let vocab = Vocab {
            map,
            idf: vec![2.0, 1.5],
            dim: 2,
        };
        let v = vocab.vectorize("entropy entropy heat");
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!((norm - 1.0).abs() < 1e-9);
        // OOV tokens ignored, empty query yields zero vector.
        assert_eq!(vocab.vectorize("nonsense").iter().sum::<f64>(), 0.0);
    }
}
