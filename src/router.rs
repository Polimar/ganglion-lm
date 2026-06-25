//! Query router (thalamus): decide which somas wake up for a query.
//!
//! Each shard has a domain centroid in the shared TF-IDF space. The router scores
//! the query vector against every centroid and returns the top-k shards whose
//! similarity clears a floor, so unrelated experts stay dormant.

use crate::model::{cosine, Manifest};

/// Minimum cosine similarity for a shard to be considered relevant.
pub const DEFAULT_SIMILARITY_FLOOR: f64 = 1e-6;

/// A routing decision: shard id and its centroid similarity to the query.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Route {
    pub shard_id: u32,
    pub score: f64,
}

/// Routes queries to shards using precomputed centroids.
#[derive(Debug, Clone)]
pub struct Router {
    centroids: Vec<(u32, Vec<f64>)>,
    floor: f64,
}

impl Router {
    pub fn from_manifest(manifest: &Manifest) -> Self {
        let centroids = manifest
            .shards
            .iter()
            .map(|s| (s.shard_id, s.centroid.clone()))
            .collect();
        Self {
            centroids,
            floor: DEFAULT_SIMILARITY_FLOOR,
        }
    }

    pub fn with_floor(mut self, floor: f64) -> Self {
        self.floor = floor;
        self
    }

    /// Top-`k` shards for a vectorized query, sorted by descending similarity.
    /// Shards scoring at or below the floor are excluded (kept dormant).
    pub fn route(&self, query_vec: &[f64], top_k: usize) -> Vec<Route> {
        let mut scored: Vec<Route> = self
            .centroids
            .iter()
            .map(|(id, centroid)| Route {
                shard_id: *id,
                score: cosine(query_vec, centroid),
            })
            .filter(|r| r.score > self.floor)
            .collect();
        scored.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        scored.truncate(top_k.max(1));
        scored
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Manifest, ShardMeta};
    use std::path::PathBuf;

    fn manifest_with(centroids: Vec<(u32, Vec<f64>)>) -> Manifest {
        let shards = centroids
            .into_iter()
            .map(|(id, c)| ShardMeta {
                shard_id: id,
                path: format!("shards/shard_{id:02}.json"),
                size: 1,
                tags: vec![],
                centroid: c,
            })
            .collect();
        Manifest {
            artifact_version: crate::ARTIFACT_VERSION,
            num_shards: 0,
            vocab_dim: 2,
            total_records: 0,
            shards,
            root: PathBuf::new(),
        }
    }

    #[test]
    fn routes_to_closest_shard_first() {
        let m = manifest_with(vec![(0, vec![1.0, 0.0]), (1, vec![0.0, 1.0])]);
        let router = Router::from_manifest(&m);
        let routes = router.route(&[0.9, 0.1], 2);
        assert_eq!(routes[0].shard_id, 0);
        assert!(routes[0].score > routes[1].score);
    }

    #[test]
    fn dormant_shards_are_excluded() {
        let m = manifest_with(vec![(0, vec![1.0, 0.0]), (1, vec![0.0, 1.0])]);
        let router = Router::from_manifest(&m);
        // Query orthogonal to shard 1 -> only shard 0 wakes up.
        let routes = router.route(&[1.0, 0.0], 5);
        assert_eq!(routes.len(), 1);
        assert_eq!(routes[0].shard_id, 0);
    }

    #[test]
    fn top_k_truncates() {
        let m = manifest_with(vec![
            (0, vec![1.0, 0.0]),
            (1, vec![0.7, 0.7]),
            (2, vec![0.5, 0.9]),
        ]);
        let router = Router::from_manifest(&m);
        assert_eq!(router.route(&[1.0, 1.0], 2).len(), 2);
    }
}
