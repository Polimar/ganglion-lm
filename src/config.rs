//! Deployment map: which soma (shard + replica) runs on which host:port.

use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

/// Role of a soma within its shard's replica group.
pub const ROLE_PRIMARY: &str = "primary";
pub const ROLE_REPLICA: &str = "replica";

/// One soma instance in the cluster.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeEntry {
    pub shard_id: u32,
    /// `primary` or `replica` (myelin fallback).
    pub role: String,
    pub host: String,
    pub port: u16,
}

impl NodeEntry {
    pub fn endpoint(&self) -> String {
        format!("http://{}:{}", self.host, self.port)
    }

    pub fn is_primary(&self) -> bool {
        self.role == ROLE_PRIMARY
    }
}

/// A full cluster deployment map (`deploy.yaml`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeployMap {
    /// Path to the artifact package the cluster serves.
    pub package: String,
    pub nodes: Vec<NodeEntry>,
}

impl DeployMap {
    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("reading deploy map {}", path.display()))?;
        serde_yaml::from_str(&raw).with_context(|| format!("parsing deploy map {}", path.display()))
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).ok();
        }
        let yaml = serde_yaml::to_string(self).context("serializing deploy map")?;
        std::fs::write(path, yaml).with_context(|| format!("writing {}", path.display()))?;
        Ok(())
    }

    /// All somas for a shard, primary first then replicas (myelin fallback order).
    pub fn nodes_for_shard(&self, shard_id: u32) -> Vec<&NodeEntry> {
        let mut nodes: Vec<&NodeEntry> = self
            .nodes
            .iter()
            .filter(|n| n.shard_id == shard_id)
            .collect();
        nodes.sort_by_key(|n| if n.is_primary() { 0 } else { 1 });
        nodes
    }
}
