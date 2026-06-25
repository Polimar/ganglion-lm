//! Cluster lifecycle: generate a deploy map, spawn somas, and run diagnostics.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use anyhow::{bail, Context, Result};
use ganglion::config::{DeployMap, NodeEntry, ROLE_PRIMARY, ROLE_REPLICA};
use ganglion::model::{Manifest, Vocab};
use ganglion::proto::soma_client::SomaClient;
use ganglion::proto::HealthRequest;
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct TopoFile {
    deployment: TopoDeploy,
}

#[derive(Debug, Deserialize)]
struct TopoDeploy {
    shards: u32,
    #[serde(default = "one")]
    replicas: u32,
}

fn one() -> u32 {
    1
}

/// Generate a deploy map from a topology file: one primary + N-1 replicas per
/// shard, each bound to a distinct localhost port starting at `base_port`.
pub fn init(topology: &Path, package: &str, out: &Path, base_port: u16, host: &str) -> Result<()> {
    let raw = std::fs::read_to_string(topology)
        .with_context(|| format!("reading topology {}", topology.display()))?;
    let topo: TopoFile = serde_yaml::from_str(&raw).context("parsing topology YAML")?;
    let shards = topo.deployment.shards;
    let replicas = topo.deployment.replicas.max(1);

    let mut nodes = Vec::new();
    let mut port = base_port;
    for shard_id in 0..shards {
        for replica in 0..replicas {
            nodes.push(NodeEntry {
                shard_id,
                role: if replica == 0 {
                    ROLE_PRIMARY
                } else {
                    ROLE_REPLICA
                }
                .to_string(),
                host: host.to_string(),
                port,
            });
            port = port.checked_add(1).context("ran out of ports")?;
        }
    }

    let map = DeployMap {
        package: package.to_string(),
        nodes,
    };
    map.save(out)?;
    println!(
        "wrote deploy map for {} shards x {} replicas ({} somas) -> {}",
        shards,
        replicas,
        map.nodes.len(),
        out.display()
    );
    Ok(())
}

/// Spawn one `ganglion agent` process per node in the deploy map, logging each
/// soma to `run_dir` and recording PIDs so they can be inspected or stopped.
pub fn deploy(map_path: &Path, run_dir: &Path) -> Result<()> {
    let map = DeployMap::load(map_path)?;
    let package = PathBuf::from(&map.package);
    if !package.join("manifest.json").exists() {
        bail!(
            "package {} has no manifest.json (run export first)",
            package.display()
        );
    }
    std::fs::create_dir_all(run_dir).context("creating run dir")?;
    let exe = std::env::current_exe().context("locating ganglion executable")?;

    let mut pids = Vec::new();
    for node in &map.nodes {
        let log_path = run_dir.join(format!("soma_{}.log", node.port));
        let log = File::create(&log_path)
            .with_context(|| format!("creating log {}", log_path.display()))?;
        let err = log.try_clone().context("cloning log handle")?;
        let child = Command::new(&exe)
            .args([
                "agent",
                "--package",
                &map.package,
                "--shard",
                &node.shard_id.to_string(),
                "--port",
                &node.port.to_string(),
            ])
            .stdout(Stdio::from(log))
            .stderr(Stdio::from(err))
            .spawn()
            .with_context(|| format!("spawning soma for shard {}", node.shard_id))?;
        println!(
            "  spawned shard {} ({}) on {}:{}  pid={}  log={}",
            node.shard_id,
            node.role,
            node.host,
            node.port,
            child.id(),
            log_path.display()
        );
        pids.push(child.id().to_string());
    }

    let pid_file = run_dir.join("somas.pids");
    std::fs::write(&pid_file, pids.join("\n") + "\n").context("writing pid file")?;
    println!(
        "deployed {} somas; pids -> {}",
        map.nodes.len(),
        pid_file.display()
    );
    println!("stop them with: kill $(cat {})", pid_file.display());
    Ok(())
}

/// Validate a package and (optionally) probe every soma's health.
pub async fn doctor(package: &Path, map: Option<&Path>) -> Result<()> {
    let mut ok = true;
    println!("== package: {} ==", package.display());

    let vocab = match Vocab::load(package) {
        Ok(v) => {
            println!("  [ok] vocab.json loaded (dim={})", v.dim());
            Some(v)
        }
        Err(e) => {
            println!("  [FAIL] vocab.json: {e}");
            ok = false;
            None
        }
    };

    match Manifest::load(package) {
        Ok(m) => {
            println!(
                "  [ok] manifest.json: {} shards, {} records, vocab_dim={}",
                m.num_shards, m.total_records, m.vocab_dim
            );
            if let Some(v) = &vocab {
                if v.dim() != m.vocab_dim {
                    println!(
                        "  [FAIL] vocab dim {} != manifest vocab_dim {}",
                        v.dim(),
                        m.vocab_dim
                    );
                    ok = false;
                }
            }
            for s in &m.shards {
                if m.shard_path(s).exists() {
                    println!(
                        "    [ok] shard {:02} ({} records) [{}]",
                        s.shard_id,
                        s.size,
                        s.tags.join(", ")
                    );
                } else {
                    println!(
                        "    [FAIL] shard {:02} file missing: {}",
                        s.shard_id, s.path
                    );
                    ok = false;
                }
            }
        }
        Err(e) => {
            println!("  [FAIL] manifest.json: {e}");
            ok = false;
        }
    }

    match which_python() {
        Some(py) => println!("  [ok] training plane interpreter: {py}"),
        None => println!("  [warn] python3 not found (needed for partition/train/export)"),
    }

    if let Some(map_path) = map {
        println!("== cluster: {} ==", map_path.display());
        let deploy = DeployMap::load(map_path)?;
        for node in &deploy.nodes {
            let endpoint = node.endpoint();
            let probe = async {
                let mut client = SomaClient::connect(endpoint).await.ok()?;
                client
                    .health(HealthRequest {})
                    .await
                    .ok()
                    .map(|r| r.into_inner())
            };
            match tokio::time::timeout(Duration::from_millis(800), probe).await {
                Ok(Some(h)) => println!(
                    "  [ok] {}:{} shard {} ({}) ready, {} records",
                    node.host, node.port, h.shard_id, node.role, h.records
                ),
                _ => {
                    println!(
                        "  [FAIL] {}:{} shard {} ({}) unreachable",
                        node.host, node.port, node.shard_id, node.role
                    );
                    ok = false;
                }
            }
        }
    }

    if ok {
        println!("\ndoctor: all checks passed");
        Ok(())
    } else {
        bail!("doctor: one or more checks failed")
    }
}

fn which_python() -> Option<String> {
    for cand in ["python3", "python"] {
        if Command::new(cand)
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok()
        {
            return Some(cand.to_string());
        }
    }
    None
}
