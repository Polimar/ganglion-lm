//! `ganglion` — control + inference plane CLI for ganglion-lm.
//!
//! Training-plane stages (`partition`/`train`/`export`) shell out to the Python
//! `ganglion_train` package; the cluster/inference stages are native Rust.

mod agent;
mod cluster;
mod thalamus;

use std::path::PathBuf;
use std::process::{Command, Stdio};

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand};
use ganglion::config::DeployMap;

#[derive(Parser)]
#[command(
    name = "ganglion",
    version,
    about = "Topology-aware distributed LLM (thalamus + somas)."
)]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Cluster the corpus into semantic shards (training plane, Python).
    Partition(PartitionArgs),
    /// Build Phase-A retrieval specialists (training plane, Python).
    Train(TrainArgs),
    /// Assemble a deployable artifact (training plane, Python).
    Export(ExportArgs),
    /// Cluster lifecycle commands.
    Cluster(ClusterArgs),
    /// Spawn one soma process per node in a deploy map.
    Deploy(DeployArgs),
    /// Run a single soma (worker) for one shard. Usually invoked by `deploy`.
    Agent(AgentArgs),
    /// Run the thalamus: OpenAI-compatible API over the deployed somas.
    Serve(ServeArgs),
    /// Validate an artifact package and probe deployed somas.
    Doctor(DoctorArgs),
}

#[derive(Args)]
struct PartitionArgs {
    #[arg(long)]
    data: String,
    #[arg(long)]
    topology: String,
    #[arg(long, default_value = "data/")]
    out: String,
}

#[derive(Args)]
struct TrainArgs {
    /// Training target. Phase A only supports `all`.
    #[arg(default_value = "all")]
    target: String,
    #[arg(long)]
    topology: String,
    #[arg(long, default_value = "data/")]
    data: String,
    #[arg(long, default_value = "checkpoints/")]
    out: String,
}

#[derive(Args)]
struct ExportArgs {
    #[arg(long, default_value = "checkpoints/")]
    checkpoint: String,
    #[arg(long)]
    output: String,
}

#[derive(Args)]
struct ClusterArgs {
    #[command(subcommand)]
    command: ClusterCommand,
}

#[derive(Subcommand)]
enum ClusterCommand {
    /// Generate a deploy map from a topology file.
    Init {
        #[arg(long)]
        topology: PathBuf,
        #[arg(long, default_value = "artifacts/v1")]
        package: String,
        #[arg(long, default_value = "deploy/cluster.yaml")]
        out: PathBuf,
        #[arg(long, default_value_t = 50050)]
        base_port: u16,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
    },
}

#[derive(Args)]
struct DeployArgs {
    #[arg(long)]
    map: PathBuf,
    /// Optional override; the package path is otherwise read from the map.
    #[arg(long)]
    package: Option<String>,
    #[arg(long, default_value = "run/")]
    run_dir: PathBuf,
}

#[derive(Args)]
struct AgentArgs {
    #[arg(long)]
    package: PathBuf,
    #[arg(long)]
    shard: u32,
    #[arg(long)]
    port: u16,
}

#[derive(Args)]
struct ServeArgs {
    #[arg(long)]
    map: PathBuf,
    /// Optional override; the package path is otherwise read from the map.
    #[arg(long)]
    package: Option<String>,
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 11434)]
    port: u16,
    #[arg(long)]
    top_k: Option<usize>,
}

#[derive(Args)]
struct DoctorArgs {
    #[arg(long, default_value = "artifacts/v1")]
    package: PathBuf,
    #[arg(long)]
    map: Option<PathBuf>,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "ganglion=info".into()),
        )
        .init();

    let cli = Cli::parse();
    match cli.command {
        Cmd::Partition(a) => run_python(
            "partition",
            &[
                "--data",
                &a.data,
                "--topology",
                &a.topology,
                "--out",
                &a.out,
            ],
        ),
        Cmd::Train(a) => {
            if a.target != "all" {
                bail!("Phase A only supports `train all` (got `{}`)", a.target);
            }
            run_python(
                "train",
                &[
                    "--topology",
                    &a.topology,
                    "--data",
                    &a.data,
                    "--out",
                    &a.out,
                ],
            )
        }
        Cmd::Export(a) => run_python(
            "export",
            &["--checkpoint", &a.checkpoint, "--output", &a.output],
        ),
        Cmd::Cluster(a) => match a.command {
            ClusterCommand::Init {
                topology,
                package,
                out,
                base_port,
                host,
            } => cluster::init(&topology, &package, &out, base_port, &host),
        },
        Cmd::Deploy(a) => {
            if let Some(pkg) = &a.package {
                // Rewrite the map's package field in-memory if overridden.
                let mut map = DeployMap::load(&a.map)?;
                map.package = pkg.clone();
                let tmp = a.run_dir.join("_deploy.resolved.yaml");
                std::fs::create_dir_all(&a.run_dir).ok();
                map.save(&tmp)?;
                cluster::deploy(&tmp, &a.run_dir)
            } else {
                cluster::deploy(&a.map, &a.run_dir)
            }
        }
        Cmd::Agent(a) => agent::run(&a.package, a.shard, a.port).await,
        Cmd::Serve(a) => {
            let mut deploy = DeployMap::load(&a.map)?;
            if let Some(pkg) = &a.package {
                deploy.package = pkg.clone();
            }
            let package = PathBuf::from(&deploy.package);
            thalamus::run(&package, deploy, &a.host, a.port, a.top_k).await
        }
        Cmd::Doctor(a) => cluster::doctor(&a.package, a.map.as_deref()).await,
    }
}

/// Shell out to the Python training plane (`python3 -m ganglion_train <sub> ...`).
fn run_python(subcommand: &str, args: &[&str]) -> Result<()> {
    let interpreter = ["python3", "python"]
        .into_iter()
        .find(|c| {
            Command::new(c)
                .arg("--version")
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .map(|s| s.success())
                .unwrap_or(false)
        })
        .context("no python interpreter found (install the ganglion-train package)")?;

    let status = Command::new(interpreter)
        .args(["-m", "ganglion_train", subcommand])
        .args(args)
        .status()
        .context("failed to launch ganglion_train")?;
    if !status.success() {
        bail!("ganglion_train {subcommand} failed with status {status}");
    }
    Ok(())
}
