//! Soma (agent) gRPC server: holds one semantic expert and answers by retrieval.

use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use ganglion::model::{Shard, Vocab};
use ganglion::proto::soma_server::{Soma, SomaServer};
use ganglion::proto::{ActivateRequest, ActivateResponse, HealthRequest, HealthResponse};
use tonic::{Request, Response, Status};

/// gRPC service backing a single shard.
pub struct SomaService {
    vocab: Arc<Vocab>,
    shard: Arc<Shard>,
}

#[tonic::async_trait]
impl Soma for SomaService {
    async fn activate(
        &self,
        request: Request<ActivateRequest>,
    ) -> Result<Response<ActivateResponse>, Status> {
        let query = request.into_inner().query;
        let query_vec = self.vocab.vectorize(&query);

        let response = match self.shard.best_match(&query_vec) {
            Some(m) => ActivateResponse {
                shard_id: self.shard.shard_id,
                answer: m.record.answer.clone(),
                // Synaptic strength = similarity scaled by the record's weight.
                confidence: (m.similarity * m.record.weight) as f32,
                similarity: m.similarity as f32,
                matched_question: m.record.question.clone(),
                tags: m.record.tags.clone(),
            },
            None => ActivateResponse {
                shard_id: self.shard.shard_id,
                ..Default::default()
            },
        };
        Ok(Response::new(response))
    }

    async fn health(
        &self,
        _request: Request<HealthRequest>,
    ) -> Result<Response<HealthResponse>, Status> {
        Ok(Response::new(HealthResponse {
            shard_id: self.shard.shard_id,
            records: self.shard.records.len() as u32,
            ready: true,
        }))
    }
}

/// Load a shard from `package` and serve it on `127.0.0.1:port` until shutdown.
pub async fn run(package: &Path, shard_id: u32, port: u16) -> Result<()> {
    let vocab = Arc::new(Vocab::load(package)?);
    let shard_path = package.join(format!("shards/shard_{shard_id:02}.json"));
    let shard = Shard::load(&shard_path)?;

    if !shard.records.is_empty() && shard.records[0].vector.len() != vocab.dim() {
        bail!(
            "shard {} vector dim {} != vocab dim {}",
            shard_id,
            shard.records[0].vector.len(),
            vocab.dim()
        );
    }
    let records = shard.records.len();
    let service = SomaService {
        vocab,
        shard: Arc::new(shard),
    };

    let addr: SocketAddr = format!("127.0.0.1:{port}")
        .parse()
        .context("invalid address")?;
    tracing::info!(shard_id, records, %addr, "soma online (dormant, awaiting activation)");

    tonic::transport::Server::builder()
        .add_service(SomaServer::new(service))
        .serve(addr)
        .await
        .context("soma gRPC server failed")?;
    Ok(())
}
