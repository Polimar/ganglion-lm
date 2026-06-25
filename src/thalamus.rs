//! Thalamus (master): query router + OpenAI-compatible HTTP API.
//!
//! On each chat request the thalamus vectorizes the prompt, asks the [`Router`]
//! which shards are relevant, wakes the corresponding somas over gRPC (with a
//! myelin-replica fallback and a hard per-call timeout), and runs the synaptic
//! merge to produce a single answer.

use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use axum::extract::State;
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router as AxumRouter};
use ganglion::config::DeployMap;
use ganglion::merge::{synaptic_merge, ExpertReply};
use ganglion::model::{Manifest, Vocab};
use ganglion::proto::soma_client::SomaClient;
use ganglion::proto::ActivateRequest;
use ganglion::router::Router;
use serde::{Deserialize, Serialize};

/// Hard per-soma deadline, mirroring the HA spec (`inference_timeout_ms: 500`).
const SOMA_TIMEOUT: Duration = Duration::from_millis(500);
const DEFAULT_TOP_K: usize = 2;

/// Shared, read-only thalamus state.
pub struct Thalamus {
    vocab: Vocab,
    router: Router,
    deploy: DeployMap,
    model_name: String,
    top_k: usize,
}

impl Thalamus {
    pub fn load(package: &Path, deploy: DeployMap, top_k: usize) -> Result<Self> {
        let vocab = Vocab::load(package)?;
        let manifest = Manifest::load(package)?;
        let router = Router::from_manifest(&manifest);
        let model_name = format!("ganglion-{}shards", manifest.num_shards);
        Ok(Self {
            vocab,
            router,
            deploy,
            model_name,
            top_k,
        })
    }

    /// Ask one shard's somas (primary then replicas) for an answer.
    async fn activate_shard(&self, shard_id: u32, query: &str) -> Option<ExpertReply> {
        for node in self.deploy.nodes_for_shard(shard_id) {
            let endpoint = node.endpoint();
            let query = query.to_string();
            let call = async {
                let mut client = SomaClient::connect(endpoint).await.ok()?;
                let resp = client
                    .activate(ActivateRequest { query, top_k: 1 })
                    .await
                    .ok()?
                    .into_inner();
                Some(resp)
            };
            match tokio::time::timeout(SOMA_TIMEOUT, call).await {
                Ok(Some(resp)) if resp.confidence > 0.0 => {
                    return Some(ExpertReply {
                        shard_id: resp.shard_id,
                        answer: resp.answer,
                        confidence: resp.confidence as f64,
                        similarity: resp.similarity as f64,
                        matched_question: resp.matched_question,
                        tags: resp.tags,
                    });
                }
                Ok(Some(_)) => return None, // soma answered but with no match
                Ok(None) | Err(_) => {
                    tracing::warn!(shard_id, role = %node.role, "soma unreachable, trying fallback");
                    continue;
                }
            }
        }
        None
    }

    /// Full inference path for one prompt.
    async fn infer(&self, prompt: &str, top_k: usize) -> Option<ganglion::merge::Merged> {
        let query_vec = self.vocab.vectorize(prompt);
        let routes = self.router.route(&query_vec, top_k);
        let mut replies = Vec::new();
        for route in routes {
            if let Some(reply) = self.activate_shard(route.shard_id, prompt).await {
                replies.push(reply);
            }
        }
        synaptic_merge(replies)
    }
}

// ---- OpenAI-compatible wire types ------------------------------------------

#[derive(Debug, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Deserialize)]
pub struct ChatRequest {
    #[serde(default)]
    pub model: String,
    pub messages: Vec<ChatMessage>,
    /// ganglion extension: override the number of shards to activate.
    #[serde(default)]
    pub top_k: Option<usize>,
}

#[derive(Debug, Serialize)]
struct RespMessage {
    role: String,
    content: String,
}

#[derive(Debug, Serialize)]
struct Choice {
    index: u32,
    message: RespMessage,
    finish_reason: String,
}

#[derive(Debug, Serialize)]
struct Usage {
    prompt_tokens: u32,
    completion_tokens: u32,
    total_tokens: u32,
}

#[derive(Debug, Serialize)]
struct ActivatedExpert {
    shard_id: u32,
    confidence: f64,
    similarity: f64,
    matched_question: String,
    tags: Vec<String>,
}

#[derive(Debug, Serialize)]
struct GanglionMeta {
    winner_shard: Option<u32>,
    confidence: f64,
    activated: Vec<ActivatedExpert>,
}

#[derive(Debug, Serialize)]
struct ChatResponse {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<Choice>,
    usage: Usage,
    /// Non-standard extension exposing which somas fired.
    ganglion: GanglionMeta,
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn last_user_prompt(messages: &[ChatMessage]) -> Option<&str> {
    messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .or_else(|| messages.last())
        .map(|m| m.content.as_str())
}

async fn chat_completions(
    State(state): State<Arc<Thalamus>>,
    Json(req): Json<ChatRequest>,
) -> Result<Json<ChatResponse>, (StatusCode, String)> {
    let prompt = last_user_prompt(&req.messages)
        .ok_or((StatusCode::BAD_REQUEST, "no messages provided".to_string()))?
        .to_string();
    let top_k = req.top_k.unwrap_or(state.top_k).max(1);

    let merged = state.infer(&prompt, top_k).await;
    let model = if req.model.is_empty() {
        state.model_name.clone()
    } else {
        req.model
    };

    let (content, meta, finish) = match merged {
        Some(m) => {
            let activated = m
                .activated
                .iter()
                .map(|r| ActivatedExpert {
                    shard_id: r.shard_id,
                    confidence: r.confidence,
                    similarity: r.similarity,
                    matched_question: r.matched_question.clone(),
                    tags: r.tags.clone(),
                })
                .collect();
            (
                m.answer.clone(),
                GanglionMeta {
                    winner_shard: Some(m.winner_shard),
                    confidence: m.confidence,
                    activated,
                },
                "stop",
            )
        }
        None => (
            "No soma had sufficient confidence to answer this query.".to_string(),
            GanglionMeta {
                winner_shard: None,
                confidence: 0.0,
                activated: vec![],
            },
            "stop",
        ),
    };

    let completion_tokens = content.split_whitespace().count() as u32;
    let prompt_tokens = prompt.split_whitespace().count() as u32;
    Ok(Json(ChatResponse {
        id: format!("chatcmpl-ganglion-{}", now_unix()),
        object: "chat.completion",
        created: now_unix(),
        model,
        choices: vec![Choice {
            index: 0,
            message: RespMessage {
                role: "assistant".to_string(),
                content,
            },
            finish_reason: finish.to_string(),
        }],
        usage: Usage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
        },
        ganglion: meta,
    }))
}

#[derive(Serialize)]
struct ModelInfo {
    id: String,
    object: &'static str,
    owned_by: &'static str,
}

#[derive(Serialize)]
struct ModelList {
    object: &'static str,
    data: Vec<ModelInfo>,
}

async fn list_models(State(state): State<Arc<Thalamus>>) -> Json<ModelList> {
    Json(ModelList {
        object: "list",
        data: vec![ModelInfo {
            id: state.model_name.clone(),
            object: "model",
            owned_by: "ganglion-lm",
        }],
    })
}

async fn health() -> Json<serde_json::Value> {
    Json(serde_json::json!({ "status": "ok" }))
}

/// Build the axum app, exposing the OpenAI-compatible routes.
pub fn app(state: Arc<Thalamus>) -> AxumRouter {
    AxumRouter::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .with_state(state)
}

/// Run the thalamus HTTP server.
pub async fn run(
    package: &Path,
    deploy: DeployMap,
    host: &str,
    port: u16,
    top_k: Option<usize>,
) -> Result<()> {
    let top_k = top_k.unwrap_or(DEFAULT_TOP_K);
    let state = Arc::new(Thalamus::load(package, deploy, top_k)?);
    let addr: SocketAddr = format!("{host}:{port}")
        .parse()
        .context("invalid thalamus listen address")?;
    tracing::info!(%addr, model = %state.model_name, top_k, "thalamus listening (OpenAI API)");

    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .context("binding thalamus port")?;
    axum::serve(listener, app(state))
        .await
        .context("thalamus HTTP server failed")?;
    Ok(())
}
