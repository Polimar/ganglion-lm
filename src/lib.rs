//! ganglion-lm control + inference plane (library).
//!
//! This crate holds the pure, testable building blocks shared by the `ganglion`
//! binary: the TF-IDF vector model, artifact loaders, the query router, and the
//! synaptic merge. Process orchestration (gRPC somas, the thalamus HTTP API, and
//! the CLI) lives in the binary's modules.

pub mod config;
pub mod merge;
pub mod model;
pub mod router;

/// Generated gRPC types for the `Soma` service.
pub mod proto {
    tonic::include_proto!("ganglion");
}

/// Major artifact-format version understood by this build.
pub const ARTIFACT_VERSION: u32 = 1;
