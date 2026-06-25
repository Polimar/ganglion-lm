//! Synaptic merge: combine the replies of the activated somas into one answer.
//!
//! Phase A keeps this deterministic and explainable: the expert with the highest
//! confidence (cosine similarity * record weight) wins. The full set of activated
//! experts is preserved so the API can expose *which neurons fired*.

/// One activated soma's reply.
#[derive(Debug, Clone)]
pub struct ExpertReply {
    pub shard_id: u32,
    pub answer: String,
    pub confidence: f64,
    pub similarity: f64,
    pub matched_question: String,
    pub tags: Vec<String>,
}

/// The merged outcome plus the experts that contributed.
#[derive(Debug, Clone)]
pub struct Merged {
    pub answer: String,
    pub winner_shard: u32,
    pub confidence: f64,
    pub activated: Vec<ExpertReply>,
}

/// Merge expert replies, choosing the highest-confidence answer.
///
/// Returns `None` when no expert produced a usable reply (e.g. all somas were
/// dormant or unreachable), letting the caller emit a graceful fallback.
pub fn synaptic_merge(mut replies: Vec<ExpertReply>) -> Option<Merged> {
    replies.retain(|r| r.confidence > 0.0 && !r.answer.is_empty());
    if replies.is_empty() {
        return None;
    }
    replies.sort_by(|a, b| {
        b.confidence
            .partial_cmp(&a.confidence)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let winner = &replies[0];
    Some(Merged {
        answer: winner.answer.clone(),
        winner_shard: winner.shard_id,
        confidence: winner.confidence,
        activated: replies,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reply(shard: u32, conf: f64, answer: &str) -> ExpertReply {
        ExpertReply {
            shard_id: shard,
            answer: answer.to_string(),
            confidence: conf,
            similarity: conf,
            matched_question: String::new(),
            tags: vec![],
        }
    }

    #[test]
    fn picks_highest_confidence() {
        let merged = synaptic_merge(vec![
            reply(0, 0.3, "low"),
            reply(2, 0.8, "high"),
            reply(1, 0.5, "mid"),
        ])
        .unwrap();
        assert_eq!(merged.winner_shard, 2);
        assert_eq!(merged.answer, "high");
        assert_eq!(merged.activated.len(), 3);
        assert_eq!(merged.activated[0].shard_id, 2);
    }

    #[test]
    fn drops_zero_confidence_and_empty() {
        assert!(synaptic_merge(vec![reply(0, 0.0, "x"), reply(1, 0.5, "")]).is_none());
    }
}
