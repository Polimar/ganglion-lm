"""ganglion-lm training plane.

Semantic partitioning, Phase-A retrieval specialists, and topology-aware shard
export for the ganglion-lm distributed inference platform.
"""

__version__ = "0.1.0"

# Artifact format version. The Rust plane refuses to load mismatched majors.
ARTIFACT_VERSION = 1
