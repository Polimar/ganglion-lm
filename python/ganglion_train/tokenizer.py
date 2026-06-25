"""Shared tokenizer for the ganglion-lm TF-IDF space.

The rule is deliberately tiny so the Rust inference plane can reproduce it
byte-for-byte without depending on an ML runtime:

    1. lowercase
    2. extract maximal runs of ASCII alphanumerics  ([a-z0-9]+)
    3. drop tokens shorter than ``MIN_TOKEN_LEN`` characters

Any change here MUST be mirrored in ``src/model.rs`` (``tokenize``) and reflected
in the ``tokenizer`` block of ``vocab.json`` so both planes stay consistent.
"""

from __future__ import annotations

import re

MIN_TOKEN_LEN = 2
_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Machine-readable description embedded in the exported artifact.
TOKENIZER_SPEC = {
    "kind": "ascii_alnum",
    "pattern": "[a-z0-9]+",
    "lowercase": True,
    "min_token_len": MIN_TOKEN_LEN,
}


def tokenize(text: str) -> list[str]:
    """Tokenize ``text`` into the canonical ganglion token list."""
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if len(tok) >= MIN_TOKEN_LEN]
