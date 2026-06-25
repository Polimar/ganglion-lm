#!/usr/bin/env bash
#
# ganglion-lm one-command bootstrap for a fresh machine/VM.
#
# Builds the Rust control/inference plane, installs the Python training plane,
# runs the full training pipeline on the sample corpus, then stands up a local
# 6-soma cluster and verifies it with `ganglion doctor`.
#
# Usage:
#   ./scripts/setup.sh                 # build + train + deploy 6 somas
#   GANGLION_BASE_PORT=51000 ./scripts/setup.sh   # override soma base port
#   ./scripts/setup.sh --no-deploy     # build + train only (no running somas)
#
# Afterwards, start the OpenAI-compatible API (foreground):
#   ./target/release/ganglion serve --map deploy/6nodes.yaml --host 0.0.0.0 --port 11434
#
set -euo pipefail

cd "$(dirname "$0")/.."
REPO="$(pwd)"
TOPOLOGY="topology/topology.6nodes.yaml"
PACKAGE="artifacts/v1"
MAP="deploy/6nodes.yaml"
BASE_PORT="${GANGLION_BASE_PORT:-50050}"
DEPLOY=1
[[ "${1:-}" == "--no-deploy" ]] && DEPLOY=0

log() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }

# --- 1. Toolchains -----------------------------------------------------------
log "Checking prerequisites"
if ! command -v cargo >/dev/null 2>&1; then
    echo "error: cargo/rustup not found. Install Rust from https://rustup.rs and re-run." >&2
    exit 1
fi
if ! command -v python3 >/dev/null 2>&1; then
    echo "error: python3 not found. Install Python 3.11+ and re-run." >&2
    exit 1
fi
echo "  cargo:   $(cargo --version)"
echo "  python3: $(python3 --version)"

# --- 2. Python training plane ------------------------------------------------
log "Installing the Python training plane (ganglion_train)"
# Try a normal install first; fall back to --break-system-packages on PEP-668
# systems (Debian/Ubuntu with an externally managed interpreter).
if ! python3 -m pip install -e "./python[dev]" >/dev/null 2>&1; then
    python3 -m pip install --break-system-packages -e "./python[dev]"
fi

# --- 3. Build the Rust plane -------------------------------------------------
log "Building the ganglion binary (release). The pinned toolchain auto-installs."
cargo build --release
BIN="$REPO/target/release/ganglion"

# --- 4. Train: partition -> train -> export ----------------------------------
log "Training: partition -> train -> export"
"$BIN" partition --data examples/corpus.sample.jsonl --topology "$TOPOLOGY" --out data/
"$BIN" train all  --topology "$TOPOLOGY" --data data/ --out checkpoints/
"$BIN" export     --checkpoint checkpoints/ --output "$PACKAGE"

if [[ "$DEPLOY" -eq 0 ]]; then
    log "Done (--no-deploy). Artifact ready at $PACKAGE/"
    exit 0
fi

# --- 5. Stand up the cluster -------------------------------------------------
log "Generating deploy map and spawning somas (base port $BASE_PORT)"
"$BIN" cluster init --topology "$TOPOLOGY" --package "$PACKAGE" --out "$MAP" --base-port "$BASE_PORT"
"$BIN" deploy --map "$MAP"
sleep 3

log "Cluster health"
"$BIN" doctor --package "$PACKAGE" --map "$MAP"

cat <<EOF

ganglion-lm is up. Start the OpenAI-compatible API with:

  $BIN serve --map $MAP --host 0.0.0.0 --port 11434

Then query it:

  curl -s localhost:11434/v1/chat/completions -H 'Content-Type: application/json' \\
    -d '{"messages":[{"role":"user","content":"What is entropy in thermodynamics?"}]}' | jq

Stop the somas with:  kill \$(cat run/somas.pids)
EOF
