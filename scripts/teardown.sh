#!/usr/bin/env bash
#
# Stop a local ganglion-lm cluster started by scripts/setup.sh (or `ganglion deploy`).
# Kills the soma processes recorded in run/somas.pids by PID (never by name).
#
set -euo pipefail
cd "$(dirname "$0")/.."

PID_FILE="run/somas.pids"
if [[ ! -f "$PID_FILE" ]]; then
    echo "no $PID_FILE found; nothing to stop."
    exit 0
fi

while read -r pid; do
    [[ -z "$pid" ]] && continue
    if kill "$pid" 2>/dev/null; then
        echo "stopped soma pid $pid"
    else
        echo "soma pid $pid not running"
    fi
done < "$PID_FILE"

rm -f "$PID_FILE"
echo "cluster stopped."
