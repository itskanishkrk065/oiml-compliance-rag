#!/bin/bash
# Start the OIML web console — always fresh.
#
# Kills any stale server process first (old processes keep old backend
# code in memory even though they serve the NEW frontend from disk,
# which produces confusing errors like "Unknown endpoint" or legacy
# error messages).
#
# Usage:
#   ./start_webapp.sh                     # offline (stub provider)
#   GROQ_API_KEY=gsk-... ./start_webapp.sh # with a live provider
#   ./start_webapp.sh 9000                # custom port

set -e
cd "$(dirname "$0")"

PORT="${1:-8765}"

# Stop any existing server (ignore errors if none is running).
pkill -f "webapp/backend.py" 2>/dev/null || true
sleep 1

echo "Starting OIML Compliance Console on http://127.0.0.1:${PORT} ..."
PYTHONPATH=. exec .venv/bin/python webapp/backend.py --port "$PORT"
