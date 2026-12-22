#!/usr/bin/env bash
# Run every lesson once against a real local model, and write a report to docs/live-runs/.
#
# Needs Ollama (https://ollama.com/download) running on this computer, Node.js 22 and Python 3.11 or later.
# It downloads the two models the lessons use the first time (llama3.2, about 2 GB, and nomic-embed-text, about
# 300 MB), sets up the course's Python environment and runs scripts/live_run.py. Everything stays on this computer
# and costs nothing.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v ollama >/dev/null 2>&1; then
  echo "Ollama is not installed. Install it from https://ollama.com/download, start it, then run this again."
  exit 1
fi
ollama pull llama3.2
ollama pull nomic-embed-text

(cd course && npm ci --no-audit --no-fund && npm run setup)
course/.venv/bin/python scripts/live_run.py
