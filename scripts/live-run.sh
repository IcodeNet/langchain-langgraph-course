#!/usr/bin/env bash
# Run every lesson once against a real local model, and write a report to docs/live-runs/.
#
# Needs Ollama (https://ollama.com/download) running on this computer, Node.js 22 and Python 3.11 or later.
# It downloads the two models the lessons use the first time (llama3.2, about 2 GB, and nomic-embed-text, about
# 300 MB), sets up the course's Python environment and runs scripts/live_run.py. Everything stays on this computer
# and costs nothing.
#
# To try a stronger free local model in lessons 13 and 16, name it: `bash scripts/live-run.sh qwen3.5`. The script
# downloads it too and sets COURSE_CHAT_MODEL, the environment variable those two lessons read; every other lesson
# keeps llama3.2. Setting COURSE_CHAT_MODEL yourself does the same. A larger model needs more memory and answers more slowly.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ "$#" -gt 1 ]; then
  echo "Give at most one model name, for example: bash scripts/live-run.sh qwen3.5"
  exit 1
fi
if [ "$#" -eq 1 ]; then
  COURSE_CHAT_MODEL="$1"
fi
# Spaces around the name are not part of it, and a blank name means the default, llama3.2.
model="${COURSE_CHAT_MODEL:-}"
model="${model#"${model%%[![:space:]]*}"}"
model="${model%"${model##*[![:space:]]}"}"
if [ -n "$model" ]; then
  export COURSE_CHAT_MODEL="$model"
else
  unset COURSE_CHAT_MODEL
fi

if ! command -v ollama >/dev/null 2>&1; then
  echo "Ollama is not installed. Install it from https://ollama.com/download, start it, then run this again."
  exit 1
fi
ollama pull llama3.2
ollama pull nomic-embed-text
if [ -n "${COURSE_CHAT_MODEL:-}" ]; then
  echo "Lessons 13 and 16 use the chat model ${COURSE_CHAT_MODEL} (COURSE_CHAT_MODEL)."
  ollama pull "$COURSE_CHAT_MODEL"
fi

(cd course && npm ci --no-audit --no-fund && npm run setup)
course/.venv/bin/python scripts/live_run.py
