#!/usr/bin/env bash
# Optional: installs Ollama in this codespace with Ollama's own installer, starts it, and downloads the course's model.
# Ollama is free; a codespace uses your GitHub allowance (compute and storage), and a model downloads a couple of
# gigabytes. Read the installer first if you like: https://ollama.com/install.sh
set -eu
MODEL="${1:-llama3.2}"
if ! command -v ollama >/dev/null 2>&1; then
  curl -fsSL https://ollama.com/install.sh | sh
fi
if ! curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  echo "Starting the Ollama server in the background (log: /tmp/ollama.log)."
  nohup ollama serve >/tmp/ollama.log 2>&1 &
  for _ in $(seq 1 30); do
    curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1 && break
    sleep 1
  done
fi
ollama pull "$MODEL"
echo "Ollama is ready with $MODEL. Check it with: cd course && npm run doctor:python"
