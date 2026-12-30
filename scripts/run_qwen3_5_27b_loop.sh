#!/bin/zsh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MODEL="${MODEL:-qwen3.5:27b}" "$SCRIPT_DIR/run_ollama_loop.sh" "$@"
