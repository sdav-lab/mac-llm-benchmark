#!/bin/zsh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MODEL="${MODEL:-gemma4:e2b}" "$SCRIPT_DIR/run_ollama_loop.sh" "$@"
