#!/bin/zsh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MODEL="${MODEL:-gemma4:31b}" "$SCRIPT_DIR/run_ollama_loop.sh" "$@"
