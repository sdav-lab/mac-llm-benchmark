#!/bin/zsh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MODEL="${MODEL:-nemotron-cascade-2:30b}" "$SCRIPT_DIR/run_ollama_loop.sh" "$@"
