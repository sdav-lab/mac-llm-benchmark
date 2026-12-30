#!/bin/zsh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MODEL="${MODEL:-olmo-3.1:32b}" "$SCRIPT_DIR/run_ollama_loop.sh" "$@"
