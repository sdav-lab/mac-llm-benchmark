#!/bin/zsh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

MODEL="${MODEL:-gemma4:e2b}"
PAUSE_SECONDS="${PAUSE_SECONDS:-60}"
SAMPLE_INTERVAL="${SAMPLE_INTERVAL:-5}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_DIR/runs}"
PREPARED_DIR="${PREPARED_DIR:-$PROJECT_DIR/prepared_benchmarks}"
DEFAULT_SUITES=(
  "$PROJECT_DIR/benchmarks/smoke_suite.jsonl"
  "$PROJECT_DIR/benchmarks/public_format_examples.jsonl"
)

if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 is required" >&2
  exit 1
fi

SUITE_ARGS=()
HAS_CUSTOM_SUITE=0
for arg in "$@"; do
  if [[ "$arg" == "--suite" ]]; then
    HAS_CUSTOM_SUITE=1
    break
  fi
done

if [[ "$HAS_CUSTOM_SUITE" -eq 0 ]]; then
  if [[ -d "$PREPARED_DIR" ]]; then
    prepared_found=0
    for suite in "$PREPARED_DIR"/*.jsonl; do
      if [[ -f "$suite" ]]; then
        SUITE_ARGS+=(--suite "$suite")
        prepared_found=1
      fi
    done
    if [[ "$prepared_found" -eq 0 ]]; then
      for suite in "${DEFAULT_SUITES[@]}"; do
        SUITE_ARGS+=(--suite "$suite")
      done
    fi
  else
    for suite in "${DEFAULT_SUITES[@]}"; do
      SUITE_ARGS+=(--suite "$suite")
    done
  fi
fi

python3 "$SCRIPT_DIR/ollama_mac_benchmark.py" \
  --model "$MODEL" \
  --pause-seconds "$PAUSE_SECONDS" \
  --sample-interval "$SAMPLE_INTERVAL" \
  --output-root "$OUTPUT_ROOT" \
  "${SUITE_ARGS[@]}" \
  "$@"
