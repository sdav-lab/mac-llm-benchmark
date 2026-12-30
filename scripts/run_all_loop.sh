#!/bin/zsh

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MAX_LOOPS="${MAX_LOOPS:-3}"

MODELS=(
  run_gemma4_e2b_loop.sh
  run_gemma4_26b_loop.sh
  run_gemma4_31b_loop.sh
  run_nemotron_cascade_2_30b_loop.sh
  run_olmo_3_1_32b_loop.sh
  run_qwen3_5_0_8b_loop.sh
  run_qwen3_5_27b_loop.sh
  run_qwen3_5_35b_loop.sh
)

PASS=()
FAIL=()

for script in "${MODELS[@]}"; do
  echo ""
  echo "========================================"
  echo "START: $script  $(date '+%Y-%m-%d %H:%M:%S')"
  echo "========================================"

  # Without a loop limit the first model would run until Ctrl+C and the rest would never start.
  "$SCRIPT_DIR/$script" --max-loops "$MAX_LOOPS" "$@"
  code=$?
  if [[ $code -eq 0 ]]; then
    echo "PASS: $script  $(date '+%Y-%m-%d %H:%M:%S')"
    PASS+=("$script")
  else
    echo "FAIL: $script  (exit $code)  $(date '+%Y-%m-%d %H:%M:%S')" >&2
    FAIL+=("$script")
  fi
  [[ $code -eq 130 ]] && break  # Ctrl+C stops the whole batch
done

echo ""
echo "========================================"
echo "SUMMARY"
echo "========================================"
echo "Passed (${#PASS[@]}): ${PASS[*]:-none}"
echo "Failed (${#FAIL[@]}): ${FAIL[*]:-none}"

[[ ${#FAIL[@]} -eq 0 ]]
