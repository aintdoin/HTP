#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAVELPLANNER_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

SET_TYPE="${SET_TYPE:-validation}"
EVALUATION_FILE_PATH="${EVALUATION_FILE_PATH:-$TRAVELPLANNER_DIR/outputs/hypertree_offline-htp_validation.jsonl}"

python "$TRAVELPLANNER_DIR/evaluation/eval.py" \
  --set_type "$SET_TYPE" \
  --evaluation_file_path "$EVALUATION_FILE_PATH"
