#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAVELPLANNER_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

SET_TYPE="${SET_TYPE:-validation}"
STRATEGY="${STRATEGY:-hypertree}"
MODEL_NAME="${MODEL_NAME:-offline-htp}"
OUTPUT_DIR="${OUTPUT_DIR:-$TRAVELPLANNER_DIR/outputs}"
START="${START:-1}"
LIMIT="${LIMIT:-0}"

python "$TRAVELPLANNER_DIR/tools/planner/sole_planning.py" \
  --set_type "$SET_TYPE" \
  --output_dir "$OUTPUT_DIR" \
  --model_name "$MODEL_NAME" \
  --strategy "$STRATEGY" \
  --start "$START" \
  --limit "$LIMIT"
