#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NATURAL_PLAN_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
DATA_PATH="${DATA_PATH:-$NATURAL_PLAN_DIR/data/trip_planning.json}"

cd "$NATURAL_PLAN_DIR"
python evaluate_trip_planning.py --data_path "$DATA_PATH"
