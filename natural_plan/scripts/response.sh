#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NATURAL_PLAN_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

METHOD="${METHOD:-tor_one_shot}"
TASK="${TASK:-trip_planning}"
ENGINE="${ENGINE:-gpt-4o}"

: "${OPENAI_API_KEY:?Set OPENAI_API_KEY before running Natural Plan generation.}"

cd "$NATURAL_PLAN_DIR"
python response.py \
  --method "$METHOD" \
  --task "$TASK" \
  --engine "$ENGINE"
