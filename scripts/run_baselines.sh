#!/usr/bin/env bash
# Every training-free baseline, over a handful of tenants, at drift step 0.
# Run this FIRST. Until you know what the prompt-only numbers are, you have no
# idea whether an adapter is worth training.
set -euo pipefail

CONFIG="${CONFIG:-configs/default.yaml}"
TENANTS="${TENANTS:-t0000 t0001 t0002 t0003}"
EXTRA="${EXTRA:-}"

for method in full_json full_cards retrieval compressed; do
  echo "=== ${method} ==="
  python -m src.eval --config "$CONFIG" --method "$method" --tenants $TENANTS $EXTRA
done

echo
echo "Results appended to runs/results/results.jsonl"
echo "Add --dry-run (EXTRA='--dry-run') to check the plumbing without a GPU."
