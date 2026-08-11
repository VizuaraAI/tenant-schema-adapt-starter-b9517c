#!/usr/bin/env bash
# Walk one tenant along its drift timeline and evaluate at every step.
# This produces the rows behind panel (b) of the paper's results figure.
set -euo pipefail

CONFIG="${CONFIG:-configs/default.yaml}"
TENANT="${TENANT:-t0000}"
METHOD="${METHOD:-full_cards}"
STEPS="${STEPS:-4}"
EXTRA="${EXTRA:-}"

for step in $(seq 0 "$STEPS"); do
  echo "=== ${METHOD} @ drift step ${step} ==="
  python -m src.eval --config "$CONFIG" --method "$METHOD" \
    --tenants "$TENANT" --drift-step "$step" $EXTRA
done

echo
echo "Compare against the adaptive path by retraining the org adapter after"
echo "each edit and re-running with --method tasa:"
echo "  python -m src.train --level org --tenant ${TENANT} --orthogonal"
