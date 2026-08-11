#!/usr/bin/env bash
# Train one org-level adapter per tenant. This is the main experimental loop.
# On a single 24GB GPU a 1.5B base with r=8 and ~300 examples takes a few
# minutes per tenant, so a 16-tenant sweep is a coffee break, not an overnight.
set -euo pipefail

CONFIG="${CONFIG:-configs/default.yaml}"
N_TENANTS="${N_TENANTS:-8}"
EXTRA="${EXTRA:-}"

for i in $(seq 0 $((N_TENANTS - 1))); do
  tenant=$(printf "t%04d" "$i")
  echo "=== org adapter for ${tenant} ==="
  python -m src.train --config "$CONFIG" --level org --tenant "$tenant" $EXTRA
done

echo
echo "Adapters under runs/adapters/org/. Evaluate with:"
echo "  python -m src.eval --method tasa --tenants t0000 t0001"
