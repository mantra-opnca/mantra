#!/usr/bin/env bash
# Runs a built `mantra` on the oral one-compartment example: compile, simulate, fit, and check
# that the fit converged under its named objective. Usage: smoke.sh BINARY [VERSION]
set -euo pipefail
mantra=$1
example=examples/models/one-compartment-oral
out=$(mktemp -d)
"$mantra" --version
if [ -n "${2:-}" ]; then
  [ "$("$mantra" --version | tr -d '\r')" = "mantra $2" ]
fi
"$mantra" model check "$example/model.json" > /dev/null
"$mantra" simulate "$example/model.json" "$example/events.json" --seed 11 --replicates 2 \
  --output "$out/simulation.json"
"$mantra" fit "$example/model.json" "$example/events.json" --output "$out/fit.json"
"$(command -v python || command -v python3)" - "$out/fit.json" <<'PY'
import json, sys
assert json.load(open(sys.argv[1], encoding="utf-8"))["converged"] is True, "fit did not converge"
PY
echo "smoke passed"
