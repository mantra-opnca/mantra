#!/usr/bin/env bash
# Checks a built `mantra` from outside, as a user would run it: the smoke script, then the quick
# tier of the example library. Nothing is compiled. Usage: release_checks.sh BINARY [VERSION]
set -euo pipefail
binary=$1
bash .github/scripts/smoke.sh "$binary" "${2:-}"
# The packages the check and the example data scripts need, and nothing from this checkout's environment. These versions have wheels
# for every released platform, Windows arm64 included.
# Python reads the program's output as UTF-8 whatever the platform's code page.
MANTRA_BIN="$binary" PYTHONUTF8=1 uv run --isolated --no-project --python 3.12 --with jsonschema==4.25.1 --with numpy==2.3.5 --with scipy==1.16.3 \
  python examples/tools/examples.py check
