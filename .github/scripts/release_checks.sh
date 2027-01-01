#!/usr/bin/env bash
# Checks a built `mantra` from outside, as a user would run it: the smoke script, then the quick
# tier of the example library. Nothing is compiled. Usage: release_checks.sh BINARY [VERSION]
set -euo pipefail
binary=$1
bash .github/scripts/smoke.sh "$binary" "${2:-}"
# Python reads the program's output as UTF-8 whatever the platform's code page.
MANTRA_BIN="$binary" PYTHONUTF8=1 uv run --no-project --python 3.12 \
  python examples/tools/examples.py check
