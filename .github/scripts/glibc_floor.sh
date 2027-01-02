#!/usr/bin/env bash
# Holds Linux programs to the oldest glibc MANTRA supports (issue #518): reads every glibc symbol
# version a program asks for and fails on one above the floor, naming the symbols.
# Usage: glibc_floor.sh FLOOR BINARY...
set -euo pipefail
floor=$1
shift
status=0
for binary in "$@"; do
  symbols=$(objdump -T "$binary" | sed -n 's/.*[( ]GLIBC_\([0-9][0-9.]*\)[) ]*\([^ ]*\)$/\1 \2/p' | sort -uV)
  # A program that names no glibc version was not read, which is no evidence.
  [ -n "$symbols" ] || { echo "::error::$binary names no glibc version"; exit 1; }
  newest=$(tail -1 <<< "$symbols" | cut -d' ' -f1)
  if [ "$(printf '%s\n' "$floor" "$newest" | sort -V | tail -1)" = "$floor" ]; then
    echo "$binary asks for glibc $newest at most; the floor is $floor"
  else
    echo "::error::$binary asks for glibc $newest; the floor is $floor"
    while read -r version symbol; do
      [ "$(printf '%s\n' "$floor" "$version" | sort -V | tail -1)" = "$floor" ] || echo "  GLIBC_$version $symbol"
    done <<< "$symbols"
    status=1
  fi
done
exit "$status"
