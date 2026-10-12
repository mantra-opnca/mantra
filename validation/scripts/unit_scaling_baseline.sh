#!/usr/bin/env bash
# Issue #278: the unit-scaling study of validation/positive_definiteness at an earlier commit.
# Builds the working tree's crates/mantra-fit/examples/unit_scaling_evidence.rs inside a detached
# worktree of that commit and writes
# validation/positive_definiteness/reports/unit_scaling_baseline.json, stamped with the commit. It
# is history, so `just validation` does not regenerate it.
#
#     validation/scripts/unit_scaling_baseline.sh 8f1e04c2
#
# `8f1e04c2` is the last commit before the metric rules moved to chart units: the example reads
# only what that commit already exported (a covariance declared by its factor, the occasion
# fitter), so the working tree's file builds there unchanged.
#
# The worktree has its own target directory (one shared with the main tree serves stale
# artifacts); UNIT_SCALING_BASELINE_DIR keeps the build.
set -euo pipefail

root=$(git rev-parse --show-toplevel)
rev=${1:?the commit to measure}
sha=$(git -C "$root" rev-parse "$rev")
work=${UNIT_SCALING_BASELINE_DIR:-$(mktemp -d)}
tree=$work/worktree
out=$root/validation/positive_definiteness/reports/unit_scaling_baseline.json

[ -d "$tree" ] || git -C "$root" worktree add --detach "$tree" "$sha" >/dev/null
git -C "$tree" checkout --quiet --detach "$sha"
example=crates/mantra-fit/examples/unit_scaling_evidence.rs
cp "$root/$example" "$tree/$example"
(cd "$tree" && CARGO_TARGET_DIR="$work/target" cargo build --release --locked --offline \
    -p mantra-fit --example unit_scaling_evidence) >"$work/build.log" 2>&1 \
    || { echo "build failed, see $work/build.log" >&2; exit 1; }
rm -f "$out"
"$work/target/release/examples/unit_scaling_evidence" "$out" >"$work/run.log" 2>&1 \
    || { echo "the example failed, see $work/run.log" >&2; exit 1; }
python3 - "$out" "$sha" <<'PY'
import json, sys

path, sha = sys.argv[1:]
report = json.load(open(path))
report["commit"] = sha
open(path, "w").write(json.dumps(report, indent=2) + "\n")
PY
rm -f "$tree/$example"
git -C "$root" worktree remove --force "$tree"
echo "wrote $out"
