#!/usr/bin/env bash
# Issue #280: the conditioning study of validation/omega_conditioning at an earlier commit. Builds
# crates/mantra-fit/examples/omega_conditioning_evidence.rs inside a detached worktree of that
# commit and writes validation/omega_conditioning/reports/conditioning_baseline.json, stamped with
# the commit. It is history, so `just validation` does not regenerate it.
#
#     validation/scripts/omega_conditioning_baseline.sh f7061aa8 033c5043 12
#
# The second argument is the commit the example's source is taken from, and the third the last
# decade of the pivot sweeps. The example has to read only what the measured commit exported, and
# since issue #278 the working tree's does not (it hands a covariance to the plan by its factor,
# which is the point of that issue): `033c5043` is the last version that builds at the commits
# before it, and it takes the same sweeps and writes the same rows. Without a second argument the
# working tree's own file is used.
#
# The worktree has its own target directory (one shared with the main tree serves stale
# artifacts); OMEGA_CONDITIONING_BASELINE_DIR keeps the build.
set -euo pipefail

root=$(git rev-parse --show-toplevel)
rev=${1:?the commit to measure}
sha=$(git -C "$root" rev-parse "$rev")
work=${OMEGA_CONDITIONING_BASELINE_DIR:-$(mktemp -d)}
tree=$work/worktree
out=$root/validation/omega_conditioning/reports/conditioning_baseline.json

[ -d "$tree" ] || git -C "$root" worktree add --detach "$tree" "$sha" >/dev/null
git -C "$tree" checkout --quiet --detach "$sha"
example=crates/mantra-fit/examples/omega_conditioning_evidence.rs
if [ -n "${2:-}" ]; then
    git -C "$root" show "$2:$example" >"$tree/$example"
else
    cp "$root/$example" "$tree/$example"
fi
(cd "$tree" && CARGO_TARGET_DIR="$work/target" cargo build --release --locked --offline \
    -p mantra-fit --example omega_conditioning_evidence) >"$work/build.log" 2>&1 \
    || { echo "build failed, see $work/build.log" >&2; exit 1; }
# The report is written before the example prints its summary, and `033c5043`'s summary stops
# at a row that could not be evaluated (which a sweep past `1e-6` has at these commits): the
# report is what is asked for.
rm -f "$out"
"$work/target/release/examples/omega_conditioning_evidence" "$out" ${3:+"$3"} >"$work/run.log" 2>&1 \
    || echo "the example stopped after writing its report (see $work/run.log)" >&2
[ -s "$out" ] || { echo "no report written, see $work/run.log" >&2; exit 1; }
python3 - "$out" "$sha" "${2:+$(git -C "$root" rev-parse "$2")}" <<'PY'
import json, sys

path, sha, source = sys.argv[1:]
report = json.load(open(path))
report["commit"] = sha
if source:
    report["example_source_commit"] = source
open(path, "w").write(json.dumps(report, indent=2) + "\n")
PY
rm -f "$tree/$example"
git -C "$root" worktree remove --force "$tree"
