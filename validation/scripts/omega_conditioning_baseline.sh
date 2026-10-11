#!/usr/bin/env bash
# Issue #280: the conditioning study of validation/omega_conditioning at an earlier commit. Builds
# crates/mantra-information/examples/omega_conditioning_evidence.rs of the working tree inside a
# detached worktree of that commit (the example reads only what that commit already exported) and
# writes validation/omega_conditioning/reports/conditioning_baseline.json, stamped with the commit.
# It is history, so `just validation` does not regenerate it.
#
#     validation/scripts/omega_conditioning_baseline.sh f7061aa8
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
cp "$root/crates/mantra-information/examples/omega_conditioning_evidence.rs" \
    "$tree/crates/mantra-information/examples/"
(cd "$tree" && CARGO_TARGET_DIR="$work/target" cargo build --release --locked --offline \
    -p mantra-information --example omega_conditioning_evidence) >"$work/build.log" 2>&1 \
    || { echo "build failed, see $work/build.log" >&2; exit 1; }
"$work/target/release/examples/omega_conditioning_evidence" "$out"
python3 - "$out" "$sha" <<'PY'
import json, sys

path, sha = sys.argv[1:]
report = json.load(open(path))
report["commit"] = sha
open(path, "w").write(json.dumps(report, indent=2) + "\n")
PY
rm -f "$tree/crates/mantra-information/examples/omega_conditioning_evidence.rs"
git -C "$root" worktree remove --force "$tree"
