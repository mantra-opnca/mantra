#!/usr/bin/env bash
# Issue #272: the naive single-class control of validation/population_mixture, built and run at
# historical commits. Prints one line per commit: whether the fit converged, its objective and CL
# (hexadecimal, so two commits can be compared bit for bit), the iteration count and the last
# trace entry's rejection reason. validation/population_mixture/reports/issue272_bisect.json is the
# recorded result of this script; it is history, so `just validation` does not regenerate it.
#
#     validation/scripts/issue272_bisect.sh 8b1c5b56 047f5f33 c9347b6d
#
# Each commit is checked out in a detached worktree with its own target directory (a worktree that
# shares the main target directory serves stale artifacts) and gets an untracked probe example,
# which reads only what has been stable since 8b1c5b56: the shared support module and a
# serialized `FitResult`. About two minutes per commit; ISSUE272_BISECT_DIR keeps the builds.
set -euo pipefail

root=$(git rev-parse --show-toplevel)
work=${ISSUE272_BISECT_DIR:-$(mktemp -d)}
tree=$work/worktree
mkdir -p "$work/out"

cat >"$work/probe.rs" <<'EOF'
#[path = "../tests/support/population_mixture.rs"]
mod support;

fn main() {
    let out = std::env::args().nth(1).expect("output path");
    let result = support::fit(
        &support::naive_one_class_model(5.0),
        &support::balanced_truth_population(),
        mantra_fit::OptimizerKind::Rtr,
        60,
    );
    std::fs::write(out, serde_json::to_vec_pretty(&result).unwrap()).unwrap();
}
EOF

cat >"$work/fingerprint.py" <<'EOF'
import json, sys

fit = json.load(open(sys.argv[1]))
cl = next(p["value"] for p in fit["model"]["parameters"] if p["id"] == "CL")
trace = fit.get("iterations", [])
last = trace[-1].get("rejection_reason") if trace else None
print(
    f"converged={fit['converged']} objective={float(fit['objective']).hex()} cl={float(cl).hex()} "
    f"cl_dec={cl!r} n_iter={len(trace)} last_rejection={last}"
)
EOF

[ -d "$tree" ] || git -C "$root" worktree add --detach "$tree" "$1" >/dev/null
for rev in "$@"; do
    sha=$(git -C "$root" rev-parse "$rev")
    git -C "$tree" checkout --quiet --detach "$sha"
    cp "$work/probe.rs" "$tree/crates/mantra-fit/examples/issue272_probe.rs"
    if (cd "$tree" && CARGO_TARGET_DIR="$work/target" cargo build --release --locked --offline \
        -p mantra-fit --example issue272_probe) >"$work/out/$sha.build.log" 2>&1; then
        if "$work/target/release/examples/issue272_probe" "$work/out/$sha.json" \
            >"$work/out/$sha.run.log" 2>&1; then
            echo "${sha:0:8} $(python3 "$work/fingerprint.py" "$work/out/$sha.json")"
        else
            echo "${sha:0:8} RUN-FAILED (see $work/out/$sha.run.log)"
        fi
    else
        echo "${sha:0:8} UNBUILDABLE (see $work/out/$sha.build.log)"
    fi
    rm -f "$tree/crates/mantra-fit/examples/issue272_probe.rs"
done
git -C "$root" worktree remove --force "$tree"
