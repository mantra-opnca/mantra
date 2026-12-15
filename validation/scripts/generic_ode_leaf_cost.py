#!/usr/bin/env python3
"""A `generic_ode` forward-sensitivity solve's per-call leaf bookkeeping, stage by stage (issue #411).

    uv run python3 validation/scripts/generic_ode_leaf_cost.py [ROOT]

Measures every stage listed in `validation/generic_ode_leaf_cost/stages.json` (a label, the commit and
what it changed) in one sitting on this machine: each commit is checked out in a worktree under
`target/`, `mantra` is built there in release with a shared target directory, and each stage's
binary runs the same two fits, single-threaded, `REPEATS` times each, the stages interleaved so a
slow spell of the machine falls on every stage alike:

- **Fujita local fit.** `mantra qsp fit` of Fujita_SciSignal2010 (#329) by `WeightedResidualCost`
  from the published values, 40 trust-region iterations at the QSP study's search tolerances: the
  first-order forward-sensitivity solve the issue profiled, whose right-hand side reads the event
  time. The inputs are fetched and checked as `qsp_fujita.py` does (never committed).
- **Tier-6 Laplace fit.** `mantra fit` of the calibration ladder's Michaelis-Menten oral fixture
  (`validation/calibration_ladder/fixtures/tier6_*`), five `rtr` iterations: a population Laplace
  fit, whose solves run mostly on the second-order carriers, already on slices (#256, #362).

#411 changes what a call costs, never what it computes, so every stage must write the same bytes on
each workload; `render_generic_ode_leaf_cost.py` fails otherwise. Writes
`reports/generic_ode_leaf_cost.json`; the README is rendered by that script.
"""

import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402
import qsp_fujita  # noqa: E402

LAYER = "validation/generic_ode_leaf_cost"
WORKTREE = "target/generic-ode-leaf-cost-worktree"
TARGET = "target/generic-ode-leaf-cost-target"
REPEATS = 5
FUJITA_ITERATIONS = 40
TIER6_ITERATIONS = 5
LADDER = "validation/calibration_ladder/fixtures"


def sh(command, cwd, env=None):
    subprocess.run(command, cwd=cwd, check=True, env=env)


def worktree(root, revision):
    path = root / WORKTREE
    if path.exists():
        sh(["git", "checkout", "-q", "-f", "--detach", revision], path)
        sh(["git", "clean", "-fdq"], path)
    else:
        sh(["git", "worktree", "add", "-q", "--detach", str(path), revision], root)
    return path


def build(root, stage, binaries):
    tree = worktree(root, stage["revision"])
    env = dict(os.environ, CARGO_TARGET_DIR=str(root / TARGET))
    sh(["cargo", "build", "-q", "--release", "-p", "mantra-cli"], tree, env=env)
    binary = binaries / f"mantra-{stage['label']}"
    shutil.copy2(root / TARGET / "release" / "mantra", binary)
    return binary


def fujita_inputs(root, directory):
    qsp_fujita.fetch(directory)
    nominal, residuals, _, _ = qsp_fujita.inputs(directory, root / qsp_fujita.PACKAGE)
    request = qsp_fujita.request(
        residuals,
        max_iterations=FUJITA_ITERATIONS,
        predicted_decrease_tolerance=qsp_fujita.PREDICTED_DECREASE,
        trust_region_step=qsp_fujita.conventional(nominal),
    )
    (directory / "local.request.json").write_bytes((json.dumps(request, indent=2) + "\n").encode())


def workloads(root, fujita):
    return {
        "fujita": [
            "qsp", "fit", str(fujita / "nominal.model.json"), str(fujita / "protocol.json"),
            str(fujita / "measurements.json"), str(fujita / "local.request.json"), *qsp_fujita.SEARCH,
        ],
        "tier6": [
            "fit", str(root / LADDER / "tier6_mm_oral_sparse_initial.model.json"),
            str(root / LADDER / "tier6_mm_oral_sparse.events.json"),
            "--max-iterations", str(TIER6_ITERATIONS),
        ],
    }


def run_once(binary, arguments, output):
    # Snapshots off through the environment, which a build that predates #417 ignores.
    env = dict(os.environ, MANTRA_STATUS_SNAPSHOT="off")
    started = time.perf_counter()
    subprocess.run([str(binary), *arguments, "--threads", "1", "--output", str(output)], check=True,
                   env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    seconds = time.perf_counter() - started
    return seconds, hashlib.sha256(output.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    layer = root / LAYER
    stages = json.loads((layer / "stages.json").read_text())
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        fujita = scratch / "fujita"
        fujita.mkdir()
        fujita_inputs(root, fujita)
        binaries = scratch / "bin"
        binaries.mkdir()
        built = {stage["label"]: build(root, stage, binaries) for stage in stages}
        cases = workloads(root, fujita)
        seconds = {s["label"]: {w: [] for w in cases} for s in stages}
        bits = {s["label"]: {w: set() for w in cases} for s in stages}
        for _ in range(REPEATS):
            for name, arguments in cases.items():
                for stage in stages:
                    elapsed, digest = run_once(built[stage["label"]], arguments, scratch / "out.json")
                    seconds[stage["label"]][name].append(elapsed)
                    bits[stage["label"]][name].add(digest)
    for label, by_workload in bits.items():
        for name, digests in by_workload.items():
            if len(digests) != 1:
                raise SystemExit(f"{label} {name}: repeated runs wrote different bytes")
    report = {
        "issue": 411,
        "threads": 1,
        "repeats": REPEATS,
        "fujita_iterations": FUJITA_ITERATIONS,
        "tier6_iterations": TIER6_ITERATIONS,
        "fujita_commit": qsp_fujita.COMMIT,
        "stages": [
            {
                **stage,
                "workloads": {
                    name: {
                        "seconds": [round(s, 4) for s in seconds[stage["label"]][name]],
                        "median_seconds": round(statistics.median(seconds[stage["label"]][name]), 4),
                        "bits": next(iter(bits[stage["label"]][name])),
                    }
                    for name in cases
                },
            }
            for stage in stages
        ],
    }
    evidence_provenance.stamp(report, root)
    out = layer / "reports" / "generic_ode_leaf_cost.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    print(f"wrote {out.relative_to(root)}")


if __name__ == "__main__":
    main()
