#!/usr/bin/env python3
"""The occasion fit at K = 181 (issue #185): `mantra fit` on the large-scale cohort's every-dose Ka model.

Fits `validation/iov_fitting/fixtures/large_scale_ka_occasion_initial.model.json` (the #16 cohort's
starting model with an independent occasion-level `KAPPA_KA` at every dose) to the cohort's committed
data (300 subjects, 181 doses each, simulated with no IOV) with the default occasion fitter, and writes
`validation/iov_fitting/reports/k181_fit_summary.json`, stamped with the revision (issue #279) as it
was when the fit started (the fit runs for most of an hour, and an edit made meanwhile cannot reach
it), and refuses to write one if the checked-out commit changed during the run. The
fit's own output, every subject's occasion evaluation included, stays under `target/iov_fit_k181/`.

    python3 validation/scripts/iov_fit_k181.py [ROOT] [--max-iterations N]
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import provenance  # noqa: E402

MODEL = "validation/iov_fitting/fixtures/large_scale_ka_occasion_initial.model.json"
EVENTS = "validation/large_scale/fixtures/sparse_multidose_study.events.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--max-iterations", type=int, default=150)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    scratch = root / "target" / "iov_fit_k181"
    scratch.mkdir(parents=True, exist_ok=True)
    output = scratch / "fit.json"
    argv = [str(root / "target" / "release" / "mantra"), "fit", MODEL, EVENTS,
            "--max-iterations", str(args.max_iterations), "--no-uncertainty", "--output", str(output)]
    at_start = provenance(root)
    start = time.perf_counter()
    completed = subprocess.run(argv, cwd=root, capture_output=True, text=True)
    wall = time.perf_counter() - start
    if completed.returncode != 0:
        raise SystemExit(f"the K = 181 fit failed:\n{completed.stderr[-4000:]}")
    fit = json.loads(output.read_text())
    model = fit["model"]
    parameters = {p["id"]: p["value"] for p in model["parameters"]}
    blocks = {b["id"]: b["covariance"] for b in model["random_effects"]}
    trace = fit["iterations"]
    summary = {
        "schema": "mantra.validation.iov-fit-k181/v1",
        "argv": argv[1:],
        "subjects": fit["total_subjects"],
        "converged": fit["converged"],
        "iterations": len(trace),
        "max_iterations": args.max_iterations,
        "objective": fit["objective"],
        "start_objective": trace[0]["objective"] if trace else None,
        "final_gradient_norm": trace[-1]["gradient_norm"] if trace else None,
        "non_converged_subjects": fit["non_converged_subjects"],
        "counters": fit["counters"],
        "wall_seconds": wall,
        "optimizer": fit["optimizer"],
        "metric": fit["metric"],
        "parameters": parameters,
        "omega": blocks["IIV"],
        "pi_variance": blocks["IOV"][0][0],
        "boundary_diagnostics": fit["boundary_diagnostics"],
        "trace": [{"iteration": it["iteration"], "objective": it["objective"], "gradient_norm": it["gradient_norm"],
                   "trust_region_radius": it.get("trust_region_radius")} for it in trace],
    }
    if provenance(root)["head"] != at_start["head"]:
        raise SystemExit("the checked-out commit changed during the fit; rerun it")
    summary.update(at_start)
    path = root / "validation" / "iov_fitting" / "reports" / "k181_fit_summary.json"
    path.write_bytes((json.dumps(summary, indent=1) + "\n").encode())
    print(f"K = 181: converged {fit['converged']} in {len(trace)} iterations, objective {fit['objective']:.4f}, "
          f"pi^2 {summary['pi_variance']:.4g}, {wall / 60:.1f} min")


if __name__ == "__main__":
    main()
