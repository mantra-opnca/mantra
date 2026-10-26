#!/usr/bin/env python3
"""Asserts what `validation/global_start/README.md` (and its smoke slice) states (issue #306).

    python3 validation/scripts/verify_global_start.py [ROOT] --mode smoke|full
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import add_mode_argument, report_path  # noqa: E402

FAILURES = []


def claim(condition, message):
    if not condition:
        FAILURES.append(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "global_start"
    study = json.loads(report_path(layer / "reports", "study", args.mode).read_text())
    oracle = json.loads(report_path(layer / "reports", "oracle", args.mode).read_text())

    claim(study["mode"] == args.mode and oracle["mode"] == args.mode, "the reports are of another tier")
    # The independent oracle re-derived every update, and none differed.
    claim(oracle["passed"] and not oracle["failures"], f"the oracle failed: {oracle['failures'][:3]}")
    for kind in ("cma_update", "cma_sampling", "cma_refusal", "cma_ipop", "gage_breeding", "gage_diversity",
                 "gage_pool", "gage_injection", "gage_reinsertion", "gage_hypermutation", "gage_archive",
                 "gage_initial", "gage_pilot", "gage_reinitial"):
        claim(oracle["checks"].get(kind, 0) > 0, f"the oracle ran no {kind} check")
    # Results are bitwise the same on one and four threads.
    for row in study["thread_invariance"]:
        claim(row["identical"], f"{row['optimizer']} differs between thread counts")
    # On S3 every search, polished by rtr, reaches the reference minimum and converges; no two
    # polished fits at one point are called alternative optima.
    for arm in study["s3"]["arms"]:
        claim(arm["reaches_reference"] and arm["converged"], f"S3 {arm['optimizer']} did not reach the reference")
        for p in arm["polished"]:
            claim(p["failure"] is None, f"S3 {arm['optimizer']}: a polish fit failed: {p['failure']}")
    # Unpolished, a search is its own estimator: its result is its best candidate, no local step
    # runs, and it is converged only on a declared stop test.
    for arm in study["s3"]["unpolished"]:
        claim(arm["objective"] == arm["search_best"], f"unpolished {arm['optimizer']}: the result is not the best candidate")
        claim(arm["local_iterations"] == 0, f"unpolished {arm['optimizer']}: a local optimizer ran")
        claim(arm["converged"] == (arm["stop"] in ("objective_flat", "sigma_collapsed")),
              f"unpolished {arm['optimizer']}: converged does not follow the stop")
    # CMA-ES with IPOP reaches a global minimum in every run on every analytic surface the smoke
    # tier holds; no run's budget is exceeded. Over the full tier's twenty seeds a two-dimensional
    # run that misses ends on its budget below the Rastrigin's best local minimum (0.995, amplitude
    # 10): inside the global basin, never converged to another minimum.
    for row in study["analytic"]:
        for run in row["runs"]:
            claim(run["evaluated"] <= row["budget"], f"{row['surface']} {row['algorithm']}: budget exceeded")
        if row["algorithm"] == "cma_es_ipop" and row["dimension"] == 2:
            if args.mode == "smoke":
                claim(row["runs_finding_the_global_minimum"] == len(row["runs"]),
                      f"{row['surface']}: cma_es_ipop missed the global minimum in a run")
            for run in row["runs"]:
                if run["best"] > 0.05:
                    claim(run["stop"] == "budget_exhausted" and run["best"] < 0.995,
                          f"{row['surface']}: a cma_es_ipop run missed the global basin, not only its budget")

    if FAILURES:
        for failure in FAILURES:
            print(f"FAILED: {failure}", file=sys.stderr)
        sys.exit(1)
    print(f"global start ({args.mode}): every stated claim holds")


if __name__ == "__main__":
    main()
