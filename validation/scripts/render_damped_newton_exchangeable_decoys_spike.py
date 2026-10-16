#!/usr/bin/env python3
"""Render the measured numbers of `validation/damped_newton_exchangeable_decoys_spike/README.md` from
`reports/spike.json` (issue #174): the curvature oracle's eigenvalues and the `DampedNewton` iteration
trace per decoy count `q`. `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_damped_newton_exchangeable_decoys_spike.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402


def eigenvalue_list(values):
    return "[" + ", ".join(f"{value:.1f}" for value in values) + "]"


def curvature_block(records):
    rows = []
    for record in records:
        curvature = record["curvature_at_true_mode"]
        q = record["q"]
        near = curvature["eigenvalues_near_prior_only"]
        note = f"{near}/{q}" + (" (no orthogonal subspace to test)" if q == 1 else "")
        rows.append(
            [
                str(q),
                f"`{eigenvalue_list(curvature['eigenvalues_ascending'])}`",
                "yes" if curvature["fisher_scoring_converged"] else "**no**",
                note,
            ]
        )
    return table(
        ["`q`", "eigenvalues (ascending)", "`FisherScoring` converged", f"eigenvalues at prior-only `{records[0]['curvature_at_true_mode']['expected_prior_only_eigenvalue']:.1f}`"],
        ["---:", "---", "---", "---:"],
        rows,
    )


def curvature_summary(records):
    prior = records[0]["curvature_at_true_mode"]["expected_prior_only_eigenvalue"]
    worst = 0.0
    for record in records:
        eigenvalues = record["curvature_at_true_mode"]["eigenvalues_ascending"]
        worst = max(worst, max(eigenvalues) / min(eigenvalues))
    matched = all(
        record["curvature_at_true_mode"]["eigenvalues_near_prior_only"] == record["q"] - 1 for record in records
    )
    unconverged = [str(r["q"]) for r in records if not r["curvature_at_true_mode"]["fisher_scoring_converged"]]
    verdict = (
        f"For every `q` the oracle finds `q-1` eigenvalues at the prior-only `{prior:.1f}` and one larger "
        if matched
        else "The oracle does **not** find `q-1` eigenvalues at the prior-only value at every `q`; "
    )
    text = (
        f"{verdict}data-term eigenvalue, as the hand analysis predicts; the largest condition number is "
        f"{worst:.1f}, so the surface is not remotely singular or ill-conditioned."
    )
    if unconverged:
        text += (
            f" `FisherScoring` did not report convergence at `q = {', '.join(unconverged)}` "
            "(there `eta_star` is its last iterate, so that row is the Hessian at an unconverged point; at "
            "`q = 1` it has one eigenvalue and tests nothing about the prior-only direction)."
        )
    return text


def converged_at(trace):
    for entry in trace:
        if entry["converged"]:
            return entry
    return None


def trace_block(records):
    caps = [entry["eta_max_iterations"] for entry in records[0]["damped_newton_trace"]]
    rows = []
    for record in records:
        trace = record["damped_newton_trace"]
        first = converged_at(trace)
        last = trace[-1]
        if first is None:
            rows.append([str(record["q"]), f"never within {caps[-1]}", f"{last['gradient_norm']:.3e}"])
        else:
            rows.append([str(record["q"]), str(first["iterations_used"]), f"{last['gradient_norm']:.3e}"])
    return table(
        ["`q`", "converges by iteration", f"gradient norm at cap {caps[-1]}"],
        ["---:", "---:", "---:"],
        rows,
    )


def trace_summary(records):
    caps = [entry["eta_max_iterations"] for entry in records[0]["damped_newton_trace"]]
    worst = max(converged_at(r["damped_newton_trace"])["iterations_used"] for r in records if converged_at(r["damped_newton_trace"]))
    every = all(converged_at(r["damped_newton_trace"]) for r in records)
    # Once converged, a larger cap changes nothing: the search stops on its own tolerance.
    flat = all(
        entry["iterations_used"] == converged_at(r["damped_newton_trace"])["iterations_used"]
        for r in records
        if converged_at(r["damped_newton_trace"])
        for entry in r["damped_newton_trace"]
        if entry["eta_max_iterations"] >= converged_at(r["damped_newton_trace"])["eta_max_iterations"]
    )
    qs = ", ".join(str(r["q"]) for r in records)
    if every and flat:
        return (
            f"With the fix, `DampedNewton` converges at every `q` in `[{qs}]` within {worst} iterations, "
            f"and a larger cap (up to {caps[-1]}) changes nothing, because the search stops on its own tolerance."
        )
    raise SystemExit("the iteration trace no longer supports the page's conclusion; rewrite the prose")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "damped_newton_exchangeable_decoys_spike"
    records = json.loads((layer / "reports" / "spike.json").read_text())
    render(
        layer / "README.md",
        {
            "curvature": curvature_block(records),
            "curvature-summary": curvature_summary(records),
            "trace": trace_block(records),
            "trace-summary": trace_summary(records),
        },
        args.check,
        "python3 validation/scripts/render_damped_newton_exchangeable_decoys_spike.py",
    )


if __name__ == "__main__":
    main()
