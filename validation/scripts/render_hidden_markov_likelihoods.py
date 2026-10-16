#!/usr/bin/env python3
"""Render the cost paragraph of `validation/hidden_markov_likelihoods/README.md` from
`reports/evidence.json` (issue #174). The evidence block is owned by its own script. `--check` writes
nothing and fails when the page is out of date.

    python3 validation/scripts/render_hidden_markov_likelihoods.py [ROOT] [--check]
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render  # noqa: E402


def cost_block(evidence):
    runs = evidence["recovery"]["runs"]
    seconds = [r["seconds"] for r in runs]
    assembly = evidence["implementation"]["theta"]["monte_carlo_metric"]
    info = evidence["information"]
    return (
        "Every row above except \"recovery through the default `Rtr`\" is also exercised every commit by\n"
        "`crates/*/tests/hidden_markov_*.rs` (part of `just check`). The recovery fits are most of the cost of\n"
        f"`examples/hidden_markov_evidence.rs` ({len(runs)} seeds, {sum(seconds):.1f} s of fits in `reports/evidence.json`, median\n"
        f"{statistics.median(seconds):.2f} s per fit; profiled: almost entirely inside `fit_rtr_with_hessian_action`'s Monte Carlo\n"
        "metric assembly, expected since this likelihood has no per-record Fisher weight), so `just validation` no longer\n"
        "regenerates this file's evidence/plots inline: run `just hidden-markov-evidence-full` on demand instead. The\n"
        f"isolated {assembly['replicates']}-replicate/{assembly['subjects']}-subject assembly takes {assembly['seconds_per_assembly']:.3f} s "
        f"(`theta.monte_carlo_metric.seconds_per_assembly`) and the {info['samples']}-replicate/{info['subjects']}-subject "
        f"information-accuracy check {info['seconds']:.3f} s. Issue #229 profiled *why* that assembly was expensive:\n"
        "`monte_carlo_score_information` ran its Monte Carlo replicates as separate, sequential rayon dispatches of only a few\n"
        "subjects each, rather than one dispatch across all replicates, so dispatch/join overhead, not the per-subject\n"
        "computation itself, dominated wall time (see History). Batching every `monte_carlo_*_score_information` variant's\n"
        "replicates into one dispatch (`crates/mantra-information/src/monte_carlo.rs`) is a pure dispatch-mechanics change:\n"
        "regenerating this file's evidence immediately before and after landing the fix reproduced every seed's iteration\n"
        "count, convergence flag and objective value to full float precision (the fit behavior is unchanged) and shortened\n"
        "the timings above."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "hidden_markov_likelihoods"
    evidence = json.loads((layer / "reports" / "evidence.json").read_text())
    render(
        layer / "README.md",
        {"cost": cost_block(evidence)},
        args.check,
        "python3 validation/scripts/render_hidden_markov_likelihoods.py .",
    )


if __name__ == "__main__":
    main()
