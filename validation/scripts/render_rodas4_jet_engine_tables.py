#!/usr/bin/env python3
"""Render the two engine-test tables of `validation/rodas4_jet_comparison/README.md` from their reports
(issue #174; the study is issue #145).

Both tables come from `mantra-engine` unit tests that write a report when `MANTRA_RODAS4_JET_REPORT_DIR`
is set (`just rodas4-jet-engine-tables`):

* `reports/rodas4_jet_tolerance_convergence.json`: `rodas4_jet`'s derivatives against the analytical
  one-compartment kernel at four tightening tolerances (decision-gate Q3);
* `reports/rodas4_jet_primal_crossover.json`: the wall time of the generic jet LU against the
  primal-factorization LU over the physical dimension (decision-gate Q6, and the `n_phys` threshold of the
  production dispatch).

What the page says about the tables is asserted here, so a rerun that moves a claim fails instead of leaving
the page stale: the error falls monotonically by roughly two orders of magnitude per two orders of tolerance
tightening, and formulation 2 is about break-even at `n_phys` 1 to 2, ahead from `n_phys` 4 onward and
increasingly so, in a release build.

`--check` writes nothing and fails when the page is not what the committed reports render to.

    python3 validation/scripts/render_rodas4_jet_engine_tables.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

LAYER = Path("validation/rodas4_jet_comparison")


def sci(value, digits=2):
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def tolerance(value):
    mantissa, exponent = f"{value:.0e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def convergence_block(report):
    rows = report["rows"]
    errors = [row["max_abs_relative_error"] for row in rows]
    for before, after in zip(errors, errors[1:]):
        if not 10.0 <= before / after <= 1000.0:
            raise SystemExit(
                f"the error falls {before / after:.1f}x over two decades of tolerance, not roughly 100x: {errors}"
            )
    return table(
        ["rtol / atol", "max abs relative error vs analytical kernel"],
        ["---", "---:"],
        [[f"{tolerance(row['rtol'])} / {tolerance(row['atol'])}", sci(row["max_abs_relative_error"])] for row in rows],
    )


def crossover_block(report):
    if report["debug_assertions"]:
        raise SystemExit("the crossover report was written by a debug build; run it with --release")
    rows = report["rows"]
    speedup = {row["n_phys"]: row["jet_lu_us"] / row["primal_jet_lu2_us"] for row in rows}
    sizes = sorted(speedup)
    ahead_from = next((n for n in sizes if all(speedup[m] >= 1.0 for m in sizes if m >= n)), None)
    if ahead_from is None:
        raise SystemExit(f"formulation 2 is not ahead at the largest n_phys: {speedup}")
    if speedup[sizes[-1]] < 1.5 or speedup[sizes[-1]] <= speedup[ahead_from]:
        raise SystemExit(f"formulation 2 is not decisively ahead, and growing, at the largest n_phys: {speedup}")
    behind = [n for n in sizes if n < ahead_from]
    if not behind:
        raise SystemExit(f"formulation 2 is ahead at every n_phys; the page's crossover reading must be revisited: {speedup}")
    body = table(
        ["`n_phys`", "`JetLu` (formulation 1), us", "`PrimalJetLu2` (formulation 2), us", "speedup"],
        ["---:", "---:", "---:", "---:"],
        [
            [str(row["n_phys"]), f"{row['jet_lu_us']:.2f}", f"{row['primal_jet_lu2_us']:.2f}", f"{speedup[row['n_phys']]:.2f}x"]
            for row in rows
        ],
    )
    return body + (
        f"\n\nA crossover that grows with the physical dimension: formulation 2 (primal factorization reused) is slower than "
        f"formulation 1 through `n_phys` = {behind[-1]} (down to {min(speedup[n] for n in behind):.2f}x), ahead from "
        f"`n_phys` = {ahead_from} on, and {speedup[sizes[-1]]:.2f}x ahead at `n_phys` = {sizes[-1]}. The table times the solve of a "
        "factored system, not the factorization."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)
    reports = root / LAYER / "reports"
    convergence = json.loads((reports / "rodas4_jet_tolerance_convergence.json").read_text())
    crossover = json.loads((reports / "rodas4_jet_primal_crossover.json").read_text())
    render(
        root / LAYER / "README.md",
        {"tolerance-convergence": convergence_block(convergence), "primal-crossover": crossover_block(crossover)},
        args.check,
        "python3 validation/scripts/render_rodas4_jet_engine_tables.py",
    )


if __name__ == "__main__":
    main()
