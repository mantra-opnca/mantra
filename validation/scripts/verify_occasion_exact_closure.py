#!/usr/bin/env python3
"""Assert what validation/occasion_exact_closure/README.md states (issue #293, milestone M1).

    python3 validation/scripts/verify_occasion_exact_closure.py [ROOT]
"""

import json
import sys
from pathlib import Path


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    report = json.loads((root / "validation/occasion_exact_closure/reports/occasion_exact_closure.json").read_text())
    failures = []

    def check(condition, message):
        if not condition:
            failures.append(message)

    for row in report["accuracy"] + report["pivot_sweep"]:
        exact = row["errors"]["exact"]
        default = row["errors"]["linearized_mode_finite_difference"]
        check(exact < 1e-9, f"exact gradient error {exact} at {row.get('case', row.get('pivot'))}")
        check(default < 1e-6, f"default gradient error {default} at {row.get('case', row.get('pivot'))}")
        check(exact < default, f"exact not below the default at {row.get('case', row.get('pivot'))}")
    for row in report["hessian_sweep"]:
        check(row["exact_laplace_hessian"] < 1e-5,
              f"exact Hessian error {row['exact_laplace_hessian']} at {row['block']} {row['pivot']}")
    pi = {row["pivot"]: row for row in report["hessian_sweep"] if row["block"] == "pi"}
    check(pi[1e-7]["held_factor_conditional_hessian"] > 1e-2,
          "the held-factor conditional Hessian no longer fails at a Pi pivot of 1e-7")
    check(pi[1e-3]["held_factor_conditional_hessian"] < 1e-6,
          "the held-factor conditional Hessian already fails at a Pi pivot of 1e-3")
    for row in report["fits"]:
        arms = row["arms"]
        check(arms["exact"]["converged"] and arms["secant"]["converged"],
              f"a fit at {row['occasions']} occasions did not converge")
        check(row["objective_difference"] < 1e-8,
              f"exact and secant optima differ by {row['objective_difference']} at {row['occasions']} occasions")
    entries = [row["fourth_order_carrier_entries"] for row in report["cost"]]
    check(all(b > a for a, b in zip(entries, entries[1:])), "carrier size is not increasing in occasions")
    if failures:
        raise SystemExit("verify_occasion_exact_closure: " + "; ".join(failures))
    print("verify_occasion_exact_closure: every stated claim holds")


if __name__ == "__main__":
    main()
