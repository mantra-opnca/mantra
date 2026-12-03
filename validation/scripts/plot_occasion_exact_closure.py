#!/usr/bin/env python3
"""Figure of the exact occasion closure study (issue #293, milestone M1).

Left: the Hessian against a central difference of the closure's own gradient as Pi's last Cholesky
pivot shrinks, the exact closure (moving basis) beside the default closure's conditional-term
Hessian (the basis that holds the factor). Right: the size of one fourth-order carrier of the exact
pass by occasion count (deterministic; the timings are in the report, not the figure).

    python3 validation/scripts/plot_occasion_exact_closure.py [ROOT]
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dashboard_style as ds  # noqa: E402


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    layer = root / "validation/occasion_exact_closure"
    report = json.loads((layer / "reports/occasion_exact_closure.json").read_text())
    ds.use()
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))

    pi = [row for row in report["hessian_sweep"] if row["block"] == "pi"]
    pivots = [row["pivot"] for row in pi]
    left.loglog(pivots, [row["exact_laplace_hessian"] for row in pi], "o-", color=ds.TEAL,
                label="exact closure (moving basis)")
    left.loglog(pivots, [row["held_factor_conditional_hessian"] for row in pi], "s--",
                color=ds.ORANGE, label="default conditional term (held factor)")
    left.invert_xaxis()
    left.set_xlabel("Pi's last Cholesky pivot")
    left.set_ylabel("largest relative Hessian error")
    left.set_title("Hessian as Pi goes singular")
    left.legend(loc="upper left", fontsize=8)

    cost = report["cost"]
    occasions = [row["occasions"] for row in cost]
    right.semilogy(occasions, [row["fourth_order_carrier_entries"] for row in cost], "o-",
                   color=ds.TEAL, label="entries of one fourth-order carrier (Hessian grading)")
    right.set_xlabel("occasions per subject")
    right.set_ylabel("entries")
    right.set_title("Size of the exact pass by occasion count")
    right.legend(loc="lower right", fontsize=8)

    figure.tight_layout()
    for ext in ("png", "svg"):
        figure.savefig(layer / f"assets/occasion-exact-closure.{ext}", dpi=150)
    print("wrote validation/occasion_exact_closure/assets/occasion-exact-closure.{png,svg}")


if __name__ == "__main__":
    main()
