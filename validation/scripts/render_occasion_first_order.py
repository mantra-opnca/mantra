#!/usr/bin/env python3
"""Render `validation/occasion_first_order/README.md` from its two on-demand reports (issue #315):
`reports/pipeline_kernels.json` (`just occasion-first-order-kernels`) and
`reports/pipeline_k181.json` (`just occasion-first-order-k181`), and its figure.

Fails when a statement of the page no longer holds:

* on every kernel and start where the direct fit converged, the Pi-kept-declared arm converged to
  the direct fit's objective within 1e-6 (relative);
* on zero-order elimination from the far start, the direct fit did not converge, the staged arm
  stopped with `pi^2` at its boundary, and the Pi-kept-declared arm reached the objective of the
  near start's direct fit within 1e-6;
* the staged Laplace stage took fewer iterations than the direct fit on at least 8 of the 10 cases.

`--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_occasion_first_order.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from readme_blocks import render, table  # noqa: E402

AGREEMENT = 1e-6


def fail(message):
    raise SystemExit(f"occasion_first_order: {message}")


def relative(a, b):
    return abs(a - b) / max(abs(b), 1.0)


def mark(converged):
    return "yes" if converged else "**no**"


def kernels_table(report):
    rows, fewer = [], 0
    cases = report["cases"]
    near = {c["kernel"]: c["direct"]["laplace"]["objective"] for c in cases if c["start"] == "near"}
    for c in cases:
        direct, fo = c["direct"]["laplace"], c["staged"]["first_order"]
        staged, declared = c["staged"]["laplace"], c["staged_declared_pi"]["laplace"]
        fewer += staged["iterations"] < direct["iterations"]
        if direct["converged"] and not (
                declared["converged"] and relative(declared["objective"], direct["objective"]) <= AGREEMENT):
            fail(f"{c['kernel']} {c['start']}: the Pi-kept-declared arm did not reach the direct objective")
        rows.append([
            f"`{c['kernel']}`", f"{c['start']} ({c['start_factor']}x)",
            f"{mark(direct['converged'])}, {direct['iterations']}", f"{direct['objective']:.4f}",
            f"{fo['iterations']}, {fo['pi']:.3g}",
            f"{mark(staged['converged'])}, {staged['iterations']}", f"{staged['objective'] - direct['objective']:+.2e}",
            f"{staged['pi']:.3g}",
            f"{mark(declared['converged'])}, {declared['iterations']}",
            f"{declared['objective'] - direct['objective']:+.2e}", f"{declared['pi']:.3g}",
        ])
    zero = next(c for c in cases if c["kernel"] == "zero_order" and c["start"] == "far")
    if zero["direct"]["laplace"]["converged"]:
        fail("zero-order from the far start: the direct fit converged")
    if zero["staged"]["laplace"]["pi"] > 1e-12:
        fail("zero-order from the far start: the staged arm's pi^2 is not at its boundary")
    if relative(zero["staged_declared_pi"]["laplace"]["objective"], near["zero_order"]) > AGREEMENT:
        fail("zero-order from the far start: the Pi-kept-declared arm missed the near start's optimum")
    if fewer < 8:
        fail(f"the staged Laplace stage took fewer iterations on {fewer} of {len(cases)} cases")
    header = ["kernel", "start", "direct: converged, iterations", "direct: objective",
              "first-order: iterations, pi^2", "staged: converged, iterations", "staged: objective - direct",
              "staged: pi^2", "Pi kept declared: converged, iterations", "Pi kept declared: objective - direct",
              "Pi kept declared: pi^2"]
    align = ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"]
    stamp = f"Computed at `{report['head'][:10]}`{' (dirty tree)' if report['working_tree_dirty'] else ' (clean tree)'}; " \
            f"{report['subjects']} subjects per kernel, true `pi^2 = {report['truth']['pi']}`, " \
            f"staged Laplace stage faster than direct on {fewer} of {len(cases)} cases."
    return stamp + "\n\n" + table(header, align, rows)


def k181_table(report):
    direct, arms = report["direct"], report["arms"]
    rows = [["iterations", str(direct["iterations"])], ["objective", f"{direct['objective']:.4f}"],
            ["`pi^2`", f"{direct['pi_variance']:.4g}"], ["wall time (min)", f"{direct['wall_seconds'] / 60:.1f}"]]
    columns = ["direct (`validation/iov_fitting` section 5)"]
    for name, arm in arms.items():
        fo, laplace = arm["first_order"], arm["laplace"]
        columns.append({"staged": "staged", "staged_declared_pi": "staged, Pi kept declared"}[name])
        rows[0].append(f"{fo.get('iterations', '-')} first-order + {laplace.get('iterations', '-')} Laplace"
                       f" ({'converged' if laplace.get('converged') else 'not converged'})")
        rows[1].append(f"{laplace['objective']:.4f}" if "objective" in laplace else laplace.get("outcome", "-"))
        rows[2].append(f"{fo.get('pi_variance', float('nan')):.4g} then {laplace.get('pi_variance', float('nan')):.4g}")
        rows[3].append(f"{arm['wall_seconds'] / 60:.1f}")
    stamp = f"Computed at `{report['head'][:10]}`{' (dirty tree)' if report['working_tree_dirty'] else ' (clean tree)'}; " \
            f"the direct fit at `{direct['head'][:10]}`."
    return stamp + "\n\n" + table(["", *columns], ["---", *["---:"] * len(columns)], rows)


def figure(report, path):
    import matplotlib.pyplot as plt
    import numpy as np
    import dashboard_style as style

    style.use()
    cases = report["cases"]
    short = {"michaelis_menten": "MM", "zero_order": "zero order", "matrix_exponential": "matrix exp"}
    labels = [f"{short.get(c['kernel'], c['kernel'])}\n{c['start']}" for c in cases]
    series = [
        ("direct", [c["direct"]["laplace"]["iterations"] for c in cases], style.TEAL),
        ("staged", [c["staged"]["laplace"]["iterations"] for c in cases], style.ORANGE),
        ("Pi kept declared", [c["staged_declared_pi"]["laplace"]["iterations"] for c in cases], style.PURPLE),
    ]
    x = np.arange(len(cases))
    width = 0.27
    fig, ax = plt.subplots(figsize=(9.0, 3.6))
    for k, (label, values, color) in enumerate(series):
        ax.bar(x + (k - 1) * width, values, width, label=label, color=color)
    for i, c in enumerate(cases):
        if not c["direct"]["laplace"]["converged"]:
            ax.annotate("not converged", (x[i] - width, c["direct"]["laplace"]["iterations"]),
                        ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("Laplace-stage iterations")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "occasion_first_order"
    # Each study renders its own block; a report not yet written leaves its block as it is (the
    # registry's `needs` makes `--check` fail on a missing one).
    blocks = {}
    kernels_path, k181_path = layer / "reports" / "pipeline_kernels.json", layer / "reports" / "pipeline_k181.json"
    if kernels_path.exists():
        kernels = json.loads(kernels_path.read_text())
        blocks["kernels"] = kernels_table(kernels)
        if not args.check:
            (layer / "assets").mkdir(exist_ok=True)
            figure(kernels, layer / "assets" / "laplace_iterations.png")
    if k181_path.exists():
        blocks["k181"] = k181_table(json.loads(k181_path.read_text()))
    render(layer / "README.md", blocks, args.check, "python3 validation/scripts/render_occasion_first_order.py")


if __name__ == "__main__":
    main()
