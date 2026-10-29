#!/usr/bin/env python3
"""The occasion fit's metric density study (issue #185): block-diagonal against dense.

Fits every fixture of `validation/occasion_metric_density/preregistration.json` with `mantra fit`
under each `--occasion-metric`, one fit at a time with the preregistered thread count, and writes
`reports/occasion_metric_density.json` (stamped with the revision, issue #279) and the figure. The
decision is the preregistered rule applied to what the fits did; `render_occasion_metric_density.py`
renders the page and checks the decision against the rule again.

    python3 validation/scripts/occasion_metric_density.py [ROOT]
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import stamp  # noqa: E402


def decide(prereg, fixtures):
    """The preregistered rule over `fixtures` ({id: {density: run}}); returns the gates."""
    rule = prereg["rule"]
    both = [f for f, runs in fixtures.items() if runs["block-diagonal"]["converged"] and runs["dense"]["converged"]]
    agree_rows = [{"fixture": f, "difference": fixtures[f]["dense"]["objective"] - fixtures[f]["block-diagonal"]["objective"]}
                  for f in both]
    ratio_rows = [{"fixture": f, "ratio": fixtures[f]["dense"]["iterations"] / max(1, fixtures[f]["block-diagonal"]["iterations"])}
                  for f in both]
    lost = [f for f, runs in fixtures.items() if runs["block-diagonal"]["converged"] and not runs["dense"]["converged"]]
    wall = {d: sum(fixtures[f][d]["wall_seconds"] for f in both) for d in ("block-diagonal", "dense")}
    shash = fixtures.get(rule["shash_fixture"])
    shash_gained = bool(shash) and shash["dense"]["converged"] and not shash["block-diagonal"]["converged"]
    gates = {
        "agree": {"pass": all(abs(r["difference"]) <= rule["objective_tolerance"] for r in agree_rows), "rows": agree_rows},
        "iterations": {"pass": all(r["ratio"] <= rule["iteration_ratio_limit"] for r in ratio_rows), "rows": ratio_rows},
        "no_loss": {"pass": not lost, "lost": lost},
        "benefit": {"pass": wall["dense"] < wall["block-diagonal"] or shash_gained,
                    "wall_seconds_where_both_converge": wall, "shash_gained": shash_gained},
        "both_converged": both,
    }
    passed = all(gates[g]["pass"] for g in ("agree", "iterations", "no_loss", "benefit"))
    gates["decision"] = "dense" if passed else "block-diagonal"
    return gates


def run(root, mantra, fixture, density, threads, scratch):
    output = scratch / f"{fixture['id']}.{density}.json"
    argv = [str(mantra), "fit", fixture["model"], fixture["events"], "--occasion-metric", density,
            "--max-iterations", str(fixture["max_iterations"]), "--no-uncertainty", "--threads", str(threads),
            "--output", str(output)]
    start = time.perf_counter()
    completed = subprocess.run(argv, cwd=root, capture_output=True, text=True)
    wall = time.perf_counter() - start
    if completed.returncode != 0:
        return {"failed": completed.stderr.strip()[-2000:], "converged": False, "wall_seconds": wall,
                "objective": None, "iterations": None}
    result = json.loads(output.read_text())
    trace = result["iterations"]
    return {
        "converged": result["converged"],
        "objective": result["objective"],
        "iterations": len(trace),
        "final_gradient_norm": trace[-1]["gradient_norm"] if trace else None,
        "curvature_fallbacks": sum(1 for it in trace if it.get("used_curvature_fallback")),
        "counters": result["counters"],
        "wall_seconds": wall,
        "metric": result["metric"],
        "trace": [{"iteration": it["iteration"], "objective": it["objective"], "gradient_norm": it["gradient_norm"]}
                  for it in trace],
    }


def draw(prereg, fixtures, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import dashboard_style

    dashboard_style.use()
    ids = [f["id"] for f in prereg["fixtures"]]
    columns = 3
    rows = (len(ids) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(13, 3.8 * rows), squeeze=False)
    for ax, fixture in zip(axes.flat, ids):
        for i, density in enumerate(prereg["densities"]):
            trace = fixtures[fixture][density].get("trace") or []
            if trace:
                ax.plot([t["iteration"] for t in trace], [t["gradient_norm"] for t in trace],
                        color=dashboard_style.SERIES[i], label=density, linewidth=1.4)
        ax.set_yscale("log")
        ax.set_title(fixture, fontsize=10)
        ax.set_xlabel("iteration")
        ax.set_ylabel("gradient norm")
    for ax in list(axes.flat)[len(ids):]:
        ax.axis("off")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path.with_suffix(".svg"))
    fig.savefig(path.with_suffix(".png"), dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    layer = root / "validation" / "occasion_metric_density"
    prereg = json.loads((layer / "preregistration.json").read_text())
    mantra = root / "target" / "release" / "mantra"
    scratch = root / "target" / "occasion_metric_density"
    scratch.mkdir(parents=True, exist_ok=True)
    fixtures = {}
    for fixture in prereg["fixtures"]:
        fixtures[fixture["id"]] = {}
        for density in prereg["densities"]:
            outcome = run(root, mantra, fixture, density, prereg["threads"], scratch)
            fixtures[fixture["id"]][density] = outcome
            print(f"{fixture['id']:28s} {density:15s} converged={outcome['converged']} "
                  f"iterations={outcome['iterations']} objective={outcome['objective']} "
                  f"wall={outcome['wall_seconds']:.1f}s", flush=True)
    report = {"schema": "mantra.validation.occasion-metric-density/v1", "threads": prereg["threads"],
              "fixtures": fixtures, "gates": decide(prereg, fixtures)}
    stamp(report, root)
    (layer / "reports" / "occasion_metric_density.json").write_bytes((json.dumps(report, indent=1) + "\n").encode())
    draw(prereg, fixtures, layer / "assets" / "occasion-metric-density")
    print(f"decision: {report['gates']['decision']}")


if __name__ == "__main__":
    main()
