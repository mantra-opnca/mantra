#!/usr/bin/env python3
"""Render `validation/neural_fit_scaling/README.md`'s tables and figure from
`reports/neural_fit_scaling.json` (issue #103). `--check` writes nothing and fails when the page is
out of date.

    python3 validation/scripts/render_neural_fit_scaling.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

ARMS = ("closure", "forward_jet", "network_reverse")


def arm(case, name):
    return next((a for a in case["arms"] if a["arm"] == name), None)


def seconds(entry):
    if entry is None:
        return "not run"
    if entry["status"] != "ok":
        return f"{entry['status']} ({entry.get('elapsed_seconds', '?')} s)"
    return f"{entry['median_seconds']:.4g}"


def mib(entry):
    if entry is None or entry["status"] != "ok":
        return "-"
    return f"{entry['peak_rss_bytes'] / 2 ** 20:.0f}"


def gradients_block(report):
    rows = []
    for case in report["cases"]:
        nr, fj = arm(case, "network_reverse"), arm(case, "forward_jet")
        ratio = "-"
        if nr and fj and nr["status"] == "ok" and fj["status"] == "ok":
            ratio = f"{nr['median_seconds'] / fj['median_seconds']:.3f}"
        rows.append([case["tier"], case["weights"], case["q"], case["subjects"],
                     seconds(arm(case, "closure")), seconds(fj), seconds(nr), ratio,
                     mib(arm(case, "closure")), mib(fj), mib(nr)])
    return table(["tier", "weights", "q", "subjects", "closure s", "forward-jet s",
                  "network_reverse s", "time ratio nr/fj", "closure MiB", "forward-jet MiB",
                  "network_reverse MiB"],
                 [":---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:",
                  "---:"], rows)


def fits_block(report):
    budget = report["predeclared"]["fits"]["max_iterations"]
    rows = []
    for entry in report["fits"]:
        for name in ("network_reverse", "full_closure"):
            fit = entry.get(name)
            if fit is None:
                continue
            if fit["status"] != "ok":
                rows.append([entry["tier"], name, fit["status"], "-", "-", f"{fit['seconds']}"])
                continue
            stop = ("yes" if fit["converged"] else
                    "no (iteration budget)" if fit["iterations"] >= budget else "no (own stop)")
            rows.append([entry["tier"], name, stop,
                         f"{fit['objective']:.10g}", fit["iterations"], f"{fit['seconds']}"])
    return table(["tier", "gradient", "converged", "objective (MAP)", "iterations", "seconds"],
                 [":---", ":---", ":---", "---:", "---:", "---:"], rows)


def gates_block(report):
    gates = report["gates"]
    rows = []
    g1 = gates["G1_agreement"]["rows"]
    worst = {against: max((r["worst"] for r in g1 if r["against"] == against), default=None)
             for against in ("forward_jet", "closure")}
    rows.append(["G1 agreement", ", ".join(
        f"worst vs {k}: {v:.2e}" for k, v in worst.items() if v is not None),
        "pass" if gates["G1_agreement"]["passed"] else "FAIL"])
    g2 = gates["G2_cost_at_256"]["rows"]
    rows.append(["G2 cost at 261 weights", "; ".join(
        f"{r['case']}: time {r['time_ratio']:.3f}, RSS {r['rss_ratio']:.3f}" if "time_ratio" in r
        else f"{r['case']}: forward-jet {r['forward_jet']}" for r in g2),
        "pass" if gates["G2_cost_at_256"]["passed"] else "FAIL"])
    g3 = gates["G3_scaling"]["rows"]
    rows.append(["G3 slope 63 to 977 weights", "; ".join(
        f"{r['case']}: {r['slope']:.2f}" if r["slope"] is not None else f"{r['case']}: -"
        for r in g3), "pass" if gates["G3_scaling"]["passed"] else "FAIL"])
    g4 = gates["G4_fits"]["rows"]
    rows.append(["G4 fits", "; ".join(f"{r['tier']}: {'pass' if r['passed'] else 'fail'}"
                                     for r in g4),
                 "pass" if gates["G4_fits"]["passed"] else "FAIL"])
    rows.append(["failures", f"{report['failed_arms_and_fits']} arms or fits failed or stopped by "
                 "a time or memory budget; "
                 f"{report['failed_subjects']} failed subjects", "counted"])
    return table(["gate", "measured", "verdict"], [":---", ":---", ":---"], rows)


def figure(report, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullLocator

    import dashboard_style as style

    style.use()
    weights = sorted({c["weights"] for c in report["cases"]})
    budget = report.get("predeclared", {}).get("gradient_budget", {}).get("timeout_seconds", 1200)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharex=True, sharey=True)
    colors = {"closure": style.ORANGE, "forward_jet": style.PURPLE, "network_reverse": style.TEAL}
    for axis, q in zip(axes, (1, 3)):
        for name in ARMS:
            for subjects, marker, dash in ((50, "o", "--"), (200, "s", "-")):
                cases = [c for c in report["cases"] if c["q"] == q and c["subjects"] == subjects]
                points = [(c["weights"], arm(c, name)["median_seconds"]) for c in cases
                          if arm(c, name) and arm(c, name)["status"] == "ok"]
                if points:
                    xs, ys = zip(*points)
                    axis.plot(xs, ys, marker=marker, linestyle=dash, color=colors[name],
                              label=f"{name.replace('_', '-')}, {subjects} subjects")
                # An arm past its time budget is drawn at the budget, pointing up: it took
                # longer. One past its memory budget never gave a time and is drawn as a cross.
                # Set apart by subject count (50 left, 200 right) so neither hides the other.
                nudge = 0.92 if subjects == 50 else 1.08
                for status, marker in (("timeout", "^"), ("memory_budget", "X")):
                    over = [c["weights"] * nudge for c in cases
                            if arm(c, name) and arm(c, name)["status"] == status]
                    if over:
                        axis.scatter(over, [budget] * len(over), marker=marker, s=70,
                                     color=colors[name], edgecolor=style.TEXT_LIGHT,
                                     linewidth=0.6, zorder=5)
        # Linear growth from network_reverse's first point, to read the slope against.
        start = [arm(c, "network_reverse")["median_seconds"] for c in report["cases"]
                 if c["q"] == q and c["subjects"] == 200 and c["weights"] == weights[0]
                 and arm(c, "network_reverse") and arm(c, "network_reverse")["status"] == "ok"]
        if start:
            axis.plot(weights, [start[0] * w / weights[0] for w in weights], color=style.TEXT_MUTED,
                      linestyle=":", linewidth=1.2, label="linear in weights (slope 1)")
        axis.axhline(budget, color=style.TEXT_MUTED, linewidth=0.8, linestyle="-.")
        axis.text(weights[0], budget * 1.15, f"time budget {budget} s (triangle: over it; cross: over the memory budget)",
                  color=style.TEXT_MUTED, fontsize=9, va="bottom")
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.xaxis.set_major_locator(FixedLocator(weights))
        axis.xaxis.set_minor_locator(NullLocator())
        axis.set_xticklabels([str(w) for w in weights])
        axis.set_xlabel("network weights")
        axis.set_title(f"{q} random effect{'s' if q > 1 else ''}")
        axis.grid(True, which="major")
    # Headroom over the budget line for its label and the over-budget markers (axes shared).
    axes[0].set_ylim(axes[0].get_ylim()[0], budget * 6)
    axes[0].set_ylabel("population gradient, median seconds")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"Date": None} if str(path).endswith(".svg") else None)
    plt.close(fig)


def invariance_block(layer):
    """The old-build versus new-build gate run across the network work, from its own report."""
    path = layer / "reports" / "execution_invariance_f9c9fdb8.json"
    gate = json.loads(path.read_text())
    stale = gate["expected_patterns_without_a_difference"]
    rows = [["baseline", f"`{gate['baseline'][:8]}` (the roadmap move just before the network grammar)"],
            ["new build", f"`{gate['head'][:8]}`" +
             (" (dirty tree)" if gate["working_tree_dirty"] else " (clean tree)")],
            ["cases", str(gate["cases"])],
            ["byte-identical", str(gate["identical"])],
            ["unexpected differences", str(len(gate["unexpected_differences"]))],
            ["recorded expected patterns that matched nothing", str(len(stale))]]
    note = (f"The gate's exit status was a failure only through the last row: its {len(stale)} "
            "recorded expected patterns describe changes against its own older baseline "
            f"(`{gate['control']['baseline'][:8]}`), which lie before this one.") if stale else ""
    return table(["measure", "value"], [":---", ":---"], rows) + ("\n\n" + note if note else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "neural_fit_scaling"
    path = layer / "reports" / "neural_fit_scaling.json"
    if not path.exists():
        # The predeclared study has not run yet: the page states the protocol and nothing else.
        print(f"{path} is not written yet; nothing to render")
        return
    report = json.loads(path.read_text())
    if not args.check:
        figure(report, layer / "assets" / "neural_gradient_scaling.svg")
    render(layer / "README.md",
           {"gates": gates_block(report), "gradients": gradients_block(report),
            "fits": fits_block(report), "invariance": invariance_block(layer)},
           args.check, "python3 validation/scripts/render_neural_fit_scaling.py .")


if __name__ == "__main__":
    main()
