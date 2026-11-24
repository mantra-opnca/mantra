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
IN_RHS_ARMS = ("closure", "forward_jet", "forward_jet_rodas4_jet", "network_forward")
LABELS = {"closure": "closure", "forward_jet": "forward-jet", "network_reverse": "network-reverse",
          "network_forward": "network-forward", "forward_jet_rodas4_jet": "forward-jet on Rodas4Jet"}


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


def figure(report, path, arms=ARMS, qs=(1, 3), reference="network_reverse", reruns=()):
    """Median gradient time against weights, one panel per q, a line per arm and subject count.
    `reference` is the arm whose first point starts the slope-one guide; `reruns` are arms run
    again under another budget, drawn hollow beside the declared run's."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullLocator

    import dashboard_style as style

    style.use()
    weights = sorted({c["weights"] for c in report["cases"]})
    budget = report.get("predeclared", {}).get("gradient_budget", {}).get("timeout_seconds", 1200)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharex=True, sharey=True)
    colors = {"closure": style.ORANGE, "forward_jet": style.PURPLE, "network_reverse": style.TEAL,
              "network_forward": style.TEAL, "forward_jet_rodas4_jet": style.PINK}
    counts = sorted({c["subjects"] for c in report["cases"]})
    styles = dict(zip(counts, (("o", "--"), ("s", "-"))))
    for axis, q in zip(axes, qs):
        for name in arms:
            for subjects in counts:
                marker, dash = styles[subjects]
                cases = [c for c in report["cases"] if c["q"] == q and c["subjects"] == subjects]
                points = [(c["weights"], arm(c, name)["median_seconds"]) for c in cases
                          if arm(c, name) and arm(c, name)["status"] == "ok"]
                if points:
                    xs, ys = zip(*points)
                    axis.plot(xs, ys, marker=marker, linestyle=dash, color=colors[name],
                              label=f"{LABELS[name]}, {subjects} subjects")
                # An arm past its time budget is drawn at the budget, pointing up: it took
                # longer. One past its memory budget never gave a time and is drawn as a cross.
                # Set apart by subject count (50 left, 200 right) so neither hides the other.
                nudge = 0.92 if subjects == counts[0] else 1.08
                for status, marker in (("timeout", "^"), ("memory_budget", "X")):
                    over = [c["weights"] * nudge for c in cases
                            if arm(c, name) and arm(c, name)["status"] == status]
                    if over:
                        axis.scatter(over, [budget] * len(over), marker=marker, s=70,
                                     color=colors[name], edgecolor=style.TEXT_LIGHT,
                                     linewidth=0.6, zorder=5)
        drawn = [r for r in reruns if r["q"] == q and r["status"] == "ok"]
        for index, rerun in enumerate(drawn):
            marker, _ = styles[rerun["subjects"]]
            axis.scatter([rerun["weights"]], [rerun["median_seconds"]], marker=marker, s=60,
                         facecolor="none", edgecolor=colors[rerun["arm"]], linewidth=1.4,
                         zorder=6, label="rerun, budget per evaluation (hollow)"
                         if index == 0 and q == qs[0] else None)
        # Linear growth from the reference arm's first point, to read the slope against.
        start = [arm(c, reference)["median_seconds"] for c in report["cases"]
                 if c["q"] == q and c["subjects"] == counts[-1] and c["weights"] == weights[0]
                 and arm(c, reference) and arm(c, reference)["status"] == "ok"]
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


def in_rhs_gradients_block(report):
    rows = []
    for case in report["cases"]:
        nf, fj = arm(case, "network_forward"), arm(case, "forward_jet")
        ratio = "-"
        if nf and fj and nf["status"] == "ok" and fj["status"] == "ok":
            ratio = f"{nf['median_seconds'] / fj['median_seconds']:.3f}"
        rows.append([case["tier"], case["weights"], case["q"], case["subjects"],
                     seconds(arm(case, "closure")), seconds(fj),
                     seconds(arm(case, "forward_jet_rodas4_jet")), seconds(nf), ratio,
                     mib(arm(case, "closure")), mib(fj), mib(nf)])
    return table(["tier", "weights", "q", "subjects", "closure s", "forward-jet s",
                  "forward-jet on Rodas4Jet s", "network_forward s", "time ratio nf/fj",
                  "closure MiB", "forward-jet MiB", "network_forward MiB"],
                 [":---"] + ["---:"] * 11, rows)


def in_rhs_fits_block(report):
    rows = []
    for entry in report["fits"]:
        fit = entry["network_forward"]
        if fit["status"] != "ok":
            rows.append([entry["tier"], entry["max_iterations"], fit["status"], "-", "-",
                         f"{fit['seconds']}", "-"])
            continue
        rows.append([entry["tier"], entry["max_iterations"], fit["stop"],
                     f"{fit['objective']:.10g}", fit["iterations"], f"{fit['seconds']}",
                     f"{fit['seconds'] / max(fit['iterations'], 1):.3g}"])
    return table(["tier", "iteration budget", "stop", "objective (MAP)", "iterations", "seconds",
                  "seconds per iteration"],
                 [":---", "---:", ":---", "---:", "---:", "---:", "---:"], rows)


def in_rhs_gates_block(report):
    gates = report["gates"]
    verdict = lambda name: "pass" if gates[name]["passed"] else "FAIL"  # noqa: E731
    h1 = gates["H1_agreement"]["rows"]
    worst = {against: max((r["worst"] for r in h1 if r["against"] == against), default=None)
             for against in ("forward_jet_rodas4_jet", "closure")}
    rows = [["H1 agreement", ", ".join(f"worst vs {LABELS[k]}: {v:.2e}"
                                       for k, v in worst.items() if v is not None),
             verdict("H1_agreement")]]
    h2 = gates["H2_cost_at_265"]["rows"]
    rows.append(["H2 cost at 265 weights", "; ".join(
        f"{r['case']}: time {r['time_ratio']:.3f}, RSS {r['rss_ratio']:.3f}" if "time_ratio" in r
        else f"{r['case']}: forward-jet {r['forward_jet']}" for r in h2), verdict("H2_cost_at_265")])
    h3 = gates["H3_scaling"]["rows"]
    rows.append(["H3 slope 67 to 981 weights", "; ".join(
        f"{r['case']}: {r['slope']:.2f}" if r["slope"] is not None else f"{r['case']}: -"
        for r in h3), verdict("H3_scaling")])
    h4 = gates["H4_fits"]["rows"]
    rows.append(["H4 fits", "; ".join(f"{r['tier']}: {'pass' if r['passed'] else 'fail'}"
                                     for r in h4), verdict("H4_fits")])
    rows.append(["failures", f"{report['failed_arms_and_fits']} arms or fits failed or stopped by "
                 f"a time or memory budget; {report['failed_subjects']} failed subjects",
                 "counted"])
    return table(["gate", "measured", "verdict"], [":---", ":---", ":---"], rows)


def in_rhs_figure(report, path, rerun=None):
    reruns = []
    if rerun is not None:
        weights = {t: spec["weights"] for t, spec in report["predeclared"]["tiers"].items()}
        reruns = [dict(a, weights=weights[a["tier"]]) for a in rerun["arms"]]
    figure(report, path, arms=IN_RHS_ARMS, qs=(1, 2), reference="network_forward",
           reruns=reruns)


def in_rhs_rerun_block(rerun):
    identity = rerun["identity_check"]
    rows = [["identity check (i67, q2, 50 subjects, network_forward)",
             f"gradient norm {identity['rerun_gradient_norm']!r} against the declared run's "
             f"{identity['recorded_gradient_norm']!r}", "pass" if identity["passed"] else "FAIL"]]
    for arm in rerun["arms"]:
        rows.append([f"{arm['tier']}, q{arm['q']}, {arm['subjects']} subjects, {LABELS[arm['arm']]}",
                     f"median {arm['median_seconds']:.4g} s, {arm['peak_rss_bytes'] / 2 ** 20:.0f} MiB"
                     if arm["status"] == "ok" else f"{arm['status']} ({arm.get('elapsed_seconds')} s)",
                     arm["status"]])
    for row in rerun["forward_jet_i67"]:
        rows.append([f"{row['case']}: network-forward / forward-jet",
                     f"time {row['time_ratio']:.3f}, RSS {row['rss_ratio']:.3f}"
                     if "time_ratio" in row else f"forward-jet {row['forward_jet']}", "reported"])
    h3 = rerun["H3_with_rerun"]
    rows.append(["H3 at q2, 200 subjects, with the rerun's 981-weight point",
                 f"slope {h3['slope']:.2f}" if h3["slope"] is not None else "-",
                 ("pass" if h3["passed"] else "fail") + " (declared verdict: " +
                 ("pass" if h3["declared_verdict"] else "FAIL") + ")"])
    return table(["arm or reading", "measured", "status"], [":---", ":---", ":---"], rows)


def in_rhs_stepper_gaps_block(gaps):
    rows = [[r["case"], LABELS[r["arm"]], LABELS[r["against"]], r["steppers"], f"{r['worst']:.2e}"]
            for r in gaps["rows"]]
    return table(["case", "arm", "against", "steppers", "worst difference"],
                 [":---", ":---", ":---", ":---", "---:"], rows)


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
    parser.add_argument("--preview", metavar="REPORT",
                        help="draw the in-RHS figure of a preview report next to it and stop")
    args = parser.parse_args()
    if args.preview:
        preview = Path(args.preview)
        in_rhs_figure(json.loads(preview.read_text()), preview.with_suffix(".png"))
        print(preview.with_suffix(".png"))
        return
    layer = Path(args.root) / "validation" / "neural_fit_scaling"
    path = layer / "reports" / "neural_fit_scaling.json"
    if not path.exists():
        # The predeclared study has not run yet: the page states the protocol and nothing else.
        print(f"{path} is not written yet; nothing to render")
        return
    report = json.loads(path.read_text())
    blocks = {"gates": gates_block(report), "gradients": gradients_block(report),
              "fits": fits_block(report), "invariance": invariance_block(layer)}
    if not args.check:
        figure(report, layer / "assets" / "neural_gradient_scaling.svg")
    in_rhs_path = layer / "reports" / "neural_fit_scaling_in_rhs.json"
    if in_rhs_path.exists():
        in_rhs_report = json.loads(in_rhs_path.read_text())
        blocks.update({"in_rhs_gates": in_rhs_gates_block(in_rhs_report),
                       "in_rhs_gradients": in_rhs_gradients_block(in_rhs_report),
                       "in_rhs_fits": in_rhs_fits_block(in_rhs_report)})
        rerun_path = layer / "reports" / "neural_fit_scaling_in_rhs_rerun.json"
        rerun = None
        if rerun_path.exists():
            rerun = json.loads(rerun_path.read_text())
            assert rerun["run_provenance"] == in_rhs_report["provenance"], rerun_path
            blocks["in_rhs_rerun"] = in_rhs_rerun_block(rerun)
        gaps_path = layer / "reports" / "neural_fit_scaling_in_rhs_stepper_gaps.json"
        if gaps_path.exists():
            gaps = json.loads(gaps_path.read_text())
            assert gaps["run_provenance"] == in_rhs_report["provenance"], gaps_path
            blocks["in_rhs_stepper_gaps"] = in_rhs_stepper_gaps_block(gaps)
        if not args.check:
            in_rhs_figure(in_rhs_report, layer / "assets" / "neural_gradient_scaling_in_rhs.svg",
                          rerun)
    render(layer / "README.md", blocks, args.check,
           "python3 validation/scripts/render_neural_fit_scaling.py .")


if __name__ == "__main__":
    main()
