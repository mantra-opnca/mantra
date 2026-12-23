#!/usr/bin/env python3
"""Render `validation/contracted_adjoint/README.md`'s tables and figure from
`reports/contracted_adjoint.json` (issue #455). `--check` writes nothing and fails when the page is
out of date. `--preview` draws the figure of `target/contracted_adjoint_preview.json` beside it.

    python3 validation/scripts/render_contracted_adjoint.py [ROOT] [--check | --preview]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

COMMAND = "python3 validation/scripts/render_contracted_adjoint.py"
ROUTES = ("contracted:tsit45_jet", "contracted:vern7_jet", "network_forward:tsit45_jet",
          "network_forward:vern7_jet", "network_forward:rodas4_jet", "direct:tsit45_jet")
KINDS = {"contracted": "contracted adjoint", "network_forward": "network-forward",
         "direct": "direct"}


def label(route):
    kind, method = route.split(":")
    return f"{KINDS[kind]}, {method}"


def by_route(cell):
    return {row["route"]: row for row in cell["routes"]}


def deciding(cell):
    return cell["weights"] >= 100 and cell["random_effects"] >= 2


def times_block(report):
    rows = []
    for cell in report["cells"]:
        routes = by_route(cell)
        rows.append([cell["weights"], cell["random_effects"],
                     *(f"{1e3 * routes[r]['median_seconds']:.3g}" if r in routes else "not run"
                       for r in ROUTES),
                     f"{cell['median_ratio']:.3f}",
                     f"{min(cell['ratios']):.3f} to {max(cell['ratios']):.3f}",
                     f"{cell['processor_ratio']:.3f}", f"{cell['cold_ratio']:.3f}",
                     f"{cell['walked_ratio']:.3f}", f"{cell['rss_ratio']:.2f}",
                     f"{cell['walked_rss_ratio']:.2f}",
                     "yes" if deciding(cell) else "no"])
    return table(["weights", "random effects", *(f"{label(r)} (ms)" for r in ROUTES),
                  "time ratio", "its range by round", "processor-time ratio",
                  "ratio from cold modes", "ratio, no compiled programs",
                  "memory ratio", "memory ratio, no compiled programs", "decides"],
                 ["---:"] * 15 + [":---"], rows)


def counts_block(report):
    rows = []
    for cell in report["cells"]:
        routes = by_route(cell)
        own = routes[cell["contracted"]]
        work = own["counts"]["contracted"]
        forward = routes[cell["contracted"].replace("contracted", "network_forward")]
        higher = [s for s in forward["counts"]["solves"] if s["order"] == "higher"]
        rows.append([cell["weights"], cell["random_effects"], cell["contracted"].split(":")[1],
                     own["entries_per_compartment"]["forward"],
                     own["entries_per_compartment"]["backward"],
                     forward["entries_per_compartment"]["forward"],
                     work["accepted_steps"], work["forward_walks"], work["backward_walks"],
                     sum(s["steps"] for s in higher)])
    return table(["weights", "random effects", "stepper", "contracted, forward entries",
                  "contracted, backward entries", "network-forward entries", "accepted steps",
                  "forward walks", "backward walks", "network-forward steps"],
                 ["---:", "---:", ":---"] + ["---:"] * 7, rows)


def accuracy_block(report):
    rows = [[f"{row['rtol']:.0e}", f"{row['atol']:.0e}",
             *(f"{row['gap_to_rodas4_jet'][r]:.2e}" for r in ROUTES[:2])]
            for row in report["tolerance_ladder"]]
    return table(["rtol", "atol", *(label(r) for r in ROUTES[:2])], ["---:"] * 4, rows)


TOLERANCE_NAMES = {"default": "1e-8/1e-10", "ferx": "1e-11/1e-13"}


def conventional_rows(report):
    """[(case, tolerance, optimizer, {realization: row}, FeRx's row or None)] in the report's order."""
    from ode_solver_cost import FERX_PAIRS, INTEGRATOR

    ferx = {(r["case"], r["tolerance"], r["optimizer"]): r for r in report["ferx"]["rows"]}
    out = {}
    for row in report["rows"]:
        out.setdefault((row["case"], row["tolerance"], row["optimizer"]), {})[row["realization"]] = row
    return [(*key, rows, None if key[0] in INTEGRATOR else ferx[(key[0], key[1], FERX_PAIRS[key[2]])])
            for key, rows in out.items()]


def conventional_block(report):
    from evidence_provenance import describe

    cells = conventional_rows(report)
    names = list(cells[0][3])
    rows = []
    for case, tolerance, optimizer, arms, ferx in cells:
        base = arms["default"]["objective"]
        rows.append([f"`{case}`", TOLERANCE_NAMES[tolerance], f"`{optimizer}`",
                     *("refused" if "failed" in arms[n] else
                       f"{1e3 * arms[n]['wall_seconds']:.0f} ({arms[n]['iterations']})" for n in names),
                     f"{1e3 * ferx['wall_seconds']:.0f} ({ferx['iterations']})" if ferx else "not comparable",
                     f"{max(abs(a['objective'] - base) for a in arms.values() if 'failed' not in a):.1e}"])
    shapes = "; ".join(f"`{case}` has {s['structural_parameters']} structural parameters and "
                       f"{s['random_effects']} random effects" for case, s in report["cases"].items())
    return (f"Computed at {describe(report)}, one thread, load average "
            f"{report['load_average_at_start'][0]:.1f} at the start. {shapes}.\n\n"
            "Median milliseconds of a whole fit (iterations):\n\n"
            + table(["case", "ODE tolerances", "optimizer", *names, "FeRx",
                     "largest difference in objective among MANTRA's fits"],
                    [":---", "---:", ":---"] + ["---:"] * (len(names) + 2), rows))


def conventional_figure(report, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    import dashboard_style as style

    style.use()
    cells = conventional_rows(report)
    names = list(cells[0][3])
    colours = dict(zip(names, (style.TEXT_MUTED, style.ORANGE, style.PURPLE, style.BLUE, style.TEAL), strict=True))
    cases = list(report["cases"])
    fig, axes = plt.subplots(1, len(cases), figsize=(13, 5.2))
    width = 0.8 / len(names)
    for axis, case in zip(axes, cases):
        here = [c for c in cells if c[0] == case]
        for i, (_, _, _, arms, ferx) in enumerate(here):
            for k, name in enumerate(names):
                if "failed" not in arms[name]:
                    axis.bar(i + (k - (len(names) - 1) / 2) * width, arms[name]["wall_seconds"], width,
                             color=colours[name], label=name if i == 0 else None)
            if ferx:
                axis.plot([i - 0.42, i + 0.42], [ferx["wall_seconds"]] * 2, color=style.PINK, lw=2)
        axis.set_xticks(range(len(here)), [f"{c[2]}\n{TOLERANCE_NAMES[c[1]]}" for c in here])
        axis.set_xlabel("optimizer and ODE tolerances")
        axis.set_title(case)
        axis.grid(True, axis="y")
        axis.set_axisbelow(True)
    axes[0].set_ylabel("whole fit, one thread (s, median)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend([*handles, Line2D([], [], color=style.PINK, lw=2)], [*labels, "FeRx (integrates only mm_oral_ode)"],
               loc="lower center", ncols=3, frameon=False)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(path, dpi=130, metadata={"Date": None} if path.suffix == ".svg" else None)
    plt.close(fig)


def decision_block(report):
    decision, load = report["decision"], report["load_average"]
    parts = decision["parts"]
    say = {True: "holds", False: "FAILS"}
    worst_memory = max(c["rss_ratio"] for c in report["cells"] if deciding(c))
    rows = [
        ["time, at most 0.5 in every deciding cell",
         f"worst {decision['worst_deciding_ratio']:.3f}", say[parts["time"]]],
        ["A1, network-forward on the same stepper within 1e-8",
         f"worst {decision['worst_same_stepper_gap']:.2e}", say[parts["A1_same_stepper"]]],
        ["A2, rodas4_jet as the tolerance tightens, 1e-6 at the tightest",
         ", ".join(f"{v['tightest']:.2e}" for v in decision["tolerance"].values()),
         say[parts["A2_tolerance"]]],
        ["memory, at most 1 in every deciding cell", f"worst {worst_memory:.2f}",
         say[parts["memory"]]],
    ]
    return (f"**{decision['verdict']}**\n\n"
            + table(["criterion", "measured", "verdict"], [":---", ":---", ":---"], rows)
            + f"\n\n{report['threads']} threads, {report['rounds']} rounds, build profile "
              f"`{report['build_profile']}`. The machine was busy with other runs: load average "
              f"{load['before'][0]:.0f} before and {load['after'][0]:.0f} after, on "
              f"{load['cores']} cores.")


def figure(report, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullLocator

    import dashboard_style as style

    style.use()
    colors = dict(zip(ROUTES, (style.TEAL, style.BLUE, style.ORANGE, style.PINK, style.PURPLE,
                               style.TEXT_MUTED)))
    markers = dict(zip(ROUTES, "osovD^"))
    counts = sorted({c["random_effects"] for c in report["cells"]})
    weights = sorted({c["weights"] for c in report["cells"]})
    fig, axes = plt.subplots(1, len(counts), figsize=(12, 4.9), sharey=True, squeeze=False)
    for axis, q in zip(axes[0], counts):
        cells = [c for c in report["cells"] if c["random_effects"] == q]
        for route in ROUTES:
            points = [(c["weights"], 1e3 * by_route(c)[route]["median_seconds"])
                      for c in cells if route in by_route(c)]
            if points:
                axis.plot(*zip(*points), marker=markers[route], color=colors[route],
                          linestyle="-" if route.startswith("contracted") else "--",
                          label=label(route))
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.xaxis.set_major_locator(FixedLocator(weights))
        axis.xaxis.set_minor_locator(NullLocator())
        axis.set_xticklabels([str(w) for w in weights])
        axis.set_xlabel("network weights")
        axis.set_title(f"{q} random effect{'s' if q > 1 else ''}")
        axis.grid(True)
    axes[0][0].set_ylabel("one population gradient (ms, median)")
    seen = {}
    for axis in axes[0]:
        for handle, text in zip(*axis.get_legend_handles_labels()):
            seen.setdefault(text, handle)
    fig.legend(seen.values(), seen.keys(), loc="lower center", ncols=3, frameon=False)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"Date": None} if path.suffix == ".svg" else None)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    if args.preview:
        report = json.loads((args.root / "target/contracted_adjoint_preview.json").read_text())
        figure(report, args.root / "target/contracted_adjoint_preview.png")
        for block in (decision_block, times_block, counts_block, accuracy_block):
            print(block(report), "\n")
        return
    study = args.root / "validation/contracted_adjoint"
    report = json.loads((study / "reports/contracted_adjoint.json").read_text())
    conventional = json.loads((study / "reports/conventional.json").read_text())
    render(study / "README.md", {
        "conventional": conventional_block(conventional),
        "decision": decision_block(report), "times": times_block(report),
        "counts": counts_block(report), "accuracy": accuracy_block(report),
    }, args.check, COMMAND)
    if not args.check:
        figure(report, study / "assets/contracted-adjoint.svg")
        conventional_figure(conventional, study / "assets/conventional-fits.svg")


if __name__ == "__main__":
    main()
