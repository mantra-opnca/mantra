#!/usr/bin/env python3
"""Render `validation/contracted_curvature/README.md`'s tables and figure from
`reports/contracted_curvature.json` (issue #455). `--check` writes nothing and fails when the page
is out of date. `--preview` draws `target/contracted_curvature_preview.json`'s figure beside it.

    python3 validation/scripts/render_contracted_curvature.py [ROOT] [--check | --preview]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

COMMAND = "python3 validation/scripts/render_contracted_curvature.py"
ROUTES = {"contracted": "contracted adjoint, on tangents",
          "differences": "differences of the contracted gradient",
          "dense": "dense closure", "matrix_free": "matrix-free operator"}


def deciding(cell):
    return cell["weights"] >= 100 and cell["random_effects"] >= 2


def seconds(value):
    return f"{value:.3g}"


def time_text(route):
    if route["outcome"] != "ran":
        return route["outcome"] if route["outcome"].startswith("over") else "refused"
    return seconds(route["median_seconds"]) + (" (scaled)" if route["scaled"] else "")


def times_block(report):
    rows = [[c["weights"], c["random_effects"], c["coordinates"],
             *(time_text(c["routes"][r]) for r in ROUTES),
             f"{c['ratio_to_differences']:.3f}",
             f"{c['ratio_to_exact']:.2g}" if "ratio_to_exact" in c else "none ran",
             seconds(1e3 * c["routes"]["contracted"]["action_seconds"]),
             seconds(1e3 * c["routes"]["contracted"]["gradient_seconds"]),
             "yes" if deciding(c) else "no"] for c in report["cells"]]
    return table(["weights", "random effects", "coordinates", *(f"{t} (s)" for t in ROUTES.values()),
                  "over the differences", "over the fastest exact existing route",
                  "one action (ms)", "one gradient (ms)", "decides"],
                 ["---:"] * 11 + [":---"], rows)


def memory_block(report):
    def mib(route):
        return f"{route['peak_rss_bytes'] / 2**20:.0f}" if "peak_rss_bytes" in route else (
            route["outcome"] if route["outcome"].startswith("over") else "refused")
    rows = [[c["weights"], c["random_effects"], *(mib(c["routes"][r]) for r in ROUTES)]
            for c in report["cells"]]
    return table(["weights", "random effects", *(f"{t} (MiB)" for t in ROUTES.values())],
                 ["---:"] * 6, rows)


def agreement_block(report):
    def text(route, key):
        return f"{route[key]:.1e}" if key in route else "not run"
    rows = [[c["weights"], c["random_effects"],
             text(c["routes"]["matrix_free"], "columns_gap"),
             text(c["routes"]["matrix_free"], "mixed_gap"), text(c["routes"]["dense"], "gap"),
             text(c["routes"]["differences"], "gap"), text(c["routes"]["contracted"], "asymmetry")]
            for c in report["cells"]]
    return table(["weights", "random effects", "matrix-free, two columns",
                  "matrix-free, a mixed direction", "dense closure", "differences",
                  "asymmetry of the matrix"], ["---:"] * 7, rows)


def records_block(report):
    rows = [[c["records"], seconds(c["routes"]["contracted"]["median_seconds"]),
             seconds(c["routes"]["differences"]["median_seconds"]),
             f"{c['ratio_to_differences']:.3f}"] for c in report["records"]]
    return table(["records a subject", "contracted adjoint (s)", "differences (s)", "ratio"],
                 ["---:"] * 4, rows)


def decision_block(report):
    d, load = report["decision"], report["load_average"]
    say = {True: "holds", False: "FAILS"}

    def worst(key, form):
        return "nothing ran" if d[key] is None else f"worst {d[key]:{form}}"
    rows = [
        ["A1, the matrix-free operator within 1e-8", worst("worst_action_gap", ".1e"), "A1_action"],
        ["A2, the dense closure within 1e-8", worst("worst_dense_gap", ".1e"), "A2_dense"],
        ["A3, symmetric within 1e-9", worst("worst_asymmetry", ".1e"), "A3_symmetry"],
        ["time, at most half the fastest exact existing route",
         f"{worst('worst_ratio_to_exact', '.2g')}; one ran in "
         f"{d['deciding_cells_with_an_exact_route']} of {d['deciding_cells']} deciding cells",
         "time_exact"],
        ["time, at most the differences'", worst("worst_ratio_to_differences", ".3f"),
         "time_differences"],
        ["memory, at most the smallest exact route's, and under 2 GiB",
         f"peak {d['peak_rss_bytes'] / 2**20:.0f} MiB", "memory"],
    ]
    return (f"**{d['verdict']}**\n\n"
            + table(["criterion", "measured", "verdict"], [":---", ":---", ":---"],
                    [[a, b, say[d["parts"][k]]] for a, b, k in rows])
            + f"\n\n{report['threads']} threads, {report['rounds']} rounds, build profile "
              f"`{report['build_profile']}`. Load average {load['before'][0]:.0f} before and "
              f"{load['after'][0]:.0f} after, on {load['cores']} cores. The two exact existing "
              f"routes ran once each, in a process that ended itself at "
              f"{report['memory_limit_gib']} GiB or was stopped at "
              f"{report['time_limit_seconds'] // 60} minutes.")


def trust_region_block(report):
    names = {"contracted_adjoint": "contracted adjoint", "forward": "forward closure"}
    rows = [[names[r], len(route["runs"]), seconds(route["median_seconds"]),
             f"{max(x['peak_rss_bytes'] for x in route['runs']) / 2**20:.0f}",
             f"{route['iteration']['objective']:.6f}" if route["iteration"] else
             route["runs"][0]["outcome"]] for r, route in report["routes"].items()]
    return (table(["Hessian", "runs", "one `mantra fit` of one iteration (s)", "peak (MiB)",
                   "objective"], [":---"] + ["---:"] * 4, rows)
            + f"\n\nRatio {report['ratio']:.3g}; the rule asks for at most 0.5, so `rtr` "
              + ("reads the new Hessian." if report["wired"] else "does not read it."))


def conventional_block(report):
    rows = []
    for case, step in dict.fromkeys((r["case"], r["step"]) for r in report["rows"]):
        found = {r["route"]: r for r in report["rows"] if (r["case"], r["step"]) == (case, step)}
        time = {route: row["wall_seconds"] for route, row in found.items()}
        ours, same = time["contracted vern7_jet"], [
            v for route, v in time.items() if route.endswith("vern7_jet")
            and not route.startswith("contracted")]
        objectives = [row["objective"] for row in found.values()]
        rows.append([f"`{case}`", step,
                     *(f"{1000 * time[r]:.0f} ({found[r]['iterations']})" for r in found),
                     f"{ours / min(same):.2f}", f"{ours / time['default']:.2f}",
                     f"{max(objectives) - min(objectives):.1e}"])
    shape = "; ".join(f"`{c}`: {s['structural_parameters']} structural parameters, "
                      f"{s['random_effects']} random effects" for c, s in report["cases"].items())
    return (f"{shape}. Load average {report['load_average_at_start'][0]:.0f} at the start.\n\n"
            "Median milliseconds of a whole fit (iterations):\n\n"
            + table(["model", "trust-region step", *found, "contracted over the fastest forward "
                     "route on `vern7_jet`", "contracted over the default",
                     "largest difference in objective"], [":---", ":---"] + ["---:"] * 7, rows))


def figure(report, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullLocator

    import dashboard_style as style

    style.use()
    colors = dict(zip(ROUTES, (style.TEAL, style.ORANGE, style.PURPLE, style.PINK)))
    markers = dict(zip(ROUTES, "osD^"))
    counts = sorted({c["random_effects"] for c in report["cells"]})
    weights = sorted({c["weights"] for c in report["cells"]})
    fig, axes = plt.subplots(2, len(counts), figsize=(12, 8), sharey="row", sharex=True,
                             squeeze=False)
    for column, q in enumerate(counts):
        cells = [c for c in report["cells"] if c["random_effects"] == q]
        for row, (key, scale) in enumerate((("median_seconds", 1.0), ("peak_rss_bytes", 2**-20))):
            axis = axes[row][column]
            for route in ROUTES:
                points = [(c["weights"], scale * c["routes"][route][key]) for c in cells
                          if key in c["routes"][route]]
                if points:
                    axis.plot(*zip(*points), marker=markers[route], color=colors[route],
                              linestyle="-" if route == "contracted" else "--",
                              label=ROUTES[route])
            axis.set_xscale("log")
            axis.set_yscale("log")
            axis.xaxis.set_major_locator(FixedLocator(weights))
            axis.xaxis.set_minor_locator(NullLocator())
            axis.set_xticklabels([str(w) for w in weights])
            axis.grid(True)
        axes[0][column].set_title(f"{q} random effect{'s' if q > 1 else ''}")
        axes[1][column].set_xlabel("network weights")
    axes[0][0].set_ylabel("whole observed Hessian (s)")
    axes[1][0].set_ylabel("peak memory (MiB)")
    seen = {}
    for axis in axes.flat:
        for handle, text in zip(*axis.get_legend_handles_labels()):
            seen.setdefault(text, handle)
    fig.legend(seen.values(), seen.keys(), loc="lower center", ncols=2, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"Date": None} if path.suffix == ".svg" else None)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    blocks = {"decision": decision_block, "times": times_block, "memory": memory_block,
              "agreement": agreement_block, "records": records_block}
    if args.preview:
        report = json.loads((args.root / "target/contracted_curvature_preview.json").read_text())
        figure(report, args.root / "target/contracted_curvature_preview.png")
        for block in blocks.values():
            print(block(report), "\n")
        return
    study = args.root / "validation/contracted_curvature"
    report = json.loads((study / "reports/contracted_curvature.json").read_text())
    iteration = json.loads((study / "reports/trust_region_iteration.json").read_text())
    models = json.loads((study / "reports/conventional_models.json").read_text())
    render(study / "README.md", {name: block(report) for name, block in blocks.items()}
           | {"trust-region": trust_region_block(iteration),
              "conventional": conventional_block(models)}, args.check, COMMAND)
    if not args.check:
        figure(report, study / "assets/contracted-curvature.svg")


if __name__ == "__main__":
    main()
