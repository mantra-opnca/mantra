#!/usr/bin/env python3
"""Render validation/multimodal_conditionals/README.md (issue #404 Stage A) from its report.

    python3 validation/scripts/render_multimodal_conditional_slices.py [ROOT] [--mode smoke|full] [--check]

Reads `validation/multimodal_conditionals/reports/multimodal_conditional_slices{,_smoke}.json`
(written by the `multimodal_conditional_slices` example) and writes the tables between the
README's markers. In write mode it also draws two figures per tier,
`assets/multimodal-conditional-slices{,-smoke}.{png,svg}` and
`assets/multimodal-conditional-accuracy{,-smoke}.{png,svg}`.

Every number on the page is computed here from the report: each integral's error against the
brute-force reference at the stall point, and each curve's largest departure from smoothness along
the slice. The largest departure at a point is the change from one point to the next, less what
the mean of the two neighbouring slopes predicts. It is read on a curve's difference from a
baseline that is smooth by construction: a subject's reference, which reads no mode, and for the
population the prior grid, whose nodes are fixed. The difference takes away the objective's own
curvature, which at the slice's widest steps is larger than a jump of a hundredth of a nat; what is
left is of order the step squared times the difference's curvature, so a jump or a kink stands out
against it. Each baseline's own departure is given too, as the scale of the curvature it removes.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import (  # noqa: E402
    asset_name,
    asset_path,
    check_readme_blocks,
    report_path,
    splice_readme_blocks,
)
from render_parallel_readmes import table as aligned_table  # noqa: E402

LAYER = Path("validation/multimodal_conditionals")
STEM = "multimodal_conditional_slices"
RENDERER = "render_multimodal_conditional_slices.py"
RECIPE = "multimodal-conditional-slices"
TITLE = "Two-mode conditionals: the candidate objectives at the stalled fits (issue #404)"
# A subject's term is called accurate within this many nats of the reference.
ACCURATE_NATS = 1e-2


def table(header, rows):
    """A Markdown table: the first column left-aligned, the rest right-aligned."""
    return aligned_table(header, [":---"] + ["---:"] * (len(header) - 1), rows)


def fail(message):
    raise SystemExit(f"multimodal conditionals: {message}")


def roughness(t, f):
    """The largest departure from smoothness along a curve (module docstring), and where."""
    t = np.asarray(t, dtype=float)
    f = np.asarray(f, dtype=float)
    if len(t) < 4 or not np.all(np.isfinite(f)):
        return float("nan"), None
    slope = np.diff(f) / np.diff(t)
    worst, at = 0.0, None
    for j in range(1, len(t) - 2):
        predicted = 0.5 * (slope[j - 1] + slope[j + 1]) * (t[j + 1] - t[j])
        departure = abs((f[j + 1] - f[j]) - predicted)
        if departure > worst:
            worst, at = departure, 0.5 * (t[j] + t[j + 1])
    return worst, at


def integrals(report):
    """Each integral a subject's term is computed by, as (key, label, reader of a terms record)."""
    nodes = report["settings"]["prior_grid_nodes"]
    out = [
        ("declared", "declared objective", None),
        ("one_mode_agq", "one-mode AGQ (5, floored)", lambda t: t["one_mode_agq"]),
        ("two_mode_agq", "two-mode AGQ (5, floored)", lambda t: t["two_mode_agq"]),
    ]
    for n in nodes:
        out.append((f"prior_grid_{n}", f"prior grid ({n} x {n})",
                    lambda t, n=n: t["prior_grid"][str(n)]))
    return out


def center_errors(report, case):
    """For each integral, every subject's term minus the reference at the stall point."""
    errors = {}
    for key, _, read in integrals(report):
        values = []
        for subject in case["center"]["subjects"]:
            value = subject["declared"] if read is None else read(subject)
            values.append(np.nan if value is None else value - subject["reference"])
        errors[key] = np.array(values, dtype=float)
    return errors


def accuracy_table(report):
    rows = []
    for case in report["cases"]:
        errors = center_errors(report, case)
        named = set(case["named"])
        names = [s["subject"] for s in case["center"]["subjects"]]
        for key, label, _ in integrals(report):
            e = np.abs(errors[key])
            named_e = [abs(errors[key][i]) for i, n in enumerate(names) if n in named]
            rows.append([
                case["name"], label,
                f"{np.nanmedian(e):.1e}", f"{np.nanmax(e):.1e}",
                f"{int(np.sum(e > ACCURATE_NATS))} of {len(e)}",
                f"{max(named_e):.1e}" if named_e else "",
                f"{np.nansum(errors[key]):+.3f}",
            ])
    return table(
        ["case", "integral", "median error (nats)", "largest error", f"over {ACCURATE_NATS:g} nats",
         "largest, named subjects", "population sum of errors"],
        rows,
    )


def slice_curves(report, case):
    """Every curve along the slice: (owner, label, values), each owner's baseline first."""
    population = case["slice"]["population"]
    curves = [
        ("population", f"prior grid ({population['prior_grid_nodes']} x "
                       f"{population['prior_grid_nodes']})", population["prior_grid"]),
        ("population", "declared, warm", population["declared_warm"]),
        ("population", "declared, cold", population["declared_cold"]),
    ]
    for subject in case["slice"]["subjects"]:
        name = subject["subject"]
        terms = subject["integrals"]
        curves.append((name, "reference", [t["reference"] for t in terms]))
        curves.append((name, "declared, warm", subject["declared_warm"]))
        curves.append((name, "declared, cold", subject["declared_cold"]))
        for key, label, read in integrals(report)[1:]:
            curves.append((name, label, [np.nan if read(t) is None else read(t) for t in terms]))
        curves.append((name, "modes found", [len(t["modes"]) for t in terms]))
    return curves


def departures(report, case):
    """Each curve's largest departure from smoothness, read on its difference from its owner's
    baseline (the module docstring): (owner, label, departure, at t, against what)."""
    t = case["slice"]["t"]
    baselines = {}
    out = []
    for owner, label, values in slice_curves(report, case):
        if label == "modes found":
            out.append((owner, label, f"{min(values)} to {max(values)}", None, ""))
            continue
        values = np.asarray(values, dtype=float)
        if owner not in baselines:
            baselines[owner] = (label, values)
            worst, at = roughness(t, values)
            out.append((owner, label, worst, at, "itself"))
            continue
        base_label, base = baselines[owner]
        worst, at = roughness(t, values - base)
        out.append((owner, label, worst, at, f"minus the {base_label}"))
    return out


def smoothness_table(report):
    rows = []
    for case in report["cases"]:
        for owner, label, worst, at, against in departures(report, case):
            shown = worst if isinstance(worst, str) else f"{worst:.1e}"
            rows.append([case["name"], owner, label, against, shown,
                         "" if at is None else f"{at:+.4f}"])
    return table(["case", "curve of", "integral", "read on", "largest departure from smoothness "
                  "(nats)", "at t"], rows)


def duration(seconds):
    """A wall time in the unit a reader takes in at a glance."""
    if seconds < 120:
        return f"{seconds:.0f} seconds"
    if seconds < 7200:
        return f"{seconds / 60:.0f} minutes"
    return f"{seconds / 3600:.1f} hours"


def modes_table(report):
    """Each named subject at the stall point: what the declared objective kept against the modes
    the reference grid finds, with the lower mode's distance from the prior mean in prior SDs."""
    rows = []
    for case in report["cases"]:
        subjects = {s["subject"]: s for s in case["center"]["subjects"]}
        for name in case["named"]:
            s = subjects[name]
            modes = sorted(s["modes"], key=lambda m: m["joint"])
            lower = modes[0]
            rows.append([
                case["name"], name,
                f"{s['declared'] - s['reference']:+.2f}",
                f"{s['one_mode_agq'] - s['reference']:+.2f}",
                ", ".join(f"{m['joint']:.2f}" for m in modes),
                f"{float(np.hypot(*lower['w'])):.2f}",
            ])
    return table(["case", "subject", "declared minus reference", "one-mode AGQ minus reference",
                  "joint objective at each mode", "lower mode from the prior mean (SD)"], rows)


def check_findings(report):
    """What the README's finding states, held against the full report."""
    cases = {case["name"]: case for case in report["cases"]}
    if report["nll_failures"]:
        fail(f"{report['nll_failures']} observation-NLL evaluations failed")
    logit = center_errors(report, cases["expression_logits_seed_2"])
    if np.nanmax(np.abs(logit["prior_grid_20"])) >= 1e-3:
        fail("the 20 x 20 prior grid is not within 1e-3 nats on every #385 subject")
    for name in ("shared_chain_seed_2", "shared_chain_seed_4"):
        errors = center_errors(report, cases[name])
        if np.nanmedian(np.abs(errors["prior_grid_50"])) < 0.5:
            fail(f"{name}: the 50 x 50 prior grid's median error is under half a nat")
    for name, subject, low in [("shared_chain_seed_2", "s056", 7.0),
                               ("shared_chain_seed_2", "s096", 7.0),
                               ("shared_chain_seed_4", "s030", 3.0)]:
        s = next(x for x in cases[name]["center"]["subjects"] if x["subject"] == subject)
        if s["declared"] - s["reference"] < low:
            fail(f"{name} {subject}: the declared term is not {low} nats above the reference")
        if abs(s["one_mode_agq"] - s["reference"]) > 0.1:
            fail(f"{name} {subject}: AGQ at the lower mode is not within 0.1 nats")
        lower = min(s["modes"], key=lambda m: m["joint"])
        if float(np.hypot(*lower["w"])) < 1.5:
            fail(f"{name} {subject}: the lower mode is within 1.5 prior SDs of the prior mean")
    jumps = {}
    for case in report["cases"]:
        for owner, label, worst, _, _ in departures(report, case):
            if label == "two-mode AGQ (5, floored)":
                jumps[(case["name"], owner)] = worst
    for key, low in [(("expression_logits_seed_2", "s137"), 1e-2),
                     (("shared_chain_seed_2", "s104"), 0.1),
                     (("shared_chain_seed_4", "s030"), 1.0)]:
        if jumps[key] < low:
            fail(f"{key}: the two-mode AGQ does not jump by {low} nats")
    rough = {label: worst for owner, label, worst, _, _ in
             departures(report, cases["expression_logits_seed_2"]) if owner == "s137"}
    if rough["declared, warm"] > 1e-4:
        fail("#385 s137: the declared objective is not smooth along the slice")


def fits_table(report):
    rows = []
    for case in report["cases"]:
        fit = case["fit"]
        rows.append([
            case["name"], case["declared_objective"],
            "yes" if fit.get("converged") else ("no" if fit.get("refitted") else "not fitted"),
            fit.get("iterations", ""),
            "" if fit.get("final_gradient_norm") is None else f"{fit['final_gradient_norm']:.1e}",
            ", ".join(case["named"]),
            f"{case['gradient_norm']:.2e}",
        ])
    return table(["case", "declared objective", "converged", "iterations", "final gradient norm",
                  "subjects named", "gradient norm at the stall"], rows)


def step_table(report):
    rows = []
    for case in report["cases"]:
        for check in case["center"]["reference_step_check"]:
            rows.append([case["name"], check["subject"], f"{check['step']:.6f}",
                         f"{check['half_step']:.6f}", f"{check['difference']:.1e}"])
    edge = max(s["edge_mass"] for c in report["cases"] for s in c["center"]["subjects"])
    return table(["case", "subject", f"reference, step {report['settings']['reference_step']:g}",
                  "half the step", "difference"], rows), edge


def cost_table(report):
    rows = []
    for case in report["cases"]:
        cost = case["cost"]
        row = [case["name"], f"{cost['declared_population_seconds']:.2f}"]
        row += [f"{cost['prior_grid_population_seconds'][str(n)]:.2f}"
                for n in report["settings"]["prior_grid_nodes"]]
        rows.append(row)
    return table(["case", "declared objective (s)"]
                 + [f"prior grid {n} x {n} (s)" for n in report["settings"]["prior_grid_nodes"]],
                 rows)


def blocks(report, mode):
    fits = fits_table(report)
    steps, edge = step_table(report)
    settings = report["settings"]
    return {
        "slices_settings": "\n".join([
            f"Each slice has {settings['points']} points over `t` in "
            f"`[-{settings['half_width']:g}, {settings['half_width']:g}]` chart units. The "
            f"reference grid covers `±{settings['reference_bound']:g}` prior standard deviations "
            f"with a step of `{settings['reference_step']:g}`. The run made "
            f"{report['nll_evaluations']:,} observation-NLL evaluations, of which "
            f"{report['nll_failures']} failed, on {settings['threads']} threads in "
            f"{duration(report['seconds'])}.",
        ]),
        "slices_fits": fits,
        "slices_accuracy": accuracy_table(report),
        "slices_modes": modes_table(report),
        "slices_reference": "\n".join([
            steps, "",
            f"The largest share of any subject's reference mass on the grid's edge is `{edge:.1e}`.",
        ]),
        "slices_smoothness": smoothness_table(report),
        "slices_cost": cost_table(report),
        "slices_figures": "\n".join([
            f"![The slices]({'assets/' + asset_name('multimodal-conditional-slices', 'png', mode)})",
            "",
            f"![Accuracy at the stall points]"
            f"({'assets/' + asset_name('multimodal-conditional-accuracy', 'png', mode)})",
        ]),
    }


def figures(root, report, mode):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import dashboard_style as ds

    ds.use()
    assets = root / LAYER / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    colours = {
        "declared, warm": ds.ORANGE, "declared, cold": ds.PINK, "one-mode AGQ (5, floored)": ds.BLUE,
        "two-mode AGQ (5, floored)": ds.PURPLE,
    }

    cases = report["cases"]
    shown = max(1, max(min(3, len(c["slice"]["subjects"])) for c in cases))
    fig, axes = plt.subplots(len(cases), shown + 1, figsize=(4.2 * (shown + 1), 3.2 * len(cases)),
                             squeeze=False)
    for row, case in enumerate(cases):
        t = np.asarray(case["slice"]["t"])
        mid = len(t) // 2
        ax = axes[row][0]
        for owner, label, values in slice_curves(report, case):
            if owner != "population":
                continue
            v = np.asarray(values, dtype=float)
            colour = colours.get(label, ds.TEAL)
            ax.plot(t, v - v[mid], color=colour, marker=".", markersize=3, linewidth=1, label=label)
        ax.set_title(f"{case['name']}: population", fontsize=9)
        ax.set_xlabel("t along the slice (chart units)")
        ax.set_ylabel("objective minus its value at t = 0")
        ax.legend(fontsize=7)
        ax.grid(True)
        rough = {owner: worst for owner, label, worst, _, _ in departures(report, case)
                 if label == "declared, cold"}
        subjects = sorted(case["slice"]["subjects"],
                          key=lambda s: -np.nan_to_num(rough[s["subject"]]))[:shown]
        for col, subject in enumerate(subjects, start=1):
            ax = axes[row][col]
            reference = np.array([x["reference"] for x in subject["integrals"]])
            for label, values in [("declared, warm", subject["declared_warm"]),
                                  ("declared, cold", subject["declared_cold"])] + [
                    (label, [np.nan if read(x) is None else read(x) for x in subject["integrals"]])
                    for _, label, read in integrals(report)[1:]]:
                v = np.asarray(values, dtype=float) - reference
                colour = colours.get(label)
                if colour is None:
                    colour = ds.TEAL
                    style = ":" if label != integrals(report)[-1][1] else "-"
                else:
                    style = "-"
                ax.plot(t, v, color=colour, linestyle=style, marker=".", markersize=3,
                        linewidth=1, label=label)
            ax.set_yscale("symlog", linthresh=1e-4)
            ax.set_title(f"{case['name']}: subject {subject['subject']}", fontsize=9)
            ax.set_xlabel("t along the slice (chart units)")
            ax.set_ylabel("term minus the reference (nats)")
            ax.grid(True)
            if col == 1:
                ax.legend(fontsize=6)
        for col in range(len(subjects) + 1, shown + 1):
            axes[row][col].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(asset_path(assets, "multimodal-conditional-slices", ext, mode),
                    dpi=130 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, len(cases), figsize=(5.0 * len(cases), 3.6), squeeze=False)
    for col, case in enumerate(cases):
        ax = axes[0][col]
        errors = center_errors(report, case)
        labels = [label for _, label, _ in integrals(report)]
        data = [np.maximum(np.abs(errors[key][np.isfinite(errors[key])]), 1e-12)
                for key, _, _ in integrals(report)]
        ax.boxplot(data, vert=False, whis=(0, 100))
        ax.set_yticks(range(1, len(labels) + 1), labels, fontsize=7)
        ax.set_xscale("log")
        ax.axvline(ACCURATE_NATS, color=ds.TEXT_MUTED, linestyle="--", linewidth=1)
        ax.set_xlabel("|term minus the reference| (nats), every subject")
        ax.set_title(f"{case['name']}: at the stall point", fontsize=9)
        ax.grid(True, axis="x")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(asset_path(assets, "multimodal-conditional-accuracy", ext, mode),
                    dpi=130 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--mode", choices=("smoke", "full"), default="full")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)
    report = json.loads(report_path(root / LAYER / "reports", STEM, args.mode).read_text())
    if args.mode == "full":
        check_findings(report)
    rendered = blocks(report, args.mode)
    layer = root / LAYER
    if args.check:
        check_readme_blocks(layer, args.mode, rendered, TITLE, RECIPE, RENDERER)
        return
    splice_readme_blocks(layer, args.mode, rendered, TITLE, RECIPE)
    figures(root, report, args.mode)


if __name__ == "__main__":
    main()
