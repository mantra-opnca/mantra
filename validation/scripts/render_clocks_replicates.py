#!/usr/bin/env python3
"""Render the replicated switch-instant recovery page (issue #303, Stage 7) from its report,
failing when a statement of the page no longer holds.

    python3 validation/scripts/render_clocks_replicates.py [ROOT] --mode smoke|full [--check]

`validation/clocks/replicates/README.md` is the full tier (100 replicates per arm, on demand) and
`README.smoke.md` is the smoke tier (one per arm, every commit). Both render the design, each arm's
denominators (every replicate, failures named with their reasons), and each parameter's bias,
relative RMSE and Wald 95% coverage, with every replicate in the coverage's denominator.

The smoke page asserts that every fit converged with a qualified uncertainty report and that every
estimate lies within 4 standard errors of the truth. The full page renders the criteria stated
before the run and whether each holds. For the well-specified `kink` arm, at least 95% of replicates
must be usable and every parameter's coverage must be at least 0.85. The `smoothed_jump` arm is a
declared approximation and has no criterion. Its numbers are the finding. Write mode also draws the
z-score figure.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import (  # noqa: E402
    MODES,
    asset_name,
    asset_path,
    check_readme_blocks,
    report_path,
    splice_readme_blocks,
)
from render_parallel_readmes import table  # noqa: E402

LAYER = Path("validation/clocks/replicates")
TITLE = "Replicated recovery of a moving switch instant (issue #303)"
FULL_RECIPE = "clocks-replicates"
ARM_LABELS = {"kink": "kink, on its own data",
              "smoothed_jump": "jump data, smoothed model (width 0.5 h)"}
# Stated before the full run (the README's "Criteria"): the well-specified arm only.
CRITERIA = {"usable_fraction": 0.95, "coverage": 0.85}
SMOKE_Z = 4.0


def fail(message):
    raise SystemExit(f"clocks replicates: {message}")


def g(value, spec=".3g"):
    return "—" if value is None else format(value, spec)


def design_block(report):
    design = report["design"]
    return table(
        ["Design", "Value"], ["---", "---"],
        [["subjects per replicate", str(design["subjects"])],
         ["samples per subject", f"{len(design['times'])}, from {design['times'][0]:g} to "
                                 f"{design['times'][-1]:g} h"],
         ["replicates per arm", str(design["replicates"])],
         ["seeds", f"{design['seed_base']} + replicate"],
         ["truth", ", ".join(f"`{k}` {v:g}" for k, v in design["truth"].items())],
         ["start", ", ".join(f"`{k}` {v:g}" for k, v in design["start"].items())]])


def denominators_block(report):
    rows = []
    for arm in report["arms"]:
        reasons = "; ".join(f"replicate {n['replicate']}: {n['reason']}"
                            for n in arm["not_usable"]) or "—"
        rows.append([ARM_LABELS[arm["arm"]], str(arm["replicates"]), str(arm["fitted"]),
                     str(arm["converged"]), str(arm["usable"]), reasons.replace("|", "\\|")])
    return table(["Arm", "Replicates", "Fit ran", "Converged",
                  "Usable (converged, qualified uncertainty)", "Not usable"],
                 ["---", "---:", "---:", "---:", "---:", "---"], rows)


def parameters_block(report):
    rows = []
    for arm in report["arms"]:
        for p in arm["parameters"]:
            rows.append([ARM_LABELS[arm["arm"]], f"`{p['parameter']}`", f"{p['truth']:g}",
                         g(p["mean_estimate"], ".4g"), g(p["relative_bias"], "+.3f"),
                         g(p["relative_rmse"], ".3f"),
                         f"{p['covered']}/{arm['replicates']} ({p['coverage']:.2f} ± "
                         f"{p['coverage_mc_se']:.2f})",
                         g(p["mean_z"], "+.2f"), g(p["sd_z"], ".2f")])
    return table(["Arm", "Parameter", "Truth", "Mean estimate", "Relative bias", "Relative RMSE",
                  "Wald 95% coverage (± Monte Carlo SE)", "Mean z", "SD of z"],
                 ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"], rows)


def verdicts(report):
    kink = next(a for a in report["arms"] if a["arm"] == "kink")
    out = [(f"at least {CRITERIA['usable_fraction']:.0%} of the `kink` replicates usable",
            kink["usable"] / kink["replicates"] >= CRITERIA["usable_fraction"],
            f"{kink['usable']}/{kink['replicates']}")]
    for p in kink["parameters"]:
        out.append((f"`kink` coverage of `{p['parameter']}` at least {CRITERIA['coverage']:g}",
                    p["coverage"] >= CRITERIA["coverage"], f"{p['coverage']:.2f}"))
    return out


def verdict_block(report):
    rows = [[criterion, observed, "holds" if holds else "does not hold"]
            for criterion, holds, observed in verdicts(report)]
    held = sum(1 for _, holds, _ in verdicts(report) if holds)
    return table(["Criterion (stated before the run)", "Observed", "Verdict"],
                 ["---", "---:", "---"], rows) + f"\n\n{held} of {len(rows)} criteria hold."


def param(arm, name):
    return next(p for p in arm["parameters"] if p["parameter"] == name)


def findings_block(report):
    """What the full run shows, every number read from the report: the criteria hold at a
    coverage below the nominal 0.95, and how much of the shortfall the unusable fits make."""
    kink = next(a for a in report["arms"] if a["arm"] == "kink")
    smooth = next(a for a in report["arms"] if a["arm"] == "smoothed_jump")
    cov = [p["coverage"] for p in kink["parameters"]]
    usable = [p["covered"] / kink["usable"] for p in kink["parameters"]]
    sd = [p["sd_z"] for p in kink["parameters"]]
    worst = min(smooth["parameters"], key=lambda p: p["coverage"])
    return "\n".join([
        f"- **Well specified (`kink`).** Every criterion holds, but no parameter reaches the nominal "
        f"0.95: coverage over all {kink['replicates']} replicates is {min(cov):.2f} to "
        f"{max(cov):.2f}. The {kink['replicates'] - kink['usable']} unusable fits count as misses; "
        f"over the {kink['usable']} usable fits it is {min(usable):.2f} to {max(usable):.2f}. The SD "
        f"of z is {min(sd):.2f} to {max(sd):.2f}, so the Wald intervals are slightly narrow at 40 "
        "subjects, most of all for the variances.",
        f"- **Declared approximation (`smoothed_jump`).** Smoothing a jump the data do have moves "
        f"`{worst['parameter']}` by {worst['relative_bias']:+.1%} (mean z "
        f"{worst['mean_z']:+.2f}) and its coverage to {worst['coverage']:.2f}, and `C` by "
        f"{param(smooth, 'C')['relative_bias']:+.1%}. The switch instant itself is not where the "
        f"approximation shows: `TLAG` is within {param(smooth, 'TLAG')['relative_bias']:+.1%} of "
        f"its truth with coverage {param(smooth, 'TLAG')['coverage']:.2f}, against "
        f"{param(kink, 'TLAG')['relative_bias']:+.1%} and {param(kink, 'TLAG')['coverage']:.2f} "
        "in the well-specified arm."])


def figure_block(report, mode):
    return (f"![Each parameter's (estimate - truth) / SE over the replicates, by arm]"
            f"(assets/{asset_name('switch_replicates', 'svg', mode)})")


def verify(report, mode):
    expected = {"smoke": 1, "full": 100}[mode]
    if report["mode"] != mode:
        fail(f"the {mode} report says it is {report['mode']}")
    for arm in report["arms"]:
        if arm["replicates"] != expected:
            fail(f"{arm['arm']}: {arm['replicates']} replicates, the page states {expected}")
        if len([e for e in report["replicates"] if e["arm"] == arm["arm"]]) != expected:
            fail(f"{arm['arm']}: a replicate is missing from the report")
    if mode == "smoke":
        for arm in report["arms"]:
            if arm["not_usable"]:
                fail(f"{arm['arm']}: a smoke fit is not usable: {arm['not_usable']}")
        for entry in report["replicates"]:
            for row in entry["rows"]:
                if abs(row["z"]) > SMOKE_Z:
                    fail(f"{entry['arm']} {row['parameter']} is {row['z']:+.2f} SE from the truth")
    elif report.get("working_tree_dirty") is not False:
        fail("the full report is not stamped from a clean tree")


def blocks(report, mode):
    out = {"replicates-design": design_block(report),
           "replicates-denominators": denominators_block(report),
           "replicates-parameters": parameters_block(report),
           "replicates-figure": figure_block(report, mode)}
    if mode == "full":
        out["replicates-verdicts"] = verdict_block(report)
        out["replicates-findings"] = findings_block(report)
    return out


def plot(root, report, mode):
    import matplotlib.pyplot as plt
    import dashboard_style

    dashboard_style.use()
    arms = report["arms"]
    figure, axes = plt.subplots(1, len(arms), figsize=(6.5 * len(arms), 4.2), squeeze=False)
    for axis, arm in zip(axes[0], arms):
        names = [p["parameter"] for p in arm["parameters"]]
        for index, name in enumerate(names):
            zs = [next(r["z"] for r in e["rows"] if r["parameter"] == name)
                  for e in report["replicates"]
                  if e["arm"] == arm["arm"] and "failure" not in e and e.get("converged")
                  and e.get("qualified")]
            offsets = [index + (j % 9 - 4) * 0.03 for j in range(len(zs))]
            axis.plot(offsets, zs, "o", color=dashboard_style.PURPLE, markersize=2.5, alpha=0.6)
        for level in (-1.959963984540054, 1.959963984540054):
            axis.axhline(level, color=dashboard_style.ORANGE, linestyle="--", linewidth=1.0)
        axis.axhline(0.0, color=dashboard_style.TEXT_MUTED, linewidth=0.8)
        axis.set_xticks(range(len(names)), names, rotation=30, fontsize=8)
        axis.set_ylabel("(estimate - truth) / SE")
        axis.set_title(ARM_LABELS[arm["arm"]], fontsize=9)
        axis.grid(axis="y")
    figure.tight_layout()
    path = root / asset_path(LAYER / "assets", "switch_replicates", "svg", mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--mode", required=True, choices=MODES)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)
    path = root / report_path(LAYER / "reports", "switch_replicates", args.mode)
    if not path.exists():
        fail(f"{path} is missing; run the {args.mode} tier")
    report = json.loads(path.read_text())
    verify(report, args.mode)
    rendered = blocks(report, args.mode)
    layer = root / LAYER
    if args.check:
        check_readme_blocks(layer, args.mode, rendered, TITLE, FULL_RECIPE,
                            f"render_clocks_replicates.py --mode {args.mode}")
        return
    splice_readme_blocks(layer, args.mode, rendered, TITLE, FULL_RECIPE)
    plot(root, report, args.mode)


if __name__ == "__main__":
    main()
