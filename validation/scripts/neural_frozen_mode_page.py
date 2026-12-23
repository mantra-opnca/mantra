"""The frozen-mode section of `validation/neural_inference/`'s pages (issue #177): tables and figure from
`reports/frozen_mode.json`, by `render_neural_inference.py`, which is the script to run."""

import json
from pathlib import Path

from evidence_provenance import describe
from evidence_tier import asset_name, asset_path, report_path
from readme_blocks import table as aligned_table

PLAN = Path(__file__).resolve().parents[1] / "neural_inference/predeclared_frozen_mode.json"
STEM = "frozen_mode"
BLOCKS = {"weights": "Network weights", "structural": "Structural fixed effects", "residual": "Residual scales",
          "omega": "Omega"}
POINTS = {"package": "Package values", "start": "Start", "fitted": "Fitted"}
ARMS = {"exact": "Exact", "weights": "Weights frozen", "omega": "Omega frozen", "all": "All frozen"}
STAGES = {"line_search": "Line search", "fixed_schedule": "Fixed schedule"}


def load(layer, mode):
    path = report_path(layer / "reports", STEM, mode)
    return json.loads(path.read_text()) if path.exists() else None


def number(value, digits=3):
    return "none" if value is None else f"{value:.{digits}g}"


def gradient_inside(block, point, limits):
    """Whether every gradient measure read at `point` is inside its predeclared limit."""
    inside = block["omitted_over_score_sd"] <= limits["omitted_over_score_sd"]
    if point == "fitted":
        return inside
    return (inside and block["relative_error"] is not None and block["relative_error"] <= limits["relative_error"]
            and block["cosine"] is not None and block["cosine"] >= limits["cosine"])


def largest_sd_change(arm):
    """The random effect or residual scale that differs most from the exact arm's, as a ratio."""
    return max(arm["sd_ratio"].values(), key=lambda r: abs(r - 1))


def fit_inside(arm, limits):
    return arm["objective_excess"] <= limits["objective_excess"] and abs(largest_sd_change(arm) - 1) <= limits["sd_ratio"]


def yes(value):
    return "yes" if value else "no"


def check_table(report):
    return aligned_table(["Check", "Limit", "Found", "Inside"], ["---", "---:", "---:", "---"],
                         [[c["check"], number(c["limit"], 1), number(c["value"], 2), yes(c["passed"])]
                          for c in report["checks"]])


def gradient_table(report, limits):
    rows = []
    for case in report["cases"].values():
        for point, label in POINTS.items():
            for name, title in BLOCKS.items():
                block = case["points"][point]["blocks"].get(name)
                if block is None:
                    continue
                fitted = point == "fitted"
                rows.append([case["label"], label, title, number(block["exact"]), number(block["omitted"]),
                             "" if fitted else number(block["relative_error"]),
                             "" if fitted else number(block["cosine"], 4), number(block["omitted_over_score_sd"], 2),
                             number(block["whitened_over_score_sd"], 2) if name == "omega" else "",
                             yes(gradient_inside(block, point, limits))])
    return aligned_table(
        ["Case", "Point", "Block", "Size of exact gradient", "Size of omitted term", "Relative error", "Cosine",
         "Omitted / score SD", "The same, whitened mode held", "Inside the limits"],
        ["---", "---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---"], rows)


def fit_table(report, limits):
    rows = []
    for case in report["cases"].values():
        for arm, title in ARMS.items():
            if arm not in case["line_search"]:
                continue
            row = [case["label"], title]
            for stage in STAGES:
                found = case[stage].get(arm)
                if found is None or "failed" in found:
                    row += ["failed", "", ""]
                    continue
                exact = arm == "exact"
                row += [f"{found['objective']:.2f}" if exact else f"{found['objective_excess']:+.3g}",
                        number(found["exact_gradient_norm"]), "" if exact else number(largest_sd_change(found))]
            stop = case["line_search"][arm]
            row.append("" if "failed" in stop else f"{stop['stop']}, {len(stop['trace'])}")
            arms = [case[stage].get(arm) for stage in STAGES]
            row.append("" if arm == "exact" else
                       yes(all(a and "failed" not in a and fit_inside(a, limits) for a in arms)))
            rows.append(row)
    return aligned_table(
        ["Case", "Gradient", "Line search: J above exact's", "Exact gradient there", "Largest SD ratio",
         "Fixed schedule: J above exact's", "Exact gradient there", "Largest SD ratio",
         "Line search's stop and iterations", "Inside the limits"],
        ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---", "---"], rows)


def failures(report):
    lines = [f"- {case['label']}, {STAGES[stage].lower()}, {ARMS[arm].lower()}: {found['failed']}"
             for case in report["cases"].values() for stage in STAGES
             for arm, found in case[stage].items() if "failed" in found]
    return "\n".join(["Arms that failed:", *lines]) if lines else "No arm failed."


def section(report, mode):
    """The generated block; a study that has not been recorded says so."""
    if report is None:
        return "Not recorded yet: `just on-demand neural-frozen-mode` writes it."
    limits = json.loads(PLAN.read_text())["negligible"]
    return "\n\n".join([
        f"Computed at {describe(report)}.",
        "The definition, checked:", check_table(report),
        f"The gradient, by block. Limits: relative error {limits['relative_error']}, cosine {limits['cosine']}, omitted "
        f"term over the score's standard deviation {limits['omitted_over_score_sd']}. The exact gradient "
        "goes to zero at an optimum, so at the fitted point only the last is read.", gradient_table(report, limits),
        f"The fits. Limits: {limits['objective_excess']} units of J (-ln L) and {limits['sd_ratio']:.0%} of any standard "
        "deviation. The exact rows give J itself.", fit_table(report, limits), failures(report),
        f"![The omitted term by block and case, and what each frozen fit loses](assets/{asset_name(STEM, 'png', mode)})"])


def figure(report, assets, mode):
    import dashboard_style as style
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    style.use()
    limits = json.loads(PLAN.read_text())["negligible"]
    cases = list(report["cases"].values())
    drawn, (left, right) = plt.subplots(1, 2, figsize=(15, 6.2), sharey=True)
    colours = dict(zip(BLOCKS, (style.TEAL, style.ORANGE, style.BLUE, style.PURPLE)))
    rows = range(len(cases))
    for k, case in enumerate(cases):
        for j, name in enumerate(BLOCKS):
            at = k + 0.24 * (j - 1.5)
            for point, filled in (("start", False), ("fitted", True)):
                block = case["points"][point]["blocks"].get(name)
                if block:
                    left.plot(block["omitted_over_score_sd"], at, "o", ms=9, mew=1.8, color=colours[name],
                              mfc=colours[name] if filled else "none")
    left.axvline(limits["omitted_over_score_sd"], color=style.TEXT_MUTED, ls="--", lw=1.4)
    left.set(xscale="log", xlabel="Omitted term over the score's standard deviation",
             title="What holding the modes leaves out of the gradient")
    left.set_yticks(rows, [case["label"] for case in cases])
    left.set_ylim(len(cases) - 0.45, -0.55)
    left.legend(handles=[
        *(Line2D([], [], ls="", marker="o", ms=9, color=colours[b], label=title) for b, title in BLOCKS.items()),
        Line2D([], [], ls="", marker="o", ms=9, mew=1.8, mfc="none", color=style.TEXT_LIGHT, label="At the start"),
        Line2D([], [], ls="", marker="o", ms=9, color=style.TEXT_LIGHT, label="At the exact fit's end"),
        Line2D([], [], ls="--", color=style.TEXT_MUTED, label="Predeclared limit")],
        loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4)
    arms = {"weights": style.TEAL, "omega": style.PURPLE, "all": style.PINK}
    marks = {"line_search": "D", "fixed_schedule": "s"}
    for k, case in enumerate(cases):
        for j, arm in enumerate(arms):
            for i, stage in enumerate(STAGES):
                found = case[stage].get(arm)
                if found and "failed" not in found:
                    right.plot(found["objective_excess"], k + 0.28 * (j - 1) + 0.1 * (i - 0.5), marks[stage], ms=8,
                               color=arms[arm])
    right.axvline(limits["objective_excess"], color=style.TEXT_MUTED, ls="--", lw=1.4)
    right.set_xscale("symlog", linthresh=0.01)
    lost = [found["objective_excess"] for case in cases for stage in STAGES for arm, found in case[stage].items()
            if arm in arms and "failed" not in found]
    right.set_xlim(3 * min(*lost, -0.01), 3 * max(*lost, limits["objective_excess"]))
    right.set(xlabel="J (-ln L) above the exact gradient's fit", title="What a fit on the frozen gradient loses")
    right.legend(handles=[
        *(Line2D([], [], ls="", marker="o", ms=9, color=c, label=ARMS[a]) for a, c in arms.items()),
        Line2D([], [], ls="--", color=style.TEXT_MUTED, label="Predeclared limit"),
        *(Line2D([], [], ls="", marker=marks[s], ms=8, color=style.TEXT_LIGHT, label=title)
          for s, title in STAGES.items())],
        loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3)
    for axis in (left, right):
        axis.grid(True, axis="x")
        for k in rows:
            axis.axhline(k + 0.5, color=style.GRID_COLOR, lw=1)
    if mode == "smoke":
        drawn.text(0.5, 1.0, "SMOKE RUN: fits of a few steps, not a result", ha="center", va="bottom", fontsize=13,
                   color=style.ORANGE)
    drawn.tight_layout()
    assets.mkdir(parents=True, exist_ok=True)
    drawn.savefig(asset_path(assets, STEM, "png", mode), dpi=130, bbox_inches="tight")
    plt.close(drawn)
