#!/usr/bin/env python3
"""Issue #34: the tables and figures of `validation/model_composition/README.md`.

Reads the reports under `validation/model_composition/reports/` and rewrites the README's
generated blocks and the figures under `assets/`. It measures nothing. `--check` writes nothing and
fails if the README is not what the reports render to; `just validation` runs that, so a rerun of a
study cannot leave the page describing an older one.

Usage: model_composition_evidence.py ROOT [--check]
"""

import json
import math
import sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else ".").resolve()
CHECK = "--check" in sys.argv[1:]
sys.path.insert(0, str(ROOT / "validation/scripts"))
from evidence_provenance import describe  # noqa: E402
from render_parallel_readmes import replace_block, table  # noqa: E402

HERE = ROOT / "validation/model_composition"
REPORTS = HERE / "reports"
ASSETS = HERE / "assets"
README = HERE / "README.md"

PK_EFFECTS = {"ETA_KA", "ETA_KE"}


def sig(value, digits=3):
    if value is None:
        return "n/a"
    if value == 0:
        return "0"
    magnitude = abs(value)
    if magnitude < 1e-3 or magnitude >= 1e5:
        return f"{value:.{digits - 1}e}"
    return f"{value:.{max(0, digits - 1 - math.floor(math.log10(magnitude)))}f}"


def load(name):
    return json.loads((REPORTS / name).read_text())


# --- Block-diagonal Omega -------------------------------------------------------------------


def cross_cell(cell):
    return (cell["row"] in PK_EFFECTS) != (cell["column"] in PK_EFFECTS)


def omega_blocks(report):
    initial = report["initial_objective"]
    chart = report["chart"]
    provenance = (
        f"Computed at {describe(report)} by `just model-composition-omega-structure-full` "
        f"({report['subjects']} subjects)."
    )
    initial_table = table(
        ["objective at the declared point", "value"],
        ["---", "---:"],
        [
            ["PK package on its own records", f"{initial['pk']:.9f}"],
            ["biomarker package on its own records", f"{initial['biomarker']:.9f}"],
            ["sum", f"{initial['pk'] + initial['biomarker']:.9f}"],
            ["one package, both subsystems, block-diagonal Omega", f"{initial['joint']:.9f}"],
            ["difference", sig(initial["joint"] - initial["pk"] - initial["biomarker"])],
        ],
    )
    chart_table = table(
        ["Omega", "covariance cells", "chart coordinates"],
        ["---", "---:", "---:"],
        [
            ["block-diagonal (declared `structure`)", chart["structured"]["omega_cells"],
             chart["structured"]["omega_coordinates"]],
            ["unstructured control (same numbers)", chart["unstructured"]["omega_cells"],
             chart["unstructured"]["omega_coordinates"]],
        ],
    )
    rows = []
    for row in report["optimizers"]:
        joint, separate = row["joint"], row["separate"]
        rows.append([
            row["optimizer"],
            f"{joint['objective']:.6f}",
            f"{separate['objective']:.6f}",
            sig(row["objective_gap"]),
            sig(row["max_parameter_relative_gap"]),
            sig(row["max_omega_correlation_gap"]),
            sig(row["max_abs_cross_covariance"]),
            f"{'yes' if joint['converged'] else 'no'} / {'yes' if separate['converged'] else 'no'}",
            f"{joint['iterations']} / {separate['iterations']}",
        ])
    control = report["control"]
    control_cross = max(abs(c["value"]) for c in control["omega"] if cross_cell(c))
    rows.append([
        "Rtr, unstructured control",
        f"{control['objective']:.6f}",
        f"{control['separate_objective']:.6f}",
        sig(control["objective"] - control["separate_objective"]),
        sig(control["max_parameter_relative_gap"]),
        sig(control["max_omega_correlation_gap"]),
        sig(control_cross),
        f"{'yes' if control['converged'] else 'no'} / yes",
        "",
    ])
    optimizer_table = table(
        ["optimizer", "joint objective", "separate objectives, summed", "objective gap",
         "largest parameter gap (relative)", "largest Omega gap (correlation units)",
         "largest cross-subsystem covariance", "converged (joint / separate)",
         "iterations (joint / separate)"],
        ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---", "---:"],
        rows,
    )
    structured = {u["parameter"]: u for u in report["uncertainty"]["structured"]}
    unstructured = {u["parameter"]: u for u in report["uncertainty"]["unstructured"]}
    uncertainty_rows = []
    for name, cell in structured.items():
        if "covariance" not in name:
            continue
        other = unstructured[name]
        uncertainty_rows.append([
            f"`{name}`",
            f"`{cell['derivation']['kind']}`",
            sig(cell["estimate"]),
            sig(cell["standard_deviation"]) if cell["has_coordinate"] else "none (no coordinate)",
            f"`{other['derivation']['kind']}`",
            sig(other["estimate"]),
            sig(other["standard_deviation"]),
        ])
    uncertainty_table = table(
        ["covariance", "structured: derivation", "estimate", "standard error",
         "unstructured: derivation", "estimate", "standard error"],
        ["---", "---", "---:", "---:", "---", "---:", "---:"],
        uncertainty_rows,
    )
    largest_gap = max(abs(r["objective_gap"]) for r in report["optimizers"])
    worst_relative = max(abs(r["objective_gap"]) / r["separate"]["objective"]
                         for r in report["optimizers"])
    headline = (
        f"Over {len(report['optimizers'])} optimizer configurations the largest objective gap is "
        f"{sig(largest_gap)} ({sig(worst_relative)} of the objective), every cross-subsystem "
        f"covariance is exactly zero, and the largest Omega disagreement is "
        f"{sig(max(r['max_omega_correlation_gap'] for r in report['optimizers']))} correlation "
        f"units. The unstructured control lands {sig(control['separate_objective'] - control['objective'])} "
        f"below the separate fits' objective with a cross-subsystem correlation of up to "
        f"{sig(control['max_omega_correlation_gap'])}."
    )
    return {
        "omega-headline": headline,
        "omega-provenance": provenance,
        "omega-initial": initial_table,
        "omega-chart": chart_table,
        "omega-optimizers": optimizer_table,
        "omega-uncertainty": uncertainty_table,
    }


def omega_matrix(cells, effects):
    index = {e: i for i, e in enumerate(effects)}
    matrix = [[0.0] * len(effects) for _ in effects]
    for c in cells:
        i, j = index[c["row"]], index[c["column"]]
        matrix[i][j] = matrix[j][i] = c["value"]
    return matrix


def correlation(matrix):
    n = len(matrix)
    return [[matrix[i][j] / math.sqrt(matrix[i][i] * matrix[j][j]) for j in range(n)]
            for i in range(n)]


def omega_figures(report, plt, style):
    effects = ["ETA_KA", "ETA_KE", "ETA_KIN", "ETA_KOUT"]
    rtr = next(r for r in report["optimizers"] if r["optimizer"] == "Rtr")
    panels = [
        ("separate fits", rtr["separate"]["omega"]),
        ("one fit, block-diagonal", rtr["joint"]["omega"]),
        ("one fit, unstructured control", report["control"]["omega"]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    for ax, (title, cells) in zip(axes, panels):
        corr = correlation(omega_matrix(cells, effects))
        image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        for i in range(4):
            for j in range(4):
                structural = (effects[i] in PK_EFFECTS) != (effects[j] in PK_EFFECTS)
                text = f"{corr[i][j]:+.2f}"
                ax.text(j, i, text, ha="center", va="center", fontsize=9,
                        color=style.BG_DARK if abs(corr[i][j]) < 0.6 else style.TEXT_LIGHT)
                if structural and title != "one fit, unstructured control":
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                               hatch="///", edgecolor=style.TEXT_MUTED,
                                               linewidth=0))
        ax.set_xticks(range(4), [e.replace("ETA_", "") for e in effects])
        ax.set_yticks(range(4), [e.replace("ETA_", "") for e in effects])
        ax.set_title(title)
    fig.colorbar(image, ax=axes, shrink=0.8, label="fitted random-effect correlation")
    fig.suptitle("Fitted Omega (Rtr): hatched cells are declared structural zeros", y=0.98)
    fig.savefig(ASSETS / "omega_structure_heatmaps.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    rows = report["optimizers"]
    names = [r["optimizer"].replace(" (non-centered)", "\n(non-centered)") for r in rows]
    series = [
        ("objective gap (relative)", [abs(r["objective_gap"]) / r["separate"]["objective"] for r in rows],
         abs(report["control"]["objective"] - report["control"]["separate_objective"])
         / report["control"]["separate_objective"], "o"),
        ("parameter gap (relative)", [r["max_parameter_relative_gap"] for r in rows],
         report["control"]["max_parameter_relative_gap"], "s"),
        ("Omega gap (correlation units)", [r["max_omega_correlation_gap"] for r in rows],
         report["control"]["max_omega_correlation_gap"], "^"),
    ]
    fig, ax = plt.subplots(figsize=(12, 5.6))
    x = list(range(len(rows)))
    for k, (label, values, control, marker) in enumerate(series):
        color = style.SERIES[k]
        ax.scatter([xi + (k - 1) * 0.18 for xi in x], values, marker=marker, s=60, color=color,
                   label=f"{label}, block-diagonal")
        ax.axhline(control, color=color, linestyle="--", linewidth=1.2,
                   label=f"{label}, unstructured control (Rtr)")
    ax.set_yscale("log")
    ax.set_xticks(x, names, fontsize=9)
    ax.set_ylabel("disagreement with the separate fits")
    ax.grid(True, axis="y")
    ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    ax.set_title("One fit with a block-diagonal Omega against the two separate fits")
    fig.savefig(ASSETS / "omega_structure_optimizers.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# --- Driver ---------------------------------------------------------------------------------


def main():
    reports = {"omega": load("omega_structure.json")}
    blocks = {}
    blocks.update(omega_blocks(reports["omega"]))
    original = README.read_text()
    text = original
    for name, body in blocks.items():
        text = replace_block(text, name, body, README)
    if CHECK:
        if text != original:
            raise SystemExit(f"{README.relative_to(ROOT)} is not what its reports render to; "
                             "run validation/scripts/model_composition_evidence.py and commit it")
        return
    README.write_text(text)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import dashboard_style as style
    style.use()
    ASSETS.mkdir(parents=True, exist_ok=True)
    omega_figures(reports["omega"], plt, style)


if __name__ == "__main__":
    main()
