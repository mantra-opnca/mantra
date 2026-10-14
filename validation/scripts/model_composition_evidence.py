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


# --- Analytical kernels lowered to generic_ode -------------------------------------------------

KIND_ORDER = ["one_compartment_linear", "mammillary_linear", "one_compartment_michaelis_menten",
              "transit_absorption_linear", "matrix_exponential",
              "one_compartment_zero_order_elimination"]
GAP_KEYS = [("prediction", "prediction"), ("conditional_nll", "conditional NLL"),
            ("gradient", "joint gradient"), ("hessian", "joint Hessian")]


def lowering_blocks(report):
    rows = report["rows"]
    kinds = [k for k in KIND_ORDER if any(r["kind"] == k for r in rows)]
    summary = []
    for kind in kinds:
        mine = [r for r in rows if r["kind"] == kind]
        compared = [r for r in mine if r["status"] == "lowered"]
        def worst(key):
            values = [r["max_relative_gap"][key] for r in compared if key in r["max_relative_gap"]]
            return sig(max(values)) if values else "n/a"
        objective = [r["laplace_objective"]["relative_gap"] for r in compared
                     if "relative_gap" in r.get("laplace_objective", {})]
        summary.append([
            f"`{kind}`", len(mine), len(compared),
            sum(r["status"] == "lowered, not compared" for r in mine),
            sum(r["status"] == "refused" for r in mine),
            *[worst(key) for key, _ in GAP_KEYS],
            sig(max(objective)) if objective else "n/a",
        ])
    summary_table = table(
        ["kind", "fixtures", "lowered and compared", "lowered, not compared", "refused",
         *[f"largest {label} gap" for _, label in GAP_KEYS], "largest Laplace objective gap"],
        ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
        summary,
    )
    refused = {}
    for r in rows:
        if r["status"] == "refused":
            refused.setdefault((r["kind"], r["reason"]), []).append(r["fixture"])
    refused_table = table(
        ["kind", "reason", "fixtures"],
        ["---", "---", "---"],
        [[f"`{kind}`", reason, ", ".join(f"`{Path(f).name}`" for f in files)]
         for (kind, reason), files in sorted(refused.items())],
    )
    uncompared = {}
    for r in rows:
        reason = r.get("reason") or r.get("derivatives_not_compared")
        if r["status"] == "lowered, not compared" or "derivatives_not_compared" in r:
            label = reason.split(":")[0] if reason else "unknown"
            key = (r["status"], reason[:160] if reason else "")
            uncompared.setdefault(key, []).append(r["fixture"])
    uncompared_table = table(
        ["what was not compared", "why", "fixtures"],
        ["---", "---", "---:"],
        [["everything" if status == "lowered, not compared" else "the joint derivatives",
          reason, len(files)] for (status, reason), files in sorted(uncompared.items())],
    )
    compared = [r for r in rows if r["status"] == "lowered"]
    worst_prediction = max(r["max_relative_gap"]["prediction"] for r in compared)
    with_derivatives = [r for r in compared if "hessian" in r["max_relative_gap"]]
    worst_derivative = max(max(r["max_relative_gap"][k] for k in ("conditional_nll", "gradient", "hessian"))
                           for r in with_derivatives)
    headline = (
        f"{len(rows)} analytical fixtures: {len(compared)} lowered and compared against their closed "
        f"forms ({len(with_derivatives)} of them through the joint Hessian), "
        f"{sum(r['status'] == 'lowered, not compared' for r in rows)} lowered without a comparison the "
        f"generated design could make, {sum(r['status'] == 'refused' for r in rows)} refused by name. "
        f"The largest prediction gap is {sig(worst_prediction)} and the largest conditional NLL, "
        f"gradient or Hessian gap {sig(worst_derivative)}, at ODE tolerances rtol "
        f"{sig(report['tolerances']['rtol'])}, atol {sig(report['tolerances']['atol'])}."
    )
    atol = report["tolerances"]["atol"]
    dominated = [r for r in compared if r.get("smallest_prediction_at_modes", 1.0) <= 1e3 * atol]
    atol_table = table(
        ["fixture", "smallest prediction at the closed form's modes", "Laplace objective gap",
         "largest gap at the fixed comparison point"],
        ["---", "---:", "---:", "---:"],
        [[f"`{r['fixture']}`", sig(r["smallest_prediction_at_modes"]),
          sig(r.get("laplace_objective", {}).get("relative_gap")),
          sig(max(r["max_relative_gap"].values()))] for r in dominated],
    )
    return {
        "lowering-atol": atol_table,
        "lowering-headline": headline,
        "lowering-summary": summary_table,
        "lowering-refused": refused_table,
        "lowering-not-compared": uncompared_table,
    }


def lowering_figures(report, plt, style):
    rows = [r for r in report["rows"] if r["status"] == "lowered"]
    kinds = [k for k in KIND_ORDER if any(r["kind"] == k for r in rows)]
    keys = GAP_KEYS + [("laplace", "Laplace objective")]
    markers = ["o", "s", "^", "D", "v"]
    fig, axes = plt.subplots(1, len(keys), figsize=(16, 4.8), sharey=True)
    floor = 1e-16
    for ax, (key, label) in zip(axes, keys):
        for k, kind in enumerate(kinds):
            values = []
            for r in rows:
                if r["kind"] != kind:
                    continue
                if key == "laplace":
                    value = r.get("laplace_objective", {}).get("relative_gap")
                else:
                    value = r["max_relative_gap"].get(key)
                if value is not None:
                    values.append(max(value, floor))
            xs = [k + 0.25 * math.sin(7.3 * i) for i in range(len(values))]
            ax.scatter(xs, values, s=18, color=style.SERIES[k % len(style.SERIES)],
                       marker=markers[k % len(markers)], alpha=0.8,
                       label=kind.replace("_", " ") if key == "prediction" else None)
        ax.axhline(report["tolerances"]["rtol"], color=style.TEXT_MUTED, linestyle="--", linewidth=1)
        ax.set_yscale("log")
        ax.set_xticks(range(len(kinds)), [str(k + 1) for k in range(len(kinds))])
        ax.set_title(label, fontsize=10)
        ax.grid(True, axis="y")
    axes[0].set_ylabel("largest relative gap, generic_ode against closed form")
    fig.legend(loc="lower center", ncol=len(kinds), fontsize=8, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Analytical kernels written as generic_ode: agreement with the closed form "
                 "(dashed: ODE rtol; exact agreement drawn at 1e-16)", y=1.0)
    fig.savefig(ASSETS / "lowering_oracle.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# --- Driver ---------------------------------------------------------------------------------


def main():
    reports = {"omega": load("omega_structure.json"), "lowering": load("lowering_oracle.json")}
    blocks = {}
    blocks.update(omega_blocks(reports["omega"]))
    blocks.update(lowering_blocks(reports["lowering"]))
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
    lowering_figures(reports["lowering"], plt, style)


if __name__ == "__main__":
    main()
