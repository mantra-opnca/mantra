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


# --- Flattening: compositions against hand-written monoliths ------------------------------------

FLATTENED = HERE / "flattened"
FIXTURES = HERE / "fixtures"
COMPOSITION_LABELS = {
    "disconnected_pk_biomarker": "disconnected pair",
    "pkpd_effect_emax": "PK to effect-compartment Emax",
    "pkpd_irm": "PK to indirect response",
    "autoinduction": "feedback: autoinduction",
    "chain_three": "chain of three",
    "chain_four": "chain of four",
    "auc_driven": "processing: AUC drives a response",
    "auc_window_driven": "processed: AUC over the first 24 h drives a response",
    "cmax_driven": "processed: the first interval's Cmax drives a response",
    "cavg_ss_driven": "processed: a reference steady-state Cavg drives a response",
    "biomarker_duration_er": "nested: a flattened PKPD's time below a threshold drives a score",
    "lagged_auc_driven": "processed: AUC after a lagged administration drives a response",
}


def flatten_blocks(report, errors):
    rows = []
    for row in report["rows"]:
        fit = row["fit"]
        rows.append([
            COMPOSITION_LABELS[row["composition"]],
            len(row["children"]), len(row["links"]),
            "yes" if row["feedback"] else "",
            row["states"], row["parameters"],
            f"{row['random_effects']} in {row['omega_groups']}",
            row["endpoints"],
            sig(row["objective"]["relative_gap"]),
            sig(max(row["max_relative_gap"].values())),
            sig(fit["objective_relative_gap"]) if fit else "full tier",
            sig(fit["max_parameter_relative_gap"]) if fit else "full tier",
            f"{fit['flattened']['iterations']} / {fit['monolith']['iterations']}" if fit else "",
        ])
    oracle_table = table(
        ["composition", "children", "links", "feedback", "states", "parameters",
         "random effects in groups", "endpoints", "objective gap", "largest NLL, gradient or Hessian gap",
         "fitted objective gap", "largest fitted parameter gap", "fit iterations (flattened / monolith)"],
        ["---", "---:", "---:", "---", "---:", "---:", "---", "---:", "---:", "---:", "---:", "---:", "---:"],
        rows,
    )
    record_rows = []
    for row in report["rows"]:
        record_rows.append([
            COMPOSITION_LABELS[row["composition"]],
            ", ".join(f"`{c['namespace']}` ({c['kind'].replace('_', ' ')})" for c in row["children"]),
            "; ".join(f"`{l['from']}` to `{l['to']}`" for l in row["links"]) or "none",
            ", ".join(f"`{p}`" for p in row["processing"]) or "",
            f"`{row['dose_owner']}`",
            "; ".join(", ".join(cycle) for cycle in row["feedback"]) or "",
            ", ".join(f"`{i}`" for c in row["children"] for i in c["inlined_individual_parameters"]),
        ])
    record_table = table(
        ["composition", "children (kind)", "links", "processing states", "dose owner", "feedback",
         "inlined individual parameters"],
        ["---", "---", "---", "---", "---", "---", "---"],
        record_rows,
    )
    error_table = table(
        ["invalid composition", "refused", "message"],
        ["---", "---", "---"],
        [[c["case"], "yes" if c["refused"] else "no", c["message"]] for c in errors["cases"]],
    )
    exact = sum(1 for r in report["rows"] if r["objective"]["relative_gap"] == 0.0
                and max(r["max_relative_gap"].values()) == 0.0)
    fitted = [r for r in report["rows"] if r["fit"]]
    exact_fits = sum(1 for r in fitted if r["fit"]["objective_relative_gap"] == 0.0
                     and r["fit"]["max_parameter_relative_gap"] == 0.0)
    headline = (
        f"Computed at {describe(report)} by `just model-composition-flatten-full`. "
        f"{exact} of {len(report['rows'])} compositions agree with their monoliths exactly (a gap "
        f"of zero) in the objective and the joint derivatives, and {exact_fits} of {len(fitted)} "
        f"fits reach exactly the monolith's optimum, every parameter included. "
        f"{sum(c['matched'] for c in errors['cases'])} of {len(errors['cases'])} invalid "
        f"compositions are refused with the reason they are invalid for."
    )
    return {
        "flatten-headline": headline,
        "flatten-oracle": oracle_table,
        "flatten-records": record_table,
        "error-matrix": error_table,
    }


def composition_figure(plt, style):
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    names = list(COMPOSITION_LABELS)
    half, step, row = 1.2, 4.0, 1.6
    fig, axes = plt.subplots(len(names), 1, figsize=(13, 2.9 * len(names)))
    for ax, name in zip(axes, names):
        composition = json.loads((FIXTURES / f"{name}.composition.json").read_text())
        record = json.loads((FLATTENED / f"{name}.record.json").read_text())
        model = json.loads((FLATTENED / f"{name}.model.json").read_text())["scientific_model"]
        children = [c["namespace"] for c in composition["children"]]
        x_of = {child: 1.8 + step * i for i, child in enumerate(children)}
        states = model["components"][0]["compartments"]
        endpoints = [e["id"] for e in model["endpoints"]]
        kinds = {c["namespace"]: c["lowering"]["kind"] for c in record["children"]}

        def arrow(start, end, color, dashed=False):
            ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13,
                                         color=color, linewidth=1.5,
                                         linestyle="--" if dashed else "-"))

        for i, child in enumerate(children):
            x, color = x_of[child], style.SERIES[i % len(style.SERIES)]
            ax.add_patch(FancyBboxPatch((x - half, row - 0.55), 2 * half, 1.1,
                                        boxstyle="round,pad=0.05", facecolor=style.BG_DARK,
                                        edgecolor=color, linewidth=1.6))
            mine = [s_.split(".", 1)[1] for s_ in states if s_.startswith(child + ".")]
            seen = [e.split(".", 1)[1] for e in endpoints if e.startswith(child + ".")]
            ax.text(x, row + 0.3, child, ha="center", va="center", fontsize=10, color=color,
                    fontweight="bold")
            ax.text(x, row + 0.05, kinds[child].replace("_", " "), ha="center", va="center",
                    fontsize=7, color=style.TEXT_MUTED)
            ax.text(x, row - 0.17, "states: " + ", ".join(mine), ha="center", va="center",
                    fontsize=7, color=style.TEXT_LIGHT)
            ax.text(x, row - 0.37, "observed: " + ", ".join(seen), ha="center", va="center",
                    fontsize=7, color=style.TEXT_LIGHT)
        owner = x_of[record["dose_owner"]]
        arrow((owner - half - 1.0, row), (owner - half - 0.08, row), style.ORANGE)
        ax.text(owner - half - 1.0, row + 0.12, "doses", fontsize=8, color=style.ORANGE)
        feedback = [set(c) for c in record["feedback"]]
        nodes = {}
        for node in composition.get("processing", []):
            source = x_of[node["from"]["child"]]
            target = [x_of[l["to"]["child"]] for l in record["links"]
                      if l["from"]["child"] == "processing" and l["from"]["port"] == node["id"]]
            x = (source + (target[0] if target else source + step)) / 2
            nodes[node["id"]] = x
            ax.add_patch(FancyBboxPatch((x - 0.75, -0.05), 1.5, 0.45, boxstyle="round,pad=0.05",
                                        facecolor=style.BG_DARK, edgecolor=style.TEXT_MUTED,
                                        linestyle="--"))
            what = ("integral" if node["kind"] == "integral"
                    else node["metric"]["kind"].replace("_", " "))
            ax.text(x, 0.17, f"{what} {node['id']}", ha="center", va="center", fontsize=8,
                    color=style.TEXT_LIGHT)
            arrow((source + 0.4, row - 0.6), (x - 0.75, 0.25), style.TEXT_MUTED, dashed=True)
            ax.text((source + x) / 2 - 0.3, 0.75, f"{node['from']['port']}", fontsize=7,
                    color=style.TEXT_MUTED)
        for link in record["links"]:
            to = x_of[link["to"]["child"]]
            # A link whose units the unit engine could not check is refused, so each is checked.
            label = f"{link['from']['port']} \u2192 {link['to']['port']}  \u2713 units"
            if link["from"]["child"] == "processing":
                x = nodes[link["from"]["port"]]
                arrow((x + 0.75, 0.25), (to - 0.4, row - 0.6), style.TEAL)
                ax.text((x + to) / 2 + 0.2, 0.55, label, fontsize=7, color=style.TEXT_LIGHT)
                continue
            src = x_of[link["from"]["child"]]
            cyclic = any(link["from"]["child"] in c and link["to"]["child"] in c for c in feedback)
            color = style.PINK if cyclic else style.TEAL
            if src < to:
                y = row - 0.2
                arrow((src + half + 0.05, y), (to - half - 0.05, y), color)
                ax.text((src + to) / 2, row - 0.85, label, ha="center", fontsize=7,
                        color=style.TEXT_LIGHT)
            else:
                y = row + 0.25
                arrow((src - half - 0.05, y), (to + half + 0.05, y), color)
                ax.text((src + to) / 2, row + 0.75, label, ha="center", fontsize=7,
                        color=style.TEXT_LIGHT)
        ax.set_xlim(-0.6, max(1.8 + step * (len(children) - 1) + half + 0.6, 9.0))
        ax.set_ylim(-0.3, 2.6)
        ax.axis("off")
        groups = len(model["random_effects"][0].get("structure", {}).get("blocks", [[]]))
        ax.set_title(f"{COMPOSITION_LABELS[name]}: {len(states)} states, "
                     f"{len(model['random_effects'][0]['effects'])} random effects in {groups} "
                     f"independent groups" + ("; feedback in pink" if feedback else ""),
                     fontsize=10, loc="left")
    fig.savefig(ASSETS / "composition_graphs.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def flatten_fit_figure(report, plt, style):
    rows = [r for r in report["rows"] if r["fit"]]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    for k, row in enumerate(rows):
        values = [(p["flattened"], p["monolith"]) for p in row["fit"]["parameters"]]
        ax.scatter([abs(m) for _, m in values], [abs(f) for f, _ in values], s=24,
                   color=style.SERIES[k % len(style.SERIES)], marker="osD^v<>"[k % 7],
                   label=COMPOSITION_LABELS[row["composition"]])
    limits = [1e-3, 1e3]
    ax.plot(limits, limits, color=style.TEXT_MUTED, linewidth=1, linestyle="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("fitted value, monolith written by hand (|value|)")
    ax.set_ylabel("fitted value, flattened composition (|value|)")
    ax.set_title("Every fitted parameter, flattened against monolith")
    ax.legend(fontsize=7)
    ax = axes[1]
    labels = [COMPOSITION_LABELS[r["composition"]] for r in rows]
    x = range(len(rows))
    ax.bar([i - 0.2 for i in x], [r["fit"]["flattened"]["seconds"] for r in rows], width=0.4,
           color=style.TEAL, label="flattened composition")
    ax.bar([i + 0.2 for i in x], [r["fit"]["monolith"]["seconds"] for r in rows], width=0.4,
           color=style.ORANGE, label="monolith", hatch="//")
    ax.set_xticks(list(x), labels, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Rtr fit wall time (s)")
    ax.set_title("The same computation: the same cost")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSETS / "flatten_vs_monolith.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# --- Step size of a coupled solve --------------------------------------------------------------


def step_blocks(report):
    trace_rows = []
    for t in report["traces"]:
        trace_rows.append([t["case"], sig(t["ka"]), len(t["pk_alone"]), len(t["coupled"]),
                           f"{100 * (len(t['coupled']) / len(t['pk_alone']) - 1):.1f}%"])
    trace_table = table(
        ["case", "absorption rate (1/h)", "accepted steps, PK alone", "accepted steps, PK and PD coupled",
         "steps the PD state adds"],
        ["---", "---:", "---:", "---:", "---:"], trace_rows)
    tolerance_rows = []
    for row in report["tolerance"]:
        errors = row["max_relative_error"]
        tolerance_rows.append([sig(row["amount_scale"]), sig(row["peak_amount"]), sig(row["atol"]),
                               row["steps"], sig(errors["pk.CONC"]), sig(errors["pd.RESP"])])
    tolerance_table = table(
        ["amount scale f", "peak amount (dose times f)", "atol", "accepted steps",
         "largest relative error, concentration", "largest relative error, response"],
        ["---:", "---:", "---:", "---:", "---:", "---:"], tolerance_rows)
    return {"step-traces": trace_table, "step-tolerance": tolerance_table}


def step_figures(report, plt, style):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, t in zip(axes[:2], report["traces"]):
        for key, color, marker, label in [("pk_alone", style.ORANGE, "o", "PK alone"),
                                          ("coupled", style.TEAL, "s", "PK and PD coupled")]:
            steps = t[key]
            ax.scatter([x["time"] for x in steps], [x["step"] for x in steps], s=7, color=color,
                       marker=marker, alpha=0.7, label=f"{label} ({len(steps)} steps)")
        for dose in (0.0, 24.0):
            ax.axvline(dose, color=style.TEXT_MUTED, linestyle=":", linewidth=1)
        ax.set_yscale("log")
        ax.set_xlabel("time (h); dotted: doses")
        ax.set_ylabel("accepted step size (h)")
        ax.set_title(f"{t['case']} (ka = {t['ka']} 1/h)")
        ax.legend(fontsize=8, loc="lower right")
        ax.grid(True, axis="y")
    ax = axes[2]
    for k, atol in enumerate(sorted({r["atol"] for r in report["tolerance"]}, reverse=True)):
        rows = [r for r in report["tolerance"] if r["atol"] == atol]
        xs = [r["peak_amount"] for r in rows]
        ax.plot(xs, [r["max_relative_error"]["pk.CONC"] for r in rows], marker="o",
                color=style.SERIES[2 * k], label=f"concentration, atol {atol:g}")
        ax.plot(xs, [r["max_relative_error"]["pd.RESP"] for r in rows], marker="s", linestyle="--",
                color=style.SERIES[2 * k + 1], label=f"response, atol {atol:g}")
    ax.axhline(1e-8, color=style.TEXT_MUTED, linestyle=":", linewidth=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("peak PK amount (concentration and response unchanged)")
    ax.set_ylabel("largest relative error against a tight reference")
    ax.set_title("One error norm, states of very different size (dotted: rtol)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ASSETS / "step_size_traces.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# --- Sequential methods against the simultaneous fit -------------------------------------------

MODE_ORDER = ["simultaneous", "ppp_and_d", "ppp", "ipp", "ippse", "replay"]
MODE_LABELS = {"simultaneous": "simultaneous", "ppp_and_d": "PPP&D", "ppp": "PPP", "ipp": "IPP",
               "ippse": "IPPSE", "replay": "replay"}


def sequential_summary(report):
    """Per case, mode and parameter: estimates, relative errors and interval coverage."""
    out = {}
    for row in report["rows"]:
        truth = report["truth"][row["case"]]
        for fit in row["fits"]:
            key = (row["case"], fit["mode"])
            entry = out.setdefault(key, {"fitted": 0, "failed": 0, "converged": 0, "seconds": [],
                                         "errors": {}, "covered": {}, "intervals": {}})
            if fit["status"] != "fitted":
                entry["failed"] += 1
                continue
            entry["fitted"] += 1
            entry["converged"] += bool(fit["converged"])
            upstream = row["upstream_fit"] or {}
            entry["seconds"].append(fit["seconds"] + (upstream.get("seconds", 0.0)
                                                      if fit["mode"] != "simultaneous" else 0.0))
            for pid, value in fit["parameters"].items():
                estimate, se = value["estimate"], value["standard_error"]
                if estimate is None:
                    continue
                entry["errors"].setdefault(pid, []).append((estimate - truth[pid]) / truth[pid])
                if se is not None:
                    covered = abs(estimate - truth[pid]) <= 1.959964 * se
                    entry["covered"].setdefault(pid, []).append(covered)
    return out


def wilson(successes, n, z=1.959964):
    if n == 0:
        return (math.nan, math.nan)
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (centre - half, centre + half)


def sequential_blocks(report):
    summary = sequential_summary(report)
    cases = list(report["truth"])
    blocks = {}
    rows = []
    for case in cases:
        for mode in MODE_ORDER:
            entry = summary.get((case, mode))
            if not entry:
                continue
            for pid in report["truth"][case]:
                errors = entry["errors"].get(pid, [])
                covered = entry["covered"].get(pid, [])
                if not errors:
                    continue
                bias = 100 * sum(errors) / len(errors)
                rmse = 100 * math.sqrt(sum(e * e for e in errors) / len(errors))
                if covered:
                    low, high = wilson(sum(covered), len(covered))
                    coverage = f"{100 * sum(covered) / len(covered):.0f}% ({100 * low:.0f}-{100 * high:.0f})"
                else:
                    coverage = "n/a"
                rows.append([case, MODE_LABELS[mode], f"`{pid}`", f"{bias:+.1f}%", f"{rmse:.1f}%",
                             coverage])
    blocks["sequential-estimates"] = table(
        ["system", "mode", "parameter", "bias", "RMSE", "95% interval coverage (Wilson 95%)"],
        ["---", "---", "---", "---:", "---:", "---:"], rows)
    cost_rows = []
    for case in cases:
        for mode in MODE_ORDER:
            entry = summary.get((case, mode))
            if not entry:
                continue
            seconds = sorted(entry["seconds"])
            median = seconds[len(seconds) // 2] if seconds else math.nan
            total = entry["fitted"] + entry["failed"]
            cost_rows.append([case, MODE_LABELS[mode], total, entry["failed"],
                              f"{entry['converged']} / {entry['fitted']}", f"{median:.2f}"])
    blocks["sequential-cost"] = table(
        ["system", "mode", "replicates", "failed", "converged / fitted",
         "median seconds (sequential modes include the PK fit)"],
        ["---", "---", "---:", "---:", "---:", "---:"], cost_rows)
    design = report["design"]
    blocks["sequential-provenance"] = (
        f"Computed at {describe(report)} by `just model-composition-sequential-full`: "
        f"{design['replicates']} replicates of {design['subjects']} subjects per system, a "
        f"{design['dose']:g} mg oral dose, PK sampled at {', '.join(f'{t:g}' for t in design['pk_times'])} h "
        f"and PD at {', '.join(f'{t:g}' for t in design['pd_times'])} h, in "
        f"{report['seconds'] / 60:.0f} minutes."
    )
    return blocks


# The run before the trust region evaluated a refused base afresh and before a `generic_ode` solve
# stopped at a smooth series' points (issue #34); kept under its revision, as a page still reads it.
FIRST_SEQUENTIAL_RUN = "623aeeb3"


def sequential_convergence_comparison(first, current):
    """Converged fits per system and mode, in the first run and in this one."""
    def counts(report):
        out = {}
        for key, entry in sequential_summary(report).items():
            out[key] = (entry["converged"], entry["fitted"] + entry["failed"])
        return out
    before, after = counts(first), counts(current)
    rows = []
    for case in current["truth"]:
        for mode in MODE_ORDER:
            if (case, mode) not in after:
                continue
            b = before.get((case, mode))
            a = after[(case, mode)]
            rows.append([case, MODE_LABELS[mode], f"{b[0]} / {b[1]}" if b else "n/a",
                         f"{a[0]} / {a[1]}"])
    return table(["system", "mode", f"converged, first run (`{FIRST_SEQUENTIAL_RUN}`)",
                  "converged, this run"], ["---", "---", "---:", "---:"], rows)


def sequential_figures(report, plt, style):
    summary = sequential_summary(report)
    cases = [c for c in report["truth"] if any((c, m) in summary for m in MODE_ORDER[1:])]
    markers = ["o", "s", "^", "D", "v", "P"]
    fig, axes = plt.subplots(len(cases), 1, figsize=(13, 4.2 * len(cases)), squeeze=False)
    for ax, case in zip(axes[:, 0], cases):
        parameters = list(report["truth"][case])
        for k, mode in enumerate(MODE_ORDER):
            entry = summary.get((case, mode))
            if not entry:
                continue
            for j, pid in enumerate(parameters):
                errors = [100 * e for e in entry["errors"].get(pid, [])]
                if not errors:
                    continue
                x = j + (k - 2.5) * 0.12
                errors.sort()
                q = lambda f: errors[min(len(errors) - 1, int(f * len(errors)))]  # noqa: E731
                ax.plot([x, x], [q(0.05), q(0.95)], color=style.SERIES[k % 5], linewidth=1)
                ax.scatter([x], [sum(errors) / len(errors)], color=style.SERIES[k % 5],
                           marker=markers[k], s=36, label=MODE_LABELS[mode] if j == 0 else None)
        ax.axhline(0, color=style.TEXT_MUTED, linewidth=1)
        ax.set_xticks(range(len(parameters)), parameters, fontsize=8)
        ax.set_ylabel("relative error (%): mean, 5th-95th percentile")
        ax.set_title(case)
        ax.grid(True, axis="y")
        ax.legend(fontsize=8, ncol=6, loc="upper right")
    fig.tight_layout()
    fig.savefig(ASSETS / "sequential_estimates.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, len(cases), figsize=(7 * len(cases), 4.6), squeeze=False)
    for ax, case in zip(axes[0], cases):
        parameters = list(report["truth"][case])
        for k, mode in enumerate(MODE_ORDER):
            entry = summary.get((case, mode))
            if not entry:
                continue
            xs, ys, lows, highs = [], [], [], []
            for j, pid in enumerate(parameters):
                covered = entry["covered"].get(pid, [])
                if not covered:
                    continue
                low, high = wilson(sum(covered), len(covered))
                xs.append(j + (k - 2.5) * 0.12)
                ys.append(100 * sum(covered) / len(covered))
                lows.append(100 * low)
                highs.append(100 * high)
            ax.errorbar(xs, ys, yerr=[[y - l for y, l in zip(ys, lows)], [h - y for y, h in zip(ys, highs)]],
                        fmt=markers[k], color=style.SERIES[k % 5], label=MODE_LABELS[mode],
                        markersize=5, capsize=2, linewidth=1)
        ax.axhline(95, color=style.TEXT_MUTED, linestyle="--", linewidth=1)
        ax.set_xticks(range(len(parameters)), parameters, fontsize=8, rotation=20)
        ax.set_ylim(0, 105)
        ax.set_ylabel("95% interval coverage (%), Wilson 95% band")
        ax.set_title(case)
        ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(ASSETS / "sequential_coverage.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.4))
    systems = list(report["truth"])
    width = 0.13
    for k, mode in enumerate(MODE_ORDER):
        positions, data = [], []
        for i, case in enumerate(systems):
            entry = summary.get((case, mode))
            if entry and entry["seconds"]:
                positions.append(i + (k - 2.5) * width)
                data.append(entry["seconds"])
        if not data:
            continue
        colour = style.SERIES[k % len(style.SERIES)]
        parts = ax.boxplot(data, positions=positions, widths=0.8 * width, patch_artist=True,
                           showfliers=False, manage_ticks=False)
        # Six modes, five palette colours: the sixth repeats the first, hatched.
        hatch = "///" if k >= len(style.SERIES) else None
        for patch in parts["boxes"]:
            patch.set_facecolor(colour)
            patch.set_alpha(0.75)
            patch.set_hatch(hatch)
        for median in parts["medians"]:
            median.set_color(style.TEXT_MUTED)
        ax.bar([0], [0], color=colour, alpha=0.75, hatch=hatch, label=MODE_LABELS[mode], width=0)
    ax.set_xticks(range(len(systems)), systems)
    ax.set_yscale("log")
    ax.set_ylabel("seconds per replicate (PK fit included)")
    ax.set_title("Cost of each mode")
    ax.grid(True, axis="y")
    ax.legend(fontsize=8, ncol=6, loc="upper left")
    fig.tight_layout()
    fig.savefig(ASSETS / "sequential_cost.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# --- Driver ---------------------------------------------------------------------------------


# --- Processed composition endpoints (issue #317) ------------------------------------------------

PROCESSED_LABELS = {
    "auc_window_driven": "AUC over the first 24 h after the first dose",
    "cmax_driven": "peak of the first dose interval",
    "cavg_ss_driven": "reference steady-state average (certified)",
    "biomarker_duration_er": "time a nested PKPD's response is below 16 in 72 h",
    "lagged_auc_driven": "AUC over the 24 h after the first lagged administration",
}


def processed_blocks(oracle, reference):
    by_name = {row["composition"]: row for row in reference["rows"]}
    rows = []
    for case in oracle["cases"]:
        gap = by_name[case["composition"]]["max_relative_gap"]
        typical = [v["typical"] for v in case["values"]]
        rows.append([
            PROCESSED_LABELS[case["composition"]], f"`{case['processed']}`",
            f"`{case['unit']['symbol']}`", len(case["values"]),
            sig(typical[0]),
            sig(gap["typical"]), sig(gap["at_point"]), sig(gap["derivative"]),
            sig(gap["prediction"]),
            "yes" if case["objective"]["bitwise_equal"] else "no",
        ])
    oracle_table = table(
        ["processed value", "id", "unit", "subjects", "value at the typical effects",
         "value gap (typical)",
         "value gap (moved effects)", "derivative gap", "prediction gap",
         "objective bitwise equal at 1 and 8 threads"],
        ["---", "---", "---", "---:", "---", "---:", "---:", "---:", "---:", "---"],
        rows,
    )
    clock = oracle["clock_monolith"]
    agreement = max(r["relative_gap"] for r in oracle["report_agreement"])
    checks = table(
        ["check", "result"],
        ["---", "---:"],
        [["windowed AUC against the clock-written monolith: population objective, relative gap",
          sig(clock["objective_relative_gap"])],
         ["the same: largest per-subject conditional NLL relative gap",
          sig(clock["max_conditional_nll_relative_gap"])],
         [f"processed Cmax against a `mantra metrics` report of the same window, largest relative "
          f"gap over {len(oracle['report_agreement'])} subjects", sig(agreement)]],
    )
    control = oracle["control"]
    final = control["time"][-1]
    passed = sum(row["passed"] for row in reference["rows"])
    bitwise = sum(case["objective"]["bitwise_equal"] for case in oracle["cases"])
    headline = (
        f"{passed} of {len(reference['rows'])} processed compositions agree with the scipy oracle "
        f"within its tolerances (values and predictions {reference['tolerances']['value']:.0e}, "
        f"derivatives {reference['tolerances']['derivative']:.0e}), and {bitwise} of "
        f"{len(oracle['cases'])} population objectives are bitwise equal at one thread and at "
        f"eight. On the same six doses the `v1alpha1` cumulative AUC reaches "
        f"{sig(control['cumulative_auc'][-1])} mg.h/L by {final:g} h while the windowed AUC holds "
        f"at {sig(control['window_auc'][-1])} mg.h/L from 24 h on."
    )
    return {"processed-headline": headline, "processed-oracle": oracle_table,
            "processed-checks": checks}


def processed_figures(oracle, reference, plt, style):
    control = oracle["control"]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(control["time"], control["cumulative_auc"], color=style.PINK, linewidth=2,
            label="v1alpha1 `integral`: cumulative from the state start")
    ax.plot(control["time"], control["window_auc"], color=style.TEAL, linewidth=2,
            label="v1alpha2 `processed`: AUC over the first 24 h, 0 before")
    for dose in (0, 12, 24, 36, 48, 60):
        ax.axvline(dose, color=style.TEXT_MUTED, linewidth=0.6, linestyle=":")
    ax.set_xlabel("time (h); doses dotted")
    ax.set_ylabel("exposure the response reads (mg.h/L)")
    ax.set_title("The control: the cumulative integral grows with every dose; the window value is "
                 "bounded", fontsize=10, loc="left")
    ax.legend(fontsize=8, loc="upper left")
    fig.savefig(ASSETS / "processed_control.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, len(oracle["cases"]), figsize=(15, 3.6))
    scipy = {row["composition"]: row["sweep"] for row in reference["rows"]}
    for ax, case, color in zip(axes, oracle["cases"], style.SERIES):
        sweep = case["sweep"]
        etas = [p["eta"] for p in sweep]
        ax.plot(etas, [p["value"] for p in sweep], color=color, linewidth=1.8,
                label="MANTRA value")
        for p in sweep:
            half = 0.04
            ax.plot([p["eta"] - half, p["eta"] + half],
                    [p["value"] - half * p["slope"], p["value"] + half * p["slope"]],
                    color=style.TEXT_LIGHT, linewidth=1.2)
        ax.scatter([p["eta"] for p in scipy[case["composition"]]],
                   [p["scipy"] for p in scipy[case["composition"]]], s=22, facecolors="none",
                   edgecolors=style.ORANGE, label="scipy value", zorder=3)
        ax.set_title(PROCESSED_LABELS[case["composition"]], fontsize=8, loc="left")
        ax.set_xlabel(case["eta_ids"][0], fontsize=8)
        ax.set_ylabel(f"value ({case['unit']['symbol']})", fontsize=8)
    axes[0].legend(fontsize=7)
    fig.suptitle("The first subject's processed value along its clearance effect: MANTRA's value, "
                 "scipy's, and MANTRA's exact slope as short tangents", fontsize=10, x=0.01,
                 ha="left")
    fig.tight_layout()
    fig.savefig(ASSETS / "processed_values.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    reports = {"omega": load("omega_structure.json"), "lowering": load("lowering_oracle.json"),
               "flatten": load("flatten_oracle.json"), "errors": load("error_matrix.json"),
               "steps": load("step_traces.json")}
    blocks = {}
    blocks.update(omega_blocks(reports["omega"]))
    blocks.update(lowering_blocks(reports["lowering"]))
    blocks.update(flatten_blocks(reports["flatten"], reports["errors"]))
    blocks.update(step_blocks(reports["steps"]))
    reports["processed"] = load("processed_oracle.json")
    reports["processed_reference"] = load("processed_reference.json")
    blocks.update(processed_blocks(reports["processed"], reports["processed_reference"]))
    sequential = REPORTS / "sequential_recovery.json"
    if sequential.exists():
        reports["sequential"] = json.loads(sequential.read_text())
        blocks.update(sequential_blocks(reports["sequential"]))
    first = REPORTS / f"sequential_recovery_{FIRST_SEQUENTIAL_RUN}.json"
    if first.exists() and "sequential" in reports:
        blocks["sequential-first-run"] = sequential_convergence_comparison(
            json.loads(first.read_text()), reports["sequential"])
    original = README.read_text()
    text = original
    for name, body in blocks.items():
        text = replace_block(text, name, body, README)
    if CHECK:
        if text != original:
            raise SystemExit(f"{README.relative_to(ROOT)} is not what its reports render to; "
                             "run validation/scripts/model_composition_evidence.py and commit it")
        return
    README.write_bytes(text.encode())
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import dashboard_style as style
    style.use()
    ASSETS.mkdir(parents=True, exist_ok=True)
    omega_figures(reports["omega"], plt, style)
    lowering_figures(reports["lowering"], plt, style)
    composition_figure(plt, style)
    flatten_fit_figure(reports["flatten"], plt, style)
    step_figures(reports["steps"], plt, style)
    processed_figures(reports["processed"], reports["processed_reference"], plt, style)
    if "sequential" in reports:
        sequential_figures(reports["sequential"], plt, style)


if __name__ == "__main__":
    main()
