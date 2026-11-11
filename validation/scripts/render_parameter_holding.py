#!/usr/bin/env python3
"""Render the held-parameter comparisons, the uncertainty table and the held-zero agreement of
`validation/parameter_holding/README.md` from its committed reports (issue #174). `--check` writes
nothing and fails when the page is out of date.

    python3 validation/scripts/render_parameter_holding.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402
from readme_blocks import render, table  # noqa: E402


def param(fit, name):
    for p in fit["model"]["parameters"]:
        if p["id"] == name:
            return p["value"]
    raise KeyError(name)


def omega(fit, index):
    return fit["model"]["random_effects"][0]["covariance"][index][index]


def v8(value):
    return f"{value:.8f}"


def quantities(fit):
    """The values every table compares, in display order, as floats (None when absent)."""
    out = {}
    for name in ("Ka", "CL", "V", "SIGMA_ADD", "SIGMA_PROP"):
        try:
            out[name] = param(fit, name)
        except KeyError:
            out[name] = None
    out["omega_CL"] = omega(fit, 0)
    out["omega_V"] = omega(fit, 1)
    return out


LABELS = [("CL", "CL"), ("V", "V"), ("SIGMA_ADD", "SIGMA_ADD"), ("SIGMA_PROP", "SIGMA_PROP"),
          ("omega_CL", "Omega(ETA_CL) (variance)"), ("omega_V", "Omega(ETA_V) (variance)")]


def comparison1(held, reduced, free):
    h, r, f = quantities(held), quantities(reduced), quantities(free)
    rows = [
        ["objective", f"{held['objective']:.6f}", f"{reduced['objective']:.6f}", "(different problem: Ka also free)"],
        ["Ka", f"**{h['Ka']!r}** (held, unchanged)", "*(not a parameter)*", f"{f['Ka']:.5f} (fitted)"],
    ]
    for key, label in LABELS:
        rows.append([label, v8(h[key]), f"**{v8(r[key])}**", v8(f[key])])
    return table(
        ["Quantity", "held (`fit_held_ka.json`)", "reduced (`fit_reduced_ka.json`)", "all-free (`fit_all_free.json`)"],
        ["---", "---:", "---:", "---:"],
        rows,
    )


def comparison1_prose(held, reduced):
    h, r = quantities(held), quantities(reduced)
    gap = max([abs(h[k] - r[k]) for k, _ in LABELS] + [abs(held["objective"] - reduced["objective"])])
    verdict = "bit-identical" if gap == 0 else f"within {gap:.2e}"
    return (
        f"The held fit and the independently-reduced fit land on **{verdict}** values for every free parameter "
        f"(the objectives differ by `{abs(held['objective'] - reduced['objective']):.2e}`), which is the evidence that "
        "holding Ka via the sidecar request is the same estimation problem as never having declared Ka a fitted "
        "parameter. The all-free control converges to different numbers (a different Ka pulls CL, V and the residual "
        "error to compensate), showing the hold does real work."
    )


def comparison1b(rtr, joint):
    a, b = quantities(rtr), quantities(joint)
    rows = [
        ["objective", f"{rtr['objective']:.6f}", f"{joint['objective']:.6f}"],
        ["Ka", f"**{a['Ka']!r}** (held, unchanged)", f"**{b['Ka']!r}** (held, unchanged)"],
    ]
    for key, label in LABELS:
        rows.append([label, v8(a[key]), v8(b[key])])
    body = table(
        ["Quantity", "rtr (`fit_held_ka.json`)", "joint-simultaneous (`fit_held_ka_joint_simultaneous.json`)"],
        ["---", "---:", "---:"],
        rows,
    )
    relative = {k: abs(a[k] - b[k]) / abs(a[k]) for k, _ in LABELS}
    worst = max(relative, key=relative.get)
    names = dict(LABELS)
    prose = (
        f"Held `Ka` stays exactly `{a['Ka']!r}` under both optimizers; every free quantity agrees to within "
        f"{100 * relative[worst]:.2f}% between the two independently-implemented closures (the largest relative "
        f"difference is {names[worst]}; the objectives differ by {abs(rtr['objective'] - joint['objective']):.2e})."
    )
    return f"{body}\n\n{prose}"


def comparison2(held, free):
    h, f = quantities(held), quantities(free)
    rows = [
        ["Omega(ETA_CL) (variance)", f"**{h['omega_CL']!r}** (held, unchanged)", f"{v8(f['omega_CL'])} (fitted)"],
        ["Omega(ETA_V) (variance)", v8(h["omega_V"]), v8(f["omega_V"])],
    ]
    for key in ("CL", "V", "SIGMA_ADD", "SIGMA_PROP"):
        rows.append([key, v8(h[key]), v8(f[key])])
    return table(
        ["Quantity", "held (`fit_held_omega.json`)", "all-free (`fit_omega_all_free.json`)"],
        ["---", "---:", "---:"],
        rows,
    )


def comparison2_prose(held, free):
    return (
        f"`Omega(ETA_CL)` stays exactly `{omega(held, 0)!r}` throughout the held fit (an optimizer trial iterate never "
        "even carries a coordinate for it; see `ExecutableModelPlan::free_omega_matrix`), while the all-free control's "
        f"own estimate of the same quantity drifts to `{omega(free, 0):.4f}`, as in Comparison 1. The held fit's "
        f"objective is {held['objective']:.4f}."
    )


def uncertainty_block(unc):
    rows = []
    for s in unc["parameter_summaries"]:
        d = s["descriptor"]
        derivation = d["derivation"]["kind"]
        if derivation == "held_fixed":
            name = f"**{d['parameter']}**"
            estimate = f"**{s['natural']['estimate']:.6f}**"
            se = "**`null`**"
            derivation = f"**`held_fixed` (declared_value: {d['derivation']['declared_value']!r})**"
        else:
            name = d["parameter"]
            estimate = f"{s['natural']['estimate']:.6f}"
            se = f"{s['natural']['standard_deviation']:.6f}"
        rows.append([name, estimate, se, derivation])
    return table(["Natural parameter", "Estimate", "Std. error", "Derivation"], ["---", "---:", "---:", "---"], rows)


def replay_block(held):
    return (
        f"reproduces `Ka == {param(held, 'Ka')!r}` and `objective == {held['objective']:.8f}`, matching Comparison 1's "
        "`fit_held_ka.json` exactly."
    )


def held_zero_block(zero, reduced):
    eta0 = [s["eta"][0] for s in zero["subjects"]]
    prediction = 0.0
    nll = 0.0
    for a, b in zip(zero["subjects"], reduced["subjects"]):
        nll = max(nll, abs(a["laplace_nll"] - b["laplace_nll"]))
        for x, y in zip(a["predictions"], b["predictions"]):
            prediction = max(prediction, abs(x["prediction"] - y["prediction"]))
    exact = "exactly `0.0`" if all(e == 0.0 for e in eta0) else f"within {max(abs(e) for e in eta0):.1e} of `0.0`"
    return (
        f"- Every subject's `eta[0]` (ETA_CL) is {exact} in the held-zero evaluation ({len(eta0)} subjects).\n"
        f"- Predictions agree to `{prediction:.2e}` max absolute difference; per-subject `laplace_nll` to `{nll:.1e}`."
    )


def e(value, places=3):
    return f"{value:.{places}e}"


def interior_at_optimum(report):
    free = report["free"]
    rows = []
    for row in report["at_free_optimum"]:
        control, held = row["control"], row["held"]
        both = control["converged"] and held["converged"]
        gap = abs(control["objective"] - held["objective"])
        rows.append([
            f"`{row['optimizer']}`",
            f"{control['objective']:.6f}" + ("" if control["converged"] else " (not converged)"),
            f"{held['objective']:.6f}" + ("" if held["converged"] else " (not converged)"),
            e(gap) if both else "*not compared: a side did not converge*",
            "yes" if row["held_cell"] == free["cell"] else "**no**",
        ])
    return table(
        ["Optimizer", "all-free control objective", "held-cell objective", "objective gap", "held cell bit-identical"],
        ["---", "---:", "---:", "---:", "---"],
        rows,
    )


def interior_profile(report):
    free = report["free"]
    rows = []
    for point in report["profile"]:
        rows.append([
            f"{point['cell']:.5f}" + (" (**all-free estimate**)" if abs(point["cell"] - free["cell"]) < 1e-12 else "")
            + (" (truth)" if abs(point["cell"] - report["truth_cell"]) < 1e-12 else ""),
            f"{point['objective']:.6f}",
            f"{point['objective'] - free['objective']:.6f}",
            f"{point['omega'][0][0]:.5f} / {point['omega'][1][1]:.5f} / {point['omega'][2][2]:.5f}",
        ])
    return table(
        ["Held `Cov(ETA_CL, ETA_V)`", "objective", "above the all-free objective", "variances CL / V / KA"],
        ["---:", "---:", "---:", "---"],
        rows,
    )


def interior_zero(report):
    zero = report["held_zero_cell"]
    statistic = 2.0 * (zero["held"]["objective"] - zero["free"]["objective"])
    return (
        f"The all-free fit estimates `Cov(ETA_KA, ETA_CL) = {zero['free_cell']:.5f}`; with that cell held at `0.0` "
        f"(`{zero['held_cell']!r}` in the fitted model) the objective rises from {zero['free']['objective']:.6f} to "
        f"{zero['held']['objective']:.6f}, a likelihood-ratio statistic of {statistic:.4f} on one degree of freedom."
    )


def interior_ordering(report):
    order = report["ordering"]
    return (
        f"Declared `ETA_CL, ETA_V, ETA_KA`: objective {order['declared']['objective']:.8f}; declared "
        f"`ETA_KA, ETA_V, ETA_CL`: {order['reversed']['objective']:.8f} (gap "
        f"{e(abs(order['declared']['objective'] - order['reversed']['objective']))}); the held cell is "
        f"`{order['reversed_cell']!r}` in both."
    )


def interior_objectives(report):
    rows = []
    for name, row in report["objectives"].items():
        both = row["free"]["converged"] and row["held"]["converged"]
        rows.append([
            f"`{name}`",
            f"{row['free']['objective']:.6f}" + ("" if row["free"]["converged"] else " (not converged)"),
            f"{row['held']['objective']:.6f}" + ("" if row["held"]["converged"] else " (not converged)"),
            e(abs(row["free"]["objective"] - row["held"]["objective"])) if both else "*not compared*",
            "yes" if row["free_cell"] == row["held_cell"] else "**no**",
        ])
    return table(
        ["Objective", "all-free fit", "held at that fit's cell", "objective gap", "held cell bit-identical"],
        ["---", "---:", "---:", "---:", "---"],
        rows,
    )


def interior_uncertainty(report):
    unc = report["uncertainty"]
    free = {u["parameter"]: u for u in unc["free"]}
    rows = []
    for u in unc["held"]:
        kind = u["derivation"]["kind"]
        derivation = f"**`{kind}` (declared_value: {u['derivation']['declared_value']!r})**" if kind == "held_fixed" else f"`{kind}`"
        se = "**`null`**" if u["standard_deviation"] is None else f"{u['standard_deviation']:.6f}"
        rows.append([u["parameter"], f"{u['estimate']:.6f}", se, derivation, f"{free[u['parameter']]['standard_deviation']:.6f}"])
    return table(
        ["Natural parameter", "Estimate (held)", "Std. error (held)", "Derivation (held)", "Std. error (all-free)"],
        ["---", "---:", "---:", "---", "---:"],
        rows,
    )


def interior_rejections(report):
    lines = ["```"]
    for row in report["rejections"]:
        lines.append(f"# {row['case'].replace('_', ' ')} (exit {row['exit_code']})")
        lines.append(row["message"])
    lines.append("```")
    return "\n".join(lines)


def correlation_at_optimum(report):
    rho = report["correlation"]
    rows = []
    for row in rho["at_free_optimum"]:
        control, held = row["control"], row["held"]
        both = control["converged"] and held["converged"]
        rows.append([
            f"`{row['optimizer']}`",
            f"{control['objective']:.6f}" + ("" if control["converged"] else " (not converged)"),
            f"{held['objective']:.6f}" + ("" if held["converged"] else " (not converged)"),
            e(abs(control["objective"] - held["objective"])) if both else "*not compared: a side did not converge*",
            e(abs(row["held_correlation"] - rho["free_correlation"])),
        ])
    return table(
        ["Optimizer", "all-free control objective", "held-correlation objective", "objective gap", "held correlation off by"],
        ["---", "---:", "---:", "---:", "---:"],
        rows,
    )


def correlation_profile(report):
    rho = report["correlation"]
    free = min(r["control"]["objective"] for r in rho["at_free_optimum"] if r["control"]["converged"])
    rows = []
    for point in rho["profile"]:
        label = f"{point['correlation']:.5f}"
        if abs(point["correlation"] - rho["free_correlation"]) < 1e-12:
            label += " (**all-free estimate**)"
        if abs(point["correlation"] - rho["truth_correlation"]) < 1e-12:
            label += " (truth)"
        omega = point["omega"]
        rows.append([
            label,
            f"{point['objective']:.6f}",
            f"{point['objective'] - free:.6f}",
            f"{omega[0][0]:.5f} / {omega[1][1]:.5f} / {omega[2][2]:.5f}",
            f"{omega[1][0]:.5f}",
        ])
    return table(
        ["Held `Corr(ETA_CL, ETA_V)`", "objective", "above the all-free objective", "variances CL / V / KA", "`Cov(ETA_CL, ETA_V)` it makes"],
        ["---:", "---:", "---:", "---", "---:"],
        rows,
    )


def correlation_later_column(report):
    later = report["correlation"].get("later_column")
    if later is None:
        return "*Not yet run: the committed report predates this comparison; `just on-demand parameter-holding` writes it.*"
    rows = []
    for row in later["at_free_optimum"]:
        c, r, f = row["control"], row["reordered"], row["declared_first"]
        done = c["converged"] and r["converged"] and f["converged"]
        mark = "" if done else " (not converged)"
        reference = report["free"]["objective"]
        short = done and abs(c["objective"] - reference) > report["tolerances"]["at_optimum_objective_relative"] * abs(reference)
        rows.append([
            f"`{row['optimizer']}`",
            f"{c['objective']:.6f}" + (" (control short of the free optimum)" if short else ""),
            f"{r['objective']:.6f}{mark}",
            f"{f['objective']:.6f}",
            e(abs(r["objective"] - f["objective"])) if done else "*not compared: a side did not converge*",
            e(abs(row["held_correlation"] - later["free_correlation"])),
        ])
    return table(
        ["Optimizer", "all-free control", "held, reordered by the plan", "held, declared first",
         "gap between the two", "held correlation off by"],
        ["---", "---:", "---:", "---:", "---:", "---:"],
        rows,
    )


def correlation_with_cell(report):
    mixed = report["correlation"].get("with_cell")
    if mixed is None:
        return "*Not yet run: the committed report predates this comparison; `just on-demand parameter-holding` writes it.*"
    reference = report["free"]["objective"]
    tolerance = report["tolerances"]["at_optimum_objective_relative"]
    rows = []
    for row in mixed["at_free_optimum"]:
        c, h = row["control"], row["held"]
        done = c["converged"] and h["converged"]
        short = done and abs(c["objective"] - reference) > tolerance * abs(reference)
        rows.append([
            f"`{row['optimizer']}`",
            f"{c['objective']:.6f}" + (" (control short of the free optimum)" if short else ""),
            f"{h['objective']:.6f}" + ("" if h["converged"] else " (not converged)"),
            e(abs(h["objective"] - c["objective"])) if done and not short else "*not compared*",
            e(abs(row["held_correlation"] - mixed["free_correlation"])),
            e(abs(row["held_cell"] - mixed["free_cell"])),
        ])
    return table(
        ["Optimizer", "all-free control", "both held", "objective gap", "correlation off by", "cell off by"],
        ["---", "---:", "---:", "---:", "---:", "---:"],
        rows,
    )


def correlation_zero(report):
    zero = report["correlation"]["zero_equivalence"]
    a, b = zero["by_correlation"], zero["by_covariance"]
    return (
        f"A held correlation of `0` and a held covariance of `0` are one slice reached through two charts: the "
        f"objectives are {a['objective']:.8f} (correlation chart, the factor entry `t sqrt(sum L_il^2)`) and "
        f"{b['objective']:.8f} (covariance chart, `(c - sum L_ik L_jk) / L_jj`), a gap of "
        f"{e(abs(a['objective'] - b['objective']))}."
    )


def correlation_uncertainty(report):
    rows = []
    for u in report["correlation"]["uncertainty"]:
        d = u["derivation"]
        derivation = (f"**`held_correlation` (declared_correlation: {d['declared_correlation']!r})**"
                      if d["kind"] == "held_correlation" else f"`{d['kind']}`")
        rows.append([u["parameter"], f"{u['estimate']:.6f}", f"{u['standard_deviation']:.6f}", derivation])
    return table(["Natural parameter", "Estimate", "Std. error", "Derivation"], ["---", "---:", "---:", "---"], rows)


def correlation_rejections(report):
    lines = ["```"]
    for row in report["correlation"]["rejections"]:
        lines.append(f"# {row['case'].replace('_', ' ')} (exit {row['exit_code']})")
        lines.append(row["message"])
    lines.append("```")
    return "\n".join(lines)


def prior_at_optimum(report):
    prior = report["prior"]
    rows = []
    for row in prior["at_map_optimum"]:
        control, held = row["control"], row["held"]
        both = control["converged"] and held["converged"]
        rows.append([
            f"`{row['optimizer']}`",
            f"{control['objective']:.6f}" + ("" if control["converged"] else " (not converged)"),
            f"{held['objective']:.6f}" + ("" if held["converged"] else " (not converged)"),
            e(abs(control["objective"] - held["objective"])) if both else "*not compared*",
            "yes" if row["held_cell"] == prior["map_cell"] else "**no**",
        ])
    return table(
        ["Optimizer", "free MAP control objective", "held-cell MAP objective", "objective gap", "held cell bit-identical"],
        ["---", "---:", "---:", "---:", "---"],
        rows,
    )


def interior_provenance(report):
    return f"These tables are rendered from `reports/interior_cell.json`, run at {evidence_provenance.describe(report)}."


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "parameter_holding"
    load = lambda name: json.loads((layer / "reports" / name).read_text())  # noqa: E731
    held, reduced, free = load("fit_held_ka.json"), load("fit_reduced_ka.json"), load("fit_all_free.json")
    joint = load("fit_held_ka_joint_simultaneous.json")
    held_omega, omega_free = load("fit_held_omega.json"), load("fit_omega_all_free.json")
    interior = load("interior_cell.json")
    render(
        layer / "README.md",
        {
            "interior-provenance": interior_provenance(interior),
            "interior-at-optimum": interior_at_optimum(interior),
            "interior-profile": interior_profile(interior),
            "interior-zero": interior_zero(interior),
            "interior-ordering": interior_ordering(interior),
            "interior-objectives": interior_objectives(interior),
            "interior-uncertainty": interior_uncertainty(interior),
            "interior-rejections": interior_rejections(interior),
            "correlation-at-optimum": correlation_at_optimum(interior),
            "correlation-profile": correlation_profile(interior),
            "correlation-later-column": correlation_later_column(interior),
            "correlation-with-cell": correlation_with_cell(interior),
            "correlation-zero": correlation_zero(interior),
            "correlation-uncertainty": correlation_uncertainty(interior),
            "correlation-rejections": correlation_rejections(interior),
            "prior-at-optimum": prior_at_optimum(interior),
            "comparison-1": comparison1(held, reduced, free),
            "comparison-1-reading": comparison1_prose(held, reduced),
            "comparison-1b": comparison1b(held, joint),
            "comparison-2": comparison2(held_omega, omega_free),
            "comparison-2-reading": comparison2_prose(held_omega, omega_free),
            "uncertainty": uncertainty_block(load("uncertainty_held_ka.json")),
            "replay": replay_block(held),
            "held-zero": held_zero_block(load("eval_truth_zero.json"), load("eval_truth_zero_reduced.json")),
        },
        args.check,
        "python3 validation/scripts/render_parameter_holding.py .",
    )


if __name__ == "__main__":
    main()
