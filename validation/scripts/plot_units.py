#!/usr/bin/env python3
"""Figures and README for the executable-units validation (issue #71).

`python3 validation/scripts/plot_units.py .` reads the reports `run_units_cases.py` wrote under
validation/units/reports/ and regenerates validation/units/assets/*.png and
validation/units/README.md, so the tables can never drift from the numbers.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
OUT = ROOT / "validation" / "units"
style.use()


def report(name):
    return json.loads((OUT / "reports" / f"{name}.json").read_text())


def figure_conversions(rows):
    commensurable = [r for r in rows if r["oracle_commensurable"]]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw={"width_ratios": [3, 2]})
    labels = [f"{r['from']} → {r['to']}" for r in commensurable]
    errors = [max(r["relative_error"], 1e-17) for r in commensurable]
    left.barh(range(len(errors)), errors, color=style.TEAL)
    left.set_yticks(range(len(errors)), labels, fontsize=7)
    left.set_xscale("log")
    left.axvline(1e-12, color=style.ORANGE, ls="--", lw=1)
    left.text(1.3e-12, len(errors) - 1, "tolerance 1e-12", color=style.ORANGE, fontsize=7, va="top")
    left.set_xlabel("relative difference, engine vs exact-rational oracle")
    left.set_title("Conversion factors agree to rounding")
    left.invert_yaxis()
    incommensurable = [r for r in rows if not r["oracle_commensurable"]]
    right.axis("off")
    right.set_title("Incommensurable pairs")
    cells = [[f"{r['from']} vs {r['to']}", "both reject" if r["agree"] else "DISAGREE"] for r in incommensurable]
    table = right.table(cellText=cells, colLabels=["pair", "engine / oracle"], loc="center", cellLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    for cell in table.get_celld().values():
        cell.set_facecolor(style.BG_CARD)
        cell.set_edgecolor(style.BORDER_CARD)
        cell.get_text().set_color(style.TEXT_LIGHT)
    fig.tight_layout()
    fig.savefig(OUT / "assets" / "conversion_agreement.png", dpi=150)
    plt.close(fig)


def figure_cases(cases):
    categories = ["control", "model", "boundary"]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for row, category in enumerate(categories):
        subset = [c for c in cases if c["category"] == category]
        ok = sum(c["passed"] for c in subset)
        ax.barh(row, ok, color=style.TEAL, label="as expected" if row == 0 else None)
        ax.barh(row, len(subset) - ok, left=ok, color=style.PINK, label="unexpected" if row == 0 else None)
        ax.text(len(subset) + 0.2, row, f"{ok}/{len(subset)}", va="center")
    ax.set_yticks(range(len(categories)), ["controls (accepted)", "model type-check (rejected)",
                                             "model/data boundary (rejected)"])
    ax.set_xlabel("cases")
    ax.set_title("Adversarial cases: accepted or rejected exactly as declared")
    ax.legend(loc="lower right")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(OUT / "assets" / "rejection_cases.png", dpi=150)
    plt.close(fig)


def figure_equivalence(eq):
    points = eq["points"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4))
    first = points[0]["subject"]
    subset = [p for p in points if p["subject"] == first]
    left.plot([p["time_h"] for p in subset], [p["concentration_mg_per_L"] for p in subset], "o-",
              color=style.TEAL, label="model in h / mg / L")
    left.plot([p["time_min"] / 60 for p in subset], [p["concentration_ng_per_mL"] / 1000 for p in subset],
              "x--", color=style.ORANGE, ms=9, label="model in min / ng/mL, converted back")
    left.set_xlabel("time (h)")
    left.set_ylabel("concentration (mg/L)")
    left.set_title(f"One model, two unit systems ({first})")
    left.legend()
    labels = ["converted\nprediction", "unconverted\nnumbers (control)"]
    values = [max(eq["max_relative_difference_after_conversion"], 1e-17),
              eq["unconverted_control"]["max_relative_error"]]
    right.bar(labels, values, color=[style.TEAL, style.PINK])
    right.set_yscale("log")
    right.set_ylabel("max relative error vs the hourly model")
    right.set_title("Conversion is exact; relabelling is not")
    for i, v in enumerate(values):
        right.text(i, v * 1.4, f"{v:.1e}", ha="center")
    fig.tight_layout()
    fig.savefig(OUT / "assets" / "equivalence.png", dpi=150)
    plt.close(fig)


def figure_fit(fit):
    rows = fit["parameters"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh([r["id"] for r in rows], [max(r["relative_difference"], 1e-17) for r in rows], color=style.PURPLE)
    ax.set_xscale("log")
    ax.set_xlabel("relative difference of the fitted optimum after conversion")
    ax.set_title("Default rtr optimum is invariant to the unit system")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(OUT / "assets" / "fit_invariance.png", dpi=150)
    plt.close(fig)


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def fmt(x, digits=3):
    return "—" if x is None else f"{x:.{digits}e}" if isinstance(x, float) else str(x)


README = """# Executable units (issue #71)

Units in a MANTRA model package and event document are an executable dimensional contract, not
provenance strings. Every unit is a UCUM code parsed by one engine (`mantra_types::units`, behind a
replaceable `UnitEngine`); the model compiler type-checks the expression graph, structural
components, `generic_ode` states and derivatives, dose-quantity sources and likelihood expressions;
the model/data boundary (`mantra-engine::unit_boundary`, called wherever a plan meets an event
document) compares what the model implies with what the events declare; data-binding conversion
factors, derived-metric scales and decision-variable/criterion units are checked against the units
they name; and the PharmPy transport certificate classifies every unit it carries. **A scale
mismatch is an error — no conversion is ever inserted for the author**, because the numerical
kernels run on raw scalars.

Regenerate with `just units` (part of `just validation`); the runner needs the release binary. Not
run in CI (there is none). The oracle here is written independently of the engine: exact rational
arithmetic over its own atom table.

## What the checker verifies

{cases_summary}

## Figures

![conversion agreement](assets/conversion_agreement.png)

![adversarial cases](assets/rejection_cases.png)

![equivalence](assets/equivalence.png)

![fit invariance](assets/fit_invariance.png)

## Conversion factors against an independent oracle

`mantra units FROM --to TO` (the engine the compiler uses) against an exact-rational table of the
same vocabulary. Factor `f` means `x [FROM] = f · x [TO]`.

{conversion_table}

MANTRA is stricter than UCUM where the science needs it: amount of substance is its own dimension
(UCUM treats `mol` as dimensionless), so `mg` vs `mmol` is incommensurable here; offset and log units
(`Cel`, `dB`, `[pH]`, `[arb'U]`) are rejected and arbitrary units are `{{au}}`.

## Adversarial cases

Each row states what must happen. A case accepted when it should be rejected, or rejected for another
reason than the one declared, is a failure; none is dropped. Fixtures are under `fixtures/cases/`.

{case_table}

## One model in two unit systems

The one-compartment oral model authored in `h / mg / L` and again in `min / ng/mL` (`L/h → mL/min`
= ×{clearance:.6g}, `L → mL` = ×1000, `1/h → 1/min` = ÷60, `mg/L → ng/mL` = ×1000; the constants are
hand-written in the runner, not read from the engine), simulated with no random effects and no noise.

- Maximum relative difference of the predictions after conversion: **{max_diff:.2e}**.
- Hourly model against minute events: **{a_rejected}**; minute model against hourly events: **{b_rejected}**.
- Control: relabelling the minute-recorded times as hours without converting the numbers is *accepted*
  (the labels agree) and is wrong by up to **{wrong_max:.0%}** (mean {wrong_mean:.1%}) — which is why the
  boundary exists and why conversion is a data-binding step, not something the model absorbs.

## Optimum invariance under unit reparameterization

Both authorings of the 8-subject population model in `validation/basic/` fitted with the default
`{optimizer}` ({iters_h} and {iters_m} iterations, converged: {conv}). The population objective is
`LaplaceContinuous`; the fixed-effect and Omega coordinates are compared after converting the
minute-system estimate back.

{fit_table}

Maximum absolute difference in the fitted Omega entries: **{omega:.1e}**.

The objective itself is *not* unit-invariant, and should not be: an observation recorded in
ng/mL rather than mg/L is a density in different units, so the negative log-likelihood shifts by
`n_obs · ln(1000)`. Measured: Δ = {delta:.6f} for {n_obs} observations, `Δ / (n_obs · ln 1000)` =
**{ratio:.12f}**. Model comparison across unit systems therefore has to hold the observation scale fixed;
a per-observation `ln(scale)` is the whole difference.

This is one input to the optimizer-level invariance study (issue #42), which also covers damping and
retraction ablations; it demonstrates that the default optimizer's *result* does not depend on the
unit system for this model, not that every optimizer's path does.

## Design decisions and limits

- **Engine.** `ucum-units` 0.1.0 behind `UnitEngine`; `iridium-units` has no UCUM grammar. The
  dependency's types never appear in the model package or `ExecutableModelPlan`.
- **Gradual checking.** A leaf with no declared unit (a covariate, an undeclared `generic_ode` state,
  an endpoint with no `unit`) is `Free` and is listed in `plan.unit_report.unverified`, never counted
  as verified. `generic_ode` states declare units through the optional `state_units` map; without it
  the derivatives are unverified.
- **Likelihoods.** Inside a likelihood, `ln` of a dimensioned argument is accepted (the normalization
  constant `ln σ`); the NLL as a whole must be a plain number, so `(y − pred)/σ` with σ in another
  scale is rejected.
- **PharmPy.** PharmPy has no units, so spellings travel in adapter metadata. The certificate classes
  are `unit_preserved`, `unit_equivalent` (same dimension and scale), `unit_rescaled` (needs an
  explicit conversion; not accepted) and `unsupported` (missing, unparseable or another dimension); a
  missing unit is never defaulted to `1`. Equivalence is decided by `mantra units`, so the adapter and
  the compiler cannot disagree.
- **Licence.** The engine bundles UCUM definition data under the UCUM licence; whether its generated
  tables are a prohibited derivative is a question for counsel before public binary distribution
  (technical note in `THIRD_PARTY_NOTICES.md`).
- **Not covered.** The R bindings (private submodule) do not yet surface `unit_report` or the
  `mantra units` comparison.
"""


def main():
    (OUT / "assets").mkdir(parents=True, exist_ok=True)
    conversions = report("conversion_table")
    cases = report("rejection_cases")
    eq = report("equivalence")
    fit = report("fit_invariance")
    figure_conversions(conversions)
    figure_cases(cases)
    figure_equivalence(eq)
    figure_fit(fit)

    passed = sum(c["passed"] for c in cases)
    agree = sum(r["agree"] for r in conversions)
    cases_summary = (f"**{passed}/{len(cases)}** adversarial cases behave as declared and "
                     f"**{agree}/{len(conversions)}** conversion pairs agree with the oracle.")
    conversion_table = md_table(
        ["from", "to", "engine factor", "oracle factor", "relative error", "agrees"],
        [[r["from"], r["to"], fmt(r["engine_factor"], 6), fmt(r["oracle_factor"], 6),
          fmt(r["relative_error"]), "yes" if r["agree"] else "**NO**"] for r in conversions])
    case_table = md_table(
        ["case", "kind", "what", "expected", "outcome", "message"],
        [[f"`{c['id']}`", c["category"], c["description"], c["expected"].replace("|", "\\|"),
          "✓" if c["passed"] else "**✗**",
          (c["message"].replace("Error: validation error: ", "").replace("|", "\\|")[:110] or "accepted")]
         for c in cases])
    fit_table = md_table(
        ["coordinate", "h / mg / L", "min / ng/mL", "conversion", "relative difference"],
        [[f"`{r['id']}` ({r['unit_h']} → {r['unit_min']})", f"{r['value_h']:.6g}", f"{r['value_min']:.6g}",
          f"× {r['expected_factor']:.6g}", fmt(r["relative_difference"])] for r in fit["parameters"]])
    body = README.format(
        cases_summary=cases_summary, conversion_table=conversion_table, case_table=case_table,
        clearance=1000 / 60, max_diff=eq["max_relative_difference_after_conversion"],
        a_rejected="rejected" if eq["cross_pairing"]["hours_model_minutes_events"]["rejected"] else "**accepted**",
        b_rejected="rejected" if eq["cross_pairing"]["minutes_model_hours_events"]["rejected"] else "**accepted**",
        wrong_max=eq["unconverted_control"]["max_relative_error"],
        wrong_mean=eq["unconverted_control"]["mean_relative_error"],
        optimizer=fit["optimizer"], iters_h=fit["iterations"]["h_mg_per_L"], iters_m=fit["iterations"]["min_ng_per_mL"],
        conv="both" if all(fit["converged"].values()) else "**NOT both**", fit_table=fit_table,
        omega=fit["max_omega_absolute_difference"], delta=fit["objective"]["difference"],
        n_obs=fit["objective"]["n_observations"], ratio=fit["objective"]["difference_over_n_ln_scale"])
    (OUT / "README.md").write_bytes(body.encode())
    print(f"wrote figures and README ({passed}/{len(cases)} cases, {agree}/{len(conversions)} conversions)")


if __name__ == "__main__":
    main()
