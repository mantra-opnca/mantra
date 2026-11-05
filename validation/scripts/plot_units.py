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
from matplotlib.patches import Patch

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


def figure_definitions_conversions(rows):
    found = [r for r in rows if r["oracle_factor"] is not None]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 5.0), gridspec_kw={"width_ratios": [5, 4]})
    colors = {"ucum": style.TEAL, "molar_mass": style.PURPLE, "equivalence": style.ORANGE,
              "equivalence_and_molar_mass": style.PINK}
    errors = [max(r["relative_error"], 1e-17) for r in found]
    left.barh(range(len(found)), errors, color=[colors[r["engine_basis"]] for r in found])
    left.set_yticks(range(len(found)), [f"{r['from']} → {r['to']}" for r in found], fontsize=7)
    left.set_xscale("log")
    left.axvline(1e-12, color=style.ORANGE, ls="--", lw=1)
    left.set_xlabel("relative difference, engine vs exact-rational oracle")
    left.set_title("Declared conversions agree to rounding")
    left.legend(handles=[Patch(color=color, label=basis.replace("_", " ")) for basis, color in colors.items()],
                fontsize=7, loc="lower right")
    left.invert_yaxis()
    refused = [r for r in rows if r["oracle_factor"] is None]
    right.axis("off")
    right.set_title("No declared path")
    cells = [[f"{r['from']} → {r['to']}", "both refuse" if r["agree"] else "DISAGREE"] for r in refused]
    table = right.table(cellText=cells, colLabels=["pair", "engine / oracle"], loc="center", cellLoc="left",
                        colWidths=[0.72, 0.28])
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.4)
    for cell in table.get_celld().values():
        cell.set_facecolor(style.BG_CARD)
        cell.set_edgecolor(style.BORDER_CARD)
        cell.get_text().set_color(style.TEXT_LIGHT)
    fig.tight_layout()
    fig.savefig(OUT / "assets" / "definitions_conversions.png", dpi=150)
    plt.close(fig)


def figure_definitions_parent_metabolite(pm):
    points = [p for p in pm["points"] if p["subject"] == pm["points"][0]["subject"]]
    per_mg = 1e6 / 285.34
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, endpoint, unit, factor in ((axes[0], "PARENT", "mg morphine / L", per_mg),
                                       (axes[1], "METABOLITE", "nmol M6G / L", 1.0)):
        rows = [p for p in points if p["endpoint"] == endpoint]
        ax.plot([p["time"] for p in rows], [p["mass_authoring"] for p in rows], "o-", color=style.TEAL,
                label="parent in mg, metabolite in nmol (conversion_factor)")
        ax.plot([p["time"] for p in rows], [p["molar_authoring"] / factor for p in rows], "x--",
                color=style.ORANGE, ms=9, label="all molar" + (" (converted back)" if factor != 1 else ""))
        ax.set_xlabel("time (h)")
        ax.set_ylabel(unit)
        ax.set_title(f"{endpoint.lower()}: max relative difference "
                     f"{pm['max_relative_difference'][endpoint]:.1e}")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "assets" / "definitions_parent_metabolite.png", dpi=150)
    plt.close(fig)


def figure_definitions_potency(potency):
    fits = potency["fits"]
    names = ["declared", "estimated", "naive"]
    labels = {"declared": "declared factor 4", "estimated": "estimated potency (start 2)",
              "naive": "naive: potency held at 1"}
    colors = {"declared": style.TEAL, "estimated": style.PURPLE, "naive": style.PINK}
    ids = ["KE0", "E0", "EMAX", "EC50", "SIGMA", "POT"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [3, 2]})
    width = 0.27
    for k, name in enumerate(names):
        values = [fits[name]["parameters"].get(i, {}).get("estimate") for i in ids]
        truths = [fits[name]["parameters"].get(i, {}).get("truth") for i in ids]
        ratios = [v / t if v is not None and t else float("nan") for v, t in zip(values, truths)]
        left.bar([j + (k - 1) * width for j in range(len(ids))], ratios, width, color=colors[name],
                 label=labels[name])
    left.axhline(1.0, color=style.TEXT_LIGHT, lw=0.8)
    left.set_xticks(range(len(ids)), ids)
    left.set_ylabel("estimate / truth")
    left.set_title("Recovery from simulated data (36 subjects)")
    left.legend(fontsize=7)
    u = fits["estimated"].get("potency_uncertainty")
    if u:
        estimate = fits["estimated"]["parameters"]["POT"]["estimate"]
        right.errorbar([0], [estimate], yerr=[[estimate - u["interval_95"][0]], [u["interval_95"][1] - estimate]],
                       fmt="o", color=style.PURPLE, capsize=6)
    right.axhline(potency["true_potency"], color=style.ORANGE, ls="--", lw=1, label="declared truth 4")
    right.axhline(1.0, color=style.PINK, ls=":", lw=1, label="naive 1")
    right.set_xticks([0], ["estimated potency"])
    right.set_xlim(-1, 1)
    right.set_ylabel("mg morphine / mg hydromorphone")
    right.set_title("Estimated potency with its 95% interval")
    right.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "assets" / "definitions_potency.png", dpi=150)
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
(UCUM treats `mol` as dimensionless), so `mg` vs `mmol` is incommensurable here unless a declared
molar mass converts them (issue #240, below); offset and log units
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
  explicit conversion; not accepted), `unit_rescaled_by_definition` (a declared molar mass or potency
  equivalence, issue #240; not accepted) and `unsupported` (missing, unparseable or another dimension); a
  missing unit is never defaulted to `1`. Equivalence is decided by `mantra units`, so the adapter and
  the compiler cannot disagree.
- **Licence.** The engine bundles UCUM definition data under the UCUM licence; whether its generated
  tables are a prohibited derivative is a question for counsel before public binary distribution
  (technical note in `THIRD_PARTY_NOTICES.md`).
- **Not covered.** The R bindings (private submodule) do not yet surface `unit_report` or the
  `mantra units` comparison.

## Declared definitions (issue #240)

A unit code cannot carry a molar mass or a potency. A `mantra.unit-definitions/v1alpha1` document
(`docs/unit-definitions.md`) declares substances, their molar masses and potency equivalences;
under it an annotation naming a declared substance is part of the unit (`mg{{morphine}}` never adds
to `mg{{hydromorphone}}`), and a conversion that crosses a molar mass or an equivalence is declared
and verified, never inserted. The runner is `validation/scripts/run_unit_definitions.py`; its
fixtures are under `fixtures/definitions/`.

{definitions_summary}

![declared conversions](assets/definitions_conversions.png)

### Declared conversions against an independent oracle

`mantra units FROM --to TO --unit-definitions fixtures/opioids.unit-definitions.json` against an
exact-rational oracle with its own molar masses (morphine and hydromorphone 285.34, oxycodone
315.36, creatinine 113.12 g/mol) and equivalences (hydromorphone 4, oxycodone 1.5 mg of morphine per
mg), and its own path rule (at most one equivalence, between a substance and its reference).

{definitions_conversion_table}

The serum creatinine factor is `1e4 / 113.12` = {creatinine_exact:.6f}; the clinical 88.4 differs by
{creatinine_rounding:.1e}, so a binding profile that writes 88.4 is refused at the `1e-9` agreement
the profile check uses: the definitions, not a rounded constant, are the declaration.

### Adversarial cases

{definitions_case_table}

### Mass and molar authoring of one population

One CSV (`validation/basic`'s eight simulated subjects) bound twice: by a mass profile, and by a
molar profile that names the opioid definitions by digest and converts `mg{{morphine}}` to
`nmol{{morphine}}` by the declared {mm_factor:.6f} (`1e6 / 285.34`; the binding report records the
molar-mass step). Each is fitted with its own authoring of one model by the default `{mm_optimizer}`
({mm_iters} iterations, converged: {mm_conv}).

{mass_molar_table}

Maximum absolute difference in Omega: **{mm_omega:.1e}**. The objective moves by
Δ = {mm_delta:.6f} for {mm_n} observations; `Δ / (n_obs · ln(1e6 / 285.34))` = **{mm_ratio:.12f}**:
an observation in nmol/L is a density in other units, and the per-observation `ln` of the declared
factor is the whole difference.

### Parent in mg, metabolite in nmol

A `generic_ode` (gut, central morphine, M6G) whose metabolite gains
`CLM/V · Central · conversion_factor(mg{{morphine}}, nmol{{morphine}}) · STOICH`, `STOICH` a fixed
parameter in `nmol{{M6G}}/nmol{{morphine}}`, against the same system authored all in moles. The
definitions (`fixtures/definitions/parent_metabolite/morphine_m6g.unit-definitions.json`) are
embedded in both packages. Simulated with no random effects or noise, the two agree to
**{pm_parent:.1e}** (parent, after converting back) and **{pm_metabolite:.1e}** (metabolite). The
control drops the factor: the unit check refuses it (`{pm_control}`).

![parent and metabolite](assets/definitions_parent_metabolite.png)

### Morphine equivalents and an estimated potency

An effect-compartment model driven by `CMOR + CHYD · conversion_factor(ng{{hydromorphone}}/mL,
ng{{morphine}}/mL)`, both concentrations read as time-varying covariates through input ports in
their own substance's unit, simulated (seed {pot_seed}, {pot_subjects} subjects, morphine, hydromorphone
or both) with the declared factor 4. Three fits by the default optimizer:

- the declared factor;
- the potency estimated as an ordinary parameter `POT` in `mg{{morphine}}/mg{{hydromorphone}}`,
  started at 2. This is issue #240's answer to an *estimated* potency: the definitions are fixed
  constants, and a potency to estimate is a parameter whose unit the checker types;
- a naive control that counts hydromorphone as morphine (`POT` held at 1).

{potency_table}

The estimated potency is {pot_estimate:.3f} (SE {pot_se:.3f}, 95% interval {pot_lo:.2f} to
{pot_hi:.2f} on the log chart, z = {pot_z:.2f} against 4; qualified: {pot_qualified}). The naive fit is
{pot_naive:.1f} nats worse than the declared one and halves `EC50`.

![potency](assets/definitions_potency.png)

### Decisions and answers

The issue's decision gates (Q1, Q3, Q5) were decided by the owner on 2026-11-04; Q2 and Q4 are
answered by what was built.

- **Q1, fixed or estimable (owner).** Definitions are fixed constants with no derivative: the
  `conversion_factor` leaf is typed, then lowered to its literal before anything else compiles. An
  estimated relative potency is an ordinary parameter with a substance-ratio unit (above).
- **Q2, quantity kind.** An annotation is a substance only when the definitions in scope declare it
  (owner); every other annotation (`{{score}}`, `{{tank}}`) keeps UCUM's meaning and is listed as
  ignored. Each declared substance is two base dimensions, its mass and its amount, so morphine and
  hydromorphone masses never add, a tagged quantity never adds to an untagged one, and a molar mass
  `g{{morphine}}/mol{{morphine}}` (or a molar `conversion_factor`) keeps its substance and never
  applies to another (the `molar_factor_on_*` cases).
- **Q3, where it lives (owner).** The definitions are a standalone hashable artifact: a binding
  profile names them by digest and converts through them, the bound events embed them, a model
  package that converts embeds them (its semantic hash covers them), and the model/data boundary
  reads both sides under the two merged, a disagreement refused by name.
- **Q4, interactions.** `endpoint.unit`, input ports, state units and every boundary comparison read
  substance-aware; a derived-metric `scale` may cross a declared conversion and its factor is still
  checked; decision and criterion units are read substance-aware and never converted; a composition
  link may declare a `conversion`; FREM rescales by the UCUM ratio only; and the PharmPy certificate
  has the class `unit_rescaled_by_definition` (never accepted) and carries the definitions as
  metadata.
- **Q5, scope (owner).** Molar masses and potency equivalences both ship in `v1alpha1`. A conversion
  takes at most one equivalence; two substances never convert through a shared reference.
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
    d_conversions = report("definitions_conversions")
    d_cases = report("definitions_cases")
    d_mass = report("definitions_mass_molar")
    d_pm = report("definitions_parent_metabolite")
    d_pot = report("definitions_potency")
    figure_definitions_conversions(d_conversions["pairs"])
    figure_definitions_parent_metabolite(d_pm)
    figure_definitions_potency(d_pot)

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
    d_passed = sum(c["passed"] for c in d_cases)
    d_agree = sum(r["agree"] for r in d_conversions["pairs"])
    definitions_summary = (f"**{d_passed}/{len(d_cases)}** adversarial cases behave as declared and "
                           f"**{d_agree}/{len(d_conversions['pairs'])}** declared conversions agree "
                           "with the oracle.")
    definitions_conversion_table = md_table(
        ["from", "to", "basis", "engine factor", "oracle factor", "relative error", "agrees"],
        [[f"`{r['from']}`", f"`{r['to']}`", (r["engine_basis"] or "refused").replace("_", " "),
          fmt(r["engine_factor"], 6), fmt(r["oracle_factor"], 6), fmt(r["relative_error"]),
          "yes" if r["agree"] else "**NO**"] for r in d_conversions["pairs"]])
    definitions_case_table = md_table(
        ["case", "kind", "what", "expected", "outcome", "message"],
        [[f"`{c['id']}`", c["category"], c["description"].replace("|", "\\|"),
          c["expected"].replace("|", "\\|"), "✓" if c["passed"] else "**✗**",
          (c["message"].replace("Error: ", "").replace("validation error: ", "")
           .replace("|", "\\|")[:120] or "accepted")] for c in d_cases])
    mass_molar_table = md_table(
        ["coordinate", "mass", "molar", "conversion", "relative difference"],
        [[f"`{r['id']}` ({r['unit_mass']} → {r['unit_molar']})", f"{r['value_mass']:.6g}",
          f"{r['value_molar']:.6g}", f"× {r['expected_factor']:.6g}", fmt(r["relative_difference"])]
         for r in d_mass["parameters"]])
    pot_fits = d_pot["fits"]
    potency_table = md_table(
        ["parameter", "truth", "declared factor", "estimated potency", "naive (potency 1)"],
        [[f"`{i}`", f"{pot_fits['estimated']['parameters'][i]['truth']:.4g}"]
         + [f"{pot_fits[n]['parameters'][i]['estimate']:.4g}" if i in pot_fits[n]["parameters"] else "—"
            for n in ("declared", "estimated", "naive")]
         for i in ("KE0", "E0", "EMAX", "EC50", "SIGMA", "POT")]
        + [["objective", "—"] + [f"{pot_fits[n]['objective']:.3f}" for n in ("declared", "estimated", "naive")],
           ["converged", "—"] + ["yes" if pot_fits[n]["converged"] else "**no**"
                                  for n in ("declared", "estimated", "naive")]])
    pot_u = pot_fits["estimated"]["potency_uncertainty"]
    body = README.format(
        definitions_summary=definitions_summary,
        definitions_conversion_table=definitions_conversion_table,
        creatinine_exact=d_conversions["creatinine_clinical"]["exact"],
        creatinine_rounding=d_conversions["creatinine_clinical"]["relative_difference"],
        definitions_case_table=definitions_case_table,
        mm_factor=d_mass["binding"]["amount_conversion"]["factor"], mm_optimizer=d_mass["optimizer"],
        mm_iters=" and ".join(str(v) for v in d_mass["iterations"].values()),
        mm_conv="both" if all(d_mass["converged"].values()) else "**NOT both**",
        mass_molar_table=mass_molar_table, mm_omega=d_mass["max_omega_absolute_difference"],
        mm_delta=d_mass["objective"]["difference"], mm_n=d_mass["objective"]["n_observations"],
        mm_ratio=d_mass["objective"]["difference_over_n_ln_factor"],
        pm_parent=d_pm["max_relative_difference"]["PARENT"],
        pm_metabolite=d_pm["max_relative_difference"]["METABOLITE"],
        pm_control=("refused" if d_pm["control_without_conversion"]["refused"] else "ACCEPTED"),
        pot_seed=d_pot["seed"], pot_subjects=d_pot["subjects"], potency_table=potency_table,
        pot_estimate=pot_fits["estimated"]["parameters"]["POT"]["estimate"], pot_se=pot_u["standard_error"],
        pot_lo=pot_u["interval_95"][0], pot_hi=pot_u["interval_95"][1], pot_z=pot_u["z"],
        pot_qualified="yes" if pot_u["qualified"] else "**no**",
        pot_naive=d_pot["declared_vs_naive_objective"],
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
