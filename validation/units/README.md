# Executable units (issue #71)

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

**21/21** adversarial cases behave as declared and **28/28** conversion pairs agree with the oracle.

## Figures

![conversion agreement](assets/conversion_agreement.png)

![adversarial cases](assets/rejection_cases.png)

![equivalence](assets/equivalence.png)

![fit invariance](assets/fit_invariance.png)

## Conversion factors against an independent oracle

`mantra units FROM --to TO` (the engine the compiler uses) against an exact-rational table of the
same vocabulary. Factor `f` means `x [FROM] = f · x [TO]`.

| from | to | engine factor | oracle factor | relative error | agrees |
|---|---|---|---|---|---|
| h | min | 6.000000e+01 | 6.000000e+01 | 0.000e+00 | yes |
| min | h | 1.666667e-02 | 1.666667e-02 | 0.000e+00 | yes |
| d | h | 2.400000e+01 | 2.400000e+01 | 0.000e+00 | yes |
| wk | d | 7.000000e+00 | 7.000000e+00 | 0.000e+00 | yes |
| h | s | 3.600000e+03 | 3.600000e+03 | 0.000e+00 | yes |
| L | mL | 1.000000e+03 | 1.000000e+03 | 2.220e-16 | yes |
| mL | L | 1.000000e-03 | 1.000000e-03 | 0.000e+00 | yes |
| L | dL | 1.000000e+01 | 1.000000e+01 | 0.000e+00 | yes |
| mg | ug | 1.000000e+03 | 1.000000e+03 | 2.220e-16 | yes |
| ug | ng | 1.000000e+03 | 1.000000e+03 | 1.110e-16 | yes |
| mg | ng | 1.000000e+06 | 1.000000e+06 | 0.000e+00 | yes |
| kg | mg | 1.000000e+06 | 1.000000e+06 | 0.000e+00 | yes |
| mg/L | ug/mL | 1.000000e+00 | 1.000000e+00 | 1.110e-16 | yes |
| mg/L | ng/mL | 1.000000e+03 | 1.000000e+03 | 2.220e-16 | yes |
| ng/mL | mg/L | 1.000000e-03 | 1.000000e-03 | 2.220e-16 | yes |
| ug/mL | ng/mL | 1.000000e+03 | 1.000000e+03 | 1.110e-16 | yes |
| L/h | mL/min | 1.666667e+01 | 1.666667e+01 | 0.000e+00 | yes |
| mL/min | L/h | 6.000000e-02 | 6.000000e-02 | 1.110e-16 | yes |
| 1/h | 1/min | 1.666667e-02 | 1.666667e-02 | 0.000e+00 | yes |
| mg/h | ug/min | 1.666667e+01 | 1.666667e+01 | 2.220e-16 | yes |
| mg.h/L | ng.min/mL | 6.000000e+04 | 6.000000e+04 | 2.220e-16 | yes |
| mmol/L | umol/mL | 1.000000e+00 | 1.000000e+00 | 1.110e-16 | yes |
| mol/L | mmol/L | 1.000000e+03 | 1.000000e+03 | 1.110e-16 | yes |
| mg | mmol | — | — | — | yes |
| L | h | — | — | — | yes |
| L/h | L | — | — | — | yes |
| mg/L | mg | — | — | — | yes |
| 1/h | h | — | — | — | yes |

MANTRA is stricter than UCUM where the science needs it: amount of substance is its own dimension
(UCUM treats `mol` as dimensionless), so `mg` vs `mmol` is incommensurable here unless a declared
molar mass converts them (issue #240, below); offset and log units
(`Cel`, `dB`, `[pH]`, `[arb'U]`) are rejected and arbitrary units are `{au}`.

## Adversarial cases

Each row states what must happen. A case accepted when it should be rejected, or rejected for another
reason than the one declared, is a failure; none is dropped. Fixtures are under `fixtures/cases/`.

| case | kind | what | expected | outcome | message |
|---|---|---|---|---|---|
| `control_baseline` | control | the shipped one-compartment model against its own events | accepted | ✓ | accepted |
| `control_endpoint_unit` | control | endpoint declared mg/L against mg/L events | accepted | ✓ | accepted |
| `control_equivalent_time_spelling` | control | events in `3600.s` are hours, spelled differently | accepted | ✓ | accepted |
| `empty_individual_unit` | model | an individual parameter with an empty unit | rejected: individual parameter V_i | ✓ | individual parameter V_i: validation error: unit `` is not valid UCUM: empty or padded with whitespace |
| `nonsense_symbol` | model | a unit that is not UCUM | rejected: not valid UCUM | ✓ | individual parameter V_i: validation error: unit `flurble` is not valid UCUM: unknown unit atom: flurble |
| `volume_plus_rate` | model | V + Ka: a volume added to a rate | rejected: sum mixes | ✓ | unit check, individual parameter V_i: sum mixes L^3 (scale 1.0000000000000002e-3) and T^-1 (scale 2.7777777777 |
| `exp_of_clearance` | model | exp(CL): a transcendental of a dimensioned quantity | rejected: exp needs a dimensionless argument | ✓ | unit check, individual parameter CL_i: exp needs a dimensionless argument, found L^3·T^-1 (scale 2.77777777777 |
| `volume_declared_in_ml` | model | V_i declared mL but built from litres, no conversion | rejected: different scale | ✓ | unit check, individual parameter V_i: declared L^3 (scale 1.0000000000000002e-6) but the expression has L^3 (s |
| `clearance_declared_in_ml_per_min` | model | CL declared mL/min, expression still in L/h | rejected: different scale | ✓ | unit check, individual parameter CL_i: declared L^3·T^-1 (scale 2.7777777777777787e-7) but the expression has  |
| `clearance_role_holds_a_volume` | model | the component's clearance slot names a volume | rejected: clearance `V_i` | ✓ | unit check, component PK: clearance `V_i` has L^3 (scale 1.0000000000000002e-3) but must have L^3·T^-1 |
| `residual_sd_in_wrong_scale` | model | endpoint in ng/mL but the additive SD is mg/L | rejected: additive residual SD | ✓ | unit check, endpoint DV: additive residual SD `SIGMA_ADD` has L^-3·M (scale 9.999999999999998e-1) but must hav |
| `proportional_sd_with_a_unit` | model | a proportional SD declared in mg/L | rejected: proportional residual SD | ✓ | unit check, component endpoint DV: proportional residual SD `SIGMA_PROP` has L^-3·M (scale 9.999999999999998e- |
| `custom_nll_is_a_concentration` | model | a custom NLL that is y - pred (mg/L), not a number | rejected: negative log density | ✓ | unit check, endpoint DV, observed_nll: observed_nll (a negative log density) needs a dimensionless argument, f |
| `custom_nll_unstandardised` | model | a custom NLL whose residual is divided by an SD in another scale | rejected: plain dimensionless | ✓ | unit check, endpoint DV, observed_nll: observed_nll (a negative log density) needs a plain dimensionless argum |
| `ode_derivative_not_state_per_time` | model | generic_ode dA/dt = CL*A: clearance where a rate belongs | rejected: derivative must have that per time | ✓ | unit check, generic_ode PK: d(Central)/dt: the state has M (scale 1e-3) so its derivative must have that per t |
| `ode_rate_slot_holds_a_volume` | model | generic_ode transit rate slot names a volume | rejected: transit rate | ✓ | unit check, component generic_ode PK: transit rate `V_i` has L^3 (scale 1.0000000000000002e-3) but must have T |
| `time_unit_mismatch` | boundary | an hourly model against events recorded in minutes | rejected: time unit | ✓ | model/data unit mismatch: clearance/volume implies a time unit of scale 3.6e3 s but the events use `min` (scal |
| `amount_scale_mismatch` | boundary | a mg/L model against events dosed in ug | rejected: amount | ✓ | model/data unit mismatch: endpoint DV concentration `mg/L` times the model volume is not the events' amount un |
| `mass_against_molar` | boundary | a mg/L model against molar events | rejected: concentration | ✓ | model/data unit mismatch: endpoint DV is a concentration declared in `mg/L` but the events' concentration unit |
| `ode_state_unit_against_events` | boundary | a generic_ode dosed state in mg against events dosed in ug | rejected: dosed compartment | ✓ | model/data unit mismatch: generic_ode PK: dosed compartment `Central` is declared in `mg` but the events' amou |
| `ode_derivative_time_against_events` | boundary | an hourly generic_ode against events in minutes | rejected: time unit | ✓ | model/data unit mismatch: generic_ode PK: d(Central)/dt implies a time unit of scale 3.6000000000000005e3 s bu |

## One model in two unit systems

The one-compartment oral model authored in `h / mg / L` and again in `min / ng/mL` (`L/h → mL/min`
= ×16.6667, `L → mL` = ×1000, `1/h → 1/min` = ÷60, `mg/L → ng/mL` = ×1000; the constants are
hand-written in the runner, not read from the engine), simulated with no random effects and no noise.

- Maximum relative difference of the predictions after conversion: **2.22e-16**.
- Hourly model against minute events: **rejected**; minute model against hourly events: **rejected**.
- Control: relabelling the minute-recorded times as hours without converting the numbers is *accepted*
  (the labels agree) and is wrong by up to **100%** (mean 99.9%) — which is why the
  boundary exists and why conversion is a data-binding step, not something the model absorbs.

## Optimum invariance under unit reparameterization

Both authorings of the 8-subject population model in `validation/basic/` fitted with the default
`riemannian_trust_region_product_manifold` (7 and 7 iterations, converged: both). The population objective is
`LaplaceContinuous`; the fixed-effect and Omega coordinates are compared after converting the
minute-system estimate back.

| coordinate | h / mg / L | min / ng/mL | conversion | relative difference |
|---|---|---|---|---|
| `CL` (L/h → mL/min) | 4.02671 | 67.1118 | × 16.6667 | 4.885e-15 |
| `V` (L → mL) | 17.931 | 17931 | × 1000 | 1.665e-15 |
| `Ka` (1/h → 1/min) | 1.05119 | 0.0175198 | × 0.0166667 | 6.661e-16 |
| `SIGMA_ADD` (mg/L → ng/mL) | 0.0257587 | 25.7587 | × 1000 | 2.220e-16 |
| `SIGMA_PROP` (1 → 1) | 0.0515801 | 0.0515801 | × 1 | 0.000e+00 |

Maximum absolute difference in the fitted Omega entries: **2.6e-15**.

The objective itself is *not* unit-invariant, and should not be: an observation recorded in
ng/mL rather than mg/L is a density in different units, so the negative log-likelihood shifts by
`n_obs · ln(1000)`. Measured: Δ = 442.096338 for 64 observations, `Δ / (n_obs · ln 1000)` =
**1.000000000000**. Model comparison across unit systems therefore has to hold the observation scale fixed;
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
under it an annotation naming a declared substance is part of the unit (`mg{morphine}` never adds
to `mg{hydromorphone}`), and a conversion that crosses a molar mass or an equivalence is declared
and verified, never inserted. The runner is `validation/scripts/run_unit_definitions.py`; its
fixtures are under `fixtures/definitions/`.

**21/21** adversarial cases behave as declared and **15/15** declared conversions agree with the oracle.

![declared conversions](assets/definitions_conversions.png)

### Declared conversions against an independent oracle

`mantra units FROM --to TO --unit-definitions fixtures/opioids.unit-definitions.json` against an
exact-rational oracle with its own molar masses (morphine and hydromorphone 285.34, oxycodone
315.36, creatinine 113.12 g/mol) and equivalences (hydromorphone 4, oxycodone 1.5 mg of morphine per
mg), and its own path rule (at most one equivalence, between a substance and its reference).

| from | to | basis | engine factor | oracle factor | relative error | agrees |
|---|---|---|---|---|---|---|
| `mg{morphine}` | `nmol{morphine}` | molar mass | 3.504591e+03 | 3.504591e+03 | 2.220e-16 | yes |
| `nmol{morphine}` | `mg{morphine}` | molar mass | 2.853400e-04 | 2.853400e-04 | 0.000e+00 | yes |
| `ng{morphine}/mL` | `nmol{morphine}/L` | molar mass | 3.504591e+00 | 3.504591e+00 | 4.441e-16 | yes |
| `mg{morphine}` | `ug{morphine}` | ucum | 1.000000e+03 | 1.000000e+03 | 2.220e-16 | yes |
| `mg{hydromorphone}` | `mg{morphine}` | equivalence | 4.000000e+00 | 4.000000e+00 | 0.000e+00 | yes |
| `mg{morphine}` | `mg{hydromorphone}` | equivalence | 2.500000e-01 | 2.500000e-01 | 0.000e+00 | yes |
| `mg{hydromorphone}/h` | `ug{morphine}/min` | equivalence | 6.666667e+01 | 6.666667e+01 | 2.220e-16 | yes |
| `mg{oxycodone}` | `umol{morphine}` | equivalence and molar mass | 5.256887e+00 | 5.256887e+00 | 0.000e+00 | yes |
| `umol{morphine}` | `mg{oxycodone}` | equivalence and molar mass | 1.902267e-01 | 1.902267e-01 | 1.110e-16 | yes |
| `mg{creatinine}/dL` | `umol{creatinine}/L` | molar mass | 8.840170e+01 | 8.840170e+01 | 0.000e+00 | yes |
| `umol{creatinine}/L` | `mg{creatinine}/dL` | molar mass | 1.131200e-02 | 1.131200e-02 | 2.220e-16 | yes |
| `mg{hydromorphone}` | `mg{oxycodone}` | refused | — | — | — | yes |
| `mg{morphine}` | `nmol` | refused | — | — | — | yes |
| `mg` | `nmol{morphine}` | refused | — | — | — | yes |
| `mg{creatinine}` | `mg{morphine}` | refused | — | — | — | yes |

The serum creatinine factor is `1e4 / 113.12` = 88.401697; the clinical 88.4 differs by
1.9e-05, so a binding profile that writes 88.4 is refused at the `1e-9` agreement
the profile check uses: the definitions, not a rounded constant, are the declaration.

### Adversarial cases

| case | kind | what | expected | outcome | message |
|---|---|---|---|---|---|
| `two_substances_add` | model | morphine mg + hydromorphone mg in one expression | refused: individual parameter X | ✓ | unit check, individual parameter X: sum mixes M·{morphine:mass} (scale 1e-3) and M·{hydromorphone:mass} (scale 1e-3) |
| `tagged_plus_untagged` | model | morphine mg + an untagged mg | refused: individual parameter X | ✓ | unit check, individual parameter X: sum mixes M·{morphine:mass} (scale 1e-3) and M (scale 1e-3) |
| `molar_factor_on_another_substance` | model | oxycodone mg times morphine's mg -> nmol factor, declared nmol of oxycodone | refused: individual parameter X | ✓ | unit check, individual parameter X: declared N·{oxycodone:amount} (scale 6.02214076e14) but the expression has N·{morphi |
| `molar_factor_on_untagged` | model | an untagged mg times morphine's mg -> nmol factor | refused: individual parameter X | ✓ | unit check, individual parameter X: declared N (scale 6.02214076e14) but the expression has N·{morphine:amount}·{morphin |
| `conversion_over_undeclared_substance` | model | conversion_factor from mg{codeine} | refused: conversion_factor | ✓ | unit check, individual parameter X: conversion_factor: no conversion from `mg{codeine}` (M) to `mg{morphine}` (M·{morphi |
| `conversion_between_non_references` | model | conversion_factor hydromorphone -> oxycodone (two non-reference substances) | refused: no equivalence is declared | ✓ | unit check, individual parameter X: conversion_factor: no conversion from `mg{hydromorphone}` (M·{hydromorphone:mass}) t |
| `conversion_without_definitions` | model | a molar conversion_factor with no definitions | refused: conversion_factor | ✓ | unit check, individual parameter X: conversion_factor: no conversion from `mg{morphine}` (M) to `nmol{morphine}` (N): th |
| `annotation_after_a_volume` | model | `umol/L{creatinine}`: the substance follows a litre | refused: attach it to the mass or amount atom | ✓ | individual parameter X: unit definitions: unit `umol/L{creatinine}`: the substance annotation `{creatinine}` follows `L` |
| `molar_mass_in_g_per_litre` | definitions | a molar mass declared in g/L | refused: not a mass per amount of substance | ✓ | unit definitions: substance `creatinine` molar mass is in `g/L` (L^-3·M), which is not a mass per amount of substance (` |
| `duplicate_substance` | definitions | hydromorphone declared twice | refused: declared twice | ✓ | unit definitions: substance `hydromorphone` is declared twice |
| `binding_factor_contradicts_molar_mass` | binding | a molar binding whose factor is 1e6/285 (the definitions say 285.34) | refused: but the units imply | ✓ | data binding failed: amount conversion `mg{morphine}` -> `nmol{morphine}` declares factor 3508.7719298245615 but the uni |
| `binding_mass_to_moles_without_definitions` | binding | mg -> nmol with no unit definitions in scope | refused: no unit definitions are in scope | ✓ | data binding failed: amount conversion `mg` -> `nmol`: no conversion from `mg` (M) to `nmol` (N): the units differ in di |
| `binding_digest_mismatch` | binding | the profile names the opioid digest; another document is supplied | refused: but the supplied document is | ✓ | data binding failed: the profile names unit definitions 315e3728411313ff50c50d66fa0c2cca3732813d7789b6aa68df22dd4c488f26 |
| `binding_definitions_not_supplied` | binding | the profile names definitions that were not supplied | refused: which were not supplied | ✓ | data binding failed: the profile checks its conversions against unit definitions 315e3728411313ff50c50d66fa0c2cca3732813 |
| `model_and_events_definitions_disagree` | boundary | the model and its events declare morphine's molar mass differently | refused: disagree | ✓ | the model's and the events' unit definitions disagree: unit definitions: substance `morphine` is declared differently by |
| `events_in_another_substance` | boundary | events in nmol of oxycodone against a morphine model | refused: concentration | ✓ | model/data unit mismatch: endpoint DV is a concentration declared in `nmol{morphine}/L` but the events' concentration un |
| `control_undeclared_annotation_is_listed` | control | `L{tank}`: no declared substance | accepted | ✓ | accepted |
| `control_estimated_potency` | control | MOR + POT * HYD with POT in mg{morphine}/mg{hydromorphone} | accepted | ✓ | accepted |
| `control_declared_equivalence` | control | MOR + HYD * conversion_factor(mg{hydromorphone}, mg{morphine}) | accepted | ✓ | accepted |
| `control_molar_binding` | control | the molar binding with the declared factor 1e6/285.34 | accepted | ✓ | accepted |
| `control_molar_model_and_events` | control | a molar morphine model against molar morphine events | accepted | ✓ | accepted |

### Mass and molar authoring of one population

One CSV (`validation/basic`'s eight simulated subjects) bound twice: by a mass profile, and by a
molar profile that names the opioid definitions by digest and converts `mg{morphine}` to
`nmol{morphine}` by the declared 3504.591014 (`1e6 / 285.34`; the binding report records the
molar-mass step). Each is fitted with its own authoring of one model by the default `riemannian_trust_region_product_manifold`
(7 and 7 iterations, converged: both).

| coordinate | mass | molar | conversion | relative difference |
|---|---|---|---|---|
| `CL` (L/h → L/h) | 4.02671 | 4.02671 | × 1 | 3.331e-15 |
| `V` (L → L) | 17.931 | 17.931 | × 1 | 3.997e-15 |
| `Ka` (1/h → 1/h) | 1.05119 | 1.05119 | × 1 | 5.440e-15 |
| `SIGMA_ADD` (mg/L → nmol{morphine}/L) | 0.0257587 | 90.2738 | × 3504.59 | 1.776e-15 |
| `SIGMA_PROP` (1 → 1) | 0.0515801 | 0.0515801 | × 1 | 1.332e-15 |

Maximum absolute difference in Omega: **2.2e-15**. The objective moves by
Δ = 522.357063 for 64 observations; `Δ / (n_obs · ln(1e6 / 285.34))` = **1.000000000000**:
an observation in nmol/L is a density in other units, and the per-observation `ln` of the declared
factor is the whole difference.

### Parent in mg, metabolite in nmol

A `generic_ode` (gut, central morphine, M6G) whose metabolite gains
`CLM/V · Central · conversion_factor(mg{morphine}, nmol{morphine}) · STOICH`, `STOICH` a fixed
parameter in `nmol{M6G}/nmol{morphine}`, against the same system authored all in moles. The
definitions (`fixtures/definitions/parent_metabolite/morphine_m6g.unit-definitions.json`) are
embedded in both packages. Simulated with no random effects or noise, the two agree to
**9.9e-14** (parent, after converting back) and **5.4e-13** (metabolite). The
control drops the factor: the unit check refuses it (`refused`).

![parent and metabolite](assets/definitions_parent_metabolite.png)

### Morphine equivalents and an estimated potency

An effect-compartment model driven by `CMOR + CHYD · conversion_factor(ng{hydromorphone}/mL,
ng{morphine}/mL)`, both concentrations read as time-varying covariates through input ports in
their own substance's unit, simulated (seed 240, 36 subjects, morphine, hydromorphone
or both) with the declared factor 4. Three fits by the default optimizer:

- the declared factor;
- the potency estimated as an ordinary parameter `POT` in `mg{morphine}/mg{hydromorphone}`,
  started at 2. This is issue #240's answer to an *estimated* potency: the definitions are fixed
  constants, and a potency to estimate is a parameter whose unit the checker types;
- a naive control that counts hydromorphone as morphine (`POT` held at 1).

| parameter | truth | declared factor | estimated potency | naive (potency 1) |
|---|---|---|---|---|
| `KE0` | 0.6 | 0.6188 | 0.6168 | 0.6502 |
| `E0` | 6 | 6.067 | 6.067 | 6.089 |
| `EMAX` | 0.8 | 0.754 | 0.7543 | 0.737 |
| `EC50` | 30 | 25.08 | 26.05 | 13 |
| `SIGMA` | 0.3 | 0.2966 | 0.2967 | 0.2988 |
| `POT` | 4 | — | 4.32 | 1 |
| objective | — | 168.975 | 168.839 | 193.356 |
| converged | — | yes | yes | yes |

The estimated potency is 4.320 (SE 0.635, 95% interval 3.24 to
5.76 on the log chart, z = 0.50 against 4; qualified: yes). The naive fit is
24.4 nats worse than the declared one and halves `EC50`.

![potency](assets/definitions_potency.png)

### Decisions and answers

The issue's decision gates (Q1, Q3, Q5) were decided by the owner on 2026-11-04; Q2 and Q4 are
answered by what was built.

- **Q1, fixed or estimable (owner).** Definitions are fixed constants with no derivative: the
  `conversion_factor` leaf is typed, then lowered to its literal before anything else compiles. An
  estimated relative potency is an ordinary parameter with a substance-ratio unit (above).
- **Q2, quantity kind.** An annotation is a substance only when the definitions in scope declare it
  (owner); every other annotation (`{score}`, `{tank}`) keeps UCUM's meaning and is listed as
  ignored. Each declared substance is two base dimensions, its mass and its amount, so morphine and
  hydromorphone masses never add, a tagged quantity never adds to an untagged one, and a molar mass
  `g{morphine}/mol{morphine}` (or a molar `conversion_factor`) keeps its substance and never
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
