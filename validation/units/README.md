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
(UCUM treats `mol` as dimensionless), so `mg` vs `mmol` is incommensurable here; offset and log units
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
| `CL` (L/h → mL/min) | 4.02671 | 67.1118 | × 16.6667 | 8.882e-16 |
| `V` (L → mL) | 17.931 | 17931 | × 1000 | 9.104e-15 |
| `Ka` (1/h → 1/min) | 1.05119 | 0.0175198 | × 0.0166667 | 1.932e-14 |
| `SIGMA_ADD` (mg/L → ng/mL) | 0.0257587 | 25.7587 | × 1000 | 1.887e-15 |
| `SIGMA_PROP` (1 → 1) | 0.0515801 | 0.0515801 | × 1 | 4.441e-16 |

Maximum absolute difference in the fitted Omega entries: **8.3e-17**.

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
  explicit conversion; not accepted) and `unsupported` (missing, unparseable or another dimension); a
  missing unit is never defaulted to `1`. Equivalence is decided by `mantra units`, so the adapter and
  the compiler cannot disagree.
- **Licence.** The engine bundles UCUM definition data under the UCUM licence; whether its generated
  tables are a prohibited derivative is a question for counsel before public binary distribution
  (technical note in `THIRD_PARTY_NOTICES.md`).
- **Not covered.** The R bindings (private submodule) do not yet surface `unit_report` or the
  `mantra units` comparison.
