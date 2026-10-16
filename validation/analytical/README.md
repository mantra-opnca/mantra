# Analytical fixtures

This directory records analytical-model evidence, including special absorption added for issue
#91. It is not merely a collection of finite/no-panic examples.

The established fixtures cover one-compartment IV bolus (`Dose/V * exp(-CL/V*t)`), first-order
extravascular absorption (the Bateman function and its `Ka ≈ CL/V` limit), finite-duration dose
input, and exact forward sensitivities in fixed-log and eta coordinates. The equal-rate fixture
checks coordinate-correct derivatives as well as the value and uses a stable analytic expansion.

## K0KA and K0KA*

`fixtures/mammillary_k0ka*` exercise the Holford sequential models. The Holford 1992 equations
([`refs/holford1992-absorption.pdf`](../../refs/holford1992-absorption.pdf)) are:

```
K0KA:  Cp = K0(F·Dose·FK0, TK0, T−Tlag) + KA(F·Dose·(1−FK0), Ka,  T−Tlag−TK0)
K0KA*: Cp = K0(F·Dose·FK0, TK0, T−Tlag) + KA(F·Dose·(1−FK0), Ka*, T−Tlag−TK0)
```

where `K0(amount, TK0, t)` is the one-compartment response to a zero-order infusion of `amount`
over `TK0` starting at `t=0`, and `KA(amount, Ka, t)` is the Bateman function for a bolus of
`amount` at `t=0`.  The **elapsed time for the first-order term is `T − Tlag − TK0`**: the
first-order phase does not begin until the zero-order infusion ends.  K0KA fits `Ka`
independently; K0KA* derives `Ka* = FK0 / ((1−FK0)·TK0)` — the rate that matches the zero-order
flux at the transition.

This model is an analytical approximation to a one-compartment Michaelis-Menten (saturation)
absorption model from a depot: zero-order loss from the depot is dominant while the depot is full
(the `K0` term), then first-order kinetics take over once the zero-order fraction has been
delivered (the `KA` term).

The fixture fits `TK0`, `Ka`, and `Tlag` through individual-parameter sources (IIV included),
while amount comes from each dose event.

Regenerate the evidence with `just validation`. MANTRA predictions are compared with an
independent SciPy `solve_ivp`/DOP853 state-space implementation that neither uses the production
spectral convolution nor its closed-form formula. The checked-in result is
[`reports/special_absorption_oracle.json`](reports/special_absorption_oracle.json); row-level
values are in [`reports/special_absorption_oracle.csv`](reports/special_absorption_oracle.csv).

<!-- special-absorption-oracle:start -->
| model | doses | observations | maximum absolute error | tolerance |
|---|---:|---:|---:|---:|
| K0KA | 2 | 8 | 5.74e-13 | 5e-10 |
| K0KA* | 2 | 8 | 5.76e-13 | 5e-10 |
| K0KA (single) | 1 | 14 | 6.00e-13 | 5e-10 |
| K0KA* (single) | 1 | 14 | 6.06e-13 | 5e-10 |
<!-- special-absorption-oracle:end -->

The Rust regression suite additionally checks (issue #102):
- `k0ka_matches_independently_derived_sequential_formula`: formula agreement + confirms the
  first-order term is absent before `Tlag + TK0` (a parallel implementation would be detectably
  wrong here).
- `k0ka_linked_derives_transition_matched_rate_and_differs_from_independent_model`: K0KA and
  K0KA* produce materially different concentrations under the fixture Ka values.
- `k0ka_single_dose_has_exactly_one_peak`: runs the single-dose events file, confirms formula
  agreement, and asserts the profile is strictly unimodal after the peak — no double peak.
- `fitted_duration_iiv_sensitivity_matches_nontrivial_finite_difference`: duration IIV sensitivity
  vs a central finite difference.

### Two-dose regression figure

<!-- two-dose-design:start -->
The multi-dose regression figure (`special-absorption-oracle.svg`) uses two doses (100 mg at t=0 h, 60 mg at t=10 h) and 8 observations, and shows two distinct absorption humps, one per dose. This is **correct and
expected behavior**: K0KA uses linear superposition (each dose contributes independently), so
every dose produces its own peak. A second hump in the multi-dose profile is not a bug; it is the
direct consequence of a second dose arriving during the elimination phase of the first.
<!-- two-dose-design:end -->

![MANTRA and independent ODE oracle — two-dose regression](assets/special-absorption-oracle.svg)

### Single-dose Holford-profile figure (issue #102)

<!-- single-dose-design:start -->
`fixtures/mammillary_k0ka_single.events.json` uses a single 100 mg dose with 14 dense observations (t = 0.25 to 24 h) that span the lag phase, zero-order absorption phase, transition at `Tlag + TK0`, first-order peak, and full elimination tail.
<!-- single-dose-design:end -->

The resulting profile is a
smooth **single peak** — the expected shape for a K0KA model, approximating the saturation
absorption behaviour described in Holford et al. (1992). K0KA and K0KA* diverge after the
transition because their first-order rate constants differ (Ka = 0.45 h⁻¹ vs Ka* ≈ 0.743 h⁻¹).

![K0KA single dose — Holford profile](assets/special-absorption-holford.svg)

Production and oracle paths share data types and fixture values, but not scientific algorithms.

