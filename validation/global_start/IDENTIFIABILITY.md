# Identifiability gate of the global-start mechanistic fixtures

Issue #306, stage C8. Before any search arm runs on a mechanistic fixture, the fixture passes three
checks plus a recovery check, and the results are committed with it. This page states, per fixture,
what was checked, what was found, and what was changed to pass. Fixtures, designs and the commands
that regenerate everything are in [`fixtures/README.md`](fixtures/README.md). The verdict the
comparison harness reads, with the SHA-256 of every fixture file, is
[`reports/identifiability_gate.json`](reports/identifiability_gate.json).

| fixture | structural (cited) | local, at the design | ambiguity probe | recovery from the truth | gate |
|---|---|---|---|---|---|
| `full_tmdd` | identifiable (rank 6 of 6) | truth identified; 9 of 32 audited points weakly informed, none null, all justified | 64 of 64 starts back to the truth | converged, qualified, max \|z\| 2.69 | **pass** |
| `tcl_viral` | identifiable with T0 fixed (rank 5 of 5) | truth identified; 29 of 33 audited points are exceptions (14 null), all justified | one alternative: the decay-rate exchange, joins the basin set | converged, qualified, max \|z\| 1.76 | **pass** |
| `tcl_viral_censored` | as `tcl_viral` | Monte Carlo: truth and exchange point identified; ensemble as `tcl_viral` under the design approximation | the decay-rate exchange, joins the basin set | converged, qualified, max \|z\| 2.03 | **pass** |
| `emax_turnover` | identifiable (rank 7 of 7) | truth identified; 10 of 33 audited points weakly informed, none null, all justified | one alternative: flip-flop, joins the basin set | converged, qualified, max \|z\| 1.98 | **pass** |

The reference basin set the comparison scores against is therefore `{truth}` for `full_tmdd`,
`{truth, decay_rate_exchange}` for both viral fixtures and `{truth, flip_flop}` for `emax_turnover`.
Each basin's values are in `identifiability_gate.json`.

## How the checks are run

**1. Structural, cited.** MANTRA reserves "structurally identifiable" for a method it does not
implement ([`docs/identifiability.md`](../../docs/identifiability.md)), so this check is external
evidence, never a MANTRA result. Each fixture cites the published analysis of its model. Beside the
citation, `generate_fixtures.py structural` runs a Lie-derivative (Taylor-series) rank test in SymPy
1.14 on the fixture's exact parameterization, outputs and initial states (Pohjanpalo 1978; the
observability-identifiability rank criterion, Villaverde et al. 2016). The Taylor coefficients of
every output at t = 0, one initial state per dose level, are differentiated with respect to the
parameters. The rank of that Jacobian is computed exactly at a rational point near the truth. Full
rank there is full generic rank, which means local structural identifiability. It says nothing about
global uniqueness. Input, method and output are in
[`reports/identifiability_structural.json`](reports/identifiability_structural.json), including two
controls: free drug alone for TMDD, and T0 left free for the viral model.

**2. Local, at the design** (`mantra identifiability`, issue #61), at the truth with a declared
operator. Requests are written out in full in each `reports/identifiability_<fixture>.json`:

- The operator is `eta_zero_expected_fim` for the uncensored fixtures. The censored fixture uses
  `monte_carlo_expected_fim` (200 replicates, seed 2026103003, 2 SE intervals), which simulates and
  scores the censored records through their tail integral.
- The cutoffs are declared as the repository's defaults: null at `1e-10` and weak at `1e-4` of the
  largest eigenvalue. The resolved absolute values are in each point's spectrum.
- The point audit is a scrambled Sobol' ensemble of 32 points, seed 2026103001, inside the
  comparison's search box. The box is ±log(10) around the truth in every structural log-chart
  coordinate, which is chart radius `2.302585`. Each fixture with a known discrete alternative also
  audits that alternative as an explicit point.
- For the censored fixture, the Monte Carlo operator is evaluated at the truth and at the exchange
  point only. One point costs about 90 s, and an 8-point ensemble had not finished after 13 minutes,
  so a 32-point Monte Carlo ensemble was not run. The 32-point audit of that fixture is the same
  ensemble under `eta_zero_expected_fim` with `censoring: treat_as_observed_design_approximation`.
  That design approximation is named in its run label and in the report.

An audited point that is not `locally_identified_at_tested_points` is an **exception**. Each exception
is named in the report with:

- its chart offset from the truth;
- its null and weak directions, with their loadings;
- the mechanistic regime it lies in, with the derived quantities that place it there;
- its distance from the data: the RMS over the design's records of
  `(prediction - truth's prediction) / residual SD at the truth`, at eta = 0, computed with
  `mantra simulate --no-random-effects --no-residual-noise`.

The exception rule is declared in the report. An exception is **justified** when that distance is at
least 1 residual SD. Such a point is in a region the data rule out, and its flat directions only say
where a search will struggle. An exception that predicted the design within a residual SD would be a
near-equivalent region the data could not tell from the truth, and it would fail the check. So would
a failed or indeterminate evaluation. The check passes when the truth is locally identified under
every operator run and every exception is justified.

**3. Global ambiguity probe** (#61's `ambiguity_probe`). The probe runs 64 Sobol' starts, seed
2026103002, in the same ±log(10) box. The inner solver is Levenberg–Marquardt. The equivalence
tolerance is 0.01 residual SD (RMS), with minimum separation 0.5, cluster radius 0.1, barrier ratio 5,
300 iterations and 40 dense verification points per subject. A `connected_continuum` fails the check.
A separated alternative passes only when it is explained by a declared discrete symmetry of the
fixture (`KNOWN_SYMMETRIES` in the script, each a closed-form map from the truth) and lies inside the
box. It then joins the reference basin set. An unexplained alternative, or one on the box boundary,
fails the check and changes the design.

**Recovery.** `mantra fit MODEL EVENTS` starts from the package values, which are the truth, with the
default `LaplaceContinuous / Rtr` and the default uncertainty report. The check passes when all of
these hold:

- the fit converged;
- the report is qualified (#106);
- the metric has full numerical rank and is positive definite with no ridge
  (`effective_relative_ridge = 0`, one attempt);
- every chart coordinate lies within 3 of its own standard errors of the truth.

The truth of an Omega coordinate is the log-Cholesky factor of the true covariance. The fit estimates
the full 2×2 or 3×3 block, so each off-diagonal coordinate has truth 0. Fit, estimates and summary are
in `reports/recovery_<fixture>.json`.

## Full TMDD (`full_tmdd`)

**Model.** This is the full model of Mager & Jusko (2001): free drug `C`, free target `R` and complex
`RC`, with `C(0) = dose` and `R(0) = R0 = KSYN/KDEG`. Amounts are in nmol with V = 1, so an amount is a
concentration in nM, and time is in h.

- Parameters: `KEL, KON, KOFF, KSYN, KDEG, KINT`.
- Random effects: exponential IIV on `KEL` and `KSYN`, with ω² = 0.09 each.
- Endpoints (#46), each with its own proportional error of 0.1 and each record naming its endpoint:
  free drug `C` (`FREE_DRUG`) and total target `R + RC` (`TOTAL_TARGET`, an output port).
- Truths: the stepper-default ladder's (`validation/generic_ode_stepper_default`) at its kon = 1 rung,
  `KEL 0.1, KON 1, KOFF 0.2, KSYN 2, KDEG 0.2, KINT 0.1`. That gives R0 = 10 nM and KD = 0.2 nM, and the
  solver behaviour at kon = 1 is already documented there. The rung kon = 10 was not chosen. There,
  binding equilibrates in about 0.01 h, before any realistic first sample, and the design could not
  resolve `KON` apart from `KOFF` (the QSS collapse).

**Design.** There are 30 subjects in three IV bolus arms of 10:

- 3 nmol: below R0, where target-mediated elimination dominates;
- 30 nmol: a few times R0, where the target saturates and recovers;
- 300 nmol: saturating, with linear elimination over most of the profile.

Samples are taken at 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 12, 24, 36, 48, 72, 96, 120 and 168 h. The
first samples resolve the binding phase. Total target is sampled at every time, through the recovery
to baseline. Free drug is sampled only while the typical subject's free drug stays above about
1e-3 nM: through 36, 48 and 96 h by arm. Below that level the terminal phase sat at 1e-9 nM, under the
solver's absolute tolerance (1e-10) and beyond any assay. That gives 850 observations. The data come
from `mantra simulate --seed 2026103061`.

**Structural.** Gibiansky et al. (2008) and Peletier & Gabrielsson (2012) show that the full TMDD
parameters are identifiable from free drug when the doses span the linear, saturating and recovery
regimes and the binding phase is sampled. With less, the model collapses toward its QSS or
Michaelis–Menten approximations. The SymPy rank is 6 of 6 for both outputs. The control, free drug
alone, is also rank 6, so the second endpoint is a practical choice, not a structural need.

**Local.**

- At the truth, all 6 directions are informed, with smallest/largest eigenvalue `6.3e-3`.
- 9 of the 32 audited points are weakly informed and none is null. Their distance from the data is
  21 to 809 residual SD, median 72, so all 9 are justified.
- Three of them are in the rapid-binding regime, with `kon R0 x 0.05 h >= 5`: kon·R0 is 263 to
  596 per hour there. Their weak direction is `log KON + log KOFF` with equal loadings (0.71, 0.71),
  which is KD held fixed while the binding rate is free. This is the QSS limit that Gibiansky et al.
  describe. A search that lands there is the failure mode the issue asks to measure.
- At the other six, one pathway is nearly inactive at that corner of the box, for example `KEL` where
  R0 is 95 nM. The weak direction is that single coordinate.

**Probe.** All 64 starts converged back to the truth, and no alternative or continuum was found.

**Recovery.** The fit converged in 7 iterations and 6 s, and the report is qualified (condition number
8.5e3). The largest deviation is |z| = 2.69 at `log PROP_C` (0.090 for a truth of 0.1). Every other
|z| is at most 1.75. The RSEs are 0.5–6.8 % on the six rate constants.

**Changes made to pass.** None after the first gate run. In the design phase, before the gate, free
drug sampling was cut off per arm as above. The residual errors are 0.1, where the stepper ladder used
0.05, and the second endpoint is this fixture's own.

## Target-cell-limited viral dynamics (`tcl_viral`, `tcl_viral_censored`)

**Model.** This is Baccam et al. (2006), after Perelson et al. (1996): `dT/dt = −βTV`,
`dI/dt = βTV − δI`, `dV/dt = pI − cV`. The observation is log10 V with additive error 0.25 log10.
Time is in days, and V is in TCID50/mL, carried as a plain number. Random effects: exponential IIV on
β and δ, with ω² = 0.09 each. The truths are of the order of Baccam's influenza estimates. They are
design truths, not a reproduction of that paper:

- β = 2.7e-5;
- δ = 4.0 /d;
- p = 1.2e-2, so PT0 = p·T0 = 4.8e6;
- c = 3.0 /d;
- V0 = 0.093.

That gives R0 = βpT0/(δc) = 10.8 and an early growth rate of 7.9 /d.

**Identifiable parameterization, fixed before the campaign.** The output equation is invariant under
`(β, p, T0, I0) → (β/k, p/k, kT0, kI0)`. Viral load alone therefore does not identify β, p and T0
separately (Miao et al. 2011; Guedj, Thiébaut & Commenges 2007).

- **T0 is fixed** at 4e8 cells/mL, a physiological value, as in published practice (Gonçalves et al.
  2020 fix T0 the same way).
- The cell states are written relative to T0, so T0 enters only through `PT0 = p T0`. The estimated
  parameters are `BETA, DELTA, PT0, CLEAR (= c), V0`.
- I(0) = 0 and T(0) = T0 are known.

The SymPy rank is 5 of 5 for this parameterization. The control with T0 estimated as well is
rank 5 of 6, which is the scaling symmetry above. Censoring is a property of the data, not of the
noise-free output, so the censored fixture has the same structural result.

**The decay-rate exchange.** Eliminating T and I gives the input–output equation
`V'' + (δ + c) V' + δ c V = PT0 β V exp(−β ∫V)`. It is symmetric in δ and c. Only the initial slope
`V'(0) = −c V0` tells them apart. In the early linear phase `V = A e^{r1 t} + B e^{r2 t}`, with the
roots of `(r + δ)(r + c) = β PT0` symmetric in δ and c (r1 = 7.9, r2 = −14.9 /d). The slope sets only
the weight of the decaying mode, which falls by `e^{−7.4}` before the first sample at 0.5 d.
Exchanging δ and c and rescaling V0 to `V0 (c + r2)/(δ + r2) = 0.1015` therefore reproduces the
design. The probe found exactly that point:

- δ = 3.000, c = 4.000, V0 = 0.1015, with β and PT0 unchanged;
- design discrepancy 8.4e-7 residual SD, and 2.6e-6 on the dense grid;
- reached by 21 of 64 starts.

This is structurally a distinct point, since the slope separates it, but numerically it is
indistinguishable. As the issue anticipated, **both basins enter the reference basin set**. The
exchange point is also audited explicitly and is locally identified (ratio 3.7e-4 at eta = 0, and
4.0e-2 under the censored fixture's Monte Carlo operator). The two basins are 0.288 chart units apart
in δ and c and are separated by a barrier: the straight segment between them reaches 1.05 residual SD
RMS. A search that reports either has found a reference basin.

**Formulation for the integrator.** This was changed during the gate, and each change is recorded in
the script's comments.

1. The first version carried V as a state. In the ±log(10) box, c up to 30 /d drives V down by
   hundreds of decades. The solver's absolute tolerance then let V cross zero, and 4 of 33 audited
   points failed with `log expression received a non-positive value`. This is correct behaviour by
   MANTRA, not a defect. A per-state tolerance (`--generic-ode-state-atol V=…`) moved the failures
   around (5, 1 and 21 failed points at 1e-16, 1e-30 and 1e-60) without removing them.
2. The viral load is now carried as `W = ln(V / V_REF)`, with `dW/dt = PT0 ι e^{−W} / (I_SCALE V_REF)
   − c` and the observation `(W + ln V_REF)/ln 10`. The grammar requires a non-negative initial state
   (`initial amount for compartment W must be finite and non-negative`), which `ln V0` (−2.4) is not.
   The constant `V_REF = 1e-6 TCID50/mL` keeps `W(0) = ln(V0/V_REF)` positive over the whole box. The
   state may go negative later. That is a property of this formulation, not a parameter.
3. The infected fraction starts near 1e-7, where the default absolute tolerance (1e-10) is a 1e-3
   relative error. In the log formulation that error reached the prediction at 1e-5 log10. The Rtr
   fit then stalled on objective noise and did not converge in 30 iterations, while the V-state
   formulation converged in 7. The infected cells are therefore counted per million baseline target
   cells (`I_SCALE = 1e6`).

Against a SciPy Radau oracle (rtol 1e-13), the predictions are now within 7.6e-7 log10, against
4.3e-6 for the V-state model. The recovery fit converges in 6 iterations and about 5 s.

**Design.** There are 30 untreated subjects, sampled at 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8 and
10 d, which gives 360 records. The data come from `mantra simulate --seed 2026103062`.

- `tcl_viral` keeps every simulated value as observed, as an assay without a quantification limit
  would. That makes the `first_order_gaussian` search objective admissible.
- `tcl_viral_censored` writes every value below LLOQ = 0.5 log10 as a `censored_observation`. That
  censors 93 of 360 records (26 %), early on day 0.5 and late from day 7. It uses the same simulation,
  so the two variants differ only in the record treatment.

**Local.**

- At the truth, all 5 directions are informed under `eta_zero_expected_fim` (ratio 4.2e-4). Under
  the censored fixture's Monte Carlo operator the ratio is 1.2e-2.
- **29 of the 33 audited points are exceptions**: 14 null and 15 weak. Only 4 Sobol' points are
  locally identified. All 29 are justified: they are 2.6 to 114 residual SD from the data, median 17.
- **No outbreak** (R0 ≤ 1), 5 points: V only decays, and β and PT0 enter mostly as their product.
- **Slow outbreak** (growth below 1 /d), 3 points: the target-cell depletion that separates β from
  PT0 is barely reached.
- **Peak before the first sample** (growth × 0.5 d ≥ 10), 6 points: V0 is not seen, so the null
  direction is `log V0`.
- **Outbreak within the design**, 15 points: mostly weak along the `(−β, δ, PT0)` combination, at
  ratios from 1e-5 to 1e-4.

Across the ±log(10) box, R0 ranges from 1e-3 to 1e5. The weak direction persists at ±log(3) and at
±log(2). A radius scan made during the gate, on the formulation before the infected-cell scaling (step
3 above), put 23 of 32 and 16 of 32 points below the weak cutoff there. So the viral search box is mostly flat in some direction, and a search will struggle there.
That is the fixture's measured difficulty, not something it hides. A narrower box would not remove
it.

**Probe.** 18 starts reached the truth and 21 the exchange basin. 25 did not converge (16 at
`max_iterations`, 9 with `damping_exhausted`) and none failed. The non-converged starts are in the
deficient regions above, so the probe's recall is limited there. That is stated, not hidden. The
censored run gave 19, 19 and 26, with the same alternative.

**Recovery.**

- `tcl_viral` converged in 6 iterations and about 5 s, qualified (condition number 664). The largest
  deviation is |z| = 1.76 at `log PT0`, and the RSEs are 1–14 % on the five structural parameters.
- `tcl_viral_censored` converged in 6 iterations and about 5 s, qualified (condition number 265). The
  largest deviation is |z| = 2.03 at the residual SD, and the RSEs are 3–17 %.

## Emax turnover (`emax_turnover`)

**Model.** Oral one-compartment PK with first-order absorption drives an indirect response with
Emax-stimulated loss (Dayneka, Garg & Jusko 1993, model IV):

`dR/dt = KOUT R0 − KOUT (1 + EMAX C/(EC50 + C)) R`, with `R(0) = R0` and `C = A_central / V`.

- Parameters: `KA, CL, V, R0, KOUT, EMAX, EC50`.
- Random effects: exponential IIV on CL, V and R0, with ω² = 0.09 each.
- Endpoints: `CONCENTRATION` (an output port, proportional error 0.1) and `RESPONSE_OBS` (the response
  state, proportional error 0.05).
- Truths: `KA 0.5 /h, CL 1 L/h, V 10 L, R0 100, KOUT 0.2 /h, EMAX 3, EC50 2 mg/L`.

**Design.** There are 30 subjects in three oral arms of 10, at 10, 50 and 250 mg. The typical Cmax is
about 0.33, 1.7 and 8.4 × EC50, so the concentration range spans EC50. Both endpoints are sampled at
0.5, 1, 2, 4, 6, 8, 12, 16, 24, 36, 48 and 72 h, which gives 720 observations. The data come from
`mantra simulate --seed 2026103063`.

**Structural.** The structural identifiability of turnover models driven by an observed exposure is
analysed for this class by Janzén et al. (2016). The SymPy rank for this parameterization, with
concentration and response observed over three doses, is 7 of 7.

**Changes made to pass.** The first gate run used `KA = 1.0` (KA/k = 10). The probe then found the
flip-flop partner (`KA' = k = 0.1`, `V' = CL/KA = 1`) exactly on the corner of the ±log(10) box,
reached by 14 of 64 starts with design discrepancy 5.5e-7 residual SD. A basin the box cuts in half
cannot score a search. **`KA` was changed to 0.5**, so KA/k = 5 and the partner (`KA' = 0.1`,
`V' = 2`) lies a factor of 5 inside the box. The probe check was also made to fail any alternative on
the box boundary. That first run's report is not kept. Its numbers are as quoted.

**Local.**

- At the truth, all 7 directions are informed (ratio 2.1e-3).
- The flip-flop partner, audited explicitly, is locally identified (ratio 4.7e-3).
- 10 of the 32 Sobol' points are weakly informed and none is null. All 10 are justified, at 10.8 to
  603 residual SD from the data. Their weak directions are mostly the `(EMAX, EC50)` pair, plus
  `KOUT`, `KA` or `V` alone at corners where that pathway is barely seen.

**Probe.** 47 starts went to the truth and 17 to the flip-flop partner (`KA 0.1, V 2.0`, everything
else unchanged; discrepancy 4.7e-7 residual SD; 1.6 chart units away). None failed or stalled. The
response is driven by the concentration alone, so it cannot break the flip-flop either. Both basins
enter the reference basin set, like S3's flip-flop pair.

**Recovery.** The fit converged in 9 iterations and about 5 s, qualified (condition number 261). The
largest deviation is |z| = 1.98 at `log PROP_R`, and the RSEs are 1.6–5.7 % on the structural
parameters.

## Provenance and cost

The gate ran at `head` `fc09d010…`, recorded in `identifiability_gate.json`, with these files not yet
committed. Rerun it on a clean tree after committing (`fixtures/README.md`).

Wall times on a 14-core machine:

| fixture | gate wall time | of which |
|---|---|---|
| `full_tmdd` | 28 s | identifiability 21 s, fit 6 s |
| `tcl_viral` | 34 s | identifiability 28 s, fit 5 s |
| `tcl_viral_censored` | 323 s | Monte Carlo 197 s, design-approximation run 120 s, fit 5 s |
| `emax_turnover` | 14 s | identifiability 9 s, fit 5 s |

The structural stage takes about 8 s and the fixture stage under a second. The whole gate takes about
6.6 minutes.

## References

- Baccam P, Beauchemin C, Macken CA, Hayden FG, Perelson AS. Kinetics of influenza A virus infection in humans. *J Virol* 2006;80:7590–7599.
- Dayneka NL, Garg V, Jusko WJ. Comparison of four basic models of indirect pharmacodynamic responses. *J Pharmacokinet Biopharm* 1993;21:457–478.
- Gibiansky L, Gibiansky E, Kakkar T, Ma P. Approximations of the target-mediated drug disposition model and identifiability of model parameters. *J Pharmacokinet Pharmacodyn* 2008;35:573–591.
- Gonçalves A, Bertrand J, Ke R, et al. Timing of antiviral treatment initiation is critical to reduce SARS-CoV-2 viral load. *CPT Pharmacometrics Syst Pharmacol* 2020;9:509–514.
- Guedj J, Thiébaut R, Commenges D. Practical identifiability of HIV dynamics models. *Bull Math Biol* 2007;69:2493–2513.
- Janzén DLI, Bergenholm L, Jirstrand M, et al. Parameter identifiability of fundamental pharmacodynamic models. *Front Physiol* 2016;7:590.
- Mager DE, Jusko WJ. General pharmacokinetic model for drugs exhibiting target-mediated drug disposition. *J Pharmacokinet Pharmacodyn* 2001;28:507–532.
- Miao H, Xia X, Perelson AS, Wu H. On identifiability of nonlinear ODE models and applications in viral dynamics. *SIAM Rev* 2011;53:3–39.
- Peletier LA, Gabrielsson J. Dynamics of target-mediated drug disposition: characteristic profiles and parameter identification. *J Pharmacokinet Pharmacodyn* 2012;39:429–451.
- Perelson AS, Neumann AU, Markowitz M, Leonard JM, Ho DD. HIV-1 dynamics in vivo. *Science* 1996;271:1582–1586.
- Pohjanpalo H. System identifiability based on the power series expansion of the solution. *Math Biosci* 1978;41:21–33.
- Villaverde AF, Barreiro A, Papachristodoulou A. Structural identifiability of dynamic systems biology models. *PLoS Comput Biol* 2016;12:e1005153.
