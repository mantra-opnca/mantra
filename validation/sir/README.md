# Iterative SIR uncertainty provider (issue #108)

`mantra sir` / `fit::estimate_sir_uncertainty` / `mantra_sir()` (R) run frequentist
sampling-importance-resampling over the fitted `LaplaceContinuous` objective. Candidates are proposed
in natural parameter space, scored by dOFV against the **fixed fitted mode**, weighted
`exp(-dOFV/2) / q`, and resampled. This is not posterior sampling and makes no NONMEM/FOCEI or PsN
equivalence claim: PsN-associated behaviours exist only as separately named compatibility policies.

![SIR study: resample dOFV curves, df ratios, ESS and the per-iteration proposal-vs-resample df](assets/sir-study.svg)

## Contract

* **Request** (`mantra.sir-request/v1alpha1`): proposal source (`fitted_block_covariance` conventional
  default; `full_observed_geometry` / `expected_product_geometry` explicit alternatives), weight measure,
  resampling (`with_replacement` default; `capped_no_replacement` compatibility), adaptation (`none`,
  documented `weighted_second_moment`, compatibility `resample_box_cox` with optional correlation cap),
  initial inflation (global variance factor and **per-parameter-type SD multipliers** for fixed effects,
  residual and Omega), proposal-width policy, **first-proposal screening**, schedule, stopping rule, seed,
  quantiles, failure tolerance and DKW alpha.
* **Report** (`mantra.sir-report/v1alpha1`): per-iteration proposal/resample dOFV diagnostics, ESS and
  maximum weight (secondary), candidate records with weights, denominators (requested / evaluated /
  successful / outside declared domain / evaluation failed, including rejected screening attempts),
  asymmetry, and `uncertainty`: the final resample as a provider-neutral
  `ParameterUncertaintyReport` (provider `sir`, construction `sampling_importance_resampling`) that
  `simulate`, derived metrics and `decision` consume unchanged, one draw per replicate.
* Direction: probability horizontal, dOFV vertical. The **resample** is adequate when its curve is at or
  below chi-square within the one-sided DKW allowance, computed from `1/(1/n + 1/ESS)` because a SIR
  resample carries importance-sampling noise as well as resampling noise. That forward test cannot detect
  a resample that is far *narrower* than chi-square, so a reverse statistic
  (`significantly_below_chi_square`) is reported and the **proposal** is diagnosed with it: a proposal
  significantly below chi-square is under-dispersed, blocks early stopping, and makes the result
  unqualified.
* ESS is reported but is neither a stopping rule nor a convergence claim.

## Evidence

<!-- study-design:start -->
Fixtures are the qualified #39 populations (48 subjects, block CL/V IIV, D = 8, converged fit, all
subjects evaluated, no boundary diagnostics, eta-SD shrinkage below 20%); the harness refuses to run
otherwise. Full study: 10 seeds x 9 arms x 2 charts on a (1000,200)/(1000,400)/(1000,500) schedule
(`just sir-full`); `just validation` runs a 3-seed 2-iteration smoke slice on (200,50)/(200,100). Every arm shares the fitted
point, normal streams, candidate counts, measure and failure handling; an arm differs only in what its
name says.
<!-- study-design:end -->

<!-- df-intro:start -->
**Per-iteration apparent df (PsN-style).** The empirical df of a sample is `mean(dOFV)`, reported as a
ratio to `D`. Table cells are `proposal df -> resample df (share of seeds with resample below proposal)`.
For every proposal at least as wide as the target the SIR resample has lower apparent df than the proposal
at every iteration (the oracle gates this at >= 90% of seeds per iteration), and the relation reverses for
the under-dispersed control, where the weights pull the resample outward and the proposal never reaches
chi-square (proposal df 0.05). The conventional block-covariance proposal is *not* under-dispersed on these fixtures
(df ratio 1.17 (positive-only), 1.16 (mixed real/bounded) at iteration 1).
<!-- df-intro:end -->

<!-- arm-tables:start -->
### positive_only_well_characterized_oral (D = 8, 48 subjects)

Per-iteration apparent df ratio `mean(dOFV)/D` (mean over seeds) — proposal → SIR resample, and the share of seeds whose resample df is below the proposal's:

| arm | it 1 | it 2 | it 3 |
|---|---|---|---|
| Block cov. + weighted adapt. | 1.17 → 1.03 (100%) | 1.92 → 1.03 (100%) | 2.02 → 1.04 (100%) |
| Block cov., no adapt. | 1.17 → 1.03 (100%) | 1.16 → 1.00 (100%) | 1.15 → 1.00 (100%) |
| Block cov. + PsN-compat policy | 1.17 → 0.95 (100%) | 1.06 → 0.92 (100%) | 0.99 → 0.90 (100%) |
| Full observed geometry | 1.16 → 1.02 (100%) | 2.03 → 1.02 (100%) | 2.10 → 1.05 (100%) |
| Expected-product geometry | 1.17 → 1.02 (100%) | 2.01 → 1.02 (100%) | 2.08 → 1.05 (100%) |
| Under-dispersed (control) | 0.05 → 0.14 (0%) | 0.05 → 0.15 (0%) | 0.05 → 0.15 (0%) |
| Under-dispersed + inflation | 0.05 → 0.14 (0%) | 1.15 → 1.00 (100%) | 1.14 → 1.00 (100%) |
| Under-dispersed + first-proposal screening | 1.29 → 1.08 (90%) | 1.29 → 1.01 (90%) | 1.27 → 1.01 (90%) |
| Omega SD x1.5 | 2.95 → 1.07 (100%) | 2.84 → 1.06 (100%) | 2.83 → 1.06 (100%) |

Final-iteration summary over seeds:

| arm | resample adequate | final df ratio [min, max] | proposal under-dispersed | mean ESS | mean max weight |
|---|---|---|---|---|---|
| Block cov. + weighted adapt. | 100% | 1.04 [0.99, 1.09] | 0% | 310 | 0.034 |
| Block cov., no adapt. | 100% | 1.00 [0.92, 1.09] | 0% | 186 | 0.057 |
| Block cov. + PsN-compat policy | 100% | 0.90 [0.85, 0.97] | 70% | 207 | 0.052 |
| Full observed geometry | 100% | 1.05 [1.01, 1.08] | 0% | 309 | 0.035 |
| Expected-product geometry | 100% | 1.05 [1.02, 1.08] | 0% | 310 | 0.035 |
| Under-dispersed (control) | 100% | 0.15 [0.11, 0.22] | 100% | 11 | 0.424 |
| Under-dispersed + inflation | 100% | 1.00 [0.92, 1.05] | 0% | 184 | 0.058 |
| Under-dispersed + first-proposal screening | 100% | 1.01 [0.93, 1.10] | 20% | 213 | 0.051 |
| Omega SD x1.5 | 90% | 1.06 [1.02, 1.21] | 0% | 378 | 0.019 |

### mixed_real_bounded_well_characterized_oral (D = 8, 48 subjects)

Per-iteration apparent df ratio `mean(dOFV)/D` (mean over seeds) — proposal → SIR resample, and the share of seeds whose resample df is below the proposal's:

| arm | it 1 | it 2 | it 3 |
|---|---|---|---|
| Block cov. + weighted adapt. | 1.16 → 1.02 (100%) | 1.93 → 1.03 (100%) | 2.07 → 1.04 (100%) |
| Block cov., no adapt. | 1.16 → 1.02 (100%) | 1.16 → 0.98 (100%) | 1.15 → 1.01 (100%) |
| Block cov. + PsN-compat policy | 1.16 → 0.95 (100%) | 1.06 → 0.92 (100%) | 0.99 → 0.90 (100%) |
| Full observed geometry | 1.16 → 1.02 (100%) | 2.01 → 1.02 (100%) | 2.08 → 1.04 (100%) |
| Expected-product geometry | 1.17 → 1.00 (100%) | 2.01 → 1.02 (100%) | 2.12 → 1.04 (100%) |
| Under-dispersed (control) | 0.05 → 0.14 (0%) | 0.05 → 0.15 (0%) | 0.05 → 0.15 (0%) |
| Under-dispersed + inflation | 0.05 → 0.14 (0%) | 1.15 → 0.99 (100%) | 1.14 → 1.01 (100%) |
| Under-dispersed + first-proposal screening | 1.22 → 1.01 (100%) | 1.22 → 1.00 (100%) | 1.20 → 1.00 (100%) |
| Omega SD x1.5 | 2.95 → 1.07 (100%) | 2.84 → 1.07 (100%) | 2.83 → 1.06 (100%) |

Final-iteration summary over seeds:

| arm | resample adequate | final df ratio [min, max] | proposal under-dispersed | mean ESS | mean max weight |
|---|---|---|---|---|---|
| Block cov. + weighted adapt. | 100% | 1.04 [0.98, 1.09] | 0% | 315 | 0.033 |
| Block cov., no adapt. | 100% | 1.01 [0.92, 1.07] | 0% | 185 | 0.058 |
| Block cov. + PsN-compat policy | 100% | 0.90 [0.85, 0.94] | 60% | 190 | 0.056 |
| Full observed geometry | 100% | 1.04 [0.97, 1.08] | 0% | 318 | 0.033 |
| Expected-product geometry | 100% | 1.04 [0.97, 1.09] | 0% | 319 | 0.034 |
| Under-dispersed (control) | 100% | 0.15 [0.11, 0.22] | 100% | 11 | 0.424 |
| Under-dispersed + inflation | 100% | 1.01 [0.90, 1.07] | 0% | 183 | 0.059 |
| Under-dispersed + first-proposal screening | 100% | 1.00 [0.92, 1.08] | 30% | 207 | 0.051 |
| Omega SD x1.5 | 90% | 1.06 [1.00, 1.19] | 0% | 384 | 0.018 |
<!-- arm-tables:end -->

### Observations and limits

<!-- observations:start -->
* Weighted second-moment adaptation raises the *next proposal's* df to 1.92-2.07 after iteration 1 (it absorbs the heavy tail of
  the weights) while the resample stays at 1.02-1.04; unadapted reuse of the conventional proposal is
  steadier (proposal 1.15-1.17, resample 0.98-1.03).
* The expected-product proposal is not under-dispersed on either chart (df 1.17 at iteration 1, final mean ESS 310-319 of
  1000, final proposal flagged in 0% of seeds): its fixed block is the linearized marginal law's information (issue #330). While that block was `J^T R^-1 J` at eta = 0, conditional on the random effects, it was under-dispersed and flagged in every seed.
  Full-observed geometry matches the
  conventional block covariance (resample df 1.02-1.05, final mean ESS 309-318 against 310-315 under the same adaptation). Judged on the
  resampled-dOFV and summary criteria, no geometry proposal is *better* than the conventional one.
* The PsN-compatibility arm (capped no-replacement + Box-Cox + correlation cap 0.8) produces a resample
  systematically narrower than chi-square (final df 0.90) and flags its own proposal as under-dispersed in 70% (positive-only), 60% (mixed real/bounded)
  of seeds. That is a property of the named policy as implemented here, and is not compared with PsN
  itself (no versioned direct comparison has been run).
* The under-dispersed control passes the forward at-or-below rule in 100% of seed-iterations (resample df 0.14-0.15) while being
  wrong; only the df ratio, the reverse statistic and the proposal flag expose it. `first_proposal =
  screen_and_inflate` widens the 5% start until the first proposal is not significantly below chi-square
  (df 1.29 (positive-only), 1.22 (mixed real/bounded) at iteration 1), and the `InflateWhenUnderDispersed` width policy recovers by iteration 2 (proposal df 1.15).
  Screening redraws candidates, and all screened candidates stay in the denominators. After screening, 20% (positive-only), 30% (mixed real/bounded)
  of seeds still flag the final proposal, consistent with the DKW test's own false-positive rate at
  alpha = 0.01 across three iterations plus a marginal width.
* Per-type inflation (Omega SD x1.5) puts the first proposal at df 2.95 (well above chi-square) and the
  final resample returns to 1.06; 90% of seeds pass the final-iteration adequacy test.
* Not established: agreement with PsN's SIR; behaviour on sparse or dense-Omega problems; coverage of the
  resample as a confidence region (it is a dOFV-calibrated sample, not a coverage claim).
<!-- observations:end -->

## Simulation from SIR uncertainty is the same command as from geometry uncertainty

The SIR resample is a provider-neutral `ParameterUncertaintyReport`, so nothing in the simulation path is
SIR-specific. Both providers use the identical command shape, with no SIR flag and no unqualified opt-in:

```sh
mantra sir      MODEL FIT_EVENTS --fit-result FIT --request validation/sir/fixtures/simulation.sir-request.json \
                --uncertainty-output sir_uncertainty_parity.json
mantra simulate MODEL EVENTS --replicates 20 --seed 20260901 --parameter-uncertainty-report sir_uncertainty_parity.json
# geometry, for comparison: same `mantra simulate ...` with parameter_uncertainty_source.json
```

`verify_sir_simulation_parity.py` checks both simulations: same output schema and source-provenance keys,
qualified and consumed without opt-in, replicate `i` consumes draw `i` unmodified, every record simulated
once per replicate, and comparable ensemble spread.

<!-- parity:start -->
| provider | draw construction | replicates | records | median prediction CV across replicates |
|---|---|---|---|---|
| geometry | `affine` | 20 | 240 | 0.208 |
| SIR | `sampling_importance_resampling` | 20 | 240 | 0.190 |
<!-- parity:end -->

The SIR request needs `resamples` equal to the replicate count (the same exactly-N contract every
provider has). R does the same through `mantra_sir()` then `mantra_sir_uncertainty_report()` then
`mantra_simulate_uncertainty()`.

## Occasion-level fits and held parameters (issue #237)

`mantra sir` reads a fit of any structure SIR supports (`estimate_sir_uncertainty_for`).

- **Occasion fits:** a fit of an occasion-level plan runs the same algorithm over the occasion-aware
  field. The proposal is that field's expected block-product information pushed to the natural
  scale, which is the field's only metric, so a request naming another `proposal_source` is refused
  by name. Candidates are scored by the occasion-aware `LaplaceContinuous` objective. The resample
  is reported as an occasion uncertainty report, with Pi among its parameters (`OccasionSirReport`).
- **Group structures:** refused by name.
- **Held parameters:** a parameter held at its value (or a structural zero) owns no coordinate and
  never moves. SIR proposes and weighs over the estimated parameters and puts each constant back,
  at its fitted value, in every point it reports. An occasion plan needs this because its one
  subject block is dense, so independent effects are held covariances. A replicated, derived,
  correlation-held or simplex-reference parameter is still refused.
- **Unchanged:** a model with nothing held runs exactly as before.

`crates/mantra-fit/tests/uncertainty_ensemble.rs` checks this on the MIE crossover analogue
(`validation/mie_bioequivalence/fixtures`: 24 subjects, IIV with its covariances held at zero, IOV
on `F`):

- the resample is bitwise the same on one and four threads (the recorded runtime policy aside);
- an observed-Hessian proposal is refused by name;
- every draw becomes a complete plan whose joint chart point, Pi included, is the draw's own.

## Where the mode searches start (issue #480)

SIR searches every subject's conditional mode at every candidate. By default each search starts
cold, as every other evaluation of a new parameter point does. A request may declare another start:

```json
{"schema_version": "mantra.sir-request/v1alpha1", "mode_search_start": "fitted_modes"}
```

`mantra sir --mode-search-start fitted-modes` (or `cold`) sets the same field in place of the
request's. A bioequivalence design's SIR arm declares it in its `provider.request`. The field is
absent from a request and a report under the default, so their bytes and hashes are the ones they
had before the option existed.

- **What it does:** every search, at the fitted point and at every candidate, starts at the
  block's own mode in the fit result. A block is a subject, or a class of a subject under a
  population mixture. A candidate never starts from another candidate's mode, so the result does
  not depend on the order or on the thread count.
- **What it keeps:** the stopping rule, the candidates, the weights and the qualification rules.
- **What can differ:** each dOFV is read at a mode reached from another side, so it agrees with the
  cold run's to the search's tolerance and not to the bit. A log weight close to a resampling
  boundary can then select another candidate.
- **Several modes:** where a subject's conditional distribution has more than one mode, the start
  can decide which one is found, and the two runs can then differ by whole units of dOFV. A cold
  search of a plan with a hidden chain compares several starts and keeps the lowest mode (issue
  #386); a search from a fitted mode is one search. Keep `cold` for such a model, or compare both.
  An ordinary model can have such subjects far from its fit: on the 48-subject oral fixture none of
  800 candidates differed at one and four times the proposal's variance, and 3 of 400 did at sixteen
  times, by 21 to 420 units, all more than 1,100 units of dOFV out, where a candidate weighs nothing.
  Neither start always found the lower mode there.
- **What the report states:** `mode_starts` gives the start, how many blocks used their fitted
  mode, and each block that started cold with the reason: the fit reports no mode for it, or its
  mode is not finite. A fitted mode so far out that the engine does not start there (`2^26` prior
  standard deviations) is counted as fitted, and its search starts at the prior mean.

`crates/mantra-fit/tests/sir_mode_search_start.rs` holds it on a single-level and an occasion-level
fit: the same candidates, dispositions and dOFVs (to `1e-6`, or `1e-8` of the value) near the fit and
over 40 units of dOFV from it; the far candidates above; the same bytes on one and four threads; the fallback; and a
hidden-chain subject whose two modes the start decides between.

## Independent oracle

`validation/scripts/verify_sir_oracle.py` (NumPy/SciPy) re-derives from the retained candidates, sharing
no production algorithm: proposal draw (Cholesky of the recorded covariance and Box-Cox back-transform),
weights, normalization, ESS, resampling law (`E[w_selected] = sum w^2`), capped no-repeat, the weighted
second-moment and Box-Cox/correlation-cap updates, screening progression, both dOFV directions, the
ESS-aware DKW allowance, summaries (variance, quantiles, RSE, covariance), denominators, and one draw per
replicate in the CLI simulation. It was mutation-tested: perturbing a log weight, a proposal covariance,
a resampled index, a dOFV value, a draw, ESS, a failed-candidate weight, a summary variance, or the
under-dispersion flag each fails it. **Not re-derived:** the `LaplaceContinuous` objective itself (no
independent NumPy Laplace implementation exists in this repository); dOFV is taken from the production
objective and checked for consistency and against chi-square only.

## Reproduce

```sh
just sir-full        # on demand
just validation      # includes the smoke slice
```
