# PMX-CovEval, ported (issue #318)

**Maturity: research.** This is Stage 8 of #318: PMX-CovEval (Karlsen et al. 2026, CPT:PSP
15:e70278), ported as a benchmark contract. Its 127 scenario ids, datasets, truth table and named
metrics are kept as they are, and MANTRA's inputs are derived from them. `docs/postre.md` section 11
is the decision record. The locked run is Stage 9.

## The pin

Upstream is `sanofi-public/PMX-CovEval` (MIT) at commit `4ace651b`. `pin.json` records:
- the commit and the licence text;
- the sparse paths the port reads;
- the SHA-256 of each of its 1,021 files.

`fetch_pmx_coveval.py` checks those paths out into the git-ignored `.cache/pmx_coveval/<commit>`.
It refuses a checkout with a missing file, an extra file or a changed hash.
- `--source PATH` clones from a local mirror.
- `PMX_COVEVAL_SOURCE` sets the same for every script.

Nothing of upstream is committed, and upstream is never modified.

Upstream's state at the pin:
- Its reference results, `benchmark.csv`, were deleted as corrupted and are not at this commit.
- No NONMEM output (`.lst`/`.ext`) and no metric script is published. The metrics are the README's
  one-line descriptions.
- The Monolix projects (670 MB, no results) and the appendix's figures are not fetched.

## The transforms

`pmx_coveval_port.py` writes `transforms/<scenario>.{model,binding}.json` and `ledger.json` from the
pinned files. Its default mode fails when a committed transform differs from what it generates.

- **Dataset.** `derived_dataset` makes two changes, and nothing else:
  - NONMEM's `.` becomes an empty cell. ADDL's empty cell is zero repeats, and the binding refuses
    `.`.
  - An `ORDER` column holds each row's position in the file. NONMEM takes the records at one time in
    file order, so an observation written before its dose is a trough.
- **Binding.** The ADDL/II repeats are expanded as explicit dose records (issue #364). CMT 1 is the
  depot's extravascular dose. Every baseline covariate is a declared time-invariant covariate: the
  twelve continuous ones in their units, and the six 0/1 or 1/2 codes as categorical levels.
  `TIMEVARCLCR` is a declared series.
- **Base model.** Each is transcribed from upstream's `BM_NONMEM/<scenario>.mod`:
  - the same parameters and initial estimates;
  - a log-normal effect on each parameter upstream gives one;
  - upstream's `$OMEGA` records as a block-diagonal structure, so a diagonal record's covariances are
    structural zeros, as in NONMEM;
  - the proportional error at `sqrt(SIGMA)`.

  By family:
  - strm_1 is `one_compartment_linear`.
  - strm_2 is a two-compartment `mammillary_linear` with one depot.
  - strm_3 (Michaelis-Menten) and strm_4 (first-order plus Michaelis-Menten elimination) are
    `generic_ode`s observed through a concentration output.

  Upstream's `IPREDADJ` floor applies only at a zero prediction. Every observation is after a dose,
  so it is never reached.
- **Truth.** Each true parameter–covariate pair and its form (`exp`, `lin`, `pow`, `emax`) comes
  from `scenario_table.csv`. The elimination target is CL, or VMAX on strm_3.

<!-- ledger:start -->
| family | scenarios | PostRe in scope | PostRe unsupported (named) |
|---|---:|---:|---:|
| strm_1: one compartment, oral | 1 | 1 | 0 |
| strm_2: two compartments, oral | 124 | 115 | 9 |
| strm_3: two compartments, Michaelis-Menten | 1 | 1 | 0 |
| strm_4: two compartments, first-order + MM | 1 | 1 | 0 |
| all | 127 | 118 | 9 |
<!-- ledger:end -->

PostRe is out of scope where a true pair is on the time-varying `TIMEVARCLCR`: #318 refuses series
covariates by name. The three time-varying-data scenarios whose truth is on baseline CLCR stay in
scope.

<!-- truth:start -->
| true form | pairs |
|---|---:|
| emax | 9 |
| exp | 239 |
| lin | 39 |
| pow | 9 |

| true pairs | scenarios |
|---|---:|
| 0 | 3 |
| 1 | 27 |
| 2 | 46 |
| 3 | 39 |
| 4 | 6 |
| 6 | 6 |
<!-- truth:end -->

## Fixed-parameter commutability

`pmx_coveval_commutability.py` predicts each subject's concentration at every observation, at
upstream's true individual parameters (`appendix/ind_params`), twice:
- **MANTRA**, through the scenario's binding and base model, with each individual parameter read from
  its true value bound as a covariate (`mantra simulate --no-random-effects --no-residual-noise`);
- **an oracle that shares nothing with it**: SciPy's LSODA on upstream's three-state ODE, read from
  the raw upstream CSV, which expands the ADDL doses itself and takes records at one time in file
  order.

It also gives the proportional residuals `DV / prediction - 1` of upstream's own simulated
observations. Their median and robust spread (IQR / 1.349) are upstream's (0 and 0.2) only where
MANTRA and the oracle read the events as upstream's simulator did. The renderer refuses a relative
difference above 1e-6, a robust spread more than 0.02 from 0.2, or a median more than 0.02 from 0.

<!-- commutability:start -->
| scenario | observations | max rel. diff. | median rel. diff. | max at rtol 1e-11 | residual median | residual robust SD | residuals beyond 1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `strm_1_statm_2_covm_3_clint_pooled_covs_unchanged` | 3085 | 3.2e-10 | 7.9e-14 |  | 0.010 | 0.201 | 3 |
| `strm_2_statm_2_covm_3_clint_pooled_covs_unchanged` | 3085 | 1.0e-10 | 6.8e-14 |  | 0.010 | 0.200 | 0 |
| `strm_2_statm_2_covm_3_clint_phase1_covs_unchanged` | 1591 | 8.9e-11 | 2.4e-13 |  | 0.011 | 0.208 | 0 |
| `strm_3_statm_2_covm_3_clint_pooled_covs_unchanged` | 3085 | 1.4e-07 | 1.0e-08 | 1.7e-08 | -0.004 | 0.203 | 0 |
| `strm_4_statm_2_covm_3_clint_pooled_covs_unchanged` | 3085 | 1.1e-07 | 6.1e-09 | 1.1e-09 | 0.003 | 0.204 | 0 |
<!-- commutability:end -->

- **The closed forms agree with the oracle to the oracle's own tolerance.** Strm_1 and strm_2 are
  within 3e-10, relative.
- **The two `generic_ode` families differ by about 1e-7.** That is the integrator's default
  tolerance: at `--generic-ode-rtol 1e-11` the largest difference falls to 2e-8 and 1e-9.
- **Upstream's data were simulated with these event semantics.** The median residual is about 0.01
  and the robust spread 0.20–0.21 on every family.
- **Strm_1 has three residuals beyond 1.** Two subjects' last records, 672 and 720 hours after their
  last dose, are predicted near 1e-11 mg/L. Upstream's simulated values there are far above that,
  which looks like the floor of upstream's own solver. They are listed in the report.

Run `just on-demand pmx-coveval-commutability` (about 1.5 minutes after the fetch).

## The stratified run (Stage 9)

Eleven scenarios, chosen by the owner, from the three phase-1 designs (83 subjects) and the pooled
data (637 subjects). Each is fitted once as its base model, and then every method selects from the
same dictionary of 54 (covariate, parameter) pairs (`docs/postre.md` section 11):
- **SCM:** stepwise covariate modelling by direct `LaplaceContinuous` fits, forward at 3.84 and
  backward at 6.63.
- **Draw stepwise:** the same thresholds on the draw bank. Each subject's individual likelihood is
  importance-sampled once at the base fit and reweighted at every candidate's locations, Omega and
  covariate map. No candidate model is refitted (`docs/postre.md` section 5b).
- **Draw LASSO:** a group LASSO on the same bank, with its penalty chosen by cross-validation.
- **Draw AALASSO:** the adjusted adaptive LASSO on the bank (PsN's procedure), read at the
  cross-validation minimum and, as a second arm, at the one-SE penalty.
- **Draw SCM+, COSSAC-like and SAMBA-like:** the shared covariate searches (`docs/covariate-search.md`)
  with the bank as their backend. The names say "-like": no agreement with PsN or Monolix is claimed.
- **Draw projpred:** projection predictive selection on the bank (`docs/postre.md` section 7c), with a
  Gaussian reference at scale 0.1 or at a cross-validated scale. Each is read twice: the smallest
  size within one standard error of the reference, and of the best size on the path.
- **EBE regression:** a regression of the base fit's modes.
- **Score screen:** the covariate score screen (issue #85).

The upstream columns are the withdrawn COSSAC and covSAMBA results at `580a70e6`, on the columns its
two versions agree on. They are not results of this run, and their "correct model" also requires
the true functional form.

<!-- stratified_headline:start -->
- Draw stepwise selected the same pairs as SCM in 10 of 11 scenarios (it differs on strm_2 phase1 covm_4).
- Exact truth: SCM 9, draw stepwise 9, draw LASSO 2 of 11.
- Wall time over the 11 scenarios: SCM 12.3 h, draw bank and stepwise 0.95 h.
- Run at `34c752b7`; SCM reused from `stratified_6e91ea8e.json` (run at `6e91ea8e`).
<!-- stratified_headline:end -->

![Selections against the truth by method and scenario, and each method's wall time on every scenario](assets/stratified.png)

In the right panel a draw method's time includes the bank it reads, and SCM's times are the reused run's.

Each cell is a method's selection against the truth: `exact`, or the pairs it added (`+`) and missed
(`-`). EBE regression and the score screen are given as counts. A score screen that decided no
candidate is `failed`. On three pooled scenarios one or two flagged virtual subjects supplied more
than the declared 1% of its information, so every candidate was unqualified.

<!-- stratified_selection:start -->
| scenario | truth | SCM | draw stepwise | draw LASSO | EBE regression | score screen | covSAMBA (upstream) | COSSAC (upstream) |
|---|---|---|---|---|---|---|---|---|
| strm_2 phase1 covm_2 | CL~CLCR | exact | exact | exact | +2 | +9 | exact | exact |
| strm_2 phase1 covm_3 | CL~BILIRUBIN, CL~CLCR | exact | exact | -CL~CLCR | +2 | +3 | exact | TPR 0.00, selected none |
| strm_2 phase1 covm_4 | CL~AGE, CL~BILIRUBIN, CL~CLCR | +V~ALT -CL~AGE | -CL~AGE | +V~ALT -CL~AGE -CL~BILIRUBIN -CL~CLCR | +2 -1 | +3 -2 | TPR 0.67, PPV 0.67 | TPR 0.00, PPV 0.00 |
| strm_2 pooled covm_1 | none | exact | exact | exact | +3 | +4 | exact | TPR 0.00, PPV 0.00 |
| strm_2 pooled covm_3 | CL~BILIRUBIN, CL~CLCR | exact | exact | +CL~ALBUMIN +CL~WHITE | +2 | +6 | exact | TPR 0.50, PPV 1.00 |
| strm_1 pooled covm_3 | CL~BILIRUBIN, CL~CLCR | exact | exact | +CL~ALBUMIN +CL~WHITE | +2 | failed | exact | TPR 0.50, PPV 1.00 |
| strm_2 pooled covm_6 | CL~BILIRUBIN, CL~CLCR | exact | exact | +CL~ALBUMIN +CL~OBESE +CL~WEIGHT +CL~WHITE | +2 | +6 | pairs right, form not | TPR 0.50, PPV 1.00 |
| strm_2 pooled covm_12 | CL~BILIRUBIN, CL~CLCR | exact | exact | +CL~ALBUMIN +CL~OBESE +CL~WEIGHT +CL~WHITE | +2 | failed | pairs right, form not | TPR 0.50, PPV 1.00 |
| strm_2 pooled covm_15 | CL~AFRAMER, CL~CLCR | exact | exact | +CL~ALBUMIN +CL~BILIRUBIN +CL~WEIGHT +CL~WHITE | +3 | +8 | TPR 0.50, PPV 1.00 | TPR 0.00, selected none |
| strm_2 pooled covm_24 | CL~BILIRUBIN, CL~CLCR | exact | exact | +CL~ALBUMIN +CL~WHITE | +2 | failed | exact | TPR 0.50, PPV 1.00 |
| strm_2 pooled covm_28 | CL~AGE, CL~BILIRUBIN, CL~CLCR, V~WEIGHT | +V~BMI -CL~AGE -CL~CLCR -V~WEIGHT | +V~BMI -CL~AGE -CL~CLCR -V~WEIGHT | -CL~AGE -CL~BILIRUBIN -CL~CLCR -V~WEIGHT | +3 -3 | +8 -2 | TPR 0.25, PPV 1.00 | TPR 0.25, PPV 1.00 |
<!-- stratified_selection:end -->

The other methods on the draw bank, where the run recorded them (`+` an extra pair, `-` a missed one):

<!-- stratified_more:start -->
| scenario | draw AALASSO | draw AALASSO (one-SE) | draw SCM+ | draw COSSAC-like | draw SAMBA-like | draw projpred (Gaussian 0.1) | draw projpred (Gaussian 0.1, best size) | draw projpred (CV Gaussian) | draw projpred (CV Gaussian, best size) |
|---|---|---|---|---|---|---|---|---|---|
| strm_2 phase1 covm_2 | +CL~BILIRUBIN +KA~WHITE +V~AGE +V~ALP +V~ALT +V~HEIGHT +V~HISP | exact | exact | +V~ALT +V~ASIAN | +V~ALT +V~HISP | -CL~CLCR | exact | -CL~CLCR | exact |
| strm_2 phase1 covm_3 | +KA~WHITE +V~AGE +V~ALP +V~ALT +V~HEIGHT +V~HISP | -CL~CLCR | exact | +V~ALT +V~ASIAN | +V~ALT +V~ASIAN | -CL~BILIRUBIN -CL~CLCR | -CL~BILIRUBIN -CL~CLCR | -CL~BILIRUBIN -CL~CLCR | -CL~BILIRUBIN -CL~CLCR |
| strm_2 phase1 covm_4 | -CL~AGE -CL~BILIRUBIN -CL~CLCR | -CL~AGE -CL~CLCR | -CL~AGE | +V~ALT +V~ASIAN -CL~AGE | +KA~WHITE +V~HISP -CL~AGE | -CL~AGE -CL~BILIRUBIN -CL~CLCR | -CL~AGE -CL~BILIRUBIN -CL~CLCR | -CL~AGE -CL~BILIRUBIN -CL~CLCR | -CL~AGE -CL~BILIRUBIN -CL~CLCR |
| strm_2 pooled covm_1 | +CL~ALBUMIN +CL~BILIRUBIN +CL~WHITE +V~AST | exact | exact | +CL~BILIRUBIN +V~HISP | exact | exact | exact | exact | exact |
| strm_2 pooled covm_3 | +CL~WHITE | +CL~WHITE | exact | +V~HISP | exact | +KA~BMI +V~BMI +V~HISP -CL~CLCR | +KA~AGE +KA~ALP +KA~ALT +KA~ASIAN +KA~BMI +KA~HISP +V~ASIAN +V~AST +V~BMI +V~HISP +V~SEX | exact | +KA~FAT +KA~SEX +V~BMI +V~HISP +V~SCR |
| strm_1 pooled covm_3 | +CL~ALBUMIN +CL~WHITE | +CL~WHITE | exact | +V~FAT +V~HISP | +V~BILIRUBIN | +KA~FAT -CL~CLCR | +KA~ASIAN +KA~FAT +V~OBESE | exact | +KA~FAT +KA~SEX +V~BMI +V~HISP +V~SCR |
| strm_2 pooled covm_6 | +CL~ALBUMIN +CL~WHITE | +CL~ALBUMIN +CL~WHITE | exact | +CL~WHITE +V~HISP | exact | +KA~FAT -CL~CLCR | +KA~ALBUMIN +KA~ALP +KA~ASIAN +KA~FAT +KA~SCR +KA~WHITE +V~AST +V~BMI +V~HISP +V~SEX | +KA~FAT +V~BMI | +KA~FAT +V~BMI +V~HISP +V~SCR |
| strm_2 pooled covm_12 | +CL~ALBUMIN +CL~WHITE +V~AST | +CL~ALBUMIN +CL~WHITE +V~AST | exact | +CL~WHITE +KA~WHITE +V~HISP | +V~AGE +V~HISP +V~SEX | +KA~BMI +V~BMI -CL~CLCR | +KA~BMI +V~BMI +V~HISP -CL~CLCR | +KA~FAT +V~BMI +V~SCR -CL~CLCR | +KA~FAT +V~AST +V~BMI +V~HISP +V~SCR |
| strm_2 pooled covm_15 | +CL~ALBUMIN +CL~BILIRUBIN +CL~WHITE +V~AST | +CL~ALBUMIN +CL~BILIRUBIN +CL~WHITE | exact | +CL~ALBUMIN +CL~WHITE +KA~WHITE +V~HISP | +V~HISP +V~OBESE | +KA~BMI +V~AST +V~OBESE +V~SCR | +KA~AGE +KA~ALBUMIN +KA~BMI +KA~SCR +KA~WHITE +V~AST +V~BILIRUBIN +V~BMI +V~HISP +V~OBESE +V~SCR +V~SEX | exact | +KA~FAT +V~HISP +V~OBESE |
| strm_2 pooled covm_24 | +CL~WHITE | +CL~ALBUMIN +CL~WHITE | exact | +V~HISP | exact | -CL~BILIRUBIN -CL~CLCR | +KA~AGE +KA~ALP +KA~ASIAN +KA~BMI +KA~HISP +KA~SCR +KA~WHITE +V~AST +V~BMI +V~HISP +V~SEX -CL~CLCR | +KA~FAT +V~BMI -CL~CLCR | +KA~FAT +V~AST +V~BMI +V~HISP +V~SCR |
| strm_2 pooled covm_28 | +CL~AFRAMER +CL~ALBUMIN +CL~OBESE +CL~WHITE +V~AST +V~FAT +V~OBESE -CL~CLCR -V~WEIGHT | -CL~AGE -CL~BILIRUBIN -CL~CLCR -V~WEIGHT | +V~BMI -CL~AGE -CL~CLCR -V~WEIGHT | +V~AST +V~FAT +V~HISP +V~OBESE -CL~AGE -CL~CLCR -V~WEIGHT | +V~FAT -CL~AGE -CL~CLCR -V~WEIGHT | -CL~AGE -CL~BILIRUBIN -CL~CLCR -V~WEIGHT | +V~BMI -CL~AGE -CL~BILIRUBIN -CL~CLCR -V~WEIGHT | -CL~AGE -CL~BILIRUBIN -CL~CLCR -V~WEIGHT | +KA~FAT +V~AST +V~BMI +V~HISP -CL~AGE -CL~CLCR -V~WEIGHT |
<!-- stratified_more:end -->

The conventional COSSAC, SAMBA and covSAMBA (issue #365, `mantra search-covariates`): every
structure the search visits is fitted, by a `LaplaceContinuous` refit or by the SAEM stage scored
by importance sampling, and every subject's conditional distribution is sampled at the fit. They
are MANTRA's readings of the published methods (`docs/covariate-search.md`), not Monolix's
implementation; covSAMBA has no published description and is read as SAMBA's covariate step alone.
The run records the `LaplaceContinuous` arms. The SAEM arms were not run here: at the SAEM stage's
default schedule one fit of a phase-1 scenario's base model took 176 s on twelve cores, and COSSAC
fitted 19 structures on that scenario, about an hour against 41 s under Laplace refits.

<!-- stratified_conventional:start -->
| scenario | COSSAC (Laplace refits) | SAMBA (Laplace refits) | covSAMBA (Laplace refits) |
|---|---|---|---|
| strm_2 phase1 covm_2 | +KA~WHITE +V~ALT +V~HISP | +V~ALT +V~ASIAN | +V~ALT +V~ASIAN |
| strm_2 phase1 covm_3 | +V~ALT +V~ASIAN | +V~ALT +V~ASIAN | +V~ALT |
| strm_2 phase1 covm_4 | +V~ALT +V~ASIAN -CL~AGE | +KA~ALBUMIN +KA~HEIGHT +V~ALT +V~ASIAN -CL~AGE | +V~ALT +V~ASIAN -CL~AGE |
| strm_2 pooled covm_1 | +CL~BILIRUBIN +V~HISP | exact | exact |
| strm_2 pooled covm_3 | +V~HISP | +KA~ASIAN +V~HISP | exact |
| strm_1 pooled covm_3 | exact | +KA~ASIAN +V~FAT +V~HISP | exact |
| strm_2 pooled covm_6 | +V~HISP | exact | exact |
| strm_2 pooled covm_12 | +V~HISP | exact | exact |
| strm_2 pooled covm_15 | +CL~BILIRUBIN +CL~WHITE | +V~ALBUMIN | +CL~WHITE |
| strm_2 pooled covm_24 | +CL~WHITE | exact | exact |
| strm_2 pooled covm_28 | +V~FAT +V~HISP -CL~AGE -CL~CLCR -V~WEIGHT | +V~CLCR -CL~AGE -CL~CLCR -V~WEIGHT | +V~CLCR -CL~AGE -CL~CLCR -V~WEIGHT |
<!-- stratified_conventional:end -->

Beside upstream's withdrawn results, on the columns its two versions agree on, by structural model.
Each difference is reported as it is. Upstream ran Monolix (SAEM, on other hardware) over a larger
search space that also held each continuous covariate's logarithm, and its "correct model" also
asks for the true functional form.

<!-- stratified_agreement:start -->
| structural model | method | beside | scenarios | failed here | both recorded | TPR, here - upstream | TNR, here - upstream | PPV, here - upstream | exact truth, here/upstream | same verdict on the truth | iRSE50, here/upstream | wall time here (h) | upstream's time (h) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| strm_1 | COSSAC (Laplace refits) | cossac (upstream) | 1 | 0 | 1 | +0.50 | +0.00 | +0.00 | 1/0 | 0 | 1/0 | 0.00 | 0.75 |
| strm_1 | SAMBA (Laplace refits) | covsamba (upstream) | 1 | 0 | 1 | +0.00 | -0.06 | -0.60 | 0/1 | 0 | 0/0 | 0.00 | 0.10 |
| strm_1 | covSAMBA (Laplace refits) | covsamba (upstream) | 1 | 0 | 1 | +0.00 | +0.00 | +0.00 | 1/1 | 1 | 1/0 | 0.00 | 0.10 |
| strm_2 | COSSAC (Laplace refits) | cossac (upstream) | 10 | 0 | 10 | +0.52 | -0.03 | -0.28 | 0/1 | 9 | 10/0 | 0.32 | 18.51 |
| strm_2 | SAMBA (Laplace refits) | covsamba (upstream) | 10 | 0 | 10 | +0.06 | -0.02 | -0.31 | 4/5 | 5 | 7/0 | 0.04 | 2.38 |
| strm_2 | covSAMBA (Laplace refits) | covsamba (upstream) | 10 | 0 | 10 | +0.06 | -0.01 | -0.22 | 5/5 | 6 | 10/0 | 0.02 | 2.38 |
| all | COSSAC (Laplace refits) | cossac (upstream) | 11 | 0 | 11 | +0.52 | -0.03 | -0.25 | 1/1 | 9 | 11/0 | 0.33 | 19.27 |
| all | SAMBA (Laplace refits) | covsamba (upstream) | 11 | 0 | 11 | +0.05 | -0.02 | -0.34 | 4/6 | 5 | 7/0 | 0.04 | 2.48 |
| all | covSAMBA (Laplace refits) | covsamba (upstream) | 11 | 0 | 11 | +0.05 | -0.01 | -0.20 | 6/6 | 7 | 11/0 | 0.02 | 2.48 |
<!-- stratified_agreement:end -->

<!-- stratified_summary:start -->
| method | exact truth | mean TPR | mean TNR | mean FPR | mean PPV | failed | wall time (h) |
|---|---:|---:|---:|---:|---:|---:|---:|
| SCM (direct fits) | 9 | 0.89 | 1.00 | 0.00 | 0.92 | 0 | 12.30 |
| draw stepwise | 9 | 0.89 | 1.00 | 0.00 | 0.95 | 0 | 0.95 |
| draw LASSO | 2 | 0.75 | 0.97 | 0.03 | 0.50 | 0 | 0.52 |
| draw AALASSO | 0 | 0.85 | 0.94 | 0.06 | 0.37 | 0 | 0.60 |
| draw AALASSO (one-SE) | 2 | 0.78 | 0.98 | 0.02 | 0.68 | 0 | 0.61 |
| draw SCM+ | 9 | 0.89 | 1.00 | 0.00 | 0.95 | 0 | 0.63 |
| draw COSSAC-like | 0 | 0.89 | 0.96 | 0.04 | 0.42 | 0 | 0.07 |
| draw SAMBA-like | 4 | 0.89 | 0.98 | 0.02 | 0.64 | 0 | 0.02 |
| draw projpred (Gaussian 0.1) | 1 | 0.30 | 0.98 | 0.02 | 0.38 | 0 | 1.08 |
| draw projpred (Gaussian 0.1, best size) | 2 | 0.60 | 0.91 | 0.09 | 0.27 | 0 | 1.08 |
| draw projpred (CV Gaussian) | 4 | 0.50 | 0.99 | 0.01 | 0.68 | 0 | 1.98 |
| draw projpred (CV Gaussian, best size) | 2 | 0.72 | 0.95 | 0.05 | 0.38 | 0 | 1.98 |
| EBE regression | 0 | 0.89 | 0.96 | 0.04 | 0.41 | 0 | 0.00 |
| score screen | 0 | 0.83 | 0.89 | 0.11 | 0.21 | 3 | 0.46 |
| COSSAC (Laplace refits) | 1 | 0.89 | 0.97 | 0.03 | 0.52 | 0 | 0.33 |
| SAMBA (Laplace refits) | 4 | 0.89 | 0.97 | 0.03 | 0.62 | 0 | 0.04 |
| covSAMBA (Laplace refits) | 6 | 0.89 | 0.99 | 0.01 | 0.77 | 0 | 0.02 |
| covSAMBA (upstream) | 6 | 0.84 | 1.00 | 0.00 | 0.97 | 0 |  |
| COSSAC (upstream) | 1 | 0.38 | 1.00 | 0.00 | 0.78 | 0 |  |
<!-- stratified_summary:end -->

The benchmark's other statistics (its Supplementary File S4). Each method's selected set is
fitted once by `mantra fit`, with the base model and the true model beside them:

- `BIC = 2 nll + k ln(N)` under `LaplaceContinuous`, given as its difference from the true
  model's on the same scenario. It is not NONMEM's or Monolix's number.
- iRSE50: every estimate's relative standard error is below 50% and the uncertainty report is
  qualified.
- The benchmark does not say what a prediction is compared with. Here the population predictions
  are compared with the observed concentrations, and the population steady-state AUC
  (`dose / CL` for each subject's covariates) with the subject's true AUC from upstream's
  `appendix/ind_params`. Upstream's own values of these columns were withdrawn, so there is
  nothing to hold them against.

<!-- stratified_statistics:start -->
| selected by | scenarios fitted | mean BIC - true model's | iRSE50 | median conc. rMPE (%) | median conc. rRMSE (%) | median AUC_ss rMPE (%) | median AUC_ss rRMSE (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| true model | 11 | +0.0 | 9/11 | 43.5 | 72.6 | 36.9 | 49.7 |
| base model | 11 | +27.7 | 11/11 | 48.9 | 89.3 | 38.9 | 52.9 |
| SCM (direct fits) | 11 | -1.9 | 11/11 | 43.4 | 72.6 | 36.9 | 49.7 |
| draw stepwise | 11 | -1.7 | 11/11 | 43.6 | 72.6 | 36.9 | 49.7 |
| draw LASSO | 11 | +6.5 | 5/11 | 43.6 | 72.7 | 36.7 | 49.4 |
| draw AALASSO | 11 | +7.7 | 3/11 | 43.7 | 72.1 | 36.7 | 49.4 |
| draw AALASSO (one-SE) | 11 | +3.7 | 6/11 | 43.7 | 72.8 | 36.8 | 49.5 |
| draw SCM+ | 11 | -1.7 | 11/11 | 43.6 | 72.6 | 36.9 | 49.7 |
| draw COSSAC-like | 11 | +0.7 | 9/11 | 43.3 | 72.7 | 36.9 | 49.7 |
| draw SAMBA-like | 11 | -0.5 | 8/11 | 43.4 | 72.6 | 36.9 | 49.7 |
| draw projpred (Gaussian 0.1) | 11 | +12.8 | 6/11 | 47.2 | 80.8 | 37.2 | 50.0 |
| draw projpred (Gaussian 0.1, best size) | 11 | +19.5 | 5/11 | 44.2 | 73.3 | 37.0 | 49.9 |
| draw projpred (CV Gaussian) | 11 | +6.0 | 8/11 | 44.7 | 74.0 | 37.1 | 49.8 |
| draw projpred (CV Gaussian, best size) | 11 | +10.1 | 4/11 | 43.6 | 72.5 | 36.9 | 49.7 |
| EBE regression | 11 | +1.2 | 4/11 | 43.2 | 73.0 | 36.8 | 49.5 |
| score screen | 8 | +18.1 | 0/8 | 44.0 | 73.5 | 36.7 | 49.7 |
| COSSAC (Laplace refits) | 11 | -1.1 | 11/11 | 43.3 | 72.7 | 36.9 | 49.6 |
| SAMBA (Laplace refits) | 11 | +1.2 | 7/11 | 43.4 | 72.7 | 36.9 | 49.8 |
| covSAMBA (Laplace refits) | 11 | -1.2 | 11/11 | 43.4 | 72.6 | 36.9 | 49.7 |
<!-- stratified_statistics:end -->

- **Draw stepwise and SCM agree.** Draw stepwise reaches SCM's selection without refitting a model.
  The one difference is phase-1 covm_4, where SCM also adds V~ALT.
  On pooled covm_3 its gains for the weak pairs it rejects (CL~WHITE, CL~ALBUMIN, V~HISP, at the
  base and given the truth) were within 0.1–0.4 of SCM's exact refits on the -2 ln L scale.
- **Both miss the same pairs.** CL~AGE is never selected, and covm_28's four-pair truth is reached
  only in part.
- **Draw LASSO over-selects on the pooled data.** It adds the same weak associations (ALBUMIN,
  WHITE, and OBESE and WEIGHT on some scenarios) that EBE regression and the score screen flag.
  Cross-validation chooses the penalty for prediction, not for recovering the set. Its one-SE rule
  falls back to the minimizing penalty because the paired held-out differences are very precise.

- **Draw SCM+ selects what draw stepwise selects** on all eleven scenarios, in two thirds of its
  time (0.63 h against 0.95 h).
- **Draw AALASSO is better read at the one-SE penalty.** At the cross-validation minimum it is never
  exact and adds up to seven pairs, four of them on the null scenario. At the one-SE penalty it is
  exact twice, with a mean PPV of 0.68 against 0.37, and still adds ALBUMIN and WHITE on the pooled
  data as the draw LASSO does.
- **The COSSAC-like and SAMBA-like searches are the cheapest and less exact.** They find the true
  pairs as often as stepwise (mean TPR 0.89) in 4 and 1 minutes over the eleven scenarios. SAMBA-like
  is exact four times; COSSAC-like always adds one to four pairs, mostly on V.
- **Projpred does not recover these sets.** Under either reference its sizes are too small against
  the reference (CL~CLCR is missed on nine scenarios with the Gaussian-0.1 reference and six with the
  cross-validated one) or too large against the best size
  (up to twelve extra pairs on KA and V). The cross-validated reference read against itself is its
  best arm: exact four times, mean TPR 0.50. It is also the slowest draw method (1.98 h).
- **The other statistics separate the methods less than the selections do.** The prediction columns
  are medians over the scenarios, because strm_1's observations near zero put its relative
  concentration errors in the tens of thousands of percent.
  - Every method's selected model predicts concentrations and AUC_ss about as well as the true
    model. Only the base model and the Gaussian-0.1 projpred arm read against its reference are
    visibly worse.
  - BIC and iRSE50 show the over-selection: SCM, draw stepwise and draw SCM+ are within 2 of the true
    model's BIC with every estimate below 50% RSE, and the methods that add pairs lose both.
  - The true model itself fails iRSE50 on two scenarios, which is where SCM's BIC is below it.

<!-- stratified_cost:start -->
| scenario | base fit (s) | draw bank (s) | draw stepwise (s) | draw LASSO (s) | SCM (s) | SCM fits | SCM / (bank + stepwise) | redrawn subjects | k above 0.7 left |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| strm_2 phase1 covm_2 | 1 | 1 | 45 | 36 | 498 | 212 | 10.9 | 2 | 1 |
| strm_2 phase1 covm_3 | 1 | 0 | 50 | 29 | 610 | 264 | 12.2 | 3 | 1 |
| strm_2 phase1 covm_4 | 1 | 0 | 51 | 29 | 530 | 264 | 10.4 | 5 | 3 |
| strm_2 pooled covm_1 | 9 | 4 | 290 | 255 | 3680 | 266 | 12.5 | 13 | 2 |
| strm_2 pooled covm_3 | 8 | 4 | 309 | 229 | 5484 | 316 | 17.5 | 17 | 4 |
| strm_1 pooled covm_3 | 1 | 2 | 487 | 141 | 403 | 212 | 0.8 | 20 | 3 |
| strm_2 pooled covm_6 | 7 | 4 | 422 | 221 | 5399 | 316 | 12.7 | 14 | 6 |
| strm_2 pooled covm_12 | 11 | 4 | 493 | 256 | 7802 | 316 | 15.7 | 21 | 7 |
| strm_2 pooled covm_15 | 9 | 4 | 569 | 219 | 11198 | 368 | 19.6 | 17 | 8 |
| strm_2 pooled covm_24 | 8 | 4 | 342 | 231 | 5675 | 316 | 16.4 | 14 | 4 |
| strm_2 pooled covm_28 | 7 | 4 | 338 | 206 | 2985 | 212 | 8.7 | 14 | 4 |
<!-- stratified_cost:end -->

- **Cost.** Wall times are on one 8-core machine.
  - The SCM times come from the run at `6e91ea8e`, during which other builds overlapped it.
  - The draw-bank columns come from this run, which ran alone.
  - SCM depends on nothing that fix changed, and each scenario's base fit reproduced the old
    objective to the bit.
- **Redrawn subjects.** These are subjects whose Pareto k exceeded 0.7 at a fit. Each was given a
  second set of draws, and its draws are reweighted by the balance heuristic.
- **"k above 0.7 left".** This counts subjects still above the threshold at the final fit after
  that one round.
- **strm_1 is the exception to the speedup.** Its one-compartment SCM fits are cheap, so the draw
  bank does not pay for itself there.

The run before the support fix is kept as `reports/stratified_6e91ea8e.json`. On the pooled
scenarios its draw arms failed: a Pareto-k cut-off on every trial point refused every step.

Run `just on-demand pmx-coveval-stratified` (about 8 hours with every arm; it reuses the SCM rows). Its comment in
the justfile says how to refit SCM as well (about 13 hours).

To add an arm without rerunning the rest, give the script a recorded report and the arms to run:
`pmx_coveval_run.py . --reuse validation/pmx_coveval/reports/stratified.json --run ARM ...`. Each
scenario's base fit must match the recorded one to the bit, every other method's row is carried over
unchanged, and the report names what was carried and what ran (`reused_from`, `reused_methods`).

<!-- evidence-tier: full -->
