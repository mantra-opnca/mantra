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

<!-- evidence-tier: full -->
