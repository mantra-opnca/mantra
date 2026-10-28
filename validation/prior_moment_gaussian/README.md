# Prior-moment Gaussian pilot (issue #222)

`PriorMomentGaussianContinuous` is the research pilot proposed on issue #222 (2026-10-28). It is the
Gaussian law whose mean and covariance are each subject's observed records' prior moments, taken
under a fixed product Gauss-Hermite rule in the prior's whitened coordinates. It is a separately
named law, defined in `docs/lower-laplace.md`. It is not an approximation of the Laplace term nor of
the marginal likelihood.

This page reports the **preregistered comparison** (`preregistration.json`, committed before any
replicate was generated). It compares the law with three others:

- the first-order law at `eta = 0` (`FO`);
- the law linearized at each subject's conditional mode (`CFO`);
- `LaplaceContinuous` (`LAP`).

All four are measured against a resolved adaptive Gauss-Hermite reference marginal. The data are
drawn by `validation/scripts/prior_moment_pilot.py`, independently of the engine (numpy, the
scenarios' closed forms, scipy for the Michaelis-Menten ODE). Every fit runs on one thread through
`crates/mantra-fit/examples/prior_moment_pilot.rs` (`just prior-moment-pilot`, on demand, about four
minutes). The tables are rendered by `validation/scripts/render_prior_moment_gaussian.py`. That
script fails if the report is not stamped at a clean tree, or if the stated decision is not the one
the preregistered rule gives.

<!-- stamp:start -->
Computed at `c28d942ab1` (clean tree), 180 replicates.
<!-- stamp:end -->

The unit gates of the law itself are in `crates/mantra-information/tests/prior_moment_gaussian.rs`:

- the linear model equals the FO law;
- the value matches the independent `mantra-reference` term, and the zero-centred mean misses it;
- the score and the Fisher match central differences on every block;
- the exponential-effect closed form holds;
- the evaluation is thread-invariant, and the refusals hold.

## Outcome

<!-- outcome:start -->
**Decision: `no_use`** under the preregistered rule. The G3 trigger does **not** recommend opening the geometry-adapted-integral issue: the curvature diagnostic's Spearman correlation with PM3's per-subject log-density error is 0.69 pooled (`iv_q1_nominal` 0.61, `iv_q1_high` 0.58, `oral_q2_nominal` 0.53), so it does predict where the error occurs, but the trigger also requires A1 to pass.
<!-- outcome:end -->

<!-- gates:start -->
| gate | outcome | rows |
|---|---|---|
| A1 moment improvement over FO | **fail** | `iv_q1_high` PM3 0.0403 vs FO 0.0964; `oral_q2_high` PM3 0.0176 vs FO 0.0169 |
| A2 held-out within 1 nat/100 of Laplace | **fail** | `iv_q1_nominal` +2.09; `iv_q1_high` +5.32; `oral_q2_nominal` +0.43 |
| A3 calibration in [0.80, 0.97] | **fail** | 1 of 6 scenarios |
| A4 failures at most FO's + 5 points | pass | `iv_q1_nominal` 0.00 vs 0.00; `iv_q1_high` 0.00 vs 0.00; `oral_q2_nominal` 0.00 vs 0.00; `oral_q2_high` 0.00 vs 0.00; `oral_q3` 0.03 vs 0.00; `mm_iv_q2` 0.03 vs 0.00 |
| C1 time at most Laplace's | **fail** | `iv_q1_nominal` 0.0147 s vs 0.049 s; `iv_q1_high` 0.0163 s vs 0.0513 s; `oral_q2_nominal` 0.03 s vs 0.12 s; `oral_q2_high` 0.0336 s vs 0.131 s; `oral_q3` 0.169 s vs 0.266 s; `mm_iv_q2` 1.89 s vs 1.64 s |
<!-- gates:end -->

![The pilot's accuracy against the reference and in recovery](assets/prior_moment_pilot.png)

**Reading the outcome.**

- The prior-moment law repairs much of what the FO law gets wrong at high variability:
  - FO overstates the residual scale by up to about +100%, and Ka by up to +28%, where the
    prior-moment law is within a few percent.
  - Its held-out log score is far closer to Laplace's than FO's is.
- It still falls short of the gates:
  - **A1.** On `oral_q2_high` its median error over the fixed effects and Omega variances is not
    half of FO's. Both are about 1.7% there, because FO's large errors sit in the residual scale,
    which A1 does not count, and in Ka.
  - **A2.** Its held-out log score trails Laplace's by 0.4 to 5.3 nats per 100 subjects where the
    reference is resolved, and by 16 to 29 where it is not.
  - **A3.** Its 90% intervals undercover on several parameters.
- The conditional FO law, at about the same cost, is within a fraction of a nat of Laplace
  wherever the reference is resolved. These observations are read after the fact; the decision is the preregistered rule's,
  not theirs.

## The reference

<!-- reference:start -->
| scenario | replicates | reference vs two more points (worst subject, nats) | resolved | reference vs the generator's own integral (worst, nats) |
|---|---:|---:|---|---:|
| `iv_q1_nominal` | 30 | 8.2e-8 | yes | 9.1e-8 |
| `iv_q1_high` | 30 | 8.9e-5 | yes | 1.7e-4 |
| `oral_q2_nominal` | 30 | 4.8e-5 | yes | 8.0e-5 |
| `oral_q2_high` | 30 | 3.6e-3 | **no** | 6.5e-3 |
| `oral_q3` | 30 | 0.0143 | **no** | 0.04 |
| `mm_iv_q2` | 30 | 0.0168 | **no** | n/a |
<!-- reference:end -->

A scenario whose reference is not resolved has its log-density metrics (M1, M3, A2 and the
curvature diagnostic) reported but not read, as the preregistration says.

## M1: marginal log-density error at the truth

Each method's own subject term against the reference, in nats per subject (median / 90th
percentile).

<!-- m1:start -->
| scenario | FO law | conditional FO law | prior-moment, 3 points | prior-moment, 5 points | Laplace |
|---|:---:|:---:|:---:|:---:|:---:|
| `iv_q1_nominal` | 0.105 / 1.23 | 0.0137 / 0.0462 | 0.189 / 0.68 | 0.185 / 0.681 | 6.2e-4 / 3.2e-3 |
| `iv_q1_high` | 0.595 / 16.3 | 0.0134 / 0.0477 | 0.873 / 2.31 | 0.838 / 2.12 | 1.0e-3 / 6.5e-3 |
| `oral_q2_nominal` | 0.217 / 1.49 | 0.0179 / 0.0627 | 0.256 / 0.924 | 0.257 / 0.923 | 3.3e-3 / 0.0135 |
| `oral_q2_high` (unresolved) | 0.918 / 24.4 | 0.0187 / 0.0772 | 1.15 / 2.95 | 1.16 / 2.88 | 3.9e-3 / 0.03 |
| `oral_q3` (unresolved) | 0.381 / 1.87 | 0.0335 / 0.119 | 0.332 / 1.16 | 0.307 / 1.09 | 0.0147 / 0.0364 |
| `mm_iv_q2` (unresolved) | 0.284 / 6.33 | 0.0252 / 0.079 | 0.641 / 1.68 | 0.764 / 1.67 | 7.7e-3 / 0.021 |
<!-- m1:end -->

## M3: held-out log score against Laplace's estimates

The reference marginal NLL of a held-out cohort at each method's estimates, minus that at Laplace's,
in nats per 100 subjects (mean ± SE over replicates). Lower is better.

<!-- m3:start -->
| scenario | FO law | conditional FO law | prior-moment, 3 points | prior-moment, 5 points |
|---|---:|---:|---:|---:|
| `iv_q1_nominal` | +7.59 ± 1.67 | -0.04 ± 0.04 | +2.09 ± 0.69 | +2.08 ± 0.70 |
| `iv_q1_high` | +144.70 ± 12.28 | +0.02 ± 0.05 | +5.32 ± 1.28 | +3.62 ± 1.36 |
| `oral_q2_nominal` | +15.87 ± 3.39 | +0.20 ± 0.10 | +0.43 ± 0.88 | +0.49 ± 0.87 |
| `oral_q2_high` (unresolved) | +181.07 ± 13.58 | -0.06 ± 0.08 | +15.98 ± 3.00 | +16.39 ± 2.80 |
| `oral_q3` (unresolved) | +13.62 ± 2.96 | -1.15 ± 0.94 | +29.42 ± 9.43 | +21.05 ± 9.35 |
| `mm_iv_q2` (unresolved) | +46.04 ± 4.16 | -2.27 ± 1.23 | +16.14 ± 4.61 | +22.94 ± 4.89 |
<!-- m3:end -->

## M2: recovery

The median relative error, estimate/truth - 1, over converged fits.

<!-- recovery:start -->
| scenario | parameter | FO law | conditional FO law | prior-moment, 3 points | prior-moment, 5 points | Laplace |
|---|---|---:|---:|---:|---:|---:|
| `iv_q1_nominal` | `CL` | +1.6% | +0.9% | +1.3% | +1.3% | +0.9% |
| `iv_q1_nominal` | `V` | +1.1% | -0.1% | -0.1% | -0.1% | -0.1% |
| `iv_q1_nominal` | `SIGMA_ADD` | +9.0% | +1.7% | +1.1% | +1.1% | +1.7% |
| `iv_q1_nominal` | `omega_ETA_CL` | -9.7% | -8.0% | -8.0% | -7.6% | -8.1% |
| `iv_q1_high` | `CL` | +9.6% | +3.9% | +4.0% | +3.5% | +3.9% |
| `iv_q1_high` | `V` | +5.3% | +0.1% | -0.1% | -0.0% | +0.0% |
| `iv_q1_high` | `SIGMA_ADD` | +73.5% | +0.8% | +5.2% | +0.2% | +0.8% |
| `iv_q1_high` | `omega_ETA_CL` | -16.8% | -8.2% | -21.3% | -15.6% | -8.1% |
| `oral_q2_nominal` | `CL` | -0.7% | -1.7% | -1.2% | -1.2% | -1.7% |
| `oral_q2_nominal` | `V` | +1.8% | +0.0% | -0.2% | -0.2% | -0.1% |
| `oral_q2_nominal` | `Ka` | +6.4% | +0.6% | -0.4% | -0.2% | +0.4% |
| `oral_q2_nominal` | `SIGMA_ADD` | +8.5% | -0.8% | -1.9% | -1.9% | -0.9% |
| `oral_q2_nominal` | `omega_ETA_CL` | -13.2% | -8.7% | -7.1% | -6.2% | -8.5% |
| `oral_q2_nominal` | `omega_ETA_V` | -6.1% | -2.4% | -4.1% | -4.7% | -2.3% |
| `oral_q2_high` | `CL` | -0.1% | -0.8% | -1.0% | -0.9% | -1.0% |
| `oral_q2_high` | `V` | +1.7% | -1.8% | -1.5% | -1.6% | -1.9% |
| `oral_q2_high` | `Ka` | +28.4% | +0.3% | +1.8% | +1.5% | +0.1% |
| `oral_q2_high` | `SIGMA_ADD` | +105.3% | -1.6% | +0.5% | -1.4% | -1.5% |
| `oral_q2_high` | `omega_ETA_CL` | -1.7% | -6.7% | -9.0% | -6.7% | -6.7% |
| `oral_q2_high` | `omega_ETA_V` | -20.3% | -10.2% | -12.5% | -15.6% | -9.8% |
| `oral_q3` | `CL` | -2.6% | +0.6% | +1.1% | +1.1% | +0.7% |
| `oral_q3` | `V` | +7.1% | +0.7% | -1.2% | -0.8% | -0.2% |
| `oral_q3` | `Ka` | +17.4% | +0.4% | -0.3% | +1.0% | +0.6% |
| `oral_q3` | `SIGMA_ADD` | +10.7% | -3.6% | -3.8% | -4.0% | -3.7% |
| `oral_q3` | `omega_ETA_CL` | -0.0% | -3.5% | -4.1% | -7.0% | -3.0% |
| `oral_q3` | `omega_ETA_V` | +3.1% | -10.3% | -34.5% | -28.1% | -15.2% |
| `oral_q3` | `omega_ETA_KA` | -15.0% | -4.7% | -4.0% | -1.8% | -4.3% |
| `mm_iv_q2` | `VMAX` | +5.4% | -2.0% | +2.8% | +1.5% | -0.8% |
| `mm_iv_q2` | `KM` | +41.6% | +1.9% | +0.7% | -0.8% | -0.1% |
| `mm_iv_q2` | `SIGMA_ADD` | +8.3% | -0.6% | +0.3% | -1.2% | -0.5% |
| `mm_iv_q2` | `omega_ETA_VMAX` | +296.0% | +1.5% | -8.1% | -27.3% | +5.5% |
| `mm_iv_q2` | `omega_ETA_KM` | +428.9% | -10.9% | +34.8% | +31.3% | -10.4% |
<!-- recovery:end -->

## M4: calibration

The coverage of nominal 90% Wald intervals (log scale) from each method's own covariance.

<!-- coverage:start -->
| scenario | parameter | FO law | conditional FO law | prior-moment, 3 points | prior-moment, 5 points | Laplace |
|---|---|---:|---:|---:|---:|---:|
| `iv_q1_nominal` | `CL` | 0.6 | 0.93 | 0.8 | 0.8 | 0.93 |
| `iv_q1_nominal` | `V` | 0.33 | 0.9 | 1 | 1 | 0.93 |
| `iv_q1_nominal` | `SIGMA_ADD` | 0.47 | 0.9 | 0.83 | 0.87 | 0.9 |
| `iv_q1_high` | `CL` | 0.2 | 0.9 | 0.43 | 0.47 | 0.9 |
| `iv_q1_high` | `V` | 0 | 0.8 | 0.83 | 0.93 | 0.83 |
| `iv_q1_high` | `SIGMA_ADD` | 0 | 0.93 | 0.7 | 0.93 | 0.93 |
| `oral_q2_nominal` | `CL` | 0.77 | 0.9 | 0.87 | 0.87 | 0.93 |
| `oral_q2_nominal` | `V` | 0.83 | 0.93 | 0.9 | 0.9 | 0.9 |
| `oral_q2_nominal` | `Ka` | 0.1 | 0.9 | 0.93 | 0.93 | 0.9 |
| `oral_q2_nominal` | `SIGMA_ADD` | 0.53 | 0.93 | 0.9 | 0.9 | 0.93 |
| `oral_q2_high` | `CL` | 0.57 | 0.83 | 0.7 | 0.73 | 0.83 |
| `oral_q2_high` | `V` | 0.77 | 0.8 | 0.8 | 0.9 | 0.8 |
| `oral_q2_high` | `Ka` | 0 | 0.87 | 0.87 | 0.87 | 0.93 |
| `oral_q2_high` | `SIGMA_ADD` | 0 | 0.83 | 0.77 | 0.77 | 0.83 |
| `oral_q3` | `CL` | 0.63 | 0.83 | 0.72 | 0.79 | 0.88 |
| `oral_q3` | `V` | 0.17 | 0.83 | 0.9 | 0.93 | 0.81 |
| `oral_q3` | `Ka` | 0.1 | 0.9 | 0.93 | 0.93 | 0.96 |
| `oral_q3` | `SIGMA_ADD` | 0.5 | 0.8 | 0.86 | 0.86 | 0.81 |
| `mm_iv_q2` | `VMAX` | 0.6 | 0.9 | 0.62 | 0.77 | 0.96 |
| `mm_iv_q2` | `KM` | 0.033 | 0.83 | 0.86 | 0.86 | 0.92 |
| `mm_iv_q2` | `SIGMA_ADD` | 0.53 | 0.87 | 0.83 | 0.77 | 0.88 |
<!-- coverage:end -->

## M5 and M6: failures and cost

The median single-thread fit time, with failed and unconverged fits counted.

<!-- cost:start -->
| scenario | FO law | conditional FO law | prior-moment, 3 points | prior-moment, 5 points | Laplace |
|---|---:|---:|---:|---:|---:|
| `iv_q1_nominal` | 0.0109 s (0 failed, 0 unconverged of 30) | 0.028 s (0 failed, 0 unconverged of 30) | 0.0147 s (0 failed, 0 unconverged of 30) | 0.0173 s (0 failed, 0 unconverged of 30) | 0.049 s (0 failed, 0 unconverged of 30) |
| `iv_q1_high` | 0.0104 s (0 failed, 0 unconverged of 30) | 0.0356 s (0 failed, 0 unconverged of 30) | 0.0163 s (0 failed, 0 unconverged of 30) | 0.0172 s (0 failed, 0 unconverged of 30) | 0.0513 s (0 failed, 0 unconverged of 30) |
| `oral_q2_nominal` | 0.0127 s (0 failed, 0 unconverged of 30) | 0.0423 s (0 failed, 0 unconverged of 30) | 0.03 s (0 failed, 0 unconverged of 30) | 0.0608 s (0 failed, 0 unconverged of 30) | 0.12 s (0 failed, 0 unconverged of 30) |
| `oral_q2_high` | 0.0143 s (0 failed, 0 unconverged of 30) | 0.0623 s (0 failed, 0 unconverged of 30) | 0.0336 s (0 failed, 0 unconverged of 30) | 0.0583 s (0 failed, 0 unconverged of 30) | 0.131 s (0 failed, 0 unconverged of 30) |
| `oral_q3` | 0.0208 s (0 failed, 0 unconverged of 30) | 0.109 s (0 failed, 0 unconverged of 30) | 0.169 s (0 failed, 1 unconverged of 30) | 0.399 s (0 failed, 1 unconverged of 30) | 0.266 s (0 failed, 2 unconverged of 30) |
| `mm_iv_q2` | 0.133 s (0 failed, 0 unconverged of 30) | 1.61 s (0 failed, 0 unconverged of 30) | 1.89 s (0 failed, 1 unconverged of 30) | 6.32 s (0 failed, 3 unconverged of 30) | 1.64 s (0 failed, 4 unconverged of 30) |
<!-- cost:end -->
