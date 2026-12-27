# NCA predictive checks (issue #87)

`mantra nca-check` (`docs/nca-check.md`) runs one declared NCA recipe on every observed profile and on
the same profile in every simulated replicate, then compares them. Population statistics are compared
as each replicate's statistic against the observed one; each profile is compared by its percentile among
its own simulations. This page holds the check to an independent oracle, and on demand holds its two
NCA providers to each other and to PKNCA.
The comparison and its drawing are the code a derived-metric check shares (issue #486,
`validation/vpc/README.md`), so this evidence covers both.

`validation/scripts/nca_check_evidence.py` makes a population of 36 subjects in three groups: 100 mg as
an IV bolus, 100 mg as a 1 h infusion, and 200 mg extravascular, each dose given at 0 and 24 h. After
each dose there are eight samples at jittered actual times with their nominal times declared, a trough
before the second dose, and a last sample at 48 h. It simulates
`fixtures/one_compartment_multi_route.model.json` once as the observed data and censors every value
below 0.1 mg/L. One record is missing and one excluded. It simulates the same model 200 times on the
design as the check's replicates, and runs `mantra nca-check` for three declared recipes, every metric
from MANTRA's sampled reducers:

- the first dose on actual time, linear-up/log-down, with below-limit values after the dose left out;
- each dose on nominal time with linear trapezoids, the trough at zero, a below-limit value inside the
  profile at half the limit, and a trailing one at zero;
- the last dose in a declared 12 h window, below-limit values at the limit over the square root of two.

A NumPy oracle forms every profile, below-limit treatment, Cmax, Tmax, Cmin, Tmin, Clast, Tlast,
AUClast, statistic, interval and percentile again from the event document and the simulation report
alone. It compares every value of each summary within a relative `1e-9`: per profile, per replicate
statistic, interval and percentile, every denominator and every not-estimable reason. It shares no code
with the Rust check.

The same first-dose recipe is run against a control model whose clearance is 1.6 times the truth's. The
study fails unless the control's observed AUClast median lies beyond the 95th percentile of its
replicates', and the truth's lies inside the 90% interval. Requests the check must refuse are run and
their messages kept. The study takes a few seconds and runs in `just validation`
(`just nca-check-evidence` alone).

<!-- summary:start -->
|  |  |
|---|---|
| Population | 36 subjects (IV bolus, IV infusion (1 h), extravascular), 2 doses each, 646 samples, 39 below 0.1 mg/L |
| Model | `fixtures/one_compartment_multi_route.model.json` (the truth), and a control with clearance 1.6 times the truth's |
| Simulations | 200 replicates (seed 87), 0 failed |
| Values compared with the oracle | 39,796 across 4 checks |
| Disagreements beyond a relative 1e-9 | 0 |
| Requests refused by name | 5 of 5 |
| MANTRA revision | `54014a915e` |
<!-- summary:end -->

## Each recipe against the oracle

<!-- checks:start -->
| Check | Recipe | Profiles | Below limit: predose / postdose / terminal | Substituted / left out | Missing / excluded records | AUClast without the leading area | Values compared | Disagreements |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `first_dose` | First dose, actual time, linear-up/log-down; below-limit values excluded after the dose | 36 | 0 / 0 / 1 | 0 / 1 | 1 / 0 | 12 | 9,400 | 0 |
| `each_dose_nominal` | Each dose, nominal time, linear trapezoid; trough zero, a below-limit value inside the profile at half the limit, a trailing one zero | 72 | 17 / 0 / 22 | 39 / 0 | 1 / 1 | 12 | 11,596 | 0 |
| `last_dose_window` | Last dose, a declared 12 h window, linear-up/log-down; below-limit values at the limit over the square root of two | 36 | 17 / 0 / 0 | 17 / 0 | 0 / 1 | 0 | 9,400 | 0 |
| `control_misspecified` | The first-dose recipe on a model whose clearance is 1.6 times the truth's | 36 | 0 / 0 / 1 | 0 / 1 | 1 / 0 | 12 | 9,400 | 0 |
<!-- checks:end -->

## What the check shows

Each observed median against the 90% interval of the replicates' medians, and how many profiles fall
outside their own 90% interval (about 10% would under a calibrated model), for the first-dose recipe
under the truth and under the control:

<!-- calibration:start -->
| Model | Metric | Observed median | Replicates' medians, 90% interval | Observed median's percentile | Profiles outside their own 90% interval |
|---|---|---:|---:|---:|---:|
| truth | Cmax | 5.492 | 4.746 to 5.851 | 71.0 | 3 of 36 |
| truth | Tmax | 1.02 | 0.98 to 1.02 | 92.2 | 1 of 36 |
| truth | Cmin | 0.7185 | 0.4754 to 0.7275 | 94.5 | 2 of 36 |
| truth | Tmin | 12 | 11.98 to 12 | 80.8 | 1 of 36 |
| truth | Clast | 0.7185 | 0.476 to 0.738 | 93.5 | 1 of 36 |
| truth | Tlast | 12 | 11.99 to 12 | 58.5 | 1 of 36 |
| truth | AUClast | 24.66 | 22.7 to 27.68 | 37.5 | 1 of 36 |
| CL × 1.6 | Cmax | 5.492 | 4.435 to 5.405 | 99.5 | 3 of 36 |
| CL × 1.6 | Tmax | 1.02 | 0.98 to 1 | 100.0 | 5 of 36 |
| CL × 1.6 | Cmin | 0.7185 | 0.2234 to 0.3333 | 100.0 | 16 of 36 |
| CL × 1.6 | Tmin | 12 | 10 to 11.98 | 100.0 | 4 of 36 |
| CL × 1.6 | Clast | 0.7185 | 0.2234 to 0.3333 | 100.0 | 16 of 36 |
| CL × 1.6 | Tlast | 12 | 10 to 11.98 | 99.8 | 0 of 36 |
| CL × 1.6 | AUClast | 24.66 | 14.93 to 19.08 | 100.0 | 16 of 36 |
<!-- calibration:end -->

![The first-dose check under the true model: each panel is a metric, the bars the replicates' medians across profiles, the orange interval their median and 90% interval, the black line the observed median](assets/first_dose_statistics.png)

![The same check under the control with clearance 1.6 times the truth's: the observed AUClast, Cmin and Clast medians sit beyond every replicate's](assets/control_misspecified_statistics.png)

![Each observed profile's percentile among its own simulations under the true model, as a density against the uniform](assets/first_dose_percentiles.png)

## Requests refused by name

<!-- refusals:start -->
| Request | Refused by name | Message |
|---|---|---|
| a terminal metric from MANTRA | yes | Error: the NCA check request is invalid: metrics: MANTRA's sampled reducers do not compute lambda_z (no terminal slope, dose or interval metric); name the provider opnca; terminal: lambda_z reads the terminal slope; declare its selection rule |
| opnca named with no binary | yes | Error: the request names opnca as a provider and no opnca binary was found (give --opnca, set MANTRA_OPNCA, or put opnca on PATH) |
| nominal time without nominal times | yes | Error: subject s01 source row 1: the record has no nominal_time and the check reads nominal times |
| a simulation of another model | yes | Error: the simulation is of the model with semantic hash e9f7b43d136dcae754d412f769e843b426fc3649c17fa97288bbd80091cd2dec, not the checked model (9f3122f64f7356a4d1c35e2b20432a1f19370d26664cd1508304e5fc90a60c29) |
| no design assumptions | yes | Error: the NCA check request is invalid: design_assumptions: say what the simulations assume of dosing, sampling and dropout |
<!-- refusals:end -->

## The providers against each other and against PKNCA (on demand)

`validation/scripts/nca_check_comparison.py` (`just nca-check-comparison`; needs opnca and R with PKNCA)
checks eleven datasets on the study's design: the committed observed data and ten simulated ones. It
checks each profile of each dose with Cmax, Tmax, Clast, Tlast and AUClast from both MANTRA and opnca,
and λz, t½, AUCinf,obs and clearance from opnca. It does this under both integration rules, with a
terminal rule of at least three points, adjusted R² within `1e-4` of the best, and Tmax left out.
PKNCA is run in R on the same treated profiles: the check's below-limit rule applied by the study's
oracle, `conc.blq = "keep"` so PKNCA keeps every sample it is handed, the same terminal rule, and each
interval starting at the profile's first sample.

Two definitional differences are accounted for, not counted:

- PKNCA reads Tmax and Tlast from its interval's start, so they are shifted back to the dose.
- PKNCA gives no clearance from an interval that starts after the dose. It also refuses an AUC that
  starts before the first sample, so first-dose profiles, whose first sample follows the dose, have no
  PKNCA clearance.

<!-- comparison:start -->
**linear up log down**: 11 datasets, 792 profiles

| Metric | Providers | Values compared | Largest relative gap | Beyond 1e-9 | On one side only |
|---|---|---:|---:|---:|---|
| Cmax | MANTRA – opnca | 792 | 0.0e+00 | 0 | 0 |
| Cmax | MANTRA – PKNCA | 792 | 0.0e+00 | 0 | 0 |
| Cmax | opnca – PKNCA | 792 | 0.0e+00 | 0 | 0 |
| Tmax | MANTRA – opnca | 792 | 0.0e+00 | 0 | 0 |
| Tmax | MANTRA – PKNCA | 792 | 8.5e-16 | 0 | 0 |
| Tmax | opnca – PKNCA | 792 | 8.5e-16 | 0 | 0 |
| Clast | MANTRA – opnca | 792 | 0.0e+00 | 0 | 0 |
| Clast | MANTRA – PKNCA | 792 | 0.0e+00 | 0 | 0 |
| Clast | opnca – PKNCA | 792 | 0.0e+00 | 0 | 0 |
| Tlast | MANTRA – opnca | 792 | 0.0e+00 | 0 | 0 |
| Tlast | MANTRA – PKNCA | 792 | 4.4e-16 | 0 | 0 |
| Tlast | opnca – PKNCA | 792 | 4.4e-16 | 0 | 0 |
| AUClast | MANTRA – opnca | 792 | 6.6e-14 | 0 | 0 |
| AUClast | MANTRA – PKNCA | 792 | 3.8e-14 | 0 | 0 |
| AUClast | opnca – PKNCA | 792 | 2.8e-14 | 0 | 0 |
| CL | opnca – PKNCA | 264 | 2.5e-15 | 0 | 0, and 264 first-dose clearances PKNCA does not give |
| λz | opnca – PKNCA | 264 | 7.8e-16 | 0 | 0 |
| t½ | opnca – PKNCA | 264 | 3.7e-15 | 0 | 0 |
| AUCinf,obs | opnca – PKNCA | 264 | 2.3e-14 | 0 | 0 |
| CL/F | opnca – PKNCA | 132 | 1.4e-14 | 0 | 0, and 132 first-dose clearances PKNCA does not give |

**linear trapezoid**: 11 datasets, 792 profiles

| Metric | Providers | Values compared | Largest relative gap | Beyond 1e-9 | On one side only |
|---|---|---:|---:|---:|---|
| Cmax | MANTRA – opnca | 792 | 0.0e+00 | 0 | 0 |
| Cmax | MANTRA – PKNCA | 792 | 0.0e+00 | 0 | 0 |
| Cmax | opnca – PKNCA | 792 | 0.0e+00 | 0 | 0 |
| Tmax | MANTRA – opnca | 792 | 0.0e+00 | 0 | 0 |
| Tmax | MANTRA – PKNCA | 792 | 8.5e-16 | 0 | 0 |
| Tmax | opnca – PKNCA | 792 | 8.5e-16 | 0 | 0 |
| Clast | MANTRA – opnca | 792 | 0.0e+00 | 0 | 0 |
| Clast | MANTRA – PKNCA | 792 | 0.0e+00 | 0 | 0 |
| Clast | opnca – PKNCA | 792 | 0.0e+00 | 0 | 0 |
| Tlast | MANTRA – opnca | 792 | 0.0e+00 | 0 | 0 |
| Tlast | MANTRA – PKNCA | 792 | 4.4e-16 | 0 | 0 |
| Tlast | opnca – PKNCA | 792 | 4.4e-16 | 0 | 0 |
| AUClast | MANTRA – opnca | 792 | 0.0e+00 | 0 | 0 |
| AUClast | MANTRA – PKNCA | 792 | 3.5e-16 | 0 | 0 |
| AUClast | opnca – PKNCA | 792 | 3.5e-16 | 0 | 0 |
| CL | opnca – PKNCA | 264 | 2.2e-15 | 0 | 0, and 264 first-dose clearances PKNCA does not give |
| λz | opnca – PKNCA | 264 | 7.8e-16 | 0 | 0 |
| t½ | opnca – PKNCA | 264 | 3.7e-15 | 0 | 0 |
| AUCinf,obs | opnca – PKNCA | 264 | 4.4e-15 | 0 | 0 |
| CL/F | opnca – PKNCA | 132 | 1.9e-15 | 0 | 0, and 132 first-dose clearances PKNCA does not give |

opnca: `opnca 0.1.4`; PKNCA 0.12.1.9000; run at `46faebb52d`.
<!-- comparison:end -->

<!-- evidence-tier: full -->
