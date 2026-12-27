# NCA predictive checks

`mantra nca-check` (issue #87) compares an NCA of the observed profiles with the same NCA of every
simulated replicate of them. It reads artifacts and runs nothing but the NCA. The simulation is
`mantra simulate MODEL EVENTS --replicates N --seed S`, or `--fit FIT` for a fitted model. With
`--fit` the simulation must be of the fitted package, and without it of the package as given (the
semantic hashes are compared and a mismatch is refused). A simulation drawn with parameter uncertainty
(`--parameter-uncertainty-report`) makes it a check with parameter uncertainty. Otherwise the summary
says it is a fixed-estimate check. `mantra plot nca-check` draws it.

```sh
mantra simulate model.json events.json --fit fit.json --replicates 200 --seed 87 --output sim.json
mantra nca-check model.json events.json --fit fit.json --simulation sim.json --request nca.json \
  --opnca ~/opnca/target/release/opnca --output nca_summary.json
mantra plot nca-check nca_summary.json --output nca.figure.json
mantra plot nca-check nca_summary.json --view percentiles --output nca_percentiles.figure.json
```

## The request

`mantra.nca-check-request/v1alpha1` (`schemas/nca-check-request.schema.json`) declares the recipe in
full; no setting is left to a provider's default.

- **`endpoint`**: the endpoint profiled, required where the model has several.
- **`profiles`**: which doses start a profile (`first`, `last`, `each`) and where it ends:
  - `next_dose`: `[dose, next dose)`;
  - `last_record`: every later record;
  - `duration {length}`: `[dose, dose + length]`, cut at the next dose if it comes first.

  A record at the next dose's time belongs to the next profile, as its time zero. Doses at one time
  make one dose (amounts summed; different routes there are refused).
- **`time`**: `actual` (record time less dose time) or `nominal` (the records' and the dose's declared
  `nominal_time`). A record or dose without one is refused by name, never filled from the actual time.
- **`metrics`**: each `{metric, provider}`. The same metric may come from both providers.
- **`integration`**: `linear_trapezoid` or `linear_up_log_down`. Under log-down, a fall to a non-positive
  value is integrated linearly, as in NCA software.
- **`blq`**: a treatment per position (`exclude`, `zero`, `half_lloq`, `lloq_over_sqrt2`), with
  opnca's positions:
  - `predose`: at or before the dose time;
  - `terminal`: after the dose with no quantifiable value later;
  - `postdose`: any other.
- **`simulated_lloq`**: simulated values below it are below the limit, with it as their limit. The
  observed side uses each record's own state and limit.
- **`terminal`**: required for any terminal metric: `minimum_points`, `adjusted_r2_tolerance`,
  `exclude_tmax`, optional `minimum_adjusted_r2` and `maximum_extrapolated_percent`.
- **`iv_bolus_c0`**: `none` integrates an IV-bolus profile without a sample at the dose time from its
  first sample and flags it `leading_area_missing`. `back_extrapolate` (opnca only) adds the area from
  a log-linear back-extrapolation.
- **`tau`**: the dosing interval, required for the steady-state metrics (each profile one interval).
- **`statistics`** (`quantile {probability}`, `mean`, `geometric_mean`), `quantile_type`, `interval`
  (the level across replicates), `minimum_profiles`, `design_assumptions` (printed on every figure),
  `failure_policy` (`keep_in_denominator` or `refuse`).

## The same question about any derived metric

A derived-metric check's `comparison` view (`docs/vpc.md`, "Derived-metric checks") asks the same two
questions of any scalar, time, fraction or count per subject: where each subject falls among its own
simulations, and where a population statistic falls among the replicates'. Both use one comparison.

- **Cmax agrees** between the two, bit for bit, where both read the same records under the same limit rule:
  one dose, a window to the last record, values below the limit left out
  (`validation/scripts/vpc_derived_evidence.py` holds it).
- **An integral need not.** `integral` covers the window the request declares, by its declared
  interpolation; AUClast runs from the dose to each profile's own last measurable sample.
- **Units differ.** Here a unit is a dose profile, there a subject: a subject's repeated doses are several
  profiles, never one.

## Profiles

A profile's records are the endpoint's observation-class records in its window. Records the observed
data hold as missing or excluded are left out on both sides and counted, so each simulated profile has
exactly the observed profile's records. Records censored above or between limits, and aggregate
records, are refused by name.

Below-limit values are treated by the one rule before any provider sees the profile, so two providers
differ only in their algorithms. A profile with no samples left, two samples at one time
(`duplicate_times`), or a substitution that needs a limit it lacks (`below_limit_without_limit`) has no
value for any metric. A replicate with no value at some record of a profile (a failed subject
simulation) gives that profile `simulation_absent`. Every such profile stays in the denominator with its
reason.

## Providers

**MANTRA** computes Cmax, Tmax, Cmin, Tmin, Clast, Tlast and AUClast with the derived metrics' sampled
reducers (`mantra_engine::derived_metrics::sampled_profile`), the same functions the derived-metric
reports use on samples.

- Extrema are exact, and ties take the first time.
- Clast and Tlast are the last positive sample (PKNCA's reading: a trailing zero is not measurable).
- AUClast integrates from the first sample to Tlast.
- Fewer than two samples is `empty_window`, and no positive sample is `no_positive_sample`.

A terminal, dose-dependent or steady-state metric named with this provider is refused by name.

**opnca** computes any metric of the list (`lambda_z`, `half_life`, `aucinf_obs`, `aucinf_pred`,
`pct_auc_extrapolated`, `cl`, `cl_f`, `vz`, `vz_f`, `mrt_inf`, `auctau`, `cavgss`, `fluctuation_pct`,
`swing_pct`, and the exposure metrics).

- **Run:** every treated profile instance of the check (observed and simulated) goes into one CSV
  table, and `opnca calculate` runs on it once as a subprocess. The integration, terminal rule, `tau`,
  C0 rule, engine, BLQ and missing policies are all passed explicitly.
- **Bounds:** the run is limited by `--opnca-timeout` (600 s).
- **Results:** its `opnca-results/v4` JSON is read back per profile and metric, statuses and flags in
  snake case.
- **Record:** the summary records the opnca version, the arguments, the digest of the table and
  opnca's own `plan_hash` and `input_hash`.
- **Locating it:** the binary is `--opnca`, else `MANTRA_OPNCA`, else `opnca` on `PATH`; none is a
  refusal by name.
- **Refusals:** a result for a profile or metric the table does not explain, or an estimand other than
  `ObservedOnly`, is refused.

## The summary

`mantra.nca-check-summary/v1alpha1` keeps per-profile values and population statistics apart.

- **Profiles:** dose, route, records, below-limit counts, missing and excluded records.
- **Per metric:**
  - the observed estimable count and the not-estimable reasons;
  - each statistic over the observed profiles;
  - each replicate's statistic over its own estimable profiles, with the median and interval of the
    defined ones, and the observed statistic's place among them (ties count half);
  - the simulated not-estimable reasons over every replicate, and the fewest and most estimable
    profiles in a replicate;
  - per profile: the observed value, status and flags, its simulated median and interval, and its
    percentile among its own simulations.
- **Statistic rules:** a statistic over fewer than `minimum_profiles` values is undefined, by reason.
  A geometric mean of a non-positive value or of a time is undefined. Means are left-to-right sums.

## Figures

`mantra plot nca-check` draws one panel per metric, with the provider named where a metric comes from
two.

- **`--view statistics`** (default; `--statistic p50`, `mean`, ...): a histogram of the replicates'
  statistic (Freedman–Diaconis bins). Beneath it is their median and interval; the observed statistic
  is a vertical segment, and its percentile is in the notes.
- **`--view percentiles`** (`--bins 10`): each observed profile's percentile as a density on `[0, 1]`
  against the uniform, with the count outside the interval and the count expected.

## Evidence

`validation/nca_check/README.md` holds the evidence:
- an independent NumPy oracle of every value of three recipes;
- a misspecified control the check detects;
- the refusals;
- on demand (`just nca-check-comparison`), MANTRA against opnca against PKNCA on 792 profiles under
  both integration rules.
