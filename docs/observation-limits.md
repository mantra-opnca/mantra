# Expected information under a declared limit of quantification (issue #51)

An expected information averages over what a study would report. Where an assay has a lower limit
`L`, a record is reported as its value when `Y >= L` and as the event `Y < L` otherwise. The
expected information of the reported records averages over both branches:

$$
I(\theta) = \sum_i E\left[ s_i(R_i)\, s_i(R_i)^T \right], \qquad s_i = \nabla_\theta \ln p(R_i),
$$

with $R_i$ the **joint** reported history of unit $i$. The records of a unit share its random effects,
so this is never a sum over records, and no per-record weight for a censored record is used.

## The limit is declared

A limit is a fact about the assay, carried by an analysis request. It is never a default of a model
package and never read off the rows of a data set.

- One fixed limit per endpoint (in a design: per sample), with its unit. A limit is never converted: it
  must be in the unit of the endpoint's observations.
- Every censored record must be left-censored at its endpoint's declared limit, and no reported value may lie
  below it. Another limit, an upper limit or an interval, and a censored record of an endpoint with no
  declared limit are each refused by name.
- Missing, excluded and dose records are untouched.
- Covered likelihoods: the built-in continuous error models, continuous library distributions and
  transform-both-sides laws. Process noise, discrete, mixed, hidden-Markov and event-time laws are
  refused by name.

## In a fit's uncertainty report

```json
{
  "schema_version": "mantra.parameter-uncertainty-request/v1alpha1",
  "metric_operator": "expected_block_product_information",
  "observation_limits": {
    "limits": [{"endpoint": "DV", "lloq": 0.05, "unit": "mg/L"}],
    "samples": 128,
    "seed": 51,
    "maximum_relative_monte_carlo_error": 0.05
  }
}
```

The request of every latent structure (single level, occasion, group, group chain, group with
occasion) takes the same field. The structured requests have no `metric_operator`: theirs is always an
expected information.

- **Without limits**, an expected-information report over censored records is not qualified. The
  deterministic metric counts a censored record as a reported value
  (`censored_records_counted_as_reported`). A Monte Carlo metric simulates only the records that were
  censored against a limit, so its expectation is over this data set's pattern
  (`censoring_limits_undeclared`).
- **With them**, the metric is the score outer product of `LaplaceContinuous` over `samples` simulated
  replicates of the population, in eight independent batches. The report's `observation_limits`
  holds the blocks scored and failed and the largest Monte Carlo relative error of a coordinate's
  standard error.
- **Qualification.** The report is not qualified (`observation_limits_information_unqualified`)
  where a simulated block had no score, a mode search stopped short, or that error is above
  `maximum_relative_monte_carlo_error`. The rules on the metric's spectrum are unchanged.
- **Refused by name:** the observed Hessian and the Louis information (they read the censored
  likelihood already), another marginal approximation than `LaplaceContinuous`, a population mixture,
  and connection-aware draws (the estimate has no derivative along the chart).

The fit is not touched: its own metric is a preconditioner. The single-level default is still the
observed Hessian, which needs no limit declared.

## In a sampling design

A sample may declare `"lloq": {"value": 0.05, "unit": "mg/L"}`, read by the operator
`laplace_expected_under_declared_limits` (`docs/experimental-design.md`), which takes the fields of
`laplace_expected`:

- Each virtual subject's values are drawn as `laplace_expected` draws them, on the same streams, and
  each record of a limited sample is then reported or not, at every candidate design.
- `reporting_limits` gives, for the baseline, selected and reference designs in every world, the
  expected fraction below the limit by endpoint and time, and what the limits take from the
  criterion: the same operator with every value reported, on the same draws, is always in
  `operator_comparisons`.
- A design with a limit is refused under any other search operator, which would give every record a
  reported value's information. Another operator may be a comparator, where it is named.
- On fixed draws the criterion jumps where a moved record crosses its limit, and those jumps are part
  of its slope. The default central-difference step is therefore `1e-2` of the horizon, where
  `laplace_expected` takes `1e-4`. `time_derivative_check` holds the step ladder; where it
  disagrees, search a declared grid of times.
- Simulation-estimation censors its studies at the same limits.

## What it approximates

The virtual data follow the model's own law. Their score is `LaplaceContinuous`'s, so the information
is that objective's, not the exact marginal's. `validation/laplace_information/` found the two within
a tenth at 10, 30 and 60% below the limit.

## Checks

- `mantra-reference`'s `reported_information.rs` integrates the exact marginal over every pattern of
  reported and censored records, and is itself held to the scalar Gaussian's closed form.
- `crates/mantra-information/tests/declared_limits.rs` holds the operator to it: a scalar Gaussian with a
  constant and with a parameter-dependent variance from 0 to 84% below the limit, and two records
  sharing a random effect, where the sum of the records' own information is far from the truth.
- Every estimate is the same bits at 1, 2 and 8 threads.
