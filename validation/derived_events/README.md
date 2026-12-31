# Derived events: responders, censored event times, recurrent counts, running windows

Issue #255 extends the derived-metric layer of issue #64
(`mantra.derived-metric-request/v1alpha2`; `v1alpha1` is still read, unchanged): declared series
(a change from an explicit baseline, cumulative and trailing moving time averages), conditions and
responders as typed indicators, censoring-aware times to a condition, crossing and episode counts
under a declared event definition (hysteresis, minimum dwell, refractory), burden integrals,
slopes, exact tail probabilities from the endpoint's own observation law, type-specific population
summaries, empirical Bayes estimates read from an artifact, and decision criteria that reduce the
new outputs (`docs/derived-metrics.md`).

Every case runs through the real `mantra metrics` and `mantra design` commands
(`validation/scripts/run_derived_events_cases.py`). Each checked quantity is compared with an
independent reference (`validation/scripts/derived_events_oracle.py`): closed-form trajectories
(a two-dose oral Bateman curve, a three-dose IV bolus with jumps, the undamped oscillator
`x = 2 sin(0.5 t)` as a two-state linear `generic_ode`), scipy `brentq` on dense grids, `quad`,
`scipy.stats.binom`/`betabinom`, and plain Monte Carlo. No algorithm is shared with the engine.

**229/229 checks agree.**

| group | checks | agree |
|---|---|---|
| Interval and running averages | 29 | 29 |
| Baseline-relative response and responder rates | 28 | 28 |
| Event time and censoring | 33 | 33 |
| Recurrent crossings and episodes | 31 | 31 |
| Observation-distribution estimands | 56 | 56 |
| Variability, EBE sources and threads | 16 | 16 |
| Decision integration (#66) | 36 | 36 |

## Interval and running averages

`time_weighted_average` is the fixed-window average `integral_a^b y dt / (b - a)` of the
trajectory itself, not a mean of grid points. A cumulative or trailing moving average is a
declared series. It is read off prefix sums of one adaptive integral over every window edge,
the same integral, and it agrees with the closed form to 1e-7 at windows that cross the second
dose. Where a moving window is not fully inside the trajectory window, `non_evaluable` reports
`incomplete_window` and `shorten_and_report` averages the available part, marking each such point
as shortened. The sampled schedule's trapezoid is a different estimand, and it is reported as one.

![Averages](assets/averages.png)

## Baseline-relative response

A responder is a typed indicator at a declared assessment, with its margin `value - threshold`.
The baseline, direction, threshold, equality convention (`greater_than_or_equal`) and unit (`%`)
are all in the request. The same trajectory compared with 50 on the identity series asks a
different question, and it gets a different answer. A zero reference is `reference_zero`, a
declared covariate in its explicit missing state is `reference_missing`, and a declared event
series is a step reference that changes at its records.

![Baseline](assets/baseline.png)

![Population](assets/population.png)

## Event time and censoring

A time to a condition is a tagged observation, never an overloaded number:

- `exact_event`: a bracketed root or a jump on a continuous trajectory.
- `detected_at_visit`, `interval_censored` or `interpolated`: the declared detection rule on a
  schedule.
- `right_censored`: at the horizon. A sustained condition is right-censored at
  `horizon - sustained_for`, the last start a confirmation could still be seen for.
- `already_met_at_start`: the default prevalence convention.

A sample removed at a reporting limit is known to lie beyond it. With an LLOQ of 0.3 the condition
`< 0.5` is still decided at every visit, so every realisation is interval-censored. The condition
`< 0.2` is not decided, so follow-up for the event ends at the last visit known not to qualify.
Both censorings stay visible.

![Event times](assets/events.png)

## Recurrent crossings and episodes

Crossings are enumerated segment by segment, and a jump across a dose is a crossing at the dose
time. A tangential touch (the oscillator at its amplitude) is contact: it is counted in the
detection certificate, never as a crossing or an episode. Episodes are delimited by the declared
rules, applied in this order: hysteresis, then the minimum dwell, then refractory merging. On
noisy hourly visits, hysteresis never raises a realisation's count and the dwell never raises it
further. Both move the mean toward the noise-free count.

![Recurrent](assets/recurrent.png)

![Noisy visits](assets/noisy_counts.png)

## Observation-distribution estimands

`probability_of_condition` is the exact tail of the endpoint's compiled law at the prediction,
with inclusive and exclusive bounds kept apart (`P[Y >= 7]` is not `P[Y > 7]`). Simulated
observations through the same sampler `mantra simulate` uses agree with it within 4 Monte Carlo
standard errors. A likelihood whose draw needs record history is refused by name:

| case | refusal |
|---|---|
| refused_hidden_markov | unsupported feature: observed_outcome does not support a hidden-Markov likelihood (hidden_markov_likelihood): its records a |
| refused_observed_lag | unsupported feature: observed_outcome does not support observed-lag likelihoods: the lag chain needs the previous simulated |
| ebe_wrong_model | validation error: the population_evaluation records model hash 0b1283cddfbd40ca7e1e6af1db24ca3fb6d5887995dac9872a9fff846387 |
| ebe_unknown_subject | validation error: the population_evaluation has no subject nobody |

![Tails](assets/tails.png)

## Variability and empirical Bayes sources

An `ebe` source reads a subject's conditional mode from a population evaluation or a diagnostics
report. It checks the artifact's model hash, the effects' labels, order and dimension, and that
the mode converged. The metrics run on that subject only, and they are identical to the same
vector given explicitly. A population run at one and at four threads is bitwise identical.

## Decision integration (#66)

Criteria reduce the new outputs explicitly: `indicator_rate`, `expected_count`,
`zero_event_probability`, `count_quantile`, `event_probability` and
`restricted_mean_event_time`. A mean or a loss of event times is refused by name. Gradients are
certified only where they exist. At 120 mg, the exact decision gradients agree with central
differences of the same command at plus or minus 0.05 mg:

| criterion | MANTRA gradient | central difference | difference |
|---|---|---|---|
| excess | 0.516382 | 0.516382 | 7.51009e-09 |
| probability | 5.81579e-05 | 5.81884e-05 | 3.04204e-08 |
| restricted | 0.0333914 | 0.0333914 | 2.02766e-09 |

A responder rate, a count reduction and an event probability by a time are reported as
`non_differentiable`, with a reason. Enumeration still searches them, and each candidate's
values match the closed form.

![Decision](assets/decision.png)

## Every check

### Interval and running averages

| case | metric | quantity | MANTRA | reference | tolerance | agrees |
|---|---|---|---|---|---|---|
| averages_continuous | twa | value | 2.02209 | 2.02209 | 1e-07 | yes |
| averages_continuous | cum_values | t=1 | 1.94405 | 1.94405 | 1e-07 | yes |
| averages_continuous | cum_values | t=4 | 2.89032 | 2.89032 | 1e-07 | yes |
| averages_continuous | cum_values | t=12 | 2.81998 | 2.81998 | 1e-07 | yes |
| averages_continuous | cum_values | t=24 | 2.02209 | 2.02209 | 1e-07 | yes |
| averages_continuous | avg4_values | t=2 | incomplete_window | incomplete_window | 0 | yes |
| averages_continuous | avg4_values | t=4 | 2.89032 | 2.89032 | 1e-07 | yes |
| averages_continuous | avg4_values | t=6 | 2.65598 | 2.65598 | 1e-07 | yes |
| averages_continuous | avg4_values | t=10 | 2.57901 | 2.57901 | 1e-07 | yes |
| averages_continuous | avg4_values | t=12 | 3.72408 | 3.72408 | 1e-07 | yes |
| averages_continuous | avg4_values | t=24 | 0.450312 | 0.450312 | 1e-07 | yes |
| averages_continuous | avg4_short_values | t=0.5 | 1.19787 | 1.19787 | 1e-07 | yes |
| averages_continuous | avg4_short_values | shortened t=0.5 | true | true | 0 | yes |
| averages_continuous | avg4_short_values | t=2 | 2.67199 | 2.67199 | 1e-07 | yes |
| averages_continuous | avg4_short_values | shortened t=2 | true | true | 0 | yes |
| averages_continuous | avg4_short_values | t=4 | 2.89032 | 2.89032 | 1e-07 | yes |
| averages_continuous | avg4_short_values | shortened t=4 | false | false | 0 | yes |
| averages_continuous | avg4_short_values | t=10 | 2.57901 | 2.57901 | 1e-07 | yes |
| averages_continuous | avg4_short_values | shortened t=10 | false | false | 0 | yes |
| averages_continuous | avg4_max | value | 3.81508 | 3.81508 | 1e-06 | yes |
| averages_continuous | cum_at_24 | equals twa | 2.02209 | 2.02209 | 1e-09 | yes |
| averages_sampled | twa | value | 1.95087 | 1.95087 | 1e-09 | yes |
| averages_sampled | twa | differs from continuous | true | true | 0 | yes |
| averages_sampled | avg4_values | t=4 | 2.74206 | 2.74206 | 1e-07 | yes |
| averages_sampled | avg4_values | t=10 | 2.12855 | 2.12855 | 1e-07 | yes |
| averages_sampled | avg4_values | t=24 | 0.474075 | 0.474075 | 1e-07 | yes |
| averages_sampled | cum_values | t=4 | 2.74206 | 2.74206 | 1e-07 | yes |
| averages_sampled | cum_values | t=12 | 2.61769 | 2.61769 | 1e-07 | yes |
| averages_sampled | cum_values | t=24 | 1.95087 | 1.95087 | 1e-07 | yes |

### Baseline-relative response and responder rates

| case | metric | quantity | MANTRA | reference | tolerance | agrees |
|---|---|---|---|---|---|---|
| baseline_response | responder_7 | state | false | false | 0 | yes |
| baseline_response | responder_7 | margin | -5.85412 | -5.85412 | 1e-09 | yes |
| baseline_response | responder_24 | state | true | true | 0 | yes |
| baseline_response | raw_above_50 | state | false | false | 0 | yes |
| baseline_response | time_to_response | state | exact_event | exact_event | 0 | yes |
| baseline_response | time_to_response | time since baseline | 3.55555 | 3.55555 | 1e-07 | yes |
| baseline_response | pct_change_7 | value | 44.1459 | 44.1459 | 1e-09 | yes |
| baseline_response | from_covariate_6 | value | -39.9105 | -39.9105 | 1e-09 | yes |
| baseline_response | missing_covariate | status | reference_missing | reference_missing | 0 | yes |
| baseline_response | from_series | t=6 (REF = 2) | -0.197314 | -0.197314 | 1e-09 | yes |
| baseline_response | from_series | t=14 (REF = 1) | 1.16755 | 1.16755 | 1e-09 | yes |
| baseline_response | from_zero | status | reference_zero | reference_zero | 0 | yes |
| responder_population | subject-1: rate | vs Monte Carlo | 0.515 | 0.51045 | 0.0632317 | yes |
| responder_population | subject-1: denominators | true + false | 1000 | 1000 | 0 | yes |
| responder_population | subject-1: P[T <= 4] | vs Monte Carlo | 0.039 | 0.031465 | 0.0270816 | yes |
| responder_population | subject-1: P[T <= 8] | vs Monte Carlo | 0.485 | 0.48955 | 0.0682317 | yes |
| responder_population | subject-1: P[T <= 22] | vs Monte Carlo | 0.999 | 0.998585 | 0.00975478 | yes |
| responder_population | subject-1: restricted mean | vs Monte Carlo | 8.45442 | 8.51074 | 0.38899 | yes |
| responder_population | subject-1: non-events kept | events + censored | 1000 | 1000 | 0 | yes |
| responder_population | subject-2: rate | vs Monte Carlo | 0.492 | 0.51045 | 0.0632317 | yes |
| responder_population | subject-2: denominators | true + false | 1000 | 1000 | 0 | yes |
| responder_population | subject-2: P[T <= 4] | vs Monte Carlo | 0.034 | 0.031465 | 0.0270816 | yes |
| responder_population | subject-2: P[T <= 8] | vs Monte Carlo | 0.508 | 0.48955 | 0.0682317 | yes |
| responder_population | subject-2: P[T <= 22] | vs Monte Carlo | 0.999 | 0.998585 | 0.00975478 | yes |
| responder_population | subject-2: restricted mean | vs Monte Carlo | 8.43514 | 8.51074 | 0.38899 | yes |
| responder_population | subject-2: non-events kept | events + censored | 1000 | 1000 | 0 | yes |
| responder_typical | subject-1: above_0_8 | state | true | true | 0 | yes |
| responder_typical | subject-2: above_0_8 | state | true | true | 0 | yes |

### Event time and censoring

| case | metric | quantity | MANTRA | reference | tolerance | agrees |
|---|---|---|---|---|---|---|
| event_times_continuous | first | time | 0.454177 | 0.454177 | 1e-07 | yes |
| event_times_continuous | after_6 | time since 6 | 2.15298 | 2.15298 | 1e-07 | yes |
| event_times_continuous | never | state | right_censored | right_censored | 0 | yes |
| event_times_continuous | never | censored at | 24 | 24 | 0 | yes |
| event_times_continuous | restricted_never | value | 24 | 24 | 0 | yes |
| event_times_continuous | prevalent | state | already_met_at_start | already_met_at_start | 0 | yes |
| event_times_continuous | prevalent_incident | time | 0 | 0 | 0 | yes |
| event_times_continuous | sustained_3 | time | 0.454177 | 0.454177 | 1e-07 | yes |
| event_times_continuous | sustained_8 | state | right_censored | right_censored | 0 | yes |
| event_times_continuous | sustained_8 | censored at horizon - 8 | 16 | 16 | 0 | yes |
| event_times_sampled_visit_time | below_1 | state | detected_at_visit | detected_at_visit | 0 | yes |
| event_times_sampled_visit_time | below_1 | time | 10 | 10 | 1e-09 | yes |
| event_times_sampled_visit_time | above_2 | state | detected_at_visit | detected_at_visit | 0 | yes |
| event_times_sampled_visit_time | above_2 | time | 1 | 1 | 1e-09 | yes |
| event_times_sampled_interval | below_1 | state | interval_censored | interval_censored | 0 | yes |
| event_times_sampled_interval | below_1 | lower | 6 | 6 | 1e-09 | yes |
| event_times_sampled_interval | below_1 | upper | 10 | 10 | 1e-09 | yes |
| event_times_sampled_interval | above_2 | state | interval_censored | interval_censored | 0 | yes |
| event_times_sampled_interval | above_2 | lower | 0 | 0 | 1e-09 | yes |
| event_times_sampled_interval | above_2 | upper | 1 | 1 | 1e-09 | yes |
| event_times_sampled_interval | below_1 | the exact time lies in the interval | true | true | 0 | yes |
| event_times_sampled_linear_interpolation | below_1 | state | interpolated | interpolated | 0 | yes |
| event_times_sampled_linear_interpolation | below_1 | time | 8.2739 | 8.2739 | 1e-09 | yes |
| event_times_sampled_linear_interpolation | above_2 | state | interpolated | interpolated | 0 | yes |
| event_times_sampled_linear_interpolation | above_2 | time | 0.644077 | 0.644077 | 1e-09 | yes |
| blq_events_settled | realisations with a sample below the LLOQ | count > 0 | true | true | 0 | yes |
| blq_events_settled | denominator | every realisation reported | 400 | 400 | 0 | yes |
| blq_events_settled | unknown visit states | none | true | true | 0 | yes |
| blq_events_settled | event state | interval-censored | true | true | 0 | yes |
| blq_events_unsettled | realisations with a sample below the LLOQ | count > 0 | true | true | 0 | yes |
| blq_events_unsettled | denominator | every realisation reported | 400 | 400 | 0 | yes |
| blq_events_unsettled | right-censored before the horizon | count > 0 | true | true | 0 | yes |
| blq_events_unsettled | event state | right-censored | true | true | 0 | yes |

### Recurrent crossings and episodes

| case | metric | quantity | MANTRA | reference | tolerance | agrees |
|---|---|---|---|---|---|---|
| recurrent_oscillator | count_1 | count | 7 | 7 | 0 | yes |
| recurrent_oscillator | rising_1 | count | 4 | 4 | 0 | yes |
| recurrent_oscillator | third_1 | time | 13.6136 | 13.6136 | 1e-08 | yes |
| recurrent_oscillator | last_1 | time | 38.7463 | 38.7463 | 1e-08 | yes |
| recurrent_oscillator | touch_2 | count | 0 | 0 | 0 | yes |
| recurrent_oscillator | touch_2 | tangential contacts > 0 | true | true | 0 | yes |
| recurrent_oscillator | episodes_touch | count | 0 | 0 | 0 | yes |
| recurrent_oscillator | episodes_1 | count | 4 | 4 | 0 | yes |
| recurrent_oscillator | episodes_1 | episode at 1.047 | 1.0472 | 1.0472 | 1e-08 | yes |
| recurrent_oscillator | episodes_1 | episode end 5.236 | 5.23599 | 5.23599 | 1e-08 | yes |
| recurrent_oscillator | episodes_1 | episode at 13.614 | 13.6136 | 13.6136 | 1e-08 | yes |
| recurrent_oscillator | episodes_1 | episode end 17.802 | 17.8024 | 17.8024 | 1e-08 | yes |
| recurrent_oscillator | episodes_1 | episode at 26.180 | 26.1799 | 26.1799 | 1e-08 | yes |
| recurrent_oscillator | episodes_1 | episode end 30.369 | 30.3687 | 30.3687 | 1e-08 | yes |
| recurrent_oscillator | episodes_1 | episode at 38.746 | 38.7463 | 38.7463 | 1e-08 | yes |
| recurrent_oscillator | episodes_1 | episode end 40.000 | 40 | 40 | 1e-08 | yes |
| recurrent_oscillator | episodes_refractory | count | 2 | 2 | 0 | yes |
| recurrent_oscillator | excess_1 | value | 8.79632 | 8.79632 | 1e-06 | yes |
| recurrent_oscillator | deficit_1 | value | 46.4287 | 46.4287 | 1e-06 | yes |
| recurrent_oscillator | fraction_1 | value | 0.345502 | 0.345502 | 1e-08 | yes |
| recurrent_oscillator | slope_0 | value | 1 | 1 | 1e-08 | yes |
| recurrent_oscillator | max_rate | value | 1 | 1 | 1e-06 | yes |
| recurrent_iv_jumps | count_3 | count | 5 | 5 | 0 | yes |
| recurrent_iv_jumps | rising_3 | count | 2 | 2 | 0 | yes |
| recurrent_iv_jumps | episodes_3 | count listed | 3 | 3 | 0 | yes |
| recurrent_iv_jumps | episodes_3 | first is prevalent, not counted | true | true | 0 | yes |
| recurrent_iv_jumps | excess_3 | value | 12.1094 | 12.1094 | 1e-06 | yes |
| recurrent_noisy_visits | hysteresis <= raw | every realisation | true | true | 0 | yes |
| recurrent_noisy_visits | dwell <= hysteresis | every realisation | true | true | 0 | yes |
| recurrent_noisy_visits | noise inflates the raw count | mean raw > noise-free | true | true | 0 | yes |
| recurrent_noisy_visits | hysteresis is closer to the noise-free count |  | true | true | 0 | yes |

### Observation-distribution estimands

| case | metric | quantity | MANTRA | reference | tolerance | agrees |
|---|---|---|---|---|---|---|
| exact_tail_binomial | p_greater_than_or_equal_7_at_1 | P | 0.999423 | 0.999423 | 1e-09 | yes |
| exact_tail_binomial | p_greater_than_or_equal_7_at_1 | basis | exact_conditional_tail | exact_conditional_tail | 0 | yes |
| exact_tail_binomial | p_greater_than_7_at_1 | P | 0.992456 | 0.992456 | 1e-09 | yes |
| exact_tail_binomial | p_greater_than_7_at_1 | basis | exact_conditional_tail | exact_conditional_tail | 0 | yes |
| exact_tail_binomial | p_less_than_3_at_1 | P | 4.76986e-10 | 4.76986e-10 | 1e-09 | yes |
| exact_tail_binomial | p_less_than_3_at_1 | basis | exact_conditional_tail | exact_conditional_tail | 0 | yes |
| exact_tail_binomial | p_less_than_or_equal_3_at_1 | P | 2.85786e-08 | 2.85786e-08 | 1e-09 | yes |
| exact_tail_binomial | p_less_than_or_equal_3_at_1 | basis | exact_conditional_tail | exact_conditional_tail | 0 | yes |
| exact_tail_binomial | p_greater_than_or_equal_7_at_6 | P | 0.958599 | 0.958599 | 1e-09 | yes |
| exact_tail_binomial | p_greater_than_or_equal_7_at_6 | basis | exact_conditional_tail | exact_conditional_tail | 0 | yes |
| exact_tail_binomial | p_greater_than_7_at_6 | P | 0.84171 | 0.84171 | 1e-09 | yes |
| exact_tail_binomial | p_greater_than_7_at_6 | basis | exact_conditional_tail | exact_conditional_tail | 0 | yes |
| exact_tail_binomial | p_less_than_3_at_6 | P | 5.53603e-06 | 5.53603e-06 | 1e-09 | yes |
| exact_tail_binomial | p_less_than_3_at_6 | basis | exact_conditional_tail | exact_conditional_tail | 0 | yes |
| exact_tail_binomial | p_less_than_or_equal_3_at_6 | P | 9.18707e-05 | 9.18707e-05 | 1e-09 | yes |
| exact_tail_binomial | p_less_than_or_equal_3_at_6 | basis | exact_conditional_tail | exact_conditional_tail | 0 | yes |
| exact_tail_binomial | p_greater_than_or_equal_7_at_12 | P | 0.999578 | 0.999578 | 1e-09 | yes |
| exact_tail_binomial | p_greater_than_or_equal_7_at_12 | basis | exact_conditional_tail | exact_conditional_tail | 0 | yes |
| exact_tail_binomial | p_greater_than_7_at_12 | P | 0.993996 | 0.993996 | 1e-09 | yes |
| exact_tail_binomial | p_greater_than_7_at_12 | basis | exact_conditional_tail | exact_conditional_tail | 0 | yes |
| exact_tail_binomial | p_less_than_3_at_12 | P | 2.48765e-10 | 2.48765e-10 | 1e-09 | yes |
| exact_tail_binomial | p_less_than_3_at_12 | basis | exact_conditional_tail | exact_conditional_tail | 0 | yes |
| exact_tail_binomial | p_less_than_or_equal_3_at_12 | P | 1.62289e-08 | 1.62289e-08 | 1e-09 | yes |
| exact_tail_binomial | p_less_than_or_equal_3_at_12 | basis | exact_conditional_tail | exact_conditional_tail | 0 | yes |
| monte_carlo_binomial | ge7_at_6 | Monte Carlo rate vs exact | 0.95925 | 0.958599 | 0.0128496 | yes |
| monte_carlo_binomial | le3_at_12 | Monte Carlo rate vs exact | 0 | 1.62289e-08 | 0.000258057 | yes |
| exact_tail_beta_binomial | p_greater_than_or_equal_7_at_1 | P | 0.979378 | 0.979378 | 1e-09 | yes |
| exact_tail_beta_binomial | p_greater_than_or_equal_7_at_1 | basis | exact_conditional_tail | exact_conditional_tail | 0 | yes |
| exact_tail_beta_binomial | p_greater_than_7_at_1 | P | 0.929362 | 0.929362 | 1e-09 | yes |
| exact_tail_beta_binomial | p_greater_than_7_at_1 | basis | exact_conditional_tail | exact_conditional_tail | 0 | yes |
| exact_tail_beta_binomial | p_less_than_3_at_1 | P | 2.49053e-05 | 2.49053e-05 | 1e-09 | yes |
| exact_tail_beta_binomial | p_less_than_3_at_1 | basis | exact_conditional_tail | exact_conditional_tail | 0 | yes |
| exact_tail_beta_binomial | p_less_than_or_equal_3_at_1 | P | 0.000188014 | 0.000188014 | 1e-09 | yes |
| exact_tail_beta_binomial | p_less_than_or_equal_3_at_1 | basis | exact_conditional_tail | exact_conditional_tail | 0 | yes |
| exact_tail_beta_binomial | p_greater_than_or_equal_7_at_6 | P | 0.72562 | 0.72562 | 1e-09 | yes |
| exact_tail_beta_binomial | p_greater_than_or_equal_7_at_6 | basis | exact_conditional_tail | exact_conditional_tail | 0 | yes |
| exact_tail_beta_binomial | p_greater_than_7_at_6 | P | 0.56302 | 0.56302 | 1e-09 | yes |
| exact_tail_beta_binomial | p_greater_than_7_at_6 | basis | exact_conditional_tail | exact_conditional_tail | 0 | yes |
| exact_tail_beta_binomial | p_less_than_3_at_6 | P | 0.0128659 | 0.0128659 | 1e-09 | yes |
| exact_tail_beta_binomial | p_less_than_3_at_6 | basis | exact_conditional_tail | exact_conditional_tail | 0 | yes |
| exact_tail_beta_binomial | p_less_than_or_equal_3_at_6 | P | 0.0352849 | 0.0352849 | 1e-09 | yes |
| exact_tail_beta_binomial | p_less_than_or_equal_3_at_6 | basis | exact_conditional_tail | exact_conditional_tail | 0 | yes |
| exact_tail_beta_binomial | p_greater_than_or_equal_7_at_12 | P | 0.983636 | 0.983636 | 1e-09 | yes |
| exact_tail_beta_binomial | p_greater_than_or_equal_7_at_12 | basis | exact_conditional_tail | exact_conditional_tail | 0 | yes |
| exact_tail_beta_binomial | p_greater_than_7_at_12 | P | 0.94023 | 0.94023 | 1e-09 | yes |
| exact_tail_beta_binomial | p_greater_than_7_at_12 | basis | exact_conditional_tail | exact_conditional_tail | 0 | yes |
| exact_tail_beta_binomial | p_less_than_3_at_12 | P | 1.48681e-05 | 1.48681e-05 | 1e-09 | yes |
| exact_tail_beta_binomial | p_less_than_3_at_12 | basis | exact_conditional_tail | exact_conditional_tail | 0 | yes |
| exact_tail_beta_binomial | p_less_than_or_equal_3_at_12 | P | 0.000121032 | 0.000121032 | 1e-09 | yes |
| exact_tail_beta_binomial | p_less_than_or_equal_3_at_12 | basis | exact_conditional_tail | exact_conditional_tail | 0 | yes |
| monte_carlo_beta_binomial | ge7_at_6 | Monte Carlo rate vs exact | 0.71825 | 0.72562 | 0.0284703 | yes |
| monte_carlo_beta_binomial | le3_at_12 | Monte Carlo rate vs exact | 0 | 0.000121032 | 0.000945751 | yes |
| refused_hidden_markov | refused | exit status != 0 | true | true | 0 | yes |
| refused_hidden_markov | refused | by name | true | true | 0 | yes |
| refused_observed_lag | refused | exit status != 0 | true | true | 0 | yes |
| refused_observed_lag | refused | by name | true | true | 0 | yes |

### Variability, EBE sources and threads

| case | metric | quantity | MANTRA | reference | tolerance | agrees |
|---|---|---|---|---|---|---|
| ebe_from_evaluation | subjects evaluated | the named one only | ["subject-2"] | ["subject-2"] | 0 | yes |
| ebe_from_evaluation | metrics | identical to the explicit vector | true | true | 0 | yes |
| ebe_from_evaluation | provenance eta | the evaluation's mode | true | true | 0 | yes |
| ebe_from_evaluation | provenance labels |  | ["ETA_CL", "ETA_V", "ETA_KA"] | ["ETA_CL", "ETA_V", "ETA_KA"] | 0 | yes |
| ebe_from_evaluation | provenance hash | the model's | 0b1283cddfbd40ca7e1e6af1db24ca3fb6d5887995dac9872a9fff8463876285 | 0b1283cddfbd40ca7e1e6af1db24ca3fb6d5887995dac9872a9fff8463876285 | 0 | yes |
| ebe_from_diagnostics | subjects evaluated | the named one only | ["subject-2"] | ["subject-2"] | 0 | yes |
| ebe_from_diagnostics | metrics | identical to the explicit vector | true | true | 0 | yes |
| ebe_from_diagnostics | provenance eta | the evaluation's mode | true | true | 0 | yes |
| ebe_from_diagnostics | provenance labels |  | ["ETA_CL", "ETA_V", "ETA_KA"] | ["ETA_CL", "ETA_V", "ETA_KA"] | 0 | yes |
| ebe_from_diagnostics | provenance hash | the model's | 0b1283cddfbd40ca7e1e6af1db24ca3fb6d5887995dac9872a9fff8463876285 | 0b1283cddfbd40ca7e1e6af1db24ca3fb6d5887995dac9872a9fff8463876285 | 0 | yes |
| ebe_wrong_model | refused | exit status != 0 | true | true | 0 | yes |
| ebe_wrong_model | refused | by name | true | true | 0 | yes |
| ebe_unknown_subject | refused | exit status != 0 | true | true | 0 | yes |
| ebe_unknown_subject | refused | by name | true | true | 0 | yes |
| thread_invariance | results at 1 and 4 threads | bitwise equal | true | true | 0 | yes |
| thread_invariance | summaries at 1 and 4 threads | bitwise equal | true | true | 0 | yes |

### Decision integration (#66)

| case | metric | quantity | MANTRA | reference | tolerance | agrees |
|---|---|---|---|---|---|---|
| decision_enumerate | d=40 responders | rate | 0.333333 | 0.333333 | 1e-12 | yes |
| decision_enumerate | d=40 excess | mean | 6.41091 | 6.41091 | 1e-05 | yes |
| decision_enumerate | d=40 crossings | mean count | 1 | 1 | 1e-12 | yes |
| decision_enumerate | d=40 P[T <= 4] |  | 0.666667 | 0.666667 | 1e-12 | yes |
| decision_enumerate | d=40 restricted mean |  | 2.3183 | 2.3183 | 1e-06 | yes |
| decision_enumerate | d=80 responders | rate | 0.666667 | 0.666667 | 1e-12 | yes |
| decision_enumerate | d=80 excess | mean | 22.1857 | 22.1857 | 1e-05 | yes |
| decision_enumerate | d=80 crossings | mean count | 1.83333 | 1.83333 | 1e-12 | yes |
| decision_enumerate | d=80 P[T <= 4] |  | 0.333333 | 0.333333 | 1e-12 | yes |
| decision_enumerate | d=80 restricted mean |  | 4.99305 | 4.99305 | 1e-06 | yes |
| decision_enumerate | d=120 responders | rate | 1 | 1 | 1e-12 | yes |
| decision_enumerate | d=120 excess | mean | 41.7953 | 41.7953 | 1e-05 | yes |
| decision_enumerate | d=120 crossings | mean count | 2 | 2 | 1e-12 | yes |
| decision_enumerate | d=120 P[T <= 4] |  | 0 | 0 | 1e-12 | yes |
| decision_enumerate | d=120 restricted mean |  | 6.62696 | 6.62696 | 1e-06 | yes |
| decision_enumerate | d=160 responders | rate | 1 | 1 | 1e-12 | yes |
| decision_enumerate | d=160 excess | mean | 63.049 | 63.049 | 1e-05 | yes |
| decision_enumerate | d=160 crossings | mean count | 2 | 2 | 1e-12 | yes |
| decision_enumerate | d=160 P[T <= 4] |  | 0 | 0 | 1e-12 | yes |
| decision_enumerate | d=160 restricted mean |  | 7.7783 | 7.7783 | 1e-06 | yes |
| decision_enumerate | d=240 responders | rate | 1 | 1 | 1e-12 | yes |
| decision_enumerate | d=240 excess | mean | 107.719 | 107.719 | 1e-05 | yes |
| decision_enumerate | d=240 crossings | mean count | 2 | 2 | 1e-12 | yes |
| decision_enumerate | d=240 P[T <= 4] |  | 0 | 0 | 1e-12 | yes |
| decision_enumerate | d=240 restricted mean |  | 9.26366 | 9.26366 | 1e-06 | yes |
| decision_enumerate | selected | the feasible maximiser | {"d": [80.0]} | {"d": [80.0]} | 0 | yes |
| decision_gradient | excess | status | differentiable | differentiable | 0 | yes |
| decision_gradient | excess | gradient vs central difference | 0.516382 | 0.516382 | 0.002 | yes |
| decision_gradient | probability | status | differentiable | differentiable | 0 | yes |
| decision_gradient | probability | gradient vs central difference | 5.81579e-05 | 5.81884e-05 | 0.002 | yes |
| decision_gradient | restricted | status | differentiable | differentiable | 0 | yes |
| decision_gradient | restricted | gradient vs central difference | 0.0333914 | 0.0333914 | 0.002 | yes |
| decision_gradient | responders | status | non_differentiable | non_differentiable | 0 | yes |
| decision_gradient | crossings | status | non_differentiable | non_differentiable | 0 | yes |
| decision_gradient | event_by_6 | status | non_differentiable | non_differentiable | 0 | yes |
| decision_gradient | restricted_mean | status | non_differentiable | non_differentiable | 0 | yes |

Regenerate with `just derived-events` (run by `just validation`).
