# Replicated recovery of a moving switch instant (issue #303)

The single-population study on [the clocks page](../README.md) ("Switch instants that move with the
parameters") fits one simulated population and checks that each estimate lands within three standard
errors of the truth. This page repeats that design on 100 independent populations per arm. It
reports how often each Wald interval covers the truth, the bias, and the spread. A single fit cannot
show any of these.

`validation/scripts/clocks_switch_replicates.py` simulates every replicate with NumPy from a closed
form, with no MANTRA code. Each one gets its own seed. It fits each replicate with `mantra fit`, using
the default optimizer, from the single study's perturbed start. There are two arms:

- **`kink`.** The input `(R / TLAG) relu(time - T)` turns on at `T = TLAG exp(ETA_T)`. It is fitted
  on its own data, so the model is well specified. The instant moves with a random effect, and the
  engine carries its derivatives across the switch to every order (`switch_jumps.rs`).
- **`smoothed_jump`.** Data are simulated from the jump `H(time - T) R exp(c time)` and fitted with the
  same jump under the declared `smoothing: {width: 0.5 h}`. That is a declared approximation of the
  data's model, so its numbers are a finding, not a gate.

Every replicate stays in the denominators. A fit that fails, does not converge or has no qualified
uncertainty report counts as not covering, and is named with its reason. `render_clocks_replicates.py`
renders the tables from `reports/switch_replicates.json`, which is stamped with the revision it ran
at. The every-commit slice, one replicate per arm, is [`README.smoke.md`](README.smoke.md). The full
tier runs on demand: `just on-demand clocks-replicates`.

## Design

<!-- replicates-design:start -->
Not yet run.
<!-- replicates-design:end -->

## Denominators

<!-- replicates-denominators:start -->
Not yet run.
<!-- replicates-denominators:end -->

## Recovery and coverage

The coverage is the share of all replicates, failures included, whose interval
`estimate ± 1.96 SE` holds the truth. Its Monte Carlo standard error is `sqrt(p (1 - p) / n)`. The
z column is `(estimate - truth) / SE` over the usable fits. If the standard errors are calibrated,
its mean is near 0 and its SD near 1.

<!-- replicates-parameters:start -->
Not yet run.
<!-- replicates-parameters:end -->

<!-- replicates-figure:start -->
Not yet run.
<!-- replicates-figure:end -->

## Criteria

These were stated before the full run, and apply to the well-specified `kink` arm only:
- at least 95% of its replicates are usable;
- every parameter's coverage is at least 0.85.

With 100 replicates, a nominal 95% interval falls below 0.85 with a probability under 1e-4.

<!-- replicates-verdicts:start -->
Not yet run.
<!-- replicates-verdicts:end -->
