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
| Design | Value |
|---|---|
| subjects per replicate | 40 |
| samples per subject | 18, from 0.5 to 24 h |
| replicates per arm | 100 |
| seeds | 303000 + replicate |
| truth | `K` 0.3, `R` 5, `C` 0.05, `TLAG` 6, `SIGMA_PROP` 0.1, `omega_ETA_K` 0.09, `omega_ETA_T` 0.04 |
| start | `K` 0.24, `R` 4, `C` 0.04, `TLAG` 5.2, `SIGMA_PROP` 0.15, `omega_ETA_K` 0.15, `omega_ETA_T` 0.08 |
<!-- replicates-design:end -->

## Denominators

<!-- replicates-denominators:start -->
| Arm | Replicates | Fit ran | Converged | Usable (converged, qualified uncertainty) | Not usable |
|---|---:|---:|---:|---:|---|
| kink, on its own data | 100 | 100 | 100 | 97 | replicate 4: uncertainty not qualified; replicate 28: uncertainty not qualified; replicate 33: uncertainty not qualified |
| jump data, smoothed model (width 0.5 h) | 100 | 100 | 97 | 95 | replicate 6: not converged; replicate 28: uncertainty not qualified; replicate 55: not converged; replicate 92: uncertainty not qualified; replicate 96: not converged |
<!-- replicates-denominators:end -->

## Recovery and coverage

The coverage is the share of all replicates, failures included, whose interval
`estimate ± 1.96 SE` holds the truth. Its Monte Carlo standard error is `sqrt(p (1 - p) / n)`. The
z column is `(estimate - truth) / SE` over the usable fits. If the standard errors are calibrated,
its mean is near 0 and its SD near 1.

<!-- replicates-parameters:start -->
| Arm | Parameter | Truth | Mean estimate | Relative bias | Relative RMSE | Wald 95% coverage (± Monte Carlo SE) | Mean z | SD of z |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| kink, on its own data | `K` | 0.3 | 0.2987 | -0.004 | 0.048 | 87/100 (0.87 ± 0.03) | -0.13 | 1.08 |
| kink, on its own data | `R` | 5 | 4.998 | -0.000 | 0.034 | 92/100 (0.92 ± 0.03) | -0.05 | 0.99 |
| kink, on its own data | `TLAG` | 6 | 6.003 | +0.001 | 0.032 | 92/100 (0.92 ± 0.03) | -0.01 | 1.00 |
| kink, on its own data | `SIGMA_PROP` | 0.1 | 0.1002 | +0.002 | 0.030 | 92/100 (0.92 ± 0.03) | +0.03 | 1.07 |
| kink, on its own data | `omega_ETA_K` | 0.09 | 0.08588 | -0.046 | 0.217 | 90/100 (0.90 ± 0.03) | -0.46 | 1.19 |
| kink, on its own data | `omega_ETA_T` | 0.04 | 0.04085 | +0.021 | 0.249 | 88/100 (0.88 ± 0.03) | -0.17 | 1.13 |
| jump data, smoothed model (width 0.5 h) | `K` | 0.3 | 0.3001 | +0.000 | 0.049 | 85/100 (0.85 ± 0.04) | -0.03 | 1.10 |
| jump data, smoothed model (width 0.5 h) | `R` | 5 | 5.094 | +0.019 | 0.024 | 77/100 (0.77 ± 0.04) | +1.16 | 0.93 |
| jump data, smoothed model (width 0.5 h) | `C` | 0.05 | 0.04911 | -0.018 | 0.028 | 86/100 (0.86 ± 0.03) | -0.74 | 0.90 |
| jump data, smoothed model (width 0.5 h) | `TLAG` | 6 | 6.031 | +0.005 | 0.033 | 91/100 (0.91 ± 0.03) | +0.14 | 1.01 |
| jump data, smoothed model (width 0.5 h) | `SIGMA_PROP` | 0.1 | 0.1018 | +0.018 | 0.037 | 83/100 (0.83 ± 0.04) | +0.58 | 1.12 |
| jump data, smoothed model (width 0.5 h) | `omega_ETA_K` | 0.09 | 0.08469 | -0.059 | 0.222 | 84/100 (0.84 ± 0.04) | -0.54 | 1.23 |
| jump data, smoothed model (width 0.5 h) | `omega_ETA_T` | 0.04 | 0.0408 | +0.020 | 0.251 | 88/100 (0.88 ± 0.03) | -0.18 | 1.13 |
<!-- replicates-parameters:end -->

<!-- replicates-figure:start -->
![Each parameter's (estimate - truth) / SE over the replicates, by arm](assets/switch_replicates.svg)
<!-- replicates-figure:end -->

## Criteria

These were stated before the full run, and apply to the well-specified `kink` arm only:
- at least 95% of its replicates are usable;
- every parameter's coverage is at least 0.85.

With 100 replicates, a nominal 95% interval falls below 0.85 with a probability under 1e-4.

<!-- replicates-verdicts:start -->
| Criterion (stated before the run) | Observed | Verdict |
|---|---:|---|
| at least 95% of the `kink` replicates usable | 97/100 | holds |
| `kink` coverage of `K` at least 0.85 | 0.87 | holds |
| `kink` coverage of `R` at least 0.85 | 0.92 | holds |
| `kink` coverage of `TLAG` at least 0.85 | 0.92 | holds |
| `kink` coverage of `SIGMA_PROP` at least 0.85 | 0.92 | holds |
| `kink` coverage of `omega_ETA_K` at least 0.85 | 0.90 | holds |
| `kink` coverage of `omega_ETA_T` at least 0.85 | 0.88 | holds |

7 of 7 criteria hold.
<!-- replicates-verdicts:end -->

## What the run shows

<!-- replicates-findings:start -->
- **Well specified (`kink`).** Every criterion holds, but no parameter reaches the nominal 0.95: coverage over all 100 replicates is 0.87 to 0.92. The 3 unusable fits count as misses; over the 97 usable fits it is 0.90 to 0.95. The SD of z is 0.99 to 1.19, so the Wald intervals are slightly narrow at 40 subjects, most of all for the variances.
- **Declared approximation (`smoothed_jump`).** Smoothing a jump the data do have moves `R` by +1.9% (mean z +1.16) and its coverage to 0.77, and `C` by -1.8%. The switch instant itself is not where the approximation shows: `TLAG` is within +0.5% of its truth with coverage 0.91, against +0.1% and 0.92 in the well-specified arm.
<!-- replicates-findings:end -->

<!-- evidence-tier: full -->
