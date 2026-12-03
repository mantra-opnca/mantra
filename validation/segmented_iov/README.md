# Segmented IOV with inferred breakpoints (issue #293)

`SegmentedIovMixtureLaplace` (`docs/segmented-iov.md`) integrates a subject's occasion
boundaries out of the occasion Laplace term: every admissible set of cuts among the declared
candidates, weighted by the declared count law and uniform over the cut sets of each count, the
log-sum-exp of the occasion Laplace terms. This page is the evidence that the objective is computed
right and what it recovers.

The smoke slice ([`README.smoke.md`](README.smoke.md)) is rewritten by `just validation`; this page
is regenerated on demand by `just segmented-iov-full`.

## 1. The objective against an independent oracle

`validation/scripts/segmented_iov_oracle.py` writes two fixtures, runs `mantra
inspect-segmentation` on them, and recomputes every subject's term with nothing of MANTRA's
algorithm. It uses its own:

- candidates, admissibility and enumeration;
- prior over segmentations, `ln p_K - ln N_K - ln sum_A p`;
- kinetics: the one-compartment IV closed form, and the Michaelis-Menten ODE by its exact Lambert W
  solution, where MANTRA integrates it;
- Laplace terms: the mode by a damped, backtracked Newton search on a complex-step gradient, and
  `ln|H|` from a Richardson-extrapolated difference of that gradient;
- log-sum-exp.

The table gives the largest absolute difference over subjects (over candidates and segmentations
for the last two columns).

<!-- oracle:start -->
Pending the full run (`just on-demand segmented-iov-full`).
<!-- oracle:end -->

The oracle first disagreed on the IV case by `1.7e2` in one segmentation's Laplace term. The oracle's
own undamped Newton search had stopped at a saddle of a weakly identified short segment. Damped and
backtracked, it agrees to `2.4e-7`. The Michaelis-Menten case's earlier `8.7e-3` was the oracle's
`solve_ivp` error, which the exact solution removed.

## 2. Simulation and estimation

`validation/scripts/segmented_iov_calibration.py` simulates every replicate with its own generative
model and numpy's RNG. Per subject, it draws:

- a count from the truth's law;
- a cut set uniform over the admissible ones;
- `eta`, one `kappa` per segment, and additive noise.

The concentrations come from the one-compartment IV closed form, the state carried across a cut.
The design is IV doses at 0, 24, 48 and 72 h, each followed by samples 1, 6 and 20 h after it. The
candidates are the three later doses, and `Kmax = 2`.

The scenarios are:

| Scenario | `pi^2` | Count law |
|---|---:|---|
| base | 0.09 | `p(K) = (0.5, 0.3, 0.2)` |
| strong change | 0.36 | `(0.5, 0.3, 0.2)` |
| no change | 0.09 | `(1, 0, 0)` |

Every scenario has `CL = 4`, `V = 20`, `sigma = 0.2` and `omega^2 = 0.09`. Every fit starts from
`CL = 3`, `V = 25`, `sigma = 0.3`, `omega^2 = pi^2 = 0.05`.

The arms are:

- **true cuts:** the ordinary occasion fit, told the cuts by a series that changes at each one.
- **segmented, law fixed:** `SegmentedIovMixtureLaplace` with the truth's count law. Where the truth
  has no change, it uses the base design's law, so that a change is possible.
- **segmented, law fitted:** the same objective with the count law fitted from uniform.
- **profile/MAP:** the separately named `SegmentedIovProfileMap` comparator, which selects each
  subject's most probable segmentation and refits until the selection repeats.
- **no IOV:** the model without the occasion block.
- **Sensitivity (full run only):**
  - `Kmax = 3` with the law fitted, a third breakpoint the data never had;
  - every record a candidate, not only the doses, with the law fixed.

<!-- design:start -->
Pending the full run.
<!-- design:end -->

<!-- figure:start -->
<!-- figure:end -->

### Estimates

Bias is the mean relative error over replicates. Coverage is the share of qualified Wald intervals
(95%, in the fit's chart) that hold the truth.

<!-- arms:start -->
<!-- arms:end -->

In the no-change scenario a subject has one segment, so the data identify only
`omega^2 + pi^2 = 0.18`. A fit that puts it all into `omega^2` reads as +100% and -100% there.
This is not an error. The true-cuts fit's uncertainty is unqualified there for the same reason.

### Detecting a change

A change is detected where the data multiply its prior odds by at least the threshold: a Bayes
factor for `K > 0` against `K = 0`. This rule reads the data's evidence rather than the prior. It
means the same under a fixed and a fitted law, and where `pi^2` is estimated at zero. In that case
every count predicts the same records, so the posterior is the prior and no subject is a positive.

<!-- detection:start -->
<!-- detection:end -->

### Cut inclusion calibration

Every candidate of every subject is binned by its posterior inclusion probability, with the count
law fixed. Each bin's mean probability stands beside the share of its candidates that were true
cuts.

<!-- calibration:start -->
<!-- calibration:end -->

## What is not claimed

- No NONMEM or other compatibility. The objective is named for what it is.
- Calibration on this design only: one-compartment IV, doses as candidates, at most two changes.
  The sensitivity arms cover `Kmax` and the support. Other designs are not covered here.
- The profile/MAP comparator selects a segmentation and never reports an uncertainty.
