# Enterohepatic recirculation with a timed release

Some drugs show a secondary concentration peak hours after an oral dose, attributed to enterohepatic
recycling: drug excreted into bile is stored and returned to the gut when the gallbladder empties,
typically with a meal. Okusanya et al. (2007) described amprenavir's secondary peaks with a recycling
compartment that fills from the central compartment and returns its contents to the gut from an
estimated time on. This example writes that structure as a `generic_ode` whose release switches on
at a time that is a model parameter.

**Provenance:** inspired by Okusanya et al. (2007). Their structure as described in the paper's
figure and text is kept (two-compartment disposition, a recycling compartment filled by a clearance
from the central compartment, emptied into the gut by a fast first-order process after a fitted
recycling time, first-order absorption) and their Table 2 medians are the typical values. The paper's
equations are not reproduced in its text, so this is an interpretation, not a reproduction. Changed:
per-kilogram values scaled to 70 kg, no absorption lag (their median was 0.013 h), the release rate
constant `KB` set to 5 1/h (the paper calls the release very fast but its value is not among the
estimates reported), illustrative between-subject variances, a combined residual error, a small
synthetic study.
**Status:** runnable. This example is a regression check, not validation; switches at instants that
move with the parameters are the subject of [`validation/clocks/`](../../../validation/clocks/README.md)
("Switch instants that move with the parameters"), and the integrator of
[`validation/ode/`](../../../validation/ode/README.md).

## Model

Four amount states (mg), the extravascular route dosing `GUT`, `s(t) = 1` from `TREC` on and 0 before:

    dGUT/dt  = s(t) KB REC - KA GUT
    dCENT/dt = KA GUT - (CL_i + CLB_i + CLD)/VC_i CENT + CLD/VP PERI
    dPERI/dt = CLD/VC_i CENT - CLD/VP PERI
    dREC/dt  = CLB_i/VC_i CENT - s(t) KB REC
    C = CENT / VC_i   (output port CP, mg/L)

`s(t)` is `select(cmp=ge, lhs=time(h), rhs=TREC_i, then=..., otherwise=0)`: a comparison of the time
clock (the literal event time, in hours; one dose at time 0, so it is the time since the dose) with a
parameter. The switch instant moves with `TREC`, and MANTRA carries it exactly at every derivative
order by composing the flows on either side of the instant, never by sampling. Because the dynamics
read the clock, the system is not affine with constant coefficients: `inspect-model` reports
`affine_in_state: false` (`time_coefficient` in `GUT` and `REC`) and `resolved_backend: integrator`.

| Parameter | Value | Unit | Domain | Role | Okusanya et al. Table 2 median |
|---|---|---|---|---|---|
| KA | 1.0 | 1/h | positive | absorption rate constant | 0.995 1/h |
| CL | 64.0 | L/h | positive | apparent elimination clearance | 0.917 L/h/kg |
| VC | 69.0 | L | positive | apparent central volume | 0.987 L/kg |
| CLD | 22.4 | L/h | positive | distributional clearance | 0.320 L/h/kg |
| VP | 393.0 | L | positive | apparent peripheral volume | 5.61 L/kg |
| CLB | 6.3 | L/h | positive | clearance into the recycling store | 0.090 L/h/kg |
| KB | 5.0 | 1/h | positive | release rate constant from the store | not reported |
| TREC | 7.9 | h | positive | time the release starts | 7.89 h |
| SIGMA_ADD | 0.01 | mg/L | nonnegative | additive residual SD | |
| SIGMA_PROP | 0.1 | 1 | nonnegative | proportional residual SD | |

`CL_i`, `VC_i` and `CLB_i` are log-normal (variances 0.09 each), block-diagonal; the other parameters
have no random effect. In particular `TREC` is a population value: with a random effect on it each
subject's switch instant would cross sample times during the conditional-mode search, where the
prediction has a kink in the instant (the right-hand side jumps there) and a mode can have a
one-sided curvature. [`build.sh`](build.sh) writes the package.

## Data

Synthetic: 12 subjects, 600 mg orally at time 0, sampled at 0.5, 1, 1.5, 2, 3, 4, 6, 9, 10, 11, 12, 16,
24, 36 and 48 h ([`design.py`](design.py); seed 2361111). No sample falls between 6 and 9 h: `TREC`
(7.9 h), the fit's start (7 h) and its estimate lie in that gap, so the population search never moves
the switch across a sample time, where the objective has a kink. The typical profile peaks at about
2.7 mg/L near 1 h, falls to 0.084 mg/L at 7.5 h, and rises to a secondary peak of 0.27 mg/L near 9 h.

## Likelihood and objective

`DV` uses `combined_normal`. The objective is `LaplaceContinuous`, fitted by the default `rtr` with
the `full_observed_laplace_hessian` uncertainty step.

## Running it

```sh
D=examples/models/enterohepatic-recirculation
target/release/mantra model check $D/model.json
target/release/mantra inspect-model $D/model.json
target/release/mantra simulate $D/model.json $D/events.json --seed 11 --replicates 2 --threads 1
target/release/mantra simulate $D/model.json $D/events.json --no-random-effects --no-residual-noise \
    --sample-grid 0:48:0.5 --seed 1 --threads 1
target/release/mantra evaluate-population $D/model.json $D/events.json
target/release/mantra fit $D/model.json $D/events.json --threads 1 --held-request $D/held.json   # full tier
```

The fit is in the `full` tier: each of its iterations takes several seconds, since the exact
derivatives of the Laplace objective need high-order sensitivities through the integrated switched
system, and it takes one to two minutes on a laptop. To keep it there it holds `KA`, `CLD`, `VP` and
`KB` at their declared values ([`held.json`](held.json), a `mantra.held-parameter-request/v1alpha1`,
an analysis request beside the package) and estimates CL, VC, CLB, TREC, Omega and the residual
parameters; with every parameter free and 20 subjects, a fit stopped after one iteration took 80 s. From `CL =
50, VC = 90, CLB = 4, TREC = 7` it converges in 13 iterations with a qualified uncertainty report:

| Parameter | Generating | Estimate | SE |
|---|---|---|---|
| CL (L/h) | 64.0 | 64.0 | 5.2 |
| VC (L) | 69.0 | 63.1 | 5.4 |
| CLB (L/h) | 6.3 | 6.43 | 1.0 |
| TREC (h) | 7.9 | 7.83 | 0.13 |
| SIGMA_ADD (mg/L) | 0.01 | 0.0087 | 0.001 |
| SIGMA_PROP | 0.1 | 0.103 | 0.008 |
| Omega CL, VC, CLB | 0.09, 0.09, 0.09 | 0.079, 0.075, 0.237 | 0.033, 0.035, 0.109 |

The 12 drawn `ETA_CLB` values have a sample variance of 0.149; twelve subjects estimate the
variance of the recycled fraction only roughly.

## Predictive check

The `vpc-simulation`, `vpc`, `vpc-plot` and `vpc-figure` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, request `vpc-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figure is compared byte for byte by `check`; it is a picture of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each nominal time; each band is the 90% interval of the same percentile across the replicates, its median dashed. One observed percentile of 45 (the 5th at 6 h) falls just outside its interval. The figure is drawn on a log axis (`plot vpc --y-scale log10`, issue #395), so the secondary peak near 9 h and the terminal phase are readable. Where the additive error takes a percentile to zero or below (the 5th at 48 h), the figure leaves it out and counts it in a note.

![Visual predictive check of the fit](figures/vpc.svg)

## Limitations

- One release per dose at a population time, as in Okusanya et al., who estimated a single recycling
  time per subject. Repeated releases at meal times, or a per-subject release time, are not shown.
- `time(h)` is the literal event time. With several doses the release would be written against a
  dose anchor (`time_since`), guarded by `has_time_anchor`.
- The held parameters are not estimated, so their uncertainty is not propagated.

## References

- Okusanya O, Forrest A, DiFrancesco R, Bilic S, Rosenkranz S, Para MF, Adams E, Yarasheski KE,
  Reichman RC, Morse GD. Compartmental pharmacokinetic analysis of oral amprenavir with secondary
  peaks. Antimicrob Agents Chemother. 2007;51(5):1822-1826.
  [doi:10.1128/AAC.00570-06](https://doi.org/10.1128/AAC.00570-06)
