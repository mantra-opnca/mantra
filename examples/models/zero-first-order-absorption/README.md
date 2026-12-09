# Sequential zero- then first-order absorption (K0KA*)

Holford et al. (1992) described the oral absorption of cefetamet pivoxil by a sequential input: after
a lag, a fraction of the dose is absorbed at a constant rate, and when that zero-order period ends the
remainder is absorbed by a first-order process. In the linked form (K0KA*) the first-order rate
constant is fixed by the zero-order parameters so the input rate is continuous at the switch, the
pattern expected when absorption is limited by solubility in the gut fluid.

**Provenance:** adapted from Holford et al. (1992): the K0KA* model and its mean parameter estimates
from the ascending-dose study (Table I, K0KA* column) as typical values. Changed: a one-compartment
disposition is assumed (Table I reports a steady-state volume, used here as the volume);
illustrative between-subject variances on CL, V and TK0, a combined residual error, a single 1000 mg
dose level and synthetic data.
**Status:** runnable. This example is a regression check, not validation; the K0KA and K0KA* closed
forms are compared with an independent SciPy state-space solution in
[`validation/analytical/`](../../../validation/analytical/README.md) ("K0KA and K0KA*").

## Model

`mammillary_linear` with no peripheral compartment and `dosing: {mode: absorption, model:
k0ka_star}`; every dose quantity has a declared source (amount from the dose record; fraction,
duration and lag from individual parameters; bioavailability the literal 1). Following Holford et
al., with `K0(amount, T, t)` the one-compartment response to a zero-order input of `amount` over `T`
and `KA(amount, ka, t)` the Bateman function:

    Cp(t) = K0(Dose * FK0, TK0, t - TLAG) + KA(Dose * (1 - FK0), ka*, t - TLAG - TK0)
    ka*   = FK0 / ((1 - FK0) * TK0)

so the first-order rate at the switch, `ka* (1 - FK0) Dose`, equals the zero-order rate `FK0 Dose /
TK0`. `inspect-model` resolves the component to the `analytical_spectral` backend (closed form).

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| CL | 16.0 | L/h | positive | apparent clearance |
| V | 53.4 | L | positive | apparent volume |
| FK0 | 0.73 | 1 | bounded (0, 1) | fraction absorbed by the zero-order process |
| TK0 | 3.0 | h | positive | duration of the zero-order process |
| TLAG | 0.9 | h | positive | lag before absorption starts |
| SIGMA_ADD | 0.1 | mg/L | nonnegative | additive residual SD |
| SIGMA_PROP | 0.1 | 1 | nonnegative | proportional residual SD |

`CL_i`, `V_i` and `TK0_i` are log-normal (variances 0.04 each), block-diagonal; FK0 and TLAG have no
random effect. With these values `ka* = 0.90 1/h`. [`build.sh`](build.sh) writes the package.

## Data

Synthetic: 20 subjects, 1000 mg orally at time 0, sampled every half hour to 5 h, then at 6, 7, 8,
10, 12 and 16 h ([`design.py`](design.py); seed 2361109). No covariates or censoring.

## Likelihood and objective

`DV` uses `combined_normal`; the additive part keeps the variance positive before the lag, where the
prediction is zero. The objective is `LaplaceContinuous`, fitted by the default `rtr` with the
`full_observed_laplace_hessian` uncertainty step.

## Running it

```sh
D=examples/models/zero-first-order-absorption
target/release/mantra model check $D/model.json
target/release/mantra simulate $D/model.json $D/events.json --seed 11 --replicates 2 --threads 1
target/release/mantra simulate $D/model.json $D/events.json --no-random-effects --no-residual-noise \
    --sample-grid 0:16:0.1 --seed 1 --threads 1
target/release/mantra evaluate-population $D/model.json $D/events.json
target/release/mantra fit $D/model.json $D/events.json --threads 1
```

The second command is the typical subject's profile on a 0.1 h grid: zero until 0.9 h, a rise under
the zero-order input to the switch at 3.9 h, then first-order absorption. The fit starts from
`CL = 10, V = 70, FK0 = 0.5, TK0 = 2, TLAG = 0.6`, converges in 20 iterations and gives a qualified
uncertainty report:

| Parameter | Generating | Estimate | SE |
|---|---|---|---|
| CL (L/h) | 16.0 | 16.2 | 0.66 |
| V (L) | 53.4 | 56.4 | 2.7 |
| FK0 | 0.73 | 0.757 | 0.031 |
| TK0 (h) | 3.0 | 2.90 | 0.14 |
| TLAG (h) | 0.9 | 0.897 | 0.006 |
| SIGMA_ADD (mg/L) | 0.1 | 0.104 | 0.011 |
| SIGMA_PROP | 0.1 | 0.107 | 0.006 |
| Omega CL, V, TK0 | 0.04, 0.04, 0.04 | 0.032, 0.032, 0.019 | 0.011, 0.012, 0.007 |

The 20 drawn `ETA_TK0` values have a sample variance of 0.024.

## Why K0KA* and not the independent K0KA

The independent model (`model: k0ka`, a free `ka`) is also expressible (`fixtures/mammillary_k0ka`),
but its input rate jumps at the switch, so every prediction is a kinked function of `TLAG + TK0`
where that sum crosses a sample time, and the `LaplaceContinuous` objective is nonsmooth along
those lines. Fitted to data simulated from Table I's K0KA values with this design, `rtr` stopped on
such a kink: with `TLAG + TK0` at 4.000 h, the time of a sample, its trust region collapsed to
1e-7 with a gradient norm of 0.5 and 100 iterations spent, reported as not converged, 2.8 nats
above the objective at the generating values. With a random effect on `TK0` as well, some
subjects' conditional modes did not converge. The linked model's input rate is continuous at the switch, so its
predictions stay continuously differentiable in `TK0` and the fit converges. The lag still makes a
kink at each sample time it crosses; the fit's start (0.6 h) and the estimate (0.9 h) lie between
the samples at 0.5 and 1 h.

## Predictive check

The `vpc-simulation`, `vpc`, `vpc-plot` and `vpc-figure` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, request `vpc-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figure is compared byte for byte by `check`; it is a picture of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each nominal time; each band is the 90% interval of the same percentile across the replicates, its median dashed. One observed percentile of 48 (the 95th at 10 h) falls just outside its interval.

![Visual predictive check of the fit](figures/vpc.svg)

## Limitations

- One-compartment disposition; Holford et al. also compared the K0, KA and Michaelis-Menten absorption
  models and estimated bioavailability from intravenous data, none of which is shown.
- Their dose-dependent volume and clearance (Table II) are not modelled; a single dose level is used.

## References

- Holford NHG, Ambros RJ, Stoeckel K. Models for describing absorption rate and estimating extent of
  bioavailability: application to cefetamet pivoxil. J Pharmacokinet Biopharm. 1992;20(5):421-442.
  [doi:10.1007/BF01061464](https://doi.org/10.1007/BF01061464)
