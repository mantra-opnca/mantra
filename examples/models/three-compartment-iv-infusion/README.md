# Three-compartment IV infusion (propofol-like)

A one-hour constant-rate infusion into a three-compartment mammillary system: a central compartment
exchanging with a fast and a slow peripheral compartment, the classic disposition of an anaesthetic
such as propofol. The concentration falls steeply when the infusion stops and then decays through a
long terminal phase as drug returns from the slow compartment.

**Provenance:** adapted from Schnider et al. (1998): their three-compartment structure and their
typical values at the model's reference covariates (V2 and Q2 at age 53 years; CL at its reference
weight, height and lean body mass). Changed: no covariates (every subject is the reference subject), illustrative between-subject
variances on CL, V1 and V2 instead of the published ones, a proportional residual error, an
infusion-only design and synthetic data.
**Status:** runnable. This example is a regression check, not validation; the mammillary kernel is
checked in [`validation/mammillary/`](../../../validation/mammillary/README.md).

## Model

`mammillary_linear` with two peripherals and `dosing: {mode: direct, route: infusion}`. With
`k10 = CL/V1`, `k12 = Q2/V1`, `k21 = Q2/V2`, `k13 = Q3/V1`, `k31 = Q3/V3` and `R(t)` the infusion
rate (mg/min while the infusion runs, 0 after):

    dA1/dt = R(t) - (k10 + k12 + k13) A1 + k21 A2 + k31 A3
    dA2/dt = k12 A1 - k21 A2
    dA3/dt = k13 A1 - k31 A3
    C(t)   = A1 / V1

`inspect-model` resolves the component to the `analytical_spectral` backend (closed form; the
matrix exponential takes over only from four peripherals, with a notice). Time is in minutes and
concentrations in mg/L (= ug/mL).

| Parameter | Value | Unit | Domain | Role | Schnider et al. reference value |
|---|---|---|---|---|---|
| CL | 1.89 | L/min | positive | elimination clearance | 1.89 + covariate terms |
| V1 | 4.27 | L | positive | central volume | 4.27 |
| Q2 | 1.29 | L/min | positive | fast intercompartmental clearance | 1.29 - 0.024 (age - 53) |
| V2 | 18.9 | L | positive | fast peripheral volume | 18.9 - 0.391 (age - 53) |
| Q3 | 0.836 | L/min | positive | slow intercompartmental clearance | 0.836 |
| V3 | 238 | L | positive | slow peripheral volume | 238 |
| SIGMA_PROP | 0.1 | 1 | nonnegative | proportional residual SD | |

`CL_i`, `V1_i` and `V2_i` are log-normal (variances 0.04, 0.09, 0.09); the block declares three
singleton groups, so their covariances are structural zeros. [`build.sh`](build.sh) writes the
package.

## Data

Synthetic: 16 subjects, 700 mg infused over 60 min from time 0 (10 mg/kg/h for a 70 kg adult; the
dose record carries `duration: 60`), sampled at 2, 5, 10, 20, 40 and 60 min during the infusion and at
62, 65, 70, 80, 90, 120, 180, 240, 360, 480 and 720 min ([`design.py`](design.py); seed 2361106).

## Likelihood and objective

`DV` uses `proportional_normal`. The objective is `LaplaceContinuous`, fitted by the default `rtr` with
the `full_observed_laplace_hessian` uncertainty step.

## Running it

```sh
D=examples/models/three-compartment-iv-infusion
target/release/mantra model check $D/model.json
target/release/mantra inspect-model $D/model.json
target/release/mantra simulate $D/model.json $D/events.json --seed 11 --replicates 2 --threads 1
target/release/mantra evaluate-population $D/model.json $D/events.json
target/release/mantra fit $D/model.json $D/events.json --threads 1
```

The fit starts from `CL = 1.2, V1 = 7, Q2 = 2, V2 = 12, Q3 = 0.5, V3 = 350`, converges within the
default 30 iterations and gives a qualified uncertainty report:

| Parameter | Generating | Estimate | SE |
|---|---|---|---|
| CL (L/min) | 1.89 | 1.96 | 0.14 |
| V1 (L) | 4.27 | 4.62 | 0.42 |
| Q2 (L/min) | 1.29 | 1.22 | 0.05 |
| V2 (L) | 18.9 | 18.7 | 1.7 |
| Q3 (L/min) | 0.836 | 0.834 | 0.016 |
| V3 (L) | 238 | 240 | 6.8 |
| SIGMA_PROP | 0.1 | 0.104 | 0.005 |
| Omega CL, V1, V2 | 0.04, 0.09, 0.09 | 0.077, 0.083, 0.116 | |

The 16 drawn `ETA_CL` values have a sample variance of 0.074, which the CL variance estimate follows.

## Predictive check

The `vpc-simulation`, `vpc`, `vpc-plot` and `vpc-figure` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, request `vpc-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figure is compared byte for byte by `check`; it is a picture of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each nominal time; each band is the 90% interval of the same percentile across the replicates, its median dashed. One observed percentile of 51 (the 95th at 10 min) falls just outside its interval.

![Visual predictive check of the fit](figures/vpc.svg)

## Limitations

- Schnider et al.'s covariate model (age, weight, height, lean body mass) is not included; every
  subject is the reference subject. Covariate models are in the variability-and-covariates section.
- Their study gave boluses and infusions and found the method of administration mattered; this
  example has one infusion arm only.
- No pharmacodynamic (effect-site) component.

## References

- Schnider TW, Minto CF, Gambus PL, Andresen C, Goodale DB, Shafer SL, Youngs EJ. The influence of
  method of administration and covariates on the pharmacokinetics of propofol in adult volunteers.
  Anesthesiology. 1998;88(5):1170-1182.
  [doi:10.1097/00000542-199805000-00006](https://doi.org/10.1097/00000542-199805000-00006)
- Mould DR, Upton RN. Basic concepts in population modeling, simulation, and model-based drug
  development - Part 2: introduction to pharmacokinetic modeling methods. CPT Pharmacometrics Syst
  Pharmacol. 2013;2:e38. [doi:10.1038/psp.2013.14](https://doi.org/10.1038/psp.2013.14)
