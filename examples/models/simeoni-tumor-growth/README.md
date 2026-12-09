# Simeoni tumour growth inhibition in xenografts

How much does an anticancer drug slow a xenograft's growth, and with what delay between exposure
and cell death? Simeoni et al. (2004) answer with a tumour growth inhibition (TGI) model: an
unperturbed tumour grows exponentially, then linearly; the drug turns proliferating cells into
damaged, non-proliferating ones at a rate proportional to its plasma concentration, and damaged
cells die after passing through a chain of transit compartments. Here paclitaxel is given IV to nude
mice bearing a subcutaneous tumour, in a vehicle arm and two dose arms.

**Provenance:** adapted from Simeoni et al. (2004). The growth and damage equations, the switch
exponent `psi = 20`, the three damage compartments and the paclitaxel values (experiment 1: `lambda0`,
`lambda1`, `k1`, `k2`, `w0` and the two-compartment plasma PK) are the paper's, taken from the
nlmixr2lib encoding of the model, which cites the paper's Table 2 and Results by page; the original
table was not accessible to the author of this example. Changed: the paper fitted group-mean tumour
weights by weighted least squares; this example is a population model with inter-animal variability
on `w0`, `lambda1` and `k2` and a combined residual error, which the paper does not report. The
design (two dose levels, 8 mice per arm, sampling days) is illustrative.
**Status:** runnable. This example is a regression check, not validation. The ODE integrator is
checked in [`validation/ode/`](../../../validation/ode/README.md).

## Model

Time in days. `x1` is the weight of proliferating tumour cells, `x2..x4` the damaged cells in
transit, `w = x1 + x2 + x3 + x4` the observed tumour weight (g), and `c(t)` the paclitaxel plasma
concentration (ng/mL):

    dx1/dt = lambda0 x1 / [1 + (lambda0 w / lambda1)^psi]^(1/psi) - k2 c(t) x1
    dx2/dt = k2 c(t) x1 - k1 x2
    dx3/dt = k1 (x2 - x3)
    dx4/dt = k1 (x3 - x4)          x1(0) = w0,  x2(0) = x3(0) = x4(0) = 0,  psi = 20

With `psi = 20` growth switches sharply from exponential (rate `lambda0`) to linear (slope `lambda1`)
around `w = lambda1 / lambda0` (about 3 g). Plasma PK is the paper's separately fitted
two-compartment model in nude mice, held as constants: `V1 = 0.81 L/kg`, `k10 = 0.868 1/h`,
`k12 = 0.0060 1/h`, `k21 = 0.0838 1/h` (20.832, 0.144 and 2.0112 1/d), dose in mg/kg into the
central amount `A`, and `c = 1000 A / 0.81` ng/mL:

    dA/dt  = -(k10 + k12) A + k21 AP
    dAP/dt =  k12 A - k21 AP

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| W0 | 0.055 | g | positive | tumour weight at inoculation |
| LAMBDA0 | 0.273 | 1/d | positive | exponential growth rate |
| LAMBDA1 | 0.814 | g/d | positive | linear growth rate |
| K2 | 6.29e-4 | mL/(ng·d) | positive | drug potency on proliferating cells |
| K1 | 0.968 | 1/d | positive | transit rate through the damage compartments |
| SIGMA_ADD | 0.01 | g | nonnegative | additive residual SD |
| SIGMA_PROP | 0.1 | 1 | nonnegative | proportional residual SD |

Individual parameters: `W0_i = W0 exp(ETA_W0)`, `LAMBDA1_i = LAMBDA1 exp(ETA_LAMBDA1)`,
`K2_i = K2 exp(ETA_K2)`; `LAMBDA0` and `K1` are typical values. One subject-level block with
variances 0.04, 0.04 and 0.09 and a `block_diagonal` structure of three singletons, so the three
effects stay uncorrelated (a structural zero, not an initial value). Without the structure, a first
fit with a dense block drove the `LAMBDA1`-`K2` correlation to 0.97 and Omega to near-singular.

## Data

Synthetic: 24 mice in three arms of 8: vehicle control, and paclitaxel 15 or 30 mg/kg IV bolus on
days 8, 12 and 16 (q4d x3, the paper's schedule at 30 mg/kg). Tumour weight (`TUMOR_WEIGHT`, g) every
two days from day 4 to day 22, 240 records. A measurement on a dosing day is taken before the dose
(explicit `order`). Simulated from the package's own values (`examples.py generate-data`, seed
2361201). Predicted typical weights reach about 9 g in controls by day 22 (the model's linear phase;
real studies stop earlier) and stay near 0.5-0.8 g in the 30 mg/kg arm.

## Likelihood and objective

`TUMOR_WEIGHT` uses `combined_normal`, variance `SIGMA_ADD^2 + (SIGMA_PROP w)^2`. The population
objective is `LaplaceContinuous`; the fit uses the default optimizer `rtr`, and its uncertainty step
reports standard errors from `full_observed_laplace_hessian`.

## Running it

```sh
D=examples/models/simeoni-tumor-growth
MANTRA=target/release/mantra MODEL=$D/model.json sh $D/build.sh     # rebuilds model.json
target/release/mantra model check $D/model.json
target/release/mantra simulate $D/model.json $D/events.json --seed 14 --threads 1
target/release/mantra evaluate-population $D/model.json $D/events.json
target/release/mantra fit $D/model.json $D/events.json --threads 1      # full tier, about 2 min
```

The checked fit starts from `W0 = 0.08, LAMBDA0 = 0.2, LAMBDA1 = 1.1, K2 = 4e-4, K1 = 0.6` and
converges in 18 iterations (about 2 minutes) with a qualified uncertainty report:

| Parameter | Generating | Estimate | SE |
|---|---|---|---|
| W0 (g) | 0.055 | 0.0558 | 0.0030 |
| LAMBDA0 (1/d) | 0.273 | 0.2710 | 0.0039 |
| LAMBDA1 (g/d) | 0.814 | 0.808 | 0.066 |
| K2 (mL/(ng·d)) | 6.29e-4 | 6.61e-4 | 6.0e-5 |
| K1 (1/d) | 0.968 | 0.949 | 0.053 |
| omega² W0, LAMBDA1, K2 | 0.04, 0.04, 0.09 | 0.045, 0.061, 0.115 | 0.014, 0.030, 0.043 |

## Predictive check

The `vpc-simulation`, `vpc`, `vpc-plot` and `vpc-figure` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, request `vpc-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figure is compared byte for byte by `check`; it is a picture of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each nominal time; each band is the 90% interval of the same percentile across the replicates, its median dashed. The control and the two paclitaxel arms are pooled, so the 95th percentile follows the controls and the 5th the treated mice. Three observed 5th percentiles of 30 statistics (at days 4, 10 and 14) fall just below their intervals.

![Visual predictive check of the fit](figures/vpc.svg)

## Limitations

- The plasma PK is fixed at the source's values (written as constants in the dynamics); PK
  variability between mice and its uncertainty are not propagated.
- One drug; the paper's other compounds (5-FU, CPT-11, two candidates) and the combination model of
  later work are not shown.
- The original analysis fitted mean curves; inter-animal variability and the residual error model
  here are assumptions of the example.
- The fit is the slowest in this section (six ODE states, a stiff PK component); it is in the full
  tier.

## References

- Simeoni M, Magni P, Cammia C, De Nicolao G, Croci V, Pesenti E, Germani M, Poggesi I, Rocchetti M.
  Predictive pharmacokinetic-pharmacodynamic modeling of tumor growth kinetics in xenograft models
  after administration of anticancer agents. Cancer Res. 2004;64(3):1094-1101.
  [doi:10.1158/0008-5472.CAN-03-2524](https://doi.org/10.1158/0008-5472.CAN-03-2524)
- nlmixr2lib, `oncology_xenograft_simeoni_2004` (secondary source of the parameter values, with
  page references to the paper):
  <https://github.com/nlmixr2/nlmixr2lib/blob/main/inst/modeldb/therapeuticArea/oncology/oncology_xenograft_simeoni_2004.R>
