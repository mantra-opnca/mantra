# Michaelis-Menten (saturable) elimination

Elimination by a saturable process: at concentrations well below KM it is first order, well above
KM it approaches a constant rate VMAX, so the time to clear a dose grows faster than the dose. Three
dose levels make the nonlinearity visible in one data set.

**Provenance:** inspired by the Michaelis-Menten elimination model reviewed by Ludden (1991);
illustrative parameter values, not a drug-specific or published analysis.
**Status:** runnable. This example is a regression check, not validation; the closed-form kernel is
validated against an independent oracle through second order in
[`validation/michaelis_menten/`](../../../validation/michaelis_menten/README.md) (see Limitations for
what that covers) and as an ODE in [`validation/ode/`](../../../validation/ode/README.md).

## Model

`one_compartment_michaelis_menten`, a single compartment with amount `A` (mg):

    dA/dt = -VMAX_i * A / (KMA_i + A),   C = A / V_i,   KMA_i = KM * V_i

MANTRA solves it in closed form through the Lambert W function, `A(t) = KMA * W0(z)` with
`z = (A0/KMA) exp((A0 - VMAX t)/KMA)`, reseeding `A0` at each bolus. The kernel's `km` slot is an
amount, so the model declares KM as a concentration and converts it with the subject's volume
(`KMA_i`, an individual parameter written by `add-individual`). The kernel has no separate backend
(`resolved_backend: null`) and accepts intravenous boluses only.

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| VMAX | 20.0 | mg/h | positive | maximum elimination rate |
| KM | 2.0 | mg/L | positive | concentration at half VMAX |
| V | 20.0 | L | positive | volume |
| SIGMA_ADD | 0.05 | mg/L | nonnegative | additive residual SD |
| SIGMA_PROP | 0.1 | 1 | nonnegative | proportional residual SD |

`VMAX_i = VMAX * exp(ETA_VMAX)`, `V_i = V * exp(ETA_V)` (variances 0.09 and 0.04, a block-diagonal
structure keeping their covariance at zero); KM has no random effect. At low concentration the
clearance is `VMAX/KM = 10 L/h` (half-life 1.4 h); at 400 mg (initial concentration 20 mg/L, ten
times KM) elimination runs at nearly 20 mg/h for most of the first day. [`build.sh`](build.sh) writes
the package.

## Data

Synthetic: 18 subjects in three IV bolus dose levels of six, 25, 100 and 400 mg at time 0 (initial
concentrations of about 0.6, 2.5 and 10 times KM), sampled at 0.25, 0.5, 1, 2, 4, 6, 8, 12, 16 and 24
h ([`design.py`](design.py); seed 2361107). The generator writes every simulated value below 0.05 mg/L
as a left-censored record (`censored_observation`, `lloq: 0.05`): 32 of the 180 records, mostly late
samples at the two lower doses.

## Likelihood and objective

`DV` uses `combined_normal`; a censored record contributes `P(Y < 0.05)` under the same normal
(Beal's M3), never an imputed value, and is never dropped. The objective is `LaplaceContinuous`,
fitted by the default `rtr` with the `full_observed_laplace_hessian` uncertainty step.

## Running it

```sh
D=examples/models/michaelis-menten-elimination
target/release/mantra model check $D/model.json
target/release/mantra simulate $D/model.json $D/events.json --seed 11 --replicates 2 --threads 1
target/release/mantra evaluate-population $D/model.json $D/events.json
target/release/mantra fit $D/model.json $D/events.json --threads 1
target/release/mantra simulate $D/model.json $D/infusion.events.json --seed 1 --threads 1   # refused
```

The fit starts from `VMAX = 12, V = 30, KM = 5` and converges in 13 iterations with a qualified
uncertainty report:

| Parameter | Generating | Estimate | SE |
|---|---|---|---|
| VMAX (mg/h) | 20.0 | 23.8 | 2.2 |
| KM (mg/L) | 2.0 | 2.33 | 0.31 |
| V (L) | 20.0 | 19.2 | 1.1 |
| SIGMA_ADD (mg/L) | 0.05 | 0.049 | 0.007 |
| SIGMA_PROP | 0.1 | 0.106 | 0.008 |
| Omega VMAX, V | 0.09, 0.04 | 0.079, 0.051 | 0.027, 0.018 |

VMAX and KM are estimated together: they are separated only because the high dose saturates
elimination. The 18 drawn `ETA_VMAX` values have a mean of 0.11, so the subjects' VMAX values are on
average about 11% above the population value.

The `infusion-refused` workflow gives the same model a one-subject design with a 2-hour infusion
([`infusion.events.json`](infusion.events.json)). The Lambert W solution exists for boluses only (a
zero-order input breaks the separation of variables), so the command fails naming the dose record and
the routes the component accepts, rather than approximating it. A Michaelis-Menten model with an
infusion is written as a `generic_ode`, which integrates it numerically.

## Predictive check

The `vpc-simulation`, `vpc`, `vpc-plot` and `vpc-figure` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, request `vpc-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figure is compared byte for byte by `check`; it is a picture of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each nominal time; each band is the 90% interval of the same percentile across the replicates, its median dashed. The check pools the three dose levels, so the 95th percentile follows the 400 mg arm and the 5th percentile and the median the lower doses, which fall below the 0.05 mg/L LLOQ within hours (undefined there, on both sides alike). It is not prediction-corrected: with saturable elimination the typical prediction of a low dose late in the profile is tiny, and dividing by it inflated the corrected values near the LLOQ far beyond what the replicates show.

![Visual predictive check of the fit](figures/vpc.svg)

## Limitations

- The oracle in `validation/michaelis_menten/` checks the closed form's value and derivatives through
  second order; its third- and fourth-order derivatives, which the Laplace objective's exact
  derivatives use, are checked for convergence only, not against an independent oracle.
- Bolus doses only, as above; no covariates.

## References

- Ludden TM. Nonlinear pharmacokinetics: clinical implications. Clin Pharmacokinet.
  1991;20(6):429-446. [doi:10.2165/00003088-199120060-00001](https://doi.org/10.2165/00003088-199120060-00001)
- Mould DR, Upton RN. Basic concepts in population modeling, simulation, and model-based drug
  development - Part 2: introduction to pharmacokinetic modeling methods. CPT Pharmacometrics Syst
  Pharmacol. 2013;2:e38. [doi:10.1038/psp.2013.14](https://doi.org/10.1038/psp.2013.14)
