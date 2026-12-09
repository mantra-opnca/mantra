# Autoinduction by enzyme turnover (carbamazepine-like)

Carbamazepine induces the enzymes that clear it. After the first doses its concentrations climb as a
long half-life predicts; over the next one to three weeks clearance rises and the troughs fall back,
even though the dose has not changed. This example writes that as enzyme turnover: clearance is
proportional to an enzyme pool whose synthesis the drug stimulates and which is lost by first-order
degradation, so induction develops (and, after the last dose, wears off) at the enzyme's own
turnover rate, not at the drug's.

**Provenance:** adapted from the enzyme-activity model of Scheyer, Cramer & Mattson (1994) for
carbamazepine autoinduction, as their abstract states it: elimination linearly related to an enzyme
activity whose formation is an Emax function of the carbamazepine concentration and whose loss is
first order. The paper's estimates were not available to check, so the parameter values are the
example's choices, set to a carbamazepine-like scale, except the enzyme turnover rate constant,
which is taken from the CYP3A4 half-life of 70 h estimated by Magnusson et al. (2008).
**Status:** runnable. This example is a regression check, not validation. `generic_ode` execution is
checked in [`validation/ode/`](../../../validation/ode/README.md); a composed autoinduction model of
the same form is in [`validation/model_composition/`](../../../validation/model_composition/README.md).

## Model

Oral first-order absorption into one compartment; the enzyme pool `ENZ` is dimensionless and equal to
1 before treatment:

    dDEPOT/dt = -KA * DEPOT
    dCENT/dt  =  KA * DEPOT - (CL0 * ENZ / V) * CENT          C = CENT / V   (mg/L)
    dENZ/dt   =  KENZ * (1 + EMAX * C / (EC50 + C)) - KENZ * ENZ,      ENZ(0) = 1

At a constant concentration `ENZ` approaches `1 + EMAX C / (EC50 + C)` with the half-life
`ln 2 / KENZ = 70 h`, so clearance grows from `CL0` to at most `(1 + EMAX) CL0`. Because the
inducing concentration itself falls as clearance rises, the induced steady state solves
`C = Dose rate / (CL0 * ENZ(C))`; for 200 mg twice daily it gives about 1.7-fold induction here.

**Transient versus steady state.** The drug's own half-life before induction is
`ln 2 * V / CL0 = 35 h`; the enzyme's is 70 h. The first few days are therefore an accumulation
phase on an uninduced clearance: troughs rise to a maximum around day 4. Induction then catches up
and the troughs fall towards their induced steady state over the following week and a half (about
five enzyme half-lives). After the last dose the drug is cleared by the *induced* enzyme, faster
than after the first dose, while the enzyme itself returns to baseline only at its 70 h half-life.
For the typical subject on 200 mg twice daily (simulated with no random effects or residual noise): trough 4.8 mg/L on day 2, 5.3 on
day 4, 4.6 on day 7 and 4.1 on day 13.

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| KA | 0.5 | 1/h | positive | absorption rate constant |
| V | 90 | L | positive | apparent volume (V/F) |
| CL0 | 1.8 | L/h | positive | uninduced apparent clearance (CL/F) |
| KENZ | 0.0099 | 1/h | positive | enzyme turnover rate constant (`ln 2 / 70 h`) |
| EMAX | 2 | 1 | positive | maximal fractional induction of enzyme synthesis |
| EC50 | 5 | mg/L | positive | concentration for half-maximal induction |
| SD_ADD | 0.2 | mg/L | nonnegative | additive residual SD |
| PROP | 0.08 | 1 | nonnegative | proportional residual SD |

Individual parameters are lognormal on V and CL0 (variances 0.04 and 0.09 in one block IIV, diagonal
at the generating values; the fit estimates the full 2x2 block). KA, KENZ, EMAX and EC50 have no
random effect: an earlier version with a third random effect on EC50 made each fit iteration about
2.5 times slower, and 16 subjects inform EC50's spread poorly. Bioavailability is not
separated from clearance and volume (an oral-only design cannot), so CL0 and V are apparent values.

## Data

The data are synthetic: 16 subjects, 200 or 400 mg orally twice daily for 14 days (8 per arm; doses
at 0, 12, ..., 324 h), a first-dose profile (1, 2, 4, 8 h and the 12 h trough), troughs before the
morning dose on days 2, 4, 7, 10 and 13, a day-13 profile (2, 4 and 8 h after the morning dose) and
four samples 12 to 60 h after the last dose. A trough is recorded before the dose at the same time
(`order`). Data were simulated from the model's own values (`mantra simulate --seed 2361601`).

## Likelihood and objective

`CONC` uses `combined_normal`: variance `SD_ADD^2 + (PROP * C)^2`. The population objective is
`LaplaceContinuous`. The enzyme pool is never observed: everything the fit learns about `KENZ`,
`EMAX` and `EC50` comes from how the concentrations drift over the two weeks and how fast they fall
after the last dose.

## Running it

```sh
python3 examples/tools/examples.py check carbamazepine-autoinduction              # quick tier
python3 examples/tools/examples.py check --tier full carbamazepine-autoinduction  # adds the fit
```

The fit (full tier, about 4 min under load) starts from `CL0 = 2.5`, `V = 70`, `KA = 0.8`,
`KENZ = 0.02`, `EMAX = 1.2` and `EC50 = 3` with the default `rtr` optimizer and `--max-iterations 150`.
It converges with objective 174.05, and its uncertainty report (`full_observed_laplace_hessian`) is
qualified:

| Parameter | Generating | Estimate | SE |
|---|---|---|---|
| KA (1/h) | 0.5 | 0.533 | 0.023 |
| V (L) | 90 | 88.3 | 5.3 |
| CL0 (L/h) | 1.8 | 1.76 | 0.17 |
| KENZ (1/h) | 0.0099 | 0.0094 | 0.0011 |
| EMAX | 2 | 3.3 | 1.6 |
| EC50 (mg/L) | 5 | 13 | 10 |
| SD_ADD (mg/L) | 0.2 | 0.150 | 0.020 |
| PROP | 0.08 | 0.079 | 0.005 |
| Var(ETA_V) | 0.04 | 0.053 | 0.019 |
| Var(ETA_CL0) | 0.09 | 0.083 | 0.032 |
| Cov(ETA_V, ETA_CL0) | 0 | -0.017 | 0.018 |

The enzyme half-life (`ln 2 / KENZ`, 74 h against 70 h) and the baseline clearance are well determined.
`EMAX` and `EC50` are not separately determined: the concentrations stay mostly below the generating
`EC50`, where the induction `EMAX C / (EC50 + C)` is close to its slope `EMAX / EC50`. Over the range
the data cover, the two agree: at `C = 5` mg/L the induction is 1.00 at the generating values and 0.92
at the estimates, and at `C = 8` mg/L it is 1.23 and 1.27. A design with higher doses would separate
them.

## Predictive check

The `vpc-simulation`, `vpc`, `vpc-plot` and `vpc-figure` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, request `vpc-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figure is compared byte for byte by `check`; it is a picture of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each nominal time; each band is the 90% interval of the same percentile across the replicates, its median dashed. Prediction-corrected (`correction: prediction`), because the dose arms differ. One observed percentile of 51 (the 5th at 316 h) falls just outside its interval. The troughs fall from about four days on as induction raises clearance, and the replicates follow them.

![Visual predictive check of the fit](figures/vpc.svg)

## Limitations

- The enzyme pool is latent; a study that measured a probe substrate (as Magnusson et al. did with
  midazolam) would inform the turnover directly and could add the probe as a second endpoint.
- Carbamazepine-10,11-epoxide, also an inducer and active, is not modelled; nor is the
  heteroinduction of co-medications.
- 16 subjects and two dose levels inform `EMAX` and `EC50` only jointly and loosely; the fit is a
  demonstration, not a recovery study.

## References

- Scheyer RD, Cramer JA, Mattson RH. A pharmacodynamic approach to the estimate of carbamazepine
  autoinduction. J Pharm Sci. 1994;83(4):491-494.
  [doi:10.1002/jps.2600830409](https://doi.org/10.1002/jps.2600830409) (PMID 8046601)
- Magnusson MO, Dahl ML, Cederberg J, Karlsson MO, Sandström R. Pharmacodynamics of
  carbamazepine-mediated induction of CYP3A4, CYP1A2, and Pgp as assessed by probe substrates
  midazolam, caffeine, and digoxin. Clin Pharmacol Ther. 2008;84(1):52-62.
  [doi:10.1038/sj.clpt.6100431](https://doi.org/10.1038/sj.clpt.6100431) (PMID 17971810)
