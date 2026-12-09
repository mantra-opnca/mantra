# Voriconazole auto-inhibition with a four-level CYP2C19 phenotype

Voriconazole's pharmacokinetics are nonlinear for two different reasons that are easy to confuse.
Its clearance is partly **saturable** (a Michaelis-Menten-like capacity limit: a higher concentration
is cleared less efficiently *at that moment*), and the drug **inhibits its own metabolism** over time
(auto-inhibition: exposure accumulated over hours and days lowers clearance, and the lower clearance
persists after concentrations fall). Kim et al. (2019) described the second with an empirical
inhibition compartment whose concentration lowers clearance, and found the CYP2C19 phenotype to
shift both the initial clearance and the fraction of it that cannot be inhibited. This example
writes that clearance model, with the phenotype as a categorical covariate with four declared
levels.

**Provenance:** inspired by Kim et al. (2019). Kept from the paper: the clearance model
`CL = CL0 x INH`, `INH = RCLF + (1 - RCLF)(1 - CINH / (IC50 + CINH))` (their equations 1 and 2), the
exponential CYP2C19 effects on CL0 and RCLF referenced to extensive (here: normal) metabolizers,
`IC50` fixed at 0.01, first-order absorption with a lag, and the values in their Tables 2 and 3
(CL0, V2, V3, Q2, KA, F1, ALAG1, RCLF, KIC, the phenotype effects, the CL/V2/RCLF variability, the
healthy-volunteer additive error) and their standard regimen. Changed: (1) the paper's second
peripheral compartment (V4, Q3) is left out, so the disposition is two-compartment; (2) the paper
does not give the inhibition compartment's differential equation, only its rate constant `KIC`
("rate constant into inhibition compartment"), so the example assumes the effect-compartment form
`dCINH/dt = KIC (C - CINH)` with CINH in mg/L; (3) the phenotype has four levels, PM, IM, NM and RM,
where the paper had EM, IM and PM: NM is the paper's EM, and RM (*1/*17) has no effect of its own,
since the paper analysed its one *1/*17 subject with the EMs; (4) body weight and liver function
covariates, the patient residual error and the patient data are left out; (5) bioavailability and
lag are fixed literals on the oral route (the design is oral only and cannot inform F); (6) V2 has
no random effect (40.2% CV in the paper), which, with a smaller design than first drafted, keeps
the full-tier fit to a few minutes. Because of (1) and (2) this is not the paper's model, and the
values are not re-estimates of it.
**Status:** runnable. This example is a regression check, not validation. Categorical covariates are
checked in [`validation/categorical_covariates/`](../../../validation/categorical_covariates/README.md)
and `generic_ode` execution in [`validation/ode/`](../../../validation/ode/README.md).

## Model

    dDEPOT/dt = -KA DEPOT                         (oral doses: lag 0.237 h, F = 0.876)
    dCENT/dt  =  KA DEPOT - (CL0_i / V2) INH CENT - (Q / V2) CENT + (Q / V3) PERI
    dPERI/dt  =  (Q / V2) CENT - (Q / V3) PERI
    dCINH/dt  =  KIC (C - CINH),   C = CENT / V2 (mg/L),   CINH(0) = 0
    INH       =  RCLF_i + (1 - RCLF_i) (1 - CINH / (IC50 + CINH))

    CL0_i  = CL0  exp(B_CL_IM [IM] + B_CL_PM [PM] + ETA_CL)
    RCLF_i = RCLF exp(B_RCLF_IM [IM] + B_RCLF_PM [PM] + ETA_RCLF)

`[IM]` is `categorical_covariate_equals(CYP2C19, "IM")`: 1 for a subject whose declared phenotype is
IM, 0 otherwise. NM and RM subjects take the reference values.

**Auto-inhibition versus saturation.** A saturable clearance depends on the concentration now: it
falls the moment concentrations rise and recovers as soon as they fall, and a single dose already
shows it. Auto-inhibition depends on the *history* of exposure, carried here by `CINH`: clearance
starts at `CL0` with every dose, the first doses look linear, and clearance keeps falling for as long
as `CINH` keeps rising, towards `RCLF CL0` (16% of `CL0` for NM). This model has no saturable term;
its only nonlinearity is the time course of `INH`.

**Transient versus steady state.** `CINH` approaches `C` with the time constant `1/KIC = 500 h`, but
inhibition is half-maximal already at `CINH = IC50 = 0.01 mg/L`, which a concentration of 2 mg/L
puts into the inhibition compartment within a few hours. So most of the inhibition develops over the
first day, and the remainder over weeks: for the typical NM subject (`typical-profile`), the
morning trough is 0.57 mg/L on day 2, 0.70 on day 4 and still climbing on day 7 (0.88), when
clearance is about `0.2 CL0`. On the declining dose (400 mg twice, then 200 mg twice daily) a trough
that keeps rising through the first week is the signature of auto-inhibition, which a linear model
fitted to the first day would miss. The phenotype sets the level: typical day-7 troughs are 0.88
(NM and RM), 2.4 (IM) and 4.6 mg/L (PM).

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| KA | 1.23 | 1/h | positive | absorption rate constant |
| V2 | 35.7 | L | positive | central volume |
| Q | 10.9 | L/h | positive | intercompartmental clearance (Kim's Q2) |
| V3 | 58.9 | L | positive | peripheral volume |
| CL0 | 45.3 | L/h | positive | initial clearance, NM (Kim's EM) |
| RCLF | 0.162 | 1 | positive | fraction of CL0 that cannot be inhibited, NM |
| B_CL_IM, B_CL_PM | -0.186, -0.746 | 1 | real | phenotype effects on log CL0 |
| B_RCLF_IM, B_RCLF_PM | -0.51, -0.44 | 1 | real | phenotype effects on log RCLF |
| KIC | 0.002 | 1/h | positive | rate constant of the inhibition compartment (unit assumed) |
| IC50 | 0.01 | mg/L | positive | CINH for half-maximal inhibition; held in the fit |
| SD_ADD | 0.208 | mg/L | nonnegative | additive residual SD |

The random effects are lognormal on CL0 and RCLF with variances 0.0448 and 0.259 (21.4% and 54.4%
CV in Kim et al.), in one block IIV, diagonal at the generating values; the fit estimates the full
2x2 block.

## Data

The data are synthetic: 16 subjects, 6 NM, 4 IM, 4 PM and 2 RM, the phenotype a declared categorical
covariate (`levels: PM, IM, NM, RM`, missingness forbidden). Every subject takes 400 mg orally twice
daily for two doses, then 200 mg twice daily to day 7 (14 doses, 0 to 156 h). Nine concentrations per
subject: 1, 4 and 8 h after the first dose, morning troughs on days 2, 4, 6 and 7 (24, 72, 120 and
144 h; recorded before the dose at the same time by `order`), 2 h after the 144 h dose and 12 h after
the last. Data were simulated from the model's own values (`mantra simulate --seed 2361701`);
simulated concentrations below 0.1 mg/L (8 records) are written as `censored_observation` records
with `lloq: 0.1`.

## Likelihood and objective

`CONC` uses `additive_normal` with SD `SD_ADD`; a censored record contributes `P(Y < 0.1)` under that
normal and is never dropped. Kim et al. fitted log-transformed concentrations and report this SD on
the concentration scale; the example uses it as an additive error on concentrations. The population
objective is `LaplaceContinuous`.

## Running it

```sh
python3 examples/tools/examples.py check voriconazole-autoinhibition              # quick tier
python3 examples/tools/examples.py check --tier full voriconazole-autoinhibition  # adds the fit
```

The fit (full tier, about 10 min under heavy load) starts from `CL0 = 60`, `V2 = 45`, `RCLF = 0.25`
and `KIC = 0.004` with the default `rtr` optimizer and `--max-iterations 150`, with `IC50` held at
0.01 mg/L by `held.json` (Kim et al. fixed it too). It converges with objective 46.55, and its
uncertainty report (`full_observed_laplace_hessian`) is qualified:

| Parameter | Generating | Estimate | SE |
|---|---|---|---|
| KA (1/h) | 1.23 | 1.40 | 0.24 |
| V2 (L) | 35.7 | 39.2 | 5.1 |
| Q (L/h) | 10.9 | 9.2 | 2.4 |
| V3 (L) | 58.9 | 52.2 | 11.9 |
| CL0 (L/h) | 45.3 | 58.6 | 8.4 |
| B_CL_IM | -0.186 | -0.48 | 0.13 |
| B_CL_PM | -0.746 | -1.04 | 0.15 |
| RCLF | 0.162 | 0.169 | 0.040 |
| B_RCLF_IM | -0.51 | -0.91 | 0.35 |
| B_RCLF_PM | -0.44 | -0.63 | 0.35 |
| KIC (1/h) | 0.002 | 0.0025 | 0.0008 |
| IC50 (mg/L) | 0.01 | 0.01 (held) | |
| SD_ADD (mg/L) | 0.208 | 0.223 | 0.015 |
| Var(ETA_CL) | 0.0448 | 0.031 | 0.015 |
| Var(ETA_RCLF) | 0.259 | 0.29 | 0.11 |
| Cov(ETA_CL, ETA_RCLF) | 0 | -0.022 | 0.030 |

`CL0` and the IM and PM clearance effects are 1.6 to 2.3 standard errors from their generating
values, in compensating directions: the reference clearance is high and both effects are more
negative. The data set supports this: the objective is 46.55 at the estimates against 53.61 at the
generating values. Only 8 of the 16 subjects (6 NM, 2 RM) inform the reference clearance, so this
design separates the genotype groups' clearances better than it places the reference level.

## Predictive check

The `vpc-simulation`, `vpc`, `vpc-plot` and `vpc-figure` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, request `vpc-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figure is compared byte for byte by `check`; it is a picture of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each nominal time; each band is the 90% interval of the same percentile across the replicates, its median dashed. Prediction-corrected (`correction: prediction`), because the four CYP2C19 groups have different typical clearances, and censored at the 0.1 mg/L LLOQ as the data are. One observed percentile of 23 (the median at 4 h) falls just outside its interval. The rise of the troughs over the first week, as auto-inhibition lowers clearance, is within the replicates.

![Prediction-corrected predictive check of the concentrations](figures/vpc.svg)

## Limitations

- Not the source's model: one peripheral compartment fewer and an assumed inhibition-compartment
  equation (see Provenance). The phenotype effects are the source's estimates under its model.
- RM has no parameter. Giving it one is one `mantra model add-parameter` and one more indicator term
  in `CL0_i`; this design has only 4 RM subjects to inform it.
- `categorical_condition` inside an individual parameter that a `generic_ode` derivative reads does
  not compile at this revision ("categorical_select/categorical_condition are not yet valid inside
  generic_ode derivatives"; issue #391), so the phenotype is read through
  `categorical_covariate_equals` indicators, which give the same individual parameters.
- No saturable clearance, no IV doses, no body-weight or liver-function covariates.

## References

- Kim Y, Rhee SJ, Park WB, Yu KS, Jang IJ, Lee S. A personalized CYP2C19 phenotype-guided dosing
  regimen of voriconazole using a population pharmacokinetic analysis. J Clin Med. 2019;8(2):227.
  [doi:10.3390/jcm8020227](https://doi.org/10.3390/jcm8020227) (PMID 30744151, open access)
- Plock N, Buerger C, Joukhadar C, Kljucar S, Kloft C. Does linezolid inhibit its own metabolism?
  Population pharmacokinetics as a tool to explain the observed nonlinearity in both healthy
  volunteers and septic patients. Drug Metab Dispos. 2007;35(10):1816-1823.
  [doi:10.1124/dmd.106.013755](https://doi.org/10.1124/dmd.106.013755) (PMID 17639029)
