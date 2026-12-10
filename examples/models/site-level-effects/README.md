# Between-site variability above the subject level

Subjects recruited at the same site (or enrolled in the same study of a pooled analysis) share
things the model does not see: assay, population, protocol. Their parameters are then correlated,
and a model with subject-level variability alone treats them as independent. This example adds one
random effect per site, shared by every subject there, above each subject's own between-subject
variability, and compares the fit with a naive model that leaves the site tier out.

**Provenance:** inspired by the three-level (study, subject, residual) random-effect models of
pooled population PK analyses: Laporte-Simitsidis et al. (2000) showed by simulation that leaving
the between-study level out biases the estimated between-subject variances, and van Wijk et al.
(2023) describe nested between-study variability in individual patient data meta-analysis. Neither
paper's model, drug or values is reproduced: this is a one-compartment IV bolus model with
illustrative values and a site tier on clearance. The data are synthetic.
**Status:** runnable. This example is a regression check, not validation; see
[`validation/nested_random_effects/`](../../../validation/nested_random_effects/README.md) for the
group-level grammar, exact oracles, recovery against a naive control and the known limits, and
[`validation/group_uncertainty/`](../../../validation/group_uncertainty/README.md) for the group
fitter's uncertainty report.

## Model

One compartment, IV bolus (`one_compartment_linear`, `iv_bolus`):

    C(t) = Dose / V_i * exp(-(CL_i / V_i) t)

For subject `i` at site `s(i)`:

    CL_i = CL * exp(ETA_CL_i + KAPPA_SITE_s(i))
    V_i  = V  * exp(ETA_V_i)

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| CL | 5.0 | L/h | positive | typical clearance |
| V | 20.0 | L | positive | typical volume |
| SIGMA_ADD | 0.05 | mg/L | nonnegative | additive residual SD |
| SIGMA_PROP | 0.1 | 1 | nonnegative | proportional residual SD |

Random effects:

| Block | Level | Effects | Covariance (generating values) |
|---|---|---|---|
| IIV | subject | ETA_CL, ETA_V | diag(0.04, 0.04), a dense 2x2 block |
| IOG | group (`SITE`) | KAPPA_SITE | 0.09 |

The `IOG` block declares `"level": {"group": {"covariate": "SITE"}}`: membership comes from the
declared, time-invariant categorical covariate `SITE` (missingness forbidden), resolved once per
subject, never inferred. Between sites, typical clearance varies by about 30% (CV); within a site,
subjects' clearances vary by about 20%.

`build.sh` writes the package with `mantra model` commands (the group level is `set-level`)
and then derives `naive.model.json` from it: the same model with `KAPPA_SITE` removed and
`CL_i = CL * exp(ETA_CL)`.

## Data

Synthetic: 30 subjects at 10 sites (3 per site), each given 100 mg as an IV bolus at time 0 and
sampled at 0.25, 1, 2, 4, 8 and 12 h (`DV`, mg/L; 180 observations). Each subject carries a
`covariate_value` record for `SITE` at time 0. The design is written by `design.py`; the values were
simulated with seed 2361103 (one `KAPPA_SITE` per site, then each subject's effects and residual
noise). No record is censored or missing.

The realized site effects of this draw average about -0.18 on the log scale (their standard
deviation is 0.35), and the subjects' `ETA_CL` average -0.06: this data set's clearances sit about
22% below the typical value of 5 L/h. That is what the fits below recover.

## Likelihood and objective

`DV` uses `combined_normal`: variance `SIGMA_ADD^2 + (SIGMA_PROP * C)^2`.

The population objective is `LaplaceContinuous`. A site's subjects are no longer independent, so
the unit of the likelihood is the site: its `KAPPA_SITE` and its subjects' `(ETA_CL, ETA_V)` are
integrated together by one Laplace approximation at their joint mode (a cross-subject "hub" mode
search). `evaluate-population` reports each site's mode and Laplace term. `mantra fit` routes a
plan with a group-level block to the **group fitter** (`latent_structure: group`, optimizer
`rtr[group]`), whose uncertainty step reports the group-aware expected information's inverse.

The `information` workflow reports `variance_component_expected_information_log_cholesky`: the
linearized (REML-style) expected information of Omega, Sigma_group and the residual scales on the
log-Cholesky chart, at the package's values. Its sandwich couples every member of a site, so it is
reported for the population only, with an empty per-subject decomposition and the reason stated.

## Running it

```sh
target/release/mantra model check examples/models/site-level-effects/model.json
target/release/mantra simulate examples/models/site-level-effects/model.json examples/models/site-level-effects/events.json \
    --seed 11 --replicates 2 --threads 1
target/release/mantra evaluate-population examples/models/site-level-effects/model.json examples/models/site-level-effects/events.json
target/release/mantra information examples/models/site-level-effects/model.json examples/models/site-level-effects/events.json \
    --kind variance_component_expected_information_log_cholesky --threads 1
target/release/mantra fit start.model.json examples/models/site-level-effects/events.json --threads 1 --max-iterations 300
target/release/mantra fit examples/models/site-level-effects/naive.model.json examples/models/site-level-effects/events.json --threads 1
```

`start.model.json` is the package with `CL = 7` and `V = 15`. Both fits converge in well under a
second:

| Quantity | Generating | Site-tier fit (SE) | Naive fit (SE) |
|---|---|---|---|
| CL (L/h) | 5.0 | 3.92 (0.39) | 3.92 (0.25) |
| V (L) | 20.0 | 18.8 (0.8) | 18.8 (0.8) |
| Omega CL (subjects) | 0.04 | 0.035 (0.012) | 0.122 (0.032) |
| Omega V | 0.04 | 0.052 (0.014) | 0.052 (0.014) |
| Sigma_group KAPPA_SITE | 0.09 | 0.085 (0.043) | not modelled |
| objective (`LaplaceContinuous`) | | 76.34 | 83.28 |

The typical clearance of both fits is the data set's own (see Data): the site effects that were
drawn average below zero, and with 10 sites the standard deviation of their mean is about 0.1 on
the log scale, so 3.9 L/h is the realized value, not a fitting failure. The site-tier fit says so:
its standard error for CL (0.39) carries the uncertainty of sampling only 10 sites. The naive fit
puts the site variance into the subjects' (0.122, about 0.035 + 0.085) and reports CL about 40% too
precisely (SE 0.25), because it treats 30 subjects as 30 independent units when they are 10 groups.
The naive objective is 6.9 higher with one fewer variance parameter.

## Predictive check

The `vpc-simulation`, `vpc`, `vpc-plot` and `vpc-figure` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, request `vpc-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figure is compared byte for byte by `check`; it is a picture of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each nominal time; each band is the 90% interval of the same percentile across the replicates, its median dashed. The check is uncorrected (`correction: none`): a prediction correction reads the population prediction with every random effect at zero, which a group-level plan does not define, so `mantra vpc` refuses it by name (issue #393). Each replicate draws new site effects as well as new subject effects, so the bands carry both tiers of variability. Every observed percentile lies inside its interval.

![Visual predictive check of the fit](figures/vpc.svg)

## Limitations

- One unparented group tier. Deeper chains (arm within site within study) are fitted by the
  group-chain fitter, but the middle tier carries a variance bias that does not shrink with more
  studies (`validation/nested_random_effects`, RQ6); a crossed design (a forest of unrelated tiers)
  is refused.
- With 10 sites the site variance is imprecise (relative SE about 50%); single-digit group counts
  carry a substantial group-variance bias (RQ3 of the same evidence).
- `information`'s default kind and the Laplace expected score information do not take a group-level
  plan; the kinds that dispatch on the plan's group shape are the fixed-effect Gauss-Newton blocks and
  the variance-component sandwich used here.
- Membership is by a declared covariate only: a subject's site must be known.

## References

- Laporte-Simitsidis S, Girard P, Mismetti P, Chabaud S, Decousus H, Boissel JP. Inter-study
  variability in population pharmacokinetic meta-analysis: when and how to estimate it? J Pharm Sci.
  2000;89(2):155-167.
  [doi:10.1002/(SICI)1520-6017(200002)89:2<155::AID-JPS3>3.0.CO;2-2](https://doi.org/10.1002/(SICI)1520-6017(200002)89:2%3C155::AID-JPS3%3E3.0.CO;2-2)
- van Wijk RC, Imperial MZ, Savic RM, Solans BP. Pharmacokinetic analysis across studies to drive
  knowledge-integration: a tutorial on individual patient data meta-analysis (IPDMA). CPT
  Pharmacometrics Syst Pharmacol. 2023;12:1187-1200.
  [doi:10.1002/psp4.13002](https://doi.org/10.1002/psp4.13002)
