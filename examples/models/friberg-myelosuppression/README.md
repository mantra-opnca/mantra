# Chemotherapy-induced myelosuppression (Friberg)

Cytotoxic drugs kill dividing cells in the bone marrow, and the neutrophil count in blood falls days
later, once the cells that would have matured have not. Friberg et al. described this with a chain of
compartments: a proliferating, drug-sensitive pool, three transit compartments for maturation and
the circulating neutrophils, with a feedback from the circulating count on proliferation. Three
system parameters (baseline, mean transit time, feedback exponent) were similar across drugs; only
the drug's potency differed. This example simulates three 21-day cycles of a docetaxel-like drug and
fits the model to neutrophil counts and early plasma concentrations.

**Provenance:** adapted from Friberg et al. (2002). Kept: the structure (one proliferating, three
transit and one circulating compartment, `k_tr = 4 / MTT`, feedback `(Circ0 / Circ)^gamma`,
linear drug effect `E = Slope * C` on proliferation) and the docetaxel neutrophil estimates of
Circ0, MTT, gamma and Slope, their inter-individual variability on Circ0 and Slope, and the
proportional residual error, as Puisset et al. (2007, Table 2) list Friberg et al.'s values (the
2002 paper's own tables were not available to check). Changed: the plasma kinetics are a
one-compartment stand-in chosen to give a docetaxel-like exposure (about 5 mg h/L after 180 mg), not
docetaxel's three-compartment model, and they are fitted with the neutrophils rather than fixed from
a previous analysis; the random effect on MTT (16% CV in the source) is left out to keep the full-tier
fit to a few minutes; the source's additive residual component is left out.
**Status:** runnable. This example is a regression check, not validation. `generic_ode` execution is
checked in [`validation/ode/`](../../../validation/ode/README.md); a larger transit-and-feedback
myelosuppression model (platelets) is compared with mrgsolve in
[`validation/model_events/`](../../../validation/model_events/README.md).

## Model

    dA/dt     = -(CL / V) A                                   C = A / V   (mg/L)
    dPROL/dt  = k_tr PROL (1 - Slope_i C) (Circ0_i / CIRC)^gamma - k_tr PROL
    dT1/dt    = k_tr (PROL - T1)
    dT2/dt    = k_tr (T1 - T2)
    dT3/dt    = k_tr (T2 - T3)
    dCIRC/dt  = k_tr (T3 - CIRC)
    k_tr = 4 / MTT;   PROL(0) = T1(0) = T2(0) = T3(0) = CIRC(0) = Circ0_i      (10^9 cells/L)

Before treatment every compartment holds `Circ0` and nothing changes. During and just after the
infusion `Slope C` exceeds 1 and the proliferating pool shrinks; the deficit travels down the
chain in about `MTT = 88.7 h`, so the count reaches its nadir 7 to 10 days after each dose. The
feedback `(Circ0 / CIRC)^gamma` speeds proliferation while the count is low, which makes it recover
and briefly overshoot the baseline before the next cycle (typical day-21 counts of about 6.0 against
a baseline of 5.05). Three cycles show that the same parameters describe repeated courses.

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| CL | 35 | L/h | positive | clearance (chosen stand-in) |
| V | 50 | L | positive | volume (chosen stand-in) |
| CIRC0 | 5.05 | 10^9/L | positive | baseline neutrophil count |
| MTT | 88.7 | h | positive | mean transit time through the maturation chain |
| GAMMA | 0.161 | 1 | positive | feedback exponent |
| SLOPE | 10.6 | L/mg | positive | drug effect per concentration (10.6 mL/ug) |
| PROP_CP | 0.15 | 1 | nonnegative | proportional residual SD, concentration (chosen) |
| PROP_ANC | 0.273 | 1 | nonnegative | proportional residual SD, neutrophils |

Individual parameters are lognormal on CIRC0 and SLOPE, with variances 0.16 and 0.3 (42% and 60% CV)
in one block IIV, diagonal at the generating values; the fit estimates the full 2x2 block.

## Data

The data are synthetic: 24 subjects, a 1-hour IV infusion of 135 or 180 mg (12 per arm) every 21 days
for three cycles (0, 504 and 1008 h). Neutrophil counts (`NEUTROPHILS`) are drawn before each cycle
(recorded before the dose at the same time by `order`), on days 4, 7, 10 and 14 of each cycle and at
day 63; plasma concentrations (`CONC`) at 0.5, 1, 2, 4 and 8 h in cycle 1 only. Data were simulated
from the model's own values (`mantra simulate --seed 2361501`).

## Likelihood and objective

Both endpoints use `proportional_normal`. The population objective is `LaplaceContinuous`.

## Running it

```sh
python3 examples/tools/examples.py check friberg-myelosuppression              # quick tier
python3 examples/tools/examples.py check --tier full friberg-myelosuppression  # adds the fit
```

The fit (full tier, about 2 min under load) starts from `CL = 28`, `CIRC0 = 4`, `MTT = 110`,
`GAMMA = 0.25` and `SLOPE = 7` with the default `rtr` optimizer and `--max-iterations 150`. It
converges with objective 313.73, and its uncertainty report (`full_observed_laplace_hessian`) is
qualified:

| Parameter | Generating | Estimate | SE |
|---|---|---|---|
| CL (L/h) | 35 | 34.4 | 0.5 |
| V (L) | 50 | 49.1 | 0.9 |
| CIRC0 (10^9/L) | 5.05 | 5.21 | 0.50 |
| MTT (h) | 88.7 | 89.1 | 1.3 |
| GAMMA | 0.161 | 0.157 | 0.007 |
| SLOPE (L/mg) | 10.6 | 10.0 | 1.1 |
| PROP_CP | 0.15 | 0.141 | 0.009 |
| PROP_ANC | 0.273 | 0.263 | 0.011 |
| Var(ETA_CIRC0) | 0.16 | 0.19 | 0.06 |
| Var(ETA_SLOPE) | 0.3 | 0.26 | 0.08 |
| Cov(ETA_CIRC0, ETA_SLOPE) | 0 | -0.085 | 0.051 |

Every estimate is within about 1.7 standard errors of its generating value.

## Predictive check

The `vpc-conc-*` and `vpc-neutrophils-*` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, requests `vpc-conc-request.json` and `vpc-neutrophils-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figures are compared byte for byte by `check`; they are pictures of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each nominal time; each band is the 90% interval of the same percentile across the replicates, its median dashed. The two dose arms are pooled. Every observed percentile of both endpoints lies inside its simulated interval (15 concentration and 48 neutrophil statistics); the nadir near day 7 of each cycle and the rebound above baseline before the next are both reproduced.

![Visual predictive check of the concentrations](figures/vpc-conc.svg)

![Visual predictive check of the neutrophil counts](figures/vpc-neutrophils.svg)

## Limitations

- The plasma kinetics are not docetaxel's; the example shows the myelosuppression structure, not a
  docetaxel analysis.
- Friberg et al. proposed fixing the system parameters across drugs and estimating only the drug
  parameter. The example estimates all of them from 24 subjects; holding Circ0, MTT and gamma with a
  `--held-request` is the source's recommended use for a new drug.
- No random effect on MTT, no additive residual component and no below-quantification rule for
  counts.

## References

- Friberg LE, Henningsson A, Maas H, Nguyen L, Karlsson MO. Model of chemotherapy-induced
  myelosuppression with parameter consistency across drugs. J Clin Oncol. 2002;20(24):4713-4721.
  [doi:10.1200/JCO.2002.02.140](https://doi.org/10.1200/JCO.2002.02.140) (PMID 12488418)
- Puisset F, Alexandre J, Treluyer JM, Raoul V, Roché H, Goldwasser F, Chatelut E. Clinical
  pharmacodynamic factors in docetaxel toxicity. Br J Cancer. 2007;97(3):290-296.
  [doi:10.1038/sj.bjc.6603872](https://doi.org/10.1038/sj.bjc.6603872) (PMID 17595656)
