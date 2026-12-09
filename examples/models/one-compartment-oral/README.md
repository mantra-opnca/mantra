# One-compartment oral absorption

The first model most population PK analyses fit: a drug absorbed by a first-order process from a
gut depot into one well-stirred compartment and eliminated linearly. Use it to learn the
package layout, the commands, and how a concentration below the quantification limit enters the
likelihood.

**Provenance:** inspired by the one-compartment model in Mould & Upton (2013, Part 2), as a textbook
form, not a reproduction of a published analysis. The package is the repository's canonical fixture
`fixtures/one_compartment_oral.model.json`, promoted unchanged.
**Status:** runnable. This example is a regression check, not validation. The closed-form kernel is
checked against analytical references in [`validation/analytical/`](../../../validation/analytical/README.md)
and the basic population workflow in [`validation/basic/`](../../../validation/basic/README.md).

## Model

The structural component is `one_compartment_linear` with `administration:
extravascular_first_order`. MANTRA evaluates it in closed form:

    C(t) = F * Dose * Ka / (V * (Ka - CL/V)) * (exp(-(CL/V) t) - exp(-Ka t))     (F = 1)

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| CL | 4.0 | L/h | positive | clearance |
| V | 20.0 | L | positive | volume |
| Ka | 1.2 | 1/h | positive | absorption rate constant |
| SIGMA_ADD | 0.05 | mg/L | nonnegative | additive residual SD |
| SIGMA_PROP | 0.1 | 1 | nonnegative | proportional residual SD |

Individual parameters are lognormal: `CL_i = CL * exp(ETA_CL)`, `V_i = V * exp(ETA_V)`,
`Ka_i = Ka * exp(ETA_KA)`. One subject-level block IIV holds `(ETA_CL, ETA_V, ETA_KA)` with
covariance

    [[0.09, 0.01, 0.00],
     [0.01, 0.09, 0.00],
     [0.00, 0.00, 0.16]]

so CL and V are correlated and Ka is independent.

## Data

The data are synthetic: 24 subjects, each given 100 mg orally at time 0 and sampled at 0.5, 1, 2,
4, 8, 12 and 24 h (`DV`, mg/L). They were simulated from the model's own values (`mantra simulate
--seed 2361001`, random effects and residual noise drawn). The 14 simulated values below the LLOQ
of 0.1 mg/L are written as `censored_observation` records with `lloq: 0.1`; the generator applies
that rule, not the model. The dose comes before any record at the same time, by `order`.

## Likelihood and objective

`DV` uses `combined_normal`: variance `SIGMA_ADD^2 + (SIGMA_PROP * C)^2`. A censored record
contributes `P(Y < LLOQ)` under that normal (Beal's M3), never a value imputed at the limit, and it
is never dropped: censored, missing, excluded and observed are distinct record states.

The population objective is `LaplaceContinuous`. The fit uses the default optimizer, `rtr` (the
Riemannian trust region on the product manifold of the parameter charts). Its uncertainty step
reports standard errors from `full_observed_laplace_hessian`, the observed Hessian of the Laplace
objective in the declared charts, pushed to natural units by the delta method.

## Running it

From the repository root, after `cargo build --release -p mantra-cli`:

```sh
D=examples/models/one-compartment-oral
target/release/mantra model check $D/model.json
target/release/mantra simulate $D/model.json $D/events.json --seed 11 --replicates 2
target/release/mantra evaluate-population $D/model.json $D/events.json
target/release/mantra fit $D/model.json $D/events.json
```

The checked fit starts from `CL = 3, V = 25, Ka = 0.8`, set on a copy with `mantra model
set-parameter`. It converges to `CL ≈ 3.95 L/h`, `V ≈ 20.1 L` and `Ka ≈ 1.14 1/h`, with a qualified
uncertainty report (`expected/fit.json`).

## Predictive check

The `vpc-simulation`, `vpc`, `vpc-plot` and `vpc-figure` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, request `vpc-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figure is compared byte for byte by `check`; it is a picture of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each nominal time; each band is the 90% interval of the same percentile across the replicates, its median dashed. Every observed percentile lies inside its simulated interval. At 24 h the 5th percentile and the median are undefined on both sides: most records there are below the 0.1 mg/L LLOQ, and the simulation is censored at the same limit.

![Visual predictive check of the fit](figures/vpc.svg)

## Limitations

- One correlated block. Inter-occasion variability, covariates and other residual models are in the
  examples on those topics.
- Twenty-four subjects estimate a 3×3 covariance only roughly. The fit is a demonstration, not a
  recovery study.

## References

- Mould DR, Upton RN. Basic concepts in population modeling, simulation, and model-based drug
  development - Part 2: introduction to pharmacokinetic modeling methods. CPT Pharmacometrics Syst
  Pharmacol. 2013;2:e38. [doi:10.1038/psp.2013.14](https://doi.org/10.1038/psp.2013.14)
- Beal SL. Ways to fit a PK model with some data below the quantification limit. J Pharmacokinet
  Pharmacodyn. 2001;28:481-504. [doi:10.1023/A:1012299115260](https://doi.org/10.1023/A:1012299115260)
