# Parent and metabolite, two endpoints

An oral parent drug whose clearance forms one metabolite, with both concentrations measured in the
same samples. The example shows two endpoints with their own residual parameters, a `generic_ode`
written by `mantra model` commands, and the compiler proving that ODE affine so it runs on the
matrix exponential rather than an integrator.

**Provenance:** inspired by the compartmental modelling in Mould & Upton (2013, Part 2); a textbook
parent-metabolite structure with illustrative values, not a drug-specific or published analysis.
**Status:** runnable. This example is a regression check, not validation; multi-endpoint likelihoods
are covered in [`validation/multi_endpoint/`](../../../validation/multi_endpoint/README.md) and the
affine-ODE backend in [`validation/generic_ode_affine/`](../../../validation/generic_ode_affine/README.md).

## Model

A `generic_ode` with three amount states (mg), the extravascular route dosing `GUT`:

    dGUT/dt = -KA * GUT
    dAP/dt  =  KA * GUT - CL_i/V_i * AP
    dAM/dt  =  CL_i/V_i * AP - CLM_i/VM * AM
    CP = AP / V_i,   CM = AM / VM          (output ports, mg/L)

All of the parent's clearance forms the metabolite (`fm = 1`). This is an identifiability choice, not
a claim about a drug: with metabolite data alone only `VM/fm` and `CLM/fm` are identifiable, so VM and
CLM are apparent values, and the metabolite amount is expressed in parent mass units. `dosing:
{mode: routes, extravascular: {kind: direct, compartment: GUT}}` declares the route; the single-route
`direct` form accepts no extravascular bolus and would refuse the data by name.

The derivatives are affine in the state with constant coefficients between events, so compilation
proves the system `y' = A y` and executes it on the matrix exponential: `inspect-model` reports
`resolved_backend: matrix_exponential` with the notice `proved_affine_matrix_exponential_backend`
(also printed to stderr once per command). `--generic-ode-backend integrator` integrates the same
model instead.

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| KA | 1.0 | 1/h | positive | absorption rate constant |
| CL | 10.0 | L/h | positive | parent clearance (formation of metabolite) |
| V | 50.0 | L | positive | parent volume |
| CLM | 20.0 | L/h | positive | apparent metabolite clearance |
| VM | 30.0 | L | positive | apparent metabolite volume |
| PROP_P | 0.1 | 1 | nonnegative | parent proportional residual SD |
| PROP_M | 0.1 | 1 | nonnegative | metabolite proportional residual SD |

`CL_i`, `V_i` and `CLM_i` are log-normal (variances 0.09, 0.04, 0.09), block-diagonal; KA and VM have no
random effect. [`build.sh`](build.sh) writes the package; the output ports are added with `mantra
model add-output` and the structure with `set-block-structure`.

## Data

Synthetic: 16 subjects, 200 mg orally at time 0; at 0.5, 1, 2, 3, 4, 6, 8, 12 and 24 h one `PARENT` and
one `METABOLITE` record (each record names its endpoint), 288 observations in all
([`design.py`](design.py); seed 2361110). No covariates or censoring.

## Likelihood and objective

Each endpoint has its own `proportional_normal` likelihood and residual parameter (endpoints own
disjoint residual parameters); the two records at one time are conditionally independent given the
random effects. The objective is `LaplaceContinuous`, fitted by the default `rtr` with the
`full_observed_laplace_hessian` uncertainty step.

## Running it

```sh
D=examples/models/parent-metabolite
target/release/mantra model check $D/model.json
target/release/mantra inspect-model $D/model.json
target/release/mantra simulate $D/model.json $D/events.json --seed 11 --replicates 2 --threads 1
target/release/mantra evaluate-population $D/model.json $D/events.json
target/release/mantra evaluate-population $D/model.json $D/events.json --generic-ode-backend integrator
target/release/mantra fit $D/model.json $D/events.json --threads 1
```

The two evaluations agree to about 5e-10 relative (-294.86979203 and -294.86979188): the matrix
exponential is exact, the integrator accurate to its tolerances. The fit starts from `KA = 0.6, CL =
6, V = 80, CLM = 30, VM = 15`, converges in 22 iterations and gives a qualified uncertainty report:

| Parameter | Generating | Estimate | SE |
|---|---|---|---|
| KA (1/h) | 1.0 | 1.02 | 0.03 |
| CL (L/h) | 10.0 | 9.23 | 0.70 |
| V (L) | 50.0 | 52.0 | 2.9 |
| CLM (L/h) | 20.0 | 22.7 | 0.88 |
| VM (L) | 30.0 | 30.1 | 0.83 |
| PROP_P | 0.1 | 0.102 | 0.007 |
| PROP_M | 0.1 | 0.105 | 0.007 |
| Omega CL, V, CLM | 0.09, 0.04, 0.09 | 0.091, 0.046, 0.023 | 0.033, 0.017, 0.009 |

The CLM row is the sample, not the fit: the 16 drawn `ETA_CLM` values have a mean of 0.12 (so the
subjects' CLM averages about 22.6 L/h) and a sample variance of 0.022.

## Predictive check

The `vpc-parent-*` and `vpc-metabolite-*` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, requests `vpc-parent-request.json` and `vpc-metabolite-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figures are compared byte for byte by `check`; they are pictures of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each nominal time; each band is the 90% interval of the same percentile across the replicates, its median dashed. Every observed percentile of both endpoints lies inside its simulated interval.

![Visual predictive check of the parent concentrations](figures/vpc-parent.svg)

![Visual predictive check of the metabolite concentrations](figures/vpc-metabolite.svg)

## Limitations

- `fm = 1` by construction, as above.
- The metabolite has no peripheral compartment and is not formed presystemically.

## References

- Mould DR, Upton RN. Basic concepts in population modeling, simulation, and model-based drug
  development - Part 2: introduction to pharmacokinetic modeling methods. CPT Pharmacometrics Syst
  Pharmacol. 2013;2:e38. [doi:10.1038/psp.2013.14](https://doi.org/10.1038/psp.2013.14)
