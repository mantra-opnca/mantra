# A PK/PD model composed from two packages

How do you join a pharmacokinetic model and a pharmacodynamic model that were written, checked
and versioned separately, without copying one into the other by hand? `mantra compose` reads a
composition document naming two child packages (each pinned by its semantic hash) and one link
from a declared output port of the PK child to a declared input port of the PD child. It writes
one ordinary flattened package plus a record of what it did. This example composes an oral
one-compartment PK model with an indirect-response model (inhibition of response production),
then simulates and fits the flattened package to concentration and response together.

**Provenance:** inspired by Dayneka, Garg and Jusko (1993), whose indirect-response model I is
the PD child. The two children and the composition are the validation fixtures of
[`validation/model_composition/`](../../../validation/model_composition/README.md) (copied here
unchanged, with the composition's source paths pointed at the copies); their values are
illustrative, not a published drug. The design is this example's.
**Status:** runnable. This example is a regression check, not validation. Composition (port
typing, unit checks, flattening, the record) is checked in
[`validation/model_composition/`](../../../validation/model_composition/README.md).

## Files

| File | What it is |
|---|---|
| `pk.model.json` | child `pk`: oral one-compartment PK, output port `CP` (mg/L) |
| `pd.model.json` | child `pd`: indirect response, inhibition of production, input port `CP_IN` (mg/L) |
| `pkpd.composition.json` | `mantra.model-composition/v1alpha1`: the two children by hash, the link `pk.CP -> pd.CP_IN`, doses go to `pk` |
| `model.json` | the flattened package `mantra compose` wrote (semantic hash `5b5b5c63...`) |

The `compose` workflow reruns the composition into a temporary file, and `compose-check` reports
that file's semantic hash. It equals the committed `model.json`'s (`expected/compose-check.json`
and `expected/model-check.json` are identical), so the committed package is exactly what the
composition produces.

## Model

Time in hours. The flattened package is one `generic_ode` whose ids are namespaced by child
(`pk.`, `pd.`):

    d(depot)/dt   = -KA depot
    d(central)/dt =  KA depot - (CL/V) central,            Cp = central / V   (mg/L)
    dR/dt         =  KIN (1 - IMAX Cp / (IC50 + Cp)) - KOUT R,      R(0) = KIN / KOUT

The PD child's input port `CP_IN` is replaced by the PK child's output `CP` everywhere it was
read; no other node changes. Doses go to `pk.depot` (first-order absorption).

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| pk.CL | 4.0 | L/h | positive | clearance |
| pk.V | 30.0 | L | positive | volume |
| pk.KA | 1.1 | 1/h | positive | absorption rate constant |
| pk.SIGMA_CONC | 0.1 | 1 | positive | proportional residual SD of concentration |
| pd.KIN | 12.0 | response units/h | positive | zero-order production rate |
| pd.KOUT | 0.4 | 1/h | positive | first-order loss rate |
| pd.IMAX | 0.8 | 1 | positive | maximal fractional inhibition of production |
| pd.IC50 | 0.9 | mg/L | positive | concentration of half-maximal inhibition |
| pd.SIGMA_RESP | 1.0 | response units | positive | additive residual SD of the response |

The response is dimensionless (unit `1`, baseline `KIN / KOUT = 30`). `CL`, `V` and `IC50` are
lognormal with variances 0.09, 0.06 and 0.08 and `Cov(ETA_CL, ETA_V) = 0.03`. The composite Omega is
block-diagonal by child (`[[pk.ETA_CL, pk.ETA_V], [pd.ETA_IC50]]`), as `compose` always writes it.

## Data

Synthetic: 18 subjects in three oral single-dose arms of 6 (10, 30 and 100 mg). Concentration
(`pk.CONC`) at 0.5, 1, 2, 4, 8, 12 and 24 h; response (`pd.RESP`) at baseline (before the dose) and
at 2, 4, 8, 12, 24, 36 and 48 h. That is 270 records, simulated from the flattened package's own
values (`examples.py generate-data`, seed 2361206). At 100 mg the typical concentration peaks near
2.5 mg/L at 2 h and the response falls from 30 to about 15 by 8 h.

## Likelihood and objective

`pk.CONC` uses `proportional_normal`, `pd.RESP` uses `additive_normal`. Each endpoint owns its own
residual parameter, and the two are conditionally independent given the random effects. The
population objective is `LaplaceContinuous` over both endpoints jointly; the fit uses the default
optimizer `rtr`, and its uncertainty step reports standard errors from
`full_observed_laplace_hessian`.

## Running it

```sh
D=examples/models/pkpd-composition
target/release/mantra compose $D/pkpd.composition.json \
  --child pk=$D/pk.model.json --child pd=$D/pd.model.json \
  --output flat.json --record composition-record.json
target/release/mantra model check flat.json          # same semantic hash as $D/model.json
target/release/mantra simulate $D/model.json $D/events.json --seed 18 --threads 1
target/release/mantra evaluate-population $D/model.json $D/events.json
target/release/mantra fit $D/model.json $D/events.json --threads 1     # full tier, about 45 s
```

The checked fit starts from `pk.CL = 3, pk.V = 40, pd.KOUT = 0.3, pd.IC50 = 1.5` and converges in
24 iterations with a qualified uncertainty report:

| Parameter | Generating | Estimate | SE |
|---|---|---|---|
| pk.CL (L/h) | 4.0 | 4.04 | 0.22 |
| pk.V (L) | 30.0 | 27.8 | 1.7 |
| pk.KA (1/h) | 1.1 | 1.04 | 0.035 |
| pd.KIN (1/h) | 12.0 | 11.99 | 0.74 |
| pd.KOUT (1/h) | 0.4 | 0.400 | 0.024 |
| pd.IMAX | 0.8 | 0.827 | 0.057 |
| pd.IC50 (mg/L) | 0.9 | 0.98 | 0.14 |
| pk.SIGMA_CONC | 0.1 | 0.097 | 0.0072 |
| pd.SIGMA_RESP | 1.0 | 0.972 | 0.061 |
| omega² CL, V, IC50 | 0.09, 0.06, 0.08 | 0.053, 0.061, 0.088 | 0.018, 0.021, 0.039 |

Every typical value is within 1.5 standard errors of its generating value.

## Predictive check

The `vpc-conc-*` and `vpc-response-*` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, requests `vpc-conc-request.json` and `vpc-response-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figures are compared byte for byte by `check`; they are pictures of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each nominal time; each band is the 90% interval of the same percentile across the replicates, its median dashed. The concentration check is prediction-corrected (three dose arms); the response check is not. Every observed percentile lies inside its interval (21 concentration and 24 response statistics).

![Prediction-corrected predictive check of the concentrations](figures/vpc-conc.svg)

![Visual predictive check of the response](figures/vpc-response.svg)

## Limitations

- Composition flattens to one `generic_ode`; MANTRA never runs two kernels side by side, so the
  closed-form PK child is solved by the integrator here.
- The PK and PD are fitted simultaneously. A sequential (PK first, then PD at fixed individual PK)
  analysis is a different estimator and is not shown.
- The children's values are illustrative.

## References

- Dayneka NL, Garg V, Jusko WJ. Comparison of four basic models of indirect pharmacodynamic
  responses. J Pharmacokinet Biopharm. 1993;21(4):457-478.
  [doi:10.1007/BF01061691](https://doi.org/10.1007/BF01061691)
