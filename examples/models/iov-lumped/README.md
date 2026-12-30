# Inter-occasion variability with lumped effects

[Inter-occasion variability](../iov-occasions/README.md) draws a new clearance effect at every dose
from a block of its own, at the occasion level. The same variability can be written inside the subject
block: one effect for each occasion, all with one variance. This is the form NONMEM's
`$OMEGA BLOCK(1) SAME` takes, called *lumped* here. This example has between-subject (IIV) and
inter-occasion (IOV) variability on the same clearance, over three weekly oral doses.

**Provenance:** inspired by Karlsson & Sheiner (1993): their IOV model (a random effect redrawn at
every occasion and added to the subject's between-subject effect) is kept. The oral one-compartment
model and its values are those of the `iov-occasions` example, not taken from their paper. The data
are synthetic.
**Status:** runnable. This example is a regression check, not validation; see
[`validation/iov_lumped_eta/`](../../../validation/iov_lumped_eta/README.md) for the lumped form and
[`validation/covariance_replication/`](../../../validation/covariance_replication/README.md) for the
shared variance.

## Model

One compartment with first-order absorption from a gut depot (`one_compartment_linear`,
`extravascular_first_order`, F = 1), evaluated in closed form. In occasion `k`:

    CL_ik = CL * exp(ETA_CL + CL_IOV_OCCk)
    V_i   = V  * exp(ETA_V)
    Ka_i  = Ka * exp(ETA_KA)

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| CL | 2.8 | L/h | positive | typical clearance |
| V | 32.0 | L | positive | typical volume |
| Ka | 1.5 | 1/h | positive | typical absorption rate constant |
| SIGMA_ADD | 0.05 | mg/L | nonnegative | additive residual SD |
| SIGMA_PROP | 0.1 | 1 | nonnegative | proportional residual SD |

All six random effects are in the one subject block, `IIV`:

| Effects | Covariance (generating values) |
|---|---|
| ETA_CL, ETA_V, ETA_KA | diag(0.09, 0.04, 0.16), covariances free |
| CL_IOV_OCC1, CL_IOV_OCC2, CL_IOV_OCC3 | 0.04 each: one variance, tied by `same` |

The block's `structure` puts each occasion effect in a group of its own, so an occasion effect
covaries with nothing. It has to be there. Without it the first occasion's effect could covary with
`ETA_CL` while the tied ones could not, and clearance would vary more or less in the first occasion
than in the others. MANTRA refuses such a model and names the structure that repairs it
([`docs/model-ir.md`](../../../docs/model-ir.md), "Lumped-eta IOV").

`build.sh` writes the package with `mantra model` commands. `add-iov-lumped` adds the effects, the
tie, the structure and the occasion rule in one step, so none of them is written by hand. The rule
is that of `iov-occasions`: every dose opens a new occasion, and a record before the first dose
would be refused. `--max-groups 3` declares how many occasions there are; a subject with a fourth
dose would be refused, never pooled into the third.

## Data

Synthetic: 16 subjects, each given 300 mg orally at 0, 168 and 336 h, sampled 0.5, 1, 2, 4, 8, 12
and 24 h after each dose (`DV`, mg/L; 21 observations a subject, 336 in all). The design is written
by `design.py`; the values were simulated from the model's own values with seed 5061229, every
random effect and residual drawn. No record is censored or missing.

## Likelihood and objective

`DV` uses `combined_normal`: variance `SIGMA_ADD^2 + (SIGMA_PROP * C)^2`.

The population objective is `LaplaceContinuous` over each subject's six effects. A lumped plan is a
single-level plan, so `mantra fit` runs the ordinary single-level fitter (`rtr`), and `information`,
`diagnostics` and `geometry`, which refuse an occasion-level plan, take this one. The two forms are
one model: fitted to the same records they reach the same objective and estimates
(`crates/mantra-cli/tests/iov_lumped_cli.rs`).

## Running it

```sh
target/release/mantra model check examples/models/iov-lumped/model.json
target/release/mantra simulate examples/models/iov-lumped/model.json examples/models/iov-lumped/events.json \
    --seed 11 --replicates 2 --threads 1
target/release/mantra evaluate-population examples/models/iov-lumped/model.json examples/models/iov-lumped/events.json
target/release/mantra fit start.model.json examples/models/iov-lumped/events.json --threads 1 --max-iterations 300 --output fit.json
```

`start.model.json` is the package with `CL = 4.0`, `V = 25.0` and `Ka = 1.0` (the workflow's
`start`). The fit converges in 12 iterations:

| Parameter | Generating | Estimate | SE |
|---|---|---|---|
| CL (L/h) | 2.8 | 3.30 | 0.26 |
| V (L) | 32.0 | 27.9 | 1.1 |
| Ka (1/h) | 1.5 | 1.38 | 0.14 |
| Omega CL | 0.09 | 0.092 | 0.036 |
| Omega V | 0.04 | 0.025 | 0.009 |
| Omega Ka | 0.16 | 0.146 | 0.056 |
| Omega CL_IOV | 0.04 | 0.027 | 0.007 |
| SIGMA_ADD (mg/L) | 0.05 | 0.040 | 0.013 |
| SIGMA_PROP | 0.1 | 0.099 | 0.005 |

V is 3.6 standard errors below its generating value, and that is the sample: the 16 drawn `ETA_V`
have mean -0.12 and variance 0.025, where the model has 0 and 0.04, so these subjects' own typical
volume is near 28 L. Every other estimate is within two standard errors.

## Predictive check

The `vpc-simulation`, `vpc`, `vpc-plot` and `vpc-figure` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, request `vpc-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figure is compared byte for byte by `check`; it is a picture of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each nominal time; each band is the 90% interval of the same percentile across the replicates, its median dashed. The check is uncorrected (`correction: none`). The replicates draw a new clearance effect at each dose, as the fit does. All 63 observed percentiles lie inside their intervals. The check is of the fit against its own data, so this is weaker evidence than new data would give.

![Visual predictive check of the fit](figures/vpc.svg)

## Limitations

- The number of occasions is part of the model (`--max-groups`). Where subjects differ in how many
  they have, or have many, the occasion-level form of `iov-occasions` needs no such number.
- Every declared occasion adds a random effect to every subject, and the cost of a fit grows with
  them.

## References

- Karlsson MO, Sheiner LB. The importance of modeling interoccasion variability in population
  pharmacokinetic analyses. J Pharmacokinet Biopharm. 1993;21:735-750.
  [doi:10.1007/BF01113502](https://doi.org/10.1007/BF01113502)
