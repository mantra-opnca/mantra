# Transform-both-sides residual error with a Box-Cox transform

Residual error in PK data is rarely additive or exactly proportional, and its distribution is often
skewed. The dynamic transform-both-sides (dTBS) approach estimates the shape instead of choosing it:
both the observation and the prediction pass through a Box-Cox transform with a fitted exponent
`LAMBDA`, and the residual is normal on that scale. `LAMBDA = 1` is an additive error, `LAMBDA = 0`
an exponential (log-normal) error, and values between let the data decide. The structural model is
one-compartment oral PK.

**Provenance:** adapted from Dosne, Bergstrand and Karlsson (2016). Kept: the Box-Cox transform of
both sides with an estimated shape, and the comparison against the untransformed model by the change
in objective. Changed: the error on the transformed scale is additive here, whereas Dosne et al. pair
the transform with a power error model whose exponent is also estimated. MANTRA's `power_normal`
inside `transform_both_sides` raises the *transformed* prediction to the power
(`docs/likelihood-library.md`), which is a different model, so it is not used. Values and data are
invented; the PK is the repository's oral fixture with two random effects.
**Status:** runnable. This example is a regression check, not validation. The `transform_both_sides`
density, Jacobian and Fisher weight are checked against independent formulas in
[`validation/tbs_likelihoods/`](../../../validation/tbs_likelihoods/README.md); the normal-family
error kinds in [`validation/likelihood/`](../../../validation/likelihood/README.md). Recovery of
`LAMBDA` by a fit is shown only by this example's single data set.

## Model

    C(t) = Dose * Ka / (V_i (Ka - CL_i/V_i)) * (exp(-(CL_i/V_i) t) - exp(-Ka t))
    CL_i = CL * exp(ETA_CL),  V_i = V * exp(ETA_V),  Ka_i = Ka

Residual (`transform_both_sides`, `box_cox` transform, `additive_normal` error):

    g(x) = (x^LAMBDA - 1) / LAMBDA        (ln x at LAMBDA = 0)
    g(Y) ~ Normal(g(C), SIGMA_TBS^2)

The density of `Y` includes the Jacobian `|g'(Y)| = Y^(LAMBDA - 1)`.

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| CL | 4.0 | L/h | positive | clearance |
| V | 20.0 | L | positive | volume |
| Ka | 1.2 | 1/h | positive | absorption rate constant (no random effect) |
| LAMBDA | 0.3 | 1 | real | Box-Cox shape (`residual` role) |
| SIGMA_TBS | 0.2 | 1 | nonnegative | residual SD on the transformed scale |

One subject-level block `IIV` holds `(ETA_CL, ETA_V)` with covariance `[[0.09, 0], [0, 0.04]]`; its
covariance cell is fitted.

## Data

The data are synthetic: 24 subjects, 100 mg by mouth at time 0, sampled at 0.5, 1, 2, 3, 4, 6, 8 and
12 h ([`design.py`](design.py)), simulated from the model's own values (`examples.py generate-data`,
seed 2361105). The dose comes before any record at the same time, by `order`.

`mantra simulate` draws each observation from the declared density by inversion (the desugared
`custom` likelihood is sampled from its own density): on the transformed scale, so the residuals are
skewed as the model says. With `LAMBDA = 0.3` the support of `g(Y)` is bounded below by `-1/LAMBDA`,
so the normal law on the transformed scale is truncated there and the density of `Y` integrates to
less than one where `g(C)` lies within a few `SIGMA_TBS` of the bound. The simulator refuses to
sample such a record by name ("the density does not integrate to one"). A 24 h sample in the first
version of this design reached concentrations near `1e-3` mg/L in subjects with a high clearance and
was refused; the design therefore stops at 12 h.

## Likelihood and objective

`transform_both_sides` desugars at compile time into a `custom` likelihood with exact derivatives. It
declares `ExpectedInformationSupport::ClosedForm`: the Fisher weight is the error model's,
`1 / SIGMA_TBS^2`, times `g'(C)^2`. The default `rtr` uses that expected-information metric; `bfgs`
and `lbfgs` apply too. Each fit's uncertainty step reports `full_observed_laplace_hessian`. The
population objective is `LaplaceContinuous`.

## Running it

From the repository root, after `cargo build --release -p mantra-cli`:

```sh
D=examples/models/transform-both-sides-box-cox
target/release/mantra model check $D/model.json
target/release/mantra simulate $D/model.json $D/events.json --seed 11 --threads 1
target/release/mantra evaluate-population $D/model.json $D/events.json
target/release/mantra fit $D/model.json $D/events.json --threads 1
target/release/mantra fit $D/model.json $D/events.json --held-request $D/held-lambda.json --threads 1
```

Both fits start from the additive model, `CL = 3, V = 25, LAMBDA = 1, SIGMA_TBS = 0.5`. `fit`
estimates `LAMBDA`; `fit-additive` holds it at 1 with the analysis request
[`held-lambda.json`](held-lambda.json) (a held parameter is an analysis request, never part of the
package). Each takes about 7 to 9 s and converges in 9 iterations with a qualified uncertainty report:

| Parameter | Generating value | dTBS fit (SE) | additive fit (SE) |
|---|--:|--:|--:|
| CL (L/h) | 4.0 | 3.99 (0.27) | 4.00 (0.29) |
| V (L) | 20.0 | 19.6 (1.0) | 19.3 (1.1) |
| Ka (1/h) | 1.2 | 1.23 (0.06) | 1.23 (0.07) |
| LAMBDA | 0.3 | 0.286 (0.078) | 1 (held) |
| SIGMA_TBS | 0.2 | 0.187 (0.015) | 0.349 (0.020), in mg/L |
| Var(ETA_CL) | 0.09 | 0.106 (0.032) | 0.108 (0.035) |
| Var(ETA_V) | 0.04 | 0.052 (0.017) | 0.050 (0.016) |
| LaplaceContinuous objective | | 101.82 | 128.32 |

Freeing `LAMBDA` lowers the objective (a negative log-likelihood) by 26.5, a change of 53.0 in
`-2 ln L` for one parameter. The structural estimates barely move: on these data the residual model
matters for the residual parameters and the objective, not for CL and V.

## Predictive check

The `vpc-simulation`, `vpc`, `vpc-plot` and `vpc-figure` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit --capture-failures`), compare them with the data (`mantra vpc`, request `vpc-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figure is compared byte for byte by `check`; it is a picture of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each nominal time; each band is the 90% interval of the same percentile across the replicates, its median dashed. Every observed percentile lies inside its interval. One subject-replicate of 4,800 could not be drawn: at its prediction the Box-Cox density on the observation's scale integrates to 0.996 rather than one (the transform's support ends at zero), and an unnormalised likelihood is not sampled. Its 8 records stay in the denominator as absent values, so the figure's intervals are marked unqualified, as they should be.

![Visual predictive check of the fit](figures/vpc.svg)

## Limitations

- The truncation at `g = -1/LAMBDA` is a property of the Box-Cox TBS model, not of MANTRA. The
  likelihood scores the normal density on the transformed scale without renormalizing for the lost
  mass; the simulator refuses a record where that mass is not negligible. Designs with predictions near zero (late samples, a lag before absorption) need
  `LAMBDA` near zero or another transform.
- `docs/likelihood-library.md` ("Transform-both-sides (dTBS)", Simulation) states that simulation
  keeps a Gaussian draw around the prediction and is approximate. The binary used here draws on the
  transformed scale instead: with `LAMBDA = 0` and `SIGMA_TBS = 0.5`, 440 draws gave
  `ln(Y / C)` a mean of -0.016 and an SD of 0.52. The documentation is out of date on this point.
- No BLQ records; a left-censored record would be scored as `Phi` on the transformed scale.
- No power error on the transformed scale (see Provenance), no Student-t residual (the paper's other
  proposal; the library has a `student_t` family).

## References

- Dosne AG, Bergstrand M, Karlsson MO. A strategy for residual error modeling incorporating
  scedasticity of variance and distribution shape. J Pharmacokinet Pharmacodyn. 2016;43(2):137-151.
  [doi:10.1007/s10928-015-9460-y](https://doi.org/10.1007/s10928-015-9460-y)
