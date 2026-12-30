# Shortest-distance residuals and their likelihood (issue #501)

How near a record is to the whole predicted curve, in time and response together, and what a
likelihood of that distance recovers. The analyses and their limits are described in
[`docs/geometric-residuals.md`](../../docs/geometric-residuals.md). This is research: no default
changes, and nothing here claims the method is better than a conventional residual error.

- [`protocol.json`](protocol.json) fixes the study's curves, designs, scales, seeds, replicates and
  criteria before the full run.
- `geometric_oracle.py` is the independent law: closed-form curves as fine polylines, the exact
  nearest point of every piece, and a plain sum for the normalizer. It shares nothing with the engine.

## Checks on every commit

`just geometric-residuals` holds `mantra` to that oracle. Three wrong laws run beside it, and each
must put the optimum somewhere else.

<!-- law:start -->
<!-- law:end -->

The optimum is read from records on the absorption limb. Spread over the whole profile, leaving out
the normalizer moved `Ka` by only 0.6%, too little to tell the two laws apart.

## What the dispersion is confused with

The expected information of one curve, with no data drawn. A correlation is between the estimates of
`s` and one other quantity, everything else known. A ratio is how much wider the standard error of `s`
becomes when those quantities are estimated too.

<!-- confounding:start -->
<!-- confounding:end -->

In the study's population fits, the median correlation of the estimated `s` with each other estimate:

<!-- variances:start -->
<!-- variances:end -->

## What the declared numbers decide

The data's law keeps the study's scales and interval. The fit declares something else, and the table is
where its expected likelihood is then least.

<!-- sensitivity:start -->
<!-- sensitivity:end -->

## The study

Every dataset is drawn from closed forms by the script, never by the engine, and every analysis of a
cell reads the same dataset.

<!-- provenance:start -->
<!-- provenance:end -->

<!-- criteria:start -->
<!-- criteria:end -->

<!-- figure:start -->
<!-- figure:end -->

A law with no mark had no converged fit there. The lag moves `Ka` under every law, because no analysis
estimates one.

### Population fits, rich design

Bias is the mean log error of the converged fits, RMSE its root mean square. The likelihood is fitted
twice: as `LaplaceContinuous`, which the criteria read, and on fewer datasets by adaptive quadrature
(three nodes a random effect, the prior-floored grid). Where a subject's nearest point is about to jump
from one limb of the curve to the other, its conditional Hessian is nearly singular and the Laplace
term falls without a matching gain in likelihood; quadrature has no such term.

<!-- population:start -->
<!-- population:end -->

### Population fits, sparse design

<!-- population-sparse:start -->
<!-- population-sparse:end -->

### One curve, rich design

<!-- curve:start -->
<!-- curve:end -->

### One curve, sparse design

<!-- curve-sparse:start -->
<!-- curve-sparse:end -->

### Held-out scores

The geometric law's gain in held-out log density per record, in nats, every population model scored by
the same quadrature. Above zero it predicts new
subjects better than the other law. The minimum-distance curve has no density and is not here.

<!-- scores:start -->
<!-- scores:end -->

### Failures

<!-- failures:start -->
<!-- failures:end -->

## What it costs

<!-- cost:start -->
<!-- cost:end -->
