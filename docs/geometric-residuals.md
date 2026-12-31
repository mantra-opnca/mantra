# Shortest-distance residuals

Issue #501 (research). An observation is usually compared with the prediction at its own
time. Where a curve is steep, a small error in the time looks like a large error in the response.
This page describes the alternative: measure how far the point `(t, y)` lies from the whole
predicted curve, along the shortest line to it.

**Maturity: research.** Nothing here is a default, and no claim is made that it is better than an
ordinary residual error. The evidence, with the cases where it does worse, is
`validation/geometric_residuals/README.md`.

There are three separate things, and each has its own name:

| Name | What it is | Where |
|:---|:---|:---|
| residual table | Each record's nearest point, vector and distance. A description of a curve somebody else chose. | `mantra geometric-residuals` |
| `MinimumDistanceLoss` | The sum of squared distances, and the curve that makes it least. A loss, never a likelihood. | the same command, with `minimum_distance_fit` |
| `geometric_distance` | A normalized law of the response given its time. A likelihood of the grammar. | `mantra fit`, `simulate`, `evaluate-population` |

## The distance

For a declared time scale `T`, response scale `S` and interval `[a, b]`,

$$
d(t, y)^2 = \min_{a \le u \le b} \left(\frac{t - u}{T}\right)^2 + \left(\frac{y - f(u)}{S}\right)^2 .
$$

- `T` and `S` say what one unit of distance is along each axis. They are declared with units, never
  estimated and never defaulted: `d` has no meaning without them, and another choice is another
  analysis. As `T` goes to zero the distance becomes the ordinary vertical residual over `S`.
- The nearest point `u*` is a place on the curve. **It is never a corrected sampling time**, and
  nothing reads it as one.
- The minimum is over the whole interval, not the nearest dip a local search happens to find.
- Two points of the curve can be equally near. The record is then a `tie`: its distance is given and
  no direction is.
- At an end of the interval the line to the curve need not be perpendicular; the status names the end.

The interval is one smooth stretch of the curve. A dose, an infusion's end, a reset or an occasion
that starts inside it is refused by name, because a nearest point could sit on the far side of a
jump. So are models whose curve changes at times the model computes, process noise, spatial fields,
occasion-level effects and censored records.

## The residual table

```sh
mantra geometric-residuals model.json events.json request.json [--fit fit.json] --output report.json
```

```json
{
  "schema_version": "mantra.geometric-residual-request/v1alpha1",
  "endpoint": "DV",
  "geometry": {
    "kind": "declared",
    "time_scale": {"value": 0.25, "unit": {"symbol": "h"}},
    "response_scale": {"value": 0.5, "unit": {"symbol": "mg/L"}},
    "interval": {"start": 0, "end": 24, "unit": {"symbol": "h"}},
    "dispersion": 1.0
  },
  "random_effects": "conditional_mode"
}
```

- `geometry: {"kind": "model"}` takes the numbers from an endpoint that declares
  `geometric_distance`. Any other endpoint declares them here. Its likelihood may be one of the
  normal kinds or a `custom` one that is not discrete; a distribution whose prediction is a rate or a
  logit has no distance to a response and is refused.
- `random_effects` is `zero` or `conditional_mode`. A mode is each subject's own under the model's own
  likelihood. A subject whose search stops short is a failure, and is not measured at another point.
  An observation so far off that its squared distance overflows is a failure of that record.
- Units are compared by dimension and scale. No conversion is inserted.
- With a `dispersion` each record also gets its negative log density, conditional mean and SD,
  cumulative probability and normal score under the normalized law below.

Missing and excluded records are counted and never measured. A failed subject stays in
`counts.observed` and is listed under `failures`, and the loss is then absent rather than summed over
fewer records.

## The minimum-distance curve

```json
"minimum_distance_fit": {"estimate": ["CL", "V", "Ka"], "max_iterations": 50, "gradient_tolerance": 1e-7}
```

The structural parameters listed move until the sum of squared distances is least; the rest keep the
package's values. The nearest points are found again at every step. By the envelope identity the
gradient needs only the curve's sensitivity at the nearest point, whichever way that point moves.

It is a fit of one deterministic curve per subject at random effects of zero. It gives no standard
error, likelihood ratio, AIC or BIC, and `random_effects: conditional_mode` beside it is refused: a
sum of squares has no scale a random effect's prior could be weighed against. Every reader of a
marginal fit refuses the report.

## The likelihood

```json
"likelihood": {
  "kind": "geometric_distance",
  "time_scale": {"value": 0.25, "unit": {"symbol": "h"}},
  "response_scale": {"value": 0.5, "unit": {"symbol": "mg/L"}},
  "interval": {"start": 0, "end": 24, "unit": {"symbol": "h"}},
  "dispersion": "S_DIST"
}
```

$$
p(y \mid t) = \frac{\exp\left(-d(t, y)^2 / (2 s^2)\right)}{Z(t)}, \qquad
Z(t) = \int_{-\infty}^{\infty} \exp\left(-\frac{d(t, v)^2}{2 s^2}\right) dv .
$$

- Sampling times are fixed by design, so `Z` integrates over the response alone. It depends on the
  curve and so on every parameter: **leaving it out changes the estimate**.
- On a straight line `a + b t` the law is normal with mean `a + b t` and variance
  `s^2 (S^2 + b^2 T^2)`: the residual SD grows where the curve is steep. On a bent curve it is not
  normal, and its mean is not the prediction. Two curves with the same value and slope at `t` and
  different curvature have different laws.
- The law is conditional on the time, and that is a choice. It makes a very steep curve unlikely in
  itself, because its response is spread widely: on a line, by a factor `1 / sqrt(1 + (bT/S)^2)`.
  Pihajoki (2017, section 3.3.1) derives the factor and argues against it for two variables of equal
  standing. Here the times are the design's and only the response is random, so it belongs.
- The support is every real response. A negative response has positive probability, as it has under
  an additive normal error.
- `s` has no unit. It scales with `T` and `S`, so only two of the three are free; `T` and `S` are
  declared and `s` is estimated.

**How it is computed.** The curve is predicted at 97 knots in the same solve as the records and
interpolated by piecewise polynomials, whose own error is measured and refused when it is too large.
The nearest point is found by branch and bound, and `Z` by quadrature split where the nearest point
switches from one part of the curve to another. Those edges move with the parameters and carry their
derivatives, so `LaplaceContinuous` has exact derivatives to fourth order. Where the nearest point runs
fast along the curve, as it does where such a switch is about to appear, the integral is taken over the
nearest point's time instead: the value was right either way, its derivatives only this way. At an exact
tie the density
is defined and its derivative is not, and a derivative there is refused by name.

**A fit on a steep curve may not converge.** The log density has a ridge wherever a response is as near to two
parts of the curve, and just beside a ridge its second derivative in the random effects is large and of
the wrong sign. A subject whose conditional mode comes to rest there has a nearly singular conditional
Hessian, and the `LaplaceContinuous` objective then falls without a matching gain in likelihood: a fit
can follow that one subject and stop unconverged, though its estimates look reasonable. The
conditional-Hessian audit names the subject. A normal law fitted to a steep limb can do the same, less
often. Adaptive quadrature on the prior-floored grid has no such term, and is the check on a fit the
audit names:

```sh
mantra fit model.json events.json --optimizer lbfgs --agq-nodes 3 --agq-anchor prior-floored
```

It costs several times as much and is not a cure: in the recorded study it met its convergence test on
steep curves no more often than `LaplaceContinuous` did. Read an unconverged fit there as unconverged,
whichever objective it came from.

A subject's mode is searched to a gradient of `1e-8` under this law, whatever the runtime policy's
looser default: the Laplace term moves with the mode by the law's third derivatives, and at `1e-5` the
objective was too rough for a line search to finish on. `lbfgs` and `bfgs` are also about ten times
faster than the default `rtr` here, whose metric for this law is a Monte Carlo one.

**What reads it.** Fitting, evaluation, simulation and the residual table. A record is scored with
its subject's whole curve, so whatever needs one variance or one weight per record refuses it by name:
the first-order Gaussian laws, CWRES-type residuals, conditional weights. Expected information is a
Monte Carlo score outer product. A command that builds its own events (designs, averaging, trials)
refuses the model, because its events carry no knots.

## What it does not separate

The dispersion `s` is one number for error in both directions, measured in the scales you declared.
[`validation/geometric_residuals/`](../validation/geometric_residuals/README.md) computes the expected
information of one curve and shows what that number can stand in for:

- **The time scale `T`.** A wider `T` and a smaller `s` give nearly the same law: with only the two
  unknown their estimates correlate at -0.5 to -0.7. That is why `T` is declared and never estimated.
- **A lag.** Little with slow absorption, about -0.3 with fast.
- **`Ka`, `CL` and `V`.** Almost nothing: estimating all three widens the standard error of `s` by
  under 2%.

The declaration itself carries information, and most where absorption is fast:

- With `Ka` at 5 per hour, declaring `T` at twice the scale the data came from moves the best-fitting
  `Ka` up by a third and `s` down by a quarter. With `Ka` at 1.2 the same mistake moves `Ka` by 1%.
- Starting the interval at the first record, and not at the dose, halves that fast `Ka`. Extending it
  past the last record changes nothing. Declare the interval from the dose.

Do not read an estimated `s` as a measured timing error.

## Credits

Orthogonal distance regression and its use for pharmacokinetic curves are older than this page. The
credits, with what was checked in the text and what was not, are under `minimum-distance-curve` and
`geometric-distance` in `docs/references/methods.json`.
