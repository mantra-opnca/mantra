# Time-invariant declared covariates, issue #60 Stage 1

A worked, simulate-and-fit example of a declared time-invariant per-subject covariate — the
"declared once" case the `AGENTS.md` per-subject-value invariant calls for, as distinct from a
declared event series (issue #52, time-varying), against which it is validated exactly like
`validation/parameter_holding/README.md` validates a held parameter: parameter recovery through
the default `Rtr` optimizer, with an independently-reduced naive model as the control.

## The model

`generate_fixture.py` simulates a 60-subject population from `truth.model.json`: a one-compartment
IV model with the standard allometric clearance scaling

$$CL_i = CL_{pop} \cdot (WT_i / 70)^{\theta_{allo}} \cdot e^{\eta_{CL,i}}, \quad \theta_{allo} = 0.75$$

Each subject's `WT` is drawn once (lognormal around 70 kg, `SD` ≈ 30% on the natural scale — a
genuine spread, not a near-constant column) and declared in the event document's `covariates`
header (`{"id": "WT", "value": {"type": "numeric", "unit": "kg", ...}, "missingness":
{"policy": "forbidden"}}`), supplied as exactly one `covariate_value` record per subject — never a
per-row column read, and never a series (which would instead declare it able to change). The
individual-parameter expression reads it directly: `{"op": "covariate", "id": "WT"}`, divided by
the reference weight and raised to `THETA_ALLO`, multiplying `CL`.

## Comparison: covariate model vs. an independently-reduced naive model

Both `initial_covariate.model.json` (reads `covariate("WT")`, same shape as `truth.model.json`)
and `initial_naive.model.json` (the covariate term dropped from `CL_i` entirely —
`CL_i = CL_pop * exp(eta_CL)`, no `THETA_ALLO` parameter at all) start from the same perturbed
point and fit the *same* simulated data (`mantra fit ... --optimizer rtr`, <!-- iterations:start -->
both converged in 11
iterations
<!-- iterations:end -->).

<!-- comparison:start -->
| Quantity | truth | covariate model (`fit_covariate.json`) | naive model (`fit_naive.json`) |
|---|---:|---:|---:|
| objective (final NLL) | — | **5.540159** | 12.424894 |
| `CL` | 4.0 | 4.105133 | 4.106177 |
| `V` | 20.0 | 20.060402 | 20.061043 |
| `THETA_ALLO` | 0.75 | **0.620963** (95% CI [0.293, 0.959], see below) | *(not a parameter)* |
| `SIGMA_ADD` | 0.05 | 0.041996 | 0.041930 |
| `SIGMA_PROP` | 0.1 | 0.099297 | 0.099336 |
| ω(ETA_CL) | 0.09 | **0.092502** | 0.116796 |
<!-- comparison:end -->

<!-- comparison-prose:start -->
The covariate model recovers `THETA_ALLO` to within its own sampling uncertainty (point estimate
17% below the generative truth at this one 60-subject realization, but the 95% CI comfortably
contains 0.75) and leaves ω(ETA_CL) close to truth (`+2.8%`). The naive model — having nowhere to
put the weight-driven part of each subject's true clearance once the covariate term is gone —
absorbs it into `ETA_CL`'s estimated variance instead: `ω(ETA_CL)` is inflated **+30%** relative to
truth, and the final objective is more than **twice** the covariate model's (12.42 vs. 5.54) on the
identical data.
<!-- comparison-prose:end --> `CL`/`V`/residual-error estimates stay similar between the two fits because neither
of those is where the covariate's information was going. This is exactly `validation/
parameter_holding/README.md`'s "independently reduced model" oracle logic, applied to a covariate
term instead of a held parameter: dropping a structural term from the grammar is a different,
strictly worse-fitting model whenever the dropped term explained real between-subject variation,
which is the measurable evidence that the covariate leaf is doing real work, not merely round-
tripping through the grammar and data layers unused.

## Uncertainty: `THETA_ALLO`'s standard error is genuinely estimated, not omitted

`mantra fit ... --uncertainty-draws 200` on the covariate model
(`fit_covariate.json`, generated with uncertainty enabled — see "Reproducing" below) produces a
full `ParameterUncertaintyReport`. `THETA_ALLO`
declares `domain: real` (`chart: identity_euclidean`), so its relative-standard-error percentage is
correctly reported as `null`/`omitted_for_non_ratio_coupled_or_undefined_quantity` (a percent RSE
is only meaningful on a ratio scale) — but its coordinate standard deviation is a real number
<!-- uncertainty:start -->
(`0.1579`) derived exactly like every other parameter's, giving the 95% CI `[0.293, 0.959]` quoted
above.
<!-- uncertainty:end -->

## What this does and does not cover

This is Stage 1 of issue #60: a **time-invariant** covariate, declared once per subject. Time-
varying (series-backed) covariates and a declared-imputation time×value interpolation are Stages 2
and 3 (`docs/data-binding.md`, `docs/model-ir.md`), validated in `validation/covariates_time_
varying/`. A categorical covariate (e.g. sex-coded) is now also directly readable by an
individual-parameter expression via `categorical_select`/`categorical_condition` (issue #187 Stage
3, issue #219) — and, as of issue #187's remaining item, inside a `generic_ode` component's
`derivatives` or a likelihood expression too — validated in `validation/categorical_covariates/`,
not this directory.

## Reproducing

```sh
python3 validation/covariates/generate_fixture.py .
cargo build --release -p mantra-cli
./target/release/mantra fit validation/covariates/fixtures/initial_covariate.model.json \
    validation/covariates/fixtures/population.events.json --max-iterations 200 \
    --uncertainty-draws 200 --output validation/covariates/reports/fit_covariate.json
./target/release/mantra fit validation/covariates/fixtures/initial_naive.model.json \
    validation/covariates/fixtures/population.events.json --max-iterations 200 \
    --no-uncertainty --output validation/covariates/reports/fit_naive.json
```

Not wired into `just validation` (on-demand only), matching `validation/parameter_holding/`'s own
precedent for a recently-landed capability.
