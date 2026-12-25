# Virtual patients, virtual populations and global sensitivity (QSP)

Issue #329, slice 4. This page covers `mantra qsp cohort`, `mantra qsp vpop`, `mantra qsp simulate
--vpop` and `mantra qsp sensitivity`. The protocol, the compile path and the calibration they
build on are in [`qsp.md`](qsp.md). The context-of-use report that slice 4 also named moved to
#328.

## 1. What a virtual patient is

A **virtual patient** (VP) is a point over declared mechanistic axes: the model package's own
population parameters, with each axis's value in place. It is applied to the plan as its fixed
chart coordinates (`ExecutableModelPlan::with_free_fixed_coordinates`), the route a fit's
estimates take. That call writes every place a value reaches in the compiled plan, and recompiles
the plan where values reach further (`values_reach_three_fields`), so no copy of a value is left
behind in the compiled kernel.
A test holds each VP's outputs bit for bit equal to the package simulated with the VP's values
written into the model source (`crates/mantra-qsp/tests/cohort.rs`).

The representation needs no grammar change. A VP is **never** a draw of a Gaussian random effect:
a QSP package declares none (`docs/qsp.md`), and a VP's latent vector is empty wherever the engine
asks for one. A VP keeps one identity, its candidate index, wherever it is simulated. So the same
VP is matched across every experiment of a protocol and across protocols.

## 2. The cohort: `mantra qsp cohort`

`mantra.qsp-cohort-request/v1alpha1` declares everything, and nothing is defaulted:

- **`axes`**: a population parameter of the model's fixed coordinates, its unit (which must be the
  package's), its bounds in natural units and its measure. The measure is `uniform` on a
  `natural` or `log` chart, or `log_normal` with a declared median and SD of the log. Under
  `uniform` the bounds are the box sampled. Under `log_normal` a draw outside them is
  `impossible_bounds`. A residual parameter or an unknown id is refused.
- **`constraints`**: an expression of the model's grammar that reads population parameters and
  constants only, held within declared bounds. At least one bound is required. A constraint that
  reads anything else (a state, a covariate) is refused by name.
- **`rules`**: plausibility rules on the protocol's declared outputs. Each rule reads an
  experiment's endpoint at one declared time (`at`), or the largest (`maximum_over`) or smallest
  (`minimum_over`) of its values at listed declared times. These are values at declared times,
  never a continuous extremum. A rule has at least one bound.
- **`candidates`** and **`seed`**.

Candidate `k` is drawn on its own keyed stream `(seed, k)`. So candidate `k`'s point does not
depend on how many candidates are drawn, and the ledger's bytes do not depend on the threads
(`Axis::Candidate`).

The **ledger** (`mantra.qsp-cohort-ledger/v1alpha1`, NDJSON) starts with a header line: the
request's digest, the model's semantic hash, the protocol's digest and the axes in order. Then
comes one row per candidate, every candidate whatever its status:

| Status | Meaning |
| --- | --- |
| `accepted` | simulated, every declared output finite, every equilibrated start certified, every rule held |
| `impossible_bounds` | outside an axis's bounds or a constraint (named); never simulated |
| `solver_failed` | an experiment could not be simulated |
| `output_failed` | a declared output is not a finite number |
| `equilibrium_failed` | an equilibrated start did not pass its residual test |
| `implausible` | simulated, and outside the named rules |

A simulated row also carries each rule's value and margin (the distance to its nearer bound,
negative outside) and every declared output. The report
(`mantra.qsp-cohort-report/v1alpha1`) gives the counts by status, each rule's held and refused
counts, and the ledger's SHA-256. Every later step names the ledger by that digest.

## 3. The virtual population: `mantra qsp vpop`

A **virtual population** (VPop) is a set of prevalence weights over a cohort's accepted VPs.
`mantra.qsp-vpop-request/v1alpha1` names the ledger by its digest. It declares the targets, the
regularization `lambda` and an ESS floor.

Each target reads an experiment's endpoint at one declared output time. Its statistic is linear
in the weights:

| Statistic | Per-VP term `a_i` | Target `b` | Its standard error |
| --- | --- | --- | --- |
| `mean` | `y_i` | the mean | of the mean |
| `fraction` within `[lower, upper]` | `1[y_i in band]` | the fraction | of the fraction |
| `quantile` `(p, q)` | `1[y_i <= q]` | `p` | of that fraction, on the probability scale |

A quantile target is read as the fraction at or below its value. Its uncertainty is declared on
that scale, never converted from the quantile's.

The weights minimize

    0.5 sum_t ((A w - b)_t / se_t)^2 + lambda KL(w || uniform)

over the simplex of the accepted VPs. A calibration target enters the sum. A `held_out` target is
reported under the weights and never fitted: its residual is the weighting's perturbation
validation. For `lambda > 0` the problem is strictly convex and its minimizer is interior. Its
dual lives in the targets' space: `w(r) = softmax(-A'r / lambda)` at the minimizer of
`F(r) = lambda log mean exp(-A'r / lambda) + b'r + 0.5 r'Sr`, with `S = diag(se^2)`. Newton's
method minimizes `F` with a backtracking line search. The stop test is every target's KKT residual
below `1e-10` of its standard error. The report carries the iterations, that residual and the
duality gap `P(w(r)) + F(r)`, which is zero at the solution. A test checks the primal's own
optimality condition directly, so the dual is not taken on trust: every VP's gradient
`sum_t a_ti e_t / se_t^2 + lambda log(n w_i)` must be equal (`tests/vpop.rs`).

- **Refused:**
  - `lambda = 0` (the weights are not unique);
  - an ESS floor below one;
  - a request with no calibration target;
  - a target that reads an output the cohort's protocol does not have;
  - a calibration target **no weighting reaches**: its value lies outside the range of its per-VP
    term over the accepted VPs. The refusal names that range.
- **Named:**
  - a weighting whose effective sample size `1 / sum w^2` is below the declared floor is
    `degenerate`, its weights kept;
  - a dual that did not converge is `not_converged`. Its weights are not a virtual population,
    and `qsp simulate --vpop` refuses it.

No ESS threshold is built in.

The report (`mantra.qsp-vpop/v1alpha1`) gives:

- each target's weighted and unweighted value, its residual and normalized residual, and the range
  it could reach;
- the effective sample size, the largest weight and the KL divergence to uniform;
- the candidates by status;
- every accepted VP's weight by its candidate index.

## 4. A VPop under a protocol: `mantra qsp simulate --vpop`

`qsp simulate MODEL PROTOCOL --vpop VPOP --ledger LEDGER` simulates every weighted VP under a
protocol, whose interventions may differ from the cohort's
(`mantra.qsp-vpop-simulation/v1alpha1`). The VPop must have been weighted on the same model (its
semantic hash). Each VP keeps its candidate index and weight. Its outputs under an experiment the
cohort also ran are the cohort's own.

- **Summaries** at each declared output: the weighted mean and the weighted quantiles at
  `--quantiles`. The quantile is the inverse of the weighted empirical distribution function
  (`mantra_types::quantile::weighted_inverse_cdf`, type 1 at equal weights), named in the report.
- **Paired contrasts** (`--contrast EXPERIMENT:REFERENCE`): the weighted summary of each VP's own
  difference between the two experiments, at the endpoints and times both output.
- **Derived metrics** (`--metrics`, a `mantra.derived-metric-request`): each VP's metrics under
  each experiment, through the engine's per-realisation reducer (`evaluate_subject_metrics`) with
  no latent effect. They are summarised by weight over the VPs whose metric is `ok`, and paired
  across contrasts. Every other VP's weight is named in `excluded` by its reason (`failed`, or the
  metric's status), so a summary of a conditional quantity says what it is conditional on.

A VP that fails keeps its weight: `failed_weight` is in every summary, and the summary is over the
simulated weight alone, renormalized. Every summary is of the estimand
`prevalence_weighted_virtual_population`. It is never called a posterior predictive, and never
parameter uncertainty.

**A decision search over a VPop** (#452): `mantra design MODEL EVENTS REQUEST --vpop VPOP
--ledger LEDGER` takes the VPop as the population layer of a decision request, named in its
`virtual_population` by the two digests. Each VP is applied as its fixed coordinates with no latent
effect, the same VPs in every candidate. Every criterion is reduced by weight as
$\sum_i w_i \ell(m_i) / \sum_i w_i$, and a median through `weighted_inverse_cdf`. A failed or
not-ok VP keeps its weight in the denominators. The estimand is the same
`prevalence_weighted_virtual_population`. `docs/decision-analysis.md` states the reductions, the
refusals and the evidence.

**Not built:**

- The derived metrics' `ParameterDraws`, the outer axis of a `parameter_uncertainty` request, gains
  no weights. That axis is epistemic, and a VPop is population variability.

## 5. Global sensitivity of a protocol output: `mantra qsp sensitivity`

`qsp sensitivity MODEL PROTOCOL EXPLORATION --experiment E` explores one protocol output over the
model's chart coordinates with the explorer's designs (`docs/surface-exploration.md`):

- **Its target** is either of:
  - an endpoint at one of the experiment's declared output times (`--endpoint --time`);
  - a derived metric of the experiment's scenario (`--metric --metrics`, with `--metric-time` for
    its time).
- **The evaluand** is the explorer's `supplied_quantity`, named by the target
  (`protocol_output:E/Y@t`, `derived_metric:E/m`). It is a quantity and not an objective: never
  minimized, and on no likelihood scale.
- **On a device.** `--device cuda` can take the points of an output, never of a derived metric
  ([`execution-contract.md`](execution-contract.md)).
- **The designs** are `morris` (Morris elementary effects, trajectory or radial) and
  `saltelli_sobol` (Sobol' indices). Both are over the chart box under an independent uniform
  measure. A VPop's weights or a correlated measure are not representable in an exploration
  request, and the command takes neither.
- **Each point** is the package simulated at the point's coordinates. A failed point is a typed
  failure, counted by every summary.

## 6. Evidence

`crates/mantra-qsp/tests/`:

| Test file | What it checks |
| --- | --- |
| `cohort.rs` | statuses from the point, bounds, constraints and rules; outputs equal to a source-edited package; draws independent of the cohort size; the ledger independent of the threads; refusals |
| `vpop.rs` | primal optimality; uniform weights under weak targets; a held-out target moves no weight; zero coverage refused; a degenerate weighting named |
| `vpop_simulation.rs` | matched VP ids across protocols; summaries and contrasts by hand; a monotone rise's maximum equal to its last value; threads |
| `sensitivity.rs` | each point equal to a source-edited package; the volume-invariant concentration's Morris effect at solver noise |

`crates/mantra-explore/tests/morris.rs` holds the Morris design and summary to functions with
known effects. `validation/qsp_vpop/` checks the weighting, the weighted summaries and the Morris
statistics against an independent NumPy/SciPy reference, on demand.

Slice 5 adds two research capabilities beside these, in [`qsp-sbi.md`](qsp-sbi.md):

- a cohort screened by Gaussian-process surrogates before simulation (`qsp surrogate-cohort`),
  whose ledger `qsp vpop` reads as it reads a cohort's;
- one patient's ABC-SMC posterior (`qsp abc`), which is never prevalence weights.
