# Adaptive Gauss-Hermite marginal approximation

`AdaptiveGaussHermiteContinuous { nodes_per_dimension: n }` is an alternative to the default
`LaplaceContinuous` population objective for the plain single-level subject random-effect path
(issue #252). Evidence, with figures, is in [`validation/agq/README.md`](../validation/agq/README.md).

## What it is

For subject \(i\) let \(Q_i(\eta;\theta)\) be the normalized conditional negative log density
(the Gaussian random-effect prior included), \(\hat\eta_i\) its conditional mode, and
\(H_i = \nabla^2_{\eta\eta} Q_i(\hat\eta_i)\) the exact, undamped conditional Hessian, with
\(L_i L_i^\mathsf{T} = H_i^{-1}\) and \(L_i\) the **lower Cholesky factor of \(H_i^{-1}\)**. For the
physicists' Gauss-Hermite nodes \(x_k\) and probability weights \(p_k = w_k/\sqrt\pi\) the tensor grid is

$$
\eta_{i,\mathbf k} = \hat\eta_i + \sqrt2\,L_i x_{\mathbf k},\qquad
g_{\mathbf k} = \ln p_{\mathbf k} + \lVert x_{\mathbf k}\rVert^2 - Q_i(\eta_{i,\mathbf k}),
$$

$$
-\log\widetilde L_i^{(n)} = \tfrac12\log|H_i| - \tfrac q2\log(2\pi) - \operatorname{logsumexp}_{\mathbf k}\, g_{\mathbf k}.
$$

At \(n=1\) this is the existing `LaplaceContinuous` subject term, term for term, and a one-node request
*resolves to* that path (`MarginalApproximation::resolve`), so there is one one-node implementation.

In the objective decomposition (issue #225, `docs/objective-decomposition.md`) a subject's grid
marginal is its endpoint terms and prior at the mode plus a `quadrature_correction`, the marginal
minus the conditional objective there, in place of the Laplace correction.

## Where the choice lives

| Artifact | Carries |
|---|---|
| `ModelPackage` | nothing: node count is an analysis choice, not scientific-model semantics |
| `FitConfig::marginal_approximation` / `mantra fit --agq-nodes N [--agq-grid-factor F] [--agq-anchor A]` | the request: node count, grid factor and grid anchor (default `LaplaceContinuous`, serializes to nothing; the default factor and anchor are omitted from the wire) |
| `mantra evaluate-population --agq-nodes N [--agq-grid-factor F] [--agq-anchor A]` | the same request for one evaluation at the package's values (issue #176: a tuning sweep's held-out score under a declared law), through `evaluate_population_with_approximation`; refused by name where the adaptive grid does not reach (`reject_adaptive_quadrature_scope`) |
| `RuntimePolicy::max_quadrature_points_per_subject` / `--max-quadrature-points` | a refusal guard only (default 100 000 nodes per subject); it never reduces `n` |
| `FitResult::marginal_approximation` | the declaration: objective name, nodes per dimension, grid factor and anchor (each when not the default), random-effect dimension, nodes per subject, centering rule, scale, chart, normalization, failed subjects |
| `PopulationEvaluation` | `objective_name` and the same declaration; each subject carries its grid byproducts (`quadrature`) |

`SubjectEvaluation::laplace_nll` holds the subject's term *of the declared objective* (the same convention a
`population_mixture` evaluation uses for its marginal); the one-node Laplace term at the same mode is
`quadrature.laplace_nll`. Read `objective_name` for what a number is. It is never reported under the generic label "Laplace" when
\(n>1\).

## Derivatives

The gradient and observed negative Hessian differentiate the same finite-`n` objective: the conditional mode and the Cholesky scale both move with the
parameters, so every node moves, and off-mode nodes have \(Q_\eta\neq0\). With \(S=d\hat\eta/d\theta=-H^{-1}Q_{\eta\theta}\),
\(dH = Q_{\eta\eta\theta} + Q_{\eta\eta\eta}S\), \(d\Sigma=-\Sigma\,dH\,\Sigma\) and \(dL = L\,\Phi(L^{-1}d\Sigma L^{-\mathsf T})\)
(\(\Phi\): strict lower triangle, halved diagonal), with softmax weights \(w\):

$$
\frac{\partial\,\mathrm{NLL}_i}{\partial\theta_c} = \tfrac12\operatorname{tr}(\Sigma\,dH_c)
 + \sum_k w_k\big[Q_{\theta_c}(\eta_k) + Q_\eta(\eta_k)\cdot(S_c + dL_c\,x_k\sqrt2)\big].
$$

The Hessian adds the second Cholesky differential, the mode's second derivative, the nodes' second-order blocks and the log-sum-exp covariance
\(-\operatorname{Cov}_w(\partial F)\). Everything is built from derivative jets the exact Laplace closure already uses (third and fourth order of the joint
`[fixed_log; residual_log; eta]` objective, including `generic_ode`); no new derivative order. Implementation:
`mantra-information/src/agq_closure.rs`; the shared second-order mode quantities are `mode_second_order` in
`population_conditional_nll_closure.rs` (the exact Laplace Hessian calls the same function).

The gradient reads only \(Q\), \(Q_\eta\) and \(Q_\theta\) at an off-mode node, so a gradient-only call (the BFGS family, line searches, the explore gradient field, a
fitted-weight `population_mixture` gradient) evaluates the engine's first-order joint pass there (`conditional_nll_joint_gradient`: the kernels' own first-order
sensitivities, the same record chain `conditional_nll_joint_gradient_hessian` uses, `iov_lumped` masking included) instead of the second-order block, and
a gradient-only mixture call skips the class Hessians and the Louis term. The curvature (`rtr`, the observed-Hessian reports) needs the second-order blocks and is unchanged. The
gradient is the same to round-off for closed-form kernels and to the solver tolerance for `generic_ode`
(`crates/mantra-information/tests/agq_first_order_nodes.rs`); the measured saving is 11-52% of the gradient time (`validation/agq/README.md`, "First-order node blocks").

Nodes are streamed (lazy lexicographic indices, an online log-sum-exp whose payload is the per-node total derivative), subjects are reduced in canonical
order, and the node order is fixed, so results are bitwise identical across thread counts and memory does not grow with \(n^q\).

## Which consumers accept it

An optimizer, fit or report either consumes the selected objective consistently or rejects it by name:

| Consumer | AGQ |
|---|---|
| `rtr`, `bfgs`, `lbfgs`, `rbfgs`, `natural-gradient`, `fisher`, `euclidean`, `gage`, `cma-es`, `multistart`, `ess` | supported: objective, gradient and curvature are the AGQ ones (`OptimizerSpec::marginal_approximation`); a population search ranks its candidates by the AGQ objective (issue #306) |
| `joint-simultaneous` on any plan; every optimizer of `mantra fit` on an occasion-, group-, group-chain or group- and occasion-level plan | rejected by name |
| `mantra uncertainty`, `mantra sir` | consume the fit's declared objective: `observed_agq_hessian` metric, draws and dOFV scored under the AGQ objective |
| `mantra explore` | consumes the objective its request declares (`marginal_approximation`, the `adaptive_gauss_hermite_observed_nll` evaluand and `observed_adaptive_gauss_hermite_hessian` metric); an AGQ fit result may anchor only a request that declares its node count (`validation/explore/agq.md`) |
| `mantra explore-sensitivity` | accepts an AGQ fit result and records its objective (`anchor_objective`): trajectory and derived-metric sensitivities differentiate the structural prediction and never evaluate a marginal objective |
| `mantra identifiability` | consumes the objective its request declares (`marginal_approximation`, the `adaptive_gauss_hermite_observed_hessian` operator; the directional probes slice that objective); an AGQ fit result may anchor only a request that declares its node count; `score_outer_product` and a Laplace-named operator are rejected under an adaptive declaration (`validation/agq/consumers.md`) |
| `mantra geometry` with `PopulationAgqNllObservedHessian` | consumes it: the weak-direction probes score the adaptive objective and the provenance names it; curvature/geodesics (an observed Hessian is not a metric tensor) and the Laplace STOP-gradient EBE diagnostic are rejected by name (`validation/agq/consumers.md`) |
| implicit-adjoint gradient backend, `rtr_curvature = adaptive` | rejected by name. An adjoint form of the gradient exists but replaces under 0.2% of the gradient's time (per-node blocks and the mode closure dominate), so it is not built; the lever that measurement named, first-order node blocks, is built (above). `validation/agq/README.md` has both measurements |

Unsupported scopes are explicit errors, never one-node fallbacks: occasion, group, group+occasion and nested random effects,
held-zero variances, `unidentifiable_eta_policy = shrink_to_prior_mean` (its
log-determinant is taken at a lifted, non-stationary point and the screening is piecewise in the parameters), a grid over the guard (the error reports
the requested and permitted sizes), a non-positive-definite or damped anchor Hessian, and a non-finite node (a typed `quadrature_node` subject failure carrying the
node's ordinal and coordinates, kept in the denominators).

Accepted since the first release, each held to the plain path's gates (`crates/mantra-information/tests/agq_scope_lifts.rs`: one node is the
Laplace closure, the gradient and Hessian match finite differences of the same finite-`n` objective, and the objective matches the independent reference):

- `iov_lumped`: the grid runs over the flat, masked eta vector. The grid dimension is `max_groups` plus the other etas, so the node count grows as
  `n^q` even for a subject that uses fewer occasions; the resource guard sees the real `q`.
- a `sigma` leaf outside its own likelihood (issue #97): folded onto its residual coordinate inside the engine's joint derivatives, which the grid calls at every node.
- a free `omega` cell read (issue #97): each cell is promoted to a fixed coordinate and the gradient, Hessian and mode sensitivity are folded onto the covariance chart,
  the same chain rule the Laplace closure uses (the adaptive objective is a smooth scalar of the promoted coordinates).
- `population_mixture`: quadrature goes *inside* each class marginal, `marginal_nll_i = -logsumexp_k(ln w_k - AGQ_ik)` (a weighted sum of class integrals is exactly the
  integral of the mixture density), with each class bound with its own covariance override and integrated on its own grid. The finite-mixture score/Hessian algebra is
  unchanged, since it needs only a smooth per-class term and its first two derivatives; the fitted-weight block is the same `-P_ik / w_k` algebra. The closure is
  `population_mixture_agq_nll_closure_cached`, labelled `PopulationMixtureAgqNllObservedHessian`, and all seven adaptive optimizers, the eta predictor, `uncertainty` and `sir`
  consume it (`crates/mantra-fit/tests/agq_mixture_fit.rs`). `mantra geometry` rejects that kind by name (the per-class attribution is validated only for the Laplace mixture),
  and `explore`/`identifiability` reject a mixture plan under the single-class closure by name. Per-subject grid byproducts live on each class evaluation, not on the mixture subject.
- `unidentifiable_eta_policy = strict_error`: the screening is a gate evaluated once before the mode search, so a subject with an unidentifiable random effect is a typed
  `UnidentifiableRandomEffect` failure (kept in the denominators) in the value and in the gradient alike.

## Choosing `n`

There is no automatic selection. Three tools help you decide, none is a rule:

- **The fit's own audit says when the one-node objective has failed for a subject** (issue #271). Every fit result carries a
  `conditional_hessian_audit` when a subject's conditional Hessian is nearly singular against the random-effect prior: the smallest
  eigenvalue of `L^T H L` (`Omega = L L^T`) is under `FitConfig::conditional_hessian_flag_below` (default 0.3,
  `--conditional-hessian-flag-below`). There the Laplace term overstates the subject's likelihood by about half the logarithm of that
  eigenvalue, the objective falls without bound as the Hessian goes singular, and a fit can follow it and end unconverged. The finding
  names the subject, is a boundary diagnostic (the fit's uncertainty report is unqualified for it), is printed to stderr by `mantra fit`,
  and points here. On an adaptive-quadrature fit the audited Hessian is the grid's anchor and the finding says the node count may not
  resolve the subject: three nodes per dimension followed the same subject on the data set of the issue, five converged
  (`validation/laplace_curvature/README.md`). Under the default anchor the finding also offers `--agq-anchor prior-floored`
  ("The grid anchor" below), whose grid is never wider than the prior.

- `mantra laplace-adequacy` predicts each subject's gain from more nodes without evaluating them, and with `--agq-nodes N` measures it
  beside the prediction ("Laplace adequacy" below). It is a diagnostic, not a node-count selector.
- Every `SubjectQuadrature` records `log_marginal_gain`, the grid's effective number of nodes and the posterior mass on the outermost shell.

## Laplace adequacy

`mantra laplace-adequacy MODEL EVENTS` asks, at one parameter point, how well the one-node Laplace term stands for each subject's
marginal likelihood. It fits nothing and writes one JSON report, `mantra.laplace-adequacy-report` (`schemas/laplace-adequacy-report.schema.json`),
to stdout or to `--output`. It reads and writes no run bundle, except that `--fit` reads its estimates from one.

**The point.** By default, the parameter values written in `MODEL`. `--fit FIT` reads them from a fit instead, as `mantra simulate --fit`
does: a fit result (`estimates.json`) or a fit's run bundle, verified, refused when the bundle was fitted from a package other than
`MODEL`. The report records which (`fitted_estimates`: the digest, the bundle and the fit's objective). The questions below are about
`LaplaceContinuous`, so the point to ask them at is a `LaplaceContinuous` fit's estimate: there Laplace's observed Hessian is the one its
standard errors come from. At an adaptive-quadrature fit's estimate the report still computes; what it says there is whether the fit's
node count resolves the integral.

**The scope.** A single-level plan: random effects per subject, no occasion or group level, no mixture, no held-zero variance. Other plans
are refused by name. A subject that fails to evaluate is listed under `failures` and counted in the totals, never dropped.

**Per subject** (`subjects`):

| field | what it is |
| --- | --- |
| `eta_hat`, `converged`, `laplace_nll` | the conditional mode, whether its search converged, and the subject's Laplace term there |
| `kurtosis_term`, `skewness_trace_term`, `skewness_full_term` | the three parts of the first-order Tierney-Kass-Kadane / Shun-McCullagh correction, from the exact third and fourth derivatives at the mode in the Hessian-whitened chart (with the raw contractions beside them) |
| `predicted_log_marginal_gain` | their sum, $\delta$: the predicted $\ln(L_\text{marginal}/L_\text{Laplace})$ |
| `corrected_laplace_nll` | $\text{laplace\_nll}-\delta$, the subject's term of `LaplaceSecondOrderCorrectedContinuous` |
| `measured_log_marginal_gain` | with `--agq-nodes N`: $\ln(L_N/L_1)$ from the adaptive grid, beside the prediction |
| `smallest_prior_whitened_eigenvalue` | the smallest eigenvalue of $L^\mathsf T H L$, the same number a fit's `conditional_hessian_audit` reads; as it goes to zero the expansion is no longer a correction of anything |

`totals` sums the evaluated subjects (the Laplace objective, the predicted gain, the corrected objective) and, with `--agq-nodes N`, the
grid's own objective and measured gain over the subjects it evaluated. The report's `expansion`, `chart`, `interpretation` and
`non_claims` fields state the same contract in words.

**What it is not.** The expansion is first order: it underestimates the gain and can get a subject's sign wrong as the conditional
posterior departs from a Gaussian (`validation/agq/README.md`, "Laplace adequacy from the geometry of the conditional posterior").
`LaplaceSecondOrderCorrectedContinuous` is **value-only** (its exact gradient needs fifth-order derivatives) and no fit accepts it. The
report bounds nothing and selects no node count.

### The information section

With `--agq-nodes N --information` (issue #53) the report also has an `information` field: the observed Hessian of `LaplaceContinuous`
against that of the $N$-node grid, at the same point and records, over the same chart coordinates. It answers a different question from
the rows above: not how far Laplace's value is from the integral, but how far its **information**, and so its standard errors, is.
Without the flag the report has no such field.

With $R$ the grid's Hessian and $H$ Laplace's, the `relative_eigenvalues` are those of $R^{-1}H$: the factor by which the approximation
multiplies the information along each direction, in any units of the coordinates. One is agreement; above one the approximation claims
information the integral does not have. The section names the direction furthest from one, each coordinate's standard error on both sides,
and the direction the grid has least information on with the angle to Laplace's own. Each matrix's inertia is read with no ridge, at the
`1e-10` null cutoff.

The grid is a reference only where it has converged, so it is compared with a grid of $2N$ nodes first (so $N\le 50$, and the second grid is
the cost: $(2N)^q$ points a subject). `outcome` is the first of these that holds:

| outcome | meaning | ratios reported |
| --- | --- | --- |
| `incomplete` | a subject failed, or its mode search stopped short, under one of the three rules; named, never left out | no |
| `reference_not_positive_definite` | the grid's Hessian has a negative or null direction: no metric to compare in | no |
| `reference_unresolved` | doubling the nodes changes the grid's information by more than 1% in some direction: ask for more nodes | no |
| `laplace_not_positive_definite` | Laplace's Hessian has a negative or null direction where the grid's has none | yes, no standard errors |
| `compared` | both are positive definite and the grid is resolved | yes |

Read it at a fitted point (`--fit`). An observed Hessian is often indefinite away from an optimum (the basic fixture's is, at its starting
values and at the simulation truth alike), and the outcome there is `reference_not_positive_definite`.

Both matrices are **observed** information at these records and this point. Neither is an expected information, and no outcome qualifies a
fit or its uncertainty.

[`validation/laplace_information`](../validation/laplace_information/README.md) is the study behind the section: 100 data sets in each of
eleven regimes, against an exact oracle that shares no algorithm with production. Laplace's observed information at a fit is within 10% with
rich sampling, two endpoints and occasion effects. It is not with two or fewer records a subject, or with 30% or more of records below the
limit, where one data set in ten is off by a factor of about 2.4. The section reproduces the oracle's relative eigenvalues to within `1e-3`
at the first fit of each single-level cell where it could compare.

## The grid factor

The grid is \(\eta_k=\hat\eta+\sqrt2\,A x_k\) with \(AA^\mathsf T=H^{-1}\), and two factors satisfy that: the default, the **lower Cholesky factor of \(H^{-1}\)**
(`lower_cholesky_of_inverse`, lower triangular), and **FeRx's** \(A=L_H^{-\mathsf T}\) with \(H=L_HL_H^\mathsf T\) (`inverse_transpose_cholesky`, upper triangular). A tensor
Gauss-Hermite grid is not rotation-invariant, so they are different finite-\(n\) objectives that coincide at \(n=1\) (a one-node request is Laplace whatever the factor and drops it)
and in the limit. Select the second with `mantra fit --agq-nodes N --agq-grid-factor inverse-transpose-cholesky`, or `grid_factor` in the `marginal_approximation` of a
fit, explore or identifiability request; it is carried in the declaration, the information kind, the report labels and the cache key, and an AGQ fit anchors a request only
when the request declares the same node count *and* factor.

- With the option MANTRA reproduces FeRx's own `n_agq` values to 1e-6 nats or better on the closed-form kernels (1.4e-5 on the ODE kernel, its solver tolerance), where the default differs by up to
  0.47 (`validation/agq/grid_factor.md`, "With the option, MANTRA reproduces FeRx").
- Both factors depend on the order of the random effects. Compare objective values, likelihood-ratio statistics and differences of objective values only at the same
  \((n,\text{grid factor},\text{eta order})\); a statistic built from one factor's value at one \(n\) and another's at another is not a likelihood ratio of anything. Report \(n\) and the factor with
  every number. No likelihood-ratio calibration was run for either factor.
- The default is unchanged. The benchmark that decides whether the other factor deserves to be the default (paired accuracy against the true integral, paired two-effect calibration, a rule fixed
  before the data) is `validation/agq/grid_factor.md`; it also prices what a different default would cost.

## The grid anchor

Issue #403. The grid factor is taken of a matrix, the **anchor**. The default (`conditional_hessian`) is the conditional Hessian $H$ itself.
Near a fold of the conditional objective, $H$ is nearly singular against the prior: in the prior-whitened chart
$W=I+L^\mathsf T A L$ ($\Omega=LL^\mathsf T$, $A$ the observation term's Hessian) an eigenvalue far below one. The
Hessian-scaled grid is then many prior SDs wide along that direction, its outer nodes land where the prior has no mass, and the
term misses the integral by nats at a practical $n$. The objective also inherits the fold's steepness: a fit can be pulled into it
and stall.

`prior_floored` (`mantra fit --agq-nodes N --agq-anchor prior-floored`, or `"anchor": "prior_floored"` in a `marginal_approximation`)
anchors the grid on $W_f=V\max(\Lambda,1)V^\mathsf T$, where $W=V\Lambda V^\mathsf T$: every whitened eigenvalue below one is
raised to one, the prior's own. The grid is centred at the same mode, never wider than the prior along any direction, and the
normalization carries $\tfrac12\ln|H_f|$ in place of $\tfrac12\ln|H|$. It is a declared, separate finite-$n$ objective:

- **It is the default grid, bit for bit, wherever no whitened eigenvalue is below one** (every subject whose observation term is convex
  at its mode: $A\succeq0$ gives $\Lambda\ge1$). It differs only where the #271 audit's eigenvalue is below one, and
  $\max(\lambda,1)$ does not depend on the chart.
- **Its derivatives are exact.** The floor's first and second differentials follow the eigenvector rotation (the Daleckii-Krein
  formulas, with the divided differences of $\max(\cdot,1)$ in closed form), so the closure's gradient and observed Hessian are those of
  the floored objective (`crates/mantra-information/tests/agq_prior_floored.rs`). The objective is continuous where an eigenvalue
  crosses one, with a jump in its derivative of order $(\lambda-1)^{n-1}$.
- A one-node request under this anchor is not `LaplaceContinuous` (its log-determinant is $H_f$'s), so it is kept as a one-node grid
  and named as one.
- It is carried in the declaration (`anchor`, and the scale's description names $H_f$), the information kind and the report labels
  (`_prior_floored`), and a tuning sweep's held-out scoring. Compare values only at the same $(n,\text{factor},\text{anchor})$.

Evidence, on the shared-chain FEV1/PRO model at the point a three-node default fit of `examples/models/hmm-fev1-pro-bivariate` stalled
(the transition logit's variance collapsed to $5.5\times10^{-10}$ and subject s17's mode next to a fold, smallest whitened eigenvalue
0.022):

| nodes per dimension | `conditional_hessian`: s17 term | error | `prior_floored`: s17 term | error |
|---:|---:|---:|---:|---:|
| 1 | -21.145 (`LaplaceContinuous`) | -2.96 | -19.2277 | -1.05 |
| 3 | -20.710 | -2.53 | -18.8130 | -0.63 |
| 5 | -20.491 | -2.31 | -18.5945 | -0.41 |
| 9 | -20.219 | -2.04 | -18.3543 | -0.17 |
| 21 | -19.812 | -1.63 | -18.1825 | -0.0001 |
| 31 | -19.621 | -1.44 | -18.1824 | reference |

The error is against the floored rule at 31 nodes per dimension, where it has converged (21 and 31 agree to $1.3\times10^{-4}$).

The default anchor is still 1.6 nats off at 21 nodes per dimension. At that point the default objective's one-sided differences
along a fixed effect (s17 alone) are $+1057$ and $-1380$ at a step of $10^{-5}$, a near-cusp, where the floored objective's are
$23.8$ and $21.9$ about its slope of $22.9$.
Subject s15, whose smallest eigenvalue is $1-6\times10^{-11}$ (along the collapsed variance), moves by $4\times10^{-15}$;
the 38 others are bit-identical. Refit from the same start with `--agq-nodes 3 --agq-anchor prior-floored`, the example
converges in 41 iterations (final gradient norm $4.4\times10^{-4}$, objective $-599.0097$), where the default anchor stopped
at its 150-iteration budget with a gradient norm near 100. The audit still names s17 (smallest prior-whitened eigenvalue
0.218): the floor bounds the grid's width, not the subject's information, and the marginal's resolution there is read
from the node table above.

The default is unchanged.

## Cost

\(n^q\) node evaluations per subject per objective. In the validation baseline an \(n=5\) fit costs about 2.4 times the Laplace fit and \(n=9\) about 5 times
at the same iteration count; the gradient costs about 1.2 times the value on a closed-form kernel and about 2.4 times on `generic_ode` (with first-order node blocks; the observed Hessian about 2.2 and 3.4 times). A higher node count is not a
free improvement: in the weak/sparse simulation it removes most of the random-effect-variance bias and raises Wald coverage but does not reduce the RMSE, and
in near-Gaussian data it changes nothing.

Parallelism is over subjects and the results are bitwise identical at every thread count. At 8 threads (24 subjects, `q = 2`) the gradient reaches 78% efficiency at `n = 3`, 82% at
`n = 5`, 86% at `n = 9` and 88% at `n = 15`, and 88-89% with 96 subjects; complete `rtr` fits reach 74%, 80% and 83% at `n = 3, 5, 9`. Those were 50%, 58%, 68% and 78% (fits 49%, 58%,
71%) while every call built its own thread pool; a thread request is now a region its caller keeps (issue #17). One task per subject is not what limits the rest: the best assignment of
whole subjects to 8 threads reaches 95-100% on these cells (`validation/agq/efficiency.md`).

## R and other bindings

The R package runs the CLI's own commands in process (issue #43). So `mantra_fit(..., agq_nodes =, agq_grid_factor =, agq_anchor =, max_quadrature_points =)`,
`mantra_laplace_adequacy`, `mantra_explore`, `mantra_uncertainty` and `mantra_sir` take the same flags, and inherit the consumption and rejections
above (`validation/r_cli_parity/README.md`).
