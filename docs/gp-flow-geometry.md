# A shared uncertain correction of a mechanistic ODE (issue #337)

Research, library only: `mantra_fit::variational::global_field`. No command runs it, no reader of a fit
takes its result, and it is no production estimator. The study is
[`validation/gp_flow_geometry/`](../validation/gp_flow_geometry/README.md), which has the go/no-go.

## The model

One low-dimensional correction $r(s)$ of the dynamics is shared by the population, for example the log of an
elimination rate as a function of a scaled concentration:

$$
\dot A_i = \text{input} - k_{ref}\, e^{\eta_i + r(s_i)} A_i, \qquad r(s) = \varphi(s)^\top w, \qquad w \sim N(0, I_M).
$$

The dynamics are **deterministic given $w$ and $\eta_i$**. One draw of $w$ is one function: it is held fixed
through every solve, over every subject, and there is no process noise.

For a finite-feature Gaussian process with kernel $k$, inducing points $z_l$, $K = LL^\top$ and an anchor
$s_0$, $\varphi(s) = L^{-1}(k(Z, s) - k(Z, s_0))$. The package carries the coefficients $a = L^{-\top} w$ as
fixed parameters on the real domain and its expression is $\sum_l a_l (k(z_l, s) - k(z_l, s_0))$; the library
maps $w \leftrightarrow a$ by triangular solves. So the plan, its solver and its derivatives are the ones every
other model has.

- **The anchor** makes $r(s_0) = 0$ in every draw. Without it a constant in $r$ and $\ln k_{ref}$ are one
  direction.
- **What the finite features leave out.** The full process has a further conditional variance,
  `omitted_variance`, zero at the inducing points. It is reported, never sampled.
- **A kernel matrix without a usable factor is refused**, by the pair of inducing points that are too close
  where that is the cause. No jitter is added: a jittered kernel is another prior.
- **Units.** $s$ is dimensionless, scaled by a reference concentration that moves with the units, so the prior is
  the same process in any units. Writing the same kernel formula on a transformed axis is a different prior.

Coefficients of any other function in the package (a spline's, a network's weights) can be given independent
Gaussian priors (`FieldPrior::Independent`). That is a model of its own, never called a Gaussian process.

## The bound

$$
\mathcal F = \sum_i E_q[-\ln p(y_i \mid w, \xi_i)] + KL(q(w) \| N(0, I)) + \sum_i E_{q(w)} KL(q_i(\xi_i \mid w) \| N(0, I)),
$$

$q(w) = N(m, S)$, $q_i(\xi_i \mid w) = N(b_i + C_i (w - m),\, T_i)$, $\eta_i = B \xi_i$. The field's divergence is paid
once. $C_i$ carries the posterior dependence of each subject's effects on the shared field;
`structured: false` holds it at zero, the mean-field ablation.

| Name | What it is |
| --- | --- |
| `FiniteFeatureGpOdeELBO` | the bound (negated, so lower is better) of the finite-feature model's evidence |
| `GaussianCoefficientOdeELBO` | the same with independent Gaussian coefficients |
| `structured_gaussian_vi`, `mean_field_gaussian_vi` | the estimators |
| `GlobalFieldImportanceEvidence` | a nested importance estimate of the evidence at a fit's last point |

The conventional parameters $\psi$ (fixed effects, residual scales, Omega) are point estimates: BFGS on
$\min_q \mathcal F(\psi, q)$. Every interval is conditional on them and on the kernel's fixed numbers. The bound
is never a marginal likelihood and is never ranked against one.

**Draws.** The noise is fixed, antithetic and matched so that over the field's and each subject's coordinates
together the second moment is the identity, which makes the bound exact for a model linear in $(w, \xi)$. The
field's part is one stream of the population's, the same numbers for every subject. At least $2(M + q)$ draws
are needed and fewer are refused. A draw that cannot be solved refuses the trial point and is counted.
Streams are keyed, and the result has the same bits at any thread count.

**Steps.** `natural` steps each Gaussian block in its natural parameters,
$T_{new}^{-1} = T^{-1} + 2\rho\, \partial \mathcal F / \partial T$, with backtracking; a step that leaves the positive
definite cone is shortened, never repaired. `ordinary` is L-BFGS on the same bound, draws and start.

**The ODE gradient** is the one the runtime policy declares, forward sensitivities or the checkpointed adjoint.
On an explicit stepper the adjoint refuses an expression that is not smooth (`abs`, `max`) by name, so a Matern
kernel or a truncated-power spline needs the forward one.

**The evidence of a mean-field fit.** At its optimum a mean-field proposal has the posterior precision's diagonal
blocks. Its importance weights have a finite variance only where the precision with its cross blocks doubled is
still positive definite. Elsewhere the standard error reported means nothing, however small.

## What the data determine

`correction_information` gives the information of $w$, whitened by its prior, at draws of the posterior: by the
conditional law given each draw's effects, and by the first-order marginal law of a subject's records. Each is
reported unadjusted and with named nuisance parameters profiled out by a pseudoinverse, with the nuisance
block's rank and the share of the cross block outside its range. An eigenvalue of one is as much as the prior
says. These are expected informations of a linearized law at the stated draws, not a profile likelihood and not
proof of identifiability.

## Evidence

`crates/mantra-fit/tests/global_field.rs`: on a law linear in the field and the effects the structured bound is
the exact evidence and every posterior block, the cross-covariances included, the exact one (oracle:
`mantra-reference`'s `gp_flow.rs`); the mean-field gap is its closed form; every gradient is a central difference;
the information is the dense one; a change of units moves no posterior and a reapplied kernel does.

## Sources

Read, and used as stated: Heinonen et al. 2018 ([arXiv:1803.04303](https://arxiv.org/abs/1803.04303), section 2.3)
whiten an ODE vector field's inducing values by the kernel matrix's Cholesky factor and fit them by sensitivity
equations, as a maximum a posteriori point; Hegde et al. 2022
([arXiv:2106.10905](https://arxiv.org/abs/2106.10905), section 3) sample ODE trajectories from a posterior over
vector fields under an evidence lower bound; Salimbeni et al. 2018
([arXiv:1803.09151](https://arxiv.org/abs/1803.09151), sections 2.2 and 4) give the natural gradient in a Gaussian's
natural parameters as the ordinary one in its expectation parameters; Wilson et al. 2020
([arXiv:2002.09309](https://arxiv.org/abs/2002.09309), section 2.2) state the weight-space form
$f = \sum_i w_i \varphi_i$, $w_i \sim N(0, 1)$. Hegde et al. 2019
([arXiv:1810.04066](https://arxiv.org/abs/1810.04066)) is a stochastic differential equation, which this is not.
MANTRA implements none of their estimators: the population's effects, the structured conditional posterior and the
matched draws are this study's. MEGPODE and MAGI-ME, which the issue names, were not read, and nothing is claimed
of them.
