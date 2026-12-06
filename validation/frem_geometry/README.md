# FREM association geometry and observed-data information (issue #213)

A fitted baseline FREM (`docs/frem.md`) answers two different questions, and this study keeps them
apart:

- **Association in the joint model.** How strongly are the response random effects and the
  covariates associated in the fitted joint Gaussian? This is a property of the latent distribution
  the model states.
- **Information in the experiment.** How well do the responses and the covariates that were
  actually observed identify that association? This is a property of the sampling design and the
  covariate-observation mask.

The first can stay strong while the second becomes weak: holding the joint covariance fixed and
thinning the response sampling leaves `A(S)` at the truth where it was and widens every interval
around its estimate.

This is a research study (G3). The Gaussian conditioning, mutual-information and
missing-information identities below are established mathematics; applying them to a FREM report
is what is evaluated. The summaries are **not** Fisher information about population parameters,
causal effects, significance tests or guaranteed predictive gains.

<!-- stamp:start -->
<!-- stamp:end -->

## Outcome

<!-- outcome:start -->
<!-- outcome:end -->

The rule, its thresholds, the replicate counts and the cost limit are in
[`PROTOCOL.md`](PROTOCOL.md) and `protocol.json`, frozen from the development pilot before any
held-out replicate was generated. The block above is written by the rule itself
(`validation/scripts/render_frem_geometry.py` calls `frem_geometry_common.decide` on
`reports/study.json`), and the script refuses to write it if the protocol's digest is not its own
and the report's, or if the report was not computed at a clean tree.

## 1. Association summaries

Let `eta` be the `q` response random effects and `z` the `K` covariate coordinates (each covariate
after its fixed transform), jointly Gaussian with covariance `Omega`. For a subset `S` of the
covariates, the conditional law of the effects is

```text
eta | z_S  ~  N( B_S (z_S - mu_S),  V_S ),
B_S = Omega_eS Omega_SS^-1,      V_S = Omega_ee - Omega_eS Omega_SS^-1 Omega_Se.
```

`frem report` already states `B_S`, `V_S` and each effect's fraction explained,
`1 - V_S[r][r] / Omega_ee[r][r]`. The summaries studied here are the mutual information of the
effect block and the subset, in nats, and its increment:

```text
A(S)     = I(eta; z_S)        = 1/2 ln( det Omega_ee / det V_S )  = -1/2 sum_j ln(1 - rho_j^2),
A(T | S) = I(eta; z_T | z_S)  = 1/2 ln( det V_S / det V_{S u T} ),
```

with `rho_j` the canonical correlations between the two blocks (`rho_j^2` are the eigenvalues of
`L^-1 (Omega_ee - V_S) L^-T`, `Omega_ee = L L^T`). Three properties are what the summaries are for:

- **Chain rule.** `A(S u T) = A(S) + A(T | S)`, exactly. Marginal summaries do not add: with
  correlated covariates `A(S) + A(T)` overcounts the pair, and with a suppressor it undercounts
  (section 7).
- **One number for the block.** A determinant ratio counts shared explained variance once; a sum
  of per-effect fractions counts it once per effect it is shared by.
- **What it promises.** `A(S)` is the expected gain in log predictive density of the effects from
  knowing `z_S`, under the model. Section 8 measures the gain realized on fresh subjects.

**The invariance envelope.** `A(S)` and the `rho_j` are unchanged by an invertible affine map of
the effects and by an invertible affine map *within* the retained covariates `z_S`, when the same
distribution is transported. Three things are outside it, and none is an invariance test:

- mixing an omitted covariate into a retained one changes the conditioning information;
- a nonlinear change of a covariate's coordinate followed by a new Gaussian fit is another model;
- a fit stopped short, a covariance with a ridge and a covariance truncated in rank are other
  matrices.

Section 9 measures each. Near a singular block the determinant is not clipped: the smallest
`1 - rho_j^2` is reported with the summary, and a block with no factor has no summary.

## 2. The conditioning map and its uncertainty

`(B_S, V_S, A(S))` are functions of `Omega`, which is a function of the chart coordinates
`theta` a fit moves (log-Cholesky coordinates of the joint factor). Their derivatives are closed
forms:

```text
dB = dOmega_eS Omega_SS^-1 - B dOmega_SS Omega_SS^-1
dV = dOmega_ee - dOmega_eS B' - B dOmega_Se + B dOmega_SS B'
dA = 1/2 tr(Omega_ee^-1 dOmega_ee) - 1/2 tr(V^-1 dV)
```

and a standard error is the delta method with the **full** covariance of the estimates,
`g' C g` for the gradient `g` over every chart coordinate. That is the inverse of the efficient
information for the derived quantity, with the nuisance coordinates projected out. It is not
`g_S' (I_SS)^-1 g_S` on a principal submatrix of the information, which is the variance with the
other coordinates known, and the statistical information's Schur complement is not the FREM
covariance's.

## 3. Observed-data information

Let `O_i` be subject `i`'s set of observed covariates, a fixed mask that depends on no parameter.
The likelihood a FREM fit maximizes is the joint observed-data one, with the effects and the
missing covariates integrated out:

```text
p(y_i, c_iO) = int p(y_i | eta) N( (eta, z_iO - mu_O); 0, Omega[eta u O] ) d eta.
```

Its score `s_O`, its observed information `J = -d2 ln p(y, c_O)` at the realized records, and its
expected information `I_O = E[s_O s_O']` over responses and observed covariates under the model are
three different objects. Louis' identity writes the second through complete data:

```text
J = E[ -d2 ln p_complete | y, c_O ]  -  Cov[ d ln p_complete | y, c_O ],
```

for any complete data in bijection with the latent quantities. Two choices are used here: the
effects **and the missing covariates** (the linear-Gaussian oracle, where both terms are closed
forms), and the effects alone with the missing covariates integrated in closed form (the
quadrature oracle and production). Under a regular, parameter-independent coarsening the expected
information cannot grow when covariates are discarded, `I_O' <= I_O` for `O' subset O`; a realized
observed Hessian need not obey the ordering, and the oracle's tests hold both statements.

`LaplaceContinuous` approximates the integral by one term at the conditional mode, so its observed
Hessian is the observed information of an approximate likelihood. Section 5 measures how far that
is from `J`, and section 6 measures production's sampler-based Louis estimate against `J`.

## 4. What computes what

| quantity | production side | independent oracle (`mantra-reference`'s `frem_geometry.rs`) |
|---|---|---|
| `B_S`, `V_S`, `A(S)`, `A(T given S)` and their chart gradients | first-order duals through `mantra-frem`'s Cholesky-based conditioning, the code `frem report` runs (`crates/mantra-frem/examples/frem_geometry.rs`) | Goodnight's sweep, determinants by Gaussian elimination, closed-form Jacobians |
| canonical correlations | the workspace's Jacobi eigensolver | bisection on the inertia of `W - x I` |
| exact marginal, its score and observed information | none: production has no exact marginal for a FREM plan | tensor Gauss-Hermite quadrature over the two effects, differentiated by dense second-order jets; error measured by doubling the nodes |
| Laplace objective and observed Hessian | `LaplaceContinuous`'s own closure | compared with the row above |
| Louis information | `mantra information --kind complete_data_louis` on a FREM plan, lifted in this issue (`docs/saem.md` section 4) | the same quadrature; closed forms on the linear-Gaussian fixture (`crates/mantra-information/tests/frem_louis.rs`) |
| expected information of a cell | none | the exact score's outer product at the truth, averaged over replicates |

The oracle's own identities are unit tests of `mantra-reference`: the mutual information against
the sum over canonical correlations, the chain rule, the invariance envelope and its edge, the
closed-form Jacobians against jets and differences, the linear-Gaussian score and informations
against differences, Louis' identity with missing covariates as latent quantities, the Loewner
ordering of the expected information over masks, and the quadrature against the linear closed
forms.

## 5. Design

The response model is one-compartment oral with log-normal clearance and volume, a known
absorption rate and a proportional error, fitted through `mantra frem construct` and `mantra fit`
(the default `Rtr`). Data are simulated with numpy; nothing of the engine generates them.

<!-- counts:start -->
<!-- counts:end -->

Every cell has two covariates (log weight at 70 kg, age at 40 years) and a fixed mask where one is
declared: weight missing for one subject in five and age for three in ten, by subject index. The
`moderate` joint covariance makes age a suppressor (it explains little alone and much given
weight); the `redundant` one makes weight and age strongly correlated with each other. A `stress`
cell is reported and never gated.

## 6. Association: recovery and calibration

<!-- association:start -->
<!-- association:end -->

"Covered" counts replicates whose 95% delta-method interval holds the truth, over **every planned
replicate**: a failed or unconverged fit, or an information matrix with no Cholesky factor, is a
miss. "Laplace" intervals use the inverse of the fit's observed Laplace Hessian, "exact" ones the
inverse of the oracle's exact observed information at the same estimate.

The conditional coefficients, remaining variances and fractions explained of the pair, on the same
terms:

<!-- conditional:start -->
<!-- conditional:end -->

## 7. Marginal summaries against the pair

<!-- redundancy:start -->
<!-- redundancy:end -->

## 8. What the association promises

<!-- log_score:start -->
<!-- log_score:end -->

The realized gain is the mean, over fresh draws of `(eta, z)` from the truth, of the log density
of the effects under the fitted conditional law given `z_S` less their log density under the fitted
marginal law. A simulation knows the effects; a fit never sees them.

## 9. Invariance and its edge

<!-- invariance:start -->
<!-- invariance:end -->

## 10. The Laplace approximation against the exact marginal

<!-- laplace:start -->
<!-- laplace:end -->

The experiment's expected information, from the exact score at the truth:

<!-- expected:start -->
<!-- expected:end -->

## 11. Production Louis information

<!-- louis:start -->
<!-- louis:end -->

## 12. Numerical error and cost

<!-- numerics:start -->
<!-- numerics:end -->

## Figures

<!-- figures:start -->
<!-- figures:end -->
