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
Computed at `be6fae8fdd`: 200 replicates of 100 subjects in each of 8 cells, 35 minutes on 12 workers.
<!-- stamp:end -->

## Outcome

<!-- outcome:start -->
**Association section in `frem report`: `no_go`.** G1 passed; G2 passed; G3 failed.

**An observed-data information beyond the Laplace Hessian: `not_needed`.** I1 does not hold; I2 holds.

| gate | what it reads | value | rule | result |
|---|---|---:|---:|---:|
| G1 | production summaries against the oracle, largest difference | 4.4e-15 | at most 1e-09 | passed |
| G2 | same-model variants, largest change of an A (nats) | 1.1e-14 | at most 1e-06 | passed |
| G3 | A intervals (identity scale) outside the coverage band | 1 | none outside 0.9 to 0.99 | failed |
| I1 | quantities whose Laplace interval or standard error departs from the exact one | 0 | any is a need | does not hold |
| I2 | Louis entries inside their 95% t interval, smallest share over the cells | 0.913 | at least 0.85 | holds |

G3's misses:

| cell | summary | coverage of planned |
|---|---|---:|
| sparse_complete | A[WT\|AGE] | 1.000 |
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
| cell | design | joint covariance | covariate mask | residual SD | planned | outcomes | converged | Laplace Hessian positive definite | exact information positive definite | near-singular joint covariance | stress |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rich_complete | rich | moderate | none | 0.15 | 200 | 200 ok | 200 | 200 | 200 | 0 |  |
| rich_masked | rich | moderate | fixed | 0.15 | 200 | 200 ok | 200 | 200 | 200 | 0 |  |
| sparse_complete | sparse | moderate | none | 0.15 | 200 | 200 ok | 200 | 200 | 200 | 0 |  |
| sparse_masked | sparse | moderate | fixed | 0.15 | 200 | 200 ok | 200 | 200 | 200 | 0 |  |
| noisy_complete | rich | moderate | none | 0.5 | 200 | 200 ok | 200 | 200 | 200 | 0 |  |
| redundant_rich_complete | rich | redundant | none | 0.15 | 200 | 200 ok | 200 | 200 | 200 | 0 |  |
| redundant_sparse_masked | sparse | redundant | fixed | 0.15 | 200 | 200 ok | 200 | 200 | 200 | 0 |  |
| saturated_masked | saturated | moderate | fixed | 0.15 | 200 | 200 ok | 88 | 67 | 31 | 6 | yes |
<!-- counts:end -->

Every cell has two covariates (log weight at 70 kg, age at 40 years) and a fixed mask where one is
declared: weight missing for one subject in five and age for three in ten, by subject index. The
`moderate` joint covariance makes age a suppressor (it explains little alone and much given
weight); the `redundant` one makes weight and age strongly correlated with each other. A `stress`
cell is reported and never gated.

## 6. Association: recovery and calibration

<!-- association:start -->
| cell | summary (nats) | truth | mean estimate | median estimate | empirical SD | mean delta-method SE | covered, Laplace | covered, Laplace, log scale | covered, exact | covered, exact, log scale |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rich_complete | A[WT] | 0.3571 | 0.3717 | 0.3684 | 0.078 | 0.079 | 190/200 | 191/200 | 190/200 | 191/200 |
| rich_complete | A[AGE] | 0.0492 | 0.0618 | 0.0566 | 0.034 | 0.033 | 188/200 | 180/200 | 188/200 | 180/200 |
| rich_complete | A[WT+AGE] | 0.6758 | 0.7193 | 0.7202 | 0.107 | 0.103 | 190/200 | 183/200 | 190/200 | 183/200 |
| rich_complete | A[AGE\|WT] | 0.3187 | 0.3476 | 0.3367 | 0.087 | 0.080 | 184/200 | 180/200 | 184/200 | 180/200 |
| rich_complete | A[WT\|AGE] | 0.6266 | 0.6575 | 0.6476 | 0.102 | 0.100 | 189/200 | 187/200 | 189/200 | 187/200 |
| rich_masked | A[WT] | 0.3571 | 0.3739 | 0.3693 | 0.087 | 0.084 | 190/200 | 189/200 | 190/200 | 189/200 |
| rich_masked | A[AGE] | 0.0492 | 0.0655 | 0.0614 | 0.037 | 0.038 | 191/200 | 182/200 | 191/200 | 182/200 |
| rich_masked | A[WT+AGE] | 0.6758 | 0.7257 | 0.7210 | 0.131 | 0.131 | 189/200 | 183/200 | 189/200 | 183/200 |
| rich_masked | A[AGE\|WT] | 0.3187 | 0.3518 | 0.3514 | 0.110 | 0.106 | 187/200 | 184/200 | 187/200 | 184/200 |
| rich_masked | A[WT\|AGE] | 0.6266 | 0.6602 | 0.6453 | 0.128 | 0.125 | 193/200 | 189/200 | 193/200 | 189/200 |
| sparse_complete | A[WT] | 0.3571 | 0.3801 | 0.3751 | 0.092 | 0.093 | 194/200 | 189/200 | 194/200 | 189/200 |
| sparse_complete | A[AGE] | 0.0492 | 0.0580 | 0.0533 | 0.030 | 0.033 | 191/200 | 189/200 | 191/200 | 189/200 |
| sparse_complete | A[WT+AGE] | 0.6758 | 0.7165 | 0.6987 | 0.128 | 0.136 | 196/200 | 191/200 | 197/200 | 193/200 |
| sparse_complete | A[AGE\|WT] | 0.3187 | 0.3363 | 0.3309 | 0.095 | 0.099 | 194/200 | 196/200 | 194/200 | 196/200 |
| sparse_complete | A[WT\|AGE] | 0.6266 | 0.6584 | 0.6431 | 0.124 | 0.133 | 200/200 | 193/200 | 200/200 | 194/200 |
| sparse_masked | A[WT] | 0.3571 | 0.3655 | 0.3607 | 0.098 | 0.099 | 189/200 | 193/200 | 189/200 | 193/200 |
| sparse_masked | A[AGE] | 0.0492 | 0.0660 | 0.0638 | 0.037 | 0.040 | 190/200 | 185/200 | 190/200 | 185/200 |
| sparse_masked | A[WT+AGE] | 0.6758 | 0.7440 | 0.7269 | 0.215 | 0.194 | 192/200 | 190/200 | 192/200 | 191/200 |
| sparse_masked | A[AGE\|WT] | 0.3187 | 0.3785 | 0.3546 | 0.176 | 0.157 | 186/200 | 186/200 | 186/200 | 187/200 |
| sparse_masked | A[WT\|AGE] | 0.6266 | 0.6780 | 0.6644 | 0.212 | 0.188 | 191/200 | 189/200 | 192/200 | 189/200 |
| noisy_complete | A[WT] | 0.3571 | 0.3872 | 0.3669 | 0.128 | 0.138 | 192/200 | 196/200 | 193/200 | 195/200 |
| noisy_complete | A[AGE] | 0.0492 | 0.0639 | 0.0585 | 0.034 | 0.038 | 189/200 | 186/200 | 189/200 | 186/200 |
| noisy_complete | A[WT+AGE] | 0.6758 | 0.7651 | 0.7162 | 0.246 | 0.269 | 191/200 | 197/200 | 192/200 | 197/200 |
| noisy_complete | A[AGE\|WT] | 0.3187 | 0.3780 | 0.3292 | 0.192 | 0.194 | 191/200 | 196/200 | 191/200 | 194/200 |
| noisy_complete | A[WT\|AGE] | 0.6266 | 0.7012 | 0.6512 | 0.242 | 0.265 | 188/200 | 196/200 | 188/200 | 196/200 |
| redundant_rich_complete | A[WT] | 0.3571 | 0.3781 | 0.3672 | 0.077 | 0.079 | 190/200 | 186/200 | 190/200 | 186/200 |
| redundant_rich_complete | A[AGE] | 0.2472 | 0.2679 | 0.2625 | 0.068 | 0.068 | 190/200 | 187/200 | 190/200 | 187/200 |
| redundant_rich_complete | A[WT+AGE] | 0.3625 | 0.3957 | 0.3888 | 0.078 | 0.081 | 189/200 | 184/200 | 189/200 | 184/200 |
| redundant_rich_complete | A[AGE\|WT] | 0.0054 | 0.0177 | 0.0118 | 0.018 | 0.017 | 193/200 | 157/200 | 193/200 | 157/200 |
| redundant_rich_complete | A[WT\|AGE] | 0.1153 | 0.1279 | 0.1183 | 0.054 | 0.051 | 186/200 | 187/200 | 185/200 | 187/200 |
| redundant_sparse_masked | A[WT] | 0.3571 | 0.3862 | 0.3852 | 0.102 | 0.101 | 192/200 | 192/200 | 192/200 | 192/200 |
| redundant_sparse_masked | A[AGE] | 0.2472 | 0.2771 | 0.2633 | 0.093 | 0.087 | 185/200 | 182/200 | 185/200 | 182/200 |
| redundant_sparse_masked | A[WT+AGE] | 0.3625 | 0.4221 | 0.4193 | 0.108 | 0.109 | 194/200 | 180/200 | 194/200 | 181/200 |
| redundant_sparse_masked | A[AGE\|WT] | 0.0054 | 0.0360 | 0.0250 | 0.035 | 0.037 | 198/200 | 143/200 | 198/200 | 143/200 |
| redundant_sparse_masked | A[WT\|AGE] | 0.1153 | 0.1450 | 0.1361 | 0.087 | 0.080 | 183/200 | 184/200 | 183/200 | 184/200 |
| saturated_masked | A[WT] | 0.3571 | 0.3189 | 0.2671 | 0.203 | 0.128 | 48/200 | 56/200 | 28/200 | 28/200 |
| saturated_masked | A[AGE] | 0.0492 | 0.0628 | 0.0538 | 0.041 | 0.039 | 58/200 | 58/200 | 30/200 | 28/200 |
| saturated_masked | A[WT+AGE] | 0.6758 | 1.0204 | 0.5136 | 1.636 | 30.188 | 51/200 | 54/200 | 31/200 | 31/200 |
| saturated_masked | A[AGE\|WT] | 0.3187 | 0.7015 | 0.2644 | 1.502 | 30.128 | 57/200 | 63/200 | 31/200 | 31/200 |
| saturated_masked | A[WT\|AGE] | 0.6266 | 0.9576 | 0.4708 | 1.633 | 30.181 | 46/200 | 53/200 | 30/200 | 31/200 |
<!-- association:end -->

"Covered" counts replicates whose 95% delta-method interval holds the truth, over **every planned
replicate**: a failed or unconverged fit, or an information matrix with no Cholesky factor, is a
miss. "Laplace" intervals use the inverse of the fit's observed Laplace Hessian, "exact" ones the
inverse of the oracle's exact observed information at the same estimate.

The conditional coefficients, remaining variances and fractions explained of the pair, on the same
terms:

<!-- conditional:start -->
| cell | quantity | truth | mean estimate | empirical SD | mean delta-method SE | covered, Laplace | covered, exact |
|---|---|---:|---:|---:|---:|---:|---:|
| rich_complete | B[ETA_CL,WT\|WT+AGE] | 1.137 | 1.135 | 0.0996 | 0.101 | 190/200 | 190/200 |
| rich_complete | B[ETA_CL,AGE\|WT+AGE] | -0.01582 | -0.01596 | 0.00202 | 0.00203 | 189/200 | 189/200 |
| rich_complete | B[ETA_V,WT\|WT+AGE] | 0.6868 | 0.6805 | 0.125 | 0.117 | 186/200 | 186/200 |
| rich_complete | B[ETA_V,AGE\|WT+AGE] | -0.004121 | -0.004262 | 0.00248 | 0.00236 | 188/200 | 188/200 |
| rich_complete | V[ETA_CL\|WT+AGE] | 0.03481 | 0.033 | 0.0056 | 0.00517 | 175/200 | 175/200 |
| rich_complete | V[ETA_V\|WT+AGE] | 0.04533 | 0.04362 | 0.00777 | 0.00696 | 178/200 | 178/200 |
| rich_complete | R2[ETA_CL\|WT+AGE] | 0.6132 | 0.6253 | 0.0645 | 0.0618 | 187/200 | 187/200 |
| rich_complete | R2[ETA_V\|WT+AGE] | 0.2747 | 0.2882 | 0.0821 | 0.0791 | 182/200 | 182/200 |
| rich_masked | B[ETA_CL,WT\|WT+AGE] | 1.137 | 1.127 | 0.121 | 0.121 | 193/200 | 193/200 |
| rich_masked | B[ETA_CL,AGE\|WT+AGE] | -0.01582 | -0.01581 | 0.0023 | 0.00245 | 192/200 | 192/200 |
| rich_masked | B[ETA_V,WT\|WT+AGE] | 0.6868 | 0.6934 | 0.125 | 0.128 | 190/200 | 190/200 |
| rich_masked | B[ETA_V,AGE\|WT+AGE] | -0.004121 | -0.004116 | 0.00269 | 0.00273 | 192/200 | 192/200 |
| rich_masked | V[ETA_CL\|WT+AGE] | 0.03481 | 0.03377 | 0.0071 | 0.00657 | 175/200 | 175/200 |
| rich_masked | V[ETA_V\|WT+AGE] | 0.04533 | 0.04378 | 0.00718 | 0.00731 | 187/200 | 187/200 |
| rich_masked | R2[ETA_CL\|WT+AGE] | 0.6132 | 0.6147 | 0.0826 | 0.0766 | 181/200 | 181/200 |
| rich_masked | R2[ETA_V\|WT+AGE] | 0.2747 | 0.2939 | 0.0839 | 0.0865 | 189/200 | 189/200 |
| sparse_complete | B[ETA_CL,WT\|WT+AGE] | 1.137 | 1.136 | 0.11 | 0.108 | 190/200 | 190/200 |
| sparse_complete | B[ETA_CL,AGE\|WT+AGE] | -0.01582 | -0.01569 | 0.00237 | 0.00218 | 187/200 | 187/200 |
| sparse_complete | B[ETA_V,WT\|WT+AGE] | 0.6868 | 0.6844 | 0.13 | 0.128 | 191/200 | 191/200 |
| sparse_complete | B[ETA_V,AGE\|WT+AGE] | -0.004121 | -0.004016 | 0.00228 | 0.00258 | 193/200 | 193/200 |
| sparse_complete | V[ETA_CL\|WT+AGE] | 0.03481 | 0.03306 | 0.00606 | 0.00604 | 184/200 | 184/200 |
| sparse_complete | V[ETA_V\|WT+AGE] | 0.04533 | 0.0446 | 0.00823 | 0.00851 | 186/200 | 186/200 |
| sparse_complete | R2[ETA_CL\|WT+AGE] | 0.6132 | 0.6232 | 0.0681 | 0.0674 | 187/200 | 187/200 |
| sparse_complete | R2[ETA_V\|WT+AGE] | 0.2747 | 0.2855 | 0.0781 | 0.0868 | 190/200 | 190/200 |
| sparse_masked | B[ETA_CL,WT\|WT+AGE] | 1.137 | 1.144 | 0.138 | 0.129 | 185/200 | 185/200 |
| sparse_masked | B[ETA_CL,AGE\|WT+AGE] | -0.01582 | -0.01598 | 0.00264 | 0.00264 | 190/200 | 190/200 |
| sparse_masked | B[ETA_V,WT\|WT+AGE] | 0.6868 | 0.683 | 0.142 | 0.142 | 192/200 | 192/200 |
| sparse_masked | B[ETA_V,AGE\|WT+AGE] | -0.004121 | -0.004085 | 0.00317 | 0.003 | 193/200 | 193/200 |
| sparse_masked | V[ETA_CL\|WT+AGE] | 0.03481 | 0.03236 | 0.00821 | 0.00737 | 172/200 | 172/200 |
| sparse_masked | V[ETA_V\|WT+AGE] | 0.04533 | 0.04399 | 0.00815 | 0.00882 | 185/200 | 185/200 |
| sparse_masked | R2[ETA_CL\|WT+AGE] | 0.6132 | 0.627 | 0.0938 | 0.0835 | 179/200 | 179/200 |
| sparse_masked | R2[ETA_V\|WT+AGE] | 0.2747 | 0.2856 | 0.092 | 0.0951 | 188/200 | 188/200 |
| noisy_complete | B[ETA_CL,WT\|WT+AGE] | 1.137 | 1.135 | 0.141 | 0.131 | 188/200 | 188/200 |
| noisy_complete | B[ETA_CL,AGE\|WT+AGE] | -0.01582 | -0.01585 | 0.00276 | 0.00262 | 189/200 | 189/200 |
| noisy_complete | B[ETA_V,WT\|WT+AGE] | 0.6868 | 0.7059 | 0.15 | 0.16 | 192/200 | 192/200 |
| noisy_complete | B[ETA_V,AGE\|WT+AGE] | -0.004121 | -0.004145 | 0.003 | 0.0032 | 196/200 | 196/200 |
| noisy_complete | V[ETA_CL\|WT+AGE] | 0.03481 | 0.03302 | 0.00897 | 0.00847 | 177/200 | 178/200 |
| noisy_complete | V[ETA_V\|WT+AGE] | 0.04533 | 0.04354 | 0.0143 | 0.0131 | 181/200 | 180/200 |
| noisy_complete | R2[ETA_CL\|WT+AGE] | 0.6132 | 0.6218 | 0.0924 | 0.0841 | 180/200 | 181/200 |
| noisy_complete | R2[ETA_V\|WT+AGE] | 0.2747 | 0.3151 | 0.12 | 0.116 | 183/200 | 181/200 |
| redundant_rich_complete | B[ETA_CL,WT\|WT+AGE] | 0.7162 | 0.722 | 0.254 | 0.231 | 188/200 | 188/200 |
| redundant_rich_complete | B[ETA_CL,AGE\|WT+AGE] | 0.004324 | 0.004474 | 0.00495 | 0.00462 | 188/200 | 188/200 |
| redundant_rich_complete | B[ETA_V,WT\|WT+AGE] | 0.7207 | 0.7052 | 0.214 | 0.215 | 194/200 | 194/200 |
| redundant_rich_complete | B[ETA_V,AGE\|WT+AGE] | -0.002252 | -0.001727 | 0.00445 | 0.00432 | 190/200 | 190/200 |
| redundant_rich_complete | V[ETA_CL\|WT+AGE] | 0.05708 | 0.05461 | 0.00922 | 0.00823 | 178/200 | 178/200 |
| redundant_rich_complete | V[ETA_V\|WT+AGE] | 0.04673 | 0.04509 | 0.0067 | 0.00716 | 184/200 | 184/200 |
| redundant_rich_complete | R2[ETA_CL\|WT+AGE] | 0.3658 | 0.3856 | 0.082 | 0.0771 | 182/200 | 182/200 |
| redundant_rich_complete | R2[ETA_V\|WT+AGE] | 0.2523 | 0.2694 | 0.0762 | 0.0785 | 188/200 | 188/200 |
| redundant_sparse_masked | B[ETA_CL,WT\|WT+AGE] | 0.7162 | 0.6995 | 0.354 | 0.318 | 182/200 | 181/200 |
| redundant_sparse_masked | B[ETA_CL,AGE\|WT+AGE] | 0.004324 | 0.00481 | 0.00706 | 0.00645 | 181/200 | 181/200 |
| redundant_sparse_masked | B[ETA_V,WT\|WT+AGE] | 0.7207 | 0.7304 | 0.339 | 0.311 | 189/200 | 189/200 |
| redundant_sparse_masked | B[ETA_V,AGE\|WT+AGE] | -0.002252 | -0.002456 | 0.00697 | 0.0063 | 185/200 | 185/200 |
| redundant_sparse_masked | V[ETA_CL\|WT+AGE] | 0.05708 | 0.05394 | 0.00993 | 0.00929 | 175/200 | 175/200 |
| redundant_sparse_masked | V[ETA_V\|WT+AGE] | 0.04673 | 0.04455 | 0.00874 | 0.00887 | 181/200 | 181/200 |
| redundant_sparse_masked | R2[ETA_CL\|WT+AGE] | 0.3658 | 0.3897 | 0.0824 | 0.0853 | 189/200 | 189/200 |
| redundant_sparse_masked | R2[ETA_V\|WT+AGE] | 0.2523 | 0.2784 | 0.095 | 0.0937 | 185/200 | 185/200 |
| saturated_masked | B[ETA_CL,WT\|WT+AGE] | 1.137 | 1.145 | 0.142 | 0.136 | 58/200 | 26/200 |
| saturated_masked | B[ETA_CL,AGE\|WT+AGE] | -0.01582 | -0.01649 | 0.003 | 0.0028 | 57/200 | 27/200 |
| saturated_masked | B[ETA_V,WT\|WT+AGE] | 0.6868 | 0.6839 | 0.168 | 0.158 | 60/200 | 29/200 |
| saturated_masked | B[ETA_V,AGE\|WT+AGE] | -0.004121 | -0.004114 | 0.0035 | 0.00338 | 62/200 | 31/200 |
| saturated_masked | V[ETA_CL\|WT+AGE] | 0.03481 | 0.0411 | 0.0126 | 0.0103 | 55/200 | 27/200 |
| saturated_masked | V[ETA_V\|WT+AGE] | 0.04533 | 0.05893 | 0.0199 | 0.0153 | 44/200 | 27/200 |
| saturated_masked | R2[ETA_CL\|WT+AGE] | 0.6132 | 0.5741 | 0.114 | 0.094 | 56/200 | 26/200 |
| saturated_masked | R2[ETA_V\|WT+AGE] | 0.2747 | 0.2511 | 0.132 | 0.107 | 57/200 | 27/200 |
<!-- conditional:end -->

## 7. Marginal summaries against the pair

<!-- redundancy:start -->
| joint covariance | A(WT) | A(AGE) | sum of the two | A(WT+AGE) | A(AGE given WT) | CL fraction explained, sum of the two | CL fraction explained, pair |
|---|---:|---:|---:|---:|---:|---:|---:|
| moderate | 0.3571 | 0.0492 | 0.4063 | 0.6758 | 0.3187 | 0.450 | 0.613 |
| redundant | 0.3571 | 0.2472 | 0.6043 | 0.3625 | 0.0054 | 0.662 | 0.366 |
<!-- redundancy:end -->

## 8. What the association promises

<!-- log_score:start -->
| cell | subset | A(S) at the truth | promised: median fitted A(S) | realized on fresh subjects, fitted law, median | realized, true law, mean | promised less realized, median | promised less realized, mean |
|---|---|---:|---:|---:|---:|---:|---:|
| rich_complete | WT | 0.3571 | 0.3684 | 0.3403 | 0.3583 | +0.0249 | +0.0332 |
| rich_complete | AGE | 0.0492 | 0.0566 | 0.0362 | 0.0485 | +0.0131 | +0.0264 |
| rich_complete | WT+AGE | 0.6758 | 0.7202 | 0.6340 | 0.6750 | +0.0842 | +0.0952 |
| rich_masked | WT | 0.3571 | 0.3693 | 0.3354 | 0.3558 | +0.0306 | +0.0426 |
| rich_masked | AGE | 0.0492 | 0.0614 | 0.0365 | 0.0494 | +0.0249 | +0.0338 |
| rich_masked | WT+AGE | 0.6758 | 0.7210 | 0.6103 | 0.6745 | +0.0938 | +0.13 |
| sparse_complete | WT | 0.3571 | 0.3751 | 0.3352 | 0.3562 | +0.0331 | +0.0493 |
| sparse_complete | AGE | 0.0492 | 0.0533 | 0.0394 | 0.0489 | +0.0126 | +0.0223 |
| sparse_complete | WT+AGE | 0.6758 | 0.6987 | 0.6227 | 0.6744 | +0.0692 | +0.108 |
| sparse_masked | WT | 0.3571 | 0.3607 | 0.3323 | 0.3558 | +0.0249 | +0.0407 |
| sparse_masked | AGE | 0.0492 | 0.0638 | 0.0367 | 0.0492 | +0.0259 | +0.0356 |
| sparse_masked | WT+AGE | 0.6758 | 0.7269 | 0.5883 | 0.6732 | +0.1227 | +0.262 |
| noisy_complete | WT | 0.3571 | 0.3669 | 0.3167 | 0.3581 | +0.0341 | +0.0933 |
| noisy_complete | AGE | 0.0492 | 0.0585 | 0.0358 | 0.0491 | +0.0220 | +0.0326 |
| noisy_complete | WT+AGE | 0.6758 | 0.7162 | 0.5703 | 0.6766 | +0.1411 | +0.329 |
| redundant_rich_complete | WT | 0.3571 | 0.3672 | 0.3393 | 0.3555 | +0.0334 | +0.0433 |
| redundant_rich_complete | AGE | 0.2472 | 0.2625 | 0.2336 | 0.2467 | +0.0303 | +0.0397 |
| redundant_rich_complete | WT+AGE | 0.3625 | 0.3888 | 0.3302 | 0.3610 | +0.0613 | +0.0705 |
| redundant_sparse_masked | WT | 0.3571 | 0.3852 | 0.3319 | 0.3548 | +0.0497 | +0.0696 |
| redundant_sparse_masked | AGE | 0.2472 | 0.2633 | 0.2235 | 0.2453 | +0.0340 | +0.0656 |
| redundant_sparse_masked | WT+AGE | 0.3625 | 0.4193 | 0.2996 | 0.3601 | +0.1006 | +0.143 |
| saturated_masked | WT | 0.3571 | 0.2671 | 0.3095 | 0.3570 | -0.0494 | +0.216 |
| saturated_masked | AGE | 0.0492 | 0.0538 | 0.0367 | 0.0497 | +0.0147 | +0.0297 |
| saturated_masked | WT+AGE | 0.6758 | 0.5136 | 0.5600 | 0.6762 | -0.0460 | +2.67e+04 |
<!-- log_score:end -->

The realized gain is the mean, over fresh draws of `(eta, z)` from the truth, of the log density
of the effects under the fitted conditional law given `z_S` less their log density under the fitted
marginal law. A simulation knows the effects; a fit never sees them.

## 9. Invariance and its edge

<!-- invariance:start -->
| cell | variant | what it is | largest change of an A (nats) | A(WT+AGE) | both fits converged |
|---|---|---|---:|---:|---:|
| rich_complete | recorded units (g, months) | same model | 1.07e-14 | 0.790442 | yes |
| rich_complete | references (85 kg, 55 a) | same model | 3.55e-15 | 0.790442 | yes |
| rich_complete | weight untransformed | another model | 5.25e-02 | 0.737968 | yes |
| rich_complete | stopped at 3 iterations | another estimate | 7.30e-01 | 0.060921 | no |
| rich_complete | relative ridge on the joint covariance | another matrix | 1.68e-01 | 0.622140 |  |
| rich_complete | covariate block truncated to rank one | another matrix | 3.16e-01 |  |  |
| sparse_masked | recorded units (g, months) | same model | 2.66e-15 | 0.907138 | yes |
| sparse_masked | references (85 kg, 55 a) | same model | 5.77e-15 | 0.907138 | yes |
| sparse_masked | weight untransformed | another model | 2.97e-02 | 0.925438 | yes |
| sparse_masked | stopped at 3 iterations | another estimate | 7.61e-01 | 0.145705 | no |
| sparse_masked | relative ridge on the joint covariance | another matrix | 2.17e-01 | 0.690495 |  |
| sparse_masked | covariate block truncated to rank one | another matrix | 3.11e-01 |  |  |
| redundant_rich_complete | recorded units (g, months) | same model | 2.22e-15 | 0.480083 | yes |
| redundant_rich_complete | references (85 kg, 55 a) | same model | 2.22e-15 | 0.480083 | yes |
| redundant_rich_complete | weight untransformed | another model | 8.99e-03 | 0.489068 | yes |
| redundant_rich_complete | stopped at 3 iterations | another estimate | 4.50e-01 | 0.030068 | no |
| redundant_rich_complete | relative ridge on the joint covariance | another matrix | 6.80e-02 | 0.420927 |  |
| redundant_rich_complete | covariate block truncated to rank one | another matrix | 5.65e-02 |  |  |
<!-- invariance:end -->

## 10. The Laplace approximation against the exact marginal

<!-- laplace:start -->
| cell | Laplace objective less exact, nats: median (range) | Hessian against exact information, relative Frobenius: median (range) | estimate to the exact maximum, exact SEs: median (range) | SE ratio Laplace over exact, all quantities and replicates | SE ratio, range of the medians |
|---|---:|---:|---:|---:|---:|
| rich_complete | 1.7 (1.45 to 1.97) | 1.38e-03 (9.89e-04 to 1.94e-03) | 0.0924 (0.0791 to 0.106) | 0.997 to 1.002 | 0.998 to 1.002 |
| rich_masked | 1.73 (1.52 to 2) | 1.40e-03 (9.16e-04 to 2.18e-03) | 0.0937 (0.0834 to 0.107) | 0.994 to 1.003 | 0.998 to 1.002 |
| sparse_complete | 2.49 (1.87 to 3.28) | 3.23e-03 (1.77e-03 to 5.28e-03) | 0.296 (0.211 to 0.435) | 0.963 to 1.003 | 0.979 to 1.002 |
| sparse_masked | 2.61 (1.93 to 3.41) | 3.15e-03 (1.69e-03 to 5.74e-03) | 0.297 (0.225 to 0.446) | 0.971 to 1.130 | 0.982 to 1.002 |
| noisy_complete | 7.49 (5.49 to 8.68) | 2.62e-02 (1.28e-02 to 1.11e-01) | 0.51 (0.413 to 0.832) | 0.872 to 1.117 | 0.983 to 1.020 |
| redundant_rich_complete | 1.77 (1.52 to 2.1) | 1.53e-03 (1.13e-03 to 2.17e-03) | 0.0952 (0.0832 to 0.112) | 0.998 to 1.002 | 0.998 to 1.001 |
| redundant_sparse_masked | 2.63 (1.83 to 3.59) | 2.87e-03 (1.28e-03 to 5.71e-03) | 0.288 (0.206 to 0.532) | 0.968 to 1.004 | 0.984 to 1.003 |
| saturated_masked | 2.14 (-1.36e-09 to 1.72e+12) | 1.49e-02 (7.51e-05 to 7.31e+10) | 1.46 (0.45 to 13.7) | 0.071 to 1.441 | 0.668 to 1.002 |
<!-- laplace:end -->

The experiment's expected information, from the exact score at the truth:

<!-- expected:start -->
| cell | replicates | score outer product against mean observed information, relative Frobenius | mean Laplace Hessian against it, at the truth | empirical SD over asymptotic SD, chart coordinates |
|---|---:|---:|---:|---:|
| rich_complete | 200 | 0.018 | 1.36e-03 | 0.90 to 1.17 |
| rich_masked | 200 | 0.020 | 1.42e-03 | 0.92 to 1.12 |
| sparse_complete | 200 | 0.024 | 3.57e-03 | 0.88 to 1.07 |
| sparse_masked | 200 | 0.022 | 3.51e-03 | 0.93 to 1.41 |
| noisy_complete | 200 | 0.017 | 2.74e-02 | 0.86 to 1.43 |
| redundant_rich_complete | 200 | 0.027 | 1.54e-03 | 0.93 to 1.07 |
| redundant_sparse_masked | 200 | 0.032 | 3.03e-03 | 0.95 to 1.16 |
| saturated_masked | 200 | 0.031 | 1.29e-02 | 0.81 to 20.10 |
<!-- expected:end -->

## 11. Production Louis information

<!-- louis:start -->
| cell | setting | estimates | entries inside their 95% t interval | largest distance (SEs) | relative Frobenius error: median (range) | mean relative diagonal error, median | positive definite | worst R-hat | smallest ESS | failed proposals | seconds, median |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rich_complete | `default`: 4 chains, 500 draws | 5/5 | 1073/1125 | 15.2 | 4.36e-03 (2.60e-03 to 8.87e-03) | +6.84e-04 | 5/5 | 1.073 | 126 | 0 | 9.9 |
| rich_complete | `long`: 8 chains, 4000 draws | 5/5 | 1084/1125 | 4.7 | 8.00e-04 (6.76e-04 to 1.46e-03) | +5.05e-04 | 5/5 | 1.009 | 1275 | 0 | 132.2 |
| rich_masked | `default`: 4 chains, 500 draws | 5/5 | 1067/1125 | 10.4 | 5.11e-03 (2.45e-03 to 9.62e-03) | +3.55e-04 | 5/5 | 1.269 | 96 | 0 | 9.7 |
| rich_masked | `long`: 8 chains, 4000 draws | 5/5 | 1033/1125 | 6.9 | 1.36e-03 (4.43e-04 to 2.40e-03) | -2.66e-05 | 5/5 | 1.026 | 470 | 0 | 134.8 |
| sparse_complete | `default`: 4 chains, 500 draws | 5/5 | 1065/1125 | 11.7 | 9.35e-03 (7.43e-03 to 1.40e-02) | +3.23e-03 | 5/5 | 1.097 | 107 | 0 | 7.8 |
| sparse_complete | `long`: 8 chains, 4000 draws | 5/5 | 1091/1125 | 5.4 | 3.32e-03 (1.14e-03 to 3.52e-03) | +7.32e-04 | 5/5 | 1.013 | 583 | 0 | 116.9 |
| sparse_masked | `default`: 4 chains, 500 draws | 5/5 | 1094/1125 | 6.2 | 1.79e-02 (8.17e-03 to 2.25e-02) | +6.91e-03 | 5/5 | 1.082 | 107 | 0 | 7.8 |
| sparse_masked | `long`: 8 chains, 4000 draws | 5/5 | 1071/1125 | 4.5 | 2.98e-03 (2.65e-03 to 4.80e-03) | +7.92e-04 | 5/5 | 1.026 | 525 | 0 | 112.5 |
| noisy_complete | `default`: 4 chains, 500 draws | 5/5 | 1062/1125 | 9.1 | 2.23e-02 (6.61e-03 to 5.17e-02) | +2.32e-03 | 4/5 | 1.023 | 248 | 0 | 9.5 |
| noisy_complete | `long`: 8 chains, 4000 draws | 5/5 | 1027/1125 | 4.7 | 8.82e-03 (1.74e-03 to 1.86e-02) | +3.60e-04 | 5/5 | 1.002 | 3984 | 0 | 137.8 |
| redundant_rich_complete | `default`: 4 chains, 500 draws | 5/5 | 1037/1125 | 12.2 | 4.28e-03 (3.12e-03 to 4.74e-03) | +6.22e-04 | 5/5 | 1.111 | 98 | 0 | 9.3 |
| redundant_rich_complete | `long`: 8 chains, 4000 draws | 5/5 | 1083/1125 | 5.5 | 8.84e-04 (6.20e-04 to 1.57e-03) | -2.25e-04 | 5/5 | 1.015 | 593 | 0 | 141.8 |
| redundant_sparse_masked | `default`: 4 chains, 500 draws | 5/5 | 1071/1125 | 8.4 | 6.98e-03 (5.19e-03 to 9.83e-03) | +8.83e-05 | 5/5 | 1.294 | 96 | 0 | 7.5 |
| redundant_sparse_masked | `long`: 8 chains, 4000 draws | 5/5 | 1098/1125 | 3.5 | 1.42e-03 (8.34e-04 to 3.11e-03) | +5.36e-04 | 5/5 | 1.017 | 652 | 0 | 118.4 |
| saturated_masked | `default`: 4 chains, 500 draws | 1/5 | 217/225 | 3.7 | 1.61e-03 (1.61e-03 to 1.61e-03) | +7.75e-02 | 0/1 | 1.093 | 129 | 0 | 7.5 |
| saturated_masked | `long`: 8 chains, 4000 draws | 1/5 | 221/225 | 3.2 | 6.90e-04 (6.90e-04 to 6.90e-04) | +5.94e-02 | 0/1 | 1.007 | 1080 | 0 | 112.3 |
<!-- louis:end -->

## 12. Numerical error and cost

<!-- numerics:start -->
| cell | association against the oracle, largest | node doubling: objective (nats), largest | node doubling: information over its scale, largest | subjects the quadrature refused, converged fits (unconverged fits) | smallest 1 - rho^2 | fit seconds, median | audit seconds, median |
|---|---:|---:|---:|---:|---:|---:|---:|
| rich_complete | 1.3e-15 | 1.9e-04 | 5.0e-05 | 0 (0) | 0.141 | 0.69 | 5.1 |
| rich_masked | 1.8e-15 | 1.9e-04 | 7.0e-05 | 0 (0) | 0.115 | 0.55 | 5.1 |
| sparse_complete | 1.3e-15 | 4.3e-03 | 9.7e-04 | 0 (0) | 0.118 | 0.63 | 3.5 |
| sparse_masked | 4.4e-15 | 4.2e-03 | 1.0e-03 | 0 (0) | 0.011 | 0.68 | 3.2 |
| noisy_complete | 2.2e-15 | 2.3e-02 | 3.3e-03 | 0 (0) | 0.042 | 0.82 | 16.9 |
| redundant_rich_complete | 8.9e-16 | 2.2e-04 | 3.2e-05 | 0 (0) | 0.307 | 0.48 | 5.2 |
| redundant_sparse_masked | 8.9e-16 | 5.5e-03 | 8.5e-04 | 0 (0) | 0.252 | 0.46 | 3.4 |
| saturated_masked | 3.2e-10 | 2.1e-02 | 1.5e+01 | 42 (2454) | 0.000 | 1.32 | 2.6 |
<!-- numerics:end -->

## Reading the result

The numbers are in the tables above; this section says what they are evidence of, and the renderer
holds the outcome block, not this prose.

- **The summaries are right and coordinate-free.** Production's conditioning and the oracle agree
  to rounding, and the same model in other recorded units or about other references gives the same
  `A` to rounding (G1, G2). A nonlinear change of a covariate's coordinate, a fit stopped early, a
  ridge and a rank truncation each move it, by amounts section 9 states: those are other models,
  estimates and matrices.
- **Association and information are different things, and the designs show it.** `A(S)` at the
  truth is the same in the rich, sparse and noisy cells of one joint covariance, while the spread
  of its estimate and the cost of the covariate mask (section 10, the `mask` figure) are not.
- **Marginal summaries mislead in both directions.** Under the `redundant` covariance the two
  marginal values add to far more than the pair's; under the `moderate` one, where age is a
  suppressor, they add to far less (section 7). The chain rule's increment is the number that
  answers "what does this covariate add".
- **The intervals are close to nominal and the frozen rule still says `no_go`.** Every primary
  association interval covered within the band except one, which covered every replicate: a miss
  on the conservative side of a band that was frozen with both sides. The rule is applied as
  frozen. On the log scale the intervals of a summary near zero undercover (`A(AGE given WT)`
  under the `redundant` covariance), so the identity scale is the one to report if one is.
- **A promise, not a delivery.** The fitted `A(S)` is larger than the log predictive density gain
  its own conditional law delivers on fresh subjects, by more where data are sparse, masked or
  noisy (section 8). That is in-sample optimism, and the fraction explained shares it.
- **The Laplace Hessian is an adequate observed information here.** Its standard errors are
  within a few percent of the exact marginal's in every gated cell (I1 does not hold), so no
  further information metric is needed for these designs. The Laplace *estimate* is another
  matter: it sits a fraction of an exact standard error from the exact likelihood's maximum, more
  in the sparse and noisy cells (section 10). An information metric does not repair an estimate.
- **Louis' identity works on a FREM plan, at a price.** The longer setting is within its own
  reported error of the exact information about as often as it claims; the production default is
  less accurate by several times and cheaper by an order of magnitude (section 11).
- **The stress cell is a boundary, and is reported as one.** With as many records as random
  effects most fits do not converge, the exact information often has no factor, and the oracle's
  quadrature refuses subjects at those points. Every such replicate is in its denominator.

## Limitations

- One response model (one-compartment oral, two effects), two covariates, 100 subjects, Gaussian
  covariate coordinates simulated from the fitted family. Nothing here is evidence about
  misspecified covariate distributions, more effects than a tensor quadrature reaches, or
  categorical and ordinal covariates.
- The masks are fixed and parameter-independent. A missing-at-random mechanism is another
  experiment with its own information, and was not run.
- "Exact" is a Gauss-Hermite quadrature whose node-doubling error is stated per cell (section 12).
  In the rich cells it is far below the Laplace-against-exact differences of section 10. In the
  sparse and noisy cells its largest value over replicates is a third to an eighth of the median
  difference in the information matrix, so those differences are resolved in size and not to
  several digits.
- The exact information is evaluated at the Laplace estimate, not at the exact likelihood's own
  maximum, which no production fitter finds for a FREM plan.
- The expected information of a cell is a Monte Carlo average over the replicates of that cell.

## Recommendation

- **`frem report`: no association section from this study.** The frozen rule gives `no_go`. The
  single miss is over-coverage in one cell; whether that is reason enough to reopen the question
  under a new preregistration is the owner's call, and the prototype
  (`crates/mantra-frem/examples/frem_geometry.rs`) and the oracle stay available for it. If it is
  reopened, the evidence here says: report `A(S)` with its increment over the other covariates and
  the smallest `1 - rho^2`, on the identity scale, beside a statement that it is an in-sample
  quantity.
- **No new information metric for FREM fits.** The observed Laplace Hessian stays the default. The
  Louis information, which this issue lifted to baseline FREM plans, is the opt-in audit, with
  more chains and draws than its default where its error matters.
- **Not scoped here:** a production objective that moves the Laplace estimate toward the exact
  maximum on sparse or noisy FREM data (adaptive quadrature refuses a FREM plan today), and a
  covariate-measurement design criterion built on the masked expected information.

## Figures

<!-- figures:start -->
![Each subset's association across the cells](assets/association.png)

![Coverage of the 95% intervals](assets/coverage.png)

![Laplace standard errors and estimates against the exact likelihood](assets/laplace.png)

![Marginal summaries against the pair](assets/redundancy.png)

![Promised and realized log predictive density gain](assets/log_score.png)

![Production Louis information against the exact one](assets/louis.png)

![What the covariate mask costs each coordinate](assets/mask.png)
<!-- figures:end -->

<!-- evidence-tier: full -->
