# Population priors and maximum a posteriori fitting (issue #202)

Status: decision record, taken with the project owner on 2026-10-28, and implemented as described
(`mantra-fit`'s `population_prior/`, `mantra prior`, `mantra fit --population-prior`). The
*Decision* notes are the owner's choices; every other statement is a derivation or a design rule
this page is the authority for.

```sh
mantra prior check MODEL --request PRIOR.json
mantra fit MODEL EVENTS --population-prior PRIOR.json
mantra prior predictive MODEL EVENTS --request PRIOR.json --replicates 200
mantra prior from-fit BUNDLE --model MODEL --map CL=CL --map V=V \
  --omega ETA_CL,ETA_V=ETA_CL,ETA_V --omega-df 30 --transport chart --data-overlap none --output PRIOR.json
```

A population prior is a declared density `pi(psi)` over a fit's estimated population parameters
`psi` (fixed effects, random-effect covariance parameters, residual parameters). Fitting with one
minimizes

```text
J(psi) = -log L~(D | psi) - log pi(psi)
```

where `L~` is the fit's own declared objective (`LaplaceContinuous`, an adaptive Gauss-Hermite or
expected-curvature marginal approximation, or one of the declared Gaussian laws). The prior is added
**once per fit**, never once per subject, and it is not the latent-effect density `p(eta | Omega)`
that the marginal likelihood already integrates. The minimizer is a maximum a posteriori (MAP)
estimate of the declared posterior `p(psi | D) ∝ L~(D | psi) pi(psi)` with respect to the declared
reference measure (section 2). It is not a posterior mean, it is not a full Bayesian analysis, and
MANTRA makes no compatibility claim with NONMEM's `$PRIOR NWPRI` (section 8 says exactly what is and
is not shared).

The word *prior* alone in this repository means the random effects' prior inside the Laplace term
(`prior_factors.rs`, prior whitening, the conditional-Hessian audit's prior ratio). Everything on
this page is a **population prior**, and the code says `population_prior` throughout.

## 1. What is decided, in one table

| Question | Decision |
|---|---|
| Target | `J = -log L~ - log pi`, the prior once per fit, any declared objective |
| Reference measure | declared per factor, `natural` or `chart`, never defaulted |
| Jacobian | never added because of the optimizer's chart; only a `chart`-measure factor is a density on the chart |
| Where a prior lives | its own analysis-request document `mantra.population-prior/v1alpha1`, referenced by `FitConfig::population_prior` and recorded by digest; never in the model package |
| Scalar families | `normal`, `lognormal`, `student_t`, `beta`, `inverse_gamma` |
| Block families | `multivariate_normal` (fixed effects and residual parameters), `inverse_wishart` (a random-effect covariance unit), `network_roughness` (a network output's curvature over its weights, section 15), `dirichlet` (a mixture's class weights), `ordered_normal` and `latent_loadings` (an ordinal FREM covariate; section 19) |
| Improper | an explicit `flat` factor, recorded; distinct from omission, a broad proper prior and a held parameter |
| Dispersion | exactly one per factor, family-native; a historical SE is a prior SD only by an explicit, recorded choice |
| Common strength control | `precision_multiplier` on Gaussian factors only; no tempering, no power prior |
| Effective sample size | a derived report (information share), never an input |
| Partial covariance | a block over a named subset; never padded; marginal submatrix when taken from a fit |
| Omega information | inverse-Wishart, two named conventions: `nwpri` (Psi = nu Omega_p) and `mode` (Psi = (nu+q+1) M) |
| Held, `same`, tied | a prior on a held parameter or a replica is refused; fixing is `held`, never a tiny SD |
| Uncertainty | the likelihood-only covariance and a separately named `posterior_local`; SIR and dOFV refuse a prior-informed fit |
| Prior from a fit | `mantra prior from-fit` writes a resolved, inspectable prior document from a qualified uncertainty artifact, by digest; Omega's degrees of freedom come from the caller |
| Estimators | every estimator reads a population prior (section 11) |

## 2. The target and its reference measure

A density is a density *with respect to a measure*. `pi(CL) = N(CL; 5, 1)` is a density on the
value `CL`; the same distribution written on `c = log CL` has density `N(e^c; 5, 1) e^c`. A MAP
estimate is the mode of the posterior density, and a mode moves when the measure does: the mode of a
log-normal value is `exp(mu - sigma^2)`, its median `exp(mu)`. Stan states the same choice for its
optimizer (constrained versus unconstrained target, an optional Jacobian; Stan Reference Manual,
*Optimization* [S4]).

**Rule.** Every factor declares `measure`:

- `natural`: the factor is a density on the parameter's own value (Lebesgue measure on the natural
  scale: a clearance, a variance, a proportion).
- `chart`: the factor is a density on the parameter's fit-chart coordinate (`log CL` for a positive
  domain, `logit` for a bounded one, the identity for a real one; `ParameterDomain::chart_name`), and
  the declared chart must be that coordinate's chart, by name.

The optimizer steps in chart coordinates, and **nothing is added because it does**: a natural-measure
factor contributes `-log pi(p(c))` at chart coordinate `c` with `p` the chart's retraction, with no
`log |dp/dc|`. Its gradient and Hessian are the chain rule through `p`
(`dp/dc`, `d2p/dc2` from `ParameterDomain::coordinate_derivatives`):

```text
d/dc   [-log pi(p(c))] = p'(c) g(p)
d2/dc2 [-log pi(p(c))] = p'(c)^2 h(p) + p''(c) g(p)
```

with `g`, `h` the factor's first and second derivatives in its own variable. A chart-measure factor is
the same with `p' = 1, p'' = 0`. The result records each factor's measure, and the objective it
minimized is named `map(<objective>)`.

*Decision (taken): no default measure.* Either default silently picks one of two different estimates.

**Under a posterior sampler (issue #304).** A sampler targets a distribution, not a mode, and a
distribution does not depend on the coordinates it is written in. The NUTS and Metropolis-within-
Gibbs samplers step in the same chart, so they read each factor as the distribution it declared,
written on the chart: a natural-measure factor contributes `-log pi(p(c)) - log |p'(c)|`, and an
inverse-Wishart or a natural-measure `flat` on a covariance unit contributes its density on the
unit's entries minus `q log 2 + sum_j (q - j + 2) c_jj` (1-indexed, with `c_jj` the log-Cholesky
diagonals). A chart-measure factor adds nothing in either case. This is not a Jacobian "because of
the chart": the MAP rule above is unchanged, and a sampler's posterior is the same distribution
whatever chart it steps in. A sampler also refuses three things the MAP fit accepts: a coordinate
no factor covers, a chart-measure `flat` on a covariance unit (improper for a hierarchical
variance, Gelman 2006), and a held cell inside a natural-measure unit
(`population_prior/sampling.rs`; `docs/extended-inference.md` section 1).

**Normalizing constants.** The reported `-log pi` includes every normalizing constant of a proper
factor (and a truncation's normalizer, section 4), so it is a log density, and a comparison of two fits
under the same prior is a comparison of the same function. A `flat` factor contributes zero and makes
the fit's prior **improper**, which the result says. (NONMEM leaves the prior's constant out of the
reported objective unless `PRIORC` is set, NONMEM 7.5.1 guide §I.49 [S8]; MANTRA reports the
likelihood and the prior separately and so has no reason to drop it.)

**What the result reports.** `FitResult.objective` is `J`, the function the fitter minimized. The
`population_prior` section carries `components {likelihood, population_prior, total}`, each factor's
value, the measure of each, the request digest and the information-share diagnostics (section 6).

## 3. Placement: an analysis request, never the model

The prior is a separate, versioned document `mantra.population-prior/v1alpha1` that an analysis
request references (`FitConfig::population_prior`, `mantra fit --population-prior`). The bundle stores
it as an artifact and the result records its digest.

*Decision (taken): no model-level prior defaults.* A prior is knowledge about a study's parameters,
not part of the scientific model: the same model fitted to a new study with a different historical
source needs a different prior, and a prior in the package would change the model's semantic hash
for an analysis choice. Keeping it out preserves the separation of model, data binding, analysis
request and runtime policy (`AGENTS.md`).

Ids are resolved against the **compiled** plan (`ExecutableModelPlan`), never the source graph:
a fixed-effect or residual parameter by its id, a covariance unit by its block id and effects.

## 4. Scalar factors

```json
{"kind": "scalar", "parameter": "CL", "measure": "natural",
 "family": {"kind": "normal", "mean": 5.0, "dispersion": {"historical_se": {"value": 1.0, "as": "prior_sd"}}},
 "support": "truncate_to_parameter_domain"}
```

| Family | Parameters | Variable | Notes |
|---|---|---|---|
| `normal` | `mean`, one dispersion | any | on a bounded natural domain requires `support: truncate_to_parameter_domain` |
| `lognormal` | `mu`, `sigma` (log scale), or `median`, `gsd` | natural, positive domain | never natural-scale moments |
| `student_t` | `nu`, `location`, `scale` | any | `scale` is not an SD; an `sd` is converted only where `nu > 2` |
| `beta` | `alpha`, `beta` | natural, domain `bounded (0, 1)` | |
| `inverse_gamma` | `alpha`, `beta` | natural, positive domain | the one-dimensional inverse-Wishart (section 8) |

The family names and parameter names are the `distribution` library's (`docs/likelihood-library.md`,
Stan names); the population-prior derivatives are their own code with their own reference
(`mantra-reference`'s `population_prior.rs`), since a likelihood family's code is written for an
observation given a prediction.

**Dispersion, exactly one.** A normal factor takes one of `sd`, `variance`, `precision`,
`historical_se {value, as: "prior_sd"}` or `interval {lower, upper, probability}`. The historical-SE
form is the explicit approximation choice the issue asks for: an earlier study's standard error is
used as this prior's standard deviation, and the result records that it was. An interval is a central
quantile interval of the stated probability (symmetric about the mean, refused otherwise) and is
converted by `sd = (upper - lower) / (2 z_{(1+p)/2})`; for a lognormal it is converted on the log
scale. A Student-t `sd` is converted to its scale by `scale = sd sqrt((nu - 2) / nu)` and refused for
`nu <= 2`, where no SD exists.

**Support.** A factor's support must contain the parameter's domain, checked at resolution, so a
value outside support can never be met during a fit: a lognormal, beta or inverse-gamma factor is
natural-measure only and requires a positive (or `(0, 1)`) domain. A natural-measure normal or
Student-t on a domain that is not the real line must declare `support: truncate_to_parameter_domain`;
the factor is then the truncated density, whose normalizer (`Phi(b) - Phi(a)` in standardized units)
is a constant included in the reported value and absent from every derivative.

## 5. Gaussian blocks and partial covariance

```json
{"kind": "multivariate_normal", "parameters": ["CL", "V"], "measure": "chart",
 "charts": ["log_positive", "log_positive"],
 "mean": [1.609, 3.912], "covariance": [[0.04, 0.012], [0.012, 0.0225]]}
```

A block names an ordered subset `S` of fixed-effect and residual ids, a centre `mu_S` and **either**
`covariance` or `precision`, tagged; the numbers never decide which it is. Its penalty is

```text
P_S(x) = 1/2 (A x - mu_S)^T C_S^-1 (A x - mu_S) + 1/2 log|2 pi C_S|
```

with `A` the selector of `S`. Its precision embedded in the whole parameter vector is
`Q_S = A^T C_S^-1 A`, which is rank-deficient over the unselected coordinates: that is the meaning of
a prior on a subset, and nothing is padded. Zero-padding a covariance would declare the omitted
parameters known exactly; a huge variance would be an undocumented approximation; neither is done.
A scalar normal is a block of one. Disjoint blocks are independent *a priori*; the posterior generally
couples them, through the likelihood.

Refused by name, at resolution:

- an unknown id, an id listed twice, a held parameter, or a parameter covered by two factors (a scalar
  and a block, two overlapping blocks): one coordinate, at most one factor;
- a covariance (or precision) that is not symmetric, or not numerically positive definite by
  `mantra_model::cholesky`'s relative pivot test: a singular prior covariance is an exact constraint,
  and a constraint is a held parameter or a model rewrite, never a prior;
- an incomplete table: every cell of `C_S` must be given (an unknown correlation is not a zero
  correlation, and no completion rule is offered);
- a chart-measure block over parameters whose fit charts differ from the declared ones.

**Subsetting a fitted covariance.** A prior on `S` taken from a fit over a larger set `T` uses the
**marginal** covariance `C_SS` (the submatrix of the covariance). The submatrix of the precision,
`(C^-1)_SS`, is the information about `S` *with the rest of `T` known*, a conditional statement that
is generally far tighter; `mantra prior from-fit` takes only the covariance submatrix (section 9).

**Strength.** A Gaussian factor may carry `precision_multiplier w > 0`, which makes its covariance
`C / w`. It is the one common strength control, because for an untruncated Gaussian `C / w` is exact.
It is refused on every other family (its meaning there is family-specific and not the same
operation), and `w = 0` is refused: no factor is the declared form of no information.

*Decision (taken): no tempering and no power prior in v1.* A tempered density `pi^w` is a different
distribution whose propriety, support and measure dependence change with `w`, and discounting a
**historical likelihood** by a power (Ibrahim and Chen 2000 [S6]) is a different operation again,
which needs the historical data. Neither is offered.

## 6. Information share, in place of an effective sample size

A prior's strength is reported, not declared. At the reported point, with `I_D` the likelihood's
metric (the fit's own expected or observed information, named) and `P` the prior's Hessian in the same
chart:

- **information share**: the eigenvalues of `(I_D + P)^-1/2 P (I_D + P)^-1/2`, each in `[0, 1]`, with
  their directions. A direction whose share is above one half is **prior-dominated**: there the
  estimate is stabilized by the prior more than it is identified by the data, and the result names it.
- **subject-equivalent count** per coordinate a factor reaches: the prior's curvature there, `P_jj`,
  over the mean per-subject likelihood information there, `I_jj / N`, i.e. how many subjects of
  *this* data set would carry the same information. Its reference design is this data set, by name.
  A correlated block's cross terms are in the share's directions, not in these counts; a coordinate
  the data carry no information on has no count.

Both are `posterior_local.information_share` in every uncertainty report of a prior-informed fit
(single-level, occasion, group, group chain, group with occasion, and the first-order laws), with
`I_D` named as the report's likelihood block names it, both matrices taken before any ridge
(`mantra_fit::population_prior::information_share`; issue #383). A share is defined only for two
positive semidefinite curvatures: where `I_D + P` has no Cholesky factor, or a share falls outside
`[0, 1]` (the observed Hessian of the likelihood at a MAP point is often indefinite, since the
likelihood is not stationary there, and a natural-measure factor's Hessian in a nonlinear chart can
be too), the share is `unavailable` and names which, and the counts are still given. Under the
expected information (`--metric-operator expected-block-product-information`) the likelihood side is
positive semidefinite by construction.

*Decision (taken): effective sample size is a derived report, never an input.* Morita, Thall and
Müller define a prior's ESS through a reference likelihood and a matching of curvatures [S5]; every
choice in that definition (the reference design, subject versus observation, the baseline prior) is a
modeling decision. The subject-equivalent count above is one such choice, named as such, and it is
not the Morita-Thall-Müller ESS.

## 7. Held, fixed, tied and improper

| State | Meaning | How declared |
|---|---|---|
| omitted | no factor; the parameter's chart coordinate is unpenalized | nothing |
| proper factor | a declared proper density | `scalar`, `multivariate_normal`, `inverse_wishart` |
| flat | an explicitly improper uniform factor on the declared measure; contributes 0 and marks the fit improper | `{"kind": "flat", "parameters": [...], "measure": ...}` |
| roughness without a ridge | a `network_roughness` factor with no `weight_sd`: improper (section 15), marked as `flat` is | `{"kind": "network_roughness", ...}` without `weight_sd` |
| held | the parameter is not estimated | the held request (#199), never a prior |

A prior on a held parameter is refused by name: there is no coordinate for it to act on, and a
"very small SD" in its place is an approximation of `held` the fit would report as information it
does not have. A prior on a `same` replica is refused: the replica has no coordinate of its own, and
its source's prior is counted once (section 8).

## 8. Random-effect covariance: the inverse-Wishart and the NONMEM convention

### The canonical density

For a `q x q` covariance unit `Omega`, the inverse-Wishart with `nu` degrees of freedom and scale
`Psi` (Stan Functions Reference, *Inverse Wishart distribution* [S3]):

```text
p(Omega | nu, Psi) = |Psi|^(nu/2) / (2^(nu q / 2) Gamma_q(nu/2)) |Omega|^-(nu+q+1)/2 exp(-1/2 tr(Psi Omega^-1))
```

proper for `nu > q - 1`. Under this parameterization

| Quantity | Value | Exists for |
|---|---|---|
| mode of `Omega` | `Psi / (nu + q + 1)` | `nu > q - 1` |
| mean of `Omega` | `Psi / (nu - q - 1)` | `nu > q + 1` |
| `E[Omega^-1]^-1` | `Psi / nu` | `nu > q - 1` |
| marginal of a diagonal `omega_jj` | inverse-gamma `((nu - q + 1)/2, Psi_jj/2)` | |
| `q = 1` | inverse-gamma `(nu/2, Psi/2)` on the variance | |

### What NONMEM's NWPRI means by its matrix

NONMEM's help for `NWPRI` says the `$OMEGAP` records give "the mode of the inverse Wishart" and the
degrees of freedom are given per block set [S1, S2]. The arithmetic NONMEM's own guide prescribes does
not fit that word:

- NONMEM 7.5.1's guide, §I.41 *A Note on Setting up Prior Information* [S8], says an inverse-gamma
  prior on a residual variance, with shape `alpha` and rate `beta`, is set by giving `2 alpha` as
  `$SIGMAPD` and `beta / alpha` as `$SIGMA` (the prior matrix). A `1 x 1` inverse-Wishart is the
  inverse-gamma `(nu/2, Psi/2)`, so `nu = 2 alpha` and `Psi = 2 beta = nu (beta/alpha)`:
  **`Psi = nu * Omega_p`**, where `Omega_p` is the prior matrix.
- The same guide gives Karlsson's rule for the degrees of freedom from an earlier estimate,
  `DF = 2 (omega / SE(omega))^2` (or `+ 1`). Under `Psi = nu Omega_p`, the precision `1/omega` has a
  gamma prior with mean `1/Omega_p` and coefficient of variation `sqrt(2/nu)`; the rule is this CV
  matched to the earlier estimate's relative SE.
- Johnston et al. (2024) [S9] set the prior matrix from an expected value by
  `Omega_p = (df - n - 1)/df * E(Omega)`, which is `Psi/nu` with `E(Omega) = Psi/(nu - n - 1)`.

Three independent statements agree on `Psi = nu Omega_p`. Under it `Omega_p = E[Omega^-1]^-1`, the
inverse of the prior's mean precision, and the prior's mode is `nu Omega_p / (nu + q + 1)`, not
`Omega_p`. MANTRA was not able to compare against a NONMEM run (no installation was available), so
this is a derivation from NONMEM's documentation, and **no compatibility is claimed**.

*Decision (taken): one canonical density, two named input conventions.*

```json
{"kind": "inverse_wishart", "block": "iiv", "effects": ["ETA_CL", "ETA_V"],
 "input": {"convention": "nwpri", "omega_p": [[0.09, 0.01], [0.01, 0.04]], "df": 20}}
```

- `nwpri {omega_p, df}`: `Psi = df * omega_p`, NONMEM's arithmetic as derived above. The matrix is
  never called a mode by MANTRA.
- `mode {matrix, df}`: `Psi = (df + q + 1) * matrix`, so the prior's mode is the declared matrix.

`mantra prior check` prints, for each factor, `Psi`, the mode, the mean (or that it does not exist)
and `E[Omega^-1]^-1`, so the two readings of one matrix can be compared before a fit.

NONMEM's flat-prior sentinel, degrees of freedom equal to `-(q + 1)`, makes the density exactly
`|Omega|^0`: flat in `Omega`. MANTRA refuses `df <= q - 1` (improper) by name and points to the
`flat` factor; it never accepts the sentinel as a proper distribution.

### What a unit is

An inverse-Wishart factor targets one **covariance unit**: a set of free effects whose covariance is
estimated in full and has structural zeros to every other effect. That is the free effects of one
level's block (subject level `Omega`, occasion level `Pi`, period level `Rho`, a group tier's
covariance) when it has no structure, or one group of its `BlockDiagonal` structure (a group of
one is a single variance: the inverse-gamma). The free effects are the block's effects without its
held ones and without the replicas of a `same` group, whose source stays in the unit and is counted
once.

A prior on a proper subset of a dense unit is refused by name. The marginal of an inverse-Wishart's
`p x p` sub-block is itself inverse-Wishart with `nu - (q - p)` degrees of freedom, so "an
inverse-Wishart on the sub-block" and "the sub-block of an inverse-Wishart on the unit" are different
priors, and the choice is not made silently. A replica of a `same` group is refused; the source's
factor is counted once, however many replicas mirror it. A held effect has no coordinate and is not
in any unit (#199).

A prior on `Omega` is a prior on the population covariance. It is not another density on each
subject's `eta`, which the Laplace term already carries.

**Residual parameters** take scalar factors on the parameter they are declared as (an SD-declared
`sigma_add` takes a prior on the SD). A variance prior is not converted onto an SD-declared parameter;
`inverse_gamma` on an SD-declared parameter is a prior on the SD, which the factor's `parameter` names.

*Decision (taken): LKJ and separate scale priors are not offered in v1.* Stan recommends decomposing a
covariance into scales and an LKJ correlation for weakly informative priors [S7], and NONMEM's NUTS
offers `OLKJDF` [S8]; an informative prior from an earlier study is the inverse-Wishart's natural use
(it conjugates with the cross products of the effects, as if the earlier study's subjects were added,
NONMEM guide §I.41), which is what this issue asks for. LKJ is the documented alternative.

### Its derivatives in the fit's chart

A fit carries `Omega` by its lower Cholesky factor `L` on the log-Cholesky chart (`c_ii = log L_ii`,
`c_ij = L_ij` below the diagonal). With `P` the Cholesky factor of `Psi` and `X = L^-1 P`:

```text
-log p = (nu + q + 1) sum_i c_ii + 1/2 ||X||_F^2 + const
```

since `log|Omega| = 2 sum_i c_ii` and `tr(Psi Omega^-1) = ||L^-1 P||_F^2`. The log-determinant term
is linear in the chart. No `Omega^-1` is formed (issue #280's rule): `X` comes from one triangular
solve. With `W = X X^T`, the derivative with respect to `L` is `-tril(L^-T W)`, the chart multiplies a
diagonal entry by `L_ii`, and the second directional derivative along `dL, dL'` with `E = L^-1 dL` is
`<E X, E' X> + tr((E'E + E E') W)` plus the diagonal chart term. The optimizer's metric is the
affine-invariant one, `((nu + q + 1)/2) tr(S_c S_e)` with `S_c = L^-1 dOmega_c L^-T`, which is the
Hessian at the factor's own mode and positive definite everywhere (section 10).

## 9. A prior from an earlier fit

`mantra prior from-fit` turns an atomic fit bundle (or a project attempt, by digest) into a resolved
prior document. It never resolves a path during a fit: the fit reads the written document, whose
`provenance` records what it came from.

What it checks and records:

1. the bundle verifies (`verify_run_bundle`: every file's sha256, the manifest); the manifest's sha256,
   the `fit_estimates` and `parameter_uncertainty_report` artifacts' sha256, the engine version, the
   fit's status and convergence, the uncertainty report's qualification, operator, chart, metric outcome
   and ridge;
2. the parameter mapping, declared per parameter (`--map SOURCE=TARGET`, `--omega
   SOURCE_EFFECTS=TARGET_EFFECTS` for a covariance unit), identical names included: matching by name
   alone is not a mapping;
3. the covariance used: `--transport chart` (`gaussian_in_declared_chart`) takes the report's
   **coordinate** covariance and writes a chart-measure Gaussian; it requires every mapped target to
   have the source's chart. `--transport natural` takes the delta-method natural covariance and writes
   a natural-measure Gaussian, recorded as a lossy re-expression (a Gaussian in one chart is not a
   Gaussian in another). The flag is required; `chart` is the recommended one where the charts agree
   (decision D3, section 14: natural transport did not move a sequential fit closer to the pooled one);
4. the **marginal** covariance submatrix of the mapped parameters (section 5);
5. whether the source was itself prior-informed (its result carries a `population_prior`): refused
   unless `--source-posterior-as-prior` declares that its local posterior is the new prior, in which
   case the conversion reads `posterior_local` and records the ancestral prior's digest (and its own
   ancestors') in the provenance, so a reader can see what the new prior already contains;
6. data lineage: the caller declares `--data-overlap none|disjoint-subjects|unknown` (recorded), and a
   source whose events sha256 equals the destination fit's is refused at fit time as detected reuse.
   Equal hashes detect identical files only; a partially overlapping cohort is not detected, and the
   declaration is the caller's statement about it;
7. `--precision-multiplier w` (section 5), recorded;
8. for a covariance unit, the earlier estimate supplies a **centre only**: the caller declares how it
   is read (`--omega-center nwpri` or `mode`) and supplies the degrees of freedom (one `--omega-df`
   per `--omega`). An estimated covariance carries no prior strength of its own; the subject count, the
   shrinkage and a standard error do not determine one. The conversion reports Karlsson's
   `2 (omega/SE)^2` per diagonal as a reference value beside the declared one, and does not apply it:
   the preregistered study's decision D2 (section 14) found it no better than the source's subject
   count, so it is not offered as an input.

Refused, each by name: a bundle that does not verify; a failed fit; a fit with no uncertainty report
(a point estimate alone would be an infinitely informative prior); an unqualified report or one whose
covariance took a ridge, unless `--allow-unqualified` is given (recorded); a mapped parameter the
report has no coordinate for (held, replica); a precision submatrix.

A project's prior is the same document, made from an attempt's run record by the digest of its
uncertainty artifact (`docs/project-contract.md` §11). A warm start (`initialized_from`) is never a
prior.

## 10. Optimizer metric, and what reads the prior's curvature

Every fitter that uses a metric adds the prior's **positive semidefinite** contribution to it:

- a Gaussian factor: its precision pulled back by the chart, `J^T C^-1 J`;
- a scalar factor: `p'(c)^2 [h(p)]_+` (Gauss-Newton);
- an inverse-Wishart: the affine-invariant metric of section 8.

The exact Hessian of `-log pi` (which for a natural-measure factor in a nonlinear chart can be
indefinite) is what a trust region's model Hessian and the saddle audit's `K` add, and what
`posterior_local` adds (section 12). The metric's description in the result names the prior's
contribution.

Collapse and identification diagnostics read the **likelihood** blocks alone: a variance is reported
collapsed where the data do not inform it, whether or not a prior holds it in place, and the
information share (section 6) names the directions the prior holds. A real-domain coordinate the data
carry no information on is not refused when a prior informs it: the MAP is defined there.

## 11. Which estimators read a prior

*Decision (taken): every estimator reads a population prior.*

| Estimator | How the prior enters |
|---|---|
| `rtr`, `rbfgs`, `bfgs`, `lbfgs`, `natural-gradient`, `fisher`, `euclidean`, under `LaplaceContinuous`, AGQ or expected curvature | value, gradient, model Hessian (dense and matrix-free) and metric; acceptance and plateau tests compare `J` |
| saddle audit | `K` includes the prior's exact Hessian; the escape step's decrease is in `J` |
| `joint-simultaneous` (centered and non-centered) | merit, the theta gradient and the theta hub block of the arrow system |
| `gage`, `cma-es`, `multistart`, `ess` | candidates are ranked by `J`; a polish fit reads the same prior |
| `rtr` on an occasion-level plan (the occasion fitter) | value, gradient, Hessian and metric over `[fixed; Omega; Pi; Rho; residual]` |
| `rtr` on a group-, group-chain or group- and occasion-level plan | value, gradient and Hessian of the trust region |
| `FirstOrderGaussianContinuous`, the conditional and prior-moment laws | the law's score and Fisher information gain the prior's gradient and metric |
| `iterative-two-stage` | a MAP-EM: the M-step is the conjugate update of each covered Omega group, `(N S + Psi)/(N + nu + q + 1)`, a penalized GLS for the mu-referenced coefficients (Newton on the GLS quadratic plus the prior, one exact step for a Gaussian on their charts), and the prior in the surrogate `Q`; acceptance compares `LaplaceContinuous` plus the prior. An inverse-Wishart on a unit repeated by `R` `same` replicas is `(N sum_r S_r + Psi)/(N(1 + R) + nu + q + 1)`, each copy a draw; one on a unit of which only a part is repeated has no conjugate update and is refused by name |
| `saem`, `importance-em` | the same MAP M-step on their statistics (issues #54, #304) |
| any of the three on a mixture or a FREM plan (issue #494) | a mixture's weights go to `(n p_k + alpha_k - 1) / (n + sum_k (alpha_k - 1))` under a Dirichlet, `p_k` the subjects' mean class probability, and cell logits to the same term's maximizer under their own factors; an inverse-Wishart over a joint unit takes the conjugate update above. With ordinal covariates, a factor on a covariance, the thresholds or the latent loadings is refused by name: the M-step moves those together by a change of scale the data cannot see and the density can |
| any of these stages on an occasion- or group-level plan (issue #494) | the prior names the package's own effects and blocks, and is read on the coordinates the plan shares with its single-level form |
| `variational` (issue #55) | value and gradient added once to the bound, `map(GaussianVariationalBound)` |
| `importance-sampling` (an evaluation, issue #304) | the prior's value at the point evaluated, added to the estimate and recorded as `map(ImportanceSamplingContinuous)`; nothing moves, so there is no gradient or metric to add |

The experimental entry points that are not catalog optimizers (`fit_rtr_intrinsic_experimental`,
the masked block-diagonal RTR, the fixed-point direction) refuse a prior by name. A fit pipeline
estimates one posterior: its stages may declare no prior (a start for the next) or the same one,
never two different ones.

The likelihood fits refuse an Omega with more free coordinates than the population has subjects
(the likelihood then has an unbounded ascent direction). Under proper inverse-Wishart factors
covering every Omega coordinate the posterior is proper whatever the subject count, and the refusal
does not apply: a prior is the way to fit a covariance a small study cannot estimate alone.

A prior-informed fit's objective decomposition (issue #225, `docs/objective-decomposition.md`)
carries the prior's value at each point as a `population_prior (population)` shared term, so each
point's total is the objective the fit minimized; it belongs to no endpoint and no subject.

## 12. Uncertainty under a prior

A prior-informed fit's uncertainty report carries two covariances, never one relabelled as the other:

- the **likelihood-only** covariance, the existing provider's, evaluated at the MAP point. At a MAP
  the likelihood is not stationary, so the observed-Hessian reference of issue #297 has lost its
  premise; the block is labelled `likelihood_metric_at_population_prior_mode` and is not what
  qualifies the report.
- **`posterior_local`**: the inverse of the likelihood metric plus the prior's exact Hessian, in the
  chart, with its own spectrum and ridge under the #106 rules and its delta-method natural pushforward.
  It is the local Gaussian approximation of the posterior at its mode, labelled as such; it is not
  expected likelihood information and draws are never taken from it.

Because the report is qualified by `posterior_local`, a likelihood metric that factors at no
declared ridge does not take the report with it (issue #383). That happens where a real-domain
coordinate carries exactly no information, which the likelihood's own report refuses rather than
lift with a ridge, or where an observed Hessian at a MAP is indefinite past every ridge. With a
proper prior on that direction the posterior's metric is still factored. The likelihood's matrices
are then named `unavailable` with the factorization's own failure, `metric.log_determinant` is
absent, `metric.values` holds the unregularized likelihood metric, and the diagnostic
`likelihood_metric_unfactored` says that a direction only the prior informs is one the data do
not. A fit with no prior refuses such a metric as before.

SIR, parameter draws and the dOFV check refuse a prior-informed fit by name: their calibration is the
frequentist one for a likelihood ratio, and their draws would be read as posterior samples, which they
are not. The covariate score screen refuses a prior-informed null (a score test is the likelihood's
at the likelihood's own null); model screening runs its own fits, which declare no prior; surface
exploration explores the likelihood surface, and a MAP anchor is a point like any other there. A
project comparison of two fits is eligible only when both declare the same prior digest (or none):
`CheckRule::PopulationPrior`, which gates ranking and uncertainty.

The first-order laws report `posterior_local` beside their own Fisher covariance in the same way
(`FirstOrderUncertainty::posterior_local`).

## 13. Rejected alternatives

| Alternative | Why not |
|---|---|
| A default reference measure | either default silently changes the MAP (section 2) |
| Adding a Jacobian because the optimizer uses a chart | changes the target with an implementation detail (Stan [S4]) |
| Priors in the model package | mixes analysis with model; changes the semantic hash for an analysis choice |
| Inferring covariance versus precision from the numbers | not decidable; a mistake inverts the prior |
| Zero padding, huge variances, covariance completion | false certainty, an undocumented approximation, an undeclared rule |
| Tempering `pi^w`, power priors | different operations, family- and measure-dependent (section 5) |
| ESS as an input | every definition embeds modelling choices (section 6) |
| Calling NWPRI's matrix a mode | NONMEM's own arithmetic says otherwise (section 8) |
| Degrees of freedom from subject count, shrinkage or an SE | an estimate carries no prior strength; the caller declares it |
| An inverse-Wishart on a sub-block of a dense unit | a different prior from the unit's marginal |
| A tiny prior SD for fixing | that is `held` |
| SIR or dOFV on a posterior | frequentist calibration does not transfer |
| LKJ in v1 | not the informative-history use asked for; documented alternative |

## 14. Evidence

`validation/population_prior/` is the evidence: independent densities and derivatives against
`mantra-reference` and a committed SciPy grid, the NWPRI identities, the Gaussian-update oracle on a
linear-Gaussian model where Laplace is exact (every estimator lands on the analytic MAP), the
sequential-equals-pooled identity through a bundle conversion, a refusal table, and a preregistered
simulation study (`PROTOCOL.md`) of consistent, conflicting, sparse, prior-dominated, misspecified and
boundary cases against the unpenalized fit and the naive control of holding parameters at their
historical values.

The study's protocol was frozen at the owner's gate after a pilot on development seeds (with a
`map_full` arm added there, a prior on every population parameter, after the pilot showed sparse
designs failing in every arm), and its held-out phase ran 200 replicates per scenario on a clean
tree. Its three decisions:

- **D1, met.** Where the prior is the distribution the truth is drawn from, `posterior_local`'s 95%
  intervals covered log CL, log V and log Ka at 0.935, 0.925 and 0.935, inside the frozen band
  `[0.92, 0.975]` with every replicate in the denominator. A prior-informed uncertainty report stays
  qualified by `posterior_local`.
- **D2, not met.** On the sequential study, Karlsson's degrees of freedom from study A's standard
  errors left two of the three variances further from the pooled fit than `df = N_A` did (1.16 and
  1.31 times its distance, against a 10% margin). The caller's degrees of freedom stay the only input.
  This is one design (40 rich subjects into 20 sparse ones), not a reproduction of Karlsson's results,
  which were made in NONMEM and were not compared. Since a variance estimated from `N` subjects has a
  standard error near `omega^2 sqrt(2/N)`, the rule gives `df` near `N` on average, so the two arms
  carried nearly the same prior and the rule added only its estimate's noise, largest on the variance
  the data inform least (Ka).
- **D3, not met.** Natural transport was not closer to the pooled fit than chart transport (they
  differ by under 0.002 on every log fixed effect). `--transport` stays required.

Beside them: a prior on the fixed effects alone does not rescue a design that cannot identify the
variances (the sparse design's MAP fit converged in 85 of 200 replicates, the unpenalized fit in 33),
while a prior on every population parameter converged in all 200; and an inverse-Wishart whose mode
sits away from a near-zero variance holds the estimate off the boundary, as it says it will.
`validation/population_prior/README.md` section 7 has the tables, and its verify script recomputes
every statement here from the held-out report.

## 15. A network roughness factor (issue #103)

A weight penalty, `normal(0, s)` on every weight of a network, shrinks the learned function toward
the network's output at zero weights, a constant. `validation/neural_scenarios` Stage A measured
what that costs: a tight penalty is as steady over data sets as the mechanistic model but holds the
learned clearance curve 30 to 55% off where the truth bends, the same at every width, and a loose
one removes the bias at two to six times the spread. A roughness factor penalizes the function
instead of its weights:

```text
R(W) = (1 / (2 tau^2)) sum_lines int (d2t/du2)^2 du  [+ sum_i w_i^2 / (2 weight_sd^2) + ln(weight_sd sqrt(2 pi))]
```

`t` is the declared output's transform value (the output is `offset + scale * t`) and `u` the
network's own input coordinate `(x - center) / scale` of the line's input, so `tau` is
dimensionless. Its null space is the functions linear along each line, toward which it shrinks, in
place of a constant.

```json
{"kind": "network_roughness", "network": "EFF", "output": "EFFECT",
 "lines": [{"input": "CRCL", "from": 30, "to": 100, "points": 21, "at": {"WT": 70}},
           {"input": "WT", "from": 45, "to": 110, "points": 21}],
 "tau": 0.3, "weight_sd": 3}
```

- **Lines.** Each line varies one input from `from` to `to` (in the input's unit); every other
  input sits at its `at` value or, absent there, its center. Only second derivatives along the
  lines are penalized; mixed partials are not. The integral is composite Simpson on `points` equally
  spaced nodes (odd, at least 5), declared, since the rule changes the number.
- **Coordinates and measure.** The factor's coordinates are the network's free weights, all on the
  identity chart of the real line, where the natural and chart measures coincide; it declares no
  `measure`. A held weight and a frozen constant enter at their values; a weight that fills two
  slots sums both. A scalar or Gaussian factor on one of its weights is refused (one coordinate, one
  factor): its ridge is `weight_sd`, inside the factor.
- **Derivatives.** `t''` and its derivative in every weight at a node are one forward and one
  reverse sweep of the network on a second-order jet in `u` (`mantra_model::networks::
  transform_curvature`); a column of the exact Hessian is the same sweeps on a tangent of that jet
  with the weights carried on it (`transform_curvature_along`). The metric (section 10) is the
  Gauss-Newton part, `sum w_k J_k J_k^T / tau^2` plus the ridge's precision. Nothing is
  approximated but the declared integral. A fitter that asks only for the value or gradient never
  pays for the Hessian.
- **Normalization and propriety.** A roughness has no known normalizer: its factor value is
  recorded `normalized: false`, a value up to a constant, which moves no estimate. Without
  `weight_sd` it is improper (a saturated unit has no roughness, so the weights can run to infinity
  at no cost): the fit is marked improper, as under a `flat` factor, and the posterior samplers refuse
  it by name. `mantra prior predictive` refuses any roughness factor (it has no exact draws), and
  `mantra prior from-fit` never writes one.
- **Uncertainty.** A report conditional on the weights (the network default) holds every weight,
  where the factor is a constant.
- **Parallel invariance.** The factor is evaluated serially, line by line, node by node and slot by
  slot, outside every parallel region and likelihood cache;
  `crates/mantra-fit/tests/network_parallel_invariance.rs` fits under it at 1, 2 and 8 threads to
  the same bytes.

`mantra-reference`'s `networks.rs` carries `(z, z', z'')` through the layers by hand with its own
Simpson rule; production agrees with it to `1e-12` and with its central differences, and the
mutations it is meant to catch (a trapezoid rule, no conversion to `u`, a held weight read as zero,
a shared weight's second slot dropped) each fail a test. Whether a roughness removes Stage A's bias
without its spread is `validation/neural_roughness`: it does not, at any `tau` from 1 to 0.03 and any
width from 3 to 10 (the spread stays two to seven times the mechanistic model's at the median grid
point), so no `tau` is recommended.

## 16. Grouped shrinkage factors (issue #379)

`regularized_horseshoe` and `bayesian_group_lasso` put a scale mixture of normals over declared
groups of real-domain coefficients. Each carries hyperparameters of its own (a global and local
scales, a slab, a rate), whose laws are declared and never defaulted: half-Cauchy, half-Student-t,
half-normal, exponential, lognormal, gamma, inverse-gamma, or a fixed constant.

Such a factor is **hierarchical**, and differs from every other factor here in one respect: only
a posterior sampler reads it. Every fitter that reports a point refuses it by name, as do `prior
from-fit` and a prior's term at a point, since the joint density of coefficients and scales has no
proper mode. `prior check` reports the declaration, and `prior predictive` draws from it exactly.
The factors of this document on other parameters are declared beside it as usual.

The declarations, the samplers' treatment, and the route from PostRe are
`docs/bayesian-covariate-search.md`. The penalized group LASSO (`--optimizer group-lasso`,
`docs/group-lasso.md`) refuses a population prior.

## 17. Prior policies (issue #383)

`mantra prior policy BASE --request POLICY --model MODEL` derives a declared prior from a base
prior by a `mantra.prior-policy/v1alpha1` request: ordered steps, each recorded in the result's
`policy` with the base's digest (`population_prior::apply_prior_policy`). The result keeps the
base's `provenance`, so a prior made from a fit still refuses the events it was made from. A
changed policy is a new declared analysis. It is never a likelihood comparable to the base's
merely because both read the same data.

| Step | What it answers | What it does |
|---|---|---|
| `retain` | The external evidence as declared | Nothing |
| `weaken` | The same belief held less firmly on some coordinates | Multiplies each named coordinate's marginal precision by `precision_multiplier` in $(0, 1)$, as $D C D$ with $D_{kk} = w^{-1/2}$, every correlation kept. A non-Gaussian factor is refused, so restate it by hand |
| `release` | No external belief about these parameters | Removes them. A Gaussian keeps the marginal of the rest, the covariance's sub-block, never the precision's sub-block, which would condition the rest on the released coordinate |
| `proper_weak_target` | A deliberately weak, proper belief about a target effect | Adds proper normal factors on parameters no factor covers. A covered one is refused (release it first), so nothing is counted twice |
| `skeptical_deviation` | A departure from an established relationship | Adds `normal(0, sd)` on a deviation parameter's own value. The reference relationship it departs from stays as declared |
| `hold` | The coefficient taken as known | Releases the parameters and writes a held-parameter request (`--held-output`), never a tiny SD |
| `recenter` | The same model with a covariate's reference moved | For a power (or exponential) covariate model, `t' = t + shift * b` on the chart, `shift = ln(new/old)`: a Gaussian over `(t, b)` maps to mean $A m$ and covariance $A C A^T$ with $A = I + \text{shift}\, e_t e_b^T$. Independent normals are merged into the correlated Gaussian the map makes. A natural-measure factor is refused, because the map is linear only on the chart. A typical value with a prior over an unpenalized coefficient is refused too: it would have no proper recentred prior |

The result is checked against `--model` with the analysis's held set and the policy's held
set together.

Two estimated coefficients on one predictor, such as a reference exponent and a deviation both
multiplying `log(WT/70)`, identify only their sum. `population_prior::structural_redundancies`
finds such a pair. At every subject of the events, a chart step in either coordinate gives the
same individual parameters, and the step moves some of them. This is a test of the model's
structure at those subjects, never a rank decision on an information. A prior-informed design
refuses such a pair by name when no curved factor restricts either coefficient: nothing would
identify the split. When one is restricted, the design evaluates the pair and lists it in
`prior_split` (`docs/experimental-design.md`). This is what a reference relationship beside a
skeptical deviation declares. The split is then the prior's, and the listing keeps its curvature
from being read as the data's identification. The historical uncertainty is counted once: in the
reference's factor, never again in the deviation's.

## 18. Prior-aware design and discrimination: what each provider reads (issue #383)

The prior-aware consumers of issue #383, each against what it accepts and what it refuses by name.
A combination absent from a row's "accepts" column is refused. Nothing falls back from sampling to a
MAP, or from an unsupported operator or objective to Laplace. A request with no prior is unchanged
in every row. The tests named in the last column hold each cell. Unless a path is given, they are
`crates/mantra-design/tests/analysis_prior.rs`, `crates/mantra-discrimination/tests/map_objective.rs`,
`crates/mantra-fit/tests/{prior_policy,information_share,prior_rescued_uncertainty}.rs` and
`crates/mantra-cli/tests/population_prior_cli.rs`.

| Provider | Accepts | Refuses by name | Held by |
|---|---|---|---|
| Design criterion `Q = I_L + P_A` (`analysis_prior`, `docs/experimental-design.md`) | operators `laplace_expected` and `first_order_fisher_rao`; scalar and Gaussian-block factors on either measure, inverse-Wishart and flat factors; a world whose prior curvature is indefinite is reported not evaluable, never ridged | the eta-zero FIM; hierarchical shrinkage factors (no mode); a factor on a coordinate the operator does not carry (a network's conditional weights); two fixed effects that enter every subject identically with neither restricted by a curved factor (a restricted pair is evaluated and listed in `prior_split`); record families and latent structures the operator itself refuses (first order: censored records) | `the_criterion_reads_...`, `the_laplace_expected_operator_carries_...`, `the_eta_zero_fim_refuses_...`, `an_indefinite_prior_curvature_...`, `a_hierarchical_shrinkage_prior_is_refused_...`, `two_coefficients_the_data_identify_only_as_a_product_...` |
| Simulation-estimation MAP fits (`simulation_estimation` with `analysis_prior`) | `map(LaplaceContinuous)` by `rtr`; standard errors from a qualified `posterior_local`; a likelihood metric that factors at no ridge leaves `posterior_local` standing (section 12) | hierarchical factors; a prior that does not resolve against the truth plan; an improper or undrawable `generating_prior`, before any replicate | `simulation_estimation_fits_map_estimates_...`, `a_generating_prior_draws_...`, `an_improper_generating_prior_...`, `prior_rescued_uncertainty.rs` |
| Posterior decision, local Gaussian (`simulation_estimation.decision`) | targets `coordinate` (a fixed effect), `parameter_contrast` (declared covariate profiles, extrapolation listed) and `metric_contrast`; a replicate with an unqualified `posterior_local` is `no_posterior` in the denominator | no analysis prior; `probability` outside (0, 1); fewer than 100 draws; a negative or non-finite margin; a coordinate that is not a fixed effect | `a_posterior_decision_reads_the_local_gaussian_...`, `a_covariate_contrast_the_data_do_not_inform_...` |
| Fixed-design posterior study (`simulation_estimation.posterior_sampling`, `posterior_sampler`) | `nuts` or `metropolis-gibbs`, declared, on `BayesianJointContinuous` within the sampler's envelope (`docs/posterior-sampling.md`); qualified samples only are scored, and the rest stay in the denominator | no analysis prior; rules with no sampler, a sampler with no rules, the other sampler's settings; a population coordinate no factor covers, refused once before any replicate; everything the sampler refuses (a nonnegative parameter on the square chart, an Omega relation); hierarchical factors, which the replicates' MAP fits refuse | `a_fixed_design_posterior_study_...`, `a_posterior_study_by_metropolis_gibbs_...`, `a_posterior_studys_sampler_is_declared_...`, `a_posterior_study_needs_the_analysis_prior` |
| Discrimination `map_objective_difference` (`fit.population_prior`, `docs/model-discrimination.md`) | both models under a prior; empirical thresholds; fixed thresholds when every factor is normalized | one model without a prior; a likelihood statistic of fits under priors; a nominal reference; a fixed threshold with a flat or network-roughness factor; `distinguishable_above`; hierarchical factors; the geometry, mapped and parametric accelerators; a prior made from the same events (`refuse_reused_events`) | `the_request_refuses_what_a_map_comparison_cannot_mean`, `the_accelerators_refuse_fits_under_a_prior`, `a_study_calibrates_the_map_statistic_empirically` |
| Prior policies (`mantra prior policy`, section 17) | retain, weaken, release, proper weak target, skeptical deviation, hold, recenter on the chart measure | weakening or releasing a parameter no factor covers, or a factor that is not an untruncated Gaussian; a multiplier outside (0, 1); an added factor on a covered parameter; recentering a typical value whose coefficient has no factor, or a prior on the natural measure; a parameter held twice; `--held-output` without a hold step, and a hold without it | `prior_policy.rs`, `prior_policy_derives_a_recorded_prior_...` |
| Information share (section 6) | a positive-definite `I_D` and prior curvature | an indefinite either: the share is unavailable by name, never clipped | `information_share.rs` |


## 19. FREM blocks and mixture weights (issue #494)

A FREM plan and a population mixture have population coordinates that are neither fixed effects nor a
response covariance. Each has a factor:

| Coordinates | Factor |
|---|---|
| A continuous covariate's mean; a level shift; an ordinal covariate's **first** threshold; a cell logit | `scalar` or `multivariate_normal` on the declared parameter |
| The joint covariance of response effects and continuous covariates | `inverse_wishart` or `flat` whose `effects` name both, as the FREM block does |
| All thresholds of one ordinal covariate | `ordered_normal` |
| An ordinal covariate's latent row of the joint factor | `latent_loadings` |
| A mixture's fitted class weights | `dirichlet` |

**The joint covariance.** An inverse-Wishart covers a whole unit: every response effect and continuous
covariate the block's structure puts together. A part of one is refused, because the inverse-Wishart
on a part of a dense unit is another prior. The unit's log-Cholesky coordinates are Omega's for the
response rows and the FREM block's for the covariates'; the density is section 8's, unchanged.

**`ordered_normal`** names every threshold of one covariate in order, with a mean and an SD each:

$$
p(\tau) \propto \prod_t \mathrm{N}(\tau_t \mid m_t, s_t^2) \quad \text{where } \tau_1 < \tau_2 < \cdots .
$$

It is a density on the thresholds. A sampler adds the Jacobian of the chart they are fitted on,
$\tau_1$ and the logs of the gaps. The constant of the ordering is not computed for two thresholds or
more: it moves no estimate and no draw, and the factor is recorded as not normalized.

**`latent_loadings`** puts `normal(0, sd)` on the entries of each named latent row left of its diagonal,
which is one. An entry is the latent coordinate's regression coefficient on a standardized effect or
covariate before it, so `sd` is in units of the latent residual SD, and the implied correlation
$\ell / \sqrt{1 + \ell' \ell}$ stays inside $(-1, 1)$ at any value.

**`dirichlet`** gives one concentration to each class by its id:

$$
p(\pi) = \frac{\Gamma(\sum_k \alpha_k)}{\prod_k \Gamma(\alpha_k)} \prod_k \pi_k^{\alpha_k - 1} .
$$

It is a density on the weights. It is refused where the weights are declared rather than fitted, and for
a FREM block's cell table, whose probabilities have declared logits that take a `scalar` factor each.

```json
{"kind": "dirichlet", "concentration": {"SLOW": 2, "FAST": 2}}
{"kind": "ordered_normal", "parameters": ["TAU_1", "TAU_2"], "mean": [-0.5, 0.5], "sd": [1, 1]}
{"kind": "latent_loadings", "effects": ["L_SEVERITY"], "sd": 1}
```

`crates/mantra-fit/src/population_prior/ordered_normal.rs` holds the derivatives of the two new
densities to differences, and `crates/mantra-fit/tests/posterior_layers.rs` the whole posterior's.

## References

- **[S1]** NONMEM, *NWPRI* help entry. <https://nmhelp.tingjieguo.com/nwpri>
- **[S2]** NONMEM, `$OMEGAP`, `$OMEGAPD` help entries. <https://nmhelp.tingjieguo.com/%24omegap>
- **[S3]** Stan Functions Reference, *Covariance matrix distributions*.
  <https://mc-stan.org/docs/functions-reference/covariance_matrix_distributions.html>
- **[S4]** Stan Reference Manual, *Optimization*. <https://mc-stan.org/docs/reference-manual/optimization.html>
- **[S5]** Morita S, Thall PF, Müller P. Determining the effective sample size of a parametric prior.
  *Biometrics* 2008;64(2):595-602.
- **[S6]** Ibrahim JG, Chen MH. Power prior distributions for regression models. *Statistical Science*
  2000;15(1):46-60.
- **[S7]** Stan User's Guide, *Regression models*, multivariate hierarchical priors.
  <https://mc-stan.org/docs/stan-users-guide/regression.html>
- **[S8]** Bauer RJ. *NONMEM Users Guide: Introduction to NONMEM 7.5.1*, §I.41 *A Note on Setting up
  Prior Information*, §I.49 *Options to Include Various Constants to the Objective Function* (`PRIORC`). <https://nmhelp.tingjieguo.com/guides/intro7.pdf>
- **[S9]** Johnston CK, Waterhouse T, Wiens M, Mondick J, French J, Gillespie WR. Bayesian
  estimation in NONMEM. *CPT: Pharmacometrics & Systems Pharmacology* 2024;13(2):192-207.
  <https://doi.org/10.1002/psp4.13088>
