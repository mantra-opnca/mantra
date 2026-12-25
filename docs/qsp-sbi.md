# Surrogate screening and simulation-based inference for QSP (issue #329, slice 5, research)

Two research capabilities built on slice 4's virtual patients ([`qsp-vpop.md`](qsp-vpop.md)):

- a cohort screened by surrogates before simulation (`mantra qsp surrogate-cohort`);
- one patient's measurements calibrated by approximate Bayesian computation (`mantra qsp abc`).

Both draw on keyed streams, so their results do not depend on the threads, nor on `--device cuda`
([`execution-contract.md`](execution-contract.md)), which can solve their simulations in batches: the
candidates left to simulate, and ABC proposals drawn ahead. A proposal past a particle's accepted
one is simulated for nothing, and is neither read nor counted. Neither capability is
promoted: the evidence is `validation/qsp_sbi/`, which runs on demand.

| artifact | schema |
|---|---|
| surrogate cohort request | `mantra.qsp-surrogate-cohort-request/v1alpha1` |
| surrogate cohort report | `mantra.qsp-surrogate-cohort-report/v1alpha1` |
| its ledger | `mantra.qsp-cohort-ledger/v1alpha1`, the cohort's own |
| ABC request | `mantra.qsp-abc-request/v1alpha1` |
| ABC report | `mantra.qsp-abc-report/v1alpha1` |

## Surrogate-screened cohorts

`mantra qsp surrogate-cohort MODEL PROTOCOL REQUEST --ledger L` reads a `qsp cohort` request
embedded in its own (`cohort`). Its candidates are the same draws on the same keyed streams.

1. **Pilot.** Candidates `0..pilot` are simulated directly. Each plausibility rule's margin, the
   distance to its nearer bound and negative outside, trains one Gaussian process. The inputs
   are the axes' sampling charts scaled to the unit box; the output is the margin standardized
   over the pilot.
2. **Hold-out.** Candidates `pilot..pilot + holdout` are simulated directly and screened as
   well. The report counts the screen's decisions against the direct truth. The
   `false_reject_rate` is the share of plausible candidates the screen would reject; the
   `false_accept_rate` is the share of implausible ones it would simulate.
3. **The rest.** A candidate inside the support is screened first. It is simulated only where
   every rule's predicted `mean + z sd` is at least zero. Otherwise it is `surrogate_screened`,
   and its row records each rule's predicted mean and standard deviation.

Each process uses:

- a squared-exponential kernel with one length scale per axis;
- a declared nugget relative to the signal variance;
- the signal variance profiled out of the marginal likelihood;
- length scales chosen from a declared grid by coordinate ascent on the profiled likelihood.

The fit is deterministic. Positive definiteness is decided by `mantra_model::cholesky`, and a
grid value whose correlation matrix has no factor is skipped. If none has one, the request is
refused by name.

**What the ledger means.** A `surrogate_screened` candidate was never simulated and is never
accepted, so every accepted VP was simulated directly and held to every rule. The screen saves
simulations. Its false rejections are its cost: where it ran, the accepted VPs under-cover the
plausible region by about the hold-out's false reject rate. The CLI warns when that rate is
positive. A larger `z` simulates more and rejects fewer plausible candidates. The ledger is
`qsp cohort`'s format, so `qsp vpop` weights it as it weights a cohort, reading its accepted rows
only.

## ABC-SMC for one patient

`mantra qsp abc MODEL PROTOCOL MEASUREMENTS REQUEST` calibrates one patient's measurements (one
replicate of each experiment) with the population Monte Carlo sampler of Beaumont, Cornuet,
Marin and Robert (2009).

**Prior.** The prior is the request's axes, each axis's measure restricted to its bounds
independently, together with the request's joint constraints. A proposal outside the support is
counted (`outside_support`) and never simulated.

**Distance.** `scaled_euclidean` is
$d = \sqrt{\sum_r ((\hat y_r - y_r)/s_{e(r)})^2}$ over the observed records, with every scored
endpoint declaring its scale $s_e$ in its own unit. A censored record is refused by name, since
the distance is defined on values. Missing and excluded records are carried, counted by state,
and not scored. A record at a time the protocol does not declare as an output is refused.

**Schedule.**

- `fixed`: strictly decreasing tolerances, one generation each.
- `quantile`: generation 0 draws the prior with no tolerance. Each later tolerance is the
  weighted `alpha` quantile of the previous generation's distances, never below
  `final_tolerance`, and the run stops after the first generation at that floor.

**Generation 0.** Each particle draws prior proposals until one lies within the tolerance, so
every weight is $1/N$.

**Later generations.** A particle picks an ancestor by weight and perturbs it with a Gaussian
in the axes' sampling charts (the logarithm for a log-uniform or log-normal axis). The
Gaussian's covariance is `covariance_scale` times the previous generation's weighted
covariance; Beaumont et al. take twice it. The accepted particle's weight is

$$
w_i \propto \frac{\pi(\theta_i)}{\sum_j w_j^{(t-1)} \, \varphi(\theta_i; \theta_j^{(t-1)}, \Sigma)},
$$

with $\pi$ the prior's density in the same charts. A collapsed population, whose weighted
covariance has no Cholesky factor, is refused by name.

**Failures and budget.**

- A failed simulation is counted by its kind and never accepted.
- A particle that runs out of `max_attempts_per_particle` ends the run at its generation
  (`attempts_exhausted`), and the result is the last completed generation's.

**Streams.** Each proposal is drawn on the keyed stream `(seed, particle, generation/attempt)`,
and a particle's attempts run in order on its own stream.

**The law.** The particles sample `ApproximateBayesianComputationPosterior`: the posterior of the
axes given that the simulated records lie within the final tolerance of the observed ones under
the declared distance. It is not the posterior given the data. With uniform-ball noise of the
tolerance's radius under the distance, it is that model's exact posterior (Wilkinson's reading of
ABC), and otherwise it approaches the posterior only as the tolerance shrinks. It is one patient's
posterior sample, never prevalence weights of a virtual population.

**The report** contains:

- each generation's proposals, support misses, simulations, failures by kind, acceptances and
  effective sample size;
- the final particles with their normalized weights and distances;
- each axis's weighted mean and weighted quantiles at the declared `levels`;
- a posterior predictive check per scored record: the observed value against the weighted
  quantiles of the final particles' accepted simulations.

The quantiles are `mantra_types::quantile::weighted_inverse_cdf`.

## Evidence

- `crates/mantra-qsp/tests/abc.rs`:
  - generation 0 is replayed by hand from the keyed streams, with each proposal simulated by the
    package with its values written into the source;
  - generation 1's weights are recomputed from generation 0's particles by an independent
    formula, to `1e-10`;
  - the quantile schedule;
  - thread invariance;
  - exhaustion and every refusal.
- `crates/mantra-qsp/tests/surrogate.rs`:
  - every ledger row is the plain cohort's row for that candidate or a screened one;
  - the screen's extremes;
  - the hold-out's counts;
  - thread invariance.
- The process's interpolation is a unit test in `surrogate.rs`.
- `validation/qsp_sbi/` (on demand) holds the calibration studies:
  - simulation-based calibration (Talts et al.) of the ABC-SMC sampler on a model with
    uniform-ball noise, where the ABC posterior is exact;
  - the ABC posterior against a grid quadrature of the same target;
  - the surrogate's error rates on a rule whose plausible region is known in closed form.
