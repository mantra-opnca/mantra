# Posterior sampling (issue #304)

`--optimizer nuts|metropolis-gibbs --population-objective bayesian-joint-continuous
--population-prior PRIOR.json --sampling-request RULES.json` (`mantra_fit::fit_posterior_sampling`,
`FitConfig::posterior_sampling`, `mantra fit-pipeline`). The design and its sources are in
[`extended-inference.md`](extended-inference.md) section 5. This page says what the stage does,
what it reports and what it refuses.

The stage samples `BayesianJointContinuous`: the joint posterior of the population parameters and
every subject's random effects under a declared population prior
([`population-priors.md`](population-priors.md)). It returns draws, never an estimate. It is opt-in,
never `converged`, and never authoritative in a pipeline. NONMEM's `BAYES` and Stan's NUTS are
references for what the kernels are; no compatibility with any tool is claimed.

## The two samplers

Both samplers sample one target, written on the state each one steps in
(`posterior_sampling::target`):

- **`nuts`.** The no-U-turn sampler (Stan's algorithm: multinomial trees, the generalized U-turn
  criterion, dual averaging and a windowed diagonal metric) on the non-centred state: chart
  coordinates `c` and each subject's `w_i ~ N(0, I)`, with `eta_i = B(c) w_i`. Every leapfrog step
  evaluates every subject's observation term and its gradient.
- **`metropolis-gibbs`.** Metropolis-within-Gibbs on the centred state `(c, eta)`, in sweeps:
  - each subject's effects by the conditional chains' kernels;
  - Omega by an exact inverse-Wishart draw where the prior allows one, otherwise by a walk;
  - mu-referenced coefficients by the shear that holds every individual parameter fixed. On a FREM
    plan, a population mixture or a plan whose records read a free `omega` cell, a fixed effect that is
    not mu-referenced alike for everyone moves each subject's effects with it, along that subject's
    mode sensitivity at the start: a volume-preserving move fixed before the first draw;
  - every other coordinate by an adaptive walk.

  It evaluates one subject's term per subject proposal, and every subject's per proposal of a
  walk on the population coordinates other than Omega's and after each move of Omega or of the
  mu-referenced coefficients. A walk on a residual parameter scores predictions already held.

**Choosing one (decided at gate GB).** Neither is a default: the request names one.
- **`metropolis-gibbs` first, where its exact blocks apply.** That is where the random effects are
  mu-referenced and Omega has an inverse-Wishart prior. On both fixtures of
  `validation/posterior_sampling` it gives 5 to 8 times NUTS's effective draws per second. It samples
  the centred state, where NUTS's non-centred state diverges on informative data.
- **`nuts` otherwise.** It needs neither structure, and its cost per effective draw depends less on
  how the model is parameterized.
- **Both are calibrated** (`validation/posterior_sbc`) **and agree with Stan**
  (`validation/posterior_stan`).
- **Divergences after warm-up.** On the same non-centred posterior, Stan diverges on the same
  datasets. A higher `nuts.target_acceptance` (0.95 rather than 0.8) removed nearly all of them in
  both programs, for about 25% more gradients per draw; the unqualification reason names it. No
  centred NUTS is built.

Each chain runs on the execution layer's chain axis (`mantra_exec::Axis::Chain`). Each adapts on
its own streams during warm-up only, and shares nothing with another chain. The result is the same
bits at every thread count, interrupted and resumed or not.

With `--lanes 2|4|8` (`RuntimePolicy.lanes`, issue #362), a NUTS gradient takes every subject's
first-order engine pass in one batch. Subjects of one record count under a kernel with a lane
form share a lane pass (`mantra_engine::lane_passes::observation_nll_joint_gradients`), and every
other subject is taken per subject. Lanes never change a draw. The result's `lanes` entry says how
many passes were offered and how many a lane pass took, and depends on the thread count.
Metropolis-within-Gibbs takes no gradient, so it offers none. On the calibration posterior, lanes
save about 7% of a gradient (`validation/first_order_cost/`), since that posterior's six-record
kernel is a small part of a gradient.

With `--ode-gradient checkpointed_adjoint` (issue #480) a NUTS gradient of a plan with random
effects takes each subject's observation term and gradient by one forward solve and one backward
sweep (`mantra_information::subject_gradient`, the route the variational stage reads), where the
default takes forward sensitivities. It is declared, never chosen: the two agree to the solver's
tolerance and not to the bit, so the draws are another run's, and the result's `execution` names
the route. On the myelosuppression example (24 subjects, 4 chains, 40 warm-up and 20 retained
draws) the two runs counted the same divergences, failed transitions and subject passes and their
R-hat values agreed to three digits. Its cost does not grow with the number of parameters, so it
is for a network's weights: on a 125-weight network it took a seventeenth of the forward route's
time at 8 subjects and a ninth at 64 (20 threads, `docs/accelerator-followup/README.md`), and with
ten coordinates 1.3 to 2.4 times the forward route's. It needs a `generic_ode` plan the checkpointed adjoint covers
(`docs/execution-contract.md`, "The checkpointed adjoint gradient"), and is what `--device cuda`
takes for `nuts`: there the first-order method is `tsit45_jet` or `vern7_jet`, the chains' subjects
go to the device together, and the draws are the bytes of the same route on the threads.

## The request

`PosteriorSamplingPolicy`. Every field has a default, so a request names only what it changes.

| Field | Default | Meaning |
|---|---|---|
| `seed` | 20261304 | the master seed of every chain's streams |
| `chains` | 4 | chains, each on its own streams |
| `warmup` | 1000 | adapted transitions per chain, kept out of every summary |
| `draws` | 1000 | retained transitions per chain (at least 4) |
| `start` | `{"kind": "package", "jitter": 0.2}` | where each chain starts |
| `retain_latent` | false | whether each draw keeps every subject's `eta` |
| `output_model` | `start` | the model the stage reports |
| `qualification` | R-hat 1.01, ESS 100 per chain, 0 divergences | when a run is qualified |
| `nuts` | Stan's defaults | `NutsSettings`; refused for `metropolis-gibbs` |
| `metropolis_gibbs` | defaults | `GibbsSettings`; refused for `nuts` |

**Starts.**
- `package`: the package's point, with every subject's effects at its conditional mode there. The
  modes come from one production Laplace evaluation, taken into each sampler's coordinates
  (`MovingBasis::latent_mode`). Each chain's population coordinates are then moved by a uniform
  draw in `[-jitter, jitter]` chart units, keyed `(seed, "posterior-start/v1", chain)`. A subject
  with no mode starts at its prior mean and is named in `start.subjects_at_prior_mean`.
- `prior`: one draw of the population prior per chain (the prior-predictive draws, keyed by the
  chain), with every subject's effects at the prior mean. The prior must be proper. Rejected draws
  are counted in `start.prior_rejections`.

**Output model.** A posterior sample has no point estimate. The stage's `model`, which a following
pipeline stage transfers from, is its start, unless the request declares `posterior_mean` or
`posterior_median`: each chart coordinate's mean or median over the retained draws of every chain.
A declared summary is named in the boundary diagnostics as a summary, not an estimate.

## The result

`StagePayload::PosteriorSample`, a `PosteriorSampleResult`:

- **`coordinates`.** Per chart coordinate (in the closures' theta order), over the retained draws:
  - the mean and standard deviation, with their Monte Carlo errors;
  - the 5%, 50% and 95% quantiles (Hyndman and Fan's type 7), each with its Monte Carlo error;
  - rank-normalized split R-hat, and bulk and tail ESS (`mantra_engine::chain_diagnostics`, pinned
    to R `posterior` 1.7.0).
- **`natural`.** The same per natural parameter (every fixed effect, residual parameter and Omega
  cell), computed from the draws mapped one by one. A natural mean is the mean of the natural
  values, never the chart mean mapped; for a one-to-one coordinate a natural quantile agrees with
  the mapped chart quantile up to the interpolation between neighbouring draws.
- **`potential`.** The potential's parts (negative log densities) over the draws: `likelihood` (the observation terms),
  `latent` (the effects' density on the sampler's state), `prior`, `jacobian` (each natural-measure
  factor's) and `total`.
- **`chains`.** Per chain, by sampler, with warm-up and sampling apart:
  - `nuts`: divergences, failed transitions by reason, depth saturations, the mean acceptance and
    depth, leapfrog steps, E-BFMI, and the step size and metric the warm-up ended with;
  - `metropolis-gibbs`: proposals, acceptances, failures and rejections of zero density
    (`zero_density`, omitted where none) per block, exact inverse-Wishart draws, the walks' adapted
    scales, and the first failure of each block and subject, warm-up and sampling apart.
- **`counts`.** The totals, and the cost in subject passes (`gradient` for NUTS, `value` for
  Metropolis-within-Gibbs, whose subject passes are the terms it evaluates, held predictions
  scored included). It is the unit `validation/posterior_sampling` reads effective sample
  sizes against. A stage's `cost.objective_evaluations` is these passes over the subjects.
  Results written before issue #480's correction hold smaller Gibbs counts in both fields
  (`warmup_subject_passes` and `sampling_subject_passes` here, and that cost): they left out the
  reading of every subject after each move of Omega, and counted a proposal of the mu-referenced
  coefficients whether or not it was read. The sampler and its draws did not change, only the count.
  The full tier of `validation/posterior_sampling` keeps the old Gibbs counts until its next
  on-demand run; its smoke tier has the new ones.
- **`qualification`.** `qualified` and every reason it is not:
  - a coordinate whose R-hat is above the rule or undefined;
  - a coordinate whose bulk or tail ESS is below the rule's per-chain figure times the chains;
  - any numerically failed gradient or proposal after warm-up;
  - divergences after warm-up above the rule.

  A failure in warm-up or in the step-size heuristic is counted (`warmup_failed_transitions`,
  `warmup_failed_proposals`, `heuristic_failures`) and named in the boundary diagnostics, and does
  not unqualify the run. Warm-up only chooses the step size, metric and walk scales, and the kernel
  keeps the target at any of them, so a failure there cannot reach a retained draw (decided at gate
  GB).

### Looking at the chains

`mantra plot posterior-trace` (issue #487) draws one coordinate's retained draws in draw order, a
line per chain, from a stage result with its draws inline, a stage result beside its draws artifact,
or a run bundle. The draws are read under their recorded digest, and changed draws are refused. Two
samplers of one posterior, drawn on one scale by giving both the same limits:

```sh
mantra fit model.json events.json --optimizer nuts \
  --population-objective bayesian-joint-continuous \
  --population-prior prior.json --sampling-request sampling.json --output nuts.json
mantra fit model.json events.json --optimizer metropolis-gibbs \
  --population-objective bayesian-joint-continuous \
  --population-prior prior.json --sampling-request sampling.json --output gibbs.json
for sampler in nuts gibbs; do
  mantra plot posterior-trace $sampler.json --coordinate CL --transform natural \
    --label "Clearance (L/h)" --y-min 3.5 --y-max 7 --output $sampler.trace.json
  mantra plot render $sampler.trace.json --format svg --output $sampler.trace.svg
done
```

- `--coordinate` names what the model declares: a parameter by its id (`CL`), or `variance(EFFECT)`,
  `factor(EFFECT, EFFECT)` or `weight(CLASS)`. A hierarchical prior's hyperparameter is
  `--hyperparameter`, by the name the result lists under `auxiliary`.
- `--transform natural` draws the model's own number by the coordinate's declared inverse: a
  clearance from its logarithm, a fraction from its logit. `exp` is an exponential whatever the
  coordinate is, and nothing is read from how a name is spelled.
- The split R-hat and the bulk and tail ESS on the figure are the result's own, of the coordinate
  the sampler stepped in, and are named by it when the draws are drawn on another scale.
- Warm-up is not retained, so it is not drawn. An unqualified run is drawn, marked NOT QUALIFIED
  with the reasons that name the coordinate and the count of the others.
- Draws outside `--y-min` and `--y-max` are counted on the figure.

  A point of zero density is not a failure (decided at gate GB). That includes a record refused for
  zero residual variance (issue #312) whose observation lies outside its model there, the point
  mass at a zero prediction or a Gaussian narrower than `1e-8` of the observation's distance from
  it (`mantra_engine::zero_variance::is_zero_density`). A proportional or power error far in the
  tail reaches it: a prediction near `1e-200` squares its standard deviation to zero, and further
  out the prediction itself rounds to zero. So does a sample that falls inside an estimated lag.
  `metropolis-gibbs` rejects such a proposal and counts it as `zero_density`. `nuts` gives the
  state an infinite potential, which ends the trajectory as a divergence, as Stan ends one at a log
  density of minus infinity. An observation at its own prediction (0 at a zero prediction), a
  censored or aggregate record, and every other evaluation failure stay failures. A chain cannot
  start at a point of zero density. Outside the samplers, #312's refusal is unchanged.

  A failed or unqualified chain stays in every count, and chains are never selected. E-BFMI below
  0.3 and depth saturations are flagged in the boundary diagnostics.
- **`posterior_mean_observation_term`.** `E[sum_i obs_i]`, half the posterior mean deviance up to
  a constant. The stage header reports it as the stage's objective. It compares with no other
  stage's.
- **`draws_artifact` and `draws`.** Every retained draw in chain order: its chain, index,
  population chart coordinates, the potential's parts and, under `retain_latent`, every subject's
  `eta` (NUTS's `w` mapped through `B(c)` at the draw).
  - The draws are NDJSON (`mantra.posterior-draws/v1alpha1`). The first line is a header naming
    the coordinates, effects and subjects; then there is one draw per line. `draws_artifact` records
    its SHA-256.
  - `mantra fit --bundle` and `mantra fit-pipeline --bundle` move the draws out of the result into
    an artifact (`posterior-draws.ndjson`, in a pipeline `stage-<id>-posterior-draws.ndjson`), kind
    `posterior_draws`, checked against the recorded digest.
  - Without a bundle, the draws stay in the result.

The header says `converged: false` and `terminal_reason` `schedule_completed_qualified` or
`schedule_completed_unqualified`. A bundle is `success` only for a qualified sample.

## Posterior predictive simulation

`mantra simulate MODEL EVENTS --posterior-sample SAMPLE [--posterior-subjects new|sampled]
[--posterior-thin K]` (`posterior_sampling::posterior_predictive`) simulates the model at the
retained draws of a sample, one replicate per draw:

- **Which draws.** Every `K`-th retained draw of each chain, from its first (default every draw),
  in chain order. `--replicates` is not read.
- **Whose records.**
  - `new` (the default): each replicate draws every subject's effects from the draw's Omega, as a
    simulation of new subjects with the design's records does.
  - `sampled`: each replicate simulates every sampled subject at its own effects in the draw. The
    sample must retain them (`retain_latent`), and the events must be the ones sampled.
- **What the draw sets.** Every chart coordinate, under the sample's held request; everything else
  is the given package's.
- **On a device.** Its solves are the simulator's, so `--device cuda` takes them
  ([`execution-contract.md`](execution-contract.md)).
- **The streams.** Residual draws (and, for new subjects, effects) are the simulator's keyed
  streams `(seed, run, replicate, subject, purpose)`, so a replicate's records are the same bits at
  every thread count (`tests/posterior_predictive.rs`, in `just stochastic-invariance-smoke`).

`SAMPLE` is a `mantra fit` run bundle (verified; a bundle recorded for another package is refused
by name) or a stage result file. A pipeline's stage is its `stage-<id>.json`, whose draws are read
from `stage-<id>-posterior-draws.ndjson` beside it. The draws are read only under the digest the
result records.

The report is `mantra.posterior-predictive/v1alpha1`:
- `source`: the sampler, its qualification and reasons, the prior's digest, the draws' digest, the
  rule, and the stage result's digest and bundle;
- `replicate_draws`: each replicate's chain, draw and natural values;
- `simulation`: an ordinary simulation report.

A bundle (`--bundle`, command `simulate-posterior-predictive`) is `success` only for a qualified
sample simulated without a failed task. `mantra vpc` and `mantra nca-check` read the report or its
bundle and label the check a posterior predictive check, naming the sampler and its qualification.

## Checkpoints

`--resume DIR` (with `--checkpoint-every N`, default 100 transitions) checkpoints each chain in
numbered segments (`extended-inference.md` section 4, "Checkpoints"). A rerun with the same inputs
resumes after the last unbroken segment of each chain, at any thread count, and its result is
byte-identical to an uninterrupted run's (`tests/stochastic_parallel_invariance.rs`,
`tests/posterior_sampling_cli.rs`).

## Hierarchical prior factors (issue #379)

A `regularized_horseshoe` or `bayesian_group_lasso` factor adds its hyperparameters to the sampled
state. Each draw's `population` stays the model's chart coordinates; the hyperparameters are each
draw's `auxiliary`, named in the draws header and summarized in the result's `auxiliary` with the
same diagnostics, and the qualification rule reads them. Without such a factor both fields are
absent and no artifact moves. NUTS samples them with the non-centred state; Metropolis-within-Gibbs
adds a step after the mean block (exact draws where the declared law is conjugate, a keyed walk on
the log scale elsewhere). `mantra held-out-density` scores held-out subjects under a sample or a
fit. See `docs/bayesian-covariate-search.md`.

## Without random effects (issue #450)

`mantra qsp posterior` runs the same sampler, at a latent dimension of zero, on a deterministic
model's calibration. Its law is `DeterministicMechanisticPosterior`, never the population posterior of
this page ([`qsp.md`](qsp.md), "The posterior of a calibration").

`mantra fit --optimizer nuts` or `metropolis-gibbs` on a package that declares no random effect
(issue #494) samples the posterior of its population coordinates under `FixedEffectsLikelihood` and the
prior. It is `BayesianJointContinuous` with nothing joined to the population, and the result's boundary
diagnostics say so. `retain_latent` is refused, because there is nothing to retain.
`the_samplers_give_the_exact_posterior_of_the_population_coordinates`
(`tests/fixed_effects_model.rs`) holds both to a quadrature.

## Occasion effects (issue #494)

A plan with occasion effects is sampled in its single-level form, the one the EM stages use
(`expectation_maximization/occasion_replicas.rs`): an effect per occasion in the subject block, the
occasions' copies sharing one covariance.
- The population coordinates, the prior, `model` and every summary are the package's own: the free
  coordinates of the two forms are the same numbers in the same order, which is checked at the start.
- Retained effects are named by occasion (`KAPPA_CL__occasion_2`), and a subject's absent occasions are
  drawn from their prior. The result's `single_level_form` says so.
- `simulate --posterior-sample` simulates in the same form: `sampled` subjects at their drawn effect of
  each occasion, `new` subjects with a fresh one in each, under the draw's one occasion covariance.
- `metropolis-gibbs` walks a covariance with more than one occasion copy; it has no conjugate draw for one.

A plan with group effects is sampled in the same way, a group as one unit (`docs/saem.md` "Scope").
Retained effects are then a group's: each member's, with `__member_2` and so on in their names, and the
group's own. `simulate --posterior-sample` simulates every member at its part of them, so the members
of a new group share a new group effect (`tests/group_units.rs`).

Period effects have a copy for each period (`KAPPA_CL__period_3`). Plans with a held occasion, period or
group covariance, or a dose whose parameters outlive its
occasion have no such form and are refused by name.
`the_samplers_give_the_exact_posterior_in_the_packages_own_coordinates` (`tests/occasion_em_stages.rs`)
holds both samplers to a quadrature of the exact posterior.

## FREM, mixtures and records that read Omega (issue #494)

Both samplers take these plans, with every subject's data as they are given its effects:
- **FREM.** The likelihood part includes the density of the subject's observed covariates given its
  effects, so the posterior is that of the joint model. The covariate means, level shifts, thresholds and
  the covariates' rows of the joint factor are population coordinates, and each needs a prior
  ([`population-priors.md`](population-priors.md) section 19 has the factors for them).
- **A population mixture.** The class is summed out of the likelihood, never sampled. A draw therefore
  has no class for a subject: `simulate --posterior-sample` with `sampled` subjects is refused, and
  `retain_latent` is refused where a class has a covariance of its own, because the effects then depend
  on the class. Fitted class weights take a `dirichlet` factor. Classes that differ only by their label
  give a posterior with a mode for each order of the labels; order them in the model or the prior.
- **Records that read a free `omega` cell.** The read is part of the density, and its derivative part of
  the gradient over Omega.

`crates/mantra-fit/tests/posterior_layers.rs` holds the potential to its terms written out and its
gradient to differences in every population coordinate, for each kind, and the two samplers' posteriors
to one another.

## What it refuses

By name:
- a run without a population prior;
- a prior that leaves a coordinate without a density, or that a sampler cannot write on its chart
  (a chart-measure `flat` on an Omega diagonal);
- process noise whose drift, diffusion or read-out has no exact Kalman law
  ([`differential-sde.md`](differential-sde.md)), and a censored record whose likelihood defines no probability for it;
- Omega relations, fixed effects on the two-to-one square chart;
- the other sampler's settings;
- uncertainty requests, and a population objective other than `bayesian-joint-continuous`.

An effect held at zero is not refused, and is not part of the state (issue #494): it is taken out of
the model, and is zero in every retained draw. Occasion effects declared as `iov_lumped` are sampled
(`tests/occasion_em_stages.rs` holds the target to an RK4 solution).

Every other record family is taken, and so are model-triggered events (issue #308): the target reads
a subject's whole observation term and its first-order pass. Where an event decision changes the
potential jumps. Both samplers accept on the potential itself, so the target is unchanged; a jump
that `nuts`'s gradient does not see costs it rejected trajectories.
`crates/mantra-fit/tests/record_family_consumers.rs`, `time_to_event_stages.rs` and
`model_event_stages.rs` hold the target to written-out densities, across the jumps included.

Every command that reads a marginal fit refuses a posterior sample by name: `mantra uncertainty`
(with its dOFV, SIR and parameter draws), a fit read by `--fit` (simulation, predictive checks,
causal exposure-response), the covariate score screen, and `project transfer`. A sample is simulated
by `--posterior-sample` instead (above). `mantra
objective-decomposition` reports none for one: a sample has no point whose objective it could
regroup. `posterior_local` (issue #202) is a local Gaussian at a mode, and is not a posterior
sample.

## Evidence

`validation/posterior_sampling/`: both samplers against an exact population marginal of a
linear-Gaussian posterior and an independent NumPy Gibbs sampler, NUTS's defect record, and the
two samplers' cost per effective draw on a nonlinear fixture. `validation/posterior_predictive/`:
posterior predictive checks through `simulate --posterior-sample` and `vpc`, against a NumPy
oracle, with a control the check flags. `validation/posterior_sbc/`: preregistered simulation-based
calibration of both samplers, with a control that must fail. Stan on demand follows
(`extended-inference.md` section 8).
