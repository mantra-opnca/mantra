# Fit pipelines (issues #180, #305, #307, #315)

A fit pipeline runs ordered heterogeneous stages, each from the one before. The first supported
chain is

```text
FirstOrderGaussianContinuous / full-fisher-rao-trust-region  ->  LaplaceContinuous / rtr
```

A pipeline is an analysis request, never model grammar. Its order, budgets, thread counts and
policies live in the request and in runtime policy, never in the model package.

## Stages by latent structure (issue #315)

Every stage runs on the package's own latent structure (`mantra_engine::latent_structure`), which a
transfer never changes. A stage not defined for it is refused by name, with the structure and why,
before any stage runs (`PipelineRequest::validate_for`):

| stage | single-level | occasion-level | group, group-chain, group- and occasion-level |
|---|---|---|---|
| marginal (`rtr`) | the catalogued optimizer | `rtr[occasion; ...]` | the structure's `rtr[...]` fitter |
| marginal (a line search or a population search) | yes | yes; some are slow there and say when they have not converged (`validation/structured_optimizers`) | the same |
| `FirstOrderGaussianContinuous` / `full-fisher-rao-trust-region` | yes | yes: every kappa linearized at zero (`docs/first-order-recovery.md`) | yes: the group is the unit of the law (issue #494) |
| `FirstOrderConditionalGaussianContinuous`, `PriorMomentGaussianContinuous` | yes | refused | refused |
| `IterativeTwoStageGaussian` / `iterative-two-stage` | yes | yes, in the single-level form (issue #308, `docs/saem.md` "Scope") | yes, a group as one unit (issue #494, `docs/saem.md` "Scope") |
| `StochasticApproximationEm` / `saem` (issue #54, `docs/saem.md`) | yes | yes, in the single-level form (issue #308, `docs/saem.md` "Scope") | yes, a group as one unit (issue #494, `docs/saem.md` "Scope") |
| `ImportanceSamplingContinuous` / `importance-sampling` (issue #54: an evaluation at its source's estimates, never authoritative) | yes | yes, in the single-level form (issue #308, `docs/saem.md` "Scope") | yes, a group as one unit (issue #494, `docs/saem.md` "Scope") |
| `ImportanceSamplingEm` / `importance-em` (issue #304, `docs/importance-em.md`: Monte Carlo EM scored by an importance estimate, never authoritative) | yes | yes, in the single-level form (issue #308, `docs/saem.md` "Scope") | yes, a group as one unit (issue #494, `docs/saem.md` "Scope") |
| `BayesianJointContinuous` / `nuts`, `metropolis-gibbs` (issue #304, `docs/posterior-sampling.md`: a posterior sample, never converged or authoritative; hands on its start or a declared posterior summary) | yes | yes, in the single-level form (issue #494) | yes, a group as one unit (issue #494) |
| `DiscreteMixingContinuous` / `npag` (issue #304, `docs/nonparametric.md`: a support distribution, never converged or authoritative; hands on the package at its shared parameters, Omega untouched) | yes | yes: the support over the subject-level effects, each occasion's integrated under `N(0, Pi)` (issue #494) | refused: over a shared group effect the likelihood is not concave in the support's weights |

The decisions, taken under issue #315:

- The first-order law at zero is extended to occasion- and period-level effects because its
  covariance is block-diagonal in the subject (`V = J blockdiag(Omega, Pi x K, Rho x M) J^T + R`).
  A group level makes the group the unit of the law, with a covariance over every record of the
  group: since issue #494 the stage runs so, and so does every other stage but `npag`.
- Issue #315 kept the iterative two-stage stage single-level. Since issue #308 it and the three
  sampling stages take an occasion-level plan by running on its single-level form, an effect per
  occasion with one shared covariance (`docs/saem.md` "Scope").
- The conditional and prior-moment laws are single-level research objectives (issue #222).

A marginal stage on a structured plan is that structure's trust-region fitter (`mantra_fit::fit_any`);
its result is a `structured_fit` payload (`StagePayload::StructuredFit`), the `AnyFitResult` tagged by
`latent_structure` exactly as `mantra fit` writes it, and its header states the same fields as a
single-level marginal stage's, with `standing.groups` the units a group-level objective is summed
over. A stage may declare the structured fitter's own settings (`latent_structure`: the occasion
inner treatment and metric density, the log-determinant step), so a cheap stage can start an
expensive one; settings given where nothing reads them are refused by name. A latent seed into a
structured destination is discarded: the structured fitters start every mode search from their own
warm start.

The no-leak property holds for a structured stage too: its `AnyFitResult` equals, byte for byte,
`fit_any` from the transferred package (`a_structured_stage_is_an_ordinary_structured_fit_from_the_transferred_package`).

A first-order stage can take an occasion variance to its boundary, and the Laplace stage cannot
leave `pi^2 = 0` on its log-Cholesky chart (the gradient vanishes with the variance). The transfer
request's `only` keeps Pi at its declaration while carrying everything else;
`validation/occasion_first_order` measures both hand-overs.

## The request

`mantra.fit-pipeline-request/v1alpha1` lists stages. Each stage declares:

- `id`;
- `optimizer`;
- `config`: a `FitConfig` holding the objective, metric, budget and stopping rules. A field left
  out takes its default.
- `from`: the earlier stage it starts from. None starts from the package.
- `on_failure`: `stop`, or `fallback` to a named later stage.
- `continuation`: `require_converged` (the default), or `allow_finite_seed`, under which a stage
  whose last accepted point is a complete finite evaluation is a start, converged or not.
- `transfer`: renames, `only` and `unmatched`.

```json
{"schema_version": "mantra.fit-pipeline-request/v1alpha1",
 "stages": [
  {"id": "fo", "optimizer": "full-fisher-rao-trust-region",
   "config": {"max_iterations": 200,
              "population_objective": {"kind": "first_order_gaussian_continuous"}}},
  {"id": "laplace", "optimizer": "rtr", "from": "fo", "config": {"max_iterations": 60}}
 ]}
```

A recovery pipeline (issue #438, `docs/requests/its-then-mode-refreshed-importance-em-then-laplace.pipeline.json`)
runs the iterative two-stage stage, then mode-refreshed importance EM (`docs/importance-em.md`),
then a `LaplaceContinuous` fit by `rtr`. Each hand-over goes through the shared estimate transfer
below. The two-stage stage's latent seed is offered to the next stage, which places its proposals
from fresh modes in any case. Only the last stage is a marginal-integral fit, so only it can be
authoritative, and only when it converges. The importance-sampling evaluation
(`importance-sampling`) is a separate stage that evaluates the objective at a fixed point and moves
no parameter.

The request is validated before any stage runs. Stage ids must be unique. `from` names an earlier
stage and a fallback names a later one. Each stage's objective and optimizer must belong together.

## The hand-over

A stage that starts from another receives exactly what the shared estimate transfer writes from
the source stage's fitted model into the original package
(`mantra_model::estimate_transfer::transfer_estimates`, the same function a project's
`initialized_from` revision uses). That is population parameters and covariance cells, by stable
identity, on the package's declared scale. The destination recompiles that package, applies the
held request, and starts a fresh fit: a new evaluation, conditional modes, metric, audits,
optimizer state, finalization and uncertainty.

Nothing else crosses. The transfer record lists what was discarded (`DISCARDED_AT_HANDOVER`):

- metric factors, repairs, ridges and spectra;
- the trust radius, the gradient norm and predicted-reduction state;
- quasi-Newton history;
- stopping and convergence state;
- failure exclusions;
- uncertainty;
- saddle and approximation diagnostics.

A first-order stage hands over no conditional modes. An iterative two-stage stage (#307,
`docs/iterative-two-stage.md`) also carries a **latent seed**: each subject's mode in the whitened
basis of its reported Omega, with that factor and the effects by id (`StageHeader::latent_seed`).
A stage declares what it does with one (`latent_seed`: `use`, the default, or `discard`). Used, the
seed's modes are mapped to the destination's effects by id (after the transfer's renames) and
start each subject's first mode search; every search still runs to its own convergence, and
everything else is recomputed as above. A destination optimizer that does not start from modes
(`joint-simultaneous`, the population searches, the first-order step), a seed whose effects are
not exactly the destination's, or `discard`, discards it. The transfer record states which
(`latent_seed`: `none`, `seeded` or `discarded`, with `latent_seed_note` saying why).

The no-leak property is a test: the Laplace stage's `FitResult` equals, byte for byte, an ordinary
Rtr fit from the transferred package (`crates/mantra-fit/tests/fit_pipeline.rs`), started from the
same modes where a seed was used (`FitConfig::latent_start`, never serialized) and cold where it
was discarded.

## The result

`mantra.fit-pipeline-result/v1alpha1` holds every declared stage:

- `ran`, with its `StageResult` (`mantra.stage-result/v1alpha1`: a common header over the stage's
  own payload: a single-level marginal `FitResult`, a structured marginal fit, a
  `FirstOrderFitResult` or an iterative two-stage result);
- `failed`, with the error and the time it took;
- `not_run`, with the reason.

It also holds each `transfer_in` record, the denominators (`planned`, `ran`, `failed`, `not_run`)
and the total wall time.

- One trace per objective. A first-order value and a Laplace value are never compared as one
  decreasing trace.
- `authoritative_stage` names the final stage only when it is a marginal-integral fit, single-level
  or structured, that met its own convergence rule. A first-order stage is never authoritative.
- A failed Laplace stage is a pipeline failure that stays in the result. It is never reported as a
  successful initialization.

A stage header holds:

- the fitted model;
- the objective, optimizer and metric;
- the active and held identities, and the source chart;
- convergence and the terminal reason, and whether the point is finite;
- its standing under its own objective;
- boundary diagnostics, execution provenance and cost.

```sh
mantra fit-pipeline MODEL EVENTS REQUEST.json [--held-request H.json] [--no-uncertainty] [--bundle DIR]
    [--resume DIR [--checkpoint-every N]]
```

With `--resume DIR` (issue #304, `docs/extended-inference.md` "Checkpoints"):
- each stage runs under its own scope of the checkpoints, and a finished stage's result is read
  back whole rather than run again;
- a stage that checkpoints (`importance-em`, `nuts`, `metropolis-gibbs`) resumes inside itself;
- the rerun gives the same result, timings aside;
- a pipeline with no such stage refuses the flag.

The default uncertainty is computed for the authoritative stage alone, by its structure's own
provider. A first-order stage's result also carries its own law's. `--no-uncertainty` leaves both
out, and the first-order result records why (`uncertainty_not_requested`, issue #475). A project
that runs a pipeline as steps keeps a first-order stage's own the same way. Where it ends in a named error, the stage's fit is kept with `uncertainty_unavailable`
naming it and the bundle is `partial` with the failure counted (issue #323). The bundle holds the request, the result and each stage's result (`stage-<id>.json`, kind
`fit_stage_result`), and each posterior stage's draws (`stage-<id>-posterior-draws.ndjson`, kind
`posterior_draws`, moved out of the stage's result and checked against the digest it records). A
reader of a marginal fit reads a marginal stage result as its fit (a structured one through
`mantra uncertainty`, which reads any structure), and refuses a first-order one and a posterior
sample by name. There is one such reader (issue #344): `mantra_fit::stage::FitDocument`. It is
behind the CLI's `read_any_fit_result` and `fitted::read_fit_bundle`, the project's transfer, the
objective decomposition, the score screen's null fit and the TUI. It refuses every non-marginal
`StageKind` in one set of words (`NotAMarginalFit::describe`). A bundle's fit is found by artifact
kind (`FIT_ESTIMATES_KIND`, `FIT_STAGE_RESULT_KIND`; exactly one of them,
`mantra_interop::bundle::the_fit_artifact`), never by file name.

Each stage's payload carries its own objective decomposition along its own path (issue #225,
`docs/objective-decomposition.md`); `mantra objective-decomposition` reads a pipeline result at its
authoritative stage, or at its last stage that ran.

## In a project

A `fit-pipeline` step submitted with `mantra project submit` runs each stage as an attempt of its
own, under a detached driver job (`project drive-pipeline`; `docs/project-contract.md`):

- Each stage is a `fit --stage-request` step (`mantra.fit-stage-request/v1alpha1`, carrying the
  stage's `latent_structure` settings; the flags that set them are refused beside it). A marginal
  stage on a structured plan writes its `AnyFitResult` as `fit_estimates`, which the next stage's
  transfer, the run table and a comparison read by its tag.
- A stage with a source runs on the revision `initialized_from` that source's attempt.
- An unconverged source is accepted only under the stage's continuation policy, and the transfer
  record says so.
- A source attempt's latent seed travels as a recorded request file of the stage's step
  (`latent-seed.json`, role `latent_seed`, so the command is `fit --stage-request ... --latent-seed
  latent-seed.json`), its effects renamed by the stage's mappings; the run record states `seeded` or
  `discarded` per stage.

The driver writes `mantra.project-pipeline-run/v1alpha1` with every stage's attempt, revision and
standing. With `--wait` that is what `project submit` prints.

## Shared with #307

The stage-result envelope, the transfer and the ablation harness
(`validation/first_order_recovery`) are the ones issue #307's iterative two-stage stage uses: its
result is `StagePayload::IterativeTwoStage` with `StageHeader::latent_seed` set. Neither issue adds
a parallel envelope, transfer or harness.

```json
{"schema_version": "mantra.fit-pipeline-request/v1alpha1",
 "stages": [
  {"id": "its", "optimizer": "iterative-two-stage", "continuation": "allow_finite_seed",
   "config": {"max_iterations": 50,
              "population_objective": {"kind": "iterative_two_stage_gaussian"}}},
  {"id": "laplace", "optimizer": "rtr", "from": "its", "config": {"max_iterations": 60}}
 ]}
```
