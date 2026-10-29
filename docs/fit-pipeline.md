# Fit pipelines (issues #180, #305, #307)

A fit pipeline runs ordered heterogeneous stages, each from the one before. The first supported
chain is

```text
FirstOrderGaussianContinuous / full-fisher-rao-trust-region  ->  LaplaceContinuous / rtr
```

A pipeline is an analysis request, never model grammar. Its order, budgets, thread counts and
policies live in the request and in runtime policy, never in the model package.

Every stage is a single-level fit. A plan with an occasion-, group-, group-chain or group- and
occasion-level block is refused by name before any stage runs; `mantra fit` fits it (issue #185).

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
  own payload, either a marginal `FitResult` or a `FirstOrderFitResult`);
- `failed`, with the error and the time it took;
- `not_run`, with the reason.

It also holds each `transfer_in` record, the denominators (`planned`, `ran`, `failed`, `not_run`)
and the total wall time.

- One trace per objective. A first-order value and a Laplace value are never compared as one
  decreasing trace.
- `authoritative_stage` names the final stage only when it is a marginal-integral fit that met its
  own convergence rule. A first-order stage is never authoritative.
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
```

The default uncertainty is computed for the authoritative stage alone. The bundle holds the
request, the result and each stage's result (`stage-<id>.json`, kind `fit_stage_result`). A reader
of a marginal fit reads a marginal stage result as its fit, and refuses a first-order one by name.

## In a project

A `fit-pipeline` step submitted with `mantra project submit` runs each stage as an attempt of its
own, under a detached driver job (`project drive-pipeline`; `docs/project-contract.md`):

- Each stage is a `fit --stage-request` step (`mantra.fit-stage-request/v1alpha1`).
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
