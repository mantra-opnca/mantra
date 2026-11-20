# Tuning sweeps (issue #176)

A tuning sweep runs a declared set of modeling and analysis choices inside a project, scores each
candidate under a protocol pinned before anything runs, and selects under a rule frozen in the same
request. A **candidate** is an exact model revision with an exact resolved analysis. Each run of a
candidate is a **trial**: an ordinary project attempt, linked to the sweep. The selection is
recorded as a project comparison and decision. A sweep adds no second identity for a run, no
scheduler of its own and no fitting algorithm.

| artifact | schema | where |
|---|---|---|
| request | `mantra.tuning-request/v1alpha1` | a file; frozen into the store as an object |
| plan (dry run) | `mantra.tuning-plan/v1alpha1` | printed, never recorded |
| inventory | `mantra.tuning-inventory/v1alpha1` (`tinv:`) | `manifests/tuning-inventories/` |
| report | `mantra.tuning-report/v1alpha1` (`tun:`) | `manifests/tuning-reports/` |
| export record | `mantra.tuning-export/v1alpha1` | an artifact of a selected-run export |

The library is `mantra-tuning`. Generation and validation (`request`, `targets`, `plan`) are kept
apart from scoring and selection (`scoring`, `selection`, `report`). The command layer
(`mantra-cli`'s `tuning_cli.rs`) supplies what only it knows: how a command resolves its runtime
policy and fit configuration from its flags. The inventory and report types, their validation and
their verification are in `mantra-project` (`tuning.rs`), beside the other manifests.

## 1. The request

```json
{
  "schema_version": "mantra.tuning-request/v1alpha1",
  "base": {"revision": "rev:...", "view": "view:...",
           "analysis": {"command": "fit", "arguments": ["--max-iterations", "40"],
                        "requests": {"held_request": {"file": "held.json", "sha256": "..."}}}},
  "axes": [
    {"id": "compartments", "target": "model",
     "values": [{"id": "one"}, {"id": "two", "operations": [{"kind": "add_peripheral", "...": "..."}]}]},
    {"id": "optimizer", "target": "fit.optimizer",
     "values": [{"id": "rtr", "value": "rtr"}, {"id": "bfgs", "value": "bfgs"}]}
  ],
  "constraints": [{"when": {"compartments": "two", "optimizer": "bfgs"}, "reason": "..."}],
  "max_candidates": 16,
  "evaluation": {"held_out": {"folds": 3, "scoring": {"kind": "laplace_continuous"}},
                 "information_criterion": {"sample_size": "informative_records"}},
  "selection": {"gates": {"converged": true, "completed": false, "uncertainty_qualified": false,
                          "conditional_hessian_audit_clear": false},
                "constraints": [],
                "order": [{"metric": "held_out_objective", "direction": "minimize"}],
                "ties": {"tolerance": {"held_out_objective": 1e-6}, "rule": "canonical_order"}},
  "stopping": {"kind": "no_improvement", "metric": "held_out_objective", "patience": 2},
  "budget": {"max_candidates_run": 8},
  "seed": 176,
  "runtime": {"concurrency": 3}
}
```

- **The base** is pinned by id: a revision, a view, and a `fit` analysis given as its flags and its
  request documents. Each request document is a file beside the request, pinned by its SHA-256.
  A ref name is not an id, and is not accepted here.
- **Axes** are enumerated in the order they are declared, with the last axis varying fastest. Each
  value has an id. A `model` value is a list of typed authoring operations (`docs/model-authoring.md`),
  applied after the earlier model axes' operations; a value with no operations is the base model. A
  `json_patch` is refused by name. A `fit.*` or `runtime.*` value is a typed `value`.
- **Constraints** are cross-axis exclusions. A tuple that takes every listed value is infeasible
  with the declared reason.
- **`max_candidates`** bounds the product of the axes' value counts, and a larger product is
  refused.
- **`runtime`** is execution metadata: the number of trial jobs in flight. The request's hash
  (`request_hash`) leaves it out.

### Targets in this version

The list is closed. Any other target is refused by name, and the refusal names this list.

| target | class | value | how it is applied |
|---|---|---|---|
| `model` | scientific | typed operations | applied to the base package under the load gate; the result must compile |
| `fit.marginal_approximation` | scientific | `MarginalApproximation` | the stage request's configuration; one AGQ node is `LaplaceContinuous` |
| `fit.optimizer` | search | a catalog name | stage request; an optimizer that writes a stage result (first-order, iterative two-stage) or is a population search is refused |
| `fit.latent_coordinates` | search | `centered`, `non-centered` | stage request |
| `fit.max_iterations` | numerical accuracy | integer ≥ 1 | stage request |
| `fit.gradient_tolerance`, `fit.objective_tolerance` | numerical accuracy | finite > 0 | stage request (no flag sets them) |
| `runtime.numerical_mode` | numerical accuracy | `strict`, `relaxed` | `--numerical-mode` |
| `runtime.eta_optimizer`, `runtime.laplace_gradient_backend`, `runtime.eta_predictor`, `runtime.rtr_curvature` | numerical accuracy | the flag's named values | the flag |
| `runtime.generic_ode_rtol`, `runtime.generic_ode_atol` | numerical accuracy | finite > 0 | the global flag |

`runtime.threads` and `runtime.lanes` are refused as execution metadata.

A sweep with any `fit.*` axis writes each candidate's fit settings as a
`mantra.fit-stage-request/v1alpha1` document (`stage_id` `fit`). The base analysis's own fit flags
(`--max-iterations`, `--optimizer`, `--agq-nodes`, the stopping, audit and saddle flags, ...) are
folded into that document and dropped from its arguments. The CLI's own parser decides which flags
those are (`FitFlags`, `tuning_cli::fit_flag_ids`). So every candidate, including the all-`base`
tuple, carries the same kind of document, and two tuples meaning the same analysis have the same
bytes. A base that passes a search, Fisher-Rao, iterative two-stage or population-prior request
beside a `fit.*` axis is refused, because those documents set part of the configuration a fit
axis would replace.

The **class** decides what may be ranked across a target's values:

- A scientific axis gives another model or another objective.
- A search axis searches the same objective, so objectives ranked across its values are values of
  one function.
- A numerical-accuracy axis changes how accurately the objective is computed or how far it is
  minimized. Candidates that differ on such an axis form an **accuracy/cost study**: their
  objective shifts are never ranked as evidence for a model (section 5).

## 2. The plan and the inventory

`mantra project tune --project P --request R --dry-run` prints the plan, records nothing and runs
nothing. Every tuple is enumerated in canonical (odometer) order and resolved in memory. Each tuple
becomes one of:

- **a candidate**: an exact model, by digest and semantic hash, and an exact analysis, by its
  fingerprint (`afp1`, `docs/project-contract.md` section 6). The fingerprint is the candidate's
  key. It covers the command, the model digest and hash, the view, every request by digest, the
  runtime policy, the arguments, the engine version and the schema versions consumed.
- **a duplicate**: a later tuple that resolves to the same fingerprint as an earlier one. It is
  shown, listed under the earlier tuple's candidate, and evaluated once. A list of operations that
  changes nothing leaves the base model.
- **infeasible**, never fitted, with a reason:
  - `constraint_excluded`: the declared exclusion's reason.
  - `transform_refused`: the authoring operation's own refusal.
  - `does_not_compile`: the compiler's message.
  - `refused_by_fitter`: `mantra_fit::validate_fit_request`, `AnyFitConfig::resolve` or the
    adaptive-quadrature scope check, in the fitter's own words.

The plan also gives:

- **The held-out folds** (section 4).
- **The cost**: one full-data fit per candidate, and per fold a training fit and a scoring
  evaluation, so `1 + 2K` attempts; plus `K` transferred revisions.
- **Notes** on what the selection will not be able to rank, said before anything runs: a
  numerical-accuracy axis, or candidates under more than one objective declaration.

Without `--dry-run`, the plan is **frozen** as the sweep's inventory before any trial runs. Freezing
records:

1. the request (an object);
2. each fold's two views;
3. each candidate's revision: the base's own, or one `transformed_from` it by the candidate's
   operations (`capture: recorded`, with the diff);
4. each candidate's full-data and training analyses;
5. the inventory.

Each recorded fingerprint is held to the one the plan computed, so what a dry run shows is what is
frozen. An inventory with fewer than two candidates is refused. A detached driver job
(`project drive-tuning`) then runs it.

## 3. Trials

Every trial is a project step, submitted through `project submit`'s own path. It is a job whose
result is a run record, and the registrar records it as an attempt. Its request carries a project
**activity**: `{kind: tuning, record: tinv:..., member: <candidate key>, role: full | train | score,
fold, rerun_of}`. The registrar copies the activity onto the attempt (`Attempt.activity`). A
sweep's trials are found by that link alone. Exact-input reuse stays off.

A candidate's trials form a chain:

1. **`full`**: the full-data fit.
2. Then, per fold `k`:
   - **`train(k)`**: the fit on the fold's training view, with `--no-uncertainty`.
   - **`score(k)`**: `evaluate-population` on the fold's held-out view, at the trained estimates
     transferred into a revision `initialized_from` the training attempt, under the declared
     scoring law.

A trial that fails ends its chain. A training fit that did not converge is scored only if the
protocol declares `allow_unconverged_training`.

The driver keeps up to `concurrency` chains in flight and starts them in canonical order.

- **The stopping rule** (`no_improvement {metric, patience}`) is evaluated only on the longest
  completed prefix in canonical order. When it fires, nothing new starts. Chains past the stop
  point are cancelled, or kept if they had already ended, and are `past_stop_point`: never
  compared or selected.
- **The budget** (`max_candidates_run`) leaves the candidates past it `not_run_budget`.

The order trials complete in never changes the outcome. With one chain in flight there is no
`past_stop_point` candidate, and such a candidate hashes the same as `not_run_stopped`.

**Cancelling the driver** (`mantra job cancel`) cancels every trial it started. A driver writes
each child job directory to its own `children` file before the child's supervisor starts, and the
supervisor that cancels the driver cancels each listed child (`docs/job-contract.md` section 1).
The `fit-pipeline` driver does the same. One driver at a time holds an inventory, through a lock
at `index/<inventory>.lock`.

## 4. Scoring

The full-data fit is read through the project comparison's own reader
(`comparison::load_attempt`). So every gate reads the value the recorded comparison holds.

| metric | name | unit |
|---|---|---|
| `objective` | the objective declaration: `LaplaceContinuous`, `AdaptiveGaussHermiteContinuous (3 nodes per dimension)` (the grid factor named when it is not the default), ... | nats |
| `aic` | `aic(<objective>)` = `2 NLL + 2k` | 2 nats |
| `bic` | `bic(<objective>)` = `2 NLL + k ln n` | 2 nats |
| `held_out_objective` | `held_out(<scoring law>, K folds)`: the folds' scored objectives summed | nats |
| `iterations` | the full-data fit's iterations | iterations |

- **`k`** is the number of coordinates the fit estimated, named in `counted_coordinates`
  (`mantra_project::information_criteria::estimated_coordinates`). It counts every free fixed
  effect, residual scale and free covariance coordinate, in theta order. A `same` replica or a held
  cell adds none; a relation's auxiliary adds one. A mixture with fitted weights adds `K - 1` class
  weights.
- **`n`** is declared and never defaulted: `informative_records` (observed, censored and aggregate
  records) or `subjects` (those with an informative record).
- **No information criterion** is defined for a posterior mode under a population prior; one is
  refused by name. Model averaging (#322) is to reuse the same function.
- **The held-out protocol**:
  - The view's sorted subjects are dealt into `K` folds by a keyed draw
    (`mantra_engine::rng::leave_subjects_out_folds`, stream `tuning.fold_assignment`, keyed by the
    seed and the view's events fingerprint).
  - Every candidate is trained on each fold's complement (`drop_subjects`) and scored on the fold
    (`keep_subjects`).
  - The score is evaluated under one declared law for every candidate (`LaplaceContinuous`, or AGQ
    through `evaluate-population --agq-nodes`). That is the common quantity.
  - A fold whose training or scoring trial failed, or whose training fit did not converge, leaves
    the metric unscored, with why in `unscored`. Held-out results are exploratory evidence
    (`exploratory: true`); this version declares no independent confirmation.

A candidate is scored when its full-data fit ended with a result the comparison can read. A
metric that cannot be computed is never given a value.

## 5. Selection

The rule is a pure function of the ledger in canonical order (`selection::select`):

1. **Gates.** `converged`, `completed` (the result is `success`, not `partial`),
   `uncertainty_qualified`, `conditional_hessian_audit_clear` and `objective_class` are declared.
   Every metric the rule reads must have a value. Each gate is recorded as the value it read. A
   candidate failing one is `ineligible`, with the gate named.
2. **Comparability.** Where the order or a constraint reads the fit objective (`objective`, `aic`,
   `bic`), every pair of eligible candidates must pass the comparison's ranking checks
   (`comparison::commensurability`, restricted to the checks that gate a ranking; checked pairwise,
   since the check is not transitive). Otherwise the outcome is `incompatible_objectives`, with the
   failing pairs and checks named. The gate `objective_class` is how a sweep that mixes objectives
   ranks one of them.
   - In an **accuracy/cost study**, an order on the fit objective is refused outright. A
     constraint on it (`objective within d of the best eligible`) followed by an `iterations` order
     selects the cheapest setting that agrees.
   - A held-out order compares its own common quantity.
3. **Constraints.** Each constraint keeps the candidates within `within` of the best eligible
   value.
4. **Order.** The order is lexicographic, with a tie tolerance per metric. A tie selects the first
   candidate in canonical order, or nothing (`tie`), as declared.

No eligible candidate gives `no_eligible_candidate`. A failed or unconverged fit's lower objective
can never win.

The selection is then recorded:

- **The comparison** covers every full-data attempt the selection read (failed ones keep their
  standing). Its reference is the first comparable one in canonical order.
- **The decision** freezes that universe, excludes the ineligible candidates with their reasons,
  and records the rule as its criteria and the selection or indeterminacy as its outcome.
- If fewer than two full-data attempts exist, or none is comparable, no comparison can be made.
  The outcome is then `no_comparable_attempt`, and no decision is recorded.

## 6. The report

The report lists every candidate of the inventory, in canonical order, with:

- its status and reason;
- every attempt (failed, cancelled and rerun ones included);
- its objective name and convergence;
- its metrics with their names and units, and its `unscored` metrics;
- the coordinates it counted;
- its gate checks.

It also records:

- the counts by status, which sum to the inventory's candidates, and the inventory's duplicate and
  infeasible tuple counts;
- the stop condition (`completed`, `stopping_rule`, `budget`) and how many candidates were
  considered;
- the comparison and decision;
- the outcome, the rationale, and whether the sweep is a `selection` or an `accuracy_cost` study.

The candidate statuses are `selected`, `eligible_not_selected`, `ineligible`, `failed`,
`cancelled`, `not_run_stopped`, `not_run_budget` and `past_stop_point`. None is merged into
another.

`scientific_outcome_digest` is the canonical hash of:

- the request hash;
- each candidate's key, status, metrics and gates (by name and whether each held);
- the stop condition and position;
- the selected candidate's key.

It never includes an attempt id, an inventory id, a time, a thread count or the concurrency. Two
executions of one pinned request (fresh, resumed, one trial at a time or several) agree on it
exactly when their scientific outcome does.

`project verify` holds a report to the manifests it names:

- its candidates are its inventory's, in order;
- its tuple counts and request hash are the inventory's;
- every attempt it lists exists and carries the activity of this inventory, candidate, role and
  fold.

A garbage collection keeps every attempt linked to an inventory, from the moment it is recorded.

## 7. Resume and rerun

`project tune-resume --inventory tinv:...` refuses by name:

- an inventory frozen under another engine ("not a resume: start a new sweep");
- one whose candidates no longer resolve to the frozen fingerprints (an input changed);
- one whose pinned input is not present (by its payload state: withheld, external, collected,
  ...);
- while a trial job of the sweep is still running.

Otherwise it runs only what is missing. A trial recorded with a result or a failure is kept and
not run again; a cancelled or lost one runs again as a new attempt, and both are kept. The new
report supersedes the latest one, and both stay.

`project tune-rerun --report tun:... --candidate c3` runs a candidate's full-data analysis again
from its pinned revision, analysis, view and policy. The result is a new attempt with the same
fingerprint, linked by `rerun_of` to the attempt it repeats. The report and every earlier attempt
are untouched. A rerun is listed with its candidate, but it is never a sweep's evidence.

## 8. Export

`project tune-export --report tun:... --bundle DIR` writes a **new** standalone bundle of the
selected run. Every file of the selected run's bundle is written as it was. The report and the
inventory are added exactly as the store holds them (so their ids recompute), with a
`mantra.tuning-export/v1alpha1` record naming the source bundle, run and attempt. All three are
digest-checked artifacts. The new bundle id is `<source bundle>-tuned-<report>`. The published
bundle is not touched, and `mantra verify-bundle` checks the export with no project present.
Candidate runs stay project run records and share the project's one copy of the data. Any of them
materializes on demand (`project materialize`).

## 9. Commands

| command | does |
|---|---|
| `project tune --project P --request R --dry-run` | prints the plan; records and runs nothing |
| `project tune --project P --request R [--wait]` | freezes the inventory and starts the driver; with `--wait`, prints the report |
| `project tune-resume --project P --inventory I [--concurrency N] [--wait]` | resumes a frozen sweep |
| `project tune-rerun --project P --report T --candidate C` | reruns a candidate's full-data analysis |
| `project tune-show --project P ID` | prints an inventory or report |
| `project tune-export --project P --report T --bundle DIR` | writes the selected-run export |

R runs each as `mantra_project_tune()` and so on (issue #43).

## 10. What this version does not do

- Only a `fit` analysis is swept.
- The targets are the table's alone.
- Search strategies other than the frozen product (adaptive, Bayesian, random) are not offered.
- No Pareto order: the order is lexicographic.
- No confirmation view: held-out evidence is exploratory.
- Optimizers that write a stage result, and population searches, are refused as `fit.optimizer`
  values.
- Each of these is refused by name, never ignored.

`validation/tuning/README.md` is the evidence.
