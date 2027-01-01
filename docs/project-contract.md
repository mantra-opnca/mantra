# Project contract

Issue #274, Stage 0: the architecture decision for first-class modeling projects, settled before
any store exists. It fixes the identities, the manifests, the derivation vocabulary, the analysis
fingerprint, the project-resident run record, the step directory an external project manager
copies, and who finalizes what. The types are `crates/mantra-project`, the fixtures are
`validation/project/fixtures/` (built from committed inputs, so every id and digest in them is
real), and `validation/project/README.md` says what each fixture states. The store that holds
them is Stage 1; comparisons, decisions and the archive are Stage 2.

Stage 1 (issue #288) built the store, the `mantra project` commands, ingestion and
materialization, the run-record destination, the registrar and the copy harness; section 13
says what was built and where it departs from the Stage 0 wording. Stage 2 (issue #290) built
the comparison and decision records, the run table, the archive and the fifth payload state;
section 14 says what was built.

A project is a versioned collection of immutable scientific artifacts, typed provenance records,
execution attempts and evidence-backed decisions. It coordinates the existing contracts: the
model package, the data binding, the analysis request and the runtime policy stay separate
artifacts (`docs/architecture.md`), production still consumes compiled plans, and the standalone
run bundle keeps every guarantee it has (`validation/run-bundle/`).

## 1. Scope and non-goals

In scope at Stage 0: identities, manifests, the vocabulary, the fingerprint, the run record, the
step directory, the publication and locking rules, retention, and the ownership boundaries with
the issues around this one. Not in scope: Git or any version-control dependency, a server, a
database as the only record, chunk-level deduplication, replay of transformations, a computation
cache (exact-input reuse stays off until it meets §6's tests). Garbage collection, deferred at
Stage 1, is built by reachability (section 18).

## 2. The options, and the decision

| Option | Assessment |
|---|---|
| Run directories plus conventions | Cheapest and inspectable, and what exists today; but a convention cannot make a relationship machine-readable or keep one copy of a trial dataset. |
| Mandatory Git, with DVC or LFS | Mature history and storage, but a commit graph is not model derivation, a branch is not a fit, and clinical payloads would need excluding by default from the thing that stores everything. |
| An external experiment or provenance service | Searchable and shareable, but then a server, its schema and its vendor are the only way to open scientific work. |
| Small native manifests, a digest-addressed object store, an optional rebuildable index | Language-neutral, offline, aligned with the bundles, and MANTRA owns identity, publication, retention and migration. |

The last is the decision. Git, MLflow, RO-Crate and DVC remain optional integrations over it,
and none is needed to open, extend, verify or export a project.

## 3. Identity, in separate dimensions

1. **Byte identity.** `Digest { algorithm: "sha256", hex, size_bytes }`: the digest of exact
   stored bytes, the same hex `mantra_interop::bundle::compute_sha256` gives. Integrity and
   storage deduplication; nothing about meaning. Its object path is `objects/sha256/ab/<hex>`.
2. **Scientific fingerprints.** The model's `semantic_hash` and `package_hash`
   (`mantra-model`, RFC 8785 canonical JSON) and the events' `semantic_fingerprint`
   (`mantra-data`), unchanged. Different encodings may share one; equation equivalence is never
   inferred.
3. **Content ids of manifests.** A revision, data artifact, view or analysis is named by the
   SHA-256 of its manifest's canonical JSON with its own id field removed: `rev:<hex>`,
   `data:<hex>`, `view:<hex>`, `an:<hex>` (`mantra_project::content_id`). The id moves with
   anything in the manifest, so two independent recordings of identical model bytes, which differ
   in derivation, time or agent, are two revisions sharing one object; and a note is content,
   while a name is not (it is a ref).
4. **Occurrence ids.** A job and the attempt that ran as it share one id,
   `<command>-<yyyymmdd>-<hhmmss>-<4 hex>` (`docs/job-contract.md`); an attempt recorded from
   an ingested bundle takes the same form with `import` as its command. A project id has that
   form with `proj`.
5. **Names.** Only in `refs.json`: `base`, `two-compartment`, `selected-for-report`. A name is
   organization, in no hash; a historical record pins ids and never "whatever `final` points at
   now".

## 4. The manifests

Every manifest is a small JSON document with a `schema_version`, `deny_unknown_fields`, and a
generated schema under `schemas/`.

| Schema | Where | Holds |
|---|---|---|
| `mantra.project/v1alpha1` | `project.json` | `project_id`, `name`, `created_at`, `layout_version`, `store {kind: local}`; written once |
| `mantra.project-refs/v1alpha1` | `refs.json` | `generation`, `refs: name → {kind, id}`; replaced whole under compare-and-swap |
| `mantra.model-revision/v1alpha1` | `manifests/revisions/` | `model {digest, model_id, semantic_hash, package_hash, schema_version}`, `derivation` (§5), `capture`, `recorded_at`, `agent`, `note?` |
| `mantra.data-artifact/v1alpha1` | `manifests/data/` | `kind` (`source_csv`, `binding_profile`, `binding_report`, `canonical_events`, `virtual_population_request`, `virtual_population_report`), `payload` digest, `events? {schema_version, record_count, subject_count, semantic_fingerprint}`, `derived_from? {source, binding, report}`, `generated_from? {request, report}` (`mantra generate-events`, `docs/virtual-population-events.md`) |
| `mantra.data-view/v1alpha1` | `manifests/views/` | `source` (a canonical events artifact), `selection` (`whole`, or `select` with ordered operations: `keep_subjects`, `drop_subjects`, `exclude_records`, `resample`; section 17), `effective {digest, record_count, subject_count}` |
| `mantra.analysis/v1alpha1` | `manifests/analyses/` | `command`, `model` (revision id), `data` (view id), `requests: role → {digest, schema_version}`, `runtime_policy` digest, resolved `arguments`, `fingerprint` (§6), `engine_version` |
| `mantra.attempt/v1alpha1` | `manifests/attempts/` | `analysis_id`, `fingerprint`, `job? {job_id, jobs_root}`, `execution {state, started_at, ended_at, exit}`, `environment`, `runtime {num_threads, lanes}`, `scientific_status?`, `warnings_count`, `failures_count`, `run_id?`, `reused_from?` |
| `mantra.run-record/v1alpha1` | `manifests/runs/` | §7 |
| `mantra.step/v1alpha1`, `mantra.step-receipt/v1alpha1` | `steps/<name>/` | §9 |

A revision is a complete model package: the digest is the whole model, there is no delta, and
the type has no ancestor-walking API. Opening a revision resolves one digest
(`a_revision_opens_without_its_ancestors`). A data view resolves to an exact effective dataset
and is never a path: a source path alone is not a snapshot.

## 5. Derivation, richer than one parent

`Derivation` is a typed enum, and `capture` says whether MANTRA recorded the relationship as it
happened, a person asserted it, or the history is unknown (a plain copy, an externally edited
file):

- `created`: a new root; no ancestor is invented;
- `transformed_from {source, operations, diff?}`: a declared edit of one revision, with the typed
  operations and structural diff where MANTRA applied it (section 15), none where a person
  asserted it or the edit is unknown;
- `composed_from {sources: [{source, components, mappings}], composition?}`: components taken from
  several revisions, with the symbol mappings and, where flattened here, the composition document
  and flattening record; at least one source, and no single parent is fabricated;
- `initialized_from {attempt, base, transfer}`: estimates copied from a run into the structure of
  `base` under a declared transfer (every value taken, renames, what kept its declaration, what had
  no place, the source's standing); a transfer is neither structural descent from the run's model
  nor a prior, and `base` is a dependency edge;
- `imported_from {source_digest, adapter, certificate_digest?, retained}`: external work through
  an adapter, the source and certificate kept as objects where given;
- `inspired_by {assertion}`: a human reference, not an executable dependency.

`used` and `generated` are the attempt's own fields; `compared_with` and `selected_by` are the
comparison and decision records of Stage 2, because an assessment is not an ancestry. The
dependency graph (`transformed_from`, `composed_from` and a transfer's `base` edges) is validated acyclic, and a
manifest that names its own id is refused (`validate_acyclic`,
`a_transform_whose_source_is_its_own_digest_is_refused`). A source outside the set is allowed:
availability is a separate report (§8).

A revision made by a build of a `.mantra` document (issue #503, [`model-text.md`](model-text.md) "In a project")
carries an optional `built`: the build's manifest and, where it was given, the document, as objects; the recipe that
made this model of its source, with its report; and the digest of the events the recipe read. Without a build the
field is absent, so no earlier id moves.

- `mantra project add-build DIR` and the import of a bundle that keeps a build record register the model as written
  and each recipe's result, never the document's other builds. Every file is held to the manifest's digest before
  anything is written.
- A revision is used again where its bytes, its kind of derivation, its sources, its operations and its construction
  data are the same. The names of builds and recipes are labels and are not compared.
- The same bytes under two histories are two revisions. If the model as written could be either, the command names
  them and asks for `--base`. Descent from an edited base is recorded only as the caller's own word (`--revises`,
  `capture: asserted`).

## 6. The analysis fingerprint

`afp1:<sha256 of the canonical JSON of a ResolvedAnalysis>`: the command, the model digest and
semantic hash, the view id and the effective events digest, every request by role and digest,
the runtime policy, the resolved arguments after defaults, the engine version and the schema
versions consumed. Two things are left out because they never change a result: the policy's
`num_threads` and `lanes` (and the `--threads` and `--lanes` arguments that set them), and every presentation flag (`--progress*`, `-q`, `-v`, `--color`,
`--solver-telemetry`). The numerical mode stays in: `relaxed` is a different, declared result
(`docs/execution-contract.md`). Threads and lanes are recorded on the attempt.
`the_analysis_fingerprint_moves_with_each_effective_input` and
`the_analysis_fingerprint_ignores_threads_lanes_progress_flags_and_names` are the table.

Exact-input reuse, when it is enabled, matches on this fingerprint alone, records the source
attempt in `reused_from`, and never counts as a new replicate; a failed, cancelled or unknown
attempt is never a reuse source. Until it meets those tests it stays off; deduplication of
storage does not depend on it.

An imported bundle's analysis is taken from its command line and its artifacts. Since issue #503 its request
documents have the roles a step gives them, by the flag that passes each (`held_request`, `population_prior`), a
population prior among them, and its arguments leave out where the result went, where the model came from and the
path of a request the bundle has. Analyses recorded before keep their fingerprints.

## 7. Three transport forms

1. **The project-resident run record** (`mantra.run-record/v1alpha1`): a run bundle manifest
   whose payloads are digests into the project's object store, with the bundle-relative paths
   kept so materialization is exact, plus `run_id` (`run-<bundle id>`) and `attempt_id`.
   `RunRecord::from_bundle_manifest` and `to_bundle_manifest` round-trip the golden bundle's
   manifest byte for byte (`a_run_record_round_trips_the_golden_bundle_manifest`).
2. **The standalone run bundle** (`mantra.run-bundle/v1alpha1`), unchanged: self-contained,
   atomically published, verified by the existing verifier with no store. A missing bundle file is
   never read as an acceptable external reference, so there is no new bundle schema version.
3. **The project archive** (Stage 2, section 14): a snapshot and the closure of its retained
   artifacts, each payload once; a restricted export declares the payloads withheld or external
   and the operations that are unavailable, and never claims offline reproducibility it cannot
   give.

A project job writes its result as a run record directly: the command's one bundle-writing site
(`Ctx::write_bundle` in the CLI) gains a destination that hashes the events bytes already in
memory instead of copying them, so a run adds no second copy of its dataset. Ingesting a verified
standalone bundle splits it into objects and a run record; materializing a record writes a bundle
that passes the standalone verifier.

## 8. Store, publication, locking, verification

```text
<project>/
  project.json                 immutable
  refs.json                    tmp + fsync + rename; compare-and-swap on `generation`
  lock                         the writer lock for the refs swap (std::fs::File::try_lock)
  objects/sha256/ab/<hex>      written to objects/tmp/, fsynced, renamed, made read-only
  manifests/{revisions,data,views,analyses,attempts,runs}/<id>.json
  jobs/<job id>/               docs/job-contract.md; evictable once the attempt manifest exists
  steps/<name>/{source,output}/
  index/                       rebuildable; ignored by verification
```

Order: objects, then the manifests that name them, then refs. Manifests are content-addressed, so
two writers producing the same manifest compare bytes and discard; readers take no lock; the lock
guards only the refs swap, where a writer that read generation `n` may write `n + 1` and is
refused otherwise. Verification resolves every digest a manifest names and reports each payload
as one of six states, never merged: **missing**, **altered** (bytes do not match), **inaccessible**
(cannot be read here), **withheld** (deliberately not exported), **external** (kept at a declared
locator outside the project, not read here; Stage 2), **derivable** (not kept, by design: a filtered
view's dataset, derived from its present source; section 17). A standalone bundle never reaches
a project's store through an undeclared path.

Retention: manifests, reachable objects and the metadata of failed, cancelled and lost attempts
are durable; `jobs/` directories after registration, `index/` and `cache/derived/` are evictable. Collection is by
reachability from refs, comparisons, decisions and active job leases, has a dry run, keeps a
payload another reference still needs, and records what it removed as a seventh payload state,
**collected** (section 18).

**Finding projects (issue #467).** `mantra project find DIR [--max-depth N]` lists the projects at and
under a directory as a `mantra.project-find/v1alpha1`, by path, so that a frontend does not encode this
layout. Each has its path, id, name and layout version, the generation of `refs.json` (which every
change of a name raises) and the count of every manifest kind, under the names `project ls --kind`
takes.

- A project's own directories (`objects`, `manifests`, `jobs`, `steps`, `index`, `cache`) are not
  searched. Any other directory inside it is, so a nested project is found.
- An archive also holds a `project.json`; a directory with an `archive.json` is skipped whole.
  Symbolic links are not followed.
- A project of another layout, or one whose files do not read, is listed with `opens: false`, the reason
  and what its `project.json` says; its generation and counts are null, never zero.
- A directory that cannot be read is listed under `unread`, since a project below it is not found.

## 9. The copyable step directory

An external project manager, or a plain recursive copy, duplicates a
small subtree and the copy becomes new work in the same project without copying the project, its
history or the trial data:

```text
steps/step-001/source/      the copy boundary, small by construction
  step.json                 mantra.step/v1alpha1: project {project_id, name}, resolver, origin, inputs
  model.json                the complete editable package
  analysis.json             the analysis request before resolution
  runtime-policy.json
  run                       an optional launcher: `mantra project submit --step .` (a sh script;
                            on Windows run that command in the directory instead)
steps/step-001/output/      receipts and logs, never inside the copy boundary
```

The resolver is a locator, never identity: `relative {path}`, `env {var}` or `configured
{name}` (`new-step` writes the first by default, the path from `source/` to the project wherever
`--dir` put the step, or the second with `--resolver env:VAR`; no version reads a configuration
for the third yet, and `new-step` refuses it); a missing one fails with the three options named (rebind, fetch, materialize) and never
binds to a store by directory name. The origin pins the revision, view, analysis and attempt the
inputs were last refreshed from, and the manager's own ids beside them. `source/` holds no
attempt id, token, result or completion marker (`a_step_source_carries_no_attempt_identity_or_token`).
At submission the local model bytes are hashed: equal to the origin's, the revision is reused;
different, a new revision `transformed_from` the origin with `capture: unknown` is recorded; a
fresh attempt id is allocated every time, and a receipt goes to `output/`. A copy is not an
event: no copy time, recipe or scientific revision is invented because a directory moved.
The copy harness is `crates/mantra-cli/tests/project_cli.rs`
(`the_ordinary_copy_harness_siblings_chains_pre_execution_and_unrecorded_edits_and_relocation`).

As built, `runtime-policy.json` is *derived*, never authored: the CLI resolves a command's
runtime policy from its flags, so the one source of truth in a step is `analysis.json`
(`mantra.step-analysis/v1alpha1`: the command, its flags, its request documents by the flag that
passes them). `new-step` writes the policy those flags resolve to through the parser's own
`runtime_policy_of`, `submit` derives it again and refuses a step whose file differs, and the
registrar refuses a run whose recorded policy is not the one the analysis declared. After a
submission that recorded a new revision, `step.json`'s origin is refreshed to it (revision and
analysis, never an attempt), so the next copy chains from what was last submitted.

## 10. Finalization: who writes what

The command writes its result atomically, as today. The supervisor writes the job's exit record
(`docs/job-contract.md`). The registrar (`mantra project record-attempt`, Stage 1), run by the
submitting client on exit or by any reader that finds an exit record without an attempt
manifest, ingests the result and writes the attempt manifest; it is idempotent because the run
id is the bundle id and the attempt id is the job id. No reader ever marks work complete that
its records do not show complete. The readers that register are `project submit --wait`,
`project record-attempt --job`, a tuning sweep's driver and `mantra ui` (which registers on the
read that finds the exit record, before it shows the job ended, and when it opens a project).
Each goes through `attempt_of_ended_job`: an attempt already recorded is returned as it is, so
a reader whose environment differs from the supervisor's (a failed job leaves no run record,
and its attempt carries the registering process's environment) takes the supervisor's record
rather than being refused, and only an `unknown` record is replaced (issue #358).

## 11. Boundaries with the issues around this one

- #189: jobs own execution state and the TUI presents it; the project owns scientific
  organization and the references to artifacts; the ids are shared (§3.4).
- #176: a tuning sweep is a project activity whose candidates are revisions and whose runs are
  attempts; its summary can accompany the selected standalone bundle without a bundle per
  candidate. Built as section 20 and `docs/tuning.md`.
- #180: the stages of a sequential fit are attempts linked by `initialized_from`. A `fit-pipeline` step (issue #305, `docs/fit-pipeline.md`) is run that way: `project submit` starts a detached driver job (`project drive-pipeline`) that runs each stage as a `fit --stage-request` step of its own, on the step's revision or on the revision `initialized_from` its source stage's attempt (the same transfer `project transfer` makes, with an unconverged source accepted only under the stage's continuation policy), and writes `mantra.project-pipeline-run/v1alpha1` with every stage's attempt, revision and standing. Without `--wait`, `project submit` prints `mantra.pipeline-submission/v1alpha1` (issue #430): the driver job's id and directory and where its run will be written; the driver is not an attempt, so it has no step receipt. A transfer reads a first-order stage's `fit_stage_result` as it reads a marginal fit's `fit_estimates`.
- #202: a prior from a fit consumes a qualified uncertainty artifact by digest, never a name or
  an untyped parameter copy. `mantra prior from-fit --project P --attempt A` reads the attempt's
  `fit_estimates` and `parameter_uncertainty_report` by the digests its run record names
  (`transfer::prior_source_of`), and the written prior records both digests and the events'
  (`docs/population-priors.md` section 9). A fit's run records the prior document it read as the
  `population_prior` artifact.
- #236: an example from the library is a root with `imported_from` the library's digest.
- #287: a Nextflow task is a job whose supervisor is Nextflow; the job directory is the hand-off,
  and MANTRA ships no scheduler.
- #87 and #223: presentation artifacts (plot specs, model maps) carry the run and revision ids
  they were made from; they are never in a model package or its hash. Issue #87 put figures in the
  project (section 19): theme records, plotsets and figure manifests, each content-addressed.

## 12. What Stage 1 and Stage 2 build, and the tests they are held to

Stage 1 (built; section 13): the store (§8), `mantra project init|add-model|add-data|new-step|
record-attempt|submit|materialize|verify|ls|show`, ingestion and materialization (§7), the
run-record destination on the bundle-writing commands, the registrar (§10), the step harness (§9). Stage 2: comparison and decision records with
declared eligibility, the run table, standalone export, the archive with withheld states. The
issue's validation table maps to tests by row: snapshot versus history
(`identical_model_bytes_with_different_derivations_are_different_revisions`, the self-cycle
test), roots and composition (the composed and imported fixtures), stable identity (the
fingerprint tests; relocation and one-byte tampering in Stage 1), large-trial storage (a heavy
recipe in Stage 1, `D + NR`, not `N(D + R)`), data views (Stage 1 onward), crash and concurrency
(Stage 1), integrity versus availability (§8's four states, Stage 1), reuse (§6, if enabled),
scientific comparison (Stage 2), numerical preservation (the existing execution-invariance gate),
portability and migration (Stage 2).

## 13. Stage 1 as built (issue #288)

- **The store** is `mantra_project::Store` (`crates/mantra-project/src/store.rs`): objects
  published by temporary file, fsync, rename and `set_readonly`; manifests written once and
  compared by bytes (an identical write is discarded, a different one is a `Conflict`; the one
  replacement is an attempt recorded `unknown` that a later registration found ended);
  `refs.json` replaced whole under `std::fs::File::try_lock` on `lock`, with an optional
  compare-and-swap on the generation (`RefsMoved` names both generations; `Locked` names the
  holder's file). `verify` resolves every payload a manifest names to `present`, `missing`,
  `altered`, `inaccessible` or `withheld` (`objects/withheld/<hex>.json`, which a restricted
  export writes and this version only reads). No index is built. Registration
  (`register.rs`) publishes objects before the manifests that name them, and `record_run`
  refuses a run record while a payload it names is not present.
- **The commands** are `mantra project init | add-model | add-data | new-step | submit |
  record-attempt | materialize | verify | ls | show` (`crates/mantra-cli/src/project_cli.rs`),
  each printing the manifest it recorded or a report. `--name` on `add-model`, `add-data` and
  `record-attempt` sets a ref; `show`, `new-step` and `materialize` take an id or a ref name.
  `show` prints one shape, `mantra.project-show/v1alpha1` (issue #430): the manifest's `kind`,
  the `id` the argument resolved to, the `manifest`, and `payloads`, each payload the manifest
  names with its state under `--payloads` and null without it. `project artifact ID --kind KIND
  [--output FILE]` (issue #430) writes the one artifact of that kind a run holds, the run named
  by its id, an attempt's id or a ref, read from the store and checked against its digest
  (`Store::run_artifact`): stdout carries it as text, `--output` its exact bytes. A run with no
  artifact of the kind (its kinds listed), with two, an attempt that recorded no run, and an
  artifact that is withheld, external, collected, missing or no longer matches its digest are
  refused by name.
- **The run-record destination** is the CLI's one `Ctx::write_bundle`: under the hidden
  `--record-run PROJECT --attempt ID` that `submit` injects, the builder's bytes are published to
  the store and its manifest (`RunBundleBuilder::manifest`, the same computation the bundle
  writer makes) becomes `manifests/runs/run-<attempt id>.json`; the bundle id is the attempt
  id, nothing is written at `--bundle`, and the events object already in the store is not
  written again. A one-off run is unchanged.
- **Ingestion and materialization** (`ingest_bundle`, `materialize_run`): a bundle the
  standalone verifier accepts becomes objects, a revision, a data artifact and whole
  view, an analysis whose requests are the bundle's configuration and request artifacts and
  whose arguments are the recorded command line's flags, a run record that keeps the bundle's
  own id, and a completed, partial or failed attempt (`import-...`). The revision is the earliest
  one the project holds of exactly the same model bytes (issue #477), so a fit, a simulation and a
  search of one file are runs of one revision; the bundle's own provenance is its run record's.
  Where the project holds none, it is a new revision `imported_from` the bundle's manifest digest
  (adapter `mantra.run-bundle/v1alpha1`, capture `unknown`). A revision recorded by any other
  command stays its own, equal bytes or not: it says where that model came from. Its events are found the same way
  (issue #503): runs of one event document have one data artifact and view, whenever they are ingested, so the
  same analysis ingested twice is one analysis. A record materializes to
  a bundle the verifier accepts, byte for byte the golden bundle in the tests.
- **The registrar** (`record_attempt_from_job`): `mantra project record-attempt --job DIR`,
  run by `submit` on exit, is idempotent, refuses a job that has not ended, records an
  `unknown` job as unknown, and reads the run record `run-<job id>` the request names
  (`JobResult::RunRecord`).
- **Submission** is detached (issue #289): the submitter writes `request.json` with the
  run-record destination and the project binding, writes the receipt (the attempt id is the job
  id, known before the command runs), starts `mantra supervise-job` (`docs/job-contract.md`
  section 3) and prints the receipt. The supervisor injects the feed and destination flags,
  writes `supervisor.json` and `exit.json`, and runs the registrar when the command has ended.
  `project submit --wait` waits for that, registers again (idempotent) and prints the attempt.
  `mantra job cancel`, `attach` and `status` work on a project job as on any other.
- **Evidence**: `crates/mantra-project/tests/store.rs` holds the validation table's rows
  (identical bytes under two derivations share one object; a revision opens without its
  ancestors; relocation and alias changes preserve pinned inputs; one-byte tampering fails
  integrity; four distinct availability states; an interrupted publication leaves no record
  naming incomplete content; the refs swap is a compare-and-swap under the lock);
  `crates/mantra-cli/tests/project_cli.rs` the copy harness, the no-second-copy rule and the
  policy resolution; `validation/project/fixtures/store/` is a committed project the CLI, R and
  the parity matrix open; `bindings/r/tests/testthat/test-project.R` reopens a CLI-built project
  in R and the reverse.
- **Not built**: garbage collection (since built, section 18), the index, Windows (issue #292), exact-input reuse, Stage 2 (comparisons, decisions, export, archive;
  issue #290). The analysis's `arguments` are the flags as given, and `engine_version` pins
  the defaults they resolve under; resolution to values after defaults is not performed.

## 14. Stage 2 as built (issue #290)

- **Comparison** (`mantra.comparison/v1alpha1`, `cmp:<hex>`, `manifests/comparisons/`;
  `crates/mantra-project/src/comparison.rs`): a saved assessment over exact attempts, a
  reference and candidates, content-addressed like a revision (the recorder's time and agent are
  content, so two recordings are two comparisons sharing nothing but their candidates). Every
  candidate is listed with its **standing**, `compared`, `failed` (the attempt or its result
  failed, or its estimates do not parse) or `indeterminate` (not a fit, no result, a payload not
  present here), and counted; the reference must be comparable. Nine **checks** are recorded as
  the values they compared, never a bare bool: the data cut (the view's effective digest), the
  effective observations (records by state and subjects, from the events object), the objective
  declaration (its name with the quadrature's nodes and grid factor), the likelihood treatment
  (each endpoint's prediction source and the *class* of its observation law: the five built-in
  normal kinds are one class, `normal_family`, densities of the same observed value on the same
  scale with the same censored contribution, so a proportional and a combined error are two
  models under one treatment and their objectives rank; every other law is its own class by its
  declaration's canonical hash, censored slots included, so a log-normal, transform-both-sides,
  custom or discrete law never ranks against a normal-family one; the recorded value names the
  declaration's kind and hash and its class; issue #50 refined this from the declaration's hash
  alone, under which a residual-model alternative could never be ranked), the
  numerical mode, the parameter charts (every parameter shared by id; an unshared one is listed,
  not a failure), the uncertainty definition (operator, chart, provenance) and the population
  prior a fit maximized the posterior under, by digest or `none` (issue #202: a MAP objective is
  another function), and the **factor partition** (issue #316, below). The first five, the
  population prior and the factor partition gate the **ranking** verdict, all nine the
  **uncertainty** verdict (`unavailable` names a
  compared result without a report). Each compared result carries the objective by its name, its
  quadrature, convergence, the fit's settings, every estimate with the standard deviation and RSE
  its report declares and the interval only where draws were taken (the outermost draw quantiles,
  named; nothing is derived), the metric spectrum under its operator and chart with the null
  cutoff (`rank_tolerance`), the conditional-Hessian audit as the result reports it, and every
  subject's term of the objective with its status. **Subject differences** exist only where the
  ranking is commensurate: a row per subject of the data cut, failed and observation-less subjects
  included and counted in the totals. The objective is read through `mantra_fit::FitResult`, so a
  result that does not parse is a named standing, never a default. `mantra project compare`
  records it; `mantra ui` builds, shows and saves the same record (`docs/tui.md`). The
  assessment apart from the record's id, time, agent and note is a `ComparisonBody`, computed by
  `compare_loaded` over in-memory fits (`LoadedFit`: result, configuration, runtime policy,
  events, model, data cut) under whatever ids the caller names; `compare` loads the store's
  attempts and records the body. A model screening (issue #50, `mantra screen-models`) embeds
  the same body verbatim over its candidate ids, so its commensurability checks and the
  project's are one algorithm (`rule_holds`, `commensurability`).
- **Decision** (`mantra.decision/v1alpha1`, `dec:<hex>`, `manifests/decisions/`;
  `decision.rs`): over one recorded comparison, it freezes the comparison's whole candidate
  universe, its exclusions with reasons, its counts (candidates, eligible, failed, indeterminate,
  excluded), its criteria, the outcome (`selected` an attempt, or `indeterminate`), the rationale
  (never empty) and the decision it supersedes, which stays with its evidence. A selection outside
  the compared candidates, or an excluded one, is refused by name. A decision writes one manifest
  and removes nothing (`a_decision_freezes_its_universe_and_rationale_and_deletes_nothing`).
- **The run table** (`mantra.run-table/v1alpha1`, `run_table.rs`, `mantra project runs`): one
  row per attempt in id order with its analysis, fingerprint, command, revision and view (and
  the names that point at them), execution state, scientific status, run record and, for a fit
  whose estimates are present, the objective by its name and whether it converged; a result not
  readable is a note by its state. It carries no time of its own, so it is a function of the
  store and two readings are the same bytes.
- **The archive** (`mantra.project-archive/v1alpha1`, `archive.rs`, `mantra project export |
  import`): a directory holding `archive.json`, `project.json`, `refs.json`, every manifest and
  every retained payload once under `objects/sha256/`, written to a staging directory and renamed.
  Each payload's **disposition** is `included`, `withheld {reason}` or `external {locator,
  reason}`; `--withhold-data` withholds every data payload, `--external HEX=LOCATOR` declares one
  kept elsewhere, and the store's own withheld and external states are carried. A payload the
  store holds as missing, altered or inaccessible refuses the export: a damaged project is not
  shipped as a whole one. `operations_unavailable` names what a store imported from the archive
  cannot do (materialize a run, compare an attempt, submit on a view) and the state that stops it.
  Import creates the project or merges into the same one (a manifest with other bytes is a
  conflict), publishes objects, then manifests as their exact bytes, then the refs not already
  named, and verifies; a payload whose bytes do not hash to its name is refused. `verify` is still
  "every payload present": a restricted project is not whole, and its withheld and external
  payloads are counted by their own words (`payloads_withheld`, `payloads_external`).
  **Identifying fields** (issue #430): the exporting store keeps every field; the archive's
  copies of attempts and runs have each absolute path in `environment.cli_args` (a whole argument
  or a `--flag=PATH`) and each quoted one in `environment.frontend.call` made relative to the
  project root where it lies under it (written with `/` on every platform), and `<withheld>` where
  it does not; `archive.json`'s
  `agent.user` is dropped. `withheld_fields` names each field, its treatment
  (`paths_relative_or_withheld`, `dropped`) and the copies it changed. A content-addressed
  manifest is copied as it is, since its id is a hash over the field: `retained_fields` lists the
  manifests that hold `agent.user` or an analysis `arguments` path. Job records, the only place a
  hostname is kept, are never copied. An import into the store an archive came from accepts an
  attempt or run that differs from its own only in `environment` when the archive declares
  `withheld_fields`, and keeps its own (`an_export_withholds_paths_user_and_host_from_its_copies_and_merges_back`).
  `materialize` and `compare` refuse by the state's word. Standalone run export is
  `materialize`, unchanged, proven after a move to a clean root
  (`an_archive_moves_to_a_clean_root_imports_verifies_and_materializes`).
- **The fifth payload state**: `PayloadState::External { locator, reason }`, a marker under
  `objects/withheld/` with a `locator`; `Store::withhold_external` writes it. Withheld is a payload
  one cannot get; external is one kept at a locator; merging them is what the four-state rule
  forbade.
- **Evidence**: `crates/mantra-project/tests/comparison.rs` and `tests/archive.rs`,
  `crates/mantra-cli/tests/project_stage2.rs`, `crates/mantra-tui/tests/compare.rs`; the committed
  store holds one comparison and one decision over the golden fit, the five-iteration fit
  (`validation/run-bundle/golden_bundle_b`) and the surface exploration
  (`validation/project/README.md`).
- **Occasion-aware fits** (issues #50, #185): every fit is a `fit` attempt, and a comparison reads
  its `fit_estimates` by the result's `latent_structure` tag (`mantra_fit::AnyFitResult`), each
  fitter's result and configuration through its own type. An occasion-level fit is compared
  through the objective `LaplaceContinuous` of the joint subject and occasion effects, with
  `settings.latent_treatment` naming it, its occasion-aware uncertainty report's estimates and
  spectrum, and its subjects' terms; it ranks with single-level fits, and its uncertainty
  definition is its own.
- **Group-level fits** (issue #316): a group-, group-chain or group- and occasion-level fit's
  objective is a sum of independent **units**, one per group (a chain's per root unit), each the
  Laplace term of the unit's group and subject effects (`GroupTerm`: the unit, its member
  subjects, its term; the members' status is `in_group_term`). A fitted group-level result has
  every unit evaluated: a unit that fails fails the evaluation it is in. The **factor partition**
  rule records each fit's partition of the subjects into its units: `subjects (N)` for a fit summed
  over subjects, `groups by SITE: K blocks, sha256:...` (the digest of `{label: sorted members}`)
  for a group-level one. It holds where one candidate's partition refines the other's, compared by
  member sets, never by labels: subjects refine sites, so a single-level and a group-level fit of
  the same data rank, and two fits grouped by crossed covariates do not. Where a compared
  partition is coarser than subjects, the per-subject table gives way to **group differences**:
  one row per block of the join of the compared partitions (the finest partition each refines),
  each fit's term for it (its group's own term, or the sum of its member subjects' terms) and
  status (failed where a member failed in that fit, no observations where no member has one),
  with failed and observation-less units in the totals' denominators
  (`crates/mantra-project/tests/comparison_branches.rs`).
- **Not built**: exclusions and criteria from `mantra ui` (the CLI takes them); comparisons of
  mixture fits beyond what their `fit_estimates` parse as;
  a declared interval from a covariance alone (no report declares one, and none is made up); the
  index, garbage collection (since built, section 18), exact-input reuse, the storage benchmark
  (issue #291, since built), Windows (issue #292).

## 15. The worked example and what it added (issue #274, the last Stage 2 item)

`validation/project_example/` runs the nine user workflows of issue #274 as one project, the CLI
driving eight and a fresh R process the seventh, in `just validation`. Walking them against the
Stage 2 commands left gaps; this is what was built for them.

- **Transformation** (`crates/mantra-authoring`, re-exported by `crates/mantra-project/src/transform.rs`,
  `authoring.rs`; `mantra project transform REV --op ...`): a closed vocabulary applied to a complete package, `set_initial`,
  `set_covariance`, `add_peripheral` (a one-compartment component becomes the one-peripheral
  `mammillary_linear` with the same central disposition and dose handling), `set_residual_error`
  (the five built-in normal kinds; a residual parameter no likelihood reads is removed) and
  `add_covariate_effect` (power, linear or exponential, with a new coefficient), and `json_patch`,
  any RFC 6902 patch recorded under its own name. The output is loaded and compiled before anything
  is written; a refused or no-op transformation writes nothing. The revision is `transformed_from`
  its source, capture `recorded`, with the operations and a structural diff (paths name array
  members by `id`; a list of strings is read as a set). Opening it never replays them. The same
  vocabulary, with the authoring operations issue #59 added (`add_parameter`, `add_random_effect`,
  `add_individual`, `set_expression`, `set_component`, `add_endpoint`, `rename`, ...), is what
  `mantra model` applies to a file: `mantra_authoring::apply_operations` under `Gate::Compile`
  here and `Gate::Load` there (`docs/model-authoring.md`), so a file edit's operations replay as a
  revision through `project transform`. Issue #189's model authoring calls the same function
  rather than growing its own.
- **Composition** (`authoring::compose_models`; `mantra project compose DOC --child NS=REV`): the
  flattener of `mantra compose` over the children's revisions, named by revision so no semantic
  hash is looked up; the flattened package is `composed_from` every child, each with its structural
  component and the flattener's id map (`ChildRecord.ids`); the document and the record are objects
  of the revision, so verification and archives carry them. Composition joins children through
  declared ports; taking parts of several revisions into one structure is not supported.
- **Parameter transfer** (`transfer.rs`; `mantra project transfer --from-attempt A --to REV`): the
  estimates of a fit attempt that wrote its result, read as `mantra_fit::FitResult`, written into
  the target's package by stable id on its declared scale (population parameters, and covariance
  cells by effect pair where both effects sit in one source block). An explicit `--map` rename
  wins over a source of the target's own name, which is then listed as not transferred.
  `--unmatched refuse` refuses a target parameter the source lacks; an unconverged source is
  refused unless `--allow-unconverged`, which is recorded with the source's execution, status,
  objective name and conditional-Hessian findings. A target block declared by its factor is
  refused rather than refactored.
- **Corrections and staleness** (`correction.rs`; `mantra project add-data --corrects VIEW --reason
  TEXT`, `mantra project stale`): `mantra.data-correction/v1alpha1` (`cor:<hex>`,
  `manifests/corrections/`), a view superseded by another with its reason, content-addressed and
  written once; a second correction of a view, a self-correction and a loop are refused. The
  staleness report follows the corrections to the latest view, recomputes each affected analysis's
  `afp1` there with the inputs `record_analysis` resolved (first checking it reproduces the
  analysis's own fingerprint, else `not_reproducible`), and reports `requires_recomputation`,
  `pending` (recorded, no completed attempt) or `recomputed`. Earlier attempts are listed, never
  marked invalid; the report carries no time of its own.
- **Reopen, lineage, legacy** (`mantra project extract REV --model-file F`, `mantra project
  lineage REV`, `add-model --imported-from SOURCE [--adapter] [--certificate]`): extract writes a
  revision's exact bytes; `mantra.lineage/v1alpha1` lists derivation edges both ways with their
  capture (a warm start's attempt edge leads to that attempt's revision), the revision's analyses
  and attempts, corrected views, and the comparisons and decisions that name those attempts, which
  are never ancestry edges; an import of unknown history keeps its source as an object and invents
  no ancestor.
- **Fixed with it**: a stochastic `simulate` writes a bundle (configuration and report, failed
  tasks counted), so a project step can simulate; an attempt keeps its command's terminal failure
  message as `failure`; a new parameter's unit is required, as the grammar requires.
- **Evidence**: `crates/mantra-project/tests/authoring.rs` (a vanishing peripheral reproduces the
  source's predictions and a real one does not; a refused transform writes nothing; a composition's
  mappings are the flattener's and a mispinned one is refused; an import travels in the archive; a
  transfer copies by id with renames, refusals and the source's standing; a correction makes exactly
  the analyses on the earlier cut stale until a run with the predicted fingerprint exists; the
  lineage both ways), `crates/mantra-cli/tests/project_stage3.rs` (the same through the binary),
  the committed store's transform, transfer and correction with their fixtures
  (`validation/project/README.md`), and the example (`validation/project_example/README.md`).

## 16. The copy/edit/run workflow, measured (issues #274 and #291)

The external-manager workflow of section 9 is written for users in `docs/project-guide.md`
section 10. This section records what holds it and what it costs.

- **Location and resolver.** `mantra project new-step --dir PARENT` creates the step in a
  manager's own folder instead of `<project>/steps/`. The default resolver is the relative path
  from the step's `source/` to the project, computed on canonical paths, so a step under the
  project's `steps/` still gets `../../..` and a sibling copy resolves wherever the two
  directories sit. `--resolver env:VAR` binds a step that moves. A missing project names the
  three ways out; a project found by location is checked by id.
- **A step's positional request.** A step role named `request` is the command's positional
  `REQUEST`, the role an ingested bundle already gives that artifact. Before, a step of `explore`
  or `design-sampling` passed `--request PATH`, which the command refused.
- **The manager's ids.** `project submit --manager NAME [--manager-project ID]
  [--manager-step ID] [--manager-job ID]` records the ids the manager gives a submission
  (`mantra_jobs::ExternalIds`) on the job request, the receipt and the attempt. Each field is
  omitted when not given, so earlier records keep their bytes. The ids are never identity. A
  step's `origin.external` names the step its inputs were last recorded from, so a plain copy
  carries its source's ids; the copy's own ids are the ones its submission is given.
- **The generic harness.** In `crates/mantra-cli/tests/project_cli.rs`,
  `the_ordinary_copy_harness_siblings_chains_pre_execution_and_unrecorded_edits_and_relocation`
  covers pre-execution copies, chains, unrecorded edits, a copied historical receipt and
  relocation. `a_step_in_a_managers_own_tree_resolves_by_relative_path_or_by_variable_after_a_plain_copy`
  covers the issue's `shared-mantra/` and `manager-steps/` layout, a plain copy, an edit, both
  submitted without naming the project, and a variable-bound step moved elsewhere, refused
  unset and submitted set. `a_step_passes_its_request_role_as_the_positional_request_of_explore`
  covers the request role. Every copy in these tests is a plain recursive copy, with no MANTRA
  call.
- **The costs** (`validation/project_storage/`, issue #291) come from one project with a 1 GiB
  canonical event document. Its four data representations are stored once. 100 run records
  reference them, three of them submitted through the CLI, one from an edited copy and one from
  an unchanged copy. There are 101 `cp -R` copies of one step's `source/`. The store is
  `D + N R` within the steps and job directories. A copy is the same few kilobytes before any
  run and after a hundred, and in a project whose data are 2 KB. A standalone export of one run
  is `D_canonical + R`. The page renders the numbers from its stamped report, and
  `verify_project_storage.py` holds them to these statements.
- **Streaming storage.** Verification, export, materialization and import hash and copy payloads
  a buffer at a time (`Digest::of_reader`, `Digest::copy_hashing`, `Store::publish_file`,
  `Store::copy_object_to`), and archives and bundles are written by plain reads and writes,
  never filesystem clones. `register_data_file` streams every representation except the
  canonical events, whose summary needs the parsed document. `publish_run` neither clones its
  builder nor hashes the events a second time. The page has the memory before and after.

## 17. Data views beyond the whole document (issue #274)

A view is a source canonical events artifact plus a selection, resolved to an exact effective
dataset. `whole` is the document itself. `select` is a list of operations applied in order by one
rule, `mantra_project::views::resolve`:

- `keep_subjects {subjects}` and `drop_subjects {subjects, reason}` restrict the analysis
  population. Every named subject must exist, and the remaining subjects keep all their records in
  source order.
- `exclude_records {records: [{subject, source_row, reason}]}` turns the observation at that source
  row into `excluded_observation {value, reason}`. The record count is unchanged and the value is
  kept. A row holds several records (its series value, its covariate value and its observation),
  and the target is the row's one observation-class record. A row with no observation, or whose
  observation is censored, missing, aggregate or already excluded, is refused by name, so a BLQ or
  missing record keeps its state.
- `resample {seed, draws: [{source_subject, subject}]}` is a subject-level resample with explicit
  multiplicity. Each draw copies its source subject's records, covariate values included, under a
  synthetic id, in draw order. The seed records how the draws were made; resolution reads only the
  draws. `project add-view --bootstrap-seed S` writes them with SplitMix64: index
  `(x * n) >> 64` over the sorted subjects, id `boot-<seed>-<k>-<source>`.

Every operation must change the dataset, so no operation is a no-op. The result must compile as a
canonical document: each subject keeps one value per declared covariate, and records at a shared
time keep their explicit orders. It is written as `bind-data` writes a document. A view built from
another view (`add-view --from VIEW`) carries the base's operations followed by its own, over the
same source. Its id follows its content, so two selections are two views, and the same selection
recorded twice is one.

**Derived, not stored.** A filtered view pins `effective {digest, record_count, subject_count}`
by resolving once, and publishes no bytes. Its dataset's payload state is `derivable` while its
source is present. `Store::payload_path` returns the object, or derives the dataset into
`cache/derived/<hex>`, checks the digest, and refuses a source that no longer resolves to it. A
cache entry whose bytes do not match is derived again, never served. Every reader of events
bytes goes through it: submission, materialization, comparison and the TUI. `publish_run` stores
no events object for a derivable digest, so a run over a bootstrap replicate adds `R`, not a copy
of the data, and its record still names the pinned digest. An archive ships the source and
declares the dataset `derivable`. If the source is withheld or external, the view's operations are
listed as unavailable. `project verify` checks that a view's source exists and that a whole view
is its source's payload; `project verify --rederive` re-resolves every filtered view and holds it
to its pin. Resolution is deterministic for one engine version. A serializer change would show as
a digest that no longer resolves, never as a silent difference.

**Evidence.** `crates/mantra-project/tests/views.rs` holds the issue's "Data views" row:
- an exclusion keeps every record and changes only its targets;
- BLQ, missing and dose rows are refused;
- a restriction keeps each subject whole with its covariate;
- a bootstrap keeps multiplicity, synthetic ids, covariates and draw order, and composes with an
  exclusion;
- changed semantics never share an identity;
- the derivation, cache, rederivation and damaged-source cases;
- a run over a filtered view stores no events object, materializes and travels in an archive.

`crates/mantra-cli/tests/project_views.rs` submits a fit on a bootstrap view through the binary,
evicts the cache, materializes, and shows that a comparison across two cuts fails its data-cut
check and is kept out of one ranking. The committed store has one filtered view, `trial-excluded`
(`validation/project/fixtures/view_filtered.json`).

## 18. Garbage collection (issue #274)

`mantra project gc --project P [--apply] [--evict-jobs]` (`crates/mantra-project/src/gc.rs`,
`mantra.project-gc/v1alpha1`) is a dry run unless `--apply`. It removes no manifest. It also
removes no payload that a revision (its model and derivation objects), a data artifact, a whole
view or an analysis (its policy and requests) names. Inputs are never collected, so a step copied
anywhere still resolves.

**Roots.** A run is retained when any of these reaches it, and the report lists, for each retained
run, every root that reached it:
- a ref. An attempt or run name reaches that run; names are the pins, moved with
  `project set-ref` and `project remove-ref` under the generation compare-and-swap.
- every comparison: its reference and candidates.
- every decision: its candidates.
- a revision `initialized_from` the run's attempt.
- the attempt named by the origin of one of the project's own steps.
- **a lease**: a run that no attempt records, or whose attempt is `unknown`. Such a run is in
  flight, awaiting registration, or ingested without an attempt. This needs no scan of any jobs
  root, so a job under the user's jobs root is covered too.

**Collectable.**
- the payloads named only by unreached runs (their outputs), each removed after its marker
  `objects/collected/<hex>.json {digest, runs, recorded_at}` is written;
- objects no manifest names;
- `objects/tmp/` and the `.*.tmp` files of interrupted atomic writes under `manifests/` and the
  marker directories;
- `cache/derived/` and `index/`;
- with `--evict-jobs`, the `jobs/<id>/` directory of an attempt registered as ended. A job without
  such an attempt is a lease and is never touched.

An output of unreached runs that is not present as stored (altered, inaccessible) is kept and
listed as `kept_outputs`, so its damage is still reported.

**Collected, not missing.** `PayloadState::Collected {recorded_at, runs}` is the seventh state.
`project verify` counts it as `payloads_collected` and stays valid: the removal is the project's
own recorded decision, unlike a withheld payload, which marks a partial copy. Materialization
refuses by the word. An archive declares the payload `collected` (`PayloadDisposition::Collected`)
and lists the run's materialization as unavailable; its import keeps the marker. Publishing the
same bytes again removes the marker and the state is `present`.

**No race.** A collection takes `gc.lock` exclusively with a non-blocking try. While any
publication holds it shared, the collection is refused by name (`StoreError::Locked`), and it plans
again under the lock, so nothing published since a dry run is removed.
`Store::publication_guard` holds the lock shared, blocking while a collection runs. Every object
install, manifest and marker write takes it. So does each sequence that finds an object present
and then writes the manifest naming it, or reads objects it copies: registering models, data and
analyses, `publish_run`, `ingest_bundle`, compositions and imports, transfers, comparisons,
materialization, export and import. `Store::init` creates the empty lock file, so holding it in a
committed store writes nothing. A comparison computed before a collection removed a candidate's
output is refused when recorded, because once recorded it is a root.

**Evidence.** `crates/mantra-project/tests/gc.rs` holds the retention and crash/concurrency rows
on copies of the committed store, with one unnamed attempt ingested:
- a dry run leaves the tree byte-identical;
- an applied collection keeps every manifest, the refs and every input, and reports `collected`
  (verification valid, nothing missing);
- the unreached run refuses to materialize and every retained one materializes;
- leases (no attempt, `unknown` attempt) are kept;
- a name keeps a run and removing it releases it;
- leftovers, caches and job directories are removed, the last only on request;
- a damaged output is kept;
- a held guard refuses a collection and a held collection lock makes a writer wait;
- a registrar racing fifty collections loses no leased or retained payload;
- re-publication restores `present`;
- an archive round-trips the marker;
- a stale comparison is refused.

A mutation that stops keeping an analysis's policy, or that drops the install's guard, fails these
tests. `crates/mantra-cli/tests/project_gc.rs` runs the same path through the binary, and
`bindings/r/tests/testthat/test-project.R` through R.
`validation/project/fixtures/project_gc.json` is the dry run over the committed store: every run
retained, each with its roots.

## 19. Themes, plotsets and figures (issue #87)

Three manifest kinds hold a project's figures; `docs/plotting.md` section 6 says what each holds and
what the commands do.

| Kind | Schema | Id | Directory | Payloads |
|---|---|---|---|---|
| theme record | `mantra.theme-record/v1alpha1` | `thm:` | `manifests/themes` | none: the theme is inline |
| plotset | `mantra.plotset/v1alpha1` | `pls:` | `manifests/plotsets` | none: its documents are inline |
| figure | `mantra.figure/v1alpha1` | `fig:` | `manifests/figures` | the specification, the resolved theme, the check's summary, the documents, each export |

A theme record's and a plotset's id is the content id of section 3 (the id field removed). A figure's id
is the content id of its manifest with the id field **and `exports`** removed: each export prints the id
in its footer and carries it in its metadata, so the bytes cannot be part of what they name. The exports
are objects like any payload, verified by digest, and a figure is verified as a whole by drawing it
again from its specification, theme and settings (`mantra project verify-figure`).

Each kind may be named by a ref (`RefKind::Theme`, `Plotset`, `Figure`) and is listed by `project ls`,
shown by `project show`, verified by `project verify` (a figure's objects resolved to their payload
states, its runs, plotset and superseded figure present; a plotset's pinned runs and attempts, theme
record and superseded plotset present) and carried by an archive. A plotset records the theme record it
names by id, never by name; a source rule that is a query (`ref`, `latest`) is resolved only when the
plotset is rendered, and the figure records the run it gave. A
rendering may read a source from another run (`render-plotset --bind`, issue #466): the figure's
`plotset.bindings` then holds that rule under the source's name, part of its id and absent otherwise, so an
earlier figure keeps its id. A figure is current among those of its plotset, plot and bindings.

Nothing in a figure is overwritten. A new rendering of a plot that changed, or a lifecycle move
(draft, reviewed, final; forward only), is a new figure whose `supersedes` names the one before, which
stays; `project figures` lists those nothing supersedes.

Garbage collection (section 18) keeps every object a figure names, the run each figure read (a root
`figure <id>`) and the runs and attempts a plotset pins (`plotset <id>`): a figure is verified by
drawing it again, and its sources stay as long as it does. A rendering that fails leaves the documents
it published unnamed, and a collection removes them as orphans.

Two bundles written within one second had one id when the id was the time alone; a project ingesting
both refused the second as a conflicting run record. A bundle id is now `run-<yyyymmddhhmmss>-<4 hex>`
(`mantra_interop::bundle::new_bundle_id`, one function for every bundle-writing command), the hex mixing
the sub-second time, the process and a counter. Earlier ids stay valid; nothing parses one.

**Evidence.** `validation/plotsets/README.md` (every commit): a plotset over a project's runs rendered
and rendered again unchanged; the same VPC from simulations at 1 and 4 threads; the lifecycle; footer
and watermark defaults and overrides; detached copies traced; tampering with an export, a
specification, a manifest and a theme found by name; the project moved and archived with every figure
verifying; garbage collection keeping what figures read. `crates/mantra-cli/tests/figures_cli.rs` runs
the flow and its refusals through the binary, `crates/mantra-tui/tests/figures.rs` through the
workspace.

## 20. Tuning sweeps (issue #176)

A tuning sweep (`docs/tuning.md`) adds two manifest kinds and one link, and no second identity for
a run.

- **The inventory**, `mantra.tuning-inventory/v1alpha1`, `tinv:<hex>`,
  `manifests/tuning-inventories/`, is frozen before any trial runs. It pins:
  - the request (an object) and its hash without the runtime part;
  - the base revision and view;
  - the engine version;
  - every tuple of declared values in canonical order, as a candidate, a duplicate of an earlier
    tuple's candidate, or infeasible with a named reason;
  - each candidate's revision, model hash, full-data analysis and per-fold training analyses,
    keyed by the full-data analysis's fingerprint;
  - the held-out folds' views;
  - the counts and the cost estimate.

  The store refuses it unless its request object, base, candidates' revisions and analyses and
  fold views are present.
- **The activity link.** A trial is an ordinary attempt. Its job request's project binding
  carries `activity {kind: tuning, record: <inventory>, member: <candidate key>, role, fold?,
  rerun_of?}`, which the registrar copies onto the attempt (`Attempt.activity`). A garbage
  collection keeps every attempt linked to an existing inventory, so a collection in the middle of
  a sweep loses nothing. The registrar also refuses a run whose `engine_version` is not its
  analysis's (`engine_mismatch`): the engine is in the fingerprint, so a run another engine wrote
  is not a run of that analysis.
- **The report**, `mantra.tuning-report/v1alpha1`, `tun:<hex>`, `manifests/tuning-reports/`. It
  holds:
  - every candidate with its status, attempts, metrics, gates and unscored metrics;
  - the counts, the stop condition, the comparison and decision the selection was recorded as,
    and the outcome and rationale;
  - a scientific outcome digest that names no attempt, time or concurrency;
  - the report it supersedes, if any.

  `record_tuning_report` and `verify` hold it to the manifests it names: its candidates are its
  inventory's, in order, with the inventory's tuple counts and request hash, and every attempt it
  lists carries this inventory's activity for that candidate, role and fold.
- **The export.** A selected-run export (`project tune-export`) is a new standalone bundle. The
  selected run's files are written as they were, and the report, the inventory and a
  `mantra.tuning-export/v1alpha1` record are added as artifacts under a new bundle id. The
  published bundle and section 7's three transport forms are unchanged.

`register::resolve_analysis` computes an analysis's fingerprint from in-memory digests with
nothing written. A dry run fingerprints candidates it never records, and the analysis a trial's
submission records is the frozen one. `validation/tuning/README.md` is the evidence.

