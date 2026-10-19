# Project contract fixtures and the committed store (issues #274, #288, #290)

The manifests of `docs/project-contract.md`, built from committed inputs so every id and digest is
real: the model `fixtures/one_compartment_oral.model.json`, the events
`fixtures/one_compartment_oral.events.json`, and the golden run bundle
`validation/run-bundle/golden_bundle/manifest.json`. `just project-fixtures` writes them
(`crates/mantra-project/examples/write_fixtures.rs`, `crates/mantra-plot/examples/write_plot_fixture.rs`);
`cargo test -p mantra-project --test contract` holds the committed files to what the generator
writes and to their contracts; `just schemas-check` validates each against its generated schema.
There are no measured numbers on this page, so it has no renderer.

| Fixture | What it states |
|---|---|
| `project.json`, `refs.json` | A project's immutable identity, and its names as a separate, mutable document with a generation for compare-and-swap. |
| `revision_root.json` | A root: `created`, no ancestor invented. |
| `revision_transformed.json` | The same model bytes recorded as a `transformed_from` the root with an operation: a second revision sharing one object. |
| `revision_second_root.json` | An independent discovery of the same bytes, asserted by a person: its own root, no merged history. |
| `revision_composed.json` | Composed from two revisions with component ids and a symbol mapping; no single parent. |
| `revision_imported.json` | Imported through an adapter with unknown ancestry, usable as is. |
| `data_source.json`, `data_binding.json`, `data_binding_report.json`, `data_events.json` | Source bytes, binding profile, binding report and canonical events as four artifacts, the canonical one naming the three it was derived from and its record, subject and fingerprint summary. |
| `view_whole.json` | The whole canonical document as a view that resolves to an exact effective dataset. |
| `analysis_fit.json` | A fit's resolved inputs with its `afp1` fingerprint; threads and the verbosity flag are not in it. |
| `attempt_completed.json`, `attempt_failed.json`, `attempt_cancelled.json` | Three occurrences of the analysis, with their execution state apart from the result's status; the failed and cancelled ones recorded like the completed one. |
| `run_record_from_golden_bundle.json` | The golden bundle's manifest as a project-resident run record; it round-trips to the committed manifest byte for byte. |
| `step.json`, `step_receipt.json` | A copyable step's descriptor (no attempt identity or token inside) and the receipt a submission writes outside the copy boundary. |
| `jobs/request.json`, `jobs/supervisor.json`, `jobs/exit.json` | The three records of a job directory (`docs/job-contract.md`). |
| `plot_spec_event_timeline.json` | A `mantra.plot-spec/v1alpha1` from the event-timeline builder, one series per record state. |
| `comparison.json` | Stage 2 (issue #290): the golden fit as reference against the five-iteration fit and the surface exploration: every check as the values it compared, the ranking and uncertainty verdicts, each compared result's estimates with the uncertainty its report declares (no interval: no draws were taken), its metric spectrum under its operator and chart with the null cutoff, and every subject's term; the exploration listed `indeterminate` and counted. Read from the committed store. |
| `decision.json` | The decision over it: the converged fit selected, the exploration excluded for what it is, the candidate universe frozen, the rationale and criteria recorded; nothing removed. |
| `run_table.json` | `mantra project runs` over the store: one row per attempt in id order with its names, states and, for a fit, the objective by its name; no time of its own. |
| `project_archive.json` | The `archive.json` of a whole export of the store: every payload `included`, no operation unavailable. |
| `revision_transformed_typed.json` | The worked example (issue #274): the root `transformed_from` with a recorded `add_peripheral` and its structural diff, a two-compartment model. Read from the committed store. |
| `revision_initialized.json` | The two-compartment revision `initialized_from` the golden fit attempt, its base the transform: every value taken, `Q` and `VP` kept as declared, the source converged. |
| `correction.json` | The trial view superseded by a corrected cut, with its reason. |
| `staleness_report.json` | The fit analysis on the earlier cut, requiring recomputation, with the fingerprint it would have on the corrected view. |
| `view_filtered.json` | A filtered view of the trial (issue #274): the trial view's operations plus one excluded observation with its reason; it pins its dataset's digest and stores no bytes. Read from the committed store. |
| `lineage.json` | The root's lineage: the transform and the warm start below it, its analyses and attempts, its corrected view. |

## The committed store (Stage 1, issue #288; Stage 2, issue #290)

`store/` is a project built by the same generator through the store API with fixed times:
a root revision of the oral model, its events as a data artifact and whole view, a `fit` analysis
of the two with the policy `fit --max-iterations 2` resolves to, the names `base`, `trial` and
`base-fit`, a copyable step `steps/step-001`, the golden bundle ingested as the completed
attempt `import-20261017-120000-0001` (its revision `imported_from` the bundle, its run record
keeping the bundle's own id; the name `golden`), and, for Stage 2, the five-iteration bundle
`validation/run-bundle/golden_bundle_b` as `import-20261017-120000-0002`, the surface
exploration `validation/explore/reports/cl_profile.bundle` as `import-20261017-120000-0003` and
the fit started at the truth values `validation/run-bundle/golden_bundle_c` as
`import-20261017-120000-0004`, one comparison of the four with the golden fit as reference
(`compared`; the two converged fits and the five-iteration one compared, the exploration
indeterminate) and one decision selecting it (`selected-for-report`), and, for the worked example
(issue #274), a recorded transform of the root into a two-compartment model (`two-compartment`), a
warm start of it from the golden fit (`two-compartment-warm`), and a corrected trial cut
(`trial-corrected`) whose correction leaves the fit analysis requiring recomputation, and a
filtered view (`trial-excluded`) whose dataset is derived from the trial's payload. `the_committed_store_fixture_is_what_the_generator_builds_and_verifies`
holds every file to the generator and verifies the store; `mantra project ls | show | verify | runs`
open it (`crates/mantra-cli/tests/project_cli.rs`, `project_stage2.rs`), and so do the R parity
cases of the same names (`validation/r_cli_parity/`); `mantra ui` opens it as four project runs
(`crates/mantra-tui/tests/compare.rs`). The store's objects are read-only files;
`just project-fixtures` rebuilds the directory whole.

The Stage 2 rows (issue #290) are tests too: `crates/mantra-project/tests/comparison.rs` (each
mismatched input, a data cut, an objective declaration, a likelihood treatment, an uncertainty
definition and a numerical mode, is a rewritten copy of the golden bundle ingested as its own
attempt, named in the checks and withheld from the ranking; failed and indeterminate candidates
stay in the counts; an injected conditional-Hessian audit is carried; a decision's refusals, and
that a decision changes one file and removes none), `tests/archive.rs` (the run table is a
function of the store; an archive moves to a clean root, imports, verifies and materializes a
run the standalone verifier accepts; a restricted archive names its withheld and external
payloads and what they stop) and `crates/mantra-cli/tests/project_stage2.rs` (the same through
the binary, with two real fits).

The acceptance rows of #274's validation table that Stage 1 answers are tests, not fixtures:
`crates/mantra-project/tests/store.rs` (shared storage under distinct provenance, opening without
ancestors, relocation and alias changes, one-byte tampering, the four availability states, the
interrupted publication, the refs compare-and-swap, the step locator and the submission's
disposition) and `crates/mantra-cli/tests/project_cli.rs` (a project built through the binary, a
step run as a job with one copy of its dataset, the ordinary-copy harness with sibling, chained,
pre-execution and unrecorded-edit copies, concurrent submissions, relocation and a stray copy,
ingestion of a standalone bundle, and the one resolution of a command's runtime policy).
