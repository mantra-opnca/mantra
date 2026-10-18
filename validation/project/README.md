# Project contract fixtures and the committed store (issues #274, #288)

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

## The committed store (Stage 1, issue #288)

`store/` is a project built by the same generator through the Stage 1 store API with fixed times:
a root revision of the oral model, its events as a data artifact and whole view, a `fit` analysis
of the two with the policy `fit --max-iterations 2` resolves to, the names `base`, `trial` and
`base-fit`, a copyable step `steps/step-001`, and the golden bundle ingested as the completed
attempt `import-20261017-120000-0001` (its revision `imported_from` the bundle, its run record
keeping the bundle's own id). `the_committed_store_fixture_is_what_the_generator_builds_and_verifies`
holds every file to the generator and verifies the store; `mantra project ls | show | verify` open
it (`crates/mantra-cli/tests/project_cli.rs`), and so do the R parity cases of the same names
(`validation/r_cli_parity/`). The store's objects are read-only files; `just project-fixtures`
rebuilds the directory whole.

The acceptance rows of #274's validation table that Stage 1 answers are tests, not fixtures:
`crates/mantra-project/tests/store.rs` (shared storage under distinct provenance, opening without
ancestors, relocation and alias changes, one-byte tampering, the four availability states, the
interrupted publication, the refs compare-and-swap, the step locator and the submission's
disposition) and `crates/mantra-cli/tests/project_cli.rs` (a project built through the binary, a
step run as a job with one copy of its dataset, the ordinary-copy harness with sibling, chained,
pre-execution and unrecorded-edit copies, concurrent submissions, relocation and a stray copy,
ingestion of a standalone bundle, and the one resolution of a command's runtime policy).
