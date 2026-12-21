# Test coverage

What share of each crate's production code the tests that gate a change actually execute. It is a
floor and a ratchet, not a proof of correctness: a covered line says a test ran it, and the
[testing philosophy](../README.md) is what says the test would fail under the wrong implementation.

## The rule

- **Measured** by `just coverage`: `cargo llvm-cov` over the tests `just check` runs (library, binary and
  integration tests of every crate, and the one example with a test), merged binary by binary by
  `validation/scripts/coverage_merge.py` and reduced by `validation/scripts/coverage_summary.py` to lines,
  regions and functions of `crates/*/src`, per crate and per file ([`reports/coverage.json`](reports/coverage.json), stamped with its revision). Tests, examples and
  `crates/support` are not counted. The heavy tests (`just check-heavy`) and the on-demand studies are not run,
  so a path only they reach reads as uncovered. Test modules inside `src/` files are counted as lines, which
  lifts the percentages a little.
- **Floor** (the user's choice at issue #174): every crate holds at least **90% of its lines**
  ([`floors.json`](floors.json)). Each crate's floor is its measured value when the floor was last raised.
- **Ratchet**: `validation/scripts/coverage_ratchet.py` (the last step of `just coverage`) fails when a crate is
  more than a tenth of a point under its floor; `--update` raises floors to what the report measures and
  never lowers one. Lowering a floor is an edit to `floors.json` that a reviewer sees.
- **Not in `just check`**: the instrumented build and the instrumented tests are slow. Run
  `just coverage` before closing work that adds a crate or a large module, and commit the report and the floors.
- **A floor for every crate** (issue #324): `just check` runs `coverage_ratchet.py . --check-crates`, which
  needs no build and fails on a crate directory with neither a floor nor a reason under `no_executable_lines`
  in [`floors.json`](floors.json) (`mantra-api` only re-exports).

**Why the binaries are merged one by one.** `cargo llvm-cov report` hands every test binary to one `llvm-cov`
call, and `llvm-cov` keeps the first record of a function it meets. A binary that links a crate without calling
one of its inlinable functions (`#[inline]`, or small enough that rustc inlines it across crates) carries an
unused record of it with no counts, and when that binary sorts first the function reads as never run: the TUI's
`compare` test binary hid `transport_coordinate_tangent` from the manifolds test that calls it, so a crate's
number moved with tests added to other crates (mantra-manifolds read 0.09 under its floor at `458544c9d4` and
0.24 under it at `96fd97d7`, with no change of its own). The profile's counts are global, so a binary that used
a function reports its whole count: `coverage_merge.py` asks `llvm-cov` for each binary alone and keeps, per
function, its best-covered record, the rule `llvm-cov` applies to the instantiations of one function. For a single
binary its numbers equal `llvm-cov`'s own, file by file. `target/llvm-cov/html` is still `cargo llvm-cov`'s
single-call view and can show such a function as unrun.

The instrumented tests run on one rayon thread (`RAYON_NUM_THREADS=1`): the profile counters are shared, and
a multi-threaded instrumented fit contends on them (a 2-iteration fit took 44 s on one thread and 223 s on
four). A thread count never changes a result. Two tests that compare `sin` bit for bit between two code
paths are skipped there (the instrumented build compiles them to a result one ulp apart; they pass in
`just check` and in release builds).

## Coverage by crate

<!-- crates:start -->
Measured at `e67b4e9867`.

| Crate | Lines covered | Lines | Regions | Functions | Floor (lines) |
|---|---:|---:|---:|---:|---:|
| `mantra-aggregation` | 3,144 / 3,272 | 96.09% | 96.34% | 97.81% | 96.12% |
| `mantra-authoring` | 19,019 / 19,393 | 98.07% | 97.42% | 94.88% | 98.08% |
| `mantra-benchmark` | 1,434 / 1,524 | 94.09% | 91.72% | 86.36% | 94.09% |
| `mantra-causal-er` | 2,029 / 2,225 | 91.19% | 93.15% | 94.37% | 91.22% |
| `mantra-cli` | 26,018 / 28,290 | 91.97% | 87.68% | 80.57% | 93.09% |
| `mantra-data` | 7,566 / 7,626 | 99.21% | 98.31% | 96.89% | 99.33% |
| `mantra-design` | 13,524 / 14,189 | 95.31% | 95.50% | 94.78% | 95.20% |
| `mantra-discrimination` | 3,284 / 3,553 | 92.43% | 92.32% | 88.54% | 92.10% |
| `mantra-document` | 7,156 / 7,254 | 98.65% | 98.27% | 95.42% | 98.65% |
| `mantra-effect-discovery` | 3,186 / 3,511 | 90.74% | 91.94% | 85.06% | 90.74% |
| `mantra-engine` | 115,243 / 125,336 | 91.95% | 92.56% | 93.28% | 91.86% |
| `mantra-evidence` | 1,060 / 1,160 | 91.38% | 91.84% | 89.25% | 91.37% |
| `mantra-exchange` | 5,167 / 5,356 | 96.47% | 94.53% | 87.15% | 95.70% |
| `mantra-exec` | 1,962 / 1,987 | 98.74% | 98.79% | 98.21% | 98.74% |
| `mantra-explore` | 4,270 / 4,394 | 97.18% | 96.13% | 92.74% | 96.88% |
| `mantra-fit` | 67,531 / 74,409 | 90.76% | 91.47% | 92.38% | 90.73% |
| `mantra-frem` | 3,949 / 4,077 | 96.86% | 96.88% | 96.08% | 96.86% |
| `mantra-geometry` | 4,221 / 4,500 | 93.80% | 94.72% | 96.21% | 93.80% |
| `mantra-identifiability` | 4,323 / 4,531 | 95.41% | 96.04% | 95.67% | 95.29% |
| `mantra-information` | 38,003 / 39,462 | 96.30% | 96.61% | 96.88% | 96.42% |
| `mantra-interop` | 1,364 / 1,389 | 98.20% | 97.32% | 88.81% | 98.20% |
| `mantra-jobs` | 1,048 / 1,062 | 98.68% | 97.61% | 96.48% | 98.22% |
| `mantra-kernel-jit` | 234 / 248 | 94.35% | 94.04% | 58.82% | 94.35% |
| `mantra-manifolds` | 3,324 / 3,422 | 97.14% | 96.77% | 99.37% | 98.00% |
| `mantra-model` | 66,810 / 72,459 | 92.20% | 93.09% | 92.50% | 91.98% |
| `mantra-plot` | 20,880 / 21,469 | 97.26% | 97.40% | 96.39% | 97.35% |
| `mantra-plot-render` | 6,232 / 6,320 | 98.61% | 97.99% | 96.55% | 98.61% |
| `mantra-plot-spec` | 3,531 / 3,582 | 98.58% | 98.19% | 98.90% | 98.55% |
| `mantra-postre` | 12,077 / 12,492 | 96.68% | 95.88% | 94.91% | 96.70% |
| `mantra-predictive-check` | 8,721 / 8,868 | 98.34% | 97.94% | 95.06% | 97.91% |
| `mantra-project` | 8,205 / 8,910 | 92.09% | 88.64% | 75.18% | 91.52% |
| `mantra-qsp` | 7,131 / 7,681 | 92.84% | 93.53% | 92.67% | 91.19% |
| `mantra-reference` | 13,418 / 13,589 | 98.74% | 98.46% | 99.68% | 98.79% |
| `mantra-screening` | 10,432 / 10,662 | 97.84% | 97.22% | 95.61% | 97.84% |
| `mantra-sites` | 1,491 / 1,609 | 92.67% | 90.89% | 76.67% | 92.67% |
| `mantra-tui` | 11,266 / 11,488 | 98.07% | 97.13% | 89.62% | 98.18% |
| `mantra-tuning` | 2,439 / 2,609 | 93.48% | 91.64% | 71.90% | 93.48% |
| `mantra-types` | 1,639 / 1,738 | 94.30% | 94.09% | 80.00% | 94.70% |
| **workspace** | 512,331 / 545,646 | **93.89%** | 93.94% | 92.70% |  |
<!-- crates:end -->

## The files with the most uncovered lines

<!-- files:start -->
| File | Uncovered lines | Lines covered |
|---|---:|---:|
| `crates/mantra-model/src/lib.rs` | 2,790 | 90.95% |
| `crates/mantra-engine/src/ode.rs` | 1,793 | 90.26% |
| `crates/mantra-engine/src/lib.rs` | 844 | 93.74% |
| `crates/mantra-fit/src/joint_simultaneous.rs` | 788 | 81.77% |
| `crates/mantra-model/src/parameter_relations.rs` | 465 | 78.66% |
| `crates/mantra-engine/src/occasion_execution.rs` | 432 | 93.42% |
| `crates/mantra-engine/src/output_trace/compute.rs` | 421 | 82.10% |
| `crates/mantra-cli/src/lib.rs` | 390 | 94.48% |
| `crates/mantra-engine/src/mammillary.rs` | 372 | 89.91% |
| `crates/mantra-engine/src/derived_metrics/extended.rs` | 361 | 71.75% |
| `crates/mantra-engine/src/processed.rs` | 328 | 84.08% |
| `crates/mantra-cli/src/qsp_cli.rs` | 314 | 46.96% |
| `crates/mantra-engine/src/derived_metrics/sensitivity.rs` | 288 | 77.46% |
| `crates/mantra-engine/src/derived_metrics/compute.rs` | 281 | 82.01% |
| `crates/mantra-model/src/processed_values.rs` | 245 | 77.69% |
| `crates/mantra-engine/src/derived_metrics/series.rs` | 243 | 72.16% |
| `crates/mantra-cli/src/tuning_cli.rs` | 226 | 74.49% |
| `crates/mantra-engine/src/transit_absorption.rs` | 217 | 87.13% |
| `crates/mantra-fit/src/rtr.rs` | 210 | 89.78% |
| `crates/mantra-model/src/held.rs` | 202 | 91.84% |
<!-- files:end -->

## The slowest test binaries

`just coverage` builds the instrumented test binaries once and runs them concurrently, the slowest first by the
last run's times (`validation/scripts/coverage_run.py`, issue #431): run one at a time, the suite had grown to
about four hours. What is measured is unchanged: the same binaries, the same filters, one rayon thread each,
and profiles whose counts are sums, so the order and the overlap change no count.

<!-- binaries:start -->
841 test binaries, 7 at a time: 31 minutes of wall time for 198 minutes of binary time.

| Test binary | Seconds | Status |
|---|---:|---|
| `mantra-postre::library_search` | 1,835 | passed |
| `mantra-engine::kernel_program` | 804 | passed |
| `mantra-postre::projpred` | 682 | passed |
| `mantra-information::network_forward_gradient` | 602 | passed |
| `mantra-kernel-jit::passes` | 511 | passed |
| `mantra-postre::search` | 385 | passed |
| `mantra-screening::invariance` | 356 | passed |
| `mantra-engine::mammillary_matrix_exponential_backend` | 314 | passed |
| `mantra-engine::tape_program` | 270 | passed |
| `mantra-engine::tsit45_jet` | 268 | passed |
| `mantra-screening::screen` | 263 | passed |
| `mantra-fit::likelihood_library_recovery` | 235 | passed |
| `mantra-engine::lib` | 225 | passed |
| `mantra-cli::postre_cli` | 221 | passed |
| `mantra-qsp::fit` | 207 | passed |
<!-- binaries:end -->

## Regenerate

```sh
just coverage                                   # the report, the HTML under target/llvm-cov/html, the ratchet
python3 validation/scripts/render_coverage.py . # this page from the report and the floors
python3 validation/scripts/coverage_ratchet.py . --update   # raise floors after adding tests
```

## History

- 2026-10-16 (issue #174): first measurement, 90.66% of lines workspace-wide, with mantra-api (75%),
  mantra-cli (78%), mantra-design (84%), mantra-interop (86%) and mantra-fit (87.6%) lowest. The floor was
  set at 90% per crate; tests were added to the crates under it.
- 2026-11-10 (issue #324): the ratchet had failed on 21 crates since at least `d800e750`. The measurement
  had not changed since the floors were last raised (`35bec8e7`): the recipe and the merge are the same, and
  crates whose code did not change read the same lines (mantra-jobs 782 / 802, mantra-manifolds
  3,216 / 3,278). Coverage had fallen: `crates/*/src` grew from 282,791 to 362,182 lines over about 260
  commits without a `just coverage`, and its uncovered lines from 16,812 to 34,168. Most of that was #87's VPC,
  NCA and plot code, which only `just validation` ran (mantra-predictive-check 36.9%, mantra-plot 78.6%), and
  three crates had no floor. Tests were added to every crate under its floor, and the floors set:
  - **back above their old floors**: authoring, data, design, exec, explore, geometry, identifiability,
    information, reference, screening, tui, types. Their floors were raised to what they measure now.
  - **first floors**: mantra-plot-render 97.13, mantra-plot-spec 97.26, mantra-predictive-check 97.57.
  - **lowered to what they measure**: mantra-cli 96.52 → 92.26, mantra-engine 92.69 → 91.75, mantra-fit
    92.33 → 90.31, mantra-model 92.58 → 91.06, mantra-plot 99.60 → 95.59, mantra-project 96.17 → 90.89.
    Getting back to each old floor would have taken 400 to 2,000 more covered lines per crate, nearly all
    of it in code `just validation`'s studies already run. Each of these is above the 90% minimum.

  The workspace is at 93.12% of lines. `just check` now fails on a crate with no floor
  (`coverage_ratchet.py --check-crates`), so the next new crate is caught at the commit that adds it. The
  tests found ten defects, fixed in the same change, among them VPCs of occasion and group plans read
  with their effects ignored, and a derived series view that counted a censored value as a failed
  simulation.
- 2026-11-18 (issue #54): measured at `f6f666ce`, 93.23% of lines workspace-wide. The ratchet failed on four
  crates by less than a point. Treat these numbers as a minimum, not a clean measurement:
  - **Patched run.** `mantra-tui`'s remote-job test needs `target/debug/mantra`, which a `cargo clean` before the
    run had removed. The tests of `mantra-tui`, `mantra-tuning` and `mantra-types` were rerun on their own without
    a clean. That rerun's feature set rebuilt 56 crates, and `llvm-cov` reported 744 functions with mismatched
    data. The report's `working_tree_dirty` is from uncommitted validation scripts, not source.
  - **Drops in unchanged files.** mantra-plot-spec (97.21 against 97.35, `labels.rs` +3 uncovered lines) and
    mantra-tuning (91.83 against 92.65, `plan.rs` +20) dropped in files with no change since the last measurement.
  - **Gaps from #54.** mantra-geometry (92.66 against 92.78) and mantra-project (90.76 against 90.90) are down by
    the refusal arms #54 added: the geometry chart's `CompleteDataLouis` refusal, and `fit_estimates_of`'s SAEM
    and importance-sampling refusals. Tests for both were added after this measurement
    (`geometry_refuses_the_louis_information_by_name`,
    `a_search_seed_from_a_saem_or_importance_attempt_is_refused_by_name`).
  - **Floors.** The floors were not changed. The next full `just coverage` is the measurement to raise them from.
- 2026-11-20 (issue #339): measured at `59435c01` on a clean tree, 93.21% of lines workspace-wide, in one pass:
  the recipe now builds `target/debug/mantra` before the instrumented run, so `mantra-tui`'s tests ran with
  the rest and nothing was patched. `llvm-cov` still reported 444 functions with mismatched data. Every test
  passed, and the floors of 12 crates were raised to what they measure. Two crates were below their floors:
  - **mantra-manifolds** (98.00 against 98.15). `eigen.rs` (552 of 557 lines covered) moved to
    `mantra-model`, which leaves a smaller crate with the same uncovered lines: no remaining file lost a
    covered line. Its floor was lowered by hand to 98.00.
  - **mantra-tui** (97.94 against 98.17). The new uncovered lines are the stage-result display #344 added
    (`open.rs` 28 → 38 uncovered, `views/details.rs` 5 → 21). A test for it was added after this
    measurement and is not measured here
    (`a_stage_bundle_shows_its_stage_a_marginal_stage_its_fit_and_a_pipeline_is_named_ambiguous`). The floor
    was not changed, so the next full `just coverage` checks it.
- 2026-12-09 (issues #379, #368): a full run at `4fe67788` merged with the profiles of the tests added
  after it, 93.65% of lines workspace-wide. The full run alone left `mantra-cli` (91.59), `mantra-postre`
  (96.40), `mantra-project` and `mantra-tui` under their floors: the R parity cases were the only callers of
  `postre export`, `postre decide` and `held-out-density`, and nothing reached the group-LASSO branches
  #368 added to the comparison, the information criteria, the request page and the benchmark's refusals.
  Tests for each were added (`crates/mantra-cli/tests/postre_export_cli.rs` and one test in each of the
  other crates) and rerun under the full run's build (`cargo llvm-cov --no-report --workspace --lib --bins
  --tests -- NAMES`): profiles from a `-p CRATE` build are of a binary with another feature set, whose
  records the merge keeps apart, so they credited few of the new lines. The report says the tree was dirty
  because those tests were uncommitted when it was summarized; no source under `crates/*/src` was. Four
  crates stay below their floors, as at the last measurement (#376): `mantra-benchmark` (90.75, up from
  90.69), `mantra-engine` (91.70), `mantra-information` (96.26) and `mantra-screening` (97.40). The floors
  were not changed.
- 2026-12-11 (example-library batches 1-4: #382-#396, #402, #403, #405): a full run at `3de4d61e` merged with
  the profiles of the tests added after it, 93.66% of lines workspace-wide. The full run alone left nine crates
  under their floors. Five of them had lost lines to the batches' code:
  - `mantra-authoring` (96.39): the grammar text form and the chain, rule and register operations, which only
    the R parity cases reached;
  - `mantra-cli` (92.83) and `mantra-model` (91.67): the new `model` subcommands and the shared chain's
    refusals;
  - `mantra-discrimination` (91.72): a chain left out with its members;
  - `mantra-predictive-check` (97.36): the hidden-Markov derived-metric refusal and an observed record of an
    undeclared endpoint.

  Tests for each were added and rerun under the full run's build (`grammar_text::tests`,
  `chain_rule_register_operations.rs`, `shared_chain_refusals.rs`, and one test in each of the CLI, engine,
  discrimination and predictive-check suites). The grammar text tests found two defects, both fixed in the same
  commit: an enum written as several alternatives refused a wrong word naming only the last alternative, and a
  quoted field name the writer prints did not read back. `mantra-engine` (91.71) is back above its floor.
  Three crates stay below their floors (#376): `mantra-benchmark` (90.75), `mantra-screening` (97.40), both
  unchanged since the last measurement, and `mantra-information` (96.23, from 96.26). Information's new
  uncovered lines are the prior-floored grid anchor's derivative paths in `agq_closure.rs` (#403), which only
  the heavy tests run (`just check-heavy`). Five floors were raised; none was lowered.
- 2026-12-18 (issues #433-#436): a full run at `a98935ab` on a clean tree, 93.85% of lines workspace-wide,
  every crate at or above its floor. The first full run of the batch, at `c9bd04ef`, left `mantra-types` at
  94.25 against 94.63: the new `JointPassRealization`'s name parser had no test and its name accessor no
  caller. The test was added and the accessor removed (`every_offered_joint_pass_name_parses_and_no_other_does`).
  Rerunning only that test under the full run's build credited the crate with 90.83, because removing the
  accessor changed the crate's source and so its instrumented build. A change to source, not only to tests,
  needs a full run, which this one is. `mantra-information` (96.32) sits exactly on its floor less the slack.
  The batch's new files measure `factored_adjoint.rs` 97.16%, `tsit45_jet.rs` 92.17%, `factored_joint.rs`
  86.74% and `factored_dynamics.rs` 86.33% (the last two: refusals by name of plans the factored pass does not
  cover). 19 floors were raised; none was lowered.
