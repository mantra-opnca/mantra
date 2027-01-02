set shell := ["zsh", "-cu"]
# Issue #294: on Windows, run just from Git Bash (whose `bash` precedes WSL's System32 bash.exe on its
# PATH); `python3` is the uv environment below (README.md).
set windows-shell := ["bash", "-cu"]

# Issue #174: a validation output depends on its inputs alone. Figures get no date and SVG ids from a
# fixed salt (`validation/matplotlibrc`); NumPy and SciPy reduce on one thread. The validation gate
# (`compare_validation_reports.py --gate`) holds every rerun to the committed evidence.
export SOURCE_DATE_EPOCH := "0"
export MATPLOTLIBRC := "validation/matplotlibrc"
export OMP_NUM_THREADS := "1"
export OPENBLAS_NUM_THREADS := "1"
export VECLIB_MAXIMUM_THREADS := "1"
# Issue #294: scripts read and write UTF-8 whatever the platform's locale encoding (cp1252 on Windows).
export PYTHONUTF8 := "1"
# The suffix of a built executable, for a path handed to a program that checks it exists (issue #294).
exe := if os_family() == "windows" { ".exe" } else { "" }

# Every recipe's `python3` (and every Python a script spawns) is the repository's environment:
# `.venv`, built by uv from `pyproject.toml` and `uv.lock` with the versions the committed evidence
# was produced under, never whatever interpreter the machine's PATH holds. `uv sync --frozen` is a
# tenth of a second when the environment is current and refuses a lock that disagrees with pyproject.
# On Windows (issue #294) the environment's executables are in `Scripts`, PATH is `;`-separated and
# native, so the directory is `justfile_directory()`, not Git Bash's `/c/...` `$PWD`; and a uv
# environment there has no `python3.exe`, so one is copied from its `python.exe`, without which
# `python3` would fall through to the machine's interpreter.
venv_bin := if os_family() == "windows" { ".venv/Scripts" } else { ".venv/bin" }
path_separator := if os_family() == "windows" { ";" } else { ":" }
export PATH := `uv sync --frozen --quiet >&2 && if [ -e .venv/Scripts/python.exe ] && [ ! -e .venv/Scripts/python3.exe ]; then cp .venv/Scripts/python.exe .venv/Scripts/python3.exe; fi` + justfile_directory() / venv_bin + path_separator + env("PATH")

# Issue #294: `cargo fmt --all` hands every target's root file to one rustfmt call, which on Windows is
# longer than a command line may be (os error 206); there the packages are formatted one at a time.
[unix]
fmt:
    cargo fmt --all

[windows]
fmt:
    for package in $(cargo metadata --no-deps --format-version 1 | python3 -c 'import json, sys; print(" ".join(p["name"] for p in json.load(sys.stdin)["packages"]))'); do cargo fmt -p "$package"; done

[unix]
fmt-check:
    cargo fmt --all -- --check

[windows]
fmt-check:
    status=0; for package in $(cargo metadata --no-deps --format-version 1 | python3 -c 'import json, sys; print(" ".join(p["name"] for p in json.load(sys.stdin)["packages"]))'); do cargo fmt -p "$package" -- --check || status=1; done; exit $status

# The checks that compile nothing: the consistency scripts and the rendered tables. A pull
# request runs these in GitHub Actions (docs/ci.md); `check` runs them first.
check-consistency:
    python3 validation/scripts/check_execution_layer.py .
    python3 validation/scripts/check_optional_backends.py .
    python3 validation/scripts/check_evidence_tiers.py .
    python3 validation/scripts/check_test_rules.py .
    python3 validation/scripts/check_script_portability.py .
    python3 validation/scripts/check_readme_markers.py .
    python3 validation/scripts/check_on_demand_classes.py .
    python3 validation/scripts/test_on_demand_classes.py
    python3 validation/scripts/test_compare_validation_reports.py
    python3 validation/scripts/test_check_denominator_conservation.py
    python3 validation/scripts/test_render_all.py
    python3 validation/scripts/test_run_on_demand.py
    python3 validation/scripts/test_release.py
    python3 validation/scripts/test_run_validation.py
    python3 validation/scripts/test_time_recipe.py
    python3 validation/scripts/test_agent_context_hook.py
    python3 validation/scripts/test_coverage_ratchet.py
    python3 validation/scripts/test_coverage_run.py
    python3 validation/scripts/coverage_ratchet.py . --check-crates
    python3 validation/scripts/test_code_harmonization_census.py
    python3 validation/scripts/code_harmonization_census.py . --check
    python3 validation/scripts/run_validation.py . --check-plan
    # Every example the validation recipe or a script names exists (the prologue's own check).
    python3 validation/scripts/build_validation_examples.py . --list > /dev/null
    just check-renders

# Per-change gate: fmt, clippy `-D warnings` over every target, and the whole test suite.
# Measured at issue #174: 6.5 min after a change to the engine (it rebuilds the debug tests). It must stay cheaper than `just validation` (~16 min); keep heavy runs in their own recipes
# (`just check-heavy` runs the `#[ignore]`d recovery/uncertainty tests the gate leaves out).
check:
    just fmt-check
    just check-consistency
    cargo clippy --workspace --all-targets -- -D warnings
    cargo test --workspace --lib --bins --tests
    cargo test -p mantra-fit --example generic_ode_admissibility

# Issue #174: every README block rendered from a committed report is what that report renders to.
# Pure Python over committed files, a second or two; `just check` runs it, so a page cannot be
# committed stating numbers its reports do not hold. `just validation` renders the every-commit pages
# in write mode, and its gate reports what moved.
check-renders:
    python3 validation/scripts/render_all.py . --check

# Issue #174: run on-demand recipes on a clean tree and record the revision each report was computed at
# (`validation/provenance.json`) and which recipe wrote it (`validation/recipes.json`):
# `just on-demand agq-evidence ferx-fixed-point`, or `just on-demand --stale 100` for the core and default recipes
# whose reports are 100 or more source commits behind, or `just on-demand --class core,default --budget 120` for those
# classes up to two hours (never-run ones first, then the oldest). Each recipe has a class in
# `validation/on_demand.json`: `core` (a stated guarantee), `default` (what a live default rests on), `record` (a
# closed decision) and `heavy` (a quarter of an hour or more); only core and default are swept, the others are named.
# `just on-demand --list` shows the class and what a recipe cost. Commit the code first, then the reports it wrote.
on-demand *args:
    python3 validation/scripts/run_on_demand.py . {{args}}

# Issue #174: rewrite every README block from its reports (`validation/renderers.json`). `just validation`
# does this itself; run it after an on-demand study that wrote reports. Issue #427: also the method credits
# page, `docs/references/README.md`, from `bibliography.json` and `methods.json` (a cargo test holds it).
render:
    python3 validation/scripts/render_all.py .
    cargo run -q -p mantra-cli -- references --format markdown > docs/references/README.md

# Issue #279: every on-demand report (one `just validation` does not rewrite), the revision it was
# computed at and how many commits have touched crates/*/src since, oldest first. A listing, not a
# gate. `just evidence-age --by-layer`, `--min-commits 100`, `--path validation/iov`, `--all`.
evidence-age *args:
    @python3 validation/scripts/evidence_age.py . {{args}}

# Issue #236: the model example library under `examples/` (`examples/README.md`). `examples-check` is
# the quick, offline tier: catalog and metadata, schemas, compilation, each example's regenerated data
# and its quick workflows compared with `expected/`. `examples-full` runs every workflow, the slower
# fits included; `examples-refresh` rewrites `expected/` (review the diff). A regression check of the
# examples, not validation evidence.
examples-check *args:
    cargo build -q --release -p mantra-cli
    python3 examples/tools/test_examples.py
    python3 examples/tools/examples.py check {{args}}

examples-full *args:
    cargo build -q --release -p mantra-cli
    python3 examples/tools/examples.py check --tier full {{args}}

examples-refresh *args:
    cargo build -q --release -p mantra-cli
    python3 examples/tools/examples.py refresh {{args}}

# On demand (issue #234): the recovery, uncertainty and Laplace-exactness tests that take over ~10 s each
# in a debug build and are `#[ignore = "heavy: run with just check-heavy"]` so `check` stays a fast gate.
# Run it before closing anything that touches mantra-fit's population-mixture, group/period chain,
# likelihood-library, MBMA or TTE code paths.
# Built under the `heavy` profile (issue #313): opt-level 3 without `release`'s thin LTO and
# codegen-units = 1, which took 75 min to build the test binaries after an engine change. Measured at
# issue #313: the build is 8 min cold and about 1 min after a change to mantra-engine's interface; the
# tests run 21 min (416 test binaries, serially; `likelihood_library_recovery` is 9.5 min of it and
# `tte_validation` 6), about 8% slower than the same tests built under `release`.
# Only the targets that can hold a test are built (library and binary unit tests, `tests/`). Without
# the target flags `cargo test` also builds all 155 examples optimized, none of which has a test:
# about an hour of a cold build on this machine, measured at issue #275.
# A test ignored for any other reason is named `on_demand_*` and run by its own recipe
# (`validation/scripts/check_test_rules.py`), so this recipe skips it.
check-heavy:
    cargo test --workspace --profile heavy --lib --bins --tests -- --ignored --skip on_demand_

# Test coverage of the production sources (issue #174): the tests `just check` runs, instrumented by
# `cargo llvm-cov` (`cargo install cargo-llvm-cov --locked`; `llvm-tools-preview` is in
# rust-toolchain.toml). Writes validation/coverage/reports/coverage.json (per crate and per file:
# lines, functions, regions) and an HTML report under target/llvm-cov/html. It builds its own
# instrumented target (target/llvm-cov-target), so the first run compiles everything.
# Not part of `check`: the instrumented build is slow. The tests run on one rayon thread: the profile
# counters are shared, and a multi-threaded instrumented fit contends on them (a 2-iteration
# fit took 44 s on one thread and 223 s on four); a thread count never changes a result. Two tests that
# compare `sin` bit for bit between two code paths are skipped: the instrumented build compiles them to
# a result one ulp apart (they pass in `check` and in release). The first run measured 46 minutes; run
# one binary at a time the suite had grown to about four hours, so the binaries now run concurrently
# (issue #431), each binary's time recorded in the report.
coverage:
    cargo llvm-cov clean --workspace
    # mantra-tui's tests run `target/debug/mantra`; build it first, or they fail and their files are
    # measured short (issue #339).
    cargo build -p mantra-cli --bin mantra
    # Issue #431: the test binaries run concurrently, the slowest first (coverage_run.py), each on one
    # rayon thread; the binaries, the profiles and the report are those `--no-report` would give.
    python3 validation/scripts/coverage_run.py . --skip fixed_first_order_matches_forward_value_bit_for_bit --skip forward_value_owned_operations_are_bit_identical_to_the_allocating_ones
    RAYON_NUM_THREADS=1 cargo llvm-cov --no-report -p mantra-fit --example generic_ode_admissibility
    mkdir -p target/llvm-cov
    cargo llvm-cov report --json --summary-only --output-path target/llvm-cov/summary.json -v 2> target/llvm-cov/report-command.txt
    cargo llvm-cov report --html
    python3 validation/scripts/coverage_merge.py . target/llvm-cov/report-command.txt --out target/llvm-cov/merged.json
    python3 validation/scripts/coverage_summary.py . target/llvm-cov/merged.json
    python3 validation/scripts/coverage_ratchet.py .
    python3 validation/scripts/render_coverage.py .

# On demand (issue #339): the code-harmonization census, written to
# validation/code_harmonization/reports/inventory.json and stamped with the revision it read; the
# tables of docs/code-harmonization-g3.md render from it. A few seconds. `just check` runs its
# `--check`, which needs no inventory.
code-harmonization-census:
    python3 validation/scripts/code_harmonization_census.py .

# On demand: the hidden-Markov spike's cost table (wall-clock seconds) and its information audit,
# `validation/hidden_markov_spike/README.md`. Rewrites both reports; about a minute in release.
hidden-markov-spike-reports:
    cargo test --release -q -p mantra-engine --test hidden_markov_spike -- --ignored on_demand_cost_report

# On demand: the three-tier profiled-Laplace bias spike over six seeds (RQ6 of
# `validation/nested_random_effects/README.md`); prints its table and writes
# reports/group_hub_multi_tier_spike.json. About 2 minutes.
nested-group-hub-multi-tier-spike:
    MANTRA_NESTED_GROUP_HUB_REPORT_DIR=$PWD/validation/nested_random_effects/reports cargo test --release -q -p mantra-fit --test nested_group_hub_multi_tier_spike -- --ignored --nocapture on_demand_

# On demand (issue #81, RQ2 Study A): the joint penalized-MAP estimate on the group-hub toy, written to
# validation/nested_random_effects/reports/group_hub_joint_map_spike.json for the README. The same test
# runs in `just check` without the env var and writes nothing. Seconds.
nested-group-hub-joint-map-spike:
    MANTRA_NESTED_GROUP_HUB_REPORT_DIR=$PWD/validation/nested_random_effects/reports cargo test -q --release -p mantra-fit --test nested_group_hub_spike

# On demand (issue #49): simulation-estimation of population designs, the full tier (200 keyed
# replicates per design over eleven scenarios, the Laplace search included),
# `validation/design_simest/README.md`. About half an hour. Run it on a clean tree
# (`just on-demand design-simest`) and commit the reports.
design-simest:
    cargo build --release -p mantra-cli
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/design_simest_evidence.py . --mode full
    python3 validation/scripts/render_design_simest.py . --mode full

# On demand (issue #49): mantra's design information against PopED 0.7.0 and PFIM 8.0.1,
# `validation/design_comparison/README.md`: the FIM, criterion, time gradient and optimized designs
# through certified translations. Needs R with both packages; about 15 minutes (PFIM's PSO). Run it on
# a clean tree (`just on-demand design-comparison`) and commit the reports.
design-comparison:
    cargo build --release -p mantra-cli
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/design_comparison_evidence.py .
    python3 validation/scripts/render_design_comparison.py .

# On demand (issue #43): the R/CLI parity study, `validation/r_cli_parity/README.md`. Every
# subcommand but `schema`, run through the R package and through the binary with the same
# arguments, compared byte for byte (reports, written files, run bundles). Needs R; about 5 s once
# the package is installed. Run it on clean trees in both repositories and commit the report.
r-cli-parity:
    python3 validation/r_cli_parity/generate_fixtures.py .
    cargo build --release -p mantra-cli
    R CMD INSTALL --no-test-load bindings/r
    python3 validation/scripts/r_cli_parity.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_r_cli_parity.py .
    python3 validation/scripts/render_r_cli_parity.py .
    python3 validation/scripts/verify_r_cli_parity.py .

# On demand (issue #76): what live status costs, `validation/cli_progress/README.md`. A 300-subject
# fit, a simulation and a Monte Carlo information run, each with status off, automatically off,
# verbose to a file and verbose to stderr, interleaved, with every result hashed. About 3 min in
# release. Run it on a clean tree and commit the report.
cli-progress:
    python3 validation/scripts/cli_progress_overhead.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/render_cli_progress.py .
    python3 validation/scripts/verify_cli_progress.py .

# Issue #189, Stage 2: a job's result is the command's result. Two workloads run directly, as a detached
# job, under the workspace's monitor, from R and through a project step, every result hashed; renders
# validation/jobs/README.md and verifies it. Needs R with the package installed (just check-r). About a minute.
jobs-evidence:
    python3 validation/scripts/jobs_byte_identity.py .
    python3 validation/scripts/render_jobs.py .
    python3 validation/scripts/verify_jobs.py .

# Issue #292, on Windows: the supervisor's detachment, cancellation of a whole process tree and a dead
# supervisor read as unknown, measured against the system's process table, and the byte-identity modes
# above; renders the Windows section of validation/jobs/README.md and verifies it. A few minutes.
jobs-windows-evidence:
    python3 validation/scripts/jobs_windows_detachment.py .
    python3 validation/scripts/render_jobs_windows.py .
    python3 validation/scripts/verify_jobs_windows.py .

# The R gate (issue #43): there is no CI (#13), so this is where `bindings/r` is checked. It
# builds the `mantra` binary in release, installs the R package (which links the same
# `mantra-cli` library), checks that `R/commands.R` was generated from the current CLI parser,
# and runs the package's tests, including the parity tests that compare each R function's
# report and run bundle with the binary's for the same arguments. Not part of `check`: the
# package's release build of the whole engine takes minutes.
# Issue #335: the workspace agents' hub (`agents/`, the private mantra-agents repo, a submodule) against
# this tree's `mantra` and `mantra-ui`: its offline tests, the contract held to the published
# `schemas/ui-*.schema.json`. No model is called. Skips with a note when the submodule is not checked out.
check-agents:
    #!/usr/bin/env bash
    set -euo pipefail
    if [ ! -f agents/package.json ]; then
        echo "check-agents: agents/ is not checked out (git submodule update --init agents); skipped"
        exit 0
    fi
    cargo build -p mantra-cli --bin mantra -p mantra-tui --bin mantra-ui
    cd agents
    bun install --frozen-lockfile
    MANTRA_CLI="$PWD/../target/debug/mantra" MANTRA_UI="$PWD/../target/debug/mantra-ui" MANTRA_SCHEMAS="$PWD/../schemas" bun test

check-r:
    cargo build --release -p mantra-cli
    R CMD INSTALL --no-test-load bindings/r
    cd bindings/r && Rscript tools/generate-commands.R --check
    cd bindings/r && MANTRA_ROOT="$PWD/../.." MANTRA_CLI="$PWD/../../target/release/mantra{{exe}}" Rscript -e 'testthat::test_local(".", load_package = "installed", stop_on_failure = TRUE)'

# Issue #231: every fit path (all eight optimizers, the occasion/group fitters, the uncertainty reports and
# the fit commands' CLI surface) at `baseline` against the working tree, byte for byte. Builds the baseline
# in a git worktree under target/. A refactor commit must be all-identical; an intentional-change commit
# names the cases it is meant to alter, e.g. `just consolidation-invariance <rev> --expect 'base/bfgs/*'`.
# See validation/optimizer_consolidation/README.md. On demand (~5 min warm).
consolidation-invariance baseline *args:
    python3 validation/scripts/consolidation_invariance.py . {{baseline}} {{args}}

# Issue #231 decision study: every test and evidence suite that reaches a group fitter, under the
# relative plateau rule (shipped) and the absolute rule with a step gate, from a pinned worktree under
# target/ with validation/optimizer_consolidation/plateau_rule_study.patch applied. Changes no
# production code. On demand (~40 min cold, most of it the build).
plateau-rule-study *args:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plateau_rule_study.py . {{args}}

# Issue #263: each declared stopping/step-acceptance rule varied alone on validation/basic (seconds).
# Writes validation/stopping_policy/reports and the README tables.
stopping-policy-evidence:
    cargo run -q --release -p mantra-fit --example stopping_policy_evidence
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_stopping_policy.py .

# Issue #268: why a line-search fit's `converged` verdict flips at the objective noise floor. The noise scan and stall anatomy, the `Bfgs`/`Lbfgs`
# corpus from round-off-perturbed starts and the `q = 3` fits (about 10 minutes, release). On demand; not part of `just validation`.
# `rq2_before.json`, `rq4_before.json` and `stall_line_search_trace.json` were measured on the build before the rule and are not regenerated.
line-search-noise:
    cargo run -q --release -p mantra-fit --example line_search_noise -- validation/line_search_noise/reports/noise_scan.json
    cargo run -q --release -p mantra-fit --example line_search_noise -- validation/line_search_noise/reports/rq2_after.json rq2
    cargo run -q --release -p mantra-fit --example line_search_noise -- validation/line_search_noise/reports/rq4_after.json rq4
    cargo run -q --release -p mantra-fit --example line_search_noise -- validation/line_search_noise/reports/ravine.json ravine
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/line_search_noise.py .

# Issue #273: the conditional-mode search at the objective's rounding floor. Every `eta_optimizer` asked for
# `eta_tolerance` from 1e-5 to 1e-14 over 922 subject evaluations, and the default tolerance as Omega goes
# singular; gate, figure and validation/conditional_mode_resolution/README.md. About 3 s; needs the release
# example (`just validation` builds it).
conditional-mode-resolution:
    ./target/release/examples/conditional_mode_resolution_evidence
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_conditional_mode_resolution.py .

# Issue #106: where a population covariance cannot be estimated, by which methods, and why. Every
# single-level uncertainty method (geometry with the observed Hessian and with the expected information;
# SIR from the block covariance, the observed geometry and the expected-product geometry) at one fitted
# point per scenario, with the metric's spectrum before any ridge, the NumPy oracle, figure and
# validation/uncertainty_failure/README.smoke.md. The smoke slice (S0, S1, S3) takes about 2 s and needs
# the release example (`just validation` builds it); the full study is `just uncertainty-failure-full`.
uncertainty-failure:
    python3 validation/uncertainty_failure/generate_fixture.py .
    ./target/release/examples/uncertainty_failure_study --mode smoke
    python3 validation/scripts/verify_uncertainty_failure_oracle.py . --mode smoke
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_uncertainty_failure.py . --mode smoke
    python3 validation/scripts/render_uncertainty_failure.py . --mode smoke
    python3 validation/scripts/verify_uncertainty_failure.py . --mode smoke

# Issue #106, full tier (on demand, several minutes): every scenario (S0-S4, S4 a generic_ode fit), 1000
# draws per geometry method and the (1000,200)/(1000,400) SIR schedule, and the record of where every
# optimizer goes from S3's symmetric start. Commit the code, run on a clean tree, commit the report.
uncertainty-failure-full:
    python3 validation/uncertainty_failure/generate_fixture.py .
    cargo run -q --release -p mantra-fit --example uncertainty_failure_study -- --mode full
    python3 validation/scripts/verify_uncertainty_failure_oracle.py . --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_uncertainty_failure.py . --mode full
    python3 validation/scripts/render_uncertainty_failure.py . --mode full
    python3 validation/scripts/verify_uncertainty_failure.py . --mode full

# Issue #413: rtr's declared conventional (Coleman-Li) trust-region step. The analytic traces replayed by an
# independent NumPy oracle, then rtr with and without the step on the single-level fixture and on each structure's
# cohort, a side that cuts the optimum off, and the wide box's fit at 1, 2 and 8 threads; renders and verifies
# validation/conventional_trust_region/README.md. Seconds; needs the release examples (`just validation` builds them).
conventional-trust-region:
    mkdir -p validation/conventional_trust_region/reports
    ./target/release/examples/conventional_trust_region_trace validation/conventional_trust_region/reports/trace.json
    python3 validation/conventional_trust_region/oracle.py validation/conventional_trust_region/reports/trace.json --report validation/conventional_trust_region/reports/oracle.json
    ./target/release/examples/conventional_trust_region_population .
    python3 validation/scripts/render_conventional_trust_region.py . --mode full
    python3 validation/scripts/verify_conventional_trust_region.py . --mode full

# Issue #286: saddle audits and curvature-guided resets. The production controller on analytic objectives with
# known stationary points, the exchange-symmetric saddle of validation/uncertainty_failure (S3) escaped under every
# supported optimizer against independently started reference fits, the S0/S1/S2 controls, an independent NumPy
# oracle, the figure and validation/saddle_reset/README.smoke.md. About 4 s; needs the release example (`just
# validation` builds it). It writes validation/saddle_reset/fixtures/s3_tied_start.model.json, the S3 start the
# CLI and R reproduce.
saddle-reset:
    ./target/release/examples/saddle_reset_study --mode smoke
    python3 validation/scripts/verify_saddle_reset_oracle.py . --mode smoke
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_saddle_reset.py . --mode smoke
    python3 validation/scripts/render_saddle_reset.py . --mode smoke
    python3 validation/scripts/verify_saddle_reset.py . --mode smoke

# Issue #286, full tier (on demand, about an hour): the smoke study with the S4 control (a generic_ode fit), and the
# preregistered equal-budget comparison (`saddle_reset_comparison`: 20 simulated populations of S3's design and one
# nonlinear generic_ode case, constructed and natural starts, six arms at a 200-iteration budget, each population
# and arm in its own child process). Commit the code, run on a clean tree, commit the reports.
saddle-reset-full:
    python3 validation/saddle_reset/generate_fixture.py .
    cargo run -q --release -p mantra-fit --example saddle_reset_study -- --mode full
    cargo run -q --release -p mantra-fit --example saddle_reset_comparison
    python3 validation/scripts/verify_saddle_reset_oracle.py . --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_saddle_reset.py . --mode full
    python3 validation/scripts/render_saddle_reset.py . --mode full
    python3 validation/scripts/verify_saddle_reset.py . --mode full

# Issue #306: the population searches (`gage`, `cma-es`; and the experimental `ess`, #418). Every recorded
# update of thirteen analytic searches replayed by an independent NumPy oracle (verify_global_start_oracle.py), the analytic surfaces (Himmelblau,
# a rotated Rastrigin) under both algorithms over seeded runs, S3 of validation/uncertainty_failure searched
# through the catalog with an rtr polish of the two best basins, thread invariance, the figure and
# validation/global_start/README.smoke.md. Needs the release examples (`just validation` builds them).
global-start:
    ./target/release/examples/global_start_oracle --mode smoke --output target/global_start_oracle_steps_smoke.json
    python3 validation/scripts/verify_global_start_oracle.py . --mode smoke --steps target/global_start_oracle_steps_smoke.json
    ./target/release/examples/global_start_study --mode smoke
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_global_start.py . --mode smoke
    python3 validation/scripts/render_global_start.py . --mode smoke
    python3 validation/scripts/verify_global_start.py . --mode smoke

# Issue #306, stage C8 (on demand, about 7 min): the mechanistic fixtures of the population-search comparison (full TMDD,
# target-cell-limited viral dynamics with and without censoring, an Emax turnover) and their identifiability gate: a SymPy
# Lie-derivative rank beside the cited structural results, `mantra identifiability` at the truth with a Sobol' point audit
# inside the search box and the ambiguity probe, and a recovery fit from the truth. validation/global_start/IDENTIFIABILITY.md
# is the page. Commit the code, run on a clean tree, commit the reports.
global-start-identifiability:
    cargo build -q --release -p mantra-cli
    python3 validation/global_start/generate_fixtures.py fixtures
    python3 validation/global_start/generate_fixtures.py structural
    python3 validation/global_start/generate_fixtures.py gate

# Issue #306 (on demand, about two hours): the visual pilot before the comparison. One development start per comparison
# fixture (never a held-out start) fitted by direct rtr, Sobol' multistart, gage and cma-es, each fit's best
# objective against work, and 100 simulated replicates of every fitted model beside the data
# (validation/global_start/README.md, "Visual pilot").
global-start-pilot:
    cargo build -q --release -p mantra-fit --example global_start_comparison
    ./target/release/examples/global_start_comparison --phase pilot
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_global_start_pilot.py .
    python3 validation/scripts/render_global_start.py . --mode full

# Issue #306 (on demand, heavy: hours): the preregistered comparison of validation/global_start/PROTOCOL.md. Development
# starts size the work-matched budgets (reports/comparison_calibration.json), then the held-out adverse and ordinary starts of
# every arm and their analysis; the population-management ablation and stage 6 run only if a gage arm passed (amendment 3),
# then the seed-quality test. Each run is one JSON line of reports/comparison_<phase>.jsonl; the analysis applies the
# protocol's decision rule. Commit the code, run on a
# clean tree, commit the reports.
global-start-comparison:
    cargo build -q --release -p mantra-fit --example global_start_comparison
    python3 validation/global_start/generate_fixtures.py comparison
    ./target/release/examples/global_start_comparison --phase prover
    ./target/release/examples/global_start_comparison --phase calibrate
    ./target/release/examples/global_start_comparison --phase held_out
    python3 validation/scripts/analyze_global_start_comparison.py .
    ./target/release/examples/global_start_comparison --phase ablation
    ./target/release/examples/global_start_comparison --phase seed_quality
    ./target/release/examples/global_start_comparison --phase stage_6
    python3 validation/scripts/analyze_global_start_comparison.py .

# Issue #306 (on demand, seconds): stage 6's prover over every protocol fixture (which structural parameters are proven pure
# output scales, and why the rest are refused), recorded even though stage 6's comparison does not run. Commit the code,
# run on a clean tree, commit the report.
global-start-prover:
    cargo build -q --release -p mantra-fit --example global_start_comparison
    ./target/release/examples/global_start_comparison --phase prover
    python3 validation/scripts/render_global_start.py . --mode full

# Issue #306, amendment 4 (on demand, heavy: about 8 hours): the wide-box confirmation of validation/global_start/PROTOCOL.md.
# The development box (the visual pilot's) sizes the two searches' budgets to multistart's work
# (reports/comparison_wide_calibration.json), then eight held-out wide boxes per comparison fixture are searched by direct rtr,
# multistart, gage and cma-es from their centres, and the analysis applies the decision rule (reports/comparison.json). Commit
# the code, run on a clean tree, commit the reports.
global-start-wide:
    cargo build -q --release -p mantra-fit --example global_start_comparison
    ./target/release/examples/global_start_comparison --phase wide_calibrate
    ./target/release/examples/global_start_comparison --phase wide_held_out
    python3 validation/scripts/analyze_global_start_comparison.py .

# Issue #306, full tier (on demand): the oracle at four times the budgets, twenty seeded runs per analytic surface
# with a five-dimensional rotated Rastrigin, and S3 at three times the budget. Commit the code, run on a clean
# tree, commit the reports.
global-start-full:
    cargo run -q --release -p mantra-fit --example global_start_oracle -- --mode full --output target/global_start_oracle_steps.json
    python3 validation/scripts/verify_global_start_oracle.py . --mode full --steps target/global_start_oracle_steps.json
    cargo run -q --release -p mantra-fit --example global_start_study -- --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_global_start.py . --mode full
    python3 validation/scripts/render_global_start.py . --mode full
    python3 validation/scripts/verify_global_start.py . --mode full

# Issue #50: the population screening campaign (Tier 8). Simulated populations from declared truths,
# screened from a base package over a declared candidate space and decided by the geometric research
# policy and its two baselines; every planned replicate in every denominator, Wilson intervals on every
# rate, the preregistered limits of validation/population_screening/protocol.json evaluated on the full
# tier. The smoke slice (nine scenarios, 12 x 4, two replicates) needs the release example
# (`just validation` builds it) and writes README.smoke.md; the full campaign is
# `just population-screening-full`.
population-screening:
    ./target/release/examples/population_screening_study --mode smoke
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_population_screening.py . --mode smoke
    python3 validation/scripts/render_population_screening.py . --mode smoke
    python3 validation/scripts/verify_population_screening.py . --mode smoke

# Issue #50, full tier (on demand, about four and a half hours, nearly all of it the recirculation negative
# challenge's generic-ODE fits): eighteen scenarios, five information levels, twenty replicates each. Commit the code, run on a clean tree, commit the report.
population-screening-full:
    cargo run -q --release -p mantra-screening --example population_screening_study -- --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_population_screening.py . --mode full
    python3 validation/scripts/render_population_screening.py . --mode full
    python3 validation/scripts/verify_population_screening.py . --mode full

# Issue #50, the version 3 pilot (on demand, about ten minutes; the protocol's seventh amendment): the
# pilot tier's own seeds, five replicates over the full tier's scenarios and levels, version 3 decided at
# each candidate threshold on the same screenings (validation/population_screening/reports/pilot_v3.json)
# and the declared rule applied to it (reports/pilot_v3_decision.json). Commit the code, run on a clean
# tree, commit the reports.
population-screening-pilot:
    cargo run -q --release -p mantra-screening --example population_screening_study -- --mode pilot
    python3 validation/scripts/screening_pilot_decision.py .

# Issue #50, the version 4 pilot (on demand, about an hour and a half, most of it the recirculation negative
# challenge; the protocol's twelfth amendment): the pilot_v4 tier's own seeds, five replicates over the full
# tier's scenarios and levels, version 4 decided under each candidate stability arm rule on the same
# screenings (validation/population_screening/reports/pilot_v4.json) and the declared rule applied to it
# (reports/pilot_v4_decision.json). Commit the code, run on a clean tree, commit the reports.
population-screening-pilot-v4:
    cargo run -q --release -p mantra-screening --example population_screening_study -- --mode pilot_v4
    python3 validation/scripts/screening_pilot_v4_decision.py .

# Issue #50, the version 5 diagnostic (on demand, about twenty-five minutes; the protocol's fourteenth
# amendment): the diagnostic_v5 tier's own seeds, twenty replicates over the full tier's levels and every
# scenario but the recirculation negative challenge, version 4 and version 5 at five nested extension bands
# on the same screenings: the record of what shaped version 5's candidates
# (validation/population_screening/reports/diagnostic_v5.json). Commit the code, run on a clean tree,
# commit the report.
population-screening-diagnostic-v5:
    cargo run -q --release -p mantra-screening --example population_screening_study -- --mode diagnostic_v5

# Issue #50, the version 5 pilot (on demand, about twenty-five minutes; the protocol's fourteenth
# amendment): the pilot_v5 tier's own seeds, the diagnostic's scenarios and replicates, version 5 decided
# at each candidate band on the same screenings (validation/population_screening/reports/pilot_v5.json)
# and the declared rule applied to it (reports/pilot_v5_decision.json). Commit the code, run on a clean
# tree, commit the reports.
population-screening-pilot-v5:
    cargo run -q --release -p mantra-screening --example population_screening_study -- --mode pilot_v5
    python3 validation/scripts/screening_pilot_v5_decision.py .

# Issue #50, the screen (on demand, about an hour and a quarter; the protocol's sixteenth amendment):
# the screen tier's own seeds, sixty replicates over the pilots' seventeen scenarios, version 4 and
# version 5 at three bands on the same screenings (validation/population_screening/reports/screen.json),
# and from it each policy's predicted probability of meeting every limit of a twenty-replicate campaign
# (reports/screen_prediction.json). A screen chooses nothing: a setting it informs is preregistered by
# its own amendment. Commit the code, run on a clean tree, commit the reports.
population-screening-screen:
    cargo run -q --release -p mantra-screening --example population_screening_study -- --mode screen
    python3 validation/scripts/screening_predict.py validation/population_screening/reports/screen.json --output validation/population_screening/reports/screen_prediction.json

# Issue #50, the version 6 pilot (on demand, about twenty-five minutes; the protocol's seventeenth
# amendment): the pilot_v6 tier's own seeds, the version 5 pilot's scenarios and replicates, version 6
# decided at each candidate pair of extension equivalence margins on the same screenings
# (validation/population_screening/reports/pilot_v6.json) and the declared rule applied to it
# (reports/pilot_v6_decision.json). Commit the code, run on a clean tree, commit the reports.
population-screening-pilot-v6:
    cargo run -q --release -p mantra-screening --example population_screening_study -- --mode pilot_v6
    python3 validation/scripts/screening_pilot_v6_decision.py .

# Issue #50, the fit-budget ladder (on demand, about ten minutes): the campaign's scenarios whose truth
# is a nested subset, at the full tier's highest information level, once per fit budget, and what every
# extension candidate's fit says at its stop (validation/population_screening/reports/budget_ladder.json).
# Commit the code, run on a clean tree, commit the report.
population-screening-budget-ladder:
    cargo build -q --release -p mantra-screening --example population_screening_study
    python3 validation/scripts/screening_budget_ladder.py .
    python3 validation/scripts/render_population_screening.py . --mode full

# Issue #50, the design checks behind the fifth and tenth amendments' declared equivalence classes (on
# demand, about a minute): on the first replicate's design at every information level of the full tier, the
# pre-fit eta-zero expected FIM's own classification, the Omega expected block and the Laplace observed
# Hessian at the truth, and whether each declaration follows its recorded rule
# (validation/population_screening/reports/design_check.json). Commit the code, run on a clean tree,
# commit the report.
population-screening-design-check:
    cargo build -q --release -p mantra-cli -p mantra-screening --example population_screening_study
    python3 validation/scripts/screening_design_check.py .
    python3 validation/scripts/render_population_screening.py . --mode full

# Issue #50, the external comparison at commensurate points (on demand, about twenty minutes; needs the
# FeRx harness build, nightly with native nlopt, and R with nlmixr2): on the campaign's own first two
# replicates at 48 x 6 of every scenario the port carries (the transit, censored and covariate ones excluded by name), FeRx's exact one-node Laplace objective at
# every fitted candidate's optimum against the fit's LaplaceContinuous value and the pairwise margins
# the policy reads (the same objective at the same point), and an nlmixr2 FOCEI refit of every
# candidate under the likelihood-only rule against objective_only/1 (a different estimator, labeled,
# never pooled). validation/population_screening/reports/external_comparison.json; nothing of either
# tool's raw output is checked in. Commit the code, run on a clean tree, commit the report.
population-screening-external:
    cargo build -q --release -p mantra-screening --example population_screening_study
    cargo build -q --release -p mantra-api --example ferx_fixed_point
    cd validation/ferx/harness && cargo build --release
    python3 validation/scripts/screening_external_comparison.py .
    python3 validation/scripts/render_population_screening.py . --mode full
    python3 validation/scripts/verify_population_screening.py . --mode full

# Issues #280 and #278: the Laplace objective and its derivatives as Omega's last Cholesky pivot goes from
# 1e-1 to 1e-12, Omega declared by its factor. The gradient and Hessian in the Omega coordinates against
# finite differences (dense closure, adjoint gradient, matrix-free Hessian operator, which eliminate in the
# basis that moves with the chart; the adaptive Gauss-Hermite gradient and observed Hessian, an
# occasion-aware plan's mode searches, objective, gradient and conditional Hessian, and a group plan's,
# which hold the factor where it is); and the two-class mixture by JointSimultaneous against the default
# optimizer's optimum. Beside the same sweeps recorded at the commit before issue #280's first change
# (`validation/scripts/omega_conditioning_baseline.sh`, history, not regenerated here); gate, figure and
# validation/omega_conditioning/README.md. About 10 s; needs the release example (`just validation`
# builds it).
omega-conditioning:
    ./target/release/examples/omega_conditioning_evidence
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_omega_conditioning.py .

# Issue #293, milestone M1: the exact occasion Laplace closure (`LogdetGradientCandidate::Exact`) against the
# linearized-mode finite difference and the secant curvature it replaces: gradient accuracy at a point and as
# Pi's and Omega's last pivot shrinks, the Hessian to a pivot of 1e-9, the exact pass's size by occasion count,
# and fits with each curvature. Figure, tables and validation/occasion_exact_closure/README.md. About 2 s;
# needs the release example (`just validation` builds it).
occasion-exact-closure:
    ./target/release/examples/occasion_exact_closure_evidence
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_occasion_exact_closure.py .
    python3 validation/scripts/render_occasion_exact_closure.py . --mode full
    python3 validation/scripts/verify_occasion_exact_closure.py .

# Segmented IOV (issue #293), smoke slice: the independent oracle of SegmentedIovMixtureLaplace
# (closed-form IV and exact Michaelis-Menten segmentations, its own Laplace terms and log-sum-exp)
# and simulation-estimation in three scenarios, every arm counted. Seconds with the release build.
segmented-iov:
    python3 validation/scripts/segmented_iov_oracle.py .
    python3 validation/scripts/segmented_iov_exact.py .
    python3 validation/scripts/segmented_iov_calibration.py . --mode smoke
    python3 validation/scripts/segmented_iov_critical_care.py . --mode smoke
    python3 validation/scripts/segmented_iov_imm.py . --mode smoke
    python3 validation/scripts/segmented_iov_ordered_time.py . --mode smoke
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_segmented_iov.py . --mode smoke
    python3 validation/scripts/render_segmented_iov.py . --mode smoke
    python3 validation/scripts/verify_segmented_iov.py . --mode smoke

# On demand (issue #293): the full calibration grid, 100 replicates of 40 subjects per scenario
# and the Kmax and candidate-support sensitivity arms. Writes reports/calibration.json and README.md.
segmented-iov-full:
    cargo build --release -p mantra-cli
    python3 validation/scripts/segmented_iov_oracle.py .
    python3 validation/scripts/segmented_iov_exact.py .
    python3 validation/scripts/segmented_iov_calibration.py . --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_segmented_iov.py . --mode full
    python3 validation/scripts/render_segmented_iov.py . --mode full
    python3 validation/scripts/verify_segmented_iov.py . --mode full

# On demand (issue #293): the critical-care example's 20 replicates of 30 patients and its profiles.
# Writes validation/segmented_iov/reports/critical_care.json, assets/critical-care.png and README.md
# section 4. A few minutes.
segmented-iov-critical-care:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/segmented_iov_critical_care.py . --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_segmented_iov.py . --mode full
    python3 validation/scripts/render_segmented_iov.py . --mode full

# On demand (issue #293, RQ4): the segmented mixture against the sequential IMM (`mantra imm`) on a
# variable-renal-function analogue: 60 stable training patients and 30 test patients, NPAG supports from
# each, five jump probabilities, the engine checked against imm_reference.py. Writes
# validation/segmented_iov/reports/imm.json, assets/imm.png and README.md section 6.
segmented-iov-imm:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/segmented_iov_imm.py . --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_segmented_iov.py . --mode full
    python3 validation/scripts/render_segmented_iov.py . --mode full

# On demand (issue #293, RQ5, gate G3): Stage 3's Laplace term in the cut times against the exact integral
# over them on the linear-slope fixture, a sparse and a dense design, adaptive Gauss-Hermite beside it.
# Writes validation/segmented_iov/reports/ordered_time.json and README.md section 7. About 9 minutes.
segmented-iov-ordered-time:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/segmented_iov_ordered_time.py . --mode full
    python3 validation/scripts/render_segmented_iov.py . --mode full

# On demand (issue #293): segmented IOV against Muggeo et al.'s segmented mixed model (CRAN `segmented`'s
# `segmented.lme`) on one change in the slope of a piecewise-linear trajectory, data from each method's
# changepoint law. Writes validation/segmented_iov/reports/segmented_lme.json and README.md section 5.
# Needs R with `segmented` in MANTRA_SEGMENTED_LIB (default ~/.mantra-envs/segmented/R-lib; install with
# `install.packages("segmented", lib = LIB)`).
segmented-iov-segmented-lme:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/segmented_iov_segmented_lme.py .
    python3 validation/scripts/render_segmented_iov.py . --mode full

# On demand (issue #293): `SegmentedIovMixtureLaplace` at scale, a 300-subject cohort of the calibration
# design (`validation/large_scale/fixtures/segmented_iov_cohort.*`): the closure's thread sweep and Amdahl
# fit, the fit at one and every thread compared bit for bit and against the truth, the cost by the number
# of segmentations, and the peak heap. Writes validation/parallel/reports/segmented_iov_scaling*.json and
# the segmented IOV sections of validation/{parallel,large_scale,optimizer_scaling}/README.md.
segmented-iov-scaling:
    cargo run -q --release -p mantra-fit --example segmented_iov_scaling
    cargo run -q --release -p mantra-fit --features memory-benchmark --example segmented_iov_scaling
    python3 validation/scripts/render_segmented_iov_scaling.py .
    python3 validation/scripts/verify_segmented_iov_scaling.py .

# Issue #278: what `mantra_model::cholesky` calls positive definite. Rank-deficient and full-rank sample
# covariances in three units (the pivot tested against its own diagonal entry, beside the absolute `1e-14`
# it replaced as a control), the verdict on a known pivot fraction by scale, the accuracy of a factor
# recovered from `L L^T`, and the damping floor in the matrix's own unit; and fits under exact changes of
# units (a real-domain coefficient and the random effects in units from 2^-30 to 2^30, every population
# optimizer; when an occasion-level variance is reported as collapsed), beside the same study recorded at
# the commit before the metric rules moved to chart units
# (`validation/scripts/unit_scaling_baseline.sh`, history, not regenerated here); gates, figures and
# validation/positive_definiteness/README.md. About 10 s; needs the release examples (`just validation`
# builds them).
positive-definiteness:
    ./target/release/examples/positive_definiteness_evidence
    ./target/release/examples/unit_scaling_evidence
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_positive_definiteness.py .

# Issue #252: the adaptive Gauss-Hermite objective's value ladder against a true-integral oracle, production against the independent
# reference (value, gradient, Hessian), the implementation-error table, the Laplace-adequacy sweep and the n = 1 identities
# (~2 min, release). Writes validation/agq/reports/agq_evidence.json, the figures and validation/agq/README.md.
agq-evidence:
    cargo run -q --release -p mantra-fit --example agq_evidence -- validation/agq/reports/agq_evidence.json
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_agq_objective.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/agq_efficiency.py .

# Issue #252: the two grid orientations (`lower_cholesky_of_inverse`, the default, and FeRx's `inverse_transpose_cholesky`): paired accuracy against the true
# integral on random two-effect regimes (unwindowed Simpson), a paired weak/sparse two-effect calibration (400 datasets x 3 fits), and the pre-registered decision
# rule applied by validation/scripts/agq_grid_factor.py (needs validation/agq/reports/factor_audit.json, from `just agq-ferx` or agq_factor_audit.py).
# About 40 minutes (release, all cores). Writes validation/agq/reports/agq_grid_factor.json, validation/agq/grid_factor.md and its figure.
agq-grid-factor:
    cargo run -q --release -p mantra-fit --example agq_grid_factor_benchmark -- --replicates 400 validation/agq/reports/agq_grid_factor.json
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/agq_grid_factor.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_agq_objective.py .

# Issue #252: parallel efficiency of the adaptive objective against the node count: value/gradient/Hessian at 1, 2, 4, 8 and 14 threads for
# several (subjects, q, kernel, n) cells, the per-call rayon pool build, and complete rtr/lbfgs fits across threads, each bitwise-compared with
# its one-thread result (~4 min, release, needs an otherwise idle machine). Writes validation/agq/reports/agq_parallel_scaling.json;
# `just agq-efficiency` folds it into validation/agq/efficiency.md.
agq-parallel-scaling:
    cargo run -q --release -p mantra-fit --example agq_parallel_scaling -- validation/agq/reports/agq_parallel_scaling.json
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/agq_efficiency.py .

# Issue #252: the efficiency of the adaptive objective against the node count (parallelism, cost, accuracy), computed from the evidence
# already generated (parallel scaling, cost, value ladders, the FeRx audit, calibration, consumers); runs nothing, a second. Writes validation/agq/efficiency.md, its figure and report.
agq-efficiency:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/agq_efficiency.py .

# Issue #252: weak/sparse and near-Gaussian simulation-estimation, one-node Laplace against the adaptive grid on the same data
# (400 replicates x 2 scenarios x 3 objectives, a few minutes). On demand; not part of `just validation`.
agq-calibration:
    cargo run -q --release -p mantra-fit --example agq_calibration -- --replicates 400 --nodes 5,9 validation/agq/reports/agq_calibration.json
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_agq_objective.py .

# Issue #252: cost by axis (subjects, observations, q, nodes, kernel, endpoints, threads), complete fits, bitwise thread invariance and peak
# memory (~70 s, release). Memory needs /usr/bin/time -l (macOS).
agq-benchmark:
    cargo run -q --release -p mantra-fit --example agq_benchmark -- validation/agq/reports/agq_benchmark.json
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_agq_objective.py .

# Issue #252 follow-up (T5): the share of the adaptive gradient spent in per-node second-order blocks, per kernel, q and node count
# (one thread, medians of five): the upper bound on what an implicit-adjoint form could save. The measurement that chose first-order
# node blocks was taken before them and is validation/agq/reports/agq_node_share_before_first_order_nodes.json, which
# validation/agq/README.md reads and this recipe does not write (issue #279: it used to overwrite it). Rerunning compares the
# second-order block time with a gradient that no longer evaluates those blocks, and writes agq_node_share.json, which no page reads.
agq-node-share:
	cargo run -q --release -p mantra-fit --example agq_node_share -- validation/agq/reports/agq_node_share.json

# Issue #252 follow-up: the adaptive gradient on identical cells with first-order node blocks (the "after" run, ~15 s, release). The "before" run
# (validation/agq/reports/agq_first_order_nodes_before.json) is the same example built at the commit before the change, in a git worktree with its
# *own* CARGO_TARGET_DIR (a shared target directory lets the two builds overwrite each other's artifacts and silently time the wrong code):
#   git worktree add /tmp/fon-before 9acfe270 && cp crates/mantra-fit/examples/agq_first_order_nodes.rs /tmp/fon-before/crates/mantra-fit/examples/ &&
#   (cd /tmp/fon-before && CARGO_TARGET_DIR=/tmp/fon-target cargo run -q --release -p mantra-fit --example agq_first_order_nodes -- before <repo>/validation/agq/reports/agq_first_order_nodes_before.json)
agq-first-order-nodes:
    cargo run -q --release -p mantra-fit --example agq_first_order_nodes -- after validation/agq/reports/agq_first_order_nodes_after.json
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_agq_objective.py .

# Issue #252 follow-up: `mantra geometry` and `mantra identifiability` on the adaptive Gauss-Hermite objective (operator spectrum,
# weak-direction and directional probes) against the true marginal integral by unwindowed Simpson; regenerates
# validation/agq/consumers.md and its figure. On demand (about a minute), kept out of `just validation`.
agq-consumers:
    cargo run -q --release -p mantra-identifiability --example agq_consumer_evidence -- validation/agq/reports/agq_consumer_evidence.json
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/agq_consumers.py .

# Issue #252: MANTRA's AGQ ladder beside FeRx's `n_agq` ladder at the pinned commit, against the independent oracle, plus the grid-orientation check
# that reproduces each tool's own errors in numpy. On demand like `ferx-fixed-point`: needs the nightly FeRx harness build (native nlopt).
agq-ferx:
    cargo build --release -p mantra-api --example ferx_fixed_point
    cd validation/ferx/harness && cargo build --release
    python3 validation/scripts/agq_audit.py .
    python3 validation/scripts/agq_factor_convention.py .
    python3 validation/scripts/agq_factor_audit.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_agq.py .
    python3 validation/scripts/write_ferx_readme.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_agq_objective.py .

# Issue #17: every execution path (the #231 fit cases, every CLI line of the `validation` recipe, and the
# commands that recipe reaches only through examples, at 1 and 4 threads) at `baseline` against the working
# tree, byte for byte. A restructuring commit must be all-identical; an intentional-change commit names the
# cases it alters with `--expect`. `--control` also rebuilds the baseline with a reversed subject fold and
# requires the gate to notice. See validation/execution/README.md. On demand (~10 min cold, ~3 min warm).
execution-invariance baseline *args:
    python3 validation/scripts/execution_invariance.py . {{baseline}} {{args}}

# Issue #17 stage 1: what a fit, an outer axis of fits and an importance-sampling run ask of the execution
# layer. The counts are deterministic; `just check` fails if they drift from the committed report.
execution-layer-counters:
    MANTRA_WRITE_EVIDENCE=1 cargo test -q -p mantra-fit --test execution_layer
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/execution_evidence.py .

# Issue #17 stage 1: wall time of the commands the execution layer rescheduled, this tree against the
# build of a baseline revision, with their outputs compared. On demand (~10 min): needs an idle machine.
execution-layer-timing baseline:
    python3 validation/scripts/execution_layer_timing.py . {{baseline}}
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/execution_evidence.py .

# Issue #17 stage 2: what binding a subject costs a fit (bindings, plan copies, compilations, scans). The
# counts are deterministic; `just check` fails if they drift from the committed report.
execution-prepared-counters:
    MANTRA_WRITE_EVIDENCE=1 cargo test -q -p mantra-fit --test plan_binding
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/execution_evidence.py .

# Issue #17 stage 2: wall time of fits against the build of a baseline revision (the last commit of stage
# 1), with their outputs compared, and the wall-clock attribution of single-thread time taken again. On
# demand (~10 min): needs an idle machine.
execution-prepared-timing baseline:
    python3 validation/scripts/execution_prepared_timing.py . {{baseline}}
    python3 validation/scripts/execution_attribution.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/execution_evidence.py .

# Issue #17 stage 2: the same fits against the commit before one step, so that the step is measured on
# its own: `just execution-step-timing <commit-before> jet_sum` (the sum plan of the higher-order
# derivative tensors), `... record_entries` (an operator's numbers apart from its report),
# `... fixed_carrier` (closed-form second-order passes over the fixed-width carrier),
# `... occasion_carrier` (the occasion, lumped and held-zero passes through the same choice),
# `... kernel_step` (the one-compartment step forming each rate once), `... mammillary_step` (the
# mammillary step keeping its spectral decomposition), `... schedule` (the event scheduler stepping
# through a sorted list), `... prepared_population` (a run keeping its subjects' streams) or
# `... shared_step` (the one-compartment step written once for one lane and several) or
# `... lane_carrier` (the fourth-order carrier written once for one lane and several). Writes
# validation/execution/reports/execution_<step>_timing.json. On demand (~10 min); needs an otherwise idle
# machine.
execution-step-timing baseline step:
    python3 validation/scripts/execution_prepared_timing.py . {{baseline}} execution_{{step}}_timing.json
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/execution_evidence.py .

# Issue #17 stage 3: the joint second-order and fourth-order passes of seven populations through the
# per-subject function and through lane passes of 2, 4 and 8 lanes, one thread, with the bits of every
# row compared. Writes validation/execution/reports/execution_lane_pass.json. On demand (~1 min built);
# needs an otherwise idle machine.
execution-lane-pass:
    cargo run -q --release -p mantra-engine --example execution_lane_pass
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/execution_evidence.py .

# Issue #17 stage 5: the measurement behind the decision to build `generic_ode` in lanes or not, on
# the scalar steppers and eight fixtures: the repository's Rosenbrock stepper against the shipped
# default at the same accuracy, the step attempts each lane would make (the nodes of one subject's
# quadrature grid, and subjects), one shared step sequence on the production stage code, and the
# compiled right-hand side walked in lanes. Writes validation/execution/reports/ode_gate.json. On
# demand (~40 min built, nearly all of it the three stiff fixtures); needs an otherwise idle machine.
execution-ode-gate:
    cargo run -q --release -p mantra-fit --example execution_ode_gate
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/execution_evidence.py .

# Issue #270 / issue #17 stage 5: the stiff fixtures of the ODE gate (one model at three binding
# speeds) against the designs they replaced. `mantra identifiability` on each (what the design
# informs), `mantra fit` at its defaults on each, and four further simulated data sets of the
# current and the previous design at each speed (validation/scripts/execution_stiff_fixture.py);
# writes validation/execution/reports/stiff_fixture.json. `--write-fixtures` on the script
# rebuilds the fixtures themselves. On demand.
execution-stiff-fixture:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/execution_stiff_fixture.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/execution_evidence.py .

# Issue #34: a block-diagonal Omega keeps two disconnected subsystems' random effects independent.
# Fits validation/model_composition/fixtures/disconnected_pk_biomarker under every production
# optimizer, and the two subsystems' own packages separately, plus an unstructured control.
# Writes validation/model_composition/reports/omega_structure.json, stamped with the revision it ran
# at (commit the code first). About a minute of fitting in release. On demand because it fits under
# all eight optimizer configurations; `validation` runs its smoke slice (Rtr and JointSimultaneous)
# and re-renders the README from the committed report.
model-composition-omega-structure-full:
    cargo run -q --release -p mantra-fit --example model_composition_omega_structure -- --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/model_composition_evidence.py .
    python3 validation/scripts/verify_model_composition.py .

# Issue #34: every composition fixture flattened by `mantra compose` against a monolith written by
# hand, through an Rtr fit of each, and the error matrix of invalid compositions. Re-flattens the
# committed `validation/model_composition/flattened/` packages first. Writes
# validation/model_composition/reports/flatten_oracle.json, stamped with the revision it ran at
# (commit the code first). About 25 minutes in release, most of it the fits of the processed
# compositions (issue #317) and the two chains, which is why it is on demand; `validation` runs the
# smoke slice (no chain or processed fits) and the error matrix.
model-composition-flatten-full:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/model_composition_compose.py .
    cargo run -q --release -p mantra-fit --example model_composition_flatten_oracle -- --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/model_composition_evidence.py .
    python3 validation/scripts/verify_model_composition.py .

# Issue #34: the sequential methods (PPP&D, PPP, IPP, IPPSE, trajectory replay) against the
# simultaneous fit of a composition, as estimators: 100 replicates of 40 subjects for an
# effect-compartment Emax and an indirect-response PK/PD model, and a feedback model fitted
# simultaneously. Each replicate fits the PK child on its own data, then every mode, with parameter
# uncertainty. Writes validation/model_composition/reports/sequential_recovery.json, stamped with
# the revision it ran at (commit the code first). One to two hours in release, which is why it is
# on demand; `validation` runs a two-replicate smoke slice.
model-composition-sequential-full:
    cargo run -q --release -p mantra-fit --example model_composition_sequential_recovery -- --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/model_composition_evidence.py .
    python3 validation/scripts/verify_model_composition.py .

# Issue #271: what the conditional-Hessian audit of a fit measures, over fits that do and do not
# fail. Every block's smallest prior-whitened eigenvalue for the stiff screens, issue #268's ravine,
# issue #252's calibration data sets, the `mantra fit*` lines of `validation` and the structured
# fixtures; the same at every iteration cap; and each subject's Laplace term against a Simpson
# integral of its marginal (validation/scripts/laplace_curvature_study.py). Writes
# validation/laplace_curvature/reports/study.json. On demand (about an hour); `validation`
# re-renders the README from the committed report.
laplace-curvature-study:
    cargo build -q --release -p mantra-cli
    cargo build -q --release -p mantra-fit --example laplace_curvature_corpus
    python3 validation/scripts/laplace_curvature_study.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/laplace_curvature_evidence.py .

# Issues #271 and #276: each plausible wrong implementation of the conditional-Hessian audit, and
# of the report of a block damped or stopped short before it, substituted
# into the working tree in turn, against the tests meant to catch it; writes
# validation/laplace_curvature/reports/mutations.json. On demand (it rebuilds the test binaries
# once per mutation), on an otherwise idle tree: the sources are wrong while it runs.
laplace-curvature-mutations:
    python3 validation/scripts/laplace_curvature_mutations.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/laplace_curvature_evidence.py .

# Issue #276: how often a committed structured fit (occasion, group, group-occasion, group-chain)
# passes through a block whose latent Hessian was damped or whose mode search stopped short: the
# `block_evaluations` record of every such fit in the two invariance gates' own case list, run once
# at the working tree. Writes validation/laplace_curvature/reports/block_evaluations.json, stamped
# with the revision it ran at. On demand (a few minutes): commit the code, run it, commit the report.
block-evaluation-census:
    python3 validation/scripts/block_evaluation_census.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/laplace_curvature_evidence.py .

# Issue #17 stage 3: the fits of `execution-prepared-timing` and of two seeded pooled-design
# cohorts with no lanes and with `--lanes` 2, 4 and 8, at one and eight threads, interleaved, with
# the outputs compared and each fit's own record of how many passes were taken in lanes; then a
# sweep over subjects and records per subject at 1, 8 and 14 threads. Writes
# validation/execution/reports/execution_lane_fits.json. On demand (~15 min built); needs an
# otherwise idle machine.
execution-lane-fits:
    python3 validation/scripts/execution_lane_fits.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/execution_evidence.py .

# Issue #17: peak heap of one evaluation and one closure before and after a run kept its subjects'
# lowered streams, on the seeded 300 / 1,000 / 10,000-subject cohorts. Writes
# validation/execution/reports/execution_prepared_population_memory.json. On demand (~10 min, two
# release builds with the allocator instrumented); not a timing, so the machine need not be idle.
execution-prepared-memory baseline:
    python3 validation/scripts/execution_prepared_memory.py . {{baseline}}
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/execution_evidence.py .

# Issue #17 stage 3: how often a fit of each family lowers a subject's event stream, as counted by the
# mantra-fit test that holds each to once per subject. Writes
# validation/execution/reports/execution_stream_lowerings.json. Quick (the test, ~1 min built).
execution-stream-lowerings:
    python3 validation/scripts/execution_stream_lowerings.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/execution_evidence.py .

# Issue #17 stage 3: what the code a step adds costs fits whose own path it does not change. Times a few
# such fits on the build of <commit-before> and on the working tree, with a byte copy of the working
# tree's binary as the control. Writes validation/execution/reports/execution_added_code.json. On demand
# (~2 min after the builds); needs an otherwise idle machine.
execution-added-code baseline:
    python3 validation/scripts/execution_added_code.py . {{baseline}}
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/execution_evidence.py .

# Issue #17 stage 3: one closed-form kernel pass over the dynamic and the fixed-width second-order carrier
# at each coordinate width, which is the measurement the fixed carrier's width limit is read from. Writes
# validation/execution/reports/execution_carrier_width.json. On demand (~1 min after the release test
# build); needs an otherwise idle machine.
execution-carrier-width:
    MANTRA_WRITE_EVIDENCE=1 cargo test --release -q -p mantra-engine --lib on_demand_carrier_width_timing -- --ignored
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/execution_evidence.py .

# Issue #17 stage 0: thread scaling, execution counters, unit costs and ceilings on seeded 300 / 1,000 /
# 10,000-subject cohorts; a sampled attribution of single-thread time; peak heap; then the README's tables
# and plots. On demand (~15 min): the timing rows need an otherwise idle machine.
# The stage-0 baseline of issue #17 is a record of the tree before the optimization stages: run at a later revision it
# is no longer a baseline and `execution_evidence.py` then fails ("the closure is not faster than at stage 0").
# Regenerate it only at the stage-0 revision named in its report.
execution-baseline:
    cargo run -q --release -p mantra-fit --example execution_baseline
    PYTHONPYCACHEPREFIX=/tmp/mantra-pycache python3 -m unittest validation/scripts/test_execution_attribution.py
    python3 validation/scripts/execution_attribution.py .
    cargo run -q --release -p mantra-fit --features memory-benchmark --example execution_baseline
    cargo run -q --release -p mantra-engine --example execution_shape_census
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/execution_evidence.py .

# Issue #17 stage 7: the stage-0 thread sweep on this tree (300 / 1,000 / 10,000 subjects, per subject
# and in lanes, in the strict and the relaxed numerical mode) against a freshly calibrated ceiling, and the
# relaxed mode against the strict one at fixed parameters and over a list of fits, each beside the strict fit
# from a start moved in its last bits. Writes validation/execution/reports/execution_scaling.json and
# relaxed_fits.json, then the README's tables and plots and the tolerance stated in
# docs/execution-contract.md. On demand (~12 min): the sweep needs an otherwise idle machine.
execution-scaling:
    cargo build -q --release -p mantra-fit --example execution_baseline
    ./target/release/examples/execution_baseline --scaling-now
    ./target/release/examples/execution_baseline --relaxed-fits
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/execution_evidence.py .

schemas:
    cargo run -p mantra-cli -- schema

# Issue #47 predeclared weak-direction probe gate: 12 scenarios of fit + two geometry runs (profile
# probes; geodesics) + nuisance-profiled LaplaceContinuous NLL along log IC50, release build. Writes
# validation/weak_direction_probes/reports/gate.json; `just validation` regenerates README/plots.
weak-direction-probes-gate:
    cargo build --release -p mantra-cli
    python3 validation/scripts/weak_direction_probes_gate.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/weak_direction_probes_evidence.py .

# Issue #47 second declaration: uncertainty (30 replicate fits + Wilks profiles per scenario), convergence
# (12 perturbed starts per scenario) and model-discrimination (nested no-drug-effect competitor) outcomes on
# the same 12 scenarios, release build, about 20 minutes (the profiles dominate). Writes
# validation/weak_direction_probes/reports/outcomes.json and outcome_runs.jsonl.
weak-direction-probes-outcomes:
    cargo build --release -p mantra-cli
    python3 validation/scripts/weak_direction_probes_outcomes.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/weak_direction_probes_evidence.py .

# Issue #48 PKPD strong-nonlinearity gate (both declared designs): 9 + 12 scenarios of fit + curvature
# geometry + nuisance-profiled LaplaceContinuous NLL, ~20 minutes (release). Writes
# validation/curvature_geometry/reports/pkpd_gate*.json (with their wall time); `just validation`
# regenerates the README/plots.
curvature-pkpd-gate:
    cargo build --release -p mantra-cli
    python3 validation/scripts/curvature_pkpd_gate.py . data
    python3 validation/scripts/curvature_pkpd_gate.py . mle
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/curvature_geometry_evidence.py .
    python3 validation/scripts/render_curvature_geometry.py .

schemas-check:
    cargo run -q --release -p mantra-cli -- schema --check

# `omega`/`sigma` expression-leaf evidence (issue #97): derivative checks against finite differences,
# parameter recovery through the default `Rtr` with a naive and a wrong-form control, and the
# reparametrization identity, then the smoke-marked figures and validation/omega_sigma_leaves/README.smoke.md.
# About 15 s (8 seeds); `omega-sigma-leaves-full` runs 24 and owns README.md and the unmarked figures
# (issue #273). Needs the release example (`just validation` builds it).
omega-sigma-leaves:
    python3 validation/scripts/generate_omega_sigma_fixtures.py .
    python3 validation/scripts/run_omega_sigma_fixture_fits.py .
    ./target/release/examples/omega_sigma_evidence --mode smoke
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_omega_sigma_leaves.py . --mode smoke

omega-sigma-leaves-full:
    python3 validation/scripts/generate_omega_sigma_fixtures.py .
    python3 validation/scripts/run_omega_sigma_fixture_fits.py .
    cargo run -q --release -p mantra-fit --example omega_sigma_evidence -- --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_omega_sigma_leaves.py . --mode full

# `linear_algebra` expression-node evidence (issue #68): parameter recovery through the default `Rtr`
# of a model whose conditional-variance correction is a `solve` over `omega` cells, against the
# marginal control (6 seeds), plus a 5x5 conditional-slope case (1 seed, a few seconds per fit), then the
# smoke-marked figures and validation/linear_algebra/README.smoke.md. ~25 s; `linear-algebra-full` runs 24
# and 6 seeds and owns README.md and the unmarked figures (issue #273). Needs the release example (`just validation` builds it).
linear-algebra:
    ./target/release/examples/linear_algebra_evidence --mode smoke
    ./target/release/mantra fit validation/linear_algebra/fixtures/solve_initial.model.json validation/linear_algebra/fixtures/population_seed1.events.json --output validation/linear_algebra/reports/solve_fit_seed1.json
    ./target/release/mantra fit validation/linear_algebra/fixtures/five_by_five_solve_initial.model.json validation/linear_algebra/fixtures/five_by_five.events.json --held-request validation/linear_algebra/fixtures/five_by_five.held-request.json --output validation/linear_algebra/reports/five_by_five_fit_seed1.json
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_linear_algebra.py . --mode smoke

linear-algebra-full:
    cargo run -q --release -p mantra-fit --example linear_algebra_evidence -- --mode full
    ./target/release/mantra fit validation/linear_algebra/fixtures/five_by_five_solve_initial.model.json validation/linear_algebra/fixtures/five_by_five.events.json --held-request validation/linear_algebra/fixtures/five_by_five.held-request.json --output validation/linear_algebra/reports/five_by_five_fit_seed1.json
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_linear_algebra.py . --mode full

# Executable-units evidence (issue #71): every unit-bearing artifact through the real `mantra` CLI
# (conversion factors against an independent exact-rational oracle, adversarial model/data cases,
# one model in two unit systems, and a default-`rtr` fit in both), then declared unit definitions
# (issue #240: molar and potency conversions against an exact oracle, adversarial cases, mass vs
# molar fits, a parent/metabolite system and a recovered potency), then figures and
# validation/units/README.md. About half a minute; needs the release binary (`just validation` builds it).
units:
    python3 validation/scripts/run_units_cases.py .
    python3 validation/scripts/run_unit_definitions.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_units.py .

# Optimizer chart-invariance study (issue #42): independent analytical oracle, production fixed-point
# extraction on paired authorings, paired fits, thread-count bitwise check, gate + README + figure.
# Full mode adds iterate-by-iterate paths and ridge-swept fits (~1 min); needs the release example.
# Writes the study's README.md, figure, `production_fits.json` and `summary.json`.
# See validation/optimizer_invariance/README.md.
optimizer-invariance:
    cargo build -q --release -p mantra-fit --example optimizer_invariance
    python3 validation/scripts/optimizer_invariance_oracle.py .
    python3 validation/scripts/run_optimizer_invariance.py . full
    python3 validation/scripts/verify_optimizer_invariance.py . full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_optimizer_invariance.py . full

# Bounded slice of the above, run by `just validation` (final-fit pairs only; no prefixes or ridge fits).
# Writes only smoke-marked files (README.smoke.md, `*_smoke.json`, `*-smoke.png`), never the full
# study's (issue #273, validation/scripts/evidence_tier.py).
optimizer-invariance-smoke:
    python3 validation/scripts/release.py build -p mantra-fit --example optimizer_invariance
    python3 validation/scripts/optimizer_invariance_oracle.py .
    python3 validation/scripts/run_optimizer_invariance.py . smoke
    python3 validation/scripts/verify_optimizer_invariance.py . smoke
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_optimizer_invariance.py . smoke

# Derived-metrics evidence (issue #64): authors the fixtures, runs every case through the real
# `mantra metrics` CLI, checks each result against an independent numpy/scipy reference and
# regenerates the figures and validation/derived_metrics/README.md. A few seconds; needs the release
# binary (`just validation` builds it first).
derived-metrics:
    python3 validation/scripts/generate_derived_metrics_fixtures.py .
    python3 validation/scripts/run_derived_metrics_cases.py .
    python3 validation/scripts/derived_metrics_oracle.py .
    python3 validation/scripts/derived_metrics_method_timing.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/derived_metrics_observed.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_derived_metrics.py .

# Derived-events evidence (issue #255): authors the fixtures, runs every responder, event-time,
# recurrent-count, running-average, exact-tail, EBE and decision case through the real `mantra`
# CLI, checks each against an independent numpy/scipy reference and regenerates the figures and
# validation/derived_events/README.md. About 30 s; needs the release binary.
derived-events:
    python3 validation/scripts/generate_derived_events_fixtures.py .
    python3 validation/scripts/run_derived_events_cases.py .
    python3 validation/scripts/derived_events_oracle.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_derived_events.py .

# Output-trace evidence (issue #100): runs the requests through the real `mantra outputs` CLI,
# compares every read with an independent numpy closed form and regenerates
# validation/output_traces/README.md. A couple of seconds; needs the release binary.
output-traces:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/output_traces_evidence.py .

# Issue #100: parameter recovery through the occasion-aware fit and through lumped group etas on the
# Michaelis-Menten, zero-order, mammillary, matrix-exponential and transit kernels, each with a naive
# control, rendered into validation/occasion_kernels/README.md. Fits five models three ways, so it
# stays on demand (about a minute release-built) rather than in `just validation`.
occasion-kernels:
    cargo run -q --release -p mantra-fit --example occasion_kernel_recovery_evidence
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_occasion_kernel_recovery.py .

# Decision-analysis evidence (issue #66): authors the fixtures, runs every case through the real
# `mantra design` CLI, checks the results against an independent closed-form reference and
# regenerates the figures and validation/decision/README.md. A few seconds; needs the release
# binary (`just validation` builds it first).
decision:
    python3 validation/scripts/generate_decision_fixtures.py .
    python3 validation/scripts/run_decision_cases.py .
    python3 validation/scripts/decision_oracle.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_decision.py .

# Decision sensitivities (issue #66, stage 3): gradients of criteria with respect to decision
# coordinates through the real `mantra design --sensitivities`, against an independent closed form,
# plus the refusals; regenerates validation/decision_sensitivity/README.md. A few seconds.
decision-sensitivity:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/decision_sensitivity_evidence.py .

# Sampling-design (observation-time) D-optimization (issue #45): `mantra design-sampling` on an oral
# one-compartment model against an independent sympy/scipy analytical optimum, a grid comparator,
# and 400-replicate simulation-estimation versus a baseline schedule, plus the IV-bolus boundary
# supremum; regenerates validation/design_sampling/README.md. Under a minute with the release build.
design-sampling:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/design_sampling_evidence.py .

# Design information operators (issue #49): the first-order Fisher-Rao information (both variants) and
# its exact observation-time derivative against an independent sympy oracle on oral and linear-mixed
# fixtures, and the Laplace expected information against the exact Fisher information of the linear
# mixed model; regenerates validation/design_information/ (README via render_design_information.py).
# About 15 s with the release build.
design-information:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/design_information_evidence.py .

# The FirstOrderGaussianContinuous objective (issue #305): its value, exact score and full Fisher
# information against an independent sympy/mpmath oracle (50 digits, a closed-form and a
# finite-difference score) on the oral model under every supported residual family, an
# ill-conditioned Omega and the linear mixed model, and mantra's score at the oracle's maximum-
# likelihood point of the linear model; regenerates validation/first_order_gaussian/ (README via
# render_first_order_gaussian.py). About 45 s, the oracle's 50-digit arithmetic.
first-order-gaussian:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/first_order_gaussian_evidence.py .

# Issue #222's evidence for the lower-Laplace objectives (validation/lower_laplace/): exact derivatives
# against differences, the independent mantra-reference terms and their wrong variants, the four
# objectives side by side, every routed optimizer on the expected-curvature objective, and estimates
# with standard errors under each objective. About 15 s after the release build; README via
# render_lower_laplace.py.
lower-laplace:
    cargo run -q --release -p mantra-fit --example lower_laplace_evidence -- validation/lower_laplace/reports/lower_laplace_evidence.json
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_lower_laplace.py .
    python3 validation/scripts/render_lower_laplace.py .

# Issue #193 (via #185): where one iteration of the K = 181 occasion fit spends its time, against the rule in
# validation/occasion_logdet_backend_spike/README.md ("Issue #193"). On demand (a few minutes).
occasion-iteration-cost-k181:
    cargo build --release -p mantra-fit --example occasion_iteration_cost
    cargo run -q --release -p mantra-fit --example occasion_iteration_cost -- .
    python3 validation/scripts/render_occasion_logdet_backend_spike.py .

# Issue #185: the occasion fit at K = 181, `mantra fit` on the large-scale cohort's every-dose Ka model
# (validation/iov_fitting/README.md section 5). On demand, heavy (about an hour: ~80 s per iteration).
iov-fit-k181:
    cargo build --release -p mantra-cli
    python3 validation/scripts/iov_fit_k181.py .
    python3 validation/scripts/render_iov_fitting.py .

# Issue #315: the first-order Gaussian law of an occasion-level plan as a recovery stage, on issue #100's five
# occasion kernels from two starts: direct rtr[occasion] against first-order then rtr[occasion], with the transfer
# taking everything or leaving Pi at its declaration (validation/occasion_first_order/README.md). On demand, a few
# minutes release-built.
occasion-first-order-kernels:
    cargo run -q --release -p mantra-fit --example occasion_first_order_pipeline
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/render_occasion_first_order.py .

# Issue #315: the same two pipelines on the K = 181 cohort, against the direct fit of `just iov-fit-k181`. On demand,
# heavy (about an hour).
occasion-first-order-k181:
    cargo build --release -p mantra-cli
    python3 validation/scripts/occasion_first_order_k181.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/render_occasion_first_order.py .

# Issue #314: every optimizer that fits a marginal objective, on each latent structure's acceptance cohort,
# against rtr's fit of the same cohort; the renderer fails unless the catalog's latent_structures is exactly
# what the fits reach. On demand (a few minutes).
structured-optimizers:
    cargo build --release -p mantra-fit --example structured_optimizers_study
    cargo run -q --release -p mantra-fit --example structured_optimizers_study -- .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/render_structured_optimizers.py .

# Issue #185: the occasion fit's metric, block-diagonal against dense, on the preregistered fixtures
# (validation/occasion_metric_density/preregistration.json), one fit at a time; the rule written there decides
# the default. Raw fits stay under target/occasion_metric_density/. On demand.
occasion-metric-density:
    cargo build --release -p mantra-cli
    python3 validation/scripts/occasion_metric_density.py .
    python3 validation/scripts/render_occasion_metric_density.py .

# Issue #222's research pilot: the preregistered comparison of PriorMomentGaussianContinuous with the FO,
# conditional FO and Laplace objectives against a resolved adaptive Gauss-Hermite reference
# (validation/prior_moment_gaussian/preregistration.json). Data are drawn by the script, independently of
# the engine; raw replicates stay under target/prior_moment_pilot/. On demand (several minutes).
prior-moment-pilot:
    cargo build --release -p mantra-fit --example prior_moment_pilot
    rm -rf target/prior_moment_pilot
    python3 validation/scripts/prior_moment_pilot.py . --workers 8

# Issue #307's evidence: the iterative two-stage stage against mantra-reference's linear-Gaussian EM
# and ECM (iterate by iterate, and the exact marginal score at its fixed point), and its hand-over
# into a Laplace stage on two nonlinear fixtures; regenerates validation/iterative_two_stage/ (README
# via render_iterative_two_stage.py). About 6 s with the release example.
iterative-two-stage:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/iterative_two_stage_evidence.py .
    python3 validation/scripts/render_iterative_two_stage.py .

# Issue #54's every-commit evidence: the conditional sampler against exact Gaussian posteriors, the SAEM
# reference stage against the exact maximum-likelihood estimate and against Laplace and adaptive
# Gauss-Hermite fits, the Louis information against the exact observed information and against the Laplace
# and adaptive Gauss-Hermite observed Hessians, and thread invariance of both; regenerates validation/saem/
# (README via render_saem.py), with the importance-sampling evaluation against the closed-form and
# quadrature marginal likelihoods and after a SAEM stage; and (issue #355) SAEM, importance-sampling EM,
# the importance-sampling evaluation and the Louis information on left-censored and count records against
# an independent quadrature of the exact marginal likelihood. About a minute with the release examples.
saem:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/saem_evidence.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/saem_records_evidence.py .
    python3 validation/scripts/render_saem.py .

# Issue #54's parallel-invariance smoke: the SAEM stage, the Louis information, the importance-sampling
# evaluation, importance-sampling EM, the two posterior samplers (issue #304) and a pipeline give the
# same bytes at 1, 2 and 8 threads, with a failed subject, failed proposals, failed and appended draws,
# NUTS divergences and failed gradients, and a resumed sampler in the fixtures; a posterior predictive
# simulation of new and of sampled subjects; the SAEM and sampler stages through the binary at two
# thread counts; and (issue #365) a covariate search's conditional samples, with failed proposals, and
# the conventional COSSAC, SAMBA and covSAMBA on both exact backends and through the binary; and (issue
# #329) a QSP residual-cost multistart with failed starts; and (issue #22) the SDE slice's Euler-Maruyama paths
# on keyed Brownian trees, at 1, 2 and 8 threads, under an inserted observation, and through the binary at two
# thread counts (the reports differ only in the recorded thread count). Under half a minute once built: it is in
# `just check` through `cargo test`, and it is the target a CI job would run on its own.
stochastic-invariance-smoke:
    cargo test -p mantra-fit --test stochastic_parallel_invariance
    cargo test -p mantra-engine --test derived_metrics_levels a_population_draws
    cargo test -p mantra-engine --test frem_value metrics_ask_for_an_experiment
    cargo test -p mantra-fit --test mixture_model_events the_marginal_is_the_sum
    cargo test -p mantra-fit --test posterior_predictive the_same_at_every_thread_count
    cargo test -p mantra-fit --test posterior_shrinkage the_same_at_every_thread_count
    cargo test -p mantra-fit --test group_lasso_catalog
    cargo test -p mantra-fit --test variational -- a_run_is_bitwise a_set_of_fresh_draws
    cargo test -p mantra-fit --test amortized_variational an_amortized_run_in_batches
    cargo test -p mantra-cli --test saem_cli the_same_at_every_thread_count
    cargo test -p mantra-cli --test posterior_sampling_cli the_same_at_every_thread_count
    cargo test -p mantra-screening --test covariate_search_conditional
    cargo test -p mantra-postre --test conventional_search
    cargo test -p mantra-cli --test covariate_search_cli the_same_at_every_thread_count
    cargo test -p mantra-qsp --test search a_residual_cost_search_is_thread_invariant
    cargo test -p mantra-qsp --test cohort a_candidate_s_draw_does_not_depend_on_the_cohort_size_and_the_ledger_on_the_threads
    cargo test -p mantra-qsp --test vpop_simulation a_vpop_simulated_under_a_new_protocol_keeps_its_vps_and_its_weights
    cargo test -p mantra-explore --test morris the_effects_and_their_intervals_do_not_depend_on_the_threads
    cargo test -p mantra-engine --test sde_kalman simulation_is_bitwise_thread_invariant
    cargo test -p mantra-engine --test sde_kalman inserting_an_observation_leaves_the_other_records_unchanged
    for t in 1 8; do cargo run -q -p mantra-cli -- simulate validation/differential_classes/slices/sde/oral_process_noise.model.json validation/differential_classes/slices/sde/oral_process_noise.events.json --replicates 3 --seed 7 --sde-step 0.25 --sde-refinement 2 --threads $t > target/sde-invariance-$t.json || exit 1; done; grep -q '"scheme": "euler_maruyama"' target/sde-invariance-1.json && diff <(grep -v '"threads":' target/sde-invariance-1.json) <(grep -v '"threads":' target/sde-invariance-8.json)

# Issue #304: importance-sampling EM against the exact EM path of a linear-Gaussian model (its distance
# shrinking as 1/sqrt(S)) and the exact estimate over seeds, the ascent rule, the stage against Laplace and
# adaptive Gauss-Hermite fits of two nonlinear models under each proposal policy, and the evaluation's
# Pareto k, probes and standard-error coverage; regenerates validation/importance_em/ (README via
# render_importance_em.py). About 80 s with the release example.
importance-em:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/importance_em_evidence.py .
    python3 validation/scripts/render_importance_em.py .

# Issue #304, every commit: NUTS and Metropolis-within-Gibbs on a linear-Gaussian posterior against a
# random walk on its exact marginal and an independent NumPy conjugate Gibbs sampler (means, sds, R-hat,
# ESS, divergences), the NUTS defect fixed in 74fdad37 against its record, and effective draws per
# subject pass; writes the smoke-marked files of validation/posterior_sampling/. About 80 s.
posterior-sampling-smoke:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/posterior_sampling_evidence.py . --mode smoke
    python3 validation/scripts/render_posterior_sampling.py . --mode smoke

# Issue #304, every commit: posterior predictive checks through the CLI. A 45-subject oral population
# sampled by metropolis-gibbs, `simulate --posterior-sample` of new and of sampled subjects, `vpc` and
# `plot vpc`, and a control under a prior in conflict with the data on Ka that the check must flag;
# an independent NumPy oracle recomputes the draw selection, every prediction, the effects' and
# residuals' laws and every VPC statistic. Writes validation/posterior_predictive/. About a minute.
posterior-predictive:
    python3 validation/scripts/release.py build -p mantra-cli
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/posterior_predictive_evidence.py .
    python3 validation/scripts/render_posterior_predictive.py .

# Issue #304, every commit: NPAG through the CLI on data NumPy generates from discrete mixing laws.
# The fixed grid and its certificate in one effect (an independent NumPy likelihood at the support, a
# multiplicative-EM fine grid, D at every fine-grid point), recovery of two atoms in two effects with
# the residual scale shared, and a fixed-support bootstrap. Writes validation/nonparametric/. About
# half a minute.
nonparametric:
    python3 validation/scripts/release.py build -p mantra-cli
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/nonparametric_evidence.py .
    python3 validation/scripts/render_nonparametric.py .

# Issue #304, on demand: nlmixr2est's npag on the data of NPAG's first evidence layer, from the same
# model and start with its residual update off; both supports scored by the layer's NumPy oracle. Only
# the model, the data and the start are matched. Writes validation/nonparametric/reports/nlmixr2.json.
# Needs R with the nlmixr2 package.
nonparametric-nlmixr2:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/nonparametric_nlmixr2.py .
    python3 validation/scripts/render_nonparametric.py .

# Issue #304, on demand: Pmetrics's NPAG on the data of NPAG's first evidence layer, in the same box with
# the proportional error held. Pmetrics's assay error reads the observation, MANTRA's the prediction,
# so the NumPy oracle scores every support under both laws and holds each tool to its own certificate
# on its own law. Writes validation/nonparametric/reports/pmetrics.json and assets/external.png. Needs R
# with Pmetrics in MANTRA_PMETRICS_LIB (default ~/.mantra-envs/pmetrics/R-lib; install with
# `install.packages("Pmetrics", lib = LIB, repos = c("https://lapkb.r-universe.dev", getOption("repos")))`).
nonparametric-pmetrics:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/nonparametric_pmetrics.py .
    python3 validation/scripts/render_nonparametric.py .

# Issue #304, every commit: simulation-based calibration's pipeline at twelve replicates of
# Metropolis-within-Gibbs and of its control (a mis-stated inverse-Wishart convention), datasets drawn
# from the prior in NumPy and SciPy, every fit through `mantra fit`; writes the smoke-marked files of
# validation/posterior_sbc/. Too small to test uniformity; about a minute.
posterior-sbc-smoke:
    python3 validation/scripts/release.py build -p mantra-cli
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/posterior_sbc.py . --mode smoke --workers 4
    python3 validation/scripts/render_posterior_sbc.py . --mode smoke

# Issues #379 and #368, every commit: the Bayesian covariate search study's pipeline at one small
# cell (horseshoe and group-LASSO priors by NUTS and Gibbs, on the draw bank and on the records,
# beside the full model, SCM+, COSSAC and the group LASSO through the catalog optimizer), the prior
# predictive sparsity grid, and the calibration pipeline at eight replicates; writes the smoke-marked
# files of validation/covariates_bayesian/. About four minutes.
covariates-bayesian-smoke:
    python3 validation/scripts/release.py build -p mantra-cli
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/covariates_bayesian_prior_grid.py .
    python3 validation/scripts/covariates_bayesian_study.py . --mode smoke
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/covariates_bayesian_sbc.py . --mode smoke --workers 4
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/render_covariates_bayesian.py . --mode smoke
    python3 validation/scripts/covariates_bayesian_verify.py . --mode smoke

# Issues #379 and #368, on demand: the frozen study (validation/covariates_bayesian/protocol.json)
# (two grids, 47 datasets, two at a time) and the calibration at 200 replicates per arm. About 18 h.
covariates-bayesian:
    cargo build -q --release -p mantra-cli
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/covariates_bayesian_prior_grid.py .
    python3 validation/scripts/covariates_bayesian_study.py . --mode full --workers 2
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/covariates_bayesian_sbc.py . --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/render_covariates_bayesian.py . --mode full
    python3 validation/scripts/covariates_bayesian_verify.py . --mode full

# Issue #379, on demand: the horseshoe's posterior on three of the study's 12-subject datasets and on the
# same with effect sizes balanced over parameters, by Stan and by MANTRA's samplers from two starts each,
# under the exported prior and under a proper prior on the variances. Needs cmdstanpy and CmdStan in
# MANTRA_STAN_ENV (default ~/.mantra-envs/stan). About 50 minutes, 26 of them the two NUTS fits; a rerun
# keeps the samples under target/covariates_bayesian/stan_check.
covariates-bayesian-stan:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/covariates_bayesian_stan.py . --replicates 3 --balanced
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/render_covariates_bayesian.py . --mode full
    python3 validation/scripts/covariates_bayesian_verify.py . --mode full

# Issue #304, on demand: the preregistered calibration (validation/posterior_sbc/README.md), 1000
# replicates per arm (NUTS, Metropolis-within-Gibbs, the control), on every core but two.
posterior-sbc:
    cargo build -q --release -p mantra-cli
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/posterior_sbc.py . --mode full
    python3 validation/scripts/render_posterior_sbc.py . --mode full

# Issue #304, on demand: the same at the schedule the NUTS defect was measured under (4 chains of 1000 +
# 16000), and the two samplers on the one-compartment oral fixture's posterior; writes
# validation/posterior_sampling/README.md and its reports. About 35 minutes.
posterior-sampling:
    cargo build --release -p mantra-fit --example posterior_sampling_evidence
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/posterior_sampling_evidence.py . --mode full
    python3 validation/scripts/render_posterior_sampling.py . --mode full

# Issue #304, on demand: MANTRA's nuts and metropolis-gibbs against Stan's NUTS on twenty of the calibration
# study's datasets: one density (Stan's log_prob at MANTRA's draws), one posterior (means and SDs in combined
# MCSEs) and the samplers' behaviour (divergences, step size, ESS per gradient) at target acceptance 0.8 and
# 0.95. Writes validation/posterior_stan/. Needs cmdstanpy and CmdStan in MANTRA_STAN_ENV (default
# ~/.mantra-envs/stan). About 25 minutes.
posterior-stan:
    cargo build -q --release -p mantra-cli
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/posterior_stan.py .
    python3 validation/scripts/render_posterior_stan.py .

# Issue #341, on demand: the general first-order evaluation path's cost at each stage listed in
# validation/first_order_cost/stages.json, every stage's commit built in a worktree under target/ and
# measured by this tree's `first_order_gradient_cost` example in one sitting, single-threaded; a parked
# experiment is a stage's commit with a patch under the layer's experiments/ applied.
first-order-cost:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/first_order_cost.py . run
    python3 validation/scripts/render_first_order_cost.py .

# Issue #434, on demand: a LaplaceContinuous fit's wall time on the six FeRx cases at each stage
# listed in validation/laplace_fit_cost/stages.json, every stage's `mantra` built in a worktree under
# target/ and run in one sitting, single-threaded (rtr, rtr's conventional step, lbfgs, bfgs); every
# stage must write every fit's same bytes. FeRx's rows are its committed benchmark's.
laplace-fit-cost:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/laplace_fit_cost.py .
    python3 validation/scripts/render_laplace_fit_cost.py .
    python3 validation/scripts/verify_laplace_fit_cost.py .

# Issue #437, on demand: an integrated generic_ode fit's wall time at each stage listed in
# validation/ode_solver_cost/stages.json, every stage's `mantra` built in a worktree under target/ and
# run in one sitting, single-threaded (lbfgs, bfgs, rtr, rtr's conventional step) on mm_oral_ode and
# warfarin_ode_laplace under the integrator; every stage must write the gated fits' same bytes. At the
# last stage, the declared steppers and affine split at the default and FeRx's tolerances, a tolerance
# ladder and the lane loop. About an hour.
ode-solver-cost:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/ode_solver_cost.py .
    python3 validation/scripts/render_ode_solver_cost.py .
    python3 validation/scripts/verify_ode_solver_cost.py .

# Issue #476, on demand: a fit on the one ODE solver it chooses for itself against the declared solver,
# every model and optimizer of validation/ode_solver_cost/per_fit_go_rule.json, two alternating arms on
# one thread, and the same fit at three thread counts; the rule was committed before any measurement.
# `just per-fit-solver smoke` runs every model once under `lbfgs`, in about ten minutes.
per-fit-solver mode="full":
    cargo build -q --release -p mantra-cli
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/per_fit_solver.py . --mode {{mode}}
    python3 validation/scripts/render_per_fit_solver.py . --mode {{mode}}
    python3 validation/scripts/verify_per_fit_solver.py . --mode {{mode}}

# Issue #476, on demand: the stiff models of the same rule under `rodas4_jet` against today's defaults, and
# two published reaction networks (fetched at a pinned commit, needs network) with dense or sparse LU and
# forward sensitivities or the checkpointed adjoint. At most two hours; it decides no default.
# `just implicit-solver-cost full networks` runs the networks alone, in about 15 minutes.
implicit-solver-cost mode="full" part="all":
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/implicit_solver_cost.py . --mode {{mode}} --part {{part}}
    python3 validation/scripts/render_implicit_solver_cost.py . --mode {{mode}}

# Issue #411, on demand: a generic_ode sensitivity solve's per-call leaf bookkeeping at each stage listed in
# validation/generic_ode_leaf_cost/stages.json, every stage's commit built in a worktree under target/ and
# run in one sitting, single-threaded: the Fujita QSP local fit (fetched at a pinned commit, needs network
# access) and a tier-6 Laplace fit. Every stage must write the same bytes. About half an hour.
generic-ode-leaf-cost:
    python3 validation/scripts/generic_ode_leaf_cost.py .
    python3 validation/scripts/render_generic_ode_leaf_cost.py .

# Issue #304, on demand: every proposal policy over ten seeds on both nonlinear fixtures, every seed in the
# denominators; writes validation/importance_em/reports/recovery.json and assets/recovery.png. The evidence
# gate GA chooses the default proposal policy from. Estimated half an hour.
importance-em-recovery:
    cargo build --release -p mantra-fit --example importance_em_evidence
    ./target/release/examples/importance_em_evidence --recovery
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/importance_em_evidence.py . recovery
    python3 validation/scripts/render_importance_em.py .

# Issue #304, on demand: nlmixr2est's imp and impmap on the chain fixture importance-sampling EM is checked
# on, over five seeds, against MANTRA's stage and the adaptive Gauss-Hermite fit; only the model, the data
# and the start are matched, each side's settings recorded. Writes
# validation/importance_em/reports/nlmixr2.json. Needs R with the nlmixr2 package.
importance-em-nlmixr2:
    cargo build --release -p mantra-fit --example saem_evidence --example importance_em_evidence
    python3 validation/scripts/importance_em_nlmixr2.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/importance_em_evidence.py . nlmixr2
    python3 validation/scripts/render_importance_em.py .

# Issue #54, on demand: the SAEM stage's distance from the adaptive Gauss-Hermite fit over twelve seeds,
# three step exponents and three schedules, and how its burn-in iterates wander; writes
# validation/saem/reports/schedules.json. About an hour.
saem-schedules:
    cargo build --release -p mantra-fit --example saem_evidence
    ./target/release/examples/saem_evidence --schedules
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/saem_on_demand_plots.py . schedules
    python3 validation/scripts/render_saem.py .

# Issue #54, on demand: nlmixr2's SAEM on the same data as the stage (needs R with nlmixr2); no
# compatibility is claimed. Writes validation/saem/reports/nlmixr2.json.
saem-nlmixr2:
    cargo build --release -p mantra-fit --example saem_evidence
    python3 validation/scripts/saem_nlmixr2.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/saem_on_demand_plots.py . nlmixr2
    python3 validation/scripts/render_saem.py .

# Issue #202's every-commit evidence: population priors against SciPy (every family and measure, the
# inverse-Wishart, NONMEM's NWPRI reading as its guide's inverse-gamma substitution), every estimator on
# the Gaussian update of a linear mixed model, posterior_local's precision, a prior made from one study's
# fit read by a second against the pooled fit, and every refusal; regenerates validation/population_prior/
# (README via render_population_prior.py). About 6 s with the release example.
population-prior:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/population_prior_evidence.py .
    python3 validation/scripts/render_population_prior.py .

# Issue #202's preregistered simulation study, smoke slice: two replicates of every scenario and arm
# (`validation/population_prior/PROTOCOL.md`), every planned fit counted; decides nothing. A few
# seconds with the release build.
population-prior-study-smoke:
    python3 validation/scripts/population_prior_study.py . --phase smoke

# On demand (issue #202): the study's pilot on development seeds, which sets the thresholds the
# protocol freezes; it applies none. Writes reports/study_pilot.json and the README's pilot table.
population-prior-pilot:
    cargo build --release -p mantra-cli
    python3 validation/scripts/population_prior_study.py . --phase pilot
    python3 validation/scripts/render_population_prior.py .

# On demand (issue #202): the held-out study. Refuses to run until protocol.json is frozen with its
# own digest. Writes reports/study.json and the README's study tables.
population-prior-held-out:
    cargo build --release -p mantra-cli
    python3 validation/scripts/population_prior_study.py . --phase held_out
    python3 validation/scripts/render_population_prior.py .
    python3 validation/scripts/verify_population_prior.py .

# Issue #305's poor-start ablation, smoke slice: the linear mixed model's ordinary and one adverse
# start through every arm (`validation/first_order_recovery/PROTOCOL.md`), every planned run
# counted; decides nothing. A few seconds with the release build.
first-order-recovery-smoke:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/first_order_recovery_run.py . --phase smoke
    python3 validation/scripts/render_first_order_recovery.py . --mode smoke

# On demand (issue #305): the ablation's pilot on the development fixtures only, which sets the
# thresholds the protocol freezes; it applies none. Writes reports/pilot.json and README.md.
first-order-recovery-pilot:
    cargo build --release -p mantra-cli
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/first_order_recovery_run.py . --phase pilot
    python3 validation/scripts/render_first_order_recovery.py . --mode full

# On demand (issue #305): the held-out ablation. Refuses to run until protocol.json is frozen with
# its own digest.
first-order-recovery-held-out:
    cargo build --release -p mantra-cli
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/first_order_recovery_run.py . --phase held_out
    python3 validation/scripts/render_first_order_recovery.py . --mode full

# Design criteria (issue #49): D, Ds, principal block, A, c (explicit and a derived-metric estimand) and the natural chart
# against an independent sympy/scipy oracle (values, exact time gradients, optima), chart invariance and the singularity
# policies; regenerates validation/design_criteria/ (README via render_design_criteria.py). Under a minute.
design-criteria:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/design_criteria_evidence.py .

# Design space constraints (issue #49): windows, spacing, fixed and optional samples, budget and the clinical grid against
# an independent scipy SLSQP/enumeration oracle; regenerates validation/design_constraints/ (README via
# render_design_constraints.py). Under a minute.
design-constraints:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/design_constraints_evidence.py .

# Subject allocation (issue #49): relaxed weights, rounding, exchange and exhaustive integer search, and the joint
# times-and-allocation search against an independent multiplicative-algorithm/enumeration/scipy oracle; regenerates
# validation/design_allocation/ (README via render_design_allocation.py). About 15 s.
design-allocation:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/design_allocation_evidence.py .

# Design criteria over worlds (issue #49): Bayesian, robust minimax/CVaR and compound rules against an independent
# Gauss-Hermite/BFGS/SLSQP-epigraph oracle; regenerates validation/design_worlds/ (README via render_design_worlds.py).
# On demand (issue #85): covariate screening by a score test at a fitted null, the full tier (100
# replicates over eight scenarios: null rich and sparse, a weight power effect at three sizes, a weight
# step, sex, a rare genotype), `validation/covariate_score_screening/README.md`. A few minutes on many
# cores. Run it on a clean tree (`just on-demand covariate-score-screening`) and commit the reports.
covariate-score-screening:
    cargo build --release -p mantra-cli
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/covariate_score_evidence.py . --mode full
    python3 validation/scripts/render_covariate_score.py . --mode full

# About 50 s.
design-worlds:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/design_worlds_evidence.py .

# FREM exactness (issue #212), every commit: the joint likelihood against an independent oracle,
# what each wrong objective would report, units, the translation identity, B_S/V_S against the
# sweep, the closure's derivatives; writes validation/frem/exactness/. About 90 s.
frem-exactness:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/frem_exactness_evidence.py .
    python3 validation/scripts/render_frem.py . --page exactness

# FREM recovery (issue #212), the every-commit slice: two scenarios, three replicates, the
# fixed-effect identity, the support matrix; writes validation/frem/README.smoke.md. The full
# study is `just frem-recovery` (on demand). About 20 s.
frem-recovery-smoke:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/frem_evidence.py . --mode smoke
    python3 validation/scripts/render_frem.py . --page recovery --mode smoke

# On demand (issue #212): FREM recovery, the full tier (100 replicates of 100 subjects over six
# scenarios, two of them stress cases), validation/frem/README.md. Run it on a clean tree
# (`just on-demand frem-recovery`) and commit the reports.
frem-recovery:
    cargo build --release -p mantra-cli
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/frem_evidence.py . --mode full
    python3 validation/scripts/render_frem.py . --page recovery --mode full

# On demand (issue #212): a post-hoc follow-up of the full study, run after it missed a coverage
# tolerance on `rich_complete` (B[ETA_V,WT], 84 of 100): the same scenario at 300 replicates (its
# first 100 the main run's own), to tell an undercoverage from Monte Carlo noise. Labelled post hoc
# on the page; it changes no verdict of the main run.
frem-coverage-follow-up:
    cargo build --release -p mantra-cli
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/frem_evidence.py . --mode full --follow-up rich_complete --replicates 300
    python3 validation/scripts/render_frem.py . --page recovery --mode full

# Longitudinal FREM exactness (issue #212, Stage 2), every commit: the linear trajectory oracle,
# history-conditioned prediction and its no-leakage check, the coupled weight/PK solve against an
# independent integration and its derivatives, overlapping pathways, sparse-design identification,
# the refusals; writes validation/frem/longitudinal/exactness/. About 100 s.
frem-longitudinal-exactness:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/frem_longitudinal_exactness_evidence.py .
    python3 validation/scripts/render_frem_longitudinal.py . --page exactness

# Longitudinal FREM recovery (issue #212, Stage 2; the paper's time-varying weight rates since
# issue #303), the every-commit slice: the fixtures are what `frem_weight_pk.py` writes, then two
# replicates of 12 subjects of the weight/paracetamol example on rich weights, every arm but the
# exact-switch control (full tier only); writes
# validation/frem/longitudinal/README.smoke.md. The full study is `just frem-longitudinal-recovery`
# (on demand).
frem-longitudinal-recovery-smoke:
    python3 validation/scripts/release.py build -p mantra-cli
    python3 validation/scripts/frem_weight_pk.py . --check
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/frem_longitudinal_evidence.py . --mode smoke
    python3 validation/scripts/render_frem_longitudinal.py . --page recovery --mode smoke

# On demand (issue #212, Stage 2): longitudinal FREM recovery, the full tier (100 replicates of 60
# subjects on rich and sparse weights, five arms each), validation/frem/longitudinal/README.md.
# Several hours. Run it on a clean tree (`just on-demand frem-longitudinal-recovery`) and commit the
# reports.
frem-longitudinal-recovery:
    cargo build --release -p mantra-cli
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/frem_longitudinal_evidence.py . --mode full
    python3 validation/scripts/render_frem_longitudinal.py . --page recovery --mode full

# Curve trajectories (issue #216): the linear curve against a NumPy oracle and the state trajectory
# it replaces, every form `mantra model add-trajectory` writes, the refusals, the pre-fit
# identification of a sparse trajectory over every coordinate, and the overlap check in the
# identifiability report. About 2 s. validation/covariate_trajectories/exactness/README.md.
covariate-trajectories-exactness:
    python3 validation/scripts/release.py build -p mantra-cli
    python3 validation/scripts/covariate_trajectories_evidence.py . --page exactness
    python3 validation/scripts/render_covariate_trajectories.py . --page exactness

# Curve-trajectory recovery (issue #216), the every-commit slice: the fixtures are what
# `covariate_trajectories_data.py` writes through `mantra model add-trajectory`, then two replicates
# of 12 subjects of the three-weight and the population scenarios. About 30 s.
# validation/covariate_trajectories/README.smoke.md. The full study is
# `just covariate-trajectories-recovery` (on demand).
covariate-trajectories-recovery-smoke:
    python3 validation/scripts/release.py build -p mantra-cli
    python3 validation/scripts/covariate_trajectories_data.py . --check
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/covariate_trajectories_evidence.py . --page recovery --mode smoke
    python3 validation/scripts/render_covariate_trajectories.py . --page recovery --mode smoke

# Parameter relations (issue #98), the every-commit slice: two replicates of every arm of the five
# scenarios, fitted through `mantra fit`. About 10 s. validation/parameter_relations/README.smoke.md;
# the full study is `just parameter-relations` (on demand).
parameter-relations-smoke:
    python3 validation/scripts/release.py build -p mantra-cli
    python3 validation/scripts/parameter_relations_evidence.py . --mode smoke
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/render_parameter_relations.py . --mode smoke
    python3 validation/scripts/verify_parameter_relations.py . --mode smoke

# On demand (issue #98): parameter relations, the full tier (100 replicates of every arm). About ten
# minutes with four workers. Run it on a clean tree (`just on-demand parameter-relations`) and commit
# the report and the page.
parameter-relations:
    cargo build --release -p mantra-cli
    python3 validation/scripts/parameter_relations_evidence.py . --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/render_parameter_relations.py . --mode full
    python3 validation/scripts/verify_parameter_relations.py . --mode full

# On demand (issue #216): curve-trajectory recovery, the full tier (50 replicates of 40 subjects of
# the design-density grid, the associated and the population scenarios). About 2.6 h with two
# workers. Run it on a clean tree (`just on-demand covariate-trajectories-recovery`) and commit the
# reports.
covariate-trajectories-recovery:
    cargo build --release -p mantra-cli
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/covariate_trajectories_evidence.py . --page recovery --mode full
    python3 validation/scripts/render_covariate_trajectories.py . --page recovery --mode full

# On demand (issue #326): recovery through decisions read from the trajectory, the full tier, eight
# replicates of a threshold and a guard fit and the grazing study, validation/model_events/README.md. About 3 min.
# Run it on a clean tree (`just on-demand model-events-decision-recovery`) and commit the report.
model-events-decision-recovery:
    cargo build --release -p mantra-cli
    python3 validation/scripts/model_events_decision_recovery.py . --mode full

# On demand (issue #326, Stage 6): recovery through every latent structure, the full tier, four
# replicates per structure, validation/model_events/structured/README.md. About 15 min. Run it on a clean tree
# (`just on-demand model-events-structured-recovery`) and commit the report.
model-events-structured-recovery:
    cargo build --release -p mantra-cli
    python3 validation/scripts/model_events_structured_recovery.py . --mode full

# On demand (issue #326, Stage 7): every objective and optimizer with a generated event, the full
# tier, eight replicates, validation/model_events/objectives/README.md. About 17 min. Run it on a
# clean tree (`just on-demand model-events-objectives`) and commit the report.
model-events-objectives:
    cargo build --release -p mantra-cli
    python3 validation/scripts/model_events_objectives.py . --mode full

# Replicated recovery of a switch instant that moves with the parameters (issue #303, Stage 7),
# the smoke tier: one replicate per arm, validation/clocks/replicates/README.smoke.md. About 70 s.
clocks-replicates-smoke:
    python3 validation/scripts/release.py build -p mantra-cli
    python3 validation/scripts/clocks_switch_replicates.py . --mode smoke
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/render_clocks_replicates.py . --mode smoke

# On demand (issue #303, Stage 7): the full tier, 100 replicates per arm,
# validation/clocks/replicates/README.md. About 25 min on 8 workers. Run it on a clean tree
# (`just on-demand clocks-replicates`) and commit the report.
clocks-replicates:
    cargo build --release -p mantra-cli
    python3 validation/scripts/clocks_switch_replicates.py . --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/render_clocks_replicates.py . --mode full

# Categorical FREM exactness (issue #302), every commit: a nominal covariate's joint objective
# against an independent finite-mixture oracle, what each wrong objective would report, ordinal
# covariates' term against the oracle's conditioning and the Laplace gap, Genz's bivariate normal
# against adaptive quadrature; writes validation/frem/categorical/exactness/. About 60 s.
frem-categorical-exactness:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/frem_categorical_exactness_evidence.py .
    python3 validation/scripts/render_frem_categorical.py . --page exactness

# Categorical FREM recovery (issue #302), the every-commit slice: two replicates of the nominal arm
# with its two naive controls and of the ordinal arm; writes
# validation/frem/categorical/README.smoke.md. The full study is `just frem-categorical-recovery`
# (on demand). About 20 s.
frem-categorical-recovery-smoke:
    python3 validation/scripts/release.py build -p mantra-cli
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/frem_categorical_evidence.py . --mode smoke
    python3 validation/scripts/render_frem_categorical.py . --page recovery --mode smoke

# On demand (issue #302): categorical FREM recovery, the full tier (100 replicates of 250 subjects
# per arm), validation/frem/categorical/README.md. Run it on a clean tree
# (`just on-demand frem-categorical-recovery`) and commit the reports.
frem-categorical-recovery:
    cargo build --release -p mantra-cli
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/frem_categorical_evidence.py . --mode full
    python3 validation/scripts/render_frem_categorical.py . --page recovery --mode full

# On demand (issue #302): the tutorials' categorical FREM case worked against Pharmpy's
# post-processing of their Gaussian surrogate, validation/frem/categorical/example/README.md. Needs
# the PharmPy adapter's environment.
frem-categorical-example:
    cargo build --release -p mantra-cli
    UV_CACHE_DIR=/tmp/mantra-uv-cache uv run --project adapters/pharmpy python validation/scripts/frem_categorical_pharmpy_example.py .
    python3 validation/scripts/render_frem_categorical.py . --page example

# On demand (issue #212): FREM against Pharmpy's FREM post-processing at matched inputs,
# validation/frem/pharmpy/README.md. Needs the PharmPy adapter's environment.
frem-pharmpy:
    cargo build --release -p mantra-cli
    UV_CACHE_DIR=/tmp/mantra-uv-cache uv run --project adapters/pharmpy python validation/scripts/frem_pharmpy_evidence.py .
    python3 validation/scripts/render_frem.py . --page pharmpy

# Covariate screening by a score test (issue #85), the every-commit slice: three scenarios, three
# replicates; writes validation/covariate_score_screening/README.smoke.md. The full study is
# `just covariate-score-screening` (on demand). About 5 s.
covariate-score-screening-smoke:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/covariate_score_evidence.py . --mode smoke
    python3 validation/scripts/render_covariate_score.py . --mode smoke

# Likelihood-surface covariate identification (issue #318), the every-commit slice: two scenarios, one
# replicate, every method on one dictionary; writes validation/postre/README.smoke.md. The full study is
# `just postre-study` (on demand). About 15 s.
postre-smoke:
    python3 validation/scripts/postre_evidence.py . --mode smoke
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_postre.py . --mode smoke
    python3 validation/scripts/render_postre.py . --mode smoke

# Issue #318, the full tier (on demand): seven scenarios, twenty replicates; writes
# validation/postre/reports/study.json and the tables of validation/postre/README.md.
postre-study:
    python3 validation/scripts/postre_evidence.py . --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_postre.py . --mode full
    python3 validation/scripts/render_postre.py . --mode full

# Issue #365 (on demand): the conventional COSSAC, SAMBA and covSAMBA on Laplace refits added to the
# recorded Layer B run (each replicate's empirical-Bayes regression and, where the row holds it, its base
# objective checked against the recorded row); only these methods are run.
postre-study-conventional:
    python3 validation/scripts/postre_evidence.py . --mode full \
        --reuse validation/postre/reports/study.json --run cossac samba covsamba
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_postre.py . --mode full
    python3 validation/scripts/render_postre.py . --mode full

# FREM association geometry and observed-data information (issue #213, research), the every-commit
# slice: the protocol's `smoke` phase (two cells, two replicates of 40 subjects, the invariance
# variants, the default Louis setting); writes validation/frem_geometry/README.smoke.md. The full
# study is `just frem-geometry-study` (on demand).
frem-geometry-smoke:
    python3 validation/scripts/frem_geometry_evidence.py . --mode smoke
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_frem_geometry.py . --mode smoke
    python3 validation/scripts/render_frem_geometry.py . --mode smoke

# On demand (issue #213): the development pilot the protocol was frozen from, on development seeds
# (validation/frem_geometry/reports/pilot.json and the `pilot_*` figures). Run it on a clean tree
# (`just on-demand frem-geometry-pilot`) and commit the report.
frem-geometry-pilot:
    cargo build --release -p mantra-cli
    cargo build --release -p mantra-frem --example frem_geometry
    python3 validation/scripts/frem_geometry_evidence.py . --mode full --phase pilot
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_frem_geometry.py . --mode full --phase pilot

# On demand (issue #213): the held-out study the frozen protocol's decision rule is applied to
# (validation/frem_geometry/README.md). The runner refuses unless protocol.json is frozen and its
# digest is its own. Run it on a clean tree (`just on-demand frem-geometry-study`) and commit the
# reports.
frem-geometry-study:
    cargo build --release -p mantra-cli
    cargo build --release -p mantra-frem --example frem_geometry
    python3 validation/scripts/frem_geometry_evidence.py . --mode full --phase held_out
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_frem_geometry.py . --mode full
    python3 validation/scripts/render_frem_geometry.py . --mode full

# Where the Laplace information can stand for the exact marginal's (issue #53), the every-commit
# slice: six of the protocol's cells, two data sets of 40 subjects each, both oracles, the
# conditional-only control and the runner at 1, 2 and 8 threads; writes
# validation/laplace_information/README.smoke.md. The full study is `just laplace-information-study`.
laplace-information-smoke:
    python3 validation/scripts/laplace_information_evidence.py . --mode smoke
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_laplace_information.py . --mode smoke
    python3 validation/scripts/render_laplace_information.py . --mode smoke

# On demand (issue #53): the development pilot the protocol was frozen from, on its own seeds
# (validation/laplace_information/reports/pilot.json and the `pilot_*` figures).
laplace-information-pilot:
    cargo build --release -p mantra-fit --example laplace_information
    python3 validation/scripts/laplace_information_evidence.py . --mode full --phase pilot
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_laplace_information.py . --mode full --phase pilot

# On demand (issue #53): the study under the frozen protocol (validation/laplace_information/README.md).
# The script refuses unless protocol.json is frozen and its digest is its own. Run it on a clean tree
# (`just on-demand laplace-information-study`) and commit the report.
laplace-information-study:
    cargo build --release -p mantra-fit --example laplace_information
    python3 validation/scripts/laplace_information_evidence.py . --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_laplace_information.py . --mode full
    python3 validation/scripts/render_laplace_information.py . --mode full

# Sparse-library proposals for empirical effect functions (issue #227, research), the every-commit
# slice: the proposal engine on analytic functions against the study's own oracle, propose-then-refit
# on two small simulated populations, the bioavailability target with its refused circular request,
# a time-varying driver, and the committed example documents the schemas are checked against; writes
# validation/sindy_effect_functions/README.smoke.md. `just sindy-effect-study` is the full tier.
sindy-effect-smoke:
    python3 validation/scripts/sindy_effect_evidence.py . --mode smoke
    python3 validation/scripts/sindy_effect_evidence.py . --mode smoke --only fixtures
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_sindy_effect.py . --mode smoke
    python3 validation/scripts/render_sindy_effect.py . --mode smoke
    python3 validation/scripts/verify_sindy_effect.py . --mode smoke

# Issue #227, the full tier (on demand; run it with `just on-demand sindy-effect-study`): every
# fixture and cell of validation/sindy_effect_functions/protocol.json, whose limits the renderer
# applies; writes the reports, figures and tables of validation/sindy_effect_functions/README.md.
sindy-effect-study:
    python3 validation/scripts/sindy_effect_evidence.py . --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_sindy_effect.py . --mode full
    python3 validation/scripts/render_sindy_effect.py . --mode full
    python3 validation/scripts/verify_sindy_effect.py . --mode full

# Issue #377 (research), the smoke tier: the sparse-library effect search on a PostRe draw bank
# (`mantra postre library`) beside issue #227's teacher route and exact refits, on the base and null
# population cells and one many-covariate scenario; writes validation/library_on_bank/README.smoke.md.
library-on-bank-smoke:
    python3 validation/scripts/library_on_bank.py . --mode smoke
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_library_on_bank.py . --mode smoke
    python3 validation/scripts/render_library_on_bank.py . --mode smoke

# Issue #207 (research), the every-commit slice of the aggregate-integration study: one accuracy
# cell, the hierarchy, window and thread checks and one small estimation replicate against numpy
# references; writes validation/aggregate_integration/README.smoke.md.
aggregate-integration-smoke:
    python3 validation/scripts/aggregate_integration.py . --mode smoke
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_aggregate_integration.py . --mode smoke
    python3 validation/scripts/render_aggregate_integration.py . --mode smoke

# Issue #207, the development pilot the protocol was frozen from (on demand): the full cells on
# the development seed, written to validation/aggregate_integration/reports/pilot.json.
aggregate-integration-pilot:
    cargo build --release -p mantra-cli
    python3 validation/scripts/aggregate_integration.py . --mode full --stage pilot

# Issue #207, the held-out run under the frozen protocol (on demand; run it with
# `just on-demand aggregate-integration-study`): the gate table and tables of
# validation/aggregate_integration/README.md.
aggregate-integration-study:
    cargo build --release -p mantra-cli
    python3 validation/scripts/aggregate_integration.py . --mode full --stage heldout
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_aggregate_integration.py . --mode full
    python3 validation/scripts/render_aggregate_integration.py . --mode full

# Issue #207, the multinma comparator of the integration alone (on demand; needs R with multinma,
# and fails by name without it; run it with `just on-demand aggregate-integration-multinma`):
# multinma's integration points pushed through the fixture's mean beside `mantra aggregate moments`
# and the numpy reference. No Stan program runs.
aggregate-integration-multinma:
    cargo build --release -p mantra-cli
    python3 validation/scripts/aggregate_integration_multinma.py .
    python3 validation/scripts/render_aggregate_integration.py . --mode full

# Issue #238, the smoke tier: every part of the model-discrimination study at a handful of
# replicates (the fixtures rewritten first); writes validation/model_discrimination/README.smoke.md.
model-discrimination-smoke:
    python3 validation/scripts/model_discrimination_fixtures.py
    python3 validation/scripts/model_discrimination_study.py . --mode smoke
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_model_discrimination.py . --mode smoke
    python3 validation/scripts/render_model_discrimination.py . --mode smoke

# Issue #238, the full tier (on demand; run it with `just on-demand model-discrimination-study`):
# the frozen validation/model_discrimination/protocol.json, resumable from the checkpoints under
# target/model_discrimination/full/. Writes the report, figures and tables of
# validation/model_discrimination/README.md.
model-discrimination-study:
    cargo build --release -p mantra-cli
    python3 validation/scripts/model_discrimination_study.py . --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_model_discrimination.py . --mode full
    python3 validation/scripts/render_model_discrimination.py . --mode full

# Issue #377, the full tier (on demand; run it with `just on-demand library-on-bank-study`): the
# cells of validation/library_on_bank/protocol.json, the teacher route read from issue #227's
# recorded report; the runner refuses unless the protocol is frozen. Writes the report, figures and
# tables of validation/library_on_bank/README.md.
library-on-bank-study:
    cargo build --release -p mantra-cli
    python3 validation/scripts/library_on_bank.py . --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_library_on_bank.py . --mode full
    python3 validation/scripts/render_library_on_bank.py . --mode full

# Issue #378 (research, on demand): the complexity rule that also reads design points against the
# rule that reads the subjects' rows alone, on issue #227's simulated populations and its propofol
# example (fetched), every fit counted by stage; writes
# validation/sindy_effect_functions/DESIGN_RULE.md.
sindy-effect-design-rule:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/sindy_effect_design_rule.py . --mode full

# Issue #227, the optional dynamic feasibility note (on demand; no production claim): weak-form and
# implicit identification of a Michaelis-Menten right-hand side from sampled profiles, by NumPy
# alone; writes validation/sindy_effect_functions/dynamic_note.md. About a minute.
sindy-effect-dynamic-note:
    python3 validation/scripts/sindy_effect_dynamic_note.py .

# Issue #227, a comparator (on demand): the symbolic regression network of Wahlquist et al. (2024),
# re-implemented in NumPy on the study's `realistic` cell and refitted beside its entries; writes
# validation/sindy_effect_functions/reports/srnet.json. A re-implementation, never their code.
sindy-effect-srnet MODE="full":
    python3 validation/scripts/sindy_effect_srnet.py . --mode {{MODE}}
    python3 validation/scripts/render_sindy_effect.py . --mode full

# Issue #227, a comparator (on demand): PySINDy's thresholded least squares on the analytic
# fixtures, support by support along the engine's path. PySINDy lives in the optional `comparators`
# dependency group and is never an oracle; writes reports/pysindy.json.
sindy-effect-pysindy:
    uv run --group comparators python3 validation/scripts/sindy_effect_pysindy.py .
    python3 validation/scripts/render_sindy_effect.py . --mode full

# Issue #227, a bounded example on the published propofol data of Eleveld et al. as redistributed by
# Wahlquist et al. (on demand; the file is fetched at a pinned commit and digest into target/, never
# committed): a spline teacher on clearance against weight and age in a three-compartment model,
# proposed, lowered and refitted beside the paper's Eq. 10 form. One slot; no reproduction claim.
sindy-effect-propofol MODE="full":
    python3 validation/scripts/sindy_effect_propofol.py . --mode {{MODE}}
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_sindy_effect.py . --mode full
    python3 validation/scripts/render_sindy_effect.py . --mode full

# Issue #318, the many-covariate stage, smoke tier (every commit): one small scenario, one replicate;
# effect sizes by the full model and FREM, on the bank and refitted, and the selection methods on
# the bank, and (issue #365) the conventional COSSAC, SAMBA and covSAMBA on exact fits under both
# estimators; validation/postre/many/README.smoke.md. `just postre-many` is the full tier. About 20 s.
postre-many-smoke:
    python3 validation/scripts/postre_many_covariates.py . --mode smoke
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_postre_many.py . --mode smoke
    python3 validation/scripts/render_postre_many.py . --mode smoke

# Issue #318, the many-covariate stage, full tier (on demand): three scenarios, twenty replicates;
# writes validation/postre/many/reports/many.json and the tables of validation/postre/many/README.md.
# `--reuse REPORT --run METHOD ...` on the script carries a recorded run's rows over (each replicate's base
# fit and events digest checked to the bit) and runs only the named methods.
postre-many:
    python3 validation/scripts/postre_many_covariates.py . --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_postre_many.py . --mode full
    python3 validation/scripts/render_postre_many.py . --mode full

# Issue #365 (on demand): the conventional COSSAC, SAMBA and covSAMBA on Laplace refits added to the
# recorded many-covariate run: every replicate is simulated and its base model fitted again, checked
# against the recorded row to the bit, and only these methods are run.
postre-many-conventional:
    python3 validation/scripts/postre_many_covariates.py . --mode full \
        --reuse validation/postre/many/reports/many.json --run cossac samba covsamba
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_postre_many.py . --mode full
    python3 validation/scripts/render_postre_many.py . --mode full

# Issue #318, Stage 8 (on demand): PMX-CovEval's fixed-parameter commutability. Fetches the pinned upstream
# checkout into .cache/pmx_coveval (PMX_COVEVAL_SOURCE names a local mirror), checks the committed
# transforms against the generator, and predicts five scenarios at upstream's true individual parameters by
# MANTRA and by an independent SciPy oracle; validation/pmx_coveval/README.md. About 1.5 minutes.
pmx-coveval-commutability:
    python3 validation/scripts/fetch_pmx_coveval.py .
    python3 validation/scripts/pmx_coveval_port.py .
    python3 validation/scripts/pmx_coveval_commutability.py .
    python3 validation/scripts/render_pmx_coveval.py .

# Issue #318, Stage 9 (on demand, many hours, dominated by the direct SCM on the pooled scenarios): the
# stratified PMX-CovEval run (docs/postre.md section 11). Eleven scenarios through the draw bank's recycled
# stepwise and LASSO (section 5b; the primary comparison is recycled stepwise against the direct SCM on the
# same dictionary and thresholds), its AALASSO, SCM+, COSSAC-like, SAMBA-like and projpred arms, EBE
# regression, the score screen and (issue #365) the conventional COSSAC, SAMBA and covSAMBA on Laplace refits, scored beside upstream's withdrawn COSSAC and covSAMBA results, with one
# refit per selected set for the benchmark's other statistics. The marginal bank's projection arm is not
# run (`--arms` empty): on these scenarios its reference predicted worse than the base model (#318,
# 2026-11-29). About 8 hours. The direct SCM, about 90%
# of the cost, is reused from the run at 6e91ea8e (`--reuse-scm`; nothing it reads has changed since, and
# each scenario's base fit is checked to the bit); `--scm` in its place refits it (about 13 hours).
# `--reuse REPORT --run ARM ...` carries every recorded method over instead (base fit checked to the bit)
# and runs only the named draw arms, for a method added later.
# Writes validation/pmx_coveval/reports/stratified.json; needs a current release binary.
pmx-coveval-stratified:
    python3 validation/scripts/fetch_pmx_coveval.py .
    python3 validation/scripts/pmx_coveval_run.py . --reuse-scm validation/pmx_coveval/reports/stratified_6e91ea8e.json \
        --draws --conventional --arms --report stratified --scenarios \
        strm_2_statm_2_covm_2_clint_phase1_covs_unchanged \
        strm_2_statm_2_covm_3_clint_phase1_covs_unchanged \
        strm_2_statm_2_covm_4_clint_phase1_covs_unchanged \
        strm_2_statm_2_covm_1_clint_pooled_covs_unchanged \
        strm_2_statm_2_covm_3_clint_pooled_covs_unchanged \
        strm_1_statm_2_covm_3_clint_pooled_covs_unchanged \
        strm_2_statm_2_covm_6_clint_pooled_covs_unchanged \
        strm_2_statm_2_covm_12_clint_pooled_covs_unchanged \
        strm_2_statm_2_covm_15_clint_pooled_covs_unchanged \
        strm_2_statm_2_covm_24_clint_pooled_covs_unchanged \
        strm_2_statm_2_covm_28_clint_pooled_covs_unchanged

# Issue #365 (on demand): the conventional COSSAC, SAMBA and covSAMBA on `LaplaceContinuous` refits
# (`mantra search-covariates`) added to the recorded stratified run. Every other method's row is carried
# over from validation/pmx_coveval/reports/stratified.json as it stands (each scenario's base fit checked
# to the bit), only these three are run, and the report names what was run here. The SAEM arms are not run
# (about an hour per method on a phase-1 scenario; `--run cossac_saem ...` on the script runs one).
pmx-coveval-conventional:
    python3 validation/scripts/fetch_pmx_coveval.py .
    python3 validation/scripts/pmx_coveval_run.py . --reuse validation/pmx_coveval/reports/stratified.json \
        --run cossac samba covsamba --arms --report stratified --scenarios \
        strm_2_statm_2_covm_2_clint_phase1_covs_unchanged \
        strm_2_statm_2_covm_3_clint_phase1_covs_unchanged \
        strm_2_statm_2_covm_4_clint_phase1_covs_unchanged \
        strm_2_statm_2_covm_1_clint_pooled_covs_unchanged \
        strm_2_statm_2_covm_3_clint_pooled_covs_unchanged \
        strm_1_statm_2_covm_3_clint_pooled_covs_unchanged \
        strm_2_statm_2_covm_6_clint_pooled_covs_unchanged \
        strm_2_statm_2_covm_12_clint_pooled_covs_unchanged \
        strm_2_statm_2_covm_15_clint_pooled_covs_unchanged \
        strm_2_statm_2_covm_24_clint_pooled_covs_unchanged \
        strm_2_statm_2_covm_28_clint_pooled_covs_unchanged
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/render_pmx_coveval.py .

# Issue #195: hypothesis-specific critical values from score and likelihood geometry, the full tier
# (on demand, about fifteen minutes): the weighted chi-square law against Imhof's integral, an exact
# linear-Gaussian fixture, the size study over subjects x sampling x variance (500 replicates per cell,
# null and alternative fits per replicate), the boundary survey; `validation/critical_values/README.md`.
# Run it on a clean tree (`just on-demand critical-values`) and commit the reports.
critical-values:
    cargo build --release -p mantra-cli
    cargo build -q --release -p mantra-information --example critical_values_oracle
    python3 validation/scripts/critical_values_oracle.py . --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/critical_values_evidence.py . --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_critical_values.py . --mode full
    python3 validation/scripts/render_critical_values.py . --mode full
    python3 validation/scripts/verify_critical_values.py . --mode full

# Issue #281: causal exposure-response curves by the parametric g-formula against interventional truth
# from an independent data-generating process (Braniff 2026's two scenarios, 250 replicates each, the
# paper's eight comparators, an independent g-formula, two wrong implementations and the extra
# fixtures); writes validation/causal_er/README.md. About 15 minutes.
causal-er:
    cargo build --release -p mantra-cli
    python3 validation/scripts/causal_er_evidence.py . --mode full
    python3 validation/scripts/causal_er_summary.py . --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_causal_er.py . --mode full
    python3 validation/scripts/render_causal_er.py . --mode full
    python3 validation/scripts/verify_causal_er.py . --mode full

# Issue #281's information-geometric gates 1-3 (nuisance-fit metric, intervention pullback metric,
# overlap operator) with their declared promotion rules; writes reports/gates.json. About 20 minutes.
causal-er-gates:
    cargo build --release -p mantra-cli
    python3 validation/scripts/causal_er_gates.py . --mode full

# Issue #281's gate 4, coverage of the two-step intervals (refit bootstrap, fixed-imputation bootstrap,
# delta/sandwich) over three fixtures; the pilot, standard and extended budgets, about 25 minutes,
# 1.5 hours and 4 hours or more. Each writes reports/coverage_<arm>.json.
causal-er-coverage-pilot:
    cargo build --release -p mantra-cli
    python3 validation/scripts/causal_er_coverage.py . --arm pilot

causal-er-coverage-standard:
    cargo build --release -p mantra-cli
    python3 validation/scripts/causal_er_coverage.py . --arm standard

causal-er-coverage-extended:
    cargo build --release -p mantra-cli
    python3 validation/scripts/causal_er_coverage.py . --arm extended

# Issue #281: MANTRA's g-formula against the R package gfoRmula on the same person-interval rows, 20
# trials per scenario; needs R with gfoRmula, nlme and data.table. Writes reports/gformula_comparison.json.
causal-er-gformula:
    cargo build --release -p mantra-cli
    python3 validation/scripts/causal_er_gformula_r.py .

# Issue #338: the follow-ups of the causal exposure-response study (dynamic regimes, a competing event,
# informative censoring with its tipping point, the doubly robust estimators and the continuous-time joint
# route) against interventional truth, each with its independent oracle and a wrong implementation; writes
# validation/causal_er/followups/README.md. About an hour.
causal-er-followups:
    cargo build --release -p mantra-cli
    python3 validation/scripts/causal_er_followups_evidence.py . --mode full
    python3 validation/scripts/causal_er_followups_summary.py . --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_causal_er_followups.py . --mode full
    python3 validation/scripts/render_causal_er_followups.py . --mode full
    python3 validation/scripts/verify_causal_er_followups.py . --mode full

# Issue #338, the reduced run: two replicates per arm and one per joint design; writes only the smoke-marked
# files and validation/causal_er/followups/README.smoke.md. A few minutes; needs the release binary.
causal-er-followups-smoke:
    python3 validation/scripts/release.py build -p mantra-cli
    python3 validation/scripts/causal_er_followups_evidence.py . --mode smoke
    python3 validation/scripts/causal_er_followups_summary.py . --mode smoke
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_causal_er_followups.py . --mode smoke
    python3 validation/scripts/render_causal_er_followups.py . --mode smoke
    python3 validation/scripts/verify_causal_er_followups.py . --mode smoke

# Issue #338: MANTRA's LongitudinalTmle and LongitudinalAipw against the R package lmtp (lmtp_tmle and
# lmtp_sdr, SL.glm learners) on the same person-interval rows under the same shift, 20 trials; needs R with
# lmtp, SuperLearner, origami and nnls. Writes followups/reports/lmtp_comparison.json.
causal-er-lmtp:
    cargo build --release -p mantra-cli
    python3 validation/scripts/causal_er_lmtp_r.py .

# Issue #338: coverage of the doubly robust estimators' influence-curve and bootstrap intervals; the pilot
# and standard budgets, about 25 minutes and 1.5 hours. Writes followups/reports/coverage_<arm>.json.
causal-er-followups-coverage-pilot:
    cargo build --release -p mantra-cli
    python3 validation/scripts/causal_er_followups_coverage.py . --arm pilot

causal-er-followups-coverage-standard:
    cargo build --release -p mantra-cli
    python3 validation/scripts/causal_er_followups_coverage.py . --arm standard

# Issue #281, the every-commit slice: three replicates per scenario and one per extra fixture; writes
# only the smoke-marked files and validation/causal_er/README.smoke.md. About 15 s.
# MIE bioequivalence (issue #237), the every-commit slice: the crossover analogue's fit, its geometric and
# a short SIR uncertainty, `mantra mie-be` under each target against a NumPy closed form, the adversarial
# table and the design evaluator's thread invariance and resume. About a minute; needs the release binary.
mie-be-smoke:
    python3 validation/scripts/release.py build -p mantra-cli
    python3 validation/scripts/mie_bioequivalence_evidence.py . --mode smoke
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_mie_bioequivalence.py . --mode smoke
    python3 validation/scripts/render_mie_bioequivalence.py . --mode smoke
    python3 validation/scripts/verify_mie_bioequivalence.py . --mode smoke

# MIE bioequivalence, the full tier (issue #237): the analysis with 1000 draws and the paper's SIR schedule,
# rendered with every calibration arm that has run (`just mie-be-calibration-<arm>`, each long, run first).
mie-be-calibration:
    cargo build --release -p mantra-cli
    python3 validation/scripts/mie_bioequivalence_evidence.py . --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_mie_bioequivalence.py . --mode full
    python3 validation/scripts/render_mie_bioequivalence.py . --mode full
    python3 validation/scripts/verify_mie_bioequivalence.py . --mode full

# The repeated-study calibration of one arm (issue #237): the paper's four designs x two variabilities x
# three true GMRs, 500 studies a cell, resumable from its checkpoint under target/. Hours to days: ask first.
mie-be-calibration-geometric:
    cargo build --release -p mantra-cli
    python3 validation/scripts/mie_bioequivalence_calibration.py . --arm geometric

mie-be-calibration-sir:
    cargo build --release -p mantra-cli
    python3 validation/scripts/mie_bioequivalence_calibration.py . --arm sir

mie-be-calibration-population:
    cargo build --release -p mantra-cli
    python3 validation/scripts/mie_bioequivalence_calibration.py . --arm population

# The reduced runs (issue #237): one arm on n24_rich and n40_very_sparse at 100 studies a cell, written
# under `calibration_<arm>_reduced` names. Every method end to end (measured: population 2.0 h, SIR 5.9 h);
# not a calibration, and README.md shows one only until its arm's full grid has run.
mie-be-calibration-sir-reduced:
    cargo build --release -p mantra-cli
    python3 validation/scripts/mie_bioequivalence_calibration.py . --arm sir --reduced

mie-be-calibration-population-reduced:
    cargo build --release -p mantra-cli
    python3 validation/scripts/mie_bioequivalence_calibration.py . --arm population --reduced

# MIE against an established NCA comparator (issue #237): the same simulated studies (three designs x
# three truths, 100 studies a cell) by MIE and by PKNCA + nlme average bioequivalence. Needs Rscript with
# PKNCA and nlme; about half an hour. `just mie-be-calibration` renders it into README.md.
mie-be-nca:
    cargo build --release -p mantra-cli
    python3 validation/scripts/mie_bioequivalence_nca.py .

causal-er-smoke:
    python3 validation/scripts/release.py build -p mantra-cli
    python3 validation/scripts/causal_er_evidence.py . --mode smoke
    python3 validation/scripts/causal_er_summary.py . --mode smoke
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_causal_er.py . --mode smoke
    python3 validation/scripts/render_causal_er.py . --mode smoke
    python3 validation/scripts/verify_causal_er.py . --mode smoke

# Issue #195, the every-commit slice: the oracle's smaller tier and four replicates of one cell; writes
# only the smoke-marked files and validation/critical_values/README.smoke.md. About 40 s.
critical-values-smoke:
    python3 validation/scripts/release.py build -p mantra-information --example critical_values_oracle
    python3 validation/scripts/critical_values_oracle.py . --mode smoke
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/critical_values_evidence.py . --mode smoke
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_critical_values.py . --mode smoke
    python3 validation/scripts/render_critical_values.py . --mode smoke
    python3 validation/scripts/verify_critical_values.py . --mode smoke

# Simulation-estimation of population designs (issue #49), the every-commit slice: three
# scenarios, 6 replicates per design; writes validation/design_simest/README.smoke.md. The full
# study is `just design-simest` (on demand). About 20 s.
design-simest-smoke:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/design_simest_evidence.py . --mode smoke
    python3 validation/scripts/render_design_simest.py . --mode smoke

# Identifiability design screen (issue #61): `mantra identifiability` on oral/amount-readout/flip-flop
# fixtures and the #46 parent/metabolite cohort (pre-fit and post-fit) against an independent
# complex-step/SVD oracle, the bounded alternative-solution probe, a seeded point audit and the Monte
# Carlo path; regenerates validation/identifiability_design/README.md. About 20 s with the release build.
identifiability-design:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/identifiability_design_evidence.py .

# Parameter-space surface exploration (issue #65, stages 1-5): `mantra explore` slice vs nuisance profile
# of log CL on the simple population fixture, cross-checked against the #199 held-parameter fit, and
# scrambled-Sobol' convergence vs MC/LHS/SciPy, Sobol'-index calibration, gradient activity and the Fisher-radial audit; regenerates validation/explore/README.md, space_filling.md, sensitivity.md radial.md, projections.md, confounded.md, failures.md, two_axis.md, profile_oracle.md, evaluands.md, followups.md and local_sensitivity.md (parametric sensitivity curves and metric bars; eFAST comparator row in sensitivity.md). Under a minute; needs the release binary.
explore:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/explore_evidence.py .
    python3 validation/scripts/release.py build -p mantra-explore --example sobol_points
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/explore_space_filling.py .
    python3 validation/scripts/release.py build -p mantra-explore --example sensitivity_calibration
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/explore_sensitivity.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/explore_radial.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/explore_projections.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/explore_confounded.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/explore_failures.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/explore_2d.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/explore_oracle.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/explore_evaluands.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/explore_followups.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/explore_sensitivity_curves.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/explore_structured.py .

# Issue #252 follow-up: `mantra explore` on the adaptive Gauss-Hermite surface (slice, gradient_activity and the
# Fisher-radial observed Hessian) against the true marginal integral by unwindowed Simpson; regenerates
# validation/explore/agq.md and its figure. On demand (about a minute), kept out of `just explore`.
explore-agq:
    cargo run -q --release -p mantra-explore --example agq_surface_evidence -- validation/explore/reports/agq_surface_evidence.json
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/explore_agq.py .

# Issue #65 item 11: simulation linking profile/radial diagnostics to interval coverage (K = 30 replicates x two
# subject counts, fit + profile + radial audit each, ~4 min). On demand rather than in `just explore`/`just
# validation`, which stay quick; regenerates validation/explore/coverage.md and its figure.
explore-coverage:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/explore_coverage.py .

# Geometry-aware decision optimization (issue #66, stage 4): `mantra design` optimize/scan against a
# closed form, an independent Nelder-Mead search, a closed-form constraint cap and a scan; regenerates
# validation/decision_optimize/README.md. A few seconds; needs the release binary.
decision-optimize:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/decision_optimize_evidence.py .

# Fresh-draw verification of an optimized decision (issue #66): the selected dose re-evaluated and
# re-optimized on independent variability-draw seeds, against Gauss-Hermite / Monte Carlo references;
# regenerates validation/decision_fresh_draws/README.md. Seconds; needs the release binary.
decision-fresh-draws:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/decision_fresh_draws_evidence.py .

# Uncertainty-aware decisions (issue #66, stage 5): parameter-draw / scenario aggregation and
# draw-and-reoptimize through `mantra design` against closed forms; regenerates
# validation/decision_uncertainty/README.md. A few seconds; needs the release binary.
decision-uncertainty:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/decision_uncertainty_evidence.py .

# Multi-objective and mixed decisions (issue #66, stage 6): Pareto front, continuous lexicographic
# search, discrete x continuous branches and fitted thresholds through `mantra design` against
# brute-force / closed-form references; regenerates validation/decision_multiobjective/README.md.
decision-multiobjective:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/decision_multiobjective_evidence.py .

# Pediatric accurate-dose-selection workflow (issue #66, stage 2), smoke tier: virtual population, per-group
# dose selection with `mantra design`, simulated-trial re-estimation with `mantra fit`, re-selection, the
# 60-140 % accuracy rule, an independent closed-form/Monte Carlo reference, and the README. Needs the release binary.
pediatric-ads:
    python3 validation/scripts/pediatric_ads_workflow.py . --tier smoke
    python3 validation/scripts/pediatric_ads_oracle.py . --tier smoke
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_pediatric_ads.py . --tier smoke

# On demand (not part of `just validation`): the paper-scale run, 30,000 virtual children and 500 trials.
pediatric-ads-full:
    python3 validation/scripts/pediatric_ads_workflow.py . --tier full --workers 8
    python3 validation/scripts/pediatric_ads_oracle.py . --tier full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_pediatric_ads.py . --tier full

# On demand (not part of `just validation`, ~45 s): issue #233 reproducer, combined additive+proportional error on
# the smoke trials across four optimizers, plus the eta-Hessian fold evidence. Then re-run `pediatric-ads`'s plot step.
pediatric-ads-combined-error:
    python3 validation/scripts/pediatric_ads_combined_error.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_pediatric_ads.py . --tier smoke

# Issue #174: the every-commit evidence, its studies run as parallel lanes of dependent commands
# (`validation/lanes.json`, from a serial audit of `validation-serial`; `validation/scripts/run_validation.py`),
# then the gate. `--serial` runs the recipe in its own order. Logs: target/validation-logs/.
validation *args:
    python3 validation/scripts/run_validation.py . {{args}}

# Regenerates the every-commit evidence and holds it to the committed copy (issue #174): the first and
# last lines are `compare_validation_reports.py --begin` and `--gate`. The gate puts back every file
# that differs only in a timing or machine field, and fails, listing the leaves, on anything else;
# a study with anything moved in substance is kept whole (issue #321). So a clean run leaves the tree as it found it, and a failing one names what the engine now
# computes differently from the committed evidence; commit that change or fix its cause. Do not edit
# `validation/` while it runs (a file written during the run is read as the run's). Measured at
# 95.6 min with a cold build of every example (41.6 min of it) and about 54 min of studies, on the
# 14-core development machine; issue #174 tracks bringing that under the budget.
validation-serial:
    python3 validation/scripts/evidence_age.py . --begin-validation
    python3 validation/scripts/compare_validation_reports.py . --begin
    python3 validation/scripts/build_validation_examples.py .
    # Reports read by recipes and scripts throughout this recipe (the derived-metric, decision,
    # SIR and simulation layers): written first, so a report-schema change cannot trip a reader
    # that runs before its producer.
    python3 validation/geometric_uncertainty/generate_fixture.py .
    ./target/release/mantra fit validation/geometric_uncertainty/fixtures/positive_initial.model.json validation/geometric_uncertainty/fixtures/population.events.json --optimizer rtr --max-iterations 100 --output validation/geometric_uncertainty/reports/positive_fit.json
    ./target/release/mantra fit validation/geometric_uncertainty/fixtures/mixed_domain_initial.model.json validation/geometric_uncertainty/fixtures/population.events.json --optimizer rtr --max-iterations 100 --output validation/geometric_uncertainty/reports/mixed_domain_fit.json
    ./target/release/mantra uncertainty validation/geometric_uncertainty/fixtures/positive_initial.model.json validation/geometric_uncertainty/fixtures/population.events.json --fit-result validation/geometric_uncertainty/reports/positive_fit.json --request validation/simulation/fixtures/parameter_uncertainty.uncertainty-request.json --output validation/simulation/reports/parameter_uncertainty_source.json
    ./target/release/mantra simulate validation/geometric_uncertainty/fixtures/positive_initial.model.json fixtures/one_compartment_oral.events.json --replicates 20 --seed 20260901 --parameter-uncertainty-report validation/simulation/reports/parameter_uncertainty_source.json --output validation/simulation/reports/oral_simulation_parameter_uncertainty.json
    python3 validation/scripts/generate_simple_population.py .
    ./target/release/mantra bind-data fixtures/one_compartment_oral.csv --binding fixtures/one_compartment_oral.binding.json --output fixtures/one_compartment_oral.events.json --report-output validation/events/oral.binding-report.json
    ./target/release/mantra simulate fixtures/one_compartment_oral.model.json fixtures/one_compartment_oral.events.json --output validation/basic/reports/oral_predictions.json
    ./target/release/mantra evaluate-population fixtures/one_compartment_oral.model.json fixtures/one_compartment_oral.events.json --output validation/basic/reports/oral_laplace_objective.json
    ./target/release/mantra information fixtures/one_compartment_oral.model.json fixtures/one_compartment_oral.events.json --output validation/basic/reports/oral_expected_information.json
    ./target/release/examples/derivative_step_size_grid
    ./target/release/examples/ode_independent_oracle_validation
    ./target/release/examples/ode_second_order_independent_oracle_validation
    ./target/release/examples/ode_higher_order_independent_oracle_validation
    ./target/release/examples/ode_nonlinear_independent_oracle_validation
    ./target/release/examples/ode_nonlinear_second_order_independent_oracle_validation
    ./target/release/examples/mammillary_independent_oracle_validation
    ./target/release/examples/mammillary_second_order_independent_oracle_validation
    ./target/release/examples/mammillary_higher_order_independent_oracle_validation --mode smoke --output validation/mammillary/reports/mammillary_four_compartment_extravascular_higher_order_smoke.json
    # Issue #92: the matrix-exponential backend of mammillary_linear. The tests write the tables
    # they assert on; the CLI runs the four-peripheral fixture; the script asserts the README's
    # claims, renders its tables (the cost sweep from its on-demand report) and draws the figure.
    MANTRA_MAMMILLARY_BACKEND_TABLE_DIR=$PWD/validation/mammillary/reports/matrix_exponential_backend python3 validation/scripts/release.py test -p mantra-engine --test mammillary_matrix_exponential_backend
    MANTRA_MAMMILLARY_BACKEND_TABLE_DIR=$PWD/validation/mammillary/reports/matrix_exponential_backend python3 validation/scripts/release.py test -p mantra-engine --lib -- mammillary_exponential::tests
    ./target/release/mantra inspect-model fixtures/mammillary_five_compartment.model.json --output validation/mammillary/reports/five_compartment_inspect.json
    ./target/release/mantra fit fixtures/mammillary_five_compartment.model.json fixtures/mammillary_five_compartment.events.json --max-iterations 100 --output validation/mammillary/reports/five_compartment_fit.json
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/mammillary_matrix_exponential_evidence.py .
    # Issue #171: complex administration (a transit share and a released-depot share of one dose)
    # against two independent oracles, then recovered by `rtr` from a SciPy-simulated population
    # beside two misspecified controls; the script asserts the README's claims and renders it.
    ./target/release/examples/mammillary_complex_independent_oracle_validation
    python3 validation/scripts/generate_mammillary_complex_population.py .
    ./target/release/mantra fit validation/mammillary/fixtures/complex_recovery_start.model.json validation/mammillary/fixtures/complex_population.events.json --max-iterations 300 --output validation/mammillary/reports/complex_recovery_fit.json
    ./target/release/mantra fit validation/mammillary/fixtures/complex_control_no_transit.model.json validation/mammillary/fixtures/complex_population.events.json --max-iterations 300 --output validation/mammillary/reports/complex_control_no_transit_fit.json
    ./target/release/mantra fit validation/mammillary/fixtures/complex_control_no_release.model.json validation/mammillary/fixtures/complex_population.events.json --max-iterations 300 --output validation/mammillary/reports/complex_control_no_release_fit.json
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/mammillary_complex_evidence.py .
    # Issue #139: which checked-in generic_ode packages compilation proves affine in their state,
    # and why each of the rest is not; the README's survey tables and figure are rendered from it.
    MANTRA_GENERIC_ODE_AFFINE_TABLE_DIR=$PWD/validation/generic_ode_affine/reports/backend python3 validation/scripts/release.py test -p mantra-engine --test generic_ode_exponential_backend
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/generic_ode_affine_evidence.py .
    ./target/release/mantra simulate fixtures/one_compartment_iv_initial_state.model.json fixtures/one_compartment_iv_initial_state.events.json --output validation/initial_state/reports/iv_initial_state_predictions.json
    ./target/release/examples/initial_state_occasion_baseline_evidence
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/verify_initial_state_occasion_baseline.py .
    MANTRA_INITIAL_STATE_TABLE_DIR=$PWD/validation/initial_state/reports python3 validation/scripts/release.py test -p mantra-engine --test initial_state_error_table
    python3 validation/scripts/verify_initial_state_error_tables.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_initial_state.py .
    python3 validation/scripts/generate_initial_state_population.py .
    ./target/release/mantra fit validation/initial_state/fixtures/initial_state_initial.model.json validation/initial_state/fixtures/initial_state_population.events.json --max-iterations 100 --output validation/initial_state/reports/population_fit.json
    ./target/release/mantra uncertainty validation/initial_state/fixtures/initial_state_initial.model.json validation/initial_state/fixtures/initial_state_population.events.json --fit-result validation/initial_state/reports/population_fit.json --output validation/initial_state/reports/population_uncertainty.json
    ./target/release/mantra fit validation/initial_state/fixtures/initial_state_initial.model.json validation/initial_state/fixtures/initial_state_population_no_reset.events.json --max-iterations 100 --output validation/initial_state/reports/population_fit_no_reset.json
    python3 validation/scripts/verify_initial_state_fit_recovery.py .
    python3 validation/scripts/generate_multi_endpoint_population.py .
    ./target/release/mantra simulate validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.model.json validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.population.events.json --output validation/multi_endpoint/reports/simulation.json
    ./target/release/mantra evaluate-population validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.model.json validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.population.events.json --output validation/multi_endpoint/reports/laplace_objective.json
    ./target/release/mantra diagnostics validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.model.json validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.population.events.json --output validation/multi_endpoint/reports/diagnostics.json
    ./target/release/examples/multi_endpoint_evidence
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_multi_endpoint.py .
    ./target/release/examples/stopping_policy_evidence
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_stopping_policy.py .
    ./target/release/mantra geometry validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.model.json validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.population.events.json --output validation/multi_endpoint/reports/geometry.json
    ./target/release/mantra information validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.model.json validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.population.events.json --kind residual_expected_information_log_positive --output validation/multi_endpoint/reports/information_residual.json
    ./target/release/mantra fit validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint_initial.model.json validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.population.events.json --max-iterations 100 --output validation/multi_endpoint/reports/fit.json
    python3 validation/scripts/multi_endpoint_start_sweep.py .
    ./target/release/mantra uncertainty validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint_initial.model.json validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.population.events.json --fit-result validation/multi_endpoint/reports/fit.json --output validation/multi_endpoint/reports/uncertainty.json
    python3 validation/scripts/verify_multi_endpoint_stage2.py .
    ./target/release/mantra simulate validation/state_dependent_dosing/fixtures/iv_state_dependent_dose.model.json validation/state_dependent_dosing/fixtures/iv_state_dependent_dose.events.json --output validation/state_dependent_dosing/reports/predictions.json
    MANTRA_STATE_DEPENDENT_TABLE_DIR=$PWD/validation/state_dependent_dosing/reports python3 validation/scripts/release.py test -p mantra-engine --test state_dependent_dosing_kernels --test state_dependent_dosing_occasion --test state_dependent_dosing_absorption --test state_dependent_dosing_occasion_timing
    MANTRA_STATE_DEPENDENT_TABLE_DIR=$PWD/validation/state_dependent_dosing/reports python3 validation/scripts/release.py test -p mantra-fit --test state_reading_likelihood_recovery -- --ignored
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_state_dependent_dosing.py .
    ./target/release/mantra simulate fixtures/mammillary_k0ka.model.json fixtures/mammillary_k0ka.events.json --output validation/analytical/reports/k0ka_predictions.json
    ./target/release/mantra simulate fixtures/mammillary_k0ka_linked.model.json fixtures/mammillary_k0ka.events.json --output validation/analytical/reports/k0ka_linked_predictions.json
    ./target/release/mantra simulate fixtures/mammillary_k0ka.model.json fixtures/mammillary_k0ka_single.events.json --output validation/analytical/reports/k0ka_single_predictions.json
    ./target/release/mantra simulate fixtures/mammillary_k0ka_linked.model.json fixtures/mammillary_k0ka_single.events.json --output validation/analytical/reports/k0ka_star_single_predictions.json
    MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/verify_special_absorption_oracle.py .
    python3 validation/scripts/plot_mammillary_diagnostics.py .
    ./target/release/examples/michaelis_menten_independent_oracle_validation
    ./target/release/examples/michaelis_menten_second_order_independent_oracle_validation
    ./target/release/examples/zero_order_elimination_independent_oracle_validation
    ./target/release/examples/zero_order_elimination_second_order_independent_oracle_validation
    ./target/release/examples/transit_absorption_independent_oracle_validation
    ./target/release/examples/generic_ode_transit_independent_oracle_validation
    python3 validation/scripts/plot_transit_absorption_diagnostics.py .
    ./target/release/examples/matrix_exponential_validation
    ./target/release/examples/matrix_exponential_benchmark
    python3 validation/scripts/verify_matrix_exponential_oracle.py
    python3 validation/scripts/plot_matrix_exponential_diagnostics.py .
    ./target/release/examples/population_conditional_nll_closure_step_size_grid --mode smoke
    ./target/release/examples/population_laplace_nll_closure_step_size_grid --mode smoke
    python3 validation/scripts/plot_derivative_diagnostics.py .
    ./target/release/examples/bounded_variability_declared_evidence
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_bounded_variability_declared.py .
    ./target/release/examples/multi_route_acceptance_matrix
    ./target/release/examples/multi_route_recovery_evidence
    MANTRA_MULTI_ROUTE_TABLE_DIR=$PWD/validation/multi_route/reports python3 validation/scripts/release.py test -p mantra-identifiability --test design_ablations
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_multi_route.py .
    # Issue #34: model composition. The block-diagonal Omega smoke slice (a few seconds), its
    # claims, and the README rendered from the committed on-demand reports.
    ./target/release/examples/model_composition_omega_structure --mode smoke
    ./target/release/examples/model_composition_lowering_oracle
    python3 validation/scripts/model_composition_compose.py . --check
    ./target/release/examples/model_composition_flatten_oracle --mode smoke
    ./target/release/examples/model_composition_step_traces
    ./target/release/examples/model_composition_sequential_recovery --mode smoke
    # Issue #317: processed composition endpoints against scipy, the control, report agreement.
    ./target/release/examples/model_composition_processed_oracle
    python3 validation/scripts/model_composition_processed_oracle.py . --check
    python3 validation/scripts/verify_model_composition.py .
    python3 validation/derivatives/scripts/validate_omega_derivatives_external_oracle.py
    ./target/release/examples/ift_tensor_contraction_benchmark
    ./target/release/examples/higher_order_dual_scaling
    python3 validation/scripts/verify_higher_order_dual_scaling.py .
    ./target/release/examples/adjoint_laplace_benchmark --mode smoke > validation/adjoint_laplace/reports/analytical_benchmark_smoke.json
    python3 validation/scripts/plot_ift_contraction_optimization.py .
    ./target/release/examples/parameter_domain_step_size_grid
    python3 validation/scripts/plot_parameter_domain_diagnostics.py .
    ./target/release/examples/custom_likelihood_oracle_validation
    ./target/release/examples/custom_likelihood_step_size_grid
    ./target/release/examples/custom_likelihood_benchmark
    python3 validation/scripts/plot_custom_likelihood_diagnostics.py .
    python3 validation/scripts/generate_likelihood_library_grid.py .
    ./target/release/examples/likelihood_library_evidence --mode smoke
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_likelihood_library.py . --mode smoke
    ./target/release/examples/tte_evidence
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_tte.py .
    # Issue #387: a time_to_event endpoint whose hazard is driven by the trajectory.
    ./target/release/examples/tte_trajectory_evidence
    python3 validation/scripts/generate_mixed_likelihood_grid.py .
    python3 validation/scripts/generate_mixed_likelihood_fixtures.py .
    ./target/release/examples/mixed_likelihood_evidence
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_mixed_likelihoods.py .
    python3 validation/scripts/generate_observed_lag_grid.py .
    python3 validation/scripts/generate_observed_lag_fixtures.py .
    ./target/release/examples/observed_lag_evidence
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_observed_lag_likelihoods.py .
    ./target/release/examples/tbs_likelihood_evidence
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_tbs_likelihoods.py .
    ./target/release/examples/residual_model_evidence
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_residual_models.py .
    ./target/release/mantra simulate validation/tbs_likelihoods/fixtures/one_compartment_tbs_box_cox.model.json validation/tbs_likelihoods/fixtures/one_compartment_tbs_box_cox.events.json --output validation/tbs_likelihoods/reports/box_cox_predictions.json
    ./target/release/mantra evaluate-population validation/tbs_likelihoods/fixtures/one_compartment_tbs_box_cox.model.json validation/tbs_likelihoods/fixtures/one_compartment_tbs_box_cox.events.json --output validation/tbs_likelihoods/reports/box_cox_laplace_objective.json
    ./target/release/mantra simulate validation/mbma/fixtures/one_compartment_sample_size_scaled.model.json validation/mbma/fixtures/one_compartment_sample_size_scaled.events.json --output validation/mbma/reports/sample_size_scaled_predictions.json
    ./target/release/mantra evaluate-population validation/mbma/fixtures/one_compartment_sample_size_scaled.model.json validation/mbma/fixtures/one_compartment_sample_size_scaled.events.json --output validation/mbma/reports/sample_size_scaled_laplace_objective.json
    ./target/release/mantra simulate validation/mbma/fixtures/one_compartment_mbma_truncated_summary.model.json validation/mbma/fixtures/one_compartment_mbma_truncated_summary.events.json --output validation/mbma/reports/mbma_truncated_summary_predictions.json
    ./target/release/mantra evaluate-population validation/mbma/fixtures/one_compartment_mbma_truncated_summary.model.json validation/mbma/fixtures/one_compartment_mbma_truncated_summary.events.json --output validation/mbma/reports/mbma_truncated_summary_laplace_objective.json
    ./target/release/mantra diagnostics validation/mbma/fixtures/one_compartment_mbma_truncated_summary.model.json validation/mbma/fixtures/one_compartment_mbma_truncated_summary.events.json --output validation/mbma/reports/mbma_truncated_summary_diagnostics.json
    ./target/release/mantra simulate validation/mbma/fixtures/one_compartment_mbma_order_statistic_summary.model.json validation/mbma/fixtures/one_compartment_mbma_order_statistic_summary.events.json --output validation/mbma/reports/mbma_order_statistic_summary_predictions.json
    ./target/release/mantra evaluate-population validation/mbma/fixtures/one_compartment_mbma_order_statistic_summary.model.json validation/mbma/fixtures/one_compartment_mbma_order_statistic_summary.events.json --output validation/mbma/reports/mbma_order_statistic_summary_laplace_objective.json
    python3 validation/scripts/generate_mbma_clt_grid.py .
    just output-traces
    just units
    just optimizer-invariance-smoke
    just conditional-mode-resolution
    just uncertainty-failure
    python3 validation/scripts/render_uncertainty_failure.py . --mode full --check
    python3 validation/scripts/verify_uncertainty_failure.py . --mode full
    just saddle-reset
    python3 validation/scripts/render_saddle_reset.py . --mode full --check
    python3 validation/scripts/verify_saddle_reset.py . --mode full
    just global-start
    python3 validation/scripts/render_global_start.py . --mode full --check
    python3 validation/scripts/verify_global_start.py . --mode full
    just population-screening
    python3 validation/scripts/render_population_screening.py . --mode full --check
    python3 validation/scripts/verify_population_screening.py . --mode full
    just omega-conditioning
    just positive-definiteness
    just omega-sigma-leaves
    just linear-algebra
    just decision
    just decision-sensitivity
    just decision-optimize
    just design-sampling
    just design-information
    just first-order-gaussian
    just iterative-two-stage
    just importance-em
    just posterior-sampling-smoke
    just posterior-predictive
    just nonparametric
    just posterior-sbc-smoke
    just covariates-bayesian-smoke
    just saem
    just population-prior
    just population-prior-study-smoke
    just first-order-recovery-smoke
    just design-criteria
    just design-constraints
    just design-allocation
    just design-worlds
    just design-simest-smoke
    just covariate-score-screening-smoke
    just postre-smoke
    just sindy-effect-smoke
    # Issue #377: the sparse-library search on a draw bank, validation/library_on_bank/.
    just library-on-bank-smoke
    # Issue #207: aggregate contributions derived from an individual model, validation/aggregate_integration/.
    just aggregate-integration-smoke
    # Issue #238: calibrated two-model discrimination, validation/model_discrimination/.
    just model-discrimination-smoke
    # Issue #380: the covariate-analysis starter plotsets, validation/covariate_plotset/.
    just covariate-plotset
    # Issue #213: FREM association geometry and observed-data information, validation/frem_geometry/.
    just frem-geometry-smoke
    just postre-many-smoke
    just critical-values-smoke
    just causal-er-smoke
    just mie-be-smoke
    just identifiability-design
    just explore
    just decision-uncertainty
    just decision-fresh-draws
    just decision-multiobjective
    just pediatric-ads
    ./target/release/mantra simulate validation/custom_likelihood/fixtures/one_compartment_poisson.model.json validation/custom_likelihood/fixtures/one_compartment_poisson.events.json --output validation/custom_likelihood/reports/poisson_predictions.json
    ./target/release/mantra evaluate-population validation/custom_likelihood/fixtures/one_compartment_poisson.model.json validation/custom_likelihood/fixtures/one_compartment_poisson.events.json --output validation/custom_likelihood/reports/poisson_laplace_objective.json
    ./target/release/mantra information validation/custom_likelihood/fixtures/one_compartment_poisson.model.json validation/custom_likelihood/fixtures/one_compartment_poisson.events.json --output validation/custom_likelihood/reports/poisson_expected_information.json
    ./target/release/examples/manifold_validation
    python3 validation/scripts/information_metrics.py .
    ./target/release/examples/optimizer_ablation_benchmark --max-iterations 8 --output validation/optimizers/reports/optimizer_ablation_benchmark_smoke.json
    python3 validation/scripts/verify_optimizer_oracles.py .
    python3 validation/scripts/plot_optimizer_diagnostics.py . --mode smoke
    ./target/release/examples/optimizer_scaling_benchmark --tiers 1,2 --output validation/optimizer_scaling/reports/optimizer_scaling_benchmark_smoke.json
    python3 validation/scripts/verify_optimizer_scaling.py . --mode smoke
    python3 validation/scripts/plot_optimizer_scaling.py . --mode smoke
    ./target/release/examples/ode_fit_cost_comparison
    ./target/release/examples/generic_ode_dose_boundary_restart_cost
    ./target/release/mantra geometry fixtures/one_compartment_oral.model.json fixtures/one_compartment_oral.events.json --request validation/geometry/fixtures/oral.geometry-request.json --output validation/geometry/reports/oral_geometry_report.json
    ./target/release/mantra geometry fixtures/one_compartment_oral.model.json fixtures/one_compartment_oral.events.json --request validation/geometry/fixtures/oral.geometry-request.conditional-gauss-newton.json --output validation/geometry/reports/oral_geometry_report.conditional_gauss_newton.json
    ./target/release/mantra geometry fixtures/one_compartment_oral.model.json fixtures/one_compartment_oral.events.json --request validation/geometry/fixtures/oral.geometry-request.population-observed-hessian.json --output validation/geometry/reports/oral_geometry_report.population_observed_hessian.json
    ./target/release/mantra geometry fixtures/one_compartment_oral.model.json fixtures/one_compartment_oral.events.json --request validation/geometry/fixtures/oral.geometry-request.population-laplace-nll-observed-hessian.json --output validation/geometry/reports/oral_geometry_report.population_laplace_nll_observed_hessian.json
    ./target/release/mantra geometry fixtures/one_compartment_oral.model.json fixtures/one_compartment_oral.events.json --request validation/geometry/fixtures/oral.geometry-request.subject-score-outer-product.json --output validation/geometry/reports/oral_geometry_report.subject_score_outer_product.json
    ./target/release/mantra geometry fixtures/one_compartment_oral.model.json fixtures/one_compartment_oral.events.json --request validation/geometry/fixtures/oral.geometry-request.monte-carlo-expected-fim.json --output validation/geometry/reports/oral_geometry_report.monte_carlo_expected_fim.json
    ./target/release/mantra geometry fixtures/one_compartment_oral.model.json fixtures/one_compartment_oral.events.json --request validation/geometry/fixtures/oral.geometry-request.ebe-sensitivity.json --output validation/adjoint_laplace/reports/oral_ebe_sensitivity_geometry.json
    ./target/release/mantra geometry fixtures/one_compartment_oral.model.json fixtures/one_compartment_oral.events.json --request validation/curvature_geometry/fixtures/oral.curvature-request.json --output validation/curvature_geometry/reports/oral_curvature_report.json
    ./target/release/mantra geometry fixtures/one_compartment_michaelis_menten_multi_dose.model.json fixtures/one_compartment_michaelis_menten_multi_dose.events.json --request validation/curvature_geometry/fixtures/mm.curvature-request.json --output validation/curvature_geometry/reports/mm_curvature_report.json
    ./target/release/mantra geometry fixtures/one_compartment_oral.model.json fixtures/one_compartment_oral.events.json --request validation/curvature_geometry/fixtures/oral.curvature-request.monte-carlo.json --output validation/curvature_geometry/reports/oral_curvature_report.monte_carlo.json
    python3 validation/scripts/release.py run -p mantra-manifolds --example curvature_evidence > validation/curvature_geometry/reports/analytic_fixtures.json
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/curvature_geometry_evidence.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/weak_direction_probes_evidence.py .
    python3 validation/scripts/plot_adjoint_laplace.py . --mode smoke
    ./target/release/mantra fit validation/basic/fixtures/simple_initial.model.json validation/basic/fixtures/simple_population.events.json --max-iterations 100 --output validation/basic/reports/simple_population_fit.json
    ./target/release/mantra uncertainty validation/basic/fixtures/simple_initial.model.json validation/basic/fixtures/simple_population.events.json --fit-result validation/basic/reports/simple_population_fit.json --output validation/basic/reports/simple_parameter_uncertainty.json
    python3 validation/scripts/plot_simple_diagnostics.py .
    python3 validation/scripts/render_basic.py .
    ./target/release/examples/geometric_uncertainty_validation --mode smoke --output validation/geometric_uncertainty/reports/draws_smoke.json
    ./target/release/mantra uncertainty validation/geometric_uncertainty/fixtures/positive_initial.model.json validation/geometric_uncertainty/fixtures/population.events.json --fit-result validation/geometric_uncertainty/reports/positive_fit.json --request validation/geometric_uncertainty/fixtures/observed_affine.uncertainty-request.json --output validation/geometric_uncertainty/reports/positive_observed_affine.json
    python3 validation/scripts/verify_geometric_uncertainty_oracle.py . --mode smoke
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_geometric_uncertainty.py . --mode smoke
    ./target/release/examples/sir_validation --mode smoke
    ./target/release/mantra sir validation/geometric_uncertainty/fixtures/positive_initial.model.json validation/geometric_uncertainty/fixtures/population.events.json --fit-result validation/geometric_uncertainty/reports/positive_fit.json --request validation/sir/fixtures/conventional.sir-request.json --output validation/sir/reports/sir_report.json --uncertainty-output validation/sir/reports/sir_uncertainty.json
    ./target/release/mantra simulate validation/geometric_uncertainty/fixtures/positive_initial.model.json validation/geometric_uncertainty/fixtures/population.events.json --replicates 100 --seed 20260901 --parameter-uncertainty-report validation/sir/reports/sir_uncertainty.json --allow-unqualified-parameter-uncertainty --output validation/sir/reports/sir_simulation.json
    ./target/release/mantra sir validation/geometric_uncertainty/fixtures/positive_initial.model.json validation/geometric_uncertainty/fixtures/population.events.json --fit-result validation/geometric_uncertainty/reports/positive_fit.json --request validation/sir/fixtures/simulation.sir-request.json --uncertainty-output validation/sir/reports/sir_uncertainty_parity.json
    ./target/release/mantra simulate validation/geometric_uncertainty/fixtures/positive_initial.model.json fixtures/one_compartment_oral.events.json --replicates 20 --seed 20260901 --parameter-uncertainty-report validation/sir/reports/sir_uncertainty_parity.json --output validation/sir/reports/sir_simulation_parity.json
    python3 validation/scripts/verify_sir_simulation_parity.py .
    python3 validation/scripts/verify_sir_oracle.py . --mode smoke
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_sir.py . --mode smoke
    ./target/release/mantra simulate fixtures/one_compartment_oral.model.json fixtures/one_compartment_oral.events.json --replicates 10 --seed 20260901 --with-variability --output validation/simulation/reports/oral_simulation_replicates.json
    just derived-metrics
    just derived-events
    python3 validation/scripts/plot_simulation_diagnostics.py .
    ./target/release/mantra diagnostics fixtures/one_compartment_oral.model.json fixtures/one_compartment_oral.events.json --npde-replicates 100 --seed 20260901 --output validation/diagnostics/reports/oral_diagnostics.json
    ./target/release/examples/diagnostics_independent_oracle_validation --npde-replicates 100
    python3 validation/scripts/verify_diagnostics_oracle.py .
    python3 validation/scripts/plot_diagnostics.py .
    ./target/release/examples/generalized_residuals_evidence
    python3 validation/scripts/plot_generalized_residuals.py .
    ./target/release/mantra bind-data fixtures/one_compartment_oral_iov.csv --binding fixtures/one_compartment_oral_iov.binding.json --output fixtures/one_compartment_oral_iov.events.json
    ./target/release/mantra inspect-occasions fixtures/one_compartment_oral_iov_formulation.model.json fixtures/one_compartment_oral_iov.events.json --output validation/iov/reports/formulation_occasion_schedule.json
    ./target/release/examples/iov_occasion_gallery
    python3 validation/scripts/verify_iov_occasion_oracle.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_iov_occasions.py .
    ./target/release/examples/iov_joint_laplace_evidence
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_iov_joint_laplace.py .
    ./target/release/examples/iov_structural_marginalization_evidence
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_iov_structural_marginalization.py .
    ./target/release/examples/iov_latent_treatment_comparison
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_iov_latent_treatments.py .
    ./target/release/examples/iov_composed_latent_treatment_evidence
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_iov_composed_latent_treatment.py .
    ./target/release/examples/iov_large_scale_ka_evidence --mode smoke --output validation/iov/reports/large_scale_ka_smoke.json
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_iov_large_scale_ka.py . --mode smoke
    ./target/release/examples/iov_variance_component_evidence --mode smoke --output validation/iov/reports/variance_components_smoke.json
    python3 validation/scripts/verify_iov_variance_components.py . --mode smoke
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_iov_variance_components.py . --mode smoke
    ./target/release/examples/iov_shrinkage_evidence --mode smoke --output validation/iov/reports/shrinkage_smoke.json
    python3 validation/scripts/verify_iov_shrinkage.py . --mode smoke
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_iov_shrinkage.py . --mode smoke
    ./target/release/mantra diagnostics fixtures/one_compartment_oral_iov_formulation.model.json fixtures/one_compartment_oral_iov.events.json --output validation/iov/reports/kappa_shrinkage_diagnostics_smoke.json
    python3 validation/scripts/verify_iov_kappa_shrinkage_cli.py .
    ./target/release/examples/nested_group_hub_scaling_evidence --mode smoke
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_nested_group_hub_scaling.py . --mode smoke
    ./target/release/examples/group_hub_mbma_recovery_evidence --mode smoke
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_group_hub_mbma_recovery.py . --mode smoke
    ./target/release/examples/group_occasion_recovery_evidence --mode smoke
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_group_occasion_recovery.py . --mode smoke
    ./target/release/mantra inspect-model validation/nested_random_effects/fixtures/one_compartment_period_recovery.model.json --output validation/nested_random_effects/reports/period_recovery_model.json
    ./target/release/mantra simulate validation/nested_random_effects/fixtures/one_compartment_period_recovery.model.json validation/nested_random_effects/fixtures/one_compartment_period_recovery.events.json --output validation/nested_random_effects/reports/period_recovery_predictions.json
    ./target/release/mantra inspect-occasions validation/nested_random_effects/fixtures/one_compartment_period_recovery.model.json validation/nested_random_effects/fixtures/one_compartment_period_recovery.events.json --output validation/nested_random_effects/reports/period_recovery_occasions.json
    ./target/release/mantra diagnostics validation/nested_random_effects/fixtures/one_compartment_period_recovery.model.json validation/nested_random_effects/fixtures/one_compartment_period_recovery.events.json --output validation/nested_random_effects/reports/period_recovery_diagnostics.json
    ./target/release/mantra fit validation/nested_random_effects/fixtures/one_compartment_period_recovery.model.json validation/nested_random_effects/fixtures/one_compartment_period_recovery.events.json --max-iterations 300 --no-uncertainty --output validation/nested_random_effects/reports/period_recovery_fit.json
    ./target/release/mantra fit validation/nested_random_effects/fixtures/one_compartment_period_recovery.naive.model.json validation/nested_random_effects/fixtures/one_compartment_period_recovery.events.json --max-iterations 300 --no-uncertainty --output validation/nested_random_effects/reports/period_recovery_naive_fit.json
    ./target/release/examples/bounded_variability_validation
    python3 validation/scripts/verify_bounded_variability_oracle.py .
    python3 validation/scripts/plot_bounded_variability.py .
    ./target/release/examples/random_effect_transforms_grid
    python3 validation/scripts/verify_random_effect_transforms_oracle.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_random_effect_transforms.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_kappa_transforms.py .
    ./target/release/mantra evaluate-population validation/error-handling/fixtures/oral_lognormal.model.json validation/error-handling/fixtures/mixed_population.events.json --capture-failures --output validation/error-handling/reports/evaluation_partial_success.json
    ./target/release/mantra evaluate-population validation/error-handling/fixtures/oral_lognormal.model.json validation/error-handling/fixtures/all_adversarial_population.events.json --capture-failures --output validation/error-handling/reports/evaluation_total_failure.json
    ./target/release/mantra simulate validation/error-handling/fixtures/oral_lognormal.model.json validation/error-handling/fixtures/mixed_population.events.json --with-variability --capture-failures --output validation/error-handling/reports/simulation_partial_success.json
    ./target/release/mantra simulate validation/error-handling/fixtures/oral_lognormal.model.json validation/error-handling/fixtures/all_adversarial_population.events.json --with-variability --capture-failures --output validation/error-handling/reports/simulation_total_failure.json
    ./target/release/mantra evaluate-population validation/identifiability/fixtures/sparse_trough_population.model.json validation/identifiability/fixtures/sparse_trough_population.events.json --unidentifiable-eta-policy shrink-to-prior-mean --output validation/identifiability/reports/shrink_to_prior_mean_evaluation.json
    ./target/release/mantra evaluate-population validation/identifiability/fixtures/sparse_trough_population.model.json validation/identifiability/fixtures/sparse_trough_population.events.json --unidentifiable-eta-policy strict-error --capture-failures --output validation/identifiability/reports/strict_error_evaluation.json
    ./target/release/mantra evaluate-population validation/identifiability/fixtures/sparse_trough_population.model.json validation/identifiability/fixtures/sparse_trough_population.events.json --unidentifiable-eta-policy ignore --output validation/identifiability/reports/ignore_policy_evaluation.json
    ./target/release/examples/identifiability_oracle_validation
    python3 validation/scripts/plot_identifiability_diagnostics.py .
    ./target/release/mantra fit validation/basic/fixtures/simple_initial.model.json validation/basic/fixtures/simple_population.events.json --max-iterations 30 --overwrite --bundle validation/run-bundle/golden_bundle
    ./target/release/mantra verify-bundle validation/run-bundle/golden_bundle
    ./target/release/mantra fit validation/basic/fixtures/simple_initial.model.json validation/basic/fixtures/simple_population.events.json --max-iterations 5 --overwrite --bundle validation/run-bundle/golden_bundle_b
    ./target/release/mantra verify-bundle validation/run-bundle/golden_bundle_b
    ./target/release/mantra fit validation/basic/fixtures/simple_truth.model.json validation/basic/fixtures/simple_population.events.json --max-iterations 30 --overwrite --bundle validation/run-bundle/golden_bundle_c
    ./target/release/mantra verify-bundle validation/run-bundle/golden_bundle_c
    python3 validation/scripts/verify_parallel_scaling.py .
    PYTHONPYCACHEPREFIX=/tmp/mantra-pycache python3 -m unittest validation/scripts/test_verify_parallel_scaling.py
    PYTHONPYCACHEPREFIX=/tmp/mantra-pycache python3 -m unittest validation/scripts/test_execution_attribution.py
    PYTHONPYCACHEPREFIX=/tmp/mantra-pycache python3 -m unittest validation/scripts/test_check_evidence_tiers.py
    PYTHONPYCACHEPREFIX=/tmp/mantra-pycache python3 -m unittest validation/scripts/test_evidence_provenance.py
    PYTHONPYCACHEPREFIX=/tmp/mantra-pycache python3 -m unittest validation/scripts/test_evidence_age.py
    PYTHONPYCACHEPREFIX=/tmp/mantra-pycache python3 -m unittest validation/scripts/test_render_joint_simultaneous_step.py
    python3 validation/scripts/verify_joint_simultaneous_step.py .
    python3 validation/scripts/verify_generic_ode_admissibility.py .
    python3 validation/scripts/verify_large_scale_fit.py .
    python3 validation/scripts/verify_r_cli_parity.py .
    python3 validation/scripts/verify_cli_progress.py .
    python3 validation/scripts/verify_jobs.py .
    python3 validation/scripts/verify_project_storage.py .
    ./target/release/examples/execution_shape_census
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/execution_evidence.py .
    UV_CACHE_DIR=/tmp/mantra-uv-cache uv run --project adapters/pharmpy python validation/scripts/verify_pharmpy_commutability.py
    ./target/release/examples/population_mixture_evidence --mode smoke
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_population_mixture.py . --mode smoke
    ./target/release/examples/mixture_geometry_evidence
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_mixture_geometry.py .
    # Issue #274: the end-to-end synthetic project example, the nine user workflows as one project,
    # the CLI driving eight and a fresh R process the seventh (it needs the R package installed at
    # this commit: `just check-r`). About ten seconds.
    python3 validation/scripts/project_example_inputs.py .
    python3 validation/scripts/project_example.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_project_example.py .
    # Issue #176: tuning sweeps (validation/tuning/README.md), every acceptance item on one 30-subject
    # population through the release binary: a dry run, a held-out sweep with a failed fit, a rerun and
    # a selected-run export, the selection rules, early stopping and the budget, a mixture's class
    # count, fresh, concurrent and resumed executions agreeing, a cancelled trial. About a minute.
    python3 validation/scripts/tuning_inputs.py .
    python3 validation/scripts/tuning_evidence.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_tuning.py .
    python3 validation/scripts/verify_tuning.py .
    # The `mantra model` surface (issue #59): four committed fixtures rebuilt from nothing by
    # command, each held to the committed semantic hash and its printed expressions re-parsed.
    python3 validation/scripts/model_authoring.py .
    # FREM (issue #212): the exactness checks and the recovery slice, validation/frem/.
    just frem-exactness
    just frem-recovery-smoke
    # Longitudinal FREM (issue #212, Stage 2): validation/frem/longitudinal/.
    just frem-longitudinal-exactness
    just frem-longitudinal-recovery-smoke
    # Issue #216: curve trajectories, validation/covariate_trajectories/.
    just covariate-trajectories-exactness
    just covariate-trajectories-recovery-smoke
    # Issue #98: parameter relations, validation/parameter_relations/.
    just parameter-relations-smoke
    # Categorical FREM (issue #302): validation/frem/categorical/.
    just frem-categorical-exactness
    just frem-categorical-recovery-smoke
    # Issue #303: named clocks against independent closed forms; the README's tables and figures
    # are rendered from the engine's report by the script, which computes every expected value.
    ./target/release/examples/clocks_evidence .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/clocks_evidence.py .
    # Issue #303, Stage 5: recovery of a switch instant that moves with the parameters.
    python3 validation/scripts/clocks_switch_recovery.py .
    # Issue #303, Stage 7: the same recovery replicated, the smoke tier (validation/clocks/replicates/).
    just clocks-replicates-smoke
    # Issue #194: model-triggered events against independent closed forms and explicit event
    # tables; the README's tables are rendered from the engine's report by the script.
    ./target/release/examples/model_events_evidence .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/model_events_evidence.py .
    ./target/release/mantra model-events validation/model_events/fixtures/rescue.model.json validation/model_events/fixtures/rescue.events.json --output validation/model_events/reports/rescue_trace.json
    # Issue #194, stage 2: recovery of a model-computed rescue time by `mantra fit` from a perturbed start.
    python3 validation/scripts/model_events_recovery.py .
    # Issue #326: recovery through decisions read from the trajectory (a threshold, a guard), the
    # smoke tier: one replicate each, validation/model_events/README.smoke.md.
    python3 validation/scripts/model_events_decision_recovery.py . --mode smoke
    # Issue #326, Stage 6: recovery through every latent structure's fitter, the smoke tier.
    python3 validation/scripts/model_events_structured_recovery.py . --mode smoke
    # Issue #326, Stage 7: every objective and optimizer with a generated event, the smoke tier.
    python3 validation/scripts/model_events_objectives.py . --mode smoke
    python3 validation/scripts/generate_objective_decomposition_fixtures.py . --check
    ./target/release/mantra evaluate-population validation/multi_endpoint_likelihood_contributions/fixtures/three_endpoint.model.json validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.population.events.json --output validation/multi_endpoint_likelihood_contributions/reports/evaluation.json
    ./target/release/mantra evaluate-population validation/multi_endpoint_likelihood_contributions/fixtures/three_endpoint.model.json validation/multi_endpoint_likelihood_contributions/fixtures/with_failing_subject.events.json --capture-failures --output validation/multi_endpoint_likelihood_contributions/reports/evaluation_with_failure.json
    ./target/release/mantra evaluate-population validation/multi_endpoint_likelihood_contributions/fixtures/parent_only.model.json validation/multi_endpoint_likelihood_contributions/fixtures/parent_only.events.json --output validation/multi_endpoint_likelihood_contributions/reports/parent_only_evaluation.json
    ./target/release/mantra evaluate-population validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.model.json validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.population.events.json --output validation/multi_endpoint_likelihood_contributions/reports/truth_evaluation.json
    ./target/release/mantra evaluate-population validation/hidden_markov_likelihoods/fixtures/seizure_chain.model.json validation/hidden_markov_likelihoods/fixtures/seizure_chain.events.json --output validation/multi_endpoint_likelihood_contributions/reports/hidden_markov_evaluation.json
    ./target/release/mantra evaluate-population validation/mbma/fixtures/one_compartment_mbma_truncated_summary.model.json validation/mbma/fixtures/one_compartment_mbma_truncated_summary.events.json --output validation/multi_endpoint_likelihood_contributions/reports/aggregate_evaluation.json
    ./target/release/mantra evaluate-population validation/iov_lumped_eta/fixtures/initial_occasion.model.json validation/iov_lumped_eta/fixtures/population.events.json --output validation/multi_endpoint_likelihood_contributions/reports/occasion_evaluation.json
    ./target/release/mantra evaluate-population fixtures/one_compartment_iv_bolus_group_only.model.json fixtures/one_compartment_iv_bolus_group_iov.events.json --output validation/multi_endpoint_likelihood_contributions/reports/group_evaluation.json
    ./target/release/mantra fit validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint_initial.model.json validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.population.events.json --max-iterations 6 --no-uncertainty --output validation/multi_endpoint_likelihood_contributions/reports/fit.json
    ./target/release/mantra objective-decomposition validation/multi_endpoint_likelihood_contributions/reports/fit.json --format json --subjects all --output validation/multi_endpoint_likelihood_contributions/reports/fit_report.json
    ./target/release/mantra objective-decomposition validation/multi_endpoint_likelihood_contributions/reports/fit.json --output validation/multi_endpoint_likelihood_contributions/reports/fit_report.txt
    ./target/release/mantra objective-decomposition validation/multi_endpoint_likelihood_contributions/reports/fit.json --against validation/multi_endpoint_likelihood_contributions/reports/truth_evaluation.json --format json --subjects 0 --output validation/multi_endpoint_likelihood_contributions/reports/comparison_report.json
    ./target/release/examples/objective_decomposition_evidence .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/objective_decomposition_evidence.py .
    python3 validation/scripts/plotting_evidence.py .
    python3 validation/scripts/vpc_evidence.py .
    python3 validation/scripts/vpc_discrete_evidence.py .
    python3 validation/scripts/vpc_derived_evidence.py .
    python3 validation/scripts/vpc_latent_evidence.py .
    # Issue #401: the event processes of a time_to_event endpoint, one fit an arm.
    python3 validation/scripts/tte_process_evidence.py . --mode smoke
    python3 validation/scripts/render_tte_processes.py . --mode smoke
    # Issue #57: the information operators against enumerated laws, two data sets in three cells.
    python3 validation/scripts/discrete_geometry_evidence.py . --mode smoke
    python3 validation/scripts/render_discrete_geometry.py . --mode smoke
    python3 validation/scripts/nca_check_evidence.py .
    python3 validation/scripts/plotsets_evidence.py .
    python3 validation/scripts/model_map_evidence.py .
    python3 validation/scripts/contours_evidence.py .
    python3 validation/scripts/verify_contours.py .
    python3 validation/scripts/vectors_evidence.py .
    python3 validation/scripts/verify_vectors.py .
    python3 validation/scripts/surfaces_evidence.py .
    python3 validation/scripts/surfaces_lift_evidence.py .
    python3 validation/scripts/verify_surfaces.py .
    python3 validation/scripts/observation_profiles_evidence.py .
    python3 validation/scripts/verify_observation_profiles.py .
    just occasion-exact-closure
    just segmented-iov
    # Issue #384: ten committed documents rebuilt by `mantra document` with no handwritten JSON,
    # each read by its consumer and built again from R (it needs the R package installed at this
    # commit: `just check-r`), with the refusals and the coverage matrix. About half a minute.
    python3 validation/scripts/document_authoring.py .
    python3 validation/scripts/verify_document_authoring.py .
    just conventional-trust-region
    python3 validation/scripts/render_conventional_trust_region.py . --mode full --check
    python3 validation/scripts/verify_conventional_trust_region.py . --mode full
    # Issue #53: the Laplace information against the exact marginal's, validation/laplace_information/.
    just laplace-information-smoke
    # Issue #422: composite item scores against an oracle in the script, validation/composite_scores/.
    just composite-scores
    # Issue #383: prior-aware design and posterior decisions, validation/bayesian_design/.
    just bayesian-design-smoke
    # Issue #428: the CDISC ADPPK import against hand-written events, validation/adppk_binding/.
    just adppk-binding
    # Issue #501: the shortest-distance law against its oracle, validation/geometric_residuals/.
    just geometric-residuals
    # Issue #503: every library package through `.mantra` text and back, validation/model_text/.
    just model-text
    python3 validation/scripts/render_all.py .
    python3 validation/scripts/check_evidence_tiers.py .
    python3 validation/scripts/check_denominator_conservation.py .
    python3 validation/scripts/evidence_age.py . --record-validation
    python3 validation/scripts/compare_validation_reports.py . --gate


# Plot specification and renderer evidence (issue #87, validation/plotting/README.md): every
# `mantra plot` builder from committed artifacts, rendered as SVG and PNG under the three built-in
# themes twice, bytes compared. A few seconds; part of `just validation`.
plotting-evidence:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/plotting_evidence.py .
    python3 validation/scripts/render_plotting.py .

# Model map evidence (issue #334, validation/model_map/README.md): every committed fixture's map read back
# from its JSON, tables, ASCII, Unicode, tiled and list text, figure and SVG to the same cells; the figures
# rendered twice. A few seconds; part of `just validation`.
model-map-evidence:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/model_map_evidence.py .
    python3 validation/scripts/render_model_map.py .

# Contour view evidence (issue #351, validation/contours/README.md): every view of the analytical grid
# fixtures held to an independent NumPy oracle (crossings, components, band areas), their pieces simple and
# tiling the grid, the SVG and PNG to the palette's colours, the refusals named. Seconds; part of
# `just validation`.
contours-evidence:
    cargo build -q --release -p mantra-cli -p mantra-plot --example contour_evidence
    python3 validation/scripts/contours_evidence.py .
    python3 validation/scripts/render_contours.py .
    python3 validation/scripts/verify_contours.py .

# Surface evidence (issue #361, validation/surfaces/README.md): every scene of the analytical fixtures
# (a plane, a bowl, a folded saddle from every quadrant, a cap seen from below, declared limits that cut,
# log, reversed, nonuniform and extreme-unit axes, failed, missing and excluded samples) held to an
# independent NumPy oracle of the projection, the visibility order, the colours and the holes, and a real
# exploration and decision report drawn the same way. Seconds; part of `just validation`.
surfaces-evidence:
    cargo build -q --release -p mantra-cli
    cargo build -q --release -p mantra-plot --example surface_evidence
    python3 validation/scripts/surfaces_evidence.py .
    python3 validation/scripts/surfaces_lift_evidence.py .
    python3 validation/scripts/render_surfaces.py .
    python3 validation/scripts/verify_surfaces.py .

# Vector-layer evidence (issue #363, validation/vectors/README.md): every arrow of the analytical fixtures
# (linear, reversed, log and square-root axes, an equal aspect, every length mode and anchor, every row
# state and display outcome) held to an independent oracle of the projection and the glyph, raising to
# numpy.linalg.solve, the selection to the rows' ids, and a real exploration's differentials and a real
# geometry report's tangents, steps and eigendirections to the artifacts. Seconds; part of `just validation`.
vectors-evidence:
    cargo build -q --release -p mantra-cli
    cargo build -q --release -p mantra-plot --example vector_evidence
    python3 validation/scripts/vectors_evidence.py .
    python3 validation/scripts/render_vectors.py .
    python3 validation/scripts/verify_vectors.py .

# Plotset and figure evidence (issue #87, validation/plotsets/README.md): a project's plotset rendered
# from its runs, figures moved through their lifecycle, traced from detached copies, tampered with, moved
# and archived, each export drawn again to its own bytes. A few seconds; part of `just validation`.
plotsets-evidence:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/plotsets_evidence.py .
    python3 validation/scripts/render_plotsets.py .

# Covariate-analysis starter plotsets (issue #380, validation/covariate_plotset/README.md): one population
# analysed by FREM and by a covariate search with base and refit, both starters rendered in a project and
# every plotted value read back against the reports. About 10 s; part of `just validation`.
covariate-plotset:
    python3 validation/scripts/release.py build -p mantra-cli
    python3 validation/scripts/covariate_plotset_evidence.py .
    python3 validation/scripts/render_covariate_plotset.py .

# Observation–prediction profile evidence (issue #327, validation/observation_profiles/README.md): a
# sparse oral fit's individual and typical output traces against its diagnostics, the event, endpoint,
# occasion, series and failing-subject fixtures, the refusals, and their figures. A few seconds; part of
# `just validation`.
observation-profiles-evidence:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/observation_profiles_evidence.py .
    python3 validation/scripts/verify_observation_profiles.py .
    python3 validation/scripts/render_observation_profiles.py .

# Visual predictive check evidence (issue #87, validation/vpc/README.md): the continuous checks of a
# fitted model, the categorical and Kaplan-Meier checks, the derived-metric and responder checks, and
# the hidden-Markov state and declared-reference checks (#405), against independent oracles, and their
# figures. About two minutes; part of `just validation`.
vpc-evidence:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/vpc_evidence.py .
    python3 validation/scripts/vpc_discrete_evidence.py .
    python3 validation/scripts/vpc_derived_evidence.py .
    python3 validation/scripts/vpc_latent_evidence.py .
    python3 validation/scripts/render_vpc.py .

# Composite item scores (issue #422, validation/composite_scores/README.md): the item response example's
# total, its change and responder probability, a nonlinear score exactly and by its declared Monte Carlo
# estimate, a scored simulation, adversarial records, thread invariance and a 300-item affine score,
# against an oracle written in the script, and the figure. About ten seconds; needs the release binary;
# part of `just validation`.
composite-scores:
    python3 validation/scripts/composite_scores_evidence.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_composite_scores.py .
    python3 validation/scripts/render_composite_scores.py .

# The CDISC ADPPK import (issue #428, validation/adppk_binding/README.md): two synthetic tables against
# events written by hand and an ordinary binding, the whole state table against rules stated in the
# script, wrong readings and refusals. Under a minute; needs the release binary; part of `just validation`.
adppk-binding:
    python3 validation/scripts/release.py build -p mantra-cli --bin mantra
    python3 validation/scripts/release.py build -p mantra-data --example adppk_state_table
    python3 validation/scripts/adppk_binding_evidence.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_adppk_binding.py .
    python3 validation/scripts/render_adppk_binding.py .

# Models as text (issue #503, validation/model_text/README.md): every example library package exported,
# laid out twice, built again and compared through the binary, with four faulty translators that must be
# caught; and (issue #516) figures as text, and a fit with figures after it. Seconds; needs the release binary; part of `just validation`.
model-text:
    python3 validation/scripts/release.py build -p mantra-cli --bin mantra
    python3 validation/scripts/model_text_evidence.py .
    python3 validation/scripts/render_model_text.py .

# The scripted replay of programmed networks (issue #447, validation/iwsp/README.smoke.md): writes its
# request and proposals, replays them and renders the page. A few seconds with a built binary.
iwsp-replay:
    cargo build -p mantra-cli --bin mantra
    python3 validation/scripts/iwsp_replay.py .

# Issue #447: the three programmed-network tracks from the agents' recorded proposals (validation/iwsp/README.md);
# it calls no language model. `just iwsp-tracks-smoke` runs one fresh cohort per cell and draws its figures.
iwsp-tracks:
    cargo build --release -p mantra-cli
    rm -rf target/iwsp
    MANTRA="$PWD/target/release/mantra" python3 validation/scripts/iwsp_study.py run --mode full --workers 6
    python3 validation/scripts/render_iwsp.py .

iwsp-tracks-smoke:
    cargo build --release -p mantra-cli
    rm -rf target/iwsp
    MANTRA="$PWD/target/release/mantra" python3 validation/scripts/iwsp_study.py run --mode smoke --workers 3
    python3 validation/scripts/render_iwsp.py . --mode smoke

# Prior-aware design and posterior decisions (issue #383, validation/bayesian_design/README.smoke.md),
# the every-commit slice: the Gaussian oracle in full, six matrix cells at 6 replicates, the design
# ranking against prior strength, one sampled cell at 4 replicates and thread invariance. About a minute;
# needs the release binary; part of `just validation`. The full study is `just bayesian-design`.
bayesian-design-smoke:
    python3 validation/scripts/bayesian_design_evidence.py . --mode smoke
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_bayesian_design.py . --mode smoke
    python3 validation/scripts/render_bayesian_design.py . --mode smoke
    python3 validation/scripts/verify_bayesian_design.py . --mode smoke

# On demand (issue #383): the full tier of validation/bayesian_design/README.md, every pediatric,
# rare-disease and external-to-target cell at 1000 keyed replicates and the sampled cells at 100. Run it on
# a clean tree (`just on-demand bayesian-design`) and commit the report.
bayesian-design:
    cargo build --release -p mantra-cli
    python3 validation/scripts/bayesian_design_evidence.py . --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_bayesian_design.py . --mode full
    python3 validation/scripts/render_bayesian_design.py . --mode full
    python3 validation/scripts/verify_bayesian_design.py . --mode full

# On demand (issue #383): the nonlinear reference of validation/bayesian_design/README.md section 6, the
# local Gaussian a decision reads and MANTRA's NUTS against Stan's NUTS at four scenarios. Needs cmdstanpy
# and CmdStan in MANTRA_STAN_ENV (default ~/.mantra-envs/stan); renders the full page, so run it after
# `just bayesian-design`.
bayesian-design-stan:
    cargo build --release -p mantra-cli
    python3 validation/scripts/bayesian_design_stan.py .
    python3 validation/scripts/render_bayesian_design.py . --mode full
    python3 validation/scripts/verify_bayesian_design.py . --mode full

# `mantra qsp` against the PEtab collection's Fujita_SciSignal2010 benchmark (issue #329,
# validation/qsp_calibration/README.md): trajectories against a scipy oracle, the objective against
# AMICI's recorded log likelihood, a local fit and a multistart over the collection's box. Fetches
# the files at a pinned commit and checks their sha256 (never committed); on demand.
qsp-fujita:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/qsp_fujita.py .

# `mantra exchange sbml-import` against the SBML Test Suite's semantic cases (issue #329, slice 3,
# validation/sbml_exchange/README.md): every time-course case imported, simulated and compared with
# its expected results under the case's own tolerances; refusals grouped by construct. Fetches the
# release archive and checks its sha256 (never committed); on demand.
sbml-test-suite:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/sbml_test_suite.py .

# `mantra exchange petab-import` against the PEtab test suite's v2 SBML cases (issue #329, slice 3,
# validation/petab_exchange/README.md): every case imported, evaluated at its nominal values and
# compared with its solution's log-likelihood and simulations under the case's own tolerances;
# refusals grouped by construct. Fetches the pinned commit's archive and checks its sha256 (never
# committed); on demand.
petab-test-suite:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/petab_test_suite.py .

# The PEtab benchmark collection's 35 published problems converted from PEtab v1, imported and
# evaluated at their nominal values against AMICI's recorded log-likelihoods (issue #479,
# validation/petab_exchange/README.md). Fetches the pinned commits and checks their sha256 (never
# committed); on demand.
petab-collection:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/petab_collection.py .

# `mantra exchange omex-export` read back by an independent reader (libcombine, libsedml, libsbml,
# libroadrunner in their own environment) against MANTRA's own predictions (issue #329,
# validation/omex_exchange/README.md); needs network access, a few minutes.
omex-exchange:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/omex_exchange.py .

# `mantra qsp simulate --states --fluxes` and `mantra explore-sensitivity` against an independent
# scipy reference over #329's acceptance list (validation/qsp_dynamics/README.md): conservation,
# fluxes, positive and conserved equilibria, a wash and repeated doses; about a minute, on demand.
qsp-dynamics:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/qsp_dynamics.py .

# The PBPK compiler and virtual trials against an independent NumPy/SciPy reference written from
# the same documents (issue #342, validation/pbpk/README.md): the IV, oral and DDI demos, the
# well-stirred closed form, the mass ledger, dose linearity, the permeability limit, the zero dose,
# the partition methods by hand, IVIVE and thread invariance; a few minutes, on demand.
pbpk-evidence:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/pbpk_evidence.py .

# The posterior and the Pareto archive of a QSP calibration (issue #450): simulation-based calibration
# with a control that must fail, one sample against a grid quadrature under both gradients, and an
# archive against a scipy front (validation/qsp_posterior/README.md); on demand.
qsp-posterior:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/qsp_posterior.py . --mode full

# What model averaging does to a dose choice and a bioequivalence decision (issue #322): simulated
# studies fitted by every candidate and answered by the lowest AIC, equal weights, AIC weights and
# bootstrap selection (validation/model_averaging/README.md); several hours, on demand.
model-averaging:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/model_averaging_study.py . --mode full

# The geometric-distance law against an independent NumPy oracle (issue #501): records, a fitted
# optimum with the wrong laws beside it, a one-effect marginal by quadrature, and simulated draws
# (validation/geometric_residuals/README.md); under a minute, run by `just validation`.
geometric-residuals:
    python3 validation/scripts/geometric_residuals_evidence.py . --mantra target/release/mantra

# Recovery, coverage, calibration and discrimination of the same law under the criteria of
# validation/geometric_residuals/protocol.json, on demand. `just geometric-residuals-study smoke` runs
# every cell once.
geometric-residuals-study mode="full":
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/geometric_residuals_study.py . --mode {{mode}}
    python3 validation/scripts/render_geometric_residuals.py . --mode {{mode}}

# The Model Master File example (issue #328): one synthetic population PK packet from its declared
# request to the verified export, and what must not pass (validation/mmf/README.md); seconds, on
# demand because its runs carry their own times and ids. `generate_mmf_fixtures.py` writes its inputs.
mmf-example:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/mmf_example.py .

# Designs chosen with and without an assay's declared limit (issue #51): two schedules, limits that
# put about 0, 10, 30 and 60% of the conventional design's records below them, three designs each,
# simulated on common keys, censored and refitted (validation/censored_design/README.md); on demand.
censored-design:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/censored_design.py . --mode full

# What scores a prediction below a `generic_ode` solve's absolute tolerance (issue #454): every
# method at four tolerances against Michaelis-Menten's exact solution, the substitution rules the
# issue proposed, and the matrix exponential below `f64`'s range (validation/ode_resolution/README.md);
# a few seconds after the build, on demand.
ode-resolution:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/ode_resolution.py .

# `mantra structural-identifiability` against an independent SymPy oracle (symbolic Lie
# derivatives, rank over the rationals) and the literature's answers for textbook models (issue
# #329, slice 5, validation/structural_identifiability/README.md); about half a minute, on demand.
structural-identifiability:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/structural_identifiability.py .

# `mantra qsp abc` by simulation-based calibration and against a grid quadrature, and `mantra qsp
# surrogate-cohort` against the plain cohort, on the closed binding's closed form (issue #329,
# slice 5, research, validation/qsp_sbi/README.md); about two minutes, on demand.
qsp-sbi:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/qsp_sbi.py .

# `mantra reduce trace|limit` against closed forms, a Levi-Civita geodesic, scipy's solvers and least
# squares, with tighter tolerances, nearby anchors and 1/2/8 threads (issue #445,
# validation/model_reduction/README.md); about a minute, on demand.
model-reduction:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/model_reduction.py .

# The boundary reduction of a new subject's first-order Gaussian law (issue #446, research) against
# closed forms, a Levi-Civita geodesic, scipy's minima and quadrature of the marginal laws, at 1, 2
# and 8 threads (validation/nlme_model_reduction/README.md); about six minutes, on demand. The driver
# is an example of the dev profile, which is optimized: the capability has no command.
nlme-model-reduction:
    cargo build -q -p mantra-qsp --example population_reduction
    python3 validation/scripts/nlme_model_reduction.py . --mode full

# `mantra qsp cohort`, `qsp vpop`, `qsp simulate --vpop` and `qsp sensitivity` against the closed
# binding's closed form and an independent primal solve of the weights (issue #329, slice 4,
# validation/qsp_vpop/README.md): statuses, outputs, weights, weighted summaries, Morris and Sobol'
# statistics from the points, and 1/2/8 threads; a few minutes, on demand.
qsp-vpop:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/qsp_vpop.py .

# `mantra plot goodness-of-fit` against PRED, IPRED and CPRED on the golden run bundle and two
# fixtures' diagnostics (issue #439, validation/goodness_of_fit/README.md): the figures recorded,
# each second render checked byte-identical; about a minute, on demand.
goodness-of-fit-figures:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/goodness_of_fit.py .

# `mantra plot ... --color-by / --facet-by` on the two-arm fixture (issue #441,
# validation/grouping/README.md): one grouped figure per record-level builder, three in the light,
# dark and print themes, each second render checked byte-identical; about a minute, on demand.
grouping-figures:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/grouping_figures.py .

# Model-event rules against mrgsolve's dynamic-dosing platelet example (issue #326,
# validation/model_events/README.md): the same subjects and random effects in both simulators, with
# and without the published residual error, compared hour by hour. Fetches the GPL-2.0 model files
# at a pinned commit (never committed) and needs R with mrgsolve; on demand.
model-events-platelet:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/model_events_platelet.py .

# The surface viewer in a browser (issue #361, validation/surfaces/README.md, "The viewer in a browser"):
# each committed framed scene drawn as an HTML page and opened in headless Chromium through Playwright
# (the `browser` dependency group; its Chromium shell, about 90 MB, is fetched on first use), its painted
# geometry held to a NumPy oracle and its controls, keys, reduced motion and script-less page exercised.
# On demand.
surface-browser:
    cargo build -q --release -p mantra-cli
    uv run --group browser playwright install --only-shell chromium
    uv run --group browser python3 validation/scripts/surfaces_browser.py .
    python3 validation/scripts/render_surfaces.py .

# Event processes (issue #401, validation/tte_processes/README.md): 60 data sets for each of six arms
# fitted and compared with a SciPy reference, every wrong implementation beside it, the simulator
# against the exact laws, and the predictive checks against R's `survival`. Needs R with survival
# and jsonlite; about half an hour, on demand.
tte-processes:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/tte_process_evidence.py . --mode full
    python3 validation/scripts/render_tte_processes.py .

# Information for discrete, count and event-time data (issue #57, validation/discrete_geometry/README.md):
# every operator against the exact information of twelve enumerated designs, 200 data sets each; on demand.
discrete-geometry:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/discrete_geometry_evidence.py . --mode full
    python3 validation/scripts/render_discrete_geometry.py .

# The R comparison of the VPC (issue #87, validation/vpc/README.md): binned checks against R's
# `vpc` and binless quantile regression against `quantreg::rqss`. Needs R with both; on demand.
vpc-r-comparison:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/vpc_r_comparison.py .
    python3 validation/scripts/render_vpc.py .

# The binless categorical check's penalized logit against `mgcv::gam` (issue #87,
# validation/vpc/README.md): two categories, four smoothing parameters, the observed fit and 20
# replicates. Needs R with mgcv; on demand.
vpc-mgcv-comparison:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/vpc_mgcv_comparison.py .
    python3 validation/scripts/render_vpc.py .

# NCA predictive check evidence (issue #87, validation/nca_check/README.md): three declared recipes
# and a misspecified control against an independent NumPy oracle, the refusals, and the figures. A
# few seconds; part of `just validation`.
nca-check-evidence:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/nca_check_evidence.py .
    python3 validation/scripts/render_nca_check.py .

# The NCA check's providers against each other and against PKNCA (issue #87,
# validation/nca_check/README.md): MANTRA's reducers, opnca and PKNCA on 792 profiles under both
# integration rules. Needs opnca (MANTRA_OPNCA or PATH) and R with PKNCA; on demand.
nca-check-comparison:
    cargo build -q --release -p mantra-cli
    python3 validation/scripts/nca_check_comparison.py .
    python3 validation/scripts/render_nca_check.py .

# The plotters comparison of issue #87: the same figure through plotters' SVG and bitmap backends
# (validation/plotting/plotters_spike, outside the workspace), measured for byte reproducibility,
# accessible metadata and DPI. On demand: plotters is evidence, not a dependency.
plotting-plotters-spike:
    python3 validation/scripts/plotters_spike.py .
    python3 validation/scripts/render_plotting.py .

# Issue #93's population-level recovery check (K/KTR/N recovery for Savic transit into
# generic_ode): a real 30-subject cohort fit plus a naive (N-fixed-at-1) control, checked against
# 20%/3-SE tolerances by verify_transit_population_recovery.py. Not part of `just validation` —
# issue #224 found this real 150-iteration `mantra fit`/`mantra uncertainty`/`mantra fit` sequence
# costing ~110s inline; `just validation`'s own transit_absorption_independent_oracle_validation
# and generic_ode_transit_independent_oracle_validation already give per-commit kernel-level
# coverage of Savic transit's correctness, so this population-level recovery demonstration moved
# on demand rather than gaining a "lite" variant — a reduced-iteration/reduced-subject-count fit
# wouldn't converge tightly enough to satisfy its own recovery tolerances, so there is no cheaper
# version of this specific check that would still mean anything.
transit-absorption-recovery-full:
    python3 validation/scripts/generate_transit_population.py .
    cargo run --release -p mantra-cli -- fit validation/transit_absorption/fixtures/transit_population_initial.model.json validation/transit_absorption/fixtures/transit_population.events.json --max-iterations 150 --output validation/transit_absorption/reports/population_fit.json
    cargo run --release -p mantra-cli -- uncertainty validation/transit_absorption/fixtures/transit_population_initial.model.json validation/transit_absorption/fixtures/transit_population.events.json --fit-result validation/transit_absorption/reports/population_fit.json --output validation/transit_absorption/reports/population_uncertainty.json
    cargo run --release -p mantra-cli -- fit validation/transit_absorption/fixtures/transit_population_control.model.json validation/transit_absorption/fixtures/transit_population.events.json --max-iterations 150 --output validation/transit_absorption/reports/population_control_fit.json
    python3 validation/scripts/verify_transit_population_recovery.py .

# Issue #82 stage 8's worked biomarker meta-analysis example (20 arms, 4 trials, mean+SD and
# median+IQR reporting styles): a real `mantra fit` of the aggregate-likelihood model plus a naive
# collapsed control. Not part of `just validation` — issue #224 found this real 100-iteration fit
# pair costing ~108s inline, a secondary worked demonstration (see mbma-evidence-full below for the
# primary MBMA composite recovery evidence), so it moved on demand rather than gaining a lighter
# inline substitute.
mbma-biomarker-meta-analysis-full:
    python3 validation/scripts/generate_mbma_biomarker_trials.py .
    cargo run --release -p mantra-cli -- inspect-model validation/mbma/fixtures/biomarker_meta_analysis.model.json --output validation/mbma/reports/biomarker_model.json
    cargo run --release -p mantra-cli -- simulate validation/mbma/fixtures/biomarker_meta_analysis.model.json validation/mbma/fixtures/biomarker_meta_analysis.events.json --output validation/mbma/reports/biomarker_predictions.json
    cargo run --release -p mantra-cli -- diagnostics validation/mbma/fixtures/biomarker_meta_analysis.model.json validation/mbma/fixtures/biomarker_meta_analysis.events.json --output validation/mbma/reports/biomarker_diagnostics.json
    cargo run --release -p mantra-cli -- fit validation/mbma/fixtures/biomarker_meta_analysis.model.json validation/mbma/fixtures/biomarker_meta_analysis.events.json --max-iterations 100 --output validation/mbma/reports/biomarker_fit.json
    cargo run --release -p mantra-cli -- fit validation/mbma/fixtures/biomarker_meta_analysis.naive.model.json validation/mbma/fixtures/biomarker_meta_analysis.events.json --max-iterations 100 --output validation/mbma/reports/biomarker_naive_fit.json
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_mbma_biomarker.py .

# Issue #206's MBMA composite-likelihood recovery evidence (mbma_truncated_summary, its
# small-sample and naive-control variants, mbma_order_statistic_summary, mean+SD as two terms),
# plus the truncated-moment and CLT-agreement grids. Not part of `just validation` — issue #224
# found this costing ~32s inline. `crates/mantra-fit/tests/mbma_recovery.rs` (part of `just check`)
# already asserts the same recovery claims every commit on the identical `support/mbma.rs` code path
# (at equal or fewer seeds per composite), so this on-demand move regenerates the README's evidence
# JSON/plot without losing per-commit correctness coverage — the same reasoning as
# nested-period-recovery-full above, not the accepted-coverage-gap tradeoff hidden-markov-evidence-
# full and the two recipes above it make.
mbma-evidence-full:
    cargo run --release -p mantra-fit --example mbma_evidence
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_mbma.py .

# Issue #82 stage 7's hidden-Markov likelihood evidence: accuracy against a scipy grid and an
# independent Rust all-paths oracle, derivatives, sampler frequencies, Monte Carlo information, and
# a 9-seed real parameter recovery (the seizure worked example) through the default `Rtr`. Not part
# of `just validation` — issue #224 found this costing ~119s inline, ~97% of it in the 9-seed
# recovery fits alone (profiled: `fit_rtr_with_hessian_action`'s `monte_carlo_metric` step, expected
# since `hidden_markov_likelihood` has no per-record Fisher weight and scores a Monte Carlo score
# outer product instead). Issue #229 fixed *why* that step was so expensive (dispatch-overhead-
# dominated fine-grained rayon parallelism, not the per-subject computation itself), cutting the
# 9-seed recovery total by ~17% (60.2s -> 50.1s on the committed evidence) — a real but modest win,
# not enough on its own to reconsider this recipe's on-demand-only status. Every other section here
# (accuracy/derivatives/sampler/decoding/censoring/gap/generality) is also exercised every commit by
# `crates/*/tests/hidden_markov_*.rs` (part of `just check`); the 9-seed recovery claim specifically
# is not duplicated there, so this is a real (if now on-demand-only) per-commit coverage gap, not a
# redundant removal like the nested-period-recovery one above.
generate-hidden-markov-grid:
    python3 validation/scripts/generate_hidden_markov_grid.py .

hidden-markov-evidence-full: generate-hidden-markov-grid
    cargo run --release -p mantra-fit --example hidden_markov_evidence
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_hidden_markov_likelihoods.py .

# Issue #385: a hidden chain's transition logit as an expression over a fixed effect, a covariate
# and a random effect. Five data sets of 200 subjects fitted by the default `rtr` (each with a
# control fit), about 40 minutes, so on demand; `just check` holds the value, every derivative
# path, the sampler, decoding and the refusals (`hidden_markov_expression_logits.rs`).
hidden-markov-logit-evidence:
    cargo run --release -p mantra-fit --example hidden_markov_logit_evidence
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/render_hidden_markov_logits.py .

# Issue #404 Stage A: the stalled hidden-chain fits (#385 seed 2, #386 seeds 2 and 4) refitted and
# sliced through their stall points under the declared objective, a brute-force reference, the
# mode-free prior grid and a two-mode adaptive grid. On demand: three 120-iteration fits and dense
# reference grids. The example's `--smoke` takes the #385 case at its generating point with a
# coarse grid (no fit), to check the figures.
multimodal-conditional-slices:
    cargo run --release -p mantra-fit --example multimodal_conditional_slices
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/render_multimodal_conditional_slices.py .

# Issue #386: one hidden chain shared by FEV1 and a patient-reported outcome, correlated within each
# state. Five data sets of 120 subjects fitted by the default `rtr` (each with a control with
# independent emissions), so on demand; `just check` holds the value, every derivative path, the
# sampler, decoding and the refusals (`hidden_markov_shared_chain.rs`).
hidden-markov-shared-chain-evidence:
    cargo run --release -p mantra-fit --example hidden_markov_shared_chain_evidence
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/render_hidden_markov_shared_chain.py .

# Full distribution likelihood library evidence study. `just validation` runs
# a reduced --mode smoke slice inline instead — this is the on-demand full study. It owns the
# README evidence block, `evidence.json` and the unmarked figures; the smoke slice writes
# README.smoke.md, `evidence_smoke.json` and `*-smoke.*` figures (issue #273).
likelihood-library-evidence-full:
    ./target/release/examples/likelihood_library_evidence --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_likelihood_library.py . --mode full

# Issue #175's Study I reproduction (Krzyzanski 2026 N-cohort paper) at full scale: 10 replicate
# datasets, dense, sparse, and mixed designs, vs. `just validation`'s inline --mode smoke slice (2
# replicates, dense and mixed only). Not part of the default `validation` recipe because the
# sparse/mixed designs' repeated `mantra fit` calls dominate runtime (~3 minutes) — see
# validation/population_mixture/README.md. It owns the README evidence blocks, `evidence.json` and
# the unmarked figures; the smoke slice writes README.smoke.md, `evidence_smoke.json` and
# `*-smoke.*` figures (issue #273).
validation-population-mixture-full:
    ./target/release/examples/population_mixture_evidence --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_population_mixture.py . --mode full

# Full population Laplace and conditional closure step-size grids. `just validation`
# runs a 3-point smoke slice inline instead, into `..._grid_smoke.json`; the README tables are
# rendered from the full reports this recipe writes (issue #273). Either tier exits non-zero when
# its best step exceeds the bounds declared in the examples.
closure-step-size-grids-full:
    ./target/release/examples/population_conditional_nll_closure_step_size_grid --mode full
    ./target/release/examples/population_laplace_nll_closure_step_size_grid --mode full

# Full 10-repeat adjoint Laplace benchmark. `just validation` runs 2 repeats inline instead, into
# the smoke-marked `analytical_benchmark_smoke.json` and `adjoint-laplace-evidence-smoke.*`.
adjoint-laplace-benchmark-full:
    ./target/release/examples/adjoint_laplace_benchmark --mode full > validation/adjoint_laplace/reports/analytical_benchmark.json
    python3 validation/scripts/plot_adjoint_laplace.py . --mode full

validation-large-scale:
    cargo run -q --release -p mantra-fit --example large_scale_sparse_multidose_validation
    cargo run -q --release -p mantra-fit --features memory-benchmark --example large_scale_sparse_multidose_validation
    python3 validation/scripts/merge_benchmark_memory.py .
    python3 validation/scripts/plot_parallel_scaling.py .
    python3 validation/scripts/verify_parallel_scaling.py .
    PYTHONPYCACHEPREFIX=/tmp/mantra-pycache python3 -m unittest validation/scripts/test_verify_parallel_scaling.py
    python3 validation/scripts/verify_large_scale_fit.py .
    python3 validation/scripts/render_parallel_readmes.py .

# Issue #110's truth-recovery study: three shash-generated scenarios (skew+kurtosis, kurtosis-only,
# skew-only), each fitting a plain identity model plus one or two declared-transform variants
# (shash/box_cox/heavy_tail/heavy_tail_t_dist/tukey_g_h) via real `mantra fit` runs, cross-checked
# against `mantra diagnostics --enable-shash`. Deliberately not part of `validation` (~5-6 minute
# budget): the `mantra fit` calls dominate this recipe's runtime and are inherently more variable
# than the deterministic grid/oracle checks that are part of `validation`. See
# validation/random_effect_transforms/README.md.
validation-random-effect-transforms:
    python3 validation/scripts/generate_random_effect_transforms_truth_recovery.py .
    python3 validation/scripts/verify_random_effect_transforms_truth_recovery.py .

# Issue #191's kappa (occasion-level) transform truth-recovery study: a shash-generated kappa,
# fit by `mantra fit` with no transform / shash / tukey_g_h declared, plus the same model as
# `iov_lumped`. Deliberately not part of `validation` (~2-3 minutes). See
# validation/random_effect_transforms/kappa/README.md.
validation-kappa-transforms:
    python3 validation/scripts/generate_kappa_transforms_truth_recovery.py .
    python3 validation/scripts/verify_kappa_transforms_truth_recovery.py .

# The adapter's own tests only: run from the repository root, bare `pytest` takes that root as its rootdir,
# ignores the adapter's `testpaths` and collects every `test_*.py` under validation/scripts too.
adapter-check:
    uv run --project adapters/pharmpy --extra test pytest -v adapters/pharmpy/tests

check-pharmpy: adapter-check

adapter-commutability:
    uv run --project adapters/pharmpy python validation/scripts/verify_pharmpy_commutability.py
    uv run --project adapters/pharmpy python validation/scripts/verify_iov_pharmpy_commutability.py

# Issue #23 FeRx fixed-point comparison (Tiers 0-1). On-demand and deliberately not part of
# `just validation`: it needs the nightly FeRx harness build (native nlopt) and a FeRx checkout at
# the commit pinned in validation/ferx/manifest.json (set FERX_CHECKOUT only to regenerate cases).
ferx-fixed-point:
    cargo build --release -p mantra-api --example ferx_fixed_point
    cd validation/ferx/harness && cargo build --release
    python3 validation/scripts/run_ferx_fixed_point.py . $(ls validation/ferx/cases)
    python3 validation/scripts/iov_gradient_diagnostic.py .
    python3 validation/scripts/mm_ode_oracle.py .
    python3 validation/scripts/agq_audit.py .
    python3 validation/scripts/agq_factor_convention.py .
    python3 validation/scripts/bloq_oracle.py .
    python3 validation/scripts/ferx_precision_sweeps.py .
    python3 validation/scripts/summarize_ferx.py .
    python3 validation/scripts/verify_ferx_report.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_ferx.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_agq.py .
    python3 validation/scripts/write_ferx_readme.py .

# Simulation-estimation calibration, MANTRA vs FeRx (issue #23): 5 scenarios x 250 replicates x 2 data generators x 2 fitters
# (5000 fits; ~1 h with 12 single-thread workers). Rows are immutable and resumable; the summary is recomputed from them and verified
# independently. On-demand, like ferx-fixed-point. Needs the FeRx harness build (nightly, native nlopt).
# Issue #222: the method axis of the FeRx calibration. Each replicate of three scenarios (warfarin, its
# block-Omega twin, the Michaelis-Menten ODE) is fitted by MANTRA's named lower-Laplace objectives
# (expected-curvature Laplace, the conditional first-order law, the first-order law as the naive
# control) and by FeRx's own FOCE-I and FOCE, each fit re-scored under its own MANTRA objective.
# 250 replicates x 2 generators; about 1-1.5 h on 12 workers. On demand (the FeRx harness).
# Issue #222: single-core timing of the lower-Laplace methods, MANTRA vs FeRx, on the optimizer
# benchmark's six cases (three analytic, three ODE), median of three repeats, each arm re-scored
# under its own MANTRA objective. Run alone: it times. About 30-45 min. On demand (the FeRx harness).
ferx-lower-laplace-timing:
    cargo build --release -p mantra-cli -p mantra-api --example ferx_fixed_point
    cd validation/ferx/harness && cargo build --release
    python3 validation/scripts/bench_lower_laplace.py . --repeats 3
    python3 validation/scripts/write_ferx_readme.py .

ferx-lower-laplace-calibration:
    cargo build --release -p mantra-cli -p mantra-api --example ferx_fixed_point
    cd validation/ferx/harness && cargo build --release
    python3 validation/scripts/run_ferx_calibration.py . --replicates 250 --workers 12 --out-dir validation/ferx/reports/calibration_lower_laplace --scenarios warfarin_laplace@focei,warfarin_laplace@foce,warfarin_laplace@fo,warfarin_block_omega_laplace@focei,warfarin_block_omega_laplace@foce,warfarin_block_omega_laplace@fo,mm_oral_ode@focei,mm_oral_ode@foce,mm_oral_ode@fo
    python3 validation/scripts/summarize_ferx_calibration.py . validation/ferx/reports/calibration_lower_laplace validation/ferx/reports/calibration_lower_laplace_summary.json
    python3 validation/scripts/write_ferx_readme.py .

ferx-calibration:
    cargo build --release -p mantra-cli -p mantra-api --example ferx_fixed_point
    cd validation/ferx/harness && cargo build --release
    python3 validation/scripts/ferx_simulate_ode_check.py .
    python3 validation/scripts/run_ferx_calibration.py . --replicates 250 --workers 12
    python3 validation/scripts/summarize_ferx_calibration.py .
    python3 validation/scripts/verify_ferx_calibration.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_ferx_calibration_scaling.py .
    python3 validation/scripts/write_ferx_readme.py .

# Shared multi-start grid, MANTRA vs FeRx (issue #23): 20 shared starts per case, every run kept and classified. On-demand.
ferx-multistart:
    cargo build --release -p mantra-cli -p mantra-api --example ferx_fixed_point
    cd validation/ferx/harness && cargo build --release
    python3 validation/scripts/bench_multistart.py . --starts 20 --workers 12
    python3 validation/scripts/verify_ferx_stage2_reports.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_ferx_calibration_scaling.py .
    python3 validation/scripts/write_ferx_readme.py .

# Efficiency breakdown (setup, cold/warm objective, MANTRA gradient and Hessian, process CPU and RSS, simulation throughput), MANTRA vs FeRx
# (issue #23). A timing run: nothing else may be running. ~1 min. On-demand.
ferx-efficiency:
    cargo build --release -p mantra-api --example ferx_fixed_point
    cd validation/ferx/harness && cargo build --release
    python3 validation/scripts/bench_efficiency.py . --repeats 5
    python3 validation/scripts/verify_ferx_stage2_reports.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_ferx_calibration_scaling.py .
    python3 validation/scripts/write_ferx_readme.py .

# Issue #225: FeRx's conditional data NLL of each endpoint of the two-endpoint PK/PD case, at MANTRA's joint
# modes, against MANTRA's reported endpoint terms. Writes
# validation/multi_endpoint_likelihood_contributions/reports/ferx_comparison.json (stamped). Seconds once the
# FeRx harness is built (nightly, native nlopt). On demand.
ferx-objective-decomposition:
    cargo build --release -p mantra-cli
    cd validation/ferx/harness && cargo build --release --bin ferx_endpoint_decomposition
    python3 validation/scripts/ferx_objective_decomposition.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/objective_decomposition_evidence.py .

# Issue #225: what recording the objective decomposition costs, wall time and peak resident set of
# evaluate-population and a 100-iteration fit against the revision before it (built in a worktree under
# target/). Writes validation/multi_endpoint_likelihood_contributions/reports/overhead.json (stamped).
# Timing run: nothing else may be running. ~10 min cold. On demand.
objective-decomposition-overhead:
    python3 validation/scripts/objective_decomposition_overhead.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/objective_decomposition_evidence.py .

# Tier 7 scaling (subjects, observations, dose records, threads), MANTRA vs FeRx (issue #23), with peak RSS. Timing run: nothing else may
# be running. ~30-60 min. On-demand.
ferx-scaling:
    cargo build --release -p mantra-cli -p mantra-api --example ferx_fixed_point
    cd validation/ferx/harness && cargo build --release
    python3 validation/scripts/bench_ferx_scaling.py . --repeats 3
    python3 validation/scripts/verify_ferx_stage2_reports.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_ferx_calibration_scaling.py .
    python3 validation/scripts/write_ferx_readme.py .

# Single-core optimizer comparison, MANTRA vs FeRx (issue #23): wall time, iterations, final objective re-scored by
# MANTRA's exact one-node Laplace. ~40 min (slow arms are capped; the ODE cases use a 180 s cap). On-demand, like ferx-fixed-point.
ferx-optimizer-benchmark:
    cargo build --release -p mantra-cli -p mantra-api --example ferx_fixed_point
    cd validation/ferx/harness && cargo build --release
    python3 validation/scripts/bench_optimizers.py . --repeats 3 --cases one_cpt_iv_bolus,warfarin_laplace,warfarin_block_omega_laplace,two_cpt_iv
    python3 validation/scripts/bench_optimizers.py . --repeats 3 --cases warfarin_ode_laplace,mm_oral_ode --timeout 180 --merge
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_optimizers.py .
    python3 validation/scripts/write_ferx_readme.py .

# Parallel-efficiency comparison, MANTRA vs FeRx (issue #23): speedup/efficiency at 1..14 threads on the two ODE cases, per-subject
# imbalance ceiling, and thread invariance of the final result. ~15 min; needs a quiet machine. On-demand, like ferx-optimizer-benchmark.
ferx-parallel-benchmark:
    cargo build --release -p mantra-cli
    cd validation/ferx/harness && cargo build --release
    python3 validation/scripts/bench_parallel_efficiency.py . --repeats 3
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_parallel_efficiency.py .
    python3 validation/scripts/write_ferx_readme.py .

# Regenerates validation/solver-spike/assets/*.png from the checked-in JSON
# only (issue #4's diffsol/pharmsol spike is a one-time decision record, not
# a continuously-regenerated gate — see validation/solver-spike/README.md).
# Deliberately not part of `validation`: the diffsol harness that produced
# half the JSON lives outside the root workspace (spikes/diffsol-solver-spike),
# and the pharmsol harness that produced the other half was never committed.
validation-solver-spike-plots:
    python3 validation/scripts/plot_solver_spike_diagnostics.py .

# Issue #137 phases 5/6: bdf/tsit45/esdirk34/rodas4 x value/first/second/higher order benchmark
# matrix and its decision-gate write-up. Exploratory investigation, not a correctness/scientific-
# invariant gate — deliberately not part of `validation`. See
# validation/generic_ode_solver_comparison/README.md.
# Issue #14: do the generic_ode steppers leave the admissible set, fail for it, or leave a cost
# benefit at a loose tolerance (phase 0), and what do positivity-preserving prototypes do on the
# same events (phase 1)? On demand: commit first, then run on the clean tree (issue #279).
generic-ode-admissibility:
    cargo build --release -p mantra-fit --example generic_ode_admissibility
    python3 validation/scripts/generic_ode_admissibility.py .
    python3 validation/scripts/render_generic_ode_admissibility.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_generic_ode_admissibility.py .
    python3 validation/scripts/verify_generic_ode_admissibility.py .

generic-ode-solver-comparison-spike:
    cargo run --release -p mantra-fit --example generic_ode_solver_comparison
    python3 validation/scripts/verify_generic_ode_solver_comparison.py

# Issue #145 phase 1: does propagating jet-valued state (SecondOrderDual/HigherOrderDual) through
# Rodas4 at physical-ODE-state width, instead of integrating a widened scalar sensitivity system,
# avoid the ~97x-vs-bdf Jacobian-cost blowup issue #137 measured for the existing widened-f64
# Rodas4 at higher order on a wide-augmented-carrier fixture? Exploratory investigation, not a
# correctness/scientific-invariant gate — deliberately not part of `validation`. See
# validation/rodas4_jet_comparison/README.md.
rodas4-jet-comparison-spike:
    cargo run --release -p mantra-fit --example rodas4_jet_comparison
    python3 validation/scripts/verify_rodas4_jet_comparison.py
    cargo run --release -p mantra-fit --example rodas4_jet_fit_cost_comparison

# Issue #130 decision-gate spike: does exploiting the augmented Newton Jacobian's true
# block-lower-triangular structure (vs. today's block-diagonal-approximate preconditioner) pay off
# for bdf/esdirk34's second-order and higher-order generic_ode solves? Exploratory investigation,
# not a correctness/scientific-invariant gate — deliberately not part of `validation`. See
# validation/newton_block_triangular_spike/README.md.
newton-block-triangular-spike:
    cargo run --release -p mantra-fit --example newton_block_triangular_spike
    python3 validation/scripts/verify_newton_block_triangular_spike.py

# Issue #146 round 1: does a curvature-informed diagonal affine reparametrization of
# theta = [fixed_log; residual_log] shrink the Laplace log-determinant term's raw 3rd/4th-order
# tensor magnitude on the wide_carrier fixture? Purely diagnostic (no production code changes) —
# deliberately not part of `validation`. See
# validation/logdet_chart_curvature_spike/README.md.
logdet-chart-curvature-spike:
    cargo run --release -p mantra-fit --example logdet_chart_curvature_spike

# Issue #146 round 2: does round 1's chart make the augmented-ODE higher_order solve itself
# cheaper (fewer BDF steps, less wall time), not just shrink already-computed tensor entries
# post-hoc? Adds a small, scoped chart_scale seeding capability to mantra-model/mantra-engine
# (GenericOde higher-order fixed/residual seeding only), validated against round 1's own
# post-hoc method and an independent FD oracle before any benchmark number is trusted. Exploratory
# investigation, not a correctness/scientific-invariant gate — deliberately not part of
# `validation`. See validation/logdet_chart_curvature_spike/README.md's "Round 2" section.
logdet-chart-seeded-solve-benchmark:
    cargo run --release -p mantra-fit --example logdet_chart_seeded_solve_benchmark

# Issue #89 round 1: does pairing the exact implicit-adjoint gradient with the already-wired
# information-metric (natural-gradient/Fisher) and BFGS/L-BFGS/R-BFGS secant curvature give a real
# fit-level wall-time win over the full IFT closure, and does any win grow with joint dimension?
# Exploratory comparative research, not a correctness/scientific-invariant gate — deliberately
# not part of `validation`. See validation/adjoint_laplace/README.md §6a.
adjoint-gradient-backend-benchmark:
    cargo run --release -p mantra-fit --example adjoint_gradient_backend_benchmark

# Issue #89 round 2: an unconfounded wall-time-to-convergence read at D=13 (round 1's shared
# 30-iteration budget confounded several optimizers there), a new D=19 tier, and a peak-memory
# axis. Exploratory comparative research, not a correctness/scientific-invariant gate —
# deliberately not part of `just validation`. See validation/adjoint_laplace/README.md §6b.
adjoint-gradient-backend-scaling-round2:
    python3 validation/scripts/generate_optimizer_scaling_study.py .
    cargo run --release -p mantra-fit --example adjoint_gradient_backend_scaling_round2
    cargo run --release -p mantra-fit --features memory-benchmark --example adjoint_gradient_backend_scaling_round2
    python3 validation/scripts/merge_benchmark_memory.py .

# Issue #149: is mm_stiff's conditional-mode Hessian genuinely non-PD everywhere (a real limit on
# the Laplace/logdet population objective), or does the eta_hat search fail to find a real PD
# minimum that does exist? Exhaustive scalar sweep (mm_stiff has one random effect) plus an
# independent FD cross-check and a production-search comparison across all three EtaOptimizerModes.
# Diagnostic only, no production code changes — deliberately not part of `just validation`. See
# validation/conditional_mode_hessian/README.md.
conditional-mode-hessian-spike:
    cargo run --release -p mantra-fit --example conditional_mode_hessian_spike

# Issue #128 round 1: does a single-direction (k=1) generic_ode forward JVP
# (mantra_engine::simulate_subject_with_directional_sensitivities, a plain-diffsol augmented-state
# path bypassing diffsol's native _sens API) agree with the existing dense sensitivity path within
# tolerance, and does it beat that dense path's wall time at existing fixtures' joint dimensions?
# Exploratory investigation, not a correctness/scientific-invariant gate — deliberately not part of
# `just validation`. See validation/directional_sensitivity_spike/README.md.
directional-sensitivity-spike:
    cargo run --release -p mantra-engine --example ode_directional_independent_oracle_validation
    cargo run --release -p mantra-engine --example ode_nonlinear_directional_independent_oracle_validation
    cargo run --release -p mantra-engine --example ode_directional_finite_difference_cross_check
    cargo run --release -p mantra-fit --example directional_sensitivity_benchmark
    python3 validation/scripts/verify_directional_sensitivity_scaling.py

# Round 2 (issue #128): residual-parameter directions, the independent state/parameter-count sweep,
# batched (k>1) directions, and the stiffness/event-density axis -- round 1's four follow-ups.
# Exploratory, deliberately not part of `just validation`. See
# validation/directional_sensitivity_spike/README.md's Round 2 section.
directional-sensitivity-spike-round2:
    cargo run --release -p mantra-engine --example ode_directional_residual_coordinate_oracle_validation
    cargo run --release -p mantra-fit --example synthetic_chain_independent_oracle_validation
    cargo run --release -p mantra-fit --example directional_sensitivity_dimension_sweep_benchmark
    cargo run --release -p mantra-fit --example directional_sensitivity_batched_k_benchmark
    cargo run --release -p mantra-fit --example directional_sensitivity_stiffness_event_density_benchmark
    python3 validation/scripts/verify_directional_sensitivity_dimension_sweep.py
    python3 validation/scripts/verify_directional_sensitivity_batched_k_scaling.py
    python3 validation/scripts/verify_directional_sensitivity_stiffness_event_density.py

# Issue #129 round 1: a checkpointed discrete-adjoint (VJP) primitive for generic_ode, wiring
# diffsol's native rhs_adjoint_implicit/bdf_solver_adjoint machinery into mantra-engine for the
# first time. Validates the full gradient against the existing dense joint gradient/Hessian and an
# independent central-FD re-solve, checks the composability identity against issue #128's forward
# directional JVP, and benchmarks wall time against both. Exploratory, not a correctness/
# scientific-invariant gate — deliberately not part of `just validation`. See
# validation/checkpointed_adjoint_spike/README.md.
checkpointed-adjoint-spike:
    cargo run --release -p mantra-engine --example ode_adjoint_gradient_oracle_validation
    cargo run --release -p mantra-engine --example ode_adjoint_finite_difference_cross_check
    cargo run --release -p mantra-fit --example checkpointed_adjoint_multisegment_oracle_validation
    cargo run --release -p mantra-fit --example checkpointed_adjoint_benchmark

# Issue #22: the four research spikes for differential-equation classes beyond the ODE: index-1
# DAEs by nested elimination against a mass matrix (Radau and closed-form oracles), a 1D
# reaction-diffusion PDE lowered to generic_ode (series oracles), constant-lag DDEs by the method of
# steps (closed-form and RK4 oracles) and affine constant-diffusion SDEs (exact OU/GBM laws and the
# records' joint Gaussian). Then classifies the SBML Test Suite's algebraic rules, which fetches the
# pinned archive over the network and keeps nothing, renders the README's tables and asserts its
# prose. About 5 minutes; record class, not part of `just validation`. See
# validation/differential_classes/README.md and docs/differential-equation-classes.md.
differential-classes-spike:
    cargo run --release -p mantra-engine --example differential_dae_spike
    cargo run --release -p mantra-engine --example differential_pde_spike
    cargo run --release -p mantra-engine --example differential_dde_spike
    cargo run --release -p mantra-engine --example differential_sde_spike
    python3 validation/differential_classes/scripts/classify_sbml_algebraic.py
    python3 validation/scripts/plot_differential_classes.py .
    python3 validation/scripts/render_differential_classes.py .
    python3 validation/scripts/verify_differential_classes.py .

# Issue #129 research question 3: the exact fixed-effect-block Laplace Hessian-vector-product
# operator (SubjectLaplaceHessianVectorOperator/PopulationLaplaceHessianVectorOperator). Its own
# oracle/symmetry/finite-difference/thread-invariance checks are ordinary `cargo test -p
# mantra-information` unit tests (laplace_hessian_vector module); this recipe only regenerates the
# wall-time and peak-memory benchmark against the dense closure and the plain adjoint gradient.
# Exploratory, not a correctness/scientific-invariant gate — deliberately not part of
# `just validation`. See validation/laplace_hessian_vector_spike/README.md.
laplace-hessian-vector-spike:
    cargo run --release -p mantra-fit --example laplace_hessian_vector_benchmark
    cargo run --release -p mantra-fit --features memory-benchmark --example laplace_hessian_vector_benchmark

# Issue #129 research question 5: regenerates the uncertainty-boundary cost measurements (Schur-
# complement setup/apply cost against the mandatory dense joint closure they're built from).
# Correctness/symmetry/trust-region-CG checks are ordinary `cargo test -p mantra-information`
# unit tests (laplace_hessian_vector module). Exploratory, not part of `just validation`. See
# validation/laplace_hessian_vector_spike/README.md.
laplace-hessian-vector-uncertainty-spike:
    cargo run --release -p mantra-fit --example laplace_hessian_vector_uncertainty_boundary

# Issue #153: the joint-coordinate ([fixed; residual; omega]) extension of the Laplace
# Hessian-vector-product operator. Correctness checks (every dense block, symmetry, independent
# finite-difference re-solve oracles along residual/Omega directions, RTR-order permutation,
# thread invariance, matrix-free Schur complement) are ordinary `cargo test -p mantra-information`
# unit tests; this recipe regenerates the independent p/q/r sweep against the dense closure.
# Exploratory, not part of `just validation`. See
# validation/laplace_joint_hessian_vector_spike/README.md.
laplace-joint-hessian-vector-spike:
    cargo run --release -p mantra-fit --example laplace_joint_hessian_vector_benchmark
    cargo run --release -p mantra-fit --features memory-benchmark --example laplace_joint_hessian_vector_benchmark

# Issue #154: DampedNewton conditional-mode-search diagnostic on exchangeable-decoy-eta surfaces.
# Exploratory, not part of `just validation`. See
# validation/damped_newton_exchangeable_decoys_spike/README.md.
damped-newton-exchangeable-decoys-spike:
    cargo run --release -p mantra-fit --example damped_newton_exchangeable_decoys_spike

# Full mammillary_linear joint higher-order (3rd/4th) sensitivity oracle, exhaustively checking
# every joint-tensor-index entry at every pre-second-dose timepoint (issue #32). `just validation`
# runs a reduced --mode smoke slice inline instead (issue #168) — same exhaustive index coverage,
# just the last (most cumulative) timepoint instead of all of them — this is the on-demand full
# study.
mammillary-higher-order-full:
    cargo run -q --release -p mantra-engine --example mammillary_higher_order_independent_oracle_validation -- --mode full --output validation/mammillary/reports/mammillary_four_compartment_extravascular_higher_order.json

# Issue #92's cost sweep of the mammillary_linear matrix-exponential backend by disposition
# dimension (2 to 12 compartments, value to joint fourth order, peak memory), beside the analytical
# backend; ~2 min. Not part of `just validation`: timings. Writes the stamped
# validation/mammillary/reports/matrix_exponential_backend/benchmark.json and re-renders the
# README's cost table and figure from it (the slope guard is asserted there).
mammillary-matrix-exponential-benchmark:
    cargo run -q --release -p mantra-engine --example mammillary_matrix_exponential_benchmark
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/mammillary_matrix_exponential_evidence.py .

# Issue #139: the cost and fit of executing a generic_ode proved affine in its state by the matrix
# exponential, beside the integrator, on four checked-in models (on demand; stamped with its
# revision). Rendered into validation/generic_ode_affine/README.md.
generic-ode-affine-benchmark:
    cargo run -q --release -p mantra-fit --example generic_ode_affine_benchmark
    cargo build -q --release -p mantra-cli
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/generic_ode_affine_evidence.py .

# Full 30-max-iterations population optimizer ablation study (issue #75). `just validation` runs
# a reduced --max-iterations 8 smoke slice inline instead (issue #168) — same optimizer set, less
# convergence evidence per optimizer — this is the on-demand full study.
optimizer-ablation:
    cargo run -q --release -p mantra-fit --example optimizer_ablation_benchmark -- --max-iterations 30 --output validation/optimizers/reports/optimizer_ablation_benchmark.json
    python3 validation/scripts/verify_optimizer_oracles.py .
    python3 validation/scripts/plot_optimizer_diagnostics.py . --mode full
    python3 validation/scripts/render_optimizers.py .

# Issue #52 Stage 4: the inner treatments of the experimental occasion-aware trust-region fitter
# (cold/warm/predictor/inexact-inner latent modes) on synthetic every-dose-IOV cohorts. On-demand
# only, not part of `just validation` — see validation/iov_fitting/README.md.
iov-fitting-spike:
    cargo run --release -p mantra-fit --example iov_fitting_inner_treatments
    python3 validation/scripts/verify_iov_fitting.py .
    python3 validation/scripts/plot_iov_fitting.py .

# Issue #52 Stage 4: `mantra fit` on an occasion-level plan end to end on the checked-in IOV fixture, uncertainty
# included. On-demand only, not part of `just validation` — the experimental fitter still inherits
# the open item from validation/iov_fitting/README.md §4 (a scalable log-determinant backend), so
# this is a reachability check, not a calibrated result.
iov-fit-occasion-spike:
    cargo run --release -p mantra-cli -- fit fixtures/one_compartment_oral_iov_formulation.model.json fixtures/one_compartment_oral_iov.events.json --uncertainty-draws 200 --output validation/iov/reports/fit_occasion_spike.json

# Issue #52 Stage 4: an independent Monte Carlo cross-check of
# estimate_occasion_parameter_uncertainty's dense [fixed; omega; pi; residual] covariance against
# repeated refits from independently simulated cohorts, and against a block-diagonal comparator
# that drops the measured Omega x Pi / Omega x residual / Pi x residual cross-information terms.
# On-demand only, not part of `just validation` — see validation/iov_uncertainty/README.md.
iov-uncertainty-spike:
    cargo run --release -p mantra-fit --example occasion_uncertainty_monte_carlo
    python3 validation/scripts/verify_iov_uncertainty.py .

# Issue #81 axis 1 phase 4b-ii-D-iv: an independent Monte Carlo cross-check of
# estimate_group_parameter_uncertainty's dense [fixed; omega; sigma_group; residual] covariance
# against repeated refits from independently simulated group-hub cohorts. On-demand only, not part
# of `just validation` — see validation/group_uncertainty/README.md.
group-uncertainty-full:
    cargo run --release -p mantra-fit --example group_uncertainty_monte_carlo
    python3 validation/scripts/verify_group_uncertainty.py .

# Issue #81 axis 1: profiles GroupMetricField::laplace_nll_at/GroupChainMetricField::laplace_nll_at
# in isolation on real fixtures (the MBMA trial-nested single-tier case, a real 2-tier group_chain
# case), the evidence behind the lighter mode-search-sum evaluator both fields now use in place of
# the full population closure. On-demand only, not part of `just validation`. Writes
# validation/nested_random_effects/reports/group_metric_profile.json (per-call seconds), which the
# README renders (with the two other nested-random-effects reports, so `just render` does it); minutes per call.
group-metric-profile:
    cargo run --release -p mantra-fit --example group_metric_profile

# Issue #21: the genuinely simultaneous joint (theta, eta) step — scored without re-converging eta,
# merit function as the experimental variable — against fit_rtr and its cross-block-masked
# comparator on fixtures whose modes move nonlinearly with theta. On-demand only, not part of
# `just validation` — see validation/joint_simultaneous_step/README.md. The report is stamped with
# the revision it ran at (issue #279): commit the code, then run this on the clean tree. The
# September run is reports/joint_simultaneous_step_spike_b264b1da.json and is not regenerated.
# The README's tables are rendered from the report; its prose is not, and the verify step fails on
# a sentence the new run no longer bears out. `just validation` checks both against the committed
# report on every commit.
joint-simultaneous-step-spike:
    cargo run --release -p mantra-fit --example joint_simultaneous_step_spike
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_joint_simultaneous_step.py .
    python3 validation/scripts/render_joint_simultaneous_step.py .
    python3 validation/scripts/verify_joint_simultaneous_step.py .

# Issues #275 and #279: the Laplace gradient and Hessian spectrum at the final points the September
# joint-step report records, with the pre-#275 eigenvalue routine as a control and the converged
# solver. On-demand only; writes the stamped reports/stationarity_reaudit.json. The run of issue
# #275, at 68ed316c, is reports/stationarity_reaudit_68ed316c.json and is not regenerated.
joint-simultaneous-stationarity-reaudit:
    cargo run --release -p mantra-fit --example joint_simultaneous_stationarity_reaudit

# Issue #167 research ablation: intrinsic (connection-aware) vs. retraction-pullback RTR Hessian
# across five fixtures (well-conditioned, moderate, mixed-chart, near-singular-Omega, nonlinear
# generic_ode). On-demand only, not part of `just validation` — see
# validation/riemannian_hessian_ablation/README.md for the decision this produced (default RTR is
# unchanged; the intrinsic variant was not adopted).
intrinsic-hessian-ablation:
    cargo run -q --release -p mantra-fit --example intrinsic_hessian_rtr_ablation -- --max-iterations 8

# Issue #190 research spike (on-demand, tens of minutes): eta=0 fixed-effect metric degeneracy on
# random_effect_transforms models; see validation/random_effect_transforms/metric_degeneracy/.
# Writes the current tree's grid (that README's section 6). The report the spike's decisions were
# taken on, `transform_metric_degeneracy_spike.json`, includes a kind that no longer compiles and
# is history (kept as `transform_metric_degeneracy_spike_6264ff64.json`): it is not regenerated.
transform-metric-spike:
    cargo run -q --release -p mantra-fit --example transform_metric_degeneracy_spike -- --output validation/random_effect_transforms/metric_degeneracy/reports/transform_metric_degeneracy_spike_issue278.json
    python3 validation/scripts/render_random_effect_transforms.py .

# Issue #278 (on-demand, a few minutes): the line-search optimizers on the four declared-transform fixtures by
# their Armijo sufficient-decrease constant; writes the report behind section 6.4 of
# validation/random_effect_transforms/metric_degeneracy/README.md.
sufficient-decrease-grid:
    python3 validation/scripts/sufficient_decrease_grid.py .
    python3 validation/scripts/render_random_effect_transforms.py .

# Issue #190 RQ3 research spike (on-demand): heavy_tail's non-C2 inner problem across nu and
# candidate near-zero treatments; see validation/random_effect_transforms/heavy_tail_inner/.
heavy-tail-inner-spike:
    python3 validation/scripts/generate_heavy_tail_inner_fixtures.py .
    cargo run -q --release -p mantra-fit --example heavy_tail_inner_problem_spike

# Issue #190 DampedNewton high-omega research spike (on-demand, seconds): conditional-mode failure
# diagnosis, prevalence census, Omega sweep and candidate-fix variants; see
# validation/damped_newton_high_omega_spike/.
damped-newton-high-omega-spike:
    python3 validation/scripts/generate_damped_newton_omega_sweep.py .
    cargo run -q --release -p mantra-fit --example damped_newton_high_omega_spike -- --output validation/damped_newton_high_omega_spike/reports/spike_post_fix.json
    python3 validation/scripts/render_damped_newton_high_omega_spike.py .
# Issue #203 hidden-Markov eta-search research spike (on-demand): DampedNewton/TrustRegion
# concavity comparison and eigenvalue diagnostics across HMM scenarios (RQ1), plus the
# occasion-chain logit data-scaling study (RQ2); see validation/hidden_markov_eta_search_spike/.
hidden-markov-eta-search-spike:
    cargo run -q --release -p mantra-fit --example hidden_markov_eta_search_spike

# Full 1000-sample/(200,400)-resample SIR schedule and 128-draw geometric uncertainty study
# (issue #39). `just validation` runs a reduced --mode smoke slice inline instead (issue #168) —
# same two-iteration SIR structure and resample ratios, ~4x less raw Monte Carlo volume — this is
# the on-demand full study.
geometric-uncertainty-full:
    python3 validation/geometric_uncertainty/generate_fixture.py .
    cargo run -q --release -p mantra-cli -- fit validation/geometric_uncertainty/fixtures/positive_initial.model.json validation/geometric_uncertainty/fixtures/population.events.json --optimizer rtr --max-iterations 100 --output validation/geometric_uncertainty/reports/positive_fit.json
    cargo run -q --release -p mantra-cli -- fit validation/geometric_uncertainty/fixtures/mixed_domain_initial.model.json validation/geometric_uncertainty/fixtures/population.events.json --optimizer rtr --max-iterations 100 --output validation/geometric_uncertainty/reports/mixed_domain_fit.json
    cargo run -q --release -p mantra-fit --example geometric_uncertainty_validation -- --mode full --output validation/geometric_uncertainty/reports/draws.json
    cargo run -q --release -p mantra-cli -- uncertainty validation/geometric_uncertainty/fixtures/positive_initial.model.json validation/geometric_uncertainty/fixtures/population.events.json --fit-result validation/geometric_uncertainty/reports/positive_fit.json --request validation/geometric_uncertainty/fixtures/observed_affine.uncertainty-request.json --output validation/geometric_uncertainty/reports/positive_observed_affine.json
    python3 validation/scripts/verify_geometric_uncertainty_oracle.py . --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_geometric_uncertainty.py . --mode full

# Full repeated-seed SIR provider study (issue #108): 10 seeds x 7 arms x 2 fixtures on the
# (1000,200)/(1000,400)/(1000,500) schedule. `just validation` runs a 3-seed two-iteration smoke
# slice inline instead.
sir-full:
    cargo run -q --release -p mantra-fit --example sir_validation -- --mode full
    cargo run -q --release -p mantra-cli -- sir validation/geometric_uncertainty/fixtures/positive_initial.model.json validation/geometric_uncertainty/fixtures/population.events.json --fit-result validation/geometric_uncertainty/reports/positive_fit.json --request validation/sir/fixtures/conventional.sir-request.json --output validation/sir/reports/sir_report.json --uncertainty-output validation/sir/reports/sir_uncertainty.json
    cargo run -q --release -p mantra-cli -- simulate validation/geometric_uncertainty/fixtures/positive_initial.model.json validation/geometric_uncertainty/fixtures/population.events.json --replicates 100 --seed 20260901 --parameter-uncertainty-report validation/sir/reports/sir_uncertainty.json --allow-unqualified-parameter-uncertainty --output validation/sir/reports/sir_simulation.json
    cargo run -q --release -p mantra-cli -- sir validation/geometric_uncertainty/fixtures/positive_initial.model.json validation/geometric_uncertainty/fixtures/population.events.json --fit-result validation/geometric_uncertainty/reports/positive_fit.json --request validation/sir/fixtures/simulation.sir-request.json --uncertainty-output validation/sir/reports/sir_uncertainty_parity.json
    cargo run -q --release -p mantra-cli -- simulate validation/geometric_uncertainty/fixtures/positive_initial.model.json fixtures/one_compartment_oral.events.json --replicates 20 --seed 20260901 --parameter-uncertainty-report validation/sir/reports/sir_uncertainty_parity.json --output validation/sir/reports/sir_simulation_parity.json
    python3 validation/scripts/verify_sir_simulation_parity.py .
    python3 validation/scripts/verify_sir_oracle.py . --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_sir.py . --mode full

# Every-dose Ka IOV (K = 181) on all 300 subjects of the #16 large-scale cohort, for both the
# checked-in data and data resimulated with Ka IOV, through every Stage 2 latent treatment (issue
# #52). `just validation` runs a two-subject smoke slice inline instead; the full run needs several
# CPU-minutes of full-width `joint_laplace` references, so it stays on demand.
iov-large-scale-ka-full:
    cargo run -q --release -p mantra-engine --example iov_large_scale_ka_evidence -- --mode full --output validation/iov/reports/large_scale_ka_full.json
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_iov_large_scale_ka.py . --mode full

# Variance-component evidence for issue #52 Stage 2 (RQ2-RQ4): omega/pi recovery, identifiability
# in (log omega^2, log pi^2), and pi -> 0 behaviour. Every section runs the full design grid; the
# simulation-estimation cells are the sparse designs at pi_true in {0, 0.3}, 20 replicates each. `just validation` runs a reduced smoke slice inline
# instead; each replicate runs a bounded Nelder-Mead over population objectives, so the grid needs
# many CPU-minutes and stays on demand.
iov-variance-components-full:
    cargo run -q --release -p mantra-engine --example iov_variance_component_evidence -- --mode full --output validation/iov/reports/variance_components_full.json
    python3 validation/scripts/verify_iov_variance_components.py . --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_iov_variance_components.py . --mode full

# The same evidence on the #16 cohort at K = 181 (issue #52 Stage 2): the population NLL profile in
# pi at the truth theta and Omega, for the checked-in data (true pi = 0) and for the same design
# resimulated with every-dose Ka IOV. Each `joint_laplace` profile point evaluates 300 subjects at a
# latent width of 184, so this is on demand.
iov-variance-components-cohort:
    cargo run -q --release -p mantra-engine --example iov_variance_component_evidence -- --mode cohort --output validation/iov/reports/variance_components_cohort.json
    python3 validation/scripts/verify_iov_variance_components.py . --mode cohort

# Fuller issue #81 Stage 2a phase 6 evidence: more recovery replicates and a finer 3D oracle grid
# than `--mode smoke`. Issue #224 found `--mode smoke` itself costing ~80s inline — not because of
# its own (adjustable) seed/subject/grid-interval counts, which barely move the wall time, but
# because `fit_trust_region_occasion`'s ~300-iteration convergence budget on this
# genuinely 3-tier structure is roughly fixed regardless of cohort size. That's the same code path
# and the same recovery/exact-control/oracle claims `crates/mantra-fit/tests/
# nested_period_recovery.rs` already exercises with real assertions every commit via `cargo test
# --workspace` (part of `just check`), so `just validation` no longer runs this example inline at
# all — regenerating its evidence JSON/plot (`--mode smoke` or `--mode full`) is on demand only.
nested-period-recovery-full:
    cargo run -q --release -p mantra-fit --example nested_period_recovery_evidence -- --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_nested_period_recovery.py . --mode full

# `--mode smoke` companion to nested-period-recovery-full — see its comment for why issue #224
# moved this off `just validation`'s inline path entirely.
nested-period-recovery-smoke:
    cargo run -q --release -p mantra-fit --example nested_period_recovery_evidence -- --mode smoke
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_nested_period_recovery.py . --mode smoke

# Issue #81 axis 1 RQ3: sweeps N_GROUPS ∈ {4,8,16,32,64} at 10 independently-seeded repeats each
# (~11 CPU-minutes) to check whether the phase 4a spike's group-tier variance-component bias
# shrinks toward realistic meta-analysis study counts. `just validation` runs a 2-point/2-repeat
# smoke slice inline instead.
nested-group-hub-scaling-full: nested-group-hub-joint-map-spike
    cargo run -q --release -p mantra-fit --example nested_group_hub_scaling_evidence -- --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_nested_group_hub_scaling.py . --mode full

# Issue #81 axis 1 item D1 (RQ6 extension): sweeps N_STUDIES ∈ {3,6,12,24} at 6 independently-seeded
# repeats each (~27 minutes) to check whether the 3-tier spike's middle-tier variance-component bias
# shrinks toward realistic meta-analysis study counts, mirroring nested-group-hub-scaling-full one
# nesting level deeper. Hand-written evidence, not wired into `just validation`'s inline smoke path
# (see validation/nested_random_effects/README.md's own cost note).
nested-group-hub-multi-tier-scaling-full:
    cargo run -q --release -p mantra-fit --example nested_group_hub_multi_tier_scaling_evidence -- --mode full

# Issue #81 axis 1 phase 4b-ii-G: the real MBMA trial-nested recovery run (fit-group vs. the naive
# collapsed-trial control) -- secondary evidence, a genuinely harder identifiability case than the
# individual-level scenario `just validation` already checks inline. Costs on the order of minutes
# at real-fixture scale even after phase 4b-ii-F's warm-start fix (see `mantra_fit::group_fit`'s own
# module doc) and is not run to convergence, so it stays on demand rather than in `just validation`.
group-hub-mbma-recovery-full:
    cargo run -q --release -p mantra-fit --example group_hub_mbma_recovery_evidence -- --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_group_hub_mbma_recovery.py . --mode full

# Issue #81 axis 3's residual-effect-binding recovery evidence (Variant A dual-purpose and
# Variant B independent-effect, each with a naive control). Not part of `just validation` --
# crates/mantra-fit/tests/residual_effect_binding_recovery.rs (part of `just check`) already
# asserts the same bias-tolerance recovery claims every commit on the identical
# support/residual_effect_binding.rs code path (at reduced scale/seeds), so this on-demand
# recipe only regenerates the README's evidence JSON/plot. Profiled: ~55s release-built (20
# replicates x 2 variants, 200/300 subjects each) plus <1s for the plot script.
residual-effect-binding-recovery-full:
    cargo run -q --release -p mantra-fit --example residual_effect_binding_recovery_evidence -- --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_residual_effect_binding_recovery.py . --mode full

# Issue #81 axis 1 item C, phase C-xii: the larger-scale, multi-seed group+occasion recovery run
# (16 groups x 6 subjects, 6 seeds) -- costs on the order of a couple minutes even release-built, so
# it stays on demand rather than in `just validation`'s own smoke-scale (2-seed) slice. Phase C-xvi
# extended the same example/plot script with the group+occasion+period triple's own recovery run
# (12 groups x 6 subjects, 4 seeds), so this one recipe covers both.
group-occasion-recovery-full:
    cargo run -q --release -p mantra-fit --example group_occasion_recovery_evidence -- --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_group_occasion_recovery.py . --mode full

# Shrinkage/EBE diagnostic comparison for issue #52 Stage 3 (toward Decision Gate 2): all five
# candidates over the IOV-rich design at full subject count. `just validation` runs a fast smoke
# slice inline; this is the fuller design, on demand. Does not cover the K = 181 large-scale
# cohort — that is a separate, later cohort-scale evidence target.
iov-shrinkage-full:
    cargo run -q --release -p mantra-engine --example iov_shrinkage_evidence -- --mode full --output validation/iov/reports/shrinkage_full.json
    python3 validation/scripts/verify_iov_shrinkage.py . --mode full
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_iov_shrinkage.py . --mode full

# The same five candidates on the #16 cohort at K = 181 (issue #52 Stage 3), resimulated with
# every-dose Ka IOV and evaluated under ComposedLatentTreatmentPolicy::production() (Gate 1's
# default): real per-candidate wall time and degeneracy behaviour at production scale. Decision
# Gate 2 already decided to report all five rather than pick one, so this measures cost and
# correctness, not a winner. The composed evaluation alone takes ~1.5 min on 300 K=181 subjects,
# so this stays on demand.
iov-shrinkage-cohort:
    cargo run -q --release -p mantra-engine --example iov_shrinkage_evidence -- --mode cohort --output validation/iov/reports/shrinkage_cohort.json

# Issue #183 round 4: the apples-to-apples uncertainty comparison between the occasion-level
# (kappa/Pi) and `iov_lumped` representations, smoke slice (20 replicates — matches
# calibration-ladder-smoke's own convention). On demand, not part of `just validation`, same
# rationale as every other Monte Carlo study here. Wilson-interval coverage is gated at this
# scale; the empirical-SD-vs-SE ratio is reported only (too noisy to gate at n=20).
iov-lumped-uncertainty-comparison-smoke:
    cargo run -q --release -p mantra-fit --example iov_lumped_uncertainty_comparison -- --replicates 20 --seed 20260917 --output validation/iov_lumped_eta/reports/uncertainty_comparison_smoke.json
    python3 validation/scripts/verify_iov_lumped_uncertainty_comparison.py . --mode smoke

# Full-scale run (issue #183 round 4): 150 replicates gives a Wilson 95% CI half-width of ~3.6%
# on coverage at p=0.95 — a defensible precision for a decision-gate claim without the ~10x cost
# of matching calibration-ladder's own n=500 (this fixture's own per-replicate cost, ~1s for all
# three arms combined in-process, makes even n=500 practical, but 150 already resolves the open
# question — see validation/iov_lumped_eta/README.md's Round 4 section).
iov-lumped-uncertainty-comparison:
    cargo run -q --release -p mantra-fit --example iov_lumped_uncertainty_comparison -- --replicates 150 --seed 20260917 --output validation/iov_lumped_eta/reports/uncertainty_comparison_full.json
    python3 validation/scripts/verify_iov_lumped_uncertainty_comparison.py . --mode full

# Issue #103: the network-gradient scaling study as validation/neural_fit_scaling/predeclared.json
# declares it: the network_reverse, forward-jet and full-closure gradients at 31, 63, 261 and 977
# network weights, then lbfgs fits on network_reverse against the full closure. About an hour; run
# it on a clean tree (`just on-demand neural-fit-scaling`) and commit the report.
neural-fit-scaling:
    cargo build --release -p mantra-cli
    cargo build --release -p mantra-fit --example neural_gradient_scaling
    python3 validation/scripts/neural_fit_scaling_evidence.py
    python3 validation/scripts/render_neural_fit_scaling.py .

# Issue #462: where SAEM's time goes on a neural ODE with an effect on every weight, before and after
# its cost work, beside nlmixr2's SAEM (R with nlmixr2, macOS `sample`). Reads the earlier release
# `mantra` from target/saem-before (built at 1f82b4f07; the page says how). One fit at a time, about
# 50 minutes; leave the machine alone.
saem-time:
    cargo build --release -p mantra-cli --bin mantra
    python3 validation/scripts/saem_time_evidence.py --mode full --before target/saem-before/target/release/mantra
    python3 validation/scripts/render_saem_time.py .

# Issue #455: the contracted adjoint against every existing gradient route for a neural ODE, as
# validation/contracted_adjoint/protocol.json declares it: agreement, time by weights and random
# effects, memory and the go rule. Built with the `heavy` profile. Run it on a clean tree
# (`just on-demand contracted-adjoint`) and commit the report. `--preview` is a reduced look into
# target/.
contracted-adjoint:
    cargo build --profile heavy -p mantra-kernel-jit --example contracted_adjoint_cost
    python3 validation/scripts/contracted_adjoint_evidence.py
    python3 validation/scripts/render_contracted_adjoint.py .

# Issue #502: the contracted adjoint at 7, 8, 12 and 16 random effects, as
# validation/contracted_adjoint_width/protocol.json declares it: agreement with the same stepper's forward
# route, time, memory and stack by width and network size, whole fits on eight subjects, and the widths
# compiled before against the earlier build's bytes. Reads the two build records of
# validation/scripts/contracted_adjoint_width_build.sh from target/. About two hours; `--preview` is a
# reduced look into target/.
contracted-adjoint-width:
    cargo build --profile heavy -p mantra-kernel-jit --example contracted_adjoint_cost
    cargo build --profile heavy -p mantra-cli
    python3 validation/scripts/contracted_adjoint_width_evidence.py
    python3 validation/scripts/render_contracted_adjoint_width.py .

# Issue #502: the study's three whole fits again, by themselves (about 20 minutes), into
# reports/contracted_adjoint_width_fits.json. The study's 8-effect fit was lost to a closing evaluation; a
# fit now ends at the point before such a step. Run on a clean tree (`just on-demand contracted-adjoint-width-fits`).
contracted-adjoint-width-fits:
    cargo build --profile heavy -p mantra-cli
    python3 validation/scripts/contracted_adjoint_width_evidence.py --fits
    python3 validation/scripts/render_contracted_adjoint_width.py .

# Issue #455: the observed Laplace Hessian by the contracted adjoint against the exact existing routes and
# differences, as validation/contracted_curvature/protocol.json declares it. Each existing route's process ends
# itself at 8 GiB. Run on a clean tree (`just on-demand contracted-curvature`) and commit the report.
contracted-curvature:
    cargo build --profile heavy -p mantra-kernel-jit --example contracted_adjoint_cost
    python3 validation/scripts/contracted_curvature_evidence.py
    python3 validation/scripts/render_contracted_curvature.py .

# Issue #455: one trust-region iteration by the contracted Hessian and by the forward one (about 5 minutes and 4 GiB).
# The page reads this report and `contracted-curvature`'s: run this first, or `just render` after it.
contracted-curvature-trust-region:
    cargo build --profile heavy -p mantra-cli
    python3 validation/scripts/contracted_curvature_evidence.py --trust-region

# Issue #455: whole `rtr` fits of the same two conventional ODE models by the contracted Hessian and the forward
# routes, under the Riemannian and the conventional trust-region step, one thread (about 2 minutes).
contracted-curvature-conventional:
    cargo build --profile heavy -p mantra-cli
    python3 validation/scripts/contracted_curvature_conventional.py .
    python3 validation/scripts/render_contracted_curvature.py .

# Issue #455: whole fits of two conventional ODE models under the contracted adjoint and the other gradient routes,
# one thread, beside FeRx in the same sitting (about 5 minutes; needs the FeRx harness built and a quiet machine).
contracted-adjoint-conventional:
    cargo build --release -p mantra-cli
    python3 validation/scripts/contracted_adjoint_conventional.py .
    python3 validation/scripts/render_contracted_adjoint.py .

# Issue #103: the in-RHS scaling study as validation/neural_fit_scaling/predeclared_in_rhs.json declares
# it: networks reading the state inside a generic_ode right-hand side, the network_forward gradient
# against the forward-jet adjoint and the full closure at 33, 67, 265 and 981 weights, then lbfgs fits.
# About 3.5 hours; run it on a clean tree (`just on-demand neural-fit-scaling-in-rhs`) and commit the
# report. `python3 validation/scripts/neural_fit_scaling_evidence.py --in-rhs --preview` is a reduced
# look into target/.
neural-fit-scaling-in-rhs:
    cargo build --release -p mantra-cli
    cargo build --release -p mantra-fit --example neural_gradient_scaling
    python3 validation/scripts/neural_fit_scaling_evidence.py --in-rhs
    python3 validation/scripts/render_neural_fit_scaling.py .

# Issue #103: after the in-RHS study, validation/neural_fit_scaling/predeclared_in_rhs_rerun.json: the
# arms its per-process budget stopped, under a budget per evaluation (about 1.2 hours), and its i33
# gradients compared pairwise from that run's checkpoint in target/ (so on the machine that ran it).
neural-fit-scaling-in-rhs-rerun:
    cargo build --release -p mantra-cli
    cargo build --release -p mantra-fit --example neural_gradient_scaling
    python3 validation/scripts/neural_fit_scaling_evidence.py --in-rhs-stepper-gaps
    python3 validation/scripts/neural_fit_scaling_evidence.py --in-rhs-rerun
    python3 validation/scripts/render_neural_fit_scaling.py .

# Issue #103: whether fitted covariate networks' intervals are calibrated, as
# validation/neural_calibration/predeclared.json declares it: 100 simulated data sets, 40 of them
# subject-bootstrapped 40 times, network and mechanistic fits four at a time (about two to three
# hours); `python3 validation/scripts/neural_calibration_evidence.py --preview` is a reduced look into target/.
neural-calibration:
    cargo build --release -p mantra-cli
    python3 validation/scripts/neural_calibration_evidence.py
    python3 validation/scripts/render_neural_calibration.py .

# Issue #103: a fitted covariate network in the scenarios the other studies left out, as
# validation/neural_scenarios/predeclared.json declares it (hand-written network, poor starts, a nearly
# zero variance, CRCL extrapolation, a nonlinear-ODE bottleneck) and Stage A of the roughness-penalty
# question (bias by penalty and width). About 1.5 to 2 hours; `--preview` is a reduced look into target/.
neural-scenarios:
    cargo build --release -p mantra-cli
    python3 validation/scripts/neural_scenarios_evidence.py
    python3 validation/scripts/render_neural_scenarios.py .

# Issue #103: Stage B of the roughness-penalty question, as validation/neural_roughness/predeclared.json
# declares it: the learned curve's bias and spread under the network_roughness prior factor, by tau and
# width, beside the mechanistic model and the weight penalty. About an hour; `--preview` is a reduced
# look into target/.
neural-roughness:
    cargo build --release -p mantra-cli
    python3 validation/scripts/neural_roughness_evidence.py
    python3 validation/scripts/render_neural_roughness.py .

# Issue #103: what fitted networks predict, as validation/neural_prediction/predeclared.json declares
# it: a covariate network against the truth by initialization, penalty, sample size and variability,
# and a network in a generic_ode right-hand side with held-out and extrapolation predictions. About
# two hours; run it on a clean tree (`just on-demand neural-prediction`) and commit the report.
# `python3 validation/scripts/neural_prediction_evidence.py --preview` is a reduced look into target/.
neural-prediction:
    cargo build --release -p mantra-cli
    python3 validation/scripts/neural_prediction_evidence.py
    python3 validation/scripts/render_neural_prediction.py .

# Issue #103: the prediction study's covariate and dynamics networks refitted by rtr, joint-simultaneous,
# bfgs and rbfgs (validation/neural_prediction/predeclared_optimizers.json); needs the recorded study's report.
neural-prediction-optimizers:
    cargo build --release -p mantra-cli
    python3 validation/scripts/neural_prediction_evidence.py --optimizers
    python3 validation/scripts/render_neural_prediction.py .

# Issue #103: why the comparison's short-stopped joint-simultaneous covariate fits stopped (each refitted,
# its objective asserted equal to the recorded one, the last iterations' rejection reasons recorded).
neural-prediction-joint-stops:
    cargo build --release -p mantra-cli
    python3 validation/scripts/neural_prediction_evidence.py --joint-stops
    python3 validation/scripts/render_neural_prediction.py .

# Issue #448: the published neural ODE benchmark's equation checks and short fits (about 15 minutes; needs R with
# nlmixr2). It scores no held-out subject. Arm B's pilot
# section needs `--baaz-work DIR --baaz-run DIR`, from neural_published_baaz.py.
neural-published-smoke *args:
    cargo build --release -p mantra-cli
    python3 validation/scripts/neural_published_evidence.py --mode smoke {{args}}
    python3 validation/scripts/render_neural_published.py .

# Issue #448: the study itself, ten splits of theophylline fitted in MANTRA and nlmixr2 and scored on held-out subjects
# (about 4 hours; needs R with nlmixr2). `--baaz-run DIR` adds arm B from its finished run directory;
# with `--only-baaz` it leaves the recorded arm A as it is.
neural-published *args:
    cargo build --release -p mantra-cli
    python3 validation/scripts/neural_published_evidence.py --mode full --workers 3 {{args}}
    python3 validation/scripts/render_neural_published.py . --mode full

# Issue #448: the residual prior on ten new splits (about 1 h 50 min; needs R with nlmixr2). The rest of the report
# stays as recorded.
neural-published-confirmation:
    cargo build --release -p mantra-cli
    python3 validation/scripts/neural_published_evidence.py --mode full --only confirmation --workers 3
    python3 validation/scripts/render_neural_published.py . --mode full

# Issue #448: arm A's conditional Hessians, three starts on three splits and each fit's peak memory (about 2.5 h on
# macOS; needs R with nlmixr2). The rest of the report stays as recorded.
neural-published-additions:
    cargo build --release -p mantra-cli
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 validation/scripts/neural_published_evidence.py --mode full --only additions --workers 3
    python3 validation/scripts/render_neural_published.py . --mode full

# Issue #448: a two-compartment model on arm B's 100 splits (under a minute; needs R for the data).
neural-published-conventional:
    cargo build --release -p mantra-cli
    python3 validation/scripts/neural_published_evidence.py --mode full --only conventional --workers 4
    python3 validation/scripts/render_neural_published.py . --mode full

# Issues #55 and #177: every way to fit a neural ODE with random effects, a few steps each (about 3 minutes; needs R
# for the Theoph data).
neural-inference-smoke *args:
    cargo build --release -p mantra-cli
    python3 validation/scripts/neural_inference_evidence.py --mode smoke {{args}}
    python3 validation/scripts/render_neural_inference.py .

# Issues #55 and #177: the comparison itself, simulated data sets with a known elimination and six theophylline splits
# (hours; needs R, and the recorded neural_published report).
neural-inference *args:
    cargo build --release -p mantra-cli
    python3 validation/scripts/neural_inference_evidence.py --mode full {{args}}
    python3 validation/scripts/render_neural_inference.py . --mode full

# Issue #177: what the LaplaceContinuous gradient loses when the conditional modes are held fixed.
# The frozen-mode ablation with a few steps of each fit (about 2 minutes).
neural-frozen-mode-smoke *args:
    cargo build --profile heavy -p mantra-fit --example frozen_mode_ablation
    python3 validation/scripts/neural_frozen_mode_evidence.py --mode smoke {{args}}
    python3 validation/scripts/render_neural_inference.py . --mode smoke --only frozen-mode

# The frozen-mode ablation as predeclared_frozen_mode.json declares it (about 9 minutes).
neural-frozen-mode *args:
    cargo build --profile heavy -p mantra-fit --example frozen_mode_ablation
    python3 validation/scripts/neural_frozen_mode_evidence.py --mode full {{args}}
    python3 validation/scripts/render_neural_inference.py . --mode full --only frozen-mode

# Issue #488: what an amortized encoder reads, and a frozen read against exact posteriors, a few steps of each fit.
neural-parallax-smoke *args:
    cargo build --release -p mantra-cli
    python3 validation/scripts/neural_parallax_evidence.py --mode smoke {{args}}
    python3 validation/scripts/render_neural_inference.py . --mode smoke --only parallax

# The same as predeclared_parallax.json declares it.
neural-parallax *args:
    cargo build --release -p mantra-cli
    python3 validation/scripts/neural_parallax_evidence.py --mode full {{args}}
    python3 validation/scripts/render_neural_inference.py . --mode full --only parallax
    python3 validation/scripts/verify_neural_parallax.py .

# Issue #337: one uncertain correction of an ODE shared by the population, two data sets a scenario.
gp-flow-geometry-smoke *args:
    cargo build --release -p mantra-fit --example gp_flow_geometry
    python3 validation/scripts/gp_flow_geometry_evidence.py --mode smoke {{args}}
    python3 validation/scripts/render_gp_flow_geometry.py . --mode smoke

# The same as protocol.json declares it.
gp-flow-geometry *args:
    cargo build --release -p mantra-fit --example gp_flow_geometry
    python3 validation/scripts/gp_flow_geometry_evidence.py --mode full {{args}}
    python3 validation/scripts/gp_flow_geometry_tail_check.py
    python3 validation/scripts/render_gp_flow_geometry.py . --mode full
    python3 validation/scripts/verify_gp_flow_geometry.py .

# Full 4-tier (D=5,8,11,13) x 8-optimizer sweep plus peak-heap memory profiling (issue #75).
# `just validation` runs a reduced --tiers 1,2 smoke slice inline instead (issue #168) — this is
# the on-demand full study, run manually when the benchmark or its underlying optimizers change.
optimizer-scaling:
    python3 validation/scripts/generate_optimizer_scaling_study.py .
    cargo run -q --release -p mantra-fit --example optimizer_scaling_benchmark -- --tiers 1,2,3,4 --output validation/optimizer_scaling/reports/optimizer_scaling_benchmark.json
    cargo run -q --release -p mantra-fit --features memory-benchmark --example optimizer_scaling_benchmark -- --tiers 1,2,3,4 --output validation/optimizer_scaling/reports/optimizer_scaling_benchmark.json
    python3 validation/scripts/merge_benchmark_memory.py .
    python3 validation/scripts/verify_optimizer_scaling.py . --mode full
    python3 validation/scripts/plot_optimizer_scaling.py . --mode full

# Calibration ladder smoke slice (issue #10): 20 replicates/tier for Tiers 0/1/2, 5 for Tier 6.
# Used to run inside `just validation` on every commit; pulled out on-demand (same rationale as
# validation-large-scale/optimizer-scaling) until Tier 6's non-convergence (#133) is fixed and its
# pass/fail thresholds are recalibrated against real accuracy expectations rather than the current
# loose regression-guard bounds — see verify_calibration_ladder.py's THRESHOLDS/check_* comments.
calibration-ladder-smoke:
    python3 validation/scripts/generate_calibration_ladder_events.py .
    cargo run -q --release -p mantra-fit --example calibration_ladder -- --replicates 20 --tier6-replicates 5 --seed 20260910 --dataset-label smoke --output validation/calibration_ladder/reports/calibration_ladder_smoke.json
    python3 validation/scripts/verify_calibration_ladder.py . --mode smoke
    python3 validation/scripts/plot_calibration_ladder.py . --mode smoke

# Issue #21 round 2, step 4: the same smoke slice, fit with `fit_joint_simultaneous_experimental`
# (Laplace-at-eta merit, conditional-mode init, SR1 secant log-determinant curvature,
# Levenberg-Marquardt step control) instead of `Rtr`, at the same seed so it is fit to the exact
# same simulated datasets as `calibration-ladder-smoke`. Paired comparison via
# `compare_calibration_ladder_arms.py`; on-demand only, like the RTR smoke target itself.
calibration-ladder-joint-simultaneous-smoke:
    python3 validation/scripts/generate_calibration_ladder_events.py .
    cargo run -q --release -p mantra-fit --example calibration_ladder -- --replicates 20 --tier6-replicates 5 --seed 20260910 --population-optimizer joint-simultaneous --dataset-label smoke --output validation/calibration_ladder/reports/calibration_ladder_joint_simultaneous_smoke.json
    python3 validation/scripts/verify_calibration_ladder.py . --mode smoke --report validation/calibration_ladder/reports/calibration_ladder_joint_simultaneous_smoke.json
    python3 validation/scripts/compare_calibration_ladder_arms.py . --rtr-report validation/calibration_ladder/reports/calibration_ladder_smoke.json --joint-report validation/calibration_ladder/reports/calibration_ladder_joint_simultaneous_smoke.json --output validation/calibration_ladder/reports/joint_simultaneous_comparison_smoke.json --plot

# Full Monte Carlo G1 calibration ladder study (issue #10): 500 replicates/tier for Tiers 0/1/2
# (a ~1.9pp 95% CI half-width on coverage), 30 for Tier 6 (its generic_ode Michaelis-Menten
# eta-mode search costs materially more per replicate — see validation/calibration_ladder/README.md).
# Deliberately not part of `just validation` (same rationale as validation-large-scale/
# optimizer-scaling): this is the on-demand full study, not the every-commit smoke slice.
calibration-ladder:
    python3 validation/scripts/generate_calibration_ladder_events.py .
    cargo run -q --release -p mantra-fit --example calibration_ladder -- --replicates 500 --tier6-replicates 30 --seed 20260910 --dataset-label full --output validation/calibration_ladder/reports/calibration_ladder_full.json
    python3 validation/scripts/verify_calibration_ladder.py . --mode full
    python3 validation/scripts/plot_calibration_ladder.py . --mode full

# Issue #21 round 2, step 4: the full-scale joint-simultaneous arm (hours; on demand only, after
# `calibration-ladder-joint-simultaneous-smoke` looks sane). Same seed as `calibration-ladder`, so
# it is paired against `calibration_ladder_full.json` replicate-for-replicate.
calibration-ladder-joint-simultaneous:
    python3 validation/scripts/generate_calibration_ladder_events.py .
    cargo run -q --release -p mantra-fit --example calibration_ladder -- --replicates 500 --tier6-replicates 30 --seed 20260910 --population-optimizer joint-simultaneous --dataset-label full --output validation/calibration_ladder/reports/calibration_ladder_joint_simultaneous_full.json
    python3 validation/scripts/verify_calibration_ladder.py . --mode full --report validation/calibration_ladder/reports/calibration_ladder_joint_simultaneous_full.json
    python3 validation/scripts/compare_calibration_ladder_arms.py . --rtr-report validation/calibration_ladder/reports/calibration_ladder_full.json --joint-report validation/calibration_ladder/reports/calibration_ladder_joint_simultaneous_full.json --output validation/calibration_ladder/reports/joint_simultaneous_comparison_full.json --plot

# Fitted-point optimum audit of the full calibration ladder (issue #162): Tier 0 against its exact
# closed-form ML/observed-information oracle; Tiers 1/2 multi-start (NaturalGradient + Rtr) refits
# of every harness replicate, NLL at truth, and coverage rescored at the best-found optimum. Reads
# calibration_ladder_full.json/datasets, so run after `just calibration-ladder`. On demand only.
calibration-ladder-optimum-audit:
    python3 validation/scripts/audit_calibration_optimum_tier0.py .
    cargo run -q --release -p mantra-fit --example calibration_ladder_optimum_audit -- --tiers 1,2,6 --output validation/calibration_ladder/reports/optimum_audit_full.json
    python3 validation/scripts/analyze_calibration_optimum_audit.py . --output validation/calibration_ladder/reports/optimum_audit_full_summary.json

# Design-scaling / pooled-bias sweep for #162: is a tier's likelihood-ratio calibration and
# per-parameter SD-vs-reported-SE ratio a finite-sample artifact that shrinks with subject count,
# or a persistent property? Tier 0 has a closed-form counterpart baked into
# audit_calibration_optimum_tier0.py's pooled_bias/design_scaling_curve. On demand only — the
# Tier 6 run uses fewer base replicates (its generic_ode fits cost much more per subject).
calibration-ladder-design-scaling:
    cargo run -q --release -p mantra-fit --example calibration_ladder_design_scaling -- --tiers 1,2 --replicates 496 --scales 1,2,4,8,16 --output validation/calibration_ladder/reports/design_scaling_full.json
    cargo run -q --release -p mantra-fit --example calibration_ladder_design_scaling -- --tiers 6 --replicates 64 --scales 1,2,4,8,16 --output validation/calibration_ladder/reports/design_scaling_tier6.json
    python3 validation/scripts/analyze_design_scaling.py . --output validation/calibration_ladder/reports/design_scaling_summary.json

# Regenerates validation/profiling/assets/*.svg and validation/profiling/reports/*.json
# via pprof/flamegraph sampling (issue #90) of the large_scale closure-heavy
# fit phase and optimizer_scaling tier4 (D=13). Exploratory investigation, not
# a correctness/scientific-invariant gate — deliberately not part of
# `just validation` (same rationale as validation-solver-spike-plots; see
# validation/profiling/README.md).
profile-large-scale:
    cargo run -q --profile profiling -p mantra-fit --example profile_large_scale

profile-optimizer-scaling-tier4:
    cargo run -q --profile profiling -p mantra-fit --example profile_optimizer_scaling_tier4

profile-parallel-closure:
    cargo run -q --profile profiling -p mantra-fit --example profile_parallel_closure

# Issue #136 decision-gate profiling round 1: pprof self-time share of per-RHS-call BTreeMap
# construction/tree-walk expression evaluation, plus telemetry-derived call-count and allocation
# figures, on the Tier 6 generic_ode fixture #136 itself names. Purely diagnostic, no production
# code changes. Exploratory investigation, not a correctness/scientific-invariant gate —
# deliberately not part of `just validation`. See validation/generic_ode_tape_evaluator/README.md.
generic-ode-tape-evaluator-profile:
    cargo run -q --profile profiling -p mantra-fit --example profile_generic_ode_tape
    cargo run -q --release -p mantra-fit --example generic_ode_tape_evaluator_allocations
    python3 validation/scripts/plot_generic_ode_tape_evaluator.py .

higher-order-dual-scaling:
    cargo run -q --release -p mantra-model --example higher_order_dual_scaling
    python3 validation/scripts/verify_higher_order_dual_scaling.py .

# Where a generic_ode fit spends its time (issue #253): solver telemetry plus a sampled profile of one fit.
# macOS `sample(1)`; exploratory, deliberately not part of `just validation`.
generic-ode-speed-profile:
    cargo build --profile profiling -p mantra-cli
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/generic_ode_speed_profile.py .

# landed build in target/release; baseline = a release mantra built from the commit before the noise-aware line search
generic-ode-mode-search baseline case='warfarin_ode_laplace':
    cargo build --release -p mantra-cli
    python3 validation/scripts/generic_ode_speed_mode_search.py . {{case}} --baseline-binary {{baseline}}

generic-ode-width-sweep:
    cargo run --release -p mantra-fit --example higher_order_width_sweep_benchmark

# Issue #251: accuracy and cost of every generic_ode stepper (stepper default). On-demand: the grid is ~40 min cold
# (stiff rungs hit per-arm caps) and the fit-cost run ~25 min; neither is part of `just validation`.
generic-ode-stepper-grid:
    cargo build --release -p mantra-api --example generic_ode_stepper_grid
    python3 validation/scripts/generic_ode_stepper_grid.py .

generic-ode-mode-accuracy:
    cargo build --release -p mantra-api --example ferx_fixed_point
    python3 validation/scripts/generic_ode_mode_accuracy.py .

generic-ode-stepper-fit-cost:
    cargo build --release -p mantra-cli
    python3 validation/scripts/generic_ode_stepper_fit_cost.py .

generic-ode-stepper-default-report:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_generic_ode_stepper_default.py .
    python3 validation/scripts/write_generic_ode_stepper_default_readme.py .

generic-ode-speed-plots:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/generic_ode_speed_plots.py .

# Issue #256: tables and plots from the checked-in FeRx-instrumentation, profile and derivative-tolerance reports. The
# measurements themselves are on-demand (they need the patched FeRx build and experiments/derivative_atol.patch); see
# validation/generic_ode_speed/README.md section 5.
generic-ode-gap-256-report:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/generic_ode_gap_256.py .

# Issue #256, gate D stage 1: bitwise invariance and wall time against a release `mantra` built from 27727328 (see the script's
# docstring), then the tables and plot. On-demand; the report recipe alone regenerates the tables from the checked-in reports.
generic-ode-stage1-256-invariance baseline:
    cargo build --release -p mantra-cli
    python3 validation/scripts/generic_ode_stage1_invariance.py . {{baseline}} target/release/mantra
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/generic_ode_stage1_256_report.py .

generic-ode-stage1-256-report:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/generic_ode_stage1_256_report.py .

# Issue #256, gate D stage 2: tables and plot for the fixed-width second-order jets from the checked-in reports, and the on-demand
# tape microbenchmark (dynamic vs fixed width) on one model template.
generic-ode-stage2-256-report:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/generic_ode_stage1_256_report.py . --stage 2

fixed-jet-tape-bench case='warfarin_ode_laplace':
    cargo run --release -p mantra-model --example fixed_jet_tape_bench -- validation/ferx/cases/{{case}}/mantra/model.template.json

# Issue #256, gate D stage 2c: tables and plot for the unrolled higher-order product kernels, from the checked-in reports.
generic-ode-stage2c-256-report:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/generic_ode_stage1_256_report.py . --stage 3

# Issue #256, gate D stage 3: one width-d tape pass for the first-order sensitivity matrix against d width-1 passes (bitwise-checked).
first-order-sens-tape-bench case='warfarin_ode_laplace':
    cargo run --release -p mantra-model --example first_order_sens_tape_bench -- validation/ferx/cases/{{case}}/mantra/model.template.json

# Issue #256, gate D stage 3: tables and plots from the checked-in reports (invariance, profiles, first-order closure attribution).
generic-ode-stage3-256-report:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/generic_ode_stage1_256_report.py . --stage 4

# Issue #256, gate D stage 3: attribute first-order tape passes to rhs / jac / sens from raw sample(1) output of `rtr` fits
# (generic_ode_speed_profile.py --keep-sample FILE); e.g. `just generic-ode-first-order-closures mytag "label" warfarin_ode_laplace=a.txt mm_oral_ode=b.txt`.
generic-ode-first-order-closures tag label *samples:
    python3 validation/scripts/generic_ode_first_order_closures.py . {{tag}} "{{label}}" {{samples}}

# Issue #256, gate D stage 4: dense-Jacobian J.s against d width-1 JVP passes (unit columns and the fused pass are bitwise-checked).
first-order-jac-bench case='warfarin_ode_laplace':
    cargo run --release -p mantra-model --example first_order_jac_bench -- validation/ferx/cases/{{case}}/mantra/model.template.json

# Issue #256, gate D stage 4: tables and plots from the checked-in dense-Jacobian reports (rebuilds them; runs no fits).
generic-ode-dense-jacobian-256-report:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/generic_ode_dense_jacobian_256.py . unused unused --tables-only

# Gate C of #256: rebuild the derivative-atol-factor tables and plots from the committed report (no fits); the fits need two binaries, see the script header.
generic-ode-deriv-atol-default-256-report:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/generic_ode_deriv_atol_default_256.py . unused --tables-only

# On demand (issues #187, #219, #220, #221): the categorical, series-backed categorical and marker
# covariate recovery stories of validation/categorical_covariates/README.md. Simulates the four
# 60-subject populations, then fits each aware model (200 affine uncertainty draws) and its naive or
# wrong-imputation control (no uncertainty) through the default `rtr`. Writes all 8 files under
# reports/. Runtime is not recorded in the README. The commands are the README's "Reproducing"
# section; each report's recorded optimizer (`rtr`), uncertainty request (200 draws, seed 20260908,
# the default) and `uncertainty: null` on the naive fits agree with them. generate_fixture.py
# re-simulates fixtures/ through the current CLI. Run it on a clean tree and commit the reports.
categorical-covariates:
    python3 validation/categorical_covariates/generate_fixture.py .
    cargo run -q --release -p mantra-cli -- fit validation/categorical_covariates/fixtures/initial_sex_categorical_ocl.model.json validation/categorical_covariates/fixtures/population_sex.events.json --max-iterations 200 --uncertainty-draws 200 --output validation/categorical_covariates/reports/fit_sex_categorical_ocl.json
    cargo run -q --release -p mantra-cli -- fit validation/categorical_covariates/fixtures/initial_sex_naive_ocl.model.json validation/categorical_covariates/fixtures/population_sex.events.json --max-iterations 200 --no-uncertainty --output validation/categorical_covariates/reports/fit_sex_naive_ocl.json
    cargo run -q --release -p mantra-cli -- fit validation/categorical_covariates/fixtures/initial_marker_aware.model.json validation/categorical_covariates/fixtures/population_marker.events.json --max-iterations 200 --uncertainty-draws 200 --output validation/categorical_covariates/reports/fit_marker_aware.json
    cargo run -q --release -p mantra-cli -- fit validation/categorical_covariates/fixtures/initial_marker_naive.model.json validation/categorical_covariates/fixtures/population_marker.events.json --max-iterations 200 --no-uncertainty --output validation/categorical_covariates/reports/fit_marker_naive.json
    cargo run -q --release -p mantra-cli -- fit validation/categorical_covariates/fixtures/initial_sex_categorical_generic_ode.model.json validation/categorical_covariates/fixtures/population_sex_generic_ode.events.json --max-iterations 200 --uncertainty-draws 200 --output validation/categorical_covariates/reports/fit_sex_categorical_generic_ode.json
    cargo run -q --release -p mantra-cli -- fit validation/categorical_covariates/fixtures/initial_sex_naive_generic_ode.model.json validation/categorical_covariates/fixtures/population_sex_generic_ode.events.json --max-iterations 200 --no-uncertainty --output validation/categorical_covariates/reports/fit_sex_naive_generic_ode.json
    cargo run -q --release -p mantra-cli -- fit validation/categorical_covariates/fixtures/initial_form_step_forward.model.json validation/categorical_covariates/fixtures/population_form.events.json --max-iterations 200 --uncertainty-draws 200 --output validation/categorical_covariates/reports/fit_form_step_forward.json
    cargo run -q --release -p mantra-cli -- fit validation/categorical_covariates/fixtures/initial_form_step_backward.model.json validation/categorical_covariates/fixtures/population_form.events.json --max-iterations 200 --uncertainty-draws 200 --output validation/categorical_covariates/reports/fit_form_step_backward.json

# Issue #129 research question 2: the matrix-free directional mixed partial `Hηη · Dη̂[v] =
# -Qηθ_fixed · v` against the dense joint Hessian, the production IFT closure and a
# finite-difference oracle, plus the fixed-effect-dimension benchmark. Exploratory spike, not a
# scientific-invariant gate. On demand. The example writes its one report,
# reports/conditional_mode_directional_oracle_validation.json, itself (README "Method"). Runtime
# is not recorded; the benchmark's dense Hessian alone reaches about 3.5 s at the top of its sweep.
conditional-mode-directional-spike:
    cargo run -q --release -p mantra-fit --example conditional_mode_directional_oracle_validation

# On demand (issue #186): Omega covariance replication (`same`) for tied random effects,
# validation/covariance_replication/README.md "Regenerating". Fits the tied and untied models with
# `rtr` and reports expected-block-product uncertainty for both. Then the cross-check at the true
# point: `fit_tied_at_truth.json` is a FitResult put together by hand from truth.model.json's
# `scientific_model` and an `evaluate-population` at truth, with `converged: false`, no iterations
# and optimizer `external_evaluate_population_at_truth`. The inline python3 builds the same
# document; the README describes this step only in prose. Field for field, the checked-in report
# is truth.model.json's `scientific_model` plus the evaluation's own fields, with no `source`
# stamp. The current CLI adds that stamp, so the step drops it. Fed the checked-in report's own
# `population_evaluation`, the step writes that report back byte for byte. Writes all 6 files
# under reports/. Runtime is not recorded.
covariance-replication:
    python3 validation/covariance_replication/generate_fixture.py .
    cargo run -q --release -p mantra-cli -- fit validation/covariance_replication/fixtures/initial_untied.model.json validation/covariance_replication/fixtures/population.events.json --optimizer rtr --max-iterations 200 --output validation/covariance_replication/reports/fit_untied.json
    cargo run -q --release -p mantra-cli -- fit validation/covariance_replication/fixtures/initial.model.json validation/covariance_replication/fixtures/population.events.json --optimizer rtr --max-iterations 200 --output validation/covariance_replication/reports/fit_tied.json
    cargo run -q --release -p mantra-cli -- uncertainty validation/covariance_replication/fixtures/initial.model.json validation/covariance_replication/fixtures/population.events.json --fit-result validation/covariance_replication/reports/fit_tied.json --request validation/covariance_replication/fixtures/expected_block_product.uncertainty-request.json --output validation/covariance_replication/reports/uncertainty_tied_fit.json
    cargo run -q --release -p mantra-cli -- uncertainty validation/covariance_replication/fixtures/initial_untied.model.json validation/covariance_replication/fixtures/population.events.json --fit-result validation/covariance_replication/reports/fit_untied.json --request validation/covariance_replication/fixtures/expected_block_product.uncertainty-request.json --output validation/covariance_replication/reports/uncertainty_untied_fit.json
    cargo run -q --release -p mantra-cli -- evaluate-population validation/covariance_replication/fixtures/truth.model.json validation/covariance_replication/fixtures/population.events.json --output /tmp/tied_pop_eval.json
    python3 -c "import json; t = json.load(open('validation/covariance_replication/fixtures/truth.model.json')); e = json.load(open('/tmp/tied_pop_eval.json')); e.pop('source', None); r = {'optimizer': 'external_evaluate_population_at_truth', 'metric': 'n/a (not fit -- see validation/covariance_replication/README.md)', 'model': t['scientific_model'], 'objective': e['objective'], 'converged': False, 'iterations': [], 'uncertainty': None, 'boundary_diagnostics': [], 'diagnostics': None, 'population_evaluation': e}; open('validation/covariance_replication/reports/fit_tied_at_truth.json', 'w').write(json.dumps(r, indent=2, ensure_ascii=False))"
    cargo run -q --release -p mantra-cli -- uncertainty validation/covariance_replication/fixtures/truth.model.json validation/covariance_replication/fixtures/population.events.json --fit-result validation/covariance_replication/reports/fit_tied_at_truth.json --request validation/covariance_replication/fixtures/expected_block_product.uncertainty-request.json --output validation/covariance_replication/reports/uncertainty_tied_at_truth.json

# Issue #60 Stage 2 spike: a series-change breakpoint as a per-segment reseed of value and
# derivatives, checked against a hand-derived closed form, central finite differences and a
# never-updated negative control. Exploratory, not part of `just validation`. On demand. The
# example writes reports/covariate_series_breakpoint_spike.json and the plot script writes the
# README figure, assets/covariate-series-breakpoint-spike.{png,svg} (README "Reproduce with").
# Runtime is not recorded.
covariate-series-breakpoint-spike:
    cargo run -q --release -p mantra-engine --example covariate_series_breakpoint_spike
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_covariate_series_breakpoint_spike.py .

# On demand (issue #60 Stage 1): a time-invariant covariate (allometric weight on CL) against an
# independently reduced naive model, validation/covariates/README.md "Reproducing". Simulates the
# 60-subject population, then fits the covariate model (200 affine uncertainty draws) and the
# naive model (no uncertainty) through the default `rtr`. Writes both files under reports/.
# Runtime is not recorded. generate_fixture.py re-simulates fixtures/ through the current CLI.
covariates:
    python3 validation/covariates/generate_fixture.py .
    cargo run -q --release -p mantra-cli -- fit validation/covariates/fixtures/initial_covariate.model.json validation/covariates/fixtures/population.events.json --max-iterations 200 --uncertainty-draws 200 --output validation/covariates/reports/fit_covariate.json
    cargo run -q --release -p mantra-cli -- fit validation/covariates/fixtures/initial_naive.model.json validation/covariates/fixtures/population.events.json --max-iterations 200 --no-uncertainty --output validation/covariates/reports/fit_naive.json

# On demand (issues #60 Stages 2-3, #215, #217): time-varying (series-backed) covariates and
# declared imputation, validation/covariates_time_varying/README.md "Reproducing". generate_fixture.py
# is the whole study: it writes the fixtures, runs every CLI command itself (through
# `cargo run -q --release -p mantra-cli`) and writes all 10 files under reports/. That is
# oracle_check.json and stage3_oracle_check.json (simulate against closed forms),
# fit_series_aware.json (200 draws), fit_naive_baseline.json, and fit_step_forward,
# fit_step_backward and fit_smooth (one_compartment_linear, no uncertainty). The generic_ode part
# is evaluate_population_generic_ode_damped_newton.json and fit_generic_ode_smooth_{damped_newton,
# fisher_scoring}.json (`--eta-optimizer`). It deletes its `_*.json` scratch files. The two plot
# scripts draw the README figures, assets/covariates-time-varying.{png,svg} and
# assets/covariates-imputation.{png,svg}. Runtime is not recorded.
covariates-time-varying:
    python3 validation/covariates_time_varying/generate_fixture.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_covariates_time_varying.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/plot_covariates_imputation.py .

# Issue #138 IFT predictor-corrector eta warm start: the Tier 6 calibration-ladder fixture fitted
# with `eta_predictor` off, `AcceptedStep` and `AcceptedStepAndLineSearch` under
# `NaturalGradient`, with telemetry. Exploratory spike, on demand. The example runs both budgets
# itself (30 iterations at the default objective tolerance, 250 at 1e-9), prints its tables and
# writes reports/eta_predictor_spike.json, which the README renders. The issue #141 Monte Carlo sweep is three
# calibration_ladder runs (`--eta-predictor off|accepted-step|accepted-step-and-line-search`, seed
# 20260910) summarized by validation/scripts/summarize_eta_predictor_sweep.py. Those reports live
# in validation/calibration_ladder/reports/, so this recipe does not run the sweep.
ift-predictor-spike:
    cargo run -q --release -p mantra-fit --example eta_predictor_spike
    python3 validation/scripts/render_ift_predictor_spike.py .

# On demand (issue #183, rounds 1-3): the lumped-eta IOV toggle against the occasion carrier,
# validation/iov_lumped_eta/README.md "Reproduction" (round 2) and "Reproduction (round 3
# additions)". Writes these 5 of the 9 files under reports/: fit_occasion.json, fit_iov_lumped.json
# (`joint-simultaneous`), uncertainty_iov_lumped.json (full observed Laplace Hessian, 128 draws
# from the request), fit_iov_lumped_rtr.json (default `rtr`) and
# uncertainty_iov_lumped_expected_block_product.json. Round 4's four files
# (uncertainty_comparison_{smoke,full}.json and their _verification_ files) come from
# `iov-lumped-uncertainty-comparison[-smoke]`. generate_fixture.py re-simulates fixtures/, which
# other studies and examples also read (initial_occasion.model.json among them). Runtime is not
# recorded.
iov-lumped-eta:
    python3 validation/iov_lumped_eta/generate_fixture.py .
    cargo run -q --release -p mantra-cli -- fit validation/iov_lumped_eta/fixtures/initial_occasion.model.json validation/iov_lumped_eta/fixtures/population.events.json --max-iterations 60 --output validation/iov_lumped_eta/reports/fit_occasion.json
    cargo run -q --release -p mantra-cli -- fit validation/iov_lumped_eta/fixtures/initial_iov_lumped.model.json validation/iov_lumped_eta/fixtures/population.events.json --optimizer joint-simultaneous --max-iterations 100 --no-uncertainty --output validation/iov_lumped_eta/reports/fit_iov_lumped.json
    cargo run -q --release -p mantra-cli -- uncertainty validation/iov_lumped_eta/fixtures/initial_iov_lumped.model.json validation/iov_lumped_eta/fixtures/population.events.json --fit-result validation/iov_lumped_eta/reports/fit_iov_lumped.json --request validation/iov_lumped_eta/fixtures/full_observed_laplace_hessian.uncertainty-request.json --output validation/iov_lumped_eta/reports/uncertainty_iov_lumped.json
    cargo run -q --release -p mantra-cli -- fit validation/iov_lumped_eta/fixtures/initial_iov_lumped.model.json validation/iov_lumped_eta/fixtures/population.events.json --max-iterations 100 --no-uncertainty --output validation/iov_lumped_eta/reports/fit_iov_lumped_rtr.json
    cargo run -q --release -p mantra-cli -- uncertainty validation/iov_lumped_eta/fixtures/initial_iov_lumped.model.json validation/iov_lumped_eta/fixtures/population.events.json --fit-result validation/iov_lumped_eta/reports/fit_iov_lumped_rtr.json --request validation/iov_lumped_eta/fixtures/expected_block_product.uncertainty-request.json --output validation/iov_lumped_eta/reports/uncertainty_iov_lumped_expected_block_product.json

# Issue #52 Stage 4 Gate A, RQ-A (rounds 1 and 2, issue #182): a directional third-order
# contraction, and its occasion-block-aware grading, against two finite-difference mode re-solves
# for the occasion log-det gradient. Exploratory spike, not a scientific-invariant gate. On demand.
# The example prints both rounds' correctness checks and the K-sweep (round 1 to K = 60, round 2
# and FD to K = 181) and writes reports/occasion_logdet_backend_spike.json, stamped with the revision;
# the README is rendered from it. Several minutes: one round-1 call at K = 60 alone takes about 10 s.
occasion-logdet-backend-spike:
    cargo run -q --release -p mantra-fit --example occasion_logdet_backend_spike
    python3 validation/scripts/render_occasion_logdet_backend_spike.py .

# On demand (issues #199, #210): held parameters during population estimation,
# validation/parameter_holding/README.md "Regenerating". Writes all 11 files under reports/ and, for
# issue #209's one-interior-cell comparison, `reports/interior_cell.json` (seconds, about 60 fits). These
# include held Ka (with `rtr` and with `joint-simultaneous`) against a grammar-reduced Ka model and
# an all-free fit, held nonzero Omega against all-free, expected-block-product uncertainty on the
# held-Ka fit, and the held-zero ETA_CL evaluation against a grammar-dropped model. Runtime is not
# recorded.
# The README lists no command for the two `simulate_truth_zero*.json` files. The last two lines
# are reconstructed, not recorded. The evidence: commit ece674aa added these reports together with
# `--held-request` on `simulate`. Both files are the plain default `simulate` output (a flat list
# of 480 eta-zero predictions, no replicates or variability), and they are byte-identical, as the
# held-zero oracle expects. Whether the first was run with `--held-request` is inferred: the
# output would be the same either way, and the flag lets the zero-variance model compile the way
# `evaluate-population` does.
parameter-holding:
    python3 validation/parameter_holding/generate_fixture.py .
    cargo run -q --release -p mantra-cli -- fit validation/parameter_holding/fixtures/initial_held_ka.model.json validation/parameter_holding/fixtures/population.events.json --held-request validation/parameter_holding/fixtures/held-ka-request.json --optimizer rtr --max-iterations 200 --output validation/parameter_holding/reports/fit_held_ka.json
    cargo run -q --release -p mantra-cli -- fit validation/parameter_holding/fixtures/initial_all_free.model.json validation/parameter_holding/fixtures/population.events.json --optimizer rtr --max-iterations 200 --output validation/parameter_holding/reports/fit_all_free.json
    cargo run -q --release -p mantra-cli -- fit validation/parameter_holding/fixtures/initial_reduced_ka.model.json validation/parameter_holding/fixtures/population.events.json --optimizer rtr --max-iterations 200 --output validation/parameter_holding/reports/fit_reduced_ka.json
    cargo run -q --release -p mantra-cli -- fit validation/parameter_holding/fixtures/initial_held_ka.model.json validation/parameter_holding/fixtures/population.events.json --held-request validation/parameter_holding/fixtures/held-ka-request.json --optimizer joint-simultaneous --max-iterations 200 --output validation/parameter_holding/reports/fit_held_ka_joint_simultaneous.json
    cargo run -q --release -p mantra-cli -- fit validation/parameter_holding/fixtures/initial_held_omega.model.json validation/parameter_holding/fixtures/population.events.json --held-request validation/parameter_holding/fixtures/held-omega-request.json --optimizer rtr --max-iterations 200 --output validation/parameter_holding/reports/fit_held_omega.json
    cargo run -q --release -p mantra-cli -- fit validation/parameter_holding/fixtures/initial_omega_all_free.model.json validation/parameter_holding/fixtures/population.events.json --optimizer rtr --max-iterations 200 --output validation/parameter_holding/reports/fit_omega_all_free.json
    cargo run -q --release -p mantra-cli -- uncertainty validation/parameter_holding/fixtures/initial_held_ka.model.json validation/parameter_holding/fixtures/population.events.json --fit-result validation/parameter_holding/reports/fit_held_ka.json --request validation/parameter_holding/fixtures/expected_block_product.uncertainty-request.json --output validation/parameter_holding/reports/uncertainty_held_ka.json
    cargo run -q --release -p mantra-cli -- evaluate-population validation/parameter_holding/fixtures/truth_zero.model.json validation/parameter_holding/fixtures/population.events.json --held-request validation/parameter_holding/fixtures/held-zero-request.json --output validation/parameter_holding/reports/eval_truth_zero.json
    cargo run -q --release -p mantra-cli -- evaluate-population validation/parameter_holding/fixtures/truth_zero_reduced.model.json validation/parameter_holding/fixtures/population.events.json --output validation/parameter_holding/reports/eval_truth_zero_reduced.json
    cargo run -q --release -p mantra-cli -- simulate validation/parameter_holding/fixtures/truth_zero.model.json validation/parameter_holding/fixtures/population.events.json --held-request validation/parameter_holding/fixtures/held-zero-request.json --output validation/parameter_holding/reports/simulate_truth_zero.json
    cargo run -q --release -p mantra-cli -- simulate validation/parameter_holding/fixtures/truth_zero_reduced.model.json validation/parameter_holding/fixtures/population.events.json --output validation/parameter_holding/reports/simulate_truth_zero_reduced.json
    python3 validation/parameter_holding/generate_cell_fixture.py .
    python3 validation/scripts/parameter_holding_cell_evidence.py .
    python3 validation/scripts/render_parameter_holding.py .
    python3 validation/scripts/verify_parameter_holding_cell.py .

# Issue #174: the five declared information operators on the oral fixture (diagonals and factorization
# status), and the README tables rendered from them. Seconds; needs the release CLI. Also a line of
# `validation-serial`.
information-metrics:
    python3 validation/scripts/information_metrics.py .
    python3 validation/scripts/render_information.py .

# Issue #256 gate C: the generic_ode error against the independent initial-state oracle as the
# derivative-slot tolerance factor grows (validation/generic_ode_speed/README.md section 6.4). On demand.
generic-ode-deriv-atol-oracle:
    MANTRA_DERIV_ATOL_FACTOR_REPORT_DIR=$PWD/validation/generic_ode_speed/reports cargo test -q --release -p mantra-engine --test initial_state_error_table generic_ode_error_by_derivative_atol_factor
    python3 validation/scripts/render_generic_ode_deriv_atol_oracle.py .

# Issue #256 gate C: does any default fit or uncertainty run reach the generic_ode directional solves
# (validation/generic_ode_speed/README.md section 6.4)? Eight 1-thread fits, minutes. On demand.
generic-ode-directional-solves:
    cargo build --release -p mantra-cli
    python3 validation/scripts/generic_ode_directional_solves.py .
    python3 validation/scripts/render_generic_ode_directional_solves.py .

# Issue #145: the two engine tests behind the rodas4_jet page's tolerance-convergence and
# primal-factorization-crossover tables (validation/rodas4_jet_comparison/README.md). On demand; the
# crossover is wall time, so release and alone.
rodas4-jet-engine-tables:
    MANTRA_RODAS4_JET_REPORT_DIR=$PWD/validation/rodas4_jet_comparison/reports cargo test -q --release -p mantra-engine --lib generic_ode_rodas4_jet_higher_order_converges_to_analytical_kernel_as_tolerance_tightens
    MANTRA_RODAS4_JET_REPORT_DIR=$PWD/validation/rodas4_jet_comparison/reports cargo test -q --release -p mantra-engine --lib primal_jet_lu2_vs_generic_jet_lu_wall_time_at_increasing_physical_dimension
    python3 validation/scripts/render_rodas4_jet_engine_tables.py .

# Issue #174 / #21: the Tier 2 diagnostics of sections 9 to 11 of validation/joint_simultaneous_step/README.md.
# Heavy (four release tests, each simulates the 500-replicate Tier 2 stream); on demand, not part of `just validation`.
# The reports are stamped with the revision they ran at: commit the code, run this on the clean tree.
joint-step-diagnostics:
    MANTRA_JOINT_STEP_REPORT_DIR=$PWD/validation/joint_simultaneous_step/reports cargo test --release -p mantra-fit --lib -- --ignored schur_corrected_trust_region_metric_on_tier2_known_slow_replicates joint_specific_tier2_failures_show_whether_eta_stays_off_mode_through_rejected_steps per_subject_safeguard_prevents_tier2_replicate_0_runaway per_subject_safeguard_bounds_joint_only_tier2_failures_without_regressing_controls
    python3 validation/scripts/render_joint_simultaneous_step.py .

# Issue #274, Stage 0: rewrite the project contract fixtures under validation/project/fixtures from the
# committed inputs (`crates/mantra-project/examples/write_fixtures.rs`, the plot-spec fixture from
# mantra-plot). `cargo test -p mantra-project --test contract` holds the committed files to this; seconds.
project-fixtures:
    cargo run -q -p mantra-project --example write_fixtures
    cargo run -q -p mantra-plot --example write_plot_fixture

# Issue #291: the large-trial storage benchmark of projects. A deterministic synthetic trial whose
# canonical event document is at least 1 GiB, registered once; 100 run records over it (three through
# `mantra project submit`, the rest through the run phase of the `storage_benchmark` example); 101 `cp -R`
# copies of a step kept in a manager's folder; verify, export, materialize and import, each measured
# for wall time, peak memory and disk bytes. Writes validation/project_storage/reports/storage_benchmark.json
# (stamped), renders the page and verifies it. About half an hour and 12 GiB of scratch disk (`--scratch DIR`).
project-storage-benchmark:
    python3 validation/scripts/project_storage_benchmark.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/render_project_storage.py .
    python3 validation/scripts/verify_project_storage.py .

# Issue #189, Stage 0: off-screen latency, redraw and memory measurements of `mantra-ui` over the declared
# workloads (`validation/scripts/tui_stage0_measure.py`), then validation/tui/README.md rendered from the
# report. Builds the release binaries first; a few minutes from a warm target.
tui-stage0-measure:
    python3 validation/scripts/tui_stage0_measure.py .
    python3 validation/scripts/render_tui.py .

# Issue #189, Stage 0: the real-terminal rows of validation/tui/README.md, driven through tmux
# (`crates/mantra-tui/tests/terminal.rs`): raw mode and the alternate screen, a SIGWINCH resize, a
# bracketed paste, a live fit feed that outlives the workspace, restoration after q, Ctrl-C and a
# forced panic. Needs tmux; builds mantra and mantra-ui in release; about two minutes.
# Issue #189, Stage 4: one fit run through Slurm over ssh in a container (Docker), under three execution
# profiles, with the faults a real site gives; writes validation/remote_execution/reports/remote_slurm.json.
remote-slurm:
    python3 validation/scripts/remote_slurm.py .
    python3 validation/scripts/render_remote_execution.py .

# Issue #189, Stage 6: one question to a real agent, the hub's `navigator` (the `agents/` submodule, issue
# #335) on its default provider; writes validation/tui/reports/agent_session.json. Needs `bun`, the
# submodule's packages (`just check-agents` installs them) and the provider's own CLI or key.
tui-agent:
    cargo test -p mantra-tui --test agent -- --ignored --nocapture

tui-terminal:
    cargo build --release -p mantra-cli -p mantra-tui
    python3 validation/scripts/tui_terminal_matrix.py .
    python3 validation/scripts/render_tui.py .

# Issue #165: operations of GMRES against the direct solve of a Rosenbrock step's stages, for a field and for a
# dense network of 16 to 512 states (about 20 seconds; counts, not times).
krylov-stage-solves:
    python3 validation/scripts/krylov_stage_solves.py .
    python3 validation/scripts/render_krylov_stage_solves.py .

# Issue #165: a short fit of a 1D field at 16 to 512 cells by the matrix exponential, the default stepper and
# `rodas4_jet` (one thread; under ten minutes after a release build, each fit stopped at a minute).
field-fit-cost:
    cargo build --release -p mantra-cli
    python3 validation/scripts/field_fit_cost.py .
    python3 validation/scripts/render_field_fit_cost.py .

# Issue #425 (tier X, research), on demand: kernel programs, and the same programs with their steps compiled by
# Cranelift (mantra-kernel-jit), against the engine's per-subject functions, the first-order lane passes and the
# #88 spike's hand-lowered kernel on the 300-subject sparse study, under validation/kernel_program/protocol.json;
# every program result is asserted bitwise in the timed binary. About 25 minutes (a release build of two
# examples, then 12 timed runs and the step timings).
kernel-program-cost:
    python3 validation/scripts/kernel_program_cost.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/render_kernel_program_cost.py .

# Issue #425 (tier X, research), on demand: every `generic_ode` tape of the repository run as its recorded
# program, interpreted and compiled by Cranelift, against the engine's tape walk: one call at a time and inside
# whole solves, under validation/kernel_program/tape_protocol.json; every result is asserted bitwise in the
# binaries before anything is timed. About 10 minutes (a release build of two examples, then three runs of each).
tape-program-cost:
    python3 validation/scripts/tape_program_cost.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/render_kernel_program_cost.py .

# Issue #425 (tier X, research), on demand: whole gradients and short fits whose `generic_ode` tape calls a network
# of 33 to 981 weights, the tape walked and compiled as loops over the weights, under
# validation/kernel_program/network_protocol.json; every timed gradient is asserted bitwise in the binary.
# About 40 minutes after the builds, estimated from a preview on a busy machine; up to 4 GB.
network-tape-cost:
    python3 validation/scripts/network_tape_cost.py .
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mantra-matplotlib python3 validation/scripts/render_network_tape_cost.py .

# Issue #88 Phase 1 (tier X, research): the accelerator spike's one-compartment timings, a
# hand-lowered kernel on a CUDA device and on the CPU against the engine. Needs an NVIDIA device,
# the CUDA toolkit and its NVRTC library; the crate is outside the workspace, so nothing else
# builds it. It prints its report and does not rewrite reports/accelerator_spike.json, which was
# assembled on the machine its stamp names (validation/accelerator_spike/README.md, "Reproducing").
accelerator-spike:
    cd validation/accelerator_spike && cargo run -q --release --features first_order_node_lanes -- ../..
    python3 validation/scripts/render_accelerator_spike.py . --check
