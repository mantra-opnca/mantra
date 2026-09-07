# CLAUDE.md

Guidance for Claude Code sessions working in this repository.

## What MANTRA is

MANTRA (Manifold Analysis and NLME Transport Runtime Architecture) is a
geometry-first population PK/NLME runtime. The organizing idea is a **portable
model package**: one scientific model definition should support simulation,
likelihood evaluation, information analysis, fitting, and language bindings
without being rebuilt per task, and without numerical policy or dataset
bindings leaking into the model itself.

The current milestone is a narrow, auditable one-compartment PK vertical slice
— not broad compatibility with NONMEM, FOCEI, or other established modeling
languages. Do not describe MANTRA as NONMEM/FOCEI-compatible; the population
objective is named `LaplaceContinuous` deliberately to avoid that claim.

## Scientific constraints

The authoritative, tool-agnostic list of invariants lives in [`AGENTS.md`](AGENTS.md)
— read it before touching model, engine, information, fit, or geometry code.
In short: quantities like "the FIM" must always state their expectation/chart/
random-effect treatment; missing/censored/excluded/dose/observed are distinct
record states that are never silently merged or dropped; model, data binding,
analysis request, and runtime policy are separate artifacts; lossy model
translation is an explicit error unless the caller opts in; estimator and
simulation failures stay in denominators and reports rather than being
filtered out; and production and reference code paths may share types but must
never share the scientific algorithm being checked.

## The grammar boundary

The portable model boundary is `mantra.model-package/v1alpha3`, documented in
[`docs/model-ir.md`](docs/model-ir.md) and [`docs/architecture.md`](docs/architecture.md).
It's a typed JSON graph, not embedded source code or a DSL:

- Names fixed parameters, random effects and their covariance order,
  individual-parameter expressions, structural components, endpoints, and
  likelihoods.
- The expression set is deliberately small: constants; fixed/random-effect/
  individual references; arithmetic; `exp`; `log`. Duplicate identifiers,
  unresolved references, expression cycles, invalid domains, and covariance
  mismatches are compile errors, not warnings.
- Compilation resolves the graph into an `ExecutableModelPlan`. Every
  production algorithm (simulation, `LaplaceContinuous`, information, fitting,
  geometry, CLI, R bindings, PharmPy adapter) consumes the compiled plan —
  never hard-coded CL/V/Ka-style fields, and never the raw graph directly.
- The wire format uses arrays so future joint/multi-component models don't
  need another container redesign, but today's compiler rejects multiple
  components or endpoints as unsupported rather than silently running only
  the first one.
- `v1alpha1` (the original one-compartment-only representation) is a
  supported **read-only migration input**. Loading it must produce the
  equivalent current graph with zero dropped records and zero semantic changes,
  and identical scientific hash/predictions/objective/information/geometry to
  the checked-in current fixture. New output is always v1alpha3.
- Lua/custom scripting, arbitrary ODEs, multi-component composition, and
  user-defined likelihoods are explicitly unsupported today (see open issues
  #19, #46, #15) — don't half-implement these; either build the full
  capability + derivative contract or leave it as a rejected case.

## Repo map

```text
crates/
  mantra-types        shared primitive types, error types
  mantra-model        v1alpha3 grammar, compiler, ExecutableModelPlan, canonical hashing
  mantra-data          canonical event/data types built on mantra-types
  mantra-engine        analytical PK kernels, conditional eta modes (damped Newton)
  mantra-information    expected information, eigenspectrum/rank diagnostics
  mantra-fit            natural-gradient fitting
  mantra-manifolds       charts/retractions (log-positive, log-Cholesky SPD)
  mantra-interop         wire contracts / rebinding
  mantra-geometry         geometry reports (declared expectation, chart, contributions)
  mantra-api               assembles the above into one library surface
  mantra-cli                the `mantra` binary (inspect-model, simulate,
                             evaluate-population, information, geometry, fit, schema)
  mantra-reference          independent reference implementations used to check
                             production algorithms — must NOT share algorithms
                             with the production crates, only types
adapters/pharmpy/    bounded, certificate-producing PharmPy transport adapter (Python)
bindings/r/          git submodule (private repo mantra-r) — native extendr R package
publication/         git submodule (private repo mantra-pub) — manuscript scaffold
schemas/             generated Draft 2020-12 JSON schemas + README
fixtures/            small canonical model/event inputs (legacy and current schema versions)
validation/          checked-in machine-readable validation evidence, layered by
                      scientific invariant (see Testing philosophy below)
```

Dependency direction is strict and one-way:
`mantra-types` → `mantra-model` → `mantra-data`/`mantra-engine` →
`mantra-information`/`mantra-fit`/`mantra-manifolds`/`mantra-interop` →
`mantra-geometry` → `mantra-api` → `mantra-cli`.

## Dev workflow

```sh
just check           # cargo fmt --all -- --check, cargo clippy --workspace --all-targets -- -D warnings,
                      # cargo test --workspace
just schemas          # regenerate type-derived JSON schemas under schemas/
just schemas-check    # meta-validate schemas, detect checked-in drift, validate fixtures
just validation       # regenerate validation/ fixtures, reports, fits, and diagnostic plots
```

Try the CLI directly:

```sh
cargo run -p mantra-cli -- inspect-model fixtures/one_compartment_oral.model.json
cargo run -p mantra-cli -- simulate fixtures/one_compartment_oral.model.json fixtures/one_compartment_oral.events.json
cargo run -p mantra-cli -- evaluate-population fixtures/one_compartment_oral.model.json fixtures/one_compartment_oral.events.json
cargo run -p mantra-cli -- information fixtures/one_compartment_oral.model.json fixtures/one_compartment_oral.events.json
cargo run -p mantra-cli -- geometry fixtures/one_compartment_oral.model.json fixtures/one_compartment_oral.events.json
```

Before considering any change to `mantra-model`, `mantra-engine`,
`mantra-information`, `mantra-fit`, `mantra-geometry`, or the schemas done, run
`just check` and, if the change touches the model grammar, wire format, or
fixtures, `just schemas-check` and `just validation` too.

There is currently **no CI** — `.github/` doesn't exist yet (tracked in issue
#13, "Configure private-repository CI and submodule integration checks"). All
gating happens locally via `just check` / `just schemas-check` / `just
validation`; don't assume a check ran unless you ran it yourself.

## Issue and roadmap hygiene

This is a large, multi-year project tracked against the G0–G3/X roadmap tiers
in `AGENTS.md`/`docs/fim_riemannian_nlme_engine_scientific_development_spec.md`
§6. Keeping GitHub issues and the "MANTRA Development" project
(`gh project view 4 --owner jprybylski`) organized is part of the work, not a
side task:

- Every issue carries exactly one generation label (`gen:G0`, `gen:G1`,
  `gen:G2`, `gen:G3`, `gen:X`, or `roadmap:unscheduled`) and one type label
  (`type:capability`, `type:validation`, `type:infra`, `type:research`,
  `type:docs`). New issues get added to project #4 with matching Generation/
  Work Type field values — don't leave a filed issue off the project.
- **Side-discovery protocol.** When a session turns up a tangential bug, open
  question, or scope gap worth tracking on its own — not just noted in a
  commit message — file it as a real GitHub issue in the moment rather than
  letting it evaporate into conversation history or a stray code comment.
  Best-guess its generation/type labels from the roadmap doc; if genuinely
  unsure, apply `needs-triage` instead of guessing, add it to the project
  anyway, and say so explicitly in the session's summary to the user so it
  gets resolved later rather than sitting mislabeled.
- Don't silently reclassify an existing issue's generation label without
  leaving a trace (issue comment or commit message noting why) — the roadmap
  doc is the authority, not a single session's guess, and a bare label change
  is easy to lose track of.

## Testing philosophy

From [`validation/README.md`](validation/README.md): validation is a shipped
artifact, not an afterthought. Tests must fail under the plausible wrong
implementation they target — a finite/no-panic assertion is not sufficient
evidence for a scientific kernel. Validation evidence is layered by scientific
invariant (model grammar/migration, analytical predictions, event semantics,
likelihood, population/Laplace decomposition, geometry, interop/rebinding),
lives under `validation/`, and is regenerated with `just validation`.

- **Parallel & Large-Scale Optimizer Benchmarks:** Whenever optimizer efficiencies
  are found or additional optimizers/preconditioners are added to `mantra-fit`,
  update `validation/parallel/` and `validation/large_scale/`: re-benchmark step
  times, confirm bitwise numerical invariance between single-core and multi-threaded
  runs ($\Delta \mathcal{L} \equiv 0.0$), verify Amdahl scaling consistency
  (`python3 validation/scripts/verify_parallel_scaling.py`), and regenerate the
  vector scaling plots (`python3 validation/scripts/plot_parallel_scaling.py`).

## Conventions

- `bindings/r` and `publication` are git submodules pointing at private repos
  (`mantra-r`, `mantra-pub`) over keyring-compatible HTTPS. Don't assume their
  contents are checked out or up to date without checking; changes to those
  repos happen in their own working trees, not by editing files under the
  submodule path expecting them to propagate.
- Commit messages are short, imperative-mood subjects with no body padding
  (e.g. `Introduce executable v1alpha2 model grammar`); follow that style.
- Don't add unsupported-feature shortcuts (partial Lua execution, silently
  dropping a second structural component, etc.) — an explicit rejection is
  correct where the grammar doc says the feature is unsupported.
- Rust toolchain is pinned via `rust-toolchain.toml` (1.98.0); workspace crate
  versions and shared dependencies are centralized in the root `Cargo.toml`.
