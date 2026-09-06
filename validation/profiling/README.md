# Fitting profiling (issue #90)

## Context

Past efficiency wins in `mantra-fit`/`mantra-engine`/`mantra-information`
(e.g. issue #83's IFT Laplace Hessian tensor contraction optimization) have
all been discovered after the fact, in follow-up work — never proactively.
Issue #90 asks for a framework that shows *which granular part* of fitting is
contributing to the cost of the resource-intensive runs already exercised in
`validation/large_scale/` and `validation/optimizer_scaling/`, so inefficient
code paths can be found before they become a follow-up issue.

This layer answers that with sampling profiles (pprof + flamegraph), not with
a new correctness gate. Existing timing evidence already hints at where to
look: `validation/large_scale`'s checked-in single-thread numbers show the
population Laplace closure (`population_laplace_nll_implicit_function_theorem_closure`,
in-repo commented as doing "third/fourth-order tensor work per subject")
costing ~46x more than `evaluate_population`; `validation/optimizer_scaling`'s
tier4 (D=13 parameters, only 16 subjects) costs 68-93s for 4 iterations vs.
0.5-10s for tiers 1-3 — cost explodes with parameter dimension, not subject
count. Neither existing benchmark measures anything more granular than "whole
evaluate_population call" / "whole closure call" / "whole fit" — this layer
exists to see inside those lump sums.

## Method

- **Tool: the `pprof` crate (dev-dependency of `mantra-fit`), not an external
  tool.** This machine (macOS arm64) has no `perf`/`valgrind`/Instruments
  available; `samply`/`cargo-flamegraph` are installable via Homebrew but
  would require every contributor to separately install a tool outside
  Cargo's own dependency graph. Embedding `pprof` keeps profiling
  reproducible via `cargo run --profile profiling` alone, matching this
  repo's existing convention of checked-in, script-regenerable validation
  assets.
- **Single-threaded (`RuntimePolicy { num_threads: Some(1), .. }`) in both
  profiled targets.** This is deliberate, not a fallback: it makes every
  sampled stack attributable to one clean call chain instead of smeared
  across interchangeable rayon worker threads, and it matches the
  single-thread numbers already used as the closure-dominance reference in
  `validation/large_scale`'s checked-in report.
- **A dedicated `[profile.profiling]` Cargo profile** (root `Cargo.toml`)
  inherits `release` but re-enables debug symbols (needed for flamegraph
  symbolication) and disables thin-LTO / `codegen-units = 1` (which would
  otherwise inline away the function boundaries a flamegraph is meant to
  show). This profile is never used by `just check`/`just validation`'s
  default release builds.

## Scope

Two targets only, per issue #90's own examples — not a general-purpose
profiling harness for every benchmark in the repo:

1. **`profile_large_scale`** (`crates/mantra-fit/examples/profile_large_scale.rs`)
   — a single NaturalGradient fit on the large_scale cohort (same fixtures as
   `large_scale_sparse_multidose_validation.rs`'s Phase 3), 2 iterations,
   single-threaded.
2. **`profile_optimizer_scaling_tier4`**
   (`crates/mantra-fit/examples/profile_optimizer_scaling_tier4.rs`) — all 7
   optimizers on tier4 only (D=13, 2-compartment mammillary; mirrors
   `optimizer_scaling_benchmark.rs`'s tier4 fixtures and 4-iteration config,
   single-threaded per optimizer). Tiers 1-3 are out of scope for this first
   pass — they're cheap (<10s) and don't show the dimension-driven blowup
   tier4 does.

## Important caveat: not bitwise-reproducible

Unlike every other layer in `validation/`, the outputs here are
**sampling-based and will vary run to run** (sample counts, exact
self-time rankings, even which functions cross the profiler's blocklist
depend on scheduling and OS jitter). Treat the checked-in SVGs/JSON as
qualitative evidence of *which functions dominate*, not as exact,
reproducible numbers to assert equality against. There is deliberately no
`verify_*.py` gate for this layer.

## Regenerating

```sh
just profile-large-scale
just profile-optimizer-scaling-tier4
```

Each writes a flamegraph SVG per fit to `assets/` and a JSON summary of the
top self-time (leaf-frame) functions to `reports/`. Neither recipe is part of
`just validation` — this is exploratory investigation, not a
correctness/scientific-invariant gate, the same rationale
`validation/solver-spike/README.md` already documents for its own
`validation-solver-spike-plots` recipe.

## Findings

See linked GitHub issues (filed per CLAUDE.md's side-discovery protocol) for
any actionable inefficiency the first-pass flamegraphs surfaced.
