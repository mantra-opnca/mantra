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
costing ~3.9x more than `evaluate_population`; `validation/optimizer_scaling`'s
tier4 (D=13 parameters, only 16 subjects) costs ~2.9-5.4s for 4 iterations vs.
under 0.5s for tiers 1-3 — cost still grows sharply with parameter dimension,
not subject count, even after issue #94's fix (see Findings below). Neither
existing benchmark measures anything more granular than "whole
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
3. **`profile_parallel_closure`** — the 300-subject exact full `LaplaceContinuous`
   gradient/observed-Hessian closure at 2 and 4 threads, added for issue #95 to distinguish
   Rayon setup/synchronization from subject derivative work and serial report assembly.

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
just profile-parallel-closure
just higher-order-dual-scaling
```

Each writes a flamegraph SVG per fit to `assets/` and a JSON summary of the
top self-time (leaf-frame) functions to `reports/`. Neither recipe is part of
`just validation` — this is exploratory investigation, not a
correctness/scientific-invariant gate, the same rationale
`validation/solver-spike/README.md` already documents for its own
`validation-solver-spike-plots` recipe.

The first two recipes are sampling profiles. `higher-order-dual-scaling` is a deterministic
representation/allocation contract plus a timing characterization; it writes
`reports/higher_order_dual_scaling.json` and is part of `just validation`.

## Findings

- **Issue #94** (fixed): the first-pass flamegraphs showed allocator functions
  (`alloc`, `dealloc_nonnull`) consuming over 85% of self-time samples in both
  targets, traced to `HigherOrderDual`'s O(dimension^3) nested-`Vec` tensor
  allocations and heap-allocated index buffers in `leibniz_sum`/
  `composed_derivative`. Both are now flat, single-allocation buffers and
  fixed-size stack arrays respectively. The issue #96 rerun still contains allocator frames from
  other fit-wide values and contains `leibniz_sum` computation itself, but not the nested tensor
  allocation scheme or heap-allocated Leibniz index buffers that issue #94 removed.
- **Issue #96** (fixed): `Tensor3` and `Tensor4` now retain only permutation-unique
  mixed partials, and consuming arithmetic/composition reuses the left-hand derivative buffers.
  The tuple-indexed API and exact derivative values are unchanged. In the rerun profiles,
  `HigherOrderDual::dimension_zeros` has disappeared from the reported hot frames. At tier4,
  the full optimizer manifold has `D=13`, while the joint higher-order carrier has
  `n=p+r+q=10`; Omega chart coordinates enter the IFT closure separately.
- The new dominant exact higher-order frames are contraction and packed-index work
  (`leibniz_sum`, `Tensor3::offset`, and `Tensor4::offset`). Allocator frames remain in the
  whole-fit profiles because fitting still constructs other vectors and derivative carriers;
  the deterministic microbenchmark confirms that a consuming `HigherOrderDual` multiply and
  composite expression perform zero heap allocations after their inputs exist.
- The same tier4 benchmark before/after issue #96 shows material end-to-end improvement despite
  normal timing noise:

  | Optimizer | Before (ms/step) | After (ms/step) | Speedup |
  |---|---:|---:|---:|
  | Natural gradient | 718.9 | 235.1 | 3.06x |
  | Fisher scoring | 1,025.4 | 561.2 | 1.83x |
  | BFGS | 1,249.9 | 722.9 | 1.73x |
  | L-BFGS | 987.7 | 428.4 | 2.31x |
  | R-BFGS | 1,787.0 | 1,311.3 | 1.36x |
  | RTR | 844.6 | 268.5 | 3.15x |
  | Euclidean | 806.0 | 295.2 | 2.73x |

  These are whole-step measurements on the same checked-in tier4 fixture, not an isolated tensor
  claim. The q=8 IFT contraction microbenchmark became slower in isolation because packed tuple
  canonicalization adds indexing cost; `validation/derivatives/README.md` reports that regression
  explicitly alongside the nearly unchanged full-subject time.
- **Issue #95** (fixed): low-thread profiles were dominated by subject-level higher-order
  contraction/allocation frames, not Rayon pool construction or waiting. Inspection found that
  the closure cloned complete subject event histories and constructed 56,401 record-attribution
  placeholders only after parallel derivative evaluation. It now clones only subject identifiers
  and constructs placeholders inside the indexed parallel subject map before deterministic ordered
  aggregation. Fresh measured medians give 20.07 s at 1 thread and 1.95 s at 14 threads; the
  least-squares Amdahl fit is $p=0.9615$.

### Exact fourth-order storage and allocation benchmark

The dimension controlling `HigherOrderDual` storage is

$$
n_{\mathrm{per\ subject}}=p_\theta+r_\sigma+q_\eta,
$$

because each subject's conditional objective is differentiated separately in
`[fixed_log; residual_log; eta_i]` coordinates and subject contributions are then summed. Here
$\theta$ means population fixed effects; $q_\eta$ is both the length of subject $i$'s individual
random-effect vector $\eta_i$ and the row/column dimension of the shared population covariance
matrix $\Omega$; and $\sigma$ means residual variance/error-model parameters. If $\Omega$ is
diagonal, $q_\eta$ is also the number of fitted random-effect variances often informally called
"the omegas." A dense $\Omega$ instead has $q_\eta(q_\eta+1)/2$ fitted covariance coordinates.
Although $N$ subjects
contain $Nq_\eta$ realized eta values altogether, MANTRA does not construct one joint derivative
carrier over them: patient count increases total work approximately linearly and peak memory with
the number of concurrently evaluated subjects, not the dimension of each carrier. Realized
individual observation errors $\epsilon$ are not derivative coordinates.

Neural-network weights used as population-level structural parameters are part of $p_\theta$ and
therefore count individually. The $q_\eta(q_\eta+1)/2$ log-Cholesky coordinates of the population
random-effect covariance $\Omega$ do **not** occupy this carrier; they are handled separately by
analytic matrix calculus in the IFT closure. They do still contribute to the outer optimizer
manifold dimension $D=p_\theta+\dim(\Omega)+r_\sigma$. Model states and observations affect
evaluation work and carrier lifetimes, not the number of independent derivative coordinates.

For joint derivative dimension `n`, one carrier stores dense value/gradient/Hessian terms and
packed symmetric third/fourth derivatives:

$$
1+n+n^2+{n+2 \choose 3}+{n+3 \choose 4}\quad\mathrm{f64\ entries}.
$$

| `n` | Dense d0-d4 bytes | Packed bytes | Reduction | Owned composite time | Owned multiply/composite allocations |
|---:|---:|---:|---:|---:|---:|
| 5 | 6,248 | 1,088 | 5.74x | 0.033 ms | 0 / 0 |
| 10 | 88,888 | 8,368 | 10.62x | 0.257 ms | 0 / 0 |
| 13 | 247,528 | 19,664 | 12.59x | 0.635 ms | 0 / 0 |
| 20 | 1,347,368 | 86,528 | 15.57x | 3.048 ms | 0 / 0 |
| 32 | 8,659,208 | 475,208 | 18.22x | 19.795 ms | 0 / 0 |
| 56 | 80,106,440 | 3,913,400 | 20.47x | 102.577 ms | 0 / 0 |

Timings are characterization data from this machine, not a portable performance guarantee.
Numeric payload counts are exact and hardware-independent. They exclude small `Vec`/struct metadata
and allocator bookkeeping. Projected `f64` payload bytes for one carrier are:

| `n` | Packed entries | Packed bytes | Approximate binary size |
|---:|---:|---:|---:|
| 64 | 816,401 | 6,531,208 | 6.23 MiB |
| 128 | 12,090,913 | 96,727,304 | 92.25 MiB |
| 192 | 59,644,721 | 477,157,768 | 455.05 MiB |
| 256 | 186,076,225 | 1,488,609,800 | 1.39 GiB |
| 512 | 2,919,749,761 | 23,357,998,088 | 21.75 GiB |
| 1,024 | 46,262,432,001 | 370,099,456,008 | 344.68 GiB |

The report's 256 MiB marker is only a representative per-carrier numeric-payload budget used by the automated
check; it is not a MANTRA limit. Users should combine the exact byte counts with the number of
simultaneously live carriers and their own workstation or HPC capacity. The scientific limitation
is the remaining quartic growth, which makes full materialization unsuitable for neural-scale
parameter counts regardless of the substantial constant-factor reduction here.
