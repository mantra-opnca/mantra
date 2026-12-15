# A generic_ode sensitivity solve's per-call leaf bookkeeping (issue #411)

A `generic_ode` right-hand side is a tape of operations over three kinds of leaves: fixed values
(parameters, covariates, the event time), random effects and states. A forward-sensitivity segment
solve calls three closures on it many times per step: the right-hand side, the Jacobian-vector
product and the sensitivity product, the last once per parameter. Until #411 each call handed the
tape its leaves as `BTreeMap`s keyed by id. The tape then compared id strings to find each leaf. A
plan whose right-hand side reads the event time or a smooth-imputed covariate also cloned the whole
fixed map on every call, and its sensitivity closure rebuilt the state map. Such a plan also takes
the sensitivity products one parameter at a time, because #256's batched columns do not apply to it.

The issue found this profiling the Fujita QSP benchmark (#329). In a `sample` of the baseline's
local fit below, nearly all of the main thread's time was inside that segment solve. String
comparisons (`memcmp`), allocation, map clones and lookups outweighed parts of the arithmetic.

#411 resolves the leaves once per segment solve, as slices in the tape's own order
(`IndexedLeaves` in `crates/mantra-engine/src/ode.rs`). A call writes the state, any time-dependent
leaf and the seeded tangents in place, and the tape reads them through
`ode_tape_forward_indexed`, the slice entry #256 added. A leaf read from a slice is the same value
as one read from a map, so no result moves. A plan whose tape reads a leaf the maps lack keeps the
map path, which names the missing leaf on each call as before. So does the sensitivity closure
under transit dosing, whose forcing resolves its parameters from the maps.

This layer measures the change on two workloads, single-threaded:

- **Fujita local fit.** `mantra qsp fit` by `WeightedResidualCost` from the published values, a
  fixed number of trust-region iterations at the QSP study's search tolerances. This is the path
  the issue profiled: its right-hand side reads the event time. The inputs are fetched at a pinned
  commit and checked by digest, as `qsp_fujita.py` does, and never committed.
- **Tier-6 Laplace fit.** `mantra fit` of the calibration ladder's Michaelis-Menten oral fixture,
  a fixed number of `rtr` iterations. Its solves run mostly on the second-order carriers, which
  #256 and #362 already moved to slices. It shows what the change does to a fit it barely touches.

Each stage's commit is checked out under `target/` and built there, and the stages run their
workloads interleaved in one sitting. The stages must write the same bytes on each workload, and
the renderer fails otherwise.

On demand: `just on-demand generic-ode-leaf-cost`, about half an hour: one release build per stage,
then the runs. It needs network access to github.com for the Fujita files.

## Result

<!-- provenance:start -->
Run at `a44db8dd`, every stage on 1 thread in one sitting, 5 runs of each workload per stage, interleaved.
<!-- provenance:end -->

<!-- cost:start -->
| stage | commit | change | Fujita local fit: median s | fastest s | speed-up (median) | Tier-6 Laplace fit: median s | fastest s | speed-up (median) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| baseline | `ee703899` | the closures hand the tape id-keyed maps, and a time-reading plan clones the fixed map per call | 18.19 | 18.11 | 1.00x | 1.27 | 1.25 | 1.00x |
| slices | `c9aae4ab` | the leaves resolved once per segment solve as slices in the tape's order (#411) | 9.00 | 8.98 | 2.02x | 1.27 | 1.27 | 1.00x |
<!-- cost:end -->

<!-- bits:start -->
Every stage writes the same bytes: sha256 `9ee9ac91f8b46061` on the Fujita fit and `3271fbdcc3e5f59d` on the tier-6 fit, which this page's renderer checks for each stage.
<!-- bits:end -->

<!-- reading:start -->
The Fujita fit's 40 iterations take 18.19 s before and 9.00 s after (2.02x); the tier-6 Laplace fit's 5 take 1.27 s and 1.27 s (1.00x).
<!-- reading:end -->

The question the issue asked was whether the closures can read dense slices resolved once, with the
id maps kept at the boundary, without changing a bit of any result. They can, and on the path the
issue profiled the bookkeeping was a large share of the cost: the renderer fails unless the Fujita
fit's median time falls by at least a quarter. What the closures do now is mostly the tape's own
arithmetic on dual numbers. The population Laplace path was mostly on slices already.

<!-- evidence-tier: full -->
