# The general first-order evaluation path's cost (issues #341 and #362)

Every Laplace fitter and both posterior samplers evaluate a subject's observation term and its
gradient on one general path: seed the parameters, evaluate the individual parameters, run the
kernel over the subject's events, and score each record. After b51c217d had stopped the sampler
from recompiling its plan at every leapfrog step, that path cost about 47 µs per gradient on the
calibration study's posterior, against about 17 µs for a whole Stan leapfrog step. #341 profiled it
as allocation-bound: about 60% of the samples were in the allocator. #362 then took on the kernel's
arithmetic: it reuses the one-compartment step's decay factors where an interval recurs, and runs
the first-order engine pass in lanes of subjects (section "Issue #362" below).

This layer measures that path stage by stage, on two workloads, single-threaded:

- **Calibration posterior.** `PosteriorTarget::potential_with_gradient`, what one NUTS leapfrog step
  evaluates: the potential and its 22-coordinate gradient on the calibration study's
  one-compartment IV bolus posterior (eight subjects of six records, replicate 0 of
  `posterior_sbc.py`'s generator, [`fixtures/`](fixtures)).
- **Large-scale cohort.** `observation_nll_joint_gradient` once per subject of the large-scale
  cohort (`validation/large_scale/fixtures`: 300 subjects, 56,401 records, 180 days of daily
  oral doses).

Each stage's commit is checked out under `target/` and measured by this tree's
`first_order_gradient_cost` example, so every stage meets one instrument in one sitting. A parked
experiment is a stage's commit with a patch from [`experiments/`](experiments) applied. #341 and
#362 change the path's cost and never its results, so every stage must give the same output bits on both
workloads, and every lane count must give the per-subject pass's bits; the renderer fails otherwise. Every-commit evidence is the allocation count:
`crates/mantra-fit/tests/first_order_allocations.rs` fails when one sampler gradient on the
calibration posterior makes more heap allocations than the landed stages left.

On demand: `just on-demand first-order-cost` (it builds each stage: about 70 minutes for the twelve).
Stan's reference is its median wall time per gradient over the Stan comparison's twenty datasets
(`validation/posterior_stan/`). That is a whole CmdStan run divided by its gradients, warm-up and
output included, so it is an upper bound on what one of Stan's gradients costs.

<!-- provenance:start -->
Run at `55b4c22c`, every stage on 1 thread in one sitting. Stan's reference is `validation/posterior_stan/reports/stan.json` (run at `9da7fd9a`).
<!-- provenance:end -->

## Stages

<!-- stages:start -->
| stage | commit | change |
|---|---|---|
| baseline | `ee0afc1a` | before issue #341 (after b51c217d's value-only plan update) |
| covariates bound | `391738af` | the sampler's gradient path binds each subject's covariates (a correctness fix; no cost change expected) |
| structural caches | `bce82f34` | direction 1 and the first-order-only wins: data reads and residual ids kept across value updates, no per-record Hessian, one residual and gradient vector per endpoint and record |
| individual slots | `c994c78b` | direction 2: the one-compartment kernel's individual parameters lowered once per body onto the generic_ode tape and seeded by index |
| inline K=4 (parked) | `bce82f34` with [`experiments/inline_forward_value.patch`](experiments/inline_forward_value.patch) | direction 3, parked: ForwardValue derivatives inline up to 4 entries, on top of the structural caches |
| inline K=6 (parked) | `bce82f34` with [`experiments/inline_forward_value.patch`](experiments/inline_forward_value.patch) | direction 3, parked: ForwardValue derivatives inline up to 6 entries, on top of the structural caches |
| inline K=8 (parked) | `bce82f34` with [`experiments/inline_forward_value.patch`](experiments/inline_forward_value.patch) | direction 3, parked: ForwardValue derivatives inline up to 8 entries, on top of the structural caches |
| inline K=16 (parked) | `bce82f34` with [`experiments/inline_forward_value.patch`](experiments/inline_forward_value.patch) | direction 3, parked: ForwardValue derivatives inline up to 16 entries, on top of the structural caches |
| inline K=6 on slots (parked) | `c994c78b` with [`experiments/inline_forward_value_on_slots.patch`](experiments/inline_forward_value_on_slots.patch) | direction 3 retried on direction 2: ForwardValue derivatives inline up to 6 entries |
| inline K=8 on slots (parked) | `c994c78b` with [`experiments/inline_forward_value_on_slots.patch`](experiments/inline_forward_value_on_slots.patch) | direction 3 retried on direction 2: ForwardValue derivatives inline up to 8 entries |
| decay reuse | `f82ac20e` | issue #362's quick item: the one-compartment step reads its decay factors from the previous step where the interval recurs |
| first-order lanes | `37b37add` | issue #362: the first-order engine pass in lanes of the fixed-width carrier, timed per subject and at 2, 4 and 8 lanes |
<!-- stages:end -->

## Cost

![Cost by stage](assets/first_order_cost.png)

<!-- cost:start -->
| stage | posterior: µs per gradient | speed-up | against Stan's wall per gradient | allocations per gradient | cohort: µs per subject | speed-up | allocations per subject |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 33.4 | 1.00x | 2.25 | 2,022 | 28.1 | 1.00x | 1,922 |
| covariates bound | 33.2 | 1.01x | 2.24 | 2,022 | 29.2 | 0.96x | 1,922 |
| structural caches | 25.7 | 1.30x | 1.73 | 1,301 | 27.9 | 1.01x | 1,803 |
| individual slots | 21.6 | 1.55x | 1.45 | 1,104 | 26.5 | 1.06x | 1,790 |
| inline K=4 (parked) | 27.3 | 1.22x | 1.84 | 1,069 | 32.8 | 0.86x | 1,803 |
| inline K=6 (parked) | 28.6 | 1.17x | 1.93 | 1,069 | 28.4 | 0.99x | 65 |
| inline K=8 (parked) | 27.3 | 1.22x | 1.84 | 1,069 | 30.9 | 0.91x | 65 |
| inline K=16 (parked) | 29.5 | 1.13x | 1.99 | 1,069 | 38.5 | 0.73x | 65 |
| inline K=6 on slots (parked) | 23.4 | 1.43x | 1.58 | 848 | 28.1 | 1.00x | 48 |
| inline K=8 on slots (parked) | 24.0 | 1.39x | 1.62 | 848 | 31.1 | 0.90x | 48 |
| decay reuse | 21.8 | 1.53x | 1.47 | 1,096 | 17.8 | 1.57x | 1,103 |
| first-order lanes | 21.5 | 1.55x | 1.45 | 1,096 | 18.3 | 1.54x | 1,103 |
| first-order lanes, 2 lanes | 21.9 | 1.52x | 1.48 | 1,120 | 6.8 | 4.13x | 88 |
| first-order lanes, 4 lanes | 20.6 | 1.62x | 1.39 | 1,076 | 6.9 | 4.08x | 81 |
| first-order lanes, 8 lanes | 19.8 | 1.69x | 1.33 | 1,051 | 8.6 | 3.25x | 78 |
<!-- cost:end -->

<!-- bits:start -->
Every stage gives the same output bits: `3af48e62bd432b66` on the calibration posterior (the potential and its 22-coordinate gradient) and `a17d4cafb39598da` on the cohort (each subject's observation term and joint gradient), a hash of every number's bits that this page's renderer checks for each stage and each lane count.
<!-- bits:end -->

<!-- reading:start -->
The landed stages take the sampler's gradient from 33.4 to 21.5 µs (1.55x) and 2,022 to 1,096 allocations, 1.45 times Stan's wall time per gradient (14.8 µs), and the cohort's first-order pass from 28.1 to 18.3 µs per subject. No parked experiment is faster than the stage it was applied to on both workloads. With the engine passes in lanes the cohort's pass is 6.8 µs per subject at 2 lanes (2.69x the stage's own pass per subject), and the sampler's gradient 19.8 µs at 8 lanes.
<!-- reading:end -->

## Where the time went

`sample(1)` on a `--profile profiling` build (thin LTO off, so functions keep their boundaries)
looping the calibration posterior's gradient. Each figure is a function's inclusive share of the
worker thread's samples (12 s, about 9,000 samples). These are one sitting's samples, not
reproducible to the digit.

| Function (inclusive) | At `ee0afc1a` (baseline) | At `bce82f34` (structural caches) |
| --- | --- | --- |
| `with_free_population_values` | 14.0% | 18.2% |
| of it, `data_reads` (the expressions' covariate scan) | 7.0% | 9.2% |
| `differentiated_individual_values` | 12.5% | 15.4% |
| `simulate_subject_forward` (the kernel over the events) | 18.3% | 25.4% |
| record derivatives (`record_nll_joint_*`) | 15.3% | 6.4% |
| splitting and joining each record's gradient (`PredictionSensitivity`) | 10.3% | 0 |
| `residual_parameter_ids` | 3.7% | 0.5% |
| the population prior (`chart_density`, inverse-Wishart) | 8.1% | 10.7% |
| `EventScheduler` setup | 1.1% | 1.7% |
| series covariate state, covariate binding | 0.1% | 0.3% |

At `bce82f34` the covariate scan was still 9.2%: a value-only update carried the scan only from a
body that had already made it, and the sampler's base plan never had. Stage 4's commit makes the
scan on the body every update starts from, which removes it.

On the large-scale cohort the kernel's one-compartment steps were 63% of the pass at the baseline:
180 doses per subject, each propagated through forward-mode arithmetic. Record scoring was 3%, and
the individual parameters, evaluated once per subject, 3%.

## The four directions #341 named

1. **Derived caches across a value-only update** (landed, `bce82f34` and `c994c78b`). What a body's
   expressions read, its residual parameter ids and (stage 4) its individual-parameter tape depend
   on the expressions alone. They are kept with the body and carried to every body a value-only
   update makes from it, with the scan made once on the body the updates start from. In the same
   commit:
   - the first-order pass no longer builds the per-record Hessian it discarded;
   - it resolves each endpoint's residual once per subject rather than per record;
   - each record keeps the kernel's own gradient vector instead of splitting it in two and joining
     the halves.
2. **Slot-indexed seeding** (landed for the one-compartment kernel, `c994c78b`). The kernel's
   clearance, volume and absorption rate are lowered once per body onto the `generic_ode` tape, the
   lowering and executor its right-hand side already runs on. Each evaluation seeds only the tape's
   leaves, by index, in place of two name-keyed seed maps and a tree-walk with a name-keyed memo. It
   falls back to the tree-walk wherever the lowering refuses a node or a leaf cannot be seeded, and
   `individual_tape::the_slot_path_is_the_tree_walk_to_the_bit` holds it to the tree-walk's bits on
   every one-compartment package of the repository.
   - The other closed-form kernels (mammillary, transit, Michaelis-Menten, zero-order, matrix
     exponential, the affine `generic_ode`) each evaluate their own parameters from the seed maps.
     On the one-compartment workloads, the individual parameters were 15% of the posterior's
     gradient and 3% of the cohort's pass.
3. **Inline storage for `ForwardValue`'s derivatives** (parked; measured above). A derivative vector
   held inline up to `K` entries, on the heap beyond:
   - It cuts the allocations: 96% on the cohort, about a fifth on the posterior.
   - It is slower than the `Vec` it replaces on both workloads, at every `K` tried and on both
     stages it was applied to.
   - macOS's allocator serves these small blocks from a per-thread cache, which costs less than
     copying the larger values through the kernels' arithmetic. #256 had already tuned that
     arithmetic to reuse a vector's buffer (`*_owned`), and a moved value now carried its entries
     with it.
   - The patches are kept so the result can be measured again on another allocator or platform.
4. **A subject's lowered event schedule** (not built). The lowered stream and its step order are
   already kept per subject for a whole fit (`mantra_engine::prepared`, issue #17). What is still
   built per pass (the scheduler, its entries, the series covariate state and the binding) was 2%
   of a gradient in the table above, under the 2% the plan set for building anything.

What remains of the gap to Stan is the kernel's arithmetic over the events, the population prior,
and the plan's value update itself (`with_free_population_values` copies the body it writes). #341
left code generation for a specific model out of scope; this layer measures the general path's
overhead.

## Issue #362: decay reuse and first-order lanes

**Decay reuse** (`f82ac20e`). The one-compartment step computed `exp(-k dt)` and, with absorption,
`exp(-ka dt)` and the convolution factor at every step, though on the cohort 173 of each subject's
199 intervals are exactly 24 hours.
- The step now keeps the factors of the last interval it took inside the rates it was built from
  (`kernel_steps::one_compartment::GapMemo`). It reads them where the next interval has the same
  bits in every lane, and computes them by the same operations otherwise. A hit gives the bits a
  miss would, and a change of rates starts an empty memo.
- An interval that moves with a parameter (a model-supplied lag) is never kept.
- Every carrier and every lane pass takes the same step, so every derivative order gets the reuse.
- The cohort's pass goes from 26.5 to 17.8 µs per subject (1.49x) and its allocations from 1,790
  to 1,103. The posterior's subjects have six records whose intervals do not recur, and its gradient
  does not move.

**First-order lanes** (`37b37add`). Issue #17's lane passes ran the second- to fourth-order passes
of subjects of one shape together. The first-order pass, the one a gradient takes, stayed per
subject.
- It now runs in lanes of `FirstOrderFixed<N, F64x<L>>` on all four lane-form kernels
  (`first_order_lanes.rs`), up to twelve coordinates. Every lane runs the per-subject pass's
  operations in its order, and the records are scored by the one function the per-subject pass
  uses.
- It is reached through `lane_passes::observation_nll_joint_gradients` and its `_at` form, which
  the posterior sampler's gradient and the quadrature objective's gradient nodes take under
  `--lanes`. The table's lane rows are those entries; the stage's own row is its per-subject pass.
- Every pass was in lanes at each lane count (300 of 300 on the cohort, 8 of 8 per gradient on
  the posterior).
- The cohort's pass is 6.8 µs per subject at 2 lanes and 6.9 at 4 (2.7x the stage's own pass,
  4.1x the baseline), with allocations from 1,103 to about 80. At 8 lanes it is 8.6 µs. This
  machine's vector unit holds two `f64`, so an 8-lane value is four registers per operation; why
  that is slower than 4 was not examined.
- The posterior's gradient is 21.9, 20.6 and 19.8 µs at 2, 4 and 8 lanes against the stage's
  21.5: at best 8% faster, 1.33 times Stan's wall time per gradient.
- The added code (twelve widths, three lane counts, four kernels) makes the release binary 3.9%
  larger, and none of the fits it does not change is slower: after against before from -2.8% to
  -0.2%, with each binary against its own copy within 0.7%
  (`validation/execution/reports/execution_added_code_first_order_lanes.json`, run from `d102ec92`
  with only a report file modified).

**Which workload this helps.** The two workloads split on what a gradient is made of:
- On the cohort the kernel is most of a subject's pass. Each subject has about 190 records and 180
  doses at one interval, so both changes reach most of the pass, and together they take it from
  26.5 to 6.8 µs (3.9x).
- On the posterior the kernel is about a quarter of a gradient (the profile above). The rest is the
  plan's value update, the individual parameters, the population prior and record scoring, which
  neither change touches, and its intervals do not recur.
- So the speed-up is large where subjects have long dosing histories, with recurring intervals and
  shared record counts, and small on short sparse profiles like the calibration posterior.
- The remaining gap to Stan on the posterior (1.33 to 1.45 times its wall time per gradient, which
  is itself an upper bound on a Stan gradient) lies outside the kernel.
- Subjects share a lane pass only when they have the same kernel and the same number of records, so
  a population whose subjects all differ in record count keeps the decay reuse but takes few lane
  passes.

<!-- evidence-tier: full -->
