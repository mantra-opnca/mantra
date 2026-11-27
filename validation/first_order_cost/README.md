# The general first-order evaluation path's cost (issue #341)

Every Laplace fitter and both posterior samplers evaluate a subject's observation term and its
gradient on one general path: seed the parameters, evaluate the individual parameters, run the
kernel over the subject's events, and score each record. After b51c217d had stopped the sampler
from recompiling its plan at every leapfrog step, that path cost about 47 µs per gradient on the
calibration study's posterior, against about 17 µs for a whole Stan leapfrog step. #341 profiled it
as allocation-bound: about 60% of the samples were in the allocator.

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
experiment is a stage's commit with a patch from [`experiments/`](experiments) applied. #341 changes
the path's cost and never its results, so every stage must give the same output bits on both
workloads; the renderer fails otherwise. Every-commit evidence is the allocation count:
`crates/mantra-fit/tests/first_order_allocations.rs` fails when one sampler gradient on the
calibration posterior makes more heap allocations than the landed stages left.

On demand: `just on-demand first-order-cost` (it builds each stage: about 45 minutes for the ten).
Stan's reference is its median wall time per gradient over the Stan comparison's twenty datasets
(`validation/posterior_stan/`). That is a whole CmdStan run divided by its gradients, warm-up and
output included, so it is an upper bound on what one of Stan's gradients costs.

<!-- provenance:start -->
<!-- provenance:end -->

## Stages

<!-- stages:start -->
<!-- stages:end -->

## Cost

![Cost by stage](assets/first_order_cost.png)

<!-- cost:start -->
<!-- cost:end -->

<!-- bits:start -->
<!-- bits:end -->

<!-- reading:start -->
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
