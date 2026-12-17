# Execution: the pathway to hyper-parallel evaluation (issue #17)

Issue #17 asks whether MANTRA's data structure allows a more creative parallel engine than handing
whole subjects to worker threads, and whether the algorithms are ready for the accelerator work
planned in later tiers (#88, #58). This layer holds the evidence for that work, stage by stage. It
adds no GPU code and makes no accelerator claim.

| Stage | Delivers | Status |
|---|---|---|
| 0 | Baseline, shape census, invariance gate | measured, sections 1 to 5 |
| 1 | One execution layer over named axes | measured, section 6; quadrature-node and mixture-class axes not flattened (the ceiling in section 6 is why) |
| 2 | Plan/binding split, prepared population | measured, sections 7 and 9: the plan is shared across subject bindings, categorical levels and perturbed plans; a run keeps its subjects' execution streams and reads them as flat columns. The per-theta context and indexed leaves are not built |
| 3 | Lane kernels for the closed-form families | measured, sections 8 and 10; opt-in by the decision at gate G3 (section 10). Every closed-form family's second-order pass (random-effect, joint, occasion, lumped, held-zero) runs through one carrier hook, over a fixed-width carrier where it is faster. The second-order and fourth-order passes of `one_compartment_linear`, `mammillary_linear` and the two bolus-only kernels (Michaelis-Menten and zero-order elimination) run in lanes through one loop, bit for bit, and the Laplace, adaptive Gauss-Hermite and mixture closures take their passes that way when the runtime policy asks for lanes (`mantra fit --lanes N`, off by default). Not built and recorded as gaps in section 10: a lane form for the kernels that sum a dose history, the other passes at a mode, value passes in lanes, and reductions over flat arrays. First-order passes run in lanes since issue #362 (`validation/first_order_cost/`) |
| 4 | `matrix_exponential` lanes | measured, section 11; opt-in as every kernel's lanes are. The kernel's step, with its matrix exponential, is one source for the scalar loop and for a lane pass: each lane is scaled, squared and pivoted for itself, bit for bit. Two defects of the stage 3 lane path were found by this stage's tests and fixed, and one outside this issue was found, filed as #269 and fixed (a fit of this kernel on data with a sample before the first dose did not finish) |
| 5 | `generic_ode` lanes, behind a predeclared go/no-go | measured, section 12, and not built: the rule fixed in the plan says no go. The scalar Rosenbrock stepper, the only one with a lane form, costs several times the default at the same accuracy on the fixtures that are not stiff (section 12 has the range), and lanes do not make that up. Decided at gate G5a on 2026-10-09, after a second measurement: no go. The subject-local path is the declared device boundary for `generic_ode` |
| 6 | Relaxed numerical mode | folded into stage 7 (decided 2026-10-08): delivered there as the declared tolerance contract with one measured sub-gate, tree reductions (decided 2026-10-09) |
| 7 | Scaling evidence and the batch-operation contract | measured, section 13; the contract is [`docs/execution-contract.md`](../../docs/execution-contract.md). The stage-0 closure takes a fraction of its time on one thread and less in lanes (section 13). The relaxed mode (`mantra fit --numerical-mode relaxed`, opt-in) sums the population objective and its exact derivatives over subjects as a fixed pairwise tree through one accumulator: within the tolerance of section 13 of strict at fixed parameters, closer to the exact sum, the same at every thread count, and at fit level no farther from the strict fit than a change in a start's last bits puts it. It reaches single-level populations; what it leaves is listed. The batch boundary a device backend would implement exists with a host backend only, and carries reductions and importance weights, not a kernel pass |

<!-- r-machine:start -->
Everything measured below was measured on one machine: 14 logical cores (10 performance, 4
efficiency), Apple Silicon. Timings are medians with raw samples in the reports and are not portable
guarantees.
<!-- r-machine:end -->

## 1. The invariance gate

Restructuring how work is scheduled, stored and batched must not change a bit of any strict-mode
result. `just execution-invariance <rev>` builds a baseline commit and the working tree and compares
every case. A JSON number is printed as the shortest text that reads back to the same double, and
reading it back is exact, so equality of two reports' texts is bit equality of every number in
them. Each output is parsed and printed again with sorted keys before it is compared: that is
where a declared wire change is applied to both sides, and it means the order of a report's fields
is not part of what is compared. The cases are

- the `fit_characterization` example of issue #231: every optimizer, the occasion, group,
  group-and-occasion and group-chain fitters and their uncertainty reports, each at 1 and 4 threads;
- every `./target/release/mantra` line of the `validation` recipe, harvested from the justfile so
  the two cannot drift, run on the ambient pool as that recipe runs it; and
- the commands that recipe reaches only through examples: adaptive Gauss-Hermite fits, surface
  exploration, decisions (a scrambled Sobol' scan among them), sampling design, importance
  sampling (SIR), derived metrics, declared outputs, identifiability, mixture classification, state
  decoding and captured subject failures, at 1 and 4 threads where the command takes `--threads`.

A gate that cannot fail measures nothing, so `--control` rebuilds the baseline with one deliberate
reassociation and requires the gate to notice.

The baseline revision is recorded as `BASELINE` in `validation/scripts/execution_invariance.py`;
it is `9a46f194`, the tree of issue #278's third stage. A commit that changes results on purpose
declares the cases it alters there, and the baseline is moved forward once those have
accumulated, since a gate that expects many of its cases to differ tests little. Moving it means
committing first, running `just execution-invariance <that commit> --control`, and refreshing the
control patch if it no longer applies to the baseline's source. Each move, with how many of the
gate's cases differed and why, is in the History section at the end of this page.

<!-- generated:invariance:begin -->
Baseline `9a46f19496` against `ecc348d42d`: **319 of 349 cases identical**; 30 differ as declared.

Before comparison both builds' outputs are parsed and any declared wire change is applied to them (`migrate_wire`), so every value the two formats share must still be identical. What is declared to differ:

| Cases | Differ | Why |
|---|---:|---|
| `canonicalize/bfgs` | 1 | issue #278: the long first step that ended this fit 'converged' at 143.32 after four iterations is refused; six iterations reach 10.21 |
| `canonicalize/lbfgs` | 1 | issue #278: the long first step that ended this fit 'converged' at 143.32 after four iterations is refused; six iterations reach 2.46 |
| `stopping/lbfgs/loose-gradient` | 1 | issue #278: a trial that delivered under one percent of its predicted decrease is refused; same optimum, the plateau stops nearer it |
| `stopping/lbfgs/plateau` | 1 | issue #278: a trial that delivered under one percent of its predicted decrease is refused; same optimum, the plateau stops nearer it |
| `stopping/lbfgs/to-convergence` | 1 | issue #278: a trial that delivered under one percent of its predicted decrease is refused; same optimum, the plateau stops nearer it |
| `stopping/euclidean/loose-gradient` | 1 | issue #278: a trial that delivered under one percent of its predicted decrease is refused; same optimum, the plateau stops nearer it |
| `stopping/euclidean/plateau` | 1 | issue #278: a trial that delivered under one percent of its predicted decrease is refused; same optimum, the plateau stops nearer it |
| `stopping/euclidean/to-convergence` | 1 | issue #278: a trial that delivered under one percent of its predicted decrease is refused; same optimum, the plateau stops nearer it |
| `*/joint-simultaneous*` | 14 | issue #282: the trace's gradient_norm is the norm over (theta, w); every other leaf is identical |
| `occasion/inexact-inner` | 1 | issue #276: this fit of the three-subject occasion fixture refuses by name the trials that land on a block with no Laplace term; its estimates are identical |
| `occasion/warm-start` | 1 | issue #276: this fit of the three-subject occasion fixture refuses by name the trials that land on a block with no Laplace term; its estimates are identical |
| `occasion/warm-start-with-predictor` | 1 | issue #276: this fit of the three-subject occasion fixture refuses by name the trials that land on a block with no Laplace term; its estimates are identical |
| `stopping/occasion/loose-gradient` | 1 | issue #276: this fit of the three-subject occasion fixture refuses by name the trials that land on a block with no Laplace term; its estimates are identical |
| `stopping/occasion/plateau` | 1 | issue #276: this fit of the three-subject occasion fixture refuses by name the trials that land on a block with no Laplace term; its estimates are identical |
| `stopping/occasion/to-convergence` | 1 | issue #276: this fit of the three-subject occasion fixture refuses by name the trials that land on a block with no Laplace term; its estimates are identical |
| `uncertainty/occasion/*` | 2 | issue #276: draws at which a subject has no Laplace term are failed draws, where they were counted successful on a shifted value; issue #283: the connection-aware report's one draw read where every subject's mode search stopped short names them and is counted in the dOFV summary |

Reassociation control (`validation/execution/reassociation_control.patch`, the population objective summed over subjects in reverse order, applied to baseline `9a46f19496`): **161 of 349 cases differ** from the unpatched baseline. Groups in which none differ never reach the patched fold: they are covered by the gate but not by this particular control.

| Case group | Cases | Differ under the control |
|---|---:|---:|
| `agq` | 6 | 0 |
| `backend` | 16 | 16 |
| `base` | 27 | 27 |
| `canonicalize` | 8 | 5 |
| `classify` | 1 | 0 |
| `decode` | 1 | 0 |
| `design` | 6 | 0 |
| `design-sampling` | 2 | 0 |
| `explore` | 6 | 6 |
| `failures` | 29 | 0 |
| `fixed-metric` | 16 | 8 |
| `generic-ode` | 8 | 8 |
| `group` | 1 | 0 |
| `group-chain` | 1 | 0 |
| `group-occasion` | 1 | 0 |
| `held` | 8 | 7 |
| `identifiability` | 4 | 0 |
| `iov-lumped` | 8 | 0 |
| `metrics` | 2 | 0 |
| `mixture` | 25 | 21 |
| `occasion` | 5 | 0 |
| `outputs` | 2 | 0 |
| `predictor` | 16 | 14 |
| `recipe/bind-data` | 2 | 0 |
| `recipe/diagnostics` | 5 | 0 |
| `recipe/evaluate-population` | 12 | 1 |
| `recipe/fit` | 7 | 7 |
| `recipe/fit-occasion` | 2 | 0 |
| `recipe/geometry` | 11 | 1 |
| `recipe/information` | 3 | 0 |
| `recipe/inspect-model` | 1 | 0 |
| `recipe/inspect-occasions` | 2 | 0 |
| `recipe/simulate` | 20 | 0 |
| `recipe/sir` | 2 | 2 |
| `recipe/uncertainty` | 5 | 1 |
| `recipe/verify-bundle` | 1 | 0 |
| `rejected-occasion` | 8 | 0 |
| `sir` | 2 | 2 |
| `stopping` | 56 | 33 |
| `uncertainty/eta-only` | 3 | 2 |
| `uncertainty/group` | 2 | 0 |
| `uncertainty/group-chain` | 2 | 0 |
| `uncertainty/group-occasion` | 2 | 0 |
| `uncertainty/occasion` | 2 | 0 |
<!-- generated:invariance:end -->

## 2. Shape census: how often do subjects line up?

Batched execution across subjects needs subjects whose lowered event streams agree. The census
(`execution_shape_census`, part of `just validation`) measures that for every checked-in event
fixture at three levels. Dose amounts and observed values are lane data at every level and never
part of a signature.

<!-- generated:census-summary:begin -->
287 event fixtures found, 1 of them unreadable by design or by a load error (listed in the report), 163 with at least 8 subjects. Over those 163, the share of subjects that fill whole lane groups inside their bucket, pooled over fixtures:

| Level | Subjects agree on | 2 lanes | 4 lanes | 8 lanes | Fixtures at least 99% laned at 2 lanes |
|---|---|---:|---:|---:|---:|
| exact | same times, kinds and endpoints | 85% | 82% | 78% | 119 of 163 |
| topology | same kinds and endpoints | 96% | 94% | 88% | 135 of 163 |
| length | same lowered record count | 99% | 97% | 92% | 146 of 163 |
<!-- generated:census-summary:end -->

![Share of subjects in whole 4-lane groups, by bucket level](assets/shape_census_coverage.svg)

The six largest fixtures. "Sorted-pack padding" is the cost of ignoring buckets altogether: sort
subjects by record count, group four at a time and pad every lane to the longest in its group.

<!-- generated:census-large:begin -->
| Fixture | Subjects | Lowered records | Records per subject | Exact buckets (largest) | Topology buckets (largest) | Length buckets (largest) | Laned at 4, exact | Laned at 4, length | Sorted-pack padding at 4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `validation/large_scale/fixtures/sparse_multidose_study.events.json` | 300 | 56401 | 183 to 200 | 251 (50) | 152 (100) | 5 (100) | 16% | 99% | 0.1% |
| `validation/large_scale/fixtures/segmented_iov_cohort.events.json` | 300 | 4800 | 16 to 16 | 1 (300) | 1 (300) | 1 (300) | 100% | 100% | 0.0% |
| `fixtures/hidden_markov_shared_chain_bivariate.events.json` | 40 | 2400 | 60 to 60 | 1 (40) | 1 (40) | 1 (40) | 100% | 100% | 0.0% |
| `validation/categorical_covariates/fixtures/population_form.events.json` | 60 | 1800 | 30 to 30 | 1 (60) | 1 (60) | 1 (60) | 100% | 100% | 0.0% |
| `validation/causal_er/fixtures/dose.events.json` | 60 | 1789 | 4 to 40 | 42 (9) | 42 (9) | 23 (9) | 20% | 53% | 3.3% |
| `validation/model_composition/fixtures/chain_four.events.json` | 30 | 1710 | 57 to 57 | 1 (30) | 1 (30) | 1 (30) | 93% | 93% | 0.0% |
<!-- generated:census-large:end -->

## 3. Baseline: scaling, counters and ceilings

`just execution-baseline` runs seeded in-memory cohorts of 300, 1,000 and 10,000 subjects on the
#16 pooled design (one sixth intensive sampling, one third jittered troughs, one half sparse
opportunistic samples, 181 daily doses each) under the #16 model (one-compartment oral, three
random effects, combined error). "Closure" is one exact population gradient and observed Hessian.

### What this machine can deliver

The calibrated ceiling is what an ideally parallel compute-bound task reaches here: `T` threads
pull small units of one fixed arithmetic task from a shared counter until `T` times the
single-thread work is done. It falls below `T` on the widest row because four of the fourteen cores
are efficiency cores. The last row hands every thread the same share up front instead, so the run
lasts as long as the slowest core needs: the gap between the two rows is the cost of not balancing
load across unequal cores.

<!-- generated:baseline-ceiling:begin -->
| Threads | 1 | 2 | 4 | 8 | 14 |
|---|---:|---:|---:|---:|---:|
| Ceiling: work pulled from a shared queue | 1.00x | 2.05x | 4.05x | 8.00x | 10.85x |
| Ceiling per thread | 100% | 103% | 101% | 100% | 78% |
| Equal share handed to every thread | 1.00x | 1.99x | 3.92x | 7.72x | 9.74x |
<!-- generated:baseline-ceiling:end -->

### Thread scaling

The scheduling ceiling is the longest-processing-time bound from measured per-subject evaluation
costs: the best any scheduler can do while a subject stays an indivisible task. Results are
bitwise identical across thread counts in every row; the run fails otherwise.

<!-- generated:baseline-scaling:begin -->
| Subjects | Threads | Evaluation (s) | Speed-up | Closure (s) | Speed-up | Closure efficiency | Closure efficiency against the ceiling | Scheduling ceiling |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 300 | 1 | 0.370 | 1.00x | 1.770 | 1.00x | 100% | 100% | 1.00x |
| 300 | 2 | 0.209 | 1.77x | 0.976 | 1.81x | 91% | 88% | 2.00x |
| 300 | 4 | 0.110 | 3.36x | 0.530 | 3.34x | 83% | 82% | 4.00x |
| 300 | 8 | 0.056 | 6.66x | 0.265 | 6.67x | 83% | 83% | 7.94x |
| 300 | 14 | 0.042 | 8.80x | 0.192 | 9.20x | 66% | 85% | 13.81x |
| 1,000 | 1 | 1.228 | 1.00x | 5.910 | 1.00x | 100% | 100% | 1.00x |
| 1,000 | 2 | 0.701 | 1.75x | 3.241 | 1.82x | 91% | 89% | 2.00x |
| 1,000 | 4 | 0.324 | 3.80x | 1.622 | 3.64x | 91% | 90% | 4.00x |
| 1,000 | 8 | 0.184 | 6.69x | 0.935 | 6.32x | 79% | 79% | 8.00x |
| 1,000 | 14 | 0.138 | 8.89x | 0.619 | 9.55x | 68% | 88% | 13.95x |
| 10,000 | 1 | 12.390 | 1.00x | 58.773 | 1.00x | 100% | 100% | 1.00x |
| 10,000 | 2 | 7.109 | 1.74x | 32.374 | 1.82x | 91% | 88% | 2.00x |
| 10,000 | 4 | 3.637 | 3.41x | 17.471 | 3.36x | 84% | 83% | 4.00x |
| 10,000 | 8 | 1.766 | 7.02x | 8.481 | 6.93x | 87% | 87% | 8.00x |
| 10,000 | 14 | 1.368 | 9.06x | 6.276 | 9.36x | 67% | 86% | 14.00x |
<!-- generated:baseline-scaling:end -->

![Speed-up against the calibrated ceiling](assets/baseline_scaling.svg)

### A pool per call, on a small population

A requested thread count builds a pool inside every population-level call and tears it down
afterwards. On a large population that is noise. On a small one, where an evaluation takes a few
milliseconds and a fit makes thousands of them, it is not. Median wall time of one evaluation over
400 calls:

<!-- generated:baseline-small:begin -->
| Workload | Subjects | Ambient pool (ms) | Requested 1 thread (ms) | Requested widest (ms) | Widest against ambient |
|---|---:|---:|---:|---:|---:|
| covariate model, 60 subjects | 60 | 1.18 | 7.40 | 2.57 | 2.17x |
| two-class mixture, oral fixture | 2 | 0.40 | 0.86 | 0.87 | 2.20x |
<!-- generated:baseline-small:end -->

### What one evaluation repeats

Counters from `mantra_engine::telemetry::Recorder::execution`, one thread. They are identical at
the widest thread count; the script fails if they are not.

<!-- generated:baseline-counters:begin -->
| Subjects | Operation | Pools built | Event-stream lowerings per subject | Mode iterations per subject | Value calls per subject | Hessian calls per subject | Joint-derivative calls per subject | Line searches accepted at the first trial |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 300 | evaluation | 1 | 20.0 | 7.3 | 12.7 | 7.3 | 0.0 | 98% of 1,878 |
| 300 | closure | 1 | 22.0 | 7.3 | 12.7 | 7.3 | 2.0 | 98% of 1,878 |
| 1,000 | evaluation | 1 | 20.1 | 7.3 | 12.8 | 7.3 | 0.0 | 98% of 6,275 |
| 1,000 | closure | 1 | 22.1 | 7.3 | 12.8 | 7.3 | 2.0 | 98% of 6,275 |
| 10,000 | evaluation | 1 | 20.2 | 7.3 | 12.8 | 7.3 | 0.0 | 98% of 63,225 |
| 10,000 | closure | 1 | 22.2 | 7.3 | 12.8 | 7.3 | 2.0 | 98% of 63,225 |
<!-- generated:baseline-counters:end -->

### Unit cost times count

The measured cost of lowering one subject's event stream, times how often it happens.

<!-- generated:baseline-overheads:begin -->
| Subjects | Operation | One-thread time (s) | One lowering (microseconds) | Lowerings | Lowering total (s) | Share of the one-thread time | Pool builds total (ms) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 300 | evaluation | 0.370 | 5.4 | 5,997 | 0.032 | 9% | 0.20 |
| 300 | closure | 1.770 | 5.4 | 6,597 | 0.035 | 2% | 0.20 |
| 1,000 | evaluation | 1.228 | 5.5 | 20,061 | 0.110 | 9% | 0.20 |
| 1,000 | closure | 5.910 | 5.5 | 22,061 | 0.121 | 2% | 0.20 |
| 10,000 | evaluation | 12.390 | 5.6 | 201,638 | 1.134 | 9% | 0.21 |
| 10,000 | closure | 58.773 | 5.6 | 221,638 | 1.247 | 2% | 0.21 |
<!-- generated:baseline-overheads:end -->

### Where single-thread time goes

Measured on the current tree, not at stage 0. Each workload is looped in its own process while
macOS `sample(1)` suspends it every millisecond and records every thread's stack
(`validation/scripts/execution_attribution.py`). Only samples of a thread that was working are
counted; a thread parked in a wait is counted apart and enters no share. A structural frame (model
compilation, plan binding, event lowering and scheduling, record placeholders) anywhere in the
stack claims the sample, because that work is repeated per call whatever it was doing inside;
otherwise the innermost frame that names a category decides.

**Why an out-of-process wall-clock sampler.** A SIGPROF sampler inside the process does not give
shares of time: the signal lands on whichever thread the kernel picks, so a caller's thread
waiting on its one worker is sampled as work (its "thread pool" column reached 61%), and allocator
frames are counted far above their cost (with one allocation site removed as an experiment, the
sampled allocation share of the 300-subject fit fell from 42% to 16% while the fit's wall time
moved 2%; the wall-clock sampler gives that site about 1%). Stage 0's table was taken that way and
is withdrawn; the one-run timings of that report were taken before sampling started and are kept
(section 7 uses them). A share in the table below is still a count of samples, so a finding that
matters is confirmed by timing the code with the work removed before anything is built on it;
sections 6 and 7 do that for every change they report.

<!-- generated:attribution:begin -->
| Workload | Mean run (ms) | Working samples | jet arithmetic | allocation and copying | event lowering and scheduling | jet index arithmetic | other | ordered maps and identifiers | plan binding | model compilation | mode search and linear algebra | elementary functions | everything else |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pooled design, 300 subjects: evaluation | 207.42 | 4,478 | 34% | 8% | 52% | 0% | 2% | 1% | 0% | 0% | 0% | 3% | 0% |
| pooled design, 300 subjects: closure | 1068.60 | 4,528 | 63% | 14% | 13% | 7% | 0% | 0% | 0% | 0% | 0% | 1% | 2% |
| covariate model, 60 subjects: evaluation | 2.41 | 4,504 | 18% | 38% | 16% | 0% | 4% | 7% | 8% | 0% | 2% | 2% | 5% |
| covariate model, 60 subjects: closure | 8.42 | 4,515 | 33% | 35% | 6% | 13% | 2% | 3% | 3% | 0% | 1% | 1% | 4% |
| two-class mixture: evaluation | 0.32 | 4,467 | 21% | 36% | 10% | 0% | 11% | 8% | 6% | 0% | 3% | 2% | 4% |
| fit: no covariate, 48 subjects | 149.12 | 4,492 | 43% | 25% | 4% | 17% | 3% | 2% | 0% | 2% | 2% | 1% | 2% |
| fit: covariate model, 60 subjects | 113.08 | 4,483 | 31% | 36% | 5% | 10% | 4% | 3% | 3% | 3% | 1% | 1% | 3% |
| fit: pooled design, 300 subjects | 4840.25 | 4,489 | 61% | 14% | 16% | 6% | 1% | 0% | 0% | 0% | 0% | 1% | 1% |
| fit-occasion: 50 subjects | 134.75 | 4,525 | 20% | 46% | 9% | 0% | 7% | 5% | 0% | 8% | 3% | 0% | 1% |
<!-- generated:attribution:end -->

![Attribution of single-thread samples](assets/attribution.svg)

Which part of a fit the same samples were in:

<!-- generated:attribution-phases:begin -->
| Fit | Laplace closure: gradient and Hessian | metric: expected information | objective evaluation and mode search | model compilation | fit driver | outside the fit |
|---|---:|---:|---:|---:|---:|---:|
| fit: no covariate, 48 subjects | 75% | 12% | 9% | 2% | 1% | 0% |
| fit: covariate model, 60 subjects | 62% | 15% | 17% | 3% | 3% | 0% |
| fit: pooled design, 300 subjects | 76% | 11% | 12% | 0% | 1% | 0% |
| fit-occasion: 50 subjects | 55% | 19% | 17% | 8% | 1% | 0% |
<!-- generated:attribution-phases:end -->

**A phase is named by its own frames only.** The default-optimizer fits form no Hessian-vector
product: at each accepted step the optimizer takes the exact gradient and Hessian from the
Laplace closure, and the closure's fourth-order pass over each subject is where the time is. A
rule that matched the name of the default optimizer's entry point (`fit_rtr_with_hessian_action`),
which is on every stack of such a fit, attributes 81% to 85% of those fits to Hessian-vector
products and none to the closure; `validation/scripts/test_execution_attribution.py` holds the
rule to its own frames with the stacks that misled it.

### Memory

Peak incremental live Rust heap, one thread, from a separate allocator-instrumented build.

<!-- generated:memory:begin -->
| Subjects | Records | Population in memory (MiB) | Per record (bytes) | Evaluation peak (MiB) | Closure peak (MiB) | Closure peak per subject (KiB) |
|---:|---:|---:|---:|---:|---:|---:|
| 300 | 56,394 | 24.6 | 458 | 0.6 | 91.2 | 311 |
| 1,000 | 187,982 | 82.0 | 458 | 1.7 | 303.5 | 311 |
| 10,000 | 1,880,016 | 820.0 | 457 | 16.5 | 3035.4 | 311 |
<!-- generated:memory:end -->

## 4. What stage 0 found

Each line is computed from the reports above by `execution_evidence.py`.

<!-- generated:findings:begin -->
1. **Scaling is lost early, not only at the widest row.** The closure runs 9.2x to 9.5x faster on 14 threads, which is 85 to 88% of the 10.9x this machine can deliver. On two threads it already reaches only 88 to 89% of the ceiling.
2. **Subject granularity is not the limit at these sizes.** The scheduling ceiling at 14 threads is 13.8x or better in every cohort, well above what is achieved.
3. **Trial steps are not worth batching.** 98% of conditional-mode line searches accept their first trial, so evaluating several trial steps at once would mostly compute steps that are thrown away.
4. **Every evaluation repeats the same preparation.** A subject's event stream is lowered and re-sorted 20 times per population evaluation.
5. **Binding a subject of a covariate model repeated work on every bind.** Stage 0 put a share on this from an in-process sampler; those shares are withdrawn (section 3). What removing the work gained is measured by timing in section 7.
6. **A fit's single-thread time is higher-order derivative arithmetic and the storage around it.** Measured on the current tree by wall-clock sampling, not at stage 0: on the 300-subject fit 61% of the working thread's samples are jet arithmetic, 6% the index arithmetic that locates a jet's entries, and 14% allocation and copying.
7. **A pool per call is costly on small populations.** One evaluation with a requested pool of 14 threads takes 217 to 220% of the time the same evaluation takes on the ambient pool of the same width.
8. **The population is held in a wasteful form.** It occupies 457 bytes per event record (820 MiB at 10,000 subjects), and one closure peaks at 3.0 GiB there.
9. **Exact shape buckets do not survive realistic sampling, length buckets do.** On the #16 cohort 16% of subjects fill whole four-lane groups under an exact match and 99% under a length match; sorting by length and padding costs 0.1% extra steps.
<!-- generated:findings:end -->

What these do and do not show:

- Findings 4 to 8 size the work a shared plan, a prepared population and a single execution layer
  remove. They are measured on one closed-form model family and two small fixtures; the
  `generic_ode` path is not profiled here and has its own predeclared gate in stage 5.
- Finding 1 does not say why efficiency is lost on two threads. Allocator contention is a
  candidate, given finding 6, but nothing here separates it from other shared-resource effects.
- The attribution is sampled and varies between runs. The scaling, counter and memory tables are
  deterministic in everything but wall time.

## 5. A defect found on the way

Building the gate turned up a crash in delivered code: `mantra design-sampling` with a
simulation-estimation request aborted with a stack overflow when `--threads` was at least 2. Each
replicate fit fanned out into thread pools from a worker of the pool that held the other
replicates, and a rayon worker that waits on nested work keeps executing its own pool's queued
jobs, so the next replicate fit started on top of the waiting one; the backtrace showed the replicate
fits nested on one worker stack. Replicates now run on independent workers, each with a private pool
holding its share of the thread budget (`mantra-design/src/sampling/simest.rs`,
`map_replicates`), and its unit tests include the shared-pool arrangement as a control that still
nests. The report is bitwise unchanged at every thread count.

The same arrangement, an outer parallel loop whose tasks fan out again, existed in SIR candidate
draws, surface-exploration points and decision candidate scans. None crashed on its fixture, and
two of them ran on enlarged stacks, which delays the nesting rather than preventing it. All four
now run through the execution layer's outer axis (section 6).

## 6. Stage 1: one execution layer

`crates/mantra-exec` is now the only crate that schedules parallel work: no other crate depends on
rayon, so a thread pool or a parallel iterator anywhere else does not compile, and
`validation/scripts/check_execution_layer.py` (run by `just check`) fails if the dependency comes
back or an example reaches rayon another way. It has three kinds of entry point.

- **`scope(threads, work)`** runs a parallel region under a thread request. A region entered from
  inside another region runs in place on the enclosing pool, whatever it asks for, so the outermost
  request is the ceiling on the work running at once. The calling thread keeps the pool it entered
  for its next region of the same width. Each of the 44 "build a pool, install, drop it" call
  sites is now a `scope` call; before, a fit asking for eight threads built a pool per objective,
  gradient and Hessian-vector evaluation, each from a worker of the pool above it.
- **`map_outer(axis, threads, count, task)`** runs an outer axis: tasks that are each a parallel
  computation (replicate fits, SIR draws, exploration points, decision candidates). The thread
  budget is split between `min(budget, count)` workers; each worker is a plain thread that owns a
  private pool and claims task indices one at a time. Nothing but the worker's own loop is ever
  handed to that pool from outside, so the wait of one task cannot run another, which is the
  structural form of the fix in section 5.

- **`map`, `map_indexed`, `try_map`** run a leaf axis inside the current region: tasks that open
  no parallel work of their own (one subject's likelihood, one group's closure). Results are in
  index order. `try_map` returns the error of the lowest failing index: tasks above an index
  already known to have failed are skipped, and every task below the lowest failure runs, so which
  error a failed population reports is a property of the data. The collect it replaces kept
  whichever error arrived first. 22 call sites took that scheduling-dependent form, among them
  the observed-Hessian and score decompositions, the expected-information assemblies, the
  implicit-function-theorem closures and uncaptured simulation.

What the unit tests in `mantra-exec` pin, each with the arrangement it replaces as a control that
still fails:

| Property | Test | Control |
|---|---|---|
| The wait of an outer task never runs another outer task | stack depth of outer tasks is 1 with nested regions of any requested width, on one-thread and several-thread workers | the same workload as tasks of one shared pool nests deeper than 1 |
| The outermost request is a ceiling | 12 tasks under a request of 3, each opening a region that asks for 8: at most 3 leaves run at once | a pool per call runs more than 3 at once |
| A nested region inherits | a region asking for 11 inside one of 3 sees 3 threads and runs on the calling thread | none |
| The budget is split, remainder included | 7 threads over 3 tasks gives workers of 3, 2 and 2 | none |
| Results are in index order | outer and leaf axes, every thread request, including none | none |
| A failed leaf axis reports its lowest failing index | the first item fails after 40 ms, the upper half at once: item 0 is reported, eight times out of eight | a first-to-arrive collect reports an item of the upper half |
| Tasks below the lowest failure all run | 200 tasks failing from index 150: indices 0 to 150 all ran | none |

A leaf task is meant to open no parallel work: one that does is an outer task run as a leaf, and
its thread then waits with its siblings queued behind it. The layer counts every region, leaf axis
and outer axis opened from inside a leaf task (`regions_inside_leaf_tasks`; a unit test opens 24
and reads 24 back). Instrumented to record each one, the whole workspace test suite produced
none, so the rule holds for every path the tests reach, and the engine and fit tests below assert
zero.

What a fit, an outer axis of fits and an importance-sampling run ask of the layer
(`crates/mantra-fit/tests/execution_layer.rs`; the counts are deterministic, and that test fails
if they drift from this table):

<!-- generated:layer-counters:begin -->
48 subjects, `validation/geometric_uncertainty (positive_initial model, population events)`.

| Quantity | one fit, 8 rtr iterations (2 threads requested) | six such fits as an outer axis (3 threads requested) | importance sampling, 24 candidate draws (3 threads requested) |
|---|---:|---:|---:|
| Pools built | 1 | 3 | 4 |
| Regions entered from the caller's thread | 1 | 0 | 8 |
| Regions that inherited the enclosing one | 37 | 228 | 24 |
| Outer axes | 0 | 1 | 1 |
| Outer-axis workers | 0 | 3 | 3 |
| Leaf axes mapped | 38 | 228 | 32 |
| Subject tasks | 1,824 | 10,944 | 1,536 |
| Regions opened inside a leaf task | 0 | 0 | 0 |
| Leaf axes mapped outside every region | 0 | 0 | 0 |
| Thread requests not honoured | 0 | 0 | 0 |
<!-- generated:layer-counters:end -->

One fit builds one pool and enters one region; every population evaluation, gradient and
Hessian-vector product inside it inherits that region, where before the layer each built a pool
of its own. Six fits as an outer axis on three workers build three pools, none per fit, and every
one of those fits equals the fit run alone, per-iteration evaluation counts included. Those counts
are kept per thread, so a fit started on top of another fit's stack would corrupt them.

The error-order property is also tested where it is used
(`an_uncaptured_failure_is_the_first_failing_subjects_at_every_thread_count`, `mantra-information`):
a population whose first subject fails after 6,000 records and whose other sixteen fail at once
reports the first subject at 1, 2 and 8 threads. With `try_map` swapped for a first-to-arrive
collect that test fails, naming one of the sixteen.

Results are unchanged: the gate in section 1 is run against the commit before this stage, and now
also covers SIR at one and four threads and a scrambled Sobol' decision scan, the one decision
strategy whose candidates run in parallel.

### The numerical mode in the wire format

`RuntimePolicy` carried `deterministic: true`, a required flag that no code branched on, and
report and simulation provenance copied it out. It is gone. In its place:

- `RuntimePolicy.execution` is an `ExecutionPolicy` with one field, `numerical_mode`, whose only
  value is `strict`: every reduction is a left fold in canonical index order, with no fused
  multiply-add and no reassociation. A default policy serializes without the field. A policy that
  still carries `deterministic` is rejected as an unknown field, as is any other numerical mode;
  neither is accepted and ignored.
- Reports that stated `deterministic` now state `execution: {numerical_mode, reduction}`
  (`ExecutionProvenance`), which is the claim the gate in section 1 actually tests. The simulation
  report's free-text `scheduler` label went with it; its `threads` field stays, as a record of the
  pool width and nothing a result depends on.

Thread counts are deliberately not part of `ExecutionPolicy` or `ExecutionProvenance`: they never
change a result. A relaxed mode and a batching choice are later stages of this issue and will be
added to these types when they exist, not named in advance.

The committed artifacts that carried the old fields were rewritten in place, and
`just validation` was then run against them: it regenerated some of them with other content (fields
added by earlier work whose artifacts had not been refreshed) and none with a different
`execution` or policy shape (the counts are in History). The gate treats this as a declared wire change (section 1).

### Parallel efficiency: adaptive Gauss-Hermite before and after

<!-- r-agq-intro:start -->
The adaptive Gauss-Hermite objective was the workload whose efficiency the issue's plan singled out:
24 subjects on 8 threads reached 50% to 78%, and the explanation on record was that the subject is
the only unit of work. `just agq-parallel-scaling` re-measures the grid
(`validation/agq/efficiency.md` has every thread count, the value and the observed Hessian, and
complete fits); the report from before the layer is kept beside it.
<!-- r-agq-intro:end -->

<!-- generated:layer-agq:begin -->
| Cell | n | 8 threads before (ms) | After (ms) | Efficiency at 8 before | After | Ceiling of one task per subject |
|---|---:|---:|---:|---:|---:|---:|
| q=2 matrix_exponential, 24 subjects | 3 | 11.7 | 5.7 | 50% | 73% | 95% |
| q=2 matrix_exponential, 24 subjects | 5 | 14.5 | 8.5 | 58% | 81% | 97% |
| q=2 matrix_exponential, 24 subjects | 9 | 24.9 | 18.3 | 68% | 85% | 98% |
| q=2 matrix_exponential, 24 subjects | 15 | 49.1 | 44.9 | 78% | 85% | 99% |
| q=2 matrix_exponential, 96 subjects | 5 | 42.3 | 32.1 | 80% | 87% | 100% |
| q=2 matrix_exponential, 96 subjects | 9 | 80.4 | 72.2 | 84% | 88% | 100% |
| q=3 matrix_exponential, 24 subjects | 3 | 17.1 | 10.7 | 63% | 80% | 100% |
| q=3 matrix_exponential, 24 subjects | 5 | 35.4 | 29.2 | 75% | 89% | 99% |
| q=2 generic_ode, 24 subjects | 5 | 40.3 | 8.5 | 75% | 81% | 98% |
| q=2 generic_ode, 24 subjects | 9 | 99.6 | 18.3 | 78% | 88% | 100% |
<!-- generated:layer-agq:end -->

![Adaptive Gauss-Hermite efficiency at 8 threads](assets/execution_layer_agq.svg)

<!-- r-agq-bullets:start -->
- **Keeping the pool recovered most of what was lost.** Nothing about the kernels or the unit of
  work changed; each call used to build its own pool, and the caller's thread now keeps the one it
  entered. Results are bitwise equal to the one-thread result in every cell, before and after.
- **One task per subject is not the remaining limit.** The ceiling column assigns whole subjects to
  threads as evenly as each subject's own one-thread gradient time allows (longest first onto the
  least-loaded thread). It is 95% to 100% on every cell, so splitting subjects into quadrature-node
  tasks could recover at most the few points between that ceiling and 100%.
- **The 10 to 23 points between measured and the ceiling are not explained here.** The machine
  delivers 8.0x on 8 threads for pure computation (section 3), and the Laplace closure shows the
  same shortfall at two threads already (finding 1 of section 4). Granularity is ruled out by the
  ceiling; allocation and per-subject plan binding, which stage 2 removes, are candidates and have
  not been isolated.
<!-- r-agq-bullets:end -->

### Wall time against the previous build

<!-- generated:layer-timing:begin -->
Baseline `503bc80b8b` against a dirty working tree on `503bc80b8b`, 14 logical cores. Each cell is the median wall time of the release CLI over the row's repetitions (raw samples in the report); `ambient` is no `--threads`.

| Command | Outer axis | Threads requested | Outer loop before | Before (s) | After (s) | Before / after | Output |
|---|---|---:|---|---:|---:|---:|---|
| design-sampling, oral | 400 replicate fits per schedule | ambient | every core | 9.910 | 9.843 | 1.01x | identical |
| design-sampling, oral | 400 replicate fits per schedule | 2 | the request | 39.445 | 39.867 | 0.99x | identical |
| design-sampling, oral | 400 replicate fits per schedule | 4 | the request | 19.794 | 19.720 | 1.00x | identical |
| design-sampling, oral | 400 replicate fits per schedule | 8 | the request | 11.487 | 11.691 | 0.98x | identical |
| design-sampling, iv bolus | replicate fits | ambient | every core | 0.555 | 0.557 | 0.99x | identical |
| design-sampling, iv bolus | replicate fits | 1 | the request | 0.397 | 0.403 | 0.99x | identical |
| design-sampling, iv bolus | replicate fits | 4 | the request | 0.334 | 0.339 | 0.99x | identical |
| sir | 200 candidate draws per stage | ambient | every core | 0.298 | 0.307 | 0.97x | identical |
| sir | 200 candidate draws per stage | 1 | every core, request ignored | 0.398 | 2.338 | 0.17x | identical |
| sir | 200 candidate draws per stage | 4 | every core, request ignored | 0.469 | 0.693 | 0.68x | identical |
| sir | 200 candidate draws per stage | 8 | every core, request ignored | 0.522 | 0.398 | 1.31x | identical |
| explore, Sobol' points | exploration points | ambient | every core | 0.026 | 0.026 | 0.98x | identical |
| explore, Sobol' points | exploration points | 1 | the request | 0.046 | 0.049 | 0.94x | identical |
| explore, Sobol' points | exploration points | 4 | the request | 0.032 | 0.021 | 1.52x | identical |
| design, Sobol' scan | 128 decision candidates | ambient | every core | 0.043 | 0.041 | 1.05x | identical |
| design, Sobol' scan | 128 decision candidates | 1 | every core, request ignored | 0.058 | 0.191 | 0.30x | identical |
| design, Sobol' scan | 128 decision candidates | 4 | every core, request ignored | 0.067 | 0.069 | 0.98x | identical |
| fit, 8 subjects | none: one fit | ambient | every core | 0.037 | 0.037 | 0.99x | identical |
| fit, 8 subjects | none: one fit | 1 | the request | 0.088 | 0.082 | 1.08x | identical |
| fit, 8 subjects | none: one fit | 4 | the request | 0.051 | 0.034 | 1.48x | identical |
| fit, 8 subjects | none: one fit | 8 | the request | 0.052 | 0.033 | 1.58x | identical |
| fit, 8 subjects, AGQ 5 nodes | none: one fit | ambient | every core | 0.079 | 0.080 | 0.99x | identical |
| fit, 8 subjects, AGQ 5 nodes | none: one fit | 4 | the request | 0.124 | 0.096 | 1.29x | identical |
| fit, 8 subjects, AGQ 5 nodes | none: one fit | 8 | the request | 0.108 | 0.073 | 1.47x | identical |
| fit, 300 subjects | none: one fit | ambient | every core | 2.498 | 2.487 | 1.00x | identical |
| fit, 300 subjects | none: one fit | 1 | the request | 19.379 | 19.350 | 1.00x | identical |
| fit, 300 subjects | none: one fit | 4 | the request | 5.956 | 5.728 | 1.04x | identical |
| fit, 300 subjects | none: one fit | 8 | the request | 3.347 | 3.215 | 1.04x | identical |
| fit, 300 subjects | none: one fit | 14 | the request | 2.670 | 2.502 | 1.07x | identical |
<!-- generated:layer-timing:end -->

![Wall time before and after the execution layer](assets/execution_layer_timing.svg)

How to read it:

- **Small fits under a thread request are faster**, because the pool is built once instead of once
  per evaluation. On 300 subjects the pools were already a small share of the work and the change
  is within a few percent.
- **Three rows are slower, and all three are a thread request being honoured for the first time**
  (SIR at one and four threads, the decision scan at one). SIR's draw loop and the decision scan
  ran on every core whatever `--threads` said; the request only sized the pools nested inside each
  task. At `--threads 1` they are now serial, which is what was asked for. Their ambient rows,
  where both builds use every core, are unchanged.
- **`design-sampling` is unchanged**: section 5's fix already had this shape, and it now uses the
  shared implementation.

This table is wall time of whole commands on small fixtures, taken when the pools and outer axes
moved behind the layer and before the leaf axes did. It does not measure pool builds per fit or
parallel efficiency; those are the stage 1 gate's measurements.

### A correction: leaf axes that ran outside every region

Stage 1 reported that a thread request is honoured, on the evidence of two counters: no region
opened inside a leaf task, and no request met on a foreign pool's thread. Neither counts a leaf
axis mapped by a thread that is in no pool and in no region at all, and such an axis runs on the
ambient pool, every core, whatever thread count the work above it was given. The wall-clock
sampler of section 3 exposed it: an occasion fit under a one-thread request showed fourteen
parked threads beside the one worker.

- **What was affected.** A function that maps subjects but takes no runtime policy relies on its
  caller to have opened the region: the occasion-aware and group-aware population evaluations, the
  `eta = 0` expected FIM and the Gauss-Newton operator at supplied modes. `mantra fit` was not
  affected, because the optimizer dispatch runs the whole fit inside one region. The occasion,
  group, group-chain and group-and-occasion fits and their uncertainty estimators opened none, so
  their objective evaluations and parts of their metrics ran on every core; so did the
  information dispatcher's `eta = 0` and Gauss-Newton kinds under a policy (geometry,
  identifiability), and the uncertainty metric fields.
- **What it did not affect.** No result: every one of these is thread-count invariant and the
  gate of section 1 compares them at one and four threads. It affected how many cores were used,
  and therefore the one-thread rows of any timing of those commands.
- **What changed.** Those fits and estimators now run inside one region each, as `mantra fit`
  does, and each policy-taking function that reaches a policy-less operator opens the region
  itself. The execution layer counts every leaf axis mapped outside a region
  (`leaf_axes_outside_regions`), and the tests of the table above and of section 7 hold it at
  zero for the Rtr fit, the simultaneous fit, importance sampling, the covariate fits and the
  occasion fit. A command that takes no `--threads` at all (`evaluate-population`,
  `information`, `diagnostics`) still runs on the ambient pool, which is what it is asked.

| Property | Test | Control |
|---|---|---|
| A leaf axis mapped outside every region is counted; inside a region with a request, or one entered with none, it is not; leaving the region ends its cover | `mantra-exec`: `tests/unscoped_leaf_axes.rs` | the three unscoped maps of the test are the positive control: they are counted |
| The fits and importance sampling map no leaf axis outside a region | `mantra-fit`: `tests/execution_layer.rs`, `tests/plan_binding.rs` | before the change the occasion fit of the second test mapped its objective's subjects outside every region |

## 7. Stage 2: per-subject work that is no longer repeated

Stage 2 changes what an evaluation repeats for every subject and nothing it computes. Each step
replaces the path before it, which the decision recorded for this issue allows only when the gate of
section 1 finds every case identical.

### A shared plan and a per-subject binding

A compiled model used to be one value that was also the subject's binding: giving a subject its
covariate values copied the whole plan, and so did naming the mixture class of an evaluation pass.
`ExecutableModelPlan` is now a shared compiled body and a small binding beside it (the subject's
resolved covariate values and the mixture class of the pass). Cloning a plan shares the body; a
write to a body field copies the body first if another plan still shares it, which is what
`let mut plan = other.clone(); plan.field = ...` always did, so no caller changed meaning.

The copy turned out to be the smaller cost. Before binding, the engine asks the plan whether it
reads a numeric covariate, a categorical covariate or a marker series, several times per bind, and
each answer was worked out from scratch by serializing every endpoint's likelihood to JSON and
walking the result. Those answers depend on the body alone, so they are now scanned once per body,
shared by every plan on that body, and dropped by any write to it. Stage 0's sampler pointed at
binding and its shares are withdrawn (section 3); that the serialization was the larger cost is
a timing result of those steps, on one thread (History, `a3b89d39`); the table at the end of this
section is the regenerated total.

| Property | Where it is tested | Control |
|---|---|---|
| A clone and a covariate binding share the body; a write copies it once and leaves the other holders untouched; a recompiling setter keeps the binding | `mantra-model`: `a_plan_shares_its_body_with_its_clones_and_bindings` | none: the assertions are the sharing itself |
| What a plan reads is one scan per body, equals a fresh scan at every step, and never outlives a write | `mantra-model`: `what_a_plan_reads_is_scanned_once_per_body_and_never_outlives_a_write` | with the reads kept across a write, a plan whose categorical level was already resolved still reports the covariate: the test fails |
| A covariate population evaluation binds every subject, fewer times than it evaluates it (a mode search's passes bind once per subject kernel program, issue #425), copies no body and scans at most once | `mantra-engine`: `tests/execution_telemetry.rs` | none: counts |
| A body rewritten for a set of categorical levels is shared by every plan bound to those levels, each with its own covariate values; another level set gets its own rewrite; a write to the unlevelled body, copied or in place, discards what was kept | `mantra-model`: `a_body_levelled_for_a_categorical_covariate_is_kept_per_level_set` | each kept body is compared with a rewrite made by a plan that shares nothing; with the level set ignored, or with what was kept surviving an in-place write, the test fails |
| A perturbed plan is the setter's own plan at one coordinate moved by the step, built on the first request and never again; a plan that cannot be built fails whenever it is asked for and only then; a request at another step is refused | `mantra-information`: `perturbed_plans` unit tests | the setter is the reference: each shared plan is compared with a plan built directly |
| A fit's compilations do not scale with its subjects | `mantra-fit`: `tests/plan_binding.rs` | with the plans rebuilt per subject the 60-subject fit compiles 2,211 times against 301 for 8 subjects, and the occasion fit 10,516 times: both assertions fail |
| The counts below | `mantra-fit`: `tests/plan_binding.rs`, compared with the committed report by `just check` | none: counts |

<!-- generated:prepared-counters:begin -->
One fit of each model (rtr, 8 iterations, 2 threads unless the row says otherwise). A cell `a to b` is the count with only the plan shared (the first step below), then the count now. The subject bindings are those of the earlier count plus one per subject, for the conditional-Hessian audit a fit now ends with (issue #271).

| Model | Subjects | Subject bindings | Plan bodies copied | Model compilations | Scans of what the plan reads |
|---|---:|---:|---:|---:|---:|
| numeric covariate (validation/covariates) | 60 | 8,847 | 0 to 0 | 2,211 to 87 | 2,229 to 105 |
| categorical covariate (validation/categorical_covariates, sex) | 60 | 2,700 | 2,580 to 34 | 1,968 to 80 | 3,185 to 131 |
| no covariate (validation/basic) | 8 | 0 | 0 to 0 | 301 to 77 | 317 to 93 |
| occasion model, 4 iterations (validation/iov_lumped_eta) | 50 | 0 | 0 to 0 | 10,516 to 226 | 2,505 to 55 |
<!-- generated:prepared-counters:end -->

How to read it:

- **A numeric covariate copies nothing per subject**: thousands of bindings, no body copied.
- **A categorical covariate copies the body once per set of levels, not once per binding.** Its
  level is resolved by rewriting the expressions that read it, which is a write, so every binding
  used to copy the body (the first number of that cell). The rewritten body depends on the body
  and the levels alone, so a body now keeps the rewrite for each set of levels it has been asked
  for, and every further subject at those levels shares it with its own binding beside it.
- **The compilation columns are the second finding, and the larger one.** A recompiling setter
  is expected once per candidate parameter point. A fit was compiling its model thousands of
  times instead, with or without covariates, because of the next subsection.

### Perturbed plans, built once per evaluation

Several derivatives are central differences in a plan's own coordinates: the residual block of
the expected information, which is the fit's metric, and the log-determinant term of the occasion,
group, group-chain and group-and-occasion closures. Each difference needs the plan at a coordinate
plus and minus a step, and placing a plan there recompiles the model. All of these built the
perturbed plans inside the loop over subjects (or groups), although a perturbed plan depends on
the plan and the step and on nothing about the subject. One shared set per evaluation replaces
them: a plan is built the first time any subject asks for it, a failure to build one is kept and
handed to every subject that asks, and nothing is built ahead of a request, so each subject sees
the plans and the errors it would have produced itself, in the same order.

The compilation and scan cells of the table above are the same fits before and after that
change. The bindings are identical in both, as they must be: the fits compute the same thing. What one recompilation costs is in History (`73c0d782`).

### One function for each repeated shape

The loops that held the repeated work were themselves copies of one another. Sharing only the
perturbed plans would have left those copies in place, each a separate site for any later change
to how the subject axis or a difference is executed. They are now one function each, which is
where a lane or device implementation of that operation attaches:

- **The subject axis under the failure policy** (`mantra-information/src/subject_axis.rs`).
  `map_subjects` runs a per-subject task over a population under the thread request and returns
  the successful subjects in population order and the ids of the failed ones: without capture the
  first failing subject in population order aborts the call, with capture a failure is left out
  and named, and every subject failing is an error naming the stage. `settle` applies the same
  policy to results that were dispatched elsewhere (several populations in one region). Ten
  population-level functions carried their own copy of this, with the subject's task written out
  once per policy branch: the observed Hessian, the score outer product, the Omega and residual
  expected information, the two implicit-function-theorem closures, the Hessian-vector operator
  construction, the adjoint gradient, the occasion closure and the adaptive Gauss-Hermite closure.
  Three of them (the observed Hessian, the score outer product and the conditional closure) also
  copied each subject's whole event list into its result on every call; a result now refers to
  its subject.
- **The residual block's reciprocal-weight derivative**
  (`perturbed_plans::reciprocal_weight_derivatives`): six copies, in the subject-level, occasion,
  group, group-chain and group-and-occasion information. What differs between them, how a
  record's residual is resolved on a plan, is the one argument.
- **Half the central difference of a log-determinant**
  (`perturbed_plans::half_logdet_central_differences`): six sites in the four joint-Laplace
  closures; how the log-determinant is evaluated on a perturbed plan is the one argument.

- **A subject's execution stream** (`mantra-engine/src/dose_events.rs`). Every kernel builds the
  stream it executes through one of three functions there: the model's stream (nominal records
  when doses are resolved at execution, lowered boundary actions otherwise), the statically
  lowered stream, and the absorption-history stream of the kernels that consume doses whole. Nine
  kernel sites lowered the stream themselves, one of them an inline copy of the model's stream and
  one a hand-built absorption stream; they now call these. A prepared or batched stream replaces
  these three functions, not the kernels.

Not consolidated yet: the conditional-mode evaluation paths of `mantra-engine` keep their own
subject loops (they return structured failure records, not errors), and each kernel still builds
its own scheduler over the stream it is handed.

| Property | Where it is tested | Control |
|---|---|---|
| Successes come back with their own subject in population order under either policy and any thread count; a failure aborts with the first in population order however the failures are timed, or is left out and named; every subject failing under capture is an error naming the stage | `mantra-information`: `subject_axis` unit tests | the failing subjects are timed so that the last in population order fails first: a first-to-arrive report names the wrong subject |
| Results dispatched elsewhere settle under the same policy with the caller's abort error; nothing accepted is an error | `mantra-information`: `subject_axis` unit tests | none: the cases are the policy |
| The reciprocal-weight derivative is zero off the diagonal and the analytic derivative of a weight chosen to differ by coordinate and record; on the real Fisher weight it equals, bit for bit, plans built for one record | `mantra-information`: `perturbed_plans` unit tests | the per-record rebuild is the code each path had |
| The log-determinant difference fills exactly the coordinates asked for, passes the coordinate and side, and evaluates plus before minus | `mantra-information`: `perturbed_plans` unit tests | the evaluator checks the plan it is handed against the coordinate and side it is told |

### Sums of derivative tensors of different gradings replay a plan

Before this change the wall-clock attribution of section 3 put a large share of the
300-subject fit's working samples, and of the 48-subject fit's, in the arithmetic that locates a
derivative tensor's entries (the shares of that sample are in History). Most of it was in one place. A third- or fourth-order derivative tensor is
stored packed, and where an entry sits depends on the tensor's grading (which mixed theta and eta
slots it retains). Adding or subtracting two tensors of the same grading was already a
slot-for-slot loop. Two tensors of different gradings, which is every sum of a model quantity and
a literal constant, resolved each retained index in both tensors, several binomial coefficients
per entry.

- **What changed.** The offsets of one (dimension, order, left grading, right grading, result
  grading) combination are computed once per thread and replayed (`SumPlan` in
  `mantra-model/src/tensor.rs`, memoized like the product plan beside it). The same entries are
  combined by the same operation, so the result is the same to the bit.
- **One body.** `add_owned` and `subtract_owned` were two copies of the same four-branch
  function. Both now call `combine_owned`, which hands each tensor pair to
  `Tensor3::combine_with` / `Tensor4::combine_with`: the one place a sum or difference of two
  derivative tensors is formed, and so the one place a lane or device version of it attaches.
- **This contradicts a note in the code only in appearance.** `Grading::offset` records that a
  lookup table inside the index resolution was tried and regressed. A plan does not make the
  resolution cheaper; it removes the calls.
- **One memo for every plan kind.** The product, composition and sum plans each kept their own
  copy of a most-recently-used list that moved the entry it found to the front. A product asks
  for its order-4 plan and then its order-3 plan, so every product shifted the list twice. The
  three now share one memo (`PlanMemo`) that stamps the entry it finds and moves nothing, and
  evicts the least recently used. It was timed on one thread against the commit before, outputs
  identical (the figures are in History).
<!-- r-jet-sum:start -->
- **What the sum plan gained**, against the commit before it and with identical outputs (table
  below): the 300-subject fit is 1.37x faster on one thread and 1.23x to 1.25x on eight threads and
  on every core; fits of 48 to 60 subjects gain 1.14x to 1.20x on one thread; the occasion fits do
  not move (1.00x to 1.02x), because their time is not in these sums. In the table of section 3,
  taken after the change, the index arithmetic is 6% of the 300-subject fit and 17% of the
  48-subject fit.
<!-- r-jet-sum:end -->

| Property | Where it is tested | Control |
|---|---|---|
| A sum and a difference of two duals equal the per-index reference bit for bit, for every pair of gradings a solve produces (same, graded with dense, dense with graded) | `mantra-model`: `planned_products_are_bitwise_identical_to_the_indexed_leibniz_sum` | reading either operand at the result's offset instead of its own fails the mixed pairs |
| The memo builds a plan once per key, serves the same plan on a repeat, and evicts the key used longest ago | `mantra-model`: `a_plan_memo_builds_once_per_key_and_evicts_the_least_recently_used` | the first key inserted is the most recently used when the memo fills: eviction in insertion order rebuilds it |

<!-- generated:jet-sum-timing:begin -->
Baseline `27c9e5af36` against a dirty working tree on `27c9e5af36`, 14 logical cores. Each cell is the median wall time of the release CLI over the row's repetitions (raw samples in the report); `ambient` is no `--threads`. Under a thread request the ambient pool of both builds is held to the request as well: the baseline's occasion fits mapped part of their work outside every region (section 6), and a row compares the cores it names.

| Command | Bound per subject | Threads requested | Before (s) | After (s) | Before / after | Output |
|---|---|---:|---:|---:|---:|---|
| fit, numeric covariate, 60 subjects | numeric covariate values | ambient | 0.072 | 0.068 | 1.06x | identical |
| fit, numeric covariate, 60 subjects | numeric covariate values | 1 | 0.153 | 0.135 | 1.14x | identical |
| fit, numeric covariate, 60 subjects | numeric covariate values | 4 | 0.064 | 0.060 | 1.06x | identical |
| fit, numeric covariate, 60 subjects | numeric covariate values | 8 | 0.058 | 0.056 | 1.04x | identical |
| fit, categorical covariate, 60 subjects | a categorical level, by rewriting the expressions that read it | ambient | 0.076 | 0.071 | 1.07x | identical |
| fit, categorical covariate, 60 subjects | a categorical level, by rewriting the expressions that read it | 1 | 0.167 | 0.146 | 1.14x | identical |
| fit, categorical covariate, 60 subjects | a categorical level, by rewriting the expressions that read it | 8 | 0.065 | 0.061 | 1.06x | identical |
| fit, marker covariate | whether a marker series has occurred | ambient | 0.143 | 0.136 | 1.05x | identical |
| fit, marker covariate | whether a marker series has occurred | 1 | 0.463 | 0.392 | 1.18x | identical |
| fit, marker covariate | whether a marker series has occurred | 8 | 0.137 | 0.125 | 1.10x | identical |
| fit, series-backed categorical covariate | a categorical level that changes in time | ambient | 0.124 | 0.115 | 1.08x | identical |
| fit, series-backed categorical covariate | a categorical level that changes in time | 1 | 0.466 | 0.393 | 1.19x | identical |
| fit, series-backed categorical covariate | a categorical level that changes in time | 8 | 0.123 | 0.114 | 1.08x | identical |
| fit-occasion, 50 subjects | nothing | ambient | 0.120 | 0.118 | 1.02x | identical |
| fit-occasion, 50 subjects | nothing | 1 | 0.213 | 0.213 | 1.00x | identical |
| fit-occasion, 50 subjects | nothing | 4 | 0.122 | 0.122 | 1.00x | identical |
| fit-occasion, 50 subjects | nothing | 8 | 0.114 | 0.113 | 1.01x | identical |
| fit-occasion with a period block, 8 subjects | nothing | ambient | 0.132 | 0.129 | 1.02x | identical |
| fit-occasion with a period block, 8 subjects | nothing | 1 | 0.139 | 0.138 | 1.01x | identical |
| fit-occasion with a period block, 8 subjects | nothing | 8 | 0.124 | 0.122 | 1.02x | identical |
| fit, no covariate, 8 subjects | nothing | ambient | 0.035 | 0.034 | 1.02x | identical |
| fit, no covariate, 8 subjects | nothing | 1 | 0.066 | 0.057 | 1.15x | identical |
| fit, no covariate, 8 subjects | nothing | 8 | 0.032 | 0.031 | 1.00x | identical |
| fit, no covariate, 48 subjects | nothing | ambient | 0.063 | 0.059 | 1.05x | identical |
| fit, no covariate, 48 subjects | nothing | 1 | 0.206 | 0.172 | 1.20x | identical |
| fit, no covariate, 48 subjects | nothing | 8 | 0.058 | 0.054 | 1.08x | identical |
| fit, no covariate, 300 subjects | nothing | ambient | 2.396 | 1.954 | 1.23x | identical |
| fit, no covariate, 300 subjects | nothing | 1 | 18.526 | 13.543 | 1.37x | identical |
| fit, no covariate, 300 subjects | nothing | 8 | 3.082 | 2.466 | 1.25x | identical |
<!-- generated:jet-sum-timing:end -->

![Wall time of fits before and after the sum plan](assets/execution_jet_sum_timing.svg)

### An operator's numbers apart from its report

After the sum plan the closure of the 300-subject cohort was faster at every thread count, and
the parallel-scaling verifier of `validation/parallel` failed: the fitted parallel fraction fell
under its 0.95 floor (the figures are in History). The fitted serial time had not grown; the
parallel part had shrunk around it. Sampling the closure on eight threads showed what that serial
time was: for a few percent of the wall time the calling thread worked alone while the eight
workers slept, and what it did was free per-record report entries.

- **What the entries are.** An information report names every source record, so that none is
  silently dropped. An operator that attributes nothing below the subject (the closures, the
  observed Hessian, the score outer product, the Omega and residual expected-information blocks)
  reports each record with an explicit zero matrix; an operator that does attribute by record
  (the `eta = 0` expected FIM, the Gauss-Newton operators, the occasion and group fixed-effect
  blocks) reports each with its own matrix. That is one or more allocations per record, one record
  per source row of the cohort, on every call.
- **Who paid for them.** A fit calls these operators at every iteration for a matrix and a
  gradient. It built every entry, in two places copied them into its closure cache, and freed
  them on the calling thread, whatever number of threads had computed the numbers.
- **What changed.** An operator computes `SubjectLevelInformation`: its matrix and each subject's
  contribution. A report is that with `with_record_entries`, the one place the zero entries of a
  subject-level operator are enumerated (nine operator sites carried their own copy of the loop).
  The two functions that form per-record matrices (`weighted_jacobian` and
  `fixed_effect_subject_record_decomposition`, eleven operators between them) take whether a
  report wants them; a record's matrix is formed in a scratch matrix and added to its subject's
  either way, so there is one arithmetic and a report copies the scratch out. A fit calls the
  numbers; its closure cache holds numbers.
- **What did not change.** Every report: the gate of section 1 compares the information,
  geometry and identifiability reports among its cases, identical outside the
  differences that section declares.
- **What the scaling benchmark measures now.** `validation/parallel` timed the report call, so
  the change above did not move it. It now times the numbers a fit calls for with the report
  beside them, checks that the two carry the same gradient and matrix at every thread count,
  and gates the fitted serial time in seconds instead of the parallel fraction (a ratio that
  falls whenever the parallel work gets cheaper). Its README has the table, the reason for the
  criterion and the peak heap of the closure with and without its report.
- **Where a device backend attaches.** This is the split a batched or device backend needs
  anyway: the backend returns numeric buffers, and the host assembles a report from them when a
  report is asked for.

| Property | Where it is tested | Control |
|---|---|---|
| The entries of a subject-level operator are every source record of the contributing subjects once, in population order, with a zero matrix of the operator's dimension; a subject that did not contribute has none | `mantra-information`: `record_entries_enumerate_every_record_of_the_contributing_subjects_once` | the per-subject enumeration each operator used to carry is what it is compared with |
| Subjects named out of population order are refused, not left without entries | `mantra-information`: `record_entries_refuse_subjects_out_of_population_order` | the reversed order is the case |
| A closure's report is its numbers with the entries: same matrix, same per-subject contributions | `mantra-information`: `a_closure_report_is_its_subject_level_numbers_with_the_record_entries` | none: an equality |
| No fit family enumerates a report entry: every optimizer under the Laplace objective and under adaptive Gauss-Hermite quadrature, a mixture with fixed and with fitted weights, the occasion fit, and the group, group-chain and group-and-occasion fits | `mantra-fit`: `tests/fit_reads_numbers.rs`, `tests/plan_binding.rs` | the report of one closure enumerates every record of the population; with one metric block made to enumerate again, the 60-subject fit counts 5,400 entries and the test fails |

<!-- generated:record-entries-timing:begin -->
Baseline `611fd14983` against a dirty working tree on `611fd14983`, 14 logical cores. Each cell is the median wall time of the release CLI over the row's repetitions (raw samples in the report); `ambient` is no `--threads`. Under a thread request the ambient pool of both builds is held to the request as well: the baseline's occasion fits mapped part of their work outside every region (section 6), and a row compares the cores it names.

| Command | Bound per subject | Threads requested | Before (s) | After (s) | Before / after | Output |
|---|---|---:|---:|---:|---:|---|
| fit, numeric covariate, 60 subjects | numeric covariate values | ambient | 0.068 | 0.061 | 1.13x | identical |
| fit, numeric covariate, 60 subjects | numeric covariate values | 1 | 0.128 | 0.124 | 1.03x | identical |
| fit, numeric covariate, 60 subjects | numeric covariate values | 4 | 0.057 | 0.055 | 1.04x | identical |
| fit, numeric covariate, 60 subjects | numeric covariate values | 8 | 0.053 | 0.050 | 1.07x | identical |
| fit, categorical covariate, 60 subjects | a categorical level, by rewriting the expressions that read it | ambient | 0.072 | 0.067 | 1.08x | identical |
| fit, categorical covariate, 60 subjects | a categorical level, by rewriting the expressions that read it | 1 | 0.139 | 0.134 | 1.04x | identical |
| fit, categorical covariate, 60 subjects | a categorical level, by rewriting the expressions that read it | 8 | 0.059 | 0.054 | 1.09x | identical |
| fit, marker covariate | whether a marker series has occurred | ambient | 0.137 | 0.118 | 1.16x | identical |
| fit, marker covariate | whether a marker series has occurred | 1 | 0.373 | 0.357 | 1.05x | identical |
| fit, marker covariate | whether a marker series has occurred | 8 | 0.128 | 0.111 | 1.15x | identical |
| fit, series-backed categorical covariate | a categorical level that changes in time | ambient | 0.115 | 0.104 | 1.11x | identical |
| fit, series-backed categorical covariate | a categorical level that changes in time | 1 | 0.373 | 0.359 | 1.04x | identical |
| fit, series-backed categorical covariate | a categorical level that changes in time | 8 | 0.110 | 0.102 | 1.08x | identical |
| fit-occasion, 50 subjects | nothing | ambient | 0.122 | 0.118 | 1.04x | identical |
| fit-occasion, 50 subjects | nothing | 1 | 0.217 | 0.211 | 1.03x | identical |
| fit-occasion, 50 subjects | nothing | 4 | 0.130 | 0.124 | 1.05x | identical |
| fit-occasion, 50 subjects | nothing | 8 | 0.116 | 0.113 | 1.03x | identical |
| fit-occasion with a period block, 8 subjects | nothing | ambient | 0.135 | 0.133 | 1.01x | identical |
| fit-occasion with a period block, 8 subjects | nothing | 1 | 0.140 | 0.140 | 1.00x | identical |
| fit-occasion with a period block, 8 subjects | nothing | 8 | 0.128 | 0.128 | 1.00x | identical |
| fit, no covariate, 8 subjects | nothing | ambient | 0.034 | 0.034 | 1.01x | identical |
| fit, no covariate, 8 subjects | nothing | 1 | 0.057 | 0.057 | 1.01x | identical |
| fit, no covariate, 8 subjects | nothing | 8 | 0.031 | 0.030 | 1.01x | identical |
| fit, no covariate, 48 subjects | nothing | ambient | 0.060 | 0.055 | 1.10x | identical |
| fit, no covariate, 48 subjects | nothing | 1 | 0.167 | 0.165 | 1.02x | identical |
| fit, no covariate, 48 subjects | nothing | 8 | 0.053 | 0.050 | 1.05x | identical |
| fit, no covariate, 300 subjects | nothing | ambient | 1.881 | 1.653 | 1.14x | identical |
| fit, no covariate, 300 subjects | nothing | 1 | 13.216 | 12.818 | 1.03x | identical |
| fit, no covariate, 300 subjects | nothing | 8 | 2.347 | 2.102 | 1.12x | identical |
<!-- generated:record-entries-timing:end -->

![Wall time of fits before and after a fit stopped building report entries](assets/execution_record_entries_timing.svg)

The gain grows with the thread count because the work removed was serial. The scaling it restores
is in `validation/parallel` (regenerated with this change).

### A recompile carries everything bound on a plan

Every coordinate setter of a plan (`with_fixed_coordinates`, `with_omega`, and seven more)
recompiles the model, and a fresh compile knows nothing that was bound on the plan afterwards.
One function carries that state across (`carry_held_into`), from a list maintained by hand.

- **What the list missed.** It carried a subject's covariate values but not the mixture class an
  evaluation pass is bound to, and neither of the two analysis settings: the chart scale and the
  decision seeds. A class-bound plan that then took a coordinate update failed on its class's
  unresolved leaf; a dropped chart scale is silent, because no scale is a scale of one.
- **What changed.** The binding is carried whole, so whatever it gains later is carried without
  the list being edited, and the two settings are carried beside it.
- **No result moved.** No production path updates a plan's coordinates after binding a class or
  setting a scale or seeds (they bind last), so the gate of section 1 compares identical. This
  closes a trap, it does not fix an observed error.

| Property | Where it is tested | Control |
|---|---|---|
| Each recompiling setter returns a plan with the same binding, chart scale and decision seeds | `mantra-model`: `a_recompile_carries_the_binding_and_the_analysis_settings` | the list as it was: the mixture class, the chart scale and the decision seeds each fail their assertion |
| A plan bound to a class and then updated evaluates, to the bit, what the plan updated and then bound evaluates | `mantra-engine`: `a_class_bound_plan_stays_bound_through_a_coordinate_update` | the same plan with the class cleared, which is what the update used to return, fails to evaluate |

### Single-thread time, stage 0 against now

One run of each stage 0 workload, timed in process at stage 0, against the mean run of the same
workload on the current tree. The current tree is past stage 2: the ratio holds stage 1's change
(no pool per call), stage 2's, and the fixed-width carriers of section 8. At the end of stage 2
the five rows read 1.06x, 1.33x, 2.61x, 1.84x and 2.40x; what they gained since is section 8's.
The next table separates stage 2. Each side is one run or a few on different days, so a
difference of a few percent either way is not resolved here.

<!-- generated:prepared-attribution:begin -->
| Workload | One run at stage 0 (ms) | Mean run now (ms) | Stage 0 / now |
|---|---:|---:|---:|
| pooled design, 300 subjects: evaluation | 426.26 | 207.42 | 2.06x |
| pooled design, 300 subjects: closure | 1801.23 | 1068.60 | 1.69x |
| covariate model, 60 subjects: evaluation | 7.93 | 2.41 | 3.29x |
| covariate model, 60 subjects: closure | 17.63 | 8.42 | 2.09x |
| two-class mixture: evaluation | 1.01 | 0.32 | 3.10x |
<!-- generated:prepared-attribution:end -->

### Wall time against the stage 1 build

<!-- generated:prepared-timing:begin -->
Baseline `3f2b25011c` against a dirty working tree on `27c9e5af36`, 14 logical cores. Each cell is the median wall time of the release CLI over the row's repetitions (raw samples in the report); `ambient` is no `--threads`. Under a thread request the ambient pool of both builds is held to the request as well: the baseline's occasion fits mapped part of their work outside every region (section 6), and a row compares the cores it names.

| Command | Bound per subject | Threads requested | Before (s) | After (s) | Before / after | Output |
|---|---|---:|---:|---:|---:|---|
| fit, numeric covariate, 60 subjects | numeric covariate values | ambient | 0.096 | 0.066 | 1.46x | identical |
| fit, numeric covariate, 60 subjects | numeric covariate values | 1 | 0.338 | 0.134 | 2.51x | identical |
| fit, numeric covariate, 60 subjects | numeric covariate values | 4 | 0.125 | 0.059 | 2.13x | identical |
| fit, numeric covariate, 60 subjects | numeric covariate values | 8 | 0.095 | 0.054 | 1.76x | identical |
| fit, categorical covariate, 60 subjects | a categorical level, by rewriting the expressions that read it | ambient | 0.102 | 0.071 | 1.44x | identical |
| fit, categorical covariate, 60 subjects | a categorical level, by rewriting the expressions that read it | 1 | 0.376 | 0.145 | 2.60x | identical |
| fit, categorical covariate, 60 subjects | a categorical level, by rewriting the expressions that read it | 8 | 0.102 | 0.059 | 1.73x | identical |
| fit, marker covariate | whether a marker series has occurred | ambient | 0.231 | 0.135 | 1.71x | identical |
| fit, marker covariate | whether a marker series has occurred | 1 | 1.059 | 0.393 | 2.69x | identical |
| fit, marker covariate | whether a marker series has occurred | 8 | 0.254 | 0.125 | 2.03x | identical |
| fit, series-backed categorical covariate | a categorical level that changes in time | ambient | 0.184 | 0.114 | 1.61x | identical |
| fit, series-backed categorical covariate | a categorical level that changes in time | 1 | 0.863 | 0.390 | 2.21x | identical |
| fit, series-backed categorical covariate | a categorical level that changes in time | 8 | 0.205 | 0.114 | 1.80x | identical |
| fit-occasion, 50 subjects | nothing | ambient | 0.321 | 0.120 | 2.68x | identical |
| fit-occasion, 50 subjects | nothing | 1 | 1.292 | 0.219 | 5.90x | identical |
| fit-occasion, 50 subjects | nothing | 4 | 0.505 | 0.120 | 4.20x | identical |
| fit-occasion, 50 subjects | nothing | 8 | 0.376 | 0.114 | 3.30x | identical |
| fit-occasion with a period block, 8 subjects | nothing | ambient | 0.202 | 0.132 | 1.53x | identical |
| fit-occasion with a period block, 8 subjects | nothing | 1 | 0.649 | 0.138 | 4.72x | identical |
| fit-occasion with a period block, 8 subjects | nothing | 8 | 0.191 | 0.125 | 1.53x | identical |
| fit, no covariate, 8 subjects | nothing | ambient | 0.038 | 0.034 | 1.10x | identical |
| fit, no covariate, 8 subjects | nothing | 1 | 0.082 | 0.057 | 1.43x | identical |
| fit, no covariate, 8 subjects | nothing | 8 | 0.034 | 0.031 | 1.09x | identical |
| fit, no covariate, 48 subjects | nothing | ambient | 0.076 | 0.060 | 1.27x | identical |
| fit, no covariate, 48 subjects | nothing | 1 | 0.283 | 0.173 | 1.64x | identical |
| fit, no covariate, 48 subjects | nothing | 8 | 0.074 | 0.053 | 1.38x | identical |
| fit, no covariate, 300 subjects | nothing | ambient | 2.493 | 1.931 | 1.29x | identical |
| fit, no covariate, 300 subjects | nothing | 1 | 19.273 | 13.500 | 1.43x | identical |
| fit, no covariate, 300 subjects | nothing | 8 | 3.216 | 2.428 | 1.32x | identical |
<!-- generated:prepared-timing:end -->

![Wall time of fits before and after stage 2](assets/execution_prepared_timing.svg)

How to read it:

- **Every fit is faster and writes identical output.** Models that bind something per subject
  gain from every change; models that bind nothing gain from the shared perturbed plans and the
  sum plan.
- **Occasion fits gain most**, because their log-determinant difference rebuilt a plan for every
  coordinate of theta, twice, for every subject.
- **The gain is largest on one thread and shrinks with threads.** The removed work was
  per-subject and ran in parallel, while a fit's serial parts are unchanged.
<!-- r-prepared:start -->
- **At 300 subjects the gain is the sum plan's.** The recompilations were a small share of that fit;
  its gain over the stage 1 build is 1.29x to 1.43x, and the table of the sum plan above is most of
  it.
<!-- r-prepared:end -->

## 8. Stage 3: carriers of fixed width

Stage 3 makes the derivative carriers the place a lane or a device backend attaches. Its first
step is the carrier a closed-form kernel's second-order pass runs over.

### One pass per kernel and one place that chooses

Every closed-form kernel is one forward loop, generic over the number type it propagates. Its
second-order passes ran that loop over a carrier that keeps its gradient and Hessian on the heap,
so each arithmetic operation of each propagation step allocated, zeroed and freed them. The width
of a pass (the random effects, or the fixed effects and the random effects) is fixed for the whole
pass and small. A carrier that holds the same entries on the stack already existed and already
evaluated the same floating-point expressions in the same order; only the `generic_ode` kernel
used it.

- **What was repeated.** Each of the six closed-form kernels carried three second-order passes
  (in the random effects, jointly in the fixed and random effects, and jointly with the group
  effects probed), each seeding its own leaves and running its own copy of the loop's prelude:
  eighteen bodies, and three more for `generic_ode`.
- **What changed.** A kernel describes its second-order pass once, as a value that can be run
  over any carrier (`SecondOrderPass`). The three coordinates are one seeding
  (`SecondOrderSeeding`), so a kernel has one pass where it had three. One function
  (`run_second_order`) picks the carrier from the pass's width. The eighteen bodies are six
  passes, in `mantra-engine/src/second_order_pass.rs`.
- **Why the result cannot move.** The seeds are built over the heap carrier exactly as before and
  copied entry for entry into the chosen carrier; the loop is the same source; the stack carrier's
  arithmetic is the heap carrier's, operation for operation. The first table below is the test of
  each of those three statements, and the gate of section 1 compares its cases identical
  outside the differences that section declares.
- **Where a lane or device carrier attaches.** At the one function that chooses. A further
  carrier is one more implementation of the trait a pass is generic over and one more arm of
  that function; no kernel and no seeding changes.
- **The same choice for the passes that are seeded differently.** An occasion pass seeds per
  occasion and period group and embeds each seed into the subject's width; a lumped pass masks
  the random effects of the groups that are not in force; a held-zero pass masks the ones held
  at zero. Each is now a pass of the same kind and is run by the same function:
  - the five kernels whose occasion loop takes a seeder get the seeder's seeds copied into the
    carrier (one wrapper, `Lowered`, for the occasion and the lumped schedule alike);
  - the one-compartment occasion loop, which was written for the heap carrier alone, is generic
    over the carrier. Its truncated scopes move and drop derivative blocks between steps, and
    that bookkeeping (shared with the `generic_ode` occasion loop) reads and writes entries
    through the carrier instead of through the heap carrier's fields;
  - the lumped pass's two coordinates each carried a copy of the one-compartment seeding and
    of the branch to the other kernels; they are one function with the coordinate as an
    argument;
  - the held-zero pass was a copy of the one-compartment pass with other seeds; it is that
    pass, given its seeds.

| Property | Where it is tested | Control |
|---|---|---|
| The stack carrier's arithmetic gives the heap carrier's bits, operation by operation | `mantra-model`: `fixed_second_order_matches_the_dynamic_carrier_bit_for_bit` | none: an equality over every operation of the number trait |
| Every closed-form kernel family's pass gives the same predictions, gradients, Hessians and probes to the bit over either carrier, in the random effects and jointly, or jointly with the group effects where the model has them | `mantra-engine`: `closed_form_second_order_passes_agree_across_carriers` (22 fixtures over the six families: an absorption depot, up to three peripheral compartments, several depots and routes, linked zero- and first-order absorption, a declared initial state, a dose resolved at execution, series-backed numeric and categorical covariates, a marker series, group effects) | a pass must carry curvature, so a kernel that dropped its Hessian compares nothing; the three fixtures whose joint coordinate is wider than the limit are named, because both choices ran the heap carrier there and nothing was compared |
| The occasion pass gives the same values, gradients, Hessians, live groups, dropped carry-over norms and probe gradients over either carrier | `mantra-engine`: `occasion_second_order_passes_agree_across_carriers` (the one-compartment loop under a per-occasion baseline with resets, a period block and a group vector, in the full scope with and without the fixed-effect prefix and in truncated scopes with and without lookahead; the five other kernels' loops in the full scope) | a truncated pass must have dropped a carried sensitivity that is not zero; the widths compared (3 to 9) and the two passes too wide to compare are named. With the stack carrier's Hessian row writer made to return another row, this test fails and the three others pass |
| The lumped pass gives the same bits over either carrier, in the random effects and jointly | `mantra-engine`: `lumped_second_order_passes_agree_across_carriers` (the one-compartment lumped loop, bolus and oral, and the five other kernels under the lumped schedule) | every pass has curvature and a probe answered; the widths compared (4 to 8) are named and none was too wide |
| The held-zero pass gives the same bits over either carrier, and the held coordinate's gradient entry, Hessian row and Hessian column are exactly zero in both | `mantra-engine`: `held_zero_second_order_pass_agrees_across_carriers` | the free coordinates carry curvature; a width with no stack carrier fails the test instead of comparing nothing |
| A pass of each width up to the limit runs over the stack carrier of exactly that width | `mantra-engine`: `each_width_up_to_the_limit_runs_over_its_own_fixed_carrier` | the type the pass was run over is read back by name |
| A wider pass and the reference choice run over the heap carrier | `mantra-engine`: `a_wider_pass_a_width_of_zero_and_the_dynamic_choice_run_over_the_dynamic_carrier` | at every width that has a stack carrier the reference choice is shown not to be it, so the comparison above compares two carriers |

### Where the fixed-width carrier stops paying

The stack carrier is not faster at every width. It returns its whole value from every operation,
where the heap carrier updates an operand it consumes in place. What the stack carrier saves is a
fixed number of allocations per operation; what it adds is copies of a value whose size grows with
the square of the width, and past a width the copies cost more. The width limit was read from an
earlier reading of this measurement, and the script that renders the table fails if the stack carrier is selected at a
width where it is slower, or if the sweep never reaches a width past the limit where it loses.

<!-- generated:carrier-width:begin -->
One second-order pass of the `one_compartment_linear` forward loop over 7 event records (`fixtures/one_compartment_oral.model.json`), one thread, with a dense gradient and Hessian in every seed. Each time is the median of 7 batches of 2,000 passes, the two carriers' batches alternating (raw samples in the report). The last column is checked at every width, the ones the production rule leaves on the dynamic carrier included.

| Width | Dynamic carrier (us) | Fixed-width carrier (us) | Dynamic / fixed | Carrier a pass of this width runs over | Result |
|---:|---:|---:|---:|---|---|
| 1 | 3.83 | 1.02 | 3.74x | fixed-width | identical bits |
| 2 | 3.83 | 1.17 | 3.28x | fixed-width | identical bits |
| 3 | 4.45 | 1.47 | 3.02x | fixed-width | identical bits |
| 4 | 5.15 | 2.48 | 2.08x | fixed-width | identical bits |
| 5 | 6.05 | 3.32 | 1.82x | fixed-width | identical bits |
| 6 | 7.61 | 4.26 | 1.79x | fixed-width | identical bits |
| 7 | 7.91 | 4.80 | 1.65x | fixed-width | identical bits |
| 8 | 8.75 | 6.14 | 1.43x | fixed-width | identical bits |
| 9 | 9.45 | 6.80 | 1.39x | fixed-width | identical bits |
| 10 | 10.72 | 10.32 | 1.04x | dynamic | identical bits |
| 11 | 11.43 | 10.13 | 1.13x | dynamic | identical bits |
| 12 | 13.34 | 15.34 | 0.87x | dynamic | identical bits |
| 14 | 16.43 | 20.28 | 0.81x | dynamic | identical bits |
| 16 | 19.02 | 26.45 | 0.72x | dynamic | identical bits |
| 20 | 26.32 | 39.04 | 0.67x | dynamic | identical bits |
| 24 | 34.87 | 50.75 | 0.69x | dynamic | identical bits |
| 32 | 56.28 | 93.17 | 0.60x | dynamic | identical bits |

The fixed-width carrier is the faster one at every width up to the limit (9) and first loses at width 12. Widths 10, 11 lie between: no fixed-width carrier is instantiated there although it would still be faster, so the limit sits below the measured crossover (the results are bit for bit the same either way).
<!-- generated:carrier-width:end -->

![One kernel pass over the two carriers, by width](assets/execution_carrier_width.svg)

### Wall time against the commit before

<!-- generated:fixed-carrier-timing:begin -->
Baseline `3a203992ac` against a dirty working tree on `3a203992ac`, 14 logical cores. Each cell is the median wall time of the release CLI over the row's repetitions (raw samples in the report); `ambient` is no `--threads`. Under a thread request the ambient pool of both builds is held to the request as well: the baseline's occasion fits mapped part of their work outside every region (section 6), and a row compares the cores it names.

| Command | Bound per subject | Threads requested | Before (s) | After (s) | Before / after | Output |
|---|---|---:|---:|---:|---:|---|
| fit, numeric covariate, 60 subjects | numeric covariate values | ambient | 0.066 | 0.064 | 1.02x | identical |
| fit, numeric covariate, 60 subjects | numeric covariate values | 1 | 0.124 | 0.117 | 1.06x | identical |
| fit, numeric covariate, 60 subjects | numeric covariate values | 4 | 0.055 | 0.054 | 1.03x | identical |
| fit, numeric covariate, 60 subjects | numeric covariate values | 8 | 0.052 | 0.050 | 1.03x | identical |
| fit, categorical covariate, 60 subjects | a categorical level, by rewriting the expressions that read it | ambient | 0.070 | 0.069 | 1.01x | identical |
| fit, categorical covariate, 60 subjects | a categorical level, by rewriting the expressions that read it | 1 | 0.135 | 0.126 | 1.07x | identical |
| fit, categorical covariate, 60 subjects | a categorical level, by rewriting the expressions that read it | 8 | 0.057 | 0.055 | 1.03x | identical |
| fit, marker covariate | whether a marker series has occurred | ambient | 0.121 | 0.115 | 1.05x | identical |
| fit, marker covariate | whether a marker series has occurred | 1 | 0.358 | 0.314 | 1.14x | identical |
| fit, marker covariate | whether a marker series has occurred | 8 | 0.112 | 0.106 | 1.06x | identical |
| fit, series-backed categorical covariate | a categorical level that changes in time | ambient | 0.101 | 0.099 | 1.02x | identical |
| fit, series-backed categorical covariate | a categorical level that changes in time | 1 | 0.359 | 0.322 | 1.11x | identical |
| fit, series-backed categorical covariate | a categorical level that changes in time | 8 | 0.100 | 0.096 | 1.04x | identical |
| fit-occasion, 50 subjects | nothing | ambient | 0.117 | 0.118 | 0.99x | identical |
| fit-occasion, 50 subjects | nothing | 1 | 0.212 | 0.211 | 1.00x | identical |
| fit-occasion, 50 subjects | nothing | 4 | 0.121 | 0.121 | 1.00x | identical |
| fit-occasion, 50 subjects | nothing | 8 | 0.111 | 0.113 | 0.98x | identical |
| fit-occasion with a period block, 8 subjects | nothing | ambient | 0.131 | 0.135 | 0.97x | identical |
| fit-occasion with a period block, 8 subjects | nothing | 1 | 0.140 | 0.142 | 0.99x | identical |
| fit-occasion with a period block, 8 subjects | nothing | 8 | 0.124 | 0.126 | 0.98x | identical |
| fit, no covariate, 8 subjects | nothing | ambient | 0.034 | 0.032 | 1.05x | identical |
| fit, no covariate, 8 subjects | nothing | 1 | 0.057 | 0.055 | 1.04x | identical |
| fit, no covariate, 8 subjects | nothing | 8 | 0.031 | 0.029 | 1.07x | identical |
| fit, no covariate, 48 subjects | nothing | ambient | 0.059 | 0.056 | 1.04x | identical |
| fit, no covariate, 48 subjects | nothing | 1 | 0.165 | 0.152 | 1.09x | identical |
| fit, no covariate, 48 subjects | nothing | 8 | 0.051 | 0.048 | 1.06x | identical |
| fit, no covariate, 300 subjects | nothing | ambient | 1.678 | 1.431 | 1.17x | identical |
| fit, no covariate, 300 subjects | nothing | 1 | 12.736 | 10.507 | 1.21x | identical |
| fit, no covariate, 300 subjects | nothing | 8 | 2.113 | 1.791 | 1.18x | identical |
<!-- generated:fixed-carrier-timing:end -->

![Wall time of fits before and after the fixed-width carrier](assets/execution_fixed_carrier_timing.svg)

How to read it:

- **Every fit that changed is faster and every fit writes identical output.** The fits that bind
  nothing per subject and the covariate fits run their conditional-mode search and their joint
  blocks through the passes above.
<!-- r-fixed-carrier:start -->
- **The 300-subject fit gains most** (1.2x on one thread, its joint coordinate eight wide). What
  remains of its time is mostly the closure's fourth-order pass (section 3), which this step does
  not touch.
<!-- r-fixed-carrier:end -->
- **The occasion fits do not move.** Their passes are the first item of the list below; the rows
  are the control that the change reaches only what it names.

### The occasion, lumped and held-zero passes

<!-- generated:occasion-carrier-timing:begin -->
Baseline `3c78606527` against a dirty working tree on `3c78606527`, 14 logical cores. Each cell is the median wall time of the release CLI over the row's repetitions (raw samples in the report); `ambient` is no `--threads`. Under a thread request the ambient pool of both builds is held to the request as well: the baseline's occasion fits mapped part of their work outside every region (section 6), and a row compares the cores it names.

| Command | Bound per subject | Threads requested | Before (s) | After (s) | Before / after | Output |
|---|---|---:|---:|---:|---:|---|
| fit, numeric covariate, 60 subjects | numeric covariate values | ambient | 0.063 | 0.066 | 0.95x | identical |
| fit, numeric covariate, 60 subjects | numeric covariate values | 1 | 0.117 | 0.114 | 1.03x | identical |
| fit, numeric covariate, 60 subjects | numeric covariate values | 4 | 0.051 | 0.053 | 0.98x | identical |
| fit, numeric covariate, 60 subjects | numeric covariate values | 8 | 0.049 | 0.050 | 0.98x | identical |
| fit, categorical covariate, 60 subjects | a categorical level, by rewriting the expressions that read it | ambient | 0.065 | 0.067 | 0.97x | identical |
| fit, categorical covariate, 60 subjects | a categorical level, by rewriting the expressions that read it | 1 | 0.125 | 0.124 | 1.01x | identical |
| fit, categorical covariate, 60 subjects | a categorical level, by rewriting the expressions that read it | 8 | 0.054 | 0.054 | 1.00x | identical |
| fit, marker covariate | whether a marker series has occurred | ambient | 0.109 | 0.113 | 0.97x | identical |
| fit, marker covariate | whether a marker series has occurred | 1 | 0.313 | 0.313 | 1.00x | identical |
| fit, marker covariate | whether a marker series has occurred | 8 | 0.104 | 0.105 | 0.99x | identical |
| fit, series-backed categorical covariate | a categorical level that changes in time | ambient | 0.095 | 0.097 | 0.98x | identical |
| fit, series-backed categorical covariate | a categorical level that changes in time | 1 | 0.321 | 0.319 | 1.01x | identical |
| fit, series-backed categorical covariate | a categorical level that changes in time | 8 | 0.092 | 0.096 | 0.97x | identical |
| fit-occasion, 50 subjects | nothing | ambient | 0.119 | 0.107 | 1.12x | identical |
| fit-occasion, 50 subjects | nothing | 1 | 0.210 | 0.181 | 1.16x | identical |
| fit-occasion, 50 subjects | nothing | 4 | 0.120 | 0.109 | 1.11x | identical |
| fit-occasion, 50 subjects | nothing | 8 | 0.111 | 0.102 | 1.08x | identical |
| fit-occasion with a period block, 8 subjects | nothing | ambient | 0.132 | 0.130 | 1.01x | identical |
| fit-occasion with a period block, 8 subjects | nothing | 1 | 0.139 | 0.138 | 1.00x | identical |
| fit-occasion with a period block, 8 subjects | nothing | 8 | 0.123 | 0.123 | 1.00x | identical |
| fit, no covariate, 8 subjects | nothing | ambient | 0.031 | 0.032 | 0.98x | identical |
| fit, no covariate, 8 subjects | nothing | 1 | 0.055 | 0.056 | 0.99x | identical |
| fit, no covariate, 8 subjects | nothing | 8 | 0.029 | 0.029 | 1.01x | identical |
| fit, no covariate, 48 subjects | nothing | ambient | 0.052 | 0.053 | 0.98x | identical |
| fit, no covariate, 48 subjects | nothing | 1 | 0.151 | 0.151 | 1.00x | identical |
| fit, no covariate, 48 subjects | nothing | 8 | 0.048 | 0.049 | 0.97x | identical |
| fit, no covariate, 300 subjects | nothing | ambient | 1.373 | 1.362 | 1.01x | identical |
| fit, no covariate, 300 subjects | nothing | 1 | 10.580 | 10.575 | 1.00x | identical |
| fit, no covariate, 300 subjects | nothing | 8 | 1.783 | 1.788 | 1.00x | identical |
<!-- generated:occasion-carrier-timing:end -->

![Wall time of fits before and after the occasion passes chose a carrier](assets/execution_occasion_carrier_timing.svg)

How to read it:

<!-- r-occasion-carrier:start -->
- **The 50-subject occasion fit is 1.08x to 1.16x faster** and writes identical output. Its
  conditional-mode search runs the one-compartment occasion pass at a width the stack carrier has.
- **The period-block fit does not move.** Which share of that fit its passes are was not examined.
- **The other rows are fits this step does not change.** At one thread they sit within 3% of 1x
  either way; at several threads most sit a little under it. The next table measures that.
<!-- r-occasion-carrier:end -->

### What the added code costs the fits it does not change

A pass that can run over ten carriers is ten copies of its kernel loop in the binary. The table
above has rows of fits this step does not change a few percent either side of 1x, at five or
seven runs each. This measurement resolves them.

<!-- generated:added-code:begin -->
Baseline `3c78606527` against a dirty working tree on `3c78606527`. The release binary is 40.89 MB before and 42.12 MB after (+3.0%). Each time is the median wall time of 41 runs, the three binaries in rotation (raw samples in the report); the last column is the same binary against a byte copy of itself.

| Fit | Threads | Before (ms) | After (ms) | Byte copy of after (ms) | After against before | Copy against after (the control) |
|---|---:|---:|---:|---:|---:|---:|
| fit, no covariate, 48 subjects | 1 | 149.24 | 148.67 | 148.40 | -0.4% | -0.2% |
| fit, no covariate, 48 subjects | 8 | 46.59 | 47.92 | 47.84 | +2.9% | -0.2% |
| fit, numeric covariate, 60 subjects | 8 | 48.80 | 49.45 | 49.77 | +1.3% | +0.6% |
| fit, no covariate, 8 subjects | 8 | 28.27 | 28.35 | 28.16 | +0.3% | -0.7% |
<!-- generated:added-code:end -->

![Fits the step does not change, before and after it](assets/execution_added_code.svg)

How to read it:

<!-- r-added-code:start -->
- **One fit is measurably slower at eight threads**, by about 1.3 ms in 47 ms, where the same binary
  against its own copy differs by under a tenth of that (0.09 ms). The same fit at one thread is not
  slower, and the smallest fit is not slower at eight threads. The covariate fit's difference (0.65
  ms) is twice its control's (0.32 ms), which this measurement does not resolve.
- **It is probably not that fit's own code.** An earlier one-off run put its second-order pass back
  exactly as the commit before had it, kept the rest of this step, and the fit took the same time
  (History, `96dc3c08`). That leaves the code added beside it: under the release profile (thin
  link-time optimization, one unit per crate) more instantiations can change how the rest is laid
  out and inlined.
- **The mechanism is not identified.** System time and page faults are the same on both builds, so
  it is user time in the parallel part. It is a cost to keep measuring as later steps instantiate
  more: the 300-subject fit of the table above does not show it.
<!-- r-added-code:end -->

### What does not run through this hook

- **`generic_ode`.** Its solves select a fixed width in two places of their own. Neither is a
  pass of this kind: each builds a right-hand-side evaluator that is kept for a whole solve, one
  of them first order, and each has a width limit measured on its own workload (8 and 12). They
  belong with the `generic_ode` stage of this work.
- **The closure's fourth-order pass.** It propagates a higher-order carrier whose entries are on
  the heap and whose shape (its width, and which mixed derivatives it keeps) is set per pass.
  Section 3 puts most of a fit's time there.

### Where the time was after the carrier steps

Section 3 is sampled on the current tree, so it shows what the two steps above left:

<!-- r-after-carrier:start -->
- **A fit is its closure.** 62% to 76% of a default-optimizer fit's samples are in the Laplace
  closure, whose fourth-order pass no step here touches.
- **An evaluation is now half event preparation.** With the second-order passes on the stack, a
  300-subject evaluation takes 207 ms, and 52% of its samples are event lowering and scheduling (16%
  of the fit's). That work is the prepared event stream stage 2 left unbuilt when it measured a few
  percent. These are sample counts, not timings: section 3 says why a share is confirmed by removing
  the work before anything is built on it.
<!-- r-after-carrier:end -->

### The one-compartment step: each rate once, and no term that is known

The closure's fourth-order pass is one kernel loop taking one propagation step per event record.
Read as a list of operations on fourth-order values, the step of an oral model with no infusion
running was five products, three quotients and three exponentials. Two of the eleven repeated
an earlier result and two acted on zeros:

- **Rates formed on every step.** `k = cl / v` was a quotient per step, and `ka - k` a difference
  formed twice per step, though the parameters change only at a covariate breakpoint or an
  occasion switch.
- **A decay computed twice.** `exp(-ka t)` was formed for the absorption term and again for the
  depot.
- **A term computed with nothing in it.** With no infusion running, the infusion term
  `(rate / k) (1 - exp(-k t))` was still a quotient, a difference and a product, of zeros.
  Without a depot the absorption term was a zero constant of full width, built and added.

What changed:

- **One place turns the three parameters into rates** (`OneCompartmentRates`), and the five
  one-compartment loops (plain, lumped, and the occasion loops at three derivative orders) hold
  that instead of the three parameters. A loop cannot propagate on a rate it forgot to rebuild,
  because it holds no parameters to rebuild it from.
- **The step adds a term it knows as what it is.** The step is now four products, one quotient
  and two exponentials.

Why the result cannot move, which needs care because a zero has a sign:

- **A rate formed once is the rate formed each time**: the same operation on the same operands.
- **The infusion term with no infusion running is `+0.0` in every entry, where the rate is
  finite.** Every entry of it is a sum of signed zeros, and one of them is `+0.0` times a value
  that is not negative, which makes the sum `+0.0` whatever the signs of the others.
- **Where an entry of the rate or of its decay is not finite, the term is computed.** A zero
  times an infinity is a NaN, not a zero. The step checks, and takes the long way then. The
  first version of this step did not check; no case of the gate of section 1 reaches such a
  state, so the gate passed it. The test below fails on that version.
- **Adding `+0.0` is not doing nothing.** It turns an entry that is `-0.0` into `+0.0`. So the
  step does not leave the term out: it adds `+0.0` to every entry
  (`add_positive_zero_owned`), which is what computing the term and adding it did.

| Property | Where it is tested | Control |
|---|---|---|
| On each of the five carriers, adding positive zero gives the bits of adding a zero constant, gradings and order included | `mantra-model`: `adding_positive_zero_gives_the_bits_of_adding_a_zero_constant` | the value it is added to holds negative zeros, and the result must differ from it: an implementation that returned its argument fails |
| Only a value whose every stored entry is `+0.0` is recognised as one | `mantra-model`: `only_a_value_with_every_entry_positive_zero_is_positive_zero` | each entry in turn set to `-0.0`, a tiny number, a negative number and a NaN |
| With a rate that never ran, or ran and stopped, the infusion term is `+0.0` in every entry on each carrier, whatever the signs of the other factors' entries | `mantra-model`: `a_positive_zero_rate_gives_a_positive_zero_infusion_term` | with the other factor's value negative, which the kernel's cannot be, the term holds a `-0.0` and the test sees it |
| Every one-compartment pass gives the bits of the step that formed every rate and computed every term: value, first order, second order over both carriers, fourth order at each grading | `mantra-engine`: `the_step_gives_the_bits_of_the_step_that_computed_every_term` (a bolus; an infusion running, stopped and started again; a depot; equal and nearly equal rates; a declared initial state; several routes; a dose resolved at execution; a covariate that changes the rates mid-stream) | every pass of every case has a nonzero derivative entry |
| From a state that decays to a negative zero, the step gives the reference step's positive zero, for all 32 sign patterns of the zero derivatives | `mantra-engine`: `a_step_from_a_negative_zero_derivative_gives_the_reference_steps_positive_zero` | the passes of the row above never hold a negative zero, so a step that left both terms out agrees with them; it fails this test. On the fourth-order carrier none of these states decays to a negative zero (its products sum from `+0.0`), which the test asserts instead |
| With an infinite or NaN derivative entry in a parameter, the step computes the term and gives the reference step's result | `mantra-engine`: `a_step_with_a_rate_entry_that_is_not_finite_computes_the_infusion_term` | in that state the term is shown not to be a zero, and adding zero instead is shown to give other bits (an infinity where the reference has a NaN); without the check the test fails. NaNs are compared as one value: the sign a NaN carries out of an operation on two NaNs differs between two compilations of the same expression |
| The occasion loops (value, second order in the full and truncated scopes, directed third order) and the lumped loop at every order give the reference step's bits | `mantra-engine`: `occasion_passes_give_the_bits_of_the_step_that_computed_every_term`, `lumped_passes_give_the_bits_of_the_step_that_computed_every_term` | these compare the step, not whether a loop rebuilt its rates at a switch: the finite-difference and oracle tests of those passes and the gate of section 1 hold that |

<!-- generated:kernel-step-timing:begin -->
Baseline `c5f7c2a960` against a dirty working tree on `e0e08d05da`, 14 logical cores. Each cell is the median wall time of the release CLI over the row's repetitions (raw samples in the report); `ambient` is no `--threads`. Under a thread request the ambient pool of both builds is held to the request as well: the baseline's occasion fits mapped part of their work outside every region (section 6), and a row compares the cores it names.

| Command | Bound per subject | Threads requested | Before (s) | After (s) | Before / after | Output |
|---|---|---:|---:|---:|---:|---|
| fit, numeric covariate, 60 subjects | numeric covariate values | ambient | 0.061 | 0.057 | 1.06x | identical |
| fit, numeric covariate, 60 subjects | numeric covariate values | 1 | 0.117 | 0.098 | 1.19x | identical |
| fit, numeric covariate, 60 subjects | numeric covariate values | 4 | 0.053 | 0.048 | 1.11x | identical |
| fit, numeric covariate, 60 subjects | numeric covariate values | 8 | 0.050 | 0.045 | 1.11x | identical |
| fit, categorical covariate, 60 subjects | a categorical level, by rewriting the expressions that read it | ambient | 0.068 | 0.063 | 1.09x | identical |
| fit, categorical covariate, 60 subjects | a categorical level, by rewriting the expressions that read it | 1 | 0.128 | 0.113 | 1.13x | identical |
| fit, categorical covariate, 60 subjects | a categorical level, by rewriting the expressions that read it | 8 | 0.055 | 0.052 | 1.05x | identical |
| fit, marker covariate | whether a marker series has occurred | ambient | 0.113 | 0.108 | 1.04x | identical |
| fit, marker covariate | whether a marker series has occurred | 1 | 0.312 | 0.280 | 1.11x | identical |
| fit, marker covariate | whether a marker series has occurred | 8 | 0.104 | 0.097 | 1.07x | identical |
| fit, series-backed categorical covariate | a categorical level that changes in time | ambient | 0.096 | 0.091 | 1.05x | identical |
| fit, series-backed categorical covariate | a categorical level that changes in time | 1 | 0.320 | 0.277 | 1.16x | identical |
| fit, series-backed categorical covariate | a categorical level that changes in time | 8 | 0.093 | 0.087 | 1.07x | identical |
| fit-occasion, 50 subjects | nothing | ambient | 0.103 | 0.102 | 1.01x | identical |
| fit-occasion, 50 subjects | nothing | 1 | 0.182 | 0.177 | 1.02x | identical |
| fit-occasion, 50 subjects | nothing | 4 | 0.109 | 0.106 | 1.02x | identical |
| fit-occasion, 50 subjects | nothing | 8 | 0.100 | 0.099 | 1.00x | identical |
| fit-occasion with a period block, 8 subjects | nothing | ambient | 0.130 | 0.129 | 1.00x | identical |
| fit-occasion with a period block, 8 subjects | nothing | 1 | 0.138 | 0.136 | 1.01x | identical |
| fit-occasion with a period block, 8 subjects | nothing | 8 | 0.122 | 0.120 | 1.01x | identical |
| fit, no covariate, 8 subjects | nothing | ambient | 0.031 | 0.030 | 1.06x | identical |
| fit, no covariate, 8 subjects | nothing | 1 | 0.054 | 0.045 | 1.19x | identical |
| fit, no covariate, 8 subjects | nothing | 8 | 0.029 | 0.027 | 1.08x | identical |
| fit, no covariate, 48 subjects | nothing | ambient | 0.053 | 0.048 | 1.12x | identical |
| fit, no covariate, 48 subjects | nothing | 1 | 0.151 | 0.123 | 1.23x | identical |
| fit, no covariate, 48 subjects | nothing | 8 | 0.047 | 0.042 | 1.13x | identical |
| fit, no covariate, 300 subjects | nothing | ambient | 1.385 | 1.019 | 1.36x | identical |
| fit, no covariate, 300 subjects | nothing | 1 | 10.546 | 7.615 | 1.38x | identical |
| fit, no covariate, 300 subjects | nothing | 8 | 1.779 | 1.288 | 1.38x | identical |
<!-- generated:kernel-step-timing:end -->

![Wall time of fits before and after the one-compartment step](assets/execution_kernel_step_timing.svg)

How to read it:

<!-- r-kernel-step:start -->
- **The 300-subject fit is 1.36x to 1.38x faster at one thread, at eight and on every core**, and
  every fit writes identical output. The work removed is per subject, so it leaves the scaling where
  it was.
- **The smaller fits gain 1.11x to 1.23x on one thread** and less on several, where their serial
  parts weigh more.
- **The occasion fits barely move** (1.00x to 1.02x): their loops take the same step, and what share
  of those fits the step is was not examined.
- **Only this kernel.** The other closed-form kernels have steps of their own. The
  `mammillary_linear` step forms a spectral decomposition of its parameters on every step and at
  every observation, which is the same repeat at a larger price; the next subsection takes it.
<!-- r-kernel-step:end -->

### The mammillary step: one decomposition per parameter set

A mammillary disposition is propagated through the eigenvalues and projectors of its rate matrix.
Both depend on the parameters alone, and forming them is the costly part of the kernel: roots of
the characteristic polynomial (trigonometric for three compartments) and, for each root, a
projector built as a product of matrices, all in the carrier of the pass.

- **What was repeated.** The decomposition was formed on every propagation step, again at every
  observation of an absorption model, and again for every dose of one that reads the amounts
  before it. Inside a
  step, each depot's convolution with a mode was formed once per row of that mode's projector,
  though it does not depend on the row.
- **What was computed with nothing in it.** With no infusion running, the infusion term was two
  products per mode and row, of zeros; with a depot whose zero-order input is not running, so
  was its forcing term.
- **What changed.** The parameters and their decomposition are one value (`Disposition`), which
  the loop replaces where it used to reassign the parameters, and which forms the decomposition
  on first use and keeps it. A depot's convolution is formed once per mode. A term whose rate
  is zero is left out.

Why the result cannot move:

- **A decomposition kept is the one formed each time**: the same function of the same
  parameters, and the loop holds no parameters outside the value that keeps it.
- **It still fails where it failed.** Forming the decomposition returns an error for some
  parameters (a square root of a negative number, for instance). It is
  formed on first use, not when the parameters are set, so a pass that never propagated under
  a parameter set still does not see its error.
- **A term left out here is exactly a term added.** Unlike the one-compartment step, this one
  need not add a positive zero. The amount a term is added to starts from the zero constant, a
  sum with `+0.0` in it is `-0.0` only if every other addend is, so the amount is never `-0.0`;
  and a zero of either sign added to a value that is not `-0.0` returns that value. The terms
  left out are zeros of both signs (a projector entry is negative for one of the modes), which
  is why the argument is needed.
- **Where a factor of the term is not finite, the term is computed**, for the reason given
  above.

| Property | Where it is tested | Control |
|---|---|---|
| A pass forms one decomposition per parameter set: one with fixed parameters, one more per covariate breakpoint, one per occasion | `mantra-engine`: `a_pass_forms_one_spectral_decomposition_per_parameter_set` (8, 8, 99 and 6 records give 1, 1, 2 and 3) | a count per record is what forming it on every step gives, and a count of one where the parameters change is what never forming it again gives; both fail |
| Every mammillary pass gives the bits of the step that formed each convolution for each row and computed every term: value, first order, second order over both carriers, fourth order at each grading | `mantra-engine`: `the_mammillary_step_gives_the_bits_of_the_step_that_computed_every_term` (one to three peripheral compartments; an infusion running, stopped and started again; depots with first-order and zero-order input; several routes; absorption models; a covariate that changes the disposition mid-stream; the occasion loop) | every pass of every case has a nonzero derivative entry |
| From states built to make negative zeros, the step gives the reference step's bits for all 64 sign patterns of the zero derivatives, with and without a depot | `mantra-engine`: `a_mammillary_step_from_negative_zero_derivatives_gives_the_reference_steps_bits` | the terms left out are shown to be zeros, and to hold a negative zero in some of them, on every carrier |
| With an infinite entry in a projector, the step computes the term and gives the reference step's result | `mantra-engine`: `a_mammillary_step_with_an_entry_that_is_not_finite_computes_its_zero_rate_terms` | the reference's amount holds a NaN there; with the projector entry not checked the test fails. The same check on the convolution has no test of its own |

<!-- generated:mammillary-step-timing:begin -->
Baseline `7c5fe6da33` against a dirty working tree on `7c5fe6da33`, 14 logical cores. Each cell is the median wall time of the release CLI over the row's repetitions (raw samples in the report); `ambient` is no `--threads`. Under a thread request the ambient pool of both builds is held to the request as well: the baseline's occasion fits mapped part of their work outside every region (section 6), and a row compares the cores it names.

| Command | Bound per subject | Threads requested | Before (s) | After (s) | Before / after | Output |
|---|---|---:|---:|---:|---:|---|
| fit, numeric covariate, 60 subjects | numeric covariate values | ambient | 0.057 | 0.060 | 0.96x | identical |
| fit, numeric covariate, 60 subjects | numeric covariate values | 1 | 0.105 | 0.106 | 0.99x | identical |
| fit, numeric covariate, 60 subjects | numeric covariate values | 4 | 0.050 | 0.050 | 1.00x | identical |
| fit, numeric covariate, 60 subjects | numeric covariate values | 8 | 0.046 | 0.046 | 1.00x | identical |
| fit, categorical covariate, 60 subjects | a categorical level, by rewriting the expressions that read it | ambient | 0.067 | 0.064 | 1.04x | identical |
| fit, categorical covariate, 60 subjects | a categorical level, by rewriting the expressions that read it | 1 | 0.113 | 0.115 | 0.99x | identical |
| fit, categorical covariate, 60 subjects | a categorical level, by rewriting the expressions that read it | 8 | 0.051 | 0.052 | 0.99x | identical |
| fit, marker covariate | whether a marker series has occurred | ambient | 0.108 | 0.109 | 0.99x | identical |
| fit, marker covariate | whether a marker series has occurred | 1 | 0.285 | 0.285 | 1.00x | identical |
| fit, marker covariate | whether a marker series has occurred | 8 | 0.098 | 0.098 | 1.00x | identical |
| fit, series-backed categorical covariate | a categorical level that changes in time | ambient | 0.090 | 0.092 | 0.98x | identical |
| fit, series-backed categorical covariate | a categorical level that changes in time | 1 | 0.280 | 0.280 | 1.00x | identical |
| fit, series-backed categorical covariate | a categorical level that changes in time | 8 | 0.089 | 0.088 | 1.01x | identical |
| fit-occasion, 50 subjects | nothing | ambient | 0.105 | 0.105 | 1.01x | identical |
| fit-occasion, 50 subjects | nothing | 1 | 0.179 | 0.180 | 1.00x | identical |
| fit-occasion, 50 subjects | nothing | 4 | 0.105 | 0.107 | 0.98x | identical |
| fit-occasion, 50 subjects | nothing | 8 | 0.100 | 0.101 | 0.99x | identical |
| fit-occasion with a period block, 8 subjects | nothing | ambient | 0.130 | 0.130 | 1.00x | identical |
| fit-occasion with a period block, 8 subjects | nothing | 1 | 0.136 | 0.136 | 1.00x | identical |
| fit-occasion with a period block, 8 subjects | nothing | 8 | 0.123 | 0.123 | 1.00x | identical |
| fit, no covariate, 8 subjects | nothing | ambient | 0.030 | 0.030 | 0.98x | identical |
| fit, no covariate, 8 subjects | nothing | 1 | 0.045 | 0.046 | 0.99x | identical |
| fit, no covariate, 8 subjects | nothing | 8 | 0.027 | 0.027 | 0.99x | identical |
| fit, no covariate, 48 subjects | nothing | ambient | 0.049 | 0.047 | 1.04x | identical |
| fit, no covariate, 48 subjects | nothing | 1 | 0.123 | 0.123 | 1.00x | identical |
| fit, no covariate, 48 subjects | nothing | 8 | 0.042 | 0.041 | 1.02x | identical |
| fit, two compartments, 16 subjects | nothing | ambient | 0.184 | 0.127 | 1.45x | identical |
| fit, two compartments, 16 subjects | nothing | 1 | 0.685 | 0.415 | 1.65x | identical |
| fit, two compartments, 16 subjects | nothing | 8 | 0.173 | 0.112 | 1.54x | identical |
| fit, three compartments, 16 subjects | nothing | ambient | 0.851 | 0.328 | 2.60x | identical |
| fit, three compartments, 16 subjects | nothing | 1 | 5.395 | 1.983 | 2.72x | identical |
| fit, three compartments, 16 subjects | nothing | 8 | 0.865 | 0.331 | 2.61x | identical |
| fit, no covariate, 300 subjects | nothing | ambient | 1.003 | 1.018 | 0.99x | identical |
| fit, no covariate, 300 subjects | nothing | 1 | 7.644 | 7.624 | 1.00x | identical |
| fit, no covariate, 300 subjects | nothing | 8 | 1.315 | 1.302 | 1.01x | identical |
<!-- generated:mammillary-step-timing:end -->

![Wall time of fits before and after the mammillary step](assets/execution_mammillary_step_timing.svg)

How to read it:

<!-- r-mammillary-step:start -->
- **The three-compartment fit is 2.60x to 2.72x faster and the two-compartment fit 1.45x to 1.65x**,
  at one thread, at eight and on every core, and both write identical output. The gain grows with
  the number of compartments because the decomposition does.
- **The other rows are fits of other kernels**, which this step does not change: they are its
  control.
<!-- r-mammillary-step:end -->

### The event schedule: a sorted list, and a heap only for what is queued

Every pass over a subject starts by putting the subject's records in step order. The scheduler
did that by pushing an entry per record onto a heap and popping them back.

- **What that cost.** An entry holds the step's time and what the step applies, both in the
  carrier of the pass, so on the stack carrier of a second-order pass an entry is about two
  carriers wide, whatever the record. A heap moves entries on every push and every pop. After the steps above a
  tenth of the 300-subject fit's samples were in the heap.
- **What was known before the loop.** Every record has a data time, so the order of the
  subject's records is fixed before the first step. Only what a loop queues while it runs has
  to be merged in as it arrives: a dose shifted by a lag the model supplies, and the stop of an
  infusion whose duration it supplies.
- **What changed.** The records are a sorted list of indices with a cursor, and an entry is
  built when its record is reached. The heap holds queued actions only. A step is the smaller
  of the next record and the heap's top, under the ordering the heap always used (time, the
  record's declared order, its source row, an infusion stop before anything else, then the
  sequence in which entries were made).
- **Why the result cannot move.** That ordering is total, so a heap and a sorted list give the
  same sequence, and merging a sorted list with a heap under one ordering gives the sequence of
  one heap holding both.

| Property | Where it is tested | Control |
|---|---|---|
| The steps, and what the two look-ahead reads say before each, are those of the scheduler that pushed every record through the heap | `mantra-engine`: `the_sorted_records_step_in_the_heaps_order` (records given in reverse; at one time and told apart by declared order, negative included; then by source row; then by an infusion stop; and a time of negative zero beside zero) | each stream is shown not to be in step order as given |
| A dose queued for a time that is exactly an observation's meets it in the heap's order, on every carrier | `mantra-engine`: `a_queued_dose_meets_a_record_at_its_time_in_the_heaps_order` | the tie is consequential: ordered first the observation reads an empty system, at a tie it reads the dose. With the tie decided by time alone the test fails |

<!-- generated:schedule-timing:begin -->
Baseline `ed7f12da44` against a dirty working tree on `ed7f12da44`, 14 logical cores. Each cell is the median wall time of the release CLI over the row's repetitions (raw samples in the report); `ambient` is no `--threads`. Under a thread request the ambient pool of both builds is held to the request as well: the baseline's occasion fits mapped part of their work outside every region (section 6), and a row compares the cores it names.

| Command | Bound per subject | Threads requested | Before (s) | After (s) | Before / after | Output |
|---|---|---:|---:|---:|---:|---|
| fit, numeric covariate, 60 subjects | numeric covariate values | ambient | 0.059 | 0.058 | 1.01x | identical |
| fit, numeric covariate, 60 subjects | numeric covariate values | 1 | 0.097 | 0.093 | 1.04x | identical |
| fit, numeric covariate, 60 subjects | numeric covariate values | 4 | 0.044 | 0.043 | 1.02x | identical |
| fit, numeric covariate, 60 subjects | numeric covariate values | 8 | 0.043 | 0.044 | 0.99x | identical |
| fit, categorical covariate, 60 subjects | a categorical level, by rewriting the expressions that read it | ambient | 0.064 | 0.064 | 1.00x | identical |
| fit, categorical covariate, 60 subjects | a categorical level, by rewriting the expressions that read it | 1 | 0.112 | 0.106 | 1.05x | identical |
| fit, categorical covariate, 60 subjects | a categorical level, by rewriting the expressions that read it | 8 | 0.049 | 0.048 | 1.02x | identical |
| fit, marker covariate | whether a marker series has occurred | ambient | 0.105 | 0.106 | 0.99x | identical |
| fit, marker covariate | whether a marker series has occurred | 1 | 0.280 | 0.263 | 1.07x | identical |
| fit, marker covariate | whether a marker series has occurred | 8 | 0.097 | 0.094 | 1.03x | identical |
| fit, series-backed categorical covariate | a categorical level that changes in time | ambient | 0.089 | 0.090 | 0.99x | identical |
| fit, series-backed categorical covariate | a categorical level that changes in time | 1 | 0.275 | 0.258 | 1.07x | identical |
| fit, series-backed categorical covariate | a categorical level that changes in time | 8 | 0.086 | 0.082 | 1.04x | identical |
| fit-occasion, 50 subjects | nothing | ambient | 0.104 | 0.098 | 1.06x | identical |
| fit-occasion, 50 subjects | nothing | 1 | 0.177 | 0.163 | 1.08x | identical |
| fit-occasion, 50 subjects | nothing | 4 | 0.106 | 0.099 | 1.07x | identical |
| fit-occasion, 50 subjects | nothing | 8 | 0.098 | 0.093 | 1.05x | identical |
| fit-occasion with a period block, 8 subjects | nothing | ambient | 0.127 | 0.124 | 1.02x | identical |
| fit-occasion with a period block, 8 subjects | nothing | 1 | 0.136 | 0.130 | 1.04x | identical |
| fit-occasion with a period block, 8 subjects | nothing | 8 | 0.120 | 0.118 | 1.02x | identical |
| fit, no covariate, 8 subjects | nothing | ambient | 0.030 | 0.030 | 1.01x | identical |
| fit, no covariate, 8 subjects | nothing | 1 | 0.045 | 0.045 | 1.01x | identical |
| fit, no covariate, 8 subjects | nothing | 8 | 0.026 | 0.027 | 0.99x | identical |
| fit, no covariate, 48 subjects | nothing | ambient | 0.052 | 0.049 | 1.05x | identical |
| fit, no covariate, 48 subjects | nothing | 1 | 0.124 | 0.120 | 1.03x | identical |
| fit, no covariate, 48 subjects | nothing | 8 | 0.043 | 0.042 | 1.01x | identical |
| fit, two compartments, 16 subjects | nothing | ambient | 0.124 | 0.121 | 1.02x | identical |
| fit, two compartments, 16 subjects | nothing | 1 | 0.415 | 0.407 | 1.02x | identical |
| fit, two compartments, 16 subjects | nothing | 8 | 0.112 | 0.110 | 1.01x | identical |
| fit, three compartments, 16 subjects | nothing | ambient | 0.327 | 0.328 | 1.00x | identical |
| fit, three compartments, 16 subjects | nothing | 1 | 1.962 | 1.961 | 1.00x | identical |
| fit, three compartments, 16 subjects | nothing | 8 | 0.325 | 0.330 | 0.99x | identical |
| fit, no covariate, 300 subjects | nothing | ambient | 0.981 | 0.906 | 1.08x | identical |
| fit, no covariate, 300 subjects | nothing | 1 | 7.548 | 6.672 | 1.13x | identical |
| fit, no covariate, 300 subjects | nothing | 8 | 1.292 | 1.151 | 1.12x | identical |
<!-- generated:schedule-timing:end -->

![Wall time of fits before and after the event schedule](assets/execution_schedule_timing.svg)

How to read it:

<!-- r-schedule:start -->
- **The 300-subject fit is 1.08x to 1.13x faster** and every fit writes identical output. Its
  subjects have 188 records each, against 10 to 14 in the smaller fits, so ordering them is a larger
  share of a pass there.
- **The other fits gain up to 1.08x on one thread** and about nothing on several. No row is slower
  than 0.99x.
- **The mammillary fits do not move**: sixteen subjects of twelve records, and a step that costs far
  more than its scheduling.
<!-- r-schedule:end -->

## 9. A population prepared once per run

Stage 2 left one piece unbuilt, the prepared population, because it measured a few percent. After
section 8's steps it no longer did, and it is the structure a lane or device kernel reads.

### What every pass repeated

A kernel pass starts by turning its subject's records into the stream it executes: unified doses
lowered to boundary actions (or kept whole for a model that resolves them at execution),
declared-value records dropped, and the records put in step order. None of it depends on a
parameter. Finding 4 of section 4 counted twenty lowerings per subject in one evaluation; a fit
makes thousands of passes over each subject and repeated it in each.

### What changed

- **A run keeps each subject's streams.** A `PreparedPopulation` borrows the subjects it is made
  for and holds, per subject, the stream of each kind a kernel asks for, built by the first pass
  that asks and kept with its step order. A driver runs its work inside it.
- **The execution layer carries it to the work.** `mantra-exec` gained a task context: a value
  installed around a piece of work is readable on whichever worker a region, a leaf axis or an
  outer axis inside it hands a task to, and nowhere once the work returns. That is what lets a
  kernel loop many calls below a driver find the driver's streams without a parameter on every
  function between.
- **One function opens a region over a population.** Each population-level operation opened its
  parallel region with the thread request alone. It now opens it through `prepared::region`
  (40 sites; six operations that evaluate a batch of populations use `prepared::region_over`),
  which puts the population's streams in force for the region unless an enclosing region already
  did. So the outermost region over a population is what its streams live as long as: a fit, a
  closure called on its own, or one evaluation.
- **A pass finds its subject by address.** While a `PreparedPopulation` exists it holds a borrow
  of its subjects, so nothing can move, change or free them, and a reference whose address is
  one of theirs is that subject. A subject that is not one of them (a copy carrying analysis
  probes, a truncated copy) is at another address and builds its stream for the pass, as before.
- **A fit evaluates the population it was given.** The fitters evaluated trials on a copy of the
  population, made again after every accepted step, and reported on another. Both are the
  caller's own population now, unless a subject has been excluded. That removes a copy of every
  record per accepted step, and it is what lets a fit's passes find the streams of its run.
- **The three functions every kernel obtains its stream through ask the prepared population
  first.** Stage 2 had already given the construction of a stream one home; nothing changed in
  any kernel.

### The streams as columns

The same streams are available as the columns a lane or device kernel reads
(`PreparedPopulation::lowered_columns`): one array per field, every subject's records end to
end, an offset per subject. The fields are those a closed-form step and a likelihood branch on
and compute with: time, declared order, source row, kind (the censoring direction is part of
it), endpoint, the record's amount, rate or value, its censoring limits, and each subject's step
order. `StreamColumns::buckets` groups the subjects at the three levels of section 2.

Their first reader was the shape census of section 2, which counted from its own keys built over
the records and now counts from these columns and buckets; its report over the fixtures then
checked in was byte for byte what it had been. The lane passes of section 10 read them since.

Why no result can move: a stream read from a prepared population is built by the function that
built it for each pass, from a subject that cannot have changed.

| Property | Where it is tested | Control |
|---|---|---|
| A context installed around a region reaches every task of every leaf axis in it, on workers that are not the installing thread, and no task once the installing call has returned | `mantra-exec`: `a_context_reaches_every_task_of_a_region_and_none_after_it` | the tasks are shown to run on several workers, none of them the installing thread, so a thread-local alone would be absent; the same pool entered again sees nothing |
| The same for an outer axis and the leaf axes its tasks open; contexts nest by type, are restored after a panic, and one of the same type further out stays reachable | `mantra-exec`: `a_context_reaches_the_tasks_of_an_outer_axis_and_what_they_open`, `contexts_nest_by_type_and_are_restored`, `a_search_reaches_an_outer_context_of_the_same_type` | none beyond the assertions |
| Every pass over every subject returns the same bits with a prepared population in force as without, on the round that builds the streams and on the round that reads them, for each of the four kinds of stream | `mantra-engine`: `a_prepared_population_changes_no_result` | one build per subject and kind however many passes read it, against more than five times that for one round without |
| A copy of a prepared subject, with the subject's identifier and one record fewer, executes its own records | `mantra-engine`: `a_copy_of_a_prepared_subject_is_not_served_the_originals_stream` | a lookup by identifier would return the original's stream and one observation too many |
| A region over a population whose streams are already in force reads them, on every worker, and makes none of its own | `mantra-engine`: `a_region_reads_the_streams_already_in_force_on_every_worker` | regions over a copy of the population do not find those streams and leave them unbuilt |
| The columns hold every lowered record field for field, and each subject's step order is the order of the scheduler that pushes every record through a heap | `mantra-engine`: `the_columns_hold_every_lowered_record_field_for_field` | the cases are shown to hold doses, infusion boundaries, censored and aggregate records, resets and named endpoints, so no column is compared only where it is empty |
| Subjects share a bucket exactly as far as their streams agree; each level refines the next | `mantra-engine`: `buckets_group_subjects_by_what_their_streams_share`, `each_shape_level_refines_the_next` | five subjects built so that each level separates a different pair |
| Every fit family lowers each subject's stream once | `mantra-fit`: `tests/fit_lowers_once.rs` (every optimizer under both objectives, a mixture with fixed and fitted weights, and the occasion, group, group-chain and group-and-occasion fits) | two evaluations that share no region lower every subject twice. On the way to passing, this test found the fitters' copies of the population: with them the same fits lowered each subject 15 to 31 times |

<!-- generated:stream-lowerings:begin -->
| Fit | Subjects | Stream lowerings in the fit | Per subject | Conditional-objective calls in the fit |
|---|---:|---:|---:|---:|
| NaturalGradient | 8 | 8 | 1 | 705 |
| NaturalGradient, adaptive Gauss-Hermite | 8 | 8 | 1 | 3,436 |
| Fisher | 8 | 8 | 1 | 846 |
| Fisher, adaptive Gauss-Hermite | 8 | 8 | 1 | 2,550 |
| Euclidean | 8 | 8 | 1 | 1,790 |
| Euclidean, adaptive Gauss-Hermite | 8 | 8 | 1 | 5,223 |
| Bfgs | 8 | 8 | 1 | 9,278 |
| Bfgs, adaptive Gauss-Hermite | 8 | 8 | 1 | 14,883 |
| Lbfgs | 8 | 8 | 1 | 4,031 |
| Lbfgs, adaptive Gauss-Hermite | 8 | 8 | 1 | 7,122 |
| Rbfgs | 8 | 8 | 1 | 966 |
| Rbfgs, adaptive Gauss-Hermite | 8 | 8 | 1 | 3,094 |
| Rtr | 8 | 8 | 1 | 832 |
| Rtr, adaptive Gauss-Hermite | 8 | 8 | 1 | 2,744 |
| JointSimultaneous | 8 | 8 | 1 | 313 |
| mixture, weights "fixed" | 10 | 650 | 65 | 32,081 |
| mixture, weights "fit" | 10 | 650 | 65 | 33,765 |
| occasion fit | 50 | 50 | 1 | not counted |
| group fit | 48 | 48 | 1 | not counted |
| group-chain fit | 48 | 48 | 1 | not counted |
| group-and-occasion fit | 12 | 12 | 1 | not counted |
<!-- generated:stream-lowerings:end -->

A mixture's metric is a Monte Carlo score: it simulates populations and evaluates each once.
Their subjects are new subjects, lowered once each for the region that evaluates them, which is
why those two rows are a whole number of populations and not one.

### Wall time against the commit before

<!-- generated:prepared-population-timing:begin -->
Baseline `6af003dcd3` against a dirty working tree on `6af003dcd3`, 14 logical cores. Each cell is the median wall time of the release CLI over the row's repetitions (raw samples in the report); `ambient` is no `--threads`. Under a thread request the ambient pool of both builds is held to the request as well: the baseline's occasion fits mapped part of their work outside every region (section 6), and a row compares the cores it names.

| Command | Bound per subject | Threads requested | Before (s) | After (s) | Before / after | Output |
|---|---|---:|---:|---:|---:|---|
| fit, numeric covariate, 60 subjects | numeric covariate values | ambient | 0.059 | 0.059 | 1.01x | identical |
| fit, numeric covariate, 60 subjects | numeric covariate values | 1 | 0.094 | 0.090 | 1.05x | identical |
| fit, numeric covariate, 60 subjects | numeric covariate values | 4 | 0.045 | 0.043 | 1.05x | identical |
| fit, numeric covariate, 60 subjects | numeric covariate values | 8 | 0.044 | 0.043 | 1.01x | identical |
| fit, categorical covariate, 60 subjects | a categorical level, by rewriting the expressions that read it | ambient | 0.064 | 0.064 | 0.99x | identical |
| fit, categorical covariate, 60 subjects | a categorical level, by rewriting the expressions that read it | 1 | 0.108 | 0.103 | 1.05x | identical |
| fit, categorical covariate, 60 subjects | a categorical level, by rewriting the expressions that read it | 8 | 0.049 | 0.048 | 1.02x | identical |
| fit, marker covariate | whether a marker series has occurred | ambient | 0.106 | 0.103 | 1.03x | identical |
| fit, marker covariate | whether a marker series has occurred | 1 | 0.263 | 0.245 | 1.07x | identical |
| fit, marker covariate | whether a marker series has occurred | 8 | 0.095 | 0.091 | 1.04x | identical |
| fit, series-backed categorical covariate | a categorical level that changes in time | ambient | 0.086 | 0.086 | 1.00x | identical |
| fit, series-backed categorical covariate | a categorical level that changes in time | 1 | 0.263 | 0.248 | 1.06x | identical |
| fit, series-backed categorical covariate | a categorical level that changes in time | 8 | 0.082 | 0.079 | 1.04x | identical |
| fit-occasion, 50 subjects | nothing | ambient | 0.100 | 0.095 | 1.05x | identical |
| fit-occasion, 50 subjects | nothing | 1 | 0.167 | 0.159 | 1.05x | identical |
| fit-occasion, 50 subjects | nothing | 4 | 0.100 | 0.098 | 1.02x | identical |
| fit-occasion, 50 subjects | nothing | 8 | 0.096 | 0.094 | 1.02x | identical |
| fit-occasion with a period block, 8 subjects | nothing | ambient | 0.127 | 0.126 | 1.01x | identical |
| fit-occasion with a period block, 8 subjects | nothing | 1 | 0.134 | 0.135 | 0.99x | identical |
| fit-occasion with a period block, 8 subjects | nothing | 8 | 0.119 | 0.120 | 1.00x | identical |
| fit, no covariate, 8 subjects | nothing | ambient | 0.030 | 0.031 | 1.00x | identical |
| fit, no covariate, 8 subjects | nothing | 1 | 0.045 | 0.045 | 1.00x | identical |
| fit, no covariate, 8 subjects | nothing | 8 | 0.026 | 0.026 | 0.98x | identical |
| fit, no covariate, 48 subjects | nothing | ambient | 0.049 | 0.047 | 1.04x | identical |
| fit, no covariate, 48 subjects | nothing | 1 | 0.119 | 0.117 | 1.02x | identical |
| fit, no covariate, 48 subjects | nothing | 8 | 0.042 | 0.041 | 1.01x | identical |
| fit, two compartments, 16 subjects | nothing | ambient | 0.124 | 0.121 | 1.03x | identical |
| fit, two compartments, 16 subjects | nothing | 1 | 0.409 | 0.408 | 1.00x | identical |
| fit, two compartments, 16 subjects | nothing | 8 | 0.110 | 0.110 | 1.00x | identical |
| fit, three compartments, 16 subjects | nothing | ambient | 0.325 | 0.326 | 1.00x | identical |
| fit, three compartments, 16 subjects | nothing | 1 | 1.958 | 1.953 | 1.00x | identical |
| fit, three compartments, 16 subjects | nothing | 8 | 0.330 | 0.332 | 0.99x | identical |
| fit, no covariate, 300 subjects | nothing | ambient | 0.929 | 0.797 | 1.16x | identical |
| fit, no covariate, 300 subjects | nothing | 1 | 6.654 | 6.209 | 1.07x | identical |
| fit, no covariate, 300 subjects | nothing | 8 | 1.189 | 1.022 | 1.16x | identical |
<!-- generated:prepared-population-timing:end -->

![Wall time of fits before and after a run kept its subjects' streams](assets/execution_prepared_population_timing.svg)

How to read it:

<!-- r-prepared-population:start -->
- **The 300-subject fit is 1.07x faster on one thread and 1.16x on eight and on every core**, and
  every fit writes identical output. It gains more on several threads than on one because part of
  what went was serial: the copy of the population after every accepted step.
- **The other fits gain up to 1.07x on one thread** and little on several. No row is slower than
  0.98x.
- **The gain is modest because the work removed was**: lowering was a few percent of a fit's samples
  when this was chosen (section 8). The reason to build it is the columns.
<!-- r-prepared-population:end -->

### What it holds in memory

Keeping the streams is memory traded for that time. A pass used to build one subject's stream,
read it and drop it, so an evaluation's peak was a few subjects' worth; a run now holds every
subject's stream until it ends.

<!-- generated:prepared-population-memory:begin -->
Peak live Rust heap above what was live when the operation began, one thread, at `6af003dc` (before) and with the streams kept (after).

| Subjects | Records | Population in memory (MiB) | Evaluation peak before (MiB) | Evaluation peak after (MiB) | Held per record (bytes) | Closure peak before (MiB) | Closure peak after (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 300 | 56,394 | 24.6 | 0.6 | 11.2 | 198 | 83.3 | 83.3 |
| 1,000 | 187,982 | 82.0 | 1.7 | 37.3 | 199 | 277.4 | 277.4 |
| 10,000 | 1,880,016 | 820.0 | 16.5 | 373.0 | 199 | 2774.0 | 2774.0 |
<!-- generated:prepared-population-memory:end -->

How to read it:

<!-- r-memory-bullets:start -->
- **A run holds about 199 bytes per lowered record that it did not**, at every cohort size: 11 MiB
  for 300 subjects and 373 MiB for 10,000, a little under half of what the population itself
  occupies. A stream is a copy of the subject's records in the form the scalar kernels read, and
  that form is the event document's own record, with its subject identifier and the widest variant
  of the record kind in every row.
- **The closure's peak with its report did not move.** That peak is the report (one entry per source
  record), and it not moving says it is reached where the streams are no longer held; where exactly
  was not traced. Without the report the closure's peak rises as the evaluation's does (the
  300-subject study of `validation/large_scale`; see its [memory
  characterization](../large_scale/README.md#memory-characterization)).
- **It is the length of the outermost region, not of the process.** The streams go when the fit, the
  closure or the evaluation that opened the region returns.
<!-- r-memory-bullets:end -->

### A stream that is the subject's own records is not copied

A kept stream is a copy of the subject's records, and it only has to be one where it differs
from them. This was the third decision at gate G3 (section 10): where a subject's records are
already the stream, read them where they are.

- **One function says when.** `mantra_data::is_lowered_where` holds when lowering would return
  a subject's records as they stand: none is a record it drops (a series event, a covariate
  value), none is a dose it lowers, and they are already in step order, so its stable sort
  moves nothing. It is asked with the doses the stream lowers: all of them, the intravenous
  ones, or none.
- **The three functions a kernel obtains its stream through ask it before they build.** Where
  it holds they build nothing, and `prepared::stream` keeps the step order alone.
- **A stream is a handle on one of the two.** `ExecutionStream` now borrows its subject and
  reads the subject's records where no copy is kept and the copy otherwise. Nothing changed in
  any kernel: each reads its stream as it did. A pass with no prepared population in force
  reads the subject the same way, where it used to copy the records for the pass.

<!-- generated:streams-in-place:begin -->
The subjects of the 286 checked-in event fixtures that load, as compiled from their documents: how many are a stream as they stand, and so are read where they are with no copy kept.

| Stream | Asked for by | Subjects that are it as they stand | Their records | Fixtures where every subject is |
|---|---|---:|---:|---:|
| every dose lowered | every kernel but those below | 288 of 7,052 | 3,567 of 146,073 | 16 of 286 |
| doses kept whole | a model that resolves doses at execution; an absorption history | 4,805 of 7,052 | 110,602 of 146,073 | 229 of 286 |
<!-- generated:streams-in-place:end -->

How to read it:

- **It does not reach the common case, and the saving is small.** An event document's doses are
  unified `dose` records. That includes a `v1alpha3` document written as boundary actions,
  which loading migrates to unified doses. A unified dose has to be lowered, so a subject with
  a dose keeps the copy of its lowered stream and the 200 bytes per record of the table above
  stand for it: that is every cohort of that table and the 300-subject study of
  `validation/large_scale`. The subjects that are their own lowered stream are those with no
  dose and no declared-value record (two fixtures of observation-only subjects, one scenario
  and four subjects of a meta-analysis), and those a caller of the library holds as boundary
  actions in order.
<!-- r-pediatric:start -->
- **It reaches the streams that keep a dose whole.** A model that resolves doses at execution and a
  kernel that reads an absorption history step through the document's own records, and a subject
  with no declared-value record is that stream as it stands. The row counts every subject that would
  be, whichever model it is fitted with, and most are fitted with a model that asks for the lowered
  stream. It is 229 of 286 fixtures and 4,805 of 7,052 subjects; of the 2,247 subjects that are not,
  600 are the virtual population of `validation/pediatric_ads`, each subject of which carries
  covariate values.
<!-- r-pediatric:end -->
- **How this was described at the gate.** The option read "removes most of the cost for
  datasets with no unified dose records". That holds for such a dataset, and no dataset read
  from an event document with a dose in it is one, which the description did not say and the
  note it was written from had wrong (it counted record kinds in the fixture files, before the
  migration that loading applies). The larger option at that gate, kernels reading the
  columns, is what would remove the copy for a dataset with doses; it is not built.
- **No memory was re-measured for this step.** The cohorts of the memory table are unified
  doses, so their rows are what they were. What a subject read in place saves is its row of
  that table, about 200 bytes per record, by the measurement above and not by a new one.

| Property | Where it is tested | Control |
|---|---|---|
| `is_lowered_where` holds exactly where the lowering returns the records as they stand, to the bit, for each of the three sets of doses a stream lowers | `mantra-data`: `records_are_already_lowered_exactly_where_lowering_returns_them_as_they_stand` | eleven streams, ten of them changed by some lowering: a dose of each route, a series event, a covariate value, records out of order by time, by source row and by explicit order, a negative zero time after a positive one, an infusion's start before its simultaneous stop. The answer is held to the lowering itself in both directions |
| A subject that is already the stream a kernel asks for is read at its own address, keeps no copy when prepared, and returns the passes it returns from a copy, for a lowered stream, a stream of doses resolved at execution and an absorption history | `mantra-engine`: `records_that_are_already_the_stream_are_read_from_the_subject` | the same records reversed keep a copy and return the ordered subject's passes; the unified doses they were lowered from keep a copy; a subject with a series event added keeps a copy without it and returns the passes of the subject without it |

Eight wrong versions were each run against these tests and each failed one: the predicate
without its order condition, accepting a dose, or accepting a declared-value record; the handle
always reading the subject; the step order always taken from the subject; and each of the three
stream functions answering that its stream is in place when it is not.

### What this is not yet

- **The kept stream is the record form, not the columns.** The 200 bytes per record above are
  what the scalar kernels' input costs to keep. The columns are numeric arrays and far smaller,
  but a run that kept only them would need every kernel to read them. The lane passes of
  section 10 read the columns, and a run that asks for lanes holds both.
- **A field that is not a number is not a column**: a reset's compartments, an exclusion's
  reason, an aggregate record's summary statistics, a dose's tags. A reader that needs one reads
  the record the row came from.
- **Only the statically lowered kind has columns.** A model that resolves doses at execution
  keeps whole dose records, and what they become depends on the state.

## 10. Lanes: several subjects through one pass

A kernel pass over one subject is a fixed sequence of arithmetic on a derivative carrier. The
same sequence serves several subjects at once when every number in it holds one entry per
subject: a **lane**. That is what a vector unit or an accelerator executes, and this section is
the first kernel that runs that way, on this machine's CPU, with no dependency added.

### One source for one lane and for several

- **The fixed-width carriers are written once.** `SecondOrderFixed<N>` and `FirstOrderFixed<N>`
  held `f64` entries; their arithmetic is now written over the number an entry is made of, an
  `f64` or `L` of them side by side (`F64x<L>`). The scalar carrier is that source at `f64` and
  runs the operations it ran; the lane carrier is the same source at `F64x<L>`, where every
  operation is the scalar operation applied to each lane on its own. Nothing is reassociated or
  fused, and an elementary function is the scalar function called once per lane.
- **So is the fourth-order carrier.** `HigherOrderDual` and the tensors it stores hold `f64`
  entries by default and `F64x<L>` entries in their lane form; its product, quotient, sum,
  composition and scaling are one source for both. A lane carrier has one shape (order and
  gradings) for all its lanes, which is what subjects seeded the same way have. The index plans
  a product walks are the scalar carrier's, read once per entry for every lane.
- **A kernel computes with what both have.** `JetAlgebra` (`mantra-model`, `lanes`) is the part
  of `DualNumber` a closed-form step uses, with one difference: where a scalar step read a value
  to decide an `if`, it takes a **mask**, one truth value per lane. Every `DualNumber` is a
  `JetAlgebra` of one lane, so a step written over it is the step every scalar caller runs.
- **A branch becomes a selection.** `branch(mask, a, b)` runs the arm every lane agrees on; on
  one lane that is the arm the `if` ran. Where lanes disagree it runs both over every lane and
  each lane keeps its own. The arm a lane discards may divide by that lane's zero; the result is
  an infinity or a NaN that the selection drops.
- **The one-compartment step is that source** (`mantra-engine`, `kernel_steps`). Its four
  decisions (an interval of exactly zero, no infusion running, a rate that is not positive, two
  rates nearly equal) are masks. The scalar loops call it as they called the step it replaces.

The scalar loops run the shared step where they ran their own. What that did to fits:

<!-- generated:shared-step-timing:begin -->
Baseline `8e8062914c` against a dirty working tree on `8e8062914c`, 14 logical cores. Each cell is the median wall time of the release CLI over the row's repetitions (raw samples in the report); `ambient` is no `--threads`. Under a thread request the ambient pool of both builds is held to the request as well: the baseline's occasion fits mapped part of their work outside every region (section 6), and a row compares the cores it names.

| Command | Bound per subject | Threads requested | Before (s) | After (s) | Before / after | Output |
|---|---|---:|---:|---:|---:|---|
| fit, numeric covariate, 60 subjects | numeric covariate values | ambient | 0.058 | 0.061 | 0.96x | identical |
| fit, numeric covariate, 60 subjects | numeric covariate values | 1 | 0.092 | 0.093 | 1.00x | identical |
| fit, numeric covariate, 60 subjects | numeric covariate values | 4 | 0.044 | 0.045 | 0.98x | identical |
| fit, numeric covariate, 60 subjects | numeric covariate values | 8 | 0.045 | 0.044 | 1.01x | identical |
| fit, categorical covariate, 60 subjects | a categorical level, by rewriting the expressions that read it | ambient | 0.065 | 0.064 | 1.01x | identical |
| fit, categorical covariate, 60 subjects | a categorical level, by rewriting the expressions that read it | 1 | 0.104 | 0.105 | 0.99x | identical |
| fit, categorical covariate, 60 subjects | a categorical level, by rewriting the expressions that read it | 8 | 0.050 | 0.049 | 1.02x | identical |
| fit, marker covariate | whether a marker series has occurred | ambient | 0.104 | 0.102 | 1.02x | identical |
| fit, marker covariate | whether a marker series has occurred | 1 | 0.244 | 0.249 | 0.98x | identical |
| fit, marker covariate | whether a marker series has occurred | 8 | 0.091 | 0.091 | 1.00x | identical |
| fit, series-backed categorical covariate | a categorical level that changes in time | ambient | 0.086 | 0.087 | 0.99x | identical |
| fit, series-backed categorical covariate | a categorical level that changes in time | 1 | 0.244 | 0.246 | 0.99x | identical |
| fit, series-backed categorical covariate | a categorical level that changes in time | 8 | 0.080 | 0.081 | 0.99x | identical |
| fit-occasion, 50 subjects | nothing | ambient | 0.095 | 0.097 | 0.99x | identical |
| fit-occasion, 50 subjects | nothing | 1 | 0.158 | 0.161 | 0.98x | identical |
| fit-occasion, 50 subjects | nothing | 4 | 0.098 | 0.098 | 1.00x | identical |
| fit-occasion, 50 subjects | nothing | 8 | 0.092 | 0.091 | 1.01x | identical |
| fit-occasion with a period block, 8 subjects | nothing | ambient | 0.124 | 0.124 | 1.00x | identical |
| fit-occasion with a period block, 8 subjects | nothing | 1 | 0.131 | 0.131 | 1.00x | identical |
| fit-occasion with a period block, 8 subjects | nothing | 8 | 0.118 | 0.117 | 1.01x | identical |
| fit, no covariate, 8 subjects | nothing | ambient | 0.029 | 0.030 | 0.97x | identical |
| fit, no covariate, 8 subjects | nothing | 1 | 0.044 | 0.044 | 1.01x | identical |
| fit, no covariate, 8 subjects | nothing | 8 | 0.027 | 0.026 | 1.01x | identical |
| fit, no covariate, 48 subjects | nothing | ambient | 0.047 | 0.049 | 0.97x | identical |
| fit, no covariate, 48 subjects | nothing | 1 | 0.117 | 0.117 | 1.00x | identical |
| fit, no covariate, 48 subjects | nothing | 8 | 0.041 | 0.041 | 1.00x | identical |
| fit, two compartments, 16 subjects | nothing | ambient | 0.122 | 0.121 | 1.01x | identical |
| fit, two compartments, 16 subjects | nothing | 1 | 0.406 | 0.406 | 1.00x | identical |
| fit, two compartments, 16 subjects | nothing | 8 | 0.110 | 0.109 | 1.01x | identical |
| fit, three compartments, 16 subjects | nothing | ambient | 0.332 | 0.332 | 1.00x | identical |
| fit, three compartments, 16 subjects | nothing | 1 | 1.963 | 1.965 | 1.00x | identical |
| fit, three compartments, 16 subjects | nothing | 8 | 0.330 | 0.332 | 0.99x | identical |
| fit, no covariate, 300 subjects | nothing | ambient | 0.776 | 0.801 | 0.97x | identical |
| fit, no covariate, 300 subjects | nothing | 1 | 6.220 | 6.193 | 1.00x | identical |
| fit, no covariate, 300 subjects | nothing | 8 | 1.041 | 1.028 | 1.01x | identical |
<!-- generated:shared-step-timing:end -->

![Wall time of fits before and after the step moved to the shared source](assets/execution_shared_step_timing.svg)

<!-- r-shared-step:start -->
How to read it: nothing moved. Every fit writes identical output, and the ratios run from 0.96x to
1.02x with a median of 1.00x, on both sides of one; on one thread, where a row is least noisy, from
0.98x to 1.01x. The step a scalar loop runs is the step it ran, reached through one more generic
function.
<!-- r-shared-step:end -->

The fourth-order carrier is the hottest code of a fit (finding 6 of section 4), and it too now
runs from the shared source. What that did to fits:

<!-- generated:lane-carrier-timing:begin -->
Baseline `1604c934ad` against a dirty working tree on `1604c934ad`, 14 logical cores. Each cell is the median wall time of the release CLI over the row's repetitions (raw samples in the report); `ambient` is no `--threads`. Under a thread request the ambient pool of both builds is held to the request as well: the baseline's occasion fits mapped part of their work outside every region (section 6), and a row compares the cores it names.

| Command | Bound per subject | Threads requested | Before (s) | After (s) | Before / after | Output |
|---|---|---:|---:|---:|---:|---|
| fit, numeric covariate, 60 subjects | numeric covariate values | ambient | 0.056 | 0.056 | 1.00x | identical |
| fit, numeric covariate, 60 subjects | numeric covariate values | 1 | 0.095 | 0.093 | 1.02x | identical |
| fit, numeric covariate, 60 subjects | numeric covariate values | 4 | 0.042 | 0.042 | 1.01x | identical |
| fit, numeric covariate, 60 subjects | numeric covariate values | 8 | 0.044 | 0.043 | 1.03x | identical |
| fit, categorical covariate, 60 subjects | a categorical level, by rewriting the expressions that read it | ambient | 0.062 | 0.062 | 0.99x | identical |
| fit, categorical covariate, 60 subjects | a categorical level, by rewriting the expressions that read it | 1 | 0.106 | 0.105 | 1.01x | identical |
| fit, categorical covariate, 60 subjects | a categorical level, by rewriting the expressions that read it | 8 | 0.048 | 0.048 | 1.01x | identical |
| fit, marker covariate | whether a marker series has occurred | ambient | 0.104 | 0.101 | 1.02x | identical |
| fit, marker covariate | whether a marker series has occurred | 1 | 0.249 | 0.249 | 1.00x | identical |
| fit, marker covariate | whether a marker series has occurred | 8 | 0.092 | 0.091 | 1.00x | identical |
| fit, series-backed categorical covariate | a categorical level that changes in time | ambient | 0.089 | 0.085 | 1.05x | identical |
| fit, series-backed categorical covariate | a categorical level that changes in time | 1 | 0.248 | 0.249 | 1.00x | identical |
| fit, series-backed categorical covariate | a categorical level that changes in time | 8 | 0.082 | 0.080 | 1.02x | identical |
| fit-occasion, 50 subjects | nothing | ambient | 0.097 | 0.097 | 1.00x | identical |
| fit-occasion, 50 subjects | nothing | 1 | 0.161 | 0.160 | 1.01x | identical |
| fit-occasion, 50 subjects | nothing | 4 | 0.097 | 0.096 | 1.01x | identical |
| fit-occasion, 50 subjects | nothing | 8 | 0.092 | 0.092 | 1.00x | identical |
| fit-occasion with a period block, 8 subjects | nothing | ambient | 0.125 | 0.124 | 1.01x | identical |
| fit-occasion with a period block, 8 subjects | nothing | 1 | 0.131 | 0.131 | 1.00x | identical |
| fit-occasion with a period block, 8 subjects | nothing | 8 | 0.119 | 0.117 | 1.02x | identical |
| fit, no covariate, 8 subjects | nothing | ambient | 0.029 | 0.030 | 0.98x | identical |
| fit, no covariate, 8 subjects | nothing | 1 | 0.044 | 0.044 | 0.99x | identical |
| fit, no covariate, 8 subjects | nothing | 8 | 0.027 | 0.027 | 0.98x | identical |
| fit, no covariate, 48 subjects | nothing | ambient | 0.048 | 0.048 | 1.00x | identical |
| fit, no covariate, 48 subjects | nothing | 1 | 0.118 | 0.117 | 1.01x | identical |
| fit, no covariate, 48 subjects | nothing | 8 | 0.041 | 0.040 | 1.02x | identical |
| fit, two compartments, 16 subjects | nothing | ambient | 0.122 | 0.123 | 0.99x | identical |
| fit, two compartments, 16 subjects | nothing | 1 | 0.409 | 0.405 | 1.01x | identical |
| fit, two compartments, 16 subjects | nothing | 8 | 0.109 | 0.110 | 0.99x | identical |
| fit, three compartments, 16 subjects | nothing | ambient | 0.332 | 0.331 | 1.00x | identical |
| fit, three compartments, 16 subjects | nothing | 1 | 1.965 | 1.958 | 1.00x | identical |
| fit, three compartments, 16 subjects | nothing | 8 | 0.329 | 0.333 | 0.99x | identical |
| fit, no covariate, 300 subjects | nothing | ambient | 0.781 | 0.811 | 0.96x | identical |
| fit, no covariate, 300 subjects | nothing | 1 | 6.259 | 6.242 | 1.00x | identical |
| fit, no covariate, 300 subjects | nothing | 8 | 1.046 | 1.062 | 0.98x | identical |
<!-- generated:lane-carrier-timing:end -->

![Wall time of fits before and after the fourth-order carrier moved to the shared source](assets/execution_lane_carrier_timing.svg)

<!-- r-lane-carrier:start -->
How to read it: nothing moved here either. Every fit writes identical output; the ratios run from
0.96x to 1.05x with a median of 1.00x, and on one thread from 0.99x to 1.02x. The 300-subject fit on
one thread, which spends most of its time in this carrier, took 6.26 s before and 6.24 s after. The
carrier a scalar pass runs is the carrier it ran.
<!-- r-lane-carrier:end -->

### The lane pass

`kernel_steps::lane_pass` steps one subject per lane through the columns of section 9, over
whichever carrier it is given: the second-order pass and the fourth-order pass are the same loop
with different seeds. It is one loop for every kernel with a lane form. A kernel is a
`LaneKernel`: how its state advances over an interval, what a dose record of each kind does to
it, and what an observation reads; the loop owns the records, the times, the masks and the
faults. The lanes share a trip count and nothing else: the subjects of a lane group have the
same number of lowered records (the length bucket, which covers nearly all of the
300-subject study where the same sequence of record kinds covers about half; finding 9 of
section 4 and the census table have the figures). At one step a lane may dose its depot while
another stops an infusion, a third reads out and a fourth has not moved in time, so every action
of a record is applied under the mask of the lanes whose record it is.

A lane a record does not touch is **selected**, never added a zero: `x + 0.0` turns a `-0.0`
into `+0.0`, and the scalar loop adds nothing to an amount a record does not touch.

`lane_passes::joint_second_order_sensitivities` and `joint_higher_order_sensitivities` are the
population-level functions: each takes one pass per subject at known random effects and returns,
for each, what the per-subject function returns. They group the passes by record count, run
each group in a lane pass and run every other pass through the per-subject function, through one
shared routine. They also return how many passes a lane pass computed, so a caller can report
what a request for lanes amounted to.

<!-- generated:lane-capabilities:begin -->
The table `lane_passes::LANE_CAPABILITIES`, which the dispatch reads, with the 588 checked-in models that compile (24 of 612 are invalid on purpose) placed in their rows: 428 of them (73%) are plans of a kernel with a lane form.

| Kernel | Plans | Lane passes | Dose records a lane pass executes | Checked-in models |
|---|---|---|---|---:|
| `one_compartment_linear` | all | runs on the lane loop | `bolus_dose`, `extravascular_dose`, `infusion_start`, `infusion_stop` | 273 |
| `mammillary_linear` | central dosing, depots, and route sets of those | runs on the lane loop | `bolus_dose`, `extravascular_dose`, `infusion_start`, `infusion_stop`, `extravascular_infusion_start`, `extravascular_infusion_stop` | 138 |
| `mammillary_linear` | an absorption model | no lane form: each read-out sums over a dose history | none | 10 |
| `mammillary_linear` | more peripherals than the analytical kernel solves (the matrix-exponential backend) | no lane form: a backend compilation infers (the matrix exponential past three peripherals, issue #92, or for a generic_ode proved affine, issue #139) runs the scalar loop | none | 1 |
| `one_compartment_michaelis_menten` | all | runs on the lane loop | `bolus_dose` | 2 |
| `one_compartment_zero_order_elimination` | all | runs on the lane loop | `bolus_dose` | 2 |
| `transit_absorption_linear` | all | no lane form: each read-out sums over a dose history | none | 5 |
| `matrix_exponential` | all | runs on the lane loop; a closure takes its fourth-order pass in lanes and not its second-order pass, which was measured slower in lanes (section 11) | `bolus_dose`, `extravascular_dose`, `infusion_start`, `infusion_stop`, `extravascular_infusion_start`, `extravascular_infusion_stop` | 13 |
| `generic_ode` | integrated (not proved affine in its state, or kept on the integrator) | no lane form yet: an adaptive integrator (stage 5) | none | 97 |
| `generic_ode` | proved affine in its state (the matrix-exponential backend, issue #139) | no lane form: a backend compilation infers (the matrix exponential past three peripherals, issue #92, or for a generic_ode proved affine, issue #139) runs the scalar loop | none | 47 |

For a kernel on the lane loop:

| Pass | How it is taken |
|---|---|
| joint second order | in lanes where the pass is at most nine coordinates wide: the fixed-width carriers have a lane form and no wider one is instantiated |
| joint third and fourth order, under any grading, with or without a direction column | in lanes at any width: the fourth-order carrier has a lane form |
| joint first order (the observation term's gradient) | in lanes where the pass is at most twelve coordinates wide and a caller asks for it (the posterior sampler's gradient, the quadrature objective's gradient at its nodes): the fixed-width first-order carrier has a lane form and no wider one is instantiated |
| value | per subject: no caller takes it in lanes |

What the per-subject function computes instead, and why:

| A pass is the per-subject function's when | Because |
|---|---|
| the plan reads a series-backed covariate | its parameters change inside the stream, at times that differ by subject |
| the plan resolves doses at execution | what a dose becomes depends on the state it meets |
| the stream holds a reset or an analysis probe | neither is a column |
| a dose is of a route the plan does not declare, or of a kind the kernel has no place for | the per-subject loop reports the error |
| the lane meets records out of time order, or a constant rate stopped at more than is running | the per-subject loop reports the error; the lane's numbers are discarded and the subject is run again there |
| a subject's mammillary spectral decomposition fails | the per-subject loop reports it where it meets it |
| a Michaelis-Menten lane takes the logarithm of a value that is not positive | the per-subject loop reports it; the subject is run again there |
| seeding the subject fails, or the plan seeds a dose context | the per-subject pass reports the error, or resolves its doses with the context |
| the subject's plan stores a kernel seed another way than the first subject of its lane pass does: a categorical level or a mixture class binds an individual parameter to a literal in one plan and to a fixed effect in the other | the fourth-order carrier stores a literal another way than a seeded parameter, and a lane carrier has one shape for all its lanes |
| the plan has occasion-level or group-level random effects, residual effects bound above the subject, or lumped occasion effects | those passes run other loops |
| the plan reads a residual parameter structurally (a `sigma` leaf) | its conditional derivative takes its kernel pass on a shadow plan built for the call |
| a second-order pass is wider than nine coordinates | no fixed-width carrier is instantiated past nine; the fourth-order carrier has no such limit |
| a first-order pass is wider than twelve coordinates | no fixed-width first-order carrier is instantiated past twelve |
| the lane count is not 2, 4 or 8, no region over the population is open, or a full lane pass would leave a thread without a task | there are no columns to read, or a thread is worth more than a lane |
<!-- generated:lane-capabilities:end -->

Every row is a fall back to the code that ran before, so a result or an error cannot differ by
it. None is silent to a caller: the count of passes computed in lanes is returned.

Where each kernel on the lane loop is held to its scalar pass, bit for bit (the tables of this
section give each test's cases and controls):

| Kernel | Its step, lane against scalar | A record in one lane | Whole passes, 1 to 8 lanes | Batches across lane and thread counts | A closure in lanes |
|---|---|---|---|---|---|
| `one_compartment_linear` | `a_lane_that_has_not_moved_in_time_keeps_its_bits_while_another_steps` | `a_record_in_one_lane_leaves_the_other_lanes_bits` | `a_lane_pass_returns_the_scalar_passes_rows_for_every_subject` | `a_batch_returns_each_subjects_own_pass_whatever_the_lanes_and_threads` | `the_closure_is_the_same_bits_with_its_passes_in_lanes`, `the_quadrature_closure_is_the_same_bits_with_its_passes_in_lanes` |
| `mammillary_linear` | `each_lane_of_a_mammillary_step_is_its_own_scalar_step` | `a_mammillary_record_in_one_lane_leaves_the_other_lanes_bits` | `a_mammillary_lane_pass_returns_the_scalar_passes_rows_for_every_subject` | the same test | `the_closure_is_the_same_bits_with_its_passes_in_lanes` |
| `one_compartment_michaelis_menten`, `one_compartment_zero_order_elimination` | `each_lane_of_a_bolus_only_step_is_its_own_scalar_step` | `a_bolus_in_one_lane_leaves_the_other_lanes_bits` | `a_bolus_only_lane_pass_returns_the_scalar_passes_rows_for_every_subject` | the same test | none: no population of either is checked in |

The carriers under all of them are held to their scalar forms by
`lanes_match_the_scalar_carrier_bit_for_bit` and
`higher_order_lanes_match_the_scalar_carrier_bit_for_bit`, and the table above to the kernels by
`the_capability_table_is_what_the_kernels_execute`: a row has a lane form exactly when its
kernel is stepped, the dose records it lists are the ones its lane pass executes, and a fixture
of every kernel lands in the row for its kind.

| Property | Where it is tested | Control |
|---|---|---|
| A lane of every carrier operation holds the scalar carrier's bits, at widths 0 to 10 and 1, 2, 4 and 8 lanes, with signed zeros, infinities and NaNs among the entries | `mantra-model`: `lanes_match_the_scalar_carrier_bit_for_bit` | neighbouring lanes hold different operands; `a_lane_holding_its_neighbours_result_is_caught` shows a carrier with its lanes rotated by one fails the comparison |
| The same for the fourth-order carrier: every operation, at orders three and four, under the dense, Hessian, gradient and Hessian-vector gradings, including a dense constant on either side of a graded operand and a selection between a constant and a graded value | `mantra-model`: `higher_order_lanes_match_the_scalar_carrier_bit_for_bit` | neighbouring lanes hold different operands; `a_higher_order_lane_holding_its_neighbours_result_is_caught`; lanes of different shapes are refused (`lanes_of_different_shapes_are_refused`) |
| A lane is `+0.0` in every entry exactly when its scalar carrier is | `mantra-model`: `a_lane_is_positive_zero_exactly_when_its_scalar_carrier_is` | `-0.0`, a subnormal and a NaN in each entry in turn |
| A branch runs one arm when every lane agrees, on one lane always, and both only when lanes differ; each lane keeps its own | `mantra-model`: `a_branch_runs_the_arm_every_lane_takes_and_both_only_when_lanes_differ`, `a_branch_on_an_owned_value_gives_each_lane_its_own_arm` | the arms count their runs |
| The scalar step is the step it replaced | `mantra-engine`: `the_step_gives_the_bits_of_the_step_that_computed_every_term` (section 8), unchanged, and the invariance gate | as in section 8 |
| A lane that has not moved in time keeps the bits it holds while another lane steps | `mantra-engine`: `a_lane_that_has_not_moved_in_time_keeps_its_bits_while_another_steps` | the lane holds `-0.0` in every entry, shown to change under an added zero; a step that advanced it anyway fails this test and passed the whole-pass comparison below |
| A dose, an infusion start or an infusion stop in one lane leaves the other lane's three amounts at their bits | `mantra-engine`: `a_record_in_one_lane_leaves_the_other_lanes_bits` | as above, and the record is shown to change exactly one amount of its own lane; a masked dose implemented by adding zero fails this test and passed the whole-pass comparison |
| A lane pass returns every subject's rows as the per-subject pass does, at 1, 2, 4 and 8 lanes, for seven subjects of one record count and seven different record sequences: the second-order pass in both coordinates, and the fourth-order pass to fourth order (Hessian and dense gradings), to third order, and with a direction column | `mantra-engine`: `a_lane_pass_returns_the_scalar_passes_rows_for_every_subject` | the subjects are shown to hold more than two kinds of record at one step and to differ in whether they moved; a stream that is an error and one with a reset come back as the per-subject pass returns them, counted as not computed in lanes; a pass that assigned a record's effect to every lane fails |
| The population-level functions return each subject's own pass, second-order and fourth-order, at every lane count and thread count: eight subjects of one shape, 23 of several lengths, 60 each with its own covariate-bound plan, and a kernel without a lane form | `mantra-engine`: `a_batch_returns_each_subjects_own_pass_whatever_the_lanes_and_threads` | the count of passes in lanes is asserted for each (all, all, all, none), and zero for one lane, for a count not instantiated and outside a region |

### A second kernel: the mammillary step

`mammillary_linear` (two compartments and more, with or without depots) is the second kernel on
the loop. What it took, and what it shares with the first:

- **The step is written once.** `kernel_steps::mammillary::advance` is the step the scalar loop
  ran (`propagate_to` now calls it), over `JetAlgebra`. The two terms section 8 leaves out
  where a rate is known to be zero are left out per lane: a lane with no infusion running skips
  the infusion term while its neighbour computes it. The convolution of a mode with a depot
  chooses its near-cancellation form per lane as well.
- **The spectral decomposition is not in lanes.** The eigenvalues of a rate matrix are roots of
  its characteristic polynomial, found by formulas that branch on values (which cubic case,
  whether a quartic is biquadratic). Each subject's decomposition is formed by the scalar
  functions on the scalar carrier and gathered into lanes (`mammillary::lane_seed`), so a lane's
  modes are its subject's bits and only the step and the doses run in lanes. It is formed once
  per subject and pass, as before.
- **Which mammillary kernels.** Those whose doses are stepped through the state: a bolus or an
  infusion into central, depots taking instantaneous doses, depots taking constant-rate inputs,
  several depots sharing a dose by fraction, and route sets of those. A kernel with an
  absorption model (zero-order then first-order, parallel pathways) keeps a history of doses
  and adds each one's response at every read-out; that is a different loop and it has no lane
  form.
- **A constant-rate extravascular input is its own record kind.** The columns of section 9 held
  one kind for the start of any constant-rate input, and the kernel routes an intravenous one
  to central and an extravascular one to a depot. Which it is decides control flow, so the
  columns now say (`extravascular_infusion_start`, `extravascular_infusion_stop`). The
  one-compartment lane loop does not execute them, and its route table never admitted them.
- **One function builds the rows.** The mammillary loop built its prediction rows in five arms
  of its own, one per record state. It now builds them where the one-compartment loop and every
  lane pass do (`observation_class_prediction`), so a lane's rows are the scalar loop's by
  construction here too.
- **Shared with the first kernel**: the loop, the split of a group's seats between one lane pass
  and the per-subject pass (`lane_seats`), the read-out of rows, the population-level functions
  and the closure of a fit. Per kernel: its step, its doses, its seeds and what it can run.

| Property | Where it is tested | Control |
|---|---|---|
| The scalar mammillary step is the step it replaced | `mantra-engine`: `the_mammillary_step_gives_the_bits_of_the_step_that_computed_every_term` (section 8), unchanged, and the invariance gate | as in section 8 |
| Each lane of a step is the scalar step of its own numbers where the lanes take different arms: a term left out in one lane and computed in the other, the two forms of the convolution, an interval of zero | `mantra-engine`: `each_lane_of_a_mammillary_step_is_its_own_scalar_step` | a lane that has not moved holds `-0.0` in every amount, shown to change under an added zero; a step that leaves a term out of every lane when one lane can, and one that advances a still lane, both fail it |
| A dose of each of the six kinds in one lane leaves every amount of the other lane at its bits, and changes the amounts it enters and no other of its own | `mantra-engine`: `a_mammillary_record_in_one_lane_leaves_the_other_lanes_bits` | the other lane holds `-0.0` throughout; an unmasked dose fails it, and so does a constant-rate input sent to the depots an instantaneous dose enters |
| A lane pass returns every subject's rows as the per-subject pass does, at 1, 2, 4 and 8 lanes, second order in both coordinates and fourth order four ways: four compartments with an intravenous route and a depot (seven record sequences), two compartments with a depot taking a fraction of both kinds of dose (six), one compartment with two depots sharing a dose (four) | `mantra-engine`: `a_mammillary_lane_pass_returns_the_scalar_passes_rows_for_every_subject` | each case holds a stream that is an error in the scalar loop and one a lane cannot run, both returned as the scalar pass returns them; the subjects are shown to differ in record kind and in whether they move at some step; a dose or a stop that ignores its fraction, and a decomposition gathered transposed, fail it |
| The population-level functions return each subject's own pass for 16 subjects with two compartments and 16 with three | `mantra-engine`: `a_batch_returns_each_subjects_own_pass_whatever_the_lanes_and_threads` | the count in lanes is asserted: all, and for three compartments all of the fourth-order passes and none of the second-order ones, whose width has no fixed-width carrier |
| The closure of a two-compartment population is the same bits with its passes in lanes | `mantra-information`: `the_closure_is_the_same_bits_with_its_passes_in_lanes` | every pass is asserted to be in lanes, and none for the kernel with an absorption model |

Nine wrong versions of the lane code were each run against these tests and each failed at least
one; two of them (a constant-rate input sent to the wrong depots, a depot amount advanced in a
lane that had not moved) fail only the two-lane tests and pass the comparison of whole passes.

### Two more kernels: Michaelis-Menten and zero-order elimination

Both are one compartment dosed by bolus only, and they share one `LaneKernel`
(`kernel_steps::bolus_only`) that differs in how the amount is eliminated over an interval.

- **Each step is written once**, as the others are: `kernel_steps::michaelis_menten::advance`
  (the amount is `Km W0(z)`, with the Lambert function found by fifteen Halley iterations that
  every carrier differentiates through) and `kernel_steps::zero_order::advance` (the amount
  less what was eliminated, held at zero). The scalar loops call them.
- **A fixed number of iterations is what lets lanes share a loop.** The Lambert iteration never
  exited early, so that derivative entries converge with the value; lanes need nothing more.
- **Two operations joined the lane algebra.** A logarithm, which the scalar carriers refuse for
  a value that is not positive: `JetAlgebra::log` returns the lanes it is refused in, and each
  lane form mirrors its scalar carrier's arithmetic (the fixed-width carriers through one
  shared function, the fourth-order carrier through the outer derivatives its scalar form
  uses). And a maximum (`lanes::max`): the operand with the greater value, their mean at a tie.
  The error a refused logarithm reports has one constructor now, where nine sites built it.
- **A refused logarithm is a fault of its own lane only.** A lane that keeps its amount (it has
  not moved, or nothing has been dosed) takes no logarithm in the scalar step, so what a
  neighbour's arm computes for it is not held against it. A lane that is refused where the
  scalar step is refused is run again through the per-subject pass, which reports the error.
- **The amount of zero.** Before the first dose the amount is zero and the scalar step keeps
  it, unless the plan's baseline is a parameter: then the zero carries a derivative, the step
  is taken, and `z` is formed without a logarithm. Lanes take either arm per lane; whether a
  baseline is a parameter is the plan's, the same in every lane.
- **The rows** of both scalar loops are built by `observation_class_prediction` too, in place
  of five arms each.

| Property | Where it is tested | Control |
|---|---|---|
| A lane of the logarithm is the scalar carrier's logarithm where the scalar carrier takes one, and is named where it refuses, for every fixed width and for the fourth-order carrier under every grading; a lane of the maximum is the scalar carrier's maximum, at a tie as well | `mantra-model`: `lanes_match_the_scalar_carrier_bit_for_bit`, `higher_order_lanes_match_the_scalar_carrier_bit_for_bit` | operands on both sides of zero; a mask that refuses only negative values, and a maximum that returns one operand at a tie, each fail |
| Each lane of a Michaelis-Menten step is the scalar step of its own numbers where the lanes take different arms: an amount beside a zero that carries sensitivity, beside one that carries none, beside a negative one, beside a lane that has not moved; a `Km` that is not positive is refused in its own lane, and in no lane that takes no logarithm of it. The same for zero-order elimination: an amount that lasts beside one that runs out, and one that runs out exactly | `mantra-engine`: `each_lane_of_a_bolus_only_step_is_its_own_scalar_step` | a kept lane holds `-0.0`; a step that advances kept lanes, one that counts the refusals of lanes on the other arm, and one that counts those of kept lanes, each fail |
| A bolus in one lane leaves the other lane's amount at its bits, for both eliminations | `mantra-engine`: `a_bolus_in_one_lane_leaves_the_other_lanes_bits` | the other lane holds `-0.0`; an unmasked dose fails |
| A lane pass returns every subject's rows as the per-subject pass does, at 1, 2, 4 and 8 lanes, second order in both coordinates and fourth order four ways: Michaelis-Menten elimination, the same from a baseline that is a parameter and exactly zero, and zero-order elimination, each over six record sequences (read-outs before any dose, a dose at a read-out, a small dose run out over a long gap and dosed again) | `mantra-engine`: `a_bolus_only_lane_pass_returns_the_scalar_passes_rows_for_every_subject` | each case holds a stream that is an error in the scalar loop (an infusion, which these kernels have no route for) and one a lane cannot run; a seed that drops the baseline's sensitivity fails |
| The population-level functions return each subject's own pass for twelve subjects of each kernel | `mantra-engine`: `a_batch_returns_each_subjects_own_pass_whatever_the_lanes_and_threads` | every pass is asserted to be in lanes |

Nine wrong versions were run against these tests. Eight failed. The ninth removed the
truncation of a third-order pass's rows to third order, which the scalar passes of these two
kernels apply and which changes nothing: a pass seeded at third order has no fourth-order
entries to drop. The lane pass applies it because the scalar pass does.

Neither kernel has a population among the fixtures (each has one subject), so the table below
times each on its fixture's subject at sixteen dose levels, and there is no fit of either in
the fit table.

### What a lane pass costs

<!-- generated:lane-pass:begin -->
The joint second-order pass and the joint fourth-order pass of every subject at fixed random effects, one thread: through the per-subject function, and with every subject in a lane pass at each lane count (a pass with no lane carrier at its width is timed as what asking costs, and left out of the figure). Each time is the median of its rounds (15 for the second-order pass; 7 for the fourth-order pass), the lane counts alternating within a round (raw samples in the report); a time covers seeding every subject, the pass and reading its rows out. The last column is checked for every number of every row of every subject at every lane count.

| Population | Pass | Width | Per subject (ms) | 2 lanes (ms) | Against per subject | 4 lanes (ms) | Against per subject | 8 lanes (ms) | Against per subject | Passes in lanes | Result |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 300 subjects, 56,401 records, no covariate | second order | 6 | 14.877 | 12.733 | 1.17x | 13.496 | 1.10x | 13.791 | 1.08x | all | identical bits |
| 300 subjects, 56,401 records, no covariate | fourth order, Hessian grading | 6 | 403.196 | 226.117 | 1.78x | 168.115 | 2.40x | 153.419 | 2.63x | all | identical bits |
| 60 subjects, a covariate per subject | second order | 4 | 0.221 | 0.235 | 0.94x | 0.234 | 0.94x | 0.231 | 0.96x | all | identical bits |
| 60 subjects, a covariate per subject | fourth order, Hessian grading | 4 | 0.686 | 0.622 | 1.10x | 0.524 | 1.31x | 0.486 | 1.41x | all | identical bits |
| 8 subjects of one shape | second order | 6 | 0.047 | 0.050 | 0.93x | 0.054 | 0.87x | 0.051 | 0.91x | all | identical bits |
| 8 subjects of one shape | fourth order, Hessian grading | 6 | 0.583 | 0.384 | 1.52x | 0.308 | 1.89x | 0.264 | 2.20x | all | identical bits |
| 16 subjects, two compartments and a depot | second order | 8 | 0.531 | 0.535 | 0.99x | 0.588 | 0.90x | 0.657 | 0.81x | all | identical bits |
| 16 subjects, two compartments and a depot | fourth order, Hessian grading | 8 | 28.697 | 17.033 | 1.68x | 11.972 | 2.40x | 9.553 | 3.00x | all | identical bits |
| 16 subjects, three compartments and a depot | second order | 11 | 2.640 | 2.694 | 0.98x | 2.700 | 0.98x | 2.694 | 0.98x | none: no lane carrier at this width | identical bits |
| 16 subjects, three compartments and a depot | fourth order, Hessian grading | 11 | 162.332 | 107.757 | 1.51x | 83.529 | 1.94x | 72.718 | 2.23x | all | identical bits |
| 16 subjects, Michaelis-Menten elimination (one subject at 16 dose levels) | second order | 4 | 0.249 | 0.220 | 1.13x | 0.207 | 1.20x | 0.228 | 1.09x | all | identical bits |
| 16 subjects, Michaelis-Menten elimination (one subject at 16 dose levels) | fourth order, Hessian grading | 4 | 4.767 | 2.622 | 1.82x | 1.885 | 2.53x | 1.382 | 3.45x | all | identical bits |
| 16 subjects, zero-order elimination (one subject at 16 dose levels) | second order | 3 | 0.035 | 0.040 | 0.87x | 0.038 | 0.92x | 0.038 | 0.90x | all | identical bits |
| 16 subjects, zero-order elimination (one subject at 16 dose levels) | fourth order, Hessian grading | 3 | 0.108 | 0.099 | 1.09x | 0.083 | 1.30x | 0.075 | 1.44x | all | identical bits |
| 16 subjects, a matrix exponential of two compartments (one subject at 16 dose levels) | second order | 5 | 0.301 | 0.360 | 0.84x | 0.421 | 0.71x | 0.538 | 0.56x | all | identical bits |
| 16 subjects, a matrix exponential of two compartments (one subject at 16 dose levels) | fourth order, Hessian grading | 5 | 6.898 | 4.166 | 1.66x | 3.034 | 2.27x | 2.416 | 2.86x | all | identical bits |
| 12 subjects, a matrix exponential of seven compartments, two endpoints | second order | 13 | 93.324 | 93.316 | 1.00x | 93.300 | 1.00x | 93.444 | 1.00x | none: no lane carrier at this width | identical bits |
| 12 subjects, a matrix exponential of seven compartments, two endpoints | fourth order, Hessian grading | 13 | 942.688 | 600.199 | 1.57x | 488.374 | 1.93x | 586.286 | 1.61x | all | identical bits |
<!-- generated:lane-pass:end -->

![The joint second-order and fourth-order passes in lanes against the per-subject pass](assets/execution_lane_pass.svg)

How to read it:

<!-- r-lane-pass:start -->
- **Every number is the per-subject pass's number**, at every lane count, for both passes and every
  kernel.
- **The fourth-order pass is where lanes pay.** On the 300-subject study it runs 1.78x faster at two
  lanes, 2.40x at four and 2.63x at eight, on one thread; the eight subjects of one shape reach
  1.52x to 2.20x. This pass takes 403 ms for the study here, and a closure of that study, which
  takes this pass once per subject, takes longer on one thread
  ([`validation/parallel/README.md`](../parallel/README.md)), so it is the one a fit can gain from.
- **The mammillary kernel gains as much.** Its fourth-order pass is 1.68x, 2.40x and 3.00x with two
  compartments and 1.51x, 1.94x and 2.23x with three, the decomposition of each subject formed
  outside the lanes in both. Sixteen subjects are two lane passes at eight lanes.
- **Michaelis-Menten elimination gains the most**: 1.82x, 2.53x and 3.45x. Its step is fifteen
  iterations of carrier arithmetic and nothing else, which is the part lanes share. Zero-order
  elimination, whose step is a subtraction and a comparison, gains 1.09x to 1.44x on a pass of seven
  microseconds a subject.
- **Those two rows are one subject at sixteen dose levels**, and the copies' doses differ: the code
  that scales a copy's dose reads the unified dose records a loaded document holds. With sixteen
  dose levels the zero-order lanes reach zero at different steps and both arms of the step run. (The
  numbers measured on sixteen identical copies are in the History section.)
- **The second-order pass barely moves**: 1.17x at two lanes on the large study, 1.10x and 1.08x
  beyond, 1.09x to 1.20x under Michaelis-Menten elimination, and 0.81x to 0.99x on the other small
  populations of the kernels of this section, where a pass is a few microseconds per subject and
  seeding and reading out are most of the time measured. The lowest of those, 0.81x, is the
  two-compartment pass at eight lanes, which gathers a decomposition of every subject into lanes for
  a pass of 33 microseconds a subject. The matrix exponential's second-order pass is slower in lanes
  at every lane count, and no closure takes it (section 11).
- **A pass with no lane carrier costs up to 2% to be asked.** The three-compartment second-order
  pass is eleven coordinates wide and the seven-compartment one thirteen, past the widest
  fixed-width carrier, so every subject takes the per-subject pass whatever lanes are asked for:
  0.98x and 1.00x.
- **A covariate-bound population gains less** (1.10x to 1.41x at fourth order): its width is four,
  its subjects have few records, and each subject is seeded from its own plan outside the lanes.
- **Why lanes are faster on a machine whose vector unit holds two doubles has not been examined.**
  The arithmetic is the scalar arithmetic per lane, with no fused or reordered operation. An
  inference, not a measurement: the fourth-order carrier's cost is largely walking index plans and
  allocating its tensors, which a lane carrier does once for all its lanes, and that would also
  explain why the gain keeps growing past two lanes.
- **These are times of the pass alone.** What they do to a fit is the next table.
<!-- r-lane-pass:end -->

### A fit with its passes in lanes

The Laplace closure, which a default fit takes its gradient and Hessian from, spends its time in
one fourth-order pass per subject, taken at that subject's conditional mode. To take those passes
in lanes it has to find every subject's mode before any pass is taken, so the closure of a
subject is now written as three parts:

1. **up to the mode** (`laplace_at_mode`): bind the subject's covariates, search its mode, form
   the conditional blocks there;
2. **the joint derivative** of the conditional objective at that mode, which is the kernel pass
   and the likelihood composed on it record by record;
3. **the assembly** (`laplace_closure_at_mode`) of the closure from the two.

`subject_axis::map_subjects_around_joint_passes` runs a task written that way, and how is the
runtime policy's:

- **No lanes asked for** (the default): each subject runs its three parts in turn as one task,
  which is the closure that ran before, part by part.
- **Lanes asked for** (`RuntimePolicy.lanes`, `mantra fit --lanes N`): every subject runs part
  1; `lane_passes::conditional_nll_joint_derivatives` takes every subject's part 2, the kernel
  passes of subjects with one record count in lanes; and each subject's part 3 runs in the task
  that computed its derivative, as soon as it has it.
- **Threads come before lanes.** A lane pass is one task, so on a population small against the
  thread count the lanes asked for would take work off threads that then have none. A batch
  therefore carries the most lanes, up to the count asked for, that still leaves every thread a
  task (`lane_passes::width_that_leaves_no_thread_idle`), and takes a pass per subject where no
  lane count does. Like every other choice here it changes no result, and the count of passes in
  lanes says what it came to.
- **Lanes asked for where no pass would be in them**: each subject runs its three parts in turn
  as one task, as with no request. Whether any pass would be in lanes is decided before any
  subject's part 1, on what a subject's binding and mode do not change: the kernel, the
  subject's stream, the guards of the per-subject function and the thread rule
  (`lane_passes::conditional_passes_would_share_lanes`). So a request costs nothing where it
  reaches nothing, and the fit still records how many passes it offered.

Each part computes what it computes either way, so the closure is the same bits. Three things
that could have differed, and why they do not:

- **A failure is the same failure.** A subject fails with the error of the first of its own
  parts to fail, and without capture a call aborts with the error of the first failing subject
  in population order, whichever part failed and however the work was ordered. With lanes that
  costs the work of the subjects after it, which a per-subject run does not always do.
- **The derivative is composed by one source.** The per-subject function is now a check, a
  kernel pass and a composition (`ConditionalJoint`), and the lane path uses the check and the
  composition around its own pass.
- **Memory does not grow with the population's fourth-order derivatives.** A fourth-order
  derivative is the large object here. Part 3 reduces each to its subject's closure inside the
  task that computed it, so no more of them are alive at once than tasks running times the lane
  count. What is held for every subject at once is what part 1 leaves: a mode, a bound plan
  (which shares the compiled plan, section 7) and the conditional blocks.

**A request is a runtime policy and is never silent.** `lanes` sits beside the thread count: it
is not part of a model, it is omitted from a serialized policy that asks for none, and it
changes no result. A count with no lane pass (anything but 1, 2, 4 or 8) is an error at the
start of a fit, whether or not that fit has a pass to offer. A fit that asked for lanes writes a
`lanes` entry in its result with the count it asked for, the kernel passes its iterations
offered to lane passes and how many a lane pass computed; each iteration's `evaluations` carries
its own two counts. A fit that asked for none writes neither, so its result is byte for byte
what it was.

**The adaptive Gauss-Hermite closure is arranged the same way.** Its subject is the same three
parts with another last one: up to the mode (`agq_at_mode`), the joint derivative there (third
order for a gradient, fourth for the observed Hessian), and the grid's nodes around the mode
with the assembly (`agq_closure_at_mode`). The arrangement around a batch is one function for
both closures (`subject_axis::joint_passes_in_lanes`), which returns each subject's result in
an order the caller gives: this closure reduces its subjects in the order of their ids and
applies a failure policy of its own.

**The nodes of one subject are lanes too.** A lane need not be a subject: the observed Hessian
takes a second-order pass at every node of a subject's grid, and those passes differ only in
the random effects they are taken at. With lanes asked for they are taken a group of
consecutive nodes at a time, the group's nodes in the lanes of one pass
(`lane_passes::conditional_nll_joint_gradient_hessians_at`): the subject's records are the
same in every lane and each lane has its own parameters. It is the lane passes of the tables
above, called from inside the subject's task, so nothing is dispatched and the thread rule
does not apply; the nodes are folded in their fixed order as before, and no more than a
group's blocks are held at once. The second-order derivative is a check, a kernel pass and a
composition (`SecondOrderJoint`), as the fourth-order one is, so a node's derivative is
composed by the source the per-node function composes with. A gradient's node passes are first
order and are per node as before, and so is the centre of an odd grid, whose blocks are the
mode's.

**The classes of a mixture are lanes of one subject as well.** A population mixture's closure
takes, for every subject, the Laplace closure of each class: the class's plan, its mode, one
joint pass there, its assembly. With lanes asked for a subject's classes are taken around one
lane pass inside the subject's task (`lane_passes::conditional_nll_joint_derivatives_at`):
every class's mode first, then the fourth-order passes of the classes together, each class
under its own plan at its own mode, then each class's assembly. A failure is the first failing
class's, at its own first failing part, as it is in turn. The quadrature closure of a mixture
keeps its classes in turn; inside each class its nodes are in lanes as above.

The table of what the per-subject function computes instead has one row from this closure: a
plan that reads a residual parameter structurally (a `sigma` leaf, issue #97) takes its kernel
pass on a shadow plan built for that call, and stays per subject.

| Property | Where it is tested | Control |
|---|---|---|
| The batched derivative is each subject's own, to fourth order and to third, at every lane and thread count, handed on with the index of its own pass | `mantra-engine`: `a_batch_returns_each_subjects_own_pass_whatever_the_lanes_and_threads` | the four populations of the pass test, with the count of passes in lanes asserted; the subjects' derivatives are shown to differ |
| A task in three parts gives each subject what the parts give it in turn, with or without lanes, and fails as one task: an earlier subject failing in its last part is the call's error over a later one failing in its first | `mantra-information`: `a_task_in_three_parts_is_one_task_with_or_without_lanes` | no two subjects share a value; a version that handed a subject its neighbour's held state, one that aborted on the first failure of part 1, and one that composed a seat from its neighbour's rows each fail it |
| The population closure is the same bits at 1, 2, 4 and 8 lanes and 1 and 4 threads: eight subjects, 60 with a covariate each, a kernel with no lane form, a plan with an `omega` read (folded after the pass), a plan with a `sigma` read (per subject), to fourth order and to third | `mantra-information`: `the_closure_is_the_same_bits_with_its_passes_in_lanes` | the passes offered and taken in lanes are asserted for each (all, all, none, all, none), so a comparison of the per-subject path with itself would fail; the same three wrong versions fail it |
| A subject that cannot be evaluated fails the closure the same way with lanes, aborting or captured, and so does a population in which every subject fails | `mantra-information`: `a_failing_subject_fails_the_same_way_with_lanes` | the failing subject is shown not to be offered to lanes |
| A lane pass carries the most lanes that leave every thread a task: the count for thirteen cases of lanes asked, passes sharing a record count, passes on their own and threads; and eight subjects of one record count asked for eight lanes are one lane pass on one thread, four of two lanes on four and a pass each on eight, with the same rows each time | `mantra-engine`: `a_lane_pass_carries_no_more_lanes_than_leave_every_thread_a_task` | with the rule removed the test fails, and so does the failing-subject test above, which expects two passes offered on four threads to be taken one each |
| A lane request arranges the parts around a batch only where a pass would be in lanes: on one thread the order the parts ran in is every first part then every last for a one-compartment population, and each subject's parts in turn for a plan whose pass has no lane form and for either with no lanes asked; eight subjects on eight threads run in turn under a request for eight lanes | `mantra-information`: `a_lane_request_that_reaches_no_pass_runs_each_subject_in_turn` | the test failed as first written, against a decision that sent a population with nothing to share around a batch; with the decision always refusing, this test and the three count tests fail |
| One subject at seven random effects, as the points of a grid: each point's second-order derivative is the per-subject function's, with the points in the lanes of one pass, under the one-compartment kernel, a covariate-bound plan and the two-compartment kernel | `mantra-engine`: `one_subject_at_several_points_or_under_several_plans_shares_a_lane_pass` | the count of points a lane pass computed is asserted (six of seven at two lanes, all seven at four and at eight, none for the three-compartment pass, which has no lane carrier, and none with no columns, one lane or one point); a point composed at its group's first point fails |
| One subject under five plans that differ in their covariates and their residual parameters, each at its own random effects, as the classes of a mixture are: each derivative, to fourth order and to third, is the per-subject function's | the same test | four of five in lanes at two lanes and at four, five at eight; a seat composed under its group's first plan fails, which it did not while the plans shared their residual parameters |
| A mixture's closure is the same bits with every subject's two classes in one lane pass, at 2, 4 and 8 lanes and 1 and 4 threads, with fixed and with fitted class weights (twelve subjects) | `mantra-information`: `the_mixture_closure_is_the_same_bits_with_its_classes_in_lanes` | every class pass is asserted to be in lanes; the classes given each other's derivatives fail |
| The adaptive Gauss-Hermite closure, gradient and observed Hessian, is the same bits at 2 and 8 lanes and 1 and 4 threads: eight subjects, the same eight held in reverse order, 60 with a covariate each, a plan with an `omega` read, and a population with a subject that cannot be evaluated, aborting and captured | `mantra-information`: `the_quadrature_closure_is_the_same_bits_with_its_passes_in_lanes` | the passes offered and taken in lanes are asserted, mode passes and node passes (26 of a subject's 27 nodes offered, 24 taken at two lanes: the node beside the centre and the last one are groups of one); the population held in reverse must give the closure of the one held in order, and a version that gave each id the result at its position in the population fails there; a group's nodes given each other's blocks, and blocks assembled at the group's first node, fail |
| A fit with lanes is the fit without, in everything it writes but its record of lane use, under the exact and the adaptive curvature; a fit that takes no closure reports that it offered no pass; a fit that asks for none writes nothing about lanes | `mantra-fit`: `a_fit_with_lanes_is_the_fit_without_and_reports_its_lane_use` | the record is asserted (every closure offers every subject, all in lanes); a count of 3 is refused by both optimizers |

<!-- generated:lane-fits:begin -->
`mantra fit` of a dirty working tree on `f1f36e2452`, 14 logical cores: the fit with no lanes asked for and with `--lanes` 2, 4 and 8, interleaved within a repetition, each cell the median wall time of the release CLI (raw samples in the report). `Passes in lanes` is the fit's own record: the per-subject kernel passes its iterations offered to lane passes and how many a lane pass computed (one number where it is the same at every lane count, else one per lane count). `Output` compares everything the fit writes except that record.

| Fit | Bound per subject | Threads | Passes in lanes | No lanes (s) | 2 lanes (s) | Against no lanes | 4 lanes (s) | Against no lanes | 8 lanes (s) | Against no lanes | Output |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| fit, numeric covariate, 60 subjects | numeric covariate values | 1 | 720 of 720 | 0.092 | 0.088 | 1.05x | 0.085 | 1.08x | 0.084 | 1.09x | identical |
| fit, numeric covariate, 60 subjects | numeric covariate values | 8 | 720 of 720 | 0.044 | 0.047 | 0.94x | 0.045 | 0.97x | 0.046 | 0.96x | identical |
| fit, categorical covariate, 60 subjects | a categorical level, by rewriting the expressions that read it | 1 | 840 of 840 | 0.105 | 0.100 | 1.05x | 0.096 | 1.09x | 0.098 | 1.07x | identical |
| fit, categorical covariate, 60 subjects | a categorical level, by rewriting the expressions that read it | 8 | 840 of 840 | 0.049 | 0.051 | 0.95x | 0.050 | 0.97x | 0.051 | 0.96x | identical |
| fit, marker covariate | whether a marker series has occurred | 1 | 0 of 1,440 | 0.250 | 0.252 | 0.99x | 0.248 | 1.01x | 0.249 | 1.01x | identical |
| fit, marker covariate | whether a marker series has occurred | 8 | 0 of 1,440 | 0.091 | 0.091 | 1.00x | 0.091 | 1.00x | 0.092 | 0.99x | identical |
| fit, series-backed categorical covariate | a categorical level that changes in time | 1 | 0 of 900 | 0.246 | 0.246 | 1.00x | 0.245 | 1.00x | 0.248 | 0.99x | identical |
| fit, series-backed categorical covariate | a categorical level that changes in time | 8 | 0 of 900 | 0.080 | 0.081 | 0.99x | 0.079 | 1.01x | 0.080 | 1.00x | identical |
| fit, no covariate, 8 subjects | nothing | 1 | 64 of 64 | 0.044 | 0.042 | 1.06x | 0.040 | 1.10x | 0.040 | 1.10x | identical |
| fit, no covariate, 8 subjects | nothing | 8 | 0 of 64 | 0.026 | 0.027 | 0.98x | 0.026 | 0.99x | 0.026 | 1.00x | identical |
| fit, no covariate, 48 subjects | nothing | 1 | 336 of 336 | 0.116 | 0.107 | 1.09x | 0.103 | 1.13x | 0.101 | 1.15x | identical |
| fit, no covariate, 48 subjects | nothing | 8 | 336 of 336 | 0.041 | 0.043 | 0.97x | 0.044 | 0.94x | 0.044 | 0.94x | identical |
| fit, two compartments, 16 subjects | nothing | 1 | 128 of 128 | 0.413 | 0.305 | 1.35x | 0.256 | 1.61x | 0.232 | 1.78x | identical |
| fit, two compartments, 16 subjects | nothing | 8 | 128 of 128 | 0.113 | 0.096 | 1.18x | 0.095 | 1.19x | 0.096 | 1.18x | identical |
| fit, three compartments, 16 subjects | nothing | 1 | 144 of 144 | 1.982 | 1.434 | 1.38x | 1.185 | 1.67x | 1.068 | 1.86x | identical |
| fit, three compartments, 16 subjects | nothing | 8 | 144 of 144 | 0.331 | 0.254 | 1.30x | 0.253 | 1.31x | 0.255 | 1.30x | identical |
| fit, no covariate, 300 subjects | nothing | 1 | 3,000 of 3,000 | 6.251 | 4.438 | 1.41x | 3.857 | 1.62x | 3.696 | 1.69x | identical |
| fit, no covariate, 300 subjects | nothing | 8 | 3,000 of 3,000 | 1.060 | 0.840 | 1.26x | 0.715 | 1.48x | 0.697 | 1.52x | identical |
| fit, pooled design, 300 subjects | nothing | 1 | 1,200 of 1,200 | 2.699 | 1.974 | 1.37x | 1.754 | 1.54x | 1.679 | 1.61x | identical |
| fit, pooled design, 300 subjects | nothing | 8 | 1,200 of 1,200 | 0.515 | 0.427 | 1.21x | 0.375 | 1.37x | 0.366 | 1.41x | identical |
| fit, pooled design, 1,000 subjects | nothing | 1 | 4,000 of 4,000 | 8.907 | 6.497 | 1.37x | 5.758 | 1.55x | 5.490 | 1.62x | identical |
| fit, pooled design, 1,000 subjects | nothing | 8 | 4,000 of 4,000 | 1.659 | 1.376 | 1.21x | 1.196 | 1.39x | 1.155 | 1.44x | identical |
| fit by adaptive quadrature (3 nodes), no covariate, 300 subjects | nothing | 1 | 30,000 / 32,400 / 32,400 of 32,400 | 5.002 | 4.021 | 1.24x | 3.907 | 1.28x | 3.787 | 1.32x | identical |
| fit by adaptive quadrature (3 nodes), no covariate, 300 subjects | nothing | 8 | 30,000 / 32,400 / 32,400 of 32,400 | 0.808 | 0.689 | 1.17x | 0.667 | 1.21x | 0.669 | 1.21x | identical |
| fit by adaptive quadrature (2 nodes), two compartments, 16 subjects | nothing | 1 | 576 of 576 | 0.231 | 0.177 | 1.31x | 0.154 | 1.50x | 0.144 | 1.60x | identical |
| fit by adaptive quadrature (2 nodes), two compartments, 16 subjects | nothing | 8 | 576 of 576 | 0.059 | 0.051 | 1.15x | 0.050 | 1.17x | 0.051 | 1.16x | identical |
| fit, matrix exponential, seven compartments, two endpoints, 12 subjects | nothing | 1 | 24 of 24 | 3.456 | 2.733 | 1.26x | 2.520 | 1.37x | 2.729 | 1.27x | identical |
| fit, matrix exponential, seven compartments, two endpoints, 12 subjects | nothing | 8 | 0 of 24 | 0.883 | 0.889 | 0.99x | 0.861 | 1.03x | 0.886 | 1.00x | identical |
| fit, matrix exponential, two endpoints, 24 subjects | nothing | 1 | 96 of 96 | 0.159 | 0.143 | 1.11x | 0.134 | 1.19x | 0.132 | 1.20x | identical |
| fit, matrix exponential, two endpoints, 24 subjects | nothing | 8 | 96 of 96 | 0.052 | 0.053 | 0.98x | 0.053 | 0.99x | 0.052 | 1.00x | identical |
| fit by adaptive quadrature (3 nodes), matrix exponential, two endpoints, 24 subjects | nothing | 1 | 96 of 864 | 0.227 | 0.211 | 1.08x | 0.201 | 1.13x | 0.200 | 1.14x | identical |
| fit by adaptive quadrature (3 nodes), matrix exponential, two endpoints, 24 subjects | nothing | 8 | 96 of 864 | 0.063 | 0.065 | 0.96x | 0.065 | 0.96x | 0.065 | 0.97x | identical |
| fit, matrix exponential, two endpoints, 96 subjects | nothing | 1 | 384 of 384 | 0.606 | 0.540 | 1.12x | 0.506 | 1.20x | 0.494 | 1.23x | identical |
| fit, matrix exponential, two endpoints, 96 subjects | nothing | 8 | 384 of 384 | 0.132 | 0.135 | 0.98x | 0.131 | 1.01x | 0.125 | 1.05x | identical |
| fit by adaptive quadrature (3 nodes), matrix exponential, two endpoints, 96 subjects | nothing | 1 | 384 of 3,456 | 0.872 | 0.803 | 1.09x | 0.773 | 1.13x | 0.756 | 1.15x | identical |
| fit by adaptive quadrature (3 nodes), matrix exponential, two endpoints, 96 subjects | nothing | 8 | 384 of 3,456 | 0.174 | 0.176 | 0.99x | 0.173 | 1.00x | 0.175 | 0.99x | identical |
| fit, two-class mixture, 80 subjects (two subjects at 40 dose levels) | nothing | 1 | 16,320 of 16,320 | 9.300 | 8.552 | 1.09x | 8.577 | 1.08x | 8.589 | 1.08x | identical |
| fit, two-class mixture, 80 subjects (two subjects at 40 dose levels) | nothing | 8 | 16,320 of 16,320 | 1.414 | 1.328 | 1.06x | 1.334 | 1.06x | 1.333 | 1.06x | identical |
<!-- generated:lane-fits:end -->

![Fits with their kernel passes in lanes against the same fits without](assets/execution_lane_fits.svg)

<!-- generated:lane-fits-bar:begin -->
The bar set at gate G0 for making a lane kernel the default is 1.25x at one thread on two workloads with none below 0.95x. Every fit above:

| Lanes | Fits at one thread | At or above 1.25x | Lowest at one thread | Highest at one thread | Lowest at any thread count | Rows below 0.95x |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 19 | 7 | 0.99x | 1.41x | 0.94x | 2 |
| 4 | 19 | 8 | 1.00x | 1.67x | 0.94x | 1 |
| 8 | 19 | 8 | 0.99x | 1.86x | 0.94x | 1 |

The 32 rows whose passes a lane pass computed:

| Lanes | Fits at one thread | At or above 1.25x | Lowest at one thread | Highest at one thread | Lowest at any thread count | Rows below 0.95x |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 17 | 7 | 1.05x | 1.41x | 0.94x | 2 |
| 4 | 17 | 8 | 1.08x | 1.67x | 0.94x | 1 |
| 8 | 17 | 8 | 1.07x | 1.86x | 0.94x | 1 |
<!-- generated:lane-fits-bar:end -->

<!-- generated:lane-fits-sweep:begin -->
The same measurement over populations cut or copied to size: the first subjects of the 300-subject study, and the 48-subject and 60-subject covariate populations copied end to end with each copy's subjects named apart. Cells are wall time without lanes over wall time with; every output is identical to the fit without lanes.

| Population | Subjects | Records per subject | Threads | Passes in lanes | No lanes (s) | 2 lanes | 4 lanes | 8 lanes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| the 300-subject study, first subjects | 25 | 200 | 1 | 100 of 100 | 0.280 | 1.29x | 1.40x | 1.41x |
| the 300-subject study, first subjects | 25 | 200 | 8 | 100 of 100 | 0.075 | 1.13x | 1.15x | 1.14x |
| the 300-subject study, first subjects | 25 | 200 | 14 | 0 of 100 | 0.073 | 0.99x | 0.99x | 1.03x |
| the 300-subject study, first subjects | 50 | 200 | 1 | 200 of 200 | 0.552 | 1.32x | 1.45x | 1.48x |
| the 300-subject study, first subjects | 50 | 200 | 8 | 200 of 200 | 0.123 | 1.14x | 1.24x | 1.24x |
| the 300-subject study, first subjects | 50 | 200 | 14 | 200 of 200 | 0.109 | 1.09x | 1.09x | 1.10x |
| the 300-subject study, first subjects | 100 | 194 | 1 | 400 of 400 | 1.005 | 1.34x | 1.48x | 1.52x |
| the 300-subject study, first subjects | 100 | 194 | 8 | 400 of 400 | 0.204 | 1.17x | 1.28x | 1.24x |
| the 300-subject study, first subjects | 100 | 194 | 14 | 400 of 400 | 0.176 | 1.13x | 1.20x | 1.20x |
| the 300-subject study, first subjects | 200 | 190 | 1 | 800 of 800 | 1.868 | 1.36x | 1.52x | 1.58x |
| the 300-subject study, first subjects | 200 | 190 | 8 | 800 of 800 | 0.356 | 1.18x | 1.33x | 1.34x |
| the 300-subject study, first subjects | 200 | 190 | 14 | 800 of 800 | 0.308 | 1.22x | 1.32x | 1.32x |
| the 300-subject study, first subjects | 300 | 188 | 1 | 1,200 of 1,200 | 2.692 | 1.37x | 1.54x | 1.60x |
| the 300-subject study, first subjects | 300 | 188 | 8 | 1,200 of 1,200 | 0.512 | 1.22x | 1.38x | 1.40x |
| the 300-subject study, first subjects | 300 | 188 | 14 | 1,200 of 1,200 | 0.419 | 1.19x | 1.29x | 1.32x |
| the 48-subject population, copies | 48 | 14 | 1 | 336 of 336 | 0.119 | 1.09x | 1.14x | 1.16x |
| the 48-subject population, copies | 48 | 14 | 8 | 336 of 336 | 0.042 | 0.93x | 0.93x | 0.93x |
| the 48-subject population, copies | 48 | 14 | 14 | 336 of 336 | 0.051 | 0.95x | 0.93x | 0.95x |
| the 48-subject population, copies | 96 | 14 | 1 | 672 of 672 | 0.228 | 1.09x | 1.15x | 1.17x |
| the 48-subject population, copies | 96 | 14 | 8 | 672 of 672 | 0.062 | 0.99x | 1.02x | 0.97x |
| the 48-subject population, copies | 96 | 14 | 14 | 672 of 672 | 0.064 | 0.95x | 0.92x | 0.95x |
| the 48-subject population, copies | 192 | 14 | 1 | 1,344 of 1,344 | 0.441 | 1.11x | 1.15x | 1.18x |
| the 48-subject population, copies | 192 | 14 | 8 | 1,344 of 1,344 | 0.100 | 1.00x | 1.02x | 1.04x |
| the 48-subject population, copies | 192 | 14 | 14 | 1,344 of 1,344 | 0.096 | 0.97x | 0.99x | 0.96x |
| the 48-subject population, copies | 384 | 14 | 1 | 2,688 of 2,688 | 0.875 | 1.09x | 1.14x | 1.16x |
| the 48-subject population, copies | 384 | 14 | 8 | 2,688 of 2,688 | 0.186 | 1.02x | 1.05x | 1.06x |
| the 48-subject population, copies | 384 | 14 | 14 | 2,688 of 2,688 | 0.173 | 1.03x | 1.03x | 1.02x |
| the 48-subject population, copies | 576 | 14 | 1 | 4,032 of 4,032 | 1.312 | 1.10x | 1.15x | 1.18x |
| the 48-subject population, copies | 576 | 14 | 8 | 4,032 of 4,032 | 0.267 | 1.02x | 1.05x | 1.07x |
| the 48-subject population, copies | 576 | 14 | 14 | 4,032 of 4,032 | 0.239 | 1.00x | 1.04x | 1.06x |
| the 60-subject covariate population, copies | 60 | 10 | 1 | 420 of 420 | 0.061 | 1.04x | 1.06x | 1.08x |
| the 60-subject covariate population, copies | 60 | 10 | 8 | 420 of 420 | 0.033 | 0.95x | 0.97x | 0.96x |
| the 60-subject covariate population, copies | 60 | 10 | 14 | 420 of 420 | 0.045 | 0.94x | 0.97x | 0.96x |
| the 60-subject covariate population, copies | 240 | 10 | 1 | 1,680 of 1,680 | 0.208 | 1.05x | 1.08x | 1.09x |
| the 60-subject covariate population, copies | 240 | 10 | 8 | 1,680 of 1,680 | 0.068 | 0.98x | 1.00x | 0.99x |
| the 60-subject covariate population, copies | 240 | 10 | 14 | 1,680 of 1,680 | 0.074 | 0.93x | 0.94x | 0.94x |
| the 60-subject covariate population, copies | 720 | 10 | 1 | 5,040 of 5,040 | 0.619 | 1.04x | 1.09x | 1.10x |
| the 60-subject covariate population, copies | 720 | 10 | 8 | 5,040 of 5,040 | 0.166 | 0.99x | 1.01x | 1.01x |
| the 60-subject covariate population, copies | 720 | 10 | 14 | 5,040 of 5,040 | 0.161 | 0.91x | 0.91x | 0.97x |
<!-- generated:lane-fits-sweep:end -->

![Fits with eight lanes asked for, by population size, record length and thread count](assets/execution_lane_fits_sweep.svg)

How to read it:

<!-- r-lane-fits:start -->
- **Every fit writes what it wrote without lanes.** All 114 fits with lanes in the first table (38
  rows, three lane counts) and all 117 of the sweep are identical to the fit beside them in
  everything but the record of lane use, and a fit that asks for none writes no such record.
- **Fits of long records gain what their share of the pass allows.** The 300-subject study on one
  thread: 6.25 s without lanes, 1.41x with two, 1.62x with four, 1.69x with eight (3.70 s); on eight
  threads 1.06 s and 1.26x, 1.48x, 1.52x. The two pooled-design cohorts, which are another design
  and another mix of record counts: 1.37x to 1.62x on one thread, 1.21x to 1.44x on eight. That is
  less than the 1.78x to 2.63x of the pass alone above, as it must be: the mode searches and the
  assembly around the pass are per subject as before. All three have about 190 records per subject
  (181 daily doses and their observations).
- **The mammillary fits gain the same way with sixteen subjects.** Two compartments: 0.41 s to 0.23
  s on one thread at eight lanes (1.35x, 1.61x and 1.78x by lane count) and 1.18x to 1.19x on eight
  threads. Three compartments: 1.98 s to 1.07 s (1.38x, 1.67x and 1.86x) and 1.30x to 1.31x on eight
  threads. Their records are short; what is long is the pass, whose fourth-order carrier is eight
  and eleven coordinates wide and whose step sums over two and three modes. On eight threads the
  thread rule gives sixteen subjects two lanes whatever is asked (eight tasks), so the three lane
  counts are one measurement there.
- **A fit by adaptive quadrature gains at its mode and at its nodes.** With three nodes a dimension
  (27 a subject) the 300-subject fit is 1.24x, 1.28x and 1.32x on one thread and 1.17x to 1.21x on
  eight; with two nodes a dimension the two-compartment fit is 1.31x, 1.50x and 1.60x, and 1.15x to
  1.17x on eight threads. `Passes in lanes` counts both kinds: of the 300-subject fit's 32,400
  passes, 1,200 are at a mode and 31,200 at a node (that split is the fit's own count and is not in
  the report), and at two lanes 2,400 node passes are taken alone (the node beside the centre of
  each grid and the last one). The node passes are second order, which lanes gain little on (the
  pass table above): with the mode passes alone in lanes the 300-subject fit gained less (an earlier
  run; History), so the nodes add points to it and nothing measurable to the two-compartment fit of
  eight nodes a subject.
- **A mixture gains 6% to 9%.** The two-class fit of 80 subjects takes 16,320 class passes, every
  one in a lane pass of two with its subject's other class: 9.30 s to 8.55 s on one thread and 1.41
  s to 1.33 s on eight, at every lane count asked for, since a subject has two classes to seat. The
  gain is small because the records are short (seven a subject): each class of each subject searches
  a mode twice over before its pass, and that is most of this closure.
- **Fits of short records under the one-compartment kernel gain a few percent on one thread and lose
  a few on eight.** Where a lane pass computes the passes, the fits of 8 to 60 subjects (10 to 14
  records each) are 1.05x to 1.15x on one thread; these runs are 44 to 116 ms of wall time, process
  start and loading included. On eight threads the fits of 48 and 60 subjects are 0.94x to 0.97x, a
  loss of up to 3 ms.
- **A request costs nothing where it reaches no pass.** The two fits whose covariate binding has no
  lane form (`0 of ...`), and the eight subjects on eight threads that the thread rule gives a task
  each, run every subject in turn as with no request: 0.99x to 1.01x on one thread, 0.98x to 1.01x
  on eight. Two measurements made before those rules were written say what they are for (History).
- **The sweep separates the two things a small fit is.** Subjects and records per subject are varied
  apart, under the one-compartment kernel:
  - *Long records, few subjects* gain at every size: the first 25 subjects of the study are 1.29x to
    1.41x on one thread and 1.13x to 1.15x on eight, and the gain grows with the population (1.40x
    on eight threads and 1.32x on fourteen at 300 subjects and eight lanes). On fourteen threads 25
    subjects take no pass in lanes, by the thread rule, and are 0.99x to 1.03x.
  - *Short records* gain 1.04x to 1.18x on one thread at every size from 48 subjects to 720, and
    that is all the lanes have to give them. On eight threads they are 0.93x to 1.02x up to 96
    subjects and 0.98x to 1.07x from 192; on fourteen, 0.92x to 0.99x up to 240 subjects and 0.91x
    to 1.06x from 384.
  So it is the work of a pass that decides, not the size of the population: with ten records a
  subject and a one-compartment step the pass is a small part of a closure, and what a request adds
  around it is of the same size.
<!-- r-lane-fits:end -->
- **What a request adds is the arrangement around a batch.** The fits with no lane form lost
  as much when they were arranged that way and no lane pass ran. Arranged so, a closure enters
  the pool twice (every mode, then every pass and assembly) where the per-subject closure
  enters it once, and what every subject held between the two is released by one thread
  afterwards, which is time no thread count takes off. Three trials, not in this report: on the
  48- and 60-subject fits on eight threads (25 rounds), never releasing what was held took the
  loss from 3 to 6% to 1 to 4%, and releasing it on the region's threads, a third entry to the
  pool, took it nowhere; on those populations copied twelve times (11 rounds) never releasing
  it was worth 1 to 3 points on eight and fourteen threads and nothing on one. *Inference:* an
  entry to the pool costs a short closure about what the release does. Two things would
  address it and neither is built: the assembly taking what the subject held by value, so that
  the thread that assembles releases it; and a closure that forms its lane groups first and
  runs the three parts of a group in one task, which enters the pool once and makes a task
  several subjects' mode searches long.
- **A lane pass is compiled once and stands alone, and that was found by this table.** Builds of
  one kernel source differed in how the lane pass was compiled (once per caller, once and inlined
  where the optimizer chose, once and never inlined; the runs are in History), and the 300-subject
  and the two-compartment fits at two lanes, four and eight (one thread) moved with it. The build
  of this report reads:

<!-- r-compiled-once:start -->
  | How a kernel's lane pass is compiled | 300 subjects | Two compartments |
  |---|---|---|
  | Once, never inlined into a caller, with the fifth kernel on the lane loop: this report | 1.41x, 1.62x, 1.69x | 1.35x, 1.61x, 1.78x |
<!-- r-compiled-once:end -->

  Nothing in the kernels changed between the builds. What the optimizer makes of a lane pass
  inside a caller is not what it makes of it alone, and it differs by kernel and lane count, so a
  pass is now compiled once per lane count and kept out of its callers. *Why* a context costs a
  given kernel at a given lane count was not examined.
<!-- r-lane-bar:start -->
- **Against the bar.** Seven fits clear 1.25x on one thread at two lanes and eight at four and at
  eight, where the bar asks for two workloads: three long-record designs under the one-compartment
  kernel, the two mammillary fits, the two fits by quadrature of those kernels (one of them from
  four lanes) and the seven-compartment matrix exponential of section 11. The floor is another
  matter. Four cells of this run are under 0.95x, all on eight threads: the two 60-subject covariate
  fits at two lanes (0.938x, 0.948x) and the 48-subject fit at four lanes and at eight (0.936x,
  0.938x). The short-record fits on eight threads sit on the floor and fall to either side of it by
  the noise of a 40 ms run (earlier runs of this report are in History). The sweep has the same kind
  of population at 0.93x on eight threads and 0.91x on fourteen. So the gain the bar asks for is
  there, and lanes as they are cost a short-record one-compartment fit on many threads a few
  percent. A default would need a rule that leaves those fits per subject, on something like the
  work a pass has to carry. None is built, and nothing here is measured between 14 records per
  subject and 190.
<!-- r-lane-bar:end -->

### What was decided at gate G3

The stage closed at its gate on 2026-10-08, with the tables of this section in hand. Three
decisions, each the user's:

- **Lanes stay opt-in.** The bar set at G0 has a gain criterion and a floor. The gain criterion
  is met at every lane count, and the floor is not reliably met: the short-record
  one-compartment fits on eight or more threads sit at or just under 0.95x (the two tables
  above). So no default fit changes speed, and lanes remain a request (`--lanes`).
- **The stage stops here.** What it did not build is recorded below as gaps and stage 4 is
  next. None of it has to be redone to be picked up later: each gap is a kernel or a pass that
  the one lane loop, the one dispatch and the three-part task do not yet have a row for.
- **A stream that is the subject's own records is not copied** (section 9).

### What this is not yet

- **Lanes are opt-in, and three operations take them.** The Laplace closure (a default fit, and
  whatever else takes its gradient or Hessian from that closure), the adaptive Gauss-Hermite
  closure and the Laplace closure of a population mixture are the callers, and `mantra fit` the
  only command with the flag.
- **The other passes at a mode are per subject**: the adjoint gradient's third-order pass, the
  half-log-determinant jets', the Hessian-vector operator's (its third-order jet when it is
  built and its directed jet at every product), the occasion and group closures'. Each is a task that could be written in the same three parts; the occasion and
  group kernels have no lane form to offer them.
- **Only the pass is in lanes.** What follows it per record (the likelihood composed on the
  fourth-order carrier) is per subject as before, and so is the mode search.
- **The kernels that sum a dose history.** Transit absorption and the mammillary absorption
  models, nine of the checked-in models, have no lane step: each of their read-outs sums the
  responses of a dose history, with series whose length depends on the values, where the
  kernels on the lane loop step a state (four at the end of this stage, and
  `matrix_exponential` since stage 4, section 11). A lane form for them needs a history per
  lane and series each lane ends for itself; it is not built.
- **Lanes of one subject** are taken by the observed Hessian of the quadrature closure (its
  nodes), by its gradient's first-order node passes since issue #362, and by the Laplace closure
  of a mixture (its classes). The value of the quadrature objective is a value pass, which no lane
  pass takes, and is per node.
- **No reduction runs over a flat array.** The plan for this stage named the weighted Jacobian
  of the matrix-free operators and the score outer products as reductions to restate over
  row-major arrays with the same left fold. They are as they were.

## 11. Stage 4: the matrix exponential in lanes

`matrix_exponential` is the kernel of a linear compartmental system with any number of
compartments. Stage 3 left it without a lane form because its step is a matrix function, and a
matrix function decides three things from the values it is given. This stage gives it one.

### What its step decides from values

A step advances the amounts by `exp(G dt)`, where `G` is the rate matrix with the constant
inflows in a last column. The exponential is a Padé [6/6] approximant with scaling and squaring,
solved by Gauss-Jordan elimination with partial pivoting. Three places in it read a value and
choose:

- **How far the generator is scaled.** `G dt` is halved until its norm is in the approximant's
  range, and the result is squared as many times. A subject on a long interval is scaled
  further than one on a short interval.
- **Which row pivots.** The elimination takes the row with the largest entry in the column.
- **Which products are left out.** A product is skipped where its factor is an exact zero,
  which is most of a compartmental generator. Skipping is not the same bits as computing: a
  zero times a number that is not finite is not a zero.

### One source, decided per lane

- **The step is written once** (`kernel_steps::matrix_exponential::{expm, advance}`), over the
  lane algebra of section 10. The scalar kernel loop and `expm_generic`, which the staged
  absorption loop also calls, run it over their derivative carrier; a lane pass runs it over a
  lane carrier. The algorithm the kernel ran before is kept in that module's tests, statement
  for statement, and the shared source is held to its bits.
- **Each lane is scaled by its own power of two.** The squarings run to the deepest lane's
  count, and a lane that is done keeps what it holds.
- **Each lane pivots on its own row**, by a selected exchange of two rows. Where every lane
  picks one row the rows are exchanged as before.
- **A product is left out in the lanes whose factor is an exact zero and computed in the
  others.** A lane that leaves it out keeps what it held. It is not added a zero term: that
  would turn a `-0.0` into `+0.0`. Where every lane leaves it out nothing is computed.
- **An exact zero is the scalar carrier's.** The lane algebra gained `is_exact_zero`, which
  answers per lane what the kernel's own test answers for one value: the value is zero and so
  is the first-order gradient the carrier reports. The fourth-order carrier reports no such
  gradient, so for it the test is the value alone. That is how the kernel ran and it is
  recorded here, not changed.
- **A lane reads the compartment its own record names.** An endpoint of this kernel reads its
  own compartment, so the lanes of one step can read different compartments. The lane loop
  hands a kernel each lane's endpoint; the other kernels ignore it.
- **The seeds are the per-subject pass's.** A subject's rate matrix is formed by the scalar
  functions from its own leaves, with its declared amounts, and gathered into lanes
  (`matrix_exponential::lane_seed`).

What a lane pass of this kernel does not run is in the capability table of section 10: a
reset, an analysis probe, a dose resolved at execution, a series-backed covariate, and an
observation naming an endpoint the plan does not resolve are the per-subject loop's.

### An error where there was a loop that did not end

The scaling loop halved the norm until it was in range. An infinite norm (a rate that has
overflowed, or an interval that overflows the product) is never in range, so the loop did not
return. It is an error now, in the scalar kernel and as a refused lane, with a test. No finite
input is affected. The two other copies of this approximant in the engine, the `f64`
`matrix_exp` and the hidden-Markov generator's `matrix_exp_dual`, had the same loop. They are
not kernel steps, and the hidden-Markov copy solves by another elimination, so moving it onto
this source would change its results' bits; what the three now share is the one function that
answers how far to scale (`scaling_depth`), which has no answer for an infinite norm, and all
three report that as the same error (decided at gate G4, issue #269). `matrix_exp` and the
three functions built on it return a `Result` for it.

### Two defects of the lane path of stage 3, found here and fixed

Both were in code committed in stage 3, behind `--lanes`, and both were found by this stage's
tests.

- **Subjects stored differently in one lane pass stopped the run.** The fourth-order carrier
  stores a literal another way than a value formed from seeded parameters, and a lane carrier
  has one storage for all its lanes. A categorical level, or a mixture class, can bind an
  individual parameter to a literal in one subject's plan and to a fixed effect in another's.
  Two such subjects in one lane pass failed the carrier's assertion, so a fit with lanes of
  such a model did not finish. A lane pass now takes the subjects stored as its first is, and
  the others run per subject.
  - How a seed is stored is part of what a lane group shares (`DualNumber::lane_shape`,
    `lane_seats::seed_shape`).
  - Every kernel's seeds are gathered by one function (`lane_seats::gather`), from the list of
    carriers the seed gives. The three hand-written gathers of stage 3 are gone. A carrier the
    list left out could not go unnoticed: the same list rebuilds the seed over the lane
    carrier, which would come up one short at the first lane pass of any test.
- **A lane that had not moved read out stored as the lanes that had.** Once one lane has
  stepped, the kernel's amounts are stored as that lane's are, in every lane. A subject that
  reads out before it has moved (a sample before its first dose) returns from the scalar loop
  an amount stored as it was seeded. Its lane returned the same numbers stored the other way.
  The lane loop now keeps a second kernel that takes the doses of the lanes that have not
  moved and is never advanced, and such a lane reads out from it. For the kernels of stage 3
  this needed a volume that is a literal, because their read-out divides by the volume. For
  this kernel it needs nothing: its read-out is the amount.

Neither changes a number in sections 8 to 10. The fits measured there bind no parameter to a
literal, and each was compared with the same fit without lanes.

### A defect outside this issue: a sample before the first dose (issue #269)

Found while testing the second fix. `mantra fit` of a `matrix_exponential` model on data with
an observation before the first dose did not finish: it stopped on an assertion in the
fourth-order carrier ("operands have mismatched non-dense grading"). The build of the stage 0
baseline (`503bc80b`), which has no lanes, does the same, so it is not of this work. At gate
G4 it was filed as issue #269 and fixed here, in its own commit.

- **The cause.** The prediction of such a record is a literal, and a literal is stored with no
  grading whatever the pass's policy. The conditional objective sized its accumulator and
  seeded its residual carriers from the grading of the pass's first row, which such a row
  usually is; and a literal row anywhere among graded ones met a carrier that refuses the
  pair. The same held for any kernel whose prediction is a literal, which for the kernels of
  stage 3 needs a literal volume.
- **The fix.** The rows of a pass are put under the pass's grading before the objective reads
  them (`rows_under_the_pass_grading`): a literal row becomes the same value with the same
  derivative entries, all zero, stored as the other rows are. A pass with no such row is not
  touched, nor is one whose policy grades nothing. Two sites compose on such rows, the
  conditional objective's derivative and its Hessian-vector jet. The occasion passes already
  put a literal under their grading where they form it.
- **The oracle is closed form.** A record with prediction zero contributes
  `ln(sigma) + y^2 / (2 sigma^2)` and a constant under the additive normal model, a function
  of the residual parameter alone. So the objective with the record minus the objective
  without it is that function's derivatives in the residual coordinate, through fourth
  order, and zero in every other entry.

| Property | Where it is tested | Control |
|---|---|---|
| A record no parameter reaches adds its closed-form term to the conditional objective and nothing else, through fourth order, as the pass's first row and among graded rows (after a reset), under the dense, Hessian and gradient policies, and the Hessian-vector jet composes on it | `mantra-engine`: `tests/literal_prediction_rows.rs` | the second-order function, which stores nothing by grading and always returned, puts the same closed form between the two subjects; the dense policy, which also returned before, is shown to reach third and fourth derivatives that are not zero; without the fix the test stops on the issue's assertion |
| A lane that has not moved reads out what the scalar loop does, and the objective composed on that row is the per-subject function's | `mantra-engine`: `a_lane_that_has_not_moved_reads_out_what_the_scalar_loop_does` | the same; until the fix this test could hold the passes only, since the per-subject objective did not return |
| The three copies of the approximant report an infinite norm as one error | `mantra-engine`: `a_generator_with_an_infinite_norm_is_an_error_and_not_a_loop` | each returns a result for the same generator with the infinite entry made finite |

### What is tested of the stage

| Property | Where it is tested | Control |
|---|---|---|
| The shared exponential returns the bits of the algorithm the kernel ran before, for eight generators that differ in how far they are scaled and in which products are left out | `mantra-engine`: `the_shared_exponential_gives_the_bits_of_the_one_that_ran_before` | the old algorithm is in the test module statement for statement; each generator's scaling depth is asserted; one holds an entry that is not a number beside exact zeros, so a version that computed the skipped products returns other entries |
| Each lane of an exponential is its own scalar exponential, for every pair of those generators | `mantra-engine`: `each_lane_of_an_exponential_is_its_own_scalar_exponential` | most pairs are squared a different number of times, which is asserted |
| Each lane of the solve pivots on the rows its own values pick; a lane with no pivot is reported and leaves the other lane's bits; the scalar solve is the one that ran before | `mantra-engine`: `each_lane_of_the_solve_pivots_on_its_own_rows` | six systems with their pivot rows asserted, one singular, one whose skipped eliminations would take in an entry that is not a number |
| A generator with an infinite norm is an error and returns, alone and beside a bounded lane | `mantra-engine`: `a_generator_with_an_infinite_norm_is_an_error_and_not_a_loop` | the bounded lane's bits are its scalar result's |
| Each lane of a step is its scalar step, and the scalar step is the kernel loop's step as it was, for a fixed and a parameter-dependent interval; a lane that has not moved keeps amounts an added zero would change | `mantra-engine`: `each_lane_of_a_matrix_exponential_step_is_its_own_scalar_step` | a lane that moved changed and one that did not kept its bits |
| A dose in one lane changes the entry it enters and nothing else, in its lane or another | `mantra-engine`: `a_matrix_exponential_record_in_one_lane_leaves_the_other_lanes_bits` | the other lane holds `-0.0` in every entry, which an added zero would change |
| Each lane reads the compartment its own record's endpoint names | `mantra-engine`: `each_lane_reads_the_compartment_its_records_endpoint_names` | the four amounts are four different numbers |
| The lane passes return the scalar passes' rows for every subject, second order in both coordinates and fourth order under four gradings, at 1, 2, 4 and 8 lanes | `mantra-engine`: `a_matrix_exponential_lane_pass_returns_the_scalar_passes_rows_for_every_subject` | nine subjects that share a record count and nothing else; one is an error in the scalar loop, one cannot run in a lane, one reads out twice before it moves |
| A lane is an exact zero exactly when its scalar carrier is | `mantra-model`: `a_lane_is_an_exact_zero_exactly_when_its_scalar_carrier_is`, and the fourth-order carrier's in `higher_order_lanes_match_the_scalar_carrier_bit_for_bit` | every entry in turn made a negative zero, a tiny number and a NaN; second-order entries, which are not looked at, included |
| Subjects whose plans store a seed differently do not share a lane pass, and each returns its own rows and derivative | `mantra-engine`: `subjects_whose_plans_store_a_seed_differently_are_not_laned_together` | the two sexes are shown to store the volume in two ways; before the fix this test stopped on the carrier's assertion |
| A lane that has not moved reads out what the scalar loop does, storage included | `mantra-engine`: `a_lane_that_has_not_moved_reads_out_what_the_scalar_loop_does` | the scalar read-out before the dose is shown to be stored another way than the ones after it |
| A batch of a two-endpoint system returns each subject's own pass; a record that names no endpoint is its subject's error and is not taken in lanes | `mantra-engine`: `a_batch_returns_each_subjects_own_pass_whatever_the_lanes_and_threads` | the error's text is asserted |
| The population closure of that system is the same bits at 1, 2, 4 and 8 lanes and 1 and 4 threads | `mantra-information`: `the_closure_is_the_same_bits_with_its_passes_in_lanes` | as its other populations |
| No point of a subject's grid is taken in lanes under this kernel, and each is the per-subject function's | `mantra-engine`: `one_subject_at_several_points_or_under_several_plans_shares_a_lane_pass` | the plan is shown to have a lane form and a second-order lane carrier at its width, and the other kernels take six or seven of seven points |

Fourteen wrong versions were each run against these tests and each failed one: no kernel at
rest; a kernel at rest that takes no dose; no row exchanged in a lane that disagrees; every
lane squared to the deepest count; every lane scaled as the first; the skipped products
computed; the skipped eliminations computed; every lane reading the first lane's compartment;
an infusion stopped past its rate reported as a fault; seeds of any storage sharing a pass;
every lane gathering the first seat; an unresolved endpoint taken in a lane; the fourth-order
carrier's exact zero looking at its derivatives; and this kernel's points taken in lanes.

### What it costs and gains

The measurements are rows of section 10's tables, regenerated with this kernel in them: the
pass alone (`just execution-lane-pass`) and whole fits (`just execution-lane-fits`). Every
pass returns the per-subject pass's bits and every fit writes what it writes without lanes.

<!-- r-stage4:start -->
- **The fourth-order pass gains as the other kernels' does.** A two-compartment system, one subject
  at sixteen dose levels: 1.66x at two lanes, 2.27x at four, 2.86x at eight. The seven-compartment
  system of `validation/multi_endpoint`, twelve subjects: 1.57x, 1.93x and 1.61x. Twelve subjects at
  eight lanes are one full pass and one half empty, which is why the last is below the one before
  it.
- **The second-order pass is slower in lanes at every lane count**: 0.84x, 0.71x and 0.56x for the
  two-compartment system. The other kernels' second-order passes are between 0.81x and 1.20x.
  *Inference, not measured:* a fixed-width carrier is already one vector operation over its
  derivative entries, so lanes add nothing to share there, and this kernel moves whole matrices of
  carriers that are as many times larger as there are lanes.
- **So no closure takes that pass in lanes.** The one caller of a second-order lane pass is the
  quadrature closure's observed Hessian, at the nodes of a subject's grid. The capability table says
  for each kernel whether a closure takes it (`second_order_in_lanes`), and for this kernel it does
  not; the pass is still built, tested and timed, so the row that says why is regenerated with the
  others. With the node passes in lanes as well, the quadrature fit of the 96-subject cell below
  gained less than the 1.09x, 1.13x and 1.15x of the table by lane count on one thread (a one-off
  run of three repetitions with a temporary switch; its figures are in History).
- **Fits gain 8% to 37% on one thread.** The seven-compartment fit, 3.46 s without lanes: 1.26x,
  1.37x and 1.27x. The two-compartment, two-endpoint cell the quadrature benchmarks of issue #252
  were timed on, with thirteen records a subject: 1.11x to 1.20x at 24 subjects and 1.12x to 1.23x
  at 96 under the Laplace objective, and 1.08x to 1.15x by quadrature with three nodes, where 96 or
  384 of the 864 or 3,456 passes are at a mode and the rest are the node passes that stay per
  subject.
- **On eight threads they are within 5% of the fit without lanes, on both sides.** The
  seven-compartment fit takes no pass in lanes there: twelve subjects on eight threads are a task
  each by the thread rule (0.99x to 1.03x). The cells are 0.98x to 1.05x under the Laplace objective
  and 0.96x to 1.00x by quadrature, on runs of 52 to 174 ms.
- **Against the bar of section 10**, this kernel adds one fit over 1.25x on one thread (the
  seven-compartment system, at every lane count) and no cell under 0.95x.
- **The lane loop's changes cost the kernels of stage 3 nothing measurable.** The loop now keeps a
  kernel at rest and gathers seeds through one function, and the dispatch has a fifth kernel. The
  300-subject fit and the two-compartment fit are where they were (the build of section 10's table
  above).
<!-- r-stage4:end -->

### What this is not yet

- **Lanes are opt-in**, as decided at gate G3 for every kernel.
- **The staged absorption loop** (transit absorption under occasions, as an explicit stage
  chain) takes its exponential from the same source and has no lane form: it is an occasion
  pass, and the occasion and group passes of every kernel are per subject.
- **The two other copies of the approximant** keep their own arithmetic (above).

## 12. Stage 5: `generic_ode` in lanes, measured before anything is built

A `generic_ode` model is integrated numerically, and the steppers it is integrated with by default
are a library's (diffsol: `bdf`, and at second order `auto`, which is the explicit `tsit45` with a
`bdf` fallback). Their step control lives inside the library, one solve at a time, so they have
no lane form. The one stepper written on this repository's own carrier arithmetic is the
Rosenbrock stepper: `rodas4` at value order and `rodas4_jet` above it. A lane ODE would be that
stepper with each lane keeping its own step size.

The approved plan fixed, on 2026-10-06 and before any of it was measured, what would have to hold
for that to be built, and at what thresholds. This section is that measurement, on the scalar
steppers. **No ODE runs in lanes here and no lane ODE was built.** The user took the decision
at gate G5a in two steps: more measurement first (2026-10-08), then **no go** (2026-10-09). The
last subsection but one has what changed between the two and what the decision leaves.

### What was declared

- **A precondition.** The scalar Rosenbrock stepper's wall time is at most 1.25x the default's
  at matched achieved accuracy.
- **Go, for lanes that each keep their own step size:** the precondition holds, the median
  utilisation `U` is at least 0.70, and `sigma(L) * U` is at least 1.5 on at least two thirds of
  the fixtures, for the lanes of one subject's random effects.
- **One shared step size** (lockstep) is eligible only as an alternate of the relaxed mode, and
  only if its waste `W` is at most 1.25.
- **The device boundary is a separate verdict**: it depends on `U` and on the lanes sharing
  their event semantics, not on what lanes gain on this CPU.

`U = attempts / (L * attempts of the slowest lane)` is the share of lane slots that do work when
`L` lanes each step for themselves and a pass runs until its slowest lane is done.
`W = L * shared attempts / attempts the lanes make alone` is what one step size for all costs.
`sigma(L)` is the speedup of one stage of the stepper in `L` lanes.

The plan named the fixtures: the `generic_ode` cases of `validation/ferx`, the `generic_ode` cell
of the adaptive quadrature benchmarks, a Michaelis-Menten oral model, a covariate model and one
stiff case. At gate G5a the user asked for more stiff fixtures before deciding, so the stiff case
is now one model at three binding speeds and the tables below are measured on ten fixtures.

<!-- generated:ode-gate-fixtures:begin -->
| Fixture | From | Subjects | Records | Compartments | Random effects | Joint width | Tape has a lane form | Step attempts, first subject (value / second-order jet) |
|---|---|---:|---:|---:|---:|---:|---|---:|
| ferx mm_oral_ode | `validation/ferx/cases/mm_oral_ode/mantra/model.template.json` | 20 | 260 | 2 | 2 | 6 | yes | 613 / 624 |
| ferx warfarin_ode_laplace | `validation/ferx/cases/warfarin_ode_laplace/mantra/model.template.json` | 10 | 120 | 2 | 3 | 6 | yes | 401 / 412 |
| ferx pkpd_two_endpoint | `validation/ferx/cases/pkpd_two_endpoint/mantra/model.template.json` | 12 | 132 | 2 | 1 | 4 | yes | 96 / 109 |
| ferx tier0_random_slope | `validation/ferx/cases/tier0_random_slope/mantra/model.template.json` | 8 | 56 | 1 | 1 | 2 | yes | 1 / 1 |
| quadrature cell | the generic_ode cell of the adaptive quadrature benchmarks, 24 subjects | 24 | 312 | 2 | 2 | 5 | yes | 350 / 365 |
| Michaelis-Menten oral, sparse | `validation/calibration_ladder/fixtures/tier6_mm_oral_sparse_truth.model.json` | 8 | 32 | 2 | 1 | 5 | yes | 502 / 512 |
| covariate | `validation/categorical_covariates/fixtures/truth_sex_generic_ode.model.json` | 60 | 600 | 1 | 1 | 4 | yes | 109 / 109 |
| stiff binding | `validation/execution/fixtures/stiff_binding.model.json` | 36 | 468 | 3 | 2 | 8 | yes | 1398 / 1408 |
| stiff binding, 8x | `validation/execution/fixtures/stiff_binding_8x.model.json` | 36 | 468 | 3 | 2 | 8 | yes | 1763 / 1773 |
| stiff binding, 64x | `validation/execution/fixtures/stiff_binding_64x.model.json` | 36 | 468 | 3 | 2 | 8 | yes | 1455 / 1466 |
<!-- generated:ode-gate-fixtures:end -->

<!-- r-ode-fixtures:start -->
All ten are checked in or built by an existing benchmark. The stiff cases are target-mediated
disposition with fast binding (`validation/execution/fixtures/stiff_binding*`, the next subsection):
the ligand binds its receptor at 200, 1,600 and 12,800 per unit time while the receptor is free, and
is eliminated at 0.05. The two `validation/ferx` cases that differ from another only in their solver
setting are left out. The last column is a control for what follows: the step attempts are counted
on the value pass, and the jet stepper, which steps on the values alone, makes within 14% of the
same number (it differences its Jacobian where the value stepper has it exactly).
<!-- r-ode-fixtures:end -->

### The stiff fixtures, and the designs they replaced

The gate was first measured (commit `68debd2e`) on a stiff case built in the example: the model
and true values of the 1x fixture below, on one dose level, sixteen subjects and eight samples
each from 0.1 on. `mantra fit` at its defaults did not finish on it (issue #270). Seven separate
things were behind that, found in this order. Five were defects and are fixed. Two were designs
and are replaced. Rows 8 and 9 came from following those up: a cost that stopped no fit and made
every stiff one slow, and the fifth defect again in the optimizers that are not the default.

| | What stopped a fit | Kind | What was done | Commit |
|---:|---|---|---|---|
| 1 | diffsol counts Newton convergence failures over the whole life of a solve and stops it past 50. The second- and higher-order solves retry routinely on a stiff model, so a long solve that was making progress was stopped | defect, solver options | a solve may retry as often as it may step | `074d231b` |
| 2 | One dose level, sampled after binding has equilibrated, cannot tell `KON` from `KOFF`. The fit moved along that direction into models several times stiffer | design | replaced; the file is kept as the negative control of the identifiability screen | `82eae107` |
| 3 | The third- and fourth-order solves ran their Newton iteration on a matrix that leaves out how a state's derivative entries depend on each other. On a stiff model that iteration fails at every step size the error test would allow, and the retries pass the step budget | defect, solver | a solve whose Newton iteration has failed once is solved on the exact matrix from there on | `00455cc2` |
| 4 | diffsol's smallest step is `1e-13` in the model's time unit. At 64 times the binding speed a first-order solve needs smaller first steps and stopped at time zero | defect, solver options | the floor is `1e-30` | `00455cc2` |
| 5 | A candidate the trust region had accepted, at which the derivative pass then failed, ended the fit with that error | defect, fitter | it is a rejected step: the fit stays at the point it had, with its caches, and the radius shrinks | `d899c654` |
| 6 | diffsol stops a step that fails its error test forty times in a row. A step that has grown across a gap in the samples needs more shrinks than that when the receptor comes free | defect, solver options | an implicit step may shrink until it passes or reaches the floor | `d899c654` |
| 7 | The first replacement design (the first four dose levels below, 24 subjects) leaves the random-effect covariance at its boundary on some data sets | design | six dose levels, 36 subjects, with two more rungs that bind 8 and 64 times as fast | `2d50376d` |
| 8 | The second-order default (`auto`) ran its explicit attempt through all 5,000 steps of its budget on every solve of a stiff model before the implicit stepper took over | cost, solver | the attempt looks at its own pace every 250 steps and is given up when the rest of the run would need more than twenty times it | `f2c74c80` |
| 9 | A line-search optimizer (`Bfgs`, `Lbfgs`, natural gradient, Fisher, Euclidean) returned the solver's error when the gradient failed at a point its search had just accepted. `Rbfgs` did the same with the mode predictor off, and with it on stopped there without saying so | defect, fitter | the step is kept and the fit ends there, not converged, with the reason in its report; at the start point the error is still the caller's | here |

**What each design informs.** `mantra identifiability` screens a design with the individual
expected information at zero random effects, in the log chart of the six structural parameters
(issue #61), at the true values. It is local to that operator, chart and point, and it is a
screen of the design, not of the data:

<!-- generated:stiff-fixture-designs:begin -->
| Design | Binding speed | Fixture | Subjects | Dose levels | Samples per subject | Sampled from, to | State under the screen | Condition number | Least informed direction (loadings) | Information along it | Standard deviation that leaves, log units |
|---|---:|---|---:|---|---:|---|---|---:|---|---:|---:|
| one dose level, sampled from 0.1 (withdrawn) | 1x | `stiff_binding_one_dose.events.json` | 16 | 100 | 8 | 0.102 to 71 | `weakly_informed_under_design` | 4.5e+08 | `KON` +0.71, `KOFF` +0.71 | 5.05e-05 | 141 |
| six dose levels, sampled from 0.002 (current) | 1x | `stiff_binding.events.json` | 36 | 10, 30, 100, 300, 1000, 3000 | 12 | 0.00205 to 55.7 | `locally_identified_at_tested_points` | 485 | `KOFF` +0.73, `KON` +0.68 | 142 | 0.0838 |
| six dose levels, sampled from 0.00025 (current) | 8x | `stiff_binding_8x.events.json` | 36 | 10, 30, 100, 300, 1000, 3000 | 12 | 0.000257 to 55.6 | `locally_identified_at_tested_points` | 592 | `KOFF` +0.75, `KON` +0.66 | 130 | 0.0876 |
| six dose levels, sampled from 3.13e-05 (current) | 64x | `stiff_binding_64x.events.json` | 36 | 10, 30, 100, 300, 1000, 3000 | 12 | 3.23e-05 to 55.5 | `locally_identified_at_tested_points` | 522 | `KOFF` +0.76, `KON` +0.65 | 113 | 0.0941 |
<!-- generated:stiff-fixture-designs:end -->

Binding comes to equilibrium in about `1 / (KON * R0)` = 0.005 time units at 1x. The withdrawn
design samples from 0.1 on, at one dose ten times the receptor's capacity, so what reaches the
data is the ratio `KOFF / KON`. The two rates moving together is a direction that design says
next to nothing about. The current design has six dose levels from the receptor's capacity (10)
to three hundred times it, six subjects each, and twelve samples from the binding phase to the
terminal phase. The 8x and 64x rungs scale `KON` and `KOFF` together and take their first sample
8 and 64 times earlier, so each rung informs every direction about as well as the first.

**What a default fit does on each.**

<!-- generated:stiff-fixture-fits:begin -->
| Design | Binding speed | Fit | Outcome | Iterations | Steps rejected for a failed derivative pass | Objective | `KON` over its true value | `KOFF` over its true value | Every other structural parameter over its true value |
|---|---:|---|---|---:|---:|---:|---:|---:|---|
| one dose level, sampled from 0.1 | 1x | defaults, from the true values | ran 30 iterations with no solver error; not converged | 30 | 0 | 320.2720 | 21,906x | 25,561x | 0.96x to 1.09x |
| one dose level, sampled from 0.1 | 1x | one iteration of the same | ran 1 iteration with no solver error; not converged | 1 | 0 | 321.4529 | 7.61x | 8.12x | 0.96x to 1.04x |
| one dose level, sampled from 0.1 | 1x | KOFF held at its true value | ran 30 iterations with no solver error; not converged | 30 | 0 | 320.2893 | 0.86x | 1.00x | 0.96x to 1.09x |
| six dose levels, sampled from 0.002 | 1x | defaults, from the true values | converged, gradient norm 4.3e-07 | 7 | 0 | 1579.9836 | 1.07x | 0.99x | 0.98x to 1.05x |
| six dose levels, sampled from 0.002 | 1x | defaults, from 20% to 50% away | converged, gradient norm 2.8e-07 | 33 | 0 | 1579.9836 | 1.07x | 0.99x | 0.98x to 1.05x |
| six dose levels, sampled from 0.00025 | 8x | defaults, from the true values | converged, gradient norm 4.7e-06 | 6 | 0 | 1631.3723 | 1.07x | 0.98x | 0.99x to 1.03x |
| six dose levels, sampled from 0.00025 | 8x | defaults, from 20% to 50% away | converged, gradient norm 2.3e-06 | 18 | 0 | 1631.3723 | 1.07x | 0.98x | 0.99x to 1.03x |
| six dose levels, sampled from 3.13e-05 | 64x | defaults, from the true values | converged, gradient norm 4.3e-06 | 6 | 0 | 1665.1368 | 1.09x | 0.97x | 0.98x to 1.04x |
| six dose levels, sampled from 3.13e-05 | 64x | defaults, from 20% to 50% away | converged, gradient norm 1.4e-06 | 24 | 0 | 1665.1368 | 1.09x | 0.97x | 0.98x to 1.04x |
<!-- generated:stiff-fixture-fits:end -->

<!-- r-stiff-first:start -->
The fit of the issue is the first row. It no longer stops, and what it does shows the design. Its
first step multiplies `KON` and `KOFF` by about eight and moves no other structural parameter by
more than a few percent. Thirty iterations later the two rates are over 21,000 times their true
values, their ratio still within 17% of the true one, for an objective 1.2 lower than after the
first step. With `KOFF` held at its true value the same fit keeps `KON` within 15% and ends at an
objective 0.02 from the free one. Before the fixes above this fit stopped on the retry count (1),
and with that fixed in the fourth-order pass's step budget (3), at a model eight times stiffer than
the true one.
<!-- r-stiff-first:end -->

Each rung of the current design converges from its true values and from the start 20% to 50%
away, to the same objective.

The column of rejected steps is zero in every row, and is kept so that a change shows. It was not
zero while fix 6 was missing: with fix 5 alone the 64x fit from the far start met rejected
candidates, for a derivative pass that stopped on the error-test count (the counts are in History).
Before fix 5 the first such candidate ended the fit with that error. The tests below hold the
property.

**What the fits recover**, from the start 20% to 50% away:

<!-- generated:stiff-fixture-recovery:begin -->
| Parameter | Start over the true value | 1x: true value | 1x: estimate | 1x: (estimate - true) / standard error | 8x: true value | 8x: estimate | 8x: (estimate - true) / standard error | 64x: true value | 64x: estimate | 64x: (estimate - true) / standard error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `KEL` | 1.3 | 0.05 | 0.05052 | +0.13 | 0.05 | 0.05142 | +0.33 | 0.05 | 0.05192 | +0.43 |
| `R0` | 0.8 | 10 | 10.48 | +0.90 | 10 | 10.25 | +0.46 | 10 | 10.09 | +0.15 |
| `KON` | 0.6 | 20 | 21.38 | +1.05 | 160 | 170.5 | +0.98 | 1280 | 1391 | +1.16 |
| `KOFF` | 1.5 | 2 | 1.979 | -0.17 | 16 | 15.73 | -0.27 | 128 | 124.3 | -0.40 |
| `KINT` | 1.4 | 0.1 | 0.09925 | -0.34 | 0.1 | 0.09885 | -0.49 | 0.1 | 0.09783 | -0.82 |
| `KDEG` | 0.7 | 0.2 | 0.1963 | -0.35 | 0.2 | 0.1986 | -0.12 | 0.2 | 0.1973 | -0.21 |

Random-effect variances (true value 0.09 each), from the far start: 1x: 0.116, 0.0357; 8x: 0.128, 0.0414; 64x: 0.137, 0.0438.

The standard errors are from the default uncertainty report (the observed Laplace Hessian). It is marked unqualified for the 8x fit (2 of 36 subjects' conditional mode stopped at the objective's numerical resolution); the 64x fit (1 of 36 subjects' conditional mode stopped at the objective's numerical resolution). That is the fit's own diagnostic, carried into the report.

![The stiff fixtures](assets/execution_stiff_fixture.svg)
<!-- generated:stiff-fixture-recovery:end -->

Each rung's observations are one simulated data set of its model at its true values
(`mantra simulate --with-variability`, seed in the script), so the standardised distances are
those of one realisation from the truth, not a calibration.

**More data sets of the same designs.** One data set that fits says little about a design. Four
further data sets of the current design and of the one it replaced were simulated at each binding
speed and fitted at the defaults from the true values:

<!-- generated:stiff-fixture-data-sets:begin -->
| Design | Binding speed | Data sets whose default fit converged with no covariance at its boundary | What the others did | Variance estimates over the true value | A failing data set of the current design, fitted by quadrature |
|---|---:|---:|---|---|---|
| the first four dose levels, 24 subjects (commit 82eae107) | 1x | 3 of 4 | seed 22: not converged in 30 iterations, Omega is near-singular, near-boundary IIV correlation 1.000 | 0.04x to 2.18x | n/a |
| the first four dose levels, 24 subjects (commit 82eae107) | 8x | 2 of 4 | seed 22: not converged in 30 iterations, Omega is near-singular, near-boundary IIV correlation 1.000; seed 33: not converged in 30 iterations, near-boundary IIV correlation 0.953 | 0.02x to 2.79x | n/a |
| the first four dose levels, 24 subjects (commit 82eae107) | 64x | 2 of 4 | seed 22: not converged in 30 iterations, Omega is near-singular, near-boundary IIV correlation 1.000; seed 33: not converged in 30 iterations, Omega is near-singular, near-boundary IIV correlation 0.999 | 0.02x to 3.05x | n/a |
| six dose levels, 36 subjects (current) | 1x | 4 of 4 | none | 0.26x to 2.36x | n/a |
| six dose levels, 36 subjects (current) | 8x | 4 of 4 | none | 0.23x to 3.77x | n/a |
| six dose levels, 36 subjects (current) | 64x | 3 of 4 | seed 11: not converged in 30 iterations | 0.22x to 4.82x | seed 11 with 5 nodes per dimension: converged in 19 iterations. Smallest log-determinant of a subject's conditional Hessian 5.82 at `s31` (median 7.85); at the end of the Laplace fit 3.39 at `s20` (median 7.94). The Laplace fit's report names `s20` (smallest prior-whitened eigenvalue 0.018, 55 times the prior's variance); the quadrature fit's names no subject |
<!-- generated:stiff-fixture-data-sets:end -->

<!-- r-stiff-screen:start -->
The design of commit `82eae107` fits its own data set and fails one or two of four others at every
speed. The fit does not converge in the default thirty iterations and ends with the correlation of
the two random effects at one. Twenty-four subjects are too few for this model's two-by-two
covariance.

The current design passes four of four at 1x and 8x. At 64x one data set (seed 11) does not
converge, and it is neither the solver nor the optimizer. **The Laplace approximation fails for one
subject of that data set**, and the fit follows the failure:
<!-- r-stiff-screen:end -->

- **One subject's conditional posterior is nearly flat in one direction.** At the point the
  default fit reaches, the log-determinant of its conditional Hessian is far below every other
  subject's (the last column: the Laplace fit's smallest against its median).
- **The Laplace objective rewards that.** A subject contributes half that log-determinant, so
  the objective falls without bound as the Hessian goes singular. With every mode converged
  (a tight `rtol`, no mode stopped early) the fit still crawls for a hundred iterations, with the
  subject's log-determinant small, the trust radius small and the gradient norm large (History,
  `cecf54f2`).
- **At the default tolerance the objective is also not one number there.** Where a hundred
  default iterations end, the subject's mode search stops where the conditional objective can
  no longer be resolved, short of the mode in the flat direction, so the population objective
  moves with where the search happened to start (History, `cecf54f2`).
- **It is the approximation, not the model.** By adaptive Gauss-Hermite quadrature with five
  nodes per dimension the same data set converges, and at that optimum the subject's Hessian is
  like the others' (the last column). With three nodes it crawls as the Laplace fit does.
- **It is not the solver.** The same seed at 8x converges, and the Rosenbrock stepper at every
  derivative order gave the same crawl (History, `cecf54f2`).

The tight-tolerance fit, the Rosenbrock fit and the comparison of the two mode searches at the
default tolerance were one-off runs (History, `cecf54f2`); the five-node fit is regenerated, and
the three-node fit is part of `validation/laplace_curvature`. A Laplace
fit that meets this ends with no step left and says `converged: false`. Since issue #271 its
report also says why: every fit audits each subject's conditional Hessian against the
random-effect prior, and this one names the subject (the last column), says its Laplace term is
unreliable and points to `--agq-nodes`. The finding is a boundary diagnostic, so the fit's
uncertainty report is unqualified for it. `validation/laplace_curvature/README.md` has what
the audit measures and where its threshold was put. So the 64x rung is a fixture for
solver work on its committed data set, and its count is reported as measured. Before fix 6 one
more data set of this row failed: the fit of seed 33 stopped at its start point, on the solve the last
test of the table below now holds.

**What the second-order default costs on a stiff model.** The second-order default is `auto`
(issue #251): the explicit `tsit45`, and `bdf` when that meets stiffness. Until this change an
attempt met stiffness only by running out of its 5,000 steps. On the two faster rungs every
attempt did, so a default fit spent most of its time on steps it threw away, against a fit
with second order set to `bdf` and the same bits (the times before the change are in History,
`f2c74c80`). At 1x the attempts of the two lowest dose
levels finish and the others do not.

An attempt now looks at its own pace every 250 steps. It is given up when reaching the end of
its run inside the budget would take more than twenty times the pace of its last 250 steps. The
fallback and its result are what they were; only the steps spent before it change:

<!-- generated:stiff-fixture-second-order:begin -->
| Binding speed | Explicit attempts | Fell back | Of those, given up for their pace | Mean steps taken when it fell back (budget 5,000) | Default fit (s) | Iterations | Second order `bdf` (s) | Iterations with `bdf` | Same result as with `bdf` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1x | 4,906 | 1,641 | 1,370 | 1,852 | 6.41 | 7 | 4.81 | 15 | no: objectives 7.0e-06 apart |
| 8x | 4,744 | 2,372 | 2,342 | 1,715 | 6.03 | 6 | 3.74 | 6 | yes, to the bit |
| 64x | 4,530 | 2,265 | 2,265 | 505 | 4.44 | 6 | 4.10 | 6 | yes, to the bit |
<!-- generated:stiff-fixture-second-order:end -->

- **Why twenty.** An explicit stepper held by stability keeps one pace. An attempt that finishes
  starts slower than it ends. Over twelve fits (the three rungs from both starts, the four
  `generic_ode` cases of `validation/ferx`, the Michaelis-Menten fit of the calibration ladder
  and the covariate fixture), every attempt that reached a look and finished needed well under
  twenty times its recent pace at every look (the census is in History).
- **What it changes.** On those twelve fits, nothing: each writes the report it wrote before,
  whole. The invariance gate of section 1 moves no case. That comparison was run once.
- **What it could change.** An attempt that would have finished after a slower start than any
  measured here now falls back to `bdf`. The unit test holds one: a run that would arrive on
  step 4,990 needs 21 times its pace at the first look and is given up.
- **What it does not close.** A fit with second order set to `bdf` is still faster where every
  attempt falls back, by the steps each attempt takes before it is given up.
- **Two alternatives were weighed and not built.** Skipping the attempt when the Jacobian at
  the start says it cannot finish: taking the largest rate at the start times the length of the
  run, over a stability limit of 3.5, the 1x rung estimates the steps of the attempts that finish
  and of the first that fails (the estimates are in History) so close together that no threshold
  has a margin on both sides. Remembering a subject's fallback
  within a fit: it makes a solve's result depend on the solves before it.

**The directional solves were measured and left as they are.** The first-order directional
solves (`solve_ode_*_directional`, issue #128) run their Newton iteration on the same
block-diagonal matrix that stopped the fourth-order solves (fix 3). They do not need the exact
one: what the matrix leaves out there is one level deep, where the fourth-order system's is
four. On the two subjects of the tests below at 1x, 8x and 64x they finish, agree with the
Rosenbrock stepper's first-order pass to 1e-6, and take a number of steps that does not grow as
binding gets faster, with few Newton retries (the counts are in History). The fourth-order pass
took far more retries per step at 1x and then ran out of budget. A row of the table below holds that.

**What is tested of the fixes.**

| Property | Where it is tested | Control |
|---|---|---|
| A solve may meet more than fifty Newton failures and finish | `mantra-engine`: `ode::tests::a_solve_may_retry_newton_as_often_as_it_may_step` | a one-state decay handed a zero Jacobian; under diffsol's own options the same solve stops on the count |
| The factor a failed Newton iteration switches to solves the true linearisation of the packed system | `mantra-engine`: `ode::tests::the_jet_newton_factor_solves_the_true_linearisation_of_the_packed_system` | a dense central-difference Jacobian is the reference; the block-diagonal solve is more than 1e-2 from it; before the first failure there is no factor |
| The fourth-order pass of the subject of the issue takes one retry in over a thousand steps and agrees with the Rosenbrock stepper to 1e-6 at every derivative order | `mantra-engine`: `tests/stiff_solve_retries.rs::a_fourth_order_solve_whose_newton_iteration_fails_is_solved_on_the_exact_matrix` | on the block-diagonal matrix alone the same pass takes 84 retries in 2,812 steps |
| That pass's step count does not grow from 1x to 64x | the same file, `a_fourth_order_solve_stays_inside_its_step_budget_as_binding_gets_faster` | on the block-diagonal matrix it exceeds 5,000 steps at each speed |
| A first-order solve at 64x starts, and agrees with the Rosenbrock stepper | the same file, `a_first_order_solve_starts_where_binding_needs_steps_below_diffsols_floor` | with diffsol's floor it stops at time zero |
| A first-order solve gets through the transition where the receptor comes free | the same file, `a_first_order_solve_shrinks_its_step_as_often_as_a_transition_needs` | the subject, mode and sample times of the data set that stopped; with diffsol's forty it stops at 9.39 |
| The loop records a candidate it cannot adopt as a rejected step, at the objective it had, and shrinks the radius | `mantra-fit`: `tests::failed_commit::the_loop_rejects_a_step_it_cannot_adopt_and_shrinks_the_radius` | the same problem undisturbed accepts that step and doubles its radius |
| A failed adoption leaves the default fit, a mixture fit, the intrinsic-Hessian fit and the occasion fit exactly where a fit that never saw the candidate is: the next trial and the next accepted point are the same bits | `tests::failed_commit::a_failed_commit_leaves_*` | the failure is injected after the derivative pass and after the metric, once each, with the mode predictor and the adaptive curvature on and off; a commit that succeeds is shown to change everything compared |
| A real fit goes on from a failed adoption to the optimum of the undisturbed fit | `tests::failed_commit::a_failed_commit_leaves_the_default_fit_at_its_point` | the trace entry, its detail and the next radius are asserted |
| Each of the six line-search optimizers, with its gradient failing at the first point it accepts, returns a fit of one step: not converged, at the objective the undisturbed fit had after that step, with the reason in its report. `Rbfgs` does the same when its metric fails there | `mantra-fit`: `tests::accepted_point_stop` | the same failure at the start point is returned as the error; the undisturbed fits carry no such line |
| The directional solves finish on the stiff subjects at 1x, 8x and 64x, agree with the Rosenbrock first-order pass, and their step count does not grow with the binding speed | `mantra-engine`: `tests/stiff_solve_retries.rs::a_directional_solve_needs_no_exact_matrix_as_binding_gets_faster` | the late-sampled subject's solve is shown to meet Newton failures at every speed, so the matrix does leave something out, and to finish in fewer than twice the steps it takes at 1x |
| An explicit attempt of `auto` is given up at the look where the rest needs more than twenty times its pace: a steady pace that needs a hundred budgets at step 250, one that needs four at step 4,250, a run that does not advance at step 250 | `mantra-engine`: `ode::tests::an_explicit_attempt_of_auto_is_given_up_for_its_pace_and_no_other_drive_is` | the same runs outside an attempt of `auto` all end on step 5,001, out of budget; a run that picks up and arrives on step 4,500 is left alone; one a step short on the budget's last step still arrives |
| Only the explicit attempt of `auto` is marked: not its `bdf` fallback, not `tsit45` asked for by name, and not anything after it | `ode::tests::only_the_explicit_attempt_of_auto_is_marked_for_pacing` | the mark is read inside each attempt and after the solve |
| On a stiff system `auto` returns what `bdf` returns, having given its attempt up after 250 steps | `ode::tests::auto_gives_up_its_explicit_attempt_on_a_stiff_system_inside_the_budget` | `tsit45` by name runs out of its 5,000 steps on the same system and records no attempt of `auto` |

Thirty-seven wrong versions were each run against these tests. Thirty-six fail one. Among them:
the loop returning the error, the loop keeping the agreement ratio of the step it could not take,
each of the model, the evaluation, the objective, the mode cache, the per-class mode cache, the
coordinates and the curvature monitor left as the candidate's, a gradient or a curvature estimate
replaced before the metric exists, the error-test allowance left at forty, every drive judged by
its pace, the mark outliving its attempt, a look on the budget's last step, the pace taken from
the start of the run, and thresholds of 4 and 1,000. The one that
passes leaves the verified-mode scope open after a failure, and the cache put back in the same
branch already closes it.

Reproduce: `just execution-stiff-fixture` (about nine minutes once built).

### What the plan left open, and how it is read here

These readings were fixed before the tables were rendered. None changes the outcome, as the
tables show.

- **Which pass and how many lanes.** The rule names neither. Every pass order (value, first,
  second, fourth) and every lane count (2, 4, 8) gets its own row.
- **Matched accuracy.** A pass is every subject at its conditional mode, on one thread. Its
  error is taken against a tight solve, per subject and derivative order: the largest difference
  over the subject's records, over the largest reference magnitude of that order over the same
  records. The derivative orders count because the jet stepper steps on values alone and its
  derivatives are not held to a tolerance, where the default holds them to one. The Rosenbrock
  stepper runs down a ladder of seven tolerances (`rtol` from 1e-4 to 1e-10, `atol = rtol / 100`,
  the ratio of the defaults); the matched tolerance is the loosest at which it is at least as
  accurate as the default at the default tolerance.
- **The reference.** A tight solve by a stepper that is neither contestant where one finishes
  inside its step budget (`tsit45`, then the default, then the Rosenbrock stepper, at `rtol`
  1e-12, then 1e-11, then 1e-10). Where more than one finishes, their largest disagreement is the
  floor below which an error means nothing, and an error at the floor counts as matched.
- **Where lanes wait for each other.** At every record (what the lane loop of stage 3 does), at
  the end of every run between two doses, or only at the end of the stream. The rule is evaluated
  on the first, which is the lowest.
- **"The precondition holds."** Counted per fixture; a row says go only if it holds on all ten.
- **The lanes of one subject's random effects** are the nodes of its adaptive Gauss-Hermite grid
  at three nodes per dimension, placed as `mantra_engine::agq` places them, in grid order, in
  groups of `L` that never straddle two subjects (a subject's last group is short, and a group of
  one is not a lane pass and is left out).
- **Subjects in lanes** are subjects in order of record count, in groups of `L`, each at its mode.

### The precondition

<!-- generated:ode-gate-precondition:begin -->
| Fixture | Pass | Reference | Tight solves apart | Default (ms) | Default error | Rosenbrock tolerance of that accuracy | Rosenbrock there (ms) | Rosenbrock / default, same accuracy | Rosenbrock / default, same tolerance | Within 1.25x |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| ferx mm_oral_ode | Value | tsit45 at 1e-12 | 9.5e-11 | 4.40 | 1.7e-07 | 1e-07 | 15.40 | 3.50x | 6.16x | no |
| ferx mm_oral_ode | First order | tsit45 at 1e-12 | 2.9e-11 | 15.79 | 5.5e-08 | 1e-07 | 43.68 | 2.77x | 4.80x | no |
| ferx mm_oral_ode | Second order | tsit45 at 1e-12 | 0.0e+00 | 21.52 | 2.6e-09 | 1e-09 | 379.42 | 17.63x | 10.00x | no |
| ferx mm_oral_ode | Fourth order | tsit45 at 1e-12 | 1.4e-10 | 193.25 | 2.8e-07 | 1e-09 | 2216.50 | 11.47x | 6.52x | no |
| ferx warfarin_ode_laplace | Value | tsit45 at 1e-12 | 2.2e-11 | 1.80 | 3.6e-08 | 1e-07 | 6.02 | 3.35x | 5.94x | no |
| ferx warfarin_ode_laplace | First order | tsit45 at 1e-12 | 1.4e-11 | 6.03 | 3.1e-08 | 1e-08 | 28.14 | 4.67x | 4.67x | no |
| ferx warfarin_ode_laplace | Second order | tsit45 at 1e-12 | 9.7e-11 | 10.15 | 2.1e-09 | 1e-10 | 244.81 | 24.13x | 7.72x | no |
| ferx warfarin_ode_laplace | Fourth order | tsit45 at 1e-12 | 2.2e-08 | 109.43 | 3.1e-07 | 1e-09 | 1136.71 | 10.39x | 5.93x | no |
| ferx pkpd_two_endpoint | Value | tsit45 at 1e-12 | 3.0e-11 | 0.57 | 6.1e-08 | 1e-07 | 1.19 | 2.07x | 3.46x | no |
| ferx pkpd_two_endpoint | First order | tsit45 at 1e-12 | 1.3e-11 | 1.86 | 2.8e-08 | 1e-08 | 7.02 | 3.78x | 3.78x | no |
| ferx pkpd_two_endpoint | Second order | tsit45 at 1e-12 | 2.0e-12 | 1.53 | 2.8e-09 | 1e-09 | 25.95 | 16.93x | 9.88x | no |
| ferx pkpd_two_endpoint | Fourth order | tsit45 at 1e-12 | 1.0e-10 | 7.22 | 2.3e-07 | 1e-07 | 29.04 | 4.02x | 6.62x | no |
| ferx tier0_random_slope | Value | tsit45 at 1e-12 | 8.9e-15 | 0.13 | 9.0e-15 | 1e-04 | 0.02 | 0.19x | 0.19x | yes |
| ferx tier0_random_slope | First order | tsit45 at 1e-12 | 1.7e-14 | 0.26 | 1.7e-14 | 1e-04 | 0.06 | 0.22x | 0.22x | yes |
| ferx tier0_random_slope | Second order | tsit45 at 1e-12 | 8.7e-15 | 0.07 | 8.4e-15 | 1e-04 | 0.09 | 1.32x | 1.32x | no |
| ferx tier0_random_slope | Fourth order | tsit45 at 1e-12 | 7.5e-15 | 0.55 | 7.4e-15 | 1e-04 | 0.20 | 0.37x | 0.37x | yes |
| quadrature cell | Value | tsit45 at 1e-12 | 4.2e-11 | 2.03 | 8.3e-08 | 1e-07 | 6.34 | 3.13x | 5.43x | no |
| quadrature cell | First order | tsit45 at 1e-12 | 2.7e-11 | 6.62 | 6.1e-08 | 1e-08 | 33.86 | 5.12x | 5.12x | no |
| quadrature cell | Second order | tsit45 at 1e-12 | 1.3e-11 | 8.21 | 2.2e-09 | 1e-10 | 248.87 | 30.30x | 9.87x | no |
| quadrature cell | Fourth order | tsit45 at 1e-12 | 5.5e-10 | 64.45 | 2.0e-07 | 1e-08 | 395.68 | 6.14x | 6.14x | no |
| Michaelis-Menten oral, sparse | Value | tsit45 at 1e-12 | 1.4e-11 | 1.24 | 3.0e-08 | 1e-08 | 7.90 | 6.35x | 6.35x | no |
| Michaelis-Menten oral, sparse | First order | tsit45 at 1e-12 | 5.4e-12 | 3.80 | 1.2e-08 | 1e-08 | 23.24 | 6.11x | 6.11x | no |
| Michaelis-Menten oral, sparse | Second order | tsit45 at 1e-12 | 0.0e+00 | 6.07 | 2.6e-08 | 1e-08 | 56.14 | 9.25x | 9.25x | no |
| Michaelis-Menten oral, sparse | Fourth order | tsit45 at 1e-12 | 1.0e-10 | 27.98 | 1.9e-07 | 1e-08 | 195.04 | 6.97x | 6.97x | no |
| covariate | Value | tsit45 at 1e-12 | 2.8e-11 | 3.31 | 4.1e-08 | 1e-07 | 10.18 | 3.08x | 5.35x | no |
| covariate | First order | tsit45 at 1e-12 | 3.0e-11 | 9.97 | 6.6e-08 | 1e-08 | 39.55 | 3.97x | 3.97x | no |
| covariate | Second order | tsit45 at 1e-12 | 1.2e-11 | 14.27 | 2.2e-09 | 1e-10 | 263.72 | 18.48x | 5.98x | no |
| covariate | Fourth order | tsit45 at 1e-12 | 1.2e-10 | 69.33 | 2.2e-07 | 1e-09 | 517.06 | 7.46x | 4.21x | no |
| stiff binding | Value | shipped default at 1e-12 | one tight solve only | 19.85 | 1.2e-07 | 1e-07 | 116.07 | 5.85x | 15.04x | no |
| stiff binding | First order | tsit45 at 1e-12 | 3.1e-11 | 98.30 | 5.9e-08 | 1e-08 | 718.94 | 7.31x | 7.31x | no |
| stiff binding | Second order | shipped default at 1e-12 | one tight solve only | 1928.12 | 2.3e-07 | 1e-08 | 2677.64 | 1.39x | 1.39x | no |
| stiff binding | Fourth order | shipped default at 1e-12 | one tight solve only | 2036.64 | 5.2e-07 | 1e-08 | 23679.27 | 11.63x | 11.63x | no |
| stiff binding, 8x | Value | shipped default at 1e-12 | one tight solve only | 19.75 | 1.3e-07 | 1e-07 | 107.17 | 5.43x | 15.46x | no |
| stiff binding, 8x | First order | tsit45 at 1e-12 | 3.1e-11 | 123.48 | 6.0e-08 | 1e-08 | 754.11 | 6.11x | 6.11x | no |
| stiff binding, 8x | Second order | shipped default at 1e-12 | one tight solve only | 1824.26 | 3.7e-07 | 1e-08 | 2784.18 | 1.53x | 1.53x | no |
| stiff binding, 8x | Fourth order | shipped default at 1e-12 | one tight solve only | 2193.35 | 7.4e-07 | none on the ladder | n/a | n/a | 11.19x | no |
| stiff binding, 64x | Value | shipped default at 1e-12 | one tight solve only | 19.40 | 1.4e-07 | 1e-07 | 67.87 | 3.50x | 11.47x | no |
| stiff binding, 64x | First order | tsit45 at 1e-12 | 2.9e-11 | 132.06 | 5.8e-08 | 1e-08 | 545.59 | 4.13x | 4.13x | no |
| stiff binding, 64x | Second order | shipped default at 1e-12 | one tight solve only | 1053.07 | 3.9e-07 | 1e-08 | 2035.16 | 1.93x | 1.93x | no |
| stiff binding, 64x | Fourth order | shipped default at 1e-12 | one tight solve only | 2161.33 | 8.0e-07 | none on the ladder | n/a | n/a | 8.25x | no |
<!-- generated:ode-gate-precondition:end -->

Each time is the median of at least three passes (raw samples in the report). A pass that does
not reach the end of every subject has no time.

<!-- r-precondition:start -->
The scalar Rosenbrock stepper is not close to the default. Leaving out `tier0_random_slope`, whose
solve is one step, it costs 2.1x to 6.3x the default at value order, 2.8x to 7.3x at first order,
9.2x to 30x at second order on the six fixtures that are not stiff, and 4.0x to 12x at fourth order.
At the same tolerance it is 3.5x to 15x, the stiff fixtures at second order apart. The second-order
gap is the widest because the default there is `tsit45`, which is both cheaper and more accurate
than `bdf` on a model that is not stiff (`validation/generic_ode_stepper_default/README.md`), so the
Rosenbrock stepper has to tighten to 1e-9 or 1e-10 to match it.

`tier0_random_slope` is within the bar at three orders and is not a workload. The closest any
workload comes is the three stiff fixtures at second order, at 1.4x, 1.5x and 1.9x as binding gets
faster. The default there is `auto`: its explicit attempt is given up for its pace and `bdf` takes
over. Before that attempt was cut short (the eighth entry of the table above) it ran its whole
budget on every solve, and the Rosenbrock stepper was faster than the default on these three, at
0.89x, 0.75x and 0.56x ("After gate G5a", below, has the two side by side).

The stiff fixtures have three more things to report.

- Their tightest two rungs (`rtol` 1e-9 and 1e-10) exceed the Rosenbrock stepper's budget of 5,000
  steps per run, at every order and every speed.
- Their reference is the default at a tighter tolerance at three of the four orders, because
  `tsit45` exceeds its own step budget on a stiff model at every order but the first. There the
  default is measured against itself.
- At fourth order on the two faster ones the Rosenbrock stepper has no matched tolerance. At 1e-8,
  the tightest rung it finishes, its error is 1.9e-6 and 2.5e-6 where the default's is 7.4e-7 and
  8.0e-7. Those two cells are counted as outside the bar and shown as not measured; at the same
  tolerance the Rosenbrock stepper costs 11.2x and 8.2x there.

The default's fourth-order pass takes 2.0 to 2.2 s on the 36 subjects at every speed. Before the
exact Newton matrix of issue #270 (above) it exceeded its step budget on these subjects at every
speed.
<!-- r-precondition:end -->

### Step attempts by lane

`mantra_engine::step_trace::traced` collects, for every run of either Rosenbrock stepper, the
times the run wrote out and how many attempts (accepted and rejected) it had made when each was
covered. It is off unless a caller turns it on, and the steppers return the same bits either way
(the invariance gate of section 1). The counts are taken on the value pass at the default
tolerance.

<!-- generated:ode-gate-utilisation:begin -->
| Fixture | Lanes | Nodes of one subject, waiting at every record | Nodes of one subject, waiting at every run | Nodes of one subject, waiting at the end only | Subjects, waiting at every record | Subjects, waiting at every run | Subjects, waiting at the end only |
|---|---:|---:|---:|---:|---:|---:|---:|
| ferx mm_oral_ode | 2 | 1.00 | 1.00 | 1.00 | 0.91 | 0.95 | 0.95 |
| ferx mm_oral_ode | 4 | 0.99 | 1.00 | 1.00 | 0.87 | 0.94 | 0.94 |
| ferx mm_oral_ode | 8 | 0.99 | 1.00 | 1.00 | 0.82 | 0.92 | 0.92 |
| ferx warfarin_ode_laplace | 2 | 0.98 | 1.00 | 1.00 | 0.73 | 0.98 | 0.98 |
| ferx warfarin_ode_laplace | 4 | 0.96 | 1.00 | 1.00 | 0.65 | 0.98 | 0.98 |
| ferx warfarin_ode_laplace | 8 | 0.95 | 1.00 | 1.00 | 0.57 | 0.97 | 0.97 |
| ferx pkpd_two_endpoint | 2 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 |
| ferx pkpd_two_endpoint | 4 | 0.98 | 0.98 | 0.98 | 0.97 | 0.98 | 0.98 |
| ferx pkpd_two_endpoint | 8 | 0.98 | 0.98 | 0.98 | 0.97 | 0.97 | 0.97 |
| ferx tier0_random_slope | 2 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| ferx tier0_random_slope | 4 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| ferx tier0_random_slope | 8 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| quadrature cell | 2 | 0.94 | 0.95 | 0.95 | 0.76 | 0.83 | 0.83 |
| quadrature cell | 4 | 0.90 | 0.91 | 0.91 | 0.63 | 0.72 | 0.72 |
| quadrature cell | 8 | 0.85 | 0.88 | 0.88 | 0.52 | 0.68 | 0.68 |
| Michaelis-Menten oral, sparse | 2 | 0.99 | 0.99 | 0.99 | 0.94 | 0.98 | 0.98 |
| Michaelis-Menten oral, sparse | 4 | 0.98 | 0.99 | 0.99 | 0.90 | 0.95 | 0.95 |
| Michaelis-Menten oral, sparse | 8 | 0.98 | 0.99 | 0.99 | 0.86 | 0.92 | 0.92 |
| covariate | 2 | 0.97 | 0.97 | 0.97 | 0.86 | 0.86 | 0.86 |
| covariate | 4 | 0.93 | 0.94 | 0.94 | 0.76 | 0.76 | 0.76 |
| covariate | 8 | 0.93 | 0.94 | 0.94 | 0.67 | 0.67 | 0.67 |
| stiff binding | 2 | 0.97 | 0.97 | 0.97 | 0.77 | 0.84 | 0.84 |
| stiff binding | 4 | 0.94 | 0.95 | 0.95 | 0.56 | 0.66 | 0.66 |
| stiff binding | 8 | 0.91 | 0.94 | 0.94 | 0.46 | 0.60 | 0.60 |
| stiff binding, 8x | 2 | 0.96 | 0.97 | 0.97 | 0.71 | 0.81 | 0.81 |
| stiff binding, 8x | 4 | 0.93 | 0.96 | 0.96 | 0.51 | 0.60 | 0.60 |
| stiff binding, 8x | 8 | 0.90 | 0.93 | 0.93 | 0.40 | 0.56 | 0.56 |
| stiff binding, 64x | 2 | 0.96 | 0.97 | 0.97 | 0.64 | 0.77 | 0.77 |
| stiff binding, 64x | 4 | 0.93 | 0.96 | 0.96 | 0.44 | 0.56 | 0.56 |
| stiff binding, 64x | 8 | 0.90 | 0.93 | 0.93 | 0.36 | 0.53 | 0.53 |
<!-- generated:ode-gate-utilisation:end -->

<!-- r-utilisation:start -->
The nodes of one subject use 85% to 100% of their lane slots wherever the lanes wait: the nodes sit
within a few posterior standard deviations of one mode, and the curves they integrate are alike.
Subjects are less alike. Waiting at every record, as the lane loop does today, they use 36% to 100%;
waiting only where a run ends they use 53% to 100%. The low ends are the stiff fixtures at eight
lanes. *Inference, not measured:* their six dose levels put subjects of very different step counts
in one group.
<!-- r-utilisation:end -->

### One step size for every lane

`step_trace::under_shared_error` hands every attempt's error norm to a caller's function and
steps on what it returns. With one thread per lane and a function that waits for every lane's
norm, the production stage code takes the one step sequence a stacked system would. Two ways to
combine the norms: the root mean square over lanes, which is the stacked system's own norm and
lets one lane exceed its tolerance by up to `sqrt(L)`, and the largest, which holds every lane to
its tolerance. A group is measured only if its lanes share one schedule of runs and written times,
and counted only if every lane then made the same attempts as the others.

<!-- generated:ode-gate-lockstep:begin -->
| Fixture | Lanes | Nodes of one subject: stacked norm | Nodes: largest norm | Subjects: stacked norm | Subjects: largest norm |
|---|---:|---:|---:|---:|---:|
| ferx mm_oral_ode | 2 | 1.00x | 1.00x | 1.07x | 1.11x |
| ferx mm_oral_ode | 4 | 1.00x | 1.00x | 1.09x | 1.17x |
| ferx mm_oral_ode | 8 | 1.00x | 1.01x | 1.13x | 1.26x |
| ferx warfarin_ode_laplace | 2 | 1.00x | 1.02x | 1.28x | 1.38x |
| ferx warfarin_ode_laplace | 4 | 1.01x | 1.04x | 1.35x | 1.54x |
| ferx warfarin_ode_laplace | 8 | 1.01x | 1.05x | 1.48x | 1.79x |
| ferx pkpd_two_endpoint | 2 | 1.00x | 1.01x | 1.00x | 1.01x |
| ferx pkpd_two_endpoint | 4 | 1.00x | 1.02x | 1.00x | 1.02x |
| ferx pkpd_two_endpoint | 8 | 1.00x | 1.02x | 1.01x | 1.03x |
| ferx tier0_random_slope | 2 | 1.00x | 1.00x | 1.00x | 1.00x |
| ferx tier0_random_slope | 4 | 1.00x | 1.00x | 1.00x | 1.00x |
| ferx tier0_random_slope | 8 | 1.00x | 1.00x | 1.00x | 1.00x |
| quadrature cell | 2 | 1.02x | 1.07x | not on one schedule | not on one schedule |
| quadrature cell | 4 | 1.03x | 1.12x | not on one schedule | not on one schedule |
| quadrature cell | 8 | 1.05x | 1.17x | not on one schedule | not on one schedule |
| Michaelis-Menten oral, sparse | 2 | 1.00x | 1.02x | not on one schedule | not on one schedule |
| Michaelis-Menten oral, sparse | 4 | 1.01x | 1.04x | not on one schedule | not on one schedule |
| Michaelis-Menten oral, sparse | 8 | 1.01x | 1.04x | not on one schedule | not on one schedule |
| covariate | 2 | 1.00x | 1.04x | 1.09x | 1.17x |
| covariate | 4 | 1.01x | 1.07x | 1.16x | 1.32x |
| covariate | 8 | 1.01x | 1.07x | 1.24x | 1.51x |
| stiff binding | 2 | 1.01x | 1.05x | not on one schedule | not on one schedule |
| stiff binding | 4 | 1.01x | 1.09x | not on one schedule | not on one schedule |
| stiff binding | 8 | 1.02x | 1.13x | not on one schedule | not on one schedule |
| stiff binding, 8x | 2 | 1.02x (3 of 144 groups left step) | 1.07x (3 of 144 groups left step) | not on one schedule | not on one schedule |
| stiff binding, 8x | 4 | 1.02x (3 of 72 groups left step) | 1.12x (3 of 72 groups left step) | not on one schedule | not on one schedule |
| stiff binding, 8x | 8 | 1.03x (3 of 36 groups left step) | 1.17x (3 of 36 groups left step) | not on one schedule | not on one schedule |
| stiff binding, 64x | 2 | 1.05x | 1.15x | not on one schedule | not on one schedule |
| stiff binding, 64x | 4 | 1.05x (2 of 72 groups left step) | 1.21x (2 of 72 groups left step) | not on one schedule | not on one schedule |
| stiff binding, 64x | 8 | 1.05x (2 of 36 groups left step) | 1.27x (2 of 36 groups left step) | not on one schedule | not on one schedule |
<!-- generated:ode-gate-lockstep:end -->

<!-- r-lockstep:start -->
For the nodes of one subject the waste is at most 1.05x under the stacked norm, inside the ceiling
of 1.25x at every lane count. Under the largest norm it is at most 1.21x in every cell but one, the
64x stiff fixture at eight lanes, at 1.27x. Every group was on one schedule. Of the 1,568 groups, 13
did not stay in step, all on the two faster stiff fixtures: a lane did not finish under the shared
norm, or the lanes' attempts came apart. They are left out of the ratios and counted in the table.
For subjects the waste reaches 1.48x and 1.79x, and five of the ten fixtures have no group of
subjects on one schedule.
<!-- r-lockstep:end -->

### The right-hand side in lanes

A stage of the stepper is mostly evaluations of the model's compiled right-hand side, the tape.
`ExecutableModelPlan::ode_tape_forward_in_lanes` walks it on a lane carrier: arithmetic, `exp`,
`log` and a data-conditioned `select` have a lane form, and a tape with any other op is refused.
The scalar walk stops at an op that is not finite or is outside its domain and runs only the
branch a `select` takes; the lane walk carries on and returns the lanes that met no such op, and
an op in a branch a lane did not take never counts against it. Each lane of every slot holds the
scalar walk's bits, which the example checks before it times anything.

`sigma(L)` is the time of `L` scalar walks over the time of one walk on `L` lanes, the faster of
two scalar walks being the one compared: the walk the solvers call, and the lane source at one
lane. Value and first order are on the fixed-width first-order carrier (width zero for the value
alone), second order on the fixed-width second-order carrier, fourth order on the graded carrier
stored dense.

<!-- generated:ode-gate-tape:begin -->
| Fixture | Joint width | Value, 2 lanes | Value, 4 lanes | Value, 8 lanes | First order, 2 lanes | First order, 4 lanes | First order, 8 lanes | Second order, 2 lanes | Second order, 4 lanes | Second order, 8 lanes | Fourth order, 2 lanes | Fourth order, 4 lanes | Fourth order, 8 lanes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ferx mm_oral_ode | 6 | 1.63x | 2.39x | 2.92x | 1.15x | 1.43x | 0.99x | 1.39x | 1.41x | 1.36x | 1.65x | 2.12x | 2.51x |
| ferx warfarin_ode_laplace | 6 | 1.67x | 2.40x | 2.90x | 1.14x | 1.40x | 1.01x | 1.42x | 1.44x | 1.35x | 1.67x | 2.16x | 2.54x |
| ferx pkpd_two_endpoint | 4 | 1.67x | 2.62x | 3.24x | 1.20x | 1.98x | 1.41x | 1.74x | 1.15x | 1.21x | 1.62x | 2.17x | 2.77x |
| ferx tier0_random_slope | 2 | 1.77x | 2.91x | 4.74x | 1.70x | 2.38x | 2.47x | 1.45x | 1.74x | 1.26x | 1.46x | 2.70x | 4.31x |
| quadrature cell | 5 | 1.62x | 2.54x | 2.98x | 1.42x | 1.79x | 1.24x | 1.74x | 1.65x | 1.48x | 1.60x | 2.12x | 2.55x |
| Michaelis-Menten oral, sparse | 5 | 1.77x | 2.72x | 3.29x | 1.40x | 1.69x | 1.19x | 1.70x | 1.63x | 1.50x | 1.59x | 2.14x | 2.59x |
| covariate | 4 | 1.60x | 2.63x | 3.66x | 1.38x | 2.14x | 1.72x | 1.65x | 1.15x | 1.20x | 1.71x | 2.32x | 2.89x |
| stiff binding | 8 | 1.71x | 2.57x | 3.34x | 1.23x | 1.62x | 0.58x | 1.37x | 1.10x | 1.01x | 1.70x | 2.12x | 2.51x |
| stiff binding, 8x | 8 | 1.75x | 2.57x | 3.32x | 1.23x | 1.63x | 0.58x | 1.41x | 1.21x | 1.04x | 1.70x | 2.12x | 2.52x |
| stiff binding, 64x | 8 | 1.73x | 2.58x | 3.33x | 1.23x | 1.62x | 0.58x | 1.41x | 1.21x | 1.02x | 1.70x | 2.11x | 2.50x |
<!-- generated:ode-gate-tape:end -->

<!-- r-tape:start -->
All ten tapes have a lane form. The value alone and the fourth-order carrier gain the most (2.4x to
2.9x and 2.1x to 2.7x at four lanes); the second-order carrier gains 1.0x to 1.7x and does not grow
with the lane count, and the first-order carrier falls back at eight lanes. This is the tape and
nothing else: a stage's linear solve is left out, and stage 4 measured a solve with per-lane
pivoting on the second-order carrier as slower in lanes than out (section 11).
<!-- r-tape:end -->

### The rule against the measurement

<!-- generated:ode-gate-rule:begin -->
| Pass | Lanes | Fixtures within 1.25x | Median utilisation (floor 0.7) | Fixtures with speedup x utilisation at or above 1.5 | Lanes against the scalar default: median (range) | Fixtures where lanes reach the default | Rule |
|---|---:|---:|---:|---:|---:|---:|---|
| Value | 2 | 1 of 10 | 0.97 | 10 of 10 | 0.48x (0.27x to 9.23x) | 1 of 10 | no go |
| Value | 4 | 1 of 10 | 0.95 | 10 of 10 | 0.69x (0.41x to 15.23x) | 2 of 10 | no go |
| Value | 8 | 1 of 10 | 0.94 | 10 of 10 | 0.82x (0.51x to 24.79x) | 3 of 10 | no go |
| First order | 2 | 1 of 10 | 0.97 | 1 of 10 | 0.27x (0.16x to 7.61x) | 1 of 10 | no go |
| First order | 4 | 1 of 10 | 0.95 | 8 of 10 | 0.34x (0.21x to 10.65x) | 1 of 10 | no go |
| First order | 8 | 1 of 10 | 0.94 | 2 of 10 | 0.21x (0.07x to 11.04x) | 1 of 10 | no go |
| Second order | 2 | 0 of 10 | 0.97 | 4 of 10 | 0.14x (0.05x to 1.09x) | 1 of 10 | no go |
| Second order | 4 | 0 of 10 | 0.95 | 2 of 10 | 0.13x (0.05x to 1.32x) | 1 of 10 | no go |
| Second order | 8 | 0 of 10 | 0.94 | 0 of 10 | 0.12x (0.04x to 0.95x) | 0 of 10 | no go |
| Fourth order | 2 | 1 of 10 (2 not measured) | 0.97 | 8 of 10 | 0.22x (0.14x to 3.96x) | 1 of 8 | no go |
| Fourth order | 4 | 1 of 10 (2 not measured) | 0.95 | 10 of 10 | 0.30x (0.17x to 7.30x) | 1 of 8 | no go |
| Fourth order | 8 | 1 of 10 (2 not measured) | 0.94 | 10 of 10 | 0.36x (0.20x to 11.67x) | 1 of 8 | no go |

**The rule says no go at every pass order and lane count**, and the precondition is the part that fails.

![The ODE gate](assets/execution_ode_gate.svg)
<!-- generated:ode-gate-rule:end -->

`Lanes against the scalar default` is `sigma(L) * U` over the precondition ratio: what a lane
pass of the Rosenbrock stepper would be against the scalar pass a caller runs today, taking the
tape's speedup for the whole stage. It is an upper estimate for that reason.

<!-- r-rule:start -->
- **The precondition fails.** It holds on one of ten fixtures at value, first and fourth order and
  on none at second order. Reading "holds" as two thirds of the fixtures, or as all of them, gives
  the same answer.
- **Utilisation passes** with room: its median is 0.94 to 0.97 against a floor of 0.70.
- **`sigma(L) * U` passes at value order** at every lane count, **at fourth order** (eight of ten
  fixtures at two lanes, ten of ten at four and eight) and at first order with four lanes; it does
  not at second order.
- **Lanes do not make up the difference.** The median fixture's lane pass would run at 0.82x the
  scalar default at value order with eight lanes, and at 0.12x to 0.36x for the passes above it.
  Apart from the one-step fixture, the estimate is above one in three places, none at second order:
  `covariate` at value order with eight lanes, at 1.11x; `ferx pkpd_two_endpoint` at value order
  with four lanes, at 1.24x; `ferx pkpd_two_endpoint` at value order with eight lanes, at 1.53x.
- **Lockstep passes its own ceiling** for the nodes of one subject in every cell but one (above). It
  is the same stepper, so it starts from the same precondition.
<!-- r-rule:end -->

### The device boundary

The plan asks for this verdict apart from the CPU one. What the measurement supports:

<!-- r-device-boundary:start -->
- The right-hand side lowers to lanes with the scalar walk's bits, for all ten fixtures.
- The nodes of one subject are on one schedule of runs and written times in every group measured
  (1,568 groups), so their event semantics are one stream's and only the step size differs by lane.
- With a step size per lane, 85% or more of the lane slots do work.
- The stepper a device would run is the Rosenbrock one, and it does 2.1x to 30x the work of the CPU
  default for the same accuracy on the fixtures that are not stiff. A device has to be that much
  faster per lane step before it is level.
<!-- r-device-boundary:end -->

So the pieces a device backend needs exist in a lowerable form, and the cost of the only stepper
that can be lowered is what stands between that and a gain. On the CPU the subject-local path
stays the path.

### What was built to measure this

- `mantra_engine::step_trace` (public, off by default): the trace and the shared error norm, read
  at one place in each Rosenbrock stepper.
- `mantra_model::lanes::tape` and `ExecutableModelPlan::{ode_tape_forward_in_lanes,
  ode_tape_has_a_lane_form, ode_tape_output_slots}`. No production path calls the lane walk.
- `crates/mantra-fit/examples/execution_ode_gate.rs` and `just execution-ode-gate`.
- The stiff fixtures and the designs they replaced (`validation/execution/fixtures/stiff_binding*`),
  with `validation/scripts/execution_stiff_fixture.py` and `just execution-stiff-fixture`.

| Property | Test |
|---|---|
| Each lane of the lane tape walk holds the scalar walk's bits, on the first-order, second-order and fourth-order carriers, with lanes on both sides of a `select`, all on one side, and all on the other | `lanes::tape_tests::each_lane_of_the_tape_walk_is_the_scalar_tape_walk` |
| The lanes the walk returns as sound are the lanes the scalar walk finishes: a logarithm outside its domain, an overflow that is no domain error, a division by zero, and a logarithm in a branch the lane did not take | the same test |
| One lane through the lane source is the scalar walk | the same test |
| A tape op with no lane form is refused | `lanes::tape_tests::a_tape_op_with_no_lane_form_is_refused` |
| A trace holds every attempt of every run at the times it wrote out, for both steppers, and agrees with the steppers' own counters | `tests/step_trace.rs::a_trace_holds_every_attempt_of_every_run_at_the_times_it_wrote_out` |
| A run's own norm handed back changes no bit and no attempt; a norm of zero makes every run one accepted attempt; a larger norm makes more attempts; nothing is shared after the call | `tests/step_trace.rs::a_shared_error_norm_steers_every_attempt_and_a_runs_own_changes_nothing` |
| A trace or a sharing inside another gives way to the outer one when it returns | `step_trace::tests` |

Twenty-four mutants of the three were applied one at a time and each fails a test named above:
in the tape walk, a `select` keeping the other branch, either all-agree path taking the wrong
branch, a reversed comparison, an untaken branch counting against a lane, a taken branch not
counting, a non-finite op or a domain error counted as sound, the logarithm's mask not inverted,
a sum or a product folded from the far end, a negation without its sign, a reversed subtraction
and `sqrt` claimed to have a lane form; in the steppers, either one not reading the shared norm,
either one counting accepted attempts only, and either one swapping accepted and rejected; in
the trace, a shared norm ignored, a sharing that outlives its call, an inner sharing that ends
the outer one, and an inner trace that drops the outer one.

<!-- r-thirteen:start -->
The lockstep exchange in the example is not unit tested. Its result is counted only when every lane
reports the same attempts at every record as the others and the number of rounds equals that count,
and a group that fails either is reported, not dropped. Thirteen of 1,568 did, on the two faster
stiff fixtures.
<!-- r-thirteen:end -->

### After gate G5a: what was measured more

At gate G5a the user asked for three things before deciding: make the scalar Rosenbrock stepper
cheaper where it was plainly wasteful, add stiff fixtures, and measure again. Every table of this
section is that second measurement. What changed between the two:

- **Stiff fixtures.** One became three, on a design their data sets support (above).
- **The Rosenbrock jet stepper resolves its right-hand side's leaves once per drive** (commit
  `61f9006e`). A stage evaluates the right-hand side once and once more per compartment for its
  Jacobian, and each evaluation used to build an id-keyed map of the state and compare leaf
  names through the tape. Two fits run under it at every derivative order took less processor
  time and wrote the same reports, byte for byte (the times are in History, `5027b043`).
- **The default changed too**, under issue #270: the fourth-order solve's exact Newton matrix,
  and the second-order default's explicit attempt cut short on a stiff model.

<!-- generated:ode-gate-since:begin -->
| Pass | Default pass, time after over before: median (range) | Rosenbrock pass at the default tolerance, time after over before: median (range) | Rosenbrock / default at the same accuracy, fixtures not stiff: before | after | Stiff fixtures: before | after |
|---|---:|---:|---:|---:|---:|---:|
| Value | 1.00x (0.91x to 1.02x) | 1.00x (0.97x to 1.03x) | 1.9x to 6.2x | 2.1x to 6.3x | 3.5x to 6.2x | 3.5x to 5.8x |
| First order | 1.00x (0.97x to 1.07x) | 0.87x (0.81x to 0.90x) | 3.2x to 7.2x | 2.8x to 6.1x | 4.6x to 8.3x | 4.1x to 7.3x |
| Second order | 0.99x (0.28x to 1.00x) | 0.92x (0.87x to 0.95x) | 10.2x to 33.7x | 9.2x to 30.3x | 0.6x to 0.9x | 1.4x to 1.9x |
| Fourth order | 1.00x (0.98x to 1.01x) | 0.94x (0.91x to 0.99x) | 4.4x to 12.1x | 4.0x to 11.5x | 11.7x to 11.7x | 11.6x to 11.6x |
<!-- generated:ode-gate-since:end -->

<!-- r-since:start -->
- **The Rosenbrock stepper's passes take 13%, 8% and 6% less time** at first, second and fourth
  order (medians). Value order is another stepper (`rodas4`), which this did not touch.
- **The default's second-order pass on the stiff fixtures takes 0.28 to 0.61 times what it took.**
  So the three cells in which the Rosenbrock stepper had been inside the bar, because the default
  was wasting its explicit attempt, are outside it now, at 1.4x to 1.9x.
- **Nothing crosses the bar the other way.** The precondition holds on the one-step fixture at three
  orders and on no workload at any.
<!-- r-since:end -->

**What is left in the Rosenbrock stepper** (one profile of one fit, History, `5027b043`): the jet
arithmetic of the tape, and a large share of its samples in allocating, freeing and copying. It
runs on the heap-backed carriers, where the default's passes run on fixed-width ones. A
fixed-width carrier for it is the next candidate and is not a small change. It could at most
halve the stepper's time, which would not bring the ratios above inside 1.25x.

**The decision (gate G5a, 2026-10-09): no go.** With this table in hand the user decided that
no ODE lanes are built.

- The measurement ships as it stands, with its hooks (`step_trace`, the lane walk of the tape).
- The subject-local path is the declared device boundary for `generic_ode`: a backend is handed
  one subject's solve, not a lane of one.
- What a device stepper would need exists in a lowerable form and is listed under "The device
  boundary" above: the right-hand side in lanes, a step size per lane, and a stepper that costs
  several times the CPU default's work at the same accuracy (the range is under "The device
  boundary" above).
- One shared step size (lockstep) was kept as a candidate for the relaxed mode at the first
  step of this gate. It is not carried further: the relaxed mode's one measured sub-gate is
  tree reductions (stage 7), and lockstep starts from the same failed precondition.

### Limits

<!-- r-ode-limits:start -->
- `sigma(L)` is the tape alone, on carriers stored dense at fourth order where the production pass
  uses a graded one, with states seeded dense in every coordinate.
- Step attempts are from the value pass; the jet stepper's differ by up to 14% on these fixtures.
- The random-effect lanes are quadrature nodes at three per dimension. Mixture classes and wider
  grids are not measured.
- Ten fixtures of 8 to 60 subjects, three of them one stiff model at three binding speeds, one
  machine.
- The matched tolerance is a rung of a ladder a decade apart, so a matched ratio is good to about
  the cost of half a decade of tolerance.
- The stiff fixtures' value, second-order and fourth-order references are the default at a tighter
  tolerance, the only tight solve that finished: there the default is measured against itself.
- Two of the ten fixtures have no matched ratio at fourth order, and thirteen lockstep groups are
  left out (both above).
- The stiff fixtures are one model. Its stiffness runs from a fast rate of 200 to one of 12,800
  against a slow rate of 0.05; no other stiff mechanism is measured.
<!-- r-ode-limits:end -->

## 13. Stage 7: the sweep again, the relaxed mode and the batch boundary

The last stage measures where the work of the earlier ones left the stage-0 workload, delivers
the relaxed numerical mode as a declared tolerance with one measured sub-gate, and fixes the
boundary a device backend would implement. The contract itself is
[`docs/execution-contract.md`](../../docs/execution-contract.md); this section is its evidence.

### The stage-0 sweep on today's tree

The run of section 3 again: one evaluation and one exact closure of the population objective on
seeded cohorts of 300, 1,000 and 10,000 subjects, at every thread count, with every pass per
subject and with passes in four lanes. Within a numerical mode every thread count and both lane
settings return the same bits, or the run fails.

<!-- generated:scaling-now-summary:begin -->
| Subjects | One thread, now against stage 0 | One thread, in lanes | Widest, now against stage 0 | Widest, in lanes | Share of the ceiling reached at the widest count, stage 0 | now |
|---:|---:|---:|---:|---:|---:|---:|
| 300 | 2.95x | 5.02x | 2.20x | 3.45x | 92% | 68% |
| 1,000 | 2.95x | 4.97x | 2.65x | 3.68x | 95% | 86% |
| 10,000 | 2.87x | 4.82x | 2.30x | 3.49x | 93% | 75% |
<!-- generated:scaling-now-summary:end -->

<!-- r-sweep:start -->
On one thread the closure takes about a third of what it took at stage 0 (2.87x to 2.95x faster),
and a fifth with its passes in four lanes (4.82x to 5.02x). At fourteen threads it is 2.20x to 2.65x
faster per subject and 3.45x to 3.68x in lanes: the 10,000-subject closure takes 2.7 s, or 1.8 s in
lanes, where it took 6.3 s. One evaluation of the objective is 5.0x to 5.1x faster on one thread
(12.39 s to 2.48 s on 10,000 subjects); lanes do not change it, because no value pass is taken in
lanes.

The same closure scales less far across threads than it did: 6.8x to 8.6x over one thread at
fourteen, where stage 0 reached 9.2x to 9.5x. The machine's own ceiling was measured at 10.0x in
this run, so stage 0's 9.2x to 9.5x is 92% to 95% of it (the table above) and the closure now
reaches 68% to 86%; against the ceiling stage 0 measured for itself, 10.9x, stage 0 reached 85% to
88%. The scheduling ceiling from per-subject costs is 13.8x or more at fourteen threads, so the
order tasks are handed out in is not the limit. What does limit it was not measured. An inference,
not a measurement: a pass that takes a third of the time leaves a larger share to what does not
divide among threads. The table:
<!-- r-sweep:end -->

<!-- generated:scaling-now:begin -->
| Subjects | Threads | Closure at stage 0 (s) | Now (s) | Now against stage 0 | Now, 4 lanes (s) | Lanes against per subject | Lanes against stage 0 | Speedup over one thread now | Of this machine's ceiling | Scheduling ceiling from per-subject costs | Evaluation at stage 0 (s) | Evaluation now (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 300 | 1 | 1.770 | 0.599 | 2.95x | 0.353 | 1.70x | 5.02x | 1.00x | 100% | 1.00x | 0.370 | 0.073 |
| 300 | 2 | 0.976 | 0.345 | 2.83x | 0.198 | 1.74x | 4.93x | 1.74x | 88% | 2.00x | 0.209 | 0.042 |
| 300 | 4 | 0.530 | 0.194 | 2.73x | 0.110 | 1.77x | 4.82x | 3.09x | 80% | 4.00x | 0.110 | 0.023 |
| 300 | 8 | 0.265 | 0.096 | 2.75x | 0.065 | 1.48x | 4.06x | 6.21x | 82% | 7.95x | 0.056 | 0.011 |
| 300 | 14 | 0.192 | 0.088 | 2.20x | 0.056 | 1.57x | 3.45x | 6.84x | 68% | 13.82x | 0.042 | 0.010 |
| 1,000 | 1 | 5.910 | 2.001 | 2.95x | 1.188 | 1.68x | 4.97x | 1.00x | 100% | 1.00x | 1.228 | 0.242 |
| 1,000 | 2 | 3.241 | 1.087 | 2.98x | 0.661 | 1.65x | 4.90x | 1.84x | 93% | 2.00x | 0.701 | 0.141 |
| 1,000 | 4 | 1.622 | 0.545 | 2.98x | 0.362 | 1.51x | 4.48x | 3.67x | 96% | 4.00x | 0.324 | 0.074 |
| 1,000 | 8 | 0.935 | 0.290 | 3.23x | 0.207 | 1.40x | 4.52x | 6.91x | 91% | 8.00x | 0.184 | 0.035 |
| 1,000 | 14 | 0.619 | 0.233 | 2.65x | 0.168 | 1.39x | 3.68x | 8.57x | 86% | 13.95x | 0.138 | 0.027 |
| 10,000 | 1 | 58.773 | 20.476 | 2.87x | 12.196 | 1.68x | 4.82x | 1.00x | 100% | 1.00x | 12.390 | 2.484 |
| 10,000 | 2 | 32.374 | 11.390 | 2.84x | 6.843 | 1.66x | 4.73x | 1.80x | 91% | 2.00x | 7.109 | 1.484 |
| 10,000 | 4 | 17.471 | 5.716 | 3.06x | 3.745 | 1.53x | 4.67x | 3.58x | 93% | 4.00x | 3.637 | 0.667 |
| 10,000 | 8 | 8.481 | 3.163 | 2.68x | 2.214 | 1.43x | 3.83x | 6.47x | 86% | 8.00x | 1.766 | 0.356 |
| 10,000 | 14 | 6.276 | 2.726 | 2.30x | 1.797 | 1.52x | 3.49x | 7.51x | 75% | 14.00x | 1.368 | 0.293 |

![Scaling now](assets/execution_scaling_now.svg)
<!-- generated:scaling-now:end -->

### The relaxed numerical mode

`RuntimePolicy.execution.numerical_mode = relaxed` (`mantra fit --numerical-mode relaxed`) sums
the population objective and its exact derivatives over subjects as a fixed pairwise tree
(adjacent pairs, level by level, an unpaired last term carried up) where the strict mode folds
from the left. One function takes both orders, `mantra_exec::reduce::Accumulator`, and every sum
that follows the mode goes through it. Nothing inside a subject changes, so the per-subject terms
of the two modes are the same bits; the run below fails if one is not.

**At fixed parameters**, on the cohorts of the sweep:

<!-- generated:relaxed-fixed:begin -->
| Subjects | Quantity | Entries | Largest difference, relaxed against strict, relative to the largest entry | The same in representable numbers | Strict: representable numbers from the exact sum | Relaxed | Entries with other bits |
|---:|---|---:|---:|---:|---:|---:|---:|
| 300 | objective | 1 | 1.9e-16 | 1 | 2 | 1 | 120 of 133 |
| 300 | gradient | 11 | 1.4e-15 | 8 | 7 | 2 |  |
| 300 | hessian | 121 | 5.8e-16 | 141 | 99 | 42 |  |
| 1,000 | objective | 1 | 8.0e-16 | 7 | 8 | 1 | 127 of 133 |
| 1,000 | gradient | 11 | 1.6e-15 | 13 | 14 | 1 |  |
| 1,000 | hessian | 121 | 1.0e-15 | 24 | 23 | 4 |  |
| 10,000 | objective | 1 | 4.3e-15 | 24 | 24 | 0 | 127 of 133 |
| 10,000 | gradient | 11 | 6.2e-15 | 87 | 88 | 1 |  |
| 10,000 | hessian | 121 | 5.1e-15 | 959 | 973 | 22 |  |

![The relaxed mode](assets/execution_relaxed.svg)
<!-- generated:relaxed-fixed:end -->

The first two numeric columns say how far apart the two modes are. The next two say how far
each is from the exactly rounded sum of the same per-subject terms (Shewchuk's exact summation,
in the example), for the entry where that is largest, counted in that entry's own spacing.

<!-- r-relaxed-fixed:start -->
- The two modes differ in 120 to 127 of the 133 entries and by at most `6.2e-15` of the largest
  entry of a quantity.
- The tree is the closer of the two to the exact sum at every size. At 10,000 subjects the strict
  objective is 24 representable numbers from it and the relaxed objective is the exact sum; the
  gradient's worst entry is 88 away against 1, and the Hessian's 973 against 22.
- The strict objective's distance grows with the cohort (2, 8, 24) and the relaxed one's does not
  (1, 1, 0), which is the textbook behaviour of the two orders.
- The Hessian's counts are the largest and are not ordered by cohort size. They are counts of the
  worst entry in its own spacing, so an entry whose terms nearly cancel would dominate them; that is
  the likely reason and was not checked entry by entry.
<!-- r-relaxed-fixed:end -->

**What it costs.** The closure of the sweep, with every pass per subject:

<!-- generated:relaxed-cost:begin -->
| Subjects | Closure on one thread, strict (s) | relaxed (s) | Widest count, strict (s) | relaxed (s) | Relaxed over strict, every thread count |
|---:|---:|---:|---:|---:|---:|
| 300 | 0.599 | 0.601 | 0.088 | 0.075 | 0.86x to 1.00x |
| 1,000 | 2.001 | 2.000 | 0.233 | 0.234 | 1.00x to 1.10x |
| 10,000 | 20.476 | 20.433 | 2.726 | 2.439 | 0.89x to 1.00x |
<!-- generated:relaxed-cost:end -->

<!-- r-relaxed-cost:start -->
No cost this measurement resolves: between 0.86x and 1.10x over the fifteen cells, each a median of
three. The sum is a few thousand additions beside a closure.
<!-- r-relaxed-cost:end -->

**At fit level.** Each case is fitted in both modes from the same start, at most 300 iterations,
and the relaxed fit is repeated at two threads, where it must be the same bytes:

<!-- generated:relaxed-fits:begin -->
| Case | Optimizer | Converged | Iterations: strict / relaxed / strict from the moved start | Objective, relaxed against strict | Largest relative difference of an estimate, relaxed against strict | strict from the moved start against strict | Traces part at iteration: relaxed | moved start |
|---|---|---|---:|---:|---:|---:|---:|---:|
| one compartment, 8 subjects | Rtr | yes | 7 / 7 / 7 | 3.6e-14 | 9.5e-15 | 8.5e-15 | never | never |
| one compartment, 8 subjects | Bfgs | yes | 25 / 25 / 25 | 1.4e-14 | 8.3e-14 | 1.8e-14 | never | never |
| one compartment, 8 subjects | Lbfgs | yes | 33 / 33 / 33 | 2.1e-14 | 2.1e-13 | 1.8e-13 | never | never |
| one compartment, 8 subjects | Rbfgs | yes | 20 / 20 / 20 | 7.1e-15 | 1.1e-13 | 7.3e-14 | never | never |
| one compartment, 8 subjects | NaturalGradient | no | 300 / 300 / 300 | 7.1e-15 | 5.8e-15 | 1.1e-14 | never | never |
| one compartment, 8 subjects | Fisher | no | 300 / 300 / 300 | 7.1e-15 | 3.8e-15 | 1.3e-14 | never | never |
| one compartment, 8 subjects | Euclidean | no | 300 / 300 / 300 | 1.4e-14 | 9.3e-15 | 9.7e-15 | never | never |
| one compartment, 8 subjects | JointSimultaneous | yes | 13 / 13 / 13 | 0 | 0 | 6.0e-13 | never | never |
| one compartment, 8 subjects, three quadrature nodes | Rtr | yes | 7 / 7 / 7 | 7.1e-15 | 6.4e-15 | 1.3e-14 | never | never |
| one compartment, 8 subjects, three quadrature nodes | Bfgs | yes | 24 / 24 / 24 | 0 | 5.0e-15 | 5.6e-15 | never | never |
| no covariate, 48 subjects | Rtr | yes | 6 / 6 / 6 | 2.5e-14 | 7.2e-16 | 2.9e-15 | never | never |
| covariate model, 60 subjects | Rtr | yes | 11 / 11 / 11 | 8.0e-15 | 2.4e-15 | 1.6e-14 | never | never |
| no covariate, 48 subjects | Lbfgs | yes | 42 / 42 / 42 | 4.6e-14 | 1.1e-12 | 7.2e-13 | never | never |
| covariate model, 60 subjects | Lbfgs | yes | 32 / 32 / 32 | 1.1e-11 | 4.1e-12 | 9.0e-12 | never | never |
| two-class mixture, 10 subjects, fixed weights, classes start apart | Rtr | no | 84 / 78 / 79 | 2.2e-6 | 6.2e-4 | 9.0e-4 | 10 | 11 |
| two-class mixture, 10 subjects, fitted weights, classes start apart | Rtr | yes | 33 / 31 / 31 | 1.0e-8 | 2.2e-4 | 2.0e-4 | 7 | 7 |
| two-class mixture, 10 subjects, fixed weights, classes start the same | Rtr | no | 72 / 109 / 73 | 7.7e0 | 1.2e0 | 1.2e0 | 2 | 1 |
| two-class mixture, 10 subjects, fitted weights, classes start the same | Rtr | yes | 44 / 47 / 42 | 5.2e-9 | 3.3e-4 | 2.1e-4 | 3 | 3 |
| pooled design, 300 subjects | Rtr | yes | 23 / 23 / 23 | 1.1e-12 | 1.5e-14 | 2.0e-14 | never | never |
| pooled design, 1,000 subjects | Rtr | yes | 15 / 15 / 15 | 7.5e-11 | 3.6e-13 | 3.6e-13 | 9 | 9 |
<!-- generated:relaxed-fits:end -->

The last two pairs of columns hold the control. Beside each relaxed fit is the strict fit again
from a start whose first fixed-effect coordinate is moved by four units in its last place. What
that does to a fit is what rounding does to it.

<!-- r-relaxed-fits:start -->
- **Sixteen of the twenty fits are the same fit in both modes, to rounding.** The same number of
  iterations, estimates within `4.1e-12` of each other and objectives within `7.5e-11`. The moved
  start does the same to them (at most `9.0e-12`). Three of these are first-order optimizers that
  stop at the 300-iteration cap in every run; a relaxed fit that does not converge is still its
  strict fit's twin there.
- **The joint simultaneous optimizer's relaxed fit is its strict fit bit for bit.** It takes its
  steps from sums of its own, which are left folds in both modes (the table above).
- **The four mixture fits end elsewhere, and the moved start sends them as far.** Their traces part
  from the strict fit's between iterations 2 and 10 and their estimates end `2.2e-4` to `1.2e0`
  apart, relative to each estimate. The strict fit from the moved start parts at the same iterations
  (1 to 11) and ends `2.0e-4` to `1.2e0` away. These are ten subjects with three random effects
  each, and these fits amplify a change in the last bit, whatever makes it.
- **The two mixture fits that converge do so in every run**, to objectives `1.0e-8` and `5.2e-9`
  apart between the modes. The two with fixed weights converge in no run. From the start where the
  two classes are the same, the strict run stops after 72 iterations and the relaxed one after 109,
  7.7 apart in objective.
<!-- r-relaxed-fits:end -->

So the relaxed mode does to a fit what any change in a last bit does. Where a fit's path is
stable that is nothing a reader would see. Where it is not, the relaxed fit is another run of
the same optimizer on the same objective and is not the strict fit; the control is how to tell
which case a fit is in.

**The tolerance this declares** (also `docs/execution-contract.md`, 2.2):

<!-- generated:relaxed-tolerance:begin -->
- **At fixed parameters** the relaxed objective, gradient and Hessian are within `1e-12` of the strict ones, relative to the largest entry of each. Measured: at most `6.2e-15` over cohorts of 300, 1,000 and 10,000 subjects.
- **Two fits that converge end at the same objective** to `1e-6` (absolute, in units of the objective). Measured: at most `1.0e-8` over the 15 of 20 audited fits that converge. None converges in one mode and not in the other.
- **A relaxed fit's estimates are as far from the strict fit's as rounding puts them, and no farther.** The reference is the strict fit again from a start whose first coordinate is moved by four units in its last place: a relaxed fit is held to 10 times that fit's distance from the strict one, or `1e-10`. Measured: on 16 of 20 fits the relaxed estimates are within `4.1e-12` of the strict ones, relative to each estimate; on the other 4, which are fits the moved start also sends elsewhere, between `2.2e-4` and `1.2e0`.
- **A relaxed result is the same bits at every thread count and lane count**: the sweep and the fits fail otherwise.

`validation/scripts/execution_evidence.py` fails if a measurement is outside any of these.
<!-- generated:relaxed-tolerance:end -->

**Which sums take the declared order.** Every one of them is handed
`policy.execution.reduction()` and goes through the accumulator:

| Sum over subjects | File (under `crates/`) | Function |
|---|---|---|
| objective value | `mantra-engine/src/lib.rs` | `evaluate_population_with_predicted_seed`, on its fail-fast path and on the one that keeps failed subjects |
| objective value under quadrature | `mantra-engine/src/agq.rs` | `evaluate_population_with_approximation_and_mixture_cache` |
| gradient and Hessian of the conditional term | `mantra-information/src/population_conditional_nll_closure.rs` | `population_conditional_nll_implicit_function_theorem_closure` |
| gradient and Hessian, dense closure | the same file | `population_laplace_nll_implicit_function_theorem_closure_subject_level_cached`, which every closure entry point ends in |
| gradient, stop-gradient and mode correction, adjoint | the same file | `assemble_population_laplace_adjoint_gradient`, for one population and for a batch of them |
| observed Hessian report | `mantra-information/src/lib.rs` | `population_observed_hessian_decomposition` |
| Hessian-vector product and log-determinant trace | `mantra-information/src/laplace_hessian_vector.rs` | `apply_with_logdet_directional_trace`, `apply_joint_closure_order` |
| quadrature closure: objective, gradient, Hessian | `mantra-information/src/agq_closure.rs` | `population_agq_nll_closure_cached` |
| mixture closure: gradient, Hessian, the weight blocks, each class's share | `mantra-information/src/mixture_information.rs` | `assemble_population_mixture_closure`, `aggregate_gradient_only` |
| mixture Hessian-vector product and weight block | `mantra-information/src/mixture_hessian_vector.rs` | `PopulationMixtureLaplaceHessianVectorOperator::new`, `apply` |
| objective over the subjects two evaluations share | `mantra-fit/src/acceptance.rs`, `run_context.rs` | `is_step_acceptable_armijo`, `common_subject_objectives`, `reduction_on_surviving_subjects` |

**Which sums are a left fold in both modes.** They are written as they were, each its own loop,
and the relaxed mode does not reach them. A survey of the seven numerical crates found about a
hundred sums over a population axis; these are the ones outside the table above, by what they are:

| What | Where | Why it is left |
|---|---|---|
| sums inside one subject: records, occasions, quadrature nodes, mixture classes | the kernels; `mantra-engine/src/agq.rs` `evaluate_subject_agq` and `mantra-information/src/agq_closure.rs` `agq_closure_without_omega_reads` (nodes, a running log-sum-exp); `mantra-engine/src/lib.rs` `combine_mixture_classes` and `mantra-information/src/mixture_information.rs` `subject_mixture_closure` (classes) | they are the unit's kernel, which the two modes share bit for bit. The node sum is a left fold whose state is rescaled as its maximum grows; it has no merge of two partial sums, so a tree over nodes needs a second form of it |
| members of one group's joint system | `mantra-engine/src/group_execution.rs`, `group_chain_execution.rs`, `group_occasion_execution.rs`: `*_full_joint_gradient_hessian` | inside one unit of the group axis |
| occasion-structured populations | `mantra-engine/src/occasion_population.rs` `evaluate_population_occasion_aware_with_cache`; `mantra-information/src/occasion_population_closure.rs` `assemble_occasion_population_closure`; `occasion_information.rs`; `mantra-fit/src/occasion_fit.rs` `derivatives_at` | the engine's occasion evaluator takes settings of its own with no numerical mode in them (33 construction sites); not extended |
| group-structured populations | `mantra-information/src/group_population_closure.rs`, `group_chain_population_closure.rs`, `group_occasion_population_closure.rs`: `assemble_*`; the three `*_information.rs`; `mantra-fit/src/group_fit.rs`, `group_chain_fit.rs`, `group_occasion_fit.rs`, `geometric_uncertainty_group*.rs` | not extended; the three `assemble_*` functions take no policy |
| the estimate of carry-over error that decides which subjects are run again | `mantra-engine/src/occasion_population.rs` `population_carry_over_error` | it feeds a threshold, so a last bit could change which subjects are rerun |
| information matrices and fit metrics | `mantra-information/src/lib.rs`: `weighted_jacobian`, `subject_score_outer_product_decomposition`, the Omega and residual `expected_information_*_impl`; `matrix_free.rs`; `monte_carlo.rs`; `mantra-fit/src/metric_blocks.rs` `empirical_score_*_metric` | a metric steers a fit's path and not its optimum. `expected_fim_eta_zero` and `conditional_gauss_newton_at_modes` are public and take no runtime policy |
| the joint simultaneous optimizer's merit, gradient and arrow system | `mantra-fit/src/joint_simultaneous.rs` | not extended. Its objective evaluations take the declared order, so a relaxed fit with it mixes the two; it is in the fit table below for that reason |
| statistics over draws and replicates | `mantra-fit/src/sir.rs`, `uncertainty.rs`, `geometric_uncertainty.rs`; `mantra-information/src/monte_carlo.rs` `monte_carlo_expected_fim_with_scores`; `mantra-engine` diagnostics | means, variances and the cumulative scans that pick resampled draws; not population objectives |
| adequacy and decision summaries | `mantra-geometry/src/laplace_adequacy.rs`; `mantra-design` | reports and losses, not population objectives |

Extending the mode to one of these is handing the site the accumulator and the policy's order;
the two structured families also need the order carried in their settings.

**What is tested.**

| Property | Where it is tested | Control |
|---|---|---|
| A left fold is the loop it replaced, and a tree is adjacent pairs level by level, for 0 to 131 terms | `mantra-exec`: `reduce::tests::a_left_fold_is_the_loop_it_replaces_and_a_tree_is_the_tree_as_defined` | the tree is checked against a level-by-level sum written in the test, not against the accumulator; on these terms the two orders differ for more than 100 of the 132 counts |
| A vector or a matrix is summed entry by entry in the same order, whether the term is handed over or written into the buffer | the same module, `a_vector_or_a_matrix_is_summed_entry_by_entry_in_the_same_order` | each entry is compared with the scalar sum of that entry's terms |
| A tree is closer to the exact sum than a left fold of a million like terms | the same module | the left fold is more than `1e-7` away, the tree less than `1e-10` |
| Every sum of the first table is the tree, or the fold, of the per-subject terms the function reports, bit for bit, on 8 subjects and on 7 | `mantra-fit`: `tests/relaxed_reductions.rs`, `the_laplace_objective_and_its_derivatives_...` and `the_quadrature_and_mixture_closures_...` | the Hessian-vector products report no terms, so theirs are the products of one-subject populations. The other order sums to different bits in at least 20 entries of each test |
| A run in one mode opens no sum in the other order | the same tests, through the execution layer's counters | a site that hard-codes an order is counted |
| A relaxed result is the same bits at 1, 2 and 5 threads, and within `1e-11` of the strict one without being its bits | the same tests | at least three of six results differ in bits |
| A relaxed fit names its mode, is the same bytes at 1, 2 and 5 threads, and ends where the strict fit does; a strict fit writes nothing about a mode | the same file, `a_relaxed_fit_names_its_mode_and_ends_where_the_strict_fit_does` | the two fits' objectives are required to differ in bits, so a relaxed mode that reached nothing fails |
| The sums a step is judged on are taken in the declared order | `mantra-fit`: `tests::common_subject_sums` | four terms whose left fold is one and whose tree is zero, against a candidate of a half: the step is taken in one mode and refused in the other |

Thirty-five wrong versions were each run against the tests of this section, the batch
boundary's included. All thirty-five fail one. Among them: each sum of the first table left as a
left fold whatever the policy says, one at a time (the objective on each of its two paths, the
Hessian alone of a closure that sums its gradient correctly, the log-determinant trace alone of
a Hessian-vector product); an operator that keeps the default order instead of its policy's; the
relaxed policy declaring a left fold; a tree that merges its blocks widest first, and one that
never merges a completed pair; a fit that does not name its mode, and one that names a mode for
the strict default; each of the three step-test sums on a left fold. Two passed at first and
have a test now: the closure of the conditional term alone had none, and the run's own test of a
trial was tested only through the function it calls.

### The batch boundary

`mantra_exec::backend` is what a backend other than this process implements, written to the
"Required execution contract" of issue #88. `docs/execution-contract.md`, section 3, goes through
that contract clause by clause. In short: a request is a named operation over flat row-major
buffers, a backend lists what it accepts and is refused or bypassed by name when a request is
outside it, every logical item gets a status back, and the outcome says in which order and
precision it was computed and whether the backend repeats bits or holds a tolerance.

Three operations are on the boundary. `ColumnSum` is every sum of the table above.
`WeightedGram` is the form of a score outer product and of a Fisher-weighted Jacobian.
`ImportanceWeights` is importance sampling's weight normalisation. The host backend computes them
with the accumulator, in `f64`.

| Property | Where it is tested | Control |
|---|---|---|
| The host backend sums the accepted items in the order asked, and reports every item | `mantra-exec`: `backend::tests::the_host_sums_the_accepted_items_in_the_order_asked_and_reports_every_item` | two items are not finite and one is not offered; the sums are compared with sums written in the test, and the other order gives different bits in at least 20 of 42 entries |
| Importance weights keep a rejected draw in the count and out of the weights, and every draw rejected is an outcome and not an error | the same module, `importance_weights_keep_a_rejected_draw_...` | three draws rejected of forty, then two of two |
| A backend that is handed a request as bytes and nothing else meets the tolerance it declares, and reports the same items | the same module, `a_backend_that_sees_only_bytes_...` | the test backend sums with compensation in another order, and is required not to return the host's bits |
| A request a backend does not cover is refused with the reason, or run by the host with the reason on the outcome when the caller asks for that | the same module, `a_request_a_backend_does_not_cover_...` | an unsupported reduction, operation, precision and item width, each by name; a request the host cannot run either stays an error |
| An outcome that drops its rejected items, or was computed in another order than asked, is an error | the same module, `an_outcome_that_is_not_the_request_asked_for_is_an_error` | two careless backends |
| Handed a closure's per-subject terms as one flat buffer, the host backend returns the closure's gradient and Hessian bit for bit, in both orders | `mantra-fit`: `tests/relaxed_reductions.rs`, `the_host_backend_reproduces_a_closure_from_its_subject_terms` | production's totals are the reference |

One production path makes a request through the boundary: `mantra_fit::normalize_log_weights`,
which importance sampling calls (`mantra sir`). It asks the host backend for a left fold, and the
invariance gate holds its results to the bits they had.

### What this is not

- **No device code and no device.** Only the host backend exists.
- **No model-dependent operation is on the boundary.** A kernel pass is not lowered to a typed
  program; that is issue #88's first phase. `docs/execution-contract.md`, section 4, says what
  each kernel has to lower.
- **The relaxed mode reaches the objective and its exact derivatives on single-level
  populations**, and is one reassociation. The table above lists what it leaves. Fused
  multiply-add and vector transcendentals, which the plan listed under a relaxed mode, are not
  built.
- **`WeightedGram` has no production caller.** The weighted Jacobian and the score outer products
  keep their own loops, as section 10 recorded.
- **The relaxed mode is on `mantra fit`** and on `RuntimePolicy`. No other command has the flag,
  and a population evaluation carries no record of the mode it was computed under: the caller
  holds the policy.

## Regenerating

```sh
just execution-invariance <baseline-rev> --control   # the gate and its control
just execution-baseline                              # timings, counters, attribution, memory
python3 validation/scripts/execution_attribution.py . # the attribution alone (macOS sample(1))
just execution-layer-counters                        # section 6: what a fit asks of the layer
just execution-layer-timing <baseline-rev>           # section 6: commands before and after stage 1
just execution-prepared-counters                     # section 7: what binding a subject costs a fit
just execution-prepared-timing <stage-1-rev>         # section 7: fits before and after stage 2
just execution-step-timing <commit-before> <step>    # sections 7 and 8: fits before and after one step
just execution-carrier-width                         # section 8: the two carriers by width
just execution-added-code <commit-before>            # section 8: fits a step does not change
just execution-stream-lowerings                      # section 9: stream lowerings per fit family
just execution-prepared-memory <commit-before>       # section 9: peak heap with the streams kept
just execution-lane-pass                             # section 10: a pass in lanes against per subject
just execution-lane-fits                             # section 10: fits with and without lanes
just execution-ode-gate                              # section 12: the scalar steppers behind the stage-5 decision
just execution-stiff-fixture                         # section 12: the stiff fixtures and the designs they replaced
just execution-scaling                               # section 13: the sweep again and the relaxed mode
just validation                                      # the shape census, checks, tables and plots
```

## History

- 2026-10-08 (gate G3): lanes stay opt-in, stage 3 stops at its gaps, and a stream that is the
  subject's own records is not copied (section 10).
- 2026-10-08 (`01d92ca3`, corrected at stage 4, `7a9b5539`): the lane pass rows of the two
  bolus-only kernels were first measured on sixteen copies at one dose level (the scaling code
  looked for the fixture's own dose kind, and a loaded document's doses are unified records):
  Michaelis-Menten elimination 1.82x, 2.49x and 3.49x, zero-order elimination 1.22x to 1.64x, with
  every amount reaching zero at one step.
- 2026-10-09 (`5027b043`, gate G5a): no ODE lanes; the subject-local path is the declared device
  boundary for `generic_ode` (section 12).
- 2026-10-09 (`3fc9579e`): the stage-0 sweep re-measured, the relaxed mode against the strict one,
  and `docs/execution-contract.md` (section 13).
- 2026-10-10 (`059ab904`, issues #275, #277): invariance baseline `503bc80b` → `ea488bcd`, 168 of 349
  cases differing: 146 from those issues (CWRES in every fit and diagnostics case, two curvature
  reports), 11 changed after the gate last passed and never declared (issue #273's rounding floor:
  eight mixture fits, one initial-state fit, the multi-endpoint fit and its uncertainty report),
  and the declared differences of issues #17, #270 and #271.
- 2026-10-10 (`b6f54f95`, issue #280 first stage): `ea488bcd` → `ad40f772`, 172 differing: 5
  declared under issue #272 (the metric-block repair rule) and 167 because the single-level Laplace
  closure eliminates the random effects in the basis where Omega is the identity. The 177 that did
  not move never reach that closure (simulation, point evaluation, diagnostics, expected-information
  reports, design, surface exploration, the joint-simultaneous optimizer, the occasion and group
  fitters).
- 2026-10-11 (`e18e2db6`, issue #280 second stage): `ad40f772` → `3c961b0f`, 274 differing: every
  conditional-mode search and the Laplace value at its mode run in the basis where the prior is the
  identity. The 75 that did not move never search for a mode, or stop before they would.
- 2026-10-12 (`b0b067dc`, issue #278 second stage): `3c961b0f` → `7d026ae1`, 229 differing: 25
  declared at that issue's first stage, the rest because a covariance is carried by its factor (177
  of the 229 differ from the commit between the two changes as well). The 120 that did not move
  neither move a covariance on its chart nor run a Laplace closure.
- 2026-10-12 (`098a68c2`, issue #278 third stage): `7d026ae1` → `9a46f194`, 25 differing, all from
  the fitters' metric rules applied in chart units: the occasion fitter's eight fits and two
  uncertainty reports, nine `Rbfgs`, `NaturalGradient` and `Fisher` fits on the stress cases and the
  `initial_state` no-reset control, and six with the same fit and another report of a collapsed
  variance (`validation/positive_definiteness/README.md` has them case by case).
- 2026-10-16 (#174): the baseline chronology moved from section 1 into this list, and the notes on
  the withdrawn stage-0 attribution and the entry-point attribution rule restated as the rules they
  established; the earlier wording is in git history at `9d6f61b3`.
- 2026-10-19: the census reads the files git tracks, where it walked the tree. The walk counted
  whatever `*.events.json` was on disk: a scratch template another study of `just validation` held
  for a moment (it failed the gate once), and the gitignored 30,000-subject population of the
  on-demand `pediatric-ads-full`, present only where that study had run. That population lines up
  perfectly and carried the pooled shares of section 2: exact at 2, 4 and 8 lanes read 99%, 99% and
  98% with it and are 89%, 88% and 85% without it, and the subjects behind the streams that keep a
  dose whole went from 3,259 of 34,527 to 3,259 of 4,527.
- 2026-10-07 (`291a9ccb`): the artifacts that carried the old execution fields were rewritten in
  place (91 committed artifacts), and `just validation` then regenerated 13 of them with other
  content, none with a different `execution` or policy shape.
- 2026-10-07 (`cfcfc4c3`): the shared plan memo, timed on one thread against the commit before with
  identical outputs, was 4% faster on the 48-subject fit, 5% on the 60-subject covariate fit and 2 to
  4% on the 300-subject fit; the report of that comparison was not kept.
- 2026-10-07 (`ee949bae`): the recompilations were about a 1.05x share of the 300-subject fit's
  gain over the stage 1 build (derived by hand, not kept).
- 2026-10-07 (`7c5fe6da`): before the check for an entry that is not finite, the one-compartment
  step's rows read 1.40x on the 300-subject fit; the check reads every entry of one value per step.
  Superseded by the rows rendered above.
- 2026-10-07 (`5d000082`): after the steps before it, a tenth of the 300-subject fit's samples were
  in the event scheduler's heap; superseded by the sorted-list scheduler.
- 2026-10-07 (`c5f7c2a9`): a 300-subject evaluation took 402 ms before the second-order passes ran
  on the stack carrier (an earlier attribution report, not kept); it takes the time in section 3
  now.
- 2026-10-07 (`96dc3c08`): with the 48-subject fit's second-order pass put back exactly as the
  commit before had it, the fit took the same 48 ms (one run).
- 2026-10-08 (`b7d30c2e`): three builds of one kernel source, timed on the 300-subject fit and the
  two-compartment fit at two lanes, four and eight (one thread). Generic over the per-subject fall
  back, so once per caller, one caller: 1.40x, 1.61x, 1.67x and 1.36x, 1.62x, 1.80x. The same with
  the quadrature closure as a second caller: 1.39x, 1.61x, 1.68x and 1.15x, 1.61x, 1.78x (the
  three-compartment fit went from 1.38x to 1.06x at two lanes). Once, the fall back a dynamic call,
  inlined where the optimizer chooses: 1.25x, 1.49x, 1.68x and 1.33x, 1.61x, 1.78x. Once, never
  inlined, the report at the end of stage 3: 1.39x, 1.61x, 1.69x and 1.36x, 1.63x, 1.79x. The first
  was the report as committed with the bolus-only kernels; the next two were runs that were not kept.
  With the mode passes alone in lanes the 300-subject quadrature fit read 1.17x, 1.23x and 1.26x, so
  the nodes add 5 to 7 points to it.
- 2026-10-07 (`e4ea1469`): before the thread and no-pass rules, eight lanes making eight passes one
  task made the last fit 0.60x (a run that was not kept), and with every request arranged around a
  batch the fits with no lane form were 0.97x to 1.00x on eight threads (the report as first
  committed).
- 2026-10-08 (`7a9b5539`): the run at the end of stage 3 had one cell under 0.95x and the runs before
  it three and none, with the same rows between 0.93x and 0.96x each time.
- 2026-10-08 (`7a9b5539`): with the node passes in lanes as well, the quadrature fit of the 96-subject
  matrix-exponential cell was 1.08x, 1.09x and 1.09x by lane count on one thread, against the 1.09x,
  1.13x and 1.15x of the table; one run of three repetitions with a temporary switch.
- 2026-10-08 (`2d50376d`): with fix 5 alone the 64x fit from the far start converged in 37 iterations,
  three of them candidates rejected for a derivative pass that stopped on the error-test count, and
  the withdrawn design's fit met six; before fix 6 the 64x row of the data-set screen read two of four
  (the fit of seed 33 stopped at its start point). One run each.
- 2026-10-08 (`f2c74c80`): before the explicit attempt of the second-order default was given up for its
  pace, a default fit took 9.2 s and 10.2 s at 8x and 64x against 3.7 s and 3.9 s with second order
  set to `bdf`, for the same bits, and 8.4 s at 1x (one run with the binary of commit
  `2d50376d`). The census behind the threshold of twenty: over twelve fits, 3,781 attempts reached a
  look and finished, and the most any of them needed at a look was 5.2 times its recent pace. The
  estimates of the alternative that skips the attempt from the Jacobian at the start: 6,400 and
  12,800 steps for the two dose levels whose attempts finish at 1x (in about 1,900 and 3,700) and
  35,200 for the first that fails.
- 2026-10-08 (`cecf54f2`): the first-order directional solves at 1x, 8x and 64x took 480 to 1,170
  steps with 0 to 40 Newton retries, and the fourth-order pass 84 retries in 2,812 steps at 1x
  before it ran out of budget; the tight-tolerance fit of seed 11 had a log-determinant of 1.5, a
  trust radius near 2e-4, a gradient norm over 200 and an objective falling 0.004 an iteration, and
  at the default tolerance the mode search stopped 0.018 short of the mode, the conditional
  objective differing by 2e-6 and the log-determinant by 1.2, so that the population objective moved
  by up to 0.6; the Rosenbrock stepper at every derivative order gave the same crawl as the default.
- 2026-10-09 (`5027b043`): after the Rosenbrock jet stepper resolved its leaves once per drive, two
  fits at every derivative order took 14% and 11% less processor time (108.4 s to 93.1 s and 49.0 s
  to 43.4 s), run once; one profile of one fit had about 45% of the stepper's samples in allocating,
  freeing and copying.
- 2026-10-07 (`ee949bae`): before the sum plan, the section 3 attribution put 23% of the
  300-subject fit's working samples, and 28% of the 48-subject fit's, in the arithmetic that
  locates a derivative tensor's entries (a superseded sample, not kept).
- 2026-10-07 (`24ec1c4d`): after the sum plan the fitted parallel fraction of the 300-subject
  closure fell from 0.962 to 0.9496, under the 0.95 floor then in force; the fitted serial time had
  not grown (0.067 s to 0.062 s), and for 5.6% of the wall time on eight threads the calling thread
  worked alone building per-record report entries. The floor was replaced by a bound in seconds
  (`validation/parallel/README.md`).
- 2026-10-07 (`b7b76f1b`): the shape census's report over 146 fixtures was byte for byte what it
  had been after it read the stream columns; 162 fixtures are checked in now.
- 2026-10-06 (`f400702a`): the stack overflow of `mantra design-sampling` at two or more threads was
  traced to 124 replicate fits nested on one worker stack (a one-off backtrace).
- 2026-10-07 (`a3b89d39`): on one thread a covariate fit took 332 ms, 309 ms with the plan shared,
  and 269 ms with the scan of what the plan reads made once; measured by hand at those steps and
  not kept.
- 2026-10-07 (`73c0d782`): one recompilation cost about 50 microseconds on the models of the first
  three rows of the compilation-count table; measured by hand and not kept.
