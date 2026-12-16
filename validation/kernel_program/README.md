# Kernel programs: one subject's pass at many latent vectors (issue #425)

Tier X, research. On demand: `just on-demand kernel-program-cost`.

A latent-draw method (an importance sample, a quadrature grid, a conditional sampler, a posterior
sampler) evaluates one subject under one plan at many latent vectors. The per-subject functions
rebuild, at every vector, what does not depend on it: the lowered event stream, a row per record
with the record's identity and data, and the kernel's state on heap carriers. A **kernel program**
(`mantra_engine::kernel_program`) holds those once per subject and runs the pass on a fixed-width
carrier, scoring each read-out as it is made.

It is not a second implementation. The step is the lane step of `kernel_steps`, the individual
parameters are the plan's own, and a read-out is scored by the function the per-subject path
scores with (`FirstOrderFrame`'s and `SecondOrderJoint`'s row scoring, split so that a row can be
added without being stored). A program returns the per-subject function's bits or sends the point
to that function, and says which.

This study answers issue #425's first question for the CPU: after the easy lowerings, is the next
step a pass fused from the engine's own source, or generated native code? Both were built and
both return the engine's bits. Its protocol, [`protocol.json`](protocol.json), was committed
before the recorded runs; the report carries its digest and the renderer refuses a report
computed under another protocol.

The short answer, for the stepped closed-form kernels:

- **The fused program is the faster of the two and is what runs.** It is several times the
  per-subject functions and within reach of a kernel written by hand for one model.
- **Generated code works, holds the bits, and is slower here.** `mantra-kernel-jit` compiles the
  engine's step, recorded from its one generic source, with Cranelift. A pass stepped by that
  machine code is faster than the per-subject functions and slower than the fused program at
  every operation on this workload. It stays an optional crate, measured, with nothing
  dispatching to it.

## What was measured

<!-- environment:start -->
|  |  |
|---|---|
| Revision | `1f26f80e` |
| Date | 2026-12-16 |
| Processor | Apple M4 Pro, 14 logical cores |
| Machine state | a personal machine, not idle; the fastest of the repeats is kept |
| Workload | 300 subjects, 56,401 records |
<!-- environment:end -->

Every program result in every timed run, with compiled steps and without, is compared with the
engine's inside the timed binary
(`crates/mantra-kernel-jit/examples/kernel_program_cost.rs`), bit for bit, and every item ran in
the program. Timings are the fastest of three repeats: the machine is not quiet, and the bits,
not the times, are the primary evidence.

![Microseconds per subject pass by operation and arm](assets/kernel_program_cost.png)

## The program's gate

One thread. The last two columns are the #88 spike's hand-written kernel compiled ahead of time
with the engine's own `exp` and `ln`: the same arithmetic for one model form, with none of the
lane step's generality (masks in place of branches, the kept factors).

<!-- gates:start -->
| Operation | Items | Engine | Program | Program over engine | Gate | Bit-held hand-written kernel | Hand-written over program |
|---|---:|---:|---:|---:|---:|---:|---:|
| Observation term | 4,800 | 38 ms | 8.33 ms | 4.6x | >= 2x | 6.72 ms | 1.2x |
| Term and gradient | 4,800 | 87 ms | 20 ms | 4.3x | >= 3x | 12 ms | 1.6x |
| Predictions | 4,800 | 37 ms | 7.47 ms | 4.9x | >= 2x | 6.30 ms | 1.2x |
| Observation term | 76,800 | 572 ms | 128 ms | 4.5x | >= 2x | 109 ms | 1.2x |
| Term and gradient | 76,800 | 1.31 s | 312 ms | 4.2x | >= 3x | 198 ms | 1.6x |
| Predictions | 76,800 | 554 ms | 115 ms | 4.8x | >= 2x | 100 ms | 1.1x |
<!-- gates:end -->

The program passes its gate at every operation and size. The hand-written kernel exists for one
model form; the program runs every form the lane step runs.

## Generated code

The owner's rule (protocol, `jit_is_kept`): generated code is general where a hand-written kernel
is not, so it is built, and kept for an operation where it holds the engine's bits and is not
slower than the program.

What was built:

- **A recording.** The step is written once over its carrier. Run over a carrier of recorded
  numbers (`mantra_model::lanes::recorded`) it writes the `f64` operations it performs as a flat
  program, each host branch a guard, at any derivative order
  (`kernel_program::step_program`). A program is one arm of the step.
- **Staging.** `kernel_program::staging` splits a program into the operations that read only
  the rates and the interval (every exponential) and the rest. The first half runs once per
  interval, which is the reuse the engine's own step does by hand (`GapMemo`), found from the
  program.
- **A back end.** `mantra-kernel-jit` lowers a program to machine code with Cranelift, one
  instruction per operation in the program's order, `exp` and `ln` as calls to the engine's own.
  Cranelift neither fuses nor reassociates, so the code returns the interpreter's bits.
- **A driver.** `kernel_program::compiled` runs each one-compartment step of a kernel program
  through the compiled arm that holds it, and through the engine's step where none does yet,
  compiling that arm for the steps after it. A program given no back end is unchanged.

`crates/mantra-kernel-jit/tests/` holds the compiled code to the interpreter on every operation
at signed zeros, infinities, NaN and subnormals and on generated programs with guards, to the
engine's step on every arm at value, first and second order, and runs the every-package sweep
below through machine code. `mantra-engine` runs the same sweep through the interpreter, so the
recording, the staging and the driver are held without a code generator.

One thread, the program against the same program with its steps compiled:

<!-- jit:start -->
| Operation | Items | Engine | Program | Program, steps compiled | Compiled over program | Arms compiled | Compile time | Steps on kept factors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Observation term | 4,800 | 38 ms | 8.33 ms | 14 ms | 0.59x | 2 | 1.3 ms | 91% |
| Term and gradient | 4,800 | 87 ms | 20 ms | 38 ms | 0.53x | 2 | 5.9 ms | 91% |
| Term, gradient and Hessian | 4,800 | 224 ms | 159 ms | 225 ms | 0.71x | 2 | 30.6 ms | 91% |
| Predictions | 4,800 | 37 ms | 7.47 ms | 13 ms | 0.56x | 2 | 1.3 ms | 91% |
| Observation term | 76,800 | 572 ms | 128 ms | 219 ms | 0.59x | 2 | 0.6 ms | 91% |
| Term and gradient | 76,800 | 1.31 s | 312 ms | 589 ms | 0.53x | 2 | 2.3 ms | 91% |
| Predictions | 76,800 | 554 ms | 115 ms | 204 ms | 0.56x | 2 | 0.6 ms | 91% |
<!-- jit:end -->

Compiled steps are slower than the program at every operation, so by the rule no operation
dispatches to them. They are faster than the per-subject functions at the observation term, the
gradient and simulation. The compile cost is milliseconds per plan and order, paid once.

Why, one step at a time (one thread, 200,000 steps, the whole step as one compiled program
against the engine's step on its fixed carrier):

<!-- steps:start -->
| Carrier | Intervals | Operations | Engine's step | Compiled step | Compiled over engine | Interpreted | Compile time |
|---|---|---:|---:|---:|---:|---:|---:|
| value | no interval recurs | 44 | 8.5 ns | 11.1 ns | 0.77x | 53 ns | 0.3 ms |
| value | every interval recurs | 44 | 2.5 ns | 11.1 ns | 0.23x | 52 ns | 0.2 ms |
| value | series arm | 126 | 63.4 ns | 11.9 ns | 5.33x | 168 ns | 0.3 ms |
| first order, 3 coordinates | no interval recurs | 158 | 20.6 ns | 20.7 ns | 1.00x | 173 ns | 0.4 ms |
| first order, 3 coordinates | every interval recurs | 158 | 4.4 ns | 20.8 ns | 0.21x | 173 ns | 0.4 ms |
| first order, 3 coordinates | series arm | 462 | 69.1 ns | 38.2 ns | 1.81x | 538 ns | 0.8 ms |
| first order, 6 coordinates | no interval recurs | 272 | 38.1 ns | 26.0 ns | 1.47x | 330 ns | 0.6 ms |
| first order, 6 coordinates | every interval recurs | 272 | 5.3 ns | 26.1 ns | 0.20x | 329 ns | 0.6 ms |
| first order, 6 coordinates | series arm | 798 | 94.9 ns | 62.4 ns | 1.52x | 845 ns | 1.3 ms |
| second order, 3 coordinates | no interval recurs | 692 | 73.6 ns | 57.2 ns | 1.29x | 887 ns | 1.4 ms |
| second order, 3 coordinates | every interval recurs | 692 | 23.5 ns | 56.4 ns | 0.42x | 889 ns | 1.4 ms |
| second order, 3 coordinates | series arm | 2,390 | 172.7 ns | 261.6 ns | 0.66x | 2818 ns | 5.0 ms |
| second order, 6 coordinates | no interval recurs | 2,420 | 234.6 ns | 171.4 ns | 1.37x | 3075 ns | 5.2 ms |
| second order, 6 coordinates | every interval recurs | 2,420 | 125.8 ns | 172.8 ns | 0.73x | 3072 ns | 5.1 ms |
| second order, 6 coordinates | series arm | 8,450 | 845.6 ns | 910.8 ns | 0.93x | 10163 ns | 21.6 ms |
<!-- steps:end -->

- Where an interval recurs the engine's step reads the factors it kept and is a handful of
  multiplications on a carrier it holds in place. The compiled step is called through a
  pointer with its amounts copied in and out, so it loses most there, and most steps of a
  regular regimen are of this kind (the last column of the table above). The whole-step
  program timed here forms its factors every time; the driver's staged pair does not, and the
  pass above is still behind.
- Where no interval recurs the compiled step is faster than the engine's at six coordinates and
  at second order: the engine's step pays for keeping factors it will not read again.
- On the series arm (rates within the band where the two exponentials cancel) the compiled step
  is several times the engine's at value and one and a half to two times at first order.
- The interpreter is several times behind the compiled step everywhere. It is a test device,
  never a route.

So on the CPU the answer to question 1 for these kernels is the fused pass.

That is not the whole of what the recording is for. The fused pass is the engine's Rust source
compiled ahead of time for the host: no device can run it. The recorded program is a flat list
of `f64` operations with no Rust in it, and Cranelift is one emitter for it. Device source is
another emitter over the same list, and the tests above are what show the list is complete:
a pass stepped only by it returns the engine's bits on every package. So the recording, the
staging and the driver are kept as the front end of the issue's device question, whatever the
CPU timing of one back end. Two things are also where a CPU JIT has something a fused pass has
not, and both are needed before a device kernel is broad:

- a program that is not known when MANTRA is compiled, which is a `generic_ode` right-hand
  side (105 of the 362 packages below);
- a form of the step with every arm in one program (masks and selections in place of guards),
  since a recorded program is one arm and a device runs many items at once.

A device's `exp` and `ln` are not the engine's, so a device result is not held to these bits;
that contract is the #88 spike's question and is not answered here.

## First order against the lane passes

The first-order lane passes of issue #362 batch subjects, one per lane, and still build a row per
record. The program on one subject at a time is faster than any lane count on one thread.

<!-- lanes:start -->
| Threads | Items | Engine, per subject | Engine, 2 lanes | 4 lanes | 8 lanes | Program |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,800 | 87 ms | 36 ms | 36 ms | 49 ms | 20 ms |
| 14 | 4,800 | 17 ms | 16 ms | 14 ms | 16 ms | 2.21 ms |
| 1 | 76,800 | 1.31 s | 502 ms | 508 ms | 668 ms | 312 ms |
| 14 | 76,800 | 149 ms | 166 ms | 169 ms | 189 ms | 31 ms |
<!-- lanes:end -->

## Second order

The joint gradient and Hessian is the Laplace closure's pass. The engine already runs it on
fixed-width carriers, so the program removes only the rows and the per-record residual lookup;
that part of the change (`SecondOrderJoint::begin`) also made the per-subject function faster,
which is the engine column here.

<!-- second-order:start -->
| Threads | Items | Engine | Program | Program over engine | Hand-written kernel, packed Hessian |
|---:|---:|---:|---:|---:|---:|
| 1 | 4,800 | 224 ms | 159 ms | 1.4x | 86 ms |
| 14 | 4,800 | 26 ms | 17 ms | 1.5x | 8.47 ms |
| 1 | 4,800 | 223 ms | 157 ms | 1.4x | 95 ms |
| 14 | 4,800 | 25 ms | 17 ms | 1.5x | 9.91 ms |
<!-- second-order:end -->

The hand-written kernel stores a symmetric Hessian packed. The engine's second-order carriers
store the full square, and their two triangles are computed by sums taken in different orders, so
they can differ in the last bit. A packed carrier would therefore move bits; it is the largest
lever left at this order and is a decision for the owner, not a cost change.

## All threads

<!-- threads:start -->
| Operation | Threads | Items | Engine | Program | Program over engine |
|---|---:|---:|---:|---:|---:|
| Observation term | 14 | 4,800 | 4.96 ms | 0.99 ms | 5.0x |
| Term and gradient | 14 | 4,800 | 17 ms | 2.21 ms | 7.8x |
| Predictions | 14 | 4,800 | 4.61 ms | 0.94 ms | 4.9x |
| Observation term | 14 | 76,800 | 61 ms | 14 ms | 4.5x |
| Term and gradient | 14 | 76,800 | 149 ms | 31 ms | 4.8x |
| Predictions | 14 | 76,800 | 60 ms | 11 ms | 5.2x |
<!-- threads:end -->

## Which packages have a program

Every compiling package under `fixtures/` and `validation/*/fixtures/`, by operation. A refusal is
decided from the plan's shape, never from a numerical failure, and is named
(`ProgramRefusal`). A subject's stream can still be the per-subject function's (a reset, a dose
resolved at execution, a series-backed covariate).

<!-- breadth:start -->
|  | Observation term and predictions | Gradient | Gradient and Hessian |
|---|---:|---:|---:|
| **In a program** | **208** | **194** | **185** |
| No program: a plan the per-subject function refuses or runs another way | 31 | 40 | 40 |
| No program: `generic_ode` kernel | 105 | 105 | 105 |
| No program: `matrix_exponential` kernel | 13 | 13 | 13 |
| No program: more coordinates than the widest fixed-width carrier | 0 | 4 | 13 |
| No program: the structural model reads a residual parameter | 0 | 1 | 1 |
| No program: `transit_absorption_linear` kernel | 5 | 5 | 5 |
| Compiling packages | 362 | 362 | 362 |
<!-- breadth:end -->

`crates/mantra-engine/tests/kernel_program.rs` holds every one of these, paired with every event
document beside it, to the per-subject functions' bits at three latent vectors, with floors on
how many points ran in a program.

## What dispatches to a program

Importance-sampling draws (`importance_sampling::SubjectImportanceSampler::draw`) and adaptive
Gauss-Hermite nodes (`agq.rs`) evaluate through `kernel_program::SubjectValue`. Their results are
unchanged to the bit (`just execution-invariance`: 371 of 371 cases identical to the revision
before the programs). Every other caller is unchanged, and nothing dispatches to compiled steps.

## What this study did not do

- `generic_ode`, the matrix exponential and the dose-history kernel have no program. For
  `generic_ode` the cost is the right-hand side on an interpreted tape inside a solver, which is
  the open case for generated code.
- Compiled steps for the other three stepped kernels. The recording and the back end are not
  specific to a kernel; the driver and `step_program` are the one-compartment kernel's.
- A whole pass as one compiled function, and vector instructions from the lane form of the
  step. Either would remove part of what the compiled step loses on a recurring interval.
- The fourth-order closure and device source.

## Reproducing

```sh
just on-demand kernel-program-cost      # about 25 minutes; builds two release examples
python3 validation/scripts/render_kernel_program_cost.py . --check
```
