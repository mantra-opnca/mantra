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
<!-- jit:end -->

Compiled steps are slower than the program at every operation, so by the rule no operation
dispatches to them. They are faster than the per-subject functions at the observation term, the
gradient and simulation. The compile cost is milliseconds per plan and order, paid once.

Why, one step at a time (one thread, 200,000 steps, the whole step as one compiled program
against the engine's step on its fixed carrier):

<!-- steps:start -->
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
  is several times the engine's at value and about one and a half times at first order.
- The interpreter is several times behind the compiled step everywhere. It is a test device,
  never a route.

So the answer to question 1 for these kernels is the fused pass. What a JIT has that a fused
pass has not is a program that is not known when MANTRA is compiled: a `generic_ode` right-hand
side. That is where this back end is aimed next, and nothing in it is specific to the
one-compartment step.

## First order against the lane passes

The first-order lane passes of issue #362 batch subjects, one per lane, and still build a row per
record. The program on one subject at a time is faster than any lane count on one thread.

<!-- lanes:start -->
<!-- lanes:end -->

## Second order

The joint gradient and Hessian is the Laplace closure's pass. The engine already runs it on
fixed-width carriers, so the program removes only the rows and the per-record residual lookup;
that part of the change (`SecondOrderJoint::begin`) also made the per-subject function faster,
which is the engine column here.

<!-- second-order:start -->
<!-- second-order:end -->

The hand-written kernel stores a symmetric Hessian packed. The engine's second-order carriers
store the full square, and their two triangles are computed by sums taken in different orders, so
they can differ in the last bit. A packed carrier would therefore move bits; it is the largest
lever left at this order and is a decision for the owner, not a cost change.

## All threads

<!-- threads:start -->
<!-- threads:end -->

## Which packages have a program

Every compiling package under `fixtures/` and `validation/*/fixtures/`, by operation. A refusal is
decided from the plan's shape, never from a numerical failure, and is named
(`ProgramRefusal`). A subject's stream can still be the per-subject function's (a reset, a dose
resolved at execution, a series-backed covariate).

<!-- breadth:start -->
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
