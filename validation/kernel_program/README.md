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
  every operation on this workload, so nothing dispatches to it there. Where no fused program
  reaches (the third- and fourth-order steps, `generic_ode` tapes at every order), the `mantra`
  binary runs compiled code wherever it holds the bits; the library and R never link it.

## What was measured

<!-- environment:start -->
|  |  |
|---|---|
| Revision | `c12338ce` |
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
| Observation term | 4,800 | 39 ms | 8.34 ms | 4.6x | >= 2x | 6.88 ms | 1.2x |
| Term and gradient | 4,800 | 88 ms | 20 ms | 4.4x | >= 3x | 12 ms | 1.6x |
| Predictions | 4,800 | 38 ms | 7.31 ms | 5.2x | >= 2x | 6.38 ms | 1.1x |
| Observation term | 76,800 | 579 ms | 127 ms | 4.5x | >= 2x | 109 ms | 1.2x |
| Term and gradient | 76,800 | 1.33 s | 310 ms | 4.3x | >= 3x | 198 ms | 1.6x |
| Predictions | 76,800 | 565 ms | 111 ms | 5.1x | >= 2x | 100 ms | 1.1x |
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
| Observation term | 4,800 | 39 ms | 8.34 ms | 14 ms | 0.61x | 2 | 0.9 ms | 91% |
| Term and gradient | 4,800 | 88 ms | 20 ms | 37 ms | 0.54x | 2 | 5.7 ms | 91% |
| Term, gradient and Hessian | 4,800 | 223 ms | 159 ms | 221 ms | 0.72x | 2 | 28.5 ms | 91% |
| Predictions | 4,800 | 38 ms | 7.31 ms | 13 ms | 0.58x | 2 | 0.9 ms | 91% |
| Observation term | 76,800 | 579 ms | 127 ms | 212 ms | 0.60x | 2 | 0.6 ms | 91% |
| Term and gradient | 76,800 | 1.33 s | 310 ms | 586 ms | 0.53x | 2 | 2.2 ms | 91% |
| Predictions | 76,800 | 565 ms | 111 ms | 199 ms | 0.56x | 2 | 0.6 ms | 91% |
<!-- jit:end -->

Compiled steps are slower than the program at every operation, so by the rule no operation
dispatches to them. They are faster than the per-subject functions at the observation term, the
gradient and simulation. The compile cost is milliseconds per plan and order, paid once.

Why, one step at a time (one thread, 200,000 steps, the whole step as one compiled program
against the engine's step on its fixed carrier):

<!-- steps:start -->
| Carrier | Intervals | Operations | Engine's step | Compiled step | Compiled over engine | Interpreted | Compile time |
|---|---|---:|---:|---:|---:|---:|---:|
| value | no interval recurs | 44 | 8.5 ns | 11.4 ns | 0.75x | 52 ns | 0.3 ms |
| value | every interval recurs | 44 | 2.3 ns | 11.3 ns | 0.20x | 52 ns | 0.2 ms |
| value | series arm | 126 | 63.1 ns | 12.1 ns | 5.21x | 167 ns | 0.3 ms |
| first order, 3 coordinates | no interval recurs | 158 | 20.6 ns | 20.5 ns | 1.00x | 176 ns | 0.4 ms |
| first order, 3 coordinates | every interval recurs | 158 | 4.5 ns | 20.4 ns | 0.22x | 175 ns | 0.4 ms |
| first order, 3 coordinates | series arm | 462 | 68.1 ns | 37.1 ns | 1.84x | 539 ns | 0.8 ms |
| first order, 6 coordinates | no interval recurs | 272 | 38.7 ns | 26.3 ns | 1.47x | 328 ns | 0.6 ms |
| first order, 6 coordinates | every interval recurs | 272 | 5.3 ns | 26.4 ns | 0.20x | 329 ns | 0.6 ms |
| first order, 6 coordinates | series arm | 798 | 95.7 ns | 60.6 ns | 1.58x | 863 ns | 1.3 ms |
| second order, 3 coordinates | no interval recurs | 692 | 72.8 ns | 56.9 ns | 1.28x | 878 ns | 1.4 ms |
| second order, 3 coordinates | every interval recurs | 692 | 23.5 ns | 57.2 ns | 0.41x | 878 ns | 1.4 ms |
| second order, 3 coordinates | series arm | 2,390 | 170.2 ns | 261.1 ns | 0.65x | 2955 ns | 4.9 ms |
| second order, 6 coordinates | no interval recurs | 2,420 | 233.8 ns | 172.6 ns | 1.35x | 3090 ns | 5.1 ms |
| second order, 6 coordinates | every interval recurs | 2,420 | 124.1 ns | 172.7 ns | 0.72x | 3095 ns | 5.3 ms |
| second order, 6 coordinates | series arm | 8,450 | 824.7 ns | 906.5 ns | 0.91x | 10140 ns | 21.4 ms |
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
| 1 | 4,800 | 88 ms | 35 ms | 35 ms | 45 ms | 20 ms |
| 14 | 4,800 | 20 ms | 14 ms | 14 ms | 15 ms | 2.45 ms |
| 1 | 76,800 | 1.33 s | 483 ms | 498 ms | 649 ms | 310 ms |
| 14 | 76,800 | 150 ms | 159 ms | 160 ms | 183 ms | 34 ms |
<!-- lanes:end -->

## Second order

The joint gradient and Hessian is the Laplace closure's pass. The engine already runs it on
fixed-width carriers, so the program removes only the rows and the per-record residual lookup;
that part of the change (`SecondOrderJoint::begin`) also made the per-subject function faster,
which is the engine column here.

<!-- second-order:start -->
| Threads | Items | Engine | Program | Program over engine | Hand-written kernel, packed Hessian |
|---:|---:|---:|---:|---:|---:|
| 1 | 4,800 | 223 ms | 159 ms | 1.4x | 86 ms |
| 14 | 4,800 | 27 ms | 17 ms | 1.6x | 8.55 ms |
| 1 | 4,800 | 222 ms | 158 ms | 1.4x | 95 ms |
| 14 | 4,800 | 25 ms | 17 ms | 1.4x | 9.58 ms |
<!-- second-order:end -->

The hand-written kernel stores a symmetric Hessian packed. The engine's second-order carriers
store the full square, and their two triangles are computed by sums taken in different orders, so
they can differ in the last bit. A packed carrier would therefore move bits; it is the largest
lever left at this order and is a decision for the owner, not a cost change.

## All threads

<!-- threads:start -->
| Operation | Threads | Items | Engine | Program | Program over engine |
|---|---:|---:|---:|---:|---:|
| Observation term | 14 | 4,800 | 4.60 ms | 1.03 ms | 4.5x |
| Term and gradient | 14 | 4,800 | 20 ms | 2.45 ms | 8.0x |
| Predictions | 14 | 4,800 | 4.83 ms | 0.89 ms | 5.4x |
| Observation term | 14 | 76,800 | 60 ms | 17 ms | 3.6x |
| Term and gradient | 14 | 76,800 | 150 ms | 34 ms | 4.4x |
| Predictions | 14 | 76,800 | 60 ms | 12 ms | 4.9x |
<!-- threads:end -->

## Which packages have a program

Every compiling package under `fixtures/` and `validation/*/fixtures/`, by operation. A refusal is
decided from the plan's shape, never from a numerical failure, and is named
(`ProgramRefusal`). A subject's stream can still be the per-subject function's (a reset, a dose
resolved at execution, a series-backed covariate).

<!-- breadth:start -->
|  | Observation term and predictions | Gradient | Gradient and Hessian |
|---|---:|---:|---:|
| **In a program** | **220** | **210** | **210** |
| No program: a plan the per-subject function refuses or runs another way | 32 | 41 | 41 |
| No program: `generic_ode` kernel | 105 | 105 | 105 |
| No program: the structural model reads a residual parameter | 0 | 1 | 1 |
| No program: `transit_absorption_linear` kernel | 5 | 5 | 5 |
| Compiling packages | 362 | 362 | 362 |
<!-- breadth:end -->

`crates/mantra-engine/tests/kernel_program.rs` holds every one of these, paired with every event
document beside it, to the per-subject functions' bits at three latent vectors, with floors on
how many points ran in a program.

## `generic_ode` tapes

A `generic_ode` right-hand side is a tape the solver walks at every call. The walk is written
once over the carrier, so the same recording that gives a step's program gives a tape's
(`ExecutableModelPlan::ode_tape_record`): every tape operation and function, the ones with no
instruction of their own (`sin`, `lgamma`, the error function and the rest) as calls of the
engine's own function, and every decision the walk takes (a `select`, a `min`, a power's case, a
binary scale) as a guard. All 105 `generic_ode` tapes of the repository record with no refusal,
and a program returns the walk's bits at every point its guards hold
(`crates/mantra-model/tests/tape_program.rs`, `crates/mantra-kernel-jit/tests/tapes.rs`).

Inside a solve, work run in a `kernel_program::tape_program::TapePrograms` takes each tape from
a program recorded at the first point it meets, and walks the tape wherever a guard does not
hold, so a result does not depend on which of the two ran. Two sweeps hold every value,
prediction, first-order gradient and Hessian of every package to the walk's bits and errors, on
one worker and on four (`crates/mantra-engine/tests/tape_program.rs` interpreted,
`crates/mantra-kernel-jit/tests/tape_solves.rs` compiled). This part of the study has its own
protocol, `tape_protocol.json`, written after exploratory timings and before the recorded run;
it has no margin to pass, only the owner's rule for generated code: the same bits, and not slower.

<!-- tape-environment:start -->
|  |  |
|---|---|
| Revision | `577503fc` |
| Date | 2026-12-16 |
| Processor | Apple M4 Pro, 14 logical cores |
| Tapes timed one call at a time | 105 |
| Packages paired with an event document | 75 |
| of them with a tape program in their solves | 48 |
| of them with none | 27 |
<!-- tape-environment:end -->

One call of a tape, the median over the tapes:

<!-- tape-calls:start -->
| Carrier | Tapes | Walk, heap carrier | Walk, fixed carrier | Program, interpreted | Program, compiled | Compiled over heap walk | Compiled over fixed walk | Compile time | Longest compile |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| value | 105 | 193.6 ns | 54.7 ns | 74.7 ns | 8.9 ns | 19.7x | 5.5x | 0.22 ms | 3.6 ms |
| value and 1 derivative | 105 | 201.7 ns | 88.5 ns | 136.4 ns | 13.6 ns | 14.6x | 6.6x | 0.29 ms | 6.4 ms |
| value and 3 derivatives | 105 | 209.4 ns | 126.3 ns | 268.1 ns | 20.7 ns | 9.8x | 6.1x | 0.50 ms | 11.4 ms |
| value and 7 derivatives | 105 | 231.5 ns | 166.3 ns | 631.8 ns | 39.4 ns | 5.9x | 4.2x | 0.91 ms | 23.3 ms |
<!-- tape-calls:end -->

The solver's closures held the heap carrier before this work, so the first ratio is what a call
gains. The interpreted program is slower than the fixed-width walk wherever there is a
derivative: it is the same arithmetic one number at a time through a second interpreter.

Whole solves, against the engine as it is (the tape walked; "all" is the ratio of the summed
times, over one is faster):

<!-- tape-solves:start -->
| Packages | Operation | Count | Tape walked | Interpreted, all | median | range | Compiled, all | median | range |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| With a tape program | Observation term | 48 | 141 ms | 1.29x | 1.25x | 1.02x to 1.59x | 1.69x | 1.70x | 1.09x to 2.77x |
| With a tape program | Predictions | 48 | 134 ms | 1.32x | 1.26x | 1.05x to 1.59x | 1.75x | 1.71x | 1.06x to 2.76x |
| With a tape program | Term and gradient | 48 | 879 ms | 0.81x | 0.93x | 0.60x to 1.32x | 1.25x | 1.38x | 1.08x to 4.42x |
| With none | Observation term | 27 | 15 ms | 0.98x | 0.99x | 0.89x to 1.18x | 0.99x | 0.99x | 0.90x to 1.10x |
| With none | Predictions | 27 | 8.84 ms | 0.99x | 0.99x | 0.90x to 1.17x | 1.00x | 0.99x | 0.91x to 1.10x |
| With none | Term and gradient | 27 | 16 ms | 0.99x | 0.99x | 0.90x to 1.15x | 1.00x | 0.99x | 0.91x to 1.09x |
<!-- tape-solves:end -->

Compiled tapes are faster on every package whose solves evaluate a tape, at every operation.
The packages with none are those proved affine, whose solve is a matrix exponential that walks
no tape (a few affine packages with model events still step through the integrator, and are in
the first group), and one named below; nothing moves on them. A first-order
solve gains less than a value solve because the solver's own linear algebra over the
sensitivity columns is a larger share of it. The interpreted program is faster at the value and
slower at first order, so it is not a substitute for generated code there. One package that
steps has no program, `validation/clocks/fixtures/sine_elimination.model.json`: the heap carrier the
closures walk may round a `sin` and `cos` pair differently from the carrier recorded, so a tape
with trigonometry is left to the walk by name.

Before this work the value-only and run solves walked the tape through leaves keyed by name;
they now hold them as slices (`IndexedLeaves`), with no program in force too. That change is in
the "tape walked" column and was not timed apart in a recorded run.

These are the measurements the dispatch rests on: since the recorded runs the `mantra` binary runs
every command inside a `TapePrograms` with the Cranelift back end, and records the second-order
solves' tapes (the mode search's) and the third- and fourth-order closures' tapes
(`higher_order_tapes`, compiled on a background thread) too. `mantra-kernel-jit`'s heavy tests
`tape_solves` and `higher_order_tapes` hold every order to the walk's bits. The supported library
installs none.

## Tapes that call a network, at third and fourth order

A network's weights are fixed effects, so a gradient of a neural ODE carries one derivative
coordinate per weight, and a closure of fourth order the pairs of them. Recording one formula per
entry, as the tapes above are recorded, would write a program that grows with the weights, and with
their square where pairs are kept. But a carrier computes the entries of every such coordinate by
one formula. The walk is therefore recorded over one or two *representative* coordinates and
compiled as loops over the others (`mantra-model`'s `tape_loops.rs` and `lanes/looped.rs`,
`mantra-kernel-jit`'s `loops.rs`). Nothing is reassociated: each entry is computed by its own
operations on its own operands, and only the order among independent entries differs, so the
result is the walk's bits.

Two walks exist and a program reproduces the one its solve takes. On theta-linear third-order
carriers (`network_forward`) a call is evaluated in one fused step, recorded from the same source;
on a dense third-order or a fourth-order carrier the call's operations are walked, and recorded.
The program's key holds which, with the coordinates each weight moves along.

`crates/mantra-model/src/tape_loops.rs` holds the interpreted loops to the walk's bits over both
walks, with one and two hidden layers, a skip, a frozen weight, a shared weight and a `positive`
second output, and to its failures at an infinite entry of any order.
`crates/mantra-kernel-jit/tests/network_tapes.rs` holds whole population gradients to the walk's
bits, compiled, on `rodas4_jet` and both explicit steppers and on the dense third- and
fourth-order closures, at 1, 2 and 8 threads, and asserts for each that programs answered the
calls.

This part has its own protocol, [`network_protocol.json`](network_protocol.json).

<!-- network-environment:start -->
|  |  |
|---|---|
| Revision | `c7e54601` |
| Date | 2026-12-23 |
| Processor | Apple M4 Pro, 14 logical cores |
| Machine state | a personal machine, not idle; the fastest of the repeats is kept |
| Study time | 1604.90 s |
<!-- network-environment:end -->

What a call does and what is compiled:

<!-- network-operations:start -->
| Carrier | Weights | Random effects | Tape slots | Operations run per call | Operations compiled | Run over compiled | Recording | Compilation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Order 3, call fused | 33 | 1 | 113 | 18,634 | 2,690 | 6.9x | 1.5 ms | 10 ms |
| Order 3, call fused | 33 | 2 | 116 | 48,083 | 7,443 | 6.5x | 1.4 ms | 27 ms |
| Order 3, call fused | 67 | 1 | 185 | 35,108 | 4,068 | 8.6x | 0.8 ms | 11 ms |
| Order 3, call fused | 67 | 2 | 188 | 90,335 | 11,241 | 8.0x | 2.1 ms | 46 ms |
| Order 3, call fused | 265 | 1 | 597 | 0.13 M | 11,395 | 11.4x | 1.7 ms | 39 ms |
| Order 3, call fused | 265 | 2 | 600 | 0.33 M | 30,716 | 10.9x | 4.9 ms | 131 ms |
| Order 3, call fused | 981 | 1 | 2059 | 0.47 M | 37,341 | 12.7x | 5.4 ms | 166 ms |
| Order 3, call fused | 981 | 2 | 2062 | 1.21 M | 94,892 | 12.7x | 13.2 ms | 410 ms |
| Order 3, dense, call by its operations | 33 | 1 | 113 | 0.69 M | 5,013 | 138.4x | 2.6 ms | 20 ms |
| Order 3, dense, call by its operations | 33 | 2 | 116 | 0.82 M | 11,765 | 69.6x | 3.1 ms | 62 ms |
| Order 3, dense, call by its operations | 67 | 1 | 185 | 4.06 M | 8,675 | 468.3x | 2.3 ms | 45 ms |
| Order 3, dense, call by its operations | 67 | 2 | 188 | 4.47 M | 20,324 | 219.8x | 4.8 ms | 145 ms |
| Order 4, call by its operations | 33 | 1 | 113 | 3.06 M | 13,484 | 226.7x | 3.9 ms | 86 ms |
| Order 4, call by its operations | 33 | 2 | 116 | 7.51 M | 42,615 | 176.3x | 11.3 ms | 297 ms |
| Order 4, call by its operations | 67 | 1 | 185 | 18.33 M | 23,481 | 780.5x | 5.5 ms | 174 ms |
| Order 4, call by its operations | 67 | 2 | 188 | 45.13 M | 73,472 | 614.2x | 18.7 ms | 526 ms |
<!-- network-operations:end -->

A whole population gradient, one thread:

<!-- network-gradients:start -->
| Carrier | Weights | Random effects | Gradient, walked | Gradient, compiled | Gain | Record and compile | Gradients to pay for it | Peak memory, walked | Peak memory, compiled |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Order 3, call fused, `rodas4_jet` (default) | 33 | 1 | 516 ms | 189 ms | 2.7x | 12 ms | 0.04 | 15 MiB | 20 MiB |
| Order 3, call fused, `rodas4_jet` (default) | 33 | 2 | 861 ms | 332 ms | 2.6x | 29 ms | 0.05 | 16 MiB | 24 MiB |
| Order 3, call fused, `rodas4_jet` (default) | 67 | 1 | 888 ms | 306 ms | 2.9x | 12 ms | 0.02 | 18 MiB | 24 MiB |
| Order 3, call fused, `rodas4_jet` (default) | 67 | 2 | 1.48 s | 552 ms | 2.7x | 48 ms | 0.05 | 20 MiB | 33 MiB |
| Order 3, call fused, `rodas4_jet` (default) | 265 | 1 | 2.86 s | 934 ms | 3.1x | 41 ms | 0.02 | 113 MiB | 130 MiB |
| Order 3, call fused, `rodas4_jet` (default) | 265 | 2 | 5.50 s | 2.13 s | 2.6x | 136 ms | 0.04 | 127 MiB | 155 MiB |
| Order 3, call fused, `rodas4_jet` (default) | 981 | 1 | 12.30 s | 4.05 s | 3.0x | 171 ms | 0.02 | 3,969 MiB | 4,315 MiB |
| Order 3, call fused, `rodas4_jet` (default) | 981 | 2 | 22.09 s | 8.91 s | 2.5x | 423 ms | 0.03 | 4,118 MiB | 4,583 MiB |
| Order 3, call fused, `tsit45_jet` | 33 | 1 | 127 ms | 51 ms | 2.5x | 8.11 ms | 0.11 | 15 MiB | 19 MiB |
| Order 3, call fused, `tsit45_jet` | 33 | 2 | 202 ms | 78 ms | 2.6x | 29 ms | 0.23 | 16 MiB | 24 MiB |
| Order 3, call fused, `tsit45_jet` | 67 | 1 | 215 ms | 81 ms | 2.7x | 13 ms | 0.09 | 18 MiB | 24 MiB |
| Order 3, call fused, `tsit45_jet` | 67 | 2 | 342 ms | 130 ms | 2.6x | 48 ms | 0.23 | 19 MiB | 32 MiB |
| Order 3, call fused, `tsit45_jet` | 265 | 1 | 699 ms | 261 ms | 2.7x | 40 ms | 0.09 | 112 MiB | 122 MiB |
| Order 3, call fused, `tsit45_jet` | 265 | 2 | 1.29 s | 516 ms | 2.5x | 136 ms | 0.18 | 124 MiB | 148 MiB |
| Order 3, call fused, `tsit45_jet` | 981 | 1 | 3.17 s | 1.32 s | 2.4x | 173 ms | 0.09 | 3,975 MiB | 4,326 MiB |
| Order 3, call fused, `tsit45_jet` | 981 | 2 | 6.03 s | 2.99 s | 2.0x | 427 ms | 0.14 | 4,109 MiB | 4,453 MiB |
| Order 3, dense, call by its operations | 33 | 1 | 573 ms | 432 ms | 1.3x | 23 ms | 0.16 | 24 MiB | 32 MiB |
| Order 3, dense, call by its operations | 33 | 2 | 670 ms | 497 ms | 1.3x | 65 ms | 0.38 | 25 MiB | 35 MiB |
| Order 3, dense, call by its operations | 67 | 1 | 3.11 s | 2.48 s | 1.3x | 47 ms | 0.08 | 50 MiB | 168 MiB |
| Order 3, dense, call by its operations | 67 | 2 | 3.61 s | 2.83 s | 1.3x | 149 ms | 0.19 | 79 MiB | 105 MiB |
| Order 4, call by its operations | 33 | 1 | 1.85 s | 1.30 s | 1.4x | 90 ms | 0.16 | 42 MiB | 62 MiB |
| Order 4, call by its operations | 33 | 2 | 5.09 s | 3.79 s | 1.3x | 309 ms | 0.24 | 63 MiB | 92 MiB |
| Order 4, call by its operations | 67 | 1 | 12.96 s | 10.51 s | 1.2x | 180 ms | 0.07 | 236 MiB | 312 MiB |
| Order 4, call by its operations | 67 | 2 | 39.02 s | 33.48 s | 1.2x | 545 ms | 0.10 | 347 MiB | 427 MiB |

![One gradient by network weights, its tape walked and compiled](assets/network_tape_cost.png)
<!-- network-gradients:end -->

A short fit of eight subjects through `mantra fit`, the compile time inside it:

<!-- network-fits:start -->
| Weights | Threads | Iterations | No generated code | Higher-order tapes walked | As it is | Gain of these tapes |
|---:|---:|---:|---:|---:|---:|---:|
| 33 | 1 | 5 | 13.79 s | 12.86 s | 5.67 s | 2.3x |
| 33 | 8 | 5 | 2.63 s | 2.71 s | 1.53 s | 1.8x |
| 67 | 1 | 5 | 23.19 s | 21.86 s | 9.63 s | 2.3x |
| 67 | 8 | 5 | 4.39 s | 4.47 s | 2.70 s | 1.7x |
| 265 | 1 | 5 | 83.78 s | 81.10 s | 39.91 s | 2.0x |
| 265 | 8 | 5 | 14.57 s | 15.85 s | 9.43 s | 1.7x |
<!-- network-fits:end -->

**What batches, for a device.** Iterations of one block read nothing another iteration writes, so
they can run at once, each with its own copy of the numbers the parts of a cut body hand over;
blocks run in order, and so do the stages and steps of a solve. Subjects are
independent, and a subject's latent vectors are, each with its own step sequence. A guard that fails
in any iteration sends the whole call to the walk.

<!-- network-batches:start -->
| Program | Block | Independent iterations | Operations | Share of the call | Function calls | Divisions | Numbers moved |
|---|---|---:|---:|---:|---:|---:|---:|
| Order 3, call fused, 981 weights | straight, once per call | 1 | 92,649 | 8% | 118 | 978 | 16,356 |
| Order 3, call fused, 981 weights | theta-typed coordinates | 986 | 1.12 M | 92% | 0 | 29,580 | 0.23 M |
| Order 3, dense, call by its operations, 67 weights | straight, once per call | 1 | 9,862 | 0% | 26 | 170 | 1,456 |
| Order 3, dense, call by its operations, 67 weights | theta-typed coordinates | 72 | 0.65 M | 14% | 0 | 8,568 | 0.12 M |
| Order 3, dense, call by its operations, 67 weights | pairs of theta-typed coordinates | 2,556 | 3.81 M | 85% | 0 | 43,452 | 1.35 M |
| Order 4, call by its operations, 67 weights | straight, once per call | 1 | 22,858 | 0% | 26 | 255 | 2,520 |
| Order 4, call by its operations, 67 weights | theta-typed coordinates | 72 | 2.44 M | 5% | 0 | 19,584 | 0.40 M |
| Order 4, call by its operations, 67 weights | pairs of theta-typed coordinates | 2,556 | 42.66 M | 95% | 0 | 0.26 M | 8.67 M |
<!-- network-batches:end -->

## What dispatches to a program

Importance-sampling draws (`importance_sampling::SubjectImportanceSampler::draw`) and adaptive
Gauss-Hermite nodes (`agq.rs`) evaluate through `kernel_program::SubjectValue`. Their results are
unchanged to the bit (`just execution-invariance`: 371 of 371 cases identical to the revision
before the programs). Since the recorded runs, the conditional sampler's sweeps evaluate through
`SubjectValue` as well (SAEM's E-step, the Louis information), and the posterior sampler's
gradient runs each subject's first-order pass through its program, kept across the target's
states; `a_sweep_through_the_value_program_is_the_sweep_through_the_function` and
`the_gradient_through_a_kept_program_is_the_per_subject_gradient_to_the_bit` hold them to the
per-subject functions. So do every pass of a conditional-mode search (`SubjectModeSensitivities`)
and every first-order sensitivity read (`simulate_subject_with_sensitivities`), held by
`crates/mantra-engine/tests/kernel_program.rs`. In the `mantra` binary the fourth- and
third-order closed-form steps run compiled (`higher_order_steps`), held to the engine's bits by
`mantra-kernel-jit`'s `higher_order_steps` test under dense and graded literals. Compiled steps at
first and second order are dispatched nowhere.

## What this study did not do

- The dose-history kernels have no program: they have no lane step to run.
- A `generic_ode` tape as one program over all of its arms (selections in place of guards), and
  a solve's Jacobian and sensitivity products formed in generated code.
- Compiled first- and second-order steps for the other three stepped kernels. The recording and
  the back end are not specific to a kernel; the driver and `step_program` are the
  one-compartment kernel's.
- Programs for a tape with trigonometry, which is walked. A third- or fourth-order program
  larger than the cap on compiled operations closes its key and is walked, unless
  `MANTRA_KERNEL_JIT_MAX_OPERATIONS` raises it.
- The sensitivity algebra of the stepper itself (products and the stage solves over the jets) in
  generated code: with the right-hand side compiled it is most of a network gradient.
- A whole pass as one compiled function, and vector instructions from the lane form of the
  step. Either would remove part of what the compiled step loses on a recurring interval.
- Device source.

## Reproducing

```sh
just on-demand kernel-program-cost      # about 25 minutes; builds two release examples
just on-demand tape-program-cost        # a few minutes; builds two release examples
just on-demand network-tape-cost        # about 40 minutes (estimated); builds two release programs
python3 validation/scripts/render_kernel_program_cost.py . --check
python3 validation/scripts/render_network_tape_cost.py . --check
```
