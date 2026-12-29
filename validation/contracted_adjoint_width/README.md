# The contracted adjoint beyond six random effects (issue #502)

The contracted-adjoint `LaplaceContinuous` gradient (`--ode-gradient contracted_adjoint`, issue #455,
[`../contracted_adjoint/`](../contracted_adjoint/)) was compiled for one to six random effects and
refused a wider plan by name. Issue #500 needs a network with 16 random effects on a handful of
subjects. This study asks what limits the pass at 7, 8, 12 and 16 effects: accuracy, the build, the
stack, memory or time. [`protocol.json`](protocol.json) was committed before the code and before any
measurement; where the run departs from it is listed at the end.

**Recommendation: supported.** The pass is now compiled for 7, 8, 12 and 16 random effects beside 1
to 6. Every part the protocol named holds at each new width, the widths compiled before give the same
bytes as before, and the build stays inside its caps.

**After the study: no width is refused.** The study found no resource limit at 16, so the cap that
was left (9 to 11, 13 to 15 and above 16 refused) was only the end of a hand-written list of compiled
widths. The pass is now written over a width, and a width with no compiled copy runs one copy whose
jets are sized as the pass starts and live on the heap. This was done after the protocol and is not
one of its cells:

| | |
|:---|:---|
| a compiled width's bits on the copy sized as it starts | the same at 1 to 8, 12 and 16, at value and along two tangents (`the_run_time_width_gives_a_compiled_width_its_bits`) |
| the compiled widths against the build before this change, w125 network, both steppers | same bytes at 1, 2, 4, 6, 7, 8, 12 and 16; one pass's time within 2% |
| 9, 13, 20 and 32 effects against the closed-form oracle (W2's test) | within 2e-7 (32 in the heavy tier) |
| one subject's pass, copy sized as it starts over compiled copy | 3.4x at 2 effects, 2.5x at 6, 2.3x at 8, 1.9x at 12, 1.6x at 16 |
| one subject's pass at widths with no compiled copy | 17 ms at 24, 28 ms at 32, 66 ms at 48, 129 ms at 64 |

The compiled copies are kept because they are faster, not because anything needs them. Times are
from an Apple M4 Pro on a machine that was not idle.

<!-- recommendation:start -->
| random effects | every contracted run within 600 s and 8 GiB | W1, worst gap | W1 within 1e-8 | pass ends on a worker's stack | all |
|---:|:---|:---|:---|:---|:---|
| 7 | holds | 9.7e-11 over 7 runs | holds | holds | holds |
| 8 | holds | 1.0e-10 over 9 runs | holds | holds | holds |
| 12 | holds | 8.7e-11 over 7 runs | holds | holds | holds |
| 16 | holds | 6.2e-11 over 7 runs | holds | holds | holds |

Build caps: holds. W5, the widths compiled before give the earlier build's bytes: holds over 8 runs.

Computed at `ad1a9fa174` on Apple M4 Pro (14 cores), 4 threads, build profile `heavy`. The machine was not idle: load average 21 before and 6 after.
<!-- recommendation:end -->

The rule gives speed no say, and none was needed. What the timings do show is where a wide fit's time
goes, which is the practical answer to "what limits it" (the last section).

## What was changed

- `mantra_engine::contracted_adjoint`: four more arms of the one dispatch on the width
  (`run::<7, 36, 9>`, `<8, 45, 10>`, `<12, 91, 14>`, `<16, 153, 18>`), `compiled_for`, and the refusal's
  wording. The curvature and the device batch do not dispatch on the width and did not change.
- `mantra-fit`: the declared option `--allow-fewer-subjects-than-omega-coordinates`
  (`FitConfig::allow_fewer_subjects_than_omega_coordinates`). A fit with fewer subjects than Omega has
  free coordinates was refused before its first evaluation, whatever its width: 21 coordinates against
  8 subjects already at six correlated effects. That rule is unchanged by default. Declared, the fit
  runs, says so in its boundary diagnostics, and its uncertainty is never qualified.

## Accuracy

Four checks are tests that run on every commit
(`crates/mantra-information/tests/contracted_adjoint_width.rs`):

| Check | What it compares | Bound | Measured |
|---|---|---:|---:|
| W2 | the gradient at 7, 8, 12 and 16 effects, correlated and diagonal Omega, both steppers, against a closed-form objective written in the test, differenced with every mode solved again from zero | 2e-7 | at most 3.8e-10 |
| W3 | at 16 effects on the network model, the gradient along a direction mixing every coordinate against central differences of the engine's objective, modes searched again | 1e-5 | 2.1e-10 |
| W4 | the same bytes at 1, 2 and 8 threads at 16 effects | equal | equal |
| W6 | at 8 effects, the Hessian's action against differences of the gradient | 1e-6 | 2.2e-9 |

The tests take two of the fixture's subjects so that they stay in the quick tier. W1 and W5 are
measured here, in every cell of the tables below: W1 is the gap to the network-forward route (the
direct route for the conventional model) on the same stepper, where that route ended inside the caps.

## Gradients

A hybrid neural ODE (the fixture's two-compartment model with a network in its right-hand side), eight
subjects, eight records each. The first five effects are lognormal on CL, Ka, V1, Q and V2; each
further one is a network input of its own. Median milliseconds of one population gradient from cached
modes; the time ratio is the faster contracted stepper over the fastest existing route.

<!-- network:start -->
| weights | random effects | Omega | contracted, tsit45_jet (ms) | contracted, vern7_jet (ms) | network-forward, tsit45_jet (ms) | network-forward, vern7_jet (ms) | time ratio | largest gap to the same stepper's forward route | contracted peak memory (MiB) | existing routes' peak memory (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 51 | 6 | correlated | 7 | 4.72 | 214 | 168 | 0.0281 | 1.1e-10 | 25 | 98 |
| 61 | 7 | correlated | 7.99 | 5.5 | 365 | 299 | 0.0184 | 8.5e-11 | 27 | 132 |
| 71 | 8 | correlated | 9.23 | 6.56 | 585 | 490 | 0.0134 | 5.6e-11 | 31 | 190 |
| 111 | 12 | correlated | 22.3 | 17.9 | 5.67e+03 | 4.7e+03 | 0.0038 | 3.2e-11 | 52 | 550 |
| 151 | 16 | correlated | 69.4 | 58.7 | 3.38e+04 (one pass) | 2.66e+04 (one pass) | 0.0022 | 6.2e-11 | 129 | 1237 |
| 133 | 6 | correlated | 11.8 | 7.93 | 682 | 572 | 0.0139 | 2.8e-11 | 29 | 245 |
| 141 | 7 | correlated | 13.1 | 8.84 | 1.14e+03 | 987 | 0.0090 | 9.7e-11 | 32 | 381 |
| 149 | 8 | correlated | 13.8 | 9.68 | 1.67e+03 | 1.46e+03 | 0.0066 | 4.7e-11 | 36 | 401 |
| 149 | 8 | diagonal | 14.1 | 9.63 | 1.65e+03 | 1.44e+03 | 0.0067 | 1.0e-10 | 35 | 423 |
| 181 | 12 | correlated | 29.3 | 22.4 | 1.26e+04 | 1.04e+04 | 0.0022 | 8.7e-11 | 58 | 1359 |
| 213 | 16 | correlated | 78.5 | 66.9 | 5.51e+04 (one pass) | 4.35e+04 (one pass) | 0.0015 | 3.5e-11 | 137 | 2044 |
| 213 | 16 | diagonal | 77 | 66.1 | 5.28e+04 (one pass) | 4.3e+04 (one pass) | 0.0015 | 4.3e-11 | 140 | 2091 |
| 411 | 6 | correlated | 25.1 | 17.9 | 3.81e+03 | 3.52e+03 | 0.0051 | 5.5e-11 | 48 | 2282 |
| 428 | 7 | correlated | 27.9 | 19.1 | 6.65e+03 | 6.07e+03 | 0.0032 | 4.1e-11 | 49 | 2646 |
| 445 | 8 | correlated | 28.8 | 20 | 1.03e+04 | 9.59e+03 | 0.0021 | 5.8e-11 | 57 | 3527 |
| 513 | 12 | correlated | 51.9 | 38.4 | 6.58e+04 (one pass) | 6.06e+04 (one pass) | 0.0006 | 1.7e-11 | 100 | 7250 |
| 581 | 16 | correlated | 116 | 91.4 | past 8 GiB resident | past 8 GiB resident | no existing route ended | not compared | 188 |  |
<!-- network:end -->

A conventional model of the same widths: `ceil(q/2)` one-compartment terms summed in one output, an
effect on each clearance and volume, every start reading its volume.

<!-- conventional:start -->
| random effects | Omega | contracted, tsit45_jet (ms) | contracted, vern7_jet (ms) | direct, tsit45_jet (ms) | time ratio | largest gap to the same stepper's forward route | contracted peak memory (MiB) | existing routes' peak memory (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 | correlated | 1.3 | 1.03 | 28.4 | 0.0362 | 5.7e-15 | 19 | 43 |
| 7 | correlated | 1.94 | 1.53 | 80.8 | 0.0190 | 1.1e-14 | 22 | 47 |
| 8 | correlated | 2.87 | 2.27 | 114 | 0.0199 | 1.5e-14 | 24 | 61 |
| 12 | correlated | 11.6 | 10.4 | 427 | 0.0244 | 5.2e-15 | 45 | 192 |
| 16 | correlated | 49.9 | 47 | 1.39e+03 | 0.0338 | 7.5e-15 | 135 | 646 |
<!-- conventional:end -->

## Stack and memory

The forward jets are fixed-size arrays, 153 numbers a compartment at 16 effects, which was the reason
to expect a stack limit. There is none: the steps are held on the heap.

<!-- stack:start -->
| random effects | least thread stack one subject's pass ends on (KiB) | a worker's stack (KiB) |
|---:|---:|---:|
| 6 | 31 | 65536 |
| 7 | 31 | 65536 |
| 8 | 31 | 65536 |
| 12 | 31 | 65536 |
| 16 | 31 | 65536 |
<!-- stack:end -->

Peak memory is in the tables above, against a cap of 8 GiB a run.

## The build

`validation/scripts/contracted_adjoint_width_build.sh before|after`, on the same machine. A rebuild is
`cargo build` after `contracted_adjoint.rs` is touched.

<!-- build:start -->
|  | before | after | change | cap |
|:---|---:|---:|---:|:---|
| binary, heavy profile (MiB) | 378.5 | 380.6 | +0.57% | at most +5% |
| binary, release profile (MiB) | 300.3 | 301.9 | +0.54% | at most +5% |
| engine rebuild, heavy (s, median of 3) | 12.3 | 7.4 | -40% | at most +25% |
| binary rebuild, heavy (s, median of 3) | 28.4 | 31.2 | +10% | none |
| binary rebuild, release (s, once) | 1472 | 1379 | -6% | none |
<!-- build:end -->

## Whole fits, and what limits them

`mantra fit --optimizer lbfgs --max-iterations 30 --ode-gradient contracted_adjoint` on the
125-weight network with a correlated Omega and the study's eight subjects, under
`--allow-fewer-subjects-than-omega-coordinates`. No fit is expected to converge in 30 iterations and
none is read as an estimate: the question is what a step costs, and where such a fit goes.

<!-- fits:start -->
| random effects | wall (s) | processor (s) | iterations | objective evaluations | gradients | of which in gradients, from the cell above (s) | gradient norm at the last iteration | a subject's conditional Hessian nearly singular at the end | ended on |
|---:|---:|---:|---:|---:|---:|---:|---:|:---|:---|
| 6 | 13.6 | 47.1 | 30 | 36 | 30 | 0.4 (3%) | 31 | no | its iterations |
| 8 | 333.3 | 563.9 | 29 | 77 | 29 | 0.4 (0%) | 7.8e+04 | yes | a subject's Laplace term was lost at an accepted step; ended at the point before it |
| 16 | 638.8 | 1678.4 | 17 | 90 | 17 | 1.3 (0%) | 2.5e+06 | yes | the line search accepted no step |
<!-- fits:end -->

**With 8 subjects and 36 or 136 covariance coordinates the objective is not bounded below, and the
wide fits show it.** Both end beside a subject whose conditional Hessian is nearly singular against
its prior: `LaplaceContinuous` adds half that Hessian's log-determinant, which falls without bound
as the Hessian goes singular, and with more covariance coordinates than subjects the search has the
freedom to follow it. The conditional-Hessian audit names the subject in each result, the fits say
they were declared under the option, and neither is converged. Issue #500's fits will meet the same
direction; it is a property of the objective on such data, not of the gradient route.

In the study's own run the 8-effect fit ended in an error instead: the line search accepted a step,
the derivatives at its point could not be computed (a block with no Laplace term), the fit was to end
there with the step kept, and the closing evaluation of that point failed in the same way, which lost
the fit and its trace. That was a defect of every quasi-Newton fit, found here. A fit now ends at the
point before such a step, says so with both reasons, and is not converged
(`a_kept_step_whose_point_cannot_be_evaluated_again_is_not_kept`). The three fits were run again
after the change (`just on-demand contracted-adjoint-width-fits`,
[`reports/contracted_adjoint_width_fits.json`](reports/contracted_adjoint_width_fits.json), which keeps
what the first run recorded); the cells above were not, and no cell reads that code.

**The gradient is not what limits a wide fit; the mode searches are.** The contracted pass grows
gently with the width, and at 16 effects it is a small part of the fit. The rest is the objective
evaluations of the line search, each a search for every subject's conditional mode, and those take
their second-order derivatives over the random effects by the forward jets (`1 + q + q^2` numbers a
compartment, through the network), which the contracted pass was built to avoid for the gradient. For
issue #500 that means the 16-effect arm is runnable on few subjects and its cost per iteration is set
by the search, not by the number of weights.

## Departures from the protocol

<!-- deviations:start -->
1. The release profile's rebuild is timed once, as the whole binary, and its engine rebuild not at all: one took 25 minutes. The heavy profile's rebuilds are timed three times each, as declared.
2. A fit with fewer subjects than Omega has free coordinates is refused by mantra-fit, which the protocol did not foresee: 21, 36 and 136 coordinates against 8 subjects. The fits run under the option this issue added for it, `--allow-fewer-subjects-than-omega-coordinates`, and say so in their boundary diagnostics.
3. An existing route whose single pass took more than 20 s is not run again in rounds; its one pass is its time, and the row says so.
4. The conventional model is linear, so its plan is executed by the matrix exponential, which the contracted adjoint refuses by name. Its cells keep it on the stepper (`GenericOdeBackendChoice::Integrator`) for every route.
<!-- deviations:end -->

## Reproducing

```sh
just on-demand contracted-adjoint-width      # the cells, the stack, the fits and W5
just on-demand contracted-adjoint-width-fits # the three whole fits again, by themselves
python3 validation/scripts/contracted_adjoint_width_evidence.py --preview   # a reduced look into target/
```

The build record and the earlier build's example are not something a clean tree can make again. They
are read from `target/contracted_adjoint_width/{before,after}/`: `before` was made at `b6c4b298a`, the
protocol's commit, and `after` at `16d764648`, the commit that added the widths (the cells were run one
commit later, at `ad1a9fa17`, which changed no file of the pass), each by
`validation/scripts/contracted_adjoint_width_build.sh`. A run without them reports both as missing and
its page does not render.
