# The contracted adjoint beyond six random effects (issue #502)

The contracted-adjoint `LaplaceContinuous` gradient (`--ode-gradient contracted_adjoint`, issue #455,
[`../contracted_adjoint/`](../contracted_adjoint/)) was compiled for one to six random effects and
refused a wider plan by name. Issue #500 needs a network with 16 random effects on a handful of
subjects. This study asks what limits the pass at 7, 8, 12 and 16 effects: accuracy, the build, the
stack, memory or time. [`protocol.json`](protocol.json) was committed before the code and before any
measurement; where the run departs from it is listed at the end.

**Recommendation: supported.** The pass is now compiled for 7, 8, 12 and 16 random effects beside 1
to 6. Every part the protocol named holds at each new width, the widths compiled before give the same
bytes as before, and the build stays inside its caps. Widths 9 to 11, 13 to 15 and above 16 are still
refused by name: each width is another copy of the solve in the binary, and nothing asked for them.

<!-- recommendation:start -->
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
<!-- network:end -->

A conventional model of the same widths: `ceil(q/2)` one-compartment terms summed in one output, an
effect on each clearance and volume, every start reading its volume.

<!-- conventional:start -->
<!-- conventional:end -->

## Stack and memory

The forward jets are fixed-size arrays, 153 numbers a compartment at 16 effects, which was the reason
to expect a stack limit. There is none: the steps are held on the heap.

<!-- stack:start -->
<!-- stack:end -->

Peak memory is in the tables above, against a cap of 8 GiB a run.

## The build

`validation/scripts/contracted_adjoint_width_build.sh before|after`, on the same machine. A rebuild is
`cargo build` after `contracted_adjoint.rs` is touched.

<!-- build:start -->
<!-- build:end -->

## Whole fits, and what limits them

`mantra fit --optimizer lbfgs --max-iterations 30 --ode-gradient contracted_adjoint` on the
125-weight network with a correlated Omega and the study's eight subjects, under
`--allow-fewer-subjects-than-omega-coordinates`. No fit is expected to converge in 30 iterations and
none is read as an estimate: the question is what a step costs, and where such a fit goes.

<!-- fits:start -->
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
<!-- deviations:end -->

## Reproducing

```sh
just on-demand contracted-adjoint-width      # the cells, the stack, the fits and W5
just on-demand contracted-adjoint-width-fits # the three whole fits again, by themselves
python3 validation/scripts/contracted_adjoint_width_evidence.py --preview   # a reduced look into target/
```

The build record and the earlier build's example are not something a clean tree can make again. They
are read from `target/contracted_adjoint_width/{before,after}/`: `before` was made at `b6c4b298a`, the
protocol's commit, and `after` at the tree under study, each by
`validation/scripts/contracted_adjoint_width_build.sh`. A run without them reports both as missing and
its page does not render.
