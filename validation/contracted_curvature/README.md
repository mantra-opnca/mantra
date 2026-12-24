# The observed Laplace Hessian of a neural ODE by the contracted adjoint

**Question (issue #455).** The contracted adjoint gives the `LaplaceContinuous` gradient by one
backward sweep per subject, whatever the number of network weights
([`contracted_adjoint/`](../contracted_adjoint/)). Run on tangents, the same sweep gives an exact
observed Hessian. Is it the Hessian of the existing exact routes, in less time and no more memory
where they run, and usable where they do not?

**Protocol.** [`protocol.json`](protocol.json) was committed before the code and before any
measurement: the accuracy limits, the workload, how time and memory are measured, and the go rule.
One clarification was added before the study ran: the dense closure is compared with its
second-order method declared to the same stepper, because it otherwise takes other solver steps.

## Decision

<!-- decision:start -->
<!-- decision:end -->

## Cost

![Time and peak memory of a whole observed Hessian against the number of network weights, by route](assets/contracted-curvature.svg)

The workload is that of `contracted_adjoint/`: `fixtures/neural_hybrid_ode.model.json` with a network
of 41, 125 or 394 weights, eight subjects, and one, two or four correlated random effects. Every
route starts from the same converged conditional modes. The new route and the differences alternate
in one process. Times are read as ratios: the machine was shared with other work.

<!-- times:start -->
<!-- times:end -->

- **scaled**: the matrix-free operator was timed on its setup and two columns, and its whole matrix
  is the setup plus that cost for every column.
- **over 8 GiB**: the process ended itself there. That route is not run at that size, and no time is
  claimed for it.
- **differences**: central differences of the contracted gradient, two gradients and two mode
  searches a column. They are inexact, and what a user could do without this route.

Peak memory of a process that runs one route alone:

<!-- memory:start -->
<!-- memory:end -->

Records a subject, at 125 weights and two random effects (decides nothing):

<!-- records:start -->
<!-- records:end -->

## A trust-region iteration

The protocol lets `rtr` read this Hessian only if one outer iteration, its dense metric included,
takes at most half the time. Measured on 125 weights and two random effects, as whole `mantra fit`
processes of one iteration (process start and closing evaluation included):

<!-- trust-region:start -->
<!-- trust-region:end -->

## Agreement

Each entry is the largest difference between two matrices, over the largest entry of the other
route's.

<!-- agreement:start -->
<!-- agreement:end -->

The oracle tests are in `crates/mantra-information/tests/contracted_curvature.rs`. They compare the
action with central differences of a gradient whose modes are solved again from the prior mean. They
also show that the same program with the log-determinant's weight held misses that oracle by 9e-4 and
5e-2 on the two models, so the agreement is not vacuous. The bytes are equal at 1, 2 and 8 threads,
and a failed subject is named and left out of both the gradient and the Hessian.

## What this does not show

- One model family: a two-compartment hybrid neural ODE with smooth dynamics. The route covers what
  the contracted gradient covers and refuses the rest by the same names.
- A Hessian is not an uncertainty. A network of this size has weak and null directions, and a report
  that includes its weights is qualified only where its metric has full numerical rank.
