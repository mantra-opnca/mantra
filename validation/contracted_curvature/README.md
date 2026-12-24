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
**go**

| criterion | measured | verdict |
|:---|:---|:---|
| A1, the matrix-free operator within 1e-8 | worst 5.5e-11 | holds |
| A2, the dense closure within 1e-8 | worst 1.7e-11 | holds |
| A3, symmetric within 1e-9 | worst 3.1e-13 | holds |
| time, at most half the fastest exact existing route | worst 0.0019; one ran in 1 of 4 deciding cells | holds |
| time, at most the differences' | worst 0.039 | holds |
| memory, at most the smallest exact route's, and under 2 GiB | peak 82 MiB | holds |

4 threads, 5 rounds, build profile `heavy`. Load average 10 before and 6 after, on 14 cores. The two exact existing routes ran once each, in a process that ended itself at 8 GiB or was stopped at 20 minutes.
<!-- decision:end -->

## Cost

![Time and peak memory of a whole observed Hessian against the number of network weights, by route](assets/contracted-curvature.svg)

The workload is that of `contracted_adjoint/`: `fixtures/neural_hybrid_ode.model.json` with a network
of 41, 125 or 394 weights, eight subjects, and one, two or four correlated random effects. Every
route starts from the same converged conditional modes. The new route and the differences alternate
in one process. Times are read as ratios: the machine was shared with other work.

<!-- times:start -->
| weights | random effects | coordinates | contracted adjoint, on tangents (s) | differences of the contracted gradient (s) | dense closure (s) | matrix-free operator (s) | over the differences | over the fastest exact existing route | one action (ms) | one gradient (ms) | decides |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| 41 | 1 | 48 | 0.0642 | 1.6 | 2.23 | 585 (scaled) | 0.040 | 0.029 | 7.96 | 3.52 | no |
| 41 | 2 | 50 | 0.0965 | 1.95 | 5.72 | 678 (scaled) | 0.050 | 0.017 | 9.24 | 3.93 | no |
| 41 | 4 | 57 | 0.178 | 4.42 | 35.4 | 1.06e+03 (scaled) | 0.040 | 0.005 | 13.4 | 5.34 | no |
| 125 | 1 | 132 | 0.332 | 9.29 | 67.7 | over 8 GiB | 0.036 | 0.0049 | 15.6 | 6.93 | no |
| 125 | 2 | 134 | 0.424 | 10.9 | 229 | over 8 GiB | 0.039 | 0.0019 | 17.6 | 7.24 | yes |
| 125 | 4 | 141 | 0.765 | 22.7 | over 8 GiB | over 8 GiB | 0.033 | none ran | 24.5 | 9.64 | yes |
| 394 | 1 | 401 | 2.36 | 70.3 | refused | over 8 GiB | 0.034 | none ran | 37.8 | 16.8 | no |
| 394 | 2 | 403 | 3.04 | 81.7 | refused | over 8 GiB | 0.037 | none ran | 83.8 | 35.6 | yes |
| 394 | 4 | 410 | 4.98 | 167 | refused | over 8 GiB | 0.030 | none ran | 57.2 | 21.3 | yes |
<!-- times:end -->

- **scaled**: the matrix-free operator was timed on its setup and two columns, and its whole matrix
  is the setup plus that cost for every column.
- **over 8 GiB**: the process ended itself there. That route is not run at that size, and no time is
  claimed for it.
- **differences**: central differences of the contracted gradient, two gradients and two mode
  searches a column. They are inexact, and what a user could do without this route.

Peak memory of a process that runs one route alone:

<!-- memory:start -->
| weights | random effects | contracted adjoint, on tangents (MiB) | differences of the contracted gradient (MiB) | dense closure (MiB) | matrix-free operator (MiB) |
|---:|---:|---:|---:|---:|---:|
| 41 | 1 | 25 | 20 | 213 | 719 |
| 41 | 2 | 31 | 21 | 289 | 848 |
| 41 | 4 | 44 | 22 | 644 | 873 |
| 125 | 1 | 30 | 24 | 6939 | over 8 GiB |
| 125 | 2 | 36 | 24 | 7531 | over 8 GiB |
| 125 | 4 | 52 | 26 | over 8 GiB | over 8 GiB |
| 394 | 1 | 59 | 57 | refused | over 8 GiB |
| 394 | 2 | 62 | 54 | refused | over 8 GiB |
| 394 | 4 | 82 | 58 | refused | over 8 GiB |
<!-- memory:end -->

Records a subject, at 125 weights and two random effects (decides nothing):

<!-- records:start -->
| records a subject | contracted adjoint (s) | differences (s) | ratio |
|---:|---:|---:|---:|
| 8 | 0.739 | 13.3 | 0.056 |
| 16 | 0.416 | 10.1 | 0.040 |
| 32 | 0.435 | 10.7 | 0.041 |
<!-- records:end -->

## A trust-region iteration

The protocol lets `rtr` read this Hessian only if one outer iteration, its dense metric included,
takes at most half the time. Measured on 125 weights and two random effects, as whole `mantra fit`
processes of one iteration (process start and closing evaluation included):

<!-- trust-region:start -->
| Hessian | runs | one `mantra fit` of one iteration (s) | peak (MiB) | objective |
|:---|---:|---:|---:|---:|
| contracted adjoint | 5 | 1.23 | 165 | 91.250535 |
| forward closure | 1 | 227 | 5100 | 91.250535 |

Ratio 0.00544; the rule asks for at most 0.5, so `rtr` reads the new Hessian.
<!-- trust-region:end -->

Both routes start from the same point with the same gradient, and both refuse the one trial step they
try, because a subject cannot be evaluated there. So this times one gradient, Hessian, dense metric and
trial, not a step taken.

## Whole trust-region fits of ordinary models

This part was added after the decision, has no rule and decides nothing. It asks what the route does for
`rtr` on small models with no network, under its own Riemannian step and under the declared conventional
one ([`docs/conventional-trust-region.md`](../../docs/conventional-trust-region.md), here with no box).
"Factored" is the declared factored joint pass.

<!-- conventional:start -->
`mm_oral_ode`: 4 structural parameters, 2 random effects; `warfarin_ode_laplace`: 3 structural parameters, 3 random effects. Load average 4 at the start.

Median milliseconds of a whole fit (iterations):

| model | trust-region step | default | forward vern7_jet | factored vern7_jet | contracted vern7_jet | contracted over the fastest forward route on `vern7_jet` | contracted over the default | largest difference in objective |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| `mm_oral_ode` | riemannian | 4637 (21) | 1617 (21) | 838 (21) | 951 (21) | 1.13 | 0.21 | 8.7e-07 |
| `mm_oral_ode` | conventional | 2031 (8) | 805 (8) | 488 (8) | 525 (8) | 1.08 | 0.26 | 8.7e-07 |
| `warfarin_ode_laplace` | riemannian | 3766 (28) | 2259 (28) | 512 (28) | 1045 (28) | 2.04 | 0.28 | 2.7e-08 |
| `warfarin_ode_laplace` | conventional | 1782 (12) | 1079 (12) | 325 (12) | 540 (12) | 1.66 | 0.30 | 2.7e-08 |
<!-- conventional:end -->

## Agreement

Each entry is the largest difference between two matrices, over the largest entry of the other
route's.

<!-- agreement:start -->
| weights | random effects | matrix-free, two columns | matrix-free, a mixed direction | dense closure | differences | asymmetry of the matrix |
|---:|---:|---:|---:|---:|---:|---:|
| 41 | 1 | 2.9e-12 | 2.6e-13 | 4.6e-13 | 4.1e-08 | 1.6e-15 |
| 41 | 2 | 1.9e-11 | 1.5e-13 | 2.8e-13 | 3.3e-08 | 7.3e-15 |
| 41 | 4 | 5.5e-11 | 1.6e-11 | 1.7e-11 | 5.7e-06 | 3.1e-13 |
| 125 | 1 | not run | not run | 7.6e-14 | 4.6e-06 | 2.5e-15 |
| 125 | 2 | not run | not run | 7.1e-15 | 5.6e-06 | 4.5e-15 |
| 125 | 4 | not run | not run | not run | 1.6e-04 | 2.4e-13 |
| 394 | 1 | not run | not run | not run | 7.7e-06 | 1.9e-15 |
| 394 | 2 | not run | not run | not run | 4.4e-08 | 4.5e-15 |
| 394 | 4 | not run | not run | not run | 3.6e-06 | 1.3e-13 |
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
