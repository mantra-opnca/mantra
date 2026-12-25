# The cost of fitting a 1D field, by route

Issue #165. The tissue model of [`differential_classes/`](../differential_classes/) with its field cut
into 16 to 512 cells, fitted for three `lbfgs` iterations on one thread with no uncertainty step. Each
fit is stopped at a minute, and a route stopped at one size is not run at the next.

The model is linear in its state, so by default MANTRA solves it by the matrix exponential. The other
two routes are declared with `--generic-ode-backend integrator`; the last also names `rodas4_jet` for the
second- and higher-order solves, whose stage matrix is eliminated over the state Jacobian's zeros.

Seconds, the faster of two runs:

<!-- seconds:start -->
| cells | matrix exponential (default) | integrator, default steppers | integrator, `rodas4_jet` |
|---:|---:|---:|---:|
| 16 | 0.11 | 0.25 | 0.48 |
| 32 | 0.63 | 1.38 | 1.04 |
| 64 | 5.00 | 9.64 | 2.40 |
| 128 | 42.99 | 18.95 | 7.98 |
| 256 | over 60 | 19.76 | 23.32 |
| 512 | not run | over 60 | over 60 |
<!-- seconds:end -->

**What it shows.**

- Up to 32 cells the default route is the fastest.
- At 64 and 128 cells `rodas4_jet` is, at 128 by a factor above four over the default route.
- At 256 cells the two integrator routes cost about the same, and the default route passes the minute.
- At 512 cells every route does.

Every route that ended at a size reports the same objective within one part in a million.

**What it does not show.** One model, linear in its state, on a personal machine that was not idle. A
nonlinear field has no matrix exponential and takes an integrator whatever its size. Nothing chooses a
route by size: `rodas4_jet` stays a declared option.

Regenerate: `just on-demand field-fit-cost` (under ten minutes after a release build).
