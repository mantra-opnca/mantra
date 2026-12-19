# The cost of an integrated generic_ode fit (issue #437)

Issue #437 followed issue #434 ([`validation/laplace_fit_cost`](../laplace_fit_cost)) onto the cases
whose ODE the integrator steps: the Michaelis-Menten `mm_oral_ode` and `warfarin_ode_laplace` under
`--generic-ode-backend integrator`, as the FeRx benchmarks run them. There the time is in stepping,
and FeRx runs its integrator at 1e-11/1e-13 where MANTRA's default is 1e-8/1e-10. This layer times a
fit stage by stage, single-threaded, from each case's first point, under `lbfgs`, `bfgs`, `rtr` and
`rtr`'s conventional step.

Each stage's commit is checked out under `target/`, its `mantra` built there, and every stage runs
the same command lines in one sitting. Two realizations form the same-bytes gate at every stage: the
default, and the factored joint pass under `tsit45_jet` at every derivative order, which the flat
drive now steps. A stage that holds bits must write every gated fit with the baseline's bytes; the
renderer fails otherwise.

At the last stage the declared realizations run beside the default, at the default tolerances and at
FeRx's: the factored pass under `vern7_jet`, under either explicit pair with the affine split, and
under `tsit45_jet` with the declared eta predictor. They are not the default's bits and are compared
with it by objective. A tolerance ladder measures what tighter steps cost and buy (lever 5: measured,
not built), and a three-node adaptive Gauss-Hermite fit runs with no lanes and with four, whose
second-order node passes the lane loop takes.

On demand: `just on-demand ode-solver-cost` (it builds each stage; about an hour).

<!-- provenance:start -->
The study has not run (`just on-demand ode-solver-cost`).
<!-- provenance:end -->

## Stages

<!-- stages:start -->
The study has not run (`just on-demand ode-solver-cost`).
<!-- stages:end -->

## The gated arms

<!-- cost:start -->
The study has not run (`just on-demand ode-solver-cost`).
<!-- cost:end -->

<!-- bits:start -->
The study has not run (`just on-demand ode-solver-cost`).
<!-- bits:end -->

## The declared realizations, at the last stage

<!-- declared:start -->
The study has not run (`just on-demand ode-solver-cost`).
<!-- declared:end -->

## The tolerance ladder (`mm_oral_ode`, factored `vern7_jet`)

<!-- ladder:start -->
The study has not run (`just on-demand ode-solver-cost`).
<!-- ladder:end -->

## The lane loop

<!-- lanes:start -->
The study has not run (`just on-demand ode-solver-cost`).
<!-- lanes:end -->

<!-- evidence-tier: full -->
