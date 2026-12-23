# A contracted adjoint for the `LaplaceContinuous` gradient of a neural ODE

**Question (issue #455).** The gradient of the Laplace log-determinant needs third derivatives of the
ODE solution, but only contracted with weights that are fixed at the conditional mode. Does one
forward solve carrying the contracted sensitivities and one backward solve beat the existing routes
where there are many structural parameters and few random effects, which is a neural ODE?

**Protocol.** [`protocol.json`](protocol.json) was committed before any of the code or any
measurement. It fixes the covered models, the accuracy criteria, the workload, how time and memory
are measured, and the go rule: at least twice as fast as the fastest existing route in every cell
with 100 or more weights and two or more random effects, the same gradient, and no more memory.
Anything else is a no-go.

## Decision

<!-- decision:start -->
**go**

| criterion | measured | verdict |
|:---|:---|:---|
| time, at most 0.5 in every deciding cell | worst 0.112 | holds |
| A1, network-forward on the same stepper within 1e-8 | worst 4.04e-10 | holds |
| A2, rodas4_jet as the tolerance tightens, 1e-6 at the tightest | 3.88e-10, 3.25e-10 | holds |
| memory, at most 1 in every deciding cell | worst 0.20 | holds |

4 threads, 5 rounds, build profile `heavy`. The machine was busy with other runs: load average 58 before and 19 after, on 14 cores.
<!-- decision:end -->

## Cost by weights and random effects

![One population gradient's time against the number of network weights, by route](assets/contracted-adjoint.svg)

The workload is `fixtures/neural_hybrid_ode.model.json` with its network replaced by one of 41, 125 or
394 weights, eight subjects, and one, two or four correlated random effects. Every route starts from
the same converged conditional modes, as a fit's gradient call does.

- **time ratio**: the faster contracted stepper over the fastest existing route, formed within each
  round of alternating calls; the median decides.
- **processor-time ratio** and **ratio from cold modes** decide nothing. The first counts processor
  seconds, which another program taking the machine changes less. The second includes the mode
  searches, which are the same code on every route.
- **ratio, no compiled programs** is the algorithms alone. The `mantra` binary compiles the existing
  routes' right-hand side to machine code, and the decision is taken against that. The contracted
  pass has no compiled form.
- **memory ratio**: peak resident sets of processes that run one route each. It includes what
  compiling the existing routes' programs takes; the column beside it leaves that out.

<!-- times:start -->
| weights | random effects | contracted adjoint, tsit45_jet (ms) | contracted adjoint, vern7_jet (ms) | network-forward, tsit45_jet (ms) | network-forward, vern7_jet (ms) | network-forward, rodas4_jet (ms) | direct, tsit45_jet (ms) | time ratio | its range by round | processor-time ratio | ratio from cold modes | ratio, no compiled programs | memory ratio | memory ratio, no compiled programs | decides |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| 41 | 1 | 6.42 | 3.48 | 9.8 | 6.92 | 195 | 1.24e+04 | 0.491 | 0.403 to 0.703 | 0.448 | 0.867 | 0.067 | 0.65 | 0.75 | no |
| 41 | 2 | 5.17 | 3.19 | 20.3 | 14.7 | 280 | 1.14e+04 | 0.232 | 0.174 to 0.240 | 0.209 | 0.882 | 0.031 | 0.53 | 0.67 | no |
| 41 | 4 | 7.01 | 4.78 | 70.8 | 54.4 | 667 | not run | 0.088 | 0.067 to 0.203 | 0.074 | 0.895 | 0.019 | 0.33 | 0.54 | no |
| 125 | 1 | 8.76 | 5.38 | 22.7 | 19.1 | 350 | not run | 0.290 | 0.256 to 0.319 | 0.270 | 0.814 | 0.035 | 0.26 | 0.28 | no |
| 125 | 2 | 7.23 | 4.97 | 54.5 | 44 | 568 | not run | 0.112 | 0.111 to 0.116 | 0.108 | 0.782 | 0.023 | 0.20 | 0.24 | yes |
| 125 | 4 | 11.1 | 6.22 | 230 | 182 | 1.58e+03 | not run | 0.034 | 0.032 to 0.037 | 0.033 | 0.711 | 0.010 | 0.15 | 0.18 | yes |
| 394 | 1 | 16.5 | 11.4 | 100 | 86.7 | 824 | not run | 0.131 | 0.131 to 0.143 | 0.135 | 0.756 | 0.028 | 0.03 | 0.03 | no |
| 394 | 2 | 24.1 | 16.3 | 325 | 285 | 2.17e+03 | not run | 0.056 | 0.047 to 0.080 | 0.056 | 0.684 | 0.024 | 0.03 | 0.03 | yes |
| 394 | 4 | 58.6 | 32.2 | 2.87e+03 | 2.55e+03 | 1.27e+04 | not run | 0.014 | 0.008 to 0.015 | 0.012 | 0.492 | 0.009 | 0.03 | 0.03 | yes |
<!-- times:end -->

`--joint-pass factored` refuses a plan whose dynamics hold a network, so it is no comparator here. The
direct route is run at 41 weights only, because its carrier grows with the square of the weights.

## What each route integrates

An entry is one number per compartment. A walk is one evaluation of the right-hand side's tape on
those entries. The contracted route takes the same accepted steps as network-forward on the same
stepper, because both decide steps on the state's value alone.

<!-- counts:start -->
| weights | random effects | stepper | contracted, forward entries | contracted, backward entries | network-forward entries | accepted steps | forward walks | backward walks | network-forward steps |
|---:|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 41 | 1 | vern7_jet | 3 | 6 | 142 | 541 | 5410 | 4869 | 541 |
| 41 | 2 | vern7_jet | 6 | 8 | 286 | 530 | 5300 | 4770 | 530 |
| 41 | 4 | vern7_jet | 15 | 12 | 725 | 512 | 5120 | 4608 | 512 |
| 125 | 1 | vern7_jet | 3 | 6 | 394 | 532 | 5320 | 4788 | 532 |
| 125 | 2 | vern7_jet | 6 | 8 | 790 | 520 | 5200 | 4680 | 520 |
| 125 | 4 | vern7_jet | 15 | 12 | 1985 | 505 | 5050 | 4545 | 505 |
| 394 | 1 | vern7_jet | 3 | 6 | 1201 | 539 | 5390 | 4851 | 539 |
| 394 | 2 | vern7_jet | 6 | 8 | 2404 | 524 | 5240 | 4716 | 524 |
| 394 | 4 | vern7_jet | 15 | 12 | 6020 | 511 | 5110 | 4599 | 511 |
<!-- counts:end -->

## Agreement as the solver's tolerance tightens

The contracted gradient differentiates the steps of its own stepper. Against `network_forward` on the
same stepper it is the same gradient to rounding (criterion A1). Against `rodas4_jet`, another
discretization, the difference must vanish with the solver's tolerance. Each entry is the largest
difference over the gradient's largest entry, at 41 weights and two random effects.

<!-- accuracy:start -->
| rtol | atol | contracted adjoint, tsit45_jet | contracted adjoint, vern7_jet |
|---:|---:|---:|---:|
| 1e-08 | 1e-10 | 2.98e-07 | 3.10e-07 |
| 1e-09 | 1e-11 | 3.35e-08 | 2.29e-08 |
| 1e-10 | 1e-12 | 3.34e-09 | 2.37e-09 |
| 1e-11 | 1e-13 | 3.88e-10 | 3.25e-10 |
<!-- accuracy:end -->

The other accuracy criteria are tests in
`crates/mantra-information/tests/contracted_adjoint_gradient.rs`: a closed-form oracle whose modes are
solved again from the prior mean at every difference (A3), the direct, log-determinant and
mode-correction terms each against the existing route's (A4), and equal bytes at 1, 2 and 8 threads
(A5).

## Whole fits of conventional models, beside FeRx

The question above is about networks. These are ordinary population models, timed as issue #437 timed
them ([`validation/ode_solver_cost`](../ode_solver_cost)): the same inputs and starts, with FeRx in the
same sitting. This part was added after the decision and has no rule. `forward` is MANTRA's plain
gradient route on the stepper named, and `factored` the declared factored joint pass, its fastest
before this one. FeRx solves `warfarin_ode_laplace` in closed form and integrates only `mm_oral_ode`.

![Time of a whole fit by gradient route, with FeRx](assets/conventional-fits.svg)

<!-- conventional:start -->
Computed at `0e77edd420`, one thread, load average 4.1 at the start. `mm_oral_ode` has 4 structural parameters and 2 random effects; `warfarin_ode_laplace` has 3 structural parameters and 3 random effects.

Median milliseconds of a whole fit (iterations):

| case | ODE tolerances | optimizer | default | forward vern7_jet | factored vern7_jet | contracted tsit45_jet | contracted vern7_jet | FeRx | largest difference in objective among MANTRA's fits |
|:---|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| `mm_oral_ode` | 1e-8/1e-10 | `lbfgs` | 3088 (47) | 1425 (55) | 1160 (50) | 1636 (55) | 1083 (52) | 1584 (39) | 9.9e-05 |
| `mm_oral_ode` | 1e-8/1e-10 | `bfgs` | 3058 (49) | 1326 (51) | 1119 (51) | 1508 (51) | 1032 (51) | 1579 (39) | 6.3e-05 |
| `mm_oral_ode` | 1e-11/1e-13 | `lbfgs` | 11638 (62) | 3225 (53) | 2988 (55) | 5904 (55) | 2532 (52) | 4728 (39) | 4.7e-09 |
| `mm_oral_ode` | 1e-11/1e-13 | `bfgs` | 9214 (50) | 3063 (51) | 2567 (51) | 5400 (51) | 2384 (51) | 4669 (39) | 5.5e-09 |
| `warfarin_ode_laplace` | 1e-8/1e-10 | `lbfgs` | 1324 (33) | 672 (36) | 484 (36) | 628 (36) | 507 (36) | not comparable | 2.0e-07 |
| `warfarin_ode_laplace` | 1e-8/1e-10 | `bfgs` | 1488 (41) | 713 (41) | 498 (41) | 651 (41) | 528 (41) | not comparable | 1.0e-07 |
| `warfarin_ode_laplace` | 1e-11/1e-13 | `lbfgs` | 4439 (39) | 1529 (39) | 1131 (39) | 2448 (39) | 1200 (39) | not comparable | 4.1e-09 |
| `warfarin_ode_laplace` | 1e-11/1e-13 | `bfgs` | 3937 (41) | 1379 (41) | 965 (41) | 2118 (41) | 1037 (41) | not comparable | 1.1e-10 |
<!-- conventional:end -->

On models this small the contracted adjoint is about level with the factored pass on the same
stepper: 7% to 15% faster on `mm_oral_ode` and 5% to 7% slower on `warfarin_ode_laplace`. Its saving
grows with the coordinates a forward route carries, and there are few here. On `mm_oral_ode` under
`vern7_jet` it takes about two thirds of FeRx's time at 1e-8/1e-10 and about half at 1e-11/1e-13;
MANTRA's default route takes about twice FeRx's. All of MANTRA's fits of a case agree in objective to
1e-4.

## Limits

- **This is the gradient call, not a fit.** The rule compares gradient calls that start from modes
  already found. A fit also searches every subject's mode at each point, on the same code under every
  route, and on these models that search costs more than the contracted gradient. The column "ratio
  from cold modes" holds one search and one gradient, and shows how much of the gain is left. The
  whole fits timed above are of conventional models.
- The preprint that proposed the method (doi 10.64898/2026.12.17.774778) could not be fetched and was
  not read. The identities were derived here.
- One model family, two compartments and eight subjects. Nothing is claimed for stiff systems, where
  the two explicit steppers this route needs are a poor choice.
- Curvature is not covered: a trust region still reads the forward closure.

## Reproduce

```sh
just on-demand contracted-adjoint
just on-demand contracted-adjoint-conventional   # needs the FeRx harness built
```
