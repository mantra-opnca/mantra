# Spike E3 (#22): delay differential equations with constant lags

Research spike, not a validation gate. Question: can MANTRA integrate and differentiate
$x'(t) = f(x(t), x(t - \tau_1), \dots, x(t - \tau_m), p)$ with constant lags (literal or parameter)
and an explicit history $x = \phi(t)$ for $t \le t_0$, by the method of steps over the diffsol 0.16.2
driver it already has?

- Method under test: `crates/mantra-engine/examples/differential_dde_spike.rs`. It drives diffsol
  directly through `OdeBuilder::rhs_implicit` closures, as `ode.rs` does, and keeps its own history
  store. No production code is changed.
- Oracles: `crates/mantra-reference/src/dde.rs`. They share no algorithm with the method under test:
  - the exact method-of-steps closed form of $y' = b\,y(t) + a\,y(t - \tau)$, a polynomial times
    $e^{bu}$ plus a constant on each interval, with boluses added by superposition of the
    fundamental solution;
  - a fixed-step RK4 over a grid holding every propagated breakpoint, with its own per-step Hermite
    store, halved until the Richardson estimate is at most $10^{-11}$.
- Derivative references: Richardson-extrapolated central differences of those oracles, with the
  RK4 step counts held fixed, so that the differenced map is smooth in $p$.
- Every number below is in `../reports/dde.json`, written by
  `cargo run --release -p mantra-engine --example differential_dde_spike` in 0.14 s.

## Verdict

**Go, with first-order sensitivities included, under the six changes to the plan listed under
"Contradictions to the plan".** With those changes, both `tsit45` and `bdf`:

- converge to the closed form as the tolerance tightens (`tsit45` reaches $1.7 \times 10^{-13}$ at
  $10^{-12}$);
- hold a bolus's propagated discontinuities to tolerance;
- give first-order sensitivities with respect to rate parameters and to parameter lags that agree
  with the oracles' differences on a linear problem, a nonlinear delayed-feedback model and a
  two-lag problem: under `tsit45` within ten times the solve tolerance (at most $6.9 \times
  10^{-10}$ at $10^{-10}$, the feedback model's lag), under `bdf` within about a hundred times it
  ($1.1 \times 10^{-8}$ on the feedback model's $k$ at $10^{-10}$).

Second order is reachable but not validated. Refuse it in the first slice (see "Derivative orders").

## Contradictions to the plan

1. **A cubic Hermite history of $(t, y, y')$ at accepted steps is not enough.** With it, `tsit45`'s
   error on $y' = -y(t - 1)$ stalls at about $5.7 \times 10^{-5}$ whatever the tolerance (T1).
   - Why: the cubic is an order below the stepper, and the error estimator cannot see it.
   - Evidence: the right-hand side read from a piecewise cubic history makes the local solution a
     low-degree polynomial, so the embedded estimate is near zero and the steps grow to the lag.
   - What works: adding the stepper's own dense-output value at each step's midpoint, with $f$
     there, gives quintic Hermite pieces. The error then follows the tolerance: $1.4 \times 10^{-11}$
     at $10^{-10}$ and $1.7 \times 10^{-13}$ at $10^{-12}$.
   - The history must therefore be at least of the stepper's order. That costs
     $8(1 + 4w)$ bytes per node instead of $8(1 + 2w)$, where $w$ is the stored width.
2. **A node's $y'$ must be $f$ re-evaluated at the accepted point, never the solver's
   `state().dy`.** BDF's `dy` is `diff[:,1] / h` (bdf.rs:1476-1477), and its history derivative is
   off by $10^{-1}$ (T2).
3. **A propagated breakpoint needs a restart, not only a stop.** Stopping without restarting is no
   better than ignoring the breakpoint (T5: `stop_only` against `no_propagated_breakpoints`):
   - `tsit45`'s first-same-as-last stage carries the left-hand $f$ across it;
   - BDF's difference array carries the history across it.
4. **A restart's first step must be the driver's.** diffsol's estimate is $\min(100 h_0, h_1)$ with
   $h_0 = 0.01\,|y|/|y'|$ (state.rs:801-863). At $y(1) = 0$ with $\mathrm{atol} = 10^{-12}$ that is
   about $10^{-18}$, so BDF fails with `StepSizeTooSmall` (bdf.rs:558-562).
   - Carrying the previous step fixes the failure but loses BDF accuracy at loose tolerances, where
     BDF restarts at order 1.
   - The rule used here works in every case: diffsol's estimate, raised to $10^{-3}$ of the last
     step that did not end on a stop where it is smaller (T4).
5. **"Segments no longer than the smallest lag" has to be stop times.** diffsol 0.16.2 has no
   maximum step (problem.rs:98-130). The driver must therefore arm a stop at most
   $\tau_{\min}$ past each segment start, which puts a floor on the step count: at least one step
   per $\tau_{\min}$.
6. **Restarting at $t_{\mathrm{disc}} + k\tau$ is necessary for first order with a parameter lag,
   but not sufficient.**
   - Wherever an order-0 jump of $x$ at $t_j$ propagates through a lag, the sensitivity jumps at
     $t_j + \tau_k$ by $\Delta s = (f^- - f^+)\,\partial\tau_k/\partial p$.
   - Order-0 jump sources: a bolus, a reset, $x(t_0) \ne \phi(t_0)$, or a step history.
   - Without that jump, $\partial y/\partial\tau$ is wrong by $O(1)$: 0.72 to 1.04 in T6 and T7.
   - With it, $\partial y/\partial\tau$ agrees to $10^{-10}$ to $10^{-12}$.
   - This includes the ordinary PK case of a zero history with a dose at $t_0$ (fixture
     `history_0_initial_2_a_jump_at_t0`).

## diffsol 0.16.2 API evidence

Paths are under `~/.cargo/registry/src/*/diffsol-0.16.2/src/`.

| Where | Finding |
| --- | --- |
| `ode_solver/checkpointing.rs:16-23` | `HermiteInterpolator<V>` holds private `ys`, `ydots`, `ts` |
| `ode_solver/checkpointing.rs:52-54` | `HermiteInterpolator::new(ys, ydots, ts)` is public: a whole trajectory in one call |
| `ode_solver/checkpointing.rs:91-120` | the only other filler, `reset(solver, state0, state1)`, clears and re-solves between two checkpoints; there is no push of one accepted step |
| `ode_solver/checkpointing.rs:132-143` | `interpolate` returns `None` outside `[ts[0], ts[last]]`, finds the step by a linear `position()` scan and cannot choose a side at a repeated time |
| `lib.rs:419-421` | `Checkpointing`, `CheckpointingPath`, `HermiteInterpolator` are re-exported |
| `ode_solver/method.rs:106-125` | `interpolate` / `interpolate_dy` cover the current step only |
| `ode_solver/bdf.rs:1093-1103` | BDF refuses an interpolation time outside the current step; so do the explicit RK steppers (`runge_kutta.rs:1094`, `1103`) |
| `ode_solver/bdf.rs:1476-1477` | BDF's `state.dy` is `diff[:,1] / h`, not $f(t, y)$ |
| `ode_solver/problem.rs:98-130` | `OdeSolverOptions` has no maximum step |
| `ode_solver/problem.rs:172` | `OdeSolverProblem::t0` is public: a restart moves `t0` and constructs a solver from the same problem |
| `ode_solver/bdf.rs:694-731`, `1591-1599` | `set_stop_time` shortens the step to land within $100\varepsilon(\lvert t\rvert + \lvert h\rvert)$ and returns `TstopReached`; the solver continues without a restart |
| `ode_solver/state.rs:801-863` | first step $\min(100 h_0, h_1)$, $h_0 = 0.01\,\lvert y\rvert / \lvert y'\rvert$ in the error norm |
| `ode_solver/bdf.rs:558-562`, `problem.rs:139` | `StepSizeTooSmall` below `min_timestep = 1e-13` |
| `ode_solver/builder.rs:192-199` | `rhs_implicit` closures have no `'static` or `Send` bound: they can read a shared `Rc<RefCell<History>>` |

`HermiteInterpolator` therefore cannot be the history:

- it cannot grow one accepted step at a time;
- it is cubic, which point 1 above rules out;
- it has no left and right limits at a jump;
- its search is linear.

The spike's own store holds flat `ts`, `ys`, `dys` and an optional midpoint sample. It uses a
binary search, reads the right limit at a segment's first instant and the left limit after it, and
keeps two nodes at a time where $y$ or $y'$ jumps.

## Tables

### T1. Convergence to the closed form

Fixture: $y' = -y(t-1)$, $\phi = 1$, $t \in [0, 10]$, with breakpoints at the integers. Each cell is
the largest absolute error over 19 outputs, with the step count in brackets. The column header is
the tolerance ($\mathrm{rtol} = \mathrm{atol}$).

| history | stepper | breakpoints | 1e-4 | 1e-6 | 1e-8 | 1e-10 | 1e-12 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cubic | tsit45 | none | 2.6e-03 (59) | 2.8e-05 (51) | 5.7e-05 (56) | 1.7e-06 (115) | 5.7e-05 (37) |
| cubic | tsit45 | stop | 7.8e-05 (27) | 7.8e-05 (28) | 5.7e-05 (51) | 5.7e-05 (36) | 5.7e-05 (37) |
| cubic | tsit45 | stop_restart | 2.5e-05 (64) | 2.9e-05 (78) | 3.6e-06 (94) | 5.8e-06 (108) | 1.8e-06 (209) |
| cubic | bdf | none | 4.7e-04 (205) | 1.0e-05 (248) | 2.1e-07 (402) | 1.2e-08 (578) | 7.3e-09 (891) |
| cubic | bdf | stop | 5.3e-04 (193) | 6.1e-06 (236) | 6.6e-08 (370) | 1.0e-08 (578) | 1.4e-08 (894) |
| cubic | bdf | stop_restart | 4.1e-06 (329) | 2.1e-06 (327) | 9.9e-08 (432) | 1.1e-08 (584) | 5.8e-09 (1032) |
| quintic | tsit45 | none | 2.6e-03 (59) | 1.0e-05 (45) | 2.8e-07 (75) | 6.6e-10 (108) | 1.8e-13 (200) |
| quintic | tsit45 | stop | 3.8e-07 (27) | 1.3e-07 (51) | 2.7e-09 (70) | 1.7e-11 (92) | 1.8e-13 (200) |
| quintic | tsit45 | stop_restart | 1.3e-07 (64) | 1.8e-07 (90) | 2.6e-09 (98) | 1.4e-11 (124) | 1.7e-13 (229) |
| quintic | bdf | none | 4.5e-04 (228) | 6.0e-06 (234) | 1.2e-07 (342) | 4.2e-09 (491) | 8.3e-11 (773) |
| quintic | bdf | stop | 5.0e-04 (208) | 6.2e-06 (296) | 7.7e-08 (341) | 3.8e-09 (506) | 6.3e-11 (802) |
| quintic | bdf | stop_restart | 2.2e-05 (248) | 2.4e-07 (389) | 1.0e-07 (485) | 3.9e-09 (589) | 4.9e-11 (901) |

These rows use the default first step (floored). With diffsol's own estimate, BDF `stop_restart`
fails at $10^{-12}$ (T4). On this problem the breakpoints at the integers are discontinuities of
order 2 and higher, so a stop without a restart already helps `tsit45`. A bolus's order-0 and
order-1 breakpoints need the restart (T5).

### T2. History interpolation error

Fixture: as T1. Each error is the largest over 5000 probes in $[0, 10]$ or over the nodes.

| history | stepper | node $y'$ | tolerance | node error | interpolation error | interpolated $y'$ error | steps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cubic | tsit45 | f re-evaluated | 1e-06 | 7.5e-05 | 1.6e-04 | 8.7e-04 | 59 |
| cubic | tsit45 | f re-evaluated | 1e-08 | 1.3e-05 | 5.4e-05 | 4.4e-04 | 70 |
| cubic | tsit45 | f re-evaluated | 1e-10 | 1.8e-05 | 6.7e-05 | 5.2e-04 | 104 |
| cubic | bdf | f re-evaluated | 1e-06 | 8.3e-06 | 8.3e-06 | 4.4e-04 | 255 |
| cubic | bdf | f re-evaluated | 1e-08 | 3.5e-07 | 5.4e-07 | 1.6e-05 | 317 |
| cubic | bdf | f re-evaluated | 1e-10 | 5.8e-08 | 2.2e-07 | 7.1e-06 | 527 |
| cubic | bdf | solver dy | 1e-08 | 1.7e-04 | 2.2e-03 | 9.4e-02 | 934 |
| quintic | tsit45 | f re-evaluated | 1e-06 | 2.6e-07 | 8.4e-07 | 3.3e-06 | 56 |
| quintic | tsit45 | f re-evaluated | 1e-08 | 2.7e-09 | 7.1e-09 | 8.1e-08 | 72 |
| quintic | tsit45 | f re-evaluated | 1e-10 | 2.0e-11 | 6.7e-11 | 2.0e-09 | 111 |
| quintic | bdf | f re-evaluated | 1e-06 | 6.7e-06 | 7.9e-06 | 9.4e-04 | 256 |
| quintic | bdf | f re-evaluated | 1e-08 | 1.8e-07 | 1.8e-07 | 2.0e-05 | 368 |
| quintic | bdf | f re-evaluated | 1e-10 | 4.4e-09 | 4.5e-09 | 2.6e-07 | 490 |
| quintic | bdf | solver dy | 1e-08 | 3.3e-05 | 9.2e-04 | 9.1e-02 | 909 |

With the quintic store, the interpolation error is within a factor of 3.4 of the node error. The
derivative of the interpolant is one to two orders worse than its value. That is why the lag tangent
reads $x'(t - \tau)$ as $f$ evaluated at $t - \tau$ from the store, not as the interpolant's slope.

### T3. Memory (tolerance $10^{-8}$)

L0 is $y' = -y(t-1)$ on $[0, 10]$. "Feedback" is the nonlinear model of T7 on $[0, 30]$, with four
sensitivity directions, so its stored width is 5. "Bytes trimmed" is the store kept only behind the
lookback window: $\tau_{\max}$ for values, and $2\tau_{\max}$ with a parameter lag.

| model | history | stepper | sensitivities | bytes/node | nodes per unit time | nodes in lookback window | bytes trimmed | bytes untrimmed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L0 | cubic | tsit45 | no | 24 | 7.5 | 15 | 360 | 1800 |
| L0 | quintic | tsit45 | no | 40 | 7.7 | 15 | 600 | 3080 |
| L0 | quintic | tsit45 | yes | 136 | 7.3 | 20 | 2720 | 9928 |
| feedback | quintic | tsit45 | yes | 168 | 9.1 | 49 | 8232 | 45864 |
| L0 | cubic | bdf | no | 24 | 32.2 | 73 | 1752 | 7728 |
| L0 | quintic | bdf | no | 40 | 37.3 | 73 | 2920 | 14920 |
| L0 | quintic | bdf | yes | 136 | 40.3 | 110 | 14960 | 54808 |
| feedback | quintic | bdf | yes | 168 | 45.9 | 268 | 45024 | 231504 |

### T4. Restart cost

Fixture: L0. Stops fall at the 19 outputs, at the integers and at every $t_{\mathrm{seg}} + \tau$.
"Restart at every stop" forces 19 more restarts.

| stepper | tolerance | first step after a restart | restart at every stop | max error | steps | restarts | wall (us) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| tsit45 | 1e-08 | diffsol estimate | no | 2.6e-09 | 96 | 4 | 96 |
| tsit45 | 1e-08 | diffsol estimate | yes | 1.6e-09 | 147 | 23 | 147 |
| tsit45 | 1e-08 | carried | no | 2.7e-09 | 62 | 4 | 60 |
| tsit45 | 1e-08 | floored (default) | no | 2.6e-09 | 98 | 4 | 90 |
| tsit45 | 1e-08 | floored (default) | yes | 1.6e-09 | 147 | 23 | 148 |
| tsit45 | 1e-12 | floored (default) | no | 1.7e-13 | 229 | 4 | 204 |
| bdf | 1e-08 | diffsol estimate | no | 8.5e-08 | 454 | 4 | 222 |
| bdf | 1e-08 | diffsol estimate | yes | 6.2e-08 | 1130 | 23 | 572 |
| bdf | 1e-08 | carried | no | 1.3e-07 | 420 | 4 | 226 |
| bdf | 1e-08 | floored (default) | no | 1.0e-07 | 485 | 4 | 234 |
| bdf | 1e-08 | floored (default) | yes | 8.1e-08 | 1026 | 23 | 511 |
| bdf | 1e-12 | diffsol estimate | no | fails: step size too small at t = 1 | | | |
| bdf | 1e-12 | carried | no | 8.4e-11 | 830 | 4 | 425 |
| bdf | 1e-12 | floored (default) | no | 4.9e-11 | 901 | 4 | 491 |

- Constructing a solver from the built problem costs 390 ns (`tsit45`) or 510 ns (`bdf`) and two
  right-hand-side evaluations.
- The real cost of a restart is the stepper's warm-up:
  - `tsit45`: about 2.6 extra steps per restart;
  - `bdf`: about 36 extra steps per restart with diffsol's estimate, and about 29 with the floored
    step, because BDF falls back to order 1.

### T5. A bolus at $t_d = 0.7$ and its propagated breakpoints

Fixture: $y' = -0.5\,y(t) - 0.4\,y(t - 1)$, $\phi = 1$, a bolus of 2 at $0.7$, $t \in [0, 6]$.

- The bolus makes $y$ jump at $0.7$ (order 0). That jump puts a jump in $y'$ at
  $t_d + \tau = 1.7$, in $y''$ at $2.7$, and so on.
- `without_bolus_propagation` stops and restarts at the $k\tau$ propagated from $t_0$ but not at
  $1.7, 2.7, \dots$. It isolates the bolus's breakpoints.

| stepper | variant | tolerance | max error before 1.7 | max error after 1.7 | steps | restarts |
| --- | --- | --- | --- | --- | --- | --- |
| tsit45 | no_propagated_breakpoints | 1e-06 | 1.2e-04 | 1.5e-04 | 42 | 1 |
| tsit45 | without_bolus_propagation | 1e-06 | 6.0e-10 | 4.6e-05 | 58 | 5 |
| tsit45 | stop_only | 1e-06 | 3.0e-10 | 1.1e-04 | 58 | 1 |
| tsit45 | stop_and_restart | 1e-06 | 6.0e-10 | 1.2e-09 | 63 | 10 |
| tsit45 | no_propagated_breakpoints | 1e-10 | 1.6e-09 | 1.4e-08 | 139 | 1 |
| tsit45 | without_bolus_propagation | 1e-10 | 7.1e-12 | 9.1e-09 | 142 | 5 |
| tsit45 | stop_and_restart | 1e-10 | 7.1e-12 | 9.1e-12 | 122 | 10 |
| tsit45 | no_propagated_breakpoints | 1e-12 | 4.1e-12 | 7.2e-11 | 271 | 1 |
| tsit45 | stop_and_restart | 1e-12 | 8.2e-14 | 1.1e-13 | 237 | 10 |
| bdf | no_propagated_breakpoints | 1e-06 | 4.1e-06 | 2.0e-05 | 223 | 1 |
| bdf | without_bolus_propagation | 1e-06 | 3.9e-08 | 9.1e-06 | 357 | 5 |
| bdf | stop_only | 1e-06 | 4.0e-06 | 1.9e-05 | 290 | 1 |
| bdf | stop_and_restart | 1e-06 | 3.9e-08 | 4.3e-08 | 416 | 10 |
| bdf | no_propagated_breakpoints | 1e-10 | 3.6e-10 | 8.3e-10 | 638 | 1 |
| bdf | without_bolus_propagation | 1e-10 | 5.2e-10 | 1.9e-09 | 743 | 5 |
| bdf | stop_and_restart | 1e-10 | 5.2e-10 | 6.4e-10 | 738 | 10 |

- Restarting at $1.7$ and $2.7$ cuts the error after $t_d + \tau$ by these factors at a tolerance of
  $10^{-6}$:
  - `tsit45`: about $4 \times 10^4$ ($4.6 \times 10^{-5}$ to $1.2 \times 10^{-9}$);
  - `bdf`: about 200 ($9.1 \times 10^{-6}$ to $4.3 \times 10^{-8}$).
- At $10^{-10}$ the factor is still 1000 for `tsit45` and 3 for `bdf`.
- The other tolerances are in the report.

### T6. First order, linear problem, against the exact closed form

Fixture: $a = -0.4$, $b = -0.5$, $\tau = 1$, with $\tau$ a parameter. Each cell is the largest
absolute error over the outputs.

- The finite-difference reference is good to $7 \times 10^{-13}$ to $1.8 \times 10^{-12}$
  (Richardson estimate).
- The largest $\lvert\partial y/\partial\tau\rvert$ is 0.23 to 0.65.
- The order-0 source is: none in the first fixture; $x(0) = 2 \ne \phi = 0$ in the second (it
  reaches the lag at $t = 1$); the bolus at $0.7$ in the third (it reaches the lag at $1.7$).

| fixture | stepper | jump correction | tolerance | value | $\partial/\partial a$ | $\partial/\partial b$ | $\partial/\partial\tau$ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| no order-0 source | tsit45 | yes | 1e-10 | 1.4e-12 | 3.8e-12 | 1.2e-11 | 3.0e-12 |
| no order-0 source | bdf | yes | 1e-10 | 2.7e-10 | 1.7e-09 | 1.0e-09 | 6.3e-10 |
| $x(0) = 2$, $\phi = 0$ | tsit45 | yes | 1e-10 | 2.2e-12 | 4.7e-12 | 1.8e-11 | 3.1e-12 |
| $x(0) = 2$, $\phi = 0$ | tsit45 | no | 1e-10 | 2.2e-12 | 5.1e-12 | 1.8e-11 | 7.2e-01 |
| $x(0) = 2$, $\phi = 0$ | bdf | yes | 1e-10 | 2.6e-10 | 1.8e-09 | 1.3e-09 | 1.2e-09 |
| $x(0) = 2$, $\phi = 0$ | bdf | no | 1e-10 | 3.2e-10 | 9.3e-10 | 1.4e-09 | 7.2e-01 |
| bolus at 0.7 | tsit45 | yes | 1e-08 | 1.8e-10 | 4.1e-10 | 1.5e-09 | 5.7e-08 |
| bolus at 0.7 | tsit45 | yes | 1e-10 | 2.1e-12 | 4.7e-12 | 1.9e-11 | 1.4e-10 |
| bolus at 0.7 | tsit45 | no | 1e-10 | 2.1e-12 | 4.7e-12 | 1.9e-11 | 7.4e-01 |
| bolus at 0.7 | bdf | yes | 1e-10 | 3.8e-10 | 1.0e-09 | 1.3e-09 | 4.4e-10 |
| bolus at 0.7 | bdf | no | 1e-10 | 4.0e-10 | 1.1e-09 | 1.2e-09 | 7.4e-01 |

**The kink.** At an observation on the moving breakpoint ($t_{\mathrm{obs}} = t_d + \tau = 1.7$),
the closed form's one-sided derivatives in $\tau$ are $-0.178$ (forward) and $0.622$ (backward).
They differ by $0.800$, which is the predicted sensitivity jump $-a\Delta = 0.8$. $y(t_{\mathrm{obs}};
\tau)$ is continuous with no derivative there.

### T7. First order, nonlinear delayed feedback, against the RK4 oracle

Fixture: $x' = -k x + r / (1 + (x(t - \tau)/K)^4)$ with $k = 0.5$, $r = 2$, $K = 1.5$, $\tau = 2$,
$\phi = 0.5$, a bolus of 3 at $t = 5$, $t \in [0, 30]$, and 11 outputs.

- Oracle: Richardson estimate $8.7 \times 10^{-12}$; 3843 steps of $h = 2^{-7}$; 3.3 ms.
- Finite-difference reference: estimate $3.3 \times 10^{-10}$.
- The largest sensitivities in magnitude are 3.8 ($k$), 0.94 ($r$), 0.99 ($K$) and 1.8 ($\tau$).

| stepper | jump correction | tolerance | value | $k$ | $r$ | $K$ | $\tau$ | steps | wall (us) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tsit45 | yes | 1e-06 | 5.3e-08 | 3.9e-07 | 8.2e-08 | 2.2e-07 | 7.7e-07 | 138 | 439 |
| tsit45 | yes | 1e-08 | 8.1e-10 | 6.1e-09 | 1.5e-09 | 1.3e-09 | 5.8e-09 | 265 | 724 |
| tsit45 | yes | 1e-10 | 1.8e-11 | 8.6e-11 | 4.1e-11 | 3.8e-11 | 6.9e-10 | 601 | 1543 |
| tsit45 | no | 1e-10 | 2.1e-11 | 8.9e-11 | 4.1e-11 | 3.8e-11 | 1.0e+00 | 585 | 1490 |
| bdf | yes | 1e-06 | 1.7e-06 | 1.5e-05 | 3.9e-06 | 7.6e-06 | 2.4e-05 | 880 | 1224 |
| bdf | yes | 1e-08 | 2.4e-08 | 3.1e-07 | 6.6e-08 | 6.5e-08 | 3.6e-07 | 1464 | 1880 |
| bdf | yes | 1e-10 | 7.5e-10 | 1.1e-08 | 1.5e-09 | 2.4e-09 | 9.1e-09 | 2556 | 3351 |
| bdf | no | 1e-10 | 8.7e-10 | 1.1e-08 | 1.7e-09 | 4.1e-09 | 1.0e+00 | 2506 | 3269 |

### T8. Two lags

Fixture: $x' = -0.2x - 0.6\,x(t-1) - 0.3\,x(t-1.7)$, $\phi = 1$, $t \in [0, 12]$. Its breakpoints
are $i + 1.7j$ to depth 5. The RK4 oracle's estimate is $3.2 \times 10^{-12}$ and the
finite-difference reference's is $8.3 \times 10^{-11}$.

| stepper | tolerance | value | $a_1$ | $\tau_1$ | $\tau_2$ | steps |
| --- | --- | --- | --- | --- | --- | --- |
| tsit45 | 1e-08 | 3.6e-10 | 2.6e-09 | 3.0e-09 | 1.4e-09 | 129 |
| tsit45 | 1e-10 | 8.0e-12 | 4.9e-11 | 1.4e-10 | 1.0e-10 | 202 |
| bdf | 1e-08 | 9.4e-09 | 8.4e-08 | 6.2e-08 | 3.9e-08 | 838 |
| bdf | 1e-10 | 4.2e-10 | 3.8e-09 | 1.7e-09 | 1.3e-09 | 1142 |

## Derivative orders

**First order: validated** for `tsit45` and `bdf` (T6, T7, T8), with respect to:

- rate parameters;
- literal lags (nothing to differentiate);
- parameter lags, including two at once.

It is a forward augmented system:

$$
s_p' = f_x s_p + \sum_k f_{x_k}\left(s_p(t - \tau_k) - x'(t - \tau_k)\,\frac{\partial \tau_k}{\partial p}\right) + f_p ,
$$

with these parts:

- the delayed sensitivities are read from the same history as the states;
- $x'(t - \tau_k)$ is $f$ evaluated at $t - \tau_k$ from the store, or $\phi'$ before $t_0$, so the
  lookback is $2\tau_{\max}$;
- the jump $\Delta s_p = (f^- - f^+)\,\partial\tau_k/\partial p$ is applied at $t_j + \tau_k$ for
  every order-0 source $t_j$;
- the derivative of a record at a moving kink, $t_{\mathrm{obs}} = t_j + \tau_k(p)$, does not exist
  and must be refused.

**Second order: reachable, not built, and the slice should refuse it.**

- What it needs:
  - the stored width grows to $n(1 + n_p + n_p(n_p+1)/2)$, for example from 5 to 15 for the
    feedback model, so the store grows threefold;
  - the lag-lag terms need $x''(t - \tau)$, which is $f$ differentiated along the stored solution,
    so the lookback grows to $3\tau_{\max}$;
  - it needs a second family of jump corrections. The first-order jump of $s$ at $t_j + \tau$ is
    itself an order-0 jump, so the second-order sensitivity jumps at $t_j + \tau$ and again at
    $t_j + 2\tau$. $x''(t-\tau)$ also carries a delta there.
- None of this is validated here.
- Cost: roughly three times the first-order state and store, plus the derivation and its oracle
  checks.
- Consequence: any consumer that reads second-order sensitivities of a `generic_ode` plan must
  refuse a delayed plan by name until that work exists.

## Typed refusals a production slice needs

- **State-dependent delay** ($\tau$ depends on $x$): the breakpoints move with the solution, need
  root-finding, and the derivative theory is different.
- **Vanishing delay**: refuse a lag that is not positive at evaluation, and a literal 0. A parameter
  lag goes on a positive chart with a declared positive floor.
  - Cost grows like $1/\tau_{\min}$, because at least one step is taken per $\tau_{\min}$.
- **Distributed delay** $\int k(s)\,x(t - s)\,ds$: refuse, and point to transit compartments (the
  linear chain trick the grammar already expresses).
- **Neutral delay**, $x'(t - \tau)$ on the right-hand side: discontinuities do not smooth out, so
  none of the above holds.
- **Delay DAE**: a mass matrix or an algebraic state with a delayed read.
- **Moving discontinuity**: with a parameter lag, refuse the derivative, never the value, of a
  record within a declared tolerance of $t_j + \tau_k(p)$ for an order-0 source $t_j$. The sources
  are a bolus, a reset, $x(t_0) \ne \phi(t_0)$, or a step history.
  - Refuse a model-triggered event or state-dependent dose whose time depends on $p$, if its jump
    reaches a lag: the correction would need $\partial t_j/\partial p$.
- **Delayed reads outside `generic_ode` derivatives**: observations, event conditions, likelihood
  expressions.
- **Back ends not tested here**: `esdirk34`, `rodas4`, the jet steppers, kernel programs and the
  JIT, the checkpointed adjoint (a DDE's adjoint has advanced arguments), and `affine_split`.

## Memory and runtime bounds

- **Per stored node**: $8(1 + 4w)$ bytes for the quintic store, with $w = n(1 + n_p)$:
  - 40 B for a value-only scalar state;
  - 168 B for one state and four sensitivity directions.
- **Nodes per unit time at a tolerance of $10^{-8}$** (T3):
  - `tsit45`: 7 to 9;
  - `bdf`: 32 to 46;
  - never fewer than $1/\tau_{\min}$, because of the stop rule.
- **Trimming**: the store needs only the lookback window, $\tau_{\max}$ for values and
  $2\tau_{\max}$ with a parameter lag (and $3\tau_{\max}$ for second order). Trimmed, the
  worst case measured here is 45 KB, for the feedback model under BDF with sensitivities.
  Untrimmed, it grows linearly with the horizon: 232 KB over 30 time units.
- **Read cost**: each delayed read is a binary search plus a quintic evaluation per stored
  component. With lag tangents, each right-hand side reads $m$ lags plus $m^2$ second-level lags.
- **Restart cost**: construction is under 1 µs. The cost is the warm-up: 2 to 3 steps for
  `tsit45`, about 30 for `bdf` (T4).
- **Restart count**: each order-0 or order-1 source with $m$ lags gives up to
  $\sum_{k=1}^{5} m^k$ breakpoints to depth 5: 5 for one lag and 62 for two.
- **A full feedback solve with four sensitivities** takes 0.7 ms with `tsit45` or 1.9 ms with `bdf`
  at $10^{-8}$.
  - These timings carry the spike's per-call allocations and finite-difference Jacobian-vector
    products. They are not a production cost estimate.
- **Probes past the store**: diffsol's first-step probe evaluates $f$ at $t_0 + h_0$. When that is
  more than $\tau$ ahead, the store extrapolates its last piece. It happened once per run at
  $10^{-12}$ (counted in `history_lookups_past_the_store`).
  - Only the first step's estimate reads it. A production driver should count it, or bound the
    probe to stay within $\tau_{\min}$ of the restart.

## Proposed production slice (the plan, amended)

1. **Grammar**: a `delayed` expression leaf `{state, lag}`, with `lag` a positive literal or a
   parameter reference on a positive chart. It is legal only in `generic_ode` derivatives, and
   every other site refuses it by name.
2. **Per-state `history`**, required for every state a `delayed` leaf reads. It is a function of
   time, differentiated by the expression differentiator for $\phi'$, or a typed time-value series
   with declared interpolation.
   - The series knots are breakpoint sources of the interpolation's order: step 0, linear 1.
   - $x(t_0) \ne \phi(t_0)$ is an order-0 source.
3. **Driver**: a method-of-steps drive on `bdf` and `tsit45`:
   - stops at most $\tau_{\min}$ apart;
   - a restart (`t0` moved on the same problem) at every bolus, reset and propagated breakpoint, to
     a declared depth (5 here);
   - the history store as in this spike: $(t, y, f)$ plus a dense-output midpoint sample per
     accepted step, left and right limits at a repeated time, trimmed behind the lookback;
   - the driver's own first step after a restart;
   - probes past the store counted.
4. **Value-only and first order in the same slice.** First order is validated here, including
   parameter lags, on condition of:
   - the jump correction at $t_j + \tau_k$;
   - the moving-kink refusal.
5. **Second order refused by name.** Every consumer that needs it refuses a delayed plan.

## Owner decisions

1. **The quintic (dense-midpoint) history.** It is required for `tsit45` to converge at all
   (T1, T2), so the slice cannot use the planned "$(t, y, y')$ Hermite" store as written. The cost
   is 1.7× the bytes per node. Alternative: a cubic store with a step cap well below
   $\tau_{\min}$, not measured here.
2. **First order in the first slice** (validated) or value-only first, as planned.
3. **Second order.** Which production objectives does a delayed plan need?
   - A first-order-only slice reaches simulation, VPCs and first-order-gradient fits.
   - It does not reach any objective that reads second-order sensitivities. Building second order
     is a separate validated step: three times the state, a $3\tau$ lookback, and new jump
     corrections at $t_j + \tau$ and $t_j + 2\tau$.
4. **The breakpoint depth and the first-step floor ($10^{-3}$ of the carried step).** Numerical
   policy: should they be declared tolerances or fixed constants?
5. **The moving-kink tolerance.** Refuse the derivative of a record within a declared distance of
   $t_j + \tau_k(p)$, or within a multiple of the solve tolerance?
