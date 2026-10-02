# generic_ode fit cost (issue #253)

Research evidence for "generic_ode fitting is ~40-100x slower than FeRx at matched tolerance". Measure-and-rank
only: no production default changes here. Case: `validation/ferx/cases/warfarin_ode_laplace`, `rtr`, one thread,
from the case starting point (28 iterations to convergence, 1170 subject evaluations).

Regenerate: `just generic-ode-speed-profile` (builds a `profiling` binary, samples one fit with macOS `sample(1)`,
about 2 min) and `just generic-ode-speed-plots`. Both are on-demand and not part of `just validation`. The
tolerance sweep and stepper-policy tables were produced by one-off runs recorded in `reports/`; the sweep used a
throwaway build with `rtol` read from an environment variable, which is not in the tree.

## 0. Largest finding: the conditional-mode line search spends most of its solves at the ODE noise floor

The profile below measures cost per solve. The larger lever is the *number* of solves. `lbfgs`, FeRx's algorithm class,
is as slow as `rtr` here, so the gap is not an `rtr` artifact, and it is dominated by the per-subject conditional
mode search (`damped_newton_eta_search` and `backtracking_line_search` in `mantra-engine/src/lib.rs`).

Tracing every line search in the first 8 `lbfgs` iterations on `warfarin_ode_laplace` (2,183 searches; this trace is in
the patch, not in `reports/`):

| line-search outcome | searches | value-only solves each |
|---|---|---|
| accepted at the full step | 921 | 2 |
| accepted after backtracking | 391 | 3-20 |
| **failed all 20 halvings** | **871** | **21** |

The failing searches are the same point retried: gradient norm 4.5e-4, predicted decrease `g.d` about 1e-11. That is
far below what the objective can resolve, because the ODE is solved at rtol 1e-8 and the objective carries solver noise
of that order, while `eta_tolerance` is an absolute gradient norm of 1e-5. The Armijo test cannot pass, so the search
shrinks the radius by 4x and retries up to about 20 times, 21 whole-subject solves per attempt. About 77% of the
line-search solves (19k of 25k) were in failed searches. 25% of mode searches in the whole fit end unconverged anyway,
which is the `generic_ode` mode-not-converged finding (#250).

**Experiment** (`experiments/mode_search_noise_step.patch`, not in the tree): when the predicted decrease is below the
objective's noise (`|g.d| < 10 x 1e-8 x max(1, |obj|)`), take the full Newton step without evaluating the objective,
and stop when the next gradient norm is not at least halved. Gradients come from the sensitivity equations and are
better behaved than the objective at this tolerance. Two simpler variants tell why the step matters: stopping at the
first failed search, or declaring convergence at the stall, left the outer `lbfgs` struggling (44 and 73 iterations,
`converged=False`), because the mode was then less precise than the retries had made it.

![mode search](mode_search.png)

`reports/mode_search_<case>.json`, one thread, each arm run alone from the case starting point:

| case | arm | wall (s) | outer iterations | converged | unconverged mode searches | value-only solves | max parameter dev. vs first arm |
|---|---|---|---|---|---|---|---|
| warfarin_ode_laplace | `lbfgs` (default backend) | 128 | 41 | yes | 242 / 954 | 115,359 | reference |
| | `lbfgs` + noise step | 96 | 43 | yes | 4 / 1284 | 4,460 | 1.7e-5 |
| | `lbfgs`, `implicit-adjoint` (stalls) | 67 | 42 | **no** | 283 / 1504 | 137,853 | 2.2e-6 |
| | `lbfgs`, `implicit-adjoint` + noise step | **18.5** | 39 | yes | 4 / 1234 | 4,136 | 1.1e-5 |
| | `rtr` | 98 | 28 | yes | 201 / 1170 | 92,756 | 9.6e-6 |
| | `rtr` + noise step | 67 | 28 | yes | 0 / 1170 | 1,985 | 3.0e-5 |
| mm_oral_ode | `lbfgs` | 290 | 40 | no | 659 / 2327 | 298,485 | reference |
| | `lbfgs` + noise step | 200 | 51 | no | 7 / 5767 | 15,213 | 7.5e-5 |
| | `lbfgs`, `implicit-adjoint` + noise step | **34** | 41 | no | 7 / 2427 | 9,021 | 3.1e-5 |

Final objectives agree to 3e-7 on warfarin (-43.372738) and 3e-6 on `mm_oral_ode` (-59.47882), and parameters to
7.5e-5 relative or better, so the fits reach the same optimum. The `implicit-adjoint` gradient backend (third-order jets only, width 112 instead of 310) is already
available but looks slower or unconverged by itself, because its extra mode searches hit the same stall; with the
noise step it is the fastest arm. FeRx's `nlopt_lbfgs` takes 2.4 s and 3.6 s on these cases, so the gap on the
`lbfgs` arms goes from 54x and 81x to 8x and 9x. `mm_oral_ode`'s outer `lbfgs` still reports `converged=no`
with or without the change; that is a separate outer-loop question not examined here.

After the change the profile (`profile_warfarin_ode_laplace_lbfgs_adjoint_noisestep.png`, 22 s fit) is second-order
solves 58%, higher-order (width 112) 37%, value-only 5%. Allocation is now the largest self-time family (34%), then jet
tensor indexing/products (31%).

**Allocation.** In that profile, `malloc`/`free` is 46% of the time inside second-order solves (9% in higher-order,
15% in value-only), concentrated in `SecondOrderDual` tape execution, whose Hessian is a `Vec<Vec<f64>>` allocated per
operation. A throwaway swap of the CLI's global allocator for `mimalloc` (bitwise-identical objectives and solve
counts, `reports/mode_search_warfarin_ode_laplace_mimalloc.json`) gives:

| arm | system allocator | mimalloc |
|---|---|---|
| `lbfgs` | 128 s | 112 s |
| `lbfgs`, `implicit-adjoint` + noise step | 18.5 s | **13.1 s** |
| `rtr` | 98 s | 84 s |

That is another 1.15x-1.4x for a one-line, numerically neutral change, and it leaves the best arm 5.5x from FeRx
(2.4 s). The remaining allocation is a design issue (nested `Vec`s per dual), which flat or stack storage would remove
rather than make cheaper.

**Tolerance, revisited.** Section 2's sweep found rtol 1e-5 and looser breaks the fit. With the noise step that is no
longer so (`reports/mode_search_tolerance_warfarin_ode_laplace.json`, throwaway `rtol` from an environment variable,
`atol` = 1e-2 x rtol, noise threshold scaled to rtol; objective difference is against the same arm at rtol 1e-8):

| rtol | `lbfgs` + adjoint + noise step | converged | `rtr` + noise step | converged | objective shift (nats) |
|---|---|---|---|---|---|
| 1e-8 | 18.5 s | yes | 67 s | yes | reference |
| 1e-7 | 14.0 s | yes | 51 s | yes | 4e-6 |
| 1e-6 | 10.4 s | no | 41 s | yes | 1e-5 |
| 1e-5 | 8.4 s | no | 29 s | yes | 3e-4 |
| 1e-4 | 6.6 s | no | 25 s | yes | 3e-3 |

So the earlier "breaks the fit" was largely the same line-search stall, and a tolerance knob (#251) now buys up to
another 1.8x (rtol 1e-6, 1e-5 nats) to 2.8x (rtol 1e-4, 3e-3 nats) on top, at a cost in the optimum that the user must
choose. The outer `lbfgs` reports unconverged from rtol 1e-6 up (the objective noise then reaches its own
tolerance); `rtr` converges throughout. Parameter deviations were not recorded for these runs.

Caveats: two cases, one thread, single runs; the patch is an experiment (environment variables, thread-local flag, no
tests) and is not the proposed implementation; "converged" for a mode that stops at the noise floor is a semantic
choice that has not been made (the experiment reports it converged); the noise threshold is a constant tied to rtol 1e-8
and would need to follow the tolerance knob (#251).

## 1. Where the time goes

![profile](profile_warfarin_ode_laplace.png)

Sampled inclusive time over the first 60 s of the fit, attributed to the solve order that owns it
(`reports/profile_warfarin_ode_laplace.json`):

| order | solves | BDF steps | steps/solve | state width | sampled time | time per step vs value-only |
|---|---|---|---|---|---|---|
| value | 92,756 | 32.96M | 355 | 2 | 17% | 1x |
| first | 880 | 0.38M | 435 | 14 | 4.7% | 24x |
| second | 7,285 | 3.09M | 424 | 28 | 23.6% | 15x |
| higher | 290 | 0.15M | 519 | 310 | **54.6%** | **701x** |

Self time by code family: jet tensor indexing/products 52%, allocation 18%, tape execution 7%, solver and linear
algebra 5%, other 18%. `sample` is statistical: shares are good to a few points.

**The issue's framing is incomplete.** Value-only solves are 91% of solves and steps but 17% of time. The 290
higher-order solves (the Laplace Hessian's third/fourth derivatives) are over half of wall time, and each BDF step
there costs about 700 value-only steps although the state is only 155x wider.

## 2. Hypotheses, measured

| | hypothesis | result | speedup available |
|---|---|---|---|
| H1 | per-step jet overhead | **Supported, and the dominant cost; attribution below.** Higher-order step cost grows faster than width (155x wider, 701x per step); tensor index arithmetic is 52% of self time. | the lever, but see below |
| H2 | jet width | **Supported, measured (section below).** The fit already uses the `Hessian` grading; cost per step grows as width^1.4, so halving the width saves about 2.6x per step. | ~2x-4x on the 55% share, only with a narrower grading that still yields the Hessian |
| H3 | value-only step control | **Measured, does not pay (section below).** Per fit iteration it is 1.5x faster, but the loosened derivative accuracy costs 45 iterations instead of 28, so wall time is 105 s against 97 s. | none as tried |
| H4 | Newton mode search second-order solves | Second-order solves are 23.6% of time, about one per mode iteration (mean 5.8 iterations per subject evaluation). A first-order mode search cannot remove more than that share. | <= ~1.3x |
| H5 | stepper default | **Negative** (table below). `bdf` everywhere is fastest. | none |
| H6 | tolerance policy | Helps once, then breaks the fit (table below). | ~1.8x at best |

### Inside the higher-order solve

The profile figure's fourth panel and `reports/profile_warfarin_ode_laplace.json` split each solve order's
inclusive call tree by what the subtree is (a node goes to the first matching category):

| order | RHS tape execution | Jacobian build | block LU | other solver glue |
|---|---|---|---|---|
| value | 48% | 6% | 0% | 46% |
| first | 71% | 0.5% | 0% | 28% |
| second | 51% | 17% | 17% | 15% |
| higher | **92%** | 1.6% | 1.0% | 5.5% |

Drilling into the 92% (higher order): essentially all of the tape time is the jet operation itself, and of the
jet operations 73% is `leibniz_sum` (the product), 11% `compose_scalar_owned`, 8% `Tensor4` indexing and 4%
`Grading::offset`. Roughly `0.92 x 0.73` = two thirds of every higher-order solve, about **36% of the fit's wall
time**, is `HigherOrderDual` products. The Jacobian and the linear solve together are under 3% there, so no
solver-side change (Jacobian reuse, a different LU, a different stepper) can move the dominant cost. At second
order the Jacobian and LU matter more (34% together) but that bucket is 23% of the fit. `sample` is statistical:
shares are good to a few points, and the two runs used for this table agree on the higher-order share
(54.6% and 54.3%).

Inside `leibniz_sum` itself (self time by function, three runs agree to a few points):

| function | share of `leibniz_sum` time |
|---|---|
| `tensor::binomial` | 40% |
| `Grading::offset` | 19% |
| the multiply-add loop (`leibniz_sum` self) | 18% |
| `get` (order dispatch) | 16% |
| `Grading::eta_len` | 6% |

So about 80% of the product is index arithmetic: each of the 2^k terms per canonical index reads both operands
through `get`, and every `Tensor3`/`Tensor4` read recomputes a colex rank with binomials. Removing it entirely
would save about `0.36 x 0.8` = 29% of fit wall time, **about 1.4x overall, as an upper bound**. The earlier
static-table `binomial` micro-experiment recovered 8% of that. That bounds the structural tensor-access fix:
real, no numerical change, but not a path to the 40-100x gap.

### H3: value-only error control

A throwaway change gave every derivative slot an `atol` of 1e30 at the second- and higher-order run sites, so
only each compartment's value slot controls the step (not in the tree; `reports/h3_value_only_error_norm.json`):

| | baseline | value-only error norm |
|---|---|---|
| wall (s) | 97 | 105 |
| iterations | 28 | 45 |
| second-order steps per solve | 424 | 304 |
| higher-order steps per solve | 519 | 263 |
| second-order error-test failures | 58,182 | 1,589 |
| objective at the end | -43.37274 | -43.37280 |

Per iteration it is faster (3.5 s against 2.3 s): the derivative components were forcing the higher-order solve to
take twice the steps, more than the earlier 1.2x bound allowed for. But the less accurate derivatives
weaken the exact-Hessian trust-region steps, so the fit takes 45 iterations and ends up no faster overall.
The same optimum is reached. This mirrors H6's finding that derivative accuracy is load-bearing for this
optimizer. A middle setting (derivative `atol` loose but finite) was not tried.

### H5: stepper policy

![stepper policy](stepper_policy.png)

Each fit run alone to convergence (`reports/stepper_policy_warfarin_ode_laplace.json`):

| policy | wall (s) | iterations | converged | max relative parameter deviation vs default |
|---|---|---|---|---|
| bdf everywhere (default) | 100 | 28 | yes | reference |
| value-only: rodas4 | 119 | 28 | yes | 2.0e-5 |
| higher-order: rodas4_jet | 384 | 28 | yes | 2.0e-5 |
| higher-order: esdirk34 | 659 | 28 | yes | 2.0e-5 |
| second- and higher-order: rodas4_jet | 763 | 29 | yes | 1.5e-5 |

All policies reach the same optimum. The stepper is not the bottleneck; this agrees with the issue's own finding
that swapping steppers did not help. Telemetry step counts for the `rodas4` family are not comparable to BDF's
(they omit some solves), which is the missing-counter item in the plan.

### H6: tolerance

![tolerance sweep](tolerance_sweep.png)

(`reports/tolerance_sweep_warfarin_ode_laplace.json`; atol = 1e-2 x rtol, single runs.)

| rtol | converged | iterations | max relative parameter deviation vs 1e-8 | wall (s) |
|---|---|---|---|---|
| 1e-4 | no | 81 | 1.3e-2 | 141 |
| 1e-5 | no (hit the 300 cap) | 300 | 3.4e-4 | 764 |
| 1e-6 | yes | 28 | 3.4e-5 | 58 |
| 1e-7 | yes | 29 | 1.4e-5 | 106 |
| 1e-8 | yes | 28 | reference | 104 |

Loosening to 1e-4 or 1e-5 makes the fit fail, not just run faster: derivative error from the solver breaks the
exact-Hessian trust-region search. Only 1e-6 helps (about 1.8x). A tolerance knob is therefore worth having
(coordinate with #251, which owns the knob) but cannot close a 40-100x gap.

### H1 micro-experiment: a cheaper `binomial`

`tensor::binomial` is the top self-time symbol. A throwaway change replacing it with a static Pascal table cut the
3-iteration fit from 11.0 s (11.96, 11.02, 11.08) to 10.2 s (10.98, 10.15, 10.17), about 8%
(`reports/binomial_table_experiment.json`); reverted. Index arithmetic is smeared across the whole
`Grading::offset`/`colex_rank`/`get` path: every Leibniz product reads each operand through a sort and rank per
access, so a real fix is structural (rank-ordered iteration, or avoiding per-access ranking), not a micro-optimization.
This is consistent with #123's earlier lookup-table regression noted at `Grading::offset`.

### H2: jet width

![higher-order width](higher_order_width.png)

`just generic-ode-width-sweep` runs one joint higher-order solve on a 2-state linear
chain (`reports/higher_order_width_sweep.json`, bdf, mean of 5 solves) against parameter count, for each
`GradingPolicy`:

| policy | dimension 3 | dimension 5 | dimension 9 | fitted cost-per-step exponent in width |
|---|---|---|---|---|
| dense: width / us per step | 70 / 32 | 252 / 149 | 1430 / 1503 | 1.29 |
| hessian: width / us per step | 44 / 18 | 102 / 56 | 290 / 254 | 1.41 |
| hessian_vector: width / us per step | 32 / 10 | 62 / 20 | 146 / 52 | 1.10 |

Findings:

- The fit's higher-order width (310) matches the `Hessian` grading at dimension 9 (290), so production already
  runs the graded jet, not the dense one. H2 is therefore about going narrower than `Hessian`, not about
  adopting grading.
- Step counts do not move with width (330-360 steps per solve), so width acts only through cost per step.
- Cost per step is superlinear in width (exponent about 1.4 for `Hessian`), which is consistent with the tensor
  index cost in H1: more slots, and more index arithmetic per slot.
- `hessian_vector` at dimension 9 costs 52 us/step against 254 for `hessian`, 4.9x less. It yields Hessian-vector
  products, not the full Hessian, so it is the lever only if the Laplace Hessian can be assembled from
  `d` such products (issue #129 explored this for the log-determinant gradient). Whether that nets out cheaper
  is not measured here: `d` solves at width 146 cost about `9 x 52 = 470 us/step`, against 254 us/step for one
  `Hessian` solve, so at this dimension the vector route loses unless the directions are batched.

The sweep is a synthetic chain, not warfarin, and wall time includes everything inside the solve call.

## 3. Ranking and decision gates

Measured speedup potential on this case, largest first:

0. **Mode-search line search at the noise floor** (section 0): 1.3x alone (`lbfgs`), 7x together with the existing `implicit-adjoint`
   backend on `lbfgs` (130 s to 18.5 s), 8.6x on `mm_oral_ode`; `rtr` 1.5x. Also explains #250.

1. **Reduce higher-order cost per step** (H1/H2): over half of wall time, 700x per step, and about 36% of the fit is `leibniz_sum`-based jet products alone. Either restructure the
   tensor access (structural, no numerical change), or narrow the differentiated width below the `Hessian`
   grading (changes the derivative chart; the obvious narrow grading loses once its `d` solves are counted).
   Neither is built.
2. **Tolerance knob** (H6): up to ~1.8x alone, but 1.8x-2.8x more once the line search is noise-aware (section 0); shared with #251.
3. **First-order mode search** (H4): <= ~1.3x, and a larger change to the mode search.
4. **Derivative components out of the error norm** (H3): measured, no net gain (1.5x per iteration, 1.6x more iterations).
5. **Different stepper** (H5): none.

Decision gates for the user (none taken):

- Whether to pursue structural tensor-access work in `HigherOrderDual`/`Grading` now.
- Whether to pursue a narrower-width design (H2); the sweep says the obvious candidate does not pay at this dimension.
- Whether to add the tolerance knob under #251 and what default.

Not done: `rodas4`/`rodas4_jet` RHS and Jacobian counters (they would not change the ranking) and a middle H3
setting (finite loose derivative `atol`).
