# One ODE solver chosen per fit (issue #476)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just per-fit-solver`; a smoke run never writes it.

<!-- per-fit-provenance:start -->
Run at `a99957d6` on arm64 Darwin (load average 3 at the start: the machine is shared, so only the ratio of two alternating arms is read), 1 repeats, one thread, 11 minutes in all.
<!-- per-fit-provenance:end -->

<!-- per-fit-verdict:start -->
| part | limit | measured | outcome |
|---|---|---|---|
| (a) no new failure | at most 0 | new: none. Not converged under today's: stiff_start_easy_optimum lbfgs. Under the choice: stiff_start_easy_optimum lbfgs | pass |
| (b) stiff models, per_fit / today | 1.25, or 1.5 after a restart | worst 1.00, no stiff fit restarted. Over: none | pass |
| (c) objective | solver error 1e-06 relative; estimates 0.001 nats | largest solver error 2.6e-07, largest excess 0.0e+00 nats. Failing: none | pass |
| (d) ordinary models, today / per_fit | geometric mean 1.5, worst per_fit / today 1.1 | 2.45, worst 1.00 (mm_oral_long_follow_up lbfgs) | pass |
| same bytes at every thread count | every arm | differing: none | pass |
<!-- per-fit-verdict:end -->

<!-- per-fit-figure:start -->
![Wall time of a fit left to choose its solver over the same fit on today's solver, by model and optimizer, with the declared limits](assets/per_fit_solver-smoke.png)
<!-- per-fit-figure:end -->

<!-- per-fit-cost:start -->
| kind | model | optimizer | today, s | per_fit, s | ratio | iterations today | iterations per_fit | the fit ran on |
|---|---|---|---:|---:|---:|---:|---:|---|
| stiff | `stiff_binding` (dev) | `lbfgs` | 26.56 | 26.49 | 1.00 | 25 | 25 | kept today's |
| stiff | `stiff_binding_64x` | `lbfgs` | 18.17 | 18.11 | 1.00 | 24 | 24 | kept today's |
| stiff | `stiff_binding_poor_start` | `lbfgs` | 30.62 | 30.27 | 0.99 | 34 | 34 | kept today's |
| stiff | `mm_stiff` | `lbfgs` | 0.89 | 0.58 | 0.66 | 10 | 10 | `vern7_jet` |
| stiff | `easy_start_stiff_optimum` | `lbfgs` | 55.23 | 55.01 | 1.00 | 68 | 68 | kept today's |
| stiff | `stiff_start_easy_optimum` | `lbfgs` | 60.53 | 60.21 | 0.99 | 52 (not converged) | 52 (not converged) | kept today's |
| ordinary | `mm_oral_ode` (dev) | `lbfgs` | 3.71 | 1.19 | 0.32 | 47 | 50 | `vern7_jet` |
| ordinary | `warfarin_ode` | `lbfgs` | 1.35 | 0.49 | 0.36 | 33 | 36 | `vern7_jet` |
| ordinary | `mm_oral_poor_start` | `lbfgs` | 6.02 | 1.99 | 0.33 | 65 | 70 | `vern7_jet` |
| ordinary | `mm_oral_many_doses` | `lbfgs` | 88.02 | 25.52 | 0.29 | 35 | 37 | `vern7_jet` |
| ordinary | `mm_oral_long_follow_up` | `lbfgs` | 5.09 | 5.11 | 1.00 | 23 | 23 | kept today's |
<!-- per-fit-cost:end -->

<!-- per-fit-choice:start -->
| model | optimizer | reason | probe steps, explicit / today's | failed probe solves | iterations thrown away | objectives / gradients thrown away |
|---|---|---|---:|---:|---:|---:|
| `stiff_binding` | `lbfgs` | `stiff_at_start` | 75886 / 17361 | 20 |  |  |
| `stiff_binding_64x` | `lbfgs` | `stiff_at_start` | 27500 / 17499 | 36 |  |  |
| `stiff_binding_poor_start` | `lbfgs` | `stiff_at_start` | 65934 / 15972 | 18 |  |  |
| `mm_stiff` | `lbfgs` | `explicit_takes_fewer_steps` | 6152 / 7632 | 0 |  |  |
| `easy_start_stiff_optimum` | `lbfgs` | `stiff_at_start` | 70626 / 15229 | 12 |  |  |
| `stiff_start_easy_optimum` | `lbfgs` | `stiff_at_start` | 75886 / 17361 | 20 |  |  |
| `mm_oral_ode` | `lbfgs` | `explicit_takes_fewer_steps` | 1600 / 9300 | 0 |  |  |
| `warfarin_ode` | `lbfgs` | `explicit_takes_fewer_steps` | 880 / 3730 | 0 |  |  |
| `mm_oral_poor_start` | `lbfgs` | `explicit_takes_fewer_steps` | 1000 / 5900 | 0 |  |  |
| `mm_oral_many_doses` | `lbfgs` | `explicit_takes_fewer_steps` | 43747 / 282679 | 0 |  |  |
| `mm_oral_long_follow_up` | `lbfgs` | `explicit_takes_more_steps` | 11368 / 10761 | 0 |  |  |
<!-- per-fit-choice:end -->

<!-- per-fit-objective:start -->
| model | optimizer | objective, today | objective, per_fit | today - its reference | per_fit - its reference | references, per_fit - today |
|---|---|---:|---:|---:|---:|---:|
| `stiff_binding` | `lbfgs` | 1579.983562 | 1579.983562 | -4.6e-07 | -4.6e-07 | +0.0e+00 |
| `stiff_binding_64x` | `lbfgs` | 1665.136839 | 1665.136839 | -6.0e-06 | -6.0e-06 | +0.0e+00 |
| `stiff_binding_poor_start` | `lbfgs` | 1579.983562 | 1579.983562 | +4.3e-08 | +4.3e-08 | +0.0e+00 |
| `mm_stiff` | `lbfgs` | -136.595668 | -136.595670 | +1.4e-06 | -2.8e-07 | -2.3e-07 |
| `easy_start_stiff_optimum` | `lbfgs` | 1665.136859 | 1665.136859 | -4.9e-06 | -4.9e-06 | +0.0e+00 |
| `stiff_start_easy_optimum` | `lbfgs` | 1837.615387 | 1837.615387 | -4.7e-04 | -4.7e-04 | +0.0e+00 |
| `mm_oral_ode` | `lbfgs` | -59.478717 | -59.478811 | -7.5e-07 | +1.4e-07 | -9.5e-05 |
| `warfarin_ode` | `lbfgs` | -43.372737 | -43.372737 | -2.0e-08 | +6.2e-09 | -2.3e-07 |
| `mm_oral_poor_start` | `lbfgs` | -59.478728 | -59.478810 | -7.5e-07 | +1.4e-07 | -8.2e-05 |
| `mm_oral_many_doses` | `lbfgs` | 5.050048 | 5.050041 | -6.6e-07 | +2.6e-08 | -7.5e-06 |
| `mm_oral_long_follow_up` | `lbfgs` | 189.968969 | 189.968969 | +7.5e-08 | +7.5e-08 | +0.0e+00 |
<!-- per-fit-objective:end -->

<!-- per-fit-failures:start -->
Every run returned a fit.
<!-- per-fit-failures:end -->

<!-- evidence-tier: smoke -->
