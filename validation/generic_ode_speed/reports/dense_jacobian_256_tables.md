| case | optimizer | baseline s | now s | change | iterations (base / now) | objective shift (nats) | max param. dev. | max per-iteration objective diff | rtol 1e-9 objective shift | rtol 1e-9 param. dev. | rtol 1e-9 per-iteration diff |
|---|---|---|---|---|---|---|---|---|---|---|---|
| warfarin_ode_laplace | lbfgs | 3.99 | 3.95 | -1.0% | 37 / 37 | +0.0e+00 | 0.0e+00 | 0.0e+00 | -8.7e-08 | 2.6e-04 | 1.8e-03 |
| warfarin_ode_laplace | rtr | 8.06 | 7.31 | -9.3% | 28 / 28 | +4.1e-13 | 2.9e-11 | 5.4e-06 | -2.5e-08 | 6.4e-08 | 4.8e-05 |
| mm_oral_ode | lbfgs | 10.99 | 10.96 | -0.3% | 46 / 46 | +0.0e+00 | 0.0e+00 | 0.0e+00 | -2.1e-05 | 4.8e-04 | 2.6e-02 |
| mm_oral_ode | rtr | 11.97 | 10.55 | -11.9% | 21 / 21 | +2.2e-13 | 2.0e-10 | 4.5e-07 | +3.1e-07 | 1.4e-06 | 1.9e-04 |

Solver counts per order, `[solves, steps, Newton iterations, linear-solver setups]`, baseline then now:

| case | optimizer | order | baseline | now |
|---|---|---|---|---|
| warfarin_ode_laplace | lbfgs | value | [3820, 1351146, 1590391, 115859] | [3820, 1351146, 1590391, 115859] |
| warfarin_ode_laplace | lbfgs | first | [10, 4318, 33552, 389] | [10, 4320, 33544, 383] |
| warfarin_ode_laplace | lbfgs | second | [2872, 552319, 1508, 159] | [2872, 552319, 1508, 159] |
| warfarin_ode_laplace | lbfgs | higher | [370, 173270, 256763, 21045] | [370, 173270, 256763, 21045] |
| warfarin_ode_laplace | rtr | value | [1928, 686458, 808601, 59368] | [1926, 685646, 807666, 59307] |
| warfarin_ode_laplace | rtr | first | [880, 382827, 2974299, 34668] | [880, 382787, 2972932, 34480] |
| warfarin_ode_laplace | rtr | second | [2582, 497658, 0, 0] | [2581, 497407, 0, 0] |
| warfarin_ode_laplace | rtr | higher | [290, 150439, 232217, 20662] | [290, 150490, 232206, 20648] |
| mm_oral_ode | lbfgs | value | [8906, 4224303, 5193620, 338322] | [8906, 4224303, 5193620, 338322] |
| mm_oral_ode | lbfgs | first | [20, 11776, 94280, 870] | [20, 11776, 94280, 870] |
| mm_oral_ode | lbfgs | second | [7068, 2326473, 51363, 5426] | [7068, 2326473, 51363, 5426] |
| mm_oral_ode | lbfgs | higher | [920, 576273, 790068, 59282] | [920, 576273, 790068, 59282] |
| mm_oral_ode | rtr | value | [3794, 1758546, 2157340, 138479] | [3794, 1758544, 2157325, 138472] |
| mm_oral_ode | rtr | first | [1340, 792850, 6353566, 58896] | [1340, 792850, 6353568, 58896] |
| mm_oral_ode | rtr | second | [4233, 941197, 0, 0] | [4233, 941197, 0, 0] |
| mm_oral_ode | rtr | higher | [440, 325467, 465852, 41614] | [440, 325449, 465869, 41694] |

| case | build | tape share of first-order solve | rhs | jac | sens (batched columns) | first-order share of `rtr` solve time |
|---|---|---|---|---|---|---|
| warfarin_ode_laplace | stage 3 | 77% | 10% | 72% | 17% | 18% |
| mm_oral_ode | stage 3 | 75% | 16% | 68% | 15% | 25% |
| warfarin_ode_laplace | stage 4 | 48% | 57% | 0% | 43% | 8% |
| mm_oral_ode | stage 4 | 48% | 59% | 0% | 41% | 12% |
