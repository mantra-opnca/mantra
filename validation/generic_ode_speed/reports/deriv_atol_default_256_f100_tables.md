| case | start | optimizer | factor (deriv. atol) | wall s | vs factor 1 | iterations (ref / now) | objective shift (nats) | max param. dev. | max per-iteration objective diff | rtol 1e-9 objective shift | rtol 1e-9 param. dev. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| warfarin_ode_laplace | init_eta0 | rtr | 1 (1e-10) | 7.32 | +0.0% | 28 / 28 | +0.0e+00 | 0.0e+00 | 0.0e+00 | -2.5e-08 | 6.4e-08 |
| warfarin_ode_laplace | init_eta0 | rtr | 100 (1e-08) | 5.87 | -19.8% | 28 / 28 | -5.8e-08 | 5.5e-08 | 6.2e-05 | -2.5e-08 | 6.4e-08 |
| warfarin_ode_laplace | init_eta0 | lbfgs | 1 (1e-10) | 3.93 | +0.0% | 37 / 37 | +0.0e+00 | 0.0e+00 | 0.0e+00 | -8.7e-08 | 2.6e-04 |
| warfarin_ode_laplace | init_eta0 | lbfgs | 100 (1e-08) | 3.31 | -15.8% | 37 / 39 | -1.1e-07 | 2.8e-04 | 1.9e-03 | -8.7e-08 | 2.6e-04 |
| warfarin_ode_laplace | perturbed_eta0 | rtr | 1 (1e-10) | 10.43 | +0.0% | 42 / 42 | +0.0e+00 | 0.0e+00 | 0.0e+00 | -2.5e-08 | 6.4e-08 |
| warfarin_ode_laplace | perturbed_eta0 | rtr | 100 (1e-08) | 8.42 | -19.3% | 42 / 42 | -5.8e-08 | 5.5e-08 | 1.2e-04 | -2.5e-08 | 6.4e-08 |
| warfarin_ode_laplace | perturbed_eta0 | lbfgs | 1 (1e-10) | 3.89 | +0.0% | 36 / 36 | +0.0e+00 | 0.0e+00 | 0.0e+00 | -5.2e-07 | 6.8e-04 |
| warfarin_ode_laplace | perturbed_eta0 | lbfgs | 100 (1e-08) | 3.27 | -15.9% | 36 / 37 | -3.7e-07 | 6.1e-04 | 5.8e-02 | -5.2e-07 | 6.8e-04 |
| mm_oral_ode | init_eta0 | rtr | 1 (1e-10) | 10.63 | +0.0% | 21 / 21 | +0.0e+00 | 0.0e+00 | 0.0e+00 | +3.1e-07 | 1.4e-06 |
| mm_oral_ode | init_eta0 | rtr | 100 (1e-08) | 8.55 | -19.6% | 21 / 21 | -5.3e-07 | 1.7e-05 | 4.5e-04 | +3.1e-07 | 1.4e-06 |
| mm_oral_ode | init_eta0 | lbfgs | 1 (1e-10) | 11.18 | +0.0% | 46 / 46 | +0.0e+00 | 0.0e+00 | 0.0e+00 | -2.1e-05 | 4.8e-04 |
| mm_oral_ode | init_eta0 | lbfgs | 100 (1e-08) | 9.18 | -17.9% | 46 / 42 | +4.0e-05 | 3.9e-04 | 2.7e-01 | -2.1e-05 | 4.8e-04 |
| mm_oral_ode | perturbed_eta0 | rtr | 1 (1e-10) | 10.60 | +0.0% | 22 / 22 | +0.0e+00 | 0.0e+00 | 0.0e+00 | +3.1e-07 | 1.4e-06 |
| mm_oral_ode | perturbed_eta0 | rtr | 100 (1e-08) | 8.52 | -19.6% | 22 / 22 | -5.3e-07 | 1.7e-05 | 2.4e-04 | +3.1e-07 | 1.4e-06 |
| mm_oral_ode | perturbed_eta0 | lbfgs | 1 (1e-10) | 11.00 | +0.0% | 50 / 50 | +0.0e+00 | 0.0e+00 | 0.0e+00 | -2.0e-05 | 5.8e-04 |
| mm_oral_ode | perturbed_eta0 | lbfgs | 100 (1e-08) | 9.92 | -9.8% | 50 / 54 | +1.7e-05 | 3.9e-04 | 7.2e-03 | -2.0e-05 | 5.8e-04 |

Solver counts per order, `[solves, steps, Newton iterations, linear-solver setups]`:

| case | start | optimizer | factor | value | first | second | higher |
|---|---|---|---|---|---|---|---|
| warfarin_ode_laplace | init_eta0 | rtr | 1 | [1926, 685646, 807666, 59307] | [880, 382787, 2972932, 34480] | [2581, 497407, 0, 0] | [290, 150490, 232206, 20648] |
| warfarin_ode_laplace | init_eta0 | rtr | 100 | [1926, 685651, 807662, 59316] | [880, 382874, 2976448, 34435] | [2581, 405340, 0, 0] | [290, 115327, 176192, 10893] |
| warfarin_ode_laplace | init_eta0 | lbfgs | 1 | [3820, 1351146, 1590391, 115859] | [10, 4320, 33544, 383] | [2872, 552319, 1508, 159] | [370, 173270, 256763, 21045] |
| warfarin_ode_laplace | init_eta0 | lbfgs | 100 | [3673, 1299909, 1529827, 111831] | [10, 4314, 33484, 386] | [2925, 461212, 1440, 145] | [390, 143441, 204045, 13651] |
| warfarin_ode_laplace | perturbed_eta0 | rtr | 1 | [3076, 1098369, 1291479, 94537] | [1240, 539434, 4193520, 47720] | [3838, 740648, 0, 0] | [410, 212765, 328328, 29232] |
| warfarin_ode_laplace | perturbed_eta0 | rtr | 100 | [3079, 1099431, 1292551, 94667] | [1240, 539599, 4192841, 47995] | [3840, 602905, 0, 0] | [410, 163038, 249064, 15368] |
| warfarin_ode_laplace | perturbed_eta0 | lbfgs | 1 | [3865, 1369595, 1613153, 119169] | [10, 4318, 33519, 386] | [3013, 580046, 0, 0] | [360, 168658, 249981, 20540] |
| warfarin_ode_laplace | perturbed_eta0 | lbfgs | 100 | [3869, 1371074, 1614750, 119297] | [10, 4320, 33582, 391] | [3026, 476119, 0, 0] | [370, 136083, 193589, 12954] |
| mm_oral_ode | init_eta0 | rtr | 1 | [3794, 1758544, 2157325, 138472] | [1340, 792850, 6353568, 58896] | [4233, 941197, 0, 0] | [440, 325449, 465869, 41694] |
| mm_oral_ode | init_eta0 | rtr | 100 | [3794, 1758524, 2157323, 138460] | [1340, 792850, 6353566, 58896] | [4233, 750565, 0, 0] | [440, 241412, 343329, 23446] |
| mm_oral_ode | init_eta0 | lbfgs | 1 | [8906, 4224303, 5193620, 338322] | [20, 11776, 94280, 870] | [7068, 2326473, 51363, 5426] | [920, 576273, 790068, 59282] |
| mm_oral_ode | init_eta0 | lbfgs | 100 | [8323, 3950573, 4857533, 316907] | [20, 11776, 94280, 870] | [6606, 1963241, 51138, 5389] | [840, 399379, 541847, 34970] |
| mm_oral_ode | perturbed_eta0 | rtr | 1 | [3822, 1744511, 2134778, 135949] | [1340, 789130, 6324686, 58456] | [4323, 950730, 0, 0] | [440, 324642, 464707, 41760] |
| mm_oral_ode | perturbed_eta0 | rtr | 100 | [3822, 1744510, 2134818, 135945] | [1340, 789130, 6324684, 58456] | [4323, 756871, 0, 0] | [440, 240462, 342079, 23468] |
| mm_oral_ode | perturbed_eta0 | lbfgs | 1 | [9330, 4405392, 5414192, 349890] | [20, 11776, 94280, 870] | [7440, 2115678, 46934, 4860] | [1000, 625274, 857607, 64284] |
| mm_oral_ode | perturbed_eta0 | lbfgs | 100 | [9472, 4471772, 5495801, 354912] | [20, 11776, 94279, 870] | [7746, 1871043, 47011, 4830] | [1080, 512628, 695546, 44930] |

Convergence, `rtr`, benchmark point, shift against a fit at rtol 1e-11 / atol 1e-13 (factor 1):

| case | rtol | atol | factor | objective shift (nats) | max param. dev. | wall s |
|---|---|---|---|---|---|---|
| warfarin_ode_laplace | 1e-08 | 1e-10 | 1 | +2.62e-08 | 6.5e-08 | 7.3 |
| warfarin_ode_laplace | 1e-08 | 1e-10 | 100 | -3.15e-08 | 1.2e-07 | 5.9 |
| warfarin_ode_laplace | 1e-08 | 1e-10 | 10000 | -1.51e-06 | 6.9e-07 | 4.9 |
| warfarin_ode_laplace | 1e-09 | 1e-11 | 1 | -5.61e-09 | 1.4e-09 | 9.8 |
| warfarin_ode_laplace | 1e-09 | 1e-11 | 100 | -6.91e-09 | 8.7e-09 | 7.9 |
| warfarin_ode_laplace | 1e-09 | 1e-11 | 10000 | -3.94e-08 | 1.5e-07 | 6.5 |
| warfarin_ode_laplace | 1e-10 | 1e-12 | 1 | +3.50e-10 | 2.0e-10 | 13.3 |
| warfarin_ode_laplace | 1e-10 | 1e-12 | 100 | -3.42e-10 | 2.3e-09 | 10.8 |
| warfarin_ode_laplace | 1e-10 | 1e-12 | 10000 | -1.49e-08 | 8.4e-09 | 8.8 |
| mm_oral_ode | 1e-08 | 1e-10 | 1 | -2.98e-07 | 1.5e-06 | 10.5 |
| mm_oral_ode | 1e-08 | 1e-10 | 100 | -8.26e-07 | 1.6e-05 | 8.5 |
| mm_oral_ode | 1e-08 | 1e-10 | 10000 | +1.82e-07 | 5.7e-06 | 7.0 |
| mm_oral_ode | 1e-09 | 1e-11 | 1 | -4.96e-08 | 6.4e-08 | 14.6 |
| mm_oral_ode | 1e-09 | 1e-11 | 100 | -7.42e-08 | 1.2e-06 | 11.6 |
| mm_oral_ode | 1e-09 | 1e-11 | 10000 | -3.64e-07 | 2.0e-06 | 9.7 |
| mm_oral_ode | 1e-10 | 1e-12 | 1 | -1.36e-09 | 1.3e-08 | 20.6 |
| mm_oral_ode | 1e-10 | 1e-12 | 100 | -3.58e-09 | 1.5e-07 | 16.4 |
| mm_oral_ode | 1e-10 | 1e-12 | 10000 | +2.90e-09 | 6.4e-08 | 13.5 |
