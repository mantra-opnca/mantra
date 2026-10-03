| case | start | optimizer | factor (deriv. atol) | wall s | vs factor 1 | iterations (ref / now) | objective shift (nats) | max param. dev. | max per-iteration objective diff | rtol 1e-9 objective shift | rtol 1e-9 param. dev. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| warfarin_ode_laplace | init_eta0 | rtr | 1 (1e-10) | 7.34 | +0.0% | 28 / 28 | +0.0e+00 | 0.0e+00 | 0.0e+00 | -2.5e-08 | 6.4e-08 |
| warfarin_ode_laplace | init_eta0 | rtr | 1000 (1e-07) | 5.36 | -26.9% | 28 / 28 | -3.5e-07 | 1.8e-07 | 1.9e-03 | -2.5e-08 | 6.4e-08 |
| warfarin_ode_laplace | init_eta0 | rtr | 10000 (1e-06) | 4.89 | -33.4% | 28 / 28 | -1.5e-06 | 7.6e-07 | 1.6e-03 | -2.5e-08 | 6.4e-08 |
| warfarin_ode_laplace | init_eta0 | lbfgs | 1 (1e-10) | 3.93 | +0.0% | 37 / 37 | +0.0e+00 | 0.0e+00 | 0.0e+00 | -8.7e-08 | 2.6e-04 |
| warfarin_ode_laplace | init_eta0 | lbfgs | 1000 (1e-07) | 2.93 | -25.5% | 37 / 35 | -2.3e-07 | 1.8e-04 | 8.6e-03 | -8.7e-08 | 2.6e-04 |
| warfarin_ode_laplace | init_eta0 | lbfgs | 10000 (1e-06) | 2.71 | -31.0% | 37 / 34 | -1.5e-07 | 1.6e-04 | 3.5e-02 | -8.7e-08 | 2.6e-04 |
| warfarin_ode_laplace | perturbed_eta0 | rtr | 1 (1e-10) | 10.61 | +0.0% | 42 / 42 | +0.0e+00 | 0.0e+00 | 0.0e+00 | -2.5e-08 | 6.4e-08 |
| warfarin_ode_laplace | perturbed_eta0 | rtr | 1000 (1e-07) | 7.91 | -25.4% | 42 / 42 | -3.5e-07 | 1.7e-07 | 5.9e-03 | -2.5e-08 | 6.4e-08 |
| warfarin_ode_laplace | perturbed_eta0 | rtr | 10000 (1e-06) | 7.07 | -33.3% | 42 / 42 | -1.5e-06 | 7.6e-07 | 1.1e-02 | -2.5e-08 | 6.4e-08 |
| warfarin_ode_laplace | perturbed_eta0 | lbfgs | 1 (1e-10) | 3.91 | +0.0% | 36 / 36 | +0.0e+00 | 0.0e+00 | 0.0e+00 | -5.2e-07 | 6.8e-04 |
| warfarin_ode_laplace | perturbed_eta0 | lbfgs | 1000 (1e-07) | 3.35 | -14.4% | 36 / 42 | -1.4e-06 | 6.0e-04 | 1.2e-01 | -5.2e-07 | 6.8e-04 |
| warfarin_ode_laplace | perturbed_eta0 | lbfgs | 10000 (1e-06) | 2.76 | -29.4% | 36 / 33 | -6.8e-07 | 1.4e-03 | 3.1e+00 | -5.2e-07 | 6.8e-04 |
| mm_oral_ode | init_eta0 | rtr | 1 (1e-10) | 10.71 | +0.0% | 21 / 21 | +0.0e+00 | 0.0e+00 | 0.0e+00 | +3.1e-07 | 1.4e-06 |
| mm_oral_ode | init_eta0 | rtr | 1000 (1e-07) | 7.90 | -26.3% | 21 / 21 | +1.7e-06 | 7.5e-06 | 1.7e-04 | +3.1e-07 | 1.4e-06 |
| mm_oral_ode | init_eta0 | rtr | 10000 (1e-06) | 7.13 | -33.5% | 21 / 21 | +4.8e-07 | 7.2e-06 | 7.5e-04 | +3.1e-07 | 1.4e-06 |
| mm_oral_ode | init_eta0 | lbfgs | 1 (1e-10) | 11.50 | +0.0% | 46 / 46 | +0.0e+00 | 0.0e+00 | 0.0e+00 | -2.1e-05 | 4.8e-04 |
| mm_oral_ode | init_eta0 | lbfgs | 1000 (1e-07) | 8.36 | -27.3% | 46 / 36 | +2.4e-05 | 7.3e-04 | 3.2e-01 | -2.1e-05 | 4.8e-04 |
| mm_oral_ode | init_eta0 | lbfgs | 10000 (1e-06) | 8.33 | -27.5% | 46 / 39 | +7.8e-05 | 9.1e-04 | 1.1e-01 | -2.1e-05 | 4.8e-04 |
| mm_oral_ode | perturbed_eta0 | rtr | 1 (1e-10) | 10.84 | +0.0% | 22 / 22 | +0.0e+00 | 0.0e+00 | 0.0e+00 | +3.1e-07 | 1.4e-06 |
| mm_oral_ode | perturbed_eta0 | rtr | 1000 (1e-07) | 7.78 | -28.2% | 22 / 22 | +1.7e-06 | 7.5e-06 | 1.3e-04 | +3.1e-07 | 1.4e-06 |
| mm_oral_ode | perturbed_eta0 | rtr | 10000 (1e-06) | 7.12 | -34.3% | 22 / 22 | +4.8e-07 | 7.2e-06 | 1.0e-03 | +3.1e-07 | 1.4e-06 |
| mm_oral_ode | perturbed_eta0 | lbfgs | 1 (1e-10) | 11.12 | +0.0% | 50 / 50 | +0.0e+00 | 0.0e+00 | 0.0e+00 | -2.0e-05 | 5.8e-04 |
| mm_oral_ode | perturbed_eta0 | lbfgs | 1000 (1e-07) | 9.29 | -16.4% | 50 / 51 | +3.2e-05 | 3.6e-04 | 7.7e-03 | -2.0e-05 | 5.8e-04 |
| mm_oral_ode | perturbed_eta0 | lbfgs | 10000 (1e-06) | 7.88 | -29.1% | 50 / 42 | +2.9e-05 | 1.3e-03 | 7.5e-02 | -2.0e-05 | 5.8e-04 |

Solver counts per order, `[solves, steps, Newton iterations, linear-solver setups]`:

| case | start | optimizer | factor | value | first | second | higher |
|---|---|---|---|---|---|---|---|
| warfarin_ode_laplace | init_eta0 | rtr | 1 | [1926, 685646, 807666, 59307] | [880, 382787, 2972932, 34480] | [2581, 497407, 0, 0] | [290, 150490, 232206, 20648] |
| warfarin_ode_laplace | init_eta0 | rtr | 1000 | [1926, 685723, 807978, 59285] | [880, 382748, 2973134, 34575] | [2581, 379133, 0, 0] | [290, 101742, 151358, 8956] |
| warfarin_ode_laplace | init_eta0 | rtr | 10000 | [1930, 687210, 809647, 59439] | [880, 382861, 2974939, 34633] | [2582, 355263, 0, 0] | [290, 89844, 127177, 8811] |
| warfarin_ode_laplace | init_eta0 | lbfgs | 1 | [3820, 1351146, 1590391, 115859] | [10, 4320, 33544, 383] | [2872, 552319, 1508, 159] | [370, 173270, 256763, 21045] |
| warfarin_ode_laplace | init_eta0 | lbfgs | 1000 | [3532, 1249922, 1470908, 107633] | [10, 4322, 33551, 386] | [2786, 411363, 1372, 135] | [350, 116833, 160923, 11341] |
| warfarin_ode_laplace | init_eta0 | lbfgs | 10000 | [3551, 1256328, 1478730, 108215] | [10, 4316, 33501, 392] | [2786, 384960, 1286, 129] | [340, 102721, 133972, 10070] |
| warfarin_ode_laplace | perturbed_eta0 | rtr | 1 | [3076, 1098369, 1291479, 94537] | [1240, 539434, 4193520, 47720] | [3838, 740648, 0, 0] | [410, 212765, 328328, 29232] |
| warfarin_ode_laplace | perturbed_eta0 | rtr | 1000 | [3494, 1246374, 1464276, 107021] | [1240, 539556, 4193588, 47830] | [3867, 567783, 0, 0] | [410, 143860, 214080, 12659] |
| warfarin_ode_laplace | perturbed_eta0 | rtr | 10000 | [3083, 1100812, 1294407, 94814] | [1240, 539546, 4193791, 47788] | [3841, 528335, 0, 0] | [410, 127042, 179802, 12426] |
| warfarin_ode_laplace | perturbed_eta0 | lbfgs | 1 | [3865, 1369595, 1613153, 119169] | [10, 4318, 33519, 386] | [3013, 580046, 0, 0] | [360, 168658, 249981, 20540] |
| warfarin_ode_laplace | perturbed_eta0 | lbfgs | 1000 | [4037, 1430883, 1685085, 124534] | [10, 4318, 33531, 388] | [3245, 479287, 0, 0] | [420, 140206, 193115, 13611] |
| warfarin_ode_laplace | perturbed_eta0 | lbfgs | 10000 | [3975, 1409482, 1658114, 122830] | [10, 4318, 33507, 391] | [2897, 401625, 0, 0] | [330, 99710, 130046, 9775] |
| mm_oral_ode | init_eta0 | rtr | 1 | [3794, 1758544, 2157325, 138472] | [1340, 792850, 6353568, 58896] | [4233, 941197, 0, 0] | [440, 325449, 465869, 41694] |
| mm_oral_ode | init_eta0 | rtr | 1000 | [3795, 1759007, 2157893, 138506] | [1340, 792850, 6353568, 58896] | [4234, 715819, 0, 0] | [440, 204884, 284495, 17222] |
| mm_oral_ode | init_eta0 | rtr | 10000 | [3795, 1758986, 2157844, 138492] | [1340, 792850, 6353570, 58896] | [4234, 707205, 0, 0] | [440, 175307, 236979, 14836] |
| mm_oral_ode | init_eta0 | lbfgs | 1 | [8906, 4224303, 5193620, 338322] | [20, 11776, 94280, 870] | [7068, 2326473, 51363, 5426] | [920, 576273, 790068, 59282] |
| mm_oral_ode | init_eta0 | lbfgs | 1000 | [7639, 3629142, 4462466, 291767] | [20, 11776, 94280, 870] | [5813, 1783034, 50540, 5382] | [720, 300727, 398672, 25572] |
| mm_oral_ode | init_eta0 | lbfgs | 10000 | [8007, 3801635, 4673575, 305279] | [20, 11776, 94280, 870] | [6243, 1848084, 49730, 5375] | [780, 294997, 378755, 26110] |
| mm_oral_ode | perturbed_eta0 | rtr | 1 | [3822, 1744511, 2134778, 135949] | [1340, 789130, 6324686, 58456] | [4323, 950730, 0, 0] | [440, 324642, 464707, 41760] |
| mm_oral_ode | perturbed_eta0 | rtr | 1000 | [3822, 1744513, 2134786, 135951] | [1340, 789130, 6324682, 58456] | [4323, 721333, 0, 0] | [440, 203889, 283228, 17167] |
| mm_oral_ode | perturbed_eta0 | rtr | 10000 | [3822, 1744522, 2134855, 135958] | [1340, 789132, 6324724, 58456] | [4323, 712571, 0, 0] | [440, 174322, 235580, 14845] |
| mm_oral_ode | perturbed_eta0 | lbfgs | 1 | [9330, 4405392, 5414192, 349890] | [20, 11776, 94280, 870] | [7440, 2115678, 46934, 4860] | [1000, 625274, 857607, 64284] |
| mm_oral_ode | perturbed_eta0 | lbfgs | 1000 | [9580, 4522812, 5558541, 359081] | [20, 11776, 94280, 870] | [7713, 1812747, 46584, 4841] | [1020, 425265, 563710, 36203] |
| mm_oral_ode | perturbed_eta0 | lbfgs | 10000 | [8316, 3927626, 4827801, 312466] | [20, 11776, 94280, 870] | [6424, 1582781, 45778, 4837] | [840, 317104, 407293, 28097] |

Identity point (factor 1 against the build before the factor):

| case | optimizer | objective trace bitwise | fitted model bitwise | solver counts equal |
|---|---|---|---|---|
| warfarin_ode_laplace | rtr | True | True | True |
| warfarin_ode_laplace | lbfgs | True | True | True |
| mm_oral_ode | rtr | True | True | True |
| mm_oral_ode | lbfgs | True | True | True |

Convergence, `rtr`, benchmark point, shift against a fit at rtol 1e-11 / atol 1e-13 (factor 1):

| case | rtol | atol | factor | objective shift (nats) | max param. dev. | wall s |
|---|---|---|---|---|---|---|
| warfarin_ode_laplace | 1e-08 | 1e-10 | 1 | +2.62e-08 | 6.5e-08 | 7.5 |
| warfarin_ode_laplace | 1e-08 | 1e-10 | 10000 | -1.51e-06 | 6.9e-07 | 4.9 |
| warfarin_ode_laplace | 1e-09 | 1e-11 | 1 | -5.61e-09 | 1.4e-09 | 9.9 |
| warfarin_ode_laplace | 1e-09 | 1e-11 | 10000 | -3.94e-08 | 1.5e-07 | 6.7 |
| warfarin_ode_laplace | 1e-10 | 1e-12 | 1 | +3.50e-10 | 2.0e-10 | 13.6 |
| warfarin_ode_laplace | 1e-10 | 1e-12 | 10000 | -1.49e-08 | 8.4e-09 | 8.8 |
| mm_oral_ode | 1e-08 | 1e-10 | 1 | -2.98e-07 | 1.5e-06 | 10.7 |
| mm_oral_ode | 1e-08 | 1e-10 | 10000 | +1.82e-07 | 5.7e-06 | 7.1 |
| mm_oral_ode | 1e-09 | 1e-11 | 1 | -4.96e-08 | 6.4e-08 | 14.9 |
| mm_oral_ode | 1e-09 | 1e-11 | 10000 | -3.64e-07 | 2.0e-06 | 9.9 |
| mm_oral_ode | 1e-10 | 1e-12 | 1 | -1.36e-09 | 1.3e-08 | 21.6 |
| mm_oral_ode | 1e-10 | 1e-12 | 10000 | +2.90e-09 | 6.4e-08 | 14.1 |
