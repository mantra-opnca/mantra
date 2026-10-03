**warfarin_ode_laplace** (MANTRA `lbfgs` + adjoint, FeRx `nlopt_lbfgs`; one thread; gross wall 6.4 s vs 2.4 s)

| tool | jet | solves | steps/solve | width | seconds | us/step |
|---|---|---|---|---|---|---|
| FeRx | first-order (Dual1, mode gradient) | 6,200 | 189 | 3 | 0.56 | 0.48 |
| FeRx | second-order (DualMixed, outer jets) | 4,410 | 185 | 3, 3 | 0.87 | 1.07 |
| FeRx | value-only (f64) | 11,139 | 217 | 1 | 0.70 | 0.29 |
| MANTRA | value-only | 3,820 | 354 | 2 | 0.53 | 0.39 |
| MANTRA | second-order | 2,872 | 192 | 26 | 4.40 | 7.96 |
| MANTRA | higher-order | 370 | 468 | 112 | 1.44 | 8.29 |

**mm_oral_ode** (MANTRA `lbfgs` + adjoint, FeRx `nlopt_lbfgs`; one thread; gross wall 23.2 s vs 3.6 s)

| tool | jet | solves | steps/solve | width | seconds | us/step |
|---|---|---|---|---|---|---|
| FeRx | first-order (Dual1, mode gradient) | 9,953 | 161 | 4 | 0.97 | 0.61 |
| FeRx | second-order (DualMixed, outer jets) | 4,900 | 162 | 2, 4 | 1.06 | 1.33 |
| FeRx | value-only (f64) | 18,161 | 232 | 1 | 1.43 | 0.34 |
| MANTRA | value-only | 8,723 | 362 | 2 | 5.48 | 1.74 |
| MANTRA | second-order | 6,950 | 328 | 14 | 16.38 | 7.18 |
| MANTRA | higher-order | 920 | 626 | 88 | 1.17 | 2.04 |

**Derivative-slot absolute tolerance, warfarin_ode_laplace** (value slots keep atol; baseline = unset)

| optimizer | higher-order | deriv. atol | wall (s) | iterations | 2nd steps/solve | higher steps/solve | objective shift | max rel. param dev |
|---|---|---|---|---|---|---|---|---|
| rtr | bdf | none | 15.7 | 28 | 193 | 519 | +0.0e+00 | 0.0e+00 |
| rtr | bdf | 1e-8 | 12.6 | 28 | 157 | 398 | -5.8e-08 | 9.1e-08 |
| rtr | bdf | 1e-7 | 11.7 | 28 | 147 | 351 | -3.5e-07 | 1.8e-07 |
| rtr | bdf | 1e-6 | 10.9 | 28 | 138 | 310 | -1.5e-06 | 7.6e-07 |
| rtr | bdf | 1e-5 | 10.3 | 28 | 133 | 278 | -2.6e-06 | 3.8e-06 |
| rtr | auto | none | 17.7 | 28 | 193 | 233 | +5.4e-11 | 3.6e-08 |
| rtr | auto | 1e-8 | 14.5 | 28 | 157 | 178 | -5.8e-08 | 6.4e-08 |
| rtr | auto | 1e-7 | 13.3 | 28 | 147 | 154 | -3.5e-07 | 1.8e-07 |
| rtr | auto | 1e-6 | 12.3 | 28 | 138 | 133 | -1.5e-06 | 7.6e-07 |
| rtr | auto | 1e-5 | 12.0 | 28 | 133 | 120 | -2.6e-06 | 3.9e-06 |
| lbfgs | bdf | none | 6.6 | 37 | 192 | 468 | +0.0e+00 | 0.0e+00 |
| lbfgs | bdf | 1e-8 | 5.6 | 39 | 158 | 368 | -1.1e-07 | 1.6e-05 |
| lbfgs | bdf | 1e-7 | 4.9 | 35 | 148 | 334 | -2.3e-07 | 1.3e-05 |
| lbfgs | bdf | 1e-6 | 4.5 | 34 | 138 | 302 | -1.5e-07 | 7.6e-05 |
| lbfgs | bdf | 1e-5 | 4.6 | 37 | 134 | 284 | +7.8e-06 | 2.2e-04 |
| lbfgs | auto | none | 7.5 | 39 | 192 | 213 | -6.1e-08 | 3.9e-06 |
| lbfgs | auto | 1e-8 | 6.1 | 39 | 158 | 166 | -1.2e-07 | 2.9e-06 |
| lbfgs | auto | 1e-7 | 5.7 | 39 | 148 | 147 | -4.1e-07 | 2.8e-06 |
| lbfgs | auto | 1e-6 | 5.0 | 35 | 138 | 132 | -1.6e-06 | 1.3e-05 |
| lbfgs | auto | 1e-5 | 5.2 | 39 | 134 | 123 | -2.7e-06 | 6.7e-06 |

**Derivative-slot absolute tolerance, mm_oral_ode** (value slots keep atol; baseline = unset)

| optimizer | higher-order | deriv. atol | wall (s) | iterations | 2nd steps/solve | higher steps/solve | objective shift | max rel. param dev |
|---|---|---|---|---|---|---|---|---|
| rtr | bdf | none | 24.2 | 21 | 222 | 740 | +0.0e+00 | 0.0e+00 |
| rtr | bdf | 1e-8 | 21.0 | 21 | 177 | 549 | -5.3e-07 | 1.7e-05 |
| rtr | bdf | 1e-7 | 19.5 | 21 | 169 | 466 | +1.7e-06 | 7.5e-06 |
| rtr | bdf | 1e-6 | 18.4 | 21 | 167 | 398 | +4.8e-07 | 7.2e-06 |
| rtr | bdf | 1e-5 | 17.7 | 21 | 166 | 357 | +5.5e-07 | 1.3e-05 |
| rtr | auto | none | 27.3 | 21 | 222 | 300 | -9.2e-14 | 4.3e-08 |
| rtr | auto | 1e-8 | 22.4 | 21 | 177 | 219 | -5.3e-07 | 1.7e-05 |
| rtr | auto | 1e-7 | 20.5 | 21 | 169 | 181 | +1.7e-06 | 7.5e-06 |
| rtr | auto | 1e-6 | 19.3 | 21 | 167 | 151 | +4.8e-07 | 7.2e-06 |
| rtr | auto | 1e-5 | 18.9 | 21 | 166 | 135 | +5.5e-07 | 1.3e-05 |
| lbfgs | bdf | none | 23.5 | 46 | 328 | 626 | +0.0e+00 | 0.0e+00 |
| lbfgs | bdf | 1e-8 | 19.8 | 42 | 296 | 475 | +4.0e-05 | 3.9e-04 |
| lbfgs | bdf | 1e-7 | 17.9 | 36 | 305 | 418 | +2.2e-05 | 2.4e-04 |
| lbfgs | bdf | 1e-6 | 18.1 | 39 | 295 | 378 | +7.8e-05 | 9.1e-04 |
| lbfgs | bdf | 1e-5 | 19.0 | 42 | 282 | 362 | +8.2e-04 | 2.9e-03 |
| lbfgs | auto | none | 23.3 | 41 | 332 | 260 | -2.1e-05 | 4.3e-04 |
| lbfgs | auto | 1e-8 | 20.5 | 42 | 293 | 192 | -7.9e-06 | 7.9e-04 |
| lbfgs | auto | 1e-7 | 19.7 | 41 | 286 | 166 | -2.0e-05 | 4.5e-04 |
| lbfgs | auto | 1e-6 | 20.2 | 47 | 279 | 152 | -2.1e-05 | 4.7e-04 |
| lbfgs | auto | 1e-5 | 19.1 | 42 | 286 | 145 | -1.6e-05 | 6.6e-04 |

**Quasi-Newton conditional-mode search against damped Newton** (one thread, each fit run alone)

| case | first-order stepper | optimizer | mode search | wall (s) | outer iterations | value / first / second / higher solves | mode iterations per search | objective shift | max rel. param dev |
|---|---|---|---|---|---|---|---|---|---|
| warfarin_ode_laplace | default (`bdf` first order) | rtr | baseline | 15.4 | 28 | 1,928 / 880 / 2,582 / 290 | 1.95 | +0.0e+00 | 0.0e+00 |
| warfarin_ode_laplace | default (`bdf` first order) | rtr | quasi newton | 60.8 | 28 | 11,556 / 11,072 / 2,640 / 290 | 8.71 | +1.4e-07 | 9.0e-06 |
| warfarin_ode_laplace | default (`bdf` first order) | lbfgs | baseline | 6.5 | 37 | 3,820 / 10 / 2,872 / 370 | 3.35 | +0.0e+00 | 0.0e+00 |
| warfarin_ode_laplace | default (`bdf` first order) | lbfgs | quasi newton | 52.8 | 35 | 13,045 / 10,227 / 1,640 / 350 | 12.52 | +3.3e-08 | 1.6e-05 |
| warfarin_ode_laplace | first order `tsit45` | rtr | baseline | 20.4 | 28 | 1,964 / 880 / 2,586 / 290 | 1.95 | +0.0e+00 | 0.0e+00 |
| warfarin_ode_laplace | first order `tsit45` | rtr | quasi newton | 40.8 | 28 | 3,296 / 2,822 / 1,820 / 290 | 2.36 | -1.1e-12 | 1.4e-08 |
| mm_oral_ode | first order `tsit45` | rtr | baseline | 33.7 | 21 | 3,794 / 1,340 / 4,233 / 440 | 2.12 | +0.0e+00 | 0.0e+00 |
| mm_oral_ode | first order `tsit45` | rtr | quasi newton | 155.0 | 76 (not converged) | 11,803 / 10,350 / 5,917 / 440 | 3.23 | -3.5e-08 | 4.1e-06 |

