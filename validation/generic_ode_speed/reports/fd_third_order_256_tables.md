### Cost of the third-order term, relative to the Gradient-graded jet the closure uses (1.00 = the jet)

| case | subjects | free theta | jet ms/subject | eta-only 2nd-order solve ms | central FD | central, solves only | forward FD | forward, solves only | exact directional jets |
|---|---|---|---|---|---|---|---|---|---|
| warfarin_ode_laplace | 10 | 4 | 3.09 | 0.41 | 1.31 | 1.09 | 0.65 | 0.54 | 2.74 |
| mm_oral_ode | 20 | 5 | 2.94 | 0.30 | 1.32 | 1.01 | 0.65 | 0.51 | 2.99 |

Plan rebuilds (`with_fixed_coordinates` + `with_covariates`) are included in the FD columns unless marked solves-only. The directional column is the sum of one narrow `[t; eta]` third-order jet per free coordinate (prediction level), against one `[fixed; eta]` Gradient-graded jet at the same level.

### Error of the finite-difference log-determinant gradient against the exact jet (at each subject's mode, benchmark start point)

| case | step h | central: worst subject abs | central: population error / closure gradient norm | forward: worst subject abs | forward: population error / closure gradient norm |
|---|---|---|---|---|---|
| warfarin_ode_laplace | 0.01 | 1.99e-04 | 2.00e-05 | 2.97e-02 | 2.98e-03 |
| warfarin_ode_laplace | 0.001 | 2.14e-06 | 2.07e-07 | 2.99e-03 | 3.00e-04 |
| warfarin_ode_laplace | 0.0001 | 1.67e-07 | 8.82e-09 | 2.99e-04 | 3.00e-05 |
| warfarin_ode_laplace | 1e-05 | 1.47e-07 | 6.83e-09 | 2.98e-05 | 3.00e-06 |
| warfarin_ode_laplace | 1e-06 | 1.51e-07 | 6.86e-09 | 2.97e-06 | 2.94e-07 |
| warfarin_ode_laplace | 1e-07 | 1.77e-07 | 7.51e-09 | 3.77e-07 | 2.44e-08 |
| warfarin_ode_laplace | 1e-08 | 1.08e-06 | 1.65e-08 | 2.08e-06 | 6.98e-08 |
| mm_oral_ode | 0.01 | 8.63e-04 | 1.07e-06 | 9.83e-02 | 1.52e-04 |
| mm_oral_ode | 0.001 | 9.59e-06 | 1.78e-08 | 9.77e-03 | 1.53e-05 |
| mm_oral_ode | 0.0001 | 8.29e-06 | 1.34e-08 | 9.76e-04 | 1.52e-06 |
| mm_oral_ode | 1e-05 | 8.28e-06 | 1.34e-08 | 9.78e-05 | 1.51e-07 |
| mm_oral_ode | 1e-06 | 8.28e-06 | 1.34e-08 | 9.98e-06 | 1.85e-08 |
| mm_oral_ode | 1e-07 | 8.31e-06 | 1.34e-08 | 8.11e-06 | 1.27e-08 |
| mm_oral_ode | 1e-08 | 7.35e-06 | 1.31e-08 | 7.17e-06 | 8.79e-09 |

Narrow directional slots against the full jet's contracted slots: worst relative difference 1.4e-07.

