| case | arm | median wall (s) | x FeRx | iterations | converged | solves by order |
|---|---|---|---|---|---|---|
| warfarin_ode_laplace | rtr (exact, default) | 5.83 | 2.50 | 28 | yes | value 1926, first 880, second 2581, higher 290 |
| warfarin_ode_laplace | rtr --rtr-curvature adaptive | 3.42 | 1.47 | 30 | yes | value 2263, first 880, second 2677, higher 290 |
| warfarin_ode_laplace | lbfgs (auto = adjoint) | 3.28 | 1.41 | 39 | yes | value 3673, first 10, second 2925, higher 390 |
| warfarin_ode_laplace | FeRx nlopt_lbfgs | 2.33 | 1.00 | 48 | yes | - |
| mm_oral_ode | rtr (exact, default) | 8.46 | 2.40 | 21 | yes | value 3794, first 1340, second 4233, higher 440 |
| mm_oral_ode | rtr --rtr-curvature adaptive | 5.34 | 1.52 | 21 | yes | value 3830, first 1340, second 4248, higher 440 |
| mm_oral_ode | lbfgs (auto = adjoint) | 9.06 | 2.57 | 42 | yes | value 8323, first 20, second 6606, higher 840 |
| mm_oral_ode | FeRx nlopt_lbfgs | 3.52 | 1.00 | 34 | yes | - |
