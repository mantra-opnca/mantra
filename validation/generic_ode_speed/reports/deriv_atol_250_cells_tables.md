# Gate C (issue #256): #250 mode cells and FeRx fixed-point gates at deriv_atol_factor 100

verify_ferx_report.py with the factor-100 rows in place: `OK: 61126 rows, 1374 cells, all gates pass, 6 negative controls trip` (exit 0)

## warfarin_ode_laplace

924 MANTRA rows, 40 mode_converged cells, 0 not converged at factor 100.

| quantity | max diff vs factor 1 | max diff vs committed (pre-gate-C) |
|---|---|---|
| hessian | 7.05e-08 | 3.36e-06 |
| laplace_subject | 8.95e-09 | 1.69e-07 |
| log_det_hessian | 7.41e-11 | 4.00e-09 |
| mode_eta | 1.62e-10 | 5.62e-09 |
| mode_gradient_norm | 4.18e-10 | 5.79e-06 |
| mode_q | 1.70e-09 | 3.50e-08 |
| objective_total | 8.93e-10 | 3.90e-08 |
| objective_total_jitter_removed | 8.93e-10 | 3.90e-08 |
| observed_negative_hessian | 2.30e-10 | 1.31e-08 |
| population_gradient | 8.80e-06 | 2.62e-05 |
| q_at_eta | 1.70e-09 | 1.07e-07 |
| score | 2.02e-08 | 5.56e-06 |

mode_converged changed vs factor 1: 0, vs committed: 0; missing rows: 0 / 0

## mm_oral_ode

1224 MANTRA rows, 80 mode_converged cells, 0 not converged at factor 100.

| quantity | max diff vs factor 1 | max diff vs committed (pre-gate-C) |
|---|---|---|
| hessian | 3.28e-07 | 3.28e-07 |
| laplace_subject | 1.58e-07 | 1.58e-07 |
| log_det_hessian | 8.61e-10 | 8.61e-10 |
| mode_eta | 2.05e-09 | 2.05e-09 |
| mode_gradient_norm | 2.73e-08 | 2.73e-08 |
| mode_q | 3.36e-07 | 3.36e-07 |
| objective_total | 1.04e-08 | 1.04e-08 |
| objective_total_jitter_removed | 1.04e-08 | 1.04e-08 |
| observed_negative_hessian | 1.36e-08 | 1.36e-08 |
| population_gradient | 8.80e-05 | 8.80e-05 |
| q_at_eta | 3.36e-07 | 3.36e-07 |
| score | 2.74e-07 | 2.74e-07 |

mode_converged changed vs factor 1: 0, vs committed: 0; missing rows: 0 / 0
