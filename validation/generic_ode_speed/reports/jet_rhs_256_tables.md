### One tape pass, ns (best of 5, one thread)

| case | pass | today (id-keyed maps) | indexed leaves | stack carrier + indexed leaves | total |
|---|---|---|---|---|---|
| warfarin_ode_laplace | first order, width 1 (`ForwardValue`) | 287 | 264 | 55 | 5.20x |
| warfarin_ode_laplace | first order, width 8 (`ForwardValue`) | 324 | 299 | 225 | 1.44x |
| warfarin_ode_laplace | second order, width 3 (`SecondOrderFixed`, already the carrier) | 352 | 337 | (not applicable) | 1.05x |
| mm_oral_ode | first order, width 1 (`ForwardValue`) | 255 | 237 | 50 | 5.06x |
| mm_oral_ode | first order, width 8 (`ForwardValue`) | 293 | 281 | 208 | 1.41x |
| mm_oral_ode | second order, width 2 (`SecondOrderFixed`, already the carrier) | 218 | 207 | (not applicable) | 1.05x |

### Fits, before and after (`rtr`, one thread, median of 3)

| case | start | arm | before s | after s | change | trace and model bit-equal | solves per order equal |
|---|---|---|---|---|---|---|---|
| mm_oral_ode | 0 | exact | 7.87 | 7.57 | -4% | True | True |
| mm_oral_ode | 0 | adaptive | 4.65 | 4.39 | -6% | True | True |
| mm_oral_ode | 2 | exact | 7.77 | 7.48 | -4% | True | True |
| mm_oral_ode | 2 | adaptive | 4.63 | 4.38 | -5% | True | True |
| warfarin_ode_laplace | 0 | exact | 5.27 | 5.10 | -3% | True | True |
| warfarin_ode_laplace | 0 | adaptive | 2.86 | 2.77 | -3% | True | True |
| warfarin_ode_laplace | 2 | exact | 7.55 | 7.36 | -3% | True | True |
| warfarin_ode_laplace | 2 | adaptive | 4.02 | 3.80 | -6% | True | True |

Bit-identical objective trace and fitted model on 81 of 81 fitted case / start / arm combinations.
`generic_ode` cases, `exact` arm: 28.5 s to 27.5 s (-3%) over 4 fits.
`generic_ode` cases, `adaptive` arm: 16.2 s to 15.3 s (-5%) over 4 fits.

### `lbfgs` and `rtr` from the start point, objective and gradient traces, fitted model and solver counts compared bit for bit

| case | optimizer | iterations | trace, model, counts bit-equal | median s before | after | change |
|---|---|---|---|---|---|---|
| warfarin_ode_laplace | lbfgs | 39 | True | 3.25 | 3.12 | -3.9% |
| warfarin_ode_laplace | rtr | 28 | True | 5.24 | 5.15 | -1.8% |
| mm_oral_ode | lbfgs | 42 | True | 9.13 | 8.65 | -5.3% |
| mm_oral_ode | rtr | 21 | True | 7.8 | 7.51 | -3.8% |
