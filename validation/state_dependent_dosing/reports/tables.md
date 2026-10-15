**Engine vs independent oracle** (dense grid, 96 observations per scenario; scaled residual is `|engine − oracle| / (1 + |oracle|)`):

| Scenario | Kernel | Oracle | Points | Max abs error | Max scaled error | Gate |
|---|---|---|---:|---:|---:|---:|
| `one_compartment_bolus` | one_compartment_linear (IV bolus) | RK4, step 1e-3 h | 96 | 1.87e-14 | 4.52e-15 | 1e-08 |
| `iv_infusion` | one_compartment_linear (IV infusion) | RK4, step 1e-3 h | 96 | 1.64e-14 | 4.14e-15 | 1e-08 |
| `mammillary_depot` | mammillary_linear (depot dosing, one peripheral) | RK4, step 1e-3 h | 96 | 4.49e-14 | 1.38e-14 | 1e-08 |
| `depot_dose_fraction` | mammillary_linear (two parallel depots, event-scoped dose fractions) | RK4, step 1e-3 h | 96 | 9.59e-14 | 1.10e-14 | 1e-08 |
| `michaelis_menten` | one_compartment_michaelis_menten | RK4, step 1e-3 h | 96 | 8.44e-15 | 4.77e-15 | 1e-07 |
| `zero_order` | one_compartment_zero_order_elimination | exact clamped depletion | 96 | 0 | 0 | 1e-07 |
| `matrix_exponential` | matrix_exponential (two compartments; bolus and infusion doses) | RK4, step 1e-3 h | 96 | 3.34e-13 | 6.10e-15 | 1e-08 |
| `generic_ode` | generic_ode (diffsol BDF; bolus magnitude) | closed-form piecewise solution (amounts) | 96 | 3.24e-06 | 2.53e-07 | 1e-05 |
| `occasion_one_compartment` | one_compartment_linear, occasion-level effects | hand-derived closed form (per-occasion mono-exponential) | 96 | 8.88e-16 | 1.67e-16 | 1e-08 |
| `occasion_generic_ode` | generic_ode, occasion-level effects (diffsol BDF) | hand-derived closed form (amounts) | 96 | 2.67e-06 | 2.40e-07 | 1e-05 |
| `iov_lumped` | one_compartment_linear, iov_lumped | hand-derived closed form (per-occasion mono-exponential) | 96 | 0 | 0 | 1e-08 |
| `absorption_first_order` | mammillary_linear absorption: first_order (F reads the unabsorbed stage, lag reads central) | explicit ODE chain, RK4 step 1e-3 h | 96 | 2.84e-14 | 6.04e-15 | 1e-04 |
| `absorption_zero_order` | mammillary_linear absorption: zero_order (duration, amount and F read the state) | explicit ODE chain, RK4 step 1e-3 h | 96 | 1.91e-14 | 5.09e-15 | 1e-04 |
| `absorption_parallel` | mammillary_linear absorption: parallel (pathway fractions read a stage; FR2 = 1 - FR1) | explicit ODE chain, RK4 step 1e-3 h | 96 | 1.69e-14 | 3.82e-15 | 1e-04 |
| `absorption_k0ka` | mammillary_linear absorption: k0ka (fraction and duration read the two stages) | explicit ODE chain, RK4 step 1e-3 h | 96 | 2.13e-14 | 4.27e-15 | 1e-04 |
| `absorption_k0ka_star` | mammillary_linear absorption: k0ka_star (derived first-order rate) | explicit ODE chain, RK4 step 1e-3 h | 96 | 5.33e-14 | 6.88e-15 | 1e-04 |
| `transit_integer_n` | transit_absorption_linear, N = 3 (explicit stages; amount and lag from dose_values) | explicit 3-stage ODE chain, RK4 step 1e-3 h | 96 | 7.58e-14 | 7.03e-14 | 1e-04 |
| `transit_continuous_n` | transit_absorption_linear, N = 2.5 (aggregate read through the incomplete gamma) | adaptive Simpson quadrature (Γ density) | 96 | 2.14e-11 | 3.53e-12 | 1e-04 |
| `transit_savic` | transit_absorption_linear, Savic N (aggregate read, differentiable in N) | adaptive Simpson quadrature (Γ density) | 96 | 1.44e-11 | 2.80e-12 | 1e-04 |

**First-order sensitivities vs central finite differences** (automatic derivatives flow through the state-dependent magnitude *and* the dose timing):

| Scenario | Derivative | Points | FD step | Max abs deviation | Max abs derivative |
|---|---|---:|---:|---:|---:|
| `one_compartment_bolus` | d prediction / d eta_1 | 96 | 1e-06 | 1.50e-09 | 2.89 |
| `one_compartment_bolus` | d prediction / d eta_2 | 96 | 1e-06 | 7.42e-10 | 5.94 |
| `iv_infusion` | d prediction / d eta_1 | 96 | 1e-06 | 3.53e-09 | 6.53 |
| `iv_infusion` | d prediction / d eta_2 | 96 | 1e-06 | 4.10e-09 | 5.06 |
| `mammillary_depot` | d prediction / d eta_1 | 96 | 1e-06 | 1.17e-09 | 1.28 |
| `mammillary_depot` | d prediction / d eta_2 | 96 | 1e-06 | 1.94e-09 | 2.41 |
| `mammillary_depot` | d prediction / d eta_3 | 96 | 1e-06 | 7.50e-10 | 1.67 |
| `depot_dose_fraction` | d prediction / d eta_1 | 96 | 1e-06 | 1.58e-08 | 10.9 |
| `depot_dose_fraction` | d prediction / d log D50 | 96 | 1e-06 | 3.31e-09 | 0.274 |
| `michaelis_menten` | d prediction / d eta_1 | 96 | 1e-06 | 5.95e-10 | 1.26 |
| `zero_order` | d prediction / d eta_1 | 96 | 1e-06 | 3.92e-10 | 2 |
| `matrix_exponential` | d prediction / d eta_1 | 96 | 1e-06 | 9.44e-08 | 21.3 |
| `generic_ode` | d prediction / d eta_1 | 96 | 1e-04 | 9.08e-06 | 36.8 |
| `generic_ode` | d prediction / d eta_2 | 96 | 1e-04 | 9.08e-06 | 40.6 |
| `occasion_one_compartment` | d prediction / d eta_CL | 96 | 1e-06 | 1.05e-09 | 1.43 |
| `occasion_one_compartment` | d prediction / d kappa_CL (occasion 1) | 96 | 1e-06 | 5.42e-10 | 1.42 |
| `occasion_one_compartment` | d prediction / d kappa_F (occasion 2) | 96 | 1e-06 | 6.12e-10 | 3.99 |
| `occasion_one_compartment` | d prediction / d kappa_A (occasion 2) | 96 | 1e-06 | 6.12e-10 | 3.99 |
| `occasion_one_compartment` | d prediction / d kappa_F (occasion 3) | 96 | 1e-06 | 6.06e-10 | 2.97 |
| `occasion_generic_ode` | d prediction / d eta_CL | 96 | 1e-04 | 5.73e-05 | 28.7 |
| `occasion_generic_ode` | d prediction / d kappa_CL (occasion 1) | 96 | 1e-04 | 5.73e-05 | 28.5 |
| `occasion_generic_ode` | d prediction / d kappa_F (occasion 2) | 96 | 1e-04 | 3.89e-06 | 79.7 |
| `occasion_generic_ode` | d prediction / d kappa_A (occasion 2) | 96 | 1e-04 | 3.89e-06 | 79.7 |
| `occasion_generic_ode` | d prediction / d kappa_F (occasion 3) | 96 | 1e-04 | 2.65e-06 | 59.3 |
| `iov_lumped` | d prediction / d eta_F (occasion 1) | 96 | 1e-06 | 9.41e-10 | 3.08 |
| `iov_lumped` | d prediction / d eta_F (occasion 2) | 96 | 1e-06 | 4.74e-10 | 5.57 |
| `iov_lumped` | d prediction / d eta_F (occasion 3) | 96 | 1e-06 | 3.60e-10 | 1.82 |
| `absorption_first_order` | d prediction / d eta_KA | 96 | 1e-06 | 1.04e-09 | 4.39 |
| `absorption_first_order` | d prediction / d eta_F | 96 | 1e-06 | 1.32e-09 | 4.79 |
| `absorption_zero_order` | d prediction / d eta_KA | 96 | 1e-06 | 0 | 0 |
| `absorption_zero_order` | d prediction / d eta_F | 96 | 1e-06 | 4.91e-10 | 4.16 |
| `absorption_parallel` | d prediction / d eta_KA | 96 | 1e-06 | 1.16e-09 | 1.06 |
| `absorption_parallel` | d prediction / d eta_F | 96 | 1e-06 | 1.14e-09 | 5.26 |
| `absorption_k0ka` | d prediction / d eta_KA | 96 | 1e-06 | 8.42e-10 | 1.25 |
| `absorption_k0ka` | d prediction / d eta_F | 96 | 1e-06 | 9.50e-10 | 4.8 |
| `absorption_k0ka_star` | d prediction / d eta_KA | 96 | 1e-06 | 0 | 0 |
| `absorption_k0ka_star` | d prediction / d eta_F | 96 | 1e-06 | 1.48e-09 | 7.69 |
| `transit_integer_n` | d prediction / d eta_KTR | 96 | 1e-06 | 2.08e-09 | 2.5 |
| `transit_integer_n` | d prediction / d eta_shape | 96 | 1e-06 | 0 | 0 |
| `transit_continuous_n` | d prediction / d eta_KTR | 96 | 1e-06 | 2.02e-09 | 4.5 |
| `transit_continuous_n` | d prediction / d eta_shape | 96 | 1e-06 | 0 | 0 |
| `transit_savic` | d prediction / d eta_KTR | 96 | 1e-06 | 1.48e-09 | 3.25 |
| `transit_savic` | d prediction / d eta_shape | 96 | 1e-06 | 3.24e-09 | 3.25 |

**Resolved doses, IV bolus scenario** (each dose's F and lag come from the concentration just before it; the control applies F = 1, lag = 0):

| Nominal time (h) | Pre-dose C (mg/L) | F | Lag (h) | Applied at (h) | Absorbed (mg of 100) |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.0000 | 1.0000 | 0.3000 | 0.3000 | 100.000 |
| 5 | 1.9531 | 0.5059 | 2.6438 | 7.6438 | 50.593 |
| 10 | 2.2976 | 0.4654 | 3.0571 | 13.0571 | 46.538 |
| 15 | 2.4229 | 0.4522 | 3.2075 | 18.2075 | 45.219 |

Largest difference from the naive control: 5.236 mg/L (peak control concentration 7.61 mg/L), so the tests would fail under an implementation that ignored the state.

**Resolved dose split, two parallel depots** (`FR1 = 0.5 / (1 + depot_1 / D50)`, `FR2 = 1 − FR1`, both read from depot 1 just before the dose):

| Nominal time (h) | Depot 1 before dose (mg) | Fraction to depot 1 | Fraction to depot 2 |
|---:|---:|---:|---:|
| 0 | 0.000 | 0.5000 | 0.5000 |
| 2 | 4.536 | 0.4343 | 0.5657 |
| 5 | 1.311 | 0.4791 | 0.5209 |

Largest difference from a fixed 50/50 split: 0.3244 mg/L.

**Resolved doses under occasion-level effects** (`F = F0·exp(κ_F)/(1 + A_pre/D50)`, `amount = AMT·exp(κ_A)`, each read under the occasion the dose opens):

| Occasion | Dose time (h) | κ_F | κ_A | Pre-dose amount (mg) | F | Dose (mg) | Absorbed (mg) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | -0.35 | +0.20 | 0.000 | 0.6342 | 122.140 | 77.464 |
| 2 | 8 | +0.40 | -0.30 | 6.785 | 1.0950 | 74.082 | 81.120 |
| 3 | 16 | -0.20 | +0.35 | 21.570 | 0.4287 | 141.907 | 60.829 |

`occasion_one_compartment`: largest difference from one dose context for the whole subject (occasion 1's kappa_F and kappa_A at every dose): 0.882 (peak 4.32), so the tests fail under an implementation that seeds one dose context for the whole subject.

`occasion_generic_ode`: largest difference from one dose context for the whole subject (occasion 1's kappa_F and kappa_A at every dose): 17.631 (peak 86.37), so the tests fail under an implementation that seeds one dose context for the whole subject.

`iov_lumped`: largest difference from occasion 1's eta_F used for every dose: 2.937 (peak 5.84), so the tests fail under an implementation that seeds one dose context for the whole subject.

**Readable absorption stages vs the oracle** (each name a dose can read; the oracle's chain state or quadrature, at 96 observation times):

| Scenario | Read | Peak (mg) | Max abs error (mg) | Max scaled error |
|---|---|---:|---:|---:|
| `absorption_first_order` | `absorption` | 101.22 | 1.14e-13 | 6.82e-15 |
| `absorption_first_order` | `unabsorbed` | 101.22 | 1.14e-13 | 6.82e-15 |
| `absorption_zero_order` | `absorption` | 82.23 | 2.14e-12 | 1.15e-12 |
| `absorption_zero_order` | `unabsorbed` | 82.23 | 2.14e-12 | 1.15e-12 |
| `absorption_parallel` | `absorption_1` | 62.78 | 1.24e-12 | 2.16e-13 |
| `absorption_parallel` | `absorption_2` | 31.10 | 4.62e-14 | 5.30e-15 |
| `absorption_parallel` | `unabsorbed` | 75.51 | 1.27e-12 | 8.12e-14 |
| `absorption_k0ka` | `absorption_zero` | 58.23 | 1.06e-12 | 9.01e-13 |
| `absorption_k0ka` | `absorption_first` | 37.35 | 7.11e-14 | 6.36e-15 |
| `absorption_k0ka` | `unabsorbed` | 88.48 | 1.06e-12 | 5.14e-14 |
| `absorption_k0ka_star` | `absorption_zero` | 81.13 | 2.68e-12 | 1.60e-13 |
| `absorption_k0ka_star` | `absorption_first` | 44.07 | 3.80e-13 | 4.49e-14 |
| `absorption_k0ka_star` | `unabsorbed` | 125.20 | 2.61e-12 | 4.49e-14 |
| `transit_integer_n` | `transit_1` | 66.44 | 4.41e-13 | 3.00e-14 |
| `transit_integer_n` | `transit_2` | 33.31 | 1.24e-12 | 4.28e-14 |
| `transit_integer_n` | `transit_3` | 26.06 | 1.85e-12 | 4.54e-13 |
| `transit_integer_n` | `unabsorbed` | 97.86 | 1.15e-12 | 1.21e-14 |
| `transit_continuous_n` | `unabsorbed` | 126.53 | 3.66e-10 | 3.65e-10 |
| `transit_savic` | `unabsorbed` | 88.29 | 2.88e-10 | 2.88e-10 |

