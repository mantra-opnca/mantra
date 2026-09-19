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
| `generic_ode` | generic_ode (diffsol BDF; bolus magnitude) | closed-form piecewise solution (amounts) | 96 | 3.24e-06 | 2.51e-07 | 1e-05 |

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
| `generic_ode` | d prediction / d eta_1 | 96 | 1e-04 | 6.20e-05 | 36.8 |
| `generic_ode` | d prediction / d eta_2 | 96 | 1e-04 | 6.20e-05 | 40.6 |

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

