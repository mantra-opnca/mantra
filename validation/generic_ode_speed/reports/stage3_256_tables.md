| case | optimizer | iterations | final objective | bitwise identical | baseline s | now s | change |
|---|---|---|---|---|---|---|---|
| warfarin_ode_laplace | lbfgs | 37 | -43.37273688233221 | yes | 3.91 | 3.90 | -0.2% |
| warfarin_ode_laplace | rtr | 28 | -43.37273693245484 | yes | 8.99 | 7.99 | -11.1% |
| mm_oral_ode | lbfgs | 46 | -59.478790077933866 | yes | 11.00 | 10.99 | -0.0% |
| mm_oral_ode | rtr | 21 | -59.4788121883171 | yes | 13.94 | 12.22 | -12.3% |

| case | optimizer | build | jet tensor indexing/products | tape execution | allocation | solver / linear algebra | other | value / first / second / higher share of solve time |
|---|---|---|---|---|---|---|---|---|
| warfarin_ode_laplace | lbfgs | before | 22% | 42% | 3% | 8% | 24% | 13 / 1 / 52 / 34 |
| warfarin_ode_laplace | lbfgs | after | 26% | 39% | 14% | 2% | 19% | 14 / 1 / 45 / 40 |
| warfarin_ode_laplace | rtr | before | 31% | 23% | 10% | 7% | 29% | 3 / 27 / 28 / 42 |
| warfarin_ode_laplace | rtr | after | 36% | 23% | 6% | 6% | 28% | 4 / 18 / 30 / 48 |
| mm_oral_ode | lbfgs | before | 20% | 32% | 8% | 12% | 28% | 18 / 1 / 52 / 30 |
| mm_oral_ode | lbfgs | after | 19% | 34% | 8% | 10% | 28% | 17 / 0 / 53 / 29 |
| mm_oral_ode | rtr | before | 25% | 19% | 7% | 10% | 39% | 4 / 35 / 23 / 38 |
| mm_oral_ode | rtr | after | 29% | 20% | 8% | 9% | 34% | 4 / 25 / 26 / 45 |

| case | optimizer | second-order us/step now | FeRx second-order us/step | ratio |
|---|---|---|---|---|
| warfarin_ode_laplace | lbfgs | 3.11 | 1.07 | 2.9x |
| warfarin_ode_laplace | rtr | 4.73 | 1.07 | 4.4x |
| mm_oral_ode | lbfgs | 2.46 | 1.33 | 1.9x |
| mm_oral_ode | rtr | 3.28 | 1.33 | 2.5x |

| case | build | tape share of first-order solve | rhs | jac | sens (one call per coordinate) | sens (batched columns) |
|---|---|---|---|---|---|---|
| warfarin_ode_laplace | before | 64% | 10% | 47% | 43% | 0% |
| mm_oral_ode | before | 64% | 10% | 46% | 44% | 0% |
| warfarin_ode_laplace | after | 77% | 10% | 72% | 0% | 17% |
| mm_oral_ode | after | 75% | 16% | 68% | 0% | 15% |
