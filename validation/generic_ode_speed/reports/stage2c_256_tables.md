| case | optimizer | iterations | final objective | bitwise identical | baseline s | now s | change |
|---|---|---|---|---|---|---|---|
| warfarin_ode_laplace | lbfgs | 37 | -43.37273688233221 | yes | 4.34 | 3.90 | -10.2% |
| warfarin_ode_laplace | rtr | 28 | -43.37273693245484 | yes | 11.04 | 9.03 | -18.2% |
| mm_oral_ode | lbfgs | 46 | -59.478790077933866 | yes | 11.87 | 11.05 | -6.9% |
| mm_oral_ode | rtr | 21 | -59.4788121883171 | yes | 16.29 | 13.97 | -14.2% |

| case | optimizer | build | jet tensor indexing/products | tape execution | allocation | solver / linear algebra | other | value / first / second / higher share of solve time |
|---|---|---|---|---|---|---|---|---|
| warfarin_ode_laplace | lbfgs | before | 32% | 31% | 11% | 8% | 19% | 12 / 1 / 48 / 39 |
| warfarin_ode_laplace | lbfgs | after | 22% | 42% | 3% | 8% | 24% | 13 / 1 / 52 / 34 |
| warfarin_ode_laplace | rtr | before | 45% | 18% | 6% | 6% | 25% | 2 / 23 / 24 / 51 |
| warfarin_ode_laplace | rtr | after | 31% | 23% | 10% | 7% | 29% | 3 / 27 / 28 / 42 |
| mm_oral_ode | lbfgs | before | 23% | 31% | 7% | 12% | 28% | 17 / 1 / 50 / 32 |
| mm_oral_ode | lbfgs | after | 20% | 32% | 8% | 12% | 28% | 18 / 1 / 52 / 30 |
| mm_oral_ode | rtr | before | 35% | 19% | 7% | 9% | 30% | 3 / 30 / 22 / 45 |
| mm_oral_ode | rtr | after | 25% | 19% | 7% | 10% | 39% | 4 / 35 / 23 / 38 |

| case | optimizer | second-order us/step now | FeRx second-order us/step | ratio |
|---|---|---|---|---|
| warfarin_ode_laplace | lbfgs | 3.60 | 1.07 | 3.4x |
| warfarin_ode_laplace | rtr | 5.07 | 1.07 | 4.7x |
| mm_oral_ode | lbfgs | 2.41 | 1.33 | 1.8x |
| mm_oral_ode | rtr | 3.38 | 1.33 | 2.5x |
