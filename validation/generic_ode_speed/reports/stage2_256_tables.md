| case | optimizer | iterations | final objective | bitwise identical | baseline s | now s | change |
|---|---|---|---|---|---|---|---|
| warfarin_ode_laplace | lbfgs | 37 | -43.37273688233221 | yes | 5.24 | 4.49 | -14.4% |
| warfarin_ode_laplace | rtr | 28 | -43.37273693245484 | yes | 11.86 | 11.23 | -5.3% |
| mm_oral_ode | lbfgs | 46 | -59.478790077933866 | yes | 17.17 | 11.93 | -30.5% |
| mm_oral_ode | rtr | 21 | -59.4788121883171 | yes | 17.97 | 16.54 | -8.0% |

| case | optimizer | build | jet tensor indexing/products | tape execution | allocation | solver / linear algebra | other | value / first / second / higher share of solve time |
|---|---|---|---|---|---|---|---|---|
| warfarin_ode_laplace | lbfgs | before | 27% | 21% | 5% | 4% | 43% | 8 / 0 / 62 / 29 |
| warfarin_ode_laplace | lbfgs | after | 32% | 31% | 11% | 8% | 19% | 12 / 1 / 48 / 39 |
| warfarin_ode_laplace | rtr | before | 42% | 13% | 6% | 7% | 32% | 2 / 20 / 30 / 48 |
| warfarin_ode_laplace | rtr | after | 45% | 18% | 6% | 6% | 25% | 2 / 23 / 24 / 51 |
| mm_oral_ode | lbfgs | before | 15% | 26% | 5% | 8% | 47% | 9 / 0 / 74 / 16 |
| mm_oral_ode | lbfgs | after | 23% | 31% | 7% | 12% | 28% | 17 / 1 / 50 / 32 |
| mm_oral_ode | rtr | before | 32% | 17% | 6% | 9% | 36% | 3 / 26 / 31 / 40 |
| mm_oral_ode | rtr | after | 35% | 19% | 7% | 9% | 30% | 3 / 30 / 22 / 45 |

| case | optimizer | second-order us/step now | FeRx second-order us/step | ratio |
|---|---|---|---|---|
| warfarin_ode_laplace | lbfgs | 3.86 | 1.07 | 3.6x |
| warfarin_ode_laplace | rtr | 5.35 | 1.07 | 5.0x |
| mm_oral_ode | lbfgs | 2.54 | 1.33 | 1.9x |
| mm_oral_ode | rtr | 3.89 | 1.33 | 2.9x |
