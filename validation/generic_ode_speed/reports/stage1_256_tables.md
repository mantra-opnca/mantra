| case | optimizer | iterations | final objective | bitwise identical | baseline s | now s | change |
|---|---|---|---|---|---|---|---|
| warfarin_ode_laplace | lbfgs | 37 | -43.37273688233221 | yes | 6.58 | 5.12 | -22.1% |
| warfarin_ode_laplace | rtr | 28 | -43.37273693245484 | yes | 14.58 | 11.63 | -20.3% |
| mm_oral_ode | lbfgs | 46 | -59.478790077933866 | yes | 22.53 | 17.07 | -24.2% |
| mm_oral_ode | rtr | 21 | -59.4788121883171 | yes | 23.28 | 17.85 | -23.3% |

| case | optimizer | build | jet tensor indexing/products | tape execution | allocation | solver / linear algebra | other | value / first / second / higher share of solve time |
|---|---|---|---|---|---|---|---|---|
| warfarin_ode_laplace | lbfgs | before | 19% | 11% | 26% | 5% | 38% | 8 / 0 / 69 / 23 |
| warfarin_ode_laplace | lbfgs | after | 27% | 21% | 5% | 4% | 43% | 8 / 0 / 62 / 29 |
| warfarin_ode_laplace | rtr | before | 36% | 12% | 24% | 5% | 23% | 3 / 24 / 33 / 40 |
| warfarin_ode_laplace | rtr | after | 42% | 13% | 6% | 7% | 32% | 2 / 20 / 30 / 48 |
| mm_oral_ode | lbfgs | before | 3% | 25% | 21% | 4% | 47% | 24 / 0 / 71 / 5 |
| mm_oral_ode | lbfgs | after | 15% | 26% | 5% | 8% | 47% | 9 / 0 / 74 / 16 |
| mm_oral_ode | rtr | before | 26% | 15% | 24% | 5% | 30% | 5 / 30 / 34 / 32 |
| mm_oral_ode | rtr | after | 32% | 17% | 6% | 9% | 36% | 3 / 26 / 31 / 40 |

| case | optimizer | second-order us/step now | FeRx second-order us/step | ratio |
|---|---|---|---|---|
| warfarin_ode_laplace | lbfgs | 5.63 | 1.07 | 5.3x |
| warfarin_ode_laplace | rtr | 7.06 | 1.07 | 6.6x |
| mm_oral_ode | lbfgs | 5.37 | 1.33 | 4.0x |
| mm_oral_ode | rtr | 5.90 | 1.33 | 4.4x |
