| arm | converged | marginal gradient norm | committed λ_min | committed λ_max | pre-#275 routine at the rebuilt point: λ_min | λ_max | converged λ_min | converged λ_max | negative eigenvalues | relative error of the committed λ_min | converged λ_min, modes 10^4 times tighter |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rtr` | no | 4.841e1 | -3.709e3 | 3.363e4 | -3.709e3 | 3.363e4 | -3.709e3 | 3.363e4 | 2 | +0.0% | -1.427e3 |
| `rtr_cross_blocks_masked` | no | 1.180e3 | -2.841e3 | 4.926e6 | -2.841e3 | 4.926e6 | -2.841e3 | 4.926e6 | 2 | +0.0% | -1.547e4 |
| `simultaneous/laplace_at_eta/modes` | yes | 1.705e-1 | 2.147e-2 | 1.003e3 | 2.147e-2 | 1.003e3 | 2.147e-2 | 1.003e3 | 0 | +0.0% | 2.147e-2 |
| `simultaneous/laplace_at_eta/modes/exact_curvature` | yes | 1.679e-1 | 5.177e-7 | 1.003e3 | 5.177e-7 | 1.003e3 | 1.211e-7 | 1.003e3 | 0 | +327.3% | 1.204e-7 |
| `simultaneous/laplace_at_eta/modes/secant_curvature` | yes | 1.717e-1 | 2.654e-7 | 1.003e3 | 2.654e-7 | 1.003e3 | -8.862e-7 | 1.003e3 | 1 | +129.9% | -8.871e-7 |
| `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | no | 3.724e-1 | -3.352e-4 | 1.003e3 | -3.352e-4 | 1.003e3 | -3.368e-4 | 1.003e3 | 1 | +0.5% | -3.532e-4 |
| `simultaneous/laplace_at_eta/zero` | yes | 1.698e-1 | 2.046e-2 | 1.003e3 | 2.046e-2 | 1.003e3 | 2.046e-2 | 1.003e3 | 0 | +0.0% | 2.046e-2 |
| `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | yes | 1.749e-1 | -2.405e-7 | 1.003e3 | -2.405e-7 | 1.003e3 | -2.054e-6 | 1.003e3 | 1 | +88.3% | -2.055e-6 |
| `rtr_restarted_from_laplace_at_eta_point` | yes | 9.709e-3 | 9.414e-8 | 1.003e3 | 9.414e-8 | 1.003e3 | -6.054e-7 | 1.003e3 | 1 | +115.6% | -6.117e-7 |
