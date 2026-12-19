| stage | law | stop | objective under the stage law | iterations | wall | CL / V / Ka | authoritative |
|:---|:---|:---|:---|---:|---:|---:|:---:|
| `its` | `IterativeTwoStageGaussian` | laplace increase | 69.19, read as LaplaceContinuous | 6 | 0.4 s | 4.374 / 18.84 / 1.183 | no |
| `impmap` | `ImportanceSamplingEm` | stationary | 67.78 ± 0.12 (MC SE), read as ImportanceSamplingContinuous | 26 | 21.4 s | 4.347 / 18.70 / 1.189 | no |
| `laplace` | `LaplaceContinuous` | converged | 69.10 | 3 | 0.1 s | 4.348 / 18.72 / 1.190 | yes |
| direct `fit` | `LaplaceContinuous` | converged | 69.10 | 8 | – | 4.348 / 18.72 / 1.190 | – |
