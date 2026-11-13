# Model-triggered events: recovery through every latent structure (issue #326)

A fit of a plan whose generated event moves with an occasion-, period- or group-level random
effect, by that structure's own fitter: every one runs the full derivative scope, which carries
the generated events. `validation/scripts/model_events_structured_recovery.py` simulates each
population from the closed form with NumPy (a 5 mg rescue `TRES_i` after each dose, `TRES_i = TRES
exp(ETA_T + ...)` with the structure's effects) and fits it with `mantra fit` from a perturbed
start. No observation falls between 1.5 h and 16 h after a dose, where the rescues are: a rescue
that moved across an observation would move it by 5 mg. Every commit runs one replicate of each
structure ([`README.smoke.md`](README.smoke.md)); the full study is `just on-demand
model-events-structured-recovery`.

<!-- model-events-structured-recovery:start -->
| structure | seed | parameter | truth | estimate | reported SE | z | converged | rescues applied |
|---|---:|---|---:|---:|---:|---:|---|---:|
| occasion | 3266 | K | 0.3 | 0.3068 | 0.012 | +0.56 | yes | 120 |
| occasion | 3266 | TRES | 5 | 5.065 | 0.14 | +0.46 | yes | 120 |
| occasion | 3266 | SIGMA_PROP | 0.1 | 0.09993 | 0.003 | -0.02 | yes | 120 |
| occasion | 3267 | K | 0.3 | 0.3021 | 0.015 | +0.14 | yes | 120 |
| occasion | 3267 | TRES | 5 | 4.979 | 0.12 | -0.17 | yes | 120 |
| occasion | 3267 | SIGMA_PROP | 0.1 | 0.09697 | 0.0029 | -1.05 | yes | 120 |
| occasion | 3268 | K | 0.3 | 0.2896 | 0.014 | -0.72 | yes | 120 |
| occasion | 3268 | TRES | 5 | 4.782 | 0.14 | -1.51 | yes | 120 |
| occasion | 3268 | SIGMA_PROP | 0.1 | 0.09954 | 0.003 | -0.15 | yes | 120 |
| occasion | 3269 | K | 0.3 | 0.3077 | 0.015 | +0.52 | yes | 120 |
| occasion | 3269 | TRES | 5 | 5.14 | 0.13 | +1.13 | yes | 120 |
| occasion | 3269 | SIGMA_PROP | 0.1 | 0.1005 | 0.003 | +0.15 | yes | 120 |
| period | 3266 | K | 0.3 | 0.294 | - | - | yes | 160 |
| period | 3266 | TRES | 5 | 4.93 | - | - | yes | 160 |
| period | 3266 | SIGMA_PROP | 0.1 | 0.09938 | - | - | yes | 160 |
| period | 3267 | K | 0.3 | 0.305 | - | - | yes | 160 |
| period | 3267 | TRES | 5 | 5.087 | - | - | yes | 160 |
| period | 3267 | SIGMA_PROP | 0.1 | 0.09732 | - | - | yes | 160 |
| period | 3268 | K | 0.3 | 0.2971 | - | - | yes | 160 |
| period | 3268 | TRES | 5 | 4.998 | - | - | yes | 160 |
| period | 3268 | SIGMA_PROP | 0.1 | 0.09522 | - | - | yes | 160 |
| period | 3269 | K | 0.3 | 0.2696 | - | - | yes | 160 |
| period | 3269 | TRES | 5 | 4.918 | - | - | yes | 160 |
| period | 3269 | SIGMA_PROP | 0.1 | 0.1018 | - | - | yes | 160 |
| group | 3266 | K | 0.3 | 0.3001 | 0.014 | +0.01 | yes | 80 |
| group | 3266 | TRES | 5 | 5.079 | 0.42 | +0.19 | yes | 80 |
| group | 3266 | SIGMA_PROP | 0.1 | 0.09908 | 0.0035 | -0.26 | yes | 80 |
| group | 3267 | K | 0.3 | 0.3408 | 0.016 | +2.78 | yes | 80 |
| group | 3267 | TRES | 5 | 4.494 | 0.19 | -2.51 | yes | 80 |
| group | 3267 | SIGMA_PROP | 0.1 | 0.0991 | 0.0035 | -0.26 | yes | 80 |
| group | 3268 | K | 0.3 | 0.306 | 0.011 | +0.56 | yes | 80 |
| group | 3268 | TRES | 5 | 4.848 | 0.28 | -0.53 | yes | 80 |
| group | 3268 | SIGMA_PROP | 0.1 | 0.09583 | 0.0034 | -1.23 | yes | 80 |
| group | 3269 | K | 0.3 | 0.3233 | 0.017 | +1.41 | yes | 80 |
| group | 3269 | TRES | 5 | 5.078 | 0.34 | +0.23 | yes | 80 |
| group | 3269 | SIGMA_PROP | 0.1 | 0.09968 | 0.0035 | -0.09 | yes | 80 |
| group_occasion | 3266 | K | 0.3 | 0.307 | 0.012 | +0.57 | yes | 120 |
| group_occasion | 3266 | TRES | 5 | 5.415 | 0.37 | +1.17 | yes | 120 |
| group_occasion | 3266 | SIGMA_PROP | 0.1 | 0.0995 | 0.003 | -0.16 | yes | 120 |
| group_occasion | 3267 | K | 0.3 | 0.3021 | 0.015 | +0.13 | yes | 120 |
| group_occasion | 3267 | TRES | 5 | 4.675 | 0.15 | -2.14 | yes | 120 |
| group_occasion | 3267 | SIGMA_PROP | 0.1 | 0.0969 | 0.0029 | -1.08 | yes | 120 |
| group_occasion | 3268 | K | 0.3 | 0.2896 | 0.014 | -0.71 | no | 120 |
| group_occasion | 3268 | TRES | 5 | 4.64 | 0.21 | -1.62 | no | 120 |
| group_occasion | 3268 | SIGMA_PROP | 0.1 | 0.09958 | 0.003 | -0.14 | no | 120 |
| group_occasion | 3269 | K | 0.3 | 0.3076 | 0.015 | +0.51 | yes | 120 |
| group_occasion | 3269 | TRES | 5 | 4.994 | 0.28 | -0.02 | yes | 120 |
| group_occasion | 3269 | SIGMA_PROP | 0.1 | 0.1005 | 0.003 | +0.15 | yes | 120 |
| group_chain | 3266 | K | 0.3 | 0.3003 | 0.014 | +0.02 | yes | 80 |
| group_chain | 3266 | TRES | 5 | 4.681 | 0.39 | -0.79 | yes | 80 |
| group_chain | 3266 | SIGMA_PROP | 0.1 | 0.09924 | 0.0035 | -0.22 | yes | 80 |
| group_chain | 3267 | K | 0.3 | 0.3407 | 0.016 | +2.77 | yes | 80 |
| group_chain | 3267 | TRES | 5 | 4.987 | 0.2 | -0.07 | yes | 80 |
| group_chain | 3267 | SIGMA_PROP | 0.1 | 0.09887 | 0.0035 | -0.32 | yes | 80 |
| group_chain | 3268 | K | 0.3 | 0.306 | 0.011 | +0.56 | yes | 80 |
| group_chain | 3268 | TRES | 5 | 5.521 | 0.31 | +1.79 | yes | 80 |
| group_chain | 3268 | SIGMA_PROP | 0.1 | 0.09595 | 0.0034 | -1.19 | yes | 80 |
| group_chain | 3269 | K | 0.3 | 0.3232 | 0.017 | +1.40 | yes | 80 |
| group_chain | 3269 | TRES | 5 | 4.929 | 0.38 | -0.19 | yes | 80 |
| group_chain | 3269 | SIGMA_PROP | 0.1 | 0.09961 | 0.0035 | -0.11 | yes | 80 |

Uncertainty unavailable (the fit kept, issue #323): "unsupported feature: OccasionMetricField does not yet extend its chart or dense assembly to a period-level Rho block (issue #81 Stage 2a phase 4); uncertainty reporting for a model with a period-level random-effect block is not yet supported"

40 subjects per replicate, 4 replicate(s) per structure, each fitted by its structure's own `rtr` fitter: 19 of 20 fits converged (group_occasion seed 3268 stopped when its trust region collapsed after 75 iterations with the gradient norm at 0.001, its estimates within the bound). Every |z| is at most 3, each against the estimate's own reported SE: `K`'s and `TRES`'s on the log scale, `SIGMA_PROP`'s on its natural scale.
<!-- model-events-structured-recovery:end -->

<!-- evidence-tier: full -->
