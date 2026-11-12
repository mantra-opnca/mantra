# Model-triggered events: recovery through every latent structure

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just model-events-structured-recovery`; a smoke run never writes it.

<!-- model-events-structured-recovery:start -->
| structure | seed | parameter | truth | estimate | reported SE | design SD (log) | z | converged | rescues applied |
|---|---:|---|---:|---:|---:|---:|---:|---|---:|
| occasion | 3266 | K | 0.3 | 0.3068 | 0.0017 | 0.047 | +0.47 | yes | 120 |
| occasion | 3266 | TRES | 5 | 5.065 | 0.13 | 0.017 | +0.42 | yes | 120 |
| occasion | 3266 | SIGMA_PROP | 0.1 | 0.09993 | 0.003 | - | -0.02 | yes | 120 |
| period | 3266 | K | 0.3 | 0.294 | - | 0.047 | -0.42 | yes | 160 |
| period | 3266 | TRES | 5 | 4.93 | - | 0.022 | -0.63 | yes | 160 |
| period | 3266 | SIGMA_PROP | 0.1 | 0.09938 | - | - | - | yes | 160 |
| group | 3266 | K | 0.3 | 0.3001 | 0.0021 | 0.047 | +0.01 | yes | 80 |
| group | 3266 | TRES | 5 | 5.079 | 0.16 | 0.051 | +0.26 | yes | 80 |
| group | 3266 | SIGMA_PROP | 0.1 | 0.09908 | 0.0035 | - | -0.26 | yes | 80 |
| group_occasion | 3266 | K | 0.3 | 0.307 | 0.0017 | 0.047 | +0.48 | yes | 120 |
| group_occasion | 3266 | TRES | 5 | 5.415 | 0.12 | 0.053 | +1.39 | yes | 120 |
| group_occasion | 3266 | SIGMA_PROP | 0.1 | 0.0995 | 0.003 | - | -0.16 | yes | 120 |
| group_chain | 3266 | K | 0.3 | 0.3003 | 0.0021 | 0.047 | +0.02 | yes | 80 |
| group_chain | 3266 | TRES | 5 | 4.681 | 0.17 | 0.11 | -0.56 | yes | 80 |
| group_chain | 3266 | SIGMA_PROP | 0.1 | 0.09924 | 0.0035 | - | -0.22 | yes | 80 |

Uncertainty unavailable (the fit kept, issue #323): "unsupported feature: OccasionMetricField does not yet extend its chart or dense assembly to a period-level Rho block (issue #81 Stage 2a phase 4); uncertainty reporting for a model with a period-level random-effect block is not yet supported"

40 subjects per replicate, 1 replicate(s) per structure, each fitted by its structure's own `rtr` fitter: 5 of 5 fits converged. Every |z| is at most 3: `K`'s and `TRES`'s on the log scale against the design's spread combined with the reported SE (which alone leaves the random effects' variance out, issue #330), `SIGMA_PROP`'s against its reported SE.
<!-- model-events-structured-recovery:end -->

<!-- evidence-tier: smoke -->
