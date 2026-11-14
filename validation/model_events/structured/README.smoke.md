# Model-triggered events: recovery through every latent structure

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just model-events-structured-recovery`; a smoke run never writes it.

<!-- model-events-structured-recovery:start -->
| structure | seed | parameter | truth | estimate | reported SE | z | converged | rescues applied |
|---|---:|---|---:|---:|---:|---:|---|---:|
| occasion | 3266 | K | 0.3 | 0.3068 | 0.012 | +0.56 | yes | 120 |
| occasion | 3266 | TRES | 5 | 5.065 | 0.14 | +0.46 | yes | 120 |
| occasion | 3266 | SIGMA_PROP | 0.1 | 0.09993 | 0.003 | -0.02 | yes | 120 |
| period | 3266 | K | 0.3 | 0.294 | 0.013 | -0.44 | yes | 160 |
| period | 3266 | TRES | 5 | 4.93 | 0.14 | -0.49 | yes | 160 |
| period | 3266 | SIGMA_PROP | 0.1 | 0.09938 | 0.0026 | -0.24 | yes | 160 |
| group | 3266 | K | 0.3 | 0.3001 | 0.014 | +0.01 | yes | 80 |
| group | 3266 | TRES | 5 | 5.079 | 0.42 | +0.19 | yes | 80 |
| group | 3266 | SIGMA_PROP | 0.1 | 0.09908 | 0.0035 | -0.26 | yes | 80 |
| group_occasion | 3266 | K | 0.3 | 0.307 | 0.012 | +0.57 | yes | 120 |
| group_occasion | 3266 | TRES | 5 | 5.415 | 0.37 | +1.17 | yes | 120 |
| group_occasion | 3266 | SIGMA_PROP | 0.1 | 0.0995 | 0.003 | -0.16 | yes | 120 |
| group_chain | 3266 | K | 0.3 | 0.3003 | 0.014 | +0.02 | yes | 80 |
| group_chain | 3266 | TRES | 5 | 4.681 | 0.39 | -0.79 | yes | 80 |
| group_chain | 3266 | SIGMA_PROP | 0.1 | 0.09924 | 0.0035 | -0.22 | yes | 80 |

40 subjects per replicate, 1 replicate(s) per structure, each fitted by its structure's own `rtr` fitter: 5 of 5 fits converged. Every |z| is at most 3, each against the estimate's own reported SE: `K`'s and `TRES`'s on the log scale, `SIGMA_PROP`'s on its natural scale.

| structure | seed | optimizer | converged | iterations | objective - rtr (nats) |
|---|---:|---|---|---:|---:|
| group | 3266 | `bfgs` | yes | 27 | -1.6e-09 |

Each line search the structure's fitter lists, fitted to the first replicate from the same start (issue #331): every fit converged to `rtr`'s objective within 0.0001 nats.
<!-- model-events-structured-recovery:end -->

<!-- evidence-tier: smoke -->
