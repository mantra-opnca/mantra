# A complexity rule that also reads design points (#378)

<!-- Rendered by `validation/scripts/sindy_effect_design_rule.py`. Do not edit by hand. -->

`teacher_discrepancy` admits an expression that agrees with the teacher on the subjects' rows.
Where two inputs move together, it can load one input's effect onto the other.
`teacher_discrepancy_at_design` also asks that the expression, still fitted on the subjects
alone, stays close to the teacher at declared points where the inputs vary apart. Points
outside the fitted ranges are counted and never scored. Contract: `docs/effect-discovery.md`,
section 6. Both factors are 1.5, fixed before any run.

## Known functions

20 simulated populations a cell, from issue #227's simulator; `tied_inputs` (correlation 0.95) is new here. Shares are over every planned replicate. The
error is the refitted function's distance from the truth over the truth's own spread (in 0.1
chart units for the null).

| Cell | Rule | Refit converged | Right terms | Rule met | Median terms | Error at subjects | Error at design points |
|:---|:---|---:|---:|---:|---:|---:|---:|
| `base` | rows alone | 1.00 | 0.75 | 1.00 | 2.0 | 0.277 | 0.288 |
| `base` | rows and design points | 1.00 | 0.75 | 1.00 | 2.0 | 0.277 | 0.288 |
| `null` | rows alone | 1.00 | 0.70 | 1.00 | 0.0 | 0.000 | 0.000 |
| `null` | rows and design points | 1.00 | 0.70 | 1.00 | 0.0 | 0.000 | 0.000 |
| `few_subjects` | rows alone | 1.00 | 0.30 | 1.00 | 1.0 | 0.629 | 0.599 |
| `few_subjects` | rows and design points | 1.00 | 0.40 | 1.00 | 1.5 | 0.564 | 0.585 |
| `sparse_sampling` | rows alone | 0.70 | 0.60 | 0.75 | 2.0 | 0.307 | 0.273 |
| `sparse_sampling` | rows and design points | 0.70 | 0.60 | 0.75 | 2.0 | 0.233 | 0.254 |
| `narrow_coverage` | rows alone | 1.00 | 0.15 | 1.00 | 1.0 | 0.360 | 0.291 |
| `narrow_coverage` | rows and design points | 1.00 | 0.45 | 1.00 | 2.0 | 0.374 | 0.329 |
| `correlated_inputs` | rows alone | 1.00 | 0.75 | 1.00 | 2.0 | 0.184 | 0.303 |
| `correlated_inputs` | rows and design points | 1.00 | 0.75 | 1.00 | 2.0 | 0.184 | 0.289 |
| `tied_inputs` | rows alone | 1.00 | 0.10 | 1.00 | 1.0 | 0.233 | 0.894 |
| `tied_inputs` | rows and design points | 1.00 | 0.15 | 1.00 | 1.0 | 0.239 | 0.820 |

| Cell | Selections the new rule changed | Median held-out difference (new minus old, nats per subject) |
|:---|---:|---:|
| `base` | 0.05 | 0.0000 |
| `null` | 0.00 | 0.0000 |
| `few_subjects` | 0.25 | 0.0000 |
| `sparse_sampling` | 0.05 | 0.0000 |
| `narrow_coverage` | 0.45 | 0.0000 |
| `correlated_inputs` | 0.10 | 0.0000 |
| `tied_inputs` | 0.15 | 0.0000 |

## Propofol

1033 subjects, the example of `README.md`. The truth is not known: the distances are from
the teacher, in log clearance, along each covariate with the other at its reference, and at the
median weight and age of each age band.

| Library | Rule | Selected | Rule met | Along weight | Along age | At the age bands | Refit along weight | Refit along age | Held out |
|:---|:---|:---|:---|---:|---:|---:|---:|---:|---:|
| standard | rows alone | `WT:log`, `WT:saturating(0.1)`, `AGE:linear` | yes | 0.690 | 0.696 | 0.017 | 0.699 | 0.713 | 13.8750 |
| standard | rows and design points | `WT:log`, `WT:saturating(0.1)`, `AGE:log`, `AGE:linear`, `AGE:saturating(0.05)` | yes | 0.077 | 0.098 | 0.029 | 0.653 | 0.592 | 13.8301 |
| maturation | rows alone | `WT:log`, `WT:saturating(0.1)`, `AGE:linear`, `AGE:log_saturating(0.09)` | yes | 0.542 | 0.534 | 0.016 | 0.096 | 0.113 | 13.8646 |
| maturation | rows and design points | `WT:log`, `WT:saturating(0.1)`, `AGE:linear`, `AGE:saturating(0.05)`, `AGE:log_saturating(0.09)` | yes | 0.156 | 0.172 | 0.044 | 0.853 | 0.809 | 13.8524 |

![The propofol effect along each covariate](assets/design-rule.png)

## Where fits are lost

Issue #227 counted every fit in one pair of numbers. Apart by stage:

| Stage | Planned | Failed | Not converged |
|:---|---:|---:|---:|
| teacher, every subject | 141 | 0 | 2 |
| teacher, cross-fitting folds | 703 | 0 | 31 |
| refits, every subject | 1265 | 0 | 12 |
| refits, held-out folds | 6303 | 29 | 107 |

5 of 140 replicates did not complete.
- `sparse_sampling` 1: propose (teacher_discrepancy): Error: validation error: no row of the samples is fitted under the request's row selection
- `sparse_sampling` 4: propose (teacher_discrepancy): Error: validation error: stlsq: the selection on the full rows failed: the teacher-discrepancy rules need a teacher_sd on every fitted row
- `sparse_sampling` 11: propose (teacher_discrepancy): Error: validation error: no row of the samples is fitted under the request's row selection
- `sparse_sampling` 14: propose (teacher_discrepancy): Error: validation error: stlsq: the selection on the full rows failed: the teacher-discrepancy rules need a teacher_sd on every fitted row
- `sparse_sampling` 16: propose (teacher_discrepancy): Error: validation error: no row of the samples is fitted under the request's row selection
