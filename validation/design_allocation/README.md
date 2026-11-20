# Subject allocation (issue #49)

A design with several groups (elementary designs: each a schedule for a set of template subjects)
allocates `N` subjects across them. Because every information operator of the design layer is a sum of
independent subject contributions, the total is `G = sum_g n_g M_g` with `M_g` a group's mean
per-subject information, and the continuous relaxation optimizes weights `w_g = n_g / N` on the
simplex (`rtr_core` on a probability-simplex chart, floored by minimum group sizes, jointly with the
groups' times where they move). The exact design is a named rounding of the relaxed weights
(Pukelsheim and Rieder's efficient rounding, or largest remainder), an exchange search moving one
subject at a time while the criterion improves, and every integer allocation enumerated where there
are few; every candidate is re-checked for feasibility and re-evaluated on the criterion. The report
keeps the relaxed bound, the gap, the rounded candidate, the exchange path and every tie. An operator
whose subjects are coupled (group-level random effects) is refused: the sum does not hold.

## Independent oracle

`validation/scripts/design_allocation_oracle.py`: three elementary designs of the oral combined-error
model (first-order Fisher-Rao information from the sympy oracle of `design_information`): early
`(0.5, 1, 2)`, middle `(2, 6, 10)` and late `(8, 16, 24)` h, `N = 30`. Titterington's multiplicative
algorithm for the relaxed D-optimal weights (checked by the Kiefer-Wolfowitz equivalence theorem:
`tr(M(w)^-1 M_g) = p` on the support), the same on the floored simplex, every integer allocation, and a
joint scipy optimum of two groups' three times each and their weights.

<!-- allocation:start -->
| case | floors | relaxed weights (mantra) | relaxed weights (oracle) | max abs. difference | efficient rounding | exchange moves | exact allocation | oracle exact (exhaustive) | integer allocations | relaxation gap |
|---|---|---|---|---:|---|---:|---|---|---:|---:|
| `relaxed` | none | early 0.303974, middle 0.488985, late 0.207041 | early 0.303974, middle 0.488985, late 0.207041 | 6.6e-10 | early 9, middle 15, late 6 | 0 | early 9, middle 15, late 6 | early 9, middle 15, late 6 | 496 | 1.14e-03 |
| `floored` | late >= 8 | early 0.295049, middle 0.438285, late 0.266667 | early 0.295049, middle 0.438285, late 0.266667 | 2.9e-11 | early 9, middle 13, late 8 | 0 | early 9, middle 13, late 8 | early 9, middle 13, late 8 | 276 | 3.66e-04 |
<!-- allocation:end -->

![allocation](assets/allocation.png)

The criterion's derivative in each relaxed weight is `N tr(G^-1 M_g) = tr(M(w)^-1 M_g)`: at the relaxed
optimum it equals `p = 11` for every group off its floor (the equivalence theorem), and is smaller for a
group held at its floor (its KKT sign):

<!-- equivalence:start -->
| case | group | at its floor | dPhi/dw_g (mantra) | tr(M(w)^-1 M_g) (oracle) |
|---|---|---|---:|---:|
| `relaxed` | early | no | 11.00000001 | 11.00000000 |
| `relaxed` | middle | no | 10.99999999 | 11.00000000 |
| `relaxed` | late | no | 11.00000000 | 11.00000000 |
| `floored` | early | no | 11.43684181 | 11.43684181 |
| `floored` | middle | no | 11.43684181 | 11.43684181 |
| `floored` | late | yes | 9.79868503 | 9.79868504 |
<!-- equivalence:end -->

## Times and allocation together

Two groups of three movable samples each, and their allocation, searched on one product chart. The
groups share a template and a window, so the optimum is attained twice, once under each labelling;
the oracle reports it with group a the smaller share.

<!-- joint:start -->
|  | mantra (relaxed) | oracle |
|---|---|---|
| group a times (h) | 4.0354, 4.0354, 24.0000 | 4.0354, 4.0354, 24.0000 |
| group b times (h) | 0.2241, 3.2546, 13.4168 | 0.2241, 3.2546, 13.4168 |
| weight of a | 0.255067 | 0.255067 |
| criterion | 43.768691666 | 43.768691666 |
| pressed constraints | `horizon_end:a3` |  |
| exact allocation (a, b) | 8, 22 (43.766027) |  |
<!-- joint:end -->

The joint optimum is degenerate: group `a` takes two samples at the same time and its last at the
horizon's end. On mantra's open design space that is a supremum: the two samples approach each other
and the last approaches 24 h, reported active, while the value agrees with the oracle's closed optimum.

## Reproduce

```sh
just design-allocation     # oracle, release CLI runs, figure; README via render_design_allocation.py
cargo test -p mantra-design --test sampling_allocation
cargo test -p mantra-design --lib allocation
```
