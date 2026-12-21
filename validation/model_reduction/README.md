# Model reduction by manifold boundaries against independent references (issue #445)

This study holds `mantra reduce trace` and `mantra reduce limit`
([`docs/model-reduction.md`](../../docs/model-reduction.md)) to references that share none of
their code (`validation/scripts/model_reduction.py`). The fixtures are under `fixtures/`.

1. **A sum of two exponentials** with a slow second phase. Its scaled predictions, Jacobian and
   Hessians are closed forms. The reference geodesic is the Levi-Civita one: Christoffel symbols
   from the metric's analytic derivatives, integrated by scipy's DOP853. MANTRA integrates the
   embedded form through an SVD of exact dual derivatives with its own Dormand-Prince pair. The
   two are compared where the reference metric's condition number is at most `1e8`. Beyond that
   the Christoffel form loses the digits the embedded form keeps, and the closed-form Jacobian at
   MANTRA's own points checks the rest of the path. The vanishing rate `K2 -> 0` is applied as a
   rewrite, and its child is calibrated again by scipy's least squares.

   There are two comparators, reported and never gated:
   - the straight weak direction `c0 + tau v0`;
   - a profile of the prediction-matching cost along `ln K2`, the others matched again at each
     value (Maiwald et al. 2016).
2. **A PK/PD model with an Emax effect.** The limit `EMAX, EC50 -> inf` with `EMAX / EC50` finite
   is a supplied linear child. It is accepted on a lower dose and rejected on a high one, where
   the effect saturates.
3. **A reaction network** with a fast equilibrium `A <-> B` and a slow `B -> C`. The limit `KF, KR
   -> inf` with `KF / KR` finite is a supplied lumped child. It is accepted on a later dosing
   experiment and rejected on a protected reading of `B` taken 18 s after the dose, before the
   equilibrium is reached. The parent is solved by scipy's Radau and the child in closed form.

Each boundary is traced again under tighter tolerances (the solver's and the trace's divided by
100 and 10) and from anchors 5% either side. Each must end at the same outcome with the same
weakest direction. The trace and the limit report must be the same bytes at 1, 2 and 8 threads.

The criteria were stated in the script before the first run (`CRITERIA`). Run the study on a
clean tree with `just on-demand model-reduction`, which takes about a minute.

<!-- generated:model-reduction:begin -->
Recorded at `de174fbf9b`, MANTRA under `--generic-ode-rtol 1e-10 --generic-ode-atol 1e-12`, 45 s in all.

**Sum of exponentials.** MANTRA's trace against the closed form and the Levi-Civita geodesic:

| check | measured | criterion | holds |
|---|---|---|---|
| anchor singular values | 5.6e-16 | at most 1e-08 | yes |
| anchor weakest direction, cosine | 1.000000000000 | at least 1 - 1e-09 | yes |
| minus branch: singular values on the path | 1.3e-15 | at most 1e-06 | yes |
| minus branch: coordinates against Levi-Civita (67 of 100 points) | 8.9e-07 | at most 1e-05 | yes |
| minus branch: decline at the boundary, closed form | 4.80e-04 | at most 1.01e-03 | yes |
| plus branch: singular values on the path | 1.9e-14 | at most 1e-06 | yes |
| plus branch: coordinates against Levi-Civita (93 of 128 points) | 5.8e-06 | at most 1e-05 | yes |
| plus branch: decline at the boundary, closed form | 3.65e-04 | at most 1.01e-03 | yes |
| K2 = 0 rewrite accepted and written | accepted | accepted | yes |
| K2 = 0 child against scipy's least squares | 7.5e-09 | at most 1e-04 | yes |
| K2 = 0 validation predictions | 1.2e-16 | at most 1e-06 | yes |

![The sum of exponentials](assets/sum_of_exponentials.svg)

The profile of the matching cost along `ln K2` ends at 7.030 at the boundary's rate; the K2 = 0 child's calibrated cost is 7.038.

**Supplied limits in context.** Each child is calibrated to the parent's anchor predictions on the design QoIs and gated on one held-out experiment. The calibration and the validation predictions are checked against the study's own references:

| model | context | trace | free parameters | child | worst failing QoI (parent against child) | calibration | predictions | holds |
|---|---|---|---|---|---|---:|---:|---|
| pkpd | low_dose | boundary candidate | 5 to 4 | accepted | none | 1.1e-10 | 2.5e-16 | yes |
| pkpd | high_dose | boundary candidate | 5 to 4 | rejected | EFFECT at 1 h: 2.29 against 4.4 | 1.1e-10 | 3.9e-16 | yes |
| fast equilibrium | late | boundary candidate | 3 to 2 | accepted | none | 8.1e-10 | 3.7e-13 | yes |
| fast equilibrium | early | boundary candidate | 3 to 2 | rejected | B_CONC at 0.005 h: 1.04 against 3.33 | 9.0e-10 | 1.5e-13 | yes |

![Parent and child in each context](assets/contexts.svg)

**Stability.** Each boundary traced again:

| model | variant | outcome | weakest direction, cosine | holds |
|---|---|---|---:|---|
| sum of exponentials | tighter tolerances | boundary candidate | 1.0000 | yes |
| sum of exponentials | anchor x0.95 | boundary candidate | 1.0000 | yes |
| sum of exponentials | anchor x1.05 | boundary candidate | 1.0000 | yes |
| fast equilibrium | tighter tolerances | boundary candidate | 1.0000 | yes |
| fast equilibrium | anchor x0.95 | boundary candidate | 1.0000 | yes |
| fast equilibrium | anchor x1.05 | boundary candidate | 1.0000 | yes |

At 1, 2, 8 threads the traces are byte-identical and the limit reports byte-identical.
<!-- generated:model-reduction:end -->
