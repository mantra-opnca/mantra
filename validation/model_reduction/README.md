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
<!-- generated:model-reduction:end -->
