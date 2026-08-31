# Population objective fixtures

The initial population target is `LaplaceContinuous`, not a generic FOCEI claim.
Reports retain each eta mode, gradient norm, iteration count, Hessian log determinant,
convergence status, and contribution to the population objective.

An executable reduction fixture reverses the supplied subject sequence and requires
bitwise-identical `LaplaceContinuous` objective values, failure counts, and
subject-level results. Population evaluation uses canonical subject-identifier order.
