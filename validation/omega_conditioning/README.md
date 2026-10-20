# The Laplace objective and its derivatives as a random-effect covariance goes singular (issues #280 and #278)

A Laplace block has a Gaussian prior on its random effects, and every quantity the objective needs from it can be written through the prior's inverse: the conditional Hessian `H = A + Omega^-1`, the gradient `g + Omega^-1 eta` a mode search stops on, the chart derivatives `Omega^-1 (dOmega) Omega^-1`. Their entries grow as the inverse and the inverse square of Omega's smallest eigenvalue while the quantities wanted from them stay of order one, so they are differences of large numbers once Omega is nearly singular along a direction that is not a coordinate axis. Three things went wrong, and a fit whose optimum has a variance near zero met all of them (`validation/population_mixture/README.md`):

- **Derivatives.** The analytic gradient in the Omega coordinates lost accuracy as `1 / lambda_min^2`, in the dense closure, the adjoint backend and the adaptive Gauss-Hermite closure alike, and the Hessian with it.
- **The mode search.** Its gradient could not be resolved below `eps |Omega^-1| |eta|`, so a search ran out its iteration budget at a tolerance it had met. Where a search started at a point whose observation term is not convex, the damping it falls back to (a Gershgorin bound) was the size of `Omega^-1`'s off-diagonal entries, `1e4` and more, and the search crawled.
- **The value.** The same damping went into the factor the Laplace log-determinant is read from, and the objective was off by nats.

## What changed

Everything over the random-effect index of a Laplace block is done in the basis `x = L z` where the block's prior covariance `L L^T` is the identity, with `L` held at the current point. There the prior is `0.5 z'z`, the conditional Hessian is `W = I + L^T A L`, the gradient is `L^T g + z`, and the chart derivatives of `Omega~(theta) = L^-1 Omega(theta) L^-T` are `S_c = L^-1 (dOmega/dtheta_c) L^-T`: all of order one. It is a change of basis, not of parameterization or of meaning: the objective and its derivatives with respect to `theta` are the same numbers, the formulas are unchanged, and no `Omega^-1` is formed.

- The single-level closure (`crates/mantra-information/src/whitened_eta.rs`): the dense gradient and Hessian, the adjoint gradient, the matrix-free Hessian-vector operator, the per-class closures of a `population_mixture`, and the adaptive Gauss-Hermite closure with its grid. They are given the joint derivative tensors with each eta slot contracted with `L`. (Issue #278 took the Laplace closures of this list one step further; see below.)
- Every conditional-mode search and the Laplace term read at its mode (`crates/mantra-engine/src/prior_whitening.rs`): single-level, occasion-aware and its screened, block-eliminated and linearized treatments, group, group-occasion and group-chain. The observation term is evaluated at `x = L z` and the prior added as `0.5 z'z`; `ln|H| = ln|W| - ln|Omega|`.
- The occasion and group closures (`crates/mantra-information/src/latent_elimination.rs`), which eliminate their latent vector through one shared function. Their log-determinant gradient is a finite difference, now of `0.5 ln|W|` alone, with `ln|Omega|`'s part in closed form: a perturbed plan's covariance is factored again from a matrix, and its `ln|Omega|` is then good to `eps |Omega| / lambda_min` only.
- The conditional-Hessian audit, the diagnostics' posterior variances and leverages, and the `JointSimultaneous` optimizer: its joint blocks over `(theta, eta_1..N)` are assembled with each subject's random effects in that basis (`mantra_information::subject_whitened_joint_blocks_at`) and its step is solved there under either control. (That is its default, centered state; issue #282 added a declared non-centered one, below.)

A search still stops on, and reports, the norm of the gradient with respect to the random effects themselves (the whitened gradient mapped back with `L^-T`, whose rounding error grows as the inverse of `L`'s smallest pivot and not its square), and a step-length bound is still a length in them: `eta_tolerance` means what it meant, and a search of a well-conditioned problem ends where it did.

## What issue #278 added

Issue #280 stopped at a pivot of `1e-6`, a smallest eigenvalue of Omega near `1e-12`, and said why: a plan held Omega as a matrix, and the factor recovered from `L L^T` has lost its smallest pivot to `eps` over that pivot's share of its diagonal entry (`validation/positive_definiteness/README.md`). Issue #278 has the plan carry the factor: the grammar declares a covariance by it (`covariance_cholesky`), a move on the log-Cholesky chart hands its factor to the plan, and everything that whitens a random effect reads that one factor. The sweeps here are built that way and go on to a pivot of `1e-12`. Past `1e-6` three more things turned up, in this order.

- **A mode handed over as a latent vector.** The closures took each subject's conditional mode as `eta` and whitened it again, `z = L^-1 eta`. Along a direction whose pivot `p` has collapsed the mode is `z = O(p)`, its image in `eta` is rounding beside the other components, and `L^-1 eta` returns it to `eps |eta| / p`, which the prior's derivatives then divide by `p` again. The Laplace gradient in the coordinates of the collapsing row was off by `1.6e-3` at a pivot of `1e-8` and by `4e5` at `1e-12` on the in-crate fixture (gradient scale 500). A subject's evaluation now carries the mode in the coordinates its search left it in (`SubjectEvaluation::eta_whitened`), and a closure reads those.
- **The prior's own curvature.** With that fixed the Hessian could be checked, and it was wrong from `1e-8`. Held at the current factor, `Omega~(c) = L^-1 Omega(c) L^-T` has a derivative of order `1/p` in the strict-lower coordinate of a collapsing row, the prior `0.5 z' Omega~(c)^-1 z` has a second derivative `z_j^2 / p^2` there, and the implicit-function correction takes all but an order-one remainder of it away again. No rearrangement of those two terms is exact in floating point.
- **So the single-level Laplace closures change basis once more** (`crates/mantra-information/src/moving_basis.rs`). They eliminate the random effects in coordinates `w` with `eta = B(c) w`, where `B(c) B(c)^T = Omega(c)` at every `c` and not only at the current point. A subject's term is then `f(theta, B(c) w) + 0.5 w'w + 0.5 ln|I + B(c)^T A B(c)|`: the prior has no parameter, Omega enters through the point the observation term is evaluated at, and an Omega coordinate is one more coordinate of that term's joint derivative, composed by the chain rule through `(c, w) -> B(c) w` (`MovingBasis::compose`). Its derivatives are entries of `B`, entries of `w` and ones. The two bases are one change of latent variable apart, the identity at the current point, so the objective and its total derivatives are the same numbers. `B` is the free block's factor with each structural copy written out: a `same` replica is the rows of its source in columns of its own, a held group the constant factor the plan carries for it.
- **What still holds the factor where it is.** The adaptive Gauss-Hermite closure, the occasion and group closures (`latent_elimination.rs`), the conditional-objective closure and the joint blocks of `JointSimultaneous` under its default, centered state. Their gradients are right at every pivot of the sweep, given the carried mode. Their second-order blocks are the difference described above, and the tables below give the pivot each holds to. `FitConfig::covariance_pivot_floor` (default `1e-14` of the variance, a pivot of `1e-7` of its standard deviation) is where a fit stops following a variance down.

## Gate

Declared in the script before the run, on the working tree's rows:

- at every pivot, the dense and the adjoint gradient within `2e-06` of the gradient's largest component of a central difference of their objective (step `0.0001`), and the dense Hessian and the matrix-free operator within `0.0001` of the Hessian's largest entry of a central difference of the gradient (step `0.001`);
- the adaptive Gauss-Hermite gradient within the gradient bound down to a pivot of `1e-12`, and its observed Hessian within the Hessian bound down to `1e-07`;
- every conditional-mode search of the occasion-aware plan converged and its closure's gradient within the gradient bound of a central difference of its objective down to `1e-12`, and its conditional Hessian within the Hessian bound of a central difference of its conditional gradient down to `1e-05`;
- the same for the group closure, down to `1e-12` and `1e-06`;
- the ranges of the last three are those each closure held when issue #278 closed: they are bounds against regression over a range, and the rows past them are reported, not gated;
- the `JointSimultaneous` fit within `0.5` nats of the objective the default optimizer converges to from the same start;
- no subject evaluation of the parent-metabolite fit without a converged mode, and no line search of its mode searches exhausted;
- and the commit before the issue's first change must miss each of these kinds of bound;
- as a control at the other end of the scale, where that commit was right: with a loose prior, every evaluation it completes converges to its objective within `1e-06` relative, no search taking more than 2 iterations beyond its longest.

Result: **passed**.

"Before" is the example as it was at `033c5043`, which hands a plan the matrix `L L^T`, built and run at `f7061aa8`, the commit before issue #280's first change (`validation/scripts/omega_conditioning_baseline.sh`, recorded in `reports/conditioning_baseline.json`). That commit refuses the matrix past a pivot of `1e-6` (its absolute pivot test, the subject of issue #278), and those cells say so. "Now" is the working tree, with Omega declared by its factor, regenerated by `just validation`. The smallest eigenvalue of this Omega is about 0.98 times the square of the pivot.

![derivative errors against the last pivot of Omega's factor, before and now](assets/omega-conditioning.png)

## Gradient

`validation/basic/fixtures/simple_initial.model.json with Omega declared by its factor, last pivot varied`, 8 subjects. Largest error over all coordinates, against a central difference of the cold population objective.

| Last pivot of Omega's factor | Largest gradient component | Before, dense | Before, adjoint | Now, dense | Now, adjoint | Now, Omega coordinates only |
|---:|---:|---:|---:|---:|---:|---:|
| 1e-01 | 7.3e+01 | 7.9e-06 | 7.9e-06 | 7.9e-06 | 7.9e-06 | 6.5e-06 |
| 1e-02 | 4.3e+02 | 9.1e-05 | 9.1e-05 | 8.9e-05 | 8.9e-05 | 8.9e-05 |
| 1e-03 | 4.4e+02 | 9.8e-05 | 9.8e-05 | 9.8e-05 | 9.8e-05 | 9.8e-05 |
| 1e-04 | 4.4e+02 | 9.8e-05 | 9.8e-05 | 9.8e-05 | 9.8e-05 | 9.8e-05 |
| 1e-05 | 4.4e+02 | 1.7e-02 | 1.7e-02 | 9.8e-05 | 9.8e-05 | 9.8e-05 |
| 1e-06 | 4.4e+02 | 3.3e+02 | 3.3e+02 | 9.8e-05 | 9.8e-05 | 9.8e-05 |
| 1e-07 | 4.4e+02 | refused | refused | 9.8e-05 | 9.8e-05 | 9.8e-05 |
| 1e-08 | 4.4e+02 | refused | refused | 9.8e-05 | 9.8e-05 | 9.8e-05 |
| 1e-09 | 4.4e+02 | refused | refused | 9.8e-05 | 9.8e-05 | 9.8e-05 |
| 1e-10 | 4.4e+02 | refused | refused | 9.8e-05 | 9.8e-05 | 9.8e-05 |
| 1e-11 | 4.4e+02 | refused | refused | 9.8e-05 | 9.8e-05 | 9.8e-05 |
| 1e-12 | 4.4e+02 | refused | refused | 9.8e-05 | 9.8e-05 | 9.8e-05 |

## Hessian

Largest error over all entries, against a central difference of the dense gradient. Before issue #280 the gradient being differenced was itself wrong at a pivot of `1e-5` and `1e-6`, so those "before" entries are the disagreement of two wrong quantities: either way, the Hessian did not describe the gradient.

| Last pivot of Omega's factor | Largest Hessian entry | Before, dense | Before, operator | Now, dense | Now, operator |
|---:|---:|---:|---:|---:|---:|
| 1e-01 | 5.2e+02 | 3.4e-03 | 3.4e-03 | 3.2e-03 | 3.2e-03 |
| 1e-02 | 4.9e+03 | 1.1e-01 | 1.1e-01 | 1.1e-01 | 1.1e-01 |
| 1e-03 | 5.1e+03 | 1.2e-01 | 1.2e-01 | 1.2e-01 | 1.2e-01 |
| 1e-04 | 5.1e+03 | 1.2e-01 | 1.2e-01 | 1.2e-01 | 1.2e-01 |
| 1e-05 | 5.1e+03 | 3.3e+02 | 3.3e+02 | 1.2e-01 | 1.2e-01 |
| 1e-06 | 5.1e+03 | 2.1e+06 | 2.1e+06 | 1.2e-01 | 1.2e-01 |
| 1e-07 | 5.1e+03 | refused | refused | 1.2e-01 | 1.2e-01 |
| 1e-08 | 5.1e+03 | refused | refused | 1.2e-01 | 1.2e-01 |
| 1e-09 | 5.1e+03 | refused | refused | 1.2e-01 | 1.2e-01 |
| 1e-10 | 5.1e+03 | refused | refused | 1.2e-01 | 1.2e-01 |
| 1e-11 | 5.1e+03 | refused | refused | 1.2e-01 | 1.2e-01 |
| 1e-12 | 5.1e+03 | refused | refused | 1.2e-01 | 1.2e-01 |

With the factor held where it is (issue #280's form, which these two closures had until issue #278) the same Hessian on the in-crate fixture was right to its difference's own accuracy down to a pivot of `1e-7`, `1e-4` of its scale off at `1e-8`, `6e-2` at `1e-9` and `8e4` at `1e-12` (`crates/mantra-fit/src/tests/omega_conditioning.rs`, which now runs to `1e-12`). The adaptive Gauss-Hermite Hessian below is that form on this fixture.

## The closures that hold the factor where it is

The adaptive Gauss-Hermite closure, on the same fixture with 3 nodes per random effect (the default grid factor): its gradient against a central difference of that objective, and its observed Hessian against a central difference of that gradient. The grid is built on the factor of `W` and is the same grid: the lower Cholesky factor of `H^-1` is `L` times that of `W^-1`. Errors are relative to the largest entry.

| Last pivot of Omega's factor | Gradient before | Gradient now | Observed Hessian now |
|---:|---:|---:|---:|
| 1e-01 | 2.7e-08 | 2.7e-08 | 6.4e-06 |
| 1e-02 | 2.2e-07 | 2.2e-07 | 2.2e-05 |
| 1e-03 | 2.2e-07 | 2.2e-07 | 2.3e-05 |
| 1e-04 | 2.2e-07 | 2.2e-07 | 2.3e-05 |
| 1e-05 | 4.6e-07 | 2.2e-07 | 2.3e-05 |
| 1e-06 | 1.9e-03 | 2.2e-07 | 2.4e-05 |
| 1e-07 | refused | 2.2e-07 | 2.9e-05 |
| 1e-08 | refused | 2.2e-07 | 4.6e-04 |
| 1e-09 | refused | 2.2e-07 | 1.1e-01 |
| 1e-10 | refused | 2.2e-07 | 6.4e+00 |
| 1e-11 | refused | 2.4e-07 | 9.7e+02 |
| 1e-12 | refused | 1.6e-07 | 1.5e+05 |

The group closure, on `fixtures/one_compartment_iv_bolus_group_only.model.json with a second subject-level effect on V and Omega's factor given the last row (0.03, pivot)`, 2 groups, mode tolerance `1e-09`: its gradient against a central difference of its objective (its log-determinant part is itself a difference, at step `0.0001`), and its conditional Hessian, the curvature its fitter's model is built from, against a central difference of its conditional gradient. The occasion closure's own rows are in the next section; its conditional Hessian is the last column here.

| Last pivot of Omega's factor | Group modes converged | Group objective | Group gradient | Group conditional Hessian | Occasion conditional Hessian |
|---:|---:|---:|---:|---:|---:|
| 1e-01 | 2 of 2 | 24.448302 | 1.7e-07 | 5.4e-05 | 1.5e-05 |
| 1e-02 | 2 of 2 | 27.586062 | 6.0e-08 | 5.6e-05 | 1.5e-05 |
| 1e-03 | 2 of 2 | 27.622175 | 5.8e-08 | 5.6e-05 | 1.5e-05 |
| 1e-04 | 2 of 2 | 27.622537 | 5.8e-08 | 5.6e-05 | 1.5e-05 |
| 1e-05 | 2 of 2 | 27.622540 | 5.8e-08 | 5.6e-05 | 1.5e-05 |
| 1e-06 | 2 of 2 | 27.622540 | 5.8e-08 | 6.2e-05 | 2.7e-04 |
| 1e-07 | 2 of 2 | 27.622540 | 5.8e-08 | 1.1e-03 | 6.3e-02 |
| 1e-08 | 2 of 2 | 27.622540 | 5.8e-08 | 6.0e-03 | 5.1e-01 |
| 1e-09 | 2 of 2 | 27.622540 | 5.8e-08 | 1.0e+00 | 1.0e+00 |
| 1e-10 | 2 of 2 | 27.622540 | 5.8e-08 | 1.1e+00 | 1.0e+00 |
| 1e-11 | 2 of 2 | 27.622540 | 5.8e-08 | 9.8e-01 | 1.8e+00 |
| 1e-12 | 2 of 2 | 27.622540 | 5.8e-08 | 6.7e+01 | 7.4e+00 |

Within the Hessian bound: the adaptive Gauss-Hermite observed Hessian down to a pivot of `1e-07`, the group closure's conditional Hessian down to a pivot of `1e-06`, the occasion closure's conditional Hessian down to a pivot of `1e-05`. Past a pivot of about `1e-9` the conditional gradient these two Hessians are differenced against grows with the inverse pivot as well (the largest entry of its difference goes from 13.9 to 2.86e+09 on the occasion fixture), so the last rows say that the Hessian and the gradient no longer describe each other, not which of them is wrong. The gradients, each against a difference of its objective, hold throughout. These are trust-region model curvatures: a fitter with a wrong one takes worse steps toward the same stationary point.

## The value path of an occasion-aware plan

`fixtures/one_compartment_oral_iov_formulation.model.json with Omega's factor given the last row (0.03, 0.01, pivot)`, 3 subjects, mode tolerance `1e-09` and a budget of 200 iterations a search. Each row is one evaluation of the population objective at that Omega: how many mode searches converged, the iterations they took together, the objective, and the closure's gradient against a central difference of the objective.

| Last pivot of Omega's factor | Converged before | Converged now | Iterations before | Iterations now | Objective before | Objective now | Gradient error before | Gradient error now |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e-01 | 2 of 3 | 3 of 3 | 217 | 21 | 6.5972 | 6.5972 | 1.2e-05 | 1.1e-07 |
| 1e-02 | 3 of 3 | 3 of 3 | 45 | 22 | 6.5805 | 6.5805 | 5.0e-06 | 1.0e-07 |
| 1e-03 | 1 of 3 | 3 of 3 | 406 | 22 | 42.6946 | 6.5803 | 7.1e+01 | 1.0e-07 |
| 1e-04 | 1 of 3 | 3 of 3 | 407 | 22 | 61.3516 | 6.5803 | 8.9e-01 | 1.0e-07 |
| 1e-05 | 1 of 3 | 3 of 3 | 406 | 22 | 77.4980 | 6.5803 | 8.9e-03 | 1.0e-07 |
| 1e-06 | 0 of 3 | 3 of 3 | 600 | 22 | 93.6164 | 6.5803 | 3.2e-03 | 1.0e-07 |
| 1e-07 | 0 of 3 | 3 of 3 | 600 | 22 | 109.7345 | 6.5803 | not evaluable | 1.0e-07 |
| 1e-08 | refused | 3 of 3 | refused | 22 | refused | 6.5803 | refused | 1.0e-07 |
| 1e-09 | refused | 3 of 3 | refused | 22 | refused | 6.5803 | refused | 1.0e-07 |
| 1e-10 | refused | 3 of 3 | refused | 22 | refused | 6.5803 | refused | 1.0e-07 |
| 1e-11 | refused | 3 of 3 | refused | 22 | refused | 6.5803 | refused | 1.0e-07 |
| 1e-12 | refused | 3 of 3 | refused | 22 | refused | 6.5803 | refused | 1.0e-07 |

The marginal likelihood of this plan barely depends on a variance that small, and the objective now says so: it changes by 1.7e-06 from a pivot of `1e-3` to `1e-12`. The earlier objective differed from it by up to 103.2 nats. Its first row shows the second defect of that search on its own, at an ordinary Omega: at this tolerance its acceptance test refused a last step whose decrease the objective cannot resolve, and a search ran to its budget at a point that already met the tolerance. A search started cold now uses the acceptance test a warm one already did (`MODE_SEARCH_MERIT`).

## A fit whose random effects are variables of the step

`validation/population_mixture/fixtures/two_class_recovery.model.json, fixed weights, balanced truth population`. `JointSimultaneous` carries every subject's random effects as variables and solves a joint step over them and `theta`; its trust-region metric factors each subject's block with the same damping fallback. Both fits start with the class clearances 2.5 either side of the classes' midpoint and have 60 iterations.

| Fit | Objective before | Objective now | CL slow, CL fast before | CL slow, CL fast now | Iterations before | Iterations now | Converged before | Converged now |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `JointSimultaneous` | -57.142 | -60.690 | 2.217, 7.693 | 2.026, 7.909 | 60 | 60 | no | no |
| `JointSimultaneous`, non-centered state |  | -60.887 |  | 2.023, 7.980 |  | 60 |  | no |
| `Rtr` (default) | -60.888 | -60.888 | 2.023, 7.980 | 2.023, 7.980 | 41 | 16 | yes | yes |

`JointSimultaneous` ended 3.75 nats above the default optimizer's objective and ends 0.20 above it now, still short of its gradient tolerance at its budget. Its blocks are assembled and its step solved in the whitened basis. Two things stay where they were, because they are lengths in eta and not linear algebra: its Levenberg-Marquardt damping is `lambda L^T L` on a subject's block, which is `lambda I` on its eta (`lambda I` on `z` left that control creeping on four of its own tests), and its secant model of the log-determinant's curvature is held over `(theta, eta_i)`, the coordinates that do not move with `theta`, and contracted with `L` when it is added. The secant update's skip test, which compares `r . s` with `|r| |s|`, measures those two lengths in the whitened basis, where a tight prior direction does not inflate them.

That fit carries `eta` itself, the centered state, with Omega's factor held where it is while a step is solved. Issue #282 added the other parameterization as a declared request (`FitConfig::latent_coordinates`, `--latent-coordinates non-centered`): the state is `w` with `eta = B(c) w`, the basis of the single-level closures above, so the random effects move with Omega and no block of the step grows as a pivot collapses. It had no counterpart before the issue. Here it ends 8.0e-04 nats above the default optimizer's objective in 60 iterations, short of its gradient tolerance at its budget. Either state stops on the same quantity, the merit's gradient over `(theta, w)`: the gradient with respect to `eta` at fixed `eta` is that one divided by a pivot, and a fit to a collapsing variance never met a test in those units. Which state suits which problem is measured in `validation/joint_simultaneous_step/README.md`, section 3c.

## A step the objective cannot judge

`validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint_initial.model.json`, 12 subjects, default `Rtr`. The optimizer's path passes through Omega variances near `1e-13`, where a conditional mode is one Newton step away and that step's predicted decrease is a few parts in `1e14` of the objective. The single-level search asks its objective to confirm a step unless the predicted decrease is under the rounding of the objective's final sum, a few ulps. The objective's real error is larger than that and not known in advance: a residual standardized by a small sigma carries its prediction's rounding error multiplied by `prediction / sigma`. A step inside that error was refused or confirmed by rounding luck; a refused one was halved twenty times, the step radius reduced twenty times, and the search ended unconverged with the eta gradient far above its tolerance, one step from a point that meets it. Every later pass over that subject (the closure, each metric block) searched again from the same point, alone, while the other workers waited.

A Newton step whose predicted decrease is within `1e-12 * max(1, |objective|)` and which leaves the objective within that band of where it was is now taken as a noise step, after its one evaluation: the gradient decides at the next point whether the search goes on, exactly as below the rounding floor (`mantra_engine::step_is_undecidable`; the damped-Newton and Fisher-scoring line search and the trust-region search). It is the rule the occasion-aware search already had as its merit (`ObjectiveValueWithRoundoffSlack`), and the two now read one constant. A step shortened by its radius or its damping is never one: it predicts a small decrease because it is short.

| Parent-metabolite fit | Before | Now |
|---|---:|---:|
| Objective | 104.666151 | 104.666151 |
| Optimizer iterations | 37 | 37 |
| Subject evaluations | 1137 | 1128 |
| Subject evaluations without a converged mode | 31 | 0 |
| Conditional-mode iterations | 3182 | 2793 |
| Line searches | 2045 | 1665 |
| Line searches exhausted | 360 | 0 |
| Objective evaluations in line searches | 8360 | 895 |
| Converged | yes | yes |

## A loose prior

`validation/explore/fixtures/simple.model.json with the first eta's prior standard deviation varied`, 8 subjects. Whitening is the right scale where the prior is tight and, by the mirror image of the same argument, the wrong one where it is loose: a unit of `z_j` is a prior standard deviation of the latent vector, so `L^T A L` grows as its square, the damping a non-convex start falls back to grows with it, and past a standard deviation near `1e11` that damping reaches the ceiling at which a search gives up. A search therefore runs in `u` with `x = L C u`, `C` diagonal and `C_jj = min(1, 1 / |L e_j|)` (`PriorWhitening::for_search`): whitened wherever a column of `L` is at most one latent unit long, and at the latent vector's own scale along the columns that are longer. With every prior standard deviation at most one, which is every other row of this study, `C` is the identity and the search is the whitened one to the bit. What is read at the mode (a closure's elimination, the audit, the quadrature grid) stays in the whitened basis proper, a diagonal rescaling of the search's own quantities.

| Prior standard deviation of the first eta | Objective before | Objective now | Mode-search iterations before | now | Longest search before | now |
|---:|---:|---:|---:|---:|---:|---:|
| 1e+00 | -16.256922 | -16.256922 | 46 | 48 | 7 | 8 |
| 1e+02 | 20.520101 | 20.520101 | 46 | 48 | 7 | 8 |
| 1e+04 | 57.361456 | 57.361456 | 46 | 48 | 7 | 8 |
| 1e+06 | 94.202817 | 94.202817 | 46 | 48 | 7 | 8 |
| 1e+08 | 131.044179 | 131.044179 | 46 | 48 | 7 | 8 |
| 1e+10 | 167.885540 | 167.885540 | 46 | 48 | 7 | 8 |
| 1e+12 | 204.726902 | 204.726902 | 46 | 48 | 7 | 8 |

The objective grows by the logarithm of the standard deviation for each subject and by nothing else: the prior on that eta has stopped mattering, and the mode and its curvature with it. `crates/mantra-engine/src/lib.rs`, `a_loose_prior_is_searched_at_the_latent_vector_s_own_scale`, holds this for the three eta optimizers and fails in the whitened coordinates alone (13 iterations at `1e6` against 10 at `1e3` for one subject, and an evaluation that fails from about `2e11`).

## What the differences can and cannot resolve

The "now" errors are the finite differences' own. The Hessian is differenced at a step of `1e-3` because the gradient carries the conditional modes' residual at the default tolerance, about `1e-5`, and a smaller step divides it.

The rows used to stop at a pivot of `1e-6`, where the representation ran out and not the factorization: a plan held Omega as a matrix, and the factor recovered from `L L^T` has lost its smallest pivot to `eps` over that pivot's share of its diagonal entry (`validation/positive_definiteness/README.md` tabulates that loss for this factor). By a pivot of `1e-8` it is larger than the step of `1e-4` in the log-pivot that the differences here take, so their two points could no longer be told apart. A plan given its factor has no such limit (issue #278), and the two points of every difference here are two factors.

## Still in the eta basis

One thing, named here so that it is not assumed accurate near a singular covariance: the engine's directional mode sensitivity in the variant that takes a caller's own factor of `H`. The eta-basis form of the joint blocks at a carried eta (`subject_joint_blocks_at` and its first-order sibling) was removed once nothing read it. `mantra-geometry`'s Laplace-adequacy probe and the directional mode sensitivity without a caller's factor read the posterior `H^-1 = L W^-1 L^T` from the whitened factor like everything else (`mantra_engine::eta_posterior_covariance`). That was for one factor and not a repair: a solve through a factor of `H` was not measurably worse where it was checked against a finite difference of the mode (`the_eta_posterior_holds_as_omega_goes_singular_off_the_axes` in `crates/mantra-engine/src/lib.rs` holds the formula and records the comparison).

## Also gated in the crates

- `crates/mantra-fit/src/tests/omega_conditioning.rs`: the gradient, the Hessian action and the adaptive Gauss-Hermite gradient (both grid factors) on the in-crate two-effect fixture, through the fitters' own chart, down to a pivot of `1e-12`. The gradient and the Hessian action fail there with the factor held where it is, and the adaptive Gauss-Hermite gradient fails at `1e-11` with the mode taken as a latent vector.
- `crates/mantra-information/src/moving_basis.rs`: the composed derivative against the same function differentiated directly in `(theta, c, w)` under the Hessian, Gradient and Hessian-vector gradings, with a tangent of the chart in the direction column, at a pivot of `1e-9`; and a basis with a replica whose source has covariance with an earlier effect, and a held effect.
- `crates/mantra-information/src/occasion_population_closure.rs`, `objective_and_gradient_agree_as_a_prior_covariance_goes_singular`: every mode search converged and the gradient a difference of the objective, for Omega's and for Pi's last pivot.
- `crates/mantra-engine/src/lib.rs`, `a_step_the_objective_cannot_judge_is_taken_and_one_it_can_is_not`: both searches on an objective that reads `1e-13` high everywhere but at the start, the shortened step that is still refused, and the rise of `1e-9` that is still believed.
- `crates/mantra-engine/src/prior_whitening.rs`: the basis maps against the dense block-diagonal factor, and the whitened carrier against the latent-basis objective through `Sigma^-1`.
- `crates/mantra-information/src/whitened_eta.rs`: a jet contracted with `L` equals the jet seeded in the whitened coordinates, under the dense, Hessian and Gradient gradings.
- `crates/mantra-information/src/agq_closure.rs`, `node_map_differentials_match_finite_differences_for_both_factors`: both grid factors' first and second differentials in the eta basis and in another.
- `crates/mantra-information/src/lib.rs`, `whitened_joint_blocks_at_a_carried_eta_are_the_eta_basis_blocks_and_hold_near_a_singular_omega`: the joint blocks the simultaneous step is built from, against the eta-basis ones where Omega is well conditioned and against a difference of the conditional objective as its last pivot goes to `1e-6`.
- `crates/mantra-fit/src/joint_simultaneous.rs`: the merit's gradient and the model's blocks against finite differences in the basis they are held in, the secant update's skip test, and the step cap as a length in eta.
- `crates/mantra-fit/tests/population_mixture_recovery.rs` (heavy): the fits that could not converge.
