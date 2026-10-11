# The Laplace objective and its derivatives as a random-effect covariance goes singular (issue #280)

A Laplace block has a Gaussian prior on its random effects, and every quantity the objective needs from it can be written through the prior's inverse: the conditional Hessian `H = A + Omega^-1`, the gradient `g + Omega^-1 eta` a mode search stops on, the chart derivatives `Omega^-1 (dOmega) Omega^-1`. Their entries grow as the inverse and the inverse square of Omega's smallest eigenvalue while the quantities wanted from them stay of order one, so they are differences of large numbers once Omega is nearly singular along a direction that is not a coordinate axis. Three things went wrong, and a fit whose optimum has a variance near zero met all of them (`validation/population_mixture/README.md`):

- **Derivatives.** The analytic gradient in the Omega coordinates lost accuracy as `1 / lambda_min^2`, in the dense closure, the adjoint backend and the adaptive Gauss-Hermite closure alike, and the Hessian with it.
- **The mode search.** Its gradient could not be resolved below `eps |Omega^-1| |eta|`, so a search ran out its iteration budget at a tolerance it had met. Where a search started at a point whose observation term is not convex, the damping it falls back to (a Gershgorin bound) was the size of `Omega^-1`'s off-diagonal entries, `1e4` and more, and the search crawled.
- **The value.** The same damping went into the factor the Laplace log-determinant is read from, and the objective was off by nats.

## What changed

Everything over the random-effect index of a Laplace block is done in the basis `x = L z` where the block's prior covariance `L L^T` is the identity, with `L` held at the current point. There the prior is `0.5 z'z`, the conditional Hessian is `W = I + L^T A L`, the gradient is `L^T g + z`, and the chart derivatives of `Omega~(theta) = L^-1 Omega(theta) L^-T` are `S_c = L^-1 (dOmega/dtheta_c) L^-T`: all of order one. It is a change of basis, not of parameterization or of meaning: the objective and its derivatives with respect to `theta` are the same numbers, the formulas are unchanged, and no `Omega^-1` is formed.

- The single-level closure (`crates/mantra-information/src/whitened_eta.rs`): the dense gradient and Hessian, the adjoint gradient, the matrix-free Hessian-vector operator, the per-class closures of a `population_mixture`, and the adaptive Gauss-Hermite closure with its grid. They are given the joint derivative tensors with each eta slot contracted with `L`.
- Every conditional-mode search and the Laplace term read at its mode (`crates/mantra-engine/src/prior_whitening.rs`): single-level, occasion-aware and its screened, block-eliminated and linearized treatments, group, group-occasion and group-chain. The observation term is evaluated at `x = L z` and the prior added as `0.5 z'z`; `ln|H| = ln|W| - ln|Omega|`.
- The occasion and group closures (`crates/mantra-information/src/latent_elimination.rs`), which eliminate their latent vector through one shared function. Their log-determinant gradient is a finite difference, now of `0.5 ln|W|` alone, with `ln|Omega|`'s part in closed form: a perturbed plan's covariance is factored again from a matrix, and its `ln|Omega|` is then good to `eps |Omega| / lambda_min` only.
- The conditional-Hessian audit, the diagnostics' posterior variances and leverages, and the `JointSimultaneous` optimizer: its joint blocks over `(theta, eta_1..N)` are assembled with each subject's random effects in that basis (`mantra_information::subject_whitened_joint_blocks_at`) and its step is solved there under either control.

A search still stops on, and reports, the norm of the gradient with respect to the random effects themselves (the whitened gradient mapped back with `L^-T`, whose rounding error grows as the inverse of `L`'s smallest pivot and not its square), and a step-length bound is still a length in them: `eta_tolerance` means what it meant, and a search of a well-conditioned problem ends where it did.

## Gate

Declared in the script before the run, at every row of the working tree:

- the dense, the adjoint and the adaptive Gauss-Hermite gradient within `2e-06` of the gradient's largest component of a central difference of their objective (step `0.0001`), and the dense Hessian and the matrix-free operator within `0.0001` of the Hessian's largest entry of a central difference of the gradient (step `0.001`);
- every conditional-mode search of the occasion-aware plan converged, and its closure's gradient within `2e-06` of the largest component of a central difference of its objective;
- the `JointSimultaneous` fit within `0.5` nats of the objective the default optimizer converges to from the same start;
- no subject evaluation of the parent-metabolite fit without a converged mode, and no line search of its mode searches exhausted;
- and the commit before the issue's first change must miss each of these kinds of bound;
- as a control at the other end of the scale, where that commit was right: with a loose prior, every evaluation it completes converges to its objective within `1e-06` relative, no search taking more than 2 iterations beyond its longest.

Result: **passed**.

"Before" is the same example built and run at `f7061aa8` (`validation/scripts/omega_conditioning_baseline.sh`, recorded in `reports/conditioning_baseline.json`); "now" is the working tree, regenerated by `just validation`.

![derivative error and mode-search iterations against the smallest eigenvalue of Omega, before and now](assets/omega-conditioning.png)

## Gradient

`validation/basic/fixtures/simple_initial.model.json with Omega = L L^T, last pivot varied`, 8 subjects. Largest error over all coordinates, against a central difference of the cold population objective.

| Smallest eigenvalue of Omega | Condition number | Largest gradient component | Before, dense | Before, adjoint | Now, dense | Now, adjoint | Now, Omega coordinates only |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9.8e-03 | 5.6e+00 | 7.3e+01 | 7.9e-06 | 7.9e-06 | 7.9e-06 | 7.9e-06 | 7.1e-07 |
| 9.8e-05 | 5.6e+02 | 4.3e+02 | 9.1e-05 | 9.1e-05 | 9.1e-05 | 9.1e-05 | 9.1e-05 |
| 9.8e-07 | 5.6e+04 | 4.4e+02 | 9.8e-05 | 9.8e-05 | 9.8e-05 | 9.8e-05 | 9.8e-05 |
| 9.8e-09 | 5.6e+06 | 4.4e+02 | 9.8e-05 | 9.8e-05 | 9.8e-05 | 9.8e-05 | 9.8e-05 |
| 9.8e-11 | 5.6e+08 | 4.4e+02 | 1.7e-02 | 1.7e-02 | 9.8e-05 | 9.8e-05 | 9.8e-05 |
| 9.8e-13 | 5.6e+10 | 4.4e+02 | 3.3e+02 | 3.3e+02 | 9.7e-05 | 9.7e-05 | 9.7e-05 |

## Hessian

Largest error over all entries, against a central difference of the dense gradient. Before the fix the gradient being differenced was itself wrong at the last two rows, so those "before" entries are the disagreement of two wrong quantities: either way, the Hessian did not describe the gradient.

| Smallest eigenvalue of Omega | Largest Hessian entry | Before, dense | Before, operator | Now, dense | Now, operator |
|---:|---:|---:|---:|---:|---:|
| 9.8e-03 | 5.2e+02 | 3.4e-03 | 3.4e-03 | 3.4e-03 | 3.4e-03 |
| 9.8e-05 | 4.9e+03 | 1.1e-01 | 1.1e-01 | 1.1e-01 | 1.1e-01 |
| 9.8e-07 | 5.1e+03 | 1.2e-01 | 1.2e-01 | 1.2e-01 | 1.2e-01 |
| 9.8e-09 | 5.1e+03 | 1.2e-01 | 1.2e-01 | 1.2e-01 | 1.2e-01 |
| 9.8e-11 | 5.1e+03 | 3.3e+02 | 3.3e+02 | 1.2e-01 | 1.2e-01 |
| 9.8e-13 | 5.1e+03 | 2.1e+06 | 2.1e+06 | 1.2e-01 | 1.2e-01 |

## Adaptive Gauss-Hermite gradient

The same fixture under `AdaptiveGaussHermiteContinuous` with 3 nodes per random effect (the default grid factor): the closure's gradient against a central difference of that objective. The grid is built on the factor of `W` and is the same grid: the lower Cholesky factor of `H^-1` is `L` times that of `W^-1`.

| Smallest eigenvalue of Omega | Largest gradient component | Before | Now |
|---:|---:|---:|---:|
| 9.8e-03 | 7.3e+01 | 2.0e-06 | 2.0e-06 |
| 9.8e-05 | 4.3e+02 | 9.2e-05 | 9.2e-05 |
| 9.8e-07 | 4.4e+02 | 9.8e-05 | 9.8e-05 |
| 9.8e-09 | 4.4e+02 | 9.8e-05 | 9.8e-05 |
| 9.8e-11 | 4.4e+02 | 2.0e-04 | 9.8e-05 |
| 9.8e-13 | 4.4e+02 | 8.1e-01 | 9.8e-05 |

## The value path of an occasion-aware plan

`fixtures/one_compartment_oral_iov_formulation.model.json with Omega's factor given the last row (0.03, 0.01, pivot)`, 3 subjects, mode tolerance `1e-09` and a budget of 200 iterations a search. Each row is one evaluation of the population objective at that Omega: how many mode searches converged, the iterations they took together, the objective, and the closure's gradient against a central difference of the objective.

| Smallest eigenvalue of Omega | Converged before | Converged now | Iterations before | Iterations now | Objective before | Objective now | Gradient error before | Gradient error now |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 9.9e-03 | 2 of 3 | 3 of 3 | 217 | 21 | 6.5972 | 6.5972 | 1.2e-05 | 1.1e-07 |
| 9.9e-05 | 3 of 3 | 3 of 3 | 45 | 22 | 6.5805 | 6.5805 | 5.0e-06 | 1.0e-07 |
| 9.9e-07 | 1 of 3 | 3 of 3 | 406 | 22 | 42.6946 | 6.5803 | 7.1e+01 | 1.0e-07 |
| 9.9e-09 | 1 of 3 | 3 of 3 | 407 | 22 | 61.3516 | 6.5803 | 8.9e-01 | 1.0e-07 |
| 9.9e-11 | 1 of 3 | 3 of 3 | 406 | 22 | 77.4980 | 6.5803 | 8.9e-03 | 1.0e-07 |
| 9.9e-13 | 0 of 3 | 3 of 3 | 600 | 22 | 93.6164 | 6.5803 | 3.2e-03 | 1.0e-07 |

The marginal likelihood of this plan barely depends on a variance that small, and the objective now says so: it changes by 1.7e-06 over the last four rows. The earlier objective differed from it by up to 87.0 nats. Its first row shows the second defect of that search on its own, at an ordinary Omega: at this tolerance its acceptance test refused a last step whose decrease the objective cannot resolve, and a search ran to its budget at a point that already met the tolerance. A search started cold now uses the acceptance test a warm one already did (`MODE_SEARCH_MERIT`).

## A fit whose random effects are variables of the step

`validation/population_mixture/fixtures/two_class_recovery.model.json, fixed weights, balanced truth population`. `JointSimultaneous` carries every subject's random effects as variables and solves a joint step over them and `theta`; its trust-region metric factors each subject's block with the same damping fallback. Both fits start with the class clearances 2.5 either side of the classes' midpoint and have 60 iterations.

| Fit | Objective before | Objective now | CL slow, CL fast before | CL slow, CL fast now | Iterations before | Iterations now | Converged before | Converged now |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `JointSimultaneous` | -57.142 | -60.696 | 2.217, 7.693 | 2.026, 7.913 | 60 | 60 | no | no |
| `Rtr` (default) | -60.888 | -60.888 | 2.023, 7.980 | 2.023, 7.980 | 41 | 31 | yes | yes |

`JointSimultaneous` ended 3.75 nats above the default optimizer's objective and ends 0.19 above it now, still short of its gradient tolerance at its budget. Its blocks are assembled and its step solved in the whitened basis. Two things stay where they were, because they are lengths in eta and not linear algebra: its Levenberg-Marquardt damping is `lambda L^T L` on a subject's block, which is `lambda I` on its eta (`lambda I` on `z` left that control creeping on four of its own tests), and its secant model of the log-determinant's curvature is held over `(theta, eta_i)`, the coordinates that do not move with `theta`, and contracted with `L` when it is added. The secant update's skip test, which compares `r . s` with `|r| |s|`, measures those two lengths in the whitened basis, where a tight prior direction does not inflate them.

## A step the objective cannot judge

`validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint_initial.model.json`, 12 subjects, default `Rtr`. The optimizer's path passes through Omega variances near `1e-13`, where a conditional mode is one Newton step away and that step's predicted decrease is a few parts in `1e14` of the objective. The single-level search asks its objective to confirm a step unless the predicted decrease is under the rounding of the objective's final sum, a few ulps. The objective's real error is larger than that and not known in advance: a residual standardized by a small sigma carries its prediction's rounding error multiplied by `prediction / sigma`. A step inside that error was refused or confirmed by rounding luck; a refused one was halved twenty times, the step radius reduced twenty times, and the search ended unconverged with the eta gradient far above its tolerance, one step from a point that meets it. Every later pass over that subject (the closure, each metric block) searched again from the same point, alone, while the other workers waited.

A Newton step whose predicted decrease is within `1e-12 * max(1, |objective|)` and which leaves the objective within that band of where it was is now taken as a noise step, after its one evaluation: the gradient decides at the next point whether the search goes on, exactly as below the rounding floor (`mantra_engine::step_is_undecidable`; the damped-Newton and Fisher-scoring line search and the trust-region search). It is the rule the occasion-aware search already had as its merit (`ObjectiveValueWithRoundoffSlack`), and the two now read one constant. A step shortened by its radius or its damping is never one: it predicts a small decrease because it is short.

| Parent-metabolite fit | Before | Now |
|---|---:|---:|
| Objective | 104.666151 | 104.666151 |
| Optimizer iterations | 37 | 37 |
| Subject evaluations | 1137 | 1128 |
| Subject evaluations without a converged mode | 31 | 0 |
| Conditional-mode iterations | 3182 | 2733 |
| Line searches | 2045 | 1605 |
| Line searches exhausted | 360 | 0 |
| Objective evaluations in line searches | 8360 | 784 |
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

The rows stop at a pivot of `1e-6` because that is where the representation runs out, not the factorization. `mantra_model::cholesky` tests a pivot against its own diagonal entry (issue #278; it used to refuse any pivot at or below an absolute `1e-14`, which was one decade below the last row) and accepts this Omega down to a pivot of `1e-8`. But a plan holds Omega as a matrix, and the factor recovered from `L L^T` has lost its smallest pivot to `eps` over that pivot's share of its diagonal entry. `validation/positive_definiteness/README.md` tabulates that loss for this factor: by a pivot of `1e-8` it is larger than the step of `1e-4` in the log-pivot that the differences here take, so their two points can no longer be told apart. Nothing above depends on that pivot to more than its square.

## Still in the eta basis

One thing, named here so that it is not assumed accurate near a singular covariance: the engine's directional mode sensitivity in the variant that takes a caller's own factor of `H`. The eta-basis form of the joint blocks at a carried eta (`subject_joint_blocks_at` and its first-order sibling) was removed once nothing read it. `mantra-geometry`'s Laplace-adequacy probe and the directional mode sensitivity without a caller's factor read the posterior `H^-1 = L W^-1 L^T` from the whitened factor like everything else (`mantra_engine::eta_posterior_covariance`). That was for one factor and not a repair: a solve through a factor of `H` was not measurably worse where it was checked against a finite difference of the mode (`the_eta_posterior_holds_as_omega_goes_singular_off_the_axes` in `crates/mantra-engine/src/lib.rs` holds the formula and records the comparison).

## Also gated in the crates

- `crates/mantra-fit/src/tests/omega_conditioning.rs`: the gradient, the Hessian action and the adaptive Gauss-Hermite gradient (both grid factors) on the in-crate two-effect fixture, through the fitters' own chart.
- `crates/mantra-information/src/occasion_population_closure.rs`, `objective_and_gradient_agree_as_a_prior_covariance_goes_singular`: every mode search converged and the gradient a difference of the objective, for Omega's and for Pi's last pivot.
- `crates/mantra-engine/src/lib.rs`, `a_step_the_objective_cannot_judge_is_taken_and_one_it_can_is_not`: both searches on an objective that reads `1e-13` high everywhere but at the start, the shortened step that is still refused, and the rise of `1e-9` that is still believed.
- `crates/mantra-engine/src/prior_whitening.rs`: the basis maps against the dense block-diagonal factor, and the whitened carrier against the latent-basis objective through `Sigma^-1`.
- `crates/mantra-information/src/whitened_eta.rs`: a jet contracted with `L` equals the jet seeded in the whitened coordinates, under the dense, Hessian and Gradient gradings.
- `crates/mantra-information/src/agq_closure.rs`, `node_map_differentials_match_finite_differences_for_both_factors`: both grid factors' first and second differentials in the eta basis and in another.
- `crates/mantra-information/src/lib.rs`, `whitened_joint_blocks_at_a_carried_eta_are_the_eta_basis_blocks_and_hold_near_a_singular_omega`: the joint blocks the simultaneous step is built from, against the eta-basis ones where Omega is well conditioned and against a difference of the conditional objective as its last pivot goes to `1e-6`.
- `crates/mantra-fit/src/joint_simultaneous.rs`: the merit's gradient and the model's blocks against finite differences in the basis they are held in, the secant update's skip test, and the step cap as a length in eta.
- `crates/mantra-fit/tests/population_mixture_recovery.rs` (heavy): the fits that could not converge.
