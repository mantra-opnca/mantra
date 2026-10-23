# Design information against PopED and PFIM (issue #49)

On demand (`just design-comparison`, about 15 minutes; needs R with PopED 0.7.0 and PFIM 8.0.1). The
report is stamped with the revision it ran at.

mantra's first-order Fisher-Rao information (`first_order_fisher_rao`, `full` and `block_diagonal`) is
the information of the Gaussian law the FO linearization gives the observations,
`N(f(theta, 0), J Omega J^T + R)`. PopED and PFIM compute their population FIMs on the same
linearization. This study holds the three to the same numbers and says, where they differ, where.

**How the tools are reached.** `validation/scripts/design_comparison_evidence.py` writes a translation
of the mantra model package and design (`translations/`), checking every construct and refusing what it
cannot carry. `adapters/poped_adapter.R` and `adapters/pfim_adapter.R` read only that translation.
Each certificate (`certificates/*.certificate.json`, `mantra.design-comparison-certificate/v1alpha1`,
schema-checked) records:

* the constructs and how each was received (supported, transformed, rejected);
* the model's semantic hash and the SHA-256 of the translation and adapter;
* the tool, R version, invocation and every setting that shapes a number;
* the point in both parameterizations, with the exact Jacobian `d tool / d mantra` between them;
* which information each side computes;
* the stages, in order: the FIM at a fixed design, the criterion, its gradient in the sampling times
  (PopED's `gradofv_xt`; PFIM exposes none), and the optimized designs.

**The parameterizations.** mantra's coordinates are logs of the fixed effects and residual SDs and the
log-Cholesky coordinates of Omega. PopED's are the natural fixed effects, the IIV variances
(covariances `D[i,j]`) and the residual variances. PFIM's are the natural fixed effects, the IIV
variances and the residual SDs. mantra's information `G` is carried over as `J^-T G J^-1`. The
D-criterion therefore differs by the constant `2 ln |det J|`, and its gradient in time does not differ.

**What corresponds.**

* PopED's full FIM (`iFIMCalculationType = 0`) is mantra's `full`.
* PopED's reduced FIM (`= 1`) and PFIM's population FIM are mantra's `block_diagonal`. That variant
  zeroes the fixed-variance cross block and drops `dV/dtheta` from the fixed-effect block.

**The cases.**

* `combined_diagonal`: variance-additive combined error, Omega declared block-diagonal by effect.
* `additive_diagonal`: additive error, the same Omega.
* `combined_correlated`: combined error with a CL-V covariance, every covariance estimated.
  - PopED takes it with `covd`.
  - PFIM 8.0.1 declares no IIV covariance for this model, so the case is refused for it rather than
    approximated.

**Agreement.** A finite-difference tool's numbers carry its own error, so a stage agrees when the
difference is within twice the tool's own estimate of that error. That estimate is the same quantity
with every finite-difference step ten times larger, and the tolerance never falls below the floors
`1e-7` (FIM, scaled by `sqrt(F_ii F_jj)`; criterion) and `1e-6` (gradient, relative). An optimum agrees
when mantra's optimum is at least as good as the tool's design on mantra's criterion and the tool's
design is within `1e-4` D-efficiency of it. mantra also scores each tool's design itself: the value
mantra assigns the tool's design shows whether a difference of optima is in the information or in the
search.

<!-- stages:start -->
| case | tool FIM | mantra | FIM: max scaled difference | ln det: difference | time gradient: relative difference | FIM: largest at |
|---|---|---|---|---|---|---|
| `combined_diagonal` | PopED iFIMCalculationType = 0 (full FIM) | `full` | 3.1e-5 (tol. 6.1e-5) yes | 9.4e-6 (tol. 1.9e-5) yes | 1.3e0 (tol. 2.7e0) yes; at steps x10: 7.8e-4 | (V, d_KA) |
| `combined_diagonal` | PopED iFIMCalculationType = 1 (reduced FIM) | `block_diagonal` | 3.2e-10 (tol. 1.0e-7) yes | 2.1e-10 (tol. 1.0e-7) yes | 8.9e-5 (tol. 2.6e-4) yes; at steps x10: 8.4e-5 | (sig_add, sig_add) |
| `combined_diagonal` | PFIM fimType = population | `block_diagonal` | 3.3e-11 (tol. 1.0e-7) yes | 9.1e-11 (tol. 1.0e-7) yes | not exposed | (ω²_V, ω²_V) |
| `additive_diagonal` | PopED iFIMCalculationType = 0 (full FIM) | `full` | 1.0e-4 (tol. 2.1e-4) yes | 1.3e-5 (tol. 2.7e-5) yes | 3.2e0 (tol. 6.4e0) yes; at steps x10: 3.5e-3 | (d_V, V) |
| `additive_diagonal` | PopED iFIMCalculationType = 1 (reduced FIM) | `block_diagonal` | 1.7e-10 (tol. 1.0e-7) yes | 3.8e-10 (tol. 1.0e-7) yes | 1.2e-4 (tol. 7.0e-4) yes; at steps x10: 3.6e-4 | (d_V, d_V) |
| `additive_diagonal` | PFIM fimType = population | `block_diagonal` | 5.2e-11 (tol. 1.0e-7) yes | 9.3e-11 (tol. 1.0e-7) yes | not exposed | (ω²_V, ω²_V) |
| `combined_correlated` | PopED iFIMCalculationType = 0 (full FIM) | `full` | 4.1e-5 (tol. 8.2e-5) yes | 1.0e-5 (tol. 2.0e-5) yes | 2.6e-1 (tol. 5.2e-1) yes; at steps x10: 2.0e-4 | (V, D[2,1]) |
| `combined_correlated` | PopED iFIMCalculationType = 1 (reduced FIM) | `block_diagonal` | 2.2e-10 (tol. 1.0e-7) yes | 3.0e-11 (tol. 1.0e-7) yes | 7.1e-5 (tol. 1.9e-4) yes; at steps x10: 3.7e-5 | (sig_add, sig_add) |
| `combined_correlated.pfim` |  | refused: PFIM declares no IIV covariance for this model; the case is not approximated |  |  |  |  |
<!-- stages:end -->

![optima](assets/optima.png)

Every FIM and criterion stage agrees. PopED's reduced FIM and PFIM's population FIM equal mantra's
block-diagonal information to about `1e-10` of each entry's scale. PopED's full FIM equals mantra's
full information to `3e-5` to `1e-4`, which is PopED's own finite-difference error (next section).

The time gradient of the full-FIM criterion is a finite difference of a finite-difference FIM at
PopED's default steps. Its own error estimate is of order one, so its "agreement" says only that it is
noise. At steps ten times larger it comes within `2e-4` to `3.5e-3` of mantra's exact gradient. The
reduced FIM's gradient agrees at the default steps.

## Where PopED's full FIM differs

The full FIM needs the second derivative of the model in a parameter and a random effect. PopED takes
it by nested central differences. Its step `hlf` sets the difference from mantra's exact value, and no
other step does (`hm1`, `hm2`, `hlg` and `hle` were each varied with no effect). Below `1e-4` the
difference grows as rounding over the step's square: it is PopED's finite-difference error. That error
carries into PopED's gradient in time, a finite difference of it:

<!-- hlf:start -->
| case | PopED `hlf` | full FIM: max scaled difference from mantra |
|---|---:|---:|
| `combined_diagonal` | 0.001 | 3.8e-7 |
| `combined_diagonal` | 0.0001 | 4.7e-7 |
| `combined_diagonal` | 1e-05 (default) | 3.1e-5 |
| `combined_diagonal` | 1e-06 | 7.1e-3 |
| `combined_diagonal` | 1e-07 | 6.4e-1 |
| `additive_diagonal` | 0.001 | 5.6e-7 |
| `additive_diagonal` | 0.0001 | 1.4e-6 |
| `additive_diagonal` | 1e-05 (default) | 1.0e-4 |
| `additive_diagonal` | 1e-06 | 1.9e-2 |
| `additive_diagonal` | 1e-07 | 7.8e-1 |
| `combined_correlated` | 0.001 | 4.7e-7 |
| `combined_correlated` | 0.0001 | 4.7e-7 |
| `combined_correlated` | 1e-05 (default) | 4.1e-5 |
| `combined_correlated` | 1e-06 | 7.1e-3 |
| `combined_correlated` | 1e-07 | 6.0e-1 |
<!-- hlf:end -->

## Optima

mantra's optimum is at least as good as every tool design on mantra's criterion, and mantra's value of
each tool design equals the tool's own value (to PopED's finite-difference error for its full FIM).
Where an optimum disagrees, the information agrees there, so the difference is the tool's search:

* PopED's `poped_optim` reaches mantra's optimum for both FIMs in every case.
* PFIM's `SimplexAlgorithm` stops short twice: at D-efficiency 0.998 on the combined-error case, where
  PFIM's PSO reaches mantra's optimum, and at 0.998 on the additive case.
* On the additive case both PFIM optimizers settle in the same local optimum, which places two samples
  together near 9.7 h. The block-diagonal D-optimum (mantra's and PopED's) instead places two samples
  together at 2.68 h. On mantra's open design space that is a supremum: the two samples approach each
  other and their spacing is reported active. It is not pressing, because the criterion is flat in
  the separation of two coincident samples.

<!-- optima:start -->
| case | tool, mantra variant | tool optimizer | tool's optimum (h) | mantra's optimum (h) | tool design's D-efficiency | mantra vs tool value of the tool's design | agrees |
|---|---|---|---|---|---:|---:|---|
| `combined_diagonal` | PopED `full` | poped_optim | 0.277, 2.217, 7.112, 20.192 | 0.278, 2.219, 7.114, 20.193 | 0.999999 | 2.7e-5 | yes |
| `combined_diagonal` | PopED `block_diagonal` | poped_optim | 0.355, 2.571, 12.540, 22.186 | 0.355, 2.571, 12.541, 22.190 | 1.000000 | 9.1e-12 | yes |
| `combined_diagonal` | PFIM `block_diagonal` | SimplexAlgorithm | 0.315, 2.932, 8.378, 19.960 | 0.355, 2.571, 12.541, 22.190 | 0.998151 | 1.1e-11 | **no** |
| `combined_diagonal` | PFIM `block_diagonal` | PSOAlgorithm | 0.355, 2.571, 12.540, 22.190 | 0.355, 2.571, 12.541, 22.190 | 1.000000 | 6.0e-11 | yes |
| `additive_diagonal` | PopED `full` | poped_optim | 0.454, 2.019, 4.142, 10.365 | 0.453, 2.023, 4.162, 10.370 | 0.999997 | 7.6e-6 | yes |
| `additive_diagonal` | PopED `block_diagonal` | poped_optim | 0.584, 2.682, 2.682, 8.944 | 0.584, 2.682, 2.682, 8.944 | 1.000000 | 9.7e-11 | yes |
| `additive_diagonal` | PFIM `block_diagonal` | SimplexAlgorithm | 0.580, 2.748, 9.716, 9.717 | 0.584, 2.682, 2.682, 8.944 | 0.997720 | 1.2e-10 | **no** |
| `additive_diagonal` | PFIM `block_diagonal` | PSOAlgorithm | 0.580, 2.748, 9.716, 9.717 | 0.584, 2.682, 2.682, 8.944 | 0.997720 | 1.8e-10 | **no** |
| `combined_correlated` | PopED `full` | poped_optim | 0.224, 2.756, 7.390, 17.095 | 0.224, 2.756, 7.391, 17.094 | 1.000000 | 4.4e-6 | yes |
| `combined_correlated` | PopED `block_diagonal` | poped_optim | 0.236, 3.118, 7.931, 17.018 | 0.236, 3.118, 7.931, 17.018 | 1.000000 | 4.9e-10 | yes |
<!-- optima:end -->

## Reproduce

```sh
just on-demand design-comparison   # on a clean tree: run, stamp, then commit the reports
python3 validation/scripts/render_design_comparison.py . --check
```
