# NPAG: nonparametric maximum likelihood (issue #304)

`mantra fit --optimizer npag --population-objective discrete-mixing-continuous --support-request`
(`docs/nonparametric.md`) estimates a discrete mixing distribution of the random effects: support
points in a declared box and their weights. It uses Burke's primal-dual interior point on each grid
and Yamada et al.'s adaptive grid, with the shared parameters moved by an exact EM step at fixed
support. This layer runs the stage through the CLI on data NumPy generates from discrete laws, and
holds it to an oracle that shares no code with MANTRA.

`validation/scripts/nonparametric_evidence.py` generates three things:

1. **The fixed grid and its certificate, in one effect.** The calibration study's IV bolus with only
   `ETA_CL`, the residual scale held at the truth.
   - NumPy recomputes every subject's likelihood at MANTRA's support from the closed form, and the
     log-likelihood from it.
   - It solves the nonparametric maximum on a fine grid of the box by multiplicative EM (Schumitzky
     1991), an algorithm independent of the interior point.
   - It evaluates the directional derivative `D(eta) = sum_i p(y_i | eta) / (Psi p)_i - N` of
     MANTRA's solution at every fine-grid point. That is a brute-force check, off the support, of
     what MANTRA's certificate states only on it.
2. **Recovery, in two effects, with the residual scale shared.** Five datasets from two atoms in
   (`ETA_CL`, `ETA_V`), the residual scale starting 50% above the truth. For each:
   - the mass within a radius of each atom, and where it is centred;
   - the residual scale the EM rounds reach;
   - the support's size against `N`;
   - the stops;
   - the log-likelihood against the oracle's at the same support and residual scale.
3. **The bootstrap.** `fixed_support` replicates of the first layer: the spread of the
   log-likelihood and of the support's mean, failed replicates counted.

Weights are compared through the objective and the densities, never point by point: where columns
of `Psi` are nearly dependent (support points close together), the weights among them are not
unique.

<!-- summary:start -->
The calibration study's IV bolus (`validation/posterior_sbc/fixtures/iv_bolus.model.json`; CL 4, V 20, proportional error 0.1, 100 mg, samples at 0.5, 1, 2, 4, 8, 12 h), data generated in NumPy (seed 2304).

- **Fixed grid and certificate:** 40 subjects, `ETA_CL` from the atoms -0.6 (weight 0.3), 0 (weight 0.2), 0.5 (weight 0.5); box [-2, 2].
- **Recovery:** 5 datasets of 60 subjects, (`ETA_CL`, `ETA_V`) from (-0.5, -0.2) weight 0.333; (+0.4, +0.25) weight 0.667; `SIGMA_PROP` starting at 0.15 against the truth's 0.1.
- **Bootstrap:** 200 `fixed_support` replicates of the first layer.
<!-- summary:end -->

## The fixed grid and its certificate

The renderer fails where:
- MANTRA's log-likelihood differs from the oracle's at the same support by more than `1e-9`
  relative;
- a subject's log density differs from the oracle's by more than `1e-8`;
- the search is beaten by the fine grid by more than `1e-3`;
- `D` exceeds `1e-3` anywhere on the fine grid;
- the support has more points than subjects;
- the search did not stop by its own test.

<!-- fixed_grid:start -->
| quantity | value |
|---|---:|
| log-likelihood, MANTRA | 53.87697572 |
| log-likelihood, the oracle at MANTRA's support | 53.87697572 |
| largest subject log-density gap | 8.0e-15 |
| log-likelihood, NumPy NPML on 4001 fine-grid points | 53.87691425 |
| the NumPy NPML's own largest D (its shortfall from the fine grid's maximum is at most this) | 1.36e-07 after 200000 EM iterations |
| MANTRA less the fine grid | +6.15e-05 |
| largest D of MANTRA's solution over the fine grid | 6.74e-04 at +0.504 |
| largest D on the support (MANTRA's certificate) | 2.04e-08 |
| largest D at the off-grid probes | -0.01 (256 probes) |
| interior point: mu, complementarity, duality gap | 3.1e-09, 2.2e-12, 9.2e-15 |
| support points (subjects) | 9 (40) |
| fine-grid support points with weight above 1e-6 | 9 |
| stops | grid `converged_grid`, shared `held`, 31 cycles |

MANTRA's support, `ETA_CL` (weight): -0.599 (0.190), +0.002 (0.212), -0.061 (0.011), -0.600 (0.035), +0.504 (0.417), -0.061 (0.027), +0.543 (0.037), +0.504 (0.061), +0.477 (0.010).
<!-- fixed_grid:end -->

## Recovery

A support point within the stated radius of an atom counts toward it. The renderer fails where, in
any dataset:
- a stop is not the stage's own convergence;
- the mass near an atom is more than 0.15 from the atom's weight;
- that mass is centred more than 0.15 from the atom in either effect;
- `SIGMA_PROP` is more than 0.03 from the truth;
- the log-likelihood differs from the oracle's by more than `1e-9` relative;
- the support has more points than subjects;
- the stage held or moved anything but `CL` and `V` (held as the support's reference) and
  `SIGMA_PROP` (moved).

<!-- recovery:start -->
| dataset | support / N | stops | mass near (-0.5, -0.2), weight 0.333 | mass near (+0.4, +0.25), weight 0.667 | mass farther than 0.3 | SIGMA_PROP | log-likelihood gap to the oracle |
|---:|---:|---|---:|---:|---:|---:|---:|
| 0 | 10 / 60 | `converged_grid`, `settled` (7 rounds) | 0.383 (23 drawn) at (-0.51, -0.19) | 0.617 (37 drawn) at (+0.39, +0.25) | 0.000 | 0.0915 | 0e+00 |
| 1 | 12 / 60 | `converged_grid`, `settled` (7 rounds) | 0.300 (18 drawn) at (-0.51, -0.22) | 0.700 (42 drawn) at (+0.41, +0.25) | 0.000 | 0.0936 | 3e-16 |
| 2 | 8 / 60 | `converged_grid`, `settled` (7 rounds) | 0.333 (20 drawn) at (-0.49, -0.19) | 0.667 (40 drawn) at (+0.41, +0.27) | 0.000 | 0.1011 | 2e-16 |
| 3 | 15 / 60 | `converged_grid`, `settled` (8 rounds) | 0.283 (17 drawn) at (-0.49, -0.21) | 0.717 (43 drawn) at (+0.41, +0.27) | 0.000 | 0.0917 | 1e-16 |
| 4 | 8 / 60 | `converged_grid`, `settled` (6 rounds) | 0.350 (21 drawn) at (-0.47, -0.19) | 0.650 (39 drawn) at (+0.40, +0.25) | 0.000 | 0.0943 | 2e-16 |
<!-- recovery:end -->

## The bootstrap

Each replicate resamples the subjects with replacement on its own keyed stream and re-solves the
weights on the first layer's support from the cached likelihoods. Support labels are not compared
between replicates. A failed replicate would be counted and kept.

<!-- bootstrap:start -->
| quantity | value |
|---|---:|
| replicates (failed) | 200 (0) |
| support's mean of ETA_CL: full data | +0.1290 |
| support's mean: 5%, 50%, 95% of replicates | -0.0035, +0.1345, +0.2369 |
| log-likelihood: full data | 53.877 |
| log-likelihood: 5%, 50%, 95% of replicates | 19.3706, 57.0847, 85.6284 |
<!-- bootstrap:end -->

## nlmixr2 (on demand)

nlmixr2est's `npag` fits the first layer's data from the same model and start, on its own grid,
defaults and stops, with its residual update off (`residOptimize = "none"`), as the layer holds the
residual scale. Both supports are scored by the layer's NumPy oracle, so the two log-likelihoods
compare on one scale whatever each tool's constants. Only the model, the data and the start are
matched; no compatibility with nlmixr2 or Pmetrics is claimed.

<!-- external:start -->
Run at `542f5013`; R 4.6.1, rxode2 5.1.6.

| fit | support points | log-likelihood (the NumPy oracle) | stop | cost |
|---|---:|---:|---|---|
| MANTRA `npag` | 9 | 53.87697572 | `converged_grid` | 31 cycles in the last search |
| nlmixr2est 7.0.2 `npag` | 7 | 53.87717529 | converged | 26 cycles, 9.9 s |

nlmixr2's support less MANTRA's: +2.00e-04 nats. MANTRA's own bound on what any point mass could add, the largest `D` of its solution over the fine grid, is 6.74e-04; the renderer fails above it.
<!-- external:end -->

## Pmetrics (on demand)

Pmetrics's NPAG fits the first layer's data in the same box of `ETA_CL`, the proportional error
held at 0.1, on its own defaults. Pmetrics originated NPAG, and its likelihood is the method's
definition; MANTRA's departs from it (`docs/nonparametric.md`, "Not Pmetrics's likelihood").
Pmetrics's assay error is a polynomial in the observation, and its Rust backend (pharmsol) computes
it so for every nonparametric algorithm: here `sd = 0.1 y`, where MANTRA's is `sd = 0.1 f(eta)`.
Each tool therefore maximizes a different law. The NumPy oracle scores the three supports under both laws
and solves each law's NPML on the fine grid. It also computes the largest `D` of each law's
maximizer over that grid. The renderer fails where:
- Pmetrics did not converge;
- Pmetrics's own objective differs from the oracle's observation-scale log-likelihood at its support
  by more than `N x 1e-8` (pmcore computes it at its interior point's weights before normalizing
  them, and their sum is one only to its tolerance, 1e-8);
- under either law, the other tool's support, or the fine grid, exceeds the law's maximizer by more
  than that maximizer's own `D`.

Pmetrics's model is its analytical one-compartment structure with CL and V derived from `ETA_CL`.
Its output reads the literal V: in pharmsol 0.29.0 a derived value read in an analytical model's
outputs is not the derived value. Only the model, the data and the box are matched; no
compatibility with Pmetrics is claimed.

<!-- pmetrics:start -->
Run at `542f5013`; R 4.6.1, pharmsol 0.29.0, pmcore 0.28.0. Pmetrics: 8 support points, converged after 30 cycles (5.0 s), on its defaults (100 cycles at most, a Sobol' start of 100 points).

| support | log-likelihood, sd = 0.1 f(eta) (MANTRA's law) | log-likelihood, sd = 0.1 y (Pmetrics's law) |
|---|---:|---:|
| MANTRA `npag` | 53.87697572 | 38.61213397 |
| nlmixr2est `npag` | 53.87717529 | 38.59960172 |
| Pmetrics 3.2.6 NPAG | 51.5697422 | 40.58790167 |
| the fine grid's NPML (NumPy, multiplicative EM) | 53.87691425 | 40.58829127 |

Pmetrics's own objective gives 40.58790171; the oracle's observation-scale value at its support is 40.58790167, within the 40 x 1e-08 its unnormalized weights allow. On its law Pmetrics's support is +1.98 nats above MANTRA's, and on MANTRA's law MANTRA's is +2.31 above Pmetrics's: each maximizes its own law. The largest `D` over the fine grid of each law's maximizer bounds what any support could add under that law: 6.74e-04 (MANTRA's law) and 1.15e-03 (Pmetrics's law); the renderer fails where the other tool's support, or the fine grid, exceeds the maximizer by more.
<!-- pmetrics:end -->

## Figures

<!-- figures:start -->
![The fixed grid and its certificate](assets/fixed_grid.png)

![Recovery in two effects](assets/recovery.png)

![The bootstrap](assets/bootstrap.png)

![nlmixr2 and Pmetrics on the first layer's data](assets/external.png)
<!-- figures:end -->

## Reproducing

```sh
just nonparametric     # about half a minute; part of `just validation`
just on-demand nonparametric-nlmixr2     # about ten seconds; needs R with nlmixr2
just on-demand nonparametric-pmetrics    # about two minutes; needs R with Pmetrics (MANTRA_PMETRICS_LIB)
```

<!-- evidence-tier: full -->
