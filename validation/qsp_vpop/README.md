# Virtual populations and protocol-output sensitivity against a closed form (issue #329)

`validation/scripts/qsp_vpop.py` (`just on-demand qsp-vpop`) runs slice 4 of #329
([`docs/qsp-vpop.md`](../../docs/qsp-vpop.md)) on the closed binding `L + R <-> C`
(`fixtures/reactions/binding.model.json`). Its complex concentration has a closed form from any
start, which the script evaluates in NumPy. No reference value reads MANTRA's code or output.

The protocol has two experiments. `equilibrium` starts at its Newton root, with no intervention.
`dosed` starts at the same root and gets a ligand dose at 0.5 h. The cases:

- **cohort** (`mantra qsp cohort`): 500 candidates, log-uniform over KON and KOFF. An affinity
  constraint applies, `KOFF / KON <= 2`, with two plausibility rules: an equilibrium complex of at
  least 1.8 nmol/L, and a dosed peak of at most 2.4 nmol/L over the declared times. The script
  recomputes every candidate's status from its point by the closed form, and checks every accepted
  output against it. The figure draws both rules' boundaries from the closed form.
- **virtual populations** (`mantra qsp vpop`): the targets come from a "true" population,
  log-normal KON and KOFF under the cohort's rules, with 200 000 draws. Their standard errors stand
  for a clinical cohort of 120. Two weightings are run:
  - `equilibrium_only` calibrates on the equilibrium complex's mean, its quartiles and a band
    fraction;
  - `with_early_response` adds the dosed response at 0.75 h.

  Both hold out the response at 3 h. The study states one expectation before the run (perturbation
  validation): calibrating on the early response brings the held-out late response closer.

  Each weighting is checked three ways:
  - its weights and objective against an independent solve of the primal, by L-BFGS-B over the
    weights' softmax;
  - its weighted targets against the weights times the closed form;
  - its ESS against its weights.

  Two further cases: a target at the reachable range's 99th percentile, with a small error and a
  small `lambda`, is the concentrated case, and must be named `degenerate` under an ESS floor of
  25. A target above the range must be refused.
- **a held-out intervention** (`mantra qsp simulate --vpop`): the second weighting under a protocol
  with a larger dose. The weighted mean and quantiles of each VP's paired response (dosed minus
  equilibrium) are recomputed from the closed form under the same weights. The equilibrium complex
  depends on KD alone, so VPs with the same equilibrium answer the dose at the speed their KON
  sets. The figure draws this, and the report counts neighbouring pairs within 0.5 % at baseline.
- **sensitivity** (`mantra qsp sensitivity`): the dosed response at 1.5 h over log KON, log KOFF and
  log V, by three designs: Morris trajectories (4 levels, jump 2), radial Morris, and
  Saltelli-Sobol. Each point is recomputed by the closed form at its natural values. Morris's mu,
  mu* and sigma, and the Sobol' first-order and total indices, are recomputed from the point table
  by the study's own estimators.
- **threads**: the cohort's ledger is compared at 1, 2 and 8 threads; the VPop simulation and the
  Morris points at 1 and 8.

The tolerances are stated in the script before the first run (`TOLERANCES`). The
`crates/mantra-explore/tests/morris.rs` tests hold Morris to functions with known effects. The
Sobol' oracle of `validation/explore/` is unchanged.

**Changed after the first runs.** These changes are recorded here and in the script's comments:

- **The reference solver.** On the concentrated case, L-BFGS-B alone stopped short of the minimum,
  1e-6 above MANTRA's objective, so its weights differed by 1e-4. It is now polished: Powell's
  hybrid method solves the primal's stationarity condition, `w = softmax(-A'(rho/se)/lambda)` with
  `rho` the normalized residuals.
- **The optimality row.** The spread of the primal's gradient at MANTRA's weights, over the spread
  MANTRA's declared stop test allows (a KKT residual of `1e-10` standard errors). This row is new.
- **The weighting problem.** Each target's per-VP terms are now built from the ledger's outputs,
  the problem MANTRA solved. Built from the closed form, a mean target's terms differ by the
  solve's ~1e-10, which, divided by `se^2`, exceeds that stop test. The outputs are held to the
  closed form on their own (`cohort: outputs`), and the weighted targets to both.

**The expectation that was not met.** The study stated one expectation before the run: calibrating
on the early dosed response would bring the held-out late response closer than the equilibrium
alone. It was recorded separately from the checks of MANTRA, and it was **not met**. Both
weightings bring the late response closer than uniform weights do, but adding the early response
moved it further from its target. The weights match the declared marginal targets. Nothing makes
them reproduce the true population's joint law of KON and KOFF, on which the late response
depends. Which feature of that law the added target moved has not been examined. This is the limit
a held-out target is there to show. It is not a defect of the solve, which meets its targets.

<!-- generated:qsp-vpop:begin -->
Recorded at a working tree based at `30f809e768` with uncommitted changes to the code, MANTRA under `--generic-ode-rtol 1e-11 --generic-ode-atol 1e-14`. The cohort: accepted 185, implausible 231, impossible_bounds 84. The true population kept 138306 of 200000 draws; the targets' standard errors stand for a clinical cohort of 120.

| case | quantity | largest deviation or outcome | tolerance | holds |
|---|---|---:|---:|---|
| cohort | statuses recomputed from the points | 0 differ | none | yes |
| cohort | accepted outputs | 8.4e-11 | 1e-07 | yes |
| cohort | ledger at 1, 2 and 8 threads | identical | identical | yes |
| vpop equilibrium_only | weights | 8.6e-08 | 1e-06 | yes |
| vpop equilibrium_only | optimality | 1.8e-04 | 1e+00 | yes |
| vpop equilibrium_only | objective | 5.5e-15 | 1e-09 | yes |
| vpop equilibrium_only | summaries | 3.0e-11 | 1e-07 | yes |
| vpop equilibrium_only | status | weighted | weighted | yes |
| vpop with_early_response | weights | 9.2e-14 | 1e-06 | yes |
| vpop with_early_response | optimality | 6.6e-04 | 1e+00 | yes |
| vpop with_early_response | objective | 2.0e-14 | 1e-09 | yes |
| vpop with_early_response | summaries | 3.0e-11 | 1e-07 | yes |
| vpop with_early_response | status | weighted | weighted | yes |
| vpop concentrated | weights | 2.6e-11 | 1e-06 | yes |
| vpop concentrated | optimality | 2.7e-01 | 1e+00 | yes |
| vpop concentrated | objective | 8.5e-12 | 1e-09 | yes |
| vpop concentrated | summaries | 4.3e-16 | 1e-07 | yes |
| vpop concentrated | status | degenerate | degenerate | yes |
| zero coverage | target 2.306 above the reachable 2.296 | refused | refused | yes |
| simulate --vpop | VP outputs | 7.9e-11 | 1e-07 | yes |
| simulate --vpop | weighted contrast mean and quantiles | 6.4e-10 | 1e-07 | yes |
| simulate --vpop | 1 and 8 threads | identical | identical | yes |
| morris_trajectory | point values | 1.8e-10 | 1e-07 | yes |
| morris_trajectory | statistics from the points | 2.6e-10 | 1e-06 | yes |
| morris_trajectory | points at 1 and 8 threads | identical | identical | yes |
| morris_radial | point values | 1.5e-10 | 1e-07 | yes |
| morris_radial | statistics from the points | 3.0e-10 | 1e-06 | yes |
| saltelli_sobol | point values | 1.7e-10 | 1e-07 | yes |
| saltelli_sobol | statistics from the points | 1.7e-11 | 1e-06 | yes |

Perturbation validation (stated before the run, not a check of MANTRA): calibrating on the early dosed response brings the held-out late response closer than the equilibrium alone: **not met**. The held-out late response (3 h after the dose), as (value - target) / standard error:

| weighting | uniform weights | VPop |
|---|---:|---:|
| equilibrium_only | -3.19 | -1.53 |
| with_early_response | -3.19 | -2.11 |

![The cohort](assets/cohort.svg)

![The weightings](assets/vpop.svg)

The paired response to 6 nmol (dosed minus equilibrium, the same VP), under the `with_early_response` weights (quantiles at 0.05, 0.25, 0.5, 0.75, 0.95):

| time (h) | uniform mean | weighted mean | weighted quantiles |
|---:|---:|---:|---|
| 0.75 | 0.1570 | 0.1346 | 0.0270 / 0.0523 / 0.1278 / 0.2012 / 0.2958 |
| 1.5 | 0.2232 | 0.2047 | 0.0890 / 0.1399 / 0.1941 / 0.2706 / 0.3379 |
| 3 | 0.2506 | 0.2376 | 0.1425 / 0.1822 / 0.2261 / 0.2940 / 0.3476 |
| 6 | 0.2625 | 0.2524 | 0.1477 / 0.1977 / 0.2491 / 0.3071 / 0.3575 |

![Baseline-equivalent VPs answer the dose differently](assets/response.svg)

| scheme | axis | mu | mu* | sigma | effects |
|---|---|---:|---:|---:|---:|
| trajectory | log_KON | +0.6174 | 0.6174 | 0.2665 | 24 |
| trajectory | log_KOFF | -0.5255 | 0.5255 | 0.2157 | 24 |
| trajectory | log_V | -0.1346 | 0.1346 | 0.0568 | 24 |
| radial | log_KON | +0.5296 | 0.5296 | 0.2289 | 24 |
| radial | log_KOFF | -0.4415 | 0.4415 | 0.2130 | 24 |
| radial | log_V | -0.1119 | 0.1119 | 0.0503 | 24 |

| axis | first order | total |
|---|---:|---:|
| log_KON | 0.547 | 0.590 |
| log_KOFF | 0.375 | 0.430 |
| log_V | 0.025 | 0.029 |

![Morris: MANTRA against the study's estimator](assets/morris.svg)
<!-- generated:qsp-vpop:end -->
