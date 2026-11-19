# Posterior predictive checks (issue #304)

`mantra simulate --posterior-sample` (`docs/posterior-sampling.md`, "Posterior predictive
simulation") simulates a model at the retained draws of a posterior sample: one replicate per draw
a declared thinning rule selects, of new subjects (each draw's Omega gives their effects) or of the
sampled subjects at their drawn effects. `mantra vpc` reads the result as a posterior predictive
check. This layer runs the whole path through the CLI on a nonlinear population, holds every number
in it to an independent NumPy oracle, and shows that the check flags a posterior that does not
describe the data.

`validation/scripts/posterior_predictive_evidence.py`:

1. Simulates the VPC layer's design (`validation/vpc`: 45 subjects, 50, 100 or 200 mg orally,
   eleven samples each) once from the basic study's truth model. No value is censored: the samplers
   refuse a censored record.
2. Samples the posterior of the basic study's initial model (one-compartment oral, a dense Omega
   over CL, V and Ka, a combined residual error) with `mantra fit --optimizer metropolis-gibbs
   --population-objective bayesian-joint-continuous`, under a weakly informative prior, keeping
   every subject's effects (`retain_latent`). It samples it again under the **control**'s prior,
   which holds Ka near 0.3 /h, a quarter of the value the data were simulated at. The control runs
   longer, because with Ka held CL and V trade off and mix slowly. Both samples must be qualified,
   so a check that flags the control is not reading an unconverged sample.
3. Simulates 200 replicates from each sample (`--posterior-thin`): new subjects and the sampled
   subjects from the first, new subjects from the control.
4. Runs `mantra vpc` on each (the VPC layer's ordinary check: bins at each sampling time, the 5th,
   50th and 95th percentiles, 90% intervals over replicates) and draws it with `mantra plot vpc`.

<!-- summary:start -->
45 subjects, 495 observations (50, 100 or 200 mg orally, eleven samples each), simulated once from `validation/basic/fixtures/simple_truth.model.json` (CL 4, V 20, Ka 1.2; seed 2304) with no limit of quantification. Each posterior is sampled by `metropolis-gibbs`, 4 chains, seed 304; posterior mean ± sd of the natural values:

| prior | warm-up + kept per chain | CL | V | Ka | largest R-hat | qualified |
|---|---:|---:|---:|---:|---:|---|
| weakly informative (`fixtures/prior.json`) | 1000 + 2000 | 3.97 ± 0.13 | 20.5 ± 0.59 | 1.18 ± 0.05 | 1.0041 | yes |
| Ka lognormal at 0.3 /h, log-sd 0.05 (`fixtures/prior_conflict.json`) | 2000 + 6000 | 3.98 ± 0.56 | 22.9 ± 2.7 | 0.329 ± 0.017 | 1.0080 | yes |
<!-- summary:end -->

## The checks

A check passes where at most a quarter of the observed percentiles fall outside their simulated 90%
intervals, the rule `validation/vpc` holds a true model to; the control must have more than a
quarter outside. The renderer fails otherwise.

<!-- checks:start -->
| check | simulation | replicates (draws) | observed percentiles outside the 90% interval | of which 5th / 50th / 95th | VPC statistics compared | differing from the oracle | simulation bundle |
|---|---|---:|---:|---:|---:|---:|---|
| `new_subjects` | new subjects at each selected draw | 200 (one in 40) | 0 of 33 | 0 / 0 / 0 | 231 | 0 | success |
| `sampled_subjects` | the sampled subjects at their drawn effects (in-sample) | 200 (one in 40) | 0 of 33 | 0 / 0 / 0 | 231 | 0 | success |
| `conflict_control` | control: new subjects under a prior in conflict with the data on Ka | 200 (one in 120) | 21 of 33 | 9 / 9 / 3 | 231 | 0 | success |

The sampled-subjects check's 90% intervals are 0.43 times as wide as the new-subject check's (the median over every bin and percentile; 0.25 to 0.95).
<!-- checks:end -->

The sampled-subjects check is in-sample: each replicate simulates the subjects whose data the
posterior was sampled from, at the effects those data gave them. It tests that the effects are
carried through, and is not evidence that the model predicts a new subject. Its replicates share
each subject's effects up to their posterior spread, so its intervals are narrower (the ratio is
rendered under the table).

Coverage by time bin:

<!-- bins:start -->
**New subjects** (`new_subjects`), observed percentile in its simulated 90% interval, mg/L

| time (h) | records | 5th | 50th | 95th |
|---:|---:|---|---|---|
| 0.25 | 45 | 0.416 in [0.357, 0.542] | 1.16 in [1.01, 1.41] | 3.33 in [2.65, 4.02] |
| 0.5 | 45 | 0.728 in [0.626, 0.923] | 2.02 in [1.7, 2.35] | 5.43 in [4.41, 6.4] |
| 1 | 45 | 1.17 in [1.02, 1.37] | 3.22 in [2.57, 3.38] | 7.13 in [6.3, 8.62] |
| 1.5 | 45 | 1.34 in [1.17, 1.52] | 3.42 in [2.96, 3.67] | 7.82 in [6.91, 9.09] |
| 2 | 45 | 1.44 in [1.24, 1.56] | 3.36 in [2.96, 3.65] | 7.71 in [6.99, 8.69] |
| 3 | 45 | 1.39 in [1.17, 1.43] | 2.94 in [2.7, 3.29] | 7.06 in [6.19, 7.76] |
| 4 | 45 | 1.14 in [0.972, 1.23] | 2.39 in [2.32, 2.82] | 5.8 in [5.31, 6.78] |
| 6 | 45 | 0.742 in [0.582, 0.851] | 1.7 in [1.55, 2.03] | 4.42 in [3.81, 4.94] |
| 8 | 45 | 0.536 in [0.327, 0.559] | 1.09 in [1.03, 1.4] | 3.1 in [2.66, 3.66] |
| 12 | 45 | 0.228 in [0.089, 0.237] | 0.505 in [0.43, 0.67] | 1.6 in [1.31, 2.2] |
| 24 | 45 | -0.0179 in [-0.0281, 0.00636] | 0.0558 in [0.0383, 0.0854] | 0.263 in [0.193, 0.473] |

**Control** (`conflict_control`), observed percentile in its simulated 90% interval, mg/L

| time (h) | records | 5th | 50th | 95th |
|---:|---:|---|---|---|
| 0.25 | 45 | **0.416 outside [0.00231, 0.0773]** | **1.16 outside [0.201, 0.514]** | 3.33 in [1.5, 4.81] |
| 0.5 | 45 | **0.728 outside [0.0234, 0.157]** | **2.02 outside [0.388, 0.944]** | 5.43 in [2.69, 6.62] |
| 1 | 45 | **1.17 outside [0.0485, 0.296]** | **3.22 outside [0.687, 1.58]** | 7.13 in [4, 7.76] |
| 1.5 | 45 | **1.34 outside [0.0755, 0.419]** | **3.42 outside [0.932, 1.86]** | 7.82 in [4.59, 8.19] |
| 2 | 45 | **1.44 outside [0.0769, 0.503]** | **3.36 outside [1.12, 2]** | 7.71 in [4.84, 7.82] |
| 3 | 45 | **1.39 outside [0.13, 0.659]** | **2.94 outside [1.27, 2.2]** | **7.06 outside [5.02, 6.9]** |
| 4 | 45 | **1.14 outside [0.154, 0.761]** | **2.39 outside [1.27, 2.22]** | 5.8 in [4.58, 6.08] |
| 6 | 45 | **0.742 outside [0.192, 0.73]** | 1.7 in [1.19, 1.96] | 4.42 in [3.56, 5.03] |
| 8 | 45 | 0.536 in [0.202, 0.586] | 1.09 in [0.948, 1.65] | 3.1 in [2.75, 4.26] |
| 12 | 45 | 0.228 in [0.123, 0.329] | **0.505 outside [0.563, 1.01]** | **1.6 outside [1.71, 3.13]** |
| 24 | 45 | **-0.0179 outside [-0.0149, 0.0321]** | **0.0558 outside [0.084, 0.299]** | **0.263 outside [0.406, 1.55]** |
<!-- bins:end -->

## Against the oracle

The oracle shares no code with the samplers, the simulator or the check. It reads the draws file
only after its SHA-256 matches the one the stage result records, and recomputes:

- **Selection.** That each replicate is the draw `--posterior-thin` selects (every `K`-th retained
  draw of each chain, chains in order). Also that its natural values are the draw's chart coordinates
  mapped by hand: `exp` of the logged parameters, and Omega as `L L'` from its row-major
  log-Cholesky coordinates. Bound: `1e-12` relative.
- **Predictions.** Every simulated prediction, from the one-compartment oral closed form at the
  replicate's CL, V and Ka and the record's effects. Bound: `1e-9` relative.
- **Effects.**
  - A sampled subject's effects must be the draw's, to the bit.
  - New subjects' effects `eta` must follow each draw's own Omega. Under it, `eta' Omega^-1 eta` is
    chi-square with three degrees of freedom, so its mean over every replicate and subject is 3 with
    standard error `sqrt(6/n)`. Bound: 4 standard errors.
  - The same statistic is also computed under the package's Omega, to show that the statistic can
    tell the two apart. The two are close in the first check and far apart in the control.
- **Residuals.** Each residual standardized by its replicate's own combined error,
  `sqrt(sigma_add^2 + (sigma_prop * prediction)^2)`. Its mean square is 1 with standard error
  `sqrt(2/n)`. Bound: 4 standard errors.
- **VPC statistics.** Every one, by the VPC layer's oracle (`vpc_evidence.oracle`, its own type 7
  quantile and binning). Bound: `1e-9` relative.

<!-- oracle:start -->
| check | replicates are the selected draws | largest natural-value gap | largest prediction gap | records | subjects' effects | residual mean square |
|---|---|---:|---:|---:|---|---:|
| `new_subjects` | yes | 2.0e-16 | 1.3e-15 | 99000 | 3.0082 (z +0.32); the package's Omega instead: z +1.6 | 0.9906 (z -2.09) |
| `sampled_subjects` | yes | 2.0e-16 | 1.3e-15 | 99000 | 0 of 9000 differ from the draw's | 1.0029 (z +0.65) |
| `conflict_control` | yes | 2.1e-16 | 1.7e-12 | 99000 | 2.9680 (z -1.24); the package's Omega instead: z +809.3 | 1.0024 (z +0.53) |
<!-- oracle:end -->

## Figures

Each figure is `mantra plot vpc` of the check's summary (`reports/summaries/`). It shows the
observed 5th, 50th and 95th percentiles over each simulated percentile's 90% interval and median.

<!-- figures:start -->
**New subjects**

![New subjects](assets/new_subjects.png)

**Sampled subjects (in-sample)**

![Sampled subjects (in-sample)](assets/sampled_subjects.png)

**Control: a prior in conflict with the data on Ka**

![Control: a prior in conflict with the data on Ka](assets/conflict_control.png)
<!-- figures:end -->

## Reproducing

```sh
just posterior-predictive     # about a minute; part of `just validation`
```

<!-- evidence-tier: full -->
