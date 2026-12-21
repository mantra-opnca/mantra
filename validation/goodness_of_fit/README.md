# Goodness-of-fit figures (issue #439)

`mantra plot goodness-of-fit SOURCE --against pred|ipred|cpred|epred` draws each observed record's
value against one prediction from a diagnostics report or a run bundle. It adds an identity line,
prints the prediction kind's definition with the figure, and gives one panel per endpoint, each on
its own scales. A censored record is drawn at its declared limit with its own marker; other records
that are not observed are counted by state. A discrete endpoint takes `--view calibration --bins N`:
records binned by the rank of the prediction, each bin's mean observation against its mean
prediction. The builders are in `crates/mantra-plot/src/diagnostics.rs`, and the figures are
documented in `docs/plotting.md` ("Goodness of fit").

- **PRED** is `E[Y]` of the endpoint's law at `eta = 0`.
- **IPRED** is `E[Y]` at the conditional mode.
- **CPRED** is the first-order linearization of IPRED about the conditional mode, read at
  `eta = 0`: `IPRED - J eta_hat`, the quantity CWRES is centred on. It is not NONMEM's CPRED.
- **EPRED** is the mean of a record's simulated observations over a simulation's replicates (here
  1000 replicates of the golden bundle's fitted model, seed 439), a Monte Carlo estimate of the
  marginal `E[Y]`.

This page records what the builders draw. It is not a test of the fits. Each figure's correctness is
held by tests that run on every commit:

- `cargo test -p mantra-plot --lib diagnostics` checks that each point is its record's own pair,
  that a censored record is drawn at its limit and counted when it has none, that a report written
  before CPRED existed is refused by name, the calibration bins' counts and means, EPRED's
  every-replicate rule, and the refusals.
- `crates/mantra-cli/tests/goodness_of_fit_epred.rs` holds EPRED to the closed-form marginal mean
  of the oral one-compartment fixture within its Monte Carlo bound.
- `crates/mantra-engine/tests/diagnostics_cpred.rs` checks CPRED against a central-difference
  Jacobian of the individual prediction in eta.

Colouring and faceting by arm, study or covariate is `validation/grouping/` (#441).

## How to run

`just on-demand goodness-of-fit-figures` (about a minute, on a clean committed tree). It runs
`validation/scripts/goodness_of_fit.py`, which:
- writes `reports/goodness_of_fit.json` (each figure's spec and PNG digests, its notes and the
  inputs' fingerprints) and `assets/*.png`;
- renders the block below;
- checks that a second render of every figure is byte-identical to the first.

`python3 validation/scripts/goodness_of_fit.py . --check` (run by `just check-renders`) holds this
page to the report.

## Result

<!-- generated:goodness-of-fit:begin -->
Recorded at `de174fbf9b`. Every second render was byte-identical to the first.

| input | what it is | record states | endpoints |
|---|---|---|---|
| `golden` | run bundle (a LaplaceContinuous fit) | observed 64 | one |
| `parent_metabolite` | diagnostics at the package's own (generating) parameters, not a fit | censored 1, excluded 1, missing 1, observed 213 | `DV_Metabolite`, `DV_Parent` |
| `binary_exposure_response` | diagnostics at the package's own (generating) parameters, not a fit | observed 256 | one |
| `viral_censored` | diagnostics at the package's own (generating) parameters, not a fit | censored 93, observed 267 | one |

| figure | view | against | axes | themes | records drawn and counted (the figure's notes) |
|---|---|---|---|---|---|
| `golden` | scatter | PRED | linear | light, print | 64 observed records drawn |
| `golden` | scatter | IPRED | linear | light, print | 64 observed records drawn |
| `golden` | scatter | CPRED | linear | light, print | 64 observed records drawn |
| `golden` | scatter | EPRED | linear | light, print | EPRED: the mean of the record's simulated observations over a simulation's replicates (random effects drawn from their prior, residual error drawn), a Monte Carlo estimate of the marginal E[Y]; a record any replicate did not simulate has none; EPRED over 1000 replicates; 64 observed records drawn |
| `golden` | scatter | IPRED | log10 | light | 64 observed records drawn |
| `parent_metabolite` | scatter | IPRED | linear | light | 213 observed records drawn; 1 censored record drawn at its declared limit, never as an observed value; 1 missing record counted, not drawn; 1 excluded record counted, not drawn |
| `parent_metabolite` | scatter | CPRED | linear | light | 213 observed records drawn; 1 censored record with no cpred counted, not drawn; 1 missing record counted, not drawn; 1 excluded record counted, not drawn |
| `viral_censored` | scatter | IPRED | log10 | light | 267 observed records drawn; 25 censored records drawn at their declared limit, never as an observed value; 68 records with a non-positive coordinate are not drawn on log axes |
| `binary_exposure_response` | calibration, 10 bins | PRED | linear | light, print | 10 bins of equal count by the rank of pred (records per bin: 26, 26, 26, 26, 26, 26, 25, 25, 25, 25); no interval drawn |

**`golden` against PRED**

![`golden` against PRED, light theme](assets/golden_pred-light.png) ![`golden` against PRED, print theme](assets/golden_pred-print.png)

**`golden` against IPRED**

![`golden` against IPRED, light theme](assets/golden_ipred-light.png) ![`golden` against IPRED, print theme](assets/golden_ipred-print.png)

**`golden` against CPRED**

![`golden` against CPRED, light theme](assets/golden_cpred-light.png) ![`golden` against CPRED, print theme](assets/golden_cpred-print.png)

**`golden` against EPRED**

![`golden` against EPRED, light theme](assets/golden_epred-light.png) ![`golden` against EPRED, print theme](assets/golden_epred-print.png)

**`golden` against IPRED (log10 axes)**

![`golden` against IPRED (log10 axes), light theme](assets/golden_ipred_log-light.png)

**`parent_metabolite` against IPRED**

![`parent_metabolite` against IPRED, light theme](assets/parent_metabolite_ipred-light.png)

**`parent_metabolite` against CPRED**

![`parent_metabolite` against CPRED, light theme](assets/parent_metabolite_cpred-light.png)

**`viral_censored` against IPRED (log10 axes)**

![`viral_censored` against IPRED (log10 axes), light theme](assets/viral_censored_ipred_log-light.png)

**`binary_exposure_response` against PRED (calibration, 10 bins)**

![`binary_exposure_response` against PRED (calibration, 10 bins), light theme](assets/binary_exposure_response_pred_calibration-light.png) ![`binary_exposure_response` against PRED (calibration, 10 bins), print theme](assets/binary_exposure_response_pred_calibration-print.png)
<!-- generated:goodness-of-fit:end -->
