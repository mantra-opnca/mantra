# Goodness-of-fit figures (issue #439)

`mantra plot goodness-of-fit SOURCE --against pred|ipred|cpred` draws each observed record's value
against one prediction from a diagnostics report or a run bundle. It adds an identity line, prints
the prediction kind's definition with the figure, and gives one panel per endpoint, each on its own
scales. Records that are not observed are counted by state and not drawn. The builder is in
`crates/mantra-plot/src/diagnostics.rs`, and the figure is documented in `docs/plotting.md`
("Goodness of fit").

- **PRED** is `E[Y]` of the endpoint's law at `eta = 0`.
- **IPRED** is `E[Y]` at the conditional mode.
- **CPRED** is the first-order linearization of IPRED about the conditional mode, read at
  `eta = 0`: `IPRED - J eta_hat`, the quantity CWRES is centred on. It is not NONMEM's CPRED.

This page records what the builder draws. It is not a test of the fits. Each figure's correctness is
held by tests that run on every commit:

- `cargo test -p mantra-plot --lib goodness_of_fit` checks that each point is its record's own pair,
  that a report written before CPRED existed is refused by name, that censored records are counted,
  and that discrete endpoints and unknown endpoints are refused.
- `crates/mantra-engine/tests/diagnostics_cpred.rs` checks CPRED against a central-difference
  Jacobian of the individual prediction in eta.

**Not drawn yet** (issue #439 stays open, with these listed in its comments):
- censored records, which are only counted (the issue asks for them at their limit, with their own marker);
- a calibration view for discrete families;
- EPRED and EIPRED.

Colouring and faceting by arm, study or covariate is #441.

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
Recorded at `c731e40bda`. Every second render was byte-identical to the first.

| input | what it is | record states | endpoints |
|---|---|---|---|
| `golden` | run bundle (a LaplaceContinuous fit) | observed 64 | one |
| `parent_metabolite` | diagnostics at the package's own (generating) parameters, not a fit | censored 1, excluded 1, missing 1, observed 213 | `DV_Metabolite`, `DV_Parent` |
| `viral_censored` | diagnostics at the package's own (generating) parameters, not a fit | censored 93, observed 267 | one |

| figure | against | axes | themes | records drawn and counted (the figure's notes) |
|---|---|---|---|---|
| `golden` | PRED | linear | light, print | 64 observed records drawn |
| `golden` | IPRED | linear | light, print | 64 observed records drawn |
| `golden` | CPRED | linear | light, print | 64 observed records drawn |
| `golden` | IPRED | log10 | light | 64 observed records drawn |
| `parent_metabolite` | IPRED | linear | light | 213 observed records drawn; 1 censored records counted, not drawn; 1 missing records counted, not drawn; 1 excluded records counted, not drawn |
| `parent_metabolite` | CPRED | linear | light | 213 observed records drawn; 1 censored records counted, not drawn; 1 missing records counted, not drawn; 1 excluded records counted, not drawn |
| `viral_censored` | IPRED | log10 | light | 267 observed records drawn; 93 censored records counted, not drawn |

**`golden` against PRED**

![`golden` against PRED, light theme](assets/golden_pred-light.png) ![`golden` against PRED, print theme](assets/golden_pred-print.png)

**`golden` against IPRED**

![`golden` against IPRED, light theme](assets/golden_ipred-light.png) ![`golden` against IPRED, print theme](assets/golden_ipred-print.png)

**`golden` against CPRED**

![`golden` against CPRED, light theme](assets/golden_cpred-light.png) ![`golden` against CPRED, print theme](assets/golden_cpred-print.png)

**`golden` against IPRED (log10 axes)**

![`golden` against IPRED (log10 axes), light theme](assets/golden_ipred_log-light.png)

**`parent_metabolite` against IPRED**

![`parent_metabolite` against IPRED, light theme](assets/parent_metabolite_ipred-light.png)

**`parent_metabolite` against CPRED**

![`parent_metabolite` against CPRED, light theme](assets/parent_metabolite_cpred-light.png)

**`viral_censored` against IPRED (log10 axes)**

![`viral_censored` against IPRED (log10 axes), light theme](assets/viral_censored_ipred_log-light.png)
<!-- generated:goodness-of-fit:end -->
