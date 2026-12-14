# Ligand-receptor binding with a downstream signal (QSP protocol)

A ligand binds a receptor that the cell keeps turning over, and the complex activates a downstream
signal. An inhibitor removes a fraction of that activation. The experimental question is what
fixes the binding and signalling rates when several experiments are run on the same system: two
ligand levels, the high level with and without the inhibitor, and a re-challenge with a second
ligand bolus. A fifth experiment at an intermediate ligand level is held out to check the
calibrated model's prediction. This is a quantitative systems pharmacology (QSP) calibration: one
deterministic mechanistic model across a protocol's experiments, with no random effect and no
population of subjects (`docs/qsp.md`, issue #329).

**Provenance:** inspired by Mager & Jusko (2001). The binding, receptor turnover and
internalization follow their target-mediated structure; the downstream signal, the inhibitor and
every value are illustrative, chosen for this example. The data are synthetic.
**Status:** runnable. This example is a regression check, not validation; the oracle and the
calibration evidence are in [`validation/qsp_calibration/`](../../../validation/qsp_calibration/).

## Model

States are amounts (nmol) in a system of volume `V`: free ligand `L`, free receptor `R` and complex
`C`, plus the dimensionless signal `S`. Time is in hours.

    dL/dt = -KON·L·R/V + KOFF·C
    dR/dt =  KSYN·V - KDEG·R - KON·L·R/V + KOFF·C
    dC/dt =  KON·L·R/V - (KOFF + KINT)·C
    dS/dt =  KACT_i·C/V - KS·S

    L(0) = L0·V                     (the condition's ligand level)
    R(0) = KSYN/KDEG·V              (the receptor at its turnover baseline, a closed form)
    KACT_i = KACT·(1 - INHIB·FI)    (INHIB is 1 under the inhibitor, 0 otherwise)
    COMPLEX = C/V,  SIGNAL = S

| Parameter | Value | Unit | Meaning |
|---|---|---|---|
| V | 1.0 | L | system volume (held by the calibration request) |
| KON | 0.5 | L/(nmol·h) | binding rate |
| KOFF | 0.5 | 1/h | dissociation rate |
| KINT | 0.1 | 1/h | internalization of the complex |
| KSYN | 0.2 | nmol/(L·h) | receptor synthesis |
| KDEG | 0.1 | 1/h | receptor degradation |
| KACT | 1.0 | L/(nmol·h) | signal activation by the complex |
| KS | 0.3 | 1/h | signal decay |
| FI | 0.8 | 1 | fraction of activation the inhibitor removes, in (0, 1) |
| PROP_C, PROP_S | 0.1 | 1 | proportional residual SDs of COMPLEX and SIGNAL |

The package declares no random effect (`"random_effects": []`): every experiment shares one set of
parameter values. The two conditions `L0` (nmol/L) and `INHIB` (1) are time-invariant covariates
the protocol sets; the package reads them and nothing else does.

## Protocol and data

`protocol.json` (`mantra.qsp-protocol/v1alpha1`) states the context of use and five experiments:

| Experiment | Condition | Split | Intervention |
|---|---|---|---|
| low | L0 = 1, no inhibitor | calibration | none |
| high | L0 = 10, no inhibitor | calibration | none |
| high_inhibited | L0 = 10, inhibitor | calibration | none |
| rechallenge | L0 = 1, no inhibitor | calibration | 5 nmol ligand bolus at 24 h (`order` 10) |
| mid | L0 = 3, no inhibitor | validation | none |

Each experiment requests COMPLEX and SIGNAL at 0.25 to 48 h. `measurements.json`
(`mantra.qsp-measurements/v1alpha1`) holds 198 rows: two replicates of each calibration experiment
and one of the validation experiment, simulated by scipy from a hand-written right-hand side at
generating values away from the package's (KON 0.8, KOFF 0.4, KINT 0.15, KACT 1.5, KS 0.25, FI 0.7;
`validation/qsp_calibration/generate_demonstrator.py`, seed 329, 10% proportional error). One row
is missing and one is excluded with its reason. The re-challenge's 24 h samples carry orders below
the dose's, so they read the state before it.

`events.json` is what `mantra qsp compile` writes from the protocol, the measurements and
`request.json`: one subject per experiment and replicate (`low#a`, ...), each condition as
covariate values at the state start. A test in `mantra-qsp` holds it to a fresh compile.

`request.json` declares `DeterministicMechanisticLikelihood` with `V` held (`V` scales amounts
against concentrations, and the protocol measures only concentrations). `request-wrc.json` declares
`WeightedResidualCost` on log values with relative weights.

## Workflows

- `model-check`: the package compiles; its semantic hash.
- `qsp-simulate`: `mantra qsp simulate` at the package's values, each experiment at its output
  times and a nine-point grid.
- `qsp-fit`: `mantra qsp fit` of the four calibration experiments under
  `DeterministicMechanisticLikelihood`, `V` held: the estimates, the total and the ledger by
  experiment and endpoint, with the validation experiment counted and never scored.
- `qsp-fit-wrc`: the same fit under `WeightedResidualCost` on log values with relative weights:
  the cost, its residual scale `s^2 = 2C/(n-p)` and the covariance it scales, with the residual
  parameters named as not read.
- `qsp-profile`: `log_KON` profiled from `qsp-fit`'s estimates under
  `DeterministicMechanisticLikelihood` (`profile-kon.json`), every other coordinate re-fitted at
  each point: its 95% Wilks interval, and the local rank of the observed Hessian at the estimate.
  `slice-kon.json` is a slice at the package's values, which the R parity case runs.
- `qsp-view`: `qsp-fit`'s estimates as a residual and trajectory view
  (`qsp simulate --fit`): each measured record's prediction, residual and 90% band from draws of
  its endpoint's residual law, the validation experiment's records labelled held-out protocol
  predictions, and each trajectory on a half-hour grid as well as at the output times.
- `qsp-fit-plot` and `qsp-fit-figure`: the view drawn (`mantra plot qsp-fit`, then
  `mantra plot render --format svg`), shown below.
- `qsp-profile-plot` and `qsp-profile-figure`: the `log_KON` profile drawn (`mantra plot slice`
  reads the profile result and its points), shown below.

```sh
mantra qsp compile model.json protocol.json --measurements measurements.json \
  --request request.json --out-dir compiled
mantra qsp simulate model.json protocol.json --grid 9 --output trajectories.json
mantra qsp fit model.json protocol.json measurements.json request.json --output fit.json
```

## Fitted view

The QSP counterpart of a predictive check. With no population there are no replicates to simulate:
the fit is one deterministic trajectory per experiment, and the spread drawn around it is the
measurement law's. Each panel is one experiment and endpoint. The line is the fitted trajectory on
a half-hour grid. Open circles are the calibration records, filled circles the held-out `mid`
experiment's, scored by nothing and drawn as a prediction of the protocol. Each error bar is a
record's 90% band from 500 keyed draws of its endpoint's proportional residual law at its
prediction. The missing and the excluded record are drawn at their predictions, each in its own
layer. The re-challenge panels show the second bolus at 24 h. The 24 h samples carry orders below
the dose's, so they sit before the jump. The figure is compared byte for byte by `check`; it is a
picture of this fit, not validation evidence.

![Fitted trajectories of the calibration and the held-out experiment](figures/qsp-fit.svg)

## Profile

The `log_KON` profile from `qsp-fit`'s estimates: seven points 0.3 chart units either side, every
other coordinate re-fitted at each. The objective is `DeterministicMechanisticLikelihood`, a
negative log likelihood, so the dotted horizontal line, 1.92 above the minimum, bounds the 95%
Wilks set. The crossings, interpolated between points, are about -0.28 and -0.085 in `log_KON`,
or `KON` from about 0.76 to 0.92 L/(nmol·h). The generating value, 0.8, lies inside. The points
are joined by straight lines; the interval is read from the crossings the report states, not from
the drawing.

![Profile of the calibration objective along log_KON](figures/qsp-profile.svg)

## References

- Mager DE, Jusko WJ. General pharmacokinetic model for drugs exhibiting target-mediated drug
  disposition. J Pharmacokinet Pharmacodyn. 2001;28(6):507-532. doi:10.1023/A:1014414520282
