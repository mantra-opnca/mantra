# Curve trajectories: a covariate measured with error along a fitted curve (issue #216)

Issue #216 asked what it takes to estimate a covariate's trajectory, rather than read it off the
data. The covariate follows a declared parametric curve, measured sparsely with error, whose own
parameters are fixed or random effects estimated jointly with the population model.
[`docs/covariate-trajectories.md`](../../docs/covariate-trajectories.md) is the contract and the
resolution of the issue's questions. This page is the recovery study. The contract's exactness
checks run on every commit: [`exactness/README.md`](exactness/README.md).

## The study

The study's PK model reads weight as known data. The macro `mantra model add-trajectory --form emax`
writes the weight curve into it:

`W_i(t) = W0 e^{b0_i} + WMAX e^{b1_i} x^H / (1 + x^H)`, with `x = t / T50`.

The curve is measured with additive error, and clearance reads it:
`CL_i(t) = CL0 (W_i(t) / WREF)^BWCL e^{eta_CL}`. The model has a one-compartment `generic_ode`,
IV boluses every 48 h from time zero, and concentrations 1, 4 and 12 h after each dose. The
fixtures are what the command wrote
([`fixtures/recovery/`](fixtures/recovery), `covariate_trajectories_data.py --check`).

- **Data.** The data come from `validation/scripts/covariate_trajectories_data.py`'s own simulator.
  It integrates the time-varying clearance with `scipy.integrate.quad` and shares no code with the
  engine.
- **Held parameters.** `WREF`, a convention, and the Hill coefficient `H` are held in every fit.

Each replicate is fitted with the default `Rtr` and its default uncertainty, in up to three arms:

| arm | model | weight is |
|---|---|---|
| joint | the curve trajectory and the PK together | a curve measured with error, fitted with the PK |
| frozen plug-in | the curve fitted to the weights alone, then the PK | each subject's curve at its empirical Bayes modes, a series every 2 h read as known |
| interpolation | the PK model alone | the measured weights, linearly interpolated and read as known |

Scenarios:

- **The design-density grid.** 1, 2, 3 or 5 weights per subject in `[0, 144]` h, with every arm.
- **`associated`.** Three weights. The trajectory's birth-weight effect is correlated with
  clearance's (correlation 0.6). The model declares both the structural and the covariance
  pathway, so the fit runs the overlap check first.
- **`population`.** Three weights and a curve with no random effects, its fixed effects
  estimated.

**Pre-fit verdicts.** Before any replicate, each scenario's design is assessed with
`mantra identifiability`'s `laplace_expected_score_information` over every coordinate, holding
what the fit holds. The verdict is taken at the truth on the first replicate's design, and its two
weakest directions are kept.

**Tolerances.** These were declared in the script before the first run and apply to the joint arm:

- relative bias within 10% for a fixed effect or residual, 30% for a variance and 50% for the
  covariance;
- 95% interval coverage in `[0.85, 0.99]`.

The controls are reported without a verdict. Failed and unconverged fits stay in every
denominator, and a failed fit is a miss in coverage. The plug-in is unconverged where either of its
two fits is.

**Where a fit went.** Every replicate's point estimates are kept in the report. A fit that fails is
run again without its uncertainty (`--no-uncertainty`), and where that rerun went is recorded beside
the failure. The rerun enters no bias or coverage. The counts of a collapsed or inflated weight
measurement error, and of parameters left at their start values, use bounds set after the first
full run showed the collapse. They describe the fits and are not verdicts.

## Pre-fit verdicts

<!-- identification:start -->
<!-- identification:end -->

## Verdicts

<!-- verdicts:start -->
<!-- verdicts:end -->

## What the run shows

<!-- findings:start -->
<!-- findings:end -->

<!-- figures:start -->
<!-- figures:end -->

## Where the sparse fits went

<!-- boundary:start -->
<!-- boundary:end -->

## Recovery

<!-- recovery:start -->
<!-- recovery:end -->

## Runtime

Median wall time of one fit per arm, in seconds. The plug-in includes its measurement-only fit.

<!-- runtime:start -->
<!-- runtime:end -->

## Failures

<!-- failures:start -->
<!-- failures:end -->

## What this does not show

- No claim that a joint fit beats a two-stage plug-in in general. Where the curve is well
  determined by its measurements alone, freezing it costs little (`validation/frem/longitudinal`,
  rich design).
- One curve family, one PK, one weight-to-clearance relationship. The other forms are checked for
  exactness, not recovery.
- The Hill coefficient is held. These designs do not inform it apart from `T50`.
