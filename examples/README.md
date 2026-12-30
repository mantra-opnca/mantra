# MANTRA model example library

A curated set of small, runnable model packages that show what MANTRA's executable model contract
(`mantra.model-package/v1alpha5`, [`docs/model-ir.md`](../docs/model-ir.md)) can express. The
library spans pharmacometric literature from textbook compartmental PK to target-mediated
disposition, pharmacodynamic turnover, tumour growth, item response and hidden Markov models,
joint exposure and survival, and the variability structures around them. Each example is a
package you can read, run and copy (issue #236).

The library is not the same as the repository's other model collections:

- [`fixtures/`](../fixtures) holds compact contract and test inputs.
- [`validation/`](../validation) holds scientific evidence: independent oracles, recovery studies and
  comparisons with other software.
- Each crate's Rust `examples/` exercises an API or generates evidence.

**An example that runs is a regression check, not scientific validation.** An example's README links
the `validation/` evidence for the capability it uses where that evidence exists; the example itself
claims only that its commands run and still give the results recorded in `expected/`.

## Using an example

Every example directory holds:

| File | What it is |
|---|---|
| `README.md` | The question, equations, parameterization and units, design, likelihood, random effects, objective, commands and limitations |
| `example.toml` | Machine-readable metadata: references, provenance, data terms, maturity and the declared workflows |
| `model.json` | The model package (`mantra.model-package/v1alpha5`) |
| `events.json` | The data (`mantra.events/v1alpha5`), synthetic unless the example says otherwise |
| `build.sh` | Where present: the `mantra model` commands that author `model.json`, replayed by the check |
| `expected/` | The stable results of each workflow that the check compares against |
| `figures/` | Where present: the fit's predictive check as SVG, drawn by `mantra plot` and shown in the README |

Build the CLI once, then run an example's commands from the repository root, for example:

```sh
cargo build --release -p mantra-cli
target/release/mantra model show examples/models/one-compartment-oral/model.json
target/release/mantra simulate examples/models/one-compartment-oral/model.json \
    examples/models/one-compartment-oral/events.json --seed 11 --replicates 2
target/release/mantra evaluate-population examples/models/one-compartment-oral/model.json \
    examples/models/one-compartment-oral/events.json
target/release/mantra fit examples/models/one-compartment-oral/model.json \
    examples/models/one-compartment-oral/events.json
```

The exact commands each example supports are its `[[workflows]]` in `example.toml`, and its README
explains them. The population objective is `LaplaceContinuous` unless an example names another one.
Nothing here claims compatibility with NONMEM, FOCEI or any other modeling language.

### Maturity and provenance

- `runnable`: the check runs every declared workflow.
- `planned`: intended breadth that has not been built yet, with the reason.
- `blocked`: the model needs a capability MANTRA does not have; the entry names the capability
  issue and keeps the intended estimand rather than substituting a different one.

Provenance says how an example relates to its literature source:

- `reproduced`: the published equations, parameterization, covariates and data are reproduced.
- `adapted`: the published model structure is kept, with documented changes to parameters, units,
  covariates or design.
- `inspired`: the example follows the source's idea, not its exact model.

Every data set in the library is synthetic, simulated from the example's own model unless its README
says otherwise. No patient-level clinical data is redistributed.

## Checking the library

```sh
just examples-check     # quick tier: metadata, schemas, compilation, data, quick workflows
just examples-full      # every workflow, the slower fits included
just examples-refresh   # rewrite expected/ after a reviewed change (then read the diff)
```

`just examples-check` builds the CLI, then runs `python3 examples/tools/examples.py check`, which
works offline and:

1. reads `models/catalog.toml` and every `example.toml`. It refuses duplicate slugs, a directory the
   catalog does not list (and the reverse), unknown keys, a missing file, an invalid maturity or
   provenance, and a blocked or planned entry without a reason. A blocked entry must also name its
   issue;
2. validates `model.json` and `events.json` against `schemas/`, compiles the model (`mantra model
   check`), validates the events (`mantra validate-data`) and replays `build.sh` where present;
3. regenerates the data with its declared generator and seed, and refuses an `events.json` that
   differs from what the generator writes;
4. runs every workflow of the tier in a temporary directory with the example's declared seeds, then
   compares a stable summary of each output with `expected/<workflow>.json` within the workflow's
   declared `rtol` and `atol`. Wall times, thread counts, host details, paths and timestamps are left
   out of the summaries. A figure is compared byte for byte with its file under `figures/`;
5. reports every failing example and exits non-zero.

It never writes a checked-in file. `refresh` and `generate-data` are the commands that do. The
recipes are local: until issue #13 lands, a check ran only where someone ran it.

To add an example, follow [`CONTRIBUTING.md`](CONTRIBUTING.md). The catalog below is rendered from the
metadata by `python3 examples/tools/examples.py render`.

## Catalog

<!-- catalog:begin -->

50 runnable, 0 planned, 0 blocked. Generated by `python3 examples/tools/examples.py render`; do not edit by hand.

### Basic pharmacokinetics

A progression for a new user: closed-form and ODE disposition, routes, repeated dosing, nonlinear elimination and absorption delays.

| Example | Status | Shows | Source |
|---|---|---|---|
| [One-compartment IV bolus](models/one-compartment-iv-bolus/README.md) | runnable, inspired | The simplest disposition model: an IV bolus into one compartment with linear elimination, closed form, log-normal IIV on CL and V, proportional error | [Mould and Upton 2013](https://doi.org/10.1038/psp.2013.14) |
| [One-compartment constant-rate IV infusion](models/one-compartment-iv-infusion/README.md) | runnable, inspired | Zero-order input over a dose record's duration into one compartment, two infusion durations, closed form, combined error, and the fixed-effect expected information at eta = 0 | [Mould and Upton 2013](https://doi.org/10.1038/psp.2013.14) |
| [One-compartment oral absorption](models/one-compartment-oral/README.md) | runnable, inspired | First-order absorption, lognormal IIV with a CL-V covariance, combined error, a BLQ record scored by M3 | [Mould and Upton 2013](https://doi.org/10.1038/psp.2013.14) |
| [Oral absorption with a lag time, repeated dosing to steady state](models/oral-lag-repeated-dosing/README.md) | runnable, inspired | First-order absorption after a model-declared lag time, 200 mg every 12 h to steady state, troughs recorded before each dose, a dense simulated profile on a sample grid | [Mould and Upton 2013](https://doi.org/10.1038/psp.2013.14) |
| [Two-compartment IV bolus](models/two-compartment-iv/README.md) | runnable, inspired | Biexponential disposition after an IV bolus: a mammillary_linear component with one peripheral, closed form (analytical spectral backend), the observed Laplace Hessian and conditional diagnostics | [Mould and Upton 2013](https://doi.org/10.1038/psp.2013.14) |
| [Two-compartment oral absorption](models/two-compartment-oral/README.md) | runnable, inspired | First-order absorption from a depot into a two-compartment mammillary system, closed form; a correlated CL-V1 pair beside an independent Ka effect; a simulation from the fitted model | [Mould and Upton 2013](https://doi.org/10.1038/psp.2013.14) |
| [Three-compartment IV infusion (propofol-like)](models/three-compartment-iv-infusion/README.md) | runnable, adapted | A one-hour constant-rate infusion into a three-compartment mammillary system at Schnider's propofol reference values, time in minutes, closed form | [Schnider et al. 1998](https://doi.org/10.1097/00000542-199805000-00006) |
| [Michaelis-Menten (saturable) elimination](models/michaelis-menten-elimination/README.md) | runnable, inspired | One compartment with saturable elimination solved in closed form by the Lambert W function; three IV bolus dose levels make the nonlinearity visible; an infusion refused by name | [Ludden 1991](https://doi.org/10.2165/00003088-199120060-00001) |
| [Transit compartment absorption (continuous shape)](models/transit-absorption/README.md) | runnable, adapted | A Gamma-distributed absorption delay with an estimated, non-integer number of transit compartments, solved in closed form by transit_absorption_linear; mean input time with IIV | [Savic et al. 2007](https://doi.org/10.1007/s10928-007-9066-0) |
| [Sequential zero- then first-order absorption (K0KA*)](models/zero-first-order-absorption/README.md) | runnable, adapted | Holford's linked sequential model: a fraction of the dose absorbed at a constant rate after a lag, the rest by a first-order process that starts when the zero-order period ends, its rate constant linked so the input rate is continuous; closed form | [Holford et al. 1992](https://doi.org/10.1007/BF01061464) |
| [Parent and metabolite, two endpoints](models/parent-metabolite/README.md) | runnable, inspired | Oral parent drug forming one metabolite, written as a generic_ode that the compiler proves affine and runs on the matrix exponential; two concentration endpoints with their own residual parameters | [Mould and Upton 2013](https://doi.org/10.1038/psp.2013.14) |
| [Enterohepatic recirculation with a timed release](models/enterohepatic-recirculation/README.md) | runnable, inspired | Two-compartment oral model whose recycling store empties into the gut from an estimated release time on: a moving switch on the time clock in a generic_ode, integrated, giving a secondary peak | [Okusanya et al. 2007](https://doi.org/10.1128/AAC.00570-06) |

### Nonlinear and time-dependent pharmacokinetics

Target-mediated disposition, auto-inhibition and autoinduction: mechanisms whose clearance depends on the state.

| Example | Status | Shows | Source |
|---|---|---|---|
| [Full target-mediated drug disposition](models/tmdd-full/README.md) | runnable, adapted | Mager-Jusko full TMDD with a peripheral compartment: free drug, free target and complex as ODE states, dose ranging and repeated dosing in a stiff binding regime | [Mager and Jusko 2001](https://doi.org/10.1023/A:1014414520282) |
| [Voriconazole auto-inhibition with a four-level CYP2C19 phenotype](models/voriconazole-autoinhibition/README.md) | runnable, inspired | Two-compartment oral kinetics whose clearance an empirical inhibition compartment lowers over days of twice-daily dosing; a categorical CYP2C19 phenotype (PM, IM, NM, RM) shifts the initial clearance and its uninhibitable fraction | [Kim et al. 2019](https://doi.org/10.3390/jcm8020227) |
| [Autoinduction by enzyme turnover (carbamazepine-like)](models/carbamazepine-autoinduction/README.md) | runnable, adapted | Clearance proportional to an enzyme pool whose production the drug stimulates (Emax) and which turns over with a 70-hour half-life: troughs rise, then fall over two weeks of twice-daily dosing, and decline faster after the last dose | [Scheyer et al. 1994](https://doi.org/10.1002/jps.2600830409) |

### Pharmacodynamics

Exposure driving a response: direct and delayed effects, turnover, tolerance and haematological toxicity.

| Example | Status | Shows | Source |
|---|---|---|---|
| [Effect compartment with a sigmoid Emax response](models/sigmoid-emax-effect-compartment/README.md) | runnable, adapted | Sheiner's effect compartment: two-compartment plasma kinetics, an effect site linked by ke0 and a Hill (sigmoid Emax) relation; plasma concentration and paralysis observed after three short infusions | [Sheiner et al. 1979](https://doi.org/10.1002/cpt1979253358) |
| [Indirect response model I: inhibition of production](models/indirect-response-type-1/README.md) | runnable, adapted | Dayneka-Garg-Jusko model I: the drug inhibits the zero-order production kin, so the response falls below its baseline kin/kout after a delay; PK and response endpoints over a 100-fold dose range | [Dayneka et al. 1993](https://doi.org/10.1007/BF01061691) |
| [Indirect response model II: inhibition of loss](models/indirect-response-type-2/README.md) | runnable, adapted | Dayneka-Garg-Jusko model II: the drug inhibits the first-order loss kout, so the response rises above its baseline kin/kout and its peak moves later with dose; PK and response endpoints over a 100-fold dose range | [Dayneka et al. 1993](https://doi.org/10.1007/BF01061691) |
| [Indirect response model III: stimulation of production](models/indirect-response-type-3/README.md) | runnable, adapted | Dayneka-Garg-Jusko model III: the drug stimulates the zero-order production kin up to (1 + Emax)-fold, so the response rises above its baseline kin/kout; PK and response endpoints over a 100-fold dose range | [Dayneka et al. 1993](https://doi.org/10.1007/BF01061691) |
| [Indirect response model IV: stimulation of loss](models/indirect-response-type-4/README.md) | runnable, adapted | Dayneka-Garg-Jusko model IV: the drug stimulates the first-order loss kout up to (1 + Emax)-fold, so the response falls below its baseline kin/kout; PK and response endpoints over a 100-fold dose range | [Dayneka et al. 1993](https://doi.org/10.1007/BF01061691) |
| [Tolerance and rebound through a feedback moderator](models/tolerance-moderator/README.md) | runnable, inspired | A turnover response whose drug-stimulated production is divided by a moderator that follows the response: the effect fades during a 24-hour infusion (tolerance) and undershoots baseline after it (rebound) | [Gabrielsson and Peletier 2008](https://doi.org/10.1208/s12248-008-9007-x) |
| [Chemotherapy-induced myelosuppression (Friberg)](models/friberg-myelosuppression/README.md) | runnable, adapted | Friberg's semimechanistic neutropenia model: proliferating cells, three transit compartments, circulating neutrophils with (Circ0/Circ)^gamma feedback and a linear drug effect, over three 21-day cycles | [Friberg et al. 2002](https://doi.org/10.1200/JCO.2002.02.140) |

### Disease and systems models

Tumour growth, viral dynamics, glucose regulation and disease progression.

| Example | Status | Shows | Source |
|---|---|---|---|
| [Simeoni tumour growth inhibition in xenografts](models/simeoni-tumor-growth/README.md) | runnable, adapted | Exponential-then-linear xenograft growth (psi = 20 switch) with paclitaxel moving proliferating cells through three damaged-cell transit compartments; control and two q4d x3 dose arms | [Simeoni et al. 2004](https://doi.org/10.1158/0008-5472.CAN-03-2524) |
| [Claret tumour size dynamics with resistance](models/claret-tumor-size/README.md) | runnable, adapted | Exponential tumour growth with a dose-driven kill whose rate decays exponentially (acquired resistance); intermittent two-weeks-on, one-week-off exposure read as a time-varying series, two dose-intensity arms | [Claret et al. 2009](https://doi.org/10.1200/JCO.2008.21.0807) |
| [Target-cell-limited influenza viral kinetics](models/viral-kinetics-target-cell-limited/README.md) | runnable, adapted | Baccam et al.'s target-cell-limited model on log10 viral load, values below the quantification limit scored as left-censored records (M3), T0 fixed for identifiability | [Baccam et al. 2006](https://doi.org/10.1128/JVI.01623-05) |
| [Bergman glucose minimal model of the IVGTT](models/glucose-insulin-minimal-model/README.md) | runnable, adapted | Glucose effectiveness and insulin sensitivity from an insulin-modified IVGTT: measured plasma insulin enters as a linearly interpolated forcing function (a time-varying series), basal glucose and insulin as subject covariates | [Bergman et al. 1979](https://doi.org/10.1152/ajpendo.1979.236.6.E667) |
| [Alzheimer's disease progression with symptomatic and protective drug effects](models/alzheimer-disease-progression/README.md) | runnable, inspired | Linear ADAS-cog progression with a symptomatic offset through an effect compartment and a protective (slope) effect, placebo and two dose arms with a withdrawal phase; affine dynamics run on the matrix exponential | [Holford and Peace 1992](https://doi.org/10.1073/pnas.89.23.11466) |
| [Ligand-receptor binding with a downstream signal (QSP protocol)](models/qsp-ligand-receptor-signal/README.md) | runnable, inspired | A mass-action ligand-receptor-complex model with an inhibitable downstream signal, calibrated across five experiments of a QSP protocol: ligand levels and an inhibitor as conditions, a re-challenge dose, a held-out validation experiment | [Mager and Jusko 2001](https://doi.org/10.1023/A:1014414520282) |

### Item response and hidden Markov models

Several discrete observations of one latent process: a latent disability trajectory scored item by item, and a hidden disease state emitting a continuous measurement.

| Example | Status | Shows | Source |
|---|---|---|---|
| [Longitudinal item response model, reduced ADAS-Cog-like](models/irt-adas-cog-reduced/README.md) | runnable, adapted | A latent disability trajectory scored item by item: four binary items (2PL) and two ordered items (graded logistic), each its own endpoint of a doseless generic_ode | [Ueckert et al. 2014](https://doi.org/10.1007/s11095-014-1315-5) |
| [Item response model with 3PL binary items beside graded items](models/irt-mixed-item-3pl/README.md) | runnable, adapted | A longitudinal latent disability scored by three-parameter logistic binary items (a lower asymptote, written exactly as a point-mass mixture) and two ordered items | [Ueckert et al. 2014](https://doi.org/10.1007/s11095-014-1315-5) |
| [Two-state hidden Markov model of FEV1 (remission and exacerbation)](models/hmm-fev1/README.md) | runnable, adapted | A hidden remission/exacerbation chain behind weekly FEV1, normal emissions with state-specific means, treatment and between-subject variability on the remission-to-exacerbation logit as published (a univariate adaptation) | [Brekkan et al. 2019](https://doi.org/10.1007/s10928-019-09658-z) |
| [Hidden Markov FEV1 model with the treatment on the transitions, by arm-specific endpoints](models/hmm-fev1-arm-split/README.md) | runnable, adapted | The hmm-fev1 chain with treatment acting on the remission-to-exacerbation logit, written as one endpoint per arm with the shared chain parameters tied by same relations (categorical treatment only; equal to one chain whose logit reads the covariate, issue #385) | [Brekkan et al. 2019](https://doi.org/10.1007/s10928-019-09658-z) |
| [Bivariate hidden Markov model of FEV1 and a patient-reported outcome](models/hmm-fev1-pro-bivariate/README.md) | runnable, adapted | FEV1 and a patient-reported outcome emitted by one shared remission/exacerbation chain, correlated within each state, treatment and between-subject variability on the transition (Brekkan et al. 2019) | [Brekkan et al. 2019](https://doi.org/10.1007/s10928-019-09658-z) |

### Likelihood families

Binary, ordered categorical, count and zero-inflated observations, and a transformed residual.

| Example | Status | Shows | Source |
|---|---|---|---|
| [Binary exposure-response by logistic regression](models/binary-logistic-exposure-response/README.md) | runnable, adapted | Repeated yes/no adverse-event assessments whose logit rises linearly with each subject's predicted concentration, with a subject random effect on the logit (bernoulli, logit link) | [Overgaard et al. 2015](https://doi.org/10.1002/psp4.12015) |
| [Ordered categorical response by proportional odds](models/ordinal-proportional-odds/README.md) | runnable, adapted | A 0-3 pain-relief score after one oral dose: a cumulative-logit (proportional-odds) model whose location is an Emax function of the predicted concentration plus a subject effect (ordered_logistic) | [Sheiner 1994](https://doi.org/10.1038/clpt.1994.142) |
| [Weekly seizure counts with a negative binomial likelihood](models/seizure-counts/README.md) | runnable, adapted | Weekly seizure totals whose expected count integrates a rate inhibited by each subject's predicted concentration over the week, with a subject effect on the baseline rate and negative-binomial overdispersion (neg_binomial_2) | [Zhang et al. 2003](https://doi.org/10.1023/B:JOPA.0000012998.04442.1f) |
| [Zero-inflated daily seizure counts](models/zero-inflated-counts/README.md) | runnable, adapted | Daily seizure counts as a zero-inflated Poisson: a structural seizure-free day with probability expit(LOGIT_ZERO), otherwise a Poisson count whose mean integrates a concentration-inhibited rate over the day (mixed_likelihood with a point mass) | [Zhang et al. 2003](https://doi.org/10.1023/B:JOPA.0000012998.04442.1f) |
| [Transform-both-sides residual error with a Box-Cox transform](models/transform-both-sides-box-cox/README.md) | runnable, adapted | One-compartment oral PK whose residual is normal on a fitted Box-Cox scale of both observation and prediction (transform_both_sides); holding the shape at 1 gives the additive model for comparison | [Dosne et al. 2016](https://doi.org/10.1007/s10928-015-9460-y) |

### Time to event

Parametric survival with exposure, and a joint model whose hazard follows the concentration over time.

| Example | Status | Shows | Source |
|---|---|---|---|
| [Weibull time to event with exposure as a covariate](models/weibull-tte-exposure/README.md) | runnable, adapted | Time to a first adverse event under a Weibull proportional-hazards model whose log hazard scale is linear in each subject's steady-state AUC, with administrative right censoring at 52 weeks (weibull_ph) | [Holford 2013](https://doi.org/10.1038/psp.2013.18) |
| [Joint model of longitudinal PK and progression-free survival (alectinib-inspired)](models/joint-pk-tte-alectinib/README.md) | runnable, inspired | One-compartment PK and a progression hazard driven by the current concentration: a time_to_event endpoint whose prediction is the hazard, event times drawn by the simulator, fitted by rtr and checked by a Kaplan-Meier VPC | [Lin et al. 2024](https://doi.org/10.1007/s00280-024-04698-w) |

### Variability structures and covariates

Inter-occasion and between-site variability, subpopulations, full random-effect covariate modelling, size and maturation, and time-varying covariates.

| Example | Status | Shows | Source |
|---|---|---|---|
| [Inter-occasion variability](models/iov-occasions/README.md) | runnable, inspired | One-compartment oral PK over three weekly dosing occasions: subject-level IIV on CL, V and Ka plus a fresh occasion-level draw on CL and Ka at every dose, fitted by the occasion fitter | [Karlsson and Sheiner 1993](https://doi.org/10.1007/BF01113502) |
| [Inter-occasion variability with lumped effects](models/iov-lumped/README.md) | runnable, inspired | One-compartment oral PK over three weekly dosing occasions with IIV and IOV on the same clearance, the IOV written as three tied subject-level effects (`add-iov-lumped`) and fitted by the ordinary single-level fitter | [Karlsson and Sheiner 1993](https://doi.org/10.1007/BF01113502) |
| [Two-subpopulation mixture: extensive and poor metabolizers](models/population-mixture/README.md) | runnable, inspired | A population mixture over two metabolizer classes with their own typical clearance and a fitted mixing proportion; each subject's likelihood sums the two classes' Laplace terms, and the posterior class probabilities classify the subjects | [Kaila et al. 2007](https://doi.org/10.1007/s10928-006-9038-9) |
| [Between-site variability above the subject level](models/site-level-effects/README.md) | runnable, inspired | A random effect shared by every subject at a site (a group-level block keyed by a categorical SITE covariate) beside the subjects' own IIV, fitted by the group fitter, with a naive control that omits the site tier | [Laporte-Simitsidis et al. 2000](https://doi.org/10.1002/(SICI)1520-6017(200002)89:2<155::AID-JPS3>3.0.CO;2-2) |
| [Full random-effect covariate modelling (FREM)](models/frem-covariates/README.md) | runnable, inspired | Body weight and age modelled as Gaussian coordinates jointly with the PK random effects (one joint block, AGE missing in some subjects and marginalized), then each covariate subset's coefficients and remaining variability read off the fitted block by `frem report` | [Karlsson 2012](https://www.page-meeting.org/Abstracts/a-full-model-approach-based-on-the-covariance-matrix-of-parameters-and-covariates/) |
| [Size and maturation: allometry and a sigmoid maturation function](models/allometry-maturation/README.md) | runnable, adapted | Two-compartment IV paracetamol from preterm neonates to adults: clearances scaled by (WT/70)^0.75, volumes by WT/70, and clearance matured by a Hill function of postmenstrual age (TM50, Hill fitted) | [Anderson and Holford 2008](https://doi.org/10.1146/annurev.pharmtox.48.113006.094708) |
| [Clearance following a time-varying renal function](models/time-varying-renal-function/README.md) | runnable, inspired | Vancomycin-like clearance linear in creatinine clearance, which is measured daily and changes during treatment: a numeric series with series_event records, read by last observation carried forward, against a naive fit that keeps the baseline value | [Matzke et al. 1984](https://doi.org/10.1128/AAC.25.4.433) |

### Advanced model features

Doses the model decides, models composed from parts, and a learned covariate effect.

| Example | Status | Shows | Source |
|---|---|---|---|
| [Model-triggered dosing: a top-up when the concentration falls below a target](models/model-events-rescue-dosing/README.md) | runnable, inspired | A threshold rule in the model generates a 500 mg IV rescue dose 1 h after the concentration first falls through 10 mg/L, at each subject's own crossing time; the supplied events hold only the loading dose and the samples; simulate, evaluate, fit and the generated-event trace | [mrgsolve et al.](https://mrgsolve.org/user-guide/mtime.html) |
| [A PK/PD model composed from two packages](models/pkpd-composition/README.md) | runnable, inspired | An oral one-compartment PK package and an indirect-response (inhibition of production) PD package joined through declared ports by `mantra compose` into one flattened generic_ode package, then simulated and fitted to concentration and response | [Dayneka et al. 1993](https://doi.org/10.1007/BF01061691) |
| [A learned covariate effect: a feed-forward network on clearance](models/neural-covariate-effect/README.md) | runnable, inspired | Oral one-compartment PK whose clearance is multiplied by a declared 2 -> 4 tanh -> 1 positive network of weight and age (17 weights), fitted under an L2 weight penalty declared as a population prior (MAP) | [Valderrama et al. 2024](https://doi.org/10.1002/psp4.13054) |

<!-- catalog:end -->
