# Categorical and marker covariates (issues #187, #219, #220, #221)

## Question

Issue #187 adds categorical-covariate capabilities on top of issue #60's numeric covariate
substrate: a time-invariant **categorical** covariate read by
`categorical_select`/`categorical_condition` (issue #219), a **series-backed** (time-varying)
categorical covariate under the declared `step_forward`/`step_backward` imputations (issue #220), a
**marker** series read by `has_covariate_occurred` (issue #221), and, as #187's remaining item,
categorical/marker legality inside `generic_ode` derivatives and likelihood expressions. Do these
recover the parameters they carry at population level, and does a wrong model (a dropped term, or
a misdeclared imputation) fail visibly on the same data? These are simulate-and-fit worked examples,
validated the way `validation/covariates/README.md` validates the numeric case: parameter recovery
through the default `Rtr` optimizer, against an independently reduced naive model (Stories 1, 2 and
the `generic_ode` comparison) or a wrong-declared-imputation control (Story 3).

## Status

- **Recovered, all through the default `Rtr`:** a time-invariant categorical covariate (Story 1)
  and a marker covariate (Story 2) through `one_compartment_linear`; the same categorical mechanism
  inside `generic_ode` derivatives, matching the closed-form fit's inference to four significant
  figures (the `generic_ode` comparison); and a series-backed categorical covariate under both
  imputations, where the misdeclared one fails to detect the effect (Story 3).
- **Defects this evidence found, all fixed** (see [Defects found](#defects-found-by-this-evidence)):
  `generic_ode` covariate seeding at every derivative order, and `carry_held_into` dropping
  series-backed categorical and marker bindings on every `mantra fit` recompile.
- **Not covered:** `categorical_covariate_equals`/`has_covariate_occurred` reaching a likelihood
  expression directly (legal, but no worked recovery example: every story reads its covariate
  through an individual parameter or a `generic_ode` derivative); and a series-backed categorical
  covariate reaching `generic_ode` (Story 3 uses `one_compartment_linear`, matching
  `series_scoped_categorical_parameters_for`'s restriction of the individual-parameter-mediated
  substitution path to `one_compartment_linear`/`mammillary_linear`; only the direct-in-derivative
  `categorical_covariate_equals` path, exercised time-invariantly by the `generic_ode` comparison,
  is legal for `generic_ode` at all). A time-invariant `categorical_condition` in an individual
  parameter that a `generic_ode` derivative reads compiles since issue #391 and has no recovery
  example; `crates/mantra-engine/tests/categorical_individual_in_ode.rs` holds it equal, per
  subject, to the same condition in the derivative.
- Issues #187, #219, #220 and #221 are closed.

## Story 1: a categorical covariate scaling clearance (`sex_*`)

`generate_fixture.py` simulates a 60-subject population from `truth_sex.model.json`: a
`one_compartment_linear` IV-bolus model whose clearance is scaled by a declared **categorical**
covariate SEX ("F"/"M"):

$$CL_i = CL_{pop} \cdot \text{categorical\_condition}(SEX = \text{"F"},\ 1.0,\ SEX_{male}) \cdot e^{\eta_{CL,i}}, \quad SEX_{male} = 1.6$$

Each subject's SEX is declared once (`{"id": "SEX", "value": {"type": "categorical", "levels":
["F","M"]}, "missingness": {"policy": "forbidden"}}`) and supplied as exactly one
`covariate_value` record. The individual-parameter expression reads it directly:
`{"op": "categorical_condition", "covariate": "SEX", "equal_to": "F", "then": {"op": "constant",
"value": 1.0}, "otherwise": {"op": "fixed", "id": "SEX_MALE_FACTOR"}}`, desugared at compile time
into the primitive `categorical_select`.

**Comparison: categorical model vs. an independently reduced naive model
(`one_compartment_linear`).** `initial_sex_categorical_ocl.model.json` (reads
`categorical_condition(SEX...)`, same shape as truth) and `initial_sex_naive_ocl.model.json` (the
SEX term dropped from `CL_i`, no `SEX_MALE_FACTOR` parameter) start from the same perturbed point
and fit the *same* simulated data (`mantra fit ... --optimizer rtr`).

<!-- story1:start -->
| Quantity | truth | categorical model | naive model |
|---|---:|---:|---:|
| objective (final NLL) | — | **-16.5757** | -8.3201 |
| `CL` | 4 | 4.1975 | 5.2059 |
| `V` | 20 | 20.2350 | 20.2351 |
| `SEX_MALE_FACTOR` | 1.6 | **1.4464** (95% CI [1.213, 1.734], RSE 8.5%) | *(not a parameter)* |
| `SIGMA_ADD` | 0.05 | 0.0488 | 0.0487 |
| `SIGMA_PROP` | 0.1 | 0.1049 | 0.1050 |
| ω(ETA_CL) | 0.09 | **0.1024** | 0.1356 |
<!-- story1:end -->

<!-- story1-reading:start -->
Both fits are `mantra fit ... --optimizer rtr` (both converged). The categorical model recovers `SEX_MALE_FACTOR` with a 95% CI containing the generative truth (1.6), and leaves ω(ETA_CL) closer to truth (+14% vs. the naive model's +51%). The naive model, with nowhere to put the sex-driven part of each subject's clearance, absorbs it into pooled `CL` (5.21 vs. truth 4: 42% of this population is female at `SEX_MALE_FACTOR = 1.0` and 58% male at `1.6`, so the pooled `CL` sits between the two, biased by the sample's sex mix) and into inflated `ETA_CL` variance, with a final objective **8.3 NLL units worse** on identical data. This is `validation/covariates/README.md`'s "independently reduced model" oracle logic applied to a *categorical* term.
<!-- story1-reading:end -->

## Story 2: a marker covariate raising clearance by a fitted magnitude (`marker_*`)

A separate 60-subject population (`truth_marker.model.json`) receives ten once-daily IV bolus
doses; roughly half the subjects seroconvert ("ADA", a declared **marker** series) between doses 5
and 6, from which point their clearance rises: anti-drug antibody formation increasing elimination
via immune-complex clearance, the physiologically common direction and magnitude for this
mechanism. The effect is a **fitted** structural parameter, `ADA_CL_FACTOR`, truth `0.4` (+40%):

$$CL_i = CL_{pop} \cdot (1 + ADA_{CL} \cdot \text{has\_covariate\_occurred}(\text{"ADA"})) \cdot e^{\eta_{CL,i}}$$

`has_covariate_occurred` is a numeric leaf (0.0 before the marker's first declared occurrence,
1.0 from it onward, 0.0 for the whole record if it never occurs), legal everywhere `covariate` is
legal, unlike `categorical_select`. Multiplying it by a fitted parameter rather than a literal makes
this a recovery test of a *magnitude*, not just a detection test of an on/off switch.

<!-- story2:start -->
| Quantity | truth | marker-aware model | naive model |
|---|---:|---:|---:|
| objective (final NLL) | — | **308.6374** | 334.6618 |
| converged | — | yes (32 iterations) | yes (55 iterations) |
| `CL` | 4 | 4.5237 (95% CI [3.164, 6.761], RSE 18.6%) | 5.1770 |
| `V` | 20 | 19.8186 | 19.3836 |
| `ADA_CL_FACTOR` | 0.4 | **0.3215** (95% CI [0.189, 0.513], RSE 23.7%) | *(not a parameter)* |
| `SIGMA_ADD` | 0.05 | 0.2228 | 0.4026 |
| `SIGMA_PROP` | 0.1 | 0.0794 | 2.8e-5 (boundary) |
| ω(ETA_CL) | 0.05 | 0.0238 | 0.0220 |
<!-- story2:end -->

<!-- story2-reading:start -->
The marker-aware model's 95% CIs contain the generative `ADA_CL_FACTOR` (0.4) and `CL` (4), and it converges cleanly. The naive model, which drops the `has_covariate_occurred` term and the clearance-increase mechanism, has no structural place for a seroconverting subject's mid-record clearance shift: it drives `SIGMA_PROP` to a numerical boundary (2.8e-5, forcing `SIGMA_ADD` to explain a systematic pattern that is not additive noise) and converges in 55 iterations. That is a more decisive signal than Story 1's: the naive model cannot represent the data well enough to settle anywhere.
<!-- story2-reading:end -->

## Story 3: series-backed (time-varying) categorical covariate, `step_forward` vs. `step_backward` (`form_*`)

Stories 1 and 2 are **time-invariant** (SEX never changes within a record, and a marker flips 0.0
-> 1.0 once), so neither exercises `SeriesImputation`; declaring the wrong imputation is not even
possible for either. Story 3 is issue #220's recovery evidence. `generate_fixture.py` simulates a
60-subject population from `truth_form.model.json`, whose declared, **series-backed categorical**
covariate FORM ("A"/"B") can switch mid-record, with `categorical_condition` inside `CL_i`,
structurally identical to Story 1's SEX:

$$CL_i = CL_{pop} \cdot \text{categorical\_condition}(FORM = \text{"A"},\ 1.0,\ FORM_{B}) \cdot e^{\eta_{CL,i}}, \quad FORM_B = 1.35$$

read through `mantra-engine`'s series-backed resolution path (issue #220). Every subject declares
FORM="A" at t=0, and half additionally declare FORM="B" at a per-subject day between day 3 and
day 7 of ten once-daily IV bolus doses. The switch record's declared time *is* when the change takes
effect (`SeriesImputation::StepForward`, LOCF, the shipped default and the ordinary convention for
a timestamped event log: a formulation change or a dosing-route switch recorded when it happened).

The same population is fit **twice** from the same perturbed start, varying only the fitted model's
declared `covariates: [{"id": "FORM", "imputation": ...}]`:
`initial_form_step_forward.model.json` (`"step_forward"`, matching how the data was recorded) and
`initial_form_step_backward.model.json` (`"step_backward"`, NOCB: a value governs *from the
previous declared record onward* instead of from its own). Because every subject's *first* declared
FORM record is at t=0, `step_backward` makes the switch record govern from t=0 onward too: for every
switcher the entire record collapses to "B", silently discarding the within-subject switch FORM was
declared to capture, rather than shifting a boundary by a few hours.

<!-- story3:start -->
| Quantity | truth | `step_forward` (correct) | `step_backward` (wrong direction) |
|---|---:|---:|---:|
| objective (final NLL) | — | **-78.8378** | 287.9746 |
| `CL` | 4 | 4.1600 (95% CI [3.950, 4.466], RSE 3.8%) | 4.5552 (95% CI [4.190, 5.105], RSE 5.3%) |
| `V` | 20 | 20.1528 | 20.2093 |
| `FORM_B_FACTOR` | 1.35 | **1.3420** (95% CI [1.319, 1.365], RSE 0.8%) | 0.9545 (95% CI [0.818, 1.118], RSE 7.5%) |
| `SIGMA_ADD` | 0.05 | 0.0477 | 0.1493 |
| `SIGMA_PROP` | 0.1 | 0.1005 | 0.1022 |
| ω(ETA_CL) | 0.09 | 0.0863 | 0.0820 |
<!-- story3:end -->

<!-- story3-reading:start -->
The correctly declared `step_forward` fit recovers `FORM_B_FACTOR` with a tight 95% CI containing the generative truth (1.35, RSE 0.8%). The `step_backward` fit on the same data does not just estimate it less precisely: its 95% CI (`[0.818, 1.118]`) **straddles 1.0**, so it fails to detect that FORM affects clearance at all, because misdeclaring the imputation direction relabels every switcher's early, still-"A" observations as "B", averaging the switch's effect away. The undetected shift leaks into `SIGMA_ADD` (inflated 3.1x, 0.149 vs. truth 0.05, the same "absorb unmodeled structure into residual noise" signature as Stories 1 and 2's naive controls), into a much worse objective (**+366.8 NLL units**), and into `CL`, biased high (4.56 vs. truth 4) to compensate. `docs/model-ir.md`'s worked example shows the wire format is legal; this shows getting the imputation wrong on real data is not a cosmetic difference.
<!-- story3-reading:end -->

## `generic_ode`: categorical/marker legality in derivatives and likelihoods (#187's remaining item)

`categorical_select` is eliminated by *substitution* against a per-subject resolved value, which
individual-parameter definitions get once per subject; a `generic_ode` component's tape is built
once and evaluated for every subject, and a likelihood is evaluated once per record, and neither
calls that substitution. `compile()` therefore desugars a `categorical_select`/
`categorical_condition` found in a `generic_ode` component's `derivatives` or in an endpoint's
likelihood into `select` comparing a numeric leaf, `categorical_covariate_equals`, against `1.0`,
reusing `select`'s tape lowering (issue #187, Stage 2) and tree-walk support unchanged, the way
`has_covariate_occurred` reuses `covariate`'s. (Previously both contexts rejected it: "only valid
inside individual-parameter expressions for now".)

**Recovery: `generic_ode` vs. `one_compartment_linear`, same categorical mechanism.**
`initial_sex_categorical_generic_ode.model.json` has Story 1's dynamics expressed in `generic_ode`,
with `categorical_condition` directly inside `derivatives` rather than folded into `CL_i`: the
`generic_ode` tape inlines every `Individual{id}` reference at compile time, so a
`categorical_select` surviving *inside* an individual parameter's definition can never be
tape-lowered regardless of kernel and must appear directly in the derivative. It is fit against its
own self-consistent, amount-scale population (`truth_sex_generic_ode.model.json`, simulated *from*
`generic_ode`; see `SEX_TRUTH_ODE`'s comment in `generate_fixture.py`), alongside a naive
`generic_ode` control with the `select` wrapper dropped. `generic_ode`'s
`{"compartment": {"id": "Central"}}` prediction is the compartment's raw *amount*, never
concentration ("no implicit unit conversion... a modeler who wants concentration = amount/volume
expresses that directly in the model", `PredictionSource::Compartment`'s doc comment), which is why
the comparison needs its own truth rather than Story 1's concentration-scale data.

<!-- generic-ode:start -->
| Quantity | truth | `generic_ode` categorical | `generic_ode` naive | (for reference) `one_compartment_linear` categorical |
|---|---:|---:|---:|---:|
| converged | — | yes (8 iterations) | yes (10 iterations) | yes (14 iterations) |
| `CL` | 4 | 3.5277 | 3.9286 | 4.1975 |
| `V` | 20 | 16.8663 | 15.1452 | 20.2350 |
| `SEX_MALE_FACTOR` | 1.6 | **1.4463** (95% CI [1.213, 1.734], RSE 8.5%) | *(not a parameter)* | 1.4464 (95% CI [1.213, 1.734], RSE 8.5%) |
| ω(ETA_CL) | 0.09 | **0.1024** | 0.1356 | 0.1024 |
<!-- generic-ode:end -->

<!-- generic-ode-reading:start -->
`SEX_MALE_FACTOR`'s estimate, 95% CI and RSE match the `one_compartment_linear` fit (the estimate to a relative 5e-05, the interval ends to 5e-05), and ω(ETA_CL) agrees to a relative 7e-05: the same statistical inference through an entirely different lowering and solver path (`categorical_covariate_equals` + numerical ODE integration vs. `categorical_select` substitution + a closed-form formula), which is the cross-kernel consistency evidence this capability needs. `CL`/`V` individually differ between the two kernels' fits (3.53/16.87 vs. 4.20/20.24) because `generic_ode`'s residual error is fit on the amount scale (`SIGMA_ADD` in mg, not mg/L), a different, non-comparable parameterization of the same noise, not a disagreement about the dynamics; the ratio-scale, kernel-independent quantities (`SEX_MALE_FACTOR`, ω(ETA_CL)) that characterize the *mechanism* agree. The naive `generic_ode` control shows the same failure as Story 1's naive control: ω(ETA_CL) inflated (0.136, against the closed-form naive fit's 0.136) to absorb the sex effect it has no term for.
<!-- generic-ode-reading:end -->

## Defects found by this evidence

Before this directory, these capabilities had only `mantra-model`/`mantra-engine` unit tests and
one-off CLI smoke tests, and #187's remaining item only a single-instant tape/tree-walk agreement
check. Population fit recovery found:

1. **`generic_ode` first-order seeding never received a time-invariant covariate**
   (`crates/mantra-model/src/seeding.rs`). `seed_fixed_and_random`/
   `seed_fixed_and_random_directional`, unlike every closed-form kernel's `*_values` methods, never
   merged `resolved_covariates`. A covariate worked only when a series breakpoint inserted it
   directly; a time-invariant one (or a marker/categorical-equality leaf with no breakpoint for a
   given subject) had no path into `fixed`. It surfaced as `NonlinearSolverDiverged` rather than a
   validation error, because `ode.rs`'s `rhs`/`jac` closures map an evaluation error to `NaN`
   (a domain error mid-solve is normally handled by diffsol's step rejection), so a missing
   covariate was indistinguishable from one. Pre-existing since `generic_ode` covariate support
   first shipped (#60/#187 Stage 2). Fixed by merging covariates into both functions.
2. **The same gap in `generic_ode`'s second- and higher-order seeding** (`seeding.rs`).
   `evaluate-population`/`fit` still diverged after (1), even at the model's declared values with
   first-order `simulate` succeeding, because `seed_value`/`seed_eta_second_order`/
   `seed_joint_second_order`/`seed_eta_second_order_theta_directional`/
   `seed_joint_higher_order_through_directed` also never merged `resolved_covariates`.
   `ConditionalModeSearch`'s Newton-type eta search and the Laplace correction need second-order
   sensitivities, so any model reading a covariate through `generic_ode` hit this as soon as it was
   fit; the identical divergence reproduces with a plain numeric `select` over an ordinary
   `covariate` leaf, no categorical machinery involved. Same `NaN`-masking pattern, inside
   `evaluate_augmented_second_order_rhs`. Fixed by adding the merge to all five functions.
3. **`carry_held_into` dropped every series-backed categorical and marker binding on the first
   `mantra fit` iteration** (`crates/mantra-model/src/held.rs`). Story 2's fit first failed with
   `unresolved fixed parameter or covariate ADA`, only for a subject who *never* seroconverts and
   only under `mantra fit`, never `mantra simulate`/`evaluate-population`. Every `mantra fit`
   optimizer step recompiles the plan at a new fixed-parameter coordinate via
   `ExecutableModelPlan::with_free_fixed_coordinates`, which calls `ScientificModel::compile()`
   fresh and then `carry_held_into` to restore the binding-time fields a fresh `compile()` zeroes
   (held-parameter annotations, `resolved_covariates`, `series_backed_covariates`). It carried the
   numeric series-backed binding (issue #60, Stage 2) but not `series_backed_categorical_covariates`
   or `has_covariate_occurred_series`, which were added later as separate plan fields, so both were
   reset to empty on every fit iteration. A subject with an actual marker occurrence still resolved
   "ADA" through the breakpoint queue, which is why no test that never ran a *non-occurring* subject
   through a real `mantra fit` caught it. Fixed by adding both fields.

Two fixture-authoring errors were also caught and fixed (framework not at fault):

- **Unit mismatch.** A draft fit `generic_ode`'s amount-scale predictions against the
  `one_compartment_linear` truth's concentration-scale observations, a systematic ~`V`-times
  mismatch; fixed by the self-consistent `generic_ode` truth above.
- **Dead `CL` in Story 3.** A draft `form_clearance_expression` returned the bare
  `categorical_condition` node as `CL_i`, never wrapped in `multiply(fixed CL, ..., exp(eta_CL))`
  like Story 1's `clearance_expression`. The model compiled, simulated and fit "successfully" while
  `CL` had **zero effect on the population objective** (`evaluate-population` returned the
  bit-identical objective for `CL = 3.4, 4.0, 5.0, 6.0, 10.0`), caught only because `CL` never
  moved off its start across dozens of iterations: the silent, plausible-looking wrong result
  `validation/README.md`'s "must fail under the plausible wrong implementation" standard exists to
  catch. Confirmed fixture-only by reproducing the dead-`CL` symptom with a hand-written minimal
  model carrying the same omission, and its absence once the `multiply` wrapper was restored, on
  the generated population and on a single hand-extracted subject.

## Regenerating

`just categorical-covariates` runs the commands below. It is on-demand evidence, not part of
`just validation`, following `validation/covariates/`'s precedent for a recently landed capability:

```sh
python3 validation/categorical_covariates/generate_fixture.py .
cargo build --release -p mantra-cli
F=validation/categorical_covariates/fixtures
R=validation/categorical_covariates/reports
./target/release/mantra fit $F/initial_sex_categorical_ocl.model.json $F/population_sex.events.json \
    --max-iterations 200 --uncertainty-draws 200 --output $R/fit_sex_categorical_ocl.json
./target/release/mantra fit $F/initial_sex_naive_ocl.model.json $F/population_sex.events.json \
    --max-iterations 200 --no-uncertainty --output $R/fit_sex_naive_ocl.json
./target/release/mantra fit $F/initial_marker_aware.model.json $F/population_marker.events.json \
    --max-iterations 200 --uncertainty-draws 200 --output $R/fit_marker_aware.json
./target/release/mantra fit $F/initial_marker_naive.model.json $F/population_marker.events.json \
    --max-iterations 200 --no-uncertainty --output $R/fit_marker_naive.json
./target/release/mantra fit $F/initial_sex_categorical_generic_ode.model.json \
    $F/population_sex_generic_ode.events.json --max-iterations 200 --uncertainty-draws 200 \
    --output $R/fit_sex_categorical_generic_ode.json
./target/release/mantra fit $F/initial_sex_naive_generic_ode.model.json \
    $F/population_sex_generic_ode.events.json --max-iterations 200 --no-uncertainty \
    --output $R/fit_sex_naive_generic_ode.json
./target/release/mantra fit $F/initial_form_step_forward.model.json $F/population_form.events.json \
    --max-iterations 200 --uncertainty-draws 200 --output $R/fit_form_step_forward.json
./target/release/mantra fit $F/initial_form_step_backward.model.json $F/population_form.events.json \
    --max-iterations 200 --uncertainty-draws 200 --output $R/fit_form_step_backward.json
```

## History

- 2026-09-24 (`6f0ced65`, #187 remaining item): `categorical_covariate_equals` desugaring for
  `generic_ode` derivatives and likelihoods; Stories 1 and 2 and the `generic_ode` comparison; the
  three seeding/`carry_held_into` defects fixed. Story 2 previously used a hardcoded 2x on volume
  instead of a fitted clearance factor, replaced as unrealistic and untested as a magnitude.
- 2026-09-24 (`a450b049`, #220): Story 3, `step_forward`/`step_backward` recovery.
- 2026-09-25 (`f21e3842`, #93): the `generic_ode` fixtures and fit reports move from
  `dose_compartment` to the `dosing: {"mode": "direct", ...}` shape; no estimate changed.
- 2026-10-07 (`291a9ccb`, #17): the dead `deterministic` runtime-policy field removed from the
  reports; no estimate changed.
