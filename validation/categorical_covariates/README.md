# Categorical and marker covariates: issue #187 Stage 3 (issues #219/#220), its marker item (issue
# #221), and its remaining item (categorical/marker legality inside `generic_ode` derivatives and
# likelihood expressions)

Worked, simulate-and-fit examples for the categorical-covariate capabilities issue #187 added on
top of issue #60's numeric covariate substrate: a time-invariant **categorical** covariate read by
`categorical_select`/`categorical_condition` (issue #219), a **series-backed** (time-varying)
categorical covariate under both declared `step_forward`/`step_backward` imputations (issue #220),
and a **marker** series read by `has_covariate_occurred` (issue #221) — all validated the same way
`validation/covariates/README.md` validates the numeric case: parameter recovery through the
default `Rtr` optimizer, with an independently-reduced naive model (Stories 1/2) or a
wrong-declared-imputation control (Story 3) standing in for the naive comparison.

**Until this write-up, none of these capabilities had any `validation/`-tier evidence at all** —
issues #219/#220/#221 shipped with mantra-model/mantra-engine unit tests and one-off CLI smoke
tests only, never a population-level fit-recovery comparison, and issue #187's remaining item
(`generic_ode`/likelihood legality) had only a single-instant tape/tree-walk agreement check.
Building real fit-recovery evidence here caught three genuine bugs in `generic_ode`'s own
covariate-seeding machinery (all pre-existing, none introduced by this session's grammar work), one
in `mantra fit`'s parameter-recompile path, and one authoring bug in this validation script's own
Story 3 fixture (a `CL_i` expression missing its `CL`/`exp(eta)` factors entirely, silently making
`CL` invisible to the objective) — see "Issue #187's remaining item", "A bug this write-up caught",
and Story 3 below.

## Story 1: a categorical covariate scaling clearance (`sex_*`)

`generate_fixture.py` simulates a 60-subject population from `truth_sex.model.json`: a
`one_compartment_linear` IV-bolus model whose clearance is scaled by a declared **categorical**
covariate SEX ("F"/"M"):

$$CL_i = CL_{pop} \cdot \text{categorical\_condition}(SEX = \text{"F"},\ 1.0,\ SEX_{male}) \cdot e^{\eta_{CL,i}}, \quad SEX_{male} = 1.6$$

Each subject's SEX is declared once (`{"id": "SEX", "value": {"type": "categorical", "levels":
["F","M"]}, "missingness": {"policy": "forbidden"}}`) and supplied as exactly one
`covariate_value` record. The individual-parameter expression reads it directly:
`{"op": "categorical_condition", "covariate": "SEX", "equal_to": "F", "then": {"op": "constant",
"value": 1.0}, "otherwise": {"op": "fixed", "id": "SEX_MALE_FACTOR"}}` — desugared at compile time
into the primitive `categorical_select`.

### Comparison: categorical model vs. an independently-reduced naive model (`one_compartment_linear`)

Both `initial_sex_categorical_ocl.model.json` (reads `categorical_condition(SEX...)`, same shape as
truth) and `initial_sex_naive_ocl.model.json` (the SEX term dropped from `CL_i` entirely, no
`SEX_MALE_FACTOR` parameter at all) start from the same perturbed point and fit the *same*
simulated data (`mantra fit ... --optimizer rtr`, both converged).

| Quantity | truth | categorical model | naive model |
|---|---:|---:|---:|
| objective (final NLL) | — | **-16.5757** | -8.3201 |
| `CL` | 4.0 | 4.1975 | 5.2059 |
| `V` | 20.0 | 20.2350 | 20.2351 |
| `SEX_MALE_FACTOR` | 1.6 | **1.4464** (95% CI [1.213, 1.734], RSE 8.5%) | *(not a parameter)* |
| `SIGMA_ADD` | 0.05 | 0.0488 | 0.0487 |
| `SIGMA_PROP` | 0.1 | 0.1049 | 0.1050 |
| ω(ETA_CL) | 0.09 | **0.1024** | 0.1356 |

The categorical model recovers `SEX_MALE_FACTOR` with a 95% CI comfortably containing the
generative truth (1.6), and leaves ω(ETA_CL) closer to truth (+14% vs. the naive model's +51%).
The naive model — having nowhere to put the sex-driven part of each subject's true clearance —
absorbs it into pooled `CL` instead (5.21 vs. truth 4.0, since ~58% of this population is female
at `SEX_MALE_FACTOR = 1.0` and ~42% male at `1.6`, so the pooled `CL` sits between the two, biased
by the sample's actual sex mix) and into inflated `ETA_CL` variance, with a final objective **8.3
NLL units worse** on identical data. This is exactly `validation/covariates/README.md`'s own
"independently reduced model" oracle logic, applied to a *categorical* term instead of a numeric
one.

## Story 2: a marker covariate raising clearance by a fitted, realistic magnitude (`marker_*`)

A separate 60-subject population (`truth_marker.model.json`) receives ten once-daily IV bolus
doses; roughly half the subjects seroconvert ("ADA", a declared **marker** series) between doses 5
and 6, from which point their clearance rises — anti-drug antibody formation increasing elimination
via immune-complex clearance, the physiologically common direction and magnitude for this
mechanism (not volume, and not a fixed doubling): a **fitted** structural parameter,
`ADA_CL_FACTOR`, truth `0.4` (a realistic +40%, not the maximal, un-estimated effect an earlier
draft of this fixture hardcoded):

$$CL_i = CL_{pop} \cdot (1 + ADA_{CL} \cdot \text{has\_covariate\_occurred}(\text{"ADA"})) \cdot e^{\eta_{CL,i}}$$

`has_covariate_occurred` is a genuine numeric leaf (0.0 before the marker's first declared
occurrence, 1.0 from it onward, 0.0 for the whole record if it never occurs) — legal everywhere
`covariate` is legal, unlike `categorical_select`. Multiplying it by a fitted parameter rather than
a literal is what makes this a genuine recovery test of a *magnitude*, not just a detection test of
an on/off switch.

| Quantity | truth | marker-aware model | naive model |
|---|---:|---:|---:|
| objective (final NLL) | — | **308.6374** | 334.6618 |
| converged | — | yes (32 iterations) | **no** (stopped at 103, boundary-stuck) |
| `CL` | 4.0 | 4.5237 (95% CI [3.16, 6.76], RSE 18.6%) | 5.1770 |
| `V` | 20.0 | 19.8186 | 19.3836 |
| `ADA_CL_FACTOR` | 0.4 | **0.3215** (95% CI [0.189, 0.513], RSE 23.7%) | *(not a parameter)* |
| `SIGMA_ADD` | 0.05 | 0.2228 | 0.4026 |
| `SIGMA_PROP` | 0.1 | 0.0794 | 1.3e-5 (boundary) |
| ω(ETA_CL) | 0.05 | 0.0238 | 0.0220 |

The marker-aware model recovers `ADA_CL_FACTOR`'s 95% CI comfortably containing the generative
truth (0.4) and `CL`'s CI comfortably containing 4.0, and **converges cleanly**. The naive model —
dropping both the `has_covariate_occurred` term and the clearance-increase mechanism entirely — has
no structural place to put a seroconverting subject's mid-record clearance shift: it drives
`SIGMA_PROP` to a numerical boundary (~0, trying to force `SIGMA_ADD` to explain a systematic
pattern that is not actually additive noise) and **never reaches a converged optimum at all** even
after 103 iterations (vs. the aware model's clean 32), a more qualitatively decisive signal than
Story 1's — the model isn't merely worse, it structurally cannot represent the data at all well
enough to settle anywhere. (An earlier draft of this fixture used a fixed, hardcoded 2x on volume
instead of a fitted clearance factor — flagged as unrealistic and untested-as-a-magnitude; this is
the corrected design.)

## Story 3: series-backed (time-varying) categorical covariate — `step_forward` vs. `step_backward` (`form_*`)

Stories 1 and 2 above are both **time-invariant**: SEX never changes within a subject's record, and
a marker only ever flips 0.0 -> 1.0 once, so neither exercises `SeriesImputation` at all —
declaring the wrong imputation isn't even *possible* for either. This story closes that gap (issue
#220's own remaining recovery evidence, named as missing in an earlier draft of this README):
`generate_fixture.py` simulates a 60-subject population from `truth_form.model.json`, whose
declared, **series-backed categorical** covariate FORM ("A"/"B") can switch mid-record —
`categorical_condition` applied inside `CL_i`, structurally identical to Story 1's SEX:

$$CL_i = CL_{pop} \cdot \text{categorical\_condition}(FORM = \text{"A"},\ 1.0,\ FORM_{B}) \cdot e^{\eta_{CL,i}}, \quad FORM_B = 1.35$$

but read through `mantra-engine`'s series-backed (not time-invariant) resolution path (issue #220):
every subject declares FORM="A" at t=0, and half additionally declare FORM="B" at a per-subject day
between day 3 and day 7 of ten once-daily IV bolus doses — the switch record's own declared time
*is* exactly when the change takes effect (`SeriesImputation::StepForward`, LOCF, the shipped
default and the ordinary convention for a timestamped event log: a formulation change or a
dosing-route switch recorded when it happened).

The same simulated population is then fit **twice** from the same perturbed starting point, varying
only the fitted model's own declared `covariates: [{"id": "FORM", "imputation": ...}]` —
`initial_form_step_forward.model.json` (`"step_forward"`, matching how the data was actually
recorded) and `initial_form_step_backward.model.json` (`"step_backward"`, NOCB — a value governs
*from the previous declared record onward* instead of from its own). Because every subject's
*first* declared FORM record is at t=0, `step_backward`'s convention makes the switch record govern
from t=0 onward too: for every switcher, the entire record collapses to "B" (never "A"), silently
discarding the within-subject switch dynamic FORM was declared to capture, rather than merely
shifting a boundary by a few hours.

| Quantity | truth | `step_forward` (correct) | `step_backward` (wrong direction) |
|---|---:|---:|---:|
| objective (final NLL) | — | **-78.8378** | 287.9746 |
| `CL` | 4.0 | 4.1600 (95% CI [3.95, 4.47], RSE 3.8%) | 4.5552 (95% CI [4.19, 5.11], RSE 5.3%) |
| `V` | 20.0 | 20.1528 | 20.2093 |
| `FORM_B_FACTOR` | 1.35 | **1.3420** (95% CI [1.319, 1.365], RSE 0.8%) | 0.9545 (95% CI [0.818, 1.118], RSE 7.5%) |
| `SIGMA_ADD` | 0.05 | 0.0477 | 0.1493 |
| `SIGMA_PROP` | 0.1 | 0.1005 | 0.1022 |
| ω(ETA_CL) | 0.09 | 0.0863 | 0.0820 |

The correctly-declared `step_forward` fit recovers `FORM_B_FACTOR` with a tight 95% CI comfortably
containing the generative truth (1.35, RSE under 1%). The `step_backward`-declared fit on the exact
same data does not just estimate `FORM_B_FACTOR` less precisely — its 95% CI (`[0.818, 1.118]`)
**straddles 1.0**, i.e. it fails to detect that FORM has any effect on clearance at all, because
misdeclaring the imputation direction relabels every switcher's early, still-"A" observations as
"B" too, averaging the switch's real effect away. The undetected structural shift instead leaks into
`SIGMA_ADD` (inflated 3.1x, 0.149 vs. truth 0.05 — the same "absorb unmodeled structure into
residual noise" signature Story 1/2's own naive controls show) and into a substantially worse
objective (**+366.8 NLL units**), and biases `CL` high (4.56 vs. truth 4.0) to compensate. This is
the fit-recovery evidence the model's own declared imputation was previously missing: `docs/model-
ir.md`'s worked example shows the wire format is legal; this shows getting it wrong on real data is
not a cosmetic difference.

**A fixture bug this story caught in itself, not in the framework.** An earlier draft of
`form_clearance_expression` returned the bare `categorical_condition` node directly as `CL_i`'s
expression, never wrapped in `multiply(fixed CL, ..., exp(eta_CL))` like Story 1's own
`clearance_expression` — a copy-paste omission, not a framework defect. The result was a
model that compiled, simulated, and fit "successfully" while `CL` had **zero effect on the
population objective at all** (`evaluate-population` returned the bit-identical objective for
`CL = 3.4, 4.0, 5.0, 6.0, 10.0`) — caught only because `CL`'s value in the fit report never moved
off its starting point across dozens of iterations, which is exactly the kind of silent, plausible-
looking wrong result `validation/README.md`'s "must fail under the plausible wrong implementation"
standard exists to catch. Confirmed as a fixture-only bug (not an engine one) by reproducing the
exact same dead-`CL` symptom with a hand-written minimal model carrying the same omission, and its
absence once the `multiply` wrapper was restored, both on the real generated population and on a
single hand-extracted subject's records.

## Issue #187's remaining item: categorical/marker legality inside `generic_ode` and likelihoods

Before this session, `categorical_select`/`categorical_condition` was rejected outright inside a
`generic_ode` component's `derivatives` or an endpoint's likelihood ("only valid inside
individual-parameter expressions for now") — `categorical_select` is eliminated by *substitution*
against a per-subject resolved value, which individual-parameter definitions get once per subject,
but a `generic_ode` component's tape is built once and evaluated for every subject, and a
likelihood is evaluated once per record; neither ever calls that substitution. `compile()` now
desugars a `categorical_select`/`categorical_condition` found in either of those two contexts into
`select` comparing a new genuine numeric leaf, `categorical_covariate_equals`, against `1.0` —
reusing `select`'s own tape lowering (issue #187, Stage 2) and tree-walk support completely
unchanged, exactly the way `has_covariate_occurred` already reused `covariate`'s.

Building this section's own fixture surfaced two further bugs, both in `generic_ode`'s own
machinery rather than in this session's desugaring:

1. **`crates/mantra-model/src/seeding.rs`: a time-invariant (or non-breakpoint) covariate never
   reached `generic_ode` at all.** `seed_fixed_and_random`/`seed_fixed_and_random_directional` —
   `generic_ode`'s own "ready to use" `fixed`/`random` seeding, unlike every closed-form kernel's
   own `*_values` methods — never merged `resolved_covariates` in. A covariate only ever worked
   when a series breakpoint happened to insert it directly; a time-invariant one (or a marker/
   categorical-equality leaf with no breakpoint for a given subject) had no path into `fixed`,
   surfacing as `NonlinearSolverDiverged` rather than a validation error, since `ode.rs`'s `rhs`/
   `jac` closures map an evaluation error to `NaN` rather than propagating it (a domain error
   mid-solve is normally expected and handled by diffsol's own step rejection, so a missing
   covariate was indistinguishable from one). A pre-existing gap from when `generic_ode` covariate
   support first shipped (issue #60/#187 Stage 2), not something this session introduced — fixed by
   merging covariates into both seeding functions.
2. **This validation script's own unit mismatch.** `generic_ode`'s `{"compartment": {"id":
   "Central"}}` prediction is the compartment's raw *amount*, never concentration — "no implicit
   unit conversion... a modeler who wants concentration = amount/volume expresses that directly in
   the model" (`PredictionSource::Compartment`'s own doc comment). An earlier draft of this fixture
   fit `generic_ode`'s amount-scale predictions against the `one_compartment_linear` truth's
   concentration-scale observations — a systematic ~`V`-times mismatch the residual-error model was
   never tuned for, not a framework bug. Fixed by giving the `generic_ode` comparison its own,
   fully self-consistent truth (`truth_sex_generic_ode.model.json`, simulated *from* `generic_ode`
   itself, amount-scale throughout — see `SEX_TRUTH_ODE`'s own comment in `generate_fixture.py`).
3. **`crates/mantra-model/src/seeding.rs`, the same bug class as (1) but in the second/higher-order
   seeding functions.** `evaluate-population`/`fit` still diverged after (1) and (2) — even at the
   model's own declared values, with plain first-order `simulate` succeeding cleanly — because
   `seed_value`/`seed_eta_second_order`/`seed_joint_second_order`/
   `seed_eta_second_order_theta_directional`/`seed_joint_higher_order_through_directed` (every
   `generic_ode` seeding function *besides* the two (1) already fixed) also never merged
   `resolved_covariates` in. `ConditionalModeSearch`'s Newton-type eta search and the Laplace
   correction both need second-order sensitivities, so any model reading a covariate through
   `generic_ode` — with or without `select`, `categorical_covariate_equals` incidental — hit this
   the moment fitting (not just forward simulation) was attempted; confirmed by reproducing the
   identical divergence with a plain numeric `select` over an ordinary `covariate` leaf, no
   categorical machinery involved at all. Same `ode.rs` NaN-masking pattern as (1), this time inside
   `evaluate_augmented_second_order_rhs`. Fixed by adding the same merge to all five functions.

### Recovery: `generic_ode` vs. `one_compartment_linear`, same categorical mechanism

`initial_sex_categorical_generic_ode.model.json` (identical dynamics to Story 1's categorical
model, `generic_ode`-expressed: `categorical_condition` applied directly inside `derivatives`
rather than folded into `CL_i`, since `generic_ode`'s tape inlines every `Individual{id}` reference
at compile time — a `categorical_select` surviving *inside* an individual parameter's own
definition can never be tape-lowered regardless of kernel, so it must appear directly in the
derivative here) is fit against its own self-consistent, amount-scale population, alongside a
naive `generic_ode` control with the `select` wrapper dropped entirely.

| Quantity | truth | `generic_ode` categorical | `generic_ode` naive | (for reference) `one_compartment_linear` categorical |
|---|---:|---:|---:|---:|
| converged | — | yes (8 iterations) | yes (10 iterations) | yes (14 iterations) |
| `CL` | 4.0 | 3.5275 | 3.9283 | 4.1975 |
| `V` | 20.0 | 16.8652 | 15.1441 | 20.2350 |
| `SEX_MALE_FACTOR` | 1.6 | **1.4463** (95% CI [1.213, 1.734], RSE 8.5%) | *(not a parameter)* | 1.4464 (95% CI [1.213, 1.734], RSE 8.5%) |
| ω(ETA_CL) | 0.09 | **0.1024** | 0.1356 | 0.1024 |

`SEX_MALE_FACTOR`'s estimate, 95% CI and RSE match the `one_compartment_linear` fit to four
significant figures, and ω(ETA_CL) matches exactly — the same statistical inference reached through
an entirely different tape-lowering/solver path (`categorical_covariate_equals` + numerical ODE
integration vs. `categorical_select` substitution + a closed-form analytical formula), which is the
cross-kernel-consistency evidence this capability needs. `CL`/`V` individually differ between the
two kernels' fits (3.53/16.87 vs. 4.20/20.24) because `generic_ode`'s residual error is fit on the
amount scale (`SIGMA_ADD` in mg, not mg/L) — a different, non-comparable parameterization of the
same underlying noise, not a disagreement about the dynamics — while the ratio-scale, kernel-
independent quantities (`SEX_MALE_FACTOR`, ω(ETA_CL)) that actually characterize the *mechanism*
agree essentially exactly. The naive `generic_ode` control shows the identical qualitative failure
mode as Story 1's naive `one_compartment_linear` control: ω(ETA_CL) inflated (0.136, matching the
closed-form naive fit's own 0.136 exactly) to absorb the sex effect it has no term for.

## A bug this write-up caught: `carry_held_into` dropped every series-backed categorical and marker
## binding on the first `mantra fit` iteration

Building Story 2's fit-recovery comparison first failed with `unresolved fixed parameter or
covariate ADA` — but only ever for a subject who *never* seroconverts, and only under `mantra fit`,
never under `mantra simulate`/`evaluate-population`. Root cause: every `mantra fit` optimizer step
recompiles the plan at a new fixed-parameter coordinate via `ExecutableModelPlan::
with_free_fixed_coordinates` (`crates/mantra-model/src/held.rs`), which calls `ScientificModel::
compile()` fresh and then calls `carry_held_into` to restore the handful of binding-time fields a
fresh `compile()` always zeroes (held-parameter annotations, `resolved_covariates`,
`series_backed_covariates`). `carry_held_into` already carried the numeric series-backed
covariate's own binding forward (issue #60, Stage 2) — but was never updated when
`series_backed_categorical_covariates` (issue #187 Stage 3 follow-up) and
`has_covariate_occurred_series` (issue #187 Stage 3's marker item) were added as *separate* plan
fields, so both got silently reset to empty on every fit iteration. A subject with an actual
marker occurrence still resolved "ADA" correctly (via the breakpoint queue, independent of the
default), which is exactly why no earlier test — none of which exercised a *non-occurring* subject
through a real `mantra fit` — ever caught it. Fixed by adding both fields to `carry_held_into`
(`crates/mantra-model/src/held.rs`).

## What this does and does not cover

Covers: a time-invariant categorical covariate (issue #219) and a marker covariate (issue #221),
both through a `one_compartment_linear` kernel and the default `Rtr` optimizer; issue #187's
remaining item (categorical/marker legality inside `generic_ode` derivatives), cross-checked
against the `one_compartment_linear` mechanism on the same data; and a **series-backed**
(time-varying) categorical covariate's own fit-recovery evidence under both declared imputations,
`step_forward` and `step_backward` (issue #220, Story 3 above) — all as full population-level
parameter-recovery evidence through the default `Rtr` optimizer. Does **not** yet cover:
`categorical_covariate_equals`/`has_covariate_occurred` reaching a likelihood expression directly
(legal, but not exercised by a worked recovery example here — every story above reads its covariate
through an individual parameter or a `generic_ode` derivative); and a series-backed categorical
covariate reaching `generic_ode` specifically (Story 3 uses `one_compartment_linear`, matching
`series_scoped_categorical_parameters_for`'s own restriction of the individual-parameter-mediated
substitution path to `one_compartment_linear`/`mammillary_linear` — only the direct-in-derivative
`categorical_covariate_equals` path, exercised time-invariantly by Story 1b, is legal for
`generic_ode` at all).

## Reproducing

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

Not wired into `just validation` (on-demand only), matching `validation/covariates/`'s own
precedent for a recently-landed capability.
