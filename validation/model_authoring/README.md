# Model authoring: committed fixtures rebuilt by `mantra model` (issue #59)

`mantra model` is the command surface over a model package (`docs/model-authoring.md`): every
edit applies a typed operation of `mantra-authoring`'s vocabulary — the one `mantra project
transform` records — to the file, rewrites it and reports the diff and the compile status, and an
expression is written as text that is parsed into the typed graph at the command boundary and
printed back by `show`. This study is the evidence that the surface reproduces the repository's
own models: four committed fixtures are rebuilt from nothing (`mantra model new` with no template)
by commands alone, and each rebuilt package is held to the committed fixture's semantic hash. The
text typed for every expression is what `mantra model show --format json` prints for the fixture,
so each transcript is also the printer's output read back, and the last claim per fixture sets
every individual parameter's expression to its own printed text and requires the refusal of a
no-op — the only outcome an exact re-parse gives.

The fixtures: the one-compartment oral model (`fixtures/one_compartment_oral.model.json`), a
covariate model (`CL * (WT / 70.0) * exp(ETA_CL)`), a Michaelis–Menten `generic_ode` written as
derivative text, and the two-endpoint parent–metabolite matrix-exponential model with eight
transfers. `validation/scripts/model_authoring.py` runs every commit under `just validation`;
`render_model_authoring.py` renders this page from its report.

## Summary

<!-- summary:start -->
| Fixture | Commands | Semantic hash (rebuilt = committed) |
|---|---:|---|
| `fixtures/one_compartment_oral.model.json` | 20 | `0b1283cddfbd40ca…` |
| `validation/basic/fixtures/simple_covariate.model.json` | 14 | `9e2140b165b1cd4a…` |
| `fixtures/one_compartment_iv_bolus_michaelis_menten.model.json` | 14 | `8aef5daab1dbaee8…` |
| `validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.model.json` | 46 | `308577365eb1d374…` |
<!-- summary:end -->

## Claims

<!-- claims:start -->
| Fixture | Claim | Result |
|---|---|---|
| `fixtures/one_compartment_oral.model.json` | the rebuilt model compiles | holds |
| `fixtures/one_compartment_oral.model.json` | its semantic hash is the committed fixture's | holds |
| `fixtures/one_compartment_oral.model.json` | the last edit's report carries the same hash | holds |
| `fixtures/one_compartment_oral.model.json` | `show` of the rebuilt model is `show` of the fixture | holds |
| `fixtures/one_compartment_oral.model.json` | every individual parameter's printed expression re-parses to exactly itself (a no-op edit) | holds |
| `validation/basic/fixtures/simple_covariate.model.json` | the rebuilt model compiles | holds |
| `validation/basic/fixtures/simple_covariate.model.json` | its semantic hash is the committed fixture's | holds |
| `validation/basic/fixtures/simple_covariate.model.json` | the last edit's report carries the same hash | holds |
| `validation/basic/fixtures/simple_covariate.model.json` | `show` of the rebuilt model is `show` of the fixture | holds |
| `validation/basic/fixtures/simple_covariate.model.json` | every individual parameter's printed expression re-parses to exactly itself (a no-op edit) | holds |
| `fixtures/one_compartment_iv_bolus_michaelis_menten.model.json` | the rebuilt model compiles | holds |
| `fixtures/one_compartment_iv_bolus_michaelis_menten.model.json` | its semantic hash is the committed fixture's | holds |
| `fixtures/one_compartment_iv_bolus_michaelis_menten.model.json` | the last edit's report carries the same hash | holds |
| `fixtures/one_compartment_iv_bolus_michaelis_menten.model.json` | `show` of the rebuilt model is `show` of the fixture | holds |
| `fixtures/one_compartment_iv_bolus_michaelis_menten.model.json` | every individual parameter's printed expression re-parses to exactly itself (a no-op edit) | holds |
| `validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.model.json` | the rebuilt model compiles | holds |
| `validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.model.json` | its semantic hash is the committed fixture's | holds |
| `validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.model.json` | the last edit's report carries the same hash | holds |
| `validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.model.json` | `show` of the rebuilt model is `show` of the fixture | holds |
| `validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.model.json` | every individual parameter's printed expression re-parses to exactly itself (a no-op edit) | holds |
<!-- claims:end -->

## Authoring UX (issue #336)

The same script holds the five behaviours issue #336 added to the command surface
(`docs/model-authoring.md`). This is scripted evidence of what the tool does; it is **not** a
study of authors. The issue's moderated study with experienced NONMEM, nlmixr2 and Pumas users
was left out by the owner's decision, so nothing here says whether authors are faster, make fewer
mistakes, or are misled by the new summaries.

**Edits.** Each fixture is rebuilt a second time with the macros (`add-structural`,
`--new-residual`) wherever a declaration is exactly one and writing it by macro keeps the
fixture's declaration order (the semantic hash reads the order of the parameter, effect and
individual-parameter lists), and by its own leaf elsewhere. Edits are counted after `mantra model
new`. The covariate model's one eligible parameter comes after a parameter whose expression is not
a named form, so no macro applies there and the count falls only by the residual declaration.

<!-- ux-edits:start -->
| Fixture | Edits, granular leaves | Edits, with macros | Macros used |
|---|---:|---:|---:|
| `fixtures/one_compartment_oral.model.json` | 14 | 6 | 3 |
| `validation/basic/fixtures/simple_covariate.model.json` | 8 | 7 | 0 |
| `fixtures/one_compartment_iv_bolus_michaelis_menten.model.json` | 8 | 4 | 2 |
| `validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.model.json` | 40 | 25 | 12 |
<!-- ux-edits:end -->

The oral one-compartment model with macros:

<!-- ux-transcript:start -->
```text
mantra model new '$SCRATCH/one_compartment_oral.macro.model.json' --id oral-one-compartment
mantra model add-structural '$SCRATCH/one_compartment_oral.macro.model.json' CL 4.0 --unit 'L/h' --domain positive --individual CL_i --mapping exponential --effect ETA_CL --block IIV --variance 0.09
mantra model add-structural '$SCRATCH/one_compartment_oral.macro.model.json' V 20.0 --unit L --domain positive --individual V_i --mapping exponential --effect ETA_V --block IIV --variance 0.09
mantra model add-structural '$SCRATCH/one_compartment_oral.macro.model.json' Ka 1.2 --unit '1/h' --domain positive --individual Ka_i --mapping exponential --effect ETA_KA --block IIV --variance 0.16
mantra model set-covariance '$SCRATCH/one_compartment_oral.macro.model.json' ETA_CL ETA_V 0.01
mantra model add-component '$SCRATCH/one_compartment_oral.macro.model.json' one_compartment_linear PK --set administration=extravascular_first_order --set clearance=CL_i --set volume=V_i --set absorption_rate=Ka_i
mantra model add-endpoint '$SCRATCH/one_compartment_oral.macro.model.json' DV --component PK --prediction central_concentration --likelihood combined_normal --new-residual 'sigma_add=SIGMA_ADD=0.05:mg/L:nonnegative' --new-residual sigma_prop=SIGMA_PROP=0.1:1:nonnegative
```
<!-- ux-transcript:end -->

**Claims.** A macro build is held to the committed fixture's hash, to the granular build's
`show`, and to a third file written by replaying every report's `operations` with `mantra model
apply`, byte for byte: a macro is its expansion.

<!-- ux-claims:start -->
| Part | Claim | Result |
|---|---|---|
| macros, `fixtures/one_compartment_oral.model.json` | the macro build compiles and is ready | holds |
| macros, `fixtures/one_compartment_oral.model.json` | replaying every report's `operations` writes the same bytes as the macros did | holds |
| macros, `fixtures/one_compartment_oral.model.json` | the report's `result_digest` is the SHA-256 of the file written | holds |
| macros, `fixtures/one_compartment_oral.model.json` | its semantic hash is the committed fixture's and the granular build's | holds |
| macros, `fixtures/one_compartment_oral.model.json` | `show` of the macro build is `show` of the granular build | holds |
| macros, `validation/basic/fixtures/simple_covariate.model.json` | the macro build compiles and is ready | holds |
| macros, `validation/basic/fixtures/simple_covariate.model.json` | replaying every report's `operations` writes the same bytes as the macros did | holds |
| macros, `validation/basic/fixtures/simple_covariate.model.json` | the report's `result_digest` is the SHA-256 of the file written | holds |
| macros, `validation/basic/fixtures/simple_covariate.model.json` | its semantic hash is the committed fixture's and the granular build's | holds |
| macros, `validation/basic/fixtures/simple_covariate.model.json` | `show` of the macro build is `show` of the granular build | holds |
| macros, `fixtures/one_compartment_iv_bolus_michaelis_menten.model.json` | the macro build compiles and is ready | holds |
| macros, `fixtures/one_compartment_iv_bolus_michaelis_menten.model.json` | replaying every report's `operations` writes the same bytes as the macros did | holds |
| macros, `fixtures/one_compartment_iv_bolus_michaelis_menten.model.json` | the report's `result_digest` is the SHA-256 of the file written | holds |
| macros, `fixtures/one_compartment_iv_bolus_michaelis_menten.model.json` | its semantic hash is the committed fixture's and the granular build's | holds |
| macros, `fixtures/one_compartment_iv_bolus_michaelis_menten.model.json` | `show` of the macro build is `show` of the granular build | holds |
| macros, `validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.model.json` | the macro build compiles and is ready | holds |
| macros, `validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.model.json` | replaying every report's `operations` writes the same bytes as the macros did | holds |
| macros, `validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.model.json` | the report's `result_digest` is the SHA-256 of the file written | holds |
| macros, `validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.model.json` | its semantic hash is the committed fixture's and the granular build's | holds |
| macros, `validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.model.json` | `show` of the macro build is `show` of the granular build | holds |
| exit contract | an edit that applies exits 0 while its result does not compile | holds |
| exit contract | its report says the model is not ready and lists every missing declaration | holds |
| exit contract | `--require compiles` exits 1, prints no report and writes nothing | holds |
| exit contract | `check` exits 1 on the draft and `status` exits 0 with the same status | holds |
| exit contract | `--summary` is on stderr alone; without it stderr is empty and stdout is one JSON document | holds |
| batch and preview | leaves appended to a batch leave the model byte for byte | holds |
| batch and preview | a preview writes nothing and reports each operation's effect on the status | holds |
| batch and preview | a commit under another digest is refused and writes nothing | holds |
| batch and preview | the commit under the preview's digest writes exactly the previewed package | holds |
| batch and preview | a list whose second operation fails names it and leaves the file byte for byte | holds |
| intent review | each parameter says the scale a fit steps it on and its start there | holds |
| intent review | a box in the model's units is shown on both scales, an open side as open | holds |
| intent review | every variance is reported as a variance with its standard deviation, every covariance with its correlation | holds |
| intent review | each effect's entry is recognized by structure | holds |
| intent review | each residual parameter carries the scale its likelihood reads it on | holds |
| intent review | without events a covariate requires binding and no data section is written | holds |
| intent review | with events that declare it the covariate is declared, the checks pass and the model is evaluated | holds |
| intent review | with events that do not, it is refused by name and nothing is evaluated | holds |
| intent review | record states are counted apart, and the evaluation is `mantra simulate`'s own predictions | holds |
| explain | each of the 7 component and 23 likelihood kinds has an example whose operations compile under `--require compiles` | holds |
| variance or SD | `--sd 0.3` stores variance 0.09, `--variance 0.3` stores 0.3, and the review of the latter reads sd 0.547723 | holds |
<!-- ux-claims:end -->

**Mistakes.** The five kinds of mistake the issue's acceptance names, each as the tool reports
it: the path, the value found, what is allowed where that is finite, and a repair. None of them
changed the model file.

<!-- ux-mistakes:start -->
| Mistake | Outcome | What the tool says | Result |
|---|---|---|---|
| a missing field | refused, exit 1, nothing written | Error: component kind `one_compartment_linear` is not complete: missing field `volume`; it requires `clearance`, `volume` and may take `absorption_rate`, `administration`, `initial_state`, `routes`<br>  scientific_model.components[id=PK].volume: `one_compartment_linear` requires `volume` (string, the id of a declared individual_parameter); see `mantra model explain component one_compartment_linear` | holds |
| an invalid enumeration word | refused, exit 1, nothing written | Error: component kind `one_compartment_linear` is not complete: unknown variant `oral`, expected one of `iv_bolus`, `infusion`, `extravascular_first_order`, `oral_first_order`; it requires `clearance`, `volume` and may take `absorption_rate`, `administration`, `initial_state`, `routes`<br>  scientific_model.components[id=PK].administration: `oral` is not allowed for `administration` of `one_compartment_linear`; found "oral"; allowed: iv_bolus, infusion, extravascular_first_order; see `mantra model explain component one_compartment_linear` | holds |
| an undeclared identifier in an expression | refused, exit 1, nothing written | Error: expression `CL * exp(ETA_CLX)`: column 10: `ETA_CLX` is not declared as a population parameter, random effect, individual parameter, covariate or state; write `covariate(ETA_CLX)` to read it as data, or declare it first | holds |
| an undeclared identifier in a slot | reported in `status` | {"code": "undeclared_individual", "path": "scientific_model.components[id=PK].clearance", "message": "`CLX_i` is read here and is no declared individual parameter", "found": "CLX_i", "allowed": ["CL_i", "Ka_i", "V_i"], "repair": "mantra model add-individual $SCRATCH/mistakes.model.json CLX_i --unit UNIT --expression EXPRESSION"} | holds |
| a unit mismatch | reported in `status` | {"code": "compiler", "path": "scientific_model.individual_parameters[id=CL_i]", "message": "validation error: unit check, individual parameter CL_i: declared L^3·T^-1 (scale 2.7777777777777787e-7) but the expression has L^3 (scale 1.0000000000000002e-3)", "repair": "mantra model set-expression $SCRATCH/mistakes.model.json CL_i --expression EXPRESSION", "operation": 1} | holds |
| a mutually inconsistent set | refused, exit 1, nothing written | Error: `--variance 0.09` and `--sd 0.3` were both given; a random effect's spread is stated once, as a variance or as a standard deviation (allowed: one of --variance, --sd) | holds |
<!-- ux-mistakes:end -->

`reports/review_oral.json` and `reports/review_covariate_events.json` are two reviews as written
(`mantra.model-review/v1alpha2`, issue #407), validated against `schemas/model-review.schema.json`
by `just schemas-check`. `fixtures/v1alpha1/review_oral.json` is the last v1alpha1 review, kept to
validate the read-only legacy schema (`schemas/model-review-v1alpha1.schema.json`).

## Transcripts

<!-- transcripts:start -->
#### `fixtures/one_compartment_oral.model.json`

```text
mantra model show 'fixtures/one_compartment_oral.model.json' --format json
mantra model new '$SCRATCH/one_compartment_oral.rebuilt.model.json' --id oral-one-compartment
mantra model add-parameter '$SCRATCH/one_compartment_oral.rebuilt.model.json' CL 4.0 --unit 'L/h' --domain positive --role structural
mantra model add-parameter '$SCRATCH/one_compartment_oral.rebuilt.model.json' V 20.0 --unit L --domain positive --role structural
mantra model add-parameter '$SCRATCH/one_compartment_oral.rebuilt.model.json' Ka 1.2 --unit '1/h' --domain positive --role structural
mantra model add-parameter '$SCRATCH/one_compartment_oral.rebuilt.model.json' SIGMA_ADD 0.05 --unit 'mg/L' --domain nonnegative --role residual
mantra model add-parameter '$SCRATCH/one_compartment_oral.rebuilt.model.json' SIGMA_PROP 0.1 --unit 1 --domain nonnegative --role residual
mantra model add-effect '$SCRATCH/one_compartment_oral.rebuilt.model.json' ETA_CL --block IIV --variance 0.09
mantra model add-effect '$SCRATCH/one_compartment_oral.rebuilt.model.json' ETA_V --block IIV --variance 0.09
mantra model add-effect '$SCRATCH/one_compartment_oral.rebuilt.model.json' ETA_KA --block IIV --variance 0.16
mantra model set-covariance '$SCRATCH/one_compartment_oral.rebuilt.model.json' ETA_CL ETA_V 0.01
mantra model add-individual '$SCRATCH/one_compartment_oral.rebuilt.model.json' CL_i --unit 'L/h' --expression 'CL * exp(ETA_CL)'
mantra model add-individual '$SCRATCH/one_compartment_oral.rebuilt.model.json' V_i --unit L --expression 'V * exp(ETA_V)'
mantra model add-individual '$SCRATCH/one_compartment_oral.rebuilt.model.json' Ka_i --unit '1/h' --expression 'Ka * exp(ETA_KA)'
mantra model add-component '$SCRATCH/one_compartment_oral.rebuilt.model.json' one_compartment_linear PK --set administration=extravascular_first_order --set clearance=CL_i --set volume=V_i --set absorption_rate=Ka_i
mantra model add-endpoint '$SCRATCH/one_compartment_oral.rebuilt.model.json' DV --component PK --prediction central_concentration --likelihood combined_normal --residual sigma_add=SIGMA_ADD --residual sigma_prop=SIGMA_PROP
mantra model check '$SCRATCH/one_compartment_oral.rebuilt.model.json'
mantra inspect-model 'fixtures/one_compartment_oral.model.json'
mantra model show '$SCRATCH/one_compartment_oral.rebuilt.model.json'
mantra model show 'fixtures/one_compartment_oral.model.json'
```

`mantra model show` of the rebuilt model (identical to the fixture's):

```text
model oral-one-compartment (mantra.model-package/v1alpha5)
compiles: yes
semantic hash: 0b1283cddfbd40ca7e1e6af1db24ca3fb6d5887995dac9872a9fff8463876285

parameters (5)
  CL          4.0   L/h   positive     structural
  V           20.0  L     positive     structural
  Ka          1.2   1/h   positive     structural
  SIGMA_ADD   0.05  mg/L  nonnegative  residual
  SIGMA_PROP  0.1   1     nonnegative  residual

random effects (1 blocks)
  IIV (subject): ETA_CL ETA_V ETA_KA
    covariance:
      0.09  0.01  0.0
      0.01  0.09  0.0
      0.0   0.0   0.16

individual parameters (3)
  CL_i = CL * exp(ETA_CL)  [L/h]
  V_i = V * exp(ETA_V)  [L]
  Ka_i = Ka * exp(ETA_KA)  [1/h]

components (1)
  PK: one_compartment_linear
    absorption_rate = Ka_i
    administration = extravascular_first_order
    clearance = CL_i
    volume = V_i

endpoints (1)
  DV: PK central_concentration — combined_normal(sigma_add = SIGMA_ADD, sigma_prop = SIGMA_PROP)
```

#### `validation/basic/fixtures/simple_covariate.model.json`

```text
mantra model show 'validation/basic/fixtures/simple_covariate.model.json' --format json
mantra model new '$SCRATCH/simple_covariate.rebuilt.model.json' --id simple-covariate
mantra model add-parameter '$SCRATCH/simple_covariate.rebuilt.model.json' CL 4.0 --unit 'L/h' --domain positive --role structural
mantra model add-parameter '$SCRATCH/simple_covariate.rebuilt.model.json' V 20.0 --unit L --domain positive --role structural
mantra model add-parameter '$SCRATCH/simple_covariate.rebuilt.model.json' SIGMA_ADD 0.1 --unit 'mg/L' --domain nonnegative --role residual
mantra model add-effect '$SCRATCH/simple_covariate.rebuilt.model.json' ETA_CL --block IIV --variance 0.09
mantra model add-individual '$SCRATCH/simple_covariate.rebuilt.model.json' CL_i --unit 'L/h' --expression 'CL * (covariate(WT) / 70.0) * exp(ETA_CL)'
mantra model add-individual '$SCRATCH/simple_covariate.rebuilt.model.json' V_i --unit L --expression V
mantra model add-component '$SCRATCH/simple_covariate.rebuilt.model.json' one_compartment_linear PK --set administration=iv_bolus --set clearance=CL_i --set volume=V_i
mantra model add-endpoint '$SCRATCH/simple_covariate.rebuilt.model.json' DV --component PK --prediction central_concentration --likelihood additive_normal --residual sigma_add=SIGMA_ADD
mantra model check '$SCRATCH/simple_covariate.rebuilt.model.json'
mantra inspect-model 'validation/basic/fixtures/simple_covariate.model.json'
mantra model show '$SCRATCH/simple_covariate.rebuilt.model.json'
mantra model show 'validation/basic/fixtures/simple_covariate.model.json'
```

`mantra model show` of the rebuilt model (identical to the fixture's):

```text
model simple-covariate (mantra.model-package/v1alpha5)
compiles: yes
semantic hash: 9e2140b165b1cd4a8879dbaffb832819c9a51c5e63bd6e230e1dd01dc0e1d76f

parameters (3)
  CL         4.0   L/h   positive     structural
  V          20.0  L     positive     structural
  SIGMA_ADD  0.1   mg/L  nonnegative  residual

random effects (1 blocks)
  IIV (subject): ETA_CL
    covariance:
      0.09

individual parameters (2)
  CL_i = CL * (WT / 70.0) * exp(ETA_CL)  [L/h]
  V_i = V  [L]

components (1)
  PK: one_compartment_linear
    absorption_rate = -
    administration = iv_bolus
    clearance = CL_i
    volume = V_i

endpoints (1)
  DV: PK central_concentration — additive_normal(sigma_add = SIGMA_ADD)
```

#### `fixtures/one_compartment_iv_bolus_michaelis_menten.model.json`

```text
mantra model show 'fixtures/one_compartment_iv_bolus_michaelis_menten.model.json' --format json
mantra model new '$SCRATCH/one_compartment_iv_bolus_michaelis_menten.rebuilt.model.json' --id one-compartment-iv-bolus-michaelis-menten-generic-ode
mantra model add-parameter '$SCRATCH/one_compartment_iv_bolus_michaelis_menten.rebuilt.model.json' VMAX 40.0 --unit 'mg/h' --domain positive --role structural
mantra model add-parameter '$SCRATCH/one_compartment_iv_bolus_michaelis_menten.rebuilt.model.json' KM 80.0 --unit mg --domain positive --role structural
mantra model add-parameter '$SCRATCH/one_compartment_iv_bolus_michaelis_menten.rebuilt.model.json' SIGMA_ADD 0.5 --unit mg --domain nonnegative --role residual
mantra model add-effect '$SCRATCH/one_compartment_iv_bolus_michaelis_menten.rebuilt.model.json' ETA_VMAX --block IIV --variance 0.09
mantra model add-individual '$SCRATCH/one_compartment_iv_bolus_michaelis_menten.rebuilt.model.json' Vmax_i --unit 'mg/h' --expression 'VMAX * exp(ETA_VMAX)'
mantra model add-individual '$SCRATCH/one_compartment_iv_bolus_michaelis_menten.rebuilt.model.json' Km_i --unit mg --expression KM
mantra model add-component '$SCRATCH/one_compartment_iv_bolus_michaelis_menten.rebuilt.model.json' generic_ode PK --set 'dosing={"mode":"direct","dose_compartment":"Central"}' --state Central --derivative 'Central=-(Vmax_i * Central / (Km_i + Central))'
mantra model add-endpoint '$SCRATCH/one_compartment_iv_bolus_michaelis_menten.rebuilt.model.json' DV --component PK --prediction compartment=Central --likelihood additive_normal --residual sigma_add=SIGMA_ADD
mantra model check '$SCRATCH/one_compartment_iv_bolus_michaelis_menten.rebuilt.model.json'
mantra inspect-model 'fixtures/one_compartment_iv_bolus_michaelis_menten.model.json'
mantra model show '$SCRATCH/one_compartment_iv_bolus_michaelis_menten.rebuilt.model.json'
mantra model show 'fixtures/one_compartment_iv_bolus_michaelis_menten.model.json'
```

`mantra model show` of the rebuilt model (identical to the fixture's):

```text
model one-compartment-iv-bolus-michaelis-menten-generic-ode (mantra.model-package/v1alpha5)
compiles: yes
semantic hash: 8aef5daab1dbaee85b32c82d3c2f5af1b14d48fcf2c4b37e084771137147bcf2

parameters (3)
  VMAX       40.0  mg/h  positive     structural
  KM         80.0  mg    positive     structural
  SIGMA_ADD  0.5   mg    nonnegative  residual

random effects (1 blocks)
  IIV (subject): ETA_VMAX
    covariance:
      0.09

individual parameters (2)
  Vmax_i = VMAX * exp(ETA_VMAX)  [mg/h]
  Km_i = KM  [mg]

components (1)
  PK: generic_ode
    states: Central
    d(Central)/dt = -(Vmax_i * Central / (Km_i + Central))
    dosing = {"dose_compartment":"Central","mode":"direct"}

endpoints (1)
  DV: PK compartment=Central — additive_normal(sigma_add = SIGMA_ADD)
```

#### `validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.model.json`

```text
mantra model show 'validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.model.json' --format json
mantra model new '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' --id parent-metabolite-two-endpoint
mantra model add-parameter '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' KA 2.5 --unit '1/h' --domain positive --role structural
mantra model add-parameter '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' CL_RENAL 0.8 --unit 'L/h' --domain positive --role structural
mantra model add-parameter '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' V_PARENT 20.0 --unit L --domain positive --role structural
mantra model add-parameter '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' Q_TISSUE 2.0 --unit 'L/h' --domain positive --role structural
mantra model add-parameter '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' V_TISSUE 40.0 --unit L --domain positive --role structural
mantra model add-parameter '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' CL_HEPATIC 30.0 --unit 'L/h' --domain positive --role structural
mantra model add-parameter '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' K_BILIARY 0.5 --unit '1/h' --domain positive --role structural
mantra model add-parameter '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' K_GALLBLADDER 0.4 --unit '1/h' --domain positive --role structural
mantra model add-parameter '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' K_EHC 0.6 --unit '1/h' --domain positive --role structural
mantra model add-parameter '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' K_MET 0.3 --unit '1/h' --domain positive --role structural
mantra model add-parameter '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' CL_MET 4.0 --unit 'L/h' --domain positive --role structural
mantra model add-parameter '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' V_MET 20.0 --unit L --domain positive --role structural
mantra model add-parameter '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' SIGMA_ADD 0.5 --unit mg --domain nonnegative --role residual
mantra model add-parameter '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' SIGMA_MET 0.3 --unit mg --domain nonnegative --role residual
mantra model add-effect '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' ETA_CL_RENAL --block IIV --variance 0.04
mantra model add-individual '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' KA_i --unit '1/h' --expression KA
mantra model add-individual '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' CL_RENAL_i --unit 'L/h' --expression 'CL_RENAL * exp(ETA_CL_RENAL)'
mantra model add-individual '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' V_PARENT_i --unit L --expression V_PARENT
mantra model add-individual '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' Q_TISSUE_i --unit 'L/h' --expression Q_TISSUE
mantra model add-individual '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' V_TISSUE_i --unit L --expression V_TISSUE
mantra model add-individual '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' CL_HEPATIC_i --unit 'L/h' --expression CL_HEPATIC
mantra model add-individual '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' K_BILIARY_i --unit '1/h' --expression K_BILIARY
mantra model add-individual '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' K_GALLBLADDER_i --unit '1/h' --expression K_GALLBLADDER
mantra model add-individual '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' K_EHC_i --unit '1/h' --expression K_EHC
mantra model add-individual '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' K_MET_i --unit '1/h' --expression K_MET
mantra model add-individual '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' CL_MET_i --unit 'L/h' --expression CL_MET
mantra model add-individual '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' V_MET_i --unit L --expression V_MET
mantra model add-individual '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' k_a --unit '1/h' --expression KA_i
mantra model add-individual '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' k_el_p --unit '1/h' --expression 'CL_RENAL_i / V_PARENT_i'
mantra model add-individual '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' k_dist_p --unit '1/h' --expression 'Q_TISSUE_i / V_PARENT_i'
mantra model add-individual '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' k_redist_p --unit '1/h' --expression 'Q_TISSUE_i / V_TISSUE_i'
mantra model add-individual '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' k_hep --unit '1/h' --expression 'CL_HEPATIC_i / V_PARENT_i'
mantra model add-individual '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' k_biliary --unit '1/h' --expression K_BILIARY_i
mantra model add-individual '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' k_gallbladder --unit '1/h' --expression K_GALLBLADDER_i
mantra model add-individual '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' k_ehc --unit '1/h' --expression K_EHC_i
mantra model add-individual '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' k_met --unit '1/h' --expression K_MET_i
mantra model add-individual '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' k_el_m --unit '1/h' --expression 'CL_MET_i / V_MET_i'
mantra model add-component '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' matrix_exponential PK --set 'transfers=[{"from":"Gut","to":"CentralParent","rate":"k_a"},{"from":"CentralParent","to":"PeripheralTissue","rate":"k_dist_p"},{"from":"PeripheralTissue","to":"CentralParent","rate":"k_redist_p"},{"from":"CentralParent","to":"Liver","rate":"k_hep"},{"from":"Liver","to":"BileDuct","rate":"k_biliary"},{"from":"BileDuct","to":"Gallbladder","rate":"k_gallbladder"},{"from":"Gallbladder","to":"Gut","rate":"k_ehc"},{"from":"Liver","to":"CentralMetabolite","rate":"k_met"}]' --set 'eliminations=[{"compartment":"CentralParent","rate":"k_el_p"},{"compartment":"CentralMetabolite","rate":"k_el_m"}]' --set dose_compartment=Gut --state Gut --state CentralParent --state PeripheralTissue --state Liver --state BileDuct --state Gallbladder --state CentralMetabolite
mantra model add-endpoint '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' DV_Parent --component PK --prediction compartment=CentralParent --likelihood additive_normal --residual sigma_add=SIGMA_ADD
mantra model add-endpoint '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json' DV_Metabolite --component PK --prediction compartment=CentralMetabolite --likelihood additive_normal --residual sigma_add=SIGMA_MET
mantra model check '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json'
mantra inspect-model 'validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.model.json'
mantra model show '$SCRATCH/parent_metabolite_two_endpoint.rebuilt.model.json'
mantra model show 'validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.model.json'
```

`mantra model show` of the rebuilt model (identical to the fixture's):

```text
model parent-metabolite-two-endpoint (mantra.model-package/v1alpha5)
compiles: yes
semantic hash: 308577365eb1d3741944a4640c4dcc6a2a95b4a865e8458a2234d41210876545

parameters (14)
  KA             2.5   1/h  positive     structural
  CL_RENAL       0.8   L/h  positive     structural
  V_PARENT       20.0  L    positive     structural
  Q_TISSUE       2.0   L/h  positive     structural
  V_TISSUE       40.0  L    positive     structural
  CL_HEPATIC     30.0  L/h  positive     structural
  K_BILIARY      0.5   1/h  positive     structural
  K_GALLBLADDER  0.4   1/h  positive     structural
  K_EHC          0.6   1/h  positive     structural
  K_MET          0.3   1/h  positive     structural
  CL_MET         4.0   L/h  positive     structural
  V_MET          20.0  L    positive     structural
  SIGMA_ADD      0.5   mg   nonnegative  residual
  SIGMA_MET      0.3   mg   nonnegative  residual

random effects (1 blocks)
  IIV (subject): ETA_CL_RENAL
    covariance:
      0.04

individual parameters (22)
  KA_i = KA  [1/h]
  CL_RENAL_i = CL_RENAL * exp(ETA_CL_RENAL)  [L/h]
  V_PARENT_i = V_PARENT  [L]
  Q_TISSUE_i = Q_TISSUE  [L/h]
  V_TISSUE_i = V_TISSUE  [L]
  CL_HEPATIC_i = CL_HEPATIC  [L/h]
  K_BILIARY_i = K_BILIARY  [1/h]
  K_GALLBLADDER_i = K_GALLBLADDER  [1/h]
  K_EHC_i = K_EHC  [1/h]
  K_MET_i = K_MET  [1/h]
  CL_MET_i = CL_MET  [L/h]
  V_MET_i = V_MET  [L]
  k_a = KA_i  [1/h]
  k_el_p = CL_RENAL_i / V_PARENT_i  [1/h]
  k_dist_p = Q_TISSUE_i / V_PARENT_i  [1/h]
  k_redist_p = Q_TISSUE_i / V_TISSUE_i  [1/h]
  k_hep = CL_HEPATIC_i / V_PARENT_i  [1/h]
  k_biliary = K_BILIARY_i  [1/h]
  k_gallbladder = K_GALLBLADDER_i  [1/h]
  k_ehc = K_EHC_i  [1/h]
  k_met = K_MET_i  [1/h]
  k_el_m = CL_MET_i / V_MET_i  [1/h]

components (1)
  PK: matrix_exponential
    states: Gut CentralParent PeripheralTissue Liver BileDuct Gallbladder CentralMetabolite
    dose_compartment = Gut
    eliminations = [{"compartment":"CentralParent","rate":"k_el_p"},{"compartment":"CentralMetabolite","rate":"k_el_m"}]
    transfers = [{"from":"Gut","rate":"k_a","to":"CentralParent"},{"from":"CentralParent","rate":"k_dist_p","to":"PeripheralTissue"},{"from":"PeripheralTissue","rate":"k_redist_p","to":"CentralParent"},{"from":"CentralParent","rate":"k_hep","to":"Liver"},{"from":"Liver","rate":"k_biliary","to":"BileDuct"},{"from":"BileDuct","rate":"k_gallbladder","to":"Gallbladder"},{"from":"Gallbladder","rate":"k_ehc","to":"Gut"},{"from":"Liver","rate":"k_met","to":"CentralMetabolite"}]

endpoints (2)
  DV_Parent: PK compartment=CentralParent — additive_normal(sigma_add = SIGMA_ADD)
  DV_Metabolite: PK compartment=CentralMetabolite — additive_normal(sigma_add = SIGMA_MET)
```
<!-- transcripts:end -->
