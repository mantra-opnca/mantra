# Population-aware model screening (issue #50)

`mantra screen-models MODEL EVENTS --request REQUEST [--dry-run] [--resume DIR] [--output F]
[--bundle DIR]` enumerates a bounded compositional space of candidate model packages from a base
package, evaluates every candidate through named evidence stages, and decides by a versioned
policy whose inputs, thresholds and calculations are all in the report. It is a research
fixture: every report says `maturity: research_fixture`, and nothing in it is a calibrated
operating characteristic until the Tier-8 campaign of `validation/population_screening/` meets
its predeclared targets.

| artifact | schema |
|---|---|
| request | `mantra.screening-request/v1alpha1` |
| mechanism catalog | `mantra.screening-catalog/v1alpha1` (shipped, `crates/mantra-screening/catalog/v1.json` and `v2.json`) |
| candidate graph (dry run) | `mantra.screening-candidate-graph/v1alpha1` |
| report | `mantra.screening-report/v1alpha1` |

The library entry points are `mantra_screening::dry_run` and `mantra_screening::screen`; the CLI
runs them and the R function `mantra_screen_models()` runs the CLI's own command in process
(issue #43). Four artifacts stay separate: the model package (and the compiled plan every
candidate runs through), the data binding (the canonical event document, pinned by fingerprint),
the screening request (an analysis request, hashed without its `runtime` reference) and the
runtime policy (the command's `--threads`, `--numerical-mode` and solver flags, never part of the
request's identity).

## The model space

A request declares **proposals** on the axes of its catalog in a fixed enumeration order:
`administration`, `input_absorption`, `disposition`, `elimination`, `recirculation`, `residual`,
`iiv`, `iov` and, from catalog v2, `covariate`.
Each proposal names a mechanism of the shipped catalog on its axis, its rationale, whether it was
prespecified, and how it is built: `base` (the base package unchanged on that axis), a list of
typed authoring operations (`docs/model-authoring.md`; `json_patch` is refused by name) or a
model composition with its child packages inline (`docs/model-composition.md`, at most one per
candidate, on the disposition axis). The catalog states, as data, which operations a mechanism
may use, which mechanisms the grammar makes incompatible (a Michaelis-Menten kernel has no
peripheral compartment; a depot takes an extravascular dose), and which mechanism's
parametrization contains which on the same axis (`nests_in`: one compartment in two in three;
an additive or proportional error in a combined one, proportional in power; an effect removed
from the base in the base, the base in an effect added), declared only where it holds by
construction and read only under the policy's `nested_parsimony` lever; a proposal may add its own
`requires`/`excludes` constraints and the data support it needs (a route, a subject count,
observed records per subject, an endpoint, a covariate, no censored record). A `base` proposal
may declare what the base package is on its axis (`base_mechanism`, a mechanism of the axis
other than `base`); the candidate graph records it (`base_mechanisms`) and only the nesting reads
it, since the `base` mechanism itself nests in nothing the catalog does not declare against it.

The request pins its catalog by id and version (`Catalog::for_reference`); a build ships every
catalog it ever shipped, each unchanged, and a change is a new version beside them. The report
and the bundle record the catalog the screening ran under and its SHA-256.

- **v1** (`mantra.screening-catalog/v1`) lists no recirculation mechanism and no IOV mechanism:
  an IOV proposal loads, and every candidate carrying one is `unsupported` by name, in the
  denominators.
- **v2** (`mantra.screening-catalog/v2`) keeps v1's mechanisms and rules and adds: a `covariate`
  axis (`none`, nested in `power_effect`, `linear_effect` and `exponential_effect`, each the
  authoring layer's `add_covariate_effect` with a real coefficient, so no effect is the
  coefficient at zero inside the domain); a recirculation `linear_loop` (`none` nested in it), a
  first-order transfer from the central compartment to a loop compartment and back written as a
  `generic_ode` observed through a concentration output, which under linear kinetics and
  intravenous dosing is observationally a peripheral compartment and is excluded beside one; and
  on the `iov` axis `none`, `iov_lumped_kappa` (the authoring layer's `add_iov_lumped`: one eta
  per occasion group on an individual parameter, tied by `same`, each record reading its own
  occasion's eta; issue #183) and `occasion_kappa` (an occasion-level block). A lumped-IOV plan
  compiles to an ordinary subject-level eta plan, so every stage evaluates it as it evaluates any
  other; a lumped declaration on a `generic_ode` component is `iov_lumped_kernel_unsupported`.
  A pinned catalog that does not list an axis refuses a proposal on it by name.

Candidates are the Cartesian product of the axes, enumerated with the last axis fastest. Each
tuple is checked against the constraints (a violation is an `infeasible` candidate, nothing is
materialized), then built by applying the chosen proposals' operations in axis order to the base
package under the authoring layer's load gate, hashed (`ModelPackage::semantic_hash`) and
compiled. Candidates are deduplicated by semantic hash with every derivation kept, so the ledger
shows which tuples reached the same package. A no-op transform and an operation the authoring
layer refuses are candidate outcomes too. The candidate id is `cand:` and the first sixteen hex
digits of the semantic hash. `--dry-run` writes this graph with its counts and a resource
estimate (fits on the full data, held-out refits, multistart refits, information evaluations)
and fits nothing. A `bounded` search plan refuses a space larger than `max_candidates`; its
`beam` keeps the first `beam` feasible candidates in canonical order and lists the rest as
`not_run: beam_pruned` (a truncation, never an evidence-driven search).

## The evidence stages

The report numbers the stages as the issue does; they execute per candidate in the order a fit
allows, and every record names its evaluation point.

1. **Feasibility** (`stages.feasibility`): record counts by state (observed, censored, aggregate,
   excluded, missing, doses), the dose shapes admitted by the compiled route table (the same
   table and shapes the kernels use), the random-effect levels declared, compilation notices,
   and each declared data-support check. An occasion, period, group or lumped-IOV declaration, a
   population mixture or a residual-effect binding is `unsupported` by name; a dose the table
   does not admit or an unmet data requirement is `failed`.
2. **Local geometry** (`stages.local_geometry`): the individual-law expected Fisher information
   at the zero random effect of the initial plan (`individual_expected_fim_at_eta_zero`,
   declared `level: individual`, never called population information) and the request's pre-fit
   identifiability assessment (issue #61). A stage whose assessment is `indeterminate`
   (numerical failure, incomplete contributions, Monte Carlo uncertainty overlapping a
   threshold) is itself `indeterminate` by `identifiability_indeterminate` and keeps its output;
   the same holds for population geometry at the fitted point.
3. **Population geometry** (`stages.population_geometry`, at `fitted`, optionally also at
   `initial`): the post-fit identifiability assessment of the request's expected-information
   operator (its state is the policy's rank gate) and the geometry report with its weak-direction
   and profile probes (issues #48 and #47). An observed-Hessian kind keeps its own name. The
   embedded geometry report's copy of the runtime policy has its thread and lane counts cleared,
   so the screening report is byte-identical across thread counts.
4. **Objective, uncertainty and predictive evidence** (`stages.objective`): the fit under the
   request's named objective (`LaplaceContinuous`, or `AdaptiveGaussHermiteContinuous` with its
   node count) and optimizer, with its convergence (and, for an unconverged fit, why it stopped:
   `unconverged_stop` is `iteration_budget` or the optimizer's last rejection by name, such as
   `trust-region-collapsed`), boundary diagnostics and conditional-Hessian audit (issue #271); the uncertainty report's qualification and metric spectrum (issue #106);
   what the project comparison reads of the fit (estimates, spectrum, audit, subject terms;
   issue #290), unchanged; and two predictive protocols under their own names:
   `held_out_leave_subjects_out` (K folds assigned by a keyed draw over the sorted subject ids;
   each fold's training refit from the candidate's initial values, and the held-out fold's
   marginal objective under it) and `in_sample_npde` (the NPDE of the population diagnostics at
   the fitted point, labeled in-sample, never held-out; the records without an NPDE value are
   counted by record state, `records_without_npde_by_state`, so a censored record and an
   observed one the simulation could not score are never lumped). Fold assignment depends on the seed and
   the events' semantic fingerprint, not on the request, enumeration order or thread scheduling:
   a request that changes its policy, budget or thresholds on the same data keeps its folds.
5. **Stability** (`stages.stability` per candidate, `stability` arms per screening): the
   multistart refits from perturbed starts (uniform within `chart_radius` in the free
   fixed-effect chart, keyed per candidate and start), the refit on the thinned schedule (every
   `keep_every`-th observation of each subject from a keyed offset), and the arms: one per
   multistart start, one per subject fold (the training fits' objectives), one per residual
   stratum, one per proposal left out, one for the thinning. Each arm re-decides the main
   policy on a ledger that differs from the main one in exactly the declared way, and records
   every classification transition, whether the leader moved, whether the retained set
   changed and whether the main decision's leading unit is in the arm at all
   (`leader_in_arm`). A multistart arm replaces a candidate's fit by a perturbed start only
   where that start converged: a start that did not converge within the budget, failed or was
   not run is no evidence of another optimum, and the candidate keeps the main fit's values
   (`multistart_arm_value`). A subject-fold or thinning arm reads a refit per fitted candidate
   (the training refit on the fold, the refit on the thinned schedule); where any of those
   refits did not converge within the budget, failed or is absent, the arm reads a candidate
   as unconverged where the main decision read a converged fit, which is no evidence against
   the preference: the arm is reported with `refits_converged_in_arm: false`
   (`fold_refits_converged`, `thinning_refits_converged`) and never counted, under every policy
   version. No arm removes a candidate from the universe.
6. **Policy** (`decisions`): see below.

The **comparison** (`comparison`) is the project comparison's body (`docs/project-contract.md`
§14) over the fitted candidates with the policy's reference first: the eight checks as the values
they compared, the ranking and uncertainty verdicts, every compared result and the per-subject
differences. The likelihood-treatment check compares treatment *classes*, so a proportional and a
combined residual error rank as two models under one treatment. Under `--record-run` the project
computes the same comparison over the recorded attempts with its own loader.

The **separation** (`separations`, one per pair of fitted candidates) is the local Fisher-Rao
quadratic separation of two predicted laws: the sum over observed records of
`(mu_A - mu_B)^2 / Var(y | mu)`, each candidate's prediction at the zero random effect of its
fitted plan and the variance under the declared candidate's residual model, computed under each
law and reported as both with their minimum. It is a quadratic form in the observation-mean chart
of the named built-in normal law, not a distance (no path) and not a population information (the
random effects are held at zero). A pair with a law outside the built-in normal family is
`unsupported` by name.

## The policy

`population_screening_policy` is a pure function of the frozen ledger and the request's levers,
recomputable from the report alone (`mantra_screening::decide` on `decisions.ledger`, `decide_all`
on the report). Its quantities are declared, never defaulted: `objective_margin` in objective
units, `separation_threshold` in the separation's own units, and, where they are used, the
nested extension band and the extension equivalence margins. Its rules are switches
(`PolicyLevers`). Each switch is declared in the request or filled by a named preset
(`policy.preset`, `v1` to `v6`). Every decision records the preset, if one was named, and every
resolved switch (`policy.levers`), on the main decision and on every stability arm. Its
quantities are in `thresholds`. Every gate, margin, separation and nested pair the policy used
is in the decision. Preset `v1` is the following; the later presets add one rule at a time,
each described in its own section below.

#### Levers and presets

| Lever (`policy.*`) | Values | What it does | First preset |
|---|---|---|---|
| `objective_margin` | objective units, declared | a unit is ahead of another when its objective is lower by at least this | `v1` |
| `separation_threshold` | the separation's units, declared | the threshold the selected separation is compared with | `v1` |
| `separation_law` | `predicted_laws_at_eta_zero`, `first_order_marginal_laws` | which separation is read. The first-order marginal laws carry the random effects. A screening computes them only where the policy reads them | `v3` reads the marginal laws |
| `class_members_block` | bool | a gated member of the leading class blocks the class's preference | `v2` |
| `nested_parsimony` | bool | the nested-pair rules over the catalog's `nests_in`: unsupported and uninformed extensions | `v2` |
| `separated_extensions_compete` | bool, read under nested parsimony | an extension within the margin that is separated from its subset competes | `v3` |
| `stability_arm_rule` | `any_change`, `scaled_margin`, `contradiction_only`, `scaled_margin_and_contradiction_only` | how a stability arm moves a preferred decision | `v4` reads `contradiction_only` |
| `uninformed_extensions_read_separation` | bool, read under nested parsimony | a gated extension separated from its subset is no uninformed support | `v5` |
| `nested_extension_band` | objective units, 0 to the margin; on where declared, under nested parsimony | an extension ahead of its subset by the band, short of the margin, competes | `v5` (declared) |
| `extension_equivalence` | `{coefficient_margin, standard_deviation_margin}`, model units; on where declared, under nested parsimony | a subset is preferred over an extension only where the parameters the extension adds are shown negligible; the screening records every candidate's parameter intervals | `v6` (declared) |

A preset fills every switch the request leaves undeclared, and a declared switch takes the
preset's place. Without a preset the request declares every switch it reads, or the request is
refused, with the missing switches named. A switch read only under nested parsimony is refused
by name where `nested_parsimony` is off, and so is a declared band or set of equivalence
margins. A preset never supplies a quantity: `v5` requires the request to declare
`nested_extension_band`, and `v6` requires `extension_equivalence` as well. The presets are the
configurations the screening campaign evaluated in turn (`validation/population_screening/`),
named in the order it evaluated them. The protocol's `population_screening_policy/N` labels are
the presets `vN`, with the declared quantities after the `@`. A request that spells out a
preset's switches with no preset decides every ledger as the preset does
(`a_request_without_a_preset_declares_every_switch_and_decides_as_the_preset_it_spells`). The
sections below describe each preset's added rule as the campaign first introduced it, as a
version. A report written before the levers carries `policy.version` instead, and this build
does not read it.

- **Gates**, per candidate: compiles; feasible; fitted; converged and not stopped at the noise
  floor; no flagged conditional-Hessian block; no stopped-short block evaluation; uncertainty
  qualified; metric outcome qualifies (positive definite, no ridge); commensurate with the
  reference on the ranking-gated checks; the named expected-information operator has full
  numerical rank at the fitted point (`locally_identified_at_tested_points`).
- **Units**: a predeclared equivalence class is one unit (its passing members' best objective;
  its separation from an outsider the minimum over its members); every other candidate is its
  own unit.
- **Leader**: the passing unit with the lowest objective (ties on the id). A unit is *ahead* of
  another when its objective is lower by at least the margin, *separated* when the pair's
  minimum separation is at least the threshold.
- `preferred`: the leader is ahead of and separated from every other passing unit, no
  indeterminacy reason applies, and every *counted* stability arm keeps its leader, its
  retained set and its outcome. An arm is counted where it holds the leading unit and every
  refit it reads converged (`arm_is_counted`). An arm built without the leading unit (the
  leave-one-proposal-out arm for a proposal the leader carries) cannot test whether the
  preference holds, and neither can a subject-fold or thinning arm in which a candidate's refit
  did not converge: each is reported in `stability` and named in its own rationale line, never
  counted as a transition. `plausible_alternative`: a passing unit within the margin or the threshold of the
  leader. `not_retained`: a passing unit behind by the margin and separated. `gated`: a fitted
  candidate failing a gate. A gated candidate *within the margin* of the leader makes the
  decision `geometrically_indeterminate` with the reason of its gate (`rank_deficient_information`,
  `uncertainty_unqualified`, `fit_not_converged`, `no_commensurate_pair`); one behind the leader
  by the margin does not block. Other typed reasons: `no_candidate_passed_gates`,
  `separation_unsupported`, `separation_below_threshold_everywhere` (nothing ahead and nothing
  separated: the data do not distinguish the laws) and `stability_transition`.
- A candidate whose fit failed is `not_evaluated`: it is in the denominators and the failures,
  and "not selected" is never evidence that its mechanism is absent.

Two baselines are decided beside the main policy and reported with it: `objective_only/1`
(the gates short of the rank gate, and the margin; no geometry) and `condition_eigenvalue_only/1`
(the rank gate alone: exactly one passing unit is preferred, several are plausible alternatives
with no leader, none is indeterminate). The baselines are version 1's under either main
version. The campaign compares them with both versions of the main policy.

### Preset v2 (version 2)

`population_screening_policy/2` keeps every gate, the margin, the separation, the stability
arms and the baselines of version 1 and reads one more input of the frozen ledger: the
**nesting** of candidates (`decisions.ledger.nestings`, candidate to the candidates it is strictly
nested in; `mantra_screening::nestings`). A tuple is nested in another when, on every axis either
declares a proposal for (an axis one of them leaves out is the base), the mechanisms are equal or
the first is declared nested in the second through the catalog's `nests_in` chain, with the
`base` mechanism replaced by the request's `base_mechanism` where one is declared, and on at least
one axis strictly; a candidate reached by several tuples nests through any of them. A unit is
nested in another when every passing member of it is nested in some passing member of the other.
Version 1 reads none of this; three rules do:

- **An unsupported extension does not compete.** A passing unit nested in another passing unit
  and not behind it by the margin (`objective_superset - objective_subset > -objective_margin`)
  makes the other an *unsupported extension*: its added structure does not buy the margin, so it
  is left out of the competitors, its passing members are classified `unsupported_extension`
  (naming the subset) and the pair is recorded in `nested_pairs` with role
  `unsupported_extension`. The leader is the competitor with the lowest objective, and the
  margins and separations are the leader's against the other competitors; an unsupported
  extension is not required to be separated from its subset, which is the point. One guard: an
  unsupported extension that is nevertheless ahead of the leader by the margin, through a chain
  of extensions none of which is supported step by step, stays a plausible alternative (role
  `chain_ahead`), so nothing is preferred over a model ahead of it by the margin.
- **An uninformed extension supports its subset.** A gated fitted candidate within the margin of
  the leader that extends a passing candidate, is not ahead of that candidate or of the leader by
  the margin, and fails only gates that say its added structure is not informed does not block:
  the rank gate, the metric gate, or the uncertainty gate where the report is unqualified by
  boundary diagnostics (a collapsed variance, a near-singular Omega) and/or the metric alone
  (`uncertainty_disqualifiers` on the candidate's evidence; `draws`, `d_ofv`, `subject_failures`
  and `fit_not_converged` are not such conditions). It is recorded in `nested_pairs` with role
  `uninformed_extension` and stays `gated`. A gated extension that did not converge, carries a
  flagged or stopped-short block, or is not commensurate with the reference blocks as in version
  1: none of those says that its structure is uninformed. One ahead of the leader by the margin
  blocks as in version 1: the data want the structure and it is not identified.
- **A class is preferred only as a whole.** A member of the leading class that fails a gate
  makes the decision `geometrically_indeterminate` with that gate's reason, whatever its margin
  (under version 1 a gated member of the leading unit never blocked, so a class could be
  preferred on one passing member); a member that was not fitted gives
  `class_member_not_evaluated`.

Neither threshold changes meaning. What version 2 adds is read from the catalog and the request,
never from a fit: the nesting is a structural fact of the model space, stated as data before any
candidate is fitted. `validation/population_screening/README.md` reports both versions on the
same evidence. On the fifth full campaign (fit budget 200, after the spectral kernel's
elimination eigenvalue and the keying of the stability draws were corrected) version 2 met every
one of the six scenarios' 30 preregistered limits with zero false certainty, that protocol's
graduation criterion. The sixth campaign added the fold-arm rule above and four scenarios with
their own limits behind recorded design checks: version 2 meets 44 of 47 (every earlier limit;
the misses are the V-variance-against-proportional-error scenario at six samples, where the two
candidates sit within the margin of each other in half the replicates, and the deep peripheral's
72 h intended-use envelope, which no policy meets because the sampled day does not inform the
extrapolation), and on one of those scenarios its false certainty exceeds `objective_only/1`'s,
so under the amended protocol it stays experimental. The maturity of a screening report stays
`research_fixture`.

### Preset v3 (version 3)

`population_screening_policy/3` (preset `v3`) is version 2 with two changes, both about the
separation (`separation_law: first_order_marginal_laws`, `separated_extensions_compete`). Its
`separation_threshold` is the marginal laws' threshold. Before the levers, this was a separate
`population_separation_threshold`, read beside version 1's:

- **The separation of first-order marginal laws.** Version 1's separation holds the random
  effects at zero, so two candidates that predict the same typical curve with different
  between-subject variability (a variance on V against a proportional residual error, a variance
  on Ka against none) are never separated, however rich the data. Version 3 reads
  `population_separations` instead (`local_fisher_rao_quadratic_form_of_first_order_marginal_laws/v1`,
  declared in the report's `population_separation`): per subject, the Gaussian law of the
  observed records `N(mu, Sigma)` with `mu = f(theta, 0)` and `Sigma = J Omega J^T +
  diag(Var(y | mu))`, `J` the eta Jacobian at zero (a first-order linearization, named so, not
  the Laplace marginal the objective uses), each candidate at its fitted point, and the Gaussian
  Fisher-Rao quadratic form `Delta mu^T Sigma^-1 Delta mu + 1/2 tr((Sigma^-1 Delta Sigma)^2)`
  under each law, summed over subjects, the minimum compared with the threshold. It is local and
  is not a distance; it is about twice the Kullback-Leibler divergence only where the covariances
  differ little. A covariance with no Cholesky factor is a failed pair, never damped; censored,
  missing, excluded and aggregate records are counted and skipped; an occasion, period or group
  block is `unsupported` by name. It is computed only where the request's separation law reads it,
  so other reports are unchanged.
- **A separated extension competes.** Version 2 takes a passing extension within the margin of a
  passing nested subset as unsupported. Version 3 does so only where their marginal laws are not
  separated; where they are, the extension is recorded with role `separated_extension` and stays
  a competitor, so the subset is not preferred over an extension the data tell apart from it (the
  decision then has plausible alternatives, or the extension leads). Where the marginal separation
  of the pair is not available, version 2's rule applies to the pair and the rationale says so.

The uninformed-extension rule, the chain guard and the class rule are version 2's.

The threshold the campaign preregistered for version 3, 7.68 (twice the objective margin), was
fixed by a pilot on seeds of its own before the campaign ran
(`validation/population_screening/reports/pilot_v3_decision.json`). On the eighth full campaign
version 3 meets 82 of the 86 preregistered limits, against version 2's 81 and `objective_only/1`'s
77, over eighteen scenarios that now include censoring, weight covariates, recirculation and
inter-occasion variability. Its gains are where a variance or a residual structure differs and the
typical curves agree: the proportional residual is recovered in 18 of 20 at 48 x 6 (version 2,
12), a weak occasion variance in 20 (version 2, 11). Its misses are the V-variance scenario's
recovery floor and false-certainty ceiling, the strong weight effect's recovery floor (each held
by subject-fold stability arms that flip a weakly separated preference on half the subjects) and
the deep peripheral's envelope, which no policy meets. Graduation is read through a declared
criterion (`graduation.criterion` in the protocol: the limits some evaluated policy meets, each
scenario's preregistered false-certainty ceiling among them). Until the protocol's eleventh
amendment it also asked for a false certainty no higher than `objective_only/1`'s, which version 3
exceeds on three nested scenarios with a weak extension, where it keeps the subset and
`objective_only/1`, which has no parsimony rule, cannot; that comparison is still reported. Under
either reading version 3 does not graduate on the eighth campaign. The maturity of a screening report
stays `research_fixture`.

### Preset v4 (version 4)

`population_screening_policy/4` (preset `v4`) is version 3 with its stability arms read by a
declared rule, `policy.stability_arm_rule`. The preset fills in `contradiction_only`, which the
campaign preregistered. Version 4 decides every ledger, the main one and each arm's, as version 3
does. Under versions 1 to 3 (`any_change`) a
counted arm moves a `preferred` decision where its leader, its retained set or its outcome differs
from the main one's, each arm decided at the request's margin. A subject fold refits half the
subjects at the full margin, so a preference the full data hold by a few times the margin falls
within it on a half by chance (the eighth campaign, `validation/population_screening/README.md`).
The rule is one of:

- `scaled_margin`: an arm that keeps a fraction `f` of the information is decided at the margin
  times `f`, a subject fold's `f` its training subjects over all subjects (the folds partition
  them), time-window thinning's its observation records kept. The objective is a sum over subjects
  and records, so a difference that clears the margin on all of them is expected to clear `f` of
  it on the fraction. The separations an arm reads are the full data's, at their own thresholds.
  The arm records the margin it was decided at (`objective_margin`) and the rationale names it.
- `contradiction_only`: a counted arm moves the decision only where it contradicts it, by leading
  with another unit or by retaining candidates none of which is a member of the main leader. An arm
  that only loses certainty (the same leader within the margin of another, or nothing retained) is
  reported in the rationale, not counted. A main decision with no leader is moved by any change.
- `scaled_margin_and_contradiction_only`: both.

The decision records the rule (`thresholds.stability_arm_rule`). A pilot on seeds of its own
decided the three rules on the same screenings
(`validation/population_screening/reports/pilot_v4_decision.json`): each met 84 of the 85 counted
limits at the same false certainty, so the declared rule's tie order chose `scaled_margin`. The
project owner preregistered `contradiction_only` instead (the protocol's thirteenth amendment,
which records the departure), after reading the pilot's counts: it recovered the truth in 265 of
the pilot's cell-replicates against `scaled_margin`'s 235 and version 3's 243.

On the ninth full campaign version 4 meets 83 of the 86 preregistered limits (83 of the 85 the
criterion counts), against version 3's 82, and every other policy decides every replicate as on
the eighth. It meets the two recovery floors version 3 missed: the V variance is recovered in 18
of 20 at 48 x 6 (version 3, 7), the strong weight effect in 19 (version 3, 7). Its two counted
misses are false-certainty ceilings, each 3 of 20 in one cell against a ceiling of 2: the V
variance at 24 x 6 (as under version 3) and the strong weight effect at 12 x 3 (version 3, 2).
In each the policy keeps the subset of a nested pair whose extension is within the margin and
not separated from it. Over every cell it recovers the truth 1,054 times with 12 false
certainties (version 3, 959 and 10; `objective_only/1`, 1,094 and 43). Version 4 does not
graduate on the ninth campaign.

### Preset v5 (version 5)

`population_screening_policy/5` (preset `v5`) is version 4 with two changes to the
nested-parsimony rules (`uninformed_extensions_read_separation`, `nested_extension_band`). A
preset `v5` request must declare `policy.nested_extension_band`, in objective units, at least
zero and at most the objective margin.

- **A leaning extension competes.** A passing extension ahead of its passing subset by at least the
  band, but not by the margin, and whose first-order marginal law is not separated from the
  subset's, stays a competitor (`NestedRole::LeaningExtension`). Version 4 calls it unsupported and
  prefers the subset. The data lean towards the extension without establishing it, so the decision
  has plausible alternatives led by the extension. An extension ahead by less than the band is
  unsupported, as before. A stability arm that scales the margin scales the band with it.
- **A separated gated extension does not support its subset.** Versions 2 to 4 read a gated
  extension within the margin, failing only informational gates (rank, metric, an uncertainty
  report unqualified by boundary diagnostics or the metric), as support for its subset. Version 5
  does so only where their first-order marginal laws are not separated. A separated one is informed
  by the data whatever its gates say of its own coordinates, so its failed gates block the
  preference as any other candidate's do. This is version 3's test for a passing extension, applied
  to the gated path, which version 3 left as version 2 had it.

Both rules only withdraw preferences: a leaning extension is within the margin of its subset, so it
is never preferred alone, and a blocking extension makes a decision indeterminate. At a band equal
to the margin, version 5 decides every passing extension as version 4 does. The decision records
the band (`thresholds.nested_extension_band`).

The rules were shaped after the ninth full campaign, on a diagnostic tier of seeds of its own (the
protocol's fourteenth amendment, `reports/diagnostic_v5.json`). There, version 4's false
certainties on the V-variance scenario had extension gains of 0.79 to 2.93 and separations of 1.2
to 4.0, and two of its three on the strong weight effect came through the uninformed-extension rule
at separations of 13.7 and 212. The band the campaign preregisters, 1, was fixed by a pilot on
further seeds of its own, as versions 3 and 4's settings were
(`validation/population_screening/reports/pilot_v5_decision.json`). Bands 0.5, 0.75 and 1 each met
81 of the pilot's 82 counted limits, and band 1 recovered the most. On the pilot's seeds version 5
removed the V-variance scenario's false certainties (4 of 20 in its worst cell under version 4,
none at every band). It did not remove the strong weight effect's at 12 x 3 (3 of 20): there the
extension's fit gains under 0.2, which no parsimony rule tells from a subset truth.

On the tenth full campaign (`validation/population_screening/README.md`), the first at band 1,
version 5 meets 84 of the 85 counted limits (version 4: 83). The strong weight effect's false
certainty at 12 x 3 falls to its ceiling, 2 of 20, at version 4's recovery. The V-variance
scenario's falls only at 48 x 6, from 1 to 0. At 24 x 6 it stays 3 of 20, one over the ceiling:
there the truth leads its subset by 0.38 to 0.94, under the band. Versions 4 and 5 decide 27 of
1,800 cell-replicates differently. Version 5 withdraws four false certainties and fifteen
recoveries, all of them of truths that are the subset of a nested pair (no IIV on Ka, the censored
one-compartment truth, the one-compartment truth under the negative challenges),
and every recovery floor holds.

### Preset v6 (version 6)

`population_screening_policy/6` (preset `v6`) is version 5 with one more condition on nested
parsimony: a subset
is preferred over a nested extension within the margin only where the parameters the extension
adds are **shown negligible**, not merely not shown to matter. A preset `v6` request must
declare `policy.extension_equivalence`, two margins in the model's own units:

- `coefficient_margin`: a coefficient the extension adds (a fixed effect on the real line, such as
  a covariate exponent) is negligible where its two-sided 95% normal interval, estimate plus or
  minus 1.96 standard deviations, lies within plus or minus the margin;
- `standard_deviation_margin`: a random-effect variance it adds (subject or occasion level) is
  negligible where the square root of its interval's upper end is at most the margin, a standard
  deviation (about a coefficient of variation for a log-normal effect).

The intervals are the extension's own uncertainty report's natural-scale estimates and standard
deviations, which a screening that declares the margins records in each candidate's uncertainty summary
(`parameters`; absent below version 6, so earlier reports are unchanged). An added parameter of
any other kind (a positive or bounded fixed effect such as a peripheral's `Q`, a residual scale,
a covariance) is not tested, and an extension that adds only such parameters is read as version 5
reads it: a structural extension that collapses onto its subset has no meaningful interval. A
tested parameter without a finite standard deviation is not shown negligible.

Where an added parameter is not shown negligible (`NestedRole::NotShownNegligibleExtension`), a
passing extension stays a competitor, so the decision has plausible alternatives, and a gated
extension failing only informational gates does not support its subset, so its failed gates
block. Like version 5's rules this only withdraws preferences. The decision records the margins
(`thresholds.extension_equivalence`); a stability arm that scales the margin does not scale them,
since they are not in objective units.

The rule was shaped after the tenth full campaign on the screen tier's dumps (the protocol's
sixteenth amendment, `reports/screen.json`). There, nearly every version 5 false certainty was an
extension ahead of its subset by 0.06 to 0.62 nats, where a spurious extension also lands by
chance, so no band tells them apart; on the strong weight effect the exponent the extension adds
was estimated at 0.1 to 0.7 with a standard deviation of 0.2 to 0.4, an interval holding both no
effect and the truth.

Its margins, 0.3 and 0.3, were fixed by a pilot on seeds of its own (the seventeenth amendment,
`reports/pilot_v6_decision.json`): every candidate pair met 81 of the pilot's 82 counted limits at a
false certainty of 2 summed over its cells (version 5 at band 1: 4), and 0.3 recovered the most.
Re-decided on the screen's saved screenings (`reports/screen_v6.json`), version 6 makes 10 false
certainties at 2,901 recoveries where version 5 makes 20 at 2,947, and none on the strong weight
effect; a fresh twenty-replicate campaign would graduate it in 0.20 to 0.49 of draws (version 5:
0.13 to 0.38). The largest remaining risk, the two-compartment truth's recovery floor, is set by
that truth's own gates, not by the policy. On that prediction the project owner did not run a
full campaign of version 6, and decided that it is the last version: the policy's settings are to
be exposed as levers in their own right, with named presets, rather than added to by version.

### Occasion-level candidates

Under catalog v2 a request that declares `objective.occasion` (the inner mode-search treatment,
the log-determinant gradient's step and an occasion-aware uncertainty request) screens a
candidate with one occasion-level random-effect block (`occasion_kappa`, the authoring layer's
`add_occasion_effect`). Every stage evaluates it through its own evaluators, never through a
subject-level one:

- the fit, its held-out folds, multistart and thinning refits are the occasion-aware
  trust-region fitter's (`mantra fit` on an occasion-level plan), under `LaplaceContinuous` with
  the joint subject and occasion effects; the fit artifact is its own result (`OccasionFitResult`);
- its uncertainty is the occasion-aware report, whose qualification the policy reads as it reads
  a population fit's (the subjects whose joint mode did not converge count as subject failures);
- local and population geometry evaluate the fixed-effect expected information at the zero latent
  vector `[eta; kappa]` (`fixed_effect_expected_fim_at_latent_zero`), the eta-zero operator's
  definition on such a plan, and the stage says so in a warning; the subject-level geometry report
  is absent, with its reason;
- both separations read the latent vector, the predicted laws at `[eta; kappa] = 0` and the
  marginal laws with prior covariance `Omega` and `Pi` once per occasion group;
- the comparison reads its result by its tag (`mantra_fit::AnyFitResult`) and ranks it with the
  subject-level candidates under one objective: with the occasion variance vanishing, the joint
  Laplace objective is the subject-level one (a test holds the limit), and `settings.latent_treatment`
  names the treatment. Under `--record-run` it is a `fit` attempt whose result is tagged
  `latent_structure: occasion` (issue #185).

## The intended use

A request may declare its `intended_use`: the summary a downstream decision reads from the
screened models (`typical_prediction`: the typical subject's prediction of the first endpoint at
`time` after one `dose` by `route`, in the events' units), the `practical_equivalence_ratio`
within which two models' values are equivalent for that use, and its rationale. The report's
`intended_use` gives every fitted candidate's value and, for the main decision and each
baseline, the retained set's envelope (minimum, maximum, spread ratio) and whether the set is
practically equivalent on the use. No decision reads it: with and without the declaration the
ledger and the decisions are the same. A decision that keeps several models carries their
disagreement on the quantity that matters into the analysis that uses them; a retained set that
is not practically equivalent is the evidence a single nominal winner would hide.

## Failures and denominators

Every failure is a `FailureRecord` naming the candidate, the stage, the objective or operator,
a stable code (`fit_error`, `route_not_admitted`, `data_support_unmet`, `held_out_fold_failed`,
`npde_failed`, `local_information_failed`, ...), the class (`data_generation`,
`compile_rejection`, `initialization`, `conditional_mode_or_objective_evaluation`,
`optimization_nonconvergence`, `boundary_identifiability`, `uncertainty_estimation`,
`predictive_simulation`, `policy_eligibility`), the fallback attempted and whether a partial
quantity remains usable. A fit that returns an error instead of a result is classed by the error:
a numerical or solver failure (a conditional-mode search, an objective evaluation) is
`conditional_mode_or_objective_evaluation`, a refusal of the request or the start
`initialization`; a fit that returns a result without converging is not a failure and is gated
by the policy. `denominators` count the planned tuples, the infeasible, unmaterialized
and non-compiling ones, the compiled, feasible, unsupported, beam-pruned, fitted, converged,
uncertainty-qualified and predictive-complete candidates, and the failures by class.

## Checkpoints and determinism

`--resume DIR` writes each completed candidate's evaluation whole under `DIR/<request hash>/`
(`mantra_jobs::Checkpoint`: temporary file, sync, rename, every float stored as its bits) and reads
it back on a later run with the same request, so an
interrupted run evaluates no completed candidate twice; `--stop-after-candidates N` evaluates the
first `N` in canonical order, checkpoints them and stops with an error naming the count. What was
reused is written beside the checkpoints and said on stderr, never in the report: a resumed report
is byte-identical to a fresh one. Candidates and separations run on the execution layer's
candidate axis in canonical order; a strict-mode report is byte-identical across thread counts and
scheduling orders (`Runtime::schedule`, canonical or reversed, a runtime control outside the
request) and carries no thread count (the bundle's `runtime-policy.json` does, and the candidates'
fit artifacts clear the copy their uncertainty report holds, so two bundles differ only in what
names the run); a relaxed run names its mode in `provenance.numerical_mode`. The order the
proposals are listed in moves no candidate identity, keyed draw or decision. A progress observer
sees the candidates attempted and completed on the candidate axis and the ones whose evaluation
recorded a failure (`failed_candidate`); separations do not count as candidates, and nothing the
observer sees reaches the report.

## Bundles and projects

`--bundle DIR` writes a verified run bundle (`command: screen-models`) with `screening.json`
(`screening_report`), `screening-request.json` (`screening_request`, which enters a project
analysis's fingerprint), `candidate-graph.json`, `catalog.json` and, per candidate,
`candidates/<id>.model.json`, `.fitted.model.json`, `.fit.json` and `.diagnostics.json`, the id's
`:` written `_` (`cand_1cf2752ef0b4c8e8.fit.json`: a `:` is no portable file name, #369). Under
`--record-run PROJECT --attempt ID` (the hidden flags a project submission injects) the bundle is
published as the attempt's run record and, in addition, every fitted candidate is registered as a
model revision `transformed_from` the base revision by its typed operations, a `fit` analysis
over the screening's view, a run record of its fit and a completed attempt
(`screen-<candidate hash>-<date>-<time>-<hex>`); the project's comparison over those attempts and
a decision from the main policy's outcome are recorded (a preferred equivalence class, plausible
alternatives or an indeterminate result record an `indeterminate` project decision whose
rationale names the screening's outcome and reasons, since a project decision selects one
attempt).

## Limits

Subject-level random effects; under catalog v2 also lumped inter-occasion etas, which compile
to subject-level ones, and one occasion-level block where the request declares the
occasion-aware fitter. Under v1 a lumped-IOV or occasion candidate, and under either a period or
group block, is named `unsupported`; an occasion candidate's in-sample NPDE is `unsupported` by
name (`npde_not_defined_for_occasion_plans`). A request-level uncertainty
metric applies to every candidate: for lumped IOV `validation/iov_lumped_eta/README.md`
recommends `expected_block_product_information`, which a request declares. The separation is defined for the five built-in normal residual kinds. The
multistart perturbs the free fixed effects only. The policy's thresholds are the request's, in
the units stated above; no repository-wide tolerance is assumed, and no claim of
NONMEM/FOCEI compatibility, of a universal geometric information criterion or of global
identifiability is made.
