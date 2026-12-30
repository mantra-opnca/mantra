# Physiologically based pharmacokinetic workflows

Issue #342, slices 0 to 2. Crate `mantra-pbpk`; command `mantra pbpk
compile|audit|trial|population|calibrate|credibility`; evidence `validation/pbpk/`
(`just on-demand pbpk-evidence`). Slices 3 (special populations and ontogeny), 4 (exchange with
other PBPK platforms) and 5 (performance and research) are filed as follow-up issues; this page
records what the three delivered slices are, what they refuse, and the decisions taken in building
them.

Nothing on this page, in the crate or in any report it writes is a claim that a model is
"validated" or "qualified", or that MANTRA reproduces another PBPK platform. Every credibility
report ends with the statement in `mantra_pbpk::NOT_AN_ENDORSEMENT`: the activities it reports
were run and their declared criteria held or failed; that is not a regulatory endorsement.

## The documents

Eight typed documents, each a `const` schema identifier held by one constant, `deny_unknown_fields`,
`JsonSchema`-derived (`schemas/pbpk-*.schema.json`), with fixtures under `fixtures/pbpk/`:

| Document | Schema | Holds |
| --- | --- | --- |
| system | `mantra.pbpk-system/v1alpha1` | the physiology: organs with kinds, volumes, blood flows, vascular fractions and tissue compositions, cardiac output, GFR, liver mass, microsomal protein and hepatocellularity, plasma and blood-cell compositions, haematocrit |
| compound | `mantra.pbpk-compound/v1alpha1` | one compound: molar mass, `fraction_unbound_plasma`, `blood_to_plasma_ratio`, lipophilicity and ionization, the partition method, hepatic and renal clearance, permeability per organ, enzyme turnover, absorption, metabolites, perpetrator mechanisms |
| model | `mantra.pbpk-model/v1alpha1` | the structural choices: the template (`whole_body` or a declared organ subset), each tissue's submodel (`perfusion_limited` or `permeability_limited`), the routes, the observations (analyte, matrix, residual error), allometry and a declared interaction |
| protocol | `mantra.pbpk-protocol/v1alpha1` | a virtual trial: a context of use, arms with regimens and sampling, an optional perpetrator regimen per arm, exposure metrics and exposure ratios (the estimands) |
| population | `mantra.pbpk-population/v1alpha1` | a virtual population: size, seed, the parameters varied with their measures and bounds, constraints and plausibility rules |
| analysis request | `mantra.pbpk-analysis-request/v1alpha1` | a calibration: the named objective, the parameters estimated, the optimizer |
| credibility plan | `mantra.pbpk-credibility-plan/v1alpha1` | the context of use, the model risk, verification and validation activities with their criteria, applicability and limitations, pinned before the results |
| credibility report | `mantra.pbpk-credibility-report/v1alpha1` | each activity's status and evidence, by category, and the statement |

The reports `mantra.pbpk-trial-report/v1alpha1`, `mantra.pbpk-population-report/v1alpha1`,
`mantra.pbpk-audit/v1alpha1` and `mantra.pbpk-certificate/v1alpha1` are outputs. All are in the
document catalog (`mantra document`) and the `commands` listing.

Every quantity is a `{value, unit}` pair in a UCUM symbol the shared unit engine
(`mantra_types::units`) reads; the compiler converts each into the model's declared `units`
(amount, time, volume) and refuses a dimension mismatch by name. There are no bare numbers with an
implied unit anywhere in the eight documents except dimensionless fractions and ratios.

## Slice 0: the compiled package

`mantra pbpk compile SYSTEM MODEL --compound C [--compound P]` writes an ordinary
`mantra.model-package/v1alpha5` with one `generic_ode` component. Every other MANTRA command reads
it as any other package: `simulate`, `fit`, `explore-sensitivity`, `qsp simulate`, the plot
commands. The package is not a new grammar feature; nothing in `mantra-model` changed.

What the compiler writes:

- **States** are amounts in the model's amount unit, one per organ (`A_<compound>_<organ>`;
  vascular and tissue sub-states `A_<compound>_<organ>_vas|_tis` for a permeability-limited organ),
  the arterial and venous blood pools, and the explicit **sinks**: `A_<C>_urine`,
  `A_<C>_metabolized` (the hepatic flux not routed to a declared metabolite), `A_<C>_feces` for an
  unabsorbed oral fraction, plus the absorption states (`A_<C>_gut_lumen`, or
  `A_<C>_stomach` and `A_<C>_cat_<k>` under the compartmental transit model) and the enzyme
  amount `E_<enzyme>` (dimensionless, initial 1) under a declared interaction.
- **Every flow, transfer, clearance and sink is a `reactions` entry** with signed stoichiometry:
  arterial inflow and venous outflow of each organ, the portal inflows to the liver, the hepatic
  intrinsic clearance, glomerular filtration and saturable secretion, the permeability exchange,
  the absorption and transit rate constants, the metabolite formation (with the molar-mass ratio
  as stoichiometry so the metabolite's state is in the same amount unit), the enzyme synthesis,
  degradation and inactivation. The derivatives are written from the reactions by
  `mantra_model::reactions::derivative_from_reactions`, so the package carries `N v` by
  construction, and the compile step checks the plan's `reactions` proof.
- **Outputs** are concentrations: `C_<C>_arterial_blood`, `C_<C>_venous_blood`,
  `C_<C>_arterial_plasma`, `C_<C>_venous_plasma`, `C_<C>_venous_plasma_unbound`,
  `C_<C>_<organ>` and `C_<C>_<organ>_unbound` per organ, `C_<C>_lung`; the amount outputs
  `A_<C>_body_total` and `<C>_mass_balance` (dosed minus body minus sinks minus metabolites,
  in the amount unit, read by the audits); the sink amounts for the `urine`, `feces` and
  `metabolized` matrices.
- **Parameters** are named from the system and compound: `CO`, `V_<organ>`, `Q_<organ>`, `GFR`,
  `BW`, `<C>_FU`, `<C>_BP`, `<C>_KP_<organ>`, `<C>_CLINT`, `<C>_KA`, `<C>_FA`, `<C>_KT`, `<C>_KGE`,
  `<C>_VMAX_SEC`, `<C>_KM_SEC`, `<C>_PS_<organ>`, `<C>_FM_<metabolite>`, `<P>_KI`, `<P>_KINACT`,
  `<P>_KIAPP`, `<P>_EMAX`, `<P>_EC50`, `<enzyme>_KDEG`, and the residual parameters
  `SIGMA_PROP_<observation>` and `SIGMA_ADD_<observation>` (role `residual`). Under allometry a
  scaled parameter is `<id>_REF` with an individual parameter `<id> = <id>_REF (BW/BW_REF)^e` and
  `BW` a covariate with the declared default; every id is in the construct map.
- The **well-stirred liver**: hepatic elimination `CLint fu_p / BP` acts on the liver's blood
  concentration `C_liver / Kp_liver × BP`, so the steady-state hepatic blood clearance is
  `Q_H fu_b CLint / (Q_H + fu_b CLint)` with `fu_b = fu_p / BP`, which the tests hold against the
  closed form and the evidence against Pang and Rowland's expression. The liver takes the hepatic
  artery and the portal organs' venous blood; a non-eliminating organ is a pure
  perfusion-limited exchange.
- **Units.** Every state, output and parameter carries its unit; the plan's unit audit must verify
  every quantity or compilation refuses by name (`unit_report.unverified` is never allowed to be
  non-empty).

The **translation certificate** (`mantra_interop::TranslationCertificate`) names every source
construct and the class of its translation (every one `Exact` in slices 0 to 2: the compiler
writes what the documents declare and nothing is approximated), and the **construct map** lists
each construct's states, parameters, reactions, outputs and inputs, the mass ledgers (which sinks
and metabolite states close each compound's balance) and the endpoint map (observation to
endpoint to output, analyte, matrix, unit). Both sit in `ModelPackage.extensions["pbpk"]`, outside
the semantic hash (the compile step asserts the hash with and without the extension is the same),
and `--certificate FILE` writes them on their own.

`mantra pbpk audit` reports the system's flow balance (organ flows against the cardiac output,
`FLOW_BALANCE_TOLERANCE = 1e-6` relative; the portal organs' flows are part of the liver's
inflow, not its own arterial flow), the volume balance, the plan's unit report, the reaction proof,
and with `--protocol` the **mass ledger** of each compound along every arm without a perpetrator:
the states on a grid, `dosed − body − sinks − metabolites` at each grid time, the largest
relative residual, and the grid rows where an output failed (kept and counted, never dropped).

## Slice 1: the model library

- **Templates.** `whole_body` takes every organ of the system; `organs: {include: [...]}` takes a
  declared subset and requires it to close the circulation: a `rest` organ of kind `rest_of_body`
  so the venous return equals the cardiac output. The lung, arterial and venous pools are always
  present.
- **Tissue submodels.** `perfusion_limited` (one state, `Q (C_art − C_T/Kp × BP)`) and
  `permeability_limited` (a vascular and a tissue space exchanging at the compound's declared `PS`
  for that organ, the vascular space the organ's declared `vascular_fraction`). As `PS → ∞` the
  two-space organ reduces to a perfusion-limited one with `Kp' = BP f_vas + Kp (1 − f_vas)`; the
  tests and the evidence check that limit. A compound (or metabolite) without a `PS` for a
  permeability-limited organ is refused by name: no default permeability exists.
- **Partition coefficients.** `supplied` (given per organ, with a declared basis), or predicted
  by a **named published method**: `poulin_theil` (Poulin and Theil 2002, the tissue-composition
  equation with the octanol:water or vegetable oil:water lipophilicity as declared) or
  `rodgers_rowland` (Rodgers and Rowland 2005 for moderate to strong bases, 2006 for acids, weak
  bases, neutrals and zwitterions, by the declared ionization). The method's inputs it read and the
  compound properties it did not use are both in the construct map, and the method name is a
  parameter annotation. There is no house method and no blend.
- **Blood and plasma.** `fraction_unbound_plasma` and `blood_to_plasma_ratio` are the compound's;
  the blood outputs are plasma outputs times `BP`, the unbound outputs plasma times `fu_p`, and
  tissue unbound concentrations are `C_T fu_p / Kp` (the Kp as a plasma-referenced partition; an
  unbound-tissue report under a different basis is not offered).
- **Metabolites.** A metabolite is a compound with its own disposition, formed from the parent's
  hepatic flux at `fraction_formed` (stoichiometry `fm × M_met / M_parent`), the rest leaving by
  `A_<parent>_metabolized`. A metabolite has its own partition method and clearances, and its own
  observations (`analyte: {metabolite: id}`).
- **Oral absorption.** A single depot (`rate`, `fraction_absorbed`, the rest to feces) or the
  **compartmental absorption and transit** model (Yu and Amidon 1999): a stomach emptying at
  `gastric_emptying`, `segments` transit compartments at `transit_rate`, absorption at `rate` from
  each, the amount leaving the last segment unabsorbed to feces. Both route the absorbed amount to
  the gut tissue's vascular inflow, so it is subject to first pass.
- **Renal elimination.** Glomerular filtration (`GFR fu_p` on the arterial plasma) and
  Michaelis-Menten secretion (`Vmax C_u / (Km + C_u)`), both to the explicit `A_<C>_urine` sink.
- **IVIVE.** `hepatic_clearance: {in_vitro: {assay, clearance, fraction_unbound_incubation,
  provenance}}` with the assay basis `microsomes` (per mg microsomal protein, scaled by MPPGL) or
  `hepatocytes` (per million cells, scaled by hepatocellularity) and the liver mass; the scaled
  `CLint` and every factor used are written to the construct map with the declared provenance.
  The demo oral compound's 60 µL/min/mg with `fu_inc` 0.8 scales to 324 L/h, held by a test.
- **Exposure metrics** (`auc`, `cmax`, `tmax`, `value_at_end` over a declared window) are the
  engine's derived metrics (`mantra_engine::derived_metrics`, `integral`, `maximum`,
  `time_of_maximum`, `value_at_time`) on the compiled plan's endpoints; no quadrature of a sampled
  curve. An exposure ratio names a metric and two arms; it is paired per subject.
- **Calibration** is `mantra qsp fit` on the compiled package: the protocol's arms become a QSP
  protocol's experiments, the observations its endpoints, and the request names
  `DeterministicMechanisticLikelihood` or `WeightedResidualCost` (`mantra-qsp`'s objectives,
  unchanged), the estimated parameters free and every other population parameter held. The result
  is a `mantra.qsp-fit-result/v1alpha1`, refused by every marginal-fit reader as before. No
  objective is new, and no fit is called anything else.

## Slice 2: populations, IVIVE provenance, DDI, trials

- **Virtual populations** reuse `mantra qsp cohort` unchanged: the population's variations become
  the cohort's axes (log-normal by CV or by `sd_log`, uniform on a chart; bounds), its constraints
  and plausibility rules the cohort's, and the draw is keyed per candidate so the ledger is the
  same at any thread count. The population report counts `requested`, `accepted`, `rejected` by
  rule and `failed` by stage; every candidate is a ledger row with its status. A protocol arm with a
  perpetrator is refused for a population by name (the covariate series it needs belongs to the
  trial step).
- **Drug-drug interactions.** A declared `interaction` names the perpetrator compound, the
  victim's enzyme and the covariate that carries the perpetrator's unbound liver concentration.
  Mechanisms are the perpetrator compound's: reversible inhibition (`CLint × E / (1 + I/Ki)`),
  mechanism-based inactivation (`kinact I / (KI,app + I) × E`) and induction (synthesis
  `kdeg (1 + Emax I / (EC50 + I))`) on an enzyme turnover `E` with degradation `kdeg E`. The
  **perpetrator is compiled as its own package** on the same system and template (perfusion-limited
  tissues, one internal observation `liver_unbound`) and simulated first in a trial arm; its
  unbound liver concentration at the protocol's `series_step` is handed to the victim as a
  step-forward series covariate (`bind_series_backed_covariates`). The interaction is
  one-directional and the step is a declared resolution the trial report names (halve it to see
  the ratio's sensitivity). A smooth-imputed series was tried and set aside: the engine's derived
  metrics refuse it by name because a closed-form kernel resamples it only at record times, and a
  step series is what a declared step means.
- **Virtual trials.** `mantra pbpk trial` simulates each arm over the typical subject or, with a
  population ledger, every accepted candidate (`package_at` sets the candidate's values and the
  package is recompiled per subject; the perpetrator shares the system's physiology but not the
  victim's compound draws). The report holds every sampled prediction, every metric row with its
  status, each ratio paired per subject, and summaries (geometric mean, median, 5th and 95th
  percentiles, minimum, maximum) over the rows that evaluated, with `requested` and `evaluated`
  counts; a subject-arm that fails is a named `failures` entry, never dropped. The report's digest
  excludes the thread count and is the same at 1 and many threads (held by a test).
- **Credibility.** A plan declares the context of use, the model's influence and consequence,
  verification activities (`flow_balance`, `unit_audit`, `reaction_proof`, `mass_conservation`
  with a tolerance, `reproducibility` over declared thread counts) and validation activities (an
  exposure metric or the concentrations within a declared fold of observed values on the typical
  subject). The report gives each activity `held`, `failed` or `not_run` with its evidence, counts
  by category, and keeps verification, validation and context of use apart. A plan with no
  validation activity gets a report that says so; the statement is always present.

## Refusals

Each is by name, with the construct named:

- a unit that does not read, or a quantity whose dimension differs from the field's;
- a system whose organ flows do not sum to the cardiac output, or whose compositions sum past one;
- a template subset without a `rest_of_body` organ, or an organ the system does not declare;
- a permeability-limited organ with no `PS` for a compound or metabolite;
- a predicted partition method without the properties it reads (`poulin_theil` without `log_p`;
  `rodgers_rowland` without the ionization);
- an observation of a matrix the model does not produce (a metabolite not declared, urine without
  renal clearance, feces without an oral route);
- a regimen whose amount is not a positive finite dose (the event layer's rule, stated at the
  protocol first; an arm that gives nothing has no regimens and predicts zero everywhere);
- a protocol arm with a perpetrator in `population` or `calibrate`, or an interaction without a
  perpetrator compound given to `--compound`;
- a plan whose unit audit leaves a quantity unverified, or whose reactions proof fails.

## Decisions

- The compiled package is the boundary. There is no PBPK runtime; `mantra-pbpk` is a compiler,
  a protocol translator and a report writer over the engine, `mantra-qsp` and the derived metrics.
- Perpetrator exposure comes by series covariate and not by a coupled two-compound ODE because the
  grammar's `generic_ode` dosing has two routes (`iv`, `extravascular`) for one administered
  compound; coupling two dosed compounds in one package is slice 5 work.
- Partition predictions name their paper. Where a tissue composition the method needs is not in
  the system, compilation refuses rather than substituting a default.
- A reduced template must close the circulation; the compiler does not invent a lumped
  compartment.
- Thread invariance: the trial report and the population ledger are byte-identical across
  thread counts; the trial digest nulls the thread count before hashing.

## Evidence

`validation/pbpk/` (on demand, `just on-demand pbpk-evidence`): a NumPy/SciPy reference solve
written from the fixtures (never from the crate's equations) holds the compiled package's
predictions on the IV, oral and DDI demos to declared tolerances; the steady-state infusion against
the well-stirred closed form; the mass ledger; dose linearity; the permeability limit; the zero
dose; and the Poulin-Theil and Rodgers-Rowland values against hand calculation. Method credits are
in `docs/references/methods.json` (`mantra references pbpk`); each credit's status is `pending`
until the source text is read.
