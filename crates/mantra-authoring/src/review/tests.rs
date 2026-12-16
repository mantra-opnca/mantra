use serde_json::{json, Value};

use super::*;
use crate::test_support::{examples, fixture, model_files};
use crate::{apply_operations, Gate, TransformOperation};

fn package(bytes: &[u8]) -> ModelPackage {
    serde_json::from_value(crate::package_document(bytes, Gate::Load).unwrap()).unwrap()
}

fn oral() -> ModelPackage {
    package(&fixture("fixtures/one_compartment_oral.model.json"))
}

fn edited(operations: &[TransformOperation]) -> ModelPackage {
    let out = apply_operations(
        &fixture("fixtures/one_compartment_oral.model.json"),
        operations,
        Gate::Load,
    )
    .unwrap();
    package(&out.bytes)
}

/// The review reads any model the repository holds, and says of each that it proves nothing.
#[test]
fn every_fixture_is_reviewed_and_the_report_says_what_it_is() {
    let mut reviewed = 0;
    for path in model_files() {
        let bytes = std::fs::read(&path).unwrap();
        let Ok(loaded) = mantra_model::load_model_package(&bytes) else {
            continue;
        };
        let report = review(&loaded.package);
        assert_eq!(report.schema_version, MODEL_REVIEW_SCHEMA);
        assert_eq!(report.notice, REVIEW_NOTICE);
        assert_eq!(report.semantic_hash.is_some(), report.status.ready);
        // No covariate is ever reported bound by the package alone.
        assert!(report
            .covariates
            .iter()
            .all(|c| c.binding == Binding::RequiresBinding));
        // The report round-trips, and renders.
        let value = serde_json::to_value(&report).unwrap();
        assert_eq!(
            serde_json::from_value::<ModelReview>(value).unwrap(),
            report
        );
        assert!(render(&report).contains("An audit aid"));
        reviewed += 1;
    }
    assert!(reviewed > 100, "{reviewed}");
}

#[test]
fn a_variance_is_labelled_a_variance_with_its_standard_deviation_and_correlation() {
    let report = review(&oral());
    let block = &report.random_effects[0];
    assert_eq!(block.id, "IIV");
    assert_eq!(block.level, json!("subject"));
    assert_eq!(block.declared_by, "covariance");
    let eta_ka = block.effects.iter().find(|e| e.id == "ETA_KA").unwrap();
    assert_eq!(eta_ka.variance, Some(0.16));
    assert_eq!(eta_ka.sd, Some(0.4));
    assert_eq!(
        eta_ka.readers.consumers(),
        ["individual Ka_i", "component PK", "block IIV"]
    );
    assert_eq!(block.correlations.len(), 1);
    let cell = &block.correlations[0];
    assert_eq!(
        (cell.row.as_str(), cell.column.as_str()),
        ("ETA_V", "ETA_CL")
    );
    assert_eq!(cell.covariance, 0.01);
    assert!((cell.correlation - 0.01 / 0.09).abs() < 1e-15);

    // The mistake the review is for: 0.3 typed as a variance where an SD of 0.3 was meant
    // reads back as an SD of 0.548, not 0.3.
    let mistaken = review(&edited(&[TransformOperation::SetCovariance {
        row: "ETA_CL".into(),
        column: "ETA_CL".into(),
        value: 0.3,
    }]));
    let eta_cl = &mistaken.random_effects[0].effects[0];
    assert_eq!(eta_cl.variance, Some(0.3));
    assert!((eta_cl.sd.unwrap() - 0.5477225575051661).abs() < 1e-15);
    let text = render(&mistaken);
    assert!(
        text.contains("ETA_CL: variance 0.3 (sd 0.547723); read by individual CL_i expression"),
        "{text}"
    );
    assert!(text.contains("random effects (variances and covariances)"));
}

/// How an effect enters is read from the expression's structure, and anything that is not
/// exactly a named form is `other`.
#[test]
fn a_mapping_is_recognized_by_structure_or_called_other() {
    let report = review(&oral());
    for individual in &report.individual_parameters {
        assert_eq!(individual.mapping, "exponential", "{}", individual.id);
    }
    let declarations = Declarations::of_model(&oral().scientific_model);
    let set = |text: &str| TransformOperation::SetExpression {
        individual: "CL_i".into(),
        expression: parse(text, &declarations).unwrap(),
    };
    let mapping = |text: &str| -> String {
        review(&edited(&[set(text)])).individual_parameters[0]
            .mapping
            .clone()
    };
    assert_eq!(mapping("CL + ETA_CL"), "additive");
    assert_eq!(mapping("CL * (1 + ETA_CL)"), "proportional");
    assert_eq!(mapping("CL"), "none");
    // Near misses are not guessed at.
    assert_eq!(mapping("exp(ETA_CL) * CL"), "other");
    assert_eq!(mapping("CL * exp(2 * ETA_CL)"), "other");
    assert_eq!(mapping("CL * exp(ETA_CL + ETA_V)"), "other");
    assert_eq!(mapping("CL * V * exp(ETA_CL)"), "other");
    assert_eq!(mapping("CL * (covariate(WT) / 70) * exp(ETA_CL)"), "other");
}

#[test]
fn slots_routes_and_residual_scales_are_stated() {
    let report = review(&oral());
    let component = &report.components[0];
    assert_eq!(component.kind, "one_compartment_linear");
    assert_eq!(
        component.settings["administration"],
        "extravascular_first_order"
    );
    let slots: Vec<(&str, &str)> = component
        .slots
        .iter()
        .map(|s| (s.slot.as_str(), s.individual.as_str()))
        .collect();
    assert_eq!(
        slots,
        [
            ("absorption_rate", "Ka_i"),
            ("clearance", "CL_i"),
            ("volume", "V_i")
        ]
    );
    assert_eq!(
        component.slots[0].expression.as_deref(),
        Some("Ka * exp(ETA_KA)")
    );
    let FromPlan::Available { value: routes } = &component.routes else {
        panic!("a compiling model has its routes");
    };
    assert!(!routes.routes.is_empty());
    assert!(routes
        .dose_quantities
        .iter()
        .any(|q| q.quantity == "amount" && q.source == "dose_record"));

    let endpoint = &report.endpoints[0];
    assert_eq!(endpoint.likelihood, "combined_normal");
    assert!(endpoint.law.lines[0].contains("variances add"));
    let sigma_add = &endpoint.law.parameters[0];
    assert_eq!(sigma_add.field, "sigma_add");
    assert_eq!(sigma_add.parameter, "SIGMA_ADD");
    assert_eq!(sigma_add.value, Some(0.05));
    assert_eq!(sigma_add.unit.as_deref(), Some("mg/L"));
    assert_eq!(sigma_add.meaning.as_deref(), Some("sd"));
    let sigma = report
        .parameters
        .iter()
        .find(|p| p.id == "SIGMA_ADD")
        .unwrap();
    assert_eq!(sigma.readers.consumers(), ["endpoint DV"]);
    assert_eq!(
        sigma.readers.readers[0].relation,
        references::Relation::LikelihoodBinding
    );
    assert_eq!(sigma.role, "residual");
    assert!(report.covariates.is_empty());
    // Every field of this plain model is restated by a section.
    assert_eq!(report.coverage.generic, 0, "{:#?}", report.coverage.entries);
    assert_eq!(report.coverage.unavailable, 0);
    let text = render(&report);
    assert!(
        text.contains("sigma_add = SIGMA_ADD: 0.05 mg/L (scale: sd)"),
        "{text}"
    );
    assert!(text.contains("CL_i = CL * exp(ETA_CL) [L/h]  mapping: exponential"));
    assert!(text.contains("cov(ETA_V, ETA_CL) = 0.01 (correlation 0.111111)"));
    assert!(text.contains("none read"));
}

/// A covariate the model reads is listed with its readers and `requires_binding`; a draft that
/// does not compile keeps its document sections and says the plan's are unavailable.
#[test]
fn a_covariate_requires_binding_and_a_draft_says_what_is_unavailable() {
    let covariate = package(&fixture(
        "validation/basic/fixtures/simple_covariate.model.json",
    ));
    let report = review(&covariate);
    assert_eq!(report.covariates.len(), 1);
    assert_eq!(report.covariates[0].id, "WT");
    assert_eq!(
        report.covariates[0].readers.consumers(),
        ["individual CL_i", "component PK"]
    );
    assert_eq!(report.covariates[0].binding, Binding::RequiresBinding);
    let text = render(&report);
    assert!(
        text.contains("WT: read by individual CL_i expression; component PK clearance via CL_i; requires binding (no events given)"),
        "{text}"
    );
    let binding: Value = serde_json::to_value(&report.covariates[0].binding).unwrap();
    assert_eq!(binding, json!({"state": "requires_binding"}));

    let draft = review(&edited(&[TransformOperation::RemoveIndividual {
        id: "Ka_i".into(),
    }]));
    assert!(!draft.status.ready && draft.semantic_hash.is_none());
    assert_eq!(draft.individual_parameters.len(), 2);
    let component = &draft.components[0];
    assert!(matches!(component.routes, FromPlan::Unavailable { .. }));
    let slot = component
        .slots
        .iter()
        .find(|s| s.individual == "Ka_i")
        .unwrap();
    assert_eq!(slot.expression, None);
    let text = render(&draft);
    assert!(
        text.contains("absorption_rate <- Ka_i (not declared)"),
        "{text}"
    );
    assert!(text.contains("routes: unavailable"));
    assert!(text.contains("draft: does not compile"));
}

#[test]
fn a_mixture_is_restated_and_every_field_is_counted_once() {
    let mixture = model_files()
        .into_iter()
        .filter(|p| p.to_string_lossy().contains("population_mixture/fixtures"))
        .map(|p| package(&std::fs::read(p).unwrap()))
        .find(|p| p.scientific_model.population_mixture.is_some())
        .expect("a mixture fixture");
    let report = review(&mixture);
    let restated = report
        .population_mixture
        .as_ref()
        .expect("a mixture section");
    assert!(restated.classes.len() >= 2);
    let coverage = &report.coverage;
    assert_eq!(
        coverage.fields,
        coverage.interpreted + coverage.generic + coverage.unavailable
    );
    assert_eq!(coverage.entries.len(), coverage.fields);
    assert!(render(&report).contains(&format!("population mixture {}", restated.id)));
}

/// What a front end learned from the events is printed as it was recorded: a declared
/// covariate with its detail, a refused one with the refusal, and the data section whole.
#[test]
fn a_binding_and_the_data_section_are_printed_as_recorded() {
    let mut report = review(&package(&fixture(
        "validation/basic/fixtures/simple_covariate.model.json",
    )));
    report.covariates[0].binding = Binding::Declared {
        detail: "a series in kg".into(),
    };
    report.data =
        Some(json!({"events": "trial.events.json", "records": {"observed": 12, "censored": 3}}));
    let text = render(&report);
    assert!(
        text.contains("via CL_i; declared by the events (a series in kg)"),
        "{text}"
    );
    assert!(
        text.contains("\ndata\n  {\n    \"events\": \"trial.events.json\""),
        "{text}"
    );
    assert!(text.contains("\"censored\": 3"));
    report.covariates[0].binding = Binding::Refused {
        reason: "covariate `WT` is not declared".into(),
    };
    assert!(render(&report).contains("via CL_i; REFUSED: covariate `WT` is not declared"));
    assert_eq!(
        serde_json::to_value(&report.covariates[0].binding).unwrap()["state"],
        "refused"
    );
}

/// Every model the repository holds prints: each parameter, effect, endpoint and covariate the
/// review lists is on the page.
#[test]
fn the_text_view_names_everything_the_review_lists() {
    for path in model_files() {
        let bytes = std::fs::read(&path).unwrap();
        let Ok(loaded) = mantra_model::load_model_package(&bytes) else {
            continue;
        };
        let report = review(&loaded.package);
        let text = render(&report);
        assert!(text.contains(REVIEW_NOTICE), "{}", path.display());
        // A network's weights are counted with their network, never one per line.
        let weights: Vec<&String> = report
            .networks
            .iter()
            .flat_map(|n| &n.weight_parameters)
            .collect();
        for network in &report.networks {
            assert!(text.contains(&format!(
                "{} weight and bias parameters of network {}",
                network.weight_parameters.len(),
                network.id
            )));
        }
        for id in report
            .parameters
            .iter()
            .map(|p| &p.id)
            .filter(|id| !weights.contains(id))
            .chain(report.endpoints.iter().map(|e| &e.id))
            .chain(report.covariates.iter().map(|c| &c.id))
            .chain(
                report
                    .random_effects
                    .iter()
                    .flat_map(|b| b.effects.iter().map(|e| &e.id)),
            )
        {
            assert!(text.contains(id.as_str()), "{}: {id}", path.display());
        }
    }
}

// Issue #407: the library is discovered from its metadata, and the facts below are stated
// independently of the review (from the papers' models as the examples declare them), never read
// back from its own output.

fn example(slug: &str) -> ModelPackage {
    let found = examples()
        .into_iter()
        .find(|e| e.slug == slug)
        .unwrap_or_else(|| panic!("no example {slug}"));
    package(&std::fs::read(found.model).unwrap())
}

fn endpoint<'a>(report: &'a ModelReview, id: &str) -> &'a EndpointReview {
    report.endpoints.iter().find(|e| e.id == id).unwrap()
}

fn law_parameter<'a>(endpoint: &'a EndpointReview, parameter: &str) -> &'a law::LawParameter {
    endpoint
        .law
        .parameters
        .iter()
        .find(|p| p.parameter == parameter)
        .unwrap_or_else(|| panic!("{} reads no {parameter}", endpoint.id))
}

fn readers_of(report: &ModelReview, id: &str) -> Vec<String> {
    let parameter = report
        .parameters
        .iter()
        .find(|p| p.id == id)
        .map(|p| &p.readers);
    let effect = report
        .random_effects
        .iter()
        .flat_map(|b| &b.effects)
        .find(|e| e.id == id)
        .map(|e| &e.readers);
    let covariate = report
        .covariates
        .iter()
        .find(|c| c.id == id)
        .map(|c| &c.readers);
    parameter
        .or(effect)
        .or(covariate)
        .unwrap_or_else(|| panic!("{id} is not reviewed"))
        .readers
        .iter()
        .map(references::Reader::text)
        .collect()
}

/// Every example the library declares is reviewed: the report round-trips and renders, every
/// field is counted once, every claim a section made names a field the model has, the reference
/// walk classifies every string, and every likelihood field of an example is interpreted.
#[test]
fn every_example_is_reviewed_with_every_field_accounted_for() {
    let mut reviewed = 0;
    for entry in examples() {
        if let Some(events) = &entry.events {
            assert!(events.is_file(), "{}: {}", entry.slug, events.display());
        }
        let loaded = package(&std::fs::read(&entry.model).unwrap());
        let (report, claims) = project(&loaded);
        let model = serde_json::to_value(&loaded.scientific_model).unwrap();
        for pointer in claims.pointers() {
            assert!(
                model.pointer(pointer).is_some(),
                "{}: a claim names no field: {pointer}",
                entry.slug
            );
        }
        let coverage = &report.coverage;
        assert_eq!(
            coverage.fields,
            coverage.interpreted + coverage.generic + coverage.unavailable,
            "{}",
            entry.slug
        );
        assert!(
            coverage.references.complete,
            "{}: {:?}",
            entry.slug, coverage.references
        );
        assert_eq!(coverage.unavailable, 0, "{}", entry.slug);
        for field in &coverage.entries {
            if field.path.contains("/likelihood/") {
                assert!(
                    matches!(field.state, ledger::FieldState::Interpreted { .. }),
                    "{}: {} is not interpreted",
                    entry.slug,
                    field.path
                );
            }
        }
        let value = serde_json::to_value(&report).unwrap();
        assert_eq!(
            serde_json::from_value::<ModelReview>(value).unwrap(),
            report
        );
        let text = render(&report);
        assert!(text.contains(REVIEW_NOTICE), "{}", entry.slug);
        assert!(
            !text.contains("emissions[0]"),
            "{}: a path stands for a law",
            entry.slug
        );
        // A package is reviewed as it is: its bytes and hash are not touched.
        assert_eq!(review(&loaded), report);
        reviewed += 1;
    }
    assert!(reviewed > 0);
}

#[test]
fn a_library_family_is_named_with_its_link_and_its_parameters_meanings() {
    // Binary logistic: P(AE = 1) = expit(logit), Bernoulli.
    let report = review(&example("binary-logistic-exposure-response"));
    let ae = endpoint(&report, "AE");
    assert_eq!(ae.law.families, ["bernoulli"]);
    assert_eq!(ae.law.lines, ["y ~ bernoulli(theta = expit(pred))"]);
    assert!(readers_of(&report, "SLOPE")
        .contains(&"endpoint AE prediction.output via output LOGIT_P".to_string()));

    // Seizure counts: NB2 with mean pred and dispersion phi, Var = mu + mu^2 / phi.
    let report = review(&example("seizure-counts"));
    let seizures = &report.endpoints[0];
    assert_eq!(seizures.law.families, ["neg_binomial_2"]);
    let phi = law_parameter(seizures, "PHI");
    assert_eq!(phi.field, "phi");
    assert_eq!(
        phi.meaning.as_deref(),
        Some("dispersion (variance = mu + mu^2 / phi)")
    );

    // Proportional odds: P(y <= k) = expit(c_k - eta), c_1 then positive increments.
    let report = review(&example("ordinal-proportional-odds"));
    let ordinal = &report.endpoints[0];
    assert_eq!(ordinal.law.families, ["ordered_logistic"]);
    assert_eq!(
        law_parameter(ordinal, "C1").meaning.as_deref(),
        Some("first cutpoint")
    );
    for increment in ["D2", "D3"] {
        assert_eq!(
            law_parameter(ordinal, increment).meaning.as_deref(),
            Some("cutpoint increment (c_k = c_(k-1) + d_k)")
        );
    }
    assert!(ordinal.law.lines[0]
        .starts_with("y ~ ordered_logistic(eta = pred, c1 = C1, d2 = D2, d3 = D3)"));
}

#[test]
fn the_friberg_equations_outputs_and_readers_are_stated() {
    let report = review(&example("friberg-myelosuppression"));
    let component = &report.components[0];
    assert_eq!(component.states, ["A", "PROL", "T1", "T2", "T3", "CIRC"]);
    assert_eq!(component.derivatives[0].left, "d(A)/dt");
    assert_eq!(component.derivatives[0].right, "-(CL / V) * A");
    assert_eq!(component.derivatives.len(), 6);
    assert!(!component.initial_state.is_empty());
    // CL and V are read by the drug's elimination, GAMMA by the feedback: never "unused".
    assert!(readers_of(&report, "CL").contains(&"component MYELO d(A)/dt".to_string()));
    assert!(readers_of(&report, "GAMMA").contains(&"component MYELO d(PROL)/dt".to_string()));
    let v = readers_of(&report, "V");
    assert!(v.contains(&"output CP expression".to_string()), "{v:?}");
    assert!(
        v.contains(&"endpoint CONC prediction.output via output CP".to_string()),
        "{v:?}"
    );
    // Each endpoint carries its output's definition.
    assert_eq!(
        endpoint(&report, "CONC").prediction_definition.as_deref(),
        Some("CP = A / V  [mg/L]")
    );
    let text = render(&report);
    assert!(
        text.contains("CONC: output CP = A / V  [mg/L] of MYELO under proportional_normal"),
        "{text}"
    );
    assert!(text.contains("d(A)/dt = -(CL / V) * A"));
}

#[test]
fn a_shared_chain_member_reads_as_a_conditional_law_with_its_scales_and_scopes() {
    let report = review(&example("hmm-fev1-pro-bivariate"));
    let fev1 = endpoint(&report, "FEV1");
    assert_eq!(
        fev1.law.lines[1],
        "  remission: normal(mu = pred, sigma = SIG_F)"
    );
    assert_eq!(
        fev1.law.lines[2],
        "  exacerbation: normal(mu = pred + SHIFT_F, sigma = SIG_F)"
    );
    // The joint law is never presented as an independent endpoint.
    assert!(fev1.law.lines[0].contains("never as an independent endpoint"));
    assert!(fev1.law.lines[0].contains("bivariate normal with PRO"));
    // A repeated binding is one row over both states; a shifted mean is an additive shift.
    let sigma = law_parameter(fev1, "SIG_F");
    assert_eq!(sigma.meaning.as_deref(), Some("sd"));
    assert_eq!(sigma.scope, ["every state"]);
    let shift = law_parameter(fev1, "SHIFT_F");
    assert_eq!(shift.field, "shift of mu");
    assert_eq!(shift.meaning.as_deref(), Some("additive shift of the mean"));
    assert_eq!(shift.scope, ["exacerbation"]);
    // The chain's own parameters, effect and covariate are read by the chain.
    for id in [
        "T_RE", "SLP", "PI_E", "T_ER", "RHO_R", "RHO_E", "ETA_RE", "TRT",
    ] {
        assert!(
            readers_of(&report, id)
                .iter()
                .any(|r| r.starts_with("hidden chain copd")),
            "{id}: {:?}",
            readers_of(&report, id)
        );
    }
    let chain = &report.hidden_chains[0];
    assert_eq!(chain.members, ["FEV1", "PRO"]);
    let rho = chain
        .law
        .parameters
        .iter()
        .find(|p| p.parameter == "RHO_R")
        .unwrap();
    assert_eq!(rho.scope, ["remission"]);
}

#[test]
fn network_weights_and_frem_covariates_have_their_typed_relations() {
    let report = review(&example("neural-covariate-effect"));
    let weight = report
        .parameters
        .iter()
        .find(|p| p.id == "EFF_L1_W0_0")
        .unwrap();
    assert_eq!(
        weight.readers.readers[0].relation,
        references::Relation::NetworkWeight
    );
    assert!(readers_of(&report, "EFF_L1_W0_0")
        .contains(&"component PK clearance via network EFF > CL_i".to_string()));
    let network = &report.networks[0];
    assert_eq!(network.layers, ["4 x tanh + bias", "1 x identity + bias"]);
    assert_eq!(network.weight_parameters.len(), 8 + 4 + 4 + 1);

    let report = review(&example("frem-covariates"));
    let frem = report.frem.as_ref().unwrap();
    let wt = frem
        .covariates
        .iter()
        .find(|c| c.covariate == "WT")
        .unwrap();
    assert_eq!(
        (wt.effect.as_str(), wt.transform.as_str()),
        ("Z_WT", "log, reference 70")
    );
    assert!(frem.role.contains("joint likelihood p(y, c_O)"));
    let covariate = report.covariates.iter().find(|c| c.id == "WT").unwrap();
    assert_eq!(
        covariate.readers.readers[0].relation,
        references::Relation::JointCovariateModel
    );
}

/// A composition no example has: a hidden state emitting a mixture of a `normal` and a point
/// mass, the other a `lognormal`. Each `sigma` keeps its own family's meaning at depth three,
/// a binding shared by both states is one row, and differing ones stay apart.
#[test]
fn a_nested_law_outside_the_library_composes_without_its_own_formatter() {
    let likelihood: mantra_model::ObservationLikelihood = serde_json::from_value(json!({
        "kind": "hidden_markov_likelihood",
        "states": [
            { "id": "low", "emission": { "kind": "mixed_likelihood", "components": [
                { "kind": "distribution", "family": "normal", "parameters": {
                    "mu": { "prediction": { "link": "identity" } },
                    "sigma": { "residual": { "id": "S" } } } },
                { "kind": "point_mass", "value": 0.0, "weight": { "residual": { "id": "W" } } }
            ] } },
            { "id": "high", "emission": { "kind": "distribution", "family": "lognormal", "parameters": {
                "mu": { "shifted": { "link": "log", "shift": { "residual": { "id": "UP" } } } },
                "sigma": { "residual": { "id": "S" } } } } }
        ],
        "initial": [{ "state": "low" }, { "state": "high", "logit": { "residual": { "id": "P0" } } }],
        "transitions": [
            { "from": "low", "to": [{ "state": "low" }, { "state": "high", "logit": { "constant": { "value": -2.0 } } }] },
            { "from": "high", "to": [{ "state": "low", "logit": { "residual": { "id": "BACK" } } }, { "state": "high" }] }
        ]
    }))
    .unwrap();
    let values = law::Values::from([("S".to_string(), (0.2, "mg/L".to_string()))]);
    let (law, claims) = law::law(
        "Y",
        &likelihood,
        "/endpoints/0/likelihood",
        &[],
        &values,
        &Declarations::default(),
    );
    assert_eq!(law.families, ["normal", "lognormal"]);
    assert_eq!(
        law.lines[1],
        "  low: mixture(reference weight (logit 0): normal(mu = pred, sigma = S); weight logit W: point mass at 0)"
    );
    assert_eq!(
        law.lines[2],
        "  high: lognormal(mu = exp(pred + UP), sigma = S)"
    );
    let rows: Vec<(&str, &str, Option<&str>, Vec<&str>)> = law
        .parameters
        .iter()
        .map(|p| {
            (
                p.parameter.as_str(),
                p.field.as_str(),
                p.meaning.as_deref(),
                p.scope.iter().map(String::as_str).collect(),
            )
        })
        .collect();
    // One id bound in two families is two rows: an SD in one state, an SD of the log in the other.
    assert!(
        rows.contains(&("S", "sigma", Some("sd"), vec!["low"])),
        "{rows:?}"
    );
    assert!(
        rows.contains(&("S", "sigma", Some("sd_of_log"), vec!["high"])),
        "{rows:?}"
    );
    assert!(rows.contains(&(
        "UP",
        "shift of mu",
        Some("shift of mu on the log scale"),
        vec!["high"]
    )));
    assert!(rows.iter().any(|r| r.0 == "W" && r.3 == ["low"]));
    assert!(rows.iter().any(|r| r.0 == "P0") && rows.iter().any(|r| r.0 == "BACK"));
    assert!(
        law.lines
            .contains(&"  from low: low reference, high logit -2".to_string()),
        "{:?}",
        law.lines
    );
    assert!(claims
        .iter()
        .any(|c| c == "/endpoints/0/likelihood/states/0/emission/components/1/weight"));
}

/// A field the review has no section for is listed generically, never counted interpreted
/// because its parent was summarized; a string the walk cannot classify is `unavailable`.
#[test]
fn an_added_field_falls_to_generic_and_an_unclassified_string_to_unavailable() {
    let oral = oral();
    let (_, claims) = project(&oral);
    let mut document = serde_json::to_value(&oral).unwrap();
    let likelihood = &mut document["scientific_model"]["endpoints"][0]["likelihood"];
    likelihood["a_test_only_field"] = json!({ "depth": 3.0, "names": "SIGMA_ADD" });
    let index = references::ReferenceIndex::new(&document);
    let coverage = ledger::coverage(
        &document["scientific_model"],
        &claims,
        index.coverage.clone(),
    );
    let state = |path: &str| {
        coverage
            .entries
            .iter()
            .find(|e| e.path == path)
            .map(|e| e.state.clone())
            .unwrap_or_else(|| panic!("{path} is not listed"))
    };
    assert_eq!(
        state("/endpoints/0/likelihood/a_test_only_field/depth"),
        ledger::FieldState::Generic
    );
    assert!(matches!(
        state("/endpoints/0/likelihood/a_test_only_field/names"),
        ledger::FieldState::Unavailable { .. }
    ));
    // Its siblings stay interpreted, and the reader listing says it may be incomplete.
    assert!(matches!(
        state("/endpoints/0/likelihood/sigma_add"),
        ledger::FieldState::Interpreted { .. }
    ));
    assert!(
        !index
            .readers(crate::rename::IdClass::Parameter, "SIGMA_PROP")
            .complete
    );
}
