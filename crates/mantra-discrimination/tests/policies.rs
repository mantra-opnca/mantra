//! Issue #238: what a request is refused for on its own, every statistic as the declared
//! function of one dataset's evidence, and a dataset's status under the rule that reads it.

use std::collections::BTreeMap;
use std::path::PathBuf;

use mantra_discrimination::dataset::{
    status_of, without_endpoints, DatasetStatus, FitSummary, Pair, RawStatus,
};
use mantra_discrimination::request::{
    CompositeNull, Decision, DesignSpec, EndpointConstraint, NominalReference, PowerGate,
    PrecisionStop, SampleSize, Side, StartSpec, StatisticSpec, ThresholdSpec, TruthPoint,
    TypeOneGate,
};
use mantra_discrimination::statistic::{
    statistic, EndpointEvidence, Evidence, PairContext, UnitSummary,
};
use mantra_discrimination::DiscriminationRequest;
use mantra_model::{ModelPackage, RuntimePolicy};

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../validation/model_discrimination/fixtures")
}

fn package(name: &str) -> ModelPackage {
    mantra_model::load_model_package(&std::fs::read(fixtures().join(name)).unwrap())
        .unwrap()
        .package
}

fn request(name: &str) -> DiscriminationRequest {
    serde_json::from_slice(&std::fs::read(fixtures().join(name)).unwrap()).unwrap()
}

/// The nested likelihood-ratio request: a fixed threshold, a null and an alternative scenario.
fn nested() -> DiscriminationRequest {
    request("nested_accelerators_smoke.request.json")
}

fn empirical(scenario: &str, level: f64) -> ThresholdSpec {
    ThresholdSpec::Empirical {
        scenario: scenario.into(),
        level,
        composite: CompositeNull::PlugIn,
    }
}

fn nominal(reference: NominalReference, regular: bool) -> ThresholdSpec {
    ThresholdSpec::Nominal {
        reference,
        level: 0.05,
        regular,
    }
}

fn standardized() -> StatisticSpec {
    StatisticSpec::LogScoreDifference { standardized: true }
}

type Edit = Box<dyn Fn(&mut DiscriminationRequest)>;

fn edit(change: impl Fn(&mut DiscriminationRequest) + 'static) -> Edit {
    Box::new(change)
}

#[test]
fn a_request_is_refused_by_name_for_what_it_alone_shows() {
    let cases: Vec<(&str, Edit)> = vec![
        (
            "schema_version must be mantra.model-discrimination-request/v1alpha1, not other",
            edit(|r| r.schema_version = "other".into()),
        ),
        (
            "interval_level must lie strictly between 0 and 1, not 1",
            edit(|r| r.interval_level = 1.0),
        ),
        (
            "model a: max_iterations is zero",
            edit(|r| r.models.a.fit.max_iterations = 0),
        ),
        (
            "model b: two starts are named `package`",
            edit(|r| r.models.b.fit.starts = vec![StartSpec::Package, StartSpec::Package]),
        ),
        (
            "both models start from the other's fit",
            edit(|r| {
                r.models.a.fit.starts = vec![StartSpec::FromFitOfOther {
                    mappings: BTreeMap::new(),
                }]
            }),
        ),
        (
            "likelihood_ratio: negative_tolerance must be finite and >= 0",
            edit(|r| {
                r.statistic = StatisticSpec::LikelihoodRatio {
                    restricted: Side::A,
                    negative_tolerance: -1.0,
                }
            }),
        ),
        (
            "weighted_endpoint_utility: no endpoint has a weight",
            edit(|r| {
                r.statistic = StatisticSpec::WeightedEndpointUtility {
                    weights: BTreeMap::new(),
                    shared: 0.0,
                }
            }),
        ),
        (
            "weighted_endpoint_utility: a weight is not finite",
            edit(|r| {
                r.statistic = StatisticSpec::WeightedEndpointUtility {
                    weights: BTreeMap::from([("CP".to_string(), 1.0)]),
                    shared: f64::INFINITY,
                }
            }),
        ),
        (
            "distinguishable_above: `never` would make every dataset indeterminate",
            edit(|r| r.decision.distinguishable_above = Some(ThresholdSpec::Never)),
        ),
        (
            "reject_a_above: the fixed value is not finite",
            edit(|r| r.decision.reject_a_above = ThresholdSpec::Fixed { value: f64::NAN }),
        ),
        (
            "reject_a_above: level must lie strictly between 0 and 1, not 0",
            edit(|r| {
                r.decision.reject_a_above = ThresholdSpec::Nominal {
                    reference: NominalReference::ChiSquare,
                    level: 0.0,
                    regular: true,
                }
            }),
        ),
        (
            "reject_a_above: a nominal threshold needs `regular: true`",
            edit(|r| r.decision.reject_a_above = nominal(NominalReference::ChiSquare, false)),
        ),
        (
            "distinguishable_above: no nominal reference is supported",
            edit(|r| {
                r.decision.distinguishable_above = Some(nominal(NominalReference::ChiSquare, true))
            }),
        ),
        (
            // Model a is restricted, so the chi-square law is the statistic's under a only.
            "reject_b_below: the chi-square reference is the likelihood-ratio statistic's under \
             the restricted model a; it gives `reject_a_above` only",
            edit(|r| r.decision.reject_b_below = nominal(NominalReference::ChiSquare, true)),
        ),
        (
            "reject_a_above: the chi-square reference is the likelihood-ratio statistic's under \
             the restricted model b; it gives `reject_b_below` only",
            edit(|r| {
                r.statistic = StatisticSpec::LikelihoodRatio {
                    restricted: Side::B,
                    negative_tolerance: 0.0,
                };
                r.decision.reject_a_above = nominal(NominalReference::ChiSquare, true);
            }),
        ),
        (
            "reject_a_above: StandardNormal is not a reference distribution of the statistic \
             `likelihood_ratio`",
            edit(|r| r.decision.reject_a_above = nominal(NominalReference::StandardNormal, true)),
        ),
        (
            "reject_a_above: ChiSquare is not a reference distribution of the statistic \
             `aic_difference`",
            edit(|r| {
                r.statistic = StatisticSpec::AicDifference;
                r.decision.reject_a_above = nominal(NominalReference::ChiSquare, true);
            }),
        ),
        (
            "reject_a_above: level must lie strictly between 0 and 1, not 1.5",
            edit(|r| r.decision.reject_a_above = empirical("null", 1.5)),
        ),
        (
            "reject_a_above: the calibration scenario `absent` is not declared",
            edit(|r| r.decision.reject_a_above = empirical("absent", 0.05)),
        ),
        (
            "reject_a_above: scenario `effect` has 2 truth points; a plug-in null has one",
            edit(|r| {
                let second = TruthPoint {
                    id: "beta_1".into(),
                    values: BTreeMap::from([("BETA_WT".to_string(), 1.0)]),
                    weight: None,
                };
                r.scenarios[1].truths.push(second);
                r.decision.reject_a_above = empirical("effect", 0.05);
            }),
        ),
        (
            "reject_a_above: an empirical threshold needs calibration replicates",
            edit(|r| {
                r.replicates.calibration = 0;
                r.decision.reject_a_above = empirical("null", 0.05);
            }),
        ),
        (
            "endpoint constraint on `CP`: max_harm_nll must be finite and >= 0",
            edit(|r| {
                r.decision.endpoint_constraints = vec![EndpointConstraint {
                    endpoint: "CP".into(),
                    max_harm_nll: -0.5,
                }]
            }),
        ),
        (
            "scenario id `no good` must be letters, digits, `_` or `-`",
            edit(|r| r.scenarios[0].id = "no good".into()),
        ),
        (
            "two scenarios are named `null`",
            edit(|r| r.scenarios[1].id = "null".into()),
        ),
        (
            "truth point id `` must be letters, digits, `_` or `-`",
            edit(|r| r.scenarios[1].truths[0].id = String::new()),
        ),
        (
            "scenario `effect`: two truth points are named `beta_0_75`",
            edit(|r| {
                let again = r.scenarios[1].truths[0].clone();
                r.scenarios[1].truths.push(again);
            }),
        ),
        (
            "scenario `effect`, truth `beta_0_75`: a value is not finite",
            edit(|r| {
                r.scenarios[1].truths[0]
                    .values
                    .insert("BETA_WT".into(), f64::NAN);
            }),
        ),
        (
            "scenario `effect`, truth `beta_0_75`: a weight must be positive",
            edit(|r| r.scenarios[1].truths[0].weight = Some(0.0)),
        ),
        (
            "scenario `null`: an indeterminate decision rejects nothing",
            edit(|r| {
                r.scenarios[0].hypothesis.as_mut().unwrap().rejection = Decision::Indeterminate
            }),
        ),
        (
            "design id `n 12` must be letters, digits, `_` or `-`",
            edit(|r| {
                r.designs[0] = DesignSpec::Subjects {
                    id: "n 12".into(),
                    subjects: 12,
                }
            }),
        ),
        (
            "two designs are named `n24`",
            edit(|r| {
                r.designs[0] = DesignSpec::Subjects {
                    id: "n24".into(),
                    subjects: 12,
                }
            }),
        ),
        (
            "design `n12` has no subjects",
            edit(|r| {
                r.designs[0] = DesignSpec::Subjects {
                    id: "n12".into(),
                    subjects: 0,
                }
            }),
        ),
        (
            "stopping: batch is zero",
            edit(|r| {
                r.replicates.stopping = Some(PrecisionStop {
                    batch: 0,
                    max_half_width: 0.05,
                })
            }),
        ),
        (
            "stopping: max_half_width must lie strictly between 0 and 1, not 0",
            edit(|r| {
                r.replicates.stopping = Some(PrecisionStop {
                    batch: 4,
                    max_half_width: 0.0,
                })
            }),
        ),
        (
            "gates.type_one_error.nominal must lie strictly between 0 and 1, not 0",
            edit(|r| {
                r.gates.type_one_error = Some(TypeOneGate {
                    nominal: 0.0,
                    region_level: 0.95,
                })
            }),
        ),
        (
            "gates.type_one_error.region_level must lie strictly between 0 and 1, not 1",
            edit(|r| {
                r.gates.type_one_error = Some(TypeOneGate {
                    nominal: 0.05,
                    region_level: 1.0,
                })
            }),
        ),
        (
            "gates.type_one_error: no scenario is declared a null hypothesis",
            edit(|r| {
                r.scenarios[0].hypothesis = None;
                r.gates.type_one_error = Some(TypeOneGate {
                    nominal: 0.05,
                    region_level: 0.95,
                });
            }),
        ),
        (
            "gates.power.target must lie strictly between 0 and 1, not 1",
            edit(|r| r.gates.power = Some(PowerGate { target: 1.0 })),
        ),
        (
            "gates.power: no scenario is declared an alternative hypothesis",
            edit(|r| {
                r.scenarios[1].hypothesis = None;
                r.gates.power = Some(PowerGate { target: 0.8 });
            }),
        ),
    ];
    assert!(nested().validate().is_ok());
    for (expected, change) in &cases {
        let mut request = nested();
        change(&mut request);
        let refusal = request.validate().expect_err(expected).to_string();
        assert!(
            refusal.contains(expected),
            "`{refusal}` does not say `{expected}`"
        );
    }

    // What `validate` accepts that the rule's own references do.
    let mut request = nested();
    request.decision.reject_a_above = nominal(NominalReference::ChiSquare, true);
    request.gates.type_one_error = Some(TypeOneGate {
        nominal: 0.05,
        region_level: 0.95,
    });
    request.gates.power = Some(PowerGate { target: 0.8 });
    assert!(request.validate_for_study().is_ok());
    request.statistic = standardized();
    request.decision.reject_a_above = nominal(NominalReference::StandardNormal, true);
    request.decision.distinguishable_above = Some(ThresholdSpec::Fixed { value: 0.5 });
    assert!(request.validate().is_ok());

    // A study needs something to simulate and something to count.
    let mut request = nested();
    request.replicates.evaluation = 0;
    assert!(request
        .validate_for_study()
        .unwrap_err()
        .to_string()
        .contains("a study needs evaluation replicates"));
    let mut request = nested();
    request.scenarios.clear();
    request.gates = Default::default();
    assert!(request.validate().is_ok());
    assert!(request
        .validate_for_study()
        .unwrap_err()
        .to_string()
        .contains("a study needs at least one data-generating scenario"));
}

fn units(mean: Option<f64>, sd: Option<f64>, compared: usize) -> UnitSummary {
    UnitSummary {
        partition: "subject".into(),
        per_subject: true,
        units: compared,
        compared,
        additive: true,
        mean,
        sd,
        variance_statistic: sd.map(|sd| compared as f64 * sd * sd),
        unavailable: None,
    }
}

fn endpoint(id: &str, a: f64, b: f64) -> EndpointEvidence {
    EndpointEvidence {
        endpoint: id.into(),
        endpoint_in_b: None,
        a_data_nll: a,
        b_data_nll: b,
        delta: a - b,
    }
}

/// Two fits of 16 subjects and 64 records: B lower by 3 nats in all, by 5 on the parent and
/// higher by 1.5 on the metabolite, the shared terms differing by -0.5.
fn evidence() -> Evidence {
    Evidence {
        nll_a: 120.0,
        nll_b: 117.0,
        subjects: 16,
        informative_records: 64,
        units: units(Some(0.1875), Some(0.25), 16),
        endpoints: vec![
            endpoint("PARENT", 70.0, 65.0),
            endpoint("METABOLITE", 40.0, 41.5),
        ],
        shared_delta: Some(-0.5),
        endpoints_unavailable: None,
        map_parts: None,
    }
}

const CONTEXT: PairContext = PairContext {
    coordinates: [5, 7],
};

fn value(spec: &StatisticSpec, found: &Evidence) -> Result<f64, String> {
    statistic(spec, &CONTEXT, found, false, false).map(|statistic| statistic.value)
}

fn likelihood_ratio(restricted: Side, negative_tolerance: f64) -> StatisticSpec {
    StatisticSpec::LikelihoodRatio {
        restricted,
        negative_tolerance,
    }
}

fn utility(weights: &[(&str, f64)], shared: f64) -> StatisticSpec {
    StatisticSpec::WeightedEndpointUtility {
        weights: weights
            .iter()
            .map(|(id, weight)| (id.to_string(), *weight))
            .collect(),
        shared,
    }
}

#[test]
fn every_statistic_is_its_declared_function_of_the_evidence() {
    let found = evidence();
    // Larger favours B whichever model is restricted: the value is 2 (NLL_A - NLL_B).
    assert_eq!(value(&likelihood_ratio(Side::A, 1e-6), &found), Ok(6.0));
    assert_eq!(
        value(
            &StatisticSpec::LogScoreDifference {
                standardized: false
            },
            &found
        ),
        Ok(3.0)
    );
    // sqrt(16) * 0.1875 / 0.25.
    assert_eq!(value(&standardized(), &found), Ok(3.0));
    // AIC_A - AIC_B = 2 (NLL_A - NLL_B) + 2 (k_A - k_B), k = 5 and 7.
    assert_eq!(value(&StatisticSpec::AicDifference, &found), Ok(2.0));
    // BIC_A - BIC_B = 2 (NLL_A - NLL_B) + (k_A - k_B) ln n, at each declared n.
    for (sample_size, n) in [
        (SampleSize::InformativeRecords, 64.0_f64),
        (SampleSize::Subjects, 16.0),
    ] {
        let bic = value(&StatisticSpec::BicDifference { sample_size }, &found).unwrap();
        assert!(
            (bic - (6.0 - 2.0 * mantra_types::math::ln(n))).abs() < 1e-12,
            "{bic} at {n}"
        );
    }
    // 2 * 5 + 4 * (-1.5) + 3 * (-0.5): each endpoint's delta by its weight, and the shared one.
    assert_eq!(
        value(
            &utility(&[("PARENT", 2.0), ("METABOLITE", 4.0)], 3.0),
            &found
        ),
        Ok(2.5)
    );
    // One endpoint's term favours B and the other's A, each by more than a nat.
    let judged = statistic(&standardized(), &CONTEXT, &found, true, true).unwrap();
    assert!(judged.endpoint_conflict(1.0));
    assert!(!judged.endpoint_conflict(2.0));
    assert_eq!(judged.shared_delta, Some(-0.5));
    assert_eq!(CONTEXT.degrees_of_freedom(Side::A), Ok(2));
}

#[test]
fn a_statistic_that_is_not_defined_fails_by_name() {
    let found = evidence();
    // Declared restricted, model b fits better than the model it is nested in cannot.
    let refusal = value(&likelihood_ratio(Side::B, 1e-6), &found).unwrap_err();
    assert!(
        refusal.starts_with("the full model's fit lies above the restricted model's by 6 in"),
        "{refusal}"
    );
    // Within the tolerance it is rounding, and the value keeps its orientation.
    assert_eq!(value(&likelihood_ratio(Side::B, 6.5), &found), Ok(6.0));
    assert!(CONTEXT
        .degrees_of_freedom(Side::B)
        .unwrap_err()
        .contains("model b is declared restricted but estimates 7 coordinates against the"));

    let mut one_unit = evidence();
    one_unit.units = units(None, None, 1);
    assert_eq!(
        value(&standardized(), &one_unit).unwrap_err(),
        "fewer than two units have a term in both fits"
    );
    let mut constant = evidence();
    constant.units = units(Some(0.1875), Some(0.0), 16);
    assert!(value(&standardized(), &constant)
        .unwrap_err()
        .contains("every unit's log-score difference is the same"));

    let mut no_units = evidence();
    no_units.units.unavailable = Some("unit 3 has no term in model a's fit (failed)".into());
    assert_eq!(
        value(&standardized(), &no_units).unwrap_err(),
        "unit 3 has no term in model a's fit (failed)"
    );
    // A statistic that reads no unit is computed unless the rule reads them.
    assert_eq!(value(&StatisticSpec::AicDifference, &no_units), Ok(2.0));
    assert!(statistic(
        &StatisticSpec::AicDifference,
        &CONTEXT,
        &no_units,
        true,
        false
    )
    .is_err());

    let mut no_endpoints = evidence();
    no_endpoints.endpoints.clear();
    no_endpoints.endpoints_unavailable = Some("the endpoints differ".into());
    let weights = utility(&[("PARENT", 1.0), ("METABOLITE", 1.0)], 0.0);
    assert_eq!(
        value(&weights, &no_endpoints).unwrap_err(),
        "no endpoint evidence: the endpoints differ"
    );
    assert_eq!(value(&StatisticSpec::AicDifference, &no_endpoints), Ok(2.0));
    assert!(statistic(
        &StatisticSpec::AicDifference,
        &CONTEXT,
        &no_endpoints,
        false,
        true
    )
    .is_err());

    assert_eq!(
        value(&utility(&[("PARENT", 1.0)], 0.0), &found).unwrap_err(),
        "endpoint METABOLITE has no weight in the utility"
    );
    assert_eq!(
        value(
            &utility(&[("PARENT", 1.0), ("METABOLITE", 1.0), ("URINE", 1.0)], 0.0),
            &found
        )
        .unwrap_err(),
        "the utility weights `URINE`, which is no endpoint"
    );
    let mut no_records = evidence();
    no_records.informative_records = 0;
    assert!(value(
        &StatisticSpec::BicDifference {
            sample_size: SampleSize::InformativeRecords
        },
        &no_records
    )
    .is_err());
    let mut unbounded = evidence();
    unbounded.nll_a = f64::INFINITY;
    assert_eq!(
        value(&StatisticSpec::AicDifference, &unbounded).unwrap_err(),
        "the statistic is not finite"
    );
}

fn summary(converged: bool) -> FitSummary {
    FitSummary {
        objective: 120.0,
        converged,
        iterations: 9,
        boundary: 0,
        start: "package".into(),
        starts: Vec::new(),
        estimates: BTreeMap::new(),
    }
}

#[test]
fn a_dataset_s_status_names_where_its_analysis_ended() {
    let mut request = nested();
    let fitted = RawStatus::Fitted {
        evidence: Some(evidence()),
        no_evidence: None,
    };
    let (good, stalled) = (summary(true), summary(false));
    let status = |raw: &RawStatus, b: Option<&FitSummary>, request: &DiscriminationRequest| {
        status_of(raw, Some(&good), b, request, &CONTEXT)
    };

    let computed = status(&fitted, Some(&good), &request);
    assert_eq!(computed.key(), "computed");
    assert_eq!(computed.statistic().unwrap().value, 6.0);
    assert_eq!(computed.reason(), None);

    // A fit that did not converge fails its dataset unless the rule says to use it as it is.
    let stopped = status(&fitted, Some(&stalled), &request);
    assert_eq!(stopped, DatasetStatus::FitNotConverged { model: Side::B });
    assert_eq!(stopped.key(), "fit_not_converged_b");
    assert!(stopped.statistic().is_none() && stopped.reason().is_none());
    assert_eq!(status(&fitted, None, &request).key(), "fit_not_converged_b");
    request.decision.require_convergence = false;
    assert_eq!(status(&fitted, Some(&stalled), &request).key(), "computed");
    request.decision.require_convergence = true;

    let simulation = status(
        &RawStatus::SimulationFailed {
            reason: "no draw".into(),
        },
        None,
        &request,
    );
    assert_eq!(simulation.key(), "simulation_failed");
    assert_eq!(simulation.reason(), Some("no draw"));
    let fit = status(
        &RawStatus::FitFailed {
            model: Side::A,
            reason: "no factor".into(),
        },
        None,
        &request,
    );
    assert_eq!(fit.key(), "fit_failed_a");
    assert_eq!(fit.reason(), Some("no factor"));

    for (no_evidence, reason) in [
        (
            Some("the two fits minimized different objectives".to_string()),
            "the two fits minimized different objectives",
        ),
        (None, "the fits gave no evidence"),
    ] {
        let raw = RawStatus::Fitted {
            evidence: None,
            no_evidence,
        };
        let failed = status(&raw, Some(&good), &request);
        assert_eq!(failed.key(), "statistic_failed");
        assert_eq!(failed.reason(), Some(reason));
    }

    // The same fits under a statistic they do not define.
    request.statistic = likelihood_ratio(Side::B, 1e-6);
    let failed = status(&fitted, Some(&good), &request);
    assert_eq!(failed.key(), "statistic_failed");
    assert!(failed.reason().unwrap().contains("local optimum"));
}

#[test]
fn a_left_out_endpoint_s_residual_parameters_are_held_and_its_records_dropped() {
    let (a, b) = (
        package("endpoint_a.model.json"),
        package("endpoint_b.model.json"),
    );
    let policy = RuntimePolicy::default();
    let mut request = request("endpoint_smoke.request.json");
    let whole = {
        let pair = Pair::new(&a, &b, &request, &policy).unwrap();
        assert!(pair.held_for_left_out.iter().all(Vec::is_empty));
        pair.context.coordinates
    };

    request.leave_out_endpoints = vec!["METABOLITE".into()];
    let pair = Pair::new(&a, &b, &request, &policy).unwrap();
    for (side, held) in pair.held_for_left_out.iter().enumerate() {
        assert!(!held.is_empty(), "model {side} holds nothing");
        // Exactly the left-out endpoint's residual parameters leave the estimated coordinates.
        assert_eq!(whole[side] - pair.context.coordinates[side], held.len());
        let targets = &pair.fits[side].held.as_ref().unwrap().held;
        assert!(held.iter().all(|id| targets.iter().any(|target| matches!(
            target,
            mantra_model::held::HeldTarget::Parameter { id: held } if &held.0 == id
        ))));
    }

    let document = mantra_data::load_event_document(
        &std::fs::read(fixtures().join("endpoint.events.json")).unwrap(),
    )
    .unwrap()
    .document;
    let count = |document: &mantra_data::CanonicalEventDocument, endpoint: Option<&str>| {
        document
            .records
            .iter()
            .filter(|record| record.endpoint.as_ref().map(|id| id.0.as_str()) == endpoint)
            .count()
    };
    let kept = without_endpoints(&document, &request.leave_out_endpoints);
    assert_eq!(count(&document, Some("METABOLITE")), 128);
    assert_eq!(count(&kept, Some("METABOLITE")), 0);
    assert_eq!(count(&kept, Some("PARENT")), 128);
    // Doses name no endpoint and stay.
    assert_eq!(count(&kept, None), count(&document, None));
    assert_eq!(kept.records.len(), document.records.len() - 128);

    request.leave_out_endpoints = vec!["URINE".into()];
    let refusal = Pair::new(&a, &b, &request, &policy).err().unwrap();
    assert!(refusal
        .to_string()
        .contains("model a: it has no endpoint `URINE` to leave out"));
    request.leave_out_endpoints = vec!["PARENT".into(), "METABOLITE".into()];
    let refusal = Pair::new(&a, &b, &request, &policy).err().unwrap();
    assert!(refusal
        .to_string()
        .contains("model a: every endpoint is left out"));

    // A likelihood ratio whose declared restricted model estimates no fewer coordinates.
    let (restricted, full) = (
        package("nested_restricted.model.json"),
        package("nested_full.model.json"),
    );
    let nested = nested();
    let refusal = Pair::new(&full, &restricted, &nested, &policy)
        .err()
        .unwrap();
    assert!(refusal
        .to_string()
        .contains("model a is declared restricted but estimates 7 coordinates against the"));
}

/// Issue #386: a hidden chain whose every member endpoint is left out has no record either, so its
/// own residual parameters (logits) are held beside the member's; a chain with a member kept is
/// estimated. Fails under a leave-out that holds only endpoints' residual ranges.
#[test]
fn a_chain_with_every_member_left_out_holds_its_own_parameters() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/hidden_markov_shared_chain_bivariate.model.json");
    let mut document: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let model = &mut document["scientific_model"];
    // PRO leaves the chain: a plain normal endpoint, and the FEV1-PRO correlation goes with it.
    model["endpoints"][1]["likelihood"] =
        serde_json::json!({"kind": "additive_normal", "sigma_add": "SIG_P"});
    model["hidden_markov_chains"][0]["correlations"] = serde_json::json!([]);
    model["parameters"]
        .as_array_mut()
        .unwrap()
        .retain(|p| !matches!(p["id"].as_str(), Some("SHIFT_P" | "RHO_R" | "RHO_E")));
    let package = mantra_model::load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package;
    let plan = package.compile().unwrap();
    let chain = &plan.hidden_markov_chains[0];
    let residual = plan.residual_parameter_ids();
    let logits: Vec<String> = residual[chain.residual_range.clone()]
        .iter()
        .map(|id| id.0.clone())
        .collect();
    assert!(!logits.is_empty());

    let policy = RuntimePolicy::default();
    let mut request = request("endpoint_smoke.request.json");
    request.leave_out_endpoints = vec!["FEV1".into()];
    let pair = Pair::new(&package, &package, &request, &policy).unwrap();
    for held in &pair.held_for_left_out {
        for logit in &logits {
            assert!(held.contains(logit), "{logit} not held: {held:?}");
        }
        assert!(held.iter().any(|id| id == "SIG_F"), "{held:?}");
        assert!(!held.iter().any(|id| id == "SIG_P"), "{held:?}");
    }
    request.leave_out_endpoints = vec!["PRO".into()];
    let pair = Pair::new(&package, &package, &request, &policy).unwrap();
    for held in &pair.held_for_left_out {
        assert_eq!(held, &vec!["SIG_P".to_string()]);
    }
}

#[test]
fn the_map_statistic_reads_only_posterior_modes_and_nothing_else_reads_them() {
    use mantra_fit::population_prior::PopulationPriorComponents;
    let parts = |likelihood: f64, prior: f64| PopulationPriorComponents {
        likelihood,
        population_prior: prior,
        total: likelihood + prior,
    };
    let mut modes = evidence();
    modes.map_parts = Some(Box::new([parts(118.0, 2.0), parts(112.0, 5.0)]));
    // MAP_A - MAP_B of the minimized totals, with the parts carried beside it.
    let judged = statistic(
        &StatisticSpec::MapObjectiveDifference,
        &CONTEXT,
        &modes,
        false,
        false,
    )
    .unwrap();
    assert_eq!(judged.value, 3.0);
    assert_eq!(judged.map_parts, modes.map_parts);
    // A likelihood statistic of two posterior modes, and the MAP statistic of two likelihoods.
    for spec in [
        StatisticSpec::LogScoreDifference {
            standardized: false,
        },
        StatisticSpec::AicDifference,
    ] {
        let refusal = value(&spec, &modes).unwrap_err();
        assert!(refusal.contains("posterior modes"), "{refusal}");
    }
    let refusal = value(&StatisticSpec::MapObjectiveDifference, &evidence()).unwrap_err();
    assert!(
        refusal.contains("neither fit is under a population prior"),
        "{refusal}"
    );
}
