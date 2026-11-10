//! `prior_from_fit` (issue #202, `docs/population-priors.md` section 9): a prior made from an
//! earlier fit is that fit's point and that report's covariance, read in the declared transport,
//! and every refusal names what it refused.
//!
//! The source is the linear mixed model fitted once without a prior (and once under one, for the
//! posterior-as-prior reading); the expected documents are read off the fit and its report by
//! hand: the chart mean is each parameter's chart coordinate, the covariance the report's
//! *covariance* submatrix (never the precision's), the inverse-Wishart matrix the fitted Omega,
//! and Karlsson's reference `2 omega_ii^2 / Var(omega_ii)`.

use std::path::PathBuf;
use std::sync::OnceLock;

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::population_prior::{
    prior_from_fit, ConversionSource, CovarianceCenter, CovarianceUnitRequest, DataOverlap,
    InverseWishartInput, ParameterMapping, PopulationPriorDocument, PopulationPriorFactor,
    PriorConversionRequest, PriorMeasure, PriorSupport, PriorTransport,
};
use mantra_fit::{
    estimate_parameter_uncertainty, fit_with_optimizer, FitConfig, FitResult, MatrixSummary,
    OptimizerKind, ParameterUncertaintyReport, ParameterUncertaintyRequest,
};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::{math, MantraError};
use serde_json::{json, Value};

const TIMES: [f64; 5] = [0.5, 1.0, 2.0, 4.0, 8.0];

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

struct Normals(u64);

impl Normals {
    fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn next(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * math::ln(u)).sqrt() * math::cos(2.0 * std::f64::consts::PI * v)
    }
}

/// `subjects` subjects of the LMM at `(A, B) = (10, 0.5)`, Omega `[[1, .05], [.05, .04]]`.
fn lmm_data(subjects: usize, seed: u64) -> SegmentedPopulation {
    let mut normals = Normals(seed);
    let mut records = Vec::new();
    let mut row = 0;
    for i in 0..subjects {
        let z1 = normals.next();
        let z2 = normals.next();
        let eta_b = 0.05 * z1 + (0.04f64 - 0.0025).sqrt() * z2;
        for &t in &TIMES {
            let value = 10.0 + z1 + (0.5 + eta_b) * t + 0.3 * normals.next();
            records.push(
                json!({"subject": format!("s{i:03}"), "time": t, "order": null,
                "source_row": row, "kind": "observation", "value": value}),
            );
            row += 1;
        }
    }
    let document = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records});
    let events = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    compile_event_document(&events.document).unwrap()
}

fn package_json() -> Value {
    let bytes = std::fs::read(root().join("validation/design_information/fixtures/lmm.model.json"))
        .unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

fn compile(package: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// The LMM started off its truth, with an optional edit to the package.
fn lmm(edit: impl FnOnce(&mut Value)) -> ExecutableModelPlan {
    let mut package = package_json();
    for parameter in package["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
    {
        match parameter["id"].as_str().unwrap() {
            "A" => parameter["value"] = json!(9.0),
            "B" => parameter["value"] = json!(0.7),
            _ => {}
        }
    }
    edit(&mut package);
    compile(&package)
}

fn lmm_package() -> mantra_model::ModelPackage {
    load_model_package(&serde_json::to_vec(&package_json()).unwrap())
        .unwrap()
        .package
}

fn fit_and_report(
    prior: Option<PopulationPriorDocument>,
) -> (FitResult, ParameterUncertaintyReport) {
    let population = lmm_data(30, 202);
    let config = FitConfig {
        max_iterations: 400,
        gradient_tolerance: 1e-7,
        objective_tolerance: 1e-14,
        population_prior: prior.map(Box::new),
        ..FitConfig::default()
    };
    let fit = fit_with_optimizer(
        OptimizerKind::Rtr,
        &lmm(|_| {}),
        &population,
        &RuntimePolicy::default(),
        &config,
    )
    .unwrap();
    assert!(fit.converged);
    let report = estimate_parameter_uncertainty(
        &lmm_package(),
        &fit,
        &population,
        &RuntimePolicy::default(),
        &ParameterUncertaintyRequest::default(),
    )
    .unwrap();
    (fit, report)
}

/// The fit without a prior and its (qualified, unridged) report.
fn source() -> &'static (FitResult, ParameterUncertaintyReport) {
    static SOURCE: OnceLock<(FitResult, ParameterUncertaintyReport)> = OnceLock::new();
    SOURCE.get_or_init(|| {
        let (fit, report) = fit_and_report(None);
        assert!(report.qualification.qualified);
        assert_eq!(report.provenance.effective_relative_ridge, 0.0);
        (fit, report)
    })
}

fn target() -> &'static ExecutableModelPlan {
    static TARGET: OnceLock<ExecutableModelPlan> = OnceLock::new();
    TARGET.get_or_init(|| lmm(|_| {}))
}

fn conversion<'a>(
    fit: &'a FitResult,
    report: &'a ParameterUncertaintyReport,
) -> ConversionSource<'a> {
    ConversionSource {
        fit,
        report,
        estimates_sha256: "e".repeat(64),
        uncertainty_sha256: "u".repeat(64),
        manifest_sha256: Some("m".repeat(64)),
        attempt: None,
        events_sha256: Some("v".repeat(64)),
        engine_version: "test-engine".into(),
    }
}

fn map(pairs: &[(&str, &str)]) -> Vec<ParameterMapping> {
    pairs
        .iter()
        .map(|(source, target)| ParameterMapping {
            source: (*source).into(),
            target: (*target).into(),
        })
        .collect()
}

fn request(mapping: &[(&str, &str)], transport: PriorTransport) -> PriorConversionRequest {
    PriorConversionRequest {
        mapping: map(mapping),
        covariance_units: Vec::new(),
        center: CovarianceCenter::Nwpri,
        transport,
        data_overlap: DataOverlap::DisjointSubjects,
        precision_multiplier: None,
        allow_unqualified: false,
        source_posterior_as_prior: false,
    }
}

fn unit(source: &[&str], target: &[&str], df: f64) -> CovarianceUnitRequest {
    CovarianceUnitRequest {
        source_effects: source.iter().map(|s| (*s).to_string()).collect(),
        target_effects: target.iter().map(|s| (*s).to_string()).collect(),
        df,
    }
}

fn value(fit: &FitResult, id: &str) -> f64 {
    fit.model
        .parameters
        .iter()
        .find(|p| p.id.0 == id)
        .unwrap()
        .value
}

fn submatrix(summary: &MatrixSummary, labels: &[&str]) -> Vec<Vec<f64>> {
    let covariance = summary.covariance.as_ref().unwrap();
    let index = |label: &str| {
        summary
            .parameters
            .iter()
            .position(|p| p == label)
            .unwrap_or_else(|| panic!("no {label} in {:?}", summary.parameters))
    };
    labels
        .iter()
        .map(|a| {
            labels
                .iter()
                .map(|b| covariance[index(a)][index(b)])
                .collect()
        })
        .collect()
}

fn only_mvn(document: &PopulationPriorDocument) -> &PopulationPriorFactor {
    assert_eq!(document.factors.len(), 1);
    &document.factors[0]
}

fn refusal(result: mantra_types::Result<PopulationPriorDocument>) -> String {
    match result {
        Err(MantraError::Validation(message)) => {
            assert!(message.starts_with("prior from a fit: "), "{message}");
            message
        }
        other => panic!("expected a validation refusal, got {other:?}"),
    }
}

#[test]
fn chart_transport_is_the_chart_coordinates_and_the_covariance_submatrix() {
    let (fit, report) = source();
    let mut req = request(
        &[("A", "A"), ("B", "B"), ("SIGMA_ADD", "SIGMA_ADD")],
        PriorTransport::Chart,
    );
    req.precision_multiplier = Some(0.5);
    let document = prior_from_fit(&conversion(fit, report), &req, target()).unwrap();
    let PopulationPriorFactor::MultivariateNormal {
        parameters,
        measure,
        charts,
        mean,
        covariance,
        precision,
        precision_multiplier,
        support,
    } = only_mvn(&document)
    else {
        panic!("a multivariate normal");
    };
    assert_eq!(parameters, &["A", "B", "SIGMA_ADD"]);
    assert_eq!(*measure, PriorMeasure::Chart);
    // SIGMA_ADD's chart: `nonnegative` declared, so the residual's chart is read from the plan.
    let sigma_label = report
        .coordinate_matrix_summary
        .parameters
        .iter()
        .find(|p| p.contains("SIGMA_ADD"))
        .unwrap()
        .clone();
    let charts = charts.as_ref().unwrap();
    assert_eq!(charts[0], "identity_euclidean");
    assert_eq!(charts[1], "identity_euclidean");
    let sigma = value(fit, "SIGMA_ADD");
    let sigma_coordinate = match charts[2].as_str() {
        "log_positive" => {
            assert_eq!(sigma_label, "log_SIGMA_ADD");
            math::ln(sigma)
        }
        "square_nonnegative" => {
            assert_eq!(sigma_label, "sqrt_SIGMA_ADD");
            sigma.sqrt()
        }
        other => panic!("unexpected residual chart {other}"),
    };
    assert_eq!(
        mean,
        &vec![value(fit, "A"), value(fit, "B"), sigma_coordinate]
    );
    assert_eq!(
        covariance.as_ref().unwrap(),
        &submatrix(&report.coordinate_matrix_summary, &["A", "B", &sigma_label])
    );
    assert!(precision.is_none());
    assert_eq!(*precision_multiplier, Some(0.5));
    assert!(support.is_none());
    let record = document.provenance.as_ref().unwrap();
    assert_eq!(record.transport, "chart");
    assert_eq!(record.data_overlap, "disjoint_subjects");
    assert_eq!(record.estimates_sha256, "e".repeat(64));
    assert_eq!(record.source_manifest_sha256, Some("m".repeat(64)));
    assert_eq!(record.source_engine_version, "test-engine");
    assert!(record.source_converged && record.uncertainty_qualified);
    assert!(!record.allow_unqualified && !record.source_posterior_as_prior);
    assert_eq!(record.effective_relative_ridge, 0.0);
    assert!(record.ancestral_prior_digests.is_empty());
    assert_eq!(
        record.mapping,
        map(&[("A", "A"), ("B", "B"), ("SIGMA_ADD", "SIGMA_ADD")])
    );
    assert!(document
        .description
        .as_ref()
        .unwrap()
        .contains(&"e".repeat(64)));

    // A reordered mapping permutes the submatrix with it: indices follow the mapping, not the
    // report's order.
    let swapped = prior_from_fit(
        &conversion(fit, report),
        &request(&[("B", "B"), ("A", "A")], PriorTransport::Chart),
        target(),
    )
    .unwrap();
    let PopulationPriorFactor::MultivariateNormal {
        mean, covariance, ..
    } = only_mvn(&swapped)
    else {
        panic!("a multivariate normal");
    };
    assert_eq!(mean, &vec![value(fit, "B"), value(fit, "A")]);
    assert_eq!(
        covariance.as_ref().unwrap(),
        &submatrix(&report.coordinate_matrix_summary, &["B", "A"])
    );
}

#[test]
fn natural_transport_is_the_natural_values_truncated_where_the_target_is_bounded() {
    let (fit, report) = source();
    // A and B are real in the destination: no truncation.
    let document = prior_from_fit(
        &conversion(fit, report),
        &request(&[("A", "A"), ("B", "B")], PriorTransport::Natural),
        target(),
    )
    .unwrap();
    let PopulationPriorFactor::MultivariateNormal {
        measure,
        charts,
        mean,
        covariance,
        support,
        ..
    } = only_mvn(&document)
    else {
        panic!("a multivariate normal");
    };
    assert_eq!(*measure, PriorMeasure::Natural);
    assert!(charts.is_none());
    assert_eq!(mean, &vec![value(fit, "A"), value(fit, "B")]);
    assert_eq!(
        covariance.as_ref().unwrap(),
        &submatrix(&report.natural_matrix_summary, &["A", "B"])
    );
    assert!(support.is_none());
    assert_eq!(document.provenance.as_ref().unwrap().transport, "natural");

    // The residual scale is bounded below in the destination: the Gaussian is truncated to it.
    let document = prior_from_fit(
        &conversion(fit, report),
        &request(
            &[("A", "A"), ("SIGMA_ADD", "SIGMA_ADD")],
            PriorTransport::Natural,
        ),
        target(),
    )
    .unwrap();
    let PopulationPriorFactor::MultivariateNormal {
        mean,
        covariance,
        support,
        ..
    } = only_mvn(&document)
    else {
        panic!("a multivariate normal");
    };
    assert_eq!(mean, &vec![value(fit, "A"), value(fit, "SIGMA_ADD")]);
    assert_eq!(
        covariance.as_ref().unwrap(),
        &submatrix(&report.natural_matrix_summary, &["A", "SIGMA_ADD"])
    );
    assert_eq!(*support, Some(PriorSupport::TruncateToParameterDomain));
}

#[test]
fn a_covariance_unit_is_the_fitted_omega_under_either_reading_with_karlsson_s_reference() {
    let (fit, report) = source();
    let omega = fit.model.random_effects[0].covariance.clone();
    let natural = &report.natural_matrix_summary;
    let variance = |effect: &str| {
        let i = natural
            .parameters
            .iter()
            .position(|p| *p == format!("omega_variance[{effect}]"))
            .unwrap();
        natural.covariance.as_ref().unwrap()[i][i]
    };
    let karlsson = [
        2.0 * omega[0][0] * omega[0][0] / variance("ETA_A"),
        2.0 * omega[1][1] * omega[1][1] / variance("ETA_B"),
    ];
    for center in [CovarianceCenter::Nwpri, CovarianceCenter::Mode] {
        let req = PriorConversionRequest {
            covariance_units: vec![unit(&["ETA_A", "ETA_B"], &["ETA_A", "ETA_B"], 12.0)],
            center,
            ..request(&[], PriorTransport::Chart)
        };
        let document = prior_from_fit(&conversion(fit, report), &req, target()).unwrap();
        let PopulationPriorFactor::InverseWishart {
            block,
            effects,
            input,
        } = only_mvn(&document)
        else {
            panic!("an inverse-Wishart");
        };
        assert!(block.is_none());
        assert_eq!(effects, &["ETA_A", "ETA_B"]);
        match (center, input) {
            (CovarianceCenter::Nwpri, InverseWishartInput::Nwpri { omega_p, df })
            | (
                CovarianceCenter::Mode,
                InverseWishartInput::Mode {
                    matrix: omega_p,
                    df,
                },
            ) => {
                assert_eq!(omega_p, &omega);
                assert_eq!(*df, 12.0);
            }
            other => panic!("the center is not the reading: {other:?}"),
        }
        let record = document.provenance.as_ref().unwrap();
        let conversion = &record.covariance_units[0];
        assert_eq!(
            conversion.center_as,
            match center {
                CovarianceCenter::Nwpri => "nwpri",
                CovarianceCenter::Mode => "mode",
            }
        );
        assert_eq!(conversion.df, 12.0);
        assert_eq!(conversion.karlsson_reference_df.len(), 2);
        for (got, expected) in conversion.karlsson_reference_df.iter().zip(karlsson) {
            assert!(
                (got - expected).abs() <= 1e-12 * expected,
                "{got} vs {expected}"
            );
        }
    }

    // A unit reordered reads Omega in its own order.
    let req = PriorConversionRequest {
        covariance_units: vec![unit(&["ETA_B", "ETA_A"], &["ETA_B", "ETA_A"], 12.0)],
        ..request(&[], PriorTransport::Chart)
    };
    let document = prior_from_fit(&conversion(fit, report), &req, target()).unwrap();
    let PopulationPriorFactor::InverseWishart { input, .. } = only_mvn(&document) else {
        panic!("an inverse-Wishart");
    };
    assert_eq!(
        input.matrix(),
        &[
            vec![omega[1][1], omega[1][0]],
            vec![omega[0][1], omega[0][0]]
        ]
    );
}

#[test]
fn every_refusal_names_what_it_refused() {
    let (fit, report) = source();
    let base = request(&[("A", "A")], PriorTransport::Chart);
    prior_from_fit(&conversion(fit, report), &base, target()).expect("the base converts");

    let mut unconverged = fit.clone();
    unconverged.converged = false;
    let message = refusal(prior_from_fit(
        &conversion(&unconverged, report),
        &base,
        target(),
    ));
    assert!(
        message.contains("the source fit did not converge"),
        "{message}"
    );

    let message = refusal(prior_from_fit(
        &conversion(fit, report),
        &request(&[], PriorTransport::Chart),
        target(),
    ));
    assert!(
        message.contains("declare at least one `--map SOURCE=TARGET`"),
        "{message}"
    );

    let flagged = PriorConversionRequest {
        source_posterior_as_prior: true,
        ..base.clone()
    };
    let message = refusal(prior_from_fit(&conversion(fit, report), &flagged, target()));
    assert!(
        message.contains("--source-posterior-as-prior: the source fit has no population prior"),
        "{message}"
    );

    let mut unqualified = report.clone();
    unqualified.qualification.qualified = false;
    let message = refusal(prior_from_fit(
        &conversion(fit, &unqualified),
        &base,
        target(),
    ));
    assert!(
        message.contains("the source's uncertainty is unqualified"),
        "{message}"
    );
    assert!(message.contains("--allow-unqualified"), "{message}");
    let mut ridged = report.clone();
    ridged.provenance.effective_relative_ridge = 1e-6;
    let message = refusal(prior_from_fit(&conversion(fit, &ridged), &base, target()));
    assert!(message.contains("relative ridge 0.000001"), "{message}");
    // Declared, the unqualified source converts and the record says so.
    let allowed = PriorConversionRequest {
        allow_unqualified: true,
        ..base.clone()
    };
    let document = prior_from_fit(&conversion(fit, &ridged), &allowed, target()).unwrap();
    let record = document.provenance.as_ref().unwrap();
    assert!(record.allow_unqualified);
    assert_eq!(record.effective_relative_ridge, 1e-6);

    let mut no_covariance = report.clone();
    no_covariance.coordinate_matrix_summary.covariance = None;
    let message = refusal(prior_from_fit(
        &conversion(fit, &no_covariance),
        &base,
        target(),
    ));
    assert!(
        message.contains("the uncertainty report has no covariance"),
        "{message}"
    );
    // The natural summary is still there: natural transport reads it.
    prior_from_fit(
        &conversion(fit, &no_covariance),
        &request(&[("A", "A")], PriorTransport::Natural),
        target(),
    )
    .expect("the natural covariance is present");

    let message = refusal(prior_from_fit(
        &conversion(fit, report),
        &request(&[("CL", "A")], PriorTransport::Chart),
        target(),
    ));
    assert!(
        message.contains("the source fit has no parameter `CL`"),
        "{message}"
    );
    let message = refusal(prior_from_fit(
        &conversion(fit, report),
        &request(&[("A", "CL")], PriorTransport::Chart),
        target(),
    ));
    assert!(
        message.contains("the destination model has no parameter `CL`"),
        "{message}"
    );

    // The destination declares A positive: chart transport needs one chart.
    let positive_a = lmm(|package| {
        for parameter in package["scientific_model"]["parameters"]
            .as_array_mut()
            .unwrap()
        {
            if parameter["id"] == "A" {
                parameter["domain"] = json!("positive");
            }
        }
    });
    let message = refusal(prior_from_fit(&conversion(fit, report), &base, &positive_a));
    assert!(
        message.contains(
            "`A` is on the `identity_euclidean` chart in the source and `A` is on `log_positive` \
             in the destination"
        ),
        "{message}"
    );
    // Natural transport re-expresses it, truncated to the destination's domain.
    let document = prior_from_fit(
        &conversion(fit, report),
        &request(&[("A", "A")], PriorTransport::Natural),
        &positive_a,
    )
    .unwrap();
    let PopulationPriorFactor::MultivariateNormal { support, .. } = only_mvn(&document) else {
        panic!("a multivariate normal");
    };
    assert_eq!(*support, Some(PriorSupport::TruncateToParameterDomain));

    let units = |unit: CovarianceUnitRequest| PriorConversionRequest {
        covariance_units: vec![unit],
        ..request(&[], PriorTransport::Chart)
    };
    let message = refusal(prior_from_fit(
        &conversion(fit, report),
        &units(unit(&["ETA_A", "ETA_B"], &["ETA_A"], 12.0)),
        target(),
    ));
    assert!(
        message.contains("a covariance unit maps as many source effects as destination effects"),
        "{message}"
    );
    let message = refusal(prior_from_fit(
        &conversion(fit, report),
        &units(unit(&[], &[], 12.0)),
        target(),
    ));
    assert!(
        message.contains("a covariance unit maps as many"),
        "{message}"
    );
    let message = refusal(prior_from_fit(
        &conversion(fit, report),
        &units(unit(&["ETA_A", "ETA_X"], &["ETA_A", "ETA_B"], 12.0)),
        target(),
    ));
    assert!(
        message.contains("the source fit has no random effect `ETA_X`"),
        "{message}"
    );

    // The source's Omega split into two blocks: one unit may not span them.
    let mut split = fit.clone();
    let mut second = split.model.random_effects[0].clone();
    let first = &mut split.model.random_effects[0];
    first.effects.truncate(1);
    first.covariance = vec![vec![first.covariance[0][0]]];
    second.effects.remove(0);
    second.covariance = vec![vec![second.covariance[1][1]]];
    split.model.random_effects.push(second);
    let message = refusal(prior_from_fit(
        &conversion(&split, report),
        &units(unit(&["ETA_A", "ETA_B"], &["ETA_A", "ETA_B"], 12.0)),
        target(),
    ));
    assert!(
        message.contains("a covariance unit's source effects are in one random-effect block"),
        "{message}"
    );
}

#[test]
fn a_prior_informed_source_is_its_local_posterior_and_records_its_ancestor() {
    let prior: PopulationPriorDocument = serde_json::from_value(json!({
        "schema_version": "mantra.population-prior/v1alpha1",
        "factors": [{"kind": "multivariate_normal", "parameters": ["A", "B"],
                     "measure": "natural", "mean": [8.0, 0.9],
                     "covariance": [[0.04, 0.002], [0.002, 0.0025]]}]
    }))
    .unwrap();
    let (fit, report) = fit_and_report(Some(prior));
    let digest = fit.population_prior.as_ref().unwrap().digest.clone();
    let base = request(&[("A", "A"), ("B", "B")], PriorTransport::Chart);
    let message = refusal(prior_from_fit(&conversion(&fit, &report), &base, target()));
    assert!(
        message.contains(&format!(
            "the source fit was already under the population prior sha256:{digest}"
        )),
        "{message}"
    );
    assert!(
        message.contains("Declare `--source-posterior-as-prior`"),
        "{message}"
    );

    let declared = PriorConversionRequest {
        source_posterior_as_prior: true,
        ..base
    };
    let document = prior_from_fit(&conversion(&fit, &report), &declared, target()).unwrap();
    let posterior = report.posterior_local.as_ref().unwrap();
    let PopulationPriorFactor::MultivariateNormal { covariance, .. } = only_mvn(&document) else {
        panic!("a multivariate normal");
    };
    // The posterior's covariance, not the likelihood metric's (which took a ridge here).
    assert_eq!(
        covariance.as_ref().unwrap(),
        &submatrix(&posterior.coordinate_matrix_summary, &["A", "B"])
    );
    assert_ne!(
        covariance.as_ref().unwrap(),
        &submatrix(&report.coordinate_matrix_summary, &["A", "B"])
    );
    let record = document.provenance.as_ref().unwrap();
    assert_eq!(record.ancestral_prior_digests, vec![digest]);
    assert!(record.source_posterior_as_prior);
    assert_eq!(record.effective_relative_ridge, 0.0);

    // Without a posterior block the declaration has nothing to read.
    let mut no_posterior = report.clone();
    no_posterior.posterior_local = None;
    let message = refusal(prior_from_fit(
        &conversion(&fit, &no_posterior),
        &declared,
        target(),
    ));
    assert!(
        message.contains("the prior-informed source's report has no posterior_local"),
        "{message}"
    );
}
