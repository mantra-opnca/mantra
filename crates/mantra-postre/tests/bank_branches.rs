//! The subject-surface bank's refusals and failure records (issue #318, `docs/postre.md` section
//! 5): what a base fit must be, which coordinates an axis or a shared axis may be, where a box or
//! a mode box cannot be placed, what an augmentation needs of its parent, the rows a point records
//! when a search stops short or cannot run, and every structure problem `check_bank` names.

mod support;

use std::sync::OnceLock;

use mantra_fit::FitResult;
use mantra_model::{load_model_package, CoordinateTarget, ModelPackage, RuntimePolicy};
use mantra_postre::request::PointSequence;
use mantra_postre::{
    bank_digest, build_bank, check_bank, unit_points, with_chart_coordinates, AxisKind, BankDesign,
    BankInputs, BankMixture, ColdStartControl, PointRole, PostreRequest, RowFailure, SurfaceBank,
};
use serde_json::json;
use support::{base, build, request};

fn covariance(axes: serde_json::Value) -> PostreRequest {
    request(json!({
        "axes": axes,
        "design": {"kind": "sobol_covariance", "points_per_scramble": 8, "scrambles": 1,
                   "diagnostic_scrambles": 0, "inflation": 2.0},
        "seed": 11
    }))
}

/// The small covariance bank over `CL` and `V` every tamper test starts from.
fn small() -> &'static SurfaceBank {
    static BANK: OnceLock<SurfaceBank> = OnceLock::new();
    BANK.get_or_init(|| build(&covariance(json!(["CL", "V"])), None, None))
}

fn refusal_with(
    package: &ModelPackage,
    fit: &FitResult,
    parent: Option<&SurfaceBank>,
    request: &PostreRequest,
) -> String {
    let base = base();
    build_bank(
        &BankInputs {
            package,
            fit: fit.into(),
            population: &base.population,
            policy: &RuntimePolicy::default(),
            parent,
        },
        request,
    )
    .unwrap_err()
    .to_string()
}

fn refusal(fit: &FitResult, request: &PostreRequest) -> String {
    refusal_with(&base().package, fit, None, request)
}

fn redigested(mut bank: SurfaceBank) -> SurfaceBank {
    bank.digest = Some(bank_digest(&bank).unwrap());
    bank
}

fn problems(bank: &SurfaceBank, parent: Option<&SurfaceBank>) -> Vec<String> {
    let report = check_bank(bank, parent, &RuntimePolicy::default()).unwrap();
    assert!(!report.passed);
    let mut all = report.structure_problems;
    all.extend(report.checks.problems);
    all
}

#[test]
fn every_way_a_base_fit_is_not_qualified_is_named_in_one_refusal() {
    let mut fit = base().fit.clone();
    fit.marginal_approximation =
        Some(mantra_model::MarginalApproximationDeclaration::for_expected_curvature(3));
    fit.conditional_hessian_audit = Some(
        serde_json::from_value(json!({
            "statistic": "smallest prior-whitened eigenvalue", "objective": "LaplaceContinuous",
            "block_kind": "subject", "flag_below": 0.3, "total_blocks": 8, "audited_blocks": 8,
            "blocks_without_evaluation": 0, "flagged": [], "not_audited": [], "message": "m"
        }))
        .unwrap(),
    );
    fit.population_evaluation.failed_subjects = 2;
    fit.uncertainty.as_mut().unwrap().qualification.qualified = false;
    let error = refusal(&fit, &covariance(json!(["CL"])));
    for part in [
        "a bank needs a qualified base fit",
        "it optimized a declared approximation; a bank's subject terms are LaplaceContinuous",
        "its conditional-Hessian audit names a block (issue #271)",
        "2 subject(s) failed at its estimate",
        "its uncertainty report is not qualified",
    ] {
        assert!(error.contains(part), "{part}: {error}");
    }
    // A converged fit is not also said not to have converged.
    assert!(!error.contains("did not converge"), "{error}");
}

fn other_package(path: &str) -> ModelPackage {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
    load_model_package(&std::fs::read(format!("{root}{path}")).unwrap())
        .unwrap()
        .package
}

#[test]
fn a_fit_of_another_structure_is_refused_by_what_it_is() {
    let request = covariance(json!(["CL"]));
    // The package the fit was not fitted from.
    let iov = other_package("fixtures/one_compartment_oral_iov_same.model.json");
    let error = refusal_with(&iov, &base().fit, None, &request);
    assert!(
        error.contains("fit result differs from the supplied model package"),
        "{error}"
    );
    for (path, wording) in [
        (
            "fixtures/one_compartment_iv_bolus_group_only.model.json",
            "a bank reads single-level and occasion-level plans; this plan is Group",
        ),
        // Occasion effects written as replicas: single-level, but `CL` is no one effect's location.
        (
            "fixtures/one_compartment_oral_iov_same.model.json",
            "axis_not_population_location: `CL` is not proved the population location",
        ),
        (
            "validation/first_order_gaussian/fixtures/oral_occasion_cl.model.json",
            "the base fit is not a fit of this plan's latent structure, Occasion",
        ),
        (
            "fixtures/one_compartment_oral_segmented_iov.model.json",
            "occasion boundaries are inferred (an inferred_occasion block, issue #293)",
        ),
        (
            "validation/population_mixture/fixtures/study1_cohort.model.json",
            "a bank does not read a Gauss-Hermite cohort",
        ),
        (
            "fixtures/frem/one_compartment_oral_frem.model.json",
            "a bank does not read a FREM plan",
        ),
    ] {
        let package = other_package(path);
        let mut fit = base().fit.clone();
        fit.model = package.scientific_model.clone();
        let error = refusal_with(&package, &fit, None, &request);
        assert!(error.contains(wording), "{path}: {error}");
    }
}

#[test]
fn an_axis_the_fit_held_and_a_draw_design_are_refused_by_name() {
    let mut held = base().fit.clone();
    held.held = Some(mantra_model::held::HeldParameterRequest::new(vec![
        serde_json::from_value(json!({"kind": "parameter", "id": "CL"})).unwrap(),
    ]));
    // A held parameter stays at its declared value: the package declares the fit's.
    let mut package = base().package.clone();
    package.scientific_model.parameters[0].value = held.model.parameters[0].value;
    let error = refusal_with(&package, &held, None, &covariance(json!(["CL"])));
    assert!(
        error.contains("axis_held: `CL` is not a free fixed effect of the base fit"),
        "{error}"
    );
    let draws = request(json!({
        "axes": ["CL"], "design": {"kind": "importance_draws", "draws": 16}, "seed": 1
    }));
    let error = refusal(&base().fit, &draws);
    assert!(
        error.contains("an `importance_draws` design is a draw bank"),
        "{error}"
    );
}

fn shared(coordinates: serde_json::Value, extra: serde_json::Value) -> PostreRequest {
    let mut shared = json!({"coordinates": coordinates});
    for (key, value) in extra.as_object().unwrap() {
        shared[key] = value.clone();
    }
    request(json!({
        "axes": ["CL"],
        "shared": shared,
        "design": {"kind": "sobol_covariance", "points_per_scramble": 8, "scrambles": 1,
                   "diagnostic_scrambles": 0, "inflation": 2.0},
        "seed": 11
    }))
}

#[test]
fn a_shared_axis_that_is_not_one_is_refused_by_name() {
    let fit = &base().fit;
    let error = refusal(
        fit,
        &shared(
            json!({"kind": "named", "targets": [{"kind": "parameter", "id": "Q"}]}),
            json!({}),
        ),
    );
    assert!(error.contains("bank.shared: "), "{error}");
    let error = refusal(
        fit,
        &shared(
            json!({"kind": "named", "targets": [{"kind": "parameter", "id": "CL"}]}),
            json!({}),
        ),
    );
    assert!(
        error.contains("shared_axis_is_location: CL is already a location axis"),
        "{error}"
    );
    let error = refusal(
        fit,
        &shared(
            json!({"kind": "named", "targets": [{"kind": "parameter", "id": "Ka"}]}),
            json!({"limits": [{"target": {"kind": "parameter", "id": "V"}, "range": {"chart": [0.0, 5.0]}}]}),
        ),
    );
    assert!(
        error.contains("declare limits for V, which is not a shared axis"),
        "{error}"
    );
    // With shared axes an augmentation point's length is checked where the plan resolves them.
    let mut short = shared(
        json!({"kind": "named", "targets": [{"kind": "parameter", "id": "Ka"}]}),
        json!({}),
    );
    short.bank.augmentation = Some(mantra_postre::Augmentation {
        scrambles: 0,
        points: vec![vec![1.0]],
    });
    let error = refusal(fit, &short);
    assert!(
        error.contains("one chart coordinate per axis: 2 here"),
        "{error}"
    );
}

#[test]
fn every_free_coordinate_is_a_shared_axis_under_all() {
    let request = request(json!({
        "axes": ["CL", "V"],
        "shared": {"coordinates": {"kind": "all"}},
        "design": {"kind": "sobol_covariance", "points_per_scramble": 80, "scrambles": 1,
                   "diagnostic_scrambles": 0, "inflation": 0.5},
        "seed": 5
    }));
    let bank = build(&request, None, None);
    let plan = base().package.compile().unwrap();
    let labels = mantra_fit::geometric_uncertainty::coordinate_labels_of(&plan).unwrap();
    assert_eq!(bank.axes.len(), labels.len());
    let shared: Vec<&mantra_postre::BankAxis> = bank
        .axes
        .iter()
        .filter(|axis| axis.kind == AxisKind::Shared)
        .collect();
    // In chart order, each coordinate once, the location axes left out.
    let expected: Vec<&String> = labels
        .iter()
        .filter(|l| *l != "log_CL" && *l != "log_V")
        .collect();
    assert_eq!(
        shared.iter().map(|a| &a.coordinate).collect::<Vec<_>>(),
        expected
    );
    for axis in &shared {
        assert_eq!(axis.effect, None);
        assert!(axis.individual_parameter.is_empty());
    }
    let chart = |coordinate: &str| {
        shared
            .iter()
            .find(|a| a.coordinate == coordinate)
            .map(|a| (a.population.as_str(), a.chart.as_str()))
            .unwrap()
    };
    assert_eq!(chart("log_Ka"), ("Ka", "log"));
    assert_eq!(chart("log_SIGMA_PROP"), ("SIGMA_PROP", "log"));
    assert_eq!(
        chart("omega_log_cholesky_1_1"),
        ("omega_log_cholesky_1_1", "log_cholesky_diagonal")
    );
    assert_eq!(
        chart("omega_log_cholesky_2_1"),
        ("omega_log_cholesky_2_1", "log_cholesky_lower")
    );
    assert!(bank.checks.passed, "{:?}", bank.checks.problems);
    assert!(bank.limitations[0].contains("the shared axes (log_Ka, "));
    // A shared coordinate written into a plan by what it is, is that plan's coordinate.
    let moved =
        with_chart_coordinates(&plan, &[(CoordinateTarget::parameter("Ka"), 0.25)]).unwrap();
    let values = mantra_fit::geometric_uncertainty::coordinates_of(&moved).unwrap();
    let k = labels.iter().position(|l| l == "log_Ka").unwrap();
    assert!((values[k] - 0.25).abs() < 1e-12);
    let error = with_chart_coordinates(&plan, &[(CoordinateTarget::parameter("Q"), 0.0)])
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("Q is not a coordinate of the plan's chart"),
        "{error}"
    );
}

fn boxed(shared: serde_json::Value) -> PostreRequest {
    let log_cl = mantra_types::math::ln(base().fit.model.parameters[0].value);
    request(json!({
        "axes": ["CL"],
        "shared": shared,
        "design": {"kind": "sobol_box", "points_per_scramble": 16, "scrambles": 1,
                   "diagnostic_scrambles": 0, "lower": [log_cl - 0.2], "upper": [log_cl + 0.2]},
        "seed": 3
    }))
}

#[test]
fn a_box_designs_shared_axes_take_their_declared_or_standard_error_limits() {
    let fit = &base().fit;
    let summary = &fit.uncertainty.as_ref().unwrap().coordinate_matrix_summary;
    let se = |label: &str| {
        let k = summary.parameters.iter().position(|l| l == label).unwrap();
        summary.covariance.as_ref().unwrap()[k][k].sqrt()
    };
    let labels = json!({"kind": "named",
                        "targets": [{"kind": "parameter", "id": "Ka"},
                                    {"kind": "variance", "effect": "ETA_CL"},
                                    {"kind": "parameter", "id": "V"}]});
    let v = mantra_types::math::ln(fit.model.parameters[1].value);
    let request = boxed(json!({
        "coordinates": labels, "standard_errors": 0.5, "explained_variance": 0.5,
        "limits": [{"target": {"kind": "parameter", "id": "V"},
                    "range": {"chart": [v - 0.125, v + 0.25]}}]
    }));
    let bank = build(&request, None, None);
    let resolved = bank.design_box.clone().unwrap();
    assert_eq!(
        bank.declared_box(),
        Some((resolved.lower.clone(), resolved.upper.clone()))
    );
    let (ka, omega) = (&bank.axes[1], &bank.axes[2]);
    assert_eq!(
        (ka.coordinate.as_str(), omega.chart.as_str()),
        ("log_Ka", "log_cholesky_diagonal")
    );
    // A fixed effect: the base plus and minus the declared multiple of its standard error.
    assert!((resolved.lower[1] - (ka.base - 0.5 * se("log_Ka"))).abs() < 1e-12);
    assert!((resolved.upper[1] - (ka.base + 0.5 * se("log_Ka"))).abs() < 1e-12);
    // An Omega diagonal reaches down at least to where half the variance is explained.
    let by_se = omega.base - 0.5 * se("omega_log_cholesky_0_0");
    let by_share = omega.base + 0.5 * mantra_types::math::ln(0.5);
    assert!((resolved.lower[2] - by_se.min(by_share)).abs() < 1e-12);
    assert!((resolved.upper[2] - (omega.base + 0.5 * se("omega_log_cholesky_0_0"))).abs() < 1e-12);
    // Declared limits replace both rules.
    assert_eq!(
        (resolved.lower[3], resolved.upper[3]),
        (v - 0.125, v + 0.25)
    );
    for (a, row) in bank.scaling.iter().enumerate() {
        assert!((row[a] - (resolved.upper[a] - resolved.lower[a])).abs() < 1e-12);
    }
    for point in &bank.points[1..] {
        for (a, x) in point.coordinates.iter().enumerate() {
            assert!(resolved.lower[a] <= *x && *x <= resolved.upper[a]);
        }
    }
    assert!(bank.checks.passed, "{:?}", bank.checks.problems);

    // Declared limits that leave the base value out.
    let outside = boxed(json!({
        "coordinates": labels, "limits": [{"target": {"kind": "parameter", "id": "V"},
                                         "range": {"chart": [v + 0.125, v + 0.25]}}]
    }));
    let error = refusal(fit, &outside);
    assert!(error.contains("do not contain its base value"), "{error}");
    // No standard error to place a shared axis by.
    let plain = boxed(
        json!({"coordinates": {"kind": "named", "targets": [{"kind": "parameter", "id": "Ka"}]}}),
    );
    let mut renamed = fit.clone();
    let summary = &mut renamed
        .uncertainty
        .as_mut()
        .unwrap()
        .coordinate_matrix_summary;
    let k = summary
        .parameters
        .iter()
        .position(|l| l == "log_Ka")
        .unwrap();
    summary.parameters[k] = "log_KA".into();
    let error = refusal(&renamed, &plain);
    assert!(
        error.contains("is of other coordinates than the plan's chart"),
        "{error}"
    );
    let mut bare = fit.clone();
    bare.uncertainty
        .as_mut()
        .unwrap()
        .coordinate_matrix_summary
        .covariance = None;
    let error = refusal(&bare, &plain);
    assert!(
        error.contains("no positive standard error for Ka (log scale)"),
        "{error}"
    );
}

#[test]
fn a_covariance_design_needs_the_fits_covariance_over_its_axes() {
    let fit = &base().fit;
    let request = covariance(json!(["CL", "V"]));
    let mut bare = fit.clone();
    bare.uncertainty
        .as_mut()
        .unwrap()
        .coordinate_matrix_summary
        .covariance = None;
    let error = refusal(&bare, &request);
    assert!(error.contains("has no coordinate covariance"), "{error}");
    let mut renamed = fit.clone();
    let summary = &mut renamed
        .uncertainty
        .as_mut()
        .unwrap()
        .coordinate_matrix_summary;
    let k = summary
        .parameters
        .iter()
        .position(|l| l == "log_V")
        .unwrap();
    summary.parameters[k] = "log_Vc".into();
    let error = refusal(&renamed, &request);
    assert!(
        error.contains("coordinate covariance is of other coordinates than the plan's chart"),
        "{error}"
    );
    let mut indefinite = fit.clone();
    let summary = &mut indefinite
        .uncertainty
        .as_mut()
        .unwrap()
        .coordinate_matrix_summary;
    summary.covariance.as_mut().unwrap()[k][k] *= -1.0;
    let error = refusal(&indefinite, &request);
    assert!(
        error.contains("covariance over the axes is not positive definite"),
        "{error}"
    );
    // The design's scaling is that covariance's Cholesky factor: L L^T gives it back.
    let bank = small();
    let summary = &fit.uncertainty.as_ref().unwrap().coordinate_matrix_summary;
    let index: Vec<usize> = ["log_CL", "log_V"]
        .iter()
        .map(|l| summary.parameters.iter().position(|p| p == l).unwrap())
        .collect();
    let cov = summary.covariance.as_ref().unwrap();
    for a in 0..2 {
        for b in 0..2 {
            let product: f64 = (0..2)
                .map(|k| bank.scaling[a][k] * bank.scaling[b][k])
                .sum();
            let expected = cov[index[a]][index[b]];
            assert!((product - expected).abs() <= 1e-12 * expected.abs().max(1e-12));
        }
    }
    assert_eq!(bank.declared_box(), None);
}

#[test]
fn a_mode_box_needs_modes_that_spread() {
    let request = request(json!({
        "axes": ["CL", "V"],
        "design": {"kind": "sobol_mode_box", "points_per_scramble": 8, "scrambles": 1,
                   "diagnostic_scrambles": 0, "margin": 0.1},
        "seed": 1
    }));
    let mut flat = base().fit.clone();
    for subject in &mut flat.population_evaluation.subjects {
        subject.eta[1] = 0.25;
    }
    let error = refusal(&flat, &request);
    assert!(
        error.contains("do not spread along `V`'s effect `ETA_V`"),
        "{error}"
    );
    let mut short = base().fit.clone();
    let name = short.population_evaluation.subjects[3].subject.0.clone();
    short.population_evaluation.subjects[3].eta.truncate(1);
    let error = refusal(&short, &request);
    assert!(
        error.contains(&format!(
            "subject {name} has no conditional mode for `ETA_V`"
        )),
        "{error}"
    );
    // A mode box whose resolved box is gone has no box to declare; a declared box is its own.
    let mut unresolved = small().clone();
    unresolved.design = request.bank.design.clone();
    assert_eq!(unresolved.declared_box(), None);
    let mut declared = small().clone();
    declared.design = BankDesign::SobolBox {
        points_per_scramble: 8,
        scrambles: 1,
        diagnostic_scrambles: 0,
        lower: vec![0.0, 1.0],
        upper: vec![2.0, 3.0],
        sequence: PointSequence::Sobol,
    };
    assert_eq!(
        declared.declared_box(),
        Some((vec![0.0, 1.0], vec![2.0, 3.0]))
    );
}

#[test]
fn a_point_no_plan_exists_at_fails_whole_and_stays_in_the_bank() {
    // An Omega coordinate of 800 is a standard deviation of e^800.
    let request = boxed(json!({
        "coordinates": {"kind": "named", "targets": [{"kind": "variance", "effect": "ETA_CL"}]},
        "limits": [{"target": {"kind": "variance", "effect": "ETA_CL"},
                    "range": {"chart": [-3.0, 1600.0]}}]
    }));
    let mut request = request;
    request.bank.cold_start_control_points = 99;
    let bank = build(&request, None, None);
    // Every point again with no warm start: a point with no plan fails both ways, which is
    // agreement.
    let cold = bank.checks.cold_start.as_ref().unwrap();
    assert_eq!((cold.points, cold.status_disagreements), (17, 0));
    let failed: Vec<_> = bank.points.iter().filter(|p| p.failure.is_some()).collect();
    assert!(!failed.is_empty());
    assert_eq!(bank.totals.failed_points, failed.len());
    for point in &failed {
        // The plan's own refusal of a covariance that is not finite.
        let why = point.failure.as_deref().unwrap();
        assert!(why.contains("covariance"), "{why}");
        assert!(point.coordinates[1] > 300.0);
        assert!(point.nll.iter().all(Option::is_none));
        assert_eq!(point.population_objective, None);
        let expected: Vec<RowFailure> = (0..bank.subjects.len())
            .map(|subject| RowFailure {
                subject,
                reason: "the point could not be evaluated".into(),
            })
            .collect();
        assert_eq!(point.failures, expected);
    }
    assert!(bank.totals.failed_rows >= failed.len() * bank.subjects.len());
    assert_eq!(
        bank.totals.subject_evaluations,
        bank.points.len() * bank.subjects.len()
    );
    // The anchor is the base fit still.
    assert!(bank.checks.passed, "{:?}", bank.checks.problems);
    assert!(
        check_bank(&bank, None, &RuntimePolicy::default())
            .unwrap()
            .passed
    );
}

#[test]
fn searches_that_stop_short_and_flagged_hessians_are_recorded_by_row() {
    let base = base();
    let mut request = covariance(json!(["CL", "V"]));
    request.bank.conditional_hessian_flag_below = 1e9;
    request.bank.cold_start_control_points = 2;
    let policy = RuntimePolicy {
        eta_max_iterations: 1,
        ..RuntimePolicy::default()
    };
    let bank = build_bank(
        &BankInputs {
            package: &base.package,
            fit: (&base.fit).into(),
            population: &base.population,
            policy: &policy,
            parent: None,
        },
        &request,
    )
    .unwrap();
    let n = bank.subjects.len();
    // Every audited subject at every point is below a threshold of 1e9, with its eigenvalue.
    assert_eq!(
        bank.totals.flagged_rows,
        bank.points.len() * n - bank.totals.failed_rows
    );
    for point in &bank.points {
        for flag in &point.flags {
            assert_eq!(flag.verdict, "nearly_singular");
            let smallest = flag.smallest_eigenvalue.unwrap();
            assert!(smallest > 0.0 && smallest < 1e9);
        }
        for row in &point.stopped_short {
            assert_eq!(row.status, "unconverged");
            assert_eq!(row.iterations, 1);
            assert!(point.nll[row.subject].is_some());
        }
    }
    // One iteration from the base modes does not reach a moved point's mode.
    assert!(bank.totals.stopped_short_rows > 0);
    assert_eq!(
        bank.totals.stopped_short_rows,
        bank.points
            .iter()
            .map(|p| p.stopped_short.len())
            .sum::<usize>()
    );
    assert_eq!(bank.checks.cold_start.as_ref().unwrap().points, 2);
    // The policy is pinned: this bank is no parent for one built under the default policy.
    let mut augmented = request.clone();
    augmented.bank.augmentation = Some(mantra_postre::Augmentation {
        scrambles: 1,
        points: Vec::new(),
    });
    let error = refusal_with(&base.package, &base.fit, Some(&bank), &augmented);
    assert!(error.contains("the parent's pins differ"), "{error}");
}

#[test]
fn an_augmentation_is_refused_on_a_parent_it_does_not_extend() {
    let fit = &base().fit;
    let package = &base().package;
    let parent = small();
    let mut augmented = covariance(json!(["CL", "V"]));
    augmented.bank.augmentation = Some(mantra_postre::Augmentation {
        scrambles: 1,
        points: Vec::new(),
    });
    // A parent edited after its digest was taken.
    let mut edited = parent.clone();
    edited.totals.iterations += 1;
    let error = refusal_with(package, fit, Some(&edited), &augmented);
    assert!(
        error.contains("the parent bank's digest does not match its content"),
        "{error}"
    );
    // A parent of another seed is another design.
    let mut other = augmented.clone();
    other.bank.seed = 12;
    let error = refusal_with(package, fit, Some(parent), &other);
    assert!(error.contains("the parent's pins differ"), "{error}");
    // A parent with nothing to append.
    let error = refusal_with(package, fit, Some(parent), &covariance(json!(["CL", "V"])));
    assert!(
        error.contains("a bank with a parent needs an `augmentation`"),
        "{error}"
    );
}

#[test]
fn check_bank_names_each_structure_problem() {
    let bank = small();
    assert!(
        check_bank(bank, None, &RuntimePolicy::default())
            .unwrap()
            .passed
    );
    let has = |bank: SurfaceBank, parent: Option<&SurfaceBank>, wording: &str| {
        let found = problems(&bank, parent);
        assert!(
            found.iter().any(|p| p.contains(wording)),
            "{wording}: {found:?}"
        );
        found
    };
    let mut schema = bank.clone();
    schema.schema_version = "mantra.postre-bank/v0".into();
    let found = has(
        redigested(schema),
        None,
        "schema mantra.postre-bank/v0 is not mantra.postre-bank/v1alpha1",
    );
    assert_eq!(found.len(), 1, "{found:?}");

    let mut moved = bank.clone();
    moved.points[0].coordinates[0] += 0.5;
    has(
        redigested(moved),
        None,
        "the anchor is not at the axes' base values",
    );

    let mut role = bank.clone();
    role.points[0].role = PointRole::Core;
    let found = has(redigested(role), None, "design id 0 is not the anchor");
    // With no anchor there is no anchor objective to compare with the fit's.
    assert!(found
        .iter()
        .any(|p| p == "the anchor has no population objective"));

    let mut empty = bank.clone();
    empty.points.clear();
    has(redigested(empty), None, "design id 0 is not the anchor");

    let mut dimension = bank.clone();
    dimension.points[2].coordinates.pop();
    has(
        redigested(dimension),
        None,
        "point 2 has the wrong dimension",
    );

    let mut entries = bank.clone();
    entries.points[3].nll.pop();
    has(
        redigested(entries),
        None,
        "point 3 does not have one entry per subject",
    );

    let mut twice = bank.clone();
    twice.points[4].nll[1] = None;
    twice.points[4].population_objective = None;
    for _ in 0..2 {
        twice.points[4].failures.push(RowFailure {
            subject: 1,
            reason: "edited".into(),
        });
    }
    let found = has(
        redigested(twice),
        None,
        "point 4 names a failed subject twice",
    );
    assert!(
        found.iter().any(|p| p.contains("recorded totals")),
        "{found:?}"
    );

    // The recorded checks are re-derived: a fit objective a nat away fails the anchor check.
    let mut anchor = bank.clone();
    anchor.checks.fit_objective += 1.0;
    let found = has(
        redigested(anchor),
        None,
        "the anchor's objective differs from the base fit's by -1",
    );
    assert!(
        found.iter().any(|p| p.contains("recorded checks")),
        "{found:?}"
    );

    let mut cold = bank.clone();
    cold.checks.cold_start = Some(ColdStartControl {
        points: 2,
        max_nll_difference: 0.0,
        status_disagreements: 3,
    });
    has(
        redigested(cold),
        None,
        "3 subject(s) were evaluated with a warm start and failed without one",
    );

    // A parent the bank does not name, and one whose points are not its first points.
    let mut longer = bank.clone();
    longer.points.push(bank.points[1].clone());
    let longer = redigested(longer);
    let found = has(
        bank.clone(),
        Some(&longer),
        "the bank does not name this parent",
    );
    assert!(found
        .iter()
        .any(|p| p.contains("the parent's points are not this bank's first points")));
}

#[test]
fn a_latin_hypercube_covers_any_number_of_axes_one_point_per_stratum() {
    let (dims, n) = (25, 12);
    let points = unit_points(PointSequence::LatinHypercube, dims, 9, 2, n).unwrap();
    assert_eq!(points.len(), n);
    for a in 0..dims {
        let mut strata: Vec<usize> = points.iter().map(|p| (p[a] * n as f64) as usize).collect();
        strata.sort_unstable();
        assert_eq!(strata, (0..n).collect::<Vec<_>>(), "axis {a}");
    }
    // Keyed by scramble: the same key gives the same points, another scramble others.
    assert_eq!(
        points,
        unit_points(PointSequence::LatinHypercube, dims, 9, 2, n).unwrap()
    );
    assert_ne!(
        points,
        unit_points(PointSequence::LatinHypercube, dims, 9, 3, n).unwrap()
    );
    // Sobol' has a table of direction numbers and refuses past it.
    let error = unit_points(PointSequence::Sobol, dims, 9, 2, n)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("supports 1..=20 dimensions, got 25"),
        "{error}"
    );
}

/// A bank's class terms are held to its mixture: terms with no mixture to marginalize them, a
/// mixture without its terms, and a subject with terms and no marginal value are each a problem.
#[test]
fn class_terms_that_do_not_belong_to_the_banks_mixture_are_named() {
    let mut unowned = small().clone();
    unowned.points[2].class_nll = vec![unowned.points[2].nll.clone()];
    let found = problems(&redigested(unowned), None);
    assert_eq!(found, ["point 2 has class terms and the bank no mixture"]);

    // Two classes with one subject term between them: the marginal is that term, at any weights.
    let mut mixed = small().clone();
    mixed.mixture = Some(BankMixture {
        mixture: "MIX".into(),
        classes: vec!["A".into(), "B".into()],
        weights: vec![0.3, 0.7],
    });
    for point in &mut mixed.points {
        point.class_nll = vec![point.nll.clone(), point.nll.clone()];
    }
    let whole = check_bank(&redigested(mixed.clone()), None, &RuntimePolicy::default()).unwrap();
    assert!(whole.passed, "{whole:#?}");

    let mut short = mixed.clone();
    short.points[3].class_nll.pop();
    let found = problems(&redigested(short), None);
    assert_eq!(
        found,
        ["point 3 does not have one term per class and subject"]
    );

    let mut lost = mixed;
    lost.points[4].nll[1] = None;
    let found = problems(&redigested(lost), None);
    assert!(
        found
            .iter()
            .any(|p| p.starts_with("point 4, subject 1: the term is not its class terms")),
        "{found:?}"
    );
}
