//! The coordinate chart each latent-structure metric field declares: its construction refusals,
//! its natural-parameter descriptors on every parameter domain, and the natural-scale point and
//! Jacobian it reports (`GroupMetricField`, `GroupOccasionMetricField`, `GroupChainMetricField`,
//! `OccasionMetricField`).
//!
//! The chart is checked against nothing the field computes for itself: the Jacobian is compared
//! with central differences of the natural values the same field reports at neighbouring
//! coordinates, the log-determinant with an elimination done here, and the descriptors with the
//! chart table the model grammar documents for each parameter domain.

use mantra_types::math;
#[path = "support/group_chain.rs"]
mod chain;
#[path = "support/group_hub_recovery.rs"]
mod hub;
#[path = "support/group_occasion_recovery_fixture.rs"]
mod occasion;

use mantra_data::SegmentedPopulation;
use mantra_fit::geometric_uncertainty::ParameterPoint;
use mantra_fit::geometric_uncertainty_group::{GroupExperimentalMetricKind, GroupMetricField};
use mantra_fit::geometric_uncertainty_group_chain::{
    GroupChainExperimentalMetricKind, GroupChainMetricField,
};
use mantra_fit::geometric_uncertainty_group_occasion::{
    GroupOccasionExperimentalMetricKind, GroupOccasionMetricField,
};
use mantra_fit::geometric_uncertainty_occasion::{
    OccasionExperimentalMetricKind, OccasionMetricField,
};
use mantra_model::{ExecutableModelPlan, ParameterDomain, RuntimePolicy};
use mantra_types::{MantraError, Result};

/// One natural-parameter descriptor, reduced to what the chart table states.
#[derive(Debug, Clone, PartialEq)]
struct Row {
    parameter: String,
    chart: String,
    lower: Option<f64>,
    upper: Option<f64>,
    percent_rse_meaningful: bool,
}

/// A field's natural point at coordinates.
type PointAt<'a> = Box<dyn Fn(&[f64]) -> Result<ParameterPoint> + 'a>;

/// A field's declared chart, whichever structure it belongs to.
struct Chart<'a> {
    label: &'static str,
    coordinates: Vec<f64>,
    names: Vec<String>,
    rows: Vec<Row>,
    point_at: PointAt<'a>,
}

macro_rules! chart_of {
    ($label:expr, $field:expr) => {{
        let field = $field;
        Chart {
            label: $label,
            coordinates: field.coordinates().unwrap(),
            names: field.parameter_names(),
            rows: field
                .natural_parameter_descriptors()
                .unwrap()
                .into_iter()
                .map(|descriptor| Row {
                    parameter: descriptor.parameter,
                    chart: descriptor.chart,
                    lower: descriptor.lower_bound,
                    upper: descriptor.upper_bound,
                    percent_rse_meaningful: descriptor.percent_rse_meaningful,
                })
                .collect(),
            point_at: Box::new(move |c| field.parameter_point_at(c)),
        }
    }};
}

fn policy() -> RuntimePolicy {
    RuntimePolicy::default()
}

/// `ln |det J|` by Gaussian elimination with partial pivoting.
#[allow(clippy::needless_range_loop)]
fn log_abs_determinant(matrix: &[Vec<f64>]) -> f64 {
    let n = matrix.len();
    let mut a: Vec<Vec<f64>> = matrix.to_vec();
    let mut log_det = 0.0;
    for column in 0..n {
        let pivot = (column..n)
            .max_by(|&x, &y| a[x][column].abs().total_cmp(&a[y][column].abs()))
            .unwrap();
        a.swap(column, pivot);
        let diagonal = a[column][column];
        assert!(diagonal != 0.0, "singular Jacobian");
        log_det += math::ln(diagonal.abs());
        for row in column + 1..n {
            let factor = a[row][column] / diagonal;
            for k in column..n {
                let value = a[column][k];
                a[row][k] -= factor * value;
            }
        }
    }
    log_det
}

/// The chart of a field agrees with itself: one name, one descriptor and one natural value per
/// coordinate; the natural point is inside the bounds its descriptor states; its Jacobian is the
/// derivative of the natural values the field reports at neighbouring coordinates; its
/// log-determinant is that Jacobian's.
fn assert_chart_is_self_consistent(chart: &Chart<'_>) {
    let label = chart.label;
    let n = chart.coordinates.len();
    assert_eq!(chart.names.len(), n, "{label}: one name per coordinate");
    assert_eq!(
        chart.rows.len(),
        n,
        "{label}: one descriptor per coordinate"
    );
    for (row, name) in chart.rows.iter().zip(&chart.names) {
        assert_eq!(&row.parameter, name, "{label}: descriptor order");
        // A variance is a positive ratio-scale quantity; a covariance is neither.
        if name.contains("_variance[") {
            assert_eq!(row.lower, Some(0.0), "{label}: {name}");
            assert!(row.percent_rse_meaningful, "{label}: {name}");
        }
        if name.contains("_covariance[") {
            assert_eq!(row.lower, None, "{label}: {name}");
            assert!(!row.percent_rse_meaningful, "{label}: {name}");
        }
    }
    let point = (chart.point_at)(&chart.coordinates).unwrap();
    assert_eq!(point.coordinates, chart.coordinates, "{label}");
    assert_eq!(point.natural_values.len(), n, "{label}");
    assert_eq!(point.natural_jacobian.len(), n, "{label}");
    for (row, value) in chart.rows.iter().zip(&point.natural_values) {
        if let Some(lower) = row.lower {
            assert!(
                *value > lower,
                "{label}: {} = {value} <= {lower}",
                row.parameter
            );
        }
        if let Some(upper) = row.upper {
            assert!(
                *value < upper,
                "{label}: {} = {value} >= {upper}",
                row.parameter
            );
        }
    }
    for j in 0..n {
        let step = 1e-5 * chart.coordinates[j].abs().max(1.0);
        let at = |offset: f64| {
            let mut coordinates = chart.coordinates.clone();
            coordinates[j] += offset;
            (chart.point_at)(&coordinates).unwrap().natural_values
        };
        let (up, down) = (at(step), at(-step));
        for i in 0..n {
            let difference = (up[i] - down[i]) / (2.0 * step);
            let exact = point.natural_jacobian[i][j];
            assert!(
                (difference - exact).abs() <= 1e-5 * exact.abs().max(difference.abs()) + 1e-7,
                "{label}: d {} / d coordinate {j}: analytic {exact}, differenced {difference}",
                chart.names[i]
            );
        }
    }
    let expected = log_abs_determinant(&point.natural_jacobian);
    assert!(
        (point.log_abs_natural_jacobian_determinant - expected).abs()
            <= 1e-9 * expected.abs().max(1.0),
        "{label}: {} vs {expected}",
        point.log_abs_natural_jacobian_determinant
    );
    // A coordinate vector of the wrong length is refused by name, never padded or truncated.
    let error = (chart.point_at)(&chart.coordinates[..n - 1]).err().unwrap();
    assert!(
        matches!(&error, MantraError::Validation(message) if message.contains("coordinate dimension mismatch")),
        "{label}: {error:?}"
    );
}

/// The chart each domain declares for a fixed effect, from the grammar's chart table.
fn fixed_row(parameter: &str, domain: ParameterDomain) -> Row {
    let (chart, lower, upper, rse) = match domain {
        ParameterDomain::Real => ("identity_euclidean", None, None, false),
        ParameterDomain::Positive => ("log_positive", Some(0.0), None, true),
        ParameterDomain::Bounded { lower, upper } => {
            ("scaled_logit_bounded", Some(lower), Some(upper), false)
        }
        ParameterDomain::GreaterThan { lower } => {
            ("shifted_log_greater_than", Some(lower), None, false)
        }
        ParameterDomain::LessThan { upper } => {
            ("reflected_log_less_than", None, Some(upper), false)
        }
        ParameterDomain::Nonnegative => ("square_nonnegative", Some(0.0), None, false),
    };
    Row {
        parameter: parameter.into(),
        chart: chart.into(),
        lower,
        upper,
        percent_rse_meaningful: rse,
    }
}

/// A residual scale on a positive or nonnegative domain is charted by its log; the others by their
/// own chart.
fn residual_row(parameter: &str, domain: ParameterDomain) -> Row {
    match domain {
        ParameterDomain::Positive | ParameterDomain::Nonnegative => Row {
            parameter: parameter.into(),
            chart: "log_positive".into(),
            lower: Some(0.0),
            upper: None,
            percent_rse_meaningful: true,
        },
        other => Row {
            percent_rse_meaningful: false,
            ..fixed_row(parameter, other)
        },
    }
}

/// `plan` with the named parameters moved to a domain and value.
fn redomain(
    plan: &ExecutableModelPlan,
    edits: &[(&str, ParameterDomain, f64)],
) -> ExecutableModelPlan {
    let mut scientific = plan.model.clone();
    for (id, domain, value) in edits {
        let parameter = scientific
            .parameters
            .iter_mut()
            .find(|parameter| parameter.id.0 == *id)
            .unwrap();
        parameter.domain = *domain;
        parameter.value = *value;
    }
    scientific.compile().unwrap()
}

/// Every domain a fixed effect and a residual scale can be declared on, spread over the two fixed
/// effects (`CL`, `V`) and the residual scale (`residual`) of a plan.
fn domain_variants(residual: &'static str) -> Vec<Vec<(&'static str, ParameterDomain, f64)>> {
    vec![
        vec![
            ("CL", ParameterDomain::Real, 5.0),
            (
                "V",
                ParameterDomain::Bounded {
                    lower: 1.0,
                    upper: 60.0,
                },
                20.0,
            ),
            (
                residual,
                ParameterDomain::Bounded {
                    lower: 0.0,
                    upper: 1.0,
                },
                0.3,
            ),
        ],
        vec![
            ("CL", ParameterDomain::GreaterThan { lower: 1.0 }, 5.0),
            ("V", ParameterDomain::LessThan { upper: 100.0 }, 20.0),
            (residual, ParameterDomain::GreaterThan { lower: 0.1 }, 0.3),
        ],
        vec![
            ("CL", ParameterDomain::Nonnegative, 5.0),
            ("V", ParameterDomain::Positive, 20.0),
            (residual, ParameterDomain::Positive, 0.3),
        ],
    ]
}

/// The descriptors of `chart` on the fixed and residual positions are the table's rows for the
/// declared domains.
fn assert_domain_rows(chart: &Chart<'_>, plan: &ExecutableModelPlan) {
    let domain_of = |id: &str| {
        plan.model
            .parameters
            .iter()
            .find(|parameter| parameter.id.0 == id)
            .unwrap()
            .domain
    };
    let fixed = plan.fixed_parameter_ids.len();
    for (index, id) in plan.fixed_parameter_ids.iter().enumerate() {
        assert_eq!(
            chart.rows[index],
            fixed_row(&id.0, domain_of(&id.0)),
            "{}: fixed {}",
            chart.label,
            id.0
        );
    }
    let residuals = plan.residual_parameter_ids();
    let first_residual = chart.rows.len() - residuals.len();
    assert!(first_residual >= fixed);
    for (offset, id) in residuals.iter().enumerate() {
        assert_eq!(
            chart.rows[first_residual + offset],
            residual_row(&id.0, domain_of(&id.0)),
            "{}: residual {}",
            chart.label,
            id.0
        );
    }
}

/// `plan` with a second effect, correlated with the first, added to every random-effect block and
/// acting on the volume: every covariance a block can have then exists, at every level.
fn widened(plan: &ExecutableModelPlan) -> ExecutableModelPlan {
    let mut value = serde_json::to_value(&plan.model).unwrap();
    let mut added = Vec::new();
    for block in value["random_effects"].as_array_mut().unwrap() {
        let first = block["effects"][0].as_str().unwrap().to_string();
        let name = format!("{first}_V");
        block["effects"]
            .as_array_mut()
            .unwrap()
            .push(name.clone().into());
        let rows = block["covariance"].as_array_mut().unwrap();
        let size = rows.len();
        for row in rows.iter_mut() {
            row.as_array_mut().unwrap().push(0.004.into());
        }
        let mut last: Vec<serde_json::Value> = vec![0.004.into(); size];
        last.push(0.03.into());
        rows.push(last.into());
        added.push(name);
    }
    for parameter in value["individual_parameters"].as_array_mut().unwrap() {
        if parameter["id"] == "V_i" {
            let effects: Vec<serde_json::Value> = added
                .iter()
                .map(|id| serde_json::json!({"op": "random_effect", "id": id}))
                .collect();
            parameter["expression"] = serde_json::json!({
                "op": "multiply",
                "args": [
                    {"op": "fixed", "id": "V"},
                    {"op": "exp", "arg": {"op": "add", "args": effects}}
                ]
            });
        }
    }
    serde_json::from_value::<mantra_model::ScientificModel>(value)
        .unwrap()
        .compile()
        .unwrap()
}

fn chain_plan() -> ExecutableModelPlan {
    chain::group_chain_model(
        chain::TRUE_CL,
        chain::TRUE_V,
        chain::TRUE_SIGMA_ADD,
        chain::TRUE_OMEGA_VAR,
        chain::TRUE_SIGMA_SITE_VAR,
        Some(chain::TRUE_SIGMA_STUDY_VAR),
    )
    .compile()
    .unwrap()
}

fn group_plan() -> ExecutableModelPlan {
    hub::individual_group_plan(5.0, 20.0, 0.3, 0.04, 0.09)
}

fn group_occasion_plan() -> ExecutableModelPlan {
    occasion::group_occasion_model(5.0, 20.0, 0.3, 0.04, 0.03, 0.09)
}

fn group_occasion_period_plan() -> ExecutableModelPlan {
    occasion::group_occasion_period_model(5.0, 20.0, 0.3, 0.04, 0.03, 0.02, 0.09)
}

/// Sites in studies, with the occasion effect of [`group_occasion_plan`] on the clearance. `nested`
/// is whether a site names its study as its parent.
fn chain_occasion_plan(nested: bool) -> ExecutableModelPlan {
    let mut value = serde_json::to_value(&chain_plan().model).unwrap();
    let beside = serde_json::to_value(&group_occasion_plan().model).unwrap();
    let occasion = (beside["random_effects"].as_array().unwrap().iter())
        .find(|block| block["level"].get("occasion").is_some())
        .unwrap()
        .clone();
    let clearance = (value["individual_parameters"].as_array_mut().unwrap())
        .iter_mut()
        .find(|parameter| parameter["id"] == "CL_i")
        .unwrap();
    let typical = clearance["expression"].take();
    clearance["expression"] = serde_json::json!({"op": "multiply", "args": [
        typical, {"op": "exp", "arg": {"op": "random_effect", "id": occasion["effects"][0]}},
    ]});
    let blocks = value["random_effects"].as_array_mut().unwrap();
    if !nested {
        for block in blocks.iter_mut() {
            let level = block.get_mut("level");
            if let Some(group) = level.and_then(|level| level.get_mut("group")) {
                group.as_object_mut().unwrap().remove("parent");
            }
        }
    }
    blocks.push(occasion);
    serde_json::from_value::<mantra_model::ScientificModel>(value)
        .unwrap()
        .compile()
        .unwrap()
}

fn occasion_plan() -> ExecutableModelPlan {
    occasion::occasion_only_model(5.0, 20.0, 0.3, 0.04, 0.03)
}

fn occasion_period_plan() -> ExecutableModelPlan {
    occasion::occasion_period_only_model(5.0, 20.0, 0.3, 0.04, 0.03, 0.02)
}

fn group_population() -> SegmentedPopulation {
    hub::individual_cohort(1, 3, 2)
}

fn chain_population() -> SegmentedPopulation {
    chain::generate_population(1)
}

fn occasion_population() -> SegmentedPopulation {
    occasion::generate_population(1, 3, 2)
}

fn period_population() -> SegmentedPopulation {
    occasion::generate_population_with_period(1, 3, 2)
}

fn group_chart<'a>(
    plan: &'a ExecutableModelPlan,
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
) -> Chart<'a> {
    chart_of!(
        "group",
        GroupMetricField::new(
            plan,
            population,
            policy,
            GroupExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
            1e-4,
            1e-4,
            1e-6,
        )
        .unwrap()
    )
}

fn chain_chart<'a>(
    plan: &'a ExecutableModelPlan,
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
) -> Chart<'a> {
    chart_of!(
        "group chain",
        GroupChainMetricField::new(
            plan,
            population,
            policy,
            GroupChainExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
            1e-4,
            1e-4,
            1e-6,
        )
        .unwrap()
    )
}

fn group_occasion_chart<'a>(
    plan: &'a ExecutableModelPlan,
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
) -> Chart<'a> {
    chart_of!(
        "group occasion",
        GroupOccasionMetricField::new(
            plan,
            population,
            policy,
            GroupOccasionExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
            1e-4,
            1e-4,
            1e-6,
        )
        .unwrap()
    )
}

fn occasion_chart<'a>(
    plan: &'a ExecutableModelPlan,
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
) -> Chart<'a> {
    chart_of!(
        "occasion",
        OccasionMetricField::new(
            plan,
            population,
            policy,
            OccasionExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
            1e-4,
            1e-6,
        )
        .unwrap()
    )
}

#[test]
fn a_group_field_declares_a_self_consistent_chart_on_every_parameter_domain() {
    let population = group_population();
    let policy = policy();
    let base = group_plan();
    assert_chart_is_self_consistent(&group_chart(&base, &population, &policy));
    for edits in domain_variants("SIGMA") {
        let plan = redomain(&base, &edits);
        let chart = group_chart(&plan, &population, &policy);
        assert_domain_rows(&chart, &plan);
        assert_chart_is_self_consistent(&chart);
    }
}

#[test]
fn a_group_chain_field_declares_a_self_consistent_chart_on_every_parameter_domain() {
    let population = chain_population();
    let policy = policy();
    let base = chain_plan();
    assert_chart_is_self_consistent(&chain_chart(&base, &population, &policy));
    for edits in domain_variants("SIGMA") {
        let plan = redomain(&base, &edits);
        let chart = chain_chart(&plan, &population, &policy);
        assert_domain_rows(&chart, &plan);
        assert_chart_is_self_consistent(&chart);
    }
}

#[test]
fn a_group_occasion_field_declares_a_self_consistent_chart_on_every_parameter_domain() {
    let population = occasion_population();
    let policy = policy();
    let base = group_occasion_plan();
    assert_chart_is_self_consistent(&group_occasion_chart(&base, &population, &policy));
    for edits in domain_variants("SIGMA") {
        let plan = redomain(&base, &edits);
        let chart = group_occasion_chart(&plan, &population, &policy);
        assert_domain_rows(&chart, &plan);
        assert_chart_is_self_consistent(&chart);
    }
}

/// A period-level block adds its own variance and covariance coordinates between Pi's and
/// Sigma_group's, named `rho_*`, charted like the others.
#[test]
fn a_group_occasion_field_with_a_period_block_declares_rho_coordinates_between_pi_and_the_group() {
    let population = period_population();
    let policy = policy();
    let plan = group_occasion_period_plan();
    let chart = group_occasion_chart(&plan, &population, &policy);
    let names: Vec<&str> = chart.names.iter().map(String::as_str).collect();
    let position = |name: &str| names.iter().position(|n| *n == name).unwrap();
    let rho = names
        .iter()
        .position(|name| name.starts_with("rho_variance["))
        .expect("a rho coordinate");
    assert!(position("pi_variance[KAPPA_CL]") < rho);
    assert!(rho < position("sigma_group_variance[KAPPA_SITE]"));
    assert_eq!(
        chart.rows[rho].chart,
        "row_major_log_cholesky_to_rho_lower_triangle"
    );
    assert!(chart.rows[rho].percent_rse_meaningful);
    assert_chart_is_self_consistent(&chart);
}

#[test]
fn an_occasion_field_declares_a_self_consistent_chart_on_every_parameter_domain() {
    let population = occasion_population();
    let policy = policy();
    let base = occasion_plan();
    assert_chart_is_self_consistent(&occasion_chart(&base, &population, &policy));
    for edits in domain_variants("SIGMA") {
        let plan = redomain(&base, &edits);
        let chart = occasion_chart(&plan, &population, &policy);
        assert_domain_rows(&chart, &plan);
        assert_chart_is_self_consistent(&chart);
    }
}

fn assert_names_include(chart: &Chart<'_>, prefixes: &[&str]) {
    for prefix in prefixes {
        assert!(
            chart.names.iter().any(|name| name.starts_with(prefix)),
            "{}: no coordinate named {prefix}...: {:?}",
            chart.label,
            chart.names
        );
    }
}

/// With two correlated effects in every block, each block has a covariance coordinate besides its
/// variances, named, charted and differentiated like the rest.
#[test]
fn every_covariance_a_block_can_have_is_charted_at_every_level() {
    let policy = policy();

    let (plan, population) = (widened(&group_plan()), group_population());
    let chart = group_chart(&plan, &population, &policy);
    assert_names_include(&chart, &["omega_covariance[", "sigma_group_covariance["]);
    assert_chart_is_self_consistent(&chart);

    let (plan, population) = (widened(&chain_plan()), chain_population());
    let chart = chain_chart(&plan, &population, &policy);
    assert_names_include(&chart, &["omega_covariance[", "sigma_tier_covariance["]);
    assert_chart_is_self_consistent(&chart);

    let (plan, population) = (widened(&group_occasion_plan()), occasion_population());
    let chart = group_occasion_chart(&plan, &population, &policy);
    assert_names_include(
        &chart,
        &[
            "omega_covariance[",
            "pi_covariance[",
            "sigma_group_covariance[",
        ],
    );
    assert_chart_is_self_consistent(&chart);

    let (plan, population) = (widened(&group_occasion_period_plan()), period_population());
    let chart = group_occasion_chart(&plan, &population, &policy);
    assert_names_include(
        &chart,
        &[
            "omega_covariance[",
            "pi_covariance[",
            "rho_covariance[",
            "sigma_group_covariance[",
        ],
    );
    assert_chart_is_self_consistent(&chart);

    let (plan, population) = (widened(&chain_occasion_plan(true)), chain_population());
    let chart = group_occasion_chart(&plan, &population, &policy);
    assert_names_include(
        &chart,
        &[
            "omega_covariance[",
            "pi_covariance[",
            "sigma_tier_covariance[",
        ],
    );
    let of_tiers = (chart.names.iter())
        .filter(|name| name.starts_with("sigma_tier_covariance["))
        .count();
    assert_eq!(of_tiers, 2, "{:?}", chart.names);
    assert_chart_is_self_consistent(&chart);

    let (plan, population) = (widened(&occasion_plan()), occasion_population());
    let chart = occasion_chart(&plan, &population, &policy);
    assert_names_include(&chart, &["omega_covariance[", "pi_covariance["]);
    assert_chart_is_self_consistent(&chart);
}

fn assert_refused(error: MantraError, expect_validation: bool, fragment: &str) {
    let message = match (&error, expect_validation) {
        (MantraError::Validation(message), true) | (MantraError::Unsupported(message), false) => {
            message
        }
        _ => panic!("wrong error kind for {fragment:?}: {error:?}"),
    };
    assert!(
        message.contains(fragment),
        "{fragment:?} not in {message:?}"
    );
}

#[test]
fn a_group_field_refuses_a_model_that_is_not_a_single_unparented_group_by_name() {
    let policy = policy();
    let kind = GroupExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms;
    let build = |plan: &ExecutableModelPlan, population: &SegmentedPopulation, step, ridge| {
        GroupMetricField::new(plan, population, &policy, kind, step, 1e-4, ridge).err()
    };
    assert_refused(
        build(&occasion_plan(), &occasion_population(), 1e-4, 1e-6).unwrap(),
        true,
        "GroupMetricField needs a group-level random-effect block",
    );
    assert_refused(
        build(&chain_plan(), &chain_population(), 1e-4, 1e-6).unwrap(),
        false,
        "only a single, unparented group-level random-effect block",
    );
    assert_refused(
        build(&group_occasion_plan(), &occasion_population(), 1e-4, 1e-6).unwrap(),
        false,
        "does not support a group-level random-effect block combined with an occasion/period block",
    );
    let (plan, population) = (group_plan(), group_population());
    for step in [0.0, -1e-4, f64::NAN, f64::INFINITY] {
        assert_refused(
            build(&plan, &population, step, 1e-6).unwrap(),
            true,
            "metric finite-difference step must be finite and positive",
        );
    }
    for ridge in [-1e-6, f64::NAN, f64::INFINITY] {
        assert_refused(
            build(&plan, &population, 1e-4, ridge).unwrap(),
            true,
            "metric ridge must be finite and nonnegative",
        );
    }
    // A zero ridge is a declaration, not an error.
    assert!(build(&plan, &population, 1e-4, 0.0).is_none());
}

#[test]
fn a_group_chain_field_refuses_a_model_with_no_group_or_with_an_occasion_block_by_name() {
    let policy = policy();
    let kind =
        GroupChainExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms;
    let build = |plan: &ExecutableModelPlan, population: &SegmentedPopulation, step, ridge| {
        GroupChainMetricField::new(plan, population, &policy, kind, step, 1e-4, ridge).err()
    };
    assert_refused(
        build(&occasion_plan(), &occasion_population(), 1e-4, 1e-6).unwrap(),
        true,
        "GroupChainMetricField needs a group-level random-effect block",
    );
    assert_refused(
        build(&group_occasion_plan(), &occasion_population(), 1e-4, 1e-6).unwrap(),
        false,
        "does not support a group-level random-effect block combined with an occasion/period block",
    );
    let (plan, population) = (chain_plan(), chain_population());
    for step in [0.0, -1.0, f64::NAN] {
        assert_refused(
            build(&plan, &population, step, 1e-6).unwrap(),
            true,
            "metric finite-difference step must be finite and positive",
        );
    }
    for ridge in [-1.0, f64::NAN] {
        assert_refused(
            build(&plan, &population, 1e-4, ridge).unwrap(),
            true,
            "metric ridge must be finite and nonnegative",
        );
    }
    assert!(build(&plan, &population, 1e-4, 0.0).is_none());
}

#[test]
fn a_group_occasion_field_refuses_a_model_missing_either_level_or_with_unrelated_tiers_by_name() {
    let policy = policy();
    let kind =
        GroupOccasionExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms;
    let build = |plan: &ExecutableModelPlan, population: &SegmentedPopulation, step, ridge| {
        GroupOccasionMetricField::new(plan, population, &policy, kind, step, 1e-4, ridge).err()
    };
    assert_refused(
        build(&occasion_plan(), &occasion_population(), 1e-4, 1e-6).unwrap(),
        true,
        "GroupOccasionMetricField needs a group-level random-effect block",
    );
    assert_refused(
        build(&chain_plan(), &chain_population(), 1e-4, 1e-6).unwrap(),
        true,
        "GroupOccasionMetricField needs an occasion-level random-effect block",
    );
    let nested = |nested| {
        let plan = chain_occasion_plan(nested);
        build(&plan, &chain_population(), 1e-4, 1e-6).map(|error| error.to_string())
    };
    let forest = nested(false).unwrap();
    assert!(
        forest.contains("GroupOccasionMetricField") && forest.contains("forest"),
        "{forest}"
    );
    assert_eq!(nested(true), None);
    assert_refused(
        build(&group_plan(), &group_population(), 1e-4, 1e-6).unwrap(),
        true,
        "GroupOccasionMetricField needs an occasion-level random-effect block",
    );
    let (plan, population) = (group_occasion_plan(), occasion_population());
    for step in [0.0, -1.0, f64::NAN] {
        assert_refused(
            build(&plan, &population, step, 1e-6).unwrap(),
            true,
            "metric finite-difference step must be finite and positive",
        );
    }
    for ridge in [-1.0, f64::NAN] {
        assert_refused(
            build(&plan, &population, 1e-4, ridge).unwrap(),
            true,
            "metric ridge must be finite and nonnegative",
        );
    }
    assert!(build(&plan, &population, 1e-4, 0.0).is_none());
}

#[test]
fn an_occasion_field_refuses_a_model_without_an_occasion_block_by_name_and_takes_a_period_block() {
    let policy = policy();
    let kind = OccasionExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms;
    let build = |plan: &ExecutableModelPlan, population: &SegmentedPopulation, step, ridge| {
        OccasionMetricField::new(plan, population, &policy, kind, step, ridge).err()
    };
    assert_refused(
        build(&group_plan(), &group_population(), 1e-4, 1e-6).unwrap(),
        true,
        "OccasionMetricField needs an occasion-level random-effect block",
    );
    // A period-level block is one more covariance tier of the report (issue #330).
    assert!(build(&occasion_period_plan(), &period_population(), 1e-4, 1e-6).is_none());
    let (plan, population) = (occasion_plan(), occasion_population());
    for step in [0.0, -1.0, f64::NAN] {
        assert_refused(
            build(&plan, &population, step, 1e-6).unwrap(),
            true,
            "metric finite-difference step must be finite and positive",
        );
    }
    for ridge in [-1.0, f64::NAN] {
        assert_refused(
            build(&plan, &population, 1e-4, ridge).unwrap(),
            true,
            "metric ridge must be finite and nonnegative",
        );
    }
    assert!(build(&plan, &population, 1e-4, 0.0).is_none());
}
