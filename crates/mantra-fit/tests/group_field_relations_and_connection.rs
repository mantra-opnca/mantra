//! The group, group-occasion and group-chain metric fields on a model with a theta relation
//! (issue #98), and their metric jets and Levi-Civita connections.
//!
//! `V2 = F * V` is declared as a `factor` relation: `V2` owns no coordinate, so each field lists it
//! after every coordinate's descriptor as `derived` through the relation, and its natural value
//! and Jacobian row are the chain rule through `log V2 = log F + log V`, written out here. The
//! jet is checked against central differences of the field's own `metric_at`, and the
//! connection against the Christoffel formula evaluated here from that jet with an independent
//! inverse.

#[path = "support/group_chain.rs"]
mod chain;
#[path = "support/group_hub_recovery.rs"]
mod hub;
#[path = "support/group_occasion_recovery_fixture.rs"]
mod occasion;

use mantra_fit::geometric_uncertainty::{ParameterDerivation, ParameterPoint};
use mantra_fit::geometric_uncertainty_group::{GroupExperimentalMetricKind, GroupMetricField};
use mantra_fit::geometric_uncertainty_group_chain::{
    GroupChainExperimentalMetricKind, GroupChainMetricField,
};
use mantra_fit::geometric_uncertainty_group_occasion::{
    GroupOccasionExperimentalMetricKind, GroupOccasionMetricField,
};
use mantra_manifolds::{LeviCivitaConnection, MetricJet};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_reference::likelihood::reference_matrix_inverse;
use mantra_types::{math, MantraError};
use serde_json::json;

/// `plan` with a second volume `V2 = F V` (`F = 2`) declared as a `factor` relation. Nothing reads
/// `V2`: the fields' descriptors and points do not depend on the metric, and a relation's members
/// share their unit, which only `V` has here.
fn related(plan: &ExecutableModelPlan) -> ExecutableModelPlan {
    let mut value = serde_json::to_value(&plan.model).unwrap();
    let v = value["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == "V")
        .unwrap()
        .clone();
    let parameters = value["parameters"].as_array_mut().unwrap();
    let mut v2 = v.clone();
    v2["id"] = json!("V2");
    v2["value"] = json!(2.0 * v["value"].as_f64().unwrap());
    parameters.push(v2);
    parameters.push(json!({
        "id": "F", "value": 2.0, "unit": {"symbol": "1"}, "domain": "positive",
        "role": "structural"
    }));
    value["parameter_relations"] = json!([{
        "id": "VOLUME", "kind": "factor", "dependent": ["V2"], "source": ["V"], "auxiliary": "F"
    }]);
    serde_json::from_value::<mantra_model::ScientificModel>(value)
        .unwrap()
        .compile()
        .unwrap()
}

/// One descriptor, reduced to what the relation decides.
struct Descriptor {
    parameter: String,
    chart: String,
    lower: Option<f64>,
    meaningful: bool,
    derivation: Option<ParameterDerivation>,
}

type PointAt<'a> = Box<dyn Fn(&[f64]) -> mantra_types::Result<ParameterPoint> + 'a>;
type MetricAt<'a> = Box<dyn Fn(&[f64]) -> Vec<Vec<f64>> + 'a>;

/// What a field reports, whichever structure it belongs to.
struct Field<'a> {
    label: &'static str,
    coordinates: Vec<f64>,
    names: Vec<String>,
    descriptors: Vec<Descriptor>,
    point_at: PointAt<'a>,
    metric_at: MetricAt<'a>,
    jet: Box<dyn Fn(f64) -> MetricJet + 'a>,
    connection: Box<dyn Fn(f64) -> LeviCivitaConnection + 'a>,
}

macro_rules! field_of {
    ($label:expr, $field:expr) => {{
        let field = std::rc::Rc::new($field);
        let (a, b, c, d) = (field.clone(), field.clone(), field.clone(), field.clone());
        Field {
            label: $label,
            coordinates: field.coordinates().unwrap(),
            names: field.parameter_names(),
            descriptors: field
                .natural_parameter_descriptors()
                .unwrap()
                .into_iter()
                .map(|d| Descriptor {
                    parameter: d.parameter,
                    chart: d.chart,
                    lower: d.lower_bound,
                    meaningful: d.percent_rse_meaningful,
                    derivation: d.derivation,
                })
                .collect(),
            point_at: Box::new(move |x| a.parameter_point_at(x)),
            metric_at: Box::new(move |x| b.metric_at(x).unwrap().values().to_vec()),
            jet: Box::new(move |h| c.metric_jet(h).unwrap()),
            connection: Box::new(move |h| d.connection(h).unwrap()),
        }
    }};
}

fn assert_the_dependent_is_derived_by_the_chain_rule(field: &Field<'_>) {
    let label = field.label;
    let n = field.coordinates.len();
    assert_eq!(field.names.len(), n, "{label}");
    assert!(
        !field.names.iter().any(|name| name == "V2"),
        "{label}: the dependent owns no coordinate: {:?}",
        field.names
    );
    assert_eq!(field.descriptors.len(), n + 1, "{label}");
    for (descriptor, name) in field.descriptors.iter().zip(&field.names) {
        assert_eq!(&descriptor.parameter, name, "{label}");
    }
    let dependent = &field.descriptors[n];
    assert_eq!(dependent.parameter, "V2", "{label}");
    assert_eq!(dependent.chart, "log_positive", "{label}");
    assert_eq!(dependent.lower, Some(0.0), "{label}");
    assert!(dependent.meaningful, "{label}");
    match &dependent.derivation {
        Some(ParameterDerivation::Derived {
            relation,
            source_parameter,
            auxiliary_parameter,
            ..
        }) => {
            assert_eq!(relation, "VOLUME", "{label}");
            assert_eq!(source_parameter, "V", "{label}");
            assert_eq!(auxiliary_parameter, "F", "{label}");
        }
        other => panic!("{label}: V2 is not derived: {other:?}"),
    }
    let source = field.names.iter().position(|n| n == "V").unwrap();
    let f = field.names.iter().position(|n| n == "F").unwrap();
    // Away from the stored point, so the dependent is recomputed from the coordinates.
    let mut coordinates = field.coordinates.clone();
    coordinates[source] += 0.1;
    coordinates[f] -= 0.2;
    let point = (field.point_at)(&coordinates).unwrap();
    assert_eq!(point.natural_values.len(), n + 1, "{label}");
    let (v_value, f_value) = (math::exp(coordinates[source]), math::exp(coordinates[f]));
    assert!(
        (point.natural_values[source] - v_value).abs() <= 1e-12 * v_value,
        "{label}"
    );
    let v = point.natural_values[n];
    assert!(
        (v - f_value * v_value).abs() <= 1e-12 * v,
        "{label}: V2 = {v}, F V = {}",
        f_value * v_value
    );
    // d V2 / d log V = d V2 / d log F = V2; no other coordinate moves it.
    let row = &point.natural_jacobian[n];
    assert_eq!(row.len(), n, "{label}");
    for (j, entry) in row.iter().enumerate() {
        let expected = if j == source || j == f { v } else { 0.0 };
        assert!(
            (entry - expected).abs() <= 1e-12 * v,
            "{label}: dV2/dx_{j} = {entry}, expected {expected}"
        );
    }
}

fn assert_the_connection_is_the_jet_s_christoffel_symbols(field: &Field<'_>) {
    let label = field.label;
    let step = 1e-4;
    let jet = (field.jet)(step);
    let n = field.coordinates.len();
    let metric = (field.metric_at)(&field.coordinates);
    assert_eq!(
        jet.metric.values(),
        metric.as_slice(),
        "{label}: the base metric"
    );
    assert_eq!(jet.derivatives.len(), n, "{label}");
    for a in 0..n {
        let at = |offset: f64| {
            let mut x = field.coordinates.clone();
            x[a] += offset;
            (field.metric_at)(&x)
        };
        // The jet's step is relative to the coordinate's own size.
        let h = jet.coordinate_step * field.coordinates[a].abs().max(1.0);
        let (up, down) = (at(h), at(-h));
        for i in 0..n {
            for j in 0..n {
                let difference = (up[i][j] - down[i][j]) / (2.0 * h);
                let got = jet.derivatives[a][i][j];
                assert!(
                    (got - difference).abs() <= 1e-6 * difference.abs().max(1.0),
                    "{label}: d_{a} G_{i}{j}: jet {got}, differenced {difference}"
                );
            }
        }
    }
    let inverse = reference_matrix_inverse(&metric).unwrap();
    let connection = (field.connection)(step);
    let d = &jet.derivatives;
    let mut largest: f64 = 0.0;
    #[allow(clippy::needless_range_loop)]
    for k in 0..n {
        for i in 0..n {
            for j in 0..n {
                let expected: f64 = (0..n)
                    .map(|l| inverse[k][l] * 0.5 * (d[i][j][l] + d[j][i][l] - d[l][i][j]))
                    .sum();
                let got = connection.coefficients[k][i][j];
                largest = largest.max(expected.abs());
                assert!(
                    (got - expected).abs() <= 1e-8 * expected.abs().max(1.0),
                    "{label}: Gamma^{k}_{i}{j} = {got}, expected {expected}"
                );
                // Symmetric up to the rounding of the metric's own (assembled, not mirrored)
                // off-diagonal cells.
                let mirror = connection.coefficients[k][j][i];
                assert!(
                    (got - mirror).abs() <= 1e-9 * got.abs().max(1.0),
                    "{label}: Gamma^{k}_{i}{j} = {got} but Gamma^{k}_{j}{i} = {mirror}"
                );
            }
        }
    }
    assert!(largest > 0.0, "{label}: a curved metric has a connection");
}

fn kind_group() -> GroupExperimentalMetricKind {
    GroupExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms
}

#[test]
fn a_group_field_reports_a_derived_dependent_and_its_connection() {
    let base = hub::individual_group_plan(5.0, 20.0, 0.3, 0.04, 0.09);
    let plan = related(&base);
    let population = hub::individual_cohort(1, 3, 2);
    let policy = RuntimePolicy::default();
    let make = |plan| {
        GroupMetricField::new(plan, &population, &policy, kind_group(), 1e-4, 1e-4, 1e-6).unwrap()
    };
    assert_the_dependent_is_derived_by_the_chain_rule(&field_of!("group", make(&plan)));
    assert_the_connection_is_the_jet_s_christoffel_symbols(&field_of!("group", make(&base)));
    let field = make(&base);
    let x = field.coordinates().unwrap();
    assert_eq!(
        field.laplace_nll_at(&x).unwrap(),
        field.laplace_evaluation_at(&x).unwrap().objective
    );
    let error = field.apply_coordinates(&x[..x.len() - 1]).err().unwrap();
    assert!(
        matches!(&error, MantraError::Validation(m) if m.contains("coordinate dimension mismatch")),
        "{error:?}"
    );
}

#[test]
fn a_group_occasion_field_reports_a_derived_dependent_and_its_connection() {
    let base = occasion::group_occasion_model(5.0, 20.0, 0.3, 0.04, 0.03, 0.09);
    let plan = related(&base);
    let population = occasion::generate_population(1, 3, 2);
    let policy = RuntimePolicy::default();
    let make = |plan| {
        GroupOccasionMetricField::new(
            plan,
            &population,
            &policy,
            GroupOccasionExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
            1e-4,
            1e-4,
            1e-6,
        )
        .unwrap()
    };
    assert_the_dependent_is_derived_by_the_chain_rule(&field_of!("group occasion", make(&plan)));
    assert_the_connection_is_the_jet_s_christoffel_symbols(&field_of!(
        "group occasion",
        make(&base)
    ));
    let field = make(&base);
    let x = field.coordinates().unwrap();
    assert_eq!(
        field.laplace_nll_at(&x).unwrap(),
        field.laplace_evaluation_at(&x).unwrap().objective
    );
    let mut long = x.clone();
    long.push(0.0);
    let error = field.apply_coordinates(&long).err().unwrap();
    assert!(
        matches!(&error, MantraError::Validation(m) if m.contains("coordinate dimension mismatch")),
        "{error:?}"
    );
}

#[test]
fn a_group_chain_field_reports_a_derived_dependent_and_its_connection() {
    let base = chain::group_chain_model(
        chain::TRUE_CL,
        chain::TRUE_V,
        chain::TRUE_SIGMA_ADD,
        chain::TRUE_OMEGA_VAR,
        chain::TRUE_SIGMA_SITE_VAR,
        Some(chain::TRUE_SIGMA_STUDY_VAR),
    )
    .compile()
    .unwrap();
    let plan = related(&base);
    let population = chain::generate_population(1);
    let policy = RuntimePolicy::default();
    let make = |plan| {
        GroupChainMetricField::new(
            plan,
            &population,
            &policy,
            GroupChainExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
            1e-4,
            1e-4,
            1e-6,
        )
        .unwrap()
    };
    assert_the_dependent_is_derived_by_the_chain_rule(&field_of!("group chain", make(&plan)));
    assert_the_connection_is_the_jet_s_christoffel_symbols(&field_of!("group chain", make(&base)));
    let field = make(&base);
    let x = field.coordinates().unwrap();
    assert_eq!(
        field.laplace_nll_at(&x).unwrap(),
        field.laplace_evaluation_at(&x).unwrap().objective
    );
}
