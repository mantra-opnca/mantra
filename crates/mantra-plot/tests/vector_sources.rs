//! The reports that hold vectors, read as vector layers (issue #363): a real scrambled-Sobol'
//! exploration's retained differentials (`validation/vectors/fixtures/activity.bundle`), drawn
//! under the declared Euclidean reading or raised on the slice by a named, frozen information,
//! every point keeping its status; and a real geometry report's geodesic initial tangents (kept
//! when the path from them fails), its natural-scale tangents as an approximation with its own
//! unavailable state, its weak-direction steps as displacements and its eigendirections as
//! headless axes, a tied pair not qualified.

use mantra_explore::{ExplorationReport, PointRecord};
use mantra_geometry::GeometryReport;
use mantra_model::CoordinateTarget;
use mantra_plot::vector_sources::{
    eigenaxes, exploration_gradients, geodesic_tangents, radial_directions,
    weak_direction_displacements, DifferentialDisplay, TangentScale,
};
use mantra_plot::vectors::{vectors, VectorLayerSource, VectorRequest, VectorState};
use mantra_plot::*;
use serde_json::{json, Value};
use std::path::Path;

fn root() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn activity() -> (Value, Vec<Value>) {
    let bundle = root().join("validation/vectors/fixtures/activity.bundle");
    let report =
        serde_json::from_slice(&std::fs::read(bundle.join("report.json")).unwrap()).unwrap();
    let points = std::fs::read_to_string(bundle.join("points.ndjson"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .filter(|v| v.get("stream_header").is_none())
        .collect();
    (report, points)
}

fn typed(report: Value, points: &[Value]) -> (ExplorationReport, Vec<PointRecord>) {
    (
        serde_json::from_value(report).unwrap(),
        points
            .iter()
            .map(|p| serde_json::from_value(p.clone()).unwrap())
            .collect(),
    )
}

fn geometry_json() -> Value {
    serde_json::from_slice(
        &std::fs::read(
            root().join("validation/curvature_geometry/reports/oral_curvature_report.json"),
        )
        .unwrap(),
    )
    .unwrap()
}

fn geometry(value: Value) -> GeometryReport {
    serde_json::from_value(value).unwrap()
}

fn pair(a: &str, b: &str) -> [CoordinateTarget; 2] {
    [a, b].map(|target| target.parse().unwrap())
}

fn fixed() -> VectorRequest {
    VectorRequest::new(VectorLength::FixedLength { length_px: 20.0 })
}

#[test]
fn a_real_sobol_exploration_s_differentials_are_covectors_with_every_point_kept() {
    let (raw, mut points) = activity();
    // Four points take the states a real run can leave them in.
    points[1]["status"] = json!("evaluation_failed");
    points[1]["value"] = Value::Null;
    points[1]["failure"] = json!("a mode search failed");
    points[1].as_object_mut().unwrap().remove("axis_gradient");
    points[2].as_object_mut().unwrap().remove("axis_gradient");
    points[2]["gradient_failure"] = json!("the adjoint solve failed");
    points[3]["status"] = json!("profile_not_converged");
    points[4]["unconverged_blocks"] = json!(["subject 7"]);
    points[5].as_object_mut().unwrap().remove("axis_gradient");
    let (report, rows) = typed(raw.clone(), &points);
    let axes = pair("CL", "V");
    let source = exploration_gradients(
        &report,
        &rows,
        Some(&axes),
        &DifferentialDisplay::IdentityChartEuclidean,
    )
    .unwrap();
    let declared = source.declaration();
    assert_eq!(declared.kind, VectorKind::Covector);
    assert_eq!(
        declared.representation,
        Representation::IdentityChartEuclidean
    );
    assert_eq!(declared.restriction, Restriction::Restricted);
    assert_eq!(declared.quantity, "d(laplace_continuous_observed_nll)");
    assert_eq!(
        declared.objective.as_deref(),
        Some("laplace_continuous_observed_nll")
    );
    assert_eq!(declared.chart, "log_positive");
    assert!(declared.sampled_field && declared.metric.is_none());
    assert_eq!(source.rows.len(), 32);
    // The components are the report's own, on the plotted axes.
    let gradient = points[0]["axis_gradient"].as_array().unwrap();
    assert_eq!(
        source.rows[0].components,
        Some([gradient[0].as_f64().unwrap(), gradient[1].as_f64().unwrap()])
    );
    assert_eq!(
        source.rows[0].base,
        [
            points[0]["axis_values"][0].as_f64().unwrap(),
            points[0]["axis_values"][1].as_f64().unwrap()
        ]
    );
    assert_eq!(source.rows[0].id, "00");
    assert_eq!(source.rows[0].magnitude, points[0]["value"].as_f64());
    assert_eq!(
        source.rows[1].state,
        VectorState::FailedDerivative("the point's evaluation failed: a mode search failed".into())
    );
    assert_eq!(
        source.rows[2].state,
        VectorState::FailedDerivative("the adjoint solve failed".into())
    );
    assert!(
        matches!(&source.rows[3].state, VectorState::Unqualified(r) if r.contains("did not converge"))
    );
    assert!(source.rows[3].components.is_some());
    assert!(
        matches!(&source.rows[4].state, VectorState::Unqualified(r) if r.contains("subject 7"))
    );
    assert_eq!(source.rows[5].state, VectorState::Missing);
    // The figure: 27 arrows of 32 supplied, the others in their own layers, the reading declared.
    let request = VectorRequest {
        name: Some(source.name.clone()),
        ..VectorRequest::new(VectorLength::DirectionOnly { length_px: 20.0 })
    };
    let figure = vectors(&source.title, &source, &request).unwrap();
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    assert_eq!(figure.title, "Differentials over log_CL and log_V");
    assert_eq!(figure.table("vectors").unwrap().rows(), 32);
    assert_eq!(figure.table("arrows").unwrap().rows(), 27);
    assert_eq!(
        figure.notes[0],
        "differential: 32 vectors supplied, 27 valid, 27 drawn; 1 missing; 2 failed derivative; 2 unqualified"
    );
    for expected in [
        "held_at_anchor nuisance coordinates; ",
        "exact implicit-adjoint chart gradient of the observed LaplaceContinuous objective",
        "design scrambled_sobol:2^4x2_seed20260930",
        "each row is at its own values of the scanned coordinates not plotted (log_Ka)",
        "not a gradient, and not invariant under a change of chart",
    ] {
        assert!(
            figure.notes.iter().any(|n| n.contains(expected)),
            "{expected} in {:?}",
            figure.notes
        );
    }
    // Three scanned axes and none named, a coordinate that is not one, one named twice.
    let refused = |axes: Option<&[CoordinateTarget; 2]>| {
        exploration_gradients(
            &report,
            &rows,
            axes,
            &DifferentialDisplay::IdentityChartEuclidean,
        )
        .unwrap_err()
    };
    assert_eq!(
        refused(None),
        "the exploration has 3 coordinates (CL, V, Ka): name the two to plot"
    );
    assert_eq!(
        refused(Some(&pair("CL", "Q"))),
        "the exploration has no coordinate for Q (it has CL, V, Ka)"
    );
    assert_eq!(
        refused(Some(&pair("CL", "CL"))),
        "CL is named for both axes"
    );
    // A name MANTRA built is not how a coordinate is named (issue #507).
    assert_eq!(
        refused(Some(&pair("CL", "log_V"))),
        "the exploration has no coordinate for log_V (it has CL, V, Ka)"
    );
    // A report with no retained differentials, and rows that contradict the axes.
    let mut bare = raw.clone();
    bare["summaries"] = json!([]);
    let (bare, _) = typed(bare, &[]);
    assert_eq!(
        exploration_gradients(&bare, &rows, Some(&axes), &DifferentialDisplay::IdentityChartEuclidean)
            .unwrap_err(),
        "the exploration retained no differentials: they are kept by its `gradient_activity` or `grid_differential` summary"
    );
    let mut short = points.clone();
    short[0]["axis_gradient"] = json!([1.0]);
    let (_, short_rows) = typed(raw.clone(), &short);
    assert_eq!(
        exploration_gradients(
            &report,
            &short_rows,
            Some(&axes),
            &DifferentialDisplay::IdentityChartEuclidean
        )
        .unwrap_err(),
        "point 0 has a gradient of 1 components for 3 axes"
    );
    let mut short = points.clone();
    short[0]["axis_values"] = json!([1.0]);
    let (_, short_rows) = typed(raw, &short);
    assert_eq!(
        exploration_gradients(
            &report,
            &short_rows,
            Some(&axes),
            &DifferentialDisplay::IdentityChartEuclidean
        )
        .unwrap_err(),
        "point 0 has 1 axis values for 3 axes"
    );
}

#[test]
fn a_differential_is_raised_on_the_slice_by_a_named_frozen_information() {
    let (raw, points) = activity();
    let (report, rows) = typed(raw.clone(), &points);
    let metric = geometry(geometry_json());
    let axes = pair("CL", "V");
    let raise = |sense| DifferentialDisplay::RaisedOnSlice {
        information: &metric.information,
        digest: Some("sha256:cd".into()),
        point: "the geometry report's evaluation point".into(),
        sense,
    };
    let source =
        exploration_gradients(&report, &rows, Some(&axes), &raise(Sense::Descent)).unwrap();
    let declared = source.declaration();
    assert_eq!(declared.kind, VectorKind::RaisedDirection);
    assert_eq!(declared.sense, Sense::Descent);
    assert_eq!(declared.restriction, Restriction::RestrictedThenRaised);
    assert_eq!(declared.representation, Representation::Tangent);
    // The operator by its own name, frozen: never "natural gradient".
    assert_eq!(
        declared.quantity,
        "metric gradient of the laplace_continuous_observed_nll under individual_expected_fim_at_eta_zero frozen at the geometry report's evaluation point (descent)"
    );
    let named = declared.metric.unwrap();
    assert_eq!(named.kind, "individual_expected_fim_at_eta_zero");
    assert_eq!(named.chart, "log-positive");
    assert_eq!(
        named.base,
        MetricBase::FrozenAt {
            point: "the geometry report's evaluation point".into()
        }
    );
    assert_eq!(named.regularization.as_deref(), Some("none"));
    assert_eq!(named.digest.as_deref(), Some("sha256:cd"));
    assert!(named.expectation.is_some() && named.random_effect_treatment.is_some());
    // Each row solves the 2 x 2 block: G_s v = -b on (log_CL, log_V).
    let g = &metric.information.values;
    let block = [[g[0][0], g[0][1]], [g[1][0], g[1][1]]];
    for (row, point) in source.rows.iter().zip(&points) {
        let b = point["axis_gradient"].as_array().unwrap();
        let (b0, b1) = (b[0].as_f64().unwrap(), b[1].as_f64().unwrap());
        let v = row.components.unwrap();
        let residual = [
            block[0][0] * v[0] + block[0][1] * v[1] + b0,
            block[1][0] * v[0] + block[1][1] * v[1] + b1,
        ];
        let size = b0.abs().max(b1.abs()).max(1.0);
        assert!(
            residual.iter().all(|r| r.abs() < 1e-9 * size),
            "{residual:?}"
        );
        // The norm is the slice metric's: v' G_s v = -b' v.
        let norm = row.full_norm.unwrap();
        assert!((norm * norm + b0 * v[0] + b1 * v[1]).abs() < 1e-9 * size * size);
    }
    let ascent = exploration_gradients(&report, &rows, Some(&axes), &raise(Sense::Ascent)).unwrap();
    let (down, up) = (
        source.rows[0].components.unwrap(),
        ascent.rows[0].components.unwrap(),
    );
    assert_eq!([-down[0], -down[1]], up);
    assert_eq!(
        ascent.title,
        "Metric ascent directions over log_CL and log_V"
    );
    assert_eq!(ascent.name, "ascent direction");
    let figure = vectors(
        &source.title,
        &source,
        &VectorRequest::new(VectorLength::DirectionOnly { length_px: 20.0 }),
    )
    .unwrap();
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    assert!(figure.notes.iter().any(|n| n.contains(
        "a metric gradient under that frozen operator, not the metric at each row's own point"
    )));
    // A metric that does not factor fails each row by name and ridges nothing.
    let mut broken = geometry_json();
    broken["information"]["values"][0][0] = json!(-1.0);
    let broken = geometry(broken);
    let failed = exploration_gradients(
        &report,
        &rows,
        Some(&axes),
        &DifferentialDisplay::RaisedOnSlice {
            information: &broken.information,
            digest: None,
            point: "p".into(),
            sense: Sense::Descent,
        },
    )
    .unwrap();
    assert!(failed.rows.iter().all(|r| {
        r.components.is_none()
            && matches!(&r.state, VectorState::FailedMetric(m) if m.contains("not numerically positive definite"))
    }));
    // A profiled complement, and a metric over other coordinates, are refused.
    let mut profiled = raw;
    profiled["nuisance_treatment"] = json!("profiled");
    let (profiled, _) = typed(profiled, &[]);
    assert!(
        exploration_gradients(&profiled, &rows, Some(&axes), &raise(Sense::Descent))
            .unwrap_err()
            .starts_with(
                "a profiled complement's slice has its own differential and pullback metric"
            )
    );
    let mut other = geometry_json();
    other["information"]["parameters"][1] = json!("log_Q");
    let other = geometry(other);
    assert_eq!(
        exploration_gradients(
            &report,
            &rows,
            Some(&axes),
            &DifferentialDisplay::RaisedOnSlice {
                information: &other.information,
                digest: None,
                point: "p".into(),
                sense: Sense::Descent,
            },
        )
        .unwrap_err(),
        "the information matrix has no coordinate `log_V` (it is over log_CL, log_Q, log_Ka)"
    );
}

#[test]
fn a_geodesic_initial_tangent_is_drawn_even_where_its_path_failed() {
    let mut raw = geometry_json();
    // The first branch's path fails after its tangent was formed.
    let branch = &mut raw["geodesic_probes"]["probes"][0]["branches"][0];
    branch["status"] = json!("failed");
    branch["termination"] = json!({
        "reason": "metric_failure", "time": 0.0, "coordinates": null,
        "message": "the metric lost positive definiteness"
    });
    let tangent: Vec<f64> = branch["initial_tangent"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let base: Vec<f64> = branch["initial_coordinates"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let report = geometry(raw);
    let axes = pair("V", "Ka");
    let source = geodesic_tangents(&report, Some(&axes), TangentScale::Chart).unwrap();
    let declared = source.declaration();
    assert_eq!(declared.kind, VectorKind::PointTangent);
    assert_eq!(declared.sense, Sense::Signed);
    assert_eq!(declared.restriction, Restriction::ProjectedAmbient);
    assert_eq!(declared.omitted_axes, ["log_CL"]);
    assert_eq!(declared.objective.as_deref(), Some("LaplaceContinuous"));
    assert!(declared.approximate.is_none());
    let metric = declared.metric.unwrap();
    assert_eq!(metric.kind, "individual_expected_fim_at_eta_zero");
    assert_eq!(metric.base, MetricBase::PerPoint);
    assert_eq!(metric.regularization.as_deref(), Some("none"));
    assert_eq!(source.rows.len(), 4);
    let first = &source.rows[0];
    assert_eq!(first.id, "direction 2-");
    assert_eq!(first.state, VectorState::Valid);
    assert_eq!(first.base, [base[1], base[2]]);
    assert_eq!(first.components, Some([tangent[1], tangent[2]]));
    assert_eq!(first.omitted, [tangent[0]]);
    assert_eq!(first.full_norm, Some(1.0));
    assert!(
        source.notes[0].ends_with("3 of 4 branches' paths completed")
            || source.notes[0].contains("branches' paths completed")
    );
    assert_eq!(
        source.notes[1],
        "`direction 2-`: the path integrated from this tangent ended as `metric_failure` (the metric lost positive definiteness); the tangent at the point is the report's own and is drawn"
    );
    let figure = vectors(&source.title, &source, &fixed()).unwrap();
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    assert_eq!(figure.table("arrows").unwrap().rows(), 4);
    assert_eq!(figure.x.label(), "log_V (log-positive)");
    // The whole chart plotted is `full_chart`; a report without probes is refused.
    let mut two = geometry_json();
    two["evaluation_coordinates"].as_array_mut().unwrap().pop();
    for probe in two["geodesic_probes"]["probes"].as_array_mut().unwrap() {
        for branch in probe["branches"].as_array_mut().unwrap() {
            branch["initial_tangent"].as_array_mut().unwrap().pop();
            branch["initial_coordinates"].as_array_mut().unwrap().pop();
        }
    }
    let whole = geodesic_tangents(&geometry(two), None, TangentScale::Chart).unwrap();
    assert_eq!(whole.declaration().restriction, Restriction::FullChart);
    let mut none = geometry_json();
    none.as_object_mut().unwrap().remove("geodesic_probes");
    assert!(
        geodesic_tangents(&geometry(none), Some(&axes), TangentScale::Chart)
            .unwrap_err()
            .starts_with("the geometry report holds no geodesic probes")
    );
    let mut ragged = geometry_json();
    ragged["geodesic_probes"]["probes"][0]["branches"][0]["initial_coordinates"] = json!([1.0]);
    assert_eq!(
        geodesic_tangents(&geometry(ragged), Some(&axes), TangentScale::Chart).unwrap_err(),
        "the branch `direction 2-` has a base point of 1 coordinates for 3"
    );
}

#[test]
fn a_natural_scale_tangent_is_an_approximation_with_its_own_unavailable_state() {
    // A report written before the base point was recorded has nowhere to draw it.
    let mut old = geometry_json();
    for probe in old["geodesic_probes"]["probes"].as_array_mut().unwrap() {
        for branch in probe["branches"].as_array_mut().unwrap() {
            branch
                .as_object_mut()
                .unwrap()
                .remove("initial_natural_values");
        }
    }
    let old = geometry(old);
    assert!(
        geodesic_tangents(&old, None, TangentScale::NaturalApproximate)
            .unwrap_err()
            .starts_with("the geometry report records no natural-scale base point")
    );
    let mut raw = geometry_json();
    for probe in raw["geodesic_probes"]["probes"].as_array_mut().unwrap() {
        for branch in probe["branches"].as_array_mut().unwrap() {
            branch["initial_natural_values"] = json!([
                {"parameter": "CL", "value": 4.0},
                {"parameter": "V", "value": 20.0},
                {"parameter": "Ka", "value": 1.2}
            ]);
        }
    }
    // One tangent's computation failed, another is empty with no reason (an older writer).
    let branches = raw["geodesic_probes"]["probes"][0]["branches"]
        .as_array_mut()
        .unwrap();
    branches[0]["natural_scale_tangent"] = json!([]);
    branches[0]["natural_scale_tangent_failure"] =
        json!("the chart map failed at the shifted point");
    branches[1]["natural_scale_tangent"] = json!([]);
    let report = geometry(raw.clone());
    let axes = pair("CL", "V");
    let source = geodesic_tangents(&report, Some(&axes), TangentScale::NaturalApproximate).unwrap();
    let declared = source.declaration();
    assert_eq!(declared.chart, "natural");
    assert!(declared
        .approximate
        .unwrap()
        .contains("central difference of the chart map, eps = 1e-6"));
    assert_eq!(declared.axes, ["CL", "V"]);
    assert_eq!(source.name, "natural tangent (approx.)");
    assert_eq!(
        source.rows[0].state,
        VectorState::FailedDerivative("the chart map failed at the shifted point".into())
    );
    assert_eq!(source.rows[1].state, VectorState::Missing);
    // Unavailable is not zero: neither row has components.
    assert!(source.rows[0].components.is_none() && source.rows[1].components.is_none());
    let third = &source.rows[2];
    assert_eq!(third.base, [4.0, 20.0]);
    let stored = &raw["geodesic_probes"]["probes"][1]["branches"][0]["natural_scale_tangent"];
    assert_eq!(
        third.components,
        Some([
            stored[0]["value"].as_f64().unwrap(),
            stored[1]["value"].as_f64().unwrap()
        ])
    );
    // The chart tangent's unit norm is not claimed of its image.
    assert_eq!(third.full_norm, None);
    let figure = vectors(&source.title, &source, &fixed()).unwrap();
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    assert_eq!(figure.table("arrows").unwrap().rows(), 2);
    assert!(figure.table("failed_derivative").is_some() && figure.table("missing").is_some());
    assert_eq!(figure.x.label(), "CL");
    assert!(figure.layers[0]
        .vector
        .as_ref()
        .unwrap()
        .approximate
        .is_some());
}

#[test]
fn a_weak_direction_step_is_a_displacement_and_never_a_tangent() {
    let mut raw = geometry_json();
    raw["weak_direction_probes"][0]["branches"][0]["error"] = json!("the evaluation failed");
    raw["weak_direction_probes"][0]["branches"][0]["objective_change"] = Value::Null;
    let delta: Vec<f64> = raw["weak_direction_probes"][0]["branches"][0]["chart_delta"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let report = geometry(raw);
    let axes = pair("V", "Ka");
    let source = weak_direction_displacements(&report, Some(&axes)).unwrap();
    let declared = source.declaration();
    assert_eq!(declared.kind, VectorKind::Displacement);
    assert_eq!(declared.omitted_axes, ["log_CL"]);
    // Two scalings of two directions, two signs each: every id its own.
    assert_eq!(source.rows.len(), 8);
    let first = &source.rows[0];
    assert_eq!(first.id, "direction 2 fixed_chart_radius-");
    assert_eq!(first.components, Some([delta[1], delta[2]]));
    assert_eq!(first.magnitude, None);
    assert!(
        source.notes[1].contains("the evaluation at the step's end failed (the evaluation failed)")
    );
    let figure = vectors(&source.title, &source, &fixed()).unwrap();
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    // Drawn from the report's point to the point plus the step, whatever length was asked.
    let arrows = figure.table("arrows").unwrap();
    let ids = arrows.column("id").unwrap();
    let row = (0..arrows.rows())
        .find(|&r| ids.values.text_at(r) == Some("direction 2 fixed_chart_radius-"))
        .unwrap();
    let at = |name: &str| arrows.column(name).unwrap().values.number_at(row).unwrap();
    assert_eq!(at("xend"), at("x") + delta[1]);
    assert_eq!(at("yend"), at("y") + delta[2]);
    let display = &figure.layers[0].vector.as_ref().unwrap().display;
    assert_eq!(display.length, VectorLength::SignedRaw { scale: 1.0 });
    // A step's figure says nothing of how a tangent's length is read.
    assert!(!figure.notes.iter().any(|n| n.contains("fixed length")));
    let mut none = geometry_json();
    none["weak_direction_probes"] = json!([]);
    assert_eq!(
        weak_direction_displacements(&geometry(none), Some(&axes)).unwrap_err(),
        "the geometry report holds no weak-direction probes"
    );
    let mut ragged = geometry_json();
    ragged["weak_direction_probes"][0]["branches"][0]["chart_delta"] = json!([1.0]);
    assert_eq!(
        weak_direction_displacements(&geometry(ragged), Some(&axes)).unwrap_err(),
        "the step `direction 2 fixed_chart_radius-` has 1 components for 3 coordinates"
    );
}

#[test]
fn eigendirections_are_headless_axes_and_a_tied_pair_is_not_qualified() {
    let report = geometry(geometry_json());
    let axes = pair("CL", "V");
    let source = eigenaxes(&report, Some(&axes)).unwrap();
    let declared = source.declaration();
    assert_eq!(declared.kind, VectorKind::Eigenaxis);
    assert_eq!(declared.sense, Sense::Unsigned);
    assert_eq!(source.rows.len(), 3);
    assert!(source.rows.iter().all(|r| r.state == VectorState::Valid));
    // Each row is its direction's loadings on the plotted coordinates, of unit length overall.
    let first = &report.spectrum.directions[0];
    let loading = |name: &str| {
        first
            .loadings
            .iter()
            .find(|l| l.parameter == name)
            .unwrap()
            .loading
    };
    assert_eq!(
        source.rows[0].components,
        Some([loading("log_CL"), loading("log_V")])
    );
    assert_eq!(source.rows[0].omitted, [loading("log_Ka")]);
    assert!((source.rows[0].full_norm.unwrap() - 1.0).abs() < 1e-9);
    assert_eq!(source.rows[0].magnitude, Some(first.eigenvalue));
    let figure = vectors(&source.title, &source, &fixed()).unwrap();
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    let display = &figure.layers[0].vector.as_ref().unwrap().display;
    assert_eq!(display.head, VectorHead::Headless);
    assert!(figure
        .notes
        .iter()
        .any(|n| n.starts_with("tie rule: two eigenvalues within max(")));
    // Two eigenvalues within the report's tolerance: neither axis is singled out.
    let mut raw = geometry_json();
    let second = raw["spectrum"]["directions"][1]["eigenvalue"].clone();
    raw["spectrum"]["directions"][0]["eigenvalue"] = second.clone();
    raw["spectrum"]["eigenvalues"][0] = second;
    let tied = eigenaxes(&geometry(raw), Some(&axes)).unwrap();
    let states: Vec<bool> = tied
        .rows
        .iter()
        .map(|r| matches!(&r.state, VectorState::Unqualified(m) if m.contains("no single axis is determined")))
        .collect();
    assert_eq!(states, [true, true, false]);
    let figure = vectors(&tied.title, &tied, &fixed()).unwrap();
    assert_eq!(figure.table("arrows").unwrap().rows(), 1);
    assert_eq!(figure.table("unqualified").unwrap().rows(), 2);
    let mut missing = geometry_json();
    missing["spectrum"]["directions"][0]["loadings"]
        .as_array_mut()
        .unwrap()
        .pop();
    let refused = eigenaxes(&geometry(missing), Some(&axes)).unwrap_err();
    assert!(
        refused.starts_with("direction ") && refused.contains("has no loading on `log_Ka`"),
        "{refused}"
    );
}

#[test]
fn radial_audit_directions_are_tangents_at_the_anchor_in_the_audit_s_metric() {
    let (mut raw, _) = activity();
    raw["summaries"] = json!([{
        "kind": "fisher_radial_audit", "evaluand": "population_nll",
        "metric": "expected information, log chart, held block", "curve": "straight",
        "coordinates": ["log_CL", "log_V", "log_Ka"],
        "metric_matrix": [[4.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "held_block_matrix": null, "center_nll": 1.0, "center_failure": null,
        "directions": [
            {"label": "e1", "vector": [0.5, 0.0, 0.0], "entries": [],
             "first_failure_radius_plus": null, "first_failure_radius_minus": null},
            {"label": "mixed", "vector": [0.3, 0.6, 0.5], "entries": [],
             "first_failure_radius_plus": null, "first_failure_radius_minus": null}
        ],
        "geodesic_max_norm_drift": null
    }]);
    let (report, _) = typed(raw.clone(), &[]);
    let axes = pair("CL", "V");
    let source = radial_directions(&report, Some(&axes)).unwrap();
    let declared = source.declaration();
    assert_eq!(declared.kind, VectorKind::PointTangent);
    assert_eq!(declared.restriction, Restriction::ProjectedAmbient);
    assert_eq!(declared.omitted_axes, ["log_Ka"]);
    assert_eq!(
        declared.metric.unwrap().kind,
        "expected information, log chart, held block"
    );
    let anchor = [report.axes[0].anchor_value, report.axes[1].anchor_value];
    assert_eq!(source.rows[1].base, anchor);
    assert_eq!(source.rows[1].components, Some([0.3, 0.6]));
    assert_eq!(source.rows[1].omitted, [0.5]);
    assert_eq!(source.rows[1].full_norm, Some(1.0));
    let figure = vectors(&source.title, &source, &fixed()).unwrap();
    assert!(
        figure.problems(&[]).is_empty(),
        "{:?}",
        figure.problems(&[])
    );
    assert_eq!(
        figure.title,
        "Fisher-radial directions at the anchor over log_CL and log_V"
    );
    // Without an audit, with a ragged direction, with a coordinate that is no axis.
    let (bare, _) = activity();
    let (bare, _) = typed(bare, &[]);
    assert!(radial_directions(&bare, Some(&axes))
        .unwrap_err()
        .starts_with("the exploration holds no Fisher-radial audit"));
    let mut ragged = raw.clone();
    ragged["summaries"][0]["directions"][0]["vector"] = json!([1.0]);
    let (ragged, _) = typed(ragged, &[]);
    assert_eq!(
        radial_directions(&ragged, Some(&axes)).unwrap_err(),
        "the direction `e1` has 1 components for 3 coordinates"
    );
    let mut stray = raw;
    stray["summaries"][0]["coordinates"][1] = json!("log_Q");
    let (stray, _) = typed(stray, &[]);
    assert_eq!(
        radial_directions(&stray, Some(&pair("CL", "Q"))).unwrap_err(),
        "the Fisher-radial audit has no coordinate for Q (it has CL, log_Q, Ka)"
    );
}

fn grid() -> (ExplorationReport, Vec<PointRecord>) {
    let bundle = root().join("validation/vectors/fixtures/grid.bundle");
    let report =
        serde_json::from_slice(&std::fs::read(bundle.join("report.json")).unwrap()).unwrap();
    let points: Vec<Value> = std::fs::read_to_string(bundle.join("points.ndjson"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .filter(|v| v.get("stream_header").is_none())
        .collect();
    typed(report, &points)
}

fn table_column<'a>(figure: &'a Figure, table: &str, column: &str) -> &'a Column {
    figure
        .tables
        .iter()
        .find(|t| t.id == table)
        .and_then(|t| t.column(column))
        .unwrap_or_else(|| panic!("no column {table}.{column}"))
}

#[test]
fn a_tensor_grid_s_differentials_are_drawn_over_its_surface_each_at_its_point() {
    use mantra_plot::contour::{ContourRequest, SurfaceView};
    use mantra_plot::slices::{exploration_surface, overlay_differentials};
    let (report, points) = grid();
    assert_eq!(report.design, "tensor_grid:9_per_axis");
    let source = exploration_gradients(
        &report,
        &points,
        None,
        &DifferentialDisplay::IdentityChartEuclidean,
    )
    .unwrap();
    // Every point has its row, at its grid index, with the point table's own components.
    assert_eq!(source.rows.len(), 81);
    for (row, point) in source.rows.iter().zip(&points) {
        assert_eq!(row.id.parse::<usize>().unwrap(), point.point_id);
        assert_eq!(
            row.grid_index,
            Some([point.grid_index[0], point.grid_index[1]])
        );
        let g = point.axis_gradient.as_ref().unwrap();
        assert_eq!(row.components, Some([g[0], g[1]]));
    }
    let mut request = fixed();
    request.anchor = VectorAnchor::Middle;
    let a = &report.axes[0].values;
    let b = &report.axes[1].values;
    for view in [
        SurfaceView::Tiles,
        SurfaceView::Contours,
        SurfaceView::FilledContours,
    ] {
        let mut figure =
            exploration_surface(&report, &points, view, &ContourRequest::default()).unwrap();
        let notes = figure.notes.clone();
        overlay_differentials(&mut figure, &report, &points, &source, &request).unwrap();
        let ids = table_column(&figure, "vectors", "id");
        assert_eq!(ids.values.len(), 81, "{view:?}");
        // The panel reaches half a step past the outer points.
        let half = |v: &[f64]| [v[0] - (v[1] - v[0]) / 2.0, v[8] + (v[8] - v[7]) / 2.0];
        for (scale, values) in [(&figure.x, a), (&figure.y, b)] {
            let Scale::Continuous { limits, .. } = scale else {
                panic!()
            };
            assert_eq!(*limits, Some(half(values)), "{view:?}");
        }
        // The surface's notes come first and none is repeated.
        assert_eq!(figure.notes[..notes.len()], notes[..]);
        let mut seen = std::collections::HashSet::new();
        assert!(figure.notes.iter().all(|n| seen.insert(n)), "{view:?}");
    }

    // A row that does not sit on its point, or names none, is refused.
    let mut figure = exploration_surface(
        &report,
        &points,
        SurfaceView::Contours,
        &ContourRequest::default(),
    )
    .unwrap();
    let mut moved = source.clone();
    moved.rows[4].base[0] += 1e-9;
    assert!(
        overlay_differentials(&mut figure, &report, &points, &moved, &request)
            .unwrap_err()
            .starts_with("the vector `04` is at")
    );
    let mut stray = source.clone();
    stray.rows[4].id = "x7".into();
    assert_eq!(
        overlay_differentials(&mut figure, &report, &points, &stray, &request).unwrap_err(),
        "the vector `x7` names no point of the surface"
    );
    let mut other = source.clone();
    other.declaration.axes = ["log_V".to_string(), "log_CL".to_string()];
    assert!(
        overlay_differentials(&mut figure, &report, &points, &other, &request)
            .unwrap_err()
            .starts_with("the differentials are over (log_V, log_CL)")
    );
    let mut relabelled = figure.clone();
    relabelled.x = Scale::continuous("something else");
    assert!(
        overlay_differentials(&mut relabelled, &report, &points, &source, &request)
            .unwrap_err()
            .starts_with("the figure's axes")
    );
}

#[test]
fn a_framed_exploration_has_no_plane_of_differentials() {
    use mantra_plot::contour::{ContourRequest, SurfaceView};
    let (raw, points) = {
        let bundle = root().join("validation/vectors/fixtures/grid.bundle");
        let raw: Value =
            serde_json::from_slice(&std::fs::read(bundle.join("report.json")).unwrap()).unwrap();
        (raw, grid().1)
    };
    let mut framed = raw.clone();
    framed["frame_axis"] = framed["axes"][0].clone();
    framed["frame_axis"]["coordinate"] = json!("log_Ka");
    framed["frame_axis"]["values"] = json!([0.1, 0.2]);
    let (framed, _) = typed(framed, &[]);
    assert!(exploration_gradients(
        &framed,
        &points,
        None,
        &DifferentialDisplay::IdentityChartEuclidean
    )
    .unwrap_err()
    .starts_with("the exploration repeats its grid over 2 frames of `log_Ka`"));
    assert!(mantra_plot::slices::exploration_surface(
        &framed,
        &points,
        SurfaceView::Contours,
        &ContourRequest::default()
    )
    .unwrap_err()
    .starts_with("the exploration repeats its grid over 2 frames of `log_Ka`: a slice holds one"));
}

/// The 9 x 9 grid repeated over two frames of a third coordinate, the second frame's values and
/// gradients its own (the first's plus one, and doubled).
fn framed_grid() -> (ExplorationReport, Vec<PointRecord>) {
    let bundle = root().join("validation/vectors/fixtures/grid.bundle");
    let mut report: Value =
        serde_json::from_slice(&std::fs::read(bundle.join("report.json")).unwrap()).unwrap();
    let mut frame = report["axes"][0].clone();
    frame["coordinate"] = "log_KA".into();
    frame["values"] = serde_json::json!([0.0, 1.0]);
    report["frame_axis"] = frame;
    let first: Vec<Value> = std::fs::read_to_string(bundle.join("points.ndjson"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .filter(|v| v.get("stream_header").is_none())
        .collect();
    let mut points = Vec::new();
    for k in 0..2_u64 {
        for p in &first {
            let mut p = p.clone();
            p["point_id"] = (p["point_id"].as_u64().unwrap() + 81 * k).into();
            p["frame_index"] = k.into();
            if k == 1 {
                p["value"] = (p["value"].as_f64().unwrap() + 1.0).into();
                let g: Vec<f64> = p["axis_gradient"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| 2.0 * v.as_f64().unwrap())
                    .collect();
                p["axis_gradient"] = serde_json::json!(g);
            }
            points.push(p);
        }
    }
    typed(report, &points)
}

#[test]
fn a_framed_grid_s_differentials_are_lifted_onto_its_surface_a_frame_at_a_time() {
    use mantra_plot::surface::{surface, SurfaceRequest};
    use mantra_plot::surface_sources::{exploration_surface, lift_differentials};
    use mantra_plot::vector_sources::exploration_differentials_lifted;
    let (report, mut points) = framed_grid();
    // A failed gradient in the second frame is kept, as a mark on the surface.
    points[81 + 40].axis_gradient = None;
    points[81 + 40].gradient_failure = Some("the adjoint solve failed".into());
    // A plane holds one frame: the 2-D reader still refuses it.
    assert!(exploration_gradients(
        &report,
        &points,
        None,
        &DifferentialDisplay::IdentityChartEuclidean
    )
    .unwrap_err()
    .contains("frames"));
    let source = exploration_differentials_lifted(
        &report,
        &points,
        &DifferentialDisplay::IdentityChartEuclidean,
    )
    .unwrap();
    for (row, point) in source.rows.iter().zip(&points) {
        assert_eq!(row.frame, point.frame_index.map(|k| format!("frame {k}")));
        assert_eq!(row.height, point.value);
        match (&point.axis_gradient, row.components) {
            (Some(g), Some(c)) => assert_eq!(row.height_change, Some(g[0] * c[0] + g[1] * c[1])),
            _ => assert_eq!(row.height_change, None),
        }
    }
    let grid = exploration_surface(&report, &points).unwrap();
    let mut figure = surface(&grid.title, &grid, &SurfaceRequest::default()).unwrap();
    let mut request = fixed();
    request.anchor = VectorAnchor::Middle;
    lift_differentials(&mut figure, &report, &source, &request, Some(6.0)).unwrap();
    assert_eq!(figure.problems(&[]), Vec::new());
    let vector = figure
        .layers
        .iter()
        .find(|l| l.geom == Geom::Vector)
        .unwrap();
    let lift = vector.graph_lift.as_ref().unwrap();
    assert_eq!(
        (lift.surface.as_str(), lift.bias_px),
        ("surface", Some(6.0))
    );
    assert_eq!(vector.mapping.frame.as_deref(), Some("frame"));
    let marks = figure
        .layers
        .iter()
        .find(|l| l.geom == Geom::Point)
        .unwrap();
    assert!(marks.graph_lift.is_some() && marks.mapping.z.is_some());
    // A frame drawn alone keeps its own rows: 81 arrows in the first, 80 and a mark in the second.
    let rows = |f: &Figure, table: &str| f.tables.iter().find(|t| t.id == table).unwrap().rows();
    let a = figure.select_frame("frame 0").unwrap();
    let b = figure.select_frame("frame 1").unwrap();
    assert_eq!((rows(&a, "arrows"), rows(&a, "vectors")), (81, 81));
    assert_eq!((rows(&b, "arrows"), rows(&b, "vectors")), (80, 81));
    assert_eq!(rows(&b, marks.table.as_ref().unwrap()), 1);
    assert_eq!(a.problems(&[]), Vec::new());
    assert_eq!(b.problems(&[]), Vec::new());
}

#[test]
fn a_row_without_a_height_change_or_a_displacement_is_not_lifted() {
    use mantra_plot::surface::{surface, SurfaceRequest};
    use mantra_plot::surface_sources::{exploration_surface, lift_differentials};
    let (report, points) = grid();
    let grid_surface = exploration_surface(&report, &points).unwrap();
    let mut figure = surface(
        &grid_surface.title,
        &grid_surface,
        &SurfaceRequest::default(),
    )
    .unwrap();
    // The 2-D reader's rows carry no height change: nothing to lift them by.
    let flat = exploration_gradients(
        &report,
        &points,
        None,
        &DifferentialDisplay::IdentityChartEuclidean,
    )
    .unwrap();
    assert!(
        lift_differentials(&mut figure, &report, &flat, &fixed(), None)
            .unwrap_err()
            .contains("has no change in height along it")
    );
    let mut moved = flat.clone();
    moved.declaration.kind = VectorKind::Displacement;
    assert!(
        lift_differentials(&mut figure, &report, &moved, &fixed(), None)
            .unwrap_err()
            .contains("a displacement ends at another point")
    );
    // Onto a figure with no surface, or of other axes.
    let mut plain = Figure::new("p", Scale::continuous("a"), Scale::continuous("b"));
    assert!(
        lift_differentials(&mut plain, &report, &flat, &fixed(), None)
            .unwrap_err()
            .contains("the figure has none")
    );
    figure.x = Scale::continuous("other");
    assert!(
        lift_differentials(&mut figure, &report, &flat, &fixed(), None)
            .unwrap_err()
            .contains("are not the differentials'")
    );
}

#[test]
fn a_geometry_report_that_does_not_say_what_its_coordinates_are_takes_no_axes() {
    let mut raw = geometry_json();
    let targets = raw
        .as_object_mut()
        .unwrap()
        .remove("coordinate_targets")
        .unwrap();
    assert_eq!(
        targets,
        json!([{"kind": "parameter", "id": "CL"}, {"kind": "parameter", "id": "V"},
               {"kind": "parameter", "id": "Ka"}])
    );
    let refused = eigenaxes(&geometry(raw.clone()), Some(&pair("CL", "V"))).unwrap_err();
    assert!(refused.contains("write the report again"), "{refused}");
    // A covariance's entry is named by its effects, in either order, whatever its label says.
    raw["coordinate_targets"] = json!([
        {"kind": "variance", "effect": "ETA_CL"},
        {"kind": "covariance_factor", "effects": ["ETA_V", "ETA_CL"]},
        {"kind": "parameter", "id": "Ka"}
    ]);
    let source = eigenaxes(
        &geometry(raw),
        Some(&pair("factor(ETA_CL, ETA_V)", "variance(ETA_CL)")),
    )
    .unwrap();
    assert_eq!(source.declaration().axes, ["log_V", "log_CL"]);
}
