//! Issue #49: the natural chart over the fixed, residual and Omega coordinates, the parameter
//! treatments, and the c and compound criteria, each against a closed form on the operator-chart
//! information the report states; and the criterion's refusals, each by name.

use mantra_data::CanonicalEventDocument;
use mantra_design::sampling::*;
use mantra_model::{ModelPackage, RuntimePolicy};
use mantra_types::math;
use nalgebra::{DMatrix, DVector};
use serde_json::{json, Value};
use std::path::PathBuf;

fn load(events: &str) -> (ModelPackage, CanonicalEventDocument) {
    let fixtures =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../validation/design_criteria/fixtures");
    let model = std::fs::read_to_string(fixtures.join("oral_combined.model.json")).unwrap();
    let events = std::fs::read_to_string(fixtures.join(events)).unwrap();
    (
        serde_json::from_str(&model).unwrap(),
        serde_json::from_str(&events).unwrap(),
    )
}

const OMEGA: [[f64; 3]; 3] = [[0.09, 0.03, 0.0], [0.03, 0.04, 0.0], [0.0, 0.0, 0.25]];
const THETA: [(&str, f64); 5] = [
    ("CL", 4.0),
    ("V", 20.0),
    ("Ka", 1.2),
    ("SIGMA_ADD", 0.1),
    ("SIGMA_PROP", 0.15),
];
/// The three structural parameters, as a request names them.
fn fixed() -> Value {
    json!([{"kind": "parameter", "id": "CL"}, {"kind": "parameter", "id": "V"}, {"kind": "parameter", "id": "Ka"}])
}

const EFFECTS: [&str; 3] = ["ETA_CL", "ETA_V", "ETA_KA"];

fn local_point() -> Value {
    let mut c: Vec<Value> = THETA
        .iter()
        .map(|(id, v)| json!({"target": {"kind": "parameter", "id": id}, "natural_value": v}))
        .collect();
    for (a, row) in OMEGA.iter().enumerate() {
        for (b, v) in row.iter().enumerate().take(a + 1) {
            let effects = [EFFECTS[a], EFFECTS[b]];
            c.push(
                json!({"target": {"kind": "covariance", "effects": effects}, "natural_value": v}),
            );
        }
    }
    json!({"coordinates": c})
}

/// The first-order Fisher-Rao information of 24 subjects at 0.5, 2, 6 and 12 h, at the baseline.
fn request() -> Value {
    json!({
        "schema_version": EXPERIMENTAL_DESIGN_REQUEST_SCHEMA,
        "information": {"operator": {"kind": "first_order_fisher_rao", "variant": "full"},
                        "local_point": local_point()},
        "design": {"horizon": {"start": 0.0, "end": 24.0},
                   "groups": [{"id": "g", "subjects": ["subject-1"], "size": 24, "samples": [
                       {"id": "s1", "time": 0.5}, {"id": "s2", "time": 2.0},
                       {"id": "s3", "time": 6.0}, {"id": "s4", "time": 12.0}]}]},
        "search": {"mode": {"kind": "evaluate_only", "designs": []}, "starts": 1, "seed": 1,
                   "max_iterations": 1, "gradient_tolerance": 1e-6, "start_spread": 1.0,
                   "comparators": {"grid_points": 0, "grid_limit": 1, "euclidean": false}},
    })
}

fn with(parameters: Value, criterion: Value) -> Value {
    let mut r = request();
    r["parameters"] = parameters;
    r["criterion"] = criterion;
    r
}

fn run_on(request: Value, events: &str) -> Result<ExperimentalDesignReport, String> {
    let (package, template) = load(events);
    let req: ExperimentalDesignRequest =
        serde_json::from_value(request).map_err(|e| e.to_string())?;
    run_experimental_design(&package, &template, &req, &RuntimePolicy::default())
        .map_err(|e| e.to_string())
}

fn run(request: Value) -> Result<ExperimentalDesignReport, String> {
    run_on(request, "oral_four.events.json")
}

fn refused(request: Value, expected: &str) {
    let error = run(request).expect_err(expected);
    assert!(error.contains(expected), "expected {expected:?} in {error}");
}

fn dm(rows: &[Vec<f64>]) -> DMatrix<f64> {
    DMatrix::from_fn(rows.len(), rows[0].len(), |i, j| rows[i][j])
}

fn log_abs_det(m: &DMatrix<f64>) -> f64 {
    math::ln(m.clone().lu().determinant().abs())
}

fn block(g: &DMatrix<f64>, rows: &[usize], cols: &[usize]) -> DMatrix<f64> {
    DMatrix::from_fn(rows.len(), cols.len(), |i, j| g[(rows[i], cols[j])])
}

fn close(a: f64, b: f64, rel: f64) -> bool {
    (a - b).abs() <= rel * a.abs().max(b.abs()).max(1.0)
}

/// The operator-chart total information at the baseline.
fn operator_information() -> DMatrix<f64> {
    let report = run(request()).unwrap();
    dm(report.baseline.worlds[0].information.as_ref().unwrap())
}

/// The lower-triangle cells of `L L^T` from log-Cholesky coordinates (log diagonal, raw strict
/// lower), both in row-major lower order.
fn omega_cells(u: &[f64]) -> Vec<f64> {
    let mut l = [[0.0; 3]; 3];
    let mut k = 0;
    for (a, row) in l.iter_mut().enumerate() {
        for (b, cell) in row.iter_mut().enumerate().take(a + 1) {
            *cell = if a == b { math::exp(u[k]) } else { u[k] };
            k += 1;
        }
    }
    let mut out = Vec::new();
    for a in 0..3 {
        for b in 0..=a {
            out.push((0..3).map(|m| l[a][m] * l[b][m]).sum());
        }
    }
    out
}

/// In the natural chart `G_nat = J^-T G J^-1` with `J` the derivative of the natural parameters in
/// the operator's coordinates, so `ln det` moves by `-2 ln |det J|`. `J` is `diag(theta)` on the
/// fixed effects and residual scales and, on Omega, the Jacobian of `L L^T` in log-Cholesky
/// coordinates, here a central difference of an independent `L L^T`.
#[test]
fn the_natural_chart_spans_the_residual_and_omega_coordinates() {
    let natural = run(with(json!({"chart": "natural"}), json!({"kind": "d"}))).unwrap();
    assert_eq!(
        natural.criterion.chart_labels,
        [
            "CL",
            "V",
            "Ka",
            "SIGMA_ADD",
            "SIGMA_PROP",
            "omega[ETA_CL,ETA_CL]",
            "omega[ETA_V,ETA_CL]",
            "omega[ETA_V,ETA_V]",
            "omega[ETA_KA,ETA_CL]",
            "omega[ETA_KA,ETA_V]",
            "omega[ETA_KA,ETA_KA]"
        ]
    );
    let g = operator_information();
    // The log-Cholesky coordinates of OMEGA.
    let l = DMatrix::from_fn(3, 3, |i, j| OMEGA[i][j])
        .cholesky()
        .unwrap()
        .l();
    let mut u = Vec::new();
    for a in 0..3 {
        for b in 0..=a {
            u.push(if a == b {
                math::ln(l[(a, a)])
            } else {
                l[(a, b)]
            });
        }
    }
    let h = 1e-6;
    let jacobian = DMatrix::from_fn(6, 6, |row, col| {
        let (mut up, mut down) = (u.clone(), u.clone());
        up[col] += h;
        down[col] -= h;
        (omega_cells(&up)[row] - omega_cells(&down)[row]) / (2.0 * h)
    });
    let log_det_j = THETA.iter().map(|(_, v)| math::ln(*v)).sum::<f64>() + log_abs_det(&jacobian);
    let want = log_abs_det(&g) - 2.0 * log_det_j;
    let got = natural.baseline.value.unwrap();
    assert!(close(got, want, 1e-7), "{got} vs {want}");
    // The principal block of the fixed effects is G_op / (theta_i theta_j).
    let at = natural.baseline.worlds[0].terms[0].at.as_ref().unwrap();
    for i in 0..5 {
        for j in 0..5 {
            let want = g[(i, j)] / (THETA[i].1 * THETA[j].1);
            assert!(
                close(at.reduced[i][j], want, 1e-10),
                "G_nat[{i}][{j}] {} vs {want}",
                at.reduced[i][j]
            );
        }
    }
}

/// The c-criterion in the natural chart on the clearance: `-c^T R^-1 c` of the Schur complement of
/// the natural information, which on the fixed effects is `Schur_op / (theta_i theta_j)`; its time
/// derivative maps back through `J^-1` and agrees with a difference of the criterion.
#[test]
fn a_natural_chart_contrast_reads_the_scaled_schur_complement() {
    let report = run(with(
        json!({"chart": "natural", "treatment": {"treatment": "schur_complement", "interest": [{"kind": "parameter", "id": "CL"}, {"kind": "parameter", "id": "V"}, {"kind": "parameter", "id": "Ka"}]}}),
        json!({"kind": "c", "contrast": {"source": "explicit", "targets": [{"kind": "parameter", "id": "CL"}], "values": [1.0]}}),
    ))
    .unwrap();
    let g = operator_information();
    let (i, n): (Vec<usize>, Vec<usize>) = ((0..3).collect(), (3..11).collect());
    let schur = block(&g, &i, &i)
        - block(&g, &i, &n) * block(&g, &n, &n).try_inverse().unwrap() * block(&g, &n, &i);
    let scaled = DMatrix::from_fn(3, 3, |a, b| schur[(a, b)] / (THETA[a].1 * THETA[b].1));
    let c = DVector::from_vec(vec![1.0, 0.0, 0.0]);
    let want = -(c.transpose() * scaled.try_inverse().unwrap() * &c)[(0, 0)];
    let got = report.baseline.value.unwrap();
    assert!(close(got, want, 1e-8), "{got} vs {want}");
    let at = report.baseline.worlds[0].terms[0].at.as_ref().unwrap();
    assert!(close(at.predicted_se[0], (-want).sqrt(), 1e-8));
    for check in &report.time_derivative_check {
        let declared = check.declared.unwrap();
        let central = check.central_differences[2].1.unwrap();
        assert!(
            (declared - central).abs() < 1e-4 * declared.abs().max(1e-6 * got.abs()),
            "{}: {declared} vs {central}",
            check.coordinate
        );
    }
}

/// `ln det G = ln det G_NN + ln det(G / G_NN)`: Ds-optimality on the fixed effects and the D of
/// the nuisance block add up to the full D; a Schur complement with no nuisance is the full D; and
/// a ridge is added before the criterion.
#[test]
fn the_schur_complement_ridge_and_estimand_contrast_match_closed_forms() {
    let g = operator_information();
    let interest = json!({"treatment": "schur_complement", "interest": fixed()});
    let schur = run(with(json!({"treatment": interest}), json!({"kind": "d"})))
        .unwrap()
        .baseline
        .value
        .unwrap();
    let n: Vec<usize> = (3..11).collect();
    let want = log_abs_det(&g) - log_abs_det(&block(&g, &n, &n));
    assert!(close(schur, want, 1e-8), "{schur} vs {want}");
    let all: Vec<Value> = request()["information"]["local_point"]["coordinates"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            // A covariance cell is the natural chart's; the operator's own is its factor entry.
            let mut target = c["target"].clone();
            if target["kind"] == "covariance" {
                target["kind"] = json!("covariance_factor");
            }
            target
        })
        .collect();
    let everything = run(with(
        json!({"treatment": {"treatment": "schur_complement", "interest": all}}),
        json!({"kind": "d"}),
    ))
    .unwrap();
    assert!(close(
        everything.baseline.value.unwrap(),
        log_abs_det(&g),
        1e-9
    ));
    assert!(everything.criterion.nuisance.is_empty());
    // A ridge.
    let mut r = request();
    r["singularity"] = json!({"policy": "ridge", "ridge": 5.0});
    let ridged = run(r).unwrap().baseline.value.unwrap();
    let want = log_abs_det(&(&g + DMatrix::identity(11, 11) * 5.0));
    assert!(close(ridged, want, 1e-9), "{ridged} vs {want}");
    // A parameter estimand is the unit contrast, with its provenance.
    let explicit = run(with(
        json!({"treatment": interest}),
        json!({"kind": "c", "contrast": {"source": "explicit", "targets": [{"kind": "parameter", "id": "Ka"}], "values": [1.0]}}),
    ))
    .unwrap();
    let estimand = run(with(
        json!({"treatment": interest}),
        json!({"kind": "c", "contrast": {"source": "estimand", "estimand": {"kind": "parameter", "target": {"kind": "parameter", "id": "Ka"}}}}),
    ))
    .unwrap();
    assert_eq!(estimand.baseline.value, explicit.baseline.value);
    let term = &estimand.criterion.terms[0];
    assert_eq!(term.contrast.as_ref().unwrap(), &vec![0.0, 0.0, 1.0]);
    assert!(term
        .contrast_provenance
        .as_ref()
        .unwrap()
        .contains("the unit contrast of Ka"));
}

/// A compound of D and c against declared references: `Phi = sum_k lambda_k ln Eff_k`, with
/// `ln Eff = (Phi_D - ref) / k` for D and `ln(-ref) - ln(-Phi_c)` for c.
#[test]
fn a_compound_criterion_sums_weighted_log_efficiencies_against_declared_references() {
    let c = json!({"kind": "c", "contrast": {"source": "explicit", "targets": [{"kind": "parameter", "id": "CL"}], "values": [1.0]}});
    let schur = json!({"treatment": "schur_complement", "interest": fixed()});
    let d_alone = run(with(json!({"treatment": schur}), json!({"kind": "d"})))
        .unwrap()
        .baseline
        .value
        .unwrap();
    let c_alone = run(with(json!({"treatment": schur}), c.clone()))
        .unwrap()
        .baseline
        .value
        .unwrap();
    let (d_ref, c_ref) = (d_alone + 0.6, 1.5 * c_alone);
    let report = run(with(
        json!({"treatment": schur}),
        json!({"kind": "compound", "components": [
            {"id": "d", "criterion": {"kind": "d"}, "weight": 0.25,
             "reference": {"kind": "declared", "value": d_ref, "source": "a hand-set value"}},
            {"id": "c", "criterion": c, "weight": 2.0,
             "reference": {"kind": "declared", "value": c_ref, "source": "a hand-set value"}}]}),
    ))
    .unwrap();
    let d_eff = (d_alone - d_ref) / 3.0;
    let c_eff = math::ln(-c_ref) - math::ln(-c_alone);
    let want = 0.25 * d_eff + 2.0 * c_eff;
    let got = report.baseline.value.unwrap();
    assert!(close(got, want, 1e-10), "{got} vs {want}");
    let terms = &report.baseline.worlds[0].terms;
    assert!(close(terms[0].log_efficiency.unwrap(), d_eff, 1e-10));
    assert!(close(terms[1].log_efficiency.unwrap(), c_eff, 1e-10));
    assert_eq!(terms[1].reference, Some(c_ref));
    assert_eq!(report.worlds.reference_optima.len(), 2);
    assert_eq!(report.worlds.reference_optima[1].source, "a hand-set value");
    assert!(close(c_eff, math::ln(1.5), 1e-12));
}

/// The parameter treatment's and the criterion's refusals, each naming what is wrong.
#[test]
fn malformed_treatments_weights_and_contrasts_are_refused_by_name() {
    let d = json!({"kind": "d"});
    refused(
        with(
            json!({"treatment": {"treatment": "principal_block", "interest": [{"kind": "parameter", "id": "CL"}, {"kind": "parameter", "id": "CL"}]}}),
            d.clone(),
        ),
        "parameters.treatment: CL is repeated",
    );
    refused(
        with(
            json!({"treatment": {"treatment": "schur_complement", "interest": []}}),
            d.clone(),
        ),
        "a reduced treatment needs at least one parameter of interest",
    );
    let block = json!({"treatment": {"treatment": "principal_block", "interest": [{"kind": "parameter", "id": "CL"}, {"kind": "parameter", "id": "V"}]}});
    let weight = |targets: Value, values: Value| json!({"kind": "a", "weight": {"targets": targets, "values": values}});
    refused(
        with(
            block.clone(),
            weight(
                json!([{"kind": "parameter", "id": "CL"}, {"kind": "parameter", "id": "V"}]),
                json!([[1.0], [0.0]]),
            ),
        ),
        "the weight matrix is not square in its targets",
    );
    refused(
        with(
            block.clone(),
            weight(
                json!([{"kind": "parameter", "id": "CL"}, {"kind": "parameter", "id": "V"}]),
                json!([[1.0, 0.5], [0.0, 1.0]]),
            ),
        ),
        "the weight matrix must be finite and symmetric",
    );
    refused(
        with(
            block.clone(),
            weight(json!([{"kind": "parameter", "id": "CL"}]), json!([[0.0]])),
        ),
        "the weight matrix is zero",
    );
    let contrast = |targets: Value, values: Value| json!({"kind": "c", "contrast": {"source": "explicit", "targets": targets, "values": values}});
    refused(
        with(
            block.clone(),
            contrast(
                json!([{"kind": "parameter", "id": "CL"}, {"kind": "parameter", "id": "V"}]),
                json!([1.0]),
            ),
        ),
        "the contrast's targets and values differ in length",
    );
    refused(
        with(
            block.clone(),
            contrast(json!([{"kind": "parameter", "id": "Ka"}]), json!([1.0])),
        ),
        "the contrast: Ka is not a parameter of interest",
    );
    refused(
        with(
            block.clone(),
            contrast(json!([{"kind": "parameter", "id": "CL"}]), json!([0.0])),
        ),
        "the contrast must be finite and nonzero",
    );
    refused(
        with(
            block,
            json!({"kind": "c", "contrast": {"source": "estimand", "estimand": {"kind": "parameter", "target": {"kind": "parameter", "id": "Ka"}}}}),
        ),
        "the estimand: Ka is not a parameter of interest",
    );
}

/// With two samples for eleven coordinates the nuisance block is singular, so the Schur complement
/// is not defined: the design is not evaluable, said so, and never scored.
#[test]
fn a_singular_nuisance_block_leaves_the_schur_complement_undefined() {
    let mut r = with(
        json!({"treatment": {"treatment": "schur_complement", "interest": [{"kind": "parameter", "id": "CL"}]}}),
        json!({"kind": "d"}),
    );
    r["design"]["groups"][0]["samples"] =
        json!([{"id": "s1", "time": 2.0}, {"id": "s2", "time": 8.0}]);
    let report = run_on(r, "oral_two.events.json").unwrap();
    assert_eq!(report.baseline.status, EvaluationStatus::NotEvaluable);
    let message = report.baseline.message.unwrap();
    assert!(
        message.contains("the nuisance block G_NN is not positive definite"),
        "{message}"
    );
}
