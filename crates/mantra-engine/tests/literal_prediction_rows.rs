//! Issue #269: a record whose prediction no parameter reaches.
//!
//! A `matrix_exponential` endpoint reads a compartment amount, so a sample before a subject's
//! first dose, or after a reset and before the next one, predicts a literal. The fourth-order
//! carrier stores a literal with no grading whatever the pass's policy, and the conditional
//! objective took its own storage from the first row of the pass: with such a row first, or with
//! one later among graded rows, the carrier refused the pair and the call did not return.
//!
//! The oracle is closed form and shares nothing with the kernel. A record with prediction zero
//! contributes `ln(sigma) + y^2 / (2 sigma^2)` and a constant under the additive normal model,
//! which depends on the residual parameter alone, so the objective with the record minus the
//! objective without it is that function's derivatives in the residual coordinate and zero in
//! every other entry.

use mantra_data::{compile_events, EventKind, EventRecord, SubjectEvents};
use mantra_engine::{
    conditional_nll_joint_derivatives, conditional_nll_joint_gradient_hessian,
    conditional_nll_joint_hessian_vector_jet,
};
use mantra_model::{
    load_model_package, retained_indices_order3, retained_indices_order4, ExecutableModelPlan,
    GenericOdeSolverPolicy, GradingPolicy, HigherOrderDual,
};
use mantra_types::math;
use mantra_types::SubjectId;

fn plan() -> ExecutableModelPlan {
    load_model_package(include_bytes!(
        "../../../fixtures/two_compartment_depot_matrix_exponential_multi_route.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap()
}

/// A subject's records: time, order within the time, and what happens.
type Records = Vec<(f64, i32, EventKind)>;

fn subject(records: &[(f64, i32, EventKind)]) -> SubjectEvents {
    let records: Vec<EventRecord> = records
        .iter()
        .enumerate()
        .map(|(row, (time, order, event))| EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("a".into()),
            time: *time,
            order: Some(*order),
            source_row: row,
            event: event.clone(),
        })
        .collect();
    compile_events(&records).unwrap().subjects.remove(0)
}

fn observation(value: f64) -> EventKind {
    EventKind::Observation { value }
}

fn bolus(amount: f64) -> EventKind {
    EventKind::BolusDose { amount }
}

/// The derivatives through fourth order, in the residual coordinate `s`, of
/// `ln(sigma(s)) + y^2 / (2 sigma(s)^2)`, by the chain rule on the coordinate's own derivatives
/// `chart = (sigma', sigma'', sigma''', sigma'''')`.
fn literal_term(y: f64, sigma: f64, chart: (f64, f64, f64, f64)) -> [f64; 5] {
    let (c1, c2, c3, c4) = chart;
    let y2 = y * y;
    let g = [
        math::ln(sigma) + y2 / (2.0 * sigma * sigma),
        1.0 / sigma - y2 / sigma.powi(3),
        -1.0 / sigma.powi(2) + 3.0 * y2 / sigma.powi(4),
        2.0 / sigma.powi(3) - 12.0 * y2 / sigma.powi(5),
        -6.0 / sigma.powi(4) + 60.0 * y2 / sigma.powi(6),
    ];
    [
        g[0],
        g[1] * c1,
        g[2] * c1 * c1 + g[1] * c2,
        g[3] * c1.powi(3) + 3.0 * g[2] * c1 * c2 + g[1] * c3,
        g[4] * c1.powi(4)
            + 6.0 * g[3] * c1 * c1 * c2
            + 3.0 * g[2] * c2 * c2
            + 4.0 * g[2] * c1 * c3
            + g[1] * c4,
    ]
}

fn close(left: f64, right: f64, what: &str) {
    assert!(
        (left - right).abs() <= 1e-10 * (1.0 + right.abs()),
        "{what}: {left} against {right}"
    );
}

/// Holds `with - without` to the closed form of one record of observed value `y` whose
/// prediction is the literal zero.
fn holds_the_literal_record(
    name: &str,
    with: &HigherOrderDual,
    without: &HigherOrderDual,
    y: f64,
    plan: &ExecutableModelPlan,
) {
    let n = with.d1.len();
    // The residual parameter follows the fixed effects in the joint coordinate.
    let at = plan.fixed_parameter_ids.len();
    let sigma = plan.residual_parameter_values()[0].1;
    let expected = literal_term(y, sigma, plan.residual_chart_derivatives()[0]);
    // The constant of the normal density is in the value and in no derivative.
    let constant = 0.5 * math::ln(2.0 * std::f64::consts::PI);
    close(
        with.value - without.value,
        expected[0] + constant,
        &format!("{name}: value"),
    );
    for i in 0..n {
        if i == at {
            close(
                with.d1[i] - without.d1[i],
                expected[1],
                &format!("{name}: d1"),
            );
        } else {
            assert_eq!(with.d1[i], without.d1[i], "{name}: d1[{i}]");
        }
        for j in 0..n {
            if (i, j) == (at, at) {
                close(
                    with.d2[i][j] - without.d2[i][j],
                    expected[2],
                    &format!("{name}: d2"),
                );
            } else {
                assert_eq!(with.d2[i][j], without.d2[i][j], "{name}: d2[{i}][{j}]");
            }
        }
    }
    assert_eq!(with.d3.grading(), without.d3.grading(), "{name}");
    for &index in retained_indices_order3(n, with.d3.grading()).iter() {
        if index == [at; 3] {
            close(
                with.d3[index] - without.d3[index],
                expected[3],
                &format!("{name}: d3"),
            );
        } else {
            assert_eq!(with.d3[index], without.d3[index], "{name}: d3{index:?}");
        }
    }
    if with.max_order >= 4 {
        for &index in retained_indices_order4(n, with.d4.grading()).iter() {
            if index == [at; 4] {
                close(
                    with.d4[index] - without.d4[index],
                    expected[4],
                    &format!("{name}: d4"),
                );
            } else {
                assert_eq!(with.d4[index], without.d4[index], "{name}: d4{index:?}");
            }
        }
    }
}

#[test]
fn a_record_no_parameter_reaches_adds_its_closed_form_term_to_the_objective() {
    let plan = plan();
    let solver = GenericOdeSolverPolicy::default();
    let eta = [0.1, -0.1];
    let reset = EventKind::Reset {
        compartments: Vec::new(),
        assignment: None,
        steady_state: None,
    };
    // (name, the records, the index of the record whose prediction is a literal, its value).
    let cases: Vec<(&str, Records, usize, f64)> = vec![
        (
            "a sample before the first dose, which is the pass's first row",
            vec![
                (0.0, 0, observation(0.7)),
                (0.0, 1, bolus(100.0)),
                (1.0, 0, observation(3.0)),
                (2.0, 0, observation(2.5)),
                (4.0, 0, observation(1.5)),
            ],
            0,
            0.7,
        ),
        (
            "a sample after a reset and before the next dose, among graded rows",
            vec![
                (0.0, 0, bolus(100.0)),
                (1.0, 0, observation(3.0)),
                (2.0, 0, reset),
                (2.0, 1, observation(0.4)),
                (2.0, 2, bolus(80.0)),
                (3.0, 0, observation(2.5)),
                (5.0, 0, observation(1.5)),
            ],
            3,
            0.4,
        ),
    ];
    for (name, records, literal, y) in cases {
        let with = subject(&records);
        let mut fewer = records.clone();
        fewer.remove(literal);
        let without = subject(&fewer);
        // Control on the oracle: the second-order function, which stores nothing by grading and
        // always returned, puts the same closed form between the two subjects.
        let second_order = |subject: &SubjectEvents| {
            conditional_nll_joint_gradient_hessian(&plan, subject, &eta, solver).unwrap()
        };
        let ((value, gradient, hessian), (value_0, gradient_0, hessian_0)) =
            (second_order(&with), second_order(&without));
        let at = plan.fixed_parameter_ids.len();
        let expected = literal_term(
            y,
            plan.residual_parameter_values()[0].1,
            plan.residual_chart_derivatives()[0],
        );
        close(
            value - value_0,
            expected[0] + 0.5 * math::ln(2.0 * std::f64::consts::PI),
            name,
        );
        close(gradient[at] - gradient_0[at], expected[1], name);
        close(hessian[at][at] - hessian_0[at][at], expected[2], name);
        // The dense policy stores every row alike and returned before; the graded ones did not.
        for (max_order, policy) in [
            (4, GradingPolicy::Dense),
            (4, GradingPolicy::Hessian),
            (3, GradingPolicy::Gradient),
        ] {
            let name = format!("{name}, order {max_order}, {policy:?}");
            let derivative = |subject: &SubjectEvents| {
                conditional_nll_joint_derivatives(&plan, subject, &eta, max_order, policy, solver)
                    .unwrap()
            };
            let (dual, reference) = (derivative(&with), derivative(&without));
            holds_the_literal_record(&name, &dual, &reference, y, &plan);
            // Control: the dense policy retains the pure residual third and fourth derivatives,
            // which are not zero, so the comparison above reaches them.
            if policy == GradingPolicy::Dense {
                let at = plan.fixed_parameter_ids.len();
                assert!(
                    (dual.d4[[at; 4]] - reference.d4[[at; 4]]).abs() > 1e-6,
                    "{name}"
                );
            }
        }
        // The Hessian-vector jet composes on the same rows.
        let width = plan.fixed_parameter_ids.len() + plan.residual_parameter_count();
        let direction: Vec<f64> = (0..width).map(|i| 0.3 - 0.1 * i as f64).collect();
        let jet = |subject: &SubjectEvents| {
            conditional_nll_joint_hessian_vector_jet(&plan, subject, &eta, &direction, solver)
                .unwrap()
        };
        let reference =
            conditional_nll_joint_derivatives(&plan, &with, &eta, 4, GradingPolicy::Dense, solver)
                .unwrap();
        close(jet(&with).value, reference.value, &format!("{name}: jet"));
        assert!(jet(&with).value != jet(&without).value, "{name}");
    }
}
