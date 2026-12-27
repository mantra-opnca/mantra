//! Issue #357's last round: the log-space rerun on the remaining kernels (Michaelis-Menten, zero
//! order elimination, transit absorption), the remaining pass entry points (the first-order pass,
//! the factored joint pass) and the lane groups, each held to a closed form at a prediction near
//! `1e-400`, where the plain pass rounds the prediction to zero and a likelihood that reads its
//! logarithm refuses it. A subject inside `f64`'s range takes the plain pass bit for bit, and the
//! batches are the same bits at every thread count.
//!
//! Every record is a Poisson count `y` of rate `lambda = exp(L)`, whose term is
//! `f(L) = e^L - y L + ln y!`, so with `lambda` below `f64`'s range the value is `-y L + ln y!`
//! and the derivatives over the random effect are `f'(L) = -y` times `L`'s own (the `e^L` parts
//! are below `1e-300`). A pass that floored the prediction to the smallest normal number would
//! read `L = -708` and miss these by hundreds; a pass that skipped the rerun refuses the record.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::lane_passes::{self, SubjectPass};
use mantra_engine::{
    conditional_nll_joint_derivatives, conditional_nll_joint_derivatives_realized,
    observation_nll_at_eta, observation_nll_joint_gradient, observation_nll_joint_gradient_hessian,
    simulate_subject,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, GradingPolicy,
};
use mantra_types::math::{exp, ln};
use mantra_types::JointPassRealization;
use serde_json::{json, Value};

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

fn compile(
    id: &str,
    parameters: Value,
    individual: Value,
    component: Value,
) -> ExecutableModelPlan {
    let package = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": id,
            "parameters": parameters,
            "random_effects": [{"id": "IIV", "effects": ["ETA"], "covariance": [[0.25]]}],
            "individual_parameters": individual,
            "components": [component],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                "likelihood": {"kind": "poisson"}}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn parameter(id: &str, value: f64, unit: &str) -> Value {
    json!({"id": id, "value": value, "unit": {"symbol": unit}, "domain": "positive",
        "role": "structural"})
}

/// `id_i = ID * exp(ETA)`.
fn with_effect(id: &str, unit: &str) -> Value {
    json!({"id": format!("{id}_i"), "unit": {"symbol": unit}, "expression": {"op": "multiply",
        "args": [{"op": "fixed", "id": id}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA"}}]}})
}

fn fixed(id: &str, unit: &str) -> Value {
    json!({"id": format!("{id}_i"), "unit": {"symbol": unit},
        "expression": {"op": "fixed", "id": id}})
}

/// `subjects` subjects, each dosed `dose` at time zero and counted `y` at each of `times`.
fn population(subjects: usize, dose: Value, times: &[f64], counts: &[f64]) -> SegmentedPopulation {
    let mut records = Vec::new();
    for s in 0..subjects {
        let subject = format!("s{s}");
        let mut record = dose.clone();
        record["subject"] = json!(subject);
        record["time"] = json!(0.0);
        record["order"] = json!(0);
        record["source_row"] = json!(0);
        records.push(record);
        for (row, (time, count)) in times.iter().zip(counts).enumerate() {
            records.push(json!({"subject": subject, "time": time, "order": null,
                "source_row": row + 1, "kind": "observation", "value": count}));
        }
    }
    let document = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records});
    let events = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    compile_event_document(&events.document).unwrap()
}

fn ln_factorial(y: f64) -> f64 {
    mantra_reference::likelihood::reference_ln_gamma(y + 1.0)
}

fn close(got: f64, want: f64, tolerance: f64, what: &str) {
    assert!(
        got.is_finite() && (got - want).abs() <= tolerance * want.abs().max(1.0),
        "{what}: got {got}, closed form {want}"
    );
}

/// The closed form of a kernel: the records' total term at a random effect and its first and
/// second derivatives in it.
struct Closed {
    value: f64,
    d1: f64,
    d2: f64,
}

/// Every pass at `eta`, held to `closed` on its random-effect entries: the value pass, the joint
/// second-order pass, the first-order pass, the joint passes through third and fourth order
/// (direct, and factored where `factored`, the observation term as each returns it), after the plain pass is
/// shown to hold a prediction below the range.
fn every_pass_is_the_closed_form(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    eta: f64,
    closed: &Closed,
    d2_tolerance: f64,
    kernel: &str,
    factored: bool,
) {
    let subject = &population.subjects[0];
    let predictions = simulate_subject(plan, subject, &[eta], solver()).unwrap();
    assert!(
        predictions
            .iter()
            .any(|p| p.prediction.abs() < f64::MIN_POSITIVE),
        "{kernel}: the plain pass holds a prediction below the range: {predictions:?}"
    );
    let what = |pass: &str| format!("{kernel}: {pass}");
    let value = observation_nll_at_eta(plan, subject, &[eta], solver())
        .unwrap_or_else(|e| panic!("{}: {e}", what("value pass")));
    close(value, closed.value, 1e-9, &what("value pass"));
    let (term, gradient, hessian) =
        observation_nll_joint_gradient_hessian(plan, subject, &[eta], solver())
            .unwrap_or_else(|e| panic!("{}: {e}", what("joint pass")));
    let e = gradient.len() - 1;
    close(term, closed.value, 1e-9, &what("joint value"));
    close(gradient[e], closed.d1, 1e-8, &what("joint eta gradient"));
    close(
        hessian[e][e],
        closed.d2,
        d2_tolerance,
        &what("joint eta hessian"),
    );
    // The first-order pass: the joint pass's value and gradient in the same coordinate.
    let (first_value, first_gradient) =
        observation_nll_joint_gradient(plan, subject, &[eta], solver())
            .unwrap_or_else(|e| panic!("{}: {e}", what("first-order pass")));
    close(first_value, term, 1e-12, &what("first-order value"));
    assert_eq!(first_gradient.len(), gradient.len());
    for (got, want) in first_gradient.iter().zip(&gradient) {
        close(*got, *want, 1e-10, &what("first-order gradient"));
    }
    for order in [3, 4] {
        let direct = conditional_nll_joint_derivatives(
            plan,
            subject,
            &[eta],
            order,
            GradingPolicy::Dense,
            solver(),
        )
        .unwrap_or_else(|e| panic!("{}: {e}", what(&format!("order {order} pass"))));
        close(direct.value, closed.value, 1e-9, &what("higher value"));
        close(direct.d1[e], closed.d1, 1e-8, &what("higher eta gradient"));
        close(
            direct.d2[e][e],
            closed.d2,
            d2_tolerance,
            &what("higher eta hessian"),
        );
        if !factored {
            continue;
        }
        let factored = conditional_nll_joint_derivatives_realized(
            plan,
            subject,
            &[eta],
            order,
            GradingPolicy::Dense,
            solver(),
            JointPassRealization::Factored,
        )
        .unwrap_or_else(|e| panic!("{}: {e}", what(&format!("factored order {order}"))));
        close(factored.value, direct.value, 1e-12, &what("factored value"));
        let n = direct.d1.len();
        for i in 0..n {
            close(factored.d1[i], direct.d1[i], 1e-9, &what("factored d1"));
            for j in 0..n {
                close(
                    factored.d2[i][j],
                    direct.d2[i][j],
                    1e-8,
                    &what("factored d2"),
                );
                for k in 0..n {
                    let want = direct.d3[[i, j, k]];
                    close(factored.d3[[i, j, k]], want, 1e-7, &what("factored d3"));
                }
            }
        }
    }
}

/// `dA/dt = -Vmax A / (Km + A)` from a bolus `D`, `Vmax` carrying the random effect. Below the
/// range `A` is negligible against `Km` in `Km ln(A / D) + A - D = -Vmax t`, so
/// `L = ln(D / V) + (D - Vmax t) / Km` to every digit, and each derivative of `L` in the random
/// effect is `-Vmax t / Km`. Two records both below the range: the second segment starts from an
/// amount below the range, which the kernel decays only if it reads the amount's own sign.
#[test]
fn the_michaelis_menten_kernel_scores_a_prediction_below_the_range() {
    const VMAX: f64 = 40.0;
    const KM: f64 = 80.0;
    const V: f64 = 50.0;
    const DOSE: f64 = 100.0;
    let times = [8.0, 10.0];
    let counts = [2.0, 1.0];
    let plan = compile(
        "issue-357-mm",
        json!([
            parameter("VMAX", VMAX, "mg/h"),
            parameter("KM", KM, "mg"),
            parameter("V", V, "L")
        ]),
        json!([
            with_effect("VMAX", "mg/h"),
            fixed("KM", "mg"),
            fixed("V", "L")
        ]),
        json!({"kind": "one_compartment_michaelis_menten", "id": "PK", "vmax": "VMAX_i",
            "km": "KM_i", "volume": "V_i"}),
    );
    let population = population(
        1,
        json!({"kind": "dose", "administration": "iv", "amount": DOSE}),
        &times,
        &counts,
    );
    // `L` about -921 at the first record.
    let eta = ln((KM * (921.0 + ln(DOSE / V)) + DOSE) / (VMAX * times[0]));
    let mut closed = Closed {
        value: 0.0,
        d1: 0.0,
        d2: 0.0,
    };
    for (&t, &y) in times.iter().zip(&counts) {
        let z = VMAX * exp(eta) * t / KM;
        let log_rate = ln(DOSE / V) + DOSE / KM - z;
        assert!(log_rate < -900.0);
        closed.value += -y * log_rate + ln_factorial(y);
        closed.d1 += y * z;
        closed.d2 += y * z;
    }
    every_pass_is_the_closed_form(
        &plan,
        &population,
        eta,
        &closed,
        1e-8,
        "michaelis-menten",
        true,
    );
}

/// Zero-order elimination from a bolus `D = 1e-300` into `V = 1e100`: `A = D - K0 t` stays a
/// normal number and the concentration is near `1e-400`, `L = ln(D - K t) - ln V` with
/// `K = K0 exp(eta)`; with `r = K t / (D - K t)`, `L' = -r` and `L'' = -(r + r^2)`.
#[test]
fn the_zero_order_elimination_kernel_scores_a_prediction_below_the_range() {
    const K0: f64 = 1e-302;
    const V: f64 = 1e100;
    const DOSE: f64 = 1e-300;
    let times = [2.0, 5.0];
    let counts = [3.0, 1.0];
    let plan = compile(
        "issue-357-zero-order",
        json!([parameter("K0", K0, "mg/h"), parameter("V", V, "L")]),
        json!([with_effect("K0", "mg/h"), fixed("V", "L")]),
        json!({"kind": "one_compartment_zero_order_elimination", "id": "PK", "k0": "K0_i",
            "volume": "V_i"}),
    );
    let population = population(
        1,
        json!({"kind": "dose", "administration": "iv", "amount": DOSE}),
        &times,
        &counts,
    );
    let eta = 0.3;
    let mut closed = Closed {
        value: 0.0,
        d1: 0.0,
        d2: 0.0,
    };
    for (&t, &y) in times.iter().zip(&counts) {
        let k = K0 * exp(eta);
        let left = DOSE - k * t;
        let log_rate = ln(left) - ln(V);
        assert!(log_rate < -900.0);
        let r = k * t / left;
        closed.value += -y * log_rate + ln_factorial(y);
        closed.d1 += y * r;
        closed.d2 += y * (r + r * r);
    }
    // Not the factored pass: it differentiates in the individual values themselves, whose
    // magnitudes here (`1e-302`, `1e100`) put its derivatives in `K0` past `f64`'s range whatever
    // the prediction; it is held on the Michaelis-Menten kernel.
    every_pass_is_the_closed_form(&plan, &population, eta, &closed, 1e-8, "zero-order", false);
}

const KTR: f64 = 10.0;
const N: f64 = 3.0;
const CL: f64 = 2.0;
const V: f64 = 10.0;

fn transit_plan() -> ExecutableModelPlan {
    compile(
        "issue-357-transit",
        json!([
            parameter("CL", CL, "L/h"),
            parameter("V", V, "L"),
            parameter("KTR", KTR, "1/h")
        ]),
        json!([
            with_effect("CL", "L/h"),
            fixed("V", "L"),
            fixed("KTR", "1/h")
        ]),
        json!({"kind": "transit_absorption_linear", "id": "PK", "central_clearance": "CL_i",
            "central_volume": "V_i", "peripherals": [],
            "absorption": {"model": "transit", "rate": "KTR_i", "n": N}}),
    )
}

/// The transit kernel's term at a record `t` long after the dose, where the input is absorbed
/// to every digit: `A = D (ktr / (ktr - k))^N e^(-k t)`, `k = CL exp(eta) / V`.
fn transit_term(eta: f64, t: f64, y: f64, dose: f64) -> f64 {
    let k = CL * exp(eta) / V;
    let log_rate = ln(dose / V) + N * ln(KTR / (KTR - k)) - k * t;
    exp(log_rate) - y * log_rate + ln_factorial(y)
}

/// Transit absorption at a record 400 h after the dose: the plain pass prunes the dose (what it
/// has left is below `1e-15` of its amount, issue #196), so its prediction is zero; the log-space
/// rerun keeps every dose. At `eta = 0` the rate is about `1e-35`, a normal number the plain pass
/// never formed; at the larger random effect it is near `1e-400`. The derivatives are held to
/// central differences of the closed form.
#[test]
fn the_transit_kernel_keeps_every_dose_and_scores_a_prediction_below_the_range() {
    const DOSE: f64 = 100.0;
    let t = 400.0;
    let y = 2.0;
    let plan = transit_plan();
    let population = population(
        1,
        json!({"kind": "dose", "administration": "extravascular",
        "amount": DOSE}),
        &[t],
        &[y],
    );
    for eta in [0.0, ln(921.0 / (CL / V * t))] {
        let term = |eta: f64| transit_term(eta, t, y, DOSE);
        let (h1, h2) = (1e-5, 1e-3);
        let closed = Closed {
            value: term(eta),
            d1: (term(eta + h1) - term(eta - h1)) / (2.0 * h1),
            d2: (term(eta + h2) - 2.0 * term(eta) + term(eta - h2)) / (h2 * h2),
        };
        // The factored pass refuses transit absorption by name (issue #434).
        assert!(mantra_engine::factored_joint::refusal(&plan, solver()).is_some());
        every_pass_is_the_closed_form(&plan, &population, eta, &closed, 1e-5, "transit", false);
    }
}

/// The one-compartment IV bolus of slices 1-3, for the lane groups.
fn one_compartment() -> ExecutableModelPlan {
    compile(
        "issue-357-lanes",
        json!([parameter("CL", CL, "L/h"), parameter("V", V, "L")]),
        json!([with_effect("CL", "L/h"), fixed("V", "L")]),
        json!({"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
            "clearance": "CL_i", "volume": "V_i"}),
    )
}

const LANE_TIMES: [f64; 3] = [1.0, 4.0, 8.0];
const LANE_COUNTS: [f64; 3] = [4.0, 1.0, 1.0];

fn lane_population(subjects: usize) -> SegmentedPopulation {
    population(
        subjects,
        json!({"kind": "dose", "administration": "iv", "amount": 50.0}),
        &LANE_TIMES,
        &LANE_COUNTS,
    )
}

/// The random effect at which the last record's rate is `1e-400`.
fn lane_underflow_eta() -> f64 {
    ln((ln(5.0) + 400.0 * ln(10.0)) / (8.0 * CL / V))
}

/// A lane group with a lane below the range: that lane is the per-subject function's, which takes
/// the rerun, and every other lane is its own bits, on the first-order and higher-order lane
/// passes (population batches and one subject's points).
#[test]
fn a_lane_below_the_range_falls_back_to_the_per_subject_rerun() {
    let plan = one_compartment();
    let population = lane_population(4);
    let etas = [0.1, lane_underflow_eta(), -0.2, 0.3];
    let passes: Vec<SubjectPass<'_>> = population
        .subjects
        .iter()
        .zip(&etas)
        .map(|(subject, eta)| SubjectPass {
            model: &plan,
            subject,
            eta: std::slice::from_ref(eta),
        })
        .collect();
    let first =
        lane_passes::observation_nll_joint_gradients(&population.subjects, &passes, 4, solver());
    let higher = lane_passes::conditional_nll_joint_derivatives(
        &population.subjects,
        &passes,
        4,
        GradingPolicy::Dense,
        4,
        solver(),
        |_, dual| Ok(dual),
    );
    for (index, pass) in passes.iter().enumerate() {
        let single =
            observation_nll_joint_gradient(&plan, pass.subject, pass.eta, solver()).unwrap();
        let got = first.results[index].as_ref().unwrap();
        assert_eq!(
            got.0.to_bits(),
            single.0.to_bits(),
            "first-order lane {index}"
        );
        assert_eq!(
            got.1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            single.1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "first-order lane {index}"
        );
        let single = conditional_nll_joint_derivatives(
            &plan,
            pass.subject,
            pass.eta,
            4,
            GradingPolicy::Dense,
            solver(),
        )
        .unwrap();
        let got = higher.results[index].as_ref().unwrap();
        assert_eq!(
            got.value.to_bits(),
            single.value.to_bits(),
            "higher lane {index}"
        );
        assert_eq!(got.d1, single.d1, "higher lane {index}");
    }
    // One subject's points.
    let subject = &population.subjects[0];
    let points: Vec<&[f64]> = etas.iter().map(std::slice::from_ref).collect();
    let (at, _) =
        lane_passes::observation_nll_joint_gradients_at(&plan, subject, &points, 4, solver());
    let seats: Vec<(&ExecutableModelPlan, &[f64])> =
        points.iter().map(|eta| (&plan, *eta)).collect();
    let (higher_at, _) = lane_passes::conditional_nll_joint_derivatives_at(
        subject,
        &seats,
        3,
        GradingPolicy::Dense,
        4,
        solver(),
    );
    for (index, eta) in points.iter().enumerate() {
        let single = observation_nll_joint_gradient(&plan, subject, eta, solver()).unwrap();
        assert_eq!(
            at[index].as_ref().unwrap().0.to_bits(),
            single.0.to_bits(),
            "first-order point {index}"
        );
        let single = mantra_engine::conditional_nll_joint_third_order_derivatives(
            &plan,
            subject,
            eta,
            GradingPolicy::Dense,
            solver(),
        )
        .unwrap();
        assert_eq!(
            higher_at[index].as_ref().unwrap().value.to_bits(),
            single.value.to_bits(),
            "third-order point {index}"
        );
    }
}

/// A subject inside the range takes the plain pass bit for bit on every newly covered entry
/// point: the rerun is reached only from a pass that failed. Its first-order gradient is the
/// gradient of the joint second-order pass's plain composition, and the factored pass is the
/// direct one to rounding, as before.
#[test]
fn a_subject_inside_the_range_takes_the_plain_passes() {
    let plan = transit_plan();
    let population = population(
        1,
        json!({"kind": "dose", "administration": "extravascular",
        "amount": 100.0}),
        &[1.0, 4.0, 8.0],
        &[3.0, 4.0, 2.0],
    );
    let subject = &population.subjects[0];
    let eta = [0.2];
    let predictions = simulate_subject(&plan, subject, &eta, solver()).unwrap();
    assert!(predictions.iter().all(|p| p.prediction > 1e-3));
    let (value, gradient) = observation_nll_joint_gradient(&plan, subject, &eta, solver()).unwrap();
    let (term, joint, _) =
        observation_nll_joint_gradient_hessian(&plan, subject, &eta, solver()).unwrap();
    close(value, term, 1e-13, "first-order value");
    for (got, want) in gradient.iter().zip(&joint) {
        close(*got, *want, 1e-11, "first-order gradient");
    }
}

/// The lane batches over a population with subjects below the range are the same bits at one, two
/// and eight threads.
#[test]
fn the_batches_with_a_rerun_are_the_same_bits_at_every_thread_count() {
    let plan = one_compartment();
    let population = lane_population(6);
    let etas = [
        0.1,
        lane_underflow_eta(),
        -0.2,
        lane_underflow_eta() + 0.1,
        0.3,
        0.0,
    ];
    let passes: Vec<SubjectPass<'_>> = population
        .subjects
        .iter()
        .zip(&etas)
        .map(|(subject, eta)| SubjectPass {
            model: &plan,
            subject,
            eta: std::slice::from_ref(eta),
        })
        .collect();
    let at = |threads: usize| {
        mantra_exec::scope(Some(threads), || {
            let mut bits = Vec::new();
            for lanes in [1, 4] {
                let first = lane_passes::observation_nll_joint_gradients(
                    &population.subjects,
                    &passes,
                    lanes,
                    solver(),
                );
                for result in &first.results {
                    let (value, gradient) = result.as_ref().unwrap();
                    bits.push(value.to_bits());
                    bits.extend(gradient.iter().map(|x| x.to_bits()));
                }
                let higher = lane_passes::conditional_nll_joint_derivatives(
                    &population.subjects,
                    &passes,
                    3,
                    GradingPolicy::Dense,
                    lanes,
                    solver(),
                    |_, dual| Ok(dual.value),
                );
                for result in &higher.results {
                    bits.push(result.as_ref().unwrap().to_bits());
                }
            }
            bits
        })
        .unwrap()
    };
    let one = at(1);
    assert_eq!(one, at(2));
    assert_eq!(one, at(8));
}

/// A package over `individual` with one component `PK` whose endpoint observes `Central`'s amount.
fn compile_amount(id: &str, parameters: Value, individual: Value, component: Value) -> Value {
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": id,
            "parameters": parameters,
            "random_effects": [{"id": "IIV", "effects": ["ETA"], "covariance": [[0.25]]}],
            "individual_parameters": individual,
            "components": [component],
            "endpoints": [{"id": "DV", "component": "PK",
                "prediction": {"compartment": {"id": "Central"}},
                "likelihood": {"kind": "poisson"}}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })
}

fn plan_of(package: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

const KA: f64 = 400.0;
const K: f64 = 0.2;

/// `Depot -> Central -> out` at rates `KA` and `K_i = K exp(ETA)`, as `matrix_exponential`.
fn absorption_by_rates() -> ExecutableModelPlan {
    plan_of(&compile_amount(
        "issue-454-matrix-exponential",
        json!([parameter("K", K, "1/h"), parameter("KA", KA, "1/h")]),
        json!([with_effect("K", "1/h"), fixed("KA", "1/h")]),
        json!({"kind": "matrix_exponential", "id": "PK", "compartments": ["Depot", "Central"],
            "transfers": [{"from": "Depot", "to": "Central", "rate": "KA_i"}],
            "eliminations": [{"compartment": "Central", "rate": "K_i"}],
            "dose_compartment": "Depot"}),
    ))
}

/// The same system as a `generic_ode`, `dCentral = KA Depot - K_i Central`, which
/// compilation proves affine.
fn absorption_by_ode() -> ExecutableModelPlan {
    let flow = |rate: &str, state: &str| {
        json!({"op": "multiply", "args": [{"op": "individual", "id": rate},
            {"op": "state", "id": state}]})
    };
    plan_of(&compile_amount(
        "issue-454-affine-ode",
        json!([parameter("K", K, "1/h"), parameter("KA", KA, "1/h")]),
        json!([with_effect("K", "1/h"), fixed("KA", "1/h")]),
        json!({"kind": "generic_ode", "id": "PK", "compartments": ["Depot", "Central"],
            "derivatives": [
                {"op": "negate", "arg": flow("KA_i", "Depot")},
                {"op": "subtract", "left": flow("KA_i", "Depot"), "right": flow("K_i", "Central")}
            ],
            "dosing": {"mode": "direct", "dose_compartment": "Depot"}}),
    ))
}

fn into_the_depot(times: &[f64], counts: &[f64]) -> SegmentedPopulation {
    population(
        1,
        json!({"kind": "dose", "administration": "iv", "amount": 50.0}),
        times,
        counts,
    )
}

/// Issue #454: the matrix exponential's scaling and squaring over the log-space carrier. From a
/// dose `D` in the depot, once `exp(-KA t)` is gone against `exp(-k t)`,
/// `L = ln D + ln(KA / (KA - k)) - k t`, so `L' = k / (KA - k) - k t` and
/// `L'' = k KA / (KA - k)^2 - k t` in the random effect. Two records below the range, so the
/// second interval starts from amounts below it. The generator's norm over an interval is in the
/// thousands, so the value goes through a dozen squarings.
#[test]
fn the_matrix_exponential_scores_a_prediction_below_the_range() {
    let times = [8.0, 10.0];
    let counts = [4.0, 1.0];
    let eta = ln(930.0 / (K * times[0]));
    let k = K * exp(eta);
    let mut closed = Closed {
        value: 0.0,
        d1: 0.0,
        d2: 0.0,
    };
    for (&t, &y) in times.iter().zip(&counts) {
        let log_rate = ln(50.0) + ln(KA / (KA - k)) - k * t;
        assert!(log_rate < -900.0 && (KA - k) * t > 800.0);
        closed.value += -y * log_rate + ln_factorial(y);
        closed.d1 += -y * (k / (KA - k) - k * t);
        closed.d2 += -y * (k * KA / (KA - k).powi(2) - k * t);
    }
    let population = into_the_depot(&times, &counts);
    every_pass_is_the_closed_form(
        &absorption_by_rates(),
        &population,
        eta,
        &closed,
        1e-8,
        "matrix exponential",
        false,
    );
    every_pass_is_the_closed_form(
        &absorption_by_ode(),
        &population,
        eta,
        &closed,
        1e-8,
        "affine generic_ode",
        true,
    );
}

/// A mammillary system past three peripherals, which runs on the matrix exponential: four equal
/// peripherals of `(Q / 4, V2 / 4)` are one of `(Q, V2)`, whose analytical kernel has a rerun of
/// its own (issue #357), so the two agree on every pass.
#[test]
fn a_mammillary_system_of_four_peripherals_is_its_lumped_analytical_twin() {
    let plan = |share: f64| {
        let count = share as usize;
        compile(
            "issue-454-mammillary",
            json!([
                parameter("CL", 2.0, "L/h"),
                parameter("V", 10.0, "L"),
                parameter("Q", 40.0 / share, "L/h"),
                parameter("V2", 5.0 / share, "L")
            ]),
            json!([
                with_effect("CL", "L/h"),
                fixed("V", "L"),
                fixed("Q", "L/h"),
                fixed("V2", "L")
            ]),
            json!({"kind": "mammillary_linear", "id": "PK",
                "dosing": {"mode": "direct", "route": "iv_bolus"},
                "central_clearance": "CL_i", "central_volume": "V_i",
                "peripherals": vec![json!({"clearance": "Q_i", "volume": "V2_i"}); count]}),
        )
    };
    let population = into_the_depot(&[200.0, 260.0], &[4.0, 1.0]);
    let subject = &population.subjects[0];
    let eta = 4.6;
    let (four, one) = (plan(4.0), plan(1.0));
    let predictions = simulate_subject(&four, subject, &[eta], solver()).unwrap();
    assert!(predictions
        .iter()
        .all(|p| p.prediction.abs() < f64::MIN_POSITIVE));
    let at = |plan: &ExecutableModelPlan| {
        let (value, gradient, hessian) =
            observation_nll_joint_gradient_hessian(plan, subject, &[eta], solver()).unwrap();
        let fourth = conditional_nll_joint_derivatives(
            plan,
            subject,
            &[eta],
            4,
            GradingPolicy::Dense,
            solver(),
        )
        .unwrap();
        let e = gradient.len() - 1;
        assert!(value > 900.0);
        [
            observation_nll_at_eta(plan, subject, &[eta], solver()).unwrap(),
            value,
            gradient[e],
            hessian[e][e],
            fourth.value,
            fourth.d1[e],
            fourth.d2[e][e],
            fourth.d3[[e, e, e]],
        ]
    };
    for (index, (got, want)) in at(&four).iter().zip(at(&one)).enumerate() {
        close(
            *got,
            want,
            1e-7,
            &format!("four peripherals, entry {index}"),
        );
    }
}

/// Every pass of `plan` at `eta` fails with a numerical error (a caller that counts numerical
/// failures still counts it) whose message holds each of `parts`.
fn every_pass_is_refused(
    plan: &ExecutableModelPlan,
    subject: &mantra_data::SubjectEvents,
    eta: &[f64],
    solver: GenericOdeSolverPolicy,
    parts: &[&str],
) {
    let named = |pass: &str, error: mantra_model::MantraError| {
        let message = error.to_string();
        assert!(
            matches!(error, mantra_model::MantraError::Numerical(_))
                && parts.iter().all(|part| message.contains(part)),
            "{pass}: {message}"
        );
    };
    named(
        "value pass",
        observation_nll_at_eta(plan, subject, eta, solver).unwrap_err(),
    );
    named(
        "joint pass",
        observation_nll_joint_gradient_hessian(plan, subject, eta, solver).unwrap_err(),
    );
    named(
        "first-order pass",
        observation_nll_joint_gradient(plan, subject, eta, solver).unwrap_err(),
    );
    named(
        "mode pass",
        mantra_engine::conditional_nll_gradient_hessian(plan, subject, eta, solver).unwrap_err(),
    );
    named(
        "fourth-order pass",
        conditional_nll_joint_derivatives(plan, subject, eta, 4, GradingPolicy::Dense, solver)
            .unwrap_err(),
    );
}

/// A negative transfer rate lets two large terms cancel, so what the squaring leaves below the
/// range could be their rounding: an affine system with a negative off-diagonal entry is refused
/// by name on every pass.
#[test]
fn a_linear_system_with_a_negative_transfer_is_refused_below_the_range() {
    let flow = |rate: &str, state: &str| {
        json!({"op": "multiply", "args": [{"op": "individual", "id": rate},
            {"op": "state", "id": state}]})
    };
    // Central starts at zero and only `-K_i Depot` moves it, so its amount is negative; the
    // observed `Depot` underflows as `D exp(-K_i t)`.
    let mut package = compile_amount(
        "issue-454-negative",
        json!([parameter("K", K, "1/h")]),
        json!([with_effect("K", "1/h")]),
        json!({"kind": "generic_ode", "id": "PK", "compartments": ["Depot", "Central"],
            "derivatives": [
                {"op": "negate", "arg": flow("K_i", "Depot")},
                {"op": "negate", "arg": flow("K_i", "Depot")}
            ],
            "dosing": {"mode": "direct", "dose_compartment": "Depot"}}),
    );
    package["scientific_model"]["endpoints"][0]["prediction"] =
        json!({"compartment": {"id": "Depot"}});
    let plan = plan_of(&package);
    let population = into_the_depot(&[8.0], &[1.0]);
    every_pass_is_refused(
        &plan,
        &population.subjects[0],
        &[ln(930.0 / (K * 8.0))],
        solver(),
        &["issue #357", "negative transfer rate"],
    );
}

/// An integrated `generic_ode` stays refused, and every pass's refusal names issue #357, the
/// record and what the rerun does not cover: here the affine system the matrix exponential takes,
/// under a policy that asks for the integrator, from a dose of `5e-324`, the
/// smallest number there is, whose absorbed part the solver rounds to zero.
#[test]
fn an_integrated_ode_is_refused_naming_the_issue() {
    let solver = GenericOdeSolverPolicy {
        backend: mantra_model::GenericOdeBackendChoice::Integrator,
        ..GenericOdeSolverPolicy::default()
    };
    let plan = absorption_by_ode();
    let population = population(
        1,
        json!({"kind": "dose", "administration": "iv", "amount": 5e-324}),
        &[0.001],
        &[1.0],
    );
    let subject = &population.subjects[0];
    let predictions = simulate_subject(&plan, subject, &[0.0], solver).unwrap();
    assert!(predictions[0].prediction.abs() < f64::MIN_POSITIVE);
    every_pass_is_refused(
        &plan,
        subject,
        &[0.0],
        solver,
        &["issue #357", "source row 1", "integrated generic_ode"],
    );
}
