//! Issue #386: one hidden chain shared by several endpoints.
//!
//! Evidence:
//! - the forward marginal over visits equals an independent all-paths enumeration whose visit
//!   density is the bivariate normal written out directly (not the engine's correction term), with
//!   visits where one member is absent, missing or censored;
//! - the joint gradient and Hessian match finite differences over every coordinate (the chain's
//!   logits and the correlation included), and the higher-order and Hessian-vector carriers agree
//!   with them;
//! - a chain with one member scores exactly what the same `hidden_markov_likelihood` scores;
//! - ambiguous visits and unsupported declarations are refused by name;
//! - the sampler draws one path per subject, and a correlated pair with the declared correlation;
//! - decoding reports the chain once, with the enumeration's smoothed state probabilities.

#![allow(clippy::needless_range_loop)]

use mantra_data::{compile_event_document, load_event_document, SubjectEvents};
use mantra_engine::simulate::{simulate_subject_stochastic, SimulationConfig};
use mantra_engine::{
    conditional_nll, conditional_nll_adjoint_gradient, conditional_nll_joint_gradient_hessian,
    conditional_nll_joint_hessian_vector_jet, conditional_nll_joint_higher_order_derivatives,
    evaluate_subject, observation_nll_for_plan, simulate_subject,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeBackendChoice, GenericOdeSolverPolicy,
    GradingPolicy,
};
use mantra_types::math;
use serde_json::{json, Value};

const PI: f64 = -0.4;
const T_RE: f64 = -1.2;
const T_ER: f64 = -0.7;
const DROP_F: f64 = -1.5;
const RISE_P: f64 = 2.0;
const SIG_F: f64 = 0.6;
const SIG_P: f64 = 0.9;
const RHO_E: f64 = -0.33;
const RHO_R: f64 = 0.25;
const ETA: [f64; 3] = [0.15, -0.10, 0.20];

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

fn base_document() -> Value {
    serde_json::from_slice(include_bytes!(
        "../../../validation/custom_likelihood/fixtures/one_compartment_negative_binomial.model.json"
    ))
    .unwrap()
}

fn real(id: &str, value: f64) -> Value {
    json!({"id": id, "value": value, "unit": {"symbol": "1"}, "domain": "real", "role": "residual"})
}

fn positive(id: &str, value: f64) -> Value {
    json!({"id": id, "value": value, "unit": {"symbol": "1"}, "domain": "positive", "role": "residual"})
}

fn normal(shift: Value, sigma: &str) -> Value {
    json!({"kind": "distribution", "family": "normal",
        "parameters": {"mu": {"shifted": {"link": "identity", "shift": shift}},
                       "sigma": {"residual": {"id": sigma}}}})
}

fn tables() -> (Value, Value) {
    let initial = json!([{"state": "remission"},
        {"state": "exacerbation", "logit": {"residual": {"id": "PI"}}}]);
    let transitions = json!([
        {"from": "remission", "to": [{"state": "remission"},
            {"state": "exacerbation", "logit": {"residual": {"id": "T_RE"}}}]},
        {"from": "exacerbation", "to": [{"state": "remission", "logit": {"residual": {"id": "T_ER"}}},
            {"state": "exacerbation"}]}]);
    (initial, transitions)
}

fn fev_emissions() -> Value {
    json!([
        {"state": "remission", "emission": normal(json!({"constant": {"value": 0.0}}), "SIG_F")},
        {"state": "exacerbation", "emission": normal(json!({"residual": {"id": "DROP_F"}}), "SIG_F")}])
}

fn pro_emissions() -> Value {
    json!([
        {"state": "remission", "emission": normal(json!({"constant": {"value": 0.0}}), "SIG_P")},
        {"state": "exacerbation", "emission": normal(json!({"residual": {"id": "RISE_P"}}), "SIG_P")}])
}

/// The two-member document: `FEV` and `PRO` share the chain `disease`, correlated within both
/// states (a constant in remission, the fitted `RHO` in exacerbation).
fn shared_document() -> Value {
    let mut document = base_document();
    let science = &mut document["scientific_model"];
    let parameters = science["parameters"].as_array_mut().unwrap();
    parameters.retain(|p| p["role"] != "residual");
    parameters.extend([
        real("PI", PI),
        real("T_RE", T_RE),
        real("T_ER", T_ER),
        real("DROP_F", DROP_F),
        real("RISE_P", RISE_P),
        positive("SIG_F", SIG_F),
        positive("SIG_P", SIG_P),
        json!({"id": "RHO", "value": RHO_E, "unit": {"symbol": "1"},
            "domain": {"bounded": {"lower": -1.0, "upper": 1.0}}, "role": "residual"}),
    ]);
    science["endpoints"] = json!([
        {"id": "FEV", "component": "PK", "prediction": "central_concentration",
         "likelihood": {"kind": "hidden_markov_member", "chain": "disease", "emissions": fev_emissions()}},
        {"id": "PRO", "component": "PK", "prediction": "central_concentration",
         "likelihood": {"kind": "hidden_markov_member", "chain": "disease", "emissions": pro_emissions()}}]);
    let (initial, transitions) = tables();
    science["hidden_markov_chains"] = json!([{
        "id": "disease", "states": ["remission", "exacerbation"],
        "initial": initial, "transitions": transitions,
        "correlations": [{"members": ["FEV", "PRO"], "states": [
            {"state": "remission", "rho": {"constant": {"value": RHO_R}}},
            {"state": "exacerbation", "rho": {"residual": {"id": "RHO"}}}]}]}]);
    document
}

fn compile(document: &Value) -> mantra_types::Result<ExecutableModelPlan> {
    load_model_package(&serde_json::to_vec(document).unwrap())?
        .package
        .compile()
}

fn shared_plan() -> ExecutableModelPlan {
    compile(&shared_document()).unwrap()
}

/// The data term at `eta` (`conditional_nll` adds the random effects' prior to it).
fn data_term(plan: &ExecutableModelPlan, subject: &SubjectEvents, eta: &[f64]) -> f64 {
    let predictions = simulate_subject(plan, subject, eta, solver()).unwrap();
    observation_nll_for_plan(&predictions, plan).unwrap()
}

/// One record: `(time, endpoint, kind, value)`; kinds `observation`, `missing_observation`,
/// `left_censored` (value is the LLOQ).
type Row = (f64, &'static str, &'static str, f64);

fn subject_of(rows: &[Row]) -> SubjectEvents {
    subject_dosed(rows, "extravascular_dose")
}

fn subject_dosed(rows: &[Row], dose: &str) -> SubjectEvents {
    let mut records = vec![
        json!({"subject": "s1", "time": 0.0, "order": 0, "source_row": 0,
        "kind": dose, "amount": 100.0}),
    ];
    for (i, (time, endpoint, kind, value)) in rows.iter().enumerate() {
        let mut record = json!({"subject": "s1", "time": time, "order": i + 1,
            "source_row": i + 1, "endpoint": endpoint, "kind": kind});
        match *kind {
            "observation" => record["value"] = json!(value),
            "left_censored" => {
                record["kind"] = json!("censored_observation");
                record["lloq"] = json!(value);
            }
            _ => {}
        }
        records.push(record);
    }
    let document = json!({"schema_version": "mantra.events/v1alpha3",
        "units": {"time": "h", "amount": "mg", "concentration": "1"}, "records": records});
    let loaded = load_event_document(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .document;
    compile_event_document(&loaded).unwrap().subjects.remove(0)
}

/// Visits with an absent member, a missing record, a censored record alone and full pairs.
const ROWS: [Row; 12] = [
    (1.0, "FEV", "observation", 4.1),
    (1.0, "PRO", "observation", 5.0),
    (2.0, "FEV", "observation", 2.2),
    (4.0, "FEV", "observation", 1.9),
    (4.0, "PRO", "observation", 6.4),
    (8.0, "PRO", "observation", 3.3),
    (12.0, "FEV", "missing_observation", 0.0),
    (12.0, "PRO", "observation", 2.6),
    (16.0, "PRO", "left_censored", 1.5),
    (24.0, "FEV", "observation", 0.4),
    (24.0, "PRO", "observation", 1.1),
    (30.0, "FEV", "observation", -0.6),
];

/// What the oracle sees of a record.
#[derive(Clone, Copy)]
enum Seen {
    Value(f64),
    Below(f64),
}

/// The all-paths oracle, written from the parameter values alone. Member 0 is `FEV`, 1 `PRO`.
struct Oracle {
    shifts: [[f64; 2]; 2],
    sigmas: [f64; 2],
    rho: [f64; 2],
}

fn softmax(logits: &[f64]) -> Vec<f64> {
    let z: f64 = logits.iter().map(|l| math::exp(*l)).sum();
    logits.iter().map(|l| math::exp(*l) / z).collect()
}

fn normal_density(y: f64, mu: f64, sigma: f64) -> f64 {
    let z = (y - mu) / sigma;
    math::exp(-0.5 * z * z) / (sigma * (2.0 * std::f64::consts::PI).sqrt())
}

fn normal_cdf(y: f64, mu: f64, sigma: f64) -> f64 {
    0.5 * (1.0 + mantra_model::special::erf((y - mu) / (sigma * std::f64::consts::SQRT_2)))
}

impl Oracle {
    fn new() -> Self {
        Self {
            shifts: [[0.0, DROP_F], [0.0, RISE_P]],
            sigmas: [SIG_F, SIG_P],
            rho: [RHO_R, RHO_E],
        }
    }

    fn mass(&self, member: usize, state: usize, prediction: f64, seen: Seen) -> f64 {
        let mu = prediction + self.shifts[member][state];
        match seen {
            Seen::Value(y) => normal_density(y, mu, self.sigmas[member]),
            Seen::Below(l) => normal_cdf(l, mu, self.sigmas[member]),
        }
    }

    /// The density of a visit in `state`: the bivariate normal of a fully observed pair, written
    /// out, and otherwise the product of the present records' margins.
    fn visit(&self, state: usize, entries: &[(usize, Seen, f64)]) -> f64 {
        if let [(a, Seen::Value(ya), pa), (b, Seen::Value(yb), pb)] = entries {
            let (sa, sb) = (self.sigmas[*a], self.sigmas[*b]);
            let za = (ya - pa - self.shifts[*a][state]) / sa;
            let zb = (yb - pb - self.shifts[*b][state]) / sb;
            let rho = self.rho[state];
            let q = (za * za - 2.0 * rho * za * zb + zb * zb) / (1.0 - rho * rho);
            return math::exp(-0.5 * q)
                / (2.0 * std::f64::consts::PI * sa * sb * (1.0 - rho * rho).sqrt());
        }
        entries
            .iter()
            .map(|(member, seen, prediction)| self.mass(*member, state, *prediction, *seen))
            .product()
    }

    /// Every path over `visits` with its joint mass.
    fn paths(&self, visits: &[Vec<(usize, Seen, f64)>]) -> Vec<(Vec<usize>, f64)> {
        let initial = softmax(&[0.0, PI]);
        let rows = [softmax(&[0.0, T_RE]), softmax(&[T_ER, 0.0])];
        let t = visits.len();
        let mut out = Vec::new();
        for code in 0..(1usize << t) {
            let path: Vec<usize> = (0..t).map(|i| (code >> i) & 1).collect();
            let mut p = initial[path[0]];
            for i in 1..t {
                p *= rows[path[i - 1]][path[i]];
            }
            for i in 0..t {
                p *= self.visit(path[i], &visits[i]);
            }
            out.push((path, p));
        }
        out
    }

    fn nll(&self, visits: &[Vec<(usize, Seen, f64)>]) -> f64 {
        -math::ln(self.paths(visits).iter().map(|(_, p)| p).sum::<f64>())
    }
}

/// One visit as the oracle sees it: `(member, what was seen, prediction)` per present record.
type OracleVisit = Vec<(usize, Seen, f64)>;

/// The oracle's visits of `rows` at `eta`: the structural predictions from the engine, grouped by
/// time by the oracle itself.
fn oracle_visits(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    rows: &[Row],
    eta: &[f64],
) -> Vec<Vec<(usize, Seen, f64)>> {
    let predictions = simulate_subject(plan, subject, eta, solver()).unwrap();
    let mut visits: Vec<(f64, OracleVisit)> = Vec::new();
    for (i, (time, endpoint, kind, value)) in rows.iter().enumerate() {
        let seen = match *kind {
            "observation" => Seen::Value(*value),
            "left_censored" => Seen::Below(*value),
            _ => continue,
        };
        let prediction = predictions
            .iter()
            .find(|p| p.source_row == i + 1)
            .unwrap()
            .prediction;
        let member = usize::from(*endpoint == "PRO");
        match visits.last_mut() {
            Some((t, entries)) if *t == *time => entries.push((member, seen, prediction)),
            _ => visits.push((*time, vec![(member, seen, prediction)])),
        }
    }
    visits.into_iter().map(|(_, entries)| entries).collect()
}

#[test]
fn the_forward_marginal_over_visits_equals_the_bivariate_enumeration() {
    let plan = shared_plan();
    let subject = subject_of(&ROWS);
    let oracle = Oracle::new();
    for eta in [ETA, [0.0; 3], [-0.3, 0.25, -0.1]] {
        let engine = data_term(&plan, &subject, &eta);
        let visits = oracle_visits(&plan, &subject, &ROWS, &eta);
        assert_eq!(visits.len(), 8);
        let expected = oracle.nll(&visits);
        assert!(
            (engine - expected).abs() < 1e-10 * (1.0 + expected.abs()),
            "engine {engine} oracle {expected}"
        );
    }
    // Without the correlation the pair is independent: a decisively different value, so the
    // bivariate term is not a no-op.
    let mut independent = Oracle::new();
    independent.rho = [0.0, 0.0];
    let visits = oracle_visits(&plan, &subject, &ROWS, &ETA);
    let engine = data_term(&plan, &subject, &ETA);
    assert!((engine - independent.nll(&visits)).abs() > 1e-2);
}

fn base_point(plan: &ExecutableModelPlan) -> Vec<f64> {
    let mut x = plan.fixed_log_coordinates();
    x.extend(plan.residual_log_coordinates());
    x.extend(ETA);
    x
}

fn at(plan: &ExecutableModelPlan, x: &[f64]) -> (ExecutableModelPlan, Vec<f64>) {
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_count();
    let moved = plan
        .with_fixed_log_coordinates(&x[..p])
        .unwrap()
        .with_residual_log_coordinates(&x[p..p + r])
        .unwrap();
    (moved, x[p + r..].to_vec())
}

#[test]
fn the_joint_derivatives_match_finite_differences_over_every_coordinate() {
    let plan = shared_plan();
    let subject = subject_of(&ROWS);
    // The chain's own parameters follow both members' in the residual layout.
    let ids: Vec<String> = plan
        .residual_parameter_ids()
        .iter()
        .map(|id| id.0.clone())
        .collect();
    assert_eq!(
        ids,
        ["SIG_F", "DROP_F", "SIG_P", "RISE_P", "PI", "T_RE", "T_ER", "RHO"]
    );
    let x = base_point(&plan);
    let n = x.len();
    let objective = |y: &[f64]| {
        let (moved, eta) = at(&plan, y);
        conditional_nll(&moved, &subject, &eta, solver()).unwrap()
    };
    let (moved, eta) = at(&plan, &x);
    let (value, gradient, hessian) =
        conditional_nll_joint_gradient_hessian(&moved, &subject, &eta, solver()).unwrap();
    assert!((value - objective(&x)).abs() < 1e-12 * (1.0 + value.abs()));
    let shifted = |i: usize, hi: f64, j: usize, hj: f64| {
        let mut y = x.clone();
        y[i] += hi;
        y[j] += hj;
        objective(&y)
    };
    let h = 1e-5;
    for i in 0..n {
        let fd = (shifted(i, h, i, 0.0) - shifted(i, -h, i, 0.0)) / (2.0 * h);
        assert!(
            (fd - gradient[i]).abs() < 2e-6 * (1.0 + fd.abs()),
            "gradient[{i}] fd {fd} ad {}",
            gradient[i]
        );
    }
    let h = 1e-4;
    for i in 0..n {
        for j in 0..=i {
            let fd = (shifted(i, h, j, h) - shifted(i, h, j, -h) - shifted(i, -h, j, h)
                + shifted(i, -h, j, -h))
                / (4.0 * h * h);
            assert!(
                (fd - hessian[i][j]).abs() < 2e-4 * (1.0 + fd.abs()),
                "hessian[{i}][{j}] fd {fd} ad {}",
                hessian[i][j]
            );
        }
    }
    // The higher-order carrier's low orders, and the Hessian-vector jet, agree.
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_count();
    let higher = conditional_nll_joint_higher_order_derivatives(
        &moved,
        &subject,
        &eta,
        GradingPolicy::Dense,
        solver(),
    )
    .unwrap();
    for i in 0..p + r {
        assert!(
            (higher.d1[i] - gradient[i]).abs() < 1e-10 * (1.0 + gradient[i].abs()),
            "d1[{i}]"
        );
        for j in 0..p + r {
            assert!(
                (higher.d2[i][j] - hessian[i][j]).abs() < 1e-9 * (1.0 + hessian[i][j].abs()),
                "d2[{i}][{j}]"
            );
        }
    }
    let direction: Vec<f64> = (0..p + r).map(|i| 0.3 - 0.07 * i as f64).collect();
    let jet =
        conditional_nll_joint_hessian_vector_jet(&moved, &subject, &eta, &direction, solver())
            .unwrap();
    for i in 0..ETA.len() {
        let contracted: f64 = (0..p + r)
            .map(|a| direction[a] * hessian[p + r + i][a])
            .sum();
        assert!(
            (jet.d2[p + r + i][n] - contracted).abs() < 1e-9 * (1.0 + contracted.abs()),
            "jet d2[eta {i}][t] {} vs {contracted}",
            jet.d2[p + r + i][n]
        );
    }
}

#[test]
fn a_chain_with_one_member_scores_what_the_endpoint_chain_scores() {
    // The same chain once as the endpoint's own likelihood and once as a one-member shared chain.
    let mut own = base_document();
    let mut shared = base_document();
    let residuals = [
        real("PI", PI),
        real("T_RE", T_RE),
        real("T_ER", T_ER),
        real("DROP_F", DROP_F),
        positive("SIG_F", SIG_F),
    ];
    let (initial, transitions) = tables();
    for document in [&mut own, &mut shared] {
        let parameters = document["scientific_model"]["parameters"]
            .as_array_mut()
            .unwrap();
        parameters.retain(|p| p["role"] != "residual");
        parameters.extend(residuals.clone());
    }
    let states: Vec<Value> = fev_emissions()
        .as_array()
        .unwrap()
        .iter()
        .map(|e| json!({"id": e["state"], "emission": e["emission"]}))
        .collect();
    own["scientific_model"]["endpoints"][0]["likelihood"] = json!({
        "kind": "hidden_markov_likelihood", "states": states,
        "initial": initial, "transitions": transitions});
    shared["scientific_model"]["endpoints"][0]["likelihood"] =
        json!({"kind": "hidden_markov_member", "chain": "disease", "emissions": fev_emissions()});
    shared["scientific_model"]["hidden_markov_chains"] = json!([{
        "id": "disease", "states": ["remission", "exacerbation"],
        "initial": initial, "transitions": transitions}]);
    let own = compile(&own).unwrap();
    let shared = compile(&shared).unwrap();
    let rows: Vec<Row> = ROWS
        .iter()
        .filter(|row| row.1 == "FEV")
        .map(|&(time, _, kind, value)| (time, "DV", kind, value))
        .collect();
    let subject = subject_of(&rows);
    for eta in [ETA, [0.0; 3]] {
        let a = conditional_nll(&own, &subject, &eta, solver()).unwrap();
        let b = conditional_nll(&shared, &subject, &eta, solver()).unwrap();
        assert!((a - b).abs() < 1e-12 * (1.0 + a.abs()), "{a} vs {b}");
    }
    // The gradients agree once the residual coordinates are matched by id (the chain's own
    // parameters follow the endpoint's in the shared plan).
    let (_, ga, _) =
        conditional_nll_joint_gradient_hessian(&own, &subject, &ETA, solver()).unwrap();
    let (_, gb, _) =
        conditional_nll_joint_gradient_hessian(&shared, &subject, &ETA, solver()).unwrap();
    let p = own.fixed_parameter_ids.len();
    let ids_a = own.residual_parameter_ids();
    let ids_b = shared.residual_parameter_ids();
    assert_eq!(ids_a.len(), ids_b.len());
    for (i, id) in ids_a.iter().enumerate() {
        let j = ids_b.iter().position(|other| other == id).unwrap();
        assert!(
            (ga[p + i] - gb[p + j]).abs() < 1e-10 * (1.0 + ga[p + i].abs()),
            "{}",
            id.0
        );
    }
    let r = ids_a.len();
    for k in (0..p).chain(p + r..ga.len()) {
        assert!((ga[k] - gb[k]).abs() < 1e-10 * (1.0 + ga[k].abs()), "{k}");
    }
}

fn refusal(document: &Value) -> String {
    compile(document).unwrap_err().to_string()
}

#[test]
fn ambiguous_visits_and_unsupported_declarations_are_refused_by_name() {
    let plan = shared_plan();
    // Two records of one member at one time.
    let twice = subject_of(&[
        (1.0, "FEV", "observation", 1.0),
        (1.0, "FEV", "observation", 1.2),
    ]);
    let error = conditional_nll(&plan, &twice, &ETA, solver())
        .unwrap_err()
        .to_string();
    assert!(error.contains("two scored records at time 1"), "{error}");
    // A censored record of a correlated member whose partner is observed at the same visit.
    let censored_pair = subject_of(&[
        (1.0, "FEV", "left_censored", 1.0),
        (1.0, "PRO", "observation", 3.0),
    ]);
    let error = conditional_nll(&plan, &censored_pair, &ETA, solver())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("censored record of a correlated member"),
        "{error}"
    );

    // A correlation with a non-normal member.
    let mut document = shared_document();
    document["scientific_model"]["endpoints"][1]["likelihood"]["emissions"][1]["emission"] = json!({
        "kind": "distribution", "family": "poisson",
        "parameters": {"lambda": {"shifted": {"link": "log", "shift": {"constant": {"value": 0.0}}}}}});
    // (Here also a mix of a discrete and a continuous emission in one member, refused first.)
    let error = refusal(&document);
    assert!(error.contains("discrete and continuous"), "{error}");
    let mut document = shared_document();
    for state in 0..2 {
        document["scientific_model"]["endpoints"][1]["likelihood"]["emissions"][state]
            ["emission"] = json!({"kind": "distribution", "family": "lognormal",
                "parameters": {"mu": {"shifted": {"link": "identity",
                    "shift": {"constant": {"value": 0.0}}}},
                               "sigma": {"residual": {"id": "SIG_P"}}}});
    }
    let error = refusal(&document);
    assert!(error.contains("normal"), "{error}");
    // A correlation parameter whose domain is not within [-1, 1].
    let mut document = shared_document();
    let parameters = document["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap();
    let rho = parameters.iter_mut().find(|p| p["id"] == "RHO").unwrap();
    rho["domain"] = json!("real");
    let error = refusal(&document);
    assert!(error.contains("RHO"), "{error}");
    // A member of an undeclared chain, and a chain no endpoint joins.
    let mut document = shared_document();
    document["scientific_model"]["endpoints"][1]["likelihood"]["chain"] = json!("other");
    let error = refusal(&document);
    assert!(error.contains("other"), "{error}");
    let mut document = shared_document();
    let mut lonely = document["scientific_model"]["hidden_markov_chains"][0].clone();
    lonely["id"] = json!("lonely");
    lonely["correlations"] = json!([]);
    document["scientific_model"]["hidden_markov_chains"]
        .as_array_mut()
        .unwrap()
        .push(lonely);
    let error = refusal(&document);
    assert!(error.contains("lonely"), "{error}");
    // A member that names a state twice and misses another.
    let mut document = shared_document();
    document["scientific_model"]["endpoints"][0]["likelihood"]["emissions"][1]["state"] =
        json!("remission");
    let error = refusal(&document);
    assert!(error.contains("remission"), "{error}");
}

#[test]
fn the_sampler_draws_one_path_and_the_declared_correlation() {
    let plan = shared_plan();
    let rows: Vec<Row> = (1..=6)
        .flat_map(|i| {
            let t = 4.0 * i as f64;
            [
                (t, "FEV", "observation", 0.0),
                (t, "PRO", "observation", 0.0),
            ]
        })
        .collect();
    let template = subject_of(&rows);
    let replicates = 4000;
    let config = SimulationConfig {
        seed: 20_261_210,
        replicates,
        with_random_effects: false,
        ..SimulationConfig::default()
    };
    // Standardized residuals of each pair, by the state that emitted it.
    let mut pairs: [Vec<(f64, f64)>; 2] = [Vec::new(), Vec::new()];
    let shifts = [[0.0, DROP_F], [0.0, RISE_P]];
    for replicate in 0..replicates {
        let records = simulate_subject_stochastic(&plan, &template, replicate, &config).unwrap();
        let scored: Vec<_> = records
            .iter()
            .filter(|r| r.hidden_state.is_some())
            .collect();
        assert_eq!(scored.len(), 12);
        for pair in scored.chunks(2) {
            let [a, b] = pair else { unreachable!() };
            assert_eq!(a.time, b.time);
            // One path: both members of a visit carry the same state.
            assert_eq!(a.hidden_state, b.hidden_state);
            let state = usize::from(a.hidden_state.as_ref().unwrap().0 == "exacerbation");
            let (fev, pro) = if a.endpoint.as_ref().unwrap().0 == "FEV" {
                (a, b)
            } else {
                (b, a)
            };
            let za =
                (fev.simulated_observation.unwrap() - fev.prediction - shifts[0][state]) / SIG_F;
            let zb =
                (pro.simulated_observation.unwrap() - pro.prediction - shifts[1][state]) / SIG_P;
            pairs[state].push((za, zb));
        }
    }
    for (state, expected) in [(0, RHO_R), (1, RHO_E)] {
        let n = pairs[state].len() as f64;
        assert!(n > 2000.0, "state {state} drew {n} pairs");
        let (mut saa, mut sbb, mut sab, mut sa, mut sb) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for (a, b) in &pairs[state] {
            sa += a;
            sb += b;
            saa += a * a;
            sbb += b * b;
            sab += a * b;
        }
        let (ma, mb) = (sa / n, sb / n);
        let correlation =
            (sab / n - ma * mb) / ((saa / n - ma * ma).sqrt() * (sbb / n - mb * mb).sqrt());
        // Each margin is standard normal, and the correlation is the declared one (its standard
        // error is about (1 - rho^2) / sqrt(n) < 0.02).
        assert!(
            ma.abs() < 0.08 && mb.abs() < 0.08,
            "state {state} means {ma} {mb}"
        );
        assert!(
            (saa / n - 1.0).abs() < 0.1 && (sbb / n - 1.0).abs() < 0.1,
            "state {state} variances"
        );
        assert!(
            (correlation - expected).abs() < 0.07,
            "state {state}: correlation {correlation}, declared {expected}"
        );
    }
}

#[test]
fn decoding_reports_the_chain_once_with_the_enumerated_smoothed_probabilities() {
    use mantra_engine::hidden_markov_decoding::decode_subject;
    let plan = shared_plan();
    let subject = subject_of(&ROWS);
    let decoded = decode_subject(&plan, &subject, &ETA, solver(), 7).unwrap();
    assert_eq!(decoded.len(), 1, "one decoding for the shared chain");
    let (key, decoding) = &decoded[0];
    assert_eq!(*key, plan.endpoints.len());
    let visits = oracle_visits(&plan, &subject, &ROWS, &ETA);
    let oracle = Oracle::new();
    assert!((decoding.negative_log_likelihood - oracle.nll(&visits)).abs() < 1e-9);
    let paths = oracle.paths(&visits);
    let total: f64 = paths.iter().map(|(_, p)| p).sum();
    // Every scored record carries its visit's smoothed probabilities and its endpoint.
    let mut visit = 0;
    let mut previous_time = None;
    for record in &decoding.records {
        if previous_time.is_some_and(|t| t != record.time) {
            visit += 1;
        }
        previous_time = Some(record.time);
        let exacerbation: f64 = paths
            .iter()
            .filter(|(path, _)| path[visit] == 1)
            .map(|(_, p)| p)
            .sum::<f64>()
            / total;
        assert!(
            (record.smoothed[1] - exacerbation).abs() < 1e-9,
            "record at {}: {} vs {exacerbation}",
            record.time,
            record.smoothed[1]
        );
        assert!(record.endpoint.is_some());
    }
    assert_eq!(visit + 1, visits.len());
    assert_eq!(decoding.records.len(), 11);
}

#[test]
fn the_objective_decomposition_is_unavailable_by_name() {
    use mantra_engine::objective_decomposition::{DecompositionStatus, UnavailableReason};
    let plan = shared_plan();
    let subject = subject_of(&ROWS);
    let evaluation =
        evaluate_subject(&plan, &subject, &mantra_model::RuntimePolicy::default()).unwrap();
    let decomposition = evaluation.objective_decomposition.as_deref().unwrap();
    let DecompositionStatus::Unavailable { reason, detail } = &decomposition.status else {
        panic!("a shared chain's objective has no endpoint terms");
    };
    assert_eq!(*reason, UnavailableReason::SharedHiddenChain);
    assert!(
        detail.contains("disease") && detail.contains("FEV, PRO"),
        "{detail}"
    );
    // The objective itself is still there.
    assert!(decomposition.objective_nll.is_finite());
}

/// The checkpointed adjoint integrates a compartment, so it is checked on an authored `generic_ode`
/// whose shared chain has an expression logit over a fixed effect and the clearance's random effect
/// (issue #385 with #386): its seed carries the visits' prediction cotangents, the chain's residual
/// coordinates and the logit's state cotangent.
#[test]
fn the_adjoint_gradient_is_the_joint_gradient_on_an_integrated_shared_chain() {
    let mut document = shared_document();
    let science = &mut document["scientific_model"];
    science["parameters"] = json!([
        {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
        {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
        {"id": "TRE", "value": 1.2, "unit": {"symbol": "1"}, "domain": "positive", "role": "structural"},
        real("PI", PI), real("T_ER", T_ER), real("DROP_F", DROP_F), real("RISE_P", RISE_P),
        positive("SIG_F", SIG_F), positive("SIG_P", SIG_P),
        {"id": "RHO", "value": RHO_E, "unit": {"symbol": "1"},
         "domain": {"bounded": {"lower": -1.0, "upper": 1.0}}, "role": "residual"}]);
    science["random_effects"] =
        json!([{"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]}]);
    science["individual_parameters"] = json!([
        {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
            {"op": "fixed", "id": "CL"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
        {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}]);
    science["components"] = json!([{"kind": "generic_ode", "id": "PK", "compartments": ["Central"],
        "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
            {"op": "divide", "numerator": {"op": "individual", "id": "CL_i"},
             "denominator": {"op": "individual", "id": "V_i"}},
            {"op": "state", "id": "Central"}]}}],
        "dosing": {"mode": "direct", "dose_compartment": "Central"}}]);
    for endpoint in science["endpoints"].as_array_mut().unwrap() {
        endpoint["prediction"] = json!({"compartment": {"id": "Central"}});
    }
    science["hidden_markov_chains"][0]["transitions"][0]["to"][1]["logit"] = json!({
        "expression": {"op": "add", "args": [
            {"op": "negate", "arg": {"op": "fixed", "id": "TRE"}},
            {"op": "multiply", "args": [{"op": "constant", "value": 2.0},
                {"op": "random_effect", "id": "ETA_CL"}]}]}});
    let plan = compile(&document).unwrap();
    let rows: Vec<Row> = ROWS
        .iter()
        .map(|&(time, endpoint, kind, value)| (time, endpoint, kind, value * 4.0))
        .collect();
    let subject = subject_dosed(&rows, "bolus_dose");
    let mut integrator = GenericOdeSolverPolicy {
        backend: GenericOdeBackendChoice::Integrator,
        ..GenericOdeSolverPolicy::default()
    };
    // Tight, so the adjoint and the forward sensitivities agree to the integrator's error.
    integrator.tolerances.rtol = 1e-10;
    integrator.tolerances.atol = 1e-12;
    let eta = [0.2];
    let (_, gradient, _) =
        conditional_nll_joint_gradient_hessian(&plan, &subject, &eta, integrator).unwrap();
    let adjoint = conditional_nll_adjoint_gradient(&plan, &subject, &eta, integrator).unwrap();
    assert_eq!(adjoint.len(), gradient.len());
    let tre = plan
        .fixed_parameter_ids
        .iter()
        .position(|f| f.0 == "TRE")
        .unwrap();
    assert!(gradient[tre].abs() > 1e-3, "TRE gradient {}", gradient[tre]);
    for i in 0..gradient.len() {
        assert!(
            (adjoint[i] - gradient[i]).abs() < 1e-5 * (1.0 + gradient[i].abs()),
            "adjoint [{i}] {} vs {}",
            adjoint[i],
            gradient[i]
        );
    }
    // And the joint gradient is the objective's (central differences, matrix exponential).
    let x = {
        let mut x = plan.fixed_log_coordinates();
        x.extend(plan.residual_log_coordinates());
        x.extend(eta);
        x
    };
    let (_, exact, _) =
        conditional_nll_joint_gradient_hessian(&plan, &subject, &eta, solver()).unwrap();
    let h = 1e-5;
    for i in 0..x.len() {
        let mut up = x.clone();
        let mut down = x.clone();
        up[i] += h;
        down[i] -= h;
        let value = |y: &[f64]| {
            let (moved, eta) = at(&plan, y);
            conditional_nll(&moved, &subject, &eta, solver()).unwrap()
        };
        let fd = (value(&up) - value(&down)) / (2.0 * h);
        assert!(
            (fd - exact[i]).abs() < 2e-6 * (1.0 + fd.abs()),
            "gradient[{i}] fd {fd} ad {}",
            exact[i]
        );
    }
}
