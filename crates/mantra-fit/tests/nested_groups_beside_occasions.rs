//! Issue #512: group tiers nested in one another beside an occasion block. The references are the
//! marginal law of a linear Gaussian hierarchy, whose design is written here by hand and whose
//! density is `mantra-reference`'s; the group chain with no occasion effect; and the single-level
//! form of a group's unit, which shares no evaluator with the joint mode search.

#[path = "support/group_chain.rs"]
mod chain;

use std::collections::BTreeMap;

use mantra_data::{
    CovariateDeclaration, DeclaredValueType, DoseAdministration, EventDeclarations, EventKind,
    EventRecord, MissingnessDeclaration, SegmentedPopulation, SeriesValue, SubjectEvents,
};
use mantra_engine::group_diagnostics::GroupOccasionDiagnosticsRequest;
use mantra_engine::group_occasion_population::{
    evaluate_population_group_occasion_aware, GroupOccasionPopulationSettings,
};
use mantra_engine::{
    simulate_population_occasion_aware_stochastic, DiagnosticsConfig, SimulationConfig,
};
use mantra_fit::expectation_maximization::single_level_form;
use mantra_fit::group_occasion_fit::{fit_trust_region_group_occasion, GroupOccasionFitConfig};
use mantra_fit::group_occasion_uncertainty::{
    estimate_group_occasion_parameter_uncertainty, GroupOccasionParameterUncertaintyRequest,
};
use mantra_fit::FitConfig;
use mantra_information::{
    group_occasion_expected_information_blocks_cached, group_occasion_model_at_theta,
    group_occasion_theta_coordinates, population_group_chain_laplace_nll_closure,
    population_group_occasion_laplace_nll_closure,
    population_laplace_nll_implicit_function_theorem_closure,
};
use mantra_model::{ExecutableModelPlan, ModelPackage, RuntimePolicy};
use mantra_reference::marginal_likelihood::reference_gaussian_marginal_loglik;
use mantra_types::{math, SubjectId};
use serde_json::{json, Value};

type Matrix = Vec<Vec<f64>>;

fn policy(threads: usize) -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-10,
        eta_max_iterations: 100,
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    }
}

/// `dA/dt = RATE + ETA + KAPPA_OCC + KAPPA_SITE + KAPPA_STUDY`, `A(0) = BASE + KAPPA_SITE_BASE`: a
/// site has two correlated effects and a study one, so an effect read at another tier's place, or
/// at another site's, changes the law.
fn linear_package() -> ModelPackage {
    let random = |id: &str| json!({"op": "random_effect", "id": id});
    let package = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "nested-groups-beside-occasions",
            "parameters": [
                {"id": "RATE", "value": 0.5, "unit": {"symbol": "mg/h"}, "domain": "real", "role": "structural"},
                {"id": "BASE", "value": 30.0, "unit": {"symbol": "mg"}, "domain": "real", "role": "structural"},
                {"id": "SIGMA", "value": 1.2, "unit": {"symbol": "mg"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_RATE"], "covariance": [[0.05]]},
                {"id": "IOV", "effects": ["KAPPA_OCC"], "covariance": [[0.03]],
                 "level": {"occasion": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                           "before_first_boundary": "join_first"}}},
                {"id": "IOG_SITE", "effects": ["KAPPA_SITE", "KAPPA_SITE_BASE"],
                 "covariance": [[0.06, 0.1], [0.1, 2.0]],
                 "level": {"group": {"covariate": "SITE", "parent": "STUDY"}}},
                {"id": "IOG_STUDY", "effects": ["KAPPA_STUDY"], "covariance": [[0.12]],
                 "level": {"group": {"covariate": "STUDY"}}}
            ],
            "individual_parameters": [
                {"id": "RATE_i", "unit": {"symbol": "mg/h"}, "expression": {"op": "add", "args": [
                    {"op": "fixed", "id": "RATE"}, random("ETA_RATE"), random("KAPPA_OCC"),
                    random("KAPPA_SITE"), random("KAPPA_STUDY")]}},
                {"id": "BASE_i", "unit": {"symbol": "mg"}, "expression": {"op": "add", "args": [
                    {"op": "fixed", "id": "BASE"}, random("KAPPA_SITE_BASE")]}}
            ],
            "components": [
                {"kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                 "derivatives": [{"op": "individual", "id": "RATE_i"}],
                 "initial_state": {"Central": {"source": "individual", "id": "BASE_i"}},
                 "dosing": {"mode": "direct", "dose_compartment": "Central"}}
            ],
            "endpoints": [
                {"id": "DV", "component": "PK", "prediction": {"compartment": {"id": "Central"}},
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}
            ]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    load(&package)
}

fn load(package: &Value) -> ModelPackage {
    mantra_model::load_model_package(&serde_json::to_vec(package).unwrap())
        .unwrap()
        .package
}

/// A subject: its id, site, study and how many doses it has.
type Member = (String, String, String, usize);

/// Unequal groups, a study of one site, and subjects in no group's order.
fn few() -> Vec<Member> {
    [
        ("p1", "S3", "B", 2),
        ("p2", "S1", "A", 3),
        ("p3", "S2", "A", 1),
        ("p4", "S1", "A", 2),
        ("p5", "S4", "C", 3),
        ("p6", "S5", "C", 2),
        ("p7", "S3", "B", 3),
        ("p8", "S2", "A", 2),
        ("p9", "S5", "C", 1),
    ]
    .map(|(id, site, study, doses)| (id.into(), site.into(), study.into(), doses))
    .to_vec()
}

/// Eight studies of two or three sites of three subjects: enough groups at each tier for every
/// variance's estimate to be inside its range.
fn many() -> Vec<Member> {
    let mut members = Vec::new();
    for study in 0..8 {
        for site in 0..2 + study % 2 {
            for subject in 0..3 {
                members.push((
                    format!("t{study}s{site}p{subject}"),
                    format!("T{study}S{site}"),
                    format!("T{study}"),
                    2 + (site + subject) % 2,
                ));
            }
        }
    }
    members
}

/// The distinct labels `of` gives, in the order first met.
fn labels(members: &[Member], of: impl Fn(&Member) -> &String) -> Vec<String> {
    let mut found: Vec<String> = Vec::new();
    for member in members {
        if !found.contains(of(member)) {
            found.push(of(member).clone());
        }
    }
    found
}

const OFFSETS: [f64; 2] = [6.0, 20.0];

struct Rng(u64);
impl Rng {
    fn normal(&mut self) -> f64 {
        let mut next = || {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1_u64 << 53) as f64
        };
        let (u, v) = (next().max(1e-12), next());
        (-2.0 * math::ln(u)).sqrt() * math::cos(2.0 * std::f64::consts::PI * v)
    }
}

fn population(members: &[Member]) -> SegmentedPopulation {
    let mut rng = Rng(0x5EED_0512);
    let mut effects: BTreeMap<String, [f64; 2]> = BTreeMap::new();
    let mut subjects = Vec::new();
    for (id, site, study, doses) in members {
        let doses = *doses;
        let mut draw = |key: String, sd: [f64; 2]| {
            *effects
                .entry(key)
                .or_insert_with(|| [sd[0] * rng.normal(), sd[1] * rng.normal()])
        };
        let of_study = draw(format!("study {study}"), [0.35, 0.0])[0];
        let of_site = draw(format!("site {site}"), [0.25, 1.4]);
        let eta = draw(format!("subject {id}"), [0.22, 0.0])[0];
        let occasions: Vec<f64> = (0..doses).map(|_| 0.17 * rng.normal()).collect();
        let mut events = Vec::new();
        let mut push = |time: f64, event: EventKind| {
            events.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId(id.clone()),
                time,
                order: Some(events.len() as i32),
                source_row: events.len(),
                event,
            })
        };
        for (covariate, level) in [("SITE", site), ("STUDY", study)] {
            push(
                0.0,
                EventKind::CovariateValue {
                    covariate: covariate.into(),
                    value: Some(SeriesValue::Level(level.clone())),
                    missing: None,
                },
            );
        }
        for dose in 0..doses {
            let at = 24.0 * dose as f64;
            push(
                at,
                EventKind::Dose {
                    administration: DoseAdministration::Iv,
                    amount: Some(5.0),
                    rate: None,
                    duration: None,
                    lag: None,
                    bioavailability: None,
                    tags: Default::default(),
                },
            );
            for offset in OFFSETS {
                let t = at + offset;
                let drift: f64 = (0..doses)
                    .map(|k| occasions[k] * time_in_occasion(t, k, doses))
                    .sum();
                let value = 30.0
                    + of_site[1]
                    + 5.0 * (dose + 1) as f64
                    + (0.5 + eta + of_site[0] + of_study) * t
                    + drift
                    + 1.2 * rng.normal();
                push(t, EventKind::Observation { value });
            }
        }
        subjects.push(SubjectEvents {
            subject: SubjectId(id.clone()),
            events,
        });
    }
    let covariate = |id: &str, levels: Vec<String>| CovariateDeclaration {
        id: id.into(),
        value: DeclaredValueType::Categorical { levels },
        missingness: MissingnessDeclaration::Forbidden,
    };
    SegmentedPopulation {
        total_records: subjects.iter().map(|s| s.events.len()).sum(),
        subjects,
        declarations: EventDeclarations {
            covariates: vec![
                covariate("SITE", labels(members, |member| &member.1)),
                covariate("STUDY", labels(members, |member| &member.2)),
            ],
            ..EventDeclarations::default()
        },
    }
}

/// How long of `[0, t]` occasion `k` of a subject with `doses` doses 24 h apart is in force.
fn time_in_occasion(t: f64, k: usize, doses: usize) -> f64 {
    let start = 24.0 * k as f64;
    let end = if k + 1 == doses {
        f64::INFINITY
    } else {
        start + 24.0
    };
    (t.min(end) - start).max(0.0)
}

/// A scalar record: whose it is, when, and its value.
struct Record {
    member: Member,
    time: f64,
    value: f64,
}

/// Each study's records, in the population's order.
fn by_study(members: &[Member], population: &SegmentedPopulation) -> Vec<Vec<Record>> {
    labels(members, |member| &member.2)
        .iter()
        .map(|study| {
            let mut records = Vec::new();
            for (member, subject) in members.iter().zip(&population.subjects) {
                assert_eq!(member.0, subject.subject.0);
                for event in subject.events.iter().filter(|_| member.2 == *study) {
                    if let EventKind::Observation { value } = event.event {
                        records.push(Record {
                            member: member.clone(),
                            time: event.time,
                            value,
                        });
                    }
                }
            }
            records
        })
        .collect()
}

/// One study's mean, design and latent covariance, written from the model's equations: one study
/// effect, two effects a site, one a subject and one an occasion.
fn law(plan: &ExecutableModelPlan, records: &[Record]) -> (Vec<f64>, Matrix, Matrix) {
    let value = |id: &str| {
        (plan.model.parameters.iter())
            .find(|parameter| parameter.id.0 == id)
            .unwrap()
            .value
    };
    let block = |covariate: &str| {
        &(plan.group_chain.iter())
            .find(|tier| tier.covariate.0 == covariate)
            .unwrap()
            .sigma_group
    };
    let members: Vec<Member> = records.iter().map(|record| record.member.clone()).collect();
    let sites = labels(&members, |member| &member.1);
    let ids = labels(&members, |member| &member.0);
    let subjects = 1 + 2 * sites.len();
    let width = subjects + 4 * ids.len();
    let mut g = vec![vec![0.0; width]; width];
    g[0][0] = block("STUDY")[0][0];
    for s in 0..sites.len() {
        for a in 0..2 {
            for b in 0..2 {
                g[1 + 2 * s + a][1 + 2 * s + b] = block("SITE")[a][b];
            }
        }
    }
    for own in (0..ids.len()).map(|at| subjects + 4 * at) {
        g[own][own] = plan.omega[0][0];
        for k in 1..4 {
            g[own + k][own + k] = plan.occasion_block.as_ref().unwrap().pi[0][0];
        }
    }
    let (mut mean, mut z) = (Vec::new(), Vec::new());
    for record in records {
        let (id, site, _, doses) = &record.member;
        let t = record.time;
        let given = (0..*doses).filter(|d| 24.0 * *d as f64 <= t).count() as f64;
        mean.push(value("BASE") + 5.0 * given + value("RATE") * t);
        let mut row = vec![0.0; width];
        row[0] = t;
        let site = 1 + 2 * sites.iter().position(|label| label == site).unwrap();
        row[site] = t;
        row[site + 1] = 1.0;
        let own = subjects + 4 * ids.iter().position(|label| label == id).unwrap();
        row[own] = t;
        for k in 0..*doses {
            row[own + 1 + k] = time_in_occasion(t, k, *doses);
        }
        z.push(row);
    }
    (mean, z, g)
}

fn residual_variance(plan: &ExecutableModelPlan) -> f64 {
    let sigma = &plan.model.parameters[2];
    assert_eq!(sigma.id.0, "SIGMA");
    sigma.value * sigma.value
}

/// `-ln p(y)` of the linear hierarchy.
fn exact(plan: &ExecutableModelPlan, members: &[Member], population: &SegmentedPopulation) -> f64 {
    by_study(members, population)
        .iter()
        .map(|records| {
            let (mean, z, g) = law(plan, records);
            let y: Vec<f64> = records.iter().map(|record| record.value).collect();
            let residual = vec![residual_variance(plan); y.len()];
            -reference_gaussian_marginal_loglik(&y, &mean, &residual, &z, &g)
        })
        .sum()
}

fn marginal_covariance(plan: &ExecutableModelPlan, records: &[Record]) -> Matrix {
    let (_, z, g) = law(plan, records);
    let n = records.len();
    let half: Matrix = (z.iter())
        .map(|row| {
            (0..g.len())
                .map(|b| row.iter().zip(&g).map(|(z, g)| z * g[b]).sum())
                .collect()
        })
        .collect();
    let mut v = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            v[i][j] = half[i].iter().zip(&z[j]).map(|(a, b)| a * b).sum();
        }
        v[i][i] += residual_variance(plan);
    }
    v
}

/// `a^-1 b` by Gauss-Jordan elimination with partial pivoting.
fn solve(a: &Matrix, b: &Matrix) -> Matrix {
    let n = a.len();
    let mut m: Matrix = (a.iter().zip(b))
        .map(|(a, b)| a.iter().chain(b).copied().collect())
        .collect();
    for c in 0..n {
        let pivot = (c..n)
            .max_by(|&i, &j| m[i][c].abs().total_cmp(&m[j][c].abs()))
            .unwrap();
        m.swap(c, pivot);
        let row: Vec<f64> = m[c].iter().map(|value| value / m[c][c]).collect();
        for (r, other) in m.iter_mut().enumerate() {
            if r == c {
                other.copy_from_slice(&row);
            } else {
                let factor = other[c];
                for (value, pivot) in other.iter_mut().zip(&row) {
                    *value -= factor * pivot;
                }
            }
        }
    }
    m.into_iter().map(|row| row[n..].to_vec()).collect()
}

/// Each coordinate of theta moved by `h` either way.
fn moved(plan: &ExecutableModelPlan, h: f64) -> Vec<[ExecutableModelPlan; 2]> {
    let theta = group_occasion_theta_coordinates(plan).unwrap();
    (0..theta.len())
        .map(|k| {
            [h, -h].map(|by| {
                let mut theta = theta.clone();
                theta[k] += by;
                group_occasion_model_at_theta(plan, &theta).unwrap()
            })
        })
        .collect()
}

/// The exact Fisher information of theta: `dmu' V^-1 dmu + tr(V^-1 dV V^-1 dV) / 2`.
fn exact_information(
    plan: &ExecutableModelPlan,
    members: &[Member],
    population: &SegmentedPopulation,
) -> Matrix {
    let h = 1e-4;
    let sides = moved(plan, h);
    let p = sides.len();
    let mut information = vec![vec![0.0; p]; p];
    for records in by_study(members, population) {
        let v = marginal_covariance(plan, &records);
        let n = records.len();
        let mut dmu = Vec::new();
        let mut solved = Vec::new();
        for [up, down] in &sides {
            let (high, low) = (law(up, &records).0, law(down, &records).0);
            dmu.push(
                (0..n)
                    .map(|i| vec![(high[i] - low[i]) / (2.0 * h)])
                    .collect::<Matrix>(),
            );
            let (high, low) = (
                marginal_covariance(up, &records),
                marginal_covariance(down, &records),
            );
            let dv: Matrix = (0..n)
                .map(|i| {
                    (0..n)
                        .map(|j| (high[i][j] - low[i][j]) / (2.0 * h))
                        .collect()
                })
                .collect();
            solved.push(solve(&v, &dv));
        }
        for a in 0..p {
            let weighted = solve(&v, &dmu[a]);
            for b in 0..p {
                let mean: f64 = (0..n).map(|i| weighted[i][0] * dmu[b][i][0]).sum();
                let trace: f64 = (solved[a].iter().enumerate())
                    .flat_map(|(i, row)| row.iter().zip(&solved[b]).map(move |(x, y)| x * y[i]))
                    .sum();
                information[a][b] += mean + 0.5 * trace;
            }
        }
    }
    information
}

fn exact_gradient(
    plan: &ExecutableModelPlan,
    members: &[Member],
    population: &SegmentedPopulation,
) -> Vec<f64> {
    let h = 1e-4;
    moved(plan, h)
        .iter()
        .map(|[up, down]| {
            (exact(up, members, population) - exact(down, members, population)) / (2.0 * h)
        })
        .collect()
}

/// Fails under: a tier's effects read at another tier's place or at another group's, a group's prior
/// counted once per member or once per site, a tier's covariance given to another tier, or an
/// occasion's effect shared by the members of a group.
#[test]
fn the_linear_hierarchy_has_its_exact_marginal_law() {
    let plan = linear_package().compile().unwrap();
    let members = few();
    let population = population(&members);
    let truth = exact(&plan, &members, &population);
    let evaluated = evaluate_population_group_occasion_aware(
        &plan,
        &population,
        &GroupOccasionPopulationSettings {
            tolerance: 1e-10,
            max_iterations: 100,
            generic_ode_solver: policy(1).generic_ode_solver,
            capture_failures: false,
        },
        None,
        None,
    )
    .unwrap();
    let value: f64 = evaluated.groups.iter().map(|g| g.laplace_nll).sum();
    let closure =
        population_group_occasion_laplace_nll_closure(&plan, &population, &policy(4), 1e-4, None)
            .unwrap();
    eprintln!("value {value} closure {} exact {truth}", closure.objective);
    assert_eq!(evaluated.groups.len(), 3);
    assert!((value - truth).abs() < 1e-8 * truth.abs());
    assert!((closure.objective - truth).abs() < 1e-8 * truth.abs());
    let gradient = exact_gradient(&plan, &members, &population);
    eprintln!("gradient {:?}\nexact    {gradient:?}", closure.gradient);
    assert_eq!(closure.gradient.len(), 9);
    for (a, b) in closure.gradient.iter().zip(&gradient) {
        assert!((a - b).abs() < 1e-5 * b.abs().max(1.0), "{a} against {b}");
    }
}

/// Fails under: a tier's derivative summed over the groups of another, or a pair of groups of one
/// tier tied to one effect.
#[test]
fn the_linear_hierarchy_has_its_exact_information() {
    let plan = linear_package().compile().unwrap();
    let members = few();
    let population = population(&members);
    let truth = exact_information(&plan, &members, &population);
    let blocks =
        group_occasion_expected_information_blocks_cached(&plan, &population, &policy(4), 1e-5)
            .unwrap();
    // theta: RATE, BASE; SIGMA; omega; pi; the site's three coordinates; the study's.
    let close = |block: &Matrix, rows: std::ops::Range<usize>, columns: std::ops::Range<usize>| {
        assert_eq!(block.len(), rows.len());
        for (i, a) in rows.enumerate() {
            assert_eq!(block[i].len(), columns.len());
            for (j, b) in columns.clone().enumerate() {
                let scale = (truth[a][a] * truth[b][b]).sqrt();
                assert!(
                    (block[i][j] - truth[a][b]).abs() < 1e-6 * scale,
                    "({a}, {b}): {} against {}",
                    block[i][j],
                    truth[a][b]
                );
            }
        }
    };
    close(&blocks.fixed_linearized_marginal, 0..2, 0..2);
    close(&blocks.residual, 2..3, 2..3);
    close(&blocks.omega, 3..4, 3..4);
    close(&blocks.pi, 4..5, 4..5);
    close(&blocks.sigma_group, 5..9, 5..9);
    close(&blocks.omega_sigma_group_cross, 3..4, 5..9);
    close(&blocks.pi_sigma_group_cross, 4..5, 5..9);
}

/// The nonlinear chain with an occasion effect on clearance, read as `weight * KAPPA_OCC`.
fn nonlinear(weight: f64) -> ExecutableModelPlan {
    let mut model = serde_json::to_value(chain::group_chain_model(
        6.0,
        18.0,
        0.4,
        0.06,
        0.05,
        Some(0.12),
    ))
    .unwrap();
    model["random_effects"].as_array_mut().unwrap().insert(
        1,
        json!({"id": "IOV", "effects": ["KAPPA_OCC"], "covariance": [[0.04]],
            "level": {"occasion": {"trigger": {"kind": "dose"},
                "sharing": {"mode": "independent"}, "before_first_boundary": "own_occasion"}}}),
    );
    let sum = &mut model["individual_parameters"][0]["expression"]["args"][1]["arg"]["args"];
    sum.as_array_mut()
        .unwrap()
        .push(json!({"op": "multiply", "args": [
        {"op": "constant", "value": weight}, {"op": "random_effect", "id": "KAPPA_OCC"}]}));
    load(
        &json!({"schema_version": "mantra.model-package/v1alpha5", "scientific_model": model,
        "data_bindings": [], "capability_requirements": [], "extensions": {}}),
    )
    .compile()
    .unwrap()
}

/// An occasion effect nothing reads integrates to one, so the law is the group chain's own. Fails
/// under a hub whose groups are laid out otherwise than the chain's.
#[test]
fn an_occasion_effect_without_influence_leaves_the_group_chain() {
    let with = nonlinear(0.0);
    let without = chain::group_chain_model(6.0, 18.0, 0.4, 0.06, 0.05, Some(0.12))
        .compile()
        .unwrap();
    let data = chain::generate_population(7);
    let found = population_group_occasion_laplace_nll_closure(&with, &data, &policy(4), 1e-4, None)
        .unwrap();
    let truth = population_group_chain_laplace_nll_closure(&without, &data, &policy(4), 1e-4, None)
        .unwrap();
    eprintln!("{} against {}", found.objective, truth.objective);
    assert!((found.objective - truth.objective).abs() < 1e-10 * truth.objective.abs());
    // theta: CL, V; SIGMA; omega; pi (here alone); site; study.
    let mut gradient = found.gradient.clone();
    let pi = gradient.remove(4);
    assert!(pi.abs() < 1e-8, "{pi}");
    assert_eq!(gradient.len(), truth.gradient.len());
    for (a, b) in gradient.iter().zip(&truth.gradient) {
        assert!((a - b).abs() < 1e-6 * b.abs().max(1.0), "{a} against {b}");
    }
}

/// The unit's single-level form scores each member on its own and shares no evaluator with the
/// group's joint search. Fails under: a deeper tier's effect left out of one member, or a tier's
/// covariance coordinate out of the package's order.
#[test]
fn the_nonlinear_hierarchy_is_its_single_level_form() {
    let plan = nonlinear(1.0);
    let data = two_occasions(chain::generate_population(7));
    let policy = policy(4);
    let own =
        population_group_occasion_laplace_nll_closure(&plan, &data, &policy, 1e-4, None).unwrap();
    let (unit_plan, units) = single_level_form(&plan, &data, &policy).unwrap().unwrap();
    assert_eq!(units.subjects.len(), chain::N_STUDIES);
    let objective = mantra_engine::evaluate_population(&unit_plan, &units, &policy)
        .unwrap()
        .objective
        .unwrap();
    eprintln!("{objective} against {}", own.objective);
    assert!((objective - own.objective).abs() < 1e-8 * objective.abs());
    let (unit, _) =
        population_laplace_nll_implicit_function_theorem_closure(&unit_plan, &units, &policy)
            .unwrap();
    let size = own.gradient.iter().fold(1.0_f64, |m, g| m.max(g.abs()));
    assert_eq!(unit.gradient.values.len(), own.gradient.len());
    for (a, b) in unit.gradient.values.iter().zip(&own.gradient) {
        assert!((a - b).abs() < 1e-5 * size, "{a} against {b}");
    }
}

/// Every subject of `data` followed for a second dose, whose records repeat the first's.
fn two_occasions(mut data: SegmentedPopulation) -> SegmentedPopulation {
    for subject in &mut data.subjects {
        let again: Vec<EventRecord> = (subject.events.iter())
            .filter(|e| !matches!(e.event, EventKind::CovariateValue { .. }))
            .map(|e| EventRecord {
                time: e.time + 24.0,
                source_row: e.source_row + 10,
                ..e.clone()
            })
            .collect();
        subject.events.extend(again);
    }
    data.total_records = data.subjects.iter().map(|s| s.events.len()).sum();
    data
}

/// The estimate is a zero of the exact marginal law's gradient, and its covariance the inverse of
/// that law's Fisher information there. Fails under: a tier's coordinates stepped or reported at
/// another's place, or a cross block between two tiers dropped.
#[test]
fn the_linear_hierarchy_s_fit_and_uncertainty_are_the_exact_law_s() {
    let start = linear_package().compile().unwrap();
    let members = many();
    let population = population(&members);
    let policy = policy(4);
    let config = GroupOccasionFitConfig {
        fit: FitConfig {
            max_iterations: 200,
            gradient_tolerance: 1e-7,
            ..FitConfig::default()
        },
        logdet_step: 1e-4,
    };
    let fit = fit_trust_region_group_occasion(&start, &population, &policy, &config).unwrap();
    eprintln!(
        "converged {} at {}: {:?}",
        fit.converged, fit.objective, fit.boundary_diagnostics
    );
    let fitted = fit.model.clone().compile().unwrap();
    let truth = exact(&fitted, &members, &population);
    assert!(fit.converged);
    assert!((fit.objective - truth).abs() < 1e-8 * truth.abs());
    assert!(truth < exact(&start, &members, &population));
    let gradient = exact_gradient(&fitted, &members, &population);
    eprintln!("exact gradient at the estimate {gradient:?}");
    let information = exact_information(&fitted, &members, &population);
    for (k, slope) in gradient.iter().enumerate() {
        // in standard errors of the coordinate
        assert!(
            slope.abs() < 1e-3 * information[k][k].sqrt(),
            "{k}: {slope}"
        );
    }
    let report = estimate_group_occasion_parameter_uncertainty(
        &linear_package(),
        &fit,
        &population,
        &policy,
        &GroupOccasionParameterUncertaintyRequest::default(),
    )
    .unwrap();
    // the chart's order: fixed, omega, pi, the two tiers, residual
    let order = [0, 1, 3, 4, 5, 6, 7, 8, 2];
    eprintln!("{:?}", report.metric.parameters);
    assert_eq!(report.metric.values.len(), 9);
    let mut worst = 0.0_f64;
    for (i, &a) in order.iter().enumerate() {
        for (j, &b) in order.iter().enumerate() {
            let scale = (information[a][a] * information[b][b]).sqrt();
            worst = worst.max((report.metric.values[i][j] - information[a][b]).abs() / scale);
        }
    }
    eprintln!("largest relative gap of the metric: {worst:e}");
    assert!(worst < 1e-5);
    eprintln!(
        "qualified {} {:?}",
        report.qualification.qualified, report.diagnostics
    );
    assert!(report.qualification.qualified);
}

/// Each tier's effects and their variances are the exact conditional law's, `G Z' V^-1 (y - mu)` and
/// `G - G Z' V^-1 Z G`, and a study's conditional weighted residuals are whitened by the
/// marginal covariance of its records. Fails under: a site's effect reported under another site or under its study,
/// or a tier left out of the covariance the residuals are whitened by.
#[test]
fn the_diagnostics_by_tier_are_the_exact_conditional_law_s() {
    let plan = linear_package().compile().unwrap();
    let members = few();
    let population = population(&members);
    let evaluated = evaluate_population_group_occasion_aware(
        &plan,
        &population,
        &GroupOccasionPopulationSettings {
            tolerance: 1e-10,
            max_iterations: 100,
            generic_ode_solver: policy(1).generic_ode_solver,
            capture_failures: false,
        },
        None,
        None,
    )
    .unwrap();
    let report = mantra_engine::compute_population_diagnostics_for_group_occasion_block(
        &plan,
        "hash",
        &evaluated,
        &GroupOccasionDiagnosticsRequest {
            include_subject_detail: true,
            ..GroupOccasionDiagnosticsRequest::default()
        },
        &policy(4),
        &DiagnosticsConfig::default(),
    )
    .unwrap();
    assert!(report.kappa_group_shrinkage.is_none());
    let tiers: Vec<&str> = (report.group_tier_shrinkage.iter())
        .map(|tier| tier.covariate.0.as_str())
        .collect();
    assert_eq!(tiers.len(), 2);
    let mut compared = 0;
    for records in by_study(&members, &population) {
        let (mean, z, g) = law(&plan, &records);
        let v = marginal_covariance(&plan, &records);
        let n = records.len();
        let residual: Matrix = (0..n).map(|i| vec![records[i].value - mean[i]]).collect();
        let weighted = solve(&v, &residual);
        // Z G, a row a record
        let zg: Matrix = (z.iter())
            .map(|row| {
                (0..g.len())
                    .map(|b| row.iter().zip(&g).map(|(z, g)| z * g[b]).sum())
                    .collect()
            })
            .collect();
        let solved = solve(&v, &zg);
        let expected = |at: usize| {
            let mode: f64 = (0..n).map(|i| zg[i][at] * weighted[i][0]).sum();
            let taken: f64 = (0..n).map(|i| zg[i][at] * solved[i][at]).sum();
            (mode, g[at][at] - taken)
        };
        let of: Vec<Member> = records.iter().map(|record| record.member.clone()).collect();
        let sites = labels(&of, |member| &member.1);
        let mut check = |covariate: &str, label: &str, start: usize, width: usize| {
            let tier = (report.group_tier_shrinkage.iter())
                .find(|tier| tier.covariate.0 == covariate)
                .unwrap();
            let group = (tier.shrinkage.groups.iter())
                .find(|group| group.group_label == label)
                .unwrap();
            assert_eq!(group.kappa_group.len(), width);
            for a in 0..width {
                let (mode, variance) = expected(start + a);
                assert!((group.kappa_group[a] - mode).abs() < 1e-7, "{label} {a}");
                let found = group.kappa_group_posterior_variance[a];
                assert!((found - variance).abs() < 1e-7 * variance, "{label} {a}");
                compared += 1;
            }
        };
        check("STUDY", &of[0].2, 0, 1);
        for (s, site) in sites.iter().enumerate() {
            check("SITE", site, 1 + 2 * s, 2);
        }
        // a study's records are whitened together, in its members' order
        let mut found = 0.0;
        for id in labels(&of, |member| &member.0) {
            found += (report.residuals.iter())
                .filter(|record| record.subject.0 == id)
                .map(|record| record.cwres.unwrap().powi(2))
                .sum::<f64>();
            let upto = of.iter().rposition(|member| member.0 == id).unwrap() + 1;
            let first = |m: &Matrix| -> Matrix {
                (m[..upto].iter())
                    .map(|row| row[..row.len().min(upto)].to_vec())
                    .collect()
            };
            let truth: f64 = (solve(&first(&v), &residual[..upto].to_vec()).iter())
                .zip(&residual)
                .map(|(a, b)| a[0] * b[0])
                .sum();
            assert!(
                (found - truth).abs() < 1e-6 * truth,
                "{id}: {found} {truth}"
            );
        }
    }
    // three studies' effects and five sites' two
    assert_eq!(compared, 13);
}

/// Each tier of a chain has coordinates of its own in the layout a prior is bound to. Fails under
/// a layout that carries the first tier alone, which refused a prior on any other.
#[test]
fn a_prior_reaches_every_tier() {
    let chain = chain::group_chain_model(6.0, 18.0, 0.4, 0.06, 0.05, Some(0.12))
        .compile()
        .unwrap();
    let document: mantra_fit::population_prior::PopulationPriorDocument =
        serde_json::from_value(json!({
            "schema_version": "mantra.population-prior/v1alpha1",
            "factors": [
                {"kind": "inverse_wishart", "block": "IOG_STUDY", "effects": ["KAPPA_STUDY"],
                 "input": {"convention": "mode", "matrix": [[0.06]], "df": 6.0}},
                {"kind": "inverse_wishart", "block": "IOG_SITE", "effects": ["KAPPA_SITE"],
                 "input": {"convention": "mode", "matrix": [[0.05]], "df": 9.0}}
            ]
        }))
        .unwrap();
    // -ln of an inverse-gamma density of a variance, written out at whole degrees of freedom
    let density = |x: f64, df: f64, mode: f64, gamma: f64| {
        let scale = (df + 2.0) * mode / 2.0;
        math::ln(gamma) - df / 2.0 * math::ln(scale) + (df / 2.0 + 1.0) * math::ln(x) + scale / x
    };
    let gamma_9_halves = 105.0 / 16.0 * std::f64::consts::PI.sqrt();
    let truth = density(0.12, 6.0, 0.06, 2.0) + density(0.05, 9.0, 0.05, gamma_9_halves);
    for plan in [chain, nonlinear(1.0)] {
        let term =
            mantra_fit::population_prior::population_prior_term_at_plan(&document, &plan).unwrap();
        assert!((term.value - truth).abs() < 1e-10, "{} {truth}", term.value);
        let (drawn, _) =
            mantra_fit::population_prior::population_prior_draw(&document, &plan, 5, 0).unwrap();
        for tier in 0..2 {
            let (was, is) = (
                plan.group_chain[tier].sigma_group[0][0],
                drawn.group_chain[tier].sigma_group[0][0],
            );
            assert!(is > 0.0 && (is - was).abs() > 1e-6, "{tier}: {was} {is}");
        }
        assert_eq!(plan.omega, drawn.omega);
    }
}

/// Each pair of records' covariance over many replicates is the hierarchy's. Fails under: a site's
/// or study's effect drawn per subject, one drawn per tier instead of per group, or a site's draw
/// shared by another site of its study.
#[test]
fn simulated_records_covary_as_the_hierarchy_says() {
    let plan = linear_package().compile().unwrap();
    let members = few();
    let population = population(&members);
    let replicates = 20_000;
    let report = simulate_population_occasion_aware_stochastic(
        &plan,
        &population,
        &SimulationConfig {
            seed: 512,
            replicates,
            ..SimulationConfig::default()
        },
        &policy(8),
        "hash",
    )
    .unwrap();
    let mut rows: BTreeMap<(usize, String, usize), f64> = BTreeMap::new();
    for record in &report.records {
        if let Some(value) = record.simulated_observation {
            rows.insert(
                (
                    record.replicate,
                    record.subject.0.clone(),
                    record.source_row,
                ),
                value,
            );
        }
    }
    // The first record of each subject, over all three studies.
    let first: Vec<usize> = (population.subjects.iter())
        .map(|s| {
            (s.events.iter())
                .find(|e| matches!(e.event, EventKind::Observation { .. }))
                .unwrap()
                .source_row
        })
        .collect();
    let at = |replicate: usize, member: usize| {
        rows[&(replicate, members[member].0.clone(), first[member])]
    };
    let drawn: Vec<usize> = {
        let mut seen: Vec<usize> = rows.keys().map(|key| key.0).collect();
        seen.dedup();
        seen
    };
    assert_eq!(drawn.len(), replicates);
    let n = replicates as f64;
    let mean: Vec<f64> = (0..9)
        .map(|m| drawn.iter().map(|&r| at(r, m)).sum::<f64>() / n)
        .collect();
    let truth = |a: usize, b: usize| {
        let record = |member: usize| Record {
            member: members[member].clone(),
            time: OFFSETS[0],
            value: 0.0,
        };
        if a == b {
            return marginal_covariance(&plan, &[record(a)])[0][0];
        }
        // members of different studies share no effect
        if members[a].2 == members[b].2 {
            marginal_covariance(&plan, &[record(a), record(b)])[0][1]
        } else {
            0.0
        }
    };
    let mut worst = 0.0_f64;
    for a in 0..9 {
        for b in a..9 {
            let found = (drawn.iter())
                .map(|&r| (at(r, a) - mean[a]) * (at(r, b) - mean[b]))
                .sum::<f64>()
                / (n - 1.0);
            let error = ((truth(a, a) * truth(b, b) + truth(a, b).powi(2)) / n).sqrt();
            let z = (found - truth(a, b)).abs() / error;
            worst = worst.max(z);
            assert!(z < 4.5, "({a}, {b}): {found} against {}", truth(a, b));
        }
    }
    eprintln!("largest of 45 covariance errors: {worst} Monte Carlo standard errors");
}

/// The value, its derivatives, the information, a fit and a simulation are the same bytes at any
/// thread count.
#[test]
fn threads_change_no_bit() {
    let plan = linear_package().compile().unwrap();
    let members = few();
    let population = population(&members);
    let run = |threads: usize| {
        let policy = policy(threads);
        let closure =
            population_group_occasion_laplace_nll_closure(&plan, &population, &policy, 1e-4, None)
                .unwrap();
        let blocks =
            group_occasion_expected_information_blocks_cached(&plan, &population, &policy, 1e-5)
                .unwrap();
        let config = GroupOccasionFitConfig {
            fit: FitConfig {
                max_iterations: 4,
                ..FitConfig::default()
            },
            logdet_step: 1e-4,
        };
        let fit = fit_trust_region_group_occasion(&plan, &population, &policy, &config).unwrap();
        let simulated = simulate_population_occasion_aware_stochastic(
            &plan,
            &population,
            &SimulationConfig {
                replicates: 5,
                ..SimulationConfig::default()
            },
            &policy,
            "hash",
        )
        .unwrap();
        let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        (
            closure.objective.to_bits(),
            bits(&closure.gradient),
            blocks
                .sigma_group
                .iter()
                .map(|r| bits(r))
                .collect::<Vec<_>>(),
            serde_json::to_string(&fit.model).unwrap(),
            fit.objective.to_bits(),
            serde_json::to_string(&simulated.records).unwrap(),
        )
    };
    let one = run(1);
    assert_eq!(one, run(2));
    assert_eq!(one, run(8));
}
