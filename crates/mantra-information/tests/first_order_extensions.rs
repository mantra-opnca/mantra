//! Issue #494: what the first-order Gaussian law at `eta = 0` covers beyond independent records of
//! subject-level effects, each held to the law written out densely here from a closed-form
//! trajectory: a free `omega` and `sigma` read by the individual parameters, lumped occasion effects,
//! continuous FREM covariates (some missing), and process noise with an exact Kalman law.
//!
//! Every case checks the value, the score (differences of the dense value) and the full Fisher
//! information (its formula at differences of the dense mean and covariance), the same bits at 1, 2
//! and 8 threads, and one plausible wrong law that must not agree.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_information::linearization::LinearizationPoint;
use mantra_information::{
    first_order_gaussian_evaluation, FirstOrderBlock, FirstOrderEvaluation,
    FirstOrderInformationVariant, FirstOrderWant,
};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::math;
use serde_json::{json, Value};

type Matrix = Vec<Vec<f64>>;

fn document(path: &str) -> Value {
    let path = format!("{}/../../{path}", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn compile(model: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population(events: &Value) -> SegmentedPopulation {
    let loaded = load_event_document(&serde_json::to_vec(events).unwrap()).unwrap();
    compile_event_document(&loaded.document).unwrap()
}

fn evaluation(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    point: LinearizationPoint,
    threads: usize,
) -> mantra_types::Result<FirstOrderEvaluation> {
    let policy = RuntimePolicy {
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    };
    let plan = mantra_engine::covariates::bind_series_backed_covariates(
        plan.clone(),
        &population.declarations,
    )?;
    first_order_gaussian_evaluation(
        &plan,
        population,
        point,
        FirstOrderInformationVariant::Full,
        FirstOrderWant::ValueScoreFisher,
        &policy,
    )
}

/// The plan's coordinates in the law's order, and the plan at a point of them.
fn coordinates(plan: &ExecutableModelPlan) -> Vec<f64> {
    use mantra_manifolds::CovarianceChart;
    let mut x = plan.free_fixed_coordinates();
    x.extend(plan.free_residual_log_coordinates());
    x.extend(
        plan.free_omega_chart_point()
            .unwrap()
            .coordinates()
            .unwrap(),
    );
    x.extend(plan.frem().map_or_else(Vec::new, |b| b.coordinates()));
    x
}

fn at(plan: &ExecutableModelPlan, x: &[f64]) -> ExecutableModelPlan {
    use mantra_manifolds::CovarianceChart;
    let p = plan.free_fixed_coordinates().len();
    let r = plan.free_residual_log_coordinates().len();
    let o = plan.omega_coordinate_dimension();
    let moved = plan
        .with_free_fixed_coordinates(&x[..p])
        .unwrap()
        .with_free_residual_log_coordinates(&x[p..p + r])
        .unwrap()
        .with_free_omega_coordinates(&x[p + r..p + r + o])
        .unwrap();
    if plan.frem().is_some() {
        moved.with_frem_coordinates(&x[p + r + o..]).unwrap()
    } else {
        moved
    }
}

fn parameter(plan: &ExecutableModelPlan, id: &str) -> f64 {
    let parameters = &plan.model.parameters;
    let declared = parameters.iter().find(|p| p.id.0 == id);
    declared.unwrap_or_else(|| panic!("{id}")).value
}

/// One subject's scored records and doses, in order: `(time, Err(dose) | Ok(observation))`.
struct Subject {
    records: Vec<(f64, Result<f64, f64>)>,
    /// Observed covariates by id.
    covariates: Vec<(String, f64)>,
}

fn subjects(events: &Value) -> Vec<Subject> {
    let mut ids: Vec<&str> = Vec::new();
    let mut found: Vec<Subject> = Vec::new();
    for record in events["records"].as_array().unwrap() {
        let id = record["subject"].as_str().unwrap();
        let index = ids.iter().position(|i| *i == id).unwrap_or_else(|| {
            ids.push(id);
            found.push(Subject {
                records: Vec::new(),
                covariates: Vec::new(),
            });
            ids.len() - 1
        });
        let time = record["time"].as_f64().unwrap();
        let number = |field: &str| record[field].as_f64().unwrap();
        match record["kind"].as_str().unwrap() {
            "dose" => found[index].records.push((time, Err(number("amount")))),
            "observation" => found[index].records.push((time, Ok(number("value")))),
            "covariate_value" => {
                if let Some(value) = record["value"].as_f64() {
                    let covariate = record["covariate"].as_str().unwrap();
                    found[index].covariates.push((covariate.into(), value));
                }
            }
            _ => {}
        }
    }
    found
}

/// The central amount at each observation of a depot and a central compartment, with the absorption
/// and elimination rates of each dose's occasion (the first dose's before it).
fn amounts(subject: &Subject, rates: &dyn Fn(usize) -> (f64, f64)) -> Vec<f64> {
    let (mut depot, mut central, mut at) = (0.0, 0.0, 0.0);
    let mut doses = 0_usize;
    let mut out = Vec::new();
    for &(time, record) in &subject.records {
        let (ka, k) = rates(doses.saturating_sub(1));
        let (ea, ek) = (math::exp(-ka * (time - at)), math::exp(-k * (time - at)));
        central = central * ek + depot * ka / (ka - k) * (ek - ea);
        depot *= ea;
        at = time;
        match record {
            Err(dose) => {
                depot += dose;
                doses += 1;
            }
            Ok(_) => out.push(central),
        }
    }
    out
}

/// Fourth-order central difference of `f` along coordinate `a` of `x`.
fn difference(f: &dyn Fn(&[f64]) -> Vec<f64>, x: &[f64], a: usize, h: f64) -> Vec<f64> {
    let moved = |by: f64| {
        let mut x = x.to_vec();
        x[a] += by * h;
        f(&x)
    };
    let (p1, m1, p2, m2) = (moved(1.0), moved(-1.0), moved(2.0), moved(-2.0));
    (0..p1.len())
        .map(|i| (8.0 * (p1[i] - m1[i]) - (p2[i] - m2[i])) / (12.0 * h))
        .collect()
}

/// A subject's Gaussian law and its data.
struct Law {
    mean: Vec<f64>,
    covariance: Matrix,
    data: Vec<f64>,
}

/// `N(f(0), J P J^T + R)` with `J` by differences of the closed form.
fn linearized(
    f: &dyn Fn(&[f64]) -> Vec<f64>,
    prior: &Matrix,
    residual: &dyn Fn(&[f64]) -> Matrix,
    data: Vec<f64>,
) -> Law {
    let zero = vec![0.0; prior.len()];
    let mean = f(&zero);
    let mut covariance = residual(&mean);
    let columns: Matrix = (0..prior.len())
        .map(|a| difference(f, &zero, a, 1e-3))
        .collect();
    for (i, row) in covariance.iter_mut().enumerate() {
        for (k, cell) in row.iter_mut().enumerate() {
            for (a, column) in columns.iter().enumerate() {
                for (b, other) in columns.iter().enumerate() {
                    *cell += column[i] * prior[a][b] * other[k];
                }
            }
        }
    }
    Law {
        mean,
        covariance,
        data,
    }
}

fn combined(plan: &ExecutableModelPlan) -> impl Fn(&[f64]) -> Matrix {
    let add = parameter(plan, "SIGMA_ADD");
    let prop = parameter(plan, "SIGMA_PROP");
    move |mean| {
        diagonal(
            &mean
                .iter()
                .map(|f| add * add + prop * prop * f * f)
                .collect::<Vec<_>>(),
        )
    }
}

fn diagonal(values: &[f64]) -> Matrix {
    (0..values.len())
        .map(|i| {
            (0..values.len())
                .map(|k| if i == k { values[i] } else { 0.0 })
                .collect()
        })
        .collect()
}

/// `V^-1` and `ln det V` by Gauss-Jordan elimination.
fn inverse(v: &Matrix) -> (Matrix, f64) {
    let n = v.len();
    let mut work: Matrix = (0..n)
        .map(|i| {
            let mut row = v[i].clone();
            row.extend((0..n).map(|k| f64::from(u8::from(i == k))));
            row
        })
        .collect();
    let mut log_determinant = 0.0;
    for i in 0..n {
        let pivot = work[i][i];
        log_determinant += math::ln(pivot);
        work[i].iter_mut().for_each(|value| *value /= pivot);
        let row = work[i].clone();
        for (k, other) in work.iter_mut().enumerate() {
            if k != i {
                let factor = other[i];
                other
                    .iter_mut()
                    .zip(&row)
                    .for_each(|(value, r)| *value -= factor * r);
            }
        }
    }
    (
        work.into_iter().map(|row| row[n..].to_vec()).collect(),
        log_determinant,
    )
}

fn density(laws: &[Law]) -> f64 {
    let mut total = 0.0;
    for law in laws {
        let (inverse, log_determinant) = inverse(&law.covariance);
        let r: Vec<f64> = law.data.iter().zip(&law.mean).map(|(y, m)| y - m).collect();
        let form: f64 = (0..r.len())
            .flat_map(|i| (0..r.len()).map(move |k| (i, k)))
            .map(|(i, k)| r[i] * inverse[i][k] * r[k])
            .sum();
        total +=
            0.5 * (r.len() as f64 * math::ln(2.0 * std::f64::consts::PI) + log_determinant + form);
    }
    total
}

/// `d mu_a^T V^-1 d mu_b + tr(V^-1 dV_a V^-1 dV_b) / 2` summed over the subjects, at differences of
/// the dense law.
fn information(laws: &dyn Fn(&[f64]) -> Vec<Law>, x: &[f64]) -> Matrix {
    let d = x.len();
    let mut total = vec![vec![0.0; d]; d];
    let here = laws(x);
    for (s, law) in here.iter().enumerate() {
        let n = law.mean.len();
        let (inverse, _) = inverse(&law.covariance);
        let flat = |x: &[f64]| -> Vec<f64> {
            let law = &laws(x)[s];
            let mut out = law.mean.clone();
            out.extend(law.covariance.iter().flatten());
            out
        };
        let moved: Matrix = (0..d).map(|a| difference(&flat, x, a, 1e-3)).collect();
        let scored: Vec<Matrix> = moved
            .iter()
            .map(|m| {
                (0..n)
                    .map(|i| {
                        (0..n)
                            .map(|k| (0..n).map(|c| inverse[i][c] * m[n + c * n + k]).sum())
                            .collect()
                    })
                    .collect()
            })
            .collect();
        for a in 0..d {
            for b in 0..d {
                for i in 0..n {
                    for k in 0..n {
                        total[a][b] += moved[a][i] * inverse[i][k] * moved[b][k]
                            + 0.5 * scored[a][i][k] * scored[b][k][i];
                    }
                }
            }
        }
    }
    total
}

/// Holds the evaluation of `plan` to the dense `laws`, whose density of the recorded data is
/// `density + scale`, and gives it back.
fn check(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    laws: &dyn Fn(&ExecutableModelPlan) -> Vec<Law>,
    scale: f64,
) -> FirstOrderEvaluation {
    let found = evaluation(plan, population, LinearizationPoint::Zero, 1).unwrap();
    assert!(found.is_complete(), "{:?}", found.failures);
    let x = coordinates(plan);
    assert_eq!(found.layout.parameters.len(), x.len());
    let value = density(&laws(plan)) + scale;
    let got = found.value.unwrap();
    assert!(
        (got - value).abs() < 1e-8 * value.abs().max(1.0),
        "value {got} vs {value}"
    );
    let score = found.score.as_ref().unwrap();
    let dense = |x: &[f64]| vec![density(&laws(&at(plan, x)))];
    for (a, name) in found.layout.parameters.iter().enumerate() {
        let slope = difference(&dense, &x, a, 1e-3)[0];
        assert!(
            (score[a] - slope).abs() < 1e-6 * slope.abs().max(1.0),
            "score of {name}: {} vs {slope}",
            score[a]
        );
    }
    let fisher = &found.fisher.as_ref().unwrap().values;
    let expected = information(&|x| laws(&at(plan, x)), &x);
    for a in 0..x.len() {
        for b in 0..x.len() {
            let unit = (expected[a][a] * expected[b][b]).sqrt();
            assert!(
                (fisher[a][b] - expected[a][b]).abs() < 1e-7 * unit,
                "Fisher [{a}][{b}]: {} vs {}",
                fisher[a][b],
                expected[a][b]
            );
        }
    }
    for threads in [2, 8] {
        let again = evaluation(plan, population, LinearizationPoint::Zero, threads).unwrap();
        assert_eq!(again, found, "{threads} threads");
    }
    found
}

/// The conditional law keeps refusing what the law at zero now covers.
fn refused_at_the_mode(plan: &ExecutableModelPlan, population: &SegmentedPopulation, needle: &str) {
    let error = evaluation(plan, population, LinearizationPoint::ConditionalMode, 1)
        .unwrap_err()
        .to_string();
    assert!(error.contains(needle), "{error}");
}

/// `CL_i = CL exp(eta_CL + omega_CL / 2)`, `V_i = V exp(eta_V + sd_V / 4 + corr)`, `Ka_i = Ka (1 +
/// SIGMA_PROP) exp(eta_Ka)`; `literal` writes each read's value in its place.
fn leaf_model(base: &str, literal: bool) -> Value {
    let mut model = document(base);
    let science = &mut model["scientific_model"];
    let cell = |row: &str, column: &str, form: &str, value: f64| {
        if literal {
            json!({"op": "constant", "value": value})
        } else {
            json!({"op": "omega", "block": "IIV", "row": row, "col": column, "form": form})
        }
    };
    let w: Matrix =
        serde_json::from_value(science["random_effects"][0]["covariance"].clone()).unwrap();
    let half = json!({"op": "constant", "value": 0.5});
    let quarter = json!({"op": "constant", "value": 0.25});
    let clearance = json!({"op": "multiply", "args": [half,
        cell("ETA_CL", "ETA_CL", "variance", w[0][0])]});
    let volume = json!({"op": "add", "args": [
        {"op": "multiply", "args": [quarter, cell("ETA_V", "ETA_V", "sd", w[1][1].sqrt())]},
        cell("ETA_CL", "ETA_V", "sd", w[0][1] / (w[0][0] * w[1][1]).sqrt())]});
    let sigma = if literal {
        json!({"op": "constant", "value": 0.1})
    } else {
        json!({"op": "sigma", "id": "SIGMA_PROP", "form": "scale"})
    };
    let individual = science["individual_parameters"].as_array_mut().unwrap();
    for (index, shift) in [(0, clearance), (1, volume)] {
        let arg = &mut individual[index]["expression"]["args"][1]["arg"];
        *arg = json!({"op": "add", "args": [arg.clone(), shift]});
    }
    individual[2]["expression"]["args"]
        .as_array_mut()
        .unwrap()
        .push(json!({"op": "add", "args": [{"op": "constant", "value": 1.0}, sigma]}));
    model
}

fn leaf_rates(plan: &ExecutableModelPlan, eta: &[f64]) -> (f64, f64, f64) {
    let w = &plan.omega;
    let clearance = parameter(plan, "CL") * math::exp(eta[0] + 0.5 * w[0][0]);
    let correlation = w[0][1] / (w[0][0] * w[1][1]).sqrt();
    let volume = parameter(plan, "V") * math::exp(eta[1] + 0.25 * w[1][1].sqrt() + correlation);
    let absorption =
        parameter(plan, "Ka") * math::exp(eta[2]) * (1.0 + parameter(plan, "SIGMA_PROP"));
    (absorption, clearance / volume, volume)
}

fn observations(subject: &Subject) -> Vec<f64> {
    subject.records.iter().filter_map(|(_, r)| r.ok()).collect()
}

#[test]
fn a_free_omega_or_sigma_read_is_differentiated_with_the_law() {
    let mut events = document("fixtures/frem/one_compartment_oral_frem.events.json");
    events.as_object_mut().unwrap().remove("covariates");
    let records = events["records"].as_array_mut().unwrap();
    records.retain(|record| record["kind"] != "covariate_value");
    let data = subjects(&events);
    let plan = compile(&leaf_model(
        "fixtures/one_compartment_oral.model.json",
        false,
    ));
    let population = population(&events);
    let found = check(
        &plan,
        &population,
        &|plan| {
            data.iter()
                .map(|subject| {
                    let f = |eta: &[f64]| {
                        let (ka, k, v) = leaf_rates(plan, eta);
                        amounts(subject, &|_| (ka, k))
                            .iter()
                            .map(|a| a / v)
                            .collect()
                    };
                    linearized(&f, &plan.omega, &combined(plan), observations(subject))
                })
                .collect()
        },
        0.0,
    );
    // The reads as constants: the same law here, and another score.
    let held = compile(&leaf_model(
        "fixtures/one_compartment_oral.model.json",
        true,
    ));
    let constant = evaluation(&held, &population, LinearizationPoint::Zero, 1).unwrap();
    assert!((constant.value.unwrap() - found.value.unwrap()).abs() < 1e-9);
    let (score, wrong) = (found.score.unwrap(), constant.score.unwrap());
    for block in [FirstOrderBlock::Omega, FirstOrderBlock::Residual] {
        let span = found.layout.span(block);
        let apart = span
            .map(|a| (score[a] - wrong[a]).abs())
            .fold(0.0, f64::max);
        assert!(apart > 0.01, "{block:?}: {apart}");
    }
    refused_at_the_mode(&plan, &population, "omega/sigma leaves");
    // One parameter in the mean and in the covariance is in no single diagonal block.
    let reduced = first_order_gaussian_evaluation(
        &plan,
        &population,
        LinearizationPoint::Zero,
        FirstOrderInformationVariant::BlockDiagonal,
        FirstOrderWant::ValueScoreFisher,
        &RuntimePolicy::default(),
    );
    let error = reduced.unwrap_err().to_string();
    assert!(error.contains("block_diagonal"), "{error}");
}

#[test]
fn a_lumped_occasion_effect_acts_in_its_own_occasions_records() {
    let events = document("fixtures/one_compartment_oral_iov.events.json");
    let data = subjects(&events);
    let plan = compile(&document(
        "fixtures/one_compartment_oral_iov_lumped.model.json",
    ));
    let population = population(&events);
    // Each occasion's own effect; `shared` lets the first act everywhere.
    let laws = |plan: &ExecutableModelPlan, shared: bool| -> Vec<Law> {
        data.iter()
            .map(|subject| {
                let f = |eta: &[f64]| {
                    let v = parameter(plan, "V") * math::exp(eta[0]);
                    let ka = parameter(plan, "Ka") * math::exp(eta[1]);
                    let rates = |occasion: usize| {
                        let own = eta[2 + if shared { 0 } else { occasion }];
                        (ka, parameter(plan, "CL") * math::exp(own) / v)
                    };
                    amounts(subject, &rates).iter().map(|a| a / v).collect()
                };
                linearized(&f, &plan.omega, &combined(plan), observations(subject))
            })
            .collect()
    };
    let found = check(&plan, &population, &|plan| laws(plan, false), 0.0);
    let wrong = density(&laws(&plan, true));
    assert!((found.value.unwrap() - wrong).abs() > 1e-3, "{wrong}");
    refused_at_the_mode(&plan, &population, "iov_lumped");
}

/// `[eta; z]`'s joint covariance from the plan's factor rows.
fn joint(plan: &ExecutableModelPlan, associated: bool) -> Matrix {
    let block = plan.frem().unwrap();
    let q = block.response_dimension;
    let mut factor: Matrix = plan.omega_lower().unwrap().to_vec();
    for row in &mut factor {
        row.resize(q + block.rows.len(), 0.0);
    }
    factor.extend(block.rows.iter().cloned());
    let n = factor.len();
    (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    if associated || (i < q) == (j < q) {
                        (0..n).map(|c| factor[i][c] * factor[j][c]).sum()
                    } else {
                        0.0
                    }
                })
                .collect()
        })
        .collect()
}

/// `(ka, k, v)` at a plan and its effects.
type Rates<'a> = dyn Fn(&ExecutableModelPlan, &[f64]) -> (f64, f64, f64) + 'a;

fn frem_laws(
    plan: &ExecutableModelPlan,
    data: &[Subject],
    rates: &Rates<'_>,
    associated: bool,
) -> Vec<Law> {
    let prior = joint(plan, associated);
    data.iter()
        .map(|subject| {
            // The records, then the observed covariates' coordinates.
            let own = |id: &str, value: f64| match id {
                "WT" => (3, parameter(plan, "MU_WT"), math::ln(value / 70.0)),
                _ => (4, parameter(plan, "MU_AGE"), value - 40.0),
            };
            let covariates: Vec<_> = subject
                .covariates
                .iter()
                .map(|(id, v)| own(id, *v))
                .collect();
            let f = |latent: &[f64]| {
                let (ka, k, v) = rates(plan, latent);
                let amounts = amounts(subject, &|_| (ka, k));
                let records = amounts.iter().map(|a| a / v);
                records
                    .chain(
                        covariates
                            .iter()
                            .map(|&(index, mean, _)| mean + latent[index]),
                    )
                    .collect()
            };
            let records = observations(subject).len();
            let residual = |mean: &[f64]| {
                let mut r = combined(plan)(mean);
                (records..mean.len()).for_each(|i| r[i][i] = 0.0);
                r
            };
            let mut data = observations(subject);
            data.extend(covariates.iter().map(|&(_, _, z)| z));
            linearized(&f, &prior, &residual, data)
        })
        .collect()
}

/// `-ln |dz / dc|` of the recorded weights on the log transform.
fn recorded_scale(data: &[Subject]) -> f64 {
    let covariates = data.iter().flat_map(|subject| &subject.covariates);
    covariates
        .filter(|(id, _)| id == "WT")
        .map(|(_, value)| math::ln(*value))
        .sum()
}

#[test]
fn observed_covariates_are_records_of_the_joint_law_and_missing_ones_are_left_out() {
    let events = document("fixtures/frem/one_compartment_oral_frem.events.json");
    let data = subjects(&events);
    let observed: Vec<usize> = data.iter().map(|s| s.covariates.len()).collect();
    assert!(observed.contains(&2) && observed.iter().any(|&n| n < 2));
    let plan = compile(&document(
        "fixtures/frem/one_compartment_oral_frem.model.json",
    ));
    let population = population(&events);
    let rates = |plan: &ExecutableModelPlan, eta: &[f64]| {
        let v = parameter(plan, "V") * math::exp(eta[1]);
        let k = parameter(plan, "CL") * math::exp(eta[0]) / v;
        (parameter(plan, "Ka") * math::exp(eta[2]), k, v)
    };
    let scale = recorded_scale(&data);
    let found = check(
        &plan,
        &population,
        &|plan| frem_laws(plan, &data, &rates, true),
        scale,
    );
    assert_eq!(
        found.layout.span(FirstOrderBlock::Frem).len(),
        plan.frem_coordinate_dimension()
    );
    // The records and the covariates scored apart.
    let wrong = density(&frem_laws(&plan, &data, &rates, false)) + scale;
    assert!((found.value.unwrap() - wrong).abs() > 0.01, "{wrong}");
    refused_at_the_mode(&plan, &population, "FREM covariates");
}

/// The leaf reads' fold beside the covariates' coordinates.
#[test]
fn a_leaf_read_folds_beside_the_covariates() {
    let events = document("fixtures/frem/one_compartment_oral_frem.events.json");
    let data = subjects(&events);
    let plan = compile(&leaf_model(
        "fixtures/frem/one_compartment_oral_frem.model.json",
        false,
    ));
    check(
        &plan,
        &population(&events),
        &|plan| frem_laws(plan, &data, &leaf_rates, true),
        recorded_scale(&data),
    );
}

#[test]
fn a_categorical_or_ordinal_covariate_is_refused_by_name() {
    for (name, needle) in [
        ("one_compartment_oral_frem_categorical", "categorical"),
        ("linear_ordinal", "ordinal"),
    ] {
        let plan = compile(&document(&format!("fixtures/frem/{name}.model.json")));
        let population = population(&document(&format!("fixtures/frem/{name}.events.json")));
        let error = evaluation(&plan, &population, LinearizationPoint::Zero, 1)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains(needle) || error.contains("mixture"),
            "{name}: {error}"
        );
        let layout = mantra_information::first_order_gaussian_layout(&plan);
        let error = layout.unwrap_err().to_string();
        assert!(error.contains(needle), "{name}: {error}");
    }
}

const NOISE: &str = "validation/differential_classes/slices/sde/oral_process_noise";

/// Central amounts of an Ornstein-Uhlenbeck process fed by first-order absorption: covariance
/// `s^2 (1 - e^{-2 k min(t, u)}) / (2 k) e^{-k |t - u|}`, and the measurement's variance; then an
/// observed weight's coordinate, where the plan has one.
fn noise_laws(plan: &ExecutableModelPlan, data: &[Subject], correlated: bool) -> Vec<Law> {
    data.iter()
        .map(|subject| {
            let weight = subject
                .covariates
                .first()
                .map(|(_, value)| math::ln(value / 70.0));
            let f = |eta: &[f64]| {
                let rates = (
                    parameter(plan, "KA"),
                    parameter(plan, "K") * math::exp(eta[0]),
                );
                let mut mean = amounts(subject, &|_| rates);
                mean.extend(weight.map(|_| parameter(plan, "MU_WT") + eta[1]));
                mean
            };
            let times: Vec<f64> = subject
                .records
                .iter()
                .filter(|(_, r)| r.is_ok())
                .map(|(t, _)| *t)
                .collect();
            let (k, s) = (parameter(plan, "K"), parameter(plan, "SW"));
            let error = parameter(plan, "SE").powi(2);
            let residual = |_: &[f64]| {
                let n = times.len();
                let whole = n + usize::from(weight.is_some());
                (0..whole)
                    .map(|i| {
                        (0..whole)
                            .map(|j| {
                                if i.max(j) == n {
                                    return 0.0;
                                }
                                let (t, u) = (times[i], times[j]);
                                let process = s * s * (1.0 - math::exp(-2.0 * k * t.min(u)))
                                    / (2.0 * k)
                                    * math::exp(-k * (t - u).abs());
                                match i == j {
                                    true => process + error,
                                    false if correlated => process,
                                    false => 0.0,
                                }
                            })
                            .collect()
                    })
                    .collect()
            };
            let mut data = observations(subject);
            data.extend(weight);
            let prior = match plan.frem() {
                Some(_) => joint(plan, true),
                None => plan.omega.clone(),
            };
            linearized(&f, &prior, &residual, data)
        })
        .collect()
}

/// The slice's events with numbers near the curve in place of its templates.
fn noise_events() -> Value {
    let mut events = document(&format!("{NOISE}.events.json"));
    for (i, record) in events["records"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .filter(|record| record["kind"] == "observation")
        .enumerate()
    {
        let t = record["time"].as_f64().unwrap();
        let curve = 114.0 * (math::exp(-0.15 * t) - math::exp(-1.2 * t));
        record["value"] = json!(curve + [3.0, -4.0, 1.5, 6.0, -2.5][i % 5]);
    }
    events
}

#[test]
fn process_noise_gives_the_records_their_kalman_covariance() {
    let events = noise_events();
    let data = subjects(&events);
    let plan = compile(&document(&format!("{NOISE}.model.json")));
    let population = population(&events);
    let found = check(
        &plan,
        &population,
        &|plan| noise_laws(plan, &data, true),
        0.0,
    );
    assert_eq!(found.declaration.observation_scales[0].scale, "natural");
    // The records scored as independent given the effects.
    let wrong = density(&noise_laws(&plan, &data, false));
    assert!((found.value.unwrap() - wrong).abs() > 0.1, "{wrong}");
    refused_at_the_mode(&plan, &population, "custom likelihood");
}

/// A covariate's record joins the correlated ones, uncorrelated with them given the effects.
#[test]
fn a_covariate_joins_records_with_process_noise() {
    let mut events = noise_events();
    let weights = [61.0, 84.0, 75.0, 70.0, 92.0];
    let mut seen: Vec<String> = Vec::new();
    for record in events["records"].as_array().unwrap() {
        let id = record["subject"].as_str().unwrap().to_string();
        if !seen.contains(&id) {
            seen.push(id);
        }
    }
    let records = events["records"].as_array_mut().unwrap();
    // The last subject's weight is not recorded.
    for (index, id) in seen.iter().enumerate().rev() {
        let mut record = json!({"subject": id, "time": 0.0, "source_row": 1000 + index,
            "kind": "covariate_value", "covariate": "WT"});
        if index + 1 < seen.len() {
            record["value"] = json!(weights[index % weights.len()]);
        } else {
            record["missing"] = json!("not_recorded");
        }
        let first = records
            .iter()
            .position(|r| r["subject"] == json!(id))
            .unwrap();
        records.insert(first, record);
    }
    events["covariates"] = json!([{"id": "WT",
        "value": {"type": "numeric", "unit": "kg", "lower": 0.5, "upper": 400.0},
        "missingness": {"policy": "explicit_states", "states": ["not_recorded"]}}]);
    let mut model = document(&format!("{NOISE}.model.json"));
    let science = &mut model["scientific_model"];
    science["random_effects"][0]["effects"] = json!(["ETA_K", "Z_WT"]);
    science["random_effects"][0]["covariance"] = json!([[0.09, 0.03], [0.03, 0.04]]);
    science["parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "MU_WT", "value": 0.02,
        "unit": {"symbol": "1"}, "domain": "real", "role": "covariate_mean"}));
    science["frem"] = json!({"covariates": [{"effect": "Z_WT", "covariate": "WT",
        "transform": {"kind": "log", "reference": 70.0}, "unit": {"symbol": "kg"},
        "mean": "MU_WT"}]});
    let data = subjects(&events);
    let plan = compile(&model);
    let population = population(&events);
    let found = check(
        &plan,
        &population,
        &|plan| noise_laws(plan, &data, true),
        recorded_scale(&data),
    );
    let wrong = density(&noise_laws(&plan, &data, false)) + recorded_scale(&data);
    assert!((found.value.unwrap() - wrong).abs() > 0.1, "{wrong}");
}

/// Process noise beside a free `omega` read has no differentiated covariance and is refused.
#[test]
fn process_noise_beside_a_leaf_read_is_refused_by_name() {
    let mut model = document(&format!("{NOISE}.model.json"));
    model["scientific_model"]["individual_parameters"][0]["expression"] = json!({"op": "multiply",
        "args": [{"op": "fixed", "id": "KA"}, {"op": "exp", "arg":
            {"op": "omega", "block": "IIV", "row": "ETA_K", "col": "ETA_K", "form": "variance"}}]});
    let plan = compile(&model);
    let population = population(&document(&format!("{NOISE}.events.json")));
    let error = evaluation(&plan, &population, LinearizationPoint::Zero, 1)
        .unwrap_err()
        .to_string();
    assert!(error.contains("omega"), "{error}");
}

/// The Kalman law's fixed-effect information belongs to a plan with process noise, and holds the
/// random effects where it is told: a subject with no mode there is named, never read at zero.
#[test]
fn the_kalman_information_refuses_another_law_and_a_subject_with_no_mode() {
    use mantra_information::kalman_information::{conditional_fixed_information, ConditionalPoint};
    let slice = "validation/differential_classes/slices/sde/oral_process_noise";
    let mut model = document(&format!("{slice}.model.json"));
    let population = population(&document(&format!("{slice}.events.json")));
    let policy = RuntimePolicy::default();
    let nobody = std::collections::BTreeMap::new();
    let read = |model: &Value, point| {
        conditional_fixed_information(&compile(model), &population, &policy, point)
    };
    let at_zero = read(&model, ConditionalPoint::Zero).unwrap();
    assert!((0..at_zero.len()).all(|a| at_zero[a][a] > 0.0));
    let error = read(&model, ConditionalPoint::Modes(&nobody)).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("has no conditional mode to hold"),
        "{error}"
    );
    let component = model["scientific_model"]["components"][0].as_object_mut();
    component.unwrap().remove("process_noise").unwrap();
    let error = read(&model, ConditionalPoint::Zero).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("needs a plan with process noise"),
        "{error}"
    );
}
