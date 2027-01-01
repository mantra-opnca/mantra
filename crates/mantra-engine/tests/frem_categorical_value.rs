//! Issue #302, value path: categorical FREM covariates under the general location model against
//! an independent oracle.
//!
//! A `generic_ode` ramp linear in the response effects with additive-normal residuals makes each
//! cell's term exactly Gaussian in the stacked vector `(y_i, z_iO)`, so the joint objective must
//! equal `mantra-reference`'s finite sum over the cells a subject's observed categories allow,
//! each the dense stacked Gaussian at that cell's shifted means and weighted by its probability:
//! no mixture posterior, no change of variable, no Laplace term. Covered: a four-level nominal
//! covariate with every category pattern (observed, missing) crossed with the continuous
//! covariates' patterns; a binary covariate with no continuous covariate at all; two categorical
//! covariates with a declared interaction and partially missing categories.

use mantra_data::{
    compile_event_document, load_event_document, SegmentedPopulation, SubjectEvents,
};
use mantra_engine::conditional_sampler::{class_log_terms, class_plans, subject_whitening};
use mantra_engine::covariates::{bind_series_backed_covariates, bind_subject_covariates};
use mantra_engine::evaluate_population;
use mantra_model::frem_categorical::CompiledFremCategories;
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, RuntimePolicy,
};
use mantra_reference::frem::{
    reference_frem_categorical_subject_loglik, ReferenceCovariateTransform, ReferenceFremCell,
    ReferenceFremSubject,
};
use mantra_types::math;
use serde_json::{json, Value};

fn compile(document: &Value) -> mantra_types::Result<ExecutableModelPlan> {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
}

fn population(document: &Value) -> SegmentedPopulation {
    let loaded = load_event_document(&serde_json::to_vec(document).unwrap()).unwrap();
    compile_event_document(&loaded.document).unwrap()
}

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-11,
        eta_max_iterations: 400,
        ..RuntimePolicy::default()
    }
}

const DOSE: f64 = 10.0;
const R1: f64 = 0.8;
const R2: f64 = -0.4;
const SIG1: f64 = 0.9;
const SIG2: f64 = 0.6;
const MU: [f64; 2] = [0.05, 3.0];
/// Joint over (ETA1, ETA2, Z_WT, Z_AGE): the within-cell covariance every cell shares.
const OMEGA: [[f64; 4]; 4] = [
    [0.30, 0.12, 0.06, -1.1],
    [0.12, 0.20, 0.02, 0.4],
    [0.06, 0.02, 0.05, 0.5],
    [-1.1, 0.4, 0.5, 90.0],
];

/// A categorical covariate of a test model: its levels (the first is the reference) and the
/// shifts of each non-reference level, `(level, target, parameter, value)`.
struct Categorical {
    id: &'static str,
    levels: &'static [&'static str],
}

/// A declared shift: the term's levels by covariate, its target and value.
struct Shift {
    term: Vec<(&'static str, &'static str)>,
    target: &'static str,
    parameter: &'static str,
    value: f64,
}

struct Design {
    continuous: bool,
    categorical: Vec<Categorical>,
    shifts: Vec<Shift>,
    /// The non-reference cells' logits, `(levels, value)`.
    logits: Vec<(Vec<(&'static str, &'static str)>, f64)>,
}

fn parameter(id: &str, value: f64, unit: &str, role: &str) -> Value {
    json!({"id": id, "value": value, "unit": {"symbol": unit}, "domain": "real", "role": role})
}

fn model(design: &Design) -> Value {
    let mut parameters = vec![
        parameter("R1", R1, "1", "structural"),
        parameter("R2", R2, "1", "structural"),
        json!({"id": "SIG1", "value": SIG1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}),
        json!({"id": "SIG2", "value": SIG2, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}),
    ];
    let (effects, covariance): (Vec<&str>, Vec<Vec<f64>>) = if design.continuous {
        parameters.push(parameter("MU_WT", MU[0], "1", "covariate_mean"));
        parameters.push(parameter("MU_AGE", MU[1], "a", "covariate_mean"));
        (
            vec!["ETA1", "ETA2", "Z_WT", "Z_AGE"],
            OMEGA.iter().map(|row| row.to_vec()).collect(),
        )
    } else {
        (
            vec!["ETA1", "ETA2"],
            OMEGA.iter().take(2).map(|row| row[..2].to_vec()).collect(),
        )
    };
    for shift in &design.shifts {
        let unit = if shift.target == "Z_AGE" { "a" } else { "1" };
        parameters.push(parameter(
            shift.parameter,
            shift.value,
            unit,
            "covariate_level_shift",
        ));
    }
    let mut logits = Vec::new();
    for (index, (levels, value)) in design.logits.iter().enumerate() {
        let id = format!("LOGIT_{index}");
        parameters.push(parameter(&id, *value, "1", "covariate_cell_logit"));
        let levels: serde_json::Map<String, Value> = levels
            .iter()
            .map(|(c, l)| (c.to_string(), json!(l)))
            .collect();
        logits.push(json!({"levels": levels, "parameter": id}));
    }
    let main = |covariate: &str, level: &str| {
        design
            .shifts
            .iter()
            .filter(|s| s.term == [(covariate, level)])
            .map(|s| (s.target.to_string(), json!(s.parameter)))
            .collect::<serde_json::Map<String, Value>>()
    };
    let categorical: Vec<Value> = design
        .categorical
        .iter()
        .map(|c| {
            let shifts: Vec<Value> = c.levels[1..]
                .iter()
                .filter(|level| !main(c.id, level).is_empty())
                .map(|level| json!({"level": level, "parameters": main(c.id, level)}))
                .collect();
            json!({"covariate": c.id, "levels": c.levels, "reference": c.levels[0],
                   "model": {"kind": "general_location", "shifts": shifts}})
        })
        .collect();
    let mut terms: Vec<&Vec<(&str, &str)>> = Vec::new();
    for shift in design.shifts.iter().filter(|s| s.term.len() > 1) {
        if !terms.contains(&&shift.term) {
            terms.push(&shift.term);
        }
    }
    let interactions: Vec<Value> = terms
        .into_iter()
        .map(|term| {
            let levels: serde_json::Map<String, Value> = term
                .iter()
                .map(|(c, l)| (c.to_string(), json!(l)))
                .collect();
            let parameters: serde_json::Map<String, Value> = design
                .shifts
                .iter()
                .filter(|s| s.term == *term)
                .map(|s| (s.target.to_string(), json!(s.parameter)))
                .collect();
            json!({"covariates": term.iter().map(|(c, _)| c).collect::<Vec<_>>(),
                   "shifts": [{"levels": levels, "parameters": parameters}]})
        })
        .collect();
    let mut frem = json!({"categorical": categorical, "cells": {"logits": logits}});
    if !interactions.is_empty() {
        frem["interactions"] = json!(interactions);
    }
    if design.continuous {
        frem["covariates"] = json!([
            {"effect": "Z_WT", "covariate": "WT", "transform": {"kind": "log", "reference": 70.0},
             "unit": {"symbol": "kg"}, "mean": "MU_WT"},
            {"effect": "Z_AGE", "covariate": "AGE", "transform": {"kind": "identity", "reference": 40.0},
             "unit": {"symbol": "a"}, "mean": "MU_AGE"}
        ]);
    }
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "frem-categorical-exact",
            "parameters": parameters,
            "random_effects": [{"id": "IIV", "effects": effects, "covariance": covariance}],
            "individual_parameters": [
                {"id": "r1_i", "unit": {"symbol": "1"}, "expression": {"op": "add", "args": [
                    {"op": "fixed", "id": "R1"}, {"op": "random_effect", "id": "ETA1"}]}},
                {"id": "r2_i", "unit": {"symbol": "1"}, "expression": {"op": "add", "args": [
                    {"op": "fixed", "id": "R2"}, {"op": "random_effect", "id": "ETA2"}]}}
            ],
            "components": [{
                "kind": "generic_ode", "id": "PK", "compartments": ["Central", "Periph"],
                "derivatives": [{"op": "individual", "id": "r1_i"}, {"op": "individual", "id": "r2_i"}],
                "dosing": {"mode": "direct", "dose_compartment": "Central"}
            }],
            "endpoints": [
                {"id": "DV1", "component": "PK", "prediction": {"compartment": {"id": "Central"}},
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIG1"}},
                {"id": "DV2", "component": "PK", "prediction": {"compartment": {"id": "Periph"}},
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIG2"}}
            ],
            "frem": frem
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })
}

struct Subject {
    name: &'static str,
    observations: Vec<(f64, usize, f64)>,
    continuous: [Option<f64>; 2],
    categories: Vec<Option<&'static str>>,
}

fn observations(seed: usize) -> Vec<(f64, usize, f64)> {
    let patterns = [
        vec![
            (1.0, 0, 18.4),
            (3.0, 0, 11.5),
            (1.0, 1, -0.2),
            (6.0, 1, -1.5),
        ],
        vec![(2.0, 0, 13.1), (5.0, 0, 15.2), (5.0, 1, -3.0)],
        vec![(1.5, 0, 9.9), (4.0, 1, 0.7)],
        vec![(1.0, 0, 11.0), (2.0, 1, -1.0), (7.0, 1, -0.1)],
    ];
    patterns[seed % patterns.len()].clone()
}

fn events(design: &Design, subjects: &[Subject]) -> Value {
    let mut records = Vec::new();
    for subject in subjects {
        let mut row = 0;
        let mut push = |record: Value, records: &mut Vec<Value>| {
            let mut record = record;
            record["subject"] = json!(subject.name);
            record["order"] = Value::Null;
            record["source_row"] = json!(row);
            records.push(record);
            row += 1;
        };
        if design.continuous {
            for (id, value) in [
                ("WT", subject.continuous[0]),
                ("AGE", subject.continuous[1]),
            ] {
                let mut record = json!({"time": 0.0, "kind": "covariate_value", "covariate": id});
                match value {
                    Some(value) => record["value"] = json!(value),
                    None => record["missing"] = json!("not_recorded"),
                }
                push(record, &mut records);
            }
        }
        for (covariate, level) in design.categorical.iter().zip(&subject.categories) {
            let mut record =
                json!({"time": 0.0, "kind": "covariate_value", "covariate": covariate.id});
            match level {
                Some(level) => record["value"] = json!(level),
                None => record["missing"] = json!("not_recorded"),
            }
            push(record, &mut records);
        }
        push(
            json!({"time": 0.0, "kind": "dose", "administration": "iv", "amount": DOSE}),
            &mut records,
        );
        for (time, endpoint, value) in &subject.observations {
            let endpoint = ["DV1", "DV2"][*endpoint];
            push(
                json!({"time": time, "kind": "observation", "value": value,
                       "endpoint": endpoint}),
                &mut records,
            );
        }
    }
    let missing = json!({"policy": "explicit_states", "states": ["not_recorded"]});
    let mut covariates: Vec<Value> = design
        .categorical
        .iter()
        .map(|c| {
            json!({"id": c.id, "value": {"type": "categorical", "levels": c.levels},
                        "missingness": missing})
        })
        .collect();
    if design.continuous {
        covariates.push(
            json!({"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 0.001},
                               "missingness": missing}),
        );
        covariates.push(
            json!({"id": "AGE", "value": {"type": "numeric", "unit": "a", "lower": 0.0},
                               "missingness": missing}),
        );
    }
    json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "1", "concentration": "1"},
        "covariates": covariates,
        "records": records
    })
}

/// Every cell of `design`, with its probability and shifts, built here from the declaration and
/// never from the compiled cell table.
/// A cell: its levels, its probability, and its shifts of the response effects and of the
/// covariate coordinates.
type OracleCell = (Vec<usize>, f64, [f64; 2], [f64; 2]);

fn oracle_cells(design: &Design) -> Vec<OracleCell> {
    let mut cells: Vec<Vec<usize>> = vec![Vec::new()];
    for covariate in &design.categorical {
        cells = cells
            .into_iter()
            .flat_map(|cell| {
                (0..covariate.levels.len()).map(move |level| {
                    let mut cell = cell.clone();
                    cell.push(level);
                    cell
                })
            })
            .collect();
    }
    let level_of = |cell: &[usize], covariate: &str| {
        let index = design
            .categorical
            .iter()
            .position(|c| c.id == covariate)
            .unwrap();
        design.categorical[index].levels[cell[index]]
    };
    let logit = |cell: &[usize]| {
        design
            .logits
            .iter()
            .find(|(levels, _)| levels.iter().all(|(c, l)| level_of(cell, c) == *l))
            .map_or(0.0, |(_, value)| *value)
    };
    let total: f64 = cells
        .iter()
        .map(|cell| mantra_types::math::exp(logit(cell)))
        .sum();
    cells
        .iter()
        .map(|cell| {
            let mut eta = [0.0; 2];
            let mut z = [0.0; 2];
            for shift in &design.shifts {
                if shift.term.iter().all(|(c, l)| level_of(cell, c) == *l) {
                    match shift.target {
                        "ETA1" => eta[0] += shift.value,
                        "ETA2" => eta[1] += shift.value,
                        "Z_WT" => z[0] += shift.value,
                        "Z_AGE" => z[1] += shift.value,
                        other => panic!("unknown target {other}"),
                    }
                }
            }
            (
                cell.clone(),
                mantra_types::math::exp(logit(cell)) / total,
                eta,
                z,
            )
        })
        .collect()
}

fn oracle_nll(design: &Design, subject: &Subject) -> f64 {
    let y: Vec<f64> = subject.observations.iter().map(|o| o.2).collect();
    let mean: Vec<f64> = subject
        .observations
        .iter()
        .map(|&(t, e, _)| if e == 0 { DOSE + R1 * t } else { R2 * t })
        .collect();
    let residual: Vec<f64> = subject
        .observations
        .iter()
        .map(|&(_, e, _)| if e == 0 { SIG1 * SIG1 } else { SIG2 * SIG2 })
        .collect();
    let loading: Vec<Vec<f64>> = subject
        .observations
        .iter()
        .map(|&(t, e, _)| if e == 0 { vec![t, 0.0] } else { vec![0.0, t] })
        .collect();
    let categories: Vec<Option<usize>> = design
        .categorical
        .iter()
        .zip(&subject.categories)
        .map(|(c, level)| level.map(|level| c.levels.iter().position(|l| *l == level).unwrap()))
        .collect();
    let cells = oracle_cells(design);
    let continuous = usize::from(design.continuous) * 2;
    let cells: Vec<ReferenceFremCell<'_>> = cells
        .iter()
        .map(|(levels, probability, eta, z)| ReferenceFremCell {
            levels,
            probability: *probability,
            eta_shift: eta,
            z_shift: &z[..continuous],
        })
        .collect();
    let omega: Vec<Vec<f64>> = OMEGA
        .iter()
        .take(2 + continuous)
        .map(|row| row[..2 + continuous].to_vec())
        .collect();
    let transforms = [
        ReferenceCovariateTransform::Log { reference: 70.0 },
        ReferenceCovariateTransform::Identity { reference: 40.0 },
    ];
    -reference_frem_categorical_subject_loglik(
        &ReferenceFremSubject {
            y: &y,
            mean: &mean,
            residual_variance: &residual,
            loading: &loading,
            covariates: &subject.continuous[..continuous],
            unit_scale: &[1.0, 1.0][..continuous],
        },
        &categories,
        &cells,
        &omega,
        &MU[..continuous],
        &transforms[..continuous],
    )
}

/// Minus the log of the conditional sampler's target (issue #494) integrated over the whitened
/// effects. Each cell's log term less `z'z / 2` is a quadratic here, so its value and central
/// differences at zero give its integral exactly; `p(y, z_O)` is the cells' sum.
fn integrated_sampler_target(plan: &ExecutableModelPlan, subject: &SubjectEvents) -> f64 {
    let bound = bind_subject_covariates(plan, subject).unwrap();
    let plan = bound.as_ref().unwrap_or(plan);
    let classes = class_plans(plan, subject).unwrap();
    let whitening = subject_whitening(plan).unwrap();
    let solver = GenericOdeSolverPolicy::default();
    let at = |a: f64, b: f64| -> Vec<f64> {
        let z = [a, b];
        let eta = whitening.latent(&z);
        let terms = class_log_terms(&classes, subject, &z, &eta, solver).unwrap();
        let prior = 0.5 * (a * a + b * b);
        terms.into_iter().map(|term| term - prior).collect()
    };
    let (centre, corner) = (at(0.0, 0.0), at(1.0, 1.0));
    let (a_up, a_down) = (at(1.0, 0.0), at(-1.0, 0.0));
    let (b_up, b_down) = (at(0.0, 1.0), at(0.0, -1.0));
    let logs: Vec<f64> = (0..classes.len())
        .map(|k| {
            let g = [0.5 * (a_up[k] - a_down[k]), 0.5 * (b_up[k] - b_down[k])];
            let aa = 2.0 * centre[k] - a_up[k] - a_down[k];
            let bb = 2.0 * centre[k] - b_up[k] - b_down[k];
            let ab = a_up[k] + b_up[k] - corner[k] - centre[k];
            let determinant = aa * bb - ab * ab;
            let form = bb * g[0] * g[0] - 2.0 * ab * g[0] * g[1] + aa * g[1] * g[1];
            centre[k] + 0.5 * form / determinant - 0.5 * math::ln(determinant)
        })
        .collect();
    -math::log_sum_exp(&logs)
}

fn check(design: &Design, subjects: &[Subject]) {
    let population = population(&events(design, subjects));
    let plan =
        bind_series_backed_covariates(compile(&model(design)).unwrap(), &population.declarations)
            .unwrap();
    let evaluation = evaluate_population(&plan, &population, &policy()).unwrap();
    assert_eq!(evaluation.failed_subjects, 0);
    let mut total = 0.0;
    assert_eq!(evaluation.subjects.len(), subjects.len());
    for evaluated in &evaluation.subjects {
        let subject = subjects
            .iter()
            .find(|s| s.name == evaluated.subject.0)
            .unwrap();
        let exact = oracle_nll(design, subject);
        assert!(
            (evaluated.laplace_nll - exact).abs() < 1e-9 * exact.abs().max(1.0),
            "{}: joint objective {} vs exact {exact}",
            subject.name,
            evaluated.laplace_nll
        );
        let mut declared = population.subjects.iter();
        let events = declared.find(|s| s.subject == evaluated.subject).unwrap();
        let sampled = integrated_sampler_target(&plan, events);
        assert!(
            (sampled - exact).abs() < 1e-8 * exact.abs().max(1.0),
            "{}: the sampler's target integrates to {sampled}, not {exact}",
            subject.name
        );
        let evaluated_classes = evaluated
            .mixture
            .as_ref()
            .expect("a categorical FREM subject is a mixture over its cells")
            .classes
            .len();
        let allowed = oracle_cells(design)
            .iter()
            .filter(|(levels, ..)| {
                design
                    .categorical
                    .iter()
                    .zip(&subject.categories)
                    .zip(levels.iter())
                    .all(|((c, observed), &level)| {
                        observed.is_none_or(|observed| c.levels[level] == observed)
                    })
            })
            .count();
        assert_eq!(
            evaluated_classes, allowed,
            "{}: the cells evaluated are the cells its categories allow",
            subject.name
        );
        total += exact;
    }
    let objective = evaluation.objective.unwrap();
    assert!((objective - total).abs() < 1e-9 * total.abs());
    let declaration = evaluation
        .frem
        .as_ref()
        .expect("a FREM objective is declared");
    assert_eq!(declaration.categorical.len(), design.categorical.len());
    assert!(declaration.missing_categories.is_some());
}

fn race() -> Design {
    Design {
        continuous: true,
        categorical: vec![Categorical {
            id: "RACE",
            levels: &["W", "B", "A", "O"],
        }],
        shifts: vec![
            Shift {
                term: vec![("RACE", "B")],
                target: "ETA1",
                parameter: "D_B_E1",
                value: 0.35,
            },
            Shift {
                term: vec![("RACE", "B")],
                target: "Z_WT",
                parameter: "D_B_WT",
                value: -0.12,
            },
            Shift {
                term: vec![("RACE", "B")],
                target: "Z_AGE",
                parameter: "D_B_AGE",
                value: 6.0,
            },
            Shift {
                term: vec![("RACE", "A")],
                target: "ETA2",
                parameter: "D_A_E2",
                value: -0.25,
            },
            Shift {
                term: vec![("RACE", "A")],
                target: "Z_AGE",
                parameter: "D_A_AGE",
                value: -4.0,
            },
            Shift {
                term: vec![("RACE", "O")],
                target: "ETA1",
                parameter: "D_O_E1",
                value: -0.2,
            },
            Shift {
                term: vec![("RACE", "O")],
                target: "ETA2",
                parameter: "D_O_E2",
                value: 0.15,
            },
            Shift {
                term: vec![("RACE", "O")],
                target: "Z_WT",
                parameter: "D_O_WT",
                value: 0.08,
            },
        ],
        logits: vec![
            (vec![("RACE", "B")], -0.5),
            (vec![("RACE", "A")], -1.2),
            (vec![("RACE", "O")], -2.3),
        ],
    }
}

#[test]
fn a_four_level_nominal_covariate_is_the_exact_finite_mixture_over_its_allowed_cells() {
    let design = race();
    let mut subjects = Vec::new();
    let names = [
        "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "s12", "s13", "s14",
        "s15", "s16", "s17", "s18", "s19", "s20",
    ];
    let continuous = [
        [Some(82.0), Some(35.0)],
        [Some(61.0), None],
        [None, Some(57.0)],
        [None, None],
    ];
    let categories = [None, Some("W"), Some("B"), Some("A"), Some("O")];
    let mut index = 0;
    for level in categories {
        for pattern in continuous {
            subjects.push(Subject {
                name: names[index],
                observations: observations(index),
                continuous: pattern,
                categories: vec![level],
            });
            index += 1;
        }
    }
    check(&design, &subjects);
}

#[test]
fn a_binary_covariate_alone_shifts_the_response_effects_and_carries_its_probability() {
    let design = Design {
        continuous: false,
        categorical: vec![Categorical {
            id: "SEX",
            levels: &["M", "F"],
        }],
        shifts: vec![Shift {
            term: vec![("SEX", "F")],
            target: "ETA1",
            parameter: "D_F_E1",
            value: 0.4,
        }],
        logits: vec![(vec![("SEX", "F")], 0.3)],
    };
    let subjects: Vec<Subject> = [Some("M"), Some("F"), None]
        .into_iter()
        .enumerate()
        .map(|(index, level)| Subject {
            name: ["m", "f", "unknown"][index],
            observations: observations(index),
            continuous: [None, None],
            categories: vec![level],
        })
        .collect();
    check(&design, &subjects);
}

#[test]
fn two_categorical_covariates_with_an_interaction_marginalize_the_missing_one() {
    let design = Design {
        continuous: true,
        categorical: vec![
            Categorical {
                id: "SEX",
                levels: &["M", "F"],
            },
            Categorical {
                id: "RACE",
                levels: &["W", "B", "A"],
            },
        ],
        shifts: vec![
            Shift {
                term: vec![("SEX", "F")],
                target: "ETA1",
                parameter: "D_F_E1",
                value: 0.3,
            },
            Shift {
                term: vec![("SEX", "F")],
                target: "Z_WT",
                parameter: "D_F_WT",
                value: -0.15,
            },
            Shift {
                term: vec![("RACE", "B")],
                target: "ETA2",
                parameter: "D_B_E2",
                value: -0.2,
            },
            Shift {
                term: vec![("RACE", "A")],
                target: "Z_AGE",
                parameter: "D_A_AGE",
                value: 5.0,
            },
            Shift {
                term: vec![("SEX", "F"), ("RACE", "B")],
                target: "ETA2",
                parameter: "D_FB_E2",
                value: 0.45,
            },
            Shift {
                term: vec![("SEX", "F"), ("RACE", "B")],
                target: "Z_AGE",
                parameter: "D_FB_AGE",
                value: -7.0,
            },
        ],
        logits: vec![
            (vec![("SEX", "M"), ("RACE", "B")], -0.4),
            (vec![("SEX", "M"), ("RACE", "A")], -1.0),
            (vec![("SEX", "F"), ("RACE", "W")], 0.1),
            (vec![("SEX", "F"), ("RACE", "B")], -0.9),
            (vec![("SEX", "F"), ("RACE", "A")], -1.6),
        ],
    };
    let patterns = [
        (Some("F"), Some("B")),
        (Some("F"), None),
        (None, Some("B")),
        (None, None),
        (Some("M"), Some("A")),
        (Some("M"), None),
    ];
    let names = ["fb", "f_", "_b", "__", "ma", "m_"];
    let subjects: Vec<Subject> = patterns
        .into_iter()
        .enumerate()
        .map(|(index, (sex, race))| Subject {
            name: names[index],
            observations: observations(index),
            continuous: [[Some(75.0), None][index % 2], Some(44.0)],
            categories: vec![sex, race],
        })
        .collect();
    check(&design, &subjects);
}

#[test]
fn the_cell_table_puts_the_reference_cell_last_so_its_chart_coordinates_are_the_logits() {
    let plan = compile(&model(&race())).unwrap();
    let categories = plan.frem().unwrap().categories.as_ref().unwrap();
    assert_eq!(categories.cells.last(), Some(&vec![0]));
    let mixture = plan.population_mixture.as_ref().unwrap();
    let weights = mixture.weights.values();
    let logits = CompiledFremCategories::logits_of(weights);
    for (logit, expected) in logits.iter().zip([-0.5, -1.2, -2.3]) {
        assert!((logit - expected).abs() < 1e-14, "{logit} vs {expected}");
    }
    // A fitted weight survives a recompile: it is written into the logit parameters.
    let moved = plan
        .with_mixture_weights(vec![0.1, 0.2, 0.3, 0.4])
        .unwrap()
        .with_fixed_coordinates(&plan.fixed_coordinates())
        .unwrap();
    let weights = moved.population_mixture.as_ref().unwrap().weights.values();
    for (weight, expected) in weights.iter().zip([0.1, 0.2, 0.3, 0.4]) {
        assert!((weight - expected).abs() < 1e-15, "{weight} vs {expected}");
    }
}

#[test]
fn the_event_document_must_declare_what_the_model_names() {
    let design = race();
    let subjects = vec![Subject {
        name: "s1",
        observations: observations(0),
        continuous: [Some(80.0), Some(40.0)],
        categories: vec![Some("B")],
    }];
    let bind = |events: &Value| {
        bind_series_backed_covariates(
            compile(&model(&design)).unwrap(),
            &population(events).declarations,
        )
        .map(|_| ())
        .unwrap_err()
        .to_string()
    };
    // Levels the data do not declare.
    let mut fewer = events(&design, &subjects);
    fewer["covariates"][0]["value"]["levels"] = json!(["W", "B", "A"]);
    assert!(bind(&fewer).contains("neither more nor fewer"));
    // A categorical covariate the data record as a number.
    let mut numeric = events(&design, &subjects);
    numeric["covariates"][0]["value"] = json!({"type": "numeric", "unit": "1"});
    for record in numeric["records"].as_array_mut().unwrap() {
        if record["covariate"] == "RACE" {
            record["value"] = json!(1.0);
        }
    }
    assert!(bind(&numeric).contains("modelled as categorical"));
    // A continuous covariate the data record as categorical is never a Gaussian surrogate.
    let mut surrogate = events(&design, &subjects);
    surrogate["covariates"][1]["value"] =
        json!({"type": "categorical", "levels": ["light", "heavy"]});
    for record in surrogate["records"].as_array_mut().unwrap() {
        if record["covariate"] == "WT" {
            record["value"] = json!("heavy");
        }
    }
    assert!(bind(&surrogate).contains("never as a Gaussian surrogate"));
}

/// The joint experiment draws each subject's cell from the cell probabilities and its covariates
/// from the cell's means; the conditional one keeps a recorded cell and draws a missing one from
/// its posterior given the recorded continuous covariates.
#[test]
fn simulation_draws_cells_from_their_probabilities_and_their_posteriors() {
    use mantra_engine::frem::{simulate_frem, FremSimulationExperiment};
    let design = race();
    let subjects = vec![
        Subject {
            name: "observed",
            observations: observations(0),
            continuous: [Some(82.0), Some(35.0)],
            categories: vec![Some("A")],
        },
        Subject {
            name: "missing",
            observations: observations(1),
            continuous: [Some(61.0), Some(52.0)],
            categories: vec![None],
        },
    ];
    let population = population(&events(&design, &subjects));
    let plan =
        bind_series_backed_covariates(compile(&model(&design)).unwrap(), &population.declarations)
            .unwrap();
    let config = mantra_engine::simulate::SimulationConfig {
        replicates: 4_000,
        with_residual_noise: false,
        ..Default::default()
    };
    let cells = oracle_cells(&design);
    let level_of = |levels: &std::collections::BTreeMap<String, String>| {
        ["W", "B", "A", "O"]
            .iter()
            .position(|l| *l == levels["RACE"])
            .unwrap()
    };
    let joint = simulate_frem(
        &plan,
        &population,
        &config,
        &policy(),
        "hash",
        FremSimulationExperiment::Joint,
    )
    .unwrap();
    let n = joint.cells.len() as f64;
    assert_eq!(joint.cells.len(), 2 * 4_000);
    for (level, &(_, probability, _, z_shift)) in cells.iter().enumerate() {
        let drawn: Vec<&mantra_engine::frem::SimulatedFremCell> = joint
            .cells
            .iter()
            .filter(|c| level_of(&c.levels) == level)
            .collect();
        let frequency = drawn.len() as f64 / n;
        let se = (probability * (1.0 - probability) / n).sqrt();
        assert!(
            (frequency - probability).abs() < 4.0 * se,
            "level {level}: {frequency} vs {probability}"
        );
        // The weight coordinate's mean in the cell is `MU_WT + delta^z`.
        let coordinates: Vec<f64> = drawn
            .iter()
            .filter_map(|cell| {
                joint
                    .covariates
                    .iter()
                    .find(|c| {
                        c.replicate == cell.replicate
                            && c.subject == cell.subject
                            && c.covariate.0 == "WT"
                    })
                    .map(|c| c.coordinate)
            })
            .collect();
        let mean = coordinates.iter().sum::<f64>() / coordinates.len() as f64;
        let se = (OMEGA[2][2] / coordinates.len() as f64).sqrt();
        assert!(
            (mean - (MU[0] + z_shift[0])).abs() < 4.0 * se,
            "level {level}: weight coordinate mean {mean}"
        );
    }
    let conditional = simulate_frem(
        &plan,
        &population,
        &config,
        &policy(),
        "hash",
        FremSimulationExperiment::ConditionalOnRecordedCovariates,
    )
    .unwrap();
    for cell in conditional
        .cells
        .iter()
        .filter(|c| c.subject.0 == "observed")
    {
        assert_eq!(cell.levels["RACE"], "A");
        assert!(!cell.drawn);
    }
    // The missing subject's cell posterior: `pi_c phi(z_O; mu + delta_c, Omega_OO)`.
    let z = [mantra_types::math::ln(61.0 / 70.0), 52.0 - 40.0];
    let (a, b, d) = (OMEGA[2][2], OMEGA[2][3], OMEGA[3][3]);
    let determinant = a * d - b * b;
    let weights: Vec<f64> = cells
        .iter()
        .map(|&(_, probability, _, shift)| {
            let e = [z[0] - MU[0] - shift[0], z[1] - MU[1] - shift[1]];
            let quadratic =
                (d * e[0] * e[0] - 2.0 * b * e[0] * e[1] + a * e[1] * e[1]) / determinant;
            probability * mantra_types::math::exp(-0.5 * quadratic)
        })
        .collect();
    let total: f64 = weights.iter().sum();
    let missing: Vec<&mantra_engine::frem::SimulatedFremCell> = conditional
        .cells
        .iter()
        .filter(|c| c.subject.0 == "missing")
        .collect();
    assert!(missing.iter().all(|c| c.drawn));
    let n = missing.len() as f64;
    for (level, weight) in weights.iter().enumerate() {
        let posterior = weight / total;
        let frequency = missing
            .iter()
            .filter(|c| level_of(&c.levels) == level)
            .count() as f64
            / n;
        let se = (posterior * (1.0 - posterior) / n).sqrt().max(1e-3);
        assert!(
            (frequency - posterior).abs() < 4.0 * se,
            "level {level}: {frequency} vs posterior {posterior}"
        );
    }
}

#[test]
fn a_categorical_covariate_s_declaration_is_refused_by_name_where_it_has_no_levels() {
    use mantra_data::{DeclaredValueType, MissingnessDeclaration, SeriesDeclaration};
    let design = race();
    let subjects = vec![Subject {
        name: "s1",
        observations: observations(0),
        continuous: [Some(80.0), Some(40.0)],
        categories: vec![Some("B")],
    }];
    let declarations = population(&events(&design, &subjects)).declarations;
    let bind = |declarations: &mantra_data::EventDeclarations| {
        mantra_engine::frem::bind_frem_declarations(compile(&model(&design)).unwrap(), declarations)
            .map(|_| ())
            .unwrap_err()
            .to_string()
    };
    let mut series = declarations.clone();
    series.series.push(SeriesDeclaration {
        id: "RACE".into(),
        value: DeclaredValueType::Categorical {
            levels: vec!["W".into(), "B".into(), "A".into(), "O".into()],
        },
        missingness: MissingnessDeclaration::Forbidden,
    });
    let error = bind(&series);
    assert!(
        error.contains("categorical FREM covariate RACE is declared as a time-varying series"),
        "{error}"
    );
    let mut undeclared = declarations.clone();
    undeclared.covariates.retain(|c| c.id != "RACE");
    let error = bind(&undeclared);
    assert!(
        error.contains("categorical FREM covariate RACE is modelled, but the event document"),
        "{error}"
    );
    let mut marker = declarations.clone();
    marker
        .covariates
        .iter_mut()
        .find(|c| c.id == "RACE")
        .unwrap()
        .value = DeclaredValueType::Marker;
    let error = bind(&marker);
    assert!(
        error.contains(
            "RACE is modelled as categorical, but the event document declares it a marker"
        ),
        "{error}"
    );
}

#[test]
fn a_subject_s_category_is_one_modelled_level_or_a_declared_missing_state() {
    use mantra_data::{EventKind, SeriesValue};
    use mantra_engine::frem::{admissible_classes, subject_categories};
    let design = race();
    let subjects = vec![Subject {
        name: "s1",
        observations: observations(0),
        continuous: [Some(80.0), Some(40.0)],
        categories: vec![Some("A")],
    }];
    let population = population(&events(&design, &subjects));
    let plan =
        bind_series_backed_covariates(compile(&model(&design)).unwrap(), &population.declarations)
            .unwrap();
    let categories = plan.frem().unwrap().categories.clone().unwrap();
    let subject = population.subjects[0].clone();
    // The intact record: level A is index 2, and the only admissible class is its cell.
    assert_eq!(
        subject_categories(&categories, &subject).unwrap(),
        vec![Some(2)]
    );
    let classes = admissible_classes(&plan, &subject).unwrap();
    assert_eq!(classes.len(), 1);
    assert_eq!(categories.cells[classes[0]], vec![2]);
    let race_record = |subject: &mut mantra_data::SubjectEvents| -> usize {
        subject
            .events
            .iter()
            .position(|r| {
                matches!(&r.event, EventKind::CovariateValue { covariate, .. } if covariate == "RACE")
            })
            .unwrap()
    };
    let with_value = |value: SeriesValue| {
        let mut edited = subject.clone();
        let index = race_record(&mut edited);
        if let EventKind::CovariateValue { value: slot, .. } = &mut edited.events[index].event {
            *slot = Some(value);
        }
        subject_categories(&categories, &edited)
            .unwrap_err()
            .to_string()
    };
    let error = with_value(SeriesValue::Level("Z".into()));
    assert!(
        error.contains("subject s1's categorical FREM covariate RACE is Z, which is not one of its modelled levels"),
        "{error}"
    );
    let error = with_value(SeriesValue::Number(2.0));
    assert!(
        error.contains("RACE must be a level or a declared missing state"),
        "{error}"
    );
    let mut doubled = subject.clone();
    let index = race_record(&mut doubled);
    let copy = doubled.events[index].clone();
    doubled.events.push(copy);
    let error = admissible_classes(&plan, &doubled).unwrap_err().to_string();
    assert!(
        error.contains("subject s1 must carry exactly one covariate_value record for categorical FREM covariate RACE"),
        "{error}"
    );
}

/// Issue #512: a read at given effects is made in the cell a subject's records put it in, in closed
/// form here; a subject with no recorded category has no curve of its own.
#[test]
fn metrics_and_outputs_read_a_subject_in_its_recorded_cell() {
    use mantra_engine::derived_metrics::compute_derived_metrics;
    use mantra_engine::output_trace::{compute_output_traces, OutputTraceInputs};
    let design = race();
    let subject = |name, level| Subject {
        name,
        observations: observations(0),
        continuous: [Some(82.0), None],
        categories: vec![level],
    };
    let levels = ["W", "B", "A", "O"];
    let recorded: Vec<Subject> = levels.iter().map(|l| subject(*l, Some(*l))).collect();
    let bind = |subjects: &[Subject]| {
        let population = population(&events(&design, subjects));
        let plan = bind_series_backed_covariates(
            compile(&model(&design)).unwrap(),
            &population.declarations,
        )
        .unwrap();
        (plan, population)
    };
    let (plan, population) = bind(&recorded);
    let end = 4.0;
    let request = |population: Value, experiment: Option<&str>| {
        let mut request = json!({
            "schema_version": "mantra.derived-metric-request/v1alpha2",
            "target": {"endpoint": "DV1"},
            "trajectory": {"kind": "continuous_prediction", "window": {"start": 0.0, "end": end},
                "event_side": "after", "end_event_side": "before"},
            "metrics": [{"id": "auc", "kind": "integral"}],
            "population": population,
            "numerics": {"absolute_tolerance": 1e-10, "relative_tolerance": 1e-10,
                "maximum_refinements": 40}
        });
        if let Some(experiment) = experiment {
            request["frem_experiment"] = json!(experiment);
        }
        serde_json::from_value(request).unwrap()
    };
    let typical = json!({"kind": "typical"});
    let report = compute_derived_metrics(
        &plan,
        &population,
        &request(typical.clone(), None),
        &policy(),
        "hash",
    )
    .unwrap();
    let traces_request = serde_json::from_value(json!({
        "schema_version": "mantra.output-trace-request/v1alpha1",
        "context": {"kind": "typical_for_subject"},
        "schedule": {"kind": "times", "values": [end], "event_side": "after"},
        "row_quantities": [
            {"id": "C", "source": {"kind": "endpoint_prediction", "endpoint": "DV1"}},
            {"id": "R", "source": {"kind": "individual_parameter", "parameter": "r1_i"}}]
    }))
    .unwrap();
    let inputs = || OutputTraceInputs {
        model_hash: "hash".into(),
        event_fingerprint: "e".into(),
        solver: GenericOdeSolverPolicy::default(),
        threads: 1,
        evaluation: None,
    };
    let traces = compute_output_traces(&plan, &population, &traces_request, &inputs()).unwrap();
    let cells = oracle_cells(&design);
    for (position, level) in levels.iter().enumerate() {
        let rate = R1 + cells.iter().find(|cell| cell.0 == [position]).unwrap().2[0];
        let result = report
            .results
            .iter()
            .find(|r| r.subject.0 == *level)
            .unwrap();
        let area = result.metrics[0].value.unwrap();
        let exact = DOSE * end + 0.5 * rate * end * end;
        assert!(
            (area - exact).abs() < 1e-8,
            "{level}: {area} against {exact}"
        );
        let row = traces.rows.iter().find(|r| r.subject == *level).unwrap();
        let read = |quantity: usize| row.values[quantity].value.unwrap();
        assert!((read(1) - rate).abs() < 1e-12, "{level}: {}", read(1));
        assert!(
            (read(0) - (DOSE + rate * end)).abs() < 1e-8,
            "{level}: {}",
            read(0)
        );
    }

    let (plan, population) = bind(&[subject("none", None)]);
    let refused = compute_derived_metrics(
        &plan,
        &population,
        &request(typical, None),
        &policy(),
        "hash",
    )
    .unwrap_err()
    .to_string();
    assert!(refused.contains("has no recorded RACE"), "{refused}");

    // Drawn jointly, it is in each cell as often as the cell is probable.
    let draws = 4_000;
    let drawn = json!({"kind": "population", "draws": draws, "seed": 5});
    let report = compute_derived_metrics(
        &plan,
        &population,
        &request(drawn, Some("joint")),
        &policy(),
        "hash",
    )
    .unwrap();
    for (levels_of, probability, _, _) in &cells {
        let level = levels[levels_of[0]];
        let count = report
            .results
            .iter()
            .filter(|r| r.frem.as_ref().unwrap().cell["RACE"] == level)
            .count() as f64;
        let n = draws as f64;
        let se = (probability * (1.0 - probability) / n).sqrt();
        assert!(
            (count / n - probability).abs() < 4.0 * se,
            "{level}: {} against {probability}",
            count / n
        );
    }
}

/// Issue #512: the cells of a categorical covariate are a mixture's classes, each with its own
/// schedule. The same dose written as a supplied record gives the same objective, subject by
/// subject, whether a category is recorded or missing.
#[test]
fn a_models_own_doses_are_given_in_every_cell() {
    let design = race();
    let subjects = vec![
        Subject {
            name: "observed",
            observations: observations(0),
            continuous: [Some(82.0), Some(35.0)],
            categories: vec![Some("B")],
        },
        Subject {
            name: "missing",
            observations: observations(1),
            continuous: [Some(61.0), None],
            categories: vec![None],
        },
    ];
    let document = events(&design, &subjects);
    let mut supplied = document.clone();
    for (row, subject) in ["observed", "missing"].into_iter().enumerate() {
        supplied["records"]
            .as_array_mut()
            .unwrap()
            .push(json!({"subject": subject,
            "time": 2.5, "order": null, "source_row": 100 + row, "kind": "dose",
            "administration": "iv", "amount": 3.0}));
    }
    let mut ruled = model(&design);
    ruled["scientific_model"]["model_events"] = json!([{"id": "again",
        "trigger": {"kind": "state_start"},
        "events": [{"delay": {"source": "literal", "value": 2.5}, "unit": {"symbol": "h"},
            "action": {"kind": "dose", "administration": "iv",
                "amount": {"source": "literal", "value": 3.0}}}]}]);
    let evaluate = |model: &Value, document: &Value| {
        let population = population(document);
        let plan = bind_series_backed_covariates(compile(model).unwrap(), &population.declarations)
            .unwrap();
        let evaluation = evaluate_population(&plan, &population, &policy()).unwrap();
        (plan, population, evaluation)
    };
    let (plan, population, with_rule) = evaluate(&ruled, &document);
    let (_, _, with_record) = evaluate(&model(&design), &supplied);
    let (_, _, without) = evaluate(&model(&design), &document);
    for ((rule, record), none) in with_rule
        .subjects
        .iter()
        .zip(&with_record.subjects)
        .zip(&without.subjects)
    {
        let (rule, record) = (rule.laplace_nll, record.laplace_nll);
        assert!(
            (rule - record).abs() < 1e-7 * record.abs(),
            "{rule} against {record}"
        );
        assert!((rule - none.laplace_nll).abs() > 0.1);
    }
    // The schedule of the recorded cell alone, and of each cell a missing category allows.
    let trace =
        mantra_engine::model_events::trace_population(&plan, &population, &Default::default())
            .unwrap();
    let listed = |name: &str| trace.subjects.iter().filter(|s| s.subject == name).count();
    assert_eq!((listed("observed"), listed("missing")), (1, 4));
}
