//! Issue #49: the exact derivatives of the first-order Fisher-Rao information and of the eta-zero
//! expected FIM in one observation's time, from the observation-rate plan (the readout with its
//! state replaced by the right-hand side) and the information formula on dual numbers, against
//! central differences of the information over moved event documents.

use mantra_data::{compile_events, load_event_document, EventKind, SegmentedPopulation};
use mantra_information::{
    expected_fim_eta_zero_time_derivatives, first_order_fisher_rao_information,
    first_order_fisher_rao_time_derivatives, information_decomposition, observation_rate_package,
    FirstOrderInformationVariant, InformationKind,
};
use mantra_model::{load_model_package, ExecutableModelPlan, ModelPackage, RuntimePolicy};

fn package(bytes: &[u8]) -> ModelPackage {
    load_model_package(bytes).unwrap().package
}

fn population(bytes: &[u8]) -> SegmentedPopulation {
    let events = load_event_document(bytes).unwrap();
    compile_events(&events.document.records).unwrap()
}

const ORAL_EVENTS: &[u8] =
    include_bytes!("../../../validation/design_information/fixtures/oral.events.json");

fn cases() -> Vec<(&'static str, ModelPackage, SegmentedPopulation)> {
    vec![
        (
            "combined",
            package(include_bytes!(
                "../../../validation/design_information/fixtures/oral_combined.model.json"
            )),
            population(ORAL_EVENTS),
        ),
        (
            "proportional",
            package(include_bytes!(
                "../../../validation/design_information/fixtures/oral_proportional.model.json"
            )),
            population(ORAL_EVENTS),
        ),
        (
            "lognormal",
            package(include_bytes!(
                "../../../validation/design_information/fixtures/oral_lognormal.model.json"
            )),
            population(ORAL_EVENTS),
        ),
        (
            "lmm",
            package(include_bytes!(
                "../../../validation/design_information/fixtures/lmm.model.json"
            )),
            population(include_bytes!(
                "../../../validation/design_information/fixtures/lmm.events.json"
            )),
        ),
    ]
}

fn moved(
    population: &SegmentedPopulation,
    subject: usize,
    row: usize,
    dt: f64,
) -> SegmentedPopulation {
    let mut out = population.clone();
    for record in &mut out.subjects[subject].events {
        if record.source_row == row {
            record.time += dt;
        }
    }
    out
}

fn single(population: &SegmentedPopulation, subject: usize) -> SegmentedPopulation {
    SegmentedPopulation {
        subjects: vec![population.subjects[subject].clone()],
        total_records: population.subjects[subject].events.len(),
        declarations: population.declarations.clone(),
    }
}

fn assert_close(case: &str, exact: &[Vec<f64>], fd: &[Vec<f64>]) {
    let scale = fd.iter().flatten().fold(1e-300_f64, |m, v| m.max(v.abs()));
    for (a, row) in exact.iter().enumerate() {
        for (b, v) in row.iter().enumerate() {
            assert!(
                (v - fd[a][b]).abs() <= 2e-6 * scale,
                "{case} [{a}][{b}]: exact {v} vs central difference {} (scale {scale})",
                fd[a][b]
            );
        }
    }
}

#[test]
fn first_order_time_derivatives_match_central_differences() {
    let policy = RuntimePolicy::default();
    for (name, package, population) in cases() {
        let plan = package.compile().unwrap();
        let rate: ExecutableModelPlan = observation_rate_package(&package)
            .unwrap()
            .compile()
            .unwrap();
        for variant in [
            FirstOrderInformationVariant::Full,
            FirstOrderInformationVariant::BlockDiagonal,
        ] {
            let exact = first_order_fisher_rao_time_derivatives(
                &plan,
                &rate,
                &population,
                variant,
                &policy,
            )
            .unwrap();
            assert!(!exact.is_empty());
            for derivative in &exact {
                let s = population
                    .subjects
                    .iter()
                    .position(|x| x.subject == derivative.subject)
                    .unwrap();
                let h = 1e-4;
                let info = |dt: f64| {
                    first_order_fisher_rao_information(
                        &plan,
                        &moved(&single(&population, s), 0, derivative.source_row, dt),
                        variant,
                        &policy,
                    )
                    .unwrap()
                    .information
                    .values
                };
                let (up, down) = (info(h), info(-h));
                let fd: Vec<Vec<f64>> = up
                    .iter()
                    .zip(&down)
                    .map(|(u, d)| u.iter().zip(d).map(|(a, b)| (a - b) / (2.0 * h)).collect())
                    .collect();
                assert_close(
                    &format!("{name} {variant:?} row {}", derivative.source_row),
                    &derivative.values,
                    &fd,
                );
            }
        }
    }
}

#[test]
fn eta_zero_time_derivatives_match_central_differences() {
    let policy = RuntimePolicy::default();
    for (name, package, population) in cases() {
        let plan = package.compile().unwrap();
        let rate = observation_rate_package(&package)
            .unwrap()
            .compile()
            .unwrap();
        let exact =
            expected_fim_eta_zero_time_derivatives(&plan, &rate, &population, &policy).unwrap();
        for derivative in &exact {
            let s = population
                .subjects
                .iter()
                .position(|x| x.subject == derivative.subject)
                .unwrap();
            let h = 1e-4;
            let info = |dt: f64| {
                information_decomposition(
                    InformationKind::IndividualExpectedFimAtEtaZero,
                    &plan,
                    &moved(&single(&population, s), 0, derivative.source_row, dt),
                    &policy,
                    1e-6,
                )
                .unwrap()
                .information
                .values
            };
            let (up, down) = (info(h), info(-h));
            let fd: Vec<Vec<f64>> = up
                .iter()
                .zip(&down)
                .map(|(u, d)| u.iter().zip(d).map(|(a, b)| (a - b) / (2.0 * h)).collect())
                .collect();
            assert_close(
                &format!("{name} eta-zero row {}", derivative.source_row),
                &derivative.values,
                &fd,
            );
        }
    }
}

/// An observation during an infusion is refused by name (its compartment has an input the
/// right-hand side does not hold), never differentiated as though there were none.
#[test]
fn an_observation_during_an_infusion_has_no_exact_derivative() {
    let (_, package, mut population) = cases().into_iter().next().unwrap();
    for record in &mut population.subjects[0].events {
        if let EventKind::Dose { duration, .. } = &mut record.event {
            *duration = Some(3.0);
        }
    }
    let plan = package.compile().unwrap();
    let Ok(rate) = observation_rate_package(&package).and_then(|p| p.compile()) else {
        return;
    };
    let error = first_order_fisher_rao_time_derivatives(
        &plan,
        &rate,
        &population,
        FirstOrderInformationVariant::Full,
        &RuntimePolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("infusion"), "{error}");
}
