//! Runtime/iteration-count comparison between the damped-Newton/diagonal-observed-curvature
//! optimizers and their Fisher-preconditioned counterparts, for `validation/population/`.
//!
//! Run with `cargo run --release -p mantra-fit --example optimizer_runtime` and paste the
//! printed table into `validation/population/optimizer_runtime.md` when the underlying
//! algorithms change enough to move the numbers.

use mantra_types::math;
use std::time::Instant;

use mantra_data::{compile_events, EventKind, EventRecord, SegmentedPopulation};
use mantra_engine::evaluate_subject;
use mantra_fit::{fit_fisher, fit_natural_gradient, FitConfig};
use mantra_model::{
    load_model_package, AdministrationRoute, EtaOptimizerMode, ExecutableModelPlan,
    ObservationLikelihood, RuntimePolicy, StructuralComponent,
};
use mantra_types::{SemanticId, SubjectId};

fn iv_model(cl: f64, v: f64, omega: [[f64; 2]; 2], sigma_add: f64) -> ExecutableModelPlan {
    let bytes = include_bytes!("../../../fixtures/one_compartment_oral.model.v1alpha1.json");
    let mut package = load_model_package(bytes).unwrap().package;
    package
        .scientific_model
        .parameters
        .retain(|parameter| parameter.id.0 != "Ka");
    package
        .scientific_model
        .individual_parameters
        .retain(|parameter| parameter.id.0 != "Ka_i");
    package.scientific_model.random_effects[0].effects.pop();
    package.scientific_model.random_effects[0].covariance =
        omega.iter().map(|row| row.to_vec()).collect();
    let StructuralComponent::OneCompartmentLinear {
        administration,
        absorption_rate,
        ..
    } = &mut package.scientific_model.components[0]
    else {
        unreachable!()
    };
    *administration = Some(AdministrationRoute::IvBolus);
    *absorption_rate = None;
    package
        .scientific_model
        .parameters
        .iter_mut()
        .find(|parameter| parameter.id.0 == "CL")
        .unwrap()
        .value = cl;
    package
        .scientific_model
        .parameters
        .iter_mut()
        .find(|parameter| parameter.id.0 == "V")
        .unwrap()
        .value = v;
    package
        .scientific_model
        .parameters
        .retain(|parameter| parameter.id.0 != "SIGMA_PROP");
    package
        .scientific_model
        .parameters
        .iter_mut()
        .find(|parameter| parameter.id.0 == "SIGMA_ADD")
        .unwrap()
        .value = sigma_add;
    package.scientific_model.endpoints[0].likelihood = ObservationLikelihood::AdditiveNormal {
        sigma_add: SemanticId("SIGMA_ADD".into()),
    };
    package.compile().unwrap()
}

fn synthetic_population(
    cl: f64,
    v: f64,
    etas: &[(f64, f64)],
    sigma_add: f64,
    noise_units: &[f64],
) -> SegmentedPopulation {
    let dose = 100.0;
    let times = [0.5, 1.0, 2.0, 4.0, 8.0];
    let mut records = Vec::new();
    let mut source_row = 0;
    for (subject_index, (eta_cl, eta_v)) in etas.iter().enumerate() {
        let subject = SubjectId(format!("subject-{subject_index:02}"));
        records.push(EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: subject.clone(),
            time: 0.0,
            order: Some(0),
            source_row,
            event: EventKind::BolusDose { amount: dose },
        });
        source_row += 1;
        let cl_i = cl * math::exp(*eta_cl);
        let v_i = v * math::exp(*eta_v);
        let k = cl_i / v_i;
        for (time_index, time) in times.iter().enumerate() {
            let prediction = dose / v_i * math::exp(-k * time);
            let noise = noise_units[(subject_index * times.len() + time_index) % noise_units.len()];
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: subject.clone(),
                time: *time,
                order: None,
                source_row,
                event: EventKind::Observation {
                    value: prediction + sigma_add * noise,
                },
            });
            source_row += 1;
        }
    }
    compile_events(&records).unwrap()
}

const ETAS: [(f64, f64); 6] = [
    (-0.20, 0.10),
    (-0.10, -0.10),
    (0.00, 0.15),
    (0.05, -0.05),
    (0.15, 0.05),
    (0.20, -0.15),
];
const NOISE_UNITS: [f64; 5] = [-0.6, 0.3, 0.5, -0.3, 0.2];
const TRUTH_CL: f64 = 4.0;
const TRUTH_V: f64 = 20.0;
const TRUTH_SIGMA_ADD: f64 = 0.1;

fn main() {
    println!("| comparison | metric | value |");
    println!("|---|---|---|");

    // --- Per-subject conditional-mode (EBE) search: damped Newton vs Fisher scoring ---
    let plan = iv_model(
        TRUTH_CL,
        TRUTH_V,
        [[0.05, 0.01], [0.01, 0.04]],
        TRUTH_SIGMA_ADD,
    );
    let population = synthetic_population(TRUTH_CL, TRUTH_V, &ETAS, TRUTH_SIGMA_ADD, &NOISE_UNITS);
    let damped_policy = RuntimePolicy {
        eta_optimizer: EtaOptimizerMode::DampedNewton,
        ..RuntimePolicy::default()
    };
    let fisher_policy = RuntimePolicy {
        eta_optimizer: EtaOptimizerMode::FisherScoring,
        ..RuntimePolicy::default()
    };
    let trust_region_policy = RuntimePolicy {
        eta_optimizer: EtaOptimizerMode::TrustRegion,
        ..RuntimePolicy::default()
    };
    const REPEATS: u32 = 200;
    for (label, policy) in [
        ("damped_newton", &damped_policy),
        ("fisher_scoring", &fisher_policy),
        ("trust_region", &trust_region_policy),
    ] {
        let start = Instant::now();
        let mut total_iterations = 0usize;
        for _ in 0..REPEATS {
            for subject in &population.subjects {
                let evaluation = evaluate_subject(&plan, subject, policy).unwrap();
                total_iterations += evaluation.iterations;
            }
        }
        let elapsed = start.elapsed();
        let calls = REPEATS as usize * population.subjects.len();
        println!(
            "| eta (EBE) search, {} subjects x {REPEATS} repeats | {label}: mean wall time per subject (us) | {:.2} |",
            population.subjects.len(),
            elapsed.as_secs_f64() * 1e6 / calls as f64
        );
        println!(
            "| eta (EBE) search, {} subjects x {REPEATS} repeats | {label}: mean Newton iterations per subject | {:.2} |",
            population.subjects.len(),
            total_iterations as f64 / calls as f64
        );
    }

    // --- Full population fit: fit_natural_gradient (partial) vs fit_fisher (full) ---
    let initial = iv_model(3.2, 24.0, [[0.02, 0.0], [0.0, 0.02]], 0.4);
    let config = FitConfig {
        max_iterations: 60,
        ..FitConfig::default()
    };
    let start = Instant::now();
    let natural = fit_natural_gradient(&initial, &population, &damped_policy, &config).unwrap();
    let natural_elapsed = start.elapsed();
    println!(
        "| fit, {} subjects, {} iteration budget | fit_natural_gradient: wall time (s) | {:.3} |",
        population.subjects.len(),
        config.max_iterations,
        natural_elapsed.as_secs_f64()
    );
    println!(
        "| fit, {} subjects, {} iteration budget | fit_natural_gradient: final objective | {:.4} |",
        population.subjects.len(),
        config.max_iterations,
        natural.objective
    );

    let start = Instant::now();
    let fisher = fit_fisher(&initial, &population, &fisher_policy, &config).unwrap();
    let fisher_elapsed = start.elapsed();
    println!(
        "| fit, {} subjects, {} iteration budget | fit_fisher: wall time (s) | {:.3} |",
        population.subjects.len(),
        config.max_iterations,
        fisher_elapsed.as_secs_f64()
    );
    println!(
        "| fit, {} subjects, {} iteration budget | fit_fisher: final objective | {:.4} |",
        population.subjects.len(),
        config.max_iterations,
        fisher.objective
    );
}
