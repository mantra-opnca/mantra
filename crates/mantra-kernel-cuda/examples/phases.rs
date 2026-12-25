//! Where a batch's time goes on a machine without a device: an importance sample of an example
//! model through the generated C back end, against the engine alone. The middle phase is this
//! machine's one-thread C, not a device; the first and last are what a device run also pays.
//!
//! Usage: phases MODEL SUBJECTS DRAWS
#[cfg(unix)]
#[path = "../support/host_c.rs"]
mod host_c;

#[cfg(unix)]
fn main() {
    use mantra_engine::ode_batch::Installed;
    use mantra_model::{load_model_package, GenericOdeSolverMethod, GenericOdeSolverPolicy};
    use std::time::Instant;

    let args: Vec<String> = std::env::args().skip(1).collect();
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/models")
        .join(&args[0]);
    let (subjects, draws): (usize, usize) = (args[1].parse().unwrap(), args[2].parse().unwrap());
    let read = |file: &str| std::fs::read(directory.join(file)).unwrap();
    let plan = load_model_package(&read("model.json"))
        .unwrap()
        .package
        .compile()
        .unwrap();
    let events = mantra_data::load_event_document(&read("events.json"))
        .unwrap()
        .document;
    let events = mantra_data::compile_event_document(&events).unwrap();
    let plan = mantra_engine::covariates::bind_series_backed_covariates(plan, &events.declarations)
        .unwrap();
    let solver = GenericOdeSolverPolicy {
        value_only: GenericOdeSolverMethod::Tsit45Jet,
        ..Default::default()
    };
    let population: Vec<_> = (0..subjects)
        .map(|at| (&plan, &events.subjects[at % events.subjects.len()]))
        .collect();
    let items: Vec<usize> = (0..subjects * draws).map(|item| item / draws).collect();
    let latent = |item: usize| -> Vec<f64> {
        (0..plan.eta_ids.len())
            .map(|at| ((item * 7 + at * 3 + 1) % 11) as f64 / 20.0 - 0.25)
            .collect()
    };
    let run = || {
        mantra_engine::ode_batch::batched(
            mantra_exec::Axis::Draw,
            &solver,
            &population,
            &items,
            |item| {
                mantra_engine::observation_nll_at_eta(
                    &plan,
                    population[items[item]].1,
                    &latent(item),
                    solver,
                )
            },
        )
        .unwrap()
        .into_iter()
        .for_each(|nll| assert!(nll.unwrap().is_finite()));
    };
    let installed = Installed::new(std::sync::Arc::new(host_c::HostCompiler::default()));
    for _ in 0..2 {
        let start = Instant::now();
        run();
        let engine = start.elapsed().as_secs_f64();
        let start = Instant::now();
        installed.run(run);
        println!(
            "engine {engine:.3} s, batched {:.3} s, so far {:?}",
            start.elapsed().as_secs_f64(),
            installed.report()
        );
    }
}

#[cfg(not(unix))]
fn main() {
    eprintln!("phases compiles the generated C with the system's compiler: unix only");
}
