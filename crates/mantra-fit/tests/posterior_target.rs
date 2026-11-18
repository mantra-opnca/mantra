//! The joint posterior a sampler moves on (issue #304, `docs/extended-inference.md` section 5):
//! its gradient against central differences of its value over population and latent coordinates,
//! its two evaluations against each other, the same bits at 1, 2 and 8 threads, and every refusal
//! by name.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::population_prior::{PopulationPriorDocument, POPULATION_PRIOR_SCHEMA};
use mantra_fit::posterior_sampling::PosteriorTarget;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::math;
use serde_json::{json, Value};

const ORAL: &[u8] = include_bytes!("../../../fixtures/one_compartment_oral.model.json");
const ORAL_EVENTS: &[u8] = include_bytes!("../../../fixtures/one_compartment_oral.events.json");

fn plan_with(edit: impl FnOnce(&mut Value)) -> ExecutableModelPlan {
    let mut package: Value = serde_json::from_slice(ORAL).unwrap();
    edit(&mut package);
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// The oral fixture's events without their censored record, which a sampler refuses.
fn population() -> SegmentedPopulation {
    let mut events: Value = serde_json::from_slice(ORAL_EVENTS).unwrap();
    events["records"]
        .as_array_mut()
        .unwrap()
        .retain(|record| record["kind"] != "censored_observation");
    let bytes = serde_json::to_vec(&events).unwrap();
    compile_event_document(&load_event_document(&bytes).unwrap().document).unwrap()
}

fn prior(factors: Value) -> PopulationPriorDocument {
    serde_json::from_value(json!({"schema_version": POPULATION_PRIOR_SCHEMA, "factors": factors}))
        .unwrap()
}

/// A proper prior on every coordinate of the oral fixture, on both measures.
fn full_prior() -> PopulationPriorDocument {
    prior(json!([
        {"kind": "scalar", "parameter": "CL", "measure": "natural",
         "family": {"kind": "lognormal", "mu": 1.3, "sigma": 0.5}},
        {"kind": "scalar", "parameter": "V", "measure": "natural",
         "family": {"kind": "normal", "mean": 22.0, "dispersion": {"sd": 6.0}},
         "support": "truncate_to_parameter_domain"},
        {"kind": "scalar", "parameter": "Ka", "measure": "chart", "chart": "log_positive",
         "family": {"kind": "normal", "mean": 0.1, "dispersion": {"sd": 0.7}}},
        {"kind": "scalar", "parameter": "SIGMA_ADD", "measure": "natural",
         "family": {"kind": "lognormal", "mu": -3.0, "sigma": 0.8}},
        {"kind": "scalar", "parameter": "SIGMA_PROP", "measure": "natural",
         "family": {"kind": "lognormal", "mu": -2.3, "sigma": 0.8}},
        {"kind": "inverse_wishart", "block": "IIV", "effects": ["ETA_CL", "ETA_V", "ETA_KA"],
         "input": {"convention": "mode",
                   "matrix": [[0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.15]], "df": 8.0}}
    ]))
}

/// The plan's start moved off its declared point, with every latent vector away from zero.
fn state(target: &PosteriorTarget) -> Vec<f64> {
    let mut x = target.start().unwrap();
    for (i, value) in x.iter_mut().enumerate() {
        *value += 0.15 * math::sin(0.9 * i as f64 + 0.3);
    }
    x
}

#[test]
fn the_gradient_is_the_derivative_of_the_potential() {
    let plan = plan_with(|_| {});
    let population = population();
    let policy = RuntimePolicy::default();
    let target = PosteriorTarget::new(&plan, &population, &policy, &full_prior(), "nuts").unwrap();
    assert_eq!(target.population_dimension(), 11);
    assert_eq!(target.latent_dimension(), 3);
    let x = state(&target);
    let with_gradient = target.potential_with_gradient(&x).unwrap();
    let value = target.potential(&x).unwrap();
    // The two evaluations are different engine passes over the same terms.
    let total = value.total();
    assert!(
        (with_gradient.parts.total() - total).abs() <= 1e-10 * total.abs(),
        "{} vs {total}",
        with_gradient.parts.total()
    );
    assert_eq!(with_gradient.parts.latent, value.latent);
    assert_eq!(with_gradient.parts.prior, value.prior);
    assert_eq!(with_gradient.parts.jacobian, value.jacobian);
    assert!(value.jacobian != 0.0);
    // Every population coordinate, and the first two subjects' latent ones.
    let checked: Vec<usize> =
        (0..target.population_dimension() + 2 * target.latent_dimension()).collect();
    let h = 1e-5;
    for &i in &checked {
        let at = |delta: f64| {
            let mut y = x.clone();
            y[i] += delta;
            target.potential(&y).unwrap().total()
        };
        let fd = (at(h) - at(-h)) / (2.0 * h);
        let exact = with_gradient.gradient[i];
        assert!(
            (fd - exact).abs() <= 1e-5 * (1.0 + exact.abs()),
            "coordinate {i}: finite difference {fd} against the gradient {exact}"
        );
    }
}

#[test]
fn the_potential_and_its_gradient_are_the_same_bits_at_every_thread_count() {
    let plan = plan_with(|_| {});
    let population = population();
    let policy = RuntimePolicy::default();
    let target = PosteriorTarget::new(&plan, &population, &policy, &full_prior(), "nuts").unwrap();
    let x = state(&target);
    let at = |threads: usize| {
        mantra_exec::scope(Some(threads), || {
            let g = target.potential_with_gradient(&x).unwrap();
            let v = target.potential(&x).unwrap();
            let mut bits: Vec<u64> = g.gradient.iter().map(|value| value.to_bits()).collect();
            bits.push(g.parts.total().to_bits());
            bits.push(v.total().to_bits());
            bits
        })
        .unwrap()
    };
    let one = at(1);
    assert_eq!(one, at(2));
    assert_eq!(one, at(8));
}

#[test]
fn nuts_chains_on_the_posterior_are_the_same_bits_at_every_thread_count() {
    use mantra_fit::posterior_sampling::nuts::{run_chains, ChainSchedule, NutsSettings};
    let plan = plan_with(|_| {});
    let population = population();
    let policy = RuntimePolicy::default();
    let target = PosteriorTarget::new(&plan, &population, &policy, &full_prior(), "nuts").unwrap();
    let starts = vec![target.start().unwrap(), state(&target)];
    let settings = NutsSettings {
        max_depth: 4,
        ..NutsSettings::default()
    };
    let schedule = ChainSchedule {
        seed: 11,
        run: "posterior-target-test".into(),
        warmup: 20,
        draws: 10,
    };
    // The chains fan out on the chain axis and each potential over subjects inside its worker.
    let at = |threads: usize| {
        mantra_exec::scope(Some(threads), || {
            run_chains(&target, &settings, &schedule, &starts, Some(threads))
        })
        .unwrap()
        .unwrap()
    };
    let one = at(1);
    assert_eq!(one, at(2));
    assert_eq!(one, at(8));
    assert!(one.iter().all(|run| run.draws.len() == 10));
    assert_ne!(one[0].draws, one[1].draws);
}

fn refusal(plan: &ExecutableModelPlan, document: &PopulationPriorDocument) -> String {
    let population = population();
    let policy = RuntimePolicy::default();
    PosteriorTarget::new(plan, &population, &policy, document, "nuts")
        .unwrap_err()
        .to_string()
}

#[test]
fn every_refusal_is_by_name() {
    let plan = plan_with(|_| {});
    // A coordinate no factor covers.
    let mut factors = serde_json::to_value(full_prior()).unwrap()["factors"].clone();
    factors.as_array_mut().unwrap().remove(4);
    let error = refusal(&plan, &prior(factors));
    assert!(
        error.contains("nuts") && error.contains("SIGMA_PROP") && error.contains("no default"),
        "{error}"
    );
    // A chart-measure flat on Omega's log-Cholesky chart.
    let mut factors = serde_json::to_value(full_prior()).unwrap()["factors"].clone();
    factors.as_array_mut().unwrap()[5] =
        json!({"kind": "flat", "effects": ["ETA_CL", "ETA_V", "ETA_KA"], "measure": "chart"});
    let error = refusal(&plan, &prior(factors));
    assert!(error.contains("improper"), "{error}");
    // A fixed effect on the square chart.
    let square = plan_with(|package| {
        package["scientific_model"]["parameters"][2]["domain"] = json!("nonnegative");
    });
    let mut factors = serde_json::to_value(full_prior()).unwrap()["factors"].clone();
    factors.as_array_mut().unwrap()[2] = json!({"kind": "scalar", "parameter": "Ka",
        "measure": "chart", "chart": "square_nonnegative",
        "family": {"kind": "normal", "mean": 1.0, "dispersion": {"sd": 0.7}}});
    let error = refusal(&square, &prior(factors));
    assert!(
        error.contains("square chart") && error.contains("Ka"),
        "{error}"
    );
    // A plan the shared M-step's refusals cover: an occasion level.
    let occasions = load_model_package(include_bytes!(
        "../../../fixtures/one_compartment_oral_iov_formulation.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    let error = refusal(&occasions, &full_prior());
    assert!(error.contains("nuts"), "{error}");
    // A censored record, in a sampler's words.
    let censored =
        compile_event_document(&load_event_document(ORAL_EVENTS).unwrap().document).unwrap();
    let policy = RuntimePolicy::default();
    let error = PosteriorTarget::new(&plan, &censored, &policy, &full_prior(), "nuts")
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("censored") && error.contains("posterior sampler's target"),
        "{error}"
    );
}
