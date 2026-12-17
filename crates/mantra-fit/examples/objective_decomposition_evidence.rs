//! Issue #225: the parts of the objective decomposition study the CLI does not reach. Writes
//! `validation/multi_endpoint_likelihood_contributions/reports/engine.json`:
//!
//! - **thread invariance**: the three-endpoint cohort's decomposition, serialized, at 1, 2 and 5
//!   threads in the strict numerical mode (identical bytes) and under the relaxed mode (named as
//!   the objective's own pairwise tree);
//! - **mixture**: #175's two-class cohort, each subject's per-class terms and the exact identity
//!   `L_i = L_ik + m_k`, `m_k = -ln w_k + ln P(k | y_i)`, for every class, and the reported
//!   decomposition (the MAP class's terms plus its `mixture_marginalization`).
//!
//! `validation/scripts/objective_decomposition_evidence.py` checks and renders it.

#[path = "../tests/support/population_mixture.rs"]
mod support;

use mantra_engine::evaluate_population;
use mantra_model::{load_model_package, RuntimePolicy};
use mantra_types::{math, ExecutionPolicy, NumericalMode};
use serde_json::{json, Value};
use support::{balanced_truth_population, two_class_mixture_model, CL_FAST, CL_SLOW};

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn thread_invariance(root: &std::path::Path) -> Value {
    let fixtures = root.join("validation/multi_endpoint_likelihood_contributions/fixtures");
    let plan =
        load_model_package(&std::fs::read(fixtures.join("three_endpoint.model.json")).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap();
    let events = mantra_data::load_event_document(
        &std::fs::read(
            root.join("validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.population.events.json"),
        )
        .unwrap(),
    )
    .unwrap();
    let population = mantra_data::compile_event_document(&events.document).unwrap();
    let run = |threads: usize, mode: NumericalMode| {
        let policy = RuntimePolicy {
            num_threads: Some(threads),
            execution: ExecutionPolicy {
                numerical_mode: mode,
                ..ExecutionPolicy::default()
            },
            ..RuntimePolicy::default()
        };
        let evaluation = evaluate_population(&plan, &population, &policy).unwrap();
        let decomposition = evaluation.objective_decomposition.unwrap();
        let bytes = serde_json::to_vec(&decomposition).unwrap();
        (sha256_hex(&bytes), decomposition)
    };
    let mode = |mode: NumericalMode, threads: &[usize]| {
        let runs: Vec<(usize, String, Value)> = threads
            .iter()
            .map(|&t| {
                let (digest, d) = run(t, mode);
                (t, digest, json!(d.reduction))
            })
            .collect();
        let identical = runs.windows(2).all(|pair| pair[0].1 == pair[1].1);
        let distinct: std::collections::BTreeSet<&String> = runs.iter().map(|r| &r.1).collect();
        // The digests themselves are not recorded: across platforms a math library may move the
        // last bits of every run alike, and only their agreement is the claim.
        json!({
            "threads": runs.iter().map(|r| r.0).collect::<Vec<_>>(),
            "distinct_serializations": distinct.len(),
            "reduction": runs[0].2,
            "identical": identical,
        })
    };
    json!({
        "strict": mode(NumericalMode::Strict, &[1, 2, 5]),
        "relaxed": mode(NumericalMode::Relaxed, &[2, 5]),
    })
}

fn mixture() -> Value {
    let plan = two_class_mixture_model(
        CL_SLOW,
        CL_FAST,
        json!({"kind": "fixed", "values": [0.5, 0.5]}),
    );
    let population = balanced_truth_population();
    let evaluation = evaluate_population(&plan, &population, &RuntimePolicy::default()).unwrap();
    let mut worst_identity: f64 = 0.0;
    let mut worst_marginalization: f64 = 0.0;
    let subjects: Vec<Value> = evaluation
        .subjects
        .iter()
        .map(|subject| {
            let mixture = subject.mixture.as_ref().unwrap();
            let classes: Vec<Value> = mixture
                .classes
                .iter()
                .map(|class| {
                    let m = class.mixture_marginalization_nll.unwrap();
                    let identity = -math::ln(class.weight) + math::ln(class.posterior_probability);
                    worst_identity = worst_identity
                        .max((class.evaluation.laplace_nll + m - subject.laplace_nll).abs());
                    worst_marginalization = worst_marginalization.max((m - identity).abs());
                    json!({
                        "class": class.class.0,
                        "weight": class.weight,
                        "posterior_probability": class.posterior_probability,
                        "laplace_nll": class.evaluation.laplace_nll,
                        "mixture_marginalization_nll": m,
                        "decomposition": class.evaluation.objective_decomposition,
                    })
                })
                .collect();
            json!({
                "subject": subject.subject.0,
                "laplace_nll": subject.laplace_nll,
                "map_class": mixture.map_class.0,
                "classes": classes,
                "decomposition": subject.objective_decomposition,
            })
        })
        .collect();
    json!({
        "objective": evaluation.objective,
        "population": evaluation.objective_decomposition,
        "worst_class_identity_residual": worst_identity,
        "worst_marginalization_identity_residual": worst_marginalization,
        "subjects": subjects,
    })
}

fn main() {
    let root = std::path::PathBuf::from(std::env::args().nth(1).unwrap_or_else(|| ".".into()));
    let report = json!({
        "schema": "mantra.validation.objective-decomposition-engine/v1",
        "thread_invariance": thread_invariance(&root),
        "mixture": mixture(),
    });
    let out = root.join("validation/multi_endpoint_likelihood_contributions/reports/engine.json");
    std::fs::write(&out, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    println!("wrote {}", out.display());
}
