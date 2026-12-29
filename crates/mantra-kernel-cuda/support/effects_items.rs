//! The items of the contracted adjoint's prototype (issue #480): a package's subjects, repeated at
//! other latent vectors where more lanes are asked than it has. Shared by the host's test and the
//! timing example.

use std::path::Path;

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::contracted_adjoint::ContractedAdjointPass;
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverMethod, GenericOdeSolverPolicy,
};
use mantra_types::Result;

pub fn solver(method: GenericOdeSolverMethod) -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        value_only: method,
        first_order: method,
        second_order: method,
        higher_order: method,
        ..Default::default()
    }
}

pub struct Items {
    pub plan: ExecutableModelPlan,
    population: SegmentedPopulation,
    bound: Vec<ExecutableModelPlan>,
    etas: Vec<Vec<f64>>,
}

impl Items {
    pub fn read(model: &Path, events: &Path, count: usize) -> Self {
        let read =
            |path: &Path| std::fs::read(path).unwrap_or_else(|why| panic!("{path:?}: {why}"));
        Self::of(&read(model), events, count)
    }

    /// The items of a package given as its bytes.
    pub fn of(model: &[u8], events: &Path, count: usize) -> Self {
        Self::with_resets(model, events, count, &[])
    }

    /// The same with every subject's state restored at each of `resets`, in turn.
    pub fn with_resets(model: &[u8], events: &Path, count: usize, resets: &[f64]) -> Self {
        let read =
            |path: &Path| std::fs::read(path).unwrap_or_else(|why| panic!("{path:?}: {why}"));
        let plan = load_model_package(model)
            .unwrap()
            .package
            .compile()
            .unwrap();
        let mut events: serde_json::Value = serde_json::from_slice(&read(events)).unwrap();
        let records = events["records"].as_array_mut().unwrap();
        let mut subjects: Vec<serde_json::Value> = Vec::new();
        for record in records.iter() {
            if !subjects.contains(&record["subject"]) {
                subjects.push(record["subject"].clone());
            }
        }
        for subject in subjects {
            for &time in resets {
                let row = records.len();
                records.push(
                    serde_json::json!({"subject": subject, "time": time, "order": null,
                    "source_row": row, "kind": "reset"}),
                );
            }
        }
        let events = mantra_data::load_event_document(&serde_json::to_vec(&events).unwrap())
            .unwrap()
            .document;
        let events = mantra_data::compile_event_document(&events).unwrap();
        let plan =
            mantra_engine::covariates::bind_series_backed_covariates(plan, &events.declarations)
                .unwrap();
        let bound = events
            .subjects
            .iter()
            .map(|subject| {
                mantra_engine::covariates::bind_subject_covariates(&plan, subject)
                    .unwrap()
                    .unwrap_or_else(|| plan.clone())
            })
            .collect();
        let width = plan.eta_ids.len();
        let etas = (0..count)
            .map(|item| {
                (0..width)
                    .map(|at| ((item * 7 + at * 3 + 1) % 11) as f64 / 20.0 - 0.25)
                    .collect()
            })
            .collect();
        Self {
            plan,
            population: events,
            bound,
            etas,
        }
    }

    /// The first `count` subjects, as many as there have to be.
    #[allow(dead_code)] // The host's test runs no search.
    pub fn population(&self, count: usize) -> SegmentedPopulation {
        let mut population = self.population.clone();
        assert!(population.subjects.len() >= count, "{count} subjects");
        population.subjects.truncate(count);
        population
    }

    pub fn items(&self) -> Vec<(&ExecutableModelPlan, &SubjectEvents, &[f64])> {
        self.etas
            .iter()
            .enumerate()
            .map(|(item, eta)| {
                let subject = item % self.population.subjects.len();
                (
                    &self.bound[subject],
                    &self.population.subjects[subject],
                    eta.as_slice(),
                )
            })
            .collect()
    }
}

/// `D = B L^-T` with `B` a diagonal of prior standard deviations and `L L' = B' G B + I`, or `B`
/// where that matrix has no factor (these latent vectors are no conditional modes).
// A Cholesky factor and its triangular solve, written by their indices.
#[allow(clippy::needless_range_loop)]
pub fn directions(_: usize, hessian: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    let q = hessian.len();
    let b = |i: usize| 0.3 - 0.1 * (i % 2) as f64 + 0.01 * i as f64;
    let mut l = vec![vec![0.0; q]; q];
    let mut factored = true;
    for i in 0..q {
        for j in 0..=i {
            let mut sum = b(i) * hessian[i][j] * b(j) + f64::from(u8::from(i == j));
            for k in 0..j {
                sum -= l[i][k] * l[j][k];
            }
            l[i][j] = if i == j { sum.sqrt() } else { sum / l[j][j] };
        }
        factored &= l[i][i] > 0.0;
    }
    let mut d = vec![vec![0.0; q]; q];
    if !factored {
        for (i, row) in d.iter_mut().enumerate() {
            row[i] = b(i);
        }
        return Ok(d);
    }
    // Row `i` of `D` solves `x L' = b_i e_i`: forward over the columns.
    for i in 0..q {
        for j in 0..q {
            let mut sum = if i == j { b(i) } else { 0.0 };
            for k in 0..j {
                sum -= d[i][k] * l[j][k];
            }
            d[i][j] = sum / l[j][j];
        }
    }
    Ok(d)
}

/// A pass as bits, or its error's words.
pub fn bits(of: &Result<ContractedAdjointPass>) -> std::result::Result<Vec<u64>, String> {
    let pass = of.as_ref().map_err(|why| why.to_string())?;
    let numbers = std::iter::once(&pass.observation_nll)
        .chain(&pass.direct)
        .chain(&pass.stop)
        .chain(pass.mixed.iter().flatten());
    Ok(numbers.map(|number| number.to_bits()).collect())
}
