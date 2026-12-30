//! The mode search of a Laplace fit on a CUDA device against the engine on every thread (issue
//! #480): its two passes at a count of lanes, one a subject, and whole searches with their launches
//! counted. A measurement for the timing example; nothing in a fit runs it.

use std::sync::Arc;
use std::time::Instant;

use mantra_data::SegmentedPopulation;
use mantra_engine::ode_batch::{Installed, OdeBatch, OdeBatchBackend, OdeBatchOrder};
use mantra_engine::{
    conditional_nll_gradient_hessian, evaluate_population_with_cache,
    evaluate_populations_together, observation_nll_at_eta, SubjectModeCache,
};
use mantra_exec::{split::Split, Axis};
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy, RuntimePolicy};
use serde_json::{json, Value};

pub struct Searches {
    pub backend: Arc<dyn OdeBatchBackend>,
    pub solver: GenericOdeSolverPolicy,
    pub threads: Option<usize>,
    pub runs: usize,
}

fn seconds<T>(work: impl FnOnce() -> T) -> (f64, T) {
    let clock = Instant::now();
    let found = work();
    (clock.elapsed().as_secs_f64(), found)
}

/// Every count and time a split holds.
fn parts(split: &Split) -> Value {
    let parts = split.parts();
    let named = parts.iter().map(|part| {
        let held = json!({"seconds": part.seconds, "times": part.times, "count": part.count});
        (part.name.to_owned(), held)
    });
    Value::Object(named.collect())
}

/// `plan` with every free fixed coordinate moved by `shift`.
fn moved(plan: &ExecutableModelPlan, shift: f64) -> ExecutableModelPlan {
    let at = plan.free_fixed_coordinates();
    let at: Vec<f64> = at.iter().map(|value| value + shift).collect();
    plan.with_free_fixed_coordinates(&at).unwrap()
}

impl Searches {
    /// One line a pass and one a kind of start. Whether every one had the engine's bits and the
    /// device solved something.
    pub fn time(&self, plan: &ExecutableModelPlan, population: &SegmentedPopulation) -> bool {
        let value = self.pass("value", OdeBatchOrder::Value, plan, population);
        let second = self.pass("second", OdeBatchOrder::over_eta(plan), plan, population);
        // A fit's search starts at the modes of the point before. Cold is an upper bound of its
        // rounds; the modes a step of 0.02 away stand for a step late in a fit.
        let cold = self.search("cold", None, plan, population);
        let near = self.search("near", Some(0.02), plan, population);
        value && second && cold && near
    }

    fn pass(
        &self,
        name: &str,
        order: OdeBatchOrder,
        plan: &ExecutableModelPlan,
        population: &SegmentedPopulation,
    ) -> bool {
        let subjects: Vec<_> = population.subjects.iter().map(|of| (plan, of)).collect();
        let items: Vec<usize> = (0..subjects.len()).collect();
        let work = |item: usize| -> Result<Vec<u64>, String> {
            let eta: Vec<f64> = (0..plan.eta_ids.len())
                .map(|at| ((item * 7 + at * 3 + 1) % 11) as f64 / 20.0 - 0.25)
                .collect();
            let subject = subjects[item].1;
            let numbers = if matches!(order, OdeBatchOrder::Value) {
                observation_nll_at_eta(plan, subject, &eta, self.solver).map(|value| vec![value])
            } else {
                conditional_nll_gradient_hessian(plan, subject, &eta, self.solver).map(
                    |(value, gradient, hessian)| {
                        let rows = hessian.into_iter().flatten();
                        std::iter::once(value).chain(gradient).chain(rows).collect()
                    },
                )
            };
            let numbers = numbers.map_err(|why| why.to_string())?;
            Ok(numbers.into_iter().map(f64::to_bits).collect())
        };
        let engine = || mantra_exec::map(Axis::Point, &items, |&item| work(item));
        let expected = engine();
        let on_engine: Vec<f64> = (0..self.runs).map(|_| seconds(engine).0).collect();
        let batch = OdeBatch::of_order(Arc::clone(&self.backend), plan, &self.solver, order)
            .expect("a plan the device takes");
        let (mut on_device, mut different, mut solved) = (Vec::new(), 0, usize::MAX);
        let mut run = || {
            let (time, (found, report)) = seconds(|| batch.evaluate(&subjects, &items, work));
            different += items
                .iter()
                .filter(|&&at| found[at] != expected[at])
                .count();
            solved = solved.min(report.solved);
            time
        };
        // The first run compiles the kernel.
        on_device.extend((0..=self.runs).map(|_| run()));
        let split = Split::new();
        split.run(&mut run);
        println!(
            "{}",
            json!({
                "pass": name, "lanes": items.len(), "threads": mantra_exec::current_threads(),
                "on_device": solved, "different": different, "engine_seconds": on_engine,
                "cold_seconds": on_device[0], "warm_seconds": &on_device[1..], "split": parts(&split),
            })
        );
        different == 0 && solved > 0
    }

    fn search(
        &self,
        name: &str,
        shift: Option<f64>,
        plan: &ExecutableModelPlan,
        population: &SegmentedPopulation,
    ) -> bool {
        let policy = RuntimePolicy {
            generic_ode_solver: self.solver,
            num_threads: self.threads,
            ..Default::default()
        };
        let starts = shift.map(|shift| {
            let at = moved(plan, shift);
            let found = evaluate_population_with_cache(&at, population, &policy, None).unwrap();
            let mut cache = SubjectModeCache::new();
            for subject in found.subjects {
                cache.record(subject.subject, subject.eta);
            }
            cache
        });
        let starts = starts.as_ref();
        let engine = || evaluate_population_with_cache(plan, population, &policy, starts);
        let expected = format!("{:?}", engine().unwrap());
        let on_engine: Vec<f64> = (0..self.runs).map(|_| seconds(engine).0).collect();
        let installed = Installed::new(Arc::clone(&self.backend));
        let mut different = 0;
        let mut run = || {
            let points = [(plan, starts)];
            let search = || evaluate_populations_together(&points, population, &policy);
            let (time, found) = seconds(|| installed.run(search));
            let found = found.unwrap().remove(0).unwrap();
            different += usize::from(format!("{found:?}") != expected);
            time
        };
        let on_device: Vec<f64> = (0..=self.runs).map(|_| run()).collect();
        let split = Split::new();
        split.run(&mut run);
        let report = installed.report();
        println!(
            "{}",
            json!({
                "search": name, "subjects": population.subjects.len(),
                "threads": mantra_exec::current_threads(), "different_runs": different,
                "on_device": report.solved, "on_engine": report.engine,
                "engine_seconds": on_engine, "cold_seconds": on_device[0],
                "warm_seconds": &on_device[1..], "split": parts(&split),
            })
        );
        different == 0 && report.solved > 0
    }
}
