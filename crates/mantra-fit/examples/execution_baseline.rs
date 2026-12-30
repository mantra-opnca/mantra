//! Execution baseline for issue #17, stage 0: what a population evaluation costs today, where the
//! time goes, and how far thread scaling is from what this machine can deliver.
//!
//! Three runs, one executable, so every number in `validation/execution/README.md` comes from here:
//!
//! * the default run (`--release`) sweeps thread counts over seeded in-memory cohorts of 300, 1,000
//!   and 10,000 subjects built on the #16 pooled design, and records medians with raw samples, the
//!   execution counters (`mantra_engine::telemetry::Recorder::execution`), measured unit costs of the
//!   per-call structural work, a longest-processing-time scheduling ceiling from per-subject costs,
//!   and a calibrated machine ceiling from a pure parallel microbenchmark;
//! * `--workload NAME --seconds S` (`--profile profiling`) loops one workload, an evaluation, a
//!   closure or a whole fit, on one thread unless `--threads N` is given, so that
//!   `validation/scripts/execution_attribution.py` can sample the process from outside and sort
//!   every sample into what it was doing (`--list-workloads` names them);
//! * `--scaling-now [--lanes L]` repeats the default run's sweep on this tree, per subject and in
//!   lanes, in the strict and in the relaxed numerical mode, and writes `execution_scaling.json`
//!   beside the stage-0 baseline (stage 7);
//! * `--relaxed-fits` fits each of a list of cases in both numerical modes and writes
//!   `relaxed_fits.json` (stage 7);
//! * built with `--features memory-benchmark`, it measures peak incremental heap instead.
//!
//! Nothing here is a correctness gate except the thread-count bitwise checks, which fail the run.
//! Regenerate with `just execution-baseline`, and the stage-7 runs with `just execution-scaling`.

// The memory build runs only `memory_run`; the timing and sampling helpers are unused there.
#![cfg_attr(feature = "memory-benchmark", allow(dead_code, unused_imports))]
use mantra_types::math;

#[cfg(not(feature = "memory-benchmark"))]
#[path = "../tests/support/population_mixture.rs"]
mod mixture_support;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use mantra_data::{
    compile_events, DoseAdministration, EventKind, EventRecord, SegmentedPopulation,
};
#[cfg(not(feature = "memory-benchmark"))]
use mantra_data::{CanonicalEventDocument, EVENTS_SCHEMA};
use mantra_engine::{evaluate_population, evaluate_subject, telemetry};
#[cfg(not(feature = "memory-benchmark"))]
use mantra_fit::occasion_fit::{
    fit_trust_region_occasion, OccasionFitConfig, OccasionInnerTreatment,
};
#[cfg(not(feature = "memory-benchmark"))]
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_information::population_laplace_nll_implicit_function_theorem_closure;
#[cfg(not(feature = "memory-benchmark"))]
use mantra_information::LogdetGradientCandidate;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::SubjectId;
use serde_json::{json, Value};

#[cfg(not(feature = "memory-benchmark"))]
#[path = "support/agq_models.rs"]
mod agq_models;
#[cfg(feature = "memory-benchmark")]
#[path = "support/heap.rs"]
mod heap;

#[cfg(feature = "memory-benchmark")]
#[global_allocator]
static GLOBAL_ALLOCATOR: heap::TrackingAllocator = heap::TrackingAllocator;

const SEED: u64 = 20_261_006;
const REPETITIONS: usize = 3;
const DEFAULT_COHORTS: [usize; 3] = [300, 1_000, 10_000];
const TOTAL_DAYS: usize = 180;
const DOSING_INTERVAL: f64 = 24.0;

// Generating truth of the #16 study (`validation/scripts/generate_sparse_multidose_study.py`).
const TRUTH_CL: f64 = 1.0;
const TRUTH_V: f64 = 10.0;
const TRUTH_KA: f64 = 0.8;
const OMEGA_CHOLESKY: [[f64; 3]; 3] = [
    [0.3, 0.0, 0.0],
    [0.06, 0.190_787_840_283_389_13, 0.0],
    [0.0, 0.0, 0.2],
];
const SIGMA_ADD: f64 = 0.02;
const SIGMA_PROP: f64 = 0.10;

/// SplitMix64: a small seeded generator so the cohort needs no dependency and is the same on
/// every machine.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform on (0, 1).
    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn uniform_in(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.uniform()
    }

    fn normal(&mut self) -> f64 {
        let radius = (-2.0 * math::ln(self.uniform())).sqrt();
        radius * math::cos(2.0 * std::f64::consts::PI * self.uniform())
    }
}

/// One-compartment oral superposition, the generating model of the cohort.
fn concentration(time: f64, dose: f64, cl: f64, v: f64, ka: f64) -> f64 {
    let k = cl / v;
    let mut total = 0.0;
    for index in 0..=TOTAL_DAYS {
        let dose_time = index as f64 * DOSING_INTERVAL;
        if dose_time > time {
            break;
        }
        let dt = time - dose_time;
        total += dose * ka / (v * (ka - k)) * (math::exp(-k * dt) - math::exp(-ka * dt));
    }
    total.max(0.0)
}

/// A seeded cohort on the #16 pooled design, in its proportions: one sixth intensive sampling at
/// three dose levels, one third jittered clinic troughs at two, one half sparse opportunistic
/// samples at one. Every subject takes 181 daily doses.
fn build_cohort(subjects: usize) -> SegmentedPopulation {
    compile_events(&cohort_records(subjects)).expect("the synthetic cohort is a valid event stream")
}

/// The records of [`build_cohort`], which is what an event document of the cohort holds.
fn cohort_records(subjects: usize) -> Vec<EventRecord> {
    let mut rng = Rng(SEED ^ subjects as u64);
    let mut records = Vec::with_capacity(subjects * 190);
    let mut source_row = 0usize;
    for index in 0..subjects {
        let fraction = index as f64 / subjects as f64;
        let (study, dose) = if fraction < 1.0 / 6.0 {
            (1, [50.0, 100.0, 200.0][index % 3])
        } else if fraction < 0.5 {
            (2, [100.0, 200.0][index % 2])
        } else {
            (3, 100.0)
        };
        let z = [rng.normal(), rng.normal(), rng.normal()];
        let eta: Vec<f64> = (0..3)
            .map(|row| (0..3).map(|col| OMEGA_CHOLESKY[row][col] * z[col]).sum())
            .collect();
        let cl = TRUTH_CL * math::exp(eta[0]);
        let v = TRUTH_V * math::exp(eta[1]);
        let ka = TRUTH_KA * math::exp(eta[2]);

        let mut observation_times: Vec<f64> = Vec::new();
        match study {
            1 => {
                let rich = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 23.9];
                observation_times.extend(rich);
                observation_times.extend(rich.map(|dt| 90.0 * DOSING_INTERVAL + dt));
                observation_times
                    .extend([30.0, 60.0, 120.0, 150.0, 180.0].map(|d| d * DOSING_INTERVAL - 0.1));
            }
            2 => {
                for day in [14.0, 28.0, 56.0, 84.0, 112.0, 140.0, 168.0] {
                    observation_times.push(day * DOSING_INTERVAL - rng.uniform_in(0.2, 2.5));
                }
            }
            _ => {
                let samples = 2 + (rng.next_u64() % 3) as usize;
                for _ in 0..samples {
                    let mut time = rng.uniform_in(2.0, TOTAL_DAYS as f64 * DOSING_INTERVAL - 1.0);
                    let nearest = (time / DOSING_INTERVAL).round() * DOSING_INTERVAL;
                    if (time - nearest).abs() < 0.5 {
                        time += 1.0;
                    }
                    observation_times.push((time * 100.0).round() / 100.0);
                }
            }
        }
        observation_times.sort_by(f64::total_cmp);
        observation_times.dedup();

        let subject = SubjectId(format!("SUBJ-{:05}", index + 1));
        let mut events: Vec<(f64, i32, EventKind)> = (0..=TOTAL_DAYS)
            .map(|day| {
                (
                    day as f64 * DOSING_INTERVAL,
                    0,
                    EventKind::Dose {
                        administration: DoseAdministration::Extravascular,
                        amount: Some(dose),
                        rate: None,
                        duration: None,
                        lag: None,
                        bioavailability: None,
                        tags: BTreeMap::new(),
                    },
                )
            })
            .collect();
        for time in observation_times {
            let prediction = concentration(time, dose, cl, v, ka);
            let sd = (SIGMA_ADD * SIGMA_ADD + (SIGMA_PROP * prediction).powi(2)).sqrt();
            let value = (prediction + rng.normal() * sd).max(0.001);
            events.push((time, 1, EventKind::Observation { value }));
        }
        events.sort_by(|left, right| left.0.total_cmp(&right.0).then(left.1.cmp(&right.1)));
        for (time, order, event) in events {
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                subject: subject.clone(),
                time,
                order: Some(order),
                source_row,
                endpoint: None,
                event,
            });
            source_row += 1;
        }
    }
    records
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[sorted.len() / 2]
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn policy(threads: usize) -> RuntimePolicy {
    RuntimePolicy {
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    }
}

fn thread_counts() -> Vec<usize> {
    let available = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4);
    let mut counts: Vec<usize> = [1, 2, 4, 8, available.min(14)]
        .into_iter()
        .filter(|threads| *threads <= available)
        .collect();
    counts.sort_unstable();
    counts.dedup();
    counts
}

/// What an ideally parallel compute-bound workload reaches on this machine at `threads` threads,
/// measured two ways. Both run `threads` times the single-thread amount of one fixed arithmetic
/// task and report `threads * t(1) / t(threads)`.
///
/// * `shared_queue`: the work is cut into small units that the threads pull from one counter, so
///   a faster core simply does more of them. This is the ceiling for any scheduler that balances
///   load, and the one the scaling tables are compared with.
/// * `equal_split`: every thread is handed the same amount up front, so the run lasts as long as
///   the slowest core needs. The gap between the two is the machine's core asymmetry.
fn calibrated_ceiling(threads: usize) -> Value {
    fn task(work: u64) -> f64 {
        let mut total = 0.0f64;
        for index in 0..work {
            total += math::ln_1p(math::exp(index as f64 * 1e-7)).sqrt();
        }
        total
    }
    const UNITS: usize = 256;
    const UNIT_WORK: u64 = 120_000;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("thread pool");
    let mut shared = Vec::with_capacity(REPETITIONS);
    let mut equal = Vec::with_capacity(REPETITIONS);
    for _ in 0..REPETITIONS {
        let next = std::sync::atomic::AtomicUsize::new(0);
        let start = Instant::now();
        pool.broadcast(|_| {
            let mut total = 0.0;
            while next.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < UNITS * threads {
                total += task(std::hint::black_box(UNIT_WORK));
            }
            std::hint::black_box(total)
        });
        shared.push(start.elapsed().as_secs_f64());

        let start = Instant::now();
        pool.broadcast(|_| {
            let mut total = 0.0;
            for _ in 0..UNITS {
                total += task(std::hint::black_box(UNIT_WORK));
            }
            std::hint::black_box(total)
        });
        equal.push(start.elapsed().as_secs_f64());
    }
    json!({
        "threads": threads,
        "shared_queue_time_s": median(&shared),
        "shared_queue_time_samples_s": shared,
        "equal_split_time_s": median(&equal),
        "equal_split_time_samples_s": equal,
    })
}

/// Wall time of one population evaluation on a small population under three pool policies: the
/// ambient pool, a requested single thread, and a requested pool as wide as the machine. A
/// requested count builds and tears down a pool inside every call, which a few-millisecond
/// evaluation can feel.
fn small_population_pool_cost(root: &Path) -> Vec<Value> {
    let widest = *thread_counts().last().expect("at least one thread count");
    let cases = [
        (
            "covariate model, 60 subjects",
            load_plan(
                root,
                "validation/covariates/fixtures/initial_covariate.model.json",
            ),
            load_population(
                root,
                "validation/covariates/fixtures/population.events.json",
            ),
        ),
        (
            "two-class mixture, oral fixture",
            load_plan(
                root,
                "validation/population_mixture/fixtures/two_class_recovery.model.json",
            ),
            load_population(root, "fixtures/one_compartment_oral.events.json"),
        ),
    ];
    let mut rows = Vec::new();
    for (name, plan, population) in &cases {
        let mut row = json!({ "workload": name, "subjects": population.subjects.len() });
        for (label, policy) in [
            ("ambient_pool", RuntimePolicy::default()),
            ("requested_1", policy(1)),
            ("requested_widest", policy(widest)),
        ] {
            let mut samples = Vec::with_capacity(400);
            for _ in 0..400 {
                let start = Instant::now();
                evaluate_population(plan, population, &policy).expect("evaluation");
                samples.push(start.elapsed().as_secs_f64());
            }
            row[format!("{label}_time_s")] = json!(median(&samples));
        }
        row["widest_threads"] = json!(widest);
        rows.push(row);
    }
    rows
}

/// The longest-processing-time-first makespan of `costs` on `workers` identical workers: the best
/// a scheduler that treats a subject as an indivisible task can do, to within LPT's 4/3 bound.
fn lpt_makespan(costs: &[f64], workers: usize) -> f64 {
    let mut sorted = costs.to_vec();
    sorted.sort_by(|left, right| right.total_cmp(left));
    let mut loads = vec![0.0f64; workers];
    for cost in sorted {
        let lightest = loads
            .iter_mut()
            .min_by(|left, right| left.total_cmp(right))
            .expect("at least one worker");
        *lightest += cost;
    }
    loads.into_iter().fold(0.0, f64::max)
}

fn counters(operation: impl FnOnce()) -> Value {
    let recorder = telemetry::Recorder::new();
    recorder.run(operation);
    let execution = recorder.execution();
    let solver = recorder.snapshot();
    json!({
        "execution": execution,
        "subject_evaluations": solver.subject_evaluations,
        "conditional_mode_iterations": solver.conditional_mode_iterations,
    })
}

fn load_plan(root: &Path, relative: &str) -> ExecutableModelPlan {
    let bytes = fs::read(root.join(relative)).expect("model fixture");
    load_model_package(&bytes)
        .expect("model package")
        .package
        .compile()
        .expect("model compiles")
}

fn load_population(root: &Path, relative: &str) -> SegmentedPopulation {
    let bytes = fs::read(root.join(relative)).expect("event fixture");
    let loaded = mantra_data::load_event_document(&bytes).expect("event document");
    mantra_data::compile_event_document(&loaded.document).expect("events compile")
}

#[cfg(not(feature = "memory-benchmark"))]
fn scaling_run(
    root: &Path,
    reports: &Path,
    cohorts: &[usize],
) -> Result<(), Box<dyn std::error::Error>> {
    let plan = load_plan(
        root,
        "validation/large_scale/fixtures/sparse_multidose_study_initial.model.json",
    );
    let threads = thread_counts();

    println!("calibrating the machine ceiling ...");
    let mut ceiling: Vec<Value> = threads
        .iter()
        .map(|&count| calibrated_ceiling(count))
        .collect();
    let single_shared = ceiling[0]["shared_queue_time_s"].as_f64().expect("a time");
    let single_equal = ceiling[0]["equal_split_time_s"].as_f64().expect("a time");
    for row in &mut ceiling {
        let count = row["threads"].as_u64().expect("a thread count") as f64;
        // `count` times the single-thread work took this long; the single-thread work took
        // `single_*`.
        row["speedup"] =
            json!(count * single_shared / row["shared_queue_time_s"].as_f64().expect("a time"));
        row["equal_split_speedup"] =
            json!(count * single_equal / row["equal_split_time_s"].as_f64().expect("a time"));
    }
    println!("measuring the per-call pool cost on small populations ...");
    let small_population = small_population_pool_cost(root);

    let mut cohort_reports = Vec::new();
    for &subjects in cohorts {
        println!("cohort of {subjects} subjects ...");
        let start = Instant::now();
        let population = build_cohort(subjects);
        let build_time = start.elapsed().as_secs_f64();

        let mut sweep = Vec::new();
        let mut reference: Option<(u64, Vec<u64>, Vec<u64>)> = None;
        let mut bitwise = true;
        for &count in &threads {
            let policy = policy(count);
            let mut evaluation_samples = Vec::new();
            let mut closure_samples = Vec::new();
            let mut fingerprint = None;
            for _ in 0..REPETITIONS {
                let start = Instant::now();
                let evaluation = evaluate_population(&plan, &population, &policy)?;
                evaluation_samples.push(start.elapsed().as_secs_f64());
                let start = Instant::now();
                let (gradient, hessian) = population_laplace_nll_implicit_function_theorem_closure(
                    &plan,
                    &population,
                    &policy,
                )?;
                closure_samples.push(start.elapsed().as_secs_f64());
                let flat: Vec<f64> = hessian
                    .information
                    .values
                    .iter()
                    .flatten()
                    .copied()
                    .collect();
                fingerprint = Some((
                    evaluation.objective_value()?.to_bits(),
                    bits(&gradient.gradient.values),
                    bits(&flat),
                ));
            }
            let fingerprint = fingerprint.expect("at least one repetition");
            match &reference {
                None => reference = Some(fingerprint),
                Some(first) => bitwise &= *first == fingerprint,
            }
            println!(
                "  {count:>2} threads: evaluation {:.3} s, closure {:.3} s",
                median(&evaluation_samples),
                median(&closure_samples)
            );
            sweep.push(json!({
                "threads": count,
                "evaluation_time_s": median(&evaluation_samples),
                "evaluation_time_samples_s": evaluation_samples,
                "closure_time_s": median(&closure_samples),
                "closure_time_samples_s": closure_samples,
            }));
        }
        if !bitwise {
            return Err(format!("{subjects} subjects: results differ across thread counts").into());
        }

        // Counters, untimed, on one thread and at the widest sweep entry: the pool and bind counts
        // do not depend on the thread count, and saying so is cheaper than assuming it.
        let widest = *threads.last().expect("at least one thread count");
        let mut counts = Vec::new();
        for count in [1, widest] {
            let policy = policy(count);
            counts.push(json!({
                "threads": count,
                "evaluation": counters(|| {
                    evaluate_population(&plan, &population, &policy).expect("evaluation");
                }),
                "closure": counters(|| {
                    population_laplace_nll_implicit_function_theorem_closure(
                        &plan, &population, &policy,
                    )
                    .expect("closure");
                }),
            }));
        }

        // Per-subject evaluation costs, serial, for the scheduling ceiling.
        let serial = policy(1);
        let mut costs = Vec::with_capacity(population.subjects.len());
        for subject in &population.subjects {
            let start = Instant::now();
            evaluate_subject(&plan, subject, &serial)?;
            costs.push(start.elapsed().as_secs_f64());
        }
        let total_cost: f64 = costs.iter().sum();
        let lpt: Vec<Value> = threads
            .iter()
            .map(|&count| {
                json!({
                    "threads": count,
                    "speedup_ceiling": total_cost / lpt_makespan(&costs, count),
                })
            })
            .collect();
        let mut sorted_costs = costs.clone();
        sorted_costs.sort_by(f64::total_cmp);

        // Unit costs of the per-call structural work, each a median over the cohort.
        let mut lowering = Vec::new();
        for subject in population.subjects.iter().take(300) {
            let start = Instant::now();
            std::hint::black_box(mantra_data::lower_doses_for_execution(subject)?);
            lowering.push(start.elapsed().as_secs_f64());
        }
        let mut clone = Vec::new();
        for _ in 0..200 {
            let start = Instant::now();
            std::hint::black_box(plan.clone());
            clone.push(start.elapsed().as_secs_f64());
        }
        let mut pool = Vec::new();
        for _ in 0..50 {
            let start = Instant::now();
            std::hint::black_box(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(widest)
                    .build()?,
            );
            pool.push(start.elapsed().as_secs_f64());
        }

        cohort_reports.push(json!({
            "subjects": subjects,
            "records": population.total_records,
            "cohort_build_time_s": build_time,
            "bitwise_identical_across_threads": bitwise,
            "sweep": sweep,
            "counters": counts,
            "subject_evaluation_cost_s": {
                "total": total_cost,
                "min": sorted_costs.first(),
                "median": sorted_costs[sorted_costs.len() / 2],
                "max": sorted_costs.last(),
            },
            "lpt_ceiling": lpt,
            "unit_costs_s": {
                "lower_one_subject_event_stream": median(&lowering),
                "clone_plan": median(&clone),
                "build_pool_at_widest": median(&pool),
            },
        }));
    }

    let report = json!({
        "issue": 17,
        "description": "Execution baseline before the execution layer and prepared population: thread scaling, execution counters, unit costs and ceilings on seeded cohorts of the #16 pooled design.",
        "model": "validation/large_scale/fixtures/sparse_multidose_study_initial.model.json",
        "seed": SEED,
        "repetitions": REPETITIONS,
        "logical_cores": std::thread::available_parallelism().map(|p| p.get()).unwrap_or(0),
        "calibrated_ceiling": ceiling,
        "small_population_pool_cost": small_population,
        "cohorts": cohort_reports,
    });
    let out = reports.join("execution_baseline.json");
    fs::write(&out, serde_json::to_string_pretty(&report)? + "\n")?;
    println!("wrote {}", out.display());
    Ok(())
}

/// The exactly rounded sum of `terms` (Shewchuk's partials, as Python's `math.fsum`): what a sum
/// of these terms would be with no rounding until the end.
#[cfg(not(feature = "memory-benchmark"))]
fn exact_sum(terms: impl Iterator<Item = f64>) -> f64 {
    let mut partials: Vec<f64> = Vec::new();
    for mut x in terms {
        let mut kept = 0;
        for index in 0..partials.len() {
            let mut y = partials[index];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let high = x + y;
            let low = y - (high - x);
            if low != 0.0 {
                partials[kept] = low;
                kept += 1;
            }
            x = high;
        }
        partials.truncate(kept);
        partials.push(x);
    }
    let Some(mut high) = partials.pop() else {
        return 0.0;
    };
    let mut low = 0.0;
    while let Some(y) = partials.pop() {
        let x = high;
        high = x + y;
        low = y - (high - x);
        if low != 0.0 {
            break;
        }
    }
    // Round half to even across the partials below the one that stopped the loop.
    if let Some(&below) = partials.last() {
        if (low < 0.0 && below < 0.0) || (low > 0.0 && below > 0.0) {
            let twice = low * 2.0;
            let next = high + twice;
            if twice == next - high {
                high = next;
            }
        }
    }
    high
}

/// How many representable numbers apart two values are.
#[cfg(not(feature = "memory-benchmark"))]
fn ulps_apart(left: f64, right: f64) -> u64 {
    let ordered = |value: f64| {
        let bits = value.to_bits() as i64;
        if bits < 0 {
            i64::MIN - bits
        } else {
            bits
        }
    };
    ordered(left).abs_diff(ordered(right))
}

/// A population's objective, gradient and Hessian with the per-subject terms each was summed
/// from, entry by entry.
#[cfg(not(feature = "memory-benchmark"))]
struct SummedResults {
    /// `(total, terms)` per entry, the objective first, then the gradient, then the Hessian.
    entries: Vec<(f64, Vec<f64>)>,
    /// How many of `entries` belong to the objective, the gradient and the Hessian.
    counts: [usize; 3],
}

#[cfg(not(feature = "memory-benchmark"))]
impl SummedResults {
    fn of(
        evaluation: &mantra_engine::PopulationEvaluation,
        gradient: &mantra_information::PopulationGradientDecomposition,
        hessian: &mantra_information::InformationDecomposition,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let mut entries = vec![(
            evaluation.objective_value()?,
            evaluation
                .subjects
                .iter()
                .map(|subject| subject.laplace_nll)
                .collect(),
        )];
        let width = gradient.gradient.values.len();
        for (entry, total) in gradient.gradient.values.iter().enumerate() {
            entries.push((
                *total,
                gradient
                    .subjects
                    .iter()
                    .map(|subject| subject.values[entry])
                    .collect(),
            ));
        }
        for row in 0..width {
            for column in 0..width {
                entries.push((
                    hessian.information.values[row][column],
                    hessian
                        .subjects
                        .iter()
                        .map(|subject| subject.values[row][column])
                        .collect(),
                ));
            }
        }
        Ok(Self {
            entries,
            counts: [1, width, width * width],
        })
    }

    /// One value per quantity (objective, gradient, Hessian): the largest of `measure` over its
    /// entries.
    fn largest(&self, measure: impl Fn(usize, &(f64, Vec<f64>)) -> f64) -> Value {
        let mut start = 0;
        let mut out = serde_json::Map::new();
        for (name, count) in ["objective", "gradient", "hessian"].iter().zip(self.counts) {
            let largest = (start..start + count)
                .map(|index| measure(index, &self.entries[index]))
                .fold(0.0, f64::max);
            out.insert((*name).into(), json!(largest));
            start += count;
        }
        Value::Object(out)
    }

    /// The largest number of representable values between a total and the exactly rounded sum of
    /// its terms.
    fn ulps_from_exact(&self) -> Value {
        self.largest(|_, (total, terms)| {
            ulps_apart(*total, exact_sum(terms.iter().copied())) as f64
        })
    }
}

/// The stage-7 measurement (issue #17): the sweep of [`scaling_run`] on this tree, with every
/// pass per subject and with passes in `lanes` lanes, in the strict numerical mode and in the
/// relaxed one, beside a freshly calibrated machine ceiling. It writes `execution_scaling.json`
/// and leaves the stage-0 baseline as it was, so the two can be laid side by side.
///
/// Within a numerical mode every thread count and both lane settings must return the same bits,
/// or the run fails. Between the modes it records how far apart the results are, and how far each
/// is from the exactly rounded sum of the per-subject terms it was summed from.
#[cfg(not(feature = "memory-benchmark"))]
fn scaling_now_run(
    root: &Path,
    reports: &Path,
    cohorts: &[usize],
    lanes: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    use mantra_types::{ExecutionPolicy, NumericalMode};

    let plan = load_plan(
        root,
        "validation/large_scale/fixtures/sparse_multidose_study_initial.model.json",
    );
    let threads = thread_counts();

    println!("calibrating the machine ceiling ...");
    let mut ceiling: Vec<Value> = threads
        .iter()
        .map(|&count| calibrated_ceiling(count))
        .collect();
    let single_shared = ceiling[0]["shared_queue_time_s"].as_f64().expect("a time");
    for row in &mut ceiling {
        let count = row["threads"].as_u64().expect("a thread count") as f64;
        row["speedup"] =
            json!(count * single_shared / row["shared_queue_time_s"].as_f64().expect("a time"));
    }

    let mut cohort_reports = Vec::new();
    for &subjects in cohorts {
        println!("cohort of {subjects} subjects ...");
        let population = build_cohort(subjects);
        let mut sweep = Vec::new();
        let mut summed = Vec::new();
        for (mode, mode_name) in [
            (NumericalMode::Strict, "strict"),
            (NumericalMode::Relaxed, "relaxed"),
        ] {
            let mut reference: Option<(u64, Vec<u64>, Vec<u64>)> = None;
            let mut results = None;
            for &count in &threads {
                for in_lanes in [None, Some(lanes)] {
                    let policy = RuntimePolicy {
                        lanes: in_lanes,
                        execution: ExecutionPolicy {
                            numerical_mode: mode,
                            ..ExecutionPolicy::default()
                        },
                        ..policy(count)
                    };
                    let mut evaluation_samples = Vec::new();
                    let mut closure_samples = Vec::new();
                    let mut fingerprint = None;
                    for _ in 0..REPETITIONS {
                        let start = Instant::now();
                        let evaluation = evaluate_population(&plan, &population, &policy)?;
                        evaluation_samples.push(start.elapsed().as_secs_f64());
                        let start = Instant::now();
                        let (gradient, hessian) =
                            population_laplace_nll_implicit_function_theorem_closure(
                                &plan,
                                &population,
                                &policy,
                            )?;
                        closure_samples.push(start.elapsed().as_secs_f64());
                        let flat: Vec<f64> = hessian
                            .information
                            .values
                            .iter()
                            .flatten()
                            .copied()
                            .collect();
                        fingerprint = Some((
                            evaluation.objective_value()?.to_bits(),
                            bits(&gradient.gradient.values),
                            bits(&flat),
                        ));
                        if results.is_none() {
                            results = Some(SummedResults::of(&evaluation, &gradient, &hessian)?);
                        }
                    }
                    let fingerprint = fingerprint.expect("at least one repetition");
                    match &reference {
                        None => reference = Some(fingerprint),
                        Some(first) if *first != fingerprint => {
                            return Err(format!(
                                "{subjects} subjects, {mode_name}: results at {count} threads,                                  lanes {in_lanes:?}, differ from the first"
                            )
                            .into());
                        }
                        Some(_) => {}
                    }
                    println!(
                        "  {mode_name:>7}, {count:>2} threads, lanes {in_lanes:?}: evaluation {:.3} s, closure {:.3} s",
                        median(&evaluation_samples),
                        median(&closure_samples)
                    );
                    sweep.push(json!({
                        "numerical_mode": mode_name,
                        "threads": count,
                        "lanes": in_lanes,
                        "evaluation_time_s": median(&evaluation_samples),
                        "evaluation_time_samples_s": evaluation_samples,
                        "closure_time_s": median(&closure_samples),
                        "closure_time_samples_s": closure_samples,
                    }));
                }
            }
            summed.push(results.expect("at least one configuration"));
        }

        // The two modes at the same parameters: the terms are the same bits, and the sums are not.
        let (strict, relaxed) = (&summed[0], &summed[1]);
        for ((_, strict_terms), (_, relaxed_terms)) in strict.entries.iter().zip(&relaxed.entries) {
            if bits(strict_terms) != bits(relaxed_terms) {
                return Err(format!(
                    "{subjects} subjects: a per-subject term differs between the numerical modes"
                )
                .into());
            }
        }
        let scales: Vec<f64> = {
            let mut start = 0;
            let mut scales = Vec::new();
            for count in strict.counts {
                let scale = strict.entries[start..start + count]
                    .iter()
                    .fold(0.0_f64, |scale, (total, _)| scale.max(total.abs()));
                scales.extend(std::iter::repeat_n(scale, count));
                start += count;
            }
            scales
        };
        let relaxed_audit = json!({
            "entries": {
                "objective": strict.counts[0],
                "gradient": strict.counts[1],
                "hessian": strict.counts[2],
            },
            "largest_difference_from_strict_relative_to_largest_entry": strict.largest(
                |index, (total, _)| (total - relaxed.entries[index].0).abs() / scales[index]
            ),
            "largest_difference_from_strict_ulps": strict.largest(
                |index, (total, _)| ulps_apart(*total, relaxed.entries[index].0) as f64
            ),
            "entries_with_other_bits": strict
                .entries
                .iter()
                .zip(&relaxed.entries)
                .filter(|((strict, _), (relaxed, _))| strict.to_bits() != relaxed.to_bits())
                .count(),
            "ulps_from_exact_sum": {
                "strict": strict.ulps_from_exact(),
                "relaxed": relaxed.ulps_from_exact(),
            },
        });
        println!("  relaxed against strict: {relaxed_audit}");

        // Per-subject evaluation costs, serial, for the scheduling ceiling.
        let serial = policy(1);
        let mut costs = Vec::with_capacity(population.subjects.len());
        for subject in &population.subjects {
            let start = Instant::now();
            evaluate_subject(&plan, subject, &serial)?;
            costs.push(start.elapsed().as_secs_f64());
        }
        let total_cost: f64 = costs.iter().sum();
        let lpt: Vec<Value> = threads
            .iter()
            .map(|&count| {
                json!({
                    "threads": count,
                    "speedup_ceiling": total_cost / lpt_makespan(&costs, count),
                })
            })
            .collect();
        cohort_reports.push(json!({
            "subjects": subjects,
            "records": population.total_records,
            "bitwise_identical_across_threads_and_lanes_within_a_mode": true,
            "sweep": sweep,
            "relaxed_against_strict": relaxed_audit,
            "lpt_ceiling": lpt,
        }));
    }

    let head = std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .current_dir(root)
        .output()
        .ok()
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string());
    let report = json!({
        "issue": 17,
        "stage": 7,
        "description": "The stage-0 thread sweep on this tree, per subject and in lanes, in the strict and the relaxed numerical mode, beside a freshly calibrated machine ceiling.",
        "head": head,
        "model": "validation/large_scale/fixtures/sparse_multidose_study_initial.model.json",
        "seed": SEED,
        "repetitions": REPETITIONS,
        "lanes": lanes,
        "logical_cores": std::thread::available_parallelism().map(|p| p.get()).unwrap_or(0),
        "calibrated_ceiling": ceiling,
        "cohorts": cohort_reports,
    });
    let out = reports.join("execution_scaling.json");
    fs::write(&out, serde_json::to_string_pretty(&report)? + "\n")?;
    println!("wrote {}", out.display());
    Ok(())
}

#[cfg(feature = "memory-benchmark")]
fn memory_run(
    root: &Path,
    reports: &Path,
    cohorts: &[usize],
) -> Result<(), Box<dyn std::error::Error>> {
    let plan = load_plan(
        root,
        "validation/large_scale/fixtures/sparse_multidose_study_initial.model.json",
    );
    let serial = policy(1);
    let mut rows = Vec::new();
    for &subjects in cohorts {
        println!("memory, cohort of {subjects} subjects ...");
        let (population, population_memory) = heap::measure(|| build_cohort(subjects));
        let (evaluation, evaluation_memory) =
            heap::measure(|| evaluate_population(&plan, &population, &serial));
        evaluation?;
        let (closure, closure_memory) = heap::measure(|| {
            population_laplace_nll_implicit_function_theorem_closure(&plan, &population, &serial)
        });
        closure?;
        rows.push(json!({
            "subjects": subjects,
            "records": population.total_records,
            "population": population_memory,
            "evaluation": evaluation_memory,
            "closure": closure_memory,
        }));
    }
    let report = json!({
        "issue": 17,
        "description": "Peak incremental Rust heap of building the cohort and of one single-thread evaluation and closure.",
        "cohorts": rows,
    });
    let out = reports.join("execution_baseline_memory.json");
    fs::write(&out, serde_json::to_string_pretty(&report)? + "\n")?;
    println!("wrote {}", out.display());
    Ok(())
}

/// Every number in a fitted model with where it is in the document, in document order.
#[cfg(not(feature = "memory-benchmark"))]
fn numbers_of(value: &Value, path: &str, into: &mut Vec<(String, f64)>) {
    match value {
        Value::Number(number) => into.extend(number.as_f64().map(|value| (path.into(), value))),
        Value::Array(items) => {
            for (index, item) in items.iter().enumerate() {
                // An entry that names itself is found by its name.
                let name = item
                    .get("id")
                    .and_then(Value::as_str)
                    .map_or_else(|| index.to_string(), str::to_string);
                numbers_of(item, &format!("{path}/{name}"), into);
            }
        }
        Value::Object(fields) => {
            for (name, field) in fields {
                numbers_of(field, &format!("{path}/{name}"), into);
            }
        }
        _ => {}
    }
}

/// The fit-level audit of the relaxed numerical mode (issue #17, stage 7): each case fitted in
/// the strict mode and in the relaxed one from the same start, and the relaxed fit repeated at
/// another thread count. It writes `relaxed_fits.json`.
///
/// A relaxed fit must be the same bytes at both thread counts, or the run fails. How far it ends
/// from the strict fit is recorded and judged by the evidence script, not here.
#[cfg(not(feature = "memory-benchmark"))]
fn relaxed_fits_run(root: &Path, reports: &Path) -> Result<(), Box<dyn std::error::Error>> {
    use mantra_model::MarginalApproximation;
    use mantra_types::{ExecutionPolicy, NumericalMode};

    let simple = || {
        (
            load_plan(root, "validation/basic/fixtures/simple_initial.model.json"),
            load_population(
                root,
                "validation/basic/fixtures/simple_population.events.json",
            ),
        )
    };
    let positive = || {
        (
            load_plan(
                root,
                "validation/geometric_uncertainty/fixtures/positive_initial.model.json",
            ),
            load_population(
                root,
                "validation/geometric_uncertainty/fixtures/population.events.json",
            ),
        )
    };
    let covariate = || {
        (
            load_plan(
                root,
                "validation/covariates/fixtures/initial_covariate.model.json",
            ),
            load_population(
                root,
                "validation/covariates/fixtures/population.events.json",
            ),
        )
    };
    let pooled = |subjects: usize| {
        (
            load_plan(
                root,
                "validation/large_scale/fixtures/sparse_multidose_study_initial.model.json",
            ),
            build_cohort(subjects),
        )
    };
    // The two-class population of `validation/population_mixture` and its recovery fits. `apart`
    // is how far the two class clearances start from their midpoint: at zero the classes start
    // the same, and the first step that tells them apart is made of rounding error.
    let mixture = |weights: Value, apart: f64| {
        let midpoint = 0.5 * (mixture_support::CL_SLOW + mixture_support::CL_FAST);
        (
            mixture_support::two_class_mixture_model(midpoint - apart, midpoint + apart, weights),
            mixture_support::balanced_truth_population(),
        )
    };
    let laplace = MarginalApproximation::default();
    let quadrature = MarginalApproximation::from_nodes(3)?;
    type Case = (
        &'static str,
        (ExecutableModelPlan, SegmentedPopulation),
        OptimizerKind,
        MarginalApproximation,
    );
    let mut cases: Vec<Case> = Vec::new();
    for optimizer in [
        OptimizerKind::Rtr,
        OptimizerKind::Bfgs,
        OptimizerKind::Lbfgs,
        OptimizerKind::Rbfgs,
        OptimizerKind::NaturalGradient,
        OptimizerKind::Fisher,
        OptimizerKind::Euclidean,
        OptimizerKind::JointSimultaneous,
    ] {
        cases.push(("one compartment, 8 subjects", simple(), optimizer, laplace));
    }
    cases.push((
        "one compartment, 8 subjects, three quadrature nodes",
        simple(),
        OptimizerKind::Rtr,
        quadrature,
    ));
    cases.push((
        "one compartment, 8 subjects, three quadrature nodes",
        simple(),
        OptimizerKind::Bfgs,
        quadrature,
    ));
    for optimizer in [OptimizerKind::Rtr, OptimizerKind::Lbfgs] {
        cases.push(("no covariate, 48 subjects", positive(), optimizer, laplace));
        cases.push((
            "covariate model, 60 subjects",
            covariate(),
            optimizer,
            laplace,
        ));
    }
    for apart in [0.2, 0.0] {
        cases.push((
            if apart > 0.0 {
                "two-class mixture, 10 subjects, fixed weights, classes start apart"
            } else {
                "two-class mixture, 10 subjects, fixed weights, classes start the same"
            },
            mixture(json!({"kind": "fixed", "values": [0.5, 0.5]}), apart),
            OptimizerKind::Rtr,
            laplace,
        ));
        cases.push((
            if apart > 0.0 {
                "two-class mixture, 10 subjects, fitted weights, classes start apart"
            } else {
                "two-class mixture, 10 subjects, fitted weights, classes start the same"
            },
            mixture(json!({"kind": "fit", "initial": [0.4, 0.6]}), apart),
            OptimizerKind::Rtr,
            laplace,
        ));
    }
    cases.push((
        "pooled design, 300 subjects",
        pooled(300),
        OptimizerKind::Rtr,
        laplace,
    ));
    cases.push((
        "pooled design, 1,000 subjects",
        pooled(1_000),
        OptimizerKind::Rtr,
        laplace,
    ));

    let threads = thread_counts();
    let (wide, narrow) = (*threads.last().expect("a thread count"), 2);
    let mut rows = Vec::new();
    for (name, (plan, population), optimizer, approximation) in cases {
        let config = FitConfig {
            max_iterations: 300,
            marginal_approximation: approximation,
            ..FitConfig::default()
        };
        let fit = |mode: NumericalMode, count: usize| {
            let policy = RuntimePolicy {
                execution: ExecutionPolicy {
                    numerical_mode: mode,
                    ..ExecutionPolicy::default()
                },
                ..policy(count)
            };
            let start = Instant::now();
            let result = fit_with_optimizer(optimizer, &plan, &population, &policy, &config);
            (result, start.elapsed().as_secs_f64())
        };
        let label = format!("{name}, {optimizer:?}");
        let (strict, strict_time) = fit(NumericalMode::Strict, wide);
        let (relaxed, relaxed_time) = fit(NumericalMode::Relaxed, wide);
        let (strict, relaxed) = match (strict, relaxed) {
            (Ok(strict), Ok(relaxed)) => (strict, relaxed),
            (strict, relaxed) => {
                // A fit that ends in an error stays in the table, with the error of each mode.
                println!("  {label}: a fit did not finish");
                rows.push(json!({
                    "case": name,
                    "subjects": population.subjects.len(),
                    "optimizer": format!("{optimizer:?}"),
                    "strict_error": strict.err().map(|error| error.to_string()),
                    "relaxed_error": relaxed.err().map(|error| error.to_string()),
                }));
                continue;
            }
        };
        let written = serde_json::to_value(&relaxed)?;
        let (again, _) = fit(NumericalMode::Relaxed, narrow);
        if serde_json::to_value(&again?)? != written {
            return Err(format!(
                "{label}: the relaxed fit at {narrow} threads is not the one at {wide}"
            )
            .into());
        }
        let estimates =
            |fit: &mantra_fit::FitResult| -> Result<Vec<(String, f64)>, serde_json::Error> {
                let mut numbers = Vec::new();
                numbers_of(&serde_json::to_value(&fit.model)?, "", &mut numbers);
                Ok(numbers)
            };
        // How far apart two fitted models are, and where: the largest difference of an estimate
        // relative to the estimate, and the first iteration at which the two traces are no
        // longer the same fit to rounding.
        let apart = |other: &mantra_fit::FitResult| -> Result<Value, Box<dyn std::error::Error>> {
            let (ours, theirs) = (estimates(&strict)?, estimates(other)?);
            if ours.len() != theirs.len() {
                return Err(format!("{label}: two fitted models are not the same shape").into());
            }
            let (largest, at) = ours
                .iter()
                .zip(&theirs)
                .map(|((path, a), (_, b))| {
                    let scale = a.abs().max(b.abs());
                    let difference = if scale > 0.0 {
                        (a - b).abs() / scale
                    } else {
                        0.0
                    };
                    (difference, path.clone())
                })
                .fold((0.0, String::new()), |largest, next| {
                    if next.0 > largest.0 {
                        next
                    } else {
                        largest
                    }
                });
            let traces_part_at =
                strict
                    .iterations
                    .iter()
                    .zip(&other.iterations)
                    .position(|(a, b)| {
                        (a.objective - b.objective).abs() > 1e-9 * a.objective.abs().max(1.0)
                    });
            Ok(json!({
                "estimates_compared": ours.len(),
                "largest_relative_estimate_difference": largest,
                "largest_relative_estimate_difference_at": at,
                "objective_difference": (strict.objective - other.objective).abs(),
                "traces_part_at_iteration": traces_part_at,
            }))
        };
        let relaxed_apart = apart(&relaxed)?;
        // The control: the strict fit again, from a start whose first fixed-effect coordinate is
        // moved by a few of its last bits. What that does to a fit is what rounding does to it.
        let mut nudged_start = plan.fixed_coordinates();
        nudged_start[0] += 4.0 * f64::EPSILON * nudged_start[0].abs().max(1.0);
        let nudged_plan = plan.with_fixed_coordinates(&nudged_start)?;
        let nudged = fit_with_optimizer(
            optimizer,
            &nudged_plan,
            &population,
            &RuntimePolicy { ..policy(wide) },
            &config,
        )?;
        let nudged_apart = apart(&nudged)?;
        let final_gradient_norm = |fit: &mantra_fit::FitResult| {
            fit.iterations
                .last()
                .map(|iteration| iteration.gradient_norm)
        };
        println!(
            "  {label}: {} and {} iterations, estimates within {:.2e}; from a nudged start {:.2e}",
            strict.iterations.len(),
            relaxed.iterations.len(),
            relaxed_apart["largest_relative_estimate_difference"]
                .as_f64()
                .unwrap_or(f64::NAN),
            nudged_apart["largest_relative_estimate_difference"]
                .as_f64()
                .unwrap_or(f64::NAN),
        );
        rows.push(json!({
            "case": name,
            "subjects": population.subjects.len(),
            "optimizer": format!("{optimizer:?}"),
            "strict": {
                "converged": strict.converged,
                "iterations": strict.iterations.len(),
                "objective": strict.objective,
                "time_s": strict_time,
            },
            "relaxed": {
                "converged": relaxed.converged,
                "iterations": relaxed.iterations.len(),
                "objective": relaxed.objective,
                "time_s": relaxed_time,
                "execution": written.get("execution"),
            },
            "relaxed_against_strict": relaxed_apart,
            "strict_from_a_nudged_start": {
                "converged": nudged.converged,
                "iterations": nudged.iterations.len(),
                "objective": nudged.objective,
                "final_gradient_norm": final_gradient_norm(&nudged),
                "against_strict": nudged_apart,
            },
            "final_gradient_norm": {
                "strict": final_gradient_norm(&strict),
                "relaxed": final_gradient_norm(&relaxed),
            },
            "strict_fit_names_no_mode": serde_json::to_value(&strict)?.get("execution").is_none(),
            "relaxed_fit_identical_at_thread_counts": [narrow, wide],
        }));
    }

    let head = std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .current_dir(root)
        .output()
        .ok()
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string());
    let report = json!({
        "issue": 17,
        "stage": 7,
        "description": "Each case fitted in the strict and in the relaxed numerical mode from the same start, at most 300 iterations, and the relaxed fit repeated at another thread count.",
        "head": head,
        "fits": rows,
    });
    let out = reports.join("relaxed_fits.json");
    fs::write(&out, serde_json::to_string_pretty(&report)? + "\n")?;
    println!("wrote {}", out.display());
    Ok(())
}

/// The single-thread workloads whose time `validation/scripts/execution_attribution.py`
/// attributes: evaluations and closures on the synthetic cohort and the checked-in covariate and
/// mixture fixtures, and whole fits, because what a fit repeats around an evaluation is only
/// visible from the fit.
#[cfg(not(feature = "memory-benchmark"))]
const WORKLOADS: [&str; 9] = [
    "pooled design, 300 subjects: evaluation",
    "pooled design, 300 subjects: closure",
    "covariate model, 60 subjects: evaluation",
    "covariate model, 60 subjects: closure",
    "two-class mixture: evaluation",
    "fit: no covariate, 48 subjects",
    "fit: covariate model, 60 subjects",
    "fit: pooled design, 300 subjects",
    "fit-occasion: 50 subjects",
];

/// Runs workload `name` once, announces `ready`, then loops it for `seconds` and reports how many
/// runs fit and their mean time. The sampling happens outside this process.
#[cfg(not(feature = "memory-benchmark"))]
fn workload_run(
    root: &Path,
    name: &str,
    seconds: f64,
    threads: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    use std::io::Write;

    // Named for the default: every workload is single-thread unless `--threads` says otherwise.
    let serial = policy(threads);
    let fit = |plan: ExecutableModelPlan, population: SegmentedPopulation, iterations: usize| {
        let serial = serial.clone();
        Box::new(move || {
            fit_with_optimizer(
                OptimizerKind::Rtr,
                &plan,
                &population,
                &serial,
                &FitConfig {
                    max_iterations: iterations,
                    ..FitConfig::default()
                },
            )
            .expect("fit");
        }) as Box<dyn Fn()>
    };
    let large = || {
        load_plan(
            root,
            "validation/large_scale/fixtures/sparse_multidose_study_initial.model.json",
        )
    };
    let covariate = || {
        (
            load_plan(
                root,
                "validation/covariates/fixtures/initial_covariate.model.json",
            ),
            load_population(
                root,
                "validation/covariates/fixtures/population.events.json",
            ),
        )
    };
    let operation: Box<dyn Fn()> = match name {
        "pooled design, 300 subjects: evaluation" => {
            let (plan, cohort, serial) = (large(), build_cohort(300), serial.clone());
            Box::new(move || {
                evaluate_population(&plan, &cohort, &serial).expect("evaluation");
            })
        }
        "pooled design, 300 subjects: closure" => {
            let (plan, cohort, serial) = (large(), build_cohort(300), serial.clone());
            Box::new(move || {
                population_laplace_nll_implicit_function_theorem_closure(&plan, &cohort, &serial)
                    .expect("closure");
            })
        }
        "covariate model, 60 subjects: evaluation" => {
            let ((plan, population), serial) = (covariate(), serial.clone());
            Box::new(move || {
                evaluate_population(&plan, &population, &serial).expect("evaluation");
            })
        }
        "covariate model, 60 subjects: closure" => {
            let ((plan, population), serial) = (covariate(), serial.clone());
            Box::new(move || {
                population_laplace_nll_implicit_function_theorem_closure(
                    &plan,
                    &population,
                    &serial,
                )
                .expect("closure");
            })
        }
        "two-class mixture: evaluation" => {
            let plan = load_plan(
                root,
                "validation/population_mixture/fixtures/two_class_recovery.model.json",
            );
            let population = load_population(root, "fixtures/one_compartment_oral.events.json");
            let serial = serial.clone();
            Box::new(move || {
                evaluate_population(&plan, &population, &serial).expect("evaluation");
            })
        }
        "fit: no covariate, 48 subjects" => fit(
            load_plan(
                root,
                "validation/geometric_uncertainty/fixtures/positive_initial.model.json",
            ),
            load_population(
                root,
                "validation/geometric_uncertainty/fixtures/population.events.json",
            ),
            12,
        ),
        "fit: covariate model, 60 subjects" => {
            let (plan, population) = covariate();
            fit(plan, population, 12)
        }
        "fit: pooled design, 300 subjects" => fit(large(), build_cohort(300), 3),
        "fit-occasion: 50 subjects" => {
            let plan = load_plan(
                root,
                "validation/iov_lumped_eta/fixtures/initial_occasion.model.json",
            );
            let population = load_population(
                root,
                "validation/iov_lumped_eta/fixtures/population.events.json",
            );
            let serial = serial.clone();
            Box::new(move || {
                fit_trust_region_occasion(
                    &plan,
                    &population,
                    &serial,
                    &OccasionFitConfig {
                        fit: FitConfig {
                            max_iterations: 8,
                            ..FitConfig::default()
                        },
                        inner: OccasionInnerTreatment::WarmStart,
                        logdet_gradient:
                            LogdetGradientCandidate::LinearizedModeCentralFiniteDifference {
                                step: 1e-4,
                            },
                        metric_density: Default::default(),
                    },
                )
                .expect("occasion fit");
            })
        }
        other => return Err(format!("no workload named `{other}`").into()),
    };

    // Once first, so first-use costs fall outside everything measured.
    operation();
    // The run time is taken here, before the sampler attaches: being suspended a thousand times
    // a second slows the sampled runs.
    let start = Instant::now();
    let mut timed = 0usize;
    while timed == 0 || start.elapsed().as_secs_f64() < 2.0 {
        operation();
        timed += 1;
    }
    let mean_time_s = start.elapsed().as_secs_f64() / timed as f64;
    println!("ready");
    std::io::stdout().flush()?;
    let start = Instant::now();
    let mut repetitions = 0usize;
    while repetitions == 0 || start.elapsed().as_secs_f64() < seconds {
        operation();
        repetitions += 1;
    }
    println!(
        "{}",
        json!({
            "workload": name,
            "timed_repetitions": timed,
            "mean_time_s": mean_time_s,
            "sampled_repetitions": repetitions,
        })
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()?;
    let reports = root.join("validation/execution/reports");
    fs::create_dir_all(&reports)?;

    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let mut cohorts = DEFAULT_COHORTS.to_vec();
    if let Some(position) = arguments
        .iter()
        .position(|argument| argument == "--cohorts")
    {
        cohorts = arguments
            .get(position + 1)
            .ok_or("--cohorts needs a comma-separated list")?
            .split(',')
            .map(str::parse)
            .collect::<Result<_, _>>()?;
    }

    #[cfg(feature = "memory-benchmark")]
    return memory_run(&root, &reports, &cohorts);

    #[cfg(not(feature = "memory-benchmark"))]
    {
        let value_of = |flag: &str| {
            arguments
                .iter()
                .position(|argument| argument == flag)
                .and_then(|position| arguments.get(position + 1))
        };
        if let Some(subjects) = value_of("--write-cohort") {
            // The cohort as an event document, for a measurement that runs the CLI on it
            // (`validation/scripts/execution_lane_fits.py`); nothing of it is checked in.
            let path = value_of("--to").ok_or("--write-cohort needs --to PATH")?;
            let document = CanonicalEventDocument {
                record_values: Default::default(),
                unit_definitions: None,
                resets: None,
                model_infusions: Vec::new(),
                timeline: None,
                measured_covariates: Vec::new(),
                schema_version: EVENTS_SCHEMA.to_string(),
                units: None,
                series: Vec::new(),
                dose_tags: Vec::new(),
                summary_statistics: Vec::new(),
                covariates: Vec::new(),
                records: cohort_records(subjects.parse()?),
            };
            fs::write(path, serde_json::to_string(&document)?)?;
            Ok(())
        } else if let Some(subjects) = value_of("--write-quadrature-cell") {
            // The `matrix_exponential` cell of the adaptive quadrature benchmarks (issue #252)
            // at a subject count, as a model package and an event document, for the same
            // measurement; nothing of it is checked in.
            let model = value_of("--model").ok_or("--write-quadrature-cell needs --model PATH")?;
            let path = value_of("--to").ok_or("--write-quadrature-cell needs --to PATH")?;
            let config = agq_models::Config {
                subjects: subjects.parse()?,
                ..agq_models::BASELINE
            };
            let population = agq_models::population(config, &agq_models::plan(config));
            let mut records: Vec<_> = population
                .subjects
                .iter()
                .flat_map(|subject| subject.events.iter().cloned())
                .collect();
            for (row, record) in records.iter_mut().enumerate() {
                record.source_row = row;
            }
            let document = CanonicalEventDocument {
                record_values: Default::default(),
                unit_definitions: None,
                resets: None,
                model_infusions: Vec::new(),
                timeline: None,
                measured_covariates: Vec::new(),
                schema_version: EVENTS_SCHEMA.to_string(),
                units: None,
                series: Vec::new(),
                dose_tags: Vec::new(),
                summary_statistics: Vec::new(),
                covariates: Vec::new(),
                records,
            };
            fs::write(model, serde_json::to_string(&agq_models::package(config))?)?;
            fs::write(path, serde_json::to_string(&document)?)?;
            Ok(())
        } else if arguments
            .iter()
            .any(|argument| argument == "--list-workloads")
        {
            for name in WORKLOADS {
                println!("{name}");
            }
            Ok(())
        } else if let Some(name) = value_of("--workload") {
            let seconds = value_of("--seconds").map_or(Ok(6.0), |text| text.parse::<f64>())?;
            let threads = value_of("--threads").map_or(Ok(1), |text| text.parse::<usize>())?;
            workload_run(&root, name, seconds, threads)
        } else if arguments
            .iter()
            .any(|argument| argument == "--relaxed-fits")
        {
            relaxed_fits_run(&root, &reports)
        } else if arguments.iter().any(|argument| argument == "--scaling-now") {
            let lanes = value_of("--lanes").map_or(Ok(4), |text| text.parse::<usize>())?;
            scaling_now_run(&root, &reports, &cohorts, lanes)
        } else {
            scaling_run(&root, &reports, &cohorts)
        }
    }
}
