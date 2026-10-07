//! Execution baseline for issue #17, stage 0: what a population evaluation costs today, where the
//! time goes, and how far thread scaling is from what this machine can deliver.
//!
//! Three runs, one executable, so every number in `validation/execution/README.md` comes from here:
//!
//! * the default run (`--release`) sweeps thread counts over seeded in-memory cohorts of 300, 1,000
//!   and 10,000 subjects built on the #16 pooled design, and records medians with raw samples, the
//!   execution counters (`mantra_engine::telemetry::execution_snapshot`), measured unit costs of the
//!   per-call structural work, a longest-processing-time scheduling ceiling from per-subject costs,
//!   and a calibrated machine ceiling from a pure parallel microbenchmark;
//! * `--attribution` (`--profile profiling`) samples single-thread evaluations with `pprof` and
//!   sorts every sample into what it was doing, on the synthetic cohort and on the checked-in
//!   covariate and mixture fixtures;
//! * built with `--features memory-benchmark`, it measures peak incremental heap instead.
//!
//! Nothing here is a correctness gate except the thread-count bitwise checks, which fail the run.
//! Regenerate with `just execution-baseline`.

// The memory build runs only `memory_run`; the timing and sampling helpers are unused there.
#![cfg_attr(feature = "memory-benchmark", allow(dead_code, unused_imports))]

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use mantra_data::{
    compile_events, DoseAdministration, EventKind, EventRecord, SegmentedPopulation,
};
use mantra_engine::{evaluate_population, evaluate_subject, telemetry};
use mantra_information::population_laplace_nll_implicit_function_theorem_closure;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::SubjectId;
use serde_json::{json, Value};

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
        let radius = (-2.0 * self.uniform().ln()).sqrt();
        radius * (2.0 * std::f64::consts::PI * self.uniform()).cos()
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
        total += dose * ka / (v * (ka - k)) * ((-k * dt).exp() - (-ka * dt).exp());
    }
    total.max(0.0)
}

/// A seeded cohort on the #16 pooled design, in its proportions: one sixth intensive sampling at
/// three dose levels, one third jittered clinic troughs at two, one half sparse opportunistic
/// samples at one. Every subject takes 181 daily doses.
fn build_cohort(subjects: usize) -> SegmentedPopulation {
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
        let cl = TRUTH_CL * eta[0].exp();
        let v = TRUTH_V * eta[1].exp();
        let ka = TRUTH_KA * eta[2].exp();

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
    compile_events(&records).expect("the synthetic cohort is a valid event stream")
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
            total += (index as f64 * 1e-7).exp().ln_1p().sqrt();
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
    telemetry::reset();
    telemetry::enable();
    operation();
    telemetry::disable();
    let execution = telemetry::execution_snapshot();
    let solver = telemetry::snapshot();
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

/// What a sample was doing, decided from its stack. A structural frame anywhere in the stack
/// claims the sample first, because that work is repeated per call and a prepared population or a
/// plan/binding split removes it whatever it was doing inside; otherwise the innermost frame that
/// names a category decides.
#[cfg(not(feature = "memory-benchmark"))]
fn classify(symbols: &[String]) -> &'static str {
    const STRUCTURAL: [(&str, &[&str]); 3] = [
        (
            "plan binding",
            &[
                "bind_subject_covariates",
                "bind_mixture_class",
                "with_covariates",
                "with_categorical_covariates",
                "with_mixture_class",
                "with_omega",
            ],
        ),
        (
            "event lowering and scheduling",
            &[
                "lower_doses",
                "nominal_events_for_execution",
                "events_for_execution",
                "EventScheduler",
                "lower_for_execution",
            ],
        ),
        (
            "covariate-use guards",
            &[
                "uses_covariates",
                "covariate_ids",
                "has_covariate_occurred_ids",
                "serde_json",
            ],
        ),
    ];
    const LEAF: [(&str, &[&str]); 8] = [
        (
            "allocation and copying",
            &[
                "alloc::alloc",
                "__rust_alloc",
                "__rust_dealloc",
                "__rust_realloc",
                "malloc",
                "free",
                "realloc",
                "RawVec",
                "nanov2",
                "szone",
                "_platform_mem",
                "drop_in_place",
                "as core::clone::Clone",
                "to_vec",
            ],
        ),
        (
            "ordered maps and identifiers",
            &["btree", "BTreeMap", "SemanticId"],
        ),
        (
            "jet arithmetic",
            &[
                "HigherOrderDual",
                "higher_order_dual",
                "SecondOrderDual",
                "ForwardValue",
                "fixed_jet",
                "leibniz",
                "Tensor3",
                "Tensor4",
                "tensor::",
                "FlatSquare",
                "DualNumber",
                "_outer",
            ],
        ),
        (
            "structural kernel",
            &[
                "propagate_to",
                "simulate_subject",
                "one_minus_exp",
                "mammillary",
                "kernel",
            ],
        ),
        (
            "likelihood",
            &["observation_nll", "likelihood", "record_nll", "residual"],
        ),
        (
            "expression evaluation",
            &["evaluate_expression", "individual_values", "seed_value"],
        ),
        (
            "mode search and linear algebra",
            &[
                "cholesky",
                "eta_search",
                "line_search",
                "logdet",
                "solve_",
                "eta_prior",
            ],
        ),
        (
            "closure assembly",
            &[
                "population_conditional_nll_closure",
                "implicit_function_theorem",
                "laplace",
            ],
        ),
    ];
    const SCHEDULING: [&str; 6] = [
        "rayon",
        "crossbeam",
        "pthread",
        "thread_start",
        "std::thread",
        "semaphore",
    ];
    // Elementary functions arrive as bare libm symbols.
    const LIBM: [&str; 12] = [
        "exp", "log", "pow", "expm1", "log1p", "erf", "erfc", "lgamma", "sqrt", "sin", "cos",
        "tgamma",
    ];
    for (category, patterns) in STRUCTURAL {
        if symbols
            .iter()
            .any(|symbol| patterns.iter().any(|pattern| symbol.contains(pattern)))
        {
            return category;
        }
    }
    for symbol in symbols {
        let bare = symbol.trim_start_matches('_');
        if LIBM.contains(&bare) {
            return "elementary functions";
        }
        for (category, patterns) in LEAF {
            if patterns.iter().any(|pattern| symbol.contains(pattern)) {
                return category;
            }
        }
        // Every evaluation runs below a pool's worker frames, so a pool frame deeper in the
        // stack says nothing: once a MANTRA frame is reached the sample was doing MANTRA work
        // that no category above names.
        if symbol.contains("mantra_") {
            return "other";
        }
        if SCHEDULING.iter().any(|pattern| symbol.contains(pattern)) {
            return "thread pool build, wake and teardown";
        }
    }
    "other"
}

#[cfg(not(feature = "memory-benchmark"))]
fn attribute(name: &str, operation: impl Fn()) -> Result<Value, Box<dyn std::error::Error>> {
    // Enough repetitions for a few thousand samples at 1 kHz.
    let start = Instant::now();
    operation();
    let once = start.elapsed().as_secs_f64();
    let repetitions = ((4.0 / once.max(1e-6)).ceil() as usize).clamp(1, 20_000);
    let guard = pprof::ProfilerGuardBuilder::default()
        .frequency(1000)
        .build()?;
    for _ in 0..repetitions {
        operation();
    }
    let report = guard.report().build()?;
    let mut categories: HashMap<&'static str, isize> = HashMap::new();
    let mut leaves: HashMap<&'static str, HashMap<String, isize>> = HashMap::new();
    let mut total = 0isize;
    for (frames, count) in report.data.iter() {
        // Innermost first, inlined frames included.
        let symbols: Vec<String> = frames
            .frames
            .iter()
            .flat_map(|inlined| inlined.iter().map(|symbol| symbol.name()))
            .collect();
        let category = classify(&symbols);
        *categories.entry(category).or_insert(0) += count;
        if let Some(leaf) = symbols.first() {
            *leaves
                .entry(category)
                .or_default()
                .entry(leaf.clone())
                .or_insert(0) += count;
        }
        total += count;
    }
    // The innermost frames behind each category, so a share can be checked against what the
    // samples actually were.
    let top_leaves = |category: &str| -> Vec<Value> {
        let mut ranked: Vec<_> = leaves
            .get(category)
            .map(|map| map.iter().collect())
            .unwrap_or_default();
        ranked.sort_by_key(|(symbol, samples)| (std::cmp::Reverse(**samples), (*symbol).clone()));
        ranked
            .into_iter()
            .take(6)
            .map(|(symbol, samples)| json!({ "frame": symbol, "samples": samples }))
            .collect()
    };
    let mut ranked: Vec<_> = categories.into_iter().collect();
    ranked.sort_by_key(|(category, samples)| (std::cmp::Reverse(*samples), *category));
    println!("  {name}: {total} samples over {repetitions} repetitions");
    Ok(json!({
        "workload": name,
        "repetitions": repetitions,
        "single_run_time_s": once,
        "samples": total,
        "categories": ranked
            .into_iter()
            .map(|(category, samples)| json!({
                "category": category,
                "samples": samples,
                "share": samples as f64 / total.max(1) as f64,
                "top_innermost_frames": top_leaves(category),
            }))
            .collect::<Vec<_>>(),
    }))
}

#[cfg(not(feature = "memory-benchmark"))]
fn attribution_run(
    root: &Path,
    reports: &Path,
    report_name: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let serial = policy(1);
    let large = load_plan(
        root,
        "validation/large_scale/fixtures/sparse_multidose_study_initial.model.json",
    );
    let cohort = build_cohort(300);
    let covariate = load_plan(
        root,
        "validation/covariates/fixtures/initial_covariate.model.json",
    );
    let covariate_population = load_population(
        root,
        "validation/covariates/fixtures/population.events.json",
    );
    let mixture = load_plan(
        root,
        "validation/population_mixture/fixtures/two_class_recovery.model.json",
    );
    let oral = load_population(root, "fixtures/one_compartment_oral.events.json");

    println!("sampling ...");
    let mut workloads = Vec::new();
    workloads.push(attribute(
        "pooled design, 300 subjects: evaluation",
        || {
            evaluate_population(&large, &cohort, &serial).expect("evaluation");
        },
    )?);
    workloads.push(attribute("pooled design, 300 subjects: closure", || {
        population_laplace_nll_implicit_function_theorem_closure(&large, &cohort, &serial)
            .expect("closure");
    })?);
    workloads.push(attribute(
        "covariate model, 60 subjects: evaluation",
        || {
            evaluate_population(&covariate, &covariate_population, &serial).expect("evaluation");
        },
    )?);
    workloads.push(attribute("covariate model, 60 subjects: closure", || {
        population_laplace_nll_implicit_function_theorem_closure(
            &covariate,
            &covariate_population,
            &serial,
        )
        .expect("closure");
    })?);
    workloads.push(attribute("two-class mixture: evaluation", || {
        evaluate_population(&mixture, &oral, &serial).expect("evaluation");
    })?);

    let report = json!({
        "issue": 17,
        "description": "Where single-thread time goes, by sampling (pprof, 1 kHz, profiling profile). Sampling varies run to run: shares are evidence of which kind of work dominates, not exact numbers.",
        "rule": "A structural frame (plan binding, event lowering and scheduling, covariate-use guards) anywhere in the stack claims the sample; otherwise the innermost frame naming a category decides, a MANTRA frame naming none is `other`, and a thread-pool frame reached before any MANTRA frame is pool build, wake and teardown.",
        "workloads": workloads,
    });
    let out = reports.join(report_name);
    fs::write(&out, serde_json::to_string_pretty(&report)? + "\n")?;
    println!("wrote {}", out.display());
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
        if arguments.iter().any(|argument| argument == "--attribution") {
            // `--report NAME` writes a later measurement beside the stage-0 one instead of
            // over it.
            let report_name = arguments
                .iter()
                .position(|argument| argument == "--report")
                .map(|position| {
                    arguments
                        .get(position + 1)
                        .ok_or("--report needs a file name")
                })
                .transpose()?
                .map_or("execution_attribution.json", String::as_str);
            attribution_run(&root, &reports, report_name)
        } else {
            scaling_run(&root, &reports, &cohorts)
        }
    }
}
