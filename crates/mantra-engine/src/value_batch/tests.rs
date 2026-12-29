//! The recorded programs, tables and event loop held to `observation_nll_at_eta`, by a back end
//! that interprets the programs. A device's own source is held by `mantra-kernel-cuda`.

use super::*;

#[path = "../../../support/closed_form_items.rs"]
mod items;

/// What the back end does wrong on purpose.
#[derive(Clone, Copy, PartialEq)]
enum Defect {
    None,
    /// Terms added last record first.
    SumOrder,
    /// The last read is not scored.
    SkippedRead,
    /// A dose at a sample's time is given after it.
    DoseAfterSample,
    /// Each item reads the next lane's records.
    SwappedSubject,
    /// The inflow of the step before.
    StaleInflow,
    /// A record below a limit is scored as one observed at it.
    LimitAsObservation,
}

struct Interpreter(Defect);

/// Whether the step scores a record, observed or below a limit.
fn is_read(step: &ValueStep) -> bool {
    [ValueAction::Read as i32, ValueAction::ReadBelow as i32].contains(&step.action)
}

impl Interpreter {
    /// An item's carriers at its start, or how it ends with none.
    fn seed(
        p: &ValueProblem,
        fixed: &[f64],
        numbers: &[f64],
    ) -> std::result::Result<Vec<f64>, ValueEnd> {
        let seed = match &p.seed {
            ValueSeed::Given => return Ok(numbers.to_vec()),
            ValueSeed::Recorded(seed) => seed,
        };
        let leaves: Vec<f64> = fixed
            .iter()
            .copied()
            .chain(seed.random.iter().map(|&at| numbers[at]))
            .collect();
        let Some(values) = seed.individual.iter().find_map(|path| run(path, &leaves)) else {
            return Err(ValueEnd::NoArm);
        };
        if values.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
            return Err(ValueEnd::Unfinished);
        }
        Ok(run(&seed.carriers, &values).unwrap())
    }

    /// Writes what a step's or a dose's program returned: `false` where it reports an error.
    fn write(kernel: &ValueKernel, at: &mut [f64], returned: &[f64]) -> bool {
        for (&carrier, &value) in kernel.state.iter().zip(returned) {
            at[carrier as usize] = value;
        }
        returned[kernel.state.len()] == 0.0
    }

    fn item(
        &self,
        p: &ValueProblem,
        steps: &[ValueStep],
        inputs: &[f64],
        numbers: &[f64],
    ) -> std::result::Result<Vec<f64>, ValueEnd> {
        let (fixed, scales) = inputs.split_at(p.fixed());
        let kernel = &p.kernel;
        let count = kernel.carriers;
        let mut at = match Self::seed(p, fixed, numbers) {
            Ok(at) => at,
            Err(end) => return Err(end),
        };
        // The interval's place, after the carriers.
        at.push(0.0);
        let mut terms = Vec::new();
        let mut order: Vec<ValueStep> = steps.to_vec();
        if self.0 == Defect::DoseAfterSample {
            for i in 1..order.len() {
                if order[i].interval == 0.0 && is_read(&order[i]) {
                    let (dose, read) = (order[i - 1], order[i]);
                    order[i - 1] = ValueStep {
                        interval: dose.interval,
                        inflow: dose.inflow,
                        ..read
                    };
                    order[i] = ValueStep {
                        interval: 0.0,
                        ..dose
                    };
                }
            }
        }
        let mut before = 0.0;
        for step in &order {
            if step.interval != 0.0 {
                at[count] = step.interval;
                let inflow = if self.0 == Defect::StaleInflow {
                    before
                } else {
                    step.inflow
                };
                before = step.inflow;
                for (carrier, inflow) in [
                    (kernel.inflow, inflow),
                    (kernel.depot_inflow, step.depot_inflow),
                ] {
                    match carrier {
                        Some(carrier) => at[carrier as usize] = inflow,
                        None if inflow != 0.0 => return Err(ValueEnd::Unfinished),
                        None => {}
                    }
                }
                let stepped = kernel
                    .steps
                    .iter()
                    .find_map(|arm| ValueKernel::stepped(arm, &at));
                match stepped {
                    Some(returned) if Self::write(kernel, &mut at, &returned) => {}
                    None if kernel.one_path => return Err(ValueEnd::NoStep),
                    _ => return Err(ValueEnd::Unfinished),
                }
            }
            if is_read(step) {
                let endpoint = step.endpoint as usize;
                let prediction = run(&kernel.read_outs[endpoint], &at[..count]).unwrap()[0];
                if p.predictions {
                    terms.push(prediction);
                    continue;
                }
                let [first, second] = [scales[2 * endpoint], scales[2 * endpoint + 1]];
                let below = step.action == ValueAction::ReadBelow as i32
                    && self.0 != Defect::LimitAsObservation;
                let term = run(
                    &p.terms[endpoint].1[usize::from(below)],
                    &[step.number, prediction, first, second],
                );
                let term = term.unwrap();
                if term[1] != 0.0 {
                    return Err(ValueEnd::Unfinished);
                }
                terms.push(term[0]);
            } else if step.action != ValueAction::Nothing as i32 {
                let dose = kernel
                    .doses
                    .iter()
                    .find(|(action, _)| *action == step.action);
                let dosed = dose.and_then(|(_, dose)| {
                    let mut inputs = at[..count].to_vec();
                    inputs.push(step.number);
                    run(dose, &inputs)
                });
                match dosed {
                    Some(returned) if Self::write(kernel, &mut at, &returned) => {}
                    _ => return Err(ValueEnd::Unfinished),
                }
            }
        }
        if self.0 == Defect::SumOrder {
            terms.reverse();
        }
        if self.0 == Defect::SkippedRead {
            terms.pop();
        }
        if p.predictions {
            return Ok(terms);
        }
        Ok(vec![terms.into_iter().fold(0.0, |sum, term| sum + term)])
    }
}

impl ValueBatchBackend for Interpreter {
    fn name(&self) -> String {
        "interpreter".into()
    }

    fn evaluate(
        &self,
        problem: &ValueProblem,
        tables: &Arc<ValueTables>,
        items: &ValueItems<'_>,
    ) -> std::result::Result<ValueAnswer, String> {
        let (stride, width) = (problem.lane_width(), problem.item_width());
        let mut numbers = vec![0.0; items.numbers];
        let ends = items.lane.iter().enumerate().map(|(item, &lane)| {
            let lane = lane as usize;
            let swapped = usize::from(self.0 == Defect::SwappedSubject);
            let (first, last) = items.ranges[(lane + swapped) % items.ranges.len()];
            let found = self.item(
                problem,
                &tables.steps[first as usize..last as usize],
                &items.inputs[lane * stride..(lane + 1) * stride],
                &items.per_item[item * width..(item + 1) * width],
            );
            match found {
                Ok(found) => {
                    numbers[items.first[item] as usize..][..found.len()].copy_from_slice(&found);
                    ValueEnd::Value
                }
                Err(end) => end,
            }
        });
        let ends = ends.collect();
        Ok(ValueAnswer { ends, numbers })
    }
}

const RECORDS: items::Records = items::Records {
    doses: 24,
    samples: 30,
    mixed: true,
    two_endpoints: false,
};

/// The items' results and report, and how many differ from the engine's.
fn held(
    plan: &ExecutableModelPlan,
    subjects: &[SubjectEvents],
    effects: &[f64],
    defect: Defect,
) -> (usize, OdeBatchReport) {
    let solver = GenericOdeSolverPolicy::default();
    let batch = ValueBatch::new(Arc::new(Interpreter(defect)), plan, solver).unwrap();
    let bound: Vec<_> = subjects
        .iter()
        .map(|subject| {
            let bound = crate::covariates::bind_subject_covariates(plan, subject).unwrap();
            bound.unwrap_or_else(|| plan.clone())
        })
        .collect();
    let pairs: Vec<_> = bound.iter().zip(subjects).collect();
    let tables = batch.tables(&pairs);
    let lanes: Vec<_> = pairs
        .iter()
        .enumerate()
        .map(|(table, (plan, subject))| ValueLane {
            plan,
            subject,
            table,
        })
        .collect();
    let width = plan.eta_ids.len();
    let count = effects.len() / width;
    let items: Vec<u32> = (0..count).map(|i| (i % subjects.len()) as u32).collect();
    let (found, report) = batch.evaluate(&batch.lanes(&tables, lanes), &items, effects);
    assert_eq!(
        report.solved + report.engine.values().sum::<usize>(),
        count,
        "every item is counted once"
    );
    let different = found.iter().enumerate().filter(|(item, found)| {
        let eta = &effects[item * width..(item + 1) * width];
        let subject = &subjects[items[*item] as usize];
        match (
            crate::observation_nll_at_eta(plan, subject, eta, solver),
            found,
        ) {
            (Ok(engine), Ok(found)) => engine.to_bits() != found.to_bits(),
            (Err(engine), Err(found)) => engine.to_string() != found.to_string(),
            _ => true,
        }
    });
    (different.count(), report)
}

#[test]
fn a_batch_gives_the_engine_s_bits_under_every_law() {
    for law in [
        "additive",
        "proportional",
        "combined",
        "lognormal",
        "two endpoints",
    ] {
        let two_endpoints = law == "two endpoints";
        let records = items::Records {
            two_endpoints,
            ..RECORDS
        };
        let mut subjects = items::population(5, records, 11);
        let plan = items::plan(law, false);
        let effects = items::effects(60, 3, 5);
        for censored in [false, true] {
            if censored {
                items::censor_every_third(&mut subjects);
            }
            let (different, report) = held(&plan, &subjects, &effects, Defect::None);
            assert_eq!(different, 0, "{law}, censored: {censored}");
            assert_eq!(report.solved, 60, "{law}: {report:?}");
        }
    }
}

#[test]
fn a_path_met_later_is_recorded_and_no_item_is_lost() {
    let subjects = items::population(3, RECORDS, 3);
    let plan = items::plan("combined", true);
    let (different, report) = held(&plan, &subjects, &items::effects(40, 3, 9), Defect::None);
    assert_eq!((different, report.solved), (0, 40), "{report:?}");
    // The two subjects' paths are not one: the first path alone answers half of them.
    let paths = |fast: f64| {
        let bound = crate::covariates::bind_subject_covariates(&plan, &subjects[fast as usize]);
        let bound = bound.unwrap().expect("a plan that reads a covariate");
        let fixed = bound.individual_value_fixed_leaves().unwrap();
        let random = vec![0.1; bound.individual_value_leaves().unwrap().2.len()];
        let (path, _) = bound.record_individual_values(&fixed, &random).unwrap();
        (path, [fixed, random].concat())
    };
    let ((first, _), (_, second)) = (paths(0.0), paths(1.0));
    assert!(!answers(&first, &second));
}

/// What the back end cannot finish is the engine's, its value or its error, and is counted.
#[test]
fn an_unfinished_item_and_a_refused_subject_are_the_engine_s() {
    let mut subjects = items::population(3, RECORDS, 3);
    // The engine refuses right censoring under these laws.
    let censored = subjects[1]
        .events
        .iter_mut()
        .find(|record| matches!(record.event, mantra_data::EventKind::Observation { .. }));
    censored.unwrap().event = mantra_data::EventKind::right_censored(0.1);
    let plan = items::plan("combined", false);
    let mut effects = items::effects(9, 3, 9);
    // A clearance that is not finite: the engine's error.
    effects[0] = 1e4;
    let (different, report) = held(&plan, &subjects, &effects, Defect::None);
    assert_eq!(different, 0);
    assert_eq!(report.solved, 5, "{report:?}");
    assert_eq!(
        report.engine["a record censored other than from the left"], 3,
        "{report:?}"
    );
}

/// A sample before any drug has no density under proportional error: the engine names the record.
#[test]
fn a_record_at_zero_variance_is_the_engine_s_error() {
    let mut subjects = items::population(1, RECORDS, 3);
    let mut early = subjects[0]
        .events
        .iter()
        .find(|record| matches!(record.event, mantra_data::EventKind::Observation { .. }))
        .unwrap()
        .clone();
    early.time = 0.0;
    early.source_row = 100_000;
    subjects[0].events.insert(0, early);
    for event in [
        subjects[0].events[0].event.clone(),
        mantra_data::EventKind::left_censored(0.1),
    ] {
        subjects[0].events[0].event = event;
        for law in ["proportional", "lognormal"] {
            let plan = items::plan(law, false);
            let effects = items::effects(4, 3, 9);
            let (different, report) = held(&plan, &subjects, &effects, Defect::None);
            assert_eq!((different, report.solved), (0, 0), "{law}: {report:?}");
        }
    }
}

/// A model and events of the repository, compiled, with its first `count` subjects.
fn package(model: &str, events: &str, count: usize) -> (ExecutableModelPlan, Vec<SubjectEvents>) {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let plan = mantra_model::load_model_package(&std::fs::read(root.join(model)).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let events = std::fs::read(root.join(events)).unwrap();
    let events = mantra_data::load_event_document(&events).unwrap().document;
    let events = mantra_data::compile_event_document(&events).unwrap();
    let plan = crate::covariates::bind_series_backed_covariates(plan, &events.declarations);
    let subjects = events.subjects.into_iter().take(count).collect();
    (plan.unwrap(), subjects)
}

/// Every stepped kernel the engine seeds itself: an item starts from the carriers the value
/// pass starts from and runs the kernel's own step, dose and read-out as recorded. Fails for a
/// carrier the step writes and the programs do not return, a mode summed in another order, a
/// dose into another compartment, and an inflow left on after its stop.
#[test]
fn a_kernel_the_engine_seeds_gives_the_engine_s_bits() {
    let example = |name: &str| {
        let directory = format!("examples/models/{name}");
        (
            format!("{directory}/model.json"),
            format!("{directory}/events.json"),
        )
    };
    let fixture = |name: &str| {
        (
            format!("fixtures/{name}.model.json"),
            format!("fixtures/{name}.events.json"),
        )
    };
    for (name, (model, events)) in [
        ("two-compartment-iv", example("two-compartment-iv")),
        ("two-compartment-oral", example("two-compartment-oral")),
        (
            "three-compartment-iv-infusion",
            example("three-compartment-iv-infusion"),
        ),
        ("michaelis-menten", example("michaelis-menten-elimination")),
        (
            "zero-order",
            fixture("one_compartment_zero_order_elimination_multi_dose"),
        ),
        (
            "matrix exponential",
            fixture("two_compartment_matrix_exponential"),
        ),
        (
            "parent and metabolite",
            fixture("parent_metabolite_enterohepatic"),
        ),
    ] {
        let (plan, subjects) = package(&model, &events, 6);
        let width = plan.eta_ids.len();
        let count = 5 * subjects.len();
        let effects = items::effects(count, width, 13);
        let (different, report) = held(&plan, &subjects, &effects, Defect::None);
        assert_eq!(different, 0, "{name}: {report:?}");
        assert_eq!(report.solved, count, "{name}: {report:?}");
        for (what, defect) in [
            ("sum order", Defect::SumOrder),
            ("skipped read", Defect::SkippedRead),
            ("swapped subject", Defect::SwappedSubject),
        ] {
            // One subject has no other's records to read.
            if defect == Defect::SwappedSubject && subjects.len() == 1 {
                continue;
            }
            assert!(
                held(&plan, &subjects, &effects, defect).0 > 0,
                "{name}: {what}"
            );
        }
    }
}

/// A simulation's items: the prediction of every record that has one, missing ones among them,
/// is [`crate::simulate_subject_predictions`]' number. Fails for a read left out or scored, a
/// record of another subject, and an item's numbers written over another's.
#[test]
fn a_batch_of_predictions_gives_the_engine_s_bits() {
    let fixture = |name: &str| {
        (
            format!("fixtures/{name}.model.json"),
            format!("fixtures/{name}.events.json"),
        )
    };
    let example = |name: &str| {
        let directory = format!("examples/models/{name}");
        (
            format!("{directory}/model.json"),
            format!("{directory}/events.json"),
        )
    };
    let mut swapped = 0;
    for (name, (model, events)) in [
        ("one-compartment oral", fixture("one_compartment_oral")),
        ("two-compartment-oral", example("two-compartment-oral")),
        (
            "matrix exponential",
            fixture("two_compartment_matrix_exponential"),
        ),
    ] {
        let (plan, mut subjects) = package(&model, &events, 5);
        // A record with no observation has a prediction all the same.
        for (at, subject) in subjects.iter_mut().enumerate() {
            let mut seen = 0;
            for record in &mut subject.events {
                // No two subjects of one design.
                record.time *= 1.0 + 0.125 * at as f64;
                if record.event.is_observation() {
                    seen += 1;
                    if seen % 2 == 0 {
                        record.event = mantra_data::EventKind::MissingObservation;
                    }
                }
            }
        }
        let solver = GenericOdeSolverPolicy::default();
        let bound: Vec<_> = subjects
            .iter()
            .map(|subject| {
                let bound = crate::covariates::bind_subject_covariates(&plan, subject).unwrap();
                bound.unwrap_or_else(|| plan.clone())
            })
            .collect();
        let pairs: Vec<_> = bound.iter().zip(&subjects).collect();
        let width = plan.eta_ids.len();
        let items: Vec<u32> = (0..4 * subjects.len())
            .map(|i| (i % subjects.len()) as u32)
            .collect();
        let effects = items::effects(items.len(), width, 17);
        let mut differing = Vec::new();
        for defect in [Defect::None, Defect::SkippedRead, Defect::SwappedSubject] {
            let backend = Arc::new(Interpreter(defect));
            let batch = ValueBatch::of_predictions(backend, &plan, solver).unwrap();
            let tables = batch.tables(&pairs);
            let lane = |(table, &(plan, subject)): (usize, &(_, _))| ValueLane {
                plan,
                subject,
                table,
            };
            let lanes = batch.lanes(&tables, pairs.iter().enumerate().map(lane).collect());
            let (found, _) = batch.answers(&lanes, &items, &effects);
            let different = found.iter().enumerate().filter(|(item, found)| {
                let eta = &effects[item * width..(item + 1) * width];
                let subject = &subjects[items[*item] as usize];
                let engine = crate::simulate_subject_predictions(&plan, subject, eta, solver);
                let engine: Vec<u64> = engine
                    .unwrap()
                    .iter()
                    .map(|row| row.prediction.to_bits())
                    .collect();
                assert!(engine.len() > 2, "{name}: the subject has records");
                let bits = |found: &Vec<f64>| found.iter().map(|n| n.to_bits()).collect();
                found.as_ref().ok().map(bits) != Some(engine)
            });
            differing.push(different.count());
        }
        assert_eq!(differing[0], 0, "{name}");
        assert!(differing[1] > 0, "{name}: {differing:?}");
        // Subjects of one design have one table: another's records are then the subject's own.
        swapped += differing[2];
    }
    assert!(
        swapped > 0,
        "another subject's records change no prediction"
    );
}

/// The comparison above notices each defect a back end could plausibly have.
#[test]
fn a_planted_defect_changes_a_result() {
    let mut subjects = items::population(5, RECORDS, 11);
    items::censor_every_third(&mut subjects);
    let plan = items::plan("combined", false);
    let effects = items::effects(60, 3, 5);
    for (name, defect) in [
        ("sum order", Defect::SumOrder),
        ("skipped read", Defect::SkippedRead),
        ("dose after sample", Defect::DoseAfterSample),
        ("swapped subject", Defect::SwappedSubject),
        ("stale inflow", Defect::StaleInflow),
        ("limit as observation", Defect::LimitAsObservation),
    ] {
        assert!(held(&plan, &subjects, &effects, defect).0 > 0, "{name}");
    }
}

/// Another parameter set needs no other tables, and is not answered with the first one's values.
#[test]
fn lanes_of_two_parameter_sets_share_a_subject_s_table() {
    let solver = GenericOdeSolverPolicy::default();
    let subjects = items::population(2, RECORDS, 7);
    let plan = items::plan("combined", false);
    let other = items::plan_at("combined", false, &[("CL", 5.5), ("SIGMA_PROP", 0.17)]);
    let batch = ValueBatch::new(Arc::new(Interpreter(Defect::None)), &plan, solver).unwrap();
    let pairs: Vec<_> = subjects.iter().map(|subject| (&plan, subject)).collect();
    let tables = batch.tables(&pairs);
    let plans = [&plan, &other];
    let lanes: Vec<_> = plans
        .into_iter()
        .flat_map(|plan| {
            subjects
                .iter()
                .enumerate()
                .map(move |(table, subject)| ValueLane {
                    plan,
                    subject,
                    table,
                })
        })
        .collect();
    let effects = items::effects(4, 3, 1);
    let (found, report) = batch.evaluate(&batch.lanes(&tables, lanes), &[0, 1, 2, 3], &effects);
    assert_eq!(report.solved, 4);
    for (item, found) in found.into_iter().enumerate() {
        let eta = &effects[3 * item..3 * item + 3];
        let (plan, subject) = (plans[item / 2], &subjects[item % 2]);
        let engine = crate::observation_nll_at_eta(plan, subject, eta, solver).unwrap();
        assert_eq!(found.unwrap().to_bits(), engine.to_bits());
    }
}

#[test]
fn a_plan_with_no_batched_form_is_refused_by_name() {
    let package = include_str!("../../../../fixtures/one_compartment_iv_initial_state.model.json");
    let plan = mantra_model::load_model_package(package.as_bytes())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let backend = Arc::new(Interpreter(Defect::None));
    let refusal = ValueBatch::new(backend, &plan, GenericOdeSolverPolicy::default())
        .err()
        .unwrap();
    assert!(refusal.to_string().contains("initial amounts"), "{refusal}");
}
