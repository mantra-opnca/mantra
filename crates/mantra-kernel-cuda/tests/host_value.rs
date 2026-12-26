//! The generated source of whole items (issue #480), compiled as C by this machine's compiler and
//! run as a back end of the engine's batched values, against `observation_nll_at_eta`.
#![cfg(unix)]

#[path = "../../support/closed_form_items.rs"]
mod closed_form_items;
#[allow(dead_code)]
#[path = "../support/host_c.rs"]
mod host_c;

use std::sync::Arc;

use closed_form_items::{censor_every_third, effects, plan, population, Records};
use mantra_engine::value_batch::{
    ValueBatch, ValueBatchBackend, ValueEnd, ValueItems, ValueLane, ValueProblem, ValueStep,
    ValueTables,
};

struct HostValues(&'static str);

type Run = unsafe extern "C" fn(
    *const ValueStep,
    *const i32,
    *const f64,
    *const i32,
    *const f64,
    *mut f64,
    *mut i32,
    i32,
);

impl ValueBatchBackend for HostValues {
    fn name(&self) -> String {
        "host C".into()
    }

    fn evaluate(
        &self,
        problem: &ValueProblem,
        tables: &Arc<ValueTables>,
        items: &ValueItems<'_>,
    ) -> Result<Vec<ValueEnd>, String> {
        let mut source =
            mantra_kernel_cuda::value::source(problem).map_err(|why| why.to_string())?;
        source.push_str(&format!(
            "void run(const Step *steps, const int *ranges, const double *inputs, \
             const int *lanes, const double *effects, double *values, int *ends, int count) {{\n\
             for (int at = 0; at < count; at++) {{ int lane = lanes[at];\n\
             ends[at] = value_item(steps, ranges[2 * lane], ranges[2 * lane + 1], \
             inputs + lane * {}, effects + at * {}, values + at); }}\n}}\n",
            problem.fixed + 2 * problem.terms.len(),
            problem.effects,
        ));
        let name = format!("value-{}-{}", self.0, problem.identity);
        // SAFETY: the function just compiled, whose parameters `Run` lists.
        let run: Run = unsafe { std::mem::transmute(host_c::compiled(&source, &name)) };
        let flat = |&(first, last): &(u32, u32)| [first as i32, last as i32];
        let ranges: Vec<i32> = items.ranges.iter().flat_map(flat).collect();
        let lanes: Vec<i32> = items.lane.iter().map(|&lane| lane as i32).collect();
        let (mut values, mut ends) = (vec![0.0; lanes.len()], vec![0; lanes.len()]);
        // SAFETY: the arrays are of the sizes the source indexes, as the engine laid them out.
        unsafe {
            run(
                tables.steps.as_ptr(),
                ranges.as_ptr(),
                items.inputs.as_ptr(),
                lanes.as_ptr(),
                items.effects.as_ptr(),
                values.as_mut_ptr(),
                ends.as_mut_ptr(),
                lanes.len() as i32,
            )
        }
        Ok(values
            .into_iter()
            .zip(ends)
            .map(|(value, end)| match end {
                0 => ValueEnd::Value(value),
                1 => ValueEnd::NoArm,
                _ => ValueEnd::Unfinished,
            })
            .collect())
    }
}

fn hold(law: &'static str, two_paths: bool) {
    for censored in [false, true] {
        hold_records(law, two_paths, censored);
    }
}

fn hold_records(law: &'static str, two_paths: bool, censored: bool) {
    let records = Records {
        // The last record is a scored sample: a step left out at the end is then a difference.
        doses: 41,
        samples: 43,
        mixed: true,
        two_endpoints: law == "two endpoints",
    };
    let (plan, solver) = (plan(law, two_paths), Default::default());
    let mut subjects = population(6, records, 29);
    if censored {
        censor_every_third(&mut subjects);
    }
    let bound: Vec<_> = subjects
        .iter()
        .map(|subject| {
            mantra_engine::covariates::bind_subject_covariates(&plan, subject)
                .unwrap()
                .unwrap_or_else(|| plan.clone())
        })
        .collect();
    let batch = ValueBatch::new(Arc::new(HostValues(law)), &plan, solver).unwrap();
    let pairs: Vec<_> = bound.iter().zip(&subjects).collect();
    let tables = batch.tables(&pairs);
    let lane = |(table, &(plan, subject)): (usize, &(_, _))| ValueLane {
        plan,
        subject,
        table,
    };
    let lanes = batch.lanes(&tables, pairs.iter().enumerate().map(lane).collect());
    let items: Vec<u32> = (0..240).map(|item| item % 6).collect();
    let effects = effects(items.len(), 3, 31);
    let (found, report) = batch.evaluate(&lanes, &items, &effects);
    assert_eq!(report.solved, items.len(), "{law}: {report:?}");
    for (item, found) in found.into_iter().enumerate() {
        let (plan, subject) = pairs[items[item] as usize];
        let eta = &effects[3 * item..3 * item + 3];
        let engine = mantra_engine::observation_nll_at_eta(plan, subject, eta, solver).unwrap();
        assert_eq!(found.unwrap().to_bits(), engine.to_bits(), "{law} {item}");
    }
}

#[test]
fn a_whole_item_in_the_generated_source_gives_the_engine_s_bits() {
    hold("additive", true);
    hold("proportional", false);
    hold("combined", false);
    hold("lognormal", false);
    hold("two endpoints", false);
}
