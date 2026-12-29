//! The generated source of whole items (issue #480) compiled as C by this machine's compiler: a
//! back end of the engine's batched values that a test installs in a device's place.

use std::sync::Arc;

use mantra_engine::value_batch::{
    ValueAnswer, ValueBatchBackend, ValueEnd, ValueItems, ValueProblem, ValueStep, ValueTables,
};

use super::host_c;

pub struct HostValues(pub &'static str);

type Run = unsafe extern "C" fn(
    *const ValueStep,
    *const i32,
    *const f64,
    *const i32,
    *const f64,
    *const i32,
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
    ) -> Result<ValueAnswer, String> {
        let mut source =
            mantra_kernel_cuda::value::source(problem).map_err(|why| why.to_string())?;
        source.push_str(&format!(
            "void run(const Step *steps, const int *ranges, const double *inputs, \
             const int *lanes, const double *effects, const int *firsts, double *values, \
             int *ends, int count) {{\n\
             for (int at = 0; at < count; at++) {{ int lane = lanes[at];\n\
             ends[at] = value_item(steps, ranges[2 * lane], ranges[2 * lane + 1], \
             inputs + lane * {}, effects + at * {}, values + firsts[at]); }}\n}}\n",
            problem.lane_width(),
            problem.item_width(),
        ));
        let name = format!("value-{}-{}", self.0, problem.identity);
        // SAFETY: the function just compiled, whose parameters `Run` lists.
        let run: Run = unsafe { std::mem::transmute(host_c::compiled(&source, &name)) };
        let flat = |&(first, last): &(u32, u32)| [first as i32, last as i32];
        let ranges: Vec<i32> = items.ranges.iter().flat_map(flat).collect();
        let lanes: Vec<i32> = items.lane.iter().map(|&lane| lane as i32).collect();
        let firsts: Vec<i32> = items.first.iter().map(|&first| first as i32).collect();
        let (mut values, mut ends) = (vec![0.0; items.numbers], vec![0; lanes.len()]);
        // SAFETY: the arrays are of the sizes the source indexes, as the engine laid them out.
        unsafe {
            run(
                tables.steps.as_ptr(),
                ranges.as_ptr(),
                items.inputs.as_ptr(),
                lanes.as_ptr(),
                items.per_item.as_ptr(),
                firsts.as_ptr(),
                values.as_mut_ptr(),
                ends.as_mut_ptr(),
                lanes.len() as i32,
            )
        }
        let ends = ends
            .into_iter()
            .map(|end| match end {
                0 => ValueEnd::Value,
                1 => ValueEnd::NoArm,
                3 => ValueEnd::NoStep,
                _ => ValueEnd::Unfinished,
            })
            .collect();
        Ok(ValueAnswer {
            ends,
            numbers: values,
        })
    }
}
