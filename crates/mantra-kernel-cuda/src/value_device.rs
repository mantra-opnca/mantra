//! Whole items of the observation term on a [`Device`] (issue #480).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

use cudarc::driver::{CudaFunction, CudaSlice, DeviceRepr, PushKernelArg};
use mantra_engine::value_batch::{
    ValueAnswer, ValueBatchBackend, ValueEnd, ValueItems, ValueProblem, ValueStep, ValueTables,
};
use mantra_exec::split::Lap;

use crate::device::{failed, Device, DeviceError};

/// [`ValueStep`], as `value_drive.h` declares it.
#[derive(Debug, Clone, Copy)]
#[repr(transparent)]
struct Step(#[allow(dead_code)] ValueStep);

// SAFETY: a `repr(C)` struct of numbers.
unsafe impl DeviceRepr for Step {}

/// The steps of one launch at most: a device that also draws the display stops a kernel that
/// holds it for seconds.
const STEPS_PER_LAUNCH: usize = 1 << 28;

/// The tables a device holds: whose they are, whether those are still in use, and the records.
type Held = (u64, Weak<ValueTables>, Arc<CudaSlice<Step>>);

/// The engine's whole items on a [`Device`]. A problem's kernel is compiled once and kept under
/// its own text; a population's records are uploaded once and kept while their tables are.
pub struct DeviceValues {
    device: Arc<Device>,
    kernels: Mutex<HashMap<String, CudaFunction>>,
    /// The kernel of the problem last asked for, by its identity: its text is not written again.
    last: Mutex<Option<(u64, CudaFunction)>>,
    tables: Mutex<Vec<Held>>,
}

impl DeviceValues {
    pub fn new(device: Arc<Device>) -> Self {
        Self {
            device,
            kernels: Mutex::default(),
            last: Mutex::default(),
            tables: Mutex::default(),
        }
    }

    fn kernel(&self, problem: &ValueProblem) -> Result<CudaFunction, DeviceError> {
        let mut source = crate::value::source(problem).map_err(DeviceError::Refused)?;
        source.push_str(&format!(
            "extern \"C\" __global__ void run(const Step *steps, const int *ranges, \
             const double *inputs, const int *lanes, const double *effects, \
             const int *firsts, double *values, int *ends, int first, int count) {{\n\
             int at = blockIdx.x * blockDim.x + threadIdx.x;\n\
             if (at >= count) return;\n\
             at += first;\n\
             int lane = lanes[at];\n\
             ends[at] = value_item(steps, ranges[2 * lane], ranges[2 * lane + 1], \
             inputs + (long long)lane * {}, effects + (long long)at * {}, \
             values + firsts[at]);\n}}\n",
            problem.lane_width(),
            problem.item_width(),
        ));
        let mut kernels = self.kernels.lock().expect("the kernels");
        if let Some(kernel) = kernels.get(&source) {
            return Ok(kernel.clone());
        }
        let kernel = self.device.load(source.clone())?;
        kernels.insert(source, kernel.clone());
        Ok(kernel)
    }

    /// The device's copy of `tables`; copies whose tables are gone are let go.
    fn records(&self, tables: &Arc<ValueTables>) -> Result<Arc<CudaSlice<Step>>, DeviceError> {
        let mut held = self.tables.lock().expect("the tables");
        held.retain(|(_, owner, _)| owner.strong_count() > 0);
        if let Some((.., records)) = held.iter().find(|(id, ..)| *id == tables.identity()) {
            return Ok(Arc::clone(records));
        }
        let steps: Vec<Step> = tables.steps.iter().copied().map(Step).collect();
        let records = Arc::new(self.device.up(&steps)?);
        held.push((
            tables.identity(),
            Arc::downgrade(tables),
            Arc::clone(&records),
        ));
        Ok(records)
    }

    fn run(
        &self,
        problem: &ValueProblem,
        tables: &Arc<ValueTables>,
        items: &ValueItems<'_>,
    ) -> Result<ValueAnswer, DeviceError> {
        let count = items.lane.len();
        // The kernel's places are 32-bit.
        for entries in [
            count,
            tables.steps.len(),
            2 * items.ranges.len(),
            items.numbers,
        ] {
            if i32::try_from(entries).is_err() {
                return Err(DeviceError::Failed(format!(
                    "{entries} entries in one batch"
                )));
            }
        }
        if count == 0 {
            return Ok(ValueAnswer {
                ends: Vec::new(),
                numbers: Vec::new(),
            });
        }
        let device = &self.device;
        device.bind()?;
        let mut split = Lap::start();
        let known = self.last.lock().expect("the last kernel").clone();
        let kernel = match known.filter(|(identity, _)| *identity == problem.identity) {
            Some((_, kernel)) => kernel,
            None => {
                let kernel = self.kernel(problem)?;
                *self.last.lock().expect("the last kernel") =
                    Some((problem.identity, kernel.clone()));
                kernel
            }
        };
        split.end("values: source and kernel");
        let steps = self.records(tables)?;
        device.lap(&mut split, "values: records up")?;
        let ranges: Vec<i32> = items
            .ranges
            .iter()
            .flat_map(|&(first, last)| [first as i32, last as i32])
            .collect();
        let lanes: Vec<i32> = items.lane.iter().map(|&lane| lane as i32).collect();
        let firsts: Vec<i32> = items.first.iter().map(|&first| first as i32).collect();
        let firsts = device.up(&firsts)?;
        let (ranges, lanes) = (device.up(&ranges)?, device.up(&lanes)?);
        let (inputs, effects) = (device.up(items.inputs)?, device.up(items.per_item)?);
        let mut values = device.zeros::<f64>(items.numbers.max(1))?;
        let mut ends = device.zeros::<i32>(count)?;
        let length = |item: usize| {
            let (first, last) = items.ranges[items.lane[item] as usize];
            (last - first) as usize
        };
        device.lap(&mut split, "values: inputs up")?;
        let mut first = 0;
        while first < count {
            let mut end = first;
            let mut steps_in = 0;
            while end < count && (end == first || steps_in + length(end) <= STEPS_PER_LAUNCH) {
                steps_in += length(end);
                end += 1;
            }
            let (from, points) = (first as i32, (end - first) as i32);
            let mut launch = device.stream.launch_builder(&kernel);
            launch
                .arg(&*steps)
                .arg(&ranges)
                .arg(&inputs)
                .arg(&lanes)
                .arg(&effects)
                .arg(&firsts)
                .arg(&mut values)
                .arg(&mut ends)
                .arg(&from)
                .arg(&points);
            // SAFETY: the kernel's parameters are these; an item reads its lane's entries, which
            // the engine laid out, and writes its own end and its own numbers.
            unsafe { launch.launch(device.over(end - first)) }
                .map_err(|error| failed("launching")(&error))?;
            first = end;
            split.count("values: launches", 1);
        }
        device.lap(&mut split, "values: kernel")?;
        let (values, ends) = (device.down(&values)?, device.down(&ends)?);
        split.end("values: copy down");
        let mut numbers = values;
        numbers.truncate(items.numbers);
        let ends = ends
            .into_iter()
            .map(|end| match end {
                0 => ValueEnd::Value,
                1 => ValueEnd::NoArm,
                3 => ValueEnd::NoStep,
                _ => ValueEnd::Unfinished,
            })
            .collect();
        Ok(ValueAnswer { ends, numbers })
    }
}

impl ValueBatchBackend for DeviceValues {
    fn name(&self) -> String {
        format!("cuda ({})", self.device.name())
    }

    fn evaluate(
        &self,
        problem: &ValueProblem,
        tables: &Arc<ValueTables>,
        items: &ValueItems<'_>,
    ) -> Result<ValueAnswer, String> {
        self.run(problem, tables, items)
            .map_err(|error| error.to_string())
    }
}
