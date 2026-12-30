//! Prototype (issue #480): [`crate::effects`]' batches on a [`Device`].

use std::collections::HashMap;
use std::sync::Mutex;

use cudarc::driver::{CudaFunction, CudaSlice, LaunchConfig, PushKernelArg};
use mantra_engine::contracted_adjoint::batch::effects::{
    EffectsBackend, EffectsLanes, EffectsScore, EffectsSwept,
};
use mantra_engine::contracted_adjoint::batch::SweepProblem;

use crate::device::{failed, Device};
use crate::effects::{source, sweep, Batch, Launcher, Phases, CALL, PARAMETERS};
use crate::gradient_lanes::{Back, Packed, SweepState};
use crate::ode_lanes::{LaneState, Op};

/// What a run of the prototype declares.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    pub keep_stages: bool,
    /// The step attempts of a launch forward, and the steps of one back.
    pub forward: i32,
    pub back: i32,
    /// The numbers held on the card at most.
    pub numbers: usize,
    /// The steps a lane has room for at first.
    pub capacity: usize,
}

impl Default for Settings {
    /// What the passes were timed with on a card (`docs/accelerator-followup/laplace-fits.md`).
    fn default() -> Self {
        Self {
            keep_stages: false,
            forward: 64,
            back: 32,
            numbers: 4 << 27,
            capacity: 1024,
        }
    }
}

pub struct DeviceEffects {
    device: Device,
    settings: Settings,
    held: Mutex<Held>,
}

struct Held {
    kernels: HashMap<String, CudaFunction>,
    /// The pool of the last batch, which the next takes where it fits.
    pool: Option<CudaSlice<f64>>,
    capacity: usize,
    phases: Phases,
}

impl DeviceEffects {
    pub fn new(device: Device, settings: Settings) -> Self {
        let capacity = settings.capacity;
        Self {
            device,
            settings,
            held: Mutex::new(Held {
                kernels: HashMap::new(),
                pool: None,
                capacity,
                phases: Phases::default(),
            }),
        }
    }

    pub fn name(&self) -> String {
        self.device.name()
    }

    /// The phases since the last call.
    pub fn phases(&self) -> Phases {
        std::mem::take(&mut self.held.lock().expect("the prototype").phases)
    }
}

struct Arrays {
    ops: CudaSlice<Op>,
    backs: CudaSlice<Back>,
    ranges: CudaSlice<i32>,
    times: CudaSlice<f64>,
    reads: CudaSlice<i32>,
    schedule: CudaSlice<i32>,
    steps: CudaSlice<i32>,
    parts: CudaSlice<i32>,
    lanes: i32,
    capacity: i32,
}

struct OnDevice<'a> {
    device: &'a Device,
    settings: Settings,
    kernel: CudaFunction,
    pool: &'a mut Option<CudaSlice<f64>>,
    arrays: Option<Arrays>,
}

impl OnDevice<'_> {
    fn wait(&self) -> Result<(), String> {
        let waited = self.device.stream.synchronize();
        waited.map_err(|error| failed("waiting")(&error).to_string())
    }
}

impl Launcher for OnDevice<'_> {
    fn load(&mut self, batch: &Batch) -> Result<(), String> {
        let (device, packed) = (self.device, &batch.packed);
        let numbers = batch.width() * packed.lanes;
        if self.pool.as_ref().is_none_or(|pool| pool.len() < numbers) {
            *self.pool = None;
            // SAFETY: a lane reads no number of the pool that was not written before.
            let pool = unsafe { device.stream.alloc::<f64>(numbers) };
            *self.pool = Some(pool.map_err(|error| failed("allocating")(&error).to_string())?);
        }
        let up = || {
            Ok(Arrays {
                ops: device.up(&packed.ops)?,
                backs: device.up(&packed.backs)?,
                ranges: device.up(&packed.ranges)?,
                times: device.up(&packed.times)?,
                reads: device.up(&packed.reads)?,
                schedule: device.up(&packed.schedule)?,
                steps: device.zeros(batch.steps * packed.lanes)?,
                parts: device.up(&batch.parts())?,
                lanes: packed.lanes as i32,
                capacity: batch.capacity as i32,
            })
        };
        let arrays = up().map_err(|error: crate::device::DeviceError| error.to_string())?;
        self.arrays = Some(arrays);
        self.wait()
    }

    fn write(&mut self, from: usize, numbers: &[f64]) -> Result<(), String> {
        let pool = self.pool.as_mut().expect("a loaded batch");
        {
            let mut into = pool.slice_mut(from..from + numbers.len());
            let copied = self.device.stream.memcpy_htod(numbers, &mut into);
            copied.map_err(|error| failed("copying inputs")(&error).to_string())?;
        }
        self.wait()
    }

    fn read(&mut self, range: std::ops::Range<usize>) -> Result<Vec<f64>, String> {
        let pool = self.pool.as_ref().expect("a loaded batch");
        let copied = self.device.stream.clone_dtoh(&pool.slice(range));
        copied.map_err(|error| failed("copying outputs")(&error).to_string())
    }

    fn run(&mut self, packed: &mut Packed, back: bool) -> Result<usize, String> {
        let device = self.device;
        let arrays = self.arrays.as_mut().expect("a loaded batch");
        let pool = self.pool.as_mut().expect("a loaded batch");
        let text = |error: crate::device::DeviceError| error.to_string();
        let mut states = device.up(&packed.states).map_err(text)?;
        let mut sweeps: CudaSlice<SweepState> = device.up(&packed.sweeps).map_err(text)?;
        let running = |states: &[LaneState], lane: &i32| states[*lane as usize].is_running();
        let mut active: Vec<i32> = (0..arrays.lanes)
            .filter(|lane| running(&packed.states, lane))
            .collect();
        let attempts = [self.settings.forward, self.settings.back][usize::from(back)];
        let (back, mut launches) = (i32::from(back), 0);
        while !active.is_empty() {
            let list = device.up(&active).map_err(text)?;
            let count = active.len() as i32;
            let mut launch = device.stream.launch_builder(&self.kernel);
            launch
                .arg(&arrays.ops)
                .arg(&arrays.backs)
                .arg(&arrays.ranges)
                .arg(&arrays.times)
                .arg(&arrays.reads)
                .arg(&arrays.schedule)
                .arg(&mut states)
                .arg(&mut sweeps)
                .arg(&mut arrays.steps)
                .arg(&mut *pool)
                .arg(&arrays.parts)
                .arg(&list)
                .arg(&count)
                .arg(&arrays.lanes)
                .arg(&arrays.capacity)
                .arg(&back)
                .arg(&attempts);
            // SAFETY: the kernel's parameters are these, and a lane writes only its own row of a
            // pool that holds the lanes' rows.
            unsafe {
                launch.launch(LaunchConfig {
                    grid_dim: (active.len().div_ceil(64) as u32, 1, 1),
                    block_dim: (64, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(|error| failed("launching")(&error).to_string())?;
            packed.states = device.down(&states).map_err(text)?;
            active.retain(|lane| running(&packed.states, lane));
            launches += 1;
        }
        packed.sweeps = device.down(&sweeps).map_err(text)?;
        Ok(launches)
    }
}

impl EffectsBackend for DeviceEffects {
    fn sweep(
        &self,
        problem: &SweepProblem,
        lanes: &EffectsLanes,
        score: &EffectsScore<'_>,
    ) -> Result<Vec<Result<EffectsSwept, String>>, String> {
        self.device.bind().map_err(|error| error.to_string())?;
        let keep = self.settings.keep_stages;
        let (mut text, room) =
            source(problem, lanes.effects, keep).map_err(|why| why.to_string())?;
        text.push_str(&format!(
            "extern \"C\" __global__ void run({PARAMETERS}) {{\n\
             int at = blockIdx.x * blockDim.x + threadIdx.x;\nif (at < count) {CALL};\n}}\n"
        ));
        let mut held = self.held.lock().expect("the prototype");
        let held = &mut *held;
        if !held.kernels.contains_key(&text) {
            let kernel = self.device.load(text.clone());
            let kernel = kernel.map_err(|error| error.to_string())?;
            held.kernels.insert(text.clone(), kernel);
        }
        let mut launcher = OnDevice {
            device: &self.device,
            settings: self.settings,
            kernel: held.kernels[&text].clone(),
            pool: &mut held.pool,
            arrays: None,
        };
        sweep(
            &mut launcher,
            problem,
            room,
            lanes,
            score,
            &mut held.capacity,
            keep,
            self.settings.numbers,
            &mut held.phases,
        )
    }
}
