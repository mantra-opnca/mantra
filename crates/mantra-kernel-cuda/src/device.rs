//! One recorded program over many points on a CUDA device.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use mantra_model::lanes::recorded::ScalarProgram;

use crate::emit::{function_source, EmitRefusal, MATH};

/// Why the device did not run something. No result is read after one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeviceError {
    /// No CUDA runtime or no device on this machine.
    Unavailable(String),
    /// The program has no device form.
    Refused(EmitRefusal),
    /// The device's compiler or driver failed.
    Failed(String),
}

impl std::fmt::Display for DeviceError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unavailable(why) => write!(formatter, "no CUDA device: {why}"),
            Self::Refused(why) => write!(formatter, "{why}"),
            Self::Failed(why) => write!(formatter, "the CUDA device failed: {why}"),
        }
    }
}

fn failed(what: &str) -> impl Fn(&dyn std::fmt::Debug) -> DeviceError + '_ {
    move |error| DeviceError::Failed(format!("{what}: {error:?}"))
}

/// A device and the stream its work runs on.
pub struct Device {
    context: Arc<CudaContext>,
    stream: Arc<CudaStream>,
}

/// A program compiled for a [`Device`].
pub struct DeviceProgram {
    function: CudaFunction,
    inputs: usize,
    outputs: usize,
}

/// A run over `points`: outputs stored output by output (`outputs[o * points + p]`), and whether
/// every guard held at each point. Outputs of a point whose guards did not hold are unspecified.
pub struct DeviceRun {
    pub outputs: Vec<f64>,
    pub held: Vec<i32>,
}

impl Device {
    /// The machine's first device. Loading the runtime is part of this call: a machine without
    /// one gets [`DeviceError::Unavailable`].
    pub fn open() -> Result<Self, DeviceError> {
        // The loader panics where the library is absent; that is an answer here, not a defect.
        // SAFETY: asks the dynamic loader for the driver and NVRTC libraries and nothing else.
        if !unsafe { cudarc::driver::sys::is_culib_present() } {
            return Err(DeviceError::Unavailable(
                "the driver library is not installed".into(),
            ));
        }
        // SAFETY: as above.
        if !unsafe { cudarc::nvrtc::sys::is_culib_present() } {
            return Err(DeviceError::Unavailable(
                "the NVRTC library is not installed".into(),
            ));
        }
        let context =
            CudaContext::new(0).map_err(|error| DeviceError::Unavailable(format!("{error:?}")))?;
        let stream = context.default_stream();
        Ok(Self { context, stream })
    }

    pub fn name(&self) -> String {
        self.context.name().unwrap_or_else(|_| "unnamed".into())
    }

    pub fn compile(&self, program: &ScalarProgram) -> Result<DeviceProgram, DeviceError> {
        let body = function_source("program", program).map_err(DeviceError::Refused)?;
        let source = format!(
            "{MATH}\n{body}\nextern \"C\" __global__ void run(const double *in, double *out, int *held, int points) {{\n\
             int p = blockIdx.x * blockDim.x + threadIdx.x;\n\
             if (p < points) held[p] = program(in + p, points, out + p, points);\n}}\n"
        );
        let ptx = compile_ptx_with_opts(
            source,
            CompileOptions {
                // A fused multiply-add rounds once where the engine rounds twice.
                fmad: Some(false),
                ..Default::default()
            },
        )
        .map_err(|error| failed("compiling")(&error))?;
        let module = self
            .context
            .load_module(ptx)
            .map_err(|error| failed("loading")(&error))?;
        Ok(DeviceProgram {
            function: module
                .load_function("run")
                .map_err(|error| failed("loading")(&error))?,
            inputs: program.inputs,
            outputs: program.outputs.len(),
        })
    }

    /// Runs `program` at `points` points; input `i` of point `p` is `inputs[i * points + p]`.
    pub fn run(
        &self,
        program: &DeviceProgram,
        inputs: &[f64],
        points: usize,
    ) -> Result<DeviceRun, DeviceError> {
        assert_eq!(
            inputs.len(),
            program.inputs * points,
            "the program's inputs"
        );
        let count = i32::try_from(points)
            .map_err(|_| DeviceError::Failed(format!("{points} points in one run")))?;
        if points == 0 {
            return Ok(DeviceRun {
                outputs: Vec::new(),
                held: Vec::new(),
            });
        }
        let stream = &self.stream;
        // A buffer of no numbers is not a buffer: one unused number stands in.
        let up = stream
            .clone_htod(if inputs.is_empty() {
                &[0.0][..]
            } else {
                inputs
            })
            .map_err(|error| failed("copying inputs")(&error))?;
        let mut out = stream
            .alloc_zeros::<f64>((program.outputs * points).max(1))
            .map_err(|error| failed("allocating")(&error))?;
        let mut held = stream
            .alloc_zeros::<i32>(points)
            .map_err(|error| failed("allocating")(&error))?;
        let mut launch = stream.launch_builder(&program.function);
        launch.arg(&up).arg(&mut out).arg(&mut held).arg(&count);
        // SAFETY: the kernel's four parameters are these, and it writes only below `points`
        // times each array's width, which is what was allocated.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (points.div_ceil(128) as u32, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|error| failed("launching")(&error))?;
        let mut outputs = stream
            .clone_dtoh(&out)
            .map_err(|error| failed("copying outputs")(&error))?;
        outputs.truncate(program.outputs * points);
        Ok(DeviceRun {
            outputs,
            held: stream
                .clone_dtoh(&held)
                .map_err(|error| failed("copying outputs")(&error))?,
        })
    }
}
