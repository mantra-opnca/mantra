//! `mantra_exec::backend::BatchBackend` on a CUDA device (issue #88): the three operations the
//! boundary carries today, reduced as the fixed pairwise tree on the device.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use mantra_exec::backend::{
    BackendProvenance, BatchBackend, BatchOperation, BatchOutcome, BatchRequest, Capabilities,
    ItemFailure, ItemStatus, OperationKind, Precision, Repeatability,
};
use mantra_types::{MantraError, ReductionOrder, Result};

const OPS: &str = include_str!("ops.cu");
/// What the device is held to against the host: its `exp` is not the host's.
pub const TOLERANCE: f64 = 1e-12;

pub struct CudaBackend {
    name: String,
    stream: Arc<CudaStream>,
    item_status: CudaFunction,
    gather_column: CudaFunction,
    gather_gram: CudaFunction,
    tree_level: CudaFunction,
    tree_level_max: CudaFunction,
    gather_scalar: CudaFunction,
    shifted_exp: CudaFunction,
    normalize: CudaFunction,
}

fn grid(elements: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (elements.div_ceil(256).max(1) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

fn failed(what: &str, error: impl std::fmt::Debug) -> MantraError {
    MantraError::Numerical(format!("cuda backend: {what}: {error:?}"))
}

impl CudaBackend {
    pub fn new(context: &Arc<CudaContext>) -> Self {
        let ptx = compile_ptx_with_opts(
            OPS,
            CompileOptions {
                fmad: Some(false),
                ..Default::default()
            },
        )
        .unwrap();
        let module = context.load_module(ptx).unwrap();
        let load = |name: &str| module.load_function(name).unwrap();
        Self {
            name: context.name().unwrap(),
            stream: context.default_stream(),
            item_status: load("item_status"),
            gather_column: load("gather_column"),
            gather_gram: load("gather_gram"),
            tree_level: load("tree_level"),
            tree_level_max: load("tree_level_max"),
            gather_scalar: load("gather_scalar"),
            shifted_exp: load("shifted_exp"),
            normalize: load("normalize"),
        }
    }

    /// The tree sum of `m` leaves of `width` entries, on the device.
    fn tree(&self, mut level: CudaSlice<f64>, mut m: usize, width: usize, maximum: bool) -> Result<Vec<f64>> {
        while m > 1 {
            let half = m.div_ceil(2);
            let mut next = self.stream.alloc_zeros::<f64>(half * width).map_err(|e| failed("alloc", e))?;
            let count = m as i32;
            let wide = width as i32;
            let mut launch = self.stream.launch_builder(if maximum { &self.tree_level_max } else { &self.tree_level });
            launch.arg(&level);
            launch.arg(&mut next);
            launch.arg(&count);
            if !maximum {
                launch.arg(&wide);
            }
            unsafe { launch.launch(grid(half * width)) }.map_err(|e| failed("tree level", e))?;
            level = next;
            m = half;
        }
        let host = self.stream.clone_dtoh(&level).map_err(|e| failed("download", e))?;
        Ok(host[..width].to_vec())
    }
}

impl BatchBackend for CudaBackend {
    fn capabilities(&self) -> Capabilities {
        Capabilities {
            backend: "cuda (cudarc 0.19.10, NVRTC, fmad=false)".into(),
            device: self.name.clone(),
            runtime: "CUDA 11.7".into(),
            operations: vec![
                OperationKind::ColumnSum,
                OperationKind::WeightedGram,
                OperationKind::ImportanceWeights,
            ],
            // A left fold is sequential: the host's to run, by a declared fallback.
            reductions: vec![ReductionOrder::PairwiseTree],
            precisions: vec![Precision::F64],
            max_items: i32::MAX as usize / 64,
            max_width: 64,
            repeatability: Repeatability::Tolerance { relative: TOLERANCE },
        }
    }

    fn run(&self, request: &BatchRequest<'_>) -> Result<BatchOutcome> {
        let items = request.items()?;
        let stream = &self.stream;
        let up = |what: &str, host: &[f64]| stream.clone_htod(host).map_err(|e| failed(what, e));
        let width = request.operation.width();
        let (values, weights) = match request.operation {
            BatchOperation::ColumnSum { values, .. } => (values, None),
            BatchOperation::WeightedGram { values, weights, .. } => (values, weights),
            BatchOperation::ImportanceWeights { log_weights } => (log_weights, None),
        };
        let provenance = BackendProvenance {
            backend: "cuda (cudarc 0.19.10, NVRTC, fmad=false)".into(),
            device: self.name.clone(),
            runtime: "CUDA 11.7".into(),
            precision: request.precision,
            reduction: request.reduction,
            repeatability: Repeatability::Tolerance { relative: TOLERANCE },
            fallback: None,
        };
        let out_width = match request.operation {
            BatchOperation::ColumnSum { .. } => width,
            BatchOperation::WeightedGram { .. } => width * width,
            BatchOperation::ImportanceWeights { .. } => items,
        };
        let importance = matches!(request.operation, BatchOperation::ImportanceWeights { .. });
        if items == 0 {
            return Ok(BatchOutcome {
                values: vec![0.0; out_width],
                effective_sample_size: importance.then_some(0.0),
                status: Vec::new(),
                provenance,
            });
        }
        let device_values = up("values", values)?;
        let one = [0.0f64];
        let device_weights = up("weights", weights.unwrap_or(&one))?;
        let offered: Vec<i32> = request.offered.map_or(vec![1], |flags| flags.iter().map(|f| *f as i32).collect());
        let device_offered = stream.clone_htod(&offered).map_err(|e| failed("offered", e))?;
        let mut device_status = stream.alloc_zeros::<i32>(items).map_err(|e| failed("alloc", e))?;
        let (has_weights, has_offered, wide, count) =
            (weights.is_some() as i32, request.offered.is_some() as i32, width as i32, items as i32);
        let mut launch = stream.launch_builder(&self.item_status);
        launch.arg(&device_values);
        launch.arg(&device_weights);
        launch.arg(&device_offered);
        launch.arg(&has_weights);
        launch.arg(&has_offered);
        launch.arg(&wide);
        launch.arg(&count);
        launch.arg(&mut device_status);
        unsafe { launch.launch(grid(items)) }.map_err(|e| failed("status", e))?;
        let codes = stream.clone_dtoh(&device_status).map_err(|e| failed("download", e))?;
        let status: Vec<ItemStatus> = codes
            .iter()
            .map(|code| match code {
                0 => ItemStatus::Accepted,
                1 => ItemStatus::Rejected(ItemFailure::NotOffered),
                _ => ItemStatus::Rejected(ItemFailure::Nonfinite),
            })
            .collect();
        // The accepted items in order: the tree is over them and nothing else.
        let index: Vec<i32> = (0..items as i32).filter(|i| codes[*i as usize] == 0).collect();
        let m = index.len();
        if m == 0 {
            return Ok(BatchOutcome {
                values: vec![0.0; out_width],
                effective_sample_size: importance.then_some(0.0),
                status,
                provenance,
            });
        }
        let device_index = stream.clone_htod(&index).map_err(|e| failed("index", e))?;
        let accepted = m as i32;
        let mut effective_sample_size = None;
        let values = match request.operation {
            BatchOperation::ColumnSum { .. } => {
                let mut leaves = stream.alloc_zeros::<f64>(m * width).map_err(|e| failed("alloc", e))?;
                let mut launch = stream.launch_builder(&self.gather_column);
                launch.arg(&device_values);
                launch.arg(&device_index);
                launch.arg(&wide);
                launch.arg(&accepted);
                launch.arg(&mut leaves);
                unsafe { launch.launch(grid(m * width)) }.map_err(|e| failed("gather", e))?;
                self.tree(leaves, m, width, false)?
            }
            BatchOperation::WeightedGram { .. } => {
                let square = width * width;
                let mut leaves = stream.alloc_zeros::<f64>(m * square).map_err(|e| failed("alloc", e))?;
                let mut launch = stream.launch_builder(&self.gather_gram);
                launch.arg(&device_values);
                launch.arg(&device_weights);
                launch.arg(&device_index);
                launch.arg(&has_weights);
                launch.arg(&wide);
                launch.arg(&accepted);
                launch.arg(&mut leaves);
                unsafe { launch.launch(grid(m * square)) }.map_err(|e| failed("gather", e))?;
                self.tree(leaves, m, square, false)?
            }
            BatchOperation::ImportanceWeights { .. } => {
                let mut gathered = stream.alloc_zeros::<f64>(m).map_err(|e| failed("alloc", e))?;
                let mut launch = stream.launch_builder(&self.gather_scalar);
                launch.arg(&device_values);
                launch.arg(&device_index);
                launch.arg(&accepted);
                launch.arg(&mut gathered);
                unsafe { launch.launch(grid(m)) }.map_err(|e| failed("gather", e))?;
                let maximum = self.tree(gathered.clone(), m, 1, true)?[0];
                let mut shifted = stream.alloc_zeros::<f64>(m).map_err(|e| failed("alloc", e))?;
                let mut launch = stream.launch_builder(&self.shifted_exp);
                launch.arg(&gathered);
                launch.arg(&maximum);
                launch.arg(&accepted);
                launch.arg(&mut shifted);
                unsafe { launch.launch(grid(m)) }.map_err(|e| failed("exp", e))?;
                let total = self.tree(shifted.clone(), m, 1, false)?[0];
                let mut squares = stream.alloc_zeros::<f64>(m).map_err(|e| failed("alloc", e))?;
                let mut normalized = stream.alloc_zeros::<f64>(items).map_err(|e| failed("alloc", e))?;
                let mut launch = stream.launch_builder(&self.normalize);
                launch.arg(&shifted);
                launch.arg(&device_index);
                launch.arg(&total);
                launch.arg(&accepted);
                launch.arg(&mut squares);
                launch.arg(&mut normalized);
                unsafe { launch.launch(grid(m)) }.map_err(|e| failed("normalize", e))?;
                let sum = self.tree(squares, m, 1, false)?[0];
                effective_sample_size = Some(if sum > 0.0 { 1.0 / sum } else { 0.0 });
                stream.clone_dtoh(&normalized).map_err(|e| failed("download", e))?
            }
        };
        Ok(BatchOutcome {
            values,
            effective_sample_size,
            status,
            provenance,
        })
    }
}
