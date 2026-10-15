//! The execution backend a `mammillary_linear` component is compiled to (issue #92).
//!
//! The authored component is always `mammillary_linear`; what is resolved here is how its
//! disposition is propagated. Up to [`ANALYTICAL_PERIPHERAL_LIMIT`] reversible peripherals, the
//! analytical spectral kernel solves the central-plus-peripheral rate matrix's characteristic
//! polynomial for its roots. Its degree is `1 + peripherals`, and above degree four no general
//! solution in radicals exists (Abel-Ruffini), so from four peripherals the same finite linear
//! system is propagated by the matrix exponential of its rate matrix instead. The choice is made
//! from the compiled structure alone — never by catching a numerical failure — and it changes the
//! algorithm, not the model: the clearance/volume parameterization, the dosing and its route
//! table, the compartment names, the event handling and the `central / V` read-out are the
//! component's own on either backend. Depots are one-directional inputs and never count.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{CompiledComponent, SemanticId};

/// The largest number of reversible peripherals the analytical spectral kernel executes: the
/// characteristic polynomial of the `(1 + peripherals)`-square rate matrix is then a quartic.
pub const ANALYTICAL_PERIPHERAL_LIMIT: usize = 3;

/// How a compiled `mammillary_linear` component propagates its disposition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CompiledMammillaryBackend {
    /// Eigenvalues by radicals and Sylvester projectors (0-3 peripherals).
    AnalyticalSpectral,
    /// Padé scaling-and-squaring exponential of the rate matrix, augmented by the depots and the
    /// constant inputs (4 or more peripherals).
    MatrixExponential,
}

impl CompiledMammillaryBackend {
    /// The backend a component with `peripherals` reversible peripheral compartments compiles
    /// to.
    pub fn for_peripherals(peripherals: usize) -> Self {
        if peripherals <= ANALYTICAL_PERIPHERAL_LIMIT {
            Self::AnalyticalSpectral
        } else {
            Self::MatrixExponential
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::AnalyticalSpectral => "analytical_spectral",
            Self::MatrixExponential => "matrix_exponential",
        }
    }
}

/// The stable code of a [`CompilationNotice`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CompilationNoticeCode {
    /// A `mammillary_linear` component with more peripherals than the analytical kernel solves
    /// executes on the matrix-exponential backend.
    InferredMatrixExponentialBackend,
}

/// What compilation decided about how a model executes that is not written in the model: the
/// model is allowed to run, but by a different algorithm from the one its kind usually uses.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CompilationNotice {
    pub code: CompilationNoticeCode,
    /// The authored component's id.
    pub component_id: SemanticId,
    /// The authored component kind.
    pub authored_kind: String,
    pub resolved_backend: CompiledMammillaryBackend,
    pub peripheral_count: usize,
    pub reason: String,
}

impl CompilationNotice {
    /// The notice as one line, for a warning.
    pub fn message(&self) -> String {
        format!(
            "{} `{}` executes on the {} backend: {}",
            self.authored_kind,
            self.component_id.0,
            self.resolved_backend.name(),
            self.reason
        )
    }
}

/// The notices a compiled kernel carries, derived from its resolved backend.
pub(crate) fn notices(kernel: &CompiledComponent) -> Vec<CompilationNotice> {
    match kernel {
        CompiledComponent::MammillaryLinear(mammillary)
            if mammillary.backend == CompiledMammillaryBackend::MatrixExponential =>
        {
            let peripherals = mammillary.peripherals.len();
            vec![CompilationNotice {
                code: CompilationNoticeCode::InferredMatrixExponentialBackend,
                component_id: mammillary.id.clone(),
                authored_kind: "mammillary_linear".into(),
                resolved_backend: mammillary.backend,
                peripheral_count: peripherals,
                reason: format!(
                    "{peripherals} reversible peripheral compartments exceed the analytical \
kernel's limit of {ANALYTICAL_PERIPHERAL_LIMIT} (its characteristic polynomial would have degree \
{}, and above degree four no general solution in radicals exists), so the same linear system is \
propagated by the matrix exponential of its rate matrix; the model, its dosing and its read-out \
are unchanged",
                    peripherals + 1
                ),
            }]
        }
        _ => Vec::new(),
    }
}
