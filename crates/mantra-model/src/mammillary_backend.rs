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

use crate::{CompiledComponent, CompiledGenericOdeBackend, SemanticId};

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

/// The algorithm a compiled component's state is propagated by, where its kind has more than one
/// (issues #92, #139): what `inspect-model` and a [`CompilationNotice`] report.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionBackend {
    /// `mammillary_linear`'s eigenvalues by radicals and Sylvester projectors.
    AnalyticalSpectral,
    /// The Padé scaling-and-squaring exponential of the augmented generator.
    MatrixExponential,
    /// A numerical, error-controlled integrator (`generic_ode`).
    Integrator,
}

impl ExecutionBackend {
    pub fn name(self) -> &'static str {
        match self {
            Self::AnalyticalSpectral => "analytical_spectral",
            Self::MatrixExponential => "matrix_exponential",
            Self::Integrator => "integrator",
        }
    }
}

impl From<CompiledMammillaryBackend> for ExecutionBackend {
    fn from(backend: CompiledMammillaryBackend) -> Self {
        match backend {
            CompiledMammillaryBackend::AnalyticalSpectral => Self::AnalyticalSpectral,
            CompiledMammillaryBackend::MatrixExponential => Self::MatrixExponential,
        }
    }
}

impl From<CompiledGenericOdeBackend> for ExecutionBackend {
    fn from(backend: CompiledGenericOdeBackend) -> Self {
        match backend {
            CompiledGenericOdeBackend::Integrator => Self::Integrator,
            CompiledGenericOdeBackend::MatrixExponential => Self::MatrixExponential,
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
    /// A `generic_ode` component compilation proved affine in its state executes on the
    /// matrix-exponential backend instead of the integrator (issue #139).
    ProvedAffineMatrixExponentialBackend,
    /// A `generic_ode` component compilation proved affine in its state is still integrated, for
    /// the reason the notice gives (issue #139).
    ProvedAffineKeptOnIntegrator,
    /// A closed-form component in a model that declares model-triggered events executes as the
    /// `generic_ode` it solves, on the integrator (issue #326).
    LoweredForModelEvents,
    /// A closed-form component an endpoint observes through a declared output port executes as
    /// the `generic_ode` it solves (issue #197).
    LoweredForOutputs,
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
    pub resolved_backend: ExecutionBackend,
    /// The number of reversible peripherals of a `mammillary_linear` component.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peripheral_count: Option<usize>,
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
    if let CompiledComponent::GenericOde(ode) = kernel {
        if let (Some(kind), true) = (&ode.lowered_from, ode.lowered_for_outputs) {
            let resolved_backend = match ode.backend {
                CompiledGenericOdeBackend::MatrixExponential => ExecutionBackend::MatrixExponential,
                CompiledGenericOdeBackend::Integrator => ExecutionBackend::Integrator,
            };
            return vec![CompilationNotice {
                code: CompilationNoticeCode::LoweredForOutputs,
                component_id: ode.id.clone(),
                authored_kind: kind.clone(),
                resolved_backend,
                peripheral_count: None,
                reason: format!(
                    "an endpoint observes a declared output port, an expression of the \
component's states that the generic_ode loops evaluate at a record: the component is written as \
the generic_ode it solves (composition's lowering, held to the closed form as its oracle) and \
propagated {}; its state names, routes and read-out are unchanged (issue #197)",
                    match ode.backend {
                        CompiledGenericOdeBackend::MatrixExponential => {
                            "exactly by the matrix exponential of its generator"
                        }
                        CompiledGenericOdeBackend::Integrator => "by the integrator",
                    }
                ),
            }];
        }
        if let Some(kind) = &ode.lowered_from {
            return vec![CompilationNotice {
                code: CompilationNoticeCode::LoweredForModelEvents,
                component_id: ode.id.clone(),
                authored_kind: kind.clone(),
                resolved_backend: ExecutionBackend::Integrator,
                peripheral_count: None,
                reason: format!(
                    "the model declares model-triggered events that its closed form does not run \
({}): the component is written as the generic_ode it solves (composition's lowering, held to the \
closed form as its oracle) and integrated; its state names, routes and read-out are unchanged \
(issues #326, #332)",
                    ode.lowered_because
                        .as_deref()
                        .unwrap_or("no reason recorded"),
                ),
            }];
        }
    }
    match kernel {
        CompiledComponent::MammillaryLinear(mammillary)
            if mammillary.backend == CompiledMammillaryBackend::MatrixExponential =>
        {
            let peripherals = mammillary.peripherals.len();
            vec![CompilationNotice {
                code: CompilationNoticeCode::InferredMatrixExponentialBackend,
                component_id: mammillary.id.clone(),
                authored_kind: "mammillary_linear".into(),
                resolved_backend: mammillary.backend.into(),
                peripheral_count: Some(peripherals),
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
        CompiledComponent::GenericOde(ode)
            if ode.backend == CompiledGenericOdeBackend::MatrixExponential =>
        {
            let form = ode.affine_state.form();
            vec![CompilationNotice {
                code: CompilationNoticeCode::ProvedAffineMatrixExponentialBackend,
                component_id: ode.id.clone(),
                authored_kind: "generic_ode".into(),
                resolved_backend: ExecutionBackend::MatrixExponential,
                peripheral_count: None,
                reason: format!(
                    "its derivatives are affine in its {} compartments (y' = A y + b, with {} \
nonzero rates and {} constant terms, constant between events), so the same system is propagated \
exactly by the matrix exponential of its generator instead of the integrator; the model, its \
dosing and its read-out are unchanged, and `--generic-ode-backend integrator` integrates it",
                    ode.compartments.len(),
                    form.map_or(0, |form| form.nonzero_rates()),
                    form.map_or(0, |form| form.constant_terms()),
                ),
            }]
        }
        CompiledComponent::GenericOde(ode) => match &ode.kept_on_integrator {
            Some(reason) => vec![CompilationNotice {
                code: CompilationNoticeCode::ProvedAffineKeptOnIntegrator,
                component_id: ode.id.clone(),
                authored_kind: "generic_ode".into(),
                resolved_backend: ExecutionBackend::Integrator,
                peripheral_count: None,
                reason: format!(
                    "its derivatives are affine in its state, which the matrix exponential would \
propagate exactly, but {reason}"
                ),
            }],
            None => Vec::new(),
        },
        _ => Vec::new(),
    }
}
