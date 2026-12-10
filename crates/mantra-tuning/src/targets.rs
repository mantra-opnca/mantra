//! The targets an axis may name in this version, each with its class and its typed values. The
//! list is closed: any other target is refused by name, with this list in the refusal.

use mantra_authoring::TransformOperation;
use mantra_fit::{LatentCoordinates, OptimizerKind};
use mantra_model::{
    EtaOptimizerMode, EtaPredictorMode, LaplaceGradientBackend, MarginalApproximation, RtrCurvature,
};
use mantra_project::tuning::AxisClass;

/// A fit setting an axis may set: a field of the fit configuration or its optimizer, written into
/// each candidate's `mantra.fit-stage-request/v1alpha1` document.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitField {
    Optimizer,
    MarginalApproximation,
    MaxIterations,
    GradientTolerance,
    ObjectiveTolerance,
    LatentCoordinates,
}

/// A runtime-policy flag an axis may set: one the policy's fingerprint reads. Thread and lane
/// counts are execution metadata and are never an axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntimeFlag {
    NumericalMode,
    EtaOptimizer,
    LaplaceGradientBackend,
    EtaPredictor,
    RtrCurvature,
    GenericOdeRtol,
    GenericOdeAtol,
}

/// What an axis changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    /// The model, by typed authoring operations.
    Model,
    Fit(FitField),
    Runtime(RuntimeFlag),
}

const FIT_FIELDS: [(&str, FitField); 6] = [
    ("optimizer", FitField::Optimizer),
    ("marginal_approximation", FitField::MarginalApproximation),
    ("max_iterations", FitField::MaxIterations),
    ("gradient_tolerance", FitField::GradientTolerance),
    ("objective_tolerance", FitField::ObjectiveTolerance),
    ("latent_coordinates", FitField::LatentCoordinates),
];

const RUNTIME_FLAGS: [(&str, RuntimeFlag); 7] = [
    ("numerical_mode", RuntimeFlag::NumericalMode),
    ("eta_optimizer", RuntimeFlag::EtaOptimizer),
    (
        "laplace_gradient_backend",
        RuntimeFlag::LaplaceGradientBackend,
    ),
    ("eta_predictor", RuntimeFlag::EtaPredictor),
    ("rtr_curvature", RuntimeFlag::RtrCurvature),
    ("generic_ode_rtol", RuntimeFlag::GenericOdeRtol),
    ("generic_ode_atol", RuntimeFlag::GenericOdeAtol),
];

/// Every target this version supports, as a request names it.
pub fn supported_targets() -> Vec<String> {
    let mut names = vec!["model".to_string()];
    names.extend(FIT_FIELDS.iter().map(|(n, _)| format!("fit.{n}")));
    names.extend(RUNTIME_FLAGS.iter().map(|(n, _)| format!("runtime.{n}")));
    names
}

impl Target {
    /// The target a request names, or the refusal naming every supported one. A setting this
    /// version does not sweep is refused, never ignored; `runtime.threads` and `runtime.lanes`
    /// are refused as execution metadata.
    pub fn parse(name: &str) -> Result<Self, String> {
        if name == "model" {
            return Ok(Self::Model);
        }
        if let Some(field) = name.strip_prefix("fit.") {
            if let Some((_, f)) = FIT_FIELDS.iter().find(|(n, _)| *n == field) {
                return Ok(Self::Fit(*f));
            }
        }
        if let Some(flag) = name.strip_prefix("runtime.") {
            if matches!(flag, "threads" | "lanes" | "num_threads") {
                return Err(format!(
                    "unsupported_target `{name}`: thread and lane counts are execution metadata, \
                     which never changes a result and is never an axis"
                ));
            }
            if let Some((_, f)) = RUNTIME_FLAGS.iter().find(|(n, _)| *n == flag) {
                return Ok(Self::Runtime(*f));
            }
        }
        Err(format!(
            "unsupported_target `{name}`: this version sweeps {}",
            supported_targets().join(", ")
        ))
    }

    pub fn name(self) -> String {
        match self {
            Self::Model => "model".into(),
            Self::Fit(field) => format!(
                "fit.{}",
                FIT_FIELDS.iter().find(|(_, f)| *f == field).unwrap().0
            ),
            Self::Runtime(flag) => format!(
                "runtime.{}",
                RUNTIME_FLAGS.iter().find(|(_, f)| *f == flag).unwrap().0
            ),
        }
    }

    /// What the target's values change. The marginal approximation is another objective; the
    /// optimizer and the latent coordinates search the same one; tolerances, iteration budgets,
    /// inner searches and solver settings set how accurately it is computed or minimized.
    pub fn class(self) -> AxisClass {
        match self {
            Self::Model | Self::Fit(FitField::MarginalApproximation) => AxisClass::Scientific,
            Self::Fit(FitField::Optimizer | FitField::LatentCoordinates) => AxisClass::Search,
            Self::Fit(_) | Self::Runtime(_) => AxisClass::NumericalAccuracy,
        }
    }
}

/// One axis value, typed by its target.
#[derive(Debug, Clone, PartialEq)]
pub enum TypedValue {
    /// The operations a model value applies; none is the base model.
    Operations(Vec<TransformOperation>),
    Optimizer(OptimizerKind),
    Approximation(MarginalApproximation),
    Count(usize),
    Positive(f64),
    Coordinates(LatentCoordinates),
    /// A runtime flag's value, as the flag takes it.
    Flag(String),
}

fn named<'a>(value: &'a serde_json::Value, what: &str) -> Result<&'a str, String> {
    value
        .as_str()
        .ok_or_else(|| format!("{what} is a name, not {value}"))
}

fn positive(value: &serde_json::Value, what: &str) -> Result<f64, String> {
    match value.as_f64() {
        Some(x) if x.is_finite() && x > 0.0 => Ok(x),
        _ => Err(format!("{what} is a finite positive number, not {value}")),
    }
}

fn one_of(value: &str, names: &[&str], what: &str) -> Result<String, String> {
    if names.contains(&value) {
        Ok(value.to_string())
    } else {
        Err(format!(
            "{what} `{value}` is not one of {}",
            names.join(", ")
        ))
    }
}

/// The shortest decimal that reads back as `x`, as a flag takes it.
fn flag_number(x: f64) -> String {
    format!("{x:?}")
}

impl TypedValue {
    /// A value of `target`: `operations` for the model, `value` otherwise, each checked against
    /// the grammar's own types and the command contract's named values.
    pub fn parse(
        target: Target,
        operations: &[TransformOperation],
        value: Option<&serde_json::Value>,
    ) -> Result<Self, String> {
        if target == Target::Model {
            if value.is_some() {
                return Err("a model value is a list of operations, not a `value`".into());
            }
            if let Some(index) = operations
                .iter()
                .position(|op| matches!(op, TransformOperation::JsonPatch { .. }))
            {
                return Err(format!(
                    "operation {index} is a json_patch: a sweep changes a model only through \
                     typed operations"
                ));
            }
            return Ok(Self::Operations(operations.to_vec()));
        }
        if !operations.is_empty() {
            return Err(format!(
                "a {} value is a `value`, not operations",
                target.name()
            ));
        }
        let value = value.ok_or_else(|| format!("a {} value needs a `value`", target.name()))?;
        let what = target.name();
        Ok(match target {
            Target::Model => unreachable!("handled above"),
            Target::Fit(FitField::Optimizer) => {
                let kind: OptimizerKind = named(value, &what)?
                    .parse()
                    .map_err(|e| format!("{what}: {e}"))?;
                if !kind.fits_marginal_objective() {
                    return Err(format!(
                        "{what} `{}` writes a stage result, which a project comparison does not \
                         read and a decision cannot select (issue #176)",
                        kind.name()
                    ));
                }
                if kind.spec().family == mantra_fit::OptimizerFamily::PopulationSearch {
                    return Err(format!(
                        "{what} `{}` is a population search, which needs a search request this \
                         version does not sweep",
                        kind.name()
                    ));
                }
                Self::Optimizer(kind)
            }
            Target::Fit(FitField::MarginalApproximation) => {
                let approximation: MarginalApproximation =
                    serde_json::from_value(value.clone()).map_err(|e| format!("{what}: {e}"))?;
                // One node is the Laplace objective itself: one value, one hash.
                Self::Approximation(match approximation {
                    MarginalApproximation::AdaptiveGaussHermiteContinuous {
                        nodes_per_dimension,
                        grid_factor,
                        anchor,
                    } => MarginalApproximation::from_spec(
                        mantra_model::AgqSpec::new(nodes_per_dimension.get(), grid_factor)
                            .anchored(anchor),
                    )
                    .map_err(|e| format!("{what}: {e}"))?,
                    other => other,
                })
            }
            Target::Fit(FitField::MaxIterations) => match value.as_u64() {
                Some(n) if n >= 1 => Self::Count(n as usize),
                _ => return Err(format!("{what} is a positive integer, not {value}")),
            },
            Target::Fit(FitField::GradientTolerance | FitField::ObjectiveTolerance) => {
                Self::Positive(positive(value, &what)?)
            }
            Target::Fit(FitField::LatentCoordinates) => Self::Coordinates(
                named(value, &what)?
                    .parse()
                    .map_err(|e: String| format!("{what}: {e}"))?,
            ),
            Target::Runtime(RuntimeFlag::NumericalMode) => {
                Self::Flag(one_of(named(value, &what)?, &["strict", "relaxed"], &what)?)
            }
            Target::Runtime(RuntimeFlag::EtaOptimizer) => Self::Flag(one_of(
                named(value, &what)?,
                EtaOptimizerMode::NAMES,
                &what,
            )?),
            Target::Runtime(RuntimeFlag::LaplaceGradientBackend) => Self::Flag(one_of(
                named(value, &what)?,
                LaplaceGradientBackend::NAMES,
                &what,
            )?),
            Target::Runtime(RuntimeFlag::EtaPredictor) => Self::Flag(one_of(
                named(value, &what)?,
                EtaPredictorMode::NAMES,
                &what,
            )?),
            Target::Runtime(RuntimeFlag::RtrCurvature) => {
                Self::Flag(one_of(named(value, &what)?, RtrCurvature::NAMES, &what)?)
            }
            Target::Runtime(RuntimeFlag::GenericOdeRtol | RuntimeFlag::GenericOdeAtol) => {
                Self::Flag(flag_number(positive(value, &what)?))
            }
        })
    }
}

impl RuntimeFlag {
    /// The command-line flag.
    pub fn flag(self) -> &'static str {
        match self {
            Self::NumericalMode => "--numerical-mode",
            Self::EtaOptimizer => "--eta-optimizer",
            Self::LaplaceGradientBackend => "--laplace-gradient-backend",
            Self::EtaPredictor => "--eta-predictor",
            Self::RtrCurvature => "--rtr-curvature",
            Self::GenericOdeRtol => "--generic-ode-rtol",
            Self::GenericOdeAtol => "--generic-ode-atol",
        }
    }
}

/// Applies a fit value to a configuration and optimizer.
pub fn apply_fit_value(
    field: FitField,
    value: &TypedValue,
    optimizer: &mut OptimizerKind,
    config: &mut mantra_fit::FitConfig,
) {
    match (field, value) {
        (FitField::Optimizer, TypedValue::Optimizer(kind)) => *optimizer = *kind,
        (FitField::MarginalApproximation, TypedValue::Approximation(a)) => {
            config.marginal_approximation = *a
        }
        (FitField::MaxIterations, TypedValue::Count(n)) => config.max_iterations = *n,
        (FitField::GradientTolerance, TypedValue::Positive(x)) => config.gradient_tolerance = *x,
        (FitField::ObjectiveTolerance, TypedValue::Positive(x)) => config.objective_tolerance = *x,
        (FitField::LatentCoordinates, TypedValue::Coordinates(c)) => config.latent_coordinates = *c,
        (field, value) => unreachable!("{field:?} takes no {value:?}: parsed by its target"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn targets_outside_the_list_and_execution_metadata_are_refused_by_name() {
        assert_eq!(
            Target::parse("fit.optimizer").unwrap(),
            Target::Fit(FitField::Optimizer)
        );
        let error = Target::parse("fit.population_prior").unwrap_err();
        assert!(error.contains("unsupported_target") && error.contains("fit.optimizer"));
        let error = Target::parse("runtime.threads").unwrap_err();
        assert!(error.contains("execution metadata"), "{error}");
        for name in supported_targets() {
            assert_eq!(Target::parse(&name).unwrap().name(), name);
        }
    }

    #[test]
    fn values_are_typed_by_their_target_and_one_node_is_laplace() {
        let approximation = Target::Fit(FitField::MarginalApproximation);
        let one = TypedValue::parse(
            approximation,
            &[],
            Some(&json!({"kind": "adaptive_gauss_hermite_continuous", "nodes_per_dimension": 1})),
        )
        .unwrap();
        assert_eq!(
            one,
            TypedValue::Approximation(MarginalApproximation::LaplaceContinuous)
        );
        let optimizer = Target::Fit(FitField::Optimizer);
        assert!(TypedValue::parse(optimizer, &[], Some(&json!("bfgs"))).is_ok());
        for refused in ["full-fisher-rao-trust-region", "multistart", "nonsense"] {
            assert!(TypedValue::parse(optimizer, &[], Some(&json!(refused))).is_err());
        }
        let rtol = Target::Runtime(RuntimeFlag::GenericOdeRtol);
        assert_eq!(
            TypedValue::parse(rtol, &[], Some(&json!(1e-8))).unwrap(),
            TypedValue::Flag("1e-8".into())
        );
        assert!(TypedValue::parse(rtol, &[], Some(&json!(-1.0))).is_err());
        let mode = Target::Runtime(RuntimeFlag::NumericalMode);
        assert!(TypedValue::parse(mode, &[], Some(&json!("loose"))).is_err());
        assert!(TypedValue::parse(Target::Model, &[], Some(&json!(1))).is_err());
        let patch = TransformOperation::JsonPatch {
            patch: serde_json::from_value(json!([])).unwrap(),
        };
        assert!(TypedValue::parse(Target::Model, &[patch], None)
            .unwrap_err()
            .contains("json_patch"));
        assert_eq!(Target::Model.class(), AxisClass::Scientific);
        assert_eq!(optimizer.class(), AxisClass::Search);
        assert_eq!(rtol.class(), AxisClass::NumericalAccuracy);
    }

    #[test]
    fn every_fit_and_runtime_value_is_typed_and_applied() {
        use mantra_fit::FitConfig;
        let mut config = FitConfig::default();
        let mut optimizer = OptimizerKind::Rtr;
        for (field, value, expected) in [
            (FitField::MaxIterations, json!(7), TypedValue::Count(7)),
            (
                FitField::GradientTolerance,
                json!(1e-3),
                TypedValue::Positive(1e-3),
            ),
            (
                FitField::ObjectiveTolerance,
                json!(1e-2),
                TypedValue::Positive(1e-2),
            ),
            (
                FitField::LatentCoordinates,
                json!("non-centered"),
                TypedValue::Coordinates(LatentCoordinates::NonCentered),
            ),
            (
                FitField::Optimizer,
                json!("lbfgs"),
                TypedValue::Optimizer(OptimizerKind::Lbfgs),
            ),
            (
                FitField::MarginalApproximation,
                json!({"kind": "laplace_expected_curvature_continuous"}),
                TypedValue::Approximation(
                    MarginalApproximation::LaplaceExpectedCurvatureContinuous,
                ),
            ),
        ] {
            let typed = TypedValue::parse(Target::Fit(field), &[], Some(&value)).unwrap();
            assert_eq!(typed, expected);
            apply_fit_value(field, &typed, &mut optimizer, &mut config);
        }
        assert_eq!(config.max_iterations, 7);
        assert_eq!(config.gradient_tolerance, 1e-3);
        assert_eq!(config.objective_tolerance, 1e-2);
        assert_eq!(optimizer, OptimizerKind::Lbfgs);
        for (field, bad) in [
            (FitField::MaxIterations, json!(0)),
            (FitField::GradientTolerance, json!("x")),
            (FitField::LatentCoordinates, json!("sideways")),
            (FitField::LatentCoordinates, json!(3)),
            (FitField::MarginalApproximation, json!({"kind": "nonsense"})),
        ] {
            assert!(TypedValue::parse(Target::Fit(field), &[], Some(&bad)).is_err());
        }
        assert!(
            TypedValue::parse(Target::Fit(FitField::MaxIterations), &[], None)
                .unwrap_err()
                .contains("needs a `value`")
        );
        let op = TransformOperation::SetInitial {
            parameter: "CL".into(),
            value: 1.0,
        };
        assert!(
            TypedValue::parse(Target::Fit(FitField::MaxIterations), &[op], None)
                .unwrap_err()
                .contains("not operations")
        );
        for (flag, value) in [
            (RuntimeFlag::EtaOptimizer, EtaOptimizerMode::NAMES[0]),
            (
                RuntimeFlag::LaplaceGradientBackend,
                LaplaceGradientBackend::NAMES[0],
            ),
            (RuntimeFlag::EtaPredictor, EtaPredictorMode::NAMES[0]),
            (RuntimeFlag::RtrCurvature, RtrCurvature::NAMES[0]),
            (RuntimeFlag::NumericalMode, "relaxed"),
        ] {
            let typed = TypedValue::parse(Target::Runtime(flag), &[], Some(&json!(value))).unwrap();
            assert_eq!(typed, TypedValue::Flag(value.to_string()));
            assert!(flag.flag().starts_with("--"));
            assert!(
                TypedValue::parse(Target::Runtime(flag), &[], Some(&json!("no-such"))).is_err()
            );
        }
        assert_eq!(RuntimeFlag::GenericOdeAtol.flag(), "--generic-ode-atol");
        assert!(Target::parse("runtime.nothing").is_err());
    }
}
