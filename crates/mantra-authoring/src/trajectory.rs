//! `add_trajectory` (issue #216): a curve trajectory written from ordinary operations.
//!
//! A covariate measured with error over time is described by an explicit curve `q(tau)` in a clock
//! `tau`, one of a small named family, whose parameters are new population parameters and,
//! optionally, subject-level random effects. The operation writes:
//!
//! - the parameters, and the random effects in the model's subject block (their own group of a
//!   block-diagonal structure, merged with the group of any declared associated response effect);
//! - the curve, an individual parameter built from the grammar's own operations;
//! - an output port that is exactly the curve, and the measurement endpoint that observes it with
//!   the declared Gaussian error;
//! - the `frem.trajectories` entry that declares all of it.
//!
//! With `replace_covariate_reads`, every read of the covariate as known data becomes a read of the
//! curve, which is what makes the dependence structural; the covariate's data declaration and any
//! input port that names it are removed with them. Nothing here is a new expression op: the
//! package is the same typed graph a user could write by hand, and the form is recorded as this
//! operation.

use std::collections::BTreeSet;

use mantra_model::frem::FremDeclaration;
use mantra_model::frem_trajectory::{
    FremMeasurementScale, FremObservationWindow, FremTimeOrigin, FremTrajectory,
    FremTrajectoryDomain,
};
use mantra_model::{
    CovarianceStructure, Endpoint, Expression, IndividualParameter, ModelInterface, ModelPackage,
    OutputPort, ParameterDomain, ParameterRole, PopulationParameter, RandomEffectBlock,
    RandomEffectLevel, StructuralComponent,
};
use mantra_types::{SemanticId, Unit};
use serde_json::{json, Value};

use crate::apply::{declared_ids, Step};
use crate::covariate_term::spline_expression;
use crate::operations::{
    EffectEntry, NewParameter, TrajectoryEffect, TrajectoryForm, TrajectoryMeasurement,
};
use crate::typed::with_package;

/// The declaration `add_trajectory` carries, gathered so the operation has one argument.
pub(crate) struct TrajectoryRequest<'a> {
    pub covariate: &'a str,
    pub curve: &'a str,
    pub unit: &'a str,
    pub clock: &'a Expression,
    pub form: &'a TrajectoryForm,
    pub parameters: &'a [NewParameter],
    pub random_effects: &'a [TrajectoryEffect],
    pub block: Option<&'a str>,
    pub measurement: &'a TrajectoryMeasurement,
    pub output: &'a str,
    pub endpoint: &'a str,
    pub domain: FremTrajectoryDomain,
    pub window: FremObservationWindow,
    pub time_origin: FremTimeOrigin,
    pub associated_effects: &'a [String],
    pub structural_parameters: &'a [String],
    pub replace_covariate_reads: bool,
}

/// The clocks a curve may be written in (issue #303).
const CLOCK_OPS: [&str; 5] = [
    "time",
    "time_since",
    "time_until",
    "nominal_time",
    "regimen_cycle_time",
];

impl TrajectoryForm {
    /// The names of the form's slots, in the order `parameters` gives them.
    pub fn slots(&self) -> Vec<String> {
        match self {
            Self::Linear => vec!["intercept".into(), "slope".into()],
            Self::Exponential => vec!["initial".into(), "asymptote".into(), "rate".into()],
            Self::Logistic => vec![
                "lower".into(),
                "upper".into(),
                "rate".into(),
                "midpoint".into(),
            ],
            Self::Emax => vec!["initial".into(), "emax".into(), "t50".into(), "hill".into()],
            Self::RestrictedCubicSpline { knots } => {
                let mut slots = vec!["intercept".to_string(), "slope".to_string()];
                slots.extend((1..knots.len().saturating_sub(1)).map(|j| format!("spline_{j}")));
                slots
            }
        }
    }

    /// The slots whose parameter must be positive: a rate, a midpoint time, a Hill coefficient.
    fn positive_slots(&self) -> &'static [&'static str] {
        match self {
            Self::Exponential => &["rate"],
            Self::Logistic => &["rate"],
            Self::Emax => &["t50", "hill"],
            Self::Linear | Self::RestrictedCubicSpline { .. } => &[],
        }
    }

    fn word(&self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Exponential => "exponential",
            Self::Logistic => "logistic",
            Self::Emax => "emax",
            Self::RestrictedCubicSpline { .. } => "restricted_cubic_spline",
        }
    }
}

fn constant(value: f64) -> Value {
    json!({"op": "constant", "value": value})
}

fn add(args: Vec<Value>) -> Value {
    json!({"op": "add", "args": args})
}

fn multiply(args: Vec<Value>) -> Value {
    json!({"op": "multiply", "args": args})
}

fn subtract(left: Value, right: Value) -> Value {
    json!({"op": "subtract", "left": left, "right": right})
}

fn divide(numerator: Value, denominator: Value) -> Value {
    json!({"op": "divide", "numerator": numerator, "denominator": denominator})
}

fn exp(arg: Value) -> Value {
    json!({"op": "exp", "arg": arg})
}

fn negate(arg: Value) -> Value {
    json!({"op": "negate", "arg": arg})
}

fn pow(base: Value, exponent: Value) -> Value {
    json!({"op": "pow", "base": base, "exponent": exponent})
}

/// The curve `q(tau)` with each slot's (individual) value.
fn curve_expression(form: &TrajectoryForm, tau: &Value, slots: &[Value]) -> Value {
    let s = |i: usize| slots[i].clone();
    match form {
        TrajectoryForm::Linear => add(vec![s(0), multiply(vec![s(1), tau.clone()])]),
        // `asymptote + (initial - asymptote) exp(-rate tau)`.
        TrajectoryForm::Exponential => add(vec![
            s(1),
            multiply(vec![
                subtract(s(0), s(1)),
                exp(negate(multiply(vec![s(2), tau.clone()]))),
            ]),
        ]),
        // `lower + (upper - lower) / (1 + exp(-rate (tau - midpoint)))`.
        TrajectoryForm::Logistic => add(vec![
            s(0),
            divide(
                subtract(s(1), s(0)),
                add(vec![
                    constant(1.0),
                    exp(negate(multiply(vec![s(2), subtract(tau.clone(), s(3))]))),
                ]),
            ),
        ]),
        // `initial + emax x^h / (1 + x^h)`, `x = tau / t50`: the ratio is dimensionless, so the
        // power takes an estimated exponent, and at `tau = 0` its derivatives are exactly zero, so
        // `x^h` is zero with zero derivatives at every order.
        TrajectoryForm::Emax => {
            let x = pow(divide(tau.clone(), s(2)), s(3));
            add(vec![
                s(0),
                divide(multiply(vec![s(1), x.clone()]), add(vec![constant(1.0), x])),
            ])
        }
        // `intercept + slope tau + sum_j c_j g_j(tau)`, `g_j` the restricted cubic spline's
        // truncated-cubic functions (`covariate_term`'s, in the clock instead of a covariate).
        TrajectoryForm::RestrictedCubicSpline { knots } => {
            let mut terms = vec![s(0), multiply(vec![s(1), tau.clone()])];
            for j in 0..knots.len() - 2 {
                terms.push(multiply(vec![s(j + 2), spline_expression(knots, j, tau)]));
            }
            add(terms)
        }
    }
}

fn check_form(request: &TrajectoryRequest) -> Step<()> {
    let form = request.form;
    if let TrajectoryForm::RestrictedCubicSpline { knots } = form {
        if knots.len() < 3 {
            return Err(format!(
                "a restricted cubic spline in time needs at least three knots, got {}",
                knots.len()
            ));
        }
        if knots.iter().any(|k| !k.is_finite()) || knots.windows(2).any(|w| w[0] >= w[1]) {
            return Err(format!(
                "a restricted cubic spline's knots must be finite and increasing, got {knots:?}"
            ));
        }
    }
    let slots = form.slots();
    if request.parameters.len() != slots.len() {
        return Err(format!(
            "a {} trajectory takes {} parameters ({}), got {}",
            form.word(),
            slots.len(),
            slots.join(", "),
            request.parameters.len()
        ));
    }
    for (slot, parameter) in slots.iter().zip(request.parameters) {
        if form.positive_slots().contains(&slot.as_str()) && parameter.domain != "positive" {
            return Err(format!(
                "the {} trajectory's {slot} `{}` must have domain `positive`, not `{}`",
                form.word(),
                parameter.id,
                parameter.domain
            ));
        }
    }
    let clock = serde_json::to_value(request.clock).map_err(|e| e.to_string())?;
    let op = clock["op"].as_str().unwrap_or_default();
    if !CLOCK_OPS.contains(&op) {
        return Err(format!(
            "a trajectory's clock is a clock leaf ({}), not `{op}`",
            CLOCK_OPS.join(", ")
        ));
    }
    // `u^h` of a negative clock has no real value: a literal-time emax curve must not be read
    // before time zero.
    if matches!(form, TrajectoryForm::Emax) && op == "time" && request.window.start < 0.0 {
        return Err(format!(
            "an emax trajectory in the event time is not defined before time zero, but its \
             window starts at {}",
            request.window.start
        ));
    }
    if request.measurement.scale == FremMeasurementScale::Log
        && request.domain != FremTrajectoryDomain::Positive
    {
        return Err("a trajectory measured on the log scale has domain `positive`".into());
    }
    let mut seen = BTreeSet::new();
    for effect in request.random_effects {
        if !request.parameters.iter().any(|p| p.id == effect.parameter) {
            return Err(format!(
                "random effect `{}` names `{}`, which is not one of the trajectory's parameters",
                effect.effect, effect.parameter
            ));
        }
        if !seen.insert(effect.parameter.as_str()) {
            return Err(format!(
                "the trajectory's parameter `{}` carries more than one random effect",
                effect.parameter
            ));
        }
        if effect.entry == EffectEntry::Chart {
            return Err(format!(
                "random effect `{}` enters `{}` additively or multiplicatively; a chart entry \
                 belongs to `bounded_variability`",
                effect.effect, effect.parameter
            ));
        }
        if !(effect.variance > 0.0 && effect.variance.is_finite()) {
            return Err(format!(
                "random effect `{}` has variance {}, which is not positive and finite",
                effect.effect, effect.variance
            ));
        }
    }
    Ok(())
}

fn id(s: &str) -> SemanticId {
    SemanticId(s.to_string())
}

fn unit(symbol: &str) -> Unit {
    Unit {
        symbol: symbol.to_string(),
    }
}

fn expression(value: Value) -> Step<Expression> {
    serde_json::from_value(value).map_err(|e| format!("a written expression is not valid: {e}"))
}

fn domain(word: &str) -> Step<ParameterDomain> {
    serde_json::from_value(json!(word)).map_err(|e| format!("domain `{word}`: {e}"))
}

/// Every effect group of a block: its declared block-diagonal groups, or the whole block.
fn groups_of(block: &RandomEffectBlock) -> Vec<Vec<SemanticId>> {
    match &block.structure {
        Some(CovarianceStructure::BlockDiagonal { blocks }) => blocks.clone(),
        _ => vec![block.effects.clone()],
    }
}

/// Adds the trajectory's effects to the subject block: zero cells to every other effect, their
/// own diagonal variances, one group of a block-diagonal structure, merged with the groups that
/// hold the declared associated effects (whose cells are then free, at zero).
fn add_effects(
    package: &mut ModelPackage,
    curve: &str,
    effects: &[TrajectoryEffect],
    associated: &[String],
    named: Option<&str>,
) -> Step<()> {
    if effects.is_empty() {
        if !associated.is_empty() {
            return Err("a trajectory without random effects has nothing to associate with".into());
        }
        return Ok(());
    }
    let blocks = &mut package.scientific_model.random_effects;
    let subject: Vec<usize> = blocks
        .iter()
        .enumerate()
        .filter(|(_, b)| b.level.is_subject())
        .map(|(i, _)| i)
        .collect();
    let new_ids: Vec<SemanticId> = effects.iter().map(|e| id(&e.effect)).collect();
    let block = match subject[..] {
        [] => {
            if !associated.is_empty() {
                return Err("the model has no subject block holding the associated effects".into());
            }
            blocks.push(RandomEffectBlock {
                id: named.map_or_else(|| id(&format!("{curve}_IIV")), id),
                effects: Vec::new(),
                covariance: Vec::new(),
                covariance_cholesky: None,
                level: RandomEffectLevel::default(),
                same: Vec::new(),
                structure: None,
            });
            blocks.last_mut().expect("just pushed")
        }
        [index] => &mut blocks[index],
        _ => return Err("the model has more than one subject-level block".into()),
    };
    for name in associated {
        if !block.effects.iter().any(|e| e.0 == *name) {
            return Err(format!(
                "associated effect `{name}` is not an effect of subject block `{}`",
                block.id.0
            ));
        }
    }
    let had_effects = !block.effects.is_empty();
    let mut groups = if had_effects {
        groups_of(block)
    } else {
        Vec::new()
    };
    let n = block.effects.len();
    let m = effects.len();
    let variances: Vec<f64> = effects.iter().map(|e| e.variance).collect();
    if let Some(factor) = block.covariance_cholesky.as_mut() {
        for row in factor.iter_mut() {
            row.extend(std::iter::repeat_n(0.0, m));
        }
        for (k, variance) in variances.iter().enumerate() {
            let mut row = vec![0.0; n + m];
            row[n + k] = variance.sqrt();
            factor.push(row);
        }
    } else {
        if block.covariance.len() != n {
            return Err(format!(
                "block `{}` declares {n} effects but a covariance of order {}",
                block.id.0,
                block.covariance.len()
            ));
        }
        for row in block.covariance.iter_mut() {
            row.extend(std::iter::repeat_n(0.0, m));
        }
        for (k, variance) in variances.iter().enumerate() {
            let mut row = vec![0.0; n + m];
            row[n + k] = *variance;
            block.covariance.push(row);
        }
    }
    block.effects.extend(new_ids.iter().cloned());
    // The trajectory's group, merged with every group holding an associated effect.
    let mut merged = new_ids;
    let mut kept = Vec::new();
    for group in groups.drain(..) {
        if group.iter().any(|e| associated.contains(&e.0)) {
            let mut group = group;
            group.extend(merged);
            merged = group;
        } else {
            kept.push(group);
        }
    }
    kept.push(merged);
    block.structure = if kept.len() == 1 {
        None
    } else {
        Some(CovarianceStructure::BlockDiagonal { blocks: kept })
    };
    Ok(())
}

/// Every `covariate` read of `covariate` in `value`, rewritten to a read of `curve`; how many.
fn replace_reads(value: &mut Value, covariate: &str, curve: &str) -> usize {
    match value {
        Value::Object(object) => {
            if object.get("op").and_then(Value::as_str) == Some("covariate")
                && object.get("id").and_then(Value::as_str) == Some(covariate)
            {
                *value = json!({"op": "individual", "id": curve});
                return 1;
            }
            object
                .values_mut()
                .map(|v| replace_reads(v, covariate, curve))
                .sum()
        }
        Value::Array(items) => items
            .iter_mut()
            .map(|v| replace_reads(v, covariate, curve))
            .sum(),
        _ => 0,
    }
}

pub(crate) fn add_trajectory(document: &mut Value, request: &TrajectoryRequest) -> Step<()> {
    check_form(request)?;
    let declared = declared_ids(document);
    let mut new_ids: Vec<&str> = vec![
        request.curve,
        request.output,
        request.endpoint,
        request.measurement.error.id.as_str(),
    ];
    new_ids.extend(request.parameters.iter().map(|p| p.id.as_str()));
    new_ids.extend(request.random_effects.iter().map(|e| e.effect.as_str()));
    let mut unique = BTreeSet::new();
    for name in &new_ids {
        if declared.contains(*name) {
            return Err(format!("`{name}` is already declared in the model"));
        }
        if !unique.insert(*name) {
            return Err(format!("`{name}` is named twice by the trajectory"));
        }
    }
    if request.replace_covariate_reads {
        let model = document
            .get_mut("scientific_model")
            .ok_or_else(|| "the package has no scientific_model".to_string())?;
        let replaced = replace_reads(model, request.covariate, request.curve);
        if replaced == 0 {
            return Err(format!(
                "`replace_covariate_reads` is set, but the model reads covariate `{}` nowhere",
                request.covariate
            ));
        }
    }
    let structural = !request.structural_parameters.is_empty();
    with_package(document, |package| {
        let component = match &package.scientific_model.components[..] {
            [StructuralComponent::GenericOde { id, .. }] => id.clone(),
            _ => {
                return Err(
                    "a curve trajectory is read by a `generic_ode` (its measurement endpoint \
                     observes an output port); write the model as a generic_ode, or compose it \
                     (`mantra compose`)"
                        .into(),
                )
            }
        };
        let model = &mut package.scientific_model;
        // A covariate read as data no more is no longer declared as data.
        if request.replace_covariate_reads {
            model.covariates.retain(|c| c.id.0 != request.covariate);
            if let Some(interface) = model.interface.as_mut() {
                interface
                    .inputs
                    .retain(|port| port.covariate.0 != request.covariate);
            }
        }
        for parameter in request.parameters {
            model.parameters.push(PopulationParameter {
                id: id(&parameter.id),
                value: parameter.value,
                unit: unit(&parameter.unit),
                domain: domain(&parameter.domain)?,
                role: ParameterRole::Structural,
            });
        }
        let error = &request.measurement.error;
        model.parameters.push(PopulationParameter {
            id: id(&error.id),
            value: error.value,
            unit: unit(&error.unit),
            domain: domain(&error.domain)?,
            role: ParameterRole::Residual,
        });
        // Each slot's value: the parameter, with its random effect where it carries one.
        let slots: Vec<Value> = request
            .parameters
            .iter()
            .map(|parameter| {
                let fixed = json!({"op": "fixed", "id": parameter.id});
                match request
                    .random_effects
                    .iter()
                    .find(|e| e.parameter == parameter.id)
                {
                    None => fixed,
                    Some(effect) => {
                        let eta = json!({"op": "random_effect", "id": effect.effect});
                        match effect.entry {
                            EffectEntry::Multiplicative => multiply(vec![fixed, exp(eta)]),
                            _ => add(vec![fixed, eta]),
                        }
                    }
                }
            })
            .collect();
        let tau = serde_json::to_value(request.clock).map_err(|e| e.to_string())?;
        model.individual_parameters.push(IndividualParameter {
            id: id(request.curve),
            unit: unit(request.unit),
            expression: expression(curve_expression(request.form, &tau, &slots))?,
        });
        let interface = model.interface.get_or_insert_with(ModelInterface::default);
        interface.outputs.push(OutputPort {
            id: id(request.output),
            unit: Some(unit(request.unit)),
            expression: Expression::Individual {
                id: id(request.curve),
            },
        });
        let likelihood = match request.measurement.scale {
            FremMeasurementScale::Identity => {
                json!({"kind": "additive_normal", "sigma_add": error.id})
            }
            FremMeasurementScale::Log => json!({"kind": "log_normal", "sigma_log": error.id}),
        };
        let endpoint: Endpoint = serde_json::from_value(json!({
            "id": request.endpoint,
            "component": component.0,
            "prediction": {"output": {"id": request.output}},
            "likelihood": likelihood,
            "unit": {"symbol": request.unit},
        }))
        .map_err(|e| format!("the measurement endpoint is not valid: {e}"))?;
        model.endpoints.push(endpoint);
        add_effects(
            package,
            request.curve,
            request.random_effects,
            request.associated_effects,
            request.block,
        )?;
        let model = &mut package.scientific_model;
        let frem = model.frem.get_or_insert_with(|| FremDeclaration {
            covariates: Vec::new(),
            trajectories: Vec::new(),
            categorical: Vec::new(),
            interactions: Vec::new(),
            cells: None,
        });
        frem.trajectories.push(FremTrajectory {
            covariate: id(request.covariate),
            state: None,
            curve: Some(id(request.curve)),
            endpoint: id(request.endpoint),
            scale: request.measurement.scale,
            domain: request.domain,
            effects: request
                .random_effects
                .iter()
                .map(|e| id(&e.effect))
                .collect(),
            associated_effects: request.associated_effects.iter().map(|e| id(e)).collect(),
            structural,
            structural_parameters: request
                .structural_parameters
                .iter()
                .map(|p| id(p))
                .collect(),
            time_origin: request.time_origin,
            window: request.window,
        });
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use serde_json::{json, Value};

    use crate::operations::TransformOperation;
    use crate::{apply_operations, Gate};

    /// A one-compartment `generic_ode` PK whose clearance and volume read body weight `BW` as
    /// data (the longitudinal FREM example's interpolation control).
    const PK: &str = include_str!(
        "../../../validation/frem/longitudinal/fixtures/weight_pk/pk_interpolated.model.json"
    );

    fn parameter(id: &str, value: f64, unit: &str, domain: &str) -> Value {
        json!({"id": id, "value": value, "unit": unit, "domain": domain})
    }

    /// The operation for `form` with its slot parameters, a random effect on the first slot.
    fn operation(form: Value, parameters: Vec<Value>) -> Value {
        json!({
            "kind": "add_trajectory",
            "covariate": "BW",
            "curve": "BW_i",
            "unit": "kg",
            "clock": {"op": "time", "unit": {"symbol": "h"}},
            "form": form,
            "parameters": parameters,
            "random_effects": [
                {"parameter": parameters[0]["id"], "effect": "ETA_BW0", "variance": 0.01,
                 "entry": "multiplicative"}
            ],
            "measurement": {"scale": "identity",
                            "error": {"id": "SIGMA_BW", "value": 0.1, "unit": "kg",
                                      "domain": "positive"}},
            "output": "BW_OUT",
            "endpoint": "BW_OBS",
            "domain": "positive",
            "window": {"start": 0.0, "end": 672.0},
            "time_origin": 0.0,
            "structural_parameters": ["BWCL", "BWV"],
            "replace_covariate_reads": true
        })
    }

    fn forms() -> Vec<(Value, Vec<Value>)> {
        vec![
            (
                json!({"kind": "linear"}),
                vec![
                    parameter("BW0", 3.2, "kg", "positive"),
                    parameter("BWSLOPE", 0.001, "kg/h", "real"),
                ],
            ),
            (
                json!({"kind": "exponential"}),
                vec![
                    parameter("BW0", 3.2, "kg", "positive"),
                    parameter("BWINF", 4.0, "kg", "positive"),
                    parameter("KBW", 0.005, "1/h", "positive"),
                ],
            ),
            (
                json!({"kind": "logistic"}),
                vec![
                    parameter("BWLO", 3.0, "kg", "positive"),
                    parameter("BWHI", 4.5, "kg", "positive"),
                    parameter("KBW", 0.01, "1/h", "positive"),
                    parameter("TBW", 200.0, "h", "positive"),
                ],
            ),
            (
                json!({"kind": "emax"}),
                vec![
                    parameter("BW0", 3.2, "kg", "positive"),
                    parameter("BWMAX", 1.2, "kg", "positive"),
                    parameter("T50", 300.0, "h", "positive"),
                    parameter("HILL", 1.5, "1", "positive"),
                ],
            ),
            (
                json!({"kind": "restricted_cubic_spline", "knots": [0.0, 168.0, 336.0, 672.0]}),
                vec![
                    parameter("BW0", 3.2, "kg", "positive"),
                    parameter("BWSLOPE", 0.001, "kg/h", "real"),
                    parameter("BWS1", 0.0, "kg/h3", "real"),
                    parameter("BWS2", 0.0, "kg/h3", "real"),
                ],
            ),
        ]
    }

    fn apply(operation: Value) -> Result<crate::Transformed, crate::TransformError> {
        let operation: TransformOperation = serde_json::from_value(operation).unwrap();
        apply_operations(PK.as_bytes(), &[operation], Gate::Compile)
    }

    #[test]
    fn every_form_writes_a_compiling_structural_curve_trajectory() {
        for (form, parameters) in forms() {
            let word = form["kind"].clone();
            let transformed =
                apply(operation(form, parameters)).unwrap_or_else(|e| panic!("{word}: {e}"));
            let plan = mantra_model::load_model_package(&transformed.bytes)
                .unwrap()
                .package
                .compile()
                .unwrap();
            let trajectory = plan.frem_trajectory("BW").unwrap();
            assert_eq!(trajectory.curve().unwrap().0, "BW_i", "{word}");
            assert!(trajectory.structural, "{word}");
            assert_eq!(trajectory.effects.len(), 1, "{word}");
            // The data read is gone: the response reads the curve.
            let document: Value = serde_json::from_slice(&transformed.bytes).unwrap();
            let text = document["scientific_model"].to_string();
            assert!(!text.contains(r#""op":"covariate""#), "{word}");
            assert!(
                document["scientific_model"].get("covariates").is_none(),
                "{word}"
            );
            // Its effect is its own group: no undeclared association with the PK effects.
            assert_eq!(
                document["scientific_model"]["random_effects"][0]["structure"]["blocks"],
                json!([["ETA_CL"], ["ETA_V"], ["ETA_BW0"]]),
                "{word}"
            );
        }
    }

    #[test]
    fn the_emax_curve_is_the_hand_written_expression() {
        let (form, parameters) = forms().remove(3);
        let transformed = apply(operation(form, parameters)).unwrap();
        let document: Value = serde_json::from_slice(&transformed.bytes).unwrap();
        let curve = document["scientific_model"]["individual_parameters"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["id"] == "BW_i")
            .unwrap()["expression"]
            .clone();
        let tau = json!({"op": "time", "unit": {"symbol": "h"}});
        let x = json!({"op": "pow",
                       "base": {"op": "divide", "numerator": tau,
                                "denominator": {"op": "fixed", "id": "T50"}},
                       "exponent": {"op": "fixed", "id": "HILL"}});
        let expected = json!({"op": "add", "args": [
            {"op": "multiply", "args": [{"op": "fixed", "id": "BW0"},
                {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_BW0"}}]},
            {"op": "divide",
             "numerator": {"op": "multiply", "args": [{"op": "fixed", "id": "BWMAX"}, x]},
             "denominator": {"op": "add", "args": [{"op": "constant", "value": 1.0}, x]}}
        ]});
        assert_eq!(curve, expected);
    }

    #[test]
    fn an_inadmissible_trajectory_is_refused_by_name() {
        let refused = |edit: &dyn Fn(&mut Value), needle: &str| {
            let (form, parameters) = forms().remove(3);
            let mut op = operation(form, parameters);
            edit(&mut op);
            let error = apply(op)
                .err()
                .unwrap_or_else(|| panic!("{needle}"))
                .to_string();
            assert!(error.contains(needle), "expected `{needle}` in {error}");
        };
        refused(
            &|op| {
                op["parameters"].as_array_mut().unwrap().pop();
            },
            "takes 4 parameters",
        );
        refused(
            &|op| op["parameters"][3]["domain"] = json!("real"),
            "hill `HILL` must have domain `positive`",
        );
        refused(
            &|op| op["window"]["start"] = json!(-24.0),
            "not defined before time zero",
        );
        refused(
            &|op| op["clock"] = json!({"op": "constant", "value": 1.0}),
            "is a clock leaf",
        );
        refused(
            &|op| op["random_effects"][0]["parameter"] = json!("NOPE"),
            "not one of the trajectory's parameters",
        );
        refused(
            &|op| op["curve"] = json!("CL_i"),
            "`CL_i` is already declared",
        );
        refused(
            &|op| op["covariate"] = json!("WT"),
            "reads covariate `WT` nowhere",
        );
    }

    #[test]
    fn an_association_merges_the_trajectory_group_with_its_partners() {
        let (form, parameters) = forms().remove(0);
        let mut op = operation(form, parameters);
        op["associated_effects"] = json!(["ETA_CL"]);
        let transformed = apply(op).unwrap();
        let document: Value = serde_json::from_slice(&transformed.bytes).unwrap();
        let block = &document["scientific_model"]["random_effects"][0];
        assert_eq!(
            block["structure"]["blocks"],
            json!([["ETA_V"], ["ETA_CL", "ETA_BW0"]])
        );
        let plan = mantra_model::load_model_package(&transformed.bytes)
            .unwrap()
            .package
            .compile()
            .unwrap();
        let trajectory = plan.frem_trajectory("BW").unwrap();
        // Structural and associated: the fit checks the overlap.
        assert!(trajectory.overlapping());
    }
}
