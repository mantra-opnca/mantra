//! A nuisance model's predictor: a typed `mantra_model::Expression` evaluated on one row.
//!
//! The expression graph and its evaluators are the model crate's own; nuisance parameters are
//! `fixed` leaves and row features `covariate` leaves, both resolved from one map. Because the
//! graph is evaluated outside any compiled plan, the compiler's checks do not run on it: this module
//! admits only the nodes listed in [`check`], refuses every other one by name, and applies no unit
//! check (the request's features are dimensionless numbers on the analysis's own scales).

use mantra_model::{
    evaluate_likelihood_expression_for_record, evaluate_likelihood_expression_forward_for_record,
    CensoringLimits, Expression, FlatSquare, LikelihoodRecord, SecondOrderDual,
};
use mantra_types::{MantraError, Result, SemanticId};
use std::collections::{BTreeMap, BTreeSet};

/// The parameters and features a checked predictor reads.
#[derive(Debug, Clone, PartialEq)]
pub struct Predictor {
    pub expression: Expression,
    /// The model's parameters in declaration order: coordinate `i` of every derivative.
    pub parameters: Vec<String>,
    /// The row features the expression reads.
    pub features: BTreeSet<String>,
}

impl Predictor {
    /// Checks `expression` against the declared parameters and the admissible features.
    pub fn new(
        role: &str,
        expression: &Expression,
        parameters: &[String],
        admissible: &BTreeSet<String>,
    ) -> Result<Self> {
        let declared: BTreeSet<&str> = parameters.iter().map(String::as_str).collect();
        let mut features = BTreeSet::new();
        check(
            role,
            expression,
            &declared,
            admissible,
            &mut features,
            false,
        )?;
        Ok(Self {
            expression: expression.clone(),
            parameters: parameters.to_vec(),
            features,
        })
    }

    fn map<T: Clone>(
        &self,
        parameters: impl Iterator<Item = T>,
        row: &BTreeMap<String, f64>,
        constant: impl Fn(f64) -> T,
    ) -> Result<BTreeMap<SemanticId, T>> {
        let mut map: BTreeMap<SemanticId, T> = self
            .parameters
            .iter()
            .zip(parameters)
            .map(|(id, value)| (SemanticId(id.clone()), value))
            .collect();
        for feature in &self.features {
            let value = row.get(feature).ok_or_else(|| {
                MantraError::Validation(format!("row has no value for feature '{feature}'"))
            })?;
            map.insert(SemanticId(feature.clone()), constant(*value));
        }
        Ok(map)
    }

    /// The predictor's value at `theta` on one row.
    pub fn value(&self, theta: &[f64], row: &BTreeMap<String, f64>) -> Result<f64> {
        let map = self.map(theta.iter().copied(), row, |v| v)?;
        evaluate_likelihood_expression_for_record(
            &self.expression,
            &BTreeMap::new(),
            &map,
            0.0,
            &LikelihoodRecord::new(None, CensoringLimits::NONE),
        )
    }

    /// The predictor with its exact gradient and Hessian in `theta` on one row.
    pub fn second_order(
        &self,
        theta: &[f64],
        row: &BTreeMap<String, f64>,
    ) -> Result<SecondOrderDual> {
        let n = theta.len();
        let seeded = theta.iter().enumerate().map(|(i, value)| {
            let mut gradient = vec![0.0; n];
            gradient[i] = 1.0;
            SecondOrderDual {
                value: *value,
                gradient,
                hessian: FlatSquare::zeros(n),
            }
        });
        let map = self.map(seeded, row, |v| SecondOrderDual {
            value: v,
            gradient: vec![0.0; n],
            hessian: FlatSquare::zeros(n),
        })?;
        evaluate_likelihood_expression_forward_for_record(
            &self.expression,
            &BTreeMap::new(),
            &map,
            &SecondOrderDual {
                value: 0.0,
                gradient: vec![0.0; n],
                hessian: FlatSquare::zeros(n),
            },
            &LikelihoodRecord::new(None, CensoringLimits::NONE),
        )
    }
}

fn refuse(role: &str, message: String) -> MantraError {
    MantraError::Validation(format!("causal-er {role} predictor: {message}"))
}

/// Admits constants, declared parameters (`fixed`), admissible row features (`covariate`),
/// arithmetic, `exp`/`log`/`sqrt`/`pow`/`logit`/`expit`/`softplus`/`tanh`/`atan`, `abs`, `negate`,
/// `min`/`max`, and `select` whose comparison reads data only.
fn check(
    role: &str,
    expression: &Expression,
    parameters: &BTreeSet<&str>,
    admissible: &BTreeSet<String>,
    features: &mut BTreeSet<String>,
    data_only: bool,
) -> Result<()> {
    let mut walk = |child: &Expression, data_only: bool| {
        check(role, child, parameters, admissible, features, data_only)
    };
    match expression {
        Expression::Constant { value } => {
            if !value.is_finite() {
                return Err(refuse(role, "a constant is not finite".into()));
            }
            Ok(())
        }
        Expression::Fixed { id } => {
            if data_only {
                return Err(refuse(
                    role,
                    format!(
                        "a select comparison reads parameter '{}'; it may read data only",
                        id.0
                    ),
                ));
            }
            if parameters.contains(id.0.as_str()) {
                Ok(())
            } else {
                Err(refuse(
                    role,
                    format!("parameter '{}' is not declared", id.0),
                ))
            }
        }
        Expression::Covariate { id } => {
            if admissible.contains(&id.0) {
                features.insert(id.0.clone());
                Ok(())
            } else {
                Err(refuse(
                    role,
                    format!(
                        "feature '{}' is not admissible here; admissible: {}",
                        id.0,
                        admissible.iter().cloned().collect::<Vec<_>>().join(", ")
                    ),
                ))
            }
        }
        Expression::Add { args } | Expression::Multiply { args } => {
            if args.is_empty() {
                return Err(refuse(role, "an add or multiply has no argument".into()));
            }
            args.iter().try_for_each(|a| walk(a, data_only))
        }
        Expression::Subtract { left, right }
        | Expression::Min { left, right }
        | Expression::Max { left, right } => {
            walk(left, data_only)?;
            walk(right, data_only)
        }
        Expression::Divide {
            numerator,
            denominator,
        } => {
            walk(numerator, data_only)?;
            walk(denominator, data_only)
        }
        Expression::Pow { base, exponent } => {
            walk(base, data_only)?;
            walk(exponent, data_only)
        }
        Expression::Exp { arg }
        | Expression::Log { arg }
        | Expression::Sqrt { arg }
        | Expression::Abs { arg }
        | Expression::Negate { arg }
        | Expression::Logit { arg }
        | Expression::Expit { arg }
        | Expression::Softplus { arg }
        | Expression::Tanh { arg }
        | Expression::Atan { arg } => walk(arg, data_only),
        Expression::Select {
            lhs,
            rhs,
            then,
            otherwise,
            smoothing,
            ..
        } => {
            if smoothing.is_some() {
                return Err(refuse(role, "a smoothed select is not admitted".into()));
            }
            walk(lhs, true)?;
            walk(rhs, true)?;
            walk(then, data_only)?;
            walk(otherwise, data_only)
        }
        other => {
            let value = serde_json::to_value(other).unwrap_or_default();
            let op = value
                .get("op")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown")
                .to_string();
            Err(refuse(
                role,
                format!("node '{op}' is not admitted in a nuisance predictor"),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn check_text(expression: serde_json::Value) -> Result<Predictor> {
        let expression: Expression = serde_json::from_value(expression).unwrap();
        Predictor::new(
            "test",
            &expression,
            &["A".to_string()],
            &BTreeSet::from(["x".to_string()]),
        )
    }

    #[test]
    fn a_predictor_reads_declared_parameters_and_admissible_features_only() {
        let ok = check_text(json!({"op": "add", "args": [{"op": "fixed", "id": "A"}, {"op": "covariate", "id": "x"}]})).unwrap();
        assert_eq!(ok.features, BTreeSet::from(["x".to_string()]));
        let value = ok
            .value(&[1.5], &BTreeMap::from([("x".to_string(), 2.0)]))
            .unwrap();
        assert_eq!(value, 3.5);
        for (expression, needle) in [
            (
                json!({"op": "fixed", "id": "B"}),
                "parameter 'B' is not declared",
            ),
            (
                json!({"op": "covariate", "id": "y"}),
                "feature 'y' is not admissible",
            ),
            (
                json!({"op": "random_effect", "id": "ETA"}),
                "node 'random_effect' is not admitted",
            ),
            (json!({"op": "add", "args": []}), "no argument"),
            (
                json!({"op": "select", "cmp": "gt", "lhs": {"op": "fixed", "id": "A"}, "rhs": {"op": "constant", "value": 0.0},
                       "then": {"op": "constant", "value": 1.0}, "otherwise": {"op": "constant", "value": 0.0}}),
                "may read data only",
            ),
        ] {
            let error = match serde_json::from_value::<Expression>(expression.clone()) {
                Ok(_) => check_text(expression).unwrap_err().to_string(),
                Err(e) => e.to_string(),
            };
            assert!(error.contains(needle), "{error} lacks '{needle}'");
        }
        let missing = ok.value(&[1.0], &BTreeMap::new()).unwrap_err().to_string();
        assert!(missing.contains("no value for feature 'x'"), "{missing}");
    }
}
