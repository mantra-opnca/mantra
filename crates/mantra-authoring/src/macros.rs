//! Authoring macros (issue #336): one declaration an author thinks of as a unit, expanded into
//! the ordinary typed operations that write it. A macro is not an operation: nothing records it,
//! a revision holds the expansion, and a package built by a macro is the package the expansion
//! builds, byte for byte. A macro never chooses for the author: how an effect enters, and
//! whether a spread was given as a variance or a standard deviation, are stated or refused.

use mantra_model::{ParameterDomain, ParameterRole};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::expression_text::{parse, Declarations};
use crate::operations::TransformOperation;

/// How a random effect enters an individual parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Mapping {
    /// `P_i = P`: no random effect.
    None,
    /// `P_i = P * exp(eta)`.
    Exponential,
    /// `P_i = P + eta`.
    Additive,
    /// `P_i = P * (1 + eta)`.
    Proportional,
}

impl Mapping {
    pub const WORDS: [&'static str; 4] = ["none", "exponential", "additive", "proportional"];

    pub fn parse(word: &str) -> Option<Self> {
        Some(match word {
            "none" => Self::None,
            "exponential" => Self::Exponential,
            "additive" => Self::Additive,
            "proportional" => Self::Proportional,
            _ => return None,
        })
    }

    /// The individual parameter's expression, as the text the author would have typed.
    pub fn text(self, parameter: &str, effect: Option<&str>) -> String {
        let eta = effect.unwrap_or("");
        match self {
            Self::None => parameter.to_string(),
            Self::Exponential => format!("{parameter} * exp({eta})"),
            Self::Additive => format!("{parameter} + {eta}"),
            Self::Proportional => format!("{parameter} * (1 + {eta})"),
        }
    }
}

/// A random effect's spread as the author gave it: exactly one of the two.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Spread {
    Variance(f64),
    Sd(f64),
}

/// A spread in both forms, so a report shows the one the package stores beside the one given.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResolvedSpread {
    /// What the author gave: `variance` or `sd`.
    pub given: SpreadForm,
    /// What the package stores.
    pub variance: f64,
    pub sd: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SpreadForm {
    Variance,
    Sd,
}

impl Spread {
    /// `--variance` and `--sd` as given: exactly one, or a refusal that says so.
    pub fn of(variance: Option<f64>, sd: Option<f64>) -> Result<Self, String> {
        match (variance, sd) {
            (Some(v), None) => Ok(Self::Variance(v)),
            (None, Some(s)) => Ok(Self::Sd(s)),
            (Some(v), Some(s)) => Err(format!(
                "`--variance {v}` and `--sd {s}` were both given; a random effect's spread is \
                 stated once, as a variance or as a standard deviation (allowed: one of \
                 --variance, --sd)"
            )),
            (None, None) => Err(
                "a random effect's spread is stated as `--variance X` or `--sd X`; neither was \
                 given and none is assumed"
                    .into(),
            ),
        }
    }

    pub fn resolve(self) -> Result<ResolvedSpread, String> {
        let (given, variance, sd) = match self {
            Self::Variance(v) => (SpreadForm::Variance, v, v.sqrt()),
            Self::Sd(s) => (SpreadForm::Sd, s * s, s),
        };
        let given_value = match self {
            Self::Variance(v) => v,
            Self::Sd(s) => s,
        };
        if !(given_value.is_finite() && given_value > 0.0) {
            return Err(format!(
                "a random effect's {} is positive and finite; found {given_value}",
                match given {
                    SpreadForm::Variance => "variance",
                    SpreadForm::Sd => "standard deviation",
                }
            ));
        }
        Ok(ResolvedSpread {
            given,
            variance,
            sd,
        })
    }
}

/// What a macro was asked and what it resolved, beside the operations it expanded to.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MacroRecord {
    pub name: String,
    pub arguments: Value,
    /// The numbers the package stores where the author gave another form.
    pub resolved: Value,
}

/// A macro's expansion.
#[derive(Debug, Clone, PartialEq)]
pub struct Expansion {
    pub operations: Vec<TransformOperation>,
    pub record: MacroRecord,
}

/// A random effect for a structural parameter.
#[derive(Debug, Clone, PartialEq)]
pub struct Variability {
    pub effect: String,
    pub block: String,
    pub spread: Spread,
}

/// A structural population parameter with its individual parameter and, where `mapping` is not
/// `none`, its random effect: `add_parameter`, `add_random_effect`, `add_individual`.
pub fn structural_parameter(
    id: &str,
    value: f64,
    unit: &str,
    domain: ParameterDomain,
    individual: &str,
    mapping: Mapping,
    variability: Option<Variability>,
) -> Result<Expansion, String> {
    match (mapping, &variability) {
        (Mapping::None, Some(v)) => {
            return Err(format!(
                "`--mapping none` declares no random effect, and `--effect {}` names one; state \
                 how it enters (allowed: exponential, additive, proportional) or leave it out",
                v.effect
            ))
        }
        (Mapping::Exponential | Mapping::Additive | Mapping::Proportional, None) => {
            return Err(
                "this mapping reads a random effect; name it with `--effect ID --block BLOCK` and \
                 its spread with `--variance X` or `--sd X`, or say `--mapping none`"
                    .into(),
            )
        }
        _ => {}
    }
    let mut operations = vec![TransformOperation::AddParameter {
        id: id.to_string(),
        value,
        unit: unit.to_string(),
        domain,
        role: ParameterRole::Structural,
    }];
    let mut declarations = Declarations::default();
    declarations.parameters.insert(id.to_string());
    let mut resolved = json!({});
    if let Some(v) = &variability {
        let spread = v.spread.resolve()?;
        operations.push(TransformOperation::AddRandomEffect {
            effect: v.effect.clone(),
            block: v.block.clone(),
            variance: spread.variance,
        });
        declarations.random_effects.insert(v.effect.clone());
        resolved = json!({ v.effect.clone(): spread });
    }
    let text = mapping.text(id, variability.as_ref().map(|v| v.effect.as_str()));
    let expression = parse(&text, &declarations).map_err(|e| e.to_string())?;
    operations.push(TransformOperation::AddIndividual {
        id: individual.to_string(),
        unit: unit.to_string(),
        expression,
    });
    Ok(Expansion {
        operations,
        record: MacroRecord {
            name: "add_structural".into(),
            arguments: json!({
                "id": id,
                "individual": individual,
                "mapping": mapping,
                "expression": text,
                "effect": variability.as_ref().map(|v| v.effect.clone()),
                "block": variability.as_ref().map(|v| v.block.clone()),
            }),
            resolved,
        },
    })
}

/// A random effect whose spread was given as a variance or as a standard deviation.
pub fn random_effect(effect: &str, block: &str, spread: Spread) -> Result<Expansion, String> {
    let resolved = spread.resolve()?;
    Ok(Expansion {
        operations: vec![TransformOperation::AddRandomEffect {
            effect: effect.to_string(),
            block: block.to_string(),
            variance: resolved.variance,
        }],
        record: MacroRecord {
            name: "add_effect".into(),
            arguments: json!({"effect": effect, "block": block}),
            resolved: json!({ effect: resolved }),
        },
    })
}

/// The variance the package `document` stores for `effect`.
fn stored_variance(document: &Value, effect: &str) -> Result<f64, String> {
    for block in document["scientific_model"]["random_effects"]
        .as_array()
        .into_iter()
        .flatten()
    {
        let position = block["effects"]
            .as_array()
            .into_iter()
            .flatten()
            .position(|e| e.as_str() == Some(effect));
        if let Some(i) = position {
            return block["covariance"][i][i].as_f64().ok_or_else(|| {
                format!(
                    "block `{}` declares no covariance matrix (it is declared by its Cholesky \
                     factor); a correlation is set where the variances are stored",
                    block["id"].as_str().unwrap_or("")
                )
            });
        }
    }
    Err(format!("the model declares no random effect `{effect}`"))
}

/// A covariance cell given as a correlation: the covariance `r sqrt(v_row v_column)` at the
/// variances the package stores now.
pub fn correlation(
    document: &Value,
    row: &str,
    column: &str,
    correlation: f64,
) -> Result<Expansion, String> {
    if row == column {
        return Err(format!(
            "`{row}` with itself has correlation one; a variance is set with `set-covariance \
             {row} {row} VALUE`"
        ));
    }
    if !(correlation.is_finite() && correlation.abs() < 1.0) {
        return Err(format!(
            "a correlation lies strictly between -1 and 1; found {correlation}"
        ));
    }
    let row_variance = stored_variance(document, row)?;
    let column_variance = stored_variance(document, column)?;
    let covariance = correlation * (row_variance * column_variance).sqrt();
    Ok(Expansion {
        operations: vec![TransformOperation::SetCovariance {
            row: row.to_string(),
            column: column.to_string(),
            value: covariance,
        }],
        record: MacroRecord {
            name: "set_correlation".into(),
            arguments: json!({"row": row, "column": column, "correlation": correlation}),
            resolved: json!({
                "covariance": covariance,
                "correlation": correlation,
                "variances": {row: row_variance, column: column_variance},
            }),
        },
    })
}

#[cfg(test)]
mod tests;
