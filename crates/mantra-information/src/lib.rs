//! Explicitly typed information operators.

use mantra_data::SegmentedPopulation;
use mantra_engine::simulate_subject;
use mantra_model::{ResidualError, ScientificModel};
use mantra_types::{MantraError, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InformationKind {
    IndividualExpectedFimAtEtaZero,
    ConditionalGaussNewton,
    PopulationObservedHessian,
    SubjectScoreOuterProduct,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InformationMatrix {
    pub kind: InformationKind,
    pub parameters: Vec<String>,
    pub chart: String,
    pub expectation: String,
    pub random_effect_treatment: String,
    pub regularization: f64,
    pub values: Vec<Vec<f64>>,
}

fn with_log_fixed(model: &ScientificModel, coordinates: &[f64]) -> Result<ScientificModel> {
    let expected = if model.parameters.ka.is_some() { 3 } else { 2 };
    if coordinates.len() != expected {
        return Err(MantraError::Validation(
            "fixed-effect coordinate dimension mismatch".into(),
        ));
    }
    let mut updated = model.clone();
    updated.parameters.cl = coordinates[0].exp();
    updated.parameters.v = coordinates[1].exp();
    if expected == 3 {
        updated.parameters.ka = Some(coordinates[2].exp());
    }
    updated.validate()?;
    Ok(updated)
}

pub fn fixed_log_coordinates(model: &ScientificModel) -> Vec<f64> {
    let mut values = vec![model.parameters.cl.ln(), model.parameters.v.ln()];
    if let Some(ka) = model.parameters.ka {
        values.push(ka.ln());
    }
    values
}

fn fisher_weight(error: &ResidualError, prediction: f64) -> f64 {
    match error {
        ResidualError::LogNormal { sigma_log } => 1.0 / (sigma_log * prediction.max(1e-12)).powi(2),
        ResidualError::Additive { sigma_add } => 1.0 / sigma_add.powi(2),
        ResidualError::Proportional { sigma_prop } => {
            let variance = (sigma_prop * prediction).powi(2).max(1e-24);
            let derivative = 2.0 * sigma_prop.powi(2) * prediction;
            1.0 / variance + 0.5 * (derivative / variance).powi(2)
        }
        ResidualError::Combined {
            sigma_add,
            sigma_prop,
        } => {
            let variance = sigma_add.powi(2) + (sigma_prop * prediction).powi(2);
            let derivative = 2.0 * sigma_prop.powi(2) * prediction;
            1.0 / variance + 0.5 * (derivative / variance).powi(2)
        }
    }
}

pub fn expected_fim_eta_zero(
    model: &ScientificModel,
    population: &SegmentedPopulation,
    step: f64,
) -> Result<InformationMatrix> {
    if !step.is_finite() || step <= 0.0 {
        return Err(MantraError::Validation(
            "finite-difference step must be positive".into(),
        ));
    }
    let coordinates = fixed_log_coordinates(model);
    let p = coordinates.len();
    let mut values = vec![vec![0.0; p]; p];
    for subject in &population.subjects {
        let base = simulate_subject(model, subject, &vec![0.0; model.parameters.eta_dimension()])?;
        let mut jacobian = vec![vec![0.0; p]; base.len()];
        for parameter in 0..p {
            let mut plus = coordinates.clone();
            let mut minus = coordinates.clone();
            plus[parameter] += step;
            minus[parameter] -= step;
            let plus_model = with_log_fixed(model, &plus)?;
            let minus_model = with_log_fixed(model, &minus)?;
            let plus_predictions = simulate_subject(
                &plus_model,
                subject,
                &vec![0.0; model.parameters.eta_dimension()],
            )?;
            let minus_predictions = simulate_subject(
                &minus_model,
                subject,
                &vec![0.0; model.parameters.eta_dimension()],
            )?;
            for row in 0..base.len() {
                jacobian[row][parameter] = (plus_predictions[row].prediction
                    - minus_predictions[row].prediction)
                    / (2.0 * step);
            }
        }
        for row in 0..base.len() {
            if base[row].observation.is_none() && base[row].lloq.is_none() {
                continue;
            }
            let weight = fisher_weight(&model.parameters.residual, base[row].prediction);
            for i in 0..p {
                for j in 0..p {
                    values[i][j] += weight * jacobian[row][i] * jacobian[row][j];
                }
            }
        }
    }
    let parameters = if p == 3 {
        vec!["log_CL".into(), "log_V".into(), "log_Ka".into()]
    } else {
        vec!["log_CL".into(), "log_V".into()]
    };
    Ok(InformationMatrix {
        kind: InformationKind::IndividualExpectedFimAtEtaZero,
        parameters,
        chart: "log-positive".into(),
        expectation: "observation model at eta=0".into(),
        random_effect_treatment: "conditional point eta=0; no marginalization".into(),
        regularization: 0.0,
        values,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_data::{compile_events, EventKind, EventRecord};
    use mantra_model::{AdministrationRoute, PopulationParameters};
    use mantra_types::{SemanticId, SubjectId, Unit};

    #[test]
    fn expected_information_is_symmetric_nonnegative() {
        let model = ScientificModel {
            id: SemanticId("iv".into()),
            route: AdministrationRoute::IvBolus,
            parameters: PopulationParameters {
                cl: 4.0,
                v: 20.0,
                ka: None,
                omega: vec![vec![0.1, 0.0], vec![0.0, 0.1]],
                residual: ResidualError::Additive { sigma_add: 0.1 },
            },
            amount_unit: Unit::new("mg").unwrap(),
            time_unit: Unit::new("h").unwrap(),
            concentration_unit: Unit::new("mg/L").unwrap(),
        };
        let mut records = vec![EventRecord {
            subject: SubjectId("s".into()),
            time: 0.0,
            order: None,
            source_row: 0,
            event: EventKind::BolusDose { amount: 100.0 },
        }];
        for (i, time) in [0.5, 1.0, 2.0, 4.0, 8.0].into_iter().enumerate() {
            records.push(EventRecord {
                subject: SubjectId("s".into()),
                time,
                order: None,
                source_row: i + 1,
                event: EventKind::Observation { value: 1.0 },
            });
        }
        let pop = compile_events(&records).unwrap();
        let fim = expected_fim_eta_zero(&model, &pop, 1e-5).unwrap();
        assert!((fim.values[0][1] - fim.values[1][0]).abs() < 1e-12);
        assert!(fim.values[0][0] > 0.0 && fim.values[1][1] > 0.0);
        assert!(fim.values[0][0] * fim.values[1][1] - fim.values[0][1].powi(2) > 0.0);
    }
}
