//! Explicitly typed information operators.

use mantra_data::{EventKind, SegmentedPopulation};
use mantra_engine::simulate_subject;
use mantra_model::{ResidualError, ScientificModel};
use mantra_types::{MantraError, Result, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum InformationKind {
    IndividualExpectedFimAtEtaZero,
    ConditionalGaussNewton,
    PopulationObservedHessian,
    SubjectScoreOuterProduct,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InformationMatrix {
    pub kind: InformationKind,
    pub parameters: Vec<String>,
    pub chart: String,
    pub expectation: String,
    pub random_effect_treatment: String,
    pub observation_model: String,
    pub censoring_treatment: String,
    pub missing_treatment: String,
    pub regularization: f64,
    pub values: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectInformationContribution {
    pub subject: SubjectId,
    pub values: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RecordInformationContribution {
    pub subject: SubjectId,
    pub source_row: usize,
    pub time: f64,
    pub record_state: String,
    pub included: bool,
    pub treatment: String,
    pub values: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InformationDecomposition {
    pub information: InformationMatrix,
    pub subjects: Vec<SubjectInformationContribution>,
    pub records: Vec<RecordInformationContribution>,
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

fn observation_model_name(error: &ResidualError) -> &'static str {
    match error {
        ResidualError::Additive { .. } => "continuous_additive_normal",
        ResidualError::Proportional { .. } => "continuous_proportional_normal",
        ResidualError::Combined { .. } => "continuous_combined_normal",
        ResidualError::LogNormal { .. } => "continuous_lognormal",
    }
}

pub fn expected_fim_eta_zero(
    model: &ScientificModel,
    population: &SegmentedPopulation,
    step: f64,
) -> Result<InformationMatrix> {
    Ok(expected_fim_eta_zero_decomposition(model, population, step)?.information)
}

fn zero_matrix(dimension: usize) -> Vec<Vec<f64>> {
    vec![vec![0.0; dimension]; dimension]
}

fn add_matrix(target: &mut [Vec<f64>], contribution: &[Vec<f64>]) {
    for (target_row, contribution_row) in target.iter_mut().zip(contribution) {
        for (target_value, contribution_value) in target_row.iter_mut().zip(contribution_row) {
            *target_value += contribution_value;
        }
    }
}

pub fn expected_fim_eta_zero_decomposition(
    model: &ScientificModel,
    population: &SegmentedPopulation,
    step: f64,
) -> Result<InformationDecomposition> {
    if !step.is_finite() || step <= 0.0 {
        return Err(MantraError::Validation(
            "finite-difference step must be positive".into(),
        ));
    }
    let coordinates = fixed_log_coordinates(model);
    let p = coordinates.len();
    let mut values = zero_matrix(p);
    let mut subject_contributions = Vec::with_capacity(population.subjects.len());
    let mut record_contributions = Vec::with_capacity(population.total_records);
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
        let mut subject_values = zero_matrix(p);
        for record in &subject.events {
            let mut record_values = zero_matrix(p);
            let (record_state, included, treatment) = match record.event {
                EventKind::Observation { .. } => (
                    "observed",
                    true,
                    "continuous-outcome expected-information contribution",
                ),
                EventKind::CensoredObservation { .. } => (
                    "censored",
                    true,
                    "uncensored continuous-outcome design approximation; LLOQ ignored",
                ),
                EventKind::MissingObservation => {
                    ("missing", false, "excluded from expected information")
                }
                EventKind::BolusDose { .. } => (
                    "bolus_dose",
                    false,
                    "zero direct contribution; affects downstream predictions",
                ),
                EventKind::OralDose { .. } => (
                    "oral_dose",
                    false,
                    "zero direct contribution; affects downstream predictions",
                ),
                EventKind::InfusionStart { .. } => (
                    "infusion_start",
                    false,
                    "zero direct contribution; affects downstream predictions",
                ),
                EventKind::InfusionStop { .. } => (
                    "infusion_stop",
                    false,
                    "zero direct contribution; affects downstream predictions",
                ),
            };
            if included {
                let row = base
                    .iter()
                    .position(|prediction| prediction.source_row == record.source_row)
                    .ok_or_else(|| {
                        MantraError::Numerical(format!(
                            "missing prediction for included source row {}",
                            record.source_row
                        ))
                    })?;
                let weight = fisher_weight(&model.parameters.residual, base[row].prediction);
                for i in 0..p {
                    for j in 0..p {
                        record_values[i][j] = weight * jacobian[row][i] * jacobian[row][j];
                    }
                }
                add_matrix(&mut subject_values, &record_values);
                // Preserve the aggregate operator's established record-order reduction.
                add_matrix(&mut values, &record_values);
            }
            record_contributions.push(RecordInformationContribution {
                subject: subject.subject.clone(),
                source_row: record.source_row,
                time: record.time,
                record_state: record_state.into(),
                included,
                treatment: treatment.into(),
                values: record_values,
            });
        }
        subject_contributions.push(SubjectInformationContribution {
            subject: subject.subject.clone(),
            values: subject_values,
        });
    }
    let parameters = if p == 3 {
        vec!["log_CL".into(), "log_V".into(), "log_Ka".into()]
    } else {
        vec!["log_CL".into(), "log_V".into()]
    };
    Ok(InformationDecomposition {
        information: InformationMatrix {
            kind: InformationKind::IndividualExpectedFimAtEtaZero,
            parameters,
            chart: "log-positive".into(),
            expectation: "continuous observation model at eta=0".into(),
            random_effect_treatment: "conditional point eta=0; no marginalization".into(),
            observation_model: observation_model_name(&model.parameters.residual).into(),
            censoring_treatment:
                "sampling time retained; LLOQ ignored under uncensored continuous-outcome design approximation"
                    .into(),
            missing_treatment: "excluded with explicit zero contribution".into(),
            regularization: 0.0,
            values,
        },
        subjects: subject_contributions,
        records: record_contributions,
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

    #[test]
    fn decomposition_accounts_for_distinct_record_states_and_recomposes() {
        let model = ScientificModel {
            id: SemanticId("iv-decomposition".into()),
            route: AdministrationRoute::IvBolus,
            parameters: PopulationParameters {
                cl: 4.0,
                v: 20.0,
                ka: None,
                omega: vec![vec![0.1, 0.0], vec![0.0, 0.1]],
                residual: ResidualError::Additive { sigma_add: 0.2 },
            },
            amount_unit: Unit::new("mg").unwrap(),
            time_unit: Unit::new("h").unwrap(),
            concentration_unit: Unit::new("mg/L").unwrap(),
        };
        let records = vec![
            EventRecord {
                subject: SubjectId("s".into()),
                time: 0.0,
                order: None,
                source_row: 0,
                event: EventKind::BolusDose { amount: 100.0 },
            },
            EventRecord {
                subject: SubjectId("s".into()),
                time: 1.0,
                order: None,
                source_row: 1,
                event: EventKind::Observation { value: 4.0 },
            },
            EventRecord {
                subject: SubjectId("s".into()),
                time: 2.0,
                order: None,
                source_row: 2,
                event: EventKind::CensoredObservation { lloq: 0.1 },
            },
            EventRecord {
                subject: SubjectId("s".into()),
                time: 3.0,
                order: None,
                source_row: 3,
                event: EventKind::MissingObservation,
            },
        ];
        let population = compile_events(&records).unwrap();
        let result = expected_fim_eta_zero_decomposition(&model, &population, 1e-5).unwrap();
        assert_eq!(result.records.len(), records.len());
        assert_eq!(result.records[0].record_state, "bolus_dose");
        assert!(!result.records[0].included);
        assert_eq!(result.records[1].record_state, "observed");
        assert!(result.records[1].included);
        assert_eq!(result.records[2].record_state, "censored");
        assert!(result.records[2].included);
        assert!(result.records[2].treatment.contains("LLOQ ignored"));
        assert_eq!(result.records[3].record_state, "missing");
        assert!(!result.records[3].included);
        for i in 0..2 {
            for j in 0..2 {
                let record_sum: f64 = result.records.iter().map(|row| row.values[i][j]).sum();
                assert!((record_sum - result.information.values[i][j]).abs() < 1e-12);
                assert!(
                    (result.subjects[0].values[i][j] - result.information.values[i][j]).abs()
                        < 1e-12
                );
            }
        }
    }
}
