//! Time-invariant declared covariates (issue #60, Stage 1).
//!
//! A covariate is data: it is resolved from a subject's own `EventKind::CovariateValue` records,
//! never from a prediction or a random effect, and — being subject-constant — carries no
//! derivative of its own (see `mantra_model::Expression::Covariate`'s doc comment). Two concerns
//! live here:
//!
//! - [`resolve_subject_covariates`] extracts the one already-validated value each declared
//!   covariate record carries for a subject (`mantra-data`'s `compile_records` already enforces
//!   "exactly one record per declared covariate", and each record's value against its
//!   declaration's numeric bounds — this function trusts that and just reads it off).
//! - [`validate_plan_against_declarations`] is the binding-time chokepoint a compiled plan and a
//!   loaded event document's declarations both need: model and data are separate artifacts, so
//!   `compile()` cannot check a `covariate` leaf's id against anything (mirrors
//!   `occasions::validate_rule_against_declarations`). It additionally requires `Forbidden`
//!   missingness for every covariate the plan actually reads — a covariate whose declaration
//!   admits missing states has no way to be branched on inside an individual-parameter expression
//!   yet (`select` isn't legal there; that's issue #187), so reading one directly is rejected by
//!   name rather than left to fail confusingly deep inside evaluation.

use std::collections::BTreeMap;

use mantra_data::{
    EventDeclarations, EventKind, MissingnessDeclaration, SeriesValue, SubjectEvents,
};
use mantra_model::{ExecutableModelPlan, SemanticId};
use mantra_types::{MantraError, Result};

/// The resolved declared covariate values of `subject`, keyed by covariate id. Trusts that
/// `mantra-data` already validated "exactly one record per declared covariate, each a finite
/// value inside its declared bounds" at population-compile time — this is a plain extraction, not
/// a re-validation.
pub fn resolve_subject_covariates(subject: &SubjectEvents) -> BTreeMap<SemanticId, f64> {
    subject
        .events
        .iter()
        .filter_map(|record| match &record.event {
            EventKind::CovariateValue {
                covariate,
                value: Some(SeriesValue::Number(value)),
                ..
            } => Some((SemanticId(covariate.clone()), *value)),
            _ => None,
        })
        .collect()
}

/// Checks every covariate id `plan` actually reads against `declarations`: it must name a
/// declared, time-invariant covariate (never a series — that's issue #60, Stage 2) with
/// `Forbidden` missingness. Mirrors `occasions::validate_rule_against_declarations`'s role for
/// occasion rules — the binding-time check `compile()` alone cannot make, since a covariate id is
/// data-bound, not part of the model.
pub fn validate_plan_against_declarations(
    plan: &ExecutableModelPlan,
    declarations: &EventDeclarations,
) -> Result<()> {
    for id in plan.covariate_ids() {
        let name = &id.0;
        match declarations.covariate(name) {
            Some(declaration) => {
                if declaration.missingness != MissingnessDeclaration::Forbidden {
                    return Err(MantraError::Validation(format!(
                        "covariate '{name}' is read by the model but declared with non-forbidden \
missingness; a model cannot yet branch on a missing covariate (issue #187), so reading one \
requires forbidden missingness"
                    )));
                }
            }
            None => {
                if declarations.series(name).is_some() {
                    return Err(MantraError::Validation(format!(
                        "covariate '{name}' is read by the model but only declared as an event \
series; a series-backed (time-varying) covariate is not yet supported (issue #60, Stage 2)"
                    )));
                }
                return Err(MantraError::Validation(format!(
                    "covariate '{name}' is read by the model but the event document declares no \
such covariate"
                )));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_data::{CovariateDeclaration, DeclaredValueType, EventRecord};
    use mantra_types::SubjectId;

    fn record(source_row: usize, event: EventKind) -> EventRecord {
        EventRecord {
            endpoint: None,
            subject: SubjectId("s1".into()),
            time: 0.0,
            order: None,
            source_row,
            event,
        }
    }

    fn covariate_value(id: &str, value: f64) -> EventKind {
        EventKind::CovariateValue {
            covariate: id.into(),
            value: Some(SeriesValue::Number(value)),
            missing: None,
        }
    }

    fn declaration(id: &str, missingness: MissingnessDeclaration) -> CovariateDeclaration {
        CovariateDeclaration {
            id: id.into(),
            value: DeclaredValueType::Numeric {
                unit: "kg".into(),
                lower: None,
                upper: None,
            },
            missingness,
        }
    }

    #[test]
    fn resolves_declared_covariate_values_and_ignores_other_records() {
        let subject = SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![
                record(0, covariate_value("wt", 70.5)),
                record(1, covariate_value("age", 42.0)),
                record(2, EventKind::Observation { value: 1.2 }),
                record(
                    3,
                    EventKind::SeriesEvent {
                        series: "occasion".into(),
                        value: Some(SeriesValue::Level("first".into())),
                        missing: None,
                    },
                ),
            ],
        };
        let resolved = resolve_subject_covariates(&subject);
        assert_eq!(
            resolved,
            BTreeMap::from([
                (SemanticId("wt".into()), 70.5),
                (SemanticId("age".into()), 42.0),
            ])
        );
    }

    #[test]
    fn resolves_no_covariates_for_a_subject_with_none() {
        let subject = SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![record(0, EventKind::Observation { value: 1.2 })],
        };
        assert!(resolve_subject_covariates(&subject).is_empty());
    }

    /// A minimal compiled plan whose sole individual parameter reads `covariate("WT")` — real
    /// enough to exercise `validate_plan_against_declarations` itself, not just the declaration
    /// lookup it wraps.
    fn covariate_reading_plan() -> ExecutableModelPlan {
        use mantra_model::{
            Endpoint, Expression, IndividualParameter, ObservationLikelihood, ParameterDomain,
            ParameterRole, PopulationParameter, PredictionSource, RandomEffectBlock,
            ScientificModel, StructuralComponent, Unit,
        };
        let model = ScientificModel {
            iov_lumped: Vec::new(),
            random_effect_transforms: Vec::new(),
            dose_values: None,
            id: SemanticId("M".into()),
            parameters: vec![
                PopulationParameter {
                    id: SemanticId("CL".into()),
                    value: 5.0,
                    unit: Unit::new("L/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("V".into()),
                    value: 20.0,
                    unit: Unit::new("L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("SIGMA_ADD".into()),
                    value: 1.0,
                    unit: Unit::new("ng/mL").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![RandomEffectBlock {
                level: Default::default(),
                id: SemanticId("OMEGA".into()),
                effects: vec![SemanticId("ETA_CL".into())],
                covariance: vec![vec![0.09]],
                same: Vec::new(),
            }],
            individual_parameters: vec![
                IndividualParameter {
                    id: SemanticId("CL_i".into()),
                    unit: Unit::new("L/h").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            Expression::Fixed {
                                id: SemanticId("CL".into()),
                            },
                            Expression::Covariate {
                                id: SemanticId("WT".into()),
                            },
                            Expression::Exp {
                                arg: Box::new(Expression::RandomEffect {
                                    id: SemanticId("ETA_CL".into()),
                                }),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: SemanticId("V_i".into()),
                    unit: Unit::new("L").unwrap(),
                    expression: Expression::Fixed {
                        id: SemanticId("V".into()),
                    },
                },
            ],
            components: vec![StructuralComponent::OneCompartmentLinear {
                id: SemanticId("PK".into()),
                administration: mantra_model::AdministrationRoute::IvBolus,
                clearance: SemanticId("CL_i".into()),
                volume: SemanticId("V_i".into()),
                absorption_rate: None,
                initial_state: BTreeMap::new(),
            }],
            endpoints: vec![Endpoint {
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::CentralConcentration,
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: SemanticId("SIGMA_ADD".into()),
                },
            }],
        };
        model.compile().unwrap()
    }

    #[test]
    fn validation_accepts_a_declared_forbidden_numeric_covariate() {
        let plan = covariate_reading_plan();
        let declarations = EventDeclarations {
            series: Vec::new(),
            dose_tags: Vec::new(),
            summary_statistics: Vec::new(),
            covariates: vec![declaration("WT", MissingnessDeclaration::Forbidden)],
        };
        assert!(validate_plan_against_declarations(&plan, &declarations).is_ok());
    }

    #[test]
    fn validation_rejects_an_undeclared_covariate() {
        let plan = covariate_reading_plan();
        let declarations = EventDeclarations::default();
        let error = validate_plan_against_declarations(&plan, &declarations)
            .unwrap_err()
            .to_string();
        assert!(error.contains("declares no such covariate"), "{error}");
    }

    #[test]
    fn validation_rejects_non_forbidden_missingness() {
        let plan = covariate_reading_plan();
        let declarations = EventDeclarations {
            series: Vec::new(),
            dose_tags: Vec::new(),
            summary_statistics: Vec::new(),
            covariates: vec![declaration(
                "WT",
                MissingnessDeclaration::ExplicitStates {
                    states: vec!["not_measured".into()],
                },
            )],
        };
        let error = validate_plan_against_declarations(&plan, &declarations)
            .unwrap_err()
            .to_string();
        assert!(error.contains("non-forbidden missingness"), "{error}");
    }

    #[test]
    fn validation_rejects_a_series_backed_covariate_as_not_yet_supported() {
        use mantra_data::{DeclaredValueType as DVT, SeriesDeclaration};
        let plan = covariate_reading_plan();
        let declarations = EventDeclarations {
            series: vec![SeriesDeclaration {
                id: "WT".into(),
                value: DVT::Numeric {
                    unit: "kg".into(),
                    lower: None,
                    upper: None,
                },
                missingness: MissingnessDeclaration::Forbidden,
            }],
            dose_tags: Vec::new(),
            summary_statistics: Vec::new(),
            covariates: Vec::new(),
        };
        let error = validate_plan_against_declarations(&plan, &declarations)
            .unwrap_err()
            .to_string();
        assert!(error.contains("Stage 2"), "{error}");
    }

    /// End-to-end: `simulate_subject` (the production entry point `mantra simulate` uses)
    /// resolves the subject's own declared covariate value and produces a prediction scaled
    /// accordingly — not just that the lower-level plumbing type-checks (issue #60, Stage 1).
    #[test]
    fn simulate_subject_resolves_and_scales_by_the_subjects_own_covariate() {
        let plan = covariate_reading_plan();
        let dose = record(
            0,
            EventKind::Dose {
                administration: mantra_data::DoseAdministration::Iv,
                amount: Some(100.0),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: BTreeMap::new(),
            },
        );
        let observation = EventRecord {
            time: 1.0,
            source_row: 1,
            endpoint: None,
            ..record(1, EventKind::Observation { value: 0.0 })
        };
        let light = SubjectEvents {
            subject: SubjectId("light".into()),
            events: vec![
                dose.clone(),
                observation.clone(),
                record(2, covariate_value("WT", 50.0)),
            ],
        };
        let heavy = SubjectEvents {
            subject: SubjectId("heavy".into()),
            events: vec![dose, observation, record(2, covariate_value("WT", 100.0))],
        };
        let generic_ode_solver = mantra_model::GenericOdeSolverPolicy::default();
        let light_predictions =
            crate::simulate_subject(&plan, &light, &[0.0], generic_ode_solver).unwrap();
        let heavy_predictions =
            crate::simulate_subject(&plan, &heavy, &[0.0], generic_ode_solver).unwrap();
        assert_eq!(light_predictions.len(), 1);
        assert_eq!(heavy_predictions.len(), 1);
        // CL doubles with WT, so the heavier subject clears the same dose faster: a lower
        // concentration at the same observation time. A wrong implementation that resolved no
        // covariate (or the same value for both) would make these predictions identical.
        assert!(
            heavy_predictions[0].prediction < light_predictions[0].prediction,
            "light={}, heavy={}",
            light_predictions[0].prediction,
            heavy_predictions[0].prediction
        );
    }
}
