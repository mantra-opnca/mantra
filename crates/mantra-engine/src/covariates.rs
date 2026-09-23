//! Declared covariates: time-invariant (issue #60, Stage 1) and series-backed / time-varying
//! (issue #60, Stage 2).
//!
//! A covariate is data: it is resolved from a subject's own declared records, never from a
//! prediction or a random effect, and — at any single evaluation point — carries no derivative of
//! its own (see `mantra_model::Expression::Covariate`'s doc comment). Concerns live here:
//!
//! - [`resolve_subject_covariates`] extracts the one already-validated value each declared
//!   time-invariant covariate record carries for a subject (`mantra-data`'s `compile_records`
//!   already enforces "exactly one record per declared covariate", and each record's value
//!   against its declaration's numeric bounds — this function trusts that and just reads it off).
//! - [`resolve_subject_series_covariate`] extracts a series-backed covariate's ordered sequence of
//!   declared changes for a subject (Stage 2) — the breakpoints a per-segment kernel evaluator
//!   must stop at and re-read, generalizing `occasions::build_subject_schedule`'s `in_force` scan
//!   from occasion-trigger points to arbitrary evaluation times.
//! - [`classify_plan_covariates`] and [`validate_plan_against_declarations`] are the binding-time
//!   chokepoint a compiled plan and a loaded event document's declarations both need: model and
//!   data are separate artifacts, so `compile()` cannot check a `covariate` leaf's id against
//!   anything (mirrors `occasions::validate_rule_against_declarations`). Every covariate the plan
//!   reads must resolve to either a declared time-invariant covariate or a declared **numeric**
//!   event series, each with `Forbidden` missingness — a covariate whose declaration admits
//!   missing states, or a series declared `Marker`/`Categorical`, has no way to be branched on
//!   inside an individual-parameter expression yet (`select` isn't legal there; that's issue
//!   #187), so reading one directly is rejected by name rather than left to fail confusingly deep
//!   inside evaluation. A series-backed classification additionally routes through
//!   `ExecutableModelPlan::series_scoped_parameters_for`, which rejects a series-backed covariate
//!   read from a context this landing's engine does not re-evaluate per solver segment (a
//!   likelihood expression, a `dose_values` source, an `initial_state` source, or an unsupported
//!   kernel kind).

use std::collections::{BTreeMap, BTreeSet};

use mantra_data::{
    DeclaredValueType, EventDeclarations, EventKind, MissingnessDeclaration, SeriesValue,
    SubjectEvents,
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

/// One resolved change point for a series-backed covariate (issue #60, Stage 2): the compiled
/// record order key and the new value in force from that point on.
#[derive(Debug, Clone, PartialEq)]
pub struct CovariateChangePoint {
    pub time: f64,
    pub order: Option<i32>,
    pub source_row: usize,
    pub value: f64,
}

/// The ordered sequence of a subject's declared values for series `series_id` (issue #60, Stage
/// 2) — the covariate analogue of `occasions::build_subject_schedule`'s `in_force` scan,
/// generalized from occasion-trigger points to arbitrary evaluation times: every declared value
/// change is a breakpoint a per-segment kernel evaluator must stop at and re-read. Trusts
/// `mantra-data`'s own record-level series validation (numeric, in bounds) the same way
/// `resolve_subject_covariates` trusts covariate-record validation. Errors if the subject carries
/// no record for `series_id` at all: a series-backed covariate has no step-forward value to start
/// from without at least one declared occurrence.
pub fn resolve_subject_series_covariate(
    subject: &SubjectEvents,
    series_id: &str,
) -> Result<Vec<CovariateChangePoint>> {
    let changes: Vec<CovariateChangePoint> = subject
        .events
        .iter()
        .filter_map(|record| match &record.event {
            EventKind::SeriesEvent {
                series,
                value: Some(SeriesValue::Number(value)),
                ..
            } if series == series_id => Some(CovariateChangePoint {
                time: record.time,
                order: record.order,
                source_row: record.source_row,
                value: *value,
            }),
            _ => None,
        })
        .collect();
    if changes.is_empty() {
        return Err(MantraError::Validation(format!(
            "subject {} has no declared value for series-backed covariate series '{series_id}'; \
a series-backed covariate needs at least one declared occurrence to resolve from",
            subject.subject.0
        )));
    }
    Ok(changes)
}

/// One resolved series-covariate breakpoint in a subject's compiled record order (issue #60,
/// Stage 2): at `(time, order, source_row)`, covariate `id` changes to `value`.
#[derive(Debug, Clone, PartialEq)]
pub struct SeriesCovariateBreakpoint {
    pub time: f64,
    pub order: Option<i32>,
    pub source_row: usize,
    pub id: SemanticId,
    pub value: f64,
}

/// Merges every series-backed covariate `plan` reads (`plan.series_backed_covariates`) into one
/// time-ordered breakpoint queue for `subject` (issue #60, Stage 2) — the per-segment kernel
/// evaluators' single source of "where does a solver segment need to stop and re-read a
/// covariate". Empty when the plan reads no series-backed covariate — a provable no-op for every
/// existing caller, matching every other Stage 1/2 field's empty-is-inert precedent.
pub fn merged_series_breakpoints(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> Result<Vec<SeriesCovariateBreakpoint>> {
    let mut breakpoints = Vec::new();
    for (id, series) in &plan.series_backed_covariates {
        for change in resolve_subject_series_covariate(subject, series)? {
            breakpoints.push(SeriesCovariateBreakpoint {
                time: change.time,
                order: change.order,
                source_row: change.source_row,
                id: id.clone(),
                value: change.value,
            });
        }
    }
    breakpoints.sort_by(|a, b| {
        a.time
            .partial_cmp(&b.time)
            .expect("record times are finite")
            .then(a.order.cmp(&b.order))
            .then(a.source_row.cmp(&b.source_row))
    });
    Ok(breakpoints)
}

/// How a covariate id the plan reads resolves against the event document's declarations (issue
/// #60): a declared time-invariant covariate (Stage 1), or a declared numeric event series (Stage
/// 2), naming which series.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CovariateBinding {
    TimeInvariant,
    SeriesBacked { series: String },
}

/// Checks every covariate id `plan` actually reads against `declarations` and classifies how each
/// resolves (issue #60): a declared, time-invariant covariate (Stage 1) with `Forbidden`
/// missingness, or a declared **numeric** event series (Stage 2 — `Marker`/`Categorical` rejected,
/// since neither has a legal expression use yet, issue #187) also with `Forbidden` missingness.
/// Mirrors `occasions::validate_rule_against_declarations`'s role for occasion rules — the
/// binding-time check `compile()` alone cannot make, since a covariate id is data-bound, not part
/// of the model. Does not itself check *where* a series-backed id is legal to read — see
/// `validate_plan_against_declarations`.
pub fn classify_plan_covariates(
    plan: &ExecutableModelPlan,
    declarations: &EventDeclarations,
) -> Result<BTreeMap<SemanticId, CovariateBinding>> {
    let mut classification = BTreeMap::new();
    for id in plan.covariate_ids() {
        let name = id.0.clone();
        match declarations.covariate(&name) {
            Some(declaration) => {
                if declaration.missingness != MissingnessDeclaration::Forbidden {
                    return Err(MantraError::Validation(format!(
                        "covariate '{name}' is read by the model but declared with non-forbidden \
missingness; a model cannot yet branch on a missing covariate (issue #187), so reading one \
requires forbidden missingness"
                    )));
                }
                classification.insert(id, CovariateBinding::TimeInvariant);
            }
            None => match declarations.series(&name) {
                Some(declaration) => {
                    if !matches!(declaration.value, DeclaredValueType::Numeric { .. }) {
                        return Err(MantraError::Validation(format!(
                            "covariate '{name}' is read by the model but its declared series is \
not numeric; a series-backed covariate must be a numeric series (marker/categorical series have \
no legal expression use yet, issue #187)"
                        )));
                    }
                    if declaration.missingness != MissingnessDeclaration::Forbidden {
                        return Err(MantraError::Validation(format!(
                            "covariate '{name}' is read by the model but its declared series \
admits missing states; a model cannot yet branch on a missing covariate (issue #187), so reading \
one requires forbidden missingness"
                        )));
                    }
                    classification.insert(
                        id,
                        CovariateBinding::SeriesBacked {
                            series: name.clone(),
                        },
                    );
                }
                None => {
                    return Err(MantraError::Validation(format!(
                        "covariate '{name}' is read by the model but the event document declares \
no such covariate or series"
                    )));
                }
            },
        }
    }
    Ok(classification)
}

/// Classifies every covariate id `plan` reads (see [`classify_plan_covariates`]) and additionally
/// checks that every series-backed one is only read from a context this landing's engine
/// re-evaluates per solver segment (`ExecutableModelPlan::series_scoped_parameters_for`).
pub fn validate_plan_against_declarations(
    plan: &ExecutableModelPlan,
    declarations: &EventDeclarations,
) -> Result<()> {
    let classification = classify_plan_covariates(plan, declarations)?;
    let series_backed: BTreeSet<SemanticId> = classification
        .iter()
        .filter(|(_, binding)| matches!(binding, CovariateBinding::SeriesBacked { .. }))
        .map(|(id, _)| id.clone())
        .collect();
    plan.series_scoped_parameters_for(&series_backed)?;
    Ok(())
}

/// Classifies every covariate id `plan` reads against `declarations` (see
/// [`classify_plan_covariates`]), validates every series-backed one the same way
/// [`validate_plan_against_declarations`] does, and returns `plan` with
/// `series_backed_covariates` populated — the single chokepoint any caller that combines a
/// freshly compiled plan with a population's declarations should go through, rather than
/// hand-rolling classification + `ExecutableModelPlan::with_series_backed_covariates` itself.
///
/// This exists because that hand-rolled sequence was found missing from a *second* compile site
/// (issue #60, Stage 2 follow-up): `mantra_cli`'s own `compile_checked` was the only caller doing
/// it, but `mantra_fit::estimate_parameter_uncertainty` also recompiles a plan from the fitted
/// package (to evaluate at the fitted point) and must reclassify covariates against the same
/// population before any of that plan's series-backed-covariate-aware evaluators can resolve
/// anything — without this, a model with a series-backed covariate fits fine but its
/// `--uncertainty-draws`/`--uncertainty-request` pass fails with "unresolved fixed parameter or
/// covariate", since the recompiled plan's `series_backed_covariates` was silently left empty.
/// Every future caller that recompiles a plan from a package + population pair should use this
/// instead of repeating the classify-then-bind sequence by hand.
pub fn bind_series_backed_covariates(
    plan: ExecutableModelPlan,
    declarations: &EventDeclarations,
) -> Result<ExecutableModelPlan> {
    let classification = classify_plan_covariates(&plan, declarations)?;
    let series_backed: BTreeMap<SemanticId, String> = classification
        .into_iter()
        .filter_map(|(id, binding)| match binding {
            CovariateBinding::SeriesBacked { series } => Some((id, series)),
            CovariateBinding::TimeInvariant => None,
        })
        .collect();
    plan.series_scoped_parameters_for(&series_backed.keys().cloned().collect())?;
    plan.with_series_backed_covariates(&series_backed)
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

    fn numeric_series(
        id: &str,
        missingness: MissingnessDeclaration,
    ) -> mantra_data::SeriesDeclaration {
        mantra_data::SeriesDeclaration {
            id: id.into(),
            value: DeclaredValueType::Numeric {
                unit: "kg".into(),
                lower: None,
                upper: None,
            },
            missingness,
        }
    }

    /// A series-backed covariate (issue #60, Stage 2) read directly by a structural individual
    /// parameter (`CL_i`, `OneCompartmentLinear` kernel) is legal: `covariate_reading_plan`'s
    /// kernel is one of the two supported analytical kernels and `CL_i` feeds no dose_values/
    /// initial_state/likelihood context.
    #[test]
    fn validation_accepts_a_series_backed_numeric_covariate() {
        let plan = covariate_reading_plan();
        let declarations = EventDeclarations {
            series: vec![numeric_series("WT", MissingnessDeclaration::Forbidden)],
            dose_tags: Vec::new(),
            summary_statistics: Vec::new(),
            covariates: Vec::new(),
        };
        assert!(validate_plan_against_declarations(&plan, &declarations).is_ok());
        let classification = classify_plan_covariates(&plan, &declarations).unwrap();
        assert_eq!(
            classification.get(&SemanticId("WT".into())),
            Some(&CovariateBinding::SeriesBacked {
                series: "WT".into()
            })
        );
    }

    #[test]
    fn validation_rejects_a_marker_series_covariate() {
        let plan = covariate_reading_plan();
        let declarations = EventDeclarations {
            series: vec![mantra_data::SeriesDeclaration {
                id: "WT".into(),
                value: DeclaredValueType::Marker,
                missingness: MissingnessDeclaration::Forbidden,
            }],
            dose_tags: Vec::new(),
            summary_statistics: Vec::new(),
            covariates: Vec::new(),
        };
        let error = validate_plan_against_declarations(&plan, &declarations)
            .unwrap_err()
            .to_string();
        assert!(error.contains("not numeric"), "{error}");
    }

    #[test]
    fn validation_rejects_a_categorical_series_covariate() {
        let plan = covariate_reading_plan();
        let declarations = EventDeclarations {
            series: vec![mantra_data::SeriesDeclaration {
                id: "WT".into(),
                value: DeclaredValueType::Categorical {
                    levels: vec!["low".into(), "high".into()],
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
        assert!(error.contains("not numeric"), "{error}");
    }

    #[test]
    fn validation_rejects_a_series_covariate_with_non_forbidden_missingness() {
        let plan = covariate_reading_plan();
        let declarations = EventDeclarations {
            series: vec![numeric_series(
                "WT",
                MissingnessDeclaration::ExplicitStates {
                    states: vec!["not_measured".into()],
                },
            )],
            dose_tags: Vec::new(),
            summary_statistics: Vec::new(),
            covariates: Vec::new(),
        };
        let error = validate_plan_against_declarations(&plan, &declarations)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("non-forbidden missingness") || error.contains("admits missing states"),
            "{error}"
        );
    }

    /// Fails under: the resolver not tracking (time, order, source_row) or silently returning
    /// the wrong ordering, and under an implementation that reads only the *last* record instead
    /// of the full step schedule.
    #[test]
    fn resolves_a_series_backed_covariates_ordered_change_points() {
        let subject = SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![
                record(
                    0,
                    EventKind::SeriesEvent {
                        series: "WT".into(),
                        value: Some(SeriesValue::Number(50.0)),
                        missing: None,
                    },
                ),
                record(1, EventKind::Observation { value: 1.0 }),
                EventRecord {
                    time: 1.0,
                    source_row: 2,
                    ..record(
                        2,
                        EventKind::SeriesEvent {
                            series: "WT".into(),
                            value: Some(SeriesValue::Number(70.0)),
                            missing: None,
                        },
                    )
                },
            ],
        };
        let changes = resolve_subject_series_covariate(&subject, "WT").unwrap();
        assert_eq!(changes.len(), 2);
        assert_eq!(changes[0].value, 50.0);
        assert_eq!(changes[0].time, 0.0);
        assert_eq!(changes[1].value, 70.0);
        assert_eq!(changes[1].time, 1.0);
    }

    #[test]
    fn resolving_a_series_with_no_declared_occurrence_is_an_explicit_error() {
        let subject = SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![record(0, EventKind::Observation { value: 1.0 })],
        };
        let error = resolve_subject_series_covariate(&subject, "WT")
            .unwrap_err()
            .to_string();
        assert!(error.contains("no declared value"), "{error}");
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

    /// Fails under: an implementation that only reads `plan.series_backed_covariates` for one id,
    /// or that fails to merge two different series-backed covariates' breakpoints into a single
    /// time-ordered queue.
    #[test]
    fn merges_two_series_backed_covariates_breakpoints_in_time_order() {
        let mut plan = covariate_reading_plan();
        plan.series_backed_covariates = BTreeMap::from([
            (SemanticId("WT".into()), "WT_SERIES".into()),
            (SemanticId("EGFR".into()), "EGFR_SERIES".into()),
        ]);
        let subject = SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![
                record(
                    0,
                    EventKind::SeriesEvent {
                        series: "WT_SERIES".into(),
                        value: Some(SeriesValue::Number(50.0)),
                        missing: None,
                    },
                ),
                record(
                    1,
                    EventKind::SeriesEvent {
                        series: "EGFR_SERIES".into(),
                        value: Some(SeriesValue::Number(90.0)),
                        missing: None,
                    },
                ),
                EventRecord {
                    time: 1.0,
                    source_row: 2,
                    ..record(
                        2,
                        EventKind::SeriesEvent {
                            series: "WT_SERIES".into(),
                            value: Some(SeriesValue::Number(70.0)),
                            missing: None,
                        },
                    )
                },
                EventRecord {
                    time: 0.5,
                    source_row: 3,
                    ..record(
                        3,
                        EventKind::SeriesEvent {
                            series: "EGFR_SERIES".into(),
                            value: Some(SeriesValue::Number(60.0)),
                            missing: None,
                        },
                    )
                },
            ],
        };
        let breakpoints = merged_series_breakpoints(&plan, &subject).unwrap();
        let times: Vec<f64> = breakpoints.iter().map(|bp| bp.time).collect();
        assert_eq!(times, vec![0.0, 0.0, 0.5, 1.0]);
        let ids: Vec<&str> = breakpoints.iter().map(|bp| bp.id.0.as_str()).collect();
        assert_eq!(ids, vec!["WT", "EGFR", "EGFR", "WT"]);
    }
}
