//! The paired counterfactual scenarios of an MIE analysis (issue #237).
//!
//! One template event document, two scenarios: every record of the formulation series set to the
//! test or the reference level, every record of the period series and the sequence covariate set
//! to their reference levels, and nothing else changed. The two therefore differ by the
//! formulation alone, so the GMR's estimand holds the period and sequence effects at their neutral
//! levels while their fitted uncertainty stays in each parameter draw.

use mantra_data::{CanonicalEventDocument, EventKind, SegmentedPopulation, SeriesValue};
use mantra_types::{MantraError, Result};

use crate::mie_be::request::{Formulation, MieBeRequest};

/// The test and reference scenarios, subject by subject in the template's order.
#[derive(Debug, Clone)]
pub struct Counterfactuals {
    pub test: SegmentedPopulation,
    pub reference: SegmentedPopulation,
}

impl Counterfactuals {
    pub fn of(&self, formulation: Formulation) -> &SegmentedPopulation {
        match formulation {
            Formulation::Test => &self.test,
            Formulation::Reference => &self.reference,
        }
    }

    /// The number of template subjects.
    pub fn templates(&self) -> usize {
        self.test.subjects.len()
    }
}

/// The two scenarios of `template`. Refused by name: a template subject with no formulation,
/// period or sequence record (the role would not be set), and a template the event compiler
/// refuses.
pub fn counterfactuals(
    template: &CanonicalEventDocument,
    request: &MieBeRequest,
) -> Result<Counterfactuals> {
    let design = &request.design;
    let set = |formulation: Formulation| -> Result<SegmentedPopulation> {
        let mut document = template.clone();
        for record in &mut document.records {
            match &mut record.event {
                EventKind::SeriesEvent {
                    series,
                    value,
                    missing,
                } if series == &design.formulation.covariate => {
                    *value = Some(SeriesValue::Number(request.formulation_level(formulation)));
                    *missing = None;
                }
                EventKind::SeriesEvent {
                    series,
                    value,
                    missing,
                } if series == &design.period.covariate => {
                    *value = Some(SeriesValue::Number(design.period.reference));
                    *missing = None;
                }
                EventKind::CovariateValue {
                    covariate,
                    value,
                    missing,
                } if covariate == &design.sequence.covariate => {
                    *value = Some(SeriesValue::Number(design.sequence.reference));
                    *missing = None;
                }
                _ => {}
            }
        }
        mantra_data::compile_event_document(&document)
    };
    let test = set(Formulation::Test)?;
    let reference = set(Formulation::Reference)?;
    if test.subjects.is_empty() {
        return Err(MantraError::Validation(
            "the counterfactual template has no subject".into(),
        ));
    }
    for subject in &test.subjects {
        let has = |matches: &dyn Fn(&EventKind) -> bool| {
            subject.events.iter().any(|record| matches(&record.event))
        };
        for (role, present) in [
            (
                "formulation",
                has(
                    &|event| matches!(event, EventKind::SeriesEvent { series, .. } if series == &design.formulation.covariate),
                ),
            ),
            (
                "period",
                has(
                    &|event| matches!(event, EventKind::SeriesEvent { series, .. } if series == &design.period.covariate),
                ),
            ),
            (
                "sequence",
                has(
                    &|event| matches!(event, EventKind::CovariateValue { covariate, .. } if covariate == &design.sequence.covariate),
                ),
            ),
        ] {
            if !present {
                return Err(MantraError::Validation(format!(
                    "template subject {} has no {role} record, so the counterfactual could not \
                     set it",
                    subject.subject.0
                )));
            }
        }
        if !has(&|event| matches!(event, EventKind::Dose { .. })) {
            return Err(MantraError::Validation(format!(
                "template subject {} has no dose",
                subject.subject.0
            )));
        }
    }
    Ok(Counterfactuals { test, reference })
}
