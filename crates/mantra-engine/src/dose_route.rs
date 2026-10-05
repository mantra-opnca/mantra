//! Dose-route acceptance for the kernel event loops (issue #259).
//!
//! Every kernel asks one question of a dose event — does this component accept a dose of this
//! shape? — and the answer comes from the component's compiled [`RouteTable`], never from a
//! per-kernel comparison of the event against a declared field. This module converts the two event
//! representations a loop receives (a resolved [`Action`] and a statically lowered [`EventKind`])
//! into a [`DoseShape`] and asks the table. Where an accepted dose *goes* is still the kernel's
//! decision.

use mantra_data::{DoseAdministration, EventKind};
use mantra_model::{DoseShape, DualNumber, RouteTable};
use mantra_types::Result;

use crate::dose_events::Action;

/// The shape of a dose-start action; `None` for an infusion stop, which closes a dose the start
/// already admitted.
pub(crate) fn shape_of_action<T: DualNumber>(action: &Action<T>) -> Option<DoseShape> {
    match action {
        Action::Bolus { .. } => Some(DoseShape::IvBolus),
        Action::Extravascular { .. } => Some(DoseShape::ExtravascularInstantaneous),
        Action::InfusionStart { administration, .. } => Some(finite_shape(*administration)),
        Action::InfusionStop { .. } => None,
    }
}

/// The shape of a statically lowered dose record; `None` for any other record and for an infusion
/// stop.
pub(crate) fn shape_of_event(event: &EventKind) -> Option<DoseShape> {
    match event {
        EventKind::BolusDose { .. } => Some(DoseShape::IvBolus),
        EventKind::ExtravascularDose { .. } => Some(DoseShape::ExtravascularInstantaneous),
        EventKind::InfusionStart { administration, .. } => Some(finite_shape(*administration)),
        _ => None,
    }
}

fn finite_shape(administration: DoseAdministration) -> DoseShape {
    match administration {
        DoseAdministration::Iv => DoseShape::IvInfusion,
        DoseAdministration::Extravascular => DoseShape::ExtravascularFinite,
    }
}

/// Admits an instantaneous dose of the given tag.
pub(crate) fn admit_instantaneous(
    table: &RouteTable,
    administration: DoseAdministration,
) -> Result<()> {
    table.admit(match administration {
        DoseAdministration::Iv => DoseShape::IvBolus,
        DoseAdministration::Extravascular => DoseShape::ExtravascularInstantaneous,
    })
}

/// Admits a resolved action, if it starts a dose.
pub(crate) fn admit_action<T: DualNumber>(table: &RouteTable, action: &Action<T>) -> Result<()> {
    shape_of_action(action).map_or(Ok(()), |shape| table.admit(shape))
}

/// Admits a statically lowered record, if it starts a dose.
pub(crate) fn admit_event(table: &RouteTable, event: &EventKind) -> Result<()> {
    shape_of_event(event).map_or(Ok(()), |shape| table.admit(shape))
}

/// The error for a dose of `shape` a kernel has no handler for: the table's rejection when it does
/// not accept the shape and, defensively, an `Unsupported` error naming the kernel when a table
/// accepts a shape its kernel never implemented — never a silent drop.
pub(crate) fn rejection(table: &RouteTable, shape: DoseShape) -> mantra_types::MantraError {
    match table.admit(shape) {
        Err(error) => error,
        Ok(()) => mantra_types::MantraError::Unsupported(format!(
            "the {} kernel has no handler for a {shape} dose it nominally accepts",
            table.kernel
        )),
    }
}

/// [`rejection`] for a finite-duration dose of the given tag.
pub(crate) fn finite_dose_error(
    table: &RouteTable,
    administration: DoseAdministration,
) -> mantra_types::MantraError {
    rejection(table, finite_shape(administration))
}
