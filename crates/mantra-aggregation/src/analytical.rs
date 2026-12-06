//! The `analytical` method: closed forms where a structural proof on the typed graph covers the
//! composed observable.

use crate::individual::{ArmContext, ComponentSetup};
use mantra_types::{MantraError, Result};

pub(crate) fn component_moments<R>(
    context: &ArmContext<'_>,
    _setup: &ComponentSetup,
    _x: &[f64],
) -> Result<R> {
    Err(MantraError::Validation(format!(
        "arm '{}': analytical: no closed form is proved for this model",
        context.arm.subject
    )))
}
