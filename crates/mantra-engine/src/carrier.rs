//! Which derivative carrier a closed-form kernel's second-order pass runs over (issue #17).
//!
//! Every closed-form kernel is generic over [`DualNumber`], and a second-order pass used to run
//! it over [`SecondOrderDual`] whatever the width: a gradient `Vec` and a Hessian allocated,
//! zeroed and freed for every arithmetic operation of every propagation step. The width of a
//! pass is fixed for the whole pass and small (the random effects, or the fixed effects and the
//! random effects), so the same kernel can run over [`SecondOrderFixed`], which holds the same
//! entries on the stack and evaluates the same floating-point expressions in the same order
//! (`fixed_second_order_matches_the_dynamic_carrier_bit_for_bit` in `mantra-model`). The result
//! is the same to the bit; `closed_form_second_order_passes_agree_across_carriers` holds every
//! kernel family to that.
//!
//! **One place chooses.** A kernel describes its pass once, as a [`SecondOrderPass`] that can run
//! over any [`SecondOrderCarrier`]; [`run_second_order`] picks the carrier from the width. That
//! function is the hook for a further carrier (a lane-packed one, a device buffer): the kernels
//! and their seedings (`second_order_pass`) do not change when one is added.

use crate::dose_events::DoseContext;
use crate::initial_state::InitialAmounts;
use crate::Prediction;
use mantra_model::scaled::Scaled;
use mantra_model::{DualNumber, FirstOrderFixed, ForwardValue, SecondOrderDual, SecondOrderFixed};
use mantra_types::{Result, SemanticId};
use std::collections::BTreeMap;

/// A second-order carrier a pass can be lowered into and read back out of.
pub(crate) trait SecondOrderCarrier: 'static + DualNumber {
    /// The carrier holding `value`'s entries. The identity for [`SecondOrderDual`].
    fn lower(value: SecondOrderDual) -> Self;
    /// `(gradient, Hessian rows)`, as a prediction reports them.
    fn into_gradient_and_hessian(self) -> (Vec<f64>, Vec<Vec<f64>>);
    /// The dynamic carrier holding this value's entries: the inverse of [`Self::lower`]. For the
    /// log-space carrier, its unit's entries, read beside [`Self::binary_units`] (issue #357).
    fn raise(self) -> SecondOrderDual;
    /// The gradient's entries. With the Hessian rows below, what a pass that moves or drops
    /// derivative blocks between propagation steps reads and writes (the truncated occasion
    /// scopes); no arithmetic goes through them.
    fn gradient_entries(&self) -> &[f64];
    fn gradient_entries_mut(&mut self) -> &mut [f64];
    fn hessian_row(&self, row: usize) -> &[f64];
    fn hessian_row_mut(&mut self, row: usize) -> &mut [f64];
    /// `(exponent, unit value)` for a carrier that holds its number in binary units beyond
    /// `f64`'s range ([`Scaled`], issue #357), whose gradient and Hessian are then the unit's;
    /// `None` for every other carrier.
    fn binary_units(&self) -> Option<(i64, f64)> {
        None
    }
}

/// The log-space carrier of issue #357: the dynamic carrier with an unbounded binary exponent.
/// Its gradient and Hessian are reported in the units its number is held in (divided by
/// `2^exponent`), which [`SecondOrderCarrier::binary_units`] names.
impl SecondOrderCarrier for Scaled<SecondOrderDual> {
    fn lower(value: SecondOrderDual) -> Self {
        Scaled::from_plain(value)
    }

    fn into_gradient_and_hessian(self) -> (Vec<f64>, Vec<Vec<f64>>) {
        let unit = self.unit().clone();
        (unit.gradient.clone(), unit.hessian.to_rows())
    }

    fn raise(self) -> SecondOrderDual {
        self.unit().clone()
    }

    fn gradient_entries(&self) -> &[f64] {
        &self.unit().gradient
    }

    fn gradient_entries_mut(&mut self) -> &mut [f64] {
        unreachable!("the log-space carrier runs only the closed-form passes, which move no block")
    }

    fn hessian_row(&self, row: usize) -> &[f64] {
        &self.unit().hessian[row]
    }

    fn hessian_row_mut(&mut self, _row: usize) -> &mut [f64] {
        unreachable!("the log-space carrier runs only the closed-form passes, which move no block")
    }

    fn binary_units(&self) -> Option<(i64, f64)> {
        Some((self.exponent(), self.unit().value))
    }
}

impl SecondOrderCarrier for SecondOrderDual {
    fn lower(value: SecondOrderDual) -> Self {
        value
    }

    fn into_gradient_and_hessian(self) -> (Vec<f64>, Vec<Vec<f64>>) {
        let hessian = self.hessian.to_rows();
        (self.gradient, hessian)
    }

    fn raise(self) -> SecondOrderDual {
        self
    }

    fn gradient_entries(&self) -> &[f64] {
        &self.gradient
    }

    fn gradient_entries_mut(&mut self) -> &mut [f64] {
        &mut self.gradient
    }

    fn hessian_row(&self, row: usize) -> &[f64] {
        &self.hessian[row]
    }

    fn hessian_row_mut(&mut self, row: usize) -> &mut [f64] {
        &mut self.hessian[row]
    }
}

impl<const N: usize> SecondOrderCarrier for SecondOrderFixed<N> {
    fn lower(value: SecondOrderDual) -> Self {
        Self::from_dynamic(&value)
    }

    fn into_gradient_and_hessian(self) -> (Vec<f64>, Vec<Vec<f64>>) {
        (
            self.gradient.to_vec(),
            self.hessian.iter().map(|row| row.to_vec()).collect(),
        )
    }

    fn raise(self) -> SecondOrderDual {
        self.to_dynamic()
    }

    fn gradient_entries(&self) -> &[f64] {
        &self.gradient
    }

    fn gradient_entries_mut(&mut self) -> &mut [f64] {
        &mut self.gradient
    }

    fn hessian_row(&self, row: usize) -> &[f64] {
        &self.hessian[row]
    }

    fn hessian_row_mut(&mut self, row: usize) -> &mut [f64] {
        &mut self.hessian[row]
    }
}

/// Lowers a list of seeded values.
pub(crate) fn lower_all<C: SecondOrderCarrier>(values: Vec<SecondOrderDual>) -> Vec<C> {
    values.into_iter().map(C::lower).collect()
}

/// Lowers the declared initial amounts of a pass.
pub(crate) fn lower_initial<C: SecondOrderCarrier>(
    initial: InitialAmounts<SecondOrderDual>,
) -> InitialAmounts<C> {
    initial
        .into_iter()
        .map(|amount| amount.map(C::lower))
        .collect()
}

/// Lowers a seeded leaf map.
pub(crate) fn lower_map<C: SecondOrderCarrier>(
    map: BTreeMap<SemanticId, SecondOrderDual>,
) -> BTreeMap<SemanticId, C> {
    map.into_iter()
        .map(|(id, value)| (id, C::lower(value)))
        .collect()
}

/// Lowers the dose context of a pass: the same seeds, the same plan, in the carrier's type.
pub(crate) fn lower_dose_context<C: SecondOrderCarrier>(
    context: DoseContext<SecondOrderDual>,
) -> DoseContext<C> {
    context.lowered(C::lower)
}

/// One prediction of a second-order pass with its gradient and Hessian in the pass's coordinate.
#[derive(Clone, PartialEq)]
pub(crate) struct SecondOrderPrediction {
    pub prediction: Prediction,
    pub gradient: Vec<f64>,
    pub hessian: Vec<Vec<f64>>,
    /// `(exponent, unit value)` where the pass ran over the log-space carrier (issue #357): the
    /// prediction is `2^exponent * unit`, and `gradient`/`hessian` are the unit's.
    pub binary_units: Option<(i64, f64)>,
}

/// The derived rendering, `binary_units` left out where it is `None` (issue #357), as
/// `PredictionJointSecondOrderSensitivity`'s.
impl std::fmt::Debug for SecondOrderPrediction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut row = f.debug_struct("SecondOrderPrediction");
        row.field("prediction", &self.prediction)
            .field("gradient", &self.gradient)
            .field("hessian", &self.hessian);
        if let Some(units) = &self.binary_units {
            row.field("binary_units", units);
        }
        row.finish()
    }
}

/// A closed-form kernel's second-order pass over one subject, seeded and ready to run over any
/// carrier. `run` lowers the seeds, runs the kernel's own generic forward loop and returns what
/// it returns.
pub(crate) trait SecondOrderPass {
    /// The width of the pass's coordinate.
    fn width(&self) -> usize;
    fn run<C: SecondOrderCarrier>(self) -> Result<Vec<(Prediction, C)>>;
}

/// Which carrier [`run_second_order`] uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CarrierChoice {
    /// The fixed-width carrier where one is instantiated for the pass's width, else the dynamic
    /// one. What every production caller passes.
    ByWidth,
    /// Always [`SecondOrderDual`]: the reference the fixed-width carrier is held to.
    #[cfg_attr(not(test), allow(dead_code))]
    Dynamic,
    /// The log-space carrier, `Scaled<SecondOrderDual>` (issue #357): only the rerun of a
    /// subject whose prediction underflowed takes it.
    Scaled,
}

/// The widest pass run over [`SecondOrderFixed`]; a wider one stays on [`SecondOrderDual`].
///
/// Read from a measurement, not a guess: the fixed-width carrier returns its whole value from
/// every operation, the dynamic one updates a consumed operand in place, and past this width the
/// copies cost more than the allocations they replace (`validation/execution/README.md`, section
/// 8, has the table by width for the `one_compartment_linear` loop).
pub(crate) const SECOND_ORDER_FIXED_MAX: usize = 9;

/// Runs `$body` with `$carrier` bound to `SecondOrderFixed<N>` for the `N` equal to `$width`, or
/// evaluates `$otherwise` when no fixed width is instantiated for it. The one list of
/// instantiated widths.
macro_rules! with_fixed_second_order_width {
    ($width:expr, $carrier:ident => $body:expr, otherwise $otherwise:expr) => {
        with_fixed_second_order_width!(@arms $width, $carrier, $body, $otherwise;
            1, 2, 3, 4, 5, 6, 7, 8, 9)
    };
    (@arms $width:expr, $carrier:ident, $body:expr, $otherwise:expr; $($n:literal),*) => {
        match $width {
            $($n => {
                type $carrier = mantra_model::SecondOrderFixed<$n>;
                $body
            })*
            _ => $otherwise,
        }
    };
}

pub(crate) use with_fixed_second_order_width;

/// The widest first-order pass run over [`FirstOrderFixed`] (the `generic_ode` sensitivity tape's
/// fixed-width pass, issue #256, and the first-order lane passes, issue #362); a wider one stays
/// on [`ForwardValue`].
pub(crate) const FIRST_ORDER_FIXED_MAX: usize = 12;

/// Runs `$body` with `$carrier` bound to `FirstOrderFixed<N>` (or, in the `const` form, the
/// constant `$n` bound to `N`) for the `N` equal to `$width`, or evaluates `$otherwise` when no
/// fixed width is instantiated for it. The one list of instantiated first-order widths, up to
/// [`FIRST_ORDER_FIXED_MAX`].
macro_rules! with_fixed_first_order_width {
    ($width:expr, const $n:ident => $body:expr, otherwise $otherwise:expr) => {
        $crate::carrier::with_fixed_first_order_width!(@arms $width, $n, $body, $otherwise;
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
    };
    ($width:expr, $carrier:ident => $body:expr, otherwise $otherwise:expr) => {
        $crate::carrier::with_fixed_first_order_width!($width, const N => {
            type $carrier = mantra_model::FirstOrderFixed<N>;
            $body
        }, otherwise $otherwise)
    };
    (@arms $width:expr, $n:ident, $body:expr, $otherwise:expr; $($w:literal),*) => {
        match $width {
            $($w => {
                const $n: usize = $w;
                $body
            })*
            _ => $otherwise,
        }
    };
}

pub(crate) use with_fixed_first_order_width;

// The macro's list ends at the widest width.
const _: () = assert!(FIRST_ORDER_FIXED_MAX == 12);

/// A first-order carrier a pass can be lowered into from [`ForwardValue`] and read back out of:
/// the same entries, so the same bits (`fixed_first_order_matches_forward_value_bit_for_bit` in
/// `mantra-model`).
pub(crate) trait FirstOrderCarrier: 'static + DualNumber {
    /// The carrier holding `value`'s entries.
    fn lower(value: &ForwardValue) -> Self;
    /// The derivative entries, as the [`ForwardValue`] pass reports them.
    fn into_derivatives(self) -> Vec<f64>;
}

impl FirstOrderCarrier for ForwardValue {
    fn lower(value: &ForwardValue) -> Self {
        value.clone()
    }

    fn into_derivatives(self) -> Vec<f64> {
        self.derivatives
    }
}

impl<const N: usize> FirstOrderCarrier for FirstOrderFixed<N> {
    fn lower(value: &ForwardValue) -> Self {
        FirstOrderFixed::from_forward(value)
    }

    fn into_derivatives(self) -> Vec<f64> {
        self.derivatives.to_vec()
    }
}

/// One row of a pass as a prediction reports it: the gradient and Hessian read out of `value`.
pub(crate) fn reported<C: SecondOrderCarrier>(
    prediction: Prediction,
    value: C,
) -> SecondOrderPrediction {
    Reported::row(prediction, value)
}

/// What a caller reads a pass's predictions out as, whatever carrier the pass ran over.
trait ReadOut {
    type Row;
    fn row<C: SecondOrderCarrier>(prediction: Prediction, value: C) -> Self::Row;
}

/// The gradient and Hessian as a prediction reports them.
struct Reported;

impl ReadOut for Reported {
    type Row = SecondOrderPrediction;

    fn row<C: SecondOrderCarrier>(prediction: Prediction, value: C) -> SecondOrderPrediction {
        let binary_units = value.binary_units();
        let (gradient, hessian) = value.into_gradient_and_hessian();
        SecondOrderPrediction {
            prediction,
            gradient,
            hessian,
            binary_units,
        }
    }
}

/// The dynamic carrier, for a caller that goes on to index or embed the jet, with the binary
/// units of a pass over the log-space carrier (issue #357), whose jet is then the unit's.
struct Raised;

impl ReadOut for Raised {
    type Row = (Prediction, SecondOrderDual, Option<(i64, f64)>);

    fn row<C: SecondOrderCarrier>(prediction: Prediction, value: C) -> Self::Row {
        let binary_units = value.binary_units();
        (prediction, value.raise(), binary_units)
    }
}

/// The one place a second-order pass's carrier is chosen.
fn run_over_chosen_carrier<R: ReadOut>(
    pass: impl SecondOrderPass,
    choice: CarrierChoice,
) -> Result<Vec<R::Row>> {
    fn read<R: ReadOut, C: SecondOrderCarrier>(out: Vec<(Prediction, C)>) -> Vec<R::Row> {
        out.into_iter()
            .map(|(prediction, value)| R::row(prediction, value))
            .collect()
    }
    let width = match choice {
        CarrierChoice::ByWidth => pass.width(),
        // No fixed width is instantiated for zero.
        CarrierChoice::Dynamic => 0,
        CarrierChoice::Scaled => {
            return Ok(read::<R, _>(pass.run::<Scaled<SecondOrderDual>>()?));
        }
    };
    if width > SECOND_ORDER_FIXED_MAX {
        return Ok(read::<R, _>(pass.run::<SecondOrderDual>()?));
    }
    Ok(with_fixed_second_order_width!(
        width,
        Carrier => read::<R, _>(pass.run::<Carrier>()?),
        otherwise read::<R, _>(pass.run::<SecondOrderDual>()?)
    ))
}

/// Runs `pass` over the carrier `choice` selects for its width.
pub(crate) fn run_second_order(
    pass: impl SecondOrderPass,
    choice: CarrierChoice,
) -> Result<Vec<SecondOrderPrediction>> {
    run_over_chosen_carrier::<Reported>(pass, choice)
}

/// [`run_second_order`] read out as the dynamic carrier.
#[allow(clippy::type_complexity)]
pub(crate) fn run_second_order_raised(
    pass: impl SecondOrderPass,
    choice: CarrierChoice,
) -> Result<Vec<(Prediction, SecondOrderDual, Option<(i64, f64)>)>> {
    run_over_chosen_carrier::<Raised>(pass, choice)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    /// A pass that only records which carrier it was run over.
    struct Recording<'a> {
        width: usize,
        ran_over: &'a RefCell<Vec<&'static str>>,
    }

    impl SecondOrderPass for Recording<'_> {
        fn width(&self) -> usize {
            self.width
        }

        fn run<C: SecondOrderCarrier>(self) -> Result<Vec<(Prediction, C)>> {
            self.ran_over.borrow_mut().push(std::any::type_name::<C>());
            Ok(Vec::new())
        }
    }

    fn carrier_of(width: usize, choice: CarrierChoice) -> &'static str {
        let ran_over = RefCell::new(Vec::new());
        run_second_order(
            Recording {
                width,
                ran_over: &ran_over,
            },
            choice,
        )
        .expect("the recording pass cannot fail");
        let ran_over = ran_over.into_inner();
        assert_eq!(ran_over.len(), 1, "a pass runs once");
        ran_over[0]
    }

    #[test]
    fn each_width_up_to_the_limit_runs_over_its_own_fixed_carrier() {
        for width in 1..=SECOND_ORDER_FIXED_MAX {
            assert_eq!(
                carrier_of(width, CarrierChoice::ByWidth),
                format!("mantra_model::fixed_jet::SecondOrderFixed<{width}>"),
                "width {width}"
            );
        }
    }

    #[test]
    fn a_wider_pass_a_width_of_zero_and_the_dynamic_choice_run_over_the_dynamic_carrier() {
        let dynamic = std::any::type_name::<SecondOrderDual>();
        for width in [0, SECOND_ORDER_FIXED_MAX + 1, 64] {
            assert_eq!(carrier_of(width, CarrierChoice::ByWidth), dynamic);
        }
        // Control: the reference choice is not the production rule at a width that has a fixed
        // carrier, so a comparison between the two choices compares two carriers.
        for width in 1..=SECOND_ORDER_FIXED_MAX {
            assert_eq!(carrier_of(width, CarrierChoice::Dynamic), dynamic);
        }
    }
}
