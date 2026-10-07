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
use mantra_model::{DualNumber, SecondOrderDual, SecondOrderFixed};
use mantra_types::{Result, SemanticId};
use std::collections::BTreeMap;

/// A second-order carrier a pass can be lowered into and read back out of.
pub(crate) trait SecondOrderCarrier: DualNumber {
    /// The carrier holding `value`'s entries. The identity for [`SecondOrderDual`].
    fn lower(value: SecondOrderDual) -> Self;
    /// `(gradient, Hessian rows)`, as a prediction reports them.
    fn into_gradient_and_hessian(self) -> (Vec<f64>, Vec<Vec<f64>>);
}

impl SecondOrderCarrier for SecondOrderDual {
    fn lower(value: SecondOrderDual) -> Self {
        value
    }

    fn into_gradient_and_hessian(self) -> (Vec<f64>, Vec<Vec<f64>>) {
        let hessian = self.hessian.to_rows();
        (self.gradient, hessian)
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
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SecondOrderPrediction {
    pub prediction: Prediction,
    pub gradient: Vec<f64>,
    pub hessian: Vec<Vec<f64>>,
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

/// Runs `pass` over the carrier `choice` selects for its width.
pub(crate) fn run_second_order(
    pass: impl SecondOrderPass,
    choice: CarrierChoice,
) -> Result<Vec<SecondOrderPrediction>> {
    fn collect<C: SecondOrderCarrier>(out: Vec<(Prediction, C)>) -> Vec<SecondOrderPrediction> {
        out.into_iter()
            .map(|(prediction, value)| {
                let (gradient, hessian) = value.into_gradient_and_hessian();
                SecondOrderPrediction {
                    prediction,
                    gradient,
                    hessian,
                }
            })
            .collect()
    }
    let width = match choice {
        CarrierChoice::ByWidth => pass.width(),
        // No fixed width is instantiated for zero.
        CarrierChoice::Dynamic => 0,
    };
    if width > SECOND_ORDER_FIXED_MAX {
        return Ok(collect(pass.run::<SecondOrderDual>()?));
    }
    Ok(with_fixed_second_order_width!(
        width,
        Carrier => collect(pass.run::<Carrier>()?),
        otherwise collect(pass.run::<SecondOrderDual>()?)
    ))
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
