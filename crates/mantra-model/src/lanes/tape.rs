//! The `generic_ode` tape over a carrier of several lanes (issue #17, stage 5).
//!
//! The scalar walk (`execute_tape_ops_in_range`) stops at the first op that is not finite or is
//! outside its domain, and runs only the branch of a `select` its condition takes. A lane walk
//! can do neither for one lane alone, so it carries on and returns the lanes that never met such
//! an op: a lane left out of that mask holds no meaning, and its error is the scalar walk's to
//! report. A `select` runs the branch every lane takes, or both where the lanes disagree, and an
//! op in a branch a lane did not take never counts against that lane.
//!
//! Only the ops [`JetAlgebra`] has are here: arithmetic, `exp`, `log` and `select`. Every arm
//! is the arm of `execute_tape_op` on the lane carrier, in the same order, so each lane of every
//! slot is what the scalar walk writes there.

use std::collections::BTreeMap;
use std::ops::Range;

use mantra_types::{MantraError, Result};

use super::{JetAlgebra, LaneMask, LaneScalar, MaskOf};
use crate::{SelectComparison, TapeOp};

pub(crate) fn has_a_lane_form(op: &TapeOp) -> bool {
    matches!(
        op,
        TapeOp::Constant(_)
            | TapeOp::Fixed(..)
            | TapeOp::RandomEffect(..)
            | TapeOp::State(..)
            | TapeOp::Add(_)
            | TapeOp::Subtract(..)
            | TapeOp::Multiply(_)
            | TapeOp::Divide(..)
            | TapeOp::Exp(_)
            | TapeOp::Log(_)
            | TapeOp::Negate(_)
            | TapeOp::Select { .. }
    )
}

/// A tape's leaf values, in the tape's own leaf order.
pub(crate) struct Leaves<'a, T> {
    pub(crate) fixed: &'a [T],
    pub(crate) random: &'a [T],
    pub(crate) state: &'a [T],
}

impl<T> Clone for Leaves<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Leaves<'_, T> {}

/// `ops[range]` into `scratch`, as `execute_tape_ops_in_range` walks it (see there for `owner`):
/// the lanes in which every op that lane ran was finite and inside its domain.
pub(crate) fn execute<T: JetAlgebra>(
    ops: &[TapeOp],
    select_branch_starts: &BTreeMap<usize, usize>,
    range: Range<usize>,
    owner: Option<usize>,
    dimension: usize,
    leaves: Leaves<'_, T>,
    scratch: &mut [T],
) -> Result<MaskOf<T>> {
    let mut sound = MaskOf::<T>::splat(true);
    let mut slot = range.start;
    while slot < range.end {
        let reservation = select_branch_starts
            .get(&slot)
            .copied()
            .filter(|&select_slot| Some(select_slot) != owner);
        if let Some(select_slot) = reservation {
            let TapeOp::Select {
                lhs,
                rhs,
                cmp,
                then_range,
                then_value_slot,
                otherwise_range,
                otherwise_value_slot,
            } = &ops[select_slot]
            else {
                unreachable!("select_branch_starts only ever maps to a Select op's own slot")
            };
            let (left, right) = (scratch[*lhs].value(), scratch[*rhs].value());
            let holds = match cmp {
                SelectComparison::Eq => left.equals(right),
                SelectComparison::Gt => right.less_than(left),
                SelectComparison::Ge => right.at_most(left),
            };
            let branch = |range: &Range<usize>, scratch: &mut [T]| {
                execute(
                    ops,
                    select_branch_starts,
                    range.clone(),
                    Some(select_slot),
                    dimension,
                    leaves,
                    scratch,
                )
            };
            scratch[select_slot] = if holds.all() {
                sound = sound.and(branch(then_range, scratch)?);
                scratch[*then_value_slot].clone()
            } else if !holds.any() {
                sound = sound.and(branch(otherwise_range, scratch)?);
                scratch[*otherwise_value_slot].clone()
            } else {
                let taken = branch(then_range, scratch)?;
                let other = branch(otherwise_range, scratch)?;
                sound = sound.and(holds.and(taken).or(holds.not().and(other)));
                T::select(
                    holds,
                    &scratch[*then_value_slot],
                    &scratch[*otherwise_value_slot],
                )
            };
            slot = select_slot + 1;
        } else {
            let (value, inside) = op(&ops[slot], &scratch[..slot], dimension, leaves)?;
            sound = sound.and(inside).and(value.is_finite());
            scratch[slot] = value;
            slot += 1;
        }
    }
    Ok(sound)
}

/// One op, and the lanes whose operand was inside its domain.
fn op<T: JetAlgebra>(
    op: &TapeOp,
    scratch: &[T],
    dimension: usize,
    leaves: Leaves<'_, T>,
) -> Result<(T, MaskOf<T>)> {
    let everywhere = MaskOf::<T>::splat(true);
    let value = match op {
        TapeOp::Constant(value) => T::constant(*value, dimension),
        TapeOp::Fixed(id, index) => leaves.fixed.get(*index).cloned().ok_or_else(|| {
            MantraError::Validation(format!("unresolved fixed parameter or covariate {}", id.0))
        })?,
        TapeOp::RandomEffect(id, index) => {
            leaves.random.get(*index).cloned().ok_or_else(|| {
                MantraError::Validation(format!("unresolved random effect {}", id.0))
            })?
        }
        TapeOp::State(id, index) => leaves.state.get(*index).cloned().ok_or_else(|| {
            MantraError::Validation(format!("unresolved state reference {}", id.0))
        })?,
        TapeOp::Add(args) => match args.split_first() {
            Some((&first, rest)) => rest.iter().fold(scratch[first].clone(), |total, &slot| {
                total.add_owned(&scratch[slot])
            }),
            None => T::constant(0.0, dimension),
        },
        TapeOp::Subtract(left, right) => scratch[*left].clone().subtract_owned(&scratch[*right]),
        TapeOp::Multiply(args) => match args.split_first() {
            Some((&first, rest)) => rest.iter().fold(scratch[first].clone(), |product, &slot| {
                product.multiply_owned(&scratch[slot])
            }),
            None => T::constant(1.0, dimension),
        },
        TapeOp::Divide(numerator, denominator) => scratch[*numerator]
            .clone()
            .divide_owned(&scratch[*denominator]),
        TapeOp::Exp(a) => scratch[*a].clone().exp_owned(),
        TapeOp::Log(a) => {
            let (value, outside) = scratch[*a].log();
            return Ok((value, outside.not()));
        }
        TapeOp::Negate(a) => scratch[*a].clone().scale_owned(-1.0),
        other => {
            return Err(MantraError::Unsupported(format!(
                "the generic_ode tape op {other:?} has no lane form"
            )))
        }
    };
    Ok((value, everywhere))
}
