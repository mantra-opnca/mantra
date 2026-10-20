//! The matrix-exponential backend of `mammillary_linear` (issue #92).
//!
//! Compilation resolves a `mammillary_linear` component with more reversible peripherals than the
//! analytical spectral kernel solves (`mantra_model::ANALYTICAL_PERIPHERAL_LIMIT`) to this
//! backend. It propagates the same finite linear system — the disposition block
//! `A = mammillary_rate_matrix(CL, Vc, peripherals)`, the depots feeding central, and the constant
//! inputs — by the Padé exponential of that system's generator
//! ([`crate::kernel_steps::matrix_exponential`]), where the analytical kernel sums its modes.
//! Everything above the propagation is the mammillary kernel's own and is not touched: event
//! handling, route admission, depot targets and fractions, initial state and reset, the points at
//! which the individual parameters are re-evaluated, the absorption histories and their carry
//! over an occasion boundary, and the `central / V` read-out.
//!
//! Two operations are all the kernel asks of a disposition, and each has its exact
//! matrix-exponential form here:
//!
//! - **A segment step** ([`advance`]): the state `[central, peripheral_1..P, depot_1..M]` under the
//!   generator with `A` in its leading block, each depot's first-order edge into central
//!   (`K[0][d] = ka`, `K[d][d] = -ka`), and the constant inflows (an intravenous infusion into
//!   central, a zero-order input into a depot) integrated by the augmented column.
//! - **An absorption-history input convolved with the disposition** ([`first_order_input`],
//!   [`zero_order_input`]): the amount a first-order input of rate `ka` puts into each disposition
//!   compartment by elapsed time `t` is `amount` times the last column of
//!   `exp([[A, ka e_0], [0, -ka]] t)`, and a constant input of `amount / D` over `[0, D]` puts
//!   `amount / D (G(t) - G(t - D))` with `G(t)` the last column of `exp([[A, e_0], [0, 0]] t)`
//!   (`G(t - D)` taken only once the input has ended). These are the closed forms the spectral
//!   kernel evaluates mode by mode.
//!
//! A time that depends on a model parameter (a fitted lag, a decision seed on a dose time) scales
//! the generator, so its derivatives enter every entry. A generator the approximant cannot take is
//! an ordinary [`MantraError::Numerical`] naming the backend and its dimension.

use mantra_model::DualNumber;
use mantra_types::{MantraError, Result};

use crate::kernel_steps::mammillary::Inputs;
use crate::kernel_steps::matrix_exponential::{advance as advance_linear, expm_over};
use crate::kernel_steps::Elapsed;
use crate::telemetry::{record_mammillary_exponential, ExponentialUse};

type Matrix<T> = Vec<Vec<T>>;

fn numerical(error: MantraError, dimension: usize) -> MantraError {
    match error {
        MantraError::Numerical(message) => MantraError::Numerical(format!(
            "mammillary_linear matrix-exponential backend ({dimension}-square generator): \
{message}"
        )),
        other => other,
    }
}

fn record(purpose: ExponentialUse, dimension: usize) {
    record_mammillary_exponential(purpose, dimension);
    #[cfg(test)]
    exponential_count::record(purpose);
}

/// Advances `compartments` (central, then the peripherals) and `depot_amounts` by `elapsed`
/// under the disposition block `disposition` and `inputs`. An exactly-known zero interval leaves
/// the state as it is.
pub(crate) fn advance<T: DualNumber>(
    compartments: &mut [T],
    depot_amounts: &mut [T],
    inputs: &Inputs<'_, T>,
    disposition: &Matrix<T>,
    elapsed: &Elapsed<T>,
) -> Result<()> {
    if matches!(elapsed, Elapsed::Fixed(interval) if *interval == 0.0) {
        return Ok(());
    }
    let size = compartments.len();
    let n = size + depot_amounts.len();
    let dimension = inputs.infusion_rate.dimension();
    let zero = T::constant(0.0, dimension);
    let mut rates = vec![vec![zero.clone(); n]; n];
    for (row, block) in rates.iter_mut().zip(disposition) {
        row[..size].clone_from_slice(block);
    }
    let mut inflows = vec![zero; n];
    inflows[0] = inputs.infusion_rate.clone();
    for (depot, (rate, forcing)) in inputs
        .depot_rates
        .iter()
        .zip(inputs.depot_forcing_rate)
        .enumerate()
    {
        let index = size + depot;
        rates[0][index] = (*rate).clone();
        rates[index][index] = rate.scale(-1.0);
        inflows[index] = forcing.clone();
    }
    let mut amounts: Vec<T> = compartments
        .iter()
        .chain(depot_amounts.iter())
        .cloned()
        .collect();
    record(ExponentialUse::Segment, n + 1);
    advance_linear(&rates, &inflows, &mut amounts, elapsed)
        .into_result()
        .map_err(|error| numerical(error, n + 1))?;
    let (disposed, deposited) = amounts.split_at(size);
    compartments.clone_from_slice(disposed);
    depot_amounts.clone_from_slice(deposited);
    Ok(())
}

/// The last column of `exp([[A, input], [0, decay]] elapsed)` over the disposition rows: what an
/// input entering central at unit initial strength, decaying at `-decay`, has put into each
/// disposition compartment by `elapsed`.
fn input_column<T: DualNumber>(
    disposition: &Matrix<T>,
    input: &T,
    decay: &T,
    elapsed: &T,
) -> Result<Vec<T>> {
    let size = disposition.len();
    let n = size + 1;
    let zero = T::constant(0.0, elapsed.dimension());
    let mut generator = vec![vec![zero; n]; n];
    for (row, block) in generator.iter_mut().zip(disposition) {
        row[..size].clone_from_slice(block);
    }
    generator[0][size] = input.clone();
    generator[size][size] = decay.clone();
    record(ExponentialUse::AbsorptionResponse, n);
    let (exponential, refused) = expm_over(&generator, &Elapsed::Dual(elapsed.clone()));
    refused.into_result().map_err(|error| numerical(error, n))?;
    Ok(exponential[..size]
        .iter()
        .map(|row| row[size].clone())
        .collect())
}

/// What a first-order input of `amount` at rate `rate`, started `elapsed` ago, has put into each
/// disposition compartment: `amount` times the last column of `exp([[A, rate e_0], [0, -rate]]
/// elapsed)`.
pub(crate) fn first_order_input<T: DualNumber>(
    disposition: &Matrix<T>,
    elapsed: &T,
    amount: &T,
    rate: &T,
) -> Result<Vec<T>> {
    let column = input_column(disposition, rate, &rate.scale(-1.0), elapsed)?;
    Ok(column
        .into_iter()
        .map(|entry| entry.multiply_owned(amount))
        .collect())
}

/// What a constant input of `amount` over `duration`, started `elapsed` ago, has put into each
/// disposition compartment: `amount / duration (G(elapsed) - G(elapsed - duration))`, the second
/// term only once the input has ended.
pub(crate) fn zero_order_input<T: DualNumber>(
    disposition: &Matrix<T>,
    elapsed: &T,
    amount: &T,
    duration: &T,
) -> Result<Vec<T>> {
    if duration.value() <= 0.0 {
        return Err(MantraError::Validation(
            "zero-order duration must be positive".into(),
        ));
    }
    let dimension = elapsed.dimension();
    let one = T::constant(1.0, dimension);
    let zero = T::constant(0.0, dimension);
    let rate = amount.divide(duration);
    let mut column = input_column(disposition, &one, &zero, elapsed)?;
    if elapsed.value() >= duration.value() {
        let ended = input_column(disposition, &one, &zero, &elapsed.subtract(duration))?;
        for (entry, ended) in column.iter_mut().zip(ended) {
            *entry = entry.subtract(&ended);
        }
    }
    Ok(column
        .into_iter()
        .map(|entry| entry.multiply_owned(&rate))
        .collect())
}

/// How many exponentials this thread's matrix-exponential backend has formed, by purpose, for the
/// tests that a pass forms one per segment step and none per row or per observation.
#[cfg(test)]
pub(crate) mod exponential_count {
    use std::cell::Cell;

    use crate::telemetry::ExponentialUse;

    thread_local! {
        static SEGMENTS: Cell<usize> = const { Cell::new(0) };
        static RESPONSES: Cell<usize> = const { Cell::new(0) };
    }

    pub(super) fn record(purpose: ExponentialUse) {
        let counter = match purpose {
            ExponentialUse::Segment => &SEGMENTS,
            ExponentialUse::AbsorptionResponse => &RESPONSES,
        };
        counter.with(|count| count.set(count.get() + 1));
    }

    /// The `(segment, response)` exponentials `body` formed on this thread.
    pub(crate) fn during<R>(body: impl FnOnce() -> R) -> (R, usize, usize) {
        let before = (SEGMENTS.with(Cell::get), RESPONSES.with(Cell::get));
        let out = body();
        (
            out,
            SEGMENTS.with(Cell::get) - before.0,
            RESPONSES.with(Cell::get) - before.1,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_model::ForwardValue;
    use mantra_types::math;

    fn value(x: f64) -> ForwardValue {
        ForwardValue::constant(x, 0)
    }

    /// A reproducible log-uniform draw in `[10^lo, 10^hi]`.
    struct Draws(u64);

    impl Draws {
        fn log_uniform(&mut self, lo: f64, hi: f64) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let unit = (self.0 >> 11) as f64 / (1u64 << 53) as f64;
            math::powf(10f64, lo + (hi - lo) * unit)
        }
    }

    /// What the step does to each unit amount in turn, over `elapsed`: the columns of the
    /// propagator of `[central, peripherals, depots]`.
    fn propagator(
        disposition: &Matrix<ForwardValue>,
        depot_rates: &[f64],
        elapsed: f64,
    ) -> Vec<Vec<f64>> {
        let size = disposition.len();
        let n = size + depot_rates.len();
        let rates: Vec<ForwardValue> = depot_rates.iter().map(|rate| value(*rate)).collect();
        let rate_refs: Vec<&ForwardValue> = rates.iter().collect();
        let forcing = vec![value(0.0); depot_rates.len()];
        let zero = value(0.0);
        let inputs = Inputs {
            infusion_rate: &zero,
            depot_rates: &rate_refs,
            depot_forcing_rate: &forcing,
        };
        (0..n)
            .map(|column| {
                let mut amounts: Vec<ForwardValue> = (0..n)
                    .map(|i| value(f64::from(u8::from(i == column))))
                    .collect();
                let (compartments, depots) = amounts.split_at_mut(size);
                advance(
                    compartments,
                    depots,
                    &inputs,
                    disposition,
                    &Elapsed::Fixed(elapsed),
                )
                .unwrap();
                amounts.iter().map(ForwardValue::value).collect()
            })
            .collect()
    }

    /// Issue #92: on rate grids from `1e-4` to `1e4` per hour (a stiffness up to `1e8`), with four
    /// to eleven peripherals and two depots, the backend's propagator is what a compartmental
    /// system's must be: nonnegative, no column summing to more than one (amount is only lost, by
    /// elimination), and every column summing to one when nothing is eliminated.
    #[test]
    fn the_propagator_is_nonnegative_substochastic_and_conserves_mass_without_elimination() {
        let mut draws = Draws(92);
        let mut worst_negative = 0.0_f64;
        let mut worst_excess = 0.0_f64;
        let mut worst_conservation = 0.0_f64;
        let mut reference_conservation = 0.0_f64;
        for case in 0..60 {
            let peripherals = 4 + case % 8;
            let conserving = case % 3 == 0;
            let central_volume = draws.log_uniform(-1.0, 2.0);
            let central_clearance = if conserving {
                0.0
            } else {
                draws.log_uniform(-4.0, 4.0) * central_volume
            };
            let pairs: Vec<(ForwardValue, ForwardValue)> = (0..peripherals)
                .map(|_| {
                    let volume = draws.log_uniform(-1.0, 3.0);
                    (value(draws.log_uniform(-4.0, 4.0) * volume), value(volume))
                })
                .collect();
            let disposition = crate::mammillary::mammillary_rate_matrix(
                &value(central_clearance),
                &value(central_volume),
                &pairs,
            );
            let depot_rates = [draws.log_uniform(-4.0, 4.0), draws.log_uniform(-4.0, 4.0)];
            for elapsed in [1e-3, 1.0, 100.0] {
                // The generator's norm over the interval, and the independent reference's own
                // mass error on it: scaling and squaring loses `eps` of the norm whichever
                // approximant it squares.
                let size = disposition.len();
                let n = size + depot_rates.len();
                let mut generator = vec![vec![0.0; n]; n];
                for (row, block) in generator.iter_mut().zip(&disposition) {
                    for (entry, rate) in row.iter_mut().zip(block) {
                        *entry = rate.value();
                    }
                }
                for (depot, rate) in depot_rates.iter().enumerate() {
                    generator[0][size + depot] = *rate;
                    generator[size + depot][size + depot] = -rate;
                }
                let norm = (0..n)
                    .map(|j| generator.iter().map(|row| row[j].abs()).sum::<f64>())
                    .fold(0.0, f64::max)
                    * elapsed;
                let scale = norm.max(1.0);
                let reference = mantra_reference::ode::expm(&generator, elapsed);
                for column in propagator(&disposition, &depot_rates, elapsed) {
                    let largest = column.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
                    // A fast elimination over a long interval underflows to an exact zero.
                    assert!(
                        largest.is_finite(),
                        "case {case} elapsed {elapsed}: {column:?}"
                    );
                    let sum: f64 = column.iter().sum();
                    for entry in &column {
                        worst_negative = worst_negative.max(-entry / scale);
                    }
                    worst_excess = worst_excess.max((sum - 1.0) / scale);
                    if conserving {
                        worst_conservation = worst_conservation.max((sum - 1.0).abs() / scale);
                    }
                }
                if conserving {
                    for j in 0..n {
                        let sum: f64 = reference.iter().map(|row| row[j]).sum();
                        reference_conservation =
                            reference_conservation.max((sum - 1.0).abs() / scale);
                    }
                }
            }
        }
        // Each relative to `max(1, |K t|_1)`: scaling and squaring has a forward error of `eps`
        // of the generator's norm, the independent Taylor reference as much as the Padé
        // approximant (`reference_conservation`), so a stiff system over a long interval moves
        // mass by `1e-8` of a unit dose at a norm of `1e8`. A negative entry is rounding of the
        // same size, an exact propagator entry being nonnegative.
        let bound = 4e-15;
        assert!(worst_negative < bound, "negative entry {worst_negative:e}");
        assert!(
            worst_excess < bound,
            "column sum exceeds one by {worst_excess:e}"
        );
        assert!(
            worst_conservation < bound,
            "mass moved by {worst_conservation:e}"
        );
        assert!(
            reference_conservation < bound,
            "reference {reference_conservation:e}"
        );
        if let Ok(directory) = std::env::var("MANTRA_MAMMILLARY_BACKEND_TABLE_DIR") {
            let report = serde_json::json!({
                "issue": 92,
                "table": "adversarial_grid",
                "cases": 60,
                "peripherals": [4, 11],
                "rate_decades": [-4.0, 4.0],
                "elapsed": [1e-3, 1.0, 100.0],
                "depots": 2,
                "relative_to": "max(1, |K t|_1)",
                "bound": bound,
                "worst_negative_entry": worst_negative,
                "worst_column_sum_excess": worst_excess,
                "worst_mass_conservation_error": worst_conservation,
                "reference_mass_conservation_error": reference_conservation,
            });
            std::fs::write(
                std::path::Path::new(&directory).join("mammillary_backend_adversarial_grid.json"),
                serde_json::to_string_pretty(&report).unwrap() + "\n",
            )
            .unwrap();
        }
    }
}
