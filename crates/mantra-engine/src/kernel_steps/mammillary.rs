//! The mammillary step.

use mantra_model::lanes::{branch, branch_on, JetAlgebra, LaneMask, LaneScalar, MaskOf};

use super::{
    assign_where, is_observation_class, keep_where, one_minus_exp_neg_over, stop_dual_rate,
    stop_rate, Elapsed, LaneKernel, PHI_SERIES_BAND,
};
use crate::prepared::RecordKind;

/// `(exp(lambda * t) - exp(-mu * t)) / (lambda + mu)`, the convolution of a central mode with a
/// first-order input at rate `mu` (`mu = 0` for a constant one), given `exp(lambda * t)`.
///
/// Two forms, chosen per lane on `|(lambda + mu) t| <= PHI_SERIES_BAND` (`0.5`):
///
/// - Near cancellation the quotient loses its digits, its `k`-th derivative about `eps / x^k` of
///   them, and `exp(lambda t) * t * phi((lambda + mu) t)` with the stable `phi` of
///   [`one_minus_exp_neg_over`] has none to lose at any order (issue #285: the band was `1e-4`, past
///   which a fourth derivative had no digits left).
/// - Away from it the direct form is used and not `exp(lambda t) * t * phi(..)`: for a large
///   negative `(lambda + mu) t` (a fast-absorbing depot feeding a slow terminal phase, or a
///   peripheral compartment observed long after dosing) `phi` overflows to infinity even though
///   `exp(lambda t)` has correctly underflowed to `0.0` and the true product is small and
///   finite, and `0.0 * inf` is a NaN. The direct form only ever evaluates `exp` at a
///   non-positive argument (`lambda <= 0`, `mu >= 0`), so it can underflow but never overflow.
pub(crate) fn segment_convolution<T: JetAlgebra>(
    lambda: &T,
    mu: &T,
    elapsed: &Elapsed<T>,
    exp_lambda_dt: &T,
) -> T {
    let denominator = lambda.add(mu);
    let scaled = elapsed.times_owned(denominator.clone());
    branch(
        scaled
            .value()
            .abs()
            .at_most(T::Scalar::splat(PHI_SERIES_BAND)),
        || elapsed.times_owned(exp_lambda_dt.multiply(&one_minus_exp_neg_over(&scaled))),
        || {
            let exp_neg_mu_dt = elapsed.decay(mu);
            exp_lambda_dt
                .subtract(&exp_neg_mu_dt)
                .divide_owned(&denominator)
        },
    )
}

/// The spectral decomposition of a mammillary rate matrix: its eigenvalues and, for each, the
/// projector onto its mode.
#[derive(Debug)]
pub(crate) struct Modes<'a, T> {
    pub eigenvalues: &'a [T],
    pub projectors: &'a [Vec<Vec<T>>],
}

/// What drives a mammillary state over a step: the constant rate into central, and each depot's
/// first-order rate constant and constant rate into it, in declaration order.
#[derive(Debug)]
pub(crate) struct Inputs<'a, T> {
    pub infusion_rate: &'a T,
    pub depot_rates: &'a [&'a T],
    pub depot_forcing_rate: &'a [T],
}

/// One mode's factors of [`advance`]'s terms: its growth over the step, its convolution with a
/// constant infusion, whether the infusion term is zero, and per depot the depot's convolution,
/// the forcing difference and whether the forcing term is zero.
struct ModeTerms<T: JetAlgebra> {
    exp_lambda_dt: T,
    infusion_convolution: T,
    infusion_term_is_zero: MaskOf<T>,
    depots: Vec<(T, T, MaskOf<T>)>,
}

/// Advances the amounts of a mammillary state by `elapsed`: `compartments` (central, then the
/// peripherals) and each depot's own amount. A lane whose interval is an exactly-known zero
/// keeps its amounts untouched.
///
/// Three things are not done where they are known (issue #17), each with the bits of doing it:
///
/// - **A convolution per row.** A depot's convolution with a mode, and its difference from the
///   constant-input one, depend on the mode and the depot, not on the row of the projector they
///   then multiply. They are formed once per mode and depot.
/// - **The infusion term with no infusion running**, and **a depot's forcing term with no
///   zero-order input running.** The rate is `+0.0` in every entry, so every entry of the term
///   is a zero, provided the projector entry and the convolution it multiplies are finite (a
///   zero times an infinity is a NaN). The amount the term is added to is never `-0.0`: it
///   starts from the zero constant, and a sum with `+0.0` in it is `-0.0` only if every other
///   addend is. Adding a zero of either sign to a value that is not `-0.0` returns that value,
///   so the term is left out. With several lanes the term is left out of the lanes where it is
///   known and added in the others.
///
/// `the_mammillary_step_gives_the_bits_of_the_step_that_computed_every_term` holds the step to
/// the one that computed everything, on every carrier.
pub(crate) fn advance<T: JetAlgebra>(
    compartments: &mut [T],
    depot_amounts: &mut [T],
    inputs: &Inputs<'_, T>,
    modes: &Modes<'_, T>,
    elapsed: &Elapsed<T>,
) {
    let still = elapsed.is_exactly_zero();
    if still.all() {
        return;
    }
    let dimension = inputs.infusion_rate.dimension();
    let zero = T::constant(0.0, dimension);
    let no_infusion = inputs.infusion_rate.is_positive_zero();
    let no_forcing: Vec<MaskOf<T>> = inputs
        .depot_forcing_rate
        .iter()
        .map(T::is_positive_zero)
        .collect();
    // Each mode's growth, convolutions and zero-term masks, formed before any row reads them, so
    // that each compartment's amount below is one owned carrier taking its terms in the order the
    // mode-by-mode loop added them (issue #434: the same operations, without a copy of the
    // amount per term).
    let mode_terms: Vec<ModeTerms<T>> = modes
        .eigenvalues
        .iter()
        .map(|lambda| {
            let exp_lambda_dt = elapsed.grow(lambda);
            let infusion_convolution = segment_convolution(lambda, &zero, elapsed, &exp_lambda_dt);
            let infusion_term_is_zero = no_infusion.and_then(|| infusion_convolution.is_finite());
            // Per depot: its convolution with this mode, the difference the forcing term
            // multiplies, and the lanes in which that term is a zero.
            let depots: Vec<(T, T, MaskOf<T>)> = inputs
                .depot_rates
                .iter()
                .enumerate()
                .map(|(i, rate)| {
                    let depot_convolution =
                        segment_convolution(lambda, rate, elapsed, &exp_lambda_dt);
                    let forcing_diff = infusion_convolution.subtract(&depot_convolution);
                    let forcing_term_is_zero = no_forcing[i].and_then(|| forcing_diff.is_finite());
                    (depot_convolution, forcing_diff, forcing_term_is_zero)
                })
                .collect();
            ModeTerms {
                exp_lambda_dt,
                infusion_convolution,
                infusion_term_is_zero,
                depots,
            }
        })
        .collect();
    let mut new_state = Vec::with_capacity(compartments.len());
    for k in 0..compartments.len() {
        let mut amount = zero.clone();
        for (terms, projector) in mode_terms.iter().zip(modes.projectors) {
            let Some(row) = projector.get(k) else {
                continue;
            };
            let mut homogeneous = zero.clone();
            for (j, entry) in row.iter().enumerate() {
                homogeneous = homogeneous.add_owned(&entry.multiply(&compartments[j]));
            }
            amount = amount.add_owned(&homogeneous.multiply(&terms.exp_lambda_dt));

            // Read only where a zero term is about to be left out.
            let row_is_finite = std::cell::OnceCell::new();
            let row_is_finite = || *row_is_finite.get_or_init(|| row[0].is_finite());
            amount = branch_on(
                terms.infusion_term_is_zero.and_then(row_is_finite),
                amount,
                |amount| amount,
                |amount| {
                    amount.add_owned(
                        &row[0]
                            .multiply(inputs.infusion_rate)
                            .multiply_owned(&terms.infusion_convolution),
                    )
                },
            );

            for (i, rate) in inputs.depot_rates.iter().enumerate() {
                let (depot_convolution, forcing_diff, forcing_term_is_zero) = &terms.depots[i];
                let bolus_term = row[0]
                    .multiply(rate)
                    .multiply_owned(&depot_amounts[i])
                    .multiply_owned(depot_convolution);
                amount = amount.add_owned(&bolus_term);

                amount = branch_on(
                    forcing_term_is_zero.and_then(row_is_finite),
                    amount,
                    |amount| amount,
                    |amount| {
                        amount.add_owned(
                            &row[0]
                                .multiply(&inputs.depot_forcing_rate[i])
                                .multiply_owned(forcing_diff),
                        )
                    },
                );
            }
        }
        new_state.push(amount);
    }
    for (amount, advanced) in compartments.iter_mut().zip(new_state) {
        keep_where(still, amount, advanced);
    }

    // Each depot's own amount evolves independently of everything above (a 1-D system: bolus
    // decays at `rate`, constant forcing `F` ramps it toward `F/rate`).
    for (i, rate) in inputs.depot_rates.iter().enumerate() {
        let decay = elapsed.decay(rate);
        let steady_state = elapsed.times_owned(
            inputs.depot_forcing_rate[i].multiply(&one_minus_exp_neg_over(&elapsed.times(rate))),
        );
        let advanced = depot_amounts[i]
            .clone()
            .multiply_owned(&decay)
            .add_owned(&steady_state);
        keep_where(still, &mut depot_amounts[i], advanced);
    }
}

/// The mammillary kernel over one subject per lane, for the dosing modes whose state is stepped
/// record by record (central dosing and depots; a kernel with an absorption model reads its
/// doses back from a history and has no lane pass).
///
/// Every field is what the scalar loop holds for one subject, gathered: the spectral
/// decomposition is formed per subject by the scalar functions, so a lane's modes are its
/// subject's bits.
#[derive(Debug, Clone)]
pub(crate) struct MammillaryLanes<T: JetAlgebra> {
    pub central_volume: T,
    pub eigenvalues: Vec<T>,
    pub projectors: Vec<Vec<Vec<T>>>,
    /// Each depot's first-order rate constant into central, in declaration order.
    pub depot_rates: Vec<T>,
    /// The depots an instantaneous extravascular dose enters, each with the fraction of the dose
    /// it takes, and the depots a constant-rate one does.
    pub bolus_targets: Vec<(usize, T)>,
    pub zero_order_targets: Vec<(usize, T)>,
    /// Central, then the peripherals.
    pub compartments: Vec<T>,
    pub infusion_rate: T,
    pub depot_amounts: Vec<T>,
    pub depot_forcing_rate: Vec<T>,
}

/// Whether a mammillary lane pass can execute a record of this kind. Anything else (a reset, a
/// dose resolved at execution, an analysis probe) keeps its subject on the scalar loop.
pub(crate) fn lane_executable(kind: RecordKind) -> bool {
    is_observation_class(kind)
        || matches!(
            kind,
            RecordKind::BolusDose
                | RecordKind::ExtravascularDose
                | RecordKind::InfusionStart
                | RecordKind::InfusionStop
                | RecordKind::ExtravascularInfusionStart
                | RecordKind::ExtravascularInfusionStop
        )
}

impl<T> crate::lane_seats::LaneSeed<T> for MammillaryLanes<T>
where
    T: JetAlgebra,
{
    type Over<U: JetAlgebra> = MammillaryLanes<U>;

    fn carriers(&self) -> Vec<&T> {
        std::iter::once(&self.central_volume)
            .chain(&self.eigenvalues)
            .chain(self.projectors.iter().flatten().flatten())
            .chain(&self.depot_rates)
            .chain(self.bolus_targets.iter().map(|(_, fraction)| fraction))
            .chain(self.zero_order_targets.iter().map(|(_, fraction)| fraction))
            .chain(&self.compartments)
            .chain(std::iter::once(&self.infusion_rate))
            .chain(&self.depot_amounts)
            .chain(&self.depot_forcing_rate)
            .collect()
    }

    fn with_carriers<U: JetAlgebra>(&self, carriers: Vec<U>) -> MammillaryLanes<U> {
        let mut take = crate::lane_seats::taking(carriers);
        // Fields in the order `carriers` lists them.
        let central_volume = take();
        let eigenvalues = self.eigenvalues.iter().map(|_| take()).collect();
        let projectors = self
            .projectors
            .iter()
            .map(|mode| {
                mode.iter()
                    .map(|row| row.iter().map(|_| take()).collect())
                    .collect()
            })
            .collect();
        let depot_rates = self.depot_rates.iter().map(|_| take()).collect();
        let bolus_targets = self
            .bolus_targets
            .iter()
            .map(|(depot, _)| (*depot, take()))
            .collect();
        let zero_order_targets = self
            .zero_order_targets
            .iter()
            .map(|(depot, _)| (*depot, take()))
            .collect();
        let compartments = self.compartments.iter().map(|_| take()).collect();
        let infusion_rate = take();
        let depot_amounts = self.depot_amounts.iter().map(|_| take()).collect();
        let depot_forcing_rate = self.depot_forcing_rate.iter().map(|_| take()).collect();
        MammillaryLanes {
            central_volume,
            eigenvalues,
            projectors,
            depot_rates,
            bolus_targets,
            zero_order_targets,
            compartments,
            infusion_rate,
            depot_amounts,
            depot_forcing_rate,
        }
    }
}

impl<T: JetAlgebra> LaneKernel<T> for MammillaryLanes<T> {
    fn executes(&self, kind: RecordKind) -> bool {
        lane_executable(kind)
    }

    fn advance(&mut self, elapsed: &Elapsed<T>) -> MaskOf<T> {
        let depot_rates: Vec<&T> = self.depot_rates.iter().collect();
        advance(
            &mut self.compartments,
            &mut self.depot_amounts,
            &Inputs {
                infusion_rate: &self.infusion_rate,
                depot_rates: &depot_rates,
                depot_forcing_rate: &self.depot_forcing_rate,
            },
            &Modes {
                eigenvalues: &self.eigenvalues,
                projectors: &self.projectors,
            },
            elapsed,
        );
        MaskOf::<T>::splat(false)
    }

    fn dose(&mut self, kind: RecordKind, lanes: MaskOf<T>, number: T::Scalar) -> MaskOf<T> {
        let dimension = self.infusion_rate.dimension();
        let none = MaskOf::<T>::splat(false);
        match kind {
            RecordKind::BolusDose => {
                let dosed = self.compartments[0].add(&T::from_value(number, dimension));
                assign_where(lanes, &mut self.compartments[0], dosed);
                none
            }
            RecordKind::InfusionStart => {
                let running = self.infusion_rate.add(&T::from_value(number, dimension));
                assign_where(lanes, &mut self.infusion_rate, running);
                none
            }
            RecordKind::InfusionStop => stop_rate(lanes, &mut self.infusion_rate, number),
            RecordKind::ExtravascularDose => {
                for (depot, fraction) in &self.bolus_targets {
                    let dosed = self.depot_amounts[*depot]
                        .add(&T::from_value(number, dimension).multiply(fraction));
                    assign_where(lanes, &mut self.depot_amounts[*depot], dosed);
                }
                // A kernel with no depot for it has no place for the dose: the scalar loop's
                // route table reports it.
                if self.bolus_targets.is_empty() {
                    lanes
                } else {
                    none
                }
            }
            RecordKind::ExtravascularInfusionStart => {
                for (depot, fraction) in &self.zero_order_targets {
                    let running = self.depot_forcing_rate[*depot]
                        .add(&T::from_value(number, dimension).multiply(fraction));
                    assign_where(lanes, &mut self.depot_forcing_rate[*depot], running);
                }
                if self.zero_order_targets.is_empty() {
                    lanes
                } else {
                    none
                }
            }
            RecordKind::ExtravascularInfusionStop => {
                let mut exceeds = none;
                for (depot, fraction) in &self.zero_order_targets {
                    let stopped = T::from_value(number, dimension).multiply(fraction);
                    exceeds = exceeds.or(stop_dual_rate(
                        lanes,
                        &mut self.depot_forcing_rate[*depot],
                        &stopped,
                    ));
                }
                exceeds
            }
            _ => lanes,
        }
    }

    fn read_out(&self, _endpoint: &[u32]) -> T {
        self.compartments[0].divide(&self.central_volume)
    }
}

#[cfg(test)]
mod tests {
    //! The mammillary step and doses in lanes: each lane is its subject's scalar step, and lanes
    //! do not touch each other, down to the sign of a zero (see the one-compartment tests for
    //! why whole passes do not show that).
    use super::super::lane_pass;
    use super::super::two_lanes::{negative_zero, pair, record, TwoLanes};
    use super::*;
    use crate::prepared::PreparedPopulation;
    use mantra_data::{compile_events, DoseAdministration, EventKind};
    use mantra_model::lanes::F64x;
    use mantra_model::{FirstOrderFixed, SecondOrderFixed};

    /// One lane's kernel with two compartments and two depots: modes, rates and state that are
    /// numbers a test chose (the step is arithmetic on them; nothing here needs them to be a
    /// decomposition of anything), shifted by `shift` so that two lanes differ in every entry.
    fn one<C: TwoLanes>(
        shift: f64,
        infusion: f64,
        forcing: f64,
        depot_rate: f64,
    ) -> MammillaryLanes<C::One> {
        let filled = |value: f64, derivative: f64| C::filled(value + shift, derivative + shift);
        MammillaryLanes {
            central_volume: filled(12.0, 0.25),
            eigenvalues: vec![C::filled(-0.9 - shift, 0.1), C::filled(-0.05 - shift, -0.2)],
            projectors: vec![
                vec![
                    vec![filled(0.7, 0.01), filled(0.2, -0.02)],
                    vec![filled(0.4, 0.03), filled(0.3, 0.04)],
                ],
                vec![
                    vec![filled(0.3, -0.01), filled(-0.2, 0.02)],
                    vec![filled(-0.4, -0.03), filled(0.7, -0.04)],
                ],
            ],
            depot_rates: vec![C::filled(depot_rate, 0.3), filled(0.4, -0.1)],
            bolus_targets: vec![(0, filled(0.6, 0.05)), (1, filled(0.4, -0.05))],
            zero_order_targets: vec![(1, C::filled(1.0, 0.0))],
            compartments: vec![filled(40.0, 0.5), filled(15.0, -0.5)],
            infusion_rate: C::filled(infusion, 0.0),
            depot_amounts: vec![filled(25.0, 0.2), filled(5.0, 0.1)],
            depot_forcing_rate: vec![C::filled(0.0, 0.0), C::filled(forcing, 0.0)],
        }
    }

    /// Two scalar kernels of one shape as one kernel of two lanes.
    fn lanes<C: TwoLanes>(
        a: &MammillaryLanes<C::One>,
        b: &MammillaryLanes<C::One>,
    ) -> MammillaryLanes<C> {
        let both = |entry: &dyn Fn(&MammillaryLanes<C::One>) -> &C::One| {
            pair::<C>(entry(a).clone(), entry(b).clone())
        };
        type Indexed<'a, One> = &'a dyn Fn(&MammillaryLanes<One>, usize) -> &One;
        let each = |count: usize, entry: Indexed<'_, C::One>| {
            (0..count)
                .map(|i| both(&|k| entry(k, i)))
                .collect::<Vec<C>>()
        };
        MammillaryLanes {
            central_volume: both(&|k| &k.central_volume),
            eigenvalues: each(2, &|k, i| &k.eigenvalues[i]),
            projectors: (0..2)
                .map(|m| {
                    (0..2)
                        .map(|r| each(2, &|k, c| &k.projectors[m][r][c]))
                        .collect()
                })
                .collect(),
            depot_rates: each(2, &|k, i| &k.depot_rates[i]),
            bolus_targets: (0..2)
                .map(|i| (i, both(&|k| &k.bolus_targets[i].1)))
                .collect(),
            zero_order_targets: vec![(1, both(&|k| &k.zero_order_targets[0].1))],
            compartments: each(2, &|k, i| &k.compartments[i]),
            infusion_rate: both(&|k| &k.infusion_rate),
            depot_amounts: each(2, &|k, i| &k.depot_amounts[i]),
            depot_forcing_rate: each(2, &|k, i| &k.depot_forcing_rate[i]),
        }
    }

    /// Every amount a step or a dose can change, entry by entry.
    fn state_bits<C: TwoLanes>(kernel: &MammillaryLanes<C::One>) -> Vec<Vec<u64>> {
        kernel
            .compartments
            .iter()
            .chain(&kernel.depot_amounts)
            .chain(std::iter::once(&kernel.infusion_rate))
            .chain(&kernel.depot_forcing_rate)
            .map(C::bits)
            .collect()
    }

    fn lane_of<C: TwoLanes>(kernel: &MammillaryLanes<C>, lane: usize) -> MammillaryLanes<C::One> {
        let of = |entry: &C| entry.lane(lane);
        let all = |entries: &[C]| entries.iter().map(of).collect::<Vec<_>>();
        MammillaryLanes {
            central_volume: of(&kernel.central_volume),
            eigenvalues: all(&kernel.eigenvalues),
            projectors: kernel
                .projectors
                .iter()
                .map(|mode| mode.iter().map(|row| all(row)).collect())
                .collect(),
            depot_rates: all(&kernel.depot_rates),
            bolus_targets: kernel
                .bolus_targets
                .iter()
                .map(|(i, f)| (*i, of(f)))
                .collect(),
            zero_order_targets: kernel
                .zero_order_targets
                .iter()
                .map(|(i, f)| (*i, of(f)))
                .collect(),
            compartments: all(&kernel.compartments),
            infusion_rate: of(&kernel.infusion_rate),
            depot_amounts: all(&kernel.depot_amounts),
            depot_forcing_rate: all(&kernel.depot_forcing_rate),
        }
    }

    /// Each lane of a step is the scalar step of that lane's own numbers, where the lanes take
    /// different arms of everything the step chooses between: a term left out in one lane and
    /// computed in the other, the two forms of the convolution, and an interval of zero.
    fn each_lane_is_its_own_scalar_step<C: TwoLanes>() {
        // (lane 0, lane 1, their intervals): infusion rate, depot forcing rate and the first
        // depot's rate constant per lane. A depot rate of 0.9 is the first mode's eigenvalue
        // negated, which puts that lane on the near-cancellation form of the convolution.
        let cases = [
            (
                (0.0, 0.0, 0.9),
                (3.0, 2.0, 1.5),
                [1.5, 2.5],
                "a lane with no input and one with both",
            ),
            (
                (3.0, 0.0, 1.5),
                (0.0, 2.0, 1.5),
                [0.25, 40.0],
                "each lane with one input",
            ),
            (
                (3.0, 2.0, 0.9),
                (3.0, 2.0, 1.5),
                [1.5, 0.0],
                "a lane that has not moved",
            ),
            (
                (0.0, 0.0, 1.5),
                (0.0, 0.0, 1.5),
                [1.0, 3.0],
                "no input in either lane",
            ),
        ];
        for ((infusion_0, forcing_0, rate_0), (infusion_1, forcing_1, rate_1), elapsed, name) in
            cases
        {
            let a = one::<C>(0.0, infusion_0, forcing_0, rate_0);
            let b = one::<C>(0.125, infusion_1, forcing_1, rate_1);
            let mut laned = lanes::<C>(&a, &b);
            laned.advance(&Elapsed::Fixed(F64x(elapsed)));
            for (lane, mut scalar) in [(0, a), (1, b)] {
                let before = state_bits::<C>(&scalar);
                scalar.advance(&Elapsed::Fixed(elapsed[lane]));
                assert_eq!(
                    state_bits::<C>(&lane_of(&laned, lane)),
                    state_bits::<C>(&scalar),
                    "{name}: lane {lane}"
                );
                // Control: a lane that moved changed, and the one that did not kept its bits.
                assert_eq!(
                    state_bits::<C>(&scalar) == before,
                    elapsed[lane] == 0.0,
                    "{name}: lane {lane}"
                );
            }
        }

        // A lane that has not moved keeps amounts an added zero would change.
        let moving = one::<C>(0.0, 3.0, 2.0, 1.5);
        let mut still = one::<C>(0.125, 3.0, 2.0, 1.5);
        for amount in still
            .compartments
            .iter_mut()
            .chain(&mut still.depot_amounts)
        {
            *amount = negative_zero::<C>();
        }
        assert_ne!(
            C::bits(&negative_zero::<C>().add_positive_zero_owned()),
            C::bits(&negative_zero::<C>())
        );
        let mut laned = lanes::<C>(&moving, &still);
        laned.advance(&Elapsed::Fixed(F64x([1.5, 0.0])));
        assert_eq!(
            state_bits::<C>(&lane_of(&laned, 1)),
            state_bits::<C>(&still)
        );
    }

    #[test]
    fn each_lane_of_a_mammillary_step_is_its_own_scalar_step() {
        each_lane_is_its_own_scalar_step::<SecondOrderFixed<2, F64x<2>>>();
        each_lane_is_its_own_scalar_step::<FirstOrderFixed<2, F64x<2>>>();
    }

    fn a_record_touches_only_its_own_lane<C: TwoLanes>() {
        let (iv, extravascular) = (DoseAdministration::Iv, DoseAdministration::Extravascular);
        // Each dose with the amounts it changes: compartments, depot amounts, the infusion rate
        // and the depot forcing rates, in `state_bits` order.
        let doses = [
            (EventKind::BolusDose { amount: 7.0 }, vec![0]),
            (EventKind::ExtravascularDose { amount: 7.0 }, vec![2, 3]),
            (
                EventKind::InfusionStart {
                    rate: 7.0,
                    administration: iv,
                },
                vec![4],
            ),
            (
                EventKind::InfusionStop {
                    rate: 7.0,
                    administration: iv,
                },
                vec![4],
            ),
            (
                EventKind::InfusionStart {
                    rate: 7.0,
                    administration: extravascular,
                },
                vec![6],
            ),
            (
                EventKind::InfusionStop {
                    rate: 7.0,
                    administration: extravascular,
                },
                vec![6],
            ),
        ];
        // Lane 0 holds nine of everything (running rates a stop of seven does not exceed), its
        // derivative entries `-0.0`; lane 1 holds `-0.0` in every entry of every amount.
        let fill = |kernel: &mut MammillaryLanes<C::One>, with: &C::One| {
            for amount in kernel
                .compartments
                .iter_mut()
                .chain(&mut kernel.depot_amounts)
                .chain(std::iter::once(&mut kernel.infusion_rate))
                .chain(&mut kernel.depot_forcing_rate)
            {
                *amount = with.clone();
            }
        };
        let (mut dosed, mut untouched) =
            (one::<C>(0.0, 0.0, 0.0, 1.5), one::<C>(0.125, 0.0, 0.0, 1.5));
        fill(&mut dosed, &C::filled(9.0, -0.0));
        fill(&mut untouched, &negative_zero::<C>());
        // Control: adding the zero constant a masked dose would add changes lane 1's entries.
        assert_ne!(
            C::bits(&negative_zero::<C>().add(&<C::One as JetAlgebra>::constant(0.0, 2))),
            C::bits(&negative_zero::<C>())
        );
        for (dose, changes) in doses {
            // Everything is at time zero, so no lane is advanced and the amounts change only by
            // what a record does. Lane 0 takes the dose; lane 1 reads out twice.
            let population = compile_events(&[
                record("a", 0, 0, dose.clone()),
                record("a", 1, 1, EventKind::Observation { value: 1.0 }),
                record("b", 2, 0, EventKind::Observation { value: 1.0 }),
                record("b", 3, 1, EventKind::Observation { value: 1.0 }),
            ])
            .unwrap();
            let columns = PreparedPopulation::new(&population.subjects)
                .lowered_columns()
                .unwrap();
            let mut read_outs = Vec::new();
            let (faulted, after) = lane_pass(
                &columns,
                &[0, 1],
                lanes::<C>(&dosed, &untouched),
                |_, observing, _: &C| read_outs.push(observing),
            );
            assert!(!faulted.any(), "{dose:?}");
            assert_eq!(
                read_outs,
                [
                    MaskOf::<C>::from_lanes(|lane| lane == 1),
                    MaskOf::<C>::splat(true)
                ],
                "{dose:?}"
            );
            assert_eq!(
                state_bits::<C>(&lane_of(&after, 1)),
                state_bits::<C>(&untouched),
                "{dose:?} in lane 0 changed lane 1"
            );
            // Control: the dose acted, on the amounts it enters and on no other of its lane.
            let (was, is) = (
                state_bits::<C>(&dosed),
                state_bits::<C>(&lane_of(&after, 0)),
            );
            let changed: Vec<usize> = (0..was.len()).filter(|&at| was[at] != is[at]).collect();
            assert_eq!(changed, changes, "{dose:?}");
        }
    }

    #[test]
    fn a_mammillary_record_in_one_lane_leaves_the_other_lanes_bits() {
        a_record_touches_only_its_own_lane::<SecondOrderFixed<2, F64x<2>>>();
        a_record_touches_only_its_own_lane::<FirstOrderFixed<2, F64x<2>>>();
    }
}
