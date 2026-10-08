//! The one-compartment kernels that take intravenous boluses only, over one subject per lane:
//! Michaelis-Menten and zero-order elimination. Their state is one amount, their dose adds to
//! it, and they differ in how the amount is eliminated over an interval.

use mantra_model::lanes::{JetAlgebra, LaneMask, MaskOf};

use super::{assign_where, is_observation_class, Elapsed, LaneKernel};
use crate::prepared::RecordKind;

/// How a bolus-only kernel eliminates.
#[derive(Debug, Clone)]
pub(crate) enum Elimination<T: JetAlgebra> {
    /// `dA/dt = -Vmax * A / (Km + A)`. `carries_sensitivity` is the plan's: whether the declared
    /// baseline is a parameter, whose derivative an amount of exactly zero still carries.
    MichaelisMenten {
        vmax: T,
        km: T,
        carries_sensitivity: bool,
    },
    /// `dA/dt = -K0`, to zero and no further.
    ZeroOrder { k0: T },
}

/// A bolus-only kernel's parameters and its amount.
#[derive(Debug, Clone)]
pub(crate) struct BolusOnlyLanes<T: JetAlgebra> {
    pub elimination: Elimination<T>,
    pub volume: T,
    pub central: T,
}

/// Whether a bolus-only lane pass can execute a record of this kind. Anything else (a reset, a
/// dose resolved at execution, an analysis probe, a dose by another route) keeps its subject on
/// the scalar loop.
pub(crate) fn lane_executable(kind: RecordKind) -> bool {
    is_observation_class(kind) || kind == RecordKind::BolusDose
}

impl<T: JetAlgebra> crate::lane_seats::LaneSeed<T> for BolusOnlyLanes<T> {
    type Over<U: JetAlgebra> = BolusOnlyLanes<U>;

    fn carriers(&self) -> Vec<&T> {
        let elimination = match &self.elimination {
            Elimination::MichaelisMenten { vmax, km, .. } => vec![vmax, km],
            Elimination::ZeroOrder { k0 } => vec![k0],
        };
        elimination
            .into_iter()
            .chain([&self.volume, &self.central])
            .collect()
    }

    fn with_carriers<U: JetAlgebra>(&self, carriers: Vec<U>) -> BolusOnlyLanes<U> {
        let mut take = crate::lane_seats::taking(carriers);
        BolusOnlyLanes {
            elimination: match &self.elimination {
                Elimination::MichaelisMenten {
                    carries_sensitivity,
                    ..
                } => Elimination::MichaelisMenten {
                    vmax: take(),
                    km: take(),
                    carries_sensitivity: *carries_sensitivity,
                },
                Elimination::ZeroOrder { .. } => Elimination::ZeroOrder { k0: take() },
            },
            volume: take(),
            central: take(),
        }
    }
}

impl<T: JetAlgebra> LaneKernel<T> for BolusOnlyLanes<T> {
    fn executes(&self, kind: RecordKind) -> bool {
        lane_executable(kind)
    }

    fn advance(&mut self, elapsed: &Elapsed<T>) -> MaskOf<T> {
        match &self.elimination {
            Elimination::MichaelisMenten {
                vmax,
                km,
                carries_sensitivity,
            } => {
                let (advanced, refused) = super::michaelis_menten::advance(
                    &self.central,
                    vmax,
                    km,
                    elapsed,
                    *carries_sensitivity,
                );
                self.central = advanced;
                refused
            }
            Elimination::ZeroOrder { k0 } => {
                self.central = super::zero_order::advance(&self.central, k0, elapsed);
                MaskOf::<T>::splat(false)
            }
        }
    }

    fn dose(&mut self, kind: RecordKind, lanes: MaskOf<T>, number: T::Scalar) -> MaskOf<T> {
        if kind != RecordKind::BolusDose {
            return lanes;
        }
        let dosed = self
            .central
            .add(&T::from_value(number, self.central.dimension()));
        assign_where(lanes, &mut self.central, dosed);
        MaskOf::<T>::splat(false)
    }

    fn read_out(&self, _endpoint: &[u32]) -> T {
        self.central.divide(&self.volume)
    }
}

#[cfg(test)]
mod tests {
    //! The bolus-only kernels in lanes: each lane of a step is its subject's scalar step where
    //! the lanes take different arms, and lanes do not touch each other, down to the sign of a
    //! zero.
    use super::super::two_lanes::{negative_zero, pair, record, TwoLanes};
    use super::super::{lane_pass, michaelis_menten, zero_order};
    use super::*;
    use crate::prepared::PreparedPopulation;
    use mantra_data::{compile_events, EventKind};
    use mantra_model::lanes::F64x;
    use mantra_model::{FirstOrderFixed, SecondOrderFixed};

    fn michaelis_menten_lanes_are_their_scalar_steps<C: TwoLanes>() {
        let amount = |value: f64| C::filled(value, 0.3);
        // (lane 0, lane 1): amount, Km, interval; whether a baseline carries sensitivity; which
        // lanes the scalar step refuses.
        let cases = [
            (
                (amount(40.0), 2.0, 1.5),
                (amount(7.0), 3.0, 0.25),
                false,
                [false, false],
                "two amounts",
            ),
            (
                (amount(0.0), 2.0, 1.5),
                (amount(7.0), 3.0, 0.25),
                true,
                [false, false],
                "a zero that carries sensitivity beside an amount",
            ),
            (
                (amount(0.0), 2.0, 1.5),
                (amount(7.0), 3.0, 0.25),
                false,
                [false, false],
                "a zero that carries none beside an amount",
            ),
            (
                (amount(0.0), 2.0, 1.5),
                (amount(0.0), 3.0, 0.25),
                true,
                [false, false],
                "two zeros that carry sensitivity",
            ),
            (
                (amount(-1.0), 2.0, 1.5),
                (amount(7.0), 3.0, 0.25),
                true,
                [false, false],
                "a negative amount beside an amount",
            ),
            (
                (amount(40.0), 2.0, 0.0),
                (amount(7.0), 3.0, 0.25),
                false,
                [false, false],
                "a lane that has not moved",
            ),
            (
                (amount(40.0), -2.0, 1.5),
                (amount(7.0), 3.0, 0.25),
                false,
                [true, false],
                "a Km that is not positive in one lane",
            ),
            (
                (amount(40.0), -2.0, 0.0),
                (amount(7.0), 3.0, 0.25),
                false,
                [false, false],
                "that Km in a lane that has not moved",
            ),
            (
                (amount(0.0), -2.0, 1.5),
                (amount(7.0), 3.0, 0.25),
                true,
                [false, false],
                "that Km under a zero amount, which takes no logarithm of it",
            ),
        ];
        for ((a0, km0, t0), (a1, km1, t1), carries, refused, name) in cases {
            let vmax = [C::filled(5.0, 0.2), C::filled(4.0, -0.1)];
            let km = [C::filled(km0, 0.1), C::filled(km1, 0.05)];
            let (laned, laned_refused) = michaelis_menten::advance(
                &pair::<C>(a0.clone(), a1.clone()),
                &pair::<C>(vmax[0].clone(), vmax[1].clone()),
                &pair::<C>(km[0].clone(), km[1].clone()),
                &Elapsed::Fixed(F64x([t0, t1])),
                carries,
            );
            let mut moved = 0;
            for (lane, (a, t)) in [(a0, t0), (a1, t1)].into_iter().enumerate() {
                let (scalar, scalar_refused) = michaelis_menten::advance(
                    &a,
                    &vmax[lane],
                    &km[lane],
                    &Elapsed::Fixed(t),
                    carries,
                );
                assert_eq!(scalar_refused, refused[lane], "{name}: lane {lane}");
                assert_eq!(
                    laned_refused.lane(lane),
                    refused[lane],
                    "{name}: lane {lane}"
                );
                if !refused[lane] {
                    assert_eq!(
                        C::bits(&laned.lane(lane)),
                        C::bits(&scalar),
                        "{name}: lane {lane}"
                    );
                }
                moved += usize::from(C::bits(&scalar) != C::bits(&a));
            }
            // Control: some lane of every case is advanced.
            assert!(moved > 0, "{name}");
        }

        // A lane that has not moved keeps an amount an added zero would change.
        let still = negative_zero::<C>();
        let (laned, _) = michaelis_menten::advance(
            &pair::<C>(amount(40.0), still.clone()),
            &pair::<C>(C::filled(5.0, 0.2), C::filled(4.0, -0.1)),
            &pair::<C>(C::filled(2.0, 0.1), C::filled(3.0, 0.05)),
            &Elapsed::Fixed(F64x([1.5, 0.0])),
            true,
        );
        assert_eq!(C::bits(&laned.lane(1)), C::bits(&still));
        assert_ne!(
            C::bits(&still.clone().add_positive_zero_owned()),
            C::bits(&still)
        );
    }

    fn zero_order_lanes_are_their_scalar_steps<C: TwoLanes>() {
        // (amount, K0, interval) per lane: an amount that lasts, one that runs out, one that
        // runs out exactly at the end of the interval, and a lane that has not moved.
        let lasts = (C::filled(40.0, 0.3), C::filled(2.0, 0.1), 1.5);
        let runs_out = (C::filled(3.0, 0.3), C::filled(2.0, 0.1), 4.0);
        let exactly = (C::filled(6.0, 0.3), C::filled(2.0, 0.1), 3.0);
        let still = (negative_zero::<C>(), C::filled(2.0, 0.1), 0.0);
        let cases = [
            (
                lasts.clone(),
                runs_out.clone(),
                "one lasts and one runs out",
            ),
            (exactly.clone(), lasts.clone(), "one runs out exactly"),
            (
                runs_out.clone(),
                exactly,
                "one runs out and one runs out exactly",
            ),
            (lasts, still, "a lane that has not moved"),
        ];
        let mut outcomes = std::collections::BTreeSet::new();
        for ((a0, k0, t0), (a1, k1, t1), name) in cases {
            let laned = zero_order::advance(
                &pair::<C>(a0.clone(), a1.clone()),
                &pair::<C>(k0.clone(), k1.clone()),
                &Elapsed::Fixed(F64x([t0, t1])),
            );
            for (lane, (a, k, t)) in [(a0, k0, t0), (a1, k1, t1)].into_iter().enumerate() {
                let scalar = zero_order::advance(&a, &k, &Elapsed::Fixed(t));
                assert_eq!(
                    C::bits(&laned.lane(lane)),
                    C::bits(&scalar),
                    "{name}: lane {lane}"
                );
                outcomes.insert(C::bits(&scalar));
            }
        }
        // Control: the cases reach an amount that lasted, the zero constant, the mean of the two
        // at the tie and the untouched `-0.0`.
        assert!(outcomes.len() >= 4);
    }

    fn a_bolus_touches_only_its_own_lane<C: TwoLanes>(michaelis_menten: bool) {
        let same = |value: f64| pair::<C>(C::filled(value, 0.25), C::filled(value, 0.25));
        let untouched = negative_zero::<C>();
        let dosed = C::filled(9.0, -0.0);
        // Everything is at time zero, so no lane is advanced. Lane 0 takes the dose; lane 1
        // reads out twice.
        let population = compile_events(&[
            record("a", 0, 0, EventKind::BolusDose { amount: 7.0 }),
            record("a", 1, 1, EventKind::Observation { value: 1.0 }),
            record("b", 2, 0, EventKind::Observation { value: 1.0 }),
            record("b", 3, 1, EventKind::Observation { value: 1.0 }),
        ])
        .unwrap();
        let columns = PreparedPopulation::new(&population.subjects)
            .lowered_columns()
            .unwrap();
        let kernel = BolusOnlyLanes {
            elimination: if michaelis_menten {
                Elimination::MichaelisMenten {
                    vmax: same(5.0),
                    km: same(2.0),
                    carries_sensitivity: true,
                }
            } else {
                Elimination::ZeroOrder { k0: same(2.0) }
            },
            volume: same(10.0),
            central: pair::<C>(dosed.clone(), untouched.clone()),
        };
        let (faulted, after) = lane_pass(&columns, &[0, 1], kernel, |_, _, _: &C| {});
        assert!(!faulted.any());
        assert_eq!(C::bits(&after.central.lane(1)), C::bits(&untouched));
        // Control: the dose acted in its own lane.
        assert_ne!(C::bits(&after.central.lane(0)), C::bits(&dosed));
        assert_ne!(
            C::bits(&untouched.add(&<C::One as JetAlgebra>::constant(0.0, 2))),
            C::bits(&untouched)
        );
    }

    #[test]
    fn each_lane_of_a_bolus_only_step_is_its_own_scalar_step() {
        michaelis_menten_lanes_are_their_scalar_steps::<SecondOrderFixed<2, F64x<2>>>();
        michaelis_menten_lanes_are_their_scalar_steps::<FirstOrderFixed<2, F64x<2>>>();
        zero_order_lanes_are_their_scalar_steps::<SecondOrderFixed<2, F64x<2>>>();
        zero_order_lanes_are_their_scalar_steps::<FirstOrderFixed<2, F64x<2>>>();
    }

    #[test]
    fn a_bolus_in_one_lane_leaves_the_other_lanes_bits() {
        for michaelis_menten in [true, false] {
            a_bolus_touches_only_its_own_lane::<SecondOrderFixed<2, F64x<2>>>(michaelis_menten);
            a_bolus_touches_only_its_own_lane::<FirstOrderFixed<2, F64x<2>>>(michaelis_menten);
        }
    }
}
