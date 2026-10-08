//! A lane of a lane carrier is the scalar carrier, bit for bit.
//!
//! `DualNumber` is not imported here: the scalar side is taken through `JetAlgebra` too, which is
//! the blanket implementation every scalar kernel caller goes through.

use super::{branch, F64x, JetAlgebra, LaneMask, LaneScalar, MaskX};
use crate::{FirstOrderFixed, SecondOrderFixed};

/// A deterministic stream of values in `[lo, hi)`.
struct Stream(u64);

impl Stream {
    fn next(&mut self, lo: f64, hi: f64) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        lo + (hi - lo) * ((self.0 >> 11) as f64 / (1u64 << 53) as f64)
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next(0.0, bound as f64) as usize).min(bound - 1)
    }
}

/// The bits of a number, with every NaN one value: a NaN's sign and payload are not a property of
/// the computation (they differ between two compilations of one expression).
fn bits_of(value: f64) -> u64 {
    if value.is_nan() {
        f64::NAN.to_bits()
    } else {
        value.to_bits()
    }
}

/// A lane carrier and the scalar carrier each of its lanes is.
trait Lanes<const L: usize>: JetAlgebra<Scalar = F64x<L>> + Copy {
    type One: JetAlgebra<Scalar = f64> + Copy;
    const NAME: &'static str;
    const WIDTH: usize;

    /// Every stored entry: the value, then the derivative entries.
    fn entries(one: &Self::One) -> Vec<f64>;
    fn from_entries(entries: &[f64]) -> Self::One;
    fn pack(lanes: &[Self::One]) -> Self;
    fn one(&self, lane: usize) -> Self::One;
    /// The scalar carrier's own logarithm (`None` where it reports an error) and maximum,
    /// through `DualNumber`.
    fn scalar_log(one: &Self::One) -> Option<Self::One>;
    fn scalar_max(left: &Self::One, right: &Self::One) -> Self::One;
}

impl<const N: usize, const L: usize> Lanes<L> for SecondOrderFixed<N, F64x<L>> {
    type One = SecondOrderFixed<N>;
    const NAME: &'static str = "SecondOrderFixed";
    const WIDTH: usize = N;

    fn entries(one: &Self::One) -> Vec<f64> {
        let mut out = vec![one.value];
        out.extend(one.gradient);
        out.extend(one.hessian.iter().flatten());
        out
    }

    fn from_entries(entries: &[f64]) -> Self::One {
        let mut one = <SecondOrderFixed<N> as JetAlgebra>::constant(entries[0], N);
        one.gradient.copy_from_slice(&entries[1..1 + N]);
        for i in 0..N {
            one.hessian[i].copy_from_slice(&entries[1 + N + i * N..1 + N + (i + 1) * N]);
        }
        one
    }

    fn pack(lanes: &[Self::One]) -> Self {
        Self::from_lanes(|lane| lanes[lane])
    }

    fn one(&self, lane: usize) -> Self::One {
        self.lane(lane)
    }

    fn scalar_log(one: &Self::One) -> Option<Self::One> {
        crate::DualNumber::log(one).ok()
    }

    fn scalar_max(left: &Self::One, right: &Self::One) -> Self::One {
        crate::DualNumber::max(left, right)
    }
}

impl<const N: usize, const L: usize> Lanes<L> for FirstOrderFixed<N, F64x<L>> {
    type One = FirstOrderFixed<N>;
    const NAME: &'static str = "FirstOrderFixed";
    const WIDTH: usize = N;

    fn entries(one: &Self::One) -> Vec<f64> {
        let mut out = vec![one.value];
        out.extend(one.derivatives);
        out
    }

    fn from_entries(entries: &[f64]) -> Self::One {
        let mut one = <FirstOrderFixed<N> as JetAlgebra>::constant(entries[0], N);
        one.derivatives.copy_from_slice(&entries[1..1 + N]);
        one
    }

    fn pack(lanes: &[Self::One]) -> Self {
        Self::from_lanes(|lane| lanes[lane])
    }

    fn one(&self, lane: usize) -> Self::One {
        self.lane(lane)
    }

    fn scalar_log(one: &Self::One) -> Option<Self::One> {
        crate::DualNumber::log(one).ok()
    }

    fn scalar_max(left: &Self::One, right: &Self::One) -> Self::One {
        crate::DualNumber::max(left, right)
    }
}

fn bits<const L: usize, C: Lanes<L>>(one: &C::One) -> Vec<u64> {
    C::entries(one).into_iter().map(bits_of).collect()
}

/// A scalar carrier with a value in `[lo, hi)` and derivative entries in `[-2, 2)`. One round in
/// eight puts a signed zero, an infinity or a NaN in one entry, so the lane arithmetic is held to
/// the scalar where the scalar result is a signed zero or not finite.
fn random<const L: usize, C: Lanes<L>>(stream: &mut Stream, lo: f64, hi: f64) -> C::One {
    let template = <C::One as JetAlgebra>::constant(0.0, C::WIDTH);
    let mut entries = C::entries(&template);
    entries[0] = stream.next(lo, hi);
    for entry in entries.iter_mut().skip(1) {
        *entry = stream.next(-2.0, 2.0);
    }
    if stream.below(8) == 0 {
        let special = [0.0, -0.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN];
        let at = stream.below(entries.len());
        entries[at] = special[stream.below(special.len())];
    }
    C::from_entries(&entries)
}

fn agree<const L: usize, C: Lanes<L>>(label: &str, lanes: &C, scalar: impl Fn(usize) -> C::One) {
    for lane in 0..L {
        assert_eq!(
            bits::<L, C>(&lanes.one(lane)),
            bits::<L, C>(&scalar(lane)),
            "{} of width {}: lane {lane} of {L} is not the scalar `{label}`",
            C::NAME,
            C::WIDTH
        );
    }
}

fn every_operation_matches<const L: usize, C: Lanes<L>>() {
    let mut stream = Stream(0x9e37_79b9_7f4a_7c15 ^ ((C::WIDTH as u64) << 8) ^ L as u64);
    for _ in 0..200 {
        // Control: neighbouring lanes hold different operands (a draw that repeats its
        // neighbour, which two special values in a carrier of one entry can, is drawn again), so
        // an operation that read a neighbouring lane, or one lane for all, would not pass.
        let mut a: Vec<C::One> = Vec::new();
        while a.len() < L {
            let next = random::<L, C>(&mut stream, 0.2, 3.0);
            if a.last()
                .is_none_or(|last| bits::<L, C>(last) != bits::<L, C>(&next))
            {
                a.push(next);
            }
        }
        let b: Vec<C::One> = (0..L)
            .map(|_| random::<L, C>(&mut stream, 0.2, 3.0))
            .collect();
        let (la, lb) = (C::pack(&a), C::pack(&b));
        for lane in 1..L {
            assert_ne!(bits::<L, C>(&a[lane]), bits::<L, C>(&a[lane - 1]));
        }
        agree("round trip", &la, |lane| a[lane]);

        agree("add", &la.add(&lb), |lane| a[lane].add(&b[lane]));
        agree("add_owned", &la.add_owned(&lb), |lane| {
            a[lane].add_owned(&b[lane])
        });
        agree("subtract", &la.subtract(&lb), |lane| {
            a[lane].subtract(&b[lane])
        });
        agree("subtract_owned", &la.subtract_owned(&lb), |lane| {
            a[lane].subtract_owned(&b[lane])
        });
        agree("multiply", &la.multiply(&lb), |lane| {
            a[lane].multiply(&b[lane])
        });
        agree("multiply_owned", &la.multiply_owned(&lb), |lane| {
            a[lane].multiply_owned(&b[lane])
        });
        agree("divide", &la.divide(&lb), |lane| a[lane].divide(&b[lane]));
        agree("divide_owned", &la.divide_owned(&lb), |lane| {
            a[lane].divide_owned(&b[lane])
        });

        let factor = stream.next(-3.0, 3.0);
        agree("scale", &la.scale(factor), |lane| a[lane].scale(factor));
        agree("scale_owned", &la.scale_owned(factor), |lane| {
            a[lane].scale_owned(factor)
        });
        let factors: [f64; L] = std::array::from_fn(|_| stream.next(-3.0, 3.0));
        agree("scale_by", &la.scale_by(F64x(factors)), |lane| {
            a[lane].scale_by(factors[lane])
        });
        agree(
            "scale_by_owned",
            &la.scale_by_owned(F64x(factors)),
            |lane| a[lane].scale_by_owned(factors[lane]),
        );

        agree("exp", &la.exp(), |lane| a[lane].exp());
        agree("exp_owned", &la.exp_owned(), |lane| a[lane].exp_owned());
        // The logarithm of each lane the scalar carrier takes one of, and the lanes it refuses
        // named. Shifted operands put values on both sides of zero.
        for shift in [0.0, -1.0] {
            let shifted: Vec<C::One> = a
                .iter()
                .map(|one| one.add(&<C::One as JetAlgebra>::constant(shift, C::WIDTH)))
                .collect();
            let (log, refused) = C::pack(&shifted).log();
            for (lane, one) in shifted.iter().enumerate() {
                match C::scalar_log(one) {
                    Some(scalar) => {
                        assert!(!refused.lane(lane), "log, lane {lane}");
                        assert_eq!(
                            bits::<L, C>(&log.one(lane)),
                            bits::<L, C>(&scalar),
                            "log, lane {lane}"
                        );
                    }
                    None => assert!(refused.lane(lane), "log, lane {lane}"),
                }
            }
        }
        agree("max", &crate::lanes::max(&la, &lb), |lane| {
            C::scalar_max(&a[lane], &b[lane])
        });
        agree("max with itself", &crate::lanes::max(&la, &la), |lane| {
            C::scalar_max(&a[lane], &a[lane])
        });
        agree(
            "add_positive_zero_owned",
            &la.add_positive_zero_owned(),
            |lane| a[lane].add_positive_zero_owned(),
        );

        let finite = la.is_finite();
        let mask = MaskX(std::array::from_fn(|_| stream.below(2) == 0));
        let selected = C::select(mask, &la, &lb);
        for lane in 0..L {
            assert_eq!(
                finite.lane(lane),
                a[lane].is_finite(),
                "is_finite, lane {lane}"
            );
            let kept = if mask.lane(lane) { a[lane] } else { b[lane] };
            assert_eq!(
                bits::<L, C>(&selected.one(lane)),
                bits::<L, C>(&kept),
                "select, lane {lane}"
            );
        }

        let from_value = C::from_value(F64x(factors), C::WIDTH);
        agree("from_value", &from_value, |lane| {
            <C::One as JetAlgebra>::constant(factors[lane], C::WIDTH)
        });
        agree("constant", &C::constant(factor, C::WIDTH), |_| {
            <C::One as JetAlgebra>::constant(factor, C::WIDTH)
        });
    }
}

/// `+0.0` in every entry is told from `-0.0` in one, lane by lane.
fn positive_zero_is_told_lane_by_lane<const L: usize, C: Lanes<L>>() {
    let zero = <C::One as JetAlgebra>::constant(0.0, C::WIDTH);
    let entries = C::entries(&zero).len();
    for at in 0..entries {
        for other in [-0.0, 1.0e-300, f64::NAN] {
            let mut changed = C::entries(&zero);
            changed[at] = other;
            let changed = C::from_entries(&changed);
            // Lane 0 holds the changed entry, every other lane the zero.
            let lanes: Vec<C::One> = (0..L)
                .map(|lane| if lane == 0 { changed } else { zero })
                .collect();
            let mask = C::pack(&lanes).is_positive_zero();
            for (lane, one) in lanes.iter().enumerate() {
                assert_eq!(mask.lane(lane), lane != 0, "entry {at}, lane {lane}");
                // The scalar carrier's own answer is the lane's.
                assert_eq!(one.is_positive_zero(), lane != 0);
            }
        }
    }
}

/// A lane is an exact zero where its scalar carrier says it is: a zero of either sign in the value
/// and in every gradient entry, whatever a second-order entry holds.
fn exact_zero_is_told_lane_by_lane<const L: usize, C: Lanes<L>>() {
    let zero = <C::One as JetAlgebra>::constant(0.0, C::WIDTH);
    let entries = C::entries(&zero).len();
    for at in 0..entries {
        for other in [-0.0, 1.0e-300, f64::NAN] {
            let mut changed = C::entries(&zero);
            changed[at] = other;
            let changed = C::from_entries(&changed);
            // Lane 0 holds the changed entry, every other lane the zero.
            let lanes: Vec<C::One> = (0..L)
                .map(|lane| if lane == 0 { changed } else { zero })
                .collect();
            let mask = C::pack(&lanes).is_exact_zero();
            // The value and the gradient are the first `1 + WIDTH` entries.
            let looked_at = at <= C::WIDTH;
            let still_zero = !looked_at || other == 0.0;
            for (lane, one) in lanes.iter().enumerate() {
                let expected = lane != 0 || still_zero;
                assert_eq!(mask.lane(lane), expected, "entry {at}, lane {lane}");
                // The scalar carrier's own answer is the lane's.
                assert_eq!(one.is_exact_zero(), expected, "entry {at}, lane {lane}");
            }
        }
    }
}

macro_rules! over_widths_and_lanes {
    ($check:ident, $carrier:ident, [$($n:literal),*], $lanes:tt) => {
        $(over_widths_and_lanes!(@lanes $check, $carrier, $n, $lanes);)*
    };
    (@lanes $check:ident, $carrier:ident, $n:literal, [$($l:literal),*]) => {
        $($check::<$l, $carrier<$n, F64x<$l>>>();)*
    };
}

#[test]
fn lanes_match_the_scalar_carrier_bit_for_bit() {
    over_widths_and_lanes!(
        every_operation_matches,
        SecondOrderFixed,
        [0, 1, 2, 3, 5, 9],
        [1, 2, 4, 8]
    );
    over_widths_and_lanes!(
        every_operation_matches,
        FirstOrderFixed,
        [0, 1, 2, 3, 6, 10],
        [1, 2, 4, 8]
    );
}

#[test]
fn a_lane_is_an_exact_zero_exactly_when_its_scalar_carrier_is() {
    over_widths_and_lanes!(
        exact_zero_is_told_lane_by_lane,
        SecondOrderFixed,
        [0, 1, 3],
        [1, 2, 4]
    );
    over_widths_and_lanes!(
        exact_zero_is_told_lane_by_lane,
        FirstOrderFixed,
        [0, 1, 3],
        [1, 2, 4]
    );
}

#[test]
fn a_lane_is_positive_zero_exactly_when_its_scalar_carrier_is() {
    over_widths_and_lanes!(
        positive_zero_is_told_lane_by_lane,
        SecondOrderFixed,
        [0, 1, 3],
        [1, 2, 4]
    );
    over_widths_and_lanes!(
        positive_zero_is_told_lane_by_lane,
        FirstOrderFixed,
        [0, 1, 3],
        [1, 2, 4]
    );
}

/// The comparison the tests above rest on tells a lane from its neighbour: a carrier whose lanes
/// were rotated by one is caught.
#[test]
fn a_lane_holding_its_neighbours_result_is_caught() {
    let mut stream = Stream(7);
    type C = SecondOrderFixed<3, F64x<4>>;
    let a: Vec<SecondOrderFixed<3>> = (0..4)
        .map(|_| random::<4, C>(&mut stream, 0.2, 3.0))
        .collect();
    let rotated: Vec<SecondOrderFixed<3>> = (0..4).map(|lane| a[(lane + 1) % 4]).collect();
    let result = std::panic::catch_unwind(|| {
        agree::<4, C>("exp", &C::pack(&rotated).exp(), |lane| a[lane].exp());
    });
    assert!(result.is_err());
}

#[test]
fn a_branch_runs_the_arm_every_lane_takes_and_both_only_when_lanes_differ() {
    use std::cell::Cell;
    type One = FirstOrderFixed<2>;
    type Four = FirstOrderFixed<2, F64x<4>>;
    let runs = Cell::new((0usize, 0usize));
    let count = |set: bool| {
        let (a, b) = runs.get();
        runs.set(if set { (a + 1, b) } else { (a, b + 1) });
    };

    // One lane: exactly the arm an `if` would run.
    for mask in [true, false] {
        runs.set((0, 0));
        let taken: One = branch(
            mask,
            || {
                count(true);
                <One as JetAlgebra>::constant(1.0, 2)
            },
            || {
                count(false);
                <One as JetAlgebra>::constant(2.0, 2)
            },
        );
        assert_eq!(runs.get(), if mask { (1, 0) } else { (0, 1) });
        assert_eq!(taken.value, if mask { 1.0 } else { 2.0 });
    }

    // Several lanes: one arm when they agree, both when they do not, each lane keeping its own.
    for (mask, expected_runs) in [
        ([true; 4], (1, 0)),
        ([false; 4], (0, 1)),
        ([true, false, false, true], (1, 1)),
    ] {
        runs.set((0, 0));
        let taken: Four = branch(
            MaskX(mask),
            || {
                count(true);
                Four::constant(1.0, 2)
            },
            || {
                count(false);
                Four::constant(2.0, 2)
            },
        );
        assert_eq!(runs.get(), expected_runs);
        for (lane, set) in mask.into_iter().enumerate() {
            assert_eq!(taken.value.lane(lane), if set { 1.0 } else { 2.0 });
        }
    }
}

#[test]
fn masks_combine_lane_by_lane() {
    let a = MaskX([true, true, false, false]);
    let b = MaskX([true, false, true, false]);
    assert_eq!(a.and(b), MaskX([true, false, false, false]));
    assert_eq!(a.or(b), MaskX([true, true, true, false]));
    assert_eq!(a.not(), MaskX([false, false, true, true]));
    assert!(!a.all() && a.any() && !a.and(a.not()).any() && a.or(a.not()).all());
    assert_eq!(<MaskX<4> as LaneMask>::splat(true), MaskX([true; 4]));
    // One lane is a `bool`.
    assert!(true.all() && true.any() && !false.any() && true.and(true) && !true.not());
    let values = F64x([1.0, -0.0, 0.0, f64::NAN]);
    assert_eq!(
        values.is_positive_zero(),
        MaskX([false, false, true, false])
    );
    assert_eq!(values.is_finite(), MaskX([true, true, true, false]));
    assert_eq!(
        values.less_than(F64x::splat(0.5)),
        MaskX([false, true, true, false])
    );
    assert_eq!(
        values.at_most(F64x::splat(0.0)),
        MaskX([false, true, true, false])
    );
    assert_eq!(
        values.equals(F64x::splat(0.0)),
        MaskX([false, true, true, false])
    );
    assert_eq!(values.equals(values), MaskX([true, true, true, false]));
    // `and_then` asks for its second operand only while a lane is still set.
    let asked = std::cell::Cell::new(0);
    let ask = || {
        asked.set(asked.get() + 1);
        MaskX([true, false, true, false])
    };
    assert_eq!(MaskX([false; 4]).and_then(ask), MaskX([false; 4]));
    assert_eq!(asked.get(), 0);
    assert_eq!(a.and_then(ask), MaskX([true, false, false, false]));
    assert_eq!(asked.get(), 1);
    assert!(!false.and_then(|| unreachable!()));
}

#[test]
fn a_branch_on_an_owned_value_gives_each_lane_its_own_arm() {
    type Four = FirstOrderFixed<2, F64x<4>>;
    let input = Four::from_value(F64x([1.0, 2.0, 3.0, 4.0]), 2);
    for mask in [[true; 4], [false; 4], [false, true, true, false]] {
        let taken = super::branch_on(
            MaskX(mask),
            input,
            |value: Four| value.scale(10.0),
            |value: Four| value.scale(-1.0),
        );
        for (lane, set) in mask.into_iter().enumerate() {
            let own = input.value.lane(lane);
            assert_eq!(taken.value.lane(lane), if set { own * 10.0 } else { -own });
        }
    }
    type One = FirstOrderFixed<2>;
    let one = <One as JetAlgebra>::constant(3.0, 2);
    let taken = super::branch_on(true, one, |v: One| v.scale(10.0), |_: One| unreachable!());
    assert_eq!(taken.value, 30.0);
}

mod higher_order {
    //! The fourth-order carrier in lanes against the scalar carrier.

    use super::{bits_of, Stream};
    use crate::lanes::{F64x, JetAlgebra, LaneCarrier, LaneMask, MaskX};
    use crate::{
        retained_indices_order3, retained_indices_order4, Grading, GradingPolicy, HigherOrderDual,
    };

    /// A carrier's shape: dimension, order and the gradings of its packed tensors.
    #[derive(Clone, Copy)]
    struct Shape {
        n: usize,
        max_order: u8,
        g3: Grading,
        g4: Grading,
    }

    fn shape(n: usize, max_order: u8, policy: GradingPolicy, theta_count: usize) -> Shape {
        Shape {
            n,
            max_order,
            g3: policy.tensor3_grading(theta_count),
            g4: policy.tensor4_grading(theta_count),
        }
    }

    /// A carrier of `shape` with a value in `[lo, hi)` and every stored derivative entry in
    /// `[-2, 2)`; one in eight has a signed zero, an infinity or a NaN in one entry.
    fn random(stream: &mut Stream, shape: Shape, lo: f64, hi: f64) -> HigherOrderDual {
        let mut out =
            HigherOrderDual::dimension_zeros_graded(shape.n, shape.max_order, shape.g3, shape.g4);
        out.value = stream.next(lo, hi);
        for entry in out
            .d1
            .iter_mut()
            .chain(out.d2.as_flat_mut_slice())
            .chain(out.d3.as_packed_mut_slice())
            .chain(out.d4.as_packed_mut_slice())
        {
            *entry = stream.next(-2.0, 2.0);
        }
        if stream.below(8) == 0 {
            let special = [0.0, -0.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN];
            let value = special[stream.below(special.len())];
            let stored = out.d1.len() + out.d2.as_flat_slice().len() + out.d3.packed_len();
            let at = stream.below(stored + 1);
            if at == 0 {
                out.value = value;
            } else {
                let entry = out
                    .d1
                    .iter_mut()
                    .chain(out.d2.as_flat_mut_slice())
                    .chain(out.d3.as_packed_mut_slice())
                    .nth(at - 1)
                    .unwrap();
                *entry = value;
            }
        }
        out
    }

    /// Everything a carrier holds: its shape and every stored entry.
    fn shown(value: &HigherOrderDual) -> (u8, Grading, Grading, Vec<u64>) {
        let entries = std::iter::once(&value.value)
            .chain(&value.d1)
            .chain(value.d2.as_flat_slice())
            .chain(value.d3.as_packed_slice())
            .chain(value.d4.as_packed_slice())
            .map(|entry| bits_of(*entry))
            .collect();
        (
            value.max_order,
            value.d3.grading(),
            value.d4.grading(),
            entries,
        )
    }

    fn agree<const L: usize>(
        label: &str,
        lanes: &HigherOrderDual<F64x<L>>,
        scalar: impl Fn(usize) -> HigherOrderDual,
    ) {
        for lane in 0..L {
            assert_eq!(
                shown(&lanes.lane(lane)),
                shown(&scalar(lane)),
                "lane {lane} of {L} is not the scalar `{label}`"
            );
        }
    }

    /// `value` stored under the gradings of `shape`: the entries it holds at the slots `shape`
    /// retains. What a lane that keeps a dense constant holds once it shares a carrier with
    /// graded lanes.
    fn regraded(value: &HigherOrderDual, shape: Shape) -> HigherOrderDual {
        let mut out =
            HigherOrderDual::dimension_zeros_graded(shape.n, shape.max_order, shape.g3, shape.g4);
        out.value = value.value;
        out.d1.copy_from_slice(&value.d1);
        out.d2
            .as_flat_mut_slice()
            .copy_from_slice(value.d2.as_flat_slice());
        for &index in retained_indices_order3(shape.n, shape.g3).iter() {
            out.d3[index] = value.d3[index];
        }
        if shape.max_order >= 4 {
            for &index in retained_indices_order4(shape.n, shape.g4).iter() {
                out.d4[index] = value.d4[index];
            }
        }
        out
    }

    fn every_operation_matches<const L: usize>(shape: Shape) {
        type Lanes<const L: usize> = HigherOrderDual<F64x<L>>;
        let mut stream = Stream(0x51ed_270b ^ ((shape.n as u64) << 16) ^ L as u64);
        for round in 0..40 {
            let a: Vec<HigherOrderDual> = (0..L)
                .map(|_| random(&mut stream, shape, 0.2, 3.0))
                .collect();
            let b: Vec<HigherOrderDual> = (0..L)
                .map(|_| random(&mut stream, shape, 0.2, 3.0))
                .collect();
            let (la, lb): (Lanes<L>, Lanes<L>) = (
                LaneCarrier::from_lanes(|lane| a[lane].clone()),
                LaneCarrier::from_lanes(|lane| b[lane].clone()),
            );
            // Control: neighbouring lanes hold different operands.
            for lane in 1..L {
                assert_ne!(shown(&a[lane]), shown(&a[lane - 1]), "round {round}");
            }
            agree("round trip", &la, |lane| a[lane].clone());

            agree("add", &la.add(&lb), |lane| a[lane].add(&b[lane]));
            agree("add_owned", &la.clone().add_owned(&lb), |lane| {
                a[lane].clone().add_owned(&b[lane])
            });
            agree("subtract", &la.subtract(&lb), |lane| {
                a[lane].subtract(&b[lane])
            });
            agree("subtract_owned", &la.clone().subtract_owned(&lb), |lane| {
                a[lane].clone().subtract_owned(&b[lane])
            });
            agree("multiply", &la.multiply(&lb), |lane| {
                a[lane].multiply(&b[lane])
            });
            agree("multiply_owned", &la.clone().multiply_owned(&lb), |lane| {
                a[lane].clone().multiply_owned(&b[lane])
            });
            agree("divide", &la.divide(&lb), |lane| a[lane].divide(&b[lane]));
            agree("divide_owned", &la.clone().divide_owned(&lb), |lane| {
                a[lane].clone().divide_owned(&b[lane])
            });
            let factor = stream.next(-3.0, 3.0);
            agree("scale", &la.scale(factor), |lane| a[lane].scale(factor));
            let factors: [f64; L] = std::array::from_fn(|_| stream.next(-3.0, 3.0));
            agree("scale_by", &la.scale_by(F64x(factors)), |lane| {
                a[lane].scale_by(factors[lane])
            });
            agree(
                "scale_by_owned",
                &la.clone().scale_by_owned(F64x(factors)),
                |lane| a[lane].clone().scale_by_owned(factors[lane]),
            );
            agree("exp", &la.exp(), |lane| a[lane].exp());
            agree("exp_owned", &la.clone().exp_owned(), |lane| {
                a[lane].clone().exp_owned()
            });
            for shift in [0.0, -1.0] {
                let shifted: Vec<HigherOrderDual> = a
                    .iter()
                    .map(|one| one.add(&<HigherOrderDual as JetAlgebra>::constant(shift, shape.n)))
                    .collect();
                let packed: Lanes<L> = LaneCarrier::from_lanes(|lane| shifted[lane].clone());
                let (log, refused) = packed.log();
                for (lane, one) in shifted.iter().enumerate() {
                    match crate::DualNumber::log(one) {
                        Ok(scalar) => {
                            assert!(!refused.lane(lane), "log, lane {lane}");
                            assert_eq!(shown(&log.lane(lane)), shown(&scalar), "log, lane {lane}");
                        }
                        Err(_) => assert!(refused.lane(lane), "log, lane {lane}"),
                    }
                }
            }
            agree("max", &crate::lanes::max(&la, &lb), |lane| {
                crate::DualNumber::max(&a[lane], &b[lane])
            });
            agree("max with itself", &crate::lanes::max(&la, &la), |lane| {
                crate::DualNumber::max(&a[lane], &a[lane])
            });
            agree(
                "add_positive_zero_owned",
                &la.clone().add_positive_zero_owned(),
                |lane| a[lane].clone().add_positive_zero_owned(),
            );

            // A dense constant on either side of a graded operand, as a kernel's literals are.
            let constants: [f64; L] = std::array::from_fn(|_| stream.next(0.5, 2.0));
            let lc = Lanes::<L>::from_value(F64x(constants), shape.n);
            let constant =
                |lane: usize| <HigherOrderDual as JetAlgebra>::constant(constants[lane], shape.n);
            agree("add a constant", &la.add(&lc), |lane| {
                a[lane].add(&constant(lane))
            });
            agree("a constant plus", &lc.add(&la), |lane| {
                constant(lane).add(&a[lane])
            });
            agree("a constant minus", &lc.subtract(&la), |lane| {
                constant(lane).subtract(&a[lane])
            });
            agree("multiply by a constant", &la.multiply(&lc), |lane| {
                a[lane].multiply(&constant(lane))
            });
            agree("a constant times", &lc.multiply(&la), |lane| {
                constant(lane).multiply(&a[lane])
            });
            agree("a constant over", &lc.divide(&la), |lane| {
                constant(lane).divide(&a[lane])
            });

            let finite = la.is_finite();
            let zero = la.is_positive_zero();
            for (lane, one) in a.iter().enumerate() {
                assert_eq!(finite.lane(lane), one.is_finite(), "is_finite, lane {lane}");
                assert_eq!(zero.lane(lane), one.is_positive_zero());
            }
            // An exact zero is the scalar carrier's: its value alone, of either sign, whatever
            // its derivatives hold. Each lane in turn is given a zero value.
            for (zeroed, value) in (0..L).zip([0.0, -0.0].into_iter().cycle()) {
                let lanes: Vec<HigherOrderDual> = (0..L)
                    .map(|lane| {
                        let mut one = a[lane].clone();
                        if lane == zeroed {
                            one.value = value;
                        }
                        one
                    })
                    .collect();
                let packed: Lanes<L> = LaneCarrier::from_lanes(|lane| lanes[lane].clone());
                let exact = packed.is_exact_zero();
                for (lane, one) in lanes.iter().enumerate() {
                    assert_eq!(exact.lane(lane), crate::DualNumber::is_exact_zero(one));
                    if lane == zeroed {
                        assert!(exact.lane(lane), "a zero value, lane {lane}");
                    }
                }
            }
            let mask = MaskX(std::array::from_fn(|_| stream.below(2) == 0));
            agree("select", &Lanes::<L>::select(mask, &la, &lb), |lane| {
                if mask.lane(lane) {
                    a[lane].clone()
                } else {
                    b[lane].clone()
                }
            });
            // A lane that keeps a dense constant while another takes a graded value holds the
            // constant's entries under the graded value's gradings.
            let mixed = Lanes::<L>::select(mask, &lc, &la);
            assert_eq!(mixed.d3.grading(), shape.g3);
            agree(
                "select between a constant and a graded value",
                &mixed,
                |lane| {
                    let mut kept = if mask.lane(lane) {
                        regraded(&constant(lane), shape)
                    } else {
                        a[lane].clone()
                    };
                    kept.max_order = shape.max_order.min(4);
                    kept
                },
            );
        }
    }

    #[test]
    fn higher_order_lanes_match_the_scalar_carrier_bit_for_bit() {
        for shape in [
            shape(3, 4, GradingPolicy::Dense, 0),
            shape(6, 4, GradingPolicy::Hessian, 3),
            shape(5, 3, GradingPolicy::Gradient, 2),
            shape(6, 4, GradingPolicy::HessianVector, 3),
            shape(1, 4, GradingPolicy::Hessian, 0),
        ] {
            every_operation_matches::<1>(shape);
            every_operation_matches::<2>(shape);
            every_operation_matches::<4>(shape);
            every_operation_matches::<8>(shape);
        }
    }

    /// The control on the comparison: a lane carrier whose lanes were rotated by one is caught.
    #[test]
    fn a_higher_order_lane_holding_its_neighbours_result_is_caught() {
        let shape = shape(4, 4, GradingPolicy::Hessian, 2);
        let mut stream = Stream(11);
        let a: Vec<HigherOrderDual> = (0..4)
            .map(|_| random(&mut stream, shape, 0.2, 3.0))
            .collect();
        let rotated: HigherOrderDual<F64x<4>> =
            LaneCarrier::from_lanes(|lane| a[(lane + 1) % 4].clone());
        let result = std::panic::catch_unwind(|| {
            agree("exp", &rotated.exp(), |lane| a[lane].exp());
        });
        assert!(result.is_err());
    }

    #[test]
    #[should_panic(expected = "one shape")]
    fn lanes_of_different_shapes_are_refused() {
        let graded =
            HigherOrderDual::dimension_zeros_graded(3, 4, Grading::hessian(1), Grading::hessian(1));
        let dense = <HigherOrderDual as JetAlgebra>::constant(1.0, 3);
        let _: HigherOrderDual<F64x<2>> = LaneCarrier::from_lanes(|lane| {
            if lane == 0 {
                graded.clone()
            } else {
                dense.clone()
            }
        });
    }
}
