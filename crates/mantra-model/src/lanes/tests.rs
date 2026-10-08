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
