//! The Gaussian residual laws' data term, written once over a carrier (issue #480).
//!
//! `mantra-engine`'s `observation_nll` scores a record with it on the value carrier, and a
//! recording of it (`crate::lanes::recorded`) is the scalar program a device runs, so neither is
//! a copy of the other. The operations and their order are what `observation_nll` always did.
//! Nothing here decides whether a record may be scored: that is its caller's
//! (`ResidualError::scorable_variance`), and a lane whose logarithm does not exist is returned as
//! undefined, never as a number to use.

use crate::higher_order_dual::RecordedHigherOrderTapeJet;
use crate::lanes::recorded::{record, Recorded, RecordingRefusal, ScalarProgram};
use crate::lanes::{JetAlgebra, LaneMask, LaneScalar, MaskOf};
use crate::{DualNumber, FirstOrderFixed, ResidualError, SpecialUnary};

/// A residual law of this module. Its scales are given beside it, in `ResidualError`'s order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GaussianLaw {
    /// `sigma_add`.
    Additive,
    /// `sigma_prop`.
    Proportional,
    /// `sigma_add`, `sigma_prop`.
    Combined,
    /// `sigma_log`: Gaussian on the logarithm.
    LogNormal,
}

/// `-ln Phi((limit - prediction) / sqrt(variance))`, a record below `limit`, with every derivative
/// `T` carries.
pub fn censored_gaussian_dual<T: DualNumber>(
    limit: T,
    prediction: &T,
    variance: T,
) -> mantra_types::Result<T> {
    let w = limit.subtract_owned(prediction);
    let s = variance.sqrt_owned()?;
    censored_link(w.divide_owned(&s))
}

/// The same on the logarithm, from the limit's own logarithm.
pub fn censored_lognormal_dual<T: DualNumber>(
    ln_limit: T,
    prediction: &T,
    sigma_log: &T,
) -> mantra_types::Result<T> {
    let w = ln_limit.subtract_owned(&prediction.log()?);
    censored_link(w.divide_owned(sigma_log))
}

/// `-ln Phi(z)`, the censored link of every residual law: the grammar's tail-stable `LogNdtr`,
/// with the inverse Mills ratio in the far lower tail (issue #249).
fn censored_link<T: DualNumber>(z: T) -> mantra_types::Result<T> {
    Ok(z.special_unary_owned(SpecialUnary::LogNdtr)?
        .scale_owned(-1.0))
}

/// The carrier of a value alone.
type Value = FirstOrderFixed<0>;

fn value(number: f64) -> Value {
    <Value as JetAlgebra>::constant(number, 0)
}

impl GaussianLaw {
    /// The law of `residual` and its scales (as many as [`Self::scales`]; the rest are zero), or
    /// `None` for a law that is not one of these.
    pub fn of(residual: &ResidualError) -> Option<(Self, [f64; 2])> {
        match *residual {
            ResidualError::Additive { sigma_add } => Some((Self::Additive, [sigma_add, 0.0])),
            ResidualError::Proportional { sigma_prop } => {
                Some((Self::Proportional, [sigma_prop, 0.0]))
            }
            ResidualError::Combined {
                sigma_add,
                sigma_prop,
            } => Some((Self::Combined, [sigma_add, sigma_prop])),
            ResidualError::LogNormal { sigma_log } => Some((Self::LogNormal, [sigma_log, 0.0])),
            ResidualError::Power { .. }
            | ResidualError::CombinedSd { .. }
            | ResidualError::Custom(_) => None,
        }
    }

    /// How many scales the law reads.
    pub fn scales(self) -> usize {
        match self {
            Self::Additive | Self::Proportional | Self::LogNormal => 1,
            Self::Combined => 2,
        }
    }

    /// The variance at `prediction`; on the logarithm for [`Self::LogNormal`].
    #[inline]
    pub fn variance<T: JetAlgebra>(self, prediction: &T, scales: &[T]) -> T {
        let squared = |sd: &T| sd.multiply(sd);
        match self {
            Self::Additive | Self::LogNormal => squared(&scales[0]),
            Self::Proportional => squared(&scales[0].multiply(prediction)),
            Self::Combined => {
                squared(&scales[0]).add_owned(&squared(&scales[1].multiply(prediction)))
            }
        }
    }

    /// [`Self::variance`] as the engine's derivative passes form it: `sigma_prop^2 prediction^2`
    /// factor by factor, which rounds otherwise than `(sigma_prop prediction)^2`.
    #[inline]
    pub fn variance_by_factors<T: JetAlgebra>(self, prediction: &T, scales: &[T]) -> T {
        let squared = |sd: &T| sd.multiply(sd);
        let proportional = |sd: &T| {
            squared(sd)
                .multiply_owned(prediction)
                .multiply_owned(prediction)
        };
        match self {
            Self::Additive => scales[0].clone().multiply_owned(&scales[0]),
            Self::LogNormal => squared(&scales[0]),
            Self::Proportional => proportional(&scales[0]),
            Self::Combined => squared(&scales[0]).add_owned(&proportional(&scales[1])),
        }
    }

    /// The negative log density of `observation` at `prediction`, and the lanes in which it does
    /// not exist: a variance that is not positive or, for [`Self::LogNormal`], an observation or
    /// a prediction that is not.
    #[inline]
    pub fn term<T: JetAlgebra>(
        self,
        observation: T::Scalar,
        prediction: &T,
        scales: &[T],
    ) -> (T, MaskOf<T>) {
        self.term_at(observation, prediction, self.variance(prediction, scales))
    }

    /// [`Self::term`] at [`Self::variance_by_factors`]: the derivative passes' term.
    #[inline]
    pub fn term_by_factors<T: JetAlgebra>(
        self,
        observation: T::Scalar,
        prediction: &T,
        scales: &[T],
    ) -> (T, MaskOf<T>) {
        let variance = self.variance_by_factors(prediction, scales);
        self.term_at(observation, prediction, variance)
    }

    #[inline]
    fn term_at<T: JetAlgebra>(
        self,
        observation: T::Scalar,
        prediction: &T,
        variance: T,
    ) -> (T, MaskOf<T>) {
        let dimension = prediction.dimension();
        if self != Self::LogNormal {
            let residual = T::from_value(observation, dimension).subtract_owned(prediction);
            return gaussian_term(residual, variance);
        }
        let ln_observation = T::from_value(observation.ln(), dimension);
        let (ln_prediction, not_positive) = prediction.log();
        let (term, undefined) = gaussian_term(ln_observation.subtract(&ln_prediction), variance);
        (
            term.add_owned(&ln_observation),
            undefined
                .or(not_positive)
                .or(observation.at_most(T::Scalar::splat(0.0))),
        )
    }

    /// The negative log probability of an observation below `limit` at `prediction`,
    /// `-ln Phi(z)`, and the lanes whose record the engine refuses: a variance that is not
    /// positive and finite or, for [`Self::LogNormal`], a prediction that is not positive. The
    /// value there is the arithmetic's own, and may be finite.
    #[inline]
    pub fn censored_term<S: LaneScalar>(
        self,
        limit: S,
        prediction: S,
        scales: [S; 2],
    ) -> (S, S::Mask)
    where
        FirstOrderFixed<0, S>: JetAlgebra<Scalar = S>,
    {
        let carried = |number: S| <FirstOrderFixed<0, S> as JetAlgebra>::from_value(number, 0);
        let variance = self.variance(&carried(prediction), &scales.map(carried));
        let variance = variance.value;
        let zero = S::splat(0.0);
        let refused = variance.at_most(zero).or(variance.is_finite().not());
        let (z, refused) = if self == Self::LogNormal {
            (
                (limit.ln() - prediction.ln()) / scales[0],
                refused.or(prediction.at_most(zero)),
            )
        } else {
            ((limit - prediction) / variance.sqrt(), refused)
        };
        (-z.ln_ndtr(), refused)
    }

    /// The program of the censored term as the engine's derivative passes form it: from the limit,
    /// the prediction and two scales to the term, its derivatives in the prediction and in each
    /// scale (zero for one the law does not read), and a one where the engine refuses the record.
    pub fn record_censored_slopes(self) -> std::result::Result<ScalarProgram, RecordingRefusal> {
        type Carrier = RecordedHigherOrderTapeJet;
        let width = 1 + self.scales();
        let body = |numbers: &[Recorded]| {
            let seed = |at: usize| Carrier::first_order(numbers[1 + at], width, at);
            let prediction = seed(0);
            let scales: Vec<Carrier> = (1..width).map(seed).collect();
            let variance = self.variance_by_factors(&prediction, &scales);
            let plain = |at: usize| {
                <FirstOrderFixed<0, Recorded> as JetAlgebra>::from_value(numbers[at], 0)
            };
            // The gate of every scoring path tests the variance as the value passes form it.
            let [formed, gated] = [
                variance.0.value,
                self.variance(&plain(1), &[plain(2), plain(3)]).value,
            ];
            let (one, zero) = (Recorded::splat(1.0), Recorded::splat(0.0));
            let refused = formed.at_most(zero).or(formed.is_finite().not());
            let refused = refused.or(gated.at_most(zero).or(gated.is_finite().not()));
            let term = if self == Self::LogNormal {
                let limit = Carrier::lifted(numbers[0].ln(), width);
                censored_lognormal_dual(limit, &prediction, &scales[0])
            } else {
                censored_gaussian_dual(Carrier::lifted(numbers[0], width), &prediction, variance)
            };
            let term = term.expect("the term exists where it is recorded").0;
            let slope = |at: usize| term.d1.get(at).copied().unwrap_or(zero);
            let flag = Recorded::select(refused, one, zero);
            vec![term.value, slope(0), slope(1), slope(2), flag]
        };
        record(&[1.5, 1.25, 0.5, 0.25], body).map(|(program, _)| program)
    }

    /// [`Self::variance`] of numbers.
    #[inline]
    pub(crate) fn variance_of_value(self, prediction: f64, scales: [f64; 2]) -> f64 {
        self.variance(&value(prediction), &scales.map(value)).value
    }

    /// [`Self::term`] of numbers: NaN where it does not exist.
    #[inline]
    pub fn term_of_value(self, observation: f64, prediction: f64, scales: [f64; 2]) -> f64 {
        or_nan(self.term(observation, &value(prediction), &scales.map(value)))
    }
}

fn or_nan((term, undefined): (Value, bool)) -> f64 {
    if undefined {
        f64::NAN
    } else {
        term.value
    }
}

/// `0.5 (ln(2 pi variance) + residual^2 / variance)`, and the lanes whose variance has no
/// logarithm.
#[inline]
pub fn gaussian_term<T: JetAlgebra>(residual: T, variance: T) -> (T, MaskOf<T>) {
    let (log_term, undefined) = variance.scale(2.0 * std::f64::consts::PI).log();
    let ratio = residual.multiply(&residual).divide_owned(&variance);
    (log_term.add_owned(&ratio).scale_owned(0.5), undefined)
}

/// [`gaussian_term`] of numbers: NaN where it does not exist.
#[inline]
pub fn gaussian_term_of_value(residual: f64, variance: f64) -> f64 {
    or_nan(gaussian_term(value(residual), value(variance)))
}

#[cfg(test)]
mod tests {
    //! The terms against the arithmetic `observation_nll` and `ResidualError::variance` held
    //! before they were written over a carrier, written out here as it was.

    use super::*;
    use crate::lanes::recorded::{record_all_arms, Recorded, ScalarScratch};
    use mantra_types::math;
    use std::f64::consts::PI;

    const LAWS: [GaussianLaw; 4] = [
        GaussianLaw::Additive,
        GaussianLaw::Proportional,
        GaussianLaw::Combined,
        GaussianLaw::LogNormal,
    ];

    fn variance_as_it_was(law: GaussianLaw, prediction: f64, [first, second]: [f64; 2]) -> f64 {
        match law {
            GaussianLaw::Additive | GaussianLaw::LogNormal => first.powi(2),
            GaussianLaw::Proportional => (first * prediction).powi(2),
            GaussianLaw::Combined => first.powi(2) + (second * prediction).powi(2),
        }
    }

    fn term_as_it_was(law: GaussianLaw, observation: f64, prediction: f64, s: [f64; 2]) -> f64 {
        let variance = variance_as_it_was(law, prediction, s);
        if law == GaussianLaw::LogNormal {
            let residual = math::ln(observation) - math::ln(prediction);
            0.5 * (math::ln(2.0 * PI * variance) + residual.powi(2) / variance)
                + math::ln(observation)
        } else {
            0.5 * (math::ln(2.0 * PI * variance) + (observation - prediction).powi(2) / variance)
        }
    }

    /// Numbers over the range a record can hold, and the ones arithmetic turns on.
    fn numbers() -> Vec<f64> {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut numbers = vec![
            0.0,
            -0.0,
            1.0,
            -1.0,
            f64::MIN_POSITIVE,
            5e-324,
            1e-160,
            1e160,
            f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for _ in 0..18 {
            // A mantissa of random bits at a scale between 2^-20 and 2^20.
            let mantissa = 1.0 + (next() >> 12) as f64 / (1u64 << 52) as f64;
            let scale = 2f64.powi((next() % 41) as i32 - 20);
            numbers.push(mantissa * scale);
        }
        numbers
    }

    fn same(a: f64, b: f64) -> bool {
        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
    }

    /// Every law at every triple of the numbers. Where the old arithmetic took a logarithm of
    /// something not positive, the term must say it is undefined.
    fn cases() -> impl Iterator<Item = (GaussianLaw, f64, f64, [f64; 2])> {
        let numbers = numbers();
        let scales: Vec<f64> = numbers.iter().copied().filter(|s| *s >= 0.0).collect();
        LAWS.into_iter().flat_map(move |law| {
            let (numbers, scales) = (numbers.clone(), scales.clone());
            (0..numbers.len() * numbers.len() * scales.len()).map(move |at| {
                let [i, j] = [at % numbers.len(), at / numbers.len() % numbers.len()];
                let k = at / (numbers.len() * numbers.len());
                let second = scales[(i + 3 * j + 7 * k) % scales.len()];
                (law, numbers[i], numbers[j], [scales[k], second])
            })
        })
    }

    #[test]
    fn a_term_is_the_arithmetic_it_replaces_to_the_bit() {
        let (mut compared, mut undefined) = (0, 0);
        for (law, observation, prediction, scales) in cases() {
            let old = variance_as_it_was(law, prediction, scales);
            let new = law.variance_of_value(prediction, scales);
            assert!(
                same(old, new),
                "{law:?} {prediction:e} {scales:?}: {old:e} {new:e}"
            );
            let term = law.term_of_value(observation, prediction, scales);
            let lognormal = law == GaussianLaw::LogNormal;
            // A NaN is not refused by the comparison, and reaches the term as NaN.
            if old <= 0.0 || (lognormal && (observation <= 0.0 || prediction <= 0.0)) {
                assert!(
                    term.is_nan(),
                    "{law:?} {observation:e} {prediction:e} {scales:?}"
                );
                undefined += 1;
                continue;
            }
            let was = term_as_it_was(law, observation, prediction, scales);
            assert!(
                same(was, term),
                "{law:?} {observation:e} {prediction:e} {scales:?}: {was:e} {term:e}"
            );
            compared += usize::from(was.is_finite());
        }
        assert!(
            compared > 10_000 && undefined > 1_000,
            "{compared} {undefined}"
        );
    }

    #[test]
    fn an_undefined_term_at_a_failed_prediction_is_the_nan_it_was() {
        // What the zero-variance gate lets through: a prediction that is not finite.
        for prediction in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            for law in [GaussianLaw::Additive, GaussianLaw::Combined] {
                let was = term_as_it_was(law, 1.5, prediction, [0.0, 0.0]);
                assert!(was.is_nan());
                assert!(law.term_of_value(1.5, prediction, [0.0, 0.0]).is_nan());
            }
        }
    }

    #[test]
    fn a_recorded_term_is_the_term_to_the_bit() {
        type Carrier = FirstOrderFixed<0, Recorded>;
        for law in LAWS {
            let (program, _) = record_all_arms(&[1.5, 1.25, 0.5, 0.25], |numbers| {
                let carried = |number: Recorded| <Carrier as JetAlgebra>::from_value(number, 0);
                let (term, undefined) = law.term(
                    numbers[0],
                    &carried(numbers[1]),
                    &[carried(numbers[2]), carried(numbers[3])],
                );
                let one = Recorded::splat(1.0);
                let flag = Recorded::select(undefined, one, Recorded::splat(0.0));
                vec![term.value, flag]
            })
            .unwrap();
            let mut scratch = ScalarScratch::default();
            for (_, observation, prediction, [first, second]) in
                cases().filter(|(of, ..)| *of == law)
            {
                let mut out = [0.0; 2];
                let inputs = [observation, prediction, first, second];
                assert!(program.evaluate(&inputs, &mut out, &mut scratch));
                let term = law.term_of_value(observation, prediction, [first, second]);
                let recorded = if out[1] == 1.0 { f64::NAN } else { out[0] };
                assert!(
                    same(term, recorded),
                    "{law:?} {inputs:?}: {term:e} {recorded:e}"
                );
            }
        }
    }
}
