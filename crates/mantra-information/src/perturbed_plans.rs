//! The plans a central difference in a plan's own coordinates evaluates (issue #17).

use std::sync::OnceLock;

use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result};

type Slot = OnceLock<Result<ExecutableModelPlan>>;

struct Slots {
    coordinates: Vec<f64>,
    plus: Vec<Slot>,
    minus: Vec<Slot>,
}

/// For each coordinate of a plan, the plan at that coordinate plus and minus one step.
///
/// A perturbed plan depends on the plan and the step, not on the subject or group whose
/// derivative is being assembled, and building one recompiles the model. One value of this type
/// is therefore shared by a whole population evaluation, and each plan is built the first time
/// any subject asks for it.
///
/// Nothing is built ahead of a request, and a failure is kept and handed to everyone who asks:
/// a subject sees the coordinates, the plans and the errors it would have produced building
/// them itself, in the order it asks.
pub(crate) struct PerturbedPlans<'a> {
    step: f64,
    read: Box<dyn Fn() -> Result<Vec<f64>> + Send + Sync + 'a>,
    at: Box<dyn Fn(&[f64]) -> Result<ExecutableModelPlan> + Send + Sync + 'a>,
    slots: OnceLock<Result<Slots>>,
}

impl<'a> PerturbedPlans<'a> {
    /// `read` gives the plan's coordinates and `at` places the plan at given coordinates.
    pub(crate) fn new(
        step: f64,
        read: impl Fn() -> Result<Vec<f64>> + Send + Sync + 'a,
        at: impl Fn(&[f64]) -> Result<ExecutableModelPlan> + Send + Sync + 'a,
    ) -> Self {
        Self {
            step,
            read: Box::new(read),
            at: Box::new(at),
            slots: OnceLock::new(),
        }
    }

    fn slots(&self) -> Result<&Slots> {
        self.slots
            .get_or_init(|| {
                let coordinates = (self.read)()?;
                let empty = || (0..coordinates.len()).map(|_| OnceLock::new()).collect();
                Ok(Slots {
                    plus: empty(),
                    minus: empty(),
                    coordinates,
                })
            })
            .as_ref()
            .map_err(Clone::clone)
    }

    /// The unperturbed coordinates.
    pub(crate) fn coordinates(&self) -> Result<&[f64]> {
        Ok(&self.slots()?.coordinates)
    }

    /// The plan at coordinate `c` plus `step`. `step` must be the step these plans were built
    /// for: a caller differencing with another step would otherwise divide by the wrong one.
    pub(crate) fn plus(&self, c: usize, step: f64) -> Result<&ExecutableModelPlan> {
        self.plan(c, step, true)
    }

    /// The plan at coordinate `c` minus `step`.
    pub(crate) fn minus(&self, c: usize, step: f64) -> Result<&ExecutableModelPlan> {
        self.plan(c, step, false)
    }

    fn plan(&self, c: usize, step: f64, plus: bool) -> Result<&ExecutableModelPlan> {
        if step.to_bits() != self.step.to_bits() {
            return Err(MantraError::Validation(format!(
                "perturbed plans were built for step {} and asked for step {step}",
                self.step
            )));
        }
        let slots = self.slots()?;
        let slot = if plus {
            &slots.plus[c]
        } else {
            &slots.minus[c]
        };
        slot.get_or_init(|| {
            let mut point = slots.coordinates.clone();
            if plus {
                point[c] += step;
            } else {
                point[c] -= step;
            }
            (self.at)(&point)
        })
        .as_ref()
        .map_err(Clone::clone)
    }
}

/// The derivative of each record's reciprocal Fisher weight (its working residual variance) with
/// respect to each residual coordinate, by a central difference over shared perturbed plans: for
/// coordinate `b`, the `rows` x `rows` diagonal matrix whose entry for a record is
/// `(1 / w_plus - 1 / w_minus) / (2 step)`, with `w` that record's Fisher weight on the plan at
/// `b` plus or minus `step`.
///
/// Every expected-information path differences the residual block this way (subject-level,
/// occasion, group, group-chain and group-and-occasion). They differ only in how a record's
/// residual is resolved on a plan, which is what `weight` supplies: the Fisher weight of record
/// `row` on the given plan. A coordinate's two plans are asked for before its rows are visited,
/// plus first, and each row evaluates plus before minus.
pub(crate) fn reciprocal_weight_derivatives(
    perturbed: &PerturbedPlans<'_>,
    step: f64,
    coordinates: usize,
    rows: usize,
    weight: impl Fn(&ExecutableModelPlan, usize) -> Result<f64>,
) -> Result<Vec<Vec<Vec<f64>>>> {
    let mut derivatives = Vec::with_capacity(coordinates);
    for b in 0..coordinates {
        let plus = perturbed.plus(b, step)?;
        let minus = perturbed.minus(b, step)?;
        let mut derivative = vec![vec![0.0; rows]; rows];
        for (row, cells) in derivative.iter_mut().enumerate() {
            let r_plus = 1.0 / weight(plus, row)?;
            let r_minus = 1.0 / weight(minus, row)?;
            cells[row] = (r_plus - r_minus) / (2.0 * step);
        }
        derivatives.push(derivative);
    }
    Ok(derivatives)
}

/// A log-determinant evaluated on a perturbed plan, with what its evaluation says of itself.
pub(crate) struct PerturbedLogdet {
    pub value: f64,
    /// The diagonal shift the factorization behind `value` needed; `0.0` where the matrix had a
    /// factor.
    pub damping: f64,
    /// Whether the mode search behind `value` converged; `true` where there was no search.
    pub converged: bool,
}

/// What the evaluations behind a finite-difference log-determinant gradient said of themselves
/// (issue #276): a difference of two regularised log-determinants, or of two taken where the
/// search stopped short, is not a derivative of the term it stands for.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct LogdetDifferences {
    /// The largest diagonal shift any of them needed, each in its own coordinates.
    pub largest_damping: f64,
    /// How many of their mode searches did not converge.
    pub unconverged: usize,
}

impl LogdetDifferences {
    fn note(&mut self, evaluation: &PerturbedLogdet) {
        self.largest_damping = self.largest_damping.max(evaluation.damping);
        self.unconverged += usize::from(!evaluation.converged);
    }
}

/// Half the central difference of a log-determinant in each of `coordinates`, over shared
/// perturbed plans: `gradient[c] = 0.5 * (logdet_plus - logdet_minus) / (2 step)`. Returns what
/// the evaluations it asked for said of themselves.
///
/// Every joint-Laplace closure (occasion, group, group-chain, group-and-occasion) differences its
/// log-determinant term this way. They differ only in how the log-determinant is evaluated on a
/// perturbed plan, which is what `logdet_at` supplies: it is given the plan, the coordinate and
/// the side (`1.0` or `-1.0`). The coordinates are read first; then, for each coordinate, the
/// plus plan is asked for and evaluated before the minus plan is asked for.
pub(crate) fn half_logdet_central_differences(
    theta_plans: &PerturbedPlans<'_>,
    step: f64,
    coordinates: std::ops::Range<usize>,
    gradient: &mut [f64],
    logdet_at: impl Fn(&ExecutableModelPlan, usize, f64) -> Result<PerturbedLogdet>,
) -> Result<LogdetDifferences> {
    theta_plans.coordinates()?;
    let mut differences = LogdetDifferences::default();
    for c in coordinates {
        let plus = logdet_at(theta_plans.plus(c, step)?, c, 1.0)?;
        let minus = logdet_at(theta_plans.minus(c, step)?, c, -1.0)?;
        gradient[c] = 0.5 * (plus.value - minus.value) / (2.0 * step);
        differences.note(&plus);
        differences.note(&minus);
    }
    Ok(differences)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_model::load_model_package;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn plan() -> ExecutableModelPlan {
        load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap()
    }

    /// Each plan is the setter's own plan at exactly one coordinate moved by the step, it is
    /// built on the first request and never again, and nothing is built that nobody asked for.
    #[test]
    fn each_plan_is_the_setter_at_one_moved_coordinate_and_is_built_once_on_request() {
        let plan = plan();
        let coordinates = plan.free_residual_log_coordinates();
        assert!(!coordinates.is_empty());
        let step = 1.0e-3;
        let (read, built) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let perturbed = PerturbedPlans::new(
            step,
            || {
                read.fetch_add(1, Ordering::Relaxed);
                Ok(plan.free_residual_log_coordinates())
            },
            |at| {
                built.fetch_add(1, Ordering::Relaxed);
                plan.with_free_residual_log_coordinates(at)
            },
        );
        assert_eq!(
            (read.load(Ordering::Relaxed), built.load(Ordering::Relaxed)),
            (0, 0)
        );
        for _subject in 0..5 {
            assert_eq!(perturbed.coordinates().unwrap(), coordinates);
            let mut expected = coordinates.clone();
            expected[0] += step;
            let plus = perturbed.plus(0, step).unwrap();
            assert_eq!(plus.free_residual_log_coordinates(), expected);
            assert_eq!(
                *plus,
                plan.with_free_residual_log_coordinates(&expected).unwrap()
            );
            let mut expected = coordinates.clone();
            expected[0] -= step;
            let minus = perturbed.minus(0, step).unwrap();
            assert_eq!(minus.free_residual_log_coordinates(), expected);
            assert_eq!(
                *minus,
                plan.with_free_residual_log_coordinates(&expected).unwrap()
            );
        }
        assert_eq!(
            (read.load(Ordering::Relaxed), built.load(Ordering::Relaxed)),
            (1, 2)
        );
    }

    /// A plan that cannot be built fails every time it is asked for and only then: the other
    /// side of the same coordinate and the other coordinates stay usable, and the failure is not
    /// raised ahead of a request.
    #[test]
    fn a_plan_that_cannot_be_built_fails_whenever_it_is_asked_for_and_only_then() {
        let plan = plan();
        let step = 0.125;
        let perturbed = PerturbedPlans::new(
            step,
            || Ok(vec![0.25, 0.5]),
            |at| {
                if at[1] > 0.5 {
                    return Err(MantraError::Validation(format!("no plan at {}", at[1])));
                }
                Ok(plan.clone())
            },
        );
        assert!(perturbed.plus(0, step).is_ok());
        assert!(perturbed.minus(1, step).is_ok());
        for _subject in 0..3 {
            assert_eq!(
                perturbed.plus(1, step).unwrap_err().to_string(),
                "validation error: no plan at 0.625"
            );
        }

        // Coordinates that cannot be read fail every request the same way.
        let unreadable = PerturbedPlans::new(
            step,
            || Err(MantraError::Validation("no coordinates".into())),
            |_| Ok(plan.clone()),
        );
        for _subject in 0..3 {
            assert_eq!(
                unreadable.minus(0, step).unwrap_err().to_string(),
                "validation error: no coordinates"
            );
            assert!(unreadable.coordinates().is_err());
        }
    }

    /// Plans built for one step are not handed to a caller differencing with another.
    #[test]
    fn a_request_at_another_step_is_refused() {
        let plan = plan();
        let perturbed = PerturbedPlans::new(
            1.0e-3,
            || Ok(plan.free_residual_log_coordinates()),
            |at| plan.with_free_residual_log_coordinates(at),
        );
        let error = perturbed.plus(0, 1.0e-4).unwrap_err().to_string();
        assert!(error.contains("built for step 0.001"), "{error}");
    }

    /// The shared derivative is the central difference of each record's reciprocal weight in each
    /// coordinate: zero off the diagonal, and the analytic derivative of a weight chosen so that
    /// every coordinate and every record has a different one.
    #[test]
    fn reciprocal_weight_derivatives_difference_each_record_in_each_coordinate() {
        let plan = plan();
        let coordinates = plan.free_residual_log_coordinates();
        assert_eq!(coordinates.len(), 2);
        let step = 1.0e-4;
        // 1 / weight = (row + 1) exp(c0) + exp(2 c1), read from the plan it is asked on.
        let weight = |plan: &ExecutableModelPlan, row: usize| -> Result<f64> {
            let c = plan.free_residual_log_coordinates();
            Ok(1.0 / ((row + 1) as f64 * c[0].exp() + (2.0 * c[1]).exp()))
        };
        let perturbed = PerturbedPlans::new(
            step,
            || Ok(coordinates.clone()),
            |at| plan.with_free_residual_log_coordinates(at),
        );
        let derivatives =
            reciprocal_weight_derivatives(&perturbed, step, coordinates.len(), 3, weight).unwrap();
        assert_eq!(derivatives.len(), 2);
        for (b, derivative) in derivatives.iter().enumerate() {
            assert_eq!(derivative.len(), 3);
            for (row, cells) in derivative.iter().enumerate() {
                for (col, &cell) in cells.iter().enumerate() {
                    if col != row {
                        assert_eq!(cell, 0.0);
                    }
                }
                let analytic = if b == 0 {
                    (row + 1) as f64 * coordinates[0].exp()
                } else {
                    2.0 * (2.0 * coordinates[1]).exp()
                };
                assert!(
                    (cells[row] / analytic - 1.0).abs() < 1.0e-7,
                    "coordinate {b}, record {row}: {} against {analytic}",
                    cells[row]
                );
            }
        }
    }

    /// On the real Fisher weight it equals, bit for bit, differencing plans built for that one
    /// record: what each information path did for every subject before the plans were shared.
    #[test]
    fn reciprocal_weight_derivatives_equal_plans_built_for_one_record() {
        let plan = plan();
        let coordinates = plan.free_residual_log_coordinates();
        let eta = vec![0.0; plan.eta_dimension()];
        let predictions = [0.5, 2.0, 7.5];
        let step = 1.0e-4;
        let weight = |plan: &ExecutableModelPlan, row: usize| -> Result<f64> {
            Ok(crate::fisher_weight(
                &plan.resolved_endpoint_residual(0, &eta, &[])?,
                predictions[row],
                None,
                None,
            ))
        };
        let perturbed = PerturbedPlans::new(
            step,
            || Ok(coordinates.clone()),
            |at| plan.with_free_residual_log_coordinates(at),
        );
        let derivatives = reciprocal_weight_derivatives(
            &perturbed,
            step,
            coordinates.len(),
            predictions.len(),
            weight,
        )
        .unwrap();
        for (b, derivative) in derivatives.iter().enumerate() {
            for (row, cells) in derivative.iter().enumerate() {
                let at = |sign: f64| {
                    let mut point = coordinates.clone();
                    point[b] += sign * step;
                    weight(
                        &plan.with_free_residual_log_coordinates(&point).unwrap(),
                        row,
                    )
                    .unwrap()
                };
                let alone = (1.0 / at(1.0) - 1.0 / at(-1.0)) / (2.0 * step);
                assert_ne!(alone, 0.0);
                assert_eq!(cells[row].to_bits(), alone.to_bits());
            }
        }
    }

    /// The shared log-determinant difference writes half the central difference into exactly the
    /// coordinates asked for, tells the evaluator which coordinate and side it is on, and asks
    /// for each coordinate's plus side before its minus side.
    #[test]
    fn half_logdet_central_differences_cover_the_asked_coordinates_plus_before_minus() {
        let plan = plan();
        let coordinates = plan.free_residual_log_coordinates();
        assert_eq!(coordinates.len(), 2);
        let step = 1.0e-4;
        let perturbed = PerturbedPlans::new(
            step,
            || Ok(coordinates.clone()),
            |at| plan.with_free_residual_log_coordinates(at),
        );
        let asked = std::sync::Mutex::new(Vec::new());
        // logdet = exp(c0) + 3 exp(2 c1), read from the plan it is asked on.
        let logdet_at =
            |plan: &ExecutableModelPlan, c: usize, side: f64| -> Result<PerturbedLogdet> {
                let at = plan.free_residual_log_coordinates();
                // The plan is the one at coordinate `c` moved to the stated side, and no other.
                for (k, value) in at.iter().enumerate() {
                    let moved = if k == c { side * step } else { 0.0 };
                    assert_eq!(value.to_bits(), (coordinates[k] + moved).to_bits());
                }
                asked.lock().unwrap().push((c, side));
                // Each evaluation reports a damping of its own, and one search of the four did not
                // converge: coordinate 0's minus side.
                Ok(PerturbedLogdet {
                    value: at[0].exp() + 3.0 * (2.0 * at[1]).exp(),
                    // The larger of a coordinate's two is its plus side, the one asked for first.
                    damping: 10.0 * c as f64 + if side > 0.0 { 3.0 } else { 2.0 },
                    converged: (c, side) != (0, -1.0),
                })
            };

        let mut gradient = vec![f64::NAN; 2];
        let all = half_logdet_central_differences(&perturbed, step, 0..2, &mut gradient, logdet_at)
            .unwrap();
        // The largest damping is over both sides of every coordinate asked for (issue #276).
        assert_eq!(
            all,
            LogdetDifferences {
                largest_damping: 13.0,
                unconverged: 1
            }
        );
        let analytic = [
            0.5 * coordinates[0].exp(),
            0.5 * 6.0 * (2.0 * coordinates[1]).exp(),
        ];
        for c in 0..2 {
            assert!(
                (gradient[c] / analytic[c] - 1.0).abs() < 1.0e-7,
                "coordinate {c}: {} against {}",
                gradient[c],
                analytic[c]
            );
        }
        assert_eq!(
            *asked.lock().unwrap(),
            vec![(0, 1.0), (0, -1.0), (1, 1.0), (1, -1.0)]
        );

        // A sub-range leaves the other coordinates as they were.
        let mut partial = vec![7.0; 2];
        let second =
            half_logdet_central_differences(&perturbed, step, 1..2, &mut partial, logdet_at)
                .unwrap();
        assert_eq!(partial[0], 7.0);
        assert_eq!(partial[1].to_bits(), gradient[1].to_bits());
        // ... and reports its own evaluations alone; a range of none reports nothing.
        assert_eq!(
            second,
            LogdetDifferences {
                largest_damping: 13.0,
                unconverged: 0
            }
        );
        let first =
            half_logdet_central_differences(&perturbed, step, 0..1, &mut partial, logdet_at)
                .unwrap();
        assert_eq!(
            first,
            LogdetDifferences {
                largest_damping: 3.0,
                unconverged: 1
            }
        );
        let none = half_logdet_central_differences(&perturbed, step, 0..0, &mut partial, logdet_at)
            .unwrap();
        assert_eq!(none, LogdetDifferences::default());

        // A failing evaluation stops at once with its own error.
        let mut failed = vec![0.0; 2];
        let error =
            half_logdet_central_differences(&perturbed, step, 0..2, &mut failed, |_, c, side| {
                if (c, side) == (1, 1.0) {
                    Err(MantraError::Numerical("no log-determinant".into()))
                } else {
                    Ok(PerturbedLogdet {
                        value: 1.0,
                        damping: 0.0,
                        converged: true,
                    })
                }
            })
            .unwrap_err();
        assert_eq!(error.to_string(), "numerical failure: no log-determinant");
    }
}
