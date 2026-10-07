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
}
