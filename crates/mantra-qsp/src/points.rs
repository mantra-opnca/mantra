//! Many points of a protocol's compiled experiments at an installed back end
//! (`mantra_engine::ode_batch`, issues #425, #480): every experiment of every point is one item.
//! What is read of an item and what is made of a point are the caller's own, so a point's outcome
//! has the bytes it has alone.

use mantra_data::SubjectEvents;
use mantra_exec::Axis;
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::Result;
use std::sync::Mutex;

/// The solves one batch holds, and so the plans held together.
pub(crate) const SOLVES_AT_ONCE: usize = 1 << 16;

/// `finish` of each point below `points`, in order, on the enclosing pool: of its place, and of
/// its plan (`plan_at`) with `read` of each of `subjects` under it, their covariates bound. A
/// batch holds at most `solves_at_once` solves, or one point's where it has more. An error is the
/// back end's refusal of the model; a point's failure is the caller's to read.
pub(crate) fn over_points<T: Send, R: Send>(
    solver: &GenericOdeSolverPolicy,
    subjects: &[SubjectEvents],
    points: usize,
    solves_at_once: usize,
    plan_at: impl Fn(usize) -> Result<ExecutableModelPlan> + Sync + Send,
    read: impl Fn(&ExecutableModelPlan, usize) -> Result<T> + Sync + Send,
    finish: impl Fn(usize, Result<(ExecutableModelPlan, Vec<Result<T>>)>) -> R + Sync + Send,
) -> Result<Vec<R>> {
    let at_once = (solves_at_once / subjects.len().max(1)).max(1);
    let indices: Vec<usize> = (0..points).collect();
    let mut finished = Vec::with_capacity(points);
    for part in indices.chunks(at_once) {
        let mut split = mantra_exec::split::Lap::start();
        let plans = mantra_exec::map(Axis::Candidate, part, |&at| {
            plan_at(at).map(|plan| {
                let bound: Vec<_> = subjects
                    .iter()
                    .map(|s| mantra_engine::covariates::bind_subject_covariates(&plan, s))
                    .collect();
                (plan, bound)
            })
        });
        split.end("points: plans");
        let (mut items, mut subject_of) = (Vec::new(), Vec::new());
        for (plan, bound) in plans.iter().flatten() {
            for (subject, bound) in bound.iter().enumerate() {
                if let Ok(bound) = bound {
                    items.push((bound.as_ref().unwrap_or(plan), &subjects[subject]));
                    subject_of.push(subject);
                }
            }
        }
        let places: Vec<usize> = (0..items.len()).collect();
        split.end("points: items");
        let found =
            mantra_engine::ode_batch::batched(Axis::Subject, solver, &items, &places, |at| {
                read(items[at].0, subject_of[at])
            })?;
        split.end("points: batch");
        drop(items);
        let mut found = found.into_iter();
        // Each point with its bound subjects' readings, taken by the one task that finishes it.
        let taken: Vec<_> = plans
            .into_iter()
            .map(|plan| {
                let bound = plan.iter().flat_map(|(_, bound)| bound);
                let bound = bound.filter(|bound| bound.is_ok()).count();
                let of_point: Vec<_> = found.by_ref().take(bound).collect();
                Mutex::new(Some((plan, of_point)))
            })
            .collect();
        split.end("points: gather");
        finished.extend(mantra_exec::map_indexed(
            Axis::Candidate,
            taken.len(),
            |k| {
                let point = taken[k].lock().expect("one reader").take();
                let (plan, of_point) = point.expect("one reader");
                let point = plan.map(|(plan, bound)| {
                    let mut of_point = of_point.into_iter();
                    let of_subjects = bound
                        .into_iter()
                        .map(|bound| {
                            bound.and_then(|_| of_point.next().expect("one per bound subject"))
                        })
                        .collect();
                    (plan, of_subjects)
                });
                finish(part[k], point)
            },
        ));
        split.end("points: finish");
    }
    Ok(finished)
}
