//! The conditional modes a fit reports, as the starts of the mode searches another analysis runs
//! at other parameter points: PostRe's subject-surface bank, and SIR's declared `fitted_modes`
//! start.
//!
//! A start changes the path of a search, never its stopping rule. Where a subject's conditional
//! distribution has one mode, a search from either start ends within its own tolerance of it;
//! where it has several, the start can decide which one is found.
use mantra_engine::occasion_population::{
    OccasionPopulationEvaluation, OccasionSubjectModeCache, OccasionSubjectOutcome,
};
use mantra_engine::{MixtureModeCache, PopulationEvaluation, SubjectModeCache};
use mantra_types::SubjectId;
use std::collections::{BTreeMap, BTreeSet};

/// Why a block has no start in the fit: its search begins cold.
const NO_FITTED_MODE: &str = "the fit reports no conditional mode for it";
const FITTED_MODE_NOT_FINITE: &str = "its fitted conditional mode is not finite";

/// How many blocks start at a fitted mode, and each other block with why it does not.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Starts {
    pub fitted: usize,
    pub cold: BTreeMap<String, &'static str>,
}

/// The starts of a single-level plan's searches: one a subject, or one a class of a subject under
/// a `population_mixture`.
#[derive(Debug, Clone, Default)]
pub struct FittedModes {
    /// Empty for a mixture: a class with no mode of its own starts cold, never at another class's.
    pub subjects: SubjectModeCache,
    pub classes: MixtureModeCache,
    pub(crate) starts: Starts,
}

/// The starts of an occasion-level plan's searches: one a subject, its effects of every level.
#[derive(Debug, Clone, Default)]
pub struct FittedOccasionModes {
    pub subjects: OccasionSubjectModeCache,
    pub(crate) starts: Starts,
}

impl Starts {
    /// Counts a block and says whether `mode` can start its searches.
    fn takes(&mut self, block: impl FnOnce() -> String, mode: &[f64]) -> bool {
        let finite = mode.iter().all(|value| value.is_finite());
        if finite {
            self.fitted += 1;
        } else {
            self.cold.insert(block(), FITTED_MODE_NOT_FINITE);
        }
        finite
    }

    /// Names every subject of the data that the fit's evaluation has no mode for.
    fn missing(&mut self, known: &BTreeSet<&SubjectId>, subjects: &[mantra_data::SubjectEvents]) {
        for subject in subjects {
            if !known.contains(&subject.subject) {
                self.cold.insert(subject.subject.0.clone(), NO_FITTED_MODE);
            }
        }
    }
}

impl FittedModes {
    /// The modes of `evaluation` that a search over `subjects` can start from.
    pub fn of(evaluation: &PopulationEvaluation, subjects: &[mantra_data::SubjectEvents]) -> Self {
        let mut modes = Self::default();
        for subject in &evaluation.subjects {
            let id = &subject.subject;
            match &subject.mixture {
                None => {
                    if modes.starts.takes(|| id.0.clone(), &subject.eta) {
                        modes.subjects.record(id.clone(), subject.eta.clone());
                    }
                }
                Some(mixture) => {
                    for class in &mixture.classes {
                        let mode = &class.evaluation.eta;
                        let name = || format!("{} (class {})", id.0, class.class.0);
                        if modes.starts.takes(name, mode) {
                            let cache = modes.classes.class_mut(&class.class);
                            cache.record(id.clone(), mode.clone());
                        }
                    }
                }
            }
        }
        let known = evaluation.subjects.iter().map(|s| &s.subject).collect();
        modes.starts.missing(&known, subjects);
        modes
    }
}

impl FittedOccasionModes {
    /// The modes of `evaluation` that a search over `subjects` can start from.
    pub fn of(
        evaluation: &OccasionPopulationEvaluation,
        subjects: &[mantra_data::SubjectEvents],
    ) -> Self {
        let mut modes = Self::default();
        let mut known = BTreeSet::new();
        for outcome in &evaluation.subjects {
            if let OccasionSubjectOutcome::Evaluated(subject) = outcome {
                let id = &subject.subject;
                known.insert(id);
                if modes.starts.takes(|| id.0.clone(), &subject.mode) {
                    modes.subjects.record(id.clone(), subject.mode.clone());
                }
            }
        }
        modes.starts.missing(&known, subjects);
        modes
    }
}
