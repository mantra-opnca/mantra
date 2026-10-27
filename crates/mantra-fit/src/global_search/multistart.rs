//! Multistart (issue #306): local fits from scrambled Sobol' points in the declared box. Under the
//! generation loop it is one generation, the starts, each scored once cold by the fit's own
//! objective so a start that cannot be scored is counted as a failed candidate; the local fits run
//! as the request's polish, from the best `polish.representatives` starts by that score (every
//! start, where it equals their count).

use mantra_types::{MantraError, Result};

use super::candidate::Origin;
use super::driver::{Algorithm, Observation, Proposed, SearchContext};
use super::request::MultistartSpec;
use super::space::SearchSpace;

pub(crate) struct Multistart {
    points: Vec<Vec<f64>>,
    include_package_start: bool,
    package_start: Vec<f64>,
}

impl Multistart {
    pub(crate) fn new(spec: &MultistartSpec, space: &SearchSpace, seed: u64) -> Result<Self> {
        let n = space.dimension();
        if n > mantra_engine::sobol::MAX_DIMENSIONS {
            return Err(MantraError::Validation(format!(
                "global search: the Sobol' sequence covers at most {} dimensions; {n} are \
                 searched",
                mantra_engine::sobol::MAX_DIMENSIONS
            )));
        }
        let sequence = mantra_engine::sobol::ScrambledSobol::new(n, seed, 0, true)
            .map_err(|error| MantraError::Validation(error.to_string()))?;
        let points = (0..spec.starts as u64)
            .map(|index| {
                let u = sequence.point(index);
                (0..n)
                    .map(|j| space.low[j] + u[j] * space.width(j))
                    .collect()
            })
            .collect();
        Ok(Self {
            points,
            include_package_start: spec.include_package_start,
            package_start: space.start.clone(),
        })
    }
}

impl Algorithm for Multistart {
    fn propose(
        &mut self,
        _context: &SearchContext<'_>,
        generation: usize,
    ) -> Result<Vec<Proposed>> {
        if generation > 0 {
            return Ok(Vec::new());
        }
        let mut starts = Vec::with_capacity(self.points.len() + 1);
        if self.include_package_start {
            starts.push(Proposed::at(
                self.package_start.clone(),
                Origin::PackageStart,
            ));
        }
        starts.extend(
            self.points
                .iter()
                .map(|point| Proposed::at(point.clone(), Origin::SobolStart)),
        );
        Ok(starts)
    }

    fn observe(
        &mut self,
        _context: &mut SearchContext<'_>,
        _generation: usize,
        _first: usize,
    ) -> Result<Observation> {
        Ok(Observation::default())
    }

    fn step(&self) -> Option<f64> {
        None
    }

    fn restart(&mut self, _context: &mut SearchContext<'_>) -> Result<bool> {
        Ok(false)
    }

    fn declares_restarts(&self) -> bool {
        false
    }
}
