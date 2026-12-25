//! The search's random streams (issue #306): one stream per
//! `(seed, run, restart, generation, operator, index)`, from the engine's keyed generator. A
//! stream is never shared between operators, so turning one operator on or off leaves every
//! other operator's draws as they were, and the order candidates are evaluated in never moves a
//! draw.

use mantra_engine::rng::KeyedRng;

/// The keyed streams of one run of a search (the main run, or one pilot run).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Streams {
    seed: u64,
    run_id: String,
}

impl Streams {
    /// The streams of `algorithm`'s main run.
    pub fn new(seed: u64, algorithm: &str) -> Self {
        Self {
            seed,
            run_id: format!("global_search/v1/{algorithm}"),
        }
    }

    /// The streams of pilot run `run`.
    pub fn pilot(&self, run: usize) -> Self {
        Self {
            seed: self.seed,
            run_id: format!("{}/pilot/{run}", self.run_id),
        }
    }

    /// The streams of worker `worker` of a cooperative search (issue #453).
    pub fn worker(&self, worker: usize) -> Self {
        Self {
            seed: self.seed,
            run_id: format!("{}/worker/{worker}", self.run_id),
        }
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// The stream of `operator`'s `index`-th draw set in `generation` of `restart`.
    pub fn rng(&self, restart: usize, generation: usize, index: usize, operator: &str) -> KeyedRng {
        KeyedRng::new(
            self.seed,
            Some(&self.run_id),
            restart,
            &format!("{generation}/{index}"),
            operator,
        )
    }

    /// `count` uniforms on `(0, 1)`.
    pub fn uniforms(
        &self,
        restart: usize,
        generation: usize,
        index: usize,
        operator: &str,
        count: usize,
    ) -> Vec<f64> {
        let mut rng = self.rng(restart, generation, index, operator);
        (0..count).map(|_| rng.sample_uniform()).collect()
    }

    /// `count` standard normals.
    pub fn normals(
        &self,
        restart: usize,
        generation: usize,
        index: usize,
        operator: &str,
        count: usize,
    ) -> Vec<f64> {
        let mut rng = self.rng(restart, generation, index, operator);
        (0..count).map(|_| rng.sample_standard_normal()).collect()
    }
}
