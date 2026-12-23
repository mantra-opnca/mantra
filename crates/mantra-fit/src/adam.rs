/// Kingma and Ba's Adam with bias correction, on one block of parameters.
pub struct Adam {
    first: Vec<f64>,
    second: Vec<f64>,
    steps: i32,
}

impl Adam {
    pub fn new(length: usize) -> Self {
        Self {
            first: vec![0.0; length],
            second: vec![0.0; length],
            steps: 0,
        }
    }

    /// The step from the gradient at rate `rate`.
    pub fn step(&mut self, gradient: &[f64], rate: f64) -> Vec<f64> {
        const BETA1: f64 = 0.9;
        const BETA2: f64 = 0.999;
        const EPSILON: f64 = 1e-8;
        self.steps += 1;
        let (c1, c2) = (1.0 - BETA1.powi(self.steps), 1.0 - BETA2.powi(self.steps));
        gradient
            .iter()
            .zip(self.first.iter_mut().zip(&mut self.second))
            .map(|(g, (m, v))| {
                *m = BETA1 * *m + (1.0 - BETA1) * g;
                *v = BETA2 * *v + (1.0 - BETA2) * g * g;
                -rate * (*m / c1) / ((*v / c2).sqrt() + EPSILON)
            })
            .collect()
    }
}
