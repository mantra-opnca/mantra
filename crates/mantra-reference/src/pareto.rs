//! Independent multiobjective references (issue #350): a nondominated filter written as a sweep,
//! the hypervolume of a two-objective set, and NSGA-II (Deb et al. 2002) as a comparator.
//!
//! None of it is shared with the production traversal, which is a sequence of constrained smooth
//! solves. NSGA-II gives a stochastic approximation set, never a certificate of the true front. It
//! is written from the paper: fast nondominated sorting, crowding distance, constrained
//! domination, binary tournaments, simulated binary crossover and polynomial mutation. A point
//! whose evaluation fails is counted and never enters a parent pool.

use mantra_types::math;

/// The indices no other member dominates (every objective minimized; exact ties all stay), found by
/// sweeping the members in lexicographic order: a member can only be dominated by an earlier one.
pub fn nondominated_sweep(points: &[Vec<f64>]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..points.len()).collect();
    order.sort_by(|a, b| {
        points[*a]
            .iter()
            .zip(&points[*b])
            .map(|(x, y)| x.partial_cmp(y).expect("finite objectives"))
            .find(|o| o.is_ne())
            .unwrap_or(a.cmp(b))
    });
    let mut kept: Vec<usize> = Vec::new();
    for i in order {
        let beaten = kept.iter().any(|k| {
            points[*k] != points[i] && points[*k].iter().zip(&points[i]).all(|(a, b)| a <= b)
        });
        if !beaten {
            kept.push(i);
        }
    }
    kept.sort_unstable();
    kept
}

/// The area a two-objective set dominates inside the box below `reference`.
pub fn hypervolume_2d(points: &[[f64; 2]], reference: [f64; 2]) -> f64 {
    let mut inside: Vec<[f64; 2]> = points
        .iter()
        .copied()
        .filter(|p| p[0] < reference[0] && p[1] < reference[1])
        .collect();
    inside.sort_by(|a, b| a[0].partial_cmp(&b[0]).expect("finite objectives"));
    let (mut area, mut ceiling) = (0.0, reference[1]);
    for p in inside {
        if p[1] < ceiling {
            area += (reference[0] - p[0]) * (ceiling - p[1]);
            ceiling = p[1];
        }
    }
    area
}

/// One evaluated point: its objectives and its total constraint violation (zero where feasible).
#[derive(Debug, Clone, PartialEq)]
pub struct Evaluated {
    pub objectives: Vec<f64>,
    pub violation: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Individual {
    pub x: Vec<f64>,
    pub evaluated: Evaluated,
}

#[derive(Debug, Clone, Copy)]
pub struct Nsga2 {
    /// Members of a generation; even.
    pub population: usize,
    pub generations: usize,
    pub seed: u64,
    pub crossover_probability: f64,
    pub crossover_index: f64,
    pub mutation_index: f64,
}

impl Default for Nsga2 {
    /// The paper's real-coded settings: crossover probability 0.9, both distribution indices 20,
    /// mutation probability one over the number of variables.
    fn default() -> Self {
        Self {
            population: 100,
            generations: 250,
            seed: 1,
            crossover_probability: 0.9,
            crossover_index: 20.0,
            mutation_index: 20.0,
        }
    }
}

pub struct Nsga2Result {
    /// The last generation's feasible members of the first front.
    pub front: Vec<Individual>,
    pub evaluations: usize,
    pub failed: usize,
}

/// SplitMix64.
struct Stream(u64);

impl Stream {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn below(&mut self, n: usize) -> usize {
        ((self.uniform() * n as f64) as usize).min(n - 1)
    }
}

/// Deb's constrained domination: a feasible point beats an infeasible one, of two infeasible ones
/// the smaller violation wins, of two feasible ones Pareto dominance decides.
fn beats(a: &Evaluated, b: &Evaluated) -> bool {
    match (a.violation > 0.0, b.violation > 0.0) {
        (false, true) => true,
        (true, false) => false,
        (true, true) => a.violation < b.violation,
        (false, false) => {
            a.objectives != b.objectives
                && a.objectives.iter().zip(&b.objectives).all(|(x, y)| x <= y)
        }
    }
}

/// The front each member is in, by the paper's domination counts.
fn sort_fronts(members: &[Individual]) -> Vec<Vec<usize>> {
    let n = members.len();
    let mut beaten_by = vec![0usize; n];
    let mut beats_these: Vec<Vec<usize>> = vec![Vec::new(); n];
    for p in 0..n {
        for q in 0..n {
            if p != q && beats(&members[p].evaluated, &members[q].evaluated) {
                beats_these[p].push(q);
                beaten_by[q] += 1;
            }
        }
    }
    let mut fronts = Vec::new();
    let mut current: Vec<usize> = (0..n).filter(|p| beaten_by[*p] == 0).collect();
    while !current.is_empty() {
        let mut next = Vec::new();
        for p in &current {
            for q in &beats_these[*p] {
                beaten_by[*q] -= 1;
                if beaten_by[*q] == 0 {
                    next.push(*q);
                }
            }
        }
        next.sort_unstable();
        fronts.push(std::mem::replace(&mut current, next));
    }
    fronts
}

/// Each member of `front`'s crowding distance, in the order of `front`.
fn crowding(members: &[Individual], front: &[usize]) -> Vec<f64> {
    let mut distance = vec![0.0; front.len()];
    let objectives = members[front[0]].evaluated.objectives.len();
    for m in 0..objectives {
        let value = |k: usize| members[front[k]].evaluated.objectives[m];
        let mut order: Vec<usize> = (0..front.len()).collect();
        order.sort_by(|a, b| {
            value(*a)
                .partial_cmp(&value(*b))
                .expect("finite")
                .then(a.cmp(b))
        });
        let (low, high) = (order[0], order[order.len() - 1]);
        distance[low] = f64::INFINITY;
        distance[high] = f64::INFINITY;
        let range = value(high) - value(low);
        if range > 0.0 {
            for w in order.windows(3) {
                distance[w[1]] += (value(w[2]) - value(w[0])) / range;
            }
        }
    }
    distance
}

impl Nsga2 {
    /// Runs over the box `bounds`; `evaluate` returns `None` for a point with no value.
    pub fn run(
        &self,
        bounds: &[(f64, f64)],
        mut evaluate: impl FnMut(&[f64]) -> Option<Evaluated>,
    ) -> Nsga2Result {
        let mut stream = Stream(self.seed);
        let (mut evaluations, mut failed) = (0, 0);
        let mut try_point = |x: Vec<f64>| {
            evaluations += 1;
            let evaluated = evaluate(&x);
            failed += usize::from(evaluated.is_none());
            evaluated.map(|evaluated| Individual { x, evaluated })
        };
        let mut parents: Vec<Individual> = Vec::new();
        for _ in 0..self.population {
            let x = bounds
                .iter()
                .map(|(l, u)| l + (u - l) * stream.uniform())
                .collect();
            parents.extend(try_point(x));
        }
        for _ in 0..self.generations {
            if parents.len() < 2 {
                break;
            }
            let fronts = sort_fronts(&parents);
            let (mut rank, mut crowd) = (vec![0; parents.len()], vec![0.0; parents.len()]);
            for (r, front) in fronts.iter().enumerate() {
                for (i, d) in front.iter().zip(crowding(&parents, front)) {
                    rank[*i] = r;
                    crowd[*i] = d;
                }
            }
            let pick = |stream: &mut Stream| {
                let (a, b) = (stream.below(parents.len()), stream.below(parents.len()));
                if rank[b] < rank[a] || (rank[b] == rank[a] && crowd[b] > crowd[a]) {
                    b
                } else {
                    a
                }
            };
            let mut children = Vec::new();
            for _ in 0..self.population / 2 {
                let (a, b) = (pick(&mut stream), pick(&mut stream));
                let (mut x, mut y) = (parents[a].x.clone(), parents[b].x.clone());
                self.cross(&mut x, &mut y, bounds, &mut stream);
                for child in [&mut x, &mut y] {
                    self.mutate(child, bounds, &mut stream);
                }
                children.extend(try_point(x));
                children.extend(try_point(y));
            }
            parents.extend(children);
            let mut next: Vec<usize> = Vec::new();
            for front in sort_fronts(&parents) {
                let room = self.population - next.len();
                if front.len() <= room {
                    next.extend(front);
                    continue;
                }
                let distance = crowding(&parents, &front);
                let mut order: Vec<usize> = (0..front.len()).collect();
                order.sort_by(|a, b| {
                    distance[*b]
                        .partial_cmp(&distance[*a])
                        .expect("not NaN")
                        .then(a.cmp(b))
                });
                next.extend(order[..room].iter().map(|k| front[*k]));
                break;
            }
            parents = next.into_iter().map(|i| parents[i].clone()).collect();
        }
        let front = sort_fronts(&parents)
            .into_iter()
            .next()
            .unwrap_or_default()
            .into_iter()
            .map(|i| parents[i].clone())
            .filter(|p| p.evaluated.violation == 0.0)
            .collect();
        Nsga2Result {
            front,
            evaluations,
            failed,
        }
    }

    /// Simulated binary crossover within bounds, each variable crossed with probability one half.
    fn cross(&self, x: &mut [f64], y: &mut [f64], bounds: &[(f64, f64)], stream: &mut Stream) {
        if stream.uniform() > self.crossover_probability {
            return;
        }
        let power = self.crossover_index + 1.0;
        for ((a, b), (l, u)) in x.iter_mut().zip(y.iter_mut()).zip(bounds) {
            if stream.uniform() > 0.5 || (*a - *b).abs() < 1e-14 {
                continue;
            }
            let (low, high) = (a.min(*b), a.max(*b));
            let draw = stream.uniform();
            let spread = |room: f64| {
                let alpha = 2.0 - math::powf(1.0 + 2.0 * room / (high - low), -power);
                if draw <= 1.0 / alpha {
                    math::powf(draw * alpha, 1.0 / power)
                } else {
                    math::powf(1.0 / (2.0 - draw * alpha), 1.0 / power)
                }
            };
            let middle = low + high;
            let first = 0.5 * (middle - spread(low - l) * (high - low));
            let second = 0.5 * (middle + spread(u - high) * (high - low));
            let (first, second) = (first.clamp(*l, *u), second.clamp(*l, *u));
            (*a, *b) = if stream.uniform() <= 0.5 {
                (second, first)
            } else {
                (first, second)
            };
        }
    }

    /// Polynomial mutation within bounds.
    fn mutate(&self, x: &mut [f64], bounds: &[(f64, f64)], stream: &mut Stream) {
        let probability = 1.0 / x.len() as f64;
        let power = self.mutation_index + 1.0;
        for (v, (l, u)) in x.iter_mut().zip(bounds) {
            if stream.uniform() > probability {
                continue;
            }
            let draw = stream.uniform();
            let (below, above) = ((*v - l) / (u - l), (u - *v) / (u - l));
            let step = if draw < 0.5 {
                math::powf(
                    2.0 * draw + (1.0 - 2.0 * draw) * math::powf(1.0 - below, power),
                    1.0 / power,
                ) - 1.0
            } else {
                1.0 - math::powf(
                    2.0 * (1.0 - draw) + 2.0 * (draw - 0.5) * math::powf(1.0 - above, power),
                    1.0 / power,
                )
            };
            *v = (*v + step * (u - l)).clamp(*l, *u);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sweep_keeps_ties_and_drops_a_point_equal_on_one_objective_and_worse_on_the_other() {
        let points = [
            [1.0, 4.0],
            [2.0, 2.0],
            [2.0, 2.0],
            [2.0, 3.0],
            [4.0, 1.0],
            [5.0, 1.0],
        ]
        .map(|p| p.to_vec());
        assert_eq!(nondominated_sweep(&points), [0, 1, 2, 4]);
    }

    #[test]
    fn a_hypervolume_is_the_area_of_the_union_of_boxes() {
        // (3-1)(3-2) + (3-2)(2-1), the third point dominated, the fourth outside the box.
        let area = hypervolume_2d(
            &[[2.0, 1.0], [1.0, 2.0], [2.5, 2.5], [4.0, 0.0]],
            [3.0, 3.0],
        );
        assert_eq!(area, 3.0);
    }

    /// Schaffer's problem, `x^2` and `(x - 2)^2`: the front is `x` in `[0, 2]`. A third of the box
    /// has no value and is counted, never bred from.
    #[test]
    fn nsga2_finds_schaffers_front_and_counts_failed_points() {
        let search = Nsga2 {
            population: 40,
            generations: 60,
            ..Nsga2::default()
        };
        let run = |seed: u64| {
            Nsga2 { seed, ..search }.run(&[(-10.0, 5.0)], |x| {
                (x[0] > -5.0).then(|| Evaluated {
                    objectives: vec![x[0] * x[0], (x[0] - 2.0) * (x[0] - 2.0)],
                    violation: 0.0,
                })
            })
        };
        let result = run(3);
        assert_eq!(result.evaluations, 40 + 60 * 40);
        assert!(result.failed > 0);
        assert!(result.front.len() > 30);
        for p in &result.front {
            assert!((-1e-2..=2.0 + 1e-2).contains(&p.x[0]), "{:?}", p.x);
        }
        let points: Vec<[f64; 2]> = result
            .front
            .iter()
            .map(|p| [p.evaluated.objectives[0], p.evaluated.objectives[1]])
            .collect();
        // The front `f2 = (2 - sqrt f1)^2` leaves 4*4 - 8/3 of the box [0, 4]^2 dominated.
        let exact = 16.0 - 8.0 / 3.0;
        let share = hypervolume_2d(&points, [4.0, 4.0]) / exact;
        assert!((0.97..=1.0 + 1e-12).contains(&share), "{share}");
        assert_eq!(run(3).front, result.front);
        assert_ne!(run(4).front, result.front);
    }

    #[test]
    fn a_constraint_moves_the_front_to_its_boundary() {
        let search = Nsga2 {
            population: 40,
            generations: 80,
            ..Nsga2::default()
        };
        let result = search.run(&[(-5.0, 5.0)], |x| {
            Some(Evaluated {
                objectives: vec![x[0] * x[0], (x[0] - 2.0) * (x[0] - 2.0)],
                violation: (1.0 - x[0]).max(0.0),
            })
        });
        let lowest = result
            .front
            .iter()
            .map(|p| p.x[0])
            .fold(f64::INFINITY, f64::min);
        assert!((1.0..1.02).contains(&lowest), "{lowest}");
    }
}
