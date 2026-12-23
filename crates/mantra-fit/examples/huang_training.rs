//! Issue #448. Study-level Eq. 7 training only. The driver's package expresses the
//! physical state as displacement + cumulative dose times gain. Between boluses
//! the physical state thus follows the compiled network directly.
use mantra_data::{compile_event_document, load_event_document, EventKind, SubjectEvents};
use mantra_fit::adam::Adam;
use mantra_model::{
    load_model_package,
    networks::{network_action, NetworkDeclaration},
};
use serde::Deserialize;
use serde_json::json;
use std::{collections::BTreeMap, fs};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Vector = Vec<f64>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    states: Vec<String>,
    gain: Vector,
    step: f64,
    epochs: usize,
    // Folded slot i = offset + scale * raw[i] + mix * sum(raw[row]).
    raw: Vector,
    chart: Vec<(f64, f64, f64, usize, usize)>,
}
impl Request {
    fn fold(&self) -> Vector {
        self.chart
            .iter()
            .enumerate()
            .map(|(i, &(offset, scale, mix, a, b))| {
                offset + scale * self.raw[i] + mix * self.raw[a..b].iter().sum::<f64>()
            })
            .collect()
    }
    fn pullback(&self, g: &[f64]) -> Vector {
        let mut out = vec![0.; g.len()];
        for (i, &(_, scale, mix, a, b)) in self.chart.iter().enumerate() {
            out[i] += scale * g[i];
            for v in &mut out[a..b] {
                *v += mix * g[i];
            }
        }
        out
    }
}

struct Arm {
    dose: f64,
    grid: Vector,
    curves: BTreeMap<usize, Vec<(usize, f64)>>,
}
impl Arm {
    fn read(subject: &SubjectEvents, r: &Request) -> Result<Self> {
        let mut grid = vec![0.0];
        let mut dose = None;
        let mut curves = BTreeMap::<usize, Vec<_>>::new();
        for e in &subject.events {
            match &e.event {
                EventKind::Dose {
                    amount: Some(d), ..
                } if e.time == 0. && dose.is_none() && *d > 0. => dose = Some(*d),
                EventKind::AggregateObservation {
                    value: Some(value), ..
                } if (0.0..7.0).contains(&e.time) && *value > 0. && dose.is_some() => {
                    let id = &e.endpoint.as_ref().ok_or("missing endpoint")?.0;
                    let j = r
                        .states
                        .iter()
                        .position(|s| s == id)
                        .ok_or("unknown endpoint")?;
                    let start = *grid.last().unwrap();
                    let n = ((e.time - start) / r.step).ceil() as usize;
                    for i in 1..=n {
                        grid.push(if i == n {
                            e.time
                        } else {
                            start + (e.time - start) * i as f64 / n as f64
                        });
                    }
                    curves.entry(j).or_default().push((grid.len() - 1, *value));
                }
                _ => return Err(format!("unexpected training row {}", e.source_row).into()),
            }
        }
        if curves.is_empty() {
            return Err("empty arm".into());
        }
        Ok(Self {
            dose: dose.ok_or("no dose")?,
            grid,
            curves,
        })
    }

    // Prefix augmentation can be counted once per observation: a difference
    // occurs exactly as often as its later endpoint.
    fn error(&self, y: &[Vector], bar: &mut [Vector]) -> f64 {
        let count = |i: usize| {
            (1..=10)
                .filter(|k| self.grid[i] <= 21. / *k as f64 + 1e-12)
                .count() as f64
        };
        let mut counts = [0.; 2];
        for c in self.curves.values() {
            for (k, &(i, _)) in c.iter().enumerate() {
                counts[0] += count(i);
                if k > 0 {
                    counts[1] += count(i);
                }
            }
        }
        let mut total = 0.;
        for (&j, c) in &self.curves {
            for (k, &(i, o)) in c.iter().enumerate() {
                let p = y[i][j];
                let residual = p - o;
                let div = p.max(0.1 * o);
                let w = 10. * count(i) / (self.dose * counts[0]);
                let mut numerator = w * residual * residual;
                bar[i][j] += 2. * w * residual / div;
                if let Some(&(next, obs)) = c.get(k + 1) {
                    let delta = residual - (y[next][j] - obs);
                    let wt = count(next) / (self.dose * counts[1]);
                    numerator += wt * delta * delta;
                    let d = 2. * wt * delta / div;
                    bar[i][j] += d;
                    bar[next][j] -= d;
                }
                total += numerator / div;
                if p >= 0.1 * o {
                    bar[i][j] -= numerator / (div * div);
                }
            }
        }
        total
    }

    fn evaluate(
        &self,
        net: &NetworkDeclaration,
        gain: &[f64],
        slots: &[f64],
        gradient: &mut [f64],
    ) -> Result<f64> {
        // Classical RK4 tableau. Store stage inputs and propagate cotangents
        // through the discrete step in reverse tableau order.
        let mut y: Vec<Vector> = vec![gain.iter().map(|x| x * self.dose).collect()];
        let mut stages = Vec::new();
        let b = [1. / 6., 1. / 3., 1. / 3., 1. / 6.];
        let a = [0., 0.5, 0.5, 1.];
        for t in self.grid.windows(2) {
            let h = t[1] - t[0];
            let base = y.last().unwrap();
            let mut next = base.clone();
            let mut slope = vec![0.; base.len()];
            for k in 0..4 {
                let mut x = base.clone();
                axpy(&mut x, h * a[k], &slope);
                slope = network_action(net, slots, &x, None)?;
                axpy(&mut next, h * b[k], &slope);
                stages.push(x);
            }
            y.push(next);
        }
        let mut bar = vec![vec![0.; gain.len()]; y.len()];
        let value = self.error(&y, &mut bar);
        for i in (1..y.len()).rev() {
            let h = self.grid[i] - self.grid[i - 1];
            let (prev, after) = bar.split_at_mut(i);
            let end = &after[0];
            axpy(&mut prev[i - 1], 1., end);
            let mut seed = vec![0.; end.len()];
            for k in (0..4).rev() {
                axpy(&mut seed, h * b[k], end);
                let dx =
                    network_action(net, slots, &stages.pop().unwrap(), Some((&seed, gradient)))?;
                axpy(&mut prev[i - 1], 1., &dx);
                for (v, d) in seed.iter_mut().zip(dx) {
                    *v = h * a[k] * d;
                }
            }
        }
        Ok(value)
    }
}
fn axpy(y: &mut [f64], a: f64, x: &[f64]) {
    for (v, u) in y.iter_mut().zip(x) {
        *v += a * u;
    }
}

fn main() -> Result<()> {
    let paths: Vec<_> = std::env::args().skip(1).collect();
    let [model, events, request] = paths.as_slice() else {
        return Err("expected MODEL EVENTS REQUEST".into());
    };
    let package = load_model_package(&fs::read(model)?)?.package;
    let plan = package.compile()?;
    let population = compile_event_document(&load_event_document(&fs::read(events)?)?.document)?;
    let mut r: Request = serde_json::from_slice(&fs::read(request)?)?;
    let [compiled] = plan.networks.as_slice() else {
        return Err("expected one network".into());
    };
    let net = &package.scientific_model.networks[0];
    let n = r.states.len();
    if net.inputs.len() != n
        || net.outputs.len() != n
        || r.gain.len() != n
        || compiled.layers != net.layers
        || r.raw.len() != r.chart.len()
        || compiled.parameters.len() != r.raw.len()
        || !r.step.is_finite()
        || r.step <= 0.
        || r.chart
            .iter()
            .any(|&(_, _, _, a, b)| a > b || b > r.raw.len())
        || net.inputs.iter().any(|x| x.center != 0. || x.scale != 1.)
        || population.subjects.is_empty()
    {
        return Err("inconsistent Huang network".into());
    }
    let fixed: BTreeMap<_, _> = plan.fixed_parameter_values().into_iter().collect();
    for (id, x) in compiled.parameters.iter().zip(r.fold()) {
        if (fixed[&id.0] - x).abs() > 1e-12 {
            return Err(format!("wrong start for {}", id.0).into());
        }
    }
    let arms = population
        .subjects
        .iter()
        .map(|s| Arm::read(s, &r))
        .collect::<Result<Vec<_>>>()?;
    let mut adam = Adam::new(r.raw.len());
    let mut history = Vec::new();
    let mut initial_gradient = None;
    for epoch in 0..=r.epochs {
        let slots = r.fold();
        let mut g = vec![0.; slots.len()];
        let mut loss = 0.;
        for arm in &arms {
            loss += arm.evaluate(net, &r.gain, &slots, &mut g)?;
        }
        let mut grad = r.pullback(&g);
        if !loss.is_finite() || !grad.iter().all(|x| x.is_finite()) {
            return Err(format!("nonfinite epoch {epoch}").into());
        }
        history.push(loss);
        if epoch == 0 {
            initial_gradient = Some(grad.clone());
        }
        if epoch == r.epochs {
            break;
        }
        axpy(&mut grad, 1e-8, &r.raw);
        axpy(&mut r.raw, 1., &adam.step(&grad, 5e-4));
    }
    println!(
        "{}",
        json!({"history":history,"initial_gradient":initial_gradient,"raw":r.raw})
    );
    Ok(())
}
