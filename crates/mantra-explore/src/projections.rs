//! Plotting-ready binned projections of a point table (issue #65, stage 5).

use crate::report::*;

fn bin(value: f64, min: f64, max: f64, bins: usize) -> usize {
    let t = (value - min) / (max - min);
    ((t * bins as f64).floor().max(0.0) as usize).min(bins - 1)
}

fn edges(min: f64, max: f64, bins: usize) -> Vec<f64> {
    (0..=bins)
        .map(|k| min + (max - min) * k as f64 / bins as f64)
        .collect()
}

#[derive(Default, Clone)]
struct Cell {
    points: usize,
    failed: usize,
    evaluated: usize,
    sum: f64,
    min: Option<(f64, usize)>,
}

impl Cell {
    fn add(&mut self, p: &PointRecord) {
        self.points += 1;
        match p.value {
            Some(v) if p.status != PointStatus::EvaluationFailed => {
                self.evaluated += 1;
                self.sum += v;
                if self.min.is_none_or(|(m, _)| v < m) {
                    self.min = Some((v, p.point_id));
                }
            }
            _ => self.failed += 1,
        }
    }

    fn finish(&self) -> ProjectionCell {
        ProjectionCell {
            points: self.points,
            failed: self.failed,
            evaluated: self.evaluated,
            min_value: self.min.map(|(v, _)| v),
            mean_value: (self.evaluated > 0).then(|| self.sum / self.evaluated as f64),
            min_point_id: self.min.map(|(_, id)| id),
        }
    }
}

pub(crate) fn projections(
    evaluand: &str,
    bins: usize,
    axes: &[ResolvedAxis],
    points: &[PointRecord],
    profiled: bool,
) -> ProjectionsResult {
    let mut one: Vec<Vec<Cell>> = vec![vec![Cell::default(); bins]; axes.len()];
    let pair_index: Vec<(usize, usize)> = (0..axes.len())
        .flat_map(|i| (i + 1..axes.len()).map(move |j| (i, j)))
        .collect();
    let mut two: Vec<Vec<Cell>> = vec![vec![Cell::default(); bins * bins]; pair_index.len()];
    for p in points {
        let b: Vec<usize> = axes
            .iter()
            .zip(&p.axis_values)
            .map(|(a, v)| bin(*v, a.min, a.max, bins))
            .collect();
        for (i, cells) in one.iter_mut().enumerate() {
            cells[b[i]].add(p);
        }
        for (k, &(i, j)) in pair_index.iter().enumerate() {
            two[k][b[i] * bins + b[j]].add(p);
        }
    }
    ProjectionsResult {
        evaluand: evaluand.to_string(),
        bins,
        reading: if profiled {
            "per-cell min and mean over evaluated points; every point is already a profile over the nuisance coordinates"
        } else {
            "per-cell min and mean over evaluated points of the held-at-anchor surface; a minimum over a cell is a projection, not a profile"
        }
        .into(),
        axes: axes
            .iter()
            .zip(&one)
            .map(|(a, cells)| AxisProjection {
                coordinate: a.coordinate.clone(),
                edges: edges(a.min, a.max, bins),
                cells: cells.iter().map(Cell::finish).collect(),
            })
            .collect(),
        pairs: pair_index
            .iter()
            .zip(&two)
            .map(|(&(i, j), cells)| PairProjection {
                x: axes[i].coordinate.clone(),
                y: axes[j].coordinate.clone(),
                x_edges: edges(axes[i].min, axes[i].max, bins),
                y_edges: edges(axes[j].min, axes[j].max, bins),
                cells: cells.iter().map(Cell::finish).collect(),
            })
            .collect(),
    }
}
