//! A reverse-mode tape over dense matrices, for the amortized stage's encoder alone (issue #55).
//!
//! The encoder is inference machinery: it is never part of a model package, and no population
//! quantity is differentiated through this tape. Every operation is a plain left-to-right loop, so
//! a value and a gradient are the same bits wherever they are computed.

use mantra_types::math;

/// A matrix on the tape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Id(usize);

enum Op {
    Input,
    /// Read from the weights at this offset.
    Weights(usize),
    /// `a b`.
    Product(Id, Id),
    /// `a b'`.
    ProductTransposed(Id, Id),
    Sum(Id, Id),
    /// Each row of `a` plus the one row of `b`.
    PlusRow(Id, Id),
    /// Each row of `a` times the one row of `b`, entry by entry.
    TimesRow(Id, Id),
    Scale(Id, f64),
    SoftmaxRows(Id),
    /// `x / (1 + exp(-x))`, smooth everywhere.
    Silu(Id),
    /// Each row less its mean, over its standard deviation.
    StandardizeRows(Id),
    /// The same numbers by rows as one row.
    Flatten(Id),
}

struct Node {
    rows: usize,
    columns: usize,
    value: Vec<f64>,
    op: Op,
}

/// Added to a row's variance before its square root, in the units of the (dimensionless) features.
const STANDARDIZE_VARIANCE: f64 = 1e-5;

fn logistic(x: f64) -> f64 {
    1.0 / (1.0 + math::exp(-x))
}

#[derive(Default)]
pub(super) struct Tape {
    nodes: Vec<Node>,
}

impl Tape {
    fn push(&mut self, rows: usize, columns: usize, value: Vec<f64>, op: Op) -> Id {
        debug_assert_eq!(value.len(), rows * columns);
        self.nodes.push(Node {
            rows,
            columns,
            value,
            op,
        });
        Id(self.nodes.len() - 1)
    }

    pub fn value(&self, id: Id) -> &[f64] {
        &self.nodes[id.0].value
    }

    pub fn input(&mut self, rows: usize, columns: usize, value: Vec<f64>) -> Id {
        self.push(rows, columns, value, Op::Input)
    }

    pub fn weights(&mut self, rows: usize, columns: usize, all: &[f64], offset: usize) -> Id {
        let value = all[offset..offset + rows * columns].to_vec();
        self.push(rows, columns, value, Op::Weights(offset))
    }

    pub fn product(&mut self, a: Id, b: Id) -> Id {
        let (x, y) = (&self.nodes[a.0], &self.nodes[b.0]);
        assert_eq!(x.columns, y.rows, "a product's inner sizes");
        let (rows, inner, columns) = (x.rows, x.columns, y.columns);
        let mut out = vec![0.0; rows * columns];
        for i in 0..rows {
            for l in 0..inner {
                let v = x.value[i * inner + l];
                for j in 0..columns {
                    out[i * columns + j] += v * y.value[l * columns + j];
                }
            }
        }
        self.push(rows, columns, out, Op::Product(a, b))
    }

    pub fn product_transposed(&mut self, a: Id, b: Id) -> Id {
        let (x, y) = (&self.nodes[a.0], &self.nodes[b.0]);
        assert_eq!(x.columns, y.columns, "a transposed product's inner sizes");
        let inner = x.columns;
        let (rows, columns) = (x.rows, y.rows);
        let mut out = Vec::with_capacity(rows * columns);
        for i in 0..rows {
            for j in 0..columns {
                out.push(
                    (0..inner)
                        .map(|l| x.value[i * inner + l] * y.value[j * inner + l])
                        .sum(),
                );
            }
        }
        self.push(rows, columns, out, Op::ProductTransposed(a, b))
    }

    pub fn sum(&mut self, a: Id, b: Id) -> Id {
        let (x, y) = (&self.nodes[a.0], &self.nodes[b.0]);
        assert_eq!((x.rows, x.columns), (y.rows, y.columns), "a sum's sizes");
        let out = x.value.iter().zip(&y.value).map(|(x, y)| x + y).collect();
        self.push(x.rows, x.columns, out, Op::Sum(a, b))
    }

    fn by_row(&self, a: Id, b: Id, f: impl Fn(f64, f64) -> f64) -> (usize, usize, Vec<f64>) {
        let (x, y) = (&self.nodes[a.0], &self.nodes[b.0]);
        assert_eq!((1, x.columns), (y.rows, y.columns), "a row's size");
        let out = x
            .value
            .chunks(x.columns)
            .flat_map(|row| row.iter().zip(&y.value).map(|(x, y)| f(*x, *y)))
            .collect();
        (x.rows, x.columns, out)
    }

    pub fn plus_row(&mut self, a: Id, b: Id) -> Id {
        let (rows, columns, out) = self.by_row(a, b, |x, y| x + y);
        self.push(rows, columns, out, Op::PlusRow(a, b))
    }

    pub fn times_row(&mut self, a: Id, b: Id) -> Id {
        let (rows, columns, out) = self.by_row(a, b, |x, y| x * y);
        self.push(rows, columns, out, Op::TimesRow(a, b))
    }

    pub fn scale(&mut self, a: Id, by: f64) -> Id {
        let x = &self.nodes[a.0];
        let out = x.value.iter().map(|x| x * by).collect();
        self.push(x.rows, x.columns, out, Op::Scale(a, by))
    }

    pub fn softmax_rows(&mut self, a: Id) -> Id {
        let x = &self.nodes[a.0];
        let mut out = Vec::with_capacity(x.value.len());
        for row in x.value.chunks(x.columns) {
            let most = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let start = out.len();
            out.extend(row.iter().map(|v| math::exp(v - most)));
            let total: f64 = out[start..].iter().sum();
            out[start..].iter_mut().for_each(|v| *v /= total);
        }
        self.push(x.rows, x.columns, out, Op::SoftmaxRows(a))
    }

    pub fn silu(&mut self, a: Id) -> Id {
        let x = &self.nodes[a.0];
        let out = x.value.iter().map(|x| x * logistic(*x)).collect();
        self.push(x.rows, x.columns, out, Op::Silu(a))
    }

    pub fn standardize_rows(&mut self, a: Id) -> Id {
        let x = &self.nodes[a.0];
        let n = x.columns as f64;
        let mut out = Vec::with_capacity(x.value.len());
        for row in x.value.chunks(x.columns) {
            let mean = row.iter().sum::<f64>() / n;
            let variance = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
            let sd = (variance + STANDARDIZE_VARIANCE).sqrt();
            out.extend(row.iter().map(|v| (v - mean) / sd));
        }
        self.push(x.rows, x.columns, out, Op::StandardizeRows(a))
    }

    pub fn flatten(&mut self, a: Id) -> Id {
        let value = self.nodes[a.0].value.clone();
        self.push(1, value.len(), value, Op::Flatten(a))
    }

    /// Adds to `gradient` the weights' share of `seed' d(output)`.
    pub fn pull_back(&self, output: Id, seed: &[f64], gradient: &mut [f64]) {
        let mut adjoints: Vec<Vec<f64>> = self
            .nodes
            .iter()
            .map(|node| vec![0.0; node.value.len()])
            .collect();
        adjoints[output.0].copy_from_slice(seed);
        for (index, node) in self.nodes.iter().enumerate().rev() {
            let own = std::mem::take(&mut adjoints[index]);
            let columns = node.columns;
            let mut add = |to: Id, share: &mut dyn FnMut(usize) -> f64| {
                for (at, sum) in adjoints[to.0].iter_mut().enumerate() {
                    *sum += share(at);
                }
            };
            match node.op {
                Op::Input => {}
                Op::Weights(offset) => {
                    for (sum, g) in gradient[offset..].iter_mut().zip(&own) {
                        *sum += g;
                    }
                }
                Op::Product(a, b) => {
                    let (x, y) = (&self.nodes[a.0], &self.nodes[b.0]);
                    let inner = x.columns;
                    add(a, &mut |at| {
                        let (i, l) = (at / inner, at % inner);
                        (0..columns)
                            .map(|j| own[i * columns + j] * y.value[l * columns + j])
                            .sum()
                    });
                    let mut share = vec![0.0; inner * columns];
                    for i in 0..x.rows {
                        for l in 0..inner {
                            let v = x.value[i * inner + l];
                            for j in 0..columns {
                                share[l * columns + j] += v * own[i * columns + j];
                            }
                        }
                    }
                    add(b, &mut |at| share[at]);
                }
                Op::ProductTransposed(a, b) => {
                    let (x, y) = (&self.nodes[a.0], &self.nodes[b.0]);
                    let inner = x.columns;
                    let (mut left, mut right) =
                        (vec![0.0; x.value.len()], vec![0.0; y.value.len()]);
                    for i in 0..x.rows {
                        for j in 0..columns {
                            let g = own[i * columns + j];
                            for l in 0..inner {
                                left[i * inner + l] += g * y.value[j * inner + l];
                                right[j * inner + l] += g * x.value[i * inner + l];
                            }
                        }
                    }
                    add(a, &mut |at| left[at]);
                    add(b, &mut |at| right[at]);
                }
                Op::Sum(a, b) => {
                    add(a, &mut |at| own[at]);
                    add(b, &mut |at| own[at]);
                }
                Op::PlusRow(a, b) => {
                    add(a, &mut |at| own[at]);
                    add(b, &mut |j| {
                        (0..node.rows).map(|i| own[i * columns + j]).sum()
                    });
                }
                Op::TimesRow(a, b) => {
                    let (x, y) = (&self.nodes[a.0], &self.nodes[b.0]);
                    add(a, &mut |at| own[at] * y.value[at % columns]);
                    add(b, &mut |j| {
                        (0..node.rows)
                            .map(|i| own[i * columns + j] * x.value[i * columns + j])
                            .sum()
                    });
                }
                Op::Scale(a, by) => add(a, &mut |at| own[at] * by),
                Op::SoftmaxRows(a) => {
                    let mean: Vec<f64> = own
                        .chunks(columns)
                        .zip(node.value.chunks(columns))
                        .map(|(g, p)| g.iter().zip(p).map(|(g, p)| g * p).sum())
                        .collect();
                    add(a, &mut |at| node.value[at] * (own[at] - mean[at / columns]));
                }
                Op::Silu(a) => {
                    let x = &self.nodes[a.0].value;
                    add(a, &mut |at| {
                        let s = logistic(x[at]);
                        own[at] * s * (1.0 + x[at] * (1.0 - s))
                    });
                }
                Op::StandardizeRows(a) => {
                    let x = &self.nodes[a.0].value;
                    let n = columns as f64;
                    // Of each row: the scale, and the means of the adjoint and of its product
                    // with the standardized entries.
                    let rows: Vec<[f64; 3]> = (0..node.rows)
                        .map(|i| {
                            let row = i * columns..(i + 1) * columns;
                            let mean = x[row.clone()].iter().sum::<f64>() / n;
                            let variance = x[row.clone()]
                                .iter()
                                .map(|v| (v - mean) * (v - mean))
                                .sum::<f64>()
                                / n;
                            let g = &own[row.clone()];
                            [
                                (variance + STANDARDIZE_VARIANCE).sqrt(),
                                g.iter().sum::<f64>() / n,
                                g.iter()
                                    .zip(&node.value[row])
                                    .map(|(g, z)| g * z)
                                    .sum::<f64>()
                                    / n,
                            ]
                        })
                        .collect();
                    add(a, &mut |at| {
                        let [sd, g, gz] = rows[at / columns];
                        (own[at] - g - node.value[at] * gz) / sd
                    });
                }
                Op::Flatten(a) => add(a, &mut |at| own[at]),
            }
        }
    }
}
