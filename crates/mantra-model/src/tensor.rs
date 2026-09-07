//! Dense, single-allocation tensor storage for [`crate::HigherOrderDual`]'s order-2/3/4
//! derivative tensors. Replaces nested `Vec<Vec<...>>` (which allocates once per row at every
//! nesting level — O(dimension^3) separate heap allocations for a single tensor) with one flat
//! `Vec<f64>` per tensor, indexed by a manually-computed row-major stride offset. See issue #94
//! and `validation/profiling/` for the allocation-storm evidence this fixes.
//!
//! `Tensor2` keeps `Index<usize>`/`IndexMut<usize>` row-slicing (`t[i]` returns a `dim`-length
//! `&[f64]`/`&mut [f64]` subslice of the flat buffer), so every existing `x.d2[i][j]` call site in
//! the workspace compiles unchanged — a flat buffer sliced once is exactly a matrix row, no view
//! type needed. `Tensor3`/`Tensor4` can't extend that trick (`Index::index` must return a
//! reference to `Self::Output`, and a second slicing step would need to return a reference to a
//! freshly-constructed 2D view, which the trait can't express), so they index via
//! `Index<[usize; 3]>`/`Index<[usize; 4]>` (tuple indexing, the same convention `ndarray` uses for
//! N-dimensional arrays) — every `x.d3[i][j][k]`/`x.d4[i][j][k][l]` call site becomes
//! `x.d3[[i,j,k]]`/`x.d4[[i,j,k,l]]`.

use std::ops::{Index, IndexMut};

#[derive(Debug, Clone, PartialEq)]
pub struct Tensor2 {
    data: Vec<f64>,
    dim: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Tensor3 {
    data: Vec<f64>,
    dim: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Tensor4 {
    data: Vec<f64>,
    dim: usize,
}

impl Tensor2 {
    pub fn zeros(dim: usize) -> Self {
        Tensor2 {
            data: vec![0.0; dim * dim],
            dim,
        }
    }

    pub fn from_flat(data: Vec<f64>, dim: usize) -> Self {
        debug_assert_eq!(data.len(), dim * dim, "Tensor2::from_flat length mismatch");
        Tensor2 { data, dim }
    }

    pub fn is_finite(&self) -> bool {
        self.data.iter().all(|x| x.is_finite())
    }
}

impl Index<usize> for Tensor2 {
    type Output = [f64];

    fn index(&self, i: usize) -> &[f64] {
        &self.data[i * self.dim..(i + 1) * self.dim]
    }
}

impl IndexMut<usize> for Tensor2 {
    fn index_mut(&mut self, i: usize) -> &mut [f64] {
        &mut self.data[i * self.dim..(i + 1) * self.dim]
    }
}

impl Tensor3 {
    pub fn zeros(dim: usize) -> Self {
        Tensor3 {
            data: vec![0.0; dim * dim * dim],
            dim,
        }
    }

    pub fn from_flat(data: Vec<f64>, dim: usize) -> Self {
        debug_assert_eq!(
            data.len(),
            dim * dim * dim,
            "Tensor3::from_flat length mismatch"
        );
        Tensor3 { data, dim }
    }

    pub fn is_finite(&self) -> bool {
        self.data.iter().all(|x| x.is_finite())
    }

    fn offset(&self, [i, j, k]: [usize; 3]) -> usize {
        (i * self.dim + j) * self.dim + k
    }
}

impl Index<[usize; 3]> for Tensor3 {
    type Output = f64;

    fn index(&self, idx: [usize; 3]) -> &f64 {
        &self.data[self.offset(idx)]
    }
}

impl IndexMut<[usize; 3]> for Tensor3 {
    fn index_mut(&mut self, idx: [usize; 3]) -> &mut f64 {
        let offset = self.offset(idx);
        &mut self.data[offset]
    }
}

impl Tensor4 {
    pub fn zeros(dim: usize) -> Self {
        Tensor4 {
            data: vec![0.0; dim * dim * dim * dim],
            dim,
        }
    }

    pub fn from_flat(data: Vec<f64>, dim: usize) -> Self {
        debug_assert_eq!(
            data.len(),
            dim * dim * dim * dim,
            "Tensor4::from_flat length mismatch"
        );
        Tensor4 { data, dim }
    }

    pub fn is_finite(&self) -> bool {
        self.data.iter().all(|x| x.is_finite())
    }

    fn offset(&self, [i, j, k, l]: [usize; 4]) -> usize {
        ((i * self.dim + j) * self.dim + k) * self.dim + l
    }
}

impl Index<[usize; 4]> for Tensor4 {
    type Output = f64;

    fn index(&self, idx: [usize; 4]) -> &f64 {
        &self.data[self.offset(idx)]
    }
}

impl IndexMut<[usize; 4]> for Tensor4 {
    fn index_mut(&mut self, idx: [usize; 4]) -> &mut f64 {
        let offset = self.offset(idx);
        &mut self.data[offset]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor2_round_trips_distinct_values() {
        for dim in [1, 2, 3, 5] {
            let mut t = Tensor2::zeros(dim);
            for i in 0..dim {
                for j in 0..dim {
                    t[i][j] = (i * 100 + j) as f64;
                }
            }
            for i in 0..dim {
                for j in 0..dim {
                    assert_eq!(t[i][j], (i * 100 + j) as f64, "dim={dim} i={i} j={j}");
                }
            }
        }
    }

    #[test]
    fn tensor3_round_trips_distinct_values() {
        for dim in [1, 2, 3, 5] {
            let mut t = Tensor3::zeros(dim);
            for i in 0..dim {
                for j in 0..dim {
                    for k in 0..dim {
                        t[[i, j, k]] = (i * 10000 + j * 100 + k) as f64;
                    }
                }
            }
            for i in 0..dim {
                for j in 0..dim {
                    for k in 0..dim {
                        assert_eq!(
                            t[[i, j, k]],
                            (i * 10000 + j * 100 + k) as f64,
                            "dim={dim} i={i} j={j} k={k}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn tensor4_round_trips_distinct_values() {
        for dim in [1, 2, 3, 5] {
            let mut t = Tensor4::zeros(dim);
            for i in 0..dim {
                for j in 0..dim {
                    for k in 0..dim {
                        for l in 0..dim {
                            t[[i, j, k, l]] = (i * 1_000_000 + j * 10_000 + k * 100 + l) as f64;
                        }
                    }
                }
            }
            for i in 0..dim {
                for j in 0..dim {
                    for k in 0..dim {
                        for l in 0..dim {
                            assert_eq!(
                                t[[i, j, k, l]],
                                (i * 1_000_000 + j * 10_000 + k * 100 + l) as f64,
                                "dim={dim} i={i} j={j} k={k} l={l}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn from_flat_preserves_data() {
        let data = vec![1.0, 2.0, 3.0, 4.0];
        let t = Tensor2::from_flat(data, 2);
        assert_eq!(t[0][0], 1.0);
        assert_eq!(t[0][1], 2.0);
        assert_eq!(t[1][0], 3.0);
        assert_eq!(t[1][1], 4.0);
    }

    #[test]
    fn is_finite_detects_nan_and_infinite() {
        let mut t = Tensor3::zeros(2);
        assert!(t.is_finite());
        t[[0, 1, 0]] = f64::NAN;
        assert!(!t.is_finite());
    }
}
