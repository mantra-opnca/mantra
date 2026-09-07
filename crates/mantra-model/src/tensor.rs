//! Single-allocation tensor storage for [`crate::HigherOrderDual`]'s order-2/3/4 derivative
//! tensors. Order two remains dense (preserving row-slice indexing); orders three and four store
//! only canonical non-decreasing multi-indices because exact mixed derivatives are symmetric.
//! This replaces nested `Vec<Vec<...>>` (which allocates once per row at every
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

    pub fn as_flat_slice(&self) -> &[f64] {
        &self.data
    }

    pub fn as_flat_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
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
            data: vec![0.0; symmetric_len(dim, 3)],
            dim,
        }
    }

    /// Constructs from the legacy dense row-major representation, retaining one canonical value
    /// for every permutation-equivalence class.
    pub fn from_flat(data: Vec<f64>, dim: usize) -> Self {
        assert_eq!(
            data.len(),
            dim * dim * dim,
            "Tensor3::from_flat length mismatch"
        );
        let mut packed = Self::zeros(dim);
        for i in 0..dim {
            for j in i..dim {
                for k in j..dim {
                    packed[[i, j, k]] = data[(i * dim + j) * dim + k];
                }
            }
        }
        packed
    }

    pub fn from_packed(data: Vec<f64>, dim: usize) -> Self {
        assert_eq!(
            data.len(),
            symmetric_len(dim, 3),
            "Tensor3::from_packed length mismatch"
        );
        Tensor3 { data, dim }
    }

    pub fn packed_len(&self) -> usize {
        self.data.len()
    }

    pub fn as_packed_slice(&self) -> &[f64] {
        &self.data
    }

    pub fn as_packed_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    pub fn is_finite(&self) -> bool {
        self.data.iter().all(|x| x.is_finite())
    }

    fn offset(&self, mut idx: [usize; 3]) -> usize {
        assert!(
            idx.iter().all(|&i| i < self.dim),
            "Tensor3 index out of bounds"
        );
        idx.sort_unstable();
        // Combinations-with-repetition become ordinary combinations after adding the position;
        // the combinatorial number system then gives a compact colexicographic rank.
        binomial(idx[0], 1) + binomial(idx[1] + 1, 2) + binomial(idx[2] + 2, 3)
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
            data: vec![0.0; symmetric_len(dim, 4)],
            dim,
        }
    }

    /// Constructs from the legacy dense row-major representation, retaining one canonical value
    /// for every permutation-equivalence class.
    pub fn from_flat(data: Vec<f64>, dim: usize) -> Self {
        assert_eq!(
            data.len(),
            dim * dim * dim * dim,
            "Tensor4::from_flat length mismatch"
        );
        let mut packed = Self::zeros(dim);
        for i in 0..dim {
            for j in i..dim {
                for k in j..dim {
                    for l in k..dim {
                        packed[[i, j, k, l]] = data[((i * dim + j) * dim + k) * dim + l];
                    }
                }
            }
        }
        packed
    }

    pub fn from_packed(data: Vec<f64>, dim: usize) -> Self {
        assert_eq!(
            data.len(),
            symmetric_len(dim, 4),
            "Tensor4::from_packed length mismatch"
        );
        Tensor4 { data, dim }
    }

    pub fn packed_len(&self) -> usize {
        self.data.len()
    }

    pub fn as_packed_slice(&self) -> &[f64] {
        &self.data
    }

    pub fn as_packed_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    pub fn is_finite(&self) -> bool {
        self.data.iter().all(|x| x.is_finite())
    }

    fn offset(&self, mut idx: [usize; 4]) -> usize {
        assert!(
            idx.iter().all(|&i| i < self.dim),
            "Tensor4 index out of bounds"
        );
        idx.sort_unstable();
        binomial(idx[0], 1)
            + binomial(idx[1] + 1, 2)
            + binomial(idx[2] + 2, 3)
            + binomial(idx[3] + 3, 4)
    }
}

fn symmetric_len(dim: usize, order: usize) -> usize {
    if dim == 0 {
        0
    } else {
        binomial(dim + order - 1, order)
    }
}

fn binomial(n: usize, k: usize) -> usize {
    if k > n {
        return 0;
    }
    match k.min(n - k) {
        0 => 1,
        1 => n,
        2 => {
            n.checked_mul(n - 1)
                .expect("symmetric tensor dimension overflow")
                / 2
        }
        3 => {
            n.checked_mul(n - 1)
                .and_then(|v| v.checked_mul(n - 2))
                .expect("symmetric tensor dimension overflow")
                / 6
        }
        4 => {
            n.checked_mul(n - 1)
                .and_then(|v| v.checked_mul(n - 2))
                .and_then(|v| v.checked_mul(n - 3))
                .expect("symmetric tensor dimension overflow")
                / 24
        }
        k => (0..k).fold(1usize, |value, i| {
            value
                .checked_mul(n - i)
                .expect("symmetric tensor dimension overflow")
                / (i + 1)
        }),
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
                        let mut idx = [i, j, k];
                        idx.sort_unstable();
                        t[[i, j, k]] = (idx[0] * 10000 + idx[1] * 100 + idx[2]) as f64;
                    }
                }
            }
            for i in 0..dim {
                for j in 0..dim {
                    for k in 0..dim {
                        assert_eq!(
                            t[[i, j, k]],
                            {
                                let mut idx = [i, j, k];
                                idx.sort_unstable();
                                (idx[0] * 10000 + idx[1] * 100 + idx[2]) as f64
                            },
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
                            let mut idx = [i, j, k, l];
                            idx.sort_unstable();
                            t[[i, j, k, l]] =
                                (idx[0] * 1_000_000 + idx[1] * 10_000 + idx[2] * 100 + idx[3])
                                    as f64;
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
                                {
                                    let mut idx = [i, j, k, l];
                                    idx.sort_unstable();
                                    (idx[0] * 1_000_000 + idx[1] * 10_000 + idx[2] * 100 + idx[3])
                                        as f64
                                },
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
    fn symmetric_storage_has_binomial_size_and_aliases_permutations() {
        let mut t3 = Tensor3::zeros(13);
        let mut t4 = Tensor4::zeros(13);
        assert_eq!(t3.packed_len(), 455);
        assert_eq!(t4.packed_len(), 1820);
        t3[[1, 7, 3]] = 4.5;
        t4[[9, 2, 5, 2]] = 8.25;
        assert_eq!(t3[[7, 3, 1]], 4.5);
        assert_eq!(t4[[2, 9, 2, 5]], 8.25);
    }

    #[test]
    fn is_finite_detects_nan_and_infinite() {
        let mut t = Tensor3::zeros(2);
        assert!(t.is_finite());
        t[[0, 1, 0]] = f64::NAN;
        assert!(!t.is_finite());
    }
}
