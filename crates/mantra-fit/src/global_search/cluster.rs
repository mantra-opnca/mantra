//! The basin inventory (issue #306): the best candidates clustered by single linkage in chart
//! units, in rank order, so the same archive gives the same basins on every machine. Each
//! basin's best member is its representative.

use mantra_types::Result;

use super::candidate::{ranked, Candidate};
use super::report::{Basin, NamedCandidate, SearchSpread};
use super::request::InventorySpec;
use super::space::SearchSpace;

/// The candidates the inventory clusters: the best `value_quantile` of the finite candidates,
/// at least one, in rank order.
pub(crate) fn clustered(archive: &[Candidate], quantile: f64) -> Vec<&Candidate> {
    let finite: Vec<&Candidate> = ranked(archive)
        .into_iter()
        .map(|index| &archive[index])
        .filter(|c| c.value().is_some())
        .collect();
    let count = ((quantile * finite.len() as f64).ceil() as usize)
        .max(1)
        .min(finite.len());
    finite[..count].to_vec()
}

/// The basins of `archive`, best first.
pub(crate) fn inventory(
    space: &SearchSpace,
    archive: &[Candidate],
    spec: InventorySpec,
) -> Vec<Basin> {
    let members = clustered(archive, spec.value_quantile);
    // Union-find by rank order: a candidate joins every earlier one within the radius.
    let mut parent: Vec<usize> = (0..members.len()).collect();
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    for i in 0..members.len() {
        for j in 0..i {
            if space.distance(&members[i].point, &members[j].point) <= spec.cluster_radius {
                let (a, b) = (root(&mut parent, i), root(&mut parent, j));
                if a != b {
                    // The basin keeps the root of its best member.
                    let (low, high) = (a.min(b), a.max(b));
                    parent[high] = low;
                }
            }
        }
    }
    let mut basins: Vec<(usize, Vec<usize>)> = Vec::new();
    for i in 0..members.len() {
        let r = root(&mut parent, i);
        match basins.iter_mut().find(|(root, _)| *root == r) {
            Some((_, list)) => list.push(i),
            None => basins.push((r, vec![i])),
        }
    }
    basins
        .into_iter()
        .map(|(r, list)| {
            let representative = members[r];
            let radius = list
                .iter()
                .map(|&i| space.distance(&members[i].point, &representative.point))
                .fold(0.0, f64::max);
            let worst_value = list
                .iter()
                .filter_map(|&i| members[i].value())
                .fold(f64::NEG_INFINITY, f64::max);
            Basin {
                representative: NamedCandidate::of(representative)
                    .expect("clustered candidates are finite"),
                size: list.len(),
                radius,
                worst_value,
            }
        })
        .collect()
}

/// The sample covariance of `points`, in chart units, with its eigenpairs.
pub(crate) fn spread_of(
    space: &SearchSpace,
    points: &[Vec<f64>],
    label: &str,
) -> Result<Option<SearchSpread>> {
    let n = space.dimension();
    if points.len() < 2 {
        return Ok(None);
    }
    let scaled: Vec<Vec<f64>> = points
        .iter()
        .map(|p| p.iter().zip(&space.unit).map(|(x, u)| x / u).collect())
        .collect();
    let mean: Vec<f64> = (0..n)
        .map(|j| scaled.iter().map(|p| p[j]).sum::<f64>() / scaled.len() as f64)
        .collect();
    let covariance: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    scaled
                        .iter()
                        .map(|p| (p[i] - mean[i]) * (p[j] - mean[j]))
                        .sum::<f64>()
                        / (scaled.len() - 1) as f64
                })
                .collect()
        })
        .collect();
    covariance_spread(covariance, label)
}

/// A covariance in chart units with its eigenpairs.
pub(crate) fn covariance_spread(
    covariance: Vec<Vec<f64>>,
    label: &str,
) -> Result<Option<SearchSpread>> {
    if covariance.iter().flatten().any(|v| !v.is_finite()) {
        return Ok(None);
    }
    let system = mantra_manifolds::eigen::symmetric_eigen(&covariance)?;
    Ok(Some(SearchSpread {
        label: label.to_string(),
        covariance,
        eigenvalues: system.values,
        eigenvectors: system.vectors,
    }))
}
