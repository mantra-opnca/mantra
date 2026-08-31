//! Minimal product-manifold charts used by the first fitting slice.

use mantra_model::cholesky;
use mantra_types::{MantraError, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpdPoint {
    pub matrix: Vec<Vec<f64>>,
}

impl SpdPoint {
    pub fn new(matrix: Vec<Vec<f64>>) -> Result<Self> {
        cholesky(&matrix)?;
        Ok(Self { matrix })
    }

    /// Log-Cholesky coordinates: diagonal entries are logged; strict lower entries are direct.
    pub fn coordinates(&self) -> Result<Vec<f64>> {
        let lower = cholesky(&self.matrix)?;
        let mut coordinates = Vec::new();
        for (i, row) in lower.iter().enumerate() {
            for (j, value) in row.iter().enumerate().take(i + 1) {
                coordinates.push(if i == j { value.ln() } else { *value });
            }
        }
        Ok(coordinates)
    }

    pub fn from_coordinates(dimension: usize, coordinates: &[f64]) -> Result<Self> {
        if coordinates.len() != dimension * (dimension + 1) / 2 {
            return Err(MantraError::Validation(
                "SPD coordinate dimension mismatch".into(),
            ));
        }
        let mut lower = vec![vec![0.0; dimension]; dimension];
        let mut cursor = 0;
        for (i, row) in lower.iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate().take(i + 1) {
                *value = if i == j {
                    coordinates[cursor].exp()
                } else {
                    coordinates[cursor]
                };
                cursor += 1;
            }
        }
        let mut matrix = vec![vec![0.0; dimension]; dimension];
        for i in 0..dimension {
            for j in 0..dimension {
                matrix[i][j] = (0..dimension).map(|k| lower[i][k] * lower[j][k]).sum();
            }
        }
        Self::new(matrix)
    }

    pub fn retract_coordinates(&self, tangent: &[f64], step: f64) -> Result<Self> {
        let current = self.coordinates()?;
        if current.len() != tangent.len() || !step.is_finite() {
            return Err(MantraError::Validation("invalid SPD tangent step".into()));
        }
        let updated: Vec<f64> = current
            .iter()
            .zip(tangent)
            .map(|(x, v)| x + step * v)
            .collect();
        Self::from_coordinates(self.matrix.len(), &updated)
    }
}

pub fn log_retract(point: &[f64], tangent: &[f64], step: f64) -> Result<Vec<f64>> {
    if point.len() != tangent.len() || point.iter().any(|x| !x.is_finite() || *x <= 0.0) {
        return Err(MantraError::Validation(
            "invalid positive-manifold point or tangent".into(),
        ));
    }
    Ok(point
        .iter()
        .zip(tangent)
        .map(|(x, v)| x.ln().mul_add(1.0, step * v).exp())
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn spd_coordinate_round_trip_and_retraction_remain_positive() {
        let point = SpdPoint::new(vec![vec![0.2, 0.05], vec![0.05, 0.3]]).unwrap();
        let coordinates = point.coordinates().unwrap();
        let rebuilt = SpdPoint::from_coordinates(2, &coordinates).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                assert!((point.matrix[i][j] - rebuilt.matrix[i][j]).abs() < 1e-12);
            }
        }
        assert!(point.retract_coordinates(&[0.1, -0.2, 0.1], 10.0).is_ok());
    }
}
