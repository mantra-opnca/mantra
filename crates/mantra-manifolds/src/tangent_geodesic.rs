//! The geodesic equation of a metric given by a field of tangent rows, `G(x) = T(x)' T(x)`
//! (issue #446). It is the Levi-Civita geodesic for any such field, not only for one whose rows
//! are the Jacobian of an embedding: a Gaussian law with a parameter-dependent covariance has
//! whitened tangents that are no map's Jacobian, and the embedded form `T a = -D_v T v` of
//! [`crate::integrate_second_order_path`]'s first user would leave out their curl.
//!
//! The lowered equation is `G a = -f` with
//!
//! ```text
//! f_l = [D_v (G v)]_l - 1/2 d_l |T v|^2
//! ```
//!
//! (`D_v` at fixed `v`), the Christoffel symbols of the first kind contracted twice with `v`. Both
//! terms are differenced from `T' (T v)` and `|T v|^2`, so the metric is never formed. The stencil
//! is central at a declared step and at half of it, extrapolated; the difference between the
//! extrapolated value and the half-step one is returned as the error estimate, and the caller
//! holds it to a tolerance. The coordinates must be in chart units: one step serves them all.

use mantra_types::{MantraError, Result};

/// The rows `T(x)`, each over the coordinates.
pub type TangentRows = Vec<Vec<f64>>;

/// The lowered geodesic forcing at one point and velocity.
#[derive(Debug, Clone, PartialEq)]
pub struct GeodesicForcing {
    /// `f` of the module doc: `T' T a = -f`.
    pub values: Vec<f64>,
    /// Per component, the extrapolated value less the half-step one.
    pub error: Vec<f64>,
}

/// The forcing at `x` along `v` with central steps `step` and `step / 2`. `tangents` evaluates the
/// rows at each of a list of points, in order, however it likes to run them; every point of the
/// stencil must evaluate, or the first failure is the error.
pub fn geodesic_forcing<F>(x: &[f64], v: &[f64], step: f64, tangents: F) -> Result<GeodesicForcing>
where
    F: FnOnce(&[Vec<f64>]) -> Vec<Result<TangentRows>>,
{
    let p = x.len();
    let speed = v.iter().map(|value| value * value).sum::<f64>().sqrt();
    if p == 0 || v.len() != p || !(step.is_finite() && step > 0.0) {
        return Err(MantraError::Validation(
            "a geodesic forcing needs a point, a velocity of its length and a positive step".into(),
        ));
    }
    if !(speed.is_finite() && speed > 0.0) {
        return Err(MantraError::Numerical(
            "a geodesic forcing needs a finite nonzero velocity".into(),
        ));
    }
    // Direction 0 is `v` at unit length; direction `l + 1` is coordinate `l`.
    let mut points = Vec::with_capacity(4 * (p + 1));
    for h in [step, 0.5 * step] {
        for direction in 0..=p {
            for sign in [1.0, -1.0] {
                points.push(
                    (0..p)
                        .map(|j| {
                            let unit = if direction == 0 {
                                v[j] / speed
                            } else if direction == j + 1 {
                                1.0
                            } else {
                                0.0
                            };
                            x[j] + sign * h * unit
                        })
                        .collect::<Vec<f64>>(),
                );
            }
        }
    }
    let mut rows = tangents(&points).into_iter();
    // `T' (T v)` and `|T v|^2` at the next stencil point.
    let mut next = || -> Result<(Vec<f64>, f64)> {
        let rows = rows.next().ok_or_else(|| {
            MantraError::Numerical("the tangent field left a stencil point out".into())
        })??;
        let mut lowered = vec![0.0; p];
        let mut squared = 0.0;
        for row in &rows {
            if row.len() != p {
                return Err(MantraError::Validation(format!(
                    "a tangent row has {} entries for {p} coordinates",
                    row.len()
                )));
            }
            let along: f64 = row.iter().zip(v).map(|(t, w)| t * w).sum();
            squared += along * along;
            for (total, t) in lowered.iter_mut().zip(row) {
                *total += t * along;
            }
        }
        Ok((lowered, squared))
    };
    let mut differenced = Vec::with_capacity(2);
    for h in [step, 0.5 * step] {
        let (plus, _) = next()?;
        let (minus, _) = next()?;
        let mut f: Vec<f64> = plus
            .iter()
            .zip(&minus)
            .map(|(a, b)| speed * (a - b) / (2.0 * h))
            .collect();
        for value in &mut f {
            let (_, plus) = next()?;
            let (_, minus) = next()?;
            *value -= 0.5 * (plus - minus) / (2.0 * h);
        }
        differenced.push(f);
    }
    let values: Vec<f64> = differenced[1]
        .iter()
        .zip(&differenced[0])
        .map(|(half, whole)| (4.0 * half - whole) / 3.0)
        .collect();
    if values.iter().any(|value| !value.is_finite()) {
        return Err(MantraError::Numerical(
            "the geodesic forcing is not finite".into(),
        ));
    }
    let error = values
        .iter()
        .zip(&differenced[1])
        .map(|(value, half)| value - half)
        .collect();
    Ok(GeodesicForcing { values, error })
}
