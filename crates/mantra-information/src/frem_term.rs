//! A FREM subject's covariate term in the single-level Laplace closures (issue #212).
//!
//! With the joint factor's covariate rows `[Lze Lzz]`, a subject's observed covariate
//! coordinates are `z_O | w ~ N(mu_O + Lze_O w, (Lzz Lzz')_OO)` in the latent coordinates `w`
//! of the moving basis (`eta = Lee w`, `moving_basis`): the term
//!
//! ```text
//! g = 0.5 |T^-1 (z_O - mu_O - Lze_O w)|^2 + sum_k ln |T_kk| + |O|/2 ln 2 pi - log_jacobian,
//! T T' = (Lzz Lzz')_OO,
//! ```
//!
//! depends on the FREM block's chart coordinates and on `w`, and on nothing the observation term
//! depends on: not on the response block `Lee`, whose chart moves `B` alone. So it is added to the
//! composed derivative over `[fixed; residual; c; f; w]` (the moving basis carries the FREM
//! coordinates `f` as chart coordinates with no cell of `B`), at the point the prior is.
//!
//! It is evaluated here on the closure's own derivative type, through every order the closure
//! reads: a value `T` by a Givens QR of `Lzz[O, :]'` (no rotation at all where every covariate is
//! observed, `T` then being `Lzz`), never a factor of the product. The engine's value and search
//! (`mantra_engine`'s `EtaSearchBasis`) use the same term by a Householder QR in `f64`: a
//! different algorithm for the same number, which the tests compare.

use mantra_model::frem::{CompiledFremBlock, SubjectFremBinding};
use mantra_model::{DualNumber, ExecutableModelPlan, GradingPolicy, HigherOrderDual};
use mantra_types::{MantraError, Result};

/// `g` on any derivative type, from the FREM block's chart coordinates `coordinates` (its own
/// order: the free means, the free coordinate shifts of categorical levels, then the factor
/// entries, a diagonal as its logarithm) and the latent coordinates `w`. `class` is the cell of a
/// categorical section the subject is bound to (issue #302), whose shifts move the means.
/// `constant` makes a constant of the type.
#[allow(clippy::needless_range_loop)] // a rotation reads two rows at the same column
pub(crate) fn covariate_term<T: DualNumber>(
    block: &CompiledFremBlock,
    binding: &SubjectFremBinding,
    class: Option<usize>,
    coordinates: &[T],
    w: &[T],
    constant: &dyn Fn(f64) -> T,
) -> Result<T> {
    let q = block.response_dimension;
    let k = block.dimension();
    if coordinates.len() != block.coordinate_dimension() || w.len() != q {
        return Err(MantraError::Validation(
            "FREM covariate term: coordinate or latent dimension mismatch".into(),
        ));
    }
    let free_means = block.free_means();
    let mut means: Vec<T> = block.means.iter().map(|&mu| constant(mu)).collect();
    for (&index, value) in free_means.iter().zip(coordinates) {
        means[index] = value.clone();
    }
    let free_shifts = block.free_shifts();
    if let (Some(categories), Some(class)) = (&block.categories, class) {
        for (index, shift) in categories.shifts.iter().enumerate() {
            let mantra_model::frem_categorical::ShiftTarget::Coordinate(row) = shift.target else {
                continue;
            };
            if !categories.matches(&shift.term, class) {
                continue;
            }
            let value = match free_shifts.iter().position(|&free| free == index) {
                Some(position) => coordinates[free_means.len() + position].clone(),
                None => constant(shift.value),
            };
            means[row] = means[row].add(&value);
        }
    }
    let mut rows: Vec<Vec<T>> = block
        .rows
        .iter()
        .map(|row| row.iter().map(|&value| constant(value)).collect())
        .collect();
    for (&(i, j), value) in block
        .factor_entries
        .iter()
        .zip(&coordinates[free_means.len() + free_shifts.len()..])
    {
        rows[i - q][j] = if i == j { value.exp() } else { value.clone() };
    }
    let observed = &binding.observed;
    let p = observed.len();
    let mut total = constant(
        0.5 * p as f64 * mantra_types::math::ln(2.0 * std::f64::consts::PI) - binding.log_jacobian,
    );
    if p == 0 {
        return Ok(total);
    }
    // r = z_O - mu_O - Lze_O w.
    let residual: Vec<T> = observed
        .iter()
        .zip(&binding.coordinates)
        .map(|(&row, &z)| {
            let mut value = constant(z).subtract(&means[row]);
            for (j, w_j) in w.iter().enumerate() {
                if is_constant_zero(&rows[row][j]) {
                    continue;
                }
                value = value.subtract(&rows[row][j].multiply(w_j));
            }
            value
        })
        .collect();
    // `A' = Lzz[O, :]'`, `k x p`; Givens rotations take it to `[R; 0]`, and `T = R'`.
    let mut transposed: Vec<Vec<T>> = (0..k)
        .map(|a| {
            observed
                .iter()
                .map(|&row| rows[row][q + a].clone())
                .collect()
        })
        .collect();
    for column in 0..p {
        for below in column + 1..k {
            if is_constant_zero(&transposed[below][column]) {
                continue;
            }
            let a = transposed[column][column].clone();
            let b = transposed[below][column].clone();
            let radius = a.multiply(&a).add(&b.multiply(&b)).sqrt()?;
            let (cos, sin) = (a.divide(&radius), b.divide(&radius));
            for j in column..p {
                let top = transposed[column][j].clone();
                let bottom = transposed[below][j].clone();
                transposed[column][j] = cos.multiply(&top).add(&sin.multiply(&bottom));
                transposed[below][j] = cos.multiply(&bottom).subtract(&sin.multiply(&top));
            }
        }
    }
    // `T = R'`: `T[i][j] = R[j][i]`, lower triangular. Solve `T e = r` forward.
    let mut e: Vec<T> = Vec::with_capacity(p);
    for i in 0..p {
        let mut value = residual[i].clone();
        for (j, e_j) in e.iter().enumerate() {
            if is_constant_zero(&transposed[j][i]) {
                continue;
            }
            value = value.subtract(&transposed[j][i].multiply(e_j));
        }
        let diagonal = &transposed[i][i];
        e.push(value.divide(diagonal));
        total = total.add(&diagonal.multiply(diagonal).log()?.scale(0.5));
    }
    for e_i in &e {
        total = total.add(&e_i.multiply(e_i).scale(0.5));
    }
    Ok(total)
}

fn is_constant_zero<T: DualNumber>(value: &T) -> bool {
    value.value() == 0.0 && !value.has_derivatives()
}

/// The covariate term of a subject bound on `model` (a FREM plan), as a derivative over the
/// composed layout `[fixed; residual (theta_count); c (omega_coordinates); f; w; direction?]` of
/// `dimension` coordinates, graded as `like` is, at the latent point `w`. `tangent`, for a
/// Hessian-vector product, is the FREM part of the chart tangent the direction column carries.
#[allow(clippy::too_many_arguments)]
pub(crate) fn covariate_term_in_layout(
    model: &ExecutableModelPlan,
    like: &HigherOrderDual,
    theta_count: usize,
    omega_coordinates: usize,
    w: &[f64],
    policy: GradingPolicy,
    tangent: Option<&[f64]>,
) -> Result<HigherOrderDual> {
    let block = model
        .frem()
        .ok_or_else(|| MantraError::Validation("not a FREM plan".into()))?;
    let binding = model.frem_binding().ok_or_else(|| {
        MantraError::Validation(
            "a FREM closure was taken without the subject's covariates bound (issue #212)".into(),
        )
    })?;
    let m_f = block.coordinate_dimension();
    let q = w.len();
    let dimension = like.d1.len();
    let direction = (dimension == theta_count + omega_coordinates + m_f + q + 1).then_some(m_f + q);
    let local = m_f + q + usize::from(direction.is_some());
    let order = like.max_order;
    let point = block.coordinates();
    let coordinates: Vec<HigherOrderDual> = (0..m_f)
        .map(|i| {
            HigherOrderDual::seeded_coordinate_through_order(
                point[i],
                local,
                order,
                m_f,
                policy,
                i,
                [1.0, 0.0, 0.0, 0.0],
                direction.zip(tangent.map(|t| t[i])),
            )
        })
        .collect();
    let latent: Vec<HigherOrderDual> = (0..q)
        .map(|j| {
            HigherOrderDual::seeded_coordinate_through_order(
                w[j],
                local,
                order,
                m_f,
                policy,
                m_f + j,
                [1.0, 0.0, 0.0, 0.0],
                None,
            )
        })
        .collect();
    let constant = |value: f64| {
        HigherOrderDual::constant_through_order_graded(value, local, order, m_f, policy)
    };
    let class = model.frem_bound_class()?;
    let term = covariate_term(block, binding, class, &coordinates, &latent, &constant)?;
    let offset = theta_count + omega_coordinates;
    let mut slots: Vec<usize> = (0..m_f).map(|i| offset + i).collect();
    slots.extend((0..q).map(|j| offset + m_f + j));
    if direction.is_some() {
        slots.push(dimension - 1);
    }
    Ok(term.embed_graded(&slots, dimension, like.d3.grading(), like.d4.grading()))
}

/// `composed` with a FREM subject's covariate term added, on a plan bound to the subject; the
/// jet as it is on any other plan. See [`covariate_term_in_layout`].
pub(crate) fn with_covariate_term(
    model: &ExecutableModelPlan,
    composed: HigherOrderDual,
    theta_count: usize,
    chart_coordinates: usize,
    w: &[f64],
    policy: GradingPolicy,
    tangent: Option<&[f64]>,
) -> Result<HigherOrderDual> {
    let Some(block) = model.frem() else {
        return Ok(composed);
    };
    let m_f = block.coordinate_dimension();
    let omega_coordinates = chart_coordinates - m_f;
    let term = covariate_term_in_layout(
        model,
        &composed,
        theta_count,
        omega_coordinates,
        w,
        policy,
        tangent.map(|t| &t[omega_coordinates..]),
    )?;
    Ok(composed.add_owned(&term))
}
