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
use mantra_model::{DualNumber, ExecutableModelPlan, ForwardValue, GradingPolicy, HigherOrderDual};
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
    // Each ordinal covariate's thresholds (issue #302): the first, then the log gaps.
    let mut offset = free_means.len() + free_shifts.len();
    let mut thresholds: Vec<Option<Vec<T>>> = vec![None; k];
    for (row, covariate) in block.covariates.iter().enumerate() {
        if let Some(ordinal) = &covariate.ordinal {
            thresholds[row] = Some(ordinal.values.iter().map(|&v| constant(v)).collect());
        }
    }
    for row in block.free_thresholds() {
        let values = thresholds[row].as_mut().expect("an ordinal row");
        values[0] = coordinates[offset].clone();
        for t in 1..values.len() {
            values[t] = values[t - 1].add(&coordinates[offset + t].exp());
        }
        offset += values.len();
    }
    let mut rows: Vec<Vec<T>> = block
        .rows
        .iter()
        .map(|row| row.iter().map(|&value| constant(value)).collect())
        .collect();
    for (&(i, j), value) in block.factor_entries.iter().zip(&coordinates[offset..]) {
        rows[i - q][j] = if i == j { value.exp() } else { value.clone() };
    }
    let observed = &binding.observed;
    let p = observed.len();
    let mut total = constant(
        0.5 * p as f64 * mantra_types::math::ln(2.0 * std::f64::consts::PI) - binding.log_jacobian,
    );
    if p == 0 {
        if !binding.ordinal.is_empty() {
            let ordinal = ordinal_log_probability(
                binding,
                &means,
                &rows,
                &thresholds,
                &[],
                &[],
                w,
                q,
                constant,
            )?;
            total = total.subtract(&ordinal);
        }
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
    if !binding.ordinal.is_empty() {
        let ordinal = ordinal_log_probability(
            binding,
            &means,
            &rows,
            &thresholds,
            &transposed,
            &e,
            w,
            q,
            constant,
        )?;
        total = total.subtract(&ordinal);
    }
    Ok(total)
}

/// `ln P` of a subject's observed ordinal covariates' rectangle (issue #302) on the closure's
/// derivative type: their latent coordinates `R` given `w` and the observed continuous
/// coordinates `O` are Gaussian with mean `mu_R + Lze_R w + G'e` and covariance `S_RR - G'G`,
/// `S = Lzz Lzz'`, `G = T^-1 S_OR` and `e = T^-1 (z_O - mu_O - Lze_O w)`, `T` the continuous
/// term's own factor (`transposed` holds `T'`).
#[allow(clippy::too_many_arguments)]
fn ordinal_log_probability<T: DualNumber>(
    binding: &SubjectFremBinding,
    means: &[T],
    rows: &[Vec<T>],
    thresholds: &[Option<Vec<T>>],
    transposed: &[Vec<T>],
    e: &[T],
    w: &[T],
    q: usize,
    constant: &dyn Fn(f64) -> T,
) -> Result<T> {
    let observed = &binding.observed;
    let p = observed.len();
    let k = rows.len();
    let s = |a: usize, b: usize| -> T {
        let mut value = constant(0.0);
        for c in 0..k {
            if is_constant_zero(&rows[a][q + c]) || is_constant_zero(&rows[b][q + c]) {
                continue;
            }
            value = value.add(&rows[a][q + c].multiply(&rows[b][q + c]));
        }
        value
    };
    let latent: Vec<usize> = binding.ordinal.iter().map(|&(row, _)| row).collect();
    // `G[:, r]` by a forward solve with `T`, `T[i][j] = transposed[j][i]`.
    let g: Vec<Vec<T>> = latent
        .iter()
        .map(|&r| {
            let mut column: Vec<T> = Vec::with_capacity(p);
            for i in 0..p {
                let mut value = s(observed[i], r);
                for (j, g_j) in column.iter().enumerate() {
                    value = value.subtract(&transposed[j][i].multiply(g_j));
                }
                column.push(value.divide(&transposed[i][i]));
            }
            column
        })
        .collect();
    let dot = |x: &[T], y: &[T]| -> T {
        let mut value = constant(0.0);
        for (a, b) in x.iter().zip(y) {
            value = value.add(&a.multiply(b));
        }
        value
    };
    let covariance = |a: usize, b: usize| s(latent[a], latent[b]).subtract(&dot(&g[a], &g[b]));
    let intervals: Vec<mantra_model::frem_ordinal::LatentInterval<T>> = binding
        .ordinal
        .iter()
        .enumerate()
        .map(|(position, &(row, level))| {
            let mut mean = means[row].add(&dot(&g[position], e));
            for (j, w_j) in w.iter().enumerate() {
                if !is_constant_zero(&rows[row][j]) {
                    mean = mean.add(&rows[row][j].multiply(w_j));
                }
            }
            let values = thresholds[row].as_ref().expect("an ordinal row");
            Ok(mantra_model::frem_ordinal::LatentInterval {
                mean,
                sd: covariance(position, position).sqrt()?,
                lower: level.checked_sub(1).map(|t| values[t].clone()),
                upper: values.get(level).cloned(),
            })
        })
        .collect::<Result<_>>()?;
    let rho = (intervals.len() == 2)
        .then(|| covariance(0, 1).divide(&intervals[0].sd.multiply(&intervals[1].sd)));
    mantra_model::frem_ordinal::rectangle_log_probability(&intervals, rho.as_ref())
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

/// The covariate term of a subject bound on `model` and its gradient, over the FREM block's chart
/// coordinates and then `w`; `None` on a plan with no FREM block. With `derivatives` off the
/// gradient is empty and the value the same number.
fn first_order(
    model: &ExecutableModelPlan,
    w: &[f64],
    derivatives: bool,
) -> Result<Option<ForwardValue>> {
    let Some(block) = model.frem() else {
        return Ok(None);
    };
    let binding = model.frem_binding().ok_or_else(|| {
        MantraError::Validation(
            "a FREM subject's term was taken without its covariates bound (issue #212)".into(),
        )
    })?;
    let m_f = block.coordinate_dimension();
    let n = if derivatives { m_f + w.len() } else { 0 };
    let seeded = |value: f64, at: usize| {
        let mut derivatives = vec![0.0; n];
        if let Some(own) = derivatives.get_mut(at) {
            *own = 1.0;
        }
        ForwardValue { value, derivatives }
    };
    let coordinates: Vec<ForwardValue> = block
        .coordinates()
        .into_iter()
        .enumerate()
        .map(|(i, value)| seeded(value, i))
        .collect();
    let latent: Vec<ForwardValue> = w
        .iter()
        .enumerate()
        .map(|(j, &value)| seeded(value, m_f + j))
        .collect();
    let class = model.frem_bound_class()?;
    let constant = |value: f64| ForwardValue::constant(value, n);
    covariate_term(block, binding, class, &coordinates, &latent, &constant).map(Some)
}

/// The covariate term's value on a plan bound to the subject; zero on a plan with no FREM block.
pub(crate) fn covariate_value(model: &ExecutableModelPlan, w: &[f64]) -> Result<f64> {
    Ok(first_order(model, w, false)?.map_or(0.0, |term| term.value))
}

/// Adds the covariate term and its gradient to `joint`, the records' (issue #494): the FREM block's
/// coordinates, which the records do not read, end the population gradient. Nothing on a plan with
/// no FREM block.
pub(crate) fn add_covariate_gradient(
    model: &ExecutableModelPlan,
    w: &[f64],
    joint: &mut crate::SubjectJointGradient,
) -> Result<()> {
    let Some(term) = first_order(model, w, true)? else {
        return Ok(());
    };
    let (by_coordinate, by_latent) = term.derivatives.split_at(term.derivatives.len() - w.len());
    joint.conditional_nll += term.value;
    joint.theta_gradient.extend(by_coordinate);
    for (sum, g) in joint.latent_gradient.iter_mut().zip(by_latent) {
        *sum += g;
    }
    Ok(())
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
