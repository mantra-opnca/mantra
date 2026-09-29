//! Factorised searches over a banded decision (issue #66, stage 2): per-band selection and exact
//! dynamic programming over contiguous covariate bands. Both are valid only for an *additive
//! per-subject loss* — one objective, `target_loss`, over every subject — because they replace a
//! joint search by per-subject costs summed over a band. Anything else is rejected (or, for the
//! DP with `fallback_max_candidates`, searched by brute force through the full evaluator); an
//! invalid segment cost is never used.

use crate::bind::subject_covariate_values;
use crate::evaluate::{
    enumerate_assignments, error_of, select, CStat, Context, GroupOutput, Key, Slot,
};
use crate::report::*;
use crate::request::*;
use mantra_types::{MantraError, Result, SubjectId};
use std::collections::BTreeMap;

fn invalid(message: impl Into<String>) -> MantraError {
    MantraError::Validation(message.into())
}

struct Additive {
    decision: String,
    values: Vec<f64>,
    arity: usize,
    slot: Slot,
    error: ErrorKind,
    target: f64,
    reduction: ErrorReduction,
}

fn additive_term(reduction: ErrorReduction, e: f64) -> f64 {
    match reduction {
        ErrorReduction::Rmse | ErrorReduction::MeanSquaredError => e * e,
        ErrorReduction::MeanAbsoluteError => e.abs(),
    }
}

fn reduce_sum(reduction: ErrorReduction, sum: f64, n: usize) -> f64 {
    match reduction {
        ErrorReduction::Rmse => (sum / n as f64).sqrt(),
        _ => sum / n as f64,
    }
}

/// Why the request is not an additive per-subject loss, if it is not.
fn additive_spec(ctx: &Context) -> std::result::Result<Additive, String> {
    if ctx.binding.decisions.len() != 1 {
        return Err("exactly one banded decision is required".into());
    }
    let decision = &ctx.binding.decisions[0];
    if ctx.request.decisions[0].bands.is_none() {
        return Err("the decision has no `bands`".into());
    }
    // Report criteria are evaluated but never rank, penalise or exclude, so they do not couple bands.
    let ranked: Vec<_> = ctx
        .criteria
        .iter()
        .filter(|c| c.spec.role != Role::Report)
        .collect();
    if ranked.len() != 1 {
        return Err(
            "exactly one ranked criterion is required: a constraint or a second objective couples \
the bands, so per-band costs are not separable"
                .into(),
        );
    }
    let criterion = ranked[0];
    if criterion.spec.role != Role::Objective || criterion.scope.is_some() {
        return Err("the criterion must be an objective over every subject".into());
    }
    match &criterion.stat {
        CStat::TargetLoss {
            slot,
            error,
            target,
            reduction,
        } => {
            if criterion.spec.direction == Some(Direction::Maximize) {
                return Err("a target loss must be minimised".into());
            }
            Ok(Additive {
                decision: decision.id.clone(),
                values: decision.values.clone(),
                arity: decision.arity,
                slot: *slot,
                error: *error,
                target: *target,
                reduction: *reduction,
            })
        }
        _ => Err(
            "the statistic is not a per-realisation target loss (a summary, quantile or \
attainment fraction is not additive over subjects)"
                .into(),
        ),
    }
}

/// Per-subject additive accumulators for every domain value applied to *all* bands: `[value][subject]`.
struct CostMatrix {
    subjects: Vec<SubjectId>,
    /// `None`: some realisation of that subject was not evaluable at that value.
    sum: Vec<Vec<Option<f64>>>,
    count: Vec<usize>,
}

fn cost_matrix(ctx: &Context, spec: &Additive) -> Result<CostMatrix> {
    let subjects: Vec<SubjectId> = {
        let mut ids: Vec<SubjectId> = ctx
            .template
            .records
            .iter()
            .map(|r| r.subject.clone())
            .collect();
        ids.sort();
        ids.dedup();
        ids
    };
    let index: BTreeMap<&str, usize> = subjects
        .iter()
        .enumerate()
        .map(|(i, s)| (s.0.as_str(), i))
        .collect();
    let mut sum = Vec::new();
    let mut count = vec![0usize; subjects.len()];
    for (vi, value) in spec.values.iter().enumerate() {
        let assignment: Assignment = [(spec.decision.clone(), vec![*value; spec.arity])]
            .into_iter()
            .collect();
        let (population, _, _) = ctx.materialise(&assignment)?;
        let outputs: Vec<GroupOutput> =
            ctx.run_groups(&population, &ctx.regimens_for(&assignment)?)?;
        let mut row: Vec<Option<f64>> = vec![Some(0.0); subjects.len()];
        let mut counts = vec![0usize; subjects.len()];
        let mut keys: Vec<Key> = outputs[spec.slot.group].values.keys().cloned().collect();
        keys.extend(outputs[spec.slot.group].failed.iter().cloned());
        keys.sort();
        keys.dedup();
        for key in keys {
            let Some(&si) = index.get(key.0.as_str()) else {
                continue;
            };
            counts[si] += 1;
            let term = ctx
                .slot_value(&outputs, spec.slot, &key)
                .and_then(|m| error_of(spec.error, m, spec.target))
                .map(|e| additive_term(spec.reduction, e));
            row[si] = match (row[si], term) {
                (Some(acc), Some(t)) => Some(acc + t),
                _ => None,
            };
        }
        if vi == 0 {
            count = counts;
        } else if counts != count {
            return Err(MantraError::Numerical(
                "the number of realisations per subject changed with the decision value".into(),
            ));
        }
        sum.push(row);
    }
    Ok(CostMatrix {
        subjects,
        sum,
        count,
    })
}

pub(crate) fn separable_enumeration(
    ctx: &Context,
) -> Result<(Vec<CandidateResult>, Selection, Vec<GroupTable>)> {
    let spec = additive_spec(ctx).map_err(|reason| {
        MantraError::Unsupported(format!(
            "`separable` enumeration is invalid for this request: {reason}; use full \
`enumerate` instead"
        ))
    })?;
    let bands = ctx.request.decisions[0].bands.as_ref().unwrap();
    let assignment_of_subject = &ctx.binding.subject_bands[&spec.decision];
    let matrix = cost_matrix(ctx, &spec)?;

    let mut tables = Vec::new();
    let mut chosen = Vec::new();
    for band in 0..bands.band_count() {
        let members: Vec<usize> = matrix
            .subjects
            .iter()
            .enumerate()
            .filter(|(_, s)| assignment_of_subject[*s] == band)
            .map(|(i, _)| i)
            .collect();
        let n: usize = members.iter().map(|i| matrix.count[*i]).sum();
        let mut loss = Vec::new();
        for row in &matrix.sum {
            let mut total = Some(0.0);
            for i in &members {
                total = match (total, row[*i]) {
                    (Some(a), Some(b)) => Some(a + b),
                    _ => None,
                };
            }
            loss.push(if members.is_empty() {
                None
            } else {
                total.map(|t| reduce_sum(spec.reduction, t, n))
            });
        }
        let mut best: Option<usize> = None;
        for (vi, l) in loss.iter().enumerate() {
            if let Some(l) = l {
                if best.is_none_or(|b| *l < loss[b].unwrap()) {
                    best = Some(vi);
                }
            }
        }
        if best.is_none() && !members.is_empty() {
            return Err(MantraError::Numerical(format!(
                "band {band} has no value for which every realisation is evaluable"
            )));
        }
        chosen.push(best.map(|b| spec.values[b]).unwrap_or(spec.values[0]));
        tables.push(GroupTable {
            decision: spec.decision.clone(),
            band,
            subjects: members.len(),
            values: spec.values.clone(),
            loss,
            selected_value: best.map(|b| spec.values[b]),
        });
    }
    let assignment: Assignment = [(spec.decision.clone(), chosen)].into_iter().collect();
    let candidates = vec![ctx.evaluate_candidate(0, assignment)];
    let mut selection = select(ctx, &candidates);
    selection.rule = format!(
        "per-band argmin of the band's {:?} over the additive per-subject loss (first value on an \
exact tie); the assembled candidate is re-evaluated by the ordinary evaluator. A band with no \
subject takes the first domain value and is marked `selected_value: null` in its group table.",
        spec.reduction
    );
    Ok((candidates, selection, tables))
}

// ---------------------------------------------------------------------------------------------
// Ordered-band dynamic programming.
// ---------------------------------------------------------------------------------------------

/// One atom of the DP: subjects whose covariate lies between two consecutive candidate cutpoints.
pub(crate) struct Atom {
    /// Lower edge (the candidate cutpoint that starts it); `-inf` for the first atom.
    pub edge: f64,
    pub subjects: usize,
    pub realisations: usize,
    /// `[value]`, `None` when some realisation was not evaluable.
    pub sum: Vec<Option<f64>>,
}

pub(crate) struct DpSolution {
    pub bands: usize,
    /// Atom index at which each band starts.
    pub starts: Vec<usize>,
    /// Value index per band.
    pub value_index: Vec<usize>,
    pub total: f64,
}

/// Exact DP: minimise the sum over bands of `sum(atom sums)` choosing contiguous bands over the
/// atoms and a value per band, with a minimum subject count and optional non-decreasing values.
/// `value_order` lists value indices in ascending value order (for the monotone constraint).
#[allow(clippy::needless_range_loop)]
pub(crate) fn solve_band_dp(
    atoms: &[Atom],
    value_order: &[usize],
    max_bands: usize,
    min_group_size: usize,
    monotone: bool,
    allow_fewer: bool,
) -> Option<DpSolution> {
    let u = atoms.len();
    let d = value_order.len();
    let inf = f64::INFINITY;
    // prefix sums per (rank-ordered) value; infeasible counted separately.
    let mut prefix = vec![vec![0.0f64; u + 1]; d];
    let mut bad = vec![vec![0usize; u + 1]; d];
    let mut subj = vec![0usize; u + 1];
    for (a, atom) in atoms.iter().enumerate() {
        subj[a + 1] = subj[a] + atom.subjects;
        for (r, &vi) in value_order.iter().enumerate() {
            match atom.sum[vi] {
                Some(s) => {
                    prefix[r][a + 1] = prefix[r][a] + s;
                    bad[r][a + 1] = bad[r][a];
                }
                None => {
                    prefix[r][a + 1] = prefix[r][a];
                    bad[r][a + 1] = bad[r][a] + 1;
                }
            }
        }
    }
    let seg = |i: usize, j: usize, r: usize| -> f64 {
        if subj[j] - subj[i] < min_group_size || bad[r][j] != bad[r][i] {
            inf
        } else {
            prefix[r][j] - prefix[r][i]
        }
    };
    // f[k][j][r]: best cost of covering atoms 0..j with k bands, the last using value rank r.
    let kmax = max_bands.min(u);
    let mut f = vec![vec![vec![inf; d]; u + 1]; kmax + 1];
    let mut back: Vec<Vec<Vec<(usize, usize)>>> = vec![vec![vec![(0, 0); d]; u + 1]; kmax + 1];
    for j in 1..=u {
        for r in 0..d {
            f[1][j][r] = seg(0, j, r);
        }
    }
    for k in 2..=kmax {
        for i in (k - 1)..u {
            // best predecessor cost for a last value of rank r, over the previous band's rank.
            let mut prev_best = vec![(inf, 0usize); d];
            if monotone {
                let mut running = (inf, 0usize);
                for r in 0..d {
                    if f[k - 1][i][r] < running.0 {
                        running = (f[k - 1][i][r], r);
                    }
                    prev_best[r] = running;
                }
            } else {
                let mut best = (inf, 0usize);
                for r in 0..d {
                    if f[k - 1][i][r] < best.0 {
                        best = (f[k - 1][i][r], r);
                    }
                }
                prev_best.iter_mut().for_each(|p| *p = best);
            }
            for j in (i + 1)..=u {
                for r in 0..d {
                    let (pc, pr) = prev_best[r];
                    if !pc.is_finite() {
                        continue;
                    }
                    let cost = pc + seg(i, j, r);
                    if cost < f[k][j][r] {
                        f[k][j][r] = cost;
                        back[k][j][r] = (i, pr);
                    }
                }
            }
        }
    }
    let ks: Vec<usize> = if allow_fewer {
        (1..=kmax).collect()
    } else if kmax == max_bands {
        vec![kmax]
    } else {
        return None;
    };
    let mut best: Option<(f64, usize, usize)> = None;
    for k in ks {
        for r in 0..d {
            let c = f[k][u][r];
            if c.is_finite() && best.is_none_or(|b| c < b.0) {
                best = Some((c, k, r));
            }
        }
    }
    let (total, k, mut r) = best?;
    let mut starts = vec![0usize; k];
    let mut ranks = vec![0usize; k];
    let mut j = u;
    for kk in (1..=k).rev() {
        ranks[kk - 1] = r;
        let (i, pr) = back[kk][j][r];
        starts[kk - 1] = if kk == 1 { 0 } else { i };
        j = if kk == 1 { 0 } else { i };
        r = pr;
    }
    Some(DpSolution {
        bands: k,
        starts,
        value_index: ranks.iter().map(|rk| value_order[*rk]).collect(),
        total,
    })
}

fn candidate_edges(spec: &BandDpSpec, covariates: &BTreeMap<SubjectId, f64>) -> Vec<f64> {
    let mut edges: Vec<f64> = if spec.cutpoint_candidates.is_empty() {
        let mut all: Vec<f64> = covariates.values().cloned().collect();
        all.sort_by(f64::total_cmp);
        all.dedup();
        all.into_iter().skip(1).collect()
    } else {
        spec.cutpoint_candidates.clone()
    };
    edges.sort_by(f64::total_cmp);
    edges.dedup();
    edges
}

pub(crate) fn with_cutpoints(
    request: &DecisionRequest,
    decision: &str,
    cutpoints: Vec<f64>,
) -> DecisionRequest {
    let mut request = request.clone();
    for variable in &mut request.decisions {
        if variable.id == decision {
            if let Some(bands) = variable.bands.as_mut() {
                bands.cutpoints = cutpoints.clone();
            }
        }
    }
    request
}

pub(crate) fn ordered_band_dp(
    ctx: &Context,
    spec: &BandDpSpec,
) -> Result<(Vec<CandidateResult>, Selection, BandDpResult)> {
    let variable = ctx
        .request
        .decisions
        .iter()
        .find(|d| d.id == spec.decision)
        .ok_or_else(|| {
            invalid(format!(
                "`ordered_band_dp` names unknown decision `{}`",
                spec.decision
            ))
        })?;
    let bands = variable.bands.as_ref().ok_or_else(|| {
        invalid(format!(
            "decision `{}` has no `bands`, so it has no cutpoints to fit",
            spec.decision
        ))
    })?;
    if spec.min_group_size == 0 {
        return Err(invalid("`min_group_size` must be at least 1"));
    }
    let covariates = subject_covariate_values(ctx.template, &bands.covariate)?;
    let edges = candidate_edges(spec, &covariates);
    let max_bands = bands.band_count();

    match additive_spec(ctx) {
        Ok(additive) if additive.decision == spec.decision => {
            band_dp_additive(ctx, spec, &additive, &covariates, &edges, max_bands)
        }
        Ok(_) => Err(invalid(
            "`ordered_band_dp` decision does not match the request's decision",
        )),
        Err(reason) => match spec.fallback_max_candidates {
            Some(limit) => {
                brute_force_bands(ctx, spec, &covariates, &edges, max_bands, limit, &reason)
            }
            None => Err(MantraError::Unsupported(format!(
                "`ordered_band_dp` is invalid for this request: {reason}. Set \
`fallback_max_candidates` to search cutpoints by brute force with the full evaluator"
            ))),
        },
    }
}

fn band_dp_additive(
    ctx: &Context,
    spec: &BandDpSpec,
    additive: &Additive,
    covariates: &BTreeMap<SubjectId, f64>,
    edges: &[f64],
    max_bands: usize,
) -> Result<(Vec<CandidateResult>, Selection, BandDpResult)> {
    let matrix = cost_matrix(ctx, additive)?;
    // Atoms between consecutive candidate edges; empty atoms are dropped.
    let atom_of = |cov: f64| edges.iter().filter(|e| **e <= cov).count();
    let mut raw: Vec<Option<Atom>> = (0..=edges.len()).map(|_| None).collect();
    for (si, subject) in matrix.subjects.iter().enumerate() {
        let a = atom_of(covariates[subject]);
        let atom = raw[a].get_or_insert_with(|| Atom {
            edge: if a == 0 {
                f64::NEG_INFINITY
            } else {
                edges[a - 1]
            },
            subjects: 0,
            realisations: 0,
            sum: vec![Some(0.0); additive.values.len()],
        });
        atom.subjects += 1;
        atom.realisations += matrix.count[si];
        for (vi, row) in matrix.sum.iter().enumerate() {
            atom.sum[vi] = match (atom.sum[vi], row[si]) {
                (Some(a), Some(b)) => Some(a + b),
                _ => None,
            };
        }
    }
    let atoms: Vec<Atom> = raw.into_iter().flatten().collect();
    let mut value_order: Vec<usize> = (0..additive.values.len()).collect();
    value_order.sort_by(|a, b| additive.values[*a].total_cmp(&additive.values[*b]));
    let solution = solve_band_dp(
        &atoms,
        &value_order,
        max_bands,
        spec.min_group_size,
        spec.monotone_nondecreasing,
        spec.allow_fewer_bands,
    )
    .ok_or_else(|| {
        invalid(
            "no admissible banding: the minimum group size, band count and evaluability \
constraints cannot all hold",
        )
    })?;

    let cutpoints: Vec<f64> = solution
        .starts
        .iter()
        .skip(1)
        .map(|s| atoms[*s].edge)
        .collect();
    let values: Vec<f64> = solution
        .value_index
        .iter()
        .map(|i| additive.values[*i])
        .collect();
    let mut band_sizes = Vec::new();
    for b in 0..solution.bands {
        let end = solution.starts.get(b + 1).copied().unwrap_or(atoms.len());
        band_sizes.push(
            atoms[solution.starts[b]..end]
                .iter()
                .map(|a| a.subjects)
                .sum(),
        );
    }
    let total_realisations: usize = atoms.iter().map(|a| a.realisations).sum();
    let reduced = reduce_sum(additive.reduction, solution.total, total_realisations);

    // Assemble and re-evaluate with the ordinary evaluator: an independent check of the DP.
    let request = with_cutpoints(ctx.request, &spec.decision, cutpoints.clone());
    let assembled_ctx =
        Context::build(ctx.plan, ctx.template, &request, ctx.policy, ctx.model_hash)?;
    let assignment: Assignment = [(spec.decision.clone(), values.clone())]
        .into_iter()
        .collect();
    let candidate = assembled_ctx.evaluate_candidate(0, assignment);
    let evaluated = candidate.criteria.first().and_then(|c| c.value);
    match evaluated {
        Some(v) if (v - reduced).abs() <= 1e-9 * reduced.abs().max(1e-12) => {}
        other => {
            return Err(MantraError::Numerical(format!(
                "the DP's additive cost ({reduced}) disagrees with the assembled candidate's \
evaluated criterion ({other:?})"
            )))
        }
    }
    let candidates = vec![candidate];
    let mut selection = select(&assembled_ctx, &candidates);
    selection.rule = "exact dynamic programming over contiguous covariate bands: minimises the additive per-subject loss over cutpoints (from the candidate edges) and per-band values".into();
    let result = BandDpResult {
        decision: spec.decision.clone(),
        bands: solution.bands,
        cutpoints,
        values,
        band_sizes,
        reduced_loss: reduced,
        additive_total: solution.total,
        assembled_candidate: 0,
        cutpoint_candidates: edges.len(),
        note: "Ordered-band cutpoint fitting is an extension beyond the published fixed-band \
method: the cutpoints are chosen from the data. Selected bands are conditional on this virtual \
population."
            .into(),
    };
    Ok((candidates, selection, result))
}

pub(crate) fn combinations(n: usize, k: usize) -> Vec<Vec<usize>> {
    fn rec(start: usize, n: usize, k: usize, cur: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        if cur.len() == k {
            out.push(cur.clone());
            return;
        }
        for i in start..n {
            cur.push(i);
            rec(i + 1, n, k, cur, out);
            cur.pop();
        }
    }
    let mut out = Vec::new();
    rec(0, n, k, &mut Vec::new(), &mut out);
    out
}

/// Full-evaluator search over cutpoint subsets x values, for criteria that are not an additive
/// per-subject loss (and as the brute-force reference for the DP).
pub(crate) fn brute_force_bands(
    ctx: &Context,
    spec: &BandDpSpec,
    covariates: &BTreeMap<SubjectId, f64>,
    edges: &[f64],
    max_bands: usize,
    limit: usize,
    reason: &str,
) -> Result<(Vec<CandidateResult>, Selection, BandDpResult)> {
    let variable = ctx
        .request
        .decisions
        .iter()
        .find(|d| d.id == spec.decision)
        .unwrap();
    let decision = ctx
        .binding
        .decisions
        .iter()
        .find(|d| d.id == spec.decision)
        .unwrap();
    let ks: Vec<usize> = if spec.allow_fewer_bands {
        (1..=max_bands).collect()
    } else {
        vec![max_bands]
    };
    let mut plan_sets: Vec<Vec<f64>> = Vec::new();
    for k in ks {
        for combo in combinations(edges.len(), k - 1) {
            let cutpoints: Vec<f64> = combo.iter().map(|i| edges[*i]).collect();
            let probe = OrderedBands {
                covariate: variable.bands.as_ref().unwrap().covariate.clone(),
                cutpoints: cutpoints.clone(),
            };
            let mut sizes = vec![0usize; k];
            for cov in covariates.values() {
                sizes[probe.band_of(*cov)] += 1;
            }
            if sizes.iter().all(|s| *s >= spec.min_group_size) {
                plan_sets.push(cutpoints);
            }
        }
    }
    let per_set: usize = plan_sets
        .iter()
        .map(|c| decision.values.len().saturating_pow((c.len() + 1) as u32))
        .fold(0usize, |a, b| a.saturating_add(b));
    if per_set > limit {
        return Err(invalid(format!(
            "brute-force band search needs {per_set} candidates, above `fallback_max_candidates` = {limit}"
        )));
    }
    let mut candidates = Vec::new();
    let mut cut_of: Vec<Vec<f64>> = Vec::new();
    for cutpoints in plan_sets {
        let request = with_cutpoints(ctx.request, &spec.decision, cutpoints.clone());
        let sub = Context::build(ctx.plan, ctx.template, &request, ctx.policy, ctx.model_hash)?;
        let assignments = enumerate_assignments(&sub.assignment_arities(), usize::MAX)?;
        for assignment in assignments {
            let values = &assignment[&spec.decision];
            if spec.monotone_nondecreasing && values.windows(2).any(|w| w[0] > w[1]) {
                continue;
            }
            let index = candidates.len();
            candidates.push(sub.evaluate_candidate(index, assignment));
            cut_of.push(cutpoints.clone());
        }
    }
    let mut selection = select(ctx, &candidates);
    selection.rule = format!(
        "brute-force search over cutpoint subsets x values through the full candidate \
evaluator ({reason}); each candidate's cutpoints are in `band_dp`'s search record"
    );
    let selected = selection
        .selected
        .ok_or_else(|| invalid("no feasible banding"))?;
    let chosen = &candidates[selected];
    let cutpoints = cut_of[selected].clone();
    let values = chosen.assignment[&spec.decision].clone();
    let probe = OrderedBands {
        covariate: variable.bands.as_ref().unwrap().covariate.clone(),
        cutpoints: cutpoints.clone(),
    };
    let mut band_sizes = vec![0usize; values.len()];
    for cov in covariates.values() {
        band_sizes[probe.band_of(*cov)] += 1;
    }
    let result = BandDpResult {
        decision: spec.decision.clone(),
        bands: values.len(),
        cutpoints,
        values,
        band_sizes,
        reduced_loss: chosen.cost.unwrap_or(f64::NAN),
        additive_total: f64::NAN,
        assembled_candidate: selected,
        cutpoint_candidates: edges.len(),
        note: format!(
            "Non-additive criteria: segment costs would be invalid, so every cutpoint subset was \
evaluated by the full evaluator ({} candidates). `reduced_loss` is the combined cost, \
`additive_total` is not defined.",
            candidates.len()
        ),
    };
    Ok((candidates, selection, result))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 33) as f64) / (1u64 << 31) as f64
    }

    /// Brute force over every contiguous banding and value assignment.
    fn brute(
        atoms: &[Atom],
        max_bands: usize,
        min_group: usize,
        monotone: bool,
        allow_fewer: bool,
    ) -> Option<f64> {
        let u = atoms.len();
        let d = atoms[0].sum.len();
        let mut best: Option<f64> = None;
        let ks: Vec<usize> = if allow_fewer {
            (1..=max_bands.min(u)).collect()
        } else {
            vec![max_bands]
        };
        for k in ks {
            if k > u {
                continue;
            }
            for cuts in combinations(u - 1, k - 1) {
                let mut starts = vec![0usize];
                starts.extend(cuts.iter().map(|c| c + 1));
                let mut ends: Vec<usize> = starts[1..].to_vec();
                ends.push(u);
                if starts.iter().zip(&ends).any(|(s, e)| {
                    atoms[*s..*e].iter().map(|a| a.subjects).sum::<usize>() < min_group
                }) {
                    continue;
                }
                let total_assign = d.pow(k as u32);
                for n in 0..total_assign {
                    let mut rest = n;
                    let mut vals = vec![0usize; k];
                    for slot in vals.iter_mut().rev() {
                        *slot = rest % d;
                        rest /= d;
                    }
                    if monotone && vals.windows(2).any(|w| w[0] > w[1]) {
                        continue;
                    }
                    let cost: f64 = starts
                        .iter()
                        .zip(&ends)
                        .zip(&vals)
                        .map(|((s, e), v)| {
                            atoms[*s..*e]
                                .iter()
                                .map(|a| a.sum[*v].unwrap())
                                .sum::<f64>()
                        })
                        .sum();
                    if best.is_none_or(|b| cost < b) {
                        best = Some(cost);
                    }
                }
            }
        }
        best
    }

    #[test]
    fn dp_matches_brute_force_on_random_small_problems() {
        let mut seed = 7u64;
        for case in 0..60 {
            let u = 3 + case % 5;
            let d = 2 + case % 3;
            let atoms: Vec<Atom> = (0..u)
                .map(|a| Atom {
                    edge: a as f64,
                    subjects: 1 + (lcg(&mut seed) * 3.0) as usize,
                    realisations: 1,
                    sum: (0..d).map(|_| Some(lcg(&mut seed) * 10.0)).collect(),
                })
                .collect();
            let order: Vec<usize> = (0..d).collect();
            for &(max_bands, min_group, monotone, fewer) in &[
                (3usize, 1usize, false, false),
                (3, 2, false, true),
                (3, 1, true, false),
                (2, 2, true, true),
            ] {
                let expected = brute(&atoms, max_bands, min_group, monotone, fewer);
                let got = solve_band_dp(&atoms, &order, max_bands, min_group, monotone, fewer);
                match (expected, got) {
                    (Some(e), Some(g)) => assert!(
                        (e - g.total).abs() < 1e-9,
                        "case {case} {max_bands} {min_group} {monotone} {fewer}: brute {e} vs dp {}",
                        g.total
                    ),
                    (None, None) => {}
                    (e, g) => panic!("feasibility disagrees: brute {e:?} dp {:?}", g.map(|s| s.total)),
                }
            }
        }
    }

    #[test]
    fn dp_rejects_a_wrong_cost_the_brute_force_would_catch() {
        // Two atoms with opposite preferred values: the DP must split them.
        let atoms = vec![
            Atom {
                edge: f64::NEG_INFINITY,
                subjects: 1,
                realisations: 1,
                sum: vec![Some(0.0), Some(9.0)],
            },
            Atom {
                edge: 1.0,
                subjects: 1,
                realisations: 1,
                sum: vec![Some(9.0), Some(0.0)],
            },
        ];
        let split = solve_band_dp(&atoms, &[0, 1], 2, 1, false, false).unwrap();
        assert_eq!(split.total, 0.0);
        assert_eq!(split.starts, vec![0, 1]);
        let merged = solve_band_dp(&atoms, &[0, 1], 1, 1, false, false).unwrap();
        assert_eq!(merged.total, 9.0);
        // Monotone forbids (1, 0) ordering: the free optimum picks value 0 then 1 here, fine, but
        // reversed atoms must be forced to pay.
        let reversed = vec![
            Atom {
                edge: f64::NEG_INFINITY,
                subjects: 1,
                realisations: 1,
                sum: vec![Some(9.0), Some(0.0)],
            },
            Atom {
                edge: 1.0,
                subjects: 1,
                realisations: 1,
                sum: vec![Some(0.0), Some(9.0)],
            },
        ];
        let free = solve_band_dp(&reversed, &[0, 1], 2, 1, false, false).unwrap();
        let mono = solve_band_dp(&reversed, &[0, 1], 2, 1, true, false).unwrap();
        assert_eq!(free.total, 0.0);
        assert_eq!(mono.total, 9.0);
    }
}
