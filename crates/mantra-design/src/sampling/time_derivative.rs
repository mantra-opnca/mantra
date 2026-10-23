//! The exact derivative of a group's information in one sample's time (issue #49): every subject's
//! information derivative in the time of its own record of that sample, from
//! `mantra_information`'s observation-rate plan and the information formula on dual numbers,
//! averaged over the group's template subjects exactly as the information is.

use mantra_data::compile_event_document;
use mantra_information::{
    expected_fim_eta_zero_time_derivatives, first_order_fisher_rao_time_derivatives,
};
use mantra_types::{MantraError, Result};

use super::information::{key_of, GroupMatrix, InformationSource, Operator};

pub(crate) fn exact_group_derivative(
    source: &InformationSource<'_>,
    w: usize,
    g: usize,
    times: &[Option<f64>],
    s: usize,
) -> Result<GroupMatrix> {
    let Some(rates) = source.rate_plans else {
        return Err(MantraError::Unsupported(
            "no observation-rate plan was built for the exact time derivative".into(),
        ));
    };
    let key = (w, g, key_of(times));
    let cached = source.exact_cache.borrow().get(&key).cloned();
    let by_record = match cached {
        Some(hit) => hit,
        None => {
            let mut point = source.space.baseline();
            point.groups[g].times = times.to_vec();
            let (document, _) = source.space.materialize_groups(&point, Some(g))?;
            let population = compile_event_document(&document)?;
            let derivatives = match &source.operator {
                Operator::FirstOrder(variant) => first_order_fisher_rao_time_derivatives(
                    &source.plans[w],
                    &rates[w],
                    &population,
                    *variant,
                    source.policy,
                )?,
                Operator::EtaZero { .. } => expected_fim_eta_zero_time_derivatives(
                    &source.plans[w],
                    &rates[w],
                    &population,
                    source.policy,
                )?,
                Operator::Laplace { .. } => {
                    return Err(MantraError::Unsupported(
                        "the Laplace expected information has no exact time derivative".into(),
                    ))
                }
            };
            let map: std::collections::BTreeMap<(String, usize), Vec<Vec<f64>>> = derivatives
                .into_iter()
                .map(|d| ((d.subject.0, d.source_row), d.values))
                .collect();
            let rc = std::rc::Rc::new(map);
            source.exact_cache.borrow_mut().insert(key, rc.clone());
            rc
        }
    };
    let group = &source.space.groups[g];
    let mut total: Option<Vec<Vec<f64>>> = None;
    for (i, subject) in group.subjects.iter().enumerate() {
        let row = source.space.template.records[group.rows[i][s]].source_row;
        let values = by_record.get(&(subject.0.clone(), row)).ok_or_else(|| {
            MantraError::Numerical(format!(
                "no time derivative for sample {} of {}",
                group.samples[s].id, subject.0
            ))
        })?;
        match total.as_mut() {
            None => total = Some(values.clone()),
            Some(t) => {
                for (a, b) in t.iter_mut().zip(values) {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x += y;
                    }
                }
            }
        }
    }
    let n = group.subjects.len() as f64;
    Ok(GroupMatrix::Single(
        total
            .expect("a group has subjects")
            .into_iter()
            .map(|r| r.into_iter().map(|v| v / n).collect())
            .collect(),
    ))
}
