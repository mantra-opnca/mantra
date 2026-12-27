//! A posterior sample's retained draws by chain (issue #487): one coordinate against the draw's
//! index in its chain, a line per chain. The run's qualification and the coordinate's own
//! diagnostics are on the figure whatever scale the draws are drawn on, and an unqualified run is
//! drawn like any other: a trace is what shows why it is one.

use crate::{
    builder, Column, DataTable, FacetScales, Figure, Geom, GroupLayout, Layer, Mapping, Scale,
    SeriesRole,
};
use mantra_fit::posterior_sampling::{PosteriorDraw, PosteriorSampleResult};

/// What each draw of the coordinate is mapped by before it is drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DrawTransform {
    /// The coordinate itself, as the sampler stepped in it.
    #[default]
    Identity,
    /// `exp` of the coordinate: a clearance from its logarithm. Declared by the caller; no name
    /// is read as a logarithm.
    Exp,
}

/// How a trace is drawn.
#[derive(Debug, Clone, Default)]
pub struct TraceOptions {
    pub transform: DrawTransform,
    /// The value axis's title; absent is the coordinate, under its transform.
    pub label: Option<String>,
    /// The value axis's limits, so that two samplers' traces are drawn on one scale. Draws outside
    /// them are counted on the figure.
    pub limits: Option<[f64; 2]>,
}

fn number(value: Option<f64>, digits: usize) -> String {
    value.map_or("undefined".to_string(), |v| format!("{v:.digits$}"))
}

/// The retained draws of `coordinate` (a population chart coordinate, or a hyperparameter of a
/// hierarchical prior factor) by chain. `draws` are the sample's own, read through
/// `PosteriorSampleResult::verified_draws`; warm-up is not among them.
pub fn posterior_trace(
    sample: &PosteriorSampleResult,
    draws: &[PosteriorDraw],
    coordinate: &str,
    options: &TraceOptions,
    layout: GroupLayout,
) -> Result<Figure, String> {
    let header = &sample.draws_artifact.header;
    let population = header.parameters.iter().position(|p| p == coordinate);
    let auxiliary = header.auxiliary.iter().position(|p| p == coordinate);
    if population.is_none() && auxiliary.is_none() {
        let names: Vec<&str> = header
            .parameters
            .iter()
            .chain(&header.auxiliary)
            .map(String::as_str)
            .collect();
        return Err(format!(
            "the sample has no coordinate `{coordinate}`; it has {}",
            names.join(", ")
        ));
    }
    if let Some([low, high]) = options.limits {
        if !(low.is_finite() && high.is_finite() && low < high) {
            return Err(format!(
                "the value axis's limits {low} and {high} are not finite with the lower first"
            ));
        }
    }
    let mut ordered: Vec<&PosteriorDraw> = draws.iter().collect();
    ordered.sort_by_key(|d| (d.chain, d.draw));
    let mut chains: Vec<usize> = ordered.iter().map(|d| d.chain).collect();
    chains.dedup();
    let level = |chain: usize| format!("chain {}", chain + 1);
    let mut codes = Vec::with_capacity(ordered.len());
    let mut values = Vec::with_capacity(ordered.len());
    let (mut outside, mut not_finite) = (0usize, 0usize);
    for draw in &ordered {
        let list = match population {
            Some(_) => &draw.population,
            None => &draw.auxiliary,
        };
        let raw = population
            .or(auxiliary)
            .and_then(|k| list.get(k))
            .copied()
            .ok_or_else(|| {
                format!(
                    "draw {} of {} lists no value of `{coordinate}`",
                    draw.draw + 1,
                    level(draw.chain)
                )
            })?;
        let value = match options.transform {
            DrawTransform::Identity => raw,
            DrawTransform::Exp => mantra_types::math::exp(raw),
        };
        if !value.is_finite() {
            not_finite += 1;
        } else if options
            .limits
            .is_some_and(|[low, high]| value < low || value > high)
        {
            outside += 1;
        }
        values.push(value.is_finite().then_some(value));
        codes.push(
            chains
                .iter()
                .position(|c| *c == draw.chain)
                .map(|k| k as u32),
        );
    }
    let drawn = match options.transform {
        DrawTransform::Identity => coordinate.to_string(),
        DrawTransform::Exp => format!("exp({coordinate})"),
    };
    let mut y = Scale::continuous(options.label.clone().unwrap_or_else(|| drawn.clone()));
    if let (Scale::Continuous { limits, .. }, Some(declared)) = (&mut y, options.limits) {
        *limits = Some(declared);
    }
    let mut figure = Figure::new(
        format!("Posterior draws of {drawn} by chain · {}", sample.optimizer),
        Scale::continuous("Retained draw"),
        y,
    );
    builder::stamp(&mut figure, "posterior_trace");
    figure.provenance.objective = Some(sample.objective_name.clone());
    let levels: Vec<String> = chains.iter().map(|c| level(*c)).collect();
    figure.tables.push(
        DataTable::new("draws")
            .with(Column::finite(
                "draw",
                ordered.iter().map(|d| (d.draw + 1) as f64),
            ))
            .with(Column::number("value", values))
            .with(Column::category("chain", levels.clone(), codes)),
    );
    let mut layer = Layer::new("draws", "retained draws", SeriesRole::Estimate, Geom::Line);
    layer.table = Some("draws".into());
    layer.mapping = Mapping::xy("draw", "value");
    // One line per chain in either layout, one chain included.
    layer.mapping.group = Some("chain".into());
    // The title says what the lines are, and the colours or panels which chain each is.
    layer.in_legend = false;
    figure.layers.push(layer);
    crate::split_by(
        &mut figure,
        "chain",
        "chain",
        levels,
        layout,
        FacetScales::Fixed,
    )?;

    let qualification = &sample.qualification;
    figure.notes.push(if qualification.qualified {
        "qualified: the run met its declared rule".to_string()
    } else {
        // The reasons that name this coordinate, and how many more the result lists: a run with
        // many coordinates has a reason for each, and the figure is of one.
        let (own, others): (Vec<&String>, Vec<&String>) = qualification
            .reasons
            .iter()
            .partition(|reason| reason.contains(&format!(" of {coordinate} is ")));
        let mut said: Vec<String> = own.into_iter().cloned().collect();
        match others.len() {
            0 if said.is_empty() => said.push("no reason recorded".into()),
            0 => {}
            1 => said.push("1 reason not of this coordinate, in the result".into()),
            n => said.push(format!("{n} reasons not of this coordinate, in the result")),
        }
        format!("NOT QUALIFIED: {}", said.join("; "))
    });
    let summary = sample
        .coordinates
        .iter()
        .chain(&sample.auxiliary)
        .find(|s| s.name == coordinate);
    figure.notes.push(match summary {
        Some(s) => format!(
            "diagnostics of {coordinate}{}: split R-hat {}, bulk ESS {}, tail ESS {}, of {} draws",
            match options.transform {
                DrawTransform::Identity => "",
                DrawTransform::Exp => " (the sampler's coordinate, not its exponential)",
            },
            number(s.r_hat, 3),
            number(s.ess_bulk, 0),
            number(s.ess_tail, 0),
            s.draws
        ),
        None => format!("the sample reports no diagnostics of {coordinate}"),
    });
    figure.notes.push(format!(
        "{} chains; {} warm-up draws per chain are not drawn",
        chains.len(),
        sample.counts.warmup
    ));
    if outside > 0 {
        figure.notes.push(format!(
            "{outside} of {} draws outside the declared limits",
            ordered.len()
        ));
    }
    if not_finite > 0 {
        figure.notes.push(format!(
            "{not_finite} of {} draws of {drawn} not finite",
            ordered.len()
        ));
    }
    Ok(figure)
}
