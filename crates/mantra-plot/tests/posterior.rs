//! The posterior trace (issue #487) where a sample is not whole: draws with no finite value, a
//! hyperparameter's draws, a draw that lists no value, and what the figure says of the run.

use mantra_fit::posterior_sampling::PosteriorDraw;
use mantra_fit::stage::{StagePayload, StageResult};
use mantra_fit::PosteriorSampleResult;
use mantra_model::CoordinateTarget;
use mantra_plot::posterior::{posterior_trace, DrawTransform, TraceOptions, Traced};
use mantra_plot::{Figure, GroupLayout};

/// A committed NUTS sample of two chains and its verified draws.
fn sample() -> (PosteriorSampleResult, Vec<PosteriorDraw>) {
    let path = format!(
        "{}/../../validation/plotting/fixtures/posterior_nuts.json",
        env!("CARGO_MANIFEST_DIR")
    );
    let stage: StageResult = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let StagePayload::PosteriorSample(sample) = stage.payload else {
        panic!("a posterior sample")
    };
    let draws = sample.verified_draws(None).unwrap();
    (*sample, draws)
}

fn options(transform: DrawTransform, limits: Option<[f64; 2]>) -> TraceOptions {
    TraceOptions {
        transform,
        label: None,
        limits,
    }
}

fn trace(
    sample: &PosteriorSampleResult,
    draws: &[PosteriorDraw],
    coordinate: &str,
    options: &TraceOptions,
) -> Result<Figure, String> {
    let traced = if sample
        .draws_artifact
        .header
        .auxiliary
        .iter()
        .any(|name| name == coordinate)
    {
        Traced::Hyperparameter(coordinate.into())
    } else {
        Traced::Coordinate(coordinate.parse::<CoordinateTarget>()?)
    };
    posterior_trace(sample, draws, &traced, options, GroupLayout::Overlay)
}

fn values(figure: &Figure) -> Vec<Option<f64>> {
    let values = &figure.tables[0].column("value").unwrap().values;
    (0..values.len()).map(|r| values.number_at(r)).collect()
}

fn noted(figure: &Figure, words: &str) {
    assert!(
        figure.notes.iter().any(|n| n.contains(words)),
        "{words}: {:?}",
        figure.notes
    );
}

#[test]
fn a_draw_with_no_finite_value_keeps_its_place_and_is_counted() {
    let (sample, mut draws) = sample();
    let name = "CL";
    // The draws are drawn by chain and then by draw, whatever order they are read in.
    draws.reverse();
    let k = draws
        .iter()
        .position(|d| d.chain == 0 && d.draw == 4)
        .unwrap();
    // Its exponential overflows: a value of the sampler's coordinate, and none of the plotted one.
    draws[k].population[0] = 1000.0;
    let identity = options(DrawTransform::Identity, None);
    let plain = values(&trace(&sample, &draws, name, &identity).unwrap());
    assert_eq!(plain[4], Some(1000.0));
    let figure = trace(&sample, &draws, name, &options(DrawTransform::Exp, None)).unwrap();
    let mapped = values(&figure);
    assert_eq!(mapped.len(), draws.len());
    assert_eq!(mapped.iter().filter(|v| v.is_none()).count(), 1);
    assert_eq!(mapped[4], None);
    noted(
        &figure,
        &format!(
            "1 of {} draws of exp({name} (log scale)) not finite",
            draws.len()
        ),
    );
}

#[test]
fn a_hyperparameter_is_drawn_from_its_own_list() {
    let (mut sample, mut draws) = sample();
    sample.draws_artifact.header.auxiliary = vec!["tau".into()];
    for draw in &mut draws {
        draw.auxiliary = vec![-(draw.draw as f64) - 1.0];
    }
    let identity = options(DrawTransform::Identity, None);
    let figure = trace(&sample, &draws, "tau", &identity).unwrap();
    let drawn = values(&figure);
    assert_eq!(drawn[0], Some(-1.0));
    assert_eq!(drawn[1], Some(-2.0));
    // The result summarizes no `tau`, and the figure does not borrow another's diagnostics.
    noted(&figure, "the sample reports no diagnostics of tau");

    let short = draws
        .iter()
        .position(|d| d.chain == 1 && d.draw == 2)
        .unwrap();
    draws[short].auxiliary.clear();
    assert_eq!(
        trace(&sample, &draws, "tau", &identity).unwrap_err(),
        "draw 3 of chain 2 lists no value of tau"
    );
}

#[test]
fn the_figure_says_whether_the_run_qualified_and_why_not() {
    let (mut sample, draws) = sample();
    let name = "CL";
    let own = format!(
        "the split R-hat of {} is 1.2",
        sample.draws_artifact.header.parameters[0]
    );
    let mut first = |qualified: bool, reasons: &[&str]| {
        sample.qualification.qualified = qualified;
        sample.qualification.reasons = reasons.iter().map(|r| r.to_string()).collect();
        let identity = options(DrawTransform::Identity, None);
        trace(&sample, &draws, name, &identity)
            .unwrap()
            .notes
            .remove(0)
    };
    assert_eq!(first(true, &[]), "qualified: the run met its declared rule");
    assert_eq!(first(false, &[]), "NOT QUALIFIED: no reason recorded");
    assert_eq!(first(false, &[&own]), format!("NOT QUALIFIED: {own}"));
    assert_eq!(
        first(false, &["one divergence", &own]),
        format!("NOT QUALIFIED: {own}; 1 reason not of this coordinate, in the result")
    );
}

#[test]
fn an_axis_whose_limits_are_not_a_range_is_refused() {
    let (sample, draws) = sample();
    let name = "CL";
    for limits in [[2.0, 1.0], [1.0, 1.0], [0.0, f64::INFINITY]] {
        let options = options(DrawTransform::Identity, Some(limits));
        let refused = trace(&sample, &draws, name, &options).unwrap_err();
        assert!(
            refused.contains("not finite with the lower first"),
            "{refused}"
        );
    }
}

/// A coordinate is drawn on the model's own scale by its declared inverse, and a label, an unknown
/// id and a hyperparameter with no such scale are refused by name.
#[test]
fn a_coordinate_is_named_by_its_parameter_and_drawn_on_its_own_scale() {
    let (mut sample, mut draws) = sample();
    let natural = options(DrawTransform::Natural, None);
    let exponential = options(DrawTransform::Exp, None);
    let figure = trace(&sample, &draws, "CL", &natural).unwrap();
    assert_eq!(
        values(&figure),
        values(&trace(&sample, &draws, "CL", &exponential).unwrap())
    );
    assert!(
        figure.title.contains("draws of CL by chain"),
        "{}",
        figure.title
    );
    noted(
        &figure,
        "diagnostics of CL (log scale), the sampler's coordinate",
    );

    let label = sample.draws_artifact.header.parameters[0].clone();
    let refused = trace(&sample, &draws, &label, &natural).unwrap_err();
    assert!(refused.contains("to name CL"), "{refused}");
    let refused = trace(&sample, &draws, "nope", &natural).unwrap_err();
    assert!(refused.contains("no coordinate for nope"), "{refused}");

    let absent = |sample: &PosteriorSampleResult, draws: &[PosteriorDraw]| {
        let tau = Traced::Hyperparameter("tau".into());
        posterior_trace(sample, draws, &tau, &natural, GroupLayout::Overlay).unwrap_err()
    };
    assert!(absent(&sample, &draws).contains("no hierarchical factor"));
    sample.draws_artifact.header.auxiliary = vec!["omega".into()];
    assert!(absent(&sample, &draws).contains("it has omega"));
    sample.draws_artifact.header.auxiliary = vec!["tau".into()];
    draws[0].auxiliary = vec![0.0];
    assert!(absent(&sample, &draws).contains("no scale of the model's own"));
}
