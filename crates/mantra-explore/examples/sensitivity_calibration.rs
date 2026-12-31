//! Production-path Sobol' index estimates on Ishigami / Sobol-G for the independent comparison in
//! `validation/scripts/explore_sensitivity.py`: `sensitivity_calibration FN LOG2 SEEDS` prints
//! `[[ [S...], [ST...] ], ...]`, one pair per seed (each seed is one single-replicate run through
//! `explore_surface_with`, i.e. exactly the code the CLI uses).

use mantra_explore::*;
use mantra_types::math;
use std::f64::consts::PI;

const G_A: [f64; 6] = [0.0, 1.0, 4.5, 9.0, 99.0, 99.0];

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (name, log2, seeds): (&str, u32, u64) =
        (&args[0], args[1].parse().unwrap(), args[2].parse().unwrap());
    let (d, lo, hi): (usize, f64, f64) = match name {
        "ishigami" => (3, -PI, PI),
        "sobol_g" => (6, 0.0, 1.0),
        other => panic!("unknown function {other}"),
    };
    let f = move |x: &[f64]| -> Result<f64, String> {
        Ok(match name {
            "ishigami" => {
                math::sin(x[0])
                    + 7.0 * math::sin(x[1]).powi(2)
                    + 0.1 * x[2].powi(4) * math::sin(x[0])
            }
            _ => x
                .iter()
                .zip(G_A)
                .map(|(x, a)| ((4.0 * x - 2.0).abs() + a) / (1.0 + a))
                .product(),
        })
    };
    let natural = |c: &[f64]| Ok(c.to_vec());
    let labels: Vec<String> = (0..d).map(|i| format!("x{i}")).collect();
    let ctx = SurfaceContext {
        anchor_kind: "model".into(),
        coordinates: labels.iter().map(ChartCoordinate::unmodelled).collect(),
        natural_parameter_names: labels.clone(),
        anchor: vec![0.0; d],
        plan: None,
        evaluand_description: "analytic".into(),
        gradient_objective: None,
        objective_name: None,
        random_effect_treatment: "none".into(),
        objective: &f,
        blocks: None,
        natural: &natural,
        gradient: None,
        metric: None,
        metric_description: String::new(),
    };
    let mut out = Vec::new();
    for seed in 0..seeds {
        let request = ExplorationRequest {
            schema_version: SURFACE_EXPLORATION_REQUEST_SCHEMA.into(),
            marginal_approximation: Default::default(),
            anchor: AnchorSpec::Model,
            axes: labels
                .iter()
                .map(|c| AxisSpec {
                    target: CoordinateTarget::parameter(c),
                    range: Some(CoordinateRange::chart(lo, hi)),
                })
                .collect(),
            nuisance_treatment: NuisanceTreatment::HeldAtAnchor,
            evaluands: vec![EvaluandSpec {
                id: "f".into(),
                kind: EvaluandKind::LaplaceContinuousObservedNll,
                metric: None,
                derived_metric: None,
                supplied: None,
            }],
            design: DesignSpec::SaltelliSobol {
                log2_points: log2,
                replicates: 1,
                seed: 1000 + seed,
                max_candidates: 1 << 24,
            },
            summaries: vec![SummarySpec::SobolIndices {
                evaluand: "f".into(),
                bootstrap: None,
            }],
        };
        let lineage = Lineage {
            model_sha256: String::new(),
            events_sha256: String::new(),
            request_sha256: String::new(),
            runtime_policy_sha256: String::new(),
            engine_version: "example".into(),
        };
        let run = explore_surface(&request, &ctx, lineage).unwrap();
        let SummaryResult::SobolIndices(r) = &run.report.summaries[0] else {
            unreachable!()
        };
        out.push((
            r.indices
                .iter()
                .map(|i| i.first_order.unwrap())
                .collect::<Vec<_>>(),
            r.indices
                .iter()
                .map(|i| i.total.unwrap())
                .collect::<Vec<_>>(),
        ));
    }
    println!("{}", serde_json::to_string(&out).unwrap());
}
