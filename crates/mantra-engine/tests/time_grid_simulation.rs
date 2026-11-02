//! A declared time grid (issue #87): grid records are sampled on streams of their own, so every
//! record of the design draws exactly what it draws without a grid; grid records are marked,
//! missing in the design and observed in the simulation; and a grid's predictions are the
//! trajectory's at its times.

use mantra_data::{compile_event_document, load_event_document};
use mantra_engine::simulate::{simulate_population_stochastic, SimulationConfig};
use mantra_engine::time_grid::{add_time_grid, TimeGrid};
use mantra_engine::PredictionRecordState;
use mantra_model::{load_model_package, RuntimePolicy};

const ORAL: &[u8] = include_bytes!("../../../fixtures/one_compartment_oral.model.json");
const ORAL_EVENTS: &[u8] = include_bytes!("../../../fixtures/one_compartment_oral.events.json");

#[test]
fn a_grid_samples_on_its_own_streams_and_leaves_every_design_draw_as_it_was() {
    let plan = load_model_package(ORAL).unwrap().package.compile().unwrap();
    let population =
        compile_event_document(&load_event_document(ORAL_EVENTS).unwrap().document).unwrap();
    let endpoints: Vec<String> = plan.endpoints.iter().map(|e| e.id.0.clone()).collect();
    let (gridded, recorded, rows) = add_time_grid(
        &population,
        &TimeGrid::parse("0:24:0.5").unwrap(),
        &endpoints,
    )
    .unwrap();
    assert_eq!(rows.len(), 49 * population.subjects.len());
    assert!(
        recorded.first_row
            > population
                .subjects
                .iter()
                .flat_map(|s| s.events.iter().map(|r| r.source_row))
                .max()
                .unwrap()
    );
    let config = SimulationConfig {
        seed: 87,
        replicates: 3,
        ..Default::default()
    };
    let plain =
        simulate_population_stochastic(&plan, &population, &config, &RuntimePolicy::default(), "h")
            .unwrap();
    let with_grid = simulate_population_stochastic(
        &plan,
        &gridded,
        &SimulationConfig {
            grid_rows: rows.clone(),
            ..config.clone()
        },
        &RuntimePolicy::default(),
        "h",
    )
    .unwrap();
    // Every design record: the same draw, bit for bit.
    let design: Vec<_> = with_grid
        .records
        .iter()
        .filter(|r| !r.grid)
        .cloned()
        .collect();
    assert_eq!(design, plain.records);
    // Every grid record: marked, sampled with residual noise, at a grid time.
    let grid: Vec<_> = with_grid.records.iter().filter(|r| r.grid).collect();
    assert_eq!(grid.len(), rows.len() * 3);
    for r in &grid {
        assert!(rows.contains(&r.source_row));
        assert_eq!(r.record_state, PredictionRecordState::Observed);
        let value = r.simulated_observation.unwrap();
        assert!(value.is_finite());
        assert!((r.time * 2.0).fract() == 0.0 && r.time <= 24.0);
    }
    // Residual noise is drawn: not every grid value is its prediction.
    assert!(grid
        .iter()
        .any(|r| r.simulated_observation != Some(r.prediction)));
    // Without residual noise a grid record is its prediction.
    let quiet = simulate_population_stochastic(
        &plan,
        &gridded,
        &SimulationConfig {
            grid_rows: rows.clone(),
            with_residual_noise: false,
            ..config.clone()
        },
        &RuntimePolicy::default(),
        "h",
    )
    .unwrap();
    assert!(quiet
        .records
        .iter()
        .filter(|r| r.grid)
        .all(|r| r.simulated_observation == Some(r.prediction)));
    // The same grid gives the same draws again.
    let again = simulate_population_stochastic(
        &plan,
        &gridded,
        &SimulationConfig {
            grid_rows: rows,
            ..config
        },
        &RuntimePolicy::default(),
        "h",
    )
    .unwrap();
    assert_eq!(again.records, with_grid.records);
}

#[test]
fn a_grid_before_a_subjects_state_start_or_without_its_endpoint_is_refused_by_name() {
    let plan = load_model_package(ORAL).unwrap().package.compile().unwrap();
    let population =
        compile_event_document(&load_event_document(ORAL_EVENTS).unwrap().document).unwrap();
    let endpoints: Vec<String> = plan.endpoints.iter().map(|e| e.id.0.clone()).collect();
    let error =
        add_time_grid(&population, &TimeGrid::parse("-1:2:1").unwrap(), &endpoints).unwrap_err();
    assert!(
        error.to_string().contains("after the grid's first time -1"),
        "{error}"
    );
    let two = vec!["parent".to_string(), "metabolite".to_string()];
    let error = add_time_grid(&population, &TimeGrid::parse("0:2:1").unwrap(), &two).unwrap_err();
    assert!(
        error.to_string().contains("the time grid names one"),
        "{error}"
    );
}
