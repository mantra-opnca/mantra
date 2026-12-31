//! `GlobalSearchRequest::validate` (issue #306): every refusal names the field it refuses, and
//! the unmutated bases pass, so neither an always-refusing nor a never-refusing validator does.

use mantra_fit::global_search::*;
use mantra_fit::OptimizerKind;
use mantra_types::MantraError;

fn boxes() -> Vec<CoordinateBox> {
    ["x", "y"]
        .into_iter()
        .map(|label| CoordinateBox {
            target: CoordinateTarget::parameter(label),
            range: CoordinateRange::chart(-5.0, 5.0),
            scale: None,
        })
        .collect()
}

fn stops() -> SearchStops {
    SearchStops {
        sigma_tolerance: 1e-8,
        flat_window: 10,
        flat_resolution: 1e-10,
        max_consecutive_refusals: 3,
    }
}

fn request(algorithm: SearchAlgorithm, evaluations: usize) -> GlobalSearchRequest {
    GlobalSearchRequest {
        schema_version: GLOBAL_SEARCH_REQUEST_SCHEMA.into(),
        algorithm,
        coordinates: boxes(),
        held: HeldCoordinates::PackageValues,
        box_policy: BoxPolicy::Reflect,
        budget: SearchBudget { evaluations },
        seed: 20_261_026,
        stops: Some(stops()),
        inventory: Some(InventorySpec {
            cluster_radius: 0.5,
            value_quantile: 0.05,
        }),
        polish: None,
    }
}

fn cma_spec() -> CmaEsSpec {
    CmaEsSpec {
        population: None,
        initial_step: 2.0,
        initial_mean: InitialMean::BoxDraw,
        constants: None,
        restarts: Restarts::None,
        injection: CmaInjection::default(),
    }
}

fn seed(label: &str, x: f64, y: f64) -> SeedPoint {
    SeedPoint {
        provenance: SeedProvenance::Literal {
            label: label.into(),
        },
        values: vec![
            SeedValue {
                target: CoordinateTarget::parameter("x"),
                value: ScaledValue::Chart(x),
            },
            SeedValue {
                target: CoordinateTarget::parameter("y"),
                value: ScaledValue::Chart(y),
            },
        ],
    }
}

fn full_engineering() -> Engineering {
    Engineering {
        diversity_selection: Some(DiversitySelection {
            rule: DiversityRule::PrototypeProduct { temperature: 1.0 },
            sample: 8,
        }),
        random_immigrants: Some(RandomImmigrants {
            per_generation: 4,
            source: ImmigrantSource::Uniform,
        }),
        archive_reinsertion: Some(ArchiveReinsertion {
            copies: 2,
            every_generations: 5,
            on_regression: true,
            source: ArchiveSource::BestEver,
        }),
        seeded_injection: vec![SeedInjection {
            seed: seed("near (3, 2)", 2.9, 2.1),
            generations: vec![0, 3],
            copies: 2,
        }],
        centroid_injection: Some(CentroidInjection {
            per_generation: 2,
            temperature_range: [0.5, 2.0],
        }),
        hypermutation_on_duplicates: true,
        spread_adaptive_mutation: Some(SpreadAdaptiveMutation {
            after_budget_fraction: 0.5,
            multiplier: 1.0,
        }),
        pilot_runs: None,
        scale_profile: None,
    }
}

fn gage_spec() -> GageSpec {
    GageSpec {
        population: 40,
        elite_fraction: 0.1,
        max_parents: 12,
        archive_size: 5,
        initial_population: InitialPopulation::Uniform,
        include_package_start: true,
        crossover: Crossover::Uniform { split: 0.5 },
        mutation: Mutation::RandomReset {
            per_gene_probability: 0.1,
        },
        engineering: full_engineering(),
    }
}

fn gage_request() -> GlobalSearchRequest {
    request(SearchAlgorithm::Gage(gage_spec()), 4000)
}

fn cma_request() -> GlobalSearchRequest {
    request(SearchAlgorithm::CmaEs(cma_spec()), 4000)
}

fn multistart_request() -> GlobalSearchRequest {
    let mut req = request(
        SearchAlgorithm::Multistart(MultistartSpec {
            starts: 7,
            include_package_start: true,
            same_optimum_radius: 0.1,
        }),
        8,
    );
    req.stops = None;
    req.inventory = None;
    req.polish = Some(PolishSpec {
        optimizer: OptimizerKind::Rtr,
        representatives: 3,
        alternative_optimum_tolerance: 1e-6,
    });
    req
}

fn gage_mut(req: &mut GlobalSearchRequest) -> &mut GageSpec {
    match &mut req.algorithm {
        SearchAlgorithm::Gage(spec) => spec,
        _ => unreachable!("a gage base"),
    }
}

fn cma_mut(req: &mut GlobalSearchRequest) -> &mut CmaEsSpec {
    match &mut req.algorithm {
        SearchAlgorithm::CmaEs(spec) => spec,
        _ => unreachable!("a cma base"),
    }
}

fn multistart_mut(req: &mut GlobalSearchRequest) -> &mut MultistartSpec {
    match &mut req.algorithm {
        SearchAlgorithm::Multistart(spec) => spec,
        _ => unreachable!("a multistart base"),
    }
}

type Case = (&'static str, fn(&mut GlobalSearchRequest), &'static str);

/// Runs each case on a fresh copy of `base` and requires a validation error naming `phrase`.
fn check_cases(base: fn() -> GlobalSearchRequest, cases: &[Case]) {
    base().validate().expect("the unmutated base is valid");
    for (name, mutate, phrase) in cases {
        let mut req = base();
        mutate(&mut req);
        match req.validate() {
            Err(MantraError::Validation(message)) => assert!(
                message.contains(phrase),
                "case {name}: expected {phrase:?} in {message:?}"
            ),
            other => panic!("case {name}: expected a validation error, got {other:?}"),
        }
    }
}

#[test]
fn the_request_level_refusals_name_their_field() {
    let cases: &[Case] = &[
        (
            "schema",
            |r| r.schema_version = "mantra.global-search-request/v0".into(),
            "schema_version must be mantra.global-search-request/v1alpha2, got \
             mantra.global-search-request/v0",
        ),
        (
            "no coordinate",
            |r| r.coordinates.clear(),
            "no coordinate is searched",
        ),
        (
            "duplicate",
            |r| r.coordinates[1].target = CoordinateTarget::parameter("x"),
            "coordinate x is named twice",
        ),
        (
            "reversed box",
            |r| r.coordinates[1].range = CoordinateRange::chart_offset(1.0, -1.0),
            "the box of y: the range [1, -1] is empty",
        ),
        (
            "empty box",
            |r| r.coordinates[0].range = CoordinateRange::chart(2.0, 2.0),
            "the box of x: the range [2, 2] is empty",
        ),
        (
            "infinite box",
            |r| r.coordinates[0].range = CoordinateRange::chart(f64::NEG_INFINITY, 2.0),
            "the box of x: a side of a range is a finite number",
        ),
        (
            "zero scale",
            |r| r.coordinates[1].scale = Some(0.0),
            "the scale of y must be finite and positive, got 0",
        ),
        (
            "nan scale",
            |r| r.coordinates[0].scale = Some(f64::NAN),
            "the scale of x must be finite and positive",
        ),
        (
            "no budget",
            |r| r.budget.evaluations = 0,
            "the evaluation budget must be positive",
        ),
        (
            "gage without stops",
            |r| r.stops = None,
            "gage needs its stop tests; declare `stops`",
        ),
        (
            "sigma tolerance",
            |r| r.stops.as_mut().unwrap().sigma_tolerance = -1.0,
            "stops.sigma_tolerance must be finite and positive, got -1",
        ),
        (
            "flat window",
            |r| r.stops.as_mut().unwrap().flat_window = 1,
            "stops.flat_window must be at least 2 generations",
        ),
        (
            "flat resolution",
            |r| r.stops.as_mut().unwrap().flat_resolution = -1e-3,
            "stops.flat_resolution must be finite and not negative, got -0.001",
        ),
        (
            "refusals",
            |r| r.stops.as_mut().unwrap().max_consecutive_refusals = 0,
            "stops.max_consecutive_refusals must be at least 1",
        ),
        (
            "resample",
            |r| r.box_policy = BoxPolicy::Resample { max_redraws: 0 },
            "a resample box policy needs at least one redraw",
        ),
        (
            "cluster radius",
            |r| r.inventory.as_mut().unwrap().cluster_radius = 0.0,
            "inventory.cluster_radius must be finite and positive",
        ),
        (
            "value quantile zero",
            |r| r.inventory.as_mut().unwrap().value_quantile = 0.0,
            "inventory.value_quantile must be in (0, 1], got 0",
        ),
        (
            "value quantile above one",
            |r| r.inventory.as_mut().unwrap().value_quantile = 1.5,
            "inventory.value_quantile must be in (0, 1], got 1.5",
        ),
        (
            "polish by a search",
            |r| {
                r.polish = Some(PolishSpec {
                    optimizer: OptimizerKind::CmaEs,
                    representatives: 2,
                    alternative_optimum_tolerance: 0.0,
                })
            },
            "polish_optimizer_is_a_search",
        ),
        (
            "no representatives",
            |r| {
                r.polish = Some(PolishSpec {
                    optimizer: OptimizerKind::Rtr,
                    representatives: 0,
                    alternative_optimum_tolerance: 0.0,
                })
            },
            "polish.representatives must be at least 1",
        ),
        (
            "polish without inventory",
            |r| {
                r.inventory = None;
                r.polish = Some(PolishSpec {
                    optimizer: OptimizerKind::Rtr,
                    representatives: 2,
                    alternative_optimum_tolerance: 0.0,
                })
            },
            "a polish fits the inventory's basin representatives; declare the inventory",
        ),
        (
            "negative tolerance",
            |r| {
                r.polish = Some(PolishSpec {
                    optimizer: OptimizerKind::Rtr,
                    representatives: 2,
                    alternative_optimum_tolerance: -1e-9,
                })
            },
            "polish.alternative_optimum_tolerance must be finite and not negative",
        ),
    ];
    check_cases(gage_request, cases);

    // The non-refusing variants of the fields the cases above refuse.
    let mut accepted = gage_request();
    accepted.box_policy = BoxPolicy::Resample { max_redraws: 1 };
    accepted.coordinates[0].scale = Some(0.25);
    accepted.coordinates[1].range = CoordinateRange::chart_offset(-1.0, 1.0);
    accepted.inventory.as_mut().unwrap().value_quantile = 1.0;
    accepted.stops.as_mut().unwrap().flat_resolution = 0.0;
    accepted.polish = Some(PolishSpec {
        optimizer: OptimizerKind::Rtr,
        representatives: 1,
        alternative_optimum_tolerance: 0.0,
    });
    accepted
        .validate()
        .expect("the boundary values are accepted");
}

#[test]
fn the_gage_refusals_name_their_field() {
    let cases: &[Case] = &[
        (
            "population",
            |r| gage_mut(r).population = 1,
            "gage.population must be at least 2",
        ),
        (
            "elite zero",
            |r| gage_mut(r).elite_fraction = 0.0,
            "gage.elite_fraction must be in (0, 1], got 0",
        ),
        (
            "elite above one",
            |r| gage_mut(r).elite_fraction = 1.01,
            "gage.elite_fraction must be in (0, 1], got 1.01",
        ),
        (
            "parents",
            |r| gage_mut(r).max_parents = 1,
            "gage.max_parents must be at least 2",
        ),
        (
            "archive",
            |r| gage_mut(r).archive_size = 0,
            "gage.archive_size must be at least 1",
        ),
        (
            "split",
            |r| gage_mut(r).crossover = Crossover::FixedFraction { split: 1.5 },
            "gage.crossover.split must be in [0, 1], got 1.5",
        ),
        (
            "mutation",
            |r| {
                gage_mut(r).mutation = Mutation::RandomReset {
                    per_gene_probability: -0.1,
                }
            },
            "gage.mutation.per_gene_probability must be in [0, 1], got -0.1",
        ),
        (
            // 4 immigrants + 2 reinserted + 2 seeded + 2 centroids = 10 injections.
            "no room",
            |r| gage_mut(r).population = 10,
            "gage's operators can inject 10 candidates into one generation of 10",
        ),
        (
            "diversity sample",
            |r| {
                gage_mut(r)
                    .engineering
                    .diversity_selection
                    .as_mut()
                    .unwrap()
                    .sample = 0
            },
            "diversity_selection.sample must be at least 1",
        ),
        (
            "prototype temperature",
            |r| {
                gage_mut(r)
                    .engineering
                    .diversity_selection
                    .as_mut()
                    .unwrap()
                    .rule = DiversityRule::PrototypeProduct { temperature: 0.0 }
            },
            "diversity_selection.rule.temperature must be finite and positive",
        ),
        (
            "sharing temperature",
            |r| {
                gage_mut(r)
                    .engineering
                    .diversity_selection
                    .as_mut()
                    .unwrap()
                    .rule = DiversityRule::Sharing {
                    temperature: f64::INFINITY,
                    niche_radius: 1.0,
                    alpha: 1.0,
                }
            },
            "diversity_selection.rule.temperature must be finite and positive",
        ),
        (
            "sharing radius",
            |r| {
                gage_mut(r)
                    .engineering
                    .diversity_selection
                    .as_mut()
                    .unwrap()
                    .rule = DiversityRule::Sharing {
                    temperature: 1.0,
                    niche_radius: -1.0,
                    alpha: 1.0,
                }
            },
            "diversity_selection.rule.niche_radius must be finite and positive",
        ),
        (
            "sharing alpha",
            |r| {
                gage_mut(r)
                    .engineering
                    .diversity_selection
                    .as_mut()
                    .unwrap()
                    .rule = DiversityRule::Sharing {
                    temperature: 1.0,
                    niche_radius: 1.0,
                    alpha: 0.0,
                }
            },
            "diversity_selection.rule.alpha must be finite and positive",
        ),
        (
            "immigrants",
            |r| {
                gage_mut(r)
                    .engineering
                    .random_immigrants
                    .as_mut()
                    .unwrap()
                    .per_generation = 0
            },
            "random_immigrants.per_generation must be at least 1",
        ),
        (
            "reinsertion copies",
            |r| {
                gage_mut(r)
                    .engineering
                    .archive_reinsertion
                    .as_mut()
                    .unwrap()
                    .copies = 0
            },
            "archive_reinsertion.copies must be at least 1",
        ),
        (
            "reinsertion trigger",
            |r| {
                let reinsertion = gage_mut(r)
                    .engineering
                    .archive_reinsertion
                    .as_mut()
                    .unwrap();
                reinsertion.every_generations = 0;
                reinsertion.on_regression = false;
            },
            "archive_reinsertion has no trigger (every_generations 0 and on_regression false)",
        ),
        (
            "reinsertion beyond the archive",
            |r| {
                let spec = gage_mut(r);
                spec.archive_size = 1;
                spec.engineering
                    .archive_reinsertion
                    .as_mut()
                    .unwrap()
                    .source = ArchiveSource::ArchiveTop;
            },
            "archive_reinsertion takes the archive's top 2 but the archive keeps 1",
        ),
        (
            "seed injected nowhere",
            |r| gage_mut(r).engineering.seeded_injection[0].copies = 0,
            "the seed near (3, 2) is injected nowhere (copies 0, generations [0, 3])",
        ),
        (
            "seed in no generation",
            |r| {
                gage_mut(r).engineering.seeded_injection[0]
                    .generations
                    .clear()
            },
            "the seed near (3, 2) is injected nowhere (copies 2, generations [])",
        ),
        (
            "seed without values",
            |r| {
                gage_mut(r).engineering.seeded_injection[0]
                    .seed
                    .values
                    .clear()
            },
            "the seed near (3, 2) has no values",
        ),
        (
            "centroids",
            |r| {
                gage_mut(r)
                    .engineering
                    .centroid_injection
                    .as_mut()
                    .unwrap()
                    .per_generation = 0
            },
            "centroid_injection.per_generation must be at least 1",
        ),
        (
            "centroid range unordered",
            |r| {
                gage_mut(r)
                    .engineering
                    .centroid_injection
                    .as_mut()
                    .unwrap()
                    .temperature_range = [2.0, 0.5]
            },
            "centroid_injection.temperature_range must be finite, positive and ordered, got [2, \
             0.5]",
        ),
        (
            "centroid range at zero",
            |r| {
                gage_mut(r)
                    .engineering
                    .centroid_injection
                    .as_mut()
                    .unwrap()
                    .temperature_range = [0.0, 0.5]
            },
            "centroid_injection.temperature_range must be finite",
        ),
        (
            "spread fraction",
            |r| {
                gage_mut(r)
                    .engineering
                    .spread_adaptive_mutation
                    .as_mut()
                    .unwrap()
                    .after_budget_fraction = 2.0
            },
            "spread_adaptive_mutation.after_budget_fraction must be in [0, 1], got 2",
        ),
        (
            "spread multiplier",
            |r| {
                gage_mut(r)
                    .engineering
                    .spread_adaptive_mutation
                    .as_mut()
                    .unwrap()
                    .multiplier = 0.0
            },
            "spread_adaptive_mutation.multiplier must be finite and positive",
        ),
        (
            "pilot without runs",
            |r| {
                gage_mut(r).engineering.pilot_runs = Some(PilotRuns {
                    runs: 0,
                    population: 10,
                    generations: 5,
                })
            },
            "pilot_runs needs at least one run of at least one generation of at least two \
             candidates, got 0 runs of 5 generations of 10",
        ),
        (
            "pilot of one candidate",
            |r| {
                gage_mut(r).engineering.pilot_runs = Some(PilotRuns {
                    runs: 2,
                    population: 1,
                    generations: 5,
                })
            },
            "got 2 runs of 5 generations of 1",
        ),
        (
            "pilot without generations",
            |r| {
                gage_mut(r).engineering.pilot_runs = Some(PilotRuns {
                    runs: 2,
                    population: 10,
                    generations: 0,
                })
            },
            "got 2 runs of 0 generations of 10",
        ),
        (
            // 4 runs * 20 candidates * 50 generations = 4000, the whole budget.
            "pilot takes the budget",
            |r| {
                gage_mut(r).engineering.pilot_runs = Some(PilotRuns {
                    runs: 4,
                    population: 20,
                    generations: 50,
                })
            },
            "pilot runs take 4000 of the budget's 4000 evaluations and leave none for the search",
        ),
    ];
    check_cases(gage_request, cases);

    // One fewer injection than the population, a pilot one evaluation short of the budget, a
    // reinsertion from the archive's top exactly its size, and a sharing rule are accepted.
    let mut accepted = gage_request();
    let spec = gage_mut(&mut accepted);
    spec.population = 11;
    spec.archive_size = 2;
    spec.engineering
        .archive_reinsertion
        .as_mut()
        .unwrap()
        .source = ArchiveSource::ArchiveTop;
    spec.engineering.diversity_selection.as_mut().unwrap().rule = DiversityRule::Sharing {
        temperature: 1.0,
        niche_radius: 0.5,
        alpha: 2.0,
    };
    spec.engineering.pilot_runs = Some(PilotRuns {
        runs: 1,
        population: 3999,
        generations: 1,
    });
    accepted
        .validate()
        .expect("the boundary values are accepted");
}

#[test]
fn the_cma_es_refusals_name_their_field() {
    let cases: &[Case] = &[
        (
            "cma without stops",
            |r| r.stops = None,
            "cma_es needs its stop tests; declare `stops`",
        ),
        (
            "population",
            |r| cma_mut(r).population = Some(1),
            "cma_es.population must be at least 2",
        ),
        (
            "initial step",
            |r| cma_mut(r).initial_step = 0.0,
            "cma_es.initial_step must be finite and positive, got 0",
        ),
        (
            "c_sigma",
            |r| {
                cma_mut(r).constants = Some(CmaConstantOverrides {
                    c_sigma: Some(1.0),
                    ..Default::default()
                })
            },
            "cma_es constant c_sigma must be in (0, 1), got 1",
        ),
        (
            "c_c",
            |r| {
                cma_mut(r).constants = Some(CmaConstantOverrides {
                    c_c: Some(0.0),
                    ..Default::default()
                })
            },
            "cma_es constant c_c must be in (0, 1), got 0",
        ),
        (
            "c_1",
            |r| {
                cma_mut(r).constants = Some(CmaConstantOverrides {
                    c_1: Some(-0.5),
                    ..Default::default()
                })
            },
            "cma_es constant c_1 must be in (0, 1), got -0.5",
        ),
        (
            "c_mu",
            |r| {
                cma_mut(r).constants = Some(CmaConstantOverrides {
                    c_mu: Some(f64::NAN),
                    ..Default::default()
                })
            },
            "cma_es constant c_mu must be in (0, 1)",
        ),
        (
            "d_sigma",
            |r| {
                cma_mut(r).constants = Some(CmaConstantOverrides {
                    d_sigma: Some(-2.0),
                    ..Default::default()
                })
            },
            "cma_es constant d_sigma must be finite and positive, got -2",
        ),
        (
            "mu",
            |r| {
                cma_mut(r).constants = Some(CmaConstantOverrides {
                    mu: Some(0),
                    ..Default::default()
                })
            },
            "cma_es constant mu must be at least 1",
        ),
        (
            "reinsertion trigger",
            |r| {
                cma_mut(r).injection.archive_reinsertion = Some(CmaArchiveReinsertion {
                    every_generations: 0,
                    on_regression: false,
                })
            },
            "cma_es archive reinsertion has no trigger",
        ),
        (
            "seed injected nowhere",
            |r| {
                cma_mut(r).injection.seeded = vec![SeedInjection {
                    seed: seed("cma seed", 1.0, 1.0),
                    generations: vec![2],
                    copies: 0,
                }]
            },
            "the seed cma seed is injected nowhere (copies 0, generations [2])",
        ),
    ];
    check_cases(cma_request, cases);

    let mut accepted = cma_request();
    let spec = cma_mut(&mut accepted);
    spec.population = Some(2);
    spec.constants = Some(CmaConstantOverrides {
        mu: Some(1),
        c_sigma: Some(0.3),
        d_sigma: Some(1.5),
        c_c: Some(0.4),
        c_1: Some(0.01),
        c_mu: Some(0.02),
    });
    spec.injection = CmaInjection {
        archive_reinsertion: Some(CmaArchiveReinsertion {
            every_generations: 0,
            on_regression: true,
        }),
        seeded: vec![SeedInjection {
            seed: seed("cma seed", 1.0, 1.0),
            generations: vec![0],
            copies: 1,
        }],
        mean: true,
    };
    accepted
        .validate()
        .expect("every override inside its range is accepted");
}

#[test]
fn the_multistart_refusals_name_their_field() {
    let cases: &[Case] = &[
        (
            "stops",
            |r| r.stops = Some(stops()),
            "multistart has no stop tests (it ends when every start is scored); remove `stops`",
        ),
        (
            "no start",
            |r| {
                let spec = multistart_mut(r);
                spec.starts = 0;
                spec.include_package_start = false;
            },
            "multistart needs at least one start",
        ),
        (
            "radius",
            |r| multistart_mut(r).same_optimum_radius = 0.0,
            "multistart.same_optimum_radius must be finite and positive",
        ),
        (
            "budget",
            |r| r.budget.evaluations = 7,
            "multistart scores each of its 8 starts once, so its budget is 8 evaluations, got 7",
        ),
        (
            "inventory",
            |r| {
                r.inventory = Some(InventorySpec {
                    cluster_radius: 0.5,
                    value_quantile: 0.05,
                })
            },
            "builds no basin inventory; remove `inventory`",
        ),
        (
            "no polish",
            |r| r.polish = None,
            "multistart's local fits are its polish; declare `polish`",
        ),
        (
            "too many representatives",
            |r| r.polish.as_mut().unwrap().representatives = 9,
            "multistart has 8 starts, so polish.representatives can be at most 8, got 9",
        ),
    ];
    check_cases(multistart_request, cases);

    // Without the package start the total is the Sobol' count alone.
    let mut accepted = multistart_request();
    multistart_mut(&mut accepted).include_package_start = false;
    accepted.budget.evaluations = 7;
    accepted.polish.as_mut().unwrap().representatives = 7;
    accepted
        .validate()
        .expect("seven Sobol' starts and seven fits");
}
