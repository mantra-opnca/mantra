//! The proposal engine against its independent oracle (`mantra-reference`'s
//! `effect_discovery.rs`) and against planted truths.

use mantra_effect_discovery::library::{CompiledLibrary, Design};
use mantra_effect_discovery::solve::{fit_support, path, scales, settings, Regression};
use mantra_effect_discovery::*;
use mantra_reference::effect_discovery as oracle;
use mantra_types::math::ln;

/// A small deterministic stream; the tests need spread, not randomness.
struct Stream(u64);

impl Stream {
    fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
}

fn numeric(id: &str) -> InputDeclaration {
    InputDeclaration {
        id: id.into(),
        provenance: InputProvenance::BaselineCovariate {
            covariate: id.into(),
        },
        unit: "1".into(),
        domain: InputKind::Numeric {
            lower: Some(0.0),
            upper: None,
        },
    }
}

fn samples_of(inputs: Vec<InputDeclaration>, rows: Vec<SampleRow>) -> EffectSamples {
    EffectSamples {
        schema_version: SAMPLES_SCHEMA.into(),
        target: Target {
            individual_parameter: "EFF_i".into(),
            scope: SlotScope::Continuous,
            chart: TargetChart::Log,
            unit: "1".into(),
            constant: ConstantTreatment::Absorbed,
        },
        inputs,
        resampling_unit: "subject".into(),
        teacher: Teacher {
            kind: "analytic".into(),
            model_hash: "none".into(),
            fit_digest: "none".into(),
            events_digest: "none".into(),
            latent: LatentTreatment::Typical,
            cross_fitting: None,
        },
        rows,
        failed_units: Vec::new(),
    }
}

fn row(unit: usize, inputs: &[f64], output: f64) -> SampleRow {
    SampleRow {
        unit: format!("s{unit:03}"),
        context: RowContext::SubjectBaseline,
        inputs: inputs
            .iter()
            .map(|&value| InputValue::Value { value })
            .collect(),
        output: Output::Value { value: output },
        weight: None,
        fold: None,
        teacher_sd: None,
    }
}

/// Weight in (40, 110) and renal function in (20, 130), `n` subjects, the output `f(wt, crcl)`.
fn two_inputs(n: usize, seed: u64, f: impl Fn(f64, f64) -> f64) -> EffectSamples {
    let mut stream = Stream(seed);
    let rows = (0..n)
        .map(|i| {
            let wt = 40.0 + 70.0 * stream.uniform();
            let crcl = 20.0 + 110.0 * stream.uniform();
            row(i, &[wt, crcl], f(wt, crcl))
        })
        .collect();
    samples_of(vec![numeric("WT"), numeric("CRCL")], rows)
}

fn library_input(input: &str, reference: f64, scale: f64, terms: Vec<TermSpec>) -> LibraryInput {
    LibraryInput {
        input: input.into(),
        reference: Some(reference),
        scale: Some(scale),
        reference_level: None,
        terms,
    }
}

fn request(inputs: Vec<LibraryInput>, solvers: Vec<SolverSpec>) -> ProposalRequest {
    ProposalRequest {
        schema_version: REQUEST_SCHEMA.into(),
        library: Library {
            inputs,
            interactions: Vec::new(),
            heredity: None,
            collinearity: 0.999,
        },
        rows: RowSelection::Observed,
        column_scale: ColumnScale::PerColumnSd,
        weights: Weights::None,
        solvers,
        complexity: ComplexityRule::OneSe { folds: 5, seed: 11 },
        resampling: Resampling {
            resamples: 20,
            seed: 5,
            retain_min_frequency: 0.2,
            max_proposals: 4,
        },
        split: None,
        coefficient_prefix: "XI".into(),
    }
}

fn stlsq() -> SolverSpec {
    SolverSpec::Stlsq {
        thresholds: vec![0.005, 0.02, 0.05, 0.1, 0.2, 0.4],
        ridge: 1e-8,
        max_iterations: 50,
    }
}

fn lasso() -> SolverSpec {
    SolverSpec::Lasso {
        lambdas: 25,
        min_ratio: 1e-3,
        max_iterations: 200,
    }
}

fn standard_library() -> Vec<LibraryInput> {
    vec![
        library_input(
            "WT",
            70.0,
            20.0,
            vec![
                TermSpec::Log,
                TermSpec::Linear {
                    chart: InputChart::Identity,
                },
                TermSpec::Power { p: 2.0 },
            ],
        ),
        library_input(
            "CRCL",
            80.0,
            30.0,
            vec![
                TermSpec::Log,
                TermSpec::Saturating { kappa: 0.5 },
                TermSpec::Sqrt,
            ],
        ),
    ]
}

fn close(a: f64, b: f64, tolerance: f64) {
    assert!(
        (a - b).abs() <= tolerance * (1.0 + b.abs()),
        "{a} against {b}"
    );
}

#[test]
fn the_unpenalized_fit_the_thresholded_support_and_the_lasso_path_agree_with_the_oracle() {
    let mut stream = Stream(99);
    let mut samples = two_inputs(60, 3, |wt, crcl| {
        0.75 * ln(wt / 70.0) + 0.4 * ((crcl / 80.0).sqrt() - 1.0)
    });
    for r in &mut samples.rows {
        if let Output::Value { value } = &mut r.output {
            *value += 0.05 * (stream.uniform() - 0.5);
        }
        r.weight = Some(0.5 + stream.uniform());
    }
    let mut req = request(standard_library(), vec![stlsq(), lasso()]);
    req.weights = Weights::Declared;
    let library = CompiledLibrary::build(&samples.inputs, &req).unwrap();
    let design = Design::build(&samples, &library, &req, None).unwrap();
    let active = design.active();
    assert_eq!(active.len(), 6, "no term of this library repeats another");
    let reg = Regression {
        columns: &design.columns,
        y: &design.y,
        weights: &design.weights,
        teacher_variance: &design.teacher_variance,
        active: &active,
    };
    let rows: Vec<usize> = (0..design.rows.len()).collect();
    let scale = scales(&reg, &rows, ColumnScale::PerColumnSd).unwrap();
    let columns: Vec<&[f64]> = design.columns.iter().map(Vec::as_slice).collect();

    // The unpenalized fit of a support.
    let support = [0usize, 2, 5];
    let fit = fit_support(&reg, &rows, &support, &scale).unwrap();
    let picked: Vec<&[f64]> = support.iter().map(|&k| columns[k]).collect();
    let (constant, coefficients, rss) =
        oracle::least_squares(&picked, &design.y, &design.weights).unwrap();
    close(fit.intercept, constant, 1e-9);
    for (a, b) in fit.coefficients.iter().zip(&coefficients) {
        close(*a, *b, 1e-9);
    }
    close(fit.weighted_rss, rss, 1e-9);

    // Each threshold's support.
    let grid = settings(&req.solvers[0], &reg, &rows, &scale);
    let mut distinct = std::collections::BTreeSet::new();
    for point in path(&req.solvers[0], &reg, &rows, &scale, &library, &grid) {
        let expected = oracle::stlsq(
            &columns,
            &design.y,
            &design.weights,
            true,
            point.setting,
            1e-8,
            50,
        );
        assert_eq!(
            point.support.clone().ok(),
            expected,
            "threshold {}",
            point.setting
        );
        distinct.insert(point.support.unwrap());
    }
    assert!(
        distinct.len() >= 3,
        "the thresholds must tell supports apart"
    );

    // The LASSO path: the grid's top is the oracle's largest penalty, and each support is the
    // oracle solution's.
    let grid = settings(&req.solvers[1], &reg, &rows, &scale);
    close(
        grid[0],
        oracle::lasso_largest_penalty(&columns, &design.y, &design.weights, true),
        1e-12,
    );
    let mut sizes = std::collections::BTreeSet::new();
    for point in path(&req.solvers[1], &reg, &rows, &scale, &library, &grid) {
        let b = oracle::lasso(&columns, &design.y, &design.weights, true, point.setting);
        // A coefficient the oracle holds at rounding is on neither side of the support.
        let certain: Vec<usize> = (0..b.len()).filter(|&k| b[k].abs() > 1e-9).collect();
        let possible: Vec<usize> = (0..b.len()).filter(|&k| b[k] != 0.0).collect();
        let support = point.support.unwrap();
        assert!(
            certain.iter().all(|k| support.contains(k))
                && support.iter().all(|k| possible.contains(k)),
            "penalty {}: {support:?} against the oracle's {possible:?}",
            point.setting
        );
        sizes.insert(support.len());
    }
    assert!(
        sizes.len() >= 3,
        "the path must pass through several support sizes"
    );
}

/// A maturation on a log chart is the logarithm of a saturating factor. A library that offers
/// only the saturating factor itself does not hold it; one that offers its logarithm does, with
/// the factor's exponent as the coefficient.
#[test]
fn a_planted_maturation_is_recovered_as_a_log_saturating_term_and_not_by_a_saturating_one() {
    let truth = |wt: f64, crcl: f64| {
        let x = crcl / 80.0;
        0.75 * ln(wt / 70.0) + 1.5 * ln(x * 1.25 / (0.25 + x))
    };
    let samples = two_inputs(80, 7, truth);
    let library = |maturation: TermSpec| {
        vec![
            library_input(
                "WT",
                70.0,
                20.0,
                vec![TermSpec::Log, TermSpec::Power { p: 2.0 }],
            ),
            library_input("CRCL", 80.0, 30.0, vec![TermSpec::Log, maturation]),
        ]
    };
    let with = propose(
        &samples,
        &request(
            library(TermSpec::LogSaturating { kappa: 0.25 }),
            vec![stlsq(), lasso()],
        ),
        Some(2),
    )
    .unwrap();
    for solver in &with.solvers {
        assert_eq!(
            solver.selected,
            ["WT:log", "CRCL:log_saturating(0.25)"],
            "{}",
            solver.solver
        );
    }
    let first = &with.proposals[0];
    close(first.coefficients[0].value, 0.75, 1e-9);
    close(first.coefficients[1].value, 1.5, 1e-9);
    assert!(first.approximation.fitted.rmse < 1e-10);
    let without = propose(
        &samples,
        &request(
            library(TermSpec::Saturating { kappa: 0.25 }),
            vec![stlsq(), lasso()],
        ),
        Some(2),
    )
    .unwrap();
    assert!(without
        .proposals
        .iter()
        .all(|p| p.approximation.fitted.rmse > 1e-3));
}

#[test]
fn a_planted_support_is_recovered_by_both_solvers_and_its_coefficients_are_unpenalized() {
    let samples = two_inputs(80, 7, |wt, crcl| {
        0.75 * ln(wt / 70.0) + 1.2 * (crcl / 80.0 / (0.5 + crcl / 80.0) - 1.0 / 1.5)
    });
    let proposal = propose(
        &samples,
        &request(standard_library(), vec![stlsq(), lasso()]),
        Some(2),
    )
    .unwrap();
    for solver in &proposal.solvers {
        assert_eq!(
            solver.selected,
            ["WT:log", "CRCL:saturating(0.5)"],
            "{}",
            solver.solver
        );
        assert_eq!(solver.stability.planned, 20);
        assert_eq!(solver.stability.completed, 20);
    }
    let first = &proposal.proposals[0];
    assert_eq!(first.sources.len(), 2, "both solvers selected it");
    // A LASSO coefficient would be shrunk; the reported one is the least-squares one.
    close(first.coefficients[0].value, 0.75, 1e-9);
    close(first.coefficients[1].value, 1.2, 1e-9);
    assert!(first.approximation.fitted.rmse < 1e-10);
    assert_eq!(
        first.constant_parameter, None,
        "the slot absorbs the constant"
    );
    assert_eq!(
        first.expression_text.as_deref(),
        Some("exp(XI_1 * log(WT / 70.0) + XI_2 * (CRCL / 80.0 / (0.5 + CRCL / 80.0) - 0.6666666666666666))")
    );
    assert_eq!(proposal.label, ProposalLabel::Exploratory);
    assert_eq!(proposal.method, "SINDy-style sparse symbolic regression");
    assert_eq!(proposal.surrogate, "SparseLibraryLeastSquares");
}

#[test]
fn a_null_function_selects_the_constant_alone() {
    let mut stream = Stream(4);
    let mut samples = two_inputs(80, 8, |_, _| 0.0);
    for r in &mut samples.rows {
        r.output = Output::Value {
            value: 0.02 * (stream.uniform() - 0.5),
        };
    }
    let proposal = propose(
        &samples,
        &request(standard_library(), vec![stlsq(), lasso()]),
        None,
    )
    .unwrap();
    for solver in &proposal.solvers {
        assert!(
            solver.selected.is_empty(),
            "{}: {:?}",
            solver.solver,
            solver.selected
        );
    }
    assert_eq!(
        proposal.proposals[0].expression_text.as_deref(),
        Some("exp(0.0)")
    );
}

#[test]
fn a_change_of_units_leaves_the_search_unchanged() {
    let f = |wt: f64, crcl: f64| 0.75 * ln(wt / 70.0) + 0.3 * ((crcl - 80.0) / 30.0);
    let mut noisy = two_inputs(70, 21, f);
    let mut stream = Stream(2);
    for r in &mut noisy.rows {
        if let Output::Value { value } = &mut r.output {
            *value += 0.1 * (stream.uniform() - 0.5);
        }
    }
    // Weight in grams, renal function in a unit 0.06 as large: values, references and scales
    // move together.
    let mut rescaled = noisy.clone();
    for r in &mut rescaled.rows {
        for (value, factor) in r.inputs.iter_mut().zip([1000.0, 0.06]) {
            if let InputValue::Value { value } = value {
                *value *= factor;
            }
        }
    }
    let mut library = standard_library();
    let base = propose(
        &noisy,
        &request(library.clone(), vec![stlsq(), lasso()]),
        None,
    )
    .unwrap();
    for (entry, factor) in library.iter_mut().zip([1000.0, 0.06]) {
        entry.reference = entry.reference.map(|r| r * factor);
        entry.scale = entry.scale.map(|s| s * factor);
    }
    let moved = propose(&rescaled, &request(library, vec![stlsq(), lasso()]), None).unwrap();
    for (a, b) in base.solvers.iter().zip(&moved.solvers) {
        assert_eq!(a.selected, b.selected);
        assert_eq!(
            a.stability
                .supports
                .iter()
                .map(|s| (&s.terms, s.frequency))
                .collect::<Vec<_>>(),
            b.stability
                .supports
                .iter()
                .map(|s| (&s.terms, s.frequency))
                .collect::<Vec<_>>()
        );
    }
    for (a, b) in base.proposals.iter().zip(&moved.proposals) {
        assert_eq!(a.terms, b.terms);
        for (x, y) in a.coefficients.iter().zip(&b.coefficients) {
            close(x.value, y.value, 1e-10);
        }
    }
}

#[test]
fn collinear_terms_are_one_class_and_a_repeated_column_is_searched_once() {
    // `log` and `linear` on the log chart are the same function; `power(0.01)` is nearly it.
    let samples = two_inputs(60, 13, |wt, _| 0.75 * ln(wt / 70.0));
    let library = vec![
        library_input(
            "WT",
            70.0,
            20.0,
            vec![
                TermSpec::Log,
                TermSpec::Linear {
                    chart: InputChart::Log,
                },
                TermSpec::Power { p: 0.01 },
            ],
        ),
        library_input("CRCL", 80.0, 30.0, vec![TermSpec::Log]),
    ];
    let proposal = propose(&samples, &request(library, vec![stlsq()]), None).unwrap();
    let classes: Vec<usize> = proposal.library.iter().map(|t| t.class).collect();
    assert_eq!(classes, [0, 0, 0, 3]);
    let stability = &proposal.solvers[0].stability;
    let weight_class = stability
        .class_frequency
        .iter()
        .find(|c| c.class == 0)
        .unwrap();
    assert_eq!(weight_class.members.len(), 3);
    assert!(weight_class.frequency >= 0.95, "{}", weight_class.frequency);
    // `linear_log` repeats `log` and is named beside it, never searched; the irrelevant input's
    // class is not selected.
    assert_eq!(proposal.library[1].duplicate_of.as_deref(), Some("WT:log"));
    assert_eq!(proposal.library[2].duplicate_of, None);
    assert!(stability.term_frequency[1] == 0.0);
    assert_eq!(proposal.proposals[0].terms, ["WT:log"]);
    assert_eq!(proposal.proposals[0].classes, [0]);
    assert!(proposal.unfitted_supports.is_empty());
}

#[test]
fn an_interaction_needs_its_parents_under_strong_heredity() {
    let f = |wt: f64, crcl: f64| 0.8 * ln(wt / 70.0) * ln(crcl / 80.0);
    let samples = two_inputs(80, 17, f);
    let library = vec![
        library_input("WT", 70.0, 20.0, vec![TermSpec::Log]),
        library_input("CRCL", 80.0, 30.0, vec![TermSpec::Log]),
    ];
    let mut req = request(library, vec![stlsq()]);
    req.library.interactions = vec![InteractionSpec {
        left: "WT:log".into(),
        right: "CRCL:log".into(),
    }];
    // No heredity rule is a refusal, not a default.
    let refusal = propose(&samples, &req, None).unwrap_err().to_string();
    assert!(refusal.contains("no heredity rule"), "{refusal}");

    req.library.heredity = Some(Heredity::None);
    let free = propose(&samples, &req, None).unwrap();
    assert_eq!(free.solvers[0].selected, ["WT:log*CRCL:log"]);

    req.library.heredity = Some(Heredity::Strong);
    let strong = propose(&samples, &req, None).unwrap();
    let selected = &strong.solvers[0].selected;
    assert!(
        selected.is_empty() || selected.len() == 3,
        "an interaction without both parents was selected: {selected:?}"
    );
    for entry in &strong.solvers[0].path {
        let terms = entry.terms.as_ref().unwrap();
        if terms.iter().any(|t| t.contains('*')) {
            assert_eq!(terms.len(), 3, "{terms:?}");
        }
    }
}

#[test]
fn a_row_in_a_state_is_counted_by_reason_and_never_fitted() {
    let mut samples = two_inputs(60, 23, |wt, _| 0.75 * ln(wt / 70.0));
    samples.rows[0].inputs[1] = InputValue::State {
        state: RowState::MissingInput,
        reason: "CRCL was not measured".into(),
    };
    samples.rows[1].output = Output::State {
        state: RowState::UnavailableContext,
        reason: "the fold's teacher fit did not converge".into(),
    };
    samples.rows[2].output = Output::State {
        state: RowState::UnavailableContext,
        reason: "the fold's teacher fit did not converge".into(),
    };
    // A zero weight is inside the declared bounds and outside the log term's domain.
    samples.rows[3].inputs[0] = InputValue::Value { value: 0.0 };
    let proposal = propose(&samples, &request(standard_library(), vec![stlsq()]), None).unwrap();
    assert_eq!(proposal.rows.total, 60);
    assert_eq!(proposal.rows.fitted, 56);
    assert_eq!(proposal.rows.excluded["missing_input"], 1);
    assert_eq!(proposal.rows.excluded["unavailable_context"], 2);
    assert_eq!(proposal.rows.excluded["out_of_bounds:WT:log"], 1);

    // A number standing for a missing value is refused.
    samples.rows[4].inputs[0] = InputValue::Value { value: f64::NAN };
    let refusal = propose(&samples, &request(standard_library(), vec![stlsq()]), None)
        .unwrap_err()
        .to_string();
    assert!(refusal.contains("a missing value is a state"), "{refusal}");
}

#[test]
fn a_failed_resample_stays_in_the_denominator() {
    // One unit alone carries the level `B`: a resample without it has a constant column.
    let mut samples = two_inputs(12, 31, |wt, _| 0.75 * ln(wt / 70.0));
    samples.inputs.push(InputDeclaration {
        id: "SITE".into(),
        provenance: InputProvenance::BaselineCovariate {
            covariate: "SITE".into(),
        },
        unit: "1".into(),
        domain: InputKind::Categorical {
            levels: vec!["A".into(), "B".into()],
        },
    });
    for (k, r) in samples.rows.iter_mut().enumerate() {
        r.inputs.push(InputValue::Level {
            level: if k == 0 { "B" } else { "A" }.into(),
        });
    }
    let mut library = vec![library_input("WT", 70.0, 20.0, vec![TermSpec::Log])];
    library.push(LibraryInput {
        input: "SITE".into(),
        reference: None,
        scale: None,
        reference_level: Some("A".into()),
        terms: vec![TermSpec::Contrasts],
    });
    let mut req = request(library, vec![stlsq()]);
    req.complexity = ComplexityRule::Bic;
    req.resampling.resamples = 40;
    let proposal = propose(&samples, &req, None).unwrap();
    let stability = &proposal.solvers[0].stability;
    assert_eq!(stability.planned, 40);
    assert!(
        !stability.failed.is_empty(),
        "some resample must miss the unit"
    );
    assert_eq!(stability.completed + stability.failed.len(), 40);
    assert!(stability.failed[0]
        .reason
        .contains("constant over the rows"));
    let total: f64 = stability.supports.iter().map(|s| s.frequency).sum();
    close(total, stability.completed as f64 / 40.0, 1e-12);
}

#[test]
fn the_document_is_the_same_at_any_thread_count() {
    let mut stream = Stream(41);
    let mut samples = two_inputs(50, 37, |wt, crcl| {
        0.75 * ln(wt / 70.0) + 0.4 * ((crcl / 80.0).sqrt() - 1.0)
    });
    for r in &mut samples.rows {
        if let Output::Value { value } = &mut r.output {
            *value += 0.2 * (stream.uniform() - 0.5);
        }
    }
    let req = request(standard_library(), vec![stlsq(), lasso()]);
    let documents: Vec<String> = [1, 2, 8]
        .iter()
        .map(|&threads| {
            serde_json::to_string(&propose(&samples, &req, Some(threads)).unwrap()).unwrap()
        })
        .collect();
    assert_eq!(documents[0], documents[1]);
    assert_eq!(documents[0], documents[2]);
}

#[test]
fn a_declared_split_reads_the_discovery_units_alone() {
    let samples = two_inputs(60, 43, |wt, _| 0.75 * ln(wt / 70.0));
    let mut req = request(standard_library(), vec![stlsq()]);
    req.split = Some(Split {
        discovery_fraction: 0.5,
        seed: 3,
    });
    let proposal = propose(&samples, &req, None).unwrap();
    assert_eq!(proposal.label, ProposalLabel::DiscoverySplit);
    assert_eq!(proposal.rows.fitted, 30);
    assert_eq!(proposal.rows.excluded["confirmation_unit"], 30);
    assert_eq!(proposal.rows.confirmation_units.as_ref().unwrap().len(), 30);

    // A design point is evaluated and is no unit of the split.
    let mut with_design = samples.clone();
    let mut point = row(999, &[70.0, 80.0], 0.0);
    point.context = RowContext::DesignPoint { index: 0 };
    with_design.rows.push(point);
    let proposal = propose(&with_design, &req, None).unwrap();
    assert_eq!(proposal.rows.confirmation_units.as_ref().unwrap().len(), 30);
    assert_eq!((proposal.rows.fitted, proposal.rows.evaluated), (30, 1));
}

#[test]
fn a_prediction_input_is_proposed_over_and_refused_at_lowering() {
    let mut samples = two_inputs(60, 47, |wt, _| 0.75 * ln(wt / 70.0));
    samples.inputs[0].provenance = InputProvenance::Prediction {
        endpoint: "conc".into(),
    };
    let proposal = propose(&samples, &request(standard_library(), vec![stlsq()]), None).unwrap();
    let first = &proposal.proposals[0];
    assert_eq!(first.terms, ["WT:log"]);
    assert!(first.expression.is_none());
    assert!(first
        .lowering_refusal
        .as_ref()
        .unwrap()
        .contains("no slot expression of the grammar reads a prediction"));
}

#[test]
fn design_points_are_evaluated_apart_inside_and_outside_the_fitted_range() {
    // The truth is a square root; the library holds the log alone, which fits the observed range
    // closely and leaves it outside.
    let f = |wt: f64, _: f64| (wt / 70.0).sqrt() - 1.0;
    let mut samples = two_inputs(60, 53, f);
    for (index, wt) in [50.0, 70.0, 90.0, 5.0, 300.0].into_iter().enumerate() {
        let mut point = row(1000 + index, &[wt, 80.0], f(wt, 80.0));
        point.context = RowContext::DesignPoint { index };
        samples.rows.push(point);
    }
    let library = vec![library_input("WT", 70.0, 20.0, vec![TermSpec::Log])];
    let proposal = propose(&samples, &request(library, vec![stlsq()]), None).unwrap();
    assert_eq!(proposal.rows.fitted, 60);
    assert_eq!(proposal.rows.evaluated, 5);
    let approximation = &proposal.proposals[0].approximation;
    let inside = approximation.evaluated_inside.as_ref().unwrap();
    let outside = approximation.evaluated_outside.as_ref().unwrap();
    assert_eq!((inside.rows, outside.rows), (3, 2));
    assert!(
        outside.rmse > 5.0 * inside.rmse,
        "{} against {}",
        outside.rmse,
        inside.rmse
    );
}

#[test]
fn the_discrepancy_rule_takes_the_smallest_support_within_the_teachers_uncertainty() {
    // A null function seen through a teacher whose error has standard deviation 0.1.
    let mut stream = Stream(61);
    let mut samples = two_inputs(120, 59, |_, _| 0.0);
    for r in &mut samples.rows {
        r.output = Output::Value {
            value: 0.35 * (stream.uniform() - 0.5),
        };
        r.teacher_sd = Some(0.1);
    }
    let mut req = request(standard_library(), vec![stlsq(), lasso()]);
    req.complexity = ComplexityRule::TeacherDiscrepancy { factor: 1.5 };
    let proposal = propose(&samples, &req, None).unwrap();
    for solver in &proposal.solvers {
        assert!(solver.selected.is_empty(), "{:?}", solver.selected);
        assert!(solver.rule_met);
    }

    // A planted function: the constant alone is outside the teacher's uncertainty, the planted
    // term inside it, and nothing larger is taken.
    for r in &mut samples.rows {
        let InputValue::Value { value: wt } = r.inputs[0] else {
            panic!()
        };
        if let Output::Value { value } = &mut r.output {
            *value += 0.75 * ln(wt / 70.0);
        }
    }
    let planted = propose(&samples, &req, None).unwrap();
    for solver in &planted.solvers {
        assert!(solver.rule_met && !solver.selected.is_empty());
        assert!(
            solver.selected.iter().any(|label| label.starts_with("WT:")),
            "{}: {:?}",
            solver.solver,
            solver.selected
        );
    }
    // The LASSO path reaches the teacher's uncertainty with terms of weight alone, and the rule
    // stops there: the irrelevant input is not taken.
    let lasso_terms = &planted.solvers[1].selected;
    assert!(
        lasso_terms.len() <= 2 && lasso_terms.iter().all(|label| label.starts_with("WT:")),
        "{lasso_terms:?}"
    );

    // A teacher declared far more certain than it is: no support is that close, the closest is
    // taken, and the report says the rule was not met.
    for r in &mut samples.rows {
        r.teacher_sd = Some(1e-6);
    }
    let overconfident = propose(&samples, &req, None).unwrap();
    assert!(overconfident.solvers.iter().all(|s| !s.rule_met));

    // The rule cannot run on rows that carry no teacher uncertainty.
    samples.rows[3].teacher_sd = None;
    let refusal = propose(&samples, &req, None).unwrap_err().to_string();
    assert!(
        refusal.contains("need a teacher_sd on every fitted row"),
        "{refusal}"
    );
}

/// Weight and renal function move together in the subjects, so a support that loads one input's
/// effect onto the other is level with the true one on their rows; the design points, where the
/// inputs vary apart, tell the two apart (issue #378).
#[test]
fn the_design_rule_refuses_a_support_that_trades_one_input_for_the_other() {
    let mut stream = Stream(83);
    let truth = |crcl: f64| 0.6 * ln(crcl / 80.0);
    let mut rows: Vec<SampleRow> = (0..150)
        .map(|i| {
            let crcl = 40.0 + 80.0 * stream.uniform();
            // The weight is the renal function's own logarithm but for a small spread.
            let wt = 70.0 * (crcl / 80.0) * (1.0 + 0.04 * (stream.uniform() - 0.5));
            let mut r = row(i, &[wt, crcl], truth(crcl));
            r.teacher_sd = Some(0.02);
            r
        })
        .collect();
    let point = |index: usize, wt: f64, crcl: f64| {
        let mut r = row(0, &[wt, crcl], truth(crcl));
        r.unit = format!("design:{index}");
        r.context = RowContext::DesignPoint { index };
        r.teacher_sd = Some(0.03);
        r
    };
    for (index, (wt, crcl)) in [
        (70.0, 50.0),
        (70.0, 110.0),
        (45.0, 80.0),
        (100.0, 80.0),
        // Outside the fitted weights: never scored, whatever the teacher says there.
        (300.0, 80.0),
    ]
    .into_iter()
    .enumerate()
    {
        rows.push(point(index, wt, crcl));
    }
    // A teacher that is absurd outside the range must not move the choice.
    rows.last_mut().unwrap().output = Output::Value { value: 50.0 };
    let samples = samples_of(vec![numeric("WT"), numeric("CRCL")], rows);
    // The solver visits weight's logarithm alone first: the library offers it, and the true term.
    let library = vec![
        library_input("WT", 70.0, 30.0, vec![TermSpec::Log]),
        library_input("CRCL", 80.0, 40.0, vec![TermSpec::Log]),
    ];
    let mut req = request(library, vec![lasso()]);
    req.library.collinearity = 1.0;
    req.complexity = ComplexityRule::TeacherDiscrepancy { factor: 1.0 };
    let rows_only = propose(&samples, &req, None).unwrap();
    assert!(rows_only.design_score.is_none());
    assert!(rows_only.solvers[0]
        .path
        .iter()
        .all(|p| p.design_criterion.is_none()));

    req.complexity = ComplexityRule::TeacherDiscrepancyAtDesign {
        factor: 1.0,
        design_factor: 1.0,
    };
    let both = propose(&samples, &req, None).unwrap();
    let score = both.design_score.as_ref().unwrap();
    assert_eq!((score.points, score.outside_range), (4, 1));
    assert!((score.mean_teacher_variance - 0.0009).abs() < 1e-12);
    let solver = &both.solvers[0];
    assert!(solver.rule_met && solver.selected.contains(&"CRCL:log".to_string()));
    // Every entry's two scores are its own: the subjects' rows score as they do under the other
    // rule, and an entry is admitted only where both hold.
    for (a, b) in solver.path.iter().zip(&rows_only.solvers[0].path) {
        assert_eq!(a.criterion, b.criterion);
        if let (Some(rows), Some(design)) = (a.criterion, a.design_criterion) {
            assert_eq!(a.admissible, rows <= 0.0004 && design <= 0.0009);
        }
    }

    // Offered weight alone, the rows still accept it and the design points do not.
    req.library.inputs.pop();
    let wrong = propose(&samples, &req, None).unwrap();
    let solver = &wrong.solvers[0];
    assert!(!solver.rule_met);
    let entry = &solver.path[solver.chosen];
    assert!(entry.criterion.unwrap() <= 0.0004, "{entry:?}");
    assert!(entry.design_criterion.unwrap() > 0.009, "{entry:?}");
    req.complexity = ComplexityRule::TeacherDiscrepancy { factor: 1.0 };
    assert!(propose(&samples, &req, None).unwrap().solvers[0].rule_met);
}

#[test]
fn the_design_rule_refuses_samples_it_cannot_score() {
    let mut samples = two_inputs(60, 59, |wt, _| 0.75 * ln(wt / 70.0));
    for r in &mut samples.rows {
        r.teacher_sd = Some(0.1);
    }
    let mut req = request(standard_library(), vec![stlsq()]);
    req.complexity = ComplexityRule::TeacherDiscrepancyAtDesign {
        factor: 1.0,
        design_factor: 1.0,
    };
    let refusal = |samples: &EffectSamples, req: &ProposalRequest| {
        propose(samples, req, None).unwrap_err().to_string()
    };
    assert!(refusal(&samples, &req).contains("the samples have none"));
    let mut point = row(0, &[70.0, 80.0], 0.0);
    point.unit = "design:0".into();
    point.context = RowContext::DesignPoint { index: 0 };
    samples.rows.push(point);
    assert!(refusal(&samples, &req).contains("design:0 has none"));
    req.rows = RowSelection::All;
    assert!(refusal(&samples, &req).contains("declare rows: observed"));
    req.rows = RowSelection::Observed;
    req.complexity = ComplexityRule::TeacherDiscrepancyAtDesign {
        factor: 1.0,
        design_factor: 0.0,
    };
    assert!(refusal(&samples, &req).contains("positive design_factor"));
}

/// A support whose columns are nearly collinear keeps the digits its columns determine: the
/// Gram matrix alone squares their condition number and loses half of them.
#[test]
fn a_nearly_collinear_support_is_fitted_to_the_digits_its_columns_keep() {
    let n = 200;
    let x: Vec<f64> = (0..n).map(|i| (i as f64 / n as f64) * 2.0 - 1.0).collect();
    let nearly: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, v)| v + 4e-4 * mantra_types::math::sin(0.7 * i as f64))
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            0.3 + 1.5 * x[i] - 0.8 * nearly[i] + 0.05 * mantra_types::math::cos(1.3 * i as f64)
        })
        .collect();
    let columns = vec![x, nearly];
    let weights = vec![1.0; n];
    let teacher_variance = vec![f64::NAN; n];
    let active = [0usize, 1];
    let reg = Regression {
        columns: &columns,
        y: &y,
        weights: &weights,
        teacher_variance: &teacher_variance,
        active: &active,
    };
    let rows: Vec<usize> = (0..n).collect();
    let scale = scales(&reg, &rows, ColumnScale::PerColumnSd).unwrap();
    let fit = fit_support(&reg, &rows, &[0, 1], &scale).unwrap();
    let picked: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
    let (constant, coefficients, _) = oracle::least_squares(&picked, &y, &weights).unwrap();
    close(fit.intercept, constant, 1e-11);
    for (a, b) in fit.coefficients.iter().zip(&coefficients) {
        close(*a, *b, 1e-11);
    }
}
