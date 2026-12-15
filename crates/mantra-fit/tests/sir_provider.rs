//! Issue #108: the supported iterative SIR provider, exercised end to end on the checked-in
//! well-characterized #39 fixture (48 subjects, block CL/V IIV, converged fit). Every test targets
//! a plausible wrong implementation: ignoring inflation, dropping failed candidates, re-using
//! resamples with replacement under a capped policy, mis-normalized weights, or a resample that
//! cannot drive simulation one draw per replicate.

use mantra_data::{compile_events, load_event_document, SegmentedPopulation};
use mantra_engine::SimulationConfig;
use mantra_fit::{
    estimate_sir_uncertainty, simulate_population_with_uncertainty_report, DrawConstruction,
    FitResult, SirAdaptation, SirCandidateDisposition, SirMeasure, SirProposalSource,
    SirProposalWidthPolicy, SirReport, SirRequest, SirResampling, SirStage, SirStopping,
    UncertaintyProvider, UncertaintySimulationConfig,
};
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};

struct Fixture {
    package: ModelPackage,
    fit: FitResult,
    population: SegmentedPopulation,
}

fn fixture() -> Fixture {
    let package = load_model_package(include_bytes!(
        "../../../validation/geometric_uncertainty/fixtures/positive_initial.model.json"
    ))
    .unwrap()
    .package;
    let fit: FitResult = serde_json::from_slice(include_bytes!(
        "../../../validation/geometric_uncertainty/reports/positive_fit.json"
    ))
    .unwrap();
    let events = load_event_document(include_bytes!(
        "../../../validation/geometric_uncertainty/fixtures/population.events.json"
    ))
    .unwrap();
    let population = compile_events(&events.document.records).unwrap();
    Fixture {
        package,
        fit,
        population,
    }
}

fn small_request() -> SirRequest {
    SirRequest {
        schedule: vec![
            SirStage {
                candidates: 60,
                resamples: 20,
            },
            SirStage {
                candidates: 60,
                resamples: 30,
            },
        ],
        ..SirRequest::default()
    }
}

fn run(request: &SirRequest) -> SirReport {
    let f = fixture();
    estimate_sir_uncertainty(
        &f.package,
        &f.fit,
        &f.population,
        &RuntimePolicy::default(),
        request,
    )
    .unwrap()
}

#[test]
fn request_validation_rejects_unstated_or_contradictory_policy() {
    let mut request = small_request();
    assert!(request.validate().is_ok());
    request.schedule.clear();
    assert!(request.validate().is_err());
    let mut request = small_request();
    request.resampling = SirResampling::CappedNoReplacement;
    request.schedule[0].resamples = 61;
    assert!(
        request.validate().is_err(),
        "capped policy cannot exceed candidates"
    );
    let mut request = small_request();
    request.initial_variance_inflation = 0.0;
    assert!(request.validate().is_err());
    let mut request = small_request();
    request.stopping = SirStopping::ResampledDofvAdequate {
        minimum_iterations: 3,
        consecutive: 1,
    };
    assert!(request.validate().is_err());
}

#[test]
fn weights_are_normalized_failures_stay_in_denominators_and_draws_are_resample_members() {
    // A very wide proposal pushes many natural vectors outside the declared positive domains.
    let request = SirRequest {
        initial_variance_inflation: 400.0,
        ..small_request()
    };
    let report = run(&request);
    let counts = &report.candidate_counts;
    assert_eq!(counts.requested, 120);
    assert!(
        counts.outside_declared_domain > 0,
        "a 400x proposal must leave the positive domain"
    );
    assert_eq!(
        counts.requested,
        counts.successful + counts.outside_declared_domain + counts.evaluation_failed
    );
    for iteration in &report.iterations {
        assert_eq!(iteration.candidates.len(), iteration.candidates_requested);
        let total: f64 = iteration
            .candidates
            .iter()
            .map(|c| c.normalized_weight)
            .sum();
        assert!((total - 1.0).abs() < 1e-12, "normalized weights sum to one");
        for candidate in &iteration.candidates {
            if candidate.disposition != SirCandidateDisposition::Evaluated {
                assert_eq!(candidate.normalized_weight, 0.0);
                assert!(candidate.error.is_some());
                assert!(candidate.log_weight.is_none());
            }
        }
        // Every resampled draw is one of the candidates and carries its exact dOFV.
        for (source, d_ofv) in iteration
            .resample_source_attempts
            .iter()
            .zip(&iteration.resample_d_ofv_values)
        {
            let candidate = &iteration.candidates[*source];
            assert_eq!(candidate.disposition, SirCandidateDisposition::Evaluated);
            assert_eq!(candidate.d_ofv, Some(*d_ofv));
        }
    }
    // The extractable resample's counts describe the resample, one draw per index, all ok.
    let uncertainty = &report.uncertainty;
    let last = report.iterations.last().unwrap();
    assert_eq!(uncertainty.draws.len(), last.resamples_requested);
    assert_eq!(uncertainty.counts.requested, last.resamples_requested);
    assert_eq!(uncertainty.request.provider, UncertaintyProvider::Sir);
    assert_eq!(
        uncertainty.request.draws.as_ref().unwrap().construction,
        DrawConstruction::SamplingImportanceResampling
    );
}

#[test]
fn natural_weight_is_exp_neg_half_dofv_over_proposal_density() {
    let report = run(&small_request());
    let iteration = &report.iterations[0];
    // No adaptation has happened yet: the proposal has no Box-Cox transform, so q_natural is the
    // standard-normal kernel of the drawn normal. A weight that dropped the density (or used the
    // wrong sign of dOFV) fails here.
    for candidate in iteration
        .candidates
        .iter()
        .filter(|c| c.disposition == SirCandidateDisposition::Evaluated)
    {
        let z2: f64 = candidate.standard_normal.iter().map(|v| v * v).sum();
        let expected = -0.5 * candidate.d_ofv.unwrap() + 0.5 * z2;
        assert!((candidate.log_weight.unwrap() - expected).abs() < 1e-10);
    }
}

#[test]
fn declared_measure_differs_from_natural_by_the_coordinate_jacobian() {
    let natural = run(&small_request());
    let declared = run(&SirRequest {
        measure: SirMeasure::DeclaredCoordinate,
        ..small_request()
    });
    let a = &natural.iterations[0].candidates;
    let b = &declared.iterations[0].candidates;
    let mut moved = 0;
    for (x, y) in a.iter().zip(b) {
        if let (Some(wx), Some(wy)) = (x.log_weight, y.log_weight) {
            // Same candidate stream and dOFV; only the reference measure differs.
            assert_eq!(x.d_ofv, y.d_ofv);
            moved += usize::from((wx - wy).abs() > 1e-6);
        }
    }
    assert!(
        moved > 0,
        "the declared-coordinate Jacobian must change weights"
    );
}

#[test]
fn capped_resampling_never_repeats_a_candidate_and_default_may() {
    let capped = run(&SirRequest {
        resampling: SirResampling::CappedNoReplacement,
        ..small_request()
    });
    for iteration in &capped.iterations {
        assert_eq!(
            iteration.distinct_resampled_candidates,
            iteration.resamples_requested
        );
    }
    assert!(
        capped
            .provenance
            .compatibility_policies
            .iter()
            .any(|p| p.contains("no-replacement")),
        "a compatibility policy must be named in provenance"
    );
    let default = run(&small_request());
    assert!(default.provenance.compatibility_policies.is_empty());
    let last = default.iterations.last().unwrap();
    assert!(
        last.distinct_resampled_candidates < last.resamples_requested,
        "with-replacement resampling 30 draws from 60 uneven weights repeats candidates"
    );
}

#[test]
fn proposal_inflation_widens_the_proposal_dofv_distribution() {
    let narrow = run(&small_request());
    assert!(
        !narrow.iterations[0].proposal_under_dispersed,
        "the conventional block-covariance proposal is not under-dispersed on this fixture"
    );
    let wide = run(&SirRequest {
        initial_variance_inflation: 4.0,
        ..small_request()
    });
    let narrow_mean = narrow.iterations[0].proposal_d_ofv.mean_d_ofv.unwrap();
    let wide_mean = wide.iterations[0].proposal_d_ofv.mean_d_ofv.unwrap();
    assert!(
        wide_mean > 2.0 * narrow_mean,
        "{wide_mean} vs {narrow_mean}"
    );
    assert_eq!(wide.iterations[0].proposal.variance_inflation, 4.0);
}

#[test]
fn under_dispersed_proposal_is_flagged_and_inflated_when_policy_asks() {
    let shrunk = SirRequest {
        initial_variance_inflation: 0.05,
        proposal_width: SirProposalWidthPolicy::InflateWhenUnderDispersed {
            maximum_factor: 100.0,
        },
        ..small_request()
    };
    let report = run(&shrunk);
    let first = &report.iterations[0];
    assert!(first.proposal_under_dispersed);
    // The forward (at-or-below) adequacy rule is blind to this: the too-narrow resample passes
    // it, and only the reverse statistic plus the df ratio expose it.
    assert!(first.resample_d_ofv.qualification.cdf_adequate);
    assert!(first.resample_d_ofv.empirical_df_ratio.unwrap() < 0.5);
    let factor = first.recommended_variance_inflation.unwrap();
    assert!(factor > 1.0);
    let second = &report.iterations[1];
    assert!(
        (second.proposal.variance_inflation - 0.05 * factor).abs() < 1e-12,
        "the next proposal carries the recommended inflation"
    );
    // Without the policy the width is left alone.
    let fixed = run(&SirRequest {
        proposal_width: SirProposalWidthPolicy::Fixed,
        ..shrunk
    });
    assert_eq!(fixed.iterations[1].proposal.variance_inflation, 0.05);
}

#[test]
fn adaptation_policies_update_the_proposal_and_keep_the_fitted_centre() {
    let fitted_natural = run(&small_request())
        .uncertainty
        .fitted_point
        .natural_values;
    let weighted = run(&SirRequest {
        adaptation: SirAdaptation::WeightedSecondMoment,
        ..small_request()
    });
    assert_eq!(weighted.iterations[1].proposal.center, fitted_natural);
    assert_ne!(
        weighted.iterations[1].proposal.covariance,
        weighted.iterations[0].proposal.covariance
    );
    let compat = run(&SirRequest {
        adaptation: SirAdaptation::ResampleBoxCox {
            correlation_cap: Some(0.8),
        },
        ..small_request()
    });
    assert!(compat
        .provenance
        .compatibility_policies
        .iter()
        .any(|p| p.contains("Box-Cox")));
}

#[test]
fn run_is_deterministic_and_seed_sensitive() {
    let a = run(&small_request());
    let b = run(&small_request());
    assert_eq!(a, b);
    let c = run(&SirRequest {
        seed: 7,
        ..small_request()
    });
    assert_ne!(
        a.uncertainty.draws[0].natural_values,
        c.uncertainty.draws[0].natural_values
    );
}

#[test]
fn stopping_rule_follows_resampled_dofv_not_effective_sample_size() {
    let request = SirRequest {
        schedule: vec![
            SirStage {
                candidates: 60,
                resamples: 20
            };
            3
        ],
        stopping: SirStopping::ResampledDofvAdequate {
            minimum_iterations: 1,
            consecutive: 1,
        },
        ..small_request()
    };
    let report = run(&request);
    let n = report.iterations.len();
    let done = |it: &mantra_fit::SirIteration| {
        it.resample_d_ofv.qualification.cdf_adequate && !it.proposal_under_dispersed
    };
    for earlier in &report.iterations[..n - 1] {
        assert!(!done(earlier));
    }
    let last_adequate = done(&report.iterations[n - 1]);
    assert!(last_adequate || n == 3);
    assert_eq!(report.stopping.iterations_executed, n);
    assert_eq!(
        report.stopping.stopped_before_schedule_end,
        last_adequate && n < 3
    );
    let schedule_only = run(&SirRequest {
        stopping: SirStopping::ScheduleOnly,
        ..request
    });
    assert_eq!(schedule_only.iterations.len(), 3);
}

#[test]
fn resample_drives_simulation_one_draw_per_replicate() {
    let f = fixture();
    let report = run(&small_request());
    let replicates = report.uncertainty.draws.len();
    let config = UncertaintySimulationConfig {
        simulation: SimulationConfig {
            replicates,
            ..SimulationConfig::default()
        },
        allow_unqualified_parameter_uncertainty: true,
    };
    let simulated = simulate_population_with_uncertainty_report(
        &f.package,
        &f.population,
        &RuntimePolicy::default(),
        &config,
        &report.uncertainty,
        None,
    )
    .unwrap();
    assert_eq!(simulated.consumed_draws.len(), replicates);
    for (replicate, consumed) in simulated.consumed_draws.iter().enumerate() {
        assert_eq!(consumed.replicate, replicate);
        assert_eq!(consumed.source_draw, replicate);
        assert_eq!(
            Some(&consumed.natural_values),
            report.uncertainty.draws[replicate].natural_values.as_ref()
        );
    }
    assert_eq!(
        simulated.source.draw_construction,
        DrawConstruction::SamplingImportanceResampling
    );
    // A request for a different replicate count must be rejected, not resampled.
    let wrong = UncertaintySimulationConfig {
        simulation: SimulationConfig {
            replicates: replicates + 1,
            ..SimulationConfig::default()
        },
        allow_unqualified_parameter_uncertainty: true,
    };
    assert!(simulate_population_with_uncertainty_report(
        &f.package,
        &f.population,
        &RuntimePolicy::default(),
        &wrong,
        &report.uncertainty,
        None,
    )
    .is_err());
}

#[test]
fn geometry_proposal_sources_are_explicit_alternatives_with_provenance() {
    for source in [
        SirProposalSource::FullObservedGeometry,
        SirProposalSource::ExpectedProductGeometry,
    ] {
        let report = run(&SirRequest {
            proposal_source: source,
            ..small_request()
        });
        assert_eq!(report.provenance.proposal_source, source);
        assert!(!report.provenance.proposal_metric.block_treatment.is_empty());
    }
    let conventional = run(&small_request());
    assert_eq!(
        conventional.provenance.proposal_source,
        SirProposalSource::FittedBlockCovariance
    );
}

#[test]
fn an_under_dispersed_proposal_never_counts_as_done_even_when_the_resample_passes() {
    // 5% proposal: the resample passes the forward at-or-below rule, but the proposal is
    // significantly below chi-square, so neither stopping nor qualification may treat it as done.
    let request = SirRequest {
        initial_variance_inflation: 0.05,
        stopping: SirStopping::ResampledDofvAdequate {
            minimum_iterations: 1,
            consecutive: 1,
        },
        ..small_request()
    };
    let report = run(&request);
    assert!(
        report.iterations[0]
            .resample_d_ofv
            .qualification
            .cdf_adequate
    );
    assert!(report.iterations[0].proposal_under_dispersed);
    assert_eq!(report.stopping.iterations_executed, 2, "no early stop");
    assert!(report.stopping.final_proposal_under_dispersed);
    assert!(!report.uncertainty.qualification.qualified);
    assert!(report
        .diagnostics
        .iter()
        .any(|d| d.code == "sir_proposal_under_dispersed"));
}

#[test]
fn per_type_inflation_scales_only_the_named_parameter_types_and_keeps_correlation() {
    let base = run(&small_request());
    let inflated = run(&SirRequest {
        initial_inflation: mantra_fit::SirTypeInflation {
            fixed_effect_sd: 1.0,
            residual_sd: 1.0,
            omega_sd: 3.0,
        },
        ..small_request()
    });
    let kinds: Vec<_> = base.uncertainty.parameters.iter().map(|d| d.kind).collect();
    let a = &base.iterations[0].proposal.covariance;
    let b = &inflated.iterations[0].proposal.covariance;
    let is_omega = |i: usize| {
        matches!(
            kinds[i],
            mantra_fit::geometric_uncertainty::NaturalParameterKind::OmegaVariance
                | mantra_fit::geometric_uncertainty::NaturalParameterKind::OmegaCovariance
        )
    };
    for i in 0..a.len() {
        for j in 0..a.len() {
            let expected = match (is_omega(i), is_omega(j)) {
                (true, true) => 9.0,
                (true, false) | (false, true) => 3.0,
                (false, false) => 1.0,
            };
            assert!(
                (b[i][j] - expected * a[i][j]).abs() <= 1e-9 * a[i][j].abs().max(1e-12),
                "entry ({i},{j}) must scale by {expected}"
            );
        }
    }
    assert_eq!(
        inflated
            .provenance
            .initial_parameter_sd_multipliers
            .iter()
            .filter(|m| **m == 3.0)
            .count(),
        (0..a.len()).filter(|&i| is_omega(i)).count()
    );
}

#[test]
fn first_proposal_screening_widens_until_not_under_dispersed_and_keeps_screened_candidates() {
    let request = SirRequest {
        initial_variance_inflation: 0.05,
        first_proposal: mantra_fit::SirFirstProposalPolicy::ScreenAndInflate {
            maximum_attempts: 6,
            maximum_factor: 10.0,
        },
        ..small_request()
    };
    let report = run(&request);
    let attempts = &report.first_proposal_screening;
    assert!(
        attempts.len() > 1,
        "a 5% proposal must be rejected at least once"
    );
    assert!(attempts[..attempts.len() - 1]
        .iter()
        .all(|a| a.significantly_below_chi_square && !a.accepted));
    let accepted = attempts.last().unwrap();
    assert!(accepted.accepted && !accepted.significantly_below_chi_square);
    // Widths grow monotonically and the accepted attempt is iteration 1.
    assert!(attempts
        .windows(2)
        .all(|w| w[1].variance_inflation > w[0].variance_inflation));
    assert_eq!(
        report.iterations[0].proposal.variance_inflation,
        accepted.variance_inflation
    );
    assert!(!report.iterations[0].proposal_under_dispersed);
    // Rejected attempts' candidates stay in the denominators.
    let rejected: usize = attempts
        .iter()
        .filter(|a| !a.accepted)
        .map(|a| a.candidates_requested)
        .sum();
    let in_iterations: usize = report
        .iterations
        .iter()
        .map(|i| i.candidates_requested)
        .sum();
    assert_eq!(report.candidate_counts.requested, in_iterations + rejected);
    // Without screening the same start is left under-dispersed.
    let unscreened = run(&SirRequest {
        first_proposal: mantra_fit::SirFirstProposalPolicy::Accept,
        ..request
    });
    assert!(unscreened.first_proposal_screening.is_empty());
    assert!(unscreened.iterations[0].proposal_under_dispersed);
}

/// Issue #353: NONMEM codes inter-occasion variability as one eta per occasion with the variances
/// tied by `SAME`; MANTRA's lumped IOV ties them by a `same` replica, which SIR refused. SIR now
/// proposes the free values and completes every replica from the candidate's coordinates. A
/// wrapper that put the fitted value back (as for a held constant) would leave each replica's
/// variance at its fit while the source moved; a coordinate map that read the stale replica would
/// return different free values and refuse every candidate.
#[test]
fn sir_completes_same_replicas_from_each_candidate_s_coordinates() {
    let package = load_model_package(include_bytes!(
        "../../../validation/iov_lumped_eta/fixtures/initial_iov_lumped.model.json"
    ))
    .unwrap()
    .package;
    let fit: FitResult = serde_json::from_slice(include_bytes!(
        "../../../validation/iov_lumped_eta/reports/fit_iov_lumped_rtr.json"
    ))
    .unwrap();
    let events = load_event_document(include_bytes!(
        "../../../validation/iov_lumped_eta/fixtures/population.events.json"
    ))
    .unwrap();
    let population = compile_events(&events.document.records).unwrap();
    let report = estimate_sir_uncertainty(
        &package,
        &fit,
        &population,
        &RuntimePolicy::default(),
        &small_request(),
    )
    .unwrap();
    let names = &report.uncertainty.parameters;
    let index = |name: &str| {
        names
            .iter()
            .position(|parameter| parameter.parameter == name)
            .unwrap_or_else(|| panic!("{name} in {names:?}"))
    };
    let source = index("omega_variance[ETA_CL_OCC1]");
    let replicas = [
        index("omega_variance[ETA_CL_OCC2]"),
        index("omega_variance[ETA_CL_OCC3]"),
    ];
    let mut moved = false;
    let mut drawn = 0;
    for draw in &report.uncertainty.draws {
        let Some(natural) = &draw.natural_values else {
            continue;
        };
        drawn += 1;
        for replica in replicas {
            assert_eq!(natural[replica], natural[source], "draw {}", draw.draw);
        }
        let fitted = report.uncertainty.parameter_summaries[source]
            .natural
            .estimate;
        moved |= (natural[source] - fitted).abs() > 1e-6 * fitted;
    }
    assert!(drawn > 0 && moved, "the tied variance moves with its draws");
    for iteration in &report.iterations {
        for candidate in &iteration.candidates {
            let error = candidate.error.as_deref().unwrap_or("");
            assert!(!error.contains("maps to coordinates"), "{error}");
        }
    }
}
