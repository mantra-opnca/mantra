//! The flip-flop fixture (issue #61, stage 2): the one-compartment oral model with a fixed
//! bioavailability has two separated parameter points with identical concentration curves,
//! `(CL, V, Ka) -> (CL, V k / Ka, k)` with `k = CL / V`. Both are locally regular (full rank), so
//! only the bounded probe can flag the permutation, and the closed-form partner is the independent
//! check on what it finds.

mod support;

use mantra_identifiability::*;
use support::*;

const MODEL: &str = include_str!("../../../validation/design_sampling/fixtures/oral.model.json");
const EVENTS: &str = include_str!("../../../validation/design_sampling/fixtures/oral.events.json");

fn probe_spec() -> AmbiguityProbeSpec {
    AmbiguityProbeSpec {
        starts: 48,
        seed: 20261004,
        chart_radius: 3.0,
        discrepancy_tolerance: 0.01,
        min_separation: 0.5,
        cluster_radius: 0.1,
        barrier_ratio: 5.0,
        max_iterations: 300,
        verification_points: 40,
        inner_solver: ProbeSolver::Bfgs,
    }
}

fn request_with_probe() -> IdentifiabilityRequest {
    request_with_solver(ProbeSolver::Bfgs)
}

fn request_with_solver(inner_solver: ProbeSolver) -> IdentifiabilityRequest {
    IdentifiabilityRequest {
        marginal_approximation: Default::default(),
        ambiguity_probe: Some(AmbiguityProbeSpec {
            inner_solver,
            ..probe_spec()
        }),
        ..request(OperatorSpec::EtaZeroExpectedFim)
    }
}

#[test]
fn the_flip_flop_pair_is_full_rank_at_both_solutions_but_flagged_as_a_candidate_ambiguity() {
    let (package, population) = load(MODEL, EVENTS);
    let report = run(&package, &population, &request_with_probe());

    // locally regular at the reference ...
    let spectrum = report.points[0].spectrum.as_ref().unwrap();
    assert_eq!(spectrum.numerical_rank, 3);
    assert_eq!(spectrum.null_dimension, 0);

    // ... yet the probe finds the separated partner
    assert_eq!(report.state, IdentifiabilityState::CandidateGlobalAmbiguity);
    let probe = report.ambiguity_probe.as_ref().unwrap();
    let separated: Vec<_> = probe
        .candidates
        .iter()
        .filter(|c| c.kind == CandidateKind::SeparatedAlternative)
        .collect();
    assert_eq!(separated.len(), 1, "{:#?}", probe.candidates);
    let candidate = separated[0];

    // independent closed form for the partner
    let (cl, v, ka) = (4.0_f64, 20.0_f64, 1.2_f64);
    let k = cl / v;
    let expected = [("CL", cl), ("V", v * k / ka), ("Ka", k)];
    for (name, want) in expected {
        let got = candidate
            .natural_values
            .iter()
            .find(|n| n.name == name)
            .unwrap()
            .value;
        assert!(
            (got / want - 1.0).abs() < 5e-3,
            "{name}: found {got}, closed form {want}"
        );
    }
    assert!(candidate.design_discrepancy <= probe_spec().discrepancy_tolerance);
    // the dense grid, which the search never saw, agrees
    assert!(candidate.dense_max_discrepancy < 0.05);
    // the straight chart segment to it leaves the equivalence region: a discrete alternative
    assert!(candidate.segment_barrier > 5.0 * probe_spec().discrepancy_tolerance);

    // the candidate is itself full rank (a second regular solution, not a degenerate point)
    let mut at_candidate = package.clone();
    for (name, value) in expected {
        let parameter = at_candidate
            .scientific_model
            .parameters
            .iter_mut()
            .find(|p| p.id.0 == name)
            .unwrap();
        parameter.value = value;
    }
    let partner = run(
        &at_candidate,
        &population,
        &request(OperatorSpec::EtaZeroExpectedFim),
    );
    assert_eq!(
        partner.points[0].spectrum.as_ref().unwrap().null_dimension,
        0
    );
}

#[test]
fn without_the_probe_the_same_design_is_reported_as_locally_identified_with_the_limitation_stated()
{
    let (package, population) = load(MODEL, EVENTS);
    let report = run(
        &package,
        &population,
        &request(OperatorSpec::EtaZeroExpectedFim),
    );
    assert_eq!(
        report.state,
        IdentifiabilityState::LocallyIdentifiedAtTestedPoints
    );
    assert!(report.ambiguity_probe.is_none());
    assert!(report
        .limitations
        .iter()
        .any(|l| l.contains("probe was not requested") && l.contains("flip-flop")));
}

#[test]
fn a_continuous_null_valley_is_not_called_a_discrete_alternative() {
    // CL/V amount readout: scaling CL and V together is invisible, but the whole ray is
    // equivalent, so any candidate is a connected continuum and the verdict stays the local one.
    let model = include_str!(
        "../../../validation/identifiability_design/fixtures/amount_one_compartment.model.json"
    );
    let events = include_str!(
        "../../../validation/identifiability_design/fixtures/amount_one_compartment.events.json"
    );
    let (package, population) = load(model, events);
    let report = run(&package, &population, &request_with_probe());
    assert_eq!(
        report.state,
        IdentifiabilityState::LocallyUnidentifiableUnderDesign
    );
    let probe = report.ambiguity_probe.as_ref().unwrap();
    assert!(!probe.candidates.is_empty(), "the valley should be found");
    assert!(probe
        .candidates
        .iter()
        .all(|c| c.kind == CandidateKind::ConnectedContinuum));
}

#[test]
fn every_drawn_start_is_accounted_for_with_its_outcome_and_stall_reason() {
    let (package, population) = load(MODEL, EVENTS);
    for solver in [ProbeSolver::Bfgs, ProbeSolver::LevenbergMarquardt] {
        let report = run(&package, &population, &request_with_solver(solver));
        let probe = report.ambiguity_probe.as_ref().unwrap();
        assert_eq!(probe.solver, solver);
        assert_eq!(probe.starts.len(), probe.starts_requested, "{solver:?}");
        let count =
            |kind: StartOutcomeKind| probe.starts.iter().filter(|s| s.outcome == kind).count();
        assert_eq!(count(StartOutcomeKind::TooClose), probe.starts_too_close);
        assert_eq!(count(StartOutcomeKind::Failed), probe.failed);
        assert_eq!(count(StartOutcomeKind::NotConverged), probe.not_converged);
        assert_eq!(
            count(StartOutcomeKind::ConvergedToReference),
            probe.converged_to_reference
        );
        assert_eq!(
            count(StartOutcomeKind::ConvergedNonEquivalent),
            probe.converged_elsewhere_not_equivalent
        );
        assert_eq!(
            count(StartOutcomeKind::StationaryNonEquivalent),
            probe.stationary_non_equivalent
        );
        // every run start has exactly one outcome
        assert_eq!(
            probe.starts_run,
            probe.converged_to_reference
                + probe.converged_elsewhere_not_equivalent
                + probe.stationary_non_equivalent
                + probe.not_converged
                + probe.failed
                + probe
                    .candidates
                    .iter()
                    .map(|c| c.starts_converging_here)
                    .sum::<usize>(),
            "{solver:?}"
        );
        assert_eq!(
            count(StartOutcomeKind::EquivalentAlternative),
            probe
                .candidates
                .iter()
                .map(|c| c.starts_converging_here)
                .sum::<usize>()
        );
        // a stall outside the equivalence region carries its reason, and the reasons add up
        assert_eq!(
            probe.not_converged_by_reason.values().sum::<usize>(),
            probe.not_converged
        );
        assert!(probe
            .starts
            .iter()
            .filter(|s| s.outcome == StartOutcomeKind::NotConverged)
            .all(|s| s.stall_reason.is_some()
                && s.final_rms.unwrap() > probe_spec().discrepancy_tolerance));
        eprintln!(
            "{solver:?}: {} run, {} reference, {} non-equivalent, {} stalled {:?}, alternatives {:?}",
            probe.starts_run,
            probe.converged_to_reference,
            probe.converged_elsewhere_not_equivalent,
            probe.not_converged,
            probe.not_converged_by_reason,
            probe.candidates.iter().map(|c| (c.kind, c.starts_converging_here)).collect::<Vec<_>>()
        );
    }
}

/// The two-compartment oral model: the absorption rate can trade places with the fast
/// disposition rate. `validation/scripts/identifiability_design_oracle.py` derives the partner
/// from the curve's exponents and coefficients (CL unchanged, `V' = 10.6205`, `Q' = 7.2871`,
/// `V2' = 36.4357`, `Ka' = 0.63723`); the third exponent assignment has a negative rate and is
/// outside the model's domain, so it must never be reported.
#[test]
fn both_inner_solvers_find_the_two_compartment_partner_and_nothing_outside_the_domain() {
    let model = include_str!(
        "../../../validation/identifiability_design/fixtures/two_compartment_oral.model.json"
    );
    let events = include_str!(
        "../../../validation/identifiability_design/fixtures/two_compartment_oral.events.json"
    );
    let (package, population) = load(model, events);
    let closed_form = [
        ("CL", 4.0),
        ("V", 10.620468872115024),
        ("Q1", 7.287135538781689),
        ("V2", 36.43567769390844),
        ("Ka", 0.6372281323269013),
    ];
    for solver in [ProbeSolver::Bfgs, ProbeSolver::LevenbergMarquardt] {
        let request = IdentifiabilityRequest {
            marginal_approximation: Default::default(),
            ambiguity_probe: Some(AmbiguityProbeSpec {
                starts: 96,
                chart_radius: 2.5,
                min_separation: 0.3,
                max_iterations: 400,
                inner_solver: solver,
                ..probe_spec()
            }),
            ..request(OperatorSpec::EtaZeroExpectedFim)
        };
        let report = run(&package, &population, &request);
        assert_eq!(
            report.points[0].spectrum.as_ref().unwrap().null_dimension,
            0,
            "{solver:?}: locally regular"
        );
        assert_eq!(report.state, IdentifiabilityState::CandidateGlobalAmbiguity);
        let probe = report.ambiguity_probe.as_ref().unwrap();
        let separated: Vec<_> = probe
            .candidates
            .iter()
            .filter(|c| c.kind == CandidateKind::SeparatedAlternative)
            .collect();
        assert_eq!(separated.len(), 1, "{solver:?}: {:#?}", probe.candidates);
        for (name, want) in closed_form {
            let got = separated[0]
                .natural_values
                .iter()
                .find(|n| n.name == name)
                .unwrap()
                .value;
            assert!(
                (got / want - 1.0).abs() < 5e-3,
                "{solver:?} {name}: found {got}, oracle {want}"
            );
        }
        assert!(separated[0].starts_converging_here > 0);
    }
}
