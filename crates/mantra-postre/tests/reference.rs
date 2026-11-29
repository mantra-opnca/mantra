//! The candidate dictionary, the recycled objective and the two reference arms (issue #318,
//! `docs/postre.md` sections 2 and 7).
//!
//! - On the real bank, `SurfaceRecycledLaplaceContinuous` agrees with
//!   `FrozenNuisanceLaplaceContinuous` (the candidate package evaluated exactly, Omega and Sigma
//!   held) at a candidate's coefficients, and both reproduce the base objective at zero.
//! - On a bank whose subject terms are quadratics centred on a declared covariate map, both arms
//!   recover the map's coefficient and leave a covariate with no effect near zero. A reference
//!   that read every subject's surface about the bank anchor (the R package's defect) would have
//!   no covariate signal at all; the recovered coefficient is far from zero.
//! - A refused group is named; the arms are the same at 1 and 8 threads.

mod support;

use mantra_authoring::{CovariateChart, EffectEntry};
use mantra_model::RuntimePolicy;
use mantra_postre::candidates::{dictionary, CandidatesRequest, Dictionary};
use mantra_postre::objective::{frozen_nuisance, Recycled};
use mantra_postre::reference::{fit_reference, ReferenceArm, ReferenceRequest};
use mantra_postre::surface::{realize, Support, SupportRule, SurfaceKind, Surfaces};
use mantra_postre::SurfaceBank;
use mantra_screening::covariate_score::request::{CandidateSpec, FormSpec};
use support::{base, signal, two_axis_bank, BETA_WT};

fn bank() -> SurfaceBank {
    two_axis_bank()
}

fn linear(parameter: &str, covariate: &str, reference: f64) -> CandidateSpec {
    CandidateSpec {
        individual_parameter: parameter.into(),
        covariate: covariate.into(),
        entry: EffectEntry::Multiplicative,
        chart: Some(CovariateChart::Log),
        forms: vec![FormSpec::Linear {
            reference: Some(reference),
        }],
    }
}

fn candidates() -> CandidatesRequest {
    CandidatesRequest {
        groups: vec![
            linear("CL_i", "WT", 70.0),
            linear("CL_i", "AGE", 40.0),
            linear("V_i", "WT", 70.0),
        ],
        forced: Vec::new(),
        missing: Default::default(),
    }
}

fn dictionary_of(bank: &SurfaceBank) -> Dictionary {
    let base = base();
    dictionary(bank, &base.fit.model, &base.population, &candidates()).unwrap()
}

fn fitted(bank: &SurfaceBank) -> (Surfaces, Support) {
    let surfaces = realize(bank, SurfaceKind::SharedRadial, 2.0, Some(1e-8), Some(1)).unwrap();
    let rule = SupportRule {
        local_error_max: 1.0,
        nearest_distance_multiple: 4.0,
        ..SupportRule::default()
    };
    let support = Support::of(bank, &surfaces, &rule).unwrap();
    (surfaces, support)
}

#[test]
fn the_recycled_objective_agrees_with_the_exact_frozen_nuisance_objective() {
    let bank = bank();
    let base = base();
    let dictionary = dictionary_of(&bank);
    assert_eq!(dictionary.groups.len(), 3);
    let (surfaces, support) = fitted(&bank);
    let anchor: Vec<f64> = bank.axes.iter().map(|axis| axis.base).collect();
    let structure = dictionary.full();
    let recycled = Recycled::new(
        &dictionary,
        &surfaces,
        &support,
        &anchor,
        &structure,
        mantra_types::ReductionOrder::OrderedLeftFold,
    );
    let policy = RuntimePolicy::default();
    for beta in [
        vec![0.0, 0.0, 0.0],
        vec![0.3, -0.4, 0.2],
        vec![-0.5, 0.2, -0.3],
    ] {
        let surrogate = recycled.evaluate(&beta).expect("inside support").value;
        let (exact, terms) = frozen_nuisance(
            &base.package,
            &base.fit,
            &base.population,
            &policy,
            &dictionary,
            &structure,
            &beta,
        )
        .unwrap();
        let exact = exact.unwrap();
        assert_eq!(terms.len(), bank.subjects.len());
        assert!(
            (surrogate - exact).abs() < 0.05,
            "beta {beta:?}: surrogate {surrogate} vs exact {exact}"
        );
        if beta.iter().all(|b| *b == 0.0) {
            assert!(
                (exact - base.fit.objective).abs() < 1e-6,
                "{exact} vs {}",
                base.fit.objective
            );
        }
    }
}

#[test]
fn both_arms_recover_a_declared_covariate_map() {
    let bank = signal(&bank());
    let dictionary = dictionary_of(&bank);
    let (surfaces, support) = fitted(&bank);
    let anchor: Vec<f64> = bank.axes.iter().map(|axis| axis.base).collect();
    let structure = dictionary.full();
    let recycled = Recycled::new(
        &dictionary,
        &surfaces,
        &support,
        &anchor,
        &structure,
        mantra_types::ReductionOrder::OrderedLeftFold,
    );
    let labels: Vec<String> = dictionary.groups.iter().map(|g| g.id.clone()).collect();
    let map = ReferenceRequest {
        arm: ReferenceArm::GaussianMap {
            scale: 2.0,
            starts: 3,
            max_iterations: 200,
        },
        seed: 7,
        draws: 200,
        coefficient_scale: Default::default(),
    };
    let reference = fit_reference(&recycled, labels.clone(), &map, Some(1)).unwrap();
    assert!(reference.qualified, "{:?}", reference.unqualified_because);
    let point = &reference.point;
    assert!((point[0] - BETA_WT).abs() < 0.05, "CL~WT {}", point[0]);
    assert!(point[1].abs() < 0.05, "CL~AGE {}", point[1]);
    assert!(point[2].abs() < 0.05, "V~WT {}", point[2]);
    assert_eq!(reference.draws.len() + reference.draws_out_of_support, 200);
    assert!(reference.surrogate_part.is_some() && reference.prior_part.is_some());
    // The same at 8 threads.
    let again = fit_reference(&recycled, labels.clone(), &map, Some(8)).unwrap();
    assert_eq!(
        serde_json::to_string(&reference).unwrap(),
        serde_json::to_string(&again).unwrap()
    );

    let horseshoe = ReferenceRequest {
        arm: ReferenceArm::Horseshoe {
            global_scale: 0.5,
            slab_scale: 2.0,
            chains: 2,
            warmup: 300,
            samples_per_chain: 200,
            nuts: Default::default(),
            support: Default::default(),
        },
        seed: 11,
        draws: 400,
        coefficient_scale: Default::default(),
    };
    let posterior = fit_reference(&recycled, labels.clone(), &horseshoe, Some(1)).unwrap();
    // Draw certification: every draw kept is inside support, the rest are counted and kept apart.
    assert_eq!(posterior.draws.len() + posterior.draws_out_of_support, 400);
    assert_eq!(posterior.support_exits, posterior.draws_out_of_support);
    assert!(posterior
        .draws
        .iter()
        .all(|beta| recycled.support_at(beta).is_none()));
    assert!(posterior
        .draws_outside
        .iter()
        .all(|beta| recycled.support_at(beta).is_some()));
    assert!(posterior.trajectory_exits.is_some());
    assert!(
        (posterior.point[0] - BETA_WT).abs() < 0.1,
        "CL~WT {}",
        posterior.point[0]
    );
    assert!(
        posterior.point[1].abs() < 0.1,
        "CL~AGE {}",
        posterior.point[1]
    );
    let again = fit_reference(&recycled, labels, &horseshoe, Some(8)).unwrap();
    assert_eq!(
        serde_json::to_string(&posterior).unwrap(),
        serde_json::to_string(&again).unwrap()
    );
}

#[test]
fn a_group_the_bank_cannot_carry_is_refused_by_name() {
    let bank = bank();
    let base = base();
    let mut request = candidates();
    request.groups.push(linear("Ka_i", "WT", 70.0));
    request.groups.push(CandidateSpec {
        entry: EffectEntry::Additive,
        ..linear("CL_i", "AGE", 40.0)
    });
    request.groups.push(linear("CL_i", "HEIGHT", 170.0));
    let dictionary = dictionary(&bank, &base.fit.model, &base.population, &request).unwrap();
    let codes: Vec<&str> = dictionary.refused.iter().map(|r| r.code.as_str()).collect();
    assert!(codes.contains(&"parameter_not_a_bank_axis"), "{codes:?}");
    assert!(codes.contains(&"group_named_twice"), "{codes:?}");
    assert_eq!(dictionary.groups.len(), 3);
    let _ = &dictionary.refused;
}

#[test]
fn the_horseshoe_potential_gradient_is_its_derivative() {
    use mantra_fit::posterior_sampling::nuts::Potential;
    let bank = signal(&bank());
    let dictionary = dictionary_of(&bank);
    let (surfaces, support) = fitted(&bank);
    let anchor: Vec<f64> = bank.axes.iter().map(|axis| axis.base).collect();
    let structure = dictionary.full();
    let recycled = Recycled::new(
        &dictionary,
        &surfaces,
        &support,
        &anchor,
        &structure,
        mantra_types::ReductionOrder::OrderedLeftFold,
    );
    let potential = mantra_postre::reference::horseshoe_potential(
        &recycled,
        0.5,
        2.0,
        mantra_postre::reference::SupportCertification::Trajectory,
    );
    let q = vec![0.4, -0.2, 0.1, -1.1, 0.3, -0.4, 0.2];
    assert_eq!(potential.dimension(), q.len());
    let (_, gradient) = potential.potential_with_gradient(&q).unwrap();
    for k in 0..q.len() {
        let h = 1e-6;
        let (mut up, mut down) = (q.clone(), q.clone());
        up[k] += h;
        down[k] -= h;
        let fd = (potential.potential_with_gradient(&up).unwrap().0
            - potential.potential_with_gradient(&down).unwrap().0)
            / (2.0 * h);
        assert!(
            (fd - gradient[k]).abs() < 1e-4 * fd.abs().max(1.0),
            "coordinate {k}: {fd} vs {}",
            gradient[k]
        );
    }
}

#[test]
#[allow(clippy::needless_range_loop)]
fn the_continuation_outside_support_is_the_surfaces_quadratic_trend() {
    use mantra_fit::posterior_sampling::nuts::Potential;
    use mantra_postre::reference::{horseshoe_potential, SupportCertification};
    let bank = signal(&bank());
    let dictionary = dictionary_of(&bank);
    let (surfaces, support) = fitted(&bank);
    let anchor: Vec<f64> = bank.axes.iter().map(|axis| axis.base).collect();
    let structure = dictionary.full();
    let recycled = Recycled::new(
        &dictionary,
        &surfaces,
        &support,
        &anchor,
        &structure,
        mantra_types::ReductionOrder::OrderedLeftFold,
    );
    // Far outside the design every kernel term has decayed: the objective's Hessian there is the
    // continuation's, which is positive definite on this bank.
    let far = vec![40.0, -30.0, 25.0];
    assert!(recycled.support_at(&far).is_some());
    let expected = recycled.continuation_hessian();
    let at = recycled.evaluate_unchecked(&far);
    for a in 0..far.len() {
        for b in 0..far.len() {
            assert!(
                (at.hessian[a][b] - expected[a][b]).abs() <= 1e-6 * expected[a][a].abs().max(1.0),
                "({a}, {b}): {} vs {}",
                at.hessian[a][b],
                expected[a][b]
            );
        }
    }
    assert!(mantra_model::cholesky(&expected).is_ok());
    // A wrong continuation, a trend Hessian left in whitened coordinates or one subject's alone,
    // misses it: the subjects sum to many times one subject's curvature.
    let one = Recycled::new(
        &dictionary,
        &surfaces,
        &support,
        &anchor,
        &structure,
        mantra_types::ReductionOrder::OrderedLeftFold,
    )
    .over(vec![0]);
    assert!(expected[0][0] > 2.0 * one.continuation_hessian()[0][0]);
    // Under draw certification the potential is finite outside support with its exact gradient;
    // under trajectory certification it is infinite there.
    let q = vec![300.0, -200.0, 150.0, -1.0, 0.3, -0.4, 0.2];
    let draws = horseshoe_potential(&recycled, 0.5, 2.0, SupportCertification::Draws);
    let (value, gradient) = draws.potential_with_gradient(&q).unwrap();
    assert!(value.is_finite());
    for k in 0..q.len() {
        let h = 1e-6 * q[k].abs().max(1.0);
        let (mut up, mut down) = (q.clone(), q.clone());
        up[k] += h;
        down[k] -= h;
        let fd = (draws.potential_with_gradient(&up).unwrap().0
            - draws.potential_with_gradient(&down).unwrap().0)
            / (2.0 * h);
        assert!(
            (fd - gradient[k]).abs() < 1e-4 * fd.abs().max(1.0),
            "coordinate {k}: {fd} vs {}",
            gradient[k]
        );
    }
    let wall = horseshoe_potential(&recycled, 0.5, 2.0, SupportCertification::Trajectory);
    assert!(wall.potential_with_gradient(&q).unwrap().0.is_infinite());
}

/// A prior per column standard deviation means the same whatever unit a covariate is recorded in:
/// with the WT column ten times larger (WT in another unit), arm G's mode is the same effect (its
/// coefficient a tenth) at the same prior cost, and arm H's potential is the same at every point. A
/// prior per unit, the default, is not: the same scale shrinks the rescaled coefficient less.
#[test]
fn a_prior_per_column_sd_does_not_depend_on_the_covariates_unit() {
    use mantra_fit::posterior_sampling::nuts::Potential;
    use mantra_postre::reference::{horseshoe_potential, CoefficientScale, SupportCertification};
    let bank = signal(&bank());
    let dictionary = dictionary_of(&bank);
    let mut rescaled = dictionary.clone();
    for subject in rescaled.groups[0].forms[0].columns.iter_mut() {
        subject[0] *= 10.0;
    }
    let (surfaces, support) = fitted(&bank);
    let anchor: Vec<f64> = bank.axes.iter().map(|axis| axis.base).collect();
    let structure = dictionary.full();
    let order = mantra_types::ReductionOrder::OrderedLeftFold;
    let recycled = Recycled::new(&dictionary, &surfaces, &support, &anchor, &structure, order);
    let recycled10 = Recycled::new(&rescaled, &surfaces, &support, &anchor, &structure, order);
    let labels: Vec<String> = dictionary.groups.iter().map(|g| g.id.clone()).collect();
    let map = |coefficient_scale| ReferenceRequest {
        arm: ReferenceArm::GaussianMap {
            scale: 0.05,
            starts: 0,
            max_iterations: 200,
        },
        seed: 7,
        draws: 0,
        coefficient_scale,
    };
    let fit =
        |r: &Recycled<'_>, scale| fit_reference(r, labels.clone(), &map(scale), Some(1)).unwrap();
    let per_sd = fit(&recycled, CoefficientScale::PerColumnSd);
    let per_sd10 = fit(&recycled10, CoefficientScale::PerColumnSd);
    assert_eq!(per_sd.coefficient_scale, CoefficientScale::PerColumnSd);
    assert!(
        (per_sd10.point[0] * 10.0 - per_sd.point[0]).abs() < 1e-5 * per_sd.point[0].abs(),
        "{:?} vs {:?}",
        per_sd10.point,
        per_sd.point
    );
    for k in 1..per_sd.point.len() {
        assert!((per_sd10.point[k] - per_sd.point[k]).abs() < 1e-6, "{k}");
    }
    let (a, b) = (per_sd.prior_part.unwrap(), per_sd10.prior_part.unwrap());
    assert!((a - b).abs() < 1e-6 * a.abs().max(1.0), "{a} vs {b}");
    // Per unit, the same scale shrinks the two readings of one effect differently.
    let per_unit = fit(&recycled, CoefficientScale::PerUnit);
    let per_unit10 = fit(&recycled10, CoefficientScale::PerUnit);
    assert!(
        (per_unit10.point[0] * 10.0 - per_unit.point[0]).abs() > 1e-2 * per_unit.point[0].abs(),
        "{:?} vs {:?}",
        per_unit10.point,
        per_unit.point
    );
    // Arm H: the same potential at the same point when the prior is per column SD.
    let units = CoefficientScale::PerColumnSd.units(&recycled).unwrap();
    let units10 = CoefficientScale::PerColumnSd.units(&recycled10).unwrap();
    assert!((units10[0] - 10.0 * units[0]).abs() < 1e-12 * units10[0]);
    let draws = SupportCertification::Draws;
    let h = horseshoe_potential(&recycled, 0.5, 2.0, draws).with_units(units);
    let h10 = horseshoe_potential(&recycled10, 0.5, 2.0, draws).with_units(units10);
    let unit10 = horseshoe_potential(&recycled10, 0.5, 2.0, draws);
    let q = vec![0.4, -0.3, 0.2, -1.0, 0.3, -0.4, 0.2];
    let (u, g) = h.potential_with_gradient(&q).unwrap();
    let (u10, g10) = h10.potential_with_gradient(&q).unwrap();
    assert!((u - u10).abs() < 1e-9 * u.abs().max(1.0), "{u} vs {u10}");
    for (a, b) in g.iter().zip(&g10) {
        assert!((a - b).abs() < 1e-8 * a.abs().max(1.0), "{g:?} vs {g10:?}");
    }
    let (v10, _) = unit10.potential_with_gradient(&q).unwrap();
    assert!(
        (v10 - u).abs() > 1e-3,
        "a prior per unit should see the unit"
    );
    // A column with no spread has no standard deviation to scale by.
    let mut flat = dictionary.clone();
    for subject in flat.groups[1].forms[0].columns.iter_mut() {
        subject[0] = 2.0;
    }
    let flat_recycled = Recycled::new(&flat, &surfaces, &support, &anchor, &structure, order);
    let refused = CoefficientScale::PerColumnSd
        .units(&flat_recycled)
        .unwrap_err();
    assert!(refused.to_string().contains("no spread"), "{refused}");
}
