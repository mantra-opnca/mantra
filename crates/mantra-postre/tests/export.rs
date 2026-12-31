//! `mantra postre export` (issue #379): a structure's package, prior and held request for a
//! direct Bayesian fit, and the record of where they came from.

mod support;

use mantra_fit::posterior_sampling::PosteriorSamplingPolicy;
use mantra_fit::stage::fit_stage;
use mantra_fit::uncertainty::compile_with_held;
use mantra_fit::{FitConfig, OptimizerKind, PopulationObjective};
use mantra_model::RuntimePolicy;
use mantra_postre::export::{export, ExportInputs, ExportNuisance, ExportSource};
use mantra_postre::individual::build_individual_bank;
use mantra_postre::methods::prepare_individual;
use mantra_postre::request::PostreRequest;
use mantra_postre::BankInputs;
use serde_json::json;
use support::base;

fn request() -> PostreRequest {
    let group = |parameter: &str, covariate: &str, reference: f64| {
        json!({"individual_parameter": parameter, "covariate": covariate,
               "entry": "multiplicative", "chart": {"kind": "log"},
               "forms": [{"kind": "linear", "reference": reference}]})
    };
    serde_json::from_value(json!({
        "schema_version": "mantra.postre-request/v1alpha1",
        "bank": {"axes": ["CL", "V", "Ka"],
                 "design": {"kind": "importance_draws", "draws": 60},
                 "seed": 379},
        "candidates": {"groups": [group("CL_i", "WT", 70.0), group("V_i", "AGE", 40.0)]}
    }))
    .unwrap()
}

/// Fails under: a prior over other groups or units than the bank arm's, a held request that
/// holds a location the bank samples, a recycled posterior written as a prior, or an export a
/// direct sampler cannot read.
#[test]
fn an_exported_structure_is_a_direct_fit_with_its_provenance() {
    let base = base();
    let population = base.population.clone();
    let policy = RuntimePolicy::default();
    let request = request();
    let bank = build_individual_bank(
        &BankInputs {
            package: &base.package,
            fit: (&base.fit).into(),
            population: &population,
            policy: &policy,
            parent: None,
        },
        &request,
    )
    .unwrap();
    let prepared = prepare_individual(
        &bank,
        &base.fit.model,
        &population,
        &request,
        "export",
        mantra_types::ReductionOrder::OrderedLeftFold,
    )
    .unwrap();
    let family = serde_json::from_value(json!({"kind": "regularized_horseshoe",
        "global": {"kind": "half_cauchy", "scale": 0.5},
        "local": {"kind": "half_cauchy", "scale": 1.0},
        "slab": {"kind": "student_t", "df": 3.0, "scale": 0.5}}))
    .unwrap();
    let full = prepared.dictionary.full();
    let inputs = |structure: &'static [usize], nuisance| ExportInputs {
        package: &base.package,
        fit: &base.fit,
        bank: &bank,
        dictionary: &prepared.dictionary,
        structure,
        coefficients: None,
        prior: family,
        coefficient_scale: serde_json::from_value(json!("per_column_sd")).unwrap(),
        nuisance,
        source: ExportSource {
            kind: "full_dictionary".into(),
            report_digest: None,
        },
    };
    assert_eq!(full, vec![1, 1]);
    let exported = export(&inputs(&[1, 1], ExportNuisance::HeldAsBank)).unwrap();
    let record = &exported.record;
    assert_eq!(record.bank_digest, bank.digest.clone().unwrap());
    assert_eq!(
        record.population_fingerprint,
        bank.pins.population_fingerprint
    );
    assert_eq!(record.groups.len(), 2);
    assert_eq!(record.units.len(), 2);
    assert!(record.units.iter().all(|c| c.unit != 1.0 && c.start == 0.0));
    assert!(record.transfers.contains("no posterior"));
    // The prior is the shrinkage factor, the locations' flat factor and Omega's: nothing made
    // from the bank's posterior.
    let kinds: Vec<&str> = exported
        .prior
        .factors
        .iter()
        .map(|factor| factor.kind_label())
        .collect();
    assert_eq!(kinds[0], "regularized_horseshoe");
    assert!(kinds[1..].iter().all(|kind| *kind == "flat"), "{kinds:?}");
    assert!(exported.prior.provenance.is_none());
    // The bank's locations are sampled; the residual parameter is held.
    let held = serde_json::to_string(exported.held.as_ref().unwrap()).unwrap();
    for location in ["\"CL\"", "\"V\"", "\"Ka\""] {
        assert!(!held.contains(location), "{held}");
    }
    assert!(record.held_digest.is_some());

    // A direct sampler reads the export as it is.
    let plan = compile_with_held(&exported.package, exported.held.as_ref(), &population).unwrap();
    let config = FitConfig {
        population_objective: PopulationObjective::BayesianJointContinuous,
        population_prior: Some(Box::new(exported.prior.clone())),
        posterior_sampling: Some(PosteriorSamplingPolicy {
            seed: 379,
            chains: 1,
            warmup: 10,
            draws: 6,
            ..PosteriorSamplingPolicy::default()
        }),
        ..FitConfig::default()
    };
    for kernel in [OptimizerKind::Nuts, OptimizerKind::MetropolisGibbs] {
        let mut stage = fit_stage("posterior", kernel, &plan, &population, &policy, &config)
            .unwrap_or_else(|e| panic!("{kernel:?}: {e}"));
        let sample = stage.posterior_sample_mut().unwrap();
        assert_eq!(sample.auxiliary.len(), 4, "{kernel:?}");
    }

    // A decision read from draws of the structure's coefficients: the first group's interval
    // excludes zero, the second's does not; the band probabilities are the draws' shares.
    //
    // Fails under: an interval read from a normal approximation instead of the draws, a group
    // selected on its mean, or band probabilities that do not sum to one.
    {
        use mantra_postre::decide::{decide, DecisionRequest, DecisionSource};
        let draws: Vec<Vec<f64>> = (0..200)
            .map(|k| {
                let u = (k as f64 + 0.5) / 200.0;
                vec![0.01 + 0.004 * u, -0.02 + 0.04 * u]
            })
            .collect();
        let decision: DecisionRequest = serde_json::from_value(json!({
            "level": 0.9, "contrast_quantiles": [0.05, 0.95],
            "clinical_relevance": {"lower": 0.8, "upper": 1.25},
            "relevance_probability": 0.9
        }))
        .unwrap();
        let report = decide(
            &prepared.dictionary,
            &prepared.axes,
            &population,
            &[1, 1],
            &draws,
            &decision,
            DecisionSource {
                objective: "BayesianJointContinuous".into(),
                qualified: true,
                digest: None,
            },
        )
        .unwrap();
        assert_eq!(report.selected_groups, vec![report.groups[0].group.clone()]);
        assert!(!report.groups[1].selected);
        let first = &report.groups[0].coefficients[0];
        assert!((first.summary.lower - (0.01 + 0.004 * 0.05)).abs() < 5e-5);
        assert!((first.summary.upper - (0.01 + 0.004 * 0.95)).abs() < 5e-5);
        assert_eq!(first.probability_positive, 1.0);
        assert!((report.groups[1].coefficients[0].probability_positive - 0.5).abs() < 1e-12);
        for group in &report.groups {
            assert_eq!(group.contrasts.len(), 2);
            for contrast in &group.contrasts {
                let [below, inside, above] = contrast.band_probabilities.unwrap();
                assert!((below + inside + above - 1.0).abs() < 1e-12);
                assert!(contrast.relevance.is_some());
                let [median, low, high] = contrast.ratio.unwrap();
                assert!(low <= median && median <= high);
            }
        }
        assert!(report.relevant_groups.is_some());
        // A band with no declared probability is refused, as is a draw of another width.
        let mut bare = decision.clone();
        bare.relevance_probability = None;
        assert!(bare
            .validate()
            .unwrap_err()
            .to_string()
            .contains("declared"));
        let source = || DecisionSource {
            objective: "x".into(),
            qualified: false,
            digest: None,
        };
        for (structure, draws, reason) in [
            ([1, 0], &draws[..], "coefficient"),
            ([1, 1], &[], "a decision reads at least one draw"),
        ] {
            let refused = decide(
                &prepared.dictionary,
                &prepared.axes,
                &population,
                &structure,
                draws,
                &decision,
                source(),
            );
            assert!(refused.unwrap_err().to_string().contains(reason));
        }
    }

    // A free export holds nothing; one with Omega held names the blocks.
    let free = export(&inputs(&[1, 1], ExportNuisance::Free)).unwrap();
    assert!(free.held.is_none() && free.record.held_digest.is_none());
    let tight = export(&inputs(&[1, 0], ExportNuisance::HeldWithOmega)).unwrap();
    assert_eq!(tight.record.groups.len(), 1);
    assert!(serde_json::to_string(&tight.held)
        .unwrap()
        .contains("random_effect_group"));
    assert_ne!(
        tight.record.package_semantic_hash,
        exported.record.package_semantic_hash
    );
    // The base structure has nothing to shrink.
    let error = export(&inputs(&[0, 0], ExportNuisance::Free)).unwrap_err();
    assert!(error.to_string().contains("no candidate coefficient"));
}

/// Fails under: one flat factor, or one held group, over a whole block-diagonal block. Each of a
/// block-diagonal Omega's blocks is a covariance unit of its own, and a factor over several is
/// refused by the prior's resolution ("not one covariance unit"), so a direct fit of the export
/// could not start (`validation/covariates_bayesian`'s design declares a diagonal Omega).
#[test]
fn a_block_diagonal_omega_is_exported_one_covariance_unit_at_a_time() {
    let base = base();
    let population = base.population.clone();
    let policy = RuntimePolicy::default();
    let request = request();
    let effects = base.fit.model.random_effects[0].effects.clone();
    assert!(effects.len() >= 2, "the fixture needs two effects");
    let diagonal = mantra_model::CovarianceStructure::BlockDiagonal {
        blocks: effects.iter().map(|effect| vec![effect.clone()]).collect(),
    };
    let (mut package, mut fit) = (base.package.clone(), base.fit.clone());
    for block in [
        &mut package.scientific_model.random_effects[0],
        &mut fit.model.random_effects[0],
    ] {
        block.structure = Some(diagonal.clone());
        // The fitted model carries Omega by its factor too; the diagonal one is declared alone.
        block.covariance_cholesky = None;
        let q = block.covariance.len();
        for i in 0..q {
            for j in 0..q {
                if i != j {
                    block.covariance[i][j] = 0.0;
                }
            }
        }
    }
    let bank = build_individual_bank(
        &BankInputs {
            package: &base.package,
            fit: (&base.fit).into(),
            population: &population,
            policy: &policy,
            parent: None,
        },
        &request,
    )
    .unwrap();
    let prepared = prepare_individual(
        &bank,
        &base.fit.model,
        &population,
        &request,
        "export",
        mantra_types::ReductionOrder::OrderedLeftFold,
    )
    .unwrap();
    let inputs = |nuisance| ExportInputs {
        package: &package,
        fit: &fit,
        bank: &bank,
        dictionary: &prepared.dictionary,
        structure: &[1, 1],
        coefficients: None,
        prior: serde_json::from_value(json!({"kind": "bayesian_group_lasso",
            "rate": {"kind": "gamma", "shape": 1.0, "rate": 0.1}}))
        .unwrap(),
        coefficient_scale: serde_json::from_value(json!("per_unit")).unwrap(),
        nuisance,
        source: ExportSource {
            kind: "full_dictionary".into(),
            report_digest: None,
        },
    };
    let free = export(&inputs(ExportNuisance::Free)).unwrap();
    let prior = serde_json::to_value(&free.prior).unwrap();
    let over_effects: Vec<usize> = prior["factors"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|factor| {
            factor
                .get("effects")
                .and_then(|e| e.as_array())
                .map(Vec::len)
        })
        .filter(|count| *count > 0)
        .collect();
    assert_eq!(over_effects, vec![1; effects.len()], "{prior}");
    let held = export(&inputs(ExportNuisance::HeldWithOmega)).unwrap();
    let text = serde_json::to_string(held.held.as_ref().unwrap()).unwrap();
    assert_eq!(
        text.matches("random_effect_group").count(),
        effects.len(),
        "{text}"
    );
}

/// Fails under: an export that needs a drawn bank (a base fit a bank refuses could then start no
/// direct fit, which needs none), a structure read from the fit alone that differs from the
/// bank's, or one that passes for a bank. With no bank the package, prior and held request are
/// the bank's export to the byte and the record says no bank was read; a fit that did not
/// converge is refused by the bank and still gives the structure, named with the bank's reason.
#[test]
fn an_export_needs_no_bank_and_says_so() {
    use mantra_postre::individual::{structure_only_bank, STRUCTURE_ONLY};
    let base = base();
    let population = base.population.clone();
    let policy = RuntimePolicy::default();
    let request = request();
    let exported = |fit: &mantra_fit::FitResult, drawn: bool| {
        let inputs = BankInputs {
            package: &base.package,
            fit: fit.into(),
            population: &population,
            policy: &policy,
            parent: None,
        };
        let bank = if drawn {
            build_individual_bank(&inputs, &request)?
        } else {
            structure_only_bank(&inputs, &request)?
        };
        let prepared = prepare_individual(
            &bank,
            &fit.model,
            &population,
            &request,
            "export",
            mantra_types::ReductionOrder::OrderedLeftFold,
        )?;
        export(&ExportInputs {
            package: &base.package,
            fit,
            bank: &bank,
            dictionary: &prepared.dictionary,
            structure: &[1, 1],
            coefficients: None,
            prior: serde_json::from_value(json!({"kind": "bayesian_group_lasso",
                "rate": {"kind": "gamma", "shape": 1.0, "rate": 0.1}}))
            .unwrap(),
            coefficient_scale: serde_json::from_value(json!("per_column_sd")).unwrap(),
            nuisance: ExportNuisance::HeldAsBank,
            source: ExportSource {
                kind: "full_dictionary".into(),
                report_digest: None,
            },
        })
        .map(|export| (export, bank))
    };
    let (with_bank, drawn) = exported(&base.fit, true).unwrap();
    let (without, structure) = exported(&base.fit, false).unwrap();
    assert!(!drawn.is_structure_only() && structure.is_structure_only());
    assert!(!structure.checks.passed);
    assert_eq!(structure.checks.problems, vec![STRUCTURE_ONLY.to_string()]);
    assert_eq!(without.package, with_bank.package);
    assert_eq!(without.prior, with_bank.prior);
    assert_eq!(without.held, with_bank.held);
    assert!(with_bank.record.no_bank.is_none());
    assert!(without
        .record
        .no_bank
        .as_ref()
        .unwrap()
        .starts_with(STRUCTURE_ONLY));
    assert_ne!(without.record.bank_digest, with_bank.record.bank_digest);

    let mut unconverged = base.fit.clone();
    unconverged.converged = false;
    let refused = exported(&unconverged, true).err().unwrap().to_string();
    assert!(
        refused.contains("a bank needs a qualified base fit"),
        "{refused}"
    );
    let (still, _) = exported(&unconverged, false).unwrap();
    let said = still.record.no_bank.unwrap();
    assert!(said.contains("it did not converge"), "{said}");
}
