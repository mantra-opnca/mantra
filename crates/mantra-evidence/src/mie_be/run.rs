//! The MIE analysis of one study (issue #237): static validation, the fit gate, the kernel and the
//! decision, assembled into the report. The design evaluator calls the same function on every
//! simulated study.

use mantra_data::{CanonicalEventDocument, SegmentedPopulation};
use mantra_fit::{AnyFitResult, UncertaintyEnsemble};
use mantra_model::{ModelPackage, RuntimePolicy};
use mantra_types::{MantraError, Result};

use crate::mie_be::counterfactual::counterfactuals;
use crate::mie_be::decision::{decide_metrics, decide_overall, Verdict};
use crate::mie_be::kernel::{run_kernel, STREAM_RUN};
use crate::mie_be::report::{
    Denominators, Estimand, FitGate, InputProvenance, MieBeReport, ModelIdentity, StreamProvenance,
    MIE_BE_REPORT_SCHEMA, NON_CLAIMS,
};
use crate::mie_be::request::{MieBeRequest, SimulationTarget};
use crate::mie_be::roles::validate_roles;

/// What one MIE analysis reads.
pub struct MieBeInputs<'a> {
    /// The prespecified analysis package the fit was run on.
    pub package: &'a ModelPackage,
    /// The observed study.
    pub study: &'a SegmentedPopulation,
    pub fit: &'a AnyFitResult,
    pub ensemble: &'a UncertaintyEnsemble,
    /// The counterfactual template.
    pub scenario: &'a CanonicalEventDocument,
    pub request: &'a MieBeRequest,
    pub policy: &'a RuntimePolicy,
}

/// The fit gate: converged, no boundary diagnostic, no flagged Laplace block. A gate that is not
/// met makes the decision indeterminate by name; the analysis is still reported.
fn fit_gate(inputs: &MieBeInputs<'_>, plan: &mantra_model::ExecutableModelPlan) -> FitGate {
    let fit = inputs.fit;
    let flagged_blocks: Vec<String> = fit
        .conditional_hessian_audit()
        .map(|audit| {
            audit
                .flagged
                .iter()
                .map(|block| block.block.clone())
                .collect()
        })
        .unwrap_or_default();
    let mut reasons = Vec::new();
    if !fit.converged() {
        reasons.push("the fit did not converge".to_string());
    }
    if !fit.boundary_diagnostics().is_empty() {
        reasons.push(format!(
            "the fit reports {} boundary diagnostic(s)",
            fit.boundary_diagnostics().len()
        ));
    }
    if !flagged_blocks.is_empty() {
        reasons.push(format!(
            "{} Laplace block(s) nearly singular against their prior",
            flagged_blocks.len()
        ));
    }
    let request = inputs.request;
    let drawn = matches!(request.target, SimulationTarget::Population { .. });
    let mut disposition = vec![format!(
        "between-subject effects ({}): estimated; {}",
        plan.eta_dimension(),
        if drawn {
            "drawn per virtual subject from each draw's Omega, the same draw under test and \
             reference"
        } else {
            "at zero (typical subject)"
        }
    )];
    if plan.occasion_block.is_some() {
        disposition.push(format!(
            "between-occasion effects ({}): estimated; {}",
            plan.kappa_dimension(),
            match (drawn, request.iov_pairing) {
                (false, _) => "at zero (typical subject)".to_string(),
                (true, Some(pairing)) => format!("`{}` pairing", pairing.name()),
                (true, None) => "no pairing declared".to_string(),
            }
        ));
    }
    if plan.period_block.is_some() {
        disposition.push(format!(
            "period-level effects ({}): as the between-occasion effects",
            plan.period_dimension()
        ));
    }
    disposition.push("residual error: off (metrics of the latent trajectory)".into());
    FitGate {
        met: reasons.is_empty(),
        latent_structure: fit.latent_structure().name().into(),
        objective: fit.objective_name(),
        converged: fit.converged(),
        boundary_diagnostics: fit.boundary_diagnostics().to_vec(),
        flagged_blocks,
        random_effect_disposition: disposition,
        reasons,
    }
}

/// The MIE analysis of one study.
pub fn analyse(inputs: &MieBeInputs<'_>) -> Result<MieBeReport> {
    let request = inputs.request;
    request.validate()?;
    let mut fitted_package = inputs.package.clone();
    fitted_package.scientific_model = inputs.fit.model().clone();
    let source_model_hash = inputs.package.semantic_hash()?;
    let fitted_model_hash = fitted_package.semantic_hash()?;
    let provenance = &inputs.ensemble.provenance;
    if provenance.source_model_hash != source_model_hash
        || provenance.fitted_model_hash != fitted_model_hash
    {
        return Err(MantraError::Validation(
            "the uncertainty ensemble is not of this package and fit".into(),
        ));
    }
    if !provenance.qualified && !request.allow_unqualified_uncertainty {
        return Err(MantraError::Validation(
            "the uncertainty report is unqualified and the request does not allow it \
             (allow_unqualified_uncertainty)"
                .into(),
        ));
    }
    let plan = mantra_fit::compile_with_held(&fitted_package, inputs.fit.held(), inputs.study)?;
    if matches!(
        inputs.fit.latent_structure(),
        mantra_fit::LatentStructure::Group
            | mantra_fit::LatentStructure::GroupChain
            | mantra_fit::LatentStructure::GroupOccasion
    ) {
        return Err(MantraError::Unsupported(
            "an MIE analysis is defined for single-level and occasion-level fits".into(),
        ));
    }
    if matches!(request.target, SimulationTarget::Population { .. })
        && (plan.occasion_block.is_some() || plan.period_block.is_some())
        && request.iov_pairing.is_none()
    {
        return Err(MantraError::Validation(
            "the plan has occasion-level effects and the population target needs a declared \
             iov_pairing (zero, shared or independent)"
                .into(),
        ));
    }
    let roles = validate_roles(request, &plan, inputs.study)?;
    let gate = fit_gate(inputs, &plan);
    let counterfactuals = counterfactuals(inputs.scenario, request)?;
    let draws = run_kernel(
        request,
        &counterfactuals,
        &inputs.ensemble.members,
        inputs.policy,
    )?;
    let metrics = decide_metrics(request, &draws);
    let gate_reason = (!gate.met).then(|| gate.reasons.join("; "));
    let decision = decide_overall(request, &metrics, gate_reason.as_deref());
    let count = |verdict: Verdict| metrics.iter().filter(|m| m.verdict == verdict).count();
    let pairs = |field: fn(&crate::mie_be::kernel::MetricDraw) -> usize| -> usize {
        draws
            .iter()
            .flat_map(|draw| draw.metrics.iter())
            .map(field)
            .sum()
    };
    let draws_without_plan = draws.iter().filter(|draw| draw.failed.is_some()).count();
    let denominators = Denominators {
        draws_requested: draws.len(),
        draws_with_plan: draws.len() - draws_without_plan,
        draws_without_plan,
        pairs_requested: pairs(|metric| metric.pairs_requested),
        pairs_successful: pairs(|metric| metric.pairs_successful),
        pairs_failed: pairs(|metric| metric.pairs_failed),
        metrics_passed: count(Verdict::Pass),
        metrics_failed: count(Verdict::Fail),
        metrics_indeterminate: count(Verdict::Indeterminate),
    };
    let (target, virtual_subjects) = match request.target {
        SimulationTarget::Typical => ("typical".to_string(), 1),
        SimulationTarget::Population { virtual_subjects } => {
            ("population".to_string(), virtual_subjects)
        }
    };
    Ok(MieBeReport {
        schema_version: MIE_BE_REPORT_SCHEMA.into(),
        non_claims: NON_CLAIMS.into(),
        inputs: InputProvenance {
            source_model_hash,
            fitted_model_hash: fitted_model_hash.clone(),
            study_fingerprint: mantra_data::scenario_fingerprint(inputs.study)?,
            scenario_fingerprint: mantra_data::scenario_fingerprint(&counterfactuals.reference)?,
            engine_version: env!("CARGO_PKG_VERSION").into(),
        },
        request: request.clone(),
        prespecification_note: format!(
            "caller-declared provenance (declared: {}), recorded and not verified",
            request.prespecification.declared
        ),
        roles,
        fit_gate: gate,
        uncertainty: provenance.clone(),
        estimand: Estimand {
            target,
            virtual_subjects,
            iov_pairing: request
                .iov_pairing
                .map(|pairing| pairing.name().to_string()),
            order_of_operations: "per parameter draw: each virtual subject's test and reference \
metric of the residual-free trajectory under the same between-subject effects, the mean of the \
paired log ratios over the draw's subjects exponentiated; then the empirical interval of those \
GMRs across draws"
                .into(),
            counterfactuals: "test and reference scenarios from one template, differing only in \
the formulation covariate; period and sequence held at their reference levels"
                .into(),
        },
        models: vec![ModelIdentity {
            model_id: inputs.fit.model().id.0.clone(),
            model_hash: fitted_model_hash,
            weight: 1.0,
            selection: "single prespecified model".into(),
            candidate_pool: None,
        }],
        draws,
        metrics,
        decision,
        denominators,
        streams: StreamProvenance {
            run: STREAM_RUN.into(),
            seed: request.seed,
            keys: "KeyedRng(seed, mie-be-v1, draw position, virtual/<j>, mie_be/iiv | \
mie_be/iov:<group> | mie_be/iov:<formulation>:<group> | mie_be/period[:<formulation>]:<group>)"
                .into(),
            threads: inputs.policy.num_threads,
            numerical_mode: format!("{:?}", inputs.policy.execution.numerical_mode),
        },
    })
}
