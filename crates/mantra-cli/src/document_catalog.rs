//! The document catalog's registrations (issue #384, `docs/document-authoring.md`).
//!
//! This is the one list of MANTRA's registered contracts: `mantra schema` writes `schemas/` from it
//! and `mantra document` reads it. Each entry is generated from its owning type, states the role
//! the contract plays, and (in `document_adapters.rs`) the owner functions that judge it beyond its
//! shape, the context those can check against, the command arguments that consume it and its
//! presentation hints. An entry's key is its schema file's stem.

use super::*;
use mantra_document::catalog::{Catalog, Entry, Role, Typed};
use serde::de::DeserializeOwned;
use std::sync::OnceLock;

/// One registration: the schema generated from `T`, and `T`'s deserializer as the entry's typed
/// reader.
pub(crate) fn reg<T: JsonSchema + DeserializeOwned + 'static>(
    role: Role,
    key: &str,
    id: &str,
    title: &str,
) -> Result<Entry> {
    let schema = contract_schema::<T>(id, title)?;
    let mut entry = Entry::new(key, role, std::any::type_name::<T>(), schema);
    entry.deserialize = Some(Box::new(|value| {
        serde_json::from_value::<T>(value.clone())
            .map(|_| Typed::default())
            .map_err(|error| error.to_string())
    }));
    Ok(entry)
}

/// `entry` read under its earlier `versions` too. Those named coordinates by label, and a label is
/// refused where it is resolved, with the typed form to write (issue #507).
fn also_reads(mut entry: Entry, versions: &[&str]) -> Entry {
    let current = entry.schema["properties"]["schema_version"]["const"].take();
    let mut accepted: Vec<serde_json::Value> = versions.iter().map(|v| json!(v)).collect();
    accepted.push(current);
    entry.schema["properties"]["schema_version"] = json!({
        "description": "The last listed version is the one to write; an earlier one is read.",
        "enum": accepted
    });
    entry
        .legacy_versions
        .extend(versions.iter().map(|v| v.to_string()));
    entry
}

/// A registration whose type no command reads back, so it has no typed reader.
pub(crate) fn reg_unread<T: JsonSchema + 'static>(
    role: Role,
    key: &str,
    id: &str,
    title: &str,
) -> Result<Entry> {
    let schema = contract_schema::<T>(id, title)?;
    Ok(Entry::new(key, role, std::any::type_name::<T>(), schema))
}

/// Every registered contract, in the order `schemas/README.md` grew.
pub(crate) fn registrations() -> Result<Vec<Entry>> {
    // Built whole, then collected once: a registration fails only on a schema that does not
    // generate, and the first such failure in this order is the one reported.
    let entries: Vec<Result<Entry>> = vec![
        reg::<model::ModelPackage>(
            Role::Both,
            "model-package",
            model::MODEL_PACKAGE_SCHEMA,
            "MANTRA model package",
        ),
        reg::<progress::event::ProgressEvent>(
            Role::StreamRow,
            "progress-event",
            progress::event::SCHEMA_VERSION,
            "MANTRA progress event",
        ),
        reg::<model::composition::document::ModelComposition>(
            Role::Input,
            "model-composition",
            model::composition::document::MODEL_COMPOSITION_SCHEMA,
            "MANTRA model composition",
        ),
        reg::<fit::composition_stage::CompositionStageRequest>(
            Role::Input,
            "composition-stage",
            fit::composition_stage::COMPOSITION_STAGE_SCHEMA,
            "MANTRA composition stage request",
        ),
        reg::<fit::composition_stage::StageRecord>(
            Role::Output,
            "composition-stage-record",
            fit::composition_stage::COMPOSITION_STAGE_SCHEMA,
            "MANTRA composition stage record",
        ),
        reg::<model::composition::flatten::CompositionRecord>(
            Role::Output,
            "composition-record",
            model::composition::flatten::COMPOSITION_RECORD_SCHEMA,
            "MANTRA composition record",
        ),
        reg::<data::CanonicalEventDocument>(
            Role::Both,
            "events",
            data::EVENTS_SCHEMA,
            "MANTRA canonical event document",
        ),
        reg::<data::DataBindingProfile>(
            Role::Input,
            "data-binding",
            data::DATA_BINDING_SCHEMA,
            "MANTRA executable CSV data-binding profile",
        ),
        reg::<data::DataBindingReport>(
            Role::Output,
            "data-binding-report",
            data::DATA_BINDING_REPORT_SCHEMA,
            "MANTRA CSV data-binding report",
        ),
        reg::<data::adppk::AdppkImportRequest>(
            Role::Input,
            "adppk-import",
            data::adppk::ADPPK_IMPORT_SCHEMA,
            "MANTRA CDISC ADPPK import request",
        ),
        reg::<data::adppk::AdppkImportReport>(
            Role::Output,
            "adppk-import-report",
            data::adppk::ADPPK_IMPORT_REPORT_SCHEMA,
            "MANTRA CDISC ADPPK import report",
        ),
        reg::<identifiability::IdentifiabilityRequest>(
            Role::Input,
            "identifiability-request",
            identifiability::IDENTIFIABILITY_REQUEST_SCHEMA,
            "MANTRA identifiability request",
        )
        .map(|entry| also_reads(entry, &[identifiability::IDENTIFIABILITY_REQUEST_SCHEMA_V1ALPHA1])),
        reg::<identifiability::IdentifiabilityReport>(
            Role::Output,
            "identifiability-report",
            identifiability::IDENTIFIABILITY_REPORT_SCHEMA,
            "MANTRA identifiability report",
        ),
        reg::<identifiability::StructuralIdentifiabilityRequest>(
            Role::Input,
            "structural-identifiability-request",
            identifiability::STRUCTURAL_IDENTIFIABILITY_REQUEST_SCHEMA,
            "MANTRA structural identifiability request",
        ),
        reg::<identifiability::StructuralIdentifiabilityReport>(
            Role::Output,
            "structural-identifiability-report",
            identifiability::STRUCTURAL_IDENTIFIABILITY_REPORT_SCHEMA,
            "MANTRA structural identifiability report",
        ),
        reg::<mantra_api::effect_discovery::SampleRequest>(
            Role::Input,
            "effect-sample-request",
            mantra_api::effect_discovery::SAMPLE_REQUEST_SCHEMA,
            "MANTRA effect sample request",
        ),
        reg::<mantra_api::effect_discovery::EffectSamples>(
            Role::Output,
            "effect-samples",
            mantra_api::effect_discovery::SAMPLES_SCHEMA,
            "MANTRA typed effect samples",
        ),
        reg::<mantra_api::effect_discovery::ProposalRequest>(
            Role::Input,
            "effect-proposal-request",
            mantra_api::effect_discovery::REQUEST_SCHEMA,
            "MANTRA effect proposal request",
        ),
        reg::<mantra_api::effect_discovery::EffectProposal>(
            Role::Output,
            "effect-proposal",
            mantra_api::effect_discovery::PROPOSAL_SCHEMA,
            "MANTRA effect proposal",
        ),
        reg::<mantra_api::effect_discovery::RefitRequest>(
            Role::Input,
            "effect-refit-request",
            mantra_api::effect_discovery::REFIT_REQUEST_SCHEMA,
            "MANTRA effect refit request",
        ),
        reg::<mantra_api::effect_discovery::RefitReport>(
            Role::Output,
            "effect-refit-report",
            mantra_api::effect_discovery::REFIT_REPORT_SCHEMA,
            "MANTRA effect refit report",
        ),
        reg::<mantra_api::authoring::NetworkEdit>(
            Role::Input,
            "network-edit",
            mantra_api::authoring::NETWORK_EDIT_SCHEMA,
            "MANTRA network edit",
        ),
        reg::<Vec<mantra_api::authoring::TransformOperation>>(
            Role::Input,
            "transform-operations",
            "mantra.transform-operations/v1alpha1",
            "MANTRA transform operations",
        ),
        reg::<mantra_macros::ModelSource>(
            Role::Input,
            "model-source",
            mantra_macros::MODEL_SOURCE_SCHEMA,
            "MANTRA model source",
        ),
        reg::<mantra_macros::ExpansionReport>(
            Role::Output,
            "model-expansion",
            mantra_macros::MODEL_EXPANSION_SCHEMA,
            "MANTRA model expansion report",
        ),
        reg::<mantra_api::effect_discovery::ReplayRequest>(
            Role::Input,
            "network-replay-request",
            mantra_api::effect_discovery::REPLAY_REQUEST_SCHEMA,
            "MANTRA network replay request",
        ),
        reg::<mantra_api::effect_discovery::NetworkProposals>(
            Role::Input,
            "network-proposals",
            mantra_api::effect_discovery::NETWORK_PROPOSALS_SCHEMA,
            "MANTRA network proposals",
        ),
        reg::<mantra_api::effect_discovery::ReplayReport>(
            Role::Output,
            "network-replay-report",
            mantra_api::effect_discovery::REPLAY_REPORT_SCHEMA,
            "MANTRA network replay report",
        ),
        reg::<mantra_api::aggregation::request::PopulationDescription>(
            Role::Input,
            "population-description",
            mantra_api::aggregation::request::POPULATION_DESCRIPTION_SCHEMA,
            "MANTRA population description",
        ),
        reg::<mantra_api::aggregation::request::AggregationRequest>(
            Role::Input,
            "aggregation-request",
            mantra_api::aggregation::request::AGGREGATION_REQUEST_SCHEMA,
            "MANTRA aggregation request",
        ),
        reg::<mantra_api::qsp::QspProtocol>(
            Role::Input,
            "qsp-protocol",
            mantra_api::qsp::PROTOCOL_SCHEMA,
            "MANTRA QSP protocol",
        ),
        reg::<mantra_api::qsp::QspMeasurements>(
            Role::Input,
            "qsp-measurements",
            mantra_api::qsp::MEASUREMENTS_SCHEMA,
            "MANTRA QSP measurements",
        ),
        reg::<mantra_api::qsp::QspCalibrationRequest>(
            Role::Input,
            "qsp-calibration-request",
            mantra_api::qsp::CALIBRATION_REQUEST_SCHEMA,
            "MANTRA QSP calibration request",
        ),
        reg::<mantra_api::qsp::CompilationReport>(
            Role::Output,
            "qsp-compilation",
            mantra_api::qsp::compile::COMPILATION_SCHEMA,
            "MANTRA QSP compilation report",
        ),
        reg::<mantra_api::qsp::Trajectories>(
            Role::Output,
            "qsp-trajectories",
            mantra_api::qsp::TRAJECTORIES_SCHEMA,
            "MANTRA QSP trajectories",
        ),
        reg::<mantra_api::qsp::QspFitResult>(
            Role::Output,
            "qsp-fit-result",
            mantra_api::fit::deterministic_calibration::QSP_FIT_RESULT_SCHEMA,
            "MANTRA QSP calibration result",
        ),
        reg::<mantra_api::qsp::profile::QspProfileResult>(
            Role::Output,
            "qsp-profile-result",
            mantra_api::qsp::profile::QSP_PROFILE_RESULT_SCHEMA,
            "MANTRA QSP profile and local rank",
        ),
        reg::<mantra_api::qsp::cohort::CohortRequest>(
            Role::Input,
            "qsp-cohort-request",
            mantra_api::qsp::cohort::COHORT_REQUEST_SCHEMA,
            "MANTRA QSP virtual-patient cohort request",
        ),
        reg::<mantra_api::qsp::cohort::CohortReport>(
            Role::Output,
            "qsp-cohort-report",
            mantra_api::qsp::cohort::COHORT_REPORT_SCHEMA,
            "MANTRA QSP virtual-patient cohort report",
        ),
        reg::<mantra_api::qsp::cohort::LedgerHeader>(
            Role::StreamHeader,
            "qsp-cohort-ledger",
            mantra_api::qsp::cohort::COHORT_LEDGER_SCHEMA,
            "MANTRA QSP cohort ledger header line (first NDJSON line)",
        ),
        reg::<mantra_api::qsp::cohort::LedgerRow>(
            Role::StreamRow,
            "qsp-cohort-ledger-row",
            mantra_api::qsp::cohort::COHORT_LEDGER_ROW_SCHEMA,
            "MANTRA QSP cohort ledger row, one per candidate (NDJSON)",
        ),
        reg::<mantra_api::pbpk::PbpkSystem>(
            Role::Input,
            "pbpk-system",
            mantra_api::pbpk::SYSTEM_SCHEMA,
            "MANTRA PBPK system (physiology)",
        ),
        reg::<mantra_api::pbpk::PbpkCompound>(
            Role::Input,
            "pbpk-compound",
            mantra_api::pbpk::COMPOUND_SCHEMA,
            "MANTRA PBPK compound",
        ),
        reg::<mantra_api::pbpk::PbpkModel>(
            Role::Input,
            "pbpk-model",
            mantra_api::pbpk::MODEL_SCHEMA,
            "MANTRA PBPK model",
        ),
        reg::<mantra_api::pbpk::PbpkProtocol>(
            Role::Input,
            "pbpk-protocol",
            mantra_api::pbpk::PROTOCOL_SCHEMA,
            "MANTRA PBPK protocol (virtual trial)",
        ),
        reg::<mantra_api::pbpk::PbpkPopulation>(
            Role::Input,
            "pbpk-population",
            mantra_api::pbpk::POPULATION_SCHEMA,
            "MANTRA PBPK virtual population",
        ),
        reg::<mantra_api::pbpk::PbpkAnalysisRequest>(
            Role::Input,
            "pbpk-analysis-request",
            mantra_api::pbpk::ANALYSIS_REQUEST_SCHEMA,
            "MANTRA PBPK analysis request (calibration)",
        ),
        reg::<mantra_api::pbpk::CredibilityPlan>(
            Role::Input,
            "pbpk-credibility-plan",
            mantra_api::pbpk::CREDIBILITY_PLAN_SCHEMA,
            "MANTRA PBPK credibility plan",
        ),
        reg::<mantra_api::pbpk::CredibilityReport>(
            Role::Output,
            "pbpk-credibility-report",
            mantra_api::pbpk::CREDIBILITY_REPORT_SCHEMA,
            "MANTRA PBPK credibility report",
        ),
        reg::<mantra_api::pbpk::PopulationReport>(
            Role::Output,
            "pbpk-population-report",
            mantra_api::pbpk::POPULATION_REPORT_SCHEMA,
            "MANTRA PBPK population report",
        ),
        reg::<mantra_api::pbpk::TrialReport>(
            Role::Output,
            "pbpk-trial-report",
            mantra_api::pbpk::TRIAL_REPORT_SCHEMA,
            "MANTRA PBPK virtual trial report",
        ),
        reg::<mantra_api::pbpk::audit::AuditReport>(
            Role::Output,
            "pbpk-audit",
            mantra_api::pbpk::audit::AUDIT_SCHEMA,
            "MANTRA PBPK audit report",
        ),
        reg::<mantra_api::pbpk::CompiledPbpk>(
            Role::Output,
            "pbpk-certificate",
            mantra_api::pbpk::compile::CERTIFICATE_SCHEMA,
            "MANTRA PBPK translation certificate and construct map",
        ),
        reg::<mantra_api::qsp::surrogate::SurrogateCohortRequest>(
            Role::Input,
            "qsp-surrogate-cohort-request",
            mantra_api::qsp::surrogate::SURROGATE_COHORT_REQUEST_SCHEMA,
            "MANTRA QSP surrogate-screened cohort request",
        ),
        reg::<mantra_api::qsp::surrogate::SurrogateCohortReport>(
            Role::Output,
            "qsp-surrogate-cohort-report",
            mantra_api::qsp::surrogate::SURROGATE_COHORT_REPORT_SCHEMA,
            "MANTRA QSP surrogate-screened cohort report",
        ),
        reg::<mantra_api::qsp::abc::AbcRequest>(
            Role::Input,
            "qsp-abc-request",
            mantra_api::qsp::abc::ABC_REQUEST_SCHEMA,
            "MANTRA QSP ABC-SMC request",
        ),
        reg::<mantra_api::qsp::abc::AbcReport>(
            Role::Output,
            "qsp-abc-report",
            mantra_api::qsp::abc::ABC_REPORT_SCHEMA,
            "MANTRA QSP ABC-SMC posterior sample of one patient",
        ),
        reg::<mantra_api::qsp::posterior::QspPosteriorRequest>(
            Role::Input,
            "qsp-posterior-request",
            mantra_api::qsp::posterior::QSP_POSTERIOR_REQUEST_SCHEMA,
            "MANTRA QSP calibration posterior request",
        ),
        reg::<mantra_api::qsp::posterior::QspPosteriorResult>(
            Role::Output,
            "qsp-posterior-result",
            mantra_api::qsp::posterior::QSP_POSTERIOR_RESULT_SCHEMA,
            "MANTRA QSP calibration posterior sample",
        ),
        reg::<mantra_api::qsp::pareto::QspParetoRequest>(
            Role::Input,
            "qsp-pareto-request",
            mantra_api::qsp::pareto::QSP_PARETO_REQUEST_SCHEMA,
            "MANTRA QSP Pareto calibration request",
        ),
        reg::<mantra_api::qsp::pareto::QspParetoResult>(
            Role::Output,
            "qsp-pareto-result",
            mantra_api::qsp::pareto::QSP_PARETO_RESULT_SCHEMA,
            "MANTRA QSP Pareto calibration archive",
        ),
        reg::<mantra_api::qsp::reduction::ReductionRequest>(
            Role::Input,
            "reduction-request",
            mantra_api::qsp::reduction::REDUCTION_REQUEST_SCHEMA,
            "MANTRA model-reduction request: QoIs, tracing rules, calibration and gates",
        ),
        reg::<mantra_api::qsp::reduction::ReductionTrace>(
            Role::Output,
            "reduction-trace",
            mantra_api::qsp::reduction::REDUCTION_TRACE_SCHEMA,
            "MANTRA model-reduction trace: the weakest direction's geodesic branches",
        ),
        reg::<mantra_api::qsp::reduction::LimitDeclaration>(
            Role::Input,
            "reduction-limit",
            mantra_api::qsp::reduction::REDUCTION_LIMIT_SCHEMA,
            "MANTRA model-reduction limit declaration of a traced boundary",
        ),
        reg::<mantra_api::qsp::reduction::ReductionReport>(
            Role::Output,
            "reduction-report",
            mantra_api::qsp::reduction::REDUCTION_REPORT_SCHEMA,
            "MANTRA model-reduction report: candidate, approach, calibration and validation",
        ),
        reg::<mantra_api::qsp::vpop::VpopRequest>(
            Role::Input,
            "qsp-vpop-request",
            mantra_api::qsp::vpop::VPOP_REQUEST_SCHEMA,
            "MANTRA QSP virtual-population request",
        ),
        reg::<mantra_api::qsp::vpop::VpopReport>(
            Role::Output,
            "qsp-vpop",
            mantra_api::qsp::vpop::VPOP_REPORT_SCHEMA,
            "MANTRA QSP prevalence-weighted virtual population",
        ),
        reg::<mantra_api::qsp::vpop_simulation::VpopSimulation>(
            Role::Output,
            "qsp-vpop-simulation",
            mantra_api::qsp::vpop_simulation::VPOP_SIMULATION_SCHEMA,
            "MANTRA QSP virtual population simulated under a protocol",
        ),
        reg::<mantra_api::qsp::sensitivity::QspSensitivityResult>(
            Role::Output,
            "qsp-sensitivity-result",
            mantra_api::qsp::sensitivity::QSP_SENSITIVITY_RESULT_SCHEMA,
            "MANTRA QSP protocol-output sensitivity",
        ),
        reg::<mantra_api::discrimination::DiscriminationRequest>(
            Role::Input,
            "model-discrimination-request",
            mantra_api::discrimination::MODEL_DISCRIMINATION_REQUEST_SCHEMA,
            "MANTRA model discrimination request",
        ),
        reg::<mantra_api::discrimination::DiscriminationReport>(
            Role::Output,
            "model-discrimination-report",
            mantra_api::discrimination::MODEL_DISCRIMINATION_REPORT_SCHEMA,
            "MANTRA model discrimination report",
        ),
        reg::<mantra_api::discrimination::mapped::MappedReport>(
            Role::Output,
            "model-discrimination-mapped-report",
            mantra_api::discrimination::mapped::MAPPED_REPORT_SCHEMA,
            "MANTRA model discrimination mapped-power report",
        ),
        reg::<mantra_api::discrimination::parametric::ParametricReport>(
            Role::Output,
            "model-discrimination-parametric-report",
            mantra_api::discrimination::parametric::PARAMETRIC_REPORT_SCHEMA,
            "MANTRA model discrimination parametric-power report",
        ),
        reg::<mantra_api::discrimination::geometry::GeometryReport>(
            Role::Output,
            "model-discrimination-geometry-report",
            mantra_api::discrimination::geometry::GEOMETRY_REPORT_SCHEMA,
            "MANTRA model discrimination geometry report",
        ),
        reg_unread::<discriminate_cli::CheckReport>(
            Role::Output,
            "model-discrimination-check",
            discriminate_cli::CHECK_REPORT_SCHEMA,
            "MANTRA model discrimination check",
        ),
        reg_unread::<aggregate_cli::CheckReport>(
            Role::Output,
            "aggregation-check",
            aggregate_cli::CHECK_REPORT_SCHEMA,
            "MANTRA aggregation check",
        ),
        reg::<mantra_api::aggregation::report::MomentsReport>(
            Role::Output,
            "aggregation-moments",
            mantra_api::aggregation::report::MOMENTS_REPORT_SCHEMA,
            "MANTRA aggregation moments report",
        ),
        reg::<mantra_api::aggregation::report::EvaluationReport>(
            Role::Output,
            "aggregation-evaluation",
            mantra_api::aggregation::report::EVALUATION_REPORT_SCHEMA,
            "MANTRA aggregation evaluation report",
        ),
        reg::<mantra_api::aggregation::report::FitReport>(
            Role::Output,
            "aggregation-fit",
            mantra_api::aggregation::report::FIT_REPORT_SCHEMA,
            "MANTRA aggregation fit report",
        ),
        reg::<mantra_api::causal_er::CausalErRequest>(
            Role::Input,
            "causal-er-request",
            mantra_api::causal_er::CAUSAL_ER_REQUEST_SCHEMA,
            "MANTRA causal exposure-response request",
        ),
        reg::<mantra_api::causal_er::CausalErReport>(
            Role::Output,
            "causal-er-report",
            mantra_api::causal_er::CAUSAL_ER_REPORT_SCHEMA,
            "MANTRA causal exposure-response report",
        ),
        reg::<mantra_api::postre::PostreRequest>(
            Role::Input,
            "postre-request",
            mantra_api::postre::POSTRE_REQUEST_SCHEMA,
            "MANTRA PostRe likelihood-surface request",
        ),
        reg::<mantra_api::postre::SurfaceBank>(
            Role::Output,
            "postre-bank",
            mantra_api::postre::POSTRE_BANK_SCHEMA,
            "MANTRA PostRe subject-surface bank (research)",
        ),
        reg::<mantra_api::postre::individual::IndividualBank>(
            Role::Output,
            "postre-draw-bank",
            mantra_api::postre::individual::POSTRE_DRAW_BANK_SCHEMA,
            "MANTRA PostRe draw bank",
        ),
        reg::<mantra_api::postre::surface::SurfaceReport>(
            Role::Output,
            "postre-surface-report",
            mantra_api::postre::surface::POSTRE_SURFACE_REPORT_SCHEMA,
            "MANTRA PostRe subject-surface report (research)",
        ),
        reg::<mantra_api::postre::select::SelectionReport>(
            Role::Output,
            "postre-selection",
            mantra_api::postre::select::POSTRE_SELECTION_SCHEMA,
            "MANTRA PostRe recycled selection (research)",
        ),
        reg::<mantra_api::postre::methods::StepwiseReport>(
            Role::Output,
            "postre-stepwise",
            mantra_api::postre::methods::POSTRE_STEPWISE_SCHEMA,
            "MANTRA PostRe recycled stepwise selection",
        ),
        reg::<mantra_api::postre::methods::LassoReport>(
            Role::Output,
            "postre-lasso",
            mantra_api::postre::methods::POSTRE_LASSO_SCHEMA,
            "MANTRA PostRe recycled group LASSO (research)",
        ),
        reg::<mantra_api::postre::full_model::FullModelReport>(
            Role::Output,
            "postre-full-model",
            mantra_api::postre::full_model::POSTRE_FULL_MODEL_SCHEMA,
            "MANTRA PostRe full model on the bank",
        ),
        reg::<mantra_api::postre::frem_bank::FremBankReport>(
            Role::Output,
            "postre-frem-bank",
            mantra_api::postre::frem_bank::POSTRE_FREM_BANK_SCHEMA,
            "MANTRA PostRe FREM on the draw bank",
        ),
        reg::<mantra_api::postre::projpred::ProjpredReport>(
            Role::Output,
            "postre-projpred",
            mantra_api::postre::projpred::POSTRE_PROJPRED_SCHEMA,
            "MANTRA PostRe projection predictive selection on the draw bank (research)",
        ),
        reg::<mantra_api::postre::export::ExportRecord>(
            Role::Output,
            "postre-export",
            mantra_api::postre::export::POSTRE_EXPORT_SCHEMA,
            "MANTRA PostRe export record: a structure, prior and held request for a direct Bayesian fit (issue #379, research)",
        ),
        reg::<mantra_api::postre::decide::DecisionReport>(
            Role::Output,
            "postre-decision",
            mantra_api::postre::decide::POSTRE_DECISION_SCHEMA,
            "MANTRA PostRe selection decision from posterior draws (issue #379, research)",
        ),
        reg::<fit::posterior_sampling::held_out::HeldOutDensityRequest>(
            Role::Input,
            "held-out-density-request",
            fit::posterior_sampling::held_out::HELD_OUT_DENSITY_REQUEST_SCHEMA,
            "MANTRA held-out predictive density request (issue #379)",
        ),
        reg::<fit::posterior_sampling::held_out::HeldOutDensityReport>(
            Role::Output,
            "held-out-density",
            fit::posterior_sampling::held_out::HELD_OUT_DENSITY_SCHEMA,
            "MANTRA held-out predictive density report: posterior predictive or plug-in (issue #379)",
        ),
        reg::<fit::ConventionalTrustRegion>(
            Role::Input,
            "conventional-trust-region",
            fit::CONVENTIONAL_TRUST_REGION_SCHEMA,
            "MANTRA box and units of rtr's conventional trust-region step (issue #413)",
        ),
        reg::<crate::evaluate_point_cli::EvaluationPoint>(
            Role::Input,
            "evaluation-point",
            crate::evaluate_point_cli::EVALUATION_POINT_SCHEMA,
            "MANTRA evaluation point: parameter values, covariance and eta of a single-level model (issue #248)",
        ),
        reg::<crate::evaluate_point_cli::PointEvaluation>(
            Role::Output,
            "point-evaluation",
            crate::evaluate_point_cli::POINT_EVALUATION_SCHEMA,
            "MANTRA LaplaceContinuous objective, eta derivatives and population gradient and Hessian at a point (issue #248)",
        ),
        reg::<fit::group_lasso::GroupLassoRequest>(
            Role::Input,
            "group-lasso-request",
            fit::group_lasso::GROUP_LASSO_REQUEST_SCHEMA,
            "MANTRA group-LASSO request of the group-lasso optimizer (issue #368)",
        ),
        reg::<mantra_api::postre::library_search::LibrarySearchReport>(
            Role::Output,
            "postre-library-search",
            mantra_api::postre::library_search::POSTRE_LIBRARY_SEARCH_SCHEMA,
            "MANTRA PostRe sparse-library effect search on the draw bank (research)",
        ),
        reg::<mantra_api::screening::covariate_search::search::CovariateSearchReport>(
            Role::Output,
            "covariate-search",
            mantra_api::screening::covariate_search::search::COVARIATE_SEARCH_SCHEMA,
            "MANTRA sample-based covariate search (research)",
        ),
        reg::<mantra_api::postre::refit::RefitReport>(
            Role::Output,
            "postre-refit",
            mantra_api::postre::refit::POSTRE_REFIT_SCHEMA,
            "MANTRA PostRe exact refits (research)",
        ),
        reg::<mantra_api::postre::BankCheckReport>(
            Role::Output,
            "postre-bank-check",
            mantra_api::postre::POSTRE_BANK_CHECK_SCHEMA,
            "MANTRA PostRe bank check",
        ),
        reg::<mantra_api::evidence::mie_be::MieBeRequest>(
            Role::Input,
            "mie-bioequivalence-request",
            mantra_api::evidence::mie_be::MIE_BE_REQUEST_SCHEMA,
            "MANTRA MIE bioequivalence request",
        ),
        reg::<mantra_api::evidence::mie_be::MieBeReport>(
            Role::Output,
            "mie-bioequivalence-report",
            mantra_api::evidence::mie_be::MIE_BE_REPORT_SCHEMA,
            "MANTRA MIE bioequivalence report",
        ),
        reg::<mantra_api::averaging::ModelAveragingRequest>(
            Role::Input,
            "model-averaging-request",
            mantra_api::averaging::MODEL_AVERAGING_REQUEST_SCHEMA,
            "MANTRA model-averaging request",
        ),
        reg::<mantra_api::averaging::ModelAveragingReport>(
            Role::Output,
            "model-averaging-report",
            mantra_api::averaging::MODEL_AVERAGING_REPORT_SCHEMA,
            "MANTRA model-averaging report",
        ),
        reg::<mantra_api::geometric_residuals::GeometricResidualRequest>(
            Role::Input,
            "geometric-residual-request",
            mantra_api::geometric_residuals::GEOMETRIC_RESIDUAL_REQUEST_SCHEMA,
            "MANTRA geometric-residual request",
        ),
        reg::<mantra_api::geometric_residuals::GeometricResidualReport>(
            Role::Output,
            "geometric-residual-report",
            mantra_api::geometric_residuals::GEOMETRIC_RESIDUAL_REPORT_SCHEMA,
            "MANTRA geometric-residual report",
        ),
        reg::<mantra_api::mmf::MmfRequest>(
            Role::Input,
            "mmf-request",
            mantra_api::mmf::MMF_REQUEST_SCHEMA,
            "MANTRA Model Master File request",
        ),
        reg::<mantra_api::mmf::MmfEvidencePlan>(
            Role::Input,
            "mmf-evidence-plan",
            mantra_api::mmf::MMF_EVIDENCE_PLAN_SCHEMA,
            "MANTRA Model Master File evidence plan",
        ),
        reg::<mantra_api::mmf::MmfAssessment>(
            Role::Input,
            "mmf-assessment",
            mantra_api::mmf::MMF_ASSESSMENT_SCHEMA,
            "MANTRA Model Master File assessment",
        ),
        reg::<mantra_api::mmf::MmfExportManifest>(
            Role::Output,
            "mmf-export-manifest",
            mantra_api::mmf::MMF_EXPORT_MANIFEST_SCHEMA,
            "MANTRA Model Master File export manifest",
        ),
        reg::<mantra_api::design::mie_be::MieBeDesignRequest>(
            Role::Input,
            "mie-bioequivalence-design-request",
            mantra_api::design::mie_be::MIE_BE_DESIGN_REQUEST_SCHEMA,
            "MANTRA MIE bioequivalence design request",
        ),
        reg::<mantra_api::design::mie_be::MieBeDesignReport>(
            Role::Output,
            "mie-bioequivalence-design-report",
            mantra_api::design::mie_be::MIE_BE_DESIGN_REPORT_SCHEMA,
            "MANTRA MIE bioequivalence design report",
        ),
        reg::<benchmark::FitBenchmarkRequest>(
            Role::Input,
            "fit-benchmark-request",
            benchmark::FIT_BENCHMARK_REQUEST_SCHEMA,
            "MANTRA fit benchmark request",
        ),
        reg::<benchmark::FitBenchmarkReport>(
            Role::Output,
            "fit-benchmark-report",
            benchmark::FIT_BENCHMARK_REPORT_SCHEMA,
            "MANTRA fit benchmark report",
        ),
        reg::<geometry::GeometryRequest>(
            Role::Input,
            "geometry-request",
            geometry::GEOMETRY_REQUEST_SCHEMA,
            "MANTRA geometry analysis request",
        ),
        reg::<geometry::GeometryReport>(
            Role::Output,
            "geometry-report",
            geometry::GEOMETRY_REPORT_SCHEMA,
            "MANTRA declared information geometry report",
        ),
        reg::<geometry::laplace_adequacy::LaplaceAdequacyReport>(
            Role::Output,
            "laplace-adequacy-report",
            geometry::laplace_adequacy::LAPLACE_ADEQUACY_REPORT_SCHEMA,
            "MANTRA per-subject Laplace-adequacy report (issue #252)",
        ),
        // Issues #255 and #422: the request reads its earlier versions losslessly, so the schema
        // admits exactly the three (the engine refuses an earlier document that uses a later
        // field: a v1alpha2 one, a composite-score target).
        reg::<engine::derived_metrics::DerivedMetricRequest>(
            Role::Input,
            "derived-metric-request",
            engine::derived_metrics::DERIVED_METRIC_REQUEST_SCHEMA_V1ALPHA3,
            "MANTRA derived-metric analysis request (issues #64, #255 and #422)",
        )
        .map(|mut entry| {
            entry.schema["properties"]["schema_version"] = json!({
                "description": "`mantra.derived-metric-request/v1alpha3`, or `v1alpha2` or \
                    `v1alpha1` for a request that uses none of the later fields.",
                "enum": [
                    engine::derived_metrics::DERIVED_METRIC_REQUEST_SCHEMA_V1ALPHA1,
                    engine::derived_metrics::DERIVED_METRIC_REQUEST_SCHEMA,
                    engine::derived_metrics::DERIVED_METRIC_REQUEST_SCHEMA_V1ALPHA3,
                ]
            });
            entry.legacy_versions.extend([
                engine::derived_metrics::DERIVED_METRIC_REQUEST_SCHEMA_V1ALPHA1.into(),
                engine::derived_metrics::DERIVED_METRIC_REQUEST_SCHEMA.into(),
            ]);
            entry
        }),
        reg::<engine::derived_metrics::DerivedMetricReport>(
            Role::Output,
            "derived-metric-report",
            engine::derived_metrics::DERIVED_METRIC_REPORT_SCHEMA,
            "MANTRA derived-metric analysis report with typed statuses and certificates",
        ),
        reg::<engine::model_events::ModelEventTrace>(
            Role::Output,
            "model-event-trace",
            engine::model_events::MODEL_EVENT_TRACE_SCHEMA,
            "MANTRA model-event trace: the events a model's rules generate (issue #194)",
        ),
        reg::<engine::simulation_draws::SimulationDraws>(
            Role::Input,
            "simulation-draws",
            engine::simulation_draws::SIMULATION_DRAWS_SCHEMA,
            "MANTRA simulation draws: random effects and residual draws a simulation is given \
                 (issue #326)",
        ),
        reg::<engine::output_trace::OutputTraceRequest>(
            Role::Input,
            "output-trace-request",
            engine::output_trace::OUTPUT_TRACE_REQUEST_SCHEMA,
            "MANTRA model-output trace request (issue #100)",
        ),
        reg::<engine::output_trace::OutputTraceReport>(
            Role::Output,
            "output-trace-report",
            engine::output_trace::OUTPUT_TRACE_REPORT_SCHEMA,
            "MANTRA model-output trace report with typed row statuses and provenance",
        ),
        reg::<design::DecisionRequest>(
            Role::Input,
            "decision-request",
            design::DECISION_REQUEST_SCHEMA,
            "MANTRA decision-analysis request (issue #66)",
        ),
        reg::<design::DecisionReport>(
            Role::Output,
            "decision-report",
            design::DECISION_REPORT_SCHEMA,
            "MANTRA decision-analysis report with candidates, criteria and selection",
        ),
        reg::<design::DecisionSensitivityReport>(
            Role::Output,
            "decision-sensitivity-report",
            design::DECISION_SENSITIVITY_REPORT_SCHEMA,
            "MANTRA decision sensitivities: criterion gradients with differentiability \
certificates",
        ),
        reg::<explore::ExplorationRequest>(
            Role::Input,
            "surface-exploration-request",
            explore::SURFACE_EXPLORATION_REQUEST_SCHEMA,
            "MANTRA surface-exploration request: slices and profiles (issue #65)",
        )
        .map(|entry| also_reads(entry, &[explore::SURFACE_EXPLORATION_REQUEST_SCHEMA_V1ALPHA1])),
        reg::<explore::ExplorationReport>(
            Role::Output,
            "surface-exploration-report",
            explore::SURFACE_EXPLORATION_REPORT_SCHEMA,
            "MANTRA surface-exploration report with denominators and summaries (issue #65)",
        ),
        reg::<explore::PointRecord>(
            Role::StreamRow,
            "surface-exploration-point",
            explore::POINT_TABLE_SCHEMA,
            "MANTRA surface-exploration point-table row (NDJSON, issue #65)",
        ),
        reg::<explore::StreamHeaderLine>(
            Role::StreamHeader,
            "surface-exploration-stream",
            explore::POINT_STREAM_HEADER_SCHEMA,
            "MANTRA surface-exploration point-stream header line (first NDJSON line, issue #266)",
        ),
        reg::<types::unit_definitions::UnitDefinitions>(
            Role::Input,
            "unit-definitions",
            types::unit_definitions::UNIT_DEFINITIONS_SCHEMA,
            "MANTRA unit definitions: declared substances, molar masses and potency \
equivalences a unit code cannot carry (issue #240)",
        ),
        reg::<fit::population_prior::PopulationPriorDocument>(
            Role::Both,
            "population-prior",
            fit::population_prior::POPULATION_PRIOR_SCHEMA,
            "MANTRA population prior: declared factors over a fit's population parameters, \
read by every fitter as a maximum a posteriori objective (issue #202)",
        ),
        reg::<fit::population_prior::PriorPolicyRequest>(
            Role::Input,
            "prior-policy",
            fit::population_prior::PRIOR_POLICY_SCHEMA,
            "MANTRA prior policy: ordered steps that derive a declared population prior from a \
base prior, each recorded in the result (issue #383)",
        ),
        reg::<fit::population_prior::PopulationPriorCheck>(
            Role::Output,
            "population-prior-check",
            fit::population_prior::POPULATION_PRIOR_CHECK_SCHEMA,
            "MANTRA population prior check: a prior resolved against a model (issue #202)",
        ),
        reg::<fit::population_prior::PriorPredictiveReport>(
            Role::Output,
            "population-prior-predictive",
            fit::population_prior::PRIOR_PREDICTIVE_REPORT_SCHEMA,
            "MANTRA prior-predictive simulation of a population prior (issue #202)",
        ),
        reg::<fit::posterior_sampling::PosteriorPredictiveReport>(
            Role::Output,
            "posterior-predictive",
            fit::posterior_sampling::POSTERIOR_PREDICTIVE_REPORT_SCHEMA,
            "MANTRA posterior predictive simulation: one replicate per selected draw of a \
posterior sample (issue #304)",
        ),
        reg::<fit::global_search::GlobalSearchRequest>(
            Role::Input,
            "global-search-request",
            fit::global_search::GLOBAL_SEARCH_REQUEST_SCHEMA,
            "MANTRA global search request: gage, cma-es or multistart over a declared box of \
chart coordinates (issue #306)",
        )
        .map(|entry| also_reads(entry, &[fit::global_search::GLOBAL_SEARCH_REQUEST_SCHEMA_V1ALPHA1])),
        reg::<fit::global_search::Candidate>(
            Role::StreamRow,
            "global-search-candidate",
            fit::global_search::GLOBAL_SEARCH_CANDIDATE_SCHEMA,
            "MANTRA population search archive row (NDJSON, issue #306)",
        ),
        reg::<fit::global_search::StreamHeaderLine>(
            Role::StreamHeader,
            "global-search-stream",
            fit::global_search::GLOBAL_SEARCH_STREAM_SCHEMA,
            "MANTRA population search archive header line (first NDJSON line, issue #306)",
        ),
        reg::<explore::SensitivityRequest>(
            Role::Input,
            "local-sensitivity-request",
            explore::SENSITIVITY_REQUEST_SCHEMA,
            "MANTRA local-sensitivity request: per-parameter sensitivity curves and metric bars (issue #65)",
        ),
        reg::<explore::SensitivityReport>(
            Role::Output,
            "local-sensitivity-report",
            explore::SENSITIVITY_REPORT_SCHEMA,
            "MANTRA local-sensitivity report with the stated definition, chart and denominators (issue #65)",
        ),
        reg::<engine::output_trace::TraceSensitivityReport>(
            Role::Output,
            "output-trace-sensitivity-report",
            engine::output_trace::TRACE_SENSITIVITY_REPORT_SCHEMA,
            "MANTRA output-trace sensitivity report: exact endpoint derivatives at schedule rows (issue #65)",
        ),
        reg::<design::sampling::ExperimentalDesignRequest>(
            Role::Input,
            "experimental-design-request",
            design::sampling::EXPERIMENTAL_DESIGN_REQUEST_SCHEMA,
            "MANTRA experimental-design request: D-optimal observation times (issue #45)",
        )
        .map(|entry| also_reads(entry, &[design::sampling::EXPERIMENTAL_DESIGN_REQUEST_SCHEMA_V1ALPHA2])),
        reg::<design::sampling::ExperimentalDesignReport>(
            Role::Output,
            "experimental-design-report",
            design::sampling::EXPERIMENTAL_DESIGN_REPORT_SCHEMA,
            "MANTRA experimental-design report with starts, comparator, reference and \
simulation-estimation replicates",
        ),
        reg::<design::sampling::DesignComparisonCertificate>(
            Role::Output,
            "design-comparison-certificate",
            design::sampling::DESIGN_COMPARISON_CERTIFICATE_SCHEMA,
            "MANTRA certificate of a design-information comparison with an external tool (PopED, \
PFIM; issue #49)",
        ),
        reg::<engine::SimulationReport>(
            Role::Output,
            "simulation-report",
            engine::SIMULATION_REPORT_SCHEMA,
            "MANTRA simulation report with keyed RNG provenance",
        ),
        reg::<fit::ParameterUncertaintyRequest>(
            Role::Input,
            "parameter-uncertainty-request",
            fit::PARAMETER_UNCERTAINTY_REQUEST_SCHEMA,
            "MANTRA explicit population-parameter uncertainty request",
        ),
        reg::<fit::ParameterUncertaintyReport>(
            Role::Output,
            "parameter-uncertainty-report",
            fit::PARAMETER_UNCERTAINTY_REPORT_SCHEMA,
            "MANTRA geometry-first population-parameter uncertainty report",
        ),
        reg::<fit::SirRequest>(
            Role::Input,
            "sir-request",
            fit::SIR_REQUEST_SCHEMA,
            "MANTRA iterative SIR uncertainty request (issue #108)",
        ),
        reg::<fit::AnySirReport>(
            Role::Output,
            "sir-report",
            fit::SIR_REPORT_SCHEMA,
            "MANTRA iterative SIR uncertainty report with candidate-level failure accounting",
        ),
        reg::<model::held::HeldParameterRequest>(
            Role::Input,
            "held-parameter-request",
            model::held::HELD_PARAMETER_REQUEST_SCHEMA,
            "MANTRA held-parameter request for population estimation (issue #199)",
        ),
        reg::<engine::OccasionDiagnosticsRequest>(
            Role::Input,
            "occasion-diagnostics-request",
            engine::OCCASION_DIAGNOSTICS_REQUEST_SCHEMA,
            "MANTRA occasion-level kappa shrinkage diagnostics request",
        ),
        reg::<engine::GroupDiagnosticsRequest>(
            Role::Input,
            "group-diagnostics-request",
            engine::GROUP_DIAGNOSTICS_REQUEST_SCHEMA,
            "MANTRA group-level kappa shrinkage diagnostics request (issue #81 axis 1 item C, \
                 phase C-xv)",
        ),
        reg::<engine::GroupOccasionDiagnosticsRequest>(
            Role::Input,
            "group-occasion-diagnostics-request",
            engine::GROUP_OCCASION_DIAGNOSTICS_REQUEST_SCHEMA,
            "MANTRA group+occasion(+period) kappa shrinkage diagnostics request (issue #81 \
                 axis 1 item C, phase C-xv)",
        ),
        reg::<fit::OccasionParameterUncertaintyRequest>(
            Role::Input,
            "occasion-parameter-uncertainty-request",
            fit::OCCASION_PARAMETER_UNCERTAINTY_REQUEST_SCHEMA,
            "MANTRA occasion-aware (IOV) population-parameter uncertainty request",
        ),
        reg::<fit::OccasionParameterUncertaintyReport>(
            Role::Output,
            "occasion-parameter-uncertainty-report",
            fit::OCCASION_PARAMETER_UNCERTAINTY_REPORT_SCHEMA,
            "MANTRA occasion-aware (IOV) geometry-first population-parameter uncertainty report",
        ),
        reg::<fit::UncertaintySimulationReport>(
            Role::Output,
            "simulation-report-with-parameter-uncertainty",
            fit::PARAMETER_UNCERTAINTY_SIMULATION_REPORT_SCHEMA,
            "MANTRA simulation report consuming explicit parameter uncertainty draws",
        ),
        reg::<fit::GroupParameterUncertaintyRequest>(
            Role::Input,
            "group-parameter-uncertainty-request",
            fit::GROUP_PARAMETER_UNCERTAINTY_REQUEST_SCHEMA,
            "MANTRA group-hub (issue #81 axis 1) population-parameter uncertainty request",
        ),
        reg::<fit::GroupParameterUncertaintyReport>(
            Role::Output,
            "group-parameter-uncertainty-report",
            fit::GROUP_PARAMETER_UNCERTAINTY_REPORT_SCHEMA,
            "MANTRA group-hub (issue #81 axis 1) geometry-first population-parameter \
                 uncertainty report",
        ),
        reg::<fit::GroupOccasionParameterUncertaintyRequest>(
            Role::Input,
            "group-occasion-parameter-uncertainty-request",
            fit::GROUP_OCCASION_PARAMETER_UNCERTAINTY_REQUEST_SCHEMA,
            "MANTRA group + occasion/period (issue #81 axis 1 item C) population-parameter \
                 uncertainty request",
        ),
        reg::<fit::GroupOccasionParameterUncertaintyReport>(
            Role::Output,
            "group-occasion-parameter-uncertainty-report",
            fit::GROUP_OCCASION_PARAMETER_UNCERTAINTY_REPORT_SCHEMA,
            "MANTRA group + occasion/period (issue #81 axis 1 item C) geometry-first \
                 population-parameter uncertainty report",
        ),
        reg::<engine::occasions::OccasionScheduleReport>(
            Role::Output,
            "occasion-schedule-report",
            engine::occasions::OCCASION_SCHEDULE_SCHEMA,
            "MANTRA occasion schedule for an occasion-level random-effect rule",
        ),
        reg::<engine::segmentation::SegmentationRequest>(
            Role::Input,
            "segmentation-request",
            engine::segmentation::SEGMENTATION_REQUEST_SCHEMA,
            "MANTRA segmentation request: candidate cuts, admissibility and analysis of an \
                 inferred occasion process (issue #293)",
        ),
        reg::<information::segmentation_report::SegmentationReport>(
            Role::Output,
            "segmentation-report",
            information::segmentation_report::SEGMENTATION_REPORT_SCHEMA,
            "MANTRA segmentation report of an inferred occasion process (issue #293)",
        ),
        reg::<engine::ordered_time::OrderedTimeRequest>(
            Role::Input,
            "ordered-time-request",
            engine::ordered_time::ORDERED_TIME_REQUEST_SCHEMA,
            "MANTRA ordered-time request: the window and minimum separation of a Stage 3 \
                 segmented IOV analysis (issue #293)",
        ),
        reg::<engine::ordered_time::OrderedTimeReport>(
            Role::Output,
            "ordered-time-report",
            engine::ordered_time::ORDERED_TIME_REPORT_SCHEMA,
            "MANTRA ordered-time report: each count's Laplace term from seeded searches over the \
                 cut times, and the mixture over counts (issue #293)",
        ),
        reg::<engine::imm::ImmRequest>(
            Role::Input,
            "imm-request",
            engine::imm::IMM_REQUEST_SCHEMA,
            "MANTRA IMM request: the support digest, update grid and transition law of a \
                 sequential interacting multiple-model filter (issue #293)",
        ),
        reg::<engine::imm::ImmReport>(
            Role::Output,
            "imm-report",
            engine::imm::IMM_REPORT_SCHEMA,
            "MANTRA IMM report: per subject and update, the filtered probabilities over the \
                 support and the one-step-ahead predictive densities (issue #293)",
        ),
        reg::<engine::PopulationDiagnostics>(
            Role::Output,
            "diagnostics-report",
            engine::DIAGNOSTICS_REPORT_SCHEMA,
            "MANTRA empirical Bayes estimates, shrinkage, and residual diagnostics report",
        ),
        reg::<engine::hidden_markov_decoding::StateDecodingReport>(
            Role::Output,
            "state-decoding-report",
            engine::hidden_markov_decoding::STATE_DECODING_SCHEMA,
            "MANTRA hidden-Markov state decoding and forward pseudo-residual report",
        ),
        reg::<engine::mixture_classification::MixtureClassificationReport>(
            Role::Output,
            "mixture-classification-report",
            engine::mixture_classification::MIXTURE_CLASSIFICATION_REPORT_SCHEMA,
            "MANTRA population-mixture per-subject classification report",
        ),
        reg::<bundle::RunBundleManifest>(
            Role::Output,
            "run-bundle-manifest",
            bundle::RUN_BUNDLE_SCHEMA,
            "MANTRA run bundle manifest and artifact inventory",
        ),
        reg::<project::Project>(
            Role::Record,
            "project",
            project::PROJECT_SCHEMA,
            "MANTRA project",
        ),
        reg::<project::ProjectRefs>(
            Role::Record,
            "project-refs",
            project::PROJECT_REFS_SCHEMA,
            "MANTRA project named references",
        ),
        reg::<project::ModelRevision>(
            Role::Record,
            "model-revision",
            project::MODEL_REVISION_SCHEMA,
            "MANTRA model revision",
        ),
        reg::<project::DataArtifact>(
            Role::Record,
            "data-artifact",
            project::DATA_ARTIFACT_SCHEMA,
            "MANTRA data artifact",
        ),
        reg::<project::DataView>(
            Role::Record,
            "data-view",
            project::DATA_VIEW_SCHEMA,
            "MANTRA data view",
        ),
        reg::<project::Analysis>(
            Role::Record,
            "analysis",
            project::ANALYSIS_SCHEMA,
            "MANTRA analysis specification",
        ),
        reg::<project::Attempt>(
            Role::Record,
            "attempt",
            project::ATTEMPT_SCHEMA,
            "MANTRA execution attempt",
        ),
        reg::<project::RunRecord>(
            Role::Record,
            "run-record",
            project::RUN_RECORD_SCHEMA,
            "MANTRA project-resident run record",
        ),
        reg::<project::StepDescriptor>(
            Role::Record,
            "step",
            project::STEP_SCHEMA,
            "MANTRA copyable step descriptor",
        ),
        reg::<project::StepReceipt>(
            Role::Record,
            "step-receipt",
            project::STEP_RECEIPT_SCHEMA,
            "MANTRA step submission receipt",
        ),
        reg::<crate::project_cli::PipelineSubmission>(
            Role::Record,
            "pipeline-submission",
            crate::project_cli::PIPELINE_SUBMISSION_SCHEMA,
            "MANTRA fit-pipeline step submission",
        ),
        reg::<crate::project_cli::ProjectPipelineRun>(
            Role::Output,
            "project-pipeline-run",
            crate::project_cli::PROJECT_PIPELINE_RUN_SCHEMA,
            "MANTRA fit-pipeline step run",
        ),
        reg::<crate::project_cli::ProjectShow>(
            Role::Output,
            "project-show",
            crate::project_cli::PROJECT_SHOW_SCHEMA,
            "MANTRA project show",
        ),
        reg::<crate::command_spec_types::CommandSpec>(
            Role::Output,
            "command-spec",
            crate::COMMAND_SPEC_SCHEMA,
            "MANTRA command spec",
        ),
        reg::<crate::attribution::Bibliography>(
            Role::Record,
            "bibliography",
            crate::attribution::BIBLIOGRAPHY_SCHEMA,
            "MANTRA bibliography of credited works",
        ),
        reg::<crate::attribution::MethodAttribution>(
            Role::Record,
            "method-attribution",
            crate::attribution::METHOD_ATTRIBUTION_SCHEMA,
            "MANTRA method attribution map",
        ),
        reg::<crate::attribution::ReferencesReport>(
            Role::Output,
            "references",
            crate::attribution::REFERENCES_SCHEMA,
            "MANTRA method references",
        ),
        reg::<project::Comparison>(
            Role::Record,
            "comparison",
            project::COMPARISON_SCHEMA,
            "MANTRA comparison over exact attempts",
        ),
        reg::<project::Decision>(
            Role::Record,
            "decision",
            project::DECISION_SCHEMA,
            "MANTRA decision over a comparison",
        ),
        reg::<project::RunTable>(
            Role::Output,
            "run-table",
            project::RUN_TABLE_SCHEMA,
            "MANTRA run table",
        ),
        reg::<screening::ScreeningRequest>(
            Role::Input,
            "screening-request",
            screening::SCREENING_REQUEST_SCHEMA,
            "MANTRA model screening request",
        ),
        reg::<screening::covariate_score::CovariateScreeningRequest>(
            Role::Input,
            "covariate-screening-request",
            screening::covariate_score::COVARIATE_SCREENING_REQUEST_SCHEMA,
            "MANTRA covariate screening request",
        ),
        reg::<screening::covariate_search::request::CovariateSearchRequest>(
            Role::Input,
            "covariate-search-request",
            screening::covariate_search::request::COVARIATE_SEARCH_REQUEST_SCHEMA,
            "MANTRA covariate search request on exact fits",
        ),
        reg::<mantra_api::frem::FremConstructionRequest>(
            Role::Input,
            "frem-construction-request",
            mantra_api::frem::FREM_CONSTRUCTION_REQUEST_SCHEMA,
            "MANTRA FREM construction request",
        ),
        reg::<mantra_api::frem::FremConstructionReport>(
            Role::Output,
            "frem-construction-report",
            mantra_api::frem::FREM_CONSTRUCTION_REPORT_SCHEMA,
            "MANTRA FREM construction report",
        ),
        reg::<mantra_api::frem::FremReportRequest>(
            Role::Input,
            "frem-report-request",
            mantra_api::frem::FREM_REPORT_REQUEST_SCHEMA,
            "MANTRA FREM report request",
        ),
        reg::<mantra_api::frem::FremReport>(
            Role::Output,
            "frem-report",
            mantra_api::frem::FREM_REPORT_SCHEMA,
            "MANTRA FREM report",
        ),
        reg::<mantra_api::frem::FremPredictionRequest>(
            Role::Input,
            "frem-prediction-request",
            mantra_api::frem::FREM_PREDICTION_REQUEST_SCHEMA,
            "MANTRA FREM prediction request",
        ),
        reg::<mantra_api::frem::FremPredictionReport>(
            Role::Output,
            "frem-prediction-report",
            mantra_api::frem::FREM_PREDICTION_REPORT_SCHEMA,
            "MANTRA FREM prediction report",
        ),
        reg::<engine::frem::FremSimulationReport>(
            Role::Output,
            "frem-simulation-report",
            engine::frem::FREM_SIMULATION_REPORT_SCHEMA,
            "MANTRA FREM simulation report",
        ),
        reg::<screening::covariate_score::CovariateScreeningReport>(
            Role::Output,
            "covariate-screening-report",
            screening::covariate_score::COVARIATE_SCREENING_REPORT_SCHEMA,
            "MANTRA covariate screening report",
        ),
        reg::<screening::Catalog>(
            Role::Input,
            "screening-catalog",
            screening::SCREENING_CATALOG_SCHEMA,
            "MANTRA model screening mechanism catalog",
        ),
        reg::<screening::ScreeningReport>(
            Role::Output,
            "screening-report",
            screening::SCREENING_REPORT_SCHEMA,
            "MANTRA model screening report",
        ),
        reg::<screening::CandidateGraph>(
            Role::Output,
            "screening-candidate-graph",
            screening::CANDIDATE_GRAPH_SCHEMA,
            "MANTRA model screening candidate graph",
        ),
        reg::<project::ArchiveManifest>(
            Role::Record,
            "project-archive",
            project::PROJECT_ARCHIVE_SCHEMA,
            "MANTRA project archive",
        ),
        reg::<project::DataCorrection>(
            Role::Record,
            "data-correction",
            project::DATA_CORRECTION_SCHEMA,
            "MANTRA data correction",
        ),
        reg::<project::StalenessReport>(
            Role::Output,
            "staleness-report",
            project::STALENESS_REPORT_SCHEMA,
            "MANTRA staleness report",
        ),
        reg::<project::RegisteredBuild>(
            Role::Output,
            "registered-build",
            project::REGISTERED_BUILD_SCHEMA,
            "MANTRA registered build",
        ),
        reg::<project::Lineage>(
            Role::Record,
            "lineage",
            project::LINEAGE_SCHEMA,
            "MANTRA revision lineage",
        ),
        reg::<project::GcReport>(
            Role::Output,
            "project-gc",
            project::PROJECT_GC_SCHEMA,
            "MANTRA project garbage collection",
        ),
        reg::<jobs::JobRequest>(
            Role::Record,
            "job-request",
            jobs::JOB_REQUEST_SCHEMA,
            "MANTRA job request",
        ),
        reg::<jobs::JobSupervisorRecord>(
            Role::Record,
            "job-supervisor",
            jobs::JOB_SUPERVISOR_SCHEMA,
            "MANTRA job supervisor record",
        ),
        reg::<jobs::JobExit>(
            Role::Record,
            "job-exit",
            jobs::JOB_EXIT_SCHEMA,
            "MANTRA job exit record",
        ),
        reg::<jobs::JobStatus>(
            Role::Output,
            "job-status",
            jobs::JOB_STATUS_SCHEMA,
            "MANTRA job status",
        ),
        reg::<jobs::RemoteRecord>(
            Role::Record,
            "job-remote",
            jobs::JOB_REMOTE_SCHEMA,
            "MANTRA remote job record",
        ),
        reg::<mantra_sites::ExecutionProfile>(
            Role::Input,
            "execution-profile",
            mantra_sites::EXECUTION_PROFILE_SCHEMA,
            "MANTRA execution profile",
        ),
        reg::<mantra_sites::SiteCheck>(
            Role::Output,
            "site-check",
            mantra_sites::SITE_CHECK_SCHEMA,
            "MANTRA site check",
        ),
        reg::<jobs::RequestPreview>(
            Role::Output,
            "request-preview",
            jobs::REQUEST_PREVIEW_SCHEMA,
            "MANTRA request preview",
        ),
        reg::<crate::outcome::CommandOutcome>(
            Role::Output,
            "command-outcome",
            crate::outcome::COMMAND_OUTCOME_SCHEMA,
            "MANTRA command outcome",
        ),
        reg::<engine::virtual_population::VirtualPopulationRequest>(
            Role::Input,
            "virtual-population-request",
            engine::virtual_population::VIRTUAL_POPULATION_REQUEST_SCHEMA,
            "MANTRA virtual population request",
        ),
        reg::<engine::virtual_population::VirtualPopulationReport>(
            Role::Output,
            "virtual-population-report",
            engine::virtual_population::VIRTUAL_POPULATION_REPORT_SCHEMA,
            "MANTRA virtual population report",
        ),
        reg::<plot::Figure>(
            Role::Both,
            "plot-spec",
            plot::PLOT_SPEC_SCHEMA,
            "MANTRA plot specification",
        ),
        reg::<plot::Theme>(
            Role::Both,
            "plot-theme",
            plot::PLOT_THEME_SCHEMA,
            "MANTRA plot theme",
        ),
        reg::<plot::RenderRecord>(
            Role::Output,
            "plot-render",
            plot::PLOT_RENDER_SCHEMA,
            "MANTRA plot rendering record",
        ),
        reg::<project::ThemeRecord>(
            Role::Record,
            "theme-record",
            project::THEME_RECORD_SCHEMA,
            "MANTRA project plot theme",
        ),
        reg::<project::Plotset>(
            Role::Both,
            "plotset",
            project::PLOTSET_SCHEMA,
            "MANTRA plotset",
        ),
        reg::<project::FigureManifest>(
            Role::Record,
            "figure",
            project::FIGURE_SCHEMA,
            "MANTRA figure",
        ),
        reg::<project::ProjectFind>(
            Role::Output,
            "project-find",
            project::PROJECT_FIND_SCHEMA,
            "MANTRA projects under a directory",
        ),
        reg::<project::figures::FigureList>(
            Role::Output,
            "figure-list",
            project::FIGURE_LIST_SCHEMA,
            "MANTRA figure list",
        ),
        reg_unread::<figure_cli::PlotsetCheck>(
            Role::Output,
            "plotset-check",
            figure_cli::PLOTSET_CHECK_SCHEMA,
            "MANTRA plotset check",
        ),
        reg_unread::<figure_cli::PlotsetRendering>(
            Role::Output,
            "plotset-render",
            figure_cli::PLOTSET_RENDER_SCHEMA,
            "MANTRA plotset rendering",
        ),
        reg_unread::<figure_cli::StarterKinds>(
            Role::Output,
            "starter-kinds",
            figure_cli::STARTER_KINDS_SCHEMA,
            "MANTRA starter plotset kinds",
        ),
        reg_unread::<figure_cli::FigureVerification>(
            Role::Output,
            "figure-verification",
            figure_cli::FIGURE_VERIFICATION_SCHEMA,
            "MANTRA figure verification",
        ),
        reg_unread::<figure_cli::FigureResolution>(
            Role::Output,
            "figure-resolution",
            figure_cli::FIGURE_RESOLUTION_SCHEMA,
            "MANTRA figure resolution",
        ),
        reg::<mantra_api::predictive_check::vpc::VpcRequest>(
            Role::Input,
            "vpc-request",
            mantra_api::predictive_check::vpc::VPC_REQUEST_SCHEMA,
            "MANTRA visual predictive check request",
        ),
        reg::<mantra_api::predictive_check::vpc::VpcSummary>(
            Role::Output,
            "vpc-summary",
            mantra_api::predictive_check::vpc::VPC_SUMMARY_SCHEMA,
            "MANTRA visual predictive check summary",
        ),
        reg::<mantra_api::predictive_check::categorical::CategoricalVpcRequest>(
            Role::Input,
            "categorical-vpc-request",
            mantra_api::predictive_check::categorical::CATEGORICAL_VPC_REQUEST_SCHEMA,
            "MANTRA categorical visual predictive check request",
        ),
        reg::<mantra_api::predictive_check::categorical::CategoricalVpcSummary>(
            Role::Output,
            "categorical-vpc-summary",
            mantra_api::predictive_check::categorical::CATEGORICAL_VPC_SUMMARY_SCHEMA,
            "MANTRA categorical visual predictive check summary",
        ),
        reg::<mantra_api::predictive_check::state_occupancy::StateOccupancyVpcRequest>(
            Role::Input,
            "state-occupancy-vpc-request",
            mantra_api::predictive_check::state_occupancy::STATE_OCCUPANCY_VPC_REQUEST_SCHEMA,
            "MANTRA hidden-Markov state-occupancy visual predictive check request",
        ),
        reg::<mantra_api::predictive_check::state_occupancy::StateOccupancyVpcSummary>(
            Role::Output,
            "state-occupancy-vpc-summary",
            mantra_api::predictive_check::state_occupancy::STATE_OCCUPANCY_VPC_SUMMARY_SCHEMA,
            "MANTRA hidden-Markov state-occupancy visual predictive check summary",
        ),
        reg::<mantra_api::predictive_check::survival::SurvivalVpcRequest>(
            Role::Input,
            "survival-vpc-request",
            mantra_api::predictive_check::survival::SURVIVAL_VPC_REQUEST_SCHEMA,
            "MANTRA Kaplan-Meier visual predictive check request",
        ),
        reg::<mantra_api::predictive_check::survival::SurvivalVpcSummary>(
            Role::Output,
            "survival-vpc-summary",
            mantra_api::predictive_check::survival::SURVIVAL_VPC_SUMMARY_SCHEMA,
            "MANTRA Kaplan-Meier visual predictive check summary",
        ),
        reg::<mantra_api::predictive_check::event_process::EventProcessVpcRequest>(
            Role::Input,
            "event-process-vpc-request",
            mantra_api::predictive_check::event_process::EVENT_PROCESS_VPC_REQUEST_SCHEMA,
            "MANTRA event-process visual predictive check request",
        ),
        reg::<mantra_api::predictive_check::event_process::EventProcessVpcSummary>(
            Role::Output,
            "event-process-vpc-summary",
            mantra_api::predictive_check::event_process::EVENT_PROCESS_VPC_SUMMARY_SCHEMA,
            "MANTRA event-process visual predictive check summary",
        ),
        // Issue #422: `scores` is a v1alpha2 field. Issue #486: the `comparison` view is a v1alpha3
        // one. An older request is read as it was.
        reg::<mantra_api::predictive_check::derived::DerivedMetricVpcRequest>(
            Role::Input,
            "derived-metric-vpc-request",
            mantra_api::predictive_check::derived::DERIVED_METRIC_VPC_REQUEST_SCHEMA_V1ALPHA3,
            "MANTRA derived-metric visual predictive check request",
        )
        .map(|mut entry| {
            use mantra_api::predictive_check::derived::{
                DERIVED_METRIC_VPC_REQUEST_SCHEMA as V1ALPHA1,
                DERIVED_METRIC_VPC_REQUEST_SCHEMA_V1ALPHA2 as V1ALPHA2,
                DERIVED_METRIC_VPC_REQUEST_SCHEMA_V1ALPHA3 as V1ALPHA3,
            };
            entry.schema["properties"]["schema_version"] = json!({
                "description": "`mantra.derived-metric-vpc-request/v1alpha3`, `v1alpha2` for a \
                    request with no `comparison` view, or `v1alpha1` for one that declares no \
                    `scores` either.",
                "enum": [V1ALPHA1, V1ALPHA2, V1ALPHA3]
            });
            entry
                .legacy_versions
                .extend([V1ALPHA1.to_string(), V1ALPHA2.to_string()]);
            entry
        }),
        reg::<mantra_api::model::score_definition::ScoreDefinition>(
            Role::Input,
            "score-definition",
            mantra_api::model::score_definition::SCORE_DEFINITION_SCHEMA,
            "MANTRA composite item score definition (issue #422)",
        ),
        reg::<mantra_api::engine::composite_score::CompositeScoreReport>(
            Role::Output,
            "composite-score-report",
            mantra_api::engine::composite_score::COMPOSITE_SCORE_REPORT_SCHEMA,
            "MANTRA composite item score report: scored assessments with their items' states \
                 (issue #422)",
        ),
        reg::<mantra_api::predictive_check::derived::DerivedMetricVpcSummary>(
            Role::Output,
            "derived-metric-vpc-summary",
            mantra_api::predictive_check::derived::DERIVED_METRIC_VPC_SUMMARY_SCHEMA_V1ALPHA2,
            "MANTRA derived-metric visual predictive check summary",
        )
        .map(|mut entry| {
            use mantra_api::predictive_check::derived::{
                DERIVED_METRIC_VPC_SUMMARY_SCHEMA as V1ALPHA1,
                DERIVED_METRIC_VPC_SUMMARY_SCHEMA_V1ALPHA2 as V1ALPHA2,
            };
            entry.schema["properties"]["schema_version"] = json!({
                "description": "`mantra.derived-metric-vpc-summary/v1alpha2`, or `v1alpha1` for a \
                    check with no `comparison` view.",
                "enum": [V1ALPHA1, V1ALPHA2]
            });
            entry.legacy_versions.push(V1ALPHA1.to_string());
            entry
        }),
        reg::<mantra_api::predictive_check::nca::NcaCheckRequest>(
            Role::Input,
            "nca-check-request",
            mantra_api::predictive_check::nca::NCA_REQUEST_SCHEMA,
            "MANTRA NCA predictive check request",
        ),
        reg::<mantra_api::predictive_check::nca::NcaCheckSummary>(
            Role::Output,
            "nca-check-summary",
            mantra_api::predictive_check::nca::NCA_SUMMARY_SCHEMA,
            "MANTRA NCA predictive check summary",
        ),
        reg::<fit::pipeline::PipelineRequest>(
            Role::Input,
            "fit-pipeline-request",
            fit::pipeline::FIT_PIPELINE_REQUEST_SCHEMA,
            "MANTRA fit pipeline request",
        ),
        reg::<fit::pipeline::PipelineResult>(
            Role::Output,
            "fit-pipeline-result",
            fit::pipeline::FIT_PIPELINE_RESULT_SCHEMA,
            "MANTRA fit pipeline result",
        ),
        reg::<fit::pipeline::StageFitRequest>(
            Role::Input,
            "fit-stage-request",
            fit::pipeline::FIT_STAGE_REQUEST_SCHEMA,
            "MANTRA fit stage request",
        ),
        reg::<mantra_api::tuning::TuningRequest>(
            Role::Input,
            "tuning-request",
            mantra_api::tuning::TUNING_REQUEST_SCHEMA,
            "MANTRA tuning request",
        ),
        reg::<mantra_api::tuning::TuningPlan>(
            Role::Output,
            "tuning-plan",
            mantra_api::tuning::TUNING_PLAN_SCHEMA,
            "MANTRA tuning plan",
        ),
        reg::<project::tuning::TuningInventory>(
            Role::Output,
            "tuning-inventory",
            project::tuning::TUNING_INVENTORY_SCHEMA,
            "MANTRA tuning inventory",
        ),
        reg::<project::tuning::TuningReport>(
            Role::Output,
            "tuning-report",
            project::tuning::TUNING_REPORT_SCHEMA,
            "MANTRA tuning report",
        ),
        reg::<fit::stage::StageResult>(
            Role::Output,
            "stage-result",
            fit::stage::STAGE_RESULT_SCHEMA,
            "MANTRA fit stage result",
        ),
        reg::<information::FirstOrderEvaluationReport>(
            Role::Output,
            "first-order-evaluation",
            information::FIRST_ORDER_EVALUATION_SCHEMA,
            "MANTRA first-order Gaussian objective evaluation",
        ),
        reg::<decomposition_cli::ObjectiveDecompositionReport>(
            Role::Output,
            "objective-decomposition-report",
            decomposition_cli::OBJECTIVE_DECOMPOSITION_REPORT_SCHEMA,
            "MANTRA objective decomposition report",
        ),
        reg::<mantra_api::project::StepAnalysis>(
            Role::Input,
            "step-analysis",
            mantra_api::project::STEP_ANALYSIS_SCHEMA,
            "MANTRA step analysis request",
        ),
        reg::<mantra_api::authoring::model_map::ModelMap>(
            Role::Output,
            "model-map",
            mantra_api::authoring::model_map::SCHEMA_VERSION,
            "MANTRA model map",
        ),
        reg::<mantra_api::authoring::model_map::ModelMapTables>(
            Role::Output,
            "model-map-tables",
            mantra_api::authoring::model_map::TABLES_SCHEMA_VERSION,
            "MANTRA model map tables",
        ),
        reg::<mantra_api::authoring::model_map::v1alpha1::ModelMap>(
            Role::Legacy,
            "model-map-v1alpha1",
            mantra_api::authoring::model_map::v1alpha1::SCHEMA_VERSION,
            "MANTRA model map (v1alpha1, a read-only migration input)",
        ),
        reg::<mantra_api::authoring::model_map::v1alpha1::ModelMapTables>(
            Role::Legacy,
            "model-map-tables-v1alpha1",
            mantra_api::authoring::model_map::v1alpha1::TABLES_SCHEMA_VERSION,
            "MANTRA model map tables (v1alpha1, a read-only migration input)",
        ),
        reg::<mantra_api::authoring::review::ModelReview>(
            Role::Output,
            "model-review",
            mantra_api::authoring::review::MODEL_REVIEW_SCHEMA,
            "MANTRA model intent review",
        ),
        reg::<mantra_api::fit::coordinate_listing::ModelCoordinates>(
            Role::Output,
            "model-coordinates",
            mantra_api::fit::coordinate_listing::MODEL_COORDINATES_SCHEMA,
            "MANTRA model fit coordinates",
        ),
        reg::<mantra_api::authoring::review::v1alpha1::ModelReview>(
            Role::Legacy,
            "model-review-v1alpha1",
            mantra_api::authoring::review::v1alpha1::MODEL_REVIEW_SCHEMA,
            "MANTRA model intent review (v1alpha1, a read-only legacy shape)",
        ),
        reg::<progress::snapshot::StatusSnapshot>(
            Role::Record,
            "status-snapshot",
            progress::snapshot::STATUS_SNAPSHOT_SCHEMA,
            "MANTRA status snapshot",
        ),
        reg::<ui_contract::UiDiagnostic>(
            Role::Record,
            "ui-diagnostic",
            ui_contract::UI_DIAGNOSTIC_SCHEMA,
            "MANTRA ui diagnostic record",
        ),
        reg::<ui_contract::UiAgentRequest>(
            Role::Output,
            "ui-agent-request",
            ui_contract::UI_AGENT_REQUEST_SCHEMA,
            "MANTRA ui agent request",
        ),
        reg::<ui_contract::UiAgentResponse>(
            Role::Input,
            "ui-agent-response",
            ui_contract::UI_AGENT_RESPONSE_SCHEMA,
            "MANTRA ui agent response",
        ),
        // Requests that state no version of their own: the argument that reads one says what it is,
        // and `mantra document` takes its key.
        reg::<information::louis::LouisRequest>(
            Role::Input,
            "louis-request",
            "mantra.louis-request/v1alpha1",
            "MANTRA Louis information request",
        ),
        reg::<fit::FisherRaoTrustRegionPolicy>(
            Role::Input,
            "fisher-rao-request",
            "mantra.fisher-rao-request/v1alpha1",
            "MANTRA Fisher-Rao trust-region request",
        ),
        reg::<fit::IterativeTwoStagePolicy>(
            Role::Input,
            "iterative-two-stage-request",
            "mantra.iterative-two-stage-request/v1alpha1",
            "MANTRA iterative two-stage request",
        ),
        reg::<fit::SaemPolicy>(
            Role::Input,
            "saem-request",
            "mantra.saem-request/v1alpha1",
            "MANTRA SAEM request",
        ),
        reg::<fit::ImportanceSamplingPolicy>(
            Role::Input,
            "importance-sampling-request",
            "mantra.importance-sampling-request/v1alpha1",
            "MANTRA importance-sampling evaluation request",
        ),
        reg::<fit::ImportanceEmPolicy>(
            Role::Input,
            "importance-em-request",
            "mantra.importance-em-request/v1alpha1",
            "MANTRA importance-sampling EM request",
        ),
        reg::<fit::VariationalPolicy>(
            Role::Input,
            "variational-request",
            "mantra.variational-request/v1alpha1",
            "MANTRA variational stage request",
        ),
        reg::<fit::PosteriorSamplingPolicy>(
            Role::Input,
            "posterior-sampling-request",
            "mantra.posterior-sampling-request/v1alpha1",
            "MANTRA posterior-sampling request",
        ),
        reg::<fit::SupportDistributionPolicy>(
            Role::Input,
            "support-distribution-request",
            "mantra.support-distribution-request/v1alpha1",
            "MANTRA support-distribution (NPAG) request",
        ),
    ];
    let mut entries = entries.into_iter().collect::<Result<Vec<_>>>()?;
    #[cfg(feature = "model-text")]
    entries.extend(crate::dsl_cli::contracts()?);
    for entry in &mut entries {
        crate::document_adapters::attach(entry);
    }
    entries.extend(crate::document_adapters::service_entries()?);
    Ok(entries)
}

/// The catalog, built once per process.
pub fn catalog() -> Result<&'static Catalog> {
    static CATALOG: OnceLock<std::result::Result<Catalog, String>> = OnceLock::new();
    CATALOG
        .get_or_init(|| {
            registrations()
                .map_err(|error| error.to_string())
                .and_then(Catalog::new)
        })
        .as_ref()
        .map_err(|error| anyhow::anyhow!("{error}"))
}
