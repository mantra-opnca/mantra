//! A fit of a plan that holds random effects at zero, run on the model without them (issue #494).
//!
//! [`mantra_model::held_zero_form::HeldZeroForm`] writes the model; this module is the one step
//! every stage and marginal optimizer takes around its own work. It hands the stage the form's
//! plan and a request whose effect-indexed parts (the modes a pipeline hands over, NPAG's box) are
//! the form's, and writes the stage's result back in the package's terms: the zero row and column
//! of the covariance and its factor, a zero for the effect in every subject's vector, the declared
//! hold, and a line that says so. The stage itself is unchanged. The population searches and the
//! first-order fit mask the effect in the engine (`mantra_engine`'s `held_zero_eta`) and do not
//! come here.

use mantra_engine::diagnostics::{
    EtaShrinkage, PopulationDiagnostics, SubjectDiagnostic, SubjectTransformedEta,
};
use mantra_engine::{PopulationEvaluation, SubjectEvaluation};
use mantra_model::held_zero_form::HeldZeroForm;
use mantra_model::{ExecutableModelPlan, RandomEffectTransformLevel, ScientificModel};
use mantra_types::{MantraError, Result};

use crate::iterative_two_stage::IterativeTwoStageLatentSeed;
use crate::FitConfig;

/// A plan with effects held at zero, as a stage runs it.
pub(crate) struct HeldAtZero {
    form: HeldZeroForm,
    /// The request, over the form's effects.
    pub(crate) config: FitConfig,
    region: Option<mantra_engine::support_likelihood::SupportBox>,
}

impl HeldAtZero {
    /// `source` without its effects held at zero and `config` over what is left, or `None` where
    /// it holds none at zero. `source` is the population's bound plan.
    pub(crate) fn of(source: &ExecutableModelPlan, config: &FitConfig) -> Result<Option<Self>> {
        if source.held_zero_omega_indices().is_empty() {
            return Ok(None);
        }
        // The source's own words for a prior on the held effect: the form does not declare it.
        if let Some(prior) = &config.population_prior {
            crate::population_prior::check_population_prior(prior, source)?;
        }
        let Some(form) = HeldZeroForm::of(source)? else {
            return Ok(None);
        };
        let mut config = config.clone();
        if let Some(start) = &config.latent_start {
            let modes = start
                .modes
                .iter()
                .map(|(subject, eta)| (subject.clone(), form.reduced(eta)))
                .collect();
            config.latent_start = Some(std::sync::Arc::new(crate::pipeline::LatentStart { modes }));
        }
        let mut region = None;
        if let Some(rules) = &mut config.support_distribution {
            let n = source.eta_ids.len();
            if rules.region.lower.len() != n || rules.region.upper.len() != n {
                return Err(MantraError::Validation(format!(
                    "the support box has {} lower and {} upper bounds, and the plan has {n} random \
                     effects, those held at zero included",
                    rules.region.lower.len(),
                    rules.region.upper.len()
                )));
            }
            let held = form.held_at_zero();
            for (i, effect) in source.eta_ids.iter().enumerate() {
                let (low, high) = (rules.region.lower[i], rules.region.upper[i]);
                if held.contains(&effect) && !(low <= 0.0 && 0.0 <= high) {
                    return Err(MantraError::Validation(format!(
                        "the support box holds {} within [{low}, {high}], and it is held at zero, \
                         which is outside",
                        effect.0
                    )));
                }
            }
            region = Some(rules.region.clone());
            rules.region.lower = form.reduced(&rules.region.lower);
            rules.region.upper = form.reduced(&rules.region.upper);
        }
        Ok(Some(Self {
            form,
            config,
            region,
        }))
    }

    /// [`Self::of`] for a stage over the random effects, which refuses a plan left with none, or
    /// with no coordinate to estimate, as it refuses a plan declared so.
    pub(crate) fn of_stage(
        source: &ExecutableModelPlan,
        config: &FitConfig,
        stage: &str,
    ) -> Result<Option<Self>> {
        let held = Self::of(source, config)?;
        if let Some(held) = &held {
            mantra_engine::reject_fixed_effects_model(
                held.plan(),
                &format!("{stage}, with every random effect held at zero,"),
            )?;
        }
        Ok(held)
    }

    pub(crate) fn plan(&self) -> &ExecutableModelPlan {
        self.form.plan()
    }

    fn model(&self, fitted: &ScientificModel) -> Result<ScientificModel> {
        Ok(self.form.restored(fitted)?.model.clone())
    }

    fn effects(&self) -> Vec<String> {
        let ids = &self.form.source().eta_ids;
        ids.iter().map(|id| id.0.clone()).collect()
    }

    fn expand(&self, eta: &mut Vec<f64>) {
        *eta = self.form.expanded(eta);
    }

    fn seed(&self, seed: &mut Option<IterativeTwoStageLatentSeed>) {
        if let Some(seed) = seed {
            seed.effects = self.effects();
            seed.covariance_factor = self.form.expanded_matrix(&seed.covariance_factor);
            for (_, whitened) in &mut seed.subjects {
                self.expand(whitened);
            }
        }
    }

    /// As the engine's mask reports a subject: a zero in the held slots, and none of the
    /// quantities in a basis over every effect.
    fn subject(&self, subject: &mut SubjectEvaluation) {
        self.expand(&mut subject.eta);
        subject.eta_whitened = None;
        subject.conditional_covariance_whitened = None;
        subject.mode_observation_gradient = mantra_engine::ModeRecord::default();
        if let Some(mixture) = &mut subject.mixture {
            for class in &mut mixture.classes {
                self.subject(&mut class.evaluation);
            }
        }
    }

    fn evaluation(&self, evaluation: &mut PopulationEvaluation) {
        for subject in &mut evaluation.subjects {
            self.subject(subject);
        }
        for failure in &mut evaluation.failures {
            if let Some(state) = &mut failure.partial_state {
                self.expand(&mut state.eta);
            }
        }
    }

    /// The fit's diagnostics over the package's effects: the held one has no spread and nothing to
    /// shrink, as the engine reports an effect of zero variance.
    fn diagnostics(
        &self,
        report: &mut PopulationDiagnostics,
        fitted: &ExecutableModelPlan,
    ) -> Result<()> {
        report.model_hash = mantra_model::scientific_model_semantic_hash(&fitted.model)?;
        self.diagnosed_effects(&mut report.eta_shrinkage, &mut report.subjects, fitted)?;
        for class in report.mixture.iter_mut().flat_map(|m| &mut m.classes) {
            self.diagnosed_effects(&mut class.eta_shrinkage, &mut class.subjects, fitted)?;
        }
        let spread = mantra_engine::effect_variability::extract_parameter_variabilities(fitted);
        report.variability = spread.reported;
        report.unavailable_variability = spread.unavailable;
        Ok(())
    }

    /// One set of shrinkages and modes over the package's effects.
    fn diagnosed_effects(
        &self,
        shrinkage: &mut Vec<EtaShrinkage>,
        subjects: &mut [SubjectDiagnostic],
        fitted: &ExecutableModelPlan,
    ) -> Result<()> {
        let mut found = std::mem::take(shrinkage).into_iter();
        let held = self.form.held_at_zero();
        for effect in &fitted.eta_ids {
            let entry = if held.contains(&effect) {
                Some(no_spread(&effect.0))
            } else {
                found.next()
            };
            shrinkage.extend(entry);
        }
        let values = fitted
            .model
            .parameters
            .iter()
            .map(|p| (p.id.clone(), p.value))
            .collect();
        for subject in subjects {
            self.expand(&mut subject.eta);
            self.expand(&mut subject.eta_standard_errors);
            self.expand(&mut subject.individual_shrinkage_percent);
            subject.transformed_etas = fitted
                .random_effect_transforms
                .iter()
                .filter(|declared| declared.level == RandomEffectTransformLevel::Subject)
                .map(|declared| {
                    let raw_z = subject.eta[declared.effect_index];
                    Ok(SubjectTransformedEta {
                        declaration: declared.id.0.clone(),
                        effect: declared.effect.0.clone(),
                        raw_z,
                        transformed_value: mantra_model::evaluate_random_effect_transform_value(
                            &declared.transform,
                            &values,
                            raw_z,
                        )?,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
        }
        Ok(())
    }

    pub(crate) fn fit(&self, mut fit: crate::FitResult) -> Result<crate::FitResult> {
        let fitted = self.form.restored(&fit.model)?;
        fit.model = fitted.model.clone();
        self.evaluation(&mut fit.population_evaluation);
        if let Some(report) = &mut fit.diagnostics {
            self.diagnostics(report, &fitted)?;
        }
        fit.held = self.form.source().held_parameter_request();
        fit.held_zero_form = Some(self.form.note());
        Ok(fit)
    }

    pub(crate) fn importance(
        &self,
        mut result: crate::ImportanceEvaluationResult,
    ) -> Result<crate::ImportanceEvaluationResult> {
        result.model = self.model(&result.model)?;
        result.held = self.form.source().held_parameter_request();
        result.held_zero_form = Some(self.form.note());
        Ok(result)
    }

    pub(crate) fn iterative_two_stage(
        &self,
        mut result: crate::IterativeTwoStageFitResult,
    ) -> Result<crate::IterativeTwoStageFitResult> {
        result.model = self.model(&result.model)?;
        self.seed(&mut result.latent_seed);
        result.held = self.form.source().held_parameter_request();
        result.held_zero_form = Some(self.form.note());
        Ok(result)
    }

    pub(crate) fn saem(&self, mut result: crate::SaemFitResult) -> Result<crate::SaemFitResult> {
        result.model = self.model(&result.model)?;
        self.seed(&mut result.latent_seed);
        result.held = self.form.source().held_parameter_request();
        result.held_zero_form = Some(self.form.note());
        Ok(result)
    }

    pub(crate) fn importance_em(
        &self,
        mut result: crate::ImportanceEmFitResult,
    ) -> Result<crate::ImportanceEmFitResult> {
        result.model = self.model(&result.model)?;
        *result.final_evaluation = self.importance((*result.final_evaluation).clone())?;
        self.seed(&mut result.latent_seed);
        result.held = self.form.source().held_parameter_request();
        result.held_zero_form = Some(self.form.note());
        Ok(result)
    }

    pub(crate) fn variational(
        &self,
        mut result: crate::VariationalFitResult,
    ) -> Result<crate::VariationalFitResult> {
        result.model = self.model(&result.model)?;
        for posterior in &mut result.posteriors {
            self.expand(&mut posterior.mean);
            posterior.covariance = self.form.expanded_matrix(&posterior.covariance);
        }
        let forecast = result
            .frozen_read
            .as_mut()
            .and_then(|read| read.forecast.as_mut());
        for subject in forecast.into_iter().flat_map(|f| &mut f.subjects) {
            self.expand(&mut subject.conditioned_mean);
            subject.conditioned_covariance =
                self.form.expanded_matrix(&subject.conditioned_covariance);
        }
        self.seed(&mut result.latent_seed);
        result.held = self.form.source().held_parameter_request();
        result.held_zero_form = Some(self.form.note());
        Ok(result)
    }

    pub(crate) fn support_distribution(
        &self,
        mut result: crate::SupportDistributionResult,
    ) -> Result<crate::SupportDistributionResult> {
        result.model = self.model(&result.model)?;
        result.effects = self.effects();
        if let Some(region) = &self.region {
            result.region = region.clone();
            result.rules.region = region.clone();
        }
        for point in &mut result.support {
            self.expand(&mut point.eta);
        }
        for point in &mut result.failed_points {
            self.expand(&mut point.eta);
        }
        if let Some(at) = &mut result.probes.at {
            self.expand(at);
        }
        result.moments.effects = self.effects();
        self.expand(&mut result.moments.mean);
        result.moments.covariance = self.form.expanded_matrix(&result.moments.covariance);
        if let Some(bootstrap) = &mut result.bootstrap {
            for mean in bootstrap
                .replicates
                .iter_mut()
                .filter_map(|r| r.mean.as_mut())
            {
                self.expand(mean);
            }
        }
        result.held = self.form.source().held_parameter_request();
        result.held_zero_form = Some(self.form.note());
        Ok(result)
    }

    pub(crate) fn posterior_sample(
        &self,
        mut result: crate::PosteriorSampleResult,
    ) -> Result<crate::PosteriorSampleResult> {
        result.model = self.model(&result.model)?;
        // The draws hold random effects only where they were retained; the artifact's digest is of
        // the lines as they are written, so it follows them.
        if !result.draws_artifact.header.effects.is_empty() {
            result.draws_artifact.header.effects = self.effects();
            let draws = result.draws.as_mut().ok_or_else(|| {
                MantraError::Validation("a sampler returned its result without its draws".into())
            })?;
            for eta in draws.iter_mut().filter_map(|d| d.eta.as_mut()).flatten() {
                self.expand(eta);
            }
            let text =
                crate::posterior_sampling::draws_ndjson(&result.draws_artifact.header, draws)?;
            result.draws_artifact.sha256 = crate::posterior_sampling::sha256_hex(text.as_bytes());
        }
        result.held = self.form.source().held_parameter_request();
        result.held_zero_form = Some(self.form.note());
        Ok(result)
    }
}

/// `plan` without its effects held at zero, and the form where it held any: what an uncertainty
/// provider differentiates. The estimated coordinates are the same, in the same order.
pub(crate) fn without_held_at_zero(
    plan: ExecutableModelPlan,
) -> Result<(ExecutableModelPlan, Option<HeldZeroForm>)> {
    Ok(match HeldZeroForm::of(&plan)? {
        Some(form) => (form.plan().clone(), Some(form)),
        None => (plan, None),
    })
}

/// The line an uncertainty report carries for `form`.
pub(crate) fn finding(form: &HeldZeroForm) -> mantra_types::Diagnostic {
    mantra_types::Diagnostic {
        code: "random_effects_held_at_zero".into(),
        status: mantra_types::Status::Ok,
        message: form.note(),
        context: std::collections::BTreeMap::new(),
    }
}

/// A fit's modes over the form's effects, where there is one.
pub(crate) fn modes_without<'a>(
    form: Option<&HeldZeroForm>,
    evaluation: &'a PopulationEvaluation,
) -> std::borrow::Cow<'a, PopulationEvaluation> {
    let Some(form) = form else {
        return std::borrow::Cow::Borrowed(evaluation);
    };
    let mut evaluation = evaluation.clone();
    for subject in &mut evaluation.subjects {
        subject.eta = form.reduced(&subject.eta);
        for class in subject.mixture.iter_mut().flat_map(|m| &mut m.classes) {
            class.evaluation.eta = form.reduced(&class.evaluation.eta);
        }
    }
    std::borrow::Cow::Owned(evaluation)
}

fn no_spread(name: &str) -> EtaShrinkage {
    EtaShrinkage {
        name: name.into(),
        sd_shrinkage_fraction: 0.0,
        sd_shrinkage_percent: 0.0,
        var_shrinkage_fraction: 0.0,
        var_shrinkage_percent: 0.0,
        empirical_mean: 0.0,
        empirical_sd: 0.0,
        population_sd: 0.0,
        mean_individual_shrinkage_percent: 0.0,
        sample_skewness: None,
        sample_excess_kurtosis: None,
        shash_epsilon: None,
        shash_delta: None,
        shash_location: None,
        shash_scale: None,
        shash_deviance: None,
        shash_p_value: None,
        shash_score_statistic: None,
        shash_score_p_value: None,
        shash_score_rejects_gaussian: None,
        shash_decision_test: None,
        shash_optimization_status: None,
        shash_optimizer_iterations: None,
        shash_optimizer_evaluations: None,
        shash_epsilon_standard_error: None,
        shash_delta_standard_error: None,
        shash_failure: None,
        shash_classification: None,
    }
}
