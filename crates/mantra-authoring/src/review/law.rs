//! An endpoint's statistical law, composed (issue #407): a family supplies its parameters'
//! meanings ([`DistributionFamily::parameter_meaning`]), a binding supplies `pred`, its link, a
//! shift or a lag, and a wrapper (a mixture, a lag branch, a hidden state, a transform) adds only
//! the conditioning it needs. No formatter is written per combination: a nested `normal`'s `sigma`
//! is an SD at every depth because its family says so.
//!
//! Every variant below is destructured without `..`, so a field the grammar gains does not compile
//! here until it is placed. What a law renders it claims, by JSON pointer, for the coverage
//! ledger; a variant without a law of its own (the MBMA composites, an aggregate term list) claims
//! only its kind, and its fields are rendered generically and counted so.

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use mantra_model::distributions::hidden_markov::GapTerm;
use mantra_model::time_to_event::{
    CompetingCauses, EventCause, EventProcess, RecurrenceClock, RiskGaps,
};
use mantra_model::{
    CustomSupport, DistributionFamily, HiddenEmission, HiddenLogit, HiddenMarkovChain,
    HiddenTarget, LagBranch, LagSource, LagTerm, LagTransform, MixedComponent, MixedWeight,
    NBinding, ObservationLikelihood, ParameterBinding, ParameterLink, PredictionTransform,
    SemanticId, TbsErrorModel, TbsTransform, TermCoefficient,
};

use crate::explain::{Grammar, Topic};
use crate::expression_text::{print, Declarations};

/// One parameter as an endpoint's law reads it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LawParameter {
    pub parameter: String,
    /// The field of the law it binds (`sigma`, `shift of mu`, `weight of component 2`).
    pub field: String,
    /// What it is, from the family, binding or kind that owns the field (`sd`, a dispersion with
    /// its variance law); `None` where nothing owning states it: never read from an identifier.
    pub meaning: Option<String>,
    /// The states, branches or components it applies in; empty where the law has no such parts.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scope: Vec<String>,
    /// The number the package stores (a starting value, not an estimate).
    pub value: Option<f64>,
    pub unit: Option<String>,
}

impl LawParameter {
    pub fn text(&self) -> String {
        let value = match (self.value, &self.unit) {
            (Some(value), Some(unit)) => format!("{value} {unit}"),
            (Some(value), None) => value.to_string(),
            (None, _) => "not declared".into(),
        };
        let mut text = format!(
            "{} = {}: {value} ({})",
            self.field,
            self.parameter,
            match &self.meaning {
                Some(meaning) => format!("scale: {meaning}"),
                None => "meaning: not stated by the kind".into(),
            }
        );
        if !self.scope.is_empty() {
            text.push_str(&format!("; {}", self.scope.join(", ")));
        }
        text
    }
}

/// An endpoint's law: the lines that state it and the parameters it reads.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EndpointLaw {
    /// The library families it uses, outermost first.
    pub families: Vec<String>,
    pub lines: Vec<String>,
    pub parameters: Vec<LawParameter>,
    /// `false` for a kind with no law of its own here (its fields are listed in the coverage).
    pub interpreted: bool,
}

/// The stored value and unit of each population parameter.
pub(crate) type Values = BTreeMap<String, (f64, String)>;

/// The law of one endpoint's likelihood at `pointer` (`/endpoints/<i>/likelihood`), with the
/// pointers it claims.
pub(crate) fn law(
    endpoint: &str,
    likelihood: &ObservationLikelihood,
    pointer: &str,
    chains: &[HiddenMarkovChain],
    values: &Values,
    declarations: &Declarations,
) -> (EndpointLaw, Vec<String>) {
    let mut builder = Builder {
        values,
        declarations,
        lines: Vec::new(),
        parameters: Vec::new(),
        claims: Vec::new(),
        families: Vec::new(),
        interpreted: true,
    };
    builder.likelihood(endpoint, likelihood, pointer, chains);
    (
        EndpointLaw {
            families: builder.families,
            lines: builder.lines,
            parameters: builder.parameters,
            interpreted: builder.interpreted,
        },
        builder.claims,
    )
}

/// `link^-1(x)`.
fn inverse_link(link: ParameterLink, x: &str) -> String {
    match link {
        ParameterLink::Identity => x.to_string(),
        ParameterLink::Log => format!("exp({x})"),
        ParameterLink::Logit => format!("expit({x})"),
    }
}

fn link_word(link: ParameterLink) -> &'static str {
    match link {
        ParameterLink::Identity => "identity",
        ParameterLink::Log => "log",
        ParameterLink::Logit => "logit",
    }
}

fn number(value: f64) -> String {
    value.to_string()
}

/// The kind word of a serde-tagged value.
fn kind_of<T: Serialize>(value: &T) -> String {
    serde_json::to_value(value)
        .ok()
        .and_then(|v| v["kind"].as_str().map(String::from))
        .unwrap_or_default()
}

/// The parameter fields of a dTBS or MBMA error model, by field name.
fn error_fields(error: &TbsErrorModel) -> Vec<(&'static str, &SemanticId)> {
    match error {
        TbsErrorModel::AdditiveNormal { sigma_add } => vec![("sigma_add", sigma_add)],
        TbsErrorModel::ProportionalNormal { sigma_prop } => vec![("sigma_prop", sigma_prop)],
        TbsErrorModel::CombinedNormal {
            sigma_add,
            sigma_prop,
        }
        | TbsErrorModel::CombinedSdNormal {
            sigma_add,
            sigma_prop,
        } => vec![("sigma_add", sigma_add), ("sigma_prop", sigma_prop)],
        TbsErrorModel::PowerNormal { sigma_prop, power } => {
            vec![("sigma_prop", sigma_prop), ("power", power)]
        }
    }
}

struct Builder<'a> {
    values: &'a Values,
    declarations: &'a Declarations,
    lines: Vec<String>,
    parameters: Vec<LawParameter>,
    claims: Vec<String>,
    families: Vec<String>,
    interpreted: bool,
}

impl Builder<'_> {
    fn claim(&mut self, pointer: String) {
        self.claims.push(pointer);
    }

    /// Record a parameter, merging a repeat of the same read into one row with both scopes.
    fn parameter(
        &mut self,
        id: &SemanticId,
        field: &str,
        meaning: Option<String>,
        scope: Option<&str>,
    ) {
        let scope: Vec<String> = scope.map(String::from).into_iter().collect();
        if let Some(row) = self
            .parameters
            .iter_mut()
            .find(|p| p.parameter == id.0 && p.field == field && p.meaning == meaning)
        {
            for s in scope {
                if !row.scope.contains(&s) {
                    row.scope.push(s);
                }
            }
            return;
        }
        let stored = self.values.get(&id.0);
        self.parameters.push(LawParameter {
            parameter: id.0.clone(),
            field: field.to_string(),
            meaning,
            scope,
            value: stored.map(|(v, _)| *v),
            unit: stored.map(|(_, u)| u.clone()),
        });
    }

    /// What a `time_to_event` endpoint declares of its process (issue #401): when risk runs,
    /// whether events recur, how they are assessed and which causes compete.
    fn event_process(
        &mut self,
        entry: Option<&str>,
        risk_gaps: Option<&RiskGaps>,
        process: &EventProcess,
        assessments: Option<&str>,
        causes: Option<&CompetingCauses>,
        pointer: &str,
    ) {
        if let Some(series) = entry {
            self.claim(format!("{pointer}/entry"));
            self.lines.push(format!(
                "risk starts at the subject's `{series}` (delayed entry); the analysis declares \
                 whether the random effects are those of the entrants or of their origin population"
            ));
        }
        if let Some(RiskGaps { suspend, resume }) = risk_gaps {
            self.claim(format!("{pointer}/risk_gaps/suspend"));
            self.claim(format!("{pointer}/risk_gaps/resume"));
            self.lines.push(format!(
                "no hazard accumulates from a `{suspend}` to the next `{resume}`"
            ));
        }
        if let EventProcess::Recurrent { clock, origin } = process {
            self.claim(format!("{pointer}/process/kind"));
            self.claim(format!("{pointer}/process/clock"));
            self.lines.push(format!(
                "events recur; the hazard is the intensity of the next one given the past, on {}, \
                 and one right-censored record ends follow-up",
                match clock {
                    RecurrenceClock::Total => "total time (an event does not restart it)",
                    RecurrenceClock::Gap => "gap time (it restarts at each event)",
                }
            ));
            if let Some(series) = origin {
                self.claim(format!("{pointer}/process/origin"));
                self.lines
                    .push(format!("the first gap runs from the subject's `{series}`"));
            }
        }
        if let Some(series) = assessments {
            self.claim(format!("{pointer}/assessments"));
            self.lines.push(format!(
                "an event may be known only to lie between two of the subject's `{series}`; a \
                 simulated one always is"
            ));
        }
        if let Some(CompetingCauses {
            record_value,
            causes,
        }) = causes
        {
            self.claim(format!("{pointer}/causes/record_value"));
            for (index, EventCause { id, code, hazard }) in causes.iter().enumerate() {
                for field in ["id", "code", "hazard"] {
                    self.claim(format!("{pointer}/causes/causes/{index}/{field}"));
                }
                self.lines.push(format!(
                    "competing cause {} ({} = {code}): hazard {}",
                    id.0, record_value.0, hazard.0
                ));
            }
        }
    }

    /// The kind's own fields, read with `explain`'s notes (a residual scale per field).
    fn kind_fields(
        &mut self,
        kind: &str,
        fields: &[(&'static str, &SemanticId)],
        pointer: &str,
        scope: Option<&str>,
    ) {
        let explanation = Grammar::new().explain(Topic::Likelihood, kind);
        for (field, id) in fields {
            let scale = explanation
                .as_ref()
                .and_then(|e| e.fields.iter().find(|f| f.name == *field))
                .and_then(|f| f.scale.clone());
            self.parameter(id, field, scale, scope);
            self.claim(format!("{pointer}/{field}"));
        }
    }

    fn definition(kind: &str) -> Option<String> {
        Grammar::new()
            .explain(Topic::Likelihood, kind)
            .and_then(|e| e.definition)
    }

    fn coefficient(
        &mut self,
        coefficient: &TermCoefficient,
        field: &str,
        meaning: String,
        pointer: String,
        scope: Option<&str>,
    ) -> String {
        self.claim(pointer);
        match coefficient {
            TermCoefficient::Residual { id } => {
                self.parameter(id, field, Some(meaning), scope);
                id.0.clone()
            }
            TermCoefficient::Constant { value } => number(*value),
        }
    }

    /// The right-hand side of `name = ...` for one family parameter.
    fn binding(
        &mut self,
        family: DistributionFamily,
        name: &str,
        binding: &ParameterBinding,
        pointer: String,
        scope: Option<&str>,
    ) -> String {
        let meaning = family.parameter_meaning(name).map(String::from);
        match binding {
            ParameterBinding::Prediction { link } => {
                self.claim(pointer);
                inverse_link(*link, "pred")
            }
            ParameterBinding::Lagged { link, terms } => {
                self.claim(format!("{pointer}/lagged/link"));
                let mut inner = String::from("pred");
                for (k, term) in terms.iter().enumerate() {
                    let LagTerm {
                        source,
                        transform,
                        coefficient,
                    } = term;
                    let source = match source {
                        LagSource::Lag => "lag",
                        LagSource::Dt => "dt",
                    };
                    let read = match transform {
                        LagTransform::Identity => source.to_string(),
                        LagTransform::Log => format!("ln({source})"),
                        LagTransform::Log1p => format!("ln(1 + {source})"),
                    };
                    let c = self.coefficient(
                        coefficient,
                        &format!("coefficient of {read} in {name}"),
                        format!(
                            "coefficient of {read} on the {} scale of {name}",
                            link_word(*link)
                        ),
                        format!("{pointer}/lagged/terms/{k}"),
                        scope,
                    );
                    inner.push_str(&format!(" + {c} * {read}"));
                }
                inverse_link(*link, &inner)
            }
            ParameterBinding::Shifted { link, shift } => {
                self.claim(format!("{pointer}/shifted/link"));
                let shifted = match (link, &meaning) {
                    (ParameterLink::Identity, Some(meaning)) => {
                        format!("additive shift of the {meaning}")
                    }
                    _ => format!("shift of {name} on the {} scale", link_word(*link)),
                };
                let s = self.coefficient(
                    shift,
                    &format!("shift of {name}"),
                    shifted,
                    format!("{pointer}/shifted/shift"),
                    scope,
                );
                inverse_link(*link, &format!("pred + {s}"))
            }
            ParameterBinding::Residual { id } => {
                self.claim(pointer);
                self.parameter(id, name, meaning, scope);
                id.0.clone()
            }
            ParameterBinding::Constant { value } => {
                self.claim(pointer);
                number(*value)
            }
        }
    }

    /// `family(name = binding, ...)`, its parameters in the family's canonical order.
    fn family_law(
        &mut self,
        family: DistributionFamily,
        parameters: &BTreeMap<String, ParameterBinding>,
        pointer: &str,
        scope: Option<&str>,
    ) -> String {
        if !self.families.iter().any(|f| f == family.name()) {
            self.families.push(family.name().to_string());
        }
        self.claim(format!("{pointer}/family"));
        let order: Vec<String> = match family.param_specs(parameters) {
            Ok(specs) => specs.into_iter().map(|s| s.name).collect(),
            Err(_) => parameters.keys().cloned().collect(),
        };
        let mut seen = BTreeSet::new();
        let mut parts = Vec::new();
        for name in order.iter().chain(parameters.keys()) {
            if !seen.insert(name.clone()) {
                continue;
            }
            if let Some(binding) = parameters.get(name) {
                let text = self.binding(
                    family,
                    name,
                    binding,
                    format!("{pointer}/parameters/{name}"),
                    scope,
                );
                parts.push(format!("{name} = {text}"));
            }
        }
        format!("{}({})", family.name(), parts.join(", "))
    }

    fn weight(
        &mut self,
        weight: Option<&MixedWeight>,
        label: &str,
        pointer: String,
        scope: Option<&str>,
    ) -> String {
        let Some(weight) = weight else {
            return "reference weight (logit 0)".into();
        };
        self.claim(pointer);
        match weight {
            MixedWeight::Residual { id } => {
                self.parameter(
                    id,
                    &format!("weight logit of {label}"),
                    Some("relative logit of the component's weight against the reference".into()),
                    scope,
                );
                format!("weight logit {}", id.0)
            }
            MixedWeight::Constant { value } => format!("weight logit {value}"),
            MixedWeight::LinearInPrediction {
                intercept,
                slope,
                transform,
            } => {
                let read = match transform {
                    PredictionTransform::Identity => "pred",
                    PredictionTransform::Log => "ln(pred)",
                };
                self.parameter(
                    intercept,
                    &format!("weight logit intercept of {label}"),
                    Some("intercept of the relative weight logit".into()),
                    scope,
                );
                self.parameter(
                    slope,
                    &format!("weight logit slope of {label}"),
                    Some(format!("slope of the relative weight logit on {read}")),
                    scope,
                );
                format!("weight logit {} + {} * {read}", intercept.0, slope.0)
            }
        }
    }

    /// One component of a mixture, as `weight: law`.
    fn component(
        &mut self,
        component: &MixedComponent,
        k: usize,
        pointer: &str,
        scope: Option<&str>,
    ) -> String {
        let label = format!("component {}", k + 1);
        let at = format!("{pointer}/{k}");
        self.claim(format!("{at}/kind"));
        match component {
            MixedComponent::Distribution {
                family,
                parameters,
                exclude,
                weight,
            } => {
                let weight = self.weight(weight.as_ref(), &label, format!("{at}/weight"), scope);
                let mut law = self.family_law(*family, parameters, &at, scope);
                if !exclude.is_empty() {
                    self.claim(format!("{at}/exclude"));
                    let values: Vec<String> = exclude.iter().map(|v| number(*v)).collect();
                    law.push_str(&format!(" excluding {}", values.join(", ")));
                }
                format!("{weight}: {law}")
            }
            MixedComponent::PointMass { value, weight } => {
                self.claim(format!("{at}/value"));
                let weight = self.weight(weight.as_ref(), &label, format!("{at}/weight"), scope);
                format!("{weight}: point mass at {}", number(*value))
            }
        }
    }

    fn emission(
        &mut self,
        emission: &HiddenEmission,
        pointer: &str,
        scope: Option<&str>,
    ) -> String {
        self.claim(format!("{pointer}/kind"));
        match emission {
            HiddenEmission::Distribution { family, parameters } => {
                self.family_law(*family, parameters, pointer, scope)
            }
            HiddenEmission::MixedLikelihood { components } => {
                let parts: Vec<String> = components
                    .iter()
                    .enumerate()
                    .map(|(k, c)| self.component(c, k, &format!("{pointer}/components"), scope))
                    .collect();
                format!("mixture({})", parts.join("; "))
            }
        }
    }

    fn lag_branch(&mut self, branch: &LagBranch, pointer: &str, scope: &str) -> String {
        self.claim(format!("{pointer}/kind"));
        let LagBranch::Distribution { family, parameters } = branch;
        self.family_law(*family, parameters, pointer, Some(scope))
    }

    fn logit(
        &mut self,
        logit: &HiddenLogit,
        field: &str,
        pointer: String,
        scope: Option<&str>,
    ) -> String {
        self.claim(pointer);
        match logit {
            HiddenLogit::Residual { id } => {
                self.parameter(
                    id,
                    field,
                    Some("relative logit against the reference state".into()),
                    scope,
                );
                id.0.clone()
            }
            HiddenLogit::Constant { value } => number(*value),
            HiddenLogit::Expression(expression) => {
                format!("({})", print(expression, self.declarations))
            }
        }
    }

    /// `state: logit x + c * g(gap)`, or `state: reference`.
    fn target(&mut self, target: &HiddenTarget, context: &str, pointer: &str) -> String {
        let HiddenTarget {
            state,
            logit,
            gap_terms,
        } = target;
        self.claim(format!("{pointer}/state"));
        let mut text = match logit {
            None => "reference".to_string(),
            Some(logit) => format!(
                "logit {}",
                self.logit(
                    logit,
                    &format!("logit of {context} {}", state.0),
                    format!("{pointer}/logit"),
                    None
                )
            ),
        };
        for (k, term) in gap_terms.iter().enumerate() {
            let GapTerm {
                transform,
                coefficient,
            } = term;
            let read = match transform {
                LagTransform::Identity => "gap".to_string(),
                LagTransform::Log => "ln(gap)".to_string(),
                LagTransform::Log1p => "ln(1 + gap)".to_string(),
            };
            let c = self.coefficient(
                coefficient,
                &format!("gap coefficient of {context} {}", state.0),
                format!("coefficient of {read} in the relative logit"),
                format!("{pointer}/gap_terms/{k}"),
                None,
            );
            text.push_str(&format!(" + {c} * {read}"));
        }
        format!("{} {text}", state.0)
    }

    fn likelihood(
        &mut self,
        endpoint: &str,
        likelihood: &ObservationLikelihood,
        pointer: &str,
        chains: &[HiddenMarkovChain],
    ) {
        let kind = kind_of(likelihood);
        self.claim(format!("{pointer}/kind"));
        let definition = Self::definition(&kind);
        match likelihood {
            ObservationLikelihood::AdditiveNormal { sigma_add } => {
                self.lines.extend(definition);
                self.kind_fields(&kind, &[("sigma_add", sigma_add)], pointer, None);
            }
            ObservationLikelihood::ProportionalNormal { sigma_prop } => {
                self.lines.extend(definition);
                self.kind_fields(&kind, &[("sigma_prop", sigma_prop)], pointer, None);
            }
            ObservationLikelihood::CombinedNormal {
                sigma_add,
                sigma_prop,
            }
            | ObservationLikelihood::CombinedSdNormal {
                sigma_add,
                sigma_prop,
            } => {
                self.lines.extend(definition);
                self.kind_fields(
                    &kind,
                    &[("sigma_add", sigma_add), ("sigma_prop", sigma_prop)],
                    pointer,
                    None,
                );
            }
            ObservationLikelihood::PowerNormal { sigma_prop, power } => {
                self.lines.extend(definition);
                self.kind_fields(
                    &kind,
                    &[("sigma_prop", sigma_prop), ("power", power)],
                    pointer,
                    None,
                );
            }
            ObservationLikelihood::LogNormal { sigma_log } => {
                self.lines.extend(definition);
                self.kind_fields(&kind, &[("sigma_log", sigma_log)], pointer, None);
            }
            ObservationLikelihood::GeometricDistance {
                time_scale,
                response_scale,
                interval,
                dispersion,
            } => {
                self.lines.extend(definition);
                self.lines.push(format!(
                    "T = {} {}, S = {} {}, u from {} to {} {}: one unit of distance along time, \
                     along the response, and the part of the curve a nearest point is sought on",
                    number(time_scale.value),
                    time_scale.unit.symbol,
                    number(response_scale.value),
                    response_scale.unit.symbol,
                    number(interval.start),
                    number(interval.end),
                    interval.unit.symbol,
                ));
                for field in ["time_scale", "response_scale", "interval"] {
                    self.claim(format!("{pointer}/{field}"));
                }
                self.kind_fields(&kind, &[("dispersion", dispersion)], pointer, None);
            }
            ObservationLikelihood::NegativeBinomial { alpha } => {
                self.lines.extend(definition);
                self.kind_fields(&kind, &[("alpha", alpha)], pointer, None);
            }
            ObservationLikelihood::Poisson
            | ObservationLikelihood::ExponentialTte
            | ObservationLikelihood::BernoulliLogit => {
                self.lines.extend(definition);
            }
            ObservationLikelihood::TimeToEvent {
                end_of_follow_up,
                entry,
                risk_gaps,
                process,
                assessments,
                causes,
            } => {
                self.lines.extend(definition);
                self.event_process(
                    entry.as_deref(),
                    risk_gaps.as_ref(),
                    process,
                    assessments.as_deref(),
                    causes.as_ref(),
                    pointer,
                );
                if let Some(covariate) = end_of_follow_up {
                    self.claim(format!("{pointer}/end_of_follow_up"));
                    self.lines.push(format!(
                        "a simulated event time is censored at covariate {} (the end of follow-up)",
                        covariate.0
                    ));
                }
            }
            ObservationLikelihood::TransformBothSides { transform, error } => {
                let g = self.transform(transform, &format!("{pointer}/transform"));
                let error_kind = kind_of(error);
                self.claim(format!("{pointer}/error/kind"));
                let error_definition =
                    Self::definition(&error_kind).unwrap_or_else(|| error_kind.clone());
                self.lines.push(format!(
                    "g(y) - g(pred) is normal, {error_definition} read with g(pred) for pred; g = {g}"
                ));
                self.kind_fields(
                    &error_kind,
                    &error_fields(error),
                    &format!("{pointer}/error"),
                    None,
                );
            }
            ObservationLikelihood::SampleSizeScaled { n, error } => {
                self.claim(format!("{pointer}/n"));
                let NBinding::Event { statistic } = n;
                let error_kind = kind_of(error);
                self.claim(format!("{pointer}/error/kind"));
                let error_definition =
                    Self::definition(&error_kind).unwrap_or_else(|| error_kind.clone());
                self.lines.push(format!(
                    "a reported mean of n underlying observations (n = summary statistic {}): {error_definition}, divided by n",
                    statistic.0
                ));
                self.kind_fields(
                    &error_kind,
                    &error_fields(error),
                    &format!("{pointer}/error"),
                    None,
                );
            }
            ObservationLikelihood::Custom {
                parameters,
                observed_nll,
                censored_nll,
                right_censored_nll,
                interval_censored_nll,
                fisher_weight,
                expected_observation,
                support,
            } => {
                let d = self.declarations;
                self.claim(format!("{pointer}/observed_nll"));
                self.lines
                    .push(format!("-ln p(y | pred) = {}", print(observed_nll, d)));
                let optional: [(&str, &str, Option<&mantra_model::Expression>); 5] = [
                    (
                        "censored_nll",
                        "left-censored (y < lloq)",
                        censored_nll.as_ref(),
                    ),
                    (
                        "right_censored_nll",
                        "right-censored (y > uloq)",
                        right_censored_nll.as_deref(),
                    ),
                    (
                        "interval_censored_nll",
                        "interval-censored",
                        interval_censored_nll.as_deref(),
                    ),
                    ("fisher_weight", "Fisher weight", fisher_weight.as_ref()),
                    (
                        "expected_observation",
                        "E(y | pred)",
                        expected_observation.as_ref(),
                    ),
                ];
                for (field, label, expression) in optional {
                    if let Some(expression) = expression {
                        self.claim(format!("{pointer}/{field}"));
                        self.lines
                            .push(format!("{label}: {}", print(expression, d)));
                    }
                }
                match support {
                    Some(support) => {
                        self.claim(format!("{pointer}/support"));
                        self.lines.push(format!(
                            "support: {}",
                            match support {
                                CustomSupport::Continuous => "continuous (a density)",
                                CustomSupport::Discrete => "integer-valued (a mass function)",
                            }
                        ));
                    }
                    None => self
                        .lines
                        .push("support: not declared (classified from the density)".into()),
                }
                for (k, id) in parameters.iter().enumerate() {
                    self.claim(format!("{pointer}/parameters/{k}"));
                    self.parameter(id, "parameter", None, None);
                }
            }
            ObservationLikelihood::Distribution { family, parameters } => {
                let law = self.family_law(*family, parameters, pointer, None);
                self.lines.push(format!("y ~ {law}"));
            }
            ObservationLikelihood::MixedLikelihood { components } => {
                self.lines
                    .push("y ~ a finite mixture (weights are relative logits):".into());
                for (k, component) in components.iter().enumerate() {
                    let text = self.component(
                        component,
                        k,
                        &format!("{pointer}/components"),
                        Some(&format!("component {}", k + 1)),
                    );
                    self.lines.push(format!("  {text}"));
                }
            }
            ObservationLikelihood::ObservedLagLikelihood {
                initial,
                transitions,
                otherwise,
            } => {
                self.lines.push(
                    "conditional on the previous observed value of this endpoint (lag):".into(),
                );
                let law =
                    self.lag_branch(initial, &format!("{pointer}/initial"), "no previous value");
                self.lines.push(format!("  no previous value: {law}"));
                for (k, transition) in transitions.iter().enumerate() {
                    let at = format!("{pointer}/transitions/{k}");
                    self.claim(format!("{at}/from"));
                    let scope = format!("after {}", number(transition.from));
                    let law = self.lag_branch(&transition.to, &format!("{at}/to"), &scope);
                    self.lines
                        .push(format!("  previous = {}: {law}", number(transition.from)));
                }
                if let Some(otherwise) = otherwise {
                    let law =
                        self.lag_branch(otherwise, &format!("{pointer}/otherwise"), "otherwise");
                    self.lines.push(format!("  otherwise: {law}"));
                }
            }
            ObservationLikelihood::HiddenMarkovLikelihood {
                states,
                initial,
                transitions,
                transition_rates,
            } => {
                self.lines.push(
                    "conditional on a hidden state (the subject likelihood is the forward-algorithm marginal over state paths):"
                        .into(),
                );
                let names: Vec<String> = states.iter().map(|s| s.id.0.clone()).collect();
                for (k, state) in states.iter().enumerate() {
                    let at = format!("{pointer}/states/{k}");
                    self.claim(format!("{at}/id"));
                    let law = self.emission(
                        &state.emission,
                        &format!("{at}/emission"),
                        Some(&state.id.0),
                    );
                    self.lines.push(format!("  {}: {law}", state.id.0));
                }
                self.chain_rows(initial, transitions, transition_rates, pointer);
                self.every_state(&names);
            }
            ObservationLikelihood::HiddenMarkovMember { chain, emissions } => {
                self.claim(format!("{pointer}/chain"));
                let declared = chains.iter().find(|c| c.id == *chain);
                let others: Vec<String> = declared
                    .map(|c| {
                        c.correlations
                            .iter()
                            .filter(|r| r.members.iter().any(|m| m.0 == endpoint))
                            .flat_map(|r| r.members.iter())
                            .filter(|m| m.0 != endpoint)
                            .map(|m| m.0.clone())
                            .collect()
                    })
                    .unwrap_or_default();
                let joint = if others.is_empty() {
                    String::new()
                } else {
                    format!(
                        "; within a state, bivariate normal with {} (see hidden chains)",
                        others.join(", ")
                    )
                };
                self.lines.push(format!(
                    "conditional on the state of shared chain {} and the subject effects (scored jointly with the chain's other members, never as an independent endpoint{joint}):",
                    chain.0
                ));
                for (k, emission) in emissions.iter().enumerate() {
                    let at = format!("{pointer}/emissions/{k}");
                    self.claim(format!("{at}/state"));
                    let law = self.emission(
                        &emission.emission,
                        &format!("{at}/emission"),
                        Some(&emission.state.0),
                    );
                    self.lines.push(format!("  {}: {law}", emission.state.0));
                }
                if let Some(chain) = declared {
                    let names: Vec<String> = chain.states.iter().map(|s| s.0.clone()).collect();
                    self.every_state(&names);
                }
            }
            ObservationLikelihood::MbmaTruncatedSummary { .. }
            | ObservationLikelihood::MbmaOrderStatisticSummary { .. }
            | ObservationLikelihood::AggregateLikelihood { .. } => {
                // No law of its own here: its fields are listed, rendered generically.
                self.interpreted = false;
                self.lines.push(format!(
                    "{kind}: an aggregate record's summaries (no law restated here; its fields are listed under the coverage)"
                ));
            }
        }
    }

    /// The initial and transition rows of a hidden chain, as lines.
    pub(crate) fn chain_rows(
        &mut self,
        initial: &[HiddenTarget],
        transitions: &[mantra_model::HiddenTransitionRow],
        rates: &[mantra_model::HiddenGeneratorRow],
        pointer: &str,
    ) {
        let parts: Vec<String> = initial
            .iter()
            .enumerate()
            .map(|(k, t)| self.target(t, "initial", &format!("{pointer}/initial/{k}")))
            .collect();
        self.lines.push(format!("  initial: {}", parts.join(", ")));
        for (r, row) in transitions.iter().enumerate() {
            let at = format!("{pointer}/transitions/{r}");
            self.claim(format!("{at}/from"));
            let parts: Vec<String> = row
                .to
                .iter()
                .enumerate()
                .map(|(k, t)| {
                    self.target(t, &format!("{} ->", row.from.0), &format!("{at}/to/{k}"))
                })
                .collect();
            self.lines
                .push(format!("  from {}: {}", row.from.0, parts.join(", ")));
        }
        for (r, row) in rates.iter().enumerate() {
            let at = format!("{pointer}/transition_rates/{r}");
            self.claim(format!("{at}/from"));
            let mut parts = Vec::new();
            for (k, target) in row.to.iter().enumerate() {
                self.claim(format!("{at}/to/{k}/state"));
                let rate = self.coefficient(
                    &target.rate,
                    &format!("rate {} -> {}", row.from.0, target.state.0),
                    "continuous-time transition rate (a generator entry)".into(),
                    format!("{at}/to/{k}/rate"),
                    None,
                );
                parts.push(format!("rate to {} = {rate}", target.state.0));
            }
            self.lines
                .push(format!("  from {}: {}", row.from.0, parts.join(", ")));
        }
    }

    /// A parameter read in every state reads `every state`, not the list.
    fn every_state(&mut self, states: &[String]) {
        let all: BTreeSet<&String> = states.iter().collect();
        for parameter in &mut self.parameters {
            let scope: BTreeSet<&String> = parameter.scope.iter().collect();
            if states.len() > 1 && scope == all {
                parameter.scope = vec!["every state".into()];
            }
        }
    }

    fn transform(&mut self, transform: &TbsTransform, pointer: &str) -> String {
        self.claim(format!("{pointer}/kind"));
        let fields: Vec<(&str, &SemanticId)> = match transform {
            TbsTransform::BoxCox { lambda } => vec![("lambda", lambda)],
            TbsTransform::TukeyGh { g, h, s } => {
                let mut fields = vec![("g", g), ("h", h)];
                fields.extend(s.as_ref().map(|s| ("s", s)));
                fields
            }
            TbsTransform::HeavyTailTDist { df } => vec![("df", df)],
        };
        let mut parts = Vec::new();
        for (field, id) in fields {
            self.claim(format!("{pointer}/{field}"));
            self.parameter(
                id,
                field,
                transform.parameter_meaning(field).map(String::from),
                None,
            );
            parts.push(format!("{field} = {}", id.0));
        }
        format!("{}({})", kind_of(transform), parts.join(", "))
    }
}

/// The lines and parameters of a shared hidden chain (issue #386), from the same composition as
/// the endpoints' laws.
pub(crate) fn chain_law(
    chain: &HiddenMarkovChain,
    pointer: &str,
    values: &Values,
    declarations: &Declarations,
) -> (EndpointLaw, Vec<String>) {
    let mut builder = Builder {
        values,
        declarations,
        lines: Vec::new(),
        parameters: Vec::new(),
        claims: Vec::new(),
        families: Vec::new(),
        interpreted: true,
    };
    let HiddenMarkovChain {
        id,
        states,
        initial,
        transitions,
        transition_rates,
        correlations,
    } = chain;
    builder.claim(format!("{pointer}/id"));
    builder.claim(format!("{pointer}/states"));
    builder.lines.push(format!(
        "states {} (relative logits against each row's reference)",
        states
            .iter()
            .map(|s| s.0.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    ));
    builder.chain_rows(initial, transitions, transition_rates, pointer);
    for (r, correlation) in correlations.iter().enumerate() {
        let at = format!("{pointer}/correlations/{r}");
        builder.claim(format!("{at}/members"));
        let members: Vec<&str> = correlation.members.iter().map(|m| m.0.as_str()).collect();
        let mut parts = Vec::new();
        for (k, state) in correlation.states.iter().enumerate() {
            builder.claim(format!("{at}/states/{k}/state"));
            let rho = builder.coefficient(
                &state.rho,
                &format!("correlation of {}", members.join(" and ")),
                "residual correlation of the members' normal emissions within the state".into(),
                format!("{at}/states/{k}/rho"),
                Some(&state.state.0),
            );
            parts.push(format!("{rho} in {}", state.state.0));
        }
        builder.lines.push(format!(
            "  {} are joint bivariate-normal emissions: residual correlation {}",
            members.join(" and "),
            parts.join(", ")
        ));
    }
    let _ = id;
    (
        EndpointLaw {
            families: Vec::new(),
            lines: builder.lines,
            parameters: builder.parameters,
            interpreted: true,
        },
        builder.claims,
    )
}
