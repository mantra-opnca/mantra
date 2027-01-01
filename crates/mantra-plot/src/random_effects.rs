//! Random-effect views (issue #87): each effect's empirical Bayes estimates read from a
//! diagnostics report, against the prior the model declares for them. Subject-level effects
//! (etas) and occasion-level effects (kappas, pooled per effect across occasions) are the same
//! views: the distribution with the `N(0, omega)` density over it (and, where the report's SHASH
//! diagnostic fitted one, the fitted SHASH density, with its test in the notes), the normal QQ of
//! the omega-standardized estimates, and the estimates against a declared baseline covariate.
//! Each effect's shrinkage is stated on its panel, since shrinkage pulls the estimates towards
//! zero and narrows them below their prior. Effects are panels or overlaid in their own colours;
//! a panel cap counts the effects it leaves out. Nothing here is computed but what is drawn: the
//! estimates, prior, shrinkage and SHASH fit are the report's.

use crate::distribution::{self, Group};
use crate::stat::{self, HistogramRequest};
use crate::{
    builder, Column, ColumnRole, FacetScales, Figure, Geom, GroupLayout, Mapping, PanelKey,
    PanelNote, Positions, RecordIdentity, ReferenceLine, Scale, SeriesData, SeriesRole,
};
use mantra_engine::diagnostics::PopulationDiagnostics;
use mantra_engine::occasion_diagnostics::KappaShrinkage;
use mantra_engine::occasion_execution::KappaCoordinateProvenance;
use std::collections::BTreeMap;

/// Which random effects a view reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    /// Subject-level effects (etas).
    Subject,
    /// Occasion-level effects (kappas), each pooled across occasions.
    Occasion,
    /// Group-level effects (group kappas), one value per group.
    Group,
}

impl Level {
    fn symbol(self) -> &'static str {
        match self {
            Self::Subject => "eta",
            Self::Occasion => "kappa",
            Self::Group => "group kappa",
        }
    }

    fn prior(self) -> &'static str {
        match self {
            Self::Subject => "omega",
            Self::Occasion => "pi",
            Self::Group => "sigma_group",
        }
    }
}

/// A SHASH density the report's diagnostic fitted to one effect's estimates.
#[derive(Debug, Clone, PartialEq)]
pub struct ShashFit {
    pub location: f64,
    pub scale: f64,
    pub epsilon: f64,
    pub delta: f64,
}

impl ShashFit {
    /// The fitted density at `x` (`mantra_engine::variability::shash_density`).
    pub fn density(&self, x: f64) -> f64 {
        mantra_engine::variability::shash_density(
            x,
            self.location,
            self.scale,
            self.epsilon,
            self.delta,
        )
    }
}

/// One effect's estimates and what the report says of them.
#[derive(Debug, Clone, PartialEq)]
pub struct EffectSample {
    pub name: String,
    /// The prior standard deviation, `sqrt(omega_kk)` (or `sqrt(pi_kk)`).
    pub population_sd: f64,
    /// SD shrinkage in percent, where the report has it.
    pub shrinkage_percent: Option<f64>,
    pub values: Vec<f64>,
    /// The subject (and occasion) each value is of.
    pub identity: Vec<RecordIdentity>,
    pub labels: Vec<String>,
    /// Values the view leaves out, by reason (a pinned or marginalized kappa).
    pub left_out: Vec<(String, usize)>,
    pub shash: Option<ShashFit>,
    /// The SHASH diagnostic's test (p-values), or its failure.
    pub shash_note: Option<String>,
    /// The SHASH diagnostic's classification of the estimates, in words.
    pub shash_classification: Option<String>,
}

/// The SHASH diagnostic's test, short enough for a panel: its score test's p-value and, where
/// the score gate sent the effect to a SHASH fit, the likelihood ratio's.
fn shash_words(score_p: Option<f64>, deviance: Option<f64>, p: Option<f64>) -> Option<String> {
    let mut parts = Vec::new();
    if let Some(p) = score_p {
        parts.push(format!("SHASH score p = {p:.3}"));
    }
    if let (Some(d), Some(p)) = (deviance, p) {
        if d > 0.0 {
            parts.push(format!("LR p = {p:.3}"));
        }
    }
    (!parts.is_empty()).then(|| parts.join(", "))
}

/// The subject-level effects' estimates, one sample per effect in the report's order.
pub fn eta_samples(report: &PopulationDiagnostics) -> Result<Vec<EffectSample>, String> {
    if !report.eta_level_diagnostics_computed || report.eta_shrinkage.is_empty() {
        return Err(
            "the diagnostics report has no one set of subject-level estimates: a model with classes \
             has a set in each class, and occasion effects are read with the occasion level"
                .into(),
        );
    }
    Ok(report
        .eta_shrinkage
        .iter()
        .enumerate()
        .map(|(k, s)| {
            let mut values = Vec::new();
            let mut identity = Vec::new();
            let mut labels = Vec::new();
            for subject in &report.subjects {
                if let Some(v) = subject.eta.get(k) {
                    values.push(*v);
                    identity.push(RecordIdentity {
                        subject: Some(subject.subject.0.clone()),
                        ..RecordIdentity::default()
                    });
                    labels.push(subject.subject.0.clone());
                }
            }
            let shash = match (
                s.shash_location,
                s.shash_scale,
                s.shash_epsilon,
                s.shash_delta,
            ) {
                (Some(location), Some(scale), Some(epsilon), Some(delta)) => Some(ShashFit {
                    location,
                    scale,
                    epsilon,
                    delta,
                }),
                _ => None,
            };
            let shash_note = match &s.shash_failure {
                Some(failure) => Some(format!("SHASH diagnostic failed: {failure}")),
                None => shash_words(s.shash_score_p_value, s.shash_deviance, s.shash_p_value),
            };
            EffectSample {
                name: s.name.clone(),
                population_sd: s.population_sd,
                shrinkage_percent: Some(s.sd_shrinkage_percent),
                values,
                identity,
                labels,
                left_out: Vec::new(),
                shash,
                shash_note,
                shash_classification: s.shash_classification.clone(),
            }
        })
        .collect())
}

/// The occasion-level effects' estimates, each pooled across every subject and occasion group:
/// estimated coordinates only, a pinned (prior-mean) or marginalized one counted, never drawn.
pub fn kappa_samples(report: &PopulationDiagnostics) -> Result<Vec<EffectSample>, String> {
    let Some(occasions) = &report.kappa_shrinkage else {
        return Err("the model has no occasion-level effects: the report holds no kappas".into());
    };
    // Each dimension's name and prior variance, in dimension order, from the first rollup that
    // states them; the shrinkage from the pooled rollup where one was requested.
    let mut dims: Vec<(String, f64, Option<f64>)> = Vec::new();
    for entry in &occasions.kappa_shrinkage {
        let (name, variance, pooled) = match entry {
            KappaShrinkage::PosteriorVariance(s) => (&s.name, s.population_variance, None),
            KappaShrinkage::Pooled(s) => {
                (&s.name, s.population_variance, Some(s.sd_shrinkage_percent))
            }
            KappaShrinkage::PerIndex(s) => (&s.name, s.population_variance, None),
            KappaShrinkage::Stratified(s) => (&s.name, s.population_variance, None),
            KappaShrinkage::GeometryFirst(_) => continue,
        };
        match dims.iter_mut().find(|(n, _, _)| n == name) {
            Some(d) => d.2 = d.2.or(pooled),
            None => dims.push((name.clone(), variance, pooled)),
        }
    }
    if dims.is_empty() {
        return Err(
            "the report's occasion-level section names no kappa dimension: request a kappa \
             shrinkage candidate from `mantra diagnostics`"
                .into(),
        );
    }
    if occasions.subjects.is_empty() {
        return Err(
            "the report keeps no per-occasion kappas, only their rollups: run `mantra diagnostics` \
             with an occasion diagnostics request that sets `include_subject_detail`"
                .into(),
        );
    }
    let shape: BTreeMap<&str, &mantra_engine::occasion_diagnostics::KappaShapeDiagnostic> =
        occasions
            .kappa_shape
            .iter()
            .map(|s| (s.name.as_str(), s))
            .collect();
    Ok(dims
        .into_iter()
        .enumerate()
        .map(|(l, (name, variance, shrinkage))| {
            let mut values = Vec::new();
            let mut identity = Vec::new();
            let mut labels = Vec::new();
            let (mut pinned, mut marginalized) = (0usize, 0usize);
            for group in &occasions.subjects {
                match group.provenance.get(l) {
                    Some(KappaCoordinateProvenance::Estimated) => {}
                    Some(KappaCoordinateProvenance::Pinned { .. }) => {
                        pinned += 1;
                        continue;
                    }
                    Some(KappaCoordinateProvenance::Marginalized) | None => {
                        marginalized += 1;
                        continue;
                    }
                }
                if let Some(v) = group.kappa.get(l) {
                    values.push(*v);
                    identity.push(RecordIdentity {
                        subject: Some(group.subject.0.clone()),
                        ..RecordIdentity::default()
                    });
                    labels.push(format!("{} occasion {}", group.subject.0, group.label));
                }
            }
            let mut left_out = Vec::new();
            if pinned > 0 {
                left_out.push(("pinned at the prior mean".to_string(), pinned));
            }
            if marginalized > 0 {
                left_out.push(("marginalized".to_string(), marginalized));
            }
            let diagnostic = shape.get(name.as_str());
            let fit = diagnostic.and_then(|d| d.shash.as_ref());
            let shash = fit.and_then(|f| {
                Some(ShashFit {
                    location: f.shash_location?,
                    scale: f.shash_scale?,
                    epsilon: f.shash_epsilon,
                    delta: f.shash_delta,
                })
            });
            let shash_note = match (fit, diagnostic.and_then(|d| d.shash_failure.as_ref())) {
                (_, Some(failure)) => Some(format!("SHASH diagnostic failed: {failure}")),
                (Some(f), None) => {
                    shash_words(Some(f.score_p_value), Some(f.deviance), Some(f.p_value))
                }
                (None, None) => None,
            };
            EffectSample {
                name,
                population_sd: variance.sqrt(),
                shrinkage_percent: shrinkage,
                values,
                identity,
                labels,
                left_out,
                shash,
                shash_note,
                shash_classification: fit.map(|f| f.diagnostic_classification.clone()),
            }
        })
        .collect())
}

/// The group-level effects' estimates, one value per group: a group whose mode search did not
/// converge is counted, never drawn.
pub fn group_kappa_samples(report: &PopulationDiagnostics) -> Result<Vec<EffectSample>, String> {
    use mantra_engine::group_diagnostics::GroupKappaShrinkage as G;
    let Some(groups) = &report.kappa_group_shrinkage else {
        return Err(
            "the model has no group-level effects: the report holds no group kappas".into(),
        );
    };
    let mut dims: Vec<(String, f64, Option<f64>)> = Vec::new();
    for entry in &groups.kappa_group_shrinkage {
        let (name, variance, pooled) = match entry {
            G::PosteriorVariance(s) => (&s.name, s.population_variance, None),
            G::Pooled(s) => (&s.name, s.population_variance, Some(s.sd_shrinkage_percent)),
            G::Stratified(s) => (&s.name, s.population_variance, None),
            G::PerGroup(s) => (&s.name, s.population_variance, None),
            G::GeometryFirst(_) => continue,
        };
        match dims.iter_mut().find(|(n, _, _)| n == name) {
            Some(d) => d.2 = d.2.or(pooled),
            None => dims.push((name.clone(), variance, pooled)),
        }
    }
    if dims.is_empty() {
        return Err(
            "the report's group-level section names no kappa dimension: request a group kappa \
             shrinkage candidate from `mantra diagnostics`"
                .into(),
        );
    }
    if groups.groups.is_empty() {
        return Err(
            "the report keeps no per-group kappas, only their rollups: run `mantra diagnostics` \
             with a group diagnostics request that sets `include_group_detail`"
                .into(),
        );
    }
    Ok(dims
        .into_iter()
        .enumerate()
        .map(|(l, (name, variance, shrinkage))| {
            let (mut values, mut identity, mut labels) = (Vec::new(), Vec::new(), Vec::new());
            let mut unconverged = 0usize;
            for group in &groups.groups {
                if !group.converged {
                    unconverged += 1;
                    continue;
                }
                if let Some(v) = group.kappa_group.get(l) {
                    values.push(*v);
                    identity.push(RecordIdentity::default());
                    labels.push(format!("group {}", group.group_label));
                }
            }
            EffectSample {
                name,
                population_sd: variance.sqrt(),
                shrinkage_percent: shrinkage,
                values,
                identity,
                labels,
                left_out: if unconverged > 0 {
                    vec![(
                        "groups whose mode search did not converge".into(),
                        unconverged,
                    )]
                } else {
                    Vec::new()
                },
                shash: None,
                shash_note: None,
                shash_classification: None,
            }
        })
        .collect())
}

/// What every view shares: the level, the layout and the panel cap.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EffectViews {
    pub level: Level,
    pub layout: GroupLayout,
    /// At most this many effects are drawn, in the report's order; the rest are counted.
    pub max_panels: usize,
    /// Each estimate divided by its prior SD (the QQ view always is).
    pub standardized: bool,
}

/// The samples a view draws (the first `max_panels` with a value) and the notes on the rest.
fn kept(samples: &[EffectSample], views: &EffectViews) -> (Vec<EffectSample>, Vec<String>) {
    let mut notes = Vec::new();
    let mut out = Vec::new();
    let mut beyond = Vec::new();
    for s in samples {
        if s.values.is_empty() {
            notes.push(format!("{}: no estimated value to draw", s.name));
        } else if out.len() < views.max_panels.max(1) {
            out.push(s.clone());
        } else {
            beyond.push(s.name.clone());
        }
    }
    if !beyond.is_empty() {
        notes.push(format!(
            "{} more effects not drawn (at most {} panels): {}",
            beyond.len(),
            views.max_panels.max(1),
            beyond.join(", ")
        ));
    }
    (out, notes)
}

fn scaled(s: &EffectSample, standardized: bool) -> Vec<f64> {
    if standardized {
        s.values.iter().map(|v| v / s.population_sd).collect()
    } else {
        s.values.clone()
    }
}

/// Adds the text column `effect` (every row `name`) to the table of layer `layer_id`.
fn tag(figure: &mut Figure, layer_id: &str, name: &str) {
    let Some(table_id) = figure.layer(layer_id).and_then(|l| l.table.clone()) else {
        return;
    };
    if let Some(table) = figure.tables.iter_mut().find(|t| t.id == table_id) {
        let rows = table.rows();
        table.columns.push(Column::text(
            "effect",
            ColumnRole::Value,
            vec![Some(name.to_string()); rows],
        ));
    }
}

/// Splits by effect and states, per effect, its shrinkage, what was left out and its SHASH test:
/// on its panel where effects are panels, else in the notes, named.
fn finish(
    figure: &mut Figure,
    samples: &[EffectSample],
    views: &EffectViews,
    notes: Vec<String>,
) -> Result<(), String> {
    let names: Vec<String> = samples.iter().map(|s| s.name.clone()).collect();
    let scales = if views.standardized {
        FacetScales::Fixed
    } else {
        FacetScales::Free
    };
    crate::split_by(figure, "effect", "effect", names, views.layout, scales)?;
    for s in samples {
        let mut facts = vec![format!("n = {}", s.values.len())];
        if let Some(shrinkage) = s.shrinkage_percent {
            // A shrinkage that rounds to zero prints as 0, never -0.
            let shown = if shrinkage.abs() < 0.5 {
                0.0
            } else {
                shrinkage
            };
            facts.push(format!("SD shrinkage {shown:.0}%"));
        }
        for (reason, count) in &s.left_out {
            facts.push(format!("{count} {reason}, not drawn"));
        }
        if let Some(note) = &s.shash_note {
            facts.push(note.clone());
        }
        let text = facts.join("; ");
        if figure.facet.is_some() {
            figure.panel_notes.push(PanelNote {
                panel: PanelKey(vec![("effect".into(), s.name.clone())]),
                text,
            });
        } else {
            figure.notes.push(format!("{}: {text}", s.name));
        }
    }
    for s in samples {
        if let Some(c) = &s.shash_classification {
            figure
                .notes
                .push(format!("{}, SHASH diagnostic: {c}", s.name));
        }
    }
    figure.notes.extend(notes);
    Ok(())
}

fn value_scale(views: &EffectViews) -> Scale {
    let level = views.level;
    if views.standardized {
        Scale::continuous(format!(
            "{} / sqrt({}) (standardized estimate)",
            level.symbol(),
            level.prior()
        ))
    } else {
        Scale::continuous(format!("{} (empirical Bayes estimate)", level.symbol()))
    }
}

/// A density histogram of each effect's estimates (Freedman-Diaconis bins) with the prior
/// `N(0, omega)` density over it, and the SHASH density the report fitted where it fitted one.
pub fn distribution_figure(
    samples: &[EffectSample],
    views: &EffectViews,
) -> Result<Figure, String> {
    let (samples, notes) = kept(samples, views);
    if samples.is_empty() {
        return Err("no effect has an estimate to draw".into());
    }
    let level = views.level;
    let mut figure = Figure::new(
        format!("Distribution of the {} estimates", level.symbol()),
        value_scale(views),
        Scale::continuous("density"),
    );
    builder::stamp(&mut figure, "random_effect_distribution");
    let request = HistogramRequest {
        bins: stat::Bins::FreedmanDiaconis,
        closed: stat::Closed::Left,
        normalization: stat::Normalization::Density,
    };
    for s in &samples {
        let values = scaled(s, views.standardized);
        let groups = [Group::new(s.name.clone(), values.clone())];
        let one = distribution::histogram(
            "",
            Scale::continuous(""),
            &groups,
            &request,
            GroupLayout::Panels,
        )
        .map_err(|e| format!("{}: {e}", s.name))?;
        for layer in one.layers.iter().map(|l| l.id.clone()).collect::<Vec<_>>() {
            if let Some(id) = figure.adopt_layer(&one, &layer) {
                tag(&mut figure, &id, &s.name);
            }
        }
        // The prior and the fitted SHASH over the histogram's reach and the prior's +-4 SD.
        let sd = if views.standardized {
            1.0
        } else {
            s.population_sd
        };
        let (lo, hi) = values
            .iter()
            .fold((-4.0 * sd, 4.0 * sd), |(a, b), v| (a.min(*v), b.max(*v)));
        let grid: Vec<f64> = (0..=200)
            .map(|i| lo + (hi - lo) * i as f64 / 200.0)
            .collect();
        if sd > 0.0 {
            let mut prior = SeriesData::new(
                format!("prior N(0, {})", level.prior()),
                SeriesRole::Reference,
                Geom::Line,
            );
            prior.x = Positions::finite(grid.clone());
            prior.y = Positions::finite(
                grid.iter()
                    .map(|x| stat::standard_normal_density(x / sd) / sd),
            );
            let id = figure.push_series(prior);
            tag(&mut figure, &id, &s.name);
        }
        if let Some(fit) = &s.shash {
            // The fit is in the estimates' own units; standardizing divides x by the SD and
            // multiplies the density by it.
            let unit = if views.standardized {
                s.population_sd
            } else {
                1.0
            };
            let mut curve =
                SeriesData::new("SHASH fit (diagnostic)", SeriesRole::Predicted, Geom::Line);
            curve.x = Positions::finite(grid.clone());
            curve.y = Positions::finite(grid.iter().map(|x| unit * fit.density(x * unit)));
            let id = figure.push_series(curve);
            tag(&mut figure, &id, &s.name);
        }
    }
    finish(&mut figure, &samples, views, notes)?;
    Ok(figure)
}

/// Each effect's omega-standardized estimates against standard-normal quantiles (R's `ppoints`),
/// with the identity line, which the estimates of an unshrunk, correctly specified effect follow;
/// shrinkage flattens them below it.
pub fn qq_figure(samples: &[EffectSample], views: &EffectViews) -> Result<Figure, String> {
    let views = EffectViews {
        standardized: true,
        ..*views
    };
    let (samples, notes) = kept(samples, &views);
    if samples.is_empty() {
        return Err("no effect has an estimate to draw".into());
    }
    let mut figure = Figure::new(
        format!("QQ of the standardized {} estimates", views.level.symbol()),
        Scale::continuous("standard normal quantile"),
        value_scale(&views),
    );
    builder::stamp(&mut figure, "random_effect_qq");
    for (i, s) in samples.iter().enumerate() {
        let (mut table, stat) =
            stat::normal_qq(&scaled(s, true)).map_err(|e| format!("{}: {e}", s.name))?;
        table.id = format!("qq{i}");
        let rows = table.rows();
        table = table.with(Column::text(
            "effect",
            ColumnRole::Value,
            vec![Some(s.name.clone()); rows],
        ));
        let mut layer = distribution::layer(
            &format!("l{i}"),
            "standardized estimate",
            SeriesRole::Observed,
            Geom::Point,
            &table.id,
            Mapping::xy("theoretical", "sample"),
        );
        layer.stat = stat;
        layer.in_legend = i == 0;
        figure.tables.push(table);
        figure.layers.push(layer);
    }
    figure.push_reference(
        "identity",
        ReferenceLine::Line {
            intercept: 0.0,
            slope: 1.0,
        },
    );
    finish(&mut figure, &samples, &views, notes)?;
    Ok(figure)
}

/// A subject's declared baseline value of a covariate.
#[derive(Debug, Clone, PartialEq)]
pub enum CovariateValue {
    Number(f64),
    Level(String),
}

/// A declared time-invariant covariate's value for each subject that has one.
#[derive(Debug, Clone, PartialEq)]
pub struct Covariate {
    pub id: String,
    /// A numeric covariate's declared unit.
    pub unit: Option<String>,
    /// A categorical covariate's declared levels, in their declared order.
    pub levels: Option<Vec<String>>,
    pub values: BTreeMap<String, CovariateValue>,
}

/// The declared covariate `id` of an event document, each subject's value as the event
/// document records it (`mantra_engine::covariates`, the reading VPC strata use). A covariate
/// the document does not declare is refused by name; a measured covariate is a trajectory, not
/// a baseline value, and is refused too.
pub fn baseline_covariate(
    document: &mantra_data::CanonicalEventDocument,
    id: &str,
) -> Result<Covariate, String> {
    use mantra_data::declared_values::DeclaredValueType;
    let Some(declaration) = document.covariates.iter().find(|c| c.id == id) else {
        let declared: Vec<&str> = document.covariates.iter().map(|c| c.id.as_str()).collect();
        return Err(if document.measured_covariates.iter().any(|c| c.id == id) {
            format!("`{id}` is a covariate measured with error: it has no baseline value to plot against")
        } else {
            format!(
                "the events declare no covariate `{id}` (declared: {})",
                if declared.is_empty() {
                    "none".to_string()
                } else {
                    declared.join(", ")
                }
            )
        });
    };
    let population = mantra_data::compile_event_document(document).map_err(|e| e.to_string())?;
    let mut values = BTreeMap::new();
    for subject in &population.subjects {
        let numeric = mantra_engine::covariates::resolve_subject_covariates(subject);
        let categorical =
            mantra_engine::covariates::resolve_subject_categorical_covariates(subject);
        if let Some((_, v)) = numeric.iter().find(|(k, _)| k.0 == id) {
            values.insert(subject.subject.0.clone(), CovariateValue::Number(*v));
        } else if let Some((_, v)) = categorical.iter().find(|(k, _)| k.0 == id) {
            values.insert(
                subject.subject.0.clone(),
                CovariateValue::Level(v.to_string()),
            );
        }
    }
    let (unit, levels) = match &declaration.value {
        DeclaredValueType::Numeric { unit, .. } => (Some(unit.clone()), None),
        DeclaredValueType::Categorical { levels } => (None, Some(levels.clone())),
        DeclaredValueType::Marker => {
            return Err(format!(
                "`{id}` is a marker covariate: it has no value to plot against"
            ))
        }
    };
    Ok(Covariate {
        id: id.to_string(),
        unit,
        levels,
        values,
    })
}

/// Each effect's estimates against a declared baseline covariate: a numeric covariate as points
/// with the zero line; a categorical one as a box per level with the estimates over it (in
/// panels; overlaid, each effect's estimates dodged beside the others' in its own colour). A
/// subject with no value of the covariate is counted, never given one.
pub fn covariate_figure(
    samples: &[EffectSample],
    views: &EffectViews,
    declared: &Covariate,
) -> Result<Figure, String> {
    let (covariate, unit, values) = (
        declared.id.as_str(),
        declared.unit.clone(),
        &declared.values,
    );
    let (samples, mut notes) = kept(samples, views);
    if samples.is_empty() {
        return Err("no effect has an estimate to draw".into());
    }
    let numeric = values
        .values()
        .any(|v| matches!(v, CovariateValue::Number(_)));
    let categorical = values
        .values()
        .any(|v| matches!(v, CovariateValue::Level(_)));
    if numeric && categorical {
        return Err(format!(
            "`{covariate}` is numeric for some subjects and a level for others"
        ));
    }
    if values.is_empty() {
        return Err(format!(
            "no subject has a declared baseline value of `{covariate}`: a covariate view reads a \
             declared covariate, never an inferred one"
        ));
    }
    let level = views.level;
    let mut missing = 0usize;
    let mut figure;
    if numeric {
        figure = Figure::new(
            format!("{} estimates against {covariate}", level.symbol()),
            Scale::continuous(covariate).with_unit(unit),
            value_scale(views),
        );
        builder::stamp(&mut figure, "random_effect_covariate");
        for s in &samples {
            let v = scaled(s, views.standardized);
            let mut points = SeriesData::new("estimate", SeriesRole::Observed, Geom::Point);
            for (i, value) in v.iter().enumerate() {
                let subject = s.identity[i].subject.clone().unwrap_or_default();
                match values.get(&subject) {
                    Some(CovariateValue::Number(x)) => {
                        points.push_record(*x, *value, s.labels[i].clone(), s.identity[i].clone())
                    }
                    _ => missing += 1,
                }
            }
            let id = figure.push_series(points);
            tag(&mut figure, &id, &s.name);
        }
        figure.push_reference("zero", ReferenceLine::Horizontal { y: 0.0 });
    } else {
        // The declared levels in their order, each one some subject has.
        let present: Vec<&String> = values
            .values()
            .filter_map(|v| match v {
                CovariateValue::Level(l) => Some(l),
                CovariateValue::Number(_) => None,
            })
            .collect();
        let mut levels: Vec<String> = match &declared.levels {
            Some(declared) => declared
                .iter()
                .filter(|l| present.contains(l))
                .cloned()
                .collect(),
            None => present.iter().map(|l| l.to_string()).collect(),
        };
        if declared.levels.is_none() {
            levels.sort();
            levels.dedup();
        }
        figure = Figure::new(
            format!("{} estimates by {covariate}", level.symbol()),
            Scale::Discrete {
                label: covariate.to_string(),
                levels: levels.clone(),
            },
            value_scale(views),
        );
        builder::stamp(&mut figure, "random_effect_covariate");
        let overlaid = views.layout == GroupLayout::Overlay && samples.len() > 1;
        let width = 0.6 / samples.len() as f64;
        for (k, s) in samples.iter().enumerate() {
            let v = scaled(s, views.standardized);
            let mut by_level: Vec<Vec<f64>> = vec![Vec::new(); levels.len()];
            let (mut x, mut y, mut ids, mut labels) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for (i, value) in v.iter().enumerate() {
                let subject = s.identity[i].subject.clone().unwrap_or_default();
                let Some(CovariateValue::Level(l)) = values.get(&subject) else {
                    missing += 1;
                    continue;
                };
                let at = levels.iter().position(|x| x == l).unwrap_or(0);
                by_level[at].push(*value);
                x.push(l.clone());
                y.push(*value);
                ids.push(s.identity[i].clone());
                labels.push(s.labels[i].clone());
            }
            if !overlaid {
                let groups: Vec<Group> = levels
                    .iter()
                    .zip(&by_level)
                    .filter(|(_, v)| !v.is_empty())
                    .map(|(l, v)| Group::new(l.clone(), v.clone()))
                    .collect();
                let mut boxes = distribution::boxes(
                    "",
                    Scale::continuous(""),
                    &groups,
                    &stat::BoxRequest::default(),
                )
                .map_err(|e| format!("{}: {e}", s.name))?;
                // The box's category column takes the figure's levels, so every effect's boxes
                // sit at their own level of one x scale.
                for table in &mut boxes.tables {
                    if let Some(c) = table.columns.iter_mut().find(|c| c.name == "group") {
                        let codes = (0..c.values.len())
                            .map(|r| {
                                c.values
                                    .text_at(r)
                                    .and_then(|t| levels.iter().position(|l| l == t))
                                    .map(|i| i as u32)
                            })
                            .collect();
                        *c = Column::category("group", levels.clone(), codes);
                    }
                }
                for layer in boxes
                    .layers
                    .iter()
                    .map(|l| l.id.clone())
                    .collect::<Vec<_>>()
                {
                    if let Some(id) = figure.adopt_layer(&boxes, &layer) {
                        tag(&mut figure, &id, &s.name);
                    }
                }
            }
            // The estimates themselves, jittered within their level (seeded: positions only),
            // dodged beside the other effects' when overlaid.
            let mut offsets = stat::jitter(x.len(), width * 0.4, 87 + k as u64);
            if overlaid {
                let shift = (k as f64 - (samples.len() as f64 - 1.0) / 2.0) * width;
                offsets.iter_mut().for_each(|o| *o += shift);
            }
            let mut points = SeriesData::new("estimate", SeriesRole::Observed, Geom::Point);
            points.x = Positions::Levels(x);
            points.y = Positions::finite(y);
            points.labels = labels;
            points.identity = ids;
            let id = figure.push_series(points);
            if let Some(table_id) = figure.layer(&id).and_then(|l| l.table.clone()) {
                if let Some(table) = figure.tables.iter_mut().find(|t| t.id == table_id) {
                    table.columns.push(Column::finite("offset", offsets));
                }
            }
            if let Some(layer) = figure.layers.iter_mut().find(|l| l.id == id) {
                layer.mapping.x_offset = Some("offset".into());
                layer.opacity = Some(0.6);
            }
            tag(&mut figure, &id, &s.name);
        }
        if overlaid {
            notes.push("overlaid: each effect's boxes are drawn in panels".into());
        }
        figure.push_reference("zero", ReferenceLine::Horizontal { y: 0.0 });
    }
    if missing > 0 {
        notes.push(format!(
            "{missing} estimates of subjects with no declared baseline `{covariate}` are not drawn"
        ));
    }
    finish(&mut figure, &samples, views, notes)?;
    Ok(figure)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(path: &str) -> PopulationDiagnostics {
        let bytes = std::fs::read(format!("{}/../../{path}", env!("CARGO_MANIFEST_DIR"))).unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    /// 150 subjects whose first effect was simulated skewed, with the SHASH diagnostic's fit.
    fn skewed() -> PopulationDiagnostics {
        let mut report = read(
            "validation/random_effect_transforms/reports/shash_skew_only.identity.diagnostics.json",
        );
        for (k, s) in report.eta_shrinkage.iter_mut().enumerate() {
            let etas: Vec<f64> = report.subjects.iter().map(|x| x.eta[k]).collect();
            let fit =
                mantra_engine::variability::evaluate_shash_diagnostics(&s.name, &etas).unwrap();
            s.shash_location = fit.shash_location;
            s.shash_scale = fit.shash_scale;
            s.shash_epsilon = Some(fit.shash_epsilon);
            s.shash_delta = Some(fit.shash_delta);
        }
        report
    }

    fn views(layout: GroupLayout) -> EffectViews {
        EffectViews {
            level: Level::Subject,
            layout,
            max_panels: 12,
            standardized: false,
        }
    }

    fn column(figure: &Figure, layer: &crate::Layer, name: &str) -> Vec<f64> {
        let table = figure.table(layer.table.as_deref().unwrap()).unwrap();
        let c = table.column(name).unwrap();
        (0..c.values.len())
            .filter_map(|r| c.values.number_at(r))
            .collect()
    }

    #[test]
    fn the_prior_and_the_fitted_shash_are_densities_of_the_reported_parameters() {
        let fit = ShashFit {
            location: 0.3,
            scale: 0.7,
            epsilon: 0.0,
            delta: 1.0,
        };
        // Epsilon 0 and delta 1 is the normal of that location and scale.
        for x in [-1.0, 0.3, 2.0] {
            let z = (x - 0.3) / 0.7;
            let normal =
                mantra_types::math::exp(-0.5 * z * z) / (0.7 * (2.0 * std::f64::consts::PI).sqrt());
            assert!((fit.density(x) - normal).abs() < 1e-14, "{x}");
        }
        let skew = ShashFit {
            epsilon: 0.6,
            delta: 0.8,
            ..fit
        };
        let h = 1e-3;
        let mass: f64 = (-20_000..20_000)
            .map(|i| skew.density(i as f64 * h) * h)
            .sum();
        assert!((mass - 1.0).abs() < 1e-6, "{mass}");

        let report = skewed();
        let samples = eta_samples(&report).unwrap();
        // The skewed effect is the one the score test rejects.
        assert!(samples[0].shash.is_some());
        let figure = distribution_figure(&samples, &views(GroupLayout::Panels)).unwrap();
        assert!(
            figure.problems(&[]).is_empty(),
            "{:?}",
            figure.problems(&[])
        );
        assert_eq!(figure.panels().len(), samples.len());
        for s in &samples {
            let on = |name: &str| {
                figure
                    .layers
                    .iter()
                    .find(|l| {
                        l.name.starts_with(name)
                            && figure
                                .table(l.table.as_deref().unwrap())
                                .and_then(|t| t.column("effect"))
                                .and_then(|c| c.values.text_at(0).map(|v| v == s.name))
                                .unwrap_or(false)
                    })
                    .unwrap()
            };
            // The prior's peak is 1 / (omega sqrt(2 pi)): the report's own SD, not the estimates'.
            let peak = column(&figure, on("prior"), "y")
                .into_iter()
                .fold(0.0, f64::max);
            let expected = 1.0 / (s.population_sd * (2.0 * std::f64::consts::PI).sqrt());
            assert!(
                (peak - expected).abs() < 1e-3 * expected,
                "{}: {peak} vs {expected}",
                s.name
            );
            // The SHASH density where the score test sent the effect to a SHASH fit.
            if let Some(fit) = &s.shash {
                let shash = on("SHASH");
                let (x, y) = (column(&figure, shash, "x"), column(&figure, shash, "y"));
                assert!(x
                    .iter()
                    .zip(&y)
                    .all(|(x, y)| (fit.density(*x) - y).abs() < 1e-15));
            }
            // Its shrinkage and its test are on its panel.
            let note = figure
                .panel_notes
                .iter()
                .find(|n| n.panel.level_of("effect") == Some(&s.name))
                .unwrap();
            assert!(
                note.text.contains(&format!("n = {}", s.values.len())),
                "{}",
                note.text
            );
            assert!(
                note.text.contains(&format!(
                    "SD shrinkage {:.0}%",
                    s.shrinkage_percent.unwrap()
                )),
                "{}",
                note.text
            );
            assert!(note.text.contains("SHASH score p = "), "{}", note.text);
        }
        // Overlaid, one panel; the facts are named notes.
        let overlay = distribution_figure(&samples, &views(GroupLayout::Overlay)).unwrap();
        assert!(overlay.facet.is_none() && overlay.fill.is_some());
        assert!(overlay
            .notes
            .iter()
            .any(|n| n.starts_with(&format!("{}: n = ", samples[0].name))));
        assert!(
            overlay.problems(&[]).is_empty(),
            "{:?}",
            overlay.problems(&[])
        );
    }

    #[test]
    fn the_qq_reads_each_estimate_over_its_own_prior_sd_and_a_panel_cap_counts_the_rest() {
        let report = skewed();
        let samples = eta_samples(&report).unwrap();
        let capped = EffectViews {
            max_panels: 2,
            ..views(GroupLayout::Panels)
        };
        let figure = qq_figure(&samples, &capped).unwrap();
        assert_eq!(figure.panels().len(), 2);
        assert!(figure
            .notes
            .iter()
            .any(|n| n.contains("1 more effects not drawn") && n.contains(&samples[2].name)));
        for (i, s) in samples.iter().take(2).enumerate() {
            let layer = figure.layer(&format!("l{i}")).unwrap();
            let mut expected: Vec<f64> = s.values.iter().map(|v| v / s.population_sd).collect();
            expected.sort_by(f64::total_cmp);
            assert_eq!(column(&figure, layer, "sample"), expected);
        }
        assert!(
            figure.problems(&[]).is_empty(),
            "{:?}",
            figure.problems(&[])
        );
    }

    #[test]
    fn a_covariate_is_matched_to_each_subject_by_name_and_a_subject_without_one_is_counted() {
        let report = skewed();
        let samples = eta_samples(&report).unwrap();
        // Values keyed by subject, every subject but the first; the value is the subject's index.
        let index: BTreeMap<String, usize> = report
            .subjects
            .iter()
            .enumerate()
            .map(|(i, s)| (s.subject.0.clone(), i))
            .collect();
        let values: BTreeMap<String, CovariateValue> = index
            .iter()
            .filter(|(_, i)| **i > 0)
            .map(|(s, i)| (s.clone(), CovariateValue::Number(*i as f64)))
            .collect();
        let weight = Covariate {
            id: "WT".into(),
            unit: Some("kg".into()),
            levels: None,
            values,
        };
        let figure = covariate_figure(&samples, &views(GroupLayout::Panels), &weight).unwrap();
        assert!(
            figure.problems(&[]).is_empty(),
            "{:?}",
            figure.problems(&[])
        );
        let layer = figure
            .layers
            .iter()
            .find(|l| l.role == SeriesRole::Observed)
            .unwrap();
        let (x, y) = (column(&figure, layer, "x"), column(&figure, layer, "y"));
        for (x, y) in x.iter().zip(&y) {
            assert_eq!(report.subjects[*x as usize].eta[0], *y);
        }
        assert!(figure
            .notes
            .iter()
            .any(|n| n.starts_with(&format!("{} estimates", samples.len()))));
        // A categorical covariate: a box per level in each effect's panel.
        let levels: BTreeMap<String, CovariateValue> = index
            .iter()
            .map(|(s, i)| {
                (
                    s.clone(),
                    CovariateValue::Level(if i % 2 == 0 { "even" } else { "odd" }.into()),
                )
            })
            .collect();
        let arm = Covariate {
            id: "ARM".into(),
            unit: None,
            levels: Some(vec!["odd".into(), "even".into(), "absent".into()]),
            values: levels,
        };
        let boxes = covariate_figure(&samples, &views(GroupLayout::Panels), &arm).unwrap();
        // The declared order, with a level no subject has left out.
        assert!(matches!(&boxes.x, Scale::Discrete { levels, .. } if levels == &["odd", "even"]));
        assert!(boxes.problems(&[]).is_empty(), "{:?}", boxes.problems(&[]));
        assert!(boxes.layers.iter().any(|l| l.geom == Geom::Polygon));
        let overlaid = covariate_figure(&samples, &views(GroupLayout::Overlay), &arm).unwrap();
        assert!(
            overlaid.problems(&[]).is_empty(),
            "{:?}",
            overlaid.problems(&[])
        );
        assert!(!overlaid.layers.iter().any(|l| l.geom == Geom::Polygon));
    }

    #[test]
    fn kappas_are_pooled_per_effect_from_estimated_coordinates_only() {
        // The smoke report keeps the rollups only (one kappa, KAPPA_CL); four occasion groups are
        // added, one pinned at its prior mean and one marginalized.
        let mut value: serde_json::Value = serde_json::from_slice(
            &std::fs::read(format!(
                "{}/../../validation/iov/reports/kappa_shrinkage_diagnostics_smoke.json",
                env!("CARGO_MANIFEST_DIR")
            ))
            .unwrap(),
        )
        .unwrap();
        let group = |subject: &str, label: &str, kappa: f64, provenance: serde_json::Value| {
            serde_json::json!({
                "subject": subject, "group": 0, "index": 0, "label": label,
                "informativeness": "directly_observed", "kappa": [kappa],
                "kappa_posterior_variance": [0.01], "provenance": [provenance],
                "information_distance": null
            })
        };
        let estimated = || serde_json::json!({"kind": "estimated"});
        value["kappa_shrinkage"]["subjects"] = serde_json::json!([
            group("1", "a", 0.1, estimated()),
            group("1", "b", -0.3, estimated()),
            group(
                "2",
                "a",
                0.0,
                serde_json::json!({"kind": "pinned", "conditional_prior_variance": 0.04})
            ),
            group("3", "a", 0.0, serde_json::json!({"kind": "marginalized"})),
        ]);
        let report: PopulationDiagnostics = serde_json::from_value(value).unwrap();
        // The subjects' own effects stand beside the kappas (issue #512), one value a subject.
        let own = eta_samples(&report).unwrap();
        assert_eq!(own.len(), report.eta_shrinkage.len());
        assert!(own.iter().all(|s| s.values.len() == report.subjects.len()));
        let mut classes = report.clone();
        classes.eta_shrinkage.clear();
        assert!(eta_samples(&classes)
            .unwrap_err()
            .contains("occasion level"));
        let samples = kappa_samples(&report).unwrap();
        let occasions = report.kappa_shrinkage.as_ref().unwrap();
        for (l, s) in samples.iter().enumerate() {
            let estimated = occasions
                .subjects
                .iter()
                .filter(|g| matches!(g.provenance[l], KappaCoordinateProvenance::Estimated))
                .count();
            assert_eq!(s.values.len(), estimated, "{}", s.name);
            let left: usize = s.left_out.iter().map(|(_, n)| n).sum();
            assert_eq!(estimated + left, occasions.subjects.len());
        }
        assert_eq!(samples.len(), 1);
        assert_eq!(samples[0].values, [0.1, -0.3]);
        assert_eq!(samples[0].labels, ["1 occasion a", "1 occasion b"]);
        assert_eq!(samples[0].population_sd, 0.2);
        // The pooled rollup's shrinkage is the one stated.
        assert!((samples[0].shrinkage_percent.unwrap() - 47.337_487_718_208_16).abs() < 1e-9);
        let figure = qq_figure(
            &samples,
            &EffectViews {
                level: Level::Occasion,
                ..views(GroupLayout::Panels)
            },
        )
        .unwrap();
        assert!(
            figure.problems(&[]).is_empty(),
            "{:?}",
            figure.problems(&[])
        );
        assert!(figure.title.contains("kappa"));
        let oral = read("validation/diagnostics/reports/oral_diagnostics.json");
        assert!(kappa_samples(&oral)
            .unwrap_err()
            .contains("no occasion-level"));
    }
}
