//! The rows of the sections beside the model: requests, recipes and `Build`.
//!
//! These are read by the same reader as the grammar's sections ([`crate::forms`]), but what they
//! mean is no part of a package, so their fragments are this crate's own and `assemble`'s
//! `accessories` turns them into the document or the operation each is for.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use crate::forms::Form;
use crate::spellings::{occasion_rule, processed_rows, rows, Lines};
use crate::vocabulary::{Accessory, Heading};

/// What is held at its declared value.
const HELD: Lines = &[
    ("Parameter = {ids:names}", r#"{"parameters": "{ids}"}"#),
    ("Variance = {ids:names}", r#"{"variances": "{ids}"}"#),
    ("Effects = {ids:names}", r#"{"effects": "{ids}"}"#),
    ("Block = {id:name}", r#"{"block": "{id}"}"#),
    ("Covariance = {ids:names}", r#"{"covariance": "{ids}"}"#),
    ("Correlation = {ids:names}", r#"{"correlation": "{ids}"}"#),
];

/// The factors of a population prior. A field's name is its row's key, with `_` for a space.
const PRIOR: Lines = &[
    ("Parameter = {id:name}", r#"{"parameter": "{id}"}"#),
    ("Parameters = {ids:names}", r#"{"parameters": "{ids}"}"#),
    ("Effects = {ids:names}", r#"{"effects": "{ids}"}"#),
    ("Block = {id:name}", r#"{"block": "{id}"}"#),
    ("Measure = natural", r#"{"measure": "natural"}"#),
    ("Measure = chart", r#"{"measure": "chart"}"#),
    ("Chart = {c:name}", r#"{"chart": "{c}"}"#),
    ("Charts = {c:names}", r#"{"charts": "{c}"}"#),
    ("Distribution = normal", r#"{"distribution": "normal"}"#),
    (
        "Distribution = lognormal",
        r#"{"distribution": "lognormal"}"#,
    ),
    (
        "Distribution = student t",
        r#"{"distribution": "student_t"}"#,
    ),
    ("Distribution = beta", r#"{"distribution": "beta"}"#),
    (
        "Distribution = inverse gamma",
        r#"{"distribution": "inverse_gamma"}"#,
    ),
    (
        "Distribution = multivariate normal",
        r#"{"distribution": "multivariate_normal"}"#,
    ),
    (
        "Distribution = inverse Wishart",
        r#"{"distribution": "inverse_wishart"}"#,
    ),
    ("Distribution = flat", r#"{"distribution": "flat"}"#),
    (
        "Distribution = Dirichlet",
        r#"{"distribution": "dirichlet"}"#,
    ),
    (
        "Distribution = ordered normal",
        r#"{"distribution": "ordered_normal"}"#,
    ),
    (
        "Distribution = latent loadings",
        r#"{"distribution": "latent_loadings"}"#,
    ),
    (
        "Distribution = network roughness",
        r#"{"distribution": "network_roughness"}"#,
    ),
    (
        "Distribution = regularized horseshoe",
        r#"{"distribution": "regularized_horseshoe"}"#,
    ),
    (
        "Distribution = Bayesian group LASSO",
        r#"{"distribution": "bayesian_group_lasso"}"#,
    ),
    ("Concentration = {c:amounts}", r#"{"concentration": "{c}"}"#),
    ("Network = {id:name}", r#"{"network": "{id}"}"#),
    ("Output = {id:name}", r#"{"output": "{id}"}"#),
    (
        "Line = {input:name} from {from:number} to {to:number}, {n:integer} points, at {at:amounts}",
        r#"{"lines": [{"input": "{input}", "from": "{from}", "to": "{to}", "points": "{n}", "at": "{at}"}]}"#,
    ),
    (
        "Line = {input:name} from {from:number} to {to:number}, {n:integer} points",
        r#"{"lines": [{"input": "{input}", "from": "{from}", "to": "{to}", "points": "{n}"}]}"#,
    ),
    ("Tau = {x:number}", r#"{"tau": "{x}"}"#),
    ("Weight SD = {x:number}", r#"{"weight_sd": "{x}"}"#),
    (
        "Group {id:name} weight = {w:number}",
        r#"{"groups": [{"id*": "{id}", "weight": "{w}"}]}"#,
    ),
    (
        "Group {id:name} = {ids:names}",
        r#"{"groups": [{"id*": "{id}", "parameters": "{ids}"}]}"#,
    ),
    ("Units = {u:amounts}", r#"{"units": "{u}"}"#),
    (
        "Global = {law:phrase/ScaleDistribution}",
        r#"{"global": "{law}"}"#,
    ),
    (
        "Local = {law:phrase/ScaleDistribution}",
        r#"{"local": "{law}"}"#,
    ),
    (
        "Slab = Student t, degrees of freedom {n:number}, scale {s:number}",
        r#"{"slab": {"kind": "student_t", "df": "{n}", "scale": "{s}"}}"#,
    ),
    (
        "Slab = fixed {s:number}",
        r#"{"slab": {"kind": "fixed", "scale": "{s}"}}"#,
    ),
    (
        "Rate squared = gamma, shape {a:number}, rate {r:number}",
        r#"{"rate": {"kind": "gamma", "shape": "{a}", "rate": "{r}"}}"#,
    ),
    (
        "Rate = fixed {x:number}",
        r#"{"rate": {"kind": "fixed", "lambda": "{x}"}}"#,
    ),
    (
        "Rate = {law:phrase/ScaleDistribution}",
        r#"{"rate": {"kind": "prior", "distribution": "{law}"}}"#,
    ),
    ("Mean = {x:numbers}", r#"{"mean": "{x}"}"#),
    ("SD = {x:number}", r#"{"sd": "{x}"}"#),
    ("SD = {x:numbers}", r#"{"sd": "{x}"}"#),
    ("Variance = {x:number}", r#"{"variance": "{x}"}"#),
    ("Precision = {x:number}", r#"{"precision": "{x}"}"#),
    ("Precision = {m:matrix}", r#"{"precision": "{m}"}"#),
    ("Historical SE = {x:number}", r#"{"historical_se": "{x}"}"#),
    ("Lower = {x:number}", r#"{"lower": "{x}"}"#),
    ("Upper = {x:number}", r#"{"upper": "{x}"}"#),
    ("Probability = {x:number}", r#"{"probability": "{x}"}"#),
    ("Mu = {x:number}", r#"{"mu": "{x}"}"#),
    ("Sigma = {x:number}", r#"{"sigma": "{x}"}"#),
    ("Median = {x:number}", r#"{"median": "{x}"}"#),
    ("GSD = {x:number}", r#"{"gsd": "{x}"}"#),
    (
        "Degrees of freedom = {x:number}",
        r#"{"degrees_of_freedom": "{x}"}"#,
    ),
    ("Location = {x:number}", r#"{"location": "{x}"}"#),
    ("Scale = {x:number}", r#"{"scale": "{x}"}"#),
    ("Alpha = {x:number}", r#"{"alpha": "{x}"}"#),
    ("Beta = {x:number}", r#"{"beta": "{x}"}"#),
    ("Covariance = {m:matrix}", r#"{"covariance": "{m}"}"#),
    (
        "Precision multiplier = {x:number}",
        r#"{"precision_multiplier": "{x}"}"#,
    ),
    ("Mode = {m:matrix}", r#"{"mode": "{m}"}"#),
    ("Omega prior = {m:matrix}", r#"{"omega_prior": "{m}"}"#),
    (
        "Support = truncate to parameter domain",
        r#"{"support": "truncate_to_parameter_domain"}"#,
    ),
    // Of the whole prior, which `mantra prior from-fit` and `mantra prior policy` write.
    ("Description = {t:text}", r#"{"description": "{t}"}"#),
    ("Provenance = {v:json}", r#"{"provenance": "{v}"}"#),
    ("Policy = {v:json}", r#"{"policy": "{v}"}"#),
];

/// The files a fit and a recipe read, by their paths from the document.
const DATA: Lines = &[("Events = {path:text}", r#"{"events": "{path}"}"#)];

const LUMPED: Lines = &[
    (
        "Parameter = {id:name}",
        r#"{"individual_parameter": "{id}"}"#,
    ),
    ("Block = {id:name}", r#"{"block": "{id}"}"#),
    ("Variance = {x:number}", r#"{"variance": "{x}"}"#),
    ("Max occasions = {n:integer}", r#"{"max_groups": "{n}"}"#),
    ("Occasion effects = {ids:names}", r#"{"names": "{ids}"}"#),
];

const NETWORK: Lines = &[
    (
        "Input {id:name} = center {center:number}, scale {scale:number} {unit:unit}",
        r#"{"inputs": [{"id*": "{id}", "center": "{center}", "scale": "{scale}", "unit": "{unit}"}]}"#,
    ),
    (
        "Hidden = dense {width:integer} {activation:word/Activation}",
        r#"{"hidden": [{"width": "{width}", "activation": "{activation}"}]}"#,
    ),
    (
        "Output {id:name} = {transform:word/OutputTransform}, offset {offset:number}, scale {scale:number} {unit:unit}",
        r#"{"outputs": [{"id*": "{id}", "transform": "{transform}", "offset": "{offset}", "scale": "{scale}", "unit": "{unit}"}]}"#,
    ),
    (
        "Output {id:name} = {transform:word/OutputTransform}, scale {scale:number} {unit:unit}",
        r#"{"outputs": [{"id*": "{id}", "transform": "{transform}", "scale": "{scale}", "unit": "{unit}"}]}"#,
    ),
    ("Bias = yes", r#"{"bias": true}"#),
    ("Bias = no", r#"{"bias": false}"#),
    (
        "Initialize = {method:word/InitializationMethod}, seed {seed:integer}, output gain {gain:number}",
        r#"{"method": "{method}", "seed": "{seed}", "output_gain": "{gain}"}"#,
    ),
    (
        "Initialize = {method:word/InitializationMethod}, seed {seed:integer}",
        r#"{"method": "{method}", "seed": "{seed}"}"#,
    ),
    (
        "Replace {id:name} = {e:expression}",
        r#"{"replace": [{"individual*": "{id}", "expression": "{e}"}]}"#,
    ),
];

const EXPAND: Lines = &[
    ("Source = {path:text}", r#"{"source": "{path}"}"#),
    ("Base = {id:model}", r#"{"base": "{id}"}"#),
    (
        "Call {module:name} as {id:name} | Changes = {ids:names}",
        r#"{"calls": [{"namespace*": "{id}", "changes": "{ids}"}]}"#,
    ),
    (
        "Call {module:name} as {id:name} | {argument:name} = {v:argument}",
        r#"{"calls": [{"namespace*": "{id}", "arguments": {"{argument}": "{v}"}}]}"#,
    ),
];

/// The rows of a FREM construction after those of its continuous covariates ([`covariates`]).
const FREM: Lines = &[
    ("Targets = {ids:names}", r#"{"targets": "{ids}"}"#),
    ("Hold means = yes", r#"{"hold_means": true}"#),
    ("Hold means = no", r#"{"hold_means": false}"#),
    (
        "Hold response covariance = yes",
        r#"{"hold_response_covariance": true}"#,
    ),
    (
        "Hold response covariance = no",
        r#"{"hold_response_covariance": false}"#,
    ),
    (
        "Categorical {c:name} = general location, reference {r:name}",
        r#"{"categorical": [{"covariate*": "{c}", "reference": "{r}", "model": "general_location"}]}"#,
    ),
    (
        "Categorical {c:name} = threshold, reference {r:name}",
        r#"{"categorical": [{"covariate*": "{c}", "reference": "{r}", "model": "threshold"}]}"#,
    ),
    (
        "Categorical {c:name} shifts = {ids:names}",
        r#"{"categorical": [{"covariate*": "{c}", "shifts": "{ids}"}]}"#,
    ),
    (
        "Interaction = {ids:names}",
        r#"{"interactions": [{"covariates": "{ids}"}]}"#,
    ),
    (
        "Minimum cell subjects = {n:integer}",
        r#"{"minimum_cell_subjects": "{n}"}"#,
    ),
    ("Events = {path:text}", r#"{"events": "{path}"}"#),
];

/// `Covariate WT = log, reference 70 [kg], effect NAME, mean NAME`, the unit and the names each
/// given or not.
fn covariates() -> Vec<Form> {
    let mut out = Vec::new();
    for transform in ["log", "identity"] {
        for (names, given) in [
            (
                ", effect {effect:name}, mean {mean:name}",
                r#", "effect": "{effect}", "mean": "{mean}""#,
            ),
            ("", ""),
        ] {
            for (unit, of) in [(" {unit:unit}", r#", "unit": "{unit}""#), ("", "")] {
                out.push(Form::row(
                    &format!("Covariate {{c:name}} = {transform}, reference {{r:number}}{unit}{names}"),
                    &format!(
                        r#"{{"covariates": [{{"covariate*": "{{c}}", "transform": {{"kind": "{transform}", "reference": "{{r}}"}}{of}{given}}}]}}"#
                    ),
                ));
            }
        }
    }
    out
}

/// Which models a composition puts together, and how.
const COMPOSITION: Lines = &[
    ("Version = v1alpha1", r#"{"version": "v1alpha1"}"#),
    ("Version = v1alpha2", r#"{"version": "v1alpha2"}"#),
    (
        "Model {child:name} = {path:text}",
        r#"{"children": [{"namespace": "{child}", "source": "{path}"}]}"#,
    ),
    (
        "Hash {child:name} = {hash:text}",
        r#"{"hashes": [{"namespace": "{child}", "semantic_hash": "{hash}"}]}"#,
    ),
    (
        "Dose into {child:name}",
        r#"{"dosing": {"child": "{child}"}}"#,
    ),
    (
        "Shared parameter {id:name} = {members:members} at {value:number}",
        r#"{"shared_parameters": [{"id": "{id}", "members": "{members}", "value": "{value}"}]}"#,
    ),
    (
        "Joint variability = {children:names}",
        r#"{"joint_blocks": [{"children": "{children}"}]}"#,
    ),
    (
        "Connect {from:port} -> {to:port} times {scale:number} {unit:unit}",
        r#"{"links": [{"from": "{from}", "to": "{to}", "scale": {"value": "{scale}", "unit": "{unit}"}}]}"#,
    ),
    (
        "Connect {from:port} -> {to:port} converting {a:unit} to {b:unit}",
        r#"{"links": [{"from": "{from}", "to": "{to}", "conversion": {"from": "{a}", "to": "{b}"}}]}"#,
    ),
    (
        "Connect {from:port} -> {to:port}",
        r#"{"links": [{"from": "{from}", "to": "{to}", "scale": null, "conversion": null}]}"#,
    ),
];

/// A summary of one child's output. Its metrics, windows and regimens are a processed value's.
fn exposure() -> Vec<Form> {
    let mut out = vec![
        Form::row("Source = {from:port}", r#"{"from": "{from}"}"#),
        Form::row("Estimand = {e:word/SourceEstimand}", r#"{"source": "{e}"}"#),
        Form::row(
            "Metric = cumulative integral",
            r#"{"metric": {"kind": "cumulative_integral"}}"#,
        ),
    ];
    out.extend(processed_rows());
    out.extend([
        Form::row("Metric = {m:any/MetricKind}", r#"{"metric": "{m}"}"#),
        Form::row("Window = {w:any/ProcessedWindow}", r#"{"window": "{w}"}"#),
        Form::row(
            "Available = {a:any/Availability}",
            r#"{"availability": "{a}"}"#,
        ),
        Form::row("Unit = {unit:code}", r#"{"unit": "{unit}"}"#),
    ]);
    out
}

/// The rows of a `Build`: which model, one row for each request and recipe, and the figures that
/// accompany its fit.
fn build() -> Vec<Form> {
    let mut out = vec![Form::row("Model = {id:name}", r#"{"model": "{id}"}"#)];
    for a in Accessory::ALL {
        let (words, kind) = (a.words(), a.words().to_lowercase());
        let mut row = |value: &str, says: &str| {
            out.push(Form::row(
                &format!("{words} = {value}"),
                &format!(r#"{{"selected": [{{"kind": "{kind}", {says}}}]}}"#),
            ));
        };
        let name = r#""name": "{id}""#;
        if a == Accessory::HeldParameters {
            row(
                "{id:name} instead of base and generated",
                &format!(r#"{name}, "instead": true, "generated": true"#),
            );
            row(
                "{id:name} and generated",
                &format!(r#"{name}, "generated": true"#),
            );
        }
        // A set of settings lies over the common ones, so nothing is inherited to replace.
        if !a.is_recipe() && a != Accessory::FitSettings {
            row(
                "{id:name} instead of base",
                &format!(r#"{name}, "instead": true"#),
            );
            row("none", r#""name": null"#);
        }
        row("{id:name}", name);
    }
    for (key, by) in [
        ("plot", "builder"),
        ("plot", "file"),
        ("plot", "project"),
        ("plotset", "project"),
    ] {
        out.push(Form::row(
            &format!("After fit {key} {{id:name}} = {by}({{call:call}})"),
            &format!(
                r#"{{"after_fit": [{{"{key}": "{{id}}", "by": "{by}", "call": "{{call}}"}}]}}"#
            ),
        ));
    }
    out
}

static TABLES: LazyLock<BTreeMap<&'static str, Vec<Form>>> = LazyLock::new(|| {
    let mut lumped = rows(LUMPED);
    lumped.extend(occasion_rule());
    let mut frem = covariates();
    frem.extend(rows(FREM));
    BTreeMap::from([
        (Accessory::HeldParameters.words(), rows(HELD)),
        (Accessory::PopulationPrior.words(), rows(PRIOR)),
        (Accessory::Data.words(), rows(DATA)),
        (Accessory::AddLumped.words(), lumped),
        (Accessory::CreateNetwork.words(), rows(NETWORK)),
        (Accessory::ExpandModel.words(), rows(EXPAND)),
        (Accessory::ConstructFrem.words(), frem),
        (Heading::Composition.words(), rows(COMPOSITION)),
        (Heading::Exposure.words(), exposure()),
        ("Build", build()),
    ])
});

/// The rows of the section headed `words`.
pub(crate) fn table(words: &str) -> Option<&'static [Form]> {
    TABLES.get(words).map(Vec::as_slice)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diagnostic::Range;
    use crate::forms::{read_row, sample, Read};
    use crate::rows::Names;

    /// Each row, its holes filled, is read by the row it was made from and no other above it.
    #[test]
    fn every_row_is_read_by_its_own_line() {
        let mut names = Names::default();
        names.parameters.insert("P".into());
        names.individuals.insert("I_i".into());
        let mut checked = 0;
        for (table, forms) in TABLES.iter() {
            for (at, form) in forms.iter().enumerate() {
                let line = sample(form);
                let mut text = String::new();
                let mut part = |of: &Option<String>| {
                    of.as_ref().map(|of| {
                        let start = text.len();
                        text.push_str(of);
                        let range = Range::new(start, text.len());
                        text.push('\n');
                        range
                    })
                };
                let header = part(&line.header);
                let key = part(&Some(line.key)).expect("a key");
                let whole = part(&line.value);
                match read_row(forms, &text, header, key, whole, &names) {
                    Read::Row(read, _) => assert!(
                        std::ptr::eq(read, form),
                        "{table}: line {at}, `{text}`, is read by another line"
                    ),
                    Read::Fault(fault) => panic!("{table}: `{text}`: {}", fault.message),
                    Read::NoKey => panic!("{table}: `{text}` has no key"),
                }
                checked += 1;
            }
        }
        assert!(checked > 80, "only {checked}");
    }
}
