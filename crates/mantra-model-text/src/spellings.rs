//! The table of readable spellings ([`crate::forms`] is how a line reads). A line is what a row
//! says beside the fragment of the package it means; the first line that says a value is how it is
//! written, so a more specific one stands above a more general one.
//!
//! Two declarations are laid out for a table before it is used, and back after it
//! ([`laid_out`], [`packed`]): a block's level, whose rule rows are the same for every kind of
//! occasion, and a mixture, whose weights stand in a list apart from its classes.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use serde_json::{json, Map, Value};

use crate::forms::Form;

/// A typing slip in a width never fills the memory.
const MAX_WIDTH: usize = 4096;

/// Lines of a table: a row's text beside the fragment it means.
pub(crate) type Lines = &'static [(&'static str, &'static str)];

/// When an occasion begins and what its records share (`OccasionRule`).
const RULE: Lines = &[
    (
        "Starts at = every {n:integer} doses",
        r#"{"trigger": {"kind": "dose", "every_nth": "{n}", "tag_change": null, "administration_change": null}}"#,
    ),
    (
        "Starts at = each dose that changes tag {tag:name}",
        r#"{"trigger": {"kind": "dose", "tag_change": "{tag}", "every_nth": null, "administration_change": null}}"#,
    ),
    (
        "Starts at = each dose that changes administration",
        r#"{"trigger": {"kind": "dose", "administration_change": true, "every_nth": null, "tag_change": null}}"#,
    ),
    (
        "Starts at = each dose",
        r#"{"trigger": {"kind": "dose", "every_nth": null, "tag_change": null, "administration_change": null}}"#,
    ),
    (
        "Starts at = each record of {series:name}",
        r#"{"trigger": {"kind": "series_occurrence", "series": "{series}"}}"#,
    ),
    (
        "Starts at = each change of {series:name}",
        r#"{"trigger": {"kind": "series_change", "series": "{series}"}}"#,
    ),
    (
        "Before first = {policy:word/PreBoundaryPolicy}",
        r#"{"before_first_boundary": "{policy}"}"#,
    ),
    (
        "Sharing = independent",
        r#"{"sharing": {"mode": "independent"}}"#,
    ),
    (
        "Sharing = by dose tag {tag:name}",
        r#"{"sharing": {"mode": "pooled_by_key", "key": {"source": "dose_tag", "tag": "{tag}"}}}"#,
    ),
    (
        "Sharing = by value of {series:name}",
        r#"{"sharing": {"mode": "pooled_by_key", "key": {"source": "series_value", "series": "{series}"}}}"#,
    ),
    (
        "Sharing = by administration",
        r#"{"sharing": {"mode": "pooled_by_key", "key": {"source": "administration"}}}"#,
    ),
    (
        "Missing value = {policy:word/OccasionMissingValue}",
        r#"{"missing_value": "{policy}"}"#,
    ),
];

/// A block's level, as [`laid_out`] gives it.
const LEVEL: Lines = &[
    ("Level = subject", r#"{"of": "subject"}"#),
    ("Level = occasion", r#"{"of": "occasion"}"#),
    ("Level = period", r#"{"of": "period"}"#),
    (
        "Level = inferred occasion",
        r#"{"of": "inferred_occasion"}"#,
    ),
    (
        "Level = group {covariate:name} within {parent:name}",
        r#"{"of": "group", "covariate": "{covariate}", "parent": "{parent}"}"#,
    ),
    (
        "Level = group {covariate:name}",
        r#"{"of": "group", "covariate": "{covariate}", "parent": null}"#,
    ),
    (
        "Max breakpoints = {n:integer}",
        r#"{"max_breakpoints": "{n}"}"#,
    ),
    (
        "Count probabilities = fixed at {p:numbers}",
        r#"{"count_law": {"kind": "fixed", "probabilities": "{p}"}}"#,
    ),
    (
        "Count probabilities = estimated from {p:numbers}",
        r#"{"count_law": {"kind": "truncated_categorical", "initial": "{p}"}}"#,
    ),
    (
        "Locations = {law:any/SegmentLocationLaw}",
        r#"{"location_law": "{law}"}"#,
    ),
    (
        "Inadmissible count = {policy:any/InadmissibleCount}",
        r#"{"inadmissible_count": "{policy}"}"#,
    ),
];

/// Effects that share one variance: the first group's, repeated by each group after it.
const BLOCK: Lines = &[(
    "Same as {source:names} = {replicas:groups}",
    r#"{"same": [{"source*": "{source}", "replicas": "{replicas}"}]}"#,
)];

/// The fields of a lumped declaration outside its rule.
const LUMPED: Lines = &[
    ("Parameter = {id:name}", r#"{"parameter": "{id}"}"#),
    (
        "Occasion effects = {etas:names}",
        r#"{"group_etas": "{etas}"}"#,
    ),
    ("Max occasions = {n:integer}", r#"{"max_groups": "{n}"}"#),
];

/// A mixture, as [`laid_out`] gives it: a class beside its weight.
const MIXTURE: Lines = &[
    ("Weights = estimated", r#"{"weights": "fit"}"#),
    ("Weights = fixed", r#"{"weights": "fixed"}"#),
    (
        "Class {id:name} = {weight:number}",
        r#"{"classes": [{"id*": "{id}", "weight": "{weight}"}]}"#,
    ),
    (
        "Class {id:name} covariance of {block:name} = {m:matrix}",
        r#"{"classes": [{"id*": "{id}", "random_effect_covariance_overrides": {"{block}": "{m}"}}]}"#,
    ),
    (
        "Class {id:name} Cholesky factor of {block:name} = {m:matrix}",
        r#"{"classes": [{"id*": "{id}", "random_effect_covariance_cholesky_overrides": {"{block}": "{m}"}}]}"#,
    ),
];

/// A parameter averaged over a cohort by quadrature.
const COHORT: Lines = &[(
    "Parameter = {id:name} with spread {spread:name}, {order:integer} nodes",
    r#"{"parameters": [{"typical_value": "{id}", "spread": "{spread}", "order": "{order}"}]}"#,
)];

/// A distribution with its parameters: `bernoulli(theta = expit(prediction))`.
const LAW: Lines = &[(
    "{family:function/DistributionFamily}({parameters:bindings})",
    r#"{"kind": "distribution", "family": "{family}", "parameters": "{parameters}"}"#,
)];

/// A hidden state's law.
const EMISSION: Lines = &[
    (
        "{family:function/DistributionFamily}({parameters:bindings})",
        r#"{"kind": "distribution", "family": "{family}", "parameters": "{parameters}"}"#,
    ),
    ("{law:any/HiddenEmission}", r#""{law}""#),
];

/// A chain's logits, as [`laid_out`] gives them: a state beside its whole target.
const CHAIN: Lines = &[
    (
        "Initial logits | {state:name} = {target:target}",
        r#"{"initial": [{"state*": "{state}", "target": "{target}"}]}"#,
    ),
    (
        "Transition logits from {from:name} | {state:name} = {target:target}",
        r#"{"transitions": [{"from*": "{from}", "to": [{"state*": "{state}", "target": "{target}"}]}]}"#,
    ),
    (
        "Transition rates from {from:name} | {state:name} = {rate:coefficient}",
        r#"{"transition_rates": [{"from*": "{from}", "to": [{"state*": "{state}", "rate": "{rate}"}]}]}"#,
    ),
];

/// What only a chain several endpoints share has.
const SHARED_CHAIN: Lines = &[
    ("States = {states:names}", r#"{"states": "{states}"}"#),
    (
        "Correlation {members:names} | {state:name} = {rho:coefficient}",
        r#"{"correlations": [{"members*": "{members}", "states": [{"state*": "{state}", "rho": "{rho}"}]}]}"#,
    ),
];

/// A chain of one endpoint.
const HIDDEN: Lines = &[(
    "Emissions | {state:name} = {law:phrase/Emission}",
    r#"{"states": [{"id*": "{state}", "emission": "{law}"}]}"#,
)];

/// An endpoint of a shared chain.
const MEMBER: Lines = &[(
    "Emissions | {state:name} = {law:phrase/Emission}",
    r#"{"emissions": [{"state*": "{state}", "emission": "{law}"}]}"#,
)];

/// A mixture likelihood's components.
const MIXED: Lines = &[
    ("Component = point mass at {value:number}, logit weight {w:weight}", r#"{"components": [{"kind": "point_mass", "value": "{value}", "weight": "{w}"}]}"#),
    ("Component = point mass at {value:number}, reference", r#"{"components": [{"kind": "point_mass", "value": "{value}", "weight": null}]}"#),
    ("Component = {family:function/DistributionFamily}({parameters:bindings}) excluding {x:numbers}, logit weight {w:weight}", r#"{"components": [{"kind": "distribution", "family": "{family}", "parameters": "{parameters}", "exclude": "{x}", "weight": "{w}"}]}"#),
    ("Component = {family:function/DistributionFamily}({parameters:bindings}) excluding {x:numbers}, reference", r#"{"components": [{"kind": "distribution", "family": "{family}", "parameters": "{parameters}", "exclude": "{x}", "weight": null}]}"#),
    ("Component = {family:function/DistributionFamily}({parameters:bindings}), logit weight {w:weight}", r#"{"components": [{"kind": "distribution", "family": "{family}", "parameters": "{parameters}", "exclude": null, "weight": "{w}"}]}"#),
    ("Component = {family:function/DistributionFamily}({parameters:bindings}), reference", r#"{"components": [{"kind": "distribution", "family": "{family}", "parameters": "{parameters}", "exclude": null, "weight": null}]}"#),
];

/// A law chosen by the previous observation.
const LAGGED: Lines = &[
    ("Initial = {law:phrase/Law}", r#"{"initial": "{law}"}"#),
    (
        "After {from:number} = {law:phrase/Law}",
        r#"{"transitions": [{"from*": "{from}", "to": "{law}"}]}"#,
    ),
    ("Otherwise = {law:phrase/Law}", r#"{"otherwise": "{law}"}"#),
];

/// What an event-time likelihood adds to its hazard.
const EVENT_TIME: Lines = &[
    (
        "Process = recurrent on {clock:word/RecurrenceClock} clock from {origin:name}",
        r#"{"process": {"kind": "recurrent", "clock": "{clock}", "origin": "{origin}"}}"#,
    ),
    (
        "Process = recurrent on {clock:word/RecurrenceClock} clock",
        r#"{"process": {"kind": "recurrent", "clock": "{clock}", "origin": null}}"#,
    ),
    (
        "Risk gaps = suspended at {suspend:name}, resumed at {resume:name}",
        r#"{"risk_gaps": {"suspend": "{suspend}", "resume": "{resume}"}}"#,
    ),
    (
        "Cause recorded as = {value:name}",
        r#"{"causes": {"record_value": "{value}"}}"#,
    ),
    (
        "Cause {id:name} = code {code:integer}, hazard {hazard:name}",
        r#"{"causes": {"causes": [{"id*": "{id}", "code": "{code}", "hazard": "{hazard}"}]}}"#,
    ),
];

/// The terms an aggregate record is scored by.
const AGGREGATE: Lines = &[
    (
        "Term {id:name} = {law:any/ObservationLikelihood}",
        r#"{"terms": [{"id*": "{id}", "likelihood": "{law}"}]}"#,
    ),
    (
        "Term {id:name} observes = value",
        r#"{"terms": [{"id*": "{id}", "observation": {"kind": "value"}}]}"#,
    ),
    (
        "Term {id:name} observes = summary {statistic:name}",
        r#"{"terms": [{"id*": "{id}", "observation": {"kind": "summary", "statistic": "{statistic}"}}]}"#,
    ),
    (
        "Term {id:name} when = {when:expression}",
        r#"{"terms": [{"id*": "{id}", "when": "{when}"}]}"#,
    ),
];

/// A sample size read from the record.
const SCALED: Lines = &[(
    "N = summary {statistic:name}",
    r#"{"n": {"kind": "event", "statistic": "{statistic}"}}"#,
)];

/// The censored count a truncated summary reports, and its limit.
const TRUNCATED: Lines = &[(
    "Censoring = {count:name} below {threshold:name}",
    r#"{"censoring": {"count": "{count}", "threshold": "{threshold}"}}"#,
)];

/// The quantiles an order-statistic summary reports.
const ORDER_STATISTIC: Lines = &[
    (
        "Quantile = {p:number} from {statistic:name}",
        r#"{"quantiles": [{"probability": "{p}", "statistic": "{statistic}"}]}"#,
    ),
    (
        "Quantile = {p:number}",
        r#"{"quantiles": [{"probability": "{p}", "statistic": null}]}"#,
    ),
];

/// A feed-forward network. A layer's slots are named by a stem where they run
/// `STEM<unit>_<input>` and `STEM<unit>`, as `add-network` names them ([`laid_out`]).
const NETWORK: Lines = &[
    ("Input {id:name} = center {center:number}, scale {scale:number} {unit:unit}", r#"{"inputs": [{"id*": "{id}", "center": "{center}", "scale": "{scale}", "unit": "{unit}"}]}"#),
    ("Layer = dense {width:integer} {activation:word/Activation}, weights {w:name}, biases {b:name}, skip from {skip:integer}", r#"{"layers": [{"kind": "dense", "width": "{width}", "activation": "{activation}", "weights": {"stem": "{w}"}, "bias": {"stem": "{b}"}, "skip_from": "{skip}"}]}"#),
    ("Layer = dense {width:integer} {activation:word/Activation}, weights {w:name}, biases {b:name}", r#"{"layers": [{"kind": "dense", "width": "{width}", "activation": "{activation}", "weights": {"stem": "{w}"}, "bias": {"stem": "{b}"}, "skip_from": null}]}"#),
    ("Layer = dense {width:integer} {activation:word/Activation}, weights {w:name}, skip from {skip:integer}", r#"{"layers": [{"kind": "dense", "width": "{width}", "activation": "{activation}", "weights": {"stem": "{w}"}, "bias": null, "skip_from": "{skip}"}]}"#),
    ("Layer = dense {width:integer} {activation:word/Activation}, weights {w:name}", r#"{"layers": [{"kind": "dense", "width": "{width}", "activation": "{activation}", "weights": {"stem": "{w}"}, "bias": null, "skip_from": null}]}"#),
    ("Output {id:name} = {transform:word/OutputTransform}, offset {offset:number}, scale {scale:number} {unit:unit}", r#"{"outputs": [{"id*": "{id}", "transform": "{transform}", "offset": "{offset}", "scale": "{scale}", "unit": "{unit}"}]}"#),
    ("Output {id:name} = {transform:word/OutputTransform}, scale {scale:number} {unit:unit}", r#"{"outputs": [{"id*": "{id}", "transform": "{transform}", "offset": null, "scale": "{scale}", "unit": "{unit}"}]}"#),
    ("Initialization = {method:word/InitializationMethod}, seed {seed:integer}, output gain {gain:number}, digest {digest:text}", r#"{"initialization": {"method": "{method}", "seed": "{seed}", "output_gain": "{gain}", "digest": "{digest}"}}"#),
    ("Initialization = {method:word/InitializationMethod}, seed {seed:integer}, digest {digest:text}", r#"{"initialization": {"method": "{method}", "seed": "{seed}", "output_gain": null, "digest": "{digest}"}}"#),
];

/// Covariates modelled jointly with the response.
const FREM: Lines = &[
    ("Covariate {c:name} = log, reference {r:number} {unit:unit}, effect {effect:name}, mean {mean:name}", r#"{"covariates": [{"covariate*": "{c}", "transform": {"kind": "log", "reference": "{r}"}, "unit": "{unit}", "effect": "{effect}", "mean": "{mean}"}]}"#),
    ("Covariate {c:name} = identity, reference {r:number} {unit:unit}, effect {effect:name}, mean {mean:name}", r#"{"covariates": [{"covariate*": "{c}", "transform": {"kind": "identity", "reference": "{r}"}, "unit": "{unit}", "effect": "{effect}", "mean": "{mean}"}]}"#),
    ("Categorical {c:name} = levels {levels:names}, reference {r:name}", r#"{"categorical": [{"covariate*": "{c}", "levels": "{levels}", "reference": "{r}"}]}"#),
    ("Categorical {c:name} shifts at {level:name} = {shifts:map}", r#"{"categorical": [{"covariate*": "{c}", "model": {"kind": "general_location", "shifts": [{"level*": "{level}", "parameters": "{shifts}"}]}}]}"#),
    ("Categorical {c:name} model = general location", r#"{"categorical": [{"covariate*": "{c}", "model": {"kind": "general_location"}}]}"#),
    ("Categorical {c:name} model = threshold on {effect:name}, cut at {cuts:names}", r#"{"categorical": [{"covariate*": "{c}", "model": {"kind": "threshold", "effect": "{effect}", "thresholds": "{cuts}"}}]}"#),
    ("Cell {levels:pairs} = {p:name}", r#"{"cells": {"logits": [{"levels*": "{levels}", "parameter": "{p}"}]}}"#),
    ("Interaction {covariates:names} at {levels:pairs} = {shifts:map}", r#"{"interactions": [{"covariates*": "{covariates}", "shifts": [{"levels*": "{levels}", "parameters": "{shifts}"}]}]}"#),
    ("Trajectory {c:name} = state {source:name}, measured by {endpoint:name} on {scale:word/FremMeasurementScale} scale", r#"{"trajectories": [{"covariate*": "{c}", "state": "{source}", "curve": null, "endpoint": "{endpoint}", "scale": "{scale}"}]}"#),
    ("Trajectory {c:name} = curve {source:name}, measured by {endpoint:name} on {scale:word/FremMeasurementScale} scale", r#"{"trajectories": [{"covariate*": "{c}", "curve": "{source}", "state": null, "endpoint": "{endpoint}", "scale": "{scale}"}]}"#),
    ("Trajectory {c:name} domain = {d:word/FremTrajectoryDomain}", r#"{"trajectories": [{"covariate*": "{c}", "domain": "{d}"}]}"#),
    ("Trajectory {c:name} effects = none", r#"{"trajectories": [{"covariate*": "{c}", "effects": []}]}"#),
    ("Trajectory {c:name} effects = {e:names}", r#"{"trajectories": [{"covariate*": "{c}", "effects": "{e}"}]}"#),
    ("Trajectory {c:name} associated effects = {e:names}", r#"{"trajectories": [{"covariate*": "{c}", "associated_effects": "{e}"}]}"#),
    ("Trajectory {c:name} associated effects = none", r#"{"trajectories": [{"covariate*": "{c}", "associated_effects": []}]}"#),
    ("Trajectory {c:name} structural pathway = yes", r#"{"trajectories": [{"covariate*": "{c}", "structural": true}]}"#),
    ("Trajectory {c:name} structural pathway = no", r#"{"trajectories": [{"covariate*": "{c}", "structural": false}]}"#),
    ("Trajectory {c:name} structural parameters = {p:names}", r#"{"trajectories": [{"covariate*": "{c}", "structural_parameters": "{p}"}]}"#),
    ("Trajectory {c:name} time origin = state start", r#"{"trajectories": [{"covariate*": "{c}", "time_origin": {"anchor": "state_start"}}]}"#),
    ("Trajectory {c:name} time origin = {t:number}", r#"{"trajectories": [{"covariate*": "{c}", "time_origin": "{t}"}]}"#),
    ("Trajectory {c:name} window = {a:number} to {b:number}", r#"{"trajectories": [{"covariate*": "{c}", "window": {"start": "{a}", "end": "{b}"}}]}"#),
];

/// A model event's trigger and guard; its actions are generated ([`then_rows`]).
const RULE_EVENT: Lines = &[
    (
        "When = state start",
        r#"{"trigger": {"kind": "state_start"}}"#,
    ),
    (
        "When = event {n:integer} of {rule:name}",
        r#"{"trigger": {"kind": "event", "rule": "{rule}", "ordinal": "{n}"}}"#,
    ),
    (
        "When = {e:expression} rises above {t:computed}, hysteresis {h:number}",
        r#"{"trigger": {"kind": "threshold", "expression": "{e}", "direction": "rising", "threshold": "{t}", "hysteresis": "{h}"}}"#,
    ),
    (
        "When = {e:expression} rises above {t:computed}",
        r#"{"trigger": {"kind": "threshold", "expression": "{e}", "direction": "rising", "threshold": "{t}", "hysteresis": null}}"#,
    ),
    (
        "When = {e:expression} falls below {t:computed}, hysteresis {h:number}",
        r#"{"trigger": {"kind": "threshold", "expression": "{e}", "direction": "falling", "threshold": "{t}", "hysteresis": "{h}"}}"#,
    ),
    (
        "When = {e:expression} falls below {t:computed}",
        r#"{"trigger": {"kind": "threshold", "expression": "{e}", "direction": "falling", "threshold": "{t}", "hysteresis": null}}"#,
    ),
    (
        "When = {select:word/RecordSelectName} {anchor:phrase/TimeAnchor}",
        r#"{"trigger": {"kind": "record", "select": "{select}", "anchor": "{anchor}"}}"#,
    ),
    (
        "When = {anchor:phrase/TimeAnchor} index {i:integer}",
        r#"{"trigger": {"kind": "record", "select": {"index": "{i}"}, "anchor": "{anchor}"}}"#,
    ),
    ("If = {guard:guard}", r#"{"guard": "{guard}"}"#),
];

/// What a model event does.
const ACTION: Lines = &[
    ("{route:word/DoseAdministration} dose of {amount:computed} with bioavailability {f:computed}", r#"{"kind": "dose", "administration": "{route}", "amount": "{amount}", "bioavailability": "{f}"}"#),
    ("{route:word/DoseAdministration} dose of {amount:computed}", r#"{"kind": "dose", "administration": "{route}", "amount": "{amount}", "bioavailability": null}"#),
    ("set {register:name} to {value:expression}", r#"{"kind": "set", "register": "{register}", "value": "{value}"}"#),
    ("reset every compartment", r#"{"kind": "reset", "compartments": "all"}"#),
    ("reset {c:names}", r#"{"kind": "reset", "compartments": "{c}"}"#),
    ("breakpoint", r#"{"kind": "breakpoint"}"#),
];

/// The anchors with nothing to choose; those of a dose are generated ([`anchors`]).
const ANCHOR: Lines = &[
    (
        "reset of every compartment",
        r#"{"kind": "reset", "compartments": "all"}"#,
    ),
    (
        "reset of {c:names}",
        r#"{"kind": "reset", "compartments": "{c}"}"#,
    ),
    (
        "marker {series:name}",
        r#"{"kind": "marker", "series": "{series}"}"#,
    ),
    ("state start", r#"{"kind": "state_start"}"#),
    ("occasion start", r#"{"kind": "occasion_start"}"#),
    ("period start", r#"{"kind": "period_start"}"#),
    ("previous record", r#"{"kind": "previous_record"}"#),
    (
        "previous observation of {e:name}",
        r#"{"kind": "previous_observation", "endpoint": "{e}"}"#,
    ),
    (
        "previous observation",
        r#"{"kind": "previous_observation", "endpoint": null}"#,
    ),
    (
        "event of {e:name}",
        r#"{"kind": "event", "endpoint": "{e}"}"#,
    ),
];

/// A metric of a prediction over a window.
const PROCESSED: Lines = &[
    ("Source = {e:expression} {unit:unit}", r#"{"source": {"expression": "{e}", "unit": "{unit}"}}"#),
    ("Source label = {label:name}", r#"{"source": {"label": "{label}"}}"#),
    ("Estimand = {e:word/SourceEstimand}", r#"{"source": {"estimand": "{e}"}}"#),
    ("Metric = duration above {t:number}, {b:word/BoundaryConvention}", r#"{"metric": {"kind": "duration_above", "threshold": "{t}", "boundary": "{b}"}}"#),
    ("Metric = duration below {t:number}, {b:word/BoundaryConvention}", r#"{"metric": {"kind": "duration_below", "threshold": "{t}", "boundary": "{b}"}}"#),
    ("Metric = time of maximum, {tie:word/TiePolicy}", r#"{"metric": {"kind": "time_of_maximum", "tie": "{tie}"}}"#),
    ("Metric = time of minimum, {tie:word/TiePolicy}", r#"{"metric": {"kind": "time_of_minimum", "tie": "{tie}"}}"#),
    ("Metric = value at time {t:number}", r#"{"metric": {"kind": "value_at_time", "time": "{t}", "event_side": null}}"#),
    ("Metric = first crossing of {t:number}, {d:word/CrossingDirection}", r#"{"metric": {"kind": "first_crossing", "threshold": "{t}", "direction": "{d}"}}"#),
    ("Window = {s:word/EventSide} {a:number} to {e:word/EventSide} {b:number} from {select:word/AnchorSelectName} {anchor:phrase/TimeAnchor}", r#"{"window": {"kind": "anchored", "start_offset": "{a}", "end_offset": "{b}", "select": "{select}", "anchor": "{anchor}", "start_side": "{s}", "end_side": "{e}"}}"#),
    ("Window = {s:word/EventSide} {a:number} to {e:word/EventSide} {b:number} from {anchor:phrase/TimeAnchor} index {i:integer}", r#"{"window": {"kind": "anchored", "start_offset": "{a}", "end_offset": "{b}", "select": {"index": "{i}"}, "anchor": "{anchor}", "start_side": "{s}", "end_side": "{e}"}}"#),
    ("Window = {s:word/EventSide} {a:number} to {e:word/EventSide} {b:number}", r#"{"window": {"kind": "literal", "start": "{a}", "end": "{b}", "start_side": "{s}", "end_side": "{e}"}}"#),
    ("Window = {s:word/EventSide} cycle {n:integer} of {series:name} begins to {e:word/EventSide} it ends", r#"{"window": {"kind": "regimen_cycle", "series": "{series}", "cycle": "{n}", "steady_state": null, "start_side": "{s}", "end_side": "{e}"}}"#),
    ("Window = {s:word/EventSide} {select:word/AnchorSelectName} {anchor:phrase/TimeAnchor} to {e:word/EventSide} the next", r#"{"window": {"kind": "anchor_interval", "select": "{select}", "anchor": "{anchor}", "start_side": "{s}", "end_side": "{e}"}}"#),
    ("Window = {s:word/EventSide} {anchor:phrase/TimeAnchor} index {i:integer} to {e:word/EventSide} the next", r#"{"window": {"kind": "anchor_interval", "select": {"index": "{i}"}, "anchor": "{anchor}", "start_side": "{s}", "end_side": "{e}"}}"#),
    ("Available = after window, refused before", r#"{"availability": {"kind": "after_window", "before": {"kind": "refused"}}}"#),
    ("Available = after window, {v:number} before", r#"{"availability": {"kind": "after_window", "before": {"kind": "value", "value": "{v}"}}}"#),
    ("Available = reference regimen", r#"{"availability": {"kind": "reference"}}"#),
    ("Regimen | Dose = {select:word/AnchorSelectName} {anchor:phrase/TimeAnchor} at {t:number}", r#"{"availability": {"regimen": {"cycle": [{"kind": "from_dose", "select": "{select}", "anchor": "{anchor}", "offset": "{t}"}]}}}"#),
    ("Regimen | Dose = {route:word/DoseAdministration} {amount:number} at {t:number}", r#"{"availability": {"regimen": {"cycle": [{"kind": "declared", "administration": "{route}", "amount": "{amount}", "offset": "{t}", "bioavailability": null, "duration": null, "lag": null, "rate": null}]}}}"#),
    ("Regimen | Dose = {dose:any/ReferenceDose}", r#"{"availability": {"regimen": {"cycle": ["{dose}"]}}}"#),
    ("Regimen | Period = {p:number}", r#"{"availability": {"regimen": {"period": "{p}"}}}"#),
    ("Regimen | Burn in = {n:integer} cycles", r#"{"availability": {"regimen": {"burn_in": {"kind": "fixed_cycles", "count": "{n}"}}}}"#),
    ("Regimen | Burn in = until periodic", r#"{"availability": {"regimen": {"burn_in": {"kind": "periodic_convergence"}}}}"#),
    ("Regimen | Maximum cycles = {n:integer}", r#"{"availability": {"regimen": {"burn_in": {"maximum_cycles": "{n}"}}}}"#),
    ("Regimen | Consecutive cycles = {n:integer}", r#"{"availability": {"regimen": {"burn_in": {"consecutive_cycles": "{n}"}}}}"#),
    ("Regimen | Absolute tolerance = {n:number}", r#"{"availability": {"regimen": {"burn_in": {"absolute_tolerance": "{n}"}}}}"#),
    ("Regimen | Relative tolerance = {n:number}", r#"{"availability": {"regimen": {"burn_in": {"relative_tolerance": "{n}"}}}}"#),
];

/// A diffusing field.
const FIELD: Lines = &[
    (
        "Domain = {g:word/DomainGeometry}, moving length {l:expression} {unit:unit}",
        r#"{"domain": {"dimension": 1, "geometry": "{g}", "extent": {"kind": "moving", "length": "{l}"}, "unit": "{unit}"}}"#,
    ),
    (
        "Domain = {g:word/DomainGeometry}, length {l:number} {unit:unit}",
        r#"{"domain": {"dimension": 1, "geometry": "{g}", "extent": {"kind": "fixed", "length": "{l}"}, "unit": "{unit}"}}"#,
    ),
    (
        "Coordinate = {c:name}",
        r#"{"domain": {"coordinate": "{c}"}}"#,
    ),
    (
        "Mesh = {n:integer} uniform cells",
        r#"{"mesh": {"kind": "uniform_cell_centred", "cells": "{n}"}}"#,
    ),
    (
        "Mesh = faces at {f:numbers}",
        r#"{"mesh": {"kind": "faces", "faces": "{f}"}}"#,
    ),
    (
        "Initial = polynomial {c:numbers}",
        r#"{"initial": {"kind": "polynomial", "coefficients": "{c}"}}"#,
    ),
    (
        "Initial = {v:number}",
        r#"{"initial": {"kind": "uniform", "value": "{v}"}}"#,
    ),
    (
        "Left boundary = zero flux",
        r#"{"boundaries": {"left": {"kind": "zero_flux"}}}"#,
    ),
    (
        "Left boundary = fixed at {v:expression}",
        r#"{"boundaries": {"left": {"kind": "dirichlet", "value": "{v}"}}}"#,
    ),
    (
        "Left boundary = exchange with {e:expression} at {t:expression}",
        r#"{"boundaries": {"left": {"kind": "robin", "exterior": "{e}", "transfer": "{t}"}}}"#,
    ),
    (
        "Right boundary = zero flux",
        r#"{"boundaries": {"right": {"kind": "zero_flux"}}}"#,
    ),
    (
        "Right boundary = fixed at {v:expression}",
        r#"{"boundaries": {"right": {"kind": "dirichlet", "value": "{v}"}}}"#,
    ),
    (
        "Right boundary = exchange with {e:expression} at {t:expression}",
        r#"{"boundaries": {"right": {"kind": "robin", "exterior": "{e}", "transfer": "{t}"}}}"#,
    ),
    (
        "Sensor output = {o:name}",
        r#"{"sensors": {"output": "{o}"}}"#,
    ),
    (
        "Sensor selector = {s:name}",
        r#"{"sensors": {"selector": "{s}"}}"#,
    ),
    (
        "Sensor {id:name} = code {n:integer} at record value {r:name}",
        r#"{"sensors": {"sensors": [{"id*": "{id}", "code": "{n}", "location": {"kind": "record_coordinate", "record_value": "{r}"}}]}}"#,
    ),
    (
        "Sensor {id:name} = code {n:integer} at {x:number}",
        r#"{"sensors": {"sensors": [{"id*": "{id}", "code": "{n}", "location": {"kind": "point", "x": "{x}"}}]}}"#,
    ),
    (
        "Sensor {id:name} = code {n:integer} over {a:number} to {b:number}",
        r#"{"sensors": {"sensors": [{"id*": "{id}", "code": "{n}", "location": {"kind": "region", "from": "{a}", "to": "{b}"}}]}}"#,
    ),
];

/// A smoothed lag.
const SPREAD: Lines = &[(
    "Lag spread = {w:number} {unit:unit}",
    r#"{"lag_spread": {"width": "{w}", "unit": "{unit}"}}"#,
)];

/// Declared substances and equivalences: one of a substance is so much of its reference.
const UNITS: Lines = &[
    ("Substance {id:name} molar mass = {v:number} {unit:unit}", r#"{"substances": [{"id*": "{id}", "molar_mass": {"value": "{v}", "unit": "{unit}"}, "reference": null}]}"#),
    ("Substance {id:name} molar mass = {v:number} {unit:unit}, reference", r#"{"substances": [{"id*": "{id}", "molar_mass": {"value": "{v}", "unit": "{unit}"}, "reference": true}]}"#),
    ("Substance {id:name} source = {t:text}", r#"{"substances": [{"id*": "{id}", "source": "{t}"}]}"#),
    ("Equivalence = 1 {a:name} is {f:number} {b:name} by {basis:word/EquivalenceBasis}, source {t:text}", r#"{"equivalences": [{"substance": "{a}", "factor": "{f}", "reference": "{b}", "basis": "{basis}", "source": "{t}"}]}"#),
    ("Equivalence = 1 {a:name} is {f:number} {b:name} by {basis:word/EquivalenceBasis}", r#"{"equivalences": [{"substance": "{a}", "factor": "{f}", "reference": "{b}", "basis": "{basis}", "source": null}]}"#),
];

/// The routes of `one_compartment_linear`.
const ONE_COMPARTMENT: Lines = &[
    ("IV dose = into central", r#"{"routes": {"iv": {}}}"#),
    (
        "Extravascular dose = absorbed at {k:name}",
        r#"{"routes": {"extravascular": {"absorption_rate": "{k}"}}}"#,
    ),
];

/// The routes of `transit_absorption_linear`.
const TRANSIT: Lines = &[
    ("IV dose = into central", r#"{"routes": {"iv": {}}}"#),
    (
        "Extravascular dose = through transit",
        r#"{"routes": {"extravascular": {}}}"#,
    ),
];

/// The peripheral compartments of `mammillary_linear`, one a row. A model with none compiles only
/// where a build's package macro adds one.
const PERIPHERAL: Lines = &[
    (
        "Peripheral = clearance {q:name}, volume {v:name}",
        r#"{"peripherals": [{"clearance": "{q}", "volume": "{v}"}]}"#,
    ),
    ("Peripheral = none", r#"{"peripherals": []}"#),
];

/// The flows of `matrix_exponential`.
const MATRIX: Lines = &[
    (
        "Transfer = {a:name} -> {b:name} at {k:name}",
        r#"{"transfers": [{"from": "{a}", "to": "{b}", "rate": "{k}"}]}"#,
    ),
    (
        "Elimination = {c:name} at {k:name}",
        r#"{"eliminations": [{"compartment": "{c}", "rate": "{k}"}]}"#,
    ),
    (
        "IV dose = into {c:name}",
        r#"{"routes": {"iv": {"compartment": "{c}"}}}"#,
    ),
    (
        "Extravascular dose = into {c:name}",
        r#"{"routes": {"extravascular": {"compartment": "{c}"}}}"#,
    ),
];

/// A mammillary dose: straight in, through depots, or through an absorption model.
const MAMMILLARY: Lines = &[
    (
        "Dosing = depots and absorption model",
        r#"{"dosing": {"mode": "complex"}}"#,
    ),
    ("Dosing = depots", r#"{"dosing": {"mode": "depot"}}"#),
    (
        "Dosing = absorption by {m:any/AbsorptionModel}",
        r#"{"dosing": {"mode": "absorption", "model": "{m}"}}"#,
    ),
    (
        "Dosing = {r:word/AdministrationRoute}",
        r#"{"dosing": {"mode": "direct", "route": "{r}"}}"#,
    ),
    (
        "IV dose = into central",
        r#"{"dosing": {"mode": "routes", "iv": {}}}"#,
    ),
    (
        "Extravascular dose = depots and absorption model",
        r#"{"dosing": {"mode": "routes", "extravascular": {"kind": "complex"}}}"#,
    ),
    (
        "Extravascular dose = depots",
        r#"{"dosing": {"mode": "routes", "extravascular": {"kind": "depot"}}}"#,
    ),
    (
        "Extravascular dose = absorption by {m:any/AbsorptionModel}",
        r#"{"dosing": {"mode": "routes", "extravascular": {"kind": "absorption", "model": "{m}"}}}"#,
    ),
];

/// A depot, and the share an absorption model takes beside depots.
const DEPOT: Lines = &[
    ("Depot = rate {k:name}, {d:word/DepotDosing} doses, share {f:name}, released over {o:source} after {l:source}", r#"{"depots": [{"rate_constant": "{k}", "dosing": "{d}", "dose_fraction": "{f}", "release": {"duration": "{o}", "lag": "{l}"}}]}"#),
    ("Depot = rate {k:name}, {d:word/DepotDosing} doses, share {f:name}, released over {o:source}", r#"{"depots": [{"rate_constant": "{k}", "dosing": "{d}", "dose_fraction": "{f}", "release": {"duration": "{o}", "lag": null}}]}"#),
    ("Depot = rate {k:name}, {d:word/DepotDosing} doses, share {f:name}", r#"{"depots": [{"rate_constant": "{k}", "dosing": "{d}", "dose_fraction": "{f}", "release": null}]}"#),
    ("Depot = rate {k:name}, {d:word/DepotDosing} doses, released over {o:source} after {l:source}", r#"{"depots": [{"rate_constant": "{k}", "dosing": "{d}", "dose_fraction": null, "release": {"duration": "{o}", "lag": "{l}"}}]}"#),
    ("Depot = rate {k:name}, {d:word/DepotDosing} doses, released over {o:source}", r#"{"depots": [{"rate_constant": "{k}", "dosing": "{d}", "dose_fraction": null, "release": {"duration": "{o}", "lag": null}}]}"#),
    ("Depot = rate {k:name}, {d:word/DepotDosing} doses", r#"{"depots": [{"rate_constant": "{k}", "dosing": "{d}", "dose_fraction": null, "release": null}]}"#),
    ("Absorption share = {f:name}", r#"{"absorption": {"dose_fraction": "{f}"}}"#),
    ("Absorption model = {m:any/AbsorptionModel}", r#"{"absorption": {"model": "{m}"}}"#),
];

/// What a system of equations has beside its states and derivatives.
const EQUATIONS: Lines = &[
    ("Dose = into {c:name} through transit, rate {r:name}, stages {n:any/TransitShape}, bioavailability {f:name}", r#"{"dosing": {"mode": "transit", "target_compartment": "{c}", "rate": "{r}", "n": "{n}", "bioavailability": "{f}"}}"#),
    ("Dose = into {c:name} through transit, rate {r:name}, stages {n:any/TransitShape}", r#"{"dosing": {"mode": "transit", "target_compartment": "{c}", "rate": "{r}", "n": "{n}", "bioavailability": null}}"#),
    ("IV dose = into {c:name}", r#"{"dosing": {"mode": "routes", "iv": {"compartment": "{c}"}}}"#),
    ("Extravascular dose = into {c:name} through transit, rate {r:name}, stages {n:any/TransitShape}, bioavailability {f:name}", r#"{"dosing": {"mode": "routes", "extravascular": {"kind": "transit", "target_compartment": "{c}", "rate": "{r}", "n": "{n}", "bioavailability": "{f}"}}}"#),
    ("Extravascular dose = into {c:name} through transit, rate {r:name}, stages {n:any/TransitShape}", r#"{"dosing": {"mode": "routes", "extravascular": {"kind": "transit", "target_compartment": "{c}", "rate": "{r}", "n": "{n}", "bioavailability": null}}}"#),
    ("Extravascular dose = into {c:name}", r#"{"dosing": {"mode": "routes", "extravascular": {"kind": "direct", "compartment": "{c}"}}}"#),
    ("Algebraic {id:name} constraint = {x:expression}", r#"{"algebraic": [{"id*": "{id}", "constraint": "{x}"}]}"#),
    ("Algebraic {id:name} guess = {x:number}", r#"{"algebraic": [{"id*": "{id}", "guess": "{x}"}]}"#),
    ("Algebraic {id:name} unit = {x:unit}", r#"{"algebraic": [{"id*": "{id}", "unit": "{x}"}]}"#),
    ("History {s:name} = {v:source}", r#"{"history": {"{s}": {"kind": "value", "value": "{v}"}}}"#),
    ("History {s:name} = {h:any/StateHistory}", r#"{"history": {"{s}": "{h}"}}"#),
    ("Assignment {id:name} {state:name} = {v:source}", r#"{"assignments": [{"id*": "{id}", "values": {"{state}": "{v}"}}]}"#),
    ("Reaction {id:name} = {s:stoichiometry}", r#"{"reactions": [{"id*": "{id}", "stoichiometry": "{s}"}]}"#),
    ("Reaction {id:name} forward = {k:expression}", r#"{"reactions": [{"id*": "{id}", "rate": {"kind": "mass_action", "forward": "{k}"}}]}"#),
    ("Reaction {id:name} reverse = {k:expression}", r#"{"reactions": [{"id*": "{id}", "rate": {"kind": "mass_action", "reverse": "{k}"}}]}"#),
    ("Reaction {id:name} rate = {k:expression}", r#"{"reactions": [{"id*": "{id}", "rate": {"kind": "expression", "expression": "{k}"}}]}"#),
    ("Reaction {id:name} volume = {v:expression}", r#"{"reactions": [{"id*": "{id}", "basis": {"kind": "concentration", "volume": "{v}"}}]}"#),
    ("Reaction {id:name} basis = amount", r#"{"reactions": [{"id*": "{id}", "basis": {"kind": "amount"}}]}"#),
    ("Noise drivers = {d:names}", r#"{"process_noise": {"drivers": "{d}"}}"#),
    ("Noise interpretation = {i:word/StochasticInterpretation}", r#"{"process_noise": {"interpretation": "{i}"}}"#),
    ("Diffusion {s:name} by {w:name} = {e:expression}", r#"{"process_noise": {"diffusion": {"{s}": {"{w}": "{e}"}}}}"#),
];

/// The law of a shrinkage prior's scale or rate (`mantra-fit`'s `ScaleDistribution`).
const SCALE: Lines = &[
    (
        "half Cauchy, scale {s:number}",
        r#"{"kind": "half_cauchy", "scale": "{s}"}"#,
    ),
    (
        "half Student t, degrees of freedom {n:number}, scale {s:number}",
        r#"{"kind": "half_student_t", "df": "{n}", "scale": "{s}"}"#,
    ),
    (
        "half normal, scale {s:number}",
        r#"{"kind": "half_normal", "scale": "{s}"}"#,
    ),
    (
        "exponential, rate {r:number}",
        r#"{"kind": "exponential", "rate": "{r}"}"#,
    ),
    (
        "lognormal, mu {m:number}, sigma {s:number}",
        r#"{"kind": "lognormal", "mu": "{m}", "sigma": "{s}"}"#,
    ),
    (
        "inverse gamma, shape {a:number}, scale {s:number}",
        r#"{"kind": "inverse_gamma", "shape": "{a}", "scale": "{s}"}"#,
    ),
    (
        "gamma, shape {a:number}, rate {r:number}",
        r#"{"kind": "gamma", "shape": "{a}", "rate": "{r}"}"#,
    ),
    ("fixed {x:number}", r#"{"kind": "fixed", "value": "{x}"}"#),
];

/// A dose's or infusion's anchors: which route, and which declared tag.
fn anchors() -> Vec<Form> {
    let mut out = Vec::new();
    for (what, kind) in [
        ("dose record", r#""kind": "dose", "basis": "record""#),
        (
            "dose administration",
            r#""kind": "dose", "basis": "administration""#,
        ),
        ("infusion start", r#""kind": "infusion_start""#),
        ("infusion end", r#""kind": "infusion_end""#),
    ] {
        for (route, administration) in [
            ("IV ", "\"iv\""),
            ("extravascular ", "\"extravascular\""),
            ("", "null"),
        ] {
            for (tagged, tag, level) in [
                (
                    " with tag {tag:name} = {level:name}",
                    "\"{tag}\"",
                    "\"{level}\"",
                ),
                (" with tag {tag:name}", "\"{tag}\"", "null"),
                ("", "null", "null"),
            ] {
                out.push(Form::phrase(
                    &format!("{route}{what}{tagged}"),
                    &format!(
                        r#"{{{kind}, "administration": {administration}, "tag": {tag}, "level": {level}}}"#
                    ),
                ));
            }
        }
    }
    out.extend(phrases(ANCHOR));
    out
}

/// `Then = ACTION after DELAY [UNIT]`, with how it repeats and when it reads the state.
fn then_rows() -> Vec<Form> {
    let mut out = Vec::new();
    for (often, repeat) in [
        (
            ", {count:integer} times every {interval:source}",
            r#"{"count": "{count}", "interval": "{interval}"}"#,
        ),
        ("", "null"),
    ] {
        for (reads, read) in [
            (", state read {read:word/StateRead}", "\"{read}\""),
            ("", "null"),
        ] {
            out.push(Form::row(
                &format!(
                    "Then = {{action:phrase/ModelEventAction}} after {{delay:source}} {{unit:unit}}{often}{reads}"
                ),
                &format!(
                    r#"{{"events": [{{"action": "{{action}}", "delay": "{{delay}}", "unit": "{{unit}}", "repeat": {repeat}, "state_read": {read}}}]}}"#
                ),
            ));
        }
    }
    out
}

/// What the doses of one route take from the model, the route standing at `path`.
fn route_rows(route: &str, path: &str, shapes: bool) -> Vec<Form> {
    let wrap = |inside: String| {
        path.split('.')
            .rev()
            .fold(inside, |inside, key| format!("{{\"{key}\": {inside}}}"))
    };
    let mut out: Vec<Form> = ["amount", "bioavailability", "duration", "lag", "rate"]
        .iter()
        .map(|field| {
            let says = format!("{{\"dose_values\": {{\"{field}\": \"{{x}}\"}}}}");
            Form::row(&format!("{route} dose {field} = {{x:source}}"), &wrap(says))
        })
        .collect();
    out.push(Form::row(
        &format!("{route} dose lag spread = {{w:number}} {{unit:unit}}"),
        &wrap(r#"{"dose_values": {"lag_spread": {"width": "{w}", "unit": "{unit}"}}}"#.into()),
    ));
    if shapes {
        for (words, instantaneous, finite) in [
            ("bolus or infusion", true, true),
            ("bolus", true, false),
            ("infusion", false, true),
        ] {
            out.push(Form::row(
                &format!("{route} dose shape = {words}"),
                &wrap(format!(
                    "{{\"shapes\": {{\"instantaneous\": {instantaneous}, \"finite\": {finite}}}}}"
                )),
            ));
        }
    }
    out
}

/// Lines read inside a value.
fn phrases(lines: Lines) -> Vec<Form> {
    let lines = lines.iter();
    lines.map(|(text, says)| Form::phrase(text, says)).collect()
}

/// The rows that say when an occasion begins, as the field `rule`.
pub(crate) fn occasion_rule() -> Vec<Form> {
    within("rule", RULE)
}

/// A processed value's rows but for where it reads its trajectory, which a composition's exposure
/// says by a child's port.
pub(crate) fn processed_rows() -> Vec<Form> {
    let mut forms = rows(PROCESSED);
    forms.retain(|form| !form.gives("source"));
    forms
}

/// Lines read as rows.
pub(crate) fn rows(lines: Lines) -> Vec<Form> {
    lines
        .iter()
        .map(|(text, says)| Form::row(text, says))
        .collect()
}

/// The lines of a record that stands in the field `field`.
fn within(field: &str, lines: Lines) -> Vec<Form> {
    lines
        .iter()
        .map(|(text, says)| Form::row(text, &format!("{{\"{field}\": {says}}}")))
        .collect()
}

/// One table of several parts, the first having precedence.
fn all<const N: usize>(parts: [Vec<Form>; N]) -> Vec<Form> {
    parts.into_iter().flatten().collect()
}

/// The rows of both routes a component declares under `field`.
fn routes(field: &str, shapes: bool) -> Vec<Form> {
    all([
        route_rows("IV", &format!("{field}.iv"), shapes),
        route_rows("Extravascular", &format!("{field}.extravascular"), shapes),
    ])
}

/// The rows of `lines` for the extravascular route: `Extravascular depot = ...`.
fn extravascular(lines: Lines) -> Vec<Form> {
    lines
        .iter()
        .map(|(text, says)| {
            let text = format!("Extravascular {}{}", text[..1].to_lowercase(), &text[1..]);
            let says = format!("{{\"dosing\": {{\"extravascular\": {says}}}}}");
            Form::row(&text, &says)
        })
        .collect()
}

/// Every table by its name.
static TABLES: LazyLock<BTreeMap<&'static str, Vec<Form>>> = LazyLock::new(|| {
    let mut level = rows(LEVEL);
    level.extend(rows(RULE));
    let mut lumped = rows(LUMPED);
    lumped.extend(occasion_rule());
    BTreeMap::from([
        ("Level", level),
        ("RandomEffectBlock", rows(BLOCK)),
        ("IovLumpedDeclaration", lumped),
        ("PopulationMixture", rows(MIXTURE)),
        ("GaussHermiteCohort", rows(COHORT)),
        ("Law", phrases(LAW)),
        ("Emission", phrases(EMISSION)),
        ("TimeAnchor", anchors()),
        ("ScaleDistribution", phrases(SCALE)),
        ("ModelEventAction", phrases(ACTION)),
        ("ModelEventRule", all([rows(RULE_EVENT), then_rows()])),
        ("HiddenMarkovChain", all([rows(CHAIN), rows(SHARED_CHAIN)])),
        ("ProcessedValue", rows(PROCESSED)),
        ("NetworkDeclaration", rows(NETWORK)),
        ("FremDeclaration", rows(FREM)),
        ("SpatialField", rows(FIELD)),
        ("DoseValueSources", rows(SPREAD)),
        ("UnitDefinitions", rows(UNITS)),
        (
            "ObservationLikelihood.hidden_markov_likelihood",
            all([rows(CHAIN), rows(HIDDEN)]),
        ),
        ("ObservationLikelihood.hidden_markov_member", rows(MEMBER)),
        ("ObservationLikelihood.mixed_likelihood", rows(MIXED)),
        (
            "ObservationLikelihood.observed_lag_likelihood",
            rows(LAGGED),
        ),
        ("ObservationLikelihood.time_to_event", rows(EVENT_TIME)),
        (
            "ObservationLikelihood.aggregate_likelihood",
            rows(AGGREGATE),
        ),
        ("ObservationLikelihood.sample_size_scaled", rows(SCALED)),
        (
            "ObservationLikelihood.mbma_truncated_summary",
            rows(TRUNCATED),
        ),
        (
            "ObservationLikelihood.mbma_order_statistic_summary",
            rows(ORDER_STATISTIC),
        ),
        (
            "StructuralComponent.one_compartment_linear",
            all([rows(ONE_COMPARTMENT), routes("routes", false)]),
        ),
        (
            "StructuralComponent.transit_absorption_linear",
            all([rows(TRANSIT), routes("routes", false), rows(PERIPHERAL)]),
        ),
        (
            "StructuralComponent.matrix_exponential",
            all([rows(MATRIX), routes("routes", true)]),
        ),
        (
            "StructuralComponent.mammillary_linear",
            all([
                rows(MAMMILLARY),
                within("dosing", DEPOT),
                extravascular(DEPOT),
                routes("dosing", false),
                rows(PERIPHERAL),
            ]),
        ),
        (
            "StructuralComponent.generic_ode",
            all([rows(EQUATIONS), routes("dosing", true)]),
        ),
    ])
});

/// The spellings of a definition, of one of its variants (`Definition.variant`), or of a section
/// beside the model by its heading.
pub(crate) fn table(name: &str) -> &'static [Form] {
    let own = TABLES.get(name).map(Vec::as_slice);
    own.or_else(|| crate::accessory_rows::table(name))
        .unwrap_or(&[])
}

/// The name of every table.
pub(crate) fn tables() -> impl Iterator<Item = &'static str> {
    TABLES.keys().copied()
}

/// What a person writes to give the field `name`: `Starts at` for a rule's `trigger`.
pub(crate) fn title(tables: &[&str], name: &str) -> Option<String> {
    tables
        .iter()
        .flat_map(|of| table(of))
        .find(|form| form.gives(name))
        .map(Form::title)
}

/// A value as its table has it. None where it has no such layout, so its systematic form is used.
pub(crate) fn laid_out(name: &str, value: &Value) -> Option<Value> {
    match name {
        "Level" => {
            if let Some(word) = value.as_str() {
                return Some(json!({ "of": word }));
            }
            let (kind, content) = value.as_object()?.iter().next()?;
            let mut out = content.as_object()?.clone();
            out.insert("of".into(), json!(kind));
            Some(Value::Object(out))
        }
        "PopulationMixture" => {
            let weights = &value["weights"];
            let kind = weights["kind"].as_str()?;
            let numbers = weights[if kind == "fit" { "initial" } else { "values" }].as_array()?;
            let classes = value["classes"].as_array()?;
            if classes.len() != numbers.len() {
                return None;
            }
            let classes: Vec<Value> = classes
                .iter()
                .zip(numbers)
                .map(|(class, weight)| {
                    let mut class = class.clone();
                    class["weight"] = weight.clone();
                    class
                })
                .collect();
            let mut out = value.clone();
            out["weights"] = json!(kind);
            out["classes"] = json!(classes);
            Some(out)
        }
        "HiddenMarkovChain" | "ObservationLikelihood.hidden_markov_likelihood" => {
            let mut out = value.clone();
            for_targets(&mut out, |target| {
                let mut whole = Map::new();
                for field in ["logit", "gap_terms"] {
                    whole.extend(target.remove(field).map(|v| (field.to_string(), v)));
                }
                target.insert("target".into(), Value::Object(whole));
            });
            Some(out)
        }
        "NetworkDeclaration" => {
            let mut out = value.clone();
            let mut fan_in = value["inputs"].as_array().map_or(0, Vec::len);
            for layer in out["layers"].as_array_mut().into_iter().flatten() {
                let width = width_of(layer);
                for (field, inputs) in [("weights", Some(fan_in)), ("bias", None)] {
                    if let Some(stem) = stem_of(&layer[field], width, inputs) {
                        layer[field] = json!({ "stem": stem });
                    }
                }
                fan_in = width;
            }
            Some(out)
        }
        _ => Some(value.clone()),
    }
}

/// Runs `change` over every state a chain's logits name.
fn for_targets(chain: &mut Value, change: impl Fn(&mut Map<String, Value>)) {
    let targets = |list: &mut Value| {
        for target in list.as_array_mut().into_iter().flatten() {
            target.as_object_mut().into_iter().for_each(&change);
        }
    };
    if let Some(initial) = chain.get_mut("initial") {
        targets(initial);
    }
    let rows = chain.get_mut("transitions").and_then(Value::as_array_mut);
    for row in rows.into_iter().flatten() {
        if let Some(to) = row.get_mut("to") {
            targets(to);
        }
    }
}

/// How many units a layer has.
fn width_of(layer: &Value) -> usize {
    layer["width"].as_u64().map_or(0, |w| w as usize)
}

/// The parameters of a layer's slots, `inputs` of them a unit, or one.
fn slots(stem: &str, width: usize, inputs: Option<usize>) -> Value {
    let mut out = Vec::new();
    for unit in 0..width {
        match inputs {
            Some(inputs) => out.extend((0..inputs).map(|k| format!("{stem}{unit}_{k}"))),
            None => out.push(format!("{stem}{unit}")),
        }
    }
    out.iter().map(|id| json!({ "parameter": id })).collect()
}

/// The stem of slots that run as [`slots`] names them, or none where one does not.
fn stem_of(value: &Value, width: usize, inputs: Option<usize>) -> Option<String> {
    let first = value.get(0)?["parameter"].as_str()?;
    let end = if inputs.is_some() { "0_0" } else { "0" };
    let stem = first.strip_suffix(end)?;
    (slots(stem, width, inputs) == *value).then(|| stem.to_string())
}

/// Whether a table's layout has other fields than the declaration, so that it is written whole.
pub(crate) fn is_whole(name: &str) -> bool {
    matches!(name, "Level" | "PopulationMixture")
}

/// The package's value of what a table's rows gave. The error says what is missing.
pub(crate) fn packed(name: &str, value: Value) -> Result<Value, String> {
    match name {
        "Level" => {
            let Value::Object(mut content) = value else {
                return Err("`Level` is missing".into());
            };
            match content.remove("of").as_ref().and_then(Value::as_str) {
                None => Err("`Level` is missing; these rows say when an occasion begins".into()),
                Some("subject") if content.is_empty() => Ok(json!("subject")),
                Some("subject") => {
                    Err("a subject-level block has no occasions; write `Level = occasion`".into())
                }
                Some(kind) => Ok(Value::Object(Map::from_iter([(
                    kind.to_string(),
                    Value::Object(content),
                )]))),
            }
        }
        "PopulationMixture" => {
            let mut out = value;
            // A row in the systematic form gave the weights whole.
            if out["weights"].is_object() {
                return Ok(out);
            }
            let kind = out["weights"]
                .as_str()
                .ok_or("`Weights` is missing; write `Weights = estimated` or `Weights = fixed`")?;
            let field = if kind == "fit" { "initial" } else { "values" };
            let kind = kind.to_string();
            let mut numbers = Vec::new();
            for class in out["classes"].as_array_mut().into_iter().flatten() {
                let id = class["id"].as_str().unwrap_or_default().to_string();
                let weight = class.as_object_mut().and_then(|c| c.remove("weight"));
                numbers.push(weight.ok_or(format!(
                    "class `{id}` has no weight; write `Class {id} = 0.5`"
                ))?);
            }
            out["weights"] = json!({"kind": kind, field: numbers});
            Ok(out)
        }
        "HiddenMarkovChain" | "ObservationLikelihood.hidden_markov_likelihood" => {
            let mut out = value;
            for_targets(&mut out, |target| {
                if let Some(Value::Object(whole)) = target.remove("target") {
                    target.extend(whole);
                }
            });
            Ok(out)
        }
        "NetworkDeclaration" => {
            let mut out = value;
            let mut fan_in = out["inputs"].as_array().map_or(0, Vec::len);
            let layers = out.get_mut("layers").and_then(Value::as_array_mut);
            for layer in layers.into_iter().flatten() {
                let width = width_of(layer);
                if width > MAX_WIDTH || fan_in > MAX_WIDTH {
                    return Err(format!(
                        "a layer named by a stem has at most {MAX_WIDTH} units"
                    ));
                }
                for (field, inputs) in [("weights", Some(fan_in)), ("bias", None)] {
                    if let Some(stem) = layer[field]["stem"].as_str().map(String::from) {
                        layer[field] = slots(&stem, width, inputs);
                    }
                }
                fan_in = width;
            }
            Ok(out)
        }
        _ => Ok(value),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::diagnostic::Range;
    use crate::forms::{read_phrase, read_row, sample, write_phrase, write_rows, Line, Read};
    use crate::rows::Names;

    pub(crate) fn schema() -> Value {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../schemas/model-package.schema.json"
        );
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
    }

    /// Whether the grammar has a place for a fragment. `target` and `stem` are layouts' own.
    fn allowed(root: &Value, schema: &Value, says: &Value) -> bool {
        if let Some(name) = schema["$ref"].as_str() {
            return allowed(root, &root["$defs"][name.rsplit('/').next().unwrap()], says);
        }
        for key in ["oneOf", "anyOf", "allOf"] {
            if let Some(all) = schema[key].as_array() {
                return all.iter().any(|s| allowed(root, s, says));
            }
        }
        match says {
            Value::String(text) if text.starts_with('{') => true,
            Value::Null => true,
            Value::Array(items) => {
                let items_ok = |i: &Value| allowed(root, &schema["items"], i);
                schema["type"].to_string().contains("array") && items.iter().all(items_ok)
            }
            Value::Object(fragment) => fragment.iter().all(|(key, inside)| {
                let key = key.trim_end_matches('*');
                if matches!(key, "target" | "stem") {
                    return true;
                }
                let of = match schema["properties"].get(key) {
                    Some(of) => of,
                    None if key.starts_with('{') => &schema["additionalProperties"],
                    None => return false,
                };
                // A layer's stem stands where its list of slots does.
                of.is_object() && (inside.get("stem").is_some() || allowed(root, of, inside))
            }),
            literal => {
                let words = schema["enum"].as_array();
                schema.get("const").map_or_else(
                    || words.map_or(schema.get("type").is_some(), |w| w.contains(literal)),
                    |only| only == literal,
                )
            }
        }
    }

    /// The definition a table's fragments are of, with its variant's tag.
    fn definition(root: &Value, table: &str) -> Option<(Value, Option<String>)> {
        let name = match table {
            "Law" | "Emission" => "HiddenEmission",
            // The last is `mantra-fit`'s, and the prior's own check reads it.
            "Level" | "PopulationMixture" | "ScaleDistribution" => return None,
            other => other,
        };
        let (name, variant) = match name.split_once('.') {
            Some((name, variant)) => (name, Some(variant.to_string())),
            None => (name, None),
        };
        Some((root["$defs"][name].clone(), variant))
    }

    #[test]
    fn every_fragment_has_a_place_in_the_grammar() {
        let root = schema();
        let mut missing = Vec::new();
        for (name, forms) in TABLES.iter() {
            let Some((of, variant)) = definition(&root, name) else {
                continue;
            };
            assert!(of.is_object(), "{name} is no definition");
            for form in forms {
                let mut says = form.says().clone();
                if let (Some(variant), Some(fragment)) = (&variant, says.as_object_mut()) {
                    fragment.insert("kind".into(), json!(variant));
                }
                if !allowed(&root, &of, &says) {
                    missing.push(format!("{name}: {says}"));
                }
            }
        }
        assert!(missing.is_empty(), "{}", missing.join("\n"));
    }

    /// A line of the table, its holes filled, is read and written back as itself.
    #[test]
    fn every_spelling_reads_and_writes_as_itself() {
        let mut names = Names::default();
        names.parameters.insert("P".into());
        names.residuals.insert("P".into());
        names.individuals.insert("I_i".into());
        let (mut checked, mut wrong) = (0, Vec::new());
        for (name, forms) in TABLES.iter() {
            for form in forms {
                checked += 1;
                let line = sample(form);
                let value = line.value.clone().unwrap_or_default();
                if form.key.is_empty() {
                    let whole = Range::new(0, value.len());
                    let written = read_phrase(forms, &value, whole, &names)
                        .map(|read| write_phrase(forms, &read, &names));
                    match written {
                        Ok(Some(text)) if text == value => {}
                        other => wrong.push(format!("{name}: `{value}` gave {other:?}")),
                    }
                    continue;
                }
                let header = line.header.clone().unwrap_or_default();
                let text = format!("{header}\n{}\n{value}", line.key);
                let key = Range::new(header.len() + 1, header.len() + 1 + line.key.len());
                let read = read_row(
                    forms,
                    &text,
                    line.header.as_ref().map(|h| Range::new(0, h.len())),
                    key,
                    Some(Range::new(key.end + 1, text.len())),
                    &names,
                );
                let lines: Vec<Line> = match read {
                    Read::Row(form, bound) => {
                        let mut into = Value::Null;
                        form.add(&mut into, &bound, "", &mut Vec::new()).unwrap();
                        write_rows(forms, &into, &names).0
                    }
                    Read::Fault(fault) => {
                        wrong.push(format!("{name}: {line:?}: {}", fault.message));
                        continue;
                    }
                    Read::NoKey => Vec::new(),
                };
                // `IV dose lag` alone also says that the route is there.
                if !lines.contains(&line) {
                    wrong.push(format!("{name}: {line:?} gave {lines:?}"));
                }
            }
        }
        println!("{checked} spellings");
        assert!(checked > 250, "only {checked}");
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }
}
