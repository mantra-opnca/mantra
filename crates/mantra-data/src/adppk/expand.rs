//! The request's one expansion, before any row is read: an ordinary data-binding profile over a
//! normalized table, and the plan that says how each of the table's columns is made.

use super::columns::{NOT_THE_AMOUNT_RECEIVED, SINCE_PREVIOUS_DOSE};
use super::report::{NormalizationPlan, NormalizedColumn, RowMap};
use super::request::*;
use super::{ADPPK_IMPORT_SCHEMA, ADPPK_PROFILE_REVISION};
use crate::dataset_codes::SteadyStateBinding;
use crate::{
    BindingColumns, BindingRoute, BindingRowClass, BindingUnits, BooleanStateMapping,
    CalendarBinding, DataBindingProfile, EventPriorities, MultiplicativeUnitConversion, Timeline,
    DATA_BINDING_SCHEMA,
};
use mantra_types::unit_definitions::{ResolvedUnitDefinitions, UnitDefinitions};
use mantra_types::CensoringDirection;
use std::collections::{BTreeMap, BTreeSet};

/// The names of the normalized table's role columns. They cannot be a source column's.
pub(super) mod names {
    pub const SUBJECT: &str = "MANTRA_SUBJECT";
    pub const TIME: &str = "MANTRA_TIME";
    pub const ORIGIN: &str = "MANTRA_TIME_ORIGIN";
    pub const NOMINAL_TIME: &str = "MANTRA_NOMINAL_TIME";
    pub const EVENT: &str = "MANTRA_EVENT";
    pub const ORDER: &str = "MANTRA_ORDER";
    pub const ENDPOINT: &str = "MANTRA_ENDPOINT";
    pub const VALUE: &str = "MANTRA_VALUE";
    pub const VALUE_UNIT: &str = "MANTRA_VALUE_UNIT";
    pub const MISSING: &str = "MANTRA_MISSING";
    pub const CENSORED: &str = "MANTRA_CENSORED";
    pub const CENSORED_SIDE: &str = "MANTRA_CENSORED_SIDE";
    pub const LOWER_LIMIT: &str = "MANTRA_LOWER_LIMIT";
    pub const UPPER_LIMIT: &str = "MANTRA_UPPER_LIMIT";
    pub const EXCLUSION: &str = "MANTRA_EXCLUSION_REASON";
    pub const ROUTE: &str = "MANTRA_ROUTE";
    pub const AMOUNT: &str = "MANTRA_AMOUNT";
    pub const RATE: &str = "MANTRA_RATE";
    pub const DURATION: &str = "MANTRA_DURATION";
    pub const ADDITIONAL: &str = "MANTRA_ADDITIONAL_DOSES";
    pub const INTERVAL: &str = "MANTRA_DOSE_INTERVAL";
    pub const STEADY_STATE: &str = "MANTRA_STEADY_STATE";
}

pub(super) const DOSE: &str = "dose";
pub(super) const OBSERVATION: &str = "observation";
pub(super) const RESET: &str = "reset";
pub(super) const RESET_THEN_DOSE: &str = "reset_then_dose";
pub(super) const LEFT: &str = "left";
pub(super) const RIGHT: &str = "right";
pub(super) const YES: &str = "yes";
pub(super) const NO: &str = "no";

/// The normalized route code of a dose.
pub(super) fn route_code(route: BindingRoute) -> &'static str {
    match route {
        BindingRoute::Bolus => "bolus",
        BindingRoute::Extravascular => "extravascular",
        BindingRoute::Infusion => "infusion",
        BindingRoute::ExtravascularInfusion => "extravascular_infusion",
    }
}

impl AdppkImportRequest {
    pub(super) fn quantification_rules(&self) -> impl Iterator<Item = &QuantificationRule> {
        [
            &self.observations.below_limit,
            &self.observations.above_limit,
        ]
        .into_iter()
        .flatten()
    }

    pub(super) fn routes(&self) -> Vec<AdppkRoute> {
        match &self.dosing.route {
            RouteDeclaration::Every { route } => vec![*route],
            RouteDeclaration::Column { codes, .. } => codes.values().copied().collect(),
        }
    }

    /// The columns whose cells reach the normalized table under their own names.
    pub(super) fn passed_through(&self) -> Vec<&str> {
        let c = &self.covariates;
        let names = c
            .invariant
            .iter()
            .map(|b| &b.column)
            .chain(c.series.iter().map(|b| &b.column))
            .chain(c.measured.iter().map(|b| &b.column))
            .chain(
                c.measured
                    .iter()
                    .filter_map(|b| b.scheduled.as_ref().map(|s| &s.column)),
            )
            .chain(c.dose_tags.iter().map(|b| &b.column))
            .chain(c.record_values.iter().map(|b| &b.column));
        let mut seen = BTreeSet::new();
        names
            .map(String::as_str)
            .filter(|name| seen.insert(*name))
            .collect()
    }

    fn reference(&self, statement: &str, quantity: &str) -> Result<(), String> {
        if self.source.metadata.iter().any(|m| m.id == statement) {
            Ok(())
        } else {
            Err(format!(
                "units.{quantity} says it was read from metadata '{statement}', which \
source.metadata does not name"
            ))
        }
    }

    fn check_unit(&self, unit: &UnitDeclaration, quantity: &str) -> Result<(), String> {
        match &unit.stated {
            UnitStatement::Metadata { reference } => self.reference(reference, quantity),
            UnitStatement::Column { codes, .. } if codes.is_empty() => Err(format!(
                "units.{quantity} reads a unit column and lists no code for it"
            )),
            UnitStatement::Column { .. } => Ok(()),
        }
    }

    /// What the request must hold before a source is opened, one sentence for the first thing it
    /// does not.
    fn check(&self) -> Result<(), String> {
        let fail = |message: &str| Err(message.to_owned());
        if self.schema_version != ADPPK_IMPORT_SCHEMA {
            return Err(format!(
                "schema_version is '{}'; this build reads {ADPPK_IMPORT_SCHEMA}",
                self.schema_version
            ));
        }
        if self.profile_revision != ADPPK_PROFILE_REVISION {
            return Err(format!(
                "profile_revision is {}; this build reads revision {ADPPK_PROFILE_REVISION} \
(MANTRA's reading of the guide, not the guide's version)",
                self.profile_revision
            ));
        }
        if self.source_standard.name != "ADPPK"
            || self.source_standard.implementation_guide != "1.0"
        {
            return Err(format!(
                "source_standard is {} {}; this profile reads ADPPK under implementation guide 1.0",
                self.source_standard.name, self.source_standard.implementation_guide
            ));
        }
        if self.id.trim().is_empty() || self.source.dataset.trim().is_empty() {
            return fail("id and source.dataset cannot be empty");
        }
        if self.source.metadata.is_empty() {
            return fail(
                "source.metadata names no document: a CSV carries no labels, types or units, so \
the request must say where they were read",
            );
        }
        let ids: BTreeSet<&str> = self.source.metadata.iter().map(|m| m.id.as_str()).collect();
        if ids.len() != self.source.metadata.len() || ids.iter().any(|id| id.trim().is_empty()) {
            return fail("source.metadata ids must be nonempty and distinct");
        }
        if self.missing_tokens.is_empty() {
            return fail("missing_tokens is empty: say how the source writes a missing value");
        }
        if let SubjectKey::StudyAndSubject { separator } = &self.identity.key {
            if separator.is_empty() {
                return fail("identity.key joins study and subject and needs a separator");
            }
        }
        if let TimeDeclaration::Elapsed {
            column, nominal, ..
        } = &self.time
        {
            for (role, name) in std::iter::once(("time.column", column))
                .chain(nominal.iter().map(|n| ("time.nominal.column", &n.column)))
            {
                if SINCE_PREVIOUS_DOSE.contains(&name.to_ascii_uppercase().as_str()) {
                    return Err(format!(
                        "{role} is '{name}', a time since the previous dose; it restarts at every \
dose and is not elapsed time from first exposure"
                    ));
                }
            }
            if column.eq_ignore_ascii_case("NFRLT") {
                return fail(
                    "time.column is 'NFRLT', a planned time; bind the actual time and declare \
the planned one under time.nominal",
                );
            }
        }
        if self.events.codes.is_empty() {
            return fail("events.codes maps no code");
        }
        let maps_resets = self.events.codes.values().any(|class| {
            matches!(
                class,
                AdppkEventClass::Reset | AdppkEventClass::ResetThenDose
            )
        });
        match (&self.resets, maps_resets) {
            (None, true) => {
                return fail(
                    "events.codes maps a reset or reset_then_dose class and `resets.to` does not \
say what the source's reset meant: `zero` (NONMEM's EVID 3) or `declared_initial` (issue #495)",
                )
            }
            (Some(_), false) => {
                return fail(
                    "`resets` is declared and events.codes maps no reset or reset_then_dose class \
(issue #495)",
                )
            }
            _ => {}
        }
        if let (Some(additional), Some(steady)) =
            (&self.dosing.additional, &self.dosing.steady_state)
        {
            if additional.interval != steady.interval {
                return fail(
                    "dosing.additional.interval and dosing.steady_state.interval name different \
columns; a row has one dosing interval (issue #495)",
                );
            }
        }
        let endpoints: BTreeSet<&str> = self
            .analytes
            .iter()
            .flat_map(|a| a.endpoints.values().map(|e| e.0.as_str()))
            .collect();
        if self.analytes.is_some() && endpoints.is_empty() {
            return fail("analytes.endpoints maps no code");
        }
        match &self.event_order {
            EventOrder::None | EventOrder::Column { .. } => {}
            EventOrder::Sequence { sequence, ties } => {
                let kinds: BTreeSet<_> = sequence.iter().collect();
                if sequence.is_empty() || kinds.len() != sequence.len() {
                    return fail("event_order.sequence lists each kind of event once");
                }
                if *ties == TieRule::RecordSequence && self.identity.record_sequence.is_none() {
                    return fail(
                        "event_order.ties reads the record sequence and identity.record_sequence \
names no column",
                    );
                }
                if let Some(analytes) = &self.analytes {
                    let listed: BTreeSet<&str> =
                        analytes.sequence.iter().map(|e| e.0.as_str()).collect();
                    if listed.len() != analytes.sequence.len()
                        || (endpoints.len() > 1 && listed != endpoints)
                        || (endpoints.len() == 1 && !listed.is_empty() && listed != endpoints)
                    {
                        return fail(
                            "analytes.sequence lists each mapped endpoint once: it orders the \
simultaneous observations of an event sequence",
                        );
                    }
                }
            }
        }
        for (name, rule, needs) in [
            ("below_limit", &self.observations.below_limit, "ALLOQ"),
            ("above_limit", &self.observations.above_limit, "AULOQ"),
        ] {
            let Some(rule) = rule else { continue };
            if rule.flags.is_empty() {
                return Err(format!("observations.{name}.flags names no column"));
            }
            if let OnQuantificationFlag::Censor { placeholder, .. } = &rule.on_flag {
                if rule.limit.is_none() {
                    return Err(format!(
                        "observations.{name} censors at a limit and names no limit column ({needs})"
                    ));
                }
                if matches!(placeholder, Some(ValuePlaceholder::Tokens { tokens }) if tokens.is_empty())
                {
                    return Err(format!(
                        "observations.{name}.on_flag.placeholder lists no token"
                    ));
                }
            }
        }
        let flags = std::iter::once(("missing_flag", &self.observations.missing_flag))
            .chain(
                self.quantification_rules()
                    .flat_map(|rule| rule.flags.iter().map(|f| ("quantification flag", f))),
            )
            .chain(
                self.observations
                    .exclusion
                    .iter()
                    .map(|rule| ("exclusion flag", &rule.flag)),
            );
        for (label, flag) in flags {
            flag.codes
                .validate(&format!("{label} '{}'", flag.column))
                .map_err(|e| e.to_string())?;
        }
        for flag in &self.imputation_flags {
            flag.codes
                .validate(&format!("imputation flag '{}'", flag.column))
                .map_err(|e| e.to_string())?;
        }
        let mut tolerances: Vec<&ValueCopy> = self.observations.copy.iter().collect();
        if let Some(
            InfusionDeclaration::Duration { check, .. } | InfusionDeclaration::Rate { check, .. },
        ) = &self.dosing.infusion
        {
            tolerances.extend(check);
        }
        if tolerances.iter().any(|c| {
            !c.relative_tolerance.is_finite() || !(0.0..1.0).contains(&c.relative_tolerance)
        }) {
            return fail("a relative_tolerance is at least 0 and below 1");
        }
        if NOT_THE_AMOUNT_RECEIVED.contains(&self.dosing.amount.to_ascii_uppercase().as_str()) {
            return Err(format!(
                "dosing.amount is '{}', a planned, daily or weight-normalized dose carried on \
every record; the amount received is AMT",
                self.dosing.amount
            ));
        }
        let infused = self.routes().iter().any(|route| {
            matches!(
                route,
                AdppkRoute::IntravenousInfusion | AdppkRoute::ExtravascularInfusion
            )
        });
        if infused && self.dosing.infusion.is_none() {
            return fail(
                "dosing.route maps an infusion and dosing.infusion names no duration or rate",
            );
        }
        if matches!(&self.dosing.route, RouteDeclaration::Column { codes, .. } if codes.is_empty())
        {
            return fail("dosing.route maps no code");
        }
        self.check_unit(&self.units.time, "time")?;
        self.check_unit(&self.units.amount, "amount")?;
        let reads_rate = match &self.dosing.infusion {
            Some(InfusionDeclaration::Rate { .. }) => true,
            Some(InfusionDeclaration::Duration { check, .. }) => check.is_some(),
            None => false,
        };
        match &self.units.rate {
            Some(rate) => self.check_unit(rate, "rate")?,
            None if reads_rate => {
                return fail("a rate is read and units.rate does not say its unit");
            }
            None => {}
        }
        match &self.units.observation {
            ObservationUnits::Metadata { reference, .. } => {
                self.reference(reference, "observation")?
            }
            ObservationUnits::Endpoint {
                reference,
                conversions,
            } => {
                self.reference(reference, "observation")?;
                let stated: BTreeSet<&str> = conversions.keys().map(|e| e.0.as_str()).collect();
                if stated != endpoints {
                    return Err(format!(
                        "units.observation states a unit for endpoints [{}] and the analytes map \
to [{}]",
                        stated.into_iter().collect::<Vec<_>>().join(", "),
                        endpoints.into_iter().collect::<Vec<_>>().join(", ")
                    ));
                }
            }
            ObservationUnits::Column { conversions, .. } => {
                let canonical: BTreeSet<&str> = conversions
                    .values()
                    .map(|c| c.canonical_unit.as_str())
                    .collect();
                if canonical.len() != 1 {
                    return fail(
                        "units.observation converts to one canonical unit: a bound document has one",
                    );
                }
            }
        }
        Ok(())
    }

    /// The first thing wrong with the request itself, read without a source.
    pub fn validate(&self, unit_definitions: Option<&UnitDefinitions>) -> Result<(), String> {
        let definitions = ResolvedUnitDefinitions::from_optional(unit_definitions)
            .map_err(|error| error.to_string())?;
        self.expand(&definitions).map(|_| ())
    }

    /// The ordinary profile and the plan. A function of the request alone.
    pub(super) fn expand(
        &self,
        definitions: &ResolvedUnitDefinitions,
    ) -> Result<(DataBindingProfile, NormalizationPlan), String> {
        self.check()?;
        let mut plan = Vec::new();
        let mut column = |name: &str, from: &[&str], how: &str| -> String {
            plan.push(NormalizedColumn {
                name: name.into(),
                from: from.iter().map(|c| (*c).to_owned()).collect(),
                how: how.into(),
            });
            name.into()
        };
        let o = &self.observations;
        let censors = |rule: &Option<QuantificationRule>| {
            rule.as_ref()
                .filter(|r| matches!(r.on_flag, OnQuantificationFlag::Censor { .. }))
                .and_then(|r| r.limit.clone())
        };
        let below = censors(&o.below_limit);
        let above = censors(&o.above_limit);
        let flag_columns: Vec<&str> = std::iter::once(&o.missing_flag)
            .chain(self.quantification_rules().flat_map(|r| &r.flags))
            .chain(o.exclusion.iter().map(|r| &r.flag))
            .map(|f| f.column.as_str())
            .collect();
        let state_columns: Vec<&str> = [self.events.column.as_str(), o.value.as_str()]
            .into_iter()
            .chain(flag_columns)
            .collect();

        let id = match &self.identity.key {
            SubjectKey::Subject { .. } => column(
                names::SUBJECT,
                &[&self.identity.subject],
                "the subject identifier as written",
            ),
            SubjectKey::StudyAndSubject { separator } => column(
                names::SUBJECT,
                &[&self.identity.study, &self.identity.subject],
                &format!("study, '{separator}', subject"),
            ),
        };
        let (time_column, origin, nominal, calendar) = match &self.time {
            TimeDeclaration::Elapsed {
                column,
                origin,
                nominal,
            } => (column, origin, nominal.as_ref(), None),
            TimeDeclaration::Timestamp {
                column,
                calendar,
                origin,
            } => (column, origin, None, Some(calendar)),
        };
        let time = column(names::TIME, &[time_column], "the event time as written");
        let calendar = calendar.map(|calendar| CalendarBinding {
            origin_column: column(
                names::ORIGIN,
                &[&calendar.origin_column],
                "the subject's origin reading as written",
            ),
            ..calendar.clone()
        });
        let nominal_time = nominal.map(|nominal| {
            column(
                names::NOMINAL_TIME,
                &[&nominal.column],
                match nominal.rows {
                    NominalTimeRows::All => "the nominal time as written",
                    NominalTimeRows::Observations => {
                        "the nominal time of an observation row; blank on a dose row"
                    }
                },
            )
        });
        let evid = column(
            names::EVENT,
            &[&self.events.column],
            "the event class of the code: dose or observation",
        );
        let order = match &self.event_order {
            EventOrder::None => None,
            EventOrder::Column { column: source } => {
                Some(column(names::ORDER, &[source], "the order as written"))
            }
            EventOrder::Sequence { .. } => {
                let mut from = vec![self.events.column.as_str()];
                from.extend(self.analytes.iter().map(|a| a.column.as_str()));
                from.extend(self.identity.record_sequence.as_deref());
                Some(column(
                    names::ORDER,
                    &from,
                    "10000 x place of the kind + 100 x place of the analyte + place among ties",
                ))
            }
        };
        let endpoint = self.analytes.as_ref().map(|analytes| {
            column(
                names::ENDPOINT,
                &[&analytes.column],
                "the endpoint of an observation row's analyte code",
            )
        });
        let dv = column(
            names::VALUE,
            &[&o.value],
            "the value as written, on an observed or excluded observation row",
        );
        let mdv = column(
            names::MISSING,
            &state_columns,
            "yes where the state table finds a missing observation",
        );
        let censored = (below.is_some() || above.is_some()).then(|| {
            column(
                names::CENSORED,
                &state_columns,
                "yes where the state table censors the row",
            )
        });
        let cens_direction = above.is_some().then(|| {
            column(
                names::CENSORED_SIDE,
                &state_columns,
                "the side the row is censored on",
            )
        });
        let lloq = below.as_deref().map(|limit| {
            column(
                names::LOWER_LIMIT,
                &[limit],
                "the lower limit as written, on a left-censored row",
            )
        });
        let uloq = above.as_deref().map(|limit| {
            column(
                names::UPPER_LIMIT,
                &[limit],
                "the upper limit as written, on a right-censored row",
            )
        });
        let exclusion_reason = o.exclusion.as_ref().map(|rule| {
            column(
                names::EXCLUSION,
                &[&rule.flag.column, &rule.reason],
                "the reason as written, on an excluded row",
            )
        });
        let dose_blank = "; blank on an observation row";
        let amt = column(
            names::AMOUNT,
            &[&self.dosing.amount],
            &format!("the amount as written{dose_blank}"),
        );
        let (rate, dur) = match &self.dosing.infusion {
            None => (None, None),
            Some(InfusionDeclaration::Duration { column: source, .. }) => (
                None,
                Some(column(
                    names::DURATION,
                    &[source],
                    &format!("the duration as written{dose_blank}"),
                )),
            ),
            Some(InfusionDeclaration::Rate { column: source, .. }) => (
                Some(column(
                    names::RATE,
                    &[source],
                    &format!("the rate as written{dose_blank}"),
                )),
                None,
            ),
        };
        let route = match &self.dosing.route {
            RouteDeclaration::Column { column: source, .. } => column(
                names::ROUTE,
                &[source],
                "the route of a dose row's code and whether it states a rate or duration",
            ),
            RouteDeclaration::Every { .. } => {
                column(names::ROUTE, &[], "the declared route of every dose row")
            }
        };
        let (addl, ii) = match &self.dosing.additional {
            None => (None, None),
            Some(additional) => (
                Some(column(
                    names::ADDITIONAL,
                    &[&additional.count],
                    &format!("the count as written{dose_blank}"),
                )),
                Some(column(
                    names::INTERVAL,
                    &[&additional.interval],
                    &format!("the interval as written{dose_blank}"),
                )),
            ),
        };
        let steady = self.dosing.steady_state.as_ref();
        let ss = steady.map(|steady| {
            column(
                names::STEADY_STATE,
                &[&steady.column],
                &format!("the steady-state code as written{dose_blank}"),
            )
        });
        let ii = ii.or_else(|| {
            steady.map(|steady| {
                column(
                    names::INTERVAL,
                    &[&steady.interval],
                    &format!("the interval as written{dose_blank}"),
                )
            })
        });
        let identity_of = |unit: &str| MultiplicativeUnitConversion {
            source_unit: unit.to_owned(),
            canonical_unit: unit.to_owned(),
            factor: 1.0,
        };
        let (concentration, observation_units, unit_source) = match &self.units.observation {
            ObservationUnits::Metadata { conversion, .. } => {
                (conversion.clone(), BTreeMap::new(), None)
            }
            ObservationUnits::Endpoint { conversions, .. } => (
                conversions
                    .values()
                    .next()
                    .map(|c| identity_of(&c.canonical_unit))
                    .ok_or("units.observation states no unit")?,
                conversions
                    .iter()
                    .map(|(endpoint, c)| (endpoint.0.clone(), c.clone()))
                    .collect(),
                self.analytes.as_ref().map(|a| a.column.as_str()),
            ),
            ObservationUnits::Column {
                column: source,
                conversions,
            } => (
                conversions
                    .values()
                    .next()
                    .map(|c| identity_of(&c.canonical_unit))
                    .ok_or("units.observation maps no unit code")?,
                conversions.clone(),
                Some(source.as_str()),
            ),
        };
        let observation_unit = unit_source.map(|source| {
            column(
                names::VALUE_UNIT,
                &[source],
                "the code the row's observation unit is declared under",
            )
        });
        for name in self.passed_through() {
            if name.starts_with("MANTRA_") {
                return Err(format!(
                    "covariates binds column '{name}'; names starting MANTRA_ are the normalized \
table's own"
                ));
            }
            column(name, &[name], "as written");
        }

        let mut cens_direction_mapping = BTreeMap::new();
        if above.is_some() {
            cens_direction_mapping.insert(RIGHT.to_owned(), CensoringDirection::Right);
            if below.is_some() {
                cens_direction_mapping.insert(LEFT.to_owned(), CensoringDirection::Left);
            }
        }
        let c = &self.covariates;
        let profile = DataBindingProfile {
            schema_version: DATA_BINDING_SCHEMA.into(),
            id: format!("{}/resolved", self.id),
            columns: BindingColumns {
                id,
                time,
                evid,
                amt: Some(amt),
                rate,
                dur,
                dv: Some(dv),
                mdv: Some(mdv),
                cens: censored,
                lloq,
                uloq,
                cens_direction,
                exclusion_reason,
                route: Some(route),
                compartment: None,
                order,
                endpoint,
                nominal_time,
                addl,
                ii,
                ss,
                observation_unit,
            },
            event_codes: self
                .events
                .codes
                .values()
                .map(|class| match class {
                    AdppkEventClass::Dose => (DOSE.to_owned(), BindingRowClass::Dose),
                    AdppkEventClass::Observation => {
                        (OBSERVATION.to_owned(), BindingRowClass::Observation)
                    }
                    AdppkEventClass::Reset => (RESET.to_owned(), BindingRowClass::Reset),
                    AdppkEventClass::ResetThenDose => {
                        (RESET_THEN_DOSE.to_owned(), BindingRowClass::ResetThenDose)
                    }
                })
                .collect(),
            mdv_mapping: Some(BooleanStateMapping {
                true_values: vec![YES.into()],
                false_values: vec![NO.into()],
                blank_is_false: false,
            }),
            cens_mapping: (below.is_some() || above.is_some()).then(|| BooleanStateMapping {
                true_values: vec![YES.into()],
                false_values: vec![NO.into()],
                blank_is_false: false,
            }),
            cens_direction_mapping,
            route_mappings: [
                BindingRoute::Bolus,
                BindingRoute::Extravascular,
                BindingRoute::Infusion,
                BindingRoute::ExtravascularInfusion,
            ]
            .into_iter()
            .map(|route| (route_code(route).to_owned(), route))
            .collect(),
            compartment_mappings: BTreeMap::new(),
            endpoint_mappings: self
                .analytes
                .iter()
                .flat_map(|a| a.endpoints.values().map(|e| (e.0.clone(), e.clone())))
                .collect(),
            default_route: None,
            event_priorities: EventPriorities::default(),
            units: BindingUnits {
                time: self.units.time.conversion.clone(),
                amount: self.units.amount.conversion.clone(),
                concentration,
                rate: match &self.units.rate {
                    Some(rate) => rate.conversion.clone(),
                    None => identity_of(&format!(
                        "{}/{}",
                        self.units.amount.conversion.canonical_unit,
                        self.units.time.conversion.canonical_unit
                    )),
                },
            },
            series_columns: c.series.clone(),
            dose_tag_columns: c.dose_tags.clone(),
            covariate_columns: c.invariant.clone(),
            measurement_columns: c.measured.clone(),
            record_value_columns: c.record_values.clone(),
            timeline: Some(Timeline {
                origin: origin.clone(),
            }),
            anchor_columns: Vec::new(),
            calendar,
            unit_definitions: self.unit_definitions.clone(),
            observation_units,
            state_start: self.state_start.clone(),
            resets: self.resets,
            steady_state: steady.map(|steady| SteadyStateBinding {
                codes: steady.codes.clone(),
                history: steady.history,
            }),
            rate_codes: BTreeMap::new(),
            missing_tokens: Vec::new(),
            conventions: None,
        };
        profile
            .validate_with(definitions)
            .map_err(|e| format!("the resolved binding profile is not valid: {e}"))?;
        Ok((
            profile,
            NormalizationPlan {
                row_map: RowMap::SameRow,
                columns: plan,
            },
        ))
    }
}
