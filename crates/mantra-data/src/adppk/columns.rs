//! The ADPPK variables the importer knows by name, and what their presence obliges.
//!
//! A name never gives a column a role. It says only that a source holding the column cannot be
//! imported until the request says what the column is.

/// What a source column of a known name needs from the request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Obligation {
    /// It decides what a record is, or its amount, time or unit: it must have a role. Retaining it
    /// unread is refused.
    Role,
    /// It may bear on what a record is: it must have a role or be listed as retained.
    RoleOrRetained,
}

const NEEDS_ROLE: [&str; 24] = [
    "STUDYID", "USUBJID", "AFRLT", "RLTU", "EVID", "MDV", "CENS", "DV", "AVAL", "AVALU", "BLQFL",
    "BLQFN", "ALQFL", "ALQFN", "EXCLF", "EXCLFCOM", "AMT", "RATE", "DOSEDUR", "ADDL", "II", "SS",
    "RESET", "DTYPE",
];

const NEEDS_ROLE_OR_RETAINED: [&str; 38] = [
    "RECSEQ", "APRLT", "NFRLT", "NPRLT", "OCC", "DVID", "DVIDN", "PARAM", "PARAMCD", "PARAMN",
    "CMT", "ROUTE", "ROUTEN", "ALLOQ", "AULOQ", "USTRESC", "PCSTRESC", "DOSEA", "DOSEP", "DOSEU",
    "DOSETDD", "FLGREAS", "FLGREASC", "PART", "ADT", "ATM", "ADTM", "ASTDT", "ASTTM", "ASTDTM",
    "AENDT", "AENTM", "AENDTM", "FORM", "FORMN", "ACYCLE", "ACYCLEC", "UDTC",
];

pub(super) fn obligation(column: &str) -> Option<Obligation> {
    let name = column.to_ascii_uppercase();
    if NEEDS_ROLE.contains(&name.as_str()) {
        Some(Obligation::Role)
    } else if NEEDS_ROLE_OR_RETAINED.contains(&name.as_str()) || name.ends_with("DTC") {
        Some(Obligation::RoleOrRetained)
    } else {
        None
    }
}

/// Pairs the guide's tables name, held to one-to-one wherever a source has both columns. Flags
/// are not here: their partners are read together.
pub(super) const KNOWN_PAIRS: [(&str, &str); 18] = [
    ("PROJID", "PROJIDN"),
    ("STUDYID", "STUDYIDN"),
    ("USUBJID", "USUBJIDN"),
    ("DVID", "DVIDN"),
    ("PARAMCD", "PARAMN"),
    ("ROUTE", "ROUTEN"),
    ("FORM", "FORMN"),
    ("SEX", "SEXN"),
    ("RACE", "RACEN"),
    ("ARACE", "ARACEN"),
    ("ETHNIC", "ETHNICN"),
    ("AETHNIC", "AETHNICN"),
    ("COUNTRY", "COUNTRYN"),
    ("COHORTC", "COHORT"),
    ("SUBJTYPC", "SUBJTYP"),
    ("ACYCLEC", "ACYCLE"),
    ("FLGREASC", "FLGREAS"),
    ("TRTA", "TRTAN"),
];

/// Columns whose time is not elapsed from first exposure.
pub(super) const SINCE_PREVIOUS_DOSE: [&str; 2] = ["APRLT", "NPRLT"];

/// Doses that are not the amount received.
pub(super) const NOT_THE_AMOUNT_RECEIVED: [&str; 3] = ["DOSEA", "DOSEP", "DOSETDD"];

/// Ends of a collection interval, each with the starts it equals for a sample taken at once.
pub(super) const INTERVAL_ENDS: [(&str, [&str; 2]); 3] = [
    ("AENDT", ["ASTDT", "ADT"]),
    ("AENTM", ["ASTTM", "ATM"]),
    ("AENDTM", ["ASTDTM", "ADTM"]),
];

/// Whether a column holds dates or times as text.
pub(super) fn is_date_column(column: &str) -> bool {
    let name = column.to_ascii_uppercase();
    name.ends_with("DTC")
        || ["ADT", "ADTM", "ASTDT", "ASTDTM", "AENDT", "AENDTM"].contains(&name.as_str())
}

/// Whether a cell is an ISO 8601 date or datetime with a missing part: `2020`, `2020-01`,
/// `2020---15`, `2020-01-21T-:30`. A number that is not four digits (a SAS date) is not one.
pub(super) fn is_partial_date(text: &str) -> bool {
    let (date, time) = match text.split_once(['T', ' ']) {
        Some((date, time)) => (date, Some(time)),
        None => (text, None),
    };
    let digits = |part: &str, n: usize| part.len() == n && part.bytes().all(|b| b.is_ascii_digit());
    let year = date.get(..4).is_some_and(|year| digits(year, 4)) || date.starts_with('-');
    if !year
        || date
            .get(4..)
            .is_some_and(|rest| !rest.is_empty() && !rest.starts_with('-'))
    {
        return false;
    }
    let mut parts = date.split('-');
    let complete = parts.next().is_some_and(|p| digits(p, 4))
        && parts.next().is_some_and(|p| digits(p, 2))
        && parts.next().is_some_and(|p| digits(p, 2))
        && parts.next().is_none();
    if !complete {
        return true;
    }
    time.is_some_and(|time| {
        let mut parts = time.split(':');
        !(parts.next().is_some_and(|p| digits(p, 2)) && parts.next().is_some_and(|p| digits(p, 2)))
    })
}
