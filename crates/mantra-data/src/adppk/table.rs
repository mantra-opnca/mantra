//! The source table as text.

use super::report::Refusal;
use super::rules::AdppkRule;
use std::collections::BTreeMap;

pub(super) struct Table {
    pub headers: Vec<String>,
    index: BTreeMap<String, usize>,
    pub rows: Vec<csv::StringRecord>,
}

/// A refusal of the request or the file, which no row carries.
pub(super) fn whole(rule: AdppkRule, message: impl Into<String>) -> Refusal {
    Refusal {
        rule,
        row: None,
        record_sequence: None,
        cells: BTreeMap::new(),
        message: message.into(),
        guide: Some(rule.guide().to_owned()).filter(|guide| !guide.is_empty()),
    }
}

impl Table {
    pub fn read(source: &[u8]) -> Result<Self, Refusal> {
        let malformed = |message: String| whole(AdppkRule::SourceMalformed, message);
        let mut reader = csv::ReaderBuilder::new()
            .flexible(false)
            .from_reader(source);
        let headers: Vec<String> = reader
            .headers()
            .map_err(|error| malformed(format!("malformed CSV header: {error}")))?
            .iter()
            .map(str::to_owned)
            .collect();
        let mut index = BTreeMap::new();
        for (place, header) in headers.iter().enumerate() {
            if index.insert(header.clone(), place).is_some() {
                return Err(malformed(format!("duplicate CSV header '{header}'")));
            }
        }
        let rows = reader
            .records()
            .enumerate()
            .map(|(row, record)| {
                record
                    .map_err(|error| malformed(format!("malformed CSV at data row {row}: {error}")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        if rows.is_empty() {
            return Err(malformed("the source has no data row".into()));
        }
        Ok(Self {
            headers,
            index,
            rows,
        })
    }

    pub fn has(&self, column: &str) -> bool {
        self.index.contains_key(column)
    }

    /// The cell as written; a column the caller has not checked is present reads as blank.
    pub fn cell(&self, row: usize, column: &str) -> &str {
        self.index
            .get(column)
            .and_then(|place| self.rows[row].get(*place))
            .unwrap_or("")
    }

    /// The source's own spelling of a column of the guide.
    pub fn spelled(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|header| header.eq_ignore_ascii_case(name))
            .map(String::as_str)
    }
}
