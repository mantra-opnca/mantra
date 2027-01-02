//! What a figure may read from a fit: a closed list of tables, each with its columns. The values
//! are a report's own, passed on as they are; nothing here computes one.

/// What a column of a report holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CellKind {
    Number,
    Text,
}

/// One table of a fit that a `Rows` row may name.
#[derive(Debug, PartialEq, Eq)]
pub struct ReportTable {
    /// The report, as it is written before the input: `diagnostics(run).eta_shrinkage`.
    pub report: &'static str,
    /// The list in the report.
    pub rows: &'static str,
    /// What one row is.
    pub about: &'static str,
    pub columns: &'static [(&'static str, CellKind)],
}

use CellKind::{Number, Text};

/// Every table a figure may read.
pub static REPORTS: &[ReportTable] = &[
    ReportTable {
        report: "diagnostics",
        rows: "eta_shrinkage",
        about: "a random effect, in the report's order",
        columns: &[
            ("name", Text),
            ("sd_shrinkage_fraction", Number),
            ("sd_shrinkage_percent", Number),
            ("var_shrinkage_fraction", Number),
            ("var_shrinkage_percent", Number),
            ("empirical_mean", Number),
            ("empirical_sd", Number),
            ("population_sd", Number),
            ("mean_individual_shrinkage_percent", Number),
        ],
    },
    ReportTable {
        report: "diagnostics",
        rows: "residuals",
        about: "a record, those with no residual (missing, excluded) included, with its state",
        columns: &[
            ("subject", Text),
            ("time", Number),
            ("source_row", Number),
            ("endpoint", Text),
            ("record_state", Text),
            ("observation", Number),
            ("pred", Number),
            ("ipred", Number),
            ("res", Number),
            ("ires", Number),
            ("wres", Number),
            ("iwres", Number),
            ("cwres", Number),
            ("cpred", Number),
            ("lloq", Number),
            ("uloq", Number),
            ("npde", Number),
            ("dev_res", Number),
            ("geodesic_residual", Number),
            ("geometric_leverage", Number),
        ],
    },
    ReportTable {
        report: "estimates",
        rows: "parameters",
        about:
            "a population parameter of the fitted model, on its natural scale, in the model's order",
        columns: &[
            ("id", Text),
            ("role", Text),
            ("unit", Text),
            ("estimate", Number),
        ],
    },
];

impl ReportTable {
    /// The table as a document names it, of the input `input`.
    pub fn spelled(&self, input: &str) -> String {
        format!("{}({input}).{}", self.report, self.rows)
    }

    pub(super) fn find(report: &str, rows: &str) -> Option<&'static ReportTable> {
        REPORTS
            .iter()
            .find(|t| t.report == report && t.rows == rows)
    }

    pub(super) fn column(&self, name: &str) -> Option<CellKind> {
        let found = self.columns.iter().find(|(column, _)| *column == name);
        found.map(|(_, kind)| *kind)
    }
}
