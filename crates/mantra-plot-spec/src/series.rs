//! The shape most builders write: a role-tagged series of marks becomes one table and one layer.

use crate::{
    Column, ColumnRole, DataTable, Figure, Geom, IntervalDefinition, Layer, Mapping, SeriesRole,
    StatRecord,
};

/// Positions along one axis: numbers on a continuous scale, levels on a discrete one.
#[derive(Debug, Clone, PartialEq)]
pub enum Positions {
    Numbers(Vec<Option<f64>>),
    Levels(Vec<String>),
}

impl Positions {
    /// Numbers from plain values; a non-finite value has no position.
    pub fn finite(values: impl IntoIterator<Item = f64>) -> Self {
        Self::Numbers(
            values
                .into_iter()
                .map(|v| v.is_finite().then_some(v))
                .collect(),
        )
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Numbers(v) => v.len(),
            Self::Levels(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn column(self, name: &str, levels: Option<&[String]>) -> Column {
        match self {
            Self::Numbers(data) => Column::number(name, data),
            Self::Levels(values) => {
                let levels: Vec<String> = match levels {
                    Some(l) => l.to_vec(),
                    None => {
                        let mut seen: Vec<String> = Vec::new();
                        for v in &values {
                            if !seen.contains(v) {
                                seen.push(v.clone());
                            }
                        }
                        seen
                    }
                };
                let codes = values
                    .iter()
                    .map(|v| levels.iter().position(|l| l == v).map(|i| i as u32))
                    .collect();
                Column::category(name, levels, codes)
            }
        }
    }
}

/// The record a mark comes from.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RecordIdentity {
    pub subject: Option<String>,
    pub source_row: Option<u64>,
    pub replicate: Option<u64>,
    pub endpoint: Option<String>,
}

/// Per-row interval bounds and what they are. A row with no bound has no whisker.
#[derive(Debug, Clone, PartialEq)]
pub struct SeriesInterval {
    pub definition: IntervalDefinition,
    pub xmin: Option<Vec<Option<f64>>>,
    pub xmax: Option<Vec<Option<f64>>>,
    pub ymin: Option<Vec<Option<f64>>>,
    pub ymax: Option<Vec<Option<f64>>>,
}

/// A role-tagged series: positions, optional labels, record identity, interval and group.
#[derive(Debug, Clone, PartialEq)]
pub struct SeriesData {
    pub name: String,
    pub role: SeriesRole,
    pub geom: Geom,
    pub x: Positions,
    pub y: Positions,
    pub labels: Vec<String>,
    pub identity: Vec<RecordIdentity>,
    pub interval: Option<SeriesInterval>,
    pub group: Option<Vec<String>>,
    pub stat: StatRecord,
}

impl SeriesData {
    pub fn new(name: impl Into<String>, role: SeriesRole, geom: Geom) -> Self {
        Self {
            name: name.into(),
            role,
            geom,
            x: Positions::Numbers(Vec::new()),
            y: Positions::Numbers(Vec::new()),
            labels: Vec::new(),
            identity: Vec::new(),
            interval: None,
            group: None,
            stat: StatRecord::identity(),
        }
    }

    pub fn points(mut self, points: &[(f64, f64)]) -> Self {
        self.x = Positions::finite(points.iter().map(|p| p.0));
        self.y = Positions::finite(points.iter().map(|p| p.1));
        self
    }

    pub fn len(&self) -> usize {
        self.x.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn push_number(positions: &mut Positions, value: f64) {
        match positions {
            Positions::Numbers(v) => v.push(value.is_finite().then_some(value)),
            Positions::Levels(_) => panic!("a number pushed onto discrete positions"),
        }
    }

    /// Appends a mark at (x, y); a non-finite coordinate has no position.
    pub fn push(&mut self, x: f64, y: f64) {
        Self::push_number(&mut self.x, x);
        Self::push_number(&mut self.y, y);
    }

    /// Appends a mark at x on the discrete level `y`.
    pub fn push_level(&mut self, x: f64, y: impl Into<String>) {
        Self::push_number(&mut self.x, x);
        match &mut self.y {
            Positions::Levels(v) => v.push(y.into()),
            Positions::Numbers(v) if v.is_empty() => self.y = Positions::Levels(vec![y.into()]),
            Positions::Numbers(_) => panic!("a level pushed onto numeric positions"),
        }
    }

    /// Appends a labelled mark.
    pub fn push_labeled(&mut self, x: f64, y: f64, label: impl Into<String>) {
        self.push(x, y);
        let n = self.len();
        self.labels.resize(n - 1, String::new());
        self.labels.push(label.into());
    }

    /// Appends a labelled mark with the record it comes from.
    pub fn push_record(
        &mut self,
        x: f64,
        y: f64,
        label: impl Into<String>,
        identity: RecordIdentity,
    ) {
        self.push_labeled(x, y, label);
        let n = self.len();
        self.identity.resize(n - 1, RecordIdentity::default());
        self.identity.push(identity);
    }
}

fn levels_of(scale: &crate::Scale) -> Option<&[String]> {
    match scale {
        crate::Scale::Discrete { levels, .. } => Some(levels),
        crate::Scale::Continuous { .. } => None,
    }
}

impl Figure {
    /// Adds `series` as table `t<n>` and layer `l<n>` (`n` the layer count) and returns the layer's
    /// id. Identity columns are written only where some row has the value.
    pub fn push_series(&mut self, series: SeriesData) -> String {
        let n = self.layers.len();
        let table_id = format!("t{n}");
        let layer_id = format!("l{n}");
        let rows = series.x.len();
        let mut table = DataTable::new(&table_id)
            .with(series.x.column("x", levels_of(&self.x)))
            .with(series.y.column("y", levels_of(&self.y)));
        let mut mapping = Mapping::xy("x", "y");
        if !series.labels.is_empty() {
            let mut labels: Vec<Option<String>> = series.labels.into_iter().map(Some).collect();
            labels.resize(rows, None);
            table = table.with(Column::text("label", ColumnRole::Label, labels));
            mapping.label = Some("label".into());
        }
        if !series.identity.is_empty() {
            let mut ids = series.identity;
            ids.resize(rows, RecordIdentity::default());
            if ids.iter().any(|i| i.subject.is_some()) {
                table = table.with(Column::text(
                    "subject",
                    ColumnRole::Subject,
                    ids.iter().map(|i| i.subject.clone()).collect(),
                ));
            }
            if ids.iter().any(|i| i.source_row.is_some()) {
                table = table.with(
                    Column::number(
                        "source_row",
                        ids.iter().map(|i| i.source_row.map(|r| r as f64)).collect(),
                    )
                    .with_role(ColumnRole::SourceRow),
                );
            }
            if ids.iter().any(|i| i.replicate.is_some()) {
                table = table.with(
                    Column::number(
                        "replicate",
                        ids.iter().map(|i| i.replicate.map(|r| r as f64)).collect(),
                    )
                    .with_role(ColumnRole::Replicate),
                );
            }
            if ids.iter().any(|i| i.endpoint.is_some()) {
                table = table.with(Column::text(
                    "endpoint",
                    ColumnRole::Endpoint,
                    ids.iter().map(|i| i.endpoint.clone()).collect(),
                ));
            }
        }
        let mut interval = None;
        if let Some(i) = series.interval {
            for (name, values) in [
                ("xmin", i.xmin),
                ("xmax", i.xmax),
                ("ymin", i.ymin),
                ("ymax", i.ymax),
            ] {
                if let Some(values) = values {
                    table = table.with(Column::number(name, values));
                    let slot = match name {
                        "xmin" => &mut mapping.xmin,
                        "xmax" => &mut mapping.xmax,
                        "ymin" => &mut mapping.ymin,
                        _ => &mut mapping.ymax,
                    };
                    *slot = Some(name.to_string());
                }
            }
            interval = Some(i.definition);
        }
        if let Some(groups) = series.group {
            table = table.with(Column::text(
                "group",
                ColumnRole::Value,
                groups.into_iter().map(Some).collect(),
            ));
            mapping.group = Some("group".into());
        }
        self.tables.push(table);
        let mut layer = Layer::new(&layer_id, series.name, series.role, series.geom);
        layer.table = Some(table_id);
        layer.mapping = mapping;
        layer.interval = interval;
        layer.stat = series.stat;
        self.layers.push(layer);
        layer_id
    }

    /// An id not yet used by a table or layer: `<prefix><n>` for the smallest such `n` from the
    /// layer count.
    fn fresh_id(&self, prefix: &str) -> String {
        let mut n = self.layers.len();
        loop {
            let id = format!("{prefix}{n}");
            if self.table(&id).is_none() && self.layer(&id).is_none() {
                return id;
            }
            n += 1;
        }
    }

    /// Copies `layer_id` of `other`, with its table, into this figure under fresh ids, and
    /// returns the new layer's id (`None` where `other` has no such layer). The layer reads its
    /// own copy of the table, so the two figures never share a row.
    pub fn adopt_layer(&mut self, other: &Figure, layer_id: &str) -> Option<String> {
        let mut layer = other.layer(layer_id)?.clone();
        let new_id = self.fresh_id("l");
        if let Some(table_id) = &layer.table {
            let mut table = other.table(table_id)?.clone();
            table.id = self.fresh_id("t");
            layer.table = Some(table.id.clone());
            self.tables.push(table);
        }
        layer.id = new_id.clone();
        layer.attached_to = None;
        self.layers.push(layer);
        Some(new_id)
    }

    /// Adds a reference line, not listed in the legend.
    pub fn push_reference(
        &mut self,
        name: impl Into<String>,
        line: crate::ReferenceLine,
    ) -> String {
        let id = format!("l{}", self.layers.len());
        let mut layer = Layer::new(&id, name, SeriesRole::Reference, Geom::Reference { line });
        layer.in_legend = false;
        self.layers.push(layer);
        id
    }
}
