//! A whole document for each geometry: what the reference page shows, and what the tests build.

use mantra_plot_spec::{FieldInterpolation, Geom, ReferenceLine, StepDirection};

pub(super) struct Example {
    pub geometry: Geom,
    /// What the marks are.
    pub about: &'static str,
    /// What it needs beside the columns it always reads.
    pub also: &'static str,
    pub text: &'static str,
}

pub(super) const EXAMPLES: &[Example] = &[
    Example {
        geometry: Geom::Point,
        about: "a mark at each row",
        also: "",
        text: r#"Plot "Measured concentrations in P01"
    X axis = continuous(label = "Time after dose", unit = "h")
    Y axis = continuous(label = "Concentration", unit = "mg/L")

Table visits
    Column hour = number(0.5, 1, 2)
    Column P01  = number(1.959672, 2.722970, 2.946301)

Layer individual from visits
    Geometry = point
    X = hour
    Y = P01
    Role = observed
    Name = "P01"
"#,
    },
    Example {
        geometry: Geom::Line,
        about: "a line through the rows in their order, one for each value of `Group`",
        also: "",
        text: r#"Plot "Two profiles"
    X axis = continuous(label = "Time after dose", unit = "h")
    Y axis = continuous(label = "Concentration", unit = "mg/L")

Table profiles
    Column "Subject ID" = text("A", "B", "A", "B")
    Column hour         = number(1, 1, 2, 2)
    Column DV           = number(2.7, 2.5, 2.9, 3.1)

Layer paths from profiles
    Geometry = line
    X = hour
    Y = DV
    Group = "Subject ID"
    Role = observed
    Name = "Individual profiles"

Facet wrap
    Column = "Subject ID"
    Label = "Subject"
    Levels = "A", "B"
    Columns = 2
    Scales = fixed
"#,
    },
    Example {
        geometry: Geom::Step { direction: StepDirection::Hv },
        about: "a line that holds each value until the next row (`hv`), or moves first (`vh`)",
        also: "",
        text: r#"Plot "Participants still in the study"
    X axis = continuous(label = "Time", unit = "week")
    Y axis = continuous(label = "Fraction", limits = [0, 1])

Table remaining
    Column week     = number(0, 4, 8, 12)
    Column fraction = number(1, 0.92, 0.8, 0.77)

Layer remaining from remaining
    Geometry = step(direction = hv)
    X = week
    Y = fraction
    Role = observed statistic
    Name = "In the study"
"#,
    },
    Example {
        geometry: Geom::Bar { baseline: 0.0, width: None },
        about: "a bar from `baseline`, 0 where it is not given, to each value",
        also: "",
        text: r#"Plot "Participants by dose"
    X axis = discrete(label = "Dose", levels = from table)
    Y axis = continuous(label = "Participants")

Table arms
    Column dose  = text("10 mg", "20 mg", "40 mg")
    Column count = number(12, 11, 13)

Layer participants from arms
    Geometry = bar
    X = dose
    Y = count
    Role = observed statistic
    Name = "Participants"
"#,
    },
    Example {
        geometry: Geom::Tick,
        about: "a short vertical mark at each row",
        also: "",
        text: r#"Plot "Doses taken"
    X axis = continuous(label = "Time", unit = "h")
    Y axis = discrete(label = "Participant", levels = from table)

Table doses
    Column hour        = number(0, 12, 24, 0, 24)
    Column participant = text("P01", "P01", "P01", "P02", "P02")

Layer doses from doses
    Geometry = tick
    X = hour
    Y = participant
    Role = dose
    Name = "Dose"
"#,
    },
    Example {
        geometry: Geom::Ribbon,
        about: "a band between two values along x",
        also: "`Interval` and `Qualification`",
        text: r#"Plot "P01 and the cohort"
    Analysis = "Oral study"
    X axis = continuous(label = "Time after dose", unit = "h")
    Y axis = continuous(label = "Concentration", unit = "mg/L")

Table visits
    Column hour = number(0.5, 1, 2)
    Column p10  = number(1.1, 1.6, 1.9)
    Column p90  = number(2.4, 3.1, 3.3)

Layer range from visits
    Geometry = ribbon
    X = hour
    Ymin = p10
    Ymax = p90
    Role = distribution
    Name = "10th to 90th percentile"
    Opacity = 0.23
    Interval = "Central 80% of observed concentrations by visit"
    Source = "Empirical percentiles"
    Level = 0.8
    Scale = natural
    Qualification = not stated
"#,
    },
    Example {
        geometry: Geom::ErrorBar,
        about: "whiskers alone",
        also: "needs `Ymin` and `Ymax` with `X`, or `Xmin` and `Xmax` with `Y`, and `Interval` and `Qualification`",
        text: r#"Plot "Ratio of exposures"
    X axis = continuous(label = "Ratio to reference", transform = log10)
    Y axis = discrete(label = "Measure", levels = from table)

Table ratios
    Column measure = text("AUC", "Cmax")
    Column ratio   = number(1.02, 0.95)
    Column low     = number(0.94, 0.84)
    Column high    = number(1.11, 1.07)

Layer intervals from ratios
    Geometry = error bar
    Y = measure
    Xmin = low
    Xmax = high
    Role = estimate
    Name = "90% confidence interval"
    Interval = "90% confidence interval of the geometric mean ratio"
    Level = 0.9
    Scale = log
    Qualification = unqualified("two participants were excluded")

Layer ratios from ratios
    Geometry = point
    X = ratio
    Y = measure
    Role = estimate
    Name = "Ratio"
"#,
    },
    Example {
        geometry: Geom::Area { baseline: 0.0 },
        about: "a region filled from `baseline`, 0 where it is not given, to each value",
        also: "",
        text: r#"Plot "Distribution of clearance"
    X axis = continuous(label = "Clearance", unit = "L/h")
    Y axis = continuous(label = "Density")

Table density
    Column clearance = number(2, 3, 4, 5, 6)
    Column density   = number(0, 0.25, 0.5, 0.25, 0)

Layer density from density
    Geometry = area
    X = clearance
    Y = density
    Role = distribution
    Name = "Simulated participants"
"#,
    },
    Example {
        geometry: Geom::Rect,
        about: "a rectangle for each row",
        also: "",
        text: r#"Plot "Ages at entry"
    X axis = continuous(label = "Age", unit = "year")
    Y axis = continuous(label = "Participants")

Table bins
    Column from  = number(20, 30, 40)
    Column to    = number(30, 40, 50)
    Column zero  = number(0, 0, 0)
    Column count = number(7, 15, 8)

Layer bins from bins
    Geometry = rect
    Xmin = from
    Xmax = to
    Ymin = zero
    Ymax = count
    Role = observed statistic
    Name = "Participants"
"#,
    },
    Example {
        geometry: Geom::Segment,
        about: "a straight line for each row from one place to another",
        also: "",
        text: r#"Plot "Change from baseline"
    X axis = continuous(label = "Week")
    Y axis = continuous(label = "Score")

Table changes
    Column week  = number(0, 0)
    Column score = number(21, 18)
    Column last  = number(12, 12)
    Column final = number(14, 17)

Layer changes from changes
    Geometry = segment
    X = week
    Y = score
    Xend = last
    Yend = final
    Role = observed
    Name = "One participant"
"#,
    },
    Example {
        geometry: Geom::Text,
        about: "a text at each row",
        also: "",
        text: r#"Plot "Participants to look at"
    X axis = continuous(label = "Predicted", unit = "mg/L")
    Y axis = continuous(label = "Observed", unit = "mg/L")

Table far
    Column predicted = number(1.2, 3.4)
    Column observed  = number(2.6, 1.9)
    Column who       = text("P07", "P21")

Layer names from far
    Geometry = text
    X = predicted
    Y = observed
    Label = who
    Role = observed
    Name = "Participant"
"#,
    },
    Example {
        geometry: Geom::Reference { line: ReferenceLine::Identity },
        about: "a line or band across the panel: `identity`, `horizontal(y = N)`, `vertical(x = N)`, `line(intercept = N, slope = N)` or `vertical_band(from = N, to = N)`",
        also: "reads no table and no column",
        text: r#"Plot "Observed and predicted"
    X axis = continuous(label = "Predicted", unit = "mg/L")
    Y axis = continuous(label = "Observed", unit = "mg/L")
    Aspect = equal

Table records
    Column predicted = number(1, 2, 3)
    Column observed  = number(1.1, 1.8, 3.2)

Layer agreement
    Geometry = reference(line = identity)
    Role = reference
    Name = "Equal"

Layer records from records
    Geometry = point
    X = predicted
    Y = observed
    Role = observed
    Name = "Record"
"#,
    },
    Example {
        geometry: Geom::Polygon,
        about: "a closed region through the rows in their order, one for each value of `Group`",
        also: "",
        text: r#"Plot "Region of the design"
    X axis = continuous(label = "First sample", unit = "h")
    Y axis = continuous(label = "Last sample", unit = "h")

Table corners
    Column first = number(0.5, 2, 2, 0.5)
    Column last  = number(8, 8, 24, 20)

Layer region from corners
    Geometry = polygon
    X = first
    Y = last
    Role = distribution
    Name = "Designs considered"
    Opacity = 0.3
"#,
    },
    Example {
        geometry: Geom::Field { interpolation: FieldInterpolation::BilinearV1, strip_height: 2.0 },
        about: "colour over a complete grid, one row for each of its corners",
        also: "the figure's `Fill` scale",
        text: r#"Plot "Objective around the estimate"
    X axis = continuous(label = "Clearance", unit = "L/h")
    Y axis = continuous(label = "Volume", unit = "L")
    Fill = continuous(label = "Increase", palette = sequential)

Table grid
    Column clearance = number(4, 5, 6, 4, 5, 6)
    Column volume    = number(30, 30, 30, 40, 40, 40)
    Column increase  = number(3.1, 0.4, 2.2, 2.6, 0, 1.9)

Layer objective from grid
    Geometry = field(interpolation = bilinear_v1, strip_height = 2)
    X = clearance
    Y = volume
    Fill = increase
    Role = other
    Name = "Increase in the objective"
"#,
    },
    Example {
        geometry: Geom::Vector,
        about: "an arrow for each row",
        also: "`U` and `V`, or `Xend` and `Yend` for a displacement, and the row `Vector`",
        text: r#"Plot "Steps of a search"
    X axis = continuous(label = "Clearance", unit = "L/h")
    Y axis = continuous(label = "Volume", unit = "L")

Table steps
    Column clearance = number(3, 4.2)
    Column volume    = number(50, 44)
    Column to_cl     = number(4.2, 4.9)
    Column to_v      = number(44, 41)

Layer steps from steps
    Geometry = vector
    X = clearance
    Y = volume
    Xend = to_cl
    Yend = to_v
    Role = iteration
    Name = "Accepted step"
    Vector = {kind = displacement, sense = signed, quantity = "accepted step",
        chart = "natural", axes = ["clearance", "volume"], restriction = full_chart,
        qualification = not_stated,
        display = {length = signed_raw(scale = 1), head = arrow, head_px = 8,
        geometry = arrow_v1}}
"#,
    },
    Example {
        geometry: Geom::Surface,
        about: "a height over a complete grid, one row for each of its corners",
        also: "the figure's `Z axis` and `Scene`",
        text: r#"Plot "Objective as a surface"
    X axis = continuous(label = "Clearance", unit = "L/h")
    Y axis = continuous(label = "Volume", unit = "L")
    Z axis = continuous(label = "Increase")
    Fill = continuous(label = "Increase", palette = sequential)
    Scene = {camera = {azimuth_deg = -60, elevation_deg = 30,
        projection = orthographic}, box_aspect = [1, 1, 0.7], max_cells = 40000}

Table grid
    Column clearance = number(4, 5, 6, 4, 5, 6)
    Column volume    = number(30, 30, 30, 40, 40, 40)
    Column increase  = number(3.1, 0.4, 2.2, 2.6, 0, 1.9)

Layer objective from grid
    Geometry = surface
    X = clearance
    Y = volume
    Z = increase
    Fill = increase
    Role = other
    Name = "Increase in the objective"
"#,
    },
];
