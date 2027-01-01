//! How a build is fitted: the rows of `Fit settings`, and which of several stated values holds.
//!
//! [`SETTINGS`] is every setting a document may give, each beside the `mantra fit` flag it is. It is
//! the one list the reader, the reference page and the resolution use. This crate has no command
//! parser, so a test of `mantra-cli` holds the list to the real flags: their names, words, defaults
//! and whether they repeat.
//!
//! Values are resolved in one order: MANTRA's defaults, the unnamed `Fit settings`, the one named set
//! in force, then what the caller gave by flag. A later value stands instead of an earlier one. It
//! never makes two settings agree that do not: [`resolve`] checks the values that hold.

use schemars::JsonSchema;
use serde::Serialize;

use crate::diagnostic::{Diagnostic, Range};
use crate::vocabulary::{is_plain, nearest, normal, quoted};

/// The common settings alone, whatever set is the default.
pub const DEFAULT_SET: &str = "default";

/// What a setting's value is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Takes {
    /// One of these words.
    Word(&'static [&'static str]),
    /// A whole number, at least this.
    Count(u64),
    /// A number above the first and at most the second.
    Number(f64, f64),
    /// One of these words, or a positive number.
    WordOrNumber(&'static [&'static str]),
    /// Two whole numbers, `20, 5`.
    Counts,
    /// `yes`, which is the flag alone, or `no`, which is its absence.
    Switch,
    /// `yes` or `no`, which the flag takes as `true` or `false`.
    YesNo,
    /// This word is the flag alone, and `default` its absence.
    Only(&'static str),
    /// A positive number for the name in the key. It may be given once for each name.
    ByName,
    /// A file, by its path from the document.
    File,
    /// Files, one a row.
    Files,
}

/// Which part of a run a setting belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Part {
    /// The optimizer and its configuration, which a stage request states whole.
    Configuration,
    /// What is reported about the fit, and how records are read.
    Report,
    /// Numerical policy.
    Runtime,
    /// Where and how wide the work runs, which changes no result.
    Execution,
}

/// One setting.
#[derive(Debug, PartialEq)]
pub struct Setting {
    /// Its row's key.
    pub name: &'static str,
    /// The flag of `mantra fit`, without the dashes.
    pub flag: &'static str,
    pub takes: Takes,
    /// What holds where nothing is given, where that is one value.
    pub default: Option<&'static str>,
    pub part: Part,
}

const fn set(
    name: &'static str,
    flag: &'static str,
    takes: Takes,
    default: &'static str,
    part: Part,
) -> Setting {
    Setting {
        name,
        flag,
        takes,
        default: if default.is_empty() {
            None
        } else {
            Some(default)
        },
        part,
    }
}

const ANY: f64 = f64::INFINITY;
const METHODS: Takes = Takes::Word(&[
    "bdf",
    "auto",
    "tsit45",
    "esdirk34",
    "rodas4",
    "rodas4_jet",
    "tsit45_jet",
    "vern7_jet",
]);

const OPTIMIZERS: &[&str] = &[
    "natural-gradient",
    "fisher",
    "euclidean",
    "bfgs",
    "lbfgs",
    "rbfgs",
    "rtr",
    "riemannian-trust-region",
    "joint-simultaneous",
    "gage",
    "cma-es",
    "multistart",
    "full-fisher-rao-trust-region",
    "iterative-two-stage",
    "saem",
    "importance-sampling",
    "importance-em",
    "variational",
    "nuts",
    "metropolis-gibbs",
    "npag",
    "group-lasso",
    "ess",
];
const OBJECTIVES: &[&str] = &[
    "marginal-integral",
    "first-order-gaussian-continuous",
    "first-order-conditional-gaussian-continuous",
    "prior-moment-gaussian-continuous",
    "iterative-two-stage-gaussian",
    "stochastic-approximation-em",
    "importance-sampling-continuous",
    "importance-sampling-em",
    "gaussian-variational-bound",
    "bayesian-joint-continuous",
    "discrete-mixing-continuous",
];

use Part::{Configuration, Execution, Report, Runtime};
use Takes::{ByName, Count, Counts, File, Files, Number, Only, Switch, Word, WordOrNumber, YesNo};

/// Every setting, in the order of the reference page and of a printed command.
#[rustfmt::skip]
pub static SETTINGS: &[Setting] = &[
    set("Optimizer", "optimizer", Word(OPTIMIZERS), "rtr", Configuration),
    set("Max iterations", "max-iterations", Count(0), "30", Configuration),
    set("Population objective", "population-objective", Word(OBJECTIVES), "marginal-integral", Configuration),
    set("First order information", "first-order-information", Word(&["full", "block-diagonal"]), "", Configuration),
    set("Prior moment nodes", "prior-moment-nodes", Word(&["3", "5"]), "", Configuration),
    set("Quadrature nodes", "agq-nodes", Count(1), "", Configuration),
    set("Quadrature grid factor", "agq-grid-factor", Word(&["lower-cholesky-of-inverse", "inverse-transpose-cholesky"]), "", Configuration),
    set("Quadrature anchor", "agq-anchor", Word(&["conditional-hessian", "prior-floored"]), "", Configuration),
    set("Expected curvature", "expected-curvature", Switch, "no", Configuration),
    set("Entry law", "entry-law", Word(&["entrant_population", "origin_population"]), "", Configuration),
    set("Fixed effect metric", "fixed-effect-metric", Word(&["auto", "eta-zero", "conditional-gauss-newton"]), "auto", Configuration),
    set("Latent coordinates", "latent-coordinates", Word(&["centered", "non-centered"]), "centered", Configuration),
    set("Inner treatment", "inner-treatment", Word(&["cold-start", "warm-start", "warm-start-with-predictor", "inexact-inner"]), "", Configuration),
    set("Inexact inner max iterations", "inexact-inner-max-iterations", Count(0), "", Configuration),
    set("Occasion metric", "occasion-metric", Word(&["block-diagonal", "dense"]), "", Configuration),
    set("Occasion log determinant", "occasion-logdet", Word(&["linearized-finite-difference", "exact"]), "", Configuration),
    set("Log determinant step", "logdet-finite-difference-step", Number(0.0, ANY), "", Configuration),
    set("Trust region step", "trust-region-step", Word(&["riemannian", "conventional"]), "riemannian", Configuration),
    set("Block schedule", "block-schedule", Counts, "", Configuration),
    set("Plateau objective", "plateau-objective", Word(&["historical", "absolute", "relative"]), "historical", Configuration),
    set("Plateau step gate", "plateau-step-gate", WordOrNumber(&["historical", "none"]), "historical", Configuration),
    set("Acceptance ratio", "acceptance-ratio", Number(0.0, ANY), "", Configuration),
    set("Smallest radius", "radius-min", Number(0.0, ANY), "", Configuration),
    set("Largest radius", "radius-max", Number(0.0, ANY), "", Configuration),
    set("Armijo c1", "armijo-c1", Number(0.0, ANY), "", Configuration),
    set("Armijo backtrack", "armijo-backtrack", Number(0.0, ANY), "", Configuration),
    set("Armijo max trials", "armijo-max-trials", Count(1), "", Configuration),
    set("Conditional Hessian stop below", "conditional-hessian-stop-below", Number(f64::NEG_INFINITY, ANY), "", Configuration),
    set("Conditional Hessian flag below", "conditional-hessian-flag-below", Number(f64::NEG_INFINITY, ANY), "", Configuration),
    set("Covariance pivot floor", "covariance-pivot-floor", Number(0.0, ANY), "", Configuration),
    set("Allow fewer subjects than Omega coordinates", "allow-fewer-subjects-than-omega-coordinates", Switch, "no", Configuration),
    set("Saddle policy", "saddle-policy", Word(&["off", "audit", "escape"]), "", Configuration),
    set("Saddle metric", "saddle-metric", Word(&["unit-reference", "information"]), "", Configuration),
    set("Saddle scale", "saddle-scale", ByName, "", Configuration),
    set("Saddle max resets", "saddle-max-resets", Count(0), "", Configuration),
    set("Saddle gradient tolerance", "saddle-gradient-tolerance", Number(0.0, ANY), "", Configuration),
    set("Saddle curvature tolerance", "saddle-curvature-tolerance", Number(0.0, ANY), "", Configuration),
    set("Saddle radius", "saddle-radius", Number(0.0, ANY), "", Configuration),
    set("Saddle smallest radius", "saddle-min-radius", Number(0.0, ANY), "", Configuration),
    set("Saddle max trials", "saddle-max-trials", Count(0), "", Configuration),
    set("Variational step check", "variational-step-check", Word(&["same-draws", "next-draws"]), "", Configuration),
    set("Search request", "search-request", File, "", Configuration),
    set("Trust region bounds", "trust-region-bounds", File, "", Configuration),
    set("Group LASSO request", "group-lasso-request", File, "", Configuration),
    set("Fisher Rao request", "fisher-rao-request", File, "", Configuration),
    set("Iterative two stage request", "its-request", File, "", Configuration),
    set("SAEM request", "saem-request", File, "", Configuration),
    set("Importance sampling request", "importance-request", File, "", Configuration),
    set("Importance EM request", "importance-em-request", File, "", Configuration),
    set("Variational request", "variational-request", File, "", Configuration),
    set("Sampling request", "sampling-request", File, "", Configuration),
    set("Support request", "support-request", File, "", Configuration),
    set("Segmentation request", "segmentation-request", File, "", Configuration),
    set("Stage request", "stage-request", File, "", Report),
    set("Uncertainty", "no-uncertainty", Only("none"), "default", Report),
    set("Uncertainty request", "uncertainty-request", File, "", Report),
    set("Uncertainty draws", "uncertainty-draws", Count(1), "", Report),
    set("Uncertainty objective changes", "uncertainty-d-ofv", Switch, "no", Report),
    set("Output trace request", "output-trace-request", Files, "", Report),
    set("Exclude zero variance records", "exclude-zero-variance-records", Switch, "no", Report),
    set("ODE solver", "ode-solver", Word(&["declared", "per_fit"]), "declared", Runtime),
    set("ODE value solver", "generic-ode-solver-value-only", METHODS, "bdf", Runtime),
    set("ODE first order solver", "generic-ode-solver-first-order", METHODS, "bdf", Runtime),
    set("ODE second order solver", "generic-ode-solver-second-order", METHODS, "auto", Runtime),
    set("ODE higher order solver", "generic-ode-solver-higher-order", METHODS, "bdf", Runtime),
    set("ODE backend", "generic-ode-backend", Word(&["auto", "integrator", "affine_split"]), "auto", Runtime),
    set("ODE linear solver", "generic-ode-linear-solver", Word(&["dense", "sparse", "auto"]), "dense", Runtime),
    set("ODE relative tolerance", "generic-ode-rtol", Number(0.0, 1e-2), "1e-8", Runtime),
    set("ODE absolute tolerance", "generic-ode-atol", Number(0.0, ANY), "1e-10", Runtime),
    set("ODE derivative tolerance factor", "generic-ode-deriv-atol-factor", Number(0.0, ANY), "1e2", Runtime),
    set("ODE state tolerance", "generic-ode-state-atol", ByName, "", Runtime),
    set("ODE step budget", "generic-ode-step-budget", Count(1), "5000", Runtime),
    set("ODE sensitivity error control", "generic-ode-sensitivity-error-control", Word(&["included", "excluded"]), "included", Runtime),
    set("ODE gradient", "ode-gradient", Word(&["forward", "checkpointed_adjoint", "contracted_adjoint"]), "forward", Runtime),
    set("Guard margin", "guard-margin", Number(0.0, 1e-2), "1e-6", Runtime),
    set("Algebraic pivot floor", "algebraic-pivot-floor", Number(0.0, 1.0), "1e-6", Runtime),
    set("Eta optimizer", "eta-optimizer", Word(&["damped-newton", "fisher-scoring", "trust-region"]), "damped-newton", Runtime),
    set("Eta predictor", "eta-predictor", Word(&["off", "accepted-step", "accepted-step-and-line-search"]), "off", Runtime),
    set("Unidentifiable eta policy", "unidentifiable-eta-policy", Word(&["ignore", "shrink-to-prior-mean", "strict-error"]), "ignore", Runtime),
    set("Identifiability threshold", "identifiability-threshold", Number(0.0, ANY), "0.01", Runtime),
    set("Laplace gradient backend", "laplace-gradient-backend", Word(&["auto", "full-implicit-closure", "implicit-adjoint"]), "auto", Runtime),
    set("Trust region curvature", "rtr-curvature", Word(&["exact", "adaptive"]), "exact", Runtime),
    set("Joint pass", "joint-pass", Word(&["auto", "direct", "factored"]), "auto", Runtime),
    set("Numerical mode", "numerical-mode", Word(&["strict", "relaxed"]), "strict", Runtime),
    set("Process noise information", "sde-information-route", Word(&["sensitivity-filter", "joint-covariance"]), "sensitivity-filter", Runtime),
    set("Max quadrature points", "max-quadrature-points", Count(1), "", Runtime),
    set("Capture failures", "capture-failures", Switch, "no", Runtime),
    set("Retry captured subjects", "retry-captured-subjects", YesNo, "yes", Runtime),
    set("Threads", "threads", Count(1), "", Execution),
    set("Lanes", "lanes", Count(1), "", Execution),
    set("Device", "device", Word(&["off", "cuda"]), "off", Execution),
];

/// The flags of `mantra fit` that are no setting, each with where it belongs.
pub const NOT_SETTINGS: &[(&str, &str)] = &[
    ("held-request", "the `Held parameters` section writes it"),
    (
        "population-prior",
        "the `Population prior` section writes it",
    ),
    ("model-source", "the `Expand model` section reads it"),
    ("build-record", "`mantra dsl fit` gives it"),
    ("keep-source", "it is what one run keeps in its bundle"),
    (
        "no-retry-captured-subjects",
        "`Retry captured subjects = no` says it",
    ),
    ("latent-seed", "it reads another run's result"),
    ("resume", "it goes on from another run's checkpoint"),
    ("checkpoint-every", "it is about one run's own files"),
    ("search-project", "it is where one run keeps its records"),
    ("output", "it is where one run writes"),
    ("bundle", "it is where one run writes"),
    (
        "overwrite",
        "leave to replace files is given on the command line alone",
    ),
    ("solver-telemetry", "it is where one run writes"),
    ("progress", "it is how one run is shown"),
    ("verbosity", "it is how one run is shown"),
    ("quiet", "it is how one run is shown"),
    ("verbose", "it is how one run is shown"),
    ("progress-interval", "it is how one run is shown"),
    ("progress-format", "it is how one run is shown"),
    ("progress-destination", "it is how one run is shown"),
    ("progress-file", "it is how one run is shown"),
    ("color", "it is how one run is shown"),
    ("status-snapshot", "it is how one run is shown"),
];

impl Setting {
    /// The setting a flag is, by its name without the dashes.
    pub fn of_flag(flag: &str) -> Option<&'static Setting> {
        SETTINGS.iter().find(|s| s.flag == flag)
    }

    /// Whether it may be given more than once at one level.
    pub fn repeats(&self) -> bool {
        matches!(self.takes, ByName | Files)
    }

    /// What its value may be, in words.
    pub fn choices(&self) -> String {
        let list = |words: &[&str]| words.join(" / ");
        match self.takes {
            Word(words) => list(words),
            Count(least) => format!("a whole number, {least} or more"),
            Number(low, high) => match (low.is_finite(), high.is_finite()) {
                (true, true) => format!("a number above {low} and at most {high}"),
                (true, false) => format!("a number above {low}"),
                _ => "a number".into(),
            },
            WordOrNumber(words) => format!("{} / a positive number", list(words)),
            Counts => "two whole numbers, `A, B`".into(),
            Switch | YesNo => "yes / no".into(),
            Only(word) => format!("{word} / default"),
            ByName => "a positive number".into(),
            File | Files => "\"PATH\", from the document".into(),
        }
    }

    /// The setting a row's key names, with the name inside the key where it takes one.
    fn of_key(key: &str) -> Option<(&'static Setting, Option<String>)> {
        let given = normal(key);
        if let Some(found) = SETTINGS.iter().find(|s| normal(s.name) == given) {
            return Some((found, None));
        }
        SETTINGS.iter().filter(|s| s.takes == ByName).find_map(|s| {
            let words = s.name.split_whitespace().count();
            let mut rest = key.trim();
            let mut head = Vec::new();
            for _ in 0..words {
                let (word, left) = rest.split_once(char::is_whitespace)?;
                head.push(word);
                rest = left.trim_start();
            }
            (normal(&head.join(" ")) == normal(s.name) && !rest.is_empty())
                .then(|| (s, Some(unquoted(rest))))
        })
    }

    /// Reads `text` as this setting's value: what the flag takes, and the value as it is shown.
    /// `None` for the flag is its absence.
    fn read(&self, text: &str) -> Result<(Option<String>, String), String> {
        let refused = || Err(format!("`{}` takes {}", self.name, self.choices()));
        let word = |words: &[&'static str]| {
            let same = |w: &&&str| **w == text || normal(w) == normal(text);
            words.iter().find(same).copied()
        };
        let number = || text.parse::<f64>().ok().filter(|x| x.is_finite());
        let whole = |t: &str| t.trim().parse::<u64>().ok();
        let yes = match normal(text).as_str() {
            "yes" => Some(true),
            "no" => Some(false),
            _ => None,
        };
        let plain = |value: &str| Ok((Some(value.to_string()), value.to_string()));
        match self.takes {
            Word(words) => word(words).map_or_else(refused, plain),
            Count(least) => match whole(text) {
                Some(n) if n >= least => plain(text),
                _ => refused(),
            },
            Number(low, high) => match number() {
                Some(x) if x > low && x <= high => plain(text),
                _ => refused(),
            },
            WordOrNumber(words) => match (word(words), number()) {
                (Some(word), _) => plain(word),
                (None, Some(x)) if x > 0.0 => plain(text),
                _ => refused(),
            },
            Counts => match text.split_once(',').map(|(a, b)| (whole(a), whole(b))) {
                Some((Some(a), Some(b))) => Ok((Some(format!("{a},{b}")), format!("{a}, {b}"))),
                _ => refused(),
            },
            Switch => match yes {
                Some(true) => Ok((Some(String::new()), "yes".into())),
                Some(false) => Ok((None, "no".into())),
                None => refused(),
            },
            YesNo => match yes {
                Some(yes) => Ok((Some(yes.to_string()), if yes { "yes" } else { "no" }.into())),
                None => refused(),
            },
            Only(only) => match normal(text) {
                t if t == only => Ok((Some(String::new()), only.into())),
                t if t == DEFAULT_SET => Ok((None, t)),
                _ => refused(),
            },
            ByName => match number() {
                Some(x) if x > 0.0 => plain(text),
                _ => refused(),
            },
            File | Files => match serde_json::from_str::<String>(text) {
                Ok(path) if !path.is_empty() => plain(&path),
                _ => Err(format!("`{}` takes a path in quotes", self.name)),
            },
        }
    }

    /// Whether the flag stands alone, with no value after it.
    fn is_bare(&self) -> bool {
        matches!(self.takes, Switch | Only(_))
    }

    /// What is shown for a value a flag was given.
    fn shown(&self, value: &str) -> String {
        match self.takes {
            Switch => "yes".into(),
            Only(word) => word.into(),
            YesNo => if value == "true" { "yes" } else { "no" }.into(),
            _ => value.into(),
        }
    }
}

fn unquoted(text: &str) -> String {
    serde_json::from_str(text).unwrap_or_else(|_| text.to_string())
}

/// One row of a `Fit settings` section.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Given {
    pub setting: &'static Setting,
    /// What the flag takes, `NAME=VALUE` where the key has a name; `None` for its absence.
    pub value: Option<String>,
    pub shown: String,
    pub range: Range,
}

/// Reads one row, or says why it is no setting: the message, whether it is the key that is wrong,
/// and what may have been meant.
pub(crate) fn read_row(
    key: &str,
    value: Option<&str>,
    range: Range,
) -> Result<Given, (String, bool, Vec<String>)> {
    let Some((setting, name)) = Setting::of_key(key) else {
        let flag = key.trim().trim_start_matches("--");
        if let Some(named) = Setting::of_flag(flag) {
            let message = format!("write the setting by its name, `{}`", named.name);
            return Err((message, true, vec![named.name.into()]));
        }
        if let Some((_, why)) = NOT_SETTINGS.iter().find(|(f, _)| normal(f) == normal(flag)) {
            return Err((format!("this is no setting: {why}"), true, Vec::new()));
        }
        let near = nearest(key, SETTINGS.iter().map(|s| s.name));
        return Err((format!("there is no setting `{}`", key.trim()), true, near));
    };
    if setting.takes == ByName && name.is_none() {
        let message = format!("`{} NAME` says which one it is for", setting.name);
        return Err((message, true, Vec::new()));
    }
    let text = value.map(str::trim).unwrap_or_default();
    let (value, shown) = setting.read(text).map_err(|message| {
        let near = match setting.takes {
            Word(words) => nearest(text, words.to_vec()),
            _ => Vec::new(),
        };
        (message, false, near)
    })?;
    Ok(match name {
        Some(name) => Given {
            setting,
            value: value.map(|v| format!("{name}={v}")),
            shown: format!("{name} = {shown}"),
            range,
        },
        None => Given {
            setting,
            value,
            shown,
            range,
        },
    })
}

/// A flag the caller gave, with the values it was given in order. It stands over the document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Override {
    pub flag: String,
    pub values: Vec<String>,
}

/// Where a value that holds came from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case", tag = "from", content = "set")]
pub enum Source {
    /// MANTRA's own.
    Default,
    /// The unnamed `Fit settings`.
    Common,
    /// The named set in force.
    Set(String),
    /// The command line.
    CommandLine,
}

impl Source {
    pub fn words(&self) -> String {
        match self {
            Self::Default => "MANTRA's default".into(),
            Self::Common => "common settings".into(),
            Self::Set(name) => name.clone(),
            Self::CommandLine => "command line".into(),
        }
    }
}

/// One setting with the value that holds.
#[derive(Debug, Clone, PartialEq, Serialize, JsonSchema)]
pub struct Effective {
    pub setting: &'static str,
    pub flag: &'static str,
    /// As a document writes it. A setting given more than once has each.
    pub value: Vec<String>,
    #[serde(flatten)]
    pub source: Source,
    /// What the level below gave where this one stands over it, with who gave it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instead_of: Option<(Vec<String>, String)>,
    /// What the flag is given: one entry for each time it is written, empty where it stands alone.
    #[serde(skip)]
    pub arguments: Vec<String>,
    /// Whether the arguments are paths from the document, not from where the program runs.
    #[serde(skip)]
    pub from_document: bool,
    #[serde(skip)]
    pub range: Option<Range>,
}

impl Effective {
    pub fn definition(&self) -> &'static Setting {
        Setting::of_flag(self.flag).expect("a setting in force is in the table")
    }

    /// The words of a command that say it, each path first passed through `place`.
    pub fn words(&self, place: impl Fn(&str) -> String) -> Vec<String> {
        let setting = self.definition();
        let mut out = Vec::new();
        for value in &self.arguments {
            out.push(format!("--{}", self.flag));
            if setting.is_bare() {
                continue;
            }
            let is_path = self.from_document && matches!(setting.takes, File | Files);
            out.push(if is_path { place(value) } else { value.clone() });
        }
        out
    }
}

/// The values that hold: `common` under `set` under `flags`, in the order of [`SETTINGS`], those
/// left at MANTRA's default left out. Settings that cannot stand together are refused.
pub(crate) fn resolve(
    common: &[Given],
    set: Option<(&str, &[Given])>,
    flags: &[Override],
) -> Result<Vec<Effective>, Vec<Diagnostic>> {
    let mut out = Vec::new();
    for setting in SETTINGS {
        let of = |rows: &[Given], source: Source| -> Option<Effective> {
            let rows: Vec<&Given> = rows.iter().filter(|g| g.setting == setting).collect();
            let first = rows.first()?;
            Some(Effective {
                setting: setting.name,
                flag: setting.flag,
                value: rows.iter().map(|g| g.shown.clone()).collect(),
                source,
                instead_of: None,
                arguments: rows.iter().filter_map(|g| g.value.clone()).collect(),
                from_document: true,
                range: Some(first.range),
            })
        };
        let common = of(common, Source::Common);
        let was = |e: &Option<Effective>| e.as_ref().map(|e| (e.value.clone(), e.source.words()));
        let named = set.and_then(|(name, rows)| of(rows, Source::Set(name.into())));
        let written = match named {
            Some(named) => Some(Effective {
                instead_of: was(&common),
                ..named
            }),
            None => common,
        };
        let given = flags.iter().find(|f| f.flag == setting.flag);
        let over = given.map(|f| Effective {
            setting: setting.name,
            flag: setting.flag,
            value: f.values.iter().map(|v| setting.shown(v)).collect(),
            source: Source::CommandLine,
            instead_of: was(&written),
            arguments: f.values.clone(),
            from_document: false,
            range: None,
        });
        out.extend(over.or(written));
    }
    let found = conflicts(&out);
    if found.is_empty() {
        Ok(out)
    } else {
        Err(found)
    }
}

/// The settings that hold and cannot stand together, each at the row at fault where it has one.
fn conflicts(held: &[Effective]) -> Vec<Diagnostic> {
    let of = |flag: &str| {
        let mut set = held.iter().filter(|e| !e.arguments.is_empty());
        set.find(|e| e.flag == flag)
    };
    let mut found = Vec::new();
    let mut clash = |a: &Effective, b: &Effective, why: &str| {
        let named = |e: &Effective| {
            let value = e.value.join("; ");
            format!("`{} = {value}` ({})", e.setting, e.source.words())
        };
        let (at, other) = match (a.range, b.range) {
            (Some(x), Some(y)) if y.start < x.start => (a, b),
            (_, Some(_)) => (b, a),
            _ => (a, b),
        };
        let message = format!("{} and {} {why}", named(a), named(b));
        let range = at.range.unwrap_or(Range::new(0, 0));
        let mut diagnostic = Diagnostic::error("settings", range, message);
        if let Some(there) = other.range.filter(|r| *r != range) {
            diagnostic = diagnostic.related(there, "the other is here");
        }
        found.push(diagnostic);
    };
    if let Some(per_fit) = of("ode-solver").filter(|e| e.arguments == ["per_fit"]) {
        for named in held
            .iter()
            .filter(|e| e.flag.starts_with("generic-ode-solver-"))
        {
            let why = "cannot both hold: `per_fit` leaves the solver to the fit, and the other \
                       names one";
            clash(per_fit, named, why);
        }
    }
    if let Some(none) = of("no-uncertainty") {
        for flag in [
            "uncertainty-request",
            "uncertainty-draws",
            "uncertainty-d-ofv",
        ] {
            if let Some(asked) = of(flag) {
                clash(
                    none,
                    asked,
                    "cannot both hold: one asks for what the other leaves out",
                );
            }
        }
    }
    if let Some(curvature) = of("expected-curvature") {
        for flag in ["agq-nodes", "agq-grid-factor", "agq-anchor"] {
            if let Some(other) = of(flag) {
                clash(curvature, other, "name two different objectives");
            }
        }
    }
    if let Some(stage) = of("stage-request") {
        for own in held {
            let setting = own.definition();
            let is_default = setting.default.is_some_and(|d| own.value == [d]);
            if setting.part == Configuration && !own.arguments.is_empty() && !is_default {
                clash(
                    stage,
                    own,
                    "cannot both hold: a stage request states the optimizer and its whole \
                     configuration",
                );
            }
        }
    }
    for (needs, needed) in [
        ("variational-step-check", "variational-request"),
        ("agq-grid-factor", "agq-nodes"),
        ("agq-anchor", "agq-nodes"),
    ] {
        if let (Some(one), None) = (of(needs), of(needed)) {
            let other = Setting::of_flag(needed).map_or(needed, |s| s.name);
            let range = one.range.unwrap_or(Range::new(0, 0));
            found.push(Diagnostic::error(
                "settings",
                range,
                format!("`{}` goes with `{other}`, which is not given", one.setting),
            ));
        }
    }
    found
}

/// A setting as a row of a document, from what a flag was given. The path of a file is written as
/// `path` gives it.
pub(crate) fn row(setting: &Setting, value: &str, path: impl Fn(&str) -> String) -> String {
    match setting.takes {
        ByName => {
            let (name, value) = value.split_once('=').unwrap_or((value, ""));
            let name = name.trim();
            let name = if is_plain(name) {
                name.into()
            } else {
                quoted(name)
            };
            format!("{} {name} = {}", setting.name, value.trim())
        }
        File | Files => format!("{} = {}", setting.name, serde_json::json!(path(value))),
        Counts => format!("{} = {}", setting.name, value.replace(',', ", ")),
        _ => format!("{} = {}", setting.name, setting.shown(value)),
    }
}
