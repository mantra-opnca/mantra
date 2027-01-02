//! The sections beside the model: which of them a build takes, what it makes of them, and what is
//! said where they do not go together.

use std::cell::RefCell;
use std::path::Path;

use mantra_authoring::{apply_operations, Gate, TransformOperation};
use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
use mantra_model::{load_model_package, ModelPackage};
use mantra_model_text::{
    analyze, export, format, AfterFit, Argument, BuildRefusal, BuildRequest, Built, CheckReport,
    CheckStatus, ChosenBy, Construction, Diagnostic, EventsFrom, Expansion, FigureFrom, Host,
    OfFit, Override, SetChosenBy, Severity, Source,
};
use mantra_types::SemanticId;
use serde_json::{json, Value};

fn oral() -> ModelPackage {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/models/one-compartment-oral/model.json");
    let bytes = std::fs::read(path).unwrap();
    load_model_package(&bytes).unwrap().package
}

/// The oral example as text with `rest` after it.
fn with(rest: &str) -> String {
    format!("{}\n{rest}", export(&oral()).unwrap())
}

/// A program that runs what the language does not own, and keeps what it was asked.
#[derive(Default)]
struct Stub {
    events: bool,
    asked: RefCell<Vec<String>>,
    frem_requests: RefCell<Vec<Value>>,
    /// The package a source pins.
    pinned: Option<ModelPackage>,
}

impl Host for Stub {
    fn prior(
        &self,
        _: &ModelPackage,
        _: Option<&HeldParameterRequest>,
        document: &Value,
    ) -> Result<Value, String> {
        self.asked.borrow_mut().push("prior".into());
        let mut factors = document["factors"].as_array().into_iter().flatten();
        match factors.find(|f| f["family"]["mean"] == 666) {
            Some(_) => Err("no such mean".into()),
            None => Ok(document.clone()),
        }
    }

    fn expand(&self, path: &str) -> Result<Expansion, String> {
        self.asked.borrow_mut().push(format!("expand {path}"));
        let base = self.pinned.clone().ok_or("no such source")?;
        let mut package = base.clone();
        package.scientific_model.id = SemanticId("expanded".into());
        Ok(Expansion {
            base,
            package,
            report: json!({"calls": []}),
        })
    }

    fn has_events(&self) -> bool {
        self.events
    }

    fn construct_frem(
        &self,
        package: &ModelPackage,
        request: &Value,
        events: Option<&str>,
    ) -> Result<Construction, String> {
        self.asked.borrow_mut().push(match events {
            Some(path) => format!("frem {path}"),
            None => "frem".into(),
        });
        self.frem_requests.borrow_mut().push(request.clone());
        let mut package = package.clone();
        package.scientific_model.parameters[0].value = 4.5;
        let held = HeldTarget::Parameter {
            id: SemanticId("V".into()),
        };
        Ok(Construction {
            package,
            held: (request["hold_means"] == true).then(|| HeldParameterRequest::new(vec![held])),
            report: json!({"counts": 3}),
        })
    }

    fn after_fit(&self, figure: &AfterFit) -> Result<(), String> {
        match &figure.from {
            FigureFrom::File { path, .. } if path == "gone.mantra" => Err("no such file".into()),
            _ => Ok(()),
        }
    }
}

fn build(text: &str, name: Option<&str>) -> Result<Built, BuildRefusal> {
    analyze(text, 1).build(name, &Stub::default())
}

fn built(text: &str, name: Option<&str>) -> Built {
    build(text, name).unwrap_or_else(|refusal| match refusal {
        BuildRefusal::Selection(message) => panic!("{message}"),
        BuildRefusal::Findings(found) => {
            let shown: Vec<String> = found.iter().map(|d| d.render("document", text)).collect();
            panic!("{}", shown.join("\n"))
        }
    })
}

/// What a check says beside the model: each code with the text it is at.
fn said(text: &str, severity: Severity) -> Vec<(String, &str)> {
    let found = analyze(text, 1).check_builds(&Stub::default());
    let of = |d: Diagnostic| (d.code.clone(), d.range.text(text));
    let kept = found.into_iter().filter(|d| d.severity == severity);
    kept.map(of).collect()
}

fn errors(text: &str) -> Vec<(String, &str)> {
    said(text, Severity::Error)
}

fn finding(text: &str, code: &str) -> Diagnostic {
    let found = analyze(text, 1).check_builds(&Stub::default());
    let all = format!("{found:#?}");
    let one = found.into_iter().find(|d| d.code == code);
    one.unwrap_or_else(|| panic!("no {code} in {all}"))
}

fn held(ids: &[&str]) -> HeldParameterRequest {
    let targets = ids.iter().map(|id| HeldTarget::Parameter {
        id: SemanticId((*id).into()),
    });
    HeldParameterRequest::new(targets.collect())
}

/// The three analyses of one model, after issue #503's allometry example.
const ANALYSES: &str = "\
Held parameters theory
    Parameter = CL
    Parameter = V

Held parameters reference
    Parameter = CL

Population prior volume
    Parameter = V
    Measure = natural
    Distribution = normal
    Mean = 20
    SD = 2

Build standard
    Model = oral-one-compartment
    Held parameters = theory

Build estimate_volume
    Held parameters = reference

Build regularized
    Held parameters = reference
    Population prior = volume
";

#[test]
fn a_build_takes_what_it_names_and_leaves_the_model_as_it_is() {
    let text = with(ANALYSES);
    let base = built(&text, None);
    assert_eq!(
        (base.target.as_str(), base.chosen_by),
        ("base", ChosenBy::Base)
    );
    assert_eq!((base.held, base.prior), (None, None));

    let standard = built(&text, Some("standard"));
    assert_eq!(standard.held, Some(held(&["CL", "V"])));
    let free = built(&text, Some("estimate_volume"));
    assert_eq!(free.held, Some(held(&["CL"])));
    assert_eq!(free.prior, None);
    let regularized = built(&text, Some("regularized"));
    assert_eq!(regularized.held, free.held);
    assert_eq!(
        regularized.prior.unwrap()["factors"],
        json!([{
            "kind": "scalar", "parameter": "V", "measure": "natural",
            "family": {"kind": "normal", "mean": 20, "dispersion": {"sd": 2}},
        }])
    );
    // A change of requests alone is no change of the model.
    let digest = oral().canonical_digest().unwrap();
    for one in [&standard.package, &free.package, &regularized.package] {
        assert_eq!(one.canonical_digest().unwrap(), digest);
    }
    assert_eq!(errors(&text), []);
}

#[test]
fn a_default_is_declared_and_never_the_first_or_the_only_one() {
    let one =
        with("Held parameters x\n    Parameter = CL\n\nBuild only\n    Held parameters = x\n");
    assert_eq!(built(&one, None).target, "base");
    let text = format!("Default build = standard\n\n{}", with(ANALYSES));
    let default = built(&text, None);
    assert_eq!(default.target, "standard");
    assert_eq!(default.chosen_by, ChosenBy::Default);
    // `base` is still there under its name.
    assert_eq!(built(&text, Some("base")).held, None);

    let unknown = text.replacen("= standard", "= standart", 1);
    let wrong = finding(&unknown, "unknown_build");
    assert_eq!(wrong.range.text(&unknown), "standart");
    assert_eq!(wrong.suggestions[0].replacement, "standard");
    assert!(matches!(
        build(&unknown, None),
        Err(BuildRefusal::Findings(_))
    ));
    // A wrong default stops only the build that would use it.
    assert_eq!(built(&unknown, Some("standard")).target, "standard");

    let twice = format!("Default build = base\n{text}");
    assert_eq!(finding(&twice, "duplicate_field").related.len(), 1);
    assert!(build(&twice, None).is_err());

    let Err(BuildRefusal::Selection(message)) = build(&text, Some("standrd")) else {
        panic!("an unknown name is refused");
    };
    assert_eq!(
        message,
        "there is no build `standrd`; there is base, standard, estimate_volume, regularized"
    );
}

#[test]
fn an_unnamed_request_goes_with_every_build_until_it_is_replaced_on_purpose() {
    let text = with(
        "Held parameters\n    Parameter = V\n\nHeld parameters other\n    Parameter = CL\n\n\
         Build same\n    Population prior = none\n\nBuild none\n    Held parameters = none\n",
    )
    .replace("Build none", "Build dropped");
    assert_eq!(built(&text, None).held, Some(held(&["V"])));
    assert_eq!(built(&text, Some("same")).held, Some(held(&["V"])));
    assert_eq!(built(&text, Some("dropped")).held, None);

    let silent = format!("{text}\nBuild swap\n    Held parameters = other\n");
    let refused = finding(&silent, "inherited");
    assert_eq!(refused.range.text(&silent), "other");
    assert_eq!(refused.related.len(), 1);
    let repair = &refused.suggestions[0];
    assert_eq!(repair.replacement, "other instead of base");
    assert!(build(&silent, Some("swap")).is_err());
    let mut repaired = silent.clone();
    repaired.replace_range(repair.range.start..repair.range.end, &repair.replacement);
    assert_eq!(built(&repaired, Some("swap")).held, Some(held(&["CL"])));

    // Nothing is there to stand instead of.
    let nothing = with(ANALYSES).replace("= theory", "= theory instead of base");
    let refused = finding(&nothing, "inherited");
    assert_eq!(refused.suggestions[0].replacement, "theory");
    let base = with("Build x\n    Held parameters = base\n");
    assert_eq!(errors(&base), [("unknown_section".into(), "base")]);
}

#[test]
fn a_prior_on_a_held_parameter_points_at_all_three_places() {
    let text = with(ANALYSES).replace(
        "    Held parameters = reference\n    Population prior",
        "    Held parameters = theory\n    Population prior",
    );
    let conflict = finding(&text, "held_prior");
    assert_eq!(conflict.range.text(&text), "volume");
    let places: Vec<&str> = conflict
        .related
        .iter()
        .map(|r| r.range.text(&text))
        .collect();
    assert_eq!(places, ["Parameter = V", "V"]);
    assert_eq!(
        conflict.message,
        "`V` is held in this build, so no prior can act on it"
    );
    assert!(build(&text, Some("regularized")).is_err());
    // The other builds are still there to use.
    assert_eq!(
        built(&text, Some("estimate_volume")).held,
        Some(held(&["CL"]))
    );
    let analysis = analyze(&text, 1);
    let report = CheckReport::of("x", &text, &analysis, &Stub::default());
    assert_eq!(report.status, CheckStatus::BuildsHaveErrors);
    assert!(!report.is_good());
    assert!(report.semantic_hash.is_some());
    assert!(report.text().contains("the model compiles, semantic hash"));

    let unnamed = with(
        "Held parameters\n    Parameter = V\n\nPopulation prior\n    Parameter = V\n    \
         Measure = chart\n    Chart = log\n    Distribution = normal\n    Mean = 3\n    SD = 1\n",
    );
    assert_eq!(errors(&unnamed), [("held_prior".into(), "Parameter = V")]);
}

#[test]
fn a_hold_names_effects_and_blocks_by_their_ids_alone() {
    let blocks = "Structure = blocks (ETA_CL, ETA_V), (ETA_KA)";
    let text = with(
        "Held parameters all\n    Block = IIV\n\nHeld parameters some\n    Effects = ETA_CL, ETA_V\n    \
         Parameter = Ka, SIGMA_ADD\n\nHeld parameters one\n    Variance = ETA_KA\n    Covariance = ETA_CL, ETA_V\n\n\
         Held parameters ratio\n    Correlation = ETA_CL, ETA_V\n\n\
         Build a\n    Held parameters = all\n\nBuild b\n    Held parameters = some\n\n\
         Build c\n    Held parameters = one\n\nBuild d\n    Held parameters = ratio\n",
    )
    .replace("Structure = dense", blocks)
    .replace("    covariance ETA_CL, ETA_KA = 0\n    covariance ETA_V, ETA_KA  = 0\n", "");
    let targets = |name| serde_json::to_value(built(&text, Some(name)).held.unwrap().held).unwrap();
    let group = |effects: &[&str]| json!({"kind": "random_effect_group", "block": "IIV", "effects": effects});
    assert_eq!(targets("a"), json!([group(&["ETA_CL", "ETA_V", "ETA_KA"])]));
    assert_eq!(
        targets("b"),
        json!([
            group(&["ETA_CL", "ETA_V"]),
            {"kind": "parameter", "id": "Ka"},
            {"kind": "parameter", "id": "SIGMA_ADD"},
        ])
    );
    let cell = |kind: &str| json!({"kind": kind, "block": "IIV", "effects": ["ETA_CL", "ETA_V"]});
    assert_eq!(
        targets("c"),
        json!([group(&["ETA_KA"]), cell("covariance_cell")])
    );
    assert_eq!(targets("d"), json!([cell("correlation_cell")]));
}

#[test]
fn a_hold_that_cannot_stand_is_reported_at_its_own_row() {
    let one = |row: &str| with(&format!("Held parameters\n    Parameter = CL\n    {row}\n"));
    let text = one("Parameter = VC");
    assert_eq!(errors(&text), [("held".into(), "VC")]);
    // ETA_CL covaries with ETA_V, so its variance alone cannot be held.
    let text = one("Variance = ETA_CL");
    assert_eq!(errors(&text), [("held".into(), "ETA_CL")]);
    let own = finding(&text, "held").message;
    let model = &oral().scientific_model;
    let request = HeldParameterRequest::new(vec![HeldTarget::RandomEffectGroup {
        block: SemanticId("IIV".into()),
        effects: vec![SemanticId("ETA_CL".into())],
    }]);
    let owner = resolve_held_parameters(model, &request).unwrap_err();
    assert_eq!(own, owner.to_string());
    for (row, at) in [
        ("Variance = ETA_Q", "ETA_Q"),
        ("Block = IOV", "IOV"),
        ("Covariance = ETA_CL, ETA_Q", "ETA_CL, ETA_Q"),
    ] {
        let text = one(row);
        assert_eq!(errors(&text), [("held".into(), at)], "{row}");
    }
    // A parameter and an effect are not told apart by how they are spelled.
    let text = one("Parameter = ETA_CL");
    assert_eq!(errors(&text), [("held".into(), "ETA_CL")]);
    let text = one("Covariance = ETA_CL");
    assert_eq!(errors(&text), [("covariance".into(), "ETA_CL")]);
    let named = with("Held parameters x\n    Parameter = NO\n\nBuild b\n    Held parameters = x\n");
    let related = finding(&named, "held").related;
    assert_eq!(related[0].message, "the build `b` selects it");
    // Twice the same is right alone and wrong together, so the section is what is wrong.
    let twice = one("Parameter = CL");
    assert_eq!(errors(&twice), [("held".into(), "Held parameters")]);
}

/// Every law with the factor it is, as `mantra-fit`'s document writes it.
#[test]
fn each_law_of_a_prior_gives_its_factor() {
    let scalar = |family: Value| json!({"kind": "scalar", "parameter": "V", "measure": "natural", "family": family});
    let normal =
        |dispersion: Value| scalar(json!({"kind": "normal", "mean": 1, "dispersion": dispersion}));
    let matrix = json!([[1.0, 0.0], [0.0, 2.0]]);
    let on = "Parameter = V\nMeasure = natural\nDistribution = ";
    let cases = [
        (format!("{on}normal\nMean = 1\nVariance = 4"), normal(json!({"variance": 4}))),
        (format!("{on}normal\nMean = 1\nPrecision = 4"), normal(json!({"precision": 4}))),
        (
            format!("{on}normal\nMean = 1\nHistorical SE = 4"),
            normal(json!({"historical_se": {"value": 4, "as": "prior_sd"}})),
        ),
        (
            format!("{on}normal\nMean = 1\nLower = 0\nUpper = 2\nProbability = 0.9"),
            normal(json!({"interval": {"lower": 0, "upper": 2, "probability": 0.9}})),
        ),
        (
            format!("{on}lognormal\nMu = 0\nSigma = 1"),
            scalar(json!({"kind": "lognormal", "mu": 0, "sigma": 1})),
        ),
        (
            format!("{on}lognormal\nMedian = 3\nGSD = 2"),
            scalar(json!({"kind": "lognormal", "median": 3, "gsd": 2})),
        ),
        (
            format!("{on}student t\nDegrees of freedom = 5\nLocation = 1\nScale = 2"),
            scalar(json!({"kind": "student_t", "nu": 5, "location": 1, "dispersion": {"scale": 2}})),
        ),
        (
            format!("{on}beta\nAlpha = 2\nBeta = 3"),
            scalar(json!({"kind": "beta", "alpha": 2, "beta": 3})),
        ),
        (
            format!("{on}inverse gamma\nAlpha = 2\nBeta = 3"),
            scalar(json!({"kind": "inverse_gamma", "alpha": 2, "beta": 3})),
        ),
        (
            "Parameter = V\nMeasure = chart\nChart = log\nDistribution = normal\nMean = 1\nSD = 2\n\
             Support = truncate to parameter domain"
                .into(),
            json!({
                "kind": "scalar", "parameter": "V", "measure": "chart", "chart": "log",
                "family": {"kind": "normal", "mean": 1, "dispersion": {"sd": 2}},
                "support": "truncate_to_parameter_domain",
            }),
        ),
        (
            "Parameters = CL, V\nMeasure = chart\nCharts = log, log\nDistribution = multivariate normal\n\
             Mean = 1, 2\nCovariance = [[1, 0], [0, 2]]"
                .into(),
            json!({
                "kind": "multivariate_normal", "parameters": ["CL", "V"], "measure": "chart",
                "charts": ["log", "log"], "mean": [1, 2], "covariance": matrix,
            }),
        ),
        (
            "Parameters = CL, V\nMeasure = natural\nDistribution = multivariate normal\n\
             Mean = 1, 2\nPrecision = [[1, 0], [0, 2]]\nPrecision multiplier = 0.5"
                .into(),
            json!({
                "kind": "multivariate_normal", "parameters": ["CL", "V"], "measure": "natural",
                "mean": [1, 2], "precision": matrix, "precision_multiplier": 0.5,
            }),
        ),
        (
            "Effects = ETA_CL, ETA_V\nBlock = IIV\nDistribution = inverse Wishart\nDegrees of freedom = 9\n\
             Mode = [[1, 0], [0, 2]]"
                .into(),
            json!({
                "kind": "inverse_wishart", "effects": ["ETA_CL", "ETA_V"], "block": "IIV",
                "input": {"convention": "mode", "matrix": matrix, "df": 9},
            }),
        ),
        (
            "Effects = ETA_CL, ETA_V\nDistribution = inverse Wishart\nDegrees of freedom = 9\n\
             Omega prior = [[1, 0], [0, 2]]"
                .into(),
            json!({
                "kind": "inverse_wishart", "effects": ["ETA_CL", "ETA_V"],
                "input": {"convention": "nwpri", "omega_p": matrix, "df": 9},
            }),
        ),
        (
            "Parameter = V\nMeasure = natural\nDistribution = flat".into(),
            json!({"kind": "flat", "parameters": ["V"], "measure": "natural"}),
        ),
        (
            "Effects = ETA_CL\nMeasure = natural\nDistribution = flat".into(),
            json!({"kind": "flat", "effects": ["ETA_CL"], "measure": "natural"}),
        ),
        (
            "Concentration = fast 2, slow 3.5\nDistribution = Dirichlet".into(),
            json!({"kind": "dirichlet", "concentration": {"fast": 2, "slow": 3.5}}),
        ),
        (
            "Parameters = T1, T2\nDistribution = ordered normal\nMean = -1, 1\nSD = 2, 3".into(),
            json!({"kind": "ordered_normal", "parameters": ["T1", "T2"], "mean": [-1, 1], "sd": [2, 3]}),
        ),
        (
            "Parameters = T1\nDistribution = ordered normal\nMean = 0\nSD = 2".into(),
            json!({"kind": "ordered_normal", "parameters": ["T1"], "mean": [0], "sd": [2]}),
        ),
        (
            "Effects = L_SEV, L_PAIN\nDistribution = latent loadings\nSD = 1".into(),
            json!({"kind": "latent_loadings", "effects": ["L_SEV", "L_PAIN"], "sd": 1}),
        ),
        (
            "Network = NET\nOutput = h\nDistribution = network roughness\n\
             Line = wt from 40 to 120, 21 points, at age 30, crcl 90\n\
             Line = age from 20 to 80, 5 points\nTau = 0.5\nWeight SD = 2"
                .into(),
            json!({
                "kind": "network_roughness", "network": "NET", "output": "h",
                "lines": [
                    {"input": "wt", "from": 40, "to": 120, "points": 21, "at": {"age": 30, "crcl": 90}},
                    {"input": "age", "from": 20, "to": 80, "points": 5},
                ],
                "tau": 0.5, "weight_sd": 2,
            }),
        ),
        (
            "Group WT = B1, B2\nGroup SEX = B3\nDistribution = regularized horseshoe\n\
             Units = B1 0.5, B3 2\nGlobal = half Cauchy, scale 0.1\n\
             Local = half Student t, degrees of freedom 3, scale 1\n\
             Slab = Student t, degrees of freedom 4, scale 2"
                .into(),
            json!({
                "kind": "regularized_horseshoe",
                "groups": [{"id": "WT", "parameters": ["B1", "B2"]}, {"id": "SEX", "parameters": ["B3"]}],
                "units": {"B1": 0.5, "B3": 2},
                "global": {"kind": "half_cauchy", "scale": 0.1},
                "local": {"kind": "half_student_t", "df": 3, "scale": 1},
                "slab": {"kind": "student_t", "df": 4, "scale": 2},
            }),
        ),
        (
            "Group WT = B1, B2\nGroup WT weight = 1.5\nDistribution = Bayesian group LASSO\n\
             Rate squared = gamma, shape 1, rate 0.001"
                .into(),
            json!({
                "kind": "bayesian_group_lasso",
                "groups": [{"id": "WT", "parameters": ["B1", "B2"], "weight": 1.5}],
                "rate": {"kind": "gamma", "shape": 1, "rate": 0.001},
            }),
        ),
        (
            "Group WT = B1\nDistribution = Bayesian group LASSO\nRate = fixed 2".into(),
            json!({
                "kind": "bayesian_group_lasso", "groups": [{"id": "WT", "parameters": ["B1"]}],
                "rate": {"kind": "fixed", "lambda": 2},
            }),
        ),
        (
            "Group WT = B1\nDistribution = Bayesian group LASSO\nRate = gamma, shape 1, rate 2".into(),
            json!({
                "kind": "bayesian_group_lasso", "groups": [{"id": "WT", "parameters": ["B1"]}],
                "rate": {"kind": "prior", "distribution": {"kind": "gamma", "shape": 1, "rate": 2}},
            }),
        ),
    ];
    let mut whole = String::from("Population prior\n");
    for (rows, _) in &cases {
        whole.push_str(rows);
        whole.push('\n');
    }
    let prior = built(&with(&whole), None).prior.unwrap();
    let factors = prior["factors"].as_array().unwrap();
    assert_eq!(factors.len(), cases.len());
    for (factor, (rows, expected)) in factors.iter().zip(&cases) {
        assert_eq!(factor, expected, "{rows}");
    }
}

#[test]
fn a_prior_that_says_too_little_or_too_much_is_reported_where_it_is() {
    let on = "Parameter = V\nMeasure = natural\nDistribution = ";
    for (rows, code, at, words) in [
        ("Parameter = V\nMeasure = natural".into(), "missing_field", "Parameter = V", "`Distribution`"),
        (
            "Parameter = V\nDistribution = normal\nMean = 1\nSD = 1".into(),
            "missing_field",
            "Parameter = V",
            "`Measure = natural`",
        ),
        (format!("{on}normal\nMean = 1"), "missing_field", "Parameter = V", "`Historical SE`"),
        (format!("{on}normal\nSD = 1"), "missing_field", "Parameter = V", "a normal prior needs `Mean`"),
        (
            format!("{on}normal\nMean = 1\nSD = 1\nVariance = 2"),
            "unknown_field",
            "Variance = 2",
            "`Variance` does not go with",
        ),
        (format!("{on}normal\nMean = 1, 2\nSD = 1"), "unknown_field", "Mean = 1, 2", "one mean"),
        (format!("{on}lognormal\nMu = 1\nGSD = 1"), "missing_field", "Parameter = V", "`Median` and `GSD`"),
        (format!("{on}student t\nDegrees of freedom = 4\nLocation = 1"), "missing_field", "Parameter = V", "`Scale` or `SD`"),
        (format!("{on}flat\nMean = 1"), "unknown_field", "Mean = 1", "a flat prior"),
        (
            "Parameters = CL, V\nMeasure = natural\nDistribution = multivariate normal\nMean = 1, 2".into(),
            "missing_field",
            "Parameters = CL, V",
            "`Covariance` or `Precision`",
        ),
        (
            "Effects = ETA_CL\nDistribution = inverse Wishart\nDegrees of freedom = 4".into(),
            "missing_field",
            "Effects = ETA_CL",
            "an inverse Wishart prior needs `Mode`",
        ),
        (format!("{on}gamma"), "unknown_word", "gamma", "lognormal"),
        (
            "Group WT = V\nDistribution = regularized horseshoe\nGlobal = half normal, scale 1".into(),
            "missing_field",
            "Group WT = V",
            "a regularized horseshoe prior needs `Local`",
        ),
        (
            "Group WT weight = 2\nDistribution = Bayesian group LASSO\nRate = fixed 1".into(),
            "missing_field",
            "Group WT weight = 2",
            "`Group WT = PARAMETERS`",
        ),
        (
            "Effects = L_SEV\nDistribution = latent loadings\nSD = 1, 2".into(),
            "unknown_field",
            "SD = 1, 2",
            "one SD",
        ),
        (format!("{on}normal\nMean = 1\nSD = 1, 2"), "unknown_field", "SD = 1, 2", "one SD"),
        (
            "Concentration = fast 2, slow 3\nMeasure = natural\nDistribution = Dirichlet".into(),
            "unknown_field",
            "Measure = natural",
            "a Dirichlet prior",
        ),
        (format!("{on}normal\nMean = 666\nSD = 1"), "prior", "Parameter = V", "no such mean"),
        (format!("{on}normal\nMean = 1\nMean = 2\nSD = 1"), "duplicate_field", "Mean", "again"),
        (format!("{on}normal\nMeen = 1\nSD = 1"), "unknown_field", "Meen", "no field here"),
    ] {
        // A good factor before it, so the place is the factor's own.
        let text = with(&format!(
            "Population prior\nParameter = CL\nMeasure = natural\nDistribution = flat\n{rows}\n"
        ));
        let found = finding(&text, code);
        assert_eq!(found.range.text(&text), at, "{rows}");
        assert!(found.message.contains(words), "{rows}: {}", found.message);
        assert!(build(&text, None).is_err(), "{rows}");
    }
    for empty in ["Population prior", "Held parameters"] {
        let text = with(&format!("{empty}\n"));
        assert_eq!(errors(&text), [("missing_field".into(), empty)]);
    }
}

#[test]
fn a_hold_is_found_inside_a_shrinkage_priors_groups() {
    let text = with(
        "Held parameters\n    Parameter = V\n\nPopulation prior\n    Group WT = CL, V\n    \
         Distribution = Bayesian group LASSO\n    Rate = fixed 1\n",
    );
    assert_eq!(errors(&text), [("held_prior".into(), "Group WT = CL, V")]);
}

const OCCASIONS: &str = "\
Add lumped occasion variability clearance
    Parameter = CL_i
    Block = IIV
    Variance = 0.05
    Max occasions = 3
    Starts at = each dose
    Before first = reject
    Sharing = independent

Build iov
    Add lumped occasion variability = clearance
";

fn lumped(id: &str) -> TransformOperation {
    serde_json::from_value(json!({
        "kind": "add_iov_lumped", "id": id, "individual_parameter": "CL_i", "block": "IIV",
        "max_groups": 3, "variance": 0.05,
        "rule": {
            "trigger": {"kind": "dose"}, "before_first_boundary": "reject",
            "sharing": {"mode": "independent"},
        },
    }))
    .unwrap()
}

fn operated(operations: &[TransformOperation]) -> ModelPackage {
    let bytes = serde_json::to_vec(&oral()).unwrap();
    let after = apply_operations(&bytes, operations, Gate::Compile).unwrap();
    load_model_package(&after.bytes).unwrap().package
}

#[test]
fn a_recipe_is_the_operation_an_edit_makes_and_says_what_it_made() {
    let text = with(OCCASIONS);
    let iov = built(&text, Some("iov"));
    let direct = operated(&[lumped("clearance")]);
    assert_eq!(
        iov.package.canonical_digest().unwrap(),
        direct.canonical_digest().unwrap()
    );
    let effects = &direct.scientific_model.iov_lumped[0].group_etas;
    let made: Vec<(&str, &str)> = iov
        .created
        .iter()
        .filter(|c| c.class == "random effect")
        .map(|c| (c.id.as_str(), c.role.as_str()))
        .collect();
    assert_eq!(made.len(), 3);
    for (n, (id, role)) in made.iter().enumerate() {
        assert_eq!(*id, effects[n].0);
        assert_eq!(*role, format!("occasion {} of CL_i", n + 1));
    }
    assert_eq!(
        iov.created[0].by,
        "Add lumped occasion variability clearance"
    );
    // The base is untouched, and a check runs nothing.
    let digest = oral().canonical_digest().unwrap();
    assert_eq!(
        built(&text, None).package.canonical_digest().unwrap(),
        digest
    );
    assert_eq!(
        said(&text, Severity::Note),
        [("not_run".into(), "Build iov")]
    );
}

#[test]
fn the_names_of_what_a_recipe_makes_are_the_written_ones() {
    let named = OCCASIONS.replace(
        "    Starts at",
        "    Occasion effects = first, second, third\n    Starts at",
    );
    let text = with(&named);
    let iov = built(&text, Some("iov"));
    let effects = &iov.package.scientific_model.iov_lumped[0].group_etas;
    let ids: Vec<&str> = effects.iter().map(|e| e.0.as_str()).collect();
    assert_eq!(ids, ["first", "second", "third"]);

    let two = with(&named.replace(", third", ""));
    let found = finding(&two, "missing_field");
    assert!(
        found.message.contains("names 2 effects"),
        "{}",
        found.message
    );
}

#[test]
fn a_recipe_that_cannot_run_is_reported_at_its_heading() {
    let text = with(&OCCASIONS.replace("= CL_i", "= CL_j"));
    let Err(BuildRefusal::Findings(found)) = build(&text, Some("iov")) else {
        panic!("there is no CL_j");
    };
    assert_eq!(found[0].code, "recipe");
    assert_eq!(
        found[0].range.text(&text),
        "Add lumped occasion variability clearance"
    );
    assert_eq!(found[0].related[0].range.text(&text), "clearance");
    // What it lacks is known without running it.
    let text =
        with(&OCCASIONS.replace("    Before first = reject\n    Sharing = independent\n", ""));
    let found = finding(&text, "missing_field");
    assert!(
        found.message.contains("`Before first`, `Sharing`"),
        "{}",
        found.message
    );
    // And no other build is stopped by it.
    assert_eq!(built(&text, None).target, "base");
    let text = with(&OCCASIONS.replace("Variance = 0.05", "Variance = 0.05\n    Colour = red"));
    assert_eq!(errors(&text)[0], ("unknown_field".into(), "Colour"));
}

const NETWORK: &str = "\
Create network size
    Input WT = center 70, scale 15 [kg]
    Hidden = dense 2 tanh
    Output EFFECT = positive, offset 0, scale 1 [1]
    Bias = yes
    Initialize = glorot uniform, seed 17
    Replace CL_i = CL * network(size, [covariate(WT)], EFFECT) * exp(ETA_CL)

Build learned
    Create network = size
";

#[test]
fn a_network_recipe_draws_its_weights_and_puts_the_call_where_it_says() {
    let text = with(NETWORK);
    let learned = built(&text, Some("learned"));
    let network = &learned.package.scientific_model.networks[0];
    assert_eq!(network.id.0, "size");
    // Two units on one input, one output on two units, a bias each: seven weights, each named.
    let weights: Vec<_> = learned
        .created
        .iter()
        .filter(|c| c.class == "population parameter")
        .collect();
    assert_eq!(weights.len(), 7);
    let roles: Vec<&str> = weights.iter().map(|w| w.role.as_str()).collect();
    for role in [
        "weight of layer 1, unit 2, on input WT",
        "bias of layer 1, unit 1",
        "weight of layer 2, unit 1, on unit 2 of layer 1",
    ] {
        assert!(roles.contains(&role), "{roles:?}");
    }
    let clearance = &learned.package.scientific_model.individual_parameters[0];
    let expression = serde_json::to_string(&clearance.expression).unwrap();
    assert!(expression.contains("\"network\""), "{expression}");
    // A request is held to the model the recipe gives, not to the one written.
    let id = weights[0].id.as_str();
    let holding =
        format!("{text}    Held parameters = w\n\nHeld parameters w\n    Parameter = {id}\n");
    assert_eq!(built(&holding, Some("learned")).held, Some(held(&[id])));
    // The same rows give the same weights.
    assert_eq!(built(&text, Some("learned")).package, learned.package);
    let gained = NETWORK.replace("seed 17", "seed 17, output gain 0.1");
    let gained = built(&with(&gained), Some("learned")).package;
    assert_ne!(gained, learned.package);

    let idle = with(&NETWORK.replace("network(size, [covariate(WT)], EFFECT)", "2"));
    let found = finding(&idle, "missing_field");
    assert!(
        found.message.contains("no `Replace` row calls it"),
        "{}",
        found.message
    );
    let few = with("Create network size\n    Bias = no\n\nBuild b\n    Create network = size\n");
    let found = finding(&few, "missing_field");
    assert!(
        found
            .message
            .contains("`Input NAME`, `Output NAME`, `Initialize`, `Replace NAME`"),
        "{}",
        found.message
    );
}

const FREM: &str = "\
Construct FREM demographics
    Covariate WT = log, reference 70 [kg], effect size, mean mean_size
    Covariate AGE = identity, reference 40
    Categorical SEX = general location, reference F
    Categorical SEX shifts = ETA_CL
    Categorical RACE = threshold, reference A
    Interaction = SEX, RACE
    Minimum cell subjects = 3
    Targets = ETA_CL, ETA_V
    Hold means = yes

Build frem
    Construct FREM = demographics
";

#[test]
fn a_construction_is_asked_of_the_host_with_what_its_rows_say() {
    let text = with(FREM);
    let analysis = analyze(&text, 1);
    let without = Stub::default();
    let Err(BuildRefusal::Selection(message)) = analysis.build(Some("frem"), &without) else {
        panic!("the events are missing");
    };
    assert_eq!(
        message,
        "the build `frem` reads the events in `Construct FREM demographics`; add --events EVENTS.json, or an `Events` row to it or to `Data`"
    );
    assert!(without.asked.borrow().is_empty());

    let host = Stub {
        events: true,
        ..Stub::default()
    };
    let frem = analysis.build(Some("frem"), &host).unwrap();
    assert_eq!(frem.read_events, Some(EventsFrom::Caller));
    assert_eq!(frem.held, Some(held(&["V"])));
    assert_eq!(frem.reports[0].role, "frem_construction");
    assert_eq!(frem.package.scientific_model.parameters[0].value, 4.5);
    assert_eq!(
        host.frem_requests.borrow()[0],
        json!({
            "covariates": [
                {"covariate": "WT", "transform": {"kind": "log", "reference": 70}, "unit": "kg",
                 "effect": "size", "mean": "mean_size"},
                {"covariate": "AGE", "transform": {"kind": "identity", "reference": 40}},
            ],
            "categorical": [
                {"covariate": "SEX", "reference": "F", "model": "general_location", "shifts": ["ETA_CL"]},
                {"covariate": "RACE", "reference": "A", "model": "threshold"},
            ],
            "interactions": [["SEX", "RACE"]],
            "minimum_cell_subjects": 3,
            "targets": ["ETA_CL", "ETA_V"],
            "hold_means": true,
        })
    );
    let bare = with("Construct FREM x\n    Hold means = no\n\nBuild b\n    Construct FREM = x\n");
    assert_eq!(
        errors(&bare),
        [("missing_field".into(), "Construct FREM x")]
    );
}

#[test]
fn holds_of_the_author_and_of_a_recipe_meet_only_where_the_build_says_so() {
    let host = Stub {
        events: true,
        ..Stub::default()
    };
    let own = "\nHeld parameters mine\n    Parameter = CL\n";
    let text = with(&format!("{FREM}    Held parameters = mine\n{own}"));
    let refused = finding(&text, "generated");
    assert_eq!(refused.range.text(&text), "mine");
    assert_eq!(refused.suggestions[0].replacement, "mine and generated");
    assert!(analyze(&text, 1).build(Some("frem"), &host).is_err());
    let both = text.replace("= mine", "= mine and generated");
    let frem = analyze(&both, 1).build(Some("frem"), &host).unwrap();
    assert_eq!(frem.held, Some(held(&["V", "CL"])));

    // An inherited request is told the row to add.
    let text = with(&format!("{FREM}\nHeld parameters\n    Parameter = CL\n"));
    let refused = finding(&text, "generated");
    assert!(
        refused
            .message
            .ends_with("`Held parameters = base and generated`"),
        "{}",
        refused.message
    );
    // Nothing is generated where the recipe holds nothing.
    let none = both.replace("Hold means = yes", "Hold means = no");
    assert_eq!(
        finding(&none, "generated").range.text(&none),
        "mine and generated"
    );
    // Two that replace the unnamed one say both.
    let all = with(&format!(
        "{FREM}    Held parameters = mine instead of base and generated\n{own}\nHeld parameters\n    Parameter = Ka\n"
    ));
    let frem = analyze(&all, 1).build(Some("frem"), &host).unwrap();
    assert_eq!(frem.held, Some(held(&["V", "CL"])));
}

const EXPANSION: &str = "\
Expand model mixed
    Source = \"mixed.source.json\"

Build mixed
    Expand model = mixed
";

#[test]
fn an_expansion_is_of_the_model_it_pins_and_never_of_another() {
    let host = Stub {
        pinned: Some(oral()),
        ..Stub::default()
    };
    let text = with(EXPANSION);
    let mixed = analyze(&text, 1).build(Some("mixed"), &host).unwrap();
    assert_eq!(mixed.package.scientific_model.id.0, "expanded");
    assert_eq!(mixed.sources, ["mixed.source.json"]);
    assert_eq!(mixed.reports[0].document, json!({"calls": []}));

    let other = text.replace("CL = 4 ", "CL = 5 ");
    let Err(BuildRefusal::Findings(found)) = analyze(&other, 1).build(Some("mixed"), &host) else {
        panic!("the pinned model is another");
    };
    assert_eq!(found[0].code, "recipe");
    assert!(
        found[0].message.contains("that is not the model"),
        "{}",
        found[0].message
    );

    // A document may leave the model to the source. One build is then the one to make.
    let analysis = analyze(EXPANSION, 1);
    assert!(!analysis.has_errors());
    let mixed = analysis.build(None, &host).unwrap();
    assert_eq!(mixed.chosen_by, ChosenBy::Only);
    let report = CheckReport::of("x", EXPANSION, &analysis, &host);
    assert_eq!(report.status, CheckStatus::BuildsOnly);
    assert!(report.is_good());
    assert_eq!(
        report.text().lines().last(),
        Some("x: no model of its own, 1 build, 1 note")
    );
    let two = format!("{EXPANSION}\nBuild again\n    Expand model = mixed\n");
    let Err(BuildRefusal::Selection(message)) = analyze(&two, 1).build(None, &host) else {
        panic!("two are never chosen between");
    };
    assert!(
        message.contains("--build with one of mixed, again"),
        "{message}"
    );
    let named = format!("{EXPANSION}    Model = oral\n");
    let wrong = finding(&named, "unknown_build");
    assert!(
        wrong.message.contains("says no model of its own"),
        "{}",
        wrong.message
    );
    // What a recipe alone cannot do.
    let Err(BuildRefusal::Findings(found)) =
        analyze(&format!("{EXPANSION}\n{OCCASIONS}"), 1).build(Some("iov"), &host)
    else {
        panic!("occasions need a model");
    };
    assert!(
        found[0].message.contains("no model for this recipe"),
        "{}",
        found[0].message
    );
    let missing = Stub::default();
    assert!(analysis.build(None, &missing).is_err());
}

#[test]
fn names_that_cannot_be_are_refused_and_idle_sections_are_mentioned() {
    let hold = |name: &str, id: &str| format!("Held parameters {name}\n    Parameter = {id}\n\n");
    let text = with(&format!("{}{}", hold("a", "CL"), hold("a", "V")));
    assert_eq!(finding(&text, "duplicate_declaration").related.len(), 1);
    let text = with(&format!("{}{}", hold("", "CL"), hold("", "V")));
    assert_eq!(
        errors(&text),
        [("duplicate_section".into(), "Held parameters")]
    );
    for name in ["base", "none"] {
        assert_eq!(errors(&with(&hold(name, "CL")))[0].0, "reserved_name");
        assert_eq!(
            errors(&with(&format!("Build {name}\n")))[0].0,
            "reserved_name"
        );
    }
    let text = with(&hold("idle", "CL"));
    assert_eq!(
        said(&text, Severity::Warning),
        [("unselected".into(), "Held parameters idle")]
    );

    let text = with(ANALYSES);
    let wrong = text.replace("= theory", "= volume");
    let found = finding(&wrong, "wrong_class");
    assert_eq!(
        found.message,
        "`volume` is a `Population prior`, not a `Held parameters`"
    );
    let near = text.replace("= theory", "= theorie");
    assert_eq!(
        finding(&near, "unknown_section").suggestions[0].replacement,
        "theory"
    );
    let twice = text.replace("= theory", "= theory\n    Held parameters = reference");
    assert_eq!(
        finding(&twice, "duplicate_field").range.text(&twice),
        "reference"
    );
    let again = with(&format!(
        "{OCCASIONS}    Add lumped occasion variability = clearance\n"
    ));
    assert_eq!(errors(&again), [("duplicate_field".into(), "clearance")]);
    let quoted = text.replace("= oral-one-compartment", "= \"oral-one-compartment\"");
    assert_eq!(errors(&quoted), []);
    let models = text.replace("Held parameters = theory", "Model = oral-one-compartment");
    assert_eq!(errors(&models), [("duplicate_field".into(), "Model")]);
    let model = text.replace("Model = oral-one-compartment", "Model = other");
    let found = finding(&model, "unknown_build");
    assert_eq!(found.range.text(&model), "Model = other");
    let nameless = with("Construct FREM\n    Covariate WT = log, reference 70\n");
    assert_eq!(errors(&nameless)[0].0, "incomplete_heading");
}

#[test]
fn an_error_in_the_model_stops_every_build_and_one_beside_it_does_not_hide_the_model() {
    let text = with(ANALYSES).replace("Clearance = CL_i", "Clearance = CL_j");
    let analysis = analyze(&text, 1);
    assert!(analysis.has_errors());
    assert!(matches!(
        analysis.build(Some("standard"), &Stub::default()),
        Err(BuildRefusal::Findings(_))
    ));
    let report = CheckReport::of("x", &text, &analysis, &Stub::default());
    assert_eq!(report.status, CheckStatus::HasErrors);

    let text = with(
        "Population prior broken\n    Parameter = (V\n\nBuild b\n    Population prior = broken\n",
    );
    let analysis = analyze(&text, 1);
    assert!(!analysis.has_errors() && analysis.compiled.is_some());
    assert!(analysis.build(None, &Stub::default()).is_ok());
    let Err(BuildRefusal::Findings(found)) = analysis.build(Some("b"), &Stub::default()) else {
        panic!("the prior cannot be read");
    };
    assert_eq!(found[0].code, "unclosed_bracket");
}

#[test]
fn a_list_says_what_each_build_is_made_of_and_runs_nothing() {
    let text = with(&format!(
        "{ANALYSES}\n{OCCASIONS}\n{NETWORK}\n{FREM}\n{EXPANSION}"
    ));
    let rows: Vec<String> = analyze(&text, 1)
        .builds()
        .iter()
        .map(|l| {
            let default = if l.default { "*" } else { "" };
            format!(
                "{}{default}|{}|{}|{}",
                l.build,
                l.model,
                l.accessories.join("; "),
                l.inputs.join(", ")
            )
        })
        .collect();
    assert_eq!(
        rows,
        [
            "base*|oral-one-compartment||",
            "standard|oral-one-compartment|held (CL, V)|",
            "estimate_volume|oral-one-compartment|held (CL)|",
            "regularized|oral-one-compartment|held (CL); prior (volume)|",
            "iov|oral-one-compartment + occasions clearance||",
            "learned|oral-one-compartment + network size||",
            "frem|oral-one-compartment + FREM|held (generated)|events",
            "mixed|oral-one-compartment + expansion mixed||mixed.source.json",
        ]
    );
}

#[test]
fn the_layout_of_every_section_is_settled_and_changes_nothing() {
    let text = format!(
        "Default build = iov\n\n{}",
        with(&format!(
            "{ANALYSES}\n{OCCASIONS}\n{NETWORK}\n{FREM}\n{EXPANSION}"
        ))
    );
    let once = format(&text).text;
    assert_eq!(once, text);
    assert_eq!(format(&once).text, once);
    let squeezed: String = text.lines().map(|l| format!("{}\n", l.trim())).collect();
    assert_eq!(format(&squeezed).text, once);
}

const SETTINGS: &str = "\
Fit settings
    Optimizer = rtr
    Max iterations = 50

Fit settings quick
    Max iterations = 5

Fit settings careful
    Max iterations = 200
    ODE relative tolerance = 1e-10

Build slow
    Fit settings = careful

Build plain
    Fit settings = default

Build either
";

/// The set in force for a build, who chose it, and each value with its source.
fn fitted(text: &str, request: &BuildRequest<'_>) -> (String, SetChosenBy, Vec<String>) {
    let built = analyze(text, 1)
        .build_with(request, &Stub::default())
        .unwrap();
    let of = |v: &mantra_model_text::Effective| {
        format!(
            "{} = {} ({})",
            v.setting,
            v.value.join("; "),
            v.source.words()
        )
    };
    let values = built.settings.values.iter().map(of).collect();
    (built.settings.set, built.settings.chosen_by, values)
}

fn asking<'a>(build: &'a str, settings: Option<&'a str>) -> BuildRequest<'a> {
    BuildRequest {
        build: Some(build),
        settings,
        flags: &[],
    }
}

#[test]
fn a_named_set_stands_over_the_common_one_by_who_names_it() {
    let plain = with(SETTINGS);
    let lead = with(&format!("Default settings = quick\n\n{SETTINGS}"));
    // `Default settings` stands above the first heading.
    let lead = format!(
        "Default settings = quick\n{}",
        lead.replace("Default settings = quick\n\n", "")
    );
    let iterations = |text: &str, request: &BuildRequest<'_>| {
        let (set, by, values) = fitted(text, request);
        let found = values.iter().find(|v| v.starts_with("Max iterations"));
        (set, by, found.cloned().unwrap())
    };
    for (text, request, set, by, value) in [
        (
            &plain,
            asking("either", None),
            "default",
            SetChosenBy::Common,
            "50",
        ),
        (
            &lead,
            asking("either", None),
            "quick",
            SetChosenBy::Default,
            "5",
        ),
        (
            &lead,
            asking("slow", None),
            "careful",
            SetChosenBy::Build,
            "200",
        ),
        (
            &lead,
            asking("slow", Some("quick")),
            "quick",
            SetChosenBy::Name,
            "5",
        ),
        (
            &lead,
            asking("plain", None),
            "default",
            SetChosenBy::Build,
            "50",
        ),
        (
            &lead,
            asking("slow", Some("default")),
            "default",
            SetChosenBy::Name,
            "50",
        ),
    ] {
        let (got, chosen, row) = iterations(text, &request);
        assert_eq!((got.as_str(), chosen), (set, by), "{request:?}");
        assert!(
            row.starts_with(&format!("Max iterations = {value} (")),
            "{row}"
        );
    }
}

#[test]
fn a_flag_stands_over_every_set_and_what_it_replaced_is_kept() {
    let text = with(SETTINGS);
    let flags = [Override {
        flag: "max-iterations".into(),
        values: vec!["7".into()],
    }];
    let request = BuildRequest {
        flags: &flags,
        ..asking("slow", None)
    };
    let built = analyze(&text, 1)
        .build_with(&request, &Stub::default())
        .unwrap();
    let of = |name: &str| {
        let mut values = built.settings.values.iter();
        values.find(|v| v.setting == name).unwrap()
    };
    let iterations = of("Max iterations");
    assert_eq!(iterations.value, ["7"]);
    assert_eq!(iterations.source, Source::CommandLine);
    let (was, _) = iterations.instead_of.as_ref().unwrap();
    assert_eq!(was, &["200"]);
    // What no later level gives keeps the level that did.
    assert_eq!(of("Optimizer").source, Source::Common);
    assert_eq!(
        of("ODE relative tolerance").source,
        Source::Set("careful".into())
    );
}

#[test]
fn a_set_that_is_not_there_is_an_error_where_it_is_named() {
    let text = with(&SETTINGS.replace("Fit settings = careful\n", "Fit settings = carefull\n"));
    assert_eq!(
        said(&text, Severity::Error),
        [("unknown_settings".to_string(), "carefull")]
    );
    assert!(matches!(
        build(&text, Some("slow")),
        Err(BuildRefusal::Findings(_))
    ));
    // No other build is lost to it.
    build(&text, Some("either")).unwrap();
    let request = asking("either", Some("nowhere"));
    let refused = analyze(&text, 1).build_with(&request, &Stub::default());
    let Err(BuildRefusal::Selection(message)) = refused else {
        panic!("there is no such set");
    };
    assert!(
        message.contains("nowhere") && message.contains("quick"),
        "{message}"
    );
}

#[test]
fn a_wrong_row_of_a_set_stops_the_builds_that_use_it_and_no_other() {
    let text = with(&SETTINGS.replace("Max iterations = 200", "Max iterations = many"));
    assert_eq!(said(&text, Severity::Error).len(), 1);
    assert!(build(&text, Some("slow")).is_err());
    build(&text, Some("either")).unwrap();
    for (row, code) in [
        ("Max iteration = 3", "unknown_setting"),
        ("Held request = \"x.json\"", "unknown_setting"),
        (
            "Max iterations = 3\n    Max iterations = 4",
            "duplicate_field",
        ),
    ] {
        let text = with(&format!("Fit settings\n    {row}\n"));
        let found = said(&text, Severity::Error);
        assert_eq!(found.len(), 1, "{row}: {found:?}");
        assert_eq!(found[0].0, code, "{row}");
    }
}

#[test]
fn the_values_that_hold_are_checked_together() {
    // Each set is good alone; over the common one the two do not agree.
    let text = with(
        "Fit settings\n    Stage request = \"stage.json\"\n\nFit settings more\n    Max iterations = 9\n",
    );
    let found = said(&text, Severity::Error);
    assert_eq!(found.len(), 1, "{found:?}");
    let request = asking("base", Some("default"));
    analyze(&text, 1)
        .build_with(&request, &Stub::default())
        .unwrap();
    let request = asking("base", Some("more"));
    assert!(analyze(&text, 1)
        .build_with(&request, &Stub::default())
        .is_err());
}

#[test]
fn a_construction_reads_its_own_events_and_then_those_of_data() {
    let data = "\nData\n    Events = \"study.json\"\n";
    let own = FREM.replacen(
        "Construct FREM demographics\n",
        "Construct FREM demographics\n    Events = \"baseline.json\"\n",
        1,
    );
    for (recipe, rest, read) in [
        (FREM, data, "study.json"),
        (own.as_str(), data, "baseline.json"),
        (own.as_str(), "", "baseline.json"),
    ] {
        // Events the caller gives are for the fit, and never change what the document constructs from.
        for events in [false, true] {
            let host = Stub {
                events,
                ..Stub::default()
            };
            let text = with(&format!("{recipe}{rest}"));
            let built = analyze(&text, 1).build(Some("frem"), &host).unwrap();
            assert_eq!(built.read_events, Some(EventsFrom::Document(read.into())));
            assert!(host.asked.borrow().contains(&format!("frem {read}")));
            assert_eq!(host.frem_requests.borrow()[0].get("events"), None);
            assert_eq!(built.data.is_some(), !rest.is_empty());
        }
    }
}

const FIGURES: &str = r#"
Held parameters fixedVolume
    Parameter = V

Build volume
    Held parameters = fixedVolume
    After fit plot agreement = builder("goodness-of-fit", source = this fit, against = ipred)

Build many
    After fit plot effects = file("plots/shrinkage.mantra", run = this fit)
    After fit plot cohort = file("plots/cohort.mantra")
    After fit plotset diagnostics = project("review", bind = {candidate = this fit})
    After fit plot one = project("review", plot = "agreement", bind = {candidate = this fit})
    After fit plot groups = builder("x", events = events of this fit, by = ["A B", 2], log = yes)
"#;

#[test]
fn the_figures_after_a_fit_are_the_builds_own_and_change_nothing_else() {
    let text = with(FIGURES);
    let of = |name: Option<&str>| built(&text, name).after_fit;
    assert_eq!(of(None), []);
    let volume = of(Some("volume"));
    let names = |rows: &[AfterFit]| rows.iter().map(|r| r.name.clone()).collect::<Vec<_>>();
    assert_eq!(names(&volume), ["agreement"]);
    let FigureFrom::Builder { builder, arguments } = &volume[0].from else {
        panic!("{volume:?}");
    };
    assert_eq!(builder, "goodness-of-fit");
    let given: Vec<_> = arguments.iter().map(|a| (&*a.name, &a.value)).collect();
    let ipred = Argument::Text("ipred".into());
    let expected = [
        ("source", &Argument::Fit(OfFit::Bundle)),
        ("against", &ipred),
    ];
    assert_eq!(given, expected);
    let many = of(Some("many"));
    assert_eq!(
        names(&many),
        ["effects", "cohort", "diagnostics", "one", "groups"]
    );
    let reads: Vec<bool> = many.iter().map(AfterFit::reads_the_fit).collect();
    assert_eq!(reads, [true, false, true, true, true]);
    let shown: Vec<String> = many.iter().map(AfterFit::shown).collect();
    assert_eq!(
        shown,
        [
            "plots/shrinkage.mantra, run = this fit",
            "plots/cohort.mantra",
            "plotset review, candidate = this fit",
            "plot agreement of plotset review, candidate = this fit",
            "mantra plot x, events = events of this fit, by = A B, 2, log = yes",
        ]
    );
    // Without the rows everything that is built is the same.
    let rows = |line: &&str| !line.contains("After fit");
    let without: Vec<&str> = text.lines().filter(rows).collect();
    for name in ["volume", "many"] {
        let with = Built {
            after_fit: Vec::new(),
            ..built(&text, Some(name))
        };
        assert_eq!(with, built(&without.join("\n"), Some(name)));
    }
    assert_eq!(errors(&text), []);
    assert_eq!(format(&format(&text).text).text, format(&text).text);
}

#[test]
fn a_figure_after_a_fit_that_cannot_be_is_said_at_its_row() {
    let rows = |rows: &str| with(&format!("\nBuild one\n{rows}"));
    let at = |row: &str, code: &str, why: &str| {
        let text = rows(&format!("    {row}\n"));
        let found = finding(&text, code);
        assert!(found.message.contains(why), "{row}: {}", found.message);
    };
    at(
        r#"After fit plot a = file("gone.mantra")"#,
        "after_fit",
        "no such file",
    );
    at(
        r#"After fit plot a = file("x", run = 3)"#,
        "after_fit",
        "`run = this fit`",
    );
    at(
        r#"After fit plot a = project("x")"#,
        "after_fit",
        "which plot",
    );
    at(
        r#"After fit plotset a = project("x", plot = "b")"#,
        "after_fit",
        "After fit plot a",
    );
    at(
        r#"After fit plotset a = project("x", bind = this fit)"#,
        "after_fit",
        "`bind`",
    );
    at(
        r#"After fit plotset a = project("x", bind = {c = 1})"#,
        "after_fit",
        "bound to the fit",
    );
    at(
        r#"After fit plot a = builder("x", y = {c = this fit})"#,
        "after_fit",
        "no braces",
    );
    at(
        r#"After fit plot a = builder(x)"#,
        "unreadable",
        "in quotes",
    );
    at(
        r#"After fit plot a = builder("x", y = 1, y = 2)"#,
        "duplicate_field",
        "twice",
    );
    // One name for a plot and a plotset would be one place for two figures.
    let twice =
        rows("    After fit plot a = file(\"x\")\n    After fit plotset a = project(\"y\")\n");
    assert!(finding(&twice, "duplicate_field").message.contains("`a`"));
    assert!(build(&twice, Some("one")).is_err());
    assert!(build(&twice, None).is_ok());
}
