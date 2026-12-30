//! Issue #19: a macro's model is the hand-written one, and every way a source can go wrong is
//! refused by name.

use mantra_interop::bundle::compute_sha256;
use mantra_macros::{expand, LoadedSource};
use mantra_model::load_model_package;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../validation/model_macros/fixtures")
}

/// A source document in a directory of its own.
struct Case {
    directory: PathBuf,
    source: Value,
}

impl Case {
    fn new(name: &str) -> Self {
        let directory =
            std::env::temp_dir().join(format!("mantra-macros-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(directory.join("modules")).unwrap();
        for file in [
            "base.model.json",
            "modules/k0ka.lua",
            "modules/peripheral.lua",
        ] {
            std::fs::copy(fixtures().join(file), directory.join(file)).unwrap();
        }
        let source = std::fs::read(fixtures().join("mixed_absorption.source.json")).unwrap();
        Self {
            directory,
            source: serde_json::from_slice(&source).unwrap(),
        }
    }

    /// One module of the given body, called once as `M` with no argument.
    fn with_module(name: &str, body: &str) -> Self {
        let mut case = Self::new(name);
        let text = if body.contains("api_version") {
            body.to_string()
        } else {
            format!("api_version = 1\nmodule = {{ id = 'm', version = '1' }}\n{body}\n")
        };
        std::fs::write(case.directory.join("modules/m.lua"), &text).unwrap();
        case.source["modules"] = json!([{
            "id": "m", "version": "1", "path": "modules/m.lua",
            "sha256": compute_sha256(text.as_bytes()),
        }]);
        case.source["calls"] = json!([{"namespace": "M", "module": "m"}]);
        case
    }

    fn path(&self) -> PathBuf {
        let path = self.directory.join("model.source.json");
        std::fs::write(&path, serde_json::to_vec_pretty(&self.source).unwrap()).unwrap();
        path
    }

    fn expand(&self) -> Result<mantra_macros::Expansion, String> {
        expand(&LoadedSource::load(&self.path())?)
    }

    fn refused(&self, said: &str) {
        let error = self
            .expand()
            .err()
            .unwrap_or_else(|| panic!("not refused: {said}"));
        assert!(error.contains(said), "expected `{said}` in: {error}");
    }
}

impl Drop for Case {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.directory);
    }
}

#[test]
fn a_macros_model_is_the_hand_written_one() {
    let loaded = LoadedSource::load(&fixtures().join("mixed_absorption.source.json")).unwrap();
    let expansion = expand(&loaded).unwrap();
    let by_hand = std::fs::read(fixtures().join("hand_written.model.json")).unwrap();
    let by_hand = load_model_package(&by_hand).unwrap().package;
    let package = load_model_package(&expansion.model).unwrap().package;
    assert_eq!(package.scientific_model, by_hand.scientific_model);
    assert_eq!(
        package.semantic_hash().unwrap(),
        by_hand.semantic_hash().unwrap()
    );
    package.compile().unwrap();

    let report = &expansion.report;
    assert_eq!(report.model.semantic_hash, by_hand.semantic_hash().unwrap());
    assert_eq!(report.model.sha256, compute_sha256(&expansion.model));
    let call = &report.calls[0];
    assert_eq!(call.arguments["duration"], json!(2.5));
    assert_eq!(call.changed, ["components[PK]", "random_effects[IIV]"]);
    assert!(call.removed.is_empty());
    for added in [
        "parameters[ABS_TK0]",
        "effects[ABS_ETA_TK0]",
        "individual_parameters[ABS_TK0_i]",
    ] {
        assert!(call.added.iter().any(|a| a == added), "{added}: {call:?}");
    }
    // The package holds nothing of its source.
    let text = String::from_utf8(expansion.model.clone()).unwrap();
    assert!(!text.contains("lua") && !text.contains("k0ka.") && !text.contains("sha256"));
    assert_eq!(expand(&loaded).unwrap(), expansion);
}

#[test]
fn the_expansion_hash_names_the_provenance_and_the_semantic_hash_the_science() {
    let first = Case::new("provenance").expand().unwrap().report;
    let mut case = Case::new("provenance-moved");
    let path = case.directory.join("modules/k0ka.lua");
    let mut text = std::fs::read_to_string(&path).unwrap();
    text.push_str("-- a comment\n");
    std::fs::write(&path, &text).unwrap();
    case.source["modules"][0]["sha256"] = json!(compute_sha256(text.as_bytes()));
    let second = case.expand().unwrap().report;
    assert_eq!(first.model, second.model);
    assert_ne!(first.expansion_sha256, second.expansion_sha256);
}

#[test]
fn the_files_of_a_source_expand_again_elsewhere() {
    let loaded = LoadedSource::load(&fixtures().join("mixed_absorption.source.json")).unwrap();
    let case = Case::new("elsewhere");
    for file in loaded.files() {
        std::fs::write(case.directory.join(&file.path), &file.bytes).unwrap();
    }
    let again = LoadedSource::load(&case.directory.join("mixed_absorption.source.json")).unwrap();
    assert_eq!(expand(&again).unwrap(), expand(&loaded).unwrap());
}

#[test]
fn a_changed_file_is_refused_before_it_runs() {
    let case = Case::new("changed");
    std::fs::write(case.directory.join("modules/k0ka.lua"), "error('ran')").unwrap();
    case.refused("module `k0ka` 1.0.0: modules/k0ka.lua is not the file the source names");
    let case = Case::new("changed-base");
    std::fs::write(case.directory.join("base.model.json"), "{}").unwrap();
    case.refused("base: base.model.json is not the file the source names");
}

#[test]
fn a_source_document_is_checked() {
    let edited = |name: &str, pointer: &str, value: Value, said: &str| {
        let mut case = Case::new(name);
        *case.source.pointer_mut(pointer).unwrap() = value;
        case.refused(said);
    };
    edited(
        "version",
        "/schema_version",
        json!("v0"),
        "is not mantra.model-source/v1alpha1",
    );
    edited("calls", "/calls", json!([]), "at least one module");
    edited(
        "outside",
        "/base/path",
        json!("../base.model.json"),
        "inside the source",
    );
    edited(
        "absolute",
        "/base/path",
        json!("/etc/passwd"),
        "inside the source",
    );
    edited(
        "twice",
        "/modules/1/path",
        json!("modules/k0ka.lua"),
        "is named twice",
    );
    edited(
        "id-twice",
        "/modules/1/id",
        json!("k0ka"),
        "one version of a module",
    );
    edited("word", "/calls/0/namespace", json!("A-B"), "is not a word");
    edited("same", "/calls/1/namespace", json!("ABS"), "overlap");
    edited("nested", "/calls/1/namespace", json!("ABS_P"), "overlap");
    edited(
        "unknown",
        "/calls/0/module",
        json!("other"),
        "`modules` does not name",
    );
    edited(
        "declares",
        "/modules/0/version",
        json!("1.0.1"),
        "says it is `k0ka` 1.0.0",
    );
}

#[test]
fn arguments_are_typed_and_never_converted() {
    let edited = |name: &str, argument: &str, value: Value, said: &str| {
        let mut case = Case::new(name);
        case.source["calls"][0]["arguments"][argument] = value;
        case.refused(said);
    };
    edited(
        "bare",
        "duration",
        json!(2.5),
        "is not a number with its unit",
    );
    edited(
        "unit",
        "duration",
        json!({"value": 150.0, "unit": "min"}),
        "never converted",
    );
    edited(
        "symbol",
        "duration",
        json!({"value": 1.0, "unit": "nonsense"}),
        "argument `duration`",
    );
    edited(
        "extra",
        "durations",
        json!(1),
        "takes no argument `durations`; it takes component",
    );
    edited(
        "declared",
        "component",
        json!("PD"),
        "the model declares no \"PD\"",
    );
    edited(
        "kind",
        "component",
        json!(3),
        "is not the id of a declaration",
    );
    let mut case = Case::new("required");
    let arguments = case.source["calls"][0]["arguments"]
        .as_object_mut()
        .unwrap();
    arguments.remove("lag");
    case.refused("argument `lag`: is required");
}

#[test]
fn a_call_touches_only_what_it_lists_and_names_what_it_adds() {
    let mut case = Case::new("changes");
    case.source["calls"][0]["changes"] = json!([]);
    case.refused("it changes `PK` (components[PK]), which the call does not list");
    case.source["calls"][0]["changes"] = json!(["PK", "PD"]);
    case.refused("`changes` names `PD`, which the model does not declare");

    let parameter = |id: &str| {
        format!("{{ kind = 'add_parameter', id = '{id}', value = 1, unit = '1', domain = 'positive', role = 'structural' }}")
    };
    let returning = |name: &str, operations: &str| {
        Case::with_module(
            name,
            &format!("function expand() return {{ {operations} }} end"),
        )
    };
    returning("outside", &parameter("KA")).refused("outside its namespace");
    returning("prefix", &parameter("MKA")).refused("starts `M_`");
    returning("collision", &format!("{0}, {0}", parameter("M_X"))).refused("operation 2");
    returning(
        "quietly",
        "{ kind = 'set_parameter', id = 'CL', value = 9 }",
    )
    .refused("it changes `CL` (parameters[CL])");
    let mut effect = returning(
        "block",
        "{ kind = 'add_random_effect', effect = 'M_ETA', block = 'IIV', variance = 0.1 }",
    );
    effect.refused("it changes `IIV`");
    effect.source["calls"][0]["changes"] = json!(["IIV"]);
    // Listed, the change is made; what is left of the refusals is the compiler's.
    let listed = effect.expand().err().unwrap_or_default();
    assert!(!listed.contains("`changes`"), "{listed}");
}

#[test]
fn a_module_cannot_leave_the_grammar_the_sandbox_or_its_budget() {
    let module = |name: &str, body: &str, said: &str| Case::with_module(name, body).refused(said);
    module(
        "patch",
        "function expand() return { { kind = 'json_patch', patch = {} } } end",
        "typed operations",
    );
    module(
        "invented",
        "function expand() return { { kind = 'add_kernel', code = 'x' } } end",
        "is not one of MANTRA's operations",
    );
    module(
        "function",
        "function expand() return { { kind = 'add_parameter', value = function() end } } end",
        "is not data",
    );
    module(
        "nothing",
        "function expand() return {} end",
        "returned no operation",
    );
    module(
        "scalar",
        "function expand() return 3 end",
        "no list of operations",
    );
    module(
        "file",
        "function expand() return io.open('/etc/passwd') end",
        "expand failed",
    );
    module(
        "clock",
        "function expand() return os.time() end",
        "expand failed",
    );
    module(
        "chance",
        "function expand() return math.random() end",
        "expand failed",
    );
    module(
        "spin",
        "function expand() while true do end end",
        "instruction budget",
    );
    module(
        "memory",
        "function expand() local t = {} for i = 1, 1e9 do t[i] = ('x'):rep(1000) end end",
        "memory",
    );
    module(
        "flood",
        "function expand() local t = {} for i = 1, 3000 do t[i] = { kind = 'x' } end return t end",
        "the limits are",
    );
    module(
        "text",
        "function expand() return { { kind = 'add_individual', id = 'M_i', unit = '1', expression = { expression_text = 'CL * (' } } } end",
        "column",
    );
    module(
        "broken",
        "function expand() return { { kind = 'add_individual', id = 'M_i', unit = '1', expression = { op = 'fixed', id = 'NONE' } } } end",
        "does not compile",
    );
}

#[test]
fn a_module_states_what_it_is() {
    let module = |name: &str, text: &str, said: &str| Case::with_module(name, text).refused(said);
    let head = "module = { id = 'm', version = '1' }\nfunction expand() end";
    module(
        "no-api",
        &format!("-- api_version\n{head}"),
        "declares no `api_version = 1`",
    );
    module(
        "other-api",
        &format!("api_version = 2\n{head}"),
        "expands version 1",
    );
    module(
        "no-table",
        "api_version = 1\nfunction expand() end",
        "declares no `module` table",
    );
    module(
        "no-expand",
        "api_version = 1\nmodule = { id = 'm', version = '1' }",
        "defines no `expand",
    );
    module(
        "field",
        "api_version = 1\nmodule = { id = 'm', version = '1', author = 'x' }\nfunction expand() end",
        "unknown field `author`",
    );
    let argument = |name: &str, fields: &str, said: &str| {
        module(
            name,
            &format!("api_version = 1\nmodule = {{ id = 'm', version = '1', arguments = {{ {fields} }} }}\nfunction expand() end"),
            said,
        );
    };
    argument(
        "no-unit",
        "{ name = 'a', type = 'number' }",
        "a number declares its unit",
    );
    argument(
        "bad-unit",
        "{ name = 'a', type = 'number', unit = '??' }",
        "argument `a`",
    );
    argument(
        "a-unit",
        "{ name = 'a', type = 'string', unit = 'h' }",
        "only a number has a unit",
    );
    argument(
        "a-value",
        "{ name = 'a', type = 'integer', values = { 'x' } }",
        "has `values`",
    );
    argument(
        "default",
        "{ name = 'a', type = 'integer', default = 'x' }",
        "default: ",
    );
    argument(
        "twice",
        "{ name = 'a', type = 'boolean' }, { name = 'a', type = 'boolean' }",
        "declared twice",
    );
    module(
        "component",
        "api_version = 1\nmodule = { id = 'm', version = '1', component_kinds = { 'generic_ode' } }\nfunction expand() return {} end",
        "extends a component of kind generic_ode; the model's is mammillary_linear",
    );
}
