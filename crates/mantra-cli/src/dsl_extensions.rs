//! The Lua modules a `.mantra` document may use (issue #503, `docs/model-text-extensions.md`): where
//! they come from, what makes one fit to run, and the running itself. What a module registers and
//! what becomes of its answer is `mantra-model-text`'s `extension`.
//!
//! Two kinds of module exist and never stand for each other. A language extension
//! (`dsl_extension`) writes core rows for a declaration of its own; a package macro
//! (`model_macro`, `mantra-macros`) returns typed edits of a built package, and only an `Expand
//! model` that a build selects runs one.
//!
//! Three extensions come with MANTRA and need no setup. A project's own are listed in its
//! `mantra.lua` and pinned in its `mantra.lock`. The lock is data, and everything but
//! `mantra dsl lock` reads that alone; no file of a project runs without the caller's word
//! (`--trust-project`).

use super::dsl_build::json_text;
use anyhow::{anyhow, bail, Context, Result};
use mantra_api::bundle::compute_sha256;
use mantra_api::jobs::write_file_atomically;
use mantra_lua::{Determinism, Limits, Sandbox, Value as Lua};
use mantra_model_text::{Extension, Written};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::path::{Component, Path, PathBuf};
use std::sync::OnceLock;

const API_VERSION: i64 = 1;
pub(super) const CONFIGURATION: &str = "mantra.lua";
pub(super) const LOCK: &str = "mantra.lock";
pub(crate) const LOCK_SCHEMA: &str = "mantra.extension-lock/v1alpha1";

/// What a module is written with, defined before it runs.
const PRELUDE: &str = include_str!("dsl_extensions/prelude.lua");
/// The modules that come with MANTRA, in the order they are listed.
const BUNDLED: &[(&str, &str)] = &[
    ("mantra.transit", include_str!("dsl_extensions/transit.lua")),
    (
        "mantra.hmm",
        include_str!("dsl_extensions/hidden_markov.lua"),
    ),
    (
        "mantra.irt",
        include_str!("dsl_extensions/item_response.lua"),
    ),
];

/// 64 MiB and a hundred million instructions a call, as a package macro has.
const LIMITS: Limits = Limits {
    memory_bytes: 64 << 20,
    kilo_instructions: 100_000,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ModuleKind {
    DslExtension,
    ModelMacro,
}

/// `mantra.lock`: what the project's configuration and every module are, by their bytes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct Lock {
    schema_version: String,
    /// The digest of `mantra.lua` as it was when the lock was written.
    configuration_sha256: String,
    modules: Vec<Pin>,
}

/// One module of a lock, or one a document used.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct Pin {
    kind: ModuleKind,
    pub id: String,
    pub version: String,
    /// From the directory of `mantra.lua`; none for a module that comes with MANTRA.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    path: Option<String>,
    sha256: String,
}

/// What `mantra.lua` returns.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Configuration {
    language: String,
    #[serde(default)]
    extensions: Vec<Entry>,
    #[serde(default)]
    model_macros: Vec<Local>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum Entry {
    /// The id of a module that comes with MANTRA.
    Bundled(String),
    Local(Local),
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Local {
    path: String,
}

// ---- one module ------------------------------------------------------------------------------

/// A module's text, run once in a fresh state.
struct Module {
    extension: Extension,
    sandbox: Sandbox,
}

impl Module {
    fn load(text: &str, file: &str) -> Result<Self, String> {
        let sandbox = Sandbox::load_after(PRELUDE, text, file, LIMITS, Determinism::Ordered)?;
        let table = sandbox.global("extension")?;
        if !matches!(table, Lua::Table(_)) {
            if matches!(sandbox.global("module")?, Lua::Table(_)) {
                return Err(format!(
                    "{file} is a package macro: list it under `model_macros`, and call it in an \
                     `Expand model`"
                ));
            }
            return Err(format!(
                "{file} declares no `extension` table (its id, version and declarations)"
            ));
        }
        if !matches!(sandbox.global("api_version")?, Lua::Integer(API_VERSION)) {
            return Err(format!("{file} declares no `api_version = {API_VERSION}`"));
        }
        let said = Sandbox::json_of(&table, "extension")?;
        let extension: Extension =
            serde_json::from_value(said).map_err(|e| format!("{file}: extension: {e}"))?;
        extension.validate().map_err(|e| format!("{file}: {e}"))?;
        let defined = sandbox.defines("expand");
        if !defined.map_err(|e| format!("{file}: {e}"))? {
            return Err(format!("{file} defines no `expand(out, call)`"));
        }
        Ok(Self { extension, sandbox })
    }

    fn expand(&self, declaration: &str, arguments: &Value) -> Result<Vec<Written>, String> {
        let registrations = &self.extension.declarations;
        let registration = registrations.iter().find(|d| d.id == declaration);
        let registration = registration.ok_or("it registers no such declaration")?;
        let columns = registration.table.iter().flat_map(|t| &t.columns);
        let fields = registration.rows.iter().chain(columns);
        let kinds: serde_json::Map<String, Value> =
            fields.map(|f| (f.key.clone(), json!(f.kind))).collect();
        let mut call = arguments.clone();
        call["declaration"] = json!(declaration);
        let call = self.sandbox.lua_of(&call)?;
        let kinds = self.sandbox.lua_of(&Value::Object(kinds))?;
        let answer = self.sandbox.call("mantra_expand", (call, kinds))?;
        let answer = Sandbox::json_of(&answer, "expand")?;
        serde_json::from_value(answer).map_err(|e| format!("what it answers: {e}"))
    }
}

/// What a module answers to a call, asked twice in fresh states.
fn expand(text: &str, file: &str, of: &str, arguments: &Value) -> Result<Vec<Written>, String> {
    let ask = || Module::load(text, file)?.expand(of, arguments);
    let first = ask()?;
    if ask()? != first {
        return Err("two runs of one call differ".into());
    }
    Ok(first)
}

/// The modules that come with MANTRA. They are this program's own, and a test loads each.
fn bundled() -> &'static [Extension] {
    static READ: OnceLock<Vec<Extension>> = OnceLock::new();
    READ.get_or_init(|| {
        let read = |(id, text): &(&str, &str)| {
            Module::load(text, id)
                .unwrap_or_else(|e| panic!("a bundled module: {e}"))
                .extension
        };
        BUNDLED.iter().map(read).collect()
    })
}

fn bundled_text(id: &str) -> Option<&'static str> {
    let found = BUNDLED.iter().find(|(name, _)| *name == id);
    found.map(|(_, text)| *text)
}

fn bundled_pin(extension: &Extension) -> Pin {
    let text = bundled_text(&extension.id).expect("a bundled module has a text");
    Pin {
        kind: ModuleKind::DslExtension,
        id: extension.id.clone(),
        version: extension.version.clone(),
        path: None,
        sha256: compute_sha256(text.as_bytes()),
    }
}

// ---- a project -------------------------------------------------------------------------------

/// The modules a document in one directory may use.
pub(super) struct Modules {
    /// The nearest directory above with a `mantra.lua` or a `mantra.lock`.
    root: Option<PathBuf>,
    pub trusted: bool,
}

impl Modules {
    pub fn of(directory: &Path, trusted: bool) -> Self {
        let directory = match directory.as_os_str().is_empty() {
            true => Path::new("."),
            false => directory,
        };
        let real = directory.canonicalize().ok();
        let root = real.and_then(|real| {
            let mut above = real.ancestors();
            let found = above.find(|d| d.join(CONFIGURATION).is_file() || d.join(LOCK).is_file());
            found.map(Path::to_path_buf)
        });
        Self { root, trusted }
    }

    /// The project's lock, where there is a project.
    fn lock(&self) -> Result<Option<(&Path, Lock)>, String> {
        let Some(root) = self.root.as_deref() else {
            return Ok(None);
        };
        let file = root.join(LOCK);
        let again = "`mantra dsl lock --trust-project` writes it";
        let bytes = std::fs::read(&file)
            .map_err(|e| format!("{} cannot be read ({e}); {again}", file.display()))?;
        let lock: Lock = serde_json::from_slice(&bytes)
            .map_err(|e| format!("{} is no lock of extensions: {e}", file.display()))?;
        if lock.schema_version != LOCK_SCHEMA {
            return Err(format!(
                "{} is `{}`, and this MANTRA reads {LOCK_SCHEMA}",
                file.display(),
                lock.schema_version
            ));
        }
        let configuration = std::fs::read(root.join(CONFIGURATION)).unwrap_or_default();
        if compute_sha256(&configuration) != lock.configuration_sha256 {
            return Err(format!(
                "{CONFIGURATION} in {} is not the file {LOCK} was written for; {again} again",
                root.display()
            ));
        }
        Ok(Some((root, lock)))
    }

    /// The text of a project's module and the name it goes by, its bytes those of the lock.
    fn local(&self, kind: ModuleKind, id: &str) -> Result<(Pin, String), String> {
        let Some((root, lock)) = self.lock()? else {
            return Err(format!(
                "no module of that id comes with MANTRA, and there is no {CONFIGURATION} in the \
                 document's directory or above it"
            ));
        };
        let named = |pin: &&Pin| pin.id == id;
        let Some(pin) = lock.modules.iter().filter(|p| p.kind == kind).find(named) else {
            let other = lock.modules.iter().any(|p| p.id == id);
            return Err(match (other, kind) {
                (true, ModuleKind::DslExtension) => {
                    "it is a package macro, which adds no syntax; call it in an `Expand model` \
                     with `Call MODULE as NAME`"
                        .into()
                }
                (true, ModuleKind::ModelMacro) => {
                    "it is a language extension, which edits no package; name it in a `Use DSL \
                     extension` row above the model"
                        .into()
                }
                (false, _) => format!("{LOCK} in {} has no module of that id", root.display()),
            });
        };
        let Some(path) = pin.path.as_deref().filter(|p| is_inside(p)) else {
            return Err(format!("{LOCK} gives it no path inside {}", root.display()));
        };
        if !self.trusted {
            return Err(format!(
                "it is code of the project in {}, and none of that runs unless you say so; add \
                 `--trust-project` if you trust it",
                root.display()
            ));
        }
        let text = std::fs::read_to_string(root.join(path)).map_err(|e| format!("{path}: {e}"))?;
        if compute_sha256(text.as_bytes()) != pin.sha256 {
            return Err(format!(
                "{path} is not the file {LOCK} pins; read what changed, then run `mantra dsl lock \
                 --trust-project`"
            ));
        }
        Ok((pin.clone(), text))
    }

    /// The pin of a module that comes with MANTRA, held to the project's lock where there is one.
    fn of_mantra(&self, id: &str) -> Option<Result<(Pin, &'static str), String>> {
        let extension = bundled().iter().find(|e| e.id == id)?;
        let pin = bundled_pin(extension);
        let held = || {
            let Some((root, lock)) = self.lock()? else {
                return Ok(());
            };
            if lock.modules.contains(&pin) {
                return Ok(());
            }
            Err(format!(
                "{LOCK} in {} does not pin the {id} {} of this MANTRA; `mantra dsl lock \
                 --trust-project` pins it",
                root.display(),
                pin.version
            ))
        };
        let text = bundled_text(id).expect("a bundled module has a text");
        Some(held().map(|()| (pin.clone(), text)))
    }

    fn text(&self, id: &str) -> Result<(Pin, String), String> {
        match self.of_mantra(id) {
            Some(found) => found.map(|(pin, text)| (pin, text.to_string())),
            None => self.local(ModuleKind::DslExtension, id),
        }
    }

    pub fn bundled(&self) -> Vec<Extension> {
        bundled().to_vec()
    }

    pub fn extension(&self, id: &str) -> Result<Extension, String> {
        let (pin, text) = self.text(id)?;
        let extension = Module::load(&text, id)?.extension;
        if extension.id != pin.id || extension.version != pin.version {
            return Err(format!(
                "it says it is {} {}, and {LOCK} says {} {}",
                extension.id, extension.version, pin.id, pin.version
            ));
        }
        Ok(extension)
    }

    pub fn expand(&self, id: &str, of: &str, arguments: &Value) -> Result<Vec<Written>, String> {
        expand(&self.text(id)?.1, id, of, arguments)
    }

    /// A package macro of the project, with its version, path and text.
    pub fn model_macro(&self, id: &str) -> Result<(String, String, String), String> {
        let (pin, text) = self.local(ModuleKind::ModelMacro, id)?;
        Ok((pin.version, pin.path.unwrap_or_default(), text))
    }

    /// The project's configuration, its lock and each of its modules `is_named` is true of by id;
    /// none where there is no project, or none of its modules is named.
    pub fn files(&self, is_named: impl Fn(&str) -> bool) -> Result<Vec<PathBuf>, String> {
        let locked = self
            .root
            .as_deref()
            .is_some_and(|root| root.join(LOCK).is_file());
        if !locked {
            return Ok(Vec::new());
        }
        let Some((root, lock)) = self.lock()? else {
            return Ok(Vec::new());
        };
        let named = lock.modules.iter().filter(|pin| is_named(&pin.id));
        let paths = named.filter_map(|pin| pin.path.as_deref().filter(|p| is_inside(p)));
        let modules: Vec<PathBuf> = paths.map(|path| root.join(path)).collect();
        if modules.is_empty() {
            return Ok(Vec::new());
        }
        let own = [CONFIGURATION, LOCK].map(|name| root.join(name));
        Ok(own.into_iter().chain(modules).collect())
    }

    /// What the modules `ids` are, by their bytes.
    pub fn pins<'i>(&self, ids: impl Iterator<Item = &'i str>) -> Result<Vec<Pin>, String> {
        let ids: BTreeSet<&str> = ids.collect();
        ids.into_iter().map(|id| Ok(self.text(id)?.0)).collect()
    }

    /// Every extension a document here may use: those of MANTRA, and the project's.
    pub fn all(&self) -> Result<Vec<(Pin, Extension)>, String> {
        let own = bundled().iter().map(|e| (bundled_pin(e), e.clone()));
        let mut out: Vec<(Pin, Extension)> = own.collect();
        if let Some((_, lock)) = self.lock()? {
            for pin in lock.modules {
                if pin.kind == ModuleKind::DslExtension && pin.path.is_some() {
                    let extension = self.extension(&pin.id)?;
                    out.push((pin, extension));
                }
            }
        }
        Ok(out)
    }
}

/// Whether a path stays inside the directory it is written from.
fn is_inside(path: &str) -> bool {
    !path.is_empty()
        && !path.contains('\\')
        && Path::new(path)
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
}

/// Runs a project's `mantra.lua` and every module it lists, and writes what they are. Gives the
/// file and its modules, and whether it changed.
pub(super) fn write_lock(directory: &Path, trusted: bool) -> Result<(PathBuf, Vec<Pin>, bool)> {
    let modules = Modules::of(directory, trusted);
    let root = modules
        .root
        .filter(|root| root.join(CONFIGURATION).is_file());
    let Some(root) = root else {
        bail!(
            "there is no {CONFIGURATION} in {} or above it",
            directory.display()
        );
    };
    let file = root.join(CONFIGURATION);
    if !trusted {
        bail!(
            "locking runs {} and the modules it lists; add `--trust-project` if you trust them",
            file.display()
        );
    }
    let source =
        std::fs::read_to_string(&file).with_context(|| format!("read {}", file.display()))?;
    let answer = Sandbox::answer(&source, CONFIGURATION, LIMITS, Determinism::Ordered)
        .map_err(|e| anyhow!("{e}"))?;
    let configuration: Configuration =
        serde_json::from_value(answer).with_context(|| format!("what {CONFIGURATION} returns"))?;
    if configuration.language != mantra_model_text::LANGUAGE_VERSION {
        bail!(
            "{CONFIGURATION} is for language {}, and this MANTRA reads {}",
            configuration.language,
            mantra_model_text::LANGUAGE_VERSION
        );
    }
    let mut pins: Vec<Pin> = bundled().iter().map(bundled_pin).collect();
    let mut extensions: Vec<Extension> = bundled().to_vec();
    let read = |path: &str| -> Result<String> {
        if !is_inside(path) {
            bail!("`{path}` is not a path inside {}", root.display());
        }
        std::fs::read_to_string(root.join(path)).with_context(|| format!("read {path}"))
    };
    for entry in &configuration.extensions {
        let path = match entry {
            Entry::Bundled(id) if bundled_text(id).is_some() => continue,
            Entry::Bundled(id) => bail!(
                "no extension `{id}` comes with MANTRA; a module of the project is written \
                 {{ path = \"{id}\" }}"
            ),
            Entry::Local(local) => &local.path,
        };
        let text = read(path)?;
        let extension = Module::load(&text, path)
            .map_err(|e| anyhow!("{e}"))?
            .extension;
        for other in &extensions {
            let meet = extension.meets(other);
            if other.id == extension.id || meet.is_some() {
                let why = meet.unwrap_or_else(|| "its id is the same".into());
                bail!(
                    "{path}: `{}` cannot stand beside `{}`: {why}",
                    extension.id,
                    other.id
                );
            }
        }
        pins.push(Pin {
            kind: ModuleKind::DslExtension,
            id: extension.id.clone(),
            version: extension.version.clone(),
            path: Some(path.clone()),
            sha256: compute_sha256(text.as_bytes()),
        });
        extensions.push(extension);
    }
    for Local { path } in &configuration.model_macros {
        let text = read(path)?;
        let said = mantra_macros::declaration(&text, path).map_err(|e| anyhow!("{e}"))?;
        if pins
            .iter()
            .any(|p| p.kind == ModuleKind::ModelMacro && p.id == said.id)
        {
            bail!("{path}: two package macros are `{}`", said.id);
        }
        pins.push(Pin {
            kind: ModuleKind::ModelMacro,
            id: said.id,
            version: said.version,
            path: Some(path.clone()),
            sha256: compute_sha256(text.as_bytes()),
        });
    }
    let lock = Lock {
        schema_version: LOCK_SCHEMA.into(),
        configuration_sha256: compute_sha256(source.as_bytes()),
        modules: pins,
    };
    let text = json_text(&lock)?;
    let file = root.join(LOCK);
    let changed = std::fs::read(&file).ok().as_deref() != Some(text.as_bytes());
    if changed {
        write_file_atomically(&file, text.as_bytes())?;
    }
    Ok((file, lock.modules, changed))
}

/// The Lua of a module that comes with MANTRA.
pub(super) fn source_of(id: &str) -> Result<&'static str> {
    bundled_text(id).ok_or_else(|| {
        let ids: Vec<&str> = BUNDLED.iter().map(|(id, _)| *id).collect();
        anyhow!(
            "no extension `{id}` comes with MANTRA; these do: {}",
            ids.join(", ")
        )
    })
}

/// The reference page: the language's own rows, then what comes with MANTRA beside it.
pub(super) fn reference() -> String {
    let mut out = mantra_model_text::reference();
    out.push_str(
        "\n## Extensions that come with MANTRA\n\nA document uses these without naming them. \
         `docs/model-text-extensions.md` says how they work and how to\nwrite another; `mantra dsl \
         extensions --source ID` prints the module itself.\n",
    );
    for extension in bundled() {
        out.push_str(&mantra_model_text::extension_reference(extension));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const LAB: &str = r#"
api_version = 1
extension = { id = "lab.x", version = "1", description = "x", declarations = {
  { id = "x", description = "x", heading = "Lab rows {name}", within = "Outputs",
    rows = { { name = "Value", key = "value", type = "expression" } }, writes = { "A" } } } }
"#;

    fn answer(body: &str, value: &str) -> Result<Vec<String>, String> {
        let text = format!("{LAB}function expand(out, call) {body} end");
        let arguments = json!({"names": {"name": "A"}, "rows": {"value": value}, "entries": []});
        let lines = expand(&text, "lab", "x", &arguments)?;
        Ok(lines.into_iter().map(|l| l.text).collect())
    }

    #[test]
    fn an_expression_keeps_its_meaning_under_every_operator() {
        // The value is the author's text, so what it stands in must bracket it where it is looser.
        let of = |body: &str, value: &str| {
            let body = format!("local v = call.rows.value; out:row('A', {body})");
            answer(&body, value).unwrap()[0].clone()
        };
        for (body, value, written) in [
            ("v * expr('k')", "a + b", "A = (a + b) * k"),
            ("v * expr('k')", "a * b", "A = a * b * k"),
            ("expr('k') - v", "a - b", "A = k - (a - b)"),
            ("expr('k') / v", "a * b", "A = k / (a * b)"),
            ("v ^ 2", "a * b", "A = (a * b) ^ 2"),
            ("v ^ 2", "-a", "A = (-a) ^ 2"),
            ("2 ^ v", "a ^ b", "A = 2 ^ (a ^ b)"),
            ("-v * 2", "a", "A = (-a) * 2"),
            ("v * 2", "exp(a + b)", "A = exp(a + b) * 2"),
            ("v * 2", "1e-3", "A = 1e-3 * 2"),
            ("v * 2", "K1e - 3", "A = (K1e - 3) * 2"),
            ("v + 0.1", "a", "A = a + 0.10000000000000001"),
        ] {
            assert_eq!(of(body, value), written, "{body} of {value}");
        }
    }

    #[test]
    fn a_module_cannot_answer_otherwise_the_second_time() {
        // Each run is a state of its own, so what a module keeps between calls is gone.
        let kept = "n = (n or 0) + 1; out:row('A', n)";
        assert_eq!(answer(kept, "a").unwrap(), ["A = 1"]);
        assert_eq!(
            answer("out:row('A', tostring({}))", "a").unwrap(),
            ["A = table"]
        );
    }

    #[test]
    fn the_two_kinds_of_module_are_told_apart() {
        let packaged = "api_version = 1\nmodule = { id = 'x', version = '1' }\n\
                        function expand() return {} end";
        let said = Module::load(packaged, "x.lua").err().unwrap();
        assert!(said.contains("package macro"), "{said}");
        let said = mantra_macros::declaration(LAB, "x.lua").unwrap_err();
        assert!(said.contains("language extension"), "{said}");
    }

    #[test]
    fn what_comes_with_mantra_loads_and_no_two_headings_meet() {
        let all = bundled();
        assert_eq!(all.len(), BUNDLED.len());
        for (i, one) in all.iter().enumerate() {
            assert_eq!(one.id, BUNDLED[i].0);
            assert!(all[..i].iter().all(|other| one.meets(other).is_none()));
        }
    }
}
