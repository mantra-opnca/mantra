//! Which build of `mantra` this is (issue #465): the commit and the state of its tree, as
//! `build.rs` found them, the enabled features, and a digest of the command surface. `mantra
//! commands` and `mantra --version --verbose` print them. No result, report, bundle or hash reads
//! any of them.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// The state of the files a build read against its commit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TreeState {
    /// Every file the build read is the commit's own.
    Clean,
    /// One of them is not.
    Modified,
    /// Built without git, or outside a repository that tracks the source.
    Unknown,
}

/// The build a binary or a library is.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BuildIdentity {
    /// The full hash of the commit it was built from, or `unknown`.
    pub commit: String,
    pub tree: TreeState,
    /// The enabled features of the `mantra-cli` crate, sorted.
    pub features: Vec<String>,
}

impl BuildIdentity {
    pub fn of_this_build() -> Self {
        Self {
            commit: env!("MANTRA_BUILD_COMMIT").to_string(),
            tree: match env!("MANTRA_BUILD_TREE") {
                "clean" => TreeState::Clean,
                "modified" => TreeState::Modified,
                _ => TreeState::Unknown,
            },
            features: [
                ("device-cuda", cfg!(feature = "device-cuda")),
                ("kernel-jit", cfg!(feature = "kernel-jit")),
                ("model-text", cfg!(feature = "model-text")),
            ]
            .into_iter()
            .filter(|(_, enabled)| *enabled)
            .map(|(name, _)| name.to_string())
            .collect(),
        }
    }
}

/// What a caller can pass and what it gets back: the parts of the command catalog the surface
/// digest reads. Help, credits, value names and documents say how a command is described, and the
/// version and the build which binary describes it.
const COMMAND_SURFACE: [&str; 3] = ["name", "interactive", "result"];
const ARGUMENT_SURFACE: [&str; 10] = [
    "id",
    "long",
    "positional",
    "required",
    "action",
    "min_values",
    "max_values",
    "value_type",
    "default_values",
    "possible_values",
];

/// SHA-256 of the command surface of a catalog: equal between two builds that take the same
/// commands and arguments, in whatever order they declare them.
pub fn surface_digest(global: &[Value], commands: &[Value]) -> String {
    let kept = |value: &Value, keys: &[&str]| -> serde_json::Map<String, Value> {
        keys.iter()
            .map(|key| (key.to_string(), value[*key].clone()))
            .collect()
    };
    let arguments = |arguments: &[Value]| -> Vec<Value> {
        let mut arguments: Vec<Value> = arguments
            .iter()
            .map(|argument| kept(argument, &ARGUMENT_SURFACE).into())
            .collect();
        arguments.sort_by_key(|argument| argument["id"].to_string());
        arguments
    };
    let mut entries: Vec<Value> = commands
        .iter()
        .map(|command| {
            let mut entry = kept(command, &COMMAND_SURFACE);
            let own = command["arguments"]
                .as_array()
                .map_or(&[][..], Vec::as_slice);
            entry.insert("arguments".to_string(), arguments(own).into());
            entry.into()
        })
        .collect();
    entries.sort_by_key(|entry| entry["name"].to_string());
    let surface = json!({"global": arguments(global), "commands": entries});
    let hash = mantra_api::data::canonical_hash(&surface).expect("a JSON value is canonical");
    format!("sha256:{}", hash.trim_start_matches("sha256:"))
}

/// What `mantra --version --verbose` prints after the program's name.
pub fn verbose_version() -> String {
    let build = BuildIdentity::of_this_build();
    let spec = crate::command_spec();
    let tree = match build.tree {
        TreeState::Clean => "clean",
        TreeState::Modified => "modified",
        TreeState::Unknown => "unknown",
    };
    let features = if build.features.is_empty() {
        "none".to_string()
    } else {
        build.features.join(", ")
    };
    format!(
        "{}\ncommit: {}\ntree: {tree}\nfeatures: {features}\nsurface: {}",
        env!("CARGO_PKG_VERSION"),
        build.commit,
        spec["surface"].as_str().unwrap_or_default(),
    )
}

/// Whether the arguments after the program's name are `--version --verbose`, in either order and
/// spelling, and nothing else: clap answers `--version` before it reads another flag.
pub fn asks_for_verbose_version(arguments: &[std::ffi::OsString]) -> bool {
    let is = |argument: &std::ffi::OsString, long: &str, short: &str| {
        argument == long || argument == short
    };
    matches!(arguments, [a, b]
        if (is(a, "--version", "-V") && is(b, "--verbose", "-v"))
            || (is(b, "--version", "-V") && is(a, "--verbose", "-v")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn digest(spec: &Value) -> String {
        surface_digest(
            spec["global"].as_array().unwrap(),
            spec["commands"].as_array().unwrap(),
        )
    }

    /// The digest moves with what a caller can pass, and with nothing else.
    #[test]
    fn the_surface_digest_reads_the_command_surface_alone() {
        let spec = crate::command_spec();
        let whole = digest(&spec);
        assert_eq!(spec["surface"], whole);

        let mut described = spec.clone();
        described["version"] = "9.9.9".into();
        described["build"]["commit"] = "another".into();
        let commands = described["commands"].as_array_mut().unwrap();
        commands.reverse();
        for command in commands {
            command["about"] = "other words".into();
            command["credits"] = json!([]);
            for argument in command["arguments"].as_array_mut().unwrap() {
                argument["help"] = Value::Null;
                argument["value_name"] = "OTHER".into();
                argument.as_object_mut().unwrap().remove("documents");
            }
        }
        assert_eq!(digest(&described), whole);

        for (key, value) in [
            ("long", json!("--other")),
            ("required", json!("changed")),
            ("value_type", json!("other")),
            ("default_values", json!(["other"])),
            ("possible_values", json!(["other"])),
        ] {
            let mut changed = spec.clone();
            changed["commands"][0]["arguments"][0][key] = value;
            assert_ne!(digest(&changed), whole, "{key}");
        }
        let mut changed = spec.clone();
        changed["commands"].as_array_mut().unwrap().pop();
        assert_ne!(digest(&changed), whole);
    }
}
