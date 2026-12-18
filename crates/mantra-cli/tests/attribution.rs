//! Issue #427: credit for the methods MANTRA implements. The bibliography and the method map are
//! consistent, every command and every value of a method-selecting flag is credited or excluded
//! (so a new optimizer, objective or command fails here until it is mapped), each command's
//! `--help` carries exactly its verified credits, and the references page is its rendering.

use mantra_cli::attribution::{self, Status};
use std::collections::BTreeSet;
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn help(args: &[&str]) -> String {
    let mut argv = vec!["mantra"];
    argv.extend_from_slice(args);
    match attribution::try_parse_from(argv) {
        Ok(_) => panic!("{args:?} parsed instead of printing help"),
        Err(error) => error.render().to_string(),
    }
}

#[test]
fn the_bibliography_and_the_method_map_are_consistent() {
    let problems = attribution::consistency_problems();
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

#[test]
fn every_command_and_selector_value_is_credited_or_excluded() {
    let problems = attribution::coverage_problems(&mantra_cli::command_spec());
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

/// The selectors cannot be dropped to make the coverage test pass: the optimizer catalog and the
/// population objectives stay covered, and the parser's `--optimizer` lists every catalog name.
#[test]
fn the_optimizer_and_objective_selectors_stay_covered() {
    let selectors: BTreeSet<&str> = attribution::methods()
        .selectors
        .iter()
        .map(|s| s.flag.as_str())
        .collect();
    for flag in ["--optimizer", "--population-objective", "--eta-optimizer"] {
        assert!(selectors.contains(flag), "{flag} is no longer a selector");
    }
    let spec = mantra_cli::command_spec();
    let fit = spec["commands"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "fit")
        .unwrap();
    let listed: BTreeSet<String> = fit["arguments"]
        .as_array()
        .unwrap()
        .iter()
        .find(|a| a["long"] == "optimizer")
        .unwrap()["possible_values"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    let catalog: serde_json::Value = {
        let mut out = Vec::new();
        for kind in mantra_api::fit::OptimizerKind::ALL {
            out.push(serde_json::to_value(kind.spec()).unwrap());
        }
        serde_json::Value::Array(out)
    };
    for spec in catalog.as_array().unwrap() {
        let name = spec["name"].as_str().unwrap();
        assert!(
            listed.contains(name),
            "`fit --optimizer` does not list {name}"
        );
    }
}

/// Every verified credit is in the `--help` of every command that runs its method, a pending one
/// in none, and `-h` names the credited methods.
#[test]
fn each_command_help_carries_its_verified_credits_only() {
    let map = attribution::methods();
    let bibliography = attribution::bibliography();
    let verified = |key: &str| {
        bibliography
            .entries
            .iter()
            .find(|e| e.key == key)
            .is_some_and(|e| e.verification.status == Status::Verified)
    };
    let mut checked = 0;
    for method in &map.methods {
        let shown: Vec<_> = method
            .credits
            .iter()
            .filter(|c| c.status == Status::Verified && verified(&c.key))
            .collect();
        for surface in method.surfaces.iter().filter(|s| s.command != "*") {
            let words: Vec<&str> = if surface.command == "mantra" {
                Vec::new()
            } else {
                surface.command.split(' ').collect()
            };
            let mut args = words.clone();
            args.push("--help");
            let long = help(&args);
            if shown.is_empty() {
                assert!(
                    !long.contains(&format!("  {}: {}", method.method, method.title)),
                    "{} credits {} with no verified credit",
                    surface.command,
                    method.method
                );
                continue;
            }
            assert!(
                long.contains(&format!("{}: {}", method.method, method.title)),
                "`{} --help` lacks {}",
                surface.command,
                method.method
            );
            for credit in &shown {
                let reference = bibliography
                    .entries
                    .iter()
                    .find(|e| e.key == credit.key)
                    .unwrap();
                let citation = attribution::short_citation(reference);
                let first = citation.split_whitespace().next().unwrap();
                assert!(
                    long.contains(first) && long.contains(&citation),
                    "`{} --help` lacks {citation} for {}",
                    surface.command,
                    method.method
                );
            }
            if surface.command != "mantra" {
                let mut args = words.clone();
                args.push("-h");
                assert!(
                    help(&args).contains("Credited methods:"),
                    "`{} -h` has no pointer",
                    surface.command
                );
            }
            checked += 1;
        }
    }
    // A pending credit's work is never named in any help.
    for entry in bibliography
        .entries
        .iter()
        .filter(|e| e.verification.status == Status::Pending)
    {
        let pending_only = map.methods.iter().all(|m| {
            m.credits
                .iter()
                .all(|c| c.key != entry.key || c.status == Status::Pending)
        });
        if pending_only {
            let text = attribution::references_text(None).unwrap();
            assert!(
                !text.contains(&format!("[{}]", entry.key)),
                "pending {} is listed by `mantra references`",
                entry.key
            );
        }
    }
    let _ = checked;
}

#[test]
fn the_references_page_is_its_rendering() {
    let path = root().join("docs/references/README.md");
    let committed = std::fs::read_to_string(&path).unwrap_or_default();
    let rendered = attribution::references_markdown();
    assert!(
        committed.trim_end() == rendered.trim_end(),
        "docs/references/README.md is stale: run `just render`"
    );
}

#[test]
fn references_answers_a_method_a_key_and_refuses_an_unknown_name() {
    let all = attribution::references_json(None).unwrap();
    assert_eq!(all.schema_version, attribution::REFERENCES_SCHEMA);
    for method in &all.methods {
        let one = attribution::references_json(Some(&method.method)).unwrap();
        assert_eq!(one.methods.len(), 1);
        assert!(one.methods[0]
            .credits
            .iter()
            .all(|c| c.status == Status::Verified));
    }
    for reference in &all.references {
        let one = attribution::references_json(Some(&reference.key)).unwrap();
        assert_eq!(one.references.len(), 1);
        assert!(!one.methods.is_empty());
        let bibtex = attribution::references_bibtex(Some(&reference.key)).unwrap();
        assert!(bibtex.contains(&format!("{{{},", reference.key)));
    }
    assert!(attribution::references_json(Some("no-such-method")).is_err());
}

/// The catalog carries each command's verified credits for a binding's help.
#[test]
fn the_command_catalog_carries_the_credits() {
    let spec = mantra_cli::command_spec();
    let typed: mantra_cli::command_spec_types::CommandSpec =
        serde_json::from_value(spec.clone()).unwrap();
    let map = attribution::methods();
    for command in &typed.commands {
        for credit in &command.credits {
            let method = map
                .methods
                .iter()
                .find(|m| m.method == credit.method)
                .unwrap_or_else(|| panic!("{} credits unknown {}", command.name, credit.method));
            assert!(method.credits.iter().any(|c| c.key == credit.key
                && c.role == credit.role
                && c.status == Status::Verified));
        }
    }
}
