//! A small program over `.mantra` documents, until `mantra dsl` exists (issue #503).
//!
//! `check FILE`, `fmt FILE [--write]`, `export MODEL.json`, `build FILE` and `reference`, the page
//! of every readable row. It writes to standard output, except `fmt --write`, which rewrites the
//! file it read.

use std::process::ExitCode;

use mantra_model_text::{analyze, export, format, reference, Severity};

const USAGE: &str =
    "usage: dsl check FILE | fmt FILE [--write] | export MODEL.json | build FILE | reference";

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let words: Vec<&str> = arguments.iter().map(String::as_str).collect();
    let (command, path, write) = match words.as_slice() {
        ["reference"] => {
            print!("{}", reference());
            return ExitCode::SUCCESS;
        }
        [command @ ("check" | "export" | "build" | "fmt"), path] => (*command, *path, false),
        ["fmt", path, "--write"] => ("fmt", *path, true),
        _ => {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) => {
            eprintln!("{path}: {error}");
            return ExitCode::FAILURE;
        }
    };
    match command {
        "export" => {
            let loaded = mantra_model::load_model_package(text.as_bytes())
                .map_err(|e| e.to_string())
                .and_then(|loaded| export(&loaded.package).map_err(|e| e.to_string()));
            match loaded {
                Ok(document) => print!("{document}"),
                Err(error) => {
                    eprintln!("{path}: {error}");
                    return ExitCode::FAILURE;
                }
            }
        }
        "fmt" => {
            let formatted = format(&text);
            if !formatted.kept.is_empty() {
                eprintln!("{path}: {} rows left as written", formatted.kept.len());
            }
            if !write {
                print!("{}", formatted.text);
            } else if let Err(error) = std::fs::write(path, &formatted.text) {
                eprintln!("{path}: {error}");
                return ExitCode::FAILURE;
            }
        }
        _ => {
            let analysis = analyze(&text, 1);
            for diagnostic in &analysis.diagnostics {
                if command == "check" || diagnostic.severity == Severity::Error {
                    eprintln!("{}", diagnostic.render(path, &text));
                }
            }
            let Some(compiled) = &analysis.compiled else {
                eprintln!("{path}: not a model yet");
                return ExitCode::FAILURE;
            };
            if command == "check" {
                println!("{path}: compiles, semantic hash {}", compiled.semantic_hash);
            } else {
                let package = analysis
                    .package
                    .as_ref()
                    .expect("a compiled document has a package");
                println!(
                    "{}",
                    serde_json::to_string_pretty(package).expect("a package serializes")
                );
            }
        }
    }
    ExitCode::SUCCESS
}
