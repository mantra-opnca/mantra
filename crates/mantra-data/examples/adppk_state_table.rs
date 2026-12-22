//! The ADPPK state table and event fingerprints for `validation/adppk_binding` (issue #428).
//!
//! `adppk_state_table states` prints every combination of facts and policy with the rule that
//! decides it, one JSON array a line, for the study's independent statement of the rules to be
//! held to. `adppk_state_table fingerprint EVENTS` prints a document's semantic fingerprint.

use mantra_data::adppk::state::{all_facts, all_policies, resolve};
use mantra_data::adppk::RULES;
use mantra_data::{load_event_document, semantic_fingerprint};
use serde_json::json;
use std::io::Write;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["states"] => {
            for policy in all_policies() {
                for facts in all_facts() {
                    let rule = resolve(facts, policy);
                    let line = json!([facts, policy, rule.id(), rule.state()]);
                    writeln!(out, "{line}")?;
                }
            }
        }
        ["rules"] => {
            for rule in RULES {
                let line = json!({"rule": rule.id(), "state": rule.state(), "guide": rule.guide(),
                    "describe": rule.describe()});
                writeln!(out, "{line}")?;
            }
        }
        ["fingerprint", path] => {
            let loaded = load_event_document(&std::fs::read(path)?)?;
            writeln!(out, "{}", semantic_fingerprint(&loaded.document)?)?;
        }
        _ => return Err("usage: adppk_state_table states|rules|fingerprint EVENTS".into()),
    }
    Ok(())
}
