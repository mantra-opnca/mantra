#!/usr/bin/env python3
"""The census of issue #339 reads Rust as Rust: a `match` in a comment, a string or a test module is
not a routing site; a wildcard arm and a catch-all binding are flagged and an accessor is not; an
allowlist entry is held to the number of sites it names. Run by `just check`."""

import tempfile
import unittest
from pathlib import Path

import code_harmonization_census as census

SOURCE = r'''
//! match Kind::A { _ => 1 }  (a comment, not a match)
pub fn route(kind: OptimizerKind) -> u8 {
    let text = "match OptimizerKind::Rtr { _ => 0 }";
    let lifetime: &'static str = "x";
    let ch = '{';
    match kind {
        OptimizerKind::Rtr => 1,
        OptimizerKind::Bfgs | OptimizerKind::Lbfgs => { 2 }
        _ => 3,
    }
}

pub fn bound(kind: OptimizerKind) -> u8 {
    match kind {
        OptimizerKind::Rtr if true => 1,
        other => other as u8,
    }
}

impl LatentStructure {
    pub fn accessor(&self) -> Option<u8> {
        match self {
            Self::SingleLevel => Some(1),
            _ => None,
        }
    }
    pub fn every(&self) -> u8 {
        match self {
            Self::SingleLevel => 1,
            Self::Occasion => 2,
        }
    }
}

pub const NAME: &str = "LaplaceContinuous";
pub fn label() -> &'static str { "LaplaceContinuous" }
#[serde(rename = "LaplaceContinuous")]
pub struct Tagged;

pub fn is_log(label: &str) -> bool { label.starts_with("log_") }
pub fn effect(id: &str) -> Option<&str> { id.strip_prefix("ETA_").or(id.strip_suffix("_i")) }
pub fn cell(id: &str) -> bool { id.starts_with("omega[") || id == "ETA_CL" || id.starts_with("login") }
pub fn written() -> String { format!("log_{}", "ETA_CL") }

#[cfg(test)]
mod tests {
    fn hidden(kind: OptimizerKind) -> u8 { match kind { OptimizerKind::Rtr => 1, _ => 2 } }
    const ALSO: &str = "LaplaceContinuous";
    fn said(text: &str) -> bool { text.starts_with("log_") }
}
'''


class Census(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        root = Path(self.directory.name)
        path = root / "crates" / "mantra-demo" / "src" / "lib.rs"
        path.parent.mkdir(parents=True)
        path.write_bytes(SOURCE.encode())
        self.source = census.Source(root, path)

    def tearDown(self):
        self.directory.cleanup()

    def test_masking_keeps_offsets_and_drops_comments_and_strings(self):
        self.assertEqual(len(self.source.code), len(self.source.text))
        self.assertNotIn("match Kind::A", self.source.code)
        self.assertIn('"LaplaceContinuous"', self.source.text)
        values = [value for _, value in self.source.literals]
        self.assertIn("match OptimizerKind::Rtr { _ => 0 }", values)

    def test_wildcards_bindings_and_accessors_are_classified(self):
        sites = {(s["function"], tuple(s["enums"])): s for s in census.matches_in(self.source)}
        self.assertEqual(len(sites), 4, sites)
        route = sites[("route", ("OptimizerKind",))]
        self.assertTrue(route["wildcard"])
        self.assertEqual(route["arms"], 3)
        self.assertFalse(route["accessor"])
        self.assertTrue(sites[("bound", ("OptimizerKind",))]["wildcard"])
        accessor = sites[("accessor", ("LatentStructure",))]
        self.assertTrue(accessor["wildcard"] and accessor["accessor"])
        self.assertFalse(sites[("every", ("LatentStructure",))]["wildcard"])

    def test_test_modules_are_not_production(self):
        self.assertNotIn("hidden", {s["function"] for s in census.matches_in(self.source)})

    def test_a_literal_outside_its_constant_is_found_and_the_constant_owns_the_name(self):
        literals, constants, _ = census.literal_scan([self.source])
        self.assertEqual([(s["function"], s["value"]) for s in literals], [("label", "LaplaceContinuous")])
        self.assertEqual(constants, {"LaplaceContinuous": ["crates/mantra-demo/src/lib.rs::NAME"]})

    def test_a_name_convention_tested_in_production_is_found(self):
        sites = [(s["function"], s["value"]) for s in census.name_tests([self.source])]
        self.assertEqual(sites, [("is_log", "log_"), ("effect", "ETA_"), ("effect", "_i"), ("cell", "omega[")])

    def test_a_script_optimizer_list_is_held_to_the_catalog(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "crates/mantra-fit/src").mkdir(parents=True)
            (root / "crates/mantra-fit/src/catalog.rs").write_bytes(
                b'    OptimizerSpec {\n        name: "rtr",\n        aliases: &[alias("riemannian_trust_region")],\n'
                b'    },\n    OptimizerSpec {\n        name: "lbfgs",\n        aliases: &[],\n    },\n'
            )
            (root / "validation/scripts").mkdir(parents=True)
            (root / "validation/scripts/study.py").write_bytes(
                b'GOOD = ["rtr", "lbfgs", "riemannian_trust_region", "rtr@adaptive"]\n'
                b'ROW = ("rtr", "rtr", "lbfgs", "mode")\n'
                b'NOT_OPTIMIZERS = ["rtr", "plot"]\n'
                b'STALE = ("rtr", "lbfgs", "fisher-scoring")\n'
            )
            stale = census.script_optimizer_lists(root)
            self.assertEqual(
                stale,
                [{"file": "validation/scripts/study.py", "line": 4, "unknown": ["fisher-scoring"]}],
            )

    def test_an_allowlist_entry_is_held_to_its_site_count(self):
        sites = census.matches_in(self.source)
        report = {
            "match_sites": sites, "objective_literals": [], "objective_constants": {},
            "schema_constants_held_twice": {}, "crates_missing_from_repo_map": [],
            "crates_unmapped_by_reason": [], "name_tests": [],
        }
        base = {"objective_literal_allowlist": {}, "name_test_allowlist": {}, "schema_constant_allowlist": {}, "not_in_repo_map": {}}
        route = "crates/mantra-demo/src/lib.rs::route::OptimizerKind"
        bound = "crates/mantra-demo/src/lib.rs::bound::OptimizerKind"
        unlisted = census.problems(report, {**base, "wildcard_allowlist": {}})
        self.assertEqual(len(unlisted), 2, unlisted)
        exact = {route: {"sites": 1, "reason": "r"}, bound: {"sites": 1, "reason": "r"}}
        self.assertEqual(census.problems(report, {**base, "wildcard_allowlist": exact}), [])
        wrong = {**exact, route: {"sites": 2, "reason": "r"}}
        self.assertIn("names 2 site(s), the code holds 1", census.problems(report, {**base, "wildcard_allowlist": wrong})[0])
        stale = {**exact, "crates/x.rs::f::OptimizerKind": {"sites": 1, "reason": "r"}}
        self.assertIn("matches nothing", census.problems(report, {**base, "wildcard_allowlist": stale})[0])


if __name__ == "__main__":
    unittest.main()
