#!/usr/bin/env python3
"""The renderer registry is complete and its entries exist (issue #174). Run by `just check`."""

import json
import unittest
from pathlib import Path

import render_all

ROOT = Path(__file__).resolve().parents[2]


class Registry(unittest.TestCase):
    def setUp(self):
        self.registry = json.loads((ROOT / render_all.REGISTRY).read_text())

    def test_every_renderer_script_is_registered(self):
        self.assertEqual(render_all.unregistered(ROOT, self.registry), [])

    def test_a_missing_entry_is_named(self):
        without = [entry for entry in self.registry if entry["script"] != "render_basic.py"]
        self.assertEqual(render_all.unregistered(ROOT, without), ["render_basic.py"])

    def test_every_entry_names_a_script_that_exists(self):
        for entry in self.registry:
            command = render_all.command(ROOT, entry, check=True)
            self.assertTrue(Path(command[1]).is_file(), entry)

    def test_an_entry_that_writes_is_a_pure_renderer(self):
        for entry in self.registry:
            if entry.get("write", True):
                self.assertTrue(entry["script"].startswith("render_"), entry)


if __name__ == "__main__":
    unittest.main()
