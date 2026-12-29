#!/usr/bin/env python3
"""The timed recipe hands its studies the programs its own prologue built, and no older ones."""

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import release  # noqa: E402
import time_recipe  # noqa: E402


class UsePrebuilt(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.manifest = self.root / release.MANIFEST

    def tearDown(self):
        self.directory.cleanup()

    def write(self):
        self.manifest.parent.mkdir(parents=True, exist_ok=True)
        self.manifest.write_bytes(b"{}")

    def test_no_manifest_leaves_studies_on_cargo(self):
        environment = {}
        time_recipe.use_prebuilt(self.root, environment, 0)
        self.assertEqual(environment, {})

    def test_a_manifest_this_run_wrote_is_named(self):
        since = time.time_ns() - 1_000_000_000
        self.write()
        environment = {}
        time_recipe.use_prebuilt(self.root, environment, since)
        self.assertEqual(environment, {release.PREBUILT: str(self.manifest)})

    def test_an_earlier_runs_manifest_is_not_trusted(self):
        self.write()
        old = time.time() - 3600
        os.utime(self.manifest, (old, old))
        environment = {}
        time_recipe.use_prebuilt(self.root, environment, time.time_ns())
        self.assertEqual(environment, {})

    def test_an_exported_manifest_is_kept(self):
        self.write()
        environment = {release.PREBUILT: "elsewhere.json"}
        time_recipe.use_prebuilt(self.root, environment, 0)
        self.assertEqual(environment, {release.PREBUILT: "elsewhere.json"})


if __name__ == "__main__":
    unittest.main()
