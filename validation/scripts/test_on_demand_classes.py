#!/usr/bin/env python3
"""The class manifest check and the runner's class selection (issue #174). Run by `just check`."""

import unittest

import check_on_demand_classes as check

MANIFEST = {
    "classes": {"core": "", "heavy": ""},
    "not_studies": ["fmt"],
    "recipes": {"study": {"class": "core"}, "big": {"class": "heavy"}},
}


class Classes(unittest.TestCase):
    def test_a_complete_manifest_passes(self):
        self.assertEqual(check.problems({"study": {}, "big": {}, "fmt": {}}, MANIFEST), [])

    def test_a_recipe_without_a_class_is_named(self):
        self.assertIn("`new`", check.problems({"study": {}, "big": {}, "fmt": {}, "new": {}}, MANIFEST)[0])

    def test_an_entry_for_a_missing_recipe_is_named(self):
        found = check.problems({"study": {}, "fmt": {}}, MANIFEST)
        self.assertTrue(any("`big`" in line and "not a recipe" in line for line in found))

    def test_an_unknown_class_and_a_double_entry_are_named(self):
        manifest = {**MANIFEST, "recipes": {"study": {"class": "odd"}, "fmt": {"class": "core"}}, "not_studies": ["fmt"]}
        found = check.problems({"study": {}, "fmt": {}}, manifest)
        self.assertTrue(any("unknown class" in line for line in found))
        self.assertTrue(any("both a study and not one" in line for line in found))


if __name__ == "__main__":
    unittest.main()
