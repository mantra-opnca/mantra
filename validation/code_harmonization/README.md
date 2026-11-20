# Code harmonization census

Issue #339's census of who owns each cross-cutting contract and where the code re-expresses one.
The report is [`docs/code-harmonization-g3.md`](../../docs/code-harmonization-g3.md).

- [`classification.json`](classification.json) is written by hand. It holds the contract families,
  the finding register, the intentional-duplication register, the artifact lineage table, and the
  allowlists. Every allowlist entry is an anchor (`<file>::<enclosing fn>::<enum or name>`), the
  number of sites it covers, and a reason.
- [`reports/inventory.json`](reports/inventory.json) is what
  `validation/scripts/code_harmonization_census.py` reads from the source, stamped with the revision
  it read. It covers:
  - the crate graph;
  - every match over a catalog enum, with its wildcard arms;
  - objective names written as literals;
  - schema constants;
  - the consumers of each contract's types;
  - change fan-out per issue.

  Rerun it with `just code-harmonization-census`. It is on demand because its line numbers move with
  every commit.
- `just check` runs the census with `--check`, which compares anchors only. It fails on any of these:
  - a wildcard arm over a catalog enum that is not an accessor and is not allowlisted;
  - an objective literal outside the constant that owns it;
  - a schema identifier held by two constants;
  - a workspace crate missing from CLAUDE.md's repo map;
  - an allowlist entry whose count no longer matches the code.

  An accessor is a match with one variant arm and a wildcard returning `None`.
