#!/usr/bin/env python3
"""The revision a study's report was computed at (issue #279).

An on-demand study is not rerun by `just validation`, so nothing notices when the code under it
moves. Its report therefore says what it was computed from, in two top-level fields:

    "head": "<40 hex>"            the commit checked out when the study ran
    "working_tree_dirty": false   whether anything that can change a result differed from it

`working_tree_dirty` looks only at the paths a result can depend on (`CODE_PATHS`, and
`SCRIPT_PATHS` for a study a script computes), untracked files included. The whole tree would be
the wrong test: a study's own report is a modification the moment it is written, so every second
run would call itself dirty. A report committed with `working_tree_dirty: true` says that no
revision reproduces it; commit the code, run the study, then commit the report.

Both fields are `null` where git cannot answer (an exported tree). `crates/support/
evidence_provenance.rs` is the same rule for a Rust example, and `test_evidence_provenance.py`
holds the two path lists equal. `evidence_age.py` reads the stamp back.
"""

import json
import pathlib
import subprocess

# What a result computed by the workspace can depend on.
CODE_PATHS = (
    "crates",
    "Cargo.toml",
    "Cargo.lock",
    "rust-toolchain.toml",
    "fixtures",
    ":(glob)validation/**/fixtures/**",
)
# What a result computed by a script can depend on as well.
SCRIPT_PATHS = ("validation/scripts", ":(glob)validation/**/*.py", "adapters")


def _git(root, *args):
    try:
        done = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
    except OSError:
        return None
    return done.stdout if done.returncode == 0 else None


def provenance(root, scripts=True):
    """`{"head", "working_tree_dirty"}` for the tree at `root`; `scripts=False` for a Rust example."""
    head = _git(root, "rev-parse", "HEAD")
    paths = CODE_PATHS + (SCRIPT_PATHS if scripts else ())
    status = _git(root, "status", "--porcelain", "--", *paths)
    return {
        "head": head.strip() if head else None,
        "working_tree_dirty": None if status is None else bool(status.strip()),
    }


def stamp(report, root, scripts=True):
    """Adds the stamp to a report about to be written, and returns the report."""
    report.update(provenance(root, scripts))
    return report


def read_stamp(path):
    """`(head, working_tree_dirty)` of a report file, or `None` if it carries no stamp.

    The bytes are searched before anything is parsed: most reports carry none, and some are large.
    """
    raw = pathlib.Path(path).read_bytes()
    if b'"working_tree_dirty"' not in raw or b'"head"' not in raw:
        return None
    try:
        report = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(report, dict) or not isinstance(report.get("head"), str):
        return None
    return report["head"], report.get("working_tree_dirty")


def describe(report):
    """The stamp as a phrase for a generated README."""
    head, dirty = report.get("head"), report.get("working_tree_dirty")
    if not head:
        return "a tree git could not name"
    if dirty:
        return f"a working tree based at `{head[:10]}` with uncommitted changes to the code"
    return f"`{head[:10]}`"
