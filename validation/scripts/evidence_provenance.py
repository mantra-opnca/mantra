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

Under `just validation` (issue #321) the stamp is the tree the run started from, taken once by
`run_validation.py` and handed to every study in `MANTRA_EVIDENCE_PROVENANCE` (`pin`; it answers only
for the tree it was taken at, never for a throwaway repository a test stamps): the run itself
rewrites `validation/**/fixtures`, so a study asking git mid-run could see a sibling's write as a
change to the code, and a few hundred concurrent `git status` calls contend for the index lock.
Every git call here passes `--no-optional-locks`, so asking never writes the index.
"""

import json
import os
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
# The stamp of a whole validation run, as `pin` writes it; `crates/support/evidence_provenance.rs`
# reads the same variable.
PIN_VARIABLE = "MANTRA_EVIDENCE_PROVENANCE"


def _git(root, *args):
    try:
        done = subprocess.run(["git", "-C", str(root), "--no-optional-locks", *args],
                              capture_output=True, text=True)
    except OSError:
        return None
    return done.stdout if done.returncode == 0 else None


def from_git(root, scripts=True):
    """`{"head", "working_tree_dirty"}` asked of git now, whatever the environment holds."""
    head = _git(root, "rev-parse", "HEAD")
    paths = CODE_PATHS + (SCRIPT_PATHS if scripts else ())
    status = _git(root, "status", "--porcelain", "--", *paths)
    return {
        "head": head.strip() if head else None,
        "working_tree_dirty": None if status is None else bool(status.strip()),
    }


def pin(root):
    """The stamp of the tree at `root` for both kinds of study, as the value of `PIN_VARIABLE`."""
    code, scripts = from_git(root, scripts=False), from_git(root, scripts=True)
    return json.dumps({
        "root": str(pathlib.Path(root).resolve()),
        "head": code["head"],
        "working_tree_dirty": {"code": code["working_tree_dirty"], "scripts": scripts["working_tree_dirty"]},
    })


def pinned(text, root, scripts=True):
    """The stamp a pin holds for the tree at `root`, or `None` where it is not one or another tree's."""
    try:
        value = json.loads(text)
        head, dirty = value["head"], value["working_tree_dirty"]["scripts" if scripts else "code"]
        if pathlib.Path(value["root"]).resolve() != pathlib.Path(root).resolve():
            return None
    except (ValueError, TypeError, KeyError, OSError):
        return None
    if not (head is None or isinstance(head, str)) or not (dirty is None or isinstance(dirty, bool)):
        return None
    return {"head": head, "working_tree_dirty": dirty}


def provenance(root, scripts=True):
    """`{"head", "working_tree_dirty"}` for the tree at `root`; `scripts=False` for a Rust example.
    The run's pin where one is set, else git."""
    text = os.environ.get(PIN_VARIABLE)
    stamp = pinned(text, root, scripts) if text else None
    return stamp if stamp is not None else from_git(root, scripts)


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
