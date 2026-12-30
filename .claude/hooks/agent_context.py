#!/usr/bin/env python3
"""Hold an edit under an area of the repository until its long-form context was read this session.

CLAUDE.md is an index; the rules live in AGENTS.md and docs/agent-context/. This hook makes the
"read it before you edit" rule real:

- PostToolUse on Read: records that a required file was read (a partial read does not count).
- PreToolUse on Edit|Write|NotebookEdit: denies an edit under an area whose required files were not
  all read in this session, naming them. The edit goes through once they were.
- PreToolUse on Bash: the same for a shell command that writes files and names a path under an
  area (a script that opens a file for writing, `sed -i`, `perl -i`, `tee`, `patch`, `git apply`,
  `git checkout --`, `git restore`, a redirect, `cp`, `mv` or `rm` onto such a path). An edit made
  by a script is an edit. The test is by the command's text, so it errs toward asking for the
  read: a command that writes elsewhere and only reads the area is held too. A path built from a
  shell variable is not seen; do not rely on that.
- SessionStart after a compaction: forgets what was read, since the text left the context.

State is one small file per session under the system temporary directory. Any error lets the edit
through: the hook must never be the reason work stops.
"""
import json
import os
import re
import sys
import tempfile
from pathlib import Path

SCIENTIFIC = ["AGENTS.md", "docs/agent-context/scientific-constraints.md"]
GRAMMAR = ["docs/agent-context/grammar-boundary.md"]
REPO_MAP = ["docs/agent-context/repo-map.md"]
# Longest prefix first within a group; the first match decides.
AREAS = [
    (("crates/mantra-engine/", "crates/mantra-information/", "crates/mantra-fit/", "crates/mantra-geometry/",
      "crates/mantra-manifolds/"), "scoring, fitting, sampling, information and geometry code", SCIENTIFIC),
    (("crates/mantra-model/", "crates/mantra-authoring/", "crates/mantra-data/", "schemas/", "fixtures/"),
     "the grammar, compiler, plan, events and fixtures", GRAMMAR),
    (("crates/",), "any other crate", REPO_MAP),
]
REQUIRED = sorted({path for _, _, files in AREAS for path in files})

# A path under an area, as a shell command or a script inside it spells one.
GUARDED = re.compile(r"(?<![\w.-])((?:crates/[\w.-]+|schemas|fixtures)/[\w./-]*)")
# What in a command's text writes a file whatever its target is spelled as.
WRITES = re.compile(
    r"""open\([^)\n]*,\s*['"][wax+]"""  # open(path, "w")
    r"""|\.write_(?:text|bytes)\(|\bshutil\.(?:copy|move|rmtree)|\bos\.(?:remove|rename|replace|unlink)\("""
    r"""|\bfs::write\b|\bwriteFile"""
    r"""|\bsed\s+(?:-[a-zA-Z]*i|--in-place)|\bperl\s+-[a-zA-Z]*i|\btee\b|\bpatch\s"""
    r"""|\bgit\s+(?:apply|am|restore|checkout\s[^;&|\n]*--|stash\s+(?:pop|apply))"""
)
# A redirect, copy, move or removal aimed at an area by a path written out.
AIMED = re.compile(
    r""">{1,2}\s*["']?[^\s"';&|]*(?:crates/[\w.-]+|schemas|fixtures)/"""
    r"""|\b(?:mv|rm|truncate)\s[^;&|\n]*(?:crates/[\w.-]+|schemas|fixtures)/"""
    r"""|\bcp\s[^;&|\n]*\s["']?[^\s"';&|]*(?:crates/[\w.-]+|schemas|fixtures)/[^\s"';&|]*["']?\s*(?:$|[;&|\n])"""
)


def missing_for(relative, state):
    """The area's label and the required files not yet read, for a path under an area."""
    for prefixes, label, files in AREAS:
        if relative.startswith(prefixes):
            return label, [path for path in files if path not in state]
    return None, []


def deny(reason):
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                             "permissionDecisionReason": reason}}))


def shell(command, state):
    """Hold a command that writes files and names a path under an area whose files were not read."""
    if not (WRITES.search(command) or AIMED.search(command)):
        return
    named, missing = [], []
    for path in dict.fromkeys(GUARDED.findall(command)):
        _, absent = missing_for(path, state)
        if absent:
            named.append(path)
            missing += [file for file in absent if file not in missing]
    if missing:
        deny(f"This command writes files and names {', '.join(f'`{path}`' for path in named[:4])}, under an area "
             "whose long-form context was not read in this session (a compaction resets it). An edit made by a "
             f"script is an edit: first read in full (Read tool, no offset or limit): {', '.join(sorted(missing))}. "
             "Then repeat the command.")


def main():
    event = json.load(sys.stdin)
    root = Path(os.environ.get("CLAUDE_PROJECT_DIR") or event.get("cwd") or ".").resolve()
    state_path = Path(tempfile.gettempdir()) / "mantra-agent-context" / f"{event.get('session_id', 'unknown')}.json"
    name = event.get("hook_event_name")
    if name == "SessionStart":
        if event.get("source") == "compact":
            state_path.unlink(missing_ok=True)
        return
    state = json.loads(state_path.read_text()) if state_path.exists() else []
    if name == "PreToolUse" and event.get("tool_name") == "Bash":
        shell((event.get("tool_input") or {}).get("command") or "", state)
        return
    target = (event.get("tool_input") or {}).get("file_path") or (event.get("tool_input") or {}).get("notebook_path")
    if not target:
        return
    try:
        relative = Path(target).resolve().relative_to(root).as_posix()
    except ValueError:
        return
    if name == "PostToolUse":
        tool_input = event.get("tool_input") or {}
        whole = not tool_input.get("offset") and not tool_input.get("limit")
        if relative in REQUIRED and whole and relative not in state:
            state_path.parent.mkdir(parents=True, exist_ok=True)
            state_path.write_text(json.dumps(sorted([*state, relative])))
        return
    label, missing = missing_for(relative, state)
    if missing:
        deny(f"`{relative}` is under {label}. CLAUDE.md is only an index: before the first edit here "
             f"in a session, read in full (Read tool, no offset or limit): {', '.join(missing)}. "
             "Then repeat this edit. The file states the invariants, refusals and past defects this "
             "area's changes must respect.")


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001 - never block work on the hook's own failure
        pass
