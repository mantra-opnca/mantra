#!/usr/bin/env python3
"""Hold an edit under an area of the repository until its long-form context was read this session.

CLAUDE.md is an index; the rules live in AGENTS.md and docs/agent-context/. This hook makes the
"read it before you edit" rule real:

- PostToolUse on Read: records that a required file was read (a partial read does not count).
- PreToolUse on Edit|Write|NotebookEdit: denies an edit under an area whose required files were not
  all read in this session, naming them. The edit goes through once they were.
- SessionStart after a compaction: forgets what was read, since the text left the context.

State is one small file per session under the system temporary directory. Any error lets the edit
through: the hook must never be the reason work stops.
"""
import json
import os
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
    for prefixes, label, files in AREAS:
        if relative.startswith(prefixes):
            missing = [path for path in files if path not in state]
            if missing:
                reason = (f"`{relative}` is under {label}. CLAUDE.md is only an index: before the first edit here "
                          f"in a session, read in full (Read tool, no offset or limit): {', '.join(missing)}. "
                          "Then repeat this edit. The file states the invariants, refusals and past defects this "
                          "area's changes must respect.")
                print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                                         "permissionDecisionReason": reason}}))
            return


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001 - never block work on the hook's own failure
        pass
