#!/usr/bin/env python3
"""Tests of the agent-context hook (`.claude/hooks/agent_context.py`).

Each test sends the hook the events Claude Code would, as JSON on its standard input, against a small
repository of its own and a state directory of its own. No command below is run: the hook reads it.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path

HOOK = Path(__file__).resolve().parents[2] / ".claude" / "hooks" / "agent_context.py"
SCIENTIFIC = ["AGENTS.md", "docs/agent-context/scientific-constraints.md"]
GRAMMAR = ["docs/agent-context/grammar-boundary.md"]
REPO_MAP = ["docs/agent-context/repo-map.md"]
FIT = "crates/mantra-fit/src/lib.rs"
CLI = "crates/mantra-cli/src/lib.rs"
MODEL = "schemas/model.schema.json"


class Hook(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.home = Path(holder.name).resolve()
        self.root, self.scratch = self.home / "repository", self.home / "scratch"
        for root in (self.root, self.home / "worktree"):
            for path in (*SCIENTIFIC, *GRAMMAR, *REPO_MAP, FIT, CLI, MODEL, "docs/fit.md",
                         "validation/study/fixtures/a.json", "validation/scripts/own.py"):
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                (root / path).write_bytes(b"one\ntwo\n")
        self.scratch.mkdir()
        (self.home / "state").mkdir()
        self.transcript = self.home / "transcripts" / "s1.jsonl"
        (self.transcript.with_suffix("") / "subagents").mkdir(parents=True)
        self.transcript.write_bytes(b"")
        self.uses = 0

    def send(self, name, tool=None, tool_input=None, agent=None, cwd=None, **more):
        event = {"session_id": "s1", "transcript_path": str(self.transcript), "cwd": str(cwd or self.root),
                 "hook_event_name": name, "tool_name": tool, "tool_input": tool_input or {}, **more}
        if agent:
            event["agent_id"] = agent
        run = subprocess.run([sys.executable, str(HOOK)], input=json.dumps(event), capture_output=True, text=True,
                             check=True, env={**os.environ, "TMPDIR": str(self.home / "state"),
                                              "CLAUDE_PROJECT_DIR": str(self.root)})
        self.assertEqual(run.stderr, "")
        return json.loads(run.stdout)["hookSpecificOutput"] if run.stdout else {}

    def read(self, *paths, root=None, first=1, count=2, total=2, agent=None):
        for path in paths:
            self.send("PostToolUse", "Read", {"file_path": str((root or self.root) / path)}, agent=agent,
                      tool_response={"file": {"startLine": first, "numLines": count, "totalLines": total}})

    def held(self, answer):
        return answer.get("permissionDecision") == "deny"

    def edit(self, path, root=None, agent=None):
        return self.held(self.send("PreToolUse", "Edit", {"file_path": str((root or self.root) / path)}, agent=agent))

    def bash(self, command, cwd=None):
        return self.held(self.send("PreToolUse", "Bash", {"command": command}, cwd=cwd))

    def compact(self, agent=None):
        path = self.transcript.with_suffix("") / "subagents" / f"agent-{agent}.jsonl" if agent else self.transcript
        now = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        with open(path, "a", newline="\n") as file:
            file.write(json.dumps({"type": "system", "subtype": "compact_boundary", "timestamp": now},
                                  separators=(",", ":")) + "\n")

    # reads

    def test_an_edit_waits_for_its_own_areas_files(self):
        self.assertTrue(self.edit(FIT))
        self.read(SCIENTIFIC[0])
        self.assertTrue(self.edit(FIT))
        self.read(SCIENTIFIC[1])
        self.assertFalse(self.edit(FIT))
        self.assertTrue(self.edit(MODEL))
        self.assertTrue(self.edit(CLI))
        self.assertFalse(self.edit("docs/fit.md"))

    def test_a_long_file_counts_once_every_line_was_read(self):
        self.read(*REPO_MAP, first=1, count=600, total=800)
        self.assertTrue(self.edit(CLI))
        self.read(*REPO_MAP, first=700, count=101, total=800)
        self.assertTrue(self.edit(CLI))
        self.read(*REPO_MAP, first=601, count=99, total=800)
        self.assertFalse(self.edit(CLI))

    def test_parallel_reads_are_all_recorded(self):
        for _ in range(4):
            runs = [subprocess.Popen(
                [sys.executable, str(HOOK)], stdin=subprocess.PIPE, text=True,
                env={**os.environ, "TMPDIR": str(self.home / "state"), "CLAUDE_PROJECT_DIR": str(self.root)})
                for _ in range(4)]
            for run, path in zip(runs, [*SCIENTIFIC, *GRAMMAR, *REPO_MAP]):
                run.stdin.write(json.dumps({
                    "session_id": "s1", "transcript_path": str(self.transcript), "hook_event_name": "PostToolUse",
                    "tool_name": "Read", "tool_input": {"file_path": str(self.root / path)},
                    "tool_response": {"file": {"startLine": 1, "numLines": 2, "totalLines": 2}}}))
            for run in runs:
                run.stdin.close()
            for run in runs:
                run.wait()
            self.assertEqual([self.edit(path) for path in (FIT, MODEL, CLI)], [False] * 3)
            self.compact()
            self.assertEqual([self.edit(path) for path in (FIT, MODEL, CLI)], [True] * 3)
            time.sleep(0.01)

    # compactions and agents

    def test_a_compaction_ends_only_its_own_agents_reads(self):
        self.read(*REPO_MAP)
        self.read(*REPO_MAP, agent="a1")
        self.compact(agent="a1")
        self.send("SessionStart", source="compact")
        self.assertFalse(self.edit(CLI))
        self.assertTrue(self.edit(CLI, agent="a1"))
        self.read(*REPO_MAP, agent="a1")
        self.assertFalse(self.edit(CLI, agent="a1"))
        self.compact()
        self.assertTrue(self.edit(CLI))
        self.assertFalse(self.edit(CLI, agent="a1"))

    def test_an_agents_read_is_not_the_sessions(self):
        self.read(*REPO_MAP, agent="a1")
        self.assertTrue(self.edit(CLI))
        self.assertTrue(self.edit(CLI, agent="a2"))

    def test_a_read_just_after_a_compaction_survives_a_late_reset(self):
        self.compact()
        time.sleep(0.01)
        self.read(*REPO_MAP)
        self.send("SessionStart", source="compact")
        self.assertFalse(self.edit(CLI))

    def test_a_compaction_no_transcript_shows_still_resets(self):
        self.read(*REPO_MAP)
        self.send("SessionStart", source="compact")
        self.assertTrue(self.edit(CLI))

    # worktrees

    def test_a_worktree_is_guarded_and_its_copy_counts(self):
        tree = self.home / "worktree"
        self.assertTrue(self.edit(CLI, root=tree))
        self.assertTrue(self.bash(f"sed -i '' s/a/b/ {tree / CLI}"))
        self.read(*REPO_MAP, root=tree)
        self.assertFalse(self.edit(CLI, root=tree))
        self.assertFalse(self.edit(CLI))

    # commands

    def test_commands_that_write_an_area_are_held(self):
        (self.scratch / "edit.py").write_bytes((
            f"R = '{self.root}/crates/'\ndef sub(p, a, b):\n    s = open(R + p).read(); open(R + p, 'w').write(s)\n"
            "sub('mantra-cli/src/lib.rs', 'one', 'two')\n").encode())
        (self.scratch / "argument.py").write_bytes(b"import sys\np = sys.argv[1]\nopen(p, 'w').write('x')\n")
        (self.scratch / "unsaid.py").write_bytes(
            b"import json\nfrom pathlib import Path\nfiles = json.load(open('list'))  # crates/mantra-cli/src/lib.rs\n"
            b"for f in files:\n    Path(f).write_bytes(b'x')\n")
        s, r = self.scratch, self.root
        cases = [
            (f"python3 {s}/edit.py", None),
            (f"S={s}; cd / && python3 $S/edit.py --write", None),
            (f"python3 {s}/argument.py {CLI}", None),
            (f"D=crates/mantra-cli/src; python3 {s}/argument.py $D/lib.rs", None),
            (f"python3 {s}/unsaid.py", None),
            (f"cat > {s}/new.py <<'E'\nopen('{CLI}', 'a').write('x')\nE\npython3 {s}/new.py", None),
            ("python3 - <<'E'\np = 'mantra-cli/src/lib.rs'\nopen(p, 'w').write('x')\nE", r / "crates"),
            ("cd crates/mantra-cli && sed -i '' 's/one/two/' src/lib.rs", None),
            ("F=crates/mantra-cli/src/lib.rs; sed -i '' s/one/two/ $F", None),
            ("for f in crates/*/src/lib.rs; do perl -pi -e 's/one/two/' $f; done", None),
            ("grep -rl one crates | xargs sed -i '' s/one/two/", None),
            ("cat > src/new.rs <<'E'\nfn a() {}\nE", r / "crates/mantra-cli"),
            (f"cp {s}/x schemas/", None),
            ("rm -rf crates", None),
            ("git checkout --ours schemas/model.schema.json", None),
            ("git apply <<'E'\n--- a/crates/mantra-cli/src/lib.rs\n+++ b/crates/mantra-cli/src/lib.rs\nE", None),
            ("bash -c 'echo x > crates/mantra-cli/src/lib.rs'", None),
        ]
        for command, cwd in cases:
            with self.subTest(command):
                self.assertTrue(self.bash(command, cwd))
        self.read(*SCIENTIFIC, *GRAMMAR, *REPO_MAP)
        for command, cwd in cases:
            with self.subTest(command, read=True):
                self.assertFalse(self.bash(command, cwd))

    def test_commands_that_only_name_an_area_go_through(self):
        s = self.scratch
        for command in [
            "grep -n one crates/mantra-cli/src/lib.rs > /dev/null 2>&1",
            f"cp crates/mantra-cli/src/lib.rs {s}/copy.rs",
            f"cat crates/mantra-cli/src/lib.rs | tee {s}/copy.rs",
            f"sed -i '' 's#crates/mantra-cli/src/lib.rs#x#' docs/fit.md",
            "python3 - <<'E'\np = 'docs/fit.md'\nt = open('crates/mantra-cli/src/lib.rs').read()\n"
            "open(p, 'w').write(t + 'crates/mantra-cli/src/lib.rs')\nE",
            "sed -i '' s/one/two/ validation/study/fixtures/a.json",
            f"cat > {s}/later.py <<'E'\nopen('crates/mantra-cli/src/lib.rs', 'w')\nE",
            "python3 validation/scripts/own.py crates/mantra-cli/src/lib.rs",
            "git commit -q -m 'Change crates/mantra-cli/src/lib.rs' && git diff --stat -- crates",
            "cargo test -p mantra-cli 2>&1 | tail -3",
        ]:
            with self.subTest(command):
                self.assertFalse(self.bash(command))

    # what a command changed

    def ran(self, change, cwd=None):
        self.uses += 1
        use = {"tool_use_id": f"t{self.uses}", "cwd": cwd}
        self.assertFalse(self.held(self.send("PreToolUse", "Bash", {"command": "just something"}, **use)))
        change()
        return self.send("PostToolUse", "Bash", {"command": "just something"}, **use).get("additionalContext", "")

    def test_a_change_the_text_did_not_show_is_reported(self):
        said = self.ran(lambda: (self.root / CLI).write_bytes(b"changed\n"))
        self.assertIn(CLI, said)
        self.assertIn(REPO_MAP[0], said)
        self.assertNotIn(SCIENTIFIC[1], said)
        self.assertEqual(self.ran(lambda: (self.root / "docs/fit.md").write_bytes(b"changed\n")), "")
        tree = self.home / "worktree"
        self.assertIn(CLI, self.ran(lambda: (tree / CLI).write_bytes(b"changed\n"), cwd=str(tree)))
        self.read(*REPO_MAP)
        self.assertEqual(self.ran(lambda: (self.root / CLI).write_bytes(b"again\n")), "")

    def test_the_hooks_own_failure_lets_work_go_on(self):
        for text in ("", "[]", '{"hook_event_name": "PreToolUse", "tool_name": "Edit", "tool_input": 3}'):
            run = subprocess.run([sys.executable, str(HOOK)], input=text, capture_output=True, text=True)
            self.assertEqual((run.returncode, run.stdout, run.stderr), (0, "", ""))


if __name__ == "__main__":
    unittest.main()
