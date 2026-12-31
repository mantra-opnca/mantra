#!/usr/bin/env python3
"""Hold an edit under an area of the repository until its long-form context was read this session.

CLAUDE.md is an index; the rules live in AGENTS.md and docs/agent-context/. This hook makes the
"read it before you edit" rule real, in the main checkout and in any worktree of it:

- PostToolUse on Read: records which lines of a required file were read. The file counts once its
  reads cover every line, so the first page of a long file is not the file.
- PreToolUse on Edit|Write|NotebookEdit: denies an edit under an area whose required files were not
  all read, naming them. The edit goes through once they were.
- PreToolUse on Bash: the same for a command that would write under an area. It reads what the
  command writes to (`shell_writes`): redirects, `sed -i`, `cp`, `rm`, `git apply` and the like, and
  the code of an inline, heredoc or scratch script. Naming an area without writing there is fine. A
  script kept in the repository is the project's own tooling and is not read.
- PostToolUse on Bash: looks at the files instead of the text. Where a command changed files under
  an area whose context was not read, it says so, whatever the command was spelled like. A command
  left running in the background is not seen by this.

A read belongs to the agent that made it (the main session, or one subagent) and stops counting at
that agent's next compaction, whose time is read from the agent's own transcript.

State is one directory per session and agent under the system temporary directory, one file per read,
so that parallel reads cannot overwrite each other. Any error lets the edit through: the hook must
never be the reason work stops.
"""
import ast
import glob
import itertools
import json
import mmap
import os
import re
import shlex
import shutil
import sys
import tempfile
import time
import warnings
from datetime import datetime
from pathlib import Path

SCIENTIFIC = ["AGENTS.md", "docs/agent-context/scientific-constraints.md"]
GRAMMAR = ["docs/agent-context/grammar-boundary.md"]
REPO_MAP = ["docs/agent-context/repo-map.md"]
# The first match decides.
AREAS = [
    (("crates/mantra-engine/", "crates/mantra-information/", "crates/mantra-fit/", "crates/mantra-geometry/",
      "crates/mantra-manifolds/"), "scoring, fitting, sampling, information and geometry code", SCIENTIFIC),
    (("crates/mantra-model/", "crates/mantra-authoring/", "crates/mantra-data/", "schemas/", "fixtures/"),
     "the grammar, compiler, plan, events and fixtures", GRAMMAR),
    (("crates/",), "any other crate", REPO_MAP),
]
GUARDED_DIRECTORIES = ("crates", "schemas", "fixtures")
REQUIRED = sorted({path for _, _, files in AREAS for path in files})
STATE = Path(tempfile.gettempdir()) / "mantra-agent-context"
MOST_VALUES = 64


# ---- the repository ----

def in_repository(path):
    """A path's place in the checkout or worktree that holds it: (root, relative path), or None."""
    path = Path(os.path.realpath(path))
    for root in path.parents:
        if (root / GRAMMAR[0]).is_file():
            return root, path.relative_to(root).as_posix()
    return None


def area_of(relative):
    """The label and required files of the area a path is in; a whole guarded tree needs them all."""
    if relative == "crates":
        return "every crate", REQUIRED
    for prefixes, label, files in AREAS:
        if f"{relative}/".startswith(prefixes):
            return label, files
    return None, []


# ---- what was read ----

def last_compaction(transcript):
    """The time of the last compaction a transcript records, or None."""
    try:
        with open(transcript, "rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as text:
            at = text.rfind(b'"subtype":"compact_boundary"')
            if at < 0:
                return None
            start, end = text.rfind(b"\n", 0, at) + 1, text.find(b"\n", at)
            line = text[start:end if end >= 0 else len(text)]
        return datetime.fromisoformat(json.loads(line)["timestamp"].replace("Z", "+00:00")).timestamp()
    except (OSError, ValueError, KeyError):
        return None


class Reader:
    """One agent of a session and the required files it has read since its last compaction."""

    def __init__(self, event):
        agent = event.get("agent_id")
        self.directory = STATE / str(event.get("session_id", "unknown")) / str(agent or "main")
        self.transcript = event.get("transcript_path") or ""
        if agent and self.transcript and Path(self.transcript).stem != f"agent-{agent}":
            own = Path(self.transcript).with_suffix("") / "subagents" / f"agent-{agent}.jsonl"
            self.transcript = str(own)

    def record(self, relative, first, last, total):
        self.directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", dir=self.directory, prefix="read-", suffix=".tmp", delete=False) as file:
            json.dump({"path": relative, "first": first, "last": last, "total": total, "at": time.time()}, file)
        os.replace(file.name, file.name[:-4] + ".json")

    def read(self):
        """The required files whose every line was read since the last compaction."""
        since = last_compaction(self.transcript) or 0.0
        spans = {}
        for file in self.directory.glob("read-*.json"):
            entry = json.loads(file.read_text())
            if entry["at"] > since:
                spans.setdefault((entry["path"], entry["total"]), []).append((entry["first"], entry["last"]))
        whole = set()
        for (path, total), parts in spans.items():
            reached = 0
            for first, last in sorted(parts):
                if first <= reached + 1:
                    reached = max(reached, last)
            if reached >= total:
                whole.add(path)
        return whole

    def missing(self, relatives):
        """The paths of `relatives` whose context was not read, and the files to read for them."""
        read, named, files = self.read(), [], []
        for relative in dict.fromkeys(relatives):
            absent = [path for path in area_of(relative)[1] if path not in read]
            if absent:
                named.append(relative)
                files += [path for path in absent if path not in files]
        return named, sorted(files)


def record_read(event, reader):
    tool_input = event.get("tool_input") or {}
    place = in_repository(tool_input.get("file_path") or "")
    if not place or place[1] not in REQUIRED:
        return
    response = event.get("tool_response")
    file = response.get("file") if isinstance(response, dict) else None
    if isinstance(file, dict) and file.get("totalLines"):
        first = file.get("startLine") or 1
        reader.record(place[1], first, first + (file.get("numLines") or 0) - 1, file["totalLines"])
    elif not tool_input.get("offset") and not tool_input.get("limit"):
        reader.record(place[1], 1, 1, 1)


# ---- what a script writes ----

# What in a script's text writes a file, where its language is not Python.
WRITES = re.compile(
    r"""open\([^)\n]*['"][wax+]|\.write_(?:text|bytes)\(|\bshutil\.|\bos\.(?:remove|rename|replace|unlink)\("""
    r"""|\bfs::write\b|\bwriteFile|\bFile\.write\b|\bopen\s*\(?\s*(?:my\s+)?\$?\w+\s*,\s*['"]\s*[>+]"""
)


# Functions that give back the paths they are given.
SAME_PATHS = {"str", "sorted", "list", "set", "tuple", "reversed", "enumerate", "zip", "chain", "abspath", "realpath",
              "expanduser", "normpath", "fspath"}


def product(parts, join="".join):
    return [join(values) for values in itertools.islice(itertools.product(*parts), MOST_VALUES)]


class PythonWrites:
    """The paths a Python program writes, as patterns with `*` for what its text does not say."""

    def __init__(self, tree, arguments):
        self.names, self.arguments, self.paths, self.commands = {}, arguments, [], []
        functions = {node.name: [a.arg for a in node.args.args] for node in ast.walk(tree)
                     if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    self.bind(target, node.value)
            elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value:
                self.bind(node.target, node.value)
            elif isinstance(node, (ast.For, ast.comprehension)):
                self.bind(node.target, node.iter)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in functions:
                for name, value in zip(functions[node.func.id], node.args):
                    self.names.setdefault(name, []).append(value)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                self.call(node)

    def bind(self, target, value):
        if isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List)) \
                and len(target.elts) == len(value.elts):
            for one, its in zip(target.elts, value.elts):
                self.bind(one, its)
            return
        for name in ast.walk(target):
            if isinstance(name, ast.Name):
                self.names.setdefault(name.id, []).append(value)

    def values(self, node, seen=()):
        """What an expression can be, as far as the text says."""
        def of(child):
            return self.values(child, seen)

        if isinstance(node, ast.Constant):
            return [node.value] if isinstance(node.value, str) else ["*"]
        if isinstance(node, ast.Name):
            if node.id in seen or node.id not in self.names:
                return ["*"]
            found = [v for value in self.names[node.id] for v in self.values(value, (*seen, node.id))]
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Div)):
            found = product([of(node.left), of(node.right)], "/".join if isinstance(node.op, ast.Div) else "".join)
        elif isinstance(node, ast.JoinedStr):
            found = product([of(v.value if isinstance(v, ast.FormattedValue) else v) for v in node.values])
        elif isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            found = [v for child in node.elts for v in of(child)]
        elif isinstance(node, ast.Dict):
            found = [v for child in [*node.keys, *node.values] if child for v in of(child)]
        elif isinstance(node, ast.Subscript):
            if ast.unparse(node.value) == "sys.argv":
                return self.arguments or ["*"]
            found = of(node.value)
        elif isinstance(node, ast.Attribute):
            found = of(node.value)
        elif isinstance(node, ast.Call):
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            on = of(node.func.value) if isinstance(node.func, ast.Attribute) else []
            if name in ("glob", "rglob") and node.args and on != ["*"]:
                found = product([on, ["**"] if name == "rglob" else ["."], of(node.args[0])], "/".join)
            elif name in ("join", "joinpath", "Path", "PurePath"):
                parts = [of(arg) for arg in node.args]
                found = product(([on] if name == "joinpath" else []) + parts, "/".join)
            elif on and on != ["*"]:
                found = on
            else:
                found = [v for arg in node.args for v in of(arg)] + ([] if name in SAME_PATHS else ["*"])
        else:
            found = [v for child in ast.iter_child_nodes(node) if isinstance(child, ast.expr) for v in of(child)]
        return list(dict.fromkeys(found))[:MOST_VALUES] or ["*"]

    def call(self, node):
        attribute = isinstance(node.func, ast.Attribute)
        name = node.func.attr if attribute else getattr(node.func, "id", "")
        module = node.func.value.id if attribute and isinstance(node.func.value, ast.Name) else ""
        arguments, written = node.args, []
        if name == "open":
            method = attribute and module not in ("io", "codecs", "os", "gzip")
            place = 0 if method else 1
            mode = next((k.value for k in node.keywords if k.arg == "mode"),
                        arguments[place] if len(arguments) > place else None)
            if mode is not None and any(set("wax+") & set(m) or m == "*" for m in self.values(mode)):
                written = [node.func.value] if method else arguments[:1]
        elif attribute and name in ("write_text", "write_bytes", "unlink", "rename", "touch") and module != "os":
            written = [node.func.value, *(arguments[:1] if name == "rename" else [])]
        elif module == "shutil" and name.startswith(("copy", "move", "rmtree")):
            written = arguments[:1] if name == "rmtree" else arguments[0 if name == "move" else 1:2]
        elif module == "os" and name in ("remove", "unlink", "rename", "replace", "truncate"):
            written = arguments[:2]
        elif (module == "subprocess" or (module, name) in (("os", "system"), ("os", "popen"))) and arguments:
            words = arguments[0]
            if isinstance(words, (ast.List, ast.Tuple)):
                self.commands.append(" ".join(shlex.quote(self.values(word)[0]) for word in words.elts))
            else:
                self.commands += self.values(words)
        self.paths += [value for target in written for value in self.values(target)]


# ---- what a command writes ----

INTERPRETERS = re.compile(r"(python|ruby|node|perl|bash|sh|zsh)[\d.]*$")
SEPARATOR = re.compile(r"[;&|()\n]+$")
HEREDOC = re.compile(r"""(?<!<)<<-?\s*(['"]?)([A-Za-z_]\w*)\1""")
PREFIXES = {"do", "then", "else", "{", "!", "if", "while", "until", "time", "nohup", "exec", "env", "command",
            "sudo", "setsid", "export", "local"}


class ShellWrites:
    """The guarded paths a shell command would write, following `cd`, variables and scripts it runs."""

    def __init__(self, cwd, variables=None, depth=0):
        self.cwd, self.depth = cwd, depth
        self.variables = {"HOME": [str(Path.home())], **(variables or {})}
        self.scripts, self.found = {}, []

    # words and paths

    def expand(self, word):
        parts, at = [], 0
        for match in re.finditer(r"\$(?:\{(\w+)\}|(\w+))", word):
            parts += [[word[at:match.start()]], self.variables.get(match[1] or match[2], ["*"])]
            at = match.end()
        return product([*parts, [word[at:]]])

    def places(self, value, bases):
        """The guarded paths a word or pattern names, from each directory it may be relative to."""
        value = os.path.expanduser(value)
        if re.search(r"""[\s"'`{}<>|;$\\]""", value) or len(value) > 400:
            return  # text that is no path here: a sed expression, a replacement
        for base in bases:
            path = os.path.normpath(os.path.join(base, value))
            hits = [path]
            if glob.has_magic(path):
                hits = list(itertools.islice(glob.iglob(path, recursive=True), 400))
                if not hits:
                    fixed = path[:re.search(r"[*?\[]", path).start()]
                    hits = [fixed.rsplit("/", 1)[0]]
            for hit in hits:
                place = in_repository(hit)
                if place and place[1].split("/")[0] in GUARDED_DIRECTORIES:
                    yield hit, place[1]

    def write(self, words):
        for word in words:
            for value in self.expand(word):
                if value.strip("*/."):
                    self.found += [relative for _, relative in self.places(value, [self.cwd])]

    def mentioned(self, text):
        """The guarded files a script's text names, from here or from a directory it names."""
        words = set(re.findall(r"[\w.~/*-]+", text))
        bases = [self.cwd, *(os.path.expanduser(w) for w in words if w.startswith(("/", "~"))
                             and in_repository(os.path.expanduser(w).rstrip("/") + "/any")
                             and os.path.isdir(os.path.expanduser(w)))]
        self.found += [relative for word in words if "/" in word and word.strip("*/.~")
                       for hit, relative in self.places(word, bases) if "/" in relative and os.path.exists(hit)]

    # scripts

    def python(self, code, arguments):
        try:
            program = PythonWrites(ast.parse(code), arguments)
        except (SyntaxError, ValueError, RecursionError):
            return self.other(code, arguments)
        for command in program.commands:
            self.run(command)
        for value in program.paths:
            if not value.strip("*/."):
                self.mentioned(" ".join([code, *arguments]))  # what it writes is not said in the text
                break
        for value in program.paths:
            if value.strip("*/."):
                self.found += [relative for _, relative in self.places(value, [self.cwd])]

    def other(self, code, arguments):
        if WRITES.search(code):
            self.mentioned(" ".join([code, *arguments]))

    def code(self, program, code, arguments):
        if program.startswith("python"):
            self.python(code, arguments)
        elif program in ("bash", "sh", "zsh"):
            self.run(code)
        else:
            self.other(code, arguments)

    def run(self, command):
        """A command inside this one: what it writes counts, and its `cd` ends with it."""
        if self.depth < 4:
            inner = ShellWrites(self.cwd, self.variables, self.depth + 1)
            inner.scripts = self.scripts
            inner.read(command)
            self.found += inner.found

    def interpret(self, program, words, heredoc):
        words = [word if "\n" in word else self.expand(word)[0] for word in words]
        for at, word in enumerate(words):
            if word in ("-c", "-e") or (program == "perl" and re.fullmatch(r"-\w*e", word)):
                if at + 1 < len(words):
                    rest = words[at + 2:]
                    if program == "perl" and "exec @ARGV" in words[at + 1]:
                        return self.simple(rest, heredoc, rest)
                    self.code(program, words[at + 1], rest)
                    if program == "perl" and re.match(r"-\w*i", " ".join(words)):
                        self.write(rest)
                return None
            if word == "-m":
                return None
            if word == "-" or word.startswith("-"):
                if word == "-":
                    break
                continue
            path = os.path.normpath(os.path.join(self.cwd, os.path.expanduser(word)))
            if path in self.scripts:
                self.code(program, self.scripts[path], words[at + 1:])
            elif not in_repository(path) and os.path.isfile(path) and os.path.getsize(path) < 1_000_000:
                self.code(program, Path(path).read_text(errors="replace"), words[at + 1:])
            return None
        if heredoc is not None:
            self.code(program, heredoc, [w for w in words if not w.startswith("-")])
        return None

    # commands

    def read(self, command):
        lines, bodies, pending = [], [], None
        for line in command.split("\n"):
            if pending:
                if line.strip() == pending[0][0]:
                    bodies.append("\n".join(pending[0][1]))
                    pending.pop(0)
                else:
                    pending[0][1].append(line)
                continue
            pending = [(match[2], []) for match in HEREDOC.finditer(line)]
            lines.append(line)
        bodies += ["\n".join(body) for _, body in pending or []]
        try:
            tokens = self.tokens("\n".join(lines))
        except ValueError:
            try:
                tokens = self.tokens("\n".join(re.sub(r"(^|\s)#.*", "", line) for line in lines))
            except ValueError:
                self.other(command, [])
                return
        pipeline, words, bodies = [], [], iter(bodies)
        for token in [*tokens, "\n"]:
            if not SEPARATOR.fullmatch(token):
                words.append(token)
                continue
            pipeline += words
            self.redirected(words, bodies, pipeline)
            words = []
            if token != "|":
                pipeline = []

    @staticmethod
    def tokens(text):
        lexer = shlex.shlex(text.replace("\\\n", " "), posix=True, punctuation_chars=";&|()<>\n")
        lexer.whitespace, lexer.whitespace_split, lexer.commenters = " \t\r", True, ""
        return list(lexer)

    def redirected(self, words, bodies, pipeline):
        """One simple command with its redirects taken off."""
        kept, outputs, heredoc, at = [], [], None, 0
        while at < len(words):
            word = words[at]
            if re.fullmatch(r"[<>&|]+", word):
                if word.startswith("<<") and word != "<<<":
                    heredoc = next(bodies, "")
                elif ">" in word and word != ">&" and at + 1 < len(words):
                    outputs.append(words[at + 1])
                if kept and kept[-1] in ("1", "2"):
                    kept.pop()
                at += 2
                continue
            kept.append(word)
            at += 1
        self.write(outputs)
        self.simple(kept, heredoc, pipeline)
        if heredoc is not None and kept and kept[0] in ("cat", "tee"):
            for output in [*outputs, *(kept[1:] if kept[0] == "tee" else [])]:
                for value in self.expand(output):
                    self.scripts[os.path.normpath(os.path.join(self.cwd, os.path.expanduser(value)))] = heredoc

    def simple(self, words, heredoc, pipeline):
        while words and (words[0] in PREFIXES or re.match(r"\w+=", words[0])):
            if "=" in words[0]:
                name, value = words[0].split("=", 1)
                self.variables[name] = self.expand(value)
            words = words[1:]
        if not words:
            return
        program, rest = os.path.basename(words[0]), words[1:]
        plain = [word for word in rest if not word.startswith("-")]
        flags = [word for word in rest if word.startswith("-")]
        if program == "for" and "in" in rest:
            self.variables[rest[0]] = [v for word in rest[rest.index("in") + 1:] for v in self.expand(word)]
        elif program == "cd" and plain:
            self.cwd = os.path.normpath(os.path.join(self.cwd, os.path.expanduser(self.expand(plain[0])[0])))
        elif program == "uv" and plain[:1] == ["run"]:
            self.simple(rest[rest.index("run") + 1:], heredoc, pipeline)
        elif program == "sed" and any(re.match(r"-[a-zA-Z]*i|--in-place", flag) for flag in flags):
            self.write(plain)
        elif program in ("awk", "gawk") and "inplace" in rest:
            self.write(plain)
        elif program == "perl" and any(re.match(r"-[a-zA-Z0-9]*i", flag) for flag in flags):
            self.write(plain)
        elif program in ("tee", "mv", "rm", "truncate", "unlink", "touch"):
            self.write(plain)
        elif program in ("cp", "install", "rsync", "ln") and len(plain) > 1:
            self.write(plain[-1:])
        elif program == "dd":
            self.write([word[3:] for word in rest if word.startswith("of=")])
        elif program == "patch":
            self.write(plain)
            self.patch(heredoc or "")
        elif program == "git":
            self.git(rest, heredoc)
        elif program == "xargs" or (program == "find" and {"-exec", "-execdir", "-delete"} & set(rest)):
            if re.search(r"\bsed\s+-\w*i|\bperl\s+-\w*i|\brm\b|\bmv\b|-delete|\bgit\s+(?:restore|checkout)\b", " ".join(words)):
                self.write([word for word in pipeline if "/" in word or word in GUARDED_DIRECTORIES])
        elif INTERPRETERS.fullmatch(program):
            self.interpret(re.match(r"[a-z]+", program)[0], rest, heredoc)

    def git(self, rest, heredoc):
        while len(rest) > 1 and rest[0] in ("-C", "-c"):
            if rest[0] == "-C":
                inner = ShellWrites(os.path.join(self.cwd, self.expand(rest[1])[0]), self.variables, self.depth + 1)
                inner.git(rest[2:], heredoc)
                self.found += inner.found
                return
            rest = rest[2:]
        plain = [word for word in rest[1:] if not word.startswith("-")]
        if rest[:1] == ["apply"] and not {"--check", "--stat", "--numstat", "--summary"} & set(rest):
            self.patch(heredoc or "")
            for word in plain:
                for value in self.expand(word):
                    path = os.path.join(self.cwd, os.path.expanduser(value))
                    if os.path.isfile(path):
                        self.patch(Path(path).read_text(errors="replace"))
        elif rest[:1] == ["checkout"] and {"--", "--ours", "--theirs"} & set(rest):
            self.write(rest[rest.index("--") + 1:] if "--" in rest else plain)
        elif rest[:1] in (["restore"], ["rm"], ["mv"]) and not {"--staged", "--cached"} & set(rest):
            self.write(plain)

    def patch(self, text):
        self.write(re.findall(r"^\+\+\+ (?:b/)?([^\t\n]+)", text, re.M))


def shell_writes(command, cwd):
    """The guarded paths, relative to their checkout, that a shell command's text says it writes."""
    shell = ShellWrites(cwd)
    shell.read(command)
    return list(dict.fromkeys(shell.found))


def changed_since(roots, since):
    """The files under the guarded areas of `roots` written at or after a time."""
    found = []
    for root in roots:
        for top in GUARDED_DIRECTORIES:
            for directory, names, files in os.walk(root / top):
                names[:] = [name for name in names if name not in ("target", "__pycache__", "node_modules")]
                for file in files:
                    path = os.path.join(directory, file)
                    try:
                        if os.lstat(path).st_mtime >= since:
                            found.append(os.path.relpath(path, root))
                    except OSError:
                        pass
    return sorted(found)


# ---- the events ----

def answer(name, **fields):
    print(json.dumps({"hookSpecificOutput": {"hookEventName": name, **fields}}))


def few(paths):
    return ", ".join(f"`{path}`" for path in paths[:4]) + (f" and {len(paths) - 4} more" if len(paths) > 4 else "")


def before_shell(event, reader, cwd):
    named, files = reader.missing(shell_writes((event.get("tool_input") or {}).get("command") or "", cwd))
    if named:
        answer("PreToolUse", permissionDecision="deny", permissionDecisionReason=(
            f"This command would write {few(named)}, under an area whose long-form context was not read in this "
            "session (a compaction resets it, and each agent reads for itself). An edit made by a script is an "
            f"edit: first read in full (Read tool, every line): {', '.join(files)}. Then repeat the command "
            "unchanged."))
        return
    reader.directory.mkdir(parents=True, exist_ok=True)
    (reader.directory / f"shell-{event.get('tool_use_id', '')}").touch()


def after_shell(event, reader, cwd, project):
    stamp = reader.directory / f"shell-{event.get('tool_use_id', '')}"
    if not stamp.exists():
        return
    since = stamp.stat().st_mtime
    stamp.unlink()
    if set(REQUIRED) <= reader.read():
        return
    here = in_repository(Path(cwd) / "any")
    roots = dict.fromkeys(root for root in (project, here and here[0]) if root)
    named, files = reader.missing(changed_since(roots, since))
    if named:
        answer(event["hook_event_name"], additionalContext=(
            f"While that command ran, {few(named)} changed, under an area whose long-form context was not read in "
            f"this session. If the command made the change, read in full before anything else: {', '.join(files)}. "
            "Then check the change against them, and say in your report that it was made before the reading. If a "
            "formatter, git or another agent made it, nothing is owed."))


def forget_if_unrecorded(event, reader):
    """After a compaction no transcript shows a time for, the reads are forgotten outright."""
    transcripts = [reader.transcript, *glob.glob(f"{Path(reader.transcript).with_suffix('')}/subagents/*.jsonl")]
    if not any((last_compaction(path) or 0) > time.time() - 600 for path in transcripts):
        shutil.rmtree(reader.directory, ignore_errors=True)


def main():
    event = json.load(sys.stdin)
    cwd = event.get("cwd") or os.getcwd()
    project = Path(os.environ.get("CLAUDE_PROJECT_DIR") or cwd).resolve()
    name, tool, reader = event.get("hook_event_name"), event.get("tool_name"), Reader(event)
    if name == "SessionStart":
        if event.get("source") == "compact":
            forget_if_unrecorded(event, reader)
    elif tool == "Bash":
        if name == "PreToolUse":
            before_shell(event, reader, cwd)
        else:
            after_shell(event, reader, cwd, project)
    elif name == "PostToolUse" and tool == "Read":
        record_read(event, reader)
    elif name == "PreToolUse":
        tool_input = event.get("tool_input") or {}
        target = tool_input.get("file_path") or tool_input.get("notebook_path")
        place = in_repository(os.path.join(cwd, target)) if target else None
        named, files = reader.missing([place[1]]) if place else ([], [])
        if named:
            answer(name, permissionDecision="deny", permissionDecisionReason=(
                f"`{named[0]}` is under {area_of(named[0])[0]}. CLAUDE.md is only an index: before the first edit "
                f"here in a session, read in full (Read tool, every line): {', '.join(files)}. Then repeat this "
                "edit. The file states the invariants, refusals and past defects this area's changes must respect."))


if __name__ == "__main__":
    warnings.simplefilter("ignore")  # what another script's text would warn about
    try:
        main()
    except Exception:  # noqa: BLE001 - never block work on the hook's own failure
        pass
