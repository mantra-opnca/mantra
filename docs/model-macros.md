# Model macros

Issue #19. A structure that comes back in model after model (parallel zero- and first-order
absorption, a peripheral compartment with its parameters) can be written once, as a Lua module, and
called with arguments. `mantra model expand` runs the modules and writes an ordinary model package.
Nothing after that step runs Lua, and nothing that reads the package knows it was expanded.

- **A module composes the grammar and cannot leave it.** It returns the typed operations that
  `mantra model apply` takes (`docs/model-authoring.md`). They go through the same gate and the
  same compiler, so a module cannot write a kernel, a likelihood or a derivative of its own.
- **The package holds no script.** Its semantic hash is that of the same model written by hand.
- **No numerical crate can reach the interpreter.** `mantra-macros` is used by the CLI alone, and a
  test holds the dependency graph to that.

The worked example is `validation/model_macros/fixtures/`: a one-compartment base, two modules, the
source that calls them, and the same model written by hand.

```sh
mantra model expand validation/model_macros/fixtures/mixed_absorption.source.json \
  --output model.json --report expansion.json
```

## The source document

`mantra.model-source/v1alpha1` (`schemas/model-source.schema.json`):

| Field | Meaning |
|---|---|
| `base` | the model package the calls start from, by `path` and `sha256`. It need not compile; the expanded model must |
| `modules` | each module's `id`, `version`, `path` and `sha256`. A source uses one version of a module |
| `calls` | applied in order, each to what the one before it left |
| `calls[].namespace` | names the call. Every id the call adds starts with it and an underscore (`ABS_TK0`) |
| `calls[].module` | the id of a module |
| `calls[].arguments` | by name; a number is `{"value": 2.5, "unit": "h"}` |
| `calls[].changes` | the existing declarations the call may change or remove, by id |

Paths are relative and stay inside the source document's directory. A file whose bytes are not the
ones named is refused before anything runs.

## A module

```lua
api_version = 1

module = {
  id = "peripheral", version = "2.1.0",
  component_kinds = { "mammillary_linear" },   -- optional: refused on any other component
  arguments = {
    { name = "clearance", type = "number", unit = "L/h" },
    { name = "volume", type = "number", unit = "L" },
  },
}

function expand(context, arguments)
  local ns = context.namespace
  local component = context.model.components[1]
  component.peripherals[#component.peripherals + 1] =
    { clearance = ns .. "_Q_i", volume = ns .. "_V_i" }
  return {
    { kind = "add_parameter", id = ns .. "_Q", value = arguments.clearance, unit = "L/h",
      domain = "positive", role = "structural" },
    { kind = "add_individual", id = ns .. "_Q_i", unit = "L/h",
      expression = { expression_text = ns .. "_Q" } },
    -- the same two for the volume
    { kind = "set_component", component = component },
  }
end
```

- `context.model` is the scientific model as it stands when the call runs, and
  `context.namespace` is the call's.
- Argument types are `number` (its `unit` is required, `1` for none), `integer`, `boolean`,
  `string` (with optional `values`) and `declaration` (an id the model declares). `default` makes an
  argument optional. A number is given in the module's unit or refused; it is never converted.
- `{ expression_text = "CL * exp(ETA_CL)" }` anywhere in an operation is read as the text form of an
  expression, its names resolved against the model at that operation. The typed graph is what is
  recorded.
- `json_patch` is refused: an untyped patch says nothing of what it declares.
- An empty table is an empty list; `empty_object()` gives an empty object. An object that came in
  through `context` keeps its kind.

## What is refused

Each by name, with nothing written:

- a file that is not the bytes the source names, or a module that says it is another version;
- an argument that is missing, unknown, of the wrong type or in another unit;
- an id a call adds outside its namespace, or one that already exists. Namespaces that overlap
  (`ABS` and `ABS_P`) are refused too, because an id could belong to either;
- a change to a declaration the call does not list under `changes`. A random-effect block that
  gains an effect is changed, so its id is listed;
- a script that reaches for a file, a clock, the environment, the network or chance. None of `io`,
  `os`, `require`, `load`, `debug`, `coroutine`, `next` or `math.random` exists, and `pairs` visits
  keys in a fixed order. A table or a function is written as the word for it (`tostring({})` is
  `table`), since its address is another in the next run;
- a script past 64 MiB, a hundred million instructions a call, 2,000 operations or 4 MiB of output.
  `pcall` cannot catch the budget's error;
- an answer that moves. The whole source is expanded twice, in fresh interpreters;
- a result that does not compile, naming the call that broke it.

Modules do not call each other: calls are listed in the source, where a reader sees them.

A `.mantra` document can hold the same calls as rows, with no source file
([`model-text.md`](model-text.md), "Recipes"). Its language extensions are another kind of module, which
writes rows of a document and never operations on a package: [`model-text-extensions.md`](model-text-extensions.md)
compares the two.

## The report, and where a model came from

`mantra.model-expansion/v1alpha1` (printed, and written at `--report`) gives, for each call, the
arguments it read, the operations it returned and the declarations it added, changed and removed;
then the digests of everything read, the versions of MANTRA and Lua, and the package's hashes.

Two hashes answer two questions. `model.semantic_hash` is the science, and is the same for a
hand-written model. `expansion_sha256` is the provenance: it moves when a comment in a module does.

A run keeps both with `--model-source`:

```sh
mantra fit model.json events.json --bundle run --model-source mixed_absorption.source.json
```

The source is expanded again before any work and refused unless it gives MODEL's semantic hash. The
bundle then carries the source, its base and its modules under `authoring/` and the report as
`model-expansion.json`. `verify-bundle` checks them like any other artifact, and
`mantra model expand run/authoring/mixed_absorption.source.json` makes the model again. The flag
changes no result. A run without `--bundle` refuses it, and so does a job sent to another
site, whose inputs are staged one file at a time.

## Evidence

`crates/mantra-macros/tests/expansion.rs` and `crates/mantra-cli/tests/model_macros_cli.rs`, in
`just check`: the expanded model equals the hand-written one in its declarations, its semantic hash
and its simulated bytes, a bundle expands its own source again, and every refusal above is met.
