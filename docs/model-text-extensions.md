# Extending the language

Some models say one thing many times: a chain of compartments, a table of test items, the law of a
measurement in each hidden state. An extension gives such a thing a heading of its own. What it stands
for is ordinary rows of the language, which the ordinary reader checks and which you can always see.

This page is for a person who uses an extension or writes one. [`model-text.md`](model-text.md) is the
language itself and the page to read first.

## Four things with similar names

| You write | What it does |
| --- | --- |
| `Requires = ...` under `Model` | Loads nothing. It is a list the package carries, of what an engine must be able to do. |
| `Model pk = "pk.mantra"` in a `Composition` | Reads another model, to be one part of this one. It adds no syntax. |
| `Expand model NAME`, selected by a `Build` | Runs package macros ([`model-macros.md`](model-macros.md)): each edits a finished package. It adds no syntax, and only a build that selects it runs it. |
| `Use DSL extension ID` | Adds a heading to the language for this document. What is written under it becomes rows, in every build alike. |

`mantra model expand` runs package macros and writes a package. `mantra dsl expand` writes a document
with its extensions' calls replaced by rows, and leaves an `Expand model` as it is.

```mermaid
flowchart LR
  D[".mantra document"] --> R["Reader"]
  X["Extension (Lua)"] -- "core rows" --> R
  R --> P["Model package"]
  P --> M["Package macro (Lua), if the build selects one"]
  M -- "typed edits" --> Q["Built package"]
  R -. "mantra dsl expand" .-> C["The same document in core rows"]
```

## What comes with MANTRA

Three extensions need no setup and no `Use DSL extension` row. The [reference
page](model-text-reference.md) has every row and column of each.

**A chain of transit compartments.** This stands in `Differential equations` of the Friberg model:

```text
    Transit T from PROL to CIRC
        Compartments = 3
        Rate         = KTR_i
        Initial      = CIRC0_i
        Unit         = 10*9/L
```

It writes the compartments `T1`, `T2` and `T3`, where each begins, their equations and the whole equation
of `CIRC`. An equation for `CIRC` of your own would be a second one, and is an error. What leaves `PROL` is
yours to write, in the equation of `PROL`.

**Measurements that depend on a hidden state.** Under an `Observe` heading, `Gaussian emissions from
CHAIN` takes a table with a line for each state.

**Items of a scale.** `Three parameter logistic items from COMPONENT` and `Ordered logistic items from
COMPONENT` take a table with a line for each item, and write its parameters, its predictor and its
measurement.

[`validation/model_text/extensions`](../validation/model_text/extensions) has a whole document for each. They
were written by hand, and each builds to the package of the example library that has its name.

### Tables

The first line under the heading names the columns. Each line after it is an entry. A comma ends a cell,
except inside brackets. `mantra dsl fmt` lines the columns up. They may be written in any order, and one
with a default may be left out.

## Seeing what a call stands for

```sh
mantra dsl expand model.mantra -o core.mantra --report expansion.json
```

`core.mantra` uses no extension, so someone without your modules can read, change and build it. Before it
is written it is read back, and it must be the same model. The report has each call with what it was given,
defaults included, the rows it wrote, and every module by its SHA-256.

`mantra dsl build --out-dir` writes the same document as `expanded.mantra`, and its manifest lists the
modules. No Lua and no source text goes into the package.

When a generated row is wrong, the finding is at what you wrote: the cell, the row or the heading. The
message quotes the generated row and names the module.

## A module of your own

Put the module in the project, list it in `mantra.lua`, and lock it:

```text
study/
    mantra.lua
    mantra.lock
    modules/lab.lua
    model.mantra
```

```lua
return {
  language = "1",
  extensions = { { path = "modules/lab.lua" } },
  model_macros = { { path = "modules/peripheral.lua" } },
}
```

```sh
mantra dsl lock --trust-project
```

The document then names it, above the model:

```text
Use DSL extension lab.exponential
```

- **Which project.** The nearest directory with a `mantra.lua` or a `mantra.lock`, from the document's own
  upwards. Paths are relative to it and may not leave it.
- **Trust.** No file of a project runs unless you add `--trust-project`. Without it a document that needs
  one is refused where it names it, and everything else in it is still checked.
- **The lock** pins `mantra.lua`, each module of the project, and the modules that come with MANTRA, all by
  SHA-256. A file that changed is refused until `mantra dsl lock` runs again. Nothing else writes the lock.
- **Two lists.** `extensions` are for `Use DSL extension`, `model_macros` for a `Call` in an `Expand
  model`. A module in the wrong list is refused, and so is its use in the wrong place.

### Writing one

This one gives an individual parameter in the lab's own form:

```lua
api_version = 1

extension = {
  id = "lab.exponential",
  version = "1.0.0",
  description = "An individual parameter with one normal effect on its log",
  declarations = {
    {
      id = "lognormal",
      description = "P = TV * exp(E)",
      heading = "Lognormal parameter {name}",
      within = "Individual parameters",
      rows = {
        { name = "Typical", key = "typical", type = "expression" },
        { name = "Effect", key = "effect", type = "name" },
      },
      writes = { "CL_i", "V_i" },
    },
  },
}

function expand(out, call)
  out:row(call.names.name, call.rows.typical * ("exp(" .. call.rows.effect .. ")"), "typical")
end
```

`extension` is data. The reader uses it to recognize, check and lay out a call, so a module has no parser.

| Field of a declaration | Meaning |
| --- | --- |
| `heading` | Fixed words, then names in braces. It may not begin as a heading or row of the language does, or as another extension's. |
| `within` | The section its calls stand in. Without it a call is a section of its own. |
| `rows`, `table = { columns = ... }` | Each has a `name` the author writes, a `key` the module reads and a `type`. It may have a `default`, a `minimum` or `above` for a number, and a `description`. |
| `type` | `name`, `integer`, `number`, `unit`, `expression`, or `word` with its `words`. |
| `writes` | What a call may write, by row name: `State`, `Initial`, `derivative`, a sub-heading or a key. For a section of its own, the sections. Anything else it writes is refused. |

`expand(out, call)` is given `call.names`, `call.rows` and `call.entries` by key, and `call.declaration`.
It answers through `out`:

| Call | Writes |
| --- | --- |
| `out:row(key, value, of)` | `key = value` |
| `out:line(text, of)` | a line with no `=`, such as `State A [mg]` |
| `out:parameter(name, value, unit, domain, of)` | a parameter's row |
| `out:group(text, of)` | a sub-heading |
| `out:section(text, of)` | a heading, where the call is a section of its own |

`of` says what the line comes from, for the place of a finding: a row's key, or `cell(i, key)` for the
i-th entry of the table.

Expressions and numbers arrive as the author wrote them, so no digit is lost. `+ - * / ^` on them build a
longer expression and put brackets where the meaning needs them; `expr("NAME")` makes one from text. Lua
never computes a value of the model.

A module has no files, network, clock, environment or random numbers, 64 MiB of memory and a limit on
instructions. Each call is run twice in fresh states, and two answers that differ are refused.

To start from one that works:

```sh
mantra dsl extensions --source mantra.transit
```

## What holds this

`crates/mantra-cli/tests/dsl_extensions.rs` builds the three worked documents and their core rows against the
committed packages. It also holds trust, the lock, and the two kinds of module apart.
