# Document authoring: `mantra document`

Issue #384. Every command that reads a JSON contract (a data binding, a VPC request, a plot
specification, a theme, a plotset, a bioequivalence request and about a hundred more) reads it from
a file the analyst wrote by hand. `mantra model` ([`model-authoring.md`](model-authoring.md)) took
that away for model packages; `mantra document` does it for every other contract, from one
**document catalog** over the generated schemas. A document it writes is the ordinary JSON the
consuming command already reads: nothing new is a model, a request or a result, and nothing it
does is scientific. The R package has the same functions (`mantra_document_*`).

The service is the `mantra-document` crate (catalog, schema graph, lossless parse, layered check,
draft, status, guided entry). It holds no domain crate and does no I/O prompting; the registrations
and the adapters that call each contract's owner are `mantra-cli`'s `document_catalog.rs` and
`document_adapters.rs`, and the commands are `document_cli.rs`.

## The catalog

One entry per generated schema, keyed by the schema's file stem (`vpc-request`, `data-binding`,
`plot-spec`). `mantra schema` writes the files from the same list, so a schema cannot exist without
an entry. An entry carries:

- its **role**: `input`, `output`, `both`, `record`, a stream's row or header;
- its **authoring route**: `generic` (the operations below build it), `specialized` (its own
  command builds it: the model package is `mantra model`), `read_only` (written by a command, never
  by hand: every report and record), or `refused` with the schema keyword the builder does not
  support and where it is;
- the **legacy versions** its owner still reads (model package `v1alpha1`-`v1alpha4`, events
  `v1alpha1`-`v1alpha4`, data binding `v1alpha1`, plot spec `v1alpha1`);
- its **consumers**, the command arguments that read it, and the **context roles** an owner can
  check it against (a binding against its CSV, a VPC request against its model and events, a
  plotset against its project, a list of transform operations against its model);
- **hints**: labels and suggestion sources (a binding's columns from its CSV header, a VPC's
  endpoint from the model). A hint never changes validity and never supplies a value; a test holds
  every hint to a field its schema declares.

`mantra document schemas [--role R] [--consumer COMMAND[:ARGUMENT]]` lists the entries
(`mantra.document-catalog/v1alpha1` with `--format json`). The association runs both ways:
`mantra spec`'s `arguments` give every path argument either `documents: [keys]`, the entries it
reads (`vpc --request` lists all four VPC families), or `not_a_document: category` (`csv`,
`output`, `directory`, `store`, `bundle`, `result`, ...). A test enumerates every path argument of
every command and fails on one that is neither, and on a table row that names no argument. An argument
that takes its document as text, or as `@FILE`, gives `documents` too: `project transform --op` and
`model apply --op` read `transform-operations` (issue #468).

**Transform operations.** `transform-operations` is the list `project transform --op` applies, a JSON
array whose items are told apart by `kind`: `mantra document show --schema transform-operations --at /0
--choose /0=set_initial` gives that operation's fields. The array has no `schema_version`, so `check`
and `open` need `--schema transform-operations`. (`--op` also takes one operation on its own, which is
not a list and does not check as one.) With `--context model=PATH`, `check` applies the list to the
package in memory under the rule `project transform` records under, and writes nothing: an operation it
refuses is reported at its place in the list (`/1`), and a result that does not load, does not compile
or changes nothing at the root. The operations are applied in order, so one may name what an earlier
one added, and the first refusal is the only one reported.

**Identification.** A document is identified by `--schema KEY` or by its root `schema_version`,
current or legacy. Two entries that share a version (`composition-stage` and
`composition-stage-record`) are refused as `ambiguous_identification` with both keys; a document
with no version is `unidentified`. Nothing is guessed from a file name or picked first.

## Reading: `show` and `check`

`mantra document show --schema KEY [--at POINTER] [--depth N]` explains a contract: each field's
type, whether it is required, its description, its alternatives, the values it allows, its schema
default (labelled as the schema's, never as what MANTRA will write). `show --file PATH` shows a
document's values beside the same explanation; it never writes, normalizes or fills anything, and
pages long arrays with visible truncation (`--offset`, `--limit`). A union along the way is
resolved by the value present, by the field addressed, or by `--choose POINTER=ALTERNATIVE`; an
unresolved one is named with its candidates. `--format json` is
`mantra.document-view/v1alpha1`. A schema view expands at most 2000 fields
(`SCHEMA_VIEW_NODES`): a recursive grammar such as the model package's expressions doubles at each
level, so past the budget a node is cut off like a depth limit, with the line "size: the view
holds 2000 fields; show this part with --at".

`mantra document check --file PATH [--schema KEY] [--context ROLE=PATH]...` reports five layers
(`mantra.document-check/v1alpha1`), each `passed`, `failed` or `not_run` with its reason:

| layer | what it runs |
|---|---|
| `parse_schema` | the lossless parse (a duplicate key, an integer beyond 64 bits and a number that does not round-trip are named), then the schema, with the instance and schema pointer of every error |
| `typed_version` | the owner's typed reader, which names a legacy version it migrated |
| `standalone` | the owner's own checks of the document alone (`DataBindingProfile::validate`, `VpcRequest::problems`, `Figure::problems`, `Theme::problems`, the plotset check, `MieBeRequest::validate`) |
| `context` | the owner's checks against the artifacts given (`data=` a binding's CSV, bound in memory; `model=` and `events=` a VPC request's design, through the same head checks `mantra vpc` runs; `project=` a plotset; `model=` a population prior); a role not given is `not_run` |
| `execution` | always `not_run`: only the consuming command runs; a passed check is not a run |

Independent problems are reported together; a later layer runs wherever the typed read succeeded.
`check` exits 1 unless the document passes the export gate: `parse_schema` and `typed_version`
passed, and `standalone` and `context` passed or not run. A legacy document therefore exits 1 even
when its owner reads it, because its schema layer is `not_run` (there is no schema of the old
version); `migrate` writes the current version. A numeric `format` (`uint8`, `int32`, ...) is enforced by the
service, because the JSON Schema validator does not assert formats.

## Building: a draft and typed operations

A **draft** (`mantra.document-draft/v1alpha1`) is a sidecar file: the contract's key and version,
the document so far, the choice made at each union, every operation applied in order, the source
it was opened from (path and digest), and guided entry's place. The document itself carries no
metadata and is written only by `export`.

```sh
mantra document new --schema vpc-request --draft vpc.draft.json
mantra document choose vpc.draft.json /x time
mantra document choose vpc.draft.json /binning binless
mantra document choose vpc.draft.json /binning/method kernel_quantile
mantra document choose vpc.draft.json /binning/method/bandwidth silverman
mantra document set vpc.draft.json /binning/grid_points --integer 49
mantra document insert vpc.draft.json /quantiles/- --number 0.05
...
mantra document status vpc.draft.json --format text
mantra document export vpc.draft.json --output vpc-request.json
```

`new` writes the required constants the contract fixes (`schema_version`) and nothing else. `open
--file` starts from an existing document; exporting it unchanged writes the file's own bytes.

The operations, each at an RFC 6901 pointer (`~1` for `/` and `~0` for `~` in a key), each applied
whole or not at all:

| leaf | operation |
|---|---|
| `set D PTR VALUE` | write one value of the kind named: `--string S`, `--number X`, `--integer N`, `--boolean B`, `--null`, `--object` or `--array` |
| `unset D PTR` | remove an object's field |
| `choose D PTR ALTERNATIVE [--discard]` | settle a union; at an array's end (`-` or one past the last index) append an element of that alternative |
| `insert D PTR VALUE` | insert an array element at an index or at `-` |
| `remove D PTR`, `move D FROM TO` | remove an element or field; reorder |
| `import D PTR --json PATH` | place a JSON value whole: the expert's escape hatch, recorded as `import` |
| `apply D --ops PATH` | a JSON array of the draft's operations, all or none |

What an operation refuses, and why:

- **Kinds are what the author says.** `--string 007` stays the string `"007"`; a string where a
  number goes is refused (with the `--number` form as the repair), never converted. A whole
  `--number` in an `integer` field is written as an integer; beyond `2^53` it is refused, and
  `--integer` takes any 64-bit integer exactly. A field that holds a double (`number` and not
  `integer`) is written as one: `--number 720` and `--integer 720` both write `720.0`, as the
  field's owner writes it.
- **Missing, null, false, zero and empty are distinct**, and each is written only when given.
- **Nothing is defaulted.** A schema default, an example and a consumer's default are shown and
  labelled, never inserted. The one value written unasked is a required constant.
- **A value is checked where it goes**: type, enum, const, format range and the subschema.
- **A container is never overwritten.** `set` refuses to replace a non-empty object or array
  (`would_overwrite`); remove or unset it first.
- **A choice never prunes silently.** Choosing an alternative that does not admit values already
  present is refused with those pointers (`choice_discards`); `--discard` accepts exactly them,
  and the operation records what it dropped.
- **Unions are matched, never merged.** A value is placed in a union only where exactly one
  alternative admits it; several are `choice_unresolved` with their names.

Every editing leaf prints `mantra.document-edit/v1alpha1`: the operations recorded, what they
created and filled, the pointer-level changes, the draft's status after them, and `result_digest`,
the SHA-256 of the draft bytes written. `--dry-run` and `--preview` write nothing, and
`--expect-digest X` refuses an edit whose result is not the previewed one.

`status D [--context ...]` (`mantra.document-status/v1alpha1`) lists the required fields missing
and the unions unresolved, in the order the contract declares them and depth first, the check's
layers, and the commands that move the draft on; it exits 1 until the draft is complete.

`export D --output PATH [--context ...]` (`mantra.document-export/v1alpha1`) writes the document
only when `parse_schema`, `typed_version` and `standalone` pass and every context layer given
passes. The bytes are the source file's when the draft is an unchanged open of it, otherwise the
document serialized (sorted keys, two-space indent, a final newline). An existing file is replaced
only with `--force`, always atomically; `--preview` reports the digest and what would change, and
`--expect-digest` pins it. `export` never runs the consuming command.

A refused export writes nothing, exits 1, prints the report with every problem on stdout and
names the first on stderr.

`migrate --file PATH --output OUT` writes a legacy document as the current version where its owner
migrates it (a plot spec `v1alpha1`); elsewhere it is refused by name.

## Guided entry

`mantra document prompt D [--answer TEXT]` is one step of a question-and-answer session over a
draft (`mantra.document-prompt/v1alpha1`): the question (field, kind, whether required, the
description, the alternatives numbered, the values allowed, an offered default marked "not
written"), and after an answer, what it did. Answers are plain text: `3.5`, `square` or its number
in the list, `yes`. Words navigate:

| word | does |
|---|---|
| `:help` | the question again, with the words |
| `:skip` | set the field aside; the session ends in `review`, not `complete` |
| `:back` | take back the last operation (the earlier ones replayed from the start) |
| `:done` | close the list being filled (an absent list: write it empty); with nothing asked, finish |
| `:include POINTER`, `:edit POINTER` | ask that field next (an optional field, or one to change) |
| `:null`, `:empty`, `:add` | the null value, the empty string, start an object |
| `:string TEXT`, `:number X`, `:integer N`, `:boolean B` | name the kind; needed where a field takes a string and the text also reads as a number |
| `:discard ALTERNATIVE` | choose, accepting what the choice drops |
| `:remove N`, `:move N M` | edit the list being filled |
| `:save`, `:quit` | write the draft; stop |

Required fields are asked in the order the contract declares them, a field's own parts straight
after it; a list is filled element by element until `:done`. A refused answer changes nothing and
says why. An answer means the same operations the typed leaves record, so a session can be
replayed with `apply`.

`mantra document build (--schema KEY | --file PATH | --draft PATH) --interactive --output OUT`
runs the session at a terminal: questions on stderr, stdout clean, the document written through
the export gate on `:done`. Off a terminal it is refused by name and points at `prompt` and the
typed leaves, so nothing waits on input that never comes; `:quit` or the end of input writes
nothing, and the draft only where `:save` wrote it to `--draft`.

## From R

Each leaf is an R function (`mantra_document_new()`, `mantra_document_set()`, ...,
`mantra_document_export()`), generated from the command spec like every other command. An editing
leaf returns its report with class `mantra_document`. It prints as the draft's status and passes
on as the next edit's `draft`. Passed where a command reads a document
(`mantra_vpc(request = d)`), it is exported through the gate to a scratch file first. A draft that
does not pass its check stops there, by name.

Two functions write R values rather than one flag at a time:

- `mantra_document_fill(d, list(...))` writes a nested named list.
- `mantra_document_put(d, pointer, value)` writes one value at a pointer.

Both become the draft's operations, applied all or none through `apply`.

R's types say most kinds. A character string is a JSON string however numeric it looks, a logical
is a boolean, an integer is an integer, and a double is a number. A whole double is written as an
integer, or as a double where the field holds one. Constructors say the rest:

- `mantra_null()`: `NULL` in a list leaves the field out.
- `mantra_integer("18446744073709551615")`: an integer past R's 32 bits, exactly.
- `mantra_array(...)`: a length-one vector is a value, not an array; `mantra_array()` is the
  empty array.
- `mantra_object()`: the empty object.
- `mantra_choice("binless", grid_points = 49L, ...)`: a union's alternative, then its fields.

Refused by name: `NA`, `NaN`, `Inf`, a whole double past `2^53`, and a list with some elements
unnamed. Nothing is inferred from a value's length.

`mantra_document_guided(d, input = readline)` asks the guided questions at the console through
`prompt`, with the same plain answers and words. No Shiny and no browser are involved, and
`input` and `output` can be replaced so a script or a test answers.

`validation/document_authoring/` rebuilds ten committed documents from typed commands and from R,
and holds the exports byte for byte equal.
