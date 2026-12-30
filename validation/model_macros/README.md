# Model macros (issue #19)

`docs/model-macros.md` is the contract. The question here is whether a model made by Lua modules is
the model a person would have written, and whether a module can do anything else.

## Fixtures

| File | What it is |
|---|---|
| `fixtures/base.model.json` | a one-compartment base with no peripheral; it does not compile alone |
| `fixtures/modules/k0ka.lua` | parallel zero- and first-order absorption after a lag, its effects joining a named block |
| `fixtures/modules/peripheral.lua` | one more peripheral compartment |
| `fixtures/mixed_absorption.source.json` | the source: the two calls `ABS` and `P1` on the base |
| `fixtures/hand_written.model.json` | the same model, written without the macros |
| `fixtures/oral.events.json` | the events both are simulated on |

## What is held, every commit

| Claim | Test |
|---|---|
| The expanded model has the hand-written one's declarations and semantic hash, and compiles | `a_macros_model_is_the_hand_written_one` |
| Both simulate to the same bytes | `a_source_expands_to_the_hand_written_model_and_simulates_as_it` |
| A comment in a module moves the expansion hash and not the semantic hash | `the_expansion_hash_names_the_provenance_and_the_semantic_hash_the_science` |
| A bundle carries its source, verifies, expands it to the same bytes, and holds the same results as without it | `a_bundle_carries_the_source_and_expands_it_again` |
| A changed file is refused before it runs | `a_changed_file_is_refused_before_it_runs` |
| An argument is typed and never converted | `arguments_are_typed_and_never_converted` |
| A call touches only what it lists and names what it adds | `a_call_touches_only_what_it_lists_and_names_what_it_adds` |
| A module cannot leave the grammar, the sandbox or its budget | `a_module_cannot_leave_the_grammar_the_sandbox_or_its_budget` |
| A refused expansion writes nothing, and never over its own inputs | `a_refused_expansion_writes_nothing_and_never_over_its_own_inputs` |

The tests are `crates/mantra-macros/tests/expansion.rs` and
`crates/mantra-cli/tests/model_macros_cli.rs`; the sandbox's own are in `crates/mantra-lua`. There
is no figure: every claim is an equality or a refusal.
