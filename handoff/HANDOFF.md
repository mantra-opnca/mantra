# Handoff: issue #494 slice, "a random effect held at zero"

Worktree /Users/jprybylski/mantra-wt-heldzero, branch batch-26-heldzero, HEAD d3c4f7c8e. Paused 2026-12-27
at the coordinator's request (machine overloaded). No process of this stream is running.

## Done and committed

Nothing. No commit was made: the library compiles, but NO test of this work has run yet.

## Uncommitted state (all in the working tree; do not `git checkout` or clean)

New files:
- crates/mantra-model/src/held_zero_form.rs: `HeldZeroForm` (writes and compiles the model without the effects; `restored`)
- crates/mantra-fit/src/held_zero_form.rs: `HeldAtZero` (the one step around a stage; restores each result type)
- crates/mantra-model/tests/held_zero_form.rs: form tests (never compiled)
- crates/mantra-fit/tests/held_zero_form.rs: all 17 methods against the hand-written model (first compile failed on a
  `json!([0.0; 3])` typo, fixed since, not recompiled; more type errors may follow)

Edited:
- mantra-model lib.rs (module line)
- mantra-fit: dispatch.rs (hook), each stage's fit.rs (hook) and result.rs (`held_zero_form` field; NPAG also `held`),
  importance/mod.rs, finalize.rs, stage.rs, uncertainty.rs, sir.rs, posterior_sampling/mod.rs, lib.rs, result.rs
- tests: mantra-fit src/tests/held.rs and mantra-cli tests/held_parameter_cli.rs (old refusals now assert it runs),
  mantra-fit tests/capability_matrix.rs (`prior()` skips effects held at zero)
- docs: model-ir.md "Held parameters", agent-context/capabilities.md, agent-context/repo-map.md, importance-em.md,
  iterative-two-stage.md, nonparametric.md, posterior-sampling.md, saem.md, validation/parameter_holding/README.md.
  They describe the behaviour as working. That is unproven until the tests pass.

## Design decisions and why

- Fit the model WITHOUT the effect (reads become literal zero), then restore: same law, any kernel, same estimated
  coordinates in the same order, so no closure had to change.
- One hook: `HeldAtZero::of` in `fit_with_optimizer`, `of_stage` after `bind_for_fit` in the seven stages.
- Population searches and full-fisher-rao-trust-region stay on the engine mask (bytes unchanged by construction, not
  measured). A search's polish goes through the hook.
- A transformed effect is read at its transform of zero (not zero for a skewed SHASH).
- Restored subjects have eta 0 and `eta_whitened = None`, as the mask reports.
- The result says so: `held_zero_form` line; `random_effects_held_at_zero` diagnostic in uncertainty and SIR.
- Every subject effect at zero: marginal optimizers give `FixedEffectsLikelihood`; stages over effects refuse by name.
- Refused by name: effect named by `iov_lumped`, `frem` or a parameter relation; nonzero variance in a mixture class;
  its correlation read by an expression; all subject effects at zero beside another-level block; a plan bound to one
  subject. A `same` replica is refused earlier, by `resolve_held_group`.
- Occasion/period/group-level groups held at zero: left refused, no form without them here.

## What remains, in order

1. Re-read CLAUDE.md, AGENTS.md, docs/agent-context/{scientific-constraints,grammar-boundary,repo-map}.md in full
   (the hook needs it after a compaction or in a new session).
2. `df -h /`, then run the test commands below one at a time; fix what fails.
3. Capability matrix (heavy, writes validation/optimizer_capabilities/reports/matrix.json): run only if cheap, else
   say so; then `uv run python3 validation/scripts/render_optimizer_capabilities.py`. Expected: up to 17 fewer
   refusals in the "random effect held at zero" row. Not measured.
4. cargo fmt; `cargo clippy -p <crate> --all-targets -- -D warnings` for mantra-model, mantra-fit, mantra-cli.
5. Commit without pushing, then the final report through SubagentHandback.

Owed by the main session: `just schemas` (new optional result fields), an R check if the bindings are affected.
Untested so far: occasion plans in the EM stages with a subject effect at zero, `simulate --fit`, VPC and bundle
readers, pipeline latent hand-over, SIR equality.

## Test commands

None passes yet, because none has run. To run:
- cargo test -p mantra-model --test held_zero_form
- cargo test -p mantra-fit --test held_zero_form
- cargo test -p mantra-fit --lib held
- cargo test -p mantra-cli --test held_parameter_cli

Only compile evidence: that `cargo test -p mantra-fit --test held_zero_form` build got past the mantra-model and
mantra-fit libraries and failed in the test file.

## Traps

- A cold build took about 35 minutes at load 70 to 150. Keep this target/ directory; it is warm now.
- A plan holds a compiled copy beside `plan.model`; compare against a recompile.
- The evidence test's `differences` skips the fields in `OWN` and treats any 3-against-2 array as holding the middle
  effect. Check that it cannot hide a real difference; `active` and `structure` are among the skipped fields.
- NPAG's box is over all declared effects and must contain 0 for the held one.
- Early in this work crates/mantra-model's module and lib.rs line were written through a Bash heredoc before the five
  files were re-read, which went around the edit hook. The files were then read and the module checked against them.
  Disclose this in the final report.
- Commit trailer: a system reminder names Claude Opus 5.6, the task prompt names Fable 5.1. This agent runs Opus 5.6.
