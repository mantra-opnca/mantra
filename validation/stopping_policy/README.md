# Declared stopping and step-acceptance policy (issue #263)

`FitConfig::stopping` (`StoppingPolicy`) states how a fit decides it is done and which steps it
takes, per call: the plateau's objective form and the trust-region step gate, the trust-region
acceptance ratio and radius bounds, and the Armijo constants of the line-search optimizers. Before
this they were literals in the fitters, so comparing stopping rules meant patching the crate (the
#231 study used a patched worktree).

Every field defaults to the fitter's own rule. An unspecified policy therefore *is* the historical
behavior, and `just consolidation-invariance` is the proof: against the commit before #263, every
fit and CLI case is byte-identical except the `--help` text of the four `fit*` commands, which gained
the flags (`--expect 'cli/help/fit*'`). A policy is recorded in the fit result (`stopping_policy`) and
the bundle's `configuration.json` only when one was declared, so default results and the golden bundle
do not change.

A rule an optimizer family never reads is an error naming the rule, not ignored: Armijo constants for
a trust-region fitter, an acceptance ratio or radius bound for a line-search one, and the step gate
for anything but the shared trust-region controller (which the occasion, group, group-occasion and
group-chain fitters share with `rtr`; `mantra fit` runs them through `rtr` on such a plan).

## What each rule does

`stopping_policy_evidence` (`crates/mantra-fit/examples`) varies one rule at a time on
`validation/basic` and records the outcome next to the default's. Regenerate with
`just stopping-policy-evidence`.

![Each declared rule changes the outcome it names](reports/stopping_policy.png)

<!-- tables:begin -->
**Plateau objective form (plateau is the only stopping rule; rtr has its step gate removed)**

| Optimizer | Rule | Converged | Ended on | Iterations | Objective | Largest radius | Rejected steps |
|---|---|---|---|---:|---:|---:|---:|
| rtr | historical | yes | plateau | 5 | -32.9841 | 4.00 | 0 |
| rtr | absolute | yes | plateau | 5 | -32.9841 | 4.00 | 0 |
| rtr | relative | yes | plateau | 3 | -32.5880 | 4.00 | 0 |
| joint-simultaneous | historical | yes | plateau | 1 | -27.0819 | 1.00 | 0 |
| joint-simultaneous | absolute | yes | plateau | 11 | -32.9843 | 16.00 | 2 |
| joint-simultaneous | relative | yes | plateau | 1 | -27.0819 | 1.00 | 0 |
| natural-gradient | historical | yes | plateau | 8 | -32.7270 | n/a | 0 |
| natural-gradient | absolute | yes | plateau | 46 | -32.9677 | n/a | 0 |
| natural-gradient | relative | yes | plateau | 8 | -32.7270 | n/a | 0 |
| bfgs | historical | yes | plateau | 11 | -32.8946 | n/a | 0 |
| bfgs | absolute | yes | plateau | 17 | -32.9839 | n/a | 0 |
| bfgs | relative | yes | plateau | 11 | -32.8946 | n/a | 0 |
| rbfgs | historical | yes | plateau | 11 | -32.9673 | n/a | 0 |
| rbfgs | absolute | yes | plateau | 13 | -32.9760 | n/a | 0 |
| rbfgs | relative | yes | plateau | 11 | -32.9673 | n/a | 0 |

**Trust-region plateau step gate**

| Optimizer | Rule | Converged | Ended on | Iterations | Objective | Largest radius | Rejected steps |
|---|---|---|---|---:|---:|---:|---:|
| rtr | historical (1e-5) | yes | plateau | 8 | -32.9843 | 4.00 | 0 |
| rtr | 1e-1 | yes | plateau | 6 | -32.9843 | 4.00 | 0 |
| rtr | none | yes | plateau | 6 | -32.9843 | 4.00 | 0 |
| rtr | 0 (never) | yes | objective's resolution | 10 | -32.9843 | 4.00 | 2 |

**Trust-region acceptance ratio and radius bounds**

| Optimizer | Rule | Converged | Ended on | Iterations | Objective | Largest radius | Rejected steps |
|---|---|---|---|---:|---:|---:|---:|
| rtr | default | yes | gradient tolerance | 7 | -32.9843 | 4.00 | 0 |
| rtr | acceptance_ratio 0.2 | yes | gradient tolerance | 7 | -32.9843 | 4.00 | 0 |
| rtr | radius_max 0.5 | yes | gradient tolerance | 21 | -32.9843 | 0.50 | 0 |
| rtr | radius_max 10 | yes | gradient tolerance | 7 | -32.9843 | 4.00 | 0 |

**Armijo line-search constants (initial step 100)**

| Optimizer | Rule | Converged | Ended on | Iterations | Objective | Largest radius | Rejected steps |
|---|---|---|---|---:|---:|---:|---:|
| natural-gradient | default | no | budget | 60 | -32.9832 | n/a | 0 |
| natural-gradient | armijo_c1 0.9 | no | budget | 60 | -32.9814 | n/a | 0 |
| natural-gradient | armijo_backtrack 0.9 | no | no step found | 1 | -26.7652 | n/a | 0 |
| natural-gradient | armijo_max_trials 1 | no | no step found | 1 | -26.7652 | n/a | 0 |
| bfgs | default | yes | plateau | 33 | -32.9843 | n/a | 0 |
| bfgs | armijo_c1 0.9 | no | budget | 60 | -32.9843 | n/a | 0 |
| bfgs | armijo_backtrack 0.9 | no | no step found | 1 | -26.7652 | n/a | 0 |
| bfgs | armijo_max_trials 1 | no | no step found | 1 | -26.7652 | n/a | 0 |
| rbfgs | default | yes | plateau | 23 | -32.9843 | n/a | 0 |
| rbfgs | armijo_c1 0.9 | no | budget | 60 | -32.9843 | n/a | 0 |
| rbfgs | armijo_backtrack 0.9 | no | no step found | 1 | -26.7652 | n/a | 0 |
| rbfgs | armijo_max_trials 1 | no | no step found | 1 | -26.7652 | n/a | 0 |
<!-- tables:end -->

Reading the tables:

<!-- reading:start -->
- **Plateau form.** Relative scales the change by `1 + |objective|`, so at a given tolerance it stops
  earlier where the objective is large and, on this fixture, never later. `historical` is each family's
  own form, so it matches `absolute` for `rtr` and `relative` for the others; the comparator, sign
  convention and gradient norm of each family stay its own (`docs/extending-optimizers.md`).
- **Step gate.** The plateau needs a short accepted step. With the default gate `rtr` here stops on the
  plateau after 8 iterations, where a looser or no gate stops it after 6. A gate of `0` can never be met, so the plateau
  never stops the fit. It ends instead at the objective's resolution (issue #34): with no step left
  that the objective can tell apart from its own error, under the same gradient bound the plateau is
  held to, which these configs make vacuous. Before that stop it ran to its budget.
- **Acceptance ratio.** On this fixture every accepted step already agrees with the model far above
  the ratios a declared value may take (`[0, 0.25)`), so the ratio changes nothing here; the unit test
  `acceptance_ratio_decides_which_steps_the_trust_region_takes` shows the mechanism on a problem
  built to have a step with `rho = 0.1`. The radius cap, by contrast, slows the fit threefold (21 iterations against 7).
- **Armijo.** `armijo_backtrack` 0.9 and `armijo_max_trials` 1 cannot reach an acceptable step from an
  initial step of 100, so the fit stops after one iteration with no step taken; `armijo_c1` 0.9 accepts
  shorter steps and, on `bfgs` and `rbfgs`, does not converge within the budget.
<!-- reading:end -->

## Tests

| Rule | Test that fails if the rule is ignored |
|---|---|
| plateau form, every family | `tests/stopping_policy.rs::plateau_objective_form_changes_when_each_family_stops` |
| step gate | `rtr.rs::declared_plateau_rules_change_the_decision`, `tests/stopping_policy.rs::plateau_step_gate_changes_when_a_trust_region_fit_stops` |
| acceptance ratio, radius bounds | `tests/stopping_policy.rs::{acceptance_ratio_decides_which_steps_the_trust_region_takes, radius_bounds_cap_and_floor_the_trust_region}` |
| Armijo constants | `tests/stopping_policy.rs::armijo_rules_change_the_line_search_of_every_line_search_optimizer` |
| group chain reaches the controller | `tests/group_chain_fit.rs::a_declared_stopping_policy_reaches_the_group_chain_fitter` |
| rejected combinations | `tests/stopping_policy.rs::a_knob_the_optimizer_never_reads_is_rejected_by_every_entry_point`, `stopping_policy.rs` unit tests |
| result and bundle record it only when declared | `tests/stopping_policy.rs::a_result_states_a_declared_policy_and_omits_the_default`, `mantra-cli/tests/stopping_policy_cli.rs` |
