# Handoff: issue #476 slice 2 (one ODE solver chosen per fit)

Branch batch-26-solver, off batch-26 at 6ee3a1efc. The agent was stopped about 20 minutes in to save machine
load and usage. It wrote no handoff. The commit before this one declares the go rule
(0d8e1405b). This WIP commit holds 25 edited and 6 new files: nothing here was compiled, tested or reviewed.
Treat it as a draft to read, not as work to trust. The plan is section A5 of the batch 26 plan: copy slice 1's
pattern (JointPassRealization::Auto, resolve_joint_pass), probe every subject at the starting values with the
existing pace test, record one choice with its reason, restart on the implicit solver if the model turns stiff,
Laplace and AGQ fits first, evidence in validation/ode_solver_cost/ against the go rule.
