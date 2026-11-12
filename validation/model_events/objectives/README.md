# Model-triggered events: every objective and optimizer (issue #326)

Every optimizer in the catalog, every marginal approximation, every population objective, the
population searches, a population prior, the saddle audit and escape, and `mantra fit-pipeline`,
fitted to one model with a generated event: the #194 recovery study's rescue `TRES exp(ETA_T)`
after the state start, on its NumPy-simulated population of 40 subjects
(`validation/scripts/model_events_objectives.py`, reusing `model_events_recovery.simulate`). Each row
is judged by what it estimates:

- the `LaplaceContinuous` fits that converge reach `rtr`'s optimum (objective within `1e-3` nats:
  each stops by its own test);
- `natural-gradient`, `fisher` and `euclidean` end on their budgets, as they do on models without
  events (`validation/ferx`, `validation/adjoint_laplace`, `validation/parameter_holding`); their
  objective is never below `rtr`'s;
- AGQ, the expected-curvature Laplace term, a MAP fit and the iterative two-stage stage estimate
  other objectives: `K` and `TRES` within 3 standard errors (`rtr`'s) of the truth;
- `gage` and `cma-es` search `K` and `TRES` with everything else held at the start, on a budget and
  with no gradient test: the best candidate's objective is below the start's;
- the first-order, conditional first-order and prior-moment laws (the last on an additive-error
  twin) are estimates of their own laws. The first-order law's value with events at the start is
  checked against an independent NumPy computation of the law from the closed form.

Decision gate 6 (owner, 2026-11-12): the conditional first-order law linearizes at each subject's
mode and reads its residual variance at eta = 0, so its result names each subject whose decisions
differ between the two (`model_events.decision_differences`); the first-order result states that
its decisions are made at eta = 0. On the grazing population of
[`../README.md`](../README.md#grazing), where subjects' peaks straddle a rising threshold, the
conditional first-order fit names subjects; on the Stage 5 threshold population it names none.

Every commit runs one replicate ([`README.smoke.md`](README.smoke.md)); the full study is
`just on-demand model-events-objectives` (eight replicates).

<!-- model-events-objectives:start -->
| seed | optimizer or objective | judged against | converged | K | TRES |  |
|---:|---|---|---|---:|---:|---|
| 194 | rtr | the reference | yes | 0.3023 | 6.063 | - |
| 194 | bfgs | rtr's optimum | yes | 0.3023 | 6.063 | objective +1.15e-05 from rtr's |
| 194 | lbfgs | rtr's optimum | yes | 0.3023 | 6.063 | objective +8.98e-06 from rtr's |
| 194 | rbfgs | rtr's optimum | yes | 0.3023 | 6.063 | objective +1.48e-05 from rtr's |
| 194 | joint-simultaneous | rtr's optimum | yes | 0.3023 | 6.063 | objective +2.23e-04 from rtr's |
| 194 | joint-simultaneous (non-centered) | rtr's optimum | yes | 0.3023 | 6.063 | objective +2.23e-04 from rtr's |
| 194 | saddle audit | rtr's optimum | yes | 0.3023 | 6.063 | objective +0.00e+00 from rtr's |
| 194 | saddle escape | rtr's optimum | yes | 0.3023 | 6.063 | objective +0.00e+00 from rtr's |
| 194 | multistart | rtr's optimum | yes | 0.3023 | 6.063 | objective -2.57e-09 from rtr's |
| 194 | natural-gradient | its budget (known) | no | 0.2609 | 6.067 | objective +3.98e+00 from rtr's |
| 194 | fisher | its budget (known) | no | 0.2608 | 6.067 | objective +3.99e+00 from rtr's |
| 194 | euclidean | its budget (known) | no | 0.3023 | 6.063 | objective +1.71e-04 from rtr's |
| 194 | AGQ, 3 nodes | the truth | yes | 0.3023 | 6.063 | z K +0.15, z TRES +0.73 |
| 194 | expected curvature | the truth | yes | 0.3026 | 6.073 | z K +0.17, z TRES +0.84 |
| 194 | MAP under a prior on K | the truth | yes | 0.3022 | 6.063 | z K +0.15, z TRES +0.73 |
| 194 | iterative two-stage | the truth | no | 0.3027 | 6.074 | z K +0.18, z TRES +0.85 |
| 194 | gage | the start | no | 0.2975 | 5.916 | objective 44.35 below the start's |
| 194 | cma-es | the start | no | 0.3016 | 6.021 | objective 44.67 below the start's |
| 194 | first-order | its own law | yes | 0.2246 | 4.244 | - |
| 194 | conditional first-order | its own law | yes | 0.2308 | 6.018 | - |
| 194 | prior-moment, 3 nodes (additive twin) | its own law | yes | 0.3076 | 6.045 | - |
| 194 | fit-pipeline (first-order, then Laplace) | rtr's optimum | yes | 0.3023 | 6.063 | objective -4.44e-09 from rtr's |
| 195 | rtr | the reference | yes | 0.3095 | 5.888 | - |
| 195 | bfgs | rtr's optimum | yes | 0.3095 | 5.888 | objective +1.80e-05 from rtr's |
| 195 | lbfgs | rtr's optimum | yes | 0.3096 | 5.888 | objective +3.21e-05 from rtr's |
| 195 | rbfgs | rtr's optimum | yes | 0.3095 | 5.888 | objective +1.96e-05 from rtr's |
| 195 | joint-simultaneous | rtr's optimum | yes | 0.3095 | 5.888 | objective +4.43e-05 from rtr's |
| 195 | joint-simultaneous (non-centered) | rtr's optimum | yes | 0.3095 | 5.888 | objective +4.43e-05 from rtr's |
| 195 | saddle audit | rtr's optimum | yes | 0.3095 | 5.888 | objective +0.00e+00 from rtr's |
| 195 | saddle escape | rtr's optimum | yes | 0.3095 | 5.888 | objective +0.00e+00 from rtr's |
| 195 | multistart | rtr's optimum | yes | 0.3095 | 5.888 | objective -4.61e-08 from rtr's |
| 195 | natural-gradient | its budget (known) | no | 0.2553 | 5.847 | objective +4.61e+00 from rtr's |
| 195 | fisher | its budget (known) | no | 0.2544 | 5.851 | objective +4.77e+00 from rtr's |
| 195 | euclidean | its budget (known) | no | 0.3098 | 5.874 | objective +1.14e+00 from rtr's |
| 195 | AGQ, 3 nodes | the truth | yes | 0.3095 | 5.888 | z K +0.51, z TRES -1.63 |
| 195 | expected curvature | the truth | yes | 0.3098 | 5.895 | z K +0.53, z TRES -1.53 |
| 195 | MAP under a prior on K | the truth | yes | 0.3091 | 5.888 | z K +0.49, z TRES -1.64 |
| 195 | iterative two-stage | the truth | no | 0.3099 | 5.896 | z K +0.53, z TRES -1.51 |
| 195 | gage | the start | no | 0.2975 | 5.916 | objective 36.02 below the start's |
| 195 | cma-es | the start | no | 0.3091 | 5.808 | objective 36.26 below the start's |
| 195 | first-order | its own law | no | 0.2154 | 4 | - |
| 195 | conditional first-order | its own law | yes | 0.209 | 5.934 | - |
| 195 | prior-moment, 3 nodes (additive twin) | its own law | yes | 0.3592 | 6.017 | - |
| 195 | fit-pipeline (first-order, then Laplace) | rtr's optimum | yes | 0.3095 | 5.888 | objective -4.60e-08 from rtr's |
| 196 | rtr | the reference | yes | 0.2972 | 6.082 | - |
| 196 | bfgs | rtr's optimum | yes | 0.2972 | 6.082 | objective +8.73e-07 from rtr's |
| 196 | lbfgs | rtr's optimum | yes | 0.2972 | 6.082 | objective +1.56e-06 from rtr's |
| 196 | rbfgs | rtr's optimum | yes | 0.2972 | 6.082 | objective +1.74e-06 from rtr's |
| 196 | joint-simultaneous | rtr's optimum | yes | 0.2972 | 6.082 | objective +2.32e-04 from rtr's |
| 196 | joint-simultaneous (non-centered) | rtr's optimum | yes | 0.2972 | 6.082 | objective +2.32e-04 from rtr's |
| 196 | saddle audit | rtr's optimum | yes | 0.2972 | 6.082 | objective +0.00e+00 from rtr's |
| 196 | saddle escape | rtr's optimum | yes | 0.2972 | 6.082 | objective +0.00e+00 from rtr's |
| 196 | multistart | rtr's optimum | yes | 0.2972 | 6.082 | objective -1.83e-09 from rtr's |
| 196 | natural-gradient | its budget (known) | no | 0.2637 | 6.12 | objective +3.81e+00 from rtr's |
| 196 | fisher | its budget (known) | no | 0.2637 | 6.12 | objective +3.80e+00 from rtr's |
| 196 | euclidean | its budget (known) | no | 0.2972 | 6.081 | objective +5.60e-04 from rtr's |
| 196 | AGQ, 3 nodes | the truth | yes | 0.2972 | 6.081 | z K -0.23, z TRES +1.01 |
| 196 | expected curvature | the truth | yes | 0.2975 | 6.09 | z K -0.20, z TRES +1.12 |
| 196 | MAP under a prior on K | the truth | yes | 0.2972 | 6.082 | z K -0.23, z TRES +1.01 |
| 196 | iterative two-stage | the truth | no | 0.2978 | 6.102 | z K -0.18, z TRES +1.26 |
| 196 | gage | the start | no | 0.2975 | 5.916 | objective 42.14 below the start's |
| 196 | cma-es | the start | no | 0.2988 | 6.012 | objective 42.35 below the start's |
| 196 | first-order | its own law | yes | 0.2368 | 4.874 | - |
| 196 | conditional first-order | its own law | yes | 0.254 | 6.032 | - |
| 196 | prior-moment, 3 nodes (additive twin) | its own law | yes | 0.3112 | 6.18 | - |
| 196 | fit-pipeline (first-order, then Laplace) | rtr's optimum | yes | 0.2972 | 6.082 | objective +1.38e-08 from rtr's |
| 197 | rtr | the reference | yes | 0.2947 | 5.956 | - |
| 197 | bfgs | rtr's optimum | yes | 0.2947 | 5.956 | objective +1.45e-06 from rtr's |
| 197 | lbfgs | rtr's optimum | yes | 0.2947 | 5.956 | objective +1.16e-06 from rtr's |
| 197 | rbfgs | rtr's optimum | yes | 0.2947 | 5.956 | objective +2.20e-06 from rtr's |
| 197 | joint-simultaneous | rtr's optimum | yes | 0.2947 | 5.956 | objective +1.32e-04 from rtr's |
| 197 | joint-simultaneous (non-centered) | rtr's optimum | yes | 0.2947 | 5.956 | objective +1.32e-04 from rtr's |
| 197 | saddle audit | rtr's optimum | yes | 0.2947 | 5.956 | objective +0.00e+00 from rtr's |
| 197 | saddle escape | rtr's optimum | yes | 0.2947 | 5.956 | objective +0.00e+00 from rtr's |
| 197 | multistart | rtr's optimum | yes | 0.2947 | 5.956 | objective -1.14e-13 from rtr's |
| 197 | natural-gradient | its budget (known) | no | 0.2601 | 5.977 | objective +3.48e+00 from rtr's |
| 197 | fisher | its budget (known) | no | 0.2602 | 5.976 | objective +3.48e+00 from rtr's |
| 197 | euclidean | its budget (known) | no | 0.2945 | 5.955 | objective +5.23e-03 from rtr's |
| 197 | AGQ, 3 nodes | the truth | yes | 0.2947 | 5.956 | z K -0.40, z TRES -0.55 |
| 197 | expected curvature | the truth | yes | 0.295 | 5.966 | z K -0.37, z TRES -0.43 |
| 197 | MAP under a prior on K | the truth | yes | 0.2948 | 5.956 | z K -0.39, z TRES -0.55 |
| 197 | iterative two-stage | the truth | no | 0.2951 | 5.968 | z K -0.36, z TRES -0.41 |
| 197 | gage | the start | no | 0.2975 | 5.916 | objective 32.99 below the start's |
| 197 | cma-es | the start | no | 0.2909 | 5.883 | objective 33.04 below the start's |
| 197 | first-order | its own law | yes | 0.2352 | 4.574 | - |
| 197 | conditional first-order | its own law | yes | 0.2496 | 6.092 | - |
| 197 | prior-moment, 3 nodes (additive twin) | its own law | yes | 0.3051 | 5.961 | - |
| 197 | fit-pipeline (first-order, then Laplace) | rtr's optimum | yes | 0.2947 | 5.956 | objective +2.06e-09 from rtr's |
| 198 | rtr | the reference | yes | 0.2986 | 6.083 | - |
| 198 | bfgs | rtr's optimum | yes | 0.2988 | 6.083 | objective +1.36e-04 from rtr's |
| 198 | lbfgs | rtr's optimum | yes | 0.2988 | 6.083 | objective +1.70e-04 from rtr's |
| 198 | rbfgs | rtr's optimum | yes | 0.2986 | 6.083 | objective +5.31e-05 from rtr's |
| 198 | joint-simultaneous | rtr's optimum | yes | 0.2986 | 6.083 | objective +1.01e-04 from rtr's |
| 198 | joint-simultaneous (non-centered) | rtr's optimum | yes | 0.2986 | 6.083 | objective +1.01e-04 from rtr's |
| 198 | saddle audit | rtr's optimum | yes | 0.2986 | 6.083 | objective +0.00e+00 from rtr's |
| 198 | saddle escape | rtr's optimum | yes | 0.2986 | 6.083 | objective +0.00e+00 from rtr's |
| 198 | multistart | rtr's optimum | yes | 0.2986 | 6.083 | objective +7.60e-09 from rtr's |
| 198 | natural-gradient | its budget (known) | no | 0.259 | 6.114 | objective +3.42e+00 from rtr's |
| 198 | fisher | its budget (known) | no | 0.2566 | 6.114 | objective +3.82e+00 from rtr's |
| 198 | euclidean | its budget (known) | no | 0.2986 | 6.069 | objective +1.70e+00 from rtr's |
| 198 | AGQ, 3 nodes | the truth | yes | 0.2986 | 6.083 | z K -0.09, z TRES +1.35 |
| 198 | expected curvature | the truth | yes | 0.299 | 6.09 | z K -0.06, z TRES +1.45 |
| 198 | MAP under a prior on K | the truth | yes | 0.2987 | 6.083 | z K -0.09, z TRES +1.35 |
| 198 | iterative two-stage | the truth | yes | 0.2991 | 6.092 | z K -0.06, z TRES +1.50 |
| 198 | gage | the start | no | 0.2975 | 5.916 | objective 41.04 below the start's |
| 198 | cma-es | the start | no | 0.2988 | 6.012 | objective 41.20 below the start's |
| 198 | first-order | its own law | no | 0.2231 | 4 | - |
| 198 | conditional first-order | its own law | yes | 0.2533 | 5.974 | - |
| 198 | prior-moment, 3 nodes (additive twin) | its own law | yes | 0.322 | 6.185 | - |
| 198 | fit-pipeline (first-order, then Laplace) | rtr's optimum | yes | 0.2986 | 6.083 | objective +9.39e-09 from rtr's |
| 199 | rtr | the reference | yes | 0.2829 | 6.141 | - |
| 199 | bfgs | rtr's optimum | yes | 0.2829 | 6.141 | objective +1.07e-05 from rtr's |
| 199 | lbfgs | rtr's optimum | yes | 0.283 | 6.141 | objective +1.06e-05 from rtr's |
| 199 | rbfgs | rtr's optimum | yes | 0.283 | 6.141 | objective +1.24e-05 from rtr's |
| 199 | joint-simultaneous | rtr's optimum | yes | 0.2829 | 6.141 | objective +4.20e-05 from rtr's |
| 199 | joint-simultaneous (non-centered) | rtr's optimum | yes | 0.2829 | 6.141 | objective +4.20e-05 from rtr's |
| 199 | saddle audit | rtr's optimum | yes | 0.2829 | 6.141 | objective +0.00e+00 from rtr's |
| 199 | saddle escape | rtr's optimum | yes | 0.2829 | 6.141 | objective +0.00e+00 from rtr's |
| 199 | multistart | rtr's optimum | yes | 0.2829 | 6.141 | objective +2.19e-11 from rtr's |
| 199 | natural-gradient | its budget (known) | no | 0.2563 | 6.15 | objective +1.37e+00 from rtr's |
| 199 | fisher | its budget (known) | no | 0.2562 | 6.15 | objective +1.39e+00 from rtr's |
| 199 | euclidean | its budget (known) | no | 0.2829 | 6.137 | objective +8.95e-02 from rtr's |
| 199 | AGQ, 3 nodes | the truth | yes | 0.2829 | 6.141 | z K -1.03, z TRES +1.84 |
| 199 | expected curvature | the truth | yes | 0.2832 | 6.15 | z K -1.01, z TRES +1.96 |
| 199 | MAP under a prior on K | the truth | yes | 0.2834 | 6.141 | z K -1.00, z TRES +1.84 |
| 199 | iterative two-stage | the truth | no | 0.2834 | 6.159 | z K -1.00, z TRES +2.08 |
| 199 | gage | the start | yes | 0.2904 | 5.916 | objective 40.57 below the start's |
| 199 | cma-es | the start | no | 0.2847 | 6.075 | objective 41.32 below the start's |
| 199 | first-order | its own law | yes | 0.2179 | 4.068 | - |
| 199 | conditional first-order | its own law | yes | 0.2429 | 6.288 | - |
| 199 | prior-moment, 3 nodes (additive twin) | its own law | yes | 0.3119 | 6.171 | - |
| 199 | fit-pipeline (first-order, then Laplace) | rtr's optimum | yes | 0.2829 | 6.141 | objective +1.57e-09 from rtr's |
| 200 | rtr | the reference | yes | 0.2922 | 5.91 | - |
| 200 | bfgs | rtr's optimum | yes | 0.2922 | 5.91 | objective +1.59e-06 from rtr's |
| 200 | lbfgs | rtr's optimum | yes | 0.2922 | 5.91 | objective +1.61e-06 from rtr's |
| 200 | rbfgs | rtr's optimum | yes | 0.2922 | 5.91 | objective +1.59e-06 from rtr's |
| 200 | joint-simultaneous | rtr's optimum | yes | 0.2922 | 5.91 | objective +3.82e-04 from rtr's |
| 200 | joint-simultaneous (non-centered) | rtr's optimum | yes | 0.2922 | 5.91 | objective +3.82e-04 from rtr's |
| 200 | saddle audit | rtr's optimum | yes | 0.2922 | 5.91 | objective +0.00e+00 from rtr's |
| 200 | saddle escape | rtr's optimum | yes | 0.2922 | 5.91 | objective +0.00e+00 from rtr's |
| 200 | multistart | rtr's optimum | yes | 0.2922 | 5.91 | objective -7.11e-14 from rtr's |
| 200 | natural-gradient | its budget (known) | no | 0.2611 | 5.903 | objective +3.12e+00 from rtr's |
| 200 | fisher | its budget (known) | no | 0.2611 | 5.903 | objective +3.12e+00 from rtr's |
| 200 | euclidean | its budget (known) | no | 0.2922 | 5.91 | objective +5.00e-03 from rtr's |
| 200 | AGQ, 3 nodes | the truth | yes | 0.2922 | 5.91 | z K -0.61, z TRES -0.98 |
| 200 | expected curvature | the truth | yes | 0.2926 | 5.922 | z K -0.58, z TRES -0.85 |
| 200 | MAP under a prior on K | the truth | yes | 0.2924 | 5.91 | z K -0.60, z TRES -0.98 |
| 200 | iterative two-stage | the truth | no | 0.2928 | 5.928 | z K -0.57, z TRES -0.78 |
| 200 | gage | the start | yes | 0.2904 | 5.916 | objective 31.49 below the start's |
| 200 | cma-es | the start | no | 0.2848 | 5.853 | objective 31.50 below the start's |
| 200 | first-order | its own law | yes | 0.2501 | 4.916 | - |
| 200 | conditional first-order | its own law | yes | 0.2715 | 5.907 | - |
| 200 | prior-moment, 3 nodes (additive twin) | its own law | yes | 0.3054 | 5.975 | - |
| 200 | fit-pipeline (first-order, then Laplace) | rtr's optimum | yes | 0.2922 | 5.91 | objective +9.90e-09 from rtr's |
| 201 | rtr | the reference | yes | 0.2959 | 5.868 | - |
| 201 | bfgs | rtr's optimum | yes | 0.2959 | 5.868 | objective +3.22e-06 from rtr's |
| 201 | lbfgs | rtr's optimum | yes | 0.2959 | 5.868 | objective +2.88e-06 from rtr's |
| 201 | rbfgs | rtr's optimum | yes | 0.2958 | 5.868 | objective +2.27e-06 from rtr's |
| 201 | joint-simultaneous | rtr's optimum | yes | 0.2958 | 5.867 | objective +9.87e-05 from rtr's |
| 201 | joint-simultaneous (non-centered) | rtr's optimum | yes | 0.2958 | 5.867 | objective +9.86e-05 from rtr's |
| 201 | saddle audit | rtr's optimum | yes | 0.2959 | 5.868 | objective +0.00e+00 from rtr's |
| 201 | saddle escape | rtr's optimum | yes | 0.2959 | 5.868 | objective +0.00e+00 from rtr's |
| 201 | multistart | rtr's optimum | yes | 0.2959 | 5.868 | objective -6.91e-08 from rtr's |
| 201 | natural-gradient | its budget (known) | no | 0.2596 | 5.848 | objective +3.47e+00 from rtr's |
| 201 | fisher | its budget (known) | no | 0.2594 | 5.849 | objective +3.50e+00 from rtr's |
| 201 | euclidean | its budget (known) | no | 0.2958 | 5.855 | objective +1.28e-01 from rtr's |
| 201 | AGQ, 3 nodes | the truth | yes | 0.2958 | 5.867 | z K -0.29, z TRES -1.66 |
| 201 | expected curvature | the truth | yes | 0.2962 | 5.877 | z K -0.27, z TRES -1.53 |
| 201 | MAP under a prior on K | the truth | yes | 0.2959 | 5.868 | z K -0.29, z TRES -1.65 |
| 201 | iterative two-stage | the truth | no | 0.2965 | 5.887 | z K -0.25, z TRES -1.40 |
| 201 | gage | the start | no | 0.2975 | 5.916 | objective 29.49 below the start's |
| 201 | cma-es | the start | no | 0.2956 | 5.722 | objective 29.52 below the start's |
| 201 | first-order | its own law | yes | 0.227 | 4.188 | - |
| 201 | conditional first-order | its own law | yes | 0.2264 | 5.791 | - |
| 201 | prior-moment, 3 nodes (additive twin) | its own law | yes | 0.2982 | 5.794 | - |
| 201 | fit-pipeline (first-order, then Laplace) | rtr's optimum | yes | 0.2959 | 5.868 | objective -3.01e-08 from rtr's |

Truth `K` 0.3, `TRES` 6. The first-order law's value at the start agrees with the NumPy computation to 8.2e-09 relative (bound 1e-06): its estimates are that law's. Decision gate 6 on the grazing population: the conditional first-order fit names 9 subject(s) whose decisions differ between the mode and eta = 0; the first-order result states "made at eta = 0 for every subject: the first-order law's own".
<!-- model-events-objectives:end -->

<!-- evidence-tier: full -->
