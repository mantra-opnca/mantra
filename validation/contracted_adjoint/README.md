# A contracted adjoint for the `LaplaceContinuous` gradient of a neural ODE

**Question (issue #455).** The gradient of the Laplace log-determinant needs third derivatives of the
ODE solution, but only contracted with weights that are fixed at the conditional mode. Does one
forward solve carrying the contracted sensitivities and one backward solve beat the existing routes
where there are many structural parameters and few random effects, which is a neural ODE?

**Protocol.** [`protocol.json`](protocol.json) was committed before any of the code or any
measurement. It fixes the covered models, the accuracy criteria, the workload, how time and memory
are measured, and the go rule: at least twice as fast as the fastest existing route in every cell
with 100 or more weights and two or more random effects, the same gradient, and no more memory.
Anything else is a no-go.

No result is recorded yet.
