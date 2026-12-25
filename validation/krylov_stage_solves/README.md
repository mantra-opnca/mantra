# Krylov solves of a Rosenbrock stage

Issue #165 asked whether a Krylov method would make the linear solves of large ODE systems cheaper.
This is a prototype outside production. It counts operations and times nothing, so its numbers do not
depend on the machine. It is a record of a decision, not a preregistered study: the counts were read
before this page was written.

**The question.** A step of `rodas4_jet` solves six systems in the stage matrix `I/(gamma h) - J`.
MANTRA factors that matrix once and solves six times. Unrestarted GMRES factors nothing and pays for
each iteration instead.

**The problems.** `field` is diffusion with saturable loss between zero-flux ends, so its matrix is
tridiagonal, as a 1D `spatial_fields` model's is. `network` is a conservative network in which every
state feeds every other, with rates over four decades: the case with no zeros to use. The step is set
so that `h` times the Jacobian's largest entry is 1, 100 or 10,000.

**The counts.** Direct: elimination over the matrix's nonzeros and fill, then six solves. Krylov: six
GMRES solves to the relative residual shown, the true residual being checked at each iteration. One
operation is one multiply-add.

Each cell is Krylov operations over direct operations, with the iterations of one solve in brackets.
Below 1, Krylov does less work.

<!-- operations:start -->
| problem | states | h times the largest entry | relative residual | no preconditioner | diagonal | tridiagonal |
|:---|---:|---:|---:|---:|---:|---:|
| field | 16 | 1 | 0.0001 | 12.4 (4) | 13.6 (4) | 3.73 (1) |
| field | 16 | 1 | 1e-10 | 49.8 (10) | 52.9 (10) | 3.73 (1) |
| field | 16 | 100 | 0.0001 | 110 (16) | 115 (16) | 3.73 (1) |
| field | 16 | 100 | 1e-10 | 110 (16) | 115 (16) | 3.73 (1) |
| field | 16 | 10000 | 0.0001 | 110 (16) | 115 (16) | 3.73 (1) |
| field | 16 | 10000 | 1e-10 | 110 (16) | 115 (16) | 3.73 (1) |
| network | 16 | 1 | 0.0001 | 3.05 (4) | 2.29 (3) | 2.69 (3) |
| network | 16 | 1 | 1e-10 | 8.35 (9) | 7.43 (8) | 8.49 (8) |
| network | 16 | 100 | 0.0001 | 16.9 (15) | 9.94 (10) | 11.3 (10) |
| network | 16 | 100 | 1e-10 | 18.6 (16) | 19.1 (16) | 17.6 (14) |
| network | 16 | 10000 | 0.0001 | 18.6 (16) | 14.2 (13) | 14.3 (12) |
| network | 16 | 10000 | 1e-10 | 18.6 (16) | 19.1 (16) | 21.2 (16) |
| field | 32 | 1 | 0.0001 | 16.8 (5) | 18.3 (5) | 3.66 (1) |
| field | 32 | 1 | 1e-10 | 57.1 (11) | 60.5 (11) | 3.66 (1) |
| field | 32 | 100 | 0.0001 | 311 (29) | 300 (28) | 3.66 (1) |
| field | 32 | 100 | 1e-10 | 372 (32) | 382 (32) | 3.66 (1) |
| field | 32 | 10000 | 0.0001 | 372 (32) | 382 (32) | 3.66 (1) |
| field | 32 | 10000 | 1e-10 | 372 (32) | 382 (32) | 3.66 (1) |
| network | 32 | 1 | 0.0001 | 1.76 (4) | 1.8 (4) | 1.98 (4) |
| network | 32 | 1 | 1e-10 | 3.87 (8) | 3.96 (8) | 4.32 (8) |
| network | 32 | 100 | 0.0001 | 7.02 (13) | 5.82 (11) | 6.32 (11) |
| network | 32 | 100 | 1e-10 | 16.9 (25) | 11.8 (19) | 12.6 (19) |
| network | 32 | 10000 | 0.0001 | 11.5 (19) | 8.61 (15) | 9.29 (15) |
| network | 32 | 10000 | 1e-10 | 20.9 (29) | 15.3 (23) | 16.3 (23) |
| field | 64 | 1 | 0.0001 | 16.6 (5) | 18.2 (5) | 3.63 (1) |
| field | 64 | 1 | 1e-10 | 56.6 (11) | 60 (11) | 3.63 (1) |
| field | 64 | 100 | 0.0001 | 348 (31) | 357 (31) | 3.63 (1) |
| field | 64 | 100 | 1e-10 | 1.36e+03 (64) | 1.38e+03 (64) | 3.63 (1) |
| field | 64 | 10000 | 0.0001 | 1.36e+03 (64) | 1.38e+03 (64) | 3.63 (1) |
| field | 64 | 10000 | 1e-10 | 1.36e+03 (64) | 1.38e+03 (64) | 3.63 (1) |
| network | 64 | 1 | 0.0001 | 0.974 (4) | 0.988 (4) | 1.04 (4) |
| network | 64 | 1 | 1e-10 | 2.06 (8) | 2.09 (8) | 2.2 (8) |
| network | 64 | 100 | 0.0001 | 2.94 (11) | 2.38 (9) | 2.5 (9) |
| network | 64 | 100 | 1e-10 | 6.72 (22) | 5.31 (18) | 5.19 (17) |
| network | 64 | 10000 | 0.0001 | 4.56 (16) | 3.61 (13) | 3.46 (12) |
| network | 64 | 10000 | 1e-10 | 8.71 (27) | 6.41 (21) | 6.7 (21) |
| field | 128 | 1 | 0.0001 | 16.6 (5) | 18.1 (5) | 3.62 (1) |
| field | 128 | 1 | 1e-10 | 56.4 (11) | 59.7 (11) | 3.62 (1) |
| field | 128 | 100 | 0.0001 | 367 (32) | 376 (32) | 3.62 (1) |
| field | 128 | 100 | 1e-10 | 2.07e+03 (80) | 2.1e+03 (80) | 3.62 (1) |
| field | 128 | 10000 | 0.0001 | 5.17e+03 (128) | 5.21e+03 (128) | 3.62 (1) |
| field | 128 | 10000 | 1e-10 | 5.17e+03 (128) | 5.21e+03 (128) | 3.62 (1) |
| network | 128 | 1 | 0.0001 | 0.52 (4) | 0.39 (3) | 0.402 (3) |
| network | 128 | 1 | 1e-10 | 1.07 (8) | 0.937 (7) | 0.964 (7) |
| network | 128 | 100 | 0.0001 | 1.36 (10) | 1.08 (8) | 1.11 (8) |
| network | 128 | 100 | 1e-10 | 2.75 (19) | 2.12 (15) | 2.18 (15) |
| network | 128 | 10000 | 0.0001 | 1.8 (13) | 1.52 (11) | 1.56 (11) |
| network | 128 | 10000 | 1e-10 | 3.41 (23) | 2.6 (18) | 2.67 (18) |
| field | 256 | 1 | 0.0001 | 16.5 (5) | 18 (5) | 3.61 (1) |
| field | 256 | 1 | 1e-10 | 56.2 (11) | 59.5 (11) | 3.61 (1) |
| field | 256 | 100 | 0.0001 | 387 (33) | 397 (33) | 3.61 (1) |
| field | 256 | 100 | 1e-10 | 2.17e+03 (82) | 2.2e+03 (82) | 3.61 (1) |
| field | 256 | 10000 | 0.0001 | 1.76e+04 (239) | 1.74e+04 (237) | 3.61 (1) |
| field | 256 | 10000 | 1e-10 | 2.02e+04 (256) | 2.03e+04 (256) | 3.61 (1) |
| network | 256 | 1 | 0.0001 | 0.27 (4) | 0.202 (3) | 0.206 (3) |
| network | 256 | 1 | 1e-10 | 0.548 (8) | 0.48 (7) | 0.487 (7) |
| network | 256 | 100 | 0.0001 | 0.619 (9) | 0.48 (7) | 0.487 (7) |
| network | 256 | 100 | 1e-10 | 1.13 (16) | 0.911 (13) | 0.924 (13) |
| network | 256 | 10000 | 0.0001 | 0.835 (12) | 0.621 (9) | 0.631 (9) |
| network | 256 | 10000 | 1e-10 | 1.43 (20) | 1.13 (16) | 1.15 (16) |
| field | 512 | 1 | 0.0001 | 16.5 (5) | 18 (5) | 3.6 (1) |
| field | 512 | 1 | 1e-10 | 56.2 (11) | 59.5 (11) | 3.6 (1) |
| field | 512 | 100 | 0.0001 | 365 (32) | 375 (32) | 3.6 (1) |
| field | 512 | 100 | 1e-10 | 2.12e+03 (81) | 2.14e+03 (81) | 3.6 (1) |
| field | 512 | 10000 | 0.0001 | 2.16e+04 (265) | 2.18e+04 (266) | 3.6 (1) |
| field | 512 | 10000 | 1e-10 | 7.97e+04 (512) | 7.98e+04 (512) | 3.6 (1) |
| network | 512 | 1 | 0.0001 | 0.103 (3) | 0.103 (3) | 0.104 (3) |
| network | 512 | 1 | 1e-10 | 0.242 (7) | 0.208 (6) | 0.209 (6) |
| network | 512 | 100 | 0.0001 | 0.242 (7) | 0.208 (6) | 0.209 (6) |
| network | 512 | 100 | 1e-10 | 0.491 (14) | 0.42 (12) | 0.423 (12) |
| network | 512 | 10000 | 0.0001 | 0.348 (10) | 0.278 (8) | 0.28 (8) |
| network | 512 | 10000 | 1e-10 | 0.6 (17) | 0.492 (14) | 0.496 (14) |
<!-- operations:end -->

**What it shows.**

- For a field, the direct solve always does less work, by a factor above 3.5. The tridiagonal
  preconditioner is the matrix itself, so GMRES needs one iteration and still pays for its own
  bookkeeping. Without it, the gap grows with the size and the stiffness.
- For a dense network of up to 32 states the direct solve does less work in every cell. At 64 the two
  are level at best. At 128 it depends on the step: GMRES does less at a small step and more at the
  stiffest one. At 512 GMRES does less in every cell.

**Decision.** No Krylov solver is added. It would pay only for a densely coupled system of several
hundred states, and MANTRA has no such model: its large systems are fields and reaction networks,
whose zeros the direct route already uses. Two reasons beyond the counts: an iterative solve stops at
a residual, so the derivatives of a jet carry its error, and the number of iterations would have to be
decided on the state's value alone, as every step decision is.

**Not measured.** A Krylov subspace reused across the stages of a step (Rosenbrock-Krylov), and states
held at low rank. The first aims at the same dense case as above. The second needs a field in two or
more dimensions, and the grammar has 1D fields only. Both stay unbuilt for that reason, not because of
a measurement.

Regenerate: `just krylov-stage-solves` (about 20 seconds).
