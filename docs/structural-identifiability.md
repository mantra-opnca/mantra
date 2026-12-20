# Structural identifiability (issue #329, slice 5)

`mantra structural-identifiability MODEL --request REQUEST [--held-request HELD] [--output F]`
asks the noise-free question about a `generic_ode` model: under a declared input, do the observed
outputs, as functions of time, determine the unknown parameters (and any initial states declared
unknown) near a generic point? This is not what a dataset determines; for that question, see
`mantra identifiability` ([`identifiability.md`](identifiability.md)), which classifies a named
information operator at a design.

| artifact | schema |
|---|---|
| request | `mantra.structural-identifiability-request/v1alpha1` |
| report | `mantra.structural-identifiability-report/v1alpha1` |

The library entry point is `mantra_identifiability::assess_structural`
(`crates/mantra-identifiability/src/structural.rs`).

## The test

The outputs of an analytic ODE are analytic in time, so they are determined by their Taylor
coefficients at the start. The unknowns are locally identifiable exactly where the Jacobian of
those coefficients with respect to the unknowns has full column rank at a generic point. An
unknown whose column can be removed without lowering the rank is not locally identifiable.

As Sedoglavic (2002) does, MANTRA computes the coefficients by truncated power-series arithmetic
over the prime field $\mathbb{F}_p$, $p = 2^{61} - 1$, at points drawn uniformly at random. Each
coefficient carries its exact derivative in every unknown as a dual number:

$$
x_{k+1} = \frac{f_k(x_0, \dots, x_k)}{k + 1}, \qquad y_k = h(x)_k ,
$$

where $f_k$ is the order-$k$ coefficient of the right-hand side evaluated on the series known
through order $k$. The rows of the matrix are $\partial y_k / \partial (\theta, x_0^{\text{unknown}})$
for $k = 0, \dots, N - 1$ and every observed output. No step that touches a quantity depending
on an unknown uses floating point, so the rank at a point is exact.

- **Unknowns.** By default these are the estimated structural parameters that the dynamics, the
  initial state or an observed output reads. A request may list them (`parameters`) and may add
  states whose initial values are unknown (`unknown_initial_states`). Every other parameter is
  known at the package's value, as is a parameter a held request holds. Random effects are held
  at zero, so the question is asked of the typical individual.
- **Input.** `bolus` gives a known, generic amount into the dose compartment at the start,
  `infusion` a known, generic constant rate, and `none` leaves the declared initial state alone.
- **Covariates** the model reads are known constants. Their values must be declared and are
  never defaulted.
- **Orders.** By default $N = 2(n + m) + 1$ for $n$ states and $m$ unknowns. A request may declare
  another value, up to 400. The report gives the rank after each order (`rank_profile`).
- **Points.** The rank is taken at `points` independent points, keyed by `seed`, and the largest
  is kept, as is each unknown's largest rank without its column. Zero is never drawn. A point at
  which a denominator vanishes at the start is redrawn and counted (`redrawn_points`).

## What can be evaluated

Only rational dynamics have a value over $\mathbb{F}_p$. A node that depends on an unknown or on
the state must be a sum, product, quotient, negation, or a power with a known integer exponent.
Any other such node is refused by name (`exp`, `log`, `pow` with a non-integer or unknown
exponent, `select`, and so on). A node that depends on neither is a known constant. It is
evaluated by the model's own evaluator and embedded exactly, since every finite `f64` is a
dyadic rational. So `CL = TVCL (WT/70)^0.75 exp(ETA_CL)` is rational in `TVCL`: the covariate
power and the random effect at zero are known.

Also refused by name:

- a kernel other than `generic_ode` (the dynamics are read as the component's derivatives);
- transit dosing with an input;
- reads of time and clocks;
- model-triggered events;
- a population mixture;
- time-varying covariates;
- a time-to-event endpoint.

## Claims

| Report field | What it means |
|---|---|
| `all_locally_identifiable: true` | Full column rank at a point. This is certain: a nonzero minor modulo $p$ at a point cannot come from a polynomial that is zero over the rationals. `error_probability_bound` is 0. |
| `locally_identifiable` (one unknown) | Removing its column lowers the rank. |
| `not_locally_identifiable` (one unknown) | Removing its column keeps the rank over the first `orders` coefficients. |
| `error_probability_bound` | A bound on the probability that any finding is an accident of the points (section "The error bound"). |
| `generic_initial_state` | Every state's initial value is an unknown. Only then are $n + m$ orders known to suffice. Otherwise more orders could still raise the rank, and a note says so. |

Every claim is about **local** identifiability. A locally identifiable parameter can still have
several isolated values that give the same outputs: the oral one-compartment model's flip-flop
(`KA` against `CL/V`) is one example. Global uniqueness is not tested.

## The error bound

A rank found below the generic rank means that every maximal minor vanished at the drawn points.
By the Schwartz–Zippel lemma, a nonzero polynomial of degree $D$ vanishes at a uniform point of
$\mathbb{F}_p^m$ with probability at most $D/p$. The report's `degree_bound` bounds the degree of
a maximal minor's numerator. Let:

- $Q$ be the product of the dynamics' denominators, of degree $q$;
- $e$ be the largest degree of a derivative times $Q$;
- $h$ and $q_h$ be an output's numerator and denominator degrees;
- $d_0$ be the initial state's largest degree.

The order-$k$ coefficient's numerator then has degree at most $h + k(e + q_h + q)$. A Jacobian
entry's numerator adds at most $q_h + q$, a minor over the $r$ rows of the largest orders sums
them, and the substitution of the initial state multiplies the result by $d_0$. With $R$ points,
each finding is wrong with probability at most $(D/p)^R$. The report bounds all $m + 1$ rank
computations together by $(m + 1)(D/p)^R$.

The bound assumes the minor does not vanish identically modulo the fixed prime. Sedoglavic draws
the prime as well; MANTRA does not.

## Evidence

`crates/mantra-identifiability/tests/structural.rs` holds the test to models whose answers are
known in closed form:

- the one-compartment oral model is identifiable;
- with a bioavailability, only `KA`, `CL/V` and `F/V` are determined, so `CL`, `V` and `F` are
  not, and declaring `V` known makes the rest identifiable;
- the two-compartment bolus model in micro-constants is identifiable;
- Bellman and Åström's (1970) model with elimination from both compartments leaves no rate
  identifiable (rank 3 of 4) under a bolus or an infusion;
- Michaelis–Menten elimination after a known bolus is identifiable;
- an unknown initial state is identified beside its rate;
- the covariate and random-effect folding works, and an exponential of the state is refused by
  name.

`validation/structural_identifiability/` compares the command with an independent SymPy oracle,
which takes symbolic Lie derivatives and their Jacobian's rank over the rationals at a random
rational point.
