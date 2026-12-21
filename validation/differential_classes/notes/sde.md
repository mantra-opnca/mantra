# Spike E4 (issue #22): Ito stochastic differential equations

Research spike, `gen:X`. No production code changed. Every number below is in
`validation/differential_classes/reports/sde.json`, written by
`cargo run --release -p mantra-engine --example differential_sde_spike` (about 5 s).

**Question.** Take `dX = f(X, p) dt + G(p) dW`, observed as `y = H X + e`.

1. Can MANTRA simulate it reproducibly?
2. Can MANTRA score the linear, constant-coefficient case exactly, with exact derivatives and
   Fisher information?

**Verdict: go, for a narrowed slice with three amendments.** The amendments are the Van Loan
sub-step, the subject-level law and a named confounding report.

- **Simulation.** It is reproducible to the bit: across thread counts, when an observation is
  inserted, and across solver levels on one Brownian path.
- **Exact scoring.** The linear class is scored exactly. The Kalman law agrees with an independent
  joint-Gaussian oracle to `7.3e-13` relative in value, `1.1e-12` in the gradient and `5.9e-13`
  in the Hessian (scaled differences, worst design). Third order agrees with
  differences of the Hessian.
- **Amendments the plan did not state:**
  - A single Van Loan block exponential is not usable over long gaps.
  - On the planned class, Euler-Maruyama has strong order 1, not 1/2.
  - The process noise and the measurement noise are confounded under sparse sampling. Per subject
    their correlation reaches -0.97 at a gap of `2/theta`.

## What was built

| File | Role |
| --- | --- |
| `crates/mantra-engine/examples/differential_sde_spike.rs` | the keyed Wiener tree, Euler-Maruyama, the naive comparator, the Kalman law generic over `DualNumber`, the Van Loan prototypes, every study |
| `crates/mantra-reference/src/sde.rs` | the independent oracle: the records' joint Gaussian, built from the mean and covariance functions; log-likelihood, score, observed information and exact Fisher information; one unit test |
| `validation/differential_classes/reports/sde.json` | every number |

The oracle and the filter share no algorithm.

| | Kalman prototype | Oracle |
| --- | --- | --- |
| Structure | recursive over the records | builds each record's moments from `t = 0`; cross-covariances are `Phi(t - s) P(s)` |
| Matrix exponential | Pade 6/6 (`expm_generic`) | Taylor series with scaling and squaring (`jet::expm_jet`) |
| Process covariance | Van Loan block exponential | vectorized Lyapunov flow, `(I (x) A + A (x) I)` augmented |
| Derivatives | `mantra_model` dual carriers | its own `Jet3` |

## 1. Simulation

### The scheme and the streams

Each named driver's Wiener path is a **virtual Brownian tree** on a fixed base grid of width `h`:

- **Cell streams.** Cell `k` is one `KeyedRng`, keyed `(seed, replicate, subject, driver, cell)`.
  Its draw 0 is the cell's increment. Draw `2^(l-1) + i` is the Brownian-bridge midpoint of
  interval `i` at level `l - 1`.
- **Deep nodes.** Below a prefix depth of 12, each node has its own keyed stream.
- **Off-node times.** A time between the deepest nodes (depth 40, width `h 2^-40`) gets one bridge
  draw from a stream keyed by its bits.

So `W(t)` depends only on `t`.

Euler-Maruyama steps on the base grid refined to a declared level. An observation is a branch step
from the last solver point at or before it, and never feeds back into the path.

### Strong and weak order

Setup:

- **OU process:** `theta = 2`, `mu = 0.5`, `sigma = 0.6`, `X0 = 1.5`, `T = 1`.
- **Geometric Brownian motion (GBM):** `lambda = 2`, `mu = 1`.
- **Grid:** base grid `h = 0.25`, levels 0 to 8, 2000 replicates.
- **Strong references:** the OU reference is Euler-Maruyama at level 12 on the same tree. The GBM
  reference is its exact pathwise solution at the same `W(T)`.
- **Weak moments:** the OU weak errors are exact, from Euler-Maruyama's own law (a moment
  recursion) against the exact OU transition. 20,000 Monte Carlo replicates confirm the simulator
  draws that law.

| level | h | OU strong error | GBM strong error | OU weak error, `E[X]` | OU weak error, `E[X^2]` | GBM weak error, `E[X]` |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.25 | 0.0868 | 2.64 | 0.0728 | 0.0561 | 2.33 |
| 2 | 0.0625 | 0.0196 | 1.16 | 0.0173 | 0.0153 | 0.806 |
| 4 | 0.0156 | 0.00483 | 0.555 | 0.00425 | 0.00388 | 0.223 |
| 6 | 0.00391 | 0.00119 | 0.267 | 0.00106 | 0.00097 | 0.0572 |
| 8 | 0.000977 | 0.000289 | 0.134 | 0.000264 | 0.000243 | 0.0144 |
| **fitted slope, levels 2 to 8** | | **1.012** | **0.524** | **1.004** | **0.997** | **0.971** |

Monte Carlo against the scheme's own law: the z-scores of `E[X^2]` lie between -0.44 and -0.39 at
every level from 0 to 5. The scores are correlated, because every level uses the same paths. Against
the exact law, z runs from -19.2 at level 0 to -1.09 at level 5: the bias is visible where it
exceeds the Monte Carlo error.

**Finding.** Strong order 1/2 appears only with state-dependent diffusion (GBM). The planned class
has constant diffusion. With additive noise, Euler-Maruyama coincides with Milstein and has strong
order 1, which the OU measurement shows. Weak order is 1 in both cases.

### Bridge invariance

Setup:

- **Model:** the `two_compartment_iv_bolus` fixture's drift with two named drivers (central
  `sigma = 2`, peripheral `sigma = 1`).
- **Grid:** base grid `h = 0.25`, solver level 2, 16 h, 200 replicates.
- **Inserted records:** observations at 3.1234 and 1.70001, the latter in the same solver cell as
  the existing 1.7, and at 0.515625, an exact solver node.

| | compared | differing |
| --- | --- | --- |
| tree: solver-grid states | 51,400 | **0** |
| tree: original observation states | 1,800 | **0** |
| tree: level-grid value against point query, every node | 104,000 | **0** |
| naive (one stream per driver, observations as step boundaries): grid states | 51,400 | 49,600 |
| naive: observation states | 1,800 | 1,400 |

The tree's joint law at off-node times passes a Monte Carlo check (20,000 replicates):

- `E[W(t)^2] = t` at 0.3, 1.7, 1.70001, 3.1234, 5.55 and 1.75, with `|z| <= 1.12`.
- The increment between 1.7 and 1.70001 has mean square `1.0088e-5` against `1e-5` (z = 0.88).

### Zero diffusion and the adaptive ODE

With `G = 0`, Euler-Maruyama equals deterministic Euler on the same grid, bit for bit, at every
level from 0 to 6: 0 grid states and 0 observation states differ. The test model is the
`two_compartment_iv_bolus` fixture, Central amount, at `eta = 0`.

| h | Euler-Maruyama, `G = 0`: max relative distance to exact | to `simulate_subject`, integrator |
| --- | --- | --- |
| 0.25 | 0.0715 | 0.0715 |
| 0.0625 | 0.0171 | 0.0171 |
| 0.0156 | 0.00424 | 0.00424 |
| 0.00391 | 0.00106 | 0.00106 |

The slope is 1.012. `simulate_subject` with the integrator backend is `1.27e-7` from the exact
solution. The auto backend (matrix exponential) is `4.2e-15` from it.

**The zero-diffusion simulator is Euler, a first-order scheme.** At `h = 1/256` it is still `1e-3`
from MANTRA's ODE solution. An SDE simulation must not be presented as the ODE trajectory when
`G = 0`.

### Thread invariance

The strong-order study's 2000 replicates were run through `mantra_exec::map_outer(Axis::Replicate)`
at 1, 2 and 8 threads. **0 replicates differ** in any bit. Times were about 1.0 s, 0.5 s and 0.15 s; they vary from run to run and are not evidence.

## 2. The exact likelihood

### Construction

`kalman_nll<T: DualNumber>` builds the transition and the process covariance as follows:

- `exp(A dt)` and the affine offset `integral exp(A s) b ds` come from one call of
  `mantra_engine::matrix_exponential::expm_generic` on `[[A, b], [0, 0]]`.
- The process covariance `Qd` comes from Van Loan's block `[[-A, Q], [0, A']]`.

`expm_generic` is generic over `DualNumber`: `ForwardValue`, `SecondOrderDual` and `HigherOrderDual`
all run through it unchanged. Its only non-generic argument is the step `dt` (an `f64`), which is
fine because times are data.

Each record then adds `1/2 (ln 2 pi + ln S + v^2 / S)`, where:

- the innovation is `v = y - h' m`;
- its variance is `S = h' P h + r`;
- `r = sigma_add^2` comes from `additive_normal`.

The update is `m += K v`, `P -= K S K'`.

### A single Van Loan exponential is not usable over long gaps

Van Loan's block holds `exp(-A dt)`, which grows as `exp(|lambda_max| dt)`. The table measures the
single block exponential and the sub-step form. The model is oral one-compartment with
`k = 0.15` and process noise `Q = diag(4, 4)` on both states. The reference is the oracle's
covariance function.

| ka | dt | `ka dt` | single block: central variance relative error | sub-step plus doublings: relative error (doublings) |
| --- | --- | --- | --- | --- |
| 1.5 | 24 | 36 | **2.7e-3** | 7.8e-15 (7) |
| 10 | 12 | 120 | **3.2e33** (variance `-8.3e34`) | 3.2e-14 (8) |
| 10 | 48 | 480 | **2.1e187** | 3.5e-14 (10) |
| 10 | 72 | 720 | **not finite** | 4.4e-14 (11) |
| 10 | 96 | 960 | **not finite** | 3.5e-14 (11) |

With noise on the central compartment only, the fast mode is never driven. There the single block
holds to `3e-13` up to `ka dt = 960`, which is why the defect hides in a central-only test.

**The remedy** is Van Loan on a sub-step `tau = dt / 2^s` with `|A|_inf tau <= 1/2`, then `s`
doublings: `Qd(2 tau) = Phi Qd Phi' + Qd`, `Phi(2 tau) = Phi^2`. It holds `5e-14` everywhere
measured. It is generic over `DualNumber` and costs `s` extra `n x n` products per gap. The Kalman
prototype uses it.

### Agreement and derivatives

Records were drawn from the exact law. Differences are scaled as `|a - b| / (1 + |b|)`. "FD" means
central differences, step `1e-5`. The last three columns are wall times.

| design | records | value rel. diff. vs oracle | gradient vs oracle score | gradient vs FD | Hessian vs oracle observed information | Hessian vs FD of gradient | third derivatives vs FD of Hessian (20 entries) | gradient pass | Hessian pass | third-order pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OU, gap 0.25 | 24 | 4.8e-16 | 1.6e-14 | 1.2e-10 | 1.9e-14 | 1.9e-10 | 5.8e-10 | 0.46 ms | 0.46 ms | 2.7 ms |
| OU, gap 2 | 24 | 1.3e-15 | 1.5e-14 | 4.2e-10 | 5.1e-15 | 7.4e-11 | 2.4e-10 | 0.20 ms | 0.38 ms | 2.2 ms |
| PK, rich, 11 records | 11 | 7.3e-13 | 1.1e-12 | 4.6e-9 | 5.9e-13 | 2.0e-9 | 2.3e-9 | 0.25 ms | 0.62 ms | 4.2 ms |
| PK, sparse to 48 h | 4 | 1.4e-13 | 1.2e-13 | 1.1e-9 | 1.7e-13 | 1.3e-9 | 2.6e-10 | 0.12 ms | 0.27 ms | 1.7 ms |

The third-order pass (`HigherOrderDual`) reproduces the first- and second-order passes' gradient
and Hessian to `1.6e-15`.

### Fisher information

Over 4000 record sets drawn from the exact law, the Monte Carlo mean of the production Hessian
matches the oracle's exact Fisher information:

| design | max \|z\| over data-dependent entries | max \|mean - exact\| / sqrt(I_ii I_jj) |
| --- | --- | --- |
| OU, gap 0.25 | 1.06 | 0.0083 |
| PK, rich | 2.16 | 0.017 |

The OU `mu`-`mu` entry does not depend on the records, so it is compared directly. It matches to
`2.3e-14` relative.

## 3. Identifiability: process against measurement noise

Every quantity in this section is the exact Fisher information of the records' joint Gaussian, for
one subject with no random effects:

$$I = J' S^{-1} J + \tfrac{1}{2} \mathrm{tr}(S^{-1} \partial S\, S^{-1} \partial S)$$

It is taken in the chart coordinates named below and comes from the oracle.

**OU.** Coordinates are `(ln theta, mu, ln sigma_w, ln sigma_e)`. The truth is `theta = 1`,
`mu = 1`, `sigma_w = 0.5`, `sigma_e = 0.3`, `X0 = 3`. The design is 24 records at `gap * (1..24)`.

| gap x theta | eigenvalues | condition number | corr(ln sigma_w, ln sigma_e), all estimated | same, theta and mu known | SE ln sigma_w | SE ln sigma_e | smallest eigenvector |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.02 | 39.7, 5.88, 2.53, 0.0188 | 2.1e3 | -0.32 | -0.27 | 0.78 | 0.17 | (0.52, 0.85, 0.06, 0.00) |
| 0.1 | 31.4, 15.0, 4.94, 1.19 | 26 | -0.46 | -0.44 | 0.50 | 0.21 | (0.71, 0.64, 0.29, -0.05) |
| 0.2 | 27.4, 20.9, 6.77, 2.61 | 10.5 | -0.57 | -0.55 | 0.46 | 0.25 | (0.70, 0.34, 0.59, -0.19) |
| 0.5 | 40.2, 25.3, 7.81, 2.10 | 19 | -0.76 | -0.73 | 0.52 | 0.40 | (0.51, 0.08, 0.72, -0.46) |
| 1 | 66.1, 27.1, 5.33, 0.828 | 80 | -0.90 | -0.89 | 0.77 | 0.75 | (0.35, 0.03, 0.68, -0.64) |
| 2 | 94.1, 28.5, 1.91, 0.119 | 791 | -0.97 | -0.98 | 1.86 | 2.18 | (-0.19, -0.01, -0.64, 0.75) |
| 4 | 109, 28.7, 0.126, 0.00233 | 4.7e4 | -0.994 | -1.000 | 12.7 | 16.3 | (-0.09, 0.00, -0.61, 0.79) |
| 8 | 112, 28.7, 1.6e-4, 8.1e-7 | 1.4e8 | -0.998 | -1.000 | 666 | 890 | (-0.05, 0.00, -0.60, 0.80) |

What the table shows:

- **Dense sampling separates the two noises.** Short-lag increments carry `sigma_w`; white noise
  carries `sigma_e`. The weak direction at gap 0.02 is the mean dynamics, because 24 records over
  0.48 time units barely see the decay.
- **Sparse sampling confounds them.** Records become nearly independent with variance
  `sigma_w^2 / (2 theta) + sigma_e^2`. Only that sum is informed. The null direction is
  `(-0.6, 0.8)` in `(ln sigma_w, ln sigma_e)`, which is the sum's level set at this truth. `theta`
  is lost with it: its SE is 88 per subject at gap 8.
- **The crossover sits near one correlation time.** The correlation is -0.896 at `gap = 1/theta`
  and passes -0.9 between `1/theta` and `2/theta` (-0.97).

**Oral one-compartment with process noise on central.** Coordinates are
`(ln ka, ln k, ln sigma_w, ln sigma_e)`. The truth is `ka = 1.5`, `k = 0.15`, `sigma_w = 2`,
`sigma_e = 0.2`, dose 100, `V = 10`.

| design | records | eigenvalues | condition number | corr(ln sigma_w, ln sigma_e) | SE ln sigma_w | SE ln sigma_e |
| --- | --- | --- | --- | --- | --- | --- |
| every 0.25 h to 24 h | 96 | 434, 162, 128, 19.7 | 22 | -0.40 | 0.22 | 0.098 |
| rich, 11 samples | 11 | 357, 144, 11.0, 3.01 | 118 | -0.57 | 0.47 | 0.46 |
| sparse: 1, 4, 12, 24 h | 4 | 133, 105, 4.41, 0.338 | 392 | -0.80 | 0.87 | 1.56 |
| sparse: 2, 12, 24, 48 h | 4 | 79.9, 6.30, 4.74, 0.083 | 963 | -0.93 | 1.30 | 3.25 |

The kinetic block stays informed: the SE of `ln ka` and `ln k` is at most 0.40 in every design. The
weak direction is the noise split. Typical sparse PK designs (2 to 4 samples per subject) cannot
apportion variability between the process and the assay from one subject. In a population,
information adds across subjects, but the per-subject correlation does not improve.

## Derivative orders

- The Kalman law is exact at the first, second and third order through `ForwardValue`,
  `SecondOrderDual` and `HigherOrderDual`. Every operation it uses (`expm_generic`, products,
  `divide`, `log`) is a `DualNumber` operation, so the fourth order is available at the type level.
  It was not measured.
- `LaplaceContinuous` over random effects that enter `A`, `b`, `G` or `r` needs the second order
  in `eta` for the mode search and the Hessian. It needs the third for the Laplace term's
  derivative in `theta`. Both exist.
- Cost per subject at 4 coordinates is under 1 ms through the second order and 2 to 4 ms at the
  third, for 4 to 24 records.

## The observation law and the information target

**The law.** For one subject, given its random effects, the records of the SDE endpoints are one
multivariate normal. The covariance is `H Cov(X(t_i), X(t_j)) H' + r delta_ij`, and the records are
not conditionally independent. Measurement noise from `additive_normal` enters only through
`r = sigma_add^2` added to the innovation variance `S`. The process noise enters through `P`.

`G = 0` gives `P = 0` and `S = r`. The law is then exactly today's independent `additive_normal`
records at the exact solution. Measured on the rich PK design, the two negative log-likelihoods
agree to `2.3e-14` relative (`likelihood.zero_diffusion_reduces_to_additive_normal`).

**Precedent.** The law is a subject-level law, like `HiddenMarkovLikelihood`, which is "scored at
subject level by the forward algorithm". It is not a per-record family. Each innovation term is
`-ln p(y_k | y_1..y_{k-1})`. That is a sequential factorization, not conditional independence. A
record-level reader must refuse the law by name or be taught it:

- residuals;
- `ExpectedInformationSupport` per-record weights;
- objective decomposition (#225: a likelihood that does not factorize by record is attributed
  whole);
- the zero-variance audit.

**Information target.** The exact Fisher information of the subject's records is
`J' S^-1 J + 1/2 tr(S^-1 dS_i S^-1 dS_j)`, where `S` is the joint covariance and `J` the mean's
Jacobian. The oracle computes it exactly. The production side was shown exact only for the observed
information, which equals the oracle's to `1e-12`. Its Monte Carlo mean agrees with the exact
Fisher information, but that is not an exact expected-information operator. Two exact routes
exist:

- form `S` and `dS` from the covariance function, which is `O(records^2)` per subject and cheap for
  PK designs;
- the Cavanaugh-Shumway sensitivity-filter recursion.

The spike prototyped neither on the production side.

## Typed refusals for exact scoring

Each case is refused by name. Simulation by Euler-Maruyama may still be allowed where noted.

| refused case | why exact scoring fails | simulation |
| --- | --- | --- |
| drift not proved affine in the state | `affine_state.rs`'s `NotAffineReason` applies as it stands; the transition is no longer Gaussian | still possible |
| state-dependent diffusion | multiplicative noise; Ito and Stratonovich differ; the law is not Gaussian | possible, at strong order 1/2 (GBM: 0.524) |
| time-dependent diffusion, or a diffusion read from a `smooth` covariate | `Q` is not constant between breakpoints; affine with piecewise-constant coefficients is fine | |
| `stratonovich` interpretation | equal to Ito when `G` is constant; the correction `1/2 sum G dG` is zero. Accepting it there or refusing it outright is an owner decision | |
| jumps (Poisson, Levy) | not a diffusion | refused for simulation too in this slice |
| an endpoint not linear in the state, or a residual model other than `additive_normal` | proportional, combined, log-transformed, censored (BLQ), discrete or TTE endpoints make the law non-Gaussian; EKF or particle filters are deferred | |
| model-triggered events or state-dependent dosing on an SDE state | the event time depends on the path | |
| several endpoints with correlated residuals | sequential scalar updates need diagonal `R`; a full `R` is a later extension | |

## Reproducibility contract

1. **Keys.** Every Wiener value is a function of
   `(seed, replicate, subject, driver id, base cell)` and of its position in the tree. The node
   streams and the off-node time stream derive from the cell's key.
2. **Recorded policy.** The base grid `h`, the solver level, the prefix depth and the tree depth are
   runtime policy, and each is recorded in the simulation report. Changing the solver level keeps
   the same Brownian path: the strong-order table runs every level on one tree.
3. **Observation-only records** never change any other point: 0 of 51,400 grid states and 0 of
   1,800 observation states differed. The naive stream changed 96% of grid states and 78% of
   observation states.
4. **Thread count** never changes a bit (0 of 2000 replicates at 1, 2 and 8 threads).
5. **Changing the base grid `h`** draws a different path, by declaration. Extending the horizon
   leaves earlier cells unchanged.
6. **A dose at an off-grid time** must become a solver break. The Wiener values there come from the
   tree, so the path is unchanged; the state after the dose differs, as it must.
7. **Cost.** One SHA-256 per cell and driver. Below the prefix depth, one SHA-256 per node. An
   off-grid observation costs about 28 of them.

## pharmsol (read-only)

The clone is `https://github.com/LAPKB/pharmsol` at commit
`1b57114b4578a23e97399dff008ec650188c313a` (v0.31.0), license **GPL-3.0**. Files read:

- `src/simulator/equation/sde/mod.rs`
- `src/simulator/equation/sde/em.rs`
- `src/simulator/equation/sde/native.rs`
- `src/simulator/equation/sde/tests.rs`

No dependency was added and no code was copied. Building the clone to measure it was refused by
the spike's permission policy, so **the points below are from reading the source, not
measured.**

- **Scheme** (`em.rs`): adaptive Euler-Maruyama with step doubling, one full step against two half
  steps.
  - Constants: `RTOL = ATOL = 1e-2`, `MAX_STEP = 0.1`, `MIN_STEP = 1e-6`, safety 0.9, step factor
    `(1/err)^0.5`.
  - Each call of `step` draws fresh `StandardNormal` values for every state. The full step and the
    two half steps therefore use independent Brownian increments, not one increment and its bridge
    refinement.
  - Accepting or rejecting a step depends on those draws. A rejected step's draws are discarded,
    and a step at `MIN_STEP` is accepted whatever its error.
  - The accepted increments are thus conditioned on an acceptance test. By reading alone, the
    sampled law is not Euler-Maruyama's law on any fixed grid. The source has no convergence test
    against an exact law (the tests are metadata, determinism and filter cases).
- **Diffusion:** one `sigma` per state, and "each state receives independent noise". There are no
  shared or correlated drivers. The handwritten `NativeSde` diffusion closure reads only the
  parameters.
- **Likelihood** (`mod.rs`): a bootstrap particle filter.
  - At each observation, particles are weighted by the assay error model and the log of the mean
    weight is added, followed by systematic resampling.
  - No derivatives are provided anywhere in the SDE module.
  - `Predictions::log_likelihood` on the prediction matrix scores the particle **mean** as if it
    were deterministic; the source says so in its doc comment.
- **Streams:**
  - Each schedule step gets a seed from a counter: `mix(mix(seed, subject hash), step)`, where `mix`
    is a SplitMix64 finalizer. Each particle gets `mix(step seed, particle index)` with `StdRng`.
  - Results are independent of rayon's scheduling.
  - Because streams are indexed by step count, inserting an observation shifts every later
    interval's stream.
  - The adaptive step sequence depends on the parameters through the drift and diffusion values. At
    a fixed seed the map from noise to path, and hence the particle-filter value, is not smooth in
    the parameters. Resampling adds further discontinuities.
  - `StdRng` is not guaranteed stable across `rand` versions.
- **Cache:** likelihoods are cached by a hash of subject, seed, particle count, parameters and
  error models.

What this means for MANTRA: pharmsol estimates an SDE likelihood by particles for derivative-free
nonparametric fitting. It has no exact linear case, no derivatives and no observation-insertion
invariance. Nothing in it argues against the planned slice, and its license rules out reuse in any
case.

## The proposed production slice

| element of the plan | what the measurements say |
| --- | --- |
| `generic_ode.process_noise`: named Wiener drivers, a diffusion matrix of expressions, state units | **Supported.** Two named drivers ran on independent keyed trees. Each diffusion entry's unit is the state unit over the square root of the time unit, which the unit system (#240) must be able to write. For exact scoring the entries must be proved free of state and time, by the same proof `affine_state.rs` gives the drift's coefficients. |
| `mantra simulate` by Euler-Maruyama on keyed streams, grid declared in runtime policy and recorded | **Supported, with the virtual Brownian tree as the stream design.** Bitwise invariant under observation insertion, thread count and solver level. **Amend the claims:** strong order 1 on this class (additive noise), not 1/2. **Name the scheme.** At `G = 0` it is first-order Euler, `1e-3` off the ODE at `h = 1/256`, so it must not stand in for the ODE solution. |
| an exact Kalman innovation law under its own `LikelihoodFamily` name, for plans proved affine with constant diffusion and endpoints linear in states with `additive_normal`; everything else refused by name | **Supported, with two amendments.** (a) The process covariance must not be one Van Loan block exponential over the gap: use the sub-step with doublings, measured at `5e-14` where the single block gives `2.7e-3` to non-finite. (b) The family is a **subject-level** law like `HiddenMarkovLikelihood`, not a per-record one: every record-level reader must be taught it or refuse it by name, and its expected information needs an exact operator, either the joint-covariance form or a sensitivity filter. The spike holds the observed information exact and the expected information only in Monte Carlo. |
| EKF and particle likelihoods deferred | **Supported.** Nothing measured needs them for the linear class. The particle route (pharmsol's) gives neither derivatives nor smoothness in the parameters. |
| (not in the plan) identifiability | **Add.** At sparse sampling the process and measurement noise are confounded (corr -0.93 at the sparse PK design, -0.97 at `gap = 2/theta`). A fit should report the pair by name through the identifiability classifier, not leave it to the standard errors. |

## Decisions for the owner

1. **Stratonovich with constant `G`.** It is identical to Ito there. Accept it with a note, or
   refuse it until state-dependent diffusion exists?
2. **Simulating an affine plan exactly.** Use exact transition sampling (no discretization error),
   or Euler-Maruyama only? Exact sampling needs the integral `int exp(A (t - s)) G dW`, which the
   tree's node values do not determine. The bridge-invariance guarantee would then need its own
   construction.
3. **The decomposition and residuals of a subject-level Gaussian law.** Report innovations
   (`-ln p(y_k | y_1..y_{k-1})`) as named record terms, or attribute the law whole as #225 does for
   a law that does not factorize by record?
4. **The expected-information operator for the law.** Form the joint covariance and its derivatives
   (`O(records^2)` per subject), or implement the sensitivity filter?
5. **The process-against-measurement confounding.** Report it as a named identifiability finding on
   every SDE fit?
