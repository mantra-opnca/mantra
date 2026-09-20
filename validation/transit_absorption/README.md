# `transit_absorption_linear` fixtures and validation

Issue #62 adds the closed-form `transit_absorption_linear` executor: a linear mammillary PK component
(central compartment plus 0–3 peripheral compartments) receiving drug via transit absorption
(either fixed Erlang integer $N$ or continuous-shape Savic transit).

## Mathematical Formulation

Transit absorption models delayed drug entry as passage through a cascade of $N$ transit compartments
with transition rate constant $k_{\mathrm{tr}}$. The rate of drug arrival into the central compartment
following a dose $D$ administered extravascularly with bioavailability $F$ is governed by the Gamma/Erlang density:

$$R_{\mathrm{in}}(t) = D \cdot F \cdot \frac{k_{\mathrm{tr}}^N}{\Gamma(N)} t^{N-1} e^{-k_{\mathrm{tr}} t}$$

The central compartment disposition for a linear mammillary system decomposes spectrally via Sylvester's
projector formula into $p$ decoupled scalar exponential modes:

$$h_1(t) = \sum_{j=1}^p c_j e^{-\mu_j t}$$

where $-\mu_j$ are the strictly negative eigenvalues of the mammillary rate matrix and $c_j = [P_j]_{0,0}$
are the central Sylvester projector weights. The central compartment amount $A_c(t)$ is the convolution:

$$A_c(t) = \sum_{j=1}^p c_j \cdot (R_{\mathrm{in}} * e^{-\mu_j \cdot})(t) = D \cdot F \sum_{j=1}^p c_j \mathcal{I}(t; \mu_j)$$

where the scalar mode convolution is:

$$\mathcal{I}(t; \mu_j) = \frac{k_{\mathrm{tr}}^N}{\Gamma(N)} \int_0^t \tau^{N-1} e^{-k_{\mathrm{tr}} \tau} e^{-\mu_j (t - \tau)} d\tau = e^{-\mu_j t} \frac{k_{\mathrm{tr}}^N}{\Gamma(N)} \int_0^t \tau^{N-1} e^{-(k_{\mathrm{tr}} - \mu_j) \tau} d\tau$$

## Guaranteed Positive-Term Series and Asymptotic Closure

Let $\delta_j = k_{\mathrm{tr}} - \mu_j$. The convolution evaluates without catastrophic cancellation across all parameter regimes:

1. **Complete Absorption Asymptotic Regime ($\delta_j \Delta t \ge 40.0 + 2.0 N$):**
   When $k_{\mathrm{tr}} > \mu_j$ and elapsed time $\Delta t$ is sufficiently large, transit absorption has
   completely finished. The regularized lower incomplete gamma function $P(N, \delta_j \Delta t) = 1.0$ to machine
   precision ($< 10^{-16}$). In this regime, the convolution reduces to the exact closed-form residue:

   $$\mathcal{I}(\Delta t; \mu_j) = e^{-\mu_j \Delta t} \left( \frac{k_{\mathrm{tr}}}{k_{\mathrm{tr}} - \mu_j} \right)^N$$

   evaluated on log-scale in a single arithmetic step:
   `log_result = n * ln(ktr / (ktr - mu_j)) - mu_j * dt; exp(log_result)`.

2. **Branch 1 ($\delta_j \ge 0$, $\delta_j \Delta t < 40.0 + 2.0 N$):**
   Expanding the lower incomplete gamma integral yields a series of strictly positive terms on combined log-scale:

   $$\mathcal{I}(\Delta t; \mu_j) = \exp\left(N \ln(k_{\mathrm{tr}} \Delta t) - \ln\Gamma(N+1) - k_{\mathrm{tr}} \Delta t\right) \sum_{m=0}^\infty \frac{((k_{\mathrm{tr}} - \mu_j) \Delta t)^m}{(N+1)_m}$$

   where $(N+1)_m$ is the Pochhammer rising factorial. Every term is strictly positive; zero subtraction occurs.

3. **Branch 2 ($\delta_j < 0$, i.e. $\mu_j > k_{\mathrm{tr}}$, flip-flop kinetics):**
   Let $\beta_j = \mu_j - k_{\mathrm{tr}} > 0$. Expanding $e^{\beta_j \tau}$ yields:

   $$\mathcal{I}(\Delta t; \mu_j) = \exp\left(N \ln(k_{\mathrm{tr}} \Delta t) - \ln\Gamma(N+1) - \mu_j \Delta t\right) \sum_{m=0}^\infty \frac{(\beta_j \Delta t)^m}{m! (1 + m/N)}$$

   where every term is again strictly positive.

## Dual Model Schema

MANTRA supports both fixed Erlang transit and continuous Savic transit through a unified compiler and runtime:

- **Fixed Erlang $N$ (`TransitShape::Fixed(f64)`):** declared directly as a numeric literal in the model definition
  (`"absorption": {"model": "transit", "rate": "KTR_i", "n": 3.0}`). Evaluated through the continuous-shape
  machinery with $N$ held constant as a non-differentiated scalar. $N$ does **not** appear as a fixed parameter in
  theta coordinates, does not accept random effects (no IIV/IOV), and does not enter the Fisher Information Matrix.
- **Continuous Savic $N$ (`TransitShape::Parameter(SemanticId)`):** declared as a semantic ID referencing an individual
  parameter expression (`"absorption": {"model": "transit", "rate": "KTR_i", "n": "NN_i"}`). Estimated via MLE with
  full forward-mode AD sensitivities through 4th order.

## Multi-Dose Rule-Based Pruning

To handle clinical datasets with hundreds of repeated dosing records while preventing $O(N_{\mathrm{obs}} \cdot N_{\mathrm{doses}})$
computational explosion:

A dose of age $a$ feeds central through the convolution of its Gamma input with the disposition. Splitting the
input at $a/2$, the part absorbed before $a/2$ has decayed by $e^{-\mu_{\min} a/2}$ (the slowest disposition rate
$\mu_{\min} = \min_j(\mu_j)$; central's residues are at most 1) and the part absorbed after $a/2$ is at most the
fraction still unabsorbed at $a/2$, $Q(N, k_{\mathrm{tr}} a/2)$, bounded by its Chernoff bound
$e^{-(x - N - N\ln(x/N))}$. The cutoff is the age at which both are below $10^{-15}$ of the dose:
$\Delta t_{\mathrm{cutoff}} = \max\big(2 \cdot 34.54 / \mu_{\min},\; 2 x_c / k_{\mathrm{tr}}\big)$ with $x_c$ the smallest
$x > N$ whose exponent reaches 34.54. It therefore also covers a transit rate far below the elimination rate
("flip-flop", issue #196: the earlier $32.23 / \mu_{\min}$ rule left about 2% of the dose in central at the cutoff for
$k_{\mathrm{tr}} = 0.1\,\mu_{\min}$, a 7%-24% prediction error). There is **no cap on the number of doses**: the earlier
$K_{\max} = 50$ cap silently dropped mass that was still active. Pinned by
`transit_absorption::tests::pruned_doses_contribute_less_than_the_tolerance_including_flip_flop` and
`state_dependent_dosing_absorption::both_transit_paths_are_exact_where_ktr_is_far_below_the_elimination_rate`.

## Trajectory Visualizations

![Transit Absorption Dynamics: Continuous Savic vs. Fixed Erlang Trajectories](assets/transit-absorption-trajectories.png)

- **Single-Dose Dynamics (Left Panel):** As $N$ varies continuously from $0.5$ through $5.0$, the absorption
  phase smoothly shifts its onset lag and $T_{\max}$ without discrete jumps. Fractional values of $N$ (Savic continuous
  absorption) smoothly interpolate between the discrete integer Erlang cascade profiles ($N=1, 2, 3, 5$) while
  rigorously preserving total absorbed bioavailable mass (identical AUC).
- **Multi-Dose 60-Dose Kinetics (Right Panel):** 60 repeated doses administered every 12 hours over 744 hours
  demonstrate rapid convergence to steady state for both single-compartment fixed Erlang ($N=3.0$) and two-compartment
  continuous Savic ($N=2.5$) systems. Independent oracle quadrature and matrix exponential solutions (white dots and
  squares) overlay the production closed-form trajectories with $< 10^{-11}$ agreement.

## Independent Oracles and Validation Results

`mantra-reference::transit_absorption` provides two algorithmically independent clean-room oracles sharing zero
code with the production engine:

1. **Matrix Exponential Oracle (for integer $N$):** Constructs the full $(N + 1 + p)$-compartment coupled ODE matrix
   and integrates via deterministic scaling and squaring matrix exponential.
2. **Adaptive Simpson Quadrature Oracle (for continuous $N$):** Evaluates the continuous convolution integral directly
   via recursive adaptive Simpson quadrature over the effective support of the transit kernel.

### Validation Reports

Run via `cargo run --release -p mantra-engine --example transit_absorption_independent_oracle_validation`
(wired into `just validation`):

| Fixture | Structure | Doses / Span | Oracles | Max Abs Error | Max Rel Error |
|---|---|---|---|---:|---:|
| `one_compartment_transit_fixed_n` | 1-comp, fixed $N=3.0$ | 60 doses / 744 h | Matrix Expm + Adaptive Simpson | $6.30 \times 10^{-12}$ | $1.84 \times 10^{-12}$ |
| `two_compartment_transit_savic` | 2-comp, Savic $N=2.5$ | 60 doses / 744 h | Adaptive Simpson | $8.21 \times 10^{-12}$ | $1.42 \times 10^{-12}$ |

Both fixtures agree with their oracles to about $10^{-11}$ at every observation, including late steady state (before issue #196 the Savic fixture's error was $3.3 \times 10^{-8}$ there, from the 50-dose cap).
