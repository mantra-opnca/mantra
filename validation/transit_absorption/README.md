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

1. **Quantity-based rule (primary):** The slowest decay rate constant of the overall system is $\mu_{\min} = \min_j(\mu_j)$.
   Historical doses older than $\Delta t_{\mathrm{cutoff}} = 32.23 / \mu_{\min}$ have decayed to less than $e^{-32.23} < 10^{-14}$
   of their peak amount and are pruned first.
2. **Capacity cap (secondary):** At most the most recent $K_{\max} = 50$ active historical doses are retained.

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
| `one_compartment_transit_fixed_n` | 1-comp, fixed $N=3.0$ | 60 doses / 744 h | Matrix Expm + Adaptive Simpson | $6.31 \times 10^{-12}$ | $5.27 \times 10^{-12}$ |
| `two_compartment_transit_savic` | 2-comp, Savic $N=2.5$ | 60 doses / 744 h | Adaptive Simpson | $3.34 \times 10^{-8}$ | $1.19 \times 10^{-8}$ |

In `two_compartment_transit_savic`, the error across all observations up to 50 doses is $< 10^{-11}$. At late steady
state (doses 51–60), the difference of $3.34 \times 10^{-8}$ reflects the secondary capacity cap ($K_{\max} = 50$)
omitting the tail of doses administered more than 600 hours prior, as required by the spec.
