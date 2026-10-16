# Parameter domain validation and geometric chart closure

MANTRA parameters support explicit domain declarations beyond strictly-positive:
- `Positive`: $p \in (0, \infty)$ via the log-chart $\theta = \ln p$, retraction $p = e^\theta$.
- `Real`: $p \in (-\infty, \infty)$ via the identity chart $\theta = p$, retraction $p = \theta$.
- `Bounded`: $p \in (L, U)$ via the scaled-logit chart $\theta = \ln \frac{p - L}{U - p}$, retraction $p = L + (U - L)\,\sigma(\theta)$.
- `GreaterThan`: $p \in (L, \infty)$ via the shifted log chart $\theta = \ln(p - L)$, retraction $p = L + e^\theta$ (issue #190: transform shape parameters bounded below away from zero, e.g. `heavy_tail_t_dist`'s `df > 1/4`). Cross-checked against `mantra_reference::parameter_domains::reference_greater_than_*` through fourth order (`production_greater_than_chart_matches_reference`). Rejected for residual parameters.
- `Nonnegative`: closed at zero $[0, \infty)$. A structural parameter is charted by the square $p = \theta^2$ (issue #190), so the boundary value $p = 0$ is the finite coordinate $\theta = 0$; the chart is two-to-one and every optimizer reflects its candidate onto the canonical $\theta \ge 0$ (`canonicalize_fixed_coordinates`). Cross-checked against `mantra_reference::parameter_domains::reference_square_*` (`production_nonnegative_chart_matches_reference`). Residual scales declared `nonnegative` stay on the log chart.

This directory documents the mathematical foundations, independent oracle comparisons, boundary asymptotics, and uncertainty sampling properties of bounded parameter domains, supporting G0/G1 requirements (spec §6.1, `AGENTS.md` G0 item 7, and Issue #38).

---

## 1. Derivative convergence across orders 1–4

Exact forward-mode automatic differentiation in `mantra-model` and `mantra-engine` evaluates parameter sensitivities up to 4th order without finite differencing:
$$\frac{dp}{d\theta} = \frac{(p - L)(U - p)}{U - L}$$
Higher-order derivatives follow through polynomial recurrence in $s = \sigma(\theta)$:
$$\frac{d^2p}{d\theta^2} = (U - L) s (1 - s)(1 - 2s)$$
$$\frac{d^3p}{d\theta^3} = (U - L) s (1 - s)(1 - 6s + 6s^2)$$
$$\frac{d^4p}{d\theta^4} = (U - L) s (1 - s)(1 - 2s)(1 - 12s + 12s^2)$$

![Parameter Domains Convergence](assets/parameter-domains-convergence.png)

<!-- pd-fixture:start -->
`reports/parameter_domain_step_size_grid.json` compares the exact analytic derivatives against `mantra_reference::parameter_domains::reference_bounded_finite_difference_derivatives` (an independent central-difference oracle) across step sizes $h = 10^{-1}$ down to $10^{-8}$ for the canonical fixture `fixtures/one_compartment_oral_bounded.model.json` ($Ka \in (0.01, 10)$ at nominal $Ka = 1.2$, $\theta = -2.0008$):
<!-- pd-fixture:end -->

<!-- pd-grid:start -->
| Step $h$ | $d1$ Abs Error | $d2$ Abs Error | $d3$ Abs Error | $d4$ Abs Error |
|:---|:---|:---|:---|:---|
| $10^{-1}$ | $6.464 \times 10^{-4}$ | $1.727 \times 10^{-4}$ | $2.165 \times 10^{-3}$ | $1.766 \times 10^{-3}$ |
| $10^{-2}$ | $6.471 \times 10^{-6}$ | $1.725 \times 10^{-6}$ | $2.166 \times 10^{-5}$ | $1.794 \times 10^{-5}$ |
| $10^{-3}$ | $6.472 \times 10^{-8}$ | $1.678 \times 10^{-8}$ | $7.082 \times 10^{-8}$ | $1.781 \times 10^{-3}$ |
| $10^{-4}$ | $6.489 \times 10^{-10}$ | $2.141 \times 10^{-8}$ | $2.707 \times 10^{-4}$ | $10.9$ |
| $10^{-5}$ | $2.163 \times 10^{-11}$ | $1.376 \times 10^{-6}$ | $0.1662$ | $1.110 \times 10^{5}$ |
| $10^{-6}$ | $1.771 \times 10^{-10}$ | $4.011 \times 10^{-4}$ | $444.5$ | $1.776 \times 10^{9}$ |
| $10^{-7}$ | $1.155 \times 10^{-9}$ | $0.02305$ | $4.441 \times 10^{5}$ | $1.110 \times 10^{13}$ |
| $10^{-8}$ | $4.486 \times 10^{-9}$ | $3.642$ | $1.110 \times 10^{8}$ | $1.554 \times 10^{17}$ |
<!-- pd-grid:end -->

At large $h$ the central-difference truncation error ($O(h^2)$) dominates every column. As $h$ shrinks the
higher-order stencils reach subtractive cancellation first (the $d4$ column, then $d3$, then $d2$), and at
the smallest $h$ every column above $d1$ is floating-point noise.

### Why exact higher-order derivatives matter
As the table shows, finite-differencing higher-order derivatives ($d3$, $d4$) divides by $h^3$ and $h^4$, so
cancellation destroys the numerical signal well before $h$ reaches the scale where $d1$ is still accurate.

<!-- pd-noise:start -->
At $h = 10^{-5}$ the fourth-derivative stencil is off by $1.11 \times 10^{5}$ in absolute terms, against an exact value of $-0.2069$.
<!-- pd-noise:end -->

MANTRA's exact closed-form recurrence has zero step dependence and maintains full machine precision everywhere across parameter space. This exactness directly underpins the population Laplace log-determinant closure and joint implicit-function-theorem sensitivities.

---

## 2. Boundary asymptotics and numerical stability

When an optimization or sensitivity trajectory approaches the physical boundaries $L$ or $U$, parameter chart values $\theta \to \pm \infty$. The scaled-logit chart implemented in `ParameterDomain::from_coordinate` uses a branch-free, overflow-protected sigmoid:
$$\sigma(\theta) = \begin{cases} \frac{1}{1 + e^{-\theta}} & \theta \ge 0 \\ \frac{e^\theta}{1 + e^\theta} & \theta < 0 \end{cases}$$

The table below traces the boundary asymptotics for $Ka \in (0.01, 10.0)$ as distance to the boundary $\epsilon \to 0$:

<!-- pd-boundary:start -->
| $\epsilon$ | $p_{\text{lower}} = L + \epsilon$ | $\theta_{\text{lower}}$ | $d1_{\text{lower}}$ | $p_{\text{upper}} = U - \epsilon$ | $\theta_{\text{upper}}$ | $d1_{\text{upper}}$ |
|:---|:---|:---|:---|:---|:---|:---|
| $10^{-1}$ | $0.11$ | $-4.594$ | $0.099$ | $9.9$ | $+4.594$ | $0.099$ |
| $10^{-2}$ | $0.02$ | $-6.906$ | $9.990 \times 10^{-3}$ | $9.99$ | $+6.906$ | $9.990 \times 10^{-3}$ |
| $10^{-3}$ | $0.011$ | $-9.209$ | $9.999 \times 10^{-4}$ | $9.999$ | $+9.209$ | $9.999 \times 10^{-4}$ |
| $10^{-4}$ | $0.0101$ | $-11.512$ | $1.000 \times 10^{-4}$ | $9.9999$ | $+11.512$ | $1.000 \times 10^{-4}$ |
| $10^{-6}$ | $0.010001$ | $-16.117$ | $1.000 \times 10^{-6}$ | $9.999999$ | $+16.117$ | $1.000 \times 10^{-6}$ |
| $10^{-8}$ | $0.01000001$ | $-20.722$ | $1.000 \times 10^{-8}$ | $9.99999999$ | $+20.722$ | $1.000 \times 10^{-8}$ |
| $10^{-10}$ | $0.0100000001$ | $-25.327$ | $1.000 \times 10^{-10}$ | $9.9999999999$ | $+25.327$ | $1.000 \times 10^{-10}$ |
<!-- pd-boundary:end -->

Key properties validated:
1. **Vanishing Jacobian**: $d1 = \frac{dp}{d\theta} \sim \epsilon \to 0$ linearly as $p \to \partial \mathcal{M}$.
2. **Delta-method compression**: Because $\operatorname{SE}(p) = |d1| \cdot \sigma_\theta$, uncertainty intervals in natural parameter units shrink smoothly towards the boundary, guaranteeing standard errors never project estimates into non-physical space.
3. **No underflow/overflow**: quantities stay finite without NaN or subnormal degradation all the way down the table.

<!-- pd-epsilon:start -->
The smallest distance traced, $\epsilon = 10^{-10}$, sits at $\theta \approx \pm 25.3$ with $d1$ = $1.00 \times 10^{-10}$ and $1.00 \times 10^{-10}$ at the two ends; every quantity in the table is finite.
<!-- pd-epsilon:end -->

---

## 3. Retraction mapping and uncertainty sampling boundary preservation

![Parameter Domains Retraction and Bounds](assets/parameter-domains-replicate-bounds.png)

In population simulation and uncertainty quantification (`mantra simulate --with-parameter-uncertainty`), parameter vectors are sampled from unconstrained Gaussian distributions in chart coordinates:
$$\theta \sim \mathcal{N}\left(\mu_\theta, \mathcal{I}_\theta^{-1}\right)$$
Mapped back to natural parameters via $p = \operatorname{from\_coordinate}(\theta)$, every sample is guaranteed to satisfy $L < p < U$ by construction:

<!-- pd-sampling:start -->
| Statistic | Value ($N = 10,000$) | Description |
|:---|:---|:---|
| **Nominal value ($p$)** | $1.200$ | Point estimate |
| **Chart mean ($\mu_\theta$)** | $-2.001$ | Nominal chart coordinate |
| **Chart dispersion ($\sigma_\theta$)** | $2.000$ | Standard deviation in chart coordinates |
| **Minimum realized sample** | $\mathbf{0.0109}$ | strictly above $L = 0.0100$ |
| **Maximum realized sample** | $\mathbf{9.9731}$ | strictly below $U = 10.0000$ |
| **Boundary breaches** | $\mathbf{0}$ ($0.00\%$) | Samples outside $(L, U)$ |
| **2.5% empirical quantile** | $0.0368$ | Lower credible bound |
| **25% empirical quantile** | $0.3422$ | Lower quartile |
| **Median (50%)** | $1.1699$ | Empirical median |
| **75% empirical quantile** | $3.3434$ | Upper quartile |
| **97.5% empirical quantile** | $8.5539$ | Upper credible bound |
<!-- pd-sampling:end -->

### Comparison to unconstrained / truncated sampling
Conventional tools often draw parameters in unconstrained Euclidean space and manually truncate or clamp samples that cross boundaries. This distorts the posterior variance, creates artificial point-mass spikes at boundaries, and violates likelihood calibration. 

Under MANTRA's Riemannian chart formulation:
- Sampling occurs natively in $\mathbb{R}^p$ where the Laplace approximation is asymptotically Gaussian.
- The nonlinear retraction naturally deforms the tails into the bounded interval, correctly reflecting the non-Gaussian skewed geometry of bounded quantities.
- No artificial post-hoc clamping or rejected replicates are needed.

---

## 4. Connection to ongoing research (Issues #39 and #69)

1. **Issue #39 (Geometry-informed parameter uncertainty):**
   The Christoffel symbols $\Gamma^\theta_{\theta\theta} = 1 - 2s$ on the 1D scaled-logit Riemannian manifold measure chart curvature. When $\theta \ne 0$, $\Gamma \ne 0$, quantifying how severely Euclidean parabolic confidence intervals distort natural parameter coverage. Profile likelihood and manifold geodesic paths resolve this directly.
2. **Issue #69 (IIV/IOV on bounded parameter domains and CV% reporting):**
   Random effects $\eta_i \sim \mathcal{N}(0, \omega^2)$ on bounded parameters must be applied in the chart coordinate $\theta_i = \theta + \eta_i$. Natural-scale variance $\operatorname{Var}(p_i)$ depends strongly on the fixed-effect location $\theta$ via the nonlinear Jacobian $d1$. Research issue #69 formalizes canonical geometric CV% definitions for bounded domains.
