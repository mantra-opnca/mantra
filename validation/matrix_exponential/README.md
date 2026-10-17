# Matrix Exponential Executor: Fixtures, Validation, and Benchmarks

Issue #37 introduced the general `matrix_exponential` linear compartmental component; it is now
part of `mantra.model-package/v1alpha5`. It enables exact, non-iterative simulation, parameter
sensitivities, and Hessian reports for arbitrary directed compartmental networks (including cyclic
graphs, physiological recirculation, and branched metabolite networks) where traditional
closed-form mammillary formulas cannot be applied.

## Mathematical Formulation

Any linear compartmental network with $N$ compartments obeys the system of ordinary differential equations:

$$\frac{d\mathbf{x}}{dt} = \mathbf{K} \mathbf{x}(t) + \mathbf{u}(t)$$

where:
- $\mathbf{x}(t) \in \mathbb{R}^N$ is the vector of drug amounts in each compartment.
- $\mathbf{K} \in \mathbb{R}^{N \times N}$ is the compartmental transfer rate matrix.
- $\mathbf{u}(t) \in \mathbb{R}^N$ is the vector of exogenous inputs (e.g. constant-rate infusions).

### Metzler Structure and Sub-Stochastic Property

For any physically admissible compartmental network, the rate matrix $\mathbf{K}$ is constructed from non-negative pairwise transfer rate constants $k_{j \to i} \ge 0$ ($j \ne i$) and elimination rate constants $k_{e, i} \ge 0$:

$$K_{ij} = k_{j \to i} \quad (i \ne j), \qquad K_{jj} = -\left( \sum_{i \ne j} k_{j \to i} + k_{e, j} \right)$$

This construction guarantees two fundamental mathematical invariants:
1. **Metzler Matrix:** All off-diagonal entries are non-negative ($K_{ij} \ge 0$ for $i \ne j$). Consequently, the state transition matrix $\boldsymbol{\Phi}(t) = \exp(\mathbf{K} t)$ is entrywise non-negative for all $t \ge 0$:
   $$\boldsymbol{\Phi}(t)_{ij} \ge 0 \quad \forall i, j \implies \mathbf{x}(t) \ge \mathbf{0} \quad \text{whenever } \mathbf{x}(0) \ge \mathbf{0}$$
   guaranteeing non-negative drug amounts without numerical clamping.
2. **Sub-Stochastic Columns:** The column sums satisfy $\sum_{i=1}^N K_{ij} = -k_{e, j} \le 0$. Therefore, the column sums of the transition matrix satisfy:
   $$\sum_{i=1}^N \boldsymbol{\Phi}(t)_{ij} \le 1.0 \quad \forall j$$
   with equality if and only if the system has zero elimination ($k_{e, j} \equiv 0$, strict mass conservation).

### Higham Padé [6/6] Scaling and Squaring

The matrix exponential $\exp(\mathbf{K} \Delta t)$ is evaluated via diagonal Padé [6/6] rational approximation combined with scaling and squaring (Higham 2005):

1. **Scaling:** Compute the matrix 1-norm $\|\mathbf{K} \Delta t\|_1 = \max_j \sum_i |K_{ij} \Delta t|$. Choose an integer scaling power $m \ge 0$ such that $\|\mathbf{X}\|_1 \le \theta_6 \approx 0.5415$, where $\mathbf{X} = 2^{-m} \mathbf{K} \Delta t$: Higham's (2005, Table 2.3) bound under which the [6/6] approximant's backward error is at most unit roundoff. Until issue #284 the threshold was $1.87$, which this page called $\theta_6$ but is not one (it lies between $\theta_8 = 1.5$ and $\theta_9 = 2.1$); its truncation error was about $10^{-9}$ per scaled exponential, which issue #92 measured against an independent reference as $10^{-11}$ at the value and $10^{-7}$ at the fourth derivative.
2. **Paterson-Stockmeyer Polynomial Evaluation:** Compute powers $\mathbf{X}^2, \mathbf{X}^4, \mathbf{X}^6$ in 3 matrix multiplications. Form the odd and even Padé polynomials:
   $$\mathbf{U} = \mathbf{X} \left( c_1 \mathbf{I} + c_3 \mathbf{X}^2 + c_5 \mathbf{X}^4 \right)$$
   $$\mathbf{V} = c_0 \mathbf{I} + c_2 \mathbf{X}^2 + c_4 \mathbf{X}^4 + c_6 \mathbf{X}^6$$
   where $c_j = \frac{(12 - j)! 6!}{(12)! j! (6 - j)!}$:
   $$c_0 = 1, \quad c_1 = \frac{1}{2}, \quad c_2 = \frac{5}{44}, \quad c_3 = \frac{1}{66}, \quad c_4 = \frac{1}{792}, \quad c_5 = \frac{1}{15840}, \quad c_6 = \frac{1}{665280}$$
3. **LU Linear Solve:** Solve $(\mathbf{V} - \mathbf{U}) \mathbf{R} = \mathbf{V} + \mathbf{U}$ for $\mathbf{R} = (\mathbf{V} - \mathbf{U})^{-1} (\mathbf{V} + \mathbf{U})$ via partial pivoting LU decomposition.
4. **Squaring:** Square $\mathbf{R}$ repeatedly $m$ times: $\mathbf{R} \leftarrow \mathbf{R}^2$, yielding $\exp(\mathbf{K} \Delta t)$ accurate to double-precision machine epsilon ($\approx 10^{-16}$).

### Constant-Rate Infusions via Augmented State

During a zero-order constant infusion into compartment $d$ at rate $R_0$, the input is $\mathbf{u} = R_0 \mathbf{e}_d$. Rather than computing the matrix inverse $\mathbf{K}^{-1} (\exp(\mathbf{K} \Delta t) - \mathbf{I}) \mathbf{u}$ (which fails if $\mathbf{K}$ is singular), MANTRA embeds the affine dynamics into an augmented $(N+1) \times (N+1)$ linear system:

$$\frac{d}{dt} \begin{pmatrix} \mathbf{x} \\ 1 \end{pmatrix} = \begin{pmatrix} \mathbf{K} & \mathbf{u} \\ \mathbf{0}^T & 0 \end{pmatrix} \begin{pmatrix} \mathbf{x} \\ 1 \end{pmatrix}$$

Advancing by $\Delta t$ requires only exponentiating the augmented block matrix:

$$\begin{pmatrix} \mathbf{x}(t + \Delta t) \\ 1 \end{pmatrix} = \exp\left(\begin{pmatrix} \mathbf{K} & \mathbf{u} \\ \mathbf{0}^T & 0 \end{pmatrix} \Delta t \right) \begin{pmatrix} \mathbf{x}(t) \\ 1 \end{pmatrix}$$

This formulation handles singular rate matrices (e.g. zero-elimination conservation systems) seamlessly with no matrix inversion.

### Parameter Sensitivities and Higher-Order AD Closure

For gradient, Fisher Information, and Laplace NLL optimization, MANTRA provides exact derivatives through two algorithmically independent mechanisms:

1. **Forward-Mode AD Closure (`T: DualNumber`):** The Padé rational approximation and in-place Gauss-Jordan linear solve are generic over `T: DualNumber`. Instantiating at `ForwardValue` yields first-order sensitivities $\frac{\partial \mathbf{x}}{\partial \theta}$; instantiating at `SecondOrderDual` yields the exact subject Hessian $\frac{\partial^2 \mathbf{x}}{\partial \eta^2}$; and instantiating at `HigherOrderDual` yields 3rd and 4th order derivative tensors through the identical event simulation loop.
2. **Block Augmented Fréchet Sensitivities:** Parameter directional sensitivities $\frac{\partial \boldsymbol{\Phi}}{\partial p_k}$ are also verified via the block matrix exponential identity:
   $$\exp \begin{pmatrix} \mathbf{K} & \frac{\partial \mathbf{K}}{\partial p_k} \\ \mathbf{0} & \mathbf{K} \end{pmatrix} = \begin{pmatrix} \exp(\mathbf{K}) & \frac{\partial \exp(\mathbf{K})}{\partial p_k} \\ \mathbf{0} & \exp(\mathbf{K}) \end{pmatrix}$$

---

## Canonical Fixtures

Two canonical fixtures demonstrate and validate the matrix exponential grammar:

### 1. Two-Compartment IV Bolus (`fixtures/two_compartment_matrix_exponential.model.json`)
A standard two-compartment linear model with central clearance $CL=4$, central volume $V_1=20$, distribution clearance $Q=8$, peripheral volume $V_2=40$, and lognormal IIV on $CL$ ($\omega^2 = 0.09$). Serves as a direct benchmark comparator against the equivalent ODE model (`fixtures/two_compartment_iv_bolus.model.json`).

### 2. Seven-Compartment Physiological Network with Gallbladder Delay Cascade (`fixtures/parent_metabolite_enterohepatic.model.json`)
A physiological network with directed cycles, intermediate organ storage, and dual elimination pathways:
- `Gut` (oral absorption depot, $k_a = 2.5\,\text{h}^{-1}$)
- `CentralParent` (systemic parent drug, $V_p = 20\,\text{L}$, renal clearance $CL_r = 0.8\,\text{L/h}$)
- `PeripheralTissue` (tissue distribution, $Q_t = 2\,\text{L/h}$, $V_t = 40\,\text{L}$)
- `Liver` (hepatic uptake $CL_h = 30\,\text{L/h}$)
- `BileDuct` (biliary transit, $k_b = 0.5\,\text{h}^{-1}$)
- `Gallbladder` (gallbladder storage, $k_{gb} = 0.4\,\text{h}^{-1}$, emptying $k_{\text{ehc}} = 0.6\,\text{h}^{-1}$)
- `CentralMetabolite` (systemic metabolite pool, $V_m = 20\,\text{L}$, elimination $CL_m = 4\,\text{L/h}$)

**Directed Feedback Cycle & Rebound Dynamics:**
Drug in `Liver` is secreted into `BileDuct` and stored in `Gallbladder` before releasing into `Gut`:
$$\text{Gut} \xrightarrow{k_a} \text{CentralParent} \xrightarrow{k_{\text{hep}}} \text{Liver} \xrightarrow{k_b} \text{BileDuct} \xrightarrow{k_{gb}} \text{Gallbladder} \xrightarrow{k_{\text{ehc}}} \text{Gut}$$
alongside parallel metabolic conversion into `CentralMetabolite` ($k_{\text{met}} = 0.02\,\text{h}^{-1}$).

*Physiological Rationale:* In linear compartmental systems, a simple 3-node loop without delay cannot produce an oscillating rebound curve with a local minimum and second peak. Introducing the intermediate biliary and gallbladder transit cascade ($N=7$) provides the physiological storage delay required to generate a sharp trough followed by a prominent secondary rebound surge (section 4 tables both on the observation grid; figure 3 annotates the continuous trough and peak), reproducing the clinical pharmacokinetics of recirculating drugs (e.g. mycophenolic acid).

---

## Independent Oracle Validation Results

All validation reports are committed under `validation/matrix_exponential/reports/`.

### 1. Analytical Biexponential Closed Form vs MANTRA
Evaluated on `fixtures/two_compartment_matrix_exponential.model.json` after a 100 mg bolus dose. Closed form roots: $\alpha = 0.7464101615$, $\beta = 0.0535898385$:

<!-- analytical-oracle:start -->
| Time (h) | MANTRA Prediction (mg) | Analytical Oracle (mg) | Absolute Error | Relative Error |
|:---|:---|:---|:---|:---|
| 0.5 | 74.87593923250579 | 74.87593923250580 | 1.42e-14 | 1.90e-16 |
| 1.0 | 57.41816299316002 | 57.41816299316005 | 2.84e-14 | 4.95e-16 |
| 2.0 | 36.70919178551712 | 36.70919178551713 | 1.42e-14 | 3.87e-16 |
| 4.0 | 21.03852117068170 | 21.03852117068171 | 1.07e-14 | 5.07e-16 |
| 8.0 | 13.96568846256311 | 13.96568846256311 | 5.33e-15 | 3.82e-16 |
| 16.0 | 8.96592544740308 | 8.96592544740307 | 7.11e-15 | 7.92e-16 |

Maximum absolute error across all observation times is **$2.84 \times 10^{-14}$**, within double-precision rounding.
<!-- analytical-oracle:end -->

### 2. Clean-Room Taylor Series Reference Oracle (`mantra_reference::ode`)
Independent 30-term Taylor series oracle comparing state and log-parameter sensitivities $\frac{\partial x_1}{\partial \log \theta} = \theta \frac{\partial x_1}{\partial \theta}$:

<!-- reference-oracle:start -->
| Time (h) | Production State | Reference State | State Abs Error | Sensitivity Max Abs Error |
|:---|:---|:---|:---|:---|
| 0.5 | 74.87593923250579 | 74.87593923250580 | 1.42e-14 | 1.07e-14 |
| 1.0 | 57.41816299316002 | 57.41816299316004 | 1.42e-14 | 1.78e-14 |
| 2.0 | 36.70919178551712 | 36.70919178551713 | 1.42e-14 | 8.88e-15 |
| 4.0 | 21.03852117068170 | 21.03852117068172 | 2.49e-14 | 1.69e-14 |
| 8.0 | 13.96568846256311 | 13.96568846256315 | 3.91e-14 | 2.66e-14 |
| 16.0 | 8.96592544740308 | 8.96592544740313 | 5.15e-14 | 5.33e-14 |
<!-- reference-oracle:end -->

### 3. Augmented State Constant Infusion Oracle
Verification of augmented state propagation against exact continuous integral $x(t) = \frac{R_0}{k} (1 - e^{-kt})$ ($R_0 = 50\,\text{mg/h}, k = 0.25\,\text{h}^{-1}$):

<!-- infusion-oracle:start -->
| Time (h) | Augmented State Amount (mg) | Exact Analytical Integral (mg) | Absolute Error |
|:---|:---|:---|:---|
| 0.25 | 12.11738743730488 | 12.11738743730484 | 3.91e-14 |
| 0.5 | 23.50061948308105 | 23.50061948308091 | 1.42e-13 |
| 1 | 44.23984338571951 | 44.23984338571903 | 4.83e-13 |
| 2 | 78.69386805747494 | 78.69386805747331 | 1.63e-12 |
| 4 | 126.42411176571628 | 126.42411176571153 | 4.75e-12 |
| 8 | 172.93294335268808 | 172.93294335267746 | 1.06e-11 |
| 12 | 190.04258632643248 | 190.04258632642720 | 5.29e-12 |
| 24 | 199.50424956467319 | 199.50424956466674 | 6.45e-12 |

Max error is **$1.06 \times 10^{-11}$** (at $t = 8$ h, a relative error of 6.15e-14), with no matrix inversion.
<!-- infusion-oracle:end -->

### 4. Seven-Compartment Physiological EHR Model with Gallbladder Delay
Validated on `fixtures/parent_metabolite_enterohepatic.model.json` (100 mg oral dose into Gut):

<!-- enterohepatic-oracle:start -->
| Time (h) | MANTRA Central Parent (mg) | Reference Oracle (mg) | Absolute Error | Physiological Phase |
|:---|:---|:---|:---|:---|
| 0.5 | 44.76022746367958 | 44.76022746367948 | 9.95e-14 | Primary Absorption Peak |
| 1.0 | 32.62059364654237 | 32.62059364654225 | 1.21e-13 | Post-Distribution Clearance |
| 2.0 | 9.83073793633031 | 9.83073793633025 | 6.04e-14 | Hepatic Clearance Phase |
| 3.0 | 4.62730296383386 | 4.62730296383382 | 4.35e-14 | Post-Absorption Trough |
| 4.0 | 5.20127716639285 | 5.20127716639282 | 3.38e-14 | Early Gallbladder Emptying Surge |
| 5.5 | 7.03410428080770 | 7.03410428080769 | 1.07e-14 | Rising Enterohepatic Rebound |
| 7.5 | 7.76174892863058 | 7.76174892863055 | 2.58e-14 | **Secondary Rebound Peak (+67.7%)** |
| 10.0 | 7.50381831431072 | 7.50381831431059 | 1.31e-13 | Sustained Biliary Recirculation |
| 14.0 | 7.09996080789231 | 7.09996080789231 | 3.55e-15 | Terminal Multi-Organ Elimination |
| 24.0 | 6.39090742800536 | 6.39090742800541 | 5.60e-14 | Terminal Plateau |

- **Sub-stochasticity:** entrywise non-negativity ($\boldsymbol{\Phi}_{ij} \ge 0$) and column sums $\le 1.0$ verified across all time intervals.
- **Mass Conservation:** the zero-elimination conservative network preserves total dose to within **$5.68 \times 10^{-14}$**.
- **Reference Oracle Agreement:** max absolute error across all timepoints is **$1.31 \times 10^{-13}$**.
- **Secondary Rebound:** on the observation grid the central parent rises **+67.7%** from its trough (4.63 mg at 3 h) to 7.76 mg at 7.5 h; the report's secondary-rebound prominence is **3.13 mg**.
<!-- enterohepatic-oracle:end -->

### 5. External Oracle Comparison: SciPy `scipy.linalg.expm`
Verified via `validation/scripts/verify_matrix_exponential_oracle.py`, which compares its own Python transcription of the Padé [6/6] scaling-and-squaring scheme with `scipy.linalg.expm` on the same rate matrices. It checks the scheme, not the Rust production path (sections 1-4 check that); its transcription scales to the same threshold as the Rust (Higham's $\theta_6 = 0.5415$, issue #284):

<!-- scipy-oracle:start -->
| Test Suite | Max Absolute Error vs SciPy | Most squarings $m$ | Worst error / bound |
|:---|:---|---:|---:|
| Two-Compartment Fixture | 1.05e-15 | 5 | 0.047 |
| Seven-Compartment Physiological EHC Fixture | 1.20e-14 | 8 | 0.034 |
| Extreme Stiffness Sweep ($1:1$ to $1:10\,000$) | 2.50e-12 | 13 | 0.086 |
| Random Metzler Dimension Sweep ($N \in [2, 16]$) | 8.33e-16 | 6 | 0.029 |

A case agrees when its error is within `16 * eps * 2^m * max(1, |expm|)` for the $m$ squarings its norm needs (a squaring doubles the error it inherits, so scaling and squaring loses a factor $2^m$ whichever Padé degree it uses). The worst case is at **0.086** of its bound: agreement is **confirmed**.
<!-- scipy-oracle:end -->

---

## Benchmarks: Matrix Exponential vs Equivalent ODE Solver

Benchmark runs executed in release mode (`cargo run --release -p mantra-engine --example matrix_exponential_benchmark`), comparing `two_compartment_matrix_exponential` against `two_compartment_iv_bolus` (`GenericOde` with diffsol BDF). Compilation proves that `generic_ode` twin affine in its state, so the benchmark forces it onto the integrator (`GenericOdeBackendChoice::Integrator`, issue #139):

### 1. Equivalent Model Runtime Comparison

<!-- runtime:start -->
Mean over 2,000 iterations per mode.

| Evaluation Mode | Matrix Exponential (µs) | diffsol BDF ODE (µs) | Measured Speedup |
|:---|:---|:---|:---|
| **State Simulation** | 57.03 µs | 102.06 µs | **1.8x** |
| **1st-Order Sensitivities** | 54.90 µs | 358.58 µs | **6.5x** |
| **Joint 2nd-Order (Hessian)** | 26.35 µs | 527.99 µs | **20.0x** |
<!-- runtime:end -->

**Rationale for Speedup:** An adaptive ODE integrator evaluates the right-hand side several times per step, forms and factors Newton-iteration Jacobians, and controls its step error. The matrix exponential advances the solution across each inter-event interval in a single Padé evaluation.

### 2. Dimension Scaling & Uniform Grid Caching

<!-- dimension-scaling:start -->
| Dimension $N$ | Uncached Padé Solve Time | Uncached Solves / sec | Cached Transition Step ($\boldsymbol{\Phi} \mathbf{x}$) | Cached Solves / sec |
|:---|:---|:---|:---|:---|
| **$N = 2$** | 348.3 ns | 2.87 M / sec | 11.2 ns | 89.50 M / sec |
| **$N = 4$** | 596.0 ns | 1.68 M / sec | 18.4 ns | 54.48 M / sec |
| **$N = 8$** | 1,485.2 ns | 673 K / sec | 31.6 ns | 31.66 M / sec |
| **$N = 16$** | 4,497.8 ns | 222 K / sec | 96.6 ns | 10.36 M / sec |
<!-- dimension-scaling:end -->

For clinical designs with uniform observation grids ($\Delta t = \text{const}$), pre-computing $\boldsymbol{\Phi} = \exp(\mathbf{K} \Delta t)$ allows each timestep to be executed via a matrix-vector multiply ($O(N^2)$). 
<!-- caching:start -->
Over a 100-step trajectory on the $N=7$ enterohepatic recirculation model, caching achieves **$42.8\times$ additional acceleration** ($116.3\,\mu\text{s} \to 2.72\,\mu\text{s}$).
<!-- caching:end -->

---

## Visual Diagnostic Evidence

### 1. Numerical Precision & Stiffness Stability
![Oracle Agreement and Stiffness](assets/oracle_agreement_and_stiffness.png)
*Left: Max absolute difference against SciPy across dimension tiers $N \in [2, 16]$. Right: Absolute error across 4 orders of magnitude of stiffness ratio ($10^0$ to $10^4$).*

### 2. Runtime Acceleration & Throughput Scaling
![Speedup vs ODE Scaling](assets/speedup_vs_ode_scaling.png)
<!-- speedup-caption:start -->
*Left: Execution time per subject (log scale): 1.8x faster for state simulation, 6.5x for first-order sensitivities and 20.0x for the joint Hessian than diffsol BDF. Right: Evaluation throughput, up to 89.5 million steps/sec under transition matrix caching.*
<!-- speedup-caption:end -->

### 3. Enterohepatic Recirculation Complex PK Dynamics
![Enterohepatic Dynamics](assets/enterohepatic_complex_pk_fit.png)
*Left: Disposition across all 7 compartments showing gut absorption, rapid central-to-liver extraction, accumulation in biliary & gallbladder storage peaking around 4 hours, and subsequent reabsorption into gut. Right: Central parent concentration with the primary peak, the trough and the secondary enterohepatic rebound peak annotated on the continuous solution, and the independent oracle points overlaid. Inset: Magnified view of the enterohepatic rebound dynamics demonstrating exact numerical agreement with the independent reference oracle across all validation timepoints.*

## History

- 2026-09-06 (928965ac): the first benchmark measured the integrator at 11,722.78 µs per state simulation, a 254.5x / 248.6x / 121.1x speedup for state / sensitivities / Hessian; superseded as the `generic_ode` integrator got faster (e085d913, issue #135, fused value and derivative passes; 230f2d47, issue #131, narrowed the BDF step-growth dead zone) by the runtime table above; see git history at 928965ac.
- 2026-09-06 (928965ac): the first oracle run, before the Padé threshold moved to $\theta_6 = 0.5415$ (issue #284), had a largest augmented-infusion error of $9.66 \times 10^{-13}$ and an enterohepatic reference error of $9.59 \times 10^{-14}$; superseded by the tables above (0cfd7a4c); see git history at 928965ac.
