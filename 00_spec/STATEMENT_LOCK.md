# Statement Lock & Dual-Track Research Specification

- **Status**: `LOCKED` (`verdict = GENUINELY_OPEN`, `decision = PROCEED`)
- **Certification Tier**: `tier1_cap` — **Tier 1: Dual-Stack Zero-Float CAP** (Stack A pure-Python `fractions.Fraction` exact arithmetic / rational Sturm sequences / exact algebraic certificates; Stack B independent directed-rounding `decimal.Decimal` outward interval verification + coordinate-level constraint verification; plus complete human-readable analytic proofs for infinite-dimensional / functional reductions).
- **Remote Compute Environment**: `ta` (128 CPUs, 1007.63 GiB RAM, 4× NVIDIA L40 49 GiB GPUs; `/ssd/renfashen/anaconda3/bin/python` with `numpy`, `scipy`, `sympy`, `mpmath`, `torch`; `has_lean = false`, `has_cvxpy = false`, `has_flint = false`, `has_z3 = false`).

---

## 1. Locked Mathematical Statement (Exact Quantifiers & Hypotheses)

### 1.1 Parameters and Function Class
Fix real parameters $q \in (0, 1)$ and $\gamma \in (1, 2 - q)$.
For every integer $d \ge 1$, define $\mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^d)$ to be the class of all (everywhere Fréchet) differentiable functions $f : \mathbb{R}^d \to \mathbb{R}$ satisfying all three global hypotheses:

1. **Infimum Normalization**:
   $$\inf_{x \in \mathbb{R}^d} f(x) = 0.$$
2. **Global $1$-Smoothness**:
   $$\forall\, x, y \in \mathbb{R}^d, \qquad \|\nabla f(x) - \nabla f(y)\|_2 \le \|x - y\|_2.$$
3. **Global $q$-Polyak–Łojasiewicz (PL) Inequality**:
   $$\forall\, x \in \mathbb{R}^d, \qquad f(x) \le \frac{1}{2q} \|\nabla f(x)\|_2^2 \qquad \left(\Longleftrightarrow\;\; \|\nabla f(x)\|_2^2 \ge 2q f(x)\right).$$

*(Note: Condition (2) automatically implies $f \in C^{1,1}(\mathbb{R}^d)$. Moreover, Conditions (1)–(3) automatically imply that the global minimum is attained, i.e., $\mathcal{S} := \{x \in \mathbb{R}^d : f(x) = 0\} \neq \emptyset$: iterating unit-step GD $u_{k+1} = u_k - \nabla f(u_k)$ from any $u_0 \in \mathbb{R}^d$ yields $f(u_{k+1}) \le f(u_k) - \frac{1}{2}\|\nabla f(u_k)\|_2^2 \le (1 - q) f(u_k)$ and $\|u_{k+1} - u_k\|_2 = \|\nabla f(u_k)\|_2 \le \sqrt{2(1 - q)^k f(u_0)}$, so $\{u_k\}$ is Cauchy and converges to $u^* \in \mathbb{R}^d$ with $f(u^*) = 0$.)*

### 1.2 Exact Worst-Case Single-Step Contraction Factor
Define
$$\rho_{\mathrm{PL}}(\gamma, q) := \sup\left\{ \frac{f\big(x_0 - \gamma \nabla f(x_0)\big)}{f(x_0)} \;\middle|\; d \in \mathbb{Z}_{\ge 1},\; f \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^d),\; x_0 \in \mathbb{R}^d,\; f(x_0) > 0 \right\}.$$

### 1.3 Complete Goal (Acceptance Criterion)
Determine an **exact closed-form analytical expression** $\Phi(\gamma, q)$ defined for **all** $(q, \gamma) \in (0, 1) \times (1, 2 - q)$ such that $\rho_{\mathrm{PL}}(\gamma, q) = \Phi(\gamma, q)$, and simultaneously prove **both**:

1. **Matching Upper Bound**: For all $q \in (0, 1)$, all $\gamma \in (1, 2 - q)$, all integers $d \ge 1$, all $f \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^d)$, and all $x_0 \in \mathbb{R}^d$ with $f(x_0) > 0$,
   $$\frac{f\big(x_0 - \gamma \nabla f(x_0)\big)}{f(x_0)} \le \Phi(\gamma, q).$$
2. **Matching Lower Bound (Tightness / Attainment)**: For all $q \in (0, 1)$ and all $\gamma \in (1, 2 - q)$, construct an explicit $d \ge 1$, $f \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^d)$, and $x_0 \in \mathbb{R}^d$ with $f(x_0) > 0$ (or an explicit sequence $\{(d_k, f_k, x_{0,k})\}_{k \ge 1}$ with $f_k \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^{d_k})$ and $f_k(x_{0,k}) > 0$) such that
   $$\frac{f\big(x_0 - \gamma \nabla f(x_0)\big)}{f(x_0)} = \Phi(\gamma, q) \qquad \left(\text{or }\; \lim_{k \to \infty} \frac{f_k\big(x_{0,k} - \gamma \nabla f_k(x_{0,k})\big)}{f_k(x_{0,k})} = \Phi(\gamma, q)\right).$$

### 1.4 Diagnostic Sub-Question
Resolve decisively whether
$$\rho_{\mathrm{PL}}(\gamma, q) \stackrel{?}{=} \max\{1 - \gamma q,\, \gamma - 1\}^2 \qquad \forall\, (q, \gamma) \in (0, 1) \times (1, 2 - q).$$
- **If TRUE**: Proving the matching upper bound $\Phi(\gamma, q) = \max\{1 - \gamma q,\, \gamma - 1\}^2$ completes the entire goal (tightness is immediately attained in $d = 1$ by the quadratics $f_1(x) = \frac{q}{2}x^2$ and $f_2(x) = \frac{1}{2}x^2$).
- **If FALSE**: Exhibit an explicit, certified counterexample $(q, \gamma) \in (0, 1) \times (1, 2 - q)$, $d \ge 2$, $f \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^d)$, $x_0 \in \mathbb{R}^d$ satisfying $f(x_0 - \gamma \nabla f(x_0)) / f(x_0) > \max\{1 - \gamma q,\, \gamma - 1\}^2$, **AND** still determine and rigorously prove the exact closed-form $\Phi(\gamma, q) = \rho_{\mathrm{PL}}(\gamma, q)$ (both upper bound and tightness) on the **entire** domain $(0, 1) \times (1, 2 - q)$.

---

## 2. Exact Structural Reductions & Baseline Facts (Zero-Cost Starting Point)

### 2.1 Symmetry & Normalization Invariances
The class $\mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^d)$ and the contraction ratio $f(x_1)/f(x_0)$ (where $x_1 := x_0 - \gamma \nabla f(x_0)$) are invariant under:
- **Translation**: $x \mapsto x + v$ ($v \in \mathbb{R}^d$) $\implies$ WLOG $x_0 = 0$.
- **Orthogonal transformation**: $x \mapsto Qx$ ($Q \in O(d)$) $\implies$ WLOG $g_0 := \nabla f(0) = \|g_0\|_2 e_1$.
- **Quadratic dilation**: $\tilde{f}(x) := \lambda^{-2} f(\lambda x)$ ($\lambda > 0$) $\implies$ WLOG either:
  - $\|g_0\|_2 = 1$, $x_1 = -\gamma e_1$, and $f(0) \in \left[\frac{1}{2},\, \frac{1}{2q}\right]$; **or**
  - $f(0) = 1$, $g_0 = v e_1$, and $v^2 = \|g_0\|_2^2 \in [2q,\, 2]$.
  *(Here $f(0) \ge \frac{1}{2}\|g_0\|_2^2$ follows from $0 \le f(x_0 - g_0) \le f(x_0) - \frac{1}{2}\|g_0\|_2^2$, and $f(0) \le \frac{1}{2q}\|g_0\|_2^2$ is $q$-PL at $x_0$.)*

### 2.2 Baseline Bounds & Known Regimes (Cortild & Ketels, `arXiv:2612.26582`)
- **Known exact regimes**: For $\gamma \in (0, 1] \cup [2 - q, 2)$, $\rho_{\mathrm{PL}}(\gamma, q) = \max\{1 - \gamma q,\, \gamma - 1\}^2$.
- **Known trivial lower bound on $(1, 2 - q)$**: $\rho_{\mathrm{PL}}(\gamma, q) \ge \max\{1 - \gamma q,\, \gamma - 1\}^2$, attained by $1$-D quadratics. The two branches intersect at the cusp $\gamma_{\mathrm{cusp}}(q) := \frac{2}{1 + q} \in (1, 2 - q)$, where $\max\{1 - \gamma q,\, \gamma - 1\}^2 = \left(\frac{1 - q}{1 + q}\right)^2$.
- **Sharpest published global upper bound on $(1, 2 - q)$**: $\rho_{\mathrm{PL}}(\gamma, q) \le 1 - \gamma q(3 - \gamma - q)$ (Cortild & Ketels 2026, Thm 3.1). At $(q, \gamma) = (1/2, 4/3)$, this gives $2/9 \approx 0.2222$ vs. lower bound $1/9 \approx 0.1111$ (a $2\times$ gap). Remark 3.2 notes that retaining $-\frac{1 - 1/\gamma}{4}\|\nabla f(x_0 - g_0)\|_2^2$ proves $(\gamma - 1)^2$ is exact on a small interval strictly below $2 - q$.

### 2.3 Crucial Structural Lemma: Exactness in Dimension $d = 1$ (WARNING TO TRACK B!)
> **Proposition ($d = 1$ Exactness — To Be Formally Verified & Cited in Phase 1)**: For every $q \in (0, 1)$, every $\gamma \in (0, 2)$, every $f \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R})$, and every $x_0 \in \mathbb{R}$ with $f(x_0) > 0$,
> $$\frac{f\big(x_0 - \gamma f'(x_0)\big)}{f(x_0)} \le \max\{1 - \gamma q,\, \gamma - 1\}^2.$$
> **Proof Sketch**: Normalize $x_0 = 0$, $f'(0) = 1$, $x_1 = -\gamma$.
> - *Case 1 ($\exists\, x^* \in [-\gamma, 0]$ with $f(x^*) = 0$)*: Since $f \ge 0$, $f'(x^*) = 0$. By $1$-smoothness, $1 = f'(0) - f'(x^*) \le -x^*$, so $-\gamma \le x^* \le -1$ and $0 \le \gamma + x^* \le \gamma - 1$. Smoothness at $x^*$ gives $f(-\gamma) \le \frac{1}{2}(\gamma + x^*)^2 \le \frac{1}{2}(\gamma - 1)^2$, while smoothness at $0$ gives $f(0) \ge \frac{1}{2}$; hence $f(-\gamma)/f(0) \le (\gamma - 1)^2$.
> - *Case 2 ($f(t) > 0$ for all $t \in [-\gamma, 0]$)*: By $q$-PL and continuity of $f'$, $f'(t) \ge \sqrt{2q f(t)} > 0$ on $[-\gamma, 0]$. Setting $g(t) := \sqrt{2 f(t)}$ gives $g'(t) = f'(t)/\sqrt{2 f(t)} \ge \sqrt{q}$, so $g(0) - g(-\gamma) \ge \gamma \sqrt{q}$. Since $g(0) \le 1/\sqrt{q}$ by $q$-PL at $0$ and $g(-\gamma) > 0$, we obtain $0 < g(-\gamma)/g(0) \le 1 - \gamma q$, and squaring gives $f(-\gamma)/f(0) \le (1 - \gamma q)^2$. $\square$

**Strategic Consequence**: Do **NOT** waste compute searching for counterexamples in $d = 1$. Any separation $\rho_{\mathrm{PL}}(\gamma, q) > \max\{1 - \gamma q, \gamma - 1\}^2$ **must occur in dimension $d \ge 2$** and must exploit orthogonal rotation of $\nabla f(x_0 - s g_0)$ away from $e_1$ so that the directional derivative $\langle \nabla f(x_0 - s g_0), e_1 \rangle$ flips sign while $f(x_0 - s g_0) > 0$ and $\|\nabla f(x_0 - s g_0)\|_2^2 \ge 2q f(x_0 - s g_0)$.

---

## 3. Dual-Track Execution Architecture

### Track A: Proof / Upper Bound & Exact Characterization
- **Track A Hypothesis**:
  - *Primary (A1)*: $\rho_{\mathrm{PL}}(\gamma, q) = \max\{1 - \gamma q,\, \gamma - 1\}^2$ holds for all $d \ge 1$ and all $(q, \gamma) \in (0, 1) \times (1, 2 - q)$, and can be proved by combining multi-point/continuous-trajectory applications of the Cortild–Ketels normalized gradient-ascent two-point PL inequality (Lemma 2.1) with exact $\mathcal{F}_{-1,1}$ nonconvex smoothness interpolation (retaining the dropped quadratic residuals $-\frac{\gamma - 1}{4}\|\nabla f(z)\|_2^2$ and $-\frac{1}{4}\|(\gamma - 1)g_0 + \nabla f(x_1) - \nabla f(z)\|_2^2$, optimizing intermediate points $x_s = x_0 - s g_0$ and/or coupling gradient-flow paths from $x_0$, $x_s$, and $x_1$).
  - *Contingency (A2 — activated immediately if Track B discovers a verified $d \ge 2$ counterexample)*: Determine the exact closed-form $\Phi(\gamma, q) > \max\{1 - \gamma q,\, \gamma - 1\}^2$ on the separation region (and $\max\{1 - \gamma q,\, \gamma - 1\}^2$ elsewhere) via a tight strengthened multi-point PEP / Lyapunov / optimal-control upper bound matching Track B's analytic extremizer family everywhere on $(0, 1) \times (1, 2 - q)$.
- **Concrete Track A Tactics (Remote Compute)**:
  1. Formulate and solve strengthened finite-point QCQP / SDP relaxations (on remote Python via `scipy`/`torch`/custom interior-point or primal-dual solvers, noting `cvxpy` is not installed) combining exact $\mathcal{F}_{-1,1}$ pairwise smoothness on $\{x_0, x_{s_1}, \dots, x_{s_m}, x_1, x^*\}$ with Cortild–Ketels Lemma 2.1 across all ordered pairs $(x_i, x_j)$ and auxiliary ascent/descent trajectory points.
  2. Test specifically how far the sharpened 3-point inequality on $\{x_0, x_s, x_1\}$ (with both quadratic residuals retained and free $s \in (0, \gamma)$) pushes the upper bound below $1 - \gamma q(3 - \gamma - q)$, especially at $(q, \gamma) = (1/2, 4/3)$ and along the cusp $\gamma = 2/(1 + q)$.
  3. Extract symbolic closed-form dual multipliers / SOS / algebraic inequalities (`sympy`), then certify all resulting polynomial/algebraic inequalities over $(q, \gamma) \in (0, 1) \times (1, 2 - q)$ under **Tier 1 Dual-Stack Zero-Float CAP**.

### Track B: Counterexample / Extremizer Search & Tightness Construction ($d \ge 2$)
- **Track B Hypothesis**:
  - *Primary (B1)*: On a nonempty subset of $(0, 1) \times (1, 2 - q)$ (centered near the cusp $\gamma = \frac{2}{1 + q}$, where $\max\{1 - \gamma q, \gamma - 1\}^2$ attains its minimum $\left(\frac{1 - q}{1 + q}\right)^2$), there exists a genuinely multidimensional ($d \ge 2$) nonconvex $f \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^d)$ whose gradient $\nabla f(x_0 - s g_0)$ rotates smoothly into orthogonal directions (via local negative curvature in the orthogonal coordinate, e.g., curved valley / saddle-flank / nonlinear least-squares $f(x) = \frac{1}{2}\|\phi(x)\|_2^2$) so that $f(x_0 - \gamma \nabla f(x_0)) / f(x_0) > \max\{1 - \gamma q,\, \gamma - 1\}^2$.
  - *Tightness Construction Mandate*: If B1 is confirmed, lift the discovered numerical extremizer to a clean, closed-form analytic family $f_{\gamma, q} \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^d)$ (or explicit limit sequence $\{f_k\}$) achieving the exact upper bound $\Phi(\gamma, q)$ across all $(q, \gamma) \in (0, 1) \times (1, 2 - q)$, with rigorous global verification of $\inf f = 0$, $\|\nabla^2 f\|_{\mathrm{op}} \le 1$, and $\|\nabla f\|_2^2 \ge 2q f$. If B1 is falsified (A1 holds), tightness is already closed by the explicit 1D quadratics $f_1(x) = \frac{q}{2}x^2$ and $f_2(x) = \frac{1}{2}x^2$.
- **Concrete Track B Tactics (Remote Compute — Strictly $d \ge 2$!)**:
  1. **Nonlinear Least-Squares Ansatz** ($d = 2$ and $d = 3$): Parameterize $f(x) = \frac{1}{2}\|\phi(x)\|_2^2$ on $\mathbb{R}^2$ (following Boumal–Criscitiello–Rebjock 2026, `arXiv:2604.07972`) with $\phi(x) = A x + \psi(x)$ where $\psi$ is smooth, localized (polynomial/Gaussian/rational/radial/smooth-MLP), and $A$ ensures global quadratic behavior at infinity. Optimize on the remote NVIDIA L40 GPUs (`torch`) to maximize $f(x_1)/f(x_0)$ subject to dense + adversarial-max-violation penalties on $\lambda_{\max}(\nabla^2 f(x)) \le 1$, $\lambda_{\min}(\nabla^2 f(x)) \ge -1$, and $\|\nabla f(x)\|_2^2 - 2q f(x) \ge 0$ across $\mathbb{R}^2$!
  2. **Direct 2D Grid / B-Spline / Fourier-Quadratic Optimization**: Parameterize $f(x, y) = \frac{1}{2} Q(x, y) + u(x, y)$ directly on a fine 2D mesh/spline basis with exact analytical derivatives and Hessian eigenvalues, targeting $(q, \gamma) = (1/2, 4/3)$ and $(q, \gamma) = (1/4, 8/5)$ first. Also test **convex** $q$-PL functions in $d = 2$ (adding $\lambda_{\min}(\nabla^2 f) \ge 0$) as a diagnostic slice to separate nonconvexity from multidimensionality.
  3. **Finite-Point Interpolability Probe**: Whenever Track A's strengthened multi-point SDP/QCQP stabilizes strictly above $\max\{1 - \gamma q, \gamma - 1\}^2$, extract the optimal rank-2/rank-3 point configuration $\{(x_i, f_i, g_i)\}$ and test whether it extends to a global $f \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^2)$ (using the smooth nonconvex envelope / inf-sup convolution or fitting $\phi$ to match the point cloud).

---

## 4. Known Barriers & Anti-Trap Guardrails

1. **No Standard PEP-SDP Illusion**: Pairwise $\mathcal{F}_{-1,1}$ + pointwise PL SDPs are provably loose (Hong & Ling, `arXiv:2611.06713`). Any upper-bound SDP/QCQP MUST incorporate non-local PL consequences (Cortild–Ketels Lemma 2.1, gradient-flow/error-bound inequalities, or continuous trajectory differential inequalities).
2. **No 1D Counterexample Trap**: By Proposition 2.3, $d = 1$ can NEVER beat $\max\{1 - \gamma q, \gamma - 1\}^2$. All counterexample exploration MUST use $d \ge 2$ (with $d = 2$ as primary, and $d = 3$ checked if $d = 2$ shows geometric rigidity).
3. **No Local-Only Feasibility Trap for Counterexamples**: A curve $(f(s), g_x(s), g_y(s))$ along the 1D segment $x(s) = x_0 - s e_1$ that satisfies $\|g'(s)\|_2 \le 1$ and $\|g(s)\|_2^2 \ge 2q f(s)$ CAN easily exceed $\max\{1 - \gamma q, \gamma - 1\}^2$ (for example, $g_x(s) = 1 - 0.7 s$, $g_y(s) = \sqrt{0.51} s$ at $q = 1/2, \gamma = 4/3$ achieves ratio $\approx 0.242 > 1/9$!), **yet** a constant Hessian realizing that curve has eigenvalues $\pm 1$ and is unbounded below! Therefore, every Track B candidate MUST enforce **global** $1$-smoothness, **global** $q$-PL, and **global** nonnegativity $\inf_{x \in \mathbb{R}^d} f(x) = 0$ on ALL of $\mathbb{R}^d$—not merely along the GD line segment!
4. **Tier 1 Zero-Float Certification Standard**: All final numerical/polynomial certificates (whether certifying an upper-bound polynomial/algebraic inequality over $(0, 1) \times (1, 2 - q)$, or certifying global smoothness + global PL + strict separation of an explicit counterexample) MUST be verified with zero IEEE-754 float trust by two independent stacks: Stack A (`fractions.Fraction` exact rational arithmetic / rational Sturm sequences) and Stack B (independent high-precision directed-rounding `decimal.Decimal` outward interval arithmetic).
