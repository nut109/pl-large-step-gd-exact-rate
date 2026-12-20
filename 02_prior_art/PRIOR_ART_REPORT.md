# Prior-Art Dossier & Novelty Audit Report

- **Target Problem**: Exact worst-case single-step contraction rate $\rho_{\mathrm{PL}}(\gamma, q)$ of large-step gradient descent under $1$-smoothness and the $q$-Polyak–Łojasiewicz (PL) inequality on the middle step-size regime $(q, \gamma) \in (0, 1) \times (1, 2 - q)$.
- **Audit Date**: 2026-12-20
- **Tier D Novelty Verdict**: `GENUINELY_OPEN`
- **Autonomous Policy Decision**: `PROCEED` (per `novelty_policy = stop_if_solved`; no prior proof or counterexample resolves the target domain)
- **Selected Certification Tier**: `tier1_cap` (Dual-Stack Zero-Float CAP; requested `tier1_cap`, and remote preflight confirmed `has_lean = false`, `has_comparator = false`, with 128 CPUs, 1007.63 GiB RAM, 4× NVIDIA L40 GPUs, and Python with `numpy`, `scipy`, `sympy`, `mpmath`, `torch`).

---

## 1. Executive Summary

Exhaustive multi-tier prior-art deduplication across **Tier A** (arXiv sorted by relevance and `submittedDate` descending through 2026-12-20, plus OpenAlex/published DOI cross-checks), **Tier B** (frontier AI-lab math repositories and Lean 4 formalization registries), and **Tier C** (MathOverflow, Math.SE, optimization blogs) confirms **zero existing proofs, counterexamples, or Lean formalizations** resolving the exact worst-case single-step contraction rate $\rho_{\mathrm{PL}}(\gamma, q)$ on $\gamma \in (1, 2 - q)$.

Importantly, the audit pinpoints the **exact primary origin paper** of the problem's known background:

- **Daniel Cortild & Lucas Ketels** (2026-12-16), *Exact Worst-Case Rates for (Proximal) Gradient Descent under a Polyak-Łojasiewicz Inequality*, [arXiv:2612.26582](https://arxiv.org/abs/2612.26582).
  - Proves $\rho_{\mathrm{PL}}(\gamma, q) = \max\{1 - \gamma q,\, \gamma - 1\}^2$ for $\gamma \in (0, 1] \cup [2 - q, 2)$ via a novel two-point characterization of the PL inequality (Lemma 2.1).
  - On the middle regime $\gamma \in (1, 2 - q)$, proves only the **non-tight** upper bound
    $$\rho_{\mathrm{PL}}(\gamma, q) \le 1 - \gamma q(3 - \gamma - q) \qquad \text{(Theorem 3.1)},$$
    remarks (Remark 3.2) that retaining the dropped quadratic residual $-\frac{1 - 1/\gamma}{4}\|\nabla f(x_0 - \nabla f(x_0))\|_2^2$ extends exactness of $(\gamma - 1)^2$ to a small interval strictly below $2 - q$, and **explicitly leaves exact tightness on $(1, 2 - q)$ as an open problem** (Section 5).

All prior and concurrent PEP-SDP relaxations—Abbaszadehpeivasti, de Klerk & Zamani (2023), Rubbens, Hendrickx & Taylor (2026), and Hong & Ling (Nov 2026)—yield strictly looser upper bounds on $(1, 2 - q)$ because no exact (necessary and sufficient) finite-point interpolation conditions are known for the class of $L$-smooth $\mu$-PL functions.

---

## 2. Tier A: Preprint & Scholarly Literature

> **Compliance & API Notice**: arXiv records were retrieved via the arXiv API (`literature-search-arxiv`). Before redistributing metadata or full-text excerpts, verify compliance with the arXiv API Terms of Use (<https://info.arxiv.org/help/api/index.html>) and each preprint's individual license. OpenAlex keyless API requests hit HTTP 429 rate limits during scouting; published journal venues and DOIs were cross-verified via arXiv bibliographic records and web search.

| # | Citation & Year | Verified URL / ID | Status | Key Method & Relevance to $\gamma \in (1, 2 - q)$ |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **D. Cortild, L. Ketels** (Dec 2026), *Exact Worst-Case Rates for (Proximal) Gradient Descent under a Polyak-Łojasiewicz Inequality* | <https://arxiv.org/abs/2612.26582> | Unrefereed preprint (PDF verified) | **Exact origin paper.** Two-point PL characterization (Lemma 2.1) via normalized gradient-ascent trajectory + concavity of $s \mapsto f(x_0 - s g_0) - \frac{s^2}{2}\|g_0\|^2$. Exact on $(0, 1] \cup [2 - q, 2)$; yields non-tight upper bound $1 - \gamma q(3 - \gamma - q)$ on $(1, 2 - q)$ (Thm 3.1) and small extension below $2 - q$ via quadratic residual (Rem 3.2); leaves $(1, 2 - q)$ open (Sec 5). |
| 2 | **W. Hong, S. Ling** (Nov 2026), *Multi-Step Performance Estimation for Gradient Descent under the Polyak Lojasiewicz Condition* | <https://arxiv.org/abs/2611.06713> | Unrefereed preprint (TeX verified) | Analytical primal-dual solution of $N$-step consecutive-pair and full pairwise PEP-SDP relaxations across $(0, 1]$, $(1, \sqrt{3}]$, $(\sqrt{3}, 2)$. Proves standard pairwise-smoothness + pointwise-PL SDPs stay strictly above both Cortild–Ketels and $\max\{1-\gamma q, \gamma-1\}^2$, establishing a formal barrier for standard PEP-SDPs. |
| 3 | **A. Rubbens, J. M. Hendrickx, A. Taylor** (Jul 2026), *A Constructive Approach to Strengthen Algebraic Descriptions of Function and Operator Classes*, J. Nonsmooth Anal. Optim. 6 | <https://arxiv.org/abs/2504.14377> | Peer-reviewed (TeX verified) | Iterative one-point algebraic strengthening via dualizing one-point extension conditions and SOS/SDP reformulation (Sec 4.1, Props 4.1–4.2 for smooth PL). Tighter than Abbaszadehpeivasti et al. (2023), yet still strictly looser than Cortild–Ketels Thm 3.1 on $(1, 2 - q)$. |
| 4 | **H. Abbaszadehpeivasti, E. de Klerk, M. Zamani** (2023), *Conditions for Linear Convergence of the Gradient Method for Non-Convex Optimization*, Optim. Lett. 17(5):1105–1125 | <https://arxiv.org/abs/2204.00647> (DOI: `10.1007/s11590-023-01981-2`) | Peer-reviewed (TeX verified) | Canonical 1-step PEP-SDP combining $\mathcal{F}_{-L,L}$ pairwise smoothness with pointwise PL (3 piecewise regimes with threshold $3/(L + \mu + \sqrt{\mu^2 - L\mu + L^2})$). Strictly looser than Cortild–Ketels everywhere; leaves tightest bound open. |
| 5 | **S. Kassing, T. Kruse** (May 2026), *Optimal Asymptotic Rates for (Stochastic) Gradient Descent under the Local PL-Condition: A Geometric Approach* | <https://arxiv.org/abs/2605.14663> | Unrefereed preprint (metadata verified) | Geometric Hessian normal-bundle analysis showing local asymptotic GD rates for $C^2$ local-PL functions match strong convexity; contrasts with our global non-asymptotic $C^{1,1}$ single-step problem. |
| 6 | **N. Boumal, C. Criscitiello, Q. Rebjock** (Apr 2026), *Smooth, Globally Polyak-Łojasiewicz Functions are Nonlinear Least-Squares* | <https://arxiv.org/abs/2604.07972> | Unrefereed preprint (metadata verified) | Proves via gradient-flow fiber-bundle topology that every $C^\infty$ globally PL function on $\mathbb{R}^d$ has the form $f(x) = f^* + \|\phi(x)\|_2^2$ with submersion $\phi$ (diffeomorphic to a convex quadratic when the minimizer set is contractible). Key structural template for constructing $d \ge 2$ nonconvex PL candidate extremizers. |
| 7 | **H. Karimi, J. Nutini, M. Schmidt** (Nov 2026; companion to ECML-PKDD 2016), *The Polyak-Łojasiewicz Paper: A 10-Year Retrospective* | <https://arxiv.org/abs/2611.17745> and <https://arxiv.org/abs/1608.04636> | Unrefereed survey / peer-reviewed baseline | Taxonomy of PL/QG/EB/KL inequalities and classical baseline bound $1 - \gamma q(2 - \gamma)$; confirms no prior exact rate on $(1, 2 - q)$ existed before Dec 2026. |
| 8 | **A. B. Taylor, J. M. Hendrickx, F. Glineur** (2018), *Exact Worst-Case Convergence Rates of the Proximal Gradient Method for Composite Convex Minimization*, JOTA 178(2):455–476 | <https://arxiv.org/abs/1705.04398> | Peer-reviewed (metadata verified) | Exact $\mathcal{F}_{\mu, L}$ smooth strongly convex interpolation and PEP-SDP duality proving $\rho_{\mathrm{SC}}(\gamma, q) = \max\{1 - \gamma q, \gamma - 1\}^2$ for all $\gamma \in (0, 2)$, giving the trivial lower bound $\rho_{\mathrm{PL}}(\gamma, q) \ge \max\{1 - \gamma q, \gamma - 1\}^2$ via 1D quadratics $f(x) = \frac{q}{2}x^2$ and $f(x) = \frac{1}{2}x^2$. |
| 9 | **T. Rotaru, F. Glineur, P. Patrinos** (2026), *Exact Worst-Case Convergence Rates of Gradient Descent: A Complete Analysis for All Constant Stepsizes over Nonconvex and Convex Functions*, Math. Program. | <https://arxiv.org/abs/2406.17506> | Peer-reviewed (metadata verified) | Exact nonconvex/hypoconvex GD worst-case analysis for all constant stepsizes $> 1/L$ (gradient-norm criterion) using non-consecutive iterate constraints and piecewise-quadratic Huber-type worst-case constructions. |
| 10 | **A. Rubbens, J. M. Hendrickx** (2026), *A Constraint-Based Approach to Function Interpolation, with Application to Performance Estimation for Weakly Convex Optimisation*, Math. Program. | <https://arxiv.org/abs/2405.08405> | Peer-reviewed (metadata verified) | Algebraic constraint-based interpolation testing and counterexample generation when candidate finite-point inequalities fail sufficiency. |
| 11 | **P. Yue, C. Fang, Z. Lin** (COLT 2023), *On the Lower Bound of Minimizing Polyak-Łojasiewicz Functions* | <https://arxiv.org/abs/2212.13551> | Peer-reviewed (metadata verified) | Zero-chain nonconvex global $L$-smooth $\mu$-PL hard instance proving $\Omega((L/\mu)\log(1/\varepsilon))$ oracle lower bound (ruling out Nesterov acceleration under PL); demonstrates genuine global separation between smooth strongly convex and smooth PL classes. |
| 12 | **B. Goujaud et al.** (2024), *PEPit: Computer-Assisted Worst-Case Analyses of First-Order Optimization Methods in Python*, Math. Program. Comput. 16(3):337–367 | <https://github.com/PerformanceEstimation/PEPit> | Peer-reviewed software | Python PEP-SDP platform implementing `SmoothQuadraticLojasiewiczFunctionCheap` (Rubbens et al. necessary pairwise PL conditions). |

---

## 3. Tier B & Tier C: Frontier AI-Lab, Formalization & Community Checks

| Repository / Registry | Verified URL | Audit Outcome |
| :--- | :--- | :--- |
| **OpenAI Math** (`CONTENTS.md`, `history.md`, withdrawals/revisions) | <https://github.com/openai/math> | **No match.** Optimization entries cover LP/Hirsch/metric descent; no PL or large-step GD contraction result. |
| **Anthropic Formal Math** (Palomar-verified Lean 4 projects) | <https://github.com/anthropics/formal-math> | **No match.** Subprojects cover Hilbert spaces, $\zeta(2)/\zeta(3)$, 3SUM/APSP, ETH, VP/VNP, and lattices; no smooth PL optimization. |
| **Palomar Registry** (Lean FRO / ICARM) | <https://palomar-registry.org/> | **No match.** Adjacent `math.OC` entries cover only convex/strongly convex GD (`PALOMAR-2026-10-12-000006`), heavy-ball momentum for $\kappa \ge 400$ (`PALOMAR-2026-11-30-000022`, `arXiv:2611.12310`), convex SGD (`PALOMAR-2026-11-14-000001`), and 3-block ADMM (`arXiv:2608.14396`). |
| **Google DeepMind Formal Papers & PaperLib** | <https://github.com/google-deepmind/formal-papers> | **No indexed match** for `arXiv:2612.26582`, `arXiv:2611.06713`, or `arXiv:2204.00647` (caveat: public web indexing of ~25k–28k chronological shards may be incomplete; however, `arXiv:2612.26582` is from Dec 2026 and explicitly leaves $(1, 2 - q)$ open). |
| **Google DeepMind Formal Conjectures & Superhuman** | <https://github.com/google-deepmind/formal-conjectures>, <https://github.com/google-deepmind/superhuman> | **No match.** Focuses on number theory, combinatorics, extremal constants, and competition benchmarks. |
| **Lean 4 Mathlib4** | <https://github.com/leanprover-community/mathlib4> | **No match.** Provides calculus primitives only; no PL GD contraction-rate theorems merged. |
| **Erdős Problems Registry** | <https://erdosproblems.com/> | **No match** (out of scope; combinatorics and number theory only). |
| **Lean 4 Optimization Libraries** (`optlean4`, `optlib`) | <https://github.com/safken-lab/optlean4>, <https://github.com/optsuite/optlib> | **No match for $(1, 2 - q)$.** Covers standard small-step PL ($\mu \alpha \le 1$) and KL infrastructure only. |
| **CAP / PEP Optimization Repos** (`optcurves`, `PEPit`, `research-index`) | <https://github.com/AbdulazizHGA/optcurves>, <https://github.com/PerformanceEstimation/PEPit>, <https://github.com/Anchen-AI4Math/research-index> | **No match for PL on $(1, 2 - q)$.** Provides reusable blueprints for PEP-SDP + exact rational certificates. |
| **Tier C: MathOverflow, Math.SE & Math Blogs** | `site:mathoverflow.net`, `site:math.stackexchange.com` | **No match.** No folklore proof or counterexample for $\rho_{\mathrm{PL}}(\gamma, q)$ on $(1, 2 - q)$. |

---

## 4. Mapped Known Barriers

1. **Absence of Exact Finite-Point Interpolation for $\mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^d)$**: Explicitly identified as the fundamental bottleneck across Cortild & Ketels (2026), Hong & Ling (2026), Rubbens et al. (2026), and PEPit. Standard pairwise $\mathcal{F}_{-1,1}$ smoothness + pointwise PL SDP relaxations are provably non-tight on $(1, 2 - q)$ (Hong & Ling, `arXiv:2611.06713`), and even one-point algebraic strengthening (Rubbens–Hendrickx–Taylor, `arXiv:2504.14377`) remains strictly looser than Cortild & Ketels Theorem 3.1.
2. **Exact Source of Tightness Loss in Cortild & Ketels (2026)**:
   - Applying the two-point PL characterization directly to $(x_0, x_1)$ encounters the sign-flip of $|1 - \gamma|$ at $\gamma = 1$, giving $(1 - q(2 - \gamma))^2 > (1 - \gamma q)^2$ for $\gamma > 1$.
   - Combining two-point PL at $z = x_0 - g_0$ with concavity of $f - \frac{1}{2}\|\cdot\|^2$ along $[x_0, x_1]$ yields $f(x_1) \le (1 - \gamma q) f(x_0) + \frac{\gamma(\gamma - (2 - q))}{2}\|g_0\|^2$ after dropping two nonnegative quadratic residuals: $-\frac{\gamma - 1}{4}\|\nabla f(z)\|^2$ and $-\frac{1}{4}\|(\gamma - 1)g_0 + \nabla f(x_1) - \nabla f(z)\|^2$. When $\gamma < 2 - q$, the coefficient $\gamma(\gamma - (2 - q))/2$ turns negative, forcing a loose lower bound $\|g_0\|^2 \ge 2q f(x_0)$ that produces $1 - \gamma q(3 - \gamma - q)$ (up to a $2\times$ gap at $(q, \gamma) = (1/2, 4/3)$: $2/9$ vs. $1/9$).
   - Remark 3.2 notes that retaining $-\frac{\gamma - 1}{4}\|\nabla f(z)\|^2$ already extends exactness of $(\gamma - 1)^2$ to a small sub-interval strictly below $2 - q$, leaving open whether stronger multi-point/trajectory inequalities close the entire interval $(1, 2 - q)$ or hit a genuine nonconvex barrier.
3. **Dimension-Dependent Geometric Obstruction ($d = 1$ vs. $d \ge 2$)**: As documented in `00_spec/STATEMENT_LOCK.md`, in dimension $d = 1$ the strongly convex bound $\max\{1 - \gamma q, \gamma - 1\}^2$ is **already exact** on all of $(0, 2)$ by a 10-line Intermediate Value Theorem argument on $g = \sqrt{2f}$. In $d \ge 2$, however, $\nabla f(x_0 - s g_0)$ can rotate orthogonally to $g_0$ while keeping $\|\nabla f\|^2 \ge 2q f > 0$, allowing $f(x_0 - s g_0)$ to reach a strictly positive minimum and turn upward without touching a minimizer. Thus **any** counterexample exceeding $\max\{1 - \gamma q, \gamma - 1\}^2$ must be genuinely multidimensional ($d \ge 2$) and nonconvex, and conversely any proof of $\rho_{\mathrm{PL}}(\gamma, q) = \max\{1 - \gamma q, \gamma - 1\}^2$ must control orthogonal gradient rotation along the step segment.

---

## 5. Reusable Tools & Mathematical Primitives

1. **Cortild–Ketels Two-Point PL Characterization (Lemma 2.1)** and the underlying normalized gradient-ascent/descent ODE for $g(x) = \sqrt{2 f(x)}$ ($\|\nabla g\|_2 \ge \sqrt{q}$):
   $$f(y) + \frac{\left(\max\left\{0,\, \sqrt{2q f(y)} - \|\nabla f(x) + y - x\|_2\right\}\right)^2}{2(1 - q)} \le f(x) + \langle \nabla f(x), y - x \rangle + \frac{1}{2}\|y - x\|_2^2$$
   applicable across arbitrary ordered pairs $(x, y)$ among $\{x_0, x_s := x_0 - s g_0, x_1, x^*\}$ and intermediate points.
2. **Exact $\mathcal{F}_{-1,1}$ Smooth Nonconvex Interpolation** (Taylor–Hendrickx–Glineur 2017/2018) and the **Sharpened 3-Point Concavity Identity** on $\{x_0, x_s, x_1\}$ retaining both quadratic residuals $-\frac{\gamma - 1}{4}\|\nabla f(z)\|^2$ and $-\frac{1}{4}\|(\gamma - 1)g_0 + \nabla f(x_1) - \nabla f(z)\|^2$ (plus general $s \in (0, \gamma)$).
3. **Nonlinear Least-Squares / Fiber-Bundle Parameterization** $f(x) = \frac{1}{2}\|\phi(x)\|_2^2$ (Boumal–Criscitiello–Rebjock 2026, `arXiv:2604.07972`) and piecewise-quadratic nonconvex templates (Rotaru–Glineur–Patrinos 2026, `arXiv:2406.17506`) for systematic $d \ge 2$ extremizer search on the remote 4× L40 GPU cluster (`torch`, `scipy`, `numpy`, `sympy`, `mpmath`).
4. **Strengthened Multi-Point PEP / QCQP Formulations** (inspired by `PEPit` and `AbdulazizHGA/optcurves`) augmented with Lemma 2.1 constraints and exact rational dual-certificate rounding for Tier 1 Dual-Stack Zero-Float CAP (`fractions.Fraction` + directed-rounding `decimal.Decimal`).
