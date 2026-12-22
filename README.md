# Exact Multidimensional Single-Step Contraction of Large-Step Gradient Descent under the Polyak–Łojasiewicz Condition

## Overview & Verification Status

This package contains the self-contained mathematical manuscript (`paper/main.tex`), exact-arithmetic (no floating point) cross-check artifacts from four standalone pure-Python verifiers in two separately written stacks (`code/certify_exact.py`, `code/certify_exact_ext.py`, `code/verify_cross_check.py`, `code/verify_cross_check_ext.py`, and verbatim provenance logs `logs/certify_exact.log`, `logs/certify_exact_ext.log`, `logs/verify_cross_check.log`, `logs/verify_cross_check_ext.log`), six add-on verifiers written after an external review (see *Add-on verifiers* below), a small Lean 4 development (`lean/`), and the research trail (`HISTORY.md`), addressing the open problem posed by **Cortild & Ketels (2026)** (`arXiv:2612.26582`, Section 5): determining the exact worst-case single-step contraction factor

$$\rho_{\mathrm{PL}}(\gamma, q) := \sup\left\{ \frac{f\big(x_0 - \gamma \nabla f(x_0)\big)}{f(x_0)} \;\middle|\; d \ge 1,\; f \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^d),\; x_0 \in \mathbb{R}^d,\; f(x_0) > 0 \right\}$$

for globally $1$-smooth, globally $q$-PL functions ($\inf f = 0$) and its convex subclass $\mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R}^d)$ across all dimensions $d \ge 1$ and step sizes $\gamma \in (0, 2)$ (resolving the open intermediate regime $(q, \gamma) \in (0, 1) \times (1, 2 - q)$).

> **Mathematical Scope Note (`MAIN` and `L1`–`L8`: analytic proofs, partial machine checks)**
> - **Status of `L1`–`L8` and `MAIN`**: Theorem 1.1 (`MAIN`) and all eight lemmas (**`L1`–`L8`**) are individually proved analytically in `paper/main.tex`, adversarially audited, and cross-checked — see *Verification scope and known limitations* below for exactly what is and is not machine-checked — with zero IEEE-754 floating-point arithmetic by four standalone pure-Python verifiers (**Stack A Core**: 31/31 checks passed; **Stack A Ext**: 7/7 checks passed; **Stack B Core**: 5/5 suites passed, 0 failures; **Stack B Ext**: 4/4 suites passed, 0 failures, `6,717,363` `check()` calls, mostly arithmetic guards). Together, the analytic proofs establish:
>   1. **Exact Moreau–Involute Reduction, $d = 2$ Attainment, & Envelope-Theorem Characterization (`L1`–`L4`, `MAIN`)**: For every $(q, \gamma) \in (0, 1) \times (1, 2 - q)$ and all $d \ge 2$ (upper bound for all $d \ge 1$), $\rho_{\mathrm{PL}}(\gamma, q) = \Phi(\gamma, q) := \max_{L \in [0, 1/\tilde{q}]} E_{\mathrm{exact}}(\gamma, q, L)/(\frac{1}{2} + \frac{\tilde{q}}{2} L^2)$ ($\tilde{q} = q/(1-q)$), attained identically by an explicit closed-form $f \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^2)$. The ratio $R(\gamma, q, \cdot)$ lies in $C^1([0, 1/\tilde{q}])$ across Branch-A/Branch-B interfaces with an exact Envelope-Theorem stationary system $\partial_L R = 0$.
>   2. **Exact Phase Boundaries, Global Falsification, & Sharp Dimension Threshold $d = 2$ (`L5`–`L6`, `MAIN`)**: With $1 < \frac{2}{1+q} < \gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q) < \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q) < 2 - q$, $\rho_{\mathrm{PL}}(\gamma, q) = (1 - \gamma q)^2$ on Phase I $(0, 1]$ and $(\gamma - 1)^2$ on Phase III $[\gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q), 2)$ ($\rho_{\mathrm{PL}}^{\mathrm{cvx}} = (\gamma - 1)^2$ on $[\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q), 2)$); the 1D quadratic rate fails strictly across all of Phase II $(1, \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q))$ in $d \ge 2$ while holding identically in $d = 1$ on all of $(0, 1) \times (0, 2)$; and strict nonconvex-vs-convex separation holds on $[\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q), \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q))$.
>   3. **Complete Convex $q$-PL Characterization (`L7`)**: For all $(q, \gamma) \in (0, 1) \times (1, 2 - q)$ and $d \ge 2$ (upper bound for all $d \ge 1$), $\rho_{\mathrm{PL}}^{\mathrm{cvx}}(\gamma, q) = \Phi^{\mathrm{CVX}}(\gamma, q)$, attained in $d = 2$ by an explicit `PureArc` + `ArcPlusRay` convex Moreau extremizer family, with strict separation $\rho_{\mathrm{PL}}^{\mathrm{cvx}}(\gamma, q) > \max\{1 - \gamma q, \gamma - 1\}^2$ across all of $(1, \gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q))$.
>   4. **Exact Optimal Stepsizes, Universal Speed Limits, & Regime-Split Identity (`L8`)**: Closed-form optimal convex stepsize $\gamma_{\mathrm{CVX}}^*(q) = 1 + \frac{1-q}{2q}\cos(2\alpha^*(q))$ attaining $\min_{\gamma \in (0, 2)} \rho_{\mathrm{PL}}^{\mathrm{cvx}}(\gamma, q) = \tan^2\alpha^*(q)$ ($\frac{\pi}{4} - \alpha^* = \tilde{q}\tan\alpha^*$, $c_{\mathrm{CVX}} = 4$); universal nonconvex $q \to 0^+$ speed limit $c_{\mathrm{NCVX}} \in [2.8586675073, 2.8586675074] < 4$ with $\gamma_{\mathrm{NCVX}}^*(0^+) = u^* - 1 \in [1.8439837761, 1.8439837762] < 2$ and strongly-convex cusp slope $8/3 < c_{\mathrm{NCVX}}$; universal well-conditioned $q = 1 - \varepsilon \to 1^-$ multiplier $\pi^2/4$ for both classes; and the exact regime-split / $L$-detachment identity $\gamma_{\mathrm{detach}}(q) \equiv \gamma_{\mathrm{split}}(q)$ with strict Branch-B monotonicity.
> - **Algebraic vs. Transcendental Scope Note**: Whereas Phases I and III admit exact elementary quadratic formulas, on Phase II $\Phi(\gamma, q)$ is characterized by the exact compact 1D variational formula and $C^1$ Envelope-Theorem system $\partial_L R = 0$ (which reduces completely to coupled Chebyshev-radical algebraic equations on dense rational-frequency slices $\omega_q = \sqrt{(1+q)/(2q)} \in \mathbb{Q}_{>1}$—explicitly rational in $\gamma$ on Type I for $q \in \{1/7, 1/17\}$—and to coupled transcendental equations mixing incommensurable circular frequencies for irrational $\omega_q$). No root-free elementary closed form in $(\gamma, q)$ is claimed on Phase II.

---

## Theorem-to-Artifact Verification Map

All SHA-256 digests, check counts, and runtimes below are those of the logs in `logs/` (Stack A logs from macOS `arm64`, Python `3.12.7`; updated Stack B and add-on logs from Linux `x86_64`, Python `3.12.4`; `Script` and `Host` header lines are redacted). All numerical output is identical across platforms; runtimes are machine-dependent.

### Provenance of All Four Verification Stacks

| Stack | Script Path | SHA-256 | Backend & Trust Base | Result & Runtime | Provenance Log |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stack A Core** | `code/certify_exact.py` | `c4da8dfd8eaa995fcbc3b5e905f1268f54bddb380831b8c5ced55d0db707a7a7` | Pure Python 3.12+ stdlib (`int`, `fractions.Fraction`, `math.isqrt`, `math.gcd`, exact $\mathbb{Q}[x_1,\dots,x_k]$ algebra, square-free rational Sturm sequences, outward dyadic `QInterval`); startup AST audit: 0 float literals, 0 `float()`, 0 `decimal`, 0 third-party packages. | **31/31 PASSED** (`rc=0`, `50.360s`, `2026-12-20T15:34:06Z`) | `logs/certify_exact.log` |
| **Stack A Ext** | `code/certify_exact_ext.py` | `d90f4e14e745aa432fb602fe222dd1b11042e114928e19f7164654c83636a980` | Same pure-`Fraction`/`isqrt`/`QInterval` stdlib backend plus static AST auditing of all non-int `Div` ops (65 audited, 0 `int/int` float coercions, 0 negative powers), certifying L7 algebra/witnesses, $q = 1/4$ NCVX gap witness, 5 L8 algebraic suites, and 17 outward `QInterval` constants ($w < 10^{-12}$). | **7/7 PASSED** (`rc=0`, `1.653s`, `2026-12-20T15:34:57Z`) | `logs/certify_exact_ext.log` |
| **Stack B Core** | `code/verify_cross_check.py` | `8ab719e738e5d679717042590372a54f543620f13c92cb31f2767220e2921a99` | Separately written pure Python 3.12+ `decimal.Decimal` (85-digit `ROUND_FLOOR`/`ROUND_CEILING` `DInterval`); startup AST audit: 0 float literals, 0 `float()`, 0 `math`/`fractions`/external libs; active global default-context traps (`Inexact`, `Rounded`, `InvalidOperation`, `DivisionByZero`, `Overflow`, `Underflow`); post-verified directed-rounding `sqrt`; endpoint-cap support for non-terminating $1/\tilde{q}$; strictly outward display formatting; Suite 0 350-digit exact `Decimal` primitive audit (`PI` width $\le 1.28 \times 10^{-82}$). | **5/5 SUITES PASSED** (`rc=0`, `0 failures`, `87.802s`) | `logs/verify_cross_check.log` |
| **Stack B Ext** | `code/verify_cross_check_ext.py` | `06e8a6cdad3113f4330e35eb3f09b9b40db575506fd0bf0383e6145bcdc40d0f` | Separately written pure 85-digit directed-rounding `Decimal` backend with Suite 0 350-digit exact `Decimal` primitive audit (`PI` width $\le 1.28 \times 10^{-82}$), certifying 3 finite-vertex $d=2$ polygon witnesses (incl. 6-stratum `ArcPlusRay` KKT), 20-dp outward L8 constants (width $\le 1.82 \times 10^{-55}$) + global convex B&B at $\gamma_{\mathrm{CVX}}^*(1/2), \gamma_{\mathrm{CVX}}^*(1/4)$, full $[0,\pi/2]$ Step A interval cover (zero excluded window), and 11 multivariate $\mathbb{Z}$-polynomial identities + exact rational formal power series. | **4/4 SUITES PASSED** (`rc=0`, `0 failures`, `6,717,363` `check()` calls, `39.349s`) | `logs/verify_cross_check_ext.log` |

### Lemma-by-Lemma Mapping

| ID | Result & Scope | Status | Manuscript Location (`paper/main.tex`) | Stack A Checks (`certify_exact*.log`) | Stack B Suites (`verify_cross_check*.log`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Audit** | Zero-float AST compliance, traps, Sturm & 350-digit `Decimal` / `QInterval` primitive self-tests | **CERTIFIED** | Section 12.1 (`\label{sec:verification-scope}`) | `ZERO_FLOAT_AST_AUDIT`, `SELF_AUDIT_STURM`, `SELF_AUDIT_QINTERVAL`, `EXT_A_ZERO_FLOAT_AST_AUDIT`, `EXT_A_STURM_QINTERVAL_SELF_AUDIT` | `Suite 0` & `EXT_B_SUITE_0_SELF_AUDIT` (350-digit primitive audit, `PI` width $\le 1.28 \times 10^{-82}$) |
| **L1** | Exact Moreau equivalence ($\mathcal{F}_q^{\mathrm{PL}}$ & $\mathcal{F}_q^{\mathrm{PL,cvx}}$) and dimension-free proximal curve reduction | **PROVED (analytic); Part (2) formally proved in Lean (general class, in every real Hilbert space); partial machine checks** | Section 2 (`\ref{lem:convex-prelims}`, `\ref{thm:L1}`) | `L1_MOREAU_ALGEBRA_AND_STURM` | Analytic proof in `01_ledger/VERIFIED_LEMMAS.md` (and adversarial audit `scripts/attack_L1_c1_r1.py`, 5/5 suites) |
| **L2** | Closed-form obstacle curve $\bar{z}(s)$, Frenet frame, curvature, unique first vertical tangent $s_{\mathrm{cut}}$, two-branch $E_{\mathrm{exact}}(\gamma, q, L)$, pre-cut ordering | **PROVED (analytic); Parts (1)–(3) formally proved in Lean (as used by `MAIN`); partial machine checks** | Section 3 (`\ref{thm:L2}`) | `L2_OBSTACLE_CURVE_ALGEBRA` | `Suite 4` (8 independent L2/L4 geometric & KKT checks incl. exact $L = 1/\tilde{q}$ endpoints) |
| **L3** | All-dimension involute reachability upper bound $f(x_1)/f(x_0) \le \Phi(\gamma, q)$ | **PROVED (analytic); Part (3) formally proved in Lean; partial machine checks** | Section 4 (`\ref{thm:L3}`) | `L3_L4_EXTREMIZER_ALGEBRA` | Analytic proof in `01_ledger/VERIFIED_LEMMAS.md` (and adversarial audit `scripts/attack_L3_c1_r1.py`, 6/6 suites) |
| **L4** | Unified 2D closed-form extremizer family $f_{q, L, u_0} \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^2)$ attaining $\Phi(\gamma, q)$ everywhere | **PROVED (analytic); Parts (1)–(3) formally proved in Lean; partial machine checks** | Section 5 (`\ref{thm:L4}`) | `L3_L4_EXTREMIZER_ALGEBRA` | `Suite 4` (independent L2/L4 geometric & KKT attainment checks incl. $L = 1/\tilde{q}$) |
| **L5** | Exact algebraic phase boundaries $\gamma_{\mathrm{crit}}^{\mathrm{CVX}} < \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}$, 5-line Phase III upper bounds, global strict separation on $(1, \gamma_{\mathrm{crit}}^{\mathrm{NCVX}})$ | **PROVED (analytic); partial machine checks** | Section 6 (`\ref{thm:L5}`) | `L5_PHASE_ORDERING_STURM`, `L5_FIVE_LINE_UPPER_BOUNDS`, `L5_C3_PERTURBATION_STURM`, `L6_PHASE_BOUNDARY_BRACKETS` | `Suite 1` (exact phase boundaries at $q = 1/2, 1/4$, integer polynomial identities + adaptive interval cover) |
| **L6** | Seven rational $d=2$ counterexamples, 11 global continuum B&B benchmarks across Phases I–III, and exactness in $d = 1$ on $(0,1)\times(0,2)$ | **PROVED (analytic); partial machine checks** | Section 7 (`\ref{thm:L6-ramp}`–`\ref{prop:1d-exact}`, Tables 3–4) | `L6_1D_EXACTNESS_ALGEBRA`, `L6_WITNESS_1`–`L6_WITNESS_7`, `L6_REGIME1_BENCHMARKS`, `L6_BENCH_R2_*`–`L6_BENCH_R3_*` | `Suite 1`, `Suite 2.1`–`2.3`, `Suite 3`, `Suite 4` |
| **L7** | Complete convex $q$-PL characterization $\rho_{\mathrm{PL}}^{\mathrm{cvx}} = \Phi^{\mathrm{CVX}}$, $d = 2$ `PureArc`+`ArcPlusRay` attainment, global strict separation on $(1, \gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q))$ | **PROVED (analytic); partial machine checks** | Section 9 (`\ref{thm:L7}`, Table 6) | `EXT_A_L7_CONVEX_ALGEBRA_STURM`, `EXT_A_L7_WITNESS_DISCREPANCY_1_2_2827_2000`, `EXT_A_L7_WITNESS_REGIME2_1_2_28_25`, `EXT_A_WITNESS_NCVX_VS_CVX_1_4_167_100` | `EXT_B_SUITE_1_L7_CONVEX_WITNESSES` (3 independent polygon witnesses), `EXT_B_SUITE_3_L7_L8_ALGEBRA` |
| **L8** | Exact convex optimal stepsize $\gamma_{\mathrm{CVX}}^*(q)$, universal nonconvex speed limit $c_{\mathrm{NCVX}} < 4$, cusp $8/3$ limit, well-conditioned $\pi^2/4$ limit, and $\gamma_{\mathrm{detach}} \equiv \gamma_{\mathrm{split}}$ | **PROVED (analytic); partial machine checks** | Section 10 (`\ref{thm:L8}`, Table 5) | `EXT_A_L8_UNIVERSAL_CONSTANTS` (17 outward `QInterval`s $< 10^{-12}$ + 5 algebraic suites) | `EXT_B_SUITE_2_L8_UNIVERSAL_CONSTANTS` (20-dp outward constants + global convex B&B at $q=1/2, 1/4$), `EXT_B_SUITE_3_L7_L8_ALGEBRA` (11 $\mathbb{Z}$-identities + exact formal power series) |
| **`MAIN`** | Synthesis: exact all-$d$ variational rate, three-phase diagram on $(0, 2)$ with continuity sandwiches, $C^1$ Envelope-Theorem system, Type I/II dichotomy, algebraic vs. transcendental reduction | **PROVED (analytic); Part (I) formally proved in Lean (with `Φ` as a supremum); partial machine checks** | Section 1 (`\ref{thm:MAIN}`) & Section 8 (`\label{sec:MAIN}`) | Synthesizes all L1–L6 checks + `EXT_A_L7_*` / `EXT_A_L8_*` | Synthesizes all Stack B Core Suites 0–4 + `EXT_B_SUITE_3_L7_L8_ALGEBRA` (incl. `MAIN` phase-boundary power series) |
| **Hilbert** | Corollary: both exact rates hold in every real Hilbert space of dimension $\ge 2$, finite or infinite | **PROVED (analytic); general class, $\gamma \in (1, 2-q)$, formally proved in Lean (with `Φ` as a supremum)** | Section 11 (`\ref{cor:hilbert}`) | none (no formula beyond L1–L7) | none |

*Terminology cross-reference between manuscript and logs*: Manuscript **Phases I, II, III** correspond to log tags `R1`/`REGIME1`, `R2`, and `R3`; manuscript **Branch A (Pure-Sphere / `PureArc`)** and **Branch B (Detachment / Tangent Ray / `ArcPlusRay`)** correspond to log tags `ARC` and `RAY`.

---

## Verification scope and known limitations

The four verifiers are exact algebraic and interval-arithmetic **cross-checks** of the analytic proofs in `paper/main.tex`. They are not a formal proof of `MAIN` or `L1`–`L8`. A Lean 4 development (`lean/`, described below) formally proves **Part (I) of `MAIN`** for every `q ∈ (0,1)`, `γ ∈ (1, 2−q)` (the upper bound for all functions in all dimensions via `L1`, `L3`, and the matching lower bound in every dimension `d ≥ 2` via `L4`; also in every real Hilbert space of dimension at least two), with `Φ` as a supremum; attainment of the maximum over `L`, Parts (II)–(IV) of `MAIN` and `L6`–`L8` are **not** formalised. An external review of the code (December 2026) established the following. Section 12.1 ("Scope of the Machine Verification") of the paper gives a summary and refers to this file for the details:

- **Polynomial identities (`L1`–`L5`, `L7`/`L8` algebra).** In the four verifiers these checks confirm that hand-transcribed polynomial expressions agree and that certain polynomials have no root on an interval (Sturm); a few lines hold by construction (the Phase I values `(1−γq)²`, the "involution" and "π²/4" lines of the Stack A extension, one duplicated curvature identity) and are labelled as such. **Also derived from the definitions** by `code/derive_identities.py` (sympy, exact, no numerics): from `R̄² = 4 + 2q̃s(2L−s)`, the closed form of the angle and `z̄ = (2 − R̄cos ā, R̄sin ā)` (and the convex curve) it obtains unit speed, the Frenet frame and curvature, the projection identities, `χ' = −κp`, `p' = 1 + κχ`, `h'' = 1 + q̃ + κχ`, the `s_cut` formula, every `L`-derivative / envelope formula used by the B&B, `P_ncvx` / `P_cvx` as minima of the five-line quadratic, the algebraic identities of L1, L3, L4, and all identities of the L8 Step A argument for every `q` (including `D'(u*) = 0` and `D''(u)` in item `L8A-D2`). 64 derivation items, 4 plain algebraic identities (reported separately), 3 control items (false identities and unsound kernel uses must be rejected); each equality is an exact normal-form test modulo the defining relations of the radicals (315 sub-checks) or an exact evaluation (52 sub-checks), and a missing item fails the run. No discrepancy between paper and code. Line-by-line auditing of the complete script found no wrong definition and no circular item; the kernel weaknesses and over-stated labels reported in the initial audit are fixed. Not derived: existence / uniqueness / ordering statements, sign side-conditions, the analytic arguments.
- **Branch and bound.** Rigorous in `L`. Core stacks: 11 benchmark pairs `(q, γ)` with `q ∈ {1/2, 1/4}` plus `γ*_CVX(q)`. `code/certify_gamma_opt.py` (Stack A arithmetic) and `code/verify_cross_check_gamma.py` (Stack B arithmetic), with no pre-set acceptance band, add `(1/3, 13/10)`, `(4/5, 11/10)`, `(1/21, 3/2)`, `(1/21, 19/10)` in both classes and the optimal-stepsize points at `q = 1/10, 9/10` (convex) and `q = 1/10, 1/100` (general) in **both** arithmetics, with intersecting enclosures (for non-terminating `1/q̃`, e.g. `1/9` at `q = 9/10`, Stack B runs B&B on `[L_min, L_max_lo]` and covers the remaining width-~`1e-85` cap `[L_max_lo, 1/q̃] ⊂ [L_max_lo, L_max_hi]` directly by interval evaluation without stepping past `1/q̃`). **The premise "χ changes sign once" is not assumed**: every box bound and point evaluation in both stacks certifies `χ > 0` on `(0, s0]` in-line by an interval sweep. A piece `[a, b]` is accepted if `χ > 0` on it, or `p < 0` on it (then `χ` increases from `χ(a) ≥ 0`), or `p ≥ 0` on it and `χ(b) > 0` (then `χ` decreases to a positive value); this uses only `χ' = −κp`, `κ ≥ 0` and `χ(0) ≥ 0`; a failing test point is discarded for the unconditional `s0 = 0` bound (never in the core verifiers or Stack A; 11 times in the Stack B add-on on wide boxes at `q = 1/21`, without effect on the enclosures). Still taken from the paper: the definition `R = E_exact/f0`, i.e. the reduction of L3/L4.
- **Phase III rows.** `R(L) → (γ-1)^2` as `L → 0+`, so `sup_{L>0} R` *equals* `(γ-1)^2`. The B&B covers `[L_min, 1/q̃]` only; `(0, L_min)` rests on Lemma L5 (the code checks `P(γ,q) > 0`). Earlier versions of this README, the paper's benchmark table and the Stack B log printed these bounds as `sup_{L>0}`, which was wrong.
- **Witnesses.** The four verifiers check the hypotheses of the paper's polygon theorems exactly and evaluate the closed-form ratio. **All witnesses across both Stack A and Stack B are now also verified as functions on all of R²**, without using those hypotheses. C³ ramp (Thm 7.1): `code/certify_ramp_cover.py` — exact polynomial on 25 closed patches, `0 ≺ ∇²f ≺ I` and `½|∇f|² ≥ ½f` by exact identities, one sum-of-squares identity and 1536 interval boxes; `f(x₀) = 1/4`, `∇f(x₀) = (1/2, 0)` and the ratio `43222717137906601/270140062500000000` are exact. All 18 remaining witnesses — the 7 polygons and 2 convex Moreau polylines of Stack A, plus all 9 polygons of Stack B (8 `cvx`/`ncvx` polygons and the `ArcPlusRay` convex polygon verified on `2N+3` exact rational regions, with finite `Decimal` vertices converted losslessly to `Fraction`) — are verified by `code/certify_polygon_function.py` (183 checks, audited line by line): `f` as an explicit quadratic on every region (nearest-point/KKT map certified), C¹ gluing with all neighbours, Hessian bounds, and `½|∇f|² − q f ≥ 0`, `f ≥ 0` by exact minimisation over every region (minimum exactly 0, attained); the ratio equals Stack A's value as a rational number (Stack A polygons), lies inside Stack B's 85-digit outward enclosure (Stack B polygons), or is ≥ the published lower bound (Stack A polylines). Trusted there: projection / strongly convex minimiser on a convex set, normal cones of a convex polygon, Frank–Wolfe, subdifferential of a finite max of affine functions, gluing of piecewise-C² functions. The "PureArc 0.2016991" comparison value is a hard-coded reference constant.
- **`L8`.** Machine-checked by the four verifiers: enclosures of the closed-form constants, formal power series of those closed forms, `sup_L R` at `γ*_CVX(q)` within `1e-10` for two `q`. **Step A** (upper bound at `γ*_CVX`): all identities derived symbolically for every `q` by `code/derive_identities.py` (including `D'(u*) = 0` and `D''(u)` in `L8A-D2`); for `q = 1/2, 1/4` the Stack B extension covers the **entire** interval `u ∈ [0, π/2]` by interval boxes with **zero excluded window** (`W' > 0` in 5 and 36 boxes, `χ_cvx(s_F) > 0` in 3 and 9, `D < 0` outside `[u* − 1/20, u* + 1/20]` in 504 and 1784, and `D'' < 0` on `[u* − 1/20, u* + 1/20]` in 1 and 5, which with `D(u*) = D'(u*) = 0` proves `D ≤ 0` everywhere on `[0, π/2]`). **Minimum over `γ`** at fixed `q`, in both arithmetics (`code/certify_gamma_opt.py`, `code/verify_cross_check_gamma.py`): convex class (supporting lines; `ρ_cvx` is convex in `γ`) at `q = 1/2, 1/4, 1/10, 9/10` in **both** arithmetics — optimal rate enclosed to width ≤ `2e-8`, optimal stepsize within `5e-5`, closed forms of L8 inside for `q = 1/2, 1/4`; general class (parabola sweep of `[1, 2−q]`) at `q = 1/2, 1/4, 1/10, 1/100`, giving `(1 − min ρ)/q ∈ [1.63501367, 1.63501370]`, `[2.12530917, 2.12530923]`, `[2.52494351, 2.52494362]`, `[2.82226979, 2.82227081]` (limit `c_NCVX = 2.85866…`). Conditional on `MAIN`. Not machine-checked: the statements for all `q` other than the Step A identities, the limits `q → 0+` and `q → 1-`.
- **Independence.** Stacks A and B share no code and use different arithmetic, but both transcribe the same formulas and acceptance bands; agreement excludes implementation/rounding errors, not a transcription error in a formula. They were produced by the same pipeline in the same session. The `6,717,363` figure counts every `check()` call (mostly division / square-root / domain guards and polygon cross-products).
- **Appendix proofs (`paper/appendix_proofs.tex`).** The appendix writes out the proofs that the main text only outlined (polygon-witness theorems, the maximizer dichotomy, the upper bound at `γ*_CVX`, the limits `q → 0+` and `q → 1-`). It was written after the external review from the fuller arguments in `01_ledger/`; where the ledger left a step unquantified or incomplete the argument is new (reachability at a general test parameter, explicit constants for the uniform `q → 0+` convergence, a different test point for the `q → 1-` upper bound). Its explicit identities and numerical inequalities are now checked item by item by `code/certify_appendix_inequalities.py` (87 items: 83 pass with exact algebra or exact-rational interval arithmetic over the whole stated range, 4 are listed as not certified). That script found one error, a spurious factor 2 in a displayed chain of the `q → 1-` upper bound (the conclusion of the chain was unaffected); it has been corrected, and the old chain is kept in the script as a negative control. The script checks the identities and constants the proofs use, **not the reasoning that joins them**, and it assumes the classical Taylor bounds for `sin`, `cos`, `arctan`. The four items not certified are the final bounds of the uniform `q → 0+` lemma and the curve-level claims of the `q → 1-` proposition (float scans only; their derivation steps are certified), the conclusions of Step A (they follow from certified identities by a sign argument), and a persistence lemma that has no explicit constants.
- **Figures.** Figures 1–2 are computed in double precision by `paper/figures/make_figures.py`, which refuses to write them unless every plotted value lies inside the certified enclosures in `logs/`. They are illustrations, not certificates.
- **`python -O`.** Stack A uses `assert` for soundness-critical bracket conditions; both Stack A scripts now refuse to run with assertions disabled.

### Add-on verifiers (gaps closed after the external review)

| Script | SHA-256 | Needs | Result & runtime | Log |
| :--- | :--- | :--- | :--- | :--- |
| `code/derive_identities.py` | `2134dab8a009cb748b03640c90cc30fedfaf205c0d1ee097e93674ad1f3d169c` | `sympy` | 64 derivations + 4 algebraic identities + 3 controls, `14.7s` | `logs/derive_identities.log` |
| `code/certify_ramp_cover.py` | `135ec1b152de481c1c69360746dcce78371c7675bcaedeccfd3c135852f393f3` | stdlib + `certify_exact.py` | 19/19, `2.539s` | `logs/certify_ramp_cover.log` |
| `code/certify_gamma_opt.py` | `761f044b31c045ac4bc288c07879dba43f0a7d2fdd1e7ea8f78290a5691d9cae` | stdlib + `certify_exact.py` | 13/13, `203.604s` | `logs/certify_gamma_opt.log` |
| `code/certify_polygon_function.py` | `a39806102ba7dcc030d51d60582ba76be1a9b11d9e4d0815a7e9eb2acec3f097` | stdlib + `certify_exact*.py`, `verify_cross_check*.py` | 183/183 (all 18 Stack A + Stack B witnesses), `59.607s` | `logs/certify_polygon_function.log` |
| `code/verify_cross_check_gamma.py` | `f7fbfe5f0961902922dcf03d9321f3ffd0250b54dc510af310c5f42b728354af` | stdlib + `verify_cross_check.py` | 14/14 (incl. `q = 9/10`), `493.521s` | `logs/verify_cross_check_gamma.log` |
| `code/certify_appendix_inequalities.py` | `be422d8a90736aba70fbf18bc0211c3948174c175b7dc6d3fc66bd8254363a54` | `sympy` + `certify_exact.py` | 87 items: 83 pass, 0 fail, 4 not certified, about `5s` | `logs/certify_appendix_inequalities.log` |

```bash
make verify-gaps
```

### Independent floating-point re-implementation (`independent_checks/`)

Written from the manuscript alone, without reading the verifiers (needs `numpy`, `scipy`). See `independent_checks/README.md`. It reproduces all Phase II values of Table 4 to the printed digits, tests the L4 extremizer by brute-force Moreau envelopes, searches adversarially against the L3 reachability bound, samples the B&B premises, and tests the supporting-line / parabola lower bounds used by `certify_gamma_opt.py`. Numerical evidence only.

```bash
make independent-checks
```

### Lean 4 formal proofs (`lean/`)

A Lean 4 + Mathlib development (Lean `v4.36.0`, Mathlib `v4.36.0`, about 7,700 lines) proves, for **every** `q ∈ (0,1)` and with no `sorry` and only the standard axioms (`propext`, `Classical.choice`, `Quot.sound`), **Part (I) of Theorem MAIN**:

> `PLRate.main_theorem` (`lean/PLRate/MainTheorem.lean`): for `0 < q < 1` and `1 < γ < 2 − q`, `Φ(γ, q)` is the least upper bound of `f(x₀ − γ∇f(x₀))/f(x₀)` over all `d ≥ 1`, all `f ∈ F_PL(ℝ^d)` and all `x₀` with `f(x₀) > 0`, and also in each fixed dimension `d ≥ 2`; so `ρ_PL = ρ_PL^{(d)} = Φ`, and `Φ ≤ 1`.
>
> `PLRate.main_theorem_hilbert` (`lean/PLRate/Hilbert.lean`): the same least upper bound over all `f ∈ F_PL(H)`, for every real Hilbert space `H` of dimension at least two, finite or infinite.

Details, the exact statement, the list of definitions a reader has to compare with the paper, and the list of theorems are in `lean/README.md`.

| File(s) | What is proved | Unproved hypotheses |
| :--- | :--- | :--- |
| `PLRate/MainTheorem.lean`, `Main.lean` | Theorem MAIN Part (I) as above | none |
| `PLRate/Hilbert.lean` | the upper bound and the least-upper-bound statement in a real Hilbert space (general class) | none |
| `PLRate/L1.lean` (+ `StepFacts`, `Smooth`, `ProxStep`, `Reduction`) | Lemma L1(2): reduction of any `f ∈ F_PL(H)`, `H` a real Hilbert space (`L1_hilbert`; `L1Statement_holds` for `H = ℝ^d`), to a planar 1-Lipschitz curve avoiding the growing sphere, with the Moreau upper bound | none |
| `PLRate/L3.lean` (+ `Polar`) | Lemma L3(3): reachability upper bound `min_s (q̃/2)(L−s)² + ½‖w(s) − x₁‖² ≤ E_exact` for every admissible curve | none |
| `PLRate/L4.lean` (+ `Envelope`, `L4Defs`, `L4Geom`, `L4Normal`, `L4Alg`) | Lemma L4(1)–(3): for every `L ∈ (0, 1/q̃]` an explicit `f ∈ F_PL(ℝ²)` attains `E_exact/(½ + (q̃/2)L²)` | none |
| `PLRate/Branch.lean` | Theorem L2(3): the Branch A/B dichotomy, `0 < u₀ ≤ s* < s_cut`, well-posedness of `E_exact` | none |
| `PLRate/ObstacleCurve.lean` | Theorem L2(1)–(2): unit speed, `T = (sin Θ, cos Θ)`, Frenet equations, `κ = (2q̃+1)/σ_max > 0`, the closed form of `Θ`, existence, uniqueness and formula of `s_cut`; and from L2(3): `ξ' = 1+κχ`, `χ' = −κξ`, and the sign structure of `χ` on `(0, s_cut]` | none |
| `PLRate/PhaseBoundaries.lean` | `γ_cvx`, `γ_ncvx` are the unique roots of `P_cvx`, `P_ncvx` on `γ > 1`; `1 < 2/(1+q) < γ_cvx < γ_ncvx < 2−q` (Theorem L5(1)) | none |
| `PLRate/FiveLine.lean` | the five-line Phase III bounds (5line-ncvx), (5line-cvx) and `f(x₁) ≤ (γ−1)² f(x₀)` for `γ ≥ γ_ncvx` (resp. `γ_cvx`) | the three inequalities delivered by Lemma L1(2) at one parameter `s` (now available from `L1.lean`, but not yet plugged in) |
| `PLRate/OneDim.lean` | Proposition "Exactness in dimension `d = 1`", as a statement about all functions of the 1-D class | none |

**Three things to know about the formal proof.**

1. **It proves a supremum, not a maximum.** The paper states `Φ = max_L R(γ,q,L)`, attained by an explicit function. Lean proves `Φ = sup`; attainment needs continuity of `L ↦ R(γ,q,L)` (Theorem L4 Part (4)), which is not formalised. For each fixed `L` the value `R(γ,q,L)` is attained.
2. **L1 and L3 are proved along different routes from the paper.** Mathlib has no Moreau envelope, proximal map, subdifferential, Fenchel conjugate or normal cone, so L1(2) is proved in `x`-space (descent lemma, proximal points by Banach's fixed-point theorem, projection to the plane, then a limit along an ultrafilter), and L3(3) by a Dini-derivative polar comparison plus an elementary direction analysis instead of the arrival-time/eikonal argument. Lean therefore certifies the *statements*; it does not certify the paper's written proofs of L1 and L3 line by line. The one envelope lemma needed for L4 is proved from scratch (`Envelope.lean`).
3. **The trusted base is the definitions.** `lean/PLRate/Defs.lean` and the `def`s at the top of `lean/PLRate/ObstacleCurve.lean` have to say what the paper says. They were compared with the paper by the reviewer and by one independent read-only audit (which also transcribed the Lean definitions into floating point and compared `Φ` with the certified values); they have not been checked by a human expert.

**Not formalised:** Parts (II)–(IV) of Theorem MAIN as statements about `ρ` (three-phase diagram, strictness in Phase II, the convex class, the Envelope-Theorem characterisation), attainment of the maximum over `L` (L4(4)), Lemmas L6–L8, the appendix. `make lean-audit` builds the development and fails if any declaration uses a non-standard axiom; CI does the same when `lean/` changes.

### Second review round (`2026-12-21`): external consistency and two blind audits

- **Problem statement.** The full text of Cortild–Ketels (arXiv:2612.26582v1) was compared with the paper's formulation: same class (L-smooth, PL, no convexity, no minimiser assumed), same step-size regimes, same intermediate upper bound, and the tight rate in the middle regime is stated as open in three places. One difference: their setting is a real Hilbert space, while Sections 2–10 of this paper work in `R^d` for finite `d`. Section 11 (added `2026-12-22`) extends the rates to every real Hilbert space of dimension at least two.
- **Published upper bounds.** On 152 points `(q, γ)` of the intermediate regime, `Φ(γ,q)` (double precision) does not exceed the upper bounds of Cortild–Ketels, Abbaszadehpeivasti–de Klerk–Zamani / Hong–Ling, Kong–Jiang–He, or the descent lemma, and is not below the 1-D lower bound. This can only refute, not confirm: neither paper gives values or a conjecture for the middle regime. For the convex class, Remark 10.2 (added `2026-12-22`) compares Theorem L8(1) with the bounds of Abbaszadehpeivasti–de Klerk–Zamani and Kong–Jiang–He.
- **Two independent blind audits of Lemmas L1, L3, L4** by two different language models, each instructed to referee the proofs line by line and to try to break them, without access to each other's findings or to earlier review conclusions. Both report no fatal error; both re-derived every displayed identity and inequality and attacked the reduced planar problem of L3 numerically (optimal values converge to `E_exact` under refinement, never above). Both found the same gap, in Theorem L4 Part (4) (a sub-interval not covered, a justification that does not apply past the detachment point, and a strict inequality that fails in the tangency sub-case); the paragraph has been rewritten. Three imprecise sentences in the proof of Theorem L3 were corrected. **These audits are not human peer review and are not proofs:** most of L1 and the topological part of L3 were checked by reading and floating-point tests only.

---

## Key Certified Quantitative Benchmarks & Universal Constants

All intervals below are strictly outward-formatted (`floor` for lower bounds, `ceil` for upper bounds) verbatim from the verification logs:

- **Exact Phase Boundaries**:
  - $q = 1/2$: $\gamma_{\mathrm{cusp}} = 4/3 < \gamma_{\mathrm{crit}}^{\mathrm{CVX}}(1/2) = \sqrt{2} \in [1.4142135623, 1.4142135624] < \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(1/2) = \frac{1+\sqrt{11/3}}{2} \in [1.4574271077, 1.4574271078] < 2 - q = 1.5$.
  - $q = 1/4$: $\gamma_{\mathrm{cusp}} = 8/5 = 1.6 < \gamma_{\mathrm{crit}}^{\mathrm{CVX}}(1/4) = \sqrt{7} - 1 \in [1.6457513110, 1.6457513111] < \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(1/4) = \frac{1+\sqrt{29/5}}{2} \in [1.7041594578, 1.7041594579] < 2 - q = 1.75$.
- **Selected Separation Benchmarks** (Stack A $\cap$ Stack B certified enclosures vs. 1D quadratic bound and Cortild–Ketels Thm 3.1):
  - $(q = 1/2, \gamma = 4/3)$ (cusp): 1D $= 1/9 \approx 0.1111$, **$\rho_{\mathrm{PL}}^{\mathrm{cvx}} = \Phi^{\mathrm{CVX}} \in [0.1629910112, 0.1629910911]$**, **$\rho_{\mathrm{PL}} = \Phi \in [0.1825615397, 0.1825615454]$**, CK Thm 3.1 $= 2/9 \approx 0.2222$.
  - $(q = 1/4, \gamma = 8/5)$ (cusp): 1D $= 9/25 = 0.36$, **$\rho_{\mathrm{PL}}^{\mathrm{cvx}} = \Phi^{\mathrm{CVX}} \in [0.4140062311, 0.4140062902]$**, **$\rho_{\mathrm{PL}} = \Phi \in [0.4699246915, 0.4699247013]$**, CK Thm 3.1 $= 0.54$.
  - $(q = 1/2, \gamma = 71/50)$ (above $\gamma_{\mathrm{crit}}^{\mathrm{CVX}} = \sqrt{2}$): 1D $= \rho_{\mathrm{PL}}^{\mathrm{cvx}} = (21/50)^2 = 0.1764$ (exact by L5), **$\rho_{\mathrm{PL}} = \Phi \in [0.1919430763, 0.1919430844]$** (rational witnesses: Stack A $\ge 0.1886820512$, Stack B $\ge 0.1893042429$), CK Thm 3.1 $= 0.2332$.
  - $(q = 1/4, \gamma = 43/25)$ (Phase III, strictly inside $(1, 2 - q)$): **$\rho_{\mathrm{PL}} = (18/25)^2 = 0.5184$** (exact by L5, cross-checked by B&B $\sup_{L \ge L_{\min}} R \le 0.51830669$ (Stack A, $L_{\min} = 1/5$) / $\le 0.51838810$ (Stack B, $L_{\min} = 0.05$); the range $(0, L_{\min})$ is covered by L5, and $R(L) \to (\gamma-1)^2$ as $L \to 0^+$), tightening CK Thm 3.1 $= 0.5571$ to exactness.
- **L7/L8 Additive-Extension Certified Rational $d = 2$ Witnesses**:
  - Discrepancy-band CVX $(1/2, 2827/2000)$ ($P_{\mathrm{cvx}} = -8071/8000000 < 0$): Stack A $\ge 0.1710020212$ ($M = 4096$), Stack B $[0.17099166836012, 0.17099166836013]$ ($N = 701$), both $> (827/2000)^2 = 0.17098225$.
  - Regime 2 `ArcPlusRay` CVX $(1/2, 28/25)$: Stack A $\ge 0.2024465431$ ($M = 4096$), Stack B $[0.20215936919291, 0.20215936919292]$ ($N = 162$), both $> 0.2016991$ (`PureArc` ceiling) $> 0.1936$ (1D).
  - NCVX-vs-CVX Gap $(1/4, 167/100)$ ($P_{\mathrm{cvx}} = 1289/40000 > 0$, $P_{\mathrm{ncvx}} = -811/8000 < 0$): Stack A $\ge 0.4741938742$ ($N = 142$), Stack B $[0.47463117685996, 0.47463117685997]$ ($N = 155$), both $> 0.4489 = (67/100)^2 = \rho_{\mathrm{PL}}^{\mathrm{cvx}}(167/100, 1/4)$.
- **L8 Exact-Arithmetic Universal Constants** (Stack B 20-dp outward enclosures, all strictly inside Stack A 14-dp enclosures):
  - $u^* \in [2.84398377618190547943, 2.84398377618190547944]$, $\gamma_{\mathrm{NCVX}}^*(0^+) = u^* - 1 \in [1.84398377618190547943, 1.84398377618190547944]$.
  - $c_{\mathrm{NCVX}} \in [2.85866750731596174244, 2.85866750731596174245] \subset (8/3, 4)$.
  - $v_s \in [1.16556118520721130683, 1.16556118520721130684]$, $\gamma_{\mathrm{split}}^{\mathrm{NCVX}}(0^+) \in [1.53655898923059870377, 1.53655898923059870378]$.
  - $q = 1/2$: $\alpha^*(1/2) \in [0.38276998920933669979, 0.38276998920933669980]$, $\gamma_{\mathrm{CVX}}^*(1/2) \in [1.36050414862614175944, 1.36050414862614175945]$, $\rho_{\mathrm{CVX}}^*(1/2) \in [0.16210944665005234397, 0.16210944665005234398]$ (B&B cross-check: $[0.16210944665005, 0.16210944671782]$, 170 boxes).
  - $q = 1/4$: $\alpha^*(1/4) \in [0.57118450615643303141, 0.57118450615643303142]$, $\gamma_{\mathrm{CVX}}^*(1/4) \in [1.62316115532428891852, 1.62316115532428891853]$, $\rho_{\mathrm{CVX}}^*(1/4) \in [0.41298741853714059598, 0.41298741853714059599]$ (B&B cross-check: $[0.41298741853714, 0.41298741862659]$, 380 boxes).

---

## Reproduction Instructions

### 1. Re-running All Four Exact-Arithmetic Verifiers

All four verifiers use **pure Python 3.12+ standard library only** (zero third-party packages, zero floats). From the repository root on any machine with Python 3.12+ (`make verify-all` also runs the add-on verifiers and overwrites `logs/`; the new logs contain other run times, so restore the committed ones with `git checkout logs` before `make sha256`):

```bash
# Verify exact SHA-256 digests of all four standalone verifiers
sha256sum code/certify_exact.py code/certify_exact_ext.py code/verify_cross_check.py code/verify_cross_check_ext.py
# Expected:
# c4da8dfd8eaa995fcbc3b5e905f1268f54bddb380831b8c5ced55d0db707a7a7  code/certify_exact.py
# d90f4e14e745aa432fb602fe222dd1b11042e114928e19f7164654c83636a980  code/certify_exact_ext.py
# 8ab719e738e5d679717042590372a54f543620f13c92cb31f2767220e2921a99  code/verify_cross_check.py
# 06e8a6cdad3113f4330e35eb3f09b9b40db575506fd0bf0383e6145bcdc40d0f  code/verify_cross_check_ext.py

# Run Stack A Core and Stack A Extension (about 50-90 s and 2-3 s depending on the machine)
python3 code/certify_exact.py | tee logs/certify_exact_repro.log
python3 code/certify_exact_ext.py | tee logs/certify_exact_ext_repro.log

# Run Stack B Core and Stack B Extension (about 60-90 s and 25-35 s)
python3 code/verify_cross_check.py | tee logs/verify_cross_check_repro.log
python3 code/verify_cross_check_ext.py | tee logs/verify_cross_check_ext_repro.log
```

The original runs were made on a remote CPU-only server with the same commands; nothing in the scripts depends on that machine.

### 2. Compiling the LaTeX Manuscript

`paper/main.tex` uses the standard LaTeX2e `article` class with TeX Live packages `geometry`, `amsmath`, `amssymb`, `amsthm`, `mathtools`, `booktabs`, `array`, `enumitem`, `hyperref`, `pgfplots`, and an inline `thebibliography` block (no external `.bib` or `.cls` files). It `\input`s the appendix `paper/appendix_proofs.tex` and the two figures `paper/figures/fig_rate.tex` and `paper/figures/fig_geometry.tex`; the figure files are generated by `python3 paper/figures/make_figures.py` (needs `scipy`; double precision, illustrations only) and are committed, so the script need not be run to compile. On any machine with TeX Live installed:

```bash
cd paper
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

### 3. Continuous integration

Three workflows run on pull requests and on pushes to `main`:

- `.github/workflows/verify.yml` re-runs all ten verifier scripts and the independent floating-point checks when `code/`, `independent_checks/`, `logs/` or the `Makefile` changes (about 6 minutes of wall time; the scripts run as parallel jobs).
- `.github/workflows/hashes.yml` always runs. It checks that `SHA256SUMS` lists every tracked file with its current hash. After changing any file, run `git add` and `make lock-hashes`, and commit the new manifest with the change.
- `.github/workflows/lean.yml` builds the Lean development and checks the axioms it uses when `lean/` changes.

`verify.yml` and `lean.yml` can also be started by hand from the Actions tab. The manuscript is not compiled in CI. `make verify-full` runs everything locally: it checks the manifest first, then runs the verifiers, the Lean audit and the LaTeX build.

---

## Directory Structure

```text
.
├── README.md                          # This file (4-stack Theorem-to-Artifact Verification Map & reproduction guide)
├── HISTORY.md                         # Chronological research, audit, and verification trail
├── DEVIATIONS.md                      # Pre-review internal audit report (historical record; see the notice at its top)
├── independent_checks/              # Double-precision re-implementation from the manuscript alone (external review)
├── lean/                            # Lean 4 + Mathlib formal proof of Theorem MAIN Part (I), for every q (see lean/README.md)
├── Makefile                           # Verifier, hash, Lean and LaTeX targets
├── SHA256SUMS                         # Hashes of all tracked files (make sha256 / make lock-hashes)
├── .github/workflows/
│   ├── verify.yml                     # CI: all verifiers and independent checks
│   ├── hashes.yml                     # CI: hash manifest
│   └── lean.yml                       # CI: Lean build and axiom audit
├── paper/
│   ├── main.tex                       # LaTeX manuscript (MAIN + L1-L8, Hilbert-space corollary, Tables 1-6)
│   ├── appendix_proofs.tex            # Appendix: complete proofs of the steps the main text only outlines
│   └── figures/                       # Figures 1-2 (pgfplots/TikZ, generated by make_figures.py)
├── code/
│   ├── derive_identities.py           # Add-on: symbolic derivation of the curve identities from the definitions (sympy)
│   ├── certify_appendix_inequalities.py # Add-on: item-by-item check of the appendix's identities and inequalities (sympy)
│   ├── certify_ramp_cover.py          # Add-on: interval cover of the C^3 ramp witness on all of R^2
│   ├── certify_gamma_opt.py           # Add-on: extra-q B&B and min-over-gamma certificates (Stack A arithmetic)
│   ├── verify_cross_check_gamma.py    # Add-on: the same in Stack B arithmetic
│   ├── certify_polygon_function.py    # Add-on: all 18 Stack A + Stack B polygon / polyline witnesses verified as functions on R^2
│   ├── certify_exact.py               # Stack A Core exact-arithmetic verifier (31/31 PASSED)
│   ├── certify_exact_ext.py           # Stack A Extension exact-arithmetic verifier (7/7 PASSED)
│   ├── verify_cross_check.py          # Stack B Core exact-arithmetic verifier (5/5 suites PASSED)
│   └── verify_cross_check_ext.py      # Stack B Extension exact-arithmetic verifier (4/4 suites PASSED)
├── scripts/                           # Exploratory and adversarial scripts of the research phase (historical record; not run in CI)
├── 00_spec/
│   ├── STATEMENT_LOCK.md              # Locked mathematical specification, invariances, and anti-trap guardrails
│   ├── BLUEPRINT_DAG.md               # Dependency graph of the lemmas
│   └── DECISIONS.md                   # Research decision log
├── 01_ledger/
│   ├── VERIFIED_LEMMAS.md             # Full per-lemma proof ledger (pre-review; historical record)
│   ├── VERIFIED_INDEX.md              # Index of the ledger
│   └── DEAD_ENDS.md                   # Dead ends and refuted routes
├── 02_prior_art/
│   ├── PRIOR_ART_REPORT.md            # Tier A-C prior-art deduplication and novelty audit
│   └── STUCK_LOOKUPS.md               # Literature lookups made during the proofs
└── logs/
    ├── certify_exact.log              # Stack A Core log (31/31 PASSED, 50.360s)
    ├── certify_exact_ext.log          # Stack A Extension log (7/7 PASSED, 1.653s)
    ├── verify_cross_check.log         # Stack B Core log (5/5 suites PASSED, 87.802s)
    ├── verify_cross_check_ext.log     # Stack B Extension log (4/4 suites PASSED, 39.349s)
    ├── derive_identities.log          # Symbolic derivation log (64 + 4 + 3 PASSED, 14.7s)
    ├── certify_ramp_cover.log         # C^3 ramp patch-cover log (19/19 PASSED, 2.539s)
    ├── certify_gamma_opt.log          # Stack A extra-q & min-over-gamma log (13/13 PASSED, 203.604s)
    ├── certify_polygon_function.log   # Function-level R^2 witness log (183/183 PASSED, 59.607s)
    ├── verify_cross_check_gamma.log   # Stack B extra-q & min-over-gamma log (14/14 PASSED, 493.521s)
    └── certify_appendix_inequalities.log # Appendix item-by-item log (87 items: 83 pass, 0 fail, 4 not certified)
```
