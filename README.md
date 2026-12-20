# Exact Multidimensional Single-Step Contraction of Large-Step Gradient Descent under the Polyak–Łojasiewicz Condition

## Overview & Verification Status

This package contains the complete, self-contained mathematical manuscript (`paper/main.tex`), Tier-1 Dual-Stack Zero-Float certification artifacts across four airlock-isolated pure-Python verifiers (`code/certify_exact.py`, `code/certify_exact_ext.py`, `code/verify_cross_check.py`, `code/verify_cross_check_ext.py`, and verbatim provenance logs `logs/certify_exact.log`, `logs/certify_exact_ext.log`, `logs/verify_cross_check.log`, `logs/verify_cross_check_ext.log`), and the complete research trail (`HISTORY.md`) resolving the open problem posed by **Cortild & Ketels (2026)** (`arXiv:2612.26582`, Section 5): determining the exact worst-case single-step contraction factor

$$\rho_{\mathrm{PL}}(\gamma, q) := \sup\left\{ \frac{f\big(x_0 - \gamma \nabla f(x_0)\big)}{f(x_0)} \;\middle|\; d \ge 1,\; f \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^d),\; x_0 \in \mathbb{R}^d,\; f(x_0) > 0 \right\}$$

for globally $1$-smooth, globally $q$-PL functions ($\inf f = 0$) and its convex subclass $\mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R}^d)$ across all dimensions $d \ge 1$ and step sizes $\gamma \in (0, 2)$ (resolving the open intermediate regime $(q, \gamma) \in (0, 1) \times (1, 2 - q)$).

> **Complete Resolution & Mathematical Scope Note (`MAIN` and `L1`–`L8`: analytic proofs, partial machine checks)**
> - **Status of `L1`–`L8` and `MAIN`**: Master Theorem **`MAIN`** (Theorem 1.1) and all eight lemmas (**`L1`–`L8`**) are individually proved analytically in `paper/main.tex`, adversarially audited, and cross-checked — see *Verification scope and known limitations* below for exactly what is and is not machine-checked — with zero IEEE-754 floating-point arithmetic by four standalone pure-Python stacks (**Stack A Core**: 31/31 checks passed; **Stack A Ext**: 7/7 checks passed; **Stack B Core**: 5/5 suites passed, 0 failures; **Stack B Ext**: 4/4 suites passed, 0 failures, `6,071,003` `check()` calls, mostly arithmetic guards). Together, the analytic proofs establish:
>   1. **Exact Moreau–Involute Reduction, $d = 2$ Attainment, & Envelope-Theorem Characterization (`L1`–`L4`, `MAIN`)**: For every $(q, \gamma) \in (0, 1) \times (1, 2 - q)$ and all $d \ge 2$ (upper bound for all $d \ge 1$), $\rho_{\mathrm{PL}}(\gamma, q) = \Phi(\gamma, q) := \max_{L \in [0, 1/\tilde{q}]} E_{\mathrm{exact}}(\gamma, q, L)/(\frac{1}{2} + \frac{\tilde{q}}{2} L^2)$ ($\tilde{q} = q/(1-q)$), attained identically by an explicit closed-form $f \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^2)$. The ratio $R(\gamma, q, \cdot)$ lies in $C^1([0, 1/\tilde{q}])$ across Branch-A/Branch-B interfaces with an exact Envelope-Theorem stationary system $\partial_L R = 0$.
>   2. **Exact Phase Boundaries, Global Falsification, & Sharp Dimension Threshold $d = 2$ (`L5`–`L6`, `MAIN`)**: With $1 < \frac{2}{1+q} < \gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q) < \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q) < 2 - q$, $\rho_{\mathrm{PL}}(\gamma, q) = (1 - \gamma q)^2$ on Phase I $(0, 1]$ and $(\gamma - 1)^2$ on Phase III $[\gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q), 2)$ ($\rho_{\mathrm{PL}}^{\mathrm{cvx}} = (\gamma - 1)^2$ on $[\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q), 2)$); the 1D quadratic rate fails strictly across all of Phase II $(1, \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q))$ in $d \ge 2$ while holding identically in $d = 1$ on all of $(0, 1) \times (0, 2)$; and strict nonconvex-vs-convex separation holds on $[\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q), \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q))$.
>   3. **Complete Convex $q$-PL Characterization (`L7`)**: For all $(q, \gamma) \in (0, 1) \times (1, 2 - q)$ and $d \ge 2$ (upper bound for all $d \ge 1$), $\rho_{\mathrm{PL}}^{\mathrm{cvx}}(\gamma, q) = \Phi^{\mathrm{CVX}}(\gamma, q)$, attained in $d = 2$ by an explicit `PureArc` + `ArcPlusRay` convex Moreau extremizer family, with strict separation $\rho_{\mathrm{PL}}^{\mathrm{cvx}}(\gamma, q) > \max\{1 - \gamma q, \gamma - 1\}^2$ across all of $(1, \gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q))$.
>   4. **Exact Optimal Stepsizes, Universal Speed Limits, & Regime-Split Identity (`L8`)**: Closed-form optimal convex stepsize $\gamma_{\mathrm{CVX}}^*(q) = 1 + \frac{1-q}{2q}\cos(2\alpha^*(q))$ attaining $\min_{\gamma \in (0, 2)} \rho_{\mathrm{PL}}^{\mathrm{cvx}}(\gamma, q) = \tan^2\alpha^*(q)$ ($\frac{\pi}{4} - \alpha^* = \tilde{q}\tan\alpha^*$, $c_{\mathrm{CVX}} = 4$); universal nonconvex $q \to 0^+$ speed limit $c_{\mathrm{NCVX}} \in [2.8586675073, 2.8586675074] < 4$ with $\gamma_{\mathrm{NCVX}}^*(0^+) = u^* - 1 \in [1.8439837761, 1.8439837762] < 2$ and strongly-convex cusp slope $8/3 < c_{\mathrm{NCVX}}$; universal well-conditioned $q = 1 - \varepsilon \to 1^-$ multiplier $\pi^2/4$ for both classes; and the exact regime-split / $L$-detachment identity $\gamma_{\mathrm{detach}}(q) \equiv \gamma_{\mathrm{split}}(q)$ with strict Branch-B monotonicity.
> - **Algebraic vs. Transcendental Scope Note**: Whereas Phases I and III admit exact elementary quadratic formulas, on Phase II $\Phi(\gamma, q)$ is characterized by the exact compact 1D variational formula and $C^1$ Envelope-Theorem system $\partial_L R = 0$ (which reduces completely to coupled Chebyshev-radical algebraic equations on dense rational-frequency slices $\omega_q = \sqrt{(1+q)/(2q)} \in \mathbb{Q}_{>1}$—explicitly rational in $\gamma$ on Type I for $q \in \{1/7, 1/17\}$—and to coupled transcendental equations mixing incommensurable circular frequencies for irrational $\omega_q$). No root-free elementary closed form in $(\gamma, q)$ is claimed on Phase II.

---

## Theorem-to-Artifact Verification Map

All SHA-256 digests, check counts, and runtimes below are those of the four logs in `logs/`, re-generated after the review fixes on macOS `arm64`, Python `3.12.7` (the `Script` and `Host` header lines are redacted). The original run was on Linux `x86_64`, Python `3.12.4`; all numerical output is identical apart from relabelled lines. Runtimes are machine-dependent.

### Provenance of All Four Verification Stacks

| Stack | Script Path | SHA-256 | Backend & Trust Base | Result & Runtime | Provenance Log |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stack A Core** | `code/certify_exact.py` | `ac4a80622f5c1a5d70124269d9b454abbcd9b21e5026d48ea7a9f056c0bc69c6` | Pure Python 3.12+ stdlib (`int`, `fractions.Fraction`, `math.isqrt`, `math.gcd`, exact $\mathbb{Q}[x_1,\dots,x_k]$ algebra, square-free rational Sturm sequences, outward dyadic `QInterval`); startup AST audit: 0 float literals, 0 `float()`, 0 `decimal`, 0 third-party packages. | **31/31 PASSED** (`rc=0`, `47.620s`, `2026-12-20T14:50:55Z`) | `logs/certify_exact.log` |
| **Stack A Ext** | `code/certify_exact_ext.py` | `d90f4e14e745aa432fb602fe222dd1b11042e114928e19f7164654c83636a980` | Same pure-`Fraction`/`isqrt`/`QInterval` stdlib backend plus static AST auditing of all non-int `Div` ops (65 audited, 0 `int/int` float coercions, 0 negative powers), certifying L7 algebra/witnesses, $q = 1/4$ NCVX gap witness, 5 L8 algebraic suites, and 17 outward `QInterval` constants ($w < 10^{-12}$). | **7/7 PASSED** (`rc=0`, `1.659s`, `2026-12-20T14:51:43Z`) | `logs/certify_exact_ext.log` |
| **Stack B Core** | `code/verify_cross_check.py` | `8f6e4ef111d876d0a9ed6b027de101d187877f14522e05c27ddefc7daf043dbe` | Independently authored pure Python 3.12+ `decimal.Decimal` (85-digit `ROUND_FLOOR`/`ROUND_CEILING` `DInterval`); startup AST audit: 0 float literals, 0 `float()`, 0 `math`/`fractions`/external libs; active global default-context traps (`Inexact`, `Rounded`, `InvalidOperation`, `DivisionByZero`, `Overflow`, `Underflow`); post-verified directed-rounding `sqrt`; strictly outward display formatting; Suite 0 350-digit exact `Decimal` primitive audit (`PI` width $\le 1.28 \times 10^{-82}$). | **5/5 SUITES PASSED** (`rc=0`, `0 failures`, `62.141s`) | `logs/verify_cross_check.log` |
| **Stack B Ext** | `code/verify_cross_check_ext.py` | `7c6037e2284dd9984459971c2913f9003bcab4de0b833edabc8cdd39cdb01c30` | Independently authored pure 85-digit directed-rounding `Decimal` backend with Suite 0 350-digit exact `Decimal` primitive audit (`PI` width $\le 1.28 \times 10^{-82}$), certifying 3 independent finite-vertex $d=2$ polygon witnesses (incl. 6-stratum `ArcPlusRay` KKT), 20-dp outward L8 constants (width $\le 1.82 \times 10^{-55}$) + global convex B&B at $\gamma_{\mathrm{CVX}}^*(1/2), \gamma_{\mathrm{CVX}}^*(1/4)$, and 11 multivariate $\mathbb{Z}$-polynomial identities + exact rational formal power series. | **4/4 SUITES PASSED** (`rc=0`, `0 failures`, `6,071,003` `check()` calls, `24.330s`) | `logs/verify_cross_check_ext.log` |

### Lemma-by-Lemma Mapping

| ID | Result & Scope | Status | Manuscript Location (`paper/main.tex`) | Stack A Checks (`certify_exact*.log`) | Stack B Suites (`verify_cross_check*.log`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Audit** | Zero-float AST compliance, traps, Sturm & 350-digit `Decimal` / `QInterval` primitive self-tests | **CERTIFIED** | Section 11.1 (`\label{sec:scope}`) | `ZERO_FLOAT_AST_AUDIT`, `SELF_AUDIT_STURM`, `SELF_AUDIT_QINTERVAL`, `EXT_A_ZERO_FLOAT_AST_AUDIT`, `EXT_A_STURM_QINTERVAL_SELF_AUDIT` | `Suite 0` & `EXT_B_SUITE_0_SELF_AUDIT` (350-digit primitive audit, `PI` width $\le 1.28 \times 10^{-82}$) |
| **L1** | Exact Moreau equivalence ($\mathcal{F}_q^{\mathrm{PL}}$ & $\mathcal{F}_q^{\mathrm{PL,cvx}}$) and dimension-free proximal curve reduction | **PROVED (analytic); partial machine checks** | Section 2 (`\ref{lem:convex-prelims}`, `\ref{thm:L1}`) | `L1_MOREAU_ALGEBRA_AND_STURM` | Analytic proof in `01_ledger/VERIFIED_LEMMAS.md` (and adversarial audit `scripts/attack_L1_c1_r1.py`, 5/5 suites) |
| **L2** | Closed-form obstacle curve $\bar{z}(s)$, Frenet frame, curvature, unique first vertical tangent $s_{\mathrm{cut}}$, two-branch $E_{\mathrm{exact}}(\gamma, q, L)$, pre-cut ordering | **PROVED (analytic); partial machine checks** | Section 3 (`\ref{thm:L2}`) | `L2_OBSTACLE_CURVE_ALGEBRA` | `Suite 4` (8 independent L2/L4 geometric & KKT checks incl. exact $L = 1/\tilde{q}$ endpoints) |
| **L3** | All-dimension involute reachability upper bound $f(x_1)/f(x_0) \le \Phi(\gamma, q)$ | **PROVED (analytic); partial machine checks** | Section 4 (`\ref{thm:L3}`) | `L3_L4_EXTREMIZER_ALGEBRA` | Analytic proof in `01_ledger/VERIFIED_LEMMAS.md` (and adversarial audit `scripts/attack_L3_c1_r1.py`, 6/6 suites) |
| **L4** | Unified 2D closed-form extremizer family $f_{q, L, u_0} \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^2)$ attaining $\Phi(\gamma, q)$ everywhere | **PROVED (analytic); partial machine checks** | Section 5 (`\ref{thm:L4}`) | `L3_L4_EXTREMIZER_ALGEBRA` | `Suite 4` (independent L2/L4 geometric & KKT attainment checks incl. $L = 1/\tilde{q}$) |
| **L5** | Exact algebraic phase boundaries $\gamma_{\mathrm{crit}}^{\mathrm{CVX}} < \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}$, 5-line Phase III upper bounds, global strict separation on $(1, \gamma_{\mathrm{crit}}^{\mathrm{NCVX}})$ | **PROVED (analytic); partial machine checks** | Section 6 (`\ref{thm:L5}`) | `L5_PHASE_ORDERING_STURM`, `L5_FIVE_LINE_UPPER_BOUNDS`, `L5_C3_PERTURBATION_STURM`, `L6_PHASE_BOUNDARY_BRACKETS` | `Suite 1` (exact phase boundaries at $q = 1/2, 1/4$, integer polynomial identities + adaptive interval cover) |
| **L6** | Seven rational $d=2$ counterexamples, 12 global continuum B&B benchmarks across Phases I–III, and exactness in $d = 1$ on $(0,1)\times(0,2)$ | **PROVED (analytic); partial machine checks** | Section 7 (`\ref{thm:L6-ramp}`–`\ref{prop:1d-exact}`, Tables 2–3) | `L6_1D_EXACTNESS_ALGEBRA`, `L6_WITNESS_1`–`L6_WITNESS_7`, `L6_REGIME1_BENCHMARKS`, `L6_BENCH_R2_*`–`L6_BENCH_R3_*` | `Suite 1`, `Suite 2.1`–`2.3`, `Suite 3`, `Suite 4` |
| **L7** | Complete convex $q$-PL characterization $\rho_{\mathrm{PL}}^{\mathrm{cvx}} = \Phi^{\mathrm{CVX}}$, $d = 2$ `PureArc`+`ArcPlusRay` attainment, global strict separation on $(1, \gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q))$ | **PROVED (analytic); partial machine checks** | Section 9 (`\ref{thm:L7}`, Table 5) | `EXT_A_L7_CONVEX_ALGEBRA_STURM`, `EXT_A_L7_WITNESS_DISCREPANCY_1_2_2827_2000`, `EXT_A_L7_WITNESS_REGIME2_1_2_28_25`, `EXT_A_WITNESS_NCVX_VS_CVX_1_4_167_100` | `EXT_B_SUITE_1_L7_CONVEX_WITNESSES` (3 independent polygon witnesses), `EXT_B_SUITE_3_L7_L8_ALGEBRA` |
| **L8** | Exact convex optimal stepsize $\gamma_{\mathrm{CVX}}^*(q)$, universal nonconvex speed limit $c_{\mathrm{NCVX}} < 4$, cusp $8/3$ limit, well-conditioned $\pi^2/4$ limit, and $\gamma_{\mathrm{detach}} \equiv \gamma_{\mathrm{split}}$ | **PROVED (analytic); partial machine checks** | Section 10 (`\ref{thm:L8}`, Table 4) | `EXT_A_L8_UNIVERSAL_CONSTANTS` (17 outward `QInterval`s $< 10^{-12}$ + 5 algebraic suites) | `EXT_B_SUITE_2_L8_UNIVERSAL_CONSTANTS` (20-dp outward constants + global convex B&B at $q=1/2, 1/4$), `EXT_B_SUITE_3_L7_L8_ALGEBRA` (11 $\mathbb{Z}$-identities + exact formal power series) |
| **`MAIN`** | Master synthesis: exact all-$d$ variational rate, three-phase diagram on $(0, 2)$ with continuity sandwiches, $C^1$ Envelope-Theorem system, Type I/II dichotomy, algebraic vs. transcendental reduction | **PROVED (analytic); partial machine checks** | Section 1 (`\ref{thm:MAIN}`) & Section 8 (`\label{sec:MAIN}`) | Synthesizes all L1–L6 checks + `EXT_A_L7_*` / `EXT_A_L8_*` | Synthesizes all Stack B Core Suites 0–4 + `EXT_B_SUITE_3_L7_L8_ALGEBRA` (incl. `MAIN` phase-boundary power series) |

*Terminology cross-reference between manuscript and logs*: Manuscript **Phases I, II, III** correspond to log tags `R1`/`REGIME1`, `R2`, and `R3`; manuscript **Branch A (Pure-Sphere / `PureArc`)** and **Branch B (Detachment / Tangent Ray / `ArcPlusRay`)** correspond to log tags `ARC` and `RAY`.

---

## Verification scope and known limitations

The four verifiers are exact algebraic and interval-arithmetic **cross-checks** of the analytic proofs in `paper/main.tex`. They are not a formal proof of `MAIN` or `L1`–`L8` (no proof assistant is used; there is no `lean/` directory). An external review of the code (December 2026) established the following, now also stated in Section "Scope of the Machine Verification" of the paper and in the log labels:

- **Polynomial identities (`L1`–`L5`, `L7`/`L8` algebra).** The checks verify that hand-transcribed polynomial expressions agree identically and that certain univariate polynomials have no root on an interval (Sturm). They confirm algebraic steps of the proofs; they do not derive the curvature / Frenet / stationarity formulas from the obstacle curve. A few lines hold by construction and cannot fail (Regime 1 values `(1-γq)^2`, the "involution" and "π²/4" lines in Stack A Ext, one duplicated curvature identity); the logs now say so.
- **Branch and bound.** Rigorous in `L`, but only at 11 benchmark pairs `(q, γ)` with `q ∈ {1/2, 1/4}`, plus `γ*_CVX(q)` for the same two `q`. Conditional on the formula for `R(γ,q,L)`: single sign change of `χ` on the pre-cut arc (L2) and the test-point bound (L3/L4) are taken from the paper, not re-derived.
- **Phase III rows.** `R(L) → (γ-1)^2` as `L → 0+`, so `sup_{L>0} R` *equals* `(γ-1)^2`. The B&B covers `[L_min, 1/q̃]` only; `(0, L_min)` rests on Lemma L5 (the code checks `P(γ,q) > 0`). Earlier versions of this README, the paper's Table 3 and the Stack B log printed these bounds as `sup_{L>0}`, which was wrong.
- **Witnesses.** For polygon witnesses the code checks the hypotheses of the paper's polygon theorems exactly and evaluates the closed-form ratio; `f` itself is never constructed. For the C³ ramp witness the "global" Hessian/PL bounds are hand-derived constants plus a 90-point grid, not an interval cover. The "PureArc 0.2016991" comparison value is a hard-coded reference constant.
- **`L8`.** Machine-checked: enclosures of the closed-form constants, formal power series of those closed forms, and `sup_L R` at `γ*_CVX(q)` within `1e-10` for two `q`. Not machine-checked: the minimisation over `γ`, the Step A inequality for all `L` (midpoint sign spot-checks only), and the `q → 0+`, `q → 1-` limits.
- **Independence.** Stacks A and B share no code and use different arithmetic, but both transcribe the same formulas and acceptance bands; agreement excludes implementation/rounding errors, not a transcription error in a formula. They were produced by the same pipeline in the same session. The `6,071,003` figure counts every `check()` call (mostly division / square-root / domain guards and polygon cross-products).
- **`python -O`.** Stack A uses `assert` for soundness-critical bracket conditions; both Stack A scripts now refuse to run with assertions disabled.

### Independent floating-point re-implementation (`independent_checks/`)

Written from the manuscript alone, without reading the verifiers (needs `numpy`, `scipy`). See `independent_checks/README.md`. It reproduces all Phase II values of Table 3 to the printed digits, tests the L4 extremizer by brute-force Moreau envelopes, searches adversarially against the L3 reachability bound, and samples the two B&B premises above. Numerical evidence only.

```bash
make independent-checks
```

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
- **L8 Dual-Stack Certified Universal Constants** (Stack B 20-dp outward enclosures, all strictly inside Stack A 14-dp enclosures):
  - $u^* \in [2.84398377618190547943, 2.84398377618190547944]$, $\gamma_{\mathrm{NCVX}}^*(0^+) = u^* - 1 \in [1.84398377618190547943, 1.84398377618190547944]$.
  - $c_{\mathrm{NCVX}} \in [2.85866750731596174244, 2.85866750731596174245] \subset (8/3, 4)$.
  - $v_s \in [1.16556118520721130683, 1.16556118520721130684]$, $\gamma_{\mathrm{split}}^{\mathrm{NCVX}}(0^+) \in [1.53655898923059870377, 1.53655898923059870378]$.
  - $q = 1/2$: $\alpha^*(1/2) \in [0.38276998920933669979, 0.38276998920933669980]$, $\gamma_{\mathrm{CVX}}^*(1/2) \in [1.36050414862614175944, 1.36050414862614175945]$, $\rho_{\mathrm{CVX}}^*(1/2) \in [0.16210944665005234397, 0.16210944665005234398]$ (B&B cross-check: $[0.16210944665005, 0.16210944671782]$, 170 boxes).
  - $q = 1/4$: $\alpha^*(1/4) \in [0.57118450615643303141, 0.57118450615643303142]$, $\gamma_{\mathrm{CVX}}^*(1/4) \in [1.62316115532428891852, 1.62316115532428891853]$, $\rho_{\mathrm{CVX}}^*(1/4) \in [0.41298741853714059598, 0.41298741853714059599]$ (B&B cross-check: $[0.41298741853714, 0.41298741862659]$, 380 boxes).

---

## Reproduction Instructions

### 1. Re-running All Four Zero-Float Verifiers

All four verifiers use **pure Python 3.12+ standard library only** (zero third-party packages, zero floats). From the repository root on any machine with Python 3.12+ (`make verify-all` does the same and overwrites `logs/`):

```bash
# Verify exact SHA-256 digests of all four standalone verifiers
sha256sum code/certify_exact.py code/certify_exact_ext.py code/verify_cross_check.py code/verify_cross_check_ext.py
# Expected:
# ac4a80622f5c1a5d70124269d9b454abbcd9b21e5026d48ea7a9f056c0bc69c6  code/certify_exact.py
# d90f4e14e745aa432fb602fe222dd1b11042e114928e19f7164654c83636a980  code/certify_exact_ext.py
# 8f6e4ef111d876d0a9ed6b027de101d187877f14522e05c27ddefc7daf043dbe  code/verify_cross_check.py
# 7c6037e2284dd9984459971c2913f9003bcab4de0b833edabc8cdd39cdb01c30  code/verify_cross_check_ext.py

# Run Stack A Core and Stack A Extension (about 50-90 s and 2-3 s depending on the machine)
python3 code/certify_exact.py | tee logs/certify_exact_repro.log
python3 code/certify_exact_ext.py | tee logs/certify_exact_ext_repro.log

# Run Stack B Core and Stack B Extension (about 60-90 s and 25-35 s)
python3 code/verify_cross_check.py | tee logs/verify_cross_check_repro.log
python3 code/verify_cross_check_ext.py | tee logs/verify_cross_check_ext_repro.log
```

On the original remote server, via the `remote_runner.py` CLI (passing your own `--server`, `--remote-dir`, and `--identity` flags):

```bash
uv run /Users/nut/.gemini/config/skills/autonomous-remote-math/scripts/remote_runner.py exec \
  --server <user>@<host> --remote-dir /home/renfashen/math_runs/pl_gd_sharp \
  --identity <path-to-ssh-key> --timeout 300 --tail-lines 60 --max-tail-chars 6000 \
  --cmd 'CUDA_VISIBLE_DEVICES="" /ssd/renfashen/anaconda3/bin/python code/certify_exact.py && CUDA_VISIBLE_DEVICES="" /ssd/renfashen/anaconda3/bin/python code/certify_exact_ext.py && CUDA_VISIBLE_DEVICES="" /ssd/renfashen/anaconda3/bin/python code/verify_cross_check.py && CUDA_VISIBLE_DEVICES="" /ssd/renfashen/anaconda3/bin/python code/verify_cross_check_ext.py' \
  --output /tmp/repro_check.json
```

### 2. Compiling the LaTeX Manuscript

`paper/main.tex` is completely self-contained (standard LaTeX2e `article` class with core TeX Live packages `geometry`, `amsmath`, `amssymb`, `amsthm`, `mathtools`, `booktabs`, `array`, `enumitem`, `hyperref`, and an inline `thebibliography` block; no external `.bib` or `.cls` files required). On any machine with TeX Live installed (note: `pdflatex` is not installed on compute host `ta`):

```bash
cd paper
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

---

## Directory Structure

```text
.
├── README.md                          # This file (4-stack Theorem-to-Artifact Verification Map & reproduction guide)
├── HISTORY.md                         # Chronological autonomous research, audit, and full closure trail
├── DEVIATIONS.md                      # Earlier L1-L6 alignment audit (items D1-D4 resolved in final edition)
├── independent_checks/              # Double-precision re-implementation from the manuscript alone (external review)
├── paper/
│   └── main.tex                       # Complete self-contained LaTeX manuscript (MAIN + L1-L8, Tables 1-5)
├── code/
│   ├── certify_exact.py               # Stack A Core zero-float verifier (31/31 PASSED)
│   ├── certify_exact_ext.py           # Stack A Extension zero-float verifier (7/7 PASSED)
│   ├── verify_cross_check.py          # Stack B Core zero-float verifier (5/5 suites PASSED)
│   └── verify_cross_check_ext.py      # Stack B Extension zero-float verifier (4/4 suites PASSED)
├── 00_spec/
│   ├── STATEMENT_LOCK.md              # Locked mathematical specification, invariances, and anti-trap guardrails
│   └── DECISIONS.md                   # Autonomous research decision log
├── 01_ledger/
│   └── VERIFIED_LEMMAS.md             # Full per-lemma verified proof ledger
├── 02_prior_art/
│   └── PRIOR_ART_REPORT.md            # Tier A-C prior-art deduplication and novelty audit
└── logs/
    ├── certify_exact.log              # Stack A Core log (31/31 PASSED, 47.620s)
    ├── certify_exact_ext.log          # Stack A Extension log (7/7 PASSED, 1.659s)
    ├── verify_cross_check.log         # Stack B Core log (5/5 suites PASSED, 62.141s)
    └── verify_cross_check_ext.log     # Stack B Extension log (4/4 suites PASSED, 24.330s)
```
