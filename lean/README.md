# Lean 4 formal proofs (`lean/`)

A Lean 4 + Mathlib development that formally proves **Part (I) of the main theorem**
(Theorem MAIN of `paper/main.tex`) for every `q ∈ (0,1)` and every `γ ∈ (1, 2 − q)`, together
with several self-contained supporting results, where the exact-arithmetic scripts in `code/`
only check particular parameter values.

## The main result: `PLRate.main_theorem` (`PLRate/MainTheorem.lean`)

```lean
theorem main_theorem {q γ : ℝ} (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hγ2 : γ < 2 - q) :
    IsLUB (rhoSet q γ) (Phi q γ) ∧ rho q γ = Phi q γ ∧
    (∀ d : ℕ, 2 ≤ d → IsLUB (rhoSetD d q γ) (Phi q γ) ∧ rhoD d q γ = Phi q γ) ∧
    IsLUB (Rratio q γ '' Icc 0 (1 / qt q)) (Phi q γ) ∧
    (∀ (d : ℕ) (f : EuclideanSpace ℝ (Fin d) → ℝ), FPL q f → ∀ x₀, 0 < f x₀ →
        f (x₀ - γ • gradient f x₀) / f x₀ ≤ Phi q γ) ∧
    Phi q γ ≤ 1
```

In words: `Φ(γ, q)` is the least upper bound of the single-step ratios
`f(x₀ − γ∇f(x₀)) / f(x₀)` over all dimensions `d ≥ 1`, all `f ∈ F_PL(ℝ^d)` and all `x₀` with
`f(x₀) > 0`; the same holds in every fixed dimension `d ≥ 2`; hence
`ρ_PL(γ, q) = ρ_PL^{(d)}(γ, q) = Φ(γ, q)`.

It is `sorry`-free and `#print axioms PLRate.main_theorem` gives exactly
`[propext, Classical.choice, Quot.sound]`.

### What a reader has to trust

The compiler checks the proof, not that the statement means what the paper means. The
statement depends only on these definitions, which should be compared with the paper by a human:

- `PLRate/Defs.lean`: the class `FPL` (differentiable, 1-Lipschitz gradient, `f ≥ 0`,
  `inf f = 0`, `‖∇f‖² ≥ 2 q f`), `rhoSetD`, `rhoSet`, `rho`, `rhoD`, `BranchB`,
  `IsBranchARoot`, `Eexact`, `Rratio`, `Phi`;
- the `def`s at the top of `PLRate/ObstacleCurve.lean` (`zbar`, `Tvec`, `Nvec`, `scut`, `x1`,
  `xi`, `chi`, `H`, ...), each with a docstring quoting the formula and its line in the paper;
- `qt`, `f0` in `PLRate/FiveLine.lean`.

### Differences from the paper (read these)

- **Supremum, not maximum.** The paper writes `Φ = max_L R(γ,q,L)` and says the maximum is
  attained by an explicit function. The Lean theorem proves that `Φ` is the *least upper bound*
  (of the ratios, and of `R` over `L ∈ [0, 1/q̃]`). Attainment of the maximum needs continuity of
  `L ↦ R(γ,q,L)` (paper Theorem L4 Part (4)), which is **not formalised**. For every fixed `L`
  the value `R(γ,q,L)` *is* attained by a function of the class (`L4Statement_holds`,
  `Rratio_mem_rhoSetD`).
- **L1 and L3: the paper's written proofs now follow the Lean routes.** Mathlib has no Moreau
  envelope, proximal map, subdifferential, Fenchel conjugate or normal cone, so Lemma L1(2) is
  proved in `x`-space (descent lemma, proximal points by the Banach fixed-point theorem, limit
  along an ultrafilter) and Lemma L3(1)–(3) by a Dini-derivative polar comparison followed by an
  elementary direction analysis at the evaluation point. Since Phase 13 (see `HISTORY.md`) the
  paper's proofs of Theorem L1 Part (2) and Theorem L3 Parts (1)–(3) are written along exactly
  these routes; the earlier arguments (conjugate `ψ` + Arzelà–Ascoli for L1; arrival-time
  function + eikonal for L3) are gone, respectively moved to the paper's appendix as
  Theorem L3 Part (4). The written proofs are hand transcriptions: Lean certifies the
  *statements*, and would not detect a slip in the written text. Dictionary:

  | Paper (proof of Theorem L1(2)) | Lean |
  |---|---|
  | (F1) descent lemma | `Smooth.lean`: `descent_upper`, `descent_lower` |
  | (F2) Moreau bound, `Ψ ≥ 0` | `moreau`, `psi_nonneg` |
  | (F3) dual PL | `dual_pl` |
  | (F4) two-point inequality | `two_point` |
  | (F5) monotonicity | `mono` |
  | (F6) proximal points, optimality inequality | `exists_prox`, `prox_unique`, `jopt` |
  | (F7) convex subclass | **not in Lean** |
  | Step 2.2: decay, sharp step | `ProxStep.lean`: `step_decay`, `sharp_incr`, `le_of_telescope`, `step_sharp` |
  | Step 2.3: mesh, selection, limit, two limit inequalities | `Reduction.lean`: `chain_dist`, `chain_grad`, `exists_net`, `exists_curve` |
  | Step 2.4: projection | `Reduction.lean`: `cyl`, `L1_normalised` |

  | Paper (proof of Theorem L3) | Lean |
  |---|---|
  | Part (1) Steps 1–3 (`Λ`, Dini derivative, boundary term) | `Polar.lean`: `law_cos`, `angle_le`, `Lam_incr`, `Lam_anti`, `nu_eta_le`, `Lam_le_zero` |
  | Part (1) Step 4 | `polar_tangent_bound`, `polar_first_coord_bound` |
  | Part (2) Step 1 (involute front `g`) | `L3.lean`: `gfun`, `hasDerivAt_gfun`, `gfun_le_u0`, `gfun_u0_le`, `xi_add_le` |
  | Part (2) Step 3, Cases 1–3 | `caseC`, `subcaseA`, `subcaseB`, `core` |
  | Part (4) (arrival-time picture, appendix) | **not in Lean** |

  Remaining differences: Lean normalises by scaling only; the paper's Theorem L1 Part (1)
  (Moreau equivalence), the convex half-space obstacle, Theorem L3 Part (4) and the "behaviour
  past `s_cut`" paragraph of Theorem L2 are not formalised; the written proof of Theorem L2 is
  the original one (its statements, not its steps, are formalised).
- **Lemma L4** follows the paper's construction, but the normal cone of `K_u` is never computed:
  the proof works with an arbitrary vector satisfying the normal-cone inequality and uses only
  the support function of the boundary curve (no Rockafellar calculus).
- `γ < 2 − q` is a hypothesis of `main_theorem` only because `main_of_statements` was stated
  that way; L1, L3 and L4 are proved for every `γ > 1`, and the assembly uses only `0 ≤ γ ≤ 2`.
- The normalisation `x₀ = e₁`, `∇f(x₀) = e₁` of the paper is replaced by scaling; no rotation or
  translation is used.

### What is still not formalised

Parts (II)–(IV) of Theorem MAIN (the three-phase diagram as a statement about `ρ`, strictness
`Φ > max{1−γq, γ−1}²` in Phase II, the convex class `ρ^cvx`, the Envelope-Theorem
characterisation); attainment of the maximum over `L` (L4(4)); Lemmas L6–L8; the appendix.
The files `PhaseBoundaries.lean`, `FiveLine.lean`, `OneDim.lean` below prove ingredients of
Parts (II)–(III) but they are not assembled into statements about `ρ`.

Toolchain: Lean `v4.36.0`, Mathlib `v4.36.0` (pinned in `lake-manifest.json`).

## Files and what they prove

All theorems listed are `sorry`-free and depend only on the standard axioms
`propext`, `Classical.choice`, `Quot.sound` (checked with `#print axioms`).

### `PLRate/PhaseBoundaries.lean` — Theorem L5(1) and eq. (crit-def)

- `Pcvx_gcvx`, `Pncvx_gncvx`: `γ_cvx(q)` and `γ_ncvx(q)` are roots of `P_cvx(·,q)` and `P_ncvx(·,q)`.
- `Pcvx_root_unique`, `Pncvx_root_unique`: they are the only roots with `γ > 1` (resp. `γ > 0`).
- `Pcvx_neg_iff`, `Pncvx_neg_iff`, `Pcvx_nonneg_iff`, `Pncvx_nonneg_iff`: sign of the two polynomials.
- `phase_order`: `1 < 2/(1+q) < γ_cvx(q) < γ_ncvx(q) < 2 − q`.
- `P_identity`: the polynomial identity used in the paper's proof.

### `PLRate/FiveLine.lean` — Theorem L5(2), arithmetic step

- `five_line_ncvx`, `five_line_cvx`: eqs. (5line-ncvx) and (5line-cvx).
- `phaseIII_ncvx`, `phaseIII_cvx`: for `γ ≥ γ_ncvx(q)` (resp. `γ ≥ γ_cvx(q)`), `f(x₁) ≤ (γ−1)² f(x₀)`.
- `sncvx_mem`, `scvx_mem`: the evaluation points lie in `[0, L]`.

**Hypotheses (not proved here; they are what Lemma L1(2) delivers)**, at the single
parameter `s = s_ncvx` (resp. `s_cvx`), for a point `w(s) = (w₁, w₂)`:
`‖w(s)‖ ≤ s`; the growing-sphere obstacle `‖w(s) − 2e₁‖ ≥ R̄(s)` (resp. the half-space
obstacle `w₁ ≤ −q̃Ls + (q̃/2)s²`); and the Moreau bound
`f(x₁) ≤ (q̃/2)(L−s)² + ½‖w(s) − x₁‖²`.

### `PLRate/OneDim.lean` — Proposition "Exactness in dimension d = 1"

A complete statement about functions, with no unproved hypothesis:

- `one_dim_upper`: for every differentiable `f : ℝ → ℝ` with 1-Lipschitz derivative,
  `f ≥ 0` and `f'(x)² ≥ 2 q f(x)`, every `x₀` and every `γ ∈ (0,2)`,
  `f(x₀ − γ f'(x₀)) ≤ max(1 − γq, γ − 1)² · f(x₀)`.
- `one_dim_attained`: a function of the class with `f(0) = 0` attains equality.

### `PLRate/ObstacleCurve.lean` — Theorem L2 (obstacle curve), Parts (1)–(2) and the sign structure of χ in Part (3)

Definitions transcribed from the paper (each docstring quotes the formula and its line in
`paper/main.tex`): `A`, `c`, `alphaq`, `omegaq`, `Rbar`, `F`, `abar`, `zbar`, `beta`,
`Theta`, `Tvec`, `Nvec`, `sigmaMax`, `kappa`, `nu`, `delta`, `scut`, `xi`, `chi`, `H`.
For `0 < q < 1`, `0 < L ≤ 1/q̃`:

- Domain facts and the sphere identity `‖z̄(s) − 2e₁‖ = R̄(s)` on `[0, L]` (`norm_zbar_sub`).
- `hasDerivAt_Rbar`, `hasDerivAt_RbarD`, `Rbar_RbarDD_identity`: `R̄' = 2q̃(L−s)/R̄`,
  `R̄ R̄'' − (1 − R̄'²) = −(2q̃+1)`.
- `Theta_eq`: the closed form `Θ(s) = ω_q Δφ(s) − arcsin(q̃L)`.
- `hasDerivAt_zbar`, `hasDerivWithinAt_zbar`, `norm_deriv_zbar`, `norm_derivWithin_zbar`:
  `z̄' = T = (sin Θ, cos Θ)` and unit speed on `[0, L]` (one-sided at `s = 0` when `L = 1/q̃`).
- `hasDerivAt_Theta`, `kappa_eq`, `kappa_pos`, `strictMonoOn_Theta`: `Θ' = κ = (2q̃+1)/σ_max > 0`.
- `hasDerivAt_Tvec`, `hasDerivAt_Nvec`: Frenet equations.
- `inner_twoE1_sub_zbar_Tvec`, `inner_twoE1_sub_zbar_Nvec`: the projection identities (proj-identities).
- `strictAntiOn_RbarD`, `strictAntiOn_nu`.
- `scut_mem`, `Theta_scut`, `Theta_eq_zero_iff`, `existsUnique_scut`: `s_cut ∈ (0, L)` given by
  eq. (scut-formula) is the unique zero of `Θ` on `[0, L]`.
- `Tvec_sign_of_lt_scut`, `Tvec_scut`, `zbar2_scut`: `T₁ < 0 < T₂` before `s_cut`,
  `T(s_cut) = (0,1)`, `z̄₂(s_cut) = 2q̃(L − s_cut)`.
- `sin_Theta_pos_of_scut_lt`: the `T₁` half of "Behavior past `s_cut`" when `F(L) ≤ π`.
- `xi_zero`, `chi_zero`, `hasDerivAt_xi`, `hasDerivAt_chi`, `hasDerivAt_H`: `ξ(0) = −(γ−1)q̃L`,
  `χ(0) = (γ−1)√(1−q̃²L²)`, `ξ' = 1 + κχ`, `χ' = −κξ`, `H' = −q̃(L−s) + ξ`.
- `chi_sign_structure`, `chi_root_unique`, `chi_pos_of_no_zero_Ioc`, `xi_pos_after`: on
  `(0, s_cut]`, `χ` has at most one root `u_d`, with `χ > 0` before it, `χ < 0` after it,
  `ξ(u_d) = ‖z̄(u_d) − x₁‖ > 0`, and `ξ > 0` on `(u_d, s_cut]`; if `χ` has no root there, `χ > 0`
  on all of `(0, s_cut]`. These use only `γ > 1` (the hypothesis `γ < 2 − q` of the paper is kept
  in `chi_sign_structure` but is not used; `chi_sign_structure_of_one_lt` omits it).
- `xi_scut`: `ξ(s_cut) = z̄₂(s_cut) = 2q̃(L − s_cut)`.

Not formalised from Theorem L2: `C^∞` regularity; the `g(s) = sin ᾱ − R̄'` half of
"Behavior past `s_cut`"; `F(L) ≤ π` for `q ≥ 1/17`. (The Branch A / Branch B dichotomy of
Part (3) is in `Branch.lean`.)

### `PLRate/Defs.lean` — the objects of the main theorem

Definitions only (see "What a reader has to trust"), plus the three intermediate statements
`L1Statement`, `L3Statement`, `L4Statement` from which the main theorem is assembled. These
three are proved (below), so they are not part of the trusted base.

### `PLRate/Branch.lean` — Theorem L2 Part (3): the Branch A / Branch B dichotomy

For `0 < q < 1 < γ`, `0 < L ≤ 1/q̃`:

- `existsUnique_branchA_root`: outside Branch B, `H'` has exactly one root with `χ > 0` in `(0, s_cut)`.
- `chi_pos_iff`: for `s ∈ (0, s_cut)`, `χ(s) > 0` iff `s` lies before every root of `χ`
  (so the Lean phrasing of Branch A agrees with the paper's `(0, min(u_d, s_cut))`).
- `Eexact_of_branchB`, `Eexact_of_branchA`: `E_exact` has the paper's value in each branch (the
  `Classical.choose` and `else 0` in the definition are never reached with a junk value).
- `u0`, `sstar`, `u0_mem`: `0 < u₀ ≤ s* < s_cut`.
- `Eexact_eq`: `E_exact = (q̃/2)(L − s*)² + ½(‖z̄(u₀) − x₁‖ + s* − u₀)²` in both branches.
- `chi_nonneg_u0`, `chi_pos_before_u0`, `stationarity_of_branchA/B`, `Eexact_pos`, `H_sstar_le`.

### `PLRate/Main.lean` — assembly

- `main_of_statements`: `L1Statement q → L3Statement q γ → L4Statement q γ →` the six
  conclusions of the main theorem. Also the quadratic `½‖x‖²` (value `(γ−1)²` at `L = 0`) and
  the lifting of a planar function to `ℝ^d`, `d ≥ 2`, through a linear isometry.

### Lemma L1(2): `StepFacts.lean`, `Smooth.lean`, `ProxStep.lean`, `Reduction.lean`, `L1.lean`

- `FPL.stepFacts` (`ProxStep.lean`): for every `f ∈ F_PL` on a real Hilbert space, with
  `u(x) = x − ∇f(x)` and `Ψ(x) = f(x) − ½‖∇f(x)‖²`: `Ψ ≥ 0`; the dual PL inequality
  `2 q̃ Ψ ≤ ‖∇f‖²`; the Moreau bound `f(y) ≤ Ψ(x) + ½‖y − u(x)‖²`; a two-point inequality
  (convexity of `ψ̃` in disguise); existence and uniqueness of proximal points; and for one
  proximal step the decay, the sharp length bound `‖Δu‖ ≤ √(2/q̃)(√Ψ − √Ψ')` and gradient bounds.
  `Smooth.lean` contains the descent lemma and its consequences.
- `L1Statement_of_stepFacts` (`Reduction.lean`): from those facts, the proximal chain, the
  mesh estimate, the limit curve (ultrafilter limit in a closed ball) and its projection to
  the plane `w(s) = (⟨z(s), e⟩, ‖z(s) − ⟨z(s), e⟩ e‖)`.
- `L1Statement_holds` (`L1.lean`): Lemma L1(2) for every `q ∈ (0,1)`, every `d`, every
  `f ∈ F_PL(ℝ^d)`.

### Lemma L3(3): `Polar.lean`, `L3.lean`

- `polar_tangent_bound`, `polar_first_coord_bound` (`Polar.lean`): for every admissible planar
  curve `w` and `t ∈ [0, s_cut]`, `⟨w(t) − z̄(t), T(t)⟩ ≤ 0` and `w₁(t) ≤ z̄₁(t)`.
- `L3Statement_holds` (`L3.lean`): for every admissible `w` there is `s ∈ [0, L]` (namely
  `s = s*`) with `(q̃/2)(L − s)² + ½‖w(s) − x₁‖² ≤ E_exact`. Holds for every `γ > 1`.

### Lemma L4(1)–(3): `Envelope.lean`, `L4Defs.lean`, `L4Geom.lean`, `L4Normal.lean`, `L4Alg.lean`, `L4.lean`

- `envelope_FPL` (`Envelope.lean`): the hand-built Moreau-envelope lemma. For a compact convex
  `K` in a Hilbert space and a differentiable convex `ψ̃` with `ψ = ψ̃ − ¼‖·‖² ≥ 0` on `K`,
  vanishing somewhere on `K`, and `2 q̃ ψ(v) ≤ ‖∇ψ̃(v) − v/2 + n‖²` for every `v ∈ K` and every
  `n` in the normal cone of `K` at `v`: the function `f(x) = min_{v ∈ K} ψ(v) + ½‖x − v‖²`
  belongs to `F_PL(q)`, and wherever the first-order condition identifies the minimiser `v`,
  `f(x) = ψ(v) + ½‖x − v‖²` and `∇f(x) = x − v`.
- `L4Geom.lean`: the domain `K_u = conv(γ_bdy([0, L]))` is compact and convex; the half-plane
  facts (`v₁ ≤ 0`, `0 ≤ σ ≤ σ(0) < σ_max`, below the chord); `ψ̃` is `C¹` and convex with the
  paper's gradient; the identities for `ψ`; `ψ ≥ 0` on `K_u`, `ψ(p_end) = 0`; and the margin
  inequality `2 q̃ ψ ≤ ‖∇ψ̃ − v/2‖²` (paper Part (2), cases (a)–(b)). Contains a proof that the
  convex hull of a compact set in a finite-dimensional space is compact (not in Mathlib).
- `psi_PL_of` (`L4Normal.lean`): the same inequality with any normal-cone vector added (paper
  Part (2), cases (c)–(e)).
- `L4Statement_holds` (`L4.lean`): for every `L ∈ (0, 1/q̃]` there are `f ∈ F_PL(ℝ²)` and `x₀`
  with `f(x₀) > 0` and `f(x₀ − γ∇f(x₀)) / f(x₀) = E_exact / (½ + (q̃/2)L²)`.
  Holds for every `γ > 1`.

## Building

```bash
cd lean
lake exe cache get   # downloads prebuilt Mathlib (several GB)
lake build           # builds everything and prints the `#print axioms` lines
```

`PLRate.lean` imports every module; `PLRate/MainTheorem.lean` ends with
`#print axioms PLRate.main_theorem`. A full build from a warm Mathlib cache takes a few minutes.

The development is not built in CI (it needs Mathlib).
