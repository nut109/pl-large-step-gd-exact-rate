# Lean 4 formal proofs (`lean/`)

A small Lean 4 + Mathlib development that formally proves some self-contained parts of the
paper **for every `q ∈ (0,1)`** (and every `L`, `γ` in the stated ranges), where the
exact-arithmetic scripts in `code/` only check particular parameter values.

**What this is not.** It is not a formalisation of the main theorem. The core of the upper
bound (Lemma L1, the Moreau/proximal-curve reduction, and Lemma L3, the reachability bound)
and the attainment (Lemma L4) are not formalised. Where a file uses a consequence of those
lemmas, it appears as an explicit hypothesis of the Lean theorem and is listed below.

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
"Behavior past `s_cut`"; `F(L) ≤ π` for `q ≥ 1/17`; the Branch A / Branch B dichotomy of
Part (3).

## Building

```bash
cd lean
lake exe cache get   # downloads prebuilt Mathlib (several GB)
lake build
```

The development is not built in CI.
