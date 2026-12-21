/-
Definitions for the main theorem (Theorem `thm:MAIN`, Part (I), paper/main.tex l.134–152):
the function class `F_PL`, the worst-case contraction factor `ρ_PL(γ, q)`, the two-branch
objective `E_exact(γ, q, L)`, the ratio `R(γ, q, L)` and `Φ(γ, q)`; and the three statements
(Lemmas L1(2), L3(3), L4(1)–(3)) from which the main theorem is assembled in `Main.lean`.

THIS FILE IS THE TRUSTED BASE: a reader who wants to know what the final Lean theorem says
needs to check the definitions in this file (and the curve definitions at the top of
`ObstacleCurve.lean`) against the paper.  Nothing is proved here.
-/
import Mathlib
import PLRate.ObstacleCurve

namespace PLRate

open Set Real
open PLRate.Curve

/-- The Euclidean plane `ℝ²`. -/
abbrev E2 : Type := EuclideanSpace ℝ (Fin 2)

/-! ## The function class and the contraction factor (paper/main.tex l.89–101) -/

/-- The class `F_PL` of the paper (l.89–94) on a real Hilbert space `E`:
everywhere differentiable `f : E → ℝ` with
(i)   `inf f = 0`  (stated as: `f ≥ 0` and `f` takes arbitrarily small values),
(ii)  `‖∇f(x) − ∇f(y)‖ ≤ ‖x − y‖`,
(iii) `‖∇f(x)‖² ≥ 2 q f(x)`.
The paper takes `E = ℝ^d`, i.e. `EuclideanSpace ℝ (Fin d)`. -/
structure FPL {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
    (q : ℝ) (f : E → ℝ) : Prop where
  diff : Differentiable ℝ f
  smooth : ∀ x y, ‖gradient f x - gradient f y‖ ≤ ‖x - y‖
  nonneg : ∀ x, 0 ≤ f x
  inf_zero : ∀ ε > 0, ∃ x, f x < ε
  pl : ∀ x, 2 * q * f x ≤ ‖gradient f x‖ ^ 2

/-- The set of one-step ratios `f(x₀ − γ∇f(x₀)) / f(x₀)` in dimension `d`
(eq. (rho-def), l.100, restricted to a fixed `d`). -/
def rhoSetD (d : ℕ) (q γ : ℝ) : Set ℝ :=
  {r | ∃ f : EuclideanSpace ℝ (Fin d) → ℝ, FPL q f ∧
        ∃ x₀, 0 < f x₀ ∧ r = f (x₀ - γ • gradient f x₀) / f x₀}

/-- The set of one-step ratios over all dimensions `d ≥ 1` (eq. (rho-def), l.100). -/
def rhoSet (q γ : ℝ) : Set ℝ := {r | ∃ d : ℕ, 1 ≤ d ∧ r ∈ rhoSetD d q γ}

/-- `ρ_PL(γ, q)` (eq. (rho-def), l.100): the supremum of `rhoSet`. -/
noncomputable def rho (q γ : ℝ) : ℝ := sSup (rhoSet q γ)

/-- `ρ_PL^{(d)}(γ, q)`: the dimension-`d` restriction. -/
noncomputable def rhoD (d : ℕ) (q γ : ℝ) : ℝ := sSup (rhoSetD d q γ)

/-! ## The two-branch objective `E_exact` (Theorem L2(3), paper/main.tex l.446–455) -/

/-- Branch B of Theorem L2(3): the root `u_d` of `χ` exists in `(0, s_cut)` and
`R_d := ‖z̄(u_d) − x₁‖ ≤ q̃ (L − u_d)`. -/
def BranchB (q γ L : ℝ) : Prop :=
  ∃ u ∈ Ioo 0 (scut q L), chi q γ L u = 0 ∧ ‖zbar q L u - x1 γ‖ ≤ qt q * (L - u)

/-- The Branch A condition on `s`: `s ∈ (0, s_cut)`, `χ(s) > 0` and `H'(s) = 0`,
where `H'(s) = −q̃(L − s) + ξ(s)`.

The paper asks for the root of `H'` in `(0, min(u_d, s_cut))`.  By the sign structure of `χ`
(`chi_sign_structure`, `chi_pos_of_no_zero_Ioc` in `ObstacleCurve.lean`), for `s ∈ (0, s_cut)`
the condition `s < u_d` (or: `u_d` does not exist) is equivalent to `χ(s) > 0`. -/
def IsBranchARoot (q γ L s : ℝ) : Prop :=
  s ∈ Ioo 0 (scut q L) ∧ 0 < chi q γ L s ∧ xi q γ L s = qt q * (L - s)

open Classical in
/-- `E_exact(γ, q, L)` for `L > 0` (Theorem L2(3)):
* Branch B: `(q/2) (R_d + L − u_d)²`;
* Branch A (otherwise): `H(s*)`, with `s*` the root of `H'` described by `IsBranchARoot`.
Uniqueness of `u_d` and of `s*`, and existence of `s*` in Branch A, are theorems
(`chi_root_unique` in `ObstacleCurve.lean`, and `Branch.lean`). The final `else 0` never
occurs for `0 < q < 1 < γ`, `0 < L ≤ 1/q̃`. -/
noncomputable def Eexact (q γ L : ℝ) : ℝ :=
  if h : BranchB q γ L then
    q / 2 * (‖zbar q L h.choose - x1 γ‖ + L - h.choose) ^ 2
  else if h' : ∃ s, IsBranchARoot q γ L s then
    H q γ L h'.choose
  else 0

/-- The normalised ratio `R(γ, q, L) := E_exact(γ, q, L) / (1/2 + (q̃/2) L²)` for `L > 0`,
and `R(γ, q, 0) := (γ − 1)²` (l.132; equivalently `E_exact(γ, q, 0) := (γ−1)²/2`, l.518). -/
noncomputable def Rratio (q γ L : ℝ) : ℝ :=
  if L = 0 then (γ - 1) ^ 2 else Eexact q γ L / f0 q L

/-- `Φ(γ, q) := sup_{L ∈ [0, 1/q̃]} R(γ, q, L)` (eq. (main-phi), l.150, and (all-d-ub), l.516). -/
noncomputable def Phi (q γ : ℝ) : ℝ := sSup (Rratio q γ '' Icc 0 (1 / qt q))

/-! ## The three statements the main theorem is assembled from -/

/-- **Lemma L1(2)** (proximal curve reduction, l.278–300), without the normalisation
`x₀ = e₁`, `∇f(x₀) = e₁`: the normalised function is `y ↦ r⁻² f(u₀ + r Qᵀ y)` with
`r = ‖∇f(x₀)‖`, so all function values scale by `r²`.

For every `f ∈ F_PL(ℝ^d)`, every `x₀` with `f(x₀) > 0` and every real `γ` there are
`L ∈ [0, 1/q̃]` with `f(x₀) = r² (1/2 + (q̃/2)L²)` and a 1-Lipschitz planar curve
`w : [0, L] → ℝ × [0, ∞)`, `w(0) = 0`, with the growing-sphere obstacle
`‖w(s) − 2e₁‖ ≥ R̄(s)` and the Moreau upper bound
`f(x₀ − γ∇f(x₀)) ≤ r² ((q̃/2)(L − s)² + ½‖w(s) − (1−γ)e₁‖²)` for every `s ∈ [0, L]`. -/
def L1Statement (q : ℝ) : Prop :=
  ∀ (d : ℕ) (f : EuclideanSpace ℝ (Fin d) → ℝ), FPL q f → ∀ x₀, 0 < f x₀ → ∀ γ : ℝ,
    ∃ L, 0 ≤ L ∧ L ≤ 1 / qt q ∧ f x₀ = ‖gradient f x₀‖ ^ 2 * f0 q L ∧
      ∃ w : ℝ → E2, w 0 = 0 ∧ LipschitzOnWith 1 w (Icc 0 L) ∧
        (∀ s ∈ Icc 0 L, 0 ≤ w s 1) ∧
        (∀ s ∈ Icc 0 L, Rbar q L s ≤ ‖w s - twoE1‖) ∧
        ∀ s ∈ Icc 0 L, f (x₀ - γ • gradient f x₀) ≤
          ‖gradient f x₀‖ ^ 2 * (qt q / 2 * (L - s) ^ 2 + 1 / 2 * ‖w s - x1 γ‖ ^ 2)

/-- **Lemma L3(3)** (involute reachability upper bound, l.503–519), in the form used by the
main theorem: for every admissible planar curve `w` (1-Lipschitz on `[0, L]`, `w(0) = 0`,
`w₂ ≥ 0`, outside the growing sphere), some `s ∈ [0, L]` (the paper takes `s = s*`) has
`(q̃/2)(L − s)² + ½‖w(s) − x₁‖² ≤ E_exact(γ, q, L)`. -/
def L3Statement (q γ : ℝ) : Prop :=
  ∀ L, 0 < L → L ≤ 1 / qt q → ∀ w : ℝ → E2, w 0 = 0 → LipschitzOnWith 1 w (Icc 0 L) →
    (∀ s ∈ Icc 0 L, 0 ≤ w s 1) → (∀ s ∈ Icc 0 L, Rbar q L s ≤ ‖w s - twoE1‖) →
    ∃ s ∈ Icc 0 L, qt q / 2 * (L - s) ^ 2 + 1 / 2 * ‖w s - x1 γ‖ ^ 2 ≤ Eexact q γ L

/-- **Lemma L4(1)–(3)** (the planar extremiser, l.602–608), in the form used by the main
theorem: for every `L ∈ (0, 1/q̃]` some `f ∈ F_PL(ℝ²)` and `x₀` with `f(x₀) > 0` have
`f(x₀ − γ∇f(x₀)) / f(x₀) = E_exact(γ, q, L) / (1/2 + (q̃/2)L²)`. -/
def L4Statement (q γ : ℝ) : Prop :=
  ∀ L, 0 < L → L ≤ 1 / qt q → ∃ f : E2 → ℝ, FPL q f ∧
    ∃ x₀, 0 < f x₀ ∧ f (x₀ - γ • gradient f x₀) / f x₀ = Eexact q γ L / f0 q L

end PLRate
