/-
Algebraic identities used to evaluate the planar extremiser of Lemma L4 at `x₀ = e₁` and at
`x₁ = (1 - γ) e₁` (paper, proof of Theorem L4 Part (3), main.tex l.655-659).

Everything here is elementary plane geometry in the orthonormal frame `(T(u), N(u))`; no
property of the convex domain `K` is used.
-/
import Mathlib
import PLRate.Branch
import PLRate.L4Defs

open Set Real

namespace PLRate

open PLRate.Curve

namespace L4

variable {q γ L u τ : ℝ}

theorem inner_E2 (a b : E2) : inner ℝ a b = a 0 * b 0 + a 1 * b 1 := by
  rw [PiLp.inner_apply, Fin.sum_univ_two]; simp; ring

/-- Parseval identity in the orthonormal frame `(T(u), N(u))`. -/
theorem inner_frame (q L u : ℝ) (a d : E2) :
    inner ℝ a d = inner ℝ a (Tvec q L u) * inner ℝ d (Tvec q L u)
      + inner ℝ a (Nvec q L u) * inner ℝ d (Nvec q L u) := by
  have h := sin_sq_add_cos_sq (Theta q L u)
  simp only [inner_E2, Tvec, Nvec]
  simp
  linear_combination (-(a 0 * d 0) - a 1 * d 1) * h

theorem tco_seg (q L u τ : ℝ) : tco q L u (zbar q L u + τ • Tvec q L u) = τ := by
  unfold tco
  rw [add_sub_cancel_left, inner_smul_left, real_inner_self_eq_norm_sq, norm_Tvec]
  simp

theorem sco_seg (q L u τ : ℝ) : sco q L u (zbar q L u + τ • Tvec q L u) = 0 := by
  unfold sco
  rw [add_sub_cancel_left, inner_smul_left, inner_Tvec_Nvec]
  simp

theorem twoE1_eq : twoE1 = (2 : ℝ) • e1 := by
  unfold twoE1 e1; ext i; fin_cases i <;> simp

theorem e1_sub_smul (γ : ℝ) : e1 - γ • e1 = x1 γ := by
  unfold e1 x1; ext i; fin_cases i <;> simp

theorem norm_e1 : ‖e1‖ = 1 := by
  unfold e1; rw [norm_vec2]; simp

/-- The vector `x₁ - v/2 - ∇ψ̃(v)` at `v = z̄(u) + τ T(u)`, `τ ≥ 0`, written with
`∇ψ̃(v) = avec v + v/2`. -/
noncomputable def Wvec (q γ L u τ : ℝ) : E2 :=
  x1 γ - (1 / 2 : ℝ) • (zbar q L u + τ • Tvec q L u)
    - (avec q L u (zbar q L u + τ • Tvec q L u) + (1 / 2 : ℝ) • (zbar q L u + τ • Tvec q L u))

theorem Wvec_eq (hτ : 0 ≤ τ) :
    Wvec q γ L u τ = -(zbar q L u - x1 γ) - (1 / 2 : ℝ) • (twoE1 - zbar q L u)
      - ((qt q + 1) * τ) • Tvec q L u := by
  unfold Wvec avec
  rw [tco_seg, max_eq_right hτ, twoE1_eq]
  module

/-- Tangential and normal components of `Wvec` (main.tex l.659): the tangential one is
`-(ξ(u) - q̃(L-u) + (q̃+1)τ)` and the normal one is `-(χ(u) + σ_max(u)/2)`. -/
theorem inner_Wvec (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hu : u ∈ Icc 0 L) (hτ : 0 ≤ τ) (d : E2) :
    inner ℝ (Wvec q γ L u τ) d =
      -(xi q γ L u - qt q * (L - u) + (qt q + 1) * τ) * inner ℝ d (Tvec q L u)
        - (chi q γ L u + sigmaMax q L u / 2) * inner ℝ d (Nvec q L u) := by
  have hT := (inner_twoE1_sub_zbar_Tvec hq0 hq1 hL0 hL1 hu)
  have hT' : inner ℝ (twoE1 - zbar q L u) (Tvec q L u) = -(2 * qt q * (L - u)) := hT.1.trans hT.2
  have hN := inner_twoE1_sub_zbar_Nvec q L u
  have hTT : inner ℝ (Tvec q L u) (Tvec q L u) = 1 := by
    rw [real_inner_self_eq_norm_sq, norm_Tvec]; norm_num
  have hTN := inner_Tvec_Nvec q L u
  rw [inner_frame q L u (Wvec q γ L u τ) d, Wvec_eq hτ]
  unfold xi chi
  simp only [inner_sub_left, inner_neg_left, inner_smul_left, hT', hN, hTT, hTN]
  simp only [inner_sub_left] at hT' hN
  simp
  ring

/-- `‖x₁ - (z̄(u) + τ T(u))‖² = ‖z̄(u) - x₁‖² + 2 τ ξ(u) + τ²`. -/
theorem norm_x1_sub_seg_sq (q γ L u τ : ℝ) :
    ‖x1 γ - (zbar q L u + τ • Tvec q L u)‖ ^ 2 =
      ‖zbar q L u - x1 γ‖ ^ 2 + 2 * τ * xi q γ L u + τ ^ 2 := by
  have h : x1 γ - (zbar q L u + τ • Tvec q L u) = -((zbar q L u - x1 γ) + τ • Tvec q L u) := by
    module
  rw [h, norm_neg, norm_add_sq_real, inner_smul_right, norm_smul, norm_Tvec]
  unfold xi
  simp
  ring

end L4

end PLRate
