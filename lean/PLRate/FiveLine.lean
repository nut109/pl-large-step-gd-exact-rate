/-
The "five-line" Phase III bounds of the paper (Theorem `thm:L5`, Part (2)),
for EVERY q ∈ (0,1), γ > 1, L ≥ 0.

What is proved here is the real-arithmetic step of that proof:
  IF a point w(s) = (w₁, w₂) satisfies, at the specific parameter s = s_ncvx
  (resp. s = s_cvx),
     ‖w(s)‖ ≤ s                               (1-Lipschitz curve from the origin),
     ‖w(s) − 2e₁‖ ≥ R̄(s)                       (growing-sphere obstacle, eq. (growing-sphere))
       resp.  w₁(s) ≤ −q̃ L s + (q̃/2) s²        (half-space obstacle, convex class),
     f(x₁) ≤ (q̃/2)(L−s)² + ½‖w(s) − x₁‖²       (Moreau bound, eq. (L5-moreau)),
  THEN  f(x₁) − (γ−1)² f(x₀) ≤ −γ q L² / (2(1−q)·D) · P(γ,q),
  and hence f(x₁) ≤ (γ−1)² f(x₀) once γ ≥ γ_ncvx(q) (resp. γ ≥ γ_cvx(q)).

The three hypotheses are exactly what Lemma L1(2) of the paper delivers.
They are HYPOTHESES here: this file does not prove Lemma L1.
-/
import PLRate.PhaseBoundaries

namespace PLRate

open Real

/-- `q̃ = q/(1−q)`. -/
noncomputable def qt (q : ℝ) : ℝ := q / (1 - q)

/-- `f(x₀) = ½ + (q̃/2) L²` under the normalisation of Lemma L1(2). -/
noncomputable def f0 (q L : ℝ) : ℝ := 1 / 2 + qt q / 2 * L ^ 2

/-- `R̄(s)² = 4 (1 + q̃ L s − (q̃/2) s²)`  (paper eq. (growing-sphere), squared). -/
noncomputable def Rbar2 (q L s : ℝ) : ℝ := 4 * (1 + qt q * L * s - qt q / 2 * s ^ 2)

/-- `s_ncvx = 2γqL / ((1+q)γ + 1 − q)`. -/
noncomputable def sncvx (q γ L : ℝ) : ℝ := 2 * γ * q * L / ((1 + q) * γ + 1 - q)

/-- `s_cvx = γqL / (1 − q + γq)`. -/
noncomputable def scvx (q γ L : ℝ) : ℝ := γ * q * L / (1 - q + γ * q)

variable {q γ L : ℝ}

theorem qt_pos (hq0 : 0 < q) (hq1 : q < 1) : 0 < qt q := div_pos hq0 (by linarith)

/-- The evaluation point `s_ncvx` lies in `[0, L]`. -/
theorem sncvx_mem (hq0 : 0 < q) (hq1 : q < 1) (hγ : 0 < γ) (hL : 0 ≤ L) :
    0 ≤ sncvx q γ L ∧ sncvx q γ L ≤ L := by
  have hD : 0 < (1 + q) * γ + 1 - q := by nlinarith
  unfold sncvx
  refine ⟨div_nonneg (by positivity) hD.le, ?_⟩
  rw [div_le_iff₀ hD]
  nlinarith [mul_nonneg hL (mul_pos (sub_pos.mpr hq1) (by linarith : (0 : ℝ) < γ + 1)).le]

/-- The evaluation point `s_cvx` lies in `[0, L]`. -/
theorem scvx_mem (hq0 : 0 < q) (hq1 : q < 1) (hγ : 0 < γ) (hL : 0 ≤ L) :
    0 ≤ scvx q γ L ∧ scvx q γ L ≤ L := by
  have hD : 0 < 1 - q + γ * q := by nlinarith
  unfold scvx
  refine ⟨div_nonneg (by positivity) hD.le, ?_⟩
  rw [div_le_iff₀ hD]
  nlinarith [mul_nonneg hL (sub_pos.mpr hq1).le]

/-- **Theorem L5(2), general class, eq. (5line-ncvx)** — arithmetic step. -/
theorem five_line_ncvx (hq0 : 0 < q) (hq1 : q < 1) (hγ : 1 < γ)
    (w₁ w₂ fx₁ : ℝ)
    (hlip : w₁ ^ 2 + w₂ ^ 2 ≤ sncvx q γ L ^ 2)
    (hsph : Rbar2 q L (sncvx q γ L) ≤ (w₁ - 2) ^ 2 + w₂ ^ 2)
    (hmor : fx₁ ≤ qt q / 2 * (L - sncvx q γ L) ^ 2
              + 1 / 2 * (w₁ ^ 2 + w₂ ^ 2 + 2 * (γ - 1) * w₁ + (γ - 1) ^ 2)) :
    fx₁ - (γ - 1) ^ 2 * f0 q L
      ≤ -(γ * q * L ^ 2) / (2 * (1 - q) * ((1 + q) * γ + 1 - q)) * Pncvx γ q := by
  have hD : 0 < (1 + q) * γ + 1 - q := by nlinarith
  have h1q : 0 < 1 - q := by linarith
  set s := sncvx q γ L with hs
  -- squared sphere obstacle ⇒ linear bound on w₁
  have hw1 : w₁ ≤ (w₁ ^ 2 + w₂ ^ 2) / 4 - qt q * L * s + qt q / 2 * s ^ 2 := by
    unfold Rbar2 at hsph; nlinarith
  have hγ1 : 0 ≤ γ - 1 := by linarith
  have hQ : fx₁ ≤ qt q / 2 * (L - s) ^ 2 + 1 / 2 * (γ - 1) ^ 2 + (γ + 1) / 4 * s ^ 2
              + (γ - 1) * (-(qt q * L * s) + qt q / 2 * s ^ 2) := by
    have a := mul_le_mul_of_nonneg_left hw1 hγ1
    have b := mul_le_mul_of_nonneg_left hlip (by linarith : (0 : ℝ) ≤ (γ + 1) / 4)
    nlinarith
  have key : ∀ D : ℝ, D ≠ 0 → D = (1 + q) * γ + 1 - q →
      q / (1 - q) / 2 * (L - 2 * γ * q * L / D) ^ 2 + 1 / 2 * (γ - 1) ^ 2
          + (γ + 1) / 4 * (2 * γ * q * L / D) ^ 2
          + (γ - 1) * (-(q / (1 - q) * L * (2 * γ * q * L / D))
              + q / (1 - q) / 2 * (2 * γ * q * L / D) ^ 2)
          - (γ - 1) ^ 2 * (1 / 2 + q / (1 - q) / 2 * L ^ 2)
        = -(γ * q * L ^ 2) / (2 * (1 - q) * D) * Pncvx γ q := by
    intro D hD0 hDe
    have h1q' : 1 - q ≠ 0 := h1q.ne'
    unfold Pncvx
    field_simp
    subst hDe
    ring
  have hid := key _ hD.ne' rfl
  have hs' : s = 2 * γ * q * L / ((1 + q) * γ + 1 - q) := rfl
  rw [← hs'] at hid
  unfold f0 qt at *
  linarith

/-- **Theorem L5(2), convex class, eq. (5line-cvx)** — arithmetic step. -/
theorem five_line_cvx (hq0 : 0 < q) (hq1 : q < 1) (hγ : 1 < γ)
    (w₁ w₂ fx₁ : ℝ)
    (hlip : w₁ ^ 2 + w₂ ^ 2 ≤ scvx q γ L ^ 2)
    (hhalf : w₁ ≤ -(qt q * L * scvx q γ L) + qt q / 2 * scvx q γ L ^ 2)
    (hmor : fx₁ ≤ qt q / 2 * (L - scvx q γ L) ^ 2
              + 1 / 2 * (w₁ ^ 2 + w₂ ^ 2 + 2 * (γ - 1) * w₁ + (γ - 1) ^ 2)) :
    fx₁ - (γ - 1) ^ 2 * f0 q L
      ≤ -(γ * q * L ^ 2) / (2 * (1 - q) * (1 - q + γ * q)) * Pcvx γ q := by
  have hD : 0 < 1 - q + γ * q := by nlinarith
  have h1q : 0 < 1 - q := by linarith
  set s := scvx q γ L with hs
  have hγ1 : 0 ≤ γ - 1 := by linarith
  have hQ : fx₁ ≤ qt q / 2 * (L - s) ^ 2 + 1 / 2 * (γ - 1) ^ 2 + 1 / 2 * s ^ 2
              + (γ - 1) * (-(qt q * L * s) + qt q / 2 * s ^ 2) := by
    have a := mul_le_mul_of_nonneg_left hhalf hγ1
    nlinarith
  have key : ∀ D : ℝ, D ≠ 0 → D = 1 - q + γ * q →
      q / (1 - q) / 2 * (L - γ * q * L / D) ^ 2 + 1 / 2 * (γ - 1) ^ 2
          + 1 / 2 * (γ * q * L / D) ^ 2
          + (γ - 1) * (-(q / (1 - q) * L * (γ * q * L / D))
              + q / (1 - q) / 2 * (γ * q * L / D) ^ 2)
          - (γ - 1) ^ 2 * (1 / 2 + q / (1 - q) / 2 * L ^ 2)
        = -(γ * q * L ^ 2) / (2 * (1 - q) * D) * Pcvx γ q := by
    intro D hD0 hDe
    have h1q' : 1 - q ≠ 0 := h1q.ne'
    unfold Pcvx
    field_simp
    subst hDe
    ring
  have hid := key _ hD.ne' rfl
  have hs' : s = γ * q * L / (1 - q + γ * q) := rfl
  rw [← hs'] at hid
  unfold f0 qt at *
  linarith

/-- **Phase III, general class**: for `γ ≥ γ_ncvx(q)` the obstacle inequalities force
`f(x₁) ≤ (γ−1)² f(x₀)`. -/
theorem phaseIII_ncvx (hq0 : 0 < q) (hq1 : q < 1) (hγ : gncvx q ≤ γ)
    (w₁ w₂ fx₁ : ℝ)
    (hlip : w₁ ^ 2 + w₂ ^ 2 ≤ sncvx q γ L ^ 2)
    (hsph : Rbar2 q L (sncvx q γ L) ≤ (w₁ - 2) ^ 2 + w₂ ^ 2)
    (hmor : fx₁ ≤ qt q / 2 * (L - sncvx q γ L) ^ 2
              + 1 / 2 * (w₁ ^ 2 + w₂ ^ 2 + 2 * (γ - 1) * w₁ + (γ - 1) ^ 2)) :
    fx₁ ≤ (γ - 1) ^ 2 * f0 q L := by
  have hγ1 : 1 < γ := lt_of_lt_of_le (one_lt_gncvx hq0 hq1) hγ
  have hP : 0 ≤ Pncvx γ q := (Pncvx_nonneg_iff hq0 hq1 (by linarith)).mpr hγ
  have h := five_line_ncvx hq0 hq1 hγ1 w₁ w₂ fx₁ hlip hsph hmor
  have hD : 0 < (1 + q) * γ + 1 - q := by nlinarith
  have hc : -(γ * q * L ^ 2) / (2 * (1 - q) * ((1 + q) * γ + 1 - q)) ≤ 0 := by
    apply div_nonpos_of_nonpos_of_nonneg
    · nlinarith [mul_nonneg (mul_nonneg (by linarith : (0 : ℝ) ≤ γ) hq0.le) (sq_nonneg L)]
    · have : 0 < 1 - q := by linarith
      positivity
  nlinarith [mul_nonneg_of_nonpos_of_nonpos hc (neg_nonpos.mpr hP)]

/-- **Phase III, convex class**: for `γ ≥ γ_cvx(q)` the obstacle inequalities force
`f(x₁) ≤ (γ−1)² f(x₀)`. -/
theorem phaseIII_cvx (hq0 : 0 < q) (hq1 : q < 1) (hγ : gcvx q ≤ γ)
    (w₁ w₂ fx₁ : ℝ)
    (hlip : w₁ ^ 2 + w₂ ^ 2 ≤ scvx q γ L ^ 2)
    (hhalf : w₁ ≤ -(qt q * L * scvx q γ L) + qt q / 2 * scvx q γ L ^ 2)
    (hmor : fx₁ ≤ qt q / 2 * (L - scvx q γ L) ^ 2
              + 1 / 2 * (w₁ ^ 2 + w₂ ^ 2 + 2 * (γ - 1) * w₁ + (γ - 1) ^ 2)) :
    fx₁ ≤ (γ - 1) ^ 2 * f0 q L := by
  have hγ1 : 1 < γ := lt_of_lt_of_le (one_lt_gcvx hq0 hq1) hγ
  have hP : 0 ≤ Pcvx γ q := (Pcvx_nonneg_iff hq0 hq1 hγ1).mpr hγ
  have h := five_line_cvx hq0 hq1 hγ1 w₁ w₂ fx₁ hlip hhalf hmor
  have hD : 0 < 1 - q + γ * q := by nlinarith
  have hc : -(γ * q * L ^ 2) / (2 * (1 - q) * (1 - q + γ * q)) ≤ 0 := by
    apply div_nonpos_of_nonpos_of_nonneg
    · nlinarith [mul_nonneg (mul_nonneg (by linarith : (0 : ℝ) ≤ γ) hq0.le) (sq_nonneg L)]
    · have : 0 < 1 - q := by linarith
      positivity
  nlinarith [mul_nonneg_of_nonpos_of_nonpos hc (neg_nonpos.mpr hP)]

end PLRate
