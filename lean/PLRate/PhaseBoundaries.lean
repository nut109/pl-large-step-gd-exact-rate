/-
Phase boundaries of the paper (Theorem `thm:L5`, Part (1), and eq. (crit-def)).

Everything here is a statement about real numbers, for EVERY q ∈ (0,1).
Nothing in this file depends on the function class or on Lemmas L1–L4.
-/
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Tactic

namespace PLRate

open Real

/-- `P_ncvx(γ,q) = (1+q)γ² − (1+q)γ − 2(1−q)`  (paper eq. (P-polys)). -/
def Pncvx (γ q : ℝ) : ℝ := (1 + q) * γ ^ 2 - (1 + q) * γ - 2 * (1 - q)

/-- `P_cvx(γ,q) = qγ² + (1−2q)γ − 2(1−q)`  (paper eq. (P-polys)). -/
def Pcvx (γ q : ℝ) : ℝ := q * γ ^ 2 + (1 - 2 * q) * γ - 2 * (1 - q)

/-- cusp step size `2/(1+q)`. -/
noncomputable def gcusp (q : ℝ) : ℝ := 2 / (1 + q)

/-- `γ_cvx(q) = (2q − 1 + √(1+4q−4q²)) / (2q)`  (paper eq. (crit-def)). -/
noncomputable def gcvx (q : ℝ) : ℝ := (2 * q - 1 + sqrt (1 + 4 * q - 4 * q ^ 2)) / (2 * q)

/-- `γ_ncvx(q) = (1 + √((9−7q)/(1+q))) / 2`  (paper eq. (crit-def)). -/
noncomputable def gncvx (q : ℝ) : ℝ := (1 + sqrt ((9 - 7 * q) / (1 + q))) / 2

variable {q γ : ℝ}

/-- The polynomial identity used in the proof of Theorem L5(1). -/
theorem P_identity (γ q : ℝ) :
    q * Pncvx γ q - (1 + q) * Pcvx γ q = (q - 1) * ((1 + q) * γ - 2) := by
  unfold Pncvx Pcvx; ring

/-- `γ_cvx(q)` is a root of `P_cvx(·,q)`. -/
theorem Pcvx_gcvx (hq0 : 0 < q) (hq1 : q < 1) : Pcvx (gcvx q) q = 0 := by
  have hpos : (0 : ℝ) ≤ 1 + 4 * q - 4 * q ^ 2 := by nlinarith
  have hq : q ≠ 0 := ne_of_gt hq0
  unfold Pcvx gcvx
  set s := sqrt (1 + 4 * q - 4 * q ^ 2) with hsd
  have hs : s ^ 2 = 1 + 4 * q - 4 * q ^ 2 := sq_sqrt hpos
  field_simp
  linear_combination hs

/-- `γ_ncvx(q)` is a root of `P_ncvx(·,q)`. -/
theorem Pncvx_gncvx (hq0 : 0 < q) (hq1 : q < 1) : Pncvx (gncvx q) q = 0 := by
  have h1 : (0 : ℝ) < 1 + q := by linarith
  have hpos : (0 : ℝ) ≤ (9 - 7 * q) / (1 + q) := by
    apply div_nonneg <;> linarith
  have hs : sqrt ((9 - 7 * q) / (1 + q)) ^ 2 = (9 - 7 * q) / (1 + q) := sq_sqrt hpos
  have hs' : (1 + q) * sqrt ((9 - 7 * q) / (1 + q)) ^ 2 = 9 - 7 * q := by
    rw [hs]; field_simp
  unfold Pncvx gncvx
  nlinarith [hs']

/-- Factorisation of `P_ncvx` around any root `g`. -/
theorem Pncvx_factor {g : ℝ} (hg : Pncvx g q = 0) (γ : ℝ) :
    Pncvx γ q = (1 + q) * (γ - g) * (γ + g - 1) := by
  unfold Pncvx at *; nlinarith [hg]

/-- Factorisation of `P_cvx` around any root `g`. -/
theorem Pcvx_factor {g : ℝ} (hg : Pcvx g q = 0) (γ : ℝ) :
    Pcvx γ q = (γ - g) * (q * (γ + g) + 1 - 2 * q) := by
  unfold Pcvx at *; nlinarith [hg]

theorem one_lt_gcusp (hq0 : 0 < q) (hq1 : q < 1) : 1 < gcusp q := by
  unfold gcusp
  rw [lt_div_iff₀ (by linarith)]
  linarith

theorem gcvx_pos (hq0 : 0 < q) (hq1 : q < 1) : 0 < gcvx q := by
  have hpos : (0 : ℝ) ≤ 1 + 4 * q - 4 * q ^ 2 := by nlinarith
  have hs : sqrt (1 + 4 * q - 4 * q ^ 2) ^ 2 = 1 + 4 * q - 4 * q ^ 2 := sq_sqrt hpos
  have hs0 : 0 ≤ sqrt (1 + 4 * q - 4 * q ^ 2) := sqrt_nonneg _
  unfold gcvx
  apply div_pos _ (by linarith)
  by_contra hcon
  rw [not_lt] at hcon
  nlinarith [hs, hs0, mul_pos hq0 (sub_pos.mpr hq1)]

theorem one_lt_gncvx (hq0 : 0 < q) (hq1 : q < 1) : 1 < gncvx q := by
  have h1 : (0 : ℝ) < 1 + q := by linarith
  have h : (1 : ℝ) < (9 - 7 * q) / (1 + q) := by
    rw [lt_div_iff₀ h1]; linarith
  have hs : 1 < sqrt ((9 - 7 * q) / (1 + q)) := by
    rw [lt_sqrt (by norm_num)]
    simpa using h
  unfold gncvx; linarith

/-- Sign of `P_cvx` on `γ > 1`: negative exactly below `γ_cvx`. -/
theorem Pcvx_neg_iff (hq0 : 0 < q) (hq1 : q < 1) (hγ : 1 < γ) :
    Pcvx γ q < 0 ↔ γ < gcvx q := by
  have hg := gcvx_pos hq0 hq1
  have hfac := Pcvx_factor (Pcvx_gcvx hq0 hq1) γ
  have hpos : 0 < q * (γ + gcvx q) + 1 - 2 * q := by nlinarith [mul_pos hq0 hg]
  rw [hfac]
  constructor
  · intro h
    by_contra hcon
    rw [not_lt] at hcon
    nlinarith [mul_nonneg (sub_nonneg.mpr hcon) hpos.le]
  · intro h
    nlinarith [mul_pos (sub_pos.mpr h) hpos]

/-- Sign of `P_ncvx` on `γ > 0`: negative exactly below `γ_ncvx`. -/
theorem Pncvx_neg_iff (hq0 : 0 < q) (hq1 : q < 1) (hγ : 0 < γ) :
    Pncvx γ q < 0 ↔ γ < gncvx q := by
  have hg := one_lt_gncvx hq0 hq1
  have hfac := Pncvx_factor (Pncvx_gncvx hq0 hq1) γ
  have hpos : 0 < (1 + q) * (γ + gncvx q - 1) := by
    apply mul_pos <;> linarith
  rw [hfac]
  constructor
  · intro h
    by_contra hcon
    rw [not_lt] at hcon
    nlinarith [mul_nonneg (sub_nonneg.mpr hcon) hpos.le]
  · intro h
    nlinarith [mul_pos (sub_pos.mpr h) hpos]

theorem Pncvx_nonneg_iff (hq0 : 0 < q) (hq1 : q < 1) (hγ : 0 < γ) :
    0 ≤ Pncvx γ q ↔ gncvx q ≤ γ := by
  rw [← not_lt, Pncvx_neg_iff hq0 hq1 hγ, not_lt]

theorem Pcvx_nonneg_iff (hq0 : 0 < q) (hq1 : q < 1) (hγ : 1 < γ) :
    0 ≤ Pcvx γ q ↔ gcvx q ≤ γ := by
  rw [← not_lt, Pcvx_neg_iff hq0 hq1 hγ, not_lt]

theorem gcusp_lt_gcvx (hq0 : 0 < q) (hq1 : q < 1) : gcusp q < gcvx q := by
  rw [← Pcvx_neg_iff hq0 hq1 (one_lt_gcusp hq0 hq1)]
  have h1 : (0 : ℝ) < 1 + q := by linarith
  have key : Pcvx (gcusp q) q = -(2 * q ^ 2 * (1 - q)) / (1 + q) ^ 2 := by
    unfold Pcvx gcusp; field_simp; ring
  rw [key]
  apply div_neg_of_neg_of_pos
  · nlinarith [mul_pos (pow_pos hq0 2) (sub_pos.mpr hq1)]
  · positivity

theorem one_lt_gcvx (hq0 : 0 < q) (hq1 : q < 1) : 1 < gcvx q :=
  (one_lt_gcusp hq0 hq1).trans (gcusp_lt_gcvx hq0 hq1)

theorem gcvx_lt_gncvx (hq0 : 0 < q) (hq1 : q < 1) : gcvx q < gncvx q := by
  have hg1 := one_lt_gcvx hq0 hq1
  rw [← Pncvx_neg_iff hq0 hq1 (by linarith)]
  have hid := P_identity (gcvx q) q
  rw [Pcvx_gcvx hq0 hq1] at hid
  have hcusp := gcusp_lt_gcvx hq0 hq1
  have h1 : (0 : ℝ) < 1 + q := by linarith
  have h2 : 0 < (1 + q) * gcvx q - 2 := by
    unfold gcusp at hcusp
    rw [div_lt_iff₀ h1] at hcusp
    linarith
  have h3 : q * Pncvx (gcvx q) q < 0 := by
    nlinarith [mul_pos (sub_pos.mpr hq1) h2]
  by_contra hcon
  rw [not_lt] at hcon
  nlinarith [mul_nonneg hq0.le hcon]

theorem gncvx_lt (hq0 : 0 < q) (hq1 : q < 1) : gncvx q < 2 - q := by
  have hval : Pncvx (2 - q) q = q * (1 - q) ^ 2 := by unfold Pncvx; ring
  have hpos : 0 < q * (1 - q) ^ 2 := by
    apply mul_pos hq0; apply pow_pos; linarith
  have hle : gncvx q ≤ 2 - q :=
    (Pncvx_nonneg_iff hq0 hq1 (by linarith : (0 : ℝ) < 2 - q)).mp (by rw [hval]; exact hpos.le)
  rcases lt_or_eq_of_le hle with h' | h'
  · exact h'
  · have := Pncvx_gncvx hq0 hq1
    rw [h', hval] at this; linarith

/-- **Theorem L5(1), strict phase ordering**:
`1 < 2/(1+q) < γ_cvx(q) < γ_ncvx(q) < 2 − q` for every `q ∈ (0,1)`. -/
theorem phase_order (hq0 : 0 < q) (hq1 : q < 1) :
    1 < gcusp q ∧ gcusp q < gcvx q ∧ gcvx q < gncvx q ∧ gncvx q < 2 - q :=
  ⟨one_lt_gcusp hq0 hq1, gcusp_lt_gcvx hq0 hq1, gcvx_lt_gncvx hq0 hq1, gncvx_lt hq0 hq1⟩

/-- **Uniqueness**: `γ_cvx(q)` is the only root of `P_cvx(·,q)` in `(1, ∞)`,
in particular the only one in `(1, 2−q)`. -/
theorem Pcvx_root_unique (hq0 : 0 < q) (hq1 : q < 1) (hγ : 1 < γ) (h : Pcvx γ q = 0) :
    γ = gcvx q := by
  rcases lt_trichotomy γ (gcvx q) with h' | h' | h'
  · have := (Pcvx_neg_iff hq0 hq1 hγ).mpr h'; linarith
  · exact h'
  · have hfac := Pcvx_factor (Pcvx_gcvx hq0 hq1) γ
    have hg := gcvx_pos hq0 hq1
    have hpos : 0 < q * (γ + gcvx q) + 1 - 2 * q := by nlinarith [mul_pos hq0 hg]
    nlinarith [mul_pos (sub_pos.mpr h') hpos]

/-- **Uniqueness**: `γ_ncvx(q)` is the only root of `P_ncvx(·,q)` in `(0, ∞)`,
in particular the only one in `(1, 2−q)`. -/
theorem Pncvx_root_unique (hq0 : 0 < q) (hq1 : q < 1) (hγ : 0 < γ) (h : Pncvx γ q = 0) :
    γ = gncvx q := by
  rcases lt_trichotomy γ (gncvx q) with h' | h' | h'
  · have := (Pncvx_neg_iff hq0 hq1 hγ).mpr h'; linarith
  · exact h'
  · have hfac := Pncvx_factor (Pncvx_gncvx hq0 hq1) γ
    have hg := one_lt_gncvx hq0 hq1
    have hpos : 0 < (1 + q) * (γ + gncvx q - 1) := by apply mul_pos <;> linarith
    nlinarith [mul_pos (sub_pos.mpr h') hpos]

end PLRate
