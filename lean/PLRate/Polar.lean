/-
Polar-angle comparison for admissible curves (paper/main.tex, proof of Theorem L3, Part (1),
Steps 1–4).

For an admissible curve `w` (`w 0 = 0`, 1-Lipschitz, `w₂ ≥ 0`, `‖w(s) − 2e₁‖ ≥ R̄(s)`), write
`w(s) = (2 − r cos α, r sin α)` with `r = ‖w(s) − 2e₁‖`, `α ∈ [0, π]`.  We prove

  **Claim P.**  `α(t) ≤ ᾱ(t) − ν(t) (r(t) − R̄(t))` for `t ∈ (0, L)`,

and deduce `⟨w(t) − z̄(t), T(t)⟩ ≤ 0` and `w₁(t) ≤ z̄₁(t)` on `[0, s_cut]`.

The paper's written proof follows this route (an earlier version used Rademacher's theorem and
integration by parts): we show that the upper
right Dini derivative of `Λ := α − ᾱ + ν (r − R̄)` is `≤ 0` at every point of `(0, L)` by a
direct increment estimate, and conclude with the fencing lemma
`image_le_of_liminf_slope_right_lt_deriv_boundary'`.  The boundary term `ν(δ) η(δ) → 0` is
handled uniformly (no case split on `L = 1/q̃`) through the bound `ν(δ) η(δ) ≤ δ/2`.
-/
import Mathlib
import PLRate.ObstacleCurve

namespace PLRate

open Real Set Filter Topology
open PLRate.Curve

namespace Polar

local notation "𝔼" => EuclideanSpace ℝ (Fin 2)

/-! ## Plane helpers -/

theorem norm_sq_E (x : 𝔼) : ‖x‖ ^ 2 = x 0 ^ 2 + x 1 ^ 2 := by
  rw [EuclideanSpace.real_norm_sq_eq, Fin.sum_univ_two]

theorem inner_E (x y : 𝔼) : inner ℝ x y = x 0 * y 0 + x 1 * y 1 := by
  rw [PiLp.inner_apply, Fin.sum_univ_two]; simp; ring

theorem twoE1_zero : twoE1 0 = 2 := by simp [twoE1]

theorem twoE1_one : twoE1 1 = 0 := by simp [twoE1]

theorem norm_twoE1 : ‖twoE1‖ = 2 := by
  rw [twoE1, norm_vec2, show (2 : ℝ) ^ 2 + 0 ^ 2 = 2 ^ 2 by norm_num,
    Real.sqrt_sq (by norm_num)]

theorem rad_sq (x : 𝔼) : ‖x - twoE1‖ ^ 2 = (x 0 - 2) ^ 2 + x 1 ^ 2 := by
  rw [norm_sq_E]; simp [twoE1_zero, twoE1_one]

/-- Polar angle of `x` about `2e₁`, measured from the direction `−e₁`. -/
noncomputable def ang (x : 𝔼) : ℝ := arccos ((2 - x 0) / ‖x - twoE1‖)

theorem ang_nonneg (x : 𝔼) : 0 ≤ ang x := arccos_nonneg _

theorem ang_le_pi (x : 𝔼) : ang x ≤ π := arccos_le_pi _

theorem cos_ang {x : 𝔼} (hr : 0 < ‖x - twoE1‖) : ‖x - twoE1‖ * cos (ang x) = 2 - x 0 := by
  have hsq := rad_sq x
  have hb : -‖x - twoE1‖ ≤ 2 - x 0 ∧ 2 - x 0 ≤ ‖x - twoE1‖ :=
    abs_le_of_sq_le_sq' (by nlinarith [sq_nonneg (x 1)]) hr.le
  unfold ang
  rw [cos_arccos]
  · field_simp
  · rw [le_div_iff₀ hr]; linarith [hb.1]
  · rw [div_le_iff₀ hr]; linarith [hb.2]

theorem sin_ang {x : 𝔼} (hr : 0 < ‖x - twoE1‖) (h2 : 0 ≤ x 1) :
    ‖x - twoE1‖ * sin (ang x) = x 1 := by
  have hsq := rad_sq x
  unfold ang
  rw [sin_arccos]
  have h1 : 1 - ((2 - x 0) / ‖x - twoE1‖) ^ 2 = (x 1 / ‖x - twoE1‖) ^ 2 := by
    field_simp
    linear_combination hsq
  rw [h1, Real.sqrt_sq (div_nonneg h2 hr.le)]
  field_simp

/-- Law of cosines in polar coordinates about `2e₁`. -/
theorem law_cos {x y : 𝔼} (hx : 0 < ‖x - twoE1‖) (hy : 0 < ‖y - twoE1‖)
    (hx2 : 0 ≤ x 1) (hy2 : 0 ≤ y 1) :
    ‖x - y‖ ^ 2 = (‖x - twoE1‖ - ‖y - twoE1‖) ^ 2
      + 2 * ‖x - twoE1‖ * ‖y - twoE1‖ * (1 - cos (ang x - ang y)) := by
  have cx := cos_ang hx
  have cy := cos_ang hy
  have sx := sin_ang hx hx2
  have sy := sin_ang hy hy2
  have rx := rad_sq x
  have ry := rad_sq y
  rw [cos_sub, norm_sq_E]
  simp only [PiLp.sub_apply]
  linear_combination (-1 : ℝ) * rx + (-1 : ℝ) * ry
    + 2 * (‖y - twoE1‖ * cos (ang y)) * cx + 2 * (2 - x 0) * cy
    + 2 * (‖y - twoE1‖ * sin (ang y)) * sx + 2 * x 1 * sy

/-! ## Real-variable lemmas -/

/-- If the chord `2 sin(a/2)` is at most `X`, then the angle `a` is at most `X + X³`. -/
theorem angle_le {a X : ℝ} (ha : a ≤ π) (hX0 : 0 ≤ X) (h : 2 * (1 - cos a) ≤ X ^ 2) :
    a ≤ X + X ^ 3 := by
  have hX3 : 0 ≤ X ^ 3 := pow_nonneg hX0 3
  rcases le_or_gt a 0 with h0 | h0
  · linarith
  have hsin : 0 ≤ sin (a / 2) := sin_nonneg_of_nonneg_of_le_pi (by linarith) (by linarith)
  have hcos : cos a = 1 - 2 * sin (a / 2) ^ 2 := by
    have h1 := Real.cos_two_mul (a / 2)
    have h2 := sin_sq_add_cos_sq (a / 2)
    rw [show 2 * (a / 2) = a by ring] at h1
    linarith
  have h4 : (2 * sin (a / 2)) ^ 2 ≤ X ^ 2 := by rw [hcos] at h; linarith
  have h5 : 2 * sin (a / 2) ≤ X := (abs_le_of_sq_le_sq' h4 hX0).2
  have hm := Real.mul_le_sin (x := a / 2) (by linarith) (by linarith)
  have hx_le : a / 2 ≤ X := by
    have h6 : 2 / π * (a / 2) ≤ X / 2 := by linarith
    rw [div_mul_eq_mul_div, div_le_iff₀ pi_pos] at h6
    nlinarith [pi_le_four]
  have hc := sin_gt_sub_cube (x := a / 2) (by linarith)
  have hcube : (a / 2) ^ 3 ≤ X ^ 3 := pow_le_pow_left₀ (by linarith) hx_le 3
  linarith

/-- One-step increment bound: the concave linearisation of `√(1 − v²)` at `v₀ = D`. -/
theorem incr_real {R D k h dr a : ℝ} (hR : 0 < R) (hD0 : 0 ≤ D) (hD1 : D < 1) (hk : 0 < k)
    (hk2 : k ^ 2 = 1 - D ^ 2) (hh : 0 < h) (ha : a ≤ π)
    (hlaw : 2 * R ^ 2 * (1 - cos a) ≤ h ^ 2 - dr ^ 2) :
    a ≤ (h - D * dr) / (R * k) + (2 * h / (R * k)) ^ 3 := by
  have hσ : 0 < R * k := mul_pos hR hk
  have hc1 : 0 ≤ 1 - cos a := by linarith [Real.cos_le_one a]
  have hc2 : 0 ≤ 2 * R ^ 2 * (1 - cos a) := by positivity
  have hdr : -h ≤ dr ∧ dr ≤ h := abs_le_of_sq_le_sq' (by linarith) hh.le
  have hnum0 : 0 ≤ h - D * dr := by nlinarith [hdr.2]
  have hnum1 : h - D * dr ≤ 2 * h := by nlinarith [hdr.1]
  have hX0 : 0 ≤ (h - D * dr) / (R * k) := div_nonneg hnum0 hσ.le
  have hXle : (h - D * dr) / (R * k) ≤ 2 * h / (R * k) :=
    div_le_div_of_nonneg_right hnum1 hσ.le
  have hX2 : 2 * (1 - cos a) ≤ ((h - D * dr) / (R * k)) ^ 2 := by
    rw [div_pow, le_div_iff₀ (by positivity)]
    calc 2 * (1 - cos a) * (R * k) ^ 2 = (2 * R ^ 2 * (1 - cos a)) * k ^ 2 := by ring
      _ ≤ (h ^ 2 - dr ^ 2) * k ^ 2 := mul_le_mul_of_nonneg_right hlaw (sq_nonneg k)
      _ = (h ^ 2 - dr ^ 2) * (1 - D ^ 2) := by rw [hk2]
      _ ≤ (h - D * dr) ^ 2 := by nlinarith [sq_nonneg (dr - D * h)]
  have h1 := angle_le ha hX0 hX2
  have h2 : ((h - D * dr) / (R * k)) ^ 3 ≤ (2 * h / (R * k)) ^ 3 :=
    pow_le_pow_left₀ hX0 hXle 3
  linarith

/-- Tangent-line bound for `sin` on `[0, π/2]`. -/
theorem sin_sub_le {β x : ℝ} (hx0 : 0 ≤ x) (hxβ : x ≤ β) (hβ : β ≤ π / 2) :
    sin (β - x) ≤ sin β - x * cos β := by
  have hmono : MonotoneOn (fun y : ℝ => sin y - y * cos β) (Icc 0 β) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc 0 β) (by fun_prop) (by fun_prop) ?_
    intro y hy
    rw [interior_Icc] at hy
    have hd : HasDerivAt (fun y : ℝ => sin y - y * cos β) (cos y - 1 * cos β) y :=
      (Real.hasDerivAt_sin y).sub ((hasDerivAt_id y).mul_const (cos β))
    rw [hd.deriv]
    have := cos_le_cos_of_nonneg_of_le_pi hy.1.le (by linarith [pi_pos]) hy.2.le
    linarith
  have := hmono (a := β - x) (b := β) ⟨by linarith, by linarith⟩ ⟨by linarith, le_refl _⟩
    (by linarith)
  simp only at this
  linarith

/-! ## The monotone quantity `Λ` -/

/-- `Λ(s) := α(s) − ᾱ(s) + ν(s) (r(s) − R̄(s))`. -/
noncomputable def Lam (q L : ℝ) (w : ℝ → 𝔼) (s : ℝ) : ℝ :=
  ang (w s) - abar q L s + nu q L s * (‖w s - twoE1‖ - Rbar q L s)

variable {q L : ℝ} {w : ℝ → 𝔼}

theorem Rbar_mono (hq0 : 0 < q) (hq1 : q < 1) {s z : ℝ} (hsz : s ≤ z) (hz : z ≤ L) :
    Rbar q L s ≤ Rbar q L z := by
  have ht := qt_pos hq0 hq1
  unfold Rbar
  have : (L - z) ^ 2 ≤ (L - s) ^ 2 := by nlinarith
  have h2 : A q L - qt q / 2 * (L - s) ^ 2 ≤ A q L - qt q / 2 * (L - z) ^ 2 := by nlinarith
  linarith [Real.sqrt_le_sqrt h2]

theorem lip_norm (hLip : LipschitzOnWith 1 w (Icc 0 L)) {x y : ℝ} (hx : x ∈ Icc 0 L)
    (hy : y ∈ Icc 0 L) : ‖w x - w y‖ ≤ |x - y| := by
  have := hLip.dist_le_mul x hx y hy
  simpa [dist_eq_norm] using this

theorem rad_ge_two (hq0 : 0 < q) (hq1 : q < 1)
    (hobs : ∀ s ∈ Icc 0 L, Rbar q L s ≤ ‖w s - twoE1‖) {s : ℝ} (hs : s ∈ Icc 0 L) :
    2 ≤ ‖w s - twoE1‖ :=
  (two_le_Rbar hq0 hq1 hs).trans (hobs s hs)

/-- The local data at a point `s ∈ (0, L]`. -/
theorem local_data (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) {s : ℝ}
    (hs : s ∈ Ioc 0 L) :
    2 ≤ Rbar q L s ∧ 0 ≤ RbarD q L s ∧ RbarD q L s < 1 ∧ 0 < sqrt (1 - RbarD q L s ^ 2) ∧
      sqrt (1 - RbarD q L s ^ 2) ^ 2 = 1 - RbarD q L s ^ 2 ∧
      nu q L s = RbarD q L s / (Rbar q L s * sqrt (1 - RbarD q L s ^ 2)) := by
  have hs' : s ∈ Icc 0 L := ⟨hs.1.le, hs.2⟩
  have hD := RbarD_mem_Icc hq0 hq1 hL0 hL1 hs'
  have hD1 := RbarD_lt_one hq0 hq1 hL0 hL1 hs
  have hpos : 0 < 1 - RbarD q L s ^ 2 := by nlinarith [hD.1]
  exact ⟨two_le_Rbar hq0 hq1 hs', hD.1, hD1, sqrt_pos.2 hpos, sq_sqrt hpos.le, rfl⟩

/-- Pure real-arithmetic core of the increment estimate. -/
theorem incr_combine {R D k ν h ε rz rs Rz a dA νz : ℝ} (hR : 0 < R) (hD0 : 0 ≤ D)
    (hD1 : D < 1) (hk : 0 < k) (hk2 : k ^ 2 = 1 - D ^ 2) (hν : ν = D / (R * k)) (hε : 0 < ε)
    (hh : 0 < h) (hh1 : h < 1) (hh3 : h < ε * (R * k) ^ 3 / 24)
    (hRrs : R ≤ rs) (hRzrz : Rz ≤ rz) (hRRz : R ≤ Rz)
    (hlaw0 : (rz - rs) ^ 2 + 2 * rz * rs * (1 - cos a) ≤ h ^ 2) (ha : a ≤ π) (hνz : νz ≤ ν)
    (h1 : |dA - h * (k / R)| ≤ ε / 3 * h)
    (h2 : |Rz - R - h * D| ≤ ε / (3 * (ν + 1)) * h) :
    a - dA + νz * (rz - Rz) - ν * (rs - R) ≤ ε * h := by
  have hσ : 0 < R * k := mul_pos hR hk
  have hν0 : 0 ≤ ν := by rw [hν]; exact div_nonneg hD0 hσ.le
  have hνε : ν * (ε / (3 * (ν + 1))) ≤ ε / 3 := by
    rw [mul_div_assoc', div_le_div_iff₀ (by positivity) (by norm_num)]
    nlinarith
  have hRrz : R ≤ rz := hRRz.trans hRzrz
  have hc1 : 0 ≤ 1 - cos a := by linarith [Real.cos_le_one a]
  have hlaw : 2 * R ^ 2 * (1 - cos a) ≤ h ^ 2 - (rz - rs) ^ 2 := by
    have hprod : R * R ≤ rz * rs := mul_le_mul hRrz hRrs hR.le (by linarith)
    have : R * R * (1 - cos a) ≤ rz * rs * (1 - cos a) :=
      mul_le_mul_of_nonneg_right hprod hc1
    nlinarith
  have hinc := incr_real hR hD0 hD1 hk hk2 hh ha hlaw
  -- the cubic remainder
  have hcub : (2 * h / (R * k)) ^ 3 ≤ ε / 3 * h := by
    have hsq : h ^ 2 ≤ ε * (R * k) ^ 3 / 24 := by nlinarith
    rw [div_pow, div_le_iff₀ (by positivity)]
    nlinarith [mul_le_mul_of_nonneg_left hsq hh.le]
  -- the linearisation identity
  have hX : (h - D * (rz - rs)) / (R * k) = k / R * h - ν * ((rz - rs) - D * h) := by
    rw [hν]
    field_simp
    linear_combination (-h) * hk2
  have hηz : 0 ≤ rz - Rz := by linarith
  have hνη : νz * (rz - Rz) ≤ ν * (rz - Rz) := mul_le_mul_of_nonneg_right hνz hηz
  have hRerr : ν * (h * D - (Rz - R)) ≤ ν * (ε / (3 * (ν + 1)) * h) :=
    mul_le_mul_of_nonneg_left (by linarith [(abs_le.1 h2).1]) hν0
  have hAerr : h * (k / R) - dA ≤ ε / 3 * h := by linarith [(abs_le.1 h1).1]
  have hνεh : ν * (ε / (3 * (ν + 1)) * h) ≤ ε / 3 * h := by
    rw [← mul_assoc]; exact mul_le_mul_of_nonneg_right hνε hh.le
  have hexp : a - dA + ν * (rz - Rz) - ν * (rs - R)
      ≤ (h * (k / R) - dA) + ν * (h * D - (Rz - R)) + (2 * h / (R * k)) ^ 3 := by
    have e : k / R * h - ν * ((rz - rs) - D * h) + (2 * h / (R * k)) ^ 3 - dA
        + ν * ((rz - rs) - (Rz - R))
        = (h * (k / R) - dA) + ν * (h * D - (Rz - R)) + (2 * h / (R * k)) ^ 3 := by ring
    have e2 : a - dA + ν * (rz - Rz) - ν * (rs - R)
        = a - dA + ν * ((rz - rs) - (Rz - R)) := by ring
    rw [e2, ← e, ← hX]
    linarith
  linarith

/-- **Upper right Dini derivative of `Λ` is `≤ 0`** on `(0, L)`. -/
theorem Lam_incr (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hLip : LipschitzOnWith 1 w (Icc 0 L)) (hw2 : ∀ s ∈ Icc 0 L, 0 ≤ w s 1)
    (hobs : ∀ s ∈ Icc 0 L, Rbar q L s ≤ ‖w s - twoE1‖) {s : ℝ} (hs : s ∈ Ioo 0 L)
    {ε : ℝ} (hε : 0 < ε) :
    ∀ᶠ z in 𝓝[>] s, Lam q L w z - Lam q L w s ≤ ε * (z - s) := by
  have hs' : s ∈ Icc 0 L := ⟨hs.1.le, hs.2.le⟩
  have hsIoc : s ∈ Ioc 0 L := ⟨hs.1, hs.2.le⟩
  have hτ := good_of_mem_Ioc hq0 hq1 hL0 hL1 hsIoc
  obtain ⟨hR2, hD0, hD1, hk, hk2, hν⟩ := local_data hq0 hq1 hL0 hL1 hsIoc
  have hA := hasDerivAt_abar hq0 hq1 hL0 hL1 hτ
  have hRd := hasDerivAt_Rbar hq0 hq1 hL0 hτ.le
  have hR : 0 < Rbar q L s := by linarith
  have hσ : 0 < Rbar q L s * sqrt (1 - RbarD q L s ^ 2) := mul_pos hR hk
  have hν0 : 0 ≤ nu q L s := by rw [hν]; exact div_nonneg hD0 hσ.le
  have hε1 : 0 < ε / 3 := by positivity
  have hε2 : 0 < ε / (3 * (nu q L s + 1)) := by positivity
  have e1 : ∀ᶠ z in 𝓝[>] s, ‖abar q L z - abar q L s
      - (z - s) • (sqrt (1 - RbarD q L s ^ 2) / Rbar q L s)‖ ≤ ε / 3 * ‖z - s‖ :=
    nhdsWithin_le_nhds ((hasDerivAt_iff_isLittleO.1 hA).def hε1)
  have e2 : ∀ᶠ z in 𝓝[>] s, ‖Rbar q L z - Rbar q L s - (z - s) • RbarD q L s‖
      ≤ ε / (3 * (nu q L s + 1)) * ‖z - s‖ :=
    nhdsWithin_le_nhds ((hasDerivAt_iff_isLittleO.1 hRd).def hε2)
  have hδ3 : 0 < ε * (Rbar q L s * sqrt (1 - RbarD q L s ^ 2)) ^ 3 / 24 := by positivity
  filter_upwards [e1, e2, Ioo_mem_nhdsGT hs.2, Ioo_mem_nhdsGT (show s < s + 1 by linarith),
    Ioo_mem_nhdsGT (show s < s + ε * (Rbar q L s * sqrt (1 - RbarD q L s ^ 2)) ^ 3 / 24
      by linarith)] with z h1 h2 hzL hz1 hz3
  simp only [Real.norm_eq_abs, smul_eq_mul] at h1 h2
  have hh : 0 < z - s := by linarith [hzL.1]
  rw [abs_of_pos hh] at h1 h2
  have hz' : z ∈ Icc 0 L := ⟨by linarith [hzL.1, hs.1], hzL.2.le⟩
  have hzIoc : z ∈ Ioc 0 L := ⟨by linarith [hzL.1, hs.1], hzL.2.le⟩
  have hlaw0 := law_cos (x := w z) (y := w s)
    (by linarith [rad_ge_two hq0 hq1 hobs hz']) (by linarith [rad_ge_two hq0 hq1 hobs hs'])
    (hw2 z hz') (hw2 s hs')
  have hlip : ‖w z - w s‖ ^ 2 ≤ (z - s) ^ 2 := by
    have := lip_norm hLip hz' hs'
    rw [abs_of_pos hh] at this
    exact pow_le_pow_left₀ (norm_nonneg _) this 2
  have ha : ang (w z) - ang (w s) ≤ π := by linarith [ang_le_pi (w z), ang_nonneg (w s)]
  have hνz : nu q L z ≤ nu q L s :=
    ((strictAntiOn_nu hq0 hq1 hL0 hL1) hsIoc hzIoc hzL.1).le
  have key := incr_combine (a := ang (w z) - ang (w s)) (dA := abar q L z - abar q L s)
    hR hD0 hD1 hk hk2 hν hε hh (by linarith [hz1.2]) (by linarith [hz3.2])
    (hobs s hs') (hobs z hz') (Rbar_mono hq0 hq1 hzL.1.le hzL.2.le)
    (by rw [← hlaw0]; exact hlip) ha hνz h1 h2
  unfold Lam
  linarith

theorem continuousOn_ang (hq0 : 0 < q) (hq1 : q < 1)
    (hLip : LipschitzOnWith 1 w (Icc 0 L))
    (hobs : ∀ s ∈ Icc 0 L, Rbar q L s ≤ ‖w s - twoE1‖) :
    ContinuousOn (fun s => ang (w s)) (Icc 0 L) := by
  have hwc : ContinuousOn w (Icc 0 L) := hLip.continuousOn
  have h0 : ContinuousOn (fun s => w s 0) (Icc 0 L) :=
    (EuclideanSpace.proj (𝕜 := ℝ) (0 : Fin 2)).continuous.comp_continuousOn hwc
  have hn : ContinuousOn (fun s => ‖w s - twoE1‖) (Icc 0 L) :=
    (hwc.sub continuousOn_const).norm
  have hd : ContinuousOn (fun s => (2 - w s 0) / ‖w s - twoE1‖) (Icc 0 L) :=
    (continuousOn_const.sub h0).div hn
      (fun s hs => by have := rad_ge_two hq0 hq1 hobs hs; positivity)
  exact continuous_arccos.comp_continuousOn hd

theorem continuousOn_nu (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) :
    ContinuousOn (fun s => nu q L s) (Ioc 0 L) := by
  have hD : ContinuousOn (RbarD q L) (Ioc 0 L) :=
    (continuousOn_RbarD hq0 hq1 hL0 hL1).mono Ioc_subset_Icc_self
  have hR : ContinuousOn (Rbar q L) (Ioc 0 L) := (continuous_Rbar q L).continuousOn
  have hσ : ContinuousOn (fun s => Rbar q L s * sqrt (1 - RbarD q L s ^ 2)) (Ioc 0 L) :=
    hR.mul (continuousOn_const.sub (hD.pow 2)).sqrt
  refine (hD.div hσ ?_)
  intro s hs
  obtain ⟨hR2, _, _, hk, _, _⟩ := local_data hq0 hq1 hL0 hL1 hs
  have : 0 < Rbar q L s := by linarith
  exact (mul_pos this hk).ne'

theorem continuousOn_Lam (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hLip : LipschitzOnWith 1 w (Icc 0 L))
    (hobs : ∀ s ∈ Icc 0 L, Rbar q L s ≤ ‖w s - twoE1‖) :
    ContinuousOn (Lam q L w) (Ioc 0 L) := by
  have hwc : ContinuousOn w (Icc 0 L) := hLip.continuousOn
  have hsub : Ioc 0 L ⊆ Icc 0 L := Ioc_subset_Icc_self
  have hn : ContinuousOn (fun s => ‖w s - twoE1‖) (Ioc 0 L) :=
    ((hwc.sub continuousOn_const).norm).mono hsub
  exact (((continuousOn_ang hq0 hq1 hLip hobs).mono hsub).sub
    ((continuousOn_abar hq0 hq1 hL0 hL1).mono hsub)).add
    ((continuousOn_nu hq0 hq1 hL0 hL1).mul (hn.sub (continuous_Rbar q L).continuousOn))

/-- `Λ` is nonincreasing on `(0, L)`. -/
theorem Lam_anti (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hLip : LipschitzOnWith 1 w (Icc 0 L)) (hw2 : ∀ s ∈ Icc 0 L, 0 ≤ w s 1)
    (hobs : ∀ s ∈ Icc 0 L, Rbar q L s ≤ ‖w s - twoE1‖) {δ t : ℝ} (hδ : 0 < δ) (hδt : δ < t)
    (ht : t < L) : Lam q L w t ≤ Lam q L w δ := by
  refine le_of_forall_pos_le_add (fun ε hε => ?_)
  have hpos : 0 < t - δ := by linarith
  set ε' := ε / (t - δ) with hε'
  have hε'pos : 0 < ε' := by positivity
  have hsub : Icc δ t ⊆ Ioc 0 L := fun x hx => ⟨by linarith [hx.1], by linarith [hx.2]⟩
  have hcont : ContinuousOn (Lam q L w) (Icc δ t) :=
    (continuousOn_Lam hq0 hq1 hL0 hL1 hLip hobs).mono hsub
  have hslope : ∀ x ∈ Ico δ t, ∀ r, (fun _ : ℝ => (0 : ℝ)) x < r →
      ∃ᶠ z in 𝓝[>] x, slope (Lam q L w) x z < r := by
    intro x hx r hr
    have hr' : (0 : ℝ) < r := hr
    have hxI : x ∈ Ioo 0 L := ⟨by linarith [hx.1], by linarith [hx.2]⟩
    have hev := Lam_incr hq0 hq1 hL0 hL1 hLip hw2 hobs hxI (half_pos hr')
    refine Eventually.frequently ?_
    filter_upwards [hev, self_mem_nhdsWithin] with z hz hzx
    have hzx' : 0 < z - x := by simpa using hzx
    rw [slope_def_field, div_lt_iff₀ hzx']
    nlinarith
  have hB : ∀ x, HasDerivAt (fun x => Lam q L w δ + ε' * (x - δ)) ε' x := fun x => by
    simpa using (((hasDerivAt_id x).sub_const δ).const_mul ε').const_add (Lam q L w δ)
  have key := image_le_of_liminf_slope_right_lt_deriv_boundary hcont hslope
    (B := fun x => Lam q L w δ + ε' * (x - δ)) (B' := fun _ => ε') (by simp) hB
    (fun _ _ _ => hε'pos) (right_mem_Icc.2 hδt.le)
  have : ε' * (t - δ) = ε := by rw [hε']; field_simp
  linarith

/-- Boundary term: `ν(δ) (r(δ) − R̄(δ)) ≤ δ/2` on `(0, L]` (uniformly, also when `L = 1/q̃`). -/
theorem nu_eta_le (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hw0 : w 0 = 0) (hLip : LipschitzOnWith 1 w (Icc 0 L)) {δ : ℝ} (hδ : δ ∈ Ioc 0 L) :
    nu q L δ * (‖w δ - twoE1‖ - Rbar q L δ) ≤ δ / 2 := by
  have hδ' : δ ∈ Icc 0 L := ⟨hδ.1.le, hδ.2⟩
  have ht := qt_pos hq0 hq1
  have hτ := good_of_mem_Ioc hq0 hq1 hL0 hL1 hδ
  obtain ⟨hR2, hD0, hD1, hk, hk2, hν⟩ := local_data hq0 hq1 hL0 hL1 hδ
  have hRsq := Rbar_sq hq0 hq1 hL0 hτ.le
  have hRD := Rbar_mul_RbarD hq0 hq1 hL0 hτ.le
  set R := Rbar q L δ with hRdef
  set D := RbarD q L δ with hDdef
  set k := sqrt (1 - D ^ 2) with hkdef
  have hR : 0 < R := by linarith
  -- r(δ) ≤ 2 + δ
  have hr : ‖w δ - twoE1‖ ≤ 2 + δ := by
    have h1 := norm_sub_le_norm_sub_add_norm_sub (w δ) (w 0) twoE1
    have h2 := lip_norm hLip hδ' (left_mem_Icc.2 hL0.le)
    rw [sub_zero, abs_of_pos hδ.1] at h2
    rw [hw0, zero_sub, norm_neg, norm_twoE1] at h1
    rw [hw0] at h2
    linarith
  -- R̄(δ) − 2 ≥ δ R̄'(δ)
  have hRle : R ≤ 2 + qt q * δ * L := by
    have hsq : R ^ 2 ≤ (2 + qt q * δ * L) ^ 2 := by
      rw [hRsq]; unfold A
      nlinarith [sq_nonneg (qt q * δ * L), mul_nonneg ht.le (sq_nonneg δ)]
    exact (abs_le_of_sq_le_sq' hsq
      (by have := mul_nonneg (mul_nonneg ht.le hδ.1.le) hL0.le; linarith)).2
  have hconc : 0 ≤ R - 2 - δ * D := by
    have : 0 ≤ R * (R - 2 - δ * D) := by
      have e : R * (R - 2 - δ * D) = R ^ 2 - 2 * R - δ * (R * D) := by ring
      rw [e, hRD, hRsq]; unfold A
      nlinarith
    exact nonneg_of_mul_nonneg_right this hR
  have hη : ‖w δ - twoE1‖ - R ≤ δ * (1 - D) := by linarith
  have h1D : 1 - D ≤ k := (abs_le_of_sq_le_sq' (by rw [hk2]; nlinarith) hk.le).2
  rw [hν, div_mul_eq_mul_div, div_le_iff₀ (mul_pos hR hk)]
  calc D * (‖w δ - twoE1‖ - R) ≤ D * (δ * (1 - D)) := mul_le_mul_of_nonneg_left hη hD0
    _ ≤ D * (δ * k) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left h1D hδ.1.le) hD0
    _ ≤ 1 * (δ * k) := mul_le_mul_of_nonneg_right hD1.le (mul_nonneg hδ.1.le hk.le)
    _ ≤ δ / 2 * (R * k) := by
        have : 0 ≤ δ * k := mul_nonneg hδ.1.le hk.le
        nlinarith

/-- **Claim P**: `α(t) ≤ ᾱ(t) − ν(t) (r(t) − R̄(t))` on `(0, L)`. -/
theorem Lam_le_zero (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hw0 : w 0 = 0) (hLip : LipschitzOnWith 1 w (Icc 0 L)) (hw2 : ∀ s ∈ Icc 0 L, 0 ≤ w s 1)
    (hobs : ∀ s ∈ Icc 0 L, Rbar q L s ≤ ‖w s - twoE1‖) {t : ℝ} (ht : t ∈ Ioo 0 L) :
    Lam q L w t ≤ 0 := by
  have hg : ContinuousOn (fun δ => ang (w δ) - abar q L δ + δ / 2) (Icc 0 L) :=
    ((continuousOn_ang hq0 hq1 hLip hobs).sub (continuousOn_abar hq0 hq1 hL0 hL1)).add
      (by fun_prop)
  have hg0 : ang (w 0) - abar q L 0 + (0 : ℝ) / 2 = 0 := by
    rw [abar_zero]
    unfold ang
    rw [hw0, zero_sub, norm_neg, norm_twoE1]
    simp
  have hsub : Ioo 0 t ⊆ Icc 0 L := fun x hx => ⟨hx.1.le, by linarith [hx.2, ht.2]⟩
  have htend : Tendsto (fun δ => ang (w δ) - abar q L δ + δ / 2) (𝓝[Ioo 0 t] 0) (𝓝 0) := by
    have := (hg 0 (left_mem_Icc.2 hL0.le)).mono_left (nhdsWithin_mono 0 hsub)
    simpa only [hg0] using this
  have := left_nhdsWithin_Ioo_neBot ht.1
  refine ge_of_tendsto htend ?_
  filter_upwards [self_mem_nhdsWithin] with δ hδ
  have h1 := Lam_anti hq0 hq1 hL0 hL1 hLip hw2 hobs hδ.1 hδ.2 ht.2
  have h2 := nu_eta_le hq0 hq1 hL0 hL1 hw0 hLip (δ := δ) ⟨hδ.1, by linarith [hδ.2, ht.2]⟩
  unfold Lam at h1 ⊢
  linarith

end Polar

open Polar

variable {q L : ℝ} {w : ℝ → EuclideanSpace ℝ (Fin 2)}

/-- **Tangential bound** (main.tex, Theorem L3 Part (1), Step 4): `⟨w(t) − z̄(t), T(t)⟩ ≤ 0` on `[0, s_cut]`.
From Claim P, `0 ≤ α − Θ ≤ β − νη ≤ π/2`, hence `r sin(α − Θ) ≤ (R̄ + η)(sin β − νη cos β)
= R̄' (R̄² − η²)/R̄ ≤ R̄ R̄' = ⟨z̄ − 2e₁, T⟩`. -/
theorem polar_tangent_bound (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hw0 : w 0 = 0) (hLip : LipschitzOnWith 1 w (Icc 0 L)) (hw2 : ∀ s ∈ Icc 0 L, 0 ≤ w s 1)
    (hobs : ∀ s ∈ Icc 0 L, Rbar q L s ≤ ‖w s - twoE1‖) {t : ℝ}
    (ht : t ∈ Icc 0 (scut q L)) : inner ℝ (w t - zbar q L t) (Tvec q L t) ≤ 0 := by
  have hsc := scut_mem hq0 hq1 hL0 hL1
  rcases eq_or_lt_of_le ht.1 with h0 | h0
  · rw [← h0, hw0]
    have : zbar q L 0 = 0 := by
      unfold zbar; rw [zbar1_zero, zbar2_zero]; ext i; fin_cases i <;> simp
    rw [this]; simp
  have htL : t ∈ Ioo 0 L := ⟨h0, lt_of_le_of_lt ht.2 hsc.2⟩
  have htIcc : t ∈ Icc 0 L := ⟨htL.1.le, htL.2.le⟩
  have htIoc : t ∈ Ioc 0 L := ⟨htL.1, htL.2.le⟩
  have hP := Lam_le_zero hq0 hq1 hL0 hL1 hw0 hLip hw2 hobs htL
  obtain ⟨hR2, hD0, hD1, hk, hk2, hν⟩ := local_data hq0 hq1 hL0 hL1 htIoc
  have hΘ := Theta_mem_Ioc_scut hq0 hq1 hL0 hL1 (s := t) ⟨h0, ht.2⟩
  have hΘdef : Theta q L t = abar q L t - beta q L t := rfl
  have hsβ : sin (beta q L t) = RbarD q L t := sin_arcsin (by linarith) hD1.le
  have hcβ : cos (beta q L t) = sqrt (1 - RbarD q L t ^ 2) := cos_arcsin _
  have hβ0 : 0 ≤ beta q L t := arcsin_nonneg.2 hD0
  have hβ1 : beta q L t ≤ π / 2 := arcsin_le_pi_div_two _
  have hrR := hobs t htIcc
  have hrpos : 0 < ‖w t - twoE1‖ := by linarith
  have hca := cos_ang hrpos
  have hsa := sin_ang hrpos (hw2 t htIcc)
  have ha0 := ang_nonneg (w t)
  unfold Lam at hP
  set R := Rbar q L t with hRdef
  set D := RbarD q L t with hDdef
  set k := sqrt (1 - D ^ 2) with hkdef
  set r := ‖w t - twoE1‖ with hrdef
  set a := ang (w t) with hadef
  set β := beta q L t with hβdef
  set Θ := Theta q L t with hΘdef'
  have hR : 0 < R := by linarith
  set x := nu q L t * (r - R) with hxdef
  have hν0 : 0 ≤ nu q L t := by rw [hν]; positivity
  have hx0 : 0 ≤ x := mul_nonneg hν0 (by linarith)
  have hxk : x * k = D * (r - R) / R := by
    rw [hxdef, hν]; field_simp
  -- angle chain
  have h1 : sin (a - Θ) ≤ sin (β - x) :=
    sin_le_sin_of_le_of_le_pi_div_two (by linarith [hΘ.2, pi_pos]) (by linarith) (by linarith)
  have h2 : sin (β - x) ≤ sin β - x * cos β :=
    sin_sub_le hx0 (by linarith [hΘ.2]) hβ1
  rw [hsβ, hcβ, hxk] at h2
  have h3 : r * sin (a - Θ) ≤ R * D := by
    have h4 : r * sin (a - Θ) ≤ r * (D - D * (r - R) / R) :=
      mul_le_mul_of_nonneg_left (h1.trans h2) hrpos.le
    have h5 : R * D - r * (D - D * (r - R) / R) = D * (r - R) ^ 2 / R := by
      field_simp; ring
    have h6 : 0 ≤ D * (r - R) ^ 2 / R := by positivity
    linarith
  -- the inner product
  have hin := (inner_twoE1_sub_zbar_Tvec hq0 hq1 hL0 hL1 htIcc).1
  rw [show w t - zbar q L t = (w t - twoE1) + (twoE1 - zbar q L t) by abel, inner_add_left, hin,
    inner_E]
  have hT0 : Tvec q L t 0 = sin Θ := by simp [Tvec, hΘdef']
  have hT1 : Tvec q L t 1 = cos Θ := by simp [Tvec, hΘdef']
  rw [hT0, hT1]
  simp only [PiLp.sub_apply, twoE1_zero, twoE1_one]
  rw [sin_sub] at h3
  have e : (w t 0 - 2) * sin Θ + (w t 1 - 0) * cos Θ
      = r * (sin a * cos Θ - cos a * sin Θ) := by
    rw [← hsa]
    linear_combination (sin Θ) * hca
  rw [e]
  linarith

/-- **First-coordinate bound**: `w₁(t) ≤ z̄₁(t)` on `[0, s_cut]`, from
`0 ≤ α(t) ≤ ᾱ(t) ≤ π/2` and `r(t) ≥ R̄(t)`. -/
theorem polar_first_coord_bound (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hw0 : w 0 = 0) (hLip : LipschitzOnWith 1 w (Icc 0 L)) (hw2 : ∀ s ∈ Icc 0 L, 0 ≤ w s 1)
    (hobs : ∀ s ∈ Icc 0 L, Rbar q L s ≤ ‖w s - twoE1‖) {t : ℝ}
    (ht : t ∈ Icc 0 (scut q L)) : w t 0 ≤ zbar1 q L t := by
  have hsc := scut_mem hq0 hq1 hL0 hL1
  rcases eq_or_lt_of_le ht.1 with h0 | h0
  · rw [← h0, hw0, zbar1_zero]; simp
  have htL : t ∈ Ioo 0 L := ⟨h0, lt_of_le_of_lt ht.2 hsc.2⟩
  have htIcc : t ∈ Icc 0 L := ⟨htL.1.le, htL.2.le⟩
  have htIoc : t ∈ Ioc 0 L := ⟨htL.1, htL.2.le⟩
  have hP := Lam_le_zero hq0 hq1 hL0 hL1 hw0 hLip hw2 hobs htL
  obtain ⟨hR2, hD0, hD1, hk, hk2, hν⟩ := local_data hq0 hq1 hL0 hL1 htIoc
  have hΘ := Theta_mem_Ioc_scut hq0 hq1 hL0 hL1 (s := t) ⟨h0, ht.2⟩
  have hΘdef : Theta q L t = abar q L t - beta q L t := rfl
  have hβ1 : beta q L t ≤ π / 2 := arcsin_le_pi_div_two _
  have hrR := hobs t htIcc
  have hrpos : 0 < ‖w t - twoE1‖ := by linarith
  have hca := cos_ang hrpos
  have ha0 := ang_nonneg (w t)
  unfold Lam at hP
  have hν0 : 0 ≤ nu q L t := by
    rw [hν]; exact div_nonneg hD0 (mul_nonneg (by linarith) hk.le)
  have hx0 : 0 ≤ nu q L t * (‖w t - twoE1‖ - Rbar q L t) := mul_nonneg hν0 (by linarith)
  have haa : ang (w t) ≤ abar q L t := by linarith
  have hab : abar q L t ≤ π / 2 := by linarith [hΘ.2]
  have hcos : cos (abar q L t) ≤ cos (ang (w t)) :=
    cos_le_cos_of_nonneg_of_le_pi ha0 (by linarith [pi_pos]) haa
  have hcos0 : 0 ≤ cos (abar q L t) :=
    cos_nonneg_of_neg_pi_div_two_le_of_le (by linarith [pi_pos]) hab
  have hmul : Rbar q L t * cos (abar q L t) ≤ ‖w t - twoE1‖ * cos (ang (w t)) :=
    mul_le_mul hrR hcos hcos0 hrpos.le
  unfold zbar1
  linarith

end PLRate

section AxiomAudit
#print axioms PLRate.polar_tangent_bound
#print axioms PLRate.polar_first_coord_bound
end AxiomAudit
