/-
Lemma L4, Part (2) (paper/main.tex l.613-652): the normal-cone part of the global `q̃`-PL
inequality of the planar extremiser.

Given the five elementary geometric facts `hM hp hT hz ht` (proved in `L4Geom.lean`), we show
that for every `v ∈ K` and every `n` in the normal cone `N_K(v)`,
`2 q̃ ψ(v) ≤ ‖(ϖ₀(v) - v/2) + n‖²`.

Instead of the paper's explicit six-strata description of `N_K` (obtained there from
Rockafellar's subdifferential calculus), we argue directly with the support function
`h(s) = ⟨n, γ_bdy(s)⟩` of the boundary curve:
* if `v = γ_bdy(s)`, the one-sided derivative test at `s` gives `⟨n, T_bdy(s)⟩ ≤ 0`, which is all
  that strata (c), (e) of the paper use;
* otherwise `v` lies in the convex hull of the maximisers of `h`, which forces `h(0) = h(L)`
  to be the maximum, i.e. `n ∈ ℝ_{≥0} n_c` and `⟨v, n_c⟩ = 0` (strata (a), (b), (d)).
-/
import Mathlib
import PLRate.L4Defs

open Set Real Filter Topology

namespace PLRate

open PLRate.Curve

namespace L4

namespace Normal

variable {q L u : ℝ}

/-! ### Helpers for the Euclidean plane -/

theorem inner_E2 (v w : E2) : inner ℝ v w = v 0 * w 0 + v 1 * w 1 := by
  rw [PiLp.inner_apply, Fin.sum_univ_two]; simp; ring

theorem norm_sq_E2 (v : E2) : ‖v‖ ^ 2 = v 0 ^ 2 + v 1 ^ 2 := by
  rw [← real_inner_self_eq_norm_sq, inner_E2]; ring

theorem ext_E2 {v w : E2} (h0 : v 0 = w 0) (h1 : v 1 = w 1) : v = w := by
  ext i; fin_cases i
  · exact h0
  · exact h1

theorem inner_Tvec (n : E2) (s : ℝ) :
    inner ℝ n (Tvec q L s) = n 0 * sin (Theta q L s) + n 1 * cos (Theta q L s) := by
  rw [inner_E2]; simp [Tvec]

theorem e1_eq : e1 = (1 / 2 : ℝ) • twoE1 := by
  apply ext_E2 <;> simp [e1, twoE1]

theorem inner_Tvec_self (s : ℝ) : inner ℝ (Tvec q L s) (Tvec q L s) = 1 := by
  rw [real_inner_self_eq_norm_sq, norm_Tvec]; norm_num

/-! ### One-sided derivative tests at a maximiser on an interval -/

theorem deriv_nonpos_of_max {f : ℝ → ℝ} {f' a b x : ℝ} (hx : x ∈ Icc a b) (hxb : x < b)
    (hmax : ∀ y ∈ Icc a b, f y ≤ f x) (hd : HasDerivWithinAt f f' (Icc a b) x) : f' ≤ 0 := by
  have hloc : IsLocalMaxOn f (Icc a b) x := eventually_nhdsWithin_of_forall hmax
  have hseg : segment ℝ x b ⊆ Icc a b :=
    (convex_Icc a b).segment_subset hx ⟨hx.1.trans hxb.le, le_rfl⟩
  have h := hloc.hasFDerivWithinAt_nonpos hd.hasFDerivWithinAt
    (sub_mem_posTangentConeAt_of_segment_subset hseg)
  simp at h
  nlinarith

theorem deriv_nonneg_of_max {f : ℝ → ℝ} {f' a b x : ℝ} (hx : x ∈ Icc a b) (hax : a < x)
    (hmax : ∀ y ∈ Icc a b, f y ≤ f x) (hd : HasDerivWithinAt f f' (Icc a b) x) : 0 ≤ f' := by
  have hloc : IsLocalMaxOn f (Icc a b) x := eventually_nhdsWithin_of_forall hmax
  have hseg : segment ℝ x a ⊆ Icc a b :=
    (convex_Icc a b).segment_subset hx ⟨le_rfl, hax.le.trans hx.2⟩
  have h := hloc.hasFDerivWithinAt_nonpos hd.hasFDerivWithinAt
    (sub_mem_posTangentConeAt_of_segment_subset hseg)
  simp at h
  nlinarith

/-! ### The face of a convex hull exposed by a linear functional -/

theorem mem_convexHull_face {S : Set E2} {n x : E2} {m : ℝ} (hx : x ∈ convexHull ℝ S)
    (hle : ∀ y ∈ S, inner ℝ n y ≤ m) (hxm : inner ℝ n x = m) :
    x ∈ convexHull ℝ {y ∈ S | inner ℝ n y = m} := by
  classical
  rw [convexHull_eq] at hx
  obtain ⟨ι, t, w, z, hw0, hw1, hz, hc⟩ := hx
  have hc' : (t.filter fun i => w i ≠ 0).centerMass w z = x := by
    rw [Finset.centerMass_filter_ne_zero]; exact hc
  have hsum' : ∑ i ∈ t.filter (fun i => w i ≠ 0), w i = 1 := by
    rw [Finset.sum_filter_ne_zero]; exact hw1
  rw [← hc']
  refine Finset.centerMass_mem_convexHull _ (fun i hi => hw0 i (Finset.mem_filter.1 hi).1)
    (by rw [hsum']; exact one_pos) ?_
  intro i hi
  have hi' := Finset.mem_filter.1 hi
  refine ⟨hz i hi'.1, ?_⟩
  have hx_eq : x = ∑ j ∈ t, w j • z j := by
    rw [← hc, Finset.centerMass_eq_of_sum_1 _ _ hw1]
  have hinner : inner ℝ n x = ∑ j ∈ t, w j * inner ℝ n (z j) := by
    rw [hx_eq, inner_sum]; simp [inner_smul_right]
  have hm : ∑ j ∈ t, w j * (m - inner ℝ n (z j)) = 0 := by
    simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hw1, one_mul]
    rw [← hinner, hxm]; ring
  have hnn : ∀ j ∈ t, 0 ≤ w j * (m - inner ℝ n (z j)) := fun j hj =>
    mul_nonneg (hw0 j hj) (sub_nonneg.2 (hle _ (hz j hj)))
  have h0 := (Finset.sum_eq_zero_iff_of_nonneg hnn).1 hm i hi'.1
  rcases mul_eq_zero.1 h0 with h | h
  · exact absurd h hi'.2
  · linarith

/-! ### The boundary curve -/

theorem gam_of_le {s : ℝ} (h : s ≤ u) : gam q L u s = zbar q L s := by
  simp [gam, h]

theorem gam_of_ge {s : ℝ} (h : u ≤ s) :
    gam q L u s = zbar q L u + (s - u) • Tvec q L u := by
  unfold gam
  split_ifs with h'
  · have : s = u := le_antisymm h' h
    subst this; simp
  · rfl

theorem Tb_of_le {s : ℝ} (h : s ≤ u) : Tb q L u s = Tvec q L s := by
  unfold Tb; rw [min_eq_left h]

theorem Tb_of_ge {s : ℝ} (h : u ≤ s) : Tb q L u s = Tvec q L u := by
  unfold Tb; rw [min_eq_right h]

theorem zbar_zero : zbar q L 0 = 0 := by
  apply ext_E2 <;> simp [zbar, zbar1_zero, zbar2_zero]

theorem gam_zero (hu0 : 0 < u) : gam q L u 0 = 0 := by
  rw [gam_of_le hu0.le, zbar_zero]

theorem gam_L (huL : u < L) : gam q L u L = pend q L u := by
  rw [gam_of_ge huL.le]; rfl

theorem gam_mem_K {s : ℝ} (hs : s ∈ Icc 0 L) : gam q L u s ∈ K q L u :=
  subset_convexHull ℝ _ (mem_image_of_mem _ hs)

/-- (F2) `γ_bdy` is `C¹` on `[0, L]` with derivative `T_bdy`. -/
theorem hasDerivWithinAt_gam (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (huL : u < L) {s : ℝ} (hs : s ∈ Icc 0 L) :
    HasDerivWithinAt (gam q L u) (Tb q L u s) (Icc 0 L) s := by
  have haff : ∀ x, HasDerivAt (fun x : ℝ => zbar q L u + (x - u) • Tvec q L u)
      (Tvec q L u) x := by
    intro x
    have h1 : HasDerivAt (fun x : ℝ => x - u) 1 x := (hasDerivAt_id x).sub_const u
    have := (h1.smul_const (Tvec q L u)).const_add (zbar q L u)
    simpa using this
  rcases lt_trichotomy s u with h | h | h
  · rw [Tb_of_le h.le]
    refine (hasDerivWithinAt_zbar hq0 hq1 hL0 hL1 hs).congr_of_eventuallyEq ?_ (gam_of_le h.le)
    filter_upwards [mem_nhdsWithin_of_mem_nhds (Iio_mem_nhds h)] with x hx
    exact gam_of_le (le_of_lt hx)
  · rw [h] at hs ⊢
    rw [Tb_of_le le_rfl]
    have h1 : HasDerivWithinAt (gam q L u) (Tvec q L u) (Icc 0 u) u :=
      HasDerivWithinAt.congr (f := zbar q L)
        ((hasDerivWithinAt_zbar hq0 hq1 hL0 hL1 hs).mono (Icc_subset_Icc_right huL.le))
        (fun x hx => gam_of_le hx.2) (gam_of_le le_rfl)
    have h2 : HasDerivWithinAt (gam q L u) (Tvec q L u) (Icc u L) u :=
      HasDerivWithinAt.congr (f := fun x : ℝ => zbar q L u + (x - u) • Tvec q L u)
        (haff u).hasDerivWithinAt (fun x hx => gam_of_ge hx.1) (gam_of_ge le_rfl)
    have h3 := h1.union h2
    rwa [Icc_union_Icc_eq_Icc hs.1 huL.le] at h3
  · rw [Tb_of_ge h.le]
    refine ((haff s).hasDerivWithinAt).congr_of_eventuallyEq ?_ (gam_of_ge h.le)
    filter_upwards [mem_nhdsWithin_of_mem_nhds (Ioi_mem_nhds h)] with x hx
    exact gam_of_ge (le_of_lt hx)

/-- (F2') the support function `s ↦ ⟨n, γ_bdy(s)⟩` has derivative `⟨n, T_bdy(s)⟩`. -/
theorem hasDerivWithinAt_h (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (huL : u < L) (n : E2) {s : ℝ} (hs : s ∈ Icc 0 L) :
    HasDerivWithinAt (fun s => inner ℝ n (gam q L u s)) (inner ℝ n (Tb q L u s)) (Icc 0 L) s := by
  have := (hasDerivWithinAt_const s (Icc 0 L) n).inner ℝ
    (hasDerivWithinAt_gam hq0 hq1 hL0 hL1 huL hs)
  simpa using this

/-- Rolle for the support function. -/
theorem exists_inner_Tb_eq_zero (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (huL : u < L) (n : E2) {a b : ℝ} (ha : 0 ≤ a) (hab : a < b) (hb : b ≤ L)
    (heq : inner ℝ n (gam q L u a) = inner ℝ n (gam q L u b)) :
    ∃ c ∈ Ioo a b, inner ℝ n (Tb q L u c) = 0 := by
  have hd := fun (s : ℝ) (hs : s ∈ Icc 0 L) => hasDerivWithinAt_h hq0 hq1 hL0 hL1 huL n hs
  obtain ⟨c, hc, hc'⟩ := exists_hasDerivAt_eq_slope (fun s => inner ℝ n (gam q L u s))
    (fun s => inner ℝ n (Tb q L u s)) hab
    (fun x hx => ((hd x ⟨ha.trans hx.1, hx.2.trans hb⟩).continuousWithinAt).mono
      (Icc_subset_Icc ha hb))
    (fun x hx => (hd x ⟨by linarith [hx.1], by linarith [hx.2]⟩).hasDerivAt
      (Icc_mem_nhds (by linarith [hx.1]) (by linarith [hx.2])))
  refine ⟨c, hc, ?_⟩
  rw [hc', heq, sub_self, zero_div]

/-- Two tangents of the arc at distinct parameters in `[0, u]` are linearly independent. -/
theorem eq_zero_of_inner_Tvec (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hu : u ∈ Ioo 0 (scut q L)) {n : E2} {s₁ s₂ : ℝ} (h0 : 0 ≤ s₁) (h12 : s₁ < s₂)
    (h2u : s₂ ≤ u) (h1 : inner ℝ n (Tvec q L s₁) = 0) (h2 : inner ℝ n (Tvec q L s₂) = 0) :
    n = 0 := by
  have hsc := scut_mem hq0 hq1 hL0 hL1
  have huL : u < L := lt_trans hu.2 hsc.2
  have hmono := strictMonoOn_Theta hq0 hq1 hL0 hL1
  have hs1 : s₁ ∈ Icc 0 L := ⟨h0, by linarith⟩
  have hs2 : s₂ ∈ Icc 0 L := ⟨by linarith, by linarith⟩
  have huI : u ∈ Icc 0 L := ⟨hu.1.le, huL.le⟩
  have hθ12 : Theta q L s₁ < Theta q L s₂ := hmono hs1 hs2 h12
  have hθ2 : Theta q L s₂ < 0 := by
    have h := (Theta_mem_of_lt_scut hq0 hq1 hL0 hL1 hu).2
    have h' := hmono.monotoneOn hs2 huI h2u
    linarith
  have hθ1 : -(π / 2) ≤ Theta q L s₁ := by
    have h := hmono.monotoneOn ⟨le_rfl, hL0.le⟩ hs1 h0
    rw [Theta_zero hq0 hq1 hL0 hL1] at h
    linarith [arcsin_le_pi_div_two (qt q * L)]
  have hsin : 0 < sin (Theta q L s₂ - Theta q L s₁) :=
    sin_pos_of_pos_of_lt_pi (by linarith) (by linarith [pi_pos])
  rw [inner_Tvec] at h1 h2
  have e0 : n 0 * sin (Theta q L s₂ - Theta q L s₁) = 0 := by
    rw [sin_sub]; linear_combination cos (Theta q L s₁) * h2 - cos (Theta q L s₂) * h1
  have e1 : n 1 * sin (Theta q L s₂ - Theta q L s₁) = 0 := by
    rw [sin_sub]; linear_combination sin (Theta q L s₂) * h1 - sin (Theta q L s₁) * h2
  apply ext_E2
  · simpa using (mul_eq_zero.1 e0).resolve_right hsin.ne'
  · simpa using (mul_eq_zero.1 e1).resolve_right hsin.ne'

/-! ### `ψ` and `ϖ₀ - v/2` along the boundary curve -/

theorem psi_eq (v : E2) : psi q L u v =
    A q L - 1 / 4 * ‖v - twoE1‖ ^ 2 + (2 * qt q + 1) / 4 * (max 0 (tco q L u v)) ^ 2 := by
  have e0 : (v - twoE1) 0 = v 0 - 2 := by simp [twoE1]
  have e1 : (v - twoE1) 1 = v 1 := by simp [twoE1]
  unfold psi psit A
  rw [norm_sq_E2, norm_sq_E2, e0, e1]; ring

theorem inner_zbar_sub_Tvec (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    {s : ℝ} (hs : s ∈ Icc 0 L) :
    inner ℝ (zbar q L s - twoE1) (Tvec q L s) = 2 * qt q * (L - s) := by
  have h := inner_twoE1_sub_zbar_Tvec hq0 hq1 hL0 hL1 hs
  rw [← neg_sub, inner_neg_left]; linarith [h.1, h.2]

theorem norm_zbar_sub_sq (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    {s : ℝ} (hs : s ∈ Icc 0 L) :
    ‖zbar q L s - twoE1‖ ^ 2 = 4 * (A q L - qt q / 2 * (L - s) ^ 2) := by
  rw [norm_zbar_sub hq0 hq1 hL0 hL1 hs,
    Rbar_sq hq0 hq1 hL0 (good_of_mem hq0 hq1 hL0 hL1 hs)]

theorem tco_tangent (τ : ℝ) : tco q L u (zbar q L u + τ • Tvec q L u) = τ := by
  unfold tco
  rw [add_sub_cancel_left, inner_smul_left, inner_Tvec_self]; simp

theorem psi_tangent (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hu0 : 0 < u) (huL : u < L) {τ : ℝ} (hτ : 0 ≤ τ) :
    psi q L u (zbar q L u + τ • Tvec q L u) = qt q / 2 * (L - u - τ) ^ 2 := by
  have huI : u ∈ Icc 0 L := ⟨hu0.le, huL.le⟩
  rw [psi_eq, tco_tangent, max_eq_right hτ]
  have e : zbar q L u + τ • Tvec q L u - twoE1 = (zbar q L u - twoE1) + τ • Tvec q L u := by
    module
  rw [e, norm_add_sq_real, norm_zbar_sub_sq hq0 hq1 hL0 hL1 huI, inner_smul_right,
    inner_zbar_sub_Tvec hq0 hq1 hL0 hL1 huI, norm_smul, norm_Tvec, mul_one, Real.norm_eq_abs,
    sq_abs]
  ring

theorem avec_tangent {τ : ℝ} (hτ : 0 ≤ τ) :
    avec q L u (zbar q L u + τ • Tvec q L u) =
      (1 / 2 : ℝ) • (twoE1 - zbar q L u) + (qt q * τ) • Tvec q L u := by
  unfold avec
  rw [tco_tangent, max_eq_right hτ, e1_eq]
  module

/-- (F3) `ψ(γ_bdy(s)) = (q̃/2)(L - s)²`. -/
theorem psi_gam (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hu0 : 0 < u) (huL : u < L) (ht : ∀ s ∈ Icc 0 u, tco q L u (zbar q L s) ≤ 0)
    {s : ℝ} (hs : s ∈ Icc 0 L) :
    psi q L u (gam q L u s) = qt q / 2 * (L - s) ^ 2 := by
  rcases le_total s u with h | h
  · rw [gam_of_le h, psi_eq, max_eq_left (ht s ⟨hs.1, h⟩),
      norm_zbar_sub_sq hq0 hq1 hL0 hL1 hs]
    ring
  · rw [gam_of_ge h, psi_tangent hq0 hq1 hL0 hL1 hu0 huL (sub_nonneg.2 h)]
    ring

/-- (F4) `⟨ϖ₀(γ_bdy(s)) - γ_bdy(s)/2, T_bdy(s)⟩ = -q̃(L - s)`. -/
theorem inner_avec_gam (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hu0 : 0 < u) (huL : u < L) (ht : ∀ s ∈ Icc 0 u, tco q L u (zbar q L s) ≤ 0)
    {s : ℝ} (hs : s ∈ Icc 0 L) :
    inner ℝ (avec q L u (gam q L u s)) (Tb q L u s) = -(qt q * (L - s)) := by
  rcases le_total s u with h | h
  · have e : avec q L u (zbar q L s) = (-(1 / 2) : ℝ) • (zbar q L s - twoE1) := by
      unfold avec
      rw [max_eq_left (ht s ⟨hs.1, h⟩), e1_eq]
      module
    rw [gam_of_le h, Tb_of_le h, e, inner_smul_left, inner_zbar_sub_Tvec hq0 hq1 hL0 hL1 hs]
    simp; ring
  · have huI : u ∈ Icc 0 L := ⟨hu0.le, huL.le⟩
    have e : (1 / 2 : ℝ) • (twoE1 - zbar q L u) = (-(1 / 2) : ℝ) • (zbar q L u - twoE1) := by
      module
    rw [gam_of_ge h, Tb_of_ge h, avec_tangent (sub_nonneg.2 h), e, inner_add_left,
      inner_smul_left, inner_smul_left, inner_zbar_sub_Tvec hq0 hq1 hL0 hL1 huI,
      inner_Tvec_self]
    simp; ring

/-! ### Case 1: `v` on the boundary curve -/

theorem case_curve (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hu0 : 0 < u) (huL : u < L) (ht : ∀ s ∈ Icc 0 u, tco q L u (zbar q L s) ≤ 0)
    {s : ℝ} (hs : s ∈ Icc 0 L) {n : E2}
    (hn : ∀ k ∈ K q L u, inner ℝ n (k - gam q L u s) ≤ 0) :
    2 * qt q * psi q L u (gam q L u s) ≤ ‖avec q L u (gam q L u s) + n‖ ^ 2 := by
  have hqt := qt_pos hq0 hq1
  rw [psi_gam hq0 hq1 hL0 hL1 hu0 huL ht hs]
  rcases eq_or_lt_of_le hs.2 with h | h
  · rw [h]; simp
  · have hmax : ∀ y ∈ Icc 0 L, inner ℝ n (gam q L u y) ≤ inner ℝ n (gam q L u s) := by
      intro y hy
      have := hn _ (gam_mem_K hy)
      rw [inner_sub_right] at this; linarith
    have hTn : inner ℝ n (Tb q L u s) ≤ 0 :=
      deriv_nonpos_of_max hs h hmax (hasDerivWithinAt_h hq0 hq1 hL0 hL1 huL n hs)
    have hnT : ‖Tb q L u s‖ = 1 := norm_Tvec _ _ _
    have key : qt q * (L - s) ≤ ‖avec q L u (gam q L u s) + n‖ := by
      have h1 : inner ℝ (avec q L u (gam q L u s) + n) (-Tb q L u s) ≤
          ‖avec q L u (gam q L u s) + n‖ * ‖-Tb q L u s‖ := real_inner_le_norm _ _
      rw [norm_neg, hnT, mul_one, inner_neg_right, inner_add_left,
        inner_avec_gam hq0 hq1 hL0 hL1 hu0 huL ht hs] at h1
      linarith
    have h0 : 0 ≤ qt q * (L - s) := mul_nonneg hqt.le (by linarith)
    calc 2 * qt q * (qt q / 2 * (L - s) ^ 2) = (qt q * (L - s)) ^ 2 := by ring
      _ ≤ ‖avec q L u (gam q L u s) + n‖ ^ 2 := pow_le_pow_left₀ h0 key 2

/-! ### Case 2: `v` off the boundary curve -/

/-- If the support function `h(s) = ⟨n, γ_bdy(s)⟩` (with `n ≠ 0`) attains its maximum over
`[0, L]` at two parameters `a < b` with `a < u`, then `a = 0` and `b = L`. -/
theorem endpoints_of_two (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hu : u ∈ Ioo 0 (scut q L)) {n : E2} (hn0 : n ≠ 0) {m a b : ℝ}
    (hle : ∀ s ∈ Icc 0 L, inner ℝ n (gam q L u s) ≤ m)
    (ha : a ∈ Icc 0 L) (hb : b ∈ Icc 0 L) (hab : a < b) (hau : a < u)
    (hma : inner ℝ n (gam q L u a) = m) (hmb : inner ℝ n (gam q L u b) = m) :
    a = 0 ∧ b = L := by
  have hsc := scut_mem hq0 hq1 hL0 hL1
  have huL : u < L := lt_trans hu.2 hsc.2
  have hd := fun (s : ℝ) (hs : s ∈ Icc 0 L) => hasDerivWithinAt_h hq0 hq1 hL0 hL1 huL n hs
  constructor
  · by_contra ha0
    have ha0' : 0 < a := lt_of_le_of_ne ha.1 (Ne.symm ha0)
    have hmax : ∀ y ∈ Icc 0 L, inner ℝ n (gam q L u y) ≤ inner ℝ n (gam q L u a) := by
      intro y hy; rw [hma]; exact hle y hy
    have hTa : inner ℝ n (Tb q L u a) = 0 :=
      le_antisymm (deriv_nonpos_of_max ha (hab.trans_le hb.2) hmax (hd a ha))
        (deriv_nonneg_of_max ha ha0' hmax (hd a ha))
    rw [Tb_of_le hau.le] at hTa
    obtain ⟨c, hc, hTc⟩ := exists_inner_Tb_eq_zero hq0 hq1 hL0 hL1 huL n ha.1 hab hb.2
      (hma.trans hmb.symm)
    exact hn0 (eq_zero_of_inner_Tvec hq0 hq1 hL0 hL1 hu ha.1 (lt_min hc.1 hau)
      (min_le_right c u) hTa hTc)
  · by_contra hbL
    have hbL' : b < L := lt_of_le_of_ne hb.2 hbL
    have hb0 : 0 < b := lt_of_le_of_lt ha.1 hab
    have hmax : ∀ y ∈ Icc 0 L, inner ℝ n (gam q L u y) ≤ inner ℝ n (gam q L u b) := by
      intro y hy; rw [hmb]; exact hle y hy
    have hTb : inner ℝ n (Tb q L u b) = 0 :=
      le_antisymm (deriv_nonpos_of_max hb hbL' hmax (hd b hb))
        (deriv_nonneg_of_max hb hb0 hmax (hd b hb))
    -- the value at `b' = min b u` is also the maximum
    have hmb' : inner ℝ n (gam q L u (min b u)) = m := by
      rcases le_total b u with h | h
      · rw [min_eq_left h]; exact hmb
      · rw [min_eq_right h, gam_of_le le_rfl]
        rw [gam_of_ge h, inner_add_right, inner_smul_right] at hmb
        rw [Tb_of_ge h] at hTb
        rw [hTb] at hmb
        linarith
    have hab' : a < min b u := lt_min hab hau
    obtain ⟨c, hc, hTc⟩ := exists_inner_Tb_eq_zero hq0 hq1 hL0 hL1 huL n ha.1 hab'
      ((min_le_left b u).trans hb.2) (hma.trans hmb'.symm)
    rw [Tb_of_le (hc.2.le.trans (min_le_right b u))] at hTc
    exact hn0 (eq_zero_of_inner_Tvec hq0 hq1 hL0 hL1 hu (ha.1.trans hc.1.le) hc.2
      (min_le_right b u) hTc hTb)

/-- The tangent segment `γ_bdy([u, L])` is convex. -/
theorem convex_gam_segment : Convex ℝ (gam q L u '' Icc u L) := by
  rintro _ ⟨s₁, hs₁, rfl⟩ _ ⟨s₂, hs₂, rfl⟩ a b ha hb hab
  refine ⟨a * s₁ + b * s₂, ⟨?_, ?_⟩, ?_⟩
  · calc u = a * u + b * u := by rw [← add_mul, hab, one_mul]
      _ ≤ a * s₁ + b * s₂ :=
        add_le_add (mul_le_mul_of_nonneg_left hs₁.1 ha) (mul_le_mul_of_nonneg_left hs₂.1 hb)
  · calc a * s₁ + b * s₂ ≤ a * L + b * L :=
        add_le_add (mul_le_mul_of_nonneg_left hs₁.2 ha) (mul_le_mul_of_nonneg_left hs₂.2 hb)
      _ = L := by rw [← add_mul, hab, one_mul]
  · have hu' : u ≤ a * s₁ + b * s₂ := by
      calc u = a * u + b * u := by rw [← add_mul, hab, one_mul]
        _ ≤ a * s₁ + b * s₂ :=
          add_le_add (mul_le_mul_of_nonneg_left hs₁.1 ha) (mul_le_mul_of_nonneg_left hs₂.1 hb)
    rw [gam_of_ge hu', gam_of_ge hs₁.1, gam_of_ge hs₂.1]
    have hb' : b = 1 - a := by linarith
    subst hb'
    module

/-- For `v ∈ K` off the curve and `n ≠ 0` normal to `K` at `v`, the support function attains
its maximum `⟨n, v⟩` at both endpoints of the curve. -/
theorem endpoints_max (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hu : u ∈ Ioo 0 (scut q L)) {v n : E2} (hv : v ∈ K q L u)
    (hn : ∀ k ∈ K q L u, inner ℝ n (k - v) ≤ 0) (hnot : v ∉ gam q L u '' Icc 0 L)
    (hn0 : n ≠ 0) :
    inner ℝ n (gam q L u 0) = inner ℝ n v ∧ inner ℝ n (gam q L u L) = inner ℝ n v := by
  have hsc := scut_mem hq0 hq1 hL0 hL1
  have huL : u < L := lt_trans hu.2 hsc.2
  have hle : ∀ s ∈ Icc 0 L, inner ℝ n (gam q L u s) ≤ inner ℝ n v := by
    intro s hs
    have := hn _ (gam_mem_K hs)
    rw [inner_sub_right] at this; linarith
  have hface : v ∈ convexHull ℝ {y ∈ gam q L u '' Icc 0 L | inner ℝ n y = inner ℝ n v} :=
    mem_convexHull_face hv (by rintro _ ⟨s, hs, rfl⟩; exact hle s hs) rfl
  by_cases hP : ∃ a ∈ Icc 0 L, a < u ∧ inner ℝ n (gam q L u a) = inner ℝ n v
  · obtain ⟨a, ha, hau, hma⟩ := hP
    by_cases hQ : ∃ b ∈ Icc 0 L, b ≠ a ∧ inner ℝ n (gam q L u b) = inner ℝ n v
    · obtain ⟨b, hb, hba, hmb⟩ := hQ
      rcases lt_or_gt_of_ne hba with h | h
      · obtain ⟨rfl, rfl⟩ := endpoints_of_two hq0 hq1 hL0 hL1 hu hn0 hle hb ha h
          (h.trans hau) hmb hma
        exact ⟨hmb, hma⟩
      · obtain ⟨rfl, rfl⟩ := endpoints_of_two hq0 hq1 hL0 hL1 hu hn0 hle ha hb h hau hma hmb
        exact ⟨hma, hmb⟩
    · exfalso
      have hsub : {y ∈ gam q L u '' Icc 0 L | inner ℝ n y = inner ℝ n v} ⊆ {gam q L u a} := by
        rintro _ ⟨⟨s, hs, rfl⟩, hy⟩
        by_contra hne
        have hsa : s ≠ a := fun h => hne (by rw [h]; rfl)
        exact hQ ⟨s, hs, hsa, hy⟩
      have := convexHull_mono (𝕜 := ℝ) hsub hface
      rw [convexHull_singleton] at this
      exact hnot ⟨a, ha, (mem_singleton_iff.1 this).symm⟩
  · exfalso
    have hsub : {y ∈ gam q L u '' Icc 0 L | inner ℝ n y = inner ℝ n v} ⊆
        gam q L u '' Icc u L := by
      rintro _ ⟨⟨s, hs, rfl⟩, hy⟩
      refine ⟨s, ⟨?_, hs.2⟩, rfl⟩
      by_contra hsu
      exact hP ⟨s, hs, not_le.1 hsu, hy⟩
    have := convexHull_min hsub convex_gam_segment hface
    obtain ⟨s, hs, rfl⟩ := this
    exact hnot ⟨s, ⟨hu.1.le.trans hs.1, hs.2⟩, rfl⟩

theorem case_off_curve (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hu : u ∈ Ioo 0 (scut q L))
    (hM : ∀ v ∈ K q L u, 2 * qt q * psi q L u v ≤ ‖avec q L u v‖ ^ 2)
    (hp : 0 < pend q L u 1)
    (hT : 0 < inner ℝ (Tvec q L u) (nc q L u))
    (hz : inner ℝ (zbar q L u) (nc q L u) < 0)
    {v n : E2} (hv : v ∈ K q L u)
    (hn : ∀ k ∈ K q L u, inner ℝ n (k - v) ≤ 0) (hnot : v ∉ gam q L u '' Icc 0 L) :
    2 * qt q * psi q L u v ≤ ‖avec q L u v + n‖ ^ 2 := by
  by_cases hn0 : n = 0
  · rw [hn0, add_zero]; exact hM v hv
  have hsc := scut_mem hq0 hq1 hL0 hL1
  have huL : u < L := lt_trans hu.2 hsc.2
  have hqt := qt_pos hq0 hq1
  obtain ⟨h0, hL⟩ := endpoints_max hq0 hq1 hL0 hL1 hu hv hn hnot hn0
  rw [gam_zero hu.1, inner_zero_right] at h0
  rw [gam_L huL, ← h0] at hL
  -- `n = b • nc`
  set b : ℝ := n 0 / pend q L u 1 with hbdef
  have hnb : n = b • nc q L u := by
    rw [inner_E2] at hL
    apply ext_E2
    · simp only [nc, PiLp.smul_apply, smul_eq_mul]
      simp only [hbdef]
      field_simp
      simp
    · simp only [nc, PiLp.smul_apply, smul_eq_mul]
      simp only [hbdef]
      field_simp
      simp
      linarith
  -- `b ≥ 0`
  have hb : 0 ≤ b := by
    have h1 := hn _ (gam_mem_K (u := u) (q := q) ⟨hu.1.le, huL.le⟩)
    rw [inner_sub_right, ← h0, sub_zero, gam_of_le le_rfl, hnb, inner_smul_left,
      real_inner_comm] at h1
    simp only [conj_trivial] at h1
    by_contra hneg
    have hneg' : b < 0 := not_le.1 hneg
    nlinarith
  have he1 : inner ℝ e1 (nc q L u) = pend q L u 1 := by
    rw [inner_E2]; simp [e1, nc]
  have hvn : inner ℝ v n = 0 := by rw [real_inner_comm]; exact h0.symm
  have hav : 0 ≤ inner ℝ (avec q L u v) n := by
    unfold avec
    rw [inner_sub_left, inner_add_left, inner_smul_left, inner_smul_left, hvn]
    rw [hnb, inner_smul_right, inner_smul_right, he1]
    simp only [conj_trivial]
    have hmx : 0 ≤ max 0 (tco q L u v) := le_max_left _ _
    have h2 : 0 ≤ (2 * qt q + 1) / 2 * max 0 (tco q L u v) *
        (b * inner ℝ (Tvec q L u) (nc q L u)) := by positivity
    have h3 : 0 ≤ b * pend q L u 1 := mul_nonneg hb hp.le
    linarith
  calc 2 * qt q * psi q L u v ≤ ‖avec q L u v‖ ^ 2 := hM v hv
    _ ≤ ‖avec q L u v + n‖ ^ 2 := by
      rw [norm_add_sq_real]
      nlinarith [sq_nonneg ‖n‖]

end Normal

open PLRate.L4.Normal in
/-- **Lemma L4, Part (2)** (main.tex l.630-651), normal-cone form: for every `v ∈ K` and every
`n ∈ N_K(v)`, `2 q̃ ψ(v) ≤ ‖(ϖ₀(v) - v/2) + n‖²`. -/
theorem psi_PL_of {q L u : ℝ} (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hu : u ∈ Ioo 0 (scut q L))
    (hM : ∀ v ∈ K q L u, 2 * qt q * psi q L u v ≤ ‖avec q L u v‖ ^ 2)
    (hp : 0 < pend q L u 1)
    (hT : 0 < inner ℝ (Tvec q L u) (nc q L u))
    (hz : inner ℝ (zbar q L u) (nc q L u) < 0)
    (ht : ∀ s ∈ Icc 0 u, tco q L u (zbar q L s) ≤ 0) :
    ∀ v ∈ K q L u, ∀ n : E2, (∀ k ∈ K q L u, inner ℝ n (k - v) ≤ 0) →
      2 * qt q * psi q L u v ≤ ‖avec q L u v + n‖ ^ 2 := by
  intro v hv n hn
  have hsc := scut_mem hq0 hq1 hL0 hL1
  have huL : u < L := lt_trans hu.2 hsc.2
  by_cases hc : v ∈ gam q L u '' Icc 0 L
  · obtain ⟨s, hs, rfl⟩ := hc
    exact case_curve hq0 hq1 hL0 hL1 hu.1 huL ht hs hn
  · exact case_off_curve hq0 hq1 hL0 hL1 hu hM hp hT hz hv hn hc

end L4

end PLRate

#print axioms PLRate.L4.psi_PL_of
