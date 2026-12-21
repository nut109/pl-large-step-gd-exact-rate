/-
Lemma L3(2)–(3) (involute reachability upper bound), in the form `L3Statement` of `Defs.lean`.

For every admissible planar curve `w` (1-Lipschitz on `[0, L]`, `w 0 = 0`, `w₂ ≥ 0`, outside the
growing sphere) the point `s = s*` satisfies
`(q̃/2)(L − s*)² + ½‖w(s*) − x₁‖² ≤ E_exact(γ, q, L)`.

Route (support-function argument; the paper's written proof of Theorem L3 Part (2) follows it,
an earlier version used an arrival-time function and the eikonal equation, now Part (4)):
with `p := w(s*)`, `R̃ := ‖z̄(u₀) − x₁‖ + (s* − u₀)` it suffices to show `‖p − x₁‖ ≤ R̃`.
* (G)  `g(u) := ‖z̄(u) + (s* − u) T(u) − x₁‖² = (ξ(u) + (s* − u))² + χ(u)²` has
       `g' = 2 (s* − u) κ χ`, so `g ≤ g(u₀) ≤ R̃²` on `[0, s*]` by the sign structure of `χ`.
* (M)  hence `⟨p − x₁, T(u)⟩ ≤ (s* − u) + ξ(u) ≤ R̃` for `u ∈ [0, s*]`
       (polar tangent bound + Lipschitz).
* a case analysis on the direction of `p − x₁` (lemma `core`) concludes.

Only `0 < q < 1 < γ` is used; the paper's `γ < 2 − q` is not needed.
-/
import Mathlib
import PLRate.Branch
import PLRate.Polar

open Set Real

namespace PLRate

open PLRate.Curve

namespace L3

variable {q γ L : ℝ}

/-! ## The function `g` -/

/-- `g(u) = ‖z̄(u) + (s − u) T(u) − x₁‖² = (ξ(u) + (s − u))² + χ(u)²`
(coordinates of `z̄(u) + (s − u) T(u) − x₁` in the orthonormal frame `{T(u), N(u)}`). -/
noncomputable def gfun (q γ L s u : ℝ) : ℝ := (xi q γ L u + (s - u)) ^ 2 + chi q γ L u ^ 2

/-- `g'(u) = 2 (s − u) κ(u) χ(u)` on `(0, L]`. -/
theorem hasDerivAt_gfun (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) (s : ℝ)
    {u : ℝ} (hu : u ∈ Ioc 0 L) :
    HasDerivAt (gfun q γ L s) (2 * (s - u) * (kappa q L u * chi q γ L u)) u := by
  have hτ := good_of_mem_Ioc hq0 hq1 hL0 hL1 hu
  have hξ := hasDerivAt_xi (γ := γ) hq0 hq1 hL0 hL1 hτ
  have hχ := hasDerivAt_chi (γ := γ) hq0 hq1 hL0 hL1 hτ
  have h1 : HasDerivAt (fun x => xi q γ L x + (s - x)) (kappa q L u * chi q γ L u) u := by
    have := hξ.add ((hasDerivAt_id' u).const_sub s)
    exact this.congr_deriv (by ring)
  have h := (h1.mul h1).add (hχ.mul hχ)
  have heq : gfun q γ L s = fun x =>
      (xi q γ L x + (s - x)) * (xi q γ L x + (s - x)) + chi q γ L x * chi q γ L x := by
    funext x; unfold gfun; ring
  rw [heq]
  exact h.congr_deriv (by ring)

theorem continuousOn_gfun (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (s : ℝ) : ContinuousOn (gfun q γ L s) (Icc 0 L) := by
  have h : ContinuousOn (fun x => (xi q γ L x + (s - x)) ^ 2 + chi q γ L x ^ 2) (Icc 0 L) :=
    (((continuousOn_xi hq0 hq1 hL0 hL1).add (continuousOn_const.sub continuousOn_id)).pow 2).add
      ((continuousOn_chi hq0 hq1 hL0 hL1).pow 2)
  exact h

/-- **(G), first half**: `g(u) ≤ g(u₀)` for `u ∈ [0, s*]`
(`g` increases on `[0, u₀]` where `χ > 0`, and decreases on `[u₀, s*]` where `χ < 0`;
in Branch A, `s* = u₀`). -/
theorem gfun_le_u0 (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) {u : ℝ} (hu : u ∈ Icc 0 (sstar q γ L)) :
    gfun q γ L (sstar q γ L) u ≤ gfun q γ L (sstar q γ L) (u0 q γ L) := by
  have hsc := scut_mem hq0 hq1 hL0 hL1
  obtain ⟨hu0, hu0s, hssc⟩ := u0_mem (γ := γ) hq0 hq1 hγ1 hL0 hL1
  have hsL : sstar q γ L < L := hssc.trans hsc.2
  have hcont := continuousOn_gfun (γ := γ) hq0 hq1 hL0 hL1 (sstar q γ L)
  have hmono : MonotoneOn (gfun q γ L (sstar q γ L)) (Icc 0 (u0 q γ L)) := by
    apply monotoneOn_of_deriv_nonneg (convex_Icc _ _)
      (hcont.mono (Icc_subset_Icc_right (by linarith)))
    · intro x hx
      rw [interior_Icc] at hx
      exact (hasDerivAt_gfun hq0 hq1 hL0 hL1 (sstar q γ L)
        ⟨hx.1, by linarith [hx.2]⟩).differentiableAt.differentiableWithinAt
    · intro x hx
      rw [interior_Icc] at hx
      have hxL : x ∈ Ioc 0 L := ⟨hx.1, by linarith [hx.2]⟩
      rw [(hasDerivAt_gfun hq0 hq1 hL0 hL1 (sstar q γ L) hxL).deriv]
      have hκ := kappa_pos hq0 hq1 hL0 (good_of_mem_Ioc hq0 hq1 hL0 hL1 hxL)
      have hχ := chi_pos_before_u0 hq0 hq1 hγ1 hL0 hL1 x hx
      have h1 : 0 ≤ sstar q γ L - x := by linarith [hx.2]
      have h2 : 0 ≤ kappa q L x * chi q γ L x := (mul_pos hκ hχ).le
      have := mul_nonneg h1 h2
      linarith
  by_cases hB : BranchB q γ L
  · rcases le_total u (u0 q γ L) with h | h
    · exact hmono ⟨hu.1, h⟩ ⟨hu0.le, le_rfl⟩ h
    · obtain ⟨huI, hχ0, -⟩ := u0_spec_of_branchB hB
      have hneg := (chi_sign_structure_of_one_lt hq0 hq1 hγ1 hL0 hL1
        (Ioo_subset_Ioc_self huI) hχ0).2.1
      have hanti : AntitoneOn (gfun q γ L (sstar q γ L)) (Icc (u0 q γ L) (sstar q γ L)) := by
        apply antitoneOn_of_deriv_nonpos (convex_Icc _ _)
          (hcont.mono (Icc_subset_Icc hu0.le hsL.le))
        · intro x hx
          rw [interior_Icc] at hx
          exact (hasDerivAt_gfun hq0 hq1 hL0 hL1 (sstar q γ L)
            ⟨by linarith [hx.1], by linarith [hx.2]⟩).differentiableAt.differentiableWithinAt
        · intro x hx
          rw [interior_Icc] at hx
          have hxL : x ∈ Ioc 0 L := ⟨by linarith [hx.1], by linarith [hx.2]⟩
          rw [(hasDerivAt_gfun hq0 hq1 hL0 hL1 (sstar q γ L) hxL).deriv]
          have hκ := kappa_pos hq0 hq1 hL0 (good_of_mem_Ioc hq0 hq1 hL0 hL1 hxL)
          have hχ := hneg x ⟨hx.1, by linarith [hx.2]⟩
          have h1 : 0 ≤ sstar q γ L - x := by linarith [hx.2]
          have h2 : 0 ≤ kappa q L x * (-chi q γ L x) := (mul_pos hκ (neg_pos.2 hχ)).le
          have := mul_nonneg h1 h2
          linarith
      exact hanti ⟨le_rfl, hu0s⟩ ⟨h, hu.2⟩ h
  · have hse : sstar q γ L = u0 q γ L := sstar_eq_u0_of_branchA hB
    have hu' : u ≤ u0 q γ L := hse ▸ hu.2
    exact hmono ⟨hu.1, hu'⟩ ⟨hu0.le, le_rfl⟩ hu'

/-- **(G), second half**: `g(u₀) ≤ (‖z̄(u₀) − x₁‖ + (s* − u₀))²`. -/
theorem gfun_u0_le (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) :
    gfun q γ L (sstar q γ L) (u0 q γ L) ≤
      (‖zbar q L (u0 q γ L) - x1 γ‖ + (sstar q γ L - u0 q γ L)) ^ 2 := by
  obtain ⟨hu0, hu0s, hssc⟩ := u0_mem (γ := γ) hq0 hq1 hγ1 hL0 hL1
  have hn := norm_zbar_sub_x1_sq q γ L (u0 q γ L)
  have hle := xi_u0_le_norm q γ L
  unfold gfun
  nlinarith [mul_nonneg (sub_nonneg.2 hu0s) (sub_nonneg.2 hle)]

/-- **(M)**: `ξ(u) + (s* − u) ≤ ‖z̄(u₀) − x₁‖ + (s* − u₀)` for `u ∈ [0, s*]`. -/
theorem xi_add_le (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) {u : ℝ} (hu : u ∈ Icc 0 (sstar q γ L)) :
    xi q γ L u + (sstar q γ L - u) ≤
      ‖zbar q L (u0 q γ L) - x1 γ‖ + (sstar q γ L - u0 q γ L) := by
  obtain ⟨hu0, hu0s, hssc⟩ := u0_mem (γ := γ) hq0 hq1 hγ1 hL0 hL1
  have h1 := gfun_le_u0 hq0 hq1 hγ1 hL0 hL1 hu
  have h2 := gfun_u0_le (γ := γ) hq0 hq1 hγ1 hL0 hL1
  have hR : 0 ≤ ‖zbar q L (u0 q γ L) - x1 γ‖ + (sstar q γ L - u0 q γ L) :=
    add_nonneg (norm_nonneg _) (sub_nonneg.2 hu0s)
  have h3 : (xi q γ L u + (sstar q γ L - u)) ^ 2 ≤
      (‖zbar q L (u0 q γ L) - x1 γ‖ + (sstar q γ L - u0 q γ L)) ^ 2 := by
    have : (xi q γ L u + (sstar q γ L - u)) ^ 2 ≤ gfun q γ L (sstar q γ L) u := by
      unfold gfun; nlinarith [sq_nonneg (chi q γ L u)]
    linarith
  exact (abs_le_of_sq_le_sq' h3 hR).2

/-! ## The direction analysis (pure real arithmetic) -/

/-- Case (c): the direction `(a, p1)` lies in the cone spanned by `T(s) = (S, C)` and `e₁`. -/
theorem caseC {a p1 A0 A1 S C Rt : ℝ} (hC : 0 < C) (hp1 : 0 ≤ p1)
    (hc : 0 ≤ a * C - p1 * S) (hT : a * S + p1 * C ≤ A0 * S + A1 * C) (hE : a ≤ A0)
    (hA : A0 ^ 2 + A1 ^ 2 ≤ Rt ^ 2) : a ^ 2 + p1 ^ 2 ≤ Rt ^ 2 := by
  have e1 := mul_nonneg hp1 (sub_nonneg.2 hT)
  have e2 := mul_nonneg hc (sub_nonneg.2 hE)
  have h1 : C * (a ^ 2 + p1 ^ 2) ≤ C * (a * A0 + p1 * A1) := by
    have e : C * (a * A0 + p1 * A1) - C * (a ^ 2 + p1 ^ 2)
        = p1 * (A0 * S + A1 * C - (a * S + p1 * C)) + (a * C - p1 * S) * (A0 - a) := by ring
    linarith
  have h2 : a ^ 2 + p1 ^ 2 ≤ a * A0 + p1 * A1 := le_of_mul_le_mul_left h1 hC
  have e3 : A0 ^ 2 + A1 ^ 2 - (a ^ 2 + p1 ^ 2)
      = (a - A0) ^ 2 + (p1 - A1) ^ 2 + 2 * (a * A0 + p1 * A1 - (a ^ 2 + p1 ^ 2)) := by ring
  linarith [sq_nonneg (a - A0), sq_nonneg (p1 - A1)]

/-- Sub-case (a): the direction is "below" `T(0)`; uses `‖p‖ ≤ s`. -/
theorem subcaseA {a p0 p1 m c0 s γ Rt : ℝ} (ha : a = p0 - (1 - γ)) (ha0 : a < 0)
    (hp1 : 0 ≤ p1) (hm0 : 0 < m) (hc0sq : c0 ^ 2 = 1 - m ^ 2)
    (ha' : a * c0 + p1 * m ≤ 0) (hs : 0 < s) (hC1 : p0 ^ 2 + p1 ^ 2 ≤ s ^ 2) (hγ : 1 < γ)
    (hM0 : s - (γ - 1) * m ≤ Rt) : a ^ 2 + p1 ^ 2 ≤ Rt ^ 2 := by
  obtain ⟨ρ, hρ⟩ : ∃ ρ, ρ = sqrt (a ^ 2 + p1 ^ 2) := ⟨_, rfl⟩
  have hρ0 : 0 ≤ ρ := hρ ▸ sqrt_nonneg _
  have hρsq : ρ ^ 2 = a ^ 2 + p1 ^ 2 := by rw [hρ]; exact sq_sqrt (by positivity)
  have ha2 : 0 < a ^ 2 := by rw [sq]; exact mul_pos_of_neg_of_neg ha0 ha0
  have hρpos : 0 < ρ := by
    rcases hρ0.lt_or_eq with h | h
    · exact h
    · exfalso; rw [← h] at hρsq; linarith [sq_nonneg p1]
  -- `m ρ ≤ −a`
  have h1 : (m * ρ) ^ 2 ≤ (-a) ^ 2 := by
    have h0 : 0 ≤ p1 * m := mul_nonneg hp1 hm0.le
    have hX := mul_nonneg (by linarith : 0 ≤ -(a * c0) - p1 * m)
      (by linarith : 0 ≤ -(a * c0) + p1 * m)
    have e : (-a) ^ 2 - (m * ρ) ^ 2
        = (-(a * c0) - p1 * m) * (-(a * c0) + p1 * m) - a ^ 2 * (c0 ^ 2 - (1 - m ^ 2))
          - m ^ 2 * (ρ ^ 2 - (a ^ 2 + p1 ^ 2)) := by ring
    rw [hc0sq, hρsq] at e
    linarith
  have h2 : m * ρ ≤ -a := (abs_le_of_sq_le_sq' h1 (by linarith)).2
  -- Cauchy–Schwarz: `⟨p, (a, p1)⟩ ≤ s ρ`
  have h3 : p0 * a + p1 * p1 ≤ s * ρ := by
    have hcs : (p0 * a + p1 * p1) ^ 2 ≤ (p0 ^ 2 + p1 ^ 2) * (a ^ 2 + p1 ^ 2) := by
      have e : (p0 ^ 2 + p1 ^ 2) * (a ^ 2 + p1 ^ 2) - (p0 * a + p1 * p1) ^ 2
          = (p0 * p1 - p1 * a) ^ 2 := by ring
      linarith [sq_nonneg (p0 * p1 - p1 * a)]
    have : (p0 * a + p1 * p1) ^ 2 ≤ (s * ρ) ^ 2 := by
      calc (p0 * a + p1 * p1) ^ 2 ≤ (p0 ^ 2 + p1 ^ 2) * (a ^ 2 + p1 ^ 2) := hcs
        _ ≤ s ^ 2 * ρ ^ 2 := by
            rw [hρsq]; exact mul_le_mul_of_nonneg_right hC1 (by positivity)
        _ = (s * ρ) ^ 2 := by ring
    exact (abs_le_of_sq_le_sq' this (by positivity)).2
  have h4 : ρ * ρ ≤ (s - (γ - 1) * m) * ρ := by
    have he : a ^ 2 + p1 ^ 2 = p0 * a + p1 * p1 + (γ - 1) * a := by rw [ha]; ring
    have h5 := mul_le_mul_of_nonneg_left h2 (sub_nonneg.2 hγ.le)
    have e : (s - (γ - 1) * m) * ρ = s * ρ - (γ - 1) * (m * ρ) := by ring
    have e' : ρ * ρ = ρ ^ 2 := by ring
    linarith
  have h5 : ρ ≤ s - (γ - 1) * m := le_of_mul_le_mul_right h4 hρpos
  rw [← hρsq]; exact pow_le_pow_left₀ hρ0 (h5.trans hM0) 2

/-- Sub-case (b): if `(a, p1) ⟂ N(u)` with `a < 0 ≤ p1`, `sin Θ(u) < 0 < cos Θ(u)`, then
`(a, p1)` is a non-negative multiple of `T(u)`. -/
theorem subcaseB {a p1 θ Rt : ℝ} (ha0 : a < 0) (hp1 : 0 ≤ p1) (hS : sin θ < 0)
    (hC : 0 < cos θ) (hφ : a * cos θ - p1 * sin θ = 0)
    (hM : a * sin θ + p1 * cos θ ≤ Rt) : a ^ 2 + p1 ^ 2 ≤ Rt ^ 2 := by
  have ht0 : 0 ≤ a * sin θ + p1 * cos θ :=
    add_nonneg (mul_pos_of_neg_of_neg ha0 hS).le (mul_nonneg hp1 hC.le)
  have ht2 : (a * sin θ + p1 * cos θ) ^ 2 = a ^ 2 + p1 ^ 2 := by
    linear_combination (a ^ 2 + p1 ^ 2) * sin_sq_add_cos_sq θ
      - (a * cos θ - p1 * sin θ) * hφ
  rw [← ht2]; exact pow_le_pow_left₀ ht0 hM 2

/-- Support-function case analysis.  `(p0, p1)` is the point `w(s*)`, `a = p0 − (1 − γ)`,
`Θ` the tangent angle, `m = q̃ L`, `(A0, A1) = z̄(s*) − x₁`. -/
theorem core {s Rt γ m p0 p1 A0 A1 : ℝ} {Θ : ℝ → ℝ} (hs : 0 < s) (hγ : 1 < γ)
    (hm0 : 0 < m) (hm1 : m ≤ 1) (hp1 : 0 ≤ p1) (hC1 : p0 ^ 2 + p1 ^ 2 ≤ s ^ 2)
    (hΘc : ContinuousOn Θ (Icc 0 s)) (hΘ0 : Θ 0 = -arcsin m)
    (hsign : ∀ u ∈ Ioc 0 s, sin (Θ u) < 0 ∧ 0 < cos (Θ u))
    (hM : ∀ u ∈ Icc 0 s, (p0 - (1 - γ)) * sin (Θ u) + p1 * cos (Θ u) ≤ Rt)
    (hM0 : s - (γ - 1) * m ≤ Rt)
    (hA : A0 ^ 2 + A1 ^ 2 ≤ Rt ^ 2)
    (hT : (p0 - (1 - γ)) * sin (Θ s) + p1 * cos (Θ s) ≤ A0 * sin (Θ s) + A1 * cos (Θ s))
    (hE : p0 - (1 - γ) ≤ A0) :
    (p0 - (1 - γ)) ^ 2 + p1 ^ 2 ≤ Rt ^ 2 := by
  obtain ⟨hS, hC⟩ := hsign s ⟨hs, le_rfl⟩
  obtain ⟨a, ha⟩ : ∃ a, a = p0 - (1 - γ) := ⟨_, rfl⟩
  rw [← ha] at hM hT hE ⊢
  by_cases hc : 0 ≤ a * cos (Θ s) - p1 * sin (Θ s)
  · exact caseC hC hp1 hc hT hE hA
  · have hc := not_le.1 hc
    have ha0 : a < 0 := by
      by_contra h
      have h := not_lt.1 h
      linarith [mul_nonneg h hC.le, mul_nonneg hp1 (neg_nonneg.2 hS.le)]
    have hsin0 : sin (Θ 0) = -m := by rw [hΘ0, sin_neg, sin_arcsin (by linarith) hm1]
    have hcos0 : cos (Θ 0) = sqrt (1 - m ^ 2) := by rw [hΘ0, cos_neg, cos_arcsin]
    have hc0sq : sqrt (1 - m ^ 2) ^ 2 = 1 - m ^ 2 :=
      sq_sqrt (sub_nonneg.2 (pow_le_one₀ hm0.le hm1))
    by_cases ha' : a * sqrt (1 - m ^ 2) + p1 * m ≤ 0
    · exact subcaseA ha ha0 hp1 hm0 hc0sq ha' hs hC1 hγ hM0
    · -- Sub-case (b): the direction is `T(u*)` for some `u* ∈ (0, s)` (IVT).
      have ha' := not_le.1 ha'
      have hφc : ContinuousOn (fun u => a * cos (Θ u) - p1 * sin (Θ u)) (Icc 0 s) :=
        (continuousOn_const.mul (continuous_cos.comp_continuousOn hΘc)).sub
          (continuousOn_const.mul (continuous_sin.comp_continuousOn hΘc))
      have h0 : (0 : ℝ) ∈ Ioo ((fun u => a * cos (Θ u) - p1 * sin (Θ u)) s)
          ((fun u => a * cos (Θ u) - p1 * sin (Θ u)) 0) := by
        refine ⟨hc, ?_⟩
        show 0 < a * cos (Θ 0) - p1 * sin (Θ 0)
        rw [hsin0, hcos0]; linarith
      obtain ⟨u, hu, hφ⟩ := intermediate_value_Ioo' hs.le hφc h0
      obtain ⟨hSu, hCu⟩ := hsign u ⟨hu.1, hu.2.le⟩
      exact subcaseB ha0 hp1 hSu hCu hφ (hM u ⟨hu.1.le, hu.2.le⟩)

/-! ## Coordinates -/

theorem x1_apply_zero (γ : ℝ) : x1 γ 0 = 1 - γ := by simp [x1]

theorem x1_apply_one (γ : ℝ) : x1 γ 1 = 0 := by simp [x1]

theorem zbar_apply_zero (q L u : ℝ) : zbar q L u 0 = zbar1 q L u := by simp [zbar]

theorem zbar_apply_one (q L u : ℝ) : zbar q L u 1 = zbar2 q L u := by simp [zbar]

theorem Tvec_apply_zero (q L u : ℝ) : Tvec q L u 0 = sin (Theta q L u) := by simp [Tvec]

theorem Tvec_apply_one (q L u : ℝ) : Tvec q L u 1 = cos (Theta q L u) := by simp [Tvec]

end L3

open L3 in
/-- **Lemma L3(3)** (`L3Statement`): the involute reachability upper bound, with witness
`s = s*`.  Only `0 < q < 1 < γ` is needed. -/
theorem L3Statement_holds {q γ : ℝ} (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) :
    L3Statement q γ := by
  intro L hL0 hL1 w hw0 hLip hw2 hobs
  have hsc := scut_mem hq0 hq1 hL0 hL1
  obtain ⟨hu0, hu0s, hssc⟩ := u0_mem (γ := γ) hq0 hq1 hγ1 hL0 hL1
  have hs0 : 0 < sstar q γ L := lt_of_lt_of_le hu0 hu0s
  have hsL : sstar q γ L < L := hssc.trans hsc.2
  have hsI : sstar q γ L ∈ Icc 0 L := ⟨hs0.le, hsL.le⟩
  have hsS : sstar q γ L ∈ Icc 0 (scut q L) := ⟨hs0.le, hssc.le⟩
  refine ⟨sstar q γ L, hsI, ?_⟩
  rw [Eexact_eq hq0 hq1 hγ1 hL0 hL1]
  -- (C1) `‖w(s*)‖ ≤ s*`
  have hC1 : w (sstar q γ L) 0 ^ 2 + w (sstar q γ L) 1 ^ 2 ≤ sstar q γ L ^ 2 := by
    have h := Polar.lip_norm hLip hsI ⟨le_rfl, hL0.le⟩
    rw [hw0, sub_zero, sub_zero, abs_of_pos hs0] at h
    rw [← Polar.norm_sq_E]
    exact pow_le_pow_left₀ (norm_nonneg _) h 2
  -- (M') `⟨w(s*) − x₁, T(u)⟩ ≤ R̃` on `[0, s*]`
  have hM : ∀ u ∈ Icc 0 (sstar q γ L),
      (w (sstar q γ L) 0 - (1 - γ)) * sin (Theta q L u) + w (sstar q γ L) 1 * cos (Theta q L u)
        ≤ ‖zbar q L (u0 q γ L) - x1 γ‖ + (sstar q γ L - u0 q γ L) := by
    intro u hu
    have huI : u ∈ Icc 0 L := ⟨hu.1, hu.2.trans hsL.le⟩
    have hpt := polar_tangent_bound hq0 hq1 hL0 hL1 hw0 hLip hw2 hobs
      (t := u) ⟨hu.1, hu.2.trans hssc.le⟩
    have hl := Polar.lip_norm hLip hsI huI
    rw [abs_of_nonneg (sub_nonneg.2 hu.2)] at hl
    have hin : inner ℝ (w (sstar q γ L) - w u) (Tvec q L u) ≤ sstar q γ L - u := by
      have := real_inner_le_norm (w (sstar q γ L) - w u) (Tvec q L u)
      rw [norm_Tvec, mul_one] at this
      exact this.trans hl
    rw [Polar.inner_E] at hpt hin
    simp only [PiLp.sub_apply, zbar_apply_zero, zbar_apply_one, Tvec_apply_zero,
      Tvec_apply_one] at hpt hin
    have hx := xi_add_le hq0 hq1 hγ1 hL0 hL1 hu
    rw [xi_eq] at hx
    nlinarith
  -- (M) at `u = 0`
  have hM0 : sstar q γ L - (γ - 1) * (qt q * L)
      ≤ ‖zbar q L (u0 q γ L) - x1 γ‖ + (sstar q γ L - u0 q γ L) := by
    have hx := xi_add_le hq0 hq1 hγ1 hL0 hL1 (u := 0) ⟨le_rfl, hs0.le⟩
    rw [xi_zero hq0 hq1 hL0 hL1] at hx
    linarith
  -- `‖z̄(s*) − x₁‖² = g(s*) ≤ R̃²`
  have hA : (zbar1 q L (sstar q γ L) - (1 - γ)) ^ 2 + zbar2 q L (sstar q γ L) ^ 2
      ≤ (‖zbar q L (u0 q γ L) - x1 γ‖ + (sstar q γ L - u0 q γ L)) ^ 2 := by
    have h1 := gfun_le_u0 hq0 hq1 hγ1 hL0 hL1 (u := sstar q γ L) ⟨hs0.le, le_rfl⟩
    have h2 := gfun_u0_le (γ := γ) hq0 hq1 hγ1 hL0 hL1
    have h3 : (zbar1 q L (sstar q γ L) - (1 - γ)) ^ 2 + zbar2 q L (sstar q γ L) ^ 2
        = gfun q γ L (sstar q γ L) (sstar q γ L) := by
      unfold gfun
      rw [xi_eq, chi_eq]
      linear_combination (-((zbar1 q L (sstar q γ L) - (1 - γ)) ^ 2
        + zbar2 q L (sstar q γ L) ^ 2)) * sin_sq_add_cos_sq (Theta q L (sstar q γ L))
    linarith
  -- (CA') at `u = s*`
  have hT : (w (sstar q γ L) 0 - (1 - γ)) * sin (Theta q L (sstar q γ L))
      + w (sstar q γ L) 1 * cos (Theta q L (sstar q γ L))
      ≤ (zbar1 q L (sstar q γ L) - (1 - γ)) * sin (Theta q L (sstar q γ L))
        + zbar2 q L (sstar q γ L) * cos (Theta q L (sstar q γ L)) := by
    have hpt := polar_tangent_bound hq0 hq1 hL0 hL1 hw0 hLip hw2 hobs hsS
    rw [Polar.inner_E] at hpt
    simp only [PiLp.sub_apply, zbar_apply_zero, zbar_apply_one, Tvec_apply_zero,
      Tvec_apply_one] at hpt
    nlinarith
  -- (CE)
  have hE : w (sstar q γ L) 0 - (1 - γ) ≤ zbar1 q L (sstar q γ L) - (1 - γ) := by
    have := polar_first_coord_bound hq0 hq1 hL0 hL1 hw0 hLip hw2 hobs hsS
    linarith
  have hcore := core (Θ := Theta q L) hs0 hγ1 (qtL_pos hq0 hq1 hL0) (qtL_le_one hq0 hq1 hL1)
    (hw2 _ hsI) hC1
    ((continuousOn_Theta hq0 hq1 hL0 hL1).mono (Icc_subset_Icc_right hsL.le))
    (Theta_zero hq0 hq1 hL0 hL1)
    (fun u hu => Tvec_sign_of_lt_scut hq0 hq1 hL0 hL1 ⟨hu.1, lt_of_le_of_lt hu.2 hssc⟩)
    hM hM0 hA hT hE
  have hnorm : ‖w (sstar q γ L) - x1 γ‖ ^ 2
      = (w (sstar q γ L) 0 - (1 - γ)) ^ 2 + w (sstar q γ L) 1 ^ 2 := by
    rw [Polar.norm_sq_E]
    simp only [PiLp.sub_apply, x1_apply_zero, x1_apply_one, sub_zero]
  rw [hnorm]
  linarith

end PLRate

#print axioms PLRate.L3Statement_holds
