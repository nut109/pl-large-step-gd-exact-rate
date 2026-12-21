/-
Geometry of the planar extremiser of Lemma L4 (paper Section "Unified 2D Closed-Form
Extremizer Family", main.tex l.585-660): the compact convex domain `K`, sign facts for the
tangent/normal coordinates, the closing chord, the closed forms of `ψ`, nonnegativity of `ψ`
on `K` (Part (1)) and the interior PL margin `‖∇ψ̃(v) − v/2‖² ≥ 2 q̃ ψ(v)` on `K`
(Part (2)(a)-(b)).
-/
import Mathlib
import PLRate.L4Defs

open Set Real

namespace PLRate

open PLRate.Curve

namespace L4

variable {q L u s τ : ℝ} {v : E2}

/-! ## Coordinates in the plane -/

namespace Geom

theorem inner2 (v w : E2) : inner ℝ v w = v 0 * w 0 + v 1 * w 1 := by
  rw [PiLp.inner_apply, Fin.sum_univ_two]; simp; ring

theorem normsq2 (v : E2) : ‖v‖ ^ 2 = v 0 ^ 2 + v 1 ^ 2 := by
  rw [EuclideanSpace.real_norm_sq_eq, Fin.sum_univ_two]

theorem zbar_c0 (q L s : ℝ) : zbar q L s 0 = zbar1 q L s := by simp [zbar]
theorem zbar_c1 (q L s : ℝ) : zbar q L s 1 = zbar2 q L s := by simp [zbar]
theorem Tvec_c0 (q L s : ℝ) : Tvec q L s 0 = sin (Theta q L s) := by simp [Tvec]
theorem Tvec_c1 (q L s : ℝ) : Tvec q L s 1 = cos (Theta q L s) := by simp [Tvec]
theorem Nvec_c0 (q L s : ℝ) : Nvec q L s 0 = cos (Theta q L s) := by simp [Nvec]
theorem Nvec_c1 (q L s : ℝ) : Nvec q L s 1 = -sin (Theta q L s) := by simp [Nvec]
theorem e1_c0 : e1 0 = 1 := by simp [e1]
theorem e1_c1 : e1 1 = 0 := by simp [e1]
theorem twoE1_c0 : twoE1 0 = 2 := by simp [twoE1]
theorem twoE1_c1 : twoE1 1 = 0 := by simp [twoE1]
theorem nc_c0 (q L u : ℝ) : nc q L u 0 = pend q L u 1 := by simp [nc]
theorem nc_c1 (q L u : ℝ) : nc q L u 1 = -(pend q L u 0) := by simp [nc]

theorem pend_c0 (q L u : ℝ) :
    pend q L u 0 = zbar1 q L u + (L - u) * sin (Theta q L u) := by
  simp [pend, zbar_c0, Tvec_c0]

theorem pend_c1 (q L u : ℝ) :
    pend q L u 1 = zbar2 q L u + (L - u) * cos (Theta q L u) := by
  simp [pend, zbar_c1, Tvec_c1]

theorem tco_eq (q L u : ℝ) (v : E2) : tco q L u v =
    (v 0 - zbar1 q L u) * sin (Theta q L u) + (v 1 - zbar2 q L u) * cos (Theta q L u) := by
  unfold tco; rw [inner2]
  simp only [PiLp.sub_apply, zbar_c0, zbar_c1, Tvec_c0, Tvec_c1]

theorem sco_eq (q L u : ℝ) (v : E2) : sco q L u v =
    (v 0 - zbar1 q L u) * cos (Theta q L u) - (v 1 - zbar2 q L u) * sin (Theta q L u) := by
  unfold sco; rw [inner2]
  simp only [PiLp.sub_apply, zbar_c0, zbar_c1, Nvec_c0, Nvec_c1]; ring

/-- Rewrite everything into the two real coordinates. -/
macro "l4coords" loc:(Lean.Parser.Tactic.location)? : tactic =>
  `(tactic| simp only [inner2, normsq2, tco_eq, sco_eq, zbar_c0, zbar_c1, Tvec_c0, Tvec_c1,
    Nvec_c0, Nvec_c1, e1_c0, e1_c1, twoE1_c0, twoE1_c1, nc_c0, nc_c1, pend_c0, pend_c1,
    PiLp.add_apply, PiLp.sub_apply, PiLp.smul_apply, PiLp.neg_apply, PiLp.zero_apply,
    smul_eq_mul] $[$loc]?)

theorem zbar_zero_vec (q L : ℝ) : zbar q L 0 = 0 := by
  ext i; fin_cases i <;> simp [zbar, zbar1_zero, zbar2_zero]

theorem tco_z0 (q L u : ℝ) : tco q L u (zbar q L u) = 0 := by l4coords; ring

theorem sco_z0 (q L u : ℝ) : sco q L u (zbar q L u) = 0 := by l4coords; ring

theorem tco_seg (q L u τ : ℝ) : tco q L u (zbar q L u + τ • Tvec q L u) = τ := by
  l4coords; linear_combination τ * sin_sq_add_cos_sq (Theta q L u)

theorem sco_seg (q L u τ : ℝ) : sco q L u (zbar q L u + τ • Tvec q L u) = 0 := by
  l4coords; ring

theorem tco_combo (q L u : ℝ) {a b : ℝ} (hab : a + b = 1) (x y : E2) :
    tco q L u (a • x + b • y) = a * tco q L u x + b * tco q L u y := by
  l4coords
  linear_combination (zbar1 q L u * sin (Theta q L u) + zbar2 q L u * cos (Theta q L u)) * hab

theorem sco_combo (q L u : ℝ) {a b : ℝ} (hab : a + b = 1) (x y : E2) :
    sco q L u (a • x + b • y) = a * sco q L u x + b * sco q L u y := by
  l4coords
  linear_combination (zbar1 q L u * cos (Theta q L u) - zbar2 q L u * sin (Theta q L u)) * hab

theorem tco_zbar (q L u s : ℝ) : tco q L u (zbar q L s) =
    sin (Theta q L u) * zbar1 q L s + cos (Theta q L u) * zbar2 q L s
      + (-(zbar1 q L u * sin (Theta q L u)) - zbar2 q L u * cos (Theta q L u)) := by
  l4coords; ring

theorem sco_zbar (q L u s : ℝ) : sco q L u (zbar q L s) =
    cos (Theta q L u) * zbar1 q L s + (-sin (Theta q L u)) * zbar2 q L s
      + (-(zbar1 q L u * cos (Theta q L u)) + zbar2 q L u * sin (Theta q L u)) := by
  l4coords; ring

/-- `σ_max(u) = ⟨2e₁ − z̄(u), N(u)⟩` in coordinates. -/
theorem sigmaMax_coord (q L u : ℝ) : sigmaMax q L u =
    (2 - zbar1 q L u) * cos (Theta q L u) + zbar2 q L u * sin (Theta q L u) := by
  rw [← inner_twoE1_sub_zbar_Nvec]; l4coords; ring

/-! ### Chord identities -/

theorem inner_Tvec_nc_eq (q L u : ℝ) :
    inner ℝ (Tvec q L u) (nc q L u) = sco q L u 0 := by
  l4coords; ring

theorem inner_Nvec_nc_eq (q L u : ℝ) :
    inner ℝ (Nvec q L u) (nc q L u) = -(tco q L u 0) + (L - u) := by
  l4coords; linear_combination (L - u) * sin_sq_add_cos_sq (Theta q L u)

theorem inner_zbar_nc_eq (q L u : ℝ) :
    inner ℝ (zbar q L u) (nc q L u) = -((L - u) * sco q L u 0) := by
  l4coords; ring

theorem inner_pend_nc (q L u : ℝ) : inner ℝ (pend q L u) (nc q L u) = 0 := by
  rw [inner2, nc_c0, nc_c1]; ring

/-- For every `v`: `⟨v, n_c⟩ = ⟨z₀, n_c⟩ + t(v)⟨T₀, n_c⟩ + σ(v)⟨N₀, n_c⟩`. -/
theorem inner_nc_expand (q L u : ℝ) (v : E2) :
    inner ℝ v (nc q L u) = -((L - u) * sco q L u 0) + tco q L u v * sco q L u 0
      + sco q L u v * (-(tco q L u 0) + (L - u)) := by
  l4coords
  linear_combination
    (-(v 0 * zbar2 q L u) + v 1 * zbar1 q L u) * sin_sq_add_cos_sq (Theta q L u)


/-! ### Compactness of convex hulls in finite dimension (Carathéodory) -/

theorem isCompact_convexHull_of_isCompact {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [FiniteDimensional ℝ E] {s : Set E} (hs : IsCompact s) : IsCompact (convexHull ℝ s) := by
  classical
  have key : convexHull ℝ s = ⋃ n : Fin (Module.finrank ℝ E + 2),
      (fun p : (Fin n → E) × (Fin n → ℝ) => ∑ i, p.2 i • p.1 i) ''
        ((Set.univ.pi fun _ => s) ×ˢ
          (Icc (0 : Fin n → ℝ) 1 ∩ {w | ∑ i, w i = 1})) := by
    apply Set.Subset.antisymm
    · intro x hx
      obtain ⟨ι, _, z, w, hz, hind, hw, hsum, hx⟩ := eq_pos_convex_span_of_mem_convexHull hx
      have hcard : Fintype.card ι < Module.finrank ℝ E + 2 := by
        have h1 := hind.card_le_finrank_succ
        have h2 : Module.finrank ℝ (vectorSpan ℝ (Set.range z)) ≤ Module.finrank ℝ E :=
          Submodule.finrank_le _
        omega
      refine Set.mem_iUnion.2 ⟨⟨Fintype.card ι, hcard⟩, ?_⟩
      have hw1 : ∀ i, w i ≤ 1 := fun i =>
        hsum ▸ Finset.single_le_sum (fun j _ => (hw j).le) (Finset.mem_univ i)
      refine ⟨(z ∘ (Fintype.equivFin ι).symm, w ∘ (Fintype.equivFin ι).symm),
        ⟨?_, ⟨?_, ?_⟩, ?_⟩, ?_⟩
      · intro i _; exact hz ⟨_, rfl⟩
      · intro i; exact (hw _).le
      · intro i; exact hw1 _
      · show ∑ i, w ((Fintype.equivFin ι).symm i) = 1
        rw [← hsum]; exact Equiv.sum_comp (Fintype.equivFin ι).symm w
      · rw [← hx]; exact Equiv.sum_comp (Fintype.equivFin ι).symm (fun i => w i • z i)
    · refine Set.iUnion_subset fun n => ?_
      rintro _ ⟨⟨z, w⟩, ⟨hz, hw⟩, rfl⟩
      exact (convex_convexHull ℝ s).sum_mem (fun i _ => hw.1.1 i) hw.2
        (fun i _ => subset_convexHull ℝ s (hz i (Set.mem_univ i)))
  rw [key]
  exact isCompact_iUnion fun n =>
    ((isCompact_univ_pi fun _ => hs).prod (isCompact_Icc.inter_right
      (isClosed_eq (by fun_prop) continuous_const))).image (by fun_prop)

/-! ### The boundary curve -/

theorem gam_eq (q L u s : ℝ) :
    gam q L u s = zbar q L (min s u) + (max s u - u) • Tvec q L u := by
  unfold gam; split_ifs with h
  · simp [min_eq_left h, max_eq_right h]
  · have h := not_le.1 h
    simp [min_eq_right h.le, max_eq_left h.le]

theorem gam_of_le (h : s ≤ u) : gam q L u s = zbar q L s := by
  unfold gam; simp [h]

theorem gam_of_ge (h : u ≤ s) : gam q L u s = zbar q L u + (s - u) • Tvec q L u := by
  rw [gam_eq, min_eq_right h, max_eq_left h]

theorem gam_cases {P : E2 → Prop} (harc : ∀ s ∈ Icc 0 u, P (zbar q L s))
    (hseg : ∀ τ ∈ Icc 0 (L - u), P (zbar q L u + τ • Tvec q L u)) :
    ∀ s ∈ Icc 0 L, P (gam q L u s) := by
  intro s hs
  unfold gam
  split_ifs with h
  · exact harc s ⟨hs.1, h⟩
  · have h := not_le.1 h
    exact hseg (s - u) ⟨by linarith, by linarith [hs.2]⟩

/-- Induction principle: a convex property that holds on the arc and on the tangent segment
holds on `K`. -/
theorem K_ind {P : E2 → Prop} (hconv : Convex ℝ {v | P v})
    (harc : ∀ s ∈ Icc 0 u, P (zbar q L s))
    (hseg : ∀ τ ∈ Icc 0 (L - u), P (zbar q L u + τ • Tvec q L u)) :
    ∀ v ∈ K q L u, P v :=
  fun _ hv => convexHull_min
    (by rintro _ ⟨s, hs, rfl⟩; exact gam_cases harc hseg s hs) hconv hv

end Geom

open Geom

/-! ## Item 1: membership in `K` -/

theorem gam_mem_K (hs : s ∈ Icc 0 L) : gam q L u s ∈ K q L u :=
  subset_convexHull ℝ _ (mem_image_of_mem _ hs)

theorem K_convex : Convex ℝ (K q L u) := convex_convexHull ℝ _


/-! ## Item 7: `ψ̃` is differentiable and convex, with `∇ψ̃(v) − v/2 = avec v` -/

namespace Geom

/-- `x ↦ (max 0 x)²` is `C¹` with derivative `2 max 0 x`. -/
theorem hasDerivAt_sqpos (x : ℝ) :
    HasDerivAt (fun y : ℝ => (max 0 y) ^ 2) (2 * max 0 x) x := by
  rcases lt_trichotomy x 0 with hx | hx | hx
  · have : (fun y : ℝ => (max 0 y) ^ 2) =ᶠ[nhds x] fun _ => 0 := by
      filter_upwards [Iio_mem_nhds hx] with y hy
      simp [max_eq_left (show y < 0 from hy).le]
    rw [max_eq_left hx.le, mul_zero]
    exact (hasDerivAt_const x (0 : ℝ)).congr_of_eventuallyEq this
  · subst hx
    rw [hasDerivAt_iff_isLittleO_nhds_zero]
    simp only [max_self, mul_zero, zero_add, smul_zero, sub_zero, ne_eq, OfNat.ofNat_ne_zero,
      not_false_eq_true, zero_pow]
    refine (Asymptotics.isBigO_of_le _ fun h => ?_).trans_isLittleO
      (Asymptotics.isLittleO_pow_id (𝕜 := ℝ) one_lt_two)
    rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _),
      abs_of_nonneg (sq_nonneg _), ← sq_abs h]
    exact pow_le_pow_left₀ (le_max_left 0 h) (max_le (abs_nonneg h) (le_abs_self h)) 2
  · have : (fun y : ℝ => (max 0 y) ^ 2) =ᶠ[nhds x] fun y => y ^ 2 := by
      filter_upwards [Ioi_mem_nhds hx] with y hy
      simp only [max_eq_right (show 0 < y from hy).le]
    rw [max_eq_right hx.le]
    have h2 : HasDerivAt (fun y : ℝ => y ^ 2) (2 * x) x := by
      simpa using hasDerivAt_pow 2 x
    exact h2.congr_of_eventuallyEq this

theorem convexOn_sqpos : ConvexOn ℝ univ (fun y : ℝ => (max 0 y) ^ 2) := by
  have h : ConvexOn ℝ univ (fun y : ℝ => max 0 y) := by
    refine ⟨convex_univ, fun x _ y _ a b ha hb _ => ?_⟩
    simp only [smul_eq_mul]
    apply max_le
    · have := mul_nonneg ha (le_max_left 0 x)
      have := mul_nonneg hb (le_max_left 0 y)
      linarith
    · have := mul_le_mul_of_nonneg_left (le_max_right 0 x) ha
      have := mul_le_mul_of_nonneg_left (le_max_right 0 y) hb
      linarith
  exact h.pow (fun x _ => le_max_left 0 x) 2

theorem hasGradientAt_psit (q L u : ℝ) (v : E2) :
    HasGradientAt (psit q L u)
      (e1 + ((2 * qt q + 1) / 2 * max 0 (tco q L u v)) • Tvec q L u) v := by
  rw [hasGradientAt_iff_hasFDerivAt]
  have h1 : HasFDerivAt (fun v : E2 => v 0) (innerSL ℝ e1) v := by
    have : (fun v : E2 => v 0) = fun v => innerSL ℝ e1 v := by
      funext v; rw [innerSL_apply_apply, inner2, e1_c0, e1_c1]; ring
    rw [this]; exact (innerSL ℝ e1).hasFDerivAt
  have h2 : HasFDerivAt (tco q L u) (innerSL ℝ (Tvec q L u)) v := by
    have : tco q L u = fun v =>
        innerSL ℝ (Tvec q L u) v - inner ℝ (Tvec q L u) (zbar q L u) := by
      funext v; rw [innerSL_apply_apply, ← inner_sub_right, real_inner_comm]; rfl
    rw [this]; exact (innerSL ℝ (Tvec q L u)).hasFDerivAt.sub_const _
  have h3 := (hasDerivAt_sqpos (tco q L u v)).comp_hasFDerivAt v h2
  have h4 := (h1.const_add (qt q / 2 * L ^ 2)).add (h3.const_mul ((2 * qt q + 1) / 4))
  have h5 : HasFDerivAt (psit q L u) (innerSL ℝ e1 + ((2 * qt q + 1) / 4) •
      ((2 * max 0 (tco q L u v)) • innerSL ℝ (Tvec q L u))) v := h4
  have h6 : (InnerProductSpace.toDual ℝ E2)
      (e1 + ((2 * qt q + 1) / 2 * max 0 (tco q L u v)) • Tvec q L u)
      = innerSL ℝ e1 + ((2 * qt q + 1) / 4) •
        ((2 * max 0 (tco q L u v)) • innerSL ℝ (Tvec q L u)) := by
    refine ContinuousLinearMap.ext fun w => ?_
    simp only [InnerProductSpace.toDual_apply_apply, inner_add_left, real_inner_smul_left,
      _root_.add_apply, _root_.smul_apply, innerSL_apply_apply,
      smul_eq_mul]
    ring
  rw [h6]; exact h5

end Geom

theorem psit_differentiable : Differentiable ℝ (psit q L u) :=
  fun v => (hasGradientAt_iff_hasFDerivAt.1 (hasGradientAt_psit q L u v)).differentiableAt

theorem psit_convexOn (hq0 : 0 < q) (hq1 : q < 1) : ConvexOn ℝ univ (psit q L u) := by
  have hqt := qt_pos hq0 hq1
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  have hc := convexOn_sqpos.2 (mem_univ (tco q L u x)) (mem_univ (tco q L u y)) ha hb hab
  simp only [smul_eq_mul] at hc
  have hc' := mul_le_mul_of_nonneg_left hc (by positivity : (0 : ℝ) ≤ (2 * qt q + 1) / 4)
  have h0 : qt q / 2 * L ^ 2 = a * (qt q / 2 * L ^ 2) + b * (qt q / 2 * L ^ 2) := by
    rw [← add_mul, hab, one_mul]
  unfold psit
  rw [tco_combo q L u hab]
  simp only [PiLp.add_apply, PiLp.smul_apply, smul_eq_mul]
  linarith

theorem gradient_psit_sub (v : E2) :
    gradient (psit q L u) v - (1 / 2 : ℝ) • v = avec q L u v := by
  rw [(hasGradientAt_psit q L u v).gradient]; rfl

/-! ## Item 8: closed forms of `ψ` -/

theorem psi_of_tco_nonpos (h : tco q L u v ≤ 0) :
    psi q L u v = A q L - 1 / 4 * ‖v - twoE1‖ ^ 2 := by
  unfold psi psit A
  rw [max_eq_left h]
  l4coords; ring

namespace Geom

theorem avec_normsq_of_tco_nonpos (h : tco q L u v ≤ 0) :
    ‖avec q L u v‖ ^ 2 = 1 / 4 * ‖v - twoE1‖ ^ 2 := by
  unfold avec
  rw [max_eq_left h]
  l4coords; ring

theorem convex_B {q L : ℝ} (hA : 0 ≤ 4 * A q L) :
    Convex ℝ {w : E2 | ‖w - twoE1‖ ^ 2 ≤ 4 * A q L} := by
  have : {w : E2 | ‖w - twoE1‖ ^ 2 ≤ 4 * A q L}
      = Metric.closedBall twoE1 (sqrt (4 * A q L)) := by
    ext w
    rw [Metric.mem_closedBall, dist_eq_norm, Real.le_sqrt (norm_nonneg _) hA]; rfl
  rw [this]; exact convex_closedBall _ _

/-- For `t(w) ≤ 0`: `w` lies in the ball `‖w − 2e₁‖² ≤ 4A` iff `ψ(w) ≥ 0`. -/
theorem mem_B_iff (ht : tco q L u v ≤ 0) :
    ‖v - twoE1‖ ^ 2 ≤ 4 * A q L ↔ 0 ≤ psi q L u v := by
  rw [psi_of_tco_nonpos ht]; constructor <;> intro h <;> linarith

end Geom

set_option linter.unusedSectionVars false

section HL

variable (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
include hq0 hq1 hL0 hL1

namespace Geom

theorem hasDerivAt_lin {x : ℝ} (hx : x ∈ Ioc 0 L) (a b c : ℝ) :
    HasDerivAt (fun s => a * zbar1 q L s + b * zbar2 q L s + c)
      (a * sin (Theta q L x) + b * cos (Theta q L x)) x := by
  have hτ := good_of_mem_Ioc hq0 hq1 hL0 hL1 hx
  exact (((hasDerivAt_zbar1 hq0 hq1 hL0 hL1 hτ).const_mul a).add
    ((hasDerivAt_zbar2 hq0 hq1 hL0 hL1 hτ).const_mul b)).add_const c

theorem continuousOn_lin (a b c : ℝ) :
    ContinuousOn (fun s => a * zbar1 q L s + b * zbar2 q L s + c) (Icc 0 L) :=
  ((continuousOn_const.mul (continuousOn_zbar1 hq0 hq1 hL0 hL1)).add
    (continuousOn_const.mul (continuousOn_zbar2 hq0 hq1 hL0 hL1))).add continuousOn_const

/-- `(z̄₁(s) − 2)² + z̄₂(s)² = R̄(s)² = 4A − 2q̃(L−s)²`. -/
theorem sphere_coord (hs : s ∈ Icc 0 L) :
    (zbar1 q L s - 2) ^ 2 + zbar2 q L s ^ 2 = 4 * A q L - 2 * qt q * (L - s) ^ 2 := by
  have h1 := norm_zbar_sub hq0 hq1 hL0 hL1 hs
  have h2 := Rbar_sq hq0 hq1 hL0 (good_of_mem hq0 hq1 hL0 hL1 hs)
  rw [← h1, normsq2] at h2
  l4coords at h2
  linear_combination h2

/-- `⟨2e₁ − z̄(s), T(s)⟩ = −2q̃(L−s)` in coordinates. -/
theorem projT_coord (hs : s ∈ Icc 0 L) :
    (2 - zbar1 q L s) * sin (Theta q L s) - zbar2 q L s * cos (Theta q L s)
      = -(2 * qt q * (L - s)) := by
  have h := inner_twoE1_sub_zbar_Tvec hq0 hq1 hL0 hL1 hs
  rw [← h.2, ← h.1]; l4coords; ring

end Geom

section H

variable (hu : u ∈ Ioo 0 (scut q L))
include hu

namespace Geom

theorem u_mem : u ∈ Ioo 0 L := ⟨hu.1, hu.2.trans (scut_mem hq0 hq1 hL0 hL1).2⟩

theorem sinu_neg : sin (Theta q L u) < 0 := (Tvec_sign_of_lt_scut hq0 hq1 hL0 hL1 hu).1

theorem cosu_pos : 0 < cos (Theta q L u) := (Tvec_sign_of_lt_scut hq0 hq1 hL0 hL1 hu).2

theorem strictMonoOn_tco_arc : StrictMonoOn (fun s => tco q L u (zbar q L s)) (Icc 0 u) := by
  have huL := u_mem hq0 hq1 hL0 hL1 hu
  have hΘu := Theta_mem_of_lt_scut hq0 hq1 hL0 hL1 hu
  simp only [tco_zbar]
  apply strictMonoOn_of_deriv_pos (convex_Icc _ _)
    ((continuousOn_lin hq0 hq1 hL0 hL1 _ _ _).mono (Icc_subset_Icc_right huL.2.le))
  intro x hx
  rw [interior_Icc] at hx
  rw [(hasDerivAt_lin hq0 hq1 hL0 hL1 ⟨hx.1, (hx.2.trans huL.2).le⟩ _ _ _).deriv]
  have hΘx := Theta_mem_of_lt_scut hq0 hq1 hL0 hL1 ⟨hx.1, hx.2.trans hu.2⟩
  have : sin (Theta q L u) * sin (Theta q L x) + cos (Theta q L u) * cos (Theta q L x)
      = cos (Theta q L x - Theta q L u) := by rw [cos_sub]; ring
  rw [this]
  exact cos_pos_of_mem_Ioo ⟨by linarith [hΘx.1, hΘu.2], by linarith [hΘx.2, hΘu.1, pi_pos]⟩

theorem strictAntiOn_sco_arc : StrictAntiOn (fun s => sco q L u (zbar q L s)) (Icc 0 u) := by
  have huL := u_mem hq0 hq1 hL0 hL1 hu
  have hΘu := Theta_mem_of_lt_scut hq0 hq1 hL0 hL1 hu
  simp only [sco_zbar]
  apply strictAntiOn_of_deriv_neg (convex_Icc _ _)
    ((continuousOn_lin hq0 hq1 hL0 hL1 _ _ _).mono (Icc_subset_Icc_right huL.2.le))
  intro x hx
  rw [interior_Icc] at hx
  rw [(hasDerivAt_lin hq0 hq1 hL0 hL1 ⟨hx.1, (hx.2.trans huL.2).le⟩ _ _ _).deriv]
  have hΘx := Theta_mem_of_lt_scut hq0 hq1 hL0 hL1 ⟨hx.1, hx.2.trans hu.2⟩
  have hlt : Theta q L x < Theta q L u :=
    strictMonoOn_Theta hq0 hq1 hL0 hL1 ⟨hx.1.le, (hx.2.trans huL.2).le⟩ ⟨huL.1.le, huL.2.le⟩ hx.2
  have : cos (Theta q L u) * sin (Theta q L x) + -sin (Theta q L u) * cos (Theta q L x)
      = sin (Theta q L x - Theta q L u) := by rw [sin_sub]; ring
  rw [this]
  exact sin_neg_of_neg_of_neg_pi_lt (by linarith) (by linarith [hΘx.1, hΘu.2, pi_pos])

end Geom

/-! ## Item 1 (continued) -/

theorem zero_mem_K : (0 : E2) ∈ K q L u := by
  have h := gam_mem_K (q := q) (L := L) (u := u) (s := 0) ⟨le_rfl, hL0.le⟩
  rwa [gam_of_le hu.1.le, zbar_zero_vec] at h

theorem seg_mem_K (hτ : τ ∈ Icc 0 (L - u)) : zbar q L u + τ • Tvec q L u ∈ K q L u := by
  have h := gam_mem_K (q := q) (L := L) (u := u) (s := u + τ)
    ⟨by linarith [hu.1, hτ.1], by linarith [hτ.2]⟩
  rwa [gam_of_ge (by linarith [hτ.1]), add_sub_cancel_left] at h

theorem pend_mem_K : pend q L u ∈ K q L u :=
  seg_mem_K hq0 hq1 hL0 hL1 hu ⟨by linarith [(u_mem hq0 hq1 hL0 hL1 hu).2], le_rfl⟩

theorem continuousOn_gam : ContinuousOn (gam q L u) (Icc 0 L) := by
  have huL := u_mem hq0 hq1 hL0 hL1 hu
  have h1 : ContinuousOn (fun s => zbar q L (min s u)) (Icc 0 L) :=
    (continuousOn_zbar hq0 hq1 hL0 hL1).comp
      (continuous_id.min continuous_const).continuousOn
      (fun s hs => ⟨le_min hs.1 huL.1.le, (min_le_left _ _).trans hs.2⟩)
  have h2 : ContinuousOn (fun s : ℝ => (max s u - u) • Tvec q L u) (Icc 0 L) :=
    (((continuous_id.max continuous_const).sub continuous_const).smul
      continuous_const).continuousOn
  have : gam q L u = fun s => zbar q L (min s u) + (max s u - u) • Tvec q L u :=
    funext (gam_eq q L u)
  rw [this]; exact h1.add h2

/-! ## Item 2: `K` is compact, convex, nonempty -/

theorem K_isCompact : IsCompact (K q L u) :=
  isCompact_convexHull_of_isCompact
    (isCompact_Icc.image_of_continuousOn (continuousOn_gam hq0 hq1 hL0 hL1 hu))

theorem K_nonempty : (K q L u).Nonempty := ⟨0, zero_mem_K hq0 hq1 hL0 hL1 hu⟩

/-! ## Item 3: the tangent coordinate on the arc -/

theorem tco_arc_nonpos : ∀ s ∈ Icc 0 u, tco q L u (zbar q L s) ≤ 0 := by
  intro s hs
  have h := (strictMonoOn_tco_arc hq0 hq1 hL0 hL1 hu).monotoneOn hs ⟨hu.1.le, le_rfl⟩ hs.2
  simpa [tco_z0] using h

theorem tco_zero_neg : tco q L u 0 < 0 := by
  have h := strictMonoOn_tco_arc hq0 hq1 hL0 hL1 hu ⟨le_rfl, hu.1.le⟩ ⟨hu.1.le, le_rfl⟩ hu.1
  simpa [tco_z0, zbar_zero_vec] using h

/-! ## Item 4: the normal coordinate -/

theorem sco_zero_pos : 0 < sco q L u 0 := by
  have h := strictAntiOn_sco_arc hq0 hq1 hL0 hL1 hu ⟨le_rfl, hu.1.le⟩ ⟨hu.1.le, le_rfl⟩ hu.1
  simpa [sco_z0, zbar_zero_vec] using h

namespace Geom

theorem sco_arc : ∀ s ∈ Icc 0 u,
    0 ≤ sco q L u (zbar q L s) ∧ sco q L u (zbar q L s) ≤ sco q L u 0 := by
  intro s hs
  have hanti := (strictAntiOn_sco_arc hq0 hq1 hL0 hL1 hu).antitoneOn
  have h1 := hanti hs ⟨hu.1.le, le_rfl⟩ hs.2
  have h2 := hanti ⟨le_rfl, hu.1.le⟩ hs hs.1
  simp only [sco_z0, zbar_zero_vec] at h1 h2
  exact ⟨h1, h2⟩

end Geom

theorem sco_nonneg : ∀ v ∈ K q L u, 0 ≤ sco q L u v := by
  apply K_ind (P := fun v => 0 ≤ sco q L u v)
  · intro x hx y hy a b ha hb hab
    simp only [mem_ofPred_eq] at hx hy ⊢
    rw [sco_combo q L u hab]; positivity
  · exact fun s hs => (sco_arc hq0 hq1 hL0 hL1 hu s hs).1
  · intro τ _; rw [sco_seg]

theorem sco_le : ∀ v ∈ K q L u, sco q L u v ≤ sco q L u 0 := by
  apply K_ind (P := fun v => sco q L u v ≤ sco q L u 0)
  · intro x hx y hy a b ha hb hab
    simp only [mem_ofPred_eq] at hx hy ⊢
    rw [sco_combo q L u hab]
    have h0 : sco q L u 0 = a * sco q L u 0 + b * sco q L u 0 := by
      rw [← add_mul, hab, one_mul]
    linarith [mul_le_mul_of_nonneg_left hx ha, mul_le_mul_of_nonneg_left hy hb]
  · exact fun s hs => (sco_arc hq0 hq1 hL0 hL1 hu s hs).2
  · intro τ _; rw [sco_seg]; exact (sco_zero_pos hq0 hq1 hL0 hL1 hu).le

theorem sco_zero_lt_sigmaMax : sco q L u 0 < sigmaMax q L u := by
  have hC := cosu_pos hq0 hq1 hL0 hL1 hu
  rw [sigmaMax_coord]; l4coords; nlinarith

/-! ## Item 5: `K ⊆ {v₁ ≤ 0}` and the signs of `p_end` -/

namespace Geom

theorem zbar1_arc_nonpos : ∀ s ∈ Icc 0 u, zbar1 q L s ≤ 0 := by
  intro s hs
  have h := (strictAntiOn_zbar1 hq0 hq1 hL0 hL1).antitoneOn
    ⟨le_rfl, (hs.1.trans hs.2).trans hu.2.le⟩ ⟨hs.1, hs.2.trans hu.2.le⟩ hs.1
  rwa [zbar1_zero] at h

theorem zbar1_u_neg : zbar1 q L u < 0 := by
  have h := strictAntiOn_zbar1 hq0 hq1 hL0 hL1
    ⟨le_rfl, hu.1.le.trans hu.2.le⟩ ⟨hu.1.le, hu.2.le⟩ hu.1
  rwa [zbar1_zero] at h

theorem zbar2_u_pos : 0 < zbar2 q L u := zbar2_pos hq0 hq1 hL0 hL1 ⟨hu.1, hu.2.le⟩

end Geom

theorem first_coord_nonpos : ∀ v ∈ K q L u, v 0 ≤ 0 := by
  have hS := sinu_neg hq0 hq1 hL0 hL1 hu
  have hz := zbar1_u_neg hq0 hq1 hL0 hL1 hu
  apply K_ind (P := fun v : E2 => v 0 ≤ 0)
  · intro x hx y hy a b ha hb hab
    simp only [mem_ofPred_eq] at hx hy ⊢
    l4coords
    nlinarith [mul_le_mul_of_nonneg_left hx ha, mul_le_mul_of_nonneg_left hy hb]
  · intro s hs; rw [zbar_c0]; exact zbar1_arc_nonpos hq0 hq1 hL0 hL1 hu s hs
  · intro τ hτ; l4coords; nlinarith [hτ.1]

theorem pend_fst_neg : pend q L u 0 < 0 := by
  have hS := sinu_neg hq0 hq1 hL0 hL1 hu
  have hz := zbar1_u_neg hq0 hq1 hL0 hL1 hu
  have huL := (u_mem hq0 hq1 hL0 hL1 hu).2
  rw [pend_c0]; nlinarith

theorem pend_snd_pos : 0 < pend q L u 1 := by
  have hC := cosu_pos hq0 hq1 hL0 hL1 hu
  have hz := zbar2_u_pos hq0 hq1 hL0 hL1 hu
  have huL := (u_mem hq0 hq1 hL0 hL1 hu).2
  rw [pend_c1]; nlinarith

/-! ## Item 6: the closing chord -/


theorem inner_Tvec_nc_pos : 0 < inner ℝ (Tvec q L u) (nc q L u) := by
  rw [inner_Tvec_nc_eq]; exact sco_zero_pos hq0 hq1 hL0 hL1 hu

theorem inner_Nvec_nc_pos : 0 < inner ℝ (Nvec q L u) (nc q L u) := by
  rw [inner_Nvec_nc_eq]
  linarith [tco_zero_neg hq0 hq1 hL0 hL1 hu, (u_mem hq0 hq1 hL0 hL1 hu).2]

theorem inner_zbar_nc_neg : inner ℝ (zbar q L u) (nc q L u) < 0 := by
  rw [inner_zbar_nc_eq]
  have h1 := sco_zero_pos hq0 hq1 hL0 hL1 hu
  have h2 := (u_mem hq0 hq1 hL0 hL1 hu).2
  nlinarith

namespace Geom

/-- `h(s) = ⟨z̄(s), n_c⟩` is convex on `[0, u]`. -/
theorem convexOn_chord : ConvexOn ℝ (Icc 0 u)
    (fun s => pend q L u 1 * zbar1 q L s + (-(pend q L u 0)) * zbar2 q L s + 0) := by
  have huL := u_mem hq0 hq1 hL0 hL1 hu
  have hp0 := pend_fst_neg hq0 hq1 hL0 hL1 hu
  have hp1 := pend_snd_pos hq0 hq1 hL0 hL1 hu
  have hd : ∀ x ∈ Ioo 0 u, HasDerivAt
      (fun s => pend q L u 1 * zbar1 q L s + (-(pend q L u 0)) * zbar2 q L s + 0)
      (pend q L u 1 * sin (Theta q L x) + (-(pend q L u 0)) * cos (Theta q L x)) x :=
    fun x hx => hasDerivAt_lin hq0 hq1 hL0 hL1 ⟨hx.1, (hx.2.trans huL.2).le⟩ _ _ _
  apply MonotoneOn.convexOn_of_deriv (convex_Icc _ _)
    ((continuousOn_lin hq0 hq1 hL0 hL1 _ _ _).mono (Icc_subset_Icc_right huL.2.le))
  · rw [interior_Icc]
    exact fun x hx => (hd x hx).differentiableAt.differentiableWithinAt
  · rw [interior_Icc]
    intro x hx y hy hxy
    rw [(hd x hx).deriv, (hd y hy).deriv]
    have hΘx := Theta_mem_of_lt_scut hq0 hq1 hL0 hL1 ⟨hx.1, hx.2.trans hu.2⟩
    have hΘy := Theta_mem_of_lt_scut hq0 hq1 hL0 hL1 ⟨hy.1, hy.2.trans hu.2⟩
    have hle : Theta q L x ≤ Theta q L y :=
      (strictMonoOn_Theta hq0 hq1 hL0 hL1).monotoneOn ⟨hx.1.le, (hx.2.trans huL.2).le⟩
        ⟨hy.1.le, (hy.2.trans huL.2).le⟩ hxy
    have hsin : sin (Theta q L x) ≤ sin (Theta q L y) :=
      sin_le_sin_of_le_of_le_pi_div_two hΘx.1.le (by linarith [hΘy.2, pi_pos]) hle
    have hcos : cos (Theta q L x) ≤ cos (Theta q L y) := by
      have := cos_le_cos_of_nonneg_of_le_pi (x := -Theta q L y) (y := -Theta q L x)
        (by linarith [hΘy.2]) (by linarith [hΘx.1, pi_pos]) (by linarith)
      simpa [cos_neg] using this
    nlinarith [mul_le_mul_of_nonneg_left hsin hp1.le,
      mul_le_mul_of_nonneg_left hcos (neg_nonneg.2 hp0.le)]

end Geom

theorem inner_nc_nonpos : ∀ v ∈ K q L u, inner ℝ v (nc q L u) ≤ 0 := by
  have hσ0 := sco_zero_pos hq0 hq1 hL0 hL1 hu
  have huL := u_mem hq0 hq1 hL0 hL1 hu
  apply K_ind (P := fun v : E2 => inner ℝ v (nc q L u) ≤ 0)
  · intro x hx y hy a b ha hb hab
    simp only [mem_ofPred_eq] at hx hy ⊢
    rw [inner_add_left, real_inner_smul_left, real_inner_smul_left]
    nlinarith [mul_le_mul_of_nonneg_left hx ha, mul_le_mul_of_nonneg_left hy hb]
  · intro s hs
    have hconv := convexOn_chord hq0 hq1 hL0 hL1 hu
    have hmax := hconv.le_max_of_mem_Icc (x := 0) (y := u) ⟨le_rfl, hu.1.le⟩ ⟨hu.1.le, le_rfl⟩ hs
    have hu' := inner_zbar_nc_neg hq0 hq1 hL0 hL1 hu
    rw [inner2, nc_c0, nc_c1, zbar_c0, zbar_c1] at hu' ⊢
    simp only [zbar1_zero, zbar2_zero] at hmax
    rcases le_max_iff.1 hmax with h | h
    · linarith
    · linarith
  · intro τ hτ
    rw [inner_nc_expand, tco_seg, sco_seg]
    nlinarith [hτ.2]

/-! ## Item 8 (continued): closed forms of `ψ` on `{t ≥ 0}`, the segment and the arc -/

theorem psi_of_tco_nonneg (h : 0 ≤ tco q L u v) :
    psi q L u v = qt q / 2 * (L - u - tco q L u v) ^ 2
      + 1 / 4 * sco q L u v * (2 * sigmaMax q L u - sco q L u v) := by
  have huL := u_mem hq0 hq1 hL0 hL1 hu
  have hR := sphere_coord hq0 hq1 hL0 hL1 (s := u) ⟨huL.1.le, huL.2.le⟩
  have hT := projT_coord hq0 hq1 hL0 hL1 (s := u) ⟨huL.1.le, huL.2.le⟩
  have hSC := sin_sq_add_cos_sq (Theta q L u)
  unfold psi psit
  rw [max_eq_right h, sigmaMax_coord]
  unfold A at hR
  l4coords
  linear_combination (-1 / 4) * hR
    + (((v 0 - zbar1 q L u) * sin (Theta q L u) + (v 1 - zbar2 q L u) * cos (Theta q L u)) / 2)
        * hT
    + (1 / 4 * ((v 0 - zbar1 q L u) ^ 2 + (v 1 - zbar2 q L u) ^ 2)
        + 1 / 2 * ((v 0 - zbar1 q L u) * (zbar1 q L u - 2) + (v 1 - zbar2 q L u) * zbar2 q L u))
        * hSC

theorem psi_seg (hτ : 0 ≤ τ) :
    psi q L u (zbar q L u + τ • Tvec q L u) = qt q / 2 * (L - u - τ) ^ 2 := by
  rw [psi_of_tco_nonneg hq0 hq1 hL0 hL1 hu (by rw [tco_seg]; exact hτ), tco_seg, sco_seg]
  ring

theorem psi_pend : psi q L u (pend q L u) = 0 := by
  unfold pend
  rw [psi_seg hq0 hq1 hL0 hL1 hu (by linarith [(u_mem hq0 hq1 hL0 hL1 hu).2])]
  ring

theorem psi_zero : psi q L u 0 = qt q / 2 * L ^ 2 := by
  rw [psi_of_tco_nonpos (tco_zero_neg hq0 hq1 hL0 hL1 hu).le]
  unfold A; l4coords; ring

theorem psi_arc (hs : s ∈ Icc 0 u) : psi q L u (zbar q L s) = qt q / 2 * (L - s) ^ 2 := by
  have huL := u_mem hq0 hq1 hL0 hL1 hu
  have hR := sphere_coord hq0 hq1 hL0 hL1 (s := s) ⟨hs.1, hs.2.trans huL.2.le⟩
  rw [psi_of_tco_nonpos (tco_arc_nonpos hq0 hq1 hL0 hL1 hu s hs)]
  l4coords
  linear_combination (-1 / 4) * hR

/-! ## Item 9: `ψ ≥ 0` on `K` -/

namespace Geom

theorem psi_nonneg_of_tco_nonneg (hv : v ∈ K q L u) (ht : 0 ≤ tco q L u v) :
    0 ≤ psi q L u v := by
  have hqt := qt_pos hq0 hq1
  have h1 := sco_nonneg hq0 hq1 hL0 hL1 hu v hv
  have h2 := sco_le hq0 hq1 hL0 hL1 hu v hv
  have h3 := sco_zero_lt_sigmaMax hq0 hq1 hL0 hL1 hu
  rw [psi_of_tco_nonneg hq0 hq1 hL0 hL1 hu ht]
  have h4 : 0 ≤ qt q / 2 * (L - u - tco q L u v) ^ 2 := by positivity
  have h5 := mul_nonneg h1 (by linarith : 0 ≤ 2 * sigmaMax q L u - sco q L u v)
  linarith

end Geom

theorem psi_nonneg : ∀ v ∈ K q L u, 0 ≤ psi q L u v := by
  intro v hv
  rcases le_or_gt 0 (tco q L u v) with ht | ht
  · exact psi_nonneg_of_tco_nonneg hq0 hq1 hL0 hL1 hu hv ht
  have huL := u_mem hq0 hq1 hL0 hL1 hu
  have hA : 0 ≤ 4 * A q L := by linarith [one_lt_A hq0 hq1 hL0]
  have hBconv := convex_B hA
  rw [← mem_B_iff ht.le]
  -- the arc lies in the ball, in `{t ≤ 0}` and in `K`
  have harcB : zbar q L '' Icc 0 u ⊆ {w : E2 | ‖w - twoE1‖ ^ 2 ≤ 4 * A q L} := by
    rintro _ ⟨s, hs, rfl⟩
    have hqt := qt_pos hq0 hq1
    rw [mem_ofPred_eq, mem_B_iff (tco_arc_nonpos hq0 hq1 hL0 hL1 hu s hs),
      psi_arc hq0 hq1 hL0 hL1 hu hs]
    positivity
  have harcT : zbar q L '' Icc 0 u ⊆ {w : E2 | tco q L u w ≤ 0} := by
    rintro _ ⟨s, hs, rfl⟩
    exact tco_arc_nonpos hq0 hq1 hL0 hL1 hu s hs
  have harcK : zbar q L '' Icc 0 u ⊆ K q L u := by
    rintro _ ⟨s, hs, rfl⟩
    have := gam_mem_K (q := q) (L := L) (u := u) (s := s) ⟨hs.1, hs.2.trans huL.2.le⟩
    rwa [gam_of_le hs.2] at this
  have hTconv : Convex ℝ {w : E2 | tco q L u w ≤ 0} := by
    intro x hx y hy a b ha hb hab
    simp only [mem_ofPred_eq] at hx hy ⊢
    rw [tco_combo q L u hab]
    nlinarith [mul_le_mul_of_nonneg_left hx ha, mul_le_mul_of_nonneg_left hy hb]
  -- the segment lies in `{t ≥ 0}` and in `K`
  have hsegT : (fun τ : ℝ => zbar q L u + τ • Tvec q L u) '' Icc 0 (L - u)
      ⊆ {w : E2 | 0 ≤ tco q L u w} := by
    rintro _ ⟨τ, hτ, rfl⟩
    rw [mem_ofPred_eq, tco_seg]; exact hτ.1
  have hsegK : (fun τ : ℝ => zbar q L u + τ • Tvec q L u) '' Icc 0 (L - u) ⊆ K q L u := by
    rintro _ ⟨τ, hτ, rfl⟩
    exact seg_mem_K hq0 hq1 hL0 hL1 hu hτ
  have hTconv' : Convex ℝ {w : E2 | 0 ≤ tco q L u w} := by
    intro x hx y hy a b ha hb hab
    simp only [mem_ofPred_eq] at hx hy ⊢
    rw [tco_combo q L u hab]; positivity
  -- decompose `v` along a segment `[a, b]`
  have hsub : K q L u ⊆ convexJoin ℝ (convexHull ℝ (zbar q L '' Icc 0 u))
      (convexHull ℝ ((fun τ : ℝ => zbar q L u + τ • Tvec q L u) '' Icc 0 (L - u))) := by
    rw [← convexHull_union ((nonempty_Icc.2 hu.1.le).image _)
      ((nonempty_Icc.2 (by linarith [huL.2])).image _)]
    apply convexHull_mono
    rintro _ ⟨s, hs, rfl⟩
    exact gam_cases (P := fun w => w ∈ zbar q L '' Icc 0 u
        ∪ (fun τ : ℝ => zbar q L u + τ • Tvec q L u) '' Icc 0 (L - u))
      (fun s hs => Or.inl (mem_image_of_mem _ hs))
      (fun τ hτ => Or.inr (mem_image_of_mem _ hτ)) s hs
  obtain ⟨a, ha, b, hb, hvab⟩ := mem_convexJoin.1 (hsub hv)
  have haB : ‖a - twoE1‖ ^ 2 ≤ 4 * A q L := convexHull_min harcB hBconv ha
  have haT : tco q L u a ≤ 0 := convexHull_min harcT hTconv ha
  have haK : a ∈ K q L u := convexHull_min harcK K_convex ha
  have hbT : 0 ≤ tco q L u b := convexHull_min hsegT hTconv' hb
  have hbK : b ∈ K q L u := convexHull_min hsegK K_convex hb
  obtain ⟨α, β, hα, hβ, hαβ, rfl⟩ := hvab
  rcases eq_or_lt_of_le hbT with hb0 | hbpos
  · -- `t(b) = 0`: `b` is in the ball as well
    have hbB : ‖b - twoE1‖ ^ 2 ≤ 4 * A q L :=
      (mem_B_iff hb0.symm.le).2 (psi_nonneg_of_tco_nonneg hq0 hq1 hL0 hL1 hu hbK hbT)
    exact hBconv haB hbB hα hβ hαβ
  · -- `t(a) ≤ 0 < t(b)`: let `w ∈ [a, b]` with `t(w) = 0`
    have hD : 0 < tco q L u b - tco q L u a := by linarith
    set μ := -(tco q L u a) / (tco q L u b - tco q L u a) with hμdef
    have hμD : μ * (tco q L u b - tco q L u a) = -(tco q L u a) := div_mul_cancel₀ _ hD.ne'
    have hμ0 : 0 ≤ μ := div_nonneg (by linarith) hD.le
    have hμ1 : μ ≤ 1 := by rw [hμdef, div_le_one hD]; linarith
    have hwK : (1 - μ) • a + μ • b ∈ K q L u :=
      K_convex haK hbK (by linarith) hμ0 (by ring)
    have hwT : tco q L u ((1 - μ) • a + μ • b) = 0 := by
      rw [tco_combo q L u (by ring)]; linear_combination hμD
    have hwB : ‖(1 - μ) • a + μ • b - twoE1‖ ^ 2 ≤ 4 * A q L :=
      (mem_B_iff hwT.le).2 (psi_nonneg_of_tco_nonneg hq0 hq1 hL0 hL1 hu hwK hwT.ge)
    have hβμ : β ≤ μ := by
      have h1 := ht
      rw [tco_combo q L u hαβ] at h1
      have hα' : α = 1 - β := by linarith
      rw [hα'] at h1
      have : β * (tco q L u b - tco q L u a) ≤ μ * (tco q L u b - tco q L u a) := by
        rw [hμD]; nlinarith
      exact le_of_mul_le_mul_right this hD
    rcases eq_or_lt_of_le hμ0 with hμz | hμpos
    · have hβ0 : β = 0 := le_antisymm (by linarith) hβ
      have hα1 : α = 1 := by linarith
      rw [hβ0, hα1, one_smul, zero_smul, add_zero]; exact haB
    · have hρ : β / μ * μ = β := div_mul_cancel₀ _ hμpos.ne'
      have hρ0 : 0 ≤ β / μ := div_nonneg hβ hμ0
      have hρ1 : β / μ ≤ 1 := by rw [div_le_one hμpos]; exact hβμ
      have hmem := hBconv haB hwB (by linarith : 0 ≤ 1 - β / μ) hρ0 (by ring)
      have hvec : α • a + β • b
          = (1 - β / μ) • a + (β / μ) • ((1 - μ) • a + μ • b) := by
        have hα' : α = 1 - β / μ * μ := by rw [hρ]; linarith
        rw [hα']
        nth_rewrite 2 [← hρ]
        module
      rw [hvec]; exact hmem

/-! ## Item 10: the interior PL margin on `K` -/

namespace Geom

/-- Case (a): `t(v) ≤ 0` and `v₁ ≤ 0`. -/
theorem margin_of_tco_nonpos (hv0 : v 0 ≤ 0) (ht : tco q L u v ≤ 0) :
    2 * qt q * psi q L u v ≤ ‖avec q L u v‖ ^ 2 := by
  have hqt := qt_pos hq0 hq1
  have h1 := qtL_le_one hq0 hq1 hL1
  have h2 := qtL_pos hq0 hq1 hL0
  have hqL : (qt q * L) ^ 2 ≤ 1 := by nlinarith
  rw [avec_normsq_of_tco_nonpos ht, psi_of_tco_nonpos ht]
  have hD : 4 ≤ ‖v - twoE1‖ ^ 2 := by
    l4coords; nlinarith [sq_nonneg (v 1)]
  have h3 := mul_le_mul_of_nonneg_left hD (by positivity : (0 : ℝ) ≤ (1 + 2 * qt q) / 4)
  unfold A
  nlinarith

/-- `‖avec v‖²` on `{t ≥ 0}`:
`avec v = −q̃(L − u − t) T₀ + ½(σ_max − σ) N₀`. -/
theorem avec_normsq_of_tco_nonneg (h : 0 ≤ tco q L u v) :
    ‖avec q L u v‖ ^ 2 = qt q ^ 2 * (L - u - tco q L u v) ^ 2
      + 1 / 4 * (sigmaMax q L u - sco q L u v) ^ 2 := by
  have huL := u_mem hq0 hq1 hL0 hL1 hu
  have hT := projT_coord hq0 hq1 hL0 hL1 (s := u) ⟨huL.1.le, huL.2.le⟩
  have hSC := sin_sq_add_cos_sq (Theta q L u)
  have hX : avec q L u v 0 = -(qt q * (L - u - tco q L u v)) * sin (Theta q L u)
      + 1 / 2 * (sigmaMax q L u - sco q L u v) * cos (Theta q L u) := by
    unfold avec
    rw [max_eq_right h, sigmaMax_coord]
    l4coords
    linear_combination (sin (Theta q L u) / 2) * hT - (1 / 2 * (2 - v 0)) * hSC
  have hY : avec q L u v 1 = -(qt q * (L - u - tco q L u v)) * cos (Theta q L u)
      - 1 / 2 * (sigmaMax q L u - sco q L u v) * sin (Theta q L u) := by
    unfold avec
    rw [max_eq_right h, sigmaMax_coord]
    l4coords
    linear_combination (cos (Theta q L u) / 2) * hT + (v 1 / 2) * hSC
  rw [normsq2, hX, hY]
  linear_combination (qt q ^ 2 * (L - u - tco q L u v) ^ 2
    + 1 / 4 * (sigmaMax q L u - sco q L u v) ^ 2) * hSC

/-- The `t`-cancellation (main.tex eq. (L4-t-cancel)): on `{t ≥ 0}` the margin depends on
`σ` only. -/
theorem margin_formula (h : 0 ≤ tco q L u v) :
    ‖avec q L u v‖ ^ 2 - 2 * qt q * psi q L u v
      = (1 + 2 * qt q) / 4 * (sigmaMax q L u - sco q L u v) ^ 2
        - qt q / 2 * sigmaMax q L u ^ 2 := by
  rw [avec_normsq_of_tco_nonneg hq0 hq1 hL0 hL1 hu h, psi_of_tco_nonneg hq0 hq1 hL0 hL1 hu h]
  ring

end Geom

theorem margin : ∀ v ∈ K q L u, 2 * qt q * psi q L u v ≤ ‖avec q L u v‖ ^ 2 := by
  intro v hv
  rcases le_or_gt (tco q L u v) 0 with ht | ht
  · exact margin_of_tco_nonpos hq0 hq1 hL0 hL1 hu
      (first_coord_nonpos hq0 hq1 hL0 hL1 hu v hv) ht
  have hqt := qt_pos hq0 hq1
  have huL := u_mem hq0 hq1 hL0 hL1 hu
  have ht0 := tco_zero_neg hq0 hq1 hL0 hL1 hu
  have hσ0 := sco_zero_pos hq0 hq1 hL0 hL1 hu
  have hD : 0 < -(tco q L u 0) + (L - u) := by linarith [huL.2]
  -- the cut point `q_cut = λ₀ p_end` on the chord, with `t(q_cut) = 0`
  set lam := -(tco q L u 0) / (-(tco q L u 0) + (L - u)) with hlamdef
  have hlamD : lam * (-(tco q L u 0) + (L - u)) = -(tco q L u 0) := div_mul_cancel₀ _ hD.ne'
  have hlam0 : 0 ≤ lam := div_nonneg (by linarith) hD.le
  have hlam1 : lam ≤ 1 := by rw [hlamdef, div_le_one hD]; linarith [huL.2]
  have hqcK : (1 - lam) • (0 : E2) + lam • pend q L u ∈ K q L u :=
    K_convex (zero_mem_K hq0 hq1 hL0 hL1 hu) (pend_mem_K hq0 hq1 hL0 hL1 hu)
      (by linarith) hlam0 (by ring)
  have htp : tco q L u (pend q L u) = L - u := tco_seg q L u (L - u)
  have hσp : sco q L u (pend q L u) = 0 := sco_seg q L u (L - u)
  have htq : tco q L u ((1 - lam) • (0 : E2) + lam • pend q L u) = 0 := by
    rw [tco_combo q L u (by ring), htp]; linear_combination hlamD
  have hσq : sco q L u ((1 - lam) • (0 : E2) + lam • pend q L u)
      = (1 - lam) * sco q L u 0 := by
    rw [sco_combo q L u (by ring), hσp]; ring
  have hM0 := margin_of_tco_nonpos hq0 hq1 hL0 hL1 hu
    (first_coord_nonpos hq0 hq1 hL0 hL1 hu _ hqcK) htq.le
  have hF0 := margin_formula hq0 hq1 hL0 hL1 hu htq.ge
  have hF := margin_formula hq0 hq1 hL0 hL1 hu ht.le
  -- `σ(v) ≤ σ(q_cut) ≤ σ(0) < σ_max`
  have hnc := inner_nc_nonpos hq0 hq1 hL0 hL1 hu v hv
  rw [inner_nc_expand] at hnc
  have hσle : sco q L u v ≤ sco q L u ((1 - lam) • (0 : E2) + lam • pend q L u) := by
    have : sco q L u v * (-(tco q L u 0) + (L - u))
        ≤ sco q L u ((1 - lam) • (0 : E2) + lam • pend q L u)
          * (-(tco q L u 0) + (L - u)) := by
      rw [hσq]
      have h1 : (1 - lam) * sco q L u 0 * (-(tco q L u 0) + (L - u))
          = sco q L u 0 * (L - u) := by linear_combination (-(sco q L u 0)) * hlamD
      rw [h1]
      nlinarith [mul_pos ht hσ0]
    exact le_of_mul_le_mul_right this hD
  have hσq_le := sco_le hq0 hq1 hL0 hL1 hu _ hqcK
  have hσmax := sco_zero_lt_sigmaMax hq0 hq1 hL0 hL1 hu
  have hsq : (sigmaMax q L u - sco q L u ((1 - lam) • (0 : E2) + lam • pend q L u)) ^ 2
      ≤ (sigmaMax q L u - sco q L u v) ^ 2 := by
    apply pow_le_pow_left₀ <;> linarith
  have h3 := mul_le_mul_of_nonneg_left hsq (by positivity : (0 : ℝ) ≤ (1 + 2 * qt q) / 4)
  linarith

end H

end HL

end L4

end PLRate

#print axioms PLRate.L4.K_isCompact
#print axioms PLRate.L4.psit_convexOn
#print axioms PLRate.L4.gradient_psit_sub
#print axioms PLRate.L4.psi_nonneg
#print axioms PLRate.L4.psi_pend
#print axioms PLRate.L4.margin
#print axioms PLRate.L4.inner_nc_nonpos
#print axioms PLRate.L4.sco_nonneg
#print axioms PLRate.L4.seg_mem_K
#print axioms PLRate.L4.psi_seg
