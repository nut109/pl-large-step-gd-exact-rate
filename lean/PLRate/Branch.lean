/-
Theorem L2, Part (3) of the paper ("Well-posed two-branch objective `E_exact` and strict
pre-cut ordering", paper/main.tex statement l.446–455, proof l.479–485).

Standing hypotheses throughout: `0 < q < 1`, `1 < γ`, `0 < L ≤ 1/q̃`.
The paper's upper bound `γ < 2 − q` is NOT used anywhere in this file.

Contents:
* `existsUnique_branchA_root` : outside Branch B the Branch A root `s*` exists and is unique;
* `chi_pos_iff`               : for `s ∈ (0, s_cut)`, `χ(s) > 0` iff `s` lies before every root
                                of `χ` in `(0, s_cut]` (fidelity of `IsBranchARoot` to the paper);
* `Eexact_of_branchB`, `Eexact_of_branchA` : evaluation of the `dite` definition of `Eexact`;
* `u0`, `sstar` and the unified description used by Lemmas L3 and L4
  (`u0_mem`, `Eexact_eq`, `chi_nonneg_u0`, `chi_pos_before_u0`, `xi_u0_of_branchB`,
  `xi_u0_of_branchA`, `xi_u0_pos`, `norm_u0_pos`, `stationarity_of_branchB`,
  `stationarity_of_branchA`, and the rewriting lemmas `u0_of_branchB`, `sstar_of_branchB`,
  `u0_of_branchA`, `sstar_of_branchA`);
* `Eexact_pos`, and in Branch A the minimality `H_sstar_le` of `s*` on `{χ ≥ 0} ∩ [0, s_cut]`.
-/
import Mathlib
import PLRate.Defs

namespace PLRate

open Set Real
open PLRate.Curve

variable {q γ L s u : ℝ}

/-! ## The function `H'(s) = −q̃(L − s) + ξ(s)` -/

/-- `Hd = H'`: the paper's `H'(s) = −q̃(L − s) + ξ(s)` (main.tex l.452).  That this is the
derivative of `H` on `(0, L]` is `PLRate.Curve.hasDerivAt_H`. -/
noncomputable def Hd (q γ L s : ℝ) : ℝ := -(qt q * (L - s)) + xi q γ L s

theorem good_of_mem_Ioc_scut (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hs : s ∈ Ioc 0 (scut q L)) : c q L ^ 2 * (L - s) ^ 2 < 1 :=
  good_of_mem_Ioc hq0 hq1 hL0 hL1 ⟨hs.1, hs.2.trans (scut_mem hq0 hq1 hL0 hL1).2.le⟩

/-- `H'' = q̃ + 1 + κ χ`  (main.tex l.483). -/
theorem hasDerivAt_Hd (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hτ : c q L ^ 2 * (L - s) ^ 2 < 1) :
    HasDerivAt (Hd q γ L) (qt q + (1 + kappa q L s * chi q γ L s)) s := by
  have h0 : HasDerivAt (fun x : ℝ => L - x) (-1) s := (hasDerivAt_id' s).const_sub L
  have h := ((h0.const_mul (qt q)).neg).add (hasDerivAt_xi (γ := γ) hq0 hq1 hL0 hL1 hτ)
  have heq : Hd q γ L = fun x => -(qt q * (L - x)) + xi q γ L x := rfl
  rw [heq]
  exact h.congr_deriv (by ring)

theorem continuousOn_Hd (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) :
    ContinuousOn (Hd q γ L) (Icc 0 L) := by
  have h : ContinuousOn (fun x : ℝ => -(qt q * (L - x)) + xi q γ L x) (Icc 0 L) :=
    ((continuousOn_const.mul (continuousOn_const.sub continuousOn_id)).neg).add
      (continuousOn_xi hq0 hq1 hL0 hL1)
  exact h

theorem continuousOn_H (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) :
    ContinuousOn (H q γ L) (Icc 0 L) := by
  have h : ContinuousOn (fun x : ℝ => qt q / 2 * (L - x) ^ 2
      + 1 / 2 * ‖zbar q L x - x1 γ‖ ^ 2) (Icc 0 L) :=
    (continuousOn_const.mul ((continuousOn_const.sub continuousOn_id).pow 2)).add
      (continuousOn_const.mul
        ((((continuousOn_zbar hq0 hq1 hL0 hL1).sub continuousOn_const).norm).pow 2))
  exact h

/-- `H'(0) = −γ q̃ L < 0`  (main.tex l.483). -/
theorem Hd_zero (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) :
    Hd q γ L 0 = -(γ * (qt q * L)) := by
  unfold Hd; rw [xi_zero hq0 hq1 hL0 hL1]; ring

theorem Hd_zero_neg (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) : Hd q γ L 0 < 0 := by
  rw [Hd_zero hq0 hq1 hL0 hL1]
  have := mul_pos (by linarith : (0 : ℝ) < γ) (qtL_pos hq0 hq1 hL0)
  linarith

/-- `H'(s_cut) = q̃(L − s_cut) > 0`  (main.tex l.483). -/
theorem Hd_scut_pos (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) :
    0 < Hd q γ L (scut q L) := by
  have hsc := scut_mem hq0 hq1 hL0 hL1
  have hx := xi_scut (γ := γ) hq0 hq1 hL0 hL1
  have := mul_pos (qt_pos hq0 hq1) (sub_pos.2 hsc.2)
  unfold Hd; rw [hx.1, hx.2]; linarith

/-- `H'` is strictly increasing on `[0, b]` whenever `χ > 0` on `(0, b)`, `b ≤ s_cut`
(main.tex l.483).  Only continuity is used at the endpoint `0`, so the degenerate case
`L = 1/q̃` is covered. -/
theorem strictMonoOn_Hd (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    {b : ℝ} (hb : b ≤ scut q L) (hpos : ∀ v ∈ Ioo 0 b, 0 < chi q γ L v) :
    StrictMonoOn (Hd q γ L) (Icc 0 b) := by
  have hsc := scut_mem hq0 hq1 hL0 hL1
  apply strictMonoOn_of_deriv_pos (convex_Icc _ _)
    ((continuousOn_Hd hq0 hq1 hL0 hL1).mono (Icc_subset_Icc_right (hb.trans hsc.2.le)))
  intro x hx
  rw [interior_Icc] at hx
  have hg := good_of_mem_Ioc_scut hq0 hq1 hL0 hL1 ⟨hx.1, hx.2.le.trans hb⟩
  rw [(hasDerivAt_Hd hq0 hq1 hL0 hL1 hg).deriv]
  have := mul_pos (kappa_pos hq0 hq1 hL0 hg) (hpos x hx)
  linarith [qt_pos hq0 hq1]

/-! ## Roots of `χ` -/

/-- At a root `u ∈ (0, s_cut]` of `χ`: `ξ(u) = ‖z̄(u) − x₁‖ > 0`  (main.tex l.479).
(`PLRate.Curve.chi_sign_structure` without the unused hypothesis `γ < 2 − q`.) -/
theorem xi_eq_norm_of_chi_zero (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) (hu : u ∈ Ioc 0 (scut q L)) (hχ : chi q γ L u = 0) :
    xi q γ L u = ‖zbar q L u - x1 γ‖ ∧ 0 < ‖zbar q L u - x1 γ‖ := by
  have h3 := (chi_sign_structure_of_one_lt hq0 hq1 hγ1 hL0 hL1 hu hχ).2.2
  have hn := norm_zbar_sub_x1_sq q γ L u
  rw [hχ] at hn
  have hnorm : ‖zbar q L u - x1 γ‖ = xi q γ L u :=
    (sq_eq_sq₀ (norm_nonneg _) h3.le).1 (by rw [hn]; ring)
  exact ⟨hnorm.symm, hnorm ▸ h3⟩

/-- **Fidelity lemma.**  For `s ∈ (0, s_cut)`, the condition `χ(s) > 0` of `IsBranchARoot` is
equivalent to the paper's `s < u_d` (read as "true" if `χ` has no root `u_d` in `(0, s_cut]`). -/
theorem chi_pos_iff (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) (hs : s ∈ Ioo 0 (scut q L)) :
    0 < chi q γ L s ↔ ∀ u ∈ Ioc 0 (scut q L), chi q γ L u = 0 → s < u := by
  constructor
  · intro hpos u hu hχ
    rcases lt_trichotomy s u with hlt | heq | hgt
    · exact hlt
    · rw [heq, hχ] at hpos; exact absurd hpos (lt_irrefl _)
    · exact absurd ((chi_sign_structure_of_one_lt hq0 hq1 hγ1 hL0 hL1 hu hχ).2.1 s
        ⟨hgt, hs.2.le⟩) (not_lt.2 hpos.le)
  · intro hall
    by_cases hex : ∃ u ∈ Ioc 0 (scut q L), chi q γ L u = 0
    · obtain ⟨u, hu, hχ⟩ := hex
      exact (chi_sign_structure_of_one_lt hq0 hq1 hγ1 hL0 hL1 hu hχ).1 s ⟨hs.1, hall u hu hχ⟩
    · exact chi_pos_of_no_zero_Ioc hq0 hq1 hγ1 hL0 hL1
        (fun v hv hv0 => hex ⟨v, hv, hv0⟩) s ⟨hs.1, hs.2.le⟩

/-! ## Branch A is well posed -/

/-- Outside Branch B there is a right end `b = u_max ∈ (0, s_cut]` (the paper's
`min(u_d, s_cut)`) with `χ > 0` on `(0, b)`, `{χ ≥ 0} ∩ (0, s_cut] ⊆ (0, b]`,
`{χ > 0} ∩ (0, s_cut) ⊆ (0, b)` and `H'(b) > 0`  (main.tex l.483). -/
theorem exists_branchA_end (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) (h : ¬ BranchB q γ L) :
    ∃ b ∈ Ioc 0 (scut q L), (∀ v ∈ Ioo 0 b, 0 < chi q γ L v) ∧
      (∀ v ∈ Ioc 0 (scut q L), 0 ≤ chi q γ L v → v ≤ b) ∧
      (∀ v ∈ Ioo 0 (scut q L), 0 < chi q γ L v → v < b) ∧ 0 < Hd q γ L b := by
  have hsc := scut_mem hq0 hq1 hL0 hL1
  have hend := Hd_scut_pos (γ := γ) hq0 hq1 hL0 hL1
  by_cases hex : ∃ u ∈ Ioc 0 (scut q L), chi q γ L u = 0
  · obtain ⟨u, hu, hχ⟩ := hex
    obtain ⟨h1, h2, -⟩ := chi_sign_structure_of_one_lt hq0 hq1 hγ1 hL0 hL1 hu hχ
    refine ⟨u, hu, h1, ?_, ?_, ?_⟩
    · intro v hv hv0
      by_contra hlt
      exact absurd (h2 v ⟨not_le.1 hlt, hv.2⟩) (not_lt.2 hv0)
    · intro v hv hv0
      rcases lt_trichotomy v u with hlt | heq | hgt
      · exact hlt
      · rw [heq, hχ] at hv0; exact absurd hv0 (lt_irrefl _)
      · exact absurd (h2 v ⟨hgt, hv.2.le⟩) (not_lt.2 hv0.le)
    · rcases eq_or_lt_of_le hu.2 with heq | hlt
      · rw [heq]; exact hend
      · have hn := xi_eq_norm_of_chi_zero hq0 hq1 hγ1 hL0 hL1 hu hχ
        have hR : ¬ ‖zbar q L u - x1 γ‖ ≤ qt q * (L - u) :=
          fun hR => h ⟨u, ⟨hu.1, hlt⟩, hχ, hR⟩
        unfold Hd; rw [hn.1]; linarith [not_le.1 hR]
  · have hpos := chi_pos_of_no_zero_Ioc hq0 hq1 hγ1 hL0 hL1
      (fun v hv hv0 => hex ⟨v, hv, hv0⟩)
    exact ⟨scut q L, ⟨hsc.1, le_rfl⟩, fun v hv => hpos v ⟨hv.1, hv.2.le⟩,
      fun v hv _ => hv.2, fun v hv _ => hv.2, hend⟩

/-- **Theorem L2(3), Branch A is well posed** (main.tex l.452, proof l.483): outside Branch B,
`H'(s) = −q̃(L − s) + ξ(s)` has a unique root `s*` in `(0, s_cut) ∩ {χ > 0}`. -/
theorem existsUnique_branchA_root (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) (h : ¬ BranchB q γ L) : ∃! s, IsBranchARoot q γ L s := by
  have hsc := scut_mem hq0 hq1 hL0 hL1
  obtain ⟨b, hb, hpos, -, hlt, hHb⟩ := exists_branchA_end hq0 hq1 hγ1 hL0 hL1 h
  have hmono := strictMonoOn_Hd (γ := γ) hq0 hq1 hL0 hL1 hb.2 hpos
  have hcont : ContinuousOn (Hd q γ L) (Icc 0 b) :=
    (continuousOn_Hd hq0 hq1 hL0 hL1).mono (Icc_subset_Icc_right (hb.2.trans hsc.2.le))
  have h0 := Hd_zero_neg hq0 hq1 hγ1 hL0 hL1
  obtain ⟨s, hs, hs0⟩ : (0 : ℝ) ∈ Hd q γ L '' Ioo 0 b :=
    intermediate_value_Ioo hb.1.le hcont ⟨h0, hHb⟩
  refine ⟨s, ⟨⟨hs.1, hs.2.trans_le hb.2⟩, hpos s hs, ?_⟩, ?_⟩
  · unfold Hd at hs0; linarith
  · rintro s' ⟨hs', hχ', hξ'⟩
    have hs'b := hlt s' hs' hχ'
    have h' : Hd q γ L s' = 0 := by unfold Hd; linarith
    exact hmono.injOn ⟨hs'.1.le, hs'b.le⟩ ⟨hs.1.le, hs.2.le⟩ (h'.trans hs0.symm)

/-! ## Evaluation of `Eexact` -/

/-- **Evaluation of `E_exact` in Branch B**: `E_exact = (q/2)(R_d + L − u_d)²`. -/
theorem Eexact_of_branchB (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) (hu : u ∈ Ioo 0 (scut q L)) (hχ : chi q γ L u = 0)
    (hR : ‖zbar q L u - x1 γ‖ ≤ qt q * (L - u)) :
    Eexact q γ L = q / 2 * (‖zbar q L u - x1 γ‖ + L - u) ^ 2 := by
  have h : BranchB q γ L := ⟨u, hu, hχ, hR⟩
  have hc : h.choose = u :=
    chi_root_unique hq0 hq1 hγ1 hL0 hL1 (Ioo_subset_Ioc_self h.choose_spec.1)
      (Ioo_subset_Ioc_self hu) h.choose_spec.2.1 hχ
  unfold Eexact
  rw [dite_eq_left h, hc]

/-- **Evaluation of `E_exact` in Branch A**: `E_exact = H(s*)`. -/
theorem Eexact_of_branchA (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) (h : ¬ BranchB q γ L) (hs : IsBranchARoot q γ L s) :
    Eexact q γ L = H q γ L s := by
  have h' : ∃ s, IsBranchARoot q γ L s := ⟨s, hs⟩
  have hc : h'.choose = s :=
    (existsUnique_branchA_root hq0 hq1 hγ1 hL0 hL1 h).unique h'.choose_spec hs
  unfold Eexact
  rw [dite_eq_right h, dite_eq_left h', hc]

/-! ## The unified description: `u₀` and `s*` -/

open Classical in
/-- `u₀` of Theorem L2(3): the root `u_d` of `χ` in Branch B, the root `s*` of `H'` in
Branch A (main.tex l.449, l.452). -/
noncomputable def u0 (q γ L : ℝ) : ℝ :=
  if h : BranchB q γ L then h.choose
  else if h' : ∃ s, IsBranchARoot q γ L s then h'.choose
  else 0

open Classical in
/-- `s*` of Theorem L2(3): `(q̃L + u_d − R_d)/(1 + q̃)` in Branch B, the root of `H'` in
Branch A (main.tex l.449, l.452). -/
noncomputable def sstar (q γ L : ℝ) : ℝ :=
  if BranchB q γ L then
    (qt q * L + u0 q γ L - ‖zbar q L (u0 q γ L) - x1 γ‖) / (1 + qt q)
  else u0 q γ L

/-- In Branch B, `u₀` is the root `u_d` of `χ` in `(0, s_cut)` with `R_d ≤ q̃(L − u_d)`. -/
theorem u0_spec_of_branchB (h : BranchB q γ L) :
    u0 q γ L ∈ Ioo 0 (scut q L) ∧ chi q γ L (u0 q γ L) = 0 ∧
      ‖zbar q L (u0 q γ L) - x1 γ‖ ≤ qt q * (L - u0 q γ L) := by
  unfold u0; rw [dite_eq_left h]; exact h.choose_spec

theorem u0_of_branchB (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) (hu : u ∈ Ioo 0 (scut q L)) (hχ : chi q γ L u = 0)
    (hR : ‖zbar q L u - x1 γ‖ ≤ qt q * (L - u)) : u0 q γ L = u := by
  have hsp := u0_spec_of_branchB (⟨u, hu, hχ, hR⟩ : BranchB q γ L)
  exact chi_root_unique hq0 hq1 hγ1 hL0 hL1 (Ioo_subset_Ioc_self hsp.1)
    (Ioo_subset_Ioc_self hu) hsp.2.1 hχ

theorem sstar_of_branchB (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) (hu : u ∈ Ioo 0 (scut q L)) (hχ : chi q γ L u = 0)
    (hR : ‖zbar q L u - x1 γ‖ ≤ qt q * (L - u)) :
    sstar q γ L = (qt q * L + u - ‖zbar q L u - x1 γ‖) / (1 + qt q) := by
  have h : BranchB q γ L := ⟨u, hu, hχ, hR⟩
  unfold sstar
  rw [ite_eq_left h, u0_of_branchB hq0 hq1 hγ1 hL0 hL1 hu hχ hR]

theorem u0_of_branchA (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) (h : ¬ BranchB q γ L) (hs : IsBranchARoot q γ L s) :
    u0 q γ L = s := by
  have h' : ∃ s, IsBranchARoot q γ L s := ⟨s, hs⟩
  unfold u0
  rw [dite_eq_right h, dite_eq_left h']
  exact (existsUnique_branchA_root hq0 hq1 hγ1 hL0 hL1 h).unique h'.choose_spec hs

theorem sstar_of_branchA (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) (h : ¬ BranchB q γ L) (hs : IsBranchARoot q γ L s) :
    sstar q γ L = s := by
  unfold sstar
  rw [ite_eq_right h, u0_of_branchA hq0 hq1 hγ1 hL0 hL1 h hs]

/-- In Branch A, `s* = u₀`. -/
theorem sstar_eq_u0_of_branchA (h : ¬ BranchB q γ L) : sstar q γ L = u0 q γ L := by
  unfold sstar; rw [ite_eq_right h]

/-- In Branch A, `u₀ = s*` is the Branch A root. -/
theorem u0_spec_of_branchA (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) (h : ¬ BranchB q γ L) : IsBranchARoot q γ L (u0 q γ L) := by
  obtain ⟨s, hs, -⟩ := existsUnique_branchA_root hq0 hq1 hγ1 hL0 hL1 h
  rw [u0_of_branchA hq0 hq1 hγ1 hL0 hL1 h hs]; exact hs

theorem sstar_spec_of_branchA (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) (h : ¬ BranchB q γ L) : IsBranchARoot q γ L (sstar q γ L) := by
  rw [sstar_eq_u0_of_branchA h]; exact u0_spec_of_branchA hq0 hq1 hγ1 hL0 hL1 h

/-! ### Branch B algebra -/

/-- `(q̃L + u − R)/(1 + q̃) = qL + (1 − q)(u − R)`. -/
theorem sstar_formula (hq1 : q < 1) (L u R : ℝ) :
    (qt q * L + u - R) / (1 + qt q) = q * L + (1 - q) * (u - R) := by
  have h1 : (1 - q) ≠ 0 := by linarith
  unfold qt
  have h2 : 1 + q / (1 - q) = 1 / (1 - q) := by field_simp; ring
  rw [h2]
  field_simp
  ring

/-- In Branch B, `s* = q L + (1 − q)(u₀ − R_d)`. -/
theorem sstar_eq_of_branchB (hq1 : q < 1) (h : BranchB q γ L) :
    sstar q γ L = q * L + (1 - q) * (u0 q γ L - ‖zbar q L (u0 q γ L) - x1 γ‖) := by
  unfold sstar; rw [ite_eq_left h, sstar_formula hq1]

theorem qt_mul_one_sub (hq1 : q < 1) : qt q * (1 - q) = q := by
  have h1 : (1 - q) ≠ 0 := by linarith
  unfold qt; field_simp

/-- **Stationarity relation, Branch B** (main.tex l.481):
`q̃(L − s*) = R_d + (s* − u_d)`. -/
theorem stationarity_of_branchB (hq1 : q < 1) (h : BranchB q γ L) :
    qt q * (L - sstar q γ L) = ‖zbar q L (u0 q γ L) - x1 γ‖ + (sstar q γ L - u0 q γ L) := by
  rw [sstar_eq_of_branchB hq1 h]
  linear_combination (L - u0 q γ L + ‖zbar q L (u0 q γ L) - x1 γ‖) * qt_mul_one_sub hq1

/-- **Stationarity relation, Branch A**: `q̃(L − s*) = ξ(s*)`. -/
theorem stationarity_of_branchA (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) (h : ¬ BranchB q γ L) :
    qt q * (L - sstar q γ L) = xi q γ L (sstar q γ L) :=
  (sstar_spec_of_branchA hq0 hq1 hγ1 hL0 hL1 h).2.2.symm

/-- `z̄₂(u) ≤ ‖z̄(u) − x₁‖`. -/
theorem zbar2_le_norm (q γ L u : ℝ) : zbar2 q L u ≤ ‖zbar q L u - x1 γ‖ := by
  unfold zbar x1
  rw [vec2_sub, norm_vec2]
  exact (le_abs_self _).trans
    (Real.abs_le_sqrt (by nlinarith [sq_nonneg (zbar1 q L u - (1 - γ))]))

/-- `z̄₂(v) − z̄₂(u) ≤ v − u` for `0 < u ≤ v ≤ s_cut` (since `z̄₂' = T₂ = cos Θ ≤ 1`). -/
theorem zbar2_sub_le (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    {u v : ℝ} (hu : 0 < u) (huv : u ≤ v) (hv : v ≤ scut q L) :
    zbar2 q L v - zbar2 q L u ≤ v - u := by
  have hsc := scut_mem hq0 hq1 hL0 hL1
  have hgood : ∀ x ∈ Ioo u v, c q L ^ 2 * (L - x) ^ 2 < 1 := fun x hx =>
    good_of_mem_Ioc_scut hq0 hq1 hL0 hL1 ⟨hu.trans hx.1, hx.2.le.trans hv⟩
  have hcont : ContinuousOn (zbar2 q L) (Icc u v) :=
    (continuousOn_zbar2 hq0 hq1 hL0 hL1).mono
      (Icc_subset_Icc hu.le (hv.trans hsc.2.le))
  have hdiff : DifferentiableOn ℝ (zbar2 q L) (interior (Icc u v)) := by
    intro x hx
    rw [interior_Icc] at hx
    exact (hasDerivAt_zbar2 hq0 hq1 hL0 hL1 (hgood x hx)).differentiableAt.differentiableWithinAt
  have hle : ∀ x ∈ interior (Icc u v), deriv (zbar2 q L) x ≤ 1 := by
    intro x hx
    rw [interior_Icc] at hx
    rw [(hasDerivAt_zbar2 hq0 hq1 hL0 hL1 (hgood x hx)).deriv]
    exact cos_le_one _
  have := (convex_Icc u v).image_sub_le_mul_sub_of_deriv_le hcont hdiff hle u
    ⟨le_rfl, huv⟩ v ⟨huv, le_rfl⟩ huv
  linarith

/-- **Theorem L2(3), strict pre-cut ordering** (main.tex l.455, proofs l.481 and l.483):
`0 < u₀ ≤ s* < s_cut` in both branches (and `s_cut < L` by `PLRate.Curve.scut_mem`). -/
theorem u0_mem (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) :
    0 < u0 q γ L ∧ u0 q γ L ≤ sstar q γ L ∧ sstar q γ L < scut q L := by
  have hsc := scut_mem hq0 hq1 hL0 hL1
  have hqt := qt_pos hq0 hq1
  by_cases h : BranchB q γ L
  · obtain ⟨hu, hχ, hR⟩ := u0_spec_of_branchB h
    have hstat := stationarity_of_branchB hq1 h
    have hse := sstar_eq_of_branchB hq1 h
    have hqq := qt_mul_one_sub hq1
    set u := u0 q γ L with hu_def
    set R := ‖zbar q L u - x1 γ‖ with hR_def
    set S := sstar q γ L with hS_def
    have h1q : 0 < 1 - q := by linarith
    -- `s* − u = (1 − q)(q̃(L − u) − R) ≥ 0`
    have hus : u ≤ S := by
      have h2 : S - u = (1 - q) * (qt q * (L - u) - R) := by
        rw [hse]; linear_combination (-(L - u)) * hqq
      have := mul_nonneg h1q.le (sub_nonneg.2 hR)
      linarith
    refine ⟨hu.1, hus, ?_⟩
    by_contra hcon
    have hcon := not_lt.1 hcon
    -- `R + (s_cut − u) ≤ R + (s* − u) = q̃(L − s*) ≤ q̃(L − s_cut)`
    have h3 : qt q * (L - S) ≤ qt q * (L - scut q L) :=
      mul_le_mul_of_nonneg_left (by linarith) hqt.le
    -- `2q̃(L − s_cut) = z̄₂(s_cut) ≤ z̄₂(u) + (s_cut − u) ≤ R + (s_cut − u)`
    have h4 := zbar2_sub_le hq0 hq1 hL0 hL1 hu.1 hu.2.le le_rfl
    have h5 := (xi_scut (γ := γ) hq0 hq1 hL0 hL1).2
    have h6 := zbar2_le_norm q γ L u
    have h7 := mul_pos hqt (sub_pos.2 hsc.2)
    linarith
  · have hs := u0_spec_of_branchA hq0 hq1 hγ1 hL0 hL1 h
    rw [sstar_eq_u0_of_branchA h]
    exact ⟨hs.1.1, le_rfl, hs.1.2⟩

theorem sstar_mem (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) : sstar q γ L ∈ Ioo 0 (scut q L) :=
  have h := u0_mem (γ := γ) hq0 hq1 hγ1 hL0 hL1
  ⟨h.1.trans_le h.2.1, h.2.2⟩

theorem u0_mem_Ioo (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) : u0 q γ L ∈ Ioo 0 (scut q L) :=
  have h := u0_mem (γ := γ) hq0 hq1 hγ1 hL0 hL1
  ⟨h.1, h.2.1.trans_lt h.2.2⟩

/-- **Unified formula for `E_exact`** (main.tex l.450, l.452):
`E_exact = (q̃/2)(L − s*)² + ½(‖z̄(u₀) − x₁‖ + s* − u₀)²` in both branches. -/
theorem Eexact_eq (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) :
    Eexact q γ L = qt q / 2 * (L - sstar q γ L) ^ 2
      + 1 / 2 * (‖zbar q L (u0 q γ L) - x1 γ‖ + (sstar q γ L - u0 q γ L)) ^ 2 := by
  by_cases h : BranchB q γ L
  · obtain ⟨hu, hχ, hR⟩ := u0_spec_of_branchB h
    rw [Eexact_of_branchB hq0 hq1 hγ1 hL0 hL1 hu hχ hR, sstar_eq_of_branchB hq1 h]
    have hqq := qt_mul_one_sub hq1
    linear_combination
      (-(1 / 2) * (1 - q) * (‖zbar q L (u0 q γ L) - x1 γ‖ + L - u0 q γ L) ^ 2) * hqq
  · have hs := u0_spec_of_branchA hq0 hq1 hγ1 hL0 hL1 h
    rw [Eexact_of_branchA hq0 hq1 hγ1 hL0 hL1 h hs, sstar_eq_u0_of_branchA h]
    unfold H; ring

/-- `χ(u₀) ≥ 0` (`= 0` in Branch B, `> 0` in Branch A). -/
theorem chi_nonneg_u0 (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) : 0 ≤ chi q γ L (u0 q γ L) := by
  by_cases h : BranchB q γ L
  · exact (u0_spec_of_branchB h).2.1.ge
  · exact (u0_spec_of_branchA hq0 hq1 hγ1 hL0 hL1 h).2.1.le

/-- `χ > 0` on `(0, u₀)`. -/
theorem chi_pos_before_u0 (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) : ∀ v ∈ Ioo 0 (u0 q γ L), 0 < chi q γ L v := by
  intro v hv
  by_cases h : BranchB q γ L
  · obtain ⟨hu, hχ, -⟩ := u0_spec_of_branchB h
    exact (chi_sign_structure_of_one_lt hq0 hq1 hγ1 hL0 hL1 (Ioo_subset_Ioc_self hu) hχ).1 v hv
  · have hs := u0_spec_of_branchA hq0 hq1 hγ1 hL0 hL1 h
    have hall := (chi_pos_iff hq0 hq1 hγ1 hL0 hL1 hs.1).1 hs.2.1
    exact (chi_pos_iff hq0 hq1 hγ1 hL0 hL1 ⟨hv.1, hv.2.trans hs.1.2⟩).2
      (fun w hw hw0 => hv.2.trans (hall w hw hw0))

/-- In Branch B: `χ(u₀) = 0` and `ξ(u₀) = R_d = ‖z̄(u₀) − x₁‖`. -/
theorem xi_u0_of_branchB (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) (h : BranchB q γ L) :
    chi q γ L (u0 q γ L) = 0 ∧ xi q γ L (u0 q γ L) = ‖zbar q L (u0 q γ L) - x1 γ‖ := by
  obtain ⟨hu, hχ, -⟩ := u0_spec_of_branchB h
  exact ⟨hχ, (xi_eq_norm_of_chi_zero hq0 hq1 hγ1 hL0 hL1 (Ioo_subset_Ioc_self hu) hχ).1⟩

/-- In Branch A: `ξ(u₀) = q̃(L − u₀)`  (i.e. `H'(s*) = 0`, `u₀ = s*`). -/
theorem xi_u0_of_branchA (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) (h : ¬ BranchB q γ L) :
    xi q γ L (u0 q γ L) = qt q * (L - u0 q γ L) :=
  (u0_spec_of_branchA hq0 hq1 hγ1 hL0 hL1 h).2.2

/-- `ξ(u₀) > 0` in both branches. -/
theorem xi_u0_pos (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) : 0 < xi q γ L (u0 q γ L) := by
  by_cases h : BranchB q γ L
  · obtain ⟨hu, hχ, -⟩ := u0_spec_of_branchB h
    exact (chi_sign_structure_of_one_lt hq0 hq1 hγ1 hL0 hL1 (Ioo_subset_Ioc_self hu) hχ).2.2
  · have hs := u0_spec_of_branchA hq0 hq1 hγ1 hL0 hL1 h
    rw [hs.2.2]
    exact mul_pos (qt_pos hq0 hq1)
      (sub_pos.2 (hs.1.2.trans (scut_mem hq0 hq1 hL0 hL1).2))

/-- `‖z̄(u₀) − x₁‖ > 0` in both branches. -/
theorem norm_u0_pos (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) : 0 < ‖zbar q L (u0 q γ L) - x1 γ‖ := by
  have hξ := xi_u0_pos (γ := γ) hq0 hq1 hγ1 hL0 hL1
  have hn := norm_zbar_sub_x1_sq q γ L (u0 q γ L)
  have h2 : 0 < ‖zbar q L (u0 q γ L) - x1 γ‖ ^ 2 := by
    rw [hn]; nlinarith [sq_nonneg (chi q γ L (u0 q γ L))]
  exact lt_of_le_of_ne (norm_nonneg _) (fun h0 => by rw [← h0] at h2; simp at h2)

/-- `ξ(u₀) ≤ ‖z̄(u₀) − x₁‖` in both branches (equality in Branch B). -/
theorem xi_u0_le_norm (q γ L : ℝ) : xi q γ L (u0 q γ L) ≤ ‖zbar q L (u0 q γ L) - x1 γ‖ := by
  have hn := norm_zbar_sub_x1_sq q γ L (u0 q γ L)
  exact le_of_sq_le_sq (by rw [hn]; nlinarith [sq_nonneg (chi q γ L (u0 q γ L))])
    (norm_nonneg _)

/-! ## Positivity of `E_exact` and minimality of `s*` in Branch A -/

/-- `E_exact(γ, q, L) > 0`. -/
theorem Eexact_pos (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) : 0 < Eexact q γ L := by
  have hsc := scut_mem hq0 hq1 hL0 hL1
  have hm := u0_mem (γ := γ) hq0 hq1 hγ1 hL0 hL1
  have hqt := qt_pos hq0 hq1
  rw [Eexact_eq hq0 hq1 hγ1 hL0 hL1]
  have h1 : 0 < L - sstar q γ L := by linarith [hm.2.2, hsc.2]
  have h2 : 0 < qt q / 2 * (L - sstar q γ L) ^ 2 := by positivity
  have h3 : 0 ≤ 1 / 2 * (‖zbar q L (u0 q γ L) - x1 γ‖
      + (sstar q γ L - u0 q γ L)) ^ 2 := by positivity
  linarith

/-- **Branch A: `s*` minimises `H` on `{χ ≥ 0} ∩ [0, s_cut]`** (which is the interval
`[0, u_max]`, `u_max = min(u_d, s_cut)`, on which `H` is convex; main.tex l.483). -/
theorem H_sstar_le (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) (h : ¬ BranchB q γ L) (hs : s ∈ Icc 0 (scut q L))
    (hχ : 0 ≤ chi q γ L s) : H q γ L (sstar q γ L) ≤ H q γ L s := by
  have hsc := scut_mem hq0 hq1 hL0 hL1
  obtain ⟨b, hb, hpos, hle, hlt, -⟩ := exists_branchA_end hq0 hq1 hγ1 hL0 hL1 h
  have hmono := strictMonoOn_Hd (γ := γ) hq0 hq1 hL0 hL1 hb.2 hpos
  obtain ⟨hS, hSχ, hSξ⟩ := sstar_spec_of_branchA hq0 hq1 hγ1 hL0 hL1 h
  set S := sstar q γ L with hS_def
  have hSb : S < b := hlt S hS hSχ
  have hS0 : Hd q γ L S = 0 := by unfold Hd; linarith
  have hsb : s ≤ b := by
    rcases eq_or_lt_of_le hs.1 with h0 | h0
    · rw [← h0]; exact hb.1.le
    · exact hle s ⟨h0, hs.2⟩ hχ
  have hbL : b ≤ L := hb.2.trans hsc.2.le
  have hgood : ∀ x ∈ Ioo 0 b, c q L ^ 2 * (L - x) ^ 2 < 1 := fun x hx =>
    good_of_mem_Ioc_scut hq0 hq1 hL0 hL1 ⟨hx.1, hx.2.le.trans hb.2⟩
  have hder : ∀ x ∈ Ioo 0 b, HasDerivAt (H q γ L) (Hd q γ L x) x := fun x hx =>
    hasDerivAt_H hq0 hq1 hL0 hL1 (hgood x hx)
  rcases le_total s S with hsS | hSs
  · -- `H` is antitone on `[0, s*]`
    have hanti : AntitoneOn (H q γ L) (Icc 0 S) := by
      apply antitoneOn_of_deriv_nonpos (convex_Icc _ _)
        ((continuousOn_H hq0 hq1 hL0 hL1).mono (Icc_subset_Icc_right (hSb.le.trans hbL)))
      · intro x hx
        rw [interior_Icc] at hx
        exact (hder x ⟨hx.1, hx.2.trans hSb⟩).differentiableAt.differentiableWithinAt
      · intro x hx
        rw [interior_Icc] at hx
        rw [(hder x ⟨hx.1, hx.2.trans hSb⟩).deriv, ← hS0]
        exact (hmono ⟨hx.1.le, (hx.2.trans hSb).le⟩ ⟨hS.1.le, hSb.le⟩ hx.2).le
    exact hanti ⟨hs.1, hsS⟩ ⟨hS.1.le, le_rfl⟩ hsS
  · -- `H` is monotone on `[s*, b]`
    have hmon : MonotoneOn (H q γ L) (Icc S b) := by
      apply monotoneOn_of_deriv_nonneg (convex_Icc _ _)
        ((continuousOn_H hq0 hq1 hL0 hL1).mono (Icc_subset_Icc hS.1.le hbL))
      · intro x hx
        rw [interior_Icc] at hx
        exact (hder x ⟨hS.1.trans hx.1, hx.2⟩).differentiableAt.differentiableWithinAt
      · intro x hx
        rw [interior_Icc] at hx
        rw [(hder x ⟨hS.1.trans hx.1, hx.2⟩).deriv, ← hS0]
        exact (hmono ⟨hS.1.le, hSb.le⟩ ⟨(hS.1.trans hx.1).le, hx.2.le⟩ hx.1).le
    exact hmon ⟨le_rfl, hSb.le⟩ ⟨hSs, hsb⟩ hSs

end PLRate

section AxiomAudit
open PLRate
#print axioms existsUnique_branchA_root
#print axioms chi_pos_iff
#print axioms Eexact_of_branchB
#print axioms Eexact_of_branchA
#print axioms u0_mem
#print axioms Eexact_eq
#print axioms chi_nonneg_u0
#print axioms chi_pos_before_u0
#print axioms xi_u0_of_branchB
#print axioms xi_u0_of_branchA
#print axioms xi_u0_pos
#print axioms norm_u0_pos
#print axioms stationarity_of_branchB
#print axioms stationarity_of_branchA
#print axioms u0_of_branchB
#print axioms sstar_of_branchB
#print axioms u0_of_branchA
#print axioms sstar_of_branchA
#print axioms Eexact_pos
#print axioms H_sstar_le
end AxiomAudit
