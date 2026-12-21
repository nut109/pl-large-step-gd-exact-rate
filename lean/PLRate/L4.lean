/-
Lemma L4, Parts (1)-(3) (the planar extremiser attains `E_exact / f0`), in the form
`L4Statement q γ` of `PLRate/Defs.lean`, for every `q ∈ (0, 1)` and `γ > 1`.

Assembly only:
* `envelope_FPL` (`PLRate/Envelope.lean`): the hand-built Moreau-envelope lemma;
* `PLRate/L4Geom.lean`: geometry of the convex domain `K_u`, nonnegativity of `ψ`, the margin
  inequality `2 q̃ ψ ≤ ‖∇ψ̃ - v/2‖²`;
* `psi_PL_of` (`PLRate/L4Normal.lean`): the same inequality with an arbitrary normal-cone
  vector added (paper Theorem L4 Part (2));
* `PLRate/Branch.lean`: the detachment parameter `u0`, the optimal time `sstar`, and
  `Eexact_eq`;
* `PLRate/L4Alg.lean`: evaluation at `x₀ = e₁` and `x₁ = (1 - γ) e₁`.
-/
import Mathlib
import PLRate.Branch
import PLRate.Envelope
import PLRate.L4Alg
import PLRate.L4Geom
import PLRate.L4Normal

open Set Real

namespace PLRate

open PLRate.Curve PLRate.L4

theorem L4Statement_holds {q γ : ℝ} (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) :
    L4Statement q γ := by
  intro L hL0 hL1
  obtain ⟨hu0, hus, hss⟩ := u0_mem hq0 hq1 hγ1 hL0 hL1
  have hχ := chi_nonneg_u0 hq0 hq1 hγ1 hL0 hL1
  have hE := Eexact_eq hq0 hq1 hγ1 hL0 hL1
  -- tangential stationarity and the norm identity, in both branches
  have hTzero : xi q γ L (u0 q γ L) - qt q * (L - u0 q γ L)
      + (qt q + 1) * (sstar q γ L - u0 q γ L) = 0 := by
    by_cases hB : BranchB q γ L
    · have h1 := (xi_u0_of_branchB hq0 hq1 hγ1 hL0 hL1 hB).2
      have h2 := stationarity_of_branchB hq1 hB
      linarith
    · have h1 := xi_u0_of_branchA hq0 hq1 hγ1 hL0 hL1 hB
      have h2 := sstar_eq_u0_of_branchA hB
      rw [h2, h1]; ring
  have hcross : (sstar q γ L - u0 q γ L) * xi q γ L (u0 q γ L)
      = (sstar q γ L - u0 q γ L) * ‖zbar q L (u0 q γ L) - x1 γ‖ := by
    by_cases hB : BranchB q γ L
    · rw [(xi_u0_of_branchB hq0 hq1 hγ1 hL0 hL1 hB).2]
    · rw [sstar_eq_u0_of_branchA hB]; simp
  set u := u0 q γ L with hu_def
  set s := sstar q γ L with hs_def
  have hscL : scut q L < L := (scut_mem hq0 hq1 hL0 hL1).2
  have hu : u ∈ Ioo 0 (scut q L) := ⟨hu0, lt_of_le_of_lt hus hss⟩
  have huL : u ∈ Icc 0 L := ⟨hu0.le, (hu.2.trans hscL).le⟩
  have hτ0 : 0 ≤ s - u := sub_nonneg.2 hus
  have hτ1 : s - u ≤ L - u := by linarith
  have hσ : 0 < sigmaMax q L u :=
    sigmaMax_pos hq0 hq1 hL0 (good_of_mem_Ioc hq0 hq1 hL0 hL1 ⟨hu0, huL.2⟩)
  -- the envelope
  obtain ⟨f, hf, hid⟩ := envelope_FPL hq0 hq1
    (K_isCompact hq0 hq1 hL0 hL1 hu) (K_convex (q := q) (L := L) (u := u))
    (K_nonempty hq0 hq1 hL0 hL1 hu)
    (psit_differentiable (q := q) (L := L) (u := u))
    (psit_convexOn (L := L) (u := u) hq0 hq1)
    (fun v hv => psi_nonneg hq0 hq1 hL0 hL1 hu v hv)
    ⟨pend q L u, pend_mem_K hq0 hq1 hL0 hL1 hu, psi_pend hq0 hq1 hL0 hL1 hu⟩
    (fun v hv n hn => by
      rw [gradient_psit_sub]
      exact psi_PL_of hq0 hq1 hL0 hL1 hu (margin hq0 hq1 hL0 hL1 hu)
        (pend_snd_pos hq0 hq1 hL0 hL1 hu) (inner_Tvec_nc_pos hq0 hq1 hL0 hL1 hu)
        (inner_zbar_nc_neg hq0 hq1 hL0 hL1 hu) (tco_arc_nonpos hq0 hq1 hL0 hL1 hu) v hv n hn)
  have hgrad : ∀ v, gradient (psit q L u) v = avec q L u v + (1 / 2 : ℝ) • v := fun v => by
    rw [← gradient_psit_sub (q := q) (L := L) (u := u) v, sub_add_cancel]
  -- evaluation at `x₀ = e₁`: the Moreau minimiser is `0`
  have h0 : tco q L u 0 < 0 := tco_zero_neg hq0 hq1 hL0 hL1 hu
  have hav0 : avec q L u 0 = e1 := by
    unfold avec; rw [max_eq_left h0.le]; simp
  obtain ⟨hf0, hg0⟩ := hid e1 0 (zero_mem_K hq0 hq1 hL0 hL1 hu) (fun k _ => by
    rw [hgrad, hav0]; simp)
  have hfe : f e1 = f0 q L := by
    have hψ0 := psi_zero hq0 hq1 hL0 hL1 hu
    unfold psi at hψ0
    rw [hf0, hψ0, sub_zero, norm_e1]; unfold f0; ring
  have hge : gradient f e1 = e1 := by rw [hg0, sub_zero]
  -- evaluation at `x₁ = (1 - γ) e₁`: the Moreau minimiser is `v* = z̄(u) + (s - u) T(u)`
  have hvK : zbar q L u + (s - u) • Tvec q L u ∈ K q L u :=
    seg_mem_K hq0 hq1 hL0 hL1 hu ⟨hτ0, hτ1⟩
  obtain ⟨hf1, -⟩ := hid (x1 γ) (zbar q L u + (s - u) • Tvec q L u) hvK (fun k hk => by
    rw [hgrad]
    have hW := inner_Wvec (γ := γ) hq0 hq1 hL0 hL1 huL hτ0
      (k - (zbar q L u + (s - u) • Tvec q L u))
    unfold Wvec at hW
    rw [hW, hTzero]
    have hs1 : inner ℝ (k - (zbar q L u + (s - u) • Tvec q L u)) (Nvec q L u) = sco q L u k := by
      have hsplit : k - (zbar q L u + (s - u) • Tvec q L u)
          = (k - zbar q L u) - ((zbar q L u + (s - u) • Tvec q L u) - zbar q L u) := by abel
      have h2 := sco_seg q L u (s - u)
      unfold sco at h2 ⊢
      rw [hsplit, inner_sub_left, h2, sub_zero]
    have hk0 := sco_nonneg hq0 hq1 hL0 hL1 hu k hk
    rw [hs1]
    nlinarith)
  have hψv := psi_seg hq0 hq1 hL0 hL1 hu (τ := s - u) hτ0
  unfold psi at hψv
  have hfx1 : f (x1 γ) = Eexact q γ L := by
    rw [hf1, hψv, norm_x1_sub_seg_sq, hE]
    linear_combination hcross
  refine ⟨f, hf, e1, ?_, ?_⟩
  · rw [hfe]; unfold f0
    have := qt_pos hq0 hq1
    positivity
  · rw [hge, e1_sub_smul, hfx1, hfe]

end PLRate

#print axioms PLRate.L4Statement_holds
