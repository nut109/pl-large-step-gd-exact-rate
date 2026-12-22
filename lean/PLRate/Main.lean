/-
Assembly of the main theorem (Theorem `thm:MAIN`, Part (I), paper/main.tex l.134–152; proof
l.946–947) from the three statements `L1Statement`, `L3Statement`, `L4Statement` of `Defs.lean`.

What is proved here, WITHOUT any unproved assumption other than the three explicit hypotheses
`h1 : L1Statement q`, `h3 : L3Statement q γ`, `h4 : L4Statement q γ` of the final theorem:

* `ratio_le_one_of_L1`   : `ρ ≤ 1` (from L1 at `s = 0`);
* `ratio_le_Rratio`      : the upper bound `ratio ≤ R(γ, q, L)` for some `L ∈ [0, 1/q̃]` (L1 + L3);
* `sq_mem_rhoSetD`       : `(γ − 1)²` is attained by `½‖x‖²` in every dimension `d ≥ 1`;
* `rhoSetD_two_subset`   : the trivial lifting `ℝ² → ℝ^d`, `d ≥ 2`;
* `Rratio_mem_rhoSetD`   : every `R(γ, q, L)` is attained in every dimension `d ≥ 2` (L4 + lifting);
* `main_of_statements`   : the main theorem, conditional on L1, L3, L4.
-/
import Mathlib
import PLRate.Defs

namespace PLRate

open Set Real
open PLRate.Curve

/-! ## Elementary facts -/

theorem norm_zero_sub_x1_sq (γ : ℝ) : ‖(0 : E2) - x1 γ‖ ^ 2 = (γ - 1) ^ 2 := by
  rw [EuclideanSpace.norm_sq_eq]
  simp [Fin.sum_univ_two, x1]
  ring

theorem f0_pos {q : ℝ} (hq0 : 0 < q) (hq1 : q < 1) (L : ℝ) : 0 < f0 q L := by
  have := qt_pos hq0 hq1
  unfold f0; positivity

theorem Rratio_zero (q γ : ℝ) : Rratio q γ 0 = (γ - 1) ^ 2 := by simp [Rratio]

theorem Rratio_of_ne {L : ℝ} (q γ : ℝ) (hL : L ≠ 0) : Rratio q γ L = Eexact q γ L / f0 q L := by
  simp [Rratio, hL]

/-! ## Upper bounds (from L1 and L3), in every dimension `d ≥ 0` -/

/-- From L1 at `s = 0`: one gradient step with `0 ≤ γ ≤ 2` does not increase `f`.
Valid for every `d` (including `d = 0`). -/
theorem step_ratio_le_one {q γ : ℝ} (hq0 : 0 < q) (hq1 : q < 1) (hγ0 : 0 ≤ γ) (hγ2 : γ ≤ 2)
    (h1 : L1Statement q) (d : ℕ) (f : EuclideanSpace ℝ (Fin d) → ℝ) (hf : FPL q f)
    (x₀ : EuclideanSpace ℝ (Fin d)) (hx : 0 < f x₀) :
    f (x₀ - γ • gradient f x₀) / f x₀ ≤ 1 := by
  obtain ⟨L, hL0, -, hf0, w, hw0, -, -, -, hM⟩ := h1 d f hf x₀ hx γ
  have h := hM 0 ⟨le_rfl, hL0⟩
  rw [hw0, norm_zero_sub_x1_sq, sub_zero] at h
  have hqt := qt_pos hq0 hq1
  have hg : 0 ≤ ‖gradient f x₀‖ ^ 2 := by positivity
  have hγ : (γ - 1) ^ 2 ≤ 1 := by nlinarith
  rw [div_le_one hx, hf0]
  refine h.trans (mul_le_mul_of_nonneg_left ?_ hg)
  unfold f0; linarith

/-- From a curve as in L1(2) and L3: the one-step ratio is at most `R(γ, q, L)` for some
`L ∈ [0, 1/q̃]`.  Here `f` lives on an arbitrary real Hilbert space. -/
theorem ratio_le_Rratio_of_curve {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [CompleteSpace E] {q γ : ℝ} (hq0 : 0 < q) (hq1 : q < 1) (h3 : L3Statement q γ)
    {f : E → ℝ} {x₀ : E} (hx : 0 < f x₀)
    (h1 : ∃ L, 0 ≤ L ∧ L ≤ 1 / qt q ∧ f x₀ = ‖gradient f x₀‖ ^ 2 * f0 q L ∧
      ∃ w : ℝ → E2, w 0 = 0 ∧ LipschitzOnWith 1 w (Icc 0 L) ∧
        (∀ s ∈ Icc 0 L, 0 ≤ w s 1) ∧
        (∀ s ∈ Icc 0 L, Rbar q L s ≤ ‖w s - twoE1‖) ∧
        ∀ s ∈ Icc 0 L, f (x₀ - γ • gradient f x₀) ≤
          ‖gradient f x₀‖ ^ 2 * (qt q / 2 * (L - s) ^ 2 + 1 / 2 * ‖w s - x1 γ‖ ^ 2)) :
    ∃ L ∈ Icc 0 (1 / qt q), f (x₀ - γ • gradient f x₀) / f x₀ ≤ Rratio q γ L := by
  obtain ⟨L, hL0, hL1, hf0, w, hw0, hLip, hw2, hsph, hM⟩ := h1
  have hf0pos := f0_pos hq0 hq1 L
  have hg0 : 0 ≤ ‖gradient f x₀‖ ^ 2 := by positivity
  have hg : 0 < ‖gradient f x₀‖ ^ 2 := by
    rcases hg0.eq_or_lt with h | h
    · rw [← h, zero_mul] at hf0; exact absurd hf0 hx.ne'
    · exact h
  refine ⟨L, ⟨hL0, hL1⟩, ?_⟩
  rcases hL0.eq_or_lt with hL | hL
  · -- `L = 0`: use `s = 0`
    subst hL
    have h := hM 0 ⟨le_rfl, le_rfl⟩
    rw [hw0, norm_zero_sub_x1_sq] at h
    rw [Rratio_zero, div_le_iff₀ hx, hf0]
    have e : ‖gradient f x₀‖ ^ 2 * (qt q / 2 * (0 - 0) ^ 2 + 1 / 2 * (γ - 1) ^ 2)
        = (γ - 1) ^ 2 * (‖gradient f x₀‖ ^ 2 * f0 q 0) := by unfold f0; ring
    rw [e] at h; exact h
  · -- `L > 0`: feed `w` to L3
    obtain ⟨s, hs, hE⟩ := h3 L hL hL1 w hw0 hLip hw2 hsph
    have h := (hM s hs).trans (mul_le_mul_of_nonneg_left hE hg0)
    rw [Rratio_of_ne q γ hL.ne', hf0]
    calc f (x₀ - γ • gradient f x₀) / (‖gradient f x₀‖ ^ 2 * f0 q L)
        ≤ ‖gradient f x₀‖ ^ 2 * Eexact q γ L / (‖gradient f x₀‖ ^ 2 * f0 q L) :=
          div_le_div_of_nonneg_right h (mul_pos hg hf0pos).le
      _ = Eexact q γ L / f0 q L := mul_div_mul_left _ _ hg.ne'

/-- From L1 and L3: the one-step ratio is at most `R(γ, q, L)` for some `L ∈ [0, 1/q̃]`.
Valid for every `d` (including `d = 0`). -/
theorem step_ratio_le_Rratio {q γ : ℝ} (hq0 : 0 < q) (hq1 : q < 1)
    (h1 : L1Statement q) (h3 : L3Statement q γ)
    (d : ℕ) (f : EuclideanSpace ℝ (Fin d) → ℝ) (hf : FPL q f)
    (x₀ : EuclideanSpace ℝ (Fin d)) (hx : 0 < f x₀) :
    ∃ L ∈ Icc 0 (1 / qt q), f (x₀ - γ • gradient f x₀) / f x₀ ≤ Rratio q γ L :=
  ratio_le_Rratio_of_curve hq0 hq1 h3 hx (h1 d f hf x₀ hx γ)

/-- **Item 1.** From L1 alone: every one-step ratio is `≤ 1` (for `0 ≤ γ ≤ 2`). -/
theorem ratio_le_one_of_L1 {q γ : ℝ} (hq0 : 0 < q) (hq1 : q < 1) (hγ0 : 0 ≤ γ) (hγ2 : γ ≤ 2)
    (h1 : L1Statement q) : ∀ r ∈ rhoSet q γ, r ≤ 1 := by
  rintro r ⟨d, -, f, hf, x₀, hx, rfl⟩
  exact step_ratio_le_one hq0 hq1 hγ0 hγ2 h1 d f hf x₀ hx

/-- **Item 2.** From L1 and L3: every one-step ratio is `≤ R(γ, q, L)` for some
`L ∈ [0, 1/q̃]`. -/
theorem ratio_le_Rratio {q γ : ℝ} (hq0 : 0 < q) (hq1 : q < 1)
    (h1 : L1Statement q) (h3 : L3Statement q γ) :
    ∀ r ∈ rhoSet q γ, ∃ L ∈ Icc 0 (1 / qt q), r ≤ Rratio q γ L := by
  rintro r ⟨d, -, f, hf, x₀, hx, rfl⟩
  exact step_ratio_le_Rratio hq0 hq1 h1 h3 d f hf x₀ hx

/-! ## The quadratic `½‖x‖²` -/

section Quadratic

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]

theorem hasGradientAt_half_norm_sq (x : E) :
    HasGradientAt (fun y : E => 1 / 2 * ‖y‖ ^ 2) x x := by
  rw [hasGradientAt_iff_hasFDerivAt]
  have h := ((hasStrictFDerivAt_norm_sq x).hasFDerivAt).const_mul (1 / 2 : ℝ)
  convert h using 1
  ext y
  simp [InnerProductSpace.toDual_apply_apply]

theorem gradient_half_norm_sq (x : E) : gradient (fun y : E => 1 / 2 * ‖y‖ ^ 2) x = x :=
  (hasGradientAt_half_norm_sq x).gradient

/-- `x ↦ ½‖x‖²` belongs to `F_PL` for every `0 < q ≤ 1`. -/
theorem FPL_half_norm_sq {q : ℝ} (hq1 : q ≤ 1) : FPL q (fun y : E => 1 / 2 * ‖y‖ ^ 2) where
  diff x := (hasGradientAt_half_norm_sq x).differentiableAt
  smooth x y := by rw [gradient_half_norm_sq, gradient_half_norm_sq]
  nonneg x := by positivity
  inf_zero ε hε := ⟨0, by simpa using hε⟩
  pl x := by
    rw [gradient_half_norm_sq]
    nlinarith [sq_nonneg ‖x‖]

end Quadratic

/-- **Item 3.** `(γ − 1)²` is a one-step ratio in every dimension `d ≥ 1`
(witness `f(x) = ½‖x‖²`, `x₀ = e₁`). -/
theorem sq_mem_rhoSetD {q : ℝ} (hq1 : q ≤ 1) (γ : ℝ) {d : ℕ} (hd : 1 ≤ d) :
    (γ - 1) ^ 2 ∈ rhoSetD d q γ := by
  refine ⟨fun y => 1 / 2 * ‖y‖ ^ 2, FPL_half_norm_sq hq1,
    EuclideanSpace.single (⟨0, hd⟩ : Fin d) (1 : ℝ), ?_, ?_⟩
  · simp
  · rw [gradient_half_norm_sq]
    have e : EuclideanSpace.single (⟨0, hd⟩ : Fin d) (1 : ℝ)
        - γ • EuclideanSpace.single (⟨0, hd⟩ : Fin d) (1 : ℝ)
        = (1 - γ) • EuclideanSpace.single (⟨0, hd⟩ : Fin d) (1 : ℝ) := by
      rw [sub_smul, one_smul]
    simp only [e, norm_smul, PiLp.norm_single, norm_one, mul_one, Real.norm_eq_abs]
    rw [sq_abs]
    field_simp
    ring

/-! ## The trivial lifting -/

section Lift

open ContinuousLinearMap

variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F] [CompleteSpace F]

/-- The coisometry `P = Jᵀ : F → E` attached to a linear isometry `J : E → F`. -/
noncomputable abbrev coiso (J : E →ₗᵢ[ℝ] F) : F →L[ℝ] E := adjoint J.toContinuousLinearMap

theorem coiso_apply_isometry (J : E →ₗᵢ[ℝ] F) (x : E) : coiso J (J x) = x := by
  have h : adjoint J.toContinuousLinearMap ∘L J.toContinuousLinearMap = 1 :=
    (norm_map_iff_adjoint_comp_self _).mp J.norm_map
  exact congrArg (fun T : E →L[ℝ] E => T x) h

theorem norm_coiso_apply_le (J : E →ₗᵢ[ℝ] F) (y : F) : ‖coiso J y‖ ≤ ‖y‖ := by
  have h1 : ‖coiso J‖ ≤ 1 := by
    rw [coiso, LinearIsometryEquiv.norm_map]; exact J.norm_toContinuousLinearMap_le
  calc ‖coiso J y‖ ≤ ‖coiso J‖ * ‖y‖ := (coiso J).le_opNorm y
    _ ≤ 1 * ‖y‖ := mul_le_mul_of_nonneg_right h1 (norm_nonneg _)
    _ = ‖y‖ := one_mul _

/-- `∇(f ∘ P)(x) = J ∇f(P x)` for `P = Jᵀ`. -/
theorem hasGradientAt_comp_coiso (J : E →ₗᵢ[ℝ] F) {f : E → ℝ} (hf : Differentiable ℝ f) (x : F) :
    HasGradientAt (fun y => f (coiso J y)) (J (gradient f (coiso J x))) x := by
  have h := (hf (coiso J x)).hasGradientAt
  rw [hasGradientAt_iff_hasFDerivAt] at h ⊢
  have h2 := h.comp x (coiso J).hasFDerivAt
  have e : (InnerProductSpace.toDual ℝ F) (J (gradient f (coiso J x)))
      = (InnerProductSpace.toDual ℝ E) (gradient f (coiso J x)) ∘L coiso J := by
    ext y
    exact (adjoint_inner_right J.toContinuousLinearMap _ _).symm
  rw [e]
  exact h2

theorem gradient_comp_coiso (J : E →ₗᵢ[ℝ] F) {f : E → ℝ} (hf : Differentiable ℝ f) (x : F) :
    gradient (fun y => f (coiso J y)) x = J (gradient f (coiso J x)) :=
  (hasGradientAt_comp_coiso J hf x).gradient

/-- The lifting `F := f ∘ P` of `f ∈ F_PL(E)` along a coisometry `P = Jᵀ : F → E` is in
`F_PL(F)`. -/
theorem FPL.comp_coiso {q : ℝ} (J : E →ₗᵢ[ℝ] F) {f : E → ℝ} (hf : FPL q f) :
    FPL q (fun y => f (coiso J y)) where
  diff x := (hasGradientAt_comp_coiso J hf.diff x).differentiableAt
  smooth x y := by
    rw [gradient_comp_coiso J hf.diff, gradient_comp_coiso J hf.diff, ← map_sub, J.norm_map]
    refine (hf.smooth _ _).trans ?_
    rw [← map_sub]
    exact norm_coiso_apply_le J _
  nonneg x := hf.nonneg _
  inf_zero ε hε := by
    obtain ⟨x, hx⟩ := hf.inf_zero ε hε
    exact ⟨J x, by simpa only [coiso_apply_isometry] using hx⟩
  pl x := by
    rw [gradient_comp_coiso J hf.diff, J.norm_map]
    exact hf.pl _

/-- The gradient step commutes with the lifting. -/
theorem step_comp_coiso (J : E →ₗᵢ[ℝ] F) {f : E → ℝ} (hf : Differentiable ℝ f) (γ : ℝ) (x₀ : E) :
    (fun y => f (coiso J y)) (J x₀ - γ • gradient (fun y => f (coiso J y)) (J x₀))
      = f (x₀ - γ • gradient f x₀) := by
  rw [gradient_comp_coiso J hf, coiso_apply_isometry]
  show f (coiso J (J x₀ - γ • J (gradient f x₀))) = _
  rw [← map_smul, ← map_sub, coiso_apply_isometry]

end Lift

/-- For `d ≥ 2` there is a linear isometry `ℝ² → ℝ^d` (inclusion of the first two coordinates). -/
theorem exists_linearIsometry_E2 {d : ℕ} (hd : 2 ≤ d) :
    Nonempty (E2 →ₗᵢ[ℝ] EuclideanSpace ℝ (Fin d)) := by
  let b := EuclideanSpace.basisFun (Fin 2) ℝ
  let v : Fin 2 → EuclideanSpace ℝ (Fin d) :=
    fun i => EuclideanSpace.single (Fin.castLE hd i) (1 : ℝ)
  have hv : Orthonormal ℝ v :=
    (EuclideanSpace.orthonormal_single (𝕜 := ℝ) (ι := Fin d)).comp _ (Fin.castLE_injective hd)
  have hb : Orthonormal ℝ b.toBasis := by
    rw [OrthonormalBasis.coe_toBasis]; exact b.orthonormal
  refine ⟨(b.toBasis.constr ℝ v).isometryOfOrthonormal hb ?_⟩
  have e : (b.toBasis.constr ℝ v) ∘ b.toBasis = v := by
    funext i; simp
  rw [e]; exact hv

/-- **Item 4.** The trivial lifting: every planar one-step ratio is a one-step ratio in every
dimension `d ≥ 2`. -/
theorem rhoSetD_two_subset {q γ : ℝ} {d : ℕ} (hd : 2 ≤ d) :
    rhoSetD 2 q γ ⊆ rhoSetD d q γ := by
  rintro r ⟨f, hf, x₀, hx, rfl⟩
  obtain ⟨J⟩ := exists_linearIsometry_E2 hd
  refine ⟨fun y => f (coiso J y), hf.comp_coiso J, J x₀, ?_, ?_⟩
  · simpa only [coiso_apply_isometry] using hx
  · rw [step_comp_coiso J hf.diff]
    simp only [coiso_apply_isometry]

/-- **Item 5.** From L4: every `R(γ, q, L)`, `L ∈ [0, 1/q̃]`, is a one-step ratio in every
dimension `d ≥ 2`. -/
theorem Rratio_mem_rhoSetD {q γ : ℝ} (hq1 : q ≤ 1) (h4 : L4Statement q γ) {d : ℕ} (hd : 2 ≤ d)
    {L : ℝ} (hL : L ∈ Icc 0 (1 / qt q)) : Rratio q γ L ∈ rhoSetD d q γ := by
  rcases hL.1.eq_or_lt with h | h
  · subst h
    rw [Rratio_zero]
    exact sq_mem_rhoSetD hq1 γ (by omega)
  · rw [Rratio_of_ne q γ h.ne']
    obtain ⟨f, hf, x₀, hx, he⟩ := h4 L h hL.2
    exact rhoSetD_two_subset hd ⟨f, hf, x₀, hx, he.symm⟩

/-! ## The main theorem, conditional on L1, L3, L4 -/

/-- **Theorem MAIN, Part (I)** (paper/main.tex l.134–152), conditional on the three statements
`L1Statement`, `L3Statement`, `L4Statement` of `Defs.lean`. -/
theorem main_of_statements {q γ : ℝ} (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hγ2 : γ < 2 - q)
    (h1 : L1Statement q) (h3 : L3Statement q γ) (h4 : L4Statement q γ) :
    IsLUB (rhoSet q γ) (Phi q γ) ∧ rho q γ = Phi q γ ∧
    (∀ d : ℕ, 2 ≤ d → IsLUB (rhoSetD d q γ) (Phi q γ) ∧ rhoD d q γ = Phi q γ) ∧
    IsLUB (Rratio q γ '' Icc 0 (1 / qt q)) (Phi q γ) ∧
    (∀ (d : ℕ) (f : EuclideanSpace ℝ (Fin d) → ℝ), FPL q f → ∀ x₀, 0 < f x₀ →
        f (x₀ - γ • gradient f x₀) / f x₀ ≤ Phi q γ) ∧
    Phi q γ ≤ 1 := by
  have hqt := qt_pos hq0 hq1
  have h0mem : (0 : ℝ) ∈ Icc 0 (1 / qt q) := ⟨le_rfl, by positivity⟩
  have hS_ne : (Rratio q γ '' Icc 0 (1 / qt q)).Nonempty := ⟨_, mem_image_of_mem _ h0mem⟩
  have hsub : ∀ d, 2 ≤ d → Rratio q γ '' Icc 0 (1 / qt q) ⊆ rhoSetD d q γ := by
    rintro d hd _ ⟨L, hL, rfl⟩
    exact Rratio_mem_rhoSetD hq1.le h4 hd hL
  have hDsub : ∀ d, 1 ≤ d → rhoSetD d q γ ⊆ rhoSet q γ := fun d hd r hr => ⟨d, hd, hr⟩
  have hSsub : Rratio q γ '' Icc 0 (1 / qt q) ⊆ rhoSet q γ :=
    (hsub 2 le_rfl).trans (hDsub 2 one_le_two)
  have hle1 : ∀ r ∈ rhoSet q γ, r ≤ 1 :=
    ratio_le_one_of_L1 hq0 hq1 (by linarith) (by linarith) h1
  have hSbdd : BddAbove (Rratio q γ '' Icc 0 (1 / qt q)) := ⟨1, fun r hr => hle1 r (hSsub hr)⟩
  have hLUB_S : IsLUB (Rratio q γ '' Icc 0 (1 / qt q)) (Phi q γ) := isLUB_csSup hS_ne hSbdd
  have hstep : ∀ (d : ℕ) (f : EuclideanSpace ℝ (Fin d) → ℝ), FPL q f → ∀ x₀, 0 < f x₀ →
      f (x₀ - γ • gradient f x₀) / f x₀ ≤ Phi q γ := by
    intro d f hf x₀ hx
    obtain ⟨L, hL, hrL⟩ := step_ratio_le_Rratio hq0 hq1 h1 h3 d f hf x₀ hx
    exact hrL.trans (hLUB_S.1 (mem_image_of_mem _ hL))
  have hub : ∀ r ∈ rhoSet q γ, r ≤ Phi q γ := by
    intro r hr
    obtain ⟨L, hL, hrL⟩ := ratio_le_Rratio hq0 hq1 h1 h3 r hr
    exact hrL.trans (hLUB_S.1 (mem_image_of_mem _ hL))
  have hLUB : IsLUB (rhoSet q γ) (Phi q γ) :=
    ⟨hub, fun b hb => hLUB_S.2 fun r hr => hb (hSsub hr)⟩
  have hLUB_D : ∀ d, 2 ≤ d → IsLUB (rhoSetD d q γ) (Phi q γ) := fun d hd =>
    ⟨fun r hr => hub r (hDsub d (by omega) hr), fun b hb => hLUB_S.2 fun r hr => hb (hsub d hd hr)⟩
  refine ⟨hLUB, hLUB.csSup_eq (hS_ne.mono hSsub), fun d hd => ⟨hLUB_D d hd, ?_⟩, hLUB_S, hstep,
    hLUB.2 hle1⟩
  exact (hLUB_D d hd).csSup_eq (hS_ne.mono (hsub d hd))

end PLRate

#print axioms PLRate.ratio_le_one_of_L1
#print axioms PLRate.ratio_le_Rratio
#print axioms PLRate.sq_mem_rhoSetD
#print axioms PLRate.rhoSetD_two_subset
#print axioms PLRate.Rratio_mem_rhoSetD
#print axioms PLRate.main_of_statements
