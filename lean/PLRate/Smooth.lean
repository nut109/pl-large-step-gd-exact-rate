/-
Smoothness facts for `f ∈ F_PL` on a real Hilbert space, phrased with `f` and `∇f` only
(paper/main.tex, proof of Theorem L1, Part (1) (⇒) and Step 2.2, l.305–341).

* `FPL.descent_upper`, `FPL.descent_lower`: the two-sided descent lemma
  `|f(x+v) − f(x) − ⟨∇f(x), v⟩| ≤ ½‖v‖²`.
* `FPL.moreau`, `FPL.psi_nonneg`, `FPL.dual_pl`: Theorem L1(1)(ii)–(iv) at the points `u(x)`.
* `FPL.two_point`: convexity of `ψ̃ = ψ + ¼‖·‖²` at `u(x')` with subgradient `x' − ½u(x')`,
  tested at `u(x)` (equivalently: co-coercivity of `φ = ½‖·‖² − f`, `∇φ = u`).
* `FPL.mono`: monotonicity of `∂ψ̃` at two points `u(x)`, `u(x')`.
* `FPL.exists_prox`, `FPL.prox_unique`: existence and uniqueness of the proximal point.
* `FPL.jopt`: optimality of the proximal point for `J(v) = ψ(v) + (1/2τ)‖v − u‖²`, tested at
  every `u(y)`.

No Moreau envelope, conjugate, subdifferential or proximal map is constructed.
-/
import Mathlib
import PLRate.StepFacts

namespace PLRate

open InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
variable {q : ℝ} {f : E → ℝ}

/-! ## The descent lemma -/

/-- Derivative of `f` along the line `s ↦ x + s v`. -/
theorem FPL.hasDerivAt_line (hf : FPL q f) (x v : E) (t : ℝ) :
    HasDerivAt (fun s : ℝ => f (x + s • v)) (inner ℝ (gradient f (x + t • v)) v) t := by
  have h1 : HasFDerivAt f (toDual ℝ E (gradient f (x + t • v))) (x + t • v) :=
    (hf.diff _).hasGradientAt.hasFDerivAt
  have h2 : HasDerivAt (fun s : ℝ => x + s • v) v t := by
    simpa using ((hasDerivAt_id t).smul_const v).const_add x
  exact h1.comp_hasDerivAt t h2

/-- `|⟨∇f(x + t v) − ∇f(x), v⟩| ≤ t ‖v‖²` for `t ≥ 0`. -/
theorem FPL.inner_grad_diff_le (hf : FPL q f) (x v : E) {t : ℝ} (ht : 0 ≤ t) :
    |inner ℝ (gradient f (x + t • v)) v - inner ℝ (gradient f x) v| ≤ t * ‖v‖ ^ 2 := by
  rw [← inner_sub_left]
  calc |inner ℝ (gradient f (x + t • v) - gradient f x) v|
      ≤ ‖gradient f (x + t • v) - gradient f x‖ * ‖v‖ := abs_real_inner_le_norm _ _
    _ ≤ ‖(x + t • v) - x‖ * ‖v‖ :=
        mul_le_mul_of_nonneg_right (hf.smooth _ _) (norm_nonneg _)
    _ = t * ‖v‖ ^ 2 := by
        rw [add_sub_cancel_left, norm_smul, Real.norm_of_nonneg ht]; ring

/-- Descent lemma, upper half: `f(x + v) ≤ f(x) + ⟨∇f(x), v⟩ + ½‖v‖²`. -/
theorem FPL.descent_upper (hf : FPL q f) (x v : E) :
    f (x + v) ≤ f x + inner ℝ (gradient f x) v + 1 / 2 * ‖v‖ ^ 2 := by
  let H : ℝ → ℝ := fun t =>
    f x + t * inner ℝ (gradient f x) v + 1 / 2 * (t * t) * ‖v‖ ^ 2 - f (x + t • v)
  have hd : ∀ t, HasDerivAt H
      (inner ℝ (gradient f x) v + t * ‖v‖ ^ 2 - inner ℝ (gradient f (x + t • v)) v) t := by
    intro t
    have h1 : HasDerivAt (fun t : ℝ => t * inner ℝ (gradient f x) v)
        (1 * inner ℝ (gradient f x) v) t := (hasDerivAt_id' t).mul_const _
    have h2 : HasDerivAt (fun t : ℝ => 1 / 2 * (t * t) * ‖v‖ ^ 2)
        (1 / 2 * (1 * t + t * 1) * ‖v‖ ^ 2) t :=
      (((hasDerivAt_id' t).mul (hasDerivAt_id' t)).const_mul _).mul_const _
    have h4 := (((hasDerivAt_const t (f x)).add h1).add h2).sub (hf.hasDerivAt_line x v t)
    exact h4.congr_deriv (by ring)
  have hcont : Continuous H := continuous_iff_continuousAt.2 fun t => (hd t).continuousAt
  have hdiff : Differentiable ℝ H := fun t => (hd t).differentiableAt
  have hm : MonotoneOn H (Set.Ici 0) :=
    monotoneOn_of_deriv_nonneg (convex_Ici 0) hcont.continuousOn hdiff.differentiableOn
      (fun t ht => by
        rw [interior_Ici] at ht
        rw [(hd t).deriv]
        have h5 := (le_abs_self _).trans (hf.inner_grad_diff_le x v (le_of_lt ht))
        linarith)
  have h6 := hm Set.self_mem_Ici (Set.mem_Ici.2 zero_le_one) zero_le_one
  simp only [H, zero_smul, add_zero, zero_mul, mul_zero, one_smul, one_mul, mul_one] at h6
  linarith

/-- Descent lemma, lower half: `f(x) + ⟨∇f(x), v⟩ − ½‖v‖² ≤ f(x + v)`. -/
theorem FPL.descent_lower (hf : FPL q f) (x v : E) :
    f x + inner ℝ (gradient f x) v - 1 / 2 * ‖v‖ ^ 2 ≤ f (x + v) := by
  let H : ℝ → ℝ := fun t =>
    f (x + t • v) - (f x + t * inner ℝ (gradient f x) v - 1 / 2 * (t * t) * ‖v‖ ^ 2)
  have hd : ∀ t, HasDerivAt H
      (inner ℝ (gradient f (x + t • v)) v - (inner ℝ (gradient f x) v - t * ‖v‖ ^ 2)) t := by
    intro t
    have h1 : HasDerivAt (fun t : ℝ => t * inner ℝ (gradient f x) v)
        (1 * inner ℝ (gradient f x) v) t := (hasDerivAt_id' t).mul_const _
    have h2 : HasDerivAt (fun t : ℝ => 1 / 2 * (t * t) * ‖v‖ ^ 2)
        (1 / 2 * (1 * t + t * 1) * ‖v‖ ^ 2) t :=
      (((hasDerivAt_id' t).mul (hasDerivAt_id' t)).const_mul _).mul_const _
    have h4 := (hf.hasDerivAt_line x v t).sub (((hasDerivAt_const t (f x)).add h1).sub h2)
    exact h4.congr_deriv (by ring)
  have hcont : Continuous H := continuous_iff_continuousAt.2 fun t => (hd t).continuousAt
  have hdiff : Differentiable ℝ H := fun t => (hd t).differentiableAt
  have hm : MonotoneOn H (Set.Ici 0) :=
    monotoneOn_of_deriv_nonneg (convex_Ici 0) hcont.continuousOn hdiff.differentiableOn
      (fun t ht => by
        rw [interior_Ici] at ht
        rw [(hd t).deriv]
        have h5 := (neg_abs_le _).trans' (neg_le_neg (hf.inner_grad_diff_le x v (le_of_lt ht)))
        linarith)
  have h6 := hm Set.self_mem_Ici (Set.mem_Ici.2 zero_le_one) zero_le_one
  simp only [H, zero_smul, add_zero, zero_mul, mul_zero, one_smul, one_mul, mul_one] at h6
  linarith

/-! ## Theorem L1(1)(ii)–(iv) at the points `u(x)` -/

/-- `f(y) ≤ ψ(u(x)) + ½‖y − u(x)‖²`. -/
theorem FPL.moreau (hf : FPL q f) (x y : E) :
    f y ≤ Psi f x + 1 / 2 * ‖y - Umap f x‖ ^ 2 := by
  have h := hf.descent_upper x (y - x)
  rw [add_sub_cancel] at h
  have e : y - Umap f x = (y - x) + gradient f x := by simp only [Umap]; abel
  rw [e, norm_add_sq_real, Psi]
  have := real_inner_comm (gradient f x) (y - x)
  linarith

/-- `ψ(u(x)) ≥ 0`. -/
theorem FPL.psi_nonneg (hf : FPL q f) (x : E) : 0 ≤ Psi f x := by
  have h := hf.moreau x (Umap f x)
  have h0 := hf.nonneg (Umap f x)
  simp only [sub_self, norm_zero] at h
  linarith

/-- `‖∇f(x)‖² ≥ 2 q̃ ψ(u(x))`. -/
theorem FPL.dual_pl (hq1 : q < 1) (hf : FPL q f) (x : E) :
    2 * qt q * Psi f x ≤ ‖gradient f x‖ ^ 2 := by
  have h := hf.pl x
  have h1 : 0 < 1 - q := by linarith
  have e : 2 * qt q * Psi f x = (2 * q * f x - q * ‖gradient f x‖ ^ 2) / (1 - q) := by
    simp only [qt, Psi]; field_simp
  rw [e, div_le_iff₀ h1]
  nlinarith

/-! ## Convexity and monotonicity of `ψ̃` on the range of `u` -/

/-- Convexity of `ψ̃` at `u(x')` with subgradient `x' − ½u(x')`, tested at `u(x)`. -/
theorem FPL.two_point (hf : FPL q f) (x x' : E) :
    Psi f x' + 1 / 4 * ‖Umap f x'‖ ^ 2 +
        inner ℝ (x' - (1 / 2 : ℝ) • Umap f x') (Umap f x - Umap f x') ≤
      Psi f x + 1 / 4 * ‖Umap f x‖ ^ 2 := by
  -- test point `y = x' − ½(u(x') − u(x))`
  have hA := hf.descent_upper x
    ((x' + (-(1 / 2 : ℝ)) • (Umap f x' - Umap f x)) - x)
  have hB := hf.descent_lower x' ((-(1 / 2 : ℝ)) • (Umap f x' - Umap f x))
  rw [add_sub_cancel] at hA
  have hAB := hB.trans hA
  simp only [Umap, Psi] at hAB ⊢
  generalize gradient f x = p at hAB ⊢
  generalize gradient f x' = p' at hAB ⊢
  generalize f x = a at hAB ⊢
  generalize f x' = a' at hAB ⊢
  simp only [← real_inner_self_eq_norm_sq, inner_sub_left, inner_sub_right, inner_add_left,
    inner_add_right, real_inner_smul_left, real_inner_smul_right] at hAB ⊢
  have c1 := real_inner_comm x x'
  have c2 := real_inner_comm x p
  have c3 := real_inner_comm x p'
  have c4 := real_inner_comm x' p
  have c5 := real_inner_comm x' p'
  have c6 := real_inner_comm p p'
  linarith

/-- Monotonicity of `∂ψ̃` between `u(x)` and `u(x')`:
`⟨∇f(x) − ∇f(x'), u(x) − u(x')⟩ + ½‖u(x) − u(x')‖² ≥ 0`. -/
theorem FPL.mono (hf : FPL q f) (x x' : E) :
    0 ≤ inner ℝ (gradient f x - gradient f x') (Umap f x - Umap f x') +
      1 / 2 * ‖Umap f x - Umap f x'‖ ^ 2 := by
  have h := hf.smooth x x'
  have h2 : ‖gradient f x - gradient f x'‖ ^ 2 ≤ ‖x - x'‖ ^ 2 :=
    pow_le_pow_left₀ (norm_nonneg _) h 2
  have e : Umap f x - Umap f x' = (x - x') - (gradient f x - gradient f x') := by
    simp only [Umap]; abel
  rw [e]
  generalize gradient f x - gradient f x' = d at h2 ⊢
  generalize x - x' = w at h2 ⊢
  simp only [← real_inner_self_eq_norm_sq, inner_sub_left, inner_sub_right] at h2 ⊢
  have c1 := real_inner_comm d w
  linarith

/-! ## The proximal point -/

/-- Existence of the proximal point: `u(x) + τ ∇f(x) = z` has a solution for `0 < τ ≤ 1`. -/
theorem FPL.exists_prox (hf : FPL q f) (z : E) (τ : ℝ) (hτ0 : 0 < τ) (hτ1 : τ ≤ 1) :
    ∃ x, Umap f x + τ • gradient f x = z := by
  have h1 : 0 ≤ 1 - τ := by linarith
  let K : NNReal := ⟨1 - τ, h1⟩
  let T : E → E := fun x => z + (1 - τ) • gradient f x
  have hT : ContractingWith K T := by
    refine ⟨?_, LipschitzWith.of_dist_le_mul fun x y => ?_⟩
    · rw [← NNReal.coe_lt_coe]
      change 1 - τ < 1
      linarith
    · change dist (z + (1 - τ) • gradient f x) (z + (1 - τ) • gradient f y) ≤
        (1 - τ) * dist x y
      rw [dist_add_left, dist_eq_norm, dist_eq_norm, ← smul_sub, norm_smul,
        Real.norm_of_nonneg h1]
      exact mul_le_mul_of_nonneg_left (hf.smooth x y) h1
  refine ⟨ContractingWith.fixedPoint T hT, ?_⟩
  have hfix : T (ContractingWith.fixedPoint T hT) = ContractingWith.fixedPoint T hT :=
    hT.fixedPoint_isFixedPt
  generalize ContractingWith.fixedPoint T hT = x at hfix
  change z + (1 - τ) • gradient f x = x at hfix
  simp only [Umap]
  rw [sub_smul, one_smul] at hfix
  have hz : z = x - (gradient f x - τ • gradient f x) := eq_sub_of_add_eq hfix
  rw [hz]
  abel

/-- Uniqueness of the proximal point. -/
theorem FPL.prox_unique (hf : FPL q f) {x y : E} {τ : ℝ} (hτ0 : 0 < τ) (hτ1 : τ ≤ 1)
    (h : Umap f x + τ • gradient f x = Umap f y + τ • gradient f y) : x = y := by
  have h1 : 0 ≤ 1 - τ := by linarith
  have e : x - y = (1 - τ) • (gradient f x - gradient f y) := by
    have h' : (Umap f x + τ • gradient f x) - (Umap f y + τ • gradient f y) = 0 := by
      rw [h, sub_self]
    simp only [Umap] at h'
    rw [sub_smul, one_smul, smul_sub, ← sub_eq_zero, ← h']
    abel
  have hn : ‖x - y‖ ≤ (1 - τ) * ‖x - y‖ := by
    calc ‖x - y‖ = (1 - τ) * ‖gradient f x - gradient f y‖ := by
          conv_lhs => rw [e]
          rw [norm_smul, Real.norm_of_nonneg h1]
      _ ≤ (1 - τ) * ‖x - y‖ := mul_le_mul_of_nonneg_left (hf.smooth x y) h1
  have hn0 : ‖x - y‖ ≤ 0 := by nlinarith [norm_nonneg (x - y)]
  exact sub_eq_zero.1 (norm_le_zero_iff.1 hn0)

/-- Optimality of the proximal point `v = u(x⁺)`, `u(x⁺) + τ ∇f(x⁺) = u`, for
`J(w) = ψ(w) + (1/2τ)‖w − u‖²`, tested at every `w = u(y)`, with the strong-convexity gain. -/
theorem FPL.jopt (hf : FPL q f) {xp u : E} {τ : ℝ} (hτ0 : 0 < τ)
    (hprox : Umap f xp + τ • gradient f xp = u) (y : E) :
    Psi f xp + 1 / (2 * τ) * ‖Umap f xp - u‖ ^ 2 +
        (1 / (2 * τ) - 1 / 4) * ‖Umap f y - Umap f xp‖ ^ 2 ≤
      Psi f y + 1 / (2 * τ) * ‖Umap f y - u‖ ^ 2 := by
  have h := hf.two_point y xp
  have e0 : xp - (1 / 2 : ℝ) • Umap f xp = gradient f xp + (1 / 2 : ℝ) • Umap f xp := by
    simp only [Umap]; module
  have hg : gradient f xp = (1 / τ) • (u - Umap f xp) := by
    rw [← hprox, add_sub_cancel_left, smul_smul, one_div, inv_mul_cancel₀ hτ0.ne', one_smul]
  rw [e0, hg] at h
  generalize Umap f xp = v at h ⊢
  generalize Umap f y = w at h ⊢
  generalize Psi f xp = a at h ⊢
  generalize Psi f y = b at h ⊢
  have e1 : ‖v - u‖ ^ 2 = ‖u - v‖ ^ 2 := by rw [norm_sub_rev]
  have e2 : ‖w - u‖ ^ 2 = ‖(w - v) - (u - v)‖ ^ 2 := by congr 2; abel
  have e3 : ‖w‖ ^ 2 = ‖(w - v) + v‖ ^ 2 := by congr 2; abel
  rw [e1, e2]
  rw [e3] at h
  generalize w - v = s at h ⊢
  generalize u - v = d at h ⊢
  simp only [← real_inner_self_eq_norm_sq, inner_sub_left, inner_sub_right, inner_add_left,
    inner_add_right, real_inner_smul_left] at h ⊢
  have c1 := real_inner_comm s d
  have c2 := real_inner_comm s v
  have e4 : 1 / (2 * τ) = 1 / 2 * (1 / τ) := by field_simp
  rw [e4]
  rw [c1] at h ⊢
  linarith

end PLRate
