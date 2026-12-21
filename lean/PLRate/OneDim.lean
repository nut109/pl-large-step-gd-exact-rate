/-
Exactness in dimension d = 1 (paper, Proposition `prop:1d-exact`).

For every q ∈ (0,1), γ ∈ (0,2) and every differentiable `f : ℝ → ℝ` with 1-Lipschitz
derivative, `f ≥ 0` and the q-PL inequality `f'(x)² ≥ 2 q f(x)`, one gradient step
`x₁ = x₀ − γ f'(x₀)` satisfies
    f(x₁) ≤ max{1 − γ q, γ − 1}² · f(x₀),
and the bound is attained by a one-dimensional quadratic.

Everything here is proved from scratch (no hypotheses beyond the class definition).
-/
import Mathlib

namespace PLRate

/-- One-dimensional class: `f` differentiable, `f'` 1-Lipschitz, `f ≥ 0`, and the q-PL
inequality `f'(x)² ≥ 2 q f(x)`.  (The paper's class additionally has `inf f = 0`; only
`f ≥ 0` is needed for the upper bound, so this is a slightly more general statement.) -/
structure PL1 (q : ℝ) (f : ℝ → ℝ) : Prop where
  diff : Differentiable ℝ f
  smooth : ∀ x y, |deriv f x - deriv f y| ≤ |x - y|
  nonneg : ∀ x, 0 ≤ f x
  pl : ∀ x, 2 * q * f x ≤ deriv f x ^ 2

/-- The derivative of a function of the class is continuous (it is 1-Lipschitz). -/
theorem PL1.continuous_deriv {q : ℝ} {f : ℝ → ℝ} (hf : PL1 q f) : Continuous (deriv f) := by
  have h : LipschitzWith 1 (deriv f) := LipschitzWith.of_dist_le_mul (fun x y => by
    simpa [Real.dist_eq] using hf.smooth x y)
  exact h.continuous

/-- One-dimensional descent lemma: `f(y) ≤ f(x) + f'(x)(y−x) + ½ (y−x)²`. -/
theorem PL1.descent {q : ℝ} {f : ℝ → ℝ} (hf : PL1 q f) (x y : ℝ) :
    f y ≤ f x + deriv f x * (y - x) + 1 / 2 * (y - x) ^ 2 := by
  let h : ℝ → ℝ := fun t => f x + deriv f x * (t - x) + 1 / 2 * ((t - x) * (t - x)) - f t
  have hd : ∀ t, HasDerivAt h (deriv f x + (t - x) - deriv f t) t := by
    intro t
    have h1 : HasDerivAt (fun t : ℝ => t - x) 1 t := (hasDerivAt_id t).sub_const x
    have h2 : HasDerivAt (fun t : ℝ => deriv f x * (t - x)) (deriv f x * 1) t :=
      h1.const_mul _
    have h3 : HasDerivAt (fun t : ℝ => 1 / 2 * ((t - x) * (t - x)))
        (1 / 2 * (1 * (t - x) + (t - x) * 1)) t := (h1.mul h1).const_mul _
    have h4 : HasDerivAt h
        (0 + deriv f x * 1 + 1 / 2 * (1 * (t - x) + (t - x) * 1) - deriv f t) t :=
      (((hasDerivAt_const t (f x)).add h2).add h3).sub (hf.diff t).hasDerivAt
    exact h4.congr_deriv (by ring)
  have hcont : Continuous h := continuous_iff_continuousAt.2 fun t => (hd t).continuousAt
  have hdiff : Differentiable ℝ h := fun t => (hd t).differentiableAt
  have hx : h x = 0 := by simp [h]
  have key : 0 ≤ h y := by
    rcases le_total x y with hxy | hxy
    · have hm : MonotoneOn h (Set.Ici x) :=
        monotoneOn_of_deriv_nonneg (convex_Ici x) hcont.continuousOn hdiff.differentiableOn
          (fun t ht => by
            rw [interior_Ici] at ht
            rw [(hd t).deriv]
            have h5 := (le_abs_self _).trans (hf.smooth t x)
            rw [abs_of_pos (sub_pos.2 ht)] at h5
            linarith)
      have h6 := hm Set.self_mem_Ici (Set.mem_Ici.2 hxy) hxy
      linarith
    · have hm : AntitoneOn h (Set.Iic x) :=
        antitoneOn_of_deriv_nonpos (convex_Iic x) hcont.continuousOn hdiff.differentiableOn
          (fun t ht => by
            rw [interior_Iic] at ht
            rw [(hd t).deriv]
            have h5 := (le_abs_self _).trans (hf.smooth x t)
            rw [abs_of_pos (sub_pos.2 ht)] at h5
            linarith)
      have h6 := hm (Set.mem_Iic.2 hxy) Set.self_mem_Iic hxy
      linarith
  have hy : h y = f x + deriv f x * (y - x) + 1 / 2 * (y - x) ^ 2 - f y := by
    simp only [h]; ring
  linarith

/-- At a zero of `f` (a global minimiser) the derivative vanishes. -/
theorem PL1.deriv_eq_zero_of_eq_zero {q : ℝ} {f : ℝ → ℝ} (hf : PL1 q f) {x : ℝ}
    (hx : f x = 0) : deriv f x = 0 := by
  have hmin : IsLocalMin f x :=
    Filter.Eventually.of_forall fun y => by rw [hx]; exact hf.nonneg y
  exact hmin.deriv_eq_zero

/-- Upper bound of Proposition 1d-exact: one gradient step with stepsize γ ∈ (0,2). -/
theorem one_dim_upper {q γ : ℝ} (hq0 : 0 < q) (hq1 : q < 1) (hγ0 : 0 < γ) (hγ2 : γ < 2)
    {f : ℝ → ℝ} (hf : PL1 q f) (x₀ : ℝ) :
    f (x₀ - γ * deriv f x₀) ≤ (max (1 - γ * q) (γ - 1)) ^ 2 * f x₀ := by
  have hmax1 : 1 - γ * q ≤ max (1 - γ * q) (γ - 1) := le_max_left _ _
  have hmax2 : γ - 1 ≤ max (1 - γ * q) (γ - 1) := le_max_right _ _
  generalize max (1 - γ * q) (γ - 1) = M at hmax1 hmax2 ⊢
  have hpl : 2 * q * f x₀ ≤ deriv f x₀ ^ 2 := hf.pl x₀
  have hdes0 := hf.descent x₀ (x₀ - deriv f x₀)
  have hnn0 := hf.nonneg (x₀ - deriv f x₀)
  have hzero : f x₀ = 0 → deriv f x₀ = 0 := fun h => hf.deriv_eq_zero_of_eq_zero h
  have hsm0 : ∀ y, |deriv f x₀ - deriv f y| ≤ |x₀ - y| := hf.smooth x₀
  generalize deriv f x₀ = g at hpl hdes0 hnn0 hzero hsm0 ⊢
  -- `g² ≤ 2 f(x₀)` from the descent lemma with unit step
  have hg2 : g ^ 2 ≤ 2 * f x₀ := by nlinarith
  -- trivial case `f x₀ = 0`
  rcases (hf.nonneg x₀).eq_or_lt with h0 | hpos
  · rw [hzero h0.symm, mul_zero, sub_zero, ← h0, mul_zero]
  have hgne : g ≠ 0 := by
    intro h
    rw [h] at hpl
    nlinarith
  have hgpos : 0 < |g| := abs_pos.2 hgne
  by_cases hz : ∃ s ∈ Set.Icc (0 : ℝ) γ, f (x₀ - s * g) = 0
  · -- Case 1: `f` has a zero `x* = x₀ − s g` on the segment between `x₁` and `x₀`
    obtain ⟨s, ⟨hs0, hsγ⟩, hfs⟩ := hz
    have hd0 := hf.deriv_eq_zero_of_eq_zero hfs
    have hsm := hsm0 (x₀ - s * g)
    rw [hd0, sub_zero, show x₀ - (x₀ - s * g) = s * g by ring, abs_mul, abs_of_nonneg hs0]
      at hsm
    -- `|g| ≤ s |g|`, hence `1 ≤ s ≤ γ`
    have hs1 : 1 ≤ s := by
      by_contra h
      push Not at h
      nlinarith
    have hdes := hf.descent (x₀ - s * g) (x₀ - γ * g)
    rw [hfs, hd0] at hdes
    have hA : f (x₀ - γ * g) ≤ 1 / 2 * ((γ - s) ^ 2 * g ^ 2) := by
      calc f (x₀ - γ * g)
          ≤ 0 + 0 * (x₀ - γ * g - (x₀ - s * g)) + 1 / 2 * (x₀ - γ * g - (x₀ - s * g)) ^ 2 :=
            hdes
        _ = 1 / 2 * ((γ - s) ^ 2 * g ^ 2) := by ring
    have h3 : (γ - s) ^ 2 ≤ (γ - 1) ^ 2 := by nlinarith
    have h4 : (γ - 1) ^ 2 ≤ M ^ 2 := by nlinarith
    have hB : (γ - s) ^ 2 * g ^ 2 ≤ (γ - 1) ^ 2 * g ^ 2 :=
      mul_le_mul_of_nonneg_right h3 (sq_nonneg g)
    have hC : (γ - 1) ^ 2 * g ^ 2 ≤ (γ - 1) ^ 2 * (2 * f x₀) :=
      mul_le_mul_of_nonneg_left hg2 (sq_nonneg _)
    have hD : (γ - 1) ^ 2 * f x₀ ≤ M ^ 2 * f x₀ :=
      mul_le_mul_of_nonneg_right h4 hpos.le
    linarith
  · -- Case 2: `f > 0` on the whole segment
    push Not at hz
    have hFpos : ∀ s ∈ Set.Icc (0 : ℝ) γ, 0 < f (x₀ - s * g) := fun s hs =>
      lt_of_le_of_ne (hf.nonneg _) (Ne.symm (hz s hs))
    -- `f'` keeps the sign of `g` on the segment: `u(s) = g f'(x₀ − s g) > 0`
    have hucont : Continuous (fun s : ℝ => g * deriv f (x₀ - s * g)) :=
      continuous_const.mul
        (hf.continuous_deriv.comp (continuous_const.sub (continuous_id.mul continuous_const)))
    have hupos : ∀ s ∈ Set.Icc (0 : ℝ) γ, 0 < g * deriv f (x₀ - s * g) := by
      intro s hs
      by_contra hneg
      push Not at hneg
      have hu0 : 0 ≤ g * deriv f (x₀ - 0 * g) := by
        have h1 := hsm0 x₀
        rw [sub_self, abs_zero] at h1
        have h2 : g - deriv f x₀ = 0 := abs_eq_zero.1 (le_antisymm h1 (abs_nonneg _))
        have h3 : deriv f x₀ = g := by linarith
        rw [zero_mul, sub_zero, h3]
        exact mul_self_nonneg g
      obtain ⟨t, ht, hut⟩ :=
        intermediate_value_Icc' hs.1 hucont.continuousOn (show (0 : ℝ) ∈ Set.Icc _ _ from
          ⟨hneg, hu0⟩)
      have hd0 : deriv f (x₀ - t * g) = 0 := by
        rcases mul_eq_zero.1 hut with h | h
        · exact absurd h hgne
        · exact h
      have h1 := hf.pl (x₀ - t * g)
      have h2 := hFpos t ⟨ht.1, ht.2.trans hs.2⟩
      rw [hd0] at h1
      nlinarith
    -- `Φ(s) = √(2 f(x₀ − s g)) + s |g| √q` is antitone on `[0, γ]`
    have hsq : √q * √q = q := Real.mul_self_sqrt hq0.le
    obtain ⟨c, hc⟩ : ∃ c : ℝ, c = |g| * √q := ⟨_, rfl⟩
    let Φ : ℝ → ℝ := fun s => √(2 * f (x₀ - s * g)) + s * c
    have hΦd : ∀ s ∈ Set.Icc (0 : ℝ) γ, HasDerivAt Φ
        ((2 * (deriv f (x₀ - s * g) * (0 - 1 * g))) / (2 * √(2 * f (x₀ - s * g))) + 1 * c)
        s := by
      intro s hs
      have h1 : HasDerivAt (fun s : ℝ => x₀ - s * g) (0 - 1 * g) s :=
        (hasDerivAt_const s x₀).sub ((hasDerivAt_id s).mul_const g)
      have h2 : HasDerivAt (fun s : ℝ => f (x₀ - s * g))
          (deriv f (x₀ - s * g) * (0 - 1 * g)) s :=
        HasDerivAt.comp s (hf.diff (x₀ - s * g)).hasDerivAt h1
      have h3 := (h2.const_mul 2).sqrt (by have := hFpos s hs; positivity)
      exact h3.add ((hasDerivAt_id s).mul_const c)
    have hΦanti : AntitoneOn Φ (Set.Icc (0 : ℝ) γ) := by
      refine antitoneOn_of_deriv_nonpos (convex_Icc 0 γ)
        (fun s hs => (hΦd s hs).continuousAt.continuousWithinAt)
        (fun s hs => (hΦd s (interior_subset hs)).differentiableAt.differentiableWithinAt)
        (fun s hs => ?_)
      have hs' : s ∈ Set.Icc (0 : ℝ) γ := interior_subset hs
      rw [(hΦd s hs').deriv]
      have hF := hFpos s hs'
      have hu := hupos s hs'
      have hpls := hf.pl (x₀ - s * g)
      generalize deriv f (x₀ - s * g) = d at hu hpls ⊢
      generalize f (x₀ - s * g) = F at hF hpls ⊢
      have hw : 0 < √(2 * F) := Real.sqrt_pos.2 (by positivity)
      have hw2 : √(2 * F) * √(2 * F) = 2 * F := Real.mul_self_sqrt (by positivity)
      generalize √(2 * F) = w at hw hw2 ⊢
      have hcw : c * w ≤ g * d := by
        by_contra h
        push Not at h
        have h1 : (g * d) ^ 2 < (c * w) ^ 2 := pow_lt_pow_left₀ h hu.le two_ne_zero
        have h2 : (c * w) ^ 2 = g ^ 2 * (q * (2 * F)) := by
          rw [hc]
          calc (|g| * √q * w) ^ 2 = (|g| * |g|) * (√q * √q) * (w * w) := by ring
            _ = g ^ 2 * (q * (2 * F)) := by rw [abs_mul_abs_self, hsq, hw2]; ring
        have h3 : g ^ 2 * (q * (2 * F)) ≤ g ^ 2 * d ^ 2 :=
          mul_le_mul_of_nonneg_left (by linarith) (sq_nonneg g)
        have h4 : (g * d) ^ 2 = g ^ 2 * d ^ 2 := by ring
        linarith
      have h5 : c ≤ g * d / w := (le_div_iff₀ hw).2 hcw
      have h6 : (2 * (d * (0 - 1 * g))) / (2 * w) + 1 * c = c - g * d / w := by
        field_simp
        ring
      rw [h6]
      linarith
    have hΦ := hΦanti (Set.left_mem_Icc.2 hγ0.le) (Set.right_mem_Icc.2 hγ0.le) hγ0.le
    simp only [Φ, zero_mul, sub_zero, add_zero] at hΦ
    -- `|g| ≥ √q · √(2 f(x₀))`
    have h5 : √q * √(2 * f x₀) ≤ |g| := by
      have h := Real.sqrt_le_sqrt hpl
      rw [Real.sqrt_sq_eq_abs, show 2 * q * f x₀ = q * (2 * f x₀) by ring,
        Real.sqrt_mul hq0.le] at h
      exact h
    have hW0 : 0 < √(2 * f x₀) := Real.sqrt_pos.2 (by positivity)
    have hW0sq : √(2 * f x₀) * √(2 * f x₀) = 2 * f x₀ := Real.mul_self_sqrt (by positivity)
    have hF1 := hFpos γ (Set.right_mem_Icc.2 hγ0.le)
    have hW1 : 0 < √(2 * f (x₀ - γ * g)) := Real.sqrt_pos.2 (by positivity)
    have hW1sq : √(2 * f (x₀ - γ * g)) * √(2 * f (x₀ - γ * g)) = 2 * f (x₀ - γ * g) :=
      Real.mul_self_sqrt (by positivity)
    generalize √(2 * f x₀) = W0 at hΦ h5 hW0 hW0sq
    generalize √(2 * f (x₀ - γ * g)) = W1 at hΦ hW1 hW1sq
    -- `W1 ≤ (1 − γ q) W0`
    have h6 : γ * (√q * (√q * W0)) ≤ γ * (√q * |g|) :=
      mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left h5 (Real.sqrt_nonneg q)) hγ0.le
    have h7 : γ * (√q * (√q * W0)) = γ * q * W0 := by rw [← mul_assoc √q, hsq]; ring
    have h8 : W1 ≤ (1 - γ * q) * W0 := by
      rw [hc] at hΦ
      nlinarith
    have h9 : 0 < 1 - γ * q := by
      by_contra h
      push Not at h
      nlinarith
    have h10 : W1 * W1 ≤ ((1 - γ * q) * W0) * ((1 - γ * q) * W0) :=
      mul_self_le_mul_self hW1.le h8
    have h11 : (1 - γ * q) ^ 2 ≤ M ^ 2 := by nlinarith
    have h12 : (1 - γ * q) ^ 2 * f x₀ ≤ M ^ 2 * f x₀ :=
      mul_le_mul_of_nonneg_right h11 hpos.le
    have h13 : ((1 - γ * q) * W0) * ((1 - γ * q) * W0) = (1 - γ * q) ^ 2 * (2 * f x₀) := by
      rw [← hW0sq]; ring
    linarith

/-- The quadratic `x ↦ (a/2) x²` with `q ≤ a ≤ 1` belongs to the class. -/
theorem PL1.quad {q a : ℝ} (hq0 : 0 < q) (hqa : q ≤ a) (ha1 : a ≤ 1) :
    PL1 q (fun x : ℝ => a / 2 * x ^ 2) ∧ ∀ x : ℝ, deriv (fun x : ℝ => a / 2 * x ^ 2) x = a * x := by
  have hd : ∀ x : ℝ, HasDerivAt (fun x : ℝ => a / 2 * x ^ 2) (a * x) x := by
    intro x
    have h1 : HasDerivAt (fun x : ℝ => a / 2 * (x * x)) (a / 2 * (1 * x + x * 1)) x :=
      ((hasDerivAt_id x).mul (hasDerivAt_id x)).const_mul _
    have h2 : (fun x : ℝ => a / 2 * x ^ 2) = fun x : ℝ => a / 2 * (x * x) := by
      funext x; ring
    rw [h2]
    exact h1.congr_deriv (by ring)
  have hderiv : ∀ x : ℝ, deriv (fun x : ℝ => a / 2 * x ^ 2) x = a * x := fun x => (hd x).deriv
  have ha0 : 0 < a := lt_of_lt_of_le hq0 hqa
  refine ⟨⟨fun x => (hd x).differentiableAt, ?_, ?_, ?_⟩, hderiv⟩
  · intro x y
    rw [hderiv, hderiv, ← mul_sub, abs_mul, abs_of_pos ha0]
    exact mul_le_of_le_one_left (abs_nonneg _) ha1
  · intro x
    positivity
  · intro x
    rw [hderiv]
    nlinarith [sq_nonneg x, mul_nonneg (mul_nonneg ha0.le (sub_nonneg.2 hqa)) (sq_nonneg x)]

/-- The bound is attained by a function of the class with `inf f = 0` (a 1-D quadratic). -/
theorem one_dim_attained {q γ : ℝ} (hq0 : 0 < q) (hq1 : q < 1) (hγ0 : 0 < γ) (hγ2 : γ < 2) :
    ∃ f : ℝ → ℝ, PL1 q f ∧ f 0 = 0 ∧ ∃ x₀ : ℝ, 0 < f x₀ ∧
      f (x₀ - γ * deriv f x₀) = (max (1 - γ * q) (γ - 1)) ^ 2 * f x₀ := by
  rcases le_total (γ - 1) (1 - γ * q) with h | h
  · obtain ⟨hcls, hderiv⟩ := PL1.quad hq0 le_rfl hq1.le
    refine ⟨fun x : ℝ => q / 2 * x ^ 2, hcls, by simp, 1, by simp; positivity, ?_⟩
    rw [hderiv, max_eq_left h]
    ring
  · obtain ⟨hcls, hderiv⟩ := PL1.quad (a := 1) hq0 hq1.le le_rfl
    refine ⟨fun x : ℝ => 1 / 2 * x ^ 2, hcls, by simp, 1, by simp, ?_⟩
    rw [hderiv, max_eq_right h]
    ring

end PLRate

#print axioms PLRate.one_dim_upper
#print axioms PLRate.one_dim_attained
