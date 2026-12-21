/-
The abstract "Moreau envelope" lemma used in the lower-bound construction.

Given a compact convex set `K` in a Hilbert space and a differentiable convex `ψt` such that
`ψ := ψt − ¼‖·‖²` is nonnegative on `K`, vanishes somewhere on `K`, and satisfies the
constrained PL inequality `2 q̃ ψ(v) ≤ ‖∇ψ(v) + n‖²` for every normal vector `n ∈ N_K(v)`,
the function `f(x) := min_{v ∈ K} ψ(v) + ½‖x − v‖²` belongs to `F_PL(q)`, and its value and
gradient at `x` are read off from any `v ∈ K` satisfying the first-order optimality condition.

Mathlib has no Moreau envelope / proximal map / normal cone API, so everything is proved by hand
from: compactness (existence of a minimiser), the first-order condition at a minimiser on a convex
set (`IsLocalMinOn.hasFDerivWithinAt_nonneg`), and the gradient inequality for convex
differentiable functions (derived here from the 1-D lemma `ConvexOn.le_slope_of_hasDerivAt`).
-/
import Mathlib
import PLRate.Defs
open Set
namespace PLRate
open PLRate.Curve

namespace Envelope

open scoped Topology

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]

/-- Gradient inequality for a convex differentiable function on a Hilbert space. -/
theorem convex_grad_ineq {φ : E → ℝ} (hd : Differentiable ℝ φ) (hconv : ConvexOn ℝ univ φ)
    (v k : E) : φ v + inner ℝ (gradient φ v) (k - v) ≤ φ k := by
  have hgconv : ConvexOn ℝ univ (φ ∘ (AffineMap.lineMap v k : ℝ →ᵃ[ℝ] E)) := by
    simpa using hconv.comp_affineMap (AffineMap.lineMap v k : ℝ →ᵃ[ℝ] E)
  have hgd : HasDerivAt (φ ∘ (AffineMap.lineMap v k : ℝ →ᵃ[ℝ] E))
      (inner ℝ (gradient φ v) (k - v)) 0 := by
    have h1 : HasDerivAt (AffineMap.lineMap v k : ℝ → E) (k - v) 0 := AffineMap.hasDerivAt_lineMap
    have h2 : HasFDerivAt φ (InnerProductSpace.toDual ℝ E (gradient φ v))
        ((AffineMap.lineMap v k : ℝ → E) 0) := by
      simpa using (hd v).hasGradientAt.hasFDerivAt
    simpa using h2.comp_hasDerivAt (0 : ℝ) h1
  have h := hgconv.le_slope_of_hasDerivAt (mem_univ 0) (mem_univ 1) zero_lt_one hgd
  simp [slope] at h
  rw [inner_gradient_left, map_sub]
  linarith

/-- First-order optimality condition at a minimiser of `v ↦ ψ(v) + ½‖x − v‖²` on a convex set:
`x − ½p − ∇ψt(p) = −(∇ψ(p) + p − x)` lies in the normal cone of `K` at `p`. -/
theorem first_order {ψt : E → ℝ} (hd : Differentiable ℝ ψt) {K : Set E} (hKconv : Convex ℝ K)
    (x : E) {p : E} (hp : p ∈ K)
    (hmin : IsMinOn (fun v => ψt v - 1 / 4 * ‖v‖ ^ 2 + 1 / 2 * ‖x - v‖ ^ 2) K p) :
    ∀ k ∈ K, inner ℝ (x - (1 / 2 : ℝ) • p - gradient ψt p) (k - p) ≤ 0 := by
  intro k hk
  have h1 := (hd p).hasGradientAt.hasFDerivAt
  have h2 := ((hasFDerivAt_id p).norm_sq).const_mul (1 / 4 : ℝ)
  have h3 := (((hasFDerivAt_const x p).sub (hasFDerivAt_id p)).norm_sq).const_mul (1 / 2 : ℝ)
  have hf := (h1.sub h2).add h3
  have hmem : k - p ∈ posTangentConeAt K p :=
    sub_mem_posTangentConeAt_of_segment_subset (hKconv.segment_subset hp hk)
  have h := hmin.isLocalMinOn.hasFDerivWithinAt_nonneg hf.hasFDerivWithinAt hmem
  simp at h
  rw [inner_sub_left, inner_sub_left, real_inner_smul_left, inner_gradient_left, map_sub]
  linarith

/-- Quadratic growth of `k ↦ ψ(k) + ½‖x − k‖²` on `K` away from a point `v` satisfying the
first-order condition (so that `v` is the unique minimiser on `K`). -/
theorem quad_growth {ψt : E → ℝ} (hd : Differentiable ℝ ψt) (hconv : ConvexOn ℝ univ ψt)
    {K : Set E} (x : E) {v : E}
    (hN : ∀ k ∈ K, inner ℝ (x - (1 / 2 : ℝ) • v - gradient ψt v) (k - v) ≤ 0)
    {k : E} (hk : k ∈ K) :
    ψt v - 1 / 4 * ‖v‖ ^ 2 + 1 / 2 * ‖x - v‖ ^ 2 + 1 / 4 * ‖k - v‖ ^ 2
      ≤ ψt k - 1 / 4 * ‖k‖ ^ 2 + 1 / 2 * ‖x - k‖ ^ 2 := by
  have hA := convex_grad_ineq hd hconv v k
  have hN' := hN k hk
  have e1 : ‖k‖ ^ 2 = ‖v‖ ^ 2 + 2 * inner ℝ v (k - v) + ‖k - v‖ ^ 2 := by
    have h : k = v + (k - v) := by abel
    conv_lhs => rw [h]
    rw [norm_add_sq_real]
  have e2 : ‖x - k‖ ^ 2 = ‖x - v‖ ^ 2 - 2 * inner ℝ (x - v) (k - v) + ‖k - v‖ ^ 2 := by
    have h : x - k = (x - v) - (k - v) := by abel
    rw [h, norm_sub_sq_real]
  rw [inner_sub_left, inner_sub_left, real_inner_smul_left] at hN'
  rw [inner_sub_left] at e2
  linarith

/-- Existence of a point of `K` satisfying the first-order condition (the proximal point). -/
theorem exists_prox {ψt : E → ℝ} (hd : Differentiable ℝ ψt) {K : Set E} (hKc : IsCompact K)
    (hKconv : Convex ℝ K) (hKne : K.Nonempty) (x : E) :
    ∃ p ∈ K, ∀ k ∈ K, inner ℝ (x - (1 / 2 : ℝ) • p - gradient ψt p) (k - p) ≤ 0 := by
  have hc := hd.continuous
  have hcont : ContinuousOn (fun v => ψt v - 1 / 4 * ‖v‖ ^ 2 + 1 / 2 * ‖x - v‖ ^ 2) K := by
    apply Continuous.continuousOn
    fun_prop
  obtain ⟨p, hp, hmin⟩ := hKc.exists_isMinOn hKne hcont
  exact ⟨p, hp, first_order hd hKconv x hp hmin⟩

end Envelope

theorem envelope_FPL {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
    {q : ℝ} (hq0 : 0 < q) (hq1 : q < 1)
    {K : Set E} (hKc : IsCompact K) (hKconv : Convex ℝ K) (hKne : K.Nonempty)
    {ψt : E → ℝ} (hd : Differentiable ℝ ψt) (hconv : ConvexOn ℝ univ ψt)
    (hnonneg : ∀ v ∈ K, 0 ≤ ψt v - 1 / 4 * ‖v‖ ^ 2)
    (hzero : ∃ v ∈ K, ψt v - 1 / 4 * ‖v‖ ^ 2 = 0)
    (hPL : ∀ v ∈ K, ∀ n : E, (∀ k ∈ K, inner ℝ n (k - v) ≤ 0) →
        2 * qt q * (ψt v - 1 / 4 * ‖v‖ ^ 2) ≤ ‖gradient ψt v - (1 / 2 : ℝ) • v + n‖ ^ 2) :
    ∃ f : E → ℝ, FPL q f ∧
      ∀ x : E, ∀ v ∈ K, (∀ k ∈ K, inner ℝ (x - (1 / 2 : ℝ) • v - gradient ψt v) (k - v) ≤ 0) →
        f x = ψt v - 1 / 4 * ‖v‖ ^ 2 + 1 / 2 * ‖x - v‖ ^ 2 ∧ gradient f x = x - v := by
  -- the proximal map
  choose P hPK hPN using fun x => Envelope.exists_prox hd hKc hKconv hKne x
  have hQG : ∀ x, ∀ k ∈ K,
      ψt (P x) - 1 / 4 * ‖P x‖ ^ 2 + 1 / 2 * ‖x - P x‖ ^ 2 + 1 / 4 * ‖k - P x‖ ^ 2
        ≤ ψt k - 1 / 4 * ‖k‖ ^ 2 + 1 / 2 * ‖x - k‖ ^ 2 :=
    fun x k hk => Envelope.quad_growth hd hconv x (hPN x) hk
  -- uniqueness of the point satisfying the first-order condition
  have huniq : ∀ x, ∀ v ∈ K,
      (∀ k ∈ K, inner ℝ (x - (1 / 2 : ℝ) • v - gradient ψt v) (k - v) ≤ 0) → P x = v := by
    intro x v hv hN
    have h1 := hQG x v hv
    have h2 := Envelope.quad_growth hd hconv x hN (hPK x)
    rw [norm_sub_rev (P x) v] at h2
    have h3 : ‖v - P x‖ ^ 2 ≤ 0 := by linarith
    have h4 : ‖v - P x‖ = 0 := by
      have := norm_nonneg (v - P x)
      nlinarith
    exact (sub_eq_zero.mp (norm_eq_zero.mp h4)).symm
  -- monotonicity of the proximal map
  have hmono : ∀ x y, 1 / 2 * ‖P x - P y‖ ^ 2 ≤ inner ℝ (x - y) (P x - P y) := by
    intro x y
    have h1 := hQG x (P y) (hPK y)
    have h2 := hQG y (P x) (hPK x)
    rw [norm_sub_rev (P y) (P x)] at h1
    have e1 := norm_sub_sq_real x (P x)
    have e2 := norm_sub_sq_real x (P y)
    have e3 := norm_sub_sq_real y (P x)
    have e4 := norm_sub_sq_real y (P y)
    rw [inner_sub_left, inner_sub_right, inner_sub_right]
    linarith
  -- `x ↦ x − P x` is nonexpansive
  have hnonexp : ∀ x y, ‖(x - P x) - (y - P y)‖ ≤ ‖x - y‖ := by
    intro x y
    have h := hmono x y
    have e : (x - P x) - (y - P y) = (x - y) - (P x - P y) := by abel
    have e1 := norm_sub_sq_real (x - y) (P x - P y)
    rw [← e] at e1
    have h2 : ‖(x - P x) - (y - P y)‖ ^ 2 ≤ ‖x - y‖ ^ 2 := by linarith
    exact (sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).mp h2
  -- the envelope
  obtain ⟨f, hf⟩ : ∃ f : E → ℝ,
      ∀ x, f x = ψt (P x) - 1 / 4 * ‖P x‖ ^ 2 + 1 / 2 * ‖x - P x‖ ^ 2 := ⟨_, fun _ => rfl⟩
  -- second-order expansion bound
  have hbound : ∀ x y, |f y - f x - inner ℝ (x - P x) (y - x)| ≤ 3 / 2 * ‖y - x‖ ^ 2 := by
    intro x y
    have hu := hQG y (P x) (hPK x)
    have hl := hQG x (P y) (hPK y)
    have eu : ‖y - P x‖ ^ 2 = ‖x - P x‖ ^ 2 + 2 * inner ℝ (x - P x) (y - x) + ‖y - x‖ ^ 2 := by
      have h : y - P x = (x - P x) + (y - x) := by abel
      rw [h, norm_add_sq_real]
    have el : ‖x - P y‖ ^ 2 = ‖y - P y‖ ^ 2 - 2 * inner ℝ (y - P y) (y - x) + ‖y - x‖ ^ 2 := by
      have h : x - P y = (y - P y) - (y - x) := by abel
      rw [h, norm_sub_sq_real]
    have ec : inner ℝ (y - P y) (y - x)
        = inner ℝ (x - P x) (y - x) + inner ℝ ((y - P y) - (x - P x)) (y - x) := by
      rw [← inner_add_left]; congr 1; abel
    have hcs : |inner ℝ ((y - P y) - (x - P x)) (y - x)| ≤ ‖y - x‖ * ‖y - x‖ :=
      (abs_real_inner_le_norm _ _).trans
        (mul_le_mul_of_nonneg_right (hnonexp y x) (norm_nonneg _))
    have hcs' := abs_le.mp hcs
    have n1 := sq_nonneg ‖P x - P y‖
    have n2 := sq_nonneg ‖P y - P x‖
    rw [hf x, hf y, abs_le]
    constructor <;> nlinarith
  have hgrad : ∀ x, HasGradientAt f (x - P x) x := by
    intro x
    rw [hasGradientAt_iff_isLittleO, Asymptotics.isLittleO_iff]
    intro c hc
    filter_upwards [Metric.ball_mem_nhds x (by positivity : (0 : ℝ) < 2 * c / 3)] with y hy
    rw [Metric.mem_ball, dist_eq_norm] at hy
    have hb := hbound x y
    rw [Real.norm_eq_abs]
    have hn := norm_nonneg (y - x)
    nlinarith
  have hgradeq : ∀ x, gradient f x = x - P x := fun x => (hgrad x).gradient
  refine ⟨f, ⟨fun x => (hgrad x).differentiableAt, ?_, ?_, ?_, ?_⟩, ?_⟩
  · -- smoothness
    intro x y
    rw [hgradeq x, hgradeq y]
    exact hnonexp x y
  · -- nonnegativity
    intro x
    rw [hf x]
    have := hnonneg (P x) (hPK x)
    positivity
  · -- inf = 0
    intro ε hε
    obtain ⟨v0, hv0, hz⟩ := hzero
    refine ⟨v0, ?_⟩
    have h := hQG v0 v0 hv0
    rw [← hf v0, hz] at h
    simp at h
    have := sq_nonneg ‖v0 - P v0‖
    linarith
  · -- PL
    intro x
    have h := hPL (P x) (hPK x) (x - (1 / 2 : ℝ) • P x - gradient ψt (P x)) (hPN x)
    have e : gradient ψt (P x) - (1 / 2 : ℝ) • P x + (x - (1 / 2 : ℝ) • P x - gradient ψt (P x))
        = x - P x := by module
    rw [e] at h
    have hqt : qt q * (1 - q) = q := by
      unfold qt
      have : (1 - q) ≠ 0 := by linarith
      field_simp
    have h1q : 0 ≤ 1 - q := by linarith
    have h' := mul_le_mul_of_nonneg_left h h1q
    rw [hgradeq x, hf x]
    have e2 : 2 * q * (ψt (P x) - 1 / 4 * ‖P x‖ ^ 2)
        = (1 - q) * (2 * qt q * (ψt (P x) - 1 / 4 * ‖P x‖ ^ 2)) := by
      linear_combination (-2 * (ψt (P x) - 1 / 4 * ‖P x‖ ^ 2)) * hqt
    nlinarith
  · -- identification
    intro x v hv hN
    have hPv := huniq x v hv hN
    rw [hgradeq x, hf x, hPv]
    exact ⟨rfl, rfl⟩

end PLRate

#print axioms PLRate.envelope_FPL
