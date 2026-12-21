/-
Second half of Lemma L1(2) (paper/main.tex, Theorem L1 Part (2), proof Steps 2.1, 2.3, 2.4):

  `(∀ d f, FPL q f → StepFacts q f) → L1Statement q`.

`StepFacts q f` (see `StepFacts.lean`) is the list of facts about one proximal step.  This file
builds from them the discrete proximal chain, shows that its mesh tends to `0`, passes to a limit
curve `z : [0, L] → E` and projects it to the plane.

Relation to the paper's write-up (which follows this route; the mathematics is the same):
* Normalisation (Step 2.1): only the scaling `f̂(y) = r⁻² f(r y)` is used; no translation and no
  rotation (the direction `e = ∇f(x₀)` and the base point `u₀ = x₀ − ∇f(x₀)` are kept general).
* `L = 0` is not a separate case.
* Step 2.3: as in the paper (an earlier version of the paper used piecewise-linear
  interpolation + Arzelà–Ascoli), for each `s` we take the
  chain point whose parameter is within the mesh of `s` and pass to the limit along a
  non-principal ultrafilter on `ℕ` (pointwise compactness of a closed ball in `E`).
* The limit inequalities (lsc-energy) and (limit-two-point) are obtained by passing the two
  inequalities `moreau` and `two_point` (which only involve `f`, norms and inner products) to
  the limit; no lower semicontinuity is used.
* The mesh estimate uses the same two bounds as the paper but with explicit constants and a
  `δ`-net for each `δ = 1/(m+1)` rather than `η_m = 1/(m+1)` and `Δ(η) → 0`.
-/
import Mathlib
import PLRate.StepFacts

namespace PLRate

open Set Real Filter Topology
open PLRate.Curve

/-! ## The discrete proximal chain -/

section Chain

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
variable {q : ℝ} {f : E → ℝ} {η : ℝ} {x : ℕ → E}

/-- `rad x := √(2/q̃) · √Ψ(x)`; on the chain this is the paper's `L − s_k`. -/
noncomputable def rad (q : ℝ) (f : E → ℝ) (x : E) : ℝ := sqrt (2 / qt q) * sqrt (Psi f x)

theorem rad_nonneg (q : ℝ) (f : E → ℝ) (x : E) : 0 ≤ rad q f x :=
  mul_nonneg (sqrt_nonneg _) (sqrt_nonneg _)

/-- `Ψ(x) = (q̃/2) rad(x)²`. -/
theorem psi_eq_rad (hq0 : 0 < q) (hq1 : q < 1) (hS : StepFacts q f) (x : E) :
    Psi f x = qt q / 2 * rad q f x ^ 2 := by
  have hqt := qt_pos hq0 hq1
  unfold rad
  rw [mul_pow, sq_sqrt (by positivity), sq_sqrt (hS.psi_nonneg x)]
  field_simp

/-- `x` is a proximal chain with step `η`: `u(x_{k+1}) + η ∇f(x_{k+1}) = u(x_k)`. -/
def IsChain (f : E → ℝ) (η : ℝ) (x : ℕ → E) : Prop :=
  ∀ k, Umap f (x (k + 1)) + η • gradient f (x (k + 1)) = Umap f (x k)

theorem chain_exists (hS : StepFacts q f) (x₀ : E) (hη0 : 0 < η) (hη1 : η < 1) :
    ∃ x : ℕ → E, x 0 = x₀ ∧ IsChain f η x := by
  choose step hstep using fun z => hS.exists_prox z η hη0 hη1.le
  exact ⟨fun k => Nat.rec x₀ (fun _ y => step (Umap f y)) k, rfl, fun k => hstep _⟩

/-- (sharp-step) in terms of `rad`: `‖u_k − u_{k+1}‖ ≤ rad_k − rad_{k+1}`. -/
theorem chain_rad_step (hS : StepFacts q f) (hη0 : 0 < η) (hη1 : η < 1) (hx : IsChain f η x)
    (k : ℕ) :
    ‖Umap f (x k) - Umap f (x (k + 1))‖ ≤ rad q f (x k) - rad q f (x (k + 1)) := by
  have h := hS.step_sharp (x k) (x (k + 1)) η hη0 hη1 (hx k)
  unfold rad
  rw [← mul_sub]
  exact h

theorem chain_rad_le (hS : StepFacts q f) (hη0 : 0 < η) (hη1 : η < 1) (hx : IsChain f η x)
    (j k : ℕ) (hjk : j ≤ k) :
    ‖Umap f (x j) - Umap f (x k)‖ ≤ rad q f (x j) - rad q f (x k) := by
  induction k, hjk using Nat.le_induction with
  | base => simp
  | succ k hjk ih =>
    have h := chain_rad_step hS hη0 hη1 hx k
    calc ‖Umap f (x j) - Umap f (x (k + 1))‖
        ≤ ‖Umap f (x j) - Umap f (x k)‖ + ‖Umap f (x k) - Umap f (x (k + 1))‖ :=
          norm_sub_le_norm_sub_add_norm_sub _ _ _
      _ ≤ rad q f (x j) - rad q f (x (k + 1)) := by linarith

/-- `‖u_j − u_k‖ ≤ |rad_j − rad_k|` along a chain. -/
theorem chain_dist (hS : StepFacts q f) (hη0 : 0 < η) (hη1 : η < 1) (hx : IsChain f η x)
    (j k : ℕ) :
    ‖Umap f (x j) - Umap f (x k)‖ ≤ |rad q f (x j) - rad q f (x k)| := by
  rcases le_total j k with h | h
  · exact (chain_rad_le hS hη0 hη1 hx j k h).trans (le_abs_self _)
  · rw [norm_sub_rev, abs_sub_comm]
    exact (chain_rad_le hS hη0 hη1 hx k j h).trans (le_abs_self _)

/-- `v_k ≤ (1 + η)^k` (the paper has `(1 − η/2)^{-k}`; `(1 − η/2)(1 + η) ≥ 1` for `η ≤ 1`). -/
theorem chain_grad (hS : StepFacts q f) (hη0 : 0 < η) (hη1 : η < 1) (hx : IsChain f η x)
    (h1 : ‖gradient f (x 0)‖ = 1) (k : ℕ) : ‖gradient f (x k)‖ ≤ (1 + η) ^ k := by
  induction k with
  | zero => simp [h1]
  | succ k ih =>
    have h := hS.step_grad (x k) (x (k + 1)) η hη0 hη1 (hx k)
    have hv := norm_nonneg (gradient f (x (k + 1)))
    have h2 := mul_le_mul_of_nonneg_left (h.trans ih) (by linarith : (0 : ℝ) ≤ 1 + η)
    have h3 := mul_nonneg (mul_nonneg hη0.le (sub_nonneg.2 hη1.le)) hv
    rw [pow_succ]
    nlinarith

/-- Geometric decay, in the weakened (Bernoulli) form `Ψ_k (1 + k c) ≤ Ψ_0`. -/
theorem chain_psi (hS : StepFacts q f) (hη0 : 0 < η) (hη1 : η < 1) (hx : IsChain f η x)
    {c : ℝ} (hc0 : 0 ≤ c) (hc : c ≤ 2 * qt q * η * (1 - η / 4)) (k : ℕ) :
    Psi f (x k) * (1 + k * c) ≤ Psi f (x 0) := by
  induction k with
  | zero => simp
  | succ k ih =>
    have h := hS.step_decay (x k) (x (k + 1)) η hη0 hη1 (hx k)
    have hp := hS.psi_nonneg (x (k + 1))
    have hk : (0 : ℝ) ≤ k := Nat.cast_nonneg k
    have hB : Psi f (x (k + 1)) * (1 + c) ≤ Psi f (x k) := by
      nlinarith [mul_le_mul_of_nonneg_left hc hp]
    have hC := mul_le_mul_of_nonneg_right hB (by positivity : (0 : ℝ) ≤ 1 + k * c)
    have hD : 0 ≤ Psi f (x (k + 1)) * (k * c ^ 2) := by positivity
    push_cast
    nlinarith

theorem sub_le_of_sq_sub_sq_le {a b δ : ℝ} (hb : 0 ≤ b) (hab : b ≤ a) (hδ : 0 < δ)
    (h : a ^ 2 - b ^ 2 ≤ δ ^ 2) : a - b ≤ δ := by
  have h5 : (a - b) ^ 2 ≤ a ^ 2 - b ^ 2 := by nlinarith [mul_nonneg hb (sub_nonneg.2 hab)]
  exact le_of_pow_le_pow_left₀ two_ne_zero hδ.le (h5.trans h)

/-- For every `δ > 0` there is a `δ`-net of chain points: points `X s` (`s ∈ [0, L]`,
`L = rad x₀`) with `rad (X s)` within `δ` of `L − s`, pairwise `‖u(X s) − u(X t)‖ ≤
|rad (X s) − rad (X t)|`, and `X 0 = x₀`.  This is Step 2.2–2.3 of the paper up to (and
including) the mesh-size decay. -/
theorem exists_net (hq0 : 0 < q) (hq1 : q < 1) (hS : StepFacts q f) (x₀ : E)
    (h1 : ‖gradient f x₀‖ = 1) {δ : ℝ} (hδ : 0 < δ) :
    ∃ X : ℝ → E, X 0 = x₀ ∧ (∀ s, rad q f (X s) ≤ rad q f x₀) ∧
      (∀ s t, ‖Umap f (X s) - Umap f (X t)‖ ≤ |rad q f (X s) - rad q f (X t)|) ∧
      ∀ s ∈ Icc 0 (rad q f x₀), |rad q f (X s) - (rad q f x₀ - s)| ≤ δ := by
  have hqt := qt_pos hq0 hq1
  have hΨ0 := hS.psi_nonneg x₀
  obtain ⟨a, ha⟩ : ∃ a : ℝ, a = 3 / 2 * qt q := ⟨_, rfl⟩
  have ha0 : 0 < a := by rw [ha]; positivity
  obtain ⟨ε, hε⟩ : ∃ ε : ℝ, ε = qt q * δ ^ 2 / 2 := ⟨_, rfl⟩
  have hε0 : 0 < ε := by rw [hε]; positivity
  obtain ⟨T, hT⟩ : ∃ T : ℝ, T = Psi f x₀ / (a * ε) := ⟨_, rfl⟩
  have hT0 : 0 ≤ T := by rw [hT]; positivity
  have hTeq : a * ε * T = Psi f x₀ := by rw [hT]; field_simp
  obtain ⟨Q, hQ⟩ : ∃ Q : ℝ, Q = exp (T + 1) := ⟨_, rfl⟩
  have hQ0 : 0 < Q := by rw [hQ]; positivity
  obtain ⟨η, hη⟩ : ∃ η : ℝ, η = min (1 / 2) (ε / (5 / 4 * Q ^ 2)) := ⟨_, rfl⟩
  have hη0 : 0 < η := by rw [hη]; exact lt_min (by norm_num) (by positivity)
  have hη2 : η ≤ 1 / 2 := by rw [hη]; exact min_le_left _ _
  have hη1 : η < 1 := by linarith
  have hηC : 5 / 4 * Q ^ 2 * η ≤ ε := by
    have h : η ≤ ε / (5 / 4 * Q ^ 2) := by rw [hη]; exact min_le_right _ _
    rw [le_div_iff₀ (by positivity)] at h
    linarith
  obtain ⟨x, hx0, hx⟩ := chain_exists hS x₀ hη0 hη1
  have h1' : ‖gradient f (x 0)‖ = 1 := by rw [hx0]; exact h1
  have hr0 : rad q f (x 0) = rad q f x₀ := by rw [hx0]
  have hcη : a * η ≤ 2 * qt q * η * (1 - η / 4) := by
    rw [ha]; nlinarith [mul_pos hqt hη0]
  -- far along the chain the energy is small
  have hsmall : ∀ k : ℕ, T < k * η → Psi f (x k) ≤ ε := by
    intro k hk
    have hd := chain_psi hS hη0 hη1 hx (mul_pos ha0 hη0).le hcη k
    rw [hx0] at hd
    by_contra hcon
    push Not at hcon
    have hk0 : (0 : ℝ) ≤ k := Nat.cast_nonneg k
    have h2 : ε * (1 + k * (a * η)) < Psi f (x k) * (1 + k * (a * η)) :=
      mul_lt_mul_of_pos_right hcon (by positivity)
    have h3 := mul_lt_mul_of_pos_left hk (mul_pos ha0 hε0)
    nlinarith
  -- the energy drop of every step is at most `ε`
  have hdrop : ∀ k : ℕ, Psi f (x k) - Psi f (x (k + 1)) ≤ ε := by
    intro k
    by_cases hk : (k : ℝ) * η ≤ T
    · have hu := hS.step_upper (x k) (x (k + 1)) η hη0 hη1 (hx k)
      have hv := chain_grad hS hη0 hη1 hx h1' k
      have hv' := chain_grad hS hη0 hη1 hx h1' (k + 1)
      have hP : (1 + η) ^ (k + 1) ≤ Q := by
        calc (1 + η) ^ (k + 1) ≤ exp η ^ (k + 1) :=
              pow_le_pow_left₀ (by linarith) (by linarith [add_one_le_exp η]) _
          _ = exp (((k + 1 : ℕ) : ℝ) * η) := (exp_nat_mul _ _).symm
          _ ≤ Q := by
              rw [hQ]; apply exp_le_exp.2; push_cast; nlinarith
      have hPk : (1 + η) ^ k ≤ (1 + η) ^ (k + 1) :=
        pow_le_pow_right₀ (by linarith) (Nat.le_succ k)
      have hvn := norm_nonneg (gradient f (x k))
      have hvn' := norm_nonneg (gradient f (x (k + 1)))
      have hvQ : ‖gradient f (x k)‖ ≤ Q := by linarith
      have hvQ' : ‖gradient f (x (k + 1))‖ ≤ Q := by linarith
      have e1 : ‖gradient f (x k)‖ * ‖gradient f (x (k + 1))‖ ≤ Q * Q :=
        mul_le_mul hvQ hvQ' hvn' hQ0.le
      have e2 : ‖gradient f (x (k + 1))‖ ^ 2 ≤ Q ^ 2 := pow_le_pow_left₀ hvn' hvQ' 2
      have e3 : η ^ 2 / 4 ≤ η / 4 := by nlinarith
      have e4 := mul_le_mul e3 e2 (by positivity) (by positivity)
      have e5 := mul_le_mul_of_nonneg_left e1 hη0.le
      calc Psi f (x k) - Psi f (x (k + 1))
          ≤ η * ‖gradient f (x k)‖ * ‖gradient f (x (k + 1))‖
              + η ^ 2 / 4 * ‖gradient f (x (k + 1))‖ ^ 2 := hu
        _ ≤ 5 / 4 * Q ^ 2 * η := by nlinarith
        _ ≤ ε := hηC
    · push Not at hk
      linarith [hsmall k hk, hS.psi_nonneg (x (k + 1))]
  -- hence the mesh in `rad` is at most `δ`
  have hstep : ∀ k, rad q f (x k) - rad q f (x (k + 1)) ≤ δ := by
    intro k
    have h := hdrop k
    rw [psi_eq_rad hq0 hq1 hS, psi_eq_rad hq0 hq1 hS, hε] at h
    have hmono : rad q f (x (k + 1)) ≤ rad q f (x k) := by
      linarith [chain_rad_step hS hη0 hη1 hx k,
        norm_nonneg (Umap f (x k) - Umap f (x (k + 1)))]
    have hr' := rad_nonneg q f (x (k + 1))
    have h2 : rad q f (x k) ^ 2 - rad q f (x (k + 1)) ^ 2 ≤ δ ^ 2 := by
      have h3 : qt q / 2 * (rad q f (x k) ^ 2 - rad q f (x (k + 1)) ^ 2) ≤ qt q / 2 * δ ^ 2 := by
        linarith
      exact le_of_mul_le_mul_left h3 (by positivity)
    exact sub_le_of_sq_sub_sq_le hr' hmono hδ h2
  -- `rad` gets below `δ`
  obtain ⟨K, hK⟩ : ∃ K : ℕ, rad q f (x K) ≤ δ := by
    obtain ⟨K, hK⟩ := exists_nat_gt (T / η)
    refine ⟨K, ?_⟩
    rw [div_lt_iff₀ hη0] at hK
    have h := hsmall K hK
    rw [psi_eq_rad hq0 hq1 hS, hε] at h
    have h2 : rad q f (x K) ^ 2 ≤ δ ^ 2 := by
      have h3 : qt q / 2 * rad q f (x K) ^ 2 ≤ qt q / 2 * δ ^ 2 := by linarith
      exact le_of_mul_le_mul_left h3 (by positivity)
    exact le_of_pow_le_pow_left₀ two_ne_zero hδ.le h2
  have hanti : ∀ k, rad q f (x k) ≤ rad q f x₀ := by
    intro k
    have h := chain_rad_le hS hη0 hη1 hx 0 k (Nat.zero_le k)
    rw [hr0] at h
    linarith [norm_nonneg (Umap f (x 0) - Umap f (x k))]
  -- selection of an index for a prescribed value `ρ` of `rad`
  have hsel : ∀ ρ, ρ ≤ rad q f x₀ → ∀ k, rad q f (x k) ≤ ρ + δ →
      ∃ j, ρ ≤ rad q f (x j) ∧ rad q f (x j) ≤ ρ + δ := by
    intro ρ hρ k
    induction k with
    | zero => intro h; exact ⟨0, by rw [hr0]; exact hρ, h⟩
    | succ k ih =>
      intro h
      by_cases hk : rad q f (x k) ≤ ρ + δ
      · exact ih hk
      · push Not at hk
        exact ⟨k + 1, by linarith [hstep k], h⟩
  have hK' : ∀ s : ℝ, ∃ k : ℕ, (s = 0 → k = 0) ∧
      (s ∈ Icc 0 (rad q f x₀) → |rad q f (x k) - (rad q f x₀ - s)| ≤ δ) := by
    intro s
    by_cases hs0 : s = 0
    · refine ⟨0, fun _ => rfl, fun _ => ?_⟩
      rw [hs0, hr0, sub_zero, sub_self, abs_zero]
      exact hδ.le
    · by_cases hs : s ∈ Icc 0 (rad q f x₀)
      · obtain ⟨j, hj1, hj2⟩ :=
          hsel (rad q f x₀ - s) (by linarith [hs.1]) K (by linarith [hs.2])
        exact ⟨j, fun h => absurd h hs0, fun _ => by rw [abs_le]; constructor <;> linarith⟩
      · exact ⟨0, fun _ => rfl, fun h => absurd h hs⟩
  choose k hk0 hk using hK'
  refine ⟨fun s => x (k s), ?_, fun s => hanti _, fun s t => chain_dist hS hη0 hη1 hx _ _,
    fun s hs => hk s hs⟩
  show x (k 0) = x₀
  rw [hk0 0 rfl, hx0]

end Chain

/-! ## The limit curve -/

section Limit

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
  [ProperSpace E]
variable {q : ℝ} {f : E → ℝ}

/-- The limit curve `z` (Step 2.3 of the paper), with `L = rad x₀`, `u₀ = u(x₀)`, `e = ∇f(x₀)`,
`‖e‖ = 1`:  `z(0) = 0`, `z` is 1-Lipschitz on `[0, L]`, and for `s ∈ [0, L]`
* (M) `f(y) ≤ (q̃/2)(L − s)² + ½‖y − u₀ − z(s)‖²` for all `y`,
* (T) `(q̃/2)L² + ⟨e, z(s)⟩ ≤ (q̃/2)(L − s)² + ¼‖z(s)‖²`. -/
theorem exists_curve (hq0 : 0 < q) (hq1 : q < 1) (hS : StepFacts q f) (x₀ : E)
    (h1 : ‖gradient f x₀‖ = 1) :
    ∃ z : ℝ → E, z 0 = 0 ∧
      (∀ s ∈ Icc 0 (rad q f x₀), ∀ t ∈ Icc 0 (rad q f x₀), ‖z s - z t‖ ≤ |s - t|) ∧
      (∀ s ∈ Icc 0 (rad q f x₀), ∀ y,
        f y ≤ qt q / 2 * (rad q f x₀ - s) ^ 2 + 1 / 2 * ‖y - Umap f x₀ - z s‖ ^ 2) ∧
      (∀ s ∈ Icc 0 (rad q f x₀),
        qt q / 2 * rad q f x₀ ^ 2 + inner ℝ (gradient f x₀) (z s) ≤
          qt q / 2 * (rad q f x₀ - s) ^ 2 + 1 / 4 * ‖z s‖ ^ 2) := by
  choose X hX0 hXL hXd hXs using fun m : ℕ =>
    exists_net hq0 hq1 hS x₀ h1 (δ := 1 / ((m : ℝ) + 1)) (by positivity)
  obtain ⟨L, hL⟩ : ∃ L : ℝ, L = rad q f x₀ := ⟨_, rfl⟩
  obtain ⟨u₀, hu₀⟩ : ∃ u₀ : E, u₀ = Umap f x₀ := ⟨_, rfl⟩
  rw [← hL, ← hu₀]
  simp only [← hL] at hXL hXs
  obtain ⟨Z, hZ⟩ : ∃ Z : ℕ → ℝ → E, Z = fun m s => Umap f (X m s) - u₀ := ⟨_, rfl⟩
  have hZ' : ∀ m s, Z m s = Umap f (X m s) - u₀ := fun m s => by rw [hZ]
  have hZ0 : ∀ m, Z m 0 = 0 := fun m => by rw [hZ', hX0, hu₀, sub_self]
  have hZb : ∀ m s, Z m s ∈ Metric.closedBall (0 : E) L := by
    intro m s
    rw [mem_closedBall_zero_iff, hZ', hu₀]
    have h := hXd m s 0
    rw [hX0, ← hL] at h
    refine h.trans ?_
    rw [abs_le]
    constructor <;> linarith [hXL m s, rad_nonneg q f (X m s)]
  obtain ⟨𝒰, h𝒰⟩ : ∃ 𝒰 : Ultrafilter ℕ, (𝒰 : Filter ℕ) ≤ atTop :=
    ⟨hyperfilter ℕ, by rw [← Nat.cofinite_eq_atTop]; exact hyperfilter_le_cofinite⟩
  have hlim : ∀ s, ∃ z, Tendsto (fun m => Z m s) 𝒰 (𝓝 z) := by
    intro s
    obtain ⟨z, -, hz⟩ := (isCompact_closedBall (0 : E) L).ultrafilter_le_nhds
      (𝒰.map (fun m => Z m s)) (by
        rw [Ultrafilter.coe_map, le_principal_iff]
        exact Filter.mem_map.2 (univ_mem' (fun m => hZb m s)))
    rw [Ultrafilter.coe_map] at hz
    exact ⟨z, hz⟩
  choose z hz using hlim
  -- `rad (X m s) → L − s`
  have hρ : ∀ s ∈ Icc 0 L, Tendsto (fun m => rad q f (X m s)) 𝒰 (𝓝 (L - s)) := by
    intro s hs
    refine Tendsto.mono_left ?_ h𝒰
    rw [tendsto_iff_dist_tendsto_zero]
    refine squeeze_zero (fun m => dist_nonneg) (fun m => ?_)
      (tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ))
    rw [Real.dist_eq]
    exact hXs m s hs
  have hΨ : ∀ y, Psi f y = qt q / 2 * rad q f y ^ 2 := psi_eq_rad hq0 hq1 hS
  refine ⟨z, ?_, ?_, ?_, ?_⟩
  · have h0 : Tendsto (fun m => Z m 0) 𝒰 (𝓝 0) := by
      simp only [hZ0]; exact tendsto_const_nhds
    exact tendsto_nhds_unique (hz 0) h0
  · intro s hs t ht
    have hb : ∀ m, ‖Z m s - Z m t‖ ≤ |rad q f (X m s) - rad q f (X m t)| := by
      intro m
      rw [hZ', hZ', sub_sub_sub_cancel_right]
      exact hXd m s t
    have h := le_of_tendsto_of_tendsto' ((hz s).sub (hz t)).norm
      ((hρ s hs).sub (hρ t ht)).abs hb
    rwa [sub_sub_sub_cancel_left, abs_sub_comm] at h
  · intro s hs y
    have hb : ∀ m, f y ≤ qt q / 2 * rad q f (X m s) ^ 2 + 1 / 2 * ‖y - u₀ - Z m s‖ ^ 2 := by
      intro m
      have h := hS.moreau (X m s) y
      rw [hΨ] at h
      rw [hZ', sub_sub, add_sub_cancel]
      exact h
    exact le_of_tendsto_of_tendsto' tendsto_const_nhds
      ((((hρ s hs).pow 2).const_mul _).add
        (((tendsto_const_nhds.sub (hz s)).norm.pow 2).const_mul _)) hb
  · intro s hs
    have hb : ∀ m, qt q / 2 * L ^ 2 + inner ℝ (gradient f x₀) (Z m s) ≤
        qt q / 2 * rad q f (X m s) ^ 2 + 1 / 4 * ‖Z m s‖ ^ 2 := by
      intro m
      have h := hS.two_point (X m s) x₀
      have hU : Umap f (X m s) = u₀ + Z m s := by rw [hZ']; abel
      have hx : x₀ - (1 / 2 : ℝ) • u₀ = gradient f x₀ + (1 / 2 : ℝ) • u₀ := by
        rw [hu₀]; unfold Umap; module
      rw [hΨ, hΨ, ← hL, ← hu₀, hU, hx, add_sub_cancel_left, norm_add_sq_real, inner_add_left,
        real_inner_smul_left] at h
      linarith
    exact le_of_tendsto_of_tendsto'
      (tendsto_const_nhds.add (tendsto_const_nhds.inner (hz s)))
      ((((hρ s hs).pow 2).const_mul _).add (((hz s).norm.pow 2).const_mul _)) hb

end Limit

/-! ## Cylindrical projection (Step 2.4) -/

section Cyl

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- `v ↦ (⟨v, e⟩, ‖v − ⟨v, e⟩ e‖) ∈ ℝ × [0, ∞)`. -/
noncomputable def cyl (e v : E) : E2 := !₂[inner ℝ v e, ‖v - (inner ℝ v e : ℝ) • e‖]

theorem norm_sq_decomp {e : E} (he : ‖e‖ = 1) (v : E) :
    ‖v‖ ^ 2 = (inner ℝ v e : ℝ) ^ 2 + ‖v - (inner ℝ v e : ℝ) • e‖ ^ 2 := by
  rw [norm_sub_sq_real, inner_smul_right, norm_smul, he, Real.norm_eq_abs, mul_one, sq_abs]
  ring

/-- The projection preserves distances to the axis `ℝ e`. -/
theorem cyl_sub_axis {e : E} (he : ‖e‖ = 1) (v : E) (α : ℝ) :
    ‖cyl e v - !₂[α, 0]‖ = ‖v - α • e‖ := by
  unfold cyl
  rw [vec2_sub, norm_vec2, ← Real.sqrt_sq (norm_nonneg (v - α • e))]
  congr 1
  have h := norm_sq_decomp he v
  rw [norm_sub_sq_real, inner_smul_right, norm_smul, he, Real.norm_eq_abs, mul_one, sq_abs]
  nlinarith

/-- The projection is 1-Lipschitz. -/
theorem cyl_dist_le {e : E} (he : ‖e‖ = 1) (v v' : E) : ‖cyl e v - cyl e v'‖ ≤ ‖v - v'‖ := by
  unfold cyl
  rw [vec2_sub, norm_vec2, Real.sqrt_le_iff]
  refine ⟨norm_nonneg _, ?_⟩
  have h := norm_sq_decomp he (v - v')
  have h2 : v - v' - (inner ℝ (v - v') e : ℝ) • e =
      (v - (inner ℝ v e : ℝ) • e) - (v' - (inner ℝ v' e : ℝ) • e) := by
    rw [inner_sub_left]; module
  have h3 := abs_norm_sub_norm_le (v - (inner ℝ v e : ℝ) • e) (v' - (inner ℝ v' e : ℝ) • e)
  have h4 := pow_le_pow_left₀ (abs_nonneg _) h3 2
  rw [sq_abs, ← h2] at h4
  rw [h, ← inner_sub_left]
  linarith

theorem cyl_zero (e : E) : cyl e 0 = 0 := by
  unfold cyl
  ext i; fin_cases i <;> simp

end Cyl

/-! ## The normalised case `‖∇f(x₀)‖ = 1` -/

section Normalised

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
  [ProperSpace E]
variable {q : ℝ} {f : E → ℝ}

/-- Lemma L1(2) for a function with `StepFacts`, at a point with `‖∇f(x₀)‖ = 1`. -/
theorem L1_normalised (hq0 : 0 < q) (hq1 : q < 1) (hS : StepFacts q f) (x₀ : E)
    (h1 : ‖gradient f x₀‖ = 1) (γ : ℝ) :
    ∃ L, 0 ≤ L ∧ L ≤ 1 / qt q ∧ f x₀ = f0 q L ∧
      ∃ w : ℝ → E2, w 0 = 0 ∧ LipschitzOnWith 1 w (Icc 0 L) ∧
        (∀ s ∈ Icc 0 L, 0 ≤ w s 1) ∧
        (∀ s ∈ Icc 0 L, Rbar q L s ≤ ‖w s - twoE1‖) ∧
        ∀ s ∈ Icc 0 L, f (x₀ - γ • gradient f x₀) ≤
          qt q / 2 * (L - s) ^ 2 + 1 / 2 * ‖w s - x1 γ‖ ^ 2 := by
  have hqt := qt_pos hq0 hq1
  obtain ⟨z, hz0, hzL, hzM, hzT⟩ := exists_curve hq0 hq1 hS x₀ h1
  have hΨ : Psi f x₀ = qt q / 2 * rad q f x₀ ^ 2 := psi_eq_rad hq0 hq1 hS x₀
  have hL0 := rad_nonneg q f x₀
  obtain ⟨L, hL⟩ : ∃ L : ℝ, L = rad q f x₀ := ⟨_, rfl⟩
  obtain ⟨e, he⟩ : ∃ e : E, e = gradient f x₀ := ⟨_, rfl⟩
  rw [← he] at h1 hzT ⊢
  rw [← hL] at hΨ hL0 hzL hzM hzT
  refine ⟨L, hL0, ?_, ?_, fun s => cyl e (z s), ?_, ?_, ?_, ?_, ?_⟩
  · have h := hS.dual_pl x₀
    rw [← he, h1, hΨ] at h
    rw [le_div_iff₀ hqt]
    have h2 : (L * qt q) ^ 2 ≤ 1 := by nlinarith
    exact (sq_le_one_iff₀ (by positivity)).1 h2
  · have h : Psi f x₀ = f x₀ - 1 / 2 * ‖gradient f x₀‖ ^ 2 := rfl
    rw [← he, h1, hΨ] at h
    unfold f0
    linarith
  · show cyl e (z 0) = 0
    rw [hz0, cyl_zero]
  · rw [lipschitzOnWith_iff_dist_le_mul]
    intro s hs t ht
    rw [dist_eq_norm, Real.dist_eq, NNReal.coe_one, one_mul]
    exact (cyl_dist_le h1 _ _).trans (hzL s hs t ht)
  · intro s _
    show 0 ≤ cyl e (z s) 1
    unfold cyl
    simp
  · intro s hs
    have hT := hzT s hs
    show Rbar q L s ≤ ‖cyl e (z s) - twoE1‖
    rw [twoE1, cyl_sub_axis h1, Rbar_eq]
    have hn : ‖z s - (2 : ℝ) • e‖ ^ 2 = ‖z s‖ ^ 2 - 4 * inner ℝ e (z s) + 4 := by
      rw [norm_sub_sq_real, inner_smul_right, norm_smul, h1, real_inner_comm]
      norm_num
      ring
    have h2 : sqrt (1 + qt q / 2 * (s * (2 * L - s))) ≤ ‖z s - (2 : ℝ) • e‖ / 2 := by
      rw [Real.sqrt_le_iff]
      refine ⟨by positivity, ?_⟩
      nlinarith
    linarith
  · intro s hs
    have hM := hzM s hs (x₀ - γ • e)
    show f (x₀ - γ • e) ≤ qt q / 2 * (L - s) ^ 2 + 1 / 2 * ‖cyl e (z s) - x1 γ‖ ^ 2
    rw [x1, cyl_sub_axis h1]
    have h2 : x₀ - γ • e - Umap f x₀ - z s = -(z s - (1 - γ) • e) := by
      rw [he]; unfold Umap; module
    rw [h2, norm_neg] at hM
    exact hM

end Normalised

/-! ## Scaling (Step 2.1) -/

section Scaling

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
variable {q : ℝ} {f : E → ℝ}

/-- `∇[y ↦ r⁻² f(r y)] = r⁻¹ ∇f(r y)`. -/
theorem gradient_rescale (hf : Differentiable ℝ f) {r : ℝ} (hr : r ≠ 0) (y : E) :
    gradient (fun y => r⁻¹ ^ 2 * f (r • y)) y = r⁻¹ • gradient f (r • y) := by
  apply HasGradientAt.gradient
  rw [hasGradientAt_iff_hasFDerivAt]
  have h1 : HasFDerivAt f (InnerProductSpace.toDual ℝ E (gradient f (r • y))) (r • y) :=
    hasGradientAt_iff_hasFDerivAt.1 (hf (r • y)).hasGradientAt
  have h2 : HasFDerivAt (fun y : E => r • y) (r • ContinuousLinearMap.id ℝ E) y :=
    (hasFDerivAt_id y).const_smul r
  have h3 := (h1.comp y h2).const_mul (r⁻¹ ^ 2)
  have h4 : HasFDerivAt (fun y => r⁻¹ ^ 2 * f (r • y))
      (r⁻¹ ^ 2 • (InnerProductSpace.toDual ℝ E (gradient f (r • y))).comp
        (r • ContinuousLinearMap.id ℝ E)) y := h3
  refine h4.congr_fderiv ?_
  ext v
  simp only [smul_apply, ContinuousLinearMap.comp_apply,
    ContinuousLinearMap.id_apply, InnerProductSpace.toDual_apply_apply, real_inner_smul_left,
    real_inner_smul_right, smul_eq_mul]
  field_simp

/-- `F_PL` is invariant under `f ↦ r⁻² f(r ·)`. -/
theorem FPL.rescale (hf : FPL q f) {r : ℝ} (hr : 0 < r) :
    FPL q (fun y => r⁻¹ ^ 2 * f (r • y)) := by
  have hri : 0 < r⁻¹ := inv_pos.2 hr
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · have := hf.diff
    fun_prop
  · intro x y
    rw [gradient_rescale hf.diff hr.ne', gradient_rescale hf.diff hr.ne', ← smul_sub, norm_smul,
      Real.norm_eq_abs, abs_of_pos hri]
    have h := hf.smooth (r • x) (r • y)
    rw [← smul_sub, norm_smul, Real.norm_eq_abs, abs_of_pos hr] at h
    calc r⁻¹ * ‖gradient f (r • x) - gradient f (r • y)‖ ≤ r⁻¹ * (r * ‖x - y‖) :=
          mul_le_mul_of_nonneg_left h hri.le
      _ = ‖x - y‖ := by field_simp
  · intro x
    exact mul_nonneg (sq_nonneg _) (hf.nonneg _)
  · intro ε hε
    obtain ⟨x, hx⟩ := hf.inf_zero (ε * r ^ 2) (by positivity)
    refine ⟨r⁻¹ • x, ?_⟩
    show r⁻¹ ^ 2 * f (r • r⁻¹ • x) < ε
    rw [smul_inv_smul₀ hr.ne', inv_pow, inv_mul_lt_iff₀ (by positivity)]
    linarith
  · intro x
    rw [gradient_rescale hf.diff hr.ne', norm_smul, Real.norm_eq_abs, abs_of_pos hri, mul_pow]
    have h := mul_le_mul_of_nonneg_left (hf.pl (r • x)) (sq_nonneg r⁻¹)
    show 2 * q * (r⁻¹ ^ 2 * f (r • x)) ≤ r⁻¹ ^ 2 * ‖gradient f (r • x)‖ ^ 2
    linarith

end Scaling

/-! ## Lemma L1(2) -/

/-- **Lemma L1(2)** from the step facts. -/
theorem L1Statement_of_stepFacts {q : ℝ} (hq0 : 0 < q) (hq1 : q < 1)
    (hSF : ∀ (d : ℕ) (f : EuclideanSpace ℝ (Fin d) → ℝ), FPL q f → StepFacts q f) :
    L1Statement q := by
  intro d f hf x₀ hfx γ
  obtain ⟨r, hr⟩ : ∃ r : ℝ, r = ‖gradient f x₀‖ := ⟨_, rfl⟩
  have hr0 : 0 < r := by
    have h := hf.pl x₀
    rw [← hr] at h
    have h2 : 0 < 2 * q * f x₀ := by positivity
    have h3 : 0 ≤ r := by rw [hr]; exact norm_nonneg _
    by_contra hc
    have h4 : r = 0 := le_antisymm (not_lt.1 hc) h3
    rw [h4] at h
    linarith
  have hri : 0 < r⁻¹ := inv_pos.2 hr0
  obtain ⟨fh, hfh⟩ : ∃ fh : EuclideanSpace ℝ (Fin d) → ℝ, fh = fun y => r⁻¹ ^ 2 * f (r • y) :=
    ⟨_, rfl⟩
  have hfh' : FPL q fh := by rw [hfh]; exact hf.rescale hr0
  have hS := hSF d fh hfh'
  have hg : gradient fh (r⁻¹ • x₀) = r⁻¹ • gradient f x₀ := by
    rw [hfh, gradient_rescale hf.diff hr0.ne', smul_inv_smul₀ hr0.ne']
  have h1 : ‖gradient fh (r⁻¹ • x₀)‖ = 1 := by
    rw [hg, norm_smul, Real.norm_eq_abs, abs_of_pos hri, ← hr]
    field_simp
  obtain ⟨L, hL0, hL1, hfL, w, hw0, hwL, hw2, hwR, hwU⟩ :=
    L1_normalised hq0 hq1 hS (r⁻¹ • x₀) h1 γ
  have hval : ∀ y, fh (r⁻¹ • y) = r⁻¹ ^ 2 * f y := by
    intro y; rw [hfh]; show r⁻¹ ^ 2 * f (r • r⁻¹ • y) = _; rw [smul_inv_smul₀ hr0.ne']
  have hscale : ∀ a b : ℝ, r⁻¹ ^ 2 * a ≤ b → a ≤ r ^ 2 * b := by
    intro a b h
    have h2 := mul_le_mul_of_nonneg_left h (sq_nonneg r)
    have h3 : r ^ 2 * (r⁻¹ ^ 2 * a) = a := by field_simp
    linarith
  refine ⟨L, hL0, hL1, ?_, w, hw0, hwL, hw2, hwR, ?_⟩
  · rw [hval] at hfL
    rw [← hr, ← hfL]
    field_simp
  · intro s hs
    have h := hwU s hs
    rw [hg, smul_comm γ r⁻¹, ← smul_sub, hval] at h
    rw [← hr]
    exact hscale _ _ h

end PLRate

#print axioms PLRate.L1Statement_of_stepFacts
