/-
The single-step facts of the proximal scheme of Lemma L1(2), Step 2.2 and the first half of
Step 2.3 (paper/main.tex, proof of Theorem L1 Part (2)): `FPL q f → StepFacts q f`.

Everything is phrased with `f` and `∇f` (see the dictionary in `StepFacts.lean`); the
supporting smoothness lemmas are in `Smooth.lean`.

The sharp step bound (sharp-step) is proved, as in the paper, by the comparison inequalities `(1/2τ₂)(r(τ₂)² − r(τ₁)²) ≤ g(τ₁) − g(τ₂)` and `r(τ)²/τ² ≥ 2q̃ g(τ)`, and the
following bookkeeping: for `W(τ) := √(2/q̃)·√g(τ) + r(τ)` they give
`W(τ₂) − W(τ₁) ≤ ((τ₂ − τ₁)/τ₂)(r(τ₂) − r(τ₁))` for all `0 < τ₁ < τ₂ ≤ η` (`sharp_incr`),
and summing this over a uniform grid of `[ε, η]` and refining the grid gives `W(η) ≤ W(ε)`
(`le_of_telescope`).  Letting `ε → 0⁺` with `r(ε) ≤ √(2εψ(u_k))`, `g(ε) ≤ ψ(u_k)` gives the
bound.  No continuity of `r`, `g` and no case distinction on the zero set of `g` is needed.
-/
import Mathlib
import PLRate.StepFacts
import PLRate.Smooth

namespace PLRate

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
variable {q : ℝ} {f : E → ℝ}

/-! ## Two real-variable lemmas -/

/-- The one-step inequality behind (sharp-step): with `k = √(2q̃)`, `G_i = g(τ_i)`,
`r_i = r(τ_i)`. -/
theorem sharp_incr {k τ₁ τ₂ G₁ G₂ r₁ r₂ : ℝ} (hk : 0 < k) (hτ₁ : 0 < τ₁) (hτ : τ₁ < τ₂)
    (hG₂ : 0 ≤ G₂) (hr₁ : 0 ≤ r₁) (hr : r₁ ≤ r₂)
    (hlow : (r₂ ^ 2 - r₁ ^ 2) / (2 * τ₂) ≤ G₁ - G₂)
    (hpl : k ^ 2 * τ₁ ^ 2 * G₁ ≤ r₁ ^ 2) :
    (2 / k * √G₂ + r₂) - (2 / k * √G₁ + r₁) ≤ (τ₂ - τ₁) / τ₂ * (r₂ - r₁) := by
  have hτ₂ : 0 < τ₂ := hτ₁.trans hτ
  have hd : 0 ≤ r₂ ^ 2 - r₁ ^ 2 := by nlinarith
  have hG : G₂ ≤ G₁ := by
    have : 0 ≤ (r₂ ^ 2 - r₁ ^ 2) / (2 * τ₂) := div_nonneg hd (by linarith)
    linarith
  have hG₁ : 0 ≤ G₁ := hG₂.trans hG
  have hlow' : r₂ ^ 2 - r₁ ^ 2 ≤ (G₁ - G₂) * (2 * τ₂) := by
    rwa [div_le_iff₀ (by linarith)] at hlow
  have ha : 0 ≤ √G₁ := Real.sqrt_nonneg _
  have hb : 0 ≤ √G₂ := Real.sqrt_nonneg _
  have ha2 : √G₁ ^ 2 = G₁ := Real.sq_sqrt hG₁
  have hb2 : √G₂ ^ 2 = G₂ := Real.sq_sqrt hG₂
  have hab : √G₂ ≤ √G₁ := Real.sqrt_le_sqrt hG
  generalize √G₁ = a at ha ha2 hab ⊢
  generalize √G₂ = b at hb hb2 hab ⊢
  have hkr : k * τ₁ * a ≤ r₁ := by
    have h2 : (k * τ₁ * a) ^ 2 ≤ r₁ ^ 2 := by rw [mul_pow, mul_pow, ha2]; exact hpl
    by_contra hc
    push Not at hc
    nlinarith [mul_pos (sub_pos.2 hc) (add_pos_of_pos_of_nonneg (hr₁.trans_lt hc) hr₁)]
  have key : k * τ₁ * (r₂ - r₁) ≤ 2 * τ₂ * (a - b) := by
    rcases ha.eq_or_lt with h0 | hpos
    · have hb0 : b = 0 := le_antisymm (h0 ▸ hab) hb
      have hG1 : G₁ = 0 := by rw [← ha2, ← h0]; ring
      have hG2 : G₂ = 0 := by rw [← hb2, hb0]; ring
      have hrr : r₂ ≤ r₁ := by
        by_contra hc
        push Not at hc
        rw [hG1, hG2] at hlow'
        nlinarith [mul_pos (sub_pos.2 hc) (add_pos_of_nonneg_of_pos hr₁ (hr₁.trans_lt hc))]
      have hrr' : r₂ - r₁ = 0 := by linarith
      rw [hrr', ← h0, hb0]
      simp
    · have h1 : a ^ 2 - b ^ 2 ≤ (a - b) * (2 * a) := by nlinarith [sq_nonneg (a - b)]
      have h2 : (r₂ - r₁) * (2 * r₁) ≤ r₂ ^ 2 - r₁ ^ 2 := by nlinarith [sq_nonneg (r₂ - r₁)]
      have h3 : (r₂ - r₁) * (2 * (k * τ₁ * a)) ≤ (r₂ - r₁) * (2 * r₁) :=
        mul_le_mul_of_nonneg_left (by linarith) (by linarith)
      have h4 : (a ^ 2 - b ^ 2) * (2 * τ₂) ≤ (a - b) * (2 * a) * (2 * τ₂) :=
        mul_le_mul_of_nonneg_right h1 (by linarith)
      have h5 : (2 * a) * (k * τ₁ * (r₂ - r₁)) ≤ (2 * a) * (2 * τ₂ * (a - b)) := by
        rw [ha2, hb2] at h4
        linarith
      exact le_of_mul_le_mul_left h5 (by linarith)
  have h6 : τ₁ / τ₂ * (r₂ - r₁) ≤ 2 / k * (a - b) := by
    rw [div_mul_eq_mul_div, div_mul_eq_mul_div, div_le_div_iff₀ hτ₂ hk]
    nlinarith
  have h7 : (τ₂ - τ₁) / τ₂ = 1 - τ₁ / τ₂ := by field_simp
  rw [h7]
  linarith

/-- If `W(t) − W(s) ≤ ((t − s)/t)(r(t) − r(s))` for `a ≤ s < t ≤ b` with `r` nondecreasing,
then `W(b) ≤ W(a)` (sum over a uniform grid and refine). -/
theorem le_of_telescope {W r : ℝ → ℝ} {a b : ℝ} (ha : 0 < a) (hab : a ≤ b)
    (hr : ∀ s t, a ≤ s → s ≤ t → t ≤ b → r s ≤ r t)
    (hW : ∀ s t, a ≤ s → s < t → t ≤ b → W t - W s ≤ (t - s) / t * (r t - r s)) :
    W b ≤ W a := by
  rcases hab.eq_or_lt with rfl | hlt
  · exact le_rfl
  have hrab := hr a b le_rfl hab le_rfl
  have hC : 0 ≤ (b - a) * (r b - r a) / a :=
    div_nonneg (mul_nonneg (by linarith) (by linarith)) ha.le
  have key : ∀ N : ℕ, 0 < N → W b - W a ≤ (b - a) * (r b - r a) / a / N := by
    intro N hN
    have hNpos : (0 : ℝ) < N := Nat.cast_pos.2 hN
    obtain ⟨h, hh⟩ : ∃ h : ℝ, h = (b - a) / N := ⟨_, rfl⟩
    have hhpos : 0 < h := by rw [hh]; exact div_pos (by linarith) hNpos
    have hNh : (N : ℝ) * h = b - a := by rw [hh]; field_simp
    have step : ∀ i : ℕ, i ≤ N →
        W (a + i * h) - W a ≤ h / a * (r (a + i * h) - r a) := by
      intro i
      induction i with
      | zero => intro _; simp
      | succ i ih =>
        intro hi
        have ih' := ih (Nat.le_of_succ_le hi)
        have hiN : ((i : ℝ) + 1) * h ≤ b - a := by
          rw [← hNh]
          exact mul_le_mul_of_nonneg_right (by exact_mod_cast hi) hhpos.le
        have hi0 : (0 : ℝ) ≤ i := Nat.cast_nonneg i
        have hih : 0 ≤ (i : ℝ) * h := mul_nonneg hi0 hhpos.le
        simp only [Nat.cast_add, Nat.cast_one]
        have hs : a ≤ a + i * h := by linarith
        have hst : a + i * h < a + ((i : ℝ) + 1) * h := by linarith
        have ht : a + ((i : ℝ) + 1) * h ≤ b := by linarith
        have h1 := hW _ _ hs hst ht
        have h2 := hr _ _ hs hst.le ht
        have h3 : (a + ((i : ℝ) + 1) * h - (a + i * h)) / (a + ((i : ℝ) + 1) * h) ≤ h / a := by
          have e : a + ((i : ℝ) + 1) * h - (a + i * h) = h := by ring
          rw [e]
          exact div_le_div_of_nonneg_left hhpos.le ha (hs.trans hst.le)
        have h4 := h1.trans (mul_le_mul_of_nonneg_right h3 (sub_nonneg.2 h2))
        have e1 : h / a * (r (a + ((i : ℝ) + 1) * h) - r a) =
            h / a * (r (a + ((i : ℝ) + 1) * h) - r (a + i * h)) +
              h / a * (r (a + i * h) - r a) := by ring
        rw [e1]
        linarith
    have hfin := step N le_rfl
    rw [hNh, add_sub_cancel] at hfin
    refine hfin.trans (le_of_eq ?_)
    rw [hh]
    ring
  by_contra hcon
  push Not at hcon
  have hd : 0 < W b - W a := by linarith
  obtain ⟨N, hN⟩ := exists_nat_gt ((b - a) * (r b - r a) / a / (W b - W a))
  have hNposR : (0 : ℝ) < N := lt_of_le_of_lt (div_nonneg hC hd.le) hN
  have hNpos : 0 < N := Nat.cast_pos.1 hNposR
  have h1 := key N hNpos
  rw [div_lt_iff₀ hd] at hN
  have h2 : (b - a) * (r b - r a) / a / N < W b - W a := by
    rw [div_lt_iff₀ hNposR]
    linarith [mul_comm (N : ℝ) (W b - W a)]
  linarith

/-! ## The step facts -/

/-- `u(x) − u(x') = η ∇f(x')` for a proximal step. -/
theorem umap_sub_of_step {x x' : E} {η : ℝ}
    (hx' : Umap f x' + η • gradient f x' = Umap f x) :
    Umap f x - Umap f x' = η • gradient f x' := by
  rw [← hx']; abel

/-- (geom-decay) (Step 2.2–2.3). -/
theorem FPL.step_decay (hq0 : 0 < q) (hq1 : q < 1) (hf : FPL q f) (x x' : E) (η : ℝ)
    (hη0 : 0 < η) (hη1 : η < 1) (hx' : Umap f x' + η • gradient f x' = Umap f x) :
    (1 + 2 * qt q * η * (1 - η / 4)) * Psi f x' ≤ Psi f x := by
  have hqt : 0 < qt q := div_pos hq0 (by linarith)
  have h := hf.jopt hη0 hx' x
  have hd := hf.dual_pl hq1 x'
  rw [sub_self, norm_zero, norm_sub_rev (Umap f x'), umap_sub_of_step hx', norm_smul,
    Real.norm_of_nonneg hη0.le] at h
  generalize ‖gradient f x'‖ = n at h hd
  have e : 1 / (2 * η) * (η * n) ^ 2 + (1 / (2 * η) - 1 / 4) * (η * n) ^ 2 =
      η * (1 - η / 4) * n ^ 2 := by
    field_simp; ring
  have h' : Psi f x' + η * (1 - η / 4) * n ^ 2 ≤ Psi f x := by linarith
  have hc : 0 ≤ η * (1 - η / 4) := mul_nonneg hη0.le (by linarith)
  have := mul_le_mul_of_nonneg_left hd hc
  linarith

/-- `(1 − η/2) ‖∇f(x')‖ ≤ ‖∇f(x)‖` (Step 2.2–2.3). -/
theorem FPL.step_grad (hf : FPL q f) (x x' : E) (η : ℝ)
    (hη0 : 0 < η) (hx' : Umap f x' + η • gradient f x' = Umap f x) :
    (1 - η / 2) * ‖gradient f x'‖ ≤ ‖gradient f x‖ := by
  have h := hf.mono x x'
  have hcs := real_inner_le_norm (gradient f x) (gradient f x')
  rw [umap_sub_of_step hx', norm_smul, Real.norm_of_nonneg hη0.le, real_inner_smul_right,
    inner_sub_left, real_inner_self_eq_norm_sq] at h
  generalize inner ℝ (gradient f x) (gradient f x') = c at h hcs
  have hn' := norm_nonneg (gradient f x')
  have hn := norm_nonneg (gradient f x)
  generalize ‖gradient f x'‖ = n' at h hcs hn' ⊢
  generalize ‖gradient f x‖ = n at h hcs hn ⊢
  rcases hn'.eq_or_lt with h0 | hpos
  · rw [← h0, mul_zero]
    exact hn
  · have h1 : η * ((1 - η / 2) * n' * n') ≤ η * (n * n') := by nlinarith
    have h2 : (1 - η / 2) * n' * n' ≤ n * n' := le_of_mul_le_mul_left h1 hη0
    exact le_of_mul_le_mul_right h2 hpos

/-- `ψ(u_k) − ψ(u_{k+1}) ≤ η v_k v_{k+1} + (η²/4) v_{k+1}²` (Step 2.2–2.3). -/
theorem FPL.step_upper (hf : FPL q f) (x x' : E) (η : ℝ)
    (hη0 : 0 < η) (hx' : Umap f x' + η • gradient f x' = Umap f x) :
    Psi f x - Psi f x' ≤
      η * ‖gradient f x‖ * ‖gradient f x'‖ + η ^ 2 / 4 * ‖gradient f x'‖ ^ 2 := by
  have h := hf.two_point x' x
  have hcs := mul_le_mul_of_nonneg_left
    (real_inner_le_norm (gradient f x) (gradient f x')) hη0.le
  have eU : Umap f x' = Umap f x - η • gradient f x' := by
    rw [← umap_sub_of_step hx']; abel
  have ex : x - (1 / 2 : ℝ) • Umap f x = gradient f x + (1 / 2 : ℝ) • Umap f x := by
    simp only [Umap]; module
  rw [eU, ex] at h
  generalize Umap f x = v at h
  generalize gradient f x = p at h hcs ⊢
  generalize gradient f x' = p' at h hcs ⊢
  generalize Psi f x = a at h ⊢
  generalize Psi f x' = b at h ⊢
  simp only [← real_inner_self_eq_norm_sq, inner_sub_left, inner_sub_right, inner_add_left,
    real_inner_smul_left, real_inner_smul_right] at h ⊢
  have c1 := real_inner_comm v p'
  rw [c1] at h
  linarith

/-- (sharp-step) (Step 2.2–2.3). -/
theorem FPL.step_sharp (hq0 : 0 < q) (hq1 : q < 1) (hf : FPL q f) (x x' : E) (η : ℝ)
    (hη0 : 0 < η) (hη1 : η < 1) (hx' : Umap f x' + η • gradient f x' = Umap f x) :
    ‖Umap f x - Umap f x'‖ ≤
      Real.sqrt (2 / qt q) * (Real.sqrt (Psi f x) - Real.sqrt (Psi f x')) := by
  have hqt : 0 < qt q := div_pos hq0 (by linarith)
  -- the proximal points `X τ` of `u(x)` for every `τ ∈ (0, 1]`
  have hex : ∀ τ : ℝ, ∃ X : E, 0 < τ → τ ≤ 1 →
      Umap f X + τ • gradient f X = Umap f x := by
    intro τ
    by_cases h : 0 < τ ∧ τ ≤ 1
    · obtain ⟨X, hX⟩ := hf.exists_prox (Umap f x) τ h.1 h.2
      exact ⟨X, fun _ _ => hX⟩
    · exact ⟨x, fun h0 h1 => absurd ⟨h0, h1⟩ h⟩
  choose X hX using hex
  have hXη : X η = x' := hf.prox_unique hη0 hη1.le ((hX η hη0 hη1.le).trans hx'.symm)
  -- the constant `k = √(2q̃)`, `√(2/q̃) = 2/k`
  obtain ⟨k, hkdef⟩ : ∃ k : ℝ, k = √(2 * qt q) := ⟨_, rfl⟩
  have hkpos : 0 < k := by rw [hkdef]; exact Real.sqrt_pos.2 (by positivity)
  have hk2 : k ^ 2 = 2 * qt q := by rw [hkdef]; exact Real.sq_sqrt (by positivity)
  have hc : √(2 / qt q) = 2 / k := by
    have e : 2 / qt q = (2 / k) ^ 2 := by
      rw [div_pow, hk2]; field_simp
    rw [e]
    exact Real.sqrt_sq (by positivity)
  -- `r(τ) = ‖v(τ) − u‖`, `G(τ) = ψ(v(τ))`
  obtain ⟨r, hr_def⟩ : ∃ r : ℝ → ℝ, ∀ τ, r τ = ‖Umap f (X τ) - Umap f x‖ :=
    ⟨_, fun _ => rfl⟩
  obtain ⟨G, hG_def⟩ : ∃ G : ℝ → ℝ, ∀ τ, G τ = Psi f (X τ) := ⟨_, fun _ => rfl⟩
  have hr0 : ∀ τ, 0 ≤ r τ := fun τ => by rw [hr_def]; exact norm_nonneg _
  have hG0 : ∀ τ, 0 ≤ G τ := fun τ => by rw [hG_def]; exact hf.psi_nonneg _
  have hΨ0 : 0 ≤ Psi f x := hf.psi_nonneg x
  -- (c) `r(τ)² ≥ 2q̃ τ² G(τ)`
  have hpl : ∀ τ, 0 < τ → τ ≤ 1 → k ^ 2 * τ ^ 2 * G τ ≤ r τ ^ 2 := by
    intro τ h0 h1
    have h := hf.dual_pl hq1 (X τ)
    have e : Umap f (X τ) - Umap f x = -(τ • gradient f (X τ)) := by
      rw [← hX τ h0 h1]; abel
    rw [hr_def, hG_def, e, norm_neg, norm_smul, Real.norm_of_nonneg h0.le, hk2, mul_pow]
    have := mul_le_mul_of_nonneg_left h (sq_nonneg τ)
    linarith
  -- (a) `G(τ) ≤ ψ(u)`, `r(τ)² ≤ 2τψ(u)`
  have hbase : ∀ τ, 0 < τ → τ ≤ 1 → G τ ≤ Psi f x ∧ r τ ^ 2 ≤ 2 * τ * Psi f x := by
    intro τ h0 h1
    have h := hf.jopt h0 (hX τ h0 h1) x
    rw [sub_self, norm_zero, norm_sub_rev (Umap f x), ← hr_def, ← hG_def] at h
    have hA : 1 / 4 ≤ 1 / (2 * τ) - 1 / 4 := by
      have : 1 / 2 ≤ 1 / (2 * τ) := by
        rw [div_le_div_iff₀ (by norm_num) (by linarith)]; linarith
      linarith
    have hA' : 0 ≤ (1 / (2 * τ) - 1 / 4) * r τ ^ 2 :=
      mul_nonneg (by linarith) (sq_nonneg _)
    have hB : 0 ≤ 1 / (2 * τ) * r τ ^ 2 := mul_nonneg (by positivity) (sq_nonneg _)
    refine ⟨by linarith, ?_⟩
    have h2 : 1 / (2 * τ) * r τ ^ 2 ≤ Psi f x := by linarith [hG0 τ]
    have h3 := mul_le_mul_of_nonneg_left h2 (by linarith : (0 : ℝ) ≤ 2 * τ)
    have e : 2 * τ * (1 / (2 * τ) * r τ ^ 2) = r τ ^ 2 := by field_simp
    linarith
  -- (b) comparison of two proximal points
  have hcmp : ∀ s t, 0 < s → s < t → t ≤ 1 →
      r s ≤ r t ∧ (r t ^ 2 - r s ^ 2) / (2 * t) ≤ G s - G t := by
    intro s t hs hst ht
    have ht0 : 0 < t := hs.trans hst
    have hs1 : s ≤ 1 := hst.le.trans ht
    have h1 := hf.jopt hs (hX s hs hs1) (X t)
    have h2 := hf.jopt ht0 (hX t ht0 ht) (X s)
    rw [← hr_def, ← hr_def, ← hG_def, ← hG_def] at h1 h2
    have hA1 : 0 ≤ (1 / (2 * s) - 1 / 4) * ‖Umap f (X t) - Umap f (X s)‖ ^ 2 := by
      refine mul_nonneg ?_ (sq_nonneg _)
      have : 1 / 2 ≤ 1 / (2 * s) := by
        rw [div_le_div_iff₀ (by norm_num) (by linarith)]; linarith
      linarith
    have hA2 : 0 ≤ (1 / (2 * t) - 1 / 4) * ‖Umap f (X s) - Umap f (X t)‖ ^ 2 := by
      refine mul_nonneg ?_ (sq_nonneg _)
      have : 1 / 2 ≤ 1 / (2 * t) := by
        rw [div_le_div_iff₀ (by norm_num) (by linarith)]; linarith
      linarith
    have hlow : (r t ^ 2 - r s ^ 2) / (2 * t) ≤ G s - G t := by
      have e : (r t ^ 2 - r s ^ 2) / (2 * t) =
          1 / (2 * t) * r t ^ 2 - 1 / (2 * t) * r s ^ 2 := by ring
      rw [e]; linarith
    refine ⟨?_, hlow⟩
    have hAB : 1 / (2 * t) < 1 / (2 * s) := by
      rw [div_lt_div_iff₀ (by linarith) (by linarith)]; linarith
    have h3 : (1 / (2 * s) - 1 / (2 * t)) * r s ^ 2 ≤
        (1 / (2 * s) - 1 / (2 * t)) * r t ^ 2 := by linarith
    have h4 : r s ^ 2 ≤ r t ^ 2 := le_of_mul_le_mul_left h3 (by linarith)
    by_contra hc'
    push Not at hc'
    nlinarith [mul_pos (sub_pos.2 hc') (add_pos_of_pos_of_nonneg ((hr0 t).trans_lt hc') (hr0 t))]
  -- `W(η) ≤ W(ε)` for every `ε ∈ (0, η)`
  have hmono : ∀ ε, 0 < ε → ε < η →
      2 / k * √(G η) + r η ≤ 2 / k * √(G ε) + r ε := by
    intro ε hε hεη
    refine le_of_telescope (W := fun τ => 2 / k * √(G τ) + r τ) (r := r) hε hεη.le ?_ ?_
    · intro s t hs hst ht
      rcases hst.eq_or_lt with rfl | hlt
      · exact le_rfl
      · exact (hcmp s t (hε.trans_le hs) hlt (ht.trans hη1.le)).1
    · intro s t hs hst ht
      have hs0 : 0 < s := hε.trans_le hs
      have ht1 : t ≤ 1 := ht.trans hη1.le
      obtain ⟨h1, h2⟩ := hcmp s t hs0 hst ht1
      exact sharp_incr hkpos hs0 hst (hG0 t) (hr0 s) h1 h2 (hpl s hs0 (hst.le.trans ht1))
  -- `ε → 0⁺`
  have hD : ∀ ε, 0 < ε → ε < η →
      r η + 2 / k * √(G η) - 2 / k * √(Psi f x) ≤ √(2 * ε * Psi f x) := by
    intro ε hε hεη
    have h1 := hmono ε hε hεη
    obtain ⟨h2, h3⟩ := hbase ε hε (hεη.le.trans hη1.le)
    have h4 : √(G ε) ≤ √(Psi f x) := Real.sqrt_le_sqrt h2
    have h5 : r ε ≤ √(2 * ε * Psi f x) := by
      have := Real.sqrt_le_sqrt h3
      rwa [Real.sqrt_sq (hr0 ε)] at this
    have h6 : 2 / k * √(G ε) ≤ 2 / k * √(Psi f x) :=
      mul_le_mul_of_nonneg_left h4 (by positivity)
    linarith
  have hfinal : r η + 2 / k * √(G η) - 2 / k * √(Psi f x) ≤ 0 := by
    by_contra hcon
    push Not at hcon
    obtain ⟨D, hDdef⟩ : ∃ D : ℝ, D = r η + 2 / k * √(G η) - 2 / k * √(Psi f x) := ⟨_, rfl⟩
    rw [← hDdef] at hcon
    have hD2 : 0 < D ^ 2 := by positivity
    have hden : 0 < 4 * Psi f x + 1 := by linarith
    have hε0 : 0 < min (η / 2) (D ^ 2 / (4 * Psi f x + 1)) :=
      lt_min (by linarith) (div_pos hD2 hden)
    have hε1 : min (η / 2) (D ^ 2 / (4 * Psi f x + 1)) < η :=
      lt_of_le_of_lt (min_le_left _ _) (by linarith)
    have hε2 : min (η / 2) (D ^ 2 / (4 * Psi f x + 1)) * (4 * Psi f x + 1) ≤ D ^ 2 := by
      rw [← le_div_iff₀ hden]; exact min_le_right _ _
    have h := hD _ hε0 hε1
    rw [← hDdef] at h
    generalize min (η / 2) (D ^ 2 / (4 * Psi f x + 1)) = ε at hε0 hε2 h
    have hnn : 0 ≤ 2 * ε * Psi f x := by positivity
    have h7 : D ^ 2 ≤ 2 * ε * Psi f x := by
      have := pow_le_pow_left₀ hcon.le h 2
      rwa [Real.sq_sqrt hnn] at this
    nlinarith
  rw [hr_def, hG_def, hXη, norm_sub_rev] at hfinal
  rw [hc, mul_sub]
  linarith

/-- **The single-step facts for `f ∈ F_PL`** (`StepFacts`, the interface used by the
proximal-curve construction of Lemma L1(2)). -/
theorem FPL.stepFacts (hq0 : 0 < q) (hq1 : q < 1) (hf : FPL q f) : StepFacts q f where
  psi_nonneg := hf.psi_nonneg
  dual_pl := hf.dual_pl hq1
  moreau := hf.moreau
  two_point := hf.two_point
  exists_prox := hf.exists_prox
  step_decay := hf.step_decay hq0 hq1
  step_sharp := hf.step_sharp hq0 hq1
  step_grad := fun x x' η hη0 _ hx' => hf.step_grad x x' η hη0 hx'
  step_upper := fun x x' η hη0 _ hx' => hf.step_upper x x' η hη0 hx'

end PLRate

#print axioms PLRate.FPL.stepFacts
