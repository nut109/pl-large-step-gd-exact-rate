/-
Closed-form obstacle curve of the paper (Theorem `thm:L2`, "Lemma L2", paper/main.tex
lines 382–486), for EVERY q ∈ (0,1) and EVERY L ∈ (0, 1/q̃].

Everything in this file is real analysis about explicit functions of `s`.
Nothing here depends on the function class or on Lemma L1.
-/
import Mathlib
import PLRate.FiveLine

namespace PLRate.Curve

open Real Set Filter Topology

/-! ## Definitions (transcribed from paper/main.tex) -/

/-- `atan2(y, x)`: the argument of the point `(x, y)`, i.e. of `x + i y`.
(main.tex l.35 declares the operator; l.398 uses it as `atan2(numerator, denominator)`,
which l.401 confirms: `atan2(√α c τ, √(1-c²τ²)) = arctan(√α tan(arcsin(cτ)))` for `cτ < 1`.) -/
noncomputable def atan2 (y x : ℝ) : ℝ := Complex.arg ⟨x, y⟩

/-- `A := 1 + (q̃/2) L²`  (main.tex l.389, eq. (L2-consts)). -/
noncomputable def A (q L : ℝ) : ℝ := 1 + qt q / 2 * L ^ 2

/-- `α_q := 2q/(1+q)`  (main.tex l.391, eq. (L2-consts); also l.136, l.195). -/
noncomputable def alphaq (q : ℝ) : ℝ := 2 * q / (1 + q)

/-- `ω_q := α_q^{-1/2} = √((1+q)/(2q))`  (main.tex l.136, l.195; we take the closed form
`√((1+q)/(2q))` as the definition and prove `ω_q = (√α_q)⁻¹` as `omegaq_eq`). -/
noncomputable def omegaq (q : ℝ) : ℝ := sqrt ((1 + q) / (2 * q))

/-- `c := √( q̃ (q̃ + 1/2) / A )`  (main.tex l.393, eq. (L2-consts)). -/
noncomputable def c (q L : ℝ) : ℝ := sqrt (qt q * (qt q + 1 / 2) / A q L)

/-- `R̄(s) := 2 √( A − (q̃/2)(L−s)² )`  (main.tex l.397, eq. (Rbar-def), first form). -/
noncomputable def Rbar (q L s : ℝ) : ℝ := 2 * sqrt (A q L - qt q / 2 * (L - s) ^ 2)

/-- `F(τ) := arcsin(cτ)/√α_q − atan2( √α_q · cτ , √(1 − c²τ²) )`  (main.tex l.398, eq. (F-def)). -/
noncomputable def F (q L τ : ℝ) : ℝ :=
  arcsin (c q L * τ) / sqrt (alphaq q)
    - atan2 (sqrt (alphaq q) * (c q L * τ)) (sqrt (1 - c q L ^ 2 * τ ^ 2))

/-- `ᾱ(s) := F(L) − F(L−s)`  (main.tex l.399, eq. (zbar-def)). -/
noncomputable def abar (q L s : ℝ) : ℝ := F q L L - F q L (L - s)

/-- First coordinate of `z̄(s)`: `2 − R̄(s) cos ᾱ(s)`  (main.tex l.399, eq. (zbar-def)). -/
noncomputable def zbar1 (q L s : ℝ) : ℝ := 2 - Rbar q L s * cos (abar q L s)

/-- Second coordinate of `z̄(s)`: `R̄(s) sin ᾱ(s)`  (main.tex l.399, eq. (zbar-def)). -/
noncomputable def zbar2 (q L s : ℝ) : ℝ := Rbar q L s * sin (abar q L s)

/-- `z̄(s) := (2 − R̄(s) cos ᾱ(s), R̄(s) sin ᾱ(s))`  (main.tex l.399, eq. (zbar-def)),
as a point of the Euclidean plane. -/
noncomputable def zbar (q L s : ℝ) : EuclideanSpace ℝ (Fin 2) := !₂[zbar1 q L s, zbar2 q L s]

/-- The centre `2e₁ = (2, 0)` of the obstacle sphere. -/
noncomputable def twoE1 : EuclideanSpace ℝ (Fin 2) := !₂[2, 0]

/-- The paper's closed form for the derivative of `R̄`:
`R̄'(s) = 2 q̃ (L−s) / R̄(s)`  (main.tex l.414, Theorem L2(1)).
That this *is* the derivative of `Rbar` is theorem `hasDerivAt_Rbar`. -/
noncomputable def RbarD (q L s : ℝ) : ℝ := 2 * qt q * (L - s) / Rbar q L s

/-- The paper's closed form for `R̄''`: `R̄'' = −(2q̃ + R̄'²)/R̄`  (main.tex l.459, proof of Part (1)).
That this is the derivative of `RbarD` is theorem `hasDerivAt_RbarD`. -/
noncomputable def RbarDD (q L s : ℝ) : ℝ := -(2 * qt q + RbarD q L s ^ 2) / Rbar q L s

/-- `β(s) := arcsin(R̄'(s))`  (main.tex l.414, Theorem L2(1)). -/
noncomputable def beta (q L s : ℝ) : ℝ := arcsin (RbarD q L s)

/-- `Θ(s) := ᾱ(s) − β(s)`  (main.tex l.414, Theorem L2(1)).  The closed form
`Θ(s) = ω_q Δφ(s) − arcsin(q̃ L)` (main.tex l.132, l.968, l.477) is theorem `Theta_eq`. -/
noncomputable def Theta (q L s : ℝ) : ℝ := abar q L s - beta q L s

/-- `Δφ(s; L) := arcsin(c L) − arcsin(c (L − s))`  (main.tex l.968). -/
noncomputable def Dphi (q L s : ℝ) : ℝ := arcsin (c q L * L) - arcsin (c q L * (L - s))

/-- `σ_max(s) := R̄(s) √(1 − R̄'(s)²)`  (main.tex l.424, eq. (curvature)).
The second form `2√A √(1 − c²(L−s)²)` is theorem `sigmaMax_eq`. -/
noncomputable def sigmaMax (q L s : ℝ) : ℝ := Rbar q L s * sqrt (1 - RbarD q L s ^ 2)

/-- `κ(s) := (2q̃ + 1)/σ_max(s)`  (main.tex l.424, eq. (curvature)).
That `κ = Θ'` is theorem `hasDerivAt_Theta`. -/
noncomputable def kappa (q L s : ℝ) : ℝ := (2 * qt q + 1) / sigmaMax q L s

/-- `ν(s) := R̄'(s)/σ_max(s)`  (main.tex l.433). -/
noncomputable def nu (q L s : ℝ) : ℝ := RbarD q L s / sigmaMax q L s

/-- The paper's closed form of the unit tangent, `T(s) = (sin Θ(s), cos Θ(s))`
(main.tex l.417, eq. (frenet-frame)).  The paper *defines* `T(s) := z̄'(s)` (l.401);
that the two agree is theorem `hasDerivAt_zbar` / `hasDerivWithinAt_zbar`. -/
noncomputable def Tvec (q L s : ℝ) : EuclideanSpace ℝ (Fin 2) :=
  !₂[sin (Theta q L s), cos (Theta q L s)]

/-- `N(s) = (T₂(s), −T₁(s)) = (cos Θ(s), −sin Θ(s))`  (main.tex l.401 and l.419,
eq. (frenet-frame)). -/
noncomputable def Nvec (q L s : ℝ) : EuclideanSpace ℝ (Fin 2) :=
  !₂[cos (Theta q L s), -sin (Theta q L s)]

/-- `δ := √α_q · arcsin(q̃ L)`  (main.tex l.440, eq. (scut-formula)). -/
noncomputable def delta (q L : ℝ) : ℝ := sqrt (alphaq q) * arcsin (qt q * L)

/-- `s_cut(L) := 2L sin²(δ/2) + (√(1 − c²L²)/c) sin δ`  (main.tex l.438, eq. (scut-formula)). -/
noncomputable def scut (q L : ℝ) : ℝ :=
  2 * L * sin (delta q L / 2) ^ 2 + sqrt (1 - c q L ^ 2 * L ^ 2) / c q L * sin (delta q L)

/-- `x₁ := (1 − γ, 0)`  (main.tex l.401). -/
noncomputable def x1 (γ : ℝ) : EuclideanSpace ℝ (Fin 2) := !₂[1 - γ, 0]

/-- `ξ(u) := ⟨z̄(u) − x₁, T(u)⟩`  (main.tex l.405). -/
noncomputable def xi (q γ L u : ℝ) : ℝ := inner ℝ (zbar q L u - x1 γ) (Tvec q L u)

/-- `χ(u) := ⟨z̄(u) − x₁, N(u)⟩`  (main.tex l.407). -/
noncomputable def chi (q γ L u : ℝ) : ℝ := inner ℝ (zbar q L u - x1 γ) (Nvec q L u)

/-- `H(s) := (q̃/2)(L − s)² + ½‖z̄(s) − x₁‖²`  (main.tex l.403). -/
noncomputable def H (q γ L s : ℝ) : ℝ := qt q / 2 * (L - s) ^ 2 + 1 / 2 * ‖zbar q L s - x1 γ‖ ^ 2

variable {q γ L s : ℝ}

/-! ## Constants -/

theorem one_lt_A (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) : 1 < A q L := by
  have := qt_pos hq0 hq1
  unfold A; nlinarith [sq_pos_of_pos hL0]

theorem alphaq_pos (hq0 : 0 < q) : 0 < alphaq q := by unfold alphaq; positivity

theorem alphaq_lt_one (hq0 : 0 < q) (hq1 : q < 1) : alphaq q < 1 := by
  unfold alphaq; rw [div_lt_one (by linarith)]; linarith

/-- `α_q = 2q̃/(2q̃+1)`  (second form in eq. (L2-consts), main.tex l.391). -/
theorem alphaq_eq_qt (hq0 : 0 < q) (hq1 : q < 1) : alphaq q = 2 * qt q / (2 * qt q + 1) := by
  have h1 : (1 : ℝ) - q ≠ 0 := by linarith
  have h2 : (1 : ℝ) + q ≠ 0 := by linarith
  unfold alphaq qt; field_simp; ring

/-- `ω_q = α_q^{-1/2}`  (main.tex l.136). -/
theorem omegaq_eq : omegaq q = (sqrt (alphaq q))⁻¹ := by
  unfold omegaq alphaq
  rw [← sqrt_inv, inv_div]

theorem one_lt_omegaq (hq0 : 0 < q) (hq1 : q < 1) : 1 < omegaq q := by
  unfold omegaq
  rw [Real.lt_sqrt (by norm_num), lt_div_iff₀ (by linarith)]; linarith

theorem sqrt_alphaq_pos (hq0 : 0 < q) : 0 < sqrt (alphaq q) := sqrt_pos.2 (alphaq_pos hq0)

theorem c_sq (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) :
    c q L ^ 2 = qt q * (qt q + 1 / 2) / A q L := by
  have := qt_pos hq0 hq1
  have := one_lt_A hq0 hq1 hL0
  unfold c; rw [sq_sqrt]; positivity

theorem c_pos (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) : 0 < c q L := by
  have := qt_pos hq0 hq1
  have := one_lt_A hq0 hq1 hL0
  unfold c; apply sqrt_pos.2; positivity

/-! ## Parameter facts -/

theorem qtL_le_one (hq0 : 0 < q) (hq1 : q < 1) (hL1 : L ≤ 1 / qt q) : qt q * L ≤ 1 := by
  have ht := qt_pos hq0 hq1
  have := (le_div_iff₀ ht).1 hL1
  linarith

theorem qtL_pos (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) : 0 < qt q * L :=
  mul_pos (qt_pos hq0 hq1) hL0

/-- `c² A = q̃(q̃+1/2)`. -/
theorem c_sq_mul_A (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) :
    c q L ^ 2 * A q L = qt q * (qt q + 1 / 2) := by
  have hA := one_lt_A hq0 hq1 hL0
  rw [c_sq hq0 hq1 hL0]; field_simp

/-- `1 − c²L² = (1 − q̃²L²)/A`  (main.tex l.463). -/
theorem one_sub_cL_sq (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) :
    1 - c q L ^ 2 * L ^ 2 = (1 - (qt q * L) ^ 2) / A q L := by
  have hA := one_lt_A hq0 hq1 hL0
  have hcA := c_sq_mul_A hq0 hq1 hL0
  rw [eq_div_iff (by linarith)]
  have hAdef : A q L = 1 + qt q / 2 * L ^ 2 := rfl
  linear_combination (-L ^ 2) * hcA + (1 : ℝ) * hAdef

theorem cL_sq_le_one (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) :
    c q L ^ 2 * L ^ 2 ≤ 1 := by
  have hA := one_lt_A hq0 hq1 hL0
  have h := one_sub_cL_sq hq0 hq1 hL0
  have h0 := qtL_pos hq0 hq1 hL0
  have h1 := qtL_le_one hq0 hq1 hL1
  have : 0 ≤ (1 - (qt q * L) ^ 2) / A q L := div_nonneg (by nlinarith) (by linarith)
  linarith

/-- `c L ≤ 1`, with equality iff `L = 1/q̃` (see `cL_lt_one`). -/
theorem cL_le_one (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) :
    c q L * L ≤ 1 := by
  have h := cL_sq_le_one hq0 hq1 hL0 hL1
  have hc := c_pos hq0 hq1 hL0
  by_contra hcon
  have hcon := not_le.1 hcon
  nlinarith

theorem cL_pos (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) : 0 < c q L * L :=
  mul_pos (c_pos hq0 hq1 hL0) hL0

theorem cL_sq_lt_one (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L < 1 / qt q) :
    c q L ^ 2 * L ^ 2 < 1 := by
  have hA := one_lt_A hq0 hq1 hL0
  have h := one_sub_cL_sq hq0 hq1 hL0
  have ht := qt_pos hq0 hq1
  have h0 := qtL_pos hq0 hq1 hL0
  have h1 : qt q * L < 1 := by
    have := (lt_div_iff₀ ht).1 hL1
    linarith
  have : 0 < (1 - (qt q * L) ^ 2) / A q L := div_pos (by nlinarith) (by linarith)
  linarith

/-- `q̃ ≤ c` (with equality iff `L = 1/q̃`). -/
theorem qt_le_c (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) :
    qt q ≤ c q L := by
  have hA := one_lt_A hq0 hq1 hL0
  have hcA := c_sq_mul_A hq0 hq1 hL0
  have ht := qt_pos hq0 hq1
  have hc := c_pos hq0 hq1 hL0
  have h0 := qtL_pos hq0 hq1 hL0
  have h1 := qtL_le_one hq0 hq1 hL1
  have hAdef : A q L = 1 + qt q / 2 * L ^ 2 := rfl
  -- q̃² A ≤ q̃(q̃+1/2) = c² A
  have h4 : (qt q * L) ^ 2 ≤ 1 := by nlinarith
  have h2 : qt q ^ 2 * A q L ≤ c q L ^ 2 * A q L := by
    rw [hcA, hAdef]; nlinarith [mul_nonneg ht.le (sub_nonneg.2 h4)]
  have h3 : qt q ^ 2 ≤ c q L ^ 2 := le_of_mul_le_mul_right h2 (by linarith)
  exact le_of_sq_le_sq h3 hc.le

/-- For `s ∈ [0, L]`, `c²(L−s)² ≤ 1` (so `arcsin(c(L−s))` is a genuine arcsine). -/
theorem good_of_mem (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hs : s ∈ Icc 0 L) : c q L ^ 2 * (L - s) ^ 2 ≤ 1 := by
  have h := cL_sq_le_one hq0 hq1 hL0 hL1
  have hc : 0 ≤ c q L ^ 2 := sq_nonneg _
  have : (L - s) ^ 2 ≤ L ^ 2 := by nlinarith [hs.1, hs.2]
  nlinarith

/-- For `s ∈ (0, L]`, `c²(L−s)² < 1` strictly. -/
theorem good_of_mem_Ioc (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hs : s ∈ Ioc 0 L) : c q L ^ 2 * (L - s) ^ 2 < 1 := by
  have h := cL_sq_le_one hq0 hq1 hL0 hL1
  have hc : 0 < c q L ^ 2 := sq_pos_of_pos (c_pos hq0 hq1 hL0)
  have : (L - s) ^ 2 < L ^ 2 := by nlinarith [hs.1, hs.2]
  nlinarith

/-- At `s = 0`, `c²(L−s)² < 1` provided `L < 1/q̃`. -/
theorem good_zero (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L < 1 / qt q) :
    c q L ^ 2 * (L - 0) ^ 2 < 1 := by
  simpa using cL_sq_lt_one hq0 hq1 hL0 hL1

/-! ## The radius `R̄`

Most lemmas below are stated under the single hypothesis `c²(L−s)² ≤ 1` (or `< 1`), which holds
on `[0, L]` (resp. on `(0, L]`, and at `s = 0` iff `L < 1/q̃`), see `good_of_mem`,
`good_of_mem_Ioc`, `good_zero`. -/

/-- Radicand positivity: `A − (q̃/2)(L−s)² > 0`. -/
theorem rad_pos (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L)
    (hτ : c q L ^ 2 * (L - s) ^ 2 ≤ 1) : 0 < A q L - qt q / 2 * (L - s) ^ 2 := by
  have hA := one_lt_A hq0 hq1 hL0
  have hcA := c_sq_mul_A hq0 hq1 hL0
  have ht := qt_pos hq0 hq1
  have h1 : qt q * (qt q + 1 / 2) * (L - s) ^ 2 ≤ A q L := by
    calc qt q * (qt q + 1 / 2) * (L - s) ^ 2 = (c q L ^ 2 * (L - s) ^ 2) * A q L := by
          rw [← hcA]; ring
      _ ≤ 1 * A q L := mul_le_mul_of_nonneg_right hτ (by linarith)
      _ = A q L := one_mul _
  by_contra hcon
  have hcon := not_lt.1 hcon
  have h2 : A q L ≤ qt q / 2 * (L - s) ^ 2 := by linarith
  have h3 := mul_le_mul_of_nonneg_left h2 ht.le
  nlinarith [mul_pos ht (by linarith : (0 : ℝ) < A q L)]

/-- Radicand lower bound on `[0, L]`: `A − (q̃/2)(L−s)² = 1 + (q̃/2) s (2L − s) ≥ 1`
(main.tex l.397 second form, and l.459). -/
theorem rad_eq (q L s : ℝ) :
    A q L - qt q / 2 * (L - s) ^ 2 = 1 + qt q / 2 * (s * (2 * L - s)) := by
  unfold A; ring

theorem one_le_rad (hq0 : 0 < q) (hq1 : q < 1) (hs : s ∈ Icc 0 L) :
    1 ≤ A q L - qt q / 2 * (L - s) ^ 2 := by
  have ht := qt_pos hq0 hq1
  rw [rad_eq]
  have : 0 ≤ s * (2 * L - s) := mul_nonneg hs.1 (by linarith [hs.2, hs.1])
  nlinarith

theorem Rbar_pos (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L)
    (hτ : c q L ^ 2 * (L - s) ^ 2 ≤ 1) : 0 < Rbar q L s := by
  have := sqrt_pos.2 (rad_pos hq0 hq1 hL0 hτ)
  unfold Rbar; linarith

theorem Rbar_sq (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L)
    (hτ : c q L ^ 2 * (L - s) ^ 2 ≤ 1) :
    Rbar q L s ^ 2 = 4 * (A q L - qt q / 2 * (L - s) ^ 2) := by
  unfold Rbar
  rw [mul_pow, sq_sqrt (rad_pos hq0 hq1 hL0 hτ).le]; norm_num

/-- Second form of eq. (Rbar-def), main.tex l.397: `R̄(s) = 2√(1 + (q̃/2) s (2L − s))`. -/
theorem Rbar_eq (q L s : ℝ) : Rbar q L s = 2 * sqrt (1 + qt q / 2 * (s * (2 * L - s))) := by
  unfold Rbar; rw [rad_eq]

/-- Link with `PLRate.Rbar2` of `FiveLine.lean` (eq. (growing-sphere)):
`R̄(s)² = 4(1 + q̃ L s − (q̃/2) s²)`. -/
theorem Rbar_sq_eq_Rbar2 (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hs : s ∈ Icc 0 L) : Rbar q L s ^ 2 = Rbar2 q L s := by
  rw [Rbar_sq hq0 hq1 hL0 (good_of_mem hq0 hq1 hL0 hL1 hs)]
  unfold Rbar2 A; ring

/-- `R̄ ≥ 2` on `[0, L]`  (main.tex l.459). -/
theorem two_le_Rbar (hq0 : 0 < q) (hq1 : q < 1) (hs : s ∈ Icc 0 L) : 2 ≤ Rbar q L s := by
  have h := one_le_rad hq0 hq1 hs
  have : 1 ≤ sqrt (A q L - qt q / 2 * (L - s) ^ 2) := by
    rw [Real.le_sqrt' (by norm_num)]; linarith
  unfold Rbar; linarith

/-- `R̄(0) = 2`  (main.tex l.459). -/
theorem Rbar_zero (q L : ℝ) : Rbar q L 0 = 2 := by
  rw [Rbar_eq]; simp

theorem Rbar_mul_RbarD (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L)
    (hτ : c q L ^ 2 * (L - s) ^ 2 ≤ 1) : Rbar q L s * RbarD q L s = 2 * qt q * (L - s) := by
  have hR := Rbar_pos hq0 hq1 hL0 hτ
  unfold RbarD; field_simp

/-- `(1 − R̄'²) R̄² = 4A(1 − c²τ²)`, `τ = L − s`  (main.tex l.461). -/
theorem one_sub_RbarD_sq_mul (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L)
    (hτ : c q L ^ 2 * (L - s) ^ 2 ≤ 1) :
    (1 - RbarD q L s ^ 2) * Rbar q L s ^ 2 = 4 * A q L * (1 - c q L ^ 2 * (L - s) ^ 2) := by
  have hR2 := Rbar_sq hq0 hq1 hL0 hτ
  have hcA := c_sq_mul_A hq0 hq1 hL0
  have h1 : (Rbar q L s * RbarD q L s) ^ 2 = (2 * qt q * (L - s)) ^ 2 := by
    rw [Rbar_mul_RbarD hq0 hq1 hL0 hτ]
  linear_combination hR2 - h1 + 4 * (L - s) ^ 2 * hcA

/-- `1 − R̄'(s)² = 4A(1 − c²τ²)/R̄(s)²`  (main.tex l.461). -/
theorem one_sub_RbarD_sq (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L)
    (hτ : c q L ^ 2 * (L - s) ^ 2 ≤ 1) :
    1 - RbarD q L s ^ 2 = 4 * A q L * (1 - c q L ^ 2 * (L - s) ^ 2) / Rbar q L s ^ 2 := by
  have hR := Rbar_pos hq0 hq1 hL0 hτ
  rw [eq_div_iff (by positivity)]
  exact one_sub_RbarD_sq_mul hq0 hq1 hL0 hτ

theorem RbarD_sq_le_one (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L)
    (hτ : c q L ^ 2 * (L - s) ^ 2 ≤ 1) : RbarD q L s ^ 2 ≤ 1 := by
  have hR := Rbar_pos hq0 hq1 hL0 hτ
  have hA := one_lt_A hq0 hq1 hL0
  have h := one_sub_RbarD_sq_mul hq0 hq1 hL0 hτ
  have h2 : 0 ≤ (1 - RbarD q L s ^ 2) * Rbar q L s ^ 2 := by
    rw [h]; exact mul_nonneg (by linarith) (by linarith)
  have := nonneg_of_mul_nonneg_left h2 (by positivity)
  linarith

theorem RbarD_sq_lt_one (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L)
    (hτ : c q L ^ 2 * (L - s) ^ 2 < 1) : RbarD q L s ^ 2 < 1 := by
  have hR := Rbar_pos hq0 hq1 hL0 hτ.le
  have hA := one_lt_A hq0 hq1 hL0
  have h := one_sub_RbarD_sq_mul hq0 hq1 hL0 hτ.le
  have h2 : 0 < (1 - RbarD q L s ^ 2) * Rbar q L s ^ 2 := by
    rw [h]; exact mul_pos (by linarith) (by linarith)
  have := pos_of_mul_pos_left h2 (by positivity)
  linarith

/-- `R̄'(s) ∈ [−1, 1]`: the arcsine in `β(s) = arcsin(R̄'(s))` is genuine. -/
theorem RbarD_mem (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L)
    (hτ : c q L ^ 2 * (L - s) ^ 2 ≤ 1) : RbarD q L s ∈ Icc (-1) 1 :=
  abs_le.1 ((sq_le_one_iff_abs_le_one _).1 (RbarD_sq_le_one hq0 hq1 hL0 hτ))

theorem RbarD_mem_Ioo (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L)
    (hτ : c q L ^ 2 * (L - s) ^ 2 < 1) : RbarD q L s ∈ Ioo (-1) 1 :=
  abs_lt.1 ((sq_lt_one_iff_abs_lt_one _).1 (RbarD_sq_lt_one hq0 hq1 hL0 hτ))

/-- `R̄'(s) ∈ [0, 1]` on `[0, L]`  (main.tex l.414). -/
theorem RbarD_mem_Icc (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hs : s ∈ Icc 0 L) : RbarD q L s ∈ Icc 0 1 := by
  have hτ := good_of_mem hq0 hq1 hL0 hL1 hs
  refine ⟨?_, (RbarD_mem hq0 hq1 hL0 hτ).2⟩
  have hR := Rbar_pos hq0 hq1 hL0 hτ
  have ht := qt_pos hq0 hq1
  unfold RbarD
  exact div_nonneg (mul_nonneg (by linarith) (by linarith [hs.2])) hR.le

/-- `0 ≤ R̄'(s) < 1` on `(0, L]`  (main.tex l.414). -/
theorem RbarD_lt_one (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hs : s ∈ Ioc 0 L) : RbarD q L s < 1 :=
  (RbarD_mem_Ioo hq0 hq1 hL0 (good_of_mem_Ioc hq0 hq1 hL0 hL1 hs)).2

/-- `R̄'(0) = q̃ L`  (main.tex l.459). -/
theorem RbarD_zero (q L : ℝ) : RbarD q L 0 = qt q * L := by
  unfold RbarD; rw [Rbar_zero]; ring

/-- `R̄'(L) = 0`  (main.tex l.459). -/
theorem RbarD_L (q L : ℝ) : RbarD q L L = 0 := by
  unfold RbarD; simp

/-- `R̄ R̄'' − (1 − R̄'²) ≡ −(2q̃ + 1)`  (main.tex l.414), with `R̄''` the closed form `RbarDD`. -/
theorem Rbar_RbarDD_identity (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L)
    (hτ : c q L ^ 2 * (L - s) ^ 2 ≤ 1) :
    Rbar q L s * RbarDD q L s - (1 - RbarD q L s ^ 2) = -(2 * qt q + 1) := by
  have hR := Rbar_pos hq0 hq1 hL0 hτ
  unfold RbarDD; field_simp; ring

/-- Second form in eq. (curvature), main.tex l.424:
`σ_max(s) = R̄(s)√(1 − R̄'(s)²) = 2√A √(1 − c²(L−s)²)`. -/
theorem sigmaMax_eq (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L)
    (hτ : c q L ^ 2 * (L - s) ^ 2 ≤ 1) :
    sigmaMax q L s = 2 * sqrt (A q L) * sqrt (1 - c q L ^ 2 * (L - s) ^ 2) := by
  have hR := Rbar_pos hq0 hq1 hL0 hτ
  have hA := one_lt_A hq0 hq1 hL0
  have h := one_sub_RbarD_sq_mul hq0 hq1 hL0 hτ
  have hD := RbarD_sq_le_one hq0 hq1 hL0 hτ
  unfold sigmaMax
  rw [← sq_eq_sq₀ (mul_nonneg hR.le (sqrt_nonneg _)) (by positivity)]
  rw [mul_pow, sq_sqrt (by linarith), mul_pow, mul_pow, sq_sqrt (by linarith),
    sq_sqrt (by linarith)]
  linarith

theorem sigmaMax_pos (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L)
    (hτ : c q L ^ 2 * (L - s) ^ 2 < 1) : 0 < sigmaMax q L s := by
  have hA := one_lt_A hq0 hq1 hL0
  rw [sigmaMax_eq hq0 hq1 hL0 hτ.le]
  have h1 : 0 < sqrt (A q L) := sqrt_pos.2 (by linarith)
  have h2 : 0 < sqrt (1 - c q L ^ 2 * (L - s) ^ 2) := sqrt_pos.2 (by linarith)
  positivity

/-- `√α_q · c = q̃/√A`. -/
theorem sqrt_alphaq_mul_c (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) :
    sqrt (alphaq q) * c q L = qt q / sqrt (A q L) := by
  have hA := one_lt_A hq0 hq1 hL0
  have ht := qt_pos hq0 hq1
  unfold c
  rw [← sqrt_mul (alphaq_pos hq0).le]
  have : alphaq q * (qt q * (qt q + 1 / 2) / A q L) = qt q ^ 2 / A q L := by
    rw [alphaq_eq_qt hq0 hq1]; field_simp
  rw [this, sqrt_div (sq_nonneg _), sqrt_sq ht.le]

/-- `ω_q · c = (2q̃+1)/(2√A)`. -/
theorem omegaq_mul_c (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) :
    omegaq q * c q L = (2 * qt q + 1) / (2 * sqrt (A q L)) := by
  have hA := one_lt_A hq0 hq1 hL0
  have ht := qt_pos hq0 hq1
  have hα := alphaq_pos hq0
  have hsα := sqrt_alphaq_pos hq0
  have hsA : 0 < sqrt (A q L) := sqrt_pos.2 (by linarith)
  have h := sqrt_alphaq_mul_c hq0 hq1 hL0
  have hα2 : sqrt (alphaq q) ^ 2 = 2 * qt q / (2 * qt q + 1) := by
    rw [sq_sqrt hα.le, alphaq_eq_qt hq0 hq1]
  have hc : c q L = qt q / sqrt (A q L) / sqrt (alphaq q) := by
    rw [eq_div_iff hsα.ne']; linarith
  rw [omegaq_eq, hc]
  have : (sqrt (alphaq q))⁻¹ * (qt q / sqrt (A q L) / sqrt (alphaq q))
      = qt q / sqrt (A q L) / sqrt (alphaq q) ^ 2 := by
    field_simp
  rw [this, hα2]; field_simp

/-! ## The `atan2` term of `F` is `β`, and the closed form of `Θ` -/

/-- Key identity: for `τ = L − s` with `c²τ² ≤ 1`,
`atan2(√α_q · cτ, √(1 − c²τ²)) = arcsin(R̄'(s)) = β(s)`. -/
theorem atan2_eq (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L)
    (hτ : c q L ^ 2 * (L - s) ^ 2 ≤ 1) :
    atan2 (sqrt (alphaq q) * (c q L * (L - s))) (sqrt (1 - c q L ^ 2 * (L - s) ^ 2))
      = arcsin (RbarD q L s) := by
  have ht := qt_pos hq0 hq1
  have hA := one_lt_A hq0 hq1 hL0
  have hR := Rbar_pos hq0 hq1 hL0 hτ
  have hR2 := Rbar_sq hq0 hq1 hL0 hτ
  have hcA := c_sq_mul_A hq0 hq1 hL0
  have hsA : 0 < sqrt (A q L) := sqrt_pos.2 (by linarith)
  have hsA2 : sqrt (A q L) ^ 2 = A q L := sq_sqrt (by linarith)
  have hαc := sqrt_alphaq_mul_c hq0 hq1 hL0
  have hy : sqrt (alphaq q) * (c q L * (L - s)) = qt q * (L - s) / sqrt (A q L) := by
    rw [← mul_assoc, hαc]; ring
  have hsum : sqrt (1 - c q L ^ 2 * (L - s) ^ 2) ^ 2 + (qt q * (L - s) / sqrt (A q L)) ^ 2
      = (Rbar q L s / (2 * sqrt (A q L))) ^ 2 := by
    rw [sq_sqrt (by linarith), div_pow, div_pow, mul_pow, mul_pow, hsA2, hR2]
    field_simp
    linear_combination (-8 * (L - s) ^ 2) * hcA
  unfold atan2
  rw [Complex.arg_of_re_nonneg (by exact sqrt_nonneg _), Complex.norm_eq_sqrt_sq_add_sq]
  dsimp only
  rw [hy, hsum, sqrt_sq (div_nonneg hR.le (by positivity))]
  congr 1
  unfold RbarD; field_simp

/-- For `c²(L−s)² ≤ 1`: `F(L − s) = ω_q arcsin(c(L−s)) − β(s)`. -/
theorem F_eq (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L)
    (hτ : c q L ^ 2 * (L - s) ^ 2 ≤ 1) :
    F q L (L - s) = omegaq q * arcsin (c q L * (L - s)) - beta q L s := by
  unfold F beta
  rw [atan2_eq hq0 hq1 hL0 hτ, omegaq_eq, div_eq_inv_mul]

/-- `F(L) = ω_q arcsin(cL) − arcsin(q̃L)`. -/
theorem F_L (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) :
    F q L L = omegaq q * arcsin (c q L * L) - arcsin (qt q * L) := by
  have h := F_eq (s := 0) hq0 hq1 hL0 (by simpa using cL_sq_le_one hq0 hq1 hL0 hL1)
  rw [sub_zero] at h
  rw [h, beta, RbarD_zero]

/-- `F(0) = 0`. -/
theorem F_zero (q L : ℝ) : F q L 0 = 0 := by
  unfold F atan2
  simp [Complex.arg_eq_zero_iff]

/-- `ᾱ(s) = ω_q Δφ(s) − arcsin(q̃L) + β(s)` whenever `c²(L−s)² ≤ 1` (in particular on `[0,L]`). -/
theorem abar_eq (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hτ : c q L ^ 2 * (L - s) ^ 2 ≤ 1) :
    abar q L s = omegaq q * Dphi q L s - arcsin (qt q * L) + beta q L s := by
  unfold abar Dphi
  rw [F_L hq0 hq1 hL0 hL1, F_eq hq0 hq1 hL0 hτ]; ring

/-- Closed form of the tangent heading (main.tex l.132, l.968, and l.477 in the proof of Part (2)):
`Θ(s) = ω_q Δφ(s) − arcsin(q̃ L)`, valid whenever `c²(L−s)² ≤ 1`.
Here `Θ := ᾱ − β` is the paper's definition (l.414). -/
theorem Theta_eq' (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hτ : c q L ^ 2 * (L - s) ^ 2 ≤ 1) :
    Theta q L s = omegaq q * Dphi q L s - arcsin (qt q * L) := by
  unfold Theta
  rw [abar_eq hq0 hq1 hL0 hL1 hτ]; ring

/-- Closed form of the tangent heading on `[0, L]`:
`Θ(s) = ω_q Δφ(s) − arcsin(q̃ L)`  (main.tex l.132, l.968, l.477). -/
theorem Theta_eq (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hs : s ∈ Icc 0 L) :
    Theta q L s = omegaq q * Dphi q L s - arcsin (qt q * L) :=
  Theta_eq' hq0 hq1 hL0 hL1 (good_of_mem hq0 hq1 hL0 hL1 hs)

/-! ## The sphere identity -/

/-- `‖z̄(s) − 2e₁‖ = R̄(s)` on `[0, L]`: the curve lies on the growing obstacle sphere
(Euclidean norm of the plane). -/
theorem norm_zbar_sub (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hs : s ∈ Icc 0 L) : ‖zbar q L s - twoE1‖ = Rbar q L s := by
  have hR := Rbar_pos hq0 hq1 hL0 (good_of_mem hq0 hq1 hL0 hL1 hs)
  rw [EuclideanSpace.norm_eq, Fin.sum_univ_two]
  simp only [zbar, twoE1, zbar1, zbar2]
  simp only [PiLp.sub_apply, Matrix.cons_val_zero, Matrix.cons_val_one,
    Real.norm_eq_abs, sq_abs]
  rw [show (2 - Rbar q L s * cos (abar q L s) - 2) ^ 2 + (Rbar q L s * sin (abar q L s) - 0) ^ 2
      = Rbar q L s ^ 2 * (sin (abar q L s) ^ 2 + cos (abar q L s) ^ 2) by ring]
  rw [sin_sq_add_cos_sq, mul_one, sqrt_sq hR.le]

/-! ## Small helpers for the Euclidean plane -/

theorem hasDerivAt_vec2 {f g : ℝ → ℝ} {f' g' x : ℝ} (hf : HasDerivAt f f' x)
    (hg : HasDerivAt g g' x) :
    HasDerivAt (fun y => (!₂[f y, g y] : EuclideanSpace ℝ (Fin 2))) !₂[f', g'] x := by
  have hpi : HasDerivAt (fun y => ![f y, g y]) ![f', g'] x := by
    rw [hasDerivAt_pi]; intro i; fin_cases i
    · simpa using hf
    · simpa using hg
  exact (PiLp.hasFDerivAt_toLp (𝕜 := ℝ) 2 _).comp_hasDerivAt x hpi

theorem inner_vec2 (a b a' b' : ℝ) :
    inner ℝ (!₂[a, b] : EuclideanSpace ℝ (Fin 2)) !₂[a', b'] = a * a' + b * b' := by
  rw [PiLp.inner_apply, Fin.sum_univ_two]; simp; ring

theorem vec2_sub (a b a' b' : ℝ) :
    (!₂[a, b] : EuclideanSpace ℝ (Fin 2)) - !₂[a', b'] = !₂[a - a', b - b'] := by
  ext i; fin_cases i <;> simp

theorem norm_vec2 (a b : ℝ) : ‖(!₂[a, b] : EuclideanSpace ℝ (Fin 2))‖ = sqrt (a ^ 2 + b ^ 2) := by
  rw [EuclideanSpace.norm_eq, Fin.sum_univ_two]; simp

theorem continuousOn_vec2 {f g : ℝ → ℝ} {S : Set ℝ} (hf : ContinuousOn f S)
    (hg : ContinuousOn g S) :
    ContinuousOn (fun y => (!₂[f y, g y] : EuclideanSpace ℝ (Fin 2))) S := by
  have hpi : ContinuousOn (fun y => ![f y, g y]) S := by
    rw [continuousOn_pi]; intro i; fin_cases i
    · simpa using hf
    · simpa using hg
  exact (PiLp.continuous_toLp 2 _).comp_continuousOn hpi

/-! ## Derivatives: `R̄' `, `R̄''`, `Θ' = κ`, `ᾱ'`, and `z̄' = T` (unit speed) -/

/-- The set `{x : c²(L−x)² < 1}` is open. -/
theorem good_eventually (hτ : c q L ^ 2 * (L - s) ^ 2 < 1) :
    ∀ᶠ x in 𝓝 s, c q L ^ 2 * (L - x) ^ 2 < 1 := by
  have hcont : Continuous fun x : ℝ => c q L ^ 2 * (L - x) ^ 2 := by fun_prop
  exact hcont.continuousAt (Iio_mem_nhds hτ)

/-- `R̄` is differentiable with `R̄'(s) = 2q̃(L−s)/R̄(s)`  (main.tex l.414). -/
theorem hasDerivAt_Rbar (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L)
    (hτ : c q L ^ 2 * (L - s) ^ 2 ≤ 1) : HasDerivAt (Rbar q L) (RbarD q L s) s := by
  have hrad := rad_pos hq0 hq1 hL0 hτ
  have hsr := (sqrt_pos.2 hrad).ne'
  have h0 : HasDerivAt (fun x : ℝ => L - x) (-1) s := (hasDerivAt_id' s).const_sub L
  have h1 : HasDerivAt (fun x : ℝ => A q L - qt q / 2 * (L - x) ^ 2) (qt q * (L - s)) s := by
    have := ((h0.fun_pow 2).const_mul (qt q / 2)).const_sub (A q L)
    convert this using 1
    simp; ring
  have h2 := (h1.sqrt hrad.ne').const_mul 2
  show HasDerivAt (fun x => 2 * sqrt (A q L - qt q / 2 * (L - x) ^ 2)) _ s
  convert h2 using 1
  unfold RbarD Rbar; field_simp

/-- `R̄'` is differentiable with `R̄'' = −(2q̃ + R̄'²)/R̄`  (main.tex l.459). -/
theorem hasDerivAt_RbarD (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L)
    (hτ : c q L ^ 2 * (L - s) ^ 2 ≤ 1) : HasDerivAt (RbarD q L) (RbarDD q L s) s := by
  have hR := Rbar_pos hq0 hq1 hL0 hτ
  have h1 : HasDerivAt (fun x : ℝ => 2 * qt q * (L - x)) (-(2 * qt q)) s := by
    have := ((hasDerivAt_id' s).const_sub L).const_mul (2 * qt q)
    convert this using 1; ring
  have h2 := h1.div (hasDerivAt_Rbar hq0 hq1 hL0 hτ) hR.ne'
  show HasDerivAt (fun x => 2 * qt q * (L - x) / Rbar q L x) _ s
  convert h2 using 1
  have hRD := Rbar_mul_RbarD hq0 hq1 hL0 hτ
  unfold RbarDD
  field_simp
  linear_combination (-(RbarD q L s)) * hRD

/-- Second form of the curvature, eq. (curvature), main.tex l.424:
`κ(s) = (2q̃+1)/(2√A √(1 − c²(L−s)²))`. -/
theorem kappa_eq (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L)
    (hτ : c q L ^ 2 * (L - s) ^ 2 ≤ 1) :
    kappa q L s = (2 * qt q + 1) / (2 * sqrt (A q L) * sqrt (1 - c q L ^ 2 * (L - s) ^ 2)) := by
  unfold kappa; rw [sigmaMax_eq hq0 hq1 hL0 hτ]

/-- `κ(s) > 0`  (main.tex l.424). -/
theorem kappa_pos (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L)
    (hτ : c q L ^ 2 * (L - s) ^ 2 < 1) : 0 < kappa q L s :=
  div_pos (by linarith [qt_pos hq0 hq1]) (sigmaMax_pos hq0 hq1 hL0 hτ)

/-- `Θ'(s) = κ(s) = (2q̃+1)/σ_max(s)`  (eq. (curvature), main.tex l.424), at every `s` with
`c²(L−s)² < 1`: this covers `s ∈ (0, L]`, and `s = 0` when `L < 1/q̃`. -/
theorem hasDerivAt_Theta (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hτ : c q L ^ 2 * (L - s) ^ 2 < 1) : HasDerivAt (Theta q L) (kappa q L s) s := by
  have hA := one_lt_A hq0 hq1 hL0
  have hev : Theta q L =ᶠ[𝓝 s] fun x =>
      omegaq q * (arcsin (c q L * L) - arcsin (c q L * (L - x))) - arcsin (qt q * L) := by
    filter_upwards [good_eventually hτ] with x hx
    rw [Theta_eq' hq0 hq1 hL0 hL1 hx.le]; rfl
  refine HasDerivAt.congr_of_eventuallyEq ?_ hev
  have hx : (c q L * (L - s)) ^ 2 < 1 := by rw [mul_pow]; exact hτ
  have habs := abs_lt.1 ((sq_lt_one_iff_abs_lt_one _).1 hx)
  have h0 : HasDerivAt (fun x : ℝ => c q L * (L - x)) (-(c q L)) s := by
    have := ((hasDerivAt_id' s).const_sub L).const_mul (c q L)
    convert this using 1; ring
  have ha := Real.hasDerivAt_arcsin habs.1.ne' habs.2.ne
  have h1 : HasDerivAt (fun x : ℝ => arcsin (c q L * (L - x)))
      (1 / sqrt (1 - (c q L * (L - s)) ^ 2) * -(c q L)) s :=
    HasDerivAt.comp (h₂ := arcsin) s ha h0
  have h2 := ((h1.const_sub (arcsin (c q L * L))).const_mul (omegaq q)).sub_const
    (arcsin (qt q * L))
  convert h2 using 1
  rw [kappa_eq hq0 hq1 hL0 hτ.le, mul_pow]
  have hωc := omegaq_mul_c hq0 hq1 hL0
  have h3 : 0 < sqrt (1 - c q L ^ 2 * (L - s) ^ 2) := sqrt_pos.2 (by linarith)
  have hsA : 0 < sqrt (A q L) := sqrt_pos.2 (by linarith)
  rw [show omegaq q * -(1 / sqrt (1 - c q L ^ 2 * (L - s) ^ 2) * -c q L)
      = omegaq q * c q L / sqrt (1 - c q L ^ 2 * (L - s) ^ 2) by ring, hωc]
  field_simp

/-- `β'(s) = R̄''(s)/√(1 − R̄'(s)²)`. -/
theorem hasDerivAt_beta (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L)
    (hτ : c q L ^ 2 * (L - s) ^ 2 < 1) :
    HasDerivAt (beta q L) (RbarDD q L s / sqrt (1 - RbarD q L s ^ 2)) s := by
  have hm := RbarD_mem_Ioo hq0 hq1 hL0 hτ
  have ha := Real.hasDerivAt_arcsin hm.1.ne' hm.2.ne
  have h : HasDerivAt (fun x => arcsin (RbarD q L x))
      (1 / sqrt (1 - RbarD q L s ^ 2) * RbarDD q L s) s :=
    ha.comp s (hasDerivAt_RbarD hq0 hq1 hL0 hτ.le)
  have e : RbarDD q L s / sqrt (1 - RbarD q L s ^ 2)
      = 1 / sqrt (1 - RbarD q L s ^ 2) * RbarDD q L s := by ring
  rw [e]; exact h

/-- `ᾱ'(s) = √(1 − R̄'(s)²)/R̄(s)`  (main.tex l.414), at every `s` with `c²(L−s)² < 1`. -/
theorem hasDerivAt_abar (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hτ : c q L ^ 2 * (L - s) ^ 2 < 1) :
    HasDerivAt (abar q L) (sqrt (1 - RbarD q L s ^ 2) / Rbar q L s) s := by
  have hΘ := hasDerivAt_Theta hq0 hq1 hL0 hL1 hτ
  have hβ := hasDerivAt_beta hq0 hq1 hL0 hτ
  have heq : abar q L = fun x => Theta q L x + beta q L x := by
    funext x; unfold Theta; ring
  rw [heq]
  convert hΘ.add hβ using 1
  have hR := Rbar_pos hq0 hq1 hL0 hτ.le
  have hD := RbarD_sq_lt_one hq0 hq1 hL0 hτ
  have hw : 0 < sqrt (1 - RbarD q L s ^ 2) := sqrt_pos.2 (by linarith)
  have hw2 : sqrt (1 - RbarD q L s ^ 2) ^ 2 = 1 - RbarD q L s ^ 2 := sq_sqrt (by linarith)
  unfold kappa sigmaMax RbarDD
  generalize sqrt (1 - RbarD q L s ^ 2) = w at hw hw2 ⊢
  field_simp
  linear_combination hw2

/-- `ᾱ'(s) > 0`  (main.tex l.414). -/
theorem abar_deriv_pos (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L)
    (hτ : c q L ^ 2 * (L - s) ^ 2 < 1) : 0 < sqrt (1 - RbarD q L s ^ 2) / Rbar q L s :=
  div_pos (sqrt_pos.2 (by linarith [RbarD_sq_lt_one hq0 hq1 hL0 hτ]))
    (Rbar_pos hq0 hq1 hL0 hτ.le)

theorem hasDerivAt_zbar1 (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hτ : c q L ^ 2 * (L - s) ^ 2 < 1) : HasDerivAt (zbar1 q L) (sin (Theta q L s)) s := by
  have hR := hasDerivAt_Rbar hq0 hq1 hL0 hτ.le
  have ha := hasDerivAt_abar hq0 hq1 hL0 hL1 hτ
  have h := (hR.mul ha.cos).const_sub 2
  show HasDerivAt (fun x => 2 - Rbar q L x * cos (abar q L x)) _ s
  convert h using 1
  have hRp := Rbar_pos hq0 hq1 hL0 hτ.le
  have hm := RbarD_mem hq0 hq1 hL0 hτ.le
  have hΘ : Theta q L s = abar q L s - beta q L s := rfl
  rw [hΘ, sin_sub, beta, sin_arcsin hm.1 hm.2, cos_arcsin]
  field_simp; ring

theorem hasDerivAt_zbar2 (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hτ : c q L ^ 2 * (L - s) ^ 2 < 1) : HasDerivAt (zbar2 q L) (cos (Theta q L s)) s := by
  have hR := hasDerivAt_Rbar hq0 hq1 hL0 hτ.le
  have ha := hasDerivAt_abar hq0 hq1 hL0 hL1 hτ
  have h := hR.mul ha.sin
  show HasDerivAt (fun x => Rbar q L x * sin (abar q L x)) _ s
  convert h using 1
  have hRp := Rbar_pos hq0 hq1 hL0 hτ.le
  have hm := RbarD_mem hq0 hq1 hL0 hτ.le
  have hΘ : Theta q L s = abar q L s - beta q L s := rfl
  rw [hΘ, cos_sub, beta, sin_arcsin hm.1 hm.2, cos_arcsin]
  field_simp; ring

/-- **Tangent of the obstacle curve** (eq. (frenet-frame), main.tex l.417):
`z̄'(s) = T(s) = (sin Θ(s), cos Θ(s))` at every `s` with `c²(L−s)² < 1`. -/
theorem hasDerivAt_zbar (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hτ : c q L ^ 2 * (L - s) ^ 2 < 1) : HasDerivAt (zbar q L) (Tvec q L s) s :=
  hasDerivAt_vec2 (hasDerivAt_zbar1 hq0 hq1 hL0 hL1 hτ) (hasDerivAt_zbar2 hq0 hq1 hL0 hL1 hτ)

/-- `‖T(s)‖ = 1` (Euclidean norm). -/
theorem norm_Tvec (q L s : ℝ) : ‖Tvec q L s‖ = 1 := by
  unfold Tvec; rw [norm_vec2, sin_sq_add_cos_sq, sqrt_one]

/-- `‖N(s)‖ = 1` (Euclidean norm). -/
theorem norm_Nvec (q L s : ℝ) : ‖Nvec q L s‖ = 1 := by
  unfold Nvec; rw [norm_vec2, neg_sq, cos_sq_add_sin_sq, sqrt_one]

/-- `⟨T, N⟩ = 0`. -/
theorem inner_Tvec_Nvec (q L s : ℝ) : inner ℝ (Tvec q L s) (Nvec q L s) = 0 := by
  unfold Tvec Nvec; rw [inner_vec2]; ring

/-- **Theorem L2(1), tangent on `(0, L]`**: for `s ∈ (0, L]`, `z̄` is differentiable at `s`
(two-sided) with `z̄'(s) = (sin Θ(s), cos Θ(s))`. -/
theorem hasDerivAt_zbar_Ioc (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hs : s ∈ Ioc 0 L) : HasDerivAt (zbar q L) (Tvec q L s) s :=
  hasDerivAt_zbar hq0 hq1 hL0 hL1 (good_of_mem_Ioc hq0 hq1 hL0 hL1 hs)

/-- Tangent at `s = 0` in the non-degenerate case `L < 1/q̃` (two-sided derivative). -/
theorem hasDerivAt_zbar_zero (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L < 1 / qt q) :
    HasDerivAt (zbar q L) (Tvec q L 0) 0 :=
  hasDerivAt_zbar hq0 hq1 hL0 hL1.le (good_zero hq0 hq1 hL0 hL1)

/-- **Unit speed on `(0, L]`**: `‖z̄'(s)‖ = 1`. -/
theorem norm_deriv_zbar (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hs : s ∈ Ioc 0 L) : ‖deriv (zbar q L) s‖ = 1 := by
  rw [(hasDerivAt_zbar_Ioc hq0 hq1 hL0 hL1 hs).deriv, norm_Tvec]

/-! ### Continuity on `[0, L]` and the endpoint `s = 0` (including `L = 1/q̃`) -/

theorem continuousOn_Theta (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) :
    ContinuousOn (Theta q L) (Icc 0 L) := by
  have h1 : Continuous fun x : ℝ => arcsin (c q L * (L - x)) :=
    Real.continuous_arcsin.comp (by fun_prop)
  have hc : Continuous fun x =>
      omegaq q * (arcsin (c q L * L) - arcsin (c q L * (L - x))) - arcsin (qt q * L) :=
    (continuous_const.mul (continuous_const.sub h1)).sub continuous_const
  exact hc.continuousOn.congr (fun x hx => by rw [Theta_eq hq0 hq1 hL0 hL1 hx]; rfl)

theorem continuous_Rbar (q L : ℝ) : Continuous (Rbar q L) := by
  unfold Rbar; fun_prop

theorem continuousOn_RbarD (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) :
    ContinuousOn (RbarD q L) (Icc 0 L) := by
  have hnum : Continuous fun x : ℝ => 2 * qt q * (L - x) := by fun_prop
  exact hnum.continuousOn.div (continuous_Rbar q L).continuousOn
    (fun x hx => (Rbar_pos hq0 hq1 hL0 (good_of_mem hq0 hq1 hL0 hL1 hx)).ne')

theorem continuousOn_abar (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) :
    ContinuousOn (abar q L) (Icc 0 L) := by
  have hβ : ContinuousOn (beta q L) (Icc 0 L) :=
    Real.continuous_arcsin.comp_continuousOn (continuousOn_RbarD hq0 hq1 hL0 hL1)
  exact ((continuousOn_Theta hq0 hq1 hL0 hL1).add hβ).congr
    (fun x _ => by simp [Theta])

theorem continuousOn_zbar1 (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) :
    ContinuousOn (zbar1 q L) (Icc 0 L) :=
  continuousOn_const.sub ((continuous_Rbar q L).continuousOn.mul
    (Real.continuous_cos.comp_continuousOn (continuousOn_abar hq0 hq1 hL0 hL1)))

theorem continuousOn_zbar2 (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) :
    ContinuousOn (zbar2 q L) (Icc 0 L) :=
  (continuous_Rbar q L).continuousOn.mul
    (Real.continuous_sin.comp_continuousOn (continuousOn_abar hq0 hq1 hL0 hL1))

/-- `z̄` is continuous on `[0, L]`. -/
theorem continuousOn_zbar (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) :
    ContinuousOn (zbar q L) (Icc 0 L) :=
  continuousOn_vec2 (continuousOn_zbar1 hq0 hq1 hL0 hL1) (continuousOn_zbar2 hq0 hq1 hL0 hL1)

/-- `T` is continuous on `[0, L]`. -/
theorem continuousOn_Tvec (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) :
    ContinuousOn (Tvec q L) (Icc 0 L) :=
  continuousOn_vec2
    (Real.continuous_sin.comp_continuousOn (continuousOn_Theta hq0 hq1 hL0 hL1))
    (Real.continuous_cos.comp_continuousOn (continuousOn_Theta hq0 hq1 hL0 hL1))

/-- One-sided tangent at the endpoint `s = 0`, valid also in the degenerate case `L = 1/q̃`
(where `Θ'(0⁺) = +∞` and `z̄` has no two-sided derivative formula available at `0`). -/
theorem hasDerivWithinAt_zbar_zero (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) : HasDerivWithinAt (zbar q L) (Tvec q L 0) (Icc 0 L) 0 := by
  have hdiff : ∀ x ∈ Ioo 0 L, HasDerivAt (zbar q L) (Tvec q L x) x := fun x hx =>
    hasDerivAt_zbar_Ioc hq0 hq1 hL0 hL1 ⟨hx.1, hx.2.le⟩
  have h0 : (0 : ℝ) ∈ Icc 0 L := ⟨le_rfl, hL0.le⟩
  have hT : Tendsto (Tvec q L) (𝓝[>] 0) (𝓝 (Tvec q L 0)) := by
    have := ((continuousOn_Tvec hq0 hq1 hL0 hL1) 0 h0).mono Ioo_subset_Icc_self
    rwa [ContinuousWithinAt, nhdsWithin_Ioo_eq_nhdsGT hL0] at this
  have h := hasDerivWithinAt_Ici_of_tendsto_deriv (s := Ioo 0 L) (e := Tvec q L 0) (a := 0)
    (f := zbar q L)
    (fun x hx => (hdiff x hx).differentiableAt.differentiableWithinAt)
    (((continuousOn_zbar hq0 hq1 hL0 hL1) 0 h0).mono Ioo_subset_Icc_self)
    (Ioo_mem_nhdsGT hL0)
    (hT.congr' (by
      filter_upwards [Ioo_mem_nhdsGT hL0] with x hx
      exact (hdiff x hx).deriv.symm))
  exact h.mono Icc_subset_Ici_self

/-- **Theorem L2(1), `z̄ ∈ C¹([0, L])` with `z̄' = T = (sin Θ, cos Θ)`**
(eq. (frenet-frame), main.tex l.414–417): for every `s ∈ [0, L]`, `z̄` has derivative
`T(s)` at `s` within `[0, L]`; `T` is continuous on `[0, L]` (`continuousOn_Tvec`)
and `‖T(s)‖ = 1` (`norm_Tvec`). -/
theorem hasDerivWithinAt_zbar (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hs : s ∈ Icc 0 L) : HasDerivWithinAt (zbar q L) (Tvec q L s) (Icc 0 L) s := by
  rcases eq_or_lt_of_le hs.1 with h | h
  · subst h; exact hasDerivWithinAt_zbar_zero hq0 hq1 hL0 hL1
  · exact (hasDerivAt_zbar_Ioc hq0 hq1 hL0 hL1 ⟨h, hs.2⟩).hasDerivWithinAt

/-- **Unit speed on all of `[0, L]`**: `‖derivWithin z̄ [0,L] s‖ = 1`. -/
theorem norm_derivWithin_zbar (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hs : s ∈ Icc 0 L) : ‖derivWithin (zbar q L) (Icc 0 L) s‖ = 1 := by
  rw [(hasDerivWithinAt_zbar hq0 hq1 hL0 hL1 hs).derivWithin
    ((uniqueDiffOn_Icc hL0) s hs), norm_Tvec]

/-! ## Frenet equations and projection identities -/

/-- Frenet equation `T'(s) = κ(s) N(s)`  (main.tex l.421), where `c²(L−s)² < 1`. -/
theorem hasDerivAt_Tvec (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hτ : c q L ^ 2 * (L - s) ^ 2 < 1) :
    HasDerivAt (Tvec q L) (kappa q L s • Nvec q L s) s := by
  have hΘ := hasDerivAt_Theta hq0 hq1 hL0 hL1 hτ
  have h := hasDerivAt_vec2 hΘ.sin hΘ.cos
  show HasDerivAt (fun x => !₂[sin (Theta q L x), cos (Theta q L x)]) _ s
  convert h using 1
  unfold Nvec
  ext i; fin_cases i <;> simp <;> ring

/-- Frenet equation `N'(s) = −κ(s) T(s)`  (main.tex l.421), where `c²(L−s)² < 1`. -/
theorem hasDerivAt_Nvec (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hτ : c q L ^ 2 * (L - s) ^ 2 < 1) :
    HasDerivAt (Nvec q L) (-(kappa q L s) • Tvec q L s) s := by
  have hΘ := hasDerivAt_Theta hq0 hq1 hL0 hL1 hτ
  have h := hasDerivAt_vec2 hΘ.cos hΘ.sin.neg
  show HasDerivAt (fun x => !₂[cos (Theta q L x), -sin (Theta q L x)]) _ s
  convert h using 1
  unfold Tvec
  ext i; fin_cases i <;> simp <;> ring

/-- Projection identity (eq. (proj-identities), main.tex l.429):
`⟨2e₁ − z̄(s), T(s)⟩ = −R̄(s)R̄'(s) = −2q̃(L−s)` on `[0, L]`. -/
theorem inner_twoE1_sub_zbar_Tvec (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) (hs : s ∈ Icc 0 L) :
    inner ℝ (twoE1 - zbar q L s) (Tvec q L s) = -(Rbar q L s * RbarD q L s) ∧
      -(Rbar q L s * RbarD q L s) = -(2 * qt q * (L - s)) := by
  have hτ := good_of_mem hq0 hq1 hL0 hL1 hs
  have hm := RbarD_mem hq0 hq1 hL0 hτ
  refine ⟨?_, by rw [Rbar_mul_RbarD hq0 hq1 hL0 hτ]⟩
  have hsβ : sin (beta q L s) = RbarD q L s := sin_arcsin hm.1 hm.2
  have hΘ : Theta q L s = abar q L s - beta q L s := rfl
  unfold twoE1 zbar Tvec zbar1 zbar2
  rw [vec2_sub, inner_vec2, hΘ, sin_sub, cos_sub, hsβ]
  linear_combination (-(Rbar q L s * RbarD q L s)) * sin_sq_add_cos_sq (abar q L s)

/-- Projection identity (eq. (proj-identities), main.tex l.431):
`⟨2e₁ − z̄(s), N(s)⟩ = σ_max(s)`. -/
theorem inner_twoE1_sub_zbar_Nvec (q L s : ℝ) :
    inner ℝ (twoE1 - zbar q L s) (Nvec q L s) = sigmaMax q L s := by
  have hcβ : cos (beta q L s) = sqrt (1 - RbarD q L s ^ 2) := cos_arcsin _
  have hΘ : Theta q L s = abar q L s - beta q L s := rfl
  unfold twoE1 zbar Nvec zbar1 zbar2 sigmaMax
  rw [vec2_sub, inner_vec2, hΘ, sin_sub, cos_sub, ← hcβ]
  linear_combination (Rbar q L s * cos (beta q L s)) * sin_sq_add_cos_sq (abar q L s)

/-! ## Monotonicity: `Θ`, `R̄'`, `ν` -/

/-- **`Θ` is strictly increasing on `[0, L]`** (positive curvature; main.tex l.477). -/
theorem strictMonoOn_Theta (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) :
    StrictMonoOn (Theta q L) (Icc 0 L) := by
  intro x hx y hy hxy
  rw [Theta_eq hq0 hq1 hL0 hL1 hx, Theta_eq hq0 hq1 hL0 hL1 hy]
  have hω := one_lt_omegaq hq0 hq1
  have hc := c_pos hq0 hq1 hL0
  have hcL := cL_le_one hq0 hq1 hL0 hL1
  have hcx := mul_nonneg hc.le hx.1
  have hcy := mul_nonneg hc.le hy.1
  have hcx' := mul_nonneg hc.le (sub_nonneg.2 hx.2)
  have hcy' := mul_nonneg hc.le (sub_nonneg.2 hy.2)
  have hlt : arcsin (c q L * (L - y)) < arcsin (c q L * (L - x)) := by
    apply Real.strictMonoOn_arcsin
    · exact ⟨by linarith, by linarith⟩
    · exact ⟨by linarith, by linarith⟩
    · nlinarith
  have := mul_lt_mul_of_pos_left hlt (by linarith : (0 : ℝ) < omegaq q)
  unfold Dphi; linarith

/-- `Θ(0) = −arcsin(q̃L)`  (main.tex l.477). -/
theorem Theta_zero (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) :
    Theta q L 0 = -arcsin (qt q * L) := by
  rw [Theta_eq hq0 hq1 hL0 hL1 ⟨le_rfl, hL0.le⟩]; unfold Dphi; simp

/-- `Θ(L) = F(L)`  (main.tex l.477). -/
theorem Theta_L (q L : ℝ) : Theta q L L = F q L L := by
  unfold Theta abar beta; rw [RbarD_L]; simp [F_zero]

/-- `F(L) > 0`  (main.tex l.477). -/
theorem F_L_pos (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) :
    0 < F q L L := by
  rw [F_L hq0 hq1 hL0 hL1]
  have hω := one_lt_omegaq hq0 hq1
  have h1 : arcsin (qt q * L) ≤ arcsin (c q L * L) :=
    Real.monotone_arcsin (mul_le_mul_of_nonneg_right (qt_le_c hq0 hq1 hL0 hL1) hL0.le)
  have h2 : 0 < arcsin (qt q * L) := Real.arcsin_pos.2 (qtL_pos hq0 hq1 hL0)
  nlinarith

/-- `R̄'` is strictly decreasing on `[0, L]`  (main.tex l.414). -/
theorem strictAntiOn_RbarD (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) :
    StrictAntiOn (RbarD q L) (Icc 0 L) := by
  intro x hx y hy hxy
  have ht := qt_pos hq0 hq1
  have hτx := good_of_mem hq0 hq1 hL0 hL1 hx
  have hτy := good_of_mem hq0 hq1 hL0 hL1 hy
  have hRx := Rbar_pos hq0 hq1 hL0 hτx
  have hRy := Rbar_pos hq0 hq1 hL0 hτy
  have hDx := (RbarD_mem_Icc hq0 hq1 hL0 hL1 hx).1
  have hmx := Rbar_mul_RbarD hq0 hq1 hL0 hτx
  have hmy := Rbar_mul_RbarD hq0 hq1 hL0 hτy
  have hR : Rbar q L x ≤ Rbar q L y := by
    unfold Rbar
    have : sqrt (A q L - qt q / 2 * (L - x) ^ 2) ≤ sqrt (A q L - qt q / 2 * (L - y) ^ 2) := by
      apply Real.sqrt_le_sqrt
      have h : (L - y) ^ 2 ≤ (L - x) ^ 2 := by
        nlinarith [mul_nonneg (sub_nonneg.2 hxy.le) (by linarith [hx.2, hy.2] : 0 ≤ 2 * L - x - y)]
      have := mul_le_mul_of_nonneg_left h (by linarith : 0 ≤ qt q / 2)
      linarith
    linarith
  -- R(y) D(y) = 2q̃(L−y) < 2q̃(L−x) = R(x) D(x) ≤ R(y) D(x)
  have h1 : Rbar q L y * RbarD q L y < Rbar q L y * RbarD q L x := by
    have : Rbar q L x * RbarD q L x ≤ Rbar q L y * RbarD q L x :=
      mul_le_mul_of_nonneg_right hR hDx
    nlinarith
  exact lt_of_mul_lt_mul_left h1 hRy.le

/-- `ν(s) = R̄'(s)/σ_max(s)` is strictly decreasing on `(0, L]`  (main.tex l.433, l.475). -/
theorem strictAntiOn_nu (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) :
    StrictAntiOn (nu q L) (Ioc 0 L) := by
  intro x hx y hy hxy
  have hA := one_lt_A hq0 hq1 hL0
  have hc := c_pos hq0 hq1 hL0
  have hx' : x ∈ Icc 0 L := ⟨hx.1.le, hx.2⟩
  have hy' : y ∈ Icc 0 L := ⟨hy.1.le, hy.2⟩
  have hτx := good_of_mem_Ioc hq0 hq1 hL0 hL1 hx
  have hτy := good_of_mem_Ioc hq0 hq1 hL0 hL1 hy
  have hσx := sigmaMax_pos hq0 hq1 hL0 hτx
  have hσy := sigmaMax_pos hq0 hq1 hL0 hτy
  have hD := strictAntiOn_RbarD hq0 hq1 hL0 hL1 hx' hy' hxy
  have hDy := (RbarD_mem_Icc hq0 hq1 hL0 hL1 hy').1
  have hσ : sigmaMax q L x ≤ sigmaMax q L y := by
    rw [sigmaMax_eq hq0 hq1 hL0 hτx.le, sigmaMax_eq hq0 hq1 hL0 hτy.le]
    have : sqrt (1 - c q L ^ 2 * (L - x) ^ 2) ≤ sqrt (1 - c q L ^ 2 * (L - y) ^ 2) := by
      apply Real.sqrt_le_sqrt
      have h : (L - y) ^ 2 ≤ (L - x) ^ 2 := by
        nlinarith [mul_nonneg (sub_nonneg.2 hxy.le) (by linarith [hx.2, hy.2] : 0 ≤ 2 * L - x - y)]
      have := mul_le_mul_of_nonneg_left h (sq_nonneg (c q L))
      linarith
    have hsA : 0 ≤ sqrt (A q L) := sqrt_nonneg _
    nlinarith
  unfold nu
  rw [div_lt_div_iff₀ hσy hσx]
  nlinarith [mul_le_mul_of_nonneg_left hσ hDy]

/-! ## The first vertical tangent `s_cut` (Theorem L2(2)) -/

theorem delta_pos (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) : 0 < delta q L :=
  mul_pos (sqrt_alphaq_pos hq0) (Real.arcsin_pos.2 (qtL_pos hq0 hq1 hL0))

/-- `δ ∈ (0, arcsin(cL))`  (main.tex l.477). -/
theorem delta_lt (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) :
    delta q L < arcsin (c q L * L) := by
  have h1 : arcsin (qt q * L) ≤ arcsin (c q L * L) :=
    Real.monotone_arcsin (mul_le_mul_of_nonneg_right (qt_le_c hq0 hq1 hL0 hL1) hL0.le)
  have h2 : 0 < arcsin (qt q * L) := Real.arcsin_pos.2 (qtL_pos hq0 hq1 hL0)
  have h3 : sqrt (alphaq q) < 1 := by
    rw [Real.sqrt_lt' one_pos]; simpa using alphaq_lt_one hq0 hq1
  unfold delta; nlinarith

/-- `c (L − s_cut) = sin(arcsin(cL) − δ)`: the expansion behind eq. (scut-formula). -/
theorem c_mul_L_sub_scut (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) :
    c q L * (L - scut q L) = sin (arcsin (c q L * L) - delta q L) := by
  have hc := c_pos hq0 hq1 hL0
  have hcL := cL_le_one hq0 hq1 hL0 hL1
  have hcL0 := cL_pos hq0 hq1 hL0
  rw [sin_sub, sin_arcsin (by linarith) hcL, cos_arcsin]
  have h1 : cos (delta q L) = 1 - 2 * sin (delta q L / 2) ^ 2 := by
    have h := Real.cos_two_mul (delta q L / 2)
    rw [show 2 * (delta q L / 2) = delta q L by ring] at h
    rw [h, Real.sin_sq]; ring
  rw [h1, mul_pow]
  unfold scut
  field_simp; ring

/-- `s_cut ∈ (0, L)`  (main.tex l.435). -/
theorem scut_mem (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) :
    scut q L ∈ Ioo 0 L := by
  have hc := c_pos hq0 hq1 hL0
  have hcL := cL_le_one hq0 hq1 hL0 hL1
  have hcL0 := cL_pos hq0 hq1 hL0
  have h := c_mul_L_sub_scut hq0 hq1 hL0 hL1
  have hδ0 := delta_pos hq0 hq1 hL0
  have hδ1 := delta_lt hq0 hq1 hL0 hL1
  have hφ : arcsin (c q L * L) ≤ π / 2 := Real.arcsin_le_pi_div_two _
  have hpos : 0 < sin (arcsin (c q L * L) - delta q L) :=
    sin_pos_of_pos_of_lt_pi (by linarith) (by linarith [pi_pos])
  have hlt : sin (arcsin (c q L * L) - delta q L) < c q L * L := by
    have := Real.sin_lt_sin_of_lt_of_le_pi_div_two (x := arcsin (c q L * L) - delta q L)
      (y := arcsin (c q L * L)) (by linarith [pi_pos]) hφ (by linarith)
    rwa [sin_arcsin (by linarith) hcL] at this
  constructor
  · have : c q L * (L - scut q L) < c q L * L := by rw [h]; exact hlt
    have := lt_of_mul_lt_mul_left this hc.le
    linarith
  · have : c q L * 0 < c q L * (L - scut q L) := by rw [h, mul_zero]; exact hpos
    have := lt_of_mul_lt_mul_left this hc.le
    linarith

/-- `Δφ(s_cut) = δ`  (main.tex l.477). -/
theorem Dphi_scut (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) :
    Dphi q L (scut q L) = delta q L := by
  have hδ0 := delta_pos hq0 hq1 hL0
  have hδ1 := delta_lt hq0 hq1 hL0 hL1
  have hφ : arcsin (c q L * L) ≤ π / 2 := Real.arcsin_le_pi_div_two _
  unfold Dphi
  rw [c_mul_L_sub_scut hq0 hq1 hL0 hL1, arcsin_sin (by linarith [pi_pos]) (by linarith)]; ring

/-- **`Θ(s_cut) = 0`** for the paper's closed formula eq. (scut-formula)  (main.tex l.435–440). -/
theorem Theta_scut (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) :
    Theta q L (scut q L) = 0 := by
  rw [Theta_eq hq0 hq1 hL0 hL1 (Ioo_subset_Icc_self (scut_mem hq0 hq1 hL0 hL1)),
    Dphi_scut hq0 hq1 hL0 hL1]
  unfold delta
  rw [omegaq_eq, ← mul_assoc, inv_mul_cancel₀ (sqrt_alphaq_pos hq0).ne', one_mul, sub_self]

/-- On `[0, L]`, `Θ(s) = 0` iff `s = s_cut`. -/
theorem Theta_eq_zero_iff (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hs : s ∈ Icc 0 L) : Theta q L s = 0 ↔ s = scut q L :=
  ⟨fun h => (strictMonoOn_Theta hq0 hq1 hL0 hL1).injOn hs
      (Ioo_subset_Icc_self (scut_mem hq0 hq1 hL0 hL1))
      (h.trans (Theta_scut hq0 hq1 hL0 hL1).symm),
    fun h => h ▸ Theta_scut hq0 hq1 hL0 hL1⟩

/-- **Theorem L2(2), existence and uniqueness of `s_cut`** (main.tex l.435):
there is a unique `s ∈ (0, L)` with `Θ(s) = 0`; it is the closed formula `scut q L`
(see `scut_mem`, `Theta_scut`, `Theta_eq_zero_iff`). -/
theorem existsUnique_scut (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) :
    ∃! s, s ∈ Ioo 0 L ∧ Theta q L s = 0 :=
  ⟨scut q L, ⟨scut_mem hq0 hq1 hL0 hL1, Theta_scut hq0 hq1 hL0 hL1⟩,
    fun _ hy => (Theta_eq_zero_iff hq0 hq1 hL0 hL1 (Ioo_subset_Icc_self hy.1)).1 hy.2⟩

/-- `Θ(s) ∈ (−π/2, 0)` for `s ∈ (0, s_cut)`  (main.tex l.477). -/
theorem Theta_mem_of_lt_scut (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hs : s ∈ Ioo 0 (scut q L)) : Theta q L s ∈ Ioo (-(π / 2)) 0 := by
  have hsc := scut_mem hq0 hq1 hL0 hL1
  have hmono := strictMonoOn_Theta hq0 hq1 hL0 hL1
  have hsI : s ∈ Icc 0 L := ⟨hs.1.le, by linarith [hs.2, hsc.2]⟩
  have h1 := hmono ⟨le_rfl, hL0.le⟩ hsI hs.1
  have h2 := hmono hsI (Ioo_subset_Icc_self hsc) hs.2
  rw [Theta_zero hq0 hq1 hL0 hL1] at h1
  rw [Theta_scut hq0 hq1 hL0 hL1] at h2
  have := Real.arcsin_le_pi_div_two (qt q * L)
  exact ⟨by linarith, h2⟩

/-- `T₁(s) < 0` and `T₂(s) > 0` on `(0, s_cut)`  (main.tex l.442). -/
theorem Tvec_sign_of_lt_scut (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hs : s ∈ Ioo 0 (scut q L)) : sin (Theta q L s) < 0 ∧ 0 < cos (Theta q L s) := by
  have h := Theta_mem_of_lt_scut hq0 hq1 hL0 hL1 hs
  exact ⟨Real.sin_neg_of_neg_of_neg_pi_lt h.2 (by linarith [h.1, pi_pos]),
    Real.cos_pos_of_mem_Ioo ⟨h.1, by linarith [h.2, pi_pos]⟩⟩

/-- `T(s_cut) = (0, 1)`  (main.tex l.442). -/
theorem Tvec_scut (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) :
    Tvec q L (scut q L) = !₂[0, 1] := by
  unfold Tvec; rw [Theta_scut hq0 hq1 hL0 hL1]; simp

/-- `z̄₂(s_cut) = R̄(s_cut)R̄'(s_cut) = 2q̃(L − s_cut)`  (main.tex l.442). -/
theorem zbar2_scut (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) :
    zbar2 q L (scut q L) = Rbar q L (scut q L) * RbarD q L (scut q L) ∧
      Rbar q L (scut q L) * RbarD q L (scut q L) = 2 * qt q * (L - scut q L) := by
  have hsI := Ioo_subset_Icc_self (scut_mem hq0 hq1 hL0 hL1)
  have hτ := good_of_mem hq0 hq1 hL0 hL1 hsI
  have hm := RbarD_mem hq0 hq1 hL0 hτ
  refine ⟨?_, Rbar_mul_RbarD hq0 hq1 hL0 hτ⟩
  have h : abar q L (scut q L) = beta q L (scut q L) := by
    have := Theta_scut hq0 hq1 hL0 hL1
    unfold Theta at this; linarith
  unfold zbar2
  rw [h, beta, sin_arcsin hm.1 hm.2]

/-- `β(s) ∈ (0, π/2)` for `s ∈ (0, L)`. -/
theorem beta_mem (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hs : s ∈ Ioo 0 L) : beta q L s ∈ Ioo 0 (π / 2) := by
  have hτ := good_of_mem_Ioc hq0 hq1 hL0 hL1 ⟨hs.1, hs.2.le⟩
  have hR := Rbar_pos hq0 hq1 hL0 hτ.le
  have ht := qt_pos hq0 hq1
  have hD : 0 < RbarD q L s := by
    unfold RbarD; exact div_pos (mul_pos (by linarith) (by linarith [hs.2])) hR
  exact ⟨Real.arcsin_pos.2 hD, Real.arcsin_lt_pi_div_two.2 (RbarD_mem_Ioo hq0 hq1 hL0 hτ).2⟩

/-- First equivalent characterisation in Theorem L2(2) (main.tex l.435): for `s ∈ (0, L)`,
`Θ(s) = 0  ⟺  T₁(s) = 0 and ᾱ(s) ∈ (0, π/2)`. -/
theorem Theta_eq_zero_iff_T1 (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hs : s ∈ Ioo 0 L) :
    Theta q L s = 0 ↔ (sin (Theta q L s) = 0 ∧ abar q L s ∈ Ioo 0 (π / 2)) := by
  have hβ := beta_mem hq0 hq1 hL0 hL1 hs
  have hΘ : Theta q L s = abar q L s - beta q L s := rfl
  constructor
  · intro h
    have : abar q L s = beta q L s := by linarith
    exact ⟨by rw [h, sin_zero], this ▸ hβ⟩
  · rintro ⟨h1, h2⟩
    exact (Real.sin_eq_zero_iff_of_lt_of_lt (by linarith [h2.1, hβ.2, pi_pos])
      (by linarith [h2.2, hβ.1, pi_pos])).1 h1

/-- Second equivalent characterisation in Theorem L2(2) (main.tex l.435): for `s ∈ (0, L)`,
`Θ(s) = 0  ⟺  sin ᾱ(s) = R̄'(s) and ᾱ(s) ∈ (0, π/2)`. -/
theorem Theta_eq_zero_iff_sin_abar (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) (hs : s ∈ Ioo 0 L) :
    Theta q L s = 0 ↔ (sin (abar q L s) = RbarD q L s ∧ abar q L s ∈ Ioo 0 (π / 2)) := by
  have hβ := beta_mem hq0 hq1 hL0 hL1 hs
  have hτ := good_of_mem hq0 hq1 hL0 hL1 (Ioo_subset_Icc_self hs)
  have hm := RbarD_mem hq0 hq1 hL0 hτ
  have hsβ : sin (beta q L s) = RbarD q L s := sin_arcsin hm.1 hm.2
  have hΘ : Theta q L s = abar q L s - beta q L s := rfl
  constructor
  · intro h
    have : abar q L s = beta q L s := by linarith
    exact ⟨by rw [this, hsβ], this ▸ hβ⟩
  · rintro ⟨h1, h2⟩
    have : abar q L s = beta q L s :=
      Real.injOn_sin ⟨by linarith [h2.1, pi_pos], h2.2.le⟩ ⟨by linarith [hβ.1, pi_pos], hβ.2.le⟩
        (h1.trans hsβ.symm)
    linarith

/-- Behaviour past `s_cut` (main.tex l.444), `T₁` part: if `F(L) ≤ π` then `T₁(s) = sin Θ(s) > 0`
on `(s_cut, L)`, so `T₁` has no further root there. -/
theorem sin_Theta_pos_of_scut_lt (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hF : F q L L ≤ π) (hs : s ∈ Ioo (scut q L) L) : 0 < sin (Theta q L s) := by
  have hsc := scut_mem hq0 hq1 hL0 hL1
  have hmono := strictMonoOn_Theta hq0 hq1 hL0 hL1
  have hsI : s ∈ Icc 0 L := ⟨by linarith [hs.1, hsc.1], hs.2.le⟩
  have h1 := hmono (Ioo_subset_Icc_self hsc) hsI hs.1
  have h2 := hmono hsI ⟨hL0.le, le_rfl⟩ hs.2
  rw [Theta_scut hq0 hq1 hL0 hL1] at h1
  rw [Theta_L] at h2
  exact sin_pos_of_pos_of_lt_pi h1 (by linarith)

/-! ## The functions `ξ`, `χ`, `H` and the sign structure of `χ` (Theorem L2(3), main.tex l.446, l.479) -/

/-- Coordinate form of `ξ(u) = ⟨z̄(u) − x₁, T(u)⟩`. -/
theorem xi_eq (q γ L u : ℝ) : xi q γ L u =
    (zbar1 q L u - (1 - γ)) * sin (Theta q L u) + zbar2 q L u * cos (Theta q L u) := by
  unfold xi zbar x1 Tvec; rw [vec2_sub, inner_vec2]; ring

/-- Coordinate form of `χ(u) = ⟨z̄(u) − x₁, N(u)⟩`. -/
theorem chi_eq (q γ L u : ℝ) : chi q γ L u =
    (zbar1 q L u - (1 - γ)) * cos (Theta q L u) - zbar2 q L u * sin (Theta q L u) := by
  unfold chi zbar x1 Nvec; rw [vec2_sub, inner_vec2]; ring

/-- Coordinate form of `H`. -/
theorem H_eq (q γ L s : ℝ) : H q γ L s =
    qt q / 2 * (L - s) ^ 2 + 1 / 2 * ((zbar1 q L s - (1 - γ)) ^ 2 + zbar2 q L s ^ 2) := by
  unfold H zbar x1; rw [vec2_sub, norm_vec2, sq_sqrt (by positivity)]; ring

theorem abar_zero (q L : ℝ) : abar q L 0 = 0 := by unfold abar; simp

theorem zbar1_zero (q L : ℝ) : zbar1 q L 0 = 0 := by
  unfold zbar1; rw [abar_zero, Rbar_zero]; simp

theorem zbar2_zero (q L : ℝ) : zbar2 q L 0 = 0 := by
  unfold zbar2; rw [abar_zero]; simp

/-- `ξ(0) = −(γ−1) q̃ L`  (main.tex l.479). -/
theorem xi_zero (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) :
    xi q γ L 0 = -(γ - 1) * (qt q * L) := by
  rw [xi_eq, zbar1_zero, zbar2_zero, Theta_zero hq0 hq1 hL0 hL1, sin_neg,
    sin_arcsin (by linarith [qtL_pos hq0 hq1 hL0]) (qtL_le_one hq0 hq1 hL1)]
  ring

/-- `χ(0) = (γ−1) √(1 − q̃²L²)`  (main.tex l.479). -/
theorem chi_zero (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) :
    chi q γ L 0 = (γ - 1) * sqrt (1 - (qt q * L) ^ 2) := by
  rw [chi_eq, zbar1_zero, zbar2_zero, Theta_zero hq0 hq1 hL0 hL1, cos_neg, cos_arcsin]
  ring

/-- `ξ' = 1 + κ χ`  (main.tex l.479), at every `s` with `c²(L−s)² < 1` (in particular on `(0, L]`). -/
theorem hasDerivAt_xi (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hτ : c q L ^ 2 * (L - s) ^ 2 < 1) :
    HasDerivAt (xi q γ L) (1 + kappa q L s * chi q γ L s) s := by
  have h1 := (hasDerivAt_zbar1 hq0 hq1 hL0 hL1 hτ).sub_const (1 - γ)
  have h2 := hasDerivAt_zbar2 hq0 hq1 hL0 hL1 hτ
  have hΘ := hasDerivAt_Theta hq0 hq1 hL0 hL1 hτ
  have h := (h1.mul hΘ.sin).add (h2.mul hΘ.cos)
  have heq : xi q γ L = fun u =>
      (zbar1 q L u - (1 - γ)) * sin (Theta q L u) + zbar2 q L u * cos (Theta q L u) :=
    funext (xi_eq q γ L)
  rw [heq]
  refine h.congr_deriv ?_
  rw [chi_eq]
  linear_combination sin_sq_add_cos_sq (Theta q L s)

/-- `χ' = −κ ξ`  (main.tex l.479), at every `s` with `c²(L−s)² < 1` (in particular on `(0, L]`). -/
theorem hasDerivAt_chi (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hτ : c q L ^ 2 * (L - s) ^ 2 < 1) :
    HasDerivAt (chi q γ L) (-(kappa q L s) * xi q γ L s) s := by
  have h1 := (hasDerivAt_zbar1 hq0 hq1 hL0 hL1 hτ).sub_const (1 - γ)
  have h2 := hasDerivAt_zbar2 hq0 hq1 hL0 hL1 hτ
  have hΘ := hasDerivAt_Theta hq0 hq1 hL0 hL1 hτ
  have h := (h1.mul hΘ.cos).sub (h2.mul hΘ.sin)
  have heq : chi q γ L = fun u =>
      (zbar1 q L u - (1 - γ)) * cos (Theta q L u) - zbar2 q L u * sin (Theta q L u) :=
    funext (chi_eq q γ L)
  rw [heq]
  refine h.congr_deriv ?_
  rw [xi_eq]
  ring

/-- `H'(s) = −q̃(L−s) + ξ(s)`  (main.tex l.452, l.479), at every `s` with `c²(L−s)² < 1`. -/
theorem hasDerivAt_H (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hτ : c q L ^ 2 * (L - s) ^ 2 < 1) :
    HasDerivAt (H q γ L) (-(qt q * (L - s)) + xi q γ L s) s := by
  have h0 : HasDerivAt (fun x : ℝ => L - x) (-1) s := (hasDerivAt_id' s).const_sub L
  have h1 := (hasDerivAt_zbar1 hq0 hq1 hL0 hL1 hτ).sub_const (1 - γ)
  have h2 := hasDerivAt_zbar2 hq0 hq1 hL0 hL1 hτ
  have h := ((h0.mul h0).const_mul (qt q / 2)).add
    (((h1.mul h1).add (h2.mul h2)).const_mul (1 / 2))
  have heq : H q γ L = fun x => qt q / 2 * ((L - x) * (L - x))
      + 1 / 2 * ((zbar1 q L x - (1 - γ)) * (zbar1 q L x - (1 - γ)) + zbar2 q L x * zbar2 q L x) := by
    funext x; rw [H_eq]; ring
  rw [heq]
  refine h.congr_deriv ?_
  rw [xi_eq]
  ring

theorem continuousOn_xi (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) :
    ContinuousOn (xi q γ L) (Icc 0 L) := by
  have hΘ := continuousOn_Theta hq0 hq1 hL0 hL1
  have h := (((continuousOn_zbar1 hq0 hq1 hL0 hL1).sub (continuousOn_const (c := 1 - γ))).mul
    (Real.continuous_sin.comp_continuousOn hΘ)).add
    ((continuousOn_zbar2 hq0 hq1 hL0 hL1).mul (Real.continuous_cos.comp_continuousOn hΘ))
  exact h.congr (fun x _ => by rw [xi_eq]; rfl)

theorem continuousOn_chi (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) :
    ContinuousOn (chi q γ L) (Icc 0 L) := by
  have hΘ := continuousOn_Theta hq0 hq1 hL0 hL1
  have h := (((continuousOn_zbar1 hq0 hq1 hL0 hL1).sub (continuousOn_const (c := 1 - γ))).mul
    (Real.continuous_cos.comp_continuousOn hΘ)).sub
    ((continuousOn_zbar2 hq0 hq1 hL0 hL1).mul (Real.continuous_sin.comp_continuousOn hΘ))
  exact h.congr (fun x _ => by rw [chi_eq]; rfl)

/-- `‖z̄(u) − x₁‖² = ξ(u)² + χ(u)²` (orthonormality of `{T, N}`). -/
theorem norm_zbar_sub_x1_sq (q γ L u : ℝ) :
    ‖zbar q L u - x1 γ‖ ^ 2 = xi q γ L u ^ 2 + chi q γ L u ^ 2 := by
  unfold zbar x1
  rw [vec2_sub, norm_vec2, sq_sqrt (by positivity), xi_eq, chi_eq]
  linear_combination (-((zbar1 q L u - (1 - γ)) ^ 2 + zbar2 q L u ^ 2))
    * sin_sq_add_cos_sq (Theta q L u)

/-- `Θ(s) ∈ (−π/2, 0]` for `s ∈ (0, s_cut]`. -/
theorem Theta_mem_Ioc_scut (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hs : s ∈ Ioc 0 (scut q L)) : -(π / 2) < Theta q L s ∧ Theta q L s ≤ 0 := by
  rcases eq_or_lt_of_le hs.2 with h | h
  · rw [h, Theta_scut hq0 hq1 hL0 hL1]; exact ⟨by linarith [pi_pos], le_rfl⟩
  · have := Theta_mem_of_lt_scut hq0 hq1 hL0 hL1 ⟨hs.1, h⟩
    exact ⟨this.1, this.2.le⟩

/-- `z̄₁` is strictly decreasing on `[0, s_cut]` (since `T₁ < 0` on `(0, s_cut)`). -/
theorem strictAntiOn_zbar1 (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) :
    StrictAntiOn (zbar1 q L) (Icc 0 (scut q L)) := by
  have hsc := scut_mem hq0 hq1 hL0 hL1
  apply strictAntiOn_of_deriv_neg (convex_Icc _ _)
    ((continuousOn_zbar1 hq0 hq1 hL0 hL1).mono (Icc_subset_Icc_right hsc.2.le))
  intro x hx
  rw [interior_Icc] at hx
  rw [(hasDerivAt_zbar1 hq0 hq1 hL0 hL1
    (good_of_mem_Ioc hq0 hq1 hL0 hL1 ⟨hx.1, (hx.2.trans hsc.2).le⟩)).deriv]
  exact (Tvec_sign_of_lt_scut hq0 hq1 hL0 hL1 hx).1

/-- `z̄₂` is strictly increasing on `[0, s_cut]` (since `T₂ > 0` on `(0, s_cut)`). -/
theorem strictMonoOn_zbar2 (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) :
    StrictMonoOn (zbar2 q L) (Icc 0 (scut q L)) := by
  have hsc := scut_mem hq0 hq1 hL0 hL1
  apply strictMonoOn_of_deriv_pos (convex_Icc _ _)
    ((continuousOn_zbar2 hq0 hq1 hL0 hL1).mono (Icc_subset_Icc_right hsc.2.le))
  intro x hx
  rw [interior_Icc] at hx
  rw [(hasDerivAt_zbar2 hq0 hq1 hL0 hL1
    (good_of_mem_Ioc hq0 hq1 hL0 hL1 ⟨hx.1, (hx.2.trans hsc.2).le⟩)).deriv]
  exact (Tvec_sign_of_lt_scut hq0 hq1 hL0 hL1 hx).2

/-- `z̄₂(s) > 0` on `(0, s_cut]`. -/
theorem zbar2_pos (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    (hs : s ∈ Ioc 0 (scut q L)) : 0 < zbar2 q L s := by
  have hsc := scut_mem hq0 hq1 hL0 hL1
  have := strictMonoOn_zbar2 hq0 hq1 hL0 hL1 ⟨le_rfl, hsc.1.le⟩ ⟨hs.1.le, hs.2⟩ hs.1
  rwa [zbar2_zero] at this

/-- `ξ(s_cut) = z̄₂(s_cut) = 2q̃(L − s_cut)`  (main.tex l.479, Branch A endpoint). -/
theorem xi_scut (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) :
    xi q γ L (scut q L) = zbar2 q L (scut q L) ∧
      zbar2 q L (scut q L) = 2 * qt q * (L - scut q L) := by
  have h := zbar2_scut hq0 hq1 hL0 hL1
  refine ⟨?_, h.1.trans h.2⟩
  rw [xi_eq, Theta_scut hq0 hq1 hL0 hL1]; simp

/-- The geometric step of the proof of Theorem L2(3) (main.tex l.479): if `χ(u) = 0` and
`ξ(u) > 0` at some `u ∈ (0, s_cut]`, then `ξ(v) > 0` for all `v ∈ (u, s_cut]`. -/
theorem xi_pos_after_of_pos (hq0 : 0 < q) (hq1 : q < 1) (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q)
    {u v : ℝ} (hu : u ∈ Ioc 0 (scut q L)) (hχ : chi q γ L u = 0) (hξ : 0 < xi q γ L u)
    (hv : v ∈ Ioc u (scut q L)) : 0 < xi q γ L v := by
  have hv' : v ∈ Ioc 0 (scut q L) := ⟨hu.1.trans hv.1, hv.2⟩
  have hΘu := Theta_mem_Ioc_scut hq0 hq1 hL0 hL1 hu
  have hΘv := Theta_mem_Ioc_scut hq0 hq1 hL0 hL1 hv'
  have hsu : sin (Theta q L u) ≤ 0 :=
    Real.sin_nonpos_of_nonpos_of_neg_pi_le hΘu.2 (by linarith [pi_pos])
  have hsv : sin (Theta q L v) ≤ 0 :=
    Real.sin_nonpos_of_nonpos_of_neg_pi_le hΘv.2 (by linarith [pi_pos])
  have hcv : 0 < cos (Theta q L v) :=
    Real.cos_pos_of_mem_Ioo ⟨hΘv.1, by linarith [pi_pos]⟩
  have hΔu : zbar1 q L u - (1 - γ) = xi q γ L u * sin (Theta q L u) := by
    rw [chi_eq] at hχ
    rw [xi_eq]
    linear_combination (cos (Theta q L u)) * hχ
      - (zbar1 q L u - (1 - γ)) * sin_sq_add_cos_sq (Theta q L u)
  have hΔu0 : zbar1 q L u - (1 - γ) ≤ 0 := by
    rw [hΔu]; nlinarith [mul_nonneg hξ.le (neg_nonneg.2 hsu)]
  have hz1 : zbar1 q L v < zbar1 q L u :=
    strictAntiOn_zbar1 hq0 hq1 hL0 hL1 ⟨hu.1.le, hu.2⟩ ⟨hv'.1.le, hv'.2⟩ hv.1
  have hz2 := zbar2_pos hq0 hq1 hL0 hL1 hv'
  rw [xi_eq]
  have h1 : 0 ≤ (zbar1 q L v - (1 - γ)) * sin (Theta q L v) := by
    have := mul_nonneg (neg_nonneg.2 (by linarith : zbar1 q L v - (1 - γ) ≤ 0)) (neg_nonneg.2 hsv)
    linarith
  have h2 := mul_pos hz2 hcv
  linarith

section ODE

/-- First point of `[a, u]` at which a continuous function enters a closed set. -/
private theorem exists_first {f : ℝ → ℝ} {a u : ℝ} {T : Set ℝ} (hT : IsClosed T)
    (hf : ContinuousOn f (Icc a u)) (hne : ∃ v ∈ Icc a u, f v ∈ T) :
    ∃ m ∈ Icc a u, f m ∈ T ∧ ∀ v ∈ Icc a u, f v ∈ T → m ≤ v := by
  have hcl : IsClosed (Icc a u ∩ f ⁻¹' T) := hf.preimage_isClosed_of_isClosed isClosed_Icc hT
  have hcpt : IsCompact (Icc a u ∩ f ⁻¹' T) :=
    isCompact_Icc.of_isClosed_subset hcl inter_subset_left
  obtain ⟨v, hv, hvT⟩ := hne
  obtain ⟨m, hm, hmin⟩ := hcpt.exists_isLeast ⟨v, hv, hvT⟩
  exact ⟨m, hm.1, hm.2, fun w hw hwT => hmin ⟨hw, hwT⟩⟩

variable {ξ χ κ : ℝ → ℝ} {b : ℝ}

private theorem ode_chi_mono (hχc : ContinuousOn χ (Icc 0 b))
    (dχ : ∀ s ∈ Ioo 0 b, HasDerivAt χ (-(κ s) * ξ s) s) (hκ : ∀ s ∈ Ioo 0 b, 0 < κ s)
    {v : ℝ} (hv : v ≤ b) (h : ∀ w ∈ Ioo 0 v, ξ w < 0) : StrictMonoOn χ (Icc 0 v) := by
  apply strictMonoOn_of_deriv_pos (convex_Icc 0 v) (hχc.mono (Icc_subset_Icc_right hv))
  intro x hx
  rw [interior_Icc] at hx
  have hx' : x ∈ Ioo 0 b := ⟨hx.1, lt_of_lt_of_le hx.2 hv⟩
  rw [(dχ x hx').deriv]
  have := mul_pos (hκ x hx') (neg_pos.2 (h x hx))
  linarith

private theorem ode_xi_mono (hξc : ContinuousOn ξ (Icc 0 b))
    (dξ : ∀ s ∈ Ioo 0 b, HasDerivAt ξ (1 + κ s * χ s) s) (hκ : ∀ s ∈ Ioo 0 b, 0 < κ s)
    {v : ℝ} (hv : v ≤ b) (h : ∀ w ∈ Ioo 0 v, 0 < χ w) : StrictMonoOn ξ (Icc 0 v) := by
  apply strictMonoOn_of_deriv_pos (convex_Icc 0 v) (hξc.mono (Icc_subset_Icc_right hv))
  intro x hx
  rw [interior_Icc] at hx
  have hx' : x ∈ Ioo 0 b := ⟨hx.1, lt_of_lt_of_le hx.2 hv⟩
  rw [(dξ x hx').deriv]
  have := mul_pos (hκ x hx') (h x hx)
  linarith

private theorem ode_chi_anti (hχc : ContinuousOn χ (Icc 0 b))
    (dχ : ∀ s ∈ Ioo 0 b, HasDerivAt χ (-(κ s) * ξ s) s) (hκ : ∀ s ∈ Ioo 0 b, 0 < κ s)
    {a : ℝ} (ha : 0 ≤ a) (h : ∀ w ∈ Ioo a b, 0 < ξ w) : StrictAntiOn χ (Icc a b) := by
  apply strictAntiOn_of_deriv_neg (convex_Icc a b) (hχc.mono (Icc_subset_Icc_left ha))
  intro x hx
  rw [interior_Icc] at hx
  have hx' : x ∈ Ioo 0 b := ⟨lt_of_le_of_lt ha hx.1, hx.2⟩
  rw [(dχ x hx').deriv]
  have := mul_pos (hκ x hx') (h x hx)
  linarith

/-- Near `0`: there is `t ∈ (0, v]` with `χ > 0` on `(0, t]`, and either `ξ(t) ≥ 0` or `t = v`. -/
private theorem ode_pos_near (hξc : ContinuousOn ξ (Icc 0 b)) (hχc : ContinuousOn χ (Icc 0 b))
    (dχ : ∀ s ∈ Ioo 0 b, HasDerivAt χ (-(κ s) * ξ s) s) (hκ : ∀ s ∈ Ioo 0 b, 0 < κ s)
    (hξ0 : ξ 0 < 0) (hχ0 : 0 ≤ χ 0) {v : ℝ} (hv : v ∈ Ioc 0 b) :
    ∃ t ∈ Ioc 0 v, (∀ w ∈ Ioc 0 t, 0 < χ w) ∧ (0 ≤ ξ t ∨ t = v) := by
  by_cases hall : ∀ w ∈ Icc 0 v, ξ w < 0
  · have hm := ode_chi_mono hχc dχ hκ hv.2 (fun w hw => hall w ⟨hw.1.le, hw.2.le⟩)
    refine ⟨v, ⟨hv.1, le_rfl⟩, fun w hw => ?_, Or.inr rfl⟩
    have := hm ⟨le_rfl, hv.1.le⟩ ⟨hw.1.le, hw.2⟩ hw.1
    linarith
  · rcases not_forall.1 hall with ⟨w, hw⟩
    rcases Classical.not_imp.1 hw with ⟨hwI, hξw⟩
    have hξw : 0 ≤ ξ w := not_lt.1 hξw
    obtain ⟨t, ht, hξt, hmin⟩ := exists_first (T := Ici 0) isClosed_Ici
      (hξc.mono (Icc_subset_Icc_right hv.2)) ⟨w, hwI, hξw⟩
    have hξt : 0 ≤ ξ t := hξt
    have ht0 : 0 < t := by
      rcases eq_or_lt_of_le ht.1 with h | h
      · rw [← h] at hξt; linarith
      · exact h
    have hneg : ∀ w ∈ Ioo 0 t, ξ w < 0 := by
      intro w hw
      by_contra hcon
      have := hmin w ⟨hw.1.le, hw.2.le.trans ht.2⟩ (not_lt.1 hcon)
      linarith [hw.2]
    have hm := ode_chi_mono hχc dχ hκ (ht.2.trans hv.2) hneg
    refine ⟨t, ⟨ht0, ht.2⟩, fun w hw => ?_, Or.inl hξt⟩
    have := hm ⟨le_rfl, ht0.le⟩ ⟨hw.1.le, hw.2⟩ hw.1
    linarith

/-- Abstract form of the argument of main.tex l.479 for the planar system
`ξ' = 1 + κχ`, `χ' = −κξ`, `κ > 0`, `ξ(0) < 0 ≤ χ(0)`, on `[0, b]`. -/
private theorem ode_sign_structure (hξc : ContinuousOn ξ (Icc 0 b))
    (hχc : ContinuousOn χ (Icc 0 b))
    (dξ : ∀ s ∈ Ioo 0 b, HasDerivAt ξ (1 + κ s * χ s) s)
    (dχ : ∀ s ∈ Ioo 0 b, HasDerivAt χ (-(κ s) * ξ s) s) (hκ : ∀ s ∈ Ioo 0 b, 0 < κ s)
    (hξ0 : ξ 0 < 0) (hχ0 : 0 ≤ χ 0)
    (hgeo : ∀ u ∈ Ioc 0 b, χ u = 0 → 0 < ξ u → ∀ v ∈ Ioc u b, 0 < ξ v)
    {u : ℝ} (hu : u ∈ Ioc 0 b) (hχu : χ u = 0) :
    (∀ v ∈ Ioo 0 u, 0 < χ v) ∧ (∀ v ∈ Ioc u b, χ v < 0) ∧ 0 < ξ u := by
  obtain ⟨t, ht, hpos, hor⟩ := ode_pos_near hξc hχc dχ hκ hξ0 hχ0 hu
  have hχt := hpos t ⟨ht.1, le_rfl⟩
  have htu : t < u := by
    rcases lt_or_eq_of_le ht.2 with h | h
    · exact h
    · rw [h, hχu] at hχt; exact absurd hχt (lt_irrefl _)
  have hξt : 0 ≤ ξ t := by
    rcases hor with h | h
    · exact h
    · exact absurd h htu.ne
  -- first zero `d` of `χ` in `[t, u]`
  obtain ⟨d, hd, hχd, hdmin⟩ := exists_first (T := {0}) isClosed_singleton
    (hχc.mono (Icc_subset_Icc ht.1.le hu.2)) ⟨u, ⟨htu.le, le_rfl⟩, hχu⟩
  have hχd : χ d = 0 := hχd
  have htd : t < d := by
    rcases lt_or_eq_of_le hd.1 with h | h
    · exact h
    · rw [h, hχd] at hχt; exact absurd hχt (lt_irrefl _)
  have hd0 : 0 < d := ht.1.trans htd
  have hdb : d ≤ b := hd.2.trans hu.2
  have hposd : ∀ w ∈ Ioo 0 d, 0 < χ w := by
    intro w hw
    rcases le_or_gt w t with hwt | hwt
    · exact hpos w ⟨hw.1, hwt⟩
    · by_contra hcon
      have hcon := not_lt.1 hcon
      have hc' : ContinuousOn χ (Icc t w) :=
        hχc.mono (Icc_subset_Icc ht.1.le (hw.2.le.trans hdb))
      obtain ⟨r, hr, hr0⟩ := intermediate_value_Icc' hwt.le hc' ⟨hcon, hχt.le⟩
      have := hdmin r ⟨hr.1, hr.2.trans (hw.2.le.trans hd.2)⟩ hr0
      linarith [hr.2, hw.2]
  have hξmono := ode_xi_mono hξc dξ hκ hdb hposd
  have hξd : 0 < ξ d := by
    have := hξmono ⟨ht.1.le, htd.le⟩ ⟨hd0.le, le_rfl⟩ htd
    linarith
  have hξafter := hgeo d ⟨hd0, hdb⟩ hχd hξd
  have hanti := ode_chi_anti hχc dχ hκ hd0.le (fun w hw => hξafter w ⟨hw.1, hw.2.le⟩)
  have hneg : ∀ v ∈ Ioc d b, χ v < 0 := by
    intro v hv
    have := hanti ⟨le_rfl, hdb⟩ ⟨hv.1.le, hv.2⟩ hv.1
    linarith
  have hud : u = d := by
    rcases eq_or_lt_of_le hd.2 with h | h
    · exact h.symm
    · have := hneg u ⟨h, hu.2⟩
      rw [hχu] at this; exact absurd this (lt_irrefl _)
  subst hud
  exact ⟨hposd, hneg, hξd⟩

private theorem ode_pos_of_no_root (hξc : ContinuousOn ξ (Icc 0 b))
    (hχc : ContinuousOn χ (Icc 0 b))
    (dχ : ∀ s ∈ Ioo 0 b, HasDerivAt χ (-(κ s) * ξ s) s) (hκ : ∀ s ∈ Ioo 0 b, 0 < κ s)
    (hξ0 : ξ 0 < 0) (hχ0 : 0 ≤ χ 0) {v : ℝ} (hv : v ∈ Ioc 0 b)
    (hno : ∀ r ∈ Ioc 0 v, χ r ≠ 0) : 0 < χ v := by
  obtain ⟨t, ht, hpos, _⟩ := ode_pos_near hξc hχc dχ hκ hξ0 hχ0 hv
  by_contra hcon
  have hcon := not_lt.1 hcon
  have hc' : ContinuousOn χ (Icc t v) := hχc.mono (Icc_subset_Icc ht.1.le hv.2)
  obtain ⟨r, hr, hr0⟩ := intermediate_value_Icc' ht.2 hc' ⟨hcon, (hpos t ⟨ht.1, le_rfl⟩).le⟩
  exact hno r ⟨ht.1.trans_le hr.1, hr.2⟩ hr0

end ODE

theorem xi_zero_neg (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) : xi q γ L 0 < 0 := by
  rw [xi_zero hq0 hq1 hL0 hL1]
  have := mul_pos (sub_pos.2 hγ1) (qtL_pos hq0 hq1 hL0)
  linarith

theorem chi_zero_nonneg (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) : 0 ≤ chi q γ L 0 := by
  rw [chi_zero hq0 hq1 hL0 hL1]
  exact mul_nonneg (by linarith) (sqrt_nonneg _)

/-- Sign structure of `χ` using only `γ > 1` (the upper bound `γ < 2 − q` is not needed):
at any zero `u ∈ (0, s_cut]` of `χ`: `χ > 0` on `(0, u)`, `χ < 0` on `(u, s_cut]`, `ξ(u) > 0`. -/
theorem chi_sign_structure_of_one_lt (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) {u : ℝ} (hu : u ∈ Ioc 0 (scut q L)) (hχ : chi q γ L u = 0) :
    (∀ v ∈ Ioo 0 u, 0 < chi q γ L v) ∧ (∀ v ∈ Ioc u (scut q L), chi q γ L v < 0) ∧
      0 < xi q γ L u := by
  have hsc := scut_mem hq0 hq1 hL0 hL1
  have hsub : Icc 0 (scut q L) ⊆ Icc 0 L := Icc_subset_Icc_right hsc.2.le
  have hgood : ∀ s ∈ Ioo 0 (scut q L), c q L ^ 2 * (L - s) ^ 2 < 1 := fun s hs =>
    good_of_mem_Ioc hq0 hq1 hL0 hL1 ⟨hs.1, (hs.2.trans hsc.2).le⟩
  exact ode_sign_structure (κ := kappa q L) ((continuousOn_xi hq0 hq1 hL0 hL1).mono hsub)
    ((continuousOn_chi hq0 hq1 hL0 hL1).mono hsub)
    (fun s hs => hasDerivAt_xi hq0 hq1 hL0 hL1 (hgood s hs))
    (fun s hs => hasDerivAt_chi hq0 hq1 hL0 hL1 (hgood s hs))
    (fun s hs => kappa_pos hq0 hq1 hL0 (hgood s hs))
    (xi_zero_neg hq0 hq1 hγ1 hL0 hL1) (chi_zero_nonneg hq0 hq1 hγ1 hL0 hL1)
    (fun u hu hχ hξ v hv => xi_pos_after_of_pos hq0 hq1 hL0 hL1 hu hχ hξ hv) hu hχ

/-- **Theorem L2(3), sign structure of `χ`** (main.tex l.446, proof l.479):
"On `(0, s_cut]`, `χ` has at most one root `u_d` (with `χ > 0` on `(0, u_d)`, `χ < 0` on
`(u_d, s_cut]`, and `ξ(u_d) = R_d := ‖z̄(u_d) − x₁‖ > 0`)."  Uniqueness of the root is
`chi_root_unique`.  The paper's standing hypothesis `γ ∈ (1, 2 − q)` is kept in the statement,
but the proof uses only `γ > 1` (`hγ2` is unused). -/
theorem chi_sign_structure (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hγ2 : γ < 2 - q)
    (hL0 : 0 < L) (hL1 : L ≤ 1 / qt q) {u : ℝ} (hu : u ∈ Ioc 0 (scut q L))
    (hχ : chi q γ L u = 0) :
    (∀ v ∈ Ioo 0 u, 0 < chi q γ L v) ∧ (∀ v ∈ Ioc u (scut q L), chi q γ L v < 0) ∧
      xi q γ L u = ‖zbar q L u - x1 γ‖ ∧ 0 < ‖zbar q L u - x1 γ‖ := by
  obtain ⟨h1, h2, h3⟩ := chi_sign_structure_of_one_lt hq0 hq1 hγ1 hL0 hL1 hu hχ
  have hn := norm_zbar_sub_x1_sq q γ L u
  rw [hχ] at hn
  have hnorm : ‖zbar q L u - x1 γ‖ = xi q γ L u :=
    (sq_eq_sq₀ (norm_nonneg _) h3.le).1 (by rw [hn]; ring)
  exact ⟨h1, h2, hnorm.symm, hnorm ▸ h3⟩

/-- `χ` has at most one root in `(0, s_cut]`  (main.tex l.446). -/
theorem chi_root_unique (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) {u u' : ℝ} (hu : u ∈ Ioc 0 (scut q L)) (hu' : u' ∈ Ioc 0 (scut q L))
    (hχ : chi q γ L u = 0) (hχ' : chi q γ L u' = 0) : u = u' := by
  by_contra hne
  rcases lt_or_gt_of_ne hne with h | h
  · have := (chi_sign_structure_of_one_lt hq0 hq1 hγ1 hL0 hL1 hu' hχ').1 u ⟨hu.1, h⟩
    rw [hχ] at this; exact lt_irrefl _ this
  · have := (chi_sign_structure_of_one_lt hq0 hq1 hγ1 hL0 hL1 hu hχ).1 u' ⟨hu'.1, h⟩
    rw [hχ'] at this; exact lt_irrefl _ this

/-- If `χ` has no zero in `(0, v]` (with `v ∈ (0, s_cut]`), then `χ(v) > 0`. -/
theorem chi_pos_of_no_zero_le (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) {v : ℝ} (hv : v ∈ Ioc 0 (scut q L))
    (hno : ∀ r ∈ Ioc 0 v, chi q γ L r ≠ 0) : 0 < chi q γ L v := by
  have hsc := scut_mem hq0 hq1 hL0 hL1
  have hsub : Icc 0 (scut q L) ⊆ Icc 0 L := Icc_subset_Icc_right hsc.2.le
  have hgood : ∀ s ∈ Ioo 0 (scut q L), c q L ^ 2 * (L - s) ^ 2 < 1 := fun s hs =>
    good_of_mem_Ioc hq0 hq1 hL0 hL1 ⟨hs.1, (hs.2.trans hsc.2).le⟩
  exact ode_pos_of_no_root (κ := kappa q L) ((continuousOn_xi hq0 hq1 hL0 hL1).mono hsub)
    ((continuousOn_chi hq0 hq1 hL0 hL1).mono hsub)
    (fun s hs => hasDerivAt_chi hq0 hq1 hL0 hL1 (hgood s hs))
    (fun s hs => kappa_pos hq0 hq1 hL0 (hgood s hs))
    (xi_zero_neg hq0 hq1 hγ1 hL0 hL1) (chi_zero_nonneg hq0 hq1 hγ1 hL0 hL1) hv hno

/-- For `u ∈ (0, s_cut]`: if `χ` has no zero in `(0, u)` then `χ > 0` on `(0, u)`
(main.tex l.479: `χ > 0` on `(0, u_max)`). -/
theorem chi_pos_of_no_zero (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) {u : ℝ} (hu : u ∈ Ioc 0 (scut q L))
    (hno : ∀ v ∈ Ioo 0 u, chi q γ L v ≠ 0) : ∀ v ∈ Ioo 0 u, 0 < chi q γ L v :=
  fun _ hv => chi_pos_of_no_zero_le hq0 hq1 hγ1 hL0 hL1 ⟨hv.1, hv.2.le.trans hu.2⟩
    (fun r hr => hno r ⟨hr.1, lt_of_le_of_lt hr.2 hv.2⟩)

/-- If `χ` has no zero on `(0, s_cut]` then `χ > 0` on all of `(0, s_cut]`. -/
theorem chi_pos_of_no_zero_Ioc (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) (hno : ∀ v ∈ Ioc 0 (scut q L), chi q γ L v ≠ 0) :
    ∀ v ∈ Ioc 0 (scut q L), 0 < chi q γ L v :=
  fun _ hv => chi_pos_of_no_zero_le hq0 hq1 hγ1 hL0 hL1 hv
    (fun r hr => hno r ⟨hr.1, hr.2.trans hv.2⟩)

/-- For a zero `u_d ∈ (0, s_cut]` of `χ`: `ξ(v) > 0` for every `v ∈ (u_d, s_cut]`
(main.tex l.479). -/
theorem xi_pos_after (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hL0 : 0 < L)
    (hL1 : L ≤ 1 / qt q) {u v : ℝ} (hu : u ∈ Ioc 0 (scut q L)) (hχ : chi q γ L u = 0)
    (hv : v ∈ Ioc u (scut q L)) : 0 < xi q γ L v :=
  xi_pos_after_of_pos hq0 hq1 hL0 hL1 hu hχ
    (chi_sign_structure_of_one_lt hq0 hq1 hγ1 hL0 hL1 hu hχ).2.2 hv

end PLRate.Curve

section AxiomAudit
open PLRate.Curve
-- P1
#print axioms atan2_eq
#print axioms Theta_eq
#print axioms norm_zbar_sub
#print axioms Rbar_sq_eq_Rbar2
#print axioms RbarD_mem_Icc
-- P2
#print axioms hasDerivAt_Rbar
#print axioms hasDerivAt_RbarD
#print axioms Rbar_RbarDD_identity
#print axioms hasDerivAt_abar
#print axioms hasDerivAt_zbar
#print axioms hasDerivWithinAt_zbar
#print axioms norm_derivWithin_zbar
#print axioms norm_deriv_zbar
-- P3
#print axioms hasDerivAt_Theta
#print axioms kappa_eq
#print axioms kappa_pos
#print axioms strictMonoOn_Theta
#print axioms hasDerivAt_Tvec
#print axioms hasDerivAt_Nvec
#print axioms inner_twoE1_sub_zbar_Tvec
#print axioms inner_twoE1_sub_zbar_Nvec
#print axioms strictAntiOn_RbarD
#print axioms strictAntiOn_nu
-- P4
#print axioms scut_mem
#print axioms Theta_scut
#print axioms Theta_eq_zero_iff
#print axioms existsUnique_scut
#print axioms Tvec_sign_of_lt_scut
#print axioms Tvec_scut
#print axioms zbar2_scut
#print axioms Theta_eq_zero_iff_T1
#print axioms Theta_eq_zero_iff_sin_abar
#print axioms F_L_pos
#print axioms sin_Theta_pos_of_scut_lt
-- P5
#print axioms xi_zero
#print axioms chi_zero
#print axioms hasDerivAt_xi
#print axioms hasDerivAt_chi
#print axioms hasDerivAt_H
#print axioms xi_scut
#print axioms xi_pos_after_of_pos
#print axioms chi_sign_structure_of_one_lt
#print axioms chi_sign_structure
#print axioms chi_root_unique
#print axioms chi_pos_of_no_zero
#print axioms chi_pos_of_no_zero_Ioc
#print axioms xi_pos_after
end AxiomAudit
