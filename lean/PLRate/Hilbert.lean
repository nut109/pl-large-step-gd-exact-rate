/-
**Main theorem, Part (I), in an arbitrary real Hilbert space** (paper Theorem thm:MAIN, Part (I)).

The problem of Cortild and Ketels is posed in a real Hilbert space `E`, possibly infinite-dimensional.
`MainTheorem.lean` treats `E = ℝ^d`.  Here:

* `ratio_le_Phi_hilbert`  : the upper bound `f(x₀ − γ∇f(x₀)) / f(x₀) ≤ Φ(γ, q)` in every real
  Hilbert space;
* `main_theorem_hilbert`  : if `dim E ≥ 2` (infinite dimension allowed), `Φ(γ, q)` is the least upper
  bound of these ratios over all `f ∈ F_PL(E)` and all `x₀` with `f(x₀) > 0`.

The upper bound uses Lemma L1(2) in `E` (`L1_hilbert`; the proximal chain is projected to the plane
before the limit is taken) and the planar statement L3.  The lower bound lifts the planar
extremisers along an isometric embedding `ℝ² → E`.  No new trusted definition is used except
`rhoSetE`, which is `rhoSetD` with `ℝ^d` replaced by `E`.
-/
import Mathlib
import PLRate.MainTheorem

open Set Module

namespace PLRate

open PLRate.Curve

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]

variable (E) in
/-- The set of one-step ratios over `f ∈ F_PL(E)` and `x₀ ∈ E` with `f(x₀) > 0`. -/
def rhoSetE (q γ : ℝ) : Set ℝ :=
  {r | ∃ f : E → ℝ, FPL q f ∧ ∃ x₀ : E, 0 < f x₀ ∧ r = f (x₀ - γ • gradient f x₀) / f x₀}

/-- The upper bound of the main theorem in an arbitrary real Hilbert space. -/
theorem ratio_le_Phi_hilbert {q γ : ℝ} (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ)
    (hγ2 : γ < 2 - q) {f : E → ℝ} (hf : FPL q f) (x₀ : E) (hx : 0 < f x₀) :
    f (x₀ - γ • gradient f x₀) / f x₀ ≤ Phi q γ := by
  obtain ⟨L, hL, hr⟩ := ratio_le_Rratio_of_curve hq0 hq1 (L3Statement_holds hq0 hq1 hγ1) hx
    (L1_hilbert hq0 hq1 hf x₀ hx γ)
  exact hr.trans ((main_theorem hq0 hq1 hγ1 hγ2).2.2.2.1.1 ⟨L, hL, rfl⟩)

omit [CompleteSpace E] in
/-- A real inner product space of dimension at least two contains an isometric copy of `ℝ²`. -/
theorem exists_linearIsometry_of_two_le_rank (hE : 2 ≤ Module.rank ℝ E) :
    Nonempty (E2 →ₗᵢ[ℝ] E) := by
  obtain ⟨s, hs, hli⟩ :=
    (le_rank_iff_exists_linearIndependent_finset (n := 2)).1 (by exact_mod_cast hE)
  have : FiniteDimensional ℝ (Submodule.span ℝ (s : Set E)) := FiniteDimensional.span_finset ℝ s
  have hV : finrank ℝ (Submodule.span ℝ (s : Set E)) = 2 := by
    rw [finrank_span_finset_eq_card hli, hs]
  let b := (stdOrthonormalBasis ℝ (Submodule.span ℝ (s : Set E))).reindex (finCongr hV)
  exact ⟨(Submodule.span ℝ (s : Set E)).subtypeₗᵢ.comp b.repr.symm.toLinearIsometry⟩

/-- **Main theorem, Part (I), in a real Hilbert space of dimension at least two.** -/
theorem main_theorem_hilbert (hE : 2 ≤ Module.rank ℝ E) {q γ : ℝ} (hq0 : 0 < q) (hq1 : q < 1)
    (hγ1 : 1 < γ) (hγ2 : γ < 2 - q) : IsLUB (rhoSetE E q γ) (Phi q γ) := by
  constructor
  · rintro r ⟨f, hf, x₀, hx, rfl⟩
    exact ratio_le_Phi_hilbert hq0 hq1 hγ1 hγ2 hf x₀ hx
  · intro b hb
    obtain ⟨J⟩ := exists_linearIsometry_of_two_le_rank hE
    refine ((main_theorem hq0 hq1 hγ1 hγ2).2.2.1 2 le_rfl).1.2 ?_
    rintro r ⟨f, hf, x₀, hx, rfl⟩
    refine hb ⟨fun y => f (coiso J y), hf.comp_coiso J, J x₀, ?_, ?_⟩
    · simpa only [coiso_apply_isometry] using hx
    · rw [step_comp_coiso J hf.diff]
      simp only [coiso_apply_isometry]

end PLRate

#print axioms PLRate.ratio_le_Phi_hilbert
#print axioms PLRate.main_theorem_hilbert
