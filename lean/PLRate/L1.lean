/-
Lemma L1, Part (2) (reduction of an arbitrary function to a planar obstacle-avoiding curve),
in the form `L1Statement q` of `PLRate/Defs.lean`, for every `q ∈ (0, 1)`.

This file only assembles two results:
* `FPL.stepFacts` (`PLRate/ProxStep.lean`): every `f ∈ F_PL(q)` on a real Hilbert space satisfies
  the single-step facts of `PLRate/StepFacts.lean`;
* `L1_of_stepFacts` (`PLRate/Reduction.lean`): those facts imply Lemma L1(2), also on a real Hilbert
  space; `L1Statement_of_stepFacts` is the special case `ℝ^d`.
-/
import Mathlib
import PLRate.ProxStep
import PLRate.Reduction

namespace PLRate

open Set
open PLRate.Curve

/-- **Lemma L1(2) in an arbitrary real Hilbert space `E`.** -/
theorem L1_hilbert {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
    {q : ℝ} (hq0 : 0 < q) (hq1 : q < 1) {f : E → ℝ} (hf : FPL q f) (x₀ : E) (hfx : 0 < f x₀)
    (γ : ℝ) :
    ∃ L, 0 ≤ L ∧ L ≤ 1 / qt q ∧ f x₀ = ‖gradient f x₀‖ ^ 2 * f0 q L ∧
      ∃ w : ℝ → E2, w 0 = 0 ∧ LipschitzOnWith 1 w (Icc 0 L) ∧
        (∀ s ∈ Icc 0 L, 0 ≤ w s 1) ∧
        (∀ s ∈ Icc 0 L, Rbar q L s ≤ ‖w s - twoE1‖) ∧
        ∀ s ∈ Icc 0 L, f (x₀ - γ • gradient f x₀) ≤
          ‖gradient f x₀‖ ^ 2 * (qt q / 2 * (L - s) ^ 2 + 1 / 2 * ‖w s - x1 γ‖ ^ 2) :=
  L1_of_stepFacts hq0 hq1 (fun _ hg => hg.stepFacts hq0 hq1) hf x₀ hfx γ

theorem L1Statement_holds {q : ℝ} (hq0 : 0 < q) (hq1 : q < 1) : L1Statement q :=
  L1Statement_of_stepFacts hq0 hq1 (fun _ _ hf => hf.stepFacts hq0 hq1)

end PLRate

#print axioms PLRate.L1Statement_holds
