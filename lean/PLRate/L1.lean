/-
Lemma L1, Part (2) (reduction of an arbitrary function to a planar obstacle-avoiding curve),
in the form `L1Statement q` of `PLRate/Defs.lean`, for every `q ∈ (0, 1)`.

This file only assembles two results:
* `FPL.stepFacts` (`PLRate/ProxStep.lean`): every `f ∈ F_PL(q)` on a real Hilbert space satisfies
  the single-step facts of `PLRate/StepFacts.lean`;
* `L1Statement_of_stepFacts` (`PLRate/Reduction.lean`): those facts imply `L1Statement q`.
-/
import Mathlib
import PLRate.ProxStep
import PLRate.Reduction

namespace PLRate

theorem L1Statement_holds {q : ℝ} (hq0 : 0 < q) (hq1 : q < 1) : L1Statement q :=
  L1Statement_of_stepFacts hq0 hq1 (fun _ _ hf => hf.stepFacts hq0 hq1)

end PLRate

#print axioms PLRate.L1Statement_holds
