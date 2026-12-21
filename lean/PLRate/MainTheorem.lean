/-
**Main theorem, Part (I)** (paper Theorem MAIN, main.tex l.134-162), unconditional.

For every `q ∈ (0, 1)` and `γ ∈ (1, 2 - q)`:

* `Φ(γ, q)` is the least upper bound of the single-step contraction ratios
  `f(x₀ - γ ∇f(x₀)) / f(x₀)` over all dimensions `d ≥ 1`, all `f ∈ F_PL(ℝ^d)` and all `x₀` with
  `f(x₀) > 0`; hence `ρ_PL(γ, q) = Φ(γ, q)`;
* the same holds in each fixed dimension `d ≥ 2`;
* every such ratio is `≤ Φ(γ, q) ≤ 1`.

Here `Φ(γ, q) = sup_{L ∈ [0, 1/q̃]} R(γ, q, L)` with `R = E_exact / (1/2 + (q̃/2) L²)`
(`PLRate/Defs.lean`).  The paper states the supremum as a maximum; attainment of the maximum
(continuity of `L ↦ R(γ, q, L)`, paper Theorem L4 Part (4)) is NOT formalised here.

The statement depends only on the definitions in `PLRate/Defs.lean` (function class `FPL`,
`rhoSet`, `rho`, `rhoD`, `Rratio`, `Phi`, `Eexact`), on the obstacle-curve definitions in
`PLRate/ObstacleCurve.lean` (`zbar`, `Tvec`, `Nvec`, `xi`, `chi`, `H`, `scut`, `x1`) and on
`qt`, `f0` (`PLRate/FiveLine.lean`).  The proof is assembled from

* `L1Statement_holds`  (`PLRate/L1.lean`):  reduction of an arbitrary function to a planar
  obstacle-avoiding curve (paper Lemma L1(2));
* `L3Statement_holds`  (`PLRate/L3.lean`):  reachability upper bound (paper Lemma L3(3));
* `L4Statement_holds`  (`PLRate/L4.lean`):  the planar extremiser (paper Lemma L4(1)-(3));
* `main_of_statements` (`PLRate/Main.lean`): the assembly.
-/
import Mathlib
import PLRate.Main
import PLRate.L1
import PLRate.L3
import PLRate.L4

open Set

namespace PLRate

open PLRate.Curve

theorem main_theorem {q γ : ℝ} (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hγ2 : γ < 2 - q) :
    IsLUB (rhoSet q γ) (Phi q γ) ∧ rho q γ = Phi q γ ∧
    (∀ d : ℕ, 2 ≤ d → IsLUB (rhoSetD d q γ) (Phi q γ) ∧ rhoD d q γ = Phi q γ) ∧
    IsLUB (Rratio q γ '' Icc 0 (1 / qt q)) (Phi q γ) ∧
    (∀ (d : ℕ) (f : EuclideanSpace ℝ (Fin d) → ℝ), FPL q f → ∀ x₀, 0 < f x₀ →
        f (x₀ - γ • gradient f x₀) / f x₀ ≤ Phi q γ) ∧
    Phi q γ ≤ 1 :=
  main_of_statements hq0 hq1 hγ1 hγ2 (L1Statement_holds hq0 hq1)
    (L3Statement_holds hq0 hq1 hγ1) (L4Statement_holds hq0 hq1 hγ1)

/-- Sanity corollary: the Phase-III value `(γ - 1)²` (the `L = 0` end of the variational
problem, attained by `f(x) = ½‖x‖²`) is a lower bound for `Φ`, so `(γ-1)² ≤ Φ(γ, q) ≤ 1`. -/
theorem sq_le_Phi {q γ : ℝ} (hq0 : 0 < q) (hq1 : q < 1) (hγ1 : 1 < γ) (hγ2 : γ < 2 - q) :
    (γ - 1) ^ 2 ≤ Phi q γ := by
  have h := (main_theorem hq0 hq1 hγ1 hγ2).2.2.2.1
  have hqt := qt_pos hq0 hq1
  refine h.1 ⟨0, ⟨le_rfl, by positivity⟩, ?_⟩
  simp [Rratio]

end PLRate

#print axioms PLRate.main_theorem
#print axioms PLRate.sq_le_Phi
