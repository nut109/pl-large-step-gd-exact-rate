/-
Interface between the two halves of the formalisation of Lemma L1(2)
(paper/main.tex, Theorem L1 Part (2), proof Steps 2.0 and 2.2–2.3).

The paper's Theorem L1 Part (1) works with the Moreau potential `ψ` and the convex function `ψ̃ = ψ + ¼‖·‖²`,
their subdifferentials and proximal maps.  Mathlib has none of these.  Every point the proof
uses is of the form `u(x) = x − ∇f(x)`, where `ψ(u(x)) = f(x) − ½‖∇f(x)‖²` and
`x − ½u(x) ∈ ∂ψ̃(u(x))`, so each step can be phrased with `f` and `∇f` alone:

* paper's `u(x)`            ↦ `Umap f x := x − ∇f(x)`
* paper's `ψ(u(x))`         ↦ `Psi f x := f(x) − ½‖∇f(x)‖²`
* `f(y) ≤ ψ(u) + ½‖y − u‖²` ↦ `moreau`   (this is the descent lemma)
* convexity of `ψ̃` at `u(x')` with subgradient `x' − ½u(x')` ↦ `two_point`
* the proximal step `v = prox_{τψ}(u(x))`, i.e. `(u(x) − v)/τ + ½v ∈ ∂ψ̃(v)` with `v = u(x')`
                            ↦ `Umap f x' + τ • ∇f(x') = Umap f x`
* (geom-decay), (sharp-step), `(1 − η/2) v_{k+1} ≤ v_k`, and the upper decrease of Step 2.3
                            ↦ `step_decay`, `step_sharp`, `step_grad`, `step_upper`.

`StepFacts q f` bundles these.  `ProxStep.lean` proves `FPL q f → StepFacts q f`;
`Reduction.lean` proves `(∀ f, FPL q f → StepFacts q f) → L1Statement q`.
-/
import Mathlib
import PLRate.Defs

namespace PLRate

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]

/-- `u(x) := x − ∇f(x)`: the Moreau minimiser of the paper (Theorem L1(1)(ii)). -/
noncomputable def Umap (f : E → ℝ) (x : E) : E := x - gradient f x

/-- `Ψ(x) := f(x) − ½‖∇f(x)‖²`: the value `ψ(u(x))` of the paper's potential at `u(x)`. -/
noncomputable def Psi (f : E → ℝ) (x : E) : ℝ := f x - 1 / 2 * ‖gradient f x‖ ^ 2

/-- The facts about `f ∈ F_PL` used by the proximal-curve construction of Lemma L1(2). -/
structure StepFacts (q : ℝ) (f : E → ℝ) : Prop where
  /-- `ψ ≥ 0` on the range of `u`. -/
  psi_nonneg : ∀ x, 0 ≤ Psi f x
  /-- Theorem L1(1)(iv): `‖ϖ − ½u‖² ≥ 2 q̃ ψ(u)`, i.e. `‖∇f(x)‖² ≥ 2 q̃ ψ(u(x))`. -/
  dual_pl : ∀ x, 2 * qt q * Psi f x ≤ ‖gradient f x‖ ^ 2
  /-- Theorem L1(1)(ii): `f(y) ≤ ψ(u) + ½‖y − u‖²` at `u = u(x)`. -/
  moreau : ∀ x y, f y ≤ Psi f x + 1 / 2 * ‖y - Umap f x‖ ^ 2
  /-- Convexity of `ψ̃` at `u(x')` with subgradient `x' − ½u(x')`, tested at `u(x)`. -/
  two_point : ∀ x x',
    Psi f x' + 1 / 4 * ‖Umap f x'‖ ^ 2 +
        inner ℝ (x' - (1 / 2 : ℝ) • Umap f x') (Umap f x - Umap f x') ≤
      Psi f x + 1 / 4 * ‖Umap f x‖ ^ 2
  /-- Existence of the proximal step. -/
  exists_prox : ∀ (z : E) (τ : ℝ), 0 < τ → τ ≤ 1 → ∃ x, Umap f x + τ • gradient f x = z
  /-- (geom-decay) (Step 2.2–2.3). -/
  step_decay : ∀ (x x' : E) (η : ℝ), 0 < η → η < 1 →
    Umap f x' + η • gradient f x' = Umap f x →
    (1 + 2 * qt q * η * (1 - η / 4)) * Psi f x' ≤ Psi f x
  /-- (sharp-step) (Step 2.2–2.3). -/
  step_sharp : ∀ (x x' : E) (η : ℝ), 0 < η → η < 1 →
    Umap f x' + η • gradient f x' = Umap f x →
    ‖Umap f x - Umap f x'‖ ≤
      Real.sqrt (2 / qt q) * (Real.sqrt (Psi f x) - Real.sqrt (Psi f x'))
  /-- `(1 − η/2) v_{k+1} ≤ v_k` (Step 2.2–2.3). -/
  step_grad : ∀ (x x' : E) (η : ℝ), 0 < η → η < 1 →
    Umap f x' + η • gradient f x' = Umap f x →
    (1 - η / 2) * ‖gradient f x'‖ ≤ ‖gradient f x‖
  /-- `ψ(u_k) − ψ(u_{k+1}) ≤ η v_k v_{k+1} + (η²/4) v_{k+1}²` (Step 2.2–2.3). -/
  step_upper : ∀ (x x' : E) (η : ℝ), 0 < η → η < 1 →
    Umap f x' + η • gradient f x' = Umap f x →
    Psi f x - Psi f x' ≤
      η * ‖gradient f x‖ * ‖gradient f x'‖ + η ^ 2 / 4 * ‖gradient f x'‖ ^ 2

end PLRate
