/-
Definitions for the planar extremiser of Lemma L4 (paper Section "Unified 2D Closed-Form
Extremizer Family", main.tex l.585-600).

Parameters: `q`, `L` and a detachment parameter `u` (the paper's `u₀ ∈ (0, s_cut)`).
Nothing is proved here; this file only fixes the objects shared by `L4Geom.lean`,
`L4Normal.lean` and `L4.lean`.
-/
import Mathlib
import PLRate.Defs

open Set Real

namespace PLRate

open PLRate.Curve

namespace L4

/-- `e₁ = (1, 0)`. -/
noncomputable def e1 : E2 := !₂[(1 : ℝ), 0]

/-- The `C¹` unit-speed boundary curve `γ_bdy` (main.tex l.614): the obstacle arc `z̄` on
`[0, u]`, continued by its tangent segment `z̄(u) + (s - u) T(u)` on `[u, L]`. -/
noncomputable def gam (q L u s : ℝ) : E2 :=
  if s ≤ u then zbar q L s else zbar q L u + (s - u) • Tvec q L u

/-- Tangent of `gam`: `T(min s u)`. -/
noncomputable def Tb (q L u s : ℝ) : E2 := Tvec q L (min s u)

/-- `p_end = z̄(u) + (L - u) T(u)`, the end of the tangent segment (main.tex l.585). -/
noncomputable def pend (q L u : ℝ) : E2 := zbar q L u + (L - u) • Tvec q L u

/-- The compact convex domain `K_u = conv(z̄([0,u]) ∪ [z̄(u), p_end])` (main.tex l.587),
written as the convex hull of the image of the boundary curve. -/
noncomputable def K (q L u : ℝ) : Set E2 := convexHull ℝ (gam q L u '' Icc 0 L)

/-- Signed tangent coordinate `t(v) = ⟨v - z̄(u), T(u)⟩` (main.tex l.589). -/
noncomputable def tco (q L u : ℝ) (v : E2) : ℝ := inner ℝ (v - zbar q L u) (Tvec q L u)

/-- Signed normal coordinate `σ(v) = ⟨v - z̄(u), N(u)⟩` (main.tex l.589). -/
noncomputable def sco (q L u : ℝ) (v : E2) : ℝ := inner ℝ (v - zbar q L u) (Nvec q L u)

/-- The finite part of `ψ̃_{q,L,u}` (main.tex eq. (L4-psitilde)), defined on all of `ℝ²`:
`ψ̃(v) = (q̃/2) L² + v₁ + ((2q̃+1)/4) t₊(v)²`.  (The paper adds the indicator of `K`; here the
restriction to `K` is carried by the infimum in the envelope.) -/
noncomputable def psit (q L u : ℝ) (v : E2) : ℝ :=
  qt q / 2 * L ^ 2 + v 0 + (2 * qt q + 1) / 4 * (max 0 (tco q L u v)) ^ 2

/-- The potential `ψ = ψ̃ - ¼‖·‖²` (main.tex eq. (L4-f)). -/
noncomputable def psi (q L u : ℝ) (v : E2) : ℝ := psit q L u v - 1 / 4 * ‖v‖ ^ 2

/-- Closed form of `∇ψ̃(v) - v/2`, i.e. the paper's `ϖ₀(v) - v/2` with
`ϖ₀(v) = e₁ + ((2q̃+1)/2) t₊(v) T(u)` (main.tex l.627). -/
noncomputable def avec (q L u : ℝ) (v : E2) : E2 :=
  e1 + ((2 * qt q + 1) / 2 * max 0 (tco q L u v)) • Tvec q L u - (1 / 2 : ℝ) • v

/-- Unnormalised outward normal of the closing chord `[0, p_end]`:
`(p_end,2 , -p_end,1)` (the paper's `ℓ_c · n_c`, main.tex l.620). -/
noncomputable def nc (q L u : ℝ) : E2 := !₂[pend q L u 1, -(pend q L u 0)]

end L4

end PLRate
