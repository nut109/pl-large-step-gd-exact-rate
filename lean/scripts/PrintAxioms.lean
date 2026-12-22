/-
Axiom audit. Run after `lake build`, from the `lean/` directory (`make lean-audit` does both):

    lake env lean scripts/PrintAxioms.lean

It fails if any declaration of the development depends on an axiom other than `propext`,
`Classical.choice` and `Quot.sound` (in particular if a `sorry` is left anywhere), or if one of the
two main theorems is missing.
-/
import PLRate

open Lean Elab Command

run_cmd do
  let allowed := [``propext, ``Classical.choice, ``Quot.sound]
  let env ← getEnv
  let mut checked : Nat := 0
  let mut bad : Array MessageData := #[]
  for (n, _) in env.constants.map₁ do
    let some idx := env.getModuleIdxFor? n | continue
    unless `PLRate |>.isPrefixOf env.header.moduleNames[idx.toNat]! do continue
    checked := checked + 1
    let extra := (← collectAxioms n).toList.filter (!allowed.contains ·)
    unless extra.isEmpty do bad := bad.push m!"{n}: {extra}"
  if checked == 0 then throwError "no declaration of PLRate found"
  unless bad.isEmpty do
    throwError "non-standard axioms used by:{indentD (MessageData.joinSep bad.toList "\n")}"
  logInfo m!"{checked} declarations of PLRate depend on no axiom outside {allowed}"

#print axioms PLRate.main_theorem
#print axioms PLRate.main_theorem_hilbert
