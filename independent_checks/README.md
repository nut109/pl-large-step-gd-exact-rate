# Independent floating-point checks

A separate double-precision implementation of the paper's formulas, written from `paper/main.tex`
alone during an external review (it shares no code with `code/`). Requires `numpy` and `scipy`.
These are numerical evidence, not proofs; run from this directory or via `make independent-checks`.

| Script | What it checks | Runtime |
| :--- | :--- | :--- |
| `check_main.py` | Obstacle curve (unit speed, Frenet), two-branch `E_exact`, `Phi = max_L R`; reproduces every Phase II value of Table 4 to the printed digits and the Phase III rows as `(gamma-1)^2` | ~1 min |
| `check_more.py` | Brute-force Moreau-envelope test of the L4 / L7 extremizers (value, PL margin, gradient Lipschitz ratio), `q = 1/7` closed form, `dR/dL` formula vs finite differences, convex optimal stepsize, `q -> 0` and `q -> 1` limits, phase-boundary signs | several minutes |
| `check_71.py` | The C³ rational ramp witness of Theorem 7.1 on an 8M-point grid: PL margin, Hessian eigenvalue range, ratio `0.160001136958` | ~1 min |
| `check_reach.py` | Adversarial SLSQP search over polygonal curves against the reachability bound of L3 | ~1 min |
| `check_branchB.py` | Random test of Branch-B monotonicity `dR/dL > 0` (Theorem 8.3(1)) | < 1 min |
| `check_premises.py` | Float sampling of two facts behind the exact B&B: single sign change of `chi` on the pre-cut arc (4000 random cases; since the review this is also certified in-line by both exact stacks), and `R(L) < (gamma-1)^2` on `(0, L_min)` at the three Phase III benchmark points, with `R(L) -> (gamma-1)^2` as `L -> 0+`. Exits non-zero on a violation | < 1 min |
| `check_gamma_bounds.py` | The two lemmas behind `code/certify_gamma_opt.py`: supporting-line (convex) and parabola (general) lower bounds on `Phi(gamma)` from an extremizer at another `gamma_i`, tested on 192 extremizers; the envelope identity `dPhi/dgamma = m/f0`; and that the certified add-on enclosures contain the float values. Exits non-zero on a violation | ~5 min |

Known noise: in `check_more.py` the relative PL margin of the extremizer can read about `-2e-8` at
points where the PL inequality is tight; that is the accuracy of the inner bounded minimiser.
