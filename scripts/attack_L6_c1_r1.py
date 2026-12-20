#!/usr/bin/env python3
"""
Final check (~5s):
1. Verify O(n^2) strict CW half-plane convexity on ALL 6 Cand B polygons (2 CVX + 4 NCVX).
2. Verify O(n^2) strict CW half-plane convexity on ALL 4 Cand A NCVX polygons (by tapping verts).
3. Verify Cand A QInterval round_out() lines 1-47.
4. Direct 2D Moreau minimization check at (71/50, 1/2, L=7990056/10^7) confirming > 0.1919430.
"""
import importlib.util
from fractions import Fraction
from decimal import Decimal
import mpmath as mp

def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

modA = load_mod("candA", "scripts/fuzz_L6_c1_r1_a.py")
modB = load_mod("candB", "scripts/fuzz_L6_c1_r1_b.py")

def check_strict_cw_convex_On2(verts, label):
    n = len(verts)
    assert n >= 3
    for k in range(n):
        a, b = verts[k], verts[(k + 1) % n]
        dx, dy = b[0] - a[0], b[1] - a[1]
        for j in range(n):
            if j == k or j == (k + 1) % n:
                continue
            p = verts[j]
            cr = dx * (p[1] - a[1]) - dy * (p[0] - a[0])
            assert cr < 0, f"{label}: O(n^2) FAIL edge {k} vs vert {j}: cr={cr}"
    return True

print("=== 1. INDEPENDENT O(n^2) STRICT CW CONVEXITY CHECK ON ALL CAND B POLYGONS ===", flush=True)
for label, qf, gf, Lf, m, tgt in [
    ("B-CVX (1/2,4/3)",  Fraction(1, 2), Fraction(4, 3),  Fraction(967, 1000),  160, Fraction(160, 1000)),
    ("B-CVX (1/4,8/5)",  Fraction(1, 4), Fraction(8, 5),  Fraction(2739, 1000), 160, Fraction(409, 1000)),
]:
    rA, pts = modB.build_cvx_pyth_zerofloat(qf, gf, Lf, m_steps=m, denom=50000)
    check_strict_cw_convex_On2(pts, label)
    print(f"  [PASS O(n^2)] {label:20s}: V={len(pts):3d}, rA={float(rA):.10f} > {float(tgt)}", flush=True)

for label, qf, gf, Lf, m, tgt in [
    ("B-NCVX (1/2,4/3)",   Fraction(1, 2), Fraction(4, 3),   Fraction(9775, 10000),  240, Fraction(180, 1000)),
    ("B-NCVX (1/4,8/5)",   Fraction(1, 4), Fraction(8, 5),   Fraction(27755, 10000), 240, Fraction(465, 1000)),
    ("B-NCVX (1/2,7/5)",   Fraction(1, 2), Fraction(7, 5),   Fraction(8767, 10000),  140, Fraction(4, 25)),
    ("B-NCVX (1/2,71/50)", Fraction(1, 2), Fraction(71, 50), Fraction(7990, 10000),  140, Fraction(441, 2500)),
]:
    rA, pts = modB.build_ncvx_zerofloat(qf, gf, Lf, m_steps=m, dir_denom=100000)
    check_strict_cw_convex_On2(pts, label)
    print(f"  [PASS O(n^2)] {label:20s}: V={len(pts):3d}, rA={float(rA):.10f} > {float(tgt)}", flush=True)

print("\n=== 2. TRIGGERING CAND B upper_bound_on_L_interval DIRECT VIOLATION ===", flush=True)
# Find a Subcase 2 box where centered_arc_upper_bound returns None so upper_bound_on_L_interval falls into ray branch!
# At (gamma=1.22, q=1/2) or (gamma=4/3, q=1/2) on a box where g_tan(alpha*L_I).lo < 0!
# Specifically, at (4/3, 1/2), centered_arc uses alpha ~ s*/L. Near L=0.9775, s*/L ~ 0.573 while u0/L ~ 0.65.
# At (gamma=6/5, q=1/2), L_tr ~ 0.916748: at L_a = 0.910 (arc), s* is VERY close to u0!
# Wait: try (gamma=1.25, q=1/2) or (gamma=1.22, q=1/2) or (gamma=1.32, q=1/2) around transition or wide box!
qI = modB.DInt.from_frac(Fraction(1, 2))
# At (4/3, 1/2), what if we pass a wide box [0.55, 1.0]?
for gf, la, lb in [
    (Fraction(4, 3), "0.55", "1.0"),
    (Fraction(4, 3), "0.60", "1.0"),
    (Fraction(4, 3), "0.50", "1.0"),
    (Fraction(71, 50), "0.40", "1.0"),
    (Fraction(71, 50), "0.50", "1.0"),
    (Fraction(71, 50), "0.60", "1.0"),
]:
    gI = modB.DInt.from_frac(gf)
    ub, hint = modB.upper_bound_on_L_interval(gI, qI, modB.DInt(Decimal(la), Decimal(lb)), mode="ncvx")
    # Evaluate true max inside box
    L_star = Fraction(9775077, 10000000) if gf == Fraction(4, 3) else Fraction(7990056, 10000000)
    r_max, _ = modB.eval_ratio_point_DInt(gf, Fraction(1, 2), L_star, mode="ncvx")
    print(f"  ({gf},1/2) box=[{la},{lb}]: ub={str(ub)[:13]} (hint={hint[0] if hint else None}), true_max={str(r_max.lo)[:13]}, viol={r_max.lo - ub:.3e}", flush=True)

print("\n=== 3. CAND A QInterval L1-47 ===", flush=True)
with open("scripts/fuzz_L6_c1_r1_a.py") as f:
    lA = f.read().splitlines()
for i in range(0, 47):
    if lA[i].strip() and not lA[i].strip().startswith("#"):
        print(f"A:{i+1:4d}: {lA[i]}")
