from fractions import Fraction
from decimal import Decimal
import sys
sys.path.insert(0, "scripts")
import fuzz_L6_c1_r1_a as F

qf, gf = Fraction(1, 2), Fraction(11, 10)
eval_D, sup_D = F.make_iv_verifier("D")
# Inspect each of 16 boxes on [0.43, 1.0]
Lmin, Lmax = Decimal("0.43"), Decimal("1.0")
# Quick test on subintervals by calling sup_D? No, let's test direct eval_D at L=0.5, 0.7, 0.9, 0.99, 1.0
for Ls in ["0.45", "0.60", "0.68", "0.69", "0.75", "0.90", "0.95", "0.99", "0.999", "1.0"]:
    r, mode, u = eval_D(qf, gf, Fraction(Ls), False)
    print(f"L={Ls:>6s}: ratio in [{r.lo:.10f}, {r.hi:.10f}], mode={mode}, u in [{u.lo:.6f}, {u.hi:.6f}]")

# Also check why B&B failed: check single box [a, b] near 0.685 and near 0.999!
try:
    lo_D, hi_D, bD = sup_D(qf, gf, Fraction(1, 1), Decimal("0.212"), False, max_boxes=400)
    print("With target 0.212:", lo_D, hi_D, bD)
except AssertionError as e:
    print("Even with target 0.212 failed:", e)
