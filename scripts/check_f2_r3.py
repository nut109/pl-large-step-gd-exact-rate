#!/usr/bin/env python3
"""Check F2(s) = acos(1 - s^2) - s * atan(2*sqrt(2 - s^2)/(1 - s^2)) on (0, 1) for 3-line proof of gamma_split^NCVX < 2/(1+q)!"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import sympy as sp
import mpmath as mp

mp.mp.dps = 50
s = sp.Symbol("s", positive=True)
F2 = sp.acos(1 - s**2) - s * sp.atan(2 * sp.sqrt(2 - s**2) / (1 - s**2))
dF2 = sp.simplify(sp.diff(F2, s))
d2F2 = sp.simplify(sp.diff(F2, s, 2))
print("dF2/ds   =", dF2)
print("d2F2/ds2 =", sp.factor(d2F2))

for sv in [0.001, 0.05, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99, 0.999]:
    sm = mp.mpf(str(sv))
    v0 = mp.acos(1 - sm**2) - sm * mp.atan(2 * mp.sqrt(2 - sm**2) / (1 - sm**2))
    v2 = float(d2F2.subs(s, sv).evalf())
    th_t = mp.acos(1 - sm**2)
    th_c = mp.pi / 2 * sm
    print(f"  s={sv:5.3f}: F2={mp.nstr(v0,8):>12s}, F2''={v2:+12.6f}, th_t-th_c={mp.nstr(th_t - th_c, 6):>10s}")

# Check series of F2 at s -> 0+ and s -> 1-!
print("\nSeries of F2 at s=0:", sp.series(F2, s, 0, 6))
t = sp.Symbol("t", positive=True) # t = 1 - s^2
F2_t = sp.acos(t) - sp.sqrt(1 - t) * (sp.pi / 2 - sp.atan(t / (2 * sp.sqrt(1 + t))))
print("Series of F2 at t=1-s^2 -> 0+:", sp.series(F2_t, t, 0, 4))
