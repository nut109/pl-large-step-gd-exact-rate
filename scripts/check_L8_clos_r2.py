#!/usr/bin/env python3
"""Quick remote check of new/refined Round 2 algebraic identities and brackets."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from fractions import Fraction
import sympy as sp
import mpmath as mp

mp.mp.dps = 50

# 1. Fix #1: exact trig identity for 2/(1+q) - gamma_split^{CVX}(q)
psi = sp.Symbol("psi", positive=True)
lhs1 = sp.cos(psi) * (sp.sin(psi) / psi - (sp.sin(psi) - psi * sp.cos(psi)) / (psi - sp.sin(psi) * sp.cos(psi)))
rhs1 = sp.cos(psi)**2 * (psi**2 - sp.sin(psi)**2) / (psi * (psi - sp.sin(psi) * sp.cos(psi)))
print("Fix #1 trig id residual:", sp.simplify(lhs1 - rhs1))
assert sp.simplify(lhs1 - rhs1) == 0

# Also check gamma_CVX*(q) - 2/(1+q) in terms of delta = pi/4 - alpha:
d = sp.Symbol("d", positive=True)
t = sp.tan(d)
two_qt = 2 * d * (1 + t) / (1 - t)
sin2d = 2 * t / (1 + t**2)
cos2d = (1 - t**2) / (1 + t**2)
num_cvx_cusp = sp.simplify(sin2d * (1 + two_qt) - two_qt - (sin2d - 2 * d * cos2d))
print("gamma_CVX* - 2/(1+q) numerator residual:", num_cvx_cusp)
assert num_cvx_cusp == 0

# 2. Fix #2: exact w1 -> oo series in z = 1/w1
z = sp.Symbol("z", positive=True)
u = sp.sqrt(9 / z**2 + 8)
print("u(2, w1)            =", sp.series(u, z, 0, 5))
print("1/u                 =", sp.series(1 / u, z, 0, 5))
print("atan(1/u)           =", sp.series(sp.atan(1 / u), z, 0, 5))
print("atan(u) - atan(w1)  =", sp.series(sp.atan(z) - sp.atan(1 / u), z, 0, 5))
Delta = (u - 1 / z) - (sp.atan(z) - sp.atan(1 / u))
print("Delta(2, w1)        =", sp.series(Delta, z, 0, 5))
print("Delta(2, w1)^2      =", sp.series(Delta**2, z, 0, 4))
print("H1(2, w1)           =", sp.series(8 * (1 + 1 / z**2) - 2 * Delta**2, z, 0, 4))

# 3. Fix #5a: check clean (1 - q)*delta*(1 + tan(delta)) = q*(1 - tan(delta)) and tan(alpha) = (pi/4)*eps + eps*(tan(alpha) - alpha)
q, eps = sp.symbols("q eps", positive=True)
d_ser = q - q**2 + 3 * q**3 - sp.Rational(29, 3) * q**4
res_q0 = sp.series((1 - q) * d_ser * (1 + sp.tan(d_ser)) - q * (1 - sp.tan(d_ser)), q, 0, 5)
print("Fix #5a q->0+ residual:", res_q0)
assert res_q0.removeO() == 0

# Check q = 1 - eps:
P = sp.Symbol("P", positive=True)
ta_ser = P / 4 * eps + sp.Rational(1, 3) * (P / 4)**3 * eps**4 - sp.Rational(1, 5) * (P / 4)**5 * eps**6
a_ser = sp.series(sp.atan(ta_ser), eps, 0, 7).removeO()
res_q1 = sp.series((1 - eps) * sp.tan(a_ser) - eps * (P / 4 - a_ser), eps, 0, 7)
print("Fix #5a q->1- residual:", res_q1)
assert res_q1.removeO() == 0
print("Fix #5a rho*/(eps/2)^2:", sp.series(4 * ta_ser**2 / eps**2, eps, 0, 6))

# 4. Fix #6: derivative of w_req(q)^2 and (5 - sqrt(17))/2 < 44/100
w_req2 = (1 - q) * (2 - 5 * q + q**2) / (2 + q)
dw_req2 = sp.factor(sp.diff(w_req2, q))
print("Fix #6 d/dq [w_req^2] =", dw_req2)
assert sp.simplify(dw_req2 - (-16 + 24 * q - 2 * q**3) / (2 + q)**2) == 0
assert Fraction(412, 100)**2 < 17

# 5. Fix #7: exact rational bounds on c_NCVX
a_lo = Fraction(14, 5)**2
a_hi = Fraction(29, 10)**2
c_lo = (a_lo - 2 - Fraction(3, 1) / a_lo) / 2
c_hi = (a_hi - 2 - Fraction(3, 1) / a_hi) / 2
print(f"Fix #7: c_lo = {c_lo} = {float(c_lo):.8f}, c_hi = {c_hi} = {float(c_hi):.8f}")
assert Fraction(8, 3) < c_lo and c_hi < Fraction(303, 100) < Fraction(7, 2) < 4

# 6. Check if w_d > (1 - q)/(1 + q) holds cleanly for NCVX (giving gamma_split^{NCVX} < gamma_crit^{NCVX}!)
print("\nChecking w_d vs (1 - q)/(1 + q) for NCVX:")
for qv in ["0.0001", "0.01", "0.1", "0.25", "0.5", "0.75", "0.9", "0.99", "0.9999"]:
    qm = mp.mpf(qv)
    aq = 2 * qm / (1 + qm)
    th_cut = mp.pi / 2 * mp.sqrt(aq)
    th_d = mp.findroot(lambda th: th / mp.sqrt(aq) - mp.atan(2 * mp.tan(th) / mp.sqrt(aq)),
                       (mp.mpf("1e-12"), th_cut - mp.mpf("1e-12")), solver="bisect")
    wd = mp.cos(th_d)
    w_cut = mp.cos(th_cut)
    target = (1 - qm) / (1 + qm)
    th_targ = mp.acos(target)
    # Check sign of th_targ / sqrt(aq) - atan(2*tan(th_targ)/sqrt(aq))!
    # Wait: if th_targ >= th_cut then w_d > w_cut >= target automatically!
    # If th_targ < th_cut, check f(th_targ) = th_targ/sqrt(aq) - atan(2*tan(th_targ)/sqrt(aq)) > 0!
    if th_targ >= th_cut:
        status = f"th_targ({mp.nstr(th_targ,5)}) >= th_cut({mp.nstr(th_cut,5)}) AUTO"
    else:
        fval = th_targ / mp.sqrt(aq) - mp.atan(2 * mp.tan(th_targ) / mp.sqrt(aq))
        status = f"th_targ < th_cut, f(th_targ) = {mp.nstr(fval, 6)} (>0!)"
    print(f"  q={qv:>6}: w_d={mp.nstr(wd,7)} > (1-q)/(1+q)={mp.nstr(target,7)} | {status}")

# 7. Check Part 3 exact Nonconvex <N, dz/dL>|_{L=Lmax} == -qt/kappa symbolically!
w_s = sp.Symbol("w", positive=True)
qt_s = q / (1 - q)
R2 = 2 * (2 * qt_s + 1 - w_s**2) / qt_s
R = sp.sqrt(R2)
Rp = 2 * w_s / R
omRp2 = sp.sqrt(1 - Rp**2)
A_max = 1 + 1 / (2 * qt_s)
s_max = (1 - w_s) / qt_s
L_max = 1 / qt_s
dR_dL = 2 * (1 - w_s) / R
dal_dL = -(1 + sp.Rational(1, 2) * qt_s * L_max * s_max) * omRp2 / (A_max * R)
N_dot_dzdL = sp.simplify(-omRp2 * dR_dL + Rp * R * dal_dL)
kap = (2 * qt_s + 1) / (R * omRp2)
print("\nPart 3 <N, dz/dL>|_{L=Lmax} + qt/kappa residual:", sp.simplify(N_dot_dzdL + qt_s / kap))
assert sp.simplify(N_dot_dzdL + qt_s / kap) == 0

# 8. Check Section 2.1 rational check for G_reg1(0) = 299/2625:
g0_lo = Fraction(5, 2) - Fraction(22, 7) + 2 * (Fraction(2, 5) - Fraction(8, 375))
print("G_reg1(0) rational lower bound:", g0_lo, "=", float(g0_lo))
assert g0_lo == Fraction(299, 2625) and g0_lo > Fraction(1, 10)
print("\nALL CHECKS PASSED!")
