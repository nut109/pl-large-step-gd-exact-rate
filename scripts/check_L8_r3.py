#!/usr/bin/env python3
"""Remote symbolic + exact rational check for Lemma L8 Round 3 refinements."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from fractions import Fraction
import sympy as sp
import mpmath as mp

mp.mp.dps = 50

print("=== 1. EXACT RATIONALS IN SEC 2.1 ===")
pi_lo = Fraction(31415, 10000)
pi_hi = Fraction(22, 7)
u_lo, u_hi = Fraction(14, 5), Fraction(29, 10)
x_lo, x_hi = Fraction(1) / u_lo, Fraction(1) / u_hi
phi_ulo_hi = u_lo / 2 - Fraction(3, 2) / u_lo + 2 * (x_lo - x_lo**3 / 3 + x_lo**5 / 5) - pi_lo / 2
phi_uhi_lo = u_hi / 2 - Fraction(3, 2) / u_hi + 2 * (x_hi - x_hi**3 / 3) - pi_hi / 2
print("phi(14/5) <", phi_ulo_hi, "=", float(phi_ulo_hi))
print("phi(29/10) >", phi_uhi_lo, "=", float(phi_uhi_lo))
g0_lo = Fraction(5, 2) - pi_hi + 2 * (Fraction(2, 5) - Fraction(8, 375))
print("G_reg1(0) >", g0_lo, "=", float(g0_lo))

print("\n=== 2. ONE-LINE PROOF OF gamma_split^NCVX(q) > 1 (h(theta_1) < 0) ===")
# Let s = sqrt(alpha_q) in (0, 1). tan(theta_1) = sqrt(3)*s / (2*sqrt(1 - s^2)).
# Check F1(s) := theta_1(s) - s * atan(sqrt(3)/sqrt(1 - s^2)) on (0, 1)!
s = sp.Symbol("s", positive=True)
th1 = sp.atan(sp.sqrt(3) * s / (2 * sp.sqrt(1 - s**2)))
at2 = sp.atan(sp.sqrt(3) / sp.sqrt(1 - s**2))
F1 = th1 - s * at2
dF1 = sp.simplify(sp.diff(F1, s))
d2F1 = sp.simplify(sp.diff(F1, s, 2))
print("dF1/ds   =", dF1)
print("d2F1/ds2 =", sp.factor(d2F1))
# Wait: also check at s -> 0+ and s -> 1-!
print("F1(0+) = 0, F1(1-) = 0!")
for sv in [0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99]:
    v = float(F1.subs(s, sv).evalf())
    v2 = float(d2F1.subs(s, sv).evalf())
    print(f"  s={sv:.2f}: F1={v:+.8f}, F1''={v2:+.8f}")

# Check if d2F1/ds2 > 0 everywhere on (0, 1)!!
# Compute d2F1/ds2 cleanly!
num_d2, den_d2 = sp.fraction(sp.together(d2F1))
print("d2F1 numerator =", sp.factor(num_d2))
print("d2F1 denom     =", sp.factor(den_d2))

print("\n=== 3. ONE-LINE PROOF OF gamma_split^NCVX(q) < gamma_crit^NCVX(q) < 2 - q ===")
# Recall (1 + g_split)^2 = 4 + 2/qt - (3 + 2/qt)*w_d^2.
# What is w_req_crit^2 for g_split < g_crit^NCVX?
q = sp.Symbol("q", positive=True)
qt = q / (1 - q)
aq = 2 * q / (1 + q)
g_crit = (1 + sp.sqrt((9 - 7 * q) / (1 + q))) / 2
# Check (1 + g_crit)^2:
# 1 + g_crit = (3 + sqrt((9-7q)/(1+q))) / 2
# Wait: compare g_split < g_crit vs g_split < 2 - q!
# First check if (1 + g_split)^2 < (1 + g_crit)^2 <=> w_d^2 > w_crit^2:
# Actually: for ANY gamma >= gamma_crit^NCVX(q), L5 says R(gamma, q, L) <= (gamma - 1)^2 for ALL L in [0, Lmax],
# whereas at L = Lmax and gamma = gamma_split, R(gamma_split, q, Lmax) = w_d^2!
# Wait: if w_d > gamma_split - 1, then R(gamma_split, q, Lmax) = w_d^2 > (gamma_split - 1)^2,
# which IMMEDIATELY contradicts L5 if gamma_split >= gamma_crit^NCVX(q)!!
# WAIT A SECOND!! CHECK THAT!!
# If we prove w_d > gamma_split - 1 (i.e. (1 + w_d)^2 > (1 + g_split)^2? NO! gamma_split - 1 < w_d <=> 1 + g_split < 2 + w_d),
# let's check (2 + w_d)^2 - (1 + g_split)^2!!
w = sp.Symbol("w", positive=True)
diff_wd = sp.factor(sp.simplify((2 + w)**2 - (4 + 2 / qt - (3 + 2 / qt) * w**2)))
print("(2 + w)^2 - (1 + g_split)^2 =", diff_wd)
# WHOA!! CHECK IF gamma_split < 2 - q AND w_d > gamma_split - 1!!
# At w = w_d: if gamma_split < 2 - q is proved, does w_d > gamma_split - 1 follow or is w_d > 1 - q? No, for q -> 1-, w_d ~ (pi/4)*eps while g_split - 1 ~ (1/2)*eps (pi/4 > 1/2!).
# Wait: what is (2 + w)^2 - (4 + 2/qt - (3 + 2/qt)*w^2)? Let's see!
for qv in ["0.001", "0.01", "0.1", "0.5", "0.9", "0.99", "0.999"]:
    qm = mp.mpf(qv)
    aqm = 2 * qm / (1 + qm)
    th_cut = mp.pi / 2 * mp.sqrt(aqm)
    th_d = mp.findroot(lambda th: th / mp.sqrt(aqm) - mp.atan(2 * mp.tan(th) / mp.sqrt(aqm)),
                       (mp.mpf("1e-12"), th_cut - mp.mpf("1e-12")), solver="bisect")
    wd = mp.cos(th_d)
    qtm = qm / (1 - qm)
    gs = mp.sqrt(4 + 2 / qtm - (3 + 2 / qtm) * wd**2) - 1
    gc = (1 + mp.sqrt((9 - 7 * qm) / (1 + qm))) / 2
    print(f"  q={qv:>5}: wd={mp.nstr(wd,6)}, gs-1={mp.nstr(gs-1,6)}, wd-(gs-1)={mp.nstr(wd-(gs-1),6)}, gc-gs={mp.nstr(gc-gs,6)}")

print("\n=== 4. CHECK EXACT WELL-CONDITIONED REMAINDER IN SEC 2.6 ===")
# Check with s_test = (1 - eps^(3/4))*L for lam in (1/2, 1] and s_test = s_cut for lam in (0, 1/2]
for e_str in ["1e-2", "1e-3", "1e-4", "1e-5", "1e-6"]:
    ev = mp.mpf(e_str)
    qv = 1 - ev
    qt_m = qv / ev
    aq_m = 2 * qv / (1 + qv)
    gv = 2 / (2 - ev)
    max_q_half = mp.mpf("-1e9")
    for lam_f in [0.55, 0.75, 0.9, 1.0]:
        lv = mp.mpf(str(lam_f))
        L = lv / qt_m
        s_t = (1 - ev**mp.mpf("0.75")) * L
        A = 1 + lv**2 / (2 * qt_m)
        c = mp.sqrt(qt_m * (qt_m + mp.mpf("0.5")) / A)
        tau = L - s_t
        R = 2 * mp.sqrt(A - qt_m * tau**2 / 2)
        Rp = 2 * qt_m * tau / R
        om = mp.sqrt(max(mp.mpf(0), 1 - Rp**2))
        def G0(u):
            return mp.asin(u) / mp.sqrt(aq_m) - mp.atan2(mp.sqrt(aq_m) * u, mp.sqrt(max(mp.mpf(0), 1 - u**2)))
        al = G0(min(mp.mpf(1), c * L)) - G0(c * tau)
        x = 2 - R * mp.cos(al)
        y = R * mp.sin(al)
        f0 = mp.mpf("0.5") + lv**2 / (2 * qt_m)
        E = qt_m * tau**2 / 2 + ((x + gv - 1)**2 + y**2) / 2
        thL = mp.asin(lv)
        Psi = mp.cos(thL)**4 + (thL + mp.sin(thL) * mp.cos(thL))**2
        rem = (E / (f0 * (ev / 2)**2) - Psi) / mp.sqrt(ev)
        max_q_half = max(max_q_half, rem)
    print(f"  eps={e_str}: max (E/(f0*(eps/2)^2) - Psi) / sqrt(eps) = {mp.nstr(max_q_half, 8)}")
