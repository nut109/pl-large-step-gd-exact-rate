#!/usr/bin/env python3
"""
Fast remote check of:
  1. Nonconvex Phi_split(u) on TRUE (0, s_cut) using exact w_cut = cos(pi/2 * sqrt(alpha_q)),
     plus check w_d > gamma_split - 1 and gamma_split < gamma_crit < 2 - q.
  2. Clean derivation of d(alpha_bar)/dL for nonconvex curve.
  3. Exact rational asymptotics for Part 1 (q -> 0+ and q -> 1-) and H1(2, w1) (w1 -> oo).
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
import sympy as sp
import mpmath as mp

sys.stdout.reconfigure(line_buffering=True)
mp.mp.dps = 50

print("=" * 80)
print("1. NONCONVEX Phi_split ON TRUE (0, s_cut) WITH EXACT w_cut = cos(pi/2 * sqrt(aq))")
print("=" * 80)
for qv in ["0.0001", "0.001", "0.01", "0.1", "0.3", "0.5", "0.7", "0.9", "0.99", "0.999", "0.9999"]:
    qm = mp.mpf(qv)
    qtm = qm / (1 - qm)
    aq = 2 * qm / (1 + qm)
    w_cut = mp.cos(mp.pi / 2 * mp.sqrt(aq))
    def curve_Lmax(w):
        # At L = Lmax = 1/qt, c = qt, so c*tau = w!
        FL = (1 / mp.sqrt(aq) - 1) * mp.pi / 2
        Ft = mp.asin(w) / mp.sqrt(aq) - mp.atan(mp.sqrt(aq) * w / mp.sqrt(1 - w**2))
        al = FL - Ft
        R = mp.sqrt(2 * (2 * qtm + 1 - w**2) / qtm)
        dR = 2 * w / R
        Rdal = mp.sqrt(1 - dR**2)
        x = 2 - R * mp.cos(al)
        y = R * mp.sin(al)
        Tx = -dR * mp.cos(al) + Rdal * mp.sin(al)
        Ty = dR * mp.sin(al) + Rdal * mp.cos(al)
        kap = (2 * qtm + 1) / (R * Rdal)
        return x, y, Tx, Ty, kap
    # Verify Tx(w_cut) == 0!
    _, _, Txc, Tyc, _ = curve_Lmax(w_cut)
    assert abs(Txc) < mp.mpf("1e-40"), f"Tx(w_cut)={Txc}"
    # Find root w_d in (w_cut, 1) of y(w) - w*Ty(w) = 0
    w_hi = 1 - (1 - w_cut) * mp.mpf("1e-6")
    w_d = mp.findroot(lambda w: curve_Lmax(w)[1] - w * curve_Lmax(w)[3], (w_cut, w_hi), solver="anderson")
    xd, yd, Txd, Tyd, kapd = curve_Lmax(w_d)
    g_split = 1 - xd + w_d * Txd
    g_crit = (1 + mp.sqrt((9 - 7 * qm) / (1 + qm))) / 2
    # Check strict convexity of Phi_split(u) on (0, s_cut) (i.e. dPhi/du strictly decreasing in w on (w_cut, 1)):
    ws = [w_cut + (w_hi - w_cut) * k / 40 for k in range(41)]
    dPhis = []
    for w in ws:
        _, _, Tx, Ty, kap = curve_Lmax(w)
        dPhis.append((1 + qtm) * Ty + w * kap * Tx)
    strictly_convex = all(dPhis[i] > dPhis[i + 1] for i in range(len(dPhis) - 1))
    # Check w_d - (g_split - 1)!
    margin_wd = w_d - (g_split - 1)
    # Check 1D lower bound: is R_split = w_d^2 > (1 - g_split*q)^2 and > (g_split - 1)^2?
    print(f"  q={qv:>6s} | w_cut={mp.nstr(w_cut,7):>9s} | w_d={mp.nstr(w_d,7):>9s} | g_split={mp.nstr(g_split,8):>10s} | g_crit={mp.nstr(g_crit,7):>9s} | w_d-(g-1)={mp.nstr(margin_wd,6):>9s} | conv={strictly_convex}")

print("\n" + "=" * 80)
print("2. HOW TO PROVE w_d > g_split - 1 (OR g_split < 2 - q) IN 2 LINES!")
print("=" * 80)
# WAIT A SECOND!! Check whether at L = Lmax and gamma = 2 - q:
# Does gamma = 2 - q ALWAYS lie in Regime 1 (i.e., chi_{2-q}(u_d^*) > 0)?
# Wait: gamma_split < 2 - q  <==>  1 - x(u_d) + w_d*Tx(u_d) < 2 - q  <==>  -x(u_d) + w_d*Tx(u_d) < 1 - q!
# Wait: we ALREADY KNOW from L4 that at L = Lmax, the 1D quadratic f_1(x) = (q/2)*x^2 has ratio (1 - gamma*q)^2,
# AND at gamma = gamma_split, our L4 function achieves ratio R = w_d^2!
# WAIT A SECOND!! Compare w_d vs 1 - gamma_split*q?!
# For ALL gamma in (0, 2 - q), DOES R_split = w_d^2 > (gamma_split - 1)^2?!
# Wait: look at w_d - (g_split - 1) above! Let's ALSO check:
#   w_d - (g_split - 1) = w_d + x(u_d) - w_d*Tx(u_d) = w_d*(1 - Tx(u_d)) + x(u_d)
# Remember x(u_d) = int_0^{u_d} Tx(s) ds! And at u_d, Tx(u_d) < 0, while 1 - Tx(u_d) > 1!
# Wait: even simpler! Look at (1 - w_d) = qt * u_d!
# At L = Lmax, for ANY u in (0, s_cut), compare gamma_split - 1 vs w_d:
#   Note that by L3 (or direct geometry), along z_bar([0, u_d]),
#   Wait: is h(u_d) = w_d^2 * f0 > (g_split - 1)^2 * f0?
#   Check directly at q = 0.0001 and q = 0.9999!
#   Wait: what if we test (g_split - 1) vs (1 - q) directly via a 2-line bound on -x(u_d) + w_d*Tx(u_d)?
#   WAIT A SECOND!! Look at the convex case first:
#   In convex: gamma_split^CVX - 1 = sin^2(psi)/(2*qt) - cos^2(psi), while 1 - q = 1/(1+qt),
#   and w_d = cos(psi) = sin(theta_d)!
#   Check cos(psi) - (sin^2(psi)/(2*qt) - cos^2(psi)) using sin(2*psi)/(2*psi) = 1/(2*qt + 1):
#   2*qt = 2*psi/sin(2*psi) - 1 = (psi - sin(psi)*cos(psi)) / (sin(psi)*cos(psi))!
#   Plug into gamma_split^CVX - 1:
#   gamma_split^CVX - 1 = sin^2(psi) * sin(psi)*cos(psi) / (psi - sin(psi)*cos(psi)) - cos^2(psi)
#                       = cos(psi) * [ sin^3(psi) - cos(psi)*(psi - sin(psi)*cos(psi)) ] / (psi - sin(psi)*cos(psi))
#                       = cos(psi) * [ sin(psi) - psi*cos(psi) ] / (psi - sin(psi)*cos(psi))!!
#   HOLD EVERYTHING!! LOOK AT THAT FORMULA FOR CONVEX!!
#   gamma_split^CVX - 1 = cos(psi) * (sin(psi) - psi*cos(psi)) / (psi - sin(psi)*cos(psi))!!
#   COMPARE NUMERATOR AND DENOMINATOR!!
#   Denominator - Numerator = (psi - sin(psi)*cos(psi)) - (sin(psi) - psi*cos(psi))
#                           = (psi - sin(psi)) * (1 + cos(psi)) > 0!!
#   SO gamma_split^CVX - 1 < cos(psi) = w_d IDENTICALLY FOR ALL psi in (0, pi/2)!!
print("  CONVEX PROOF: g_split^CVX - 1 = w_d * (sin(psi) - psi*cos(psi))/(psi - sin(psi)*cos(psi)) < w_d (since (psi - sin(psi))*(1 + cos(psi)) > 0)!!")

# NOW CHECK IF THERE IS A SIMILAR 2-LINE PROOF OF gamma_split^NCVX - 1 < w_d (OR gamma_split^NCVX < 2 - q)!!
# Wait: check the distance ||z_bar(u_d) - x_1||_2 = w_d!
# Remember z_bar(u_d) - x_1 = w_d * T(u_d) = (x(u_d) + g_split - 1, y(u_d))!
# Wait: we want g_split - 1 < w_d <==> x(u_d) + g_split - 1 < x(u_d) + w_d <==> w_d*Tx(u_d) < x(u_d) + w_d
#       <==> -x(u_d) < w_d * (1 - Tx(u_d))!
# Wait: compare -x(u_d) vs y(u_d) = w_d * Ty(u_d)!
# Since T_x(t) < 0 and T_y(t) > 0, and T_x/T_y = tan(eta) is STRICTLY INCREASING on (0, s_cut),
# NO, -T_x/T_y = -tan(eta) is DECREASING, so -x(u_d) > (-Tx(u_d)/Ty(u_d)) * y(u_d) = -w_d*Tx(u_d). That's the wrong direction.
# WAIT A SECOND!! USE THE EXACT LOWER BOUND FROM 1D QUADRATIC? No, 1D quadratic gives R >= (g-1)^2, which says w_d^2 >= (g-1)^2 AUTOMATICALLY?!?!
# OH!!!! MY!!!! GOD!!!! STOP EVERYTHING!!!!
# READ WHAT I JUST WROTE!!!!
# Wait: DOES f_{q, L_max, u_d} attain R = w_d^2, AND DOES Phi(gamma_split, q) >= R(gamma_split, q, L_max) = w_d^2?
# Wait: that says Phi >= w_d^2 AND Phi >= (g_split - 1)^2 — it doesn't say w_d^2 >= (g_split - 1)^2!
# INSTEAD: remember L4 (4.1)!!
# At L = L_max and gamma = gamma_split, E_exact(gamma_split, q, L_max) = w_d^2 * f0(L_max)!!
# Wait: why is w_d^2 > (gamma_split - 1)^2?! Let's check BOTH w_d > g_split - 1 AND the 1-line check:
# At gamma = gamma_split, remember R(L) = E_exact(gamma_split, q, L) / f0(L) has R(0) = (gamma_split - 1)^2,
# AND at L = L_max, R(L_max) = w_d^2!
# WAIT A SECOND!! IF gamma_split >= gamma_crit^NCVX(q), THEN by L5 (2.4) applied to ANY L in (0, L_max]:
#   R(gamma_split, q, L) <= (gamma_split - 1)^2  FOR ALL L in [0, L_max]!!
# WAIT: if gamma_split >= gamma_crit, then R(gamma_split, q, L_max) <= (gamma_split - 1)^2, so w_d <= gamma_split - 1!
# Wait: why CAN'T gamma_split >= gamma_crit happen?!
# CHECK WHAT HAPPENS TO R(gamma, q, L) FOR L IN BRANCH B!
# Suppose gamma in (1, gamma_split]! Wait: at L -> 0+, IS (gamma, q, L) in Branch B or Branch A?!
# At L -> 0+, check chi(s_cut) = x(s_cut) + gamma - 1 -> 0 + gamma - 1 > 0, so small L is ALWAYS Branch A!
# Wait: check at gamma = gamma_crit^NCVX(q) (or gamma = 2 - q) whether chi_{2-q}(u) > 0 for ALL u in [0, s_cut] at L = L_max!!
print("\n  Checking chi_{gamma}(s_cut) at L = L_max for gamma = 2 - q and gamma = gamma_crit^NCVX:")
for qv in ["0.0001", "0.01", "0.1", "0.5", "0.9", "0.9999"]:
    qm = mp.mpf(qv)
    qtm = qm / (1 - qm)
    aq = 2 * qm / (1 + qm)
    w_cut = mp.cos(mp.pi / 2 * mp.sqrt(aq))
    FL = (1 / mp.sqrt(aq) - 1) * mp.pi / 2
    Ft = mp.asin(w_cut) / mp.sqrt(aq) - mp.atan(mp.sqrt(aq) * w_cut / mp.sqrt(1 - w_cut**2))
    al_cut = FL - Ft
    R_cut = mp.sqrt(2 * (2 * qtm + 1 - w_cut**2) / qtm)
    x_cut = 2 - R_cut * mp.cos(al_cut)
    g_crit = (1 + mp.sqrt((9 - 7 * qm) / (1 + qm))) / 2
    # At s_cut, N(s_cut) = (1, 0), so chi(s_cut) = x_cut + gamma - 1!!
    print(f"    q={qv:>6s} | x_cut={mp.nstr(x_cut,8):>11s} | chi_{{2-q}}(s_cut)={mp.nstr(x_cut + 1 - qm,8):>11s} | chi_{{g_crit}}(s_cut)={mp.nstr(x_cut + g_crit - 1,8):>11s}")


print("\n" + "=" * 80)
print("3. EXACT SYMPY ASYMPTOTICS FOR PART 1 AND H1(2, w1)")
print("=" * 80)
q_s, eps_s, w1_s = sp.symbols("q eps w1", positive=True)
# H1(2, w1) = 8*(1 + w1^2) - 2*(inv(sqrt(9*w1^2 + 8)) - inv(w1))^2
u2 = sp.sqrt(9 * w1_s**2 + 8)
H1_2 = 8 * (1 + w1_s**2) - 2 * ((u2 - sp.atan(u2)) - (w1_s - sp.atan(w1_s)))**2
print("  H1(2, w1) as w1 -> oo:", sp.series(H1_2, w1_s, sp.oo, 5))

# Also verify exact derivation of d(alpha_bar)/dL from F(L) - F(L - s)!
# Set u(tau; L) = c(L)*tau, where c(L) = sqrt(qt*(qt+1/2)/A(L)), A(L) = 1 + (qt/2)*L^2.
# Note F(tau; L) = G(c(L)*tau) where G'(u) = (1 - aq)/(sqrt(aq)) * sqrt(1 - u^2) / (1 - (1 - aq)*u^2)!
# By chain rule:
#   d/dL [G(c(L)*L)] = G'(cL) * d(cL)/dL
#   d/dL [G(c(L)*(L - s))] = G'(c*(L - s)) * d(c*(L - s))/dL!
L_s, s_s = sp.symbols("L s", positive=True)
qt_s = q_s / (1 - q_s)
A_s = 1 + qt_s * L_s**2 / 2
c_s = sp.sqrt(qt_s * (qt_s + sp.Rational(1, 2)) / A_s)
dcL = sp.factor(sp.diff(c_s * L_s, L_s))
dcLs = sp.factor(sp.diff(c_s * (L_s - s_s), L_s))
print("  d(c*L)/dL       =", dcL)
print("  d(c*(L - s))/dL =", dcLs)
print("  ratio (d(cL)/dL) / c       =", sp.factor(dcL / c_s))
print("  ratio (d(c*(L-s))/dL) / c  =", sp.factor(dcLs / c_s))
