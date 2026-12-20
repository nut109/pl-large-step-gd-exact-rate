#!/usr/bin/env python3
"""
Check a 3-line elementary proof of gamma_split^NCVX(q) < 2 - q for ALL q in (0, 1).
Recall: (gamma_split + 1)^2 = 4 + 2/qt - (3 + 2/qt)*w_d^2.
For q >= (5 - sqrt(17))/2 ~ 0.43845: 4 + 2/qt <= (3 - q)^2, so gamma_split < 2 - q AUTOMATICALLY!
For q in (0, 0.44): we only need w_d > w_req(q) := sqrt((2 - 7q + 6q^2 - q^3)/(2 + q))!
Check Phi_split(w_req) > 0 <==> tan(alpha(w_req)) > w_req * R * sqrt(1 - R'^2) / (R^2 - 2*w_req^2)!
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import sys
import sympy as sp
import mpmath as mp

sys.stdout.reconfigure(line_buffering=True)
mp.mp.dps = 40

q = sp.Symbol("q", positive=True)
qt = q / (1 - q)
# Exact w_req^2:
# (3 + 2/qt)*w_req^2 = 4 + 2/qt - (3 - q)^2
w_req2 = sp.factor(sp.simplify((4 + 2 / qt - (3 - q)**2) / (3 + 2 / qt)))
one_m_wreq2 = sp.factor(sp.simplify(1 - w_req2))
print("w_req^2     =", w_req2)
print("1 - w_req^2 =", one_m_wreq2)

# WAIT A SECOND!! Look at 1 - w_req^2 = q*(8 - 7q + q^2)/(2 + q) = q*(1-q)*(...)? Let's see!
# Even simpler: check 1 - w_d^2 vs 1 - w_req^2 AND check alpha(w_0) vs atan(rhs(w_0))!
# Recall at L = Lmax:
#   al(w) = (pi/2 - asin(w))/sqrt(aq) - (pi/2 - atan(sqrt(aq)*w/sqrt(1-w^2)))
#         = acos(w)/sqrt(aq) - atan(sqrt(1-w^2)/(sqrt(aq)*w))!
# Set theta = acos(w) in (0, pi/2), so w = cos(theta), sqrt(1-w^2) = sin(theta)!
# Then:
#   al(w) = theta / sqrt(aq) - atan(tan(theta) / sqrt(aq))!
# And what is rhs = w * R * sqrt(1 - R'^2) / (R^2 - 2*w^2) in terms of theta and aq?!
# Recall R^2 = 2*(2*qt + 1 - w^2)/qt = 4*(1/aq - (1-aq)/(2*aq)*w^2)? Let's express cleanly via aq = 2*q/(1+q)!
aq_s, th_s = sp.symbols("aq th", positive=True)
# qt = aq / (2*(1 - aq))
qt_a = aq_s / (2 * (1 - aq_s))
w_th = sp.cos(th_s)
R2_a = sp.simplify(2 * (2 * qt_a + 1 - w_th**2) / qt_a)
# R * sqrt(1 - R'^2) = sqrt(R^2 - 4*w^2)
Rsq_om = sp.factor(sp.simplify(R2_a - 4 * w_th**2))
denom_rhs = sp.factor(sp.simplify(R2_a - 2 * w_th**2))
print("R^2 - 4*w^2 =", Rsq_om)
print("R^2 - 2*w^2 =", denom_rhs)
rhs_a = sp.simplify(w_th * sp.sqrt(Rsq_om) / denom_rhs)
print("rhs(th, aq) =", rhs_a)

# WAIT A SECOND!! LOOK AT al(w) vs atan(rhs(w))!!
# Recall: Phi_split(u) > 0  <==>  y(u) > w*Ty(u)  <==>  al(w) > atan(rhs(w)) (when al(w) < pi/2; or even simpler, when al(w) >= pi/2? No, u < s_cut => al < pi/2!)
# WAIT: check theta_req = acos(w_req) vs theta_cut = (pi/2)*sqrt(aq)!
print("\nComparing theta_cut = (pi/2)*sqrt(aq), theta_d, theta_req = acos(w_req) for q in (0, 0.438):")
for qv in ["0.0001", "0.001", "0.01", "0.05", "0.1", "0.2", "0.3", "0.4", "0.43"]:
    qm = mp.mpf(qv)
    aq = 2 * qm / (1 + qm)
    th_cut = mp.pi / 2 * mp.sqrt(aq)
    w_r2 = (2 - 7 * qm + 6 * qm**2 - qm**3) / (2 + qm)
    th_req = mp.acos(mp.sqrt(w_r2))
    # Compute al(th_req) and atan(rhs(th_req)):
    # Wait: if th_req >= th_cut, then w_req <= w_cut < w_d AUTOMATICALLY!!!!
    # CHECK IF th_req >= th_cut!!
    if th_req >= th_cut:
        print(f"  q={qv:>6s} | th_req={mp.nstr(th_req,7)} >= th_cut={mp.nstr(th_cut,7)}  ==>  w_req <= w_cut < w_d AUTOMATICALLY!!")
    else:
        # Compute al and atan(rhs) at th_req:
        w = mp.sqrt(w_r2)
        s = mp.sin(th_req)
        al = th_req / mp.sqrt(aq) - mp.atan(mp.tan(th_req) / mp.sqrt(aq))
        qtm = qm / (1 - qm)
        R2 = 2 * (2 * qtm + 1 - w**2) / qtm
        rhs = w * mp.sqrt(R2 - 4 * w**2) / (R2 - 2 * w**2)
        print(f"  q={qv:>6s} | th_req={mp.nstr(th_req,7)} < th_cut={mp.nstr(th_cut,7)} | al={mp.nstr(al,7)} vs atan(rhs)={mp.nstr(mp.atan(rhs),7)} | diff={mp.nstr(al - mp.atan(rhs),6)}")
