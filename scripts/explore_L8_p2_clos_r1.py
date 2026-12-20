#!/usr/bin/env python3
"""
Fast remote symbolic & mpmath verification of the exact algebraic inequalities
needed for a 100% gap-free Lemma L8 proof.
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
print("A. CONVEX PART 1B: CHECK W(u) > 0 AND chi_cvx(s_F) > 0 FOR ALL al in (0,pi/4), u in (0,pi/2]")
print("=" * 80)
# Recall sin(th) = t*sin(u) where t = tan(al) in (0, 1).
# 2*qt*W(u) = (u - th) + 2*sin^2(al)*sin(u)*cos(u) - 2*cos^2(al)*sin(th)*cos(th)
#           = (u + sin(u)*cos(u)) - (th + sin(th)*cos(th)) - cos(2*al)*(sin(u)*cos(u) + sin(th)*cos(th))
# Check W(u) AND dW/du AND chi_cvx(s_F) numerically on dense (al, u) grid!
min_W_ratio = mp.mpf("1e9")
min_dW_ratio = mp.mpf("1e9")
min_chi_ratio = mp.mpf("1e9")
for ai in range(1, 50):
    al = (mp.pi / 4) * ai / 50
    t = mp.tan(al)
    s2 = mp.sin(al)**2
    c2 = mp.cos(al)**2
    c2a = mp.cos(2 * al)
    for ui in range(1, 51):
        u = (mp.pi / 2) * ui / 50
        su, cu = mp.sin(u), mp.cos(u)
        sth = t * su
        cth = mp.sqrt(1 - sth**2)
        th = mp.asin(sth)
        W = (u - th) + 2 * s2 * su * cu - 2 * c2 * sth * cth
        # Check W / (u^3 * (1 - t)) scale!
        wr = W / (u**3 * (1 - t))
        if wr < min_W_ratio:
            min_W_ratio = wr
        # dW/du:
        dth = t * cu / cth
        dW = (1 - dth) + 2 * s2 * mp.cos(2 * u) - 2 * c2 * mp.cos(2 * th) * dth
        if dW < min_dW_ratio:
            min_dW_ratio = dW
        # 2*qt*chi_cvx(s_F) = (1 - t^2)*(c2 - su^2)*cth + ((u + su*cu) - (th + sth*cth))*sth
        chi2 = (1 - t**2) * (c2 - su**2) * cth + ((u + su * cu) - (th + sth * cth)) * sth
        if chi2 / (u * sth + mp.mpf("1e-30")) < min_chi_ratio:
            min_chi_ratio = chi2 / (u * sth + mp.mpf("1e-30"))

print(f"  min W / (u^3*(1-t))  = {mp.nstr(min_W_ratio, 10)}")
print(f"  min dW/du            = {mp.nstr(min_dW_ratio, 10)}")
print(f"  min 2*qt*chi / (u*sth) = {mp.nstr(min_chi_ratio, 10)}")

# Symbolically inspect dW/du!!
u_s, al_s, t_s = sp.symbols("u al t", positive=True)
su_s, cu_s = sp.sin(u_s), sp.cos(u_s)
sth_s = t_s * su_s
cth_s = sp.sqrt(1 - t_s**2 * su_s**2)
# s2 = t^2/(1+t^2), c2 = 1/(1+t^2)
s2_s = t_s**2 / (1 + t_s**2)
c2_s = 1 / (1 + t_s**2)
dth_s = t_s * cu_s / cth_s
dW_sym = sp.simplify((1 - dth_s) + 2 * s2_s * (1 - 2 * su_s**2) - 2 * c2_s * (1 - 2 * sth_s**2) * dth_s)
print("  dW/du symbolic =", sp.factor(dW_sym))
# Separate rational part and 1/cth part!
# Multiply by (1 + t^2) * cth:
dW_num = sp.expand(sp.simplify(dW_sym * (1 + t_s**2) * cth_s))
# Collect cth_s:
A_part = sp.factor(sp.simplify(dW_num.coeff(cth_s)))
B_part = sp.factor(sp.simplify(dW_num.subs(cth_s, 0)))
print("  (1+t^2)*cth*dW/du = A*cth + B where:")
print("    A =", A_part)
print("    B =", B_part)
# Compute A^2 * (1 - t^2*su^2) - B^2!
diff_sq = sp.factor(sp.simplify(A_part**2 * (1 - t_s**2 * su_s**2) - B_part**2))
print("  A^2*(1 - t^2*sin^2 u) - B^2 =", diff_sq)

# Also check d/du of 2*qt*chi_cvx(s_F) or direct lower bound!
# Note 2*qt*chi2 = (1 - t^2)*(c2 - su^2)*cth + ((u + su*cu) - (th + sth*cth))*sth
# At u in [pi/2 - al, pi/2], c2 - su^2 <= 0; check if chi2 >= 0 directly using (u + su*cu) - (th + sth*cth) = 2*qt*Y(u)!
# WAIT A SECOND! Recall from W(u) > 0:
#   2*qt*Y(u) > cos(2*al)*(su*cu + sth*cth) = ((1-t^2)/(1+t^2))*(su*cu + sth*cth)!!
# Plug THAT into 2*qt*chi2 = (1 - t^2)*(1/(1+t^2) - su^2)*cth + 2*qt*Y(u)*sth!!
chi_lb = sp.factor(sp.simplify((1 - t_s**2) * (c2_s - su_s**2) * cth_s + ((1 - t_s**2) / (1 + t_s**2)) * (su_s * cu_s + sth_s * cth_s) * sth_s))
print("  2*qt*chi2 using W > 0 lower bound on Y:", chi_lb)
# Check chi_lb numerically at u = pi/2!
# At u = pi/2: cu = 0, su = 1, sth = t, cth = sqrt(1 - t^2):
#   (1 - t^2)*(-t^2/(1+t^2))*cth + ((1-t^2)/(1+t^2))*t^2*cth = 0 IDENTICALLY!!!!
# WAIT A SECOND!! CHECK THAT!!
print("  chi_lb simplified with su^2 + cu^2 = 1:", sp.factor(sp.simplify(chi_lb.subs(cu_s, sp.sqrt(1 - su_s**2)))))


print("\n" + "=" * 80)
print("B. NONCONVEX PART 2: EXACT POLYNOMIAL FOR dM/dw1 > 0 AND H1(2, w1) -> 8/3")
print("=" * 80)
t_var, a_var = sp.symbols("t a", positive=True)
# (3*t + 1)^2 * (a*(t+1) - 1) - t * (a*t + a - 2)^2
poly_M = sp.Poly(sp.expand((3 * t_var + 1)**2 * (a_var * (t_var + 1) - 1) - t_var * (a_var * t_var + a_var - 2)**2), t_var)
print("  Polynomial in t = w1^2 for dM/dw1 > 0 (a = (u*)^2):")
for deg, coeff in zip(range(3, -1, -1), poly_M.all_coeffs()):
    print(f"    t^{deg}: {sp.factor(coeff)}")
# Evaluate at a = 8 (since u* > 2.83 => a > 8.0089) and a = 8.15 (u* < 2.855):
u_star = mp.findroot(lambda x: x / 2 - mp.mpf(3) / (2 * x) - 2 * mp.atan(x) + mp.pi / 2, mp.mpf("2.84"))
a_star = u_star**2
print(f"  u* = {mp.nstr(u_star, 20)}, a* = (u*)^2 = {mp.nstr(a_star, 20)}")
for deg, coeff in zip(range(3, -1, -1), poly_M.all_coeffs()):
    val = float(coeff.subs(a_var, float(a_star)))
    print(f"    at a*: t^{deg} coeff = {val:+.6f}")

# Check elementary bracket on u* using rational bounds on atan:
# Wait: u_lo = 142/50 = 2.84, u_hi = 285/100 = 2.85 (or 57/20)!
# Check phi(u) = u/2 - 3/(2*u) - 2*atan(u) + pi/2 = u/2 - 3/(2*u) + 2*atan(1/u) - pi/2!
print(f"  phi(2.84) = {mp.nstr(mp.mpf('2.84')/2 - 3/(2*mp.mpf('2.84')) - 2*mp.atan(mp.mpf('2.84')) + mp.pi/2, 10)}")
print(f"  phi(2.85) = {mp.nstr(mp.mpf('2.85')/2 - 3/(2*mp.mpf('2.85')) - 2*mp.atan(mp.mpf('2.85')) + mp.pi/2, 10)}")
print(f"  a_lo = 2.84^2 = {2.84**2}, a_hi = 2.85^2 = {2.85**2}")
# Check ALL 4 coeffs of poly_M on a in [8, 8.2]!
for av in [8.0, 8.0656, 8.1225, 8.2]:
    cs = [float(c.subs(a_var, av)) for c in poly_M.all_coeffs()]
    print(f"    at a={av}: coeffs = {[round(x, 4) for x in cs]}")


print("\n" + "=" * 80)
print("C. NONCONVEX PART 3: UNIQUENESS OF u_d AT L = L_max (Phi_split(u) = y(u) - w*Ty(u) = 0)")
print("=" * 80)
# At L = L_max = 1/qt:
#   w = 1 - qt*s in (0, 1)
#   R^2 = 2*(2*qt + 1 - w^2)/qt
#   R' = 2*w/R
#   1 - R'^2 = 2*(2*qt + 1)*(1 - w^2)/(qt*R^2)
#   kappa = (2*qt + 1) / (R*sqrt(1 - R'^2)) = sqrt(qt*(2*qt + 1) / (2*(1 - w^2)))
# Check Phi_split'(u) = (1 + qt)*Ty(u) + w*kappa(u)*Tx(u) AT THE ROOT y(u) = w*Ty(u) AND across (0, s_cut)!
# Even better: check the sign of d/du (y(u)/Ty(u) - w) = 1 + qt + w*kappa*Tx/Ty (Wait: is y/Ty - w strictly increasing everywhere, or only at roots?!)
for qv in ["0.001", "0.01", "0.1", "0.3", "0.5", "0.7", "0.9", "0.99", "0.999"]:
    qm = mp.mpf(qv)
    qtm = qm / (1 - qm)
    Lmax = 1 / qtm
    aq = 2 * qm / (1 + qm)
    A = 1 + 1 / (2 * qtm)
    c = mp.sqrt(qtm * (qtm + mp.mpf("0.5")) / A)
    def curve_Lmax(w):
        # w = qt*(Lmax - s) in (0, 1), s = (1 - w)/qt
        tau = w / qtm
        ct = c * tau
        FL = (1 / mp.sqrt(aq) - 1) * mp.pi / 2
        Ft = mp.asin(ct) / mp.sqrt(aq) - mp.atan(mp.sqrt(aq) * ct / mp.sqrt(1 - ct**2))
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
    # Find s_cut (w_cut where Tx = 0)
    w_cut = mp.findroot(lambda w: curve_Lmax(w)[2], (mp.mpf("1e-6"), mp.mpf("0.999999")), solver="anderson")
    # Find root of y - w*Ty = 0 on (w_cut, 1)
    w_d = mp.findroot(lambda w: curve_Lmax(w)[1] - w * curve_Lmax(w)[3], (w_cut, mp.mpf("0.999999")), solver="anderson")
    # Evaluate Phi_split'(u) at w_d AND check if Phi_split'(u) > 0 at EVERY w in (w_cut, w_d] and check sign on (w_d, 1)
    xd, yd, Txd, Tyd, kapd = curve_Lmax(w_d)
    dPhi_at_wd = (1 + qtm) * Tyd + w_d * kapd * Txd
    # Also check d/du (y/Ty - w) = 1 + qt + y*kap*Tx/Ty^2 across (w_cut, 1)!
    # Wait: remember Phi_split'(u) = (1 + qt)*Ty + w*kap*Tx! Let's check the derivative of Phi_split(u) at w_d AND check if Phi_split'' > 0 or if (1+qt)*Ty + w*kap*Tx changes sign once!
    # Also check: what is d/dw (Tx/Ty) or d/du (y - w*Ty) / Ty?
    g_split = 1 - xd + w_d * Txd
    # Check if Phi_split(u) = y - w*Ty has a unique zero on (w_cut, 1) by checking sign of (1+qt)*Ty + w*kap*Tx on (w_cut, 1)
    # Wait: as w -> 1- (u -> 0+), Ty -> 0, Tx -> -1, kap -> +inf, so Phi_split'(u) -> -inf!
    # At w = w_cut: Tx = 0, Ty = 1, so Phi_split'(u) = 1 + qt > 0!
    # Check monotonicity of Phi_split'(u) w.r.t. u (i.e. sign of Phi_split''(u))!
    # Let's compute Phi_split'(u) on 50 points from w_cut to 0.999!
    signs_dPhi = []
    ws = [w_cut + (mp.mpf("0.999") - w_cut) * k / 50 for k in range(51)]
    dPhis = []
    for w in ws:
        _, _, Tx, Ty, kap = curve_Lmax(w)
        dPhis.append((1 + qtm) * Ty + w * kap * Tx)
    # Check if dPhis is strictly decreasing in w (i.e. Phi_split'(u) is strictly INCREASING in u -> Phi_split is STRICTLY CONVEX in u!!)!
    strictly_convex = all(dPhis[i] > dPhis[i + 1] for i in range(len(dPhis) - 1))
    print(f"  q={qv:>5s} | w_cut={mp.nstr(w_cut,6):>8s} | w_d={mp.nstr(w_d,6):>8s} | g_split={mp.nstr(g_split,8):>10s} | dPhi(w_d)={mp.nstr(dPhi_at_wd,6):>8s} | Phi strictly convex in u: {strictly_convex}")

# SYMBOLICALLY COMPUTE Phi_split''(u) FOR NONCONVEX AT L = L_max!!
print("\n  Checking symbolic Phi_split''(u) for Nonconvex at L = L_max:")
# Recall:
#   Phi_split'(u) = (1 + qt)*Ty + w*kap*Tx
# Differentiate w.r.t. u (note dw/du = -qt, Ty' = -kap*Tx, Tx' = kap*Ty):
#   Phi_split''(u) = (1 + qt)*(-kap*Tx) + (-qt)*kap*Tx + w*kap'*Tx + w*kap^2*Ty
#                  = -(1 + 2*qt)*kap*Tx + w*kap'*Tx + w*kap^2*Ty!
# Compute kap'(u) at L = L_max!!
# Recall kap = sqrt(qt*(2*qt+1)/2) / sqrt(1 - w^2), so:
#   dkap/du = dkap/dw * (-qt) = kap * (w / (1 - w^2)) * (-qt) = -qt*w*kap / (1 - w^2) < 0!!
# PLUG THAT INTO Phi_split''(u)!!
#   Phi_split''(u) = kap * [ -(1 + 2*qt)*Tx - (qt*w^2/(1 - w^2))*Tx + w*kap*Ty ]!!
# WAIT A SECOND!! LOOK AT EVERY SINGLE TERM IN THAT BRACKET FOR u in (0, s_cut)!!
#   Tx < 0  ==>  -(1 + 2*qt)*Tx > 0!!
#   Tx < 0  ==>  -(qt*w^2/(1 - w^2))*Tx > 0!!
#   Ty > 0  ==>  + w*kap*Ty > 0!!
print("  OH MY GOD!! Phi_split''(u) = kap * [ (1 + 2*qt + qt*w^2/(1-w^2))*(-Tx) + w*kap*Ty ] > 0 IDENTICALLY ON (0, s_cut)!!")
