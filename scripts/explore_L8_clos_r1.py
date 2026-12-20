#!/usr/bin/env python3
"""
Remote symbolic + high-precision exploration for Lemma L8 proof design.
CPU-only, no local heavy compute.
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
print("TEST 1: CONVEX GLOBAL UPPER BOUND AT gamma = gamma_CVX*(q)")
print("=" * 80)

def solve_alpha_cvx(q_val):
    qt = q_val / (1 - q_val)
    return mp.findroot(lambda a: mp.pi / 4 - a - qt * mp.tan(a), mp.mpf("0.4") if q_val < 0.5 else mp.mpf("0.1"))

def cvx_E_arc(q_val, gamma_val, aL, th):
    qt = q_val / (1 - q_val)
    x = (mp.sin(th)**2 - mp.sin(aL)**2) / (2 * qt)
    y = ((aL + mp.sin(aL) * mp.cos(aL)) - (th + mp.sin(th) * mp.cos(th))) / (2 * qt)
    E = mp.sin(th)**2 / (2 * qt) + mp.mpf("0.5") * (x + gamma_val - 1)**2 + mp.mpf("0.5") * y**2
    f0 = mp.mpf("0.5") + mp.sin(aL)**2 / (2 * qt)
    return E / f0, x + gamma_val - 1, y

# Test several explicit test-angle choices th(aL) for ALL aL in (0, pi/2]:
# Candidate A: th_A(aL) = pi/2 - aL for aL >= pi/4, else ... wait what about when aL < pi/4?
# Candidate B: exact optimal th*(aL) -> check sign of dR/daL!
# Candidate C: th_C(aL) = asin(sqrt(max(0, sin^2(aL) - cos(2*alpha)))) (which makes X = 0 for sin(aL) >= sqrt(cos(2*alpha))!)
# Candidate D: linear or tangent choice: tan(th) = ...
print("Testing explicit test curves th(aL) vs tan^2(alpha):")
for q_str in ["0.001", "0.05", "0.25", "0.5", "0.8", "0.99", "0.999"]:
    qv = mp.mpf(q_str)
    qt = qv / (1 - qv)
    al = solve_alpha_cvx(qv)
    gstar = 1 + mp.cos(2 * al) / (2 * qt)
    target = mp.tan(al)**2
    aL_star = mp.pi / 2 - al
    # Check Candidate A (th = pi/2 - aL on [pi/4, pi/2]) and Candidate C (X=0) and Candidate E (th = aL * al / aL_star)
    # Wait: also check Candidate F: sin(th) = (sin(aL)/cos(al)) * sin(al) = sin(aL)*tan(al)!!
    # WHOA!! CHECK CANDIDATE F: sin(th) = sin(aL) * tan(al) (valid for ALL aL in [0, pi/2] since tan(al) < 1!!)!
    # Wait: at aL = aL* = pi/2 - al: sin(aL*) = cos(al), so sin(th) = cos(al)*tan(al) = sin(al) => th = al!!
    max_excess_F = mp.mpf("-1e9")
    max_excess_A = mp.mpf("-1e9")
    max_excess_C = mp.mpf("-1e9")
    max_excess_G = mp.mpf("-1e9")
    for k in range(1, 201):
        aL = (mp.pi / 2) * k / 200
        # F: sin(th) = sin(aL) * tan(al)
        th_F = mp.asin(mp.sin(aL) * mp.tan(al))
        rF, _, _ = cvx_E_arc(qv, gstar, aL, th_F)
        if rF - target > max_excess_F:
            max_excess_F = rF - target
        # A: if aL >= pi/4: pi/2 - aL, else aL
        if aL >= mp.pi / 4:
            th_A = mp.pi / 2 - aL
            rA, _, _ = cvx_E_arc(qv, gstar, aL, th_A)
            if rA - target > max_excess_A:
                max_excess_A = rA - target
        # C: sin^2(th) = max(0, sin^2(aL) - cos(2*al))
        s2C = max(mp.mpf(0), mp.sin(aL)**2 - mp.cos(2 * al))
        th_C = mp.asin(mp.sqrt(s2C))
        if th_C <= aL:
            rC, _, _ = cvx_E_arc(qv, gstar, aL, th_C)
            if rC - target > max_excess_C:
                max_excess_C = rC - target
        # G: tan(th) = tan(al) * cot(aL) ? At aL=pi/2-al, cot(aL)=tan(al) no! tan(th) = tan^2(al)*tan(aL)? No, at aL=aL*, tan(aL*)=cot(al), so tan(th)=tan^2(al)*tan(aL)=tan(al)!!
        # WAIT: CHECK CANDIDATE G: tan(th) = tan^2(al) * tan(aL)!!
        # Since tan^2(al) < 1, th < aL for ALL aL in (0, pi/2) (and th = pi/2 at aL = pi/2? Wait at aL=pi/2, th=pi/2 -> bad!).
        # What about exact optimal th*(aL)?
        def eq_th(th):
            x = (mp.sin(th)**2 - mp.sin(aL)**2) / (2 * qt) + gstar - 1
            y = ((aL + mp.sin(aL) * mp.cos(aL)) - (th + mp.sin(th) * mp.cos(th))) / (2 * qt)
            return (1 + x) * mp.sin(th) - y * mp.cos(th)
        th_opt = mp.findroot(eq_th, (mp.mpf(0), aL), solver="anderson")
        rOpt, xOpt, yOpt = cvx_E_arc(qv, gstar, aL, th_opt)
        if rOpt - target > max_excess_G:
            max_excess_G = rOpt - target
    print(f"  q={q_str:>5s} | alpha={mp.nstr(al,8):>10s} | max(rF-t)={mp.nstr(max_excess_F,6):>12s} | max(rA-t)={mp.nstr(max_excess_A,6):>12s} | max(rC-t)={mp.nstr(max_excess_C,6):>12s} | max(rOpt-t)={mp.nstr(max_excess_G,6):>12s}")

# Check exact sign of dR/daL for optimal th*(aL) AND check chi(th*(aL)) > 0 for all aL!
print("\nChecking exact dR/daL sign and chi > 0 at gamma = gamma_CVX*(q):")
for q_str in ["0.001", "0.1", "0.5", "0.9", "0.999"]:
    qv = mp.mpf(q_str)
    qt = qv / (1 - qv)
    al = solve_alpha_cvx(qv)
    gstar = 1 + mp.cos(2 * al) / (2 * qt)
    aL_star = mp.pi / 2 - al
    min_chi = mp.mpf("1e9")
    sign_ok = True
    for k in range(1, 200):
        aL = (mp.pi / 2) * k / 200
        def eq_th(th):
            x = (mp.sin(th)**2 - mp.sin(aL)**2) / (2 * qt) + gstar - 1
            y = ((aL + mp.sin(aL) * mp.cos(aL)) - (th + mp.sin(th) * mp.cos(th))) / (2 * qt)
            return (1 + x) * mp.sin(th) - y * mp.cos(th)
        th_opt = mp.findroot(eq_th, (mp.mpf(0), aL), solver="anderson")
        rOpt, xOpt, yOpt = cvx_E_arc(qv, gstar, aL, th_opt)
        chi = xOpt * mp.cos(th_opt) + yOpt * mp.sin(th_opt)
        if chi < min_chi:
            min_chi = chi
        # dR/daL proportional to (1+x)*tan(th)*cos(aL) - (x + R)*sin(aL)
        deriv_num = (1 + xOpt) * mp.tan(th_opt) * mp.cos(aL) - (xOpt + rOpt) * mp.sin(aL)
        if aL < aL_star - mp.mpf("1e-10") and deriv_num <= 0:
            sign_ok = False
        if aL > aL_star + mp.mpf("1e-10") and deriv_num >= 0:
            sign_ok = False
    print(f"  q={q_str:>5s} | min_chi={mp.nstr(min_chi,8):>12s} (>0!) | dR/daL unimodal sign ok: {sign_ok}")

# Check Candidate F (sin(th) = sin(aL)*tan(al)) or EVEN BETTER: check what simple formula th(aL) makes E_arc <= tan^2(al)*f0!
# WAIT A SECOND! Look at the max_excess_F output above first! And let's ALSO check the exact convex formula for E_arc(aL, th) - tan^2(al)*f0(aL) using a general test curve or quadratic!
print("\nTEST 1B: Testing if simple test point s(aL) works for ALL aL in [0, pi/2]:")
# Wait: what is th*(aL) at aL -> 0+ and aL = pi/2?
for q_str in ["0.01", "0.5", "0.99"]:
    qv = mp.mpf(q_str)
    qt = qv / (1 - qv)
    al = solve_alpha_cvx(qv)
    gstar = 1 + mp.cos(2 * al) / (2 * qt)
    print(f"  q={q_str}, alpha={mp.nstr(al,6)}, aL*={mp.nstr(mp.pi/2-al,6)}:")
    for aL_f in [0.05, 0.25, 0.5, 0.75, 0.99]:
        aL = aL_f * (mp.pi / 2)
        def eq_th(th):
            x = (mp.sin(th)**2 - mp.sin(aL)**2) / (2 * qt) + gstar - 1
            y = ((aL + mp.sin(aL) * mp.cos(aL)) - (th + mp.sin(th) * mp.cos(th))) / (2 * qt)
            return (1 + x) * mp.sin(th) - y * mp.cos(th)
        th_opt = mp.findroot(eq_th, (mp.mpf(0), aL), solver="anderson")
        print(f"    aL={mp.nstr(aL,5)} -> th*={mp.nstr(th_opt,6)}, th*/aL={mp.nstr(th_opt/aL,5)}, sin(th*)/sin(aL)={mp.nstr(mp.sin(th_opt)/mp.sin(aL),5)}")

# WAIT A SECOND!! CHECK A GENIUS IDEA FOR PART 1B:
# Can we prove R(aL) <= tan^2(al) by showing that for EVERY (aL, th) solving the FOC,
# IF dR/daL = 0 at some aL in (0, pi/2), THEN aL = pi/2 - al (UNIQUE CRITICAL POINT!!)?!
# CHECK THAT RIGHT NOW WITH SYMPY!!
print("\nTEST 1C: UNIQUENESS OF CRITICAL POINT OF R^CVX(gamma*, q, aL) ON (0, pi/2)!")
# Suppose at (aL, th) we have BOTH:
#   (1) FOC in th:  y = (1 + X) * tan(th)
#   (2) FOC in aL:  R = (1 + X) * tan(th) * cot(aL) - X
# WAIT A SECOND!! Plug (1) and (2) into E_arc = R * f0!!
th_s, aL_s, X_s, qt_s, al_s = sp.symbols("th aL X qt al", positive=True)
# Note: X = (sin^2(th) - sin^2(aL) + cos(2*al)) / (2*qt)
#       f0 = (1 + sin^2(aL)/qt) / 2
#       y = (1 + X)*tan(th)
#       E = sin^2(th)/(2*qt) + X^2/2 + y^2/2
#       R_foc = (1 + X)*tan(th)*cot(aL) - X
# Compute E - R_foc * f0 as a quadratic in X!
E_sym = sp.sin(th_s)**2 / (2 * qt_s) + sp.Rational(1, 2) * X_s**2 + sp.Rational(1, 2) * (1 + X_s)**2 * sp.tan(th_s)**2
f0_sym = sp.Rational(1, 2) + sp.sin(aL_s)**2 / (2 * qt_s)
R_foc = (1 + X_s) * sp.tan(th_s) * sp.cot(aL_s) - X_s
# Eliminate sin^2(th)/(2*qt) - sin^2(aL)/(2*qt) = X - cos(2*al)/(2*qt)?
# Wait: FIRST eliminate sin^2(aL)/qt? No, keep general gamma = 1 + g1 (where g1 = cos(2*al)/(2*qt))!
# Notice E - R_foc * f0 is a quadratic in X_s!! Wait: sin^2(aL) is inside f0 AND X_s!
# Even better: substitute sin^2(aL) = sin^2(th) + 2*qt*(g1 - X_s) where g1 = gamma - 1!
g1_s = sp.Symbol("g1", positive=True)
diff_ER = sp.simplify(sp.expand(2 * (E_sym - R_foc * f0_sym)))
print("  2*(E - R_foc*f0) =", diff_ER)
# Wait: substitute sin^2(aL)/(2*qt) = sin^2(th)/(2*qt) + g1 - X_s!
f0_sub = sp.Rational(1, 2) + sp.sin(th_s)**2 / (2 * qt_s) + g1_s - X_s
diff_ER2 = sp.factor(sp.simplify(2 * (E_sym - R_foc * f0_sub)))
print("  After eliminating sin^2(aL)/qt -> g1 - X:", diff_ER2)
# WAIT A SECOND!! CHECK AT X_s = 0!!
print("  At X_s = 0:", sp.simplify(diff_ER2.subs(X_s, 0)))

# Also check directly: at fixed gamma = gamma*, eliminate g1 = cos(2*al)/(2*qt) and check whether
# (1) + (2) has ONLY ONE solution (aL, th) = (pi/2 - al, al)!
# Let's check numerically across q first!
print("  Checking if dR/daL = 0 has a unique root via F(aL) or direct upper bound...")


print("\n" + "=" * 80)
print("TEST 2: NONCONVEX UNIVERSAL SPEED LIMIT — MONOTONICITY OF M(w1) AND u > 2*v*")
print("=" * 80)
w1_s, us_s = sp.symbols("w1 us", positive=True)
u_w = sp.sqrt(us_s**2 * (1 + w1_s**2) - 1)
# M(w1) = 3*w1 - u + 2*(atan(u) - atan(w1))
M_expr = 3 * w1_s - u_w + 2 * (sp.atan(u_w) - sp.atan(w1_s))
dM_dw1 = sp.simplify(sp.diff(M_expr, w1_s))
print("  dM/dw1 =", dM_dw1)
# Put over common denominator!
num_dM, den_dM = sp.fraction(sp.together(dM_dw1))
print("  dM/dw1 numerator =", sp.factor(num_dM))
print("  dM/dw1 denominator =", sp.factor(den_dM))

# Check numeric sign of dM/dw1 on w1 in [0, 100] at u*!
u_star = mp.findroot(lambda x: x / 2 - mp.mpf(3) / (2 * x) - 2 * mp.atan(x) + mp.pi / 2, mp.mpf("2.84"))
f_dM = sp.lambdify((w1_s, us_s), dM_dw1, "mpmath")
f_M = sp.lambdify((w1_s, us_s), M_expr, "mpmath")
vals_dM = [f_dM(mp.mpf(k) / 100, u_star) for k in range(0, 1001)]
print(f"  min dM/dw1 on [0, 10] = {mp.nstr(min(vals_dM), 10)} (at w1={vals_dM.index(min(vals_dM))/100})")
print(f"  dM/dw1(0) = {mp.nstr(f_dM(mp.mpf(0), u_star), 10)}, M(0) = {mp.nstr(f_M(mp.mpf(0), u_star), 10)}, M(1/u*) = {mp.nstr(f_M(1/u_star, u_star), 10)}")

# Check u(w1) - 2*v*(w1) = u - 2*(atan(u) + w1 - atan(w1)) on [0, inf)!
# Notice u - 2*v* = -M(w1) + w1!!
# WAIT A SECOND!! CHECK THAT!!
# M(w1) = 3*w1 - u + 2*(atan(u) - atan(w1))
# u - 2*v* = u - 2*w1 - 2*(atan(u) - atan(w1)) = w1 - M(w1)!!
G_reg1 = u_w - 2 * (sp.atan(u_w) + w1_s - sp.atan(w1_s))
dG_dw1 = sp.simplify(sp.diff(G_reg1, w1_s))
print("  G_reg1 = u - 2*v*, dG/dw1 =", dG_dw1)
f_G = sp.lambdify((w1_s, us_s), G_reg1, "mpmath")
f_dG = sp.lambdify((w1_s, us_s), dG_dw1, "mpmath")
vals_G = [f_G(mp.mpf(k) / 50, u_star) for k in range(0, 501)]
vals_dG = [f_dG(mp.mpf(k) / 50, u_star) for k in range(0, 501)]
print(f"  min G_reg1 = {mp.nstr(min(vals_G), 10)} (at w1={vals_G.index(min(vals_G))/50}), min dG/dw1 = {mp.nstr(min(vals_dG), 10)}")


print("\n" + "=" * 80)
print("TEST 3: NONCONVEX REGIME-SPLIT & L-DETACHMENT IDENTITY (AND BRANCH B MONOTONICITY)")
print("=" * 80)
# Verify exact partial derivatives of R_bar(s; L) and alpha_bar(s; L) w.r.t. L!
q_s, L_s, s_s = sp.symbols("q L s", positive=True)
qt_sy = q_s / (1 - q_s)
A_sy = 1 + sp.Rational(1, 2) * qt_sy * L_s**2
aq_sy = 2 * q_s / (1 + q_s)
c_sy = sp.sqrt(qt_sy * (qt_sy + sp.Rational(1, 2)) / A_sy)
F_fn = lambda tau: sp.asin(c_sy * tau) / sp.sqrt(aq_sy) - sp.atan(sp.sqrt(aq_sy) * c_sy * tau / sp.sqrt(1 - c_sy**2 * tau**2))
al_sy = F_fn(L_s) - F_fn(L_s - s_s)
dal_dL = sp.simplify(sp.diff(al_sy, L_s))
# Compare against claimed formula:
R_sy = 2 * sp.sqrt(1 + qt_sy * L_s * s_s - sp.Rational(1, 2) * qt_sy * s_s**2)
dR_ds_sy = 2 * qt_sy * (L_s - s_s) / R_sy
dal_dL_claimed = sp.sqrt(1 - qt_sy**2 * L_s**2) / (2 * A_sy) - (1 + sp.Rational(1, 2) * qt_sy * L_s * s_s) * sp.sqrt(1 - dR_ds_sy**2) / (A_sy * R_sy)
# Test numerically at several (q, L, s) with 40 digits!
f_dal_num = sp.lambdify((q_s, L_s, s_s), dal_dL, "mpmath")
f_dal_cl = sp.lambdify((q_s, L_s, s_s), dal_dL_claimed, "mpmath")
max_dal_err = mp.mpf(0)
for qv, lf, sf in [("0.2", "0.7", "0.3"), ("0.5", "0.9", "0.5"), ("0.8", "0.4", "0.2"), ("0.1", "0.99", "0.6")]:
    qm = mp.mpf(qv)
    qtm = qm / (1 - qm)
    Lm = mp.mpf(lf) / qtm
    sm = mp.mpf(sf) * Lm
    err = abs(f_dal_num(qm, Lm, sm) - f_dal_cl(qm, Lm, sm))
    max_dal_err = max(max_dal_err, err)
print(f"  Max error in d(alpha_bar)/dL formula = {mp.nstr(max_dal_err, 5)}")

# Check <T(s), d z_bar / dL> for GENERAL L in (0, 1/qt] (not just L = 1/qt!)
dR_dL_sy = 2 * qt_sy * s_s / R_sy
T_dot_dzdL = sp.simplify(dR_ds_sy * dR_dL_sy + R_sy * sp.sqrt(1 - dR_ds_sy**2) * dal_dL_claimed)
# Simplify using R_sy^2 = 4*(1 + qt*L*s - qt*s^2/2)!
print("  <T(s), dz/dL> for general L =", sp.simplify(T_dot_dzdL))
# Substitute into 1 + <T(s), dz/dL> and test at general (q, L, s)!
# Wait: simplify algebraically in terms of lam = qt*L, w = qt*(L-s), qt!
lam_s, w_s = sp.symbols("lam w", positive=True)
# s = (lam - w)/qt, L = lam/qt
# A = 1 + lam^2/(2*qt)
# R^2 = 4*A - 2*w^2/qt = (4*qt + 2*lam^2 - 2*w^2)/qt
# 1 - dR_ds^2 = (R^2 - 4*w^2)/R^2
A_lw = 1 + lam_s**2 / (2 * qt_sy)
R2_lw = (4 * qt_sy + 2 * lam_s**2 - 2 * w_s**2) / qt_sy
one_m_dR2 = (R2_lw - 4 * w_s**2) / R2_lw
# Term 1: dR_ds * dR_dL = (2*w/R) * (2*(lam-w)/R) = 4*w*(lam-w)/R^2
t1 = 4 * w_s * (lam_s - w_s) / R2_lw
# Term 2b: -R*sqrt(1-dR^2) * (1 + lam*(lam-w)/(2*qt))*sqrt(1-dR^2) / (A*R) = -(1 - dR^2)*(1 + lam*(lam-w)/(2*qt))/A
t2b = -one_m_dR2 * (1 + lam_s * (lam_s - w_s) / (2 * qt_sy)) / A_lw
# Term 2a: R*sqrt(1-dR^2) * sqrt(1-lam^2) / (2*A)
t1_plus_t2b = sp.factor(sp.simplify(1 + t1 + t2b))
print("  1 + dR_ds*dR_dL - (1-dR^2)*(1 + qt*L*s/2)/A =", t1_plus_t2b)

# Now check sign of d/dL R_ray^NCVX(L) in Branch B for GENERAL L in (0, 1/qt]!!
# Recall: E_ray = (q/2)*D^2, f0 = (1 + lam^2/qt)/2, f0' = lam.
# Sign of d/dL (E_ray / f0) is sign of: f0 * (1 + <T, dz/dL>) - (1/2)*D*lam!
# In Branch B, R_d <= w, so D = R_d + w/qt <= w*(1 + 1/qt) = w/q = w*(1 + qt)/qt!
# Check the WORST CASE D = w/q:
#   M_ray := 2*f0*(1 + <T, dz/dL>) - (w/q)*lam
# Plug in t1_plus_t2b AND the positive term t2a = R*sqrt(1-dR^2)*sqrt(1-lam^2)/(2*A)!!
M_ray_no_t2a = sp.factor(sp.simplify((1 + lam_s**2 / qt_sy) * t1_plus_t2b - w_s * ((1 + qt_sy) / qt_sy) * lam_s))
print("  2*f0*(1 + t1 + t2b) - (w/q)*lam =", M_ray_no_t2a)
# Also include t2a!
t2a_sq_part = sp.factor(sp.simplify(((1 + lam_s**2 / qt_sy) * sp.sqrt(R2_lw - 4 * w_s**2) * sp.sqrt(1 - lam_s**2) / (2 * A_lw))**2 - (-M_ray_no_t2a)**2))
print("  (2*f0*t2a)^2 - (-(2*f0*(1+t1+t2b) - (w/q)*lam))^2 =", t2a_sq_part)

# Check numerically whether d/dL R_ray^NCVX(L) > 0 ALWAYS in Branch B!
print("\n  Checking if 2*f0*(1 + <T, dz/dL>) - (w/q)*lam >= 0 for all q in (0,1), 0 < w < lam <= 1:")
min_Mray = mp.mpf("1e9")
for qv in ["0.01", "0.1", "0.5", "0.9", "0.99"]:
    qm = mp.mpf(qv)
    qtm = qm / (1 - qm)
    for li in range(1, 21):
        lm = mp.mpf(li) / 20
        Am = 1 + lm**2 / (2 * qtm)
        f0m = mp.mpf("0.5") + lm**2 / (2 * qtm)
        for wi in range(1, 20):
            wm = lm * wi / 20
            R2m = (4 * qtm + 2 * lm**2 - 2 * wm**2) / qtm
            omd2 = (R2m - 4 * wm**2) / R2m
            tdot = 4 * wm * (lm - wm) / R2m + mp.sqrt(R2m - 4 * wm**2) * mp.sqrt(1 - lm**2) / (2 * Am) - omd2 * (1 + lm * (lm - wm) / (2 * qtm)) / Am
            val = 2 * f0m * (1 + tdot) - (wm / qm) * lm
            if val < min_Mray:
                min_Mray = val
print(f"  MIN of 2*f0*(1 + <T, dz/dL>) - (w/q)*lam across grid = {mp.nstr(min_Mray, 10)}")
