#!/usr/bin/env python3
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sympy as sp
import mpmath as mp

mp.mp.dps = 60

print("=== DIAG 1: Eq (1.4) ===")
d = sp.Symbol('d', positive=True)
qt_d = d * (1 + sp.tan(d)) / (1 - sp.tan(d))
expr14 = (2 * qt_d * (1 - sp.sin(2*d)) - 2 * d * sp.cos(2*d)).rewrite(sp.cos)
print("rewrite(cos) simplified:", sp.simplify(sp.expand_trig(expr14)))

print("\n=== DIAG 2: Eq (1.10) D'(u)/2 ===")
t, u, qt = sp.symbols('t u qt', positive=True)
th = sp.asin(t * sp.sin(u))
cos_th = sp.sqrt(1 - t**2 * sp.sin(u)**2)
sin_th = t * sp.sin(u)
cos2a = (1 - t**2) / (1 + t**2)
X_u1 = (sin_th**2 - sp.sin(u)**2 + cos2a) / (2 * qt)
Y_u = ((u + sp.sin(u)*sp.cos(u)) - (th + sin_th*cos_th)) / (2 * qt)
dX = sp.diff(X_u1, u)
dY = sp.cos(u) / qt * (sp.cos(u) - t * cos_th)
W_u = (2*qt*Y_u - (1 - t**2)/(1 + t**2) * (sp.sin(u)*sp.cos(u) + sin_th*cos_th)) / (2*qt)
lhs = X_u1 * dX + Y_u * dY
rhs = sp.cos(u) * (sp.cos(u) - t * cos_th) / qt * W_u
diff = sp.simplify(lhs - rhs)
print("diff symbolic:", diff)
# Numerical test at random (t, u, qt)
for tv, uv, qv in [(0.3, 0.5, 1.0), (0.7, 1.1, 0.2), (0.9, 1.4, 5.0)]:
    lv = complex(lhs.subs({t: tv, u: uv, qt: qv}).evalf())
    rv = complex(rhs.subs({t: tv, u: uv, qt: qv}).evalf())
    print(f"  t={tv}, u={uv}, qt={qv}: lhs={lv.real:.12f}, rhs={rv.real:.12f}, diff={lv.real-rv.real:.3e}")

# Wait! Let's check X_u1 * dX / (cos(u)*(cos(u) - t*cos_th)/qt)!
X_fac = (sp.cos(u) - t*cos_th)*(sp.cos(u) + t*cos_th) / (2*qt*(1 + t**2))
print("X_u1 - X_fac:", sp.simplify(X_u1 - X_fac))
rem = sp.simplify(X_fac * dX / (sp.cos(u)*(sp.cos(u) - t*cos_th)/qt))
print("X*X' / factor =", rem)
print("W_u - Y_u     =", sp.simplify(W_u - Y_u))
print("DIFF of those =", sp.simplify(rem - (W_u - Y_u)))

print("\n=== DIAG 3: Eq (3.16) FD rel err breakdown ===")
# Import functions from attack_L8_clos_r2.py
import sys
sys.path.insert(0, "scripts")
from attack_L8_clos_r2 import R_cvx_exact, R_ncvx_exact, solve_gamma_split_cvx, solve_gamma_split_ncvx

qs = [mp.mpf(s) for s in ['1e-6', '1e-4', '0.01', '0.05', '0.1', '0.25', '0.5', '0.999999']]
for q in qs:
    qt = q / (1 - q)
    Lmax = 1 / qt
    g_sp_cvx, _ = solve_gamma_split_cvx(q)
    g_sp_ncvx, _ = solve_gamma_split_ncvx(q)
    for cls_name, R_fn, g_sp in [('CVX', R_cvx_exact, g_sp_cvx), ('NCVX', R_ncvx_exact, g_sp_ncvx)]:
        for tag, gam in [('below', 1 + mp.mpf('0.5')*(g_sp - 1)),
                         ('near_below', g_sp - mp.mpf('0.01')*(g_sp - 1)),
                         ('near_above', g_sp + mp.mpf('0.01')*(2 - q - g_sp)),
                         ('above', g_sp + mp.mpf('0.5')*(2 - q - g_sp))]:
            R_max, br, info = R_fn(gam, q, Lmax)
            if br == 'B':
                exact_d = 2 * q**3 * info['D'] * (info['wd'] - info['Rd'])
            else:
                exact_d = -2 * q * info['chi'] * (qt / info['kappa'] + q * info['chi'])
            # Compare h = 1e-12 vs h = 1e-24!
            errs = []
            for exp_s in ['1e-12', '1e-24']:
                h_fd = Lmax * mp.mpf(exp_s)
                R_prev, _, _ = R_fn(gam, q, Lmax - h_fd)
                fd_d = (R_max - R_prev) / h_fd
                rel = abs(fd_d - exact_d) / max(mp.mpf('1e-50'), abs(exact_d))
                errs.append((exp_s, float(fd_d), float(exact_d), float(rel)))
            if errs[0][3] > 1e-5 or errs[1][3] > 1e-8:
                print(f"  {cls_name} q={float(q):.1e} {tag} ({br}): "
                      f"h=1e-12 rel={errs[0][3]:.3e} (fd={errs[0][1]:.6e}, ex={errs[0][2]:.6e}) | "
                      f"h=1e-24 rel={errs[1][3]:.3e} (fd={errs[1][1]:.6e})")
