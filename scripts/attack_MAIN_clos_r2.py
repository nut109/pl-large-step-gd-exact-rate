import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys
import math
import time
import json
import sympy as sp
import mpmath as mp

mp.mp.dps = 65

failures = []

def check(cond, msg, detail=""):
    if not cond:
        failures.append(f"FAIL: {msg} | {detail}")
        print(f"[FAIL] {msg} | {detail}", flush=True)
    else:
        print(f"[PASS] {msg}" + (f" ({detail})" if detail else ""), flush=True)

# ==============================================================================
# SUITE 1: EXACT SYMBOLIC SYMPY VERIFICATION OF ALL IDENTITIES
# ==============================================================================
print("=== SUITE 1: SYMBOLIC SYMPY VERIFICATION ===", flush=True)

q, g, L, s, u, eps, ud, Rd = sp.symbols('q gamma L s u eps u_d R_d', positive=True, real=True)
qt = q / (1 - q)
alpha_q = 2*q / (1 + q)
omega_q = sp.sqrt((1 + q) / (2*q))

# 1.1 Basic parameter identities
check(sp.simplify(alpha_q - 2*qt/(2*qt + 1)) == 0, "alpha_q = 2*qt/(2*qt+1)")

# 1.2 Asymptotics of critical boundaries as q -> 0+ and q = 1 - eps -> 1-
g_cusp = 2 / (1 + q)
g_cvx = (2*q - 1 + sp.sqrt(1 + 4*q - 4*q**2)) / (2*q)
g_ncvx = (1 + sp.sqrt((9 - 7*q)/(1 + q))) / 2

s_cusp_0 = sp.series(g_cusp, q, 0, 3).removeO()
s_cvx_0 = sp.series(g_cvx, q, 0, 3).removeO()
s_ncvx_0 = sp.series(g_ncvx, q, 0, 3).removeO()
check(sp.simplify(s_cusp_0 - (2 - 2*q + 2*q**2)) == 0, "g_cusp series q->0+", str(s_cusp_0))
check(sp.simplify(s_cvx_0 - (2 - 2*q + 4*q**2)) == 0, "g_cvx series q->0+", str(s_cvx_0))
check(sp.simplify(s_ncvx_0 - (2 - sp.Rational(4, 3)*q + sp.Rational(20, 27)*q**2)) == 0, "g_ncvx series q->0+", str(s_ncvx_0))

s_cusp_1 = sp.series(g_cusp.subs(q, 1 - eps), eps, 0, 3).removeO()
s_cvx_1 = sp.series(g_cvx.subs(q, 1 - eps), eps, 0, 3).removeO()
s_ncvx_1 = sp.series(g_ncvx.subs(q, 1 - eps), eps, 0, 3).removeO()
check(sp.simplify(s_cusp_1 - (1 + eps/2 + eps**2/4)) == 0, "g_cusp series q->1-", str(s_cusp_1))
check(sp.simplify(s_cvx_1 - (1 + eps - eps**2)) == 0, "g_cvx series q->1-", str(s_cvx_1))
check(sp.simplify(s_ncvx_1 - (1 + eps - eps**2/2)) == 0, "g_ncvx series q->1-", str(s_ncvx_1))

# 1.3 Phase I g0 and Section 2.3 h1_tilde
g0_a = (qt*L**2 + (1 - g)**2) / (1 + qt*L**2)
g0_b = q*(L + 1 - g)**2 / (1 + qt*L**2)
check(sp.simplify((g0_a - g0_b).subs(L, (1 - g)/qt)) == 0, "g0 continuous at join")
check(sp.simplify(sp.diff(g0_a, L) - 2*qt*L*(1 - (1 - g)**2)/(1 + qt*L**2)**2) == 0, "g0_a derivative")
check(sp.simplify(sp.diff(g0_b, L) - 2*q*(L + 1 - g)*(1 - qt*(1 - g)*L)/(1 + qt*L**2)**2) == 0, "g0_b derivative")
check(sp.simplify(g0_b.subs(L, 1/qt) - (1 - g*q)**2) == 0, "g0(1/qt) = (1-gamma*q)^2")

h1_a = (qt*L**2 + (g - 1)**2) / (1 + qt*L**2)
h1_b = q*(L + g - 1)**2 / (1 + qt*L**2)
check(sp.simplify((h1_a - h1_b).subs(L, (g - 1)/qt)) == 0, "h1_tilde continuous at join")
check(sp.simplify(sp.diff(h1_a, L) - 2*qt*L*(1 - (g - 1)**2)/(1 + qt*L**2)**2) == 0, "h1_a derivative")
check(sp.simplify(sp.diff(h1_b, L) - 2*q*(L + g - 1)*(1 - qt*(g - 1)*L)/(1 + qt*L**2)**2) == 0, "h1_b derivative")
check(sp.simplify(h1_b.subs(L, 1/qt) - (1 - (2 - g)*q)**2) == 0, "h1_tilde(1/qt) = (1-(2-gamma)*q)^2")

# 1.4 Proposition 4.1: Exact symbolic differentiation of R_bar, alpha_bar, z_bar wrt L
qt_s = sp.Symbol('qt_s', positive=True)
A_s = 1 + qt_s*L**2/2
c_s = sp.sqrt(qt_s*(qt_s + sp.Rational(1, 2)) / A_s)
al_s = 2*qt_s / (2*qt_s + 1)
tau = L - s
Rbar = 2*sp.sqrt(A_s - qt_s*tau**2/2)
Rbar_s = sp.simplify(sp.diff(Rbar, s))
Rbar_L = sp.simplify(sp.diff(Rbar, L))
check(sp.simplify(Rbar_s - 2*qt_s*tau/Rbar) == 0, "Rbar_s = 2*qt*(L-s)/Rbar")
check(sp.simplify(Rbar_L - 2*qt_s*s/Rbar) == 0, "Prop 4.1 Rbar_L = 2*qt*s/Rbar")

# G(u) = asin(u)/sqrt(al_s) - atan(sqrt(al_s)*u/sqrt(1-u^2))
G_u = sp.asin(u)/sp.sqrt(al_s) - sp.atan(sp.sqrt(al_s)*u/sp.sqrt(1 - u**2))
Gp_u = sp.simplify(sp.diff(G_u, u))
Gp_expected = (1 - al_s)/sp.sqrt(al_s) * sp.sqrt(1 - u**2) / (1 - (1 - al_s)*u**2)
# verify numerically/symbolically for u in (0,1)
Gp_diff = sp.simplify(Gp_u - Gp_expected)
# evaluate at random points to avoid branch ambiguity with sqrt
test_subs = [(qt_s, sp.Rational(3, 5)), (u, sp.Rational(2, 7))]
check(sp.simplify(Gp_diff.subs(test_subs)) == 0, "G'(u) exact formula", str(Gp_diff.subs(test_subs)))

# alpha_bar(s; L) = G(c*L) - G(c*(L-s))
# Check algebraic forms of (4.1), (4.2), (4.3)
# Substitute concrete rational values for qt_s, L, s in the domain to verify zero symbolic residual AND symbolic algebra
# Algebraic verification using explicit symbols W_L = sqrt(1 - (qt_s*L)^2), W_s = sqrt(1 - Rbar_s^2)
W_L, W_s = sp.symbols('W_L W_s', positive=True)
# Note W_s^2 = 1 - 4*qt_s^2*tau^2 / Rbar^2, and Rbar^2 = 4*A_s - 2*qt_s*tau^2
alpha_L_formula = W_L / (2*A_s) - (1 + qt_s*L*s/2)*W_s / (A_s*Rbar)
# Tangential projection: Rbar_L*Rbar_s + Rbar*alpha_L*W_s
proj_T = sp.expand(Rbar_L*Rbar_s + Rbar*alpha_L_formula*W_s)
proj_T_sub = sp.simplify(proj_T.subs(W_s**2, 1 - Rbar_s**2))
proj_T_target = Rbar*W_s*W_L/(2*A_s) + c_s**2*L*tau - 1
check(sp.simplify(proj_T_sub - proj_T_target) == 0, "Prop 4.1 eq (4.2) algebraic identity")

# Normal projection: -Rbar_L*W_s + Rbar*alpha_L*Rbar_s
proj_N = sp.expand(-Rbar_L*W_s + Rbar*alpha_L_formula*Rbar_s)
proj_N_target = qt_s*tau*W_L/A_s - qt_s*L*Rbar*W_s/(2*A_s)
check(sp.simplify(proj_N - proj_N_target) == 0, "Prop 4.1 eq (4.3) algebraic identity")

# Verify exact identity (4.9) in Theorem 4.3(1)
lhs_49 = (1 + qt_s*L**2)*c_s**2*L*(L - ud) - qt_s*L*(1 + qt_s)*(L - ud)
rhs_49 = -qt_s*L*(L - ud)*(1 - (qt_s*L)**2) / (2*A_s)
check(sp.simplify(lhs_49 - rhs_49) == 0, "Thm 4.3 eq (4.9) exact algebraic cancellation")

# Verify Step 4 L->0+ coefficient identity: 2*qt*[(1 - (g-1)^2)*L - g*s_ncvx] = 2*beta*L
P_ncvx = (1 + q)*g**2 - (1 + q)*g - 2*(1 - q)
beta = -g*q*P_ncvx / ((1 - q)*((1 + q)*g + 1 - q))
s_ncvx = 2*g*q*L / ((1 + q)*g + 1 - q)
step4_lhs = 2*qt*((1 - (g - 1)**2)*L - g*s_ncvx)
check(sp.simplify(step4_lhs - 2*beta*L) == 0, "Thm 4.2 Step 4 exact L->0+ derivative = 2*beta*L")

# Verify Theorem 4.2 eq (4.7) right-endpoint exact cancellation in Branch B and strict Branch A
D_end = Rd + 1/qt - ud
dR_end_B_from_46 = 2*q*D_end / (1 + qt*(1/qt)**2)**2 * ((1 + qt*(1/qt)**2)*(1 - qt*ud) - qt*(1/qt)*D_end)
dR_end_B_claim = 2*q**3 * D_end * (1 - qt*ud - Rd)
check(sp.simplify(dR_end_B_from_46 - dR_end_B_claim) == 0, "Thm 4.2 eq (4.7) Branch B at L=1/qt")

chi_s, s_star = sp.symbols('chi_s s_star', positive=True)
h_end_A = qt/2*(1/qt - s_star)**2 + sp.Rational(1, 2)*(qt**2*(1/qt - s_star)**2 + chi_s**2)
sin_dp = sp.sqrt(qt*s_star*(2 - qt*s_star))
cos_dp = 1 - qt*s_star
dR_end_A_from_45 = 2 / (1 + qt*(1/qt)**2)**2 * (
    (1 + qt*(1/qt)**2)*(qt*(1/qt - s_star)*cos_dp - sp.sqrt(alpha_q)*chi_s*sin_dp)
    - 2*qt*(1/qt)*h_end_A
)
dR_end_A_claim = -2*q**2 * chi_s * (sp.sqrt(alpha_q)/q * sin_dp + chi_s)
check(sp.simplify(dR_end_A_from_45 - dR_end_A_claim) == 0, "Thm 4.2 eq (4.7) strict Branch A at L=1/qt")

# Verify Proposition 4.4 rational formulas (4.13) and (4.14)
# q = 1/7, omega = 2
q7 = sp.Rational(1, 7)
cos_p7 = 2 / (g + 1)
cos_2p7 = 2*cos_p7**2 - 1
R7_from_412 = ((1 + q7)*cos_p7 - q7*(g + 1)*cos_2p7)**2
R7_claim = ((g**2 + 2*g + 9) / (7*(g + 1)))**2
check(sp.simplify(R7_from_412 - R7_claim) == 0, "Prop 4.4 eq (4.13) q=1/7 exact rational formula")

# q = 1/17, omega = 3
q17 = sp.Rational(1, 17)
cos_p17 = sp.sqrt((g + 7)/(g + 1)) / 2
cos_3p17 = cos_p17 * (4*cos_p17**2 - 3)
R17_from_412 = ((1 + q17)*cos_p17 - q17*(g + 1)*cos_3p17)**2
R17_claim = (g + 7)**3 / (289*(g + 1))
check(sp.simplify(R17_from_412 - R17_claim) == 0, "Prop 4.4 eq (4.14) q=1/17 exact rational formula")

# Also check Theorem 4.3(3) positivity of 4th entry in eps_glob(q)
L1_sym = (1 - q)/(2*q)
expr_1pqtL1sq = sp.simplify(1 + qt*L1_sym**2)
check(sp.simplify(expr_1pqtL1sq - (1 + 3*q)/(4*q)) == 0, "Thm 4.3(3) 1 + qt*L1^2 = (1+3q)/(4q)")


# ==============================================================================
# HELPER: 65-DIGIT MPMATH EXACT EVALUATOR FOR OBSTACLE CURVE & E_exact, R
# ==============================================================================
def eval_curve(q_val, L_val, s_val):
    q_m = mp.mpf(q_val)
    L_m = mp.mpf(L_val)
    s_m = mp.mpf(s_val)
    qt_m = q_m / (1 - q_m)
    al_m = 2*q_m / (1 + q_m)
    sqal = mp.sqrt(al_m)
    A_m = 1 + qt_m * L_m**2 / 2
    c_m = mp.sqrt(qt_m * (qt_m + mp.mpf('0.5')) / A_m)
    tau = L_m - s_m

    Rbar = 2 * mp.sqrt(1 + qt_m * s_m * (2*L_m - s_m) / 2)
    Rbar_s = 2 * qt_m * tau / Rbar

    def F_L(t_arg):
        u_arg = c_m * t_arg
        if u_arg > 1:
            u_arg = mp.mpf(1)
        sq = mp.sqrt(max(mp.mpf(0), 1 - u_arg**2))
        return mp.asin(u_arg) / sqal - mp.atan2(sqal * u_arg, sq)

    alpha = F_L(L_m) - F_L(tau)
    zx = 2 - Rbar * mp.cos(alpha)
    zy = Rbar * mp.sin(alpha)

    uL = min(mp.mpf(1), c_m * L_m)
    ut = min(mp.mpf(1), c_m * tau)
    dphi = mp.asin(uL) - mp.asin(ut)
    Theta = dphi / sqal - mp.asin(min(mp.mpf(1), qt_m * L_m))
    Tx = mp.sin(Theta)
    Ty = mp.cos(Theta)
    Nx = Ty
    Ny = -Tx
    return {
        'Rbar': Rbar, 'Rbar_s': Rbar_s, 'alpha': alpha,
        'zx': zx, 'zy': zy, 'Tx': Tx, 'Ty': Ty, 'Nx': Nx, 'Ny': Ny,
        'dphi': dphi, 'Theta': Theta, 'A': A_m, 'c': c_m, 'qt': qt_m, 'al': al_m
    }

def s_cut_mp(q_val, L_val):
    q_m = mp.mpf(q_val)
    L_m = mp.mpf(L_val)
    qt_m = q_m / (1 - q_m)
    al_m = 2*q_m / (1 + q_m)
    sqal = mp.sqrt(al_m)
    A_m = 1 + qt_m * L_m**2 / 2
    c_m = mp.sqrt(qt_m * (qt_m + mp.mpf('0.5')) / A_m)
    delta = sqal * mp.asin(min(mp.mpf(1), qt_m * L_m))
    cL = min(mp.mpf(1), c_m * L_m)
    return 2 * L_m * mp.sin(delta / 2)**2 + mp.sqrt(max(mp.mpf(0), 1 - cL**2)) / c_m * mp.sin(delta)

def solve_E_exact(q_val, g_val, L_val):
    q_m = mp.mpf(q_val)
    g_m = mp.mpf(g_val)
    L_m = mp.mpf(L_val)
    qt_m = q_m / (1 - q_m)
    if L_m == 0:
        E0 = (g_m - 1)**2 / 2
        return {'branch': 'L0', 'E': E0, 'R': (g_m - 1)**2, 'u0': mp.mpf(0), 's_star': mp.mpf(0), 'chi': g_m - 1, 'dE_dL': mp.mpf(0), 'dR_dL': mp.mpf(0)}
    x1 = 1 - g_m
    sc = s_cut_mp(q_m, L_m)

    def chi_fn(sv):
        d = eval_curve(q_m, L_m, sv)
        return (d['zx'] - x1)*d['Nx'] + d['zy']*d['Ny']

    def p_fn(sv):
        d = eval_curve(q_m, L_m, sv)
        return (d['zx'] - x1)*d['Tx'] + d['zy']*d['Ty']

    def hs_fn(sv):
        return -qt_m*(L_m - sv) + p_fn(sv)

    def h_fn(sv):
        d = eval_curve(q_m, L_m, sv)
        return qt_m*(L_m - sv)**2 / 2 + ((d['zx'] - x1)**2 + d['zy']**2) / 2

    chi_sc = chi_fn(sc)
    ud_val = None
    if chi_sc <= 0:
        # Find positive point near 0 (remember chi(0)=0 at L=1/qt, chi > 0 on (0, eps))
        lo = sc / 100
        while chi_fn(lo) <= 0:
            lo /= 10
        hi = sc
        # Bisection to 55 digits
        for _ in range(210):
            mid = (lo + hi) / 2
            if chi_fn(mid) > 0:
                lo = mid
            else:
                hi = mid
        ud_val = (lo + hi) / 2

    if ud_val is not None and ud_val < sc:
        Rd_val = p_fn(ud_val)
        if Rd_val <= qt_m * (L_m - ud_val):
            branch = 'B'
            u0 = ud_val
            s_star = (qt_m*L_m + ud_val - Rd_val) / (1 + qt_m)
            E_val = q_m / 2 * (Rd_val + L_m - ud_val)**2
        else:
            branch = 'A'
    else:
        branch = 'A'

    if branch == 'A':
        hi = ud_val if (ud_val is not None) else sc
        lo = mp.mpf(0)
        for _ in range(210):
            mid = (lo + hi) / 2
            if hs_fn(mid) < 0:
                lo = mid
            else:
                hi = mid
        s_star = (lo + hi) / 2
        u0 = s_star
        E_val = h_fn(s_star)
        Rd_val = p_fn(ud_val) if (ud_val is not None) else None

    d_u0 = eval_curve(q_m, L_m, u0)
    chi_u0 = (d_u0['zx'] - x1)*d_u0['Nx'] + d_u0['zy']*d_u0['Ny']
    dphi_u0 = d_u0['dphi']
    al_m = 2*q_m / (1 + q_m)
    dE_dL = qt_m*(L_m - s_star)*mp.cos(dphi_u0) - mp.sqrt(al_m)*chi_u0*mp.sin(dphi_u0)
    denom = (1 + qt_m*L_m**2) / 2
    R_val = E_val / denom
    dR_dL = 2 * ((1 + qt_m*L_m**2)*dE_dL - 2*qt_m*L_m*E_val) / (1 + qt_m*L_m**2)**2
    return {
        'branch': branch, 'E': E_val, 'R': R_val, 'u0': u0, 's_star': s_star,
        'ud': ud_val, 'Rd': Rd_val, 'sc': sc, 'chi': chi_u0, 'dE_dL': dE_dL, 'dR_dL': dR_dL
    }

# ==============================================================================
# SUITE 2: 65-DIGIT MPMATH ADVERSARIAL VERIFICATION OF PROP 4.1 & THM 4.2
# ==============================================================================
print("\n=== SUITE 2: 65-DIGIT MPMATH DERIVATIVE & BOUNDARY AUDIT ===", flush=True)

# 2.1 Proposition 4.1 numerical check across extreme corners
max_prop41_err = mp.mpf(0)
q_grid = [mp.mpf('1e-4'), mp.mpf('1e-2'), mp.mpf(1)/17, mp.mpf(1)/7, mp.mpf('0.5'), mp.mpf('0.99'), mp.mpf('0.999')]
for q_v in q_grid:
    qt_v = q_v / (1 - q_v)
    Lmax = 1 / qt_v
    for L_frac in [mp.mpf('0.01'), mp.mpf('0.5'), mp.mpf('0.999')]:
        L_v = L_frac * Lmax
        for s_frac in [mp.mpf('0.05'), mp.mpf('0.5'), mp.mpf('0.95')]:
            s_v = s_frac * L_v
            h_step = L_v * mp.mpf('1e-22')
            d0 = eval_curve(q_v, L_v, s_v)
            dp = eval_curve(q_v, L_v + h_step, s_v)
            dm = eval_curve(q_v, L_v - h_step, s_v)
            Rbar_L_num = (dp['Rbar'] - dm['Rbar']) / (2*h_step)
            al_L_num = (dp['alpha'] - dm['alpha']) / (2*h_step)
            zx_L_num = (dp['zx'] - dm['zx']) / (2*h_step)
            zy_L_num = (dp['zy'] - dm['zy']) / (2*h_step)
            projT_num = zx_L_num*d0['Tx'] + zy_L_num*d0['Ty']
            projN_num = zx_L_num*d0['Nx'] + zy_L_num*d0['Ny']

            Rbar_L_th = 2*qt_v*s_v / d0['Rbar']
            al_L_th = mp.sqrt(1 - (qt_v*L_v)**2)/(2*d0['A']) - (1 + qt_v*L_v*s_v/2)*mp.sqrt(1 - d0['Rbar_s']**2)/(d0['A']*d0['Rbar'])
            projT_th = mp.cos(d0['dphi']) - 1
            projN_th = -mp.sqrt(d0['al']) * mp.sin(d0['dphi'])

            err = max(abs(Rbar_L_num - Rbar_L_th), abs(al_L_num - al_L_th), abs(projT_num - projT_th), abs(projN_num - projN_th))
            if err > max_prop41_err:
                max_prop41_err = err

check(max_prop41_err < mp.mpf('1e-18'), "Prop 4.1 (4.1)-(4.3) 65-dps central-diff verification (incl q=1e-4, 0.999)", f"max_err={mp.nstr(max_prop41_err, 5)}")

# 2.2 Theorem 4.2 unified derivative across Branch A, Branch B, EXACT interfaces, and L=1/qt^-
max_dE_err = mp.mpf(0)
max_dR_err = mp.mpf(0)
max_end_err = mp.mpf(0)
branch_counts = {'A': 0, 'B': 0}
branchB_min_dR = mp.mpf('1e100')

test_q_g_pairs = []
for q_v in [mp.mpf('1e-3'), mp.mpf('0.05'), mp.mpf(1)/17, mp.mpf(1)/7, mp.mpf('0.25'), mp.mpf('0.5'), mp.mpf('0.9'), mp.mpf('0.99')]:
    g_ncvx_v = (1 + mp.sqrt((9 - 7*q_v)/(1 + q_v))) / 2
    g_cusp_v = 2 / (1 + q_v)
    for g_v in [
        1 + mp.mpf('1e-3')*(1 - q_v),
        1 + mp.mpf('0.2')*(g_cusp_v - 1),
        g_cusp_v,
        (g_cusp_v + g_ncvx_v)/2,
        g_ncvx_v - mp.mpf('0.01')*(g_ncvx_v - 1),
        (g_ncvx_v + (2 - q_v))/2,
    ]:
        test_q_g_pairs.append((q_v, g_v))

for (q_v, g_v) in test_q_g_pairs:
    qt_v = q_v / (1 - q_v)
    Lmax = 1 / qt_v
    for L_frac in [mp.mpf('0.05'), mp.mpf('0.3'), mp.mpf('0.6'), mp.mpf('0.85'), mp.mpf('0.98')]:
        L_v = L_frac * Lmax
        res = solve_E_exact(q_v, g_v, L_v)
        branch_counts[res['branch']] += 1
        h_step = L_v * mp.mpf('1e-20')
        rp = solve_E_exact(q_v, g_v, L_v + h_step)
        rm = solve_E_exact(q_v, g_v, L_v - h_step)
        dE_num = (rp['E'] - rm['E']) / (2*h_step)
        dR_num = (rp['R'] - rm['R']) / (2*h_step)
        errE = abs(dE_num - res['dE_dL'])
        errR = abs(dR_num - res['dR_dL'])
        if errE > max_dE_err:
            max_dE_err = errE
        if errR > max_dR_err:
            max_dR_err = errR
        if res['branch'] == 'B':
            if res['dR_dL'] < branchB_min_dR:
                branchB_min_dR = res['dR_dL']

    # Check right endpoint L = 1/qt^- using one-sided difference
    res_end = solve_E_exact(q_v, g_v, Lmax)
    h_end = Lmax * mp.mpf('1e-16')
    res_m1 = solve_E_exact(q_v, g_v, Lmax - h_end)
    res_m2 = solve_E_exact(q_v, g_v, Lmax - 2*h_end)
    # 2nd order backward difference: (3 f(0) - 4 f(-h) + f(-2h)) / (2h)
    # Note: near L = 1/qt, sqrt(1-(qt*L)^2) ~ sqrt(h) so first-order error is O(sqrt(h))!
    # So use (f(Lmax) - f(Lmax - h_end)) / h_end with h_end = 1e-22 * Lmax -> O(1e-11)
    h_tiny = Lmax * mp.mpf('1e-24')
    res_tiny = solve_E_exact(q_v, g_v, Lmax - h_tiny)
    dR_left_num = (res_end['R'] - res_tiny['R']) / h_tiny
    # Check eq (4.7) explicit formula
    if res_end['branch'] == 'B':
        dR_47 = 2*q_v**3 * (res_end['Rd'] + Lmax - res_end['ud']) * (1 - qt_v*res_end['ud'] - res_end['Rd'])
        check(dR_47 >= -mp.mpf('1e-50'), f"Eq (4.7) Branch B >= 0 at q={mp.nstr(q_v,3)}, g={mp.nstr(g_v,4)}", f"dR={mp.nstr(dR_47,4)}") if dR_47 < 0 else None
    else:
        al_v = 2*q_v/(1 + q_v)
        ss = res_end['s_star']
        dR_47 = -2*q_v**2 * res_end['chi'] * (mp.sqrt(al_v)/q_v * mp.sqrt(qt_v*ss*(2 - qt_v*ss)) + res_end['chi'])
        if dR_47 >= 0:
            check(False, f"Eq (4.7) strict Branch A < 0 violated at q={q_v}, g={g_v}", f"dR={dR_47}")
    err_end_formula = abs(res_end['dR_dL'] - dR_47)
    err_end_num = abs(dR_left_num - dR_47)
    if err_end_formula > mp.mpf('1e-45'):
        check(False, "Eq (4.7) mismatch with unified (4.4)", f"q={q_v}, g={g_v}, err={err_end_formula}")
    if err_end_num > max_end_err:
        max_end_err = err_end_num

check(max_dE_err < mp.mpf('1e-16'), "Thm 4.2 unified dE/dL across Branch A & B", f"counts={branch_counts}, max_err={mp.nstr(max_dE_err, 5)}")
check(max_dR_err < mp.mpf('1e-16'), "Thm 4.2 unified dR/dL across Branch A & B", f"max_err={mp.nstr(max_dR_err, 5)}")
check(branchB_min_dR > 0, "Thm 4.3(1) interior Branch B dR/dL > 0 strictly everywhere tested", f"min_dR={mp.nstr(branchB_min_dR, 5)}")
check(max_end_err < mp.mpf('1e-9'), "Thm 4.2 eq (4.7) left-hand derivative at L=1/qt^- (O(sqrt(h)) singular scaling)", f"max_err={mp.nstr(max_end_err, 5)}")

# 2.3 EXACT Branch-A/B Interface C^1 test (left and right derivatives + strict dR/dL > 0)
print("\n=== SUITE 2.3: EXACT BRANCH-A/B INTERFACE C^1 & POSITIVITY AUDIT ===", flush=True)
iface_cases = [
    (mp.mpf('0.5'), mp.mpf('1.2')),
    (mp.mpf('0.5'), mp.mpf('1.25')),
    (mp.mpf('0.25'), mp.mpf('1.35')),
    (mp.mpf(1)/7, mp.mpf('1.4')),
    (mp.mpf(1)/17, mp.mpf('1.45')),
    (mp.mpf('0.9'), mp.mpf('1.02')),
]
for (q_v, g_v) in iface_cases:
    qt_v = q_v / (1 - q_v)
    Lmax = 1 / qt_v
    # Find interface L0 in (0, Lmax) where branch switches from A to B
    r_end = solve_E_exact(q_v, g_v, Lmax)
    if r_end['branch'] != 'B':
        print(f"  [INFO] (q={mp.nstr(q_v,3)}, g={mp.nstr(g_v,4)}) has branch {r_end['branch']} at Lmax, skipping interface search")
        continue
    lo = mp.mpf('1e-4') * Lmax
    hi = Lmax
    # Verify lo is A and hi is B
    assert solve_E_exact(q_v, g_v, lo)['branch'] == 'A'
    for _ in range(180):
        mid = (lo + hi) / 2
        if solve_E_exact(q_v, g_v, mid)['branch'] == 'A':
            lo = mid
        else:
            hi = mid
    L0 = (lo + hi) / 2
    r0 = solve_E_exact(q_v, g_v, L0)
    h_if = L0 * mp.mpf('1e-18')
    rL = solve_E_exact(q_v, g_v, L0 - h_if)
    rR = solve_E_exact(q_v, g_v, L0 + h_if)
    dR_left = (r0['R'] - rL['R']) / h_if
    dR_right = (rR['R'] - r0['R']) / h_if
    err_if = max(abs(dR_left - r0['dR_dL']), abs(dR_right - r0['dR_dL']))
    check(err_if < mp.mpf('1e-13') and r0['dR_dL'] > 0,
          f"Interface C^1 & dR/dL>0 at q={mp.nstr(q_v,3)}, g={mp.nstr(g_v,4)}",
          f"L0/Lmax={mp.nstr(L0/Lmax,5)}, dR={mp.nstr(r0['dR_dL'],6)}, err_LR={mp.nstr(err_if,4)}")

# 2.4 Left endpoint L -> 0+ asymptotic: dR/dL = 2*beta*L + O(L^3)
max_L0_ratio = mp.mpf(0)
for (q_v, g_v) in [(mp.mpf('1e-3'), mp.mpf('1.5')), (mp.mpf('0.5'), mp.mpf('4')/3), (mp.mpf('0.5'), mp.mpf('1.42')), (mp.mpf('0.99'), mp.mpf('1.005'))]:
    qt_v = q_v / (1 - q_v)
    L_small = min(mp.mpf('1e-6'), mp.mpf('1e-4') / qt_v)
    r1 = solve_E_exact(q_v, g_v, L_small)
    r2 = solve_E_exact(q_v, g_v, L_small / 2)
    P_v = (1 + q_v)*g_v**2 - (1 + q_v)*g_v - 2*(1 - q_v)
    beta_v = -g_v*q_v*P_v / ((1 - q_v)*((1 + q_v)*g_v + 1 - q_v))
    rem1 = abs(r1['dR_dL'] - 2*beta_v*L_small)
    rem2 = abs(r2['dR_dL'] - 2*beta_v*(L_small/2))
    # Should scale like 8x (O(L^3))
    ratio = rem1 / rem2 if rem2 > 0 else mp.mpf(8)
    check(abs(ratio - 8) < mp.mpf('1e-3'), f"L->0+ O(L^3) scaling at q={mp.nstr(q_v,3)}, g={mp.nstr(g_v,4)}", f"rem1/rem2={mp.nstr(ratio,6)}")

# ==============================================================================
# SUITE 3: THM 4.3(3) CONSTRUCTIVE eps_glob(q) & LANDSCAPE DOUBLE-PEAK HUNT
# ==============================================================================
print("\n=== SUITE 3: THM 4.3(3) CONSTRUCTIVE eps_glob(q) & DOUBLE-PEAK HUNT ===", flush=True)

for q_v in [mp.mpf('1e-3'), mp.mpf('0.01'), mp.mpf(1)/17, mp.mpf(1)/7, mp.mpf('0.25'), mp.mpf('0.5'), mp.mpf('0.9'), mp.mpf('0.99')]:
    qt_v = q_v / (1 - q_v)
    Lmax = 1 / qt_v
    L1 = Lmax / 2
    # Compute s_min on [L1, Lmax]
    grid_L = [L1 + (Lmax - L1)*i/100 for i in range(101)]
    s_min = min(s_cut_mp(q_v, lv) for lv in grid_L)
    u1_bound = min(s_min, qt_v*L1/(4*(1 + qt_v)), (1 - q_v)/(2*q_v)*(1 - 1/mp.sqrt(1 + 3*q_v)))
    u1 = u1_bound / 2
    # Compute m1 = -max chi(u1; L; 1) on [L1, Lmax]
    chi1_vals = []
    for lv in grid_L:
        d = eval_curve(q_v, lv, u1)
        chi1_vals.append(d['zx']*d['Nx'] + d['zy']*d['Ny'])
    m1 = -max(chi1_vals)
    term4 = (1 - q_v - q_v*u1)*mp.sqrt((1 + qt_v*L1**2)/q_v) - L1
    eps_glob = min(m1/2, qt_v*L1/4, 1 - q_v, term4)
    g_ncvx_v = (1 + mp.sqrt((9 - 7*q_v)/(1 + q_v))) / 2
    check(m1 > 0 and term4 > 0 and eps_glob > 0 and 1 + eps_glob < g_ncvx_v,
          f"Thm 4.3(3) eps_glob(q={mp.nstr(q_v,3)}) well-posed & < g_ncvx",
          f"eps_glob={mp.nstr(eps_glob,4)}, g_ncvx-1={mp.nstr(g_ncvx_v-1,4)}")
    # Test at gamma = 1 + 0.9 * eps_glob
    g_test = 1 + mp.mpf('0.9') * eps_glob
    r_end = solve_E_exact(q_v, g_test, Lmax)
    # Check h1_tilde(L1) < (1 - q - q*u1)^2 < R(Lmax)
    h1_L1 = q_v*(L1 + g_test - 1)**2 / (1 + qt_v*L1**2)
    mid_bar = (1 - q_v - q_v*u1)**2
    # Check dense sweep on [0, Lmax]
    max_other = mp.mpf(0)
    all_B_on_right = True
    for i in range(1, 50):
        lv = Lmax * i / 50
        rv = solve_E_exact(q_v, g_test, lv)
        if rv['R'] > max_other:
            max_other = rv['R']
        if lv >= L1 and rv['branch'] != 'B':
            all_B_on_right = False
    check(r_end['branch'] == 'B' and all_B_on_right and h1_L1 < mid_bar < r_end['R'] and max_other < r_end['R'],
          f"Thm 4.3(3) global unique optimality at L=1/qt for q={mp.nstr(q_v,3)}",
          f"h1={mp.nstr(h1_L1,5)} < bar={mp.nstr(mid_bar,5)} < R_end={mp.nstr(r_end['R'],5)}")

# Landscape double-peak probe & Prop 4.4 rational slices verification!
print("\n=== SUITE 3.2: PROP 4.4 RATIONAL SLICES & DOUBLE-PEAK LANDSCAPE PROBE ===", flush=True)
# Test q = 1/7 across (1, sqrt(6)-1]
q7_m = mp.mpf(1)/7
g7_max = mp.sqrt(6) - 1
max_err_q7 = mp.mpf(0)
q7_endpoint_beaten = False
for frac in [mp.mpf('0.1'), mp.mpf('0.5'), mp.mpf('0.8'), mp.mpf('0.95'), mp.mpf('1.0')]:
    gv = 1 + frac*(g7_max - 1)
    r_end = solve_E_exact(q7_m, gv, mp.mpf(6))
    R_rat = ((gv**2 + 2*gv + 9)/(7*(gv + 1)))**2
    err = abs(r_end['R'] - R_rat)
    if err > max_err_q7:
        max_err_q7 = err
    # Check if any interior L beats L=6
    for j in range(1, 40):
        rj = solve_E_exact(q7_m, gv, mp.mpf(6)*j/40)
        if rj['R'] > r_end['R'] + mp.mpf('1e-15'):
            q7_endpoint_beaten = True
            print(f"  [DISCOVERY] q=1/7, g={mp.nstr(gv,6)}: interior L={mp.nstr(mp.mpf(6)*j/40,5)} beats L=6! R_int={mp.nstr(rj['R'],10)} > R_6={mp.nstr(r_end['R'],10)}", flush=True)
check(max_err_q7 < mp.mpf('1e-50'), "Prop 4.4 eq (4.13) q=1/7 65-dps match with full obstacle curve", f"max_err={mp.nstr(max_err_q7, 5)}, endpoint_beaten={q7_endpoint_beaten}")

# Test q = 1/17 across (1, 3/2]
q17_m = mp.mpf(1)/17
g17_max = mp.mpf('1.5')
max_err_q17 = mp.mpf(0)
q17_endpoint_beaten = False
for frac in [mp.mpf('0.1'), mp.mpf('0.5'), mp.mpf('0.8'), mp.mpf('0.95'), mp.mpf('1.0')]:
    gv = 1 + frac*(g17_max - 1)
    r_end = solve_E_exact(q17_m, gv, mp.mpf(16))
    R_rat = (gv + 7)**3 / (289*(gv + 1))
    err = abs(r_end['R'] - R_rat)
    if err > max_err_q17:
        max_err_q17 = err
    for j in range(1, 40):
        rj = solve_E_exact(q17_m, gv, mp.mpf(16)*j/40)
        if rj['R'] > r_end['R'] + mp.mpf('1e-15'):
            q17_endpoint_beaten = True
            print(f"  [DISCOVERY] q=1/17, g={mp.nstr(gv,6)}: interior L={mp.nstr(mp.mpf(16)*j/40,5)} beats L=16! R_int={mp.nstr(rj['R'],10)} > R_16={mp.nstr(r_end['R'],10)}", flush=True)
check(max_err_q17 < mp.mpf('1e-50'), "Prop 4.4 eq (4.14) q=1/17 65-dps match with full obstacle curve", f"max_err={mp.nstr(max_err_q17, 5)}, endpoint_beaten={q17_endpoint_beaten}")

# Test Prop 4.4 general (4.10)-(4.12) & Chebyshev at omega_q = 3/2 (q = 2/7)
q_32 = mp.mpf(2)/7
om_32 = mp.mpf(3)/2
gv = mp.mpf('1.2')
r_end = solve_E_exact(q_32, gv, (1 - q_32)/q_32)
# Solve U_2(x) = 2*om/(g+1) * U_1(x) => 4x^2 - 1 = 3/(g+1) * 2x => 4x^2 - 6/(g+1)*x - 1 = 0
a_c, b_c, c_c = mp.mpf(4), -6/(gv + 1), mp.mpf(-1)
x_sol = (-b_c + mp.sqrt(b_c**2 - 4*a_c*c_c)) / (2*a_c)
T2 = 2*x_sol**2 - 1
T3 = 4*x_sol**3 - 3*x_sol
R_cheb = ((1 + q_32)*T2 - q_32*(gv + 1)*T3)**2
check(abs(r_end['R'] - R_cheb) < mp.mpf('1e-50'), "Prop 4.4 Chebyshev reduction at omega_q=3/2 (q=2/7)", f"err={mp.nstr(abs(r_end['R']-R_cheb), 5)}")

# Check Type II coupled system (4.8) at canonical interior maximizers: (1/2, 4/3), (1/2, 7/5), (1/2, 71/50), (1/4, 8/5)
print("\n=== SUITE 4: CANONICAL BENCHMARKS & TYPE II COUPLED SYSTEM (4.8) ===", flush=True)
type2_benchmarks = [
    (mp.mpf('0.5'), mp.mpf(4)/3, (mp.mpf('0.1825615397'), mp.mpf('0.1825615976'))),
    (mp.mpf('0.25'), mp.mpf(8)/5, (mp.mpf('0.4699246914'), mp.mpf('0.4699247770'))),
    (mp.mpf('0.5'), mp.mpf(7)/5, (mp.mpf('0.1878072698'), mp.mpf('0.1878073545'))),
    (mp.mpf('0.5'), mp.mpf(71)/50, (mp.mpf('0.1919430762'), mp.mpf('0.1919430899'))),
]
for (q_v, g_v, (lo_b, hi_b)) in type2_benchmarks:
    qt_v = q_v / (1 - q_v)
    Lmax = 1 / qt_v
    # Verify Lmax is in strict Branch A with dR/dL < 0
    r_end = solve_E_exact(q_v, g_v, Lmax)
    # Find bracket for dR/dL = 0
    grid = [Lmax * i / 40 for i in range(1, 41)]
    vals = [(lv, solve_E_exact(q_v, g_v, lv)['dR_dL']) for lv in grid]
    # Find sign change + to -
    bracket = None
    for i in range(len(vals) - 1):
        if vals[i][1] > 0 and vals[i+1][1] < 0:
            bracket = (vals[i][0], vals[i+1][0])
            break
    check(bracket is not None and r_end['branch'] == 'A' and r_end['dR_dL'] < 0,
          f"Type II forced at (q={mp.nstr(q_v,3)}, g={mp.nstr(g_v,4)})",
          f"dR_end={mp.nstr(r_end['dR_dL'], 4)}")
    if bracket:
        a_b, b_b = bracket
        for _ in range(180):
            mid = (a_b + b_b) / 2
            if solve_E_exact(q_v, g_v, mid)['dR_dL'] > 0:
                a_b = mid
            else:
                b_b = mid
        L_star = (a_b + b_b) / 2
        r_star = solve_E_exact(q_v, g_v, L_star)
        check(lo_b <= r_star['R'] <= hi_b and abs(r_star['dR_dL']) < mp.mpf('1e-40') and r_star['branch'] == 'A' and r_star['chi'] > 0,
              f"Benchmark & Type II eq (4.8) at (q={mp.nstr(q_v,3)}, g={mp.nstr(g_v,4)})",
              f"L*={mp.nstr(L_star, 8)}, Phi={mp.nstr(r_star['R'], 12)}")

# Check Type I benchmarks (1/2, 11/10) and (1/2, 6/5)
type1_benchmarks = [
    (mp.mpf('0.5'), mp.mpf(11)/10, (mp.mpf('0.2118019439'), mp.mpf('0.2118019441'))),
    (mp.mpf('0.5'), mp.mpf(6)/5, (mp.mpf('0.1913194913'), mp.mpf('0.1913194915'))),
]
for (q_v, g_v, (lo_b, hi_b)) in type1_benchmarks:
    qt_v = q_v / (1 - q_v)
    Lmax = 1 / qt_v
    r_end = solve_E_exact(q_v, g_v, Lmax)
    # Also check via Prop 4.4 eq (4.11)-(4.12)
    om = mp.sqrt((1 + q_v)/(2*q_v))
    phi_hi = mp.pi / (2*om)
    phi_lo = mp.mpf(0)
    target = 2*om / (g_v + 1)
    for _ in range(200):
        mid = (phi_lo + phi_hi) / 2
        if mp.sin(om*mid)/mp.sin(mid) > target:
            phi_lo = mid
        else:
            phi_hi = mid
    phi_d = (phi_lo + phi_hi) / 2
    R_412 = ((1 + q_v)*mp.cos(phi_d) - q_v*(g_v + 1)*mp.cos(om*phi_d))**2
    check(lo_b <= r_end['R'] <= hi_b and abs(r_end['R'] - R_412) < mp.mpf('1e-50') and r_end['branch'] == 'B',
          f"Type I Benchmark & Prop 4.4 at (q={mp.nstr(q_v,3)}, g={mp.nstr(g_v,4)})",
          f"Phi={mp.nstr(r_end['R'], 12)}, err412={mp.nstr(abs(r_end['R']-R_412), 4)}")

# Check L = 4/5 slice at (1/2, 71/50)
r_slice = solve_E_exact(mp.mpf('0.5'), mp.mpf(71)/50, mp.mpf(4)/5)
check(mp.mpf('0.1919429888') <= r_slice['R'] <= mp.mpf('0.1919429889'),
      "L=4/5 slice at (1/2, 71/50)", f"R={mp.nstr(r_slice['R'], 12)}")

# ==============================================================================
# SUITE 5: SANDWICH BOUND R(L) <= h1_tilde(L) <= (1-(2-g)*q)^2 ACROSS ALL (q,g,L)
# ==============================================================================
print("\n=== SUITE 5: POINTWISE SANDWICH R(L) <= h1_tilde(L) ===", flush=True)
max_sandwich_viol = mp.mpf('-1e100')
for (q_v, g_v) in test_q_g_pairs:
    qt_v = q_v / (1 - q_v)
    Lmax = 1 / qt_v
    for L_frac in [mp.mpf('0.01'), mp.mpf('0.2'), mp.mpf('0.5'), mp.mpf('0.8'), mp.mpf('1.0')]:
        lv = L_frac * Lmax
        rv = solve_E_exact(q_v, g_v, lv)
        if qt_v*lv <= g_v - 1:
            h1v = (qt_v*lv**2 + (g_v - 1)**2)/(1 + qt_v*lv**2)
        else:
            h1v = q_v*(lv + g_v - 1)**2 / (1 + qt_v*lv**2)
        viol = rv['R'] - h1v
        if viol > max_sandwich_viol:
            max_sandwich_viol = viol
check(max_sandwich_viol <= 0, "Pointwise R(gamma,q,L) <= h1_tilde(L) everywhere", f"max_excess={mp.nstr(max_sandwich_viol, 5)}")

# ==============================================================================
# SUITE 6: SEARCH FOR DOUBLE-PEAK / NON-UNIMODAL R(gamma, q, L) LANDSCAPE!
# ==============================================================================
print("\n=== SUITE 6: ADVERSARIAL SEARCH FOR NON-UNIMODAL / DOUBLE-PEAK R(L) ===", flush=True)
# Check right around the Branch-B / Branch-A transition at L = 1/qt for various q!
for q_v in [mp.mpf('0.01'), mp.mpf(1)/17, mp.mpf(1)/7, mp.mpf('0.25'), mp.mpf('0.5'), mp.mpf('0.9')]:
    qt_v = q_v / (1 - q_v)
    Lmax = 1 / qt_v
    # Find gamma_B_end where L = Lmax transitions from Branch B to Branch A
    g_lo = mp.mpf('1.0001')
    g_hi = 2 - q_v - mp.mpf('1e-4')
    if solve_E_exact(q_v, g_lo, Lmax)['branch'] == 'B' and solve_E_exact(q_v, g_hi, Lmax)['branch'] == 'A':
        for _ in range(60):
            mid = (g_lo + g_hi) / 2
            if solve_E_exact(q_v, mid, Lmax)['branch'] == 'B':
                g_lo = mid
            else:
                g_hi = mid
        g_B_end = (g_lo + g_hi) / 2
        # Check slightly below g_B_end (so L=Lmax is strictly in Branch B with dR(Lmax^-)>0)
        g_probe = g_B_end - mp.mpf('1e-3')*(g_B_end - 1)
        r_end = solve_E_exact(q_v, g_probe, Lmax)
        # Scan L in (0, Lmax) for any interior maximum or negative dR/dL!
        neg_dR = False
        int_beats_end = False
        best_int = mp.mpf(0)
        for i in range(1, 60):
            lv = Lmax * i / 60
            rv = solve_E_exact(q_v, g_probe, lv)
            if rv['dR_dL'] < 0:
                neg_dR = True
            if rv['R'] > best_int:
                best_int = rv['R']
            if rv['R'] > r_end['R']:
                int_beats_end = True
        print(f"  [LANDSCAPE] q={mp.nstr(q_v,4)}, g_B_end={mp.nstr(g_B_end,8)}, probe g={mp.nstr(g_probe,8)}: dR_end={mp.nstr(r_end['dR_dL'],4)}, has_neg_dR={neg_dR}, int_beats_end={int_beats_end}, R_end={mp.nstr(r_end['R'],10)}, best_int={mp.nstr(best_int,10)}", flush=True)

print(f"\nTOTAL FAILURES: {len(failures)}", flush=True)
if failures:
    for f in failures:
        print(f, flush=True)
    sys.exit(1)
print("ALL SUITES PASSED!", flush=True)
