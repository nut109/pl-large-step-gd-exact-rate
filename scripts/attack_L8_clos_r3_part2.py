import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys
import sympy as sp
import mpmath as mp

mp.mp.dps = 50

FAILURES = []
def check(cond, msg):
    if not cond:
        print(f"[FAIL] {msg}")
        FAILURES.append(msg)
    else:
        print(f"[PASS] {msg}")

# 1. Exact symbolic verification of F2''(s) using substitution s = sin(x), x in (0, pi/2)
# Even cleaner: substitute t = sqrt(2 - s^2) in (1, sqrt(2)), so s = sqrt(2 - t^2), 1 - s^2 = t^2 - 1
s = sp.Symbol('s', positive=True)
F2 = sp.acos(1 - s**2) - s * sp.atan(2 * sp.sqrt(2 - s**2) / (1 - s**2))
F2_dd = sp.diff(F2, s, 2)
F2_dd_cand = -2 * s * (9 - 2 * s**2 - s**4) / ((2 - s**2)**sp.Rational(3, 2) * (3 - s**2)**2)
# Substitute s = sqrt(1 - u) where u = 1 - s^2 > 0, and also check 1 - u = s^2 > 0
# Or compute (F2_dd - F2_dd_cand) with explicit positive symbols a = sqrt(2 - s^2), b = sqrt(1 - s^2)
# Even simpler: check on s = sin(x) with cos(x) > 0!
# Better: let a = sp.Symbol('a', positive=True) where s = a / sqrt(1 + a^2) in (0, 1)!!
# Then 1 - s^2 = 1 / (1 + a^2) > 0, 2 - s^2 = (2 + a^2) / (1 + a^2) > 0!!
a = sp.Symbol('a', positive=True)
s_sub = a / sp.sqrt(1 + a**2)
diff_F2 = sp.simplify(sp.powdenest((F2_dd - F2_dd_cand).subs(s, s_sub), force=True))
check(diff_F2 == 0, f"Exact symbolic F2''(s) == candidate on ALL s in (0, 1) (diff = {diff_F2})")

# Also check F1''(s) with same rationalized parameterization s = a / sqrt(1 + a^2)
F1 = sp.atan(sp.sqrt(3) * s / (2 * sp.sqrt(1 - s**2))) - s * sp.atan(sp.sqrt(3) / sp.sqrt(1 - s**2))
F1_dd = sp.diff(F1, s, 2)
F1_dd_cand = 3 * sp.sqrt(3) * s**3 / ((1 - s**2)**sp.Rational(3, 2) * (4 - s**2)**2)
diff_F1 = sp.simplify(sp.powdenest((F1_dd - F1_dd_cand).subs(s, s_sub), force=True))
check(diff_F1 == 0, f"Exact symbolic F1''(s) == candidate on ALL s in (0, 1) (diff = {diff_F1})")

# 2. Check exact symbolic h_sp'(theta) again and verify turning point theta_min < theta_cut for all sq in (0, 1)
sq = sp.Symbol('sq', positive=True)
th = sp.Symbol('th', positive=True)
h_sp = th / sq - sp.atan(2 * sp.tan(th) / sq)
h_sp_p = sp.simplify(sp.diff(h_sp, th))
h_sp_true = (2 * (2 - sq**2) * sp.tan(th)**2 - sq**2) / (sq * (sq**2 + 4 * sp.tan(th)**2))
check(sp.simplify(h_sp_p - h_sp_true) == 0, f"Exact symbolic h_sp'(th) = {h_sp_true}")

# Verify tan(theta_min) = sq / sqrt(2*(2 - sq^2)) < tan(pi/2 * sq) for all sq in (0, 1)
# Since sq/sqrt(2*(2-sq^2)) <= sq/sqrt(2) < pi/2 * sq < tan(pi/2 * sq)!
# Check numerically at 20 points of sq in (0, 1)
for k in range(1, 20):
    sq_v = mp.mpf(k) / 20
    th_min = mp.atan(sq_v / mp.sqrt(2 * (2 - sq_v**2)))
    th_cut = mp.pi / 2 * sq_v
    check(th_min < th_cut, f"th_min < th_cut at sq={mp.nstr(sq_v, 3)}")

# 3. Check Part 3.1 Convex: check gamma_split^{CVX}(q) formula (3.2) and 2/(1+q) - gamma_split^{CVX}(q)
psi = sp.Symbol('psi', positive=True)
qt_psi = (psi - sp.sin(psi) * sp.cos(psi)) / (2 * sp.sin(psi) * sp.cos(psi))
gsp_1 = 1 + sp.sin(psi)**2 / (2 * qt_psi) - sp.cos(psi)**2
gsp_2 = 1 + sp.cos(psi) * (sp.sin(psi) - psi * sp.cos(psi)) / (psi - sp.sin(psi) * sp.cos(psi))
check(sp.simplify(gsp_1 - gsp_2) == 0, "Part 3.1 Eq. (3.2) two forms of gamma_split^{CVX}")
two_over_1pq = 1 + sp.sin(psi) * sp.cos(psi) / psi
diff_cvx_sp = sp.simplify((two_over_1pq - gsp_2) - sp.cos(psi)**2 * (psi**2 - sp.sin(psi)**2) / (psi * (psi - sp.sin(psi) * sp.cos(psi))))
check(diff_cvx_sp == 0, "Part 3.1 2/(1+q) - gamma_split^{CVX} exact identity")

# 4. Check Part 2.2 uniform convergence of |Theta_q - Theta_0|/q, |T_q - T_0|/q, |N_q - N_0|/q, |z_q - z_0|/q
# across BOTH lambda = 1 AND lambda = 0.2 AND lambda = 0.999999 at s = 0, q^2, q, sqrt(q), 1, 5
def ncvx_curve(q, L, s):
    qt = q / (1 - q)
    aq = 2 * q / (1 + q)
    sq_v = mp.sqrt(aq)
    A = 1 + qt / 2 * L**2
    c = mp.sqrt(qt * (qt + mp.mpf('0.5')) / A)
    tau = L - s
    Rbar = 2 * mp.sqrt(1 + qt * s * (L - s / 2))
    def G0(u):
        u = min(mp.mpf(1), max(mp.mpf(0), u))
        return mp.asin(u) / sq_v - mp.atan2(sq_v * u, mp.sqrt(max(mp.mpf(0), 1 - u**2)))
    uL = min(mp.mpf(1), c * L)
    ut = min(mp.mpf(1), c * tau)
    abar = G0(uL) - G0(ut)
    Theta = (mp.asin(uL) - mp.asin(ut)) / sq_v - mp.asin(min(mp.mpf(1), qt * L))
    Tx, Ty = mp.sin(Theta), mp.cos(Theta)
    Nx, Ny = mp.cos(Theta), -mp.sin(Theta)
    xb = 2 - Rbar * mp.cos(abar)
    yb = Rbar * mp.sin(abar)
    return xb, yb, Tx, Ty, Nx, Ny, Rbar, abar, Theta

max_err_all = mp.mpf(0)
for q in [mp.mpf('1e-4'), mp.mpf('1e-6')]:
    qt = q / (1 - q)
    for lam in [mp.mpf('0.2'), mp.mpf('0.5'), mp.mpf('0.999999'), mp.mpf('1')]:
        L = lam / qt
        w1 = mp.sqrt(max(mp.mpf(0), 1 - lam**2)) / lam
        inv_w1 = w1 - mp.atan(w1)
        for s_v in [mp.mpf(0), q**2, q, mp.sqrt(q), mp.mpf('0.1'), mp.mpf('3')]:
            xb, yb, Tx, Ty, Nx, Ny, Rb, ab, Th = ncvx_curve(q, L, s_v)
            v0 = mp.sqrt(w1**2 + s_v / lam)
            R0 = 2 * mp.sqrt(1 + lam * s_v)
            a0 = (v0 - mp.atan(v0)) - inv_w1
            phi0 = v0 - inv_w1
            Th0 = phi0 - mp.pi / 2
            x0, y0 = 2 - R0 * mp.cos(a0), R0 * mp.sin(a0)
            T0x, T0y = -mp.cos(phi0), mp.sin(phi0)
            N0x, N0y = mp.sin(phi0), mp.cos(phi0)
            err = max(abs(xb - x0), abs(yb - y0), abs(Tx - T0x), abs(Ty - T0y), abs(Nx - N0x), abs(Ny - N0y), abs(Th - Th0)) / q
            if err > max_err_all:
                max_err_all = err
print(f"Max uniform O(q) constant across all (lam in [0.2, 1], s in [0, 3]): {mp.nstr(max_err_all, 8)}")
check(max_err_all < mp.mpf('200'), "Part 2.2 uniform O(q) convergence of (z, T, N, Theta) across all corners")

# 5. Check interior of K_q in Suite 5.2 (not just boundary!) for Q_{gamma, q}(v) >= Eq. (2.9) bound
# Specifically check 1000 random convex combinations inside K_q at q = 1e-3, gamma in [1, 2-q/2]
import random
random.seed(42)
phi_u = lambda u: u / 2 - mp.mpf(3) / (2 * u) - 2 * mp.atan(u) + mp.pi / 2
lo, hi = mp.mpf('2.8'), mp.mpf('2.9')
for _ in range(180):
    mid = (lo + hi) / 2
    if phi_u(mid) < 0: lo = mid
    else: hi = mid
u_star = (lo + hi) / 2
gam_star = u_star - 1
lam_star = u_star / mp.sqrt(1 + u_star**2)

q = mp.mpf('1e-3')
qt = q / (1 - q)
L_st = lam_star / qt
# Find u0_q
def hp_q(s):
    xb, yb, Tx, Ty, *_ = ncvx_curve(q, L_st, s)
    return -qt * (L_st - s) + (xb + gam_star - 1) * Tx + yb * Ty
lo, hi = mp.mpf('0.1'), mp.mpf('3')
for _ in range(180):
    mid = (lo + hi) / 2
    if hp_q(mid) < 0: lo = mid
    else: hi = mid
u0_q = (lo + hi) / 2
z0x, z0y, T0x, T0y, N0x, N0y, *_ = ncvx_curve(q, L_st, u0_q)
pex, pey = z0x + (L_st - u0_q) * T0x, z0y + (L_st - u0_q) * T0y
E_gs = qt / 2 * (L_st - u0_q)**2 + mp.mpf('0.5') * ((z0x + gam_star - 1)**2 + z0y**2)

def Q_eval(vx, vy, gam):
    t_pos = max(mp.mpf(0), (vx - z0x) * T0x + (vy - z0y) * T0y)
    return qt / 2 * L_st**2 + gam * vx + (2 * qt + 1) / 4 * t_pos**2 + (vx**2 + vy**2) / 4 + (1 - gam)**2 / 2

# Generate extreme points of K_q: arc points + p_end
pts = [ncvx_curve(q, L_st, u0_q * k / 20)[:2] for k in range(21)] + [(pex, pey)]
max_int_viol = mp.mpf('-1')
for gam in [mp.mpf('1'), mp.mpf('1.5'), gam_star, mp.mpf('1.95'), 2 - q / 2]:
    lb_29 = E_gs + (gam - gam_star) * (z0x + gam_star - 1) + (mp.mpf('0.5') - T0x**2) * (gam - gam_star)**2
    for _ in range(200):
        # random 3-point convex combination
        i1, i2, i3 = random.randrange(len(pts)), random.randrange(len(pts)), random.randrange(len(pts))
        w1, w2, w3 = mp.mpf(random.random()), mp.mpf(random.random()), mp.mpf(random.random())
        ws = w1 + w2 + w3
        vx = (w1 * pts[i1][0] + w2 * pts[i2][0] + w3 * pts[i3][0]) / ws
        vy = (w1 * pts[i1][1] + w2 * pts[i2][1] + w3 * pts[i3][1]) / ws
        # Check sigma(v) >= 0
        sig = (vx - z0x) * N0x + (vy - z0y) * N0y
        check(sig >= -mp.mpf('1e-40'), "interior point has sigma >= 0")
        Qv = Q_eval(vx, vy, gam)
        if lb_29 - Qv > max_int_viol:
            max_int_viol = lb_29 - Qv
check(max_int_viol <= mp.mpf('1e-40'), f"Interior K_q check of Eq. (2.9) max violation = {mp.nstr(max_int_viol, 8)}")

print("\n" + "=" * 80)
print(f"SUMMARY: {len(FAILURES)} failure(s)")
for f in FAILURES:
    print("  - " + f)
print("=" * 80)
sys.exit(0 if len(FAILURES) == 0 else 1)
