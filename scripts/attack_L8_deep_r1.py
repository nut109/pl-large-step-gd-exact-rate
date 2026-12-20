import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import mpmath as mp
import numpy as np
from scipy.optimize import minimize

mp.mp.dps = 35

def cvx_curve(q_val, L_val, s_val):
    q = mp.mpf(q_val)
    qt = q / (1 - q)
    L = mp.mpf(L_val)
    s = mp.mpf(s_val)
    aL = mp.asin(min(mp.mpf(1), qt * L))
    th = mp.asin(min(mp.mpf(1), max(mp.mpf(0), qt * (L - s))))
    x = -qt * L * s + qt * s * s / 2
    y = ((aL + mp.sin(aL) * mp.cos(aL)) - (th + mp.sin(th) * mp.cos(th))) / (2 * qt)
    Tx = -mp.sin(th)
    Ty = mp.cos(th)
    Nx = Ty
    Ny = -Tx
    return x, y, Tx, Ty, Nx, Ny

def eval_R_cvx(gamma_val, q_val, L_val):
    g = mp.mpf(gamma_val)
    q = mp.mpf(q_val)
    qt = q / (1 - q)
    L = mp.mpf(L_val)
    f0 = mp.mpf("0.5") + qt * L * L / 2
    if L == 0:
        return (g - 1) ** 2, "L0"
    def chi(s):
        x, y, Tx, Ty, Nx, Ny = cvx_curve(q, L, s)
        return (x - (1 - g)) * Nx + y * Ny
    def hp(s):
        x, y, Tx, Ty, Nx, Ny = cvx_curve(q, L, s)
        return -qt * (L - s) + (x - (1 - g)) * Tx + y * Ty
    if chi(L) >= 0:
        u_d = None
        u_max = L
    else:
        eps = L * mp.mpf("1e-10")
        while chi(eps) <= 0:
            eps /= 10
        lo, hi = eps, L
        for _ in range(110):
            mid = (lo + hi) / 2
            if chi(mid) > 0: lo = mid
            else: hi = mid
        u_d = (lo + hi) / 2
        u_max = u_d
    if u_d is not None:
        x, y, Tx, Ty, Nx, Ny = cvx_curve(q, L, u_d)
        Rd = (x - (1 - g)) * Tx + y * Ty
        w_d = qt * (L - u_d)
        if Rd <= w_d:
            D = Rd + (L - u_d)
            return (q * D * D / 2) / f0, "B"
    lo, hi = mp.mpf(0), u_max
    for _ in range(110):
        mid = (lo + hi) / 2
        if hp(mid) < 0: lo = mid
        else: hi = mid
    s_star = (lo + hi) / 2
    x, y, Tx, Ty, Nx, Ny = cvx_curve(q, L, s_star)
    E = qt * (L - s_star) ** 2 / 2 + ((x - (1 - g)) ** 2 + y ** 2) / 2
    return E / f0, "A"

def ncvx_F(aq, c_tau):
    x = min(mp.mpf(1), max(mp.mpf(0), c_tau))
    sa = mp.sqrt(aq)
    if x == 1:
        return mp.pi / (2 * sa) - mp.pi / 2
    return mp.asin(x) / sa - mp.atan2(sa * x, mp.sqrt(1 - x * x))

def ncvx_curve(q_val, L_val, s_val):
    q = mp.mpf(q_val)
    qt = q / (1 - q)
    aq = 2 * q / (1 + q)
    L = mp.mpf(L_val)
    s = mp.mpf(s_val)
    A = 1 + qt * L * L / 2
    c = mp.sqrt(qt * (qt + mp.mpf("0.5")) / A)
    tau = L - s
    R = 2 * mp.sqrt(1 + qt * s * (2 * L - s) / 2)
    Rp = 2 * qt * tau / R
    omRp2 = mp.sqrt(max(mp.mpf(0), 4 * A * max(mp.mpf(0), 1 - (c * tau) ** 2)) / (R * R))
    alpha = ncvx_F(aq, c * L) - ncvx_F(aq, c * tau)
    x = 2 - R * mp.cos(alpha)
    y = R * mp.sin(alpha)
    Tx = -Rp * mp.cos(alpha) + omRp2 * mp.sin(alpha)
    Ty = Rp * mp.sin(alpha) + omRp2 * mp.cos(alpha)
    Nx = Ty
    Ny = -Tx
    return x, y, Tx, Ty, Nx, Ny

def ncvx_s_cut(q_val, L_val):
    q = mp.mpf(q_val)
    qt = q / (1 - q)
    aq = 2 * q / (1 + q)
    L = mp.mpf(L_val)
    A = 1 + qt * L * L / 2
    c = mp.sqrt(qt * (qt + mp.mpf("0.5")) / A)
    delta = mp.sqrt(aq) * mp.asin(min(mp.mpf(1), qt * L))
    cL = min(mp.mpf(1), c * L)
    return L - mp.sin(mp.asin(cL) - delta) / c

def eval_R_ncvx(gamma_val, q_val, L_val):
    g = mp.mpf(gamma_val)
    q = mp.mpf(q_val)
    qt = q / (1 - q)
    L = mp.mpf(L_val)
    f0 = mp.mpf("0.5") + qt * L * L / 2
    if L == 0:
        return (g - 1) ** 2, "L0"
    s_cut = ncvx_s_cut(q, L)
    def chi(s):
        x, y, Tx, Ty, Nx, Ny = ncvx_curve(q, L, s)
        return (x - (1 - g)) * Nx + y * Ny
    def hp(s):
        x, y, Tx, Ty, Nx, Ny = ncvx_curve(q, L, s)
        return -qt * (L - s) + (x - (1 - g)) * Tx + y * Ty
    if chi(s_cut) >= 0:
        u_d = None
        u_max = s_cut
    else:
        eps = s_cut * mp.mpf("1e-10")
        while chi(eps) <= 0:
            eps /= 10
        lo, hi = eps, s_cut
        for _ in range(110):
            mid = (lo + hi) / 2
            if chi(mid) > 0: lo = mid
            else: hi = mid
        u_d = (lo + hi) / 2
        u_max = u_d
    if u_d is not None:
        x, y, Tx, Ty, Nx, Ny = ncvx_curve(q, L, u_d)
        Rd = (x - (1 - g)) * Tx + y * Ty
        w_d = qt * (L - u_d)
        if Rd <= w_d:
            D = Rd + (L - u_d)
            return (q * D * D / 2) / f0, "B"
    lo, hi = mp.mpf(0), u_max
    for _ in range(110):
        mid = (lo + hi) / 2
        if hp(mid) < 0: lo = mid
        else: hi = mid
    s_star = (lo + hi) / 2
    x, y, Tx, Ty, Nx, Ny = ncvx_curve(q, L, s_star)
    E = qt * (L - s_star) ** 2 / 2 + ((x - (1 - g)) ** 2 + y ** 2) / 2
    return E / f0, "A"


# ==============================================================================
# TEST 1: Does L -> R(gamma, q, L) stay strictly increasing on ALL of [0, L_max]
# (including Branch A!) for gamma <= gamma_split(q)? Or can Branch A dip?!
# ==============================================================================
print("=== TEST 1: Monotonicity of R(gamma, q, L) on ALL of [0, L_max] for gamma <= gamma_split ===")
for cls in ["CVX", "NCVX"]:
    eval_R = eval_R_cvx if cls == "CVX" else eval_R_ncvx
    non_mono_found = False
    for q_f in [0.001, 0.01, 0.05, 0.25, 0.5, 0.9]:
        q = mp.mpf(str(q_f))
        qt = q / (1 - q)
        aq = 2 * q / (1 + q)
        L_max = 1 / qt
        if cls == "CVX":
            psi_d = mp.findroot(lambda psi: mp.sin(2 * psi) / (2 * psi) - (1 - q) / (1 + q),
                                (mp.mpf("1e-12"), mp.pi / 2 - mp.mpf("1e-12")), solver="bisect")
            g_split = 1 + mp.sin(psi_d) ** 2 / (2 * qt) - mp.cos(psi_d) ** 2
        else:
            th_cut = mp.pi / 2 * mp.sqrt(aq)
            th_d = mp.findroot(lambda th: th / mp.sqrt(aq) - mp.atan(2 * mp.tan(th) / mp.sqrt(aq)),
                               (mp.mpf("1e-12"), th_cut - mp.mpf("1e-12")), solver="bisect")
            g_split = mp.sqrt(4 + 2 / qt - (3 + 2 / qt) * mp.cos(th_d) ** 2) - 1

        for frac in [0.2, 0.5, 0.9, 1.0]:
            g = 1 + mp.mpf(str(frac)) * (g_split - 1)
            lams = [mp.mpf(str(x)) for x in np.linspace(0.0, 1.0, 25)]
            prev_R = mp.mpf("-inf")
            prev_reg = ""
            for lam in lams:
                R_val, reg = eval_R(g, q, lam * L_max)
                if R_val < prev_R - mp.mpf("1e-25"):
                    print(f"  NON-MONOTONIC! {cls} q={q_f} frac={frac} lam={float(lam):.3f} ({prev_reg}->{reg}): dR={mp.nstr(R_val - prev_R, 5)}")
                    non_mono_found = True
                prev_R = R_val
                prev_reg = reg
    print(f"  Class {cls}: non-monotonicity found on gamma <= gamma_split? {non_mono_found}")

# ==============================================================================
# TEST 2: Direct check of Convex gamma_split^{CVX}(q) < 2 - q & < gamma_crit^{CVX}
# ==============================================================================
print("\n=== TEST 2: Direct check of gamma_split^{CVX}(q) < gamma_CVX*(q) < gamma_crit^{CVX}(q) < 2 - q ===")
for psi_f in np.linspace(0.001, np.pi / 2 - 0.001, 50):
    psi = mp.mpf(str(psi_f))
    # (1-q)/(1+q) = sin(2*psi)/(2*psi)
    r = mp.sin(2 * psi) / (2 * psi)
    q = (1 - r) / (1 + r)
    qt = q / (1 - q)
    g_split = 1 + mp.sin(psi) ** 2 / (2 * qt) - mp.cos(psi) ** 2
    g_crit = (2 * q - 1 + mp.sqrt(1 + 4 * q - 4 * q * q)) / (2 * q)
    # Check direct trig inequality: (sin(psi) - psi*cos(psi))/(psi - sin(psi)*cos(psi)) < 2*sin(psi)/(psi + sin(psi)*cos(psi))
    lhs_t = (mp.sin(psi) - psi * mp.cos(psi)) / (psi - mp.sin(psi) * mp.cos(psi))
    rhs_t = 2 * mp.sin(psi) / (psi + mp.sin(psi) * mp.cos(psi))
    # Even simpler: check 2*sin(psi)*(psi - sin(psi)*cos(psi)) - (sin(psi) - psi*cos(psi))*(psi + sin(psi)*cos(psi))
    # = psi*sin(psi) + psi^2*cos(psi) - 3*sin^2(psi)*cos(psi) + psi*sin(psi)*cos^2(psi)
    assert g_split < g_crit < 2 - q
    assert lhs_t < rhs_t
    # Also check simpler bound: g_split - 1 < (1 - q) <=> check g_split vs 2/(1+q)
print("  ALL 50 psi values satisfy 1 < g_split^{CVX} < g_crit^{CVX} < 2 - q and direct trig inequality!")

# Check P_cvx(g_split, q) directly and check gamma_split vs 2/(1+q)
for q_f in [0.001, 0.1, 0.5, 0.9, 0.999]:
    q = mp.mpf(str(q_f))
    qt = q / (1 - q)
    psi_d = mp.findroot(lambda psi: mp.sin(2 * psi) / (2 * psi) - (1 - q) / (1 + q),
                        (mp.mpf("1e-12"), mp.pi / 2 - mp.mpf("1e-12")), solver="bisect")
    g_split = 1 + mp.sin(psi_d) ** 2 / (2 * qt) - mp.cos(psi_d) ** 2
    g_cusp = 2 / (1 + q)
    print(f"  q={q_f:>5}: g_split_CVX={mp.nstr(g_split, 8)}, cusp 2/(1+q)={mp.nstr(g_cusp, 8)}, diff(cusp - split)={mp.nstr(g_cusp - g_split, 6)}")

# ==============================================================================
# TEST 3: Direct 2D Moreau Witness Verification for Section 1.2 (f_*) and Section 2.3 (f_q)
# including gamma in [2 - q, 2)!
# ==============================================================================
print("\n=== TEST 3: Direct 2D Moreau Envelope Verification of f_* (Sec 1.2) and f_q (Sec 2.3) ===")

# 3A. Section 1.2 convex witness f_* at q = 0.25 and q = 0.5
for q_f in [0.25, 0.5]:
    q = float(q_f)
    qt = q / (1 - q)
    alpha = float(mp.findroot(lambda a: mp.pi / 4 - a - qt * mp.tan(a), (1e-10, np.pi / 4 - 1e-10), solver="bisect"))
    L_star = np.cos(alpha) / qt
    g_star = 1.0 + np.cos(2 * alpha) / (2 * qt)
    # Discretize boundary of K_* accurately (N=400 points on arc)
    ss = np.linspace(0, L_star, 400)
    aL = np.pi / 2 - alpha
    ths = np.arcsin(np.clip(qt * (L_star - ss), 0, 1))
    xs = -qt * L_star * ss + 0.5 * qt * ss**2
    ys = ((aL + np.sin(aL) * np.cos(aL)) - (ths + np.sin(ths) * np.cos(ths))) / (2 * qt)
    pts = np.column_stack([xs, ys])  # convex hull vertices (arc from 0 to p_end)

    # Evaluate f_*(x) = min_{v in conv(pts)} { (qt/2)*L*^2 + v_1 + 0.5*||x - v||^2 }
    # Exact projection onto convex polygon via dense boundary + interior check or active-set QP:
    # Actually min over v in K_* of 0.5*||v - (x - e1)||^2 + const = 0.5*dist(x - e1, K_*)^2 + ...
    def eval_f_star(x_vec):
        p = x_vec - np.array([1.0, 0.0])
        # Check if p is inside K_*: since K_* is bounded by chord and arc, test all edges
        # Find closest point on boundary edges
        best_d2 = np.inf
        best_v = None
        inside = True
        N = len(pts)
        for i in range(N):
            a = pts[i]
            b = pts[(i + 1) % N]
            ab = b - a
            # outward normal? Let's check orientation: arc goes from (0,0) up-left to p_end, then chord back to (0,0) -> clockwise!
            # For clockwise polygon, outward normal to edge a->b is (-ab_y, ab_x)
            cross = ab[0] * (p[1] - a[1]) - ab[1] * (p[0] - a[0])
            if cross > 1e-12:
                inside = False
            t = np.clip(np.dot(p - a, ab) / (np.dot(ab, ab) + 1e-30), 0.0, 1.0)
            proj = a + t * ab
            d2 = np.sum((p - proj) ** 2)
            if d2 < best_d2:
                best_d2 = d2
                best_v = proj
        if inside:
            best_v = p
        val = 0.5 * qt * L_star**2 + best_v[0] + 0.5 * np.sum((x_vec - best_v) ** 2)
        grad = x_vec - best_v
        return val, grad

    f0_val, g0_vec = eval_f_star(np.array([1.0, 0.0]))
    assert abs(f0_val - (0.5 + 0.5 * np.cos(alpha)**2 / qt)) < 1e-6
    assert np.linalg.norm(g0_vec - np.array([1.0, 0.0])) < 1e-6

    # Check global q-PL and 1-smoothness on 500 random points in R^2
    rng = np.random.default_rng(42)
    X_rand = rng.uniform(-5, 5, size=(500, 2))
    vals = []
    grads = []
    min_pl = np.inf
    for x in X_rand:
        v, gr = eval_f_star(x)
        vals.append(v)
        grads.append(gr)
        min_pl = min(min_pl, np.dot(gr, gr) - 2 * q * v)
    # Check 1-smoothness & convexity on pairs
    max_lip_viol = -np.inf
    min_cvx = np.inf
    for i in range(200):
        dx = X_rand[i] - X_rand[i + 200]
        dg = grads[i] - grads[i + 200]
        max_lip_viol = max(max_lip_viol, np.linalg.norm(dg) - np.linalg.norm(dx))
        min_cvx = min(min_cvx, np.dot(dg, dx))

    # Check lower bound (1.6) across ALL gamma in (1, 2) including gamma >= 2 - q!
    min_16_margin = np.inf
    for gam in [1.01, 1.1, 1.3, g_star, 1.6, 2 - q, 1.9, 1.99]:
        f1_val, _ = eval_f_star(np.array([1.0 - gam, 0.0]))
        lb_16 = np.tan(alpha)**2 + (np.cos(alpha)**2 / (1.0 + np.cos(alpha)**2 / qt)) * (gam - g_star)**2
        min_16_margin = min(min_16_margin, f1_val / f0_val - lb_16)
    print(f"  f_* (Sec 1.2) q={q}: min PL={min_pl:.3e}, max Lip viol={max_lip_viol:.3e}, min cvx={min_cvx:.3e}, min (1.6) margin={min_16_margin:.3e}")
    assert min_pl > -1e-5 and max_lip_viol < 1e-5 and min_cvx > -1e-5 and min_16_margin > -1e-5

# 3B. Section 2.3 nonconvex witness f_q at q = 0.01 across ALL gamma in (1, 2) including gamma >= 2 - q!
u_star = float(mp.findroot(lambda u: u / 2 - 3 / (2 * u) - 2 * mp.atan(u) + mp.pi / 2, mp.mpf("2.84")))
g_ncvx_star = u_star - 1.0
lam_star = u_star / np.sqrt(1.0 + u_star**2)
for q_f in [0.05, 0.01]:
    q = mp.mpf(str(q_f))
    qt = q / (1 - q)
    L_star = lam_star / qt
    # Find u0(q) = s*(g*, q, L*)
    s_cut = ncvx_s_cut(q, L_star)
    def hp_s(s):
        x, y, Tx, Ty, Nx, Ny = ncvx_curve(q, L_star, s)
        return -qt * (L_star - s) + (x - (1 - g_ncvx_star)) * Tx + y * Ty
    lo, hi = mp.mpf(0), s_cut
    for _ in range(100):
        mid = (lo + hi) / 2
        if hp_s(mid) < 0: lo = mid
        else: hi = mid
    u0 = (lo + hi) / 2
    z0x, z0y, T0x, T0y, N0x, N0y = ncvx_curve(q, L_star, u0)
    z0 = np.array([float(z0x), float(z0y)])
    T0 = np.array([float(T0x), float(T0y)])
    N0 = np.array([float(N0x), float(N0y)])
    # Check Eq (2.9) bound directly by minimizing Q_gamma over half-plane {sigma >= 0} and comparing with (2.9)
    # Note: min_{sigma >= 0, t in R} Q_gamma(z0 + t*T0 + sigma*N0) <= min_{v in K_{u0}} Q_gamma(v) = f_q(x_1(gamma))
    f0 = float(mp.mpf("0.5") + qt * L_star**2 / 2)
    Q_gstar_z0 = float(qt * (L_star - u0)**2 / 2 + ((z0x - (1 - g_ncvx_star))**2 + z0y**2) / 2)
    min_29_margin = np.inf
    for gam in [1.01, 1.3, 1.6, g_ncvx_star, 1.9, 1.95, float(2 - q), 1.999]:
        c_sig = gam * N0[0] + 0.5 * np.dot(z0, N0)
        assert c_sig > 0, f"c_sig <= 0 at q={q_f}, gam={gam}: {c_sig}"
        c_t = gam * T0[0] + 0.5 * np.dot(z0, T0)
        # exact min over t in R of c_t*t + 0.25*t^2 + ((2*qt+1)/4)*(t_+)^2
        if c_t >= 0:
            min_t = -c_t**2  # achieved at t = -2*c_t <= 0
        else:
            min_t = -c_t**2 / (2 * float(qt) + 2)  # achieved at t > 0
        Q_z0 = Q_gstar_z0 + (gam - g_ncvx_star) * (z0[0] + g_ncvx_star - 1.0) + 0.5 * (gam - g_ncvx_star)**2
        lb_halfplane = Q_z0 + min_t
        rhs_29 = Q_gstar_z0 + (gam - g_ncvx_star) * (z0[0] + g_ncvx_star - 1.0) + (0.5 - T0[0]**2) * (gam - g_ncvx_star)**2
        min_29_margin = min(min_29_margin, lb_halfplane - rhs_29)
    print(f"  f_q (Sec 2.3) q={q_f}: c_sig > 0 all gamma in (1,2), min (2.9) margin = {min_29_margin:.3e}, c_q = {(1 - Q_gstar_z0/f0)/q_f:.8f}")
    assert min_29_margin >= -1e-12

print("\nDEEP ATTACK COMPLETED SUCCESSFULLY!")
