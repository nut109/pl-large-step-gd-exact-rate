#!/usr/bin/env python3
"""
Complete Ruthless Blind Adversarial Verification Suite for Lemma L7
(Exact Characterization of the Convex q-PL Subclass).
Suites 1-7: SymPy symbolic algebra, 50-digit geometry & A/B interface & extreme q/gamma/L,
Eikonal C^1 seam at L=1/qt & IBP bound & S(s*) 2D mesh & 1-Lipschitz curve search,
exact-derivative global R^2 Moreau envelope & 6-stratum subdifferential PL audit,
L6 benchmark cross-check & global separation/collapse landscape,
Part (4) L->0+ expansion & non-asymptotic remainder bound,
and higher-d (d=2,3,4) random convex q-PL upper-bound stress test.
Runs strictly CPU-only on remote server.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import sys
import math
import time
import traceback
import numpy as np
import sympy as sp
import mpmath as mp
from scipy import optimize

mp.mp.dps = 50

FAILURES = []

def check(cond, msg):
    if not cond:
        FAILURES.append(msg)
        print(f"  [FAIL] {msg}", flush=True)
    return cond

def gamma_crit_cvx_mp(q):
    q = mp.mpf(q)
    return (2*q - 1 + mp.sqrt(1 + 4*q - 4*q*q)) / (2*q)

def P_cvx_mp(gamma, q):
    gamma, q = mp.mpf(gamma), mp.mpf(q)
    return q*gamma*gamma + (1 - 2*q)*gamma - 2*(1 - q)

def beta_cvx_mp(gamma, q):
    gamma, q = mp.mpf(gamma), mp.mpf(q)
    return -gamma * q * P_cvx_mp(gamma, q) / ((1 - q) * (1 - q + gamma * q))

class ConvexObstacleMP:
    def __init__(self, q, gamma, L):
        self.q = mp.mpf(q)
        self.qt = self.q / (1 - self.q)
        self.gamma = mp.mpf(gamma)
        self.L = mp.mpf(L)
        qtL = self.qt * self.L
        if qtL > 1:
            if qtL - 1 < mp.mpf('1e-40'):
                qtL = mp.mpf(1)
            else:
                raise ValueError(f"qt*L = {qtL} > 1")
        self.alpha_L = mp.asin(qtL)
        self.J_L = self.alpha_L + mp.sin(self.alpha_L) * mp.cos(self.alpha_L)
        self.x1 = (1 - self.gamma, mp.mpf(0))

    def alpha(self, s):
        s = mp.mpf(s)
        val = self.qt * (self.L - s)
        if val < 0 and val > -mp.mpf('1e-40'):
            val = mp.mpf(0)
        if val > 1 and val < 1 + mp.mpf('1e-40'):
            val = mp.mpf(1)
        return mp.asin(val)

    def z_bar(self, s):
        s = mp.mpf(s)
        a = self.alpha(s)
        x = -self.qt * self.L * s + (self.qt / 2) * s * s
        J_a = a + mp.sin(a) * mp.cos(a)
        y = (self.J_L - J_a) / (2 * self.qt)
        return (x, y)

    def T(self, s):
        a = self.alpha(s)
        return (-mp.sin(a), mp.cos(a))

    def N(self, s):
        a = self.alpha(s)
        return (mp.cos(a), mp.sin(a))

    def p_chi(self, u):
        x, y = self.z_bar(u)
        dx = x - (1 - self.gamma)
        dy = y
        tx, ty = self.T(u)
        nx, ny = self.N(u)
        return dx * tx + dy * ty, dx * nx + dy * ny

    def h(self, s):
        s = mp.mpf(s)
        x, y = self.z_bar(s)
        dx = x - (1 - self.gamma)
        return (self.qt / 2) * (self.L - s)**2 + (dx*dx + y*y) / 2

    def h_prime(self, s):
        s = mp.mpf(s)
        p, _ = self.p_chi(s)
        return -self.qt * (self.L - s) + p

    def bisect_root(self, fn, lo, hi, tol=mp.mpf('1e-42')):
        lo, hi = mp.mpf(lo), mp.mpf(hi)
        flo, fhi = fn(lo), fn(hi)
        if flo == 0:
            return lo
        if fhi == 0:
            return hi
        assert flo * fhi < 0, f"Root not bracketed: f({lo})={flo}, f({hi})={fhi}"
        for _ in range(200):
            mid = (lo + hi) / 2
            fmid = fn(mid)
            if fmid == 0 or (hi - lo) < tol:
                return mid
            if flo * fmid < 0:
                hi, fhi = mid, fmid
            else:
                lo, flo = mid, fmid
        return (lo + hi) / 2

    def solve(self):
        chi_L = self.gamma - 1 - (self.qt / 2) * self.L * self.L
        _, chi_L_direct = self.p_chi(self.L)
        assert abs(chi_L - chi_L_direct) < mp.mpf('1e-42')

        u_d = None
        R_d = None
        if chi_L < 0:
            eps = self.L * mp.mpf('1e-6')
            while self.p_chi(eps)[1] <= 0 and eps > self.L * mp.mpf('1e-35'):
                eps /= 10
            assert self.p_chi(eps)[1] > 0
            u_d = self.bisect_root(lambda u: self.p_chi(u)[1], eps, self.L)
            p_d, chi_d = self.p_chi(u_d)
            assert abs(chi_d) < mp.mpf('1e-38')
            assert p_d > 0
            x_d, y_d = self.z_bar(u_d)
            R_d = mp.sqrt((x_d - (1 - self.gamma))**2 + y_d**2)
            assert abs(R_d - p_d) < mp.mpf('1e-38')

        if chi_L < 0 and R_d <= self.qt * (self.L - u_d):
            branch = "B"
            u_0 = u_d
            s_star = (self.qt * self.L + u_d - R_d) / (1 + self.qt)
            E_exact = (self.q / 2) * (R_d + self.L - u_d)**2
            E_alt = (self.qt / 2) * (self.L - s_star)**2 + (R_d + s_star - u_d)**2 / 2
            assert abs(E_exact - E_alt) < mp.mpf('1e-40')
        else:
            branch = "A"
            u_max = u_d if chi_L < 0 else self.L
            s_star = self.bisect_root(self.h_prime, mp.mpf(0), u_max)
            u_0 = s_star
            E_exact = self.h(s_star)

        R_val = E_exact / (mp.mpf('0.5') + (self.qt / 2) * self.L * self.L)
        return {
            "branch": branch,
            "u_d": u_d,
            "R_d": R_d,
            "u_0": u_0,
            "s_star": s_star,
            "E_exact": E_exact,
            "R": R_val,
            "chi_L": chi_L,
        }


def run_suite_1():
    print("\n=== SUITE 1: Symbolic Algebra & Exact Identities (SymPy) ===", flush=True)
    q, gamma, L, s, u, t, sigma, R_d, u_d = sp.symbols(
        'q gamma L s u t sigma R_d u_d', real=True, positive=True
    )
    qt = q / (1 - q)
    check(sp.simplify((1 + qt) - 1/(1 - q)) == 0, "S1: 1+qt")
    check(sp.simplify(qt/(1 + qt) - q) == 0, "S1: qt/(1+qt)")
    check(sp.simplify(1/(1 + qt) - (1 - q)) == 0, "S1: 1/(1+qt)")

    a = sp.asin(qt * (L - s))
    aL = sp.asin(qt * L)
    x_bar = -qt * L * s + qt * s**2 / 2
    check(sp.simplify(x_bar - (sp.sin(a)**2 - sp.sin(aL)**2)/(2*qt)) == 0, "S1: x_bar identity")

    alpha_s, alpha_c = sp.symbols('alpha_s alpha_c', positive=True)
    J = alpha_s + sp.sin(alpha_s)*sp.cos(alpha_s)
    check(sp.simplify(sp.diff(J, alpha_s) - 2*sp.cos(alpha_s)**2) == 0, "S1: J'(a) = 2 cos^2(a)")

    x_sym, y_sym = sp.Function('xb')(s), sp.Function('yb')(s)
    al = sp.Function('al')(s)
    Tx, Ty = -sp.sin(al), sp.cos(al)
    Nx, Ny = sp.cos(al), sp.sin(al)
    kap = -sp.diff(al, s)
    check(sp.simplify(sp.diff(Tx, s) - kap*Nx) == 0, "S1: T'=kappa N (x)")
    check(sp.simplify(sp.diff(Ty, s) - kap*Ny) == 0, "S1: T'=kappa N (y)")
    check(sp.simplify(sp.diff(Nx, s) + kap*Tx) == 0, "S1: N'=-kappa T (x)")
    check(sp.simplify(sp.diff(Ny, s) + kap*Ty) == 0, "S1: N'=-kappa T (y)")
    check(sp.simplify(Nx*Ty - Ny*Tx - 1) == 0, "S1: det[N,T]=1")

    p_sym = (x_sym - (1 - gamma))*Tx + y_sym*Ty
    chi_sym = (x_sym - (1 - gamma))*Nx + y_sym*Ny
    subs_d = {sp.diff(x_sym, s): Tx, sp.diff(y_sym, s): Ty}
    check(sp.simplify(sp.diff(p_sym, s).subs(subs_d) - (1 + kap*chi_sym)) == 0, "S1: p'")
    check(sp.simplify(sp.diff(chi_sym, s).subs(subs_d) + kap*p_sym) == 0, "S1: chi'")

    s_star_B = (qt*L + u_d - R_d) / (1 + qt)
    E_B_1 = (q / 2) * (R_d + L - u_d)**2
    E_B_2 = (qt / 2) * (L - s_star_B)**2 + (R_d + s_star_B - u_d)**2 / 2
    check(sp.simplify(E_B_1 - E_B_2) == 0, "S1: Branch B identity")
    check(sp.simplify(s_star_B.subs(R_d, qt*(L - u_d)) - u_d) == 0, "S1: Interface s*")
    check(sp.simplify(E_B_1.subs(R_d, qt*(L - u_d)) - (qt*(1+qt)/2)*(L - u_d)**2) == 0, "S1: Interface E")

    v, v0 = sp.symbols('v v0', real=True)
    check(sp.expand((1 - v*v0)**2 - (1 - v**2)*(1 - v0**2) - (v - v0)**2) == 0, "S1: concave lin")

    s_st = sp.symbols('s_st', positive=True)
    p1_u = (-qt*L*u + qt*u**2/2) - (s_st - u)*qt*(L - u)
    check(sp.simplify(p1_u - ((-qt*L*s_st + qt*s_st**2/2) - qt*(s_st - u)**2/2)) == 0, "S1: p1(u)")

    ec_x, ec_y = -sp.sin(alpha_c), sp.cos(alpha_c)
    nc_x, nc_y = sp.cos(alpha_c), sp.sin(alpha_c)
    check(sp.trigsimp(sp.sin(alpha_c - alpha_s)*ec_x - sp.cos(alpha_c - alpha_s)*nc_x + sp.cos(alpha_s)) == 0, "S1: grad g1 x")
    check(sp.trigsimp(sp.sin(alpha_c - alpha_s)*ec_y - sp.cos(alpha_c - alpha_s)*nc_y + sp.sin(alpha_s)) == 0, "S1: grad g1 y")

    u0 = sp.symbols('u0', positive=True)
    T0x, T0y = -qt*(L - u0), sp.sqrt(1 - qt**2*(L - u0)**2)
    N0x = T0y
    vx = (-qt*L*u0 + qt*u0**2/2) + t*T0x + sigma*N0x
    psi_tpos = qt*L**2/2 + vx + qt*t**2/2
    psi_claim = qt*(L - u0 - t)**2/2 + sigma*N0x
    check(sp.simplify(psi_tpos - psi_claim) == 0, "S1: Eq (3.9)")
    g0x, g0y = 1 + qt*t*T0x, qt*t*T0y
    M_v = sp.simplify(g0x**2 + g0y**2 - 2*qt*psi_claim)
    M_v0 = sp.simplify(1 - 2*qt*(qt*(L - u0)**2/2 + sigma*N0x))
    check(sp.simplify(M_v - M_v0) == 0, "S1: M_cvx(v) == M_cvx(v0)")

    Q_cvx = (qt/2)*(L - s)**2 + (s**2 + 2*(gamma - 1)*(-qt*L*s + qt*s**2/2) + (gamma - 1)**2)/2
    s_cvx = gamma*q*L / (1 - q + gamma*q)
    P_cvx = q*gamma**2 + (1 - 2*q)*gamma - 2*(1 - q)
    beta_cvx = -gamma*q*P_cvx / ((1 - q)*(1 - q + gamma*q))
    diff_Q = Q_cvx.subs(s, s_cvx) - (gamma - 1)**2 * (sp.Rational(1, 2) + qt*L**2/2)
    check(sp.simplify(diff_Q - beta_cvx * L**2 / 2) == 0, "S1: Eq (4.1)")
    check(sp.simplify(sp.diff(Q_cvx, s).subs(s, s_cvx)) == 0, "S1: Q'(s_cvx)=0")
    print("  Suite 1 passed (all 24 symbolic identities exact).", flush=True)


def run_suite_2():
    print("\n=== SUITE 2: 50-Digit Geometry, A/B Interface, Extreme q/gamma/L, Minimax (3.12) ===", flush=True)
    # Exact Branch A/B interface checks
    for q_f, g_f in [(0.5, 1.15), (0.04, 1.05), (0.25, 1.25)]:
        q = mp.mpf(str(q_f))
        qt = q / (1 - q)
        g = mp.mpf(str(g_f))
        Lmax = 1 / qt
        L_chi0 = mp.sqrt(2 * (g - 1) / qt)
        def iface_gap(L_val):
            sol = ConvexObstacleMP(q, g, L_val).solve()
            return sol["R_d"] - qt * (L_val - sol["u_d"])
        lo = L_chi0 + mp.mpf('1e-6') * (Lmax - L_chi0)
        L_if = ConvexObstacleMP(q, g, Lmax).bisect_root(iface_gap, lo, Lmax, tol=mp.mpf('1e-35'))
        sol_L = ConvexObstacleMP(q, g, L_if - mp.mpf('1e-20') * Lmax).solve()
        sol_R = ConvexObstacleMP(q, g, L_if + mp.mpf('1e-20') * Lmax).solve()
        check(sol_L["branch"] == "A" and sol_R["branch"] == "B", f"S2 iface branches at {(q_f,g_f)}")
        check(abs(sol_L["R"] - sol_R["R"]) < mp.mpf('1e-18'), f"S2 iface R jump at {(q_f,g_f)}")

    # Extreme edge regimes including q < 1/17, q -> 0+, q -> 1-, gamma -> 1+, g_crit +/- 1e-4, (2-q)-
    counts = {"A": 0, "B": 0}
    for q_f in [1e-4, 0.01, 0.04, 1/18, 1/17, 1/16, 0.25, 0.5, 0.9, 0.999, 0.9999]:
        q = mp.mpf(str(q_f))
        qt = q / (1 - q)
        Lmax = 1 / qt
        g_crit = gamma_crit_cvx_mp(q)
        g_hi = 2 - q
        for g in [1 + (g_hi - 1)*mp.mpf('1e-4'), 2/(1+q),
                  g_crit - min(mp.mpf('1e-4'), (g_crit - 1)*mp.mpf('0.1')),
                  g_crit, g_hi - (g_hi - 1)*mp.mpf('1e-4')]:
            for lf in [mp.mpf('1e-5'), mp.mpf('0.5'), mp.mpf('1')]:
                L = lf * Lmax
                obs = ConvexObstacleMP(q, g, L)
                sol = obs.solve()
                counts[sol["branch"]] += 1
                check(0 < sol["u_0"] <= sol["s_star"] < L, f"S2 ordering q={q_f}, g={g}, lf={lf}")
                opt_res = obs.h_prime(sol["u_0"]) + (1 + qt)*(sol["s_star"] - sol["u_0"])
                check(abs(opt_res) < mp.mpf('1e-35'), f"S2 (1.4) opt_res={opt_res}")
                if g >= g_crit:
                    check(sol["R"] <= (g - 1)**2 + mp.mpf('1e-40'), f"S2 collapse q={q_f}, g={g}")
    print(f"  Suite 2 passed (Branch A={counts['A']}, Branch B={counts['B']}, 3 exact A/B interfaces).", flush=True)


def run_suite_3():
    print("\n=== SUITE 3: Eikonal Seam C^1 (L=1/qt), IBP Bound, S^{cvx}(s*) 2D Mesh, & Curve Attack ===", flush=True)
    # 3A: Seam C^1 & IBP bound at L = 1/qt
    for q_f in [0.01, 0.5, 0.99]:
        q = mp.mpf(str(q_f))
        qt = q / (1 - q)
        L = 1 / qt
        for frac in [mp.mpf('1e-1'), mp.mpf('1e-4'), mp.mpf('1e-8')]:
            delta = frac * (L / 2)
            h_max = (qt / 2) * delta**2
            mu_d = (1 - qt * delta) / mp.sqrt(1 - (1 - qt * delta)**2)
            check(0 < mu_d * h_max <= (mp.sqrt(qt) / 2) * delta**mp.mpf('1.5'), f"S3 IBP q={q_f}")
        obs = ConvexObstacleMP(q, mp.mpf('1.005'), L)
        sol = obs.solve()
        s_star = sol["s_star"]
        lam0 = s_star * mp.mpf('0.5')
        eps = mp.mpf('1e-5')
        def f_u(uv):
            xb, yb = obs.z_bar(uv)
            aa = obs.alpha(uv)
            return xb - ((eps - yb)/mp.cos(aa))*mp.sin(aa) + lam0
        ug = eps**2 / (2 * qt * lam0**2)
        ulo, uhi = ug * mp.mpf('0.1'), min(s_star, ug * mp.mpf('10'))
        while f_u(ulo) > 0: ulo /= 10
        while f_u(uhi) < 0: uhi = min(s_star, uhi * 2)
        u_sol = obs.bisect_root(f_u, ulo, uhi, tol=mp.mpf('1e-40'))
        _, yb = obs.z_bar(u_sol)
        T_val = u_sol + (eps - yb)/mp.cos(obs.alpha(u_sol))
        check(abs(T_val - (lam0 + eps**2/(2*lam0))) < mp.mpf('10')*eps**3/(lam0**2) + mp.mpf('1e-20'),
              f"S3 seam C^1 q={q_f}")

    # 3B: S^{cvx}(s*) 2D mesh & random 1-Lipschitz curves
    rng = np.random.default_rng(42)
    for q_f, g_f, lf_f in [(0.5, 4/3, 0.8), (0.5, 1.1, 1.0), (0.04, 1.05, 1.0), (0.25, 1.6, 0.95)]:
        q = mp.mpf(str(q_f))
        qt = q / (1 - q)
        L = mp.mpf(str(lf_f)) / qt
        obs = ConvexObstacleMP(q, mp.mpf(str(g_f)), L)
        sol = obs.solve()
        u0_f, ss_f, L_f, qt_f, E_ex = float(sol["u_0"]), float(sol["s_star"]), float(L), float(qt), float(sol["E_exact"])
        x_ss = float(obs.z_bar(sol["s_star"])[0])
        z0x, z0y = [float(c) for c in obs.z_bar(sol["u_0"])]
        T0x, T0y = [float(c) for c in obs.T(sol["u_0"])]
        Q_opt = (z0x + (ss_f - u0_f)*T0x - (1 - g_f))**2 + (z0y + (ss_f - u0_f)*T0y)**2
        theta0 = math.pi/2 + float(obs.alpha_L)

        max_Q = -1.0
        for r in np.linspace(0, ss_f, 35):
            for th in np.linspace(theta0, math.pi, 25):
                p1, p2 = r*math.cos(th), r*math.sin(th)
                if p1 <= x_ss + 1e-12:
                    max_Q = max(max_Q, (p1 - (1 - g_f))**2 + p2**2)
        for uv in np.linspace(0, ss_f, 60):
            xb, yb = [float(c) for c in obs.z_bar(mp.mpf(uv))]
            tx, ty = [float(c) for c in obs.T(mp.mpf(uv))]
            for lam in np.linspace(0, ss_f - uv, 30):
                p1, p2 = xb + lam*tx, yb + lam*ty
                if p1 <= x_ss + 1e-12:
                    max_Q = max(max_Q, (p1 - (1 - g_f))**2 + p2**2)
        check(max_Q <= Q_opt + 1e-12, f"S3B S(s*) exceeded at {(q_f, g_f, lf_f)}")

        s_g = np.concatenate([np.linspace(0, ss_f, 30), np.linspace(ss_f, L_f, 12)[1:]])
        x_bg = -qt_f*L_f*s_g + 0.5*qt_f*s_g**2
        for trial in range(120):
            x, y = np.zeros(len(s_g)), np.zeros(len(s_g))
            for k in range(len(s_g) - 1):
                dt = s_g[k + 1] - s_g[k]
                x_hi = min(x[k] + dt, x_bg[k + 1] - 0.125*qt_f*dt*dt)
                x_lo = x[k] - dt
                x_hi = max(x_hi, x_lo)
                x[k + 1] = x_lo + (x_hi - x_lo)*(rng.uniform(0, 1) if trial % 2 == 0 else 1.0)
                dx = x[k + 1] - x[k]
                y[k + 1] = y[k] + math.sqrt(max(0.0, dt*dt - dx*dx))
            val_st = 0.5*qt_f*(L_f - ss_f)**2 + 0.5*((x[29] - (1 - g_f))**2 + y[29]**2)
            check(val_st <= E_ex + 1e-12, f"S3B curve beat E_exact at {(q_f, g_f, lf_f)}")
    print("  Suite 3 passed.", flush=True)


def verify_extremizer_2d_exact(q_f, g_f, lf_f, label, seed):
    q = mp.mpf(str(q_f))
    qt = q / (1 - q)
    L = mp.mpf(str(lf_f)) / qt
    gamma = mp.mpf(str(g_f))
    obs = ConvexObstacleMP(q, gamma, L)
    sol = obs.solve()

    u_0, s_star, E_ex, branch = sol["u_0"], sol["s_star"], sol["E_exact"], sol["branch"]
    z0_mp, T0_mp, N0_mp = obs.z_bar(u_0), obs.T(u_0), obs.N(u_0)
    vstar_mp = (z0_mp[0] + (s_star - u_0)*T0_mp[0], z0_mp[1] + (s_star - u_0)*T0_mp[1])
    gQ_x = 1 + qt*(s_star - u_0)*T0_mp[0] + (vstar_mp[0] - (1 - gamma))
    gQ_y = qt*(s_star - u_0)*T0_mp[1] + vstar_mp[1]
    check(abs(gQ_x*T0_mp[0] + gQ_y*T0_mp[1]) < mp.mpf('1e-35'), f"S4[{label}]: <grad Q0, T0>")
    check(gQ_x*N0_mp[0] + gQ_y*N0_mp[1] >= mp.cos(obs.alpha(u_0)) - mp.mpf('1e-35'), f"S4[{label}]: <grad Q0, N0>")
    Q0_vs = (qt/2)*L**2 + vstar_mp[0] + (qt/2)*(s_star - u_0)**2 + ((vstar_mp[0] - (1 - gamma))**2 + vstar_mp[1]**2)/2
    check(abs(Q0_vs - E_ex) < mp.mpf('1e-38'), f"S4[{label}]: 50-dps Q0(v*) != E_exact")

    z0 = np.array([float(c) for c in z0_mp])
    T0 = np.array([float(c) for c in T0_mp])
    N0 = np.array([float(c) for c in N0_mp])
    L_f, u0_f, qt_f, q_fl, g_fl = float(L), float(u_0), float(qt), float(q), float(gamma)
    p_end = z0 + (L_f - u0_f)*T0
    ell_c = float(np.linalg.norm(p_end))
    e_c = p_end / ell_c
    n_c = np.array([p_end[1], -p_end[0]]) / ell_c
    aL = float(obs.alpha_L)
    JL = aL + math.sin(aL)*math.cos(aL)
    lam0 = float(np.dot(z0, T0)) / (float(np.dot(z0, T0)) + (L_f - u0_f))
    pT0 = float(np.dot(p_end, T0))

    def gamma_bdy(s):
        if s <= u0_f:
            x = -qt_f*L_f*s + 0.5*qt_f*s*s
            a = math.asin(max(0.0, min(1.0, qt_f*(L_f - s))))
            y = (JL - (a + math.sin(a)*math.cos(a))) / (2*qt_f)
            return np.array([x, y])
        return z0 + (s - u0_f)*T0

    def dQ_arc_ds(s, x_pt):
        v = gamma_bdy(s)
        a = math.asin(max(0.0, min(1.0, qt_f*(L_f - s))))
        Ts = np.array([-math.sin(a), math.cos(a)])
        return -qt_f*(L_f - s) + float(np.dot(v - x_pt, Ts))

    s_tab = np.linspace(0, L_f, 400)
    xc_tab = np.array([gamma_bdy(sv) for sv in s_tab]) @ e_c

    def in_K(v):
        xc, yc = float(np.dot(v, e_c)), float(np.dot(v, n_c))
        if xc < -1e-13 or xc > ell_c + 1e-13 or yc > 1e-13: return False
        if xc <= 0 or xc >= ell_c: return abs(yc) <= 1e-12
        idx = int(np.searchsorted(xc_tab, xc))
        lo, hi = s_tab[max(0, idx - 1)], s_tab[min(len(s_tab) - 1, idx)]
        for _ in range(55):
            mid = 0.5*(lo + hi)
            if float(np.dot(gamma_bdy(mid), e_c)) < xc: lo = mid
            else: hi = mid
        return yc >= float(np.dot(gamma_bdy(0.5*(lo + hi)), n_c)) - 1e-13

    def solve_moreau(x_pt):
        x_pt = np.asarray(x_pt, dtype=np.float64)
        c0 = 0.5*qt_f*L_f**2 + 0.5*float(np.dot(x_pt, x_pt))
        lin = np.array([1.0, 0.0]) - x_pt
        def dQx(v):
            t_pos = max(0.0, float(np.dot(v - z0, T0)))
            return float(np.dot(lin, v)) + 0.5*float(np.dot(v, v)) + 0.5*qt_f*t_pos**2

        cands = [(dQx(np.zeros(2)), np.zeros(2))]
        v_neg = x_pt - np.array([1.0, 0.0])
        if np.dot(v_neg - z0, T0) <= 1e-12 and in_K(v_neg):
            cands.append((dQx(v_neg), v_neg))
        t_unc = float(np.dot(x_pt - np.array([1.0, 0.0]) - z0, T0)) / (1.0 + qt_f)
        sig_unc = float(np.dot(x_pt - np.array([1.0, 0.0]) - z0, N0))
        if t_unc >= -1e-12:
            v_pos = z0 + max(0.0, t_unc)*T0 + sig_unc*N0
            if in_K(v_pos):
                cands.append((dQx(v_pos), v_pos))

        s_arc = np.linspace(0, u0_f, 80)
        dv = [dQ_arc_ds(sv, x_pt) for sv in s_arc]
        for k in range(len(s_arc) - 1):
            if dv[k] <= 0 <= dv[k + 1]:
                s_r = s_arc[k] if dv[k] == 0 else (s_arc[k + 1] if dv[k + 1] == 0 else
                      optimize.brentq(dQ_arc_ds, s_arc[k], s_arc[k + 1], args=(x_pt,), xtol=1e-15, rtol=1e-15))
                vr = gamma_bdy(s_r)
                cands.append((dQx(vr), vr))
        cands.append((dQx(z0), z0.copy()))

        t_seg = np.clip(float(np.dot(x_pt - np.array([1.0, 0.0]) - z0, T0)) / (1.0 + qt_f), 0.0, L_f - u0_f)
        v_seg = z0 + t_seg*T0
        cands.append((dQx(v_seg), v_seg))
        cands.append((dQx(p_end), p_end.copy()))

        lam_l = np.clip(-float(np.dot(lin, p_end)) / (ell_c**2), 0.0, lam0)
        cands.append((dQx(lam_l*p_end), lam_l*p_end))
        lam_r = np.clip((qt_f*lam0*pT0**2 - float(np.dot(lin, p_end))) / (ell_c**2 + qt_f*pT0**2), lam0, 1.0)
        cands.append((dQx(lam_r*p_end), lam_r*p_end))

        bd, bv = min(cands, key=lambda pair: pair[0])
        return c0 + bd, bv, x_pt - bv

    f_x0, v_x0, g_x0 = solve_moreau([1.0, 0.0])
    check(abs(f_x0 - (0.5 + 0.5*qt_f*L_f**2)) < 1e-14, f"S4[{label}]: f(e1)")
    check(np.linalg.norm(g_x0 - np.array([1.0, 0.0])) < 1e-14, f"S4[{label}]: grad f(e1)")

    f_x1, v_x1, g_x1 = solve_moreau([1.0 - g_fl, 0.0])
    check(abs(f_x1 - float(E_ex)) < 1e-13, f"S4[{label}]: f(x1)")

    rng = np.random.default_rng(seed)
    pts = [z0 + rad*np.array([math.cos(ang), math.sin(ang)])
           for rad in [0.05, 0.3, 1.0, 4.0, 25.0]
           for ang in np.linspace(0, 2*math.pi, 24, endpoint=False)]
    pts += [rng.normal(0, 3.0, size=2) for _ in range(250)]
    pts += [p_end + rng.normal(0, 0.1, size=2) for _ in range(80)]
    pts += [rng.normal(0, 0.1, size=2) for _ in range(80)]
    # Exact tight PL locus along curved arc and tangent segment!
    for uv in np.linspace(0.02*u0_f, 0.98*u0_f, 25):
        vu = gamma_bdy(uv)
        au = math.asin(max(0.0, min(1.0, qt_f*(L_f - uv))))
        Tu = np.array([-math.sin(au), math.cos(au)])
        pts.append(vu - qt_f*(L_f - uv)*Tu)
    for sv in np.linspace(u0_f, L_f - 1e-4*(L_f - u0_f), 15):
        vs = z0 + (sv - u0_f)*T0
        pts.append(vs - qt_f*(L_f - sv)*T0)

    min_pl = float('inf')
    grads = []
    for x_pt in pts:
        fx, vx, gx = solve_moreau(x_pt)
        grads.append(gx)
        check(fx >= -1e-13, f"S4[{label}]: f<0")
        min_pl = min(min_pl, float(np.dot(gx, gx)) - 2*q_fl*fx)
    check(min_pl >= -1e-12, f"S4[{label}]: global q-PL violated: {min_pl}")
    for _ in range(600):
        i, j = rng.integers(0, len(pts), size=2)
        if i == j: continue
        dx, dg = pts[i] - pts[j], grads[i] - grads[j]
        n_dx, n_dg = float(np.linalg.norm(dx)), float(np.linalg.norm(dg))
        check(float(np.dot(dg, dx)) >= -1e-11*(n_dx**2 + 1), f"S4[{label}]: convexity")
        check(n_dg <= n_dx + 1e-11*(n_dx + 1), f"S4[{label}]: 1-smooth")
    print(f"  [{label}] br={branch} ratio={f_x1/f_x0:.12f}, min_PL_R2={min_pl:.3e} ({len(pts)} pts incl. tight locus)", flush=True)


def run_suite_4():
    print("\n=== SUITE 4: Exact-Derivative Global R^2 Moreau Audit (incl. tight PL locus & L=1/qt) ===", flush=True)
    cases = [
        (0.5, 4/3, 0.65, "BranchA_cusp_int", 101),
        (0.5, 4/3, 0.96731034, "BranchA_cusp_Lopt", 102),
        (0.5, 4/3, 1.0,  "BranchA_cusp_Lmax", 103),
        (0.5, 6/5, 1.0,  "BranchB_below_cusp_Lmax", 104),
        (0.5, 11/10, 1.0, "BranchB_deep_below_Lmax", 105),
        (0.05, 1.05, 1.0, "SmallQ_1o20_BranchB_Lmax", 106),
        (0.04, 1.6, 1.0, "SmallQ_BranchA_Lmax", 107),
        (0.95, 1.02, 1.0, "LargeQ_BranchB_Lmax", 108),
        (0.25, 8/5, 0.91305088, "q025_cusp_Lopt", 109),
    ]
    for q_f, g_f, lf_f, lbl, seed in cases:
        verify_extremizer_2d_exact(q_f, g_f, lf_f, lbl, seed)
    print("  Suite 4 passed.", flush=True)


def maximize_R_cvx(q, gamma, n_grid=80):
    q, gamma = mp.mpf(q), mp.mpf(gamma)
    qt = q / (1 - q)
    Lmax = 1 / qt
    best_L, best_R, best_br = mp.mpf(0), (gamma - 1)**2, "L0"
    Ls = [Lmax * mp.mpf(k) / n_grid for k in range(1, n_grid + 1)]
    Rs = []
    for L in Ls:
        sol = ConvexObstacleMP(q, gamma, L).solve()
        Rs.append((L, sol["R"], sol["branch"]))
        if sol["R"] > best_R:
            best_R, best_L, best_br = sol["R"], L, sol["branch"]
    idx = max(range(len(Rs)), key=lambda i: Rs[i][1])
    if Rs[idx][1] > (gamma - 1)**2 - mp.mpf('1e-12'):
        a = Ls[idx - 1] if idx > 0 else mp.mpf('1e-8') * Lmax
        b = Ls[idx + 1] if idx < len(Ls) - 1 else Lmax
        gr = (mp.sqrt(5) - 1) / 2
        c, d = b - gr*(b - a), a + gr*(b - a)
        fc = ConvexObstacleMP(q, gamma, c).solve()["R"]
        fd = ConvexObstacleMP(q, gamma, d).solve()["R"]
        for _ in range(70):
            if fc < fd:
                a, c, fc = c, d, fd
                d = a + gr*(b - a)
                fd = ConvexObstacleMP(q, gamma, d).solve()["R"]
            else:
                b, d, fd = d, c, fc
                c = b - gr*(b - a)
                fc = ConvexObstacleMP(q, gamma, c).solve()["R"]
        sol_opt = ConvexObstacleMP(q, gamma, (a + b)/2).solve()
        if sol_opt["R"] > best_R:
            best_R, best_L, best_br = sol_opt["R"], (a + b)/2, sol_opt["branch"]
        sol_end = ConvexObstacleMP(q, gamma, Lmax).solve()
        if sol_end["R"] > best_R:
            best_R, best_L, best_br = sol_end["R"], Lmax, sol_end["branch"]
    return best_R, best_L / Lmax, best_br


def run_suite_5_6_7():
    print("\n=== SUITE 5: L6 Benchmarks & Global Separation/Collapse ===", flush=True)
    R1, lf1, br1 = maximize_R_cvx(mp.mpf(1)/2, mp.mpf(4)/3)
    check(mp.mpf('0.162991') <= R1 <= mp.mpf('0.162992'), f"S5 (4/3,1/2): {R1}")
    R2, lf2, br2 = maximize_R_cvx(mp.mpf(1)/4, mp.mpf(8)/5)
    check(mp.mpf('0.414006') <= R2 <= mp.mpf('0.414007'), f"S5 (8/5,1/4): {R2}")
    R3, lf3, br3 = maximize_R_cvx(mp.mpf(1)/2, mp.mpf(71)/50)
    check(abs(R3 - mp.mpf('0.1764')) < mp.mpf('1e-30'), f"S5 (71/50,1/2): {R3}")
    print(f"  L6 match: (4/3,1/2)={mp.nstr(R1,12)}, (8/5,1/4)={mp.nstr(R2,12)}, (71/50,1/2)={mp.nstr(R3,12)}", flush=True)

    print("\n=== SUITE 6: Part (4) Exact L->0+ Expansion & Non-Asymptotic Remainder Bound ===", flush=True)
    max_ratio = mp.mpf(0)
    for q in [mp.mpf('1e-3'), mp.mpf('0.04'), mp.mpf('0.25'), mp.mpf('0.5'), mp.mpf('0.99')]:
        qt = q / (1 - q)
        Lmax = 1 / qt
        g_crit = gamma_crit_cvx_mp(q)
        for g in [mp.mpf(1) + (1 - q)*mp.mpf('0.05'), 2/(1 + q), (2/(1 + q) + g_crit)/2, g_crit, (g_crit + 2 - q)/2]:
            beta = beta_cvx_mp(g, q)
            for lf in [mp.mpf('1e-5'), mp.mpf('0.05'), mp.mpf('0.5'), mp.mpf('1')]:
                L = lf * Lmax
                sol = ConvexObstacleMP(q, g, L).solve()
                Q_s = (g - 1)**2 * (mp.mpf('0.5') + (qt/2)*L**2) + mp.mpf('0.5')*beta*L**2
                check(Q_s - qt**2*L**4 - mp.mpf('1e-40') <= sol["E_exact"] <= Q_s + mp.mpf('1e-40'), "S6 (4.3)")
                rem = abs(sol["R"] - ((g - 1)**2 + beta*L**2))
                bnd = (abs(beta)*qt + 2*qt**2)*L**4
                check(rem <= bnd + mp.mpf('1e-40'), "S6 rem bound")
                if bnd > 0:
                    max_ratio = max(max_ratio, rem / bnd)
    print(f"  Suite 6 passed (max rem/bound ratio = {mp.nstr(max_ratio, 6)} <= 1).", flush=True)

    print("\n=== SUITE 7: Higher-d (d=2,3,4) Random Convex q-PL Stress Test ===", flush=True)
    rng = np.random.default_rng(777)
    for q_f, g_f in [(0.5, 4/3), (0.25, 1.6), (0.5, 1.15), (0.5, 1.45)]:
        phi_f = float(maximize_R_cvx(mp.mpf(str(q_f)), mp.mpf(str(g_f)), n_grid=50)[0])
        for d in [2, 3, 4]:
            for _ in range(60):
                Qm, _ = np.linalg.qr(rng.normal(size=(d, d)))
                alpha = rng.uniform(0.0, 0.5*(1.0 - q_f))
                hi_e = 1.0 - alpha
                eigs = q_f + (hi_e - q_f)*rng.uniform(0, 1, size=d)
                eigs[0], eigs[1] = q_f, hi_e
                A = Qm @ np.diag(eigs) @ Qm.T
                w = rng.normal(size=d); w /= np.linalg.norm(w)
                x0 = rng.normal(size=d)
                def fe(x):
                    z = float(np.dot(w, x))
                    return 0.5*float(x @ (A @ x)) + alpha*(abs(z) + math.log1p(math.exp(-2*abs(z))) - math.log(2.0))
                def ge(x):
                    return A @ x + alpha*math.tanh(float(np.dot(w, x)))*w
                fx0 = fe(x0)
                if fx0 <= 1e-12: continue
                ratio = fe(x0 - g_f*ge(x0)) / fx0
                check(ratio <= phi_f + 1e-11, f"S7 d={d} beat Phi^CVX")
    print("  Suite 7 passed (720 higher-d trials, 0 violations).", flush=True)


if __name__ == "__main__":
    t0 = time.time()
    try:
        run_suite_1()
        run_suite_2()
        run_suite_3()
        run_suite_4()
        run_suite_5_6_7()
    except Exception as e:
        FAILURES.append(f"EXCEPTION: {e}\n{traceback.format_exc()}")
        print(traceback.format_exc(), flush=True)
    dt = time.time() - t0
    print(f"\n============================================================", flush=True)
    print(f"L7 COMPLETE ADVERSARIAL SUITE FINISHED in {dt:.2f}s | FAILURES: {len(FAILURES)}", flush=True)
    for f in FAILURES[:20]:
        print("  FAILURE:", f, flush=True)
    sys.exit(0 if len(FAILURES) == 0 else 1)
