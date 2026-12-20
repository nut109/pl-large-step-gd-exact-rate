"""
5-second precision check:
1. At small gamma (0.50, 1.15), (0.50, 1.25), (0.25, 1.30), (0.90, 1.0526):
   Explicitly test lifting v1(t) above the obstacle near t* (with STRICT feasibility v1 >= obs)
   to see if the true optimal curve detaches from the obstacle!
2. Verify exact continuous g_ODE(z) (using continuous minimize_scalar on Phase 1, ZERO M1=600 error!)
   at the worst z points from check_2time_and_continuous_f.py!
"""

import math
import numpy as np
from scipy.optimize import minimize_scalar, brentq
from verify_complete_theorem import ncvx_ode_theta_closed, find_first_turn, opt_ncvx_ode


def test_explicit_lift_cvx(gamma, q, S0):
    qt = q / (1.0 - q)
    f0 = 0.5 + 0.5 * qt * S0 * S0
    N = 400
    ts = np.linspace(0.0, S0, N + 1)
    dt = S0 / N
    obs = qt * S0 * ts - 0.5 * qt * ts ** 2
    u_obs = np.clip(np.diff(obs) / dt, -1.0, 1.0)

    def eval_u(u):
        v1 = np.concatenate([[0.0], np.cumsum(u) * dt])
        v2 = np.concatenate([[0.0], np.cumsum(np.sqrt(np.maximum(0.0, 1.0 - u * u))) * dt])
        E = 0.5 * qt * (S0 - ts) ** 2 + 0.5 * (v1 - (gamma - 1.0)) ** 2 + 0.5 * v2 * v2
        viol = float(np.max(obs - v1))
        return float(np.min(E)) / f0, viol, int(np.argmin(E))

    r0, v0, idx0 = eval_u(u_obs)
    best_r = r0
    best_cfg = None
    # Try simple 2-parameter lift: for t >= t_lift, replace slope u_obs(t) by min(1, u_obs(t) + du)!
    # Notice adding du >= 0 GUARANTEES v1(t) >= obs(t) STRICTLY EVERYWHERE (ZERO violation!)
    for frac in np.linspace(0.0, 0.9, 19):
        k_lift = int(frac * N)
        for u_const in np.linspace(0.0, 1.0, 21):
            u = u_obs.copy()
            u[k_lift:] = np.maximum(u[k_lift:], u_const)
            r, viol, _ = eval_u(u)
            if viol <= 1e-12 and r > best_r:
                best_r = r
                best_cfg = ("floor", frac, u_const)
        for du in np.linspace(0.02, 0.8, 20):
            u = u_obs.copy()
            u[k_lift:] = np.minimum(1.0, u[k_lift:] + du)
            r, viol, _ = eval_u(u)
            if viol <= 1e-12 and r > best_r:
                best_r = r
                best_cfg = ("add", frac, du)
    return r0, best_r, best_r - r0, best_cfg


def test_explicit_lift_ncvx(gamma, q, S0):
    qt = q / (1.0 - q)
    f0 = 0.5 + 0.5 * qt * S0 * S0
    A = 1.0 + 0.5 * qt * S0 * S0
    F_S0 = ncvx_ode_theta_closed(S0, S0, q)
    N = 400
    ts = np.linspace(0.0, S0, N + 1)
    dt = S0 / N
    obs = qt * S0 * ts - 0.5 * qt * ts ** 2

    def polar_v(t):
        s = S0 - t
        R = 2.0 * math.sqrt(max(0.0, A - 0.5 * qt * s * s))
        th = F_S0 - ncvx_ode_theta_closed(s, S0, q)
        return R * math.cos(th) - 2.0, R * math.sin(th)

    t_turn = find_first_turn(polar_v, S0, qt)
    v1_t, v2_t = polar_v(t_turn)
    v1_ode = np.zeros(N + 1)
    for i, t in enumerate(ts):
        v1_ode[i] = polar_v(t)[0] if t <= t_turn else v1_t
    u_ode = np.clip(np.diff(v1_ode) / dt, -1.0, 1.0)

    def eval_u(u):
        v1 = np.concatenate([[0.0], np.cumsum(u) * dt])
        v2 = np.concatenate([[0.0], np.cumsum(np.sqrt(np.maximum(0.0, 1.0 - u * u))) * dt])
        E = 0.5 * qt * (S0 - ts) ** 2 + 0.5 * (v1 - (gamma - 1.0)) ** 2 + 0.5 * v2 * v2
        viol = float(np.max(obs - (v1 + 0.25 * (v1 * v1 + v2 * v2))))
        return float(np.min(E)) / f0, viol

    r0, _ = eval_u(u_ode)
    best_r = r0
    best_cfg = None
    for frac in np.linspace(0.0, 0.9, 19):
        k_lift = int(frac * N)
        for u_const in np.linspace(0.0, 1.0, 21):
            u = u_ode.copy()
            u[k_lift:] = np.maximum(u[k_lift:], u_const)
            r, viol = eval_u(u)
            if viol <= 1e-10 and r > best_r:
                best_r = r
                best_cfg = ("floor", frac, u_const)
    return r0, best_r, best_r - r0, best_cfg


def verify_exact_continuous_g_ode_at_point(q, S0, z_pt):
    qt = q / (1.0 - q)
    A = 1.0 + 0.5 * qt * S0 * S0
    F_S0 = ncvx_ode_theta_closed(S0, S0, q)

    def polar_v(t):
        s = S0 - t
        R = 2.0 * math.sqrt(max(0.0, A - 0.5 * qt * s * s))
        th = F_S0 - ncvx_ode_theta_closed(s, S0, q)
        return R * math.cos(th) - 2.0, R * math.sin(th)

    t_turn = find_first_turn(polar_v, S0, qt)
    s_turn = S0 - t_turn
    v1_t, v2_t = polar_v(t_turn)
    u0x, u0y = v1_t, v2_t + s_turn

    zx, zy = z_pt
    s2 = min(s_turn, max(0.0, zy / (1.0 + 2.0 * qt)))
    g2 = 0.25 * zx * zx + 0.25 * (zy - s2) ** 2 + 0.5 * qt * s2 ** 2
    gg2 = np.array([0.5 * zx, 0.5 * (zy - s2)])

    def phi1(s):
        v1, v2 = polar_v(S0 - s)
        ux, uy = u0x - v1, u0y - v2
        return 0.25 * ((zx - ux) ** 2 + (zy - uy) ** 2) + 0.5 * qt * s * s

    ss = np.linspace(s_turn, S0, 401)
    idx = int(np.argmin([phi1(s) for s in ss]))
    res = minimize_scalar(phi1, bounds=(ss[max(0, idx - 2)], ss[min(len(ss) - 1, idx + 2)]), method="bounded", options={"xatol": 1e-14})
    s1 = res.x
    g1 = res.fun
    v1, v2 = polar_v(S0 - s1)
    gg1 = np.array([0.5 * (zx - (u0x - v1)), 0.5 * (zy - (u0y - v2))])

    if g2 <= g1:
        r = float(np.dot(gg2, gg2)) / (2.0 * g2)
        src = f"Phase2(s={s2:.6f})"
    else:
        r = float(np.dot(gg1, gg1)) / (2.0 * g1)
        src = f"Phase1(s={s1:.6f})"
    return r / (1.0 - r), src, g2 - g1


def main():
    print("=== 1. EXPLICIT STRICTLY-FEASIBLE LIFT TEST AT SMALL GAMMA ===")
    for q, gamma in [(0.50, 1.15), (0.50, 1.25), (0.50, 4.0 / 3.0), (0.25, 1.30), (0.25, 1.60), (0.90, 20.0 / 19.0)]:
        qt = q / (1.0 - q)
        _, S0_n, _, _ = opt_ncvx_ode(gamma, q)
        r0c, rbc, gc, cfgc = test_explicit_lift_cvx(gamma, q, 1.0 / qt if gamma < 2.0 / (1.0 + q) else S0_n)
        r0n, rbn, gn, cfgn = test_explicit_lift_ncvx(gamma, q, S0_n)
        print(f"  q={q:.2f}, g={gamma:.4f}: CVX r0={r0c:.6f} -> {rbc:.6f} (gain={gc:+.6f}, {cfgc}) | NCVX r0={r0n:.6f} -> {rbn:.6f} (gain={gn:+.6f}, {cfgn})")

    print("\n=== 2. EXACT CONTINUOUS (ZERO-DISCRETIZATION) CHECK AT WORST z POINTS ===")
    for q, S0, wz in [
        (0.50, 0.978, [0.0225, 0.912]),
        (0.25, 2.775, [0.0594, 2.7106]),
        (0.70, 0.425, [0.0176, 0.5]),
        (0.50, 0.799, [0.0, 0.7383]),
        (0.50, 1.000, [0.0465, 1.0178]),
    ]:
        qc, src, diff = verify_exact_continuous_g_ode_at_point(q, S0, wz)
        print(f"  q={q:.2f}, S0={S0:.3f}, z={wz}: EXACT continuous q = {qc:.12f} (margin={qc - q:+.3e}, {src}, g2-g1={diff:+.3e})")


if __name__ == "__main__":
    main()
