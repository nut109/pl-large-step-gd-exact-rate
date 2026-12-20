#!/usr/bin/env python3
"""Diagnostic script to inspect the exact failure cases from attack_L5_c1_r1.py."""
import mpmath as mp

mp.mp.dps = 60

def inspect_case(q_str, g_str, L_str):
    q_val = mp.mpf(q_str)
    g_val = mp.mpf(g_str)
    L_val = mp.mpf(L_str)
    qt_v = q_val / (1 - q_val)
    A_v = 1 + qt_v * L_val**2 / 2
    alpha_v = 2 * q_val / (1 + q_val)
    c_v = mp.sqrt(qt_v * (qt_v + mp.mpf("0.5")) / A_v)

    def R_bar(sv):
        tau = L_val - sv
        return 2 * mp.sqrt(A_v - qt_v * tau**2 / 2)

    def F_only(tau):
        return mp.asin(c_v * tau) / mp.sqrt(alpha_v)

    def beta_ang(tau):
        ct = c_v * tau
        return mp.atan(mp.sqrt(alpha_v) * ct / mp.sqrt(1 - ct**2))

    def F_angle(tau):
        return F_only(tau) - beta_ang(tau)

    FL = F_angle(L_val)

    def theta(sv):
        return FL - F_angle(L_val - sv)

    def z_bar(sv):
        R = R_bar(sv)
        th = theta(sv)
        return (2 - R * mp.cos(th), R * mp.sin(th))

    def TN(sv):
        tau = L_val - sv
        Th = FL - F_only(tau)
        return (mp.sin(Th), mp.cos(Th)), (mp.cos(Th), -mp.sin(Th))

    # Verify TN matches numerical derivative of z_bar!
    s_test = L_val / 3
    eps = mp.mpf("1e-20")
    z1 = z_bar(s_test - eps)
    z2 = z_bar(s_test + eps)
    dz = ((z2[0] - z1[0]) / (2 * eps), (z2[1] - z1[1]) / (2 * eps))
    T_test, N_test = TN(s_test)
    print(f"\n=== Case q={q_str}, g={g_str}, L={L_str} ===")
    print("  dz - T =", float(dz[0] - T_test[0]), float(dz[1] - T_test[1]))

    def h_on(sv):
        zx, zy = z_bar(sv)
        return qt_v * (L_val - sv) ** 2 / 2 + ((zx + g_val - 1) ** 2 + zy**2) / 2

    def h_on_prime(sv):
        zx, zy = z_bar(sv)
        T, _ = TN(sv)
        return -qt_v * (L_val - sv) + (zx + g_val - 1) * T[0] + zy * T[1]

    def detach_fn(sv):
        zx, zy = z_bar(sv)
        _, N = TN(sv)
        return (zx + g_val - 1) * N[0] + zy * N[1]

    print(f"  detach(0)={float(detach_fn(0)):.6e}, detach(L)={float(detach_fn(L_val)):.6e}")
    print(f"  h'(0)={float(h_on_prime(0)):.6e}, h'(L)={float(h_on_prime(L_val)):.6e}")

    u0 = mp.findroot(detach_fn, (mp.mpf(0), L_val), solver="anderson")
    s_min = mp.findroot(h_on_prime, (mp.mpf(0), L_val), solver="anderson")
    print(f"  u0 (detach root) = {float(u0):.8f}, s_min (h' root) = {float(s_min):.8f}, L = {float(L_val):.8f}")
    print(f"  h_on'(u0) = {float(h_on_prime(u0)):.6e}")

    zx0, zy0 = z_bar(u0)
    T0, _ = TN(u0)
    r_raw = (qt_v * (L_val - u0) - ((zx0 + g_val - 1) * T0[0] + zy0 * T0[1])) / (1 + qt_v)
    r_star = max(mp.mpf(0), min(L_val - u0, r_raw))
    px = zx0 + r_star * T0[0]
    py = zy0 + r_star * T0[1]
    E_tan = qt_v * (L_val - u0 - r_star) ** 2 / 2 + ((px + g_val - 1) ** 2 + py**2) / 2
    min_h_on = h_on(s_min)

    # Check whether the tangent ray point p(u0 + r_star) actually satisfies ||p - 2 e1|| >= R_bar(u0 + r_star)!
    s_pt = u0 + r_star
    dist_sphere = mp.sqrt((px - 2) ** 2 + py**2)
    R_req = R_bar(s_pt)
    print(f"  r_raw={float(r_raw):.8f}, r_star={float(r_star):.8f}, s_pt={float(s_pt):.8f}")
    print(f"  At s_pt: ||p - 2e1|| = {float(dist_sphere):.10f}, R_bar(s_pt) = {float(R_req):.10f}, diff = {float(dist_sphere - R_req):.6e}")
    print(f"  ||p|| = {float(mp.sqrt(px**2 + py**2)):.10f} vs s_pt = {float(s_pt):.10f}")

    P_n = (1 + q_val) * g_val**2 - (1 + q_val) * g_val - 2 * (1 - q_val)
    beta_v = -g_val * q_val * P_n / ((1 - q_val) * ((1 + q_val) * g_val + 1 - q_val))
    f0_v = (1 + qt_v * L_val**2) / 2
    Q_s = (g_val - 1) ** 2 * f0_v + beta_v * L_val**2 / 2
    print(f"  min_h_on = {float(min_h_on):.12f}")
    print(f"  E_tan    = {float(E_tan):.12f}")
    print(f"  Q_s      = {float(Q_s):.12f}")
    print(f"  E_tan - Q_s = {float(E_tan - Q_s):.6e}")
    print(f"  min_h_on - Q_s = {float(min_h_on - Q_s):.6e}")


inspect_case("0.2", "1.0066666666666667", "0.3153244398505363")
inspect_case("0.5", "1.478713553878169", "0.99")
inspect_case("0.0001", "1.00999800019998", "0.7853981633974483")
