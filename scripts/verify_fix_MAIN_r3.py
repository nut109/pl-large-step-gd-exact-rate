#!/usr/bin/env python3
"""Verify rational-frequency algebraic Type II reduction for m/n = 3/2 (q=2/7) and m/n = 2/1 (q=1/7)."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import mpmath as mp

mp.mp.dps = 50

def cheb_T(k, x):
    if k == 0: return mp.mpf(1)
    if k == 1: return x
    t0, t1 = mp.mpf(1), x
    for _ in range(2, k + 1):
        t0, t1 = t1, 2 * x * t1 - t0
    return t1

def cheb_U(k, x):
    if k == 0: return mp.mpf(1)
    if k == 1: return 2 * x
    u0, u1 = mp.mpf(1), 2 * x
    for _ in range(2, k + 1):
        u0, u1 = u1, 2 * x * u1 - u0
    return u1

for m, n in [(2, 1), (3, 1), (3, 2), (5, 3)]:
    q = mp.mpf(n**2) / (2 * m**2 - n**2)
    qt = q / (1 - q)
    alpha_q = 2 * q / (1 + q)
    omega_q = mp.mpf(m) / n
    assert abs(omega_q - 1 / mp.sqrt(alpha_q)) < mp.mpf('1e-48')

    L = mp.mpf('0.65') / qt
    A = 1 + (qt / 2) * L**2
    c = mp.sqrt(qt * (qt + mp.mpf('0.5')) / A)
    delta = mp.sqrt(alpha_q) * mp.asin(qt * L)
    s_cut = 2 * L * mp.sin(delta / 2)**2 + (mp.sqrt(1 - (c * L)**2) / c) * mp.sin(delta)
    s = mp.mpf('0.55') * s_cut
    tau = L - s
    Rbar = 2 * mp.sqrt(1 + (qt / 2) * s * (2 * L - s))
    Rbar_s = 2 * qt * tau / Rbar
    Ws = mp.sqrt(1 - Rbar_s**2)
    WL = mp.sqrt(1 - (qt * L)**2)

    # Purely algebraic cos(dphi) and root x of T_n(x) = cos(dphi) on [cos(pi/(2*m)), 1]
    cos_dphi = mp.sqrt(1 - (c * L)**2) * mp.sqrt(1 - (c * tau)**2) + (c * L) * (c * tau)
    # Solve T_n(x) = cos_dphi on [cos(pi/(2*m)), 1] strictly increasing in x
    lo = mp.cos(mp.pi / (2 * m))
    hi = mp.mpf(1)
    for _ in range(200):
        mid = (lo + hi) / 2
        if cheb_T(n, mid) < cos_dphi:
            lo = mid
        else:
            hi = mid
    x = (lo + hi) / 2
    y = mp.sqrt(1 - x**2)
    cos_w = cheb_T(m, x)
    sin_w = cheb_U(m - 1, x) * y

    sin_Th = sin_w * WL - cos_w * (qt * L)
    cos_Th = cos_w * WL + sin_w * (qt * L)
    cos_ab = cos_Th * Ws - sin_Th * Rbar_s
    sin_ab = sin_Th * Ws + cos_Th * Rbar_s
    z_alg = (2 - Rbar * cos_ab, Rbar * sin_ab)

    # Transcendental ground truth
    def F_L(t):
        ct = c * t
        return mp.asin(ct) / mp.sqrt(alpha_q) - mp.atan2(mp.sqrt(alpha_q) * ct, mp.sqrt(1 - ct**2))
    ab_tr = F_L(L) - F_L(tau)
    dphi_tr = mp.asin(c * L) - mp.asin(c * tau)
    Th_tr = omega_q * dphi_tr - mp.asin(qt * L)
    z_tr = (2 - Rbar * mp.cos(ab_tr), Rbar * mp.sin(ab_tr))

    err_z = max(abs(z_alg[0] - z_tr[0]), abs(z_alg[1] - z_tr[1]))
    err_T = max(abs(sin_Th - mp.sin(Th_tr)), abs(cos_Th - mp.cos(Th_tr)))
    print(f"omega_q={m}/{n} (q={n**2}/{2*m**2-n**2}): err_z={float(err_z):.2e}, err_T={float(err_T):.2e}")
    assert err_z < mp.mpf('1e-45') and err_T < mp.mpf('1e-45')

print("ALL RATIONAL-FREQUENCY ALGEBRAIC REDUCTIONS VERIFIED TO 45+ DIGITS!")
