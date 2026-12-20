import numpy as np

def test_twisted_wide():
    q = 0.5
    gamma = 1.2

    # 1. Global C^inf rational function t(u) = beta * (1 - u) / (u + d)
    print("=== Test 1A: Global C^inf rational twisted quadratic ===")
    best_rat = (0.0, None)
    ang = np.linspace(0, 2*np.pi, 180, endpoint=False)
    ca = np.cos(ang)[None, :]
    sa = np.sin(ang)[None, :]
    us = np.concatenate([np.linspace(0.0, 0.2, 100), np.geomspace(0.2, 100.0, 400)])

    for c1 in np.linspace(0.505, 0.56, 12):
        for c2 in np.linspace(0.75, 0.98, 12):
            a = 0.5 * (c1 + c2)
            b = 0.5 * (c2 - c1)
            r1 = 1.0 - gamma * c1
            u1 = r1 * r1
            for d in [0.05, 0.1, 0.2, 0.3, 0.5, 1.0]:
                for beta in np.linspace(0.2, 2.5, 24):
                    t1 = beta * (1.0 - u1) / (u1 + d)
                    sin2a = t1 * t1 / (1.0 + t1 * t1)
                    ratio = r1 * r1 * (1.0 + ((c2 - c1) / c1) * sin2a)
                    if ratio <= max(0.16, best_rat[0]):
                        continue
                    t = beta * (1.0 - us) / (us + d)
                    # dt/du = -beta*(1 + d) / (u + d)^2
                    # d2t/du2 = 2*beta*(1 + d) / (u + d)^3
                    dt = -beta * (1.0 + d) / ((us + d) ** 2)
                    d2t = 2.0 * beta * (1.0 + d) / ((us + d) ** 3)
                    denom = 1.0 + t * t
                    w = 2.0 * us * dt / denom
                    dw_du = 2.0 * (dt + us * d2t) / denom - 4.0 * us * t * (dt ** 2) / (denom ** 2)
                    z = 2.0 * us * dw_du - w
                    w_ = w[:, None]
                    z_ = z[:, None]
                    pl = (a - b*ca - b*w_*sa)**2 + (b*sa)**2 - q*(a - b*ca)
                    min_pl = pl.min()
                    if min_pl < 1e-4:
                        continue
                    Hrr = a - b*(1.0 - 2.0*w_*w_)*ca - b*(4.0*w_ + z_)*sa
                    Hrt = b*(sa - 2.0*w_*ca)
                    Htt = a + b*ca - b*w_*sa
                    tr = Hrr + Htt
                    diff = Hrr - Htt
                    rad = np.sqrt(0.25 * diff * diff + Hrt * Hrt)
                    lmax = (0.5 * tr + rad).max()
                    lmin = (0.5 * tr - rad).min()
                    if lmax <= 0.999 and lmin >= -0.999:
                        best_rat = (ratio, (c1, c2, d, beta, min_pl, lmax, lmin))
    print("  Best global C^inf rational:", best_rat)

    # 2. C^3 polynomial ramp in u on [u_in, u_out] with u_in < u1 < 1 < u_out
    # Wait: even simpler! C^3 ramp in s = (u_out - u)/(u_out - u_in), shifted so t(1) = 0!
    print("=== Test 1B: C^3 polynomial ramp twisted quadratic ===")
    best_ramp = (0.0, None)
    for c1 in np.linspace(0.505, 0.56, 12):
        for c2 in np.linspace(0.75, 0.98, 12):
            a = 0.5 * (c1 + c2)
            b = 0.5 * (c2 - c1)
            r1 = 1.0 - gamma * c1
            u1 = r1 * r1
            for u_in, u_out in [(0.0, 4.0), (0.01, 5.0), (0.02, 3.0), (0.0, 2.5), (0.05, 4.0)]:
                s1 = (u_out - u1) / (u_out - u_in)
                s0 = (u_out - 1.0) / (u_out - u_in)
                def p_ramp(s):
                    return 35*s**4 - 84*s**5 + 70*s**6 - 20*s**7
                p1 = p_ramp(s1)
                p0 = p_ramp(s0)
                for amp in np.linspace(0.3, 3.0, 28):
                    t1 = amp * (p1 - p0)
                    sin2a = t1 * t1 / (1.0 + t1 * t1)
                    ratio = r1 * r1 * (1.0 + ((c2 - c1) / c1) * sin2a)
                    if ratio <= max(0.16, best_ramp[0]):
                        continue
                    u_g = np.linspace(u_in, u_out, 300)
                    s = (u_out - u_g) / (u_out - u_in)
                    ds_du = -1.0 / (u_out - u_in)
                    p = 35*s**4 - 84*s**5 + 70*s**6 - 20*s**7
                    dp = 140*s**3 - 420*s**4 + 420*s**5 - 140*s**6
                    ddp = 420*s**2 - 1680*s**3 + 2100*s**4 - 840*s**5
                    t = amp * (p - p0)
                    dt = amp * dp * ds_du
                    d2t = amp * ddp * (ds_du ** 2)
                    denom = 1.0 + t * t
                    w = 2.0 * u_g * dt / denom
                    dw_du = 2.0 * (dt + u_g * d2t) / denom - 4.0 * u_g * t * (dt ** 2) / (denom ** 2)
                    z = 2.0 * u_g * dw_du - w
                    w_ = w[:, None]
                    z_ = z[:, None]
                    pl = (a - b*ca - b*w_*sa)**2 + (b*sa)**2 - q*(a - b*ca)
                    min_pl = pl.min()
                    if min_pl < 1e-4:
                        continue
                    Hrr = a - b*(1.0 - 2.0*w_*w_)*ca - b*(4.0*w_ + z_)*sa
                    Hrt = b*(sa - 2.0*w_*ca)
                    Htt = a + b*ca - b*w_*sa
                    tr = Hrr + Htt
                    diff = Hrr - Htt
                    rad = np.sqrt(0.25 * diff * diff + Hrt * Hrt)
                    lmax = (0.5 * tr + rad).max()
                    lmin = (0.5 * tr - rad).min()
                    if lmax <= 0.999 and lmin >= -0.999:
                        best_ramp = (ratio, (c1, c2, u_in, u_out, amp, min_pl, lmax, lmin))
    print("  Best C^3 polynomial ramp:", best_ramp)

    # Also double-check polar Hessian formula against Cartesian FD on a random sample!
    c1, c2, d, beta = 0.52, 0.90, 0.2, 1.0
    a, b = 0.5*(c1+c2), 0.5*(c2-c1)
    def f_cart(x, y):
        u = x*x + y*y
        t = beta * (1.0 - u) / (u + d)
        C = (1.0 - t*t) / (1.0 + t*t)
        S = 2.0 * t / (1.0 + t*t)
        return 0.5 * a * u - 0.5 * b * (C * (x*x - y*y) + 2.0 * S * x * y)
    x, y = 0.5, 0.3
    u = x*x + y*y
    h = 1e-6
    fx = (f_cart(x+h, y) - f_cart(x-h, y)) / (2*h)
    fy = (f_cart(x, y+h) - f_cart(x, y-h)) / (2*h)
    fxx = (f_cart(x+h, y) - 2*f_cart(x, y) + f_cart(x-h, y)) / (h*h)
    fyy = (f_cart(x, y+h) - 2*f_cart(x, y) + f_cart(x, y-h)) / (h*h)
    fxy = (f_cart(x+h, y+h) - f_cart(x+h, y-h) - f_cart(x-h, y+h) + f_cart(x-h, y-h)) / (4*h*h)
    eigs_fd = np.linalg.eigvalsh([[fxx, fxy], [fxy, fyy]])
    # Polar formula at same (x, y)
    th = np.arctan2(y, x)
    t = beta * (1.0 - u) / (u + d)
    dt = -beta * (1.0 + d) / ((u + d) ** 2)
    d2t = 2.0 * beta * (1.0 + d) / ((u + d) ** 3)
    denom = 1.0 + t * t
    alpha = np.arctan(t)
    w = 2.0 * u * dt / denom
    dw_du = 2.0 * (dt + u * d2t) / denom - 4.0 * u * t * (dt ** 2) / (denom ** 2)
    z = 2.0 * u * dw_du - w
    psi = th - alpha
    cp, sp = np.cos(2*psi), np.sin(2*psi)
    Hrr = a - b*(1.0 - 2.0*w*w)*cp - b*(4.0*w + z)*sp
    Hrt = b*(sp - 2.0*w*cp)
    Htt = a + b*cp - b*w*sp
    eigs_pol = np.linalg.eigvalsh([[Hrr, Hrt], [Hrt, Htt]])
    pl_fd = fx*fx + fy*fy - f_cart(x, y)
    pl_pol = u * ((a - b*cp - b*w*sp)**2 + (b*sp)**2 - 0.5*(a - b*cp))
    print(f"FD vs Polar check: eigs_fd={eigs_fd}, eigs_pol={eigs_pol}, pl_fd={pl_fd:.10f}, pl_pol={pl_pol:.10f}")

test_twisted_wide()
