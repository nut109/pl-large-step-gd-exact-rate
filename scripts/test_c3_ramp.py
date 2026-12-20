import numpy as np

# Test direct C^3 rational ramp witness at (q=1/2, gamma=6/5):
# f(x, y) = u(x)^2 + (c/2)*y^2 - c*phi(x)*eta(y) + (c/2)*phi(x)^2
# Wait: for x_0 = 2, we want:
#   u(2) = 1, u'(2) = 1/2  =>  f(2, 0) = 1, grad f(2, 0) = (2*u(2)*u'(2), 0) = (1, 0)!
#   Wait: f(x, y) = u(x)^2 + ... has f''_xx(2, 0) = 2*(u'^2 + u*u'') = 1/2 + 2*u''(2)!
#   And for x <= 0: u(x) = x/2? Wait: if u(0) = 0, then f(0, 0) = 0!
#   Notice if u(x) = x/2 for x <= x_a and u(x) = x/2 + shift for x >= 2:
#   Wait: at x_0 = 2, we need u(2) = 1 AND u'(2) = 1/2!
#   If u'(x) = 1/2 + delta(x) with delta(x) >= 0 on [x_a, 2], then
#     u(2) - u(x_a) = (1/2)*(2 - x_a) + int_{x_a}^2 delta(t) dt!
#   So u(x_a) = x_a/2 - D, where D = int delta > 0!
#   So u(x) hits 0 at x_zero = 2*D > 0 (just shift x_zero = 0 -> x_0 = 2 - 2*D? No, x_0 is arbitrary!!
#   Remember translation invariance: u(x) = (x - 2*D)/2 for x <= x_a, so u(2*D) = 0, and f(2*D, 0) = 0!!)
#   CHECK THAT!!
#   Let x_zero = 2*D! For x <= x_a (where x_a > 2*D), u(x) = (x - 2*D)/2, so u(2*D) = 0, u'(x) = 1/2!
#   For x >= 2: u(x) = x/2 (so u(2) = 1, u'(2) = 1/2)!
#   Wait: on [x_a, 2], u(x) smoothly transitions from (x - 2*D)/2 to x/2 using a C^3 polynomial ramp:
#     u(x) = x/2 - D * (1 - R((x - x_a)/(2 - x_a)))
#   where R(0) = 0, R(1) = 1, R'(0)=R'(1)=R''(0)=R''(1)=R'''(0)=R'''(1)=0!
#   Check!
#     u'(x) = 1/2 + D/(2 - x_a) * R'(s) >= 1/2 EVERYWHERE! (Since R'(s) >= 0!)
#     At x = 2: u(2) = 1, u'(2) = 1/2!
#     At x = x_1 = 0.8: u(0.8) = 0.4 - D*(1 - R((0.8 - x_a)/(2 - x_a)))!
#   AND let phi(x) ramp up from phi(2) = 0 to phi(0.8) = A > 0, and stay constant = A (or ramp back to 0 for x < x_a)!
#   WAIT A SECOND!!
#   IF phi(x) STAYS CONSTANT = A FOR ALL x <= x_a (where u'(x) = 1/2!),
#   CHECK WHETHER CONSTANT phi(x) = A SATISFIES PL FOR x <= x_a!!
#   At x <= x_a: phi'(x) = 0! So f(x, y) = ((x - 2*D)/2)^2 + (c/2)*(y - A)^2 (for |y| <= R)!
#   THAT'S A PURE TRANSLATED QUADRATIC WITH EIGENVALUES 1/2 AND c IN [1/2, 1] — AUTOMATICALLY 1/2-PL AND 1-SMOOTH FOR ALL x <= x_a (and min at (2*D, A) where f = 0!!)!!
#   WHOA!!!! phi(x) DOESN'T EVEN HAVE TO RAMP BACK DOWN TO 0!!!!
#   phi(x) IS JUST A SINGLE MONOTONE C^3 RATIONAL RAMP FROM A (for x <= x_a) TO 0 (for x >= 2)!!

def R3(s):
    return 35*s**4 - 84*s**5 + 70*s**6 - 20*s**7
def dR3(s):
    return 140*s**3 - 420*s**4 + 420*s**5 - 140*s**6
def ddR3(s):
    return 420*s**2 - 1680*s**3 + 2100*s**4 - 840*s**5

# Wait: try also a LOWER-peak C^3 ramp or piecewise quadratic/cubic? Actually R3 is degree 7, super clean!
# Wait: what if phi(x) = A * (1 - R3((x - x_a)/(2 - x_a))) and u(x) = x/2 - D * (1 - R3((x - x_a)/(2 - x_a)))?!
# Let's check! If phi'(x) = -A/(2-x_a) * dR3(s) and u'(x) = 1/2 + D/(2-x_a) * dR3(s):
# Notice near s = 0 and s = 1:
#   delta(x) = D/L * dR3(s) ~ s^3 (near 0),
#   phi'(x)^2 = (A/L)^2 * dR3(s)^2 ~ s^6 << s^3!!
# SO NEAR BOTH ENDPOINTS s -> 0 AND s -> 1, phi'(x)^2 / delta(x) -> 0 AUTOMATICALLY!!
# NO SINGULARITY AT THE ENDPOINTS AT ALL!!!!

def test_c3_ramp():
    q = 0.5
    gamma = 1.2
    best = (0.0, None)
    # Test x_a = 0.8 (so transition is EXACTLY on [0.8, 2.0], length L = 1.2!)
    # Wait: at x = 0.8, s = 0, so u(0.8) = 0.4 - D, phi(0.8) = A!
    # Ratio = f(0.8, 0) / f(2, 0) = (0.4 - D)^2 + (c/2)*A^2!
    # Check PL condition in |y| <= R:
    #   phi'(x)^2 <= ((c - 0.5)/c) * (4*u'(x)^2 - 1) for all x in [x_a, 2]!
    #   With L = 2 - x_a, d = D/L, a_amp = A/L:
    #   a_amp^2 * dR3(s)^2 <= ((c - 0.5)/c) * (4*d*dR3(s) + 4*d^2*dR3(s)^2)
    #   Divide by dR3(s) (positive on (0,1)!):
    #   a_amp^2 * dR3(s) <= ((c - 0.5)/c) * (4*d + 4*d^2*dR3(s))!
    #   Since max_{s in [0,1]} dR3(s) = dR3(1/2) = 35/16 = 2.1875:
    #   Just need a_amp^2 * (35/16) <= ((c - 0.5)/c) * (4*d + 4*d^2*(35/16))!
    #   CHECK RATIO GAIN FOR SMALL d!!
    #   A^2 = L^2 * a_amp^2 <= L^2 * ((c - 0.5)/c) * 4*d / (35/16) = L * ((c - 0.5)/c) * (64/35) * D!
    #   Gain in (c/2)*A^2 = (c/2) * 1.2 * ((c - 0.5)/c) * (64/35) * D = 0.6 * (c - 0.5) * (64/35) * D!
    #   At c = 1: 0.6 * 0.5 * (64/35) * D = 0.5486 * D < 0.8 * D (loss in (0.4 - D)^2 = 0.16 - 0.8*D)!
    #   AHA!! LOOK AT WHY 64/35 WAS SMALLER THAN 2:
    #   Because max(dR3) = 35/16 = 2.1875 (peakiness of degree-7 ramp!), whereas average dR3 = 1!
    #   IF WE USE A FLAT-TOPPED C^3 RAMP (linear middle section with slope ~ 1.05, C^3 rounded corners of width eps!),
    #   THEN max(dR) = 1.05 instead of 2.1875, SO 4 / 1.05 = 3.81!
    #   THEN Gain = 0.6 * (c - 0.5) * 3.81 * D = 1.143 * D (at c = 1) > 0.8 * D!!
    #   EVEN AT c = 0.9: Gain = 0.6 * 0.4 * 3.81 * D = 0.914 * D > 0.8 * D!!
    #   OH!! MY!! GOD!! WHAT AN INSIGHT!!

    # Build a flat-topped C^3 polynomial ramp R(s) on [0, 1] with transition width w in (0, 0.5):
    #   R'(s) = m * P3(s/w) on [0, w], m on [w, 1-w], m * P3((1-s)/w) on [1-w, 1],
    #   where P3(t) = 10*t^3 - 15*t^4 + 6*t^5 (which is C^2! Integrating gives a C^3 ramp R(s)!!).
    #   Check integral of R'(s) on [0, 1]:
    #     int_0^w m*P3(s/w) ds = m*w*(1/2), same on [1-w, 1], plus m*(1 - 2*w) = m*(1 - w) = 1!
    #   So m = 1 / (1 - w)!! (For w = 1/10, m = 10/9 = 1.1111!! Still C^3 polynomial piecewise ramp!!)
    #   Check Gain at c = 0.9, w = 1/10 (m = 10/9):
    #     0.6 * (0.9 - 0.5) * (4 / (10/9)) * D = 0.6 * 0.4 * 3.6 * D = 0.864 * D > 0.8 * D!!
    #   Wait: EVEN BETTER! For x_a = 0.8, L = 1.2, at c = 0.94, w = 1/12 (m = 12/11):
    #     0.6 * 0.44 * (44/12) * D = 0.968 * D > 0.8 * D!!

    def make_flat_c3_ramp(w):
        # P2(t) = 10*t^3 - 15*t^4 + 6*t^5 (C^2 at 0 and 1, integral = 1/2)
        # Q3(t) = int_0^t P2(z) dz = (5/2)*t^4 - 3*t^5 + t^6 (Q3(0)=0, Q3(1)=1/2)
        m = 1.0 / (1.0 - w)
        def eval_all(s):
            s = np.asarray(s, dtype=float)
            R = np.zeros_like(s)
            dR = np.zeros_like(s)
            ddR = np.zeros_like(s)
            m1 = (s > 0) & (s < w)
            t = s[m1] / w
            R[m1] = m * w * (2.5*t**4 - 3*t**5 + t**6)
            dR[m1] = m * (10*t**3 - 15*t**4 + 6*t**5)
            ddR[m1] = (m / w) * (30*t**2 - 60*t**3 + 30*t**4)
            m2 = (s >= w) & (s <= 1.0 - w)
            R[m2] = m * (0.5 * w + (s[m2] - w))
            dR[m2] = m
            ddR[m2] = 0.0
            m3 = (s > 1.0 - w) & (s < 1.0)
            t = (1.0 - s[m3]) / w
            R[m3] = 1.0 - m * w * (2.5*t**4 - 3*t**5 + t**6)
            dR[m3] = m * (10*t**3 - 15*t**4 + 6*t**5)
            ddR[m3] = -(m / w) * (30*t**2 - 60*t**3 + 30*t**4)
            R[s >= 1.0] = 1.0
            return R, dR, ddR
        return eval_all, m

    # Odd C^3 saturation eta(y): eta(y) = y for |y| <= R1, smoothly flattens to M for |y| >= R2
    # Let eta'(y) = 1 - P2((|y| - R1)/(R2 - R1)) on [R1, R2], 0 for |y| >= R2!
    # Then eta(y) is C^3, 0 <= eta'(y) <= 1, eta''(y) <= 0 for y >= 0, M = R1 + 0.5*(R2 - R1)!
    def eval_eta(y, R1, R2):
        ay = np.abs(y)
        sgn = np.sign(y)
        et = np.zeros_like(ay)
        det = np.zeros_like(ay)
        ddet = np.zeros_like(ay)
        L = R2 - R1
        m1 = ay <= R1
        et[m1] = ay[m1]
        det[m1] = 1.0
        ddet[m1] = 0.0
        m2 = (ay > R1) & (ay < R2)
        t = (ay[m2] - R1) / L
        # int_0^t (1 - (10z^3 - 15z^4 + 6z^5)) dz = t - 2.5 t^4 + 3 t^5 - t^6
        et[m2] = R1 + L * (t - 2.5*t**4 + 3*t**5 - t**6)
        det[m2] = 1.0 - (10*t**3 - 15*t**4 + 6*t**5)
        ddet[m2] = -(30*t**2 - 60*t**3 + 30*t**4) / L
        m3 = ay >= R2
        et[m3] = R1 + 0.5 * L
        det[m3] = 0.0
        ddet[m3] = 0.0
        return sgn * et, det, sgn * ddet

    # Search parameters (c, w, D, A, R1, R2)!
    for c in [0.85, 0.88, 0.90, 0.92, 0.94]:
        for w in [0.06, 0.08, 0.10]:
            ramp, m = make_flat_c3_ramp(w)
            for D in [0.0005, 0.001, 0.002, 0.005, 0.01]:
                L = 1.2
                d = D / L
                a_max = np.sqrt(((c - 0.5) / c) * (4*d + 4*d*d*m) / m) * L
                for fac in [0.90, 0.94, 0.97]:
                    A = a_max * fac
                    ratio = (0.4 - D)**2 + 0.5 * c * A * A
                    if ratio <= max(0.16, best[0]):
                        continue
                    for R1_mul in [4.0, 6.0]:
                        R1 = R1_mul * A
                        R2 = R1 + 80.0 * A
                        xs = np.linspace(0.8, 2.0, 200)
                        s = (xs - 0.8) / L
                        R, dR, ddR = ramp(s)
                        u = 0.5 * xs - D * (1.0 - R)
                        du = 0.5 + (D / L) * dR
                        ddu = (D / (L * L)) * ddR
                        phi = A * (1.0 - R)
                        dphi = -(A / L) * dR
                        ddphi = -(A / (L * L)) * ddR
                        g = u*u + 0.5*c*phi*phi
                        dg = 2*u*du + c*phi*dphi
                        ddg = 2*(du*du + u*ddu) + c*(dphi*dphi + phi*ddphi)

                        ys = np.concatenate([np.linspace(-R2*1.1, R2*1.1, 201), np.linspace(-2*A, 2*A, 41)])
                        et, det, ddet = eval_eta(ys, R1, R2)

                        f_val = g[:, None] + 0.5*c*(ys[None, :]**2) - c*phi[:, None]*et[None, :]
                        fx = dg[:, None] - c*dphi[:, None]*et[None, :]
                        fy = c*ys[None, :] - c*phi[:, None]*det[None, :]
                        pl = fx*fx + fy*fy - f_val
                        min_pl = pl.min()
                        Hxx = ddg[:, None] - c*ddphi[:, None]*et[None, :]
                        Hxy = -c*dphi[:, None]*det[None, :]
                        Hyy = c - c*phi[:, None]*ddet[None, :]
                        tr = Hxx + Hyy
                        diff = Hxx - Hyy
                        rad = np.sqrt(0.25*diff*diff + Hxy*Hxy)
                        lmax = (0.5*tr + rad).max()
                        lmin = (0.5*tr - rad).min()
                        if c == 0.92 and w == 0.08 and fac == 0.94 and R1_mul == 4.0:
                            print(f"c={c} w={w} D={D} A={A:.4f}: ratio={ratio:.6f} min_pl={min_pl:.3e} lmax={lmax:.4f} lmin={lmin:.4f}")
                        if min_pl >= -1e-12 and lmax <= 0.995 and lmin >= -0.995:
                            best = (ratio, (c, w, D, A, R1, R2, min_pl, lmax, lmin, f_val.min()))
    print("Direct C^3 rational ramp best at (q=1/2, gamma=6/5):")
    print(" ", best)

test_c3_ramp()
