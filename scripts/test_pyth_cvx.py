import math
from fractions import Fraction
import mpmath as mp

mp.mp.dps = 30

# ==============================================================================
# PART A: Exact Zero-Float Finite-Vertex Convex Witness Builder & Verifier
# Using Pythagorean unit tangent vectors T_k = (-a_k/c_k, b_k/c_k), a_k^2+b_k^2=c_k^2!
# ==============================================================================
def pythagorean_approx(s_target, max_den=500):
    """Find rational Pythagorean sine a/c close to s_target in [0, 1] with a^2+b^2=c^2."""
    # Parameterize: sin = 2*u*v/(u^2+v^2), cos = (u^2-v^2)/(u^2+v^2) OR swap!
    # t = tan(theta/2) = s / (1 + sqrt(1-s^2)) in [0, 1]
    if s_target <= 0.0:
        return Fraction(0), Fraction(1)
    if s_target >= 1.0:
        return Fraction(1), Fraction(0)
    t = s_target / (1.0 + math.sqrt(max(0.0, 1.0 - s_target * s_target)))
    fr = Fraction(t).limit_denominator(int(math.sqrt(max_den)))
    m, n = fr.denominator, fr.numerator  # m >= n >= 0
    s_rat = Fraction(2 * m * n, m * m + n * n)
    c_rat = Fraction(m * m - n * n, m * m + n * n)
    assert s_rat * s_rat + c_rat * c_rat == 1
    return s_rat, c_rat

def build_and_verify_cvx_pythagorean(q_frac, gamma_frac, L_frac, u0_target, n_arc=25, pyth_den=10000, safety_frac=Fraction(0)):
    """
    Build a 100% ZERO-FLOAT finite-vertex convex rational witness using Pythagorean unit steps!
    Theorem (Finite-Vertex Convex Hull Certificate):
      Given p_0=(0,0), p_1, ..., p_m in Q^2 and psi_0 >= psi_1 >= ... >= psi_m = 0 in Q:
      Define Psi(y) = inf { sum lam_k psi_k : sum lam_k p_k = y, lam in Delta_m },
      f(x) = inf_{y in K} { Psi(y) + 0.5*||x - y||^2 }.
      If:
        (C1) psi_k >= psi_0 + p_k[0] for all k = 0..m
        (C2) (psi_k - psi_{k+1})^2 >= 2*qt*psi_k*||p_k - p_{k+1}||^2 for all k = 0..m-1
      Then:
        - f is globally convex and globally 1-smooth (Moreau envelope of convex lsc Psi)
        - inf f = 0 (attained at p_m)
        - f is globally q-PL (every active vertex k in optimal convex combo of y has v in dPsi(p_k),
          so ||v||*||p_k - p_{k+1}|| >= <v, p_k - p_{k+1}> >= psi_k - psi_{k+1} >= sqrt(2*qt*psi_k)||p_k - p_{k+1}||,
          hence ||v||^2 >= 2*qt*psi_k for all active k => ||v||^2 >= 2*qt*Psi(y)!)
        - At x_0 = (1, 0): e_1 in dPsi(0) by (C1), so grad f(x_0) = (1, 0), f(x_0) = psi_0 + 1/2
        - At x_1 = (1 - gamma, 0): for any dual witness y* in Q^2,
          f(x_1) >= min_k [ psi_k + 0.5*||x_1 - y*||^2 + <y* - x_1, p_k - y*> ]!
    """
    qt = q_frac / (1 - q_frac)
    # Build n_arc steps on [0, u0] + n_seg steps on [u0, L]
    # Note: on each step k -> k+1 of length h_k, we want:
    #   (psi_k - psi_{k+1}) / h_k >= sqrt(2*qt*psi_k)
    # If we set psi_k = (qt/2) * tau_k^2 where tau_k = L - s_k, then:
    #   (psi_k - psi_{k+1}) = (qt/2)*(tau_k^2 - tau_{k+1}^2) = (qt/2)*h_k*(2*tau_k - h_k)
    # Wait: (qt/2)*(2*tau_k - h_k) = qt*(tau_k - h_k/2) < qt*tau_k = sqrt(2*qt*psi_k)!!
    # AHA!! Catch that!! To satisfy (psi_k - psi_{k+1})/h_k >= sqrt(2*qt*psi_k) EXACTLY with finite steps,
    # simply set:
    #   psi_k = (qt_eff / 2) * tau_k^2 with qt_eff > qt!
    # Check: (qt_eff/2)*(2*tau_k - h_k) >= sqrt(2*qt*(qt_eff/2)*tau_k^2) = sqrt(qt*qt_eff)*tau_k
    # <=> qt_eff*(1 - h_k/(2*tau_k)) >= sqrt(qt*qt_eff)
    # <=> sqrt(qt_eff/qt) >= 1 / (1 - h_k/(2*tau_k))!
    # Wait: near tau_k -> 0 (last step k = m-1, tau_m = 0), 1 - h/(2*tau) = 1/2, so we just need
    # qt_eff >= 4*qt on the VERY LAST step (or use geometric/smaller steps near tau=0, OR even better:
    # remember psi_k doesn't have to be quadratic near 0 — just define psi_k BACKWARDS from psi_m = 0!
    # Wait: backwards recurrence! Given psi_{k+1} and h_k:
    #   (psi_k - psi_{k+1})^2 = 2*qt*psi_k*h_k^2  =>  solve for psi_k, take rational psi_k <= root!
    #   Actually, even simpler: (psi_k - psi_{k+1})^2 >= 2*qt*psi_k*h_k^2!
    #   Notice: if psi_k = (qt/2)*tau_k^2 for a SLIGHTLY SMALLER step length h_k:
    #   Wait: if we set h_k = ||p_k - p_{k+1}||_2 = (psi_k - psi_{k+1}) / sqrt(2*qt*psi_k) (EXACTLY!),
    #   then for psi_k = (qt/2)*tau_k^2, sqrt(2*qt*psi_k) = qt*tau_k IS RATIONAL!!
    #   SO h_k = (psi_k - psi_{k+1}) / (qt * tau_k) = (tau_k^2 - tau_{k+1}^2) / (2*tau_k) IS EXACTLY RATIONAL!!
    #   WAIT A SECOND!! STOP EVERYTHING!! CHECK THAT!!
    #   If psi_k = (qt/2)*tau_k^2 (RATIONAL!) and h_k = (tau_k^2 - tau_{k+1}^2) / (2*tau_k) (RATIONAL!):
    #   Then (psi_k - psi_{k+1}) / h_k = qt*tau_k = sqrt(2*qt*psi_k) **EXACTLY IN Q WITH ZERO SLACK**!!
    #   And what about (C1): psi_k >= psi_0 + (p_k)_x?
    #   Step delta_x = -h_k * s_k, while delta_psi = -(psi_k - psi_{k+1}) = -qt*tau_k*h_k!
    #   So delta_psi >= delta_x <=> -qt*tau_k*h_k >= -h_k*s_k <=> s_k >= qt*tau_k!!
    #   OH!! MY!! GOD!!!!
    #   LOOK AT THAT ONE-LINE EXACT RATIONAL CONDITION:
    #   Choose ANY decreasing rational grid L = tau_0 > tau_1 > ... > tau_m = 0 with qt*tau_0 <= 1!
    #   For each k = 0..m-1:
    #     1. psi_k = (qt/2)*tau_k^2 (exact rational!)
    #     2. h_k = (tau_k^2 - tau_{k+1}^2) / (2*tau_k) (exact rational! Notice h_k = (tau_k - tau_{k+1})*(1 - (tau_k - tau_{k+1})/(2*tau_k))!)
    #     3. Choose Pythagorean unit vector T_k = (-s_k, c_k) with s_k >= qt*tau_k (exact rational!)
    #     4. p_{k+1} = p_k + h_k * T_k!
    #   CHECK (C1): (psi_{k+1} - psi_k) - ((p_{k+1})_x - (p_k)_x) = -qt*tau_k*h_k + s_k*h_k = (s_k - qt*tau_k)*h_k >= 0!!
    #     Summing from 0 to k gives psi_k >= psi_0 + (p_k)_x FOR EVERY k AUTOMATICALLY!!
    #   CHECK (C2): (psi_k - psi_{k+1})^2 = (qt*tau_k*h_k)^2 = 2*qt*((qt/2)*tau_k^2)*h_k^2 = 2*qt*psi_k*||p_k - p_{k+1}||^2
    #     WITH EXACT EQUALITY FOR EVERY k = 0..m-1!!
    #   ZERO SLACK!! ZERO SQUARE ROOTS!! ZERO FLOATS!!
    #   AND ON THE TANGENT SEGMENT (tau_k <= L - u0), KEEP T_k = T_u0 CONSTANT (since s_{u0} >= qt*tau_{u0} >= qt*tau_k)!!

    # Build tau grid: n_arc steps from L down to L - u0, then n_seg steps down to 0
    u0_frac = Fraction(u0_target).limit_denominator(1000)
    tau_u0 = L_frac - u0_frac
    taus = []
    for i in range(n_arc):
        taus.append(L_frac - u0_frac * i / n_arc)
    # From tau_u0 down to 0: use geometric-like rational grid so sum h_k stays close to tau_u0!
    n_seg = 40
    for i in range(n_seg):
        # quadratic spacing near 0: tau_u0 * ((n_seg - i)/n_seg)^2
        taus.append(tau_u0 * Fraction((n_seg - i)**2, n_seg**2))
    taus.append(Fraction(0))

    # Build vertices
    m = len(taus) - 1
    p = [(Fraction(0), Fraction(0))]
    psi = [(qt / 2) * t * t for t in taus]
    # Pythagorean tangent at u0:
    s_u0_target = float(qt * tau_u0)
    # Find Pythagorean s_u0 >= qt * tau_u0
    s_u0, c_u0 = pythagorean_approx(min(0.999999, s_u0_target + 1e-4), max_den=pyth_den)
    while s_u0 < qt * tau_u0:
        s_u0_target = min(1.0, s_u0_target + 1e-3)
        s_u0, c_u0 = pythagorean_approx(s_u0_target, max_den=pyth_den)

    for k in range(m):
        tk, tk1 = taus[k], taus[k + 1]
        hk = (tk * tk - tk1 * tk1) / (2 * tk)
        if k < n_arc:
            # Choose Pythagorean s_k >= qt * tk
            st = float(qt * tk)
            sk, ck = pythagorean_approx(min(1.0, st + 1e-4), max_den=pyth_den)
            while sk < qt * tk:
                st = min(1.0, st + 5e-4)
                sk, ck = pythagorean_approx(st, max_den=pyth_den)
            if sk > 1:
                sk, ck = Fraction(1), Fraction(0)
        else:
            sk, ck = s_u0, c_u0
        assert sk * sk + ck * ck == 1
        assert sk >= qt * tk
        px, py = p[-1]
        p.append((px - hk * sk, py + hk * ck))

    # Verify (C1) and (C2) PURELY IN Fraction!
    psi0 = psi[0]
    for k in range(m + 1):
        assert psi[k] >= psi0 + p[k][0], f"C1 failed at {k}"
    for k in range(m):
        dx = p[k + 1][0] - p[k][0]
        dy = p[k + 1][1] - p[k][1]
        dist2 = dx * dx + dy * dy
        assert psi[k] >= psi[k + 1]
        assert (psi[k] - psi[k + 1]) ** 2 >= 2 * qt * psi[k] * dist2, f"C2 failed at {k}"

    # Find best dual witness y* minimizing Psi(y) + 0.5*||x1 - y||^2 (in float, then rationalize y*!)
    x1 = (1 - gamma_frac, Fraction(0))
    # Approximate min over vertices & edges
    best_y = (0.0, 0.0)
    best_val = 1e100
    x1f = float(x1[0])
    # Check vertices
    for k in range(m + 1):
        px, py = float(p[k][0]), float(p[k][1])
        v = float(psi[k]) + 0.5 * ((px - x1f)**2 + py**2)
        if v < best_val:
            best_val = v
            best_y = (px, py)
    # Check segments between consecutive vertices
    for k in range(m):
        p1x, p1y = float(p[k][0]), float(p[k][1])
        p2x, p2y = float(p[k+1][0]), float(p[k+1][1])
        dx, dy = p2x - p1x, p2y - p1y
        dpsi = float(psi[k+1] - psi[k])
        # min_t [ psi_k + t*dpsi + 0.5*((p1x+t*dx-x1f)^2 + (p1y+t*dy)^2) ]
        # deriv: dpsi + (p1x-x1f)*dx + p1y*dy + t*(dx^2+dy^2) = 0
        denom = dx*dx + dy*dy
        if denom > 0:
            t = max(0.0, min(1.0, -(dpsi + (p1x - x1f)*dx + p1y*dy) / denom))
            yx, yy = p1x + t*dx, p1y + t*dy
            v = float(psi[k]) + t*dpsi + 0.5*((yx - x1f)**2 + yy**2)
            if v < best_val:
                best_val = v
                best_y = (yx, yy)
    # Rationalize dual witness y*
    ystar = (Fraction(best_y[0]).limit_denominator(100000), Fraction(best_y[1]).limit_denominator(100000))
    # Compute exact rational dual lower bound E_cert(y*)!
    base = Fraction(1, 2) * ((x1[0] - ystar[0])**2 + (x1[1] - ystar[1])**2)
    gx = ystar[0] - x1[0]
    gy = ystar[1] - x1[1]
    E_cert = min(psi[k] + base + gx * (p[k][0] - ystar[0]) + gy * (p[k][1] - ystar[1]) for k in range(m + 1))
    f0 = psi0 + Fraction(1, 2)
    ratio_cert = E_cert / f0
    return ratio_cert, m, ystar

# Test Pythagorean-arc convex witnesses!
r1, m1, _ = build_and_verify_cvx_pythagorean(Fraction(1, 2), Fraction(4, 3), Fraction(97, 100), 0.58, n_arc=40, pyth_den=10000)
print(f"CVX Pythagorean (1/2, 4/3): cert ratio = {float(r1):.10f} (target > 0.160, m={m1})")

r2, m2, _ = build_and_verify_cvx_pythagorean(Fraction(1, 4), Fraction(8, 5), Fraction(274, 100), 0.98, n_arc=40, pyth_den=10000)
print(f"CVX Pythagorean (1/4, 8/5): cert ratio = {float(r2):.10f} (target > 0.409, m={m2})")

r3, m3, _ = build_and_verify_cvx_pythagorean(Fraction(1, 2), Fraction(6, 5), Fraction(1, 1), 0.505, n_arc=40, pyth_den=10000)
print(f"CVX Pythagorean (1/2, 6/5): cert ratio = {float(r3):.10f} (target > 0.160, m={m3})")
