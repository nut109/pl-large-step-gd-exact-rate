from fractions import Fraction
import math

# ==============================================================================
# TEST 1: Globally C^3 Rational-Ramp Convex Witness at (q=1/2, gamma=6/5) > 4/25
# ==============================================================================
# Parameters (all exact rationals!):
#   psi0 = 49/100 (or 99/200)
#   delta = 1/50 -> d = 10/7 * delta = 1/35, a0 = psi0 - delta, a_min = a0 + d
#   Wait: let's test psi0 = 99/200 = 0.495, delta = 1/100 -> d = 1/70, B = 2/d = 140
#   a0 = 99/200 - 1/100 = 97/200 = 0.485, a_min = 97/200 + 1/70 = 699/1400
#   For phi(x):
#     We want phi(x) = a2 * x^2 + a4 * x^4 on [-a0, 0] (actually on [-a0, a0], or flattened outside!)
#     Wait: let's just pick phi(x) = a2 * x^2 on [-a_min, 0] (or a2*x^2 + a4*x^4)!
#     For x <= -a_min, flatten phi''(x) smoothly? Actually, we just need phi''(x) to be C^1
#     and phi'(x) bounded for x <= -a_min so 1 + phi'(x)^2 <= B = 140!
#     Wait: if phi(x) = a2 * x^2 on x >= -a0, then at x = -a0, |phi'(-a0)| = 2*a2*a0 ~ 2*2*0.5 = 2.
#     For x < -a0, simply ramp phi''(x) from 2*a2 down to 0 over [-a_min, -a0] via Hermite cubic!
#     Then for x <= -a_min, phi(x) is LINEAR with constant slope |phi'(x)| <= 2*a2*a_min < 2.2,
#     so 1 + phi'(x)^2 < 6 << B = 140!!
#   Let's check ALL conditions numerically first, then certify with exact Sturm/Fraction!

psi0 = Fraction(499, 1000) # 0.499 -> f(x0) = 0.999
delta = Fraction(1, 200)   # 0.005 -> d = 10/7 * delta = 1/140, B = 2/d = 280
d = Fraction(10, 7) * delta
B = 2 / d
a0 = psi0 - delta          # 0.494
a_min = a0 + d             # 0.494 + 0.0071428... = 0.5011428...

# phi(x) on [-a0, +inf): phi(x) = c2 * x^2 + c4 * x^4? Wait: let's check simple c2 = 198/100 = 99/50 first!
# Wait: for x >= 0, we only need g'(x)^2 > 2*g(x) + eps_M!
# Take g(x) = psi0 + x + Kr * x^4 for x >= 0!
# What Kr makes (1 + 4*Kr*x^3)^2 - 2*(psi0 + x + Kr*x^4) >= 1/2000 for all x >= 0?
# At psi0 = 499/1000, 1 - 2*psi0 = 2/1000 = 1/500.
# Minimum of 1/500 - 2*x + 8*Kr*x^3 occurs near 24*Kr*x^2 = 2 => x = 1/sqrt(12*Kr),
# where -2*x + 8*Kr*x^3 = -(4/3)*x. We need (4/3)/sqrt(12*Kr) < 1/1000 => sqrt(12*Kr) > 1333 => Kr > 150000!
# Pick Kr = 200000!
Kr = Fraction(200000)

# Now check phi(x) = c2 * x^2 on [-a0, +inf) (flattened to linear for x <= -a_min via C^3 ramp of phi'' on [-a_min, -a0])!
# Wait: on [-a0, 0], we need:
#   eta_f * g'(x)^2 / (eta_f + phi'(x)^2) - 2*g(x) >= margin > 0
# where eta_f = 1 - 2/3 * eta = 9999/10000, g(x) = psi0 + x, g'(x) = 1.
# Check c2 = 19/10 = 1.9 vs c2 = 195/100 vs phi(x) = 1.8*x^2 + 1.5*x^4!
for label, c2, c4 in [
    ("1.98 x^2", Fraction(198, 100), Fraction(0)),
    ("1.95 x^2", Fraction(195, 100), Fraction(0)),
    ("1.8 x^2 + 1.5 x^4", Fraction(9, 5), Fraction(3, 2)),
    ("1.7 x^2 + 2.5 x^4", Fraction(17, 10), Fraction(5, 2)),
]:
    eta_f = Fraction(9999, 10000)
    # Check min over x in [-a0, 0] of eta_f/(eta_f + (2*c2*x + 4*c4*x^3)^2) - 2*(psi0 + x)
    min_pl = 1e9
    for i in range(0, 1001):
        x = -float(a0) * i / 1000.0
        dp = 2*float(c2)*x + 4*float(c4)*x**3
        val = float(eta_f) / (float(eta_f) + dp*dp) - 2*(float(psi0) + x)
        if val < min_pl:
            min_pl = val
    # Check lower bound on f(x1)/f(x0) with eps = 1/1000, M = 10^12:
    eps = Fraction(1, 1000)
    M = Fraction(10**12)
    f0 = float(psi0) + 0.5
    # min over x in [-a_min, 0] of g(x) + 0.5*(x + 0.2)^2 + 0.5*(1-eps)*phi(x)^2
    min_f1 = 1e9
    for i in range(0, 2001):
        x = -float(a_min) * i / 2000.0
        if x >= -float(a0):
            gx = float(psi0) + x
            phx = float(c2)*x**2 + float(c4)*x**4
        else:
            t = (x + float(a_min)) / float(d)
            gx = 2*float(d)*(0.5*t**2 - 0.25*t**4 + 0.1*t**5)
            # conservative lower bound on phi(x) for x < -a0 (since phi is decreasing, phi(x) >= phi(-a0)!)
            phx = float(c2)*float(a0)**2 + float(c4)*float(a0)**4
        val = gx + 0.5*(x + 0.2)**2 + 0.5*(1 - float(eps))*phx**2 - 1.0/(16*float(M)*float(eps)**2)
        if val < min_f1:
            min_f1 = val
    print(f"C^3 ramp ({label}): min_pl_margin={min_pl:.6e}, f1/f0_lb={min_f1/f0:.8f} (> 0.16? {min_f1/f0 > 0.16})")

# ==============================================================================
# TEST 2: Refined CVX Pythagorean-Arc & NCVX Polygons hitting ALL L6 targets!
# ==============================================================================
def rational_pyth_cos_ge(target_cos, denom=50000):
    t_max = math.sqrt(max(0.0, (1.0 - target_cos) / (1.0 + target_cos)))
    num = int(math.floor(t_max * denom))
    if num <= 0:
        num = 1
        denom = max(2, int(math.ceil(1.0 / t_max)))
    t = Fraction(num, denom)
    return (1 - t*t)/(1 + t*t), (2*t)/(1 + t*t)

def build_cvx_pyth(q_frac, gam_frac, L_frac, m_steps=160, denom=50000):
    qt = q_frac / (1 - q_frac)
    psi0 = qt * L_frac * L_frac / 2
    pts = [(Fraction(0), Fraction(0))]
    prev_slope = Fraction(-1)
    for k in range(m_steps):
        ak = pts[-1][0]
        ak_next = -psi0 * (1 - Fraction(m_steps - (k + 1), m_steps)**2)
        dx = ak_next - ak
        req_c2 = 2 * qt * (psi0 + ak)
        c_k, s_k = rational_pyth_cos_ge(math.sqrt(float(req_c2)), denom=denom)
        assert c_k*c_k >= req_c2
        slope = s_k / c_k
        assert slope > prev_slope
        prev_slope = slope
        pts.append((ak_next, pts[-1][1] + (-dx)*slope))
    # Compute exact ratio
    qx, qy = -gam_frac, Fraction(0)
    min_d2 = None
    for k in range(len(pts)):
        p1, p2 = pts[k], pts[(k+1)%len(pts)]
        ex, ey = p2[0]-p1[0], p2[1]-p1[1]
        e2 = ex*ex + ey*ey
        t = max(Fraction(0), min(Fraction(1), ((qx-p1[0])*ex + (qy-p1[1])*ey)/e2))
        d2 = (qx-(p1[0]+t*ex))**2 + (qy-(p1[1]+t*ey))**2
        if min_d2 is None or d2 < min_d2:
            min_d2 = d2
    return (psi0 + Fraction(1,2) - gam_frac + min_d2/2) / (psi0 + Fraction(1,2))

print("\n=== TEST 2: Refined CVX Pythagorean-Arc Polygons ===")
r_cvx1 = build_cvx_pyth(Fraction(1,2), Fraction(4,3), Fraction(967,1000), m_steps=160, denom=50000)
r_cvx2 = build_cvx_pyth(Fraction(1,4), Fraction(8,5), Fraction(2739,1000), m_steps=160, denom=50000)
print(f"  CVX Pyth (4/3, 1/2, m=160): {float(r_cvx1):.10f} (target > 0.160: {r_cvx1 > Fraction(160, 1000)})")
print(f"  CVX Pyth (8/5, 1/4, m=160): {float(r_cvx2):.10f} (target > 0.409: {r_cvx2 > Fraction(409, 1000)})")

# Also test NCVX with m = 240!
from test_all_v3_c1_r1_b import build_ncvx_exact_polygon
print("\n=== TEST 3: Refined NCVX Rational Polygons ===")
for name, qf, gf, L_val, m, target in [
    ("4/3, 1/2", Fraction(1,2), Fraction(4,3), 0.9775, 240, Fraction(180, 1000)),
    ("8/5, 1/4", Fraction(1,4), Fraction(8,5), 2.7755, 240, Fraction(465, 1000)),
    ("7/5, 1/2", Fraction(1,2), Fraction(7,5), 0.8767, 120, Fraction(4, 25)),
    ("71/50, 1/2", Fraction(1,2), Fraction(71,50), 0.7990, 120, Fraction(441, 2500)),
]:
    qt_f = float(qf / (1 - qf))
    A_t = Fraction(int(round((1.0 + 0.5*qt_f*L_val**2) * 1000000)), 1000000)
    ok, res, pts = build_ncvx_exact_polygon(qf, gf, A_t, m_steps=m, dir_denom=100000, margin=1e-5)
    print(f"  NCVX ({name}, npts={len(pts)}): ok={ok}, res={float(res):.10f} (> {float(target):.4f}: {ok and res > target})")
