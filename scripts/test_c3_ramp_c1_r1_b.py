import numpy as np

# Test f(x, y) = (b/2)*(y + (c/b)*x)^2 + Gtilde(x)
# Conditions on Gtilde(x) (1D function on R):
# 1) inf Gtilde = 0 (attained at x=0: Gtilde(0) = 0, Gtilde >= 0)
# 2) Gtilde''(x) in [m_min, m_max] where:
#      m_min = -1 + c^2/(1+b) - c^2/b
#      m_max =  1 - c^2/(1-b) - c^2/b
#    Note: we need m_min <= m_max and 0 < b < 1.
# 3) Gtilde'(x)^2 >= 2 * q_tilde * Gtilde(x) for all x in R,
#    where q_tilde = q * (b^2 + c^2 - q*b) / (b*(b - q))  (requires b > q).
#    Note: for Gtilde to be feasible near 0, we need q_tilde <= m_max!
#    Wait: check if q_tilde <= m_max is possible!
#    q_tilde = q*(1 + c^2/(b*(b-q)))
#    m_max = 1 - c^2/(b*(1-b))
#    Check when q_tilde < m_max:
#    q + q*c^2/(b*(b-q)) < 1 - c^2/(b*(1-b))
#    <=> c^2/b * (q/(b-q) + 1/(1-b)) < 1 - q
#    <=> c^2/b * (q(1-b) + b - q) / ((b-q)(1-b)) < 1 - q
#    <=> c^2/b * b(1-q) / ((b-q)(1-b)) < 1 - q
#    <=> c^2 < (b - q)*(1 - b) !!
# WHOA!! c^2 < (b - q)*(1 - b) IS SO CLEAN!!
# Wait: for q=1/2, max of (b-0.5)*(1-b) is at b=0.75, giving c^2 < 0.0625 => |c| < 0.25!

# Let's test what f(x1)/f(x0) we can achieve for q=1/2, gamma=6/5 (target > 0.16),
# AND also for q=1/2, gamma=4/3 (target > 1/9), AND q=1/2, gamma=7/5!
# Given b in (q, 1), c with c^2 < (b-q)*(1-b), and ANY 1D function Gtilde satisfying:
#   Gtilde(0) = 0, Gtilde >= 0, Gtilde'' in [m_min, m_max], Gtilde'^2 >= 2*q_tilde*Gtilde.
# What is the MAXIMUM possible Gtilde(x1) given Gtilde(x0) = G0 and Gtilde'(x0) = gp0?
# Wait: by 1D exactness of Gtilde (Proposition 2.3), along 1D x:
#   Wait: here x1 is NOT x0 - gamma*Gtilde'(x0)! Because x1 = x0 - gamma*(c*r0 + Gtilde'(x0))!!
#   r0 is a FREE PARAMETER that shifts x1 to ANY point we want!!
# Let's optimize over b, c, r0, x0, G0, gp0 and a 1D C^3 ramp Gtilde(x)!

def test_family(q, gamma):
    best = (0.0, None)
    for b in np.linspace(q + 0.02, 0.98, 49):
        cmax = np.sqrt((b - q) * (1 - b))
        for cfrac in np.linspace(0.05, 0.98, 25):
            c = cfrac * cmax
            m_min = -1.0 + c**2 / (1 + b) - c**2 / b
            m_max = 1.0 - c**2 / (1 - b) - c**2 / b
            qt = q * (1.0 + c**2 / (b * (b - q)))
            if qt >= m_max:
                continue
            # Parameterize Gtilde(x) = 0.5 * qt * x^2 for x near 0, OR ramp Gtilde''(x) from m_max to m_min!
            # Wait: easiest upper bound check FIRST: for a given (x0, G0, gp0, r0):
            # Take Gtilde(x) = 0.5 * a1 * x^2 on x <= 0? Better: test explicit C^3 ramp on Gtilde''(x):
            # On [0, L1]: Gtilde(x) = 0.5 * a1 * x^2 (with qt <= a1 <= m_max)
            # On [L1, L2]: Gtilde''(x) ramps from a1 down to a2 (a2 in [m_min, a1]) via C^3 ramp, or stays constant!
            # Actually, start with simple piecewise-quadratic Gtilde (C^{1,1}, easily smoothed to C^3 with tiny loss!):
            # Wait: let Gtilde''(x) = a1 on x <= x_sw, and a2 on x > x_sw!
            # Wait: for x < 0, Gtilde'' = m_max (so Gtilde(x) = 0.5*m_max*x^2, which satisfies G'^2 = 2*m_max*G >= 2*qt*G!).
            # For x in [0, x_sw]: Gtilde'' = a1 in [qt, m_max].
            # For x > x_sw: Gtilde'' = a2 in [m_min, m_max], as long as G'(x)^2 >= 2*qt*G(x)!
            # Actually, for x_0 > 0 and x_1 < 0 (if x1 overshoots 0!):
            # If x0 = 1, G(x) = 0.5*a1*x^2 for x >= 0, and G(x) = 0.5*m_max*x^2 for x < 0:
            # THAT'S ALREADY A VALID 1D FUNCTION! (Wait: G'' jumps from m_max to a1 at x=0, can be smoothed with C^3 ramp!)
            # Check what happens with x0 = 1, G(x) = 0.5*a1*x^2 (x>=0), 0.5*m_max*x^2 (x<=0)!
            for a1 in [qt, 0.5*(qt + m_max), m_max]:
                G0 = 0.5 * a1 # at x0 = 1
                gp0 = a1
                # Scan r0 in [-3, 3]
                r0s = np.linspace(-3.0, 3.0, 301)
                f0s = 0.5 * b * r0s**2 + G0
                x1s = 1.0 - gamma * (c * r0s + gp0)
                r1s = r0s * (1.0 - gamma * (b + c**2 / b)) - gamma * (c / b) * gp0
                G1s = np.where(x1s >= 0, 0.5 * a1 * x1s**2, 0.5 * m_max * x1s**2)
                f1s = 0.5 * b * r1s**2 + G1s
                ratios = f1s / f0s
                idx = int(np.argmax(ratios))
                if ratios[idx] > best[0]:
                    best = (float(ratios[idx]), (b, c, a1, m_max, m_min, qt, float(r0s[idx]), float(x1s[idx]), float(r1s[idx])))
    return best

for name, q, gam in [("6/5, 1/2", 0.5, 6/5), ("4/3, 1/2", 0.5, 4/3), ("8/5, 1/4", 0.25, 8/5), ("7/5, 1/2", 0.5, 7/5), ("71/50, 1/2", 0.5, 71/50)]:
    r, info = test_family(q, gam)
    lb1d = max(1 - gam*q, gam - 1)**2
    print(f"({name}): best={r:.10f} vs 1D={lb1d:.6f} (beat={r > lb1d + 1e-9}) info={info and [round(x,4) for x in info]}")
