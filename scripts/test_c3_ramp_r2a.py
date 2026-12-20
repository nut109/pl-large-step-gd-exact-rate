import numpy as np
from fractions import Fraction

# Test 1: f(x, y) = psi1(x) + (M2/2)*(c*x + s*y)^2
# Wait: for a given (M2, c, s) with 2*M2*s^2 > 1, we need psi1 in F_{q1, M1}(R)
# where q1 = (2*M2 - 1)/(2*(2*M2*s^2 - 1)), M1 = (1 - M2)/(1 - M2*s^2).
# Check best possible single-step ratio for ANY psi1 with 0 <= psi1'' <= M1 and psi1'^2 >= 2*q1*psi1!
# Wait: along x, psi1(x1) can be as large as: if psi1(x0) = p0, psi1'(x0) = g0,
# going from x0 to x1 = x0 - gamma*(g0 + c*M2*u0),
# the max possible psi1(x1) subject to 1D q1-PL and M1-smoothness!
gamma = 6.0 / 5.0
best = (0.0, None)
for M2 in np.linspace(0.55, 0.98, 44):
    for c in np.linspace(0.02, 0.55, 54):
        s2 = 1.0 - c * c
        if 2 * M2 * s2 <= 1.001:
            continue
        q1 = (2 * M2 - 1) / (2 * (2 * M2 * s2 - 1))
        M1 = (1 - M2) / (1 - M2 * s2)
        if q1 >= M1 - 1e-4:
            continue
        # Test a simple piecewise quadratic psi1:
        # psi1(x) = q1/2 * x^2 for x <= a, then M1/2 * (x - b)^2 + d for x >= a
        # At x0 > a: g0 = M1*(x0 - b), p0 = M1/2*(x0 - b)^2 + d.
        # Choose x0 = 1, scan a in (0, 1) and u0 in [-2, 2]
        # Wait: even simpler, test what happens for ALL x0, u0 with psi1(x) = M1/2*x^2 on x>=a?
        # No, for q1-PL: psi1(x) = q1/2 * x^2 on |x| <= a, and at x > a curvature M1 gives
        # psi1'(x) = q1*a + M1*(x - a), psi1(x) = q1/2*a^2 + q1*a*(x-a) + M1/2*(x-a)^2.
        # Check PL: psi1'(x)^2 - 2*q1*psi1(x) = (M1 - q1)*(x-a)*[2*q1*a + M1*(x-a)] >= 0 ALWAYS!
        # Wait: we can ALSO have curvature M1 on [0, a] and q1 on [a, inf)!
        # Check PL for M1 on [0, a] and q1 on [a, inf):
        # psi1'(x) = M1*a + q1*(x-a), psi1(x) = M1/2*a^2 + M1*a*(x-a) + q1/2*(x-a)^2
        # psi1'(x)^2 - 2*q1*psi1(x) = M1*(M1 - q1)*a^2 >= 0 ALWAYS!!
        for mode in (0, 1):
            for a in np.linspace(0.05, 0.95, 19):
                x0 = 1.0
                if mode == 0:
                    # q1 on [0, a], M1 on [a, inf)
                    def eval_p(x):
                        ax = abs(x)
                        if ax <= a:
                            return 0.5 * q1 * ax * ax, q1 * x
                        t = ax - a
                        p = 0.5 * q1 * a * a + q1 * a * t + 0.5 * M1 * t * t
                        g = (q1 * a + M1 * t) * (1.0 if x >= 0 else -1.0)
                        return p, g
                else:
                    # M1 on [0, a], q1 on [a, inf)
                    def eval_p(x):
                        ax = abs(x)
                        if ax <= a:
                            return 0.5 * M1 * ax * ax, M1 * x
                        t = ax - a
                        p = 0.5 * M1 * a * a + M1 * a * t + 0.5 * q1 * t * t
                        g = (M1 * a + q1 * t) * (1.0 if x >= 0 else -1.0)
                        return p, g

                p0, g0 = eval_p(x0)
                for u0 in np.linspace(-1.5, 1.5, 61):
                    # f0 = p0 + 0.5*M2*u0^2
                    # grad f = (g0 + c*M2*u0, s*M2*u0)
                    # x1 = x0 - gamma*(g0 + c*M2*u0)
                    # u1 = c*x1 + s*y1 = u0 - gamma*(c*(g0 + c*M2*u0) + s^2*M2*u0) = u0 - gamma*(c*g0 + M2*u0)
                    x1 = x0 - gamma * (g0 + c * M2 * u0)
                    u1 = u0 - gamma * (c * g0 + M2 * u0)
                    p1, _ = eval_p(x1)
                    f0 = p0 + 0.5 * M2 * u0 * u0
                    f1 = p1 + 0.5 * M2 * u1 * u1
                    r = f1 / f0
                    if r > best[0]:
                        best = (r, (mode, M2, c, q1, M1, a, u0, x1, u1))

print("Test 1 (convex psi1(x) + M2/2*(cx+sy)^2): best =", best[0], best[1])

# Test 2: Wait! What about NONCONVEX psi1(x) + M2/2*(cx+sy)^2?
# Suppose psi1''(x) can be NEGATIVE (down to -M_neg) while still globally 1-smooth!
# Wait: eigenvalues of diag(k1, 0) + M2 * u2 u2^T in [-1, 1]:
# Det(I - H) >= 0 and Det(I + H) >= 0!
# For H = k1 e1 e1^T + M2 u2 u2^T:
# I - H >= 0 <=> k1 <= (1 - M2)/(1 - M2*s^2)
# I + H >= 0 <=> (1 + k1)(1 + M2) - M2*k1*c^2 >= 0 <=> 1 + M2 + k1*(1 + M2*s^2) >= 0 <=> k1 >= -(1 + M2)/(1 + M2*s^2)!
# Notice k1 can be NEGATIVE down to -(1 + M2)/(1 + M2*s^2) < -1!!
# Test 2a: psi1(x) = q1/2*x^2 on [0, a], then linear/concave on [a, 1]?
# Wait: if psi1'' < 0 on [a, 1], then psi1'(x) decreases as x increases!
# Better: what if psi1(x) has psi1'' = M1_pos on [0, a], then psi1'' = k_neg < 0 on [a, x0]?
best2 = (0.0, None)
for M2 in np.linspace(0.55, 0.95, 21):
    for c in np.linspace(0.05, 0.50, 20):
        s2 = 1.0 - c * c
        if 2 * M2 * s2 <= 1.01:
            continue
        q1 = (2 * M2 - 1) / (2 * (2 * M2 * s2 - 1))
        M1 = (1 - M2) / (1 - M2 * s2)
        Mneg = -(1 + M2) / (1 + M2 * s2)
        if q1 >= M1 - 1e-4:
            continue
        # On [0, a]: psi1 = M1/2*x^2. On [a, 1]: psi1'' = k (could be negative!).
        # We need psi1'(x)^2 >= 2*q1*psi1(x) on [a, 1] (and for x >= 1 we can continue with psi1'' = q1 or M1).
        for a in np.linspace(0.1, 0.9, 17):
            for k in np.linspace(Mneg, M1, 25):
                # check PL on [a, 1]
                ok = True
                for t in np.linspace(0, 1 - a, 21):
                    p = 0.5 * M1 * a * a + M1 * a * t + 0.5 * k * t * t
                    g = M1 * a + k * t
                    if p < 0 or g * g < 2 * q1 * p - 1e-12:
                        ok = False
                        break
                if not ok:
                    continue
                t0 = 1.0 - a
                p0 = 0.5 * M1 * a * a + M1 * a * t0 + 0.5 * k * t0 * t0
                g0 = M1 * a + k * t0
                if g0 <= 0:
                    continue
                for u0 in np.linspace(-2.0, 2.0, 81):
                    x1 = 1.0 - gamma * (g0 + c * M2 * u0)
                    u1 = u0 - gamma * (c * g0 + M2 * u0)
                    ax1 = abs(x1)
                    if ax1 <= a:
                        p1 = 0.5 * M1 * ax1 * ax1
                    elif ax1 <= 1.0:
                        t1 = ax1 - a
                        p1 = 0.5 * M1 * a * a + M1 * a * t1 + 0.5 * k * t1 * t1
                    else:
                        continue
                    f0 = p0 + 0.5 * M2 * u0 * u0
                    f1 = p1 + 0.5 * M2 * u1 * u1
                    r = f1 / f0
                    if r > best2[0]:
                        best2 = (r, (M2, c, q1, M1, Mneg, a, k, u0, x1, u1))

print("Test 2 (nonconvex psi1(x) + M2/2*(cx+sy)^2): best =", best2[0], best2[1])
