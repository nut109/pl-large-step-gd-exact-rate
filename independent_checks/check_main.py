"""Independent float re-implementation of the paper's formulas (Thm 3.1, 5.1, 9.1, 10.1)."""
import numpy as np
from scipy.optimize import brentq, minimize_scalar

def clip1(x):
    return min(1.0, max(-1.0, x))

class Geo:
    """Nonconvex obstacle curve of Theorem 3.1."""
    def __init__(self, q, L):
        self.q, self.L = q, L
        self.qt = qt = q / (1 - q)
        self.A = 1 + qt / 2 * L * L
        self.al = 2 * q / (1 + q)
        self.om = self.al ** -0.5
        self.c = np.sqrt(qt * (qt + 0.5) / self.A)
        d = np.sqrt(self.al) * np.arcsin(clip1(qt * L))
        self.scut = 2 * L * np.sin(d / 2) ** 2 + self.cosphi(L) / self.c * np.sin(d)
    def cosphi(self, t):
        """sqrt(1 - (c t)^2) for t in [0, L], written as a sum of nonnegative terms.

        1 - c^2 t^2 = [(1 - qt L)(1 + qt L) + qt (qt + 1/2)(L - t)(L + t)] / A.  The naive form loses
        about half of the digits at t = L = 1/qt (where c L = 1 exactly), which showed up as a 2e-9
        error in Phi at that endpoint for small q.
        """
        qt, L = self.qt, self.L
        return np.sqrt(max(0.0, (1 - qt * L) * (1 + qt * L) + qt * (qt + 0.5) * (L - t) * (L + t)) / self.A)
    def phi(self, t):
        """arcsin(c t), evaluated stably near c t = 1."""
        return np.arctan2(self.c * t, self.cosphi(t))
    def R(self, s):
        return 2 * np.sqrt(self.A - self.qt / 2 * (self.L - s) ** 2)
    def Rp(self, s):
        return 2 * self.qt * (self.L - s) / self.R(s)
    def dphi(self, s):
        return self.phi(self.L) - self.phi(self.L - s)
    def Th(self, s):
        return self.om * self.dphi(s) - np.arcsin(clip1(self.qt * self.L))
    def abar(self, s):
        return self.Th(s) + np.arcsin(clip1(self.Rp(s)))
    def z(self, s):
        R, a = self.R(s), self.abar(s)
        return np.array([2 - R * np.cos(a), R * np.sin(a)])
    def T(self, s):
        t = self.Th(s); return np.array([np.sin(t), np.cos(t)])
    def N(self, s):
        t = self.Th(s); return np.array([np.cos(t), -np.sin(t)])
    def kappa(self, s):
        return (2 * self.qt + 1) / (2 * np.sqrt(self.A) * max(1e-150, self.cosphi(self.L - s)))

class GeoCvx:
    """Convex half-space obstacle curve of Section 9."""
    def __init__(self, q, L):
        self.q, self.L = q, L
        self.qt = q / (1 - q)
        self.scut = L
    def th(self, s):
        return np.arcsin(clip1(self.qt * (self.L - s)))
    def z(self, s):
        qt, L = self.qt, self.L
        aL, t = np.arcsin(clip1(qt * L)), self.th(s)
        x = -qt * L * s + qt / 2 * s * s
        y = ((aL + np.sin(aL) * np.cos(aL)) - (t + np.sin(t) * np.cos(t))) / (2 * qt)
        return np.array([x, y])
    def T(self, s):
        t = self.th(s); return np.array([-np.sin(t), np.cos(t)])
    def N(self, s):
        t = self.th(s); return np.array([np.cos(t), np.sin(t)])

def E_exact(g, gamma, info=False):
    q, L, qt = g.q, g.L, g.qt
    x1 = np.array([1 - gamma, 0.0])
    chi = lambda u: float(np.dot(g.z(u) - x1, g.N(u)))
    xi = lambda u: float(np.dot(g.z(u) - x1, g.T(u)))
    Hp = lambda s: -qt * (L - s) + xi(s)
    H = lambda s: qt / 2 * (L - s) ** 2 + 0.5 * float(np.dot(g.z(s) - x1, g.z(s) - x1))
    sc = g.scut
    ud = None
    eps = 1e-12 * max(L, 1e-3)
    if chi(sc) < 0:
        ud = brentq(chi, eps, sc, xtol=1e-15, rtol=1e-15)
        Rd = float(np.linalg.norm(g.z(ud) - x1))
        if Rd <= qt * (L - ud):
            ss = (qt * L + ud - Rd) / (1 + qt)
            E = q / 2 * (Rd + L - ud) ** 2
            return (E, 'B', ud, ss) if info else E
    umax = ud if ud is not None else sc
    ss = brentq(Hp, eps, umax, xtol=1e-15, rtol=1e-15)
    E = H(ss)
    return (E, 'A', ss, ss) if info else E

def Rratio(q, gamma, L, cvx=False):
    if L <= 0:
        return (gamma - 1) ** 2
    g = GeoCvx(q, L) if cvx else Geo(q, L)
    return E_exact(g, gamma) / (0.5 + g.qt / 2 * L * L)

def Phi(q, gamma, cvx=False, n=4000):
    Lmax = (1 - q) / q
    Ls = np.linspace(Lmax / n, Lmax, n)
    vals = np.array([Rratio(q, gamma, L, cvx) for L in Ls])
    i = int(np.argmax(vals))
    lo, hi = Ls[max(i - 1, 0)], Ls[min(i + 1, n - 1)]
    res = minimize_scalar(lambda L: -Rratio(q, gamma, L, cvx), bounds=(lo, hi), method='bounded',
                          options={'xatol': 1e-13})
    best, Lb = max((vals[i], Ls[i]), (-res.fun, res.x))
    best2 = max(best, (gamma - 1) ** 2)
    return best2, (Lb if best2 == best else 0.0)

if __name__ == '__main__':
    # --- geometry sanity: unit speed, curvature, s_cut ---
    g = Geo(0.5, 0.8)
    h = 1e-6
    for s in (0.1, 0.3, 0.6):
        d = (g.z(s + h) - g.z(s - h)) / (2 * h)
        dT = (g.T(s + h) - g.T(s - h)) / (2 * h)
        print('s=%.1f |z\'|=%.9f  z\'-T=%.1e  T\'-kN=%.1e  |z-2e1|-R=%.1e' % (
            s, np.linalg.norm(d), np.linalg.norm(d - g.T(s)), np.linalg.norm(dT - g.kappa(s) * g.N(s)),
            np.linalg.norm(g.z(s) - np.array([2, 0])) - g.R(s)))
    print('Theta(s_cut)=%.2e' % g.Th(g.scut))
    gc = GeoCvx(0.5, 0.8)
    for s in (0.1, 0.5):
        d = (gc.z(s + h) - gc.z(s - h)) / (2 * h)
        print('cvx s=%.1f z\'-T=%.1e' % (s, np.linalg.norm(d - gc.T(s))))

    print('\n--- Table 3 reproduction ---')
    rows = [(.5, 1.1, 0, '0.21180194'), (.5, 1.2, 0, '0.19131949'), (.5, 4/3, 0, '0.18256153'),
            (.5, 4/3, 1, '0.16299101'), (.25, 1.6, 0, '0.46992469'), (.25, 1.6, 1, '0.41400623'),
            (.5, 1.4, 0, '0.18780727'), (.5, 1.42, 0, '0.19194307'),
            (.5, 1.42, 1, '(g-1)^2=0.1764'), (.5, 1.5, 0, '(g-1)^2=0.25'), (.25, 1.72, 0, '(g-1)^2=0.5184'),
            (.5, 1.4135, 1, '>=0.1710020 (T5)'), (.5, 1.12, 1, '>=0.2024465 (T5)'), (.25, 1.67, 0, '>=0.4741939 (T5)')]
    for q, gm, cv, ref in rows:
        v, Lb = Phi(q, gm, bool(cv))
        g = (GeoCvx if cv else Geo)(q, Lb) if Lb > 0 else None
        br = E_exact(g, gm, True)[1] if g else '-'
        print('q=%.2f g=%.4f %s  Phi=%.10f  L*=%.6f (Lmax=%.3f) branch=%s  1D=%.4f  paper=%s' % (
            q, gm, 'CVX ' if cv else 'NCVX', v, Lb, (1 - q) / q, br, max(1 - gm * q, gm - 1) ** 2, ref))
