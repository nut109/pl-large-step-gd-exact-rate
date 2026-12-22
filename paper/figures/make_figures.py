#!/usr/bin/env python3
"""Generate the two figures of the paper as self-contained LaTeX (TikZ / pgfplots, inline coordinates).

    python3 paper/figures/make_figures.py            # from the repository root

writes, next to this script,

    fig_geometry.tex   to-scale picture of the reduced planar problem (Sections 2-5 of the paper)
    fig_rate.tex       Phi, Phi^CVX, the 1D lower bound and the Cortild-Ketels upper bound against gamma

Every plotted number is computed here, in IEEE double precision, from the formulas of
paper/main.tex (the equation labels are quoted in the comments).  The figures are illustrations,
not certificates.  The implementation is self-contained (standard library and scipy only); it
shares no code with code/ or independent_checks/.

Before writing anything the script checks its own Phi and Phi^CVX
  * against every certified enclosure for q = 1/2 and q = 1/4 that it finds in logs/*.log,
  * against the closed forms on Phase III, and
  * against the ordering  1D bound <= Phi^CVX <= Phi <= Cortild-Ketels bound  on the plotted grid,
and the plotted geometric objects against the identities of Theorems 3.1, 4.1 and 5.1.  If a check
fails nothing is written and the exit status is non-zero.  (`--no-validate` skips the log
comparison; the other checks are always run.)  The output is deterministic: no randomness, no
time stamps.

Preamble lines needed by the two generated files:
    \\usepackage{pgfplots}
    \\pgfplotsset{compat=1.18}
"""
import argparse
import math
import os
import re
import sys

from scipy.optimize import brentq, minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


# ======================================================================================
#  Formulas of the paper
# ======================================================================================

def _clip1(x):
    return 1.0 if x > 1.0 else (-1.0 if x < -1.0 else x)


class Obstacle:
    """Nonconvex obstacle curve zbar(s), s in [0, L]  (Section 3, eqs. (3.1)-(3.4), Theorem 3.1)."""

    convex = False

    def __init__(self, q, L):
        self.q, self.L = q, L
        self.qt = q / (1.0 - q)                                   # q~ = q / (1 - q)
        self.A = 1.0 + 0.5 * self.qt * L * L                      # (3.1)
        self.alq = 2.0 * q / (1.0 + q)                            # alpha_q
        self.c = math.sqrt(self.qt * (self.qt + 0.5) / self.A)    # (3.1)
        self.FL = self.F(L)
        # first vertical tangent s_cut, eq. (3.8); the two-branch objective lives on (0, s_cut]
        delta = math.sqrt(self.alq) * math.asin(_clip1(self.qt * L))
        self.s_end = (2.0 * L * math.sin(0.5 * delta) ** 2
                      + math.sqrt(max(0.0, 1.0 - (self.c * L) ** 2)) / self.c * math.sin(delta))

    def Rbar(self, s):                                            # (3.2)
        return 2.0 * math.sqrt(1.0 + 0.5 * self.qt * s * (2.0 * self.L - s))

    def dRbar(self, s):                                           # Rbar' = 2 q~ (L - s) / Rbar
        return 2.0 * self.qt * (self.L - s) / self.Rbar(s)

    def F(self, tau):                                             # (3.3)
        x = _clip1(self.c * tau)
        ra = math.sqrt(self.alq)
        return math.asin(x) / ra - math.atan2(ra * x, math.sqrt(max(0.0, 1.0 - x * x)))

    def abar(self, s):                                            # (3.4)
        return self.FL - self.F(self.L - s)

    def z(self, s):                                               # (3.4)
        R, a = self.Rbar(s), self.abar(s)
        return (2.0 - R * math.cos(a), R * math.sin(a))

    def Theta(self, s):                                           # Theta = abar - arcsin(Rbar')
        return self.abar(s) - math.asin(_clip1(self.dRbar(s)))

    def T(self, s):                                               # (3.5)
        t = self.Theta(s)
        return (math.sin(t), math.cos(t))

    def N(self, s):                                               # (3.5)
        t = self.Theta(s)
        return (math.cos(t), -math.sin(t))


class ObstacleCvx:
    """Convex half-space obstacle curve zbar_cvx(s)  (Section 9, eqs. (9.1)-(9.2), Theorem 9.1)."""

    convex = True

    def __init__(self, q, L):
        self.q, self.L = q, L
        self.qt = q / (1.0 - q)
        self.aL = math.asin(_clip1(self.qt * L))
        self.s_end = L                                            # unique vertical tangent at s = L (role of s_cut)

    def theta(self, s):
        return math.asin(_clip1(self.qt * (self.L - s)))

    def z(self, s):
        qt, L, aL, t = self.qt, self.L, self.aL, self.theta(s)
        x = -qt * L * s + 0.5 * qt * s * s                                            # (9.1)
        y = ((aL + math.sin(aL) * math.cos(aL)) - (t + math.sin(t) * math.cos(t))) / (2.0 * qt)  # (9.2)
        return (x, y)

    def T(self, s):
        t = self.theta(s)
        return (-math.sin(t), math.cos(t))

    def N(self, s):
        t = self.theta(s)
        return (math.cos(t), math.sin(t))


def e_exact(g, gamma):
    """Two-branch objective E_exact(gamma, q, L) of Theorem 3.1(3) (Theorem 9.1(1) in the convex class).

    Returns (E, branch, u0, s_star, R_d) with branch 'B' (arc plus tangent ray) or 'A' (pure arc);
    R_d is None on Branch A.
    """
    qt, L = g.qt, g.L
    x1 = 1.0 - gamma                                              # x_1 = (1 - gamma, 0)

    def chi(u):                                                   # <zbar(u) - x_1, N(u)>
        z, n = g.z(u), g.N(u)
        return (z[0] - x1) * n[0] + z[1] * n[1]

    def dH(s):                                                    # H'(s) = -q~ (L - s) + xi(s)
        z, t = g.z(s), g.T(s)
        return -qt * (L - s) + (z[0] - x1) * t[0] + z[1] * t[1]

    def H(s):                                                     # H(s)
        z = g.z(s)
        return 0.5 * qt * (L - s) ** 2 + 0.5 * ((z[0] - x1) ** 2 + z[1] ** 2)

    lo = 1e-12 * L
    hi = g.s_end
    ud = None
    if chi(hi) < 0.0:                                             # chi > 0 on (0, u_d), < 0 after
        ud = brentq(chi, lo, hi, xtol=1e-15, rtol=1e-15, maxiter=200)
        zd = g.z(ud)
        Rd = math.hypot(zd[0] - x1, zd[1])
        if Rd <= qt * (L - ud):                                   # Branch B
            s_star = (qt * L + ud - Rd) / (1.0 + qt)
            return 0.5 * g.q * (Rd + L - ud) ** 2, 'B', ud, s_star, Rd
    umax = hi if ud is None else ud                               # Branch A
    s_star = brentq(dH, lo, umax, xtol=1e-15, rtol=1e-15, maxiter=200)
    return H(s_star), 'A', s_star, s_star, None


def ratio(q, gamma, L, convex=False):
    """R(gamma, q, L) = E_exact / (1/2 + q~ L^2 / 2), with R(gamma, q, 0) = (gamma - 1)^2."""
    if L <= 0.0:
        return (gamma - 1.0) ** 2
    g = ObstacleCvx(q, L) if convex else Obstacle(q, L)
    return e_exact(g, gamma)[0] / (0.5 + 0.5 * g.qt * L * L)


def phi(q, gamma, convex=False, n=240):
    """Phi(gamma, q) = max_{L in [0, 1/q~]} R(gamma, q, L)   (eq. (1.5); Phi^CVX if convex=True).

    Uniform grid of n points on (0, 1/q~] followed by a bounded local refinement around every grid
    local maximum, and comparison with the L = 0 value (gamma - 1)^2.  Returns (Phi, L_star).
    """
    Lmax = (1.0 - q) / q
    Ls = [Lmax * i / n for i in range(1, n + 1)]
    vals = [ratio(q, gamma, L, convex) for L in Ls]
    best, Lbest = (gamma - 1.0) ** 2, 0.0
    for i, v in enumerate(vals):
        left = vals[i - 1] if i > 0 else -math.inf
        right = vals[i + 1] if i + 1 < n else -math.inf
        if v < left or v < right:
            continue
        if v > best:
            best, Lbest = v, Ls[i]
        a = Ls[i - 1] if i > 0 else 1e-9 * Lmax
        b = Ls[i + 1] if i + 1 < n else Lmax
        res = minimize_scalar(lambda L: -ratio(q, gamma, L, convex), bounds=(a, b),
                              method='bounded', options={'xatol': 1e-12 * Lmax, 'maxiter': 200})
        if -res.fun > best:
            best, Lbest = -res.fun, float(res.x)
    return best, Lbest


def one_dim_bound(q, gamma):                                      # (1.2)
    return max(1.0 - gamma * q, gamma - 1.0) ** 2


def ck_bound(q, gamma):                                           # (1.3), Cortild-Ketels Theorem 3.1
    return 1.0 - gamma * q * (3.0 - gamma - q)


def gamma_cusp(q):                                                # (1.4)
    return 2.0 / (1.0 + q)


def gamma_cvx(q):                                                 # (1.4)
    return (2.0 * q - 1.0 + math.sqrt(1.0 + 4.0 * q - 4.0 * q * q)) / (2.0 * q)


def gamma_ncvx(q):                                                # (1.4)
    return 0.5 * (1.0 + math.sqrt((9.0 - 7.0 * q) / (1.0 + q)))


def gamma_cvx_opt(q):
    """Optimal convex stepsize of Theorem 10.1: 1 + (1-q)/(2q) cos(2 a*), pi/4 - a* = q~ tan a*."""
    qt = q / (1.0 - q)
    a = brentq(lambda t: 0.25 * math.pi - t - qt * math.tan(t), 0.0, 0.25 * math.pi, xtol=1e-16)
    return 1.0 + (1.0 - q) / (2.0 * q) * math.cos(2.0 * a), math.tan(a) ** 2


# ======================================================================================
#  Validation
# ======================================================================================

def _frac(s):
    s = s.strip()
    if '/' in s:
        a, b = s.split('/')
        return float(a) / float(b)
    return float(s)


def read_certified(logdir):
    """Collect the certified statements about Phi / Phi^CVX at q in {1/2, 1/4} from logs/*.log.

    Each item is (kind, q, gamma, convex, lo, hi, source):
      'encl'  Phi(gamma, q) in [lo, hi]                      (global branch and bound)
      'slice' R(gamma, q, L) in [lo, hi] at L = extra         (a fixed-L slice)
      'sup'   sup_{L >= Lmin} R <= hi  (Phase III; Phi = (gamma-1)^2 by Theorem 6.1)
      'min'   min_gamma Phi in [lo, hi]                       (gamma is None)
      'wit'   Phi(gamma, q) >= lo                             (certified explicit witness function)
    """
    items = []

    def add(kind, q, gamma, convex, lo, hi, src, extra=None):
        if abs(q - 0.5) < 1e-12 or abs(q - 0.25) < 1e-12:
            items.append(dict(kind=kind, q=q, gamma=gamma, convex=convex, lo=lo, hi=hi, src=src, extra=extra))

    def lines(name):
        path = os.path.join(logdir, name)
        if not os.path.exists(path):
            return []
        with open(path) as fh:
            return fh.read().splitlines()

    num = r'([0-9]+(?:/[0-9]+)?)'
    iv = r'\[([0-9.]+), ([0-9.]+)\]'

    # --- Stack A core -----------------------------------------------------------------
    for ln in lines('certify_exact.log'):
        m = re.search(r'L6_BENCH_R2_(N?CVX)_(\d+)_(\d+)_(\d+)_(\d+)(?:_TRUE_SUP)? \| encl=' + iv, ln)
        if m:
            add('encl', int(m[2]) / int(m[3]), int(m[4]) / int(m[5]), m[1] == 'CVX',
                float(m[6]), float(m[7]), 'certify_exact.log')
        m = re.search(r'L6_BENCH_NCVX_(\d+)_(\d+)_(\d+)_(\d+)_L(\d+)_(\d+)_SLICE \| R\(L=[0-9/]+\)=' + iv, ln)
        if m:
            add('slice', int(m[1]) / int(m[2]), int(m[3]) / int(m[4]), False, float(m[7]), float(m[8]),
                'certify_exact.log', extra=int(m[5]) / int(m[6]))
        m = re.search(r'L6_BENCH_R3_(N?CVX)_(\d+)_(\d+)_(\d+)_(\d+) \|.*B&B sup over L in \[' + num +
                      r',' + num + r'\] <= ([0-9.]+)', ln)
        if m:
            add('sup', int(m[2]) / int(m[3]), int(m[4]) / int(m[5]), m[1] == 'CVX', None, float(m[8]),
                'certify_exact.log', extra=_frac(m[6]))
        m = re.search(r'L6_WITNESS_\d+_.*?(N?CVX)?_?[A-Z_]*?_(\d+)_(\d+)_(\d+)_(\d+) \|.*ratio=([0-9.]+)', ln)
        if m:
            convex = ('_CVX_' in ln or '_C3_RAMP_' in ln) and '_NCVX_' not in ln
            add('wit', int(m[2]) / int(m[3]), int(m[4]) / int(m[5]), convex, float(m[6]), None,
                'certify_exact.log')

    # --- Stack B core -----------------------------------------------------------------
    for ln in lines('verify_cross_check.log'):
        m = re.search(r'R2 (N?CVX)\s+\(' + num + r', ' + num + r'\)[^:]*: ' + iv, ln)
        if m:
            add('encl', _frac(m[2]), _frac(m[3]), m[1] == 'CVX', float(m[4]), float(m[5]),
                'verify_cross_check.log')
        m = re.search(r'NCVX \(' + num + r', ' + num + r'\) L=' + num + r' slice\s*: ' + iv, ln)
        if m:
            add('slice', _frac(m[1]), _frac(m[2]), False, float(m[4]), float(m[5]),
                'verify_cross_check.log', extra=_frac(m[3]))
        m = re.search(r'R3 (N?CVX)\s+\(' + num + r', ' + num + r'\)\s*: sup_\{L in \[([0-9.]+), 1/qt\]\} R <= ([0-9.]+)', ln)
        if m:
            add('sup', _frac(m[2]), _frac(m[3]), m[1] == 'CVX', None, float(m[5]),
                'verify_cross_check.log', extra=float(m[4]))
        m = re.search(r'\[PASS\] (C\^3 rational ramp at|CVX|NCVX)\s*\(' + num + r', ?' + num + r'\).*ratio in ' + iv, ln)
        if m:
            add('wit', _frac(m[2]), _frac(m[3]), m[1] != 'NCVX', float(m[4]), None, 'verify_cross_check.log')

    # --- extension stacks ---------------------------------------------------------------
    for ln in lines('verify_cross_check_ext.log'):
        m = re.search(r'\[PASS\] q=' + num + r' Phi\^CVX B&B\s+in ' + iv, ln)
        if m:
            q = _frac(m[1])
            add('encl', q, gamma_cvx_opt(q)[0], True, float(m[2]), float(m[3]),
                'verify_cross_check_ext.log (at gamma_CVX^*(q))')
        m = re.search(r'\[PASS\] (N?CVX) .*?\(' + num + r', ' + num + r'\) \[N=\d+\]: ratio in ' + iv, ln)
        if m:
            add('wit', _frac(m[2]), _frac(m[3]), m[1] == 'CVX', float(m[4]), None, 'verify_cross_check_ext.log')
    for ln in lines('certify_exact_ext.log'):
        m = re.search(r'EXT_A_(?:L7_)?WITNESS_([A-Z0-9_]*?)_(\d+)_(\d+)_(\d+)_(\d+) \|.*ratio(?:_lb)?=([0-9.]+)', ln)
        if m:
            add('wit', int(m[2]) / int(m[3]), int(m[4]) / int(m[5]), 'NCVX' not in m[1], float(m[6]), None,
                'certify_exact_ext.log')

    # --- min over gamma (both add-on stacks) ---------------------------------------------
    for name in ('certify_gamma_opt.log', 'verify_cross_check_gamma.log'):
        for ln in lines(name):
            m = re.search(r'CVX_MIN_OVER_GAMMA_Q_\d+_\d+ \| q=' + num + r': min_gamma rho_cvx in ' + iv, ln)
            if m and 'NCVX_MIN' not in ln:
                add('min', _frac(m[1]), None, True, float(m[2]), float(m[3]), name)
            m = re.search(r'NCVX_MIN_OVER_GAMMA_Q_\d+_\d+ \| q=' + num + r': min_gamma rho in ' + iv +
                          r'.*?B&B at gamma_c=([0-9.]+)', ln)
            if m:
                add('min', _frac(m[1]), None, False, float(m[2]), float(m[3]), name, extra=float(m[4]))
    return items


def _dev(v, lo, hi):
    """Distance from v to the interval [lo, hi] (either end may be None)."""
    d = 0.0
    if lo is not None:
        d = max(d, lo - v)
    if hi is not None:
        d = max(d, v - hi)
    return d


def validate_against_logs(logdir, tol=1e-7, n=1200, verbose=True):
    items = read_certified(logdir)
    if not items:
        print('validation: no certified log lines found under %s -- skipped' % logdir)
        return True, 0.0, 0
    worst, ok = 0.0, True
    cache = {}

    def P(q, gamma, convex):
        key = (q, gamma, convex)
        if key not in cache:
            cache[key] = phi(q, gamma, convex, n=n)[0]
        return cache[key]

    print('validation against the certified logs (q = 1/2 and q = 1/4), L-grid n = %d:' % n)
    for it in items:
        q, convex, kind = it['q'], it['convex'], it['kind']
        tag = 'Phi^CVX' if convex else 'Phi    '
        if kind in ('encl', 'wit'):
            v = P(q, it['gamma'], convex)
            what = '%s(%.10g, %g)' % (tag, it['gamma'], q)
        elif kind == 'slice':
            v = ratio(q, it['gamma'], it['extra'], convex)
            what = 'R(%.10g, %g, L=%g)' % (it['gamma'], q, it['extra'])
        elif kind == 'sup':
            Lmax, Lmin = (1.0 - q) / q, it['extra']
            v = max(ratio(q, it['gamma'], Lmin + (Lmax - Lmin) * i / 400, convex) for i in range(401))
            what = 'sup_{L>=%g} R^%s(%.10g, %g, L)' % (Lmin, 'CVX' if convex else 'PL', it['gamma'], q)
            # Phase III: the formula must return exactly the L = 0 value
            vphi = P(q, it['gamma'], convex)
            d3 = abs(vphi - (it['gamma'] - 1.0) ** 2)
            worst = max(worst, d3)
            if d3 > 1e-12:
                ok = False
                print('  FAIL  %s(%.10g, %g) = %.15g != (gamma-1)^2' % (tag, it['gamma'], q, vphi))
        elif kind == 'min':
            if convex:
                g0 = gamma_cvx_opt(q)[0]
            else:
                g0 = it['extra']
            res = minimize_scalar(lambda g: phi(q, g, convex, n=240)[0], bounds=(g0 - 0.02, g0 + 0.02),
                                  method='bounded', options={'xatol': 1e-7})
            v = min(res.fun, P(q, g0, convex))
            what = 'min_gamma %s(gamma, %g) [argmin %.6f]' % (tag, q, res.x)
        d = _dev(v, it['lo'], it['hi'])
        worst = max(worst, d)
        good = d <= tol
        ok = ok and good
        if verbose or not good:
            rng = '[%s, %s]' % ('%.14f' % it['lo'] if it['lo'] is not None else '-inf',
                                '%.14f' % it['hi'] if it['hi'] is not None else '+inf')
            print('  %s  %-42s = %.12f  certified %s  dev %.1e  (%s, %s)' % (
                'ok  ' if good else 'FAIL', what, v, rng, d, kind, it['src']))
    n2 = sum(1 for it in items if it['kind'] in ('encl', 'slice', 'min'))
    print('  -> %d statements (%d two-sided enclosures); largest deviation from a certified interval: %.3e '
          '(tolerance %.0e)' % (len(items), n2, worst, tol))
    return ok, worst, len(items)


# ======================================================================================
#  Figure 2: rate against gamma
# ======================================================================================

def rate_data(q, npts=200):
    """Grid on [1, 2-q]: npts+1 uniform points plus the three break points of the curves."""
    g0, g1 = 1.0, 2.0 - q
    gs = sorted(set([g0 + (g1 - g0) * i / npts for i in range(npts + 1)]
                    + [gamma_cusp(q), gamma_cvx(q), gamma_ncvx(q)]))
    rows = []
    for g in gs:
        if g == g0 or g == g1:
            # End points of the open interval (1, 2-q), where the variational formula is not
            # defined: both rates equal max{1 - gamma q, gamma - 1}^2 = (1 - q)^2 there
            # (Phases I and III of Theorem 1.1(II)).  check_grid() verifies numerically that Phi
            # and Phi^CVX tend to this value from inside the interval at both ends.
            p = pc = one_dim_bound(q, g)
        else:
            p = phi(q, g, False)[0]
            pc = phi(q, g, True)[0]
        rows.append((g, p, pc, one_dim_bound(q, g), ck_bound(q, g)))
    return rows


def check_grid(q, rows, tol=1e-12):
    """Closed forms on Phase III and the ordering 1D <= Phi^CVX <= Phi <= CK on the plotted grid."""
    ok = True
    gc, gn = gamma_cvx(q), gamma_ncvx(q)
    worst_order = math.inf
    dev3 = 0.0
    strict2 = math.inf
    for g, p, pc, b1, ck in rows:
        worst_order = min(worst_order, pc - b1, p - pc, ck - p)
        if g >= gn:
            dev3 = max(dev3, abs(p - (g - 1.0) ** 2))
        if g >= gc:
            dev3 = max(dev3, abs(pc - (g - 1.0) ** 2))
        if 1.0 < g < gn - 1e-3:
            strict2 = min(strict2, p - b1)
    if worst_order < -tol or dev3 > tol or strict2 <= 0.0:
        ok = False
    # continuity at the two end points gamma -> 1+ and gamma -> (2-q)-
    eps = 1e-7
    c1 = max(abs(phi(q, g, False)[0] - (1.0 - q) ** 2) for g in (1.0 + eps, 2.0 - q - eps))
    c2 = max(abs(phi(q, g, True)[0] - (1.0 - q) ** 2) for g in (1.0 + eps, 2.0 - q - eps))
    if max(c1, c2) > 1e-5:
        ok = False
    print('grid checks q = %g (%d points): min slack in 1D <= Phi^CVX <= Phi <= CK: %.3e;  '
          'max |Phi - (gamma-1)^2| beyond the phase boundaries: %.1e;  '
          'min (Phi - 1D) on Phase II grid: %.3e;  |Phi - (1-q)^2| at 1e-7 inside either end point: '
          '%.1e (CVX %.1e)  -> %s'
          % (q, len(rows), worst_order, dev3, strict2, c1, c2, 'ok' if ok else 'FAIL'))
    return ok


def fmt(x):
    """6 significant digits, plain decimal notation."""
    s = '%.6g' % x
    if 'e' in s:
        s = ('%.10f' % x).rstrip('0').rstrip('.')
    if s == '-0':
        s = '0'
    return s


def coords(pairs, per_line=6, indent='      '):
    out = []
    for i in range(0, len(pairs), per_line):
        out.append(indent + ' '.join('(%s,%s)' % (fmt(x), fmt(y)) for x, y in pairs[i:i + per_line]))
    return '\n'.join(out)


# Okabe-Ito colour-blind-safe palette (RGB 0-255); each curve also has its own line style.
PALETTE = (
    ('figblue', (0, 114, 178)),
    ('figvermilion', (213, 94, 0)),
    ('figgreen', (0, 158, 115)),
    ('figgray', (110, 110, 110)),
)


def colour_defs():
    return '\n'.join('\\definecolor{%s}{RGB}{%d,%d,%d}' % (n, r, g, b) for n, (r, g, b) in PALETTE)


def rate_figure(qs=((0.5, '1/2'), (0.25, '1/4')), npts=200):
    """Returns (ok, LaTeX source of fig_rate.tex)."""
    ok = True
    panels = []
    for q, qname in qs:
        rows = rate_data(q, npts)
        ok = check_grid(q, rows) and ok
        panels.append((q, qname, rows))

    width = '0.485\\textwidth'
    out = []
    out.append('% Generated by paper/figures/make_figures.py -- do not edit by hand.')
    out.append('% Needs \\usepackage{pgfplots} and \\pgfplotsset{compat=1.18} in the preamble.')
    out.append('% Curves: double-precision evaluation of the formulas of the paper (illustration, not a certificate).')
    out.append('\\begin{figure}[t]')
    out.append('\\centering')
    out.append(colour_defs())
    out.append('\\pgfplotsset{ratefig/.style={')
    out.append('    width=%s, height=0.40\\textwidth,' % width)
    out.append('    xlabel={step size $\\gamma$},')
    out.append('    tick label style={font=\\footnotesize}, label style={font=\\footnotesize},')
    out.append('    title style={font=\\footnotesize, at={(0,1)}, anchor=south west, inner xsep=0pt, yshift=-1pt},')
    out.append('    xticklabel style={/pgf/number format/fixed, /pgf/number format/precision=2},')
    out.append('    yticklabel style={/pgf/number format/fixed, /pgf/number format/precision=2},')
    out.append('    scaled ticks=false, tick align=outside, tick pos=left,')
    out.append('    axis line style={line width=0.4pt}, tick style={line width=0.4pt, black},')
    out.append('    clip=false, enlargelimits=false,')
    out.append('    legend columns=2, legend cell align=left,')
    out.append('    legend style={draw=none, fill=none, font=\\footnotesize, column sep=6pt,')
    out.append('                  /tikz/every even column/.append style={column sep=18pt}}}}')
    for k, (q, qname, rows) in enumerate(panels):
        gc, gn = gamma_cvx(q), gamma_ncvx(q)
        lo = min(r[3] for r in rows)
        hi = max(max(r[1], r[4]) for r in rows)
        step = 0.02 if hi - lo < 0.2 else 0.05
        ymin = math.floor((lo - 0.25 * step) / step) * step
        ymax = math.ceil((hi + 0.25 * step) / step) * step
        opts = ['ratefig', 'title={(%s) $q=%s$}' % ('ab'[k], qname),
                'xmin=1, xmax=%s' % fmt(2.0 - q), 'ymin=%s, ymax=%s' % (fmt(ymin), fmt(ymax))]
        if k == 0:
            opts.append('ylabel={one-step contraction factor}')
            opts.append('legend to name=leg:rate')
        out.append('\\begin{tikzpicture}')
        out.append('\\begin{axis}[%s]' % ',\n    '.join(opts))
        # phase boundaries
        for gval, style, lab, anchor in ((gc, 'densely dashed', '$\\gcvx$', 'south east'),
                                         (gn, 'solid', '$\\gncvx$', 'south west')):
            out.append('  \\draw[figgray, line width=0.4pt, %s] (axis cs:%s,%s) -- (axis cs:%s,%s)'
                       % (style, fmt(gval), fmt(ymin), fmt(gval), fmt(ymax)))
            out.append('    node[anchor=%s, inner sep=1.5pt, font=\\scriptsize, text=black] {%s};' % (anchor, lab))
        series = (
            (4, 'figgreen, line width=0.8pt, dash dot', '$1-\\gamma q(3-\\gamma-q)$ \\ (Cortild--Ketels bound~\\eqref{eq:ck-bound})'),
            (1, 'figblue, line width=1.4pt', '$\\Phi(\\gamma,q)=\\rho_{\\mathrm{PL}}(\\gamma,q)$'),
            (2, 'figvermilion, line width=1.0pt, dashed', '$\\Phi^{\\mathrm{CVX}}(\\gamma,q)=\\rho_{\\mathrm{PL}}^{\\mathrm{cvx}}(\\gamma,q)$'),
            (3, 'black, line width=0.6pt, densely dotted', '$\\max\\{1-\\gamma q,\\,\\gamma-1\\}^2$ \\ ($d=1$ rate~\\eqref{eq:1d-lb})'),
        )
        if k == 0:                         # legend in reading order, independent of the drawing order
            for col in (1, 2, 3, 4):
                style, name = [(st, nm) for c, st, nm in series if c == col][0]
                out.append('  \\addlegendimage{%s}' % style)
                out.append('  \\addlegendentry{%s}' % name)
        for col, style, name in series:
            out.append('  \\addplot[%s, forget plot] coordinates {' % style)
            out.append(coords([(r[0], r[col]) for r in rows]))
            out.append('  };')
        out.append('\\end{axis}')
        out.append('\\end{tikzpicture}' + ('\\hfill' if k == 0 else ''))
    out.append('')
    out.append('\\smallskip')
    out.append('\\pgfplotslegendfromname{leg:rate}')
    out.append('\\caption{Worst-case one-step contraction factor against the step size $\\gamma\\in(1,2-q)$ for '
               '$q=1/2$ and $q=1/4$: the exact rate $\\Phi(\\gamma,q)$ of Theorem~\\ref{thm:MAIN}, the exact '
               'convex-class rate $\\Phi^{\\mathrm{CVX}}(\\gamma,q)$ of Theorem~\\ref{thm:L7}, the one-dimensional '
               'lower bound~\\eqref{eq:1d-lb}, and the Cortild--Ketels upper bound~\\eqref{eq:ck-bound}; the vertical '
               'lines mark the phase boundaries $\\gcvx(q)$ (dashed) and $\\gncvx(q)$ (solid) of~\\eqref{eq:crit-def}. '
               'The curves are computed in double precision from the formulas of the paper '
               '(\\texttt{paper/figures/make\\_figures.py}); they are illustrations, not certificates.}')
    out.append('\\label{fig:rate}')
    out.append('\\end{figure}')
    return ok, '\n'.join(out) + '\n'


# ======================================================================================
#  Figure 1: geometry of the reduced planar problem
# ======================================================================================

def geometry_data(q, gamma, L):
    """All objects of the picture, from Sections 3-5 of the paper, for one triple (q, gamma, L)."""
    g = Obstacle(q, L)
    E, branch, u0, s_star, Rd = e_exact(g, gamma)
    qt = g.qt
    d = dict(q=q, gamma=gamma, L=L, g=g, E=E, branch=branch, u0=u0, s_star=s_star, Rd=Rd,
             s_cut=g.s_end, R=E / (0.5 + 0.5 * qt * L * L))
    z0, T0 = g.z(u0), g.T(u0)
    d['x0'] = (1.0, 0.0)
    d['x1'] = (1.0 - gamma, 0.0)
    d['z0'] = z0
    d['vstar'] = (z0[0] + (s_star - u0) * T0[0], z0[1] + (s_star - u0) * T0[1])   # v^* of Theorem 5.1(3)
    d['pend'] = (z0[0] + (L - u0) * T0[0], z0[1] + (L - u0) * T0[1])              # minimiser of f_{q,L,u0}
    d['zs'] = g.z(s_star)
    d['zcut'] = g.z(g.s_end)
    d['zL'] = g.z(L)
    d['theta0'] = 0.5 * math.pi + math.asin(_clip1(qt * L))                       # Section 4
    return d


def obstacle_points(g, a, b, n, square=False):
    """zbar(s) for s from a to b; with square=True the nodes cluster at a (where the curvature
    is unbounded when a = 0 and L = 1/q~)."""
    pts = []
    for i in range(n + 1):
        t = i / n
        if square:
            t = t * t
        pts.append(g.z(a + (b - a) * t))
    return pts


def sphere_arc(R, a0, a1, n):
    """Arc {(2 - R cos a, R sin a)} of the sphere of radius R about 2 e_1."""
    return [(2.0 - R * math.cos(a0 + (a1 - a0) * i / n), R * math.sin(a0 + (a1 - a0) * i / n))
            for i in range(n + 1)]


def front_points(d, t, n_inv=80, n_cap=24):
    """Level set {T_arr = t} of the arrival time of Section 4, from (-t, 0) to zbar(t):
    the cap t (cos th, sin th), th in [theta_0, pi], followed by the involute zbar(u) + (t - u) T(u)."""
    g = d['g']
    pts = []
    th0 = d['theta0']
    if math.pi - th0 > 1e-9:
        for i in range(n_cap):
            th = math.pi - (math.pi - th0) * i / n_cap
            pts.append((t * math.cos(th), t * math.sin(th)))
    else:
        pts.append((-t, 0.0))
    for i in range(1, n_inv + 1):
        u = t * (i / n_inv) ** 2
        z, T = g.z(u), g.T(u)
        pts.append((z[0] + (t - u) * T[0], z[1] + (t - u) * T[1]))
    return pts


def check_geometry(d):
    """Consistency of the plotted objects with the statements of Theorems 3.1, 4.1 and 5.1."""
    g, L, u0, ss = d['g'], d['L'], d['u0'], d['s_star']
    x1, z0, T0, vs = d['x1'], d['z0'], g.T(u0), d['vstar']
    errs = {}
    # unit speed and the Frenet frame (3.5), by central differences
    h = 1e-6
    worst = 0.0
    for s in (0.15 * L, 0.4 * L, 0.7 * L, 0.9 * L):
        a, b = g.z(s + h), g.z(s - h)
        dz = ((a[0] - b[0]) / (2 * h), (a[1] - b[1]) / (2 * h))
        worst = max(worst, abs(dz[0] - g.T(s)[0]), abs(dz[1] - g.T(s)[1]))
    errs["|zbar' - T|"] = worst
    errs['|Theta(s_cut)|'] = abs(g.Theta(d['s_cut']))
    errs['| |zbar(s*)-2e1| - Rbar(s*) |'] = abs(math.hypot(d['zs'][0] - 2.0, d['zs'][1]) - g.Rbar(ss))
    # detachment: zbar(u0) - x1 = R_d T(u0)   (Theorem 3.1(3))
    errs['|zbar(u0) - x1 - R_d T0|'] = math.hypot(z0[0] - x1[0] - d['Rd'] * T0[0], z0[1] - d['Rd'] * T0[1])
    # E_exact = q~/2 (L - s*)^2 + 1/2 |v* - x1|^2   (Theorem 5.1(3))
    e2 = 0.5 * g.qt * (L - ss) ** 2 + 0.5 * ((vs[0] - x1[0]) ** 2 + vs[1] ** 2)
    errs['|E_exact - (q~/2 (L-s*)^2 + |v*-x1|^2/2)|'] = abs(e2 - d['E'])
    # v* maximises the distance to x1 over the front {T_arr = s*}   (Theorem 4.1(3))
    far = max(math.hypot(p[0] - x1[0], p[1]) for p in front_points(d, ss, n_inv=4000))
    errs['max_front |p - x1| - |v* - x1|'] = far - math.hypot(vs[0] - x1[0], vs[1])
    # the front stays outside the sphere of radius Rbar(s*)
    errs['min_front |p - 2e1| - Rbar(s*) (>= 0)'] = min(
        math.hypot(p[0] - 2.0, p[1]) for p in front_points(d, ss, n_inv=4000)) - g.Rbar(ss)
    ok = (d['branch'] == 'B' and errs["|zbar' - T|"] < 1e-8 and errs['|Theta(s_cut)|'] < 1e-12
          and errs['| |zbar(s*)-2e1| - Rbar(s*) |'] < 1e-12 and errs['|zbar(u0) - x1 - R_d T0|'] < 1e-12
          and errs['|E_exact - (q~/2 (L-s*)^2 + |v*-x1|^2/2)|'] < 1e-13
          and errs['max_front |p - x1| - |v* - x1|'] < 1e-9
          and errs['min_front |p - 2e1| - Rbar(s*) (>= 0)'] > -1e-12
          and 0.0 < u0 < ss < d['s_cut'] < L)
    print('geometry checks (q = %g, gamma = %g, L = %g, Branch %s): u0 = %.6f, s* = %.6f, s_cut = %.6f, '
          'R = %.10f' % (d['q'], d['gamma'], L, d['branch'], u0, ss, d['s_cut'], d['R']))
    for k, v in errs.items():
        print('    %-46s %.2e' % (k, v))
    print('    -> %s' % ('ok' if ok else 'FAIL'))
    return ok


def geometry_figure(q=0.5, gamma=1.1, qname='1/2', gname='11/10', Lname='1/\\qt=1'):
    """Returns (ok, LaTeX source of fig_geometry.tex) for the benchmark point (q, gamma) with L = 1/q~."""
    L = (1.0 - q) / q                      # L = 1/q~, the maximiser of R(gamma, q, .) at this benchmark
    d = geometry_data(q, gamma, L)
    ok = check_geometry(d)
    # the triple is the maximiser of R(gamma, q, .): the picture is the extremal configuration
    best, Lbest = phi(q, gamma, False, n=1200)
    if abs(Lbest - L) > 1e-9 or abs(best - d['R']) > 1e-13:
        print('geometry: L = 1/q~ is not the maximiser of R (L* = %.9f)' % Lbest)
        ok = False
    g, u0, ss = d['g'], d['u0'], d['s_star']
    Rs = g.Rbar(ss)
    xmin, xmax, ymax = -0.78, 1.12, 0.90

    def P(pt):
        return '(%s,%s)' % (fmt(pt[0]), fmt(pt[1]))

    def path_of(pts, per_line=6):
        return coords(pts, per_line=per_line, indent='    ')

    a_top = math.asin(ymax / Rs)
    ball = sphere_arc(Rs, 0.0, a_top, 48)
    arc0 = sphere_arc(2.0, 0.0, math.asin(ymax / 2.0), 40)
    front_s = front_points(d, ss)
    front_u = front_points(d, u0)
    lens_arc = sphere_arc(Rs, g.abar(ss), 0.0, 30)
    arc_a = obstacle_points(g, 0.0, u0, 60, square=True)
    arc_b = obstacle_points(g, u0, L, 60)

    o = []
    o.append('% Generated by paper/figures/make_figures.py -- do not edit by hand.')
    o.append('% Needs \\usepackage{pgfplots} (or \\usepackage{tikz}) in the preamble.')
    o.append('%% q = %s, gamma = %s, L = 1/q~ = %s:  u_0 = %s, s^* = %s, s_cut = %s, R(gamma,q,L) = %.10f'
             % (qname, gname, fmt(L), fmt(u0), fmt(ss), fmt(d['s_cut']), d['R']))
    o.append('\\begin{figure}[t]')
    o.append('\\centering')
    o.append(colour_defs())
    o.append('\\begin{tikzpicture}[x=8.4cm, y=8.4cm, line cap=round, line join=round, font=\\footnotesize]')
    o.append('  % excluded ball ||p - 2 e_1|| < Rbar(s^*)  (growing-sphere obstacle (2.3) at time s^*), clipped to the frame')
    o.append('  \\fill[black!9] plot coordinates {')
    o.append(path_of(ball))
    o.append('    } -- (%s,%s) -- (%s,0) -- cycle;' % (fmt(xmax), fmt(ymax), fmt(xmax)))
    o.append('  % reachable lens S(s^*) of Section 4')
    o.append('  \\fill[figblue!28] plot coordinates {')
    o.append(path_of(front_s))
    o.append('    } -- plot coordinates {')
    o.append(path_of(lens_arc))
    o.append('    } -- cycle;')
    o.append('  % e_1-axis')
    o.append('  \\draw[line width=0.4pt] (%s,0) -- (%s,0);' % (fmt(xmin), fmt(xmax)))
    o.append('  % spheres ||p - 2 e_1|| = Rbar(0) = 2 and ||p - 2 e_1|| = Rbar(s^*)')
    o.append('  \\draw[black!55, line width=0.5pt, densely dashed] plot coordinates {')
    o.append(path_of(arc0))
    o.append('    };')
    o.append('  \\draw[black!55, line width=0.5pt] plot coordinates {')
    o.append(path_of(ball))
    o.append('    };')
    o.append('  % involute fronts {T_arr = u_0} and {T_arr = s^*}')
    for pts in (front_u, front_s):
        o.append('  \\draw[figvermilion, line width=0.8pt, dash pattern=on 4pt off 1.5pt on 0.8pt off 1.5pt] plot coordinates {')
        o.append(path_of(pts))
        o.append('    };')
    o.append('  % obstacle curve zbar(s), u_0 <= s <= L')
    o.append('  \\draw[black, line width=0.8pt, dashed] plot coordinates {')
    o.append(path_of(arc_b))
    o.append('    };')
    o.append('  % vertical tangent at s_cut')
    zc = d['zcut']
    o.append('  \\draw[black, line width=0.4pt] (%s,%s) -- (%s,%s);' % (fmt(zc[0]), fmt(zc[1] - 0.11), fmt(zc[0]), fmt(zc[1] + 0.11)))
    o.append('  % tangent line from x_1 to the detachment point z_0 = zbar(u_0)')
    o.append('  \\draw[black, line width=0.6pt, densely dotted] %s -- %s;' % (P(d['x1']), P(d['z0'])))
    o.append('  % extremal trajectory: arc zbar([0,u_0]) followed by the tangent ray up to p_end')
    o.append('  \\draw[figblue, line width=1.5pt] plot coordinates {')
    o.append(path_of(arc_a))
    o.append('    } -- %s;' % P(d['pend']))
    o.append('  % points')
    for key in ('x0', 'x1', 'z0', 'vstar', 'pend', 'zs', 'zcut', 'zL'):
        o.append('  \\fill %s circle[radius=1.3pt];' % P(d[key]))
    o.append('  \\fill (0,0) circle[radius=1.3pt];')
    o.append('  % labels')
    def arc_x(R, y):                       # abscissa of the sphere of radius R about 2 e_1 at height y
        return 2.0 - math.sqrt(R * R - y * y)

    lab = []
    lab.append('  \\node[below] at (1,0) {$x_0=e_1$};')
    lab.append('  \\node[below, xshift=4pt] at (0,0) {$0$};')
    lab.append('  \\node[below, xshift=-5pt] at %s {$x_1$};' % P(d['x1']))
    lab.append('  \\node[below, xshift=-6pt] at (%s,0) {$\\{\\Tarr=u_0\\}$};' % fmt(-u0))
    lab.append('  \\node[below] at (%s,0) {$\\{\\Tarr=s^*\\}$};' % fmt(-ss))
    lab.append('  \\node[right, xshift=1pt, yshift=-3pt] at %s {$z_0=\\zbar(u_0)$};' % P(d['z0']))
    lab.append('  \\node[left, xshift=-1pt, yshift=2pt] at %s {$v^*$};' % P(d['vstar']))
    lab.append('  \\node[left, xshift=-1pt] at %s {$p_{\\mathrm{end}}$};' % P(d['pend']))
    lab.append('  \\node[right, xshift=1pt] at %s {$\\zbar(s^*)$};' % P(d['zs']))
    lab.append('  \\node[right, xshift=1pt] at (%s,%s) {$\\zbar(s_{\\mathrm{cut}})$};'
               % (fmt(arc_x(Rs, zc[1]) + 0.004), fmt(zc[1])))
    lab.append('  \\node[left, xshift=-1pt] at %s {$\\zbar(L)$};' % P(d['zL']))
    ylens = 0.25 * d['zs'][1]
    xfront = min(p[0] for p in front_s if p[1] >= ylens)
    lab.append('  \\node at (%s,%s) {$S(s^*)$};' % (fmt(0.5 * (xfront + arc_x(Rs, ylens))), fmt(ylens)))
    lab.append('  \\node[right, xshift=1pt] at (%s,%s) {$\\|p-2e_1\\|_2=\\Rbar(0)$};' % (fmt(arc_x(2.0, 0.26)), fmt(0.26)))
    lab.append('  \\node[align=center] at (%s,%s) {$\\|p-2e_1\\|_2<\\Rbar(s^*)$\\\\(excluded at time $s^*$)};'
               % (fmt(0.66), fmt(0.56)))
    o.extend(lab)
    o.append('\\end{tikzpicture}')
    o.append('\\caption{The reduced planar problem of Sections~\\ref{sec:L1}--\\ref{sec:L4}, drawn to scale for '
             '$q=%s$, $\\gamma=%s$, $L=%s$ (the maximizer of $R(\\gamma,q,\\cdot)$ at this benchmark point of '
             'Table~\\ref{tab:benchmarks}; Branch~B, arc plus ray), with $x_0=e_1$ and $x_1=(1-\\gamma)e_1$. '
             'Shown are the obstacle curve $\\zbar(s)$, $0\\le s\\le L$, of~\\eqref{eq:zbar-def} (thick up to the '
             'detachment point $z_0=\\zbar(u_0)$, dashed beyond, with its first vertical tangent at '
             '$\\zbar(s_{\\mathrm{cut}})$); the tangent segment from $z_0$, whose backward extension (dotted) '
             'passes through $x_1$, which contains the point $v^*=z_0+(s^*-u_0)T(u_0)$ of $S(s^*)$ farthest '
             'from $x_1$ (Theorem~\\ref{thm:L3}(3)) and ends at the minimizer $p_{\\mathrm{end}}$ of the extremal '
             'function $f_{q,L,u_0}$ of Theorem~\\ref{thm:L4}; the spheres $\\|p-2e_1\\|_2=\\Rbar(0)$ (dashed) and '
             '$\\|p-2e_1\\|_2=\\Rbar(s^*)$ of the growing-sphere obstacle~\\eqref{eq:growing-sphere}, the ball '
             'excluded at time $s^*$ being shaded gray (its center $2e_1$ lies outside the frame); the involute '
             'fronts $\\{\\Tarr=u_0\\}$ and $\\{\\Tarr=s^*\\}$ (dash-dotted); and the reachable lens $S(s^*)$ of '
             'Section~\\ref{sec:L3} (shaded). All objects are computed in double precision from the formulas of '
             'the paper (\\texttt{paper/figures/make\\_figures.py}); the figure is an illustration, not a '
             'certificate.}' % (qname, gname, Lname))
    o.append('\\label{fig:geometry}')
    o.append('\\end{figure}')
    return ok, '\n'.join(o) + '\n'


# ======================================================================================

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--outdir', default=HERE, help='directory for fig_geometry.tex and fig_rate.tex')
    ap.add_argument('--logdir', default=os.path.join(REPO, 'logs'), help='directory of the certified logs')
    ap.add_argument('--no-validate', action='store_true', help='skip the comparison with the certified logs')
    args = ap.parse_args(argv)

    ok = True
    if not args.no_validate:
        ok = validate_against_logs(args.logdir)[0] and ok
    ok_g, tex_g = geometry_figure()
    ok_r, tex_r = rate_figure()
    if not (ok and ok_g and ok_r):
        print('FAILED: at least one check did not pass; nothing written')
        return 1
    os.makedirs(args.outdir, exist_ok=True)
    for name, tex in (('fig_geometry.tex', tex_g), ('fig_rate.tex', tex_r)):
        with open(os.path.join(args.outdir, name), 'w') as fh:
            fh.write(tex)
        print('wrote %s' % os.path.join(args.outdir, name))
    return 0


if __name__ == '__main__':
    sys.exit(main())
