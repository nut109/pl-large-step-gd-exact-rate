#!/usr/bin/env python3
"""
Tier-1 Dual-Stack Zero-Float Certification & Fuzzing Suite for Blueprint Lemma L6:
  - Stack A: Pure-Python `fractions.Fraction` exact rational arithmetic + outward-rounded
             pure-integer rational interval arithmetic (QInterval), ZERO IEEE-754 floats.
  - Stack B: Independent high-precision directed-rounding `decimal.Decimal` outward
             interval arithmetic (DInterval, ROUND_FLOOR / ROUND_CEILING), ZERO floats.
  - Note on Witness Generation vs Certification:
      Untrusted hint finders (fast search for rational vertex coordinates / root-bracket
      endpoints / dual witness points) NEVER enter any inequality proof. Every mathematical
      claim is independently certified from scratch by BOTH Stack A (pure Fraction) AND
      Stack B (directed-rounding Decimal outward intervals) with ZERO float trust.
  - Part 1: 7 explicit rational d=2 counterexamples across all 3 sub-regimes of
            (1, gamma_crit^{NCVX}(q)), including C^3 rational ramp, Pythagorean-arc
            convex witnesses, and rationalized nonconvex witnesses.
  - Part 2: Rigorous outward-interval branch-and-bound verification of Phi(gamma, q)
            and Phi^{CVX}(gamma, q) over ALL L in (0, 1/qt] across Regimes 1, 2, 3,
            plus 1D exactness rho_PL^{(d=1)}(gamma, q) = max{1 - gamma*q, gamma - 1}^2.
  - Part 3: Independent empirical/adversarial fuzzing of the C^3 ramp, 2D Moreau witnesses,
            and 1D exactness across 2,000+ random 1D functions.
"""

from fractions import Fraction
from decimal import Decimal, Context, ROUND_FLOOR, ROUND_CEILING
import math
import time
from concurrent.futures import ProcessPoolExecutor
import mpmath as mp

# ==============================================================================
# STACK A: PURE-PYTHON EXACT RATIONAL & INTEGER-OUTWARD INTERVAL ARITHMETIC
# (ZERO IEEE-754 FLOATS, ZERO DECIMAL)
# ==============================================================================
Q_SCALE = 10 ** 20  # exact outward rounding denominator for transcendental QInterval ops


def q_floor(x: Fraction, D: int = Q_SCALE) -> Fraction:
    return Fraction((x.numerator * D) // x.denominator, D)


def q_ceil(x: Fraction, D: int = Q_SCALE) -> Fraction:
    return Fraction(-((-x.numerator * D) // x.denominator), D)


def q_isqrt_bounds(x: Fraction, D: int = Q_SCALE):
    """Exact rational outward bracket [lo, hi] for sqrt(x) using math.isqrt (pure integer)."""
    assert x >= 0
    if x == 0:
        return Fraction(0), Fraction(0)
    val_num = x.numerator * D * D
    val_den = x.denominator
    k = math.isqrt(val_num // val_den)
    assert k * k * val_den <= val_num
    lo = Fraction(k, D)
    if k * k * val_den == val_num:
        return lo, lo
    hi = Fraction(k + 1, D)
    assert (k + 1) * (k + 1) * val_den >= val_num
    return lo, hi


class QInterval:
    __slots__ = ("lo", "hi")

    def __init__(self, lo: Fraction, hi: Fraction = None):
        if hi is None:
            hi = lo
        assert isinstance(lo, Fraction) and isinstance(hi, Fraction)
        assert lo <= hi, f"Invalid QInterval: {lo} > {hi}"
        self.lo = lo
        self.hi = hi

    @staticmethod
    def from_frac(f: Fraction):
        return QInterval(f, f)

    def round_out(self, D: int = Q_SCALE):
        if self.lo.denominator > D or self.hi.denominator > D:
            return QInterval(q_floor(self.lo, D), q_ceil(self.hi, D))
        return self

    def __add__(self, other):
        o = other if isinstance(other, QInterval) else QInterval(Fraction(other))
        return QInterval(self.lo + o.lo, self.hi + o.hi).round_out()

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        o = other if isinstance(other, QInterval) else QInterval(Fraction(other))
        return QInterval(self.lo - o.hi, self.hi - o.lo).round_out()

    def __rsub__(self, other):
        return QInterval(Fraction(other)).__sub__(self)

    def __neg__(self):
        return QInterval(-self.hi, -self.lo)

    def __mul__(self, other):
        o = other if isinstance(other, QInterval) else QInterval(Fraction(other))
        ps = (self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi)
        return QInterval(min(ps), max(ps)).round_out()

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        o = other if isinstance(other, QInterval) else QInterval(Fraction(other))
        assert o.lo > 0 or o.hi < 0, f"Division by interval containing 0: [{o.lo}, {o.hi}]"
        inv = QInterval(Fraction(1, 1) / o.hi, Fraction(1, 1) / o.lo).round_out()
        return self * inv

    def __rtruediv__(self, other):
        return QInterval(Fraction(other)) / self

    def sqr(self):
        if self.lo >= 0:
            return QInterval(self.lo * self.lo, self.hi * self.hi).round_out()
        if self.hi <= 0:
            return QInterval(self.hi * self.hi, self.lo * self.lo).round_out()
        return QInterval(Fraction(0), max(self.lo * self.lo, self.hi * self.hi)).round_out()

    def sqrt(self):
        assert self.hi >= 0
        lo_arg = self.lo if self.lo > 0 else Fraction(0)
        s_lo, _ = q_isqrt_bounds(lo_arg)
        _, s_hi = q_isqrt_bounds(self.hi)
        return QInterval(s_lo, s_hi)


def q_atan_small_pt(x: Fraction) -> QInterval:
    """Rigorous outward QInterval for atan(x) for 0 <= x <= 1/4 via alternating Taylor series."""
    assert 0 <= x <= Fraction(1, 4)
    if x == 0:
        return QInterval(Fraction(0), Fraction(0))
    N = 17  # (1/4)^35 / 35 < 10^{-22}
    ix = QInterval(x, x)
    ix2 = ix.sqr()
    cur = ix
    acc = QInterval(Fraction(0), Fraction(0))
    for k in range(N):
        t = cur / (2 * k + 1)
        acc = acc + t if k % 2 == 0 else acc - t
        cur = cur * ix2
    rem = q_ceil(cur.hi / (2 * N + 1))
    return QInterval(acc.lo - rem, acc.hi + rem).round_out()


# Machin's formula for pi in Stack A: pi = 16*atan(1/5) - 4*atan(1/239)
Q_PI = (QInterval(Fraction(16)) * q_atan_small_pt(Fraction(1, 5))
        - QInterval(Fraction(4)) * q_atan_small_pt(Fraction(1, 239))).round_out()
Q_HALF_PI = (Q_PI / 2).round_out()


def q_atan_pt(x: Fraction) -> QInterval:
    if x < 0:
        return -q_atan_pt(-x)
    if x == 0:
        return QInterval(Fraction(0), Fraction(0))
    if x > 1:
        return (Q_HALF_PI - q_atan_pt(Fraction(1, 1) / x)).round_out()
    iy = QInterval(x, x)
    scale = 1
    while iy.hi > Fraction(1, 4):
        iy = (iy / (QInterval(Fraction(1)) + (QInterval(Fraction(1)) + iy.sqr()).sqrt())).round_out()
        scale *= 2
    lo_iv = q_atan_small_pt(iy.lo)
    hi_iv = q_atan_small_pt(iy.hi)
    return (QInterval(Fraction(scale)) * QInterval(lo_iv.lo, hi_iv.hi)).round_out()


def q_atan_iv(iv: QInterval) -> QInterval:
    return QInterval(q_atan_pt(iv.lo).lo, q_atan_pt(iv.hi).hi)


def q_asin_pt(x: Fraction) -> QInterval:
    assert 0 <= x <= 1
    if x == 0:
        return QInterval(Fraction(0), Fraction(0))
    if x == 1:
        return Q_HALF_PI
    ix = QInterval(x, x)
    omx2 = (QInterval(Fraction(1)) - ix.sqr()).sqrt()
    if x <= Fraction(7, 10):
        return q_atan_iv(ix / omx2)
    return (Q_HALF_PI - q_atan_iv(omx2 / ix)).round_out()


def q_asin_iv(iv: QInterval) -> QInterval:
    lo = iv.lo if iv.lo > 0 else Fraction(0)
    hi = iv.hi if iv.hi < 1 else Fraction(1)
    return QInterval(q_asin_pt(lo).lo, q_asin_pt(hi).hi)


def q_sin_cos_pt(x: Fraction):
    assert abs(x) <= 4
    ix = QInterval(x, x)
    ix2 = ix.sqr()
    N = 18  # 4^36 / 36! < 10^{-20}; for |x| <= 1.5, 1.5^36/36! < 10^{-35}
    c_acc = QInterval(Fraction(1), Fraction(1))
    s_acc = ix
    pow_c = QInterval(Fraction(1), Fraction(1))
    pow_s = ix
    fact_c = 1
    fact_s = 1
    for k in range(1, N):
        pow_c = pow_c * ix2
        fact_c *= (2 * k - 1) * (2 * k)
        tc = pow_c / fact_c
        c_acc = c_acc + tc if k % 2 == 0 else c_acc - tc

        pow_s = pow_s * ix2
        fact_s *= (2 * k) * (2 * k + 1)
        ts = pow_s / fact_s
        s_acc = s_acc + ts if k % 2 == 0 else s_acc - ts
    rem_c = q_ceil((pow_c.hi * ix2.hi) / (fact_c * (2 * N - 1) * (2 * N)))
    rem_s = q_ceil((pow_s.hi * ix2.hi) / (fact_s * (2 * N) * (2 * N + 1)))
    c_iv = QInterval(max(Fraction(-1), c_acc.lo - rem_c), min(Fraction(1), c_acc.hi + rem_c)).round_out()
    s_iv = QInterval(max(Fraction(-1), s_acc.lo - rem_s), min(Fraction(1), s_acc.hi + rem_s)).round_out()
    return s_iv, c_iv


def q_sin_cos_iv(iv: QInterval):
    assert iv.lo >= 0 and iv.hi <= Q_PI.lo
    s_lo_iv, c_lo_iv = q_sin_cos_pt(iv.lo)
    s_hi_iv, c_hi_iv = q_sin_cos_pt(iv.hi)
    c_iv = QInterval(c_hi_iv.lo, c_lo_iv.hi)
    s_lo = min(s_lo_iv.lo, s_hi_iv.lo)
    if iv.lo <= Q_HALF_PI.hi and iv.hi >= Q_HALF_PI.lo:
        s_hi = Fraction(1)
    else:
        s_hi = max(s_lo_iv.hi, s_hi_iv.hi)
    return QInterval(s_lo, s_hi), c_iv


# ==============================================================================
# STACK B: INDEPENDENT DIRECTED-ROUNDING DECIMAL OUTWARD INTERVAL ARITHMETIC
# (ZERO IEEE-754 FLOATS, ZERO FRACTIONS INSIDE ARITHMETIC CORE)
# ==============================================================================
D_PREC = 30
CTX_LO = Context(prec=D_PREC, rounding=ROUND_FLOOR)
CTX_HI = Context(prec=D_PREC, rounding=ROUND_CEILING)


class DInterval:
    __slots__ = ("lo", "hi")

    def __init__(self, lo: Decimal, hi: Decimal = None):
        if hi is None:
            hi = lo
        assert isinstance(lo, Decimal) and isinstance(hi, Decimal)
        assert lo <= hi, f"Invalid DInterval: {lo} > {hi}"
        self.lo = lo
        self.hi = hi

    @staticmethod
    def from_int(n: int):
        d = Decimal(n)
        return DInterval(d, d)

    @staticmethod
    def from_ratio(num: int, den: int):
        assert den > 0
        return DInterval(CTX_LO.divide(Decimal(num), Decimal(den)),
                         CTX_HI.divide(Decimal(num), Decimal(den)))

    @staticmethod
    def from_frac(f: Fraction):
        return DInterval.from_ratio(f.numerator, f.denominator)

    def __add__(self, other):
        o = other if isinstance(other, DInterval) else DInterval.from_int(other)
        return DInterval(CTX_LO.add(self.lo, o.lo), CTX_HI.add(self.hi, o.hi))

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        o = other if isinstance(other, DInterval) else DInterval.from_int(other)
        return DInterval(CTX_LO.subtract(self.lo, o.hi), CTX_HI.subtract(self.hi, o.lo))

    def __rsub__(self, other):
        return DInterval.from_int(other).__sub__(self)

    def __neg__(self):
        return DInterval(-self.hi, -self.lo)

    def __mul__(self, other):
        o = other if isinstance(other, DInterval) else DInterval.from_int(other)
        lo = min(CTX_LO.multiply(self.lo, o.lo), CTX_LO.multiply(self.lo, o.hi),
                 CTX_LO.multiply(self.hi, o.lo), CTX_LO.multiply(self.hi, o.hi))
        hi = max(CTX_HI.multiply(self.lo, o.lo), CTX_HI.multiply(self.lo, o.hi),
                 CTX_HI.multiply(self.hi, o.lo), CTX_HI.multiply(self.hi, o.hi))
        return DInterval(lo, hi)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        o = other if isinstance(other, DInterval) else DInterval.from_int(other)
        assert o.lo > 0 or o.hi < 0, f"DInterval div by zero: [{o.lo}, {o.hi}]"
        inv = DInterval(CTX_LO.divide(Decimal(1), o.hi), CTX_HI.divide(Decimal(1), o.lo))
        return self * inv

    def __rtruediv__(self, other):
        return DInterval.from_int(other) / self

    def sqr(self):
        if self.lo >= 0:
            return DInterval(CTX_LO.multiply(self.lo, self.lo), CTX_HI.multiply(self.hi, self.hi))
        if self.hi <= 0:
            return DInterval(CTX_LO.multiply(self.hi, self.hi), CTX_HI.multiply(self.lo, self.lo))
        hi = max(CTX_HI.multiply(self.lo, self.lo), CTX_HI.multiply(self.hi, self.hi))
        return DInterval(Decimal(0), hi)

    def sqrt(self):
        assert self.hi >= 0
        lo_arg = self.lo if self.lo > 0 else Decimal(0)
        return DInterval(CTX_LO.sqrt(lo_arg), CTX_HI.sqrt(self.hi))


def d_atan_small_pt(x: Decimal) -> DInterval:
    assert Decimal(0) <= x <= Decimal("0.26")
    if x == 0:
        return DInterval(Decimal(0), Decimal(0))
    N = 20  # 0.26^41 / 41 < 10^{-25}
    ix = DInterval(x, x)
    ix2 = ix.sqr()
    cur = ix
    acc = DInterval(Decimal(0), Decimal(0))
    for k in range(N):
        t = cur / (2 * k + 1)
        acc = acc + t if k % 2 == 0 else acc - t
        cur = cur * ix2
    rem = CTX_HI.divide(cur.hi, Decimal(2 * N + 1))
    return DInterval(CTX_LO.subtract(acc.lo, rem), CTX_HI.add(acc.hi, rem))


def d_atan_small_iv(iv: DInterval) -> DInterval:
    return DInterval(d_atan_small_pt(iv.lo).lo, d_atan_small_pt(iv.hi).hi)


D_PI = (DInterval.from_int(16) * d_atan_small_iv(DInterval.from_ratio(1, 5))
        - DInterval.from_int(4) * d_atan_small_iv(DInterval.from_ratio(1, 239)))
D_HALF_PI = D_PI / 2


def d_atan_pt(x: Decimal) -> DInterval:
    if x < 0:
        return -d_atan_pt(-x)
    if x == 0:
        return DInterval(Decimal(0), Decimal(0))
    if x > 1:
        return D_HALF_PI - d_atan_iv(DInterval.from_int(1) / DInterval(x, x))
    iy = DInterval(x, x)
    scale = 1
    while iy.hi > Decimal("0.25"):
        iy = iy / (DInterval.from_int(1) + (DInterval.from_int(1) + iy.sqr()).sqrt())
        scale *= 2
    return DInterval.from_int(scale) * d_atan_small_iv(iy)


def d_atan_iv(iv: DInterval) -> DInterval:
    return DInterval(d_atan_pt(iv.lo).lo, d_atan_pt(iv.hi).hi)


def d_asin_pt(x: Decimal) -> DInterval:
    assert Decimal(0) <= x <= Decimal(1)
    if x == 0:
        return DInterval(Decimal(0), Decimal(0))
    if x == 1:
        return D_HALF_PI
    ix = DInterval(x, x)
    omx2 = (DInterval.from_int(1) - ix.sqr()).sqrt()
    if x <= Decimal("0.7"):
        return d_atan_iv(ix / omx2)
    return D_HALF_PI - d_atan_iv(omx2 / ix)


def d_asin_iv(iv: DInterval) -> DInterval:
    lo = iv.lo if iv.lo > 0 else Decimal(0)
    hi = iv.hi if iv.hi < 1 else Decimal(1)
    return DInterval(d_asin_pt(lo).lo, d_asin_pt(hi).hi)


def d_sin_cos_pt(x: Decimal):
    assert abs(x) <= Decimal(4)
    ix = DInterval(x, x)
    ix2 = ix.sqr()
    N = 20  # 4^40 / 40! < 10^{-23}
    c_acc = DInterval.from_int(1)
    s_acc = ix
    pow_c = DInterval.from_int(1)
    pow_s = ix
    fact_c = 1
    fact_s = 1
    for k in range(1, N):
        pow_c = pow_c * ix2
        fact_c *= (2 * k - 1) * (2 * k)
        tc = pow_c / fact_c
        c_acc = c_acc + tc if k % 2 == 0 else c_acc - tc

        pow_s = pow_s * ix2
        fact_s *= (2 * k) * (2 * k + 1)
        ts = pow_s / fact_s
        s_acc = s_acc + ts if k % 2 == 0 else s_acc - ts
    rem_c = CTX_HI.divide(CTX_HI.multiply(pow_c.hi, ix2.hi), Decimal(fact_c * (2 * N - 1) * (2 * N)))
    rem_s = CTX_HI.divide(CTX_HI.multiply(pow_s.hi, ix2.hi), Decimal(fact_s * (2 * N) * (2 * N + 1)))
    c_iv = DInterval(max(Decimal(-1), CTX_LO.subtract(c_acc.lo, rem_c)),
                     min(Decimal(1), CTX_HI.add(c_acc.hi, rem_c)))
    s_iv = DInterval(max(Decimal(-1), CTX_LO.subtract(s_acc.lo, rem_s)),
                     min(Decimal(1), CTX_HI.add(s_acc.hi, rem_s)))
    return s_iv, c_iv


def d_sin_cos_iv(iv: DInterval):
    assert iv.lo >= 0 and iv.hi <= D_PI.lo
    s_lo_iv, c_lo_iv = d_sin_cos_pt(iv.lo)
    s_hi_iv, c_hi_iv = d_sin_cos_pt(iv.hi)
    c_iv = DInterval(c_hi_iv.lo, c_lo_iv.hi)
    s_lo = min(s_lo_iv.lo, s_hi_iv.lo)
    if iv.lo <= D_HALF_PI.hi and iv.hi >= D_HALF_PI.lo:
        s_hi = Decimal(1)
    else:
        s_hi = max(s_lo_iv.hi, s_hi_iv.hi)
    return DInterval(s_lo, s_hi), c_iv


# ==============================================================================
# UNTRUSTED FAST HINT FINDER (ONLY FOR ROOT-BRACKET / VERTEX PROPOSAL; NEVER TRUSTED)
# ==============================================================================
def fast_hint_roots(q_f: Fraction, gamma_f: Fraction, L_float: float, convex: bool):
    """Fast IEEE-754 hint for (u_tan, s_stat) at L_float. Strictly untrusted."""
    q = float(q_f)
    qt = q / (1.0 - q)
    gamma = float(gamma_f)
    x1 = 1.0 - gamma
    L = L_float
    if not convex:
        A = 1.0 + 0.5 * qt * L * L
        aq = 2.0 * q / (1.0 + q)
        sa = math.sqrt(aq)
        c = math.sqrt(qt * (qt + 0.5) / A)

        def F(tau):
            ct = min(1.0, c * tau)
            if ct >= 1.0:
                return math.pi / (2.0 * sa) - math.pi / 2.0
            return math.asin(ct) / sa - math.atan2(sa * ct, math.sqrt(max(0.0, 1.0 - ct * ct)))
        FL = F(L)

        def st(s):
            tau = max(0.0, L - s)
            R = 2.0 * math.sqrt(max(0.0, A - 0.5 * qt * tau * tau))
            th = FL - F(tau)
            cth, sth = math.cos(th), math.sin(th)
            zx, zy = 2.0 - R * cth, R * sth
            Rp = 2.0 * qt * tau / R
            Rthp = math.sqrt(max(0.0, 1.0 - Rp * Rp))
            tx = -Rp * cth + Rthp * sth
            ty = Rp * sth + Rthp * cth
            return zx, zy, tx, ty, tau
    else:
        def G(tau):
            t = min(1.0, qt * tau)
            return 0.5 * tau * math.sqrt(max(0.0, 1.0 - t * t)) + math.asin(t) / (2.0 * qt)
        GL = G(L)

        def st(s):
            tau = max(0.0, L - s)
            zx = -0.5 * qt * L * L + 0.5 * qt * tau * tau
            zy = GL - G(tau)
            tx = -qt * tau
            ty = math.sqrt(max(0.0, 1.0 - tx * tx))
            return zx, zy, tx, ty, tau

    def Ep(s):
        zx, zy, tx, ty, tau = st(s)
        return -qt * tau + (zx - x1) * tx + zy * ty

    def gN(s):
        zx, zy, tx, ty, _ = st(s)
        return (zx - x1) * ty - zy * tx

    def find_r(fn, skip0):
        start = L * 1e-4 if skip0 else 0.0
        px = start
        pv = fn(px)
        N = 40
        for i in range(1, N + 1):
            x = start + (L - start) * i / N
            v = fn(x)
            if pv * v <= 0.0:
                lo, hi, flo = px, x, pv
                for _ in range(55):
                    m = 0.5 * (lo + hi)
                    fm = fn(m)
                    if flo * fm <= 0.0:
                        hi = m
                    else:
                        lo, flo = m, fm
                return 0.5 * (lo + hi)
            px, pv = x, v
        return None

    return find_r(gN, True), find_r(Ep, False)


# ==============================================================================
# PART 1: ZERO-FLOAT RATIONAL WITNESSES (DUAL-STACK: STACK A + STACK B)
# ==============================================================================
def verify_c3_ramp_dual_stack():
    c = Fraction(23, 25)
    w = Fraction(1, 12)
    D = Fraction(1, 10000)
    A = Fraction(7, 500)
    R1_mul = 20
    R2_add = 60
    L = Fraction(6, 5)
    m = Fraction(1, 1) / (1 - w)
    R1 = R1_mul * A
    R2 = R1 + R2_add * A
    M = R1 + (R2 - R1) / 2

    # --- Stack A (Pure Fraction) ---
    assert 0 < 2 * D < Fraction(4, 5) and 0 < A <= R1
    ratio_A = (Fraction(2, 5) - D) ** 2 + (c / 2) * A * A
    assert ratio_A == Fraction(16001017, 100000000) and ratio_A > Fraction(4, 25)

    du_max = Fraction(1, 2) + (D * m) / L
    ddu_max = Fraction(15, 8) * (D * m) / (L * L * w)
    dphi_max = (A * m) / L
    ddphi_max = Fraction(15, 8) * (A * m) / (L * L * w)
    ddeta_max = Fraction(15, 8) / (R2 - R1)

    Hxx_max = 2 * (du_max**2 + ddu_max) + c * (dphi_max**2 + A * ddphi_max) + c * ddphi_max * M
    Hxx_min = 2 * (Fraction(1, 4) - ddu_max) - c * A * ddphi_max - c * ddphi_max * M
    Hyy_max = c + c * A * ddeta_max
    Hyy_min = c - c * A * ddeta_max
    Hxy_max = c * dphi_max

    assert Hxx_max < 1 and Hyy_max < 1 and (1 - Hxx_max) * (1 - Hyy_max) >= Hxy_max**2
    assert Hxx_min > 0 and Hyy_min > 0 and Hxx_min * Hyy_min >= Hxy_max**2
    assert c * A * A * m <= (2 * c - 1) * 2 * D * L
    coeff_y = c * c * (1 - Fraction(1, R1_mul))**2 - (c / 2) * (1 + Fraction(1, R1_mul))**2
    assert coeff_y > 0 and coeff_y * R1 >= 4 * du_max * c * dphi_max * (1 + Fraction(1, R1_mul))

    # --- Stack B (Independent Directed-Rounding Decimal Outward Intervals) ---
    dc, dw, dD, dA, dL = (DInterval.from_frac(x) for x in (c, w, D, A, L))
    dm = DInterval.from_int(1) / (DInterval.from_int(1) - dw)
    dR1 = DInterval.from_int(R1_mul) * dA
    dR2 = dR1 + DInterval.from_int(R2_add) * dA
    dM = dR1 + (dR2 - dR1) / 2

    ratio_B = (DInterval.from_ratio(2, 5) - dD).sqr() + (dc / 2) * dA.sqr()
    assert ratio_B.lo > Decimal("0.16")

    d_du = DInterval.from_ratio(1, 2) + (dD * dm) / dL
    d_ddu = DInterval.from_ratio(15, 8) * (dD * dm) / (dL.sqr() * dw)
    d_dphi = (dA * dm) / dL
    d_ddphi = DInterval.from_ratio(15, 8) * (dA * dm) / (dL.sqr() * dw)
    d_ddeta = DInterval.from_ratio(15, 8) / (dR2 - dR1)

    dHxx_max = DInterval.from_int(2) * (d_du.sqr() + d_ddu) + dc * (d_dphi.sqr() + dA * d_ddphi) + dc * d_ddphi * dM
    dHxx_min = DInterval.from_int(2) * (DInterval.from_ratio(1, 4) - d_ddu) - dc * dA * d_ddphi - dc * d_ddphi * dM
    dHyy_max = dc + dc * dA * d_ddeta
    dHyy_min = dc - dc * dA * d_ddeta
    dHxy_max = dc * d_dphi

    assert dHxx_max.hi < 1 and dHyy_max.hi < 1
    assert ((DInterval.from_int(1) - dHxx_max) * (DInterval.from_int(1) - dHyy_max) - dHxy_max.sqr()).lo > 0
    assert dHxx_min.lo > 0 and dHyy_min.lo > 0
    assert (dHxx_min * dHyy_min - dHxy_max.sqr()).lo > 0
    assert ((DInterval.from_int(2) * dc - DInterval.from_int(1)) * DInterval.from_int(2) * dD * dL - dc * dA.sqr() * dm).lo > 0
    d_coeff_y = (dc.sqr() * (DInterval.from_int(1) - DInterval.from_ratio(1, R1_mul)).sqr()
                 - (dc / 2) * (DInterval.from_int(1) + DInterval.from_ratio(1, R1_mul)).sqr())
    assert d_coeff_y.lo > 0
    assert (d_coeff_y * dR1 - DInterval.from_int(4) * d_du * dc * d_dphi * (DInterval.from_int(1) + DInterval.from_ratio(1, R1_mul))).lo > 0
    return ratio_A, ratio_B


def pythagorean_geq_pure_q(s_min: Fraction, max_m: int = 3000):
    assert 0 <= s_min <= 1
    if s_min == 0:
        return Fraction(0), Fraction(1)
    if s_min == 1:
        return Fraction(1), Fraction(0)
    om_lo, _ = q_isqrt_bounds(1 - s_min * s_min, D=10**12)
    t_hi = (1 - om_lo) / s_min
    n = min(max_m, (t_hi.numerator * max_m + t_hi.denominator - 1) // t_hi.denominator)
    while Fraction(2 * max_m * n, max_m * max_m + n * n) < s_min and n < max_m:
        n += 1
    m = max_m
    s = Fraction(2 * m * n, m * m + n * n)
    c = Fraction(m * m - n * n, m * m + n * n)
    assert s * s + c * c == 1 and s >= s_min
    return s, c


def build_and_verify_cvx_dual_stack(q: Fraction, gamma: Fraction, L: Fraction, u0: Fraction,
                                    n_arc: int = 140, n_seg: int = 50, pyth_m: int = 3000):
    qt = q / (1 - q)
    tau_u0 = L - u0
    taus = [L - u0 * i / n_arc for i in range(n_arc)]
    taus += [tau_u0 * Fraction((n_seg - i) ** 2, n_seg ** 2) for i in range(n_seg)]
    taus.append(Fraction(0))

    m = len(taus) - 1
    p = [(Fraction(0), Fraction(0))]
    psi = [(qt / 2) * t * t for t in taus]
    s_u0, c_u0 = pythagorean_geq_pure_q(min(Fraction(1), qt * tau_u0 + Fraction(1, 10**6)), max_m=pyth_m)

    for k in range(m):
        tk, tk1 = taus[k], taus[k + 1]
        # Shrink step length by (1 - 10^-6) so Stack B certifies STRICT (lhs - rhs).lo > 0 with zero tolerance!
        hk = ((tk * tk - tk1 * tk1) / (2 * tk)) * Fraction(10**6 - 1, 10**6)
        sk, ck = pythagorean_geq_pure_q(min(Fraction(1), qt * tk + Fraction(1, 10**6)), max_m=pyth_m) if k < n_arc else (s_u0, c_u0)
        p.append((p[-1][0] - hk * sk, p[-1][1] + hk * ck))

    # --- Stack A (Pure Fraction) ---
    psi0 = psi[0]
    assert psi[-1] == 0
    for k in range(m + 1):
        assert psi[k] >= psi0 + p[k][0]
    for k in range(m):
        dx, dy = p[k + 1][0] - p[k][0], p[k + 1][1] - p[k][1]
        assert psi[k] > psi[k + 1]
        assert (psi[k] - psi[k + 1]) ** 2 > 2 * qt * psi[k] * (dx * dx + dy * dy)

    x1 = (1 - gamma, Fraction(0))
    best_y, best_J = p[0], psi[0] + Fraction(1, 2) * ((p[0][0] - x1[0]) ** 2 + p[0][1] ** 2)
    for k in range(m):
        p1x, p1y = p[k]
        p2x, p2y = p[k + 1]
        dx, dy = p2x - p1x, p2y - p1y
        dpsi = psi[k + 1] - psi[k]
        denom = dx * dx + dy * dy
        if denom > 0:
            t = -(dpsi + (p1x - x1[0]) * dx + p1y * dy) / denom
            t = Fraction(0) if t < 0 else (Fraction(1) if t > 1 else t)
            yx, yy = p1x + t * dx, p1y + t * dy
            v = psi[k] + t * dpsi + Fraction(1, 2) * ((yx - x1[0]) ** 2 + yy * yy)
            if v < best_J:
                best_J, best_y = v, (yx, yy)
    ystar = (q_floor(best_y[0], 10**8), q_floor(best_y[1], 10**8))

    base = Fraction(1, 2) * ((x1[0] - ystar[0]) ** 2 + (x1[1] - ystar[1]) ** 2)
    gx, gy = ystar[0] - x1[0], ystar[1] - x1[1]
    E_cert_A = min(psi[k] + base + gx * (p[k][0] - ystar[0]) + gy * (p[k][1] - ystar[1]) for k in range(m + 1))
    ratio_A = E_cert_A / (psi0 + Fraction(1, 2))

    # --- Stack B (Independent Directed-Rounding Decimal Outward Intervals) ---
    d_qt = DInterval.from_frac(qt)
    d_p = [(DInterval.from_frac(px), DInterval.from_frac(py)) for px, py in p]
    d_psi = [DInterval.from_frac(v) for v in psi]
    d_psi0 = d_psi[0]
    assert d_psi[-1].lo == 0 and d_psi[-1].hi == 0
    for k in range(1, m + 1):
        assert (d_psi[k] - (d_psi0 + d_p[k][0])).lo > 0, f"Stack B C1 failed at {k}"
    for k in range(m):
        dx, dy = d_p[k + 1][0] - d_p[k][0], d_p[k + 1][1] - d_p[k][1]
        lhs = (d_psi[k] - d_psi[k + 1]).sqr()
        rhs = DInterval.from_int(2) * d_qt * d_psi[k] * (dx.sqr() + dy.sqr())
        assert (lhs - rhs).lo > 0, f"Stack B C2 failed at {k}"
    d_x1 = (DInterval.from_frac(1 - gamma), DInterval.from_int(0))
    d_ys = (DInterval.from_frac(ystar[0]), DInterval.from_frac(ystar[1]))
    d_base = DInterval.from_ratio(1, 2) * ((d_x1[0] - d_ys[0]).sqr() + (d_x1[1] - d_ys[1]).sqr())
    d_gx, d_gy = d_ys[0] - d_x1[0], d_ys[1] - d_x1[1]
    E_cert_B_lo = min(
        (d_psi[k] + d_base + d_gx * (d_p[k][0] - d_ys[0]) + d_gy * (d_p[k][1] - d_ys[1])).lo
        for k in range(m + 1)
    )
    ratio_B_lo = CTX_LO.divide(E_cert_B_lo, (d_psi0 + DInterval.from_ratio(1, 2)).hi)
    return ratio_A, ratio_B_lo, m, p, psi


def quad_min_01_q(A: Fraction, B: Fraction, C: Fraction) -> Fraction:
    vals = [C, A + B + C]
    if A > 0 and B < 0 and -B < 2 * A:
        s = -B / (2 * A)
        vals.append(A * s * s + B * s + C)
    return min(vals)


def quad_min_iv_q(A: Fraction, B: Fraction, C: Fraction, lo: Fraction, hi: Fraction) -> Fraction:
    vals = [A * lo * lo + B * lo + C, A * hi * hi + B * hi + C]
    if A > 0:
        b = -B / (2 * A)
        if lo < b < hi:
            vals.append(A * b * b + B * b + C)
    return min(vals)


def min_norm2_cone_q(g, n1, n2) -> Fraction:
    gx, gy = g
    n1x, n1y = n1
    n2x, n2y = n2
    g2 = gx * gx + gy * gy
    best = g2
    gn1 = gx * n1x + gy * n1y
    if gn1 < 0:
        best = min(best, g2 - (gn1 * gn1) / (n1x * n1x + n1y * n1y))
    gn2 = gx * n2x + gy * n2y
    if gn2 < 0:
        best = min(best, g2 - (gn2 * gn2) / (n2x * n2x + n2y * n2y))
    det = n1x * n2y - n1y * n2x
    if det != 0:
        lam1 = ((-gx) * n2y - (-gy) * n2x) / det
        lam2 = (n1x * (-gy) - n1y * (-gx)) / det
        if lam1 > 0 and lam2 > 0:
            best = Fraction(0)
    return best


def quad_min_01_d_lo(A: DInterval, B: DInterval, C: DInterval) -> Decimal:
    best = min(C.lo, (A + B + C).lo)
    if A.lo > 0:
        s_iv = (-B) / (DInterval.from_int(2) * A)
        if s_iv.hi > 0 and s_iv.lo < 1:
            best = min(best, (C - B.sqr() / (DInterval.from_int(4) * A)).lo)
    elif A.hi >= 0:
        s_all = DInterval(Decimal(0), Decimal(1))
        best = min(best, (A * s_all.sqr() + B * s_all + C).lo)
    return best


def min_norm2_cone_d_lo(g, n1, n2) -> Decimal:
    gx, gy = g
    n1x, n1y = n1
    n2x, n2y = n2
    g2 = gx.sqr() + gy.sqr()
    best = g2.lo
    gn1 = gx * n1x + gy * n1y
    if gn1.lo < 0:
        best = min(best, (g2 - gn1.sqr() / (n1x.sqr() + n1y.sqr())).lo)
    gn2 = gx * n2x + gy * n2y
    if gn2.lo < 0:
        best = min(best, (g2 - gn2.sqr() / (n2x.sqr() + n2y.sqr())).lo)
    det = n1x * n2y - n1y * n2x
    assert det.lo > 0 or det.hi < 0
    lam1 = ((-gx) * n2y - (-gy) * n2x) / det
    lam2 = (n1x * (-gy) - n1y * (-gx)) / det
    if lam1.hi > 0 and lam2.hi > 0:
        best = Decimal(0)
    return best


def build_and_verify_ncvx_dual_stack(q: Fraction, gamma: Fraction, L: Fraction, q_eff: Fraction,
                                     n_arc: int = 260, v_den: int = 10**10):
    """
    Generate rational polygon vertices via untrusted mpmath helper, then certify ALL
    global F_q^{PL}(R^2) hypotheses + strict separation independently in BOTH
    Stack A (100% pure Fraction) AND Stack B (100% directed-rounding Decimal)!
    """
    qt = q / (1 - q)
    qt_eff = q_eff / (1 - q_eff)
    assert qt_eff > qt

    # Untrusted vertex proposal (high precision mpmath -> rational vertices in Q^2)
    mp.mp.dps = 30
    qm = mp.mpf(q_eff.numerator) / q_eff.denominator
    qtm = qm / (1 - qm)
    Lm = mp.mpf(L.numerator) / L.denominator
    A_m = 1 + (qtm / 2) * Lm**2
    sa_m = mp.sqrt(2 * qm / (1 + qm))
    c_m = mp.sqrt(qtm * (qtm + mp.mpf("0.5")) / A_m)

    def Fm(tau):
        ct = c_m * tau
        if ct >= 1:
            return mp.pi / (2 * sa_m) - mp.pi / 2
        return mp.asin(ct) / sa_m - mp.atan2(sa_m * ct, mp.sqrt(1 - ct**2))
    FLm = Fm(Lm)

    def st_m(s):
        tau = Lm - s
        R = 2 * mp.sqrt(A_m - (qtm / 2) * tau**2)
        th = FLm - Fm(tau)
        cth, sth = mp.cos(th), mp.sin(th)
        zx, zy = 2 - R * cth, R * sth
        Rp = 2 * qtm * tau / R
        Rthp = mp.sqrt(max(mp.mpf(0), 1 - Rp**2))
        return zx, zy, -Rp * cth + Rthp * sth, Rp * sth + Rthp * cth

    ut_h, ss_h = fast_hint_roots(q_eff, gamma, float(L), convex=False)
    if ut_h is not None and (ss_h is None or ut_h < ss_h):
        u0_m = mp.mpf(str(ut_h))
    elif ss_h is not None:
        u0_m = mp.mpf(str(ss_h))
    else:
        u0_m = Lm * mp.mpf("0.8")

    pts = [(Fraction(0), Fraction(0))]
    for i in range(1, n_arc + 1):
        zx, zy, _, _ = st_m(u0_m * i / n_arc)
        pts.append((Fraction(mp.nstr(zx, 22)).limit_denominator(v_den),
                    Fraction(mp.nstr(zy, 22)).limit_denominator(v_den)))
    z0 = pts[-1]
    _, _, t0x_m, t0y_m = st_m(u0_m)
    # Exact Pythagorean unit vector T0
    if t0x_m < mp.mpf("-0.9"):
        u_rat = Fraction(mp.nstr(t0y_m / (1 - t0x_m), 20)).limit_denominator(10**6)
        pp, qq = u_rat.numerator, u_rat.denominator
        T0 = (Fraction(-(qq * qq - pp * pp), qq * qq + pp * pp), Fraction(2 * pp * qq, qq * qq + pp * pp))
    else:
        u_rat = Fraction(mp.nstr(t0y_m / (1 + t0x_m), 20)).limit_denominator(10**6)
        pp, qq = u_rat.numerator, u_rat.denominator
        T0 = (Fraction(qq * qq - pp * pp, qq * qq + pp * pp), Fraction(2 * pp * qq, qq * qq + pp * pp))
    assert T0[0] ** 2 + T0[1] ** 2 == 1
    N0 = (T0[1], -T0[0])

    gT0 = (1 - Fraction(1, 2) * z0[0]) * T0[0] + (-Fraction(1, 2) * z0[1]) * T0[1]
    assert gT0 < 0
    L_seg = -gT0 / qt_eff
    p_end = (z0[0] + L_seg * T0[0], z0[1] + L_seg * T0[1])
    psi0 = (qt_eff / 2) * L_seg * L_seg + Fraction(1, 4) * (z0[0] ** 2 + z0[1] ** 2) - z0[0]
    c2 = qt_eff / 2 + Fraction(1, 4)
    verts = pts + [p_end]
    NV = len(verts)

    # ==========================================================
    # STACK A: 100% PURE FRACTION CERTIFICATION (ZERO FLOATS!)
    # ==========================================================
    for k in range(NV):
        v0, v1, v2 = verts[k], verts[(k + 1) % NV], verts[(k + 2) % NV]
        assert (v1[0] - v0[0]) * (v2[1] - v1[1]) - (v1[1] - v0[1]) * (v2[0] - v1[0]) < 0
    for k in range(n_arc + 1):
        assert (verts[k][0] - z0[0]) * T0[0] + (verts[k][1] - z0[1]) * T0[1] <= 0
    a0 = (-z0[0]) * T0[0] + (-z0[1]) * T0[1]
    assert a0 < 0
    lam_split = (-a0) / (L_seg - a0)
    assert 0 < lam_split < 1
    p_split = (lam_split * p_end[0], lam_split * p_end[1])
    assert (p_split[0] - z0[0]) * T0[0] + (p_split[1] - z0[1]) * T0[1] == 0

    def psi_q(y):
        a = (y[0] - z0[0]) * T0[0] + (y[1] - z0[1]) * T0[1]
        ap = a if a > 0 else Fraction(0)
        return psi0 + y[0] + c2 * ap * ap - Fraction(1, 4) * (y[0] ** 2 + y[1] ** 2)

    def grad_psi_q(y):
        a = (y[0] - z0[0]) * T0[0] + (y[1] - z0[1]) * T0[1]
        ap = a if a > 0 else Fraction(0)
        return (1 + 2 * c2 * ap * T0[0] - Fraction(1, 2) * y[0],
                2 * c2 * ap * T0[1] - Fraction(1, 2) * y[1])

    assert psi_q(p_end) == 0
    for k in range(n_arc + 1):
        assert psi_q(verts[k]) >= 0
    assert psi_q(p_split) >= 0
    dcx, dcy = p_end[0] - p_split[0], p_end[1] - p_split[1]
    A_ch = c2 * L_seg * L_seg - Fraction(1, 4) * (dcx * dcx + dcy * dcy)
    B_ch = dcx - Fraction(1, 2) * (p_split[0] * dcx + p_split[1] * dcy)
    C_ch = psi_q(p_split)
    assert A_ch + B_ch + C_ch == 0 and quad_min_01_q(A_ch, B_ch, C_ch) >= 0

    n_chord = (p_end[1], -p_end[0])
    assert z0[0] * n_chord[0] + z0[1] * n_chord[1] < 0 and 2 * n_chord[0] > 0
    thresh_R2 = (8 * qt / (1 + 2 * qt)) * (1 + psi0)
    for u, v in [(verts[k], verts[k + 1]) for k in range(n_arc)] + [(z0, p_split), (p_split, verts[0])]:
        dx, dy = v[0] - u[0], v[1] - u[1]
        assert quad_min_01_q(dx * dx + dy * dy, 2 * ((u[0] - 2) * dx + u[1] * dy), (u[0] - 2) ** 2 + u[1] ** 2) >= thresh_R2

    alpha_N = (1 - Fraction(1, 2) * z0[0]) * N0[0] + (-Fraction(1, 2) * z0[1]) * N0[1]
    b_max = (p_split[0] - z0[0]) * N0[0] + (p_split[1] - z0[1]) * N0[1]
    assert b_max > 0
    assert quad_min_iv_q(Fraction(1, 4) + qt / 2, -alpha_N * (1 + 2 * qt), alpha_N * alpha_N, Fraction(0), b_max) >= 0

    for k in range(n_arc):
        pk = verts[k]
        tk = (verts[k + 1][0] - pk[0], verts[k + 1][1] - pk[1])
        t2 = tk[0] ** 2 + tk[1] ** 2
        c0 = (1 - Fraction(1, 2) * pk[0]) * tk[0] + (-Fraction(1, 2) * pk[1]) * tk[1]
        c1 = -Fraction(1, 2) * t2
        assert quad_min_01_q(c1 * c1 + Fraction(1, 2) * qt * t2 * t2, 2 * c0 * c1 - 2 * qt * t2 * c0, c0 * c0 - 2 * qt * t2 * psi_q(pk)) >= 0

    for pt in (verts[0], p_split, p_end):
        gp = grad_psi_q(pt)
        assert gp[0] * n_chord[0] + gp[1] * n_chord[1] >= 0

    out_normals = [(-(verts[(k + 1) % NV][1] - verts[k][1]), verts[(k + 1) % NV][0] - verts[k][0]) for k in range(NV)]
    for k in range(n_arc + 1):
        assert min_norm2_cone_q(grad_psi_q(verts[k]), out_normals[(k - 1) % NV], out_normals[k]) >= 2 * qt * psi_q(verts[k])

    # Exact rational dual witness y*
    x1_q = 1 - gamma
    def J_q(y):
        a = (y[0] - z0[0]) * T0[0] + (y[1] - z0[1]) * T0[1]
        ap = a if a > 0 else Fraction(0)
        return psi0 + y[0] + c2 * ap * ap - Fraction(1, 4) * (y[0] ** 2 + y[1] ** 2) + Fraction(1, 2) * ((y[0] - x1_q) ** 2 + y[1] ** 2)
    best_y, best_J = z0, J_q(z0)
    for k in range(n_arc):
        v0, v1 = verts[k], verts[k + 1]
        dx, dy = v1[0] - v0[0], v1[1] - v0[1]
        t = -((v0[0] + 2 * gamma) * dx + v0[1] * dy) / (dx * dx + dy * dy)
        t = Fraction(0) if t < 0 else (Fraction(1) if t > 1 else t)
        yc = (v0[0] + t * dx, v0[1] + t * dy)
        jv = J_q(yc)
        if jv < best_J:
            best_J, best_y = jv, yc
    dT_q = (z0[0] - x1_q) * T0[0] + z0[1] * T0[1]
    a_seg = (qt_eff * L_seg - dT_q) / (1 + qt_eff)
    a_seg = Fraction(0) if a_seg < 0 else (L_seg if a_seg > L_seg else a_seg)
    yc = (z0[0] + a_seg * T0[0], z0[1] + a_seg * T0[1])
    if J_q(yc) < best_J:
        best_y = yc
    ystar = (q_floor(best_y[0], 10**10), q_floor(best_y[1], 10**10))
    astar = (ystar[0] - z0[0]) * T0[0] + (ystar[1] - z0[1]) * T0[1]
    if astar < 0:
        astar = Fraction(0)

    const_term = (psi0 + Fraction(1, 2) * (1 - gamma) ** 2 - gamma ** 2
                  + c2 * astar * astar + Fraction(1, 4) * ((ystar[0] + 2 * gamma) ** 2 + ystar[1] ** 2))
    lx = 2 * c2 * astar * T0[0] + Fraction(1, 2) * (ystar[0] + 2 * gamma)
    ly = 2 * c2 * astar * T0[1] + Fraction(1, 2) * ystar[1]
    E_cert_A = min(const_term + lx * (v[0] - ystar[0]) + ly * (v[1] - ystar[1]) for v in verts)
    ratio_A = E_cert_A / (psi0 + Fraction(1, 2))

    # ==========================================================
    # STACK B: INDEPENDENT DIRECTED-ROUNDING DECIMAL RE-VERIFICATION
    # ==========================================================
    d_qt, d_qte, d_gamma, d_psi0, d_c2 = (DInterval.from_frac(x) for x in (qt, qt_eff, gamma, psi0, c2))
    d_T0 = (DInterval.from_frac(T0[0]), DInterval.from_frac(T0[1]))
    d_N0 = (DInterval.from_frac(N0[0]), DInterval.from_frac(N0[1]))
    d_z0 = (DInterval.from_frac(z0[0]), DInterval.from_frac(z0[1]))
    d_pend = (DInterval.from_frac(p_end[0]), DInterval.from_frac(p_end[1]))
    d_psplit = (DInterval.from_frac(p_split[0]), DInterval.from_frac(p_split[1]))
    d_verts = [(DInterval.from_frac(vx), DInterval.from_frac(vy)) for vx, vy in verts]

    for k in range(NV):
        v0, v1, v2 = d_verts[k], d_verts[(k + 1) % NV], d_verts[(k + 2) % NV]
        assert ((v1[0] - v0[0]) * (v2[1] - v1[1]) - (v1[1] - v0[1]) * (v2[0] - v1[0])).hi < 0

    def psi_d(y):
        a = (y[0] - d_z0[0]) * d_T0[0] + (y[1] - d_z0[1]) * d_T0[1]
        ap = DInterval(max(Decimal(0), a.lo), max(Decimal(0), a.hi))
        return d_psi0 + y[0] + d_c2 * ap.sqr() - DInterval.from_ratio(1, 4) * (y[0].sqr() + y[1].sqr())

    def grad_psi_d(y):
        a = (y[0] - d_z0[0]) * d_T0[0] + (y[1] - d_z0[1]) * d_T0[1]
        ap = DInterval(max(Decimal(0), a.lo), max(Decimal(0), a.hi))
        return (DInterval.from_int(1) + DInterval.from_int(2) * d_c2 * ap * d_T0[0] - DInterval.from_ratio(1, 2) * y[0],
                DInterval.from_int(2) * d_c2 * ap * d_T0[1] - DInterval.from_ratio(1, 2) * y[1])

    p_end_val = psi_d(d_pend)
    assert p_end_val.lo <= 0 <= p_end_val.hi
    for k in range(n_arc + 1):
        assert psi_d(d_verts[k]).lo > 0
    assert psi_d(d_psplit).lo > 0

    d_thresh = (DInterval.from_int(8) * d_qt / (DInterval.from_int(1) + DInterval.from_int(2) * d_qt)) * (DInterval.from_int(1) + d_psi0)
    for u, v in [(d_verts[k], d_verts[k + 1]) for k in range(n_arc)] + [(d_z0, d_psplit), (d_psplit, d_verts[0])]:
        dx, dy = v[0] - u[0], v[1] - u[1]
        assert quad_min_01_d_lo(dx.sqr() + dy.sqr(), DInterval.from_int(2) * ((u[0] - DInterval.from_int(2)) * dx + u[1] * dy),
                                (u[0] - DInterval.from_int(2)).sqr() + u[1].sqr()) > d_thresh.hi

    assert d_qte.lo > d_qt.hi
    d_aN = (DInterval.from_int(1) - DInterval.from_ratio(1, 2) * d_z0[0]) * d_N0[0] - DInterval.from_ratio(1, 2) * d_z0[1] * d_N0[1]
    d_bmax = (d_psplit[0] - d_z0[0]) * d_N0[0] + (d_psplit[1] - d_z0[1]) * d_N0[1]
    assert d_bmax.lo > 0
    assert quad_min_01_d_lo((DInterval.from_ratio(1, 4) + d_qt / 2) * d_bmax.sqr(),
                            -d_aN * (DInterval.from_int(1) + DInterval.from_int(2) * d_qt) * d_bmax, d_aN.sqr()) > 0

    for k in range(n_arc):
        pk = d_verts[k]
        tk = (d_verts[k + 1][0] - pk[0], d_verts[k + 1][1] - pk[1])
        t2 = tk[0].sqr() + tk[1].sqr()
        c0 = (DInterval.from_int(1) - DInterval.from_ratio(1, 2) * pk[0]) * tk[0] - DInterval.from_ratio(1, 2) * pk[1] * tk[1]
        c1 = -DInterval.from_ratio(1, 2) * t2
        assert quad_min_01_d_lo(c1.sqr() + DInterval.from_ratio(1, 2) * d_qt * t2.sqr(),
                                DInterval.from_int(2) * c0 * c1 - DInterval.from_int(2) * d_qt * t2 * c0,
                                c0.sqr() - DInterval.from_int(2) * d_qt * t2 * psi_d(pk)) > 0

    d_nch = (d_pend[1], -d_pend[0])
    for pt in (d_verts[0], d_psplit, d_pend):
        gp = grad_psi_d(pt)
        assert (gp[0] * d_nch[0] + gp[1] * d_nch[1]).lo > 0

    d_onorm = [(-(d_verts[(k + 1) % NV][1] - d_verts[k][1]), d_verts[(k + 1) % NV][0] - d_verts[k][0]) for k in range(NV)]
    for k in range(n_arc + 1):
        assert min_norm2_cone_d_lo(grad_psi_d(d_verts[k]), d_onorm[(k - 1) % NV], d_onorm[k]) > (DInterval.from_int(2) * d_qt * psi_d(d_verts[k])).hi

    d_ys = (DInterval.from_frac(ystar[0]), DInterval.from_frac(ystar[1]))
    d_as = DInterval.from_frac(astar)
    d_const = (d_psi0 + DInterval.from_ratio(1, 2) * (DInterval.from_int(1) - d_gamma).sqr() - d_gamma.sqr()
               + d_c2 * d_as.sqr() + DInterval.from_ratio(1, 4) * ((d_ys[0] + DInterval.from_int(2) * d_gamma).sqr() + d_ys[1].sqr()))
    d_lx = DInterval.from_int(2) * d_c2 * d_as * d_T0[0] + DInterval.from_ratio(1, 2) * (d_ys[0] + DInterval.from_int(2) * d_gamma)
    d_ly = DInterval.from_int(2) * d_c2 * d_as * d_T0[1] + DInterval.from_ratio(1, 2) * d_ys[1]
    E_cert_B_lo = min((d_const + d_lx * (v[0] - d_ys[0]) + d_ly * (v[1] - d_ys[1])).lo for v in d_verts)
    ratio_B_lo = CTX_LO.divide(E_cert_B_lo, (d_psi0 + DInterval.from_ratio(1, 2)).hi)
    return ratio_A, ratio_B_lo, NV, verts, T0, z0, psi0, c2, p_end


# ==============================================================================
# PART 2: RIGOROUS DUAL-STACK OUTWARD-INTERVAL VERIFICATION OF Phi(gamma, q)
#         AND Phi^{CVX}(gamma, q) OVER ALL L in (0, 1/qt]
# ==============================================================================
def make_iv_verifier(mode: str):
    if mode == "D":
        IV, HALF_PI = DInterval, D_HALF_PI
        asin_iv, atan_iv, sincos_iv = d_asin_iv, d_atan_iv, d_sin_cos_iv
        from_frac, from_int, from_ratio = DInterval.from_frac, DInterval.from_int, DInterval.from_ratio
        mid_fn = lambda a, b: (a + b) / Decimal(2)
        scalar_from_f = lambda x: Decimal(f"{x:.14f}")
        zero, one = Decimal(0), Decimal(1)
    else:
        IV, HALF_PI = QInterval, Q_HALF_PI
        asin_iv, atan_iv, sincos_iv = q_asin_iv, q_atan_iv, q_sin_cos_iv
        from_frac = QInterval.from_frac
        from_int = lambda n: QInterval(Fraction(n))
        from_ratio = lambda a, b: QInterval(Fraction(a, b))
        mid_fn = lambda a, b: (a + b) / 2
        scalar_from_f = lambda x: Fraction(f"{x:.12f}")
        zero, one = Fraction(0), Fraction(1)

    def state_ncvx(q_f: Fraction, L_iv, s_iv):
        q_iv = from_frac(q_f)
        qt_iv = q_iv / (from_int(1) - q_iv)
        tau_iv = L_iv - s_iv
        if tau_iv.lo < zero:
            tau_iv = IV(zero, max(zero, tau_iv.hi))
        A_iv = from_int(1) + (qt_iv / 2) * L_iv.sqr()
        sa_iv = ((from_int(2) * q_iv) / (from_int(1) + q_iv)).sqrt()
        c_iv = (qt_iv * (qt_iv + from_ratio(1, 2)) / A_iv).sqrt()

        def F_fn(t_iv):
            ct = c_iv * t_iv
            if ct.lo >= one:
                return HALF_PI / sa_iv - HALF_PI
            ct_lo = min(ct.lo, one)
            iv_lo = IV(ct_lo, ct_lo)
            f_lo = (asin_iv(iv_lo) / sa_iv - atan_iv(sa_iv * iv_lo / (from_int(1) - iv_lo.sqr()).sqrt())).lo
            if ct.hi >= one:
                f_hi = (HALF_PI / sa_iv - HALF_PI).hi
            else:
                iv_hi = IV(ct.hi, ct.hi)
                f_hi = (asin_iv(iv_hi) / sa_iv - atan_iv(sa_iv * iv_hi / (from_int(1) - iv_hi.sqr()).sqrt())).hi
            return IV(f_lo, f_hi)

        th_iv = F_fn(L_iv) - F_fn(tau_iv)
        if th_iv.lo < zero:
            th_iv = IV(zero, max(zero, th_iv.hi))
        R_iv = from_int(2) * (A_iv - (qt_iv / 2) * tau_iv.sqr()).sqrt()
        sth, cth = sincos_iv(th_iv)
        zx = from_int(2) - R_iv * cth
        zy = R_iv * sth
        Rp = from_int(2) * qt_iv * tau_iv / R_iv
        omRp2 = from_int(1) - Rp.sqr()
        if omRp2.lo < zero:
            omRp2 = IV(zero, max(zero, omRp2.hi))
        Rthp = omRp2.sqrt()
        tx = -Rp * cth + Rthp * sth
        ty = Rp * sth + Rthp * cth
        return zx, zy, tx, ty, qt_iv, tau_iv

    def state_cvx(q_f: Fraction, L_iv, s_iv):
        q_iv = from_frac(q_f)
        qt_iv = q_iv / (from_int(1) - q_iv)
        tau_iv = L_iv - s_iv
        if tau_iv.lo < zero:
            tau_iv = IV(zero, max(zero, tau_iv.hi))

        def G_pt(t_val):
            tv = IV(t_val, t_val)
            u = qt_iv * tv
            if u.hi >= one:
                u_c = IV(min(u.lo, one), one)
                return (tv / 2) * (from_int(1) - u_c.sqr()).sqrt() + asin_iv(u_c) / (from_int(2) * qt_iv)
            return (tv / 2) * (from_int(1) - u.sqr()).sqrt() + asin_iv(u) / (from_int(2) * qt_iv)

        G_L = IV(G_pt(L_iv.lo).lo, G_pt(L_iv.hi).hi)
        G_t = IV(G_pt(tau_iv.lo).lo, G_pt(tau_iv.hi).hi)
        zx = -(qt_iv / 2) * L_iv.sqr() + (qt_iv / 2) * tau_iv.sqr()
        zy = G_L - G_t
        if zy.lo < zero:
            zy = IV(zero, max(zero, zy.hi))
        tx = -qt_iv * tau_iv
        om = from_int(1) - tx.sqr()
        if om.lo < zero:
            om = IV(zero, max(zero, om.hi))
        ty = om.sqrt()
        return zx, zy, tx, ty, qt_iv, tau_iv

    def eval_point_ratio_iv(q_f: Fraction, gamma_f: Fraction, L_f: Fraction, convex: bool):
        st_fn = state_cvx if convex else state_ncvx
        L_iv = from_frac(L_f)
        x1_iv = from_frac(1 - gamma_f)
        q_iv = from_frac(q_f)
        qt_iv = q_iv / (from_int(1) - q_iv)
        f0_iv = from_ratio(1, 2) * (from_int(1) + qt_iv * L_iv.sqr())

        def Ep_iv(s_iv):
            zx, zy, tx, ty, _, tau_iv = st_fn(q_f, L_iv, s_iv)
            return -qt_iv * tau_iv + (zx - x1_iv) * tx + zy * ty

        def gN_iv(s_iv):
            zx, zy, tx, ty, _, _ = st_fn(q_f, L_iv, s_iv)
            return (zx - x1_iv) * ty - zy * tx

        ut_h, ss_h = fast_hint_roots(q_f, gamma_f, float(L_f), convex)

        def certify_bracket(fn_iv, hint):
            if hint is None:
                return None
            # Start with tiny bracket around untrusted hint and verify opposite signs strictly!
            for eps_f in (1e-11, 1e-9, 1e-7, 1e-5, 1e-3):
                lo = max(zero, scalar_from_f(hint - eps_f))
                hi = min(L_iv.lo, scalar_from_f(hint + eps_f))
                if lo >= hi:
                    continue
                vlo = fn_iv(IV(lo, lo))
                vhi = fn_iv(IV(hi, hi))
                if (vlo.lo > zero and vhi.hi < zero) or (vlo.hi < zero and vhi.lo > zero):
                    return IV(lo, hi)
            return None

        u_tan = certify_bracket(gN_iv, ut_h)
        s_stat = certify_bracket(Ep_iv, ss_h)

        if u_tan is not None and (s_stat is None or u_tan.hi < s_stat.lo):
            zx, zy, tx, ty, _, _ = st_fn(q_f, L_iv, u_tan)
            d0 = (zx - x1_iv) * tx + zy * ty
            E_iv = (q_iv / 2) * (d0 + L_iv - u_tan).sqr()
            return E_iv / f0_iv, "detach", u_tan
        elif s_stat is not None:
            zx, zy, _, _, _, tau_iv = st_fn(q_f, L_iv, s_stat)
            E_iv = (qt_iv / 2) * tau_iv.sqr() + from_ratio(1, 2) * ((zx - x1_iv).sqr() + zy.sqr())
            return E_iv / f0_iv, "curve", s_stat
        else:
            zx, zy, _, _, _, _ = st_fn(q_f, L_iv, L_iv)
            E_iv = from_ratio(1, 2) * ((zx - x1_iv).sqr() + zy.sqr())
            return E_iv / f0_iv, "end", L_iv

    def eval_curve_ratio_and_deriv(q_f: Fraction, gamma_f: Fraction, L_iv, s_val, convex: bool):
        """
        Evaluate BOTH r(L) = E_curve(s_val, L)/f0(L) AND its exact partial derivative
        dr/dL (for fixed s = s_val) on L in L_iv, purely in outward interval arithmetic!
        """
        s_iv = IV(s_val, s_val)
        x1_iv = from_frac(1 - gamma_f)
        q_iv = from_frac(q_f)
        qt_iv = q_iv / (from_int(1) - q_iv)
        tau_iv = L_iv - s_iv
        if tau_iv.lo < zero:
            tau_iv = IV(zero, max(zero, tau_iv.hi))
        f0_iv = from_ratio(1, 2) * (from_int(1) + qt_iv * L_iv.sqr())

        if not convex:
            A_iv = from_int(1) + (qt_iv / 2) * L_iv.sqr()
            aq_iv = (from_int(2) * q_iv) / (from_int(1) + q_iv)
            om_aq = from_int(1) - aq_iv
            sa_iv = aq_iv.sqrt()
            c_iv = (qt_iv * (qt_iv + from_ratio(1, 2)) / A_iv).sqrt()

            def F_fn(t_iv):
                ct = c_iv * t_iv
                if ct.lo >= one:
                    return HALF_PI / sa_iv - HALF_PI
                ct_lo = min(ct.lo, one)
                iv_lo = IV(ct_lo, ct_lo)
                f_lo = (asin_iv(iv_lo) / sa_iv - atan_iv(sa_iv * iv_lo / (from_int(1) - iv_lo.sqr()).sqrt())).lo
                if ct.hi >= one:
                    f_hi = (HALF_PI / sa_iv - HALF_PI).hi
                else:
                    iv_hi = IV(ct.hi, ct.hi)
                    f_hi = (asin_iv(iv_hi) / sa_iv - atan_iv(sa_iv * iv_hi / (from_int(1) - iv_hi.sqr()).sqrt())).hi
                return IV(f_lo, f_hi)

            def Fp_of_u(u_iv):
                # F'(u) = ((1 - aq)/sqrt(aq)) * sqrt(1 - u^2) / (1 - (1 - aq)*u^2), smooth & bounded at u=1!
                u_c = IV(min(u_iv.lo, one), min(u_iv.hi, one))
                u2 = u_c.sqr()
                om_u2 = from_int(1) - u2
                if om_u2.lo < zero:
                    om_u2 = IV(zero, max(zero, om_u2.hi))
                return (om_aq / sa_iv) * om_u2.sqrt() / (from_int(1) - om_aq * u2)

            th_iv = F_fn(L_iv) - F_fn(tau_iv)
            if th_iv.lo < zero:
                th_iv = IV(zero, max(zero, th_iv.hi))
            R_iv = from_int(2) * (A_iv - (qt_iv / 2) * tau_iv.sqr()).sqrt()
            sth, cth = sincos_iv(th_iv)
            zx = from_int(2) - R_iv * cth
            zy = R_iv * sth

            # Exact partial derivatives wrt L for fixed s:
            dR_dL = from_int(2) * qt_iv * s_iv / R_iv
            u1 = c_iv * L_iv
            u2 = c_iv * tau_iv
            du1_dL = c_iv / A_iv
            du2_dL = c_iv * (from_int(1) + (qt_iv / 2) * L_iv * s_iv) / A_iv
            dth_dL = Fp_of_u(u1) * du1_dL - Fp_of_u(u2) * du2_dL
            dzx_dL = -dR_dL * cth + R_iv * sth * dth_dL
            dzy_dL = dR_dL * sth + R_iv * cth * dth_dL
        else:
            zx, zy, _, _, _, _ = state_cvx(q_f, L_iv, s_iv)
            dzx_dL = -qt_iv * s_iv
            uL = qt_iv * L_iv
            ut = qt_iv * tau_iv
            omL = from_int(1) - IV(min(uL.lo, one), min(uL.hi, one)).sqr()
            if omL.lo < zero:
                omL = IV(zero, max(zero, omL.hi))
            omt = from_int(1) - IV(min(ut.lo, one), min(ut.hi, one)).sqr()
            if omt.lo < zero:
                omt = IV(zero, max(zero, omt.hi))
            dzy_dL = omL.sqrt() - omt.sqrt()

        E_iv = (qt_iv / 2) * tau_iv.sqr() + from_ratio(1, 2) * ((zx - x1_iv).sqr() + zy.sqr())
        dE_dL = qt_iv * tau_iv + (zx - x1_iv) * dzx_dL + zy * dzy_dL
        dr_dL = (dE_dL * f0_iv - E_iv * qt_iv * L_iv) / f0_iv.sqr()
        return E_iv / f0_iv, dr_dL

    def certify_sup_over_L(q_f: Fraction, gamma_f: Fraction, L_wit: Fraction,
                           target_hi_val, convex: bool, max_boxes: int = 1200):
        st_fn = state_cvx if convex else state_ncvx
        qt_f = q_f / (1 - q_f)
        Lmax_f = Fraction(1, 1) / qt_f
        q_iv = from_frac(q_f)
        qt_iv = from_frac(qt_f)
        x1_iv = from_frac(1 - gamma_f)
        quad_hi = from_frac((gamma_f - 1) ** 2).hi

        if L_wit == 0:
            lower_cert = from_frac((gamma_f - 1) ** 2).lo
        else:
            r_wit, _, _ = eval_point_ratio_iv(q_f, gamma_f, L_wit, convex)
            lower_cert = r_wit.lo

        gap = target_hi_val - quad_hi
        if gap > zero:
            if mode == "D":
                L_min_val = CTX_LO.sqrt(CTX_LO.divide(CTX_LO.multiply(gap, Decimal("0.85")), qt_iv.hi))
                L_min_val = min(L_min_val, from_frac(Lmax_f).lo / Decimal(2))
            else:
                L_min_val, _ = q_isqrt_bounds((gap * Fraction(85, 100)) / qt_f, D=10**8)
                L_min_val = min(L_min_val, Lmax_f / 2)
            L_min_iv = IV(zero, L_min_val)
            assert (from_frac((gamma_f - 1) ** 2) + qt_iv * L_min_iv.sqr()).hi <= target_hi_val
        else:
            L_min_val = from_frac(Lmax_f / 40).lo

        Lmax_val = from_frac(Lmax_f).hi
        N0 = 32
        queue = [(L_min_val + (Lmax_val - L_min_val) * i / N0,
                  L_min_val + (Lmax_val - L_min_val) * (i + 1) / N0) for i in range(N0)]
        global_ub = max(lower_cert, quad_hi)
        boxes = 0

        def bound_box(a, b):
            L_iv = IV(a, b)
            L_mid = mid_fn(a, b)
            f0_iv = from_ratio(1, 2) * (from_int(1) + qt_iv * L_iv.sqr())
            L_mid_f = 0.5 * (float(a) + float(b))
            ut_h, ss_h = fast_hint_roots(q_f, gamma_f, L_mid_f, convex)

            def Ep_box(s_iv):
                zx, zy, tx, ty, _, tau_iv = st_fn(q_f, L_iv, s_iv)
                return -qt_iv * tau_iv + (zx - x1_iv) * tx + zy * ty

            def gN_box(s_iv):
                zx, zy, tx, ty, _, _ = st_fn(q_f, L_iv, s_iv)
                return (zx - x1_iv) * ty - zy * tx

            # Case 2 (curve-stationary): centered-form MVT upper bound for fixed s = s_test!
            if ss_h is not None and (ut_h is None or ss_h < ut_h):
                s_test = min(scalar_from_f(ss_h), a)
                if s_test < zero:
                    s_test = zero
                pad = (b - a) * 3 + (a / 500)
                s_hi = min(a, s_test + pad)
                if Ep_box(IV(s_hi, s_hi)).lo > zero:
                    # By our 3-line convex-curve lemma: since z_bar turns strictly clockwise,
                    # once gN(s) crosses 0 from + to - it stays < 0 as long as total turning angle < pi!
                    # Checking ty(s_hi) > 0 (since ty(0) >= 0 and T turns clockwise from upper-left to upper-right)
                    # guarantees total turning angle on [0, s_hi] is < pi, so gN(s_hi) > 0 proves gN(s) > 0 on ALL of (0, s_hi]!
                    zx_hi, _, _, ty_hi, _, _ = st_fn(q_f, L_iv, IV(s_hi, s_hi))
                    no_wrap = True if convex else (zx_hi.hi < from_int(2).lo)
                    if no_wrap and ty_hi.lo > zero and gN_box(IV(s_hi, s_hi)).lo > zero:
                        # Centered-form MVT bound: r(L) <= r(L_mid) + dr/dL([a,b]) * ([a,b] - L_mid)!
                        r_mid_iv, _ = eval_curve_ratio_and_deriv(q_f, gamma_f, IV(L_mid, L_mid), s_test, convex)
                        r_direct_iv, dr_iv = eval_curve_ratio_and_deriv(q_f, gamma_f, L_iv, s_test, convex)
                        half_w = IV(a - L_mid, b - L_mid)
                        r_mvt_ub = (r_mid_iv + dr_iv * half_w).hi
                        return min(r_direct_iv.hi, r_mvt_ub)

            # Case 1 (detachment) AND transition (u_tan ~ s_stat):
            # Bracket u_tan(L) in [u_lo, u_hi] for ALL L in [a, b]!
            # If Ep(u_iv) < 0, we are strictly in Subcase 1 (use Envelope-Theorem MVT).
            # If Ep(u_iv) >= 0 (or straddles 0), in BOTH Subcase 1 & 2, E_exact(L) <= E_curve(u_tan(L); L)!
            if ut_h is not None:
                u_c = scalar_from_f(ut_h)
                bw = b - a
                for mul in (2, 5, 12, 30):
                    rad = bw * mul + (bw / 4)
                    u_lo = max(a / 2000, u_c - rad)
                    u_hi = min(a, u_c + rad)
                    if u_lo < u_hi and gN_box(IV(u_lo, u_lo)).lo > zero and gN_box(IV(u_hi, u_hi)).hi < zero:
                        u_iv = IV(u_lo, u_hi)
                        zx, zy, tx, ty, _, tau_iv = st_fn(q_f, L_iv, u_iv)
                        if Ep_box(u_iv).hi >= zero:
                            # Transition box (straddles u_tan = s_stat): in BOTH Subcase 1 and Subcase 2,
                            # E_exact(L) <= E_curve(u_tan(L); L) (since (q/2)(d0+tau)^2 <= (1/2)d0^2 + (qt/2)tau^2)!
                            E_tr = (qt_iv / 2) * tau_iv.sqr() + from_ratio(1, 2) * ((zx - x1_iv).sqr() + zy.sqr())
                            return (E_tr / f0_iv).hi
                        if True:
                            d0 = (zx - x1_iv) * tx + zy * ty
                            D_iv = d0 + L_iv - u_iv
                            E_ub_iv = (q_iv / 2) * D_iv.sqr()
                            direct_ub = (E_ub_iv / f0_iv).hi
                            if direct_ub <= target_hi_val:
                                return direct_ub
                            # Compute exact Envelope-Theorem derivative dr/dL on L_iv x u_iv:
                            # dD/dL = 1 + <dz_bar/dL, T> (since <z - x1, dT/dL> = d0 * <T, dT/dL> = 0!)
                            if not convex:
                                A_iv = from_int(1) + (qt_iv / 2) * L_iv.sqr()
                                aq_iv = (from_int(2) * q_iv) / (from_int(1) + q_iv)
                                om_aq = from_int(1) - aq_iv
                                sa_iv = aq_iv.sqrt()
                                c_iv = (qt_iv * (qt_iv + from_ratio(1, 2)) / A_iv).sqrt()
                                R_iv = from_int(2) * (A_iv - (qt_iv / 2) * tau_iv.sqr()).sqrt()
                                cth_iv = (from_int(2) - zx) / R_iv
                                sth_iv = zy / R_iv
                                dR_dL = from_int(2) * qt_iv * u_iv / R_iv
                                def Fp_u(uv):
                                    uc = IV(min(uv.lo, one), min(uv.hi, one))
                                    u2 = uc.sqr()
                                    om2 = from_int(1) - u2
                                    if om2.lo < zero:
                                        om2 = IV(zero, max(zero, om2.hi))
                                    return (om_aq / sa_iv) * om2.sqrt() / (from_int(1) - om_aq * u2)
                                dth_dL = Fp_u(c_iv * L_iv) * (c_iv / A_iv) - Fp_u(c_iv * tau_iv) * (c_iv * (from_int(1) + (qt_iv / 2) * L_iv * u_iv) / A_iv)
                                dzx_dL = -dR_dL * cth_iv + R_iv * sth_iv * dth_dL
                                dzy_dL = dR_dL * sth_iv + R_iv * cth_iv * dth_dL
                            else:
                                dzx_dL = -qt_iv * u_iv
                                uL = qt_iv * L_iv
                                ut_ = qt_iv * tau_iv
                                omL = from_int(1) - IV(min(uL.lo, one), min(uL.hi, one)).sqr()
                                if omL.lo < zero:
                                    omL = IV(zero, max(zero, omL.hi))
                                omt = from_int(1) - IV(min(ut_.lo, one), min(ut_.hi, one)).sqr()
                                if omt.lo < zero:
                                    omt = IV(zero, max(zero, omt.hi))
                                dzy_dL = omL.sqrt() - omt.sqrt()
                            dD_dL = from_int(1) + dzx_dL * tx + dzy_dL * ty
                            dr_dL = (q_iv * D_iv / f0_iv.sqr()) * (dD_dL * f0_iv - (qt_iv * L_iv / 2) * D_iv)
                            # If strictly monotone on [a, b], sup is at a single endpoint!
                            if dr_dL.lo > zero:
                                # Evaluate exact point ratio at right endpoint b!
                                L_b = IV(b, b)
                                ut_b, _ = fast_hint_roots(q_f, gamma_f, float(b), convex)
                                if ut_b is not None:
                                    for eb in (1e-11, 1e-9, 1e-7, 1e-5):
                                        ub_lo = max(zero, scalar_from_f(ut_b - eb))
                                        ub_hi = min(b, scalar_from_f(ut_b + eb))
                                        if ub_lo < ub_hi:
                                            z1, y1, tx1, ty1, _, _ = st_fn(q_f, L_b, IV(ub_lo, ub_lo))
                                            z2, y2, tx2, ty2, _, _ = st_fn(q_f, L_b, IV(ub_hi, ub_hi))
                                            if ((z1 - x1_iv) * ty1 - y1 * tx1).lo > zero and ((z2 - x1_iv) * ty2 - y2 * tx2).hi < zero:
                                                ub_iv = IV(ub_lo, ub_hi)
                                                zb, yb, txb, tyb, _, _ = st_fn(q_f, L_b, ub_iv)
                                                Db = (zb - x1_iv) * txb + yb * tyb + L_b - ub_iv
                                                f0b = from_ratio(1, 2) * (from_int(1) + qt_iv * L_b.sqr())
                                                return min(direct_ub, ((q_iv / 2) * Db.sqr() / f0b).hi)
                            # General MVT centered at L_mid:
                            L_m = IV(L_mid, L_mid)
                            for em in (1e-11, 1e-9, 1e-7, 1e-5):
                                um_lo = max(zero, scalar_from_f(ut_h - em))
                                um_hi = min(L_mid, scalar_from_f(ut_h + em))
                                if um_lo < um_hi:
                                    z1, y1, tx1, ty1, _, _ = st_fn(q_f, L_m, IV(um_lo, um_lo))
                                    z2, y2, tx2, ty2, _, _ = st_fn(q_f, L_m, IV(um_hi, um_hi))
                                    if ((z1 - x1_iv) * ty1 - y1 * tx1).lo > zero and ((z2 - x1_iv) * ty2 - y2 * tx2).hi < zero:
                                        um_iv = IV(um_lo, um_hi)
                                        zm, ym, txm, tym, _, _ = st_fn(q_f, L_m, um_iv)
                                        Dm = (zm - x1_iv) * txm + ym * tym + L_m - um_iv
                                        f0m = from_ratio(1, 2) * (from_int(1) + qt_iv * L_m.sqr())
                                        rm_iv = (q_iv / 2) * Dm.sqr() / f0m
                                        return min(direct_ub, (rm_iv + dr_dL * IV(a - L_mid, b - L_mid)).hi)
                            return direct_ub

            # Case 3 (no detachment on [0, a], including endpoint s*=L and transition u_tan=L):
            # If gN(a; L_iv) > 0 (with no_wrap and ty(a) > 0), then no detachment occurs in (0, a];
            # hence either no detachment occurs (E_exact <= E_curve(a; L)) or u_tan in [a, L] subset [a, b]
            # (E_exact = (q/2)*(d0 + L - u_tan)^2 <= E_curve(u_tan; L) in E_curve([a, b]; [a, b]))!
            if ut_h is None or ut_h >= float(a) - 0.05 * (float(b) - float(a)):
                zx_a, _, _, ty_a, _, _ = st_fn(q_f, L_iv, IV(a, a))
                no_wrap_a = True if convex else (zx_a.hi < from_int(2).lo)
                if no_wrap_a and ty_a.lo > zero and gN_box(IV(a, a)).lo > zero:
                    zx_ab, zy_ab, _, _, _, tau_ab = st_fn(q_f, L_iv, L_iv)
                    E_ab = (qt_iv / 2) * tau_ab.sqr() + from_ratio(1, 2) * ((zx_ab - x1_iv).sqr() + zy_ab.sqr())
                    return (E_ab / f0_iv).hi

            return from_int(10).hi

        while queue and boxes < max_boxes:
            a, b = queue.pop(0)
            boxes += 1
            ub = bound_box(a, b)
            if ub <= target_hi_val:
                if ub > global_ub:
                    global_ub = ub
                continue
            m = mid_fn(a, b)
            if m == a or m == b:
                global_ub = max(global_ub, ub)
                continue
            queue.append((a, m))
            queue.append((m, b))

        assert not queue, f"B&B ({mode}) did not finish within {max_boxes} boxes (rem={len(queue)}, target={target_hi_val})"
        return lower_cert, global_ub, boxes

    return eval_point_ratio_iv, certify_sup_over_L


# ==============================================================================
# PART 3: EMPIRICAL & ADVERSARIAL FUZZING
# ==============================================================================
def run_fuzz_checks(c3_params, ncvx_wits):
    import numpy as np
    rng = np.random.default_rng(20261220)

    # 1. Fuzz C^3 rational ramp on 20,000 points across R^2
    c, w, D, A, R1, R2 = (float(c3_params[k]) for k in ("c", "w", "D", "A", "R1", "R2"))
    L, m = 1.2, 1.0 / (1.0 - w)

    def eval_ramp(xs):
        s = (xs - 0.8) / L
        R, dR, ddR = np.zeros_like(s), np.zeros_like(s), np.zeros_like(s)
        m1 = (s > 0) & (s < w)
        t = s[m1] / w
        R[m1] = m * w * (2.5 * t**4 - 3 * t**5 + t**6)
        dR[m1] = m * (10 * t**3 - 15 * t**4 + 6 * t**5)
        ddR[m1] = (m / w) * (30 * t**2 - 60 * t**3 + 30 * t**4)
        m2 = (s >= w) & (s <= 1.0 - w)
        R[m2], dR[m2] = m * (0.5 * w + (s[m2] - w)), m
        m3 = (s > 1.0 - w) & (s < 1.0)
        t = (1.0 - s[m3]) / w
        R[m3] = 1.0 - m * w * (2.5 * t**4 - 3 * t**5 + t**6)
        dR[m3] = m * (10 * t**3 - 15 * t**4 + 6 * t**5)
        ddR[m3] = -(m / w) * (30 * t**2 - 60 * t**3 + 30 * t**4)
        R[s >= 1.0] = 1.0
        return R, dR, ddR

    def eval_eta(ys):
        ay, sgn = np.abs(ys), np.sign(ys)
        et, det, ddet = np.zeros_like(ay), np.zeros_like(ay), np.zeros_like(ay)
        dR = R2 - R1
        m1 = ay <= R1
        et[m1], det[m1] = ay[m1], 1.0
        m2 = (ay > R1) & (ay < R2)
        t = (ay[m2] - R1) / dR
        et[m2] = R1 + dR * (t - 2.5 * t**4 + 3 * t**5 - t**6)
        det[m2] = 1.0 - (10 * t**3 - 15 * t**4 + 6 * t**5)
        ddet[m2] = -(30 * t**2 - 60 * t**3 + 30 * t**4) / dR
        m3 = ay >= R2
        et[m3] = R1 + 0.5 * dR
        return sgn * et, det, sgn * ddet

    xs = np.concatenate([rng.uniform(-10, 10, 10000), rng.uniform(0.75, 2.05, 10000)])
    ys = np.concatenate([rng.uniform(-5, 5, 10000), rng.uniform(-1.5 * R2, 1.5 * R2, 10000)])
    R, dR, ddR = eval_ramp(xs)
    et, det, ddet = eval_eta(ys)
    u, du, ddu = 0.5 * xs - D * (1.0 - R), 0.5 + (D / L) * dR, (D / (L * L)) * ddR
    phi, dphi, ddphi = A * (1.0 - R), -(A / L) * dR, -(A / (L * L)) * ddR
    g = u * u + 0.5 * c * phi * phi
    dg = 2 * u * du + c * phi * dphi
    ddg = 2 * (du * du + u * ddu) + c * (dphi * dphi + phi * ddphi)
    fval = g + 0.5 * c * ys * ys - c * phi * et
    fx, fy = dg - c * dphi * et, c * ys - c * phi * det
    Hxx, Hxy, Hyy = ddg - c * ddphi * et, -c * dphi * det, c - c * phi * ddet
    tr, rad = Hxx + Hyy, np.sqrt(0.25 * (Hxx - Hyy) ** 2 + Hxy ** 2)
    lmax, lmin = float((0.5 * tr + rad).max()), float((0.5 * tr - rad).min())
    min_pl, min_f = float((fx * fx + fy * fy - fval).min()), float(fval.min())
    assert min_f >= -1e-15 and min_pl >= -1e-13 and lmax <= 1.0 and lmin >= 0.0
    print(f"[FUZZ 1] C^3 rational ramp (20,000 pts): min_f={min_f:.3e}, min_pl={min_pl:.3e}, eigs in [{lmin:.6f}, {lmax:.6f}] -> PASS", flush=True)

    # 2. Fuzz 1D exactness across 2,000 random nonconvex 1D PL functions
    max_1d_excess = -1e100
    n_1d_tests = 2000
    for _ in range(n_1d_tests):
        q_t = rng.uniform(0.05, 0.95)
        gamma_t = rng.uniform(0.05, 1.95)
        dt, N_s = 0.01, 300
        f_arr, g_arr = np.zeros(N_s + 1), np.zeros(N_s + 1)
        cur_f, cur_g = 0.0, 0.0
        slope0 = rng.uniform(q_t, 1.0)
        for i in range(N_s):
            sl = slope0 if i < 5 else rng.uniform(-1.0, 1.0)
            g_try = cur_g + sl * dt
            f_try = cur_f + cur_g * dt + 0.5 * sl * dt * dt
            if g_try < 0 or f_try < 0 or g_try * g_try < 2.0 * q_t * f_try + 1e-10:
                sl = rng.uniform(q_t, 1.0)
                g_try = cur_g + sl * dt
                f_try = cur_f + cur_g * dt + 0.5 * sl * dt * dt
            cur_g, cur_f = g_try, f_try
            f_arr[i + 1], g_arr[i + 1] = cur_f, cur_g
        idx0 = int(rng.integers(20, N_s))
        x0, f0, g0 = idx0 * dt, f_arr[idx0], g_arr[idx0]
        x1 = abs(x0 - gamma_t * g0)
        pos = x1 / dt
        i1 = min(N_s - 1, int(pos))
        frac = pos - i1
        if i1 < N_s - 1:
            sl_loc = (g_arr[i1 + 1] - g_arr[i1]) / dt
            f1 = f_arr[i1] + g_arr[i1] * (frac * dt) + 0.5 * sl_loc * (frac * dt) ** 2
        else:
            f1 = f_arr[N_s] + g_arr[N_s] * (x1 - N_s * dt) + 0.5 * q_t * (x1 - N_s * dt) ** 2
        excess = (f1 / f0) - max(1.0 - gamma_t * q_t, gamma_t - 1.0) ** 2
        if excess > max_1d_excess:
            max_1d_excess = excess
    assert max_1d_excess <= 1e-9
    print(f"[FUZZ 2] 1D exactness ({n_1d_tests} random nonconvex 1D PL functions): max(ratio - bound) = {max_1d_excess:.3e} <= 0 -> PASS", flush=True)

    # 3. Direct 2D Moreau evaluation check at (1/2, 71/50)
    w_71 = ncvx_wits["(1/2, 71/50)"]
    verts = np.array([[float(v[0]), float(v[1])] for v in w_71["verts"]])
    T0 = np.array([float(w_71["T0"][0]), float(w_71["T0"][1])])
    z0 = np.array([float(w_71["z0"][0]), float(w_71["z0"][1])])
    psi0, c2 = float(w_71["psi0"]), float(w_71["c2"])
    x1 = np.array([-0.42, 0.0])
    a_v = np.maximum(0.0, (verts - z0) @ T0)
    J_v = psi0 + verts[:, 0] + c2 * a_v**2 - 0.25 * np.sum(verts**2, axis=1) + 0.5 * np.sum((verts - x1) ** 2, axis=1)
    emp_ratio = float(J_v.min()) / (psi0 + 0.5)
    assert emp_ratio >= float(w_71["ratio_A"]) - 1e-12
    print(f"[FUZZ 3] Direct 2D Moreau check at (1/2, 71/50): emp_ratio={emp_ratio:.10f} >= cert_ratio={float(w_71['ratio_A']):.10f} -> PASS", flush=True)


def _run_bench_job(spec):
    label, qf, gf, cvx, Lwit, rlo, rhi = spec
    eval_D, sup_D = make_iv_verifier("D")
    eval_Q, sup_Q = make_iv_verifier("Q")
    rlo_D, rhi_D = DInterval.from_frac(rlo).lo, DInterval.from_frac(rhi).hi
    lo_D, hi_D, bD = sup_D(qf, gf, Lwit, rhi_D, cvx, max_boxes=1200)
    assert lo_D >= rlo_D and hi_D <= rhi_D, f"Stack B failed {label}: [{lo_D}, {hi_D}] not in [{rlo_D}, {rhi_D}]"
    lo_Q, hi_Q, bQ = sup_Q(qf, gf, Lwit, rhi, cvx, max_boxes=1200)
    assert lo_Q >= rlo and hi_Q <= rhi, f"Stack A failed {label}: [{float(lo_Q)}, {float(hi_Q)}]"
    assert max(lo_D, DInterval.from_frac(lo_Q).lo) <= min(hi_D, DInterval.from_frac(hi_Q).hi)
    return f"[{label}] Stack B: [{lo_D:.10f}, {hi_D:.10f}] ({bD}b) | Stack A: [{float(lo_Q):.10f}, {float(hi_Q):.10f}] ({bQ}b) [PASS]"


def _run_post_job(spec):
    label, qf, gf, cvx, quad_exact = spec
    eval_D, sup_D = make_iv_verifier("D")
    eval_Q, sup_Q = make_iv_verifier("Q")
    Pval = (qf * gf**2 - (2 * qf - 1) * gf - 2 * (1 - qf)) if cvx else ((1 + qf) * gf**2 - (1 + qf) * gf - 2 * (1 - qf))
    assert Pval > 0 and (gf - 1) ** 2 == quad_exact
    _, hi_D, bD = sup_D(qf, gf, Fraction(0), DInterval.from_frac(quad_exact).hi, cvx, max_boxes=1200)
    _, hi_Q, bQ = sup_Q(qf, gf, Fraction(0), quad_exact, cvx, max_boxes=1200)
    assert hi_D <= DInterval.from_frac(quad_exact).hi and hi_Q <= quad_exact
    return f"[{label}] P = {Pval} > 0, exact Phi = (gamma-1)^2 = {quad_exact} ({float(quad_exact):.6f}), B&B=({bD}b,{bQ}b) [PASS]"


def main():
    t0 = time.time()
    print("=" * 78, flush=True)
    print("TIER-1 DUAL-STACK ZERO-FLOAT CERTIFICATION SUITE FOR BLUEPRINT LEMMA L6", flush=True)
    print("=" * 78, flush=True)
    print(f"Stack A pi in [{float(Q_PI.lo):.15f}, {float(Q_PI.hi):.15f}]", flush=True)
    print(f"Stack B pi in [{D_PI.lo:.15f}, {D_PI.hi:.15f}]", flush=True)
    assert DInterval.from_frac(Q_PI.lo).lo <= D_PI.hi and D_PI.lo <= DInterval.from_frac(Q_PI.hi).hi

    print("\n--- PART 1: ZERO-FLOAT RATIONAL d=2 COUNTEREXAMPLES (STACK A + STACK B) ---", flush=True)
    r_c3_A, r_c3_B = verify_c3_ramp_dual_stack()
    print(f"[1a] C^3 Rational Ramp (1/2, 6/5): Stack A = {r_c3_A} ({float(r_c3_A):.10f}), Stack B lo = {r_c3_B.lo:.10f} > 4/25 = 0.16 [PASS]", flush=True)

    cvx_specs = [
        ("1b-CVX (1/2, 4/3)", Fraction(1, 2), Fraction(4, 3), Fraction(967, 1000), Fraction(577, 1000), Fraction(4, 25), 140, 50, 3000),
        ("1c-CVX (1/4, 8/5)", Fraction(1, 4), Fraction(8, 5), Fraction(274, 100), Fraction(977, 1000), Fraction(409, 1000), 120, 50, 3000),
    ]
    for name, qf, gf, Lf, u0f, target, narc, nseg, pm in cvx_specs:
        rA, rBlo, m, _, _ = build_and_verify_cvx_dual_stack(qf, gf, Lf, u0f, n_arc=narc, n_seg=nseg, pyth_m=pm)
        assert rA > target and rBlo > CTX_HI.divide(Decimal(target.numerator), Decimal(target.denominator))
        print(f"[{name}] Pythagorean-arc CVX (m={m}): Stack A = {float(rA):.10f}, Stack B lo = {rBlo:.10f} > {float(target):.4f} [PASS]", flush=True)

    ncvx_specs = [
        ("1b-NCVX (1/2, 4/3)", "(1/2, 4/3)", Fraction(1, 2), Fraction(4, 3), Fraction(977, 1000), Fraction(502, 1000), Fraction(9, 50), 300),
        ("1c-NCVX (1/4, 8/5)", "(1/4, 8/5)", Fraction(1, 4), Fraction(8, 5), Fraction(2775, 1000), Fraction(2515, 10000), Fraction(93, 200), 260),
        ("1d-NCVX (1/2, 7/5)", "(1/2, 7/5)", Fraction(1, 2), Fraction(7, 5), Fraction(877, 1000), Fraction(503, 1000), Fraction(4, 25), 260),
        ("1e-NCVX (1/2, 71/50)", "(1/2, 71/50)", Fraction(1, 2), Fraction(71, 50), Fraction(799, 1000), Fraction(503, 1000), Fraction(441, 2500), 260),
    ]
    ncvx_wits = {}
    for name, key, qf, gf, Lf, qeff, target, narc in ncvx_specs:
        rA, rBlo, nv, verts, T0, z0, psi0, c2, _ = build_and_verify_ncvx_dual_stack(qf, gf, Lf, qeff, n_arc=narc)
        assert rA > target and rBlo > CTX_HI.divide(Decimal(target.numerator), Decimal(target.denominator))
        ncvx_wits[key] = {"ratio_A": rA, "ratio_B_lo": rBlo, "nv": nv, "verts": verts, "T0": T0, "z0": z0, "psi0": psi0, "c2": c2}
        print(f"[{name}] Rationalized NCVX (V={nv}): Stack A = {float(rA):.10f}, Stack B lo = {rBlo:.10f} > {float(target):.4f} [PASS]", flush=True)

    q_sep, g_sep = Fraction(1, 2), Fraction(71, 50)
    P_cvx_sep = q_sep * g_sep**2 - (2 * q_sep - 1) * g_sep - 2 * (1 - q_sep)
    P_ncvx_sep = (1 + q_sep) * g_sep**2 - (1 + q_sep) * g_sep - 2 * (1 - q_sep)
    assert P_cvx_sep == Fraction(41, 5000) > 0 and P_ncvx_sep == Fraction(-527, 5000) < 0
    print(f"[1e-SEP] Exact rational phase separation at (1/2, 71/50): P_cvx = {P_cvx_sep} > 0, P_ncvx = {P_ncvx_sep} < 0 [PASS]", flush=True)

    print("\n--- PART 2: DUAL-STACK OUTWARD-INTERVAL VERIFICATION OF Phi(gamma, q) ---", flush=True)
    eval_D, sup_D = make_iv_verifier("D")
    eval_Q, sup_Q = make_iv_verifier("Q")

    for qf, gf, exact_r in [(Fraction(1, 2), Fraction(1, 2), Fraction(9, 16)),
                            (Fraction(1, 2), Fraction(1, 1), Fraction(1, 4))]:
        assert (1 - gf * qf) ** 2 == exact_r
        print(f"[Regime 1] (q={qf}, gamma={gf}): exact Phi = (1 - gamma*q)^2 = {exact_r} = {float(exact_r):.6f} [PASS]", flush=True)

    bench_specs = [
        ("NCVX cusp (1/2, 4/3)", Fraction(1, 2), Fraction(4, 3), False, Fraction(9775077, 10000000), Fraction(1825615, 10**7), Fraction(1825616, 10**7)),
        ("CVX  cusp (1/2, 4/3)", Fraction(1, 2), Fraction(4, 3), True,  Fraction(9673103, 10000000), Fraction(162991, 10**6),  Fraction(162992, 10**6)),
        ("NCVX cusp (1/4, 8/5)", Fraction(1, 4), Fraction(8, 5), False, Fraction(27755113, 10000000), Fraction(4699246, 10**7), Fraction(4699248, 10**7)),
        ("CVX  cusp (1/4, 8/5)", Fraction(1, 4), Fraction(8, 5), True,  Fraction(27391526, 10000000), Fraction(414006, 10**6),  Fraction(414007, 10**6)),
        ("NCVX detach (1/2, 11/10)", Fraction(1, 2), Fraction(11, 10), False, Fraction(1, 1), Fraction(2118018, 10**7), Fraction(2118020, 10**7)),
        ("NCVX detach (1/2, 6/5)",   Fraction(1, 2), Fraction(6, 5),   False, Fraction(1, 1), Fraction(1913194, 10**7), Fraction(1913196, 10**7)),
        ("NCVX above-cusp (1/2, 7/5)", Fraction(1, 2), Fraction(7, 5), False, Fraction(8767129, 10000000), Fraction(1878072, 10**7), Fraction(1878074, 10**7)),
        ("NCVX sep (1/2, 71/50) [EXACT SUP]", Fraction(1, 2), Fraction(71, 50), False, Fraction(7990056, 10000000), Fraction(19194307, 10**8), Fraction(19194308, 10**8)),
    ]

    with ProcessPoolExecutor(max_workers=12) as pool:
        bench_futs = [pool.submit(_run_bench_job, sp) for sp in bench_specs]
        post_specs = [
            ("CVX  Regime 3 (1/2, 71/50)", Fraction(1, 2), Fraction(71, 50), True,  Fraction(441, 2500)),
            ("NCVX Regime 3 (1/2, 37/25)", Fraction(1, 2), Fraction(37, 25), False, Fraction(144, 625)),
            ("NCVX Regime 3 (1/4, 43/25)", Fraction(1, 4), Fraction(43, 25), False, Fraction(324, 625)),
        ]
        post_futs = [pool.submit(_run_post_job, sp) for sp in post_specs]
        for fut in bench_futs:
            print(fut.result(), flush=True)

        slice_D, _, _ = eval_D(Fraction(1, 2), Fraction(71, 50), Fraction(4, 5), False)
        slice_Q, _, _ = eval_Q(Fraction(1, 2), Fraction(71, 50), Fraction(4, 5), False)
        assert slice_D.lo >= Decimal("0.1919428") and slice_D.hi <= Decimal("0.1919430")
        assert slice_Q.lo >= Fraction(1919428, 10**7) and slice_Q.hi <= Fraction(1919430, 10**7)
        print(f"[Diagnostic (1/2, 71/50) at L=4/5] Stack B: [{slice_D.lo:.12f}, {slice_D.hi:.12f}] subset [0.1919428, 0.1919430]", flush=True)

        for fut in post_futs:
            print(fut.result(), flush=True)

    print("\n--- PART 3: EMPIRICAL & ADVERSARIAL FUZZING ---", flush=True)
    c3_params = {
        "c": Fraction(23, 25), "w": Fraction(1, 12), "D": Fraction(1, 10000),
        "A": Fraction(7, 500), "R1": Fraction(7, 25), "R2": Fraction(28, 25),
    }
    run_fuzz_checks(c3_params, ncvx_wits)
    print(f"\nALL DUAL-STACK ZERO-FLOAT CERTIFICATIONS & FUZZ CHECKS PASSED in {time.time() - t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
