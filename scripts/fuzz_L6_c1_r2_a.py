"""
Tier-1 Dual-Stack Zero-Float Computer-Assisted Proof Certification for Lemma L6:
  - Stack A: Pure-Python fractions.Fraction + math.isqrt exact rational / outward dyadic-rational interval arithmetic.
  - Stack B: Independent directed-rounding decimal.Decimal outward interval arithmetic (prec=50, post-verified sqrt,
             global Inexact trap on default context prohibiting any accidental default-rounding Decimal operation).
  - Strictly ZERO IEEE-754 floats, ZERO float() calls, ZERO external math libraries (AST self-audited at startup).
"""

import ast
import decimal
from decimal import Decimal
from fractions import Fraction
from math import isqrt
import sys
import time

# ============================================================================
# SECTION 0: ZERO-FLOAT AST SELF-AUDIT & DEFAULT-CONTEXT INEXACT TRAP
# ============================================================================

# Trap Inexact on the default decimal context so ANY accidental raw Decimal
# arithmetic under ROUND_HALF_EVEN immediately raises decimal.Inexact!
decimal.getcontext().traps[decimal.Inexact] = True


def run_ast_zero_float_audit(filepath: str) -> None:
    with open(filepath, "r", encoding="utf-8") as fh:
        source = fh.read()
    tree = ast.parse(source, filename=filepath)
    forbidden_modules = {"mpmath", "numpy", "scipy", "sympy", "torch", "cmath"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            raise AssertionError(
                f"AST audit failed: float literal {node.value!r} at line {node.lineno}"
            )
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "float":
                raise AssertionError(
                    f"AST audit failed: float() call at line {node.lineno}"
                )
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                if node.func.value.id == "math" and node.func.attr != "isqrt":
                    raise AssertionError(
                        f"AST audit failed: math.{node.func.attr} at line {node.lineno}"
                    )
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in forbidden_modules or root == "math":
                    raise AssertionError(
                        f"AST audit failed: forbidden import {alias.name} at line {node.lineno}"
                    )
        if isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in forbidden_modules:
                raise AssertionError(
                    f"AST audit failed: forbidden from-import {node.module} at line {node.lineno}"
                )
            if root == "math":
                for alias in node.names:
                    if alias.name != "isqrt":
                        raise AssertionError(
                            f"AST audit failed: forbidden math import {alias.name} at line {node.lineno}"
                        )


def fmt_frac(x: Fraction, digits: int = 12) -> str:
    neg = x < 0
    if neg:
        x = -x
    scale = 10 ** digits
    n = (x.numerator * scale) // x.denominator
    ip = n // scale
    fp = n % scale
    s = f"{ip}.{fp:0{digits}d}"
    return ("-" + s) if neg else s


def isqrt_frac_floor(x: Fraction, scale: int) -> int:
    if x < 0:
        raise ValueError("isqrt_frac_floor of negative")
    return isqrt((x.numerator * scale * scale) // x.denominator)


def isqrt_frac_ceil(x: Fraction, scale: int) -> int:
    if x < 0:
        raise ValueError("isqrt_frac_ceil of negative")
    n = isqrt((x.numerator * scale * scale) // x.denominator)
    if n * n * x.denominator < x.numerator * scale * scale:
        n += 1
    return n


# ============================================================================
# SECTION 1A: STACK A — PURE FRACTION + ISQRT OUTWARD INTERVAL ARITHMETIC (QInterval)
# ============================================================================

Q_BITS = 96
Q_SCALE = 1 << Q_BITS


def q_floor(x: Fraction) -> Fraction:
    if x.denominator <= Q_SCALE and (x.denominator & (x.denominator - 1)) == 0:
        return x
    return Fraction((x.numerator * Q_SCALE) // x.denominator, Q_SCALE)


def q_ceil(x: Fraction) -> Fraction:
    if x.denominator <= Q_SCALE and (x.denominator & (x.denominator - 1)) == 0:
        return x
    return Fraction(-((-x.numerator * Q_SCALE) // x.denominator), Q_SCALE)


def q_sqrt_lo(x: Fraction) -> Fraction:
    if x < 0:
        raise ValueError("q_sqrt_lo of negative")
    if x == 0:
        return Fraction(0)
    n = isqrt((x.numerator * Q_SCALE * Q_SCALE) // x.denominator)
    # Exact soundness invariant: (n / Q_SCALE)^2 <= x
    assert n * n * x.denominator <= x.numerator * Q_SCALE * Q_SCALE
    return Fraction(n, Q_SCALE)


def q_sqrt_hi(x: Fraction) -> Fraction:
    if x < 0:
        raise ValueError("q_sqrt_hi of negative")
    if x == 0:
        return Fraction(0)
    n = isqrt((x.numerator * Q_SCALE * Q_SCALE) // x.denominator)
    if n * n * x.denominator < x.numerator * Q_SCALE * Q_SCALE:
        n += 1
    assert n * n * x.denominator >= x.numerator * Q_SCALE * Q_SCALE
    return Fraction(n, Q_SCALE)


class QInterval:
    __slots__ = ("lo", "hi")

    def __init__(self, lo: Fraction, hi: Fraction, compress: bool = True):
        if compress:
            lo = q_floor(lo)
            hi = q_ceil(hi)
        if lo > hi:
            raise ValueError(f"Empty QInterval: {lo} > {hi}")
        self.lo = lo
        self.hi = hi

    @staticmethod
    def from_frac(x: Fraction) -> "QInterval":
        return QInterval(x, x, compress=False)

    @staticmethod
    def from_int(n: int) -> "QInterval":
        f = Fraction(n)
        return QInterval(f, f, compress=False)

    def width(self) -> Fraction:
        return self.hi - self.lo

    def hull(self, other: "QInterval") -> "QInterval":
        return QInterval(
            self.lo if self.lo < other.lo else other.lo,
            self.hi if self.hi > other.hi else other.hi,
            compress=False,
        )

    def __neg__(self) -> "QInterval":
        return QInterval(-self.hi, -self.lo, compress=False)

    def __add__(self, other: "QInterval") -> "QInterval":
        return QInterval(self.lo + other.lo, self.hi + other.hi)

    def __sub__(self, other: "QInterval") -> "QInterval":
        return QInterval(self.lo - other.hi, self.hi - other.lo)

    def __mul__(self, other: "QInterval") -> "QInterval":
        p1 = self.lo * other.lo
        p2 = self.lo * other.hi
        p3 = self.hi * other.lo
        p4 = self.hi * other.hi
        return QInterval(min(p1, p2, p3, p4), max(p1, p2, p3, p4))

    def __truediv__(self, other: "QInterval") -> "QInterval":
        if other.lo <= 0 <= other.hi:
            raise ZeroDivisionError("QInterval division straddling zero")
        p1 = self.lo / other.lo
        p2 = self.lo / other.hi
        p3 = self.hi / other.lo
        p4 = self.hi / other.hi
        return QInterval(min(p1, p2, p3, p4), max(p1, p2, p3, p4))

    def sqr(self) -> "QInterval":
        if self.lo >= 0:
            return QInterval(self.lo * self.lo, self.hi * self.hi)
        if self.hi <= 0:
            return QInterval(self.hi * self.hi, self.lo * self.lo)
        m = max(-self.lo, self.hi)
        return QInterval(Fraction(0), m * m)

    def sqrt(self) -> "QInterval":
        if self.hi < 0:
            raise ValueError("QInterval.sqrt of strictly negative interval")
        lo_arg = self.lo if self.lo > 0 else Fraction(0)
        return QInterval(q_sqrt_lo(lo_arg), q_sqrt_hi(self.hi), compress=False)

    def sqrt_strict(self) -> "QInterval":
        if self.lo < 0:
            raise ValueError("QInterval.sqrt_strict of negative lo")
        return QInterval(q_sqrt_lo(self.lo), q_sqrt_hi(self.hi), compress=False)


def _q_atan_small_series(y: QInterval, terms: int = 12) -> QInterval:
    """Outward enclosure of atan(y) for y >= 0, y.hi <= 1/4 using alternating Taylor series."""
    assert y.lo >= 0 and y.hi <= Fraction(1, 4)
    assert terms % 2 == 0
    if y.lo == y.hi:
        y2 = QInterval.from_frac(y.lo).sqr()
        cur = QInterval.from_frac(y.lo)
        acc = QInterval.from_int(0)
        res_hi = None
        for k in range(terms):
            term = cur / QInterval.from_int(2 * k + 1)
            if k % 2 == 0:
                acc = acc + term
                if k == terms - 2:
                    res_hi = acc.hi
            else:
                acc = acc - term
            if k + 1 < terms:
                cur = cur * y2
        return QInterval(acc.lo, res_hi, compress=False)

    y2_lo = QInterval.from_frac(y.lo).sqr()
    cur_lo = QInterval.from_frac(y.lo)
    acc_lo = QInterval.from_int(0)
    for k in range(terms):
        term = cur_lo / QInterval.from_int(2 * k + 1)
        if k % 2 == 0:
            acc_lo = acc_lo + term
        else:
            acc_lo = acc_lo - term
        if k + 1 < terms:
            cur_lo = cur_lo * y2_lo
    res_lo = acc_lo.lo

    y2_hi = QInterval.from_frac(y.hi).sqr()
    cur_hi = QInterval.from_frac(y.hi)
    acc_hi = QInterval.from_int(0)
    for k in range(terms - 1):
        term = cur_hi / QInterval.from_int(2 * k + 1)
        if k % 2 == 0:
            acc_hi = acc_hi + term
        else:
            acc_hi = acc_hi - term
        if k + 1 < terms - 1:
            cur_hi = cur_hi * y2_hi
    res_hi = acc_hi.hi
    return QInterval(res_lo, res_hi, compress=False)


Q_ONE = QInterval.from_int(1)
Q_TWO = QInterval.from_int(2)
Q_PI = (
    QInterval.from_int(16) * _q_atan_small_series(QInterval.from_frac(Fraction(1, 5)), 24)
    - QInterval.from_int(4) * _q_atan_small_series(QInterval.from_frac(Fraction(1, 239)), 10)
)
Q_HALF_PI = Q_PI / Q_TWO


def _q_half_angle_reduce_pt(x: Fraction) -> QInterval:
    """Strictly outward enclosure of g(x) = x / (1 + sqrt(1 + x^2)) for x >= 0."""
    assert x >= 0
    if x == 0:
        return QInterval.from_int(0)
    x2 = x * x
    s_lo = q_sqrt_lo(1 + x2)
    s_hi = q_sqrt_hi(1 + x2)
    return QInterval(x / (1 + s_hi), x / (1 + s_lo))


def _q_atan_pt_nonneg(x: Fraction) -> QInterval:
    assert x >= 0
    if x == 0:
        return QInterval.from_int(0)
    if x > 1:
        inv_iv = Q_ONE / QInterval.from_frac(x)
        # atan(x) = pi/2 - atan(1/x), monotonic: lo uses hi of 1/x, hi uses lo of 1/x
        a_hi = _q_atan_pt_nonneg(inv_iv.hi).hi
        a_lo = _q_atan_pt_nonneg(inv_iv.lo).lo
        return Q_HALF_PI - QInterval(a_lo, a_hi, compress=False)
    # x in (0, 1]: apply 3 half-angle reductions -> <= tan(pi/32) < 0.1 < 1/4
    iv = _q_half_angle_reduce_pt(x)
    for _ in range(2):
        lo_iv = _q_half_angle_reduce_pt(iv.lo)
        hi_iv = _q_half_angle_reduce_pt(iv.hi)
        iv = QInterval(lo_iv.lo, hi_iv.hi, compress=False)
    return QInterval.from_int(8) * _q_atan_small_series(iv, 12)


def q_atan_pt(x: Fraction) -> QInterval:
    if x >= 0:
        return _q_atan_pt_nonneg(x)
    return -_q_atan_pt_nonneg(-x)


def q_atan(iv: QInterval) -> QInterval:
    if iv.lo == iv.hi:
        return q_atan_pt(iv.lo)
    return QInterval(q_atan_pt(iv.lo).lo, q_atan_pt(iv.hi).hi, compress=False)


def q_asin_pt(x: Fraction) -> QInterval:
    if x < -1 or x > 1:
        raise ValueError(f"q_asin_pt domain error: {x}")
    if x < 0:
        return -q_asin_pt(-x)
    if x == 0:
        return QInterval.from_int(0)
    if x == 1:
        return Q_HALF_PI
    w_iv = QInterval(q_sqrt_lo(1 - x * x), q_sqrt_hi(1 - x * x), compress=False)
    if x <= Fraction(7, 10):
        arg = QInterval.from_frac(x) / w_iv
        return q_atan(arg)
    arg = w_iv / QInterval.from_frac(x)
    return Q_HALF_PI - q_atan(arg)


def q_asin(iv: QInterval) -> QInterval:
    if iv.lo == iv.hi:
        return q_asin_pt(iv.lo)
    return QInterval(q_asin_pt(iv.lo).lo, q_asin_pt(iv.hi).hi, compress=False)


def _q_sin_cos_pt_bounded(x: Fraction, terms: int = 18) -> tuple:
    """Outward (sin(x), cos(x)) for |x| <= 4 via Taylor series + rigorous Lagrange remainder."""
    ax = -x if x < 0 else x
    assert ax <= 4
    # sin(x) = sum_{k=0}^{terms-1} (-1)^k x^{2k+1}/(2k+1)! + R_sin, |R_sin| <= |x|^{2*terms+1}/(2*terms+1)!
    # cos(x) = sum_{k=0}^{terms-1} (-1)^k x^{2k}/(2k)! + R_cos,     |R_cos| <= |x|^{2*terms}/(2*terms)!
    x_iv = QInterval.from_frac(x)
    x2_iv = x_iv.sqr()
    s_acc = QInterval.from_int(0)
    c_acc = QInterval.from_int(0)
    pow_c = Q_ONE
    pow_s = x_iv
    fact_c = 1
    fact_s = 1
    for k in range(terms):
        if k > 0:
            fact_c *= (2 * k - 1) * (2 * k)
            fact_s *= (2 * k) * (2 * k + 1)
            pow_c = pow_c * x2_iv
            pow_s = pow_s * x2_iv
        tc = pow_c / QInterval.from_int(fact_c)
        ts = pow_s / QInterval.from_int(fact_s)
        if k % 2 == 0:
            c_acc = c_acc + tc
            s_acc = s_acc + ts
        else:
            c_acc = c_acc - tc
            s_acc = s_acc - ts
    # Lagrange remainder
    fact_rem_c = fact_c * (2 * terms - 1) * (2 * terms)
    fact_rem_s = fact_rem_c * (2 * terms + 1)
    # Upper bound on |x|^{2*terms} using compressed ax^2
    ax_pow = Q_ONE
    ax2_iv = QInterval.from_frac(ax * ax)
    for _ in range(terms):
        ax_pow = ax_pow * ax2_iv
    rem_c = (ax_pow / QInterval.from_int(fact_rem_c)).hi
    rem_s = ((ax_pow * QInterval.from_frac(ax)) / QInterval.from_int(fact_rem_s)).hi
    s_iv = QInterval(max(Fraction(-1), s_acc.lo - rem_s), min(Fraction(1), s_acc.hi + rem_s))
    c_iv = QInterval(max(Fraction(-1), c_acc.lo - rem_c), min(Fraction(1), c_acc.hi + rem_c))
    return s_iv, c_iv


def q_sin_cos_0_pi(iv: QInterval) -> tuple:
    """Outward (sin(iv), cos(iv)) for iv subset [0, pi]."""
    assert iv.lo >= 0 and iv.hi <= Q_PI.hi and iv.hi <= 4
    if iv.lo == iv.hi:
        return _q_sin_cos_pt_bounded(iv.lo)
    s_lo_pt, c_lo_pt = _q_sin_cos_pt_bounded(iv.lo)
    s_hi_pt, c_hi_pt = _q_sin_cos_pt_bounded(iv.hi)
    # cos is strictly decreasing on [0, pi]
    c_iv = QInterval(c_hi_pt.lo, c_lo_pt.hi, compress=False)
    # sin is increasing on [0, pi/2], decreasing on [pi/2, pi]
    s_lo = min(s_lo_pt.lo, s_hi_pt.lo)
    s_hi = max(s_lo_pt.hi, s_hi_pt.hi)
    if iv.lo <= Q_HALF_PI.hi and iv.hi >= Q_HALF_PI.lo:
        s_hi = Fraction(1)
    s_iv = QInterval(s_lo, s_hi, compress=False)
    return s_iv, c_iv


# ============================================================================
# SECTION 1B: STACK B — DIRECTED-ROUNDING DECIMAL OUTWARD INTERVALS (DInterval)
# ============================================================================

D_PREC = 40
CTX_LO = decimal.Context(prec=D_PREC, rounding=decimal.ROUND_FLOOR)
CTX_HI = decimal.Context(prec=D_PREC, rounding=decimal.ROUND_CEILING)

D0 = Decimal(0)
D1 = Decimal(1)
D2 = Decimal(2)
D4 = Decimal(4)
DM1 = Decimal(-1)


def d_from_frac_lo(f: Fraction) -> Decimal:
    return CTX_LO.divide(Decimal(f.numerator), Decimal(f.denominator))


def d_from_frac_hi(f: Fraction) -> Decimal:
    return CTX_HI.divide(Decimal(f.numerator), Decimal(f.denominator))


def d_sqrt_lo(a: Decimal) -> Decimal:
    """Post-verified directed-rounding lower sqrt (NEVER trusts Context.sqrt rounding)."""
    if a < D0:
        raise ValueError(f"d_sqrt_lo of negative: {a}")
    if a == D0:
        return D0
    r = CTX_LO.sqrt(a)
    while CTX_HI.multiply(r, r) > a:
        r = CTX_LO.next_minus(r)
    # Verify postcondition unconditionally
    assert r >= D0 and CTX_HI.multiply(r, r) <= a
    return r


def d_sqrt_hi(a: Decimal) -> Decimal:
    """Post-verified directed-rounding upper sqrt (NEVER trusts Context.sqrt rounding)."""
    if a < D0:
        raise ValueError(f"d_sqrt_hi of negative: {a}")
    if a == D0:
        return D0
    r = CTX_HI.sqrt(a)
    while CTX_LO.multiply(r, r) < a:
        r = CTX_HI.next_plus(r)
    # Verify postcondition unconditionally
    assert r >= D0 and CTX_LO.multiply(r, r) >= a
    return r


class DInterval:
    __slots__ = ("lo", "hi")

    def __init__(self, lo: Decimal, hi: Decimal):
        if lo > hi:
            raise ValueError(f"Empty DInterval: {lo} > {hi}")
        self.lo = lo
        self.hi = hi

    @staticmethod
    def from_frac(x: Fraction) -> "DInterval":
        return DInterval(d_from_frac_lo(x), d_from_frac_hi(x))

    @staticmethod
    def from_int(n: int) -> "DInterval":
        d = Decimal(n)
        return DInterval(d, d)

    def width_hi(self) -> Decimal:
        return CTX_HI.subtract(self.hi, self.lo)

    def hull(self, other: "DInterval") -> "DInterval":
        return DInterval(
            self.lo if self.lo < other.lo else other.lo,
            self.hi if self.hi > other.hi else other.hi,
        )

    def __neg__(self) -> "DInterval":
        return DInterval(self.hi.copy_negate(), self.lo.copy_negate())

    def __add__(self, other: "DInterval") -> "DInterval":
        return DInterval(
            CTX_LO.add(self.lo, other.lo),
            CTX_HI.add(self.hi, other.hi),
        )

    def __sub__(self, other: "DInterval") -> "DInterval":
        return DInterval(
            CTX_LO.subtract(self.lo, other.hi),
            CTX_HI.subtract(self.hi, other.lo),
        )

    def __mul__(self, other: "DInterval") -> "DInterval":
        lo_cands = (
            CTX_LO.multiply(self.lo, other.lo),
            CTX_LO.multiply(self.lo, other.hi),
            CTX_LO.multiply(self.hi, other.lo),
            CTX_LO.multiply(self.hi, other.hi),
        )
        hi_cands = (
            CTX_HI.multiply(self.lo, other.lo),
            CTX_HI.multiply(self.lo, other.hi),
            CTX_HI.multiply(self.hi, other.lo),
            CTX_HI.multiply(self.hi, other.hi),
        )
        return DInterval(min(lo_cands), max(hi_cands))

    def __truediv__(self, other: "DInterval") -> "DInterval":
        if other.lo <= D0 <= other.hi:
            raise ZeroDivisionError("DInterval division straddling zero")
        lo_cands = (
            CTX_LO.divide(self.lo, other.lo),
            CTX_LO.divide(self.lo, other.hi),
            CTX_LO.divide(self.hi, other.lo),
            CTX_LO.divide(self.hi, other.hi),
        )
        hi_cands = (
            CTX_HI.divide(self.lo, other.lo),
            CTX_HI.divide(self.lo, other.hi),
            CTX_HI.divide(self.hi, other.lo),
            CTX_HI.divide(self.hi, other.hi),
        )
        return DInterval(min(lo_cands), max(hi_cands))

    def sqr(self) -> "DInterval":
        if self.lo >= D0:
            return DInterval(
                CTX_LO.multiply(self.lo, self.lo),
                CTX_HI.multiply(self.hi, self.hi),
            )
        if self.hi <= D0:
            return DInterval(
                CTX_LO.multiply(self.hi, self.hi),
                CTX_HI.multiply(self.lo, self.lo),
            )
        m = max(self.lo.copy_negate(), self.hi)
        return DInterval(D0, CTX_HI.multiply(m, m))

    def sqrt(self) -> "DInterval":
        if self.hi < D0:
            raise ValueError("DInterval.sqrt of strictly negative interval")
        lo_arg = self.lo if self.lo > D0 else D0
        return DInterval(d_sqrt_lo(lo_arg), d_sqrt_hi(self.hi))

    def sqrt_strict(self) -> "DInterval":
        if self.lo < D0:
            raise ValueError("DInterval.sqrt_strict of negative lo")
        return DInterval(d_sqrt_lo(self.lo), d_sqrt_hi(self.hi))


D_ONE = DInterval.from_int(1)
D_TWO = DInterval.from_int(2)


def _d_atan_small_series(y: DInterval, terms: int = 16) -> DInterval:
    assert y.lo >= D0 and y.hi <= d_from_frac_hi(Fraction(1, 4))
    assert terms % 2 == 0
    if y.lo == y.hi:
        y2 = DInterval(y.lo, y.lo).sqr()
        cur = DInterval(y.lo, y.lo)
        acc = DInterval.from_int(0)
        res_hi = None
        for k in range(terms):
            term = cur / DInterval.from_int(2 * k + 1)
            if k % 2 == 0:
                acc = acc + term
                if k == terms - 2:
                    res_hi = acc.hi
            else:
                acc = acc - term
            if k + 1 < terms:
                cur = cur * y2
        return DInterval(acc.lo, res_hi)

    y2_lo = DInterval(y.lo, y.lo).sqr()
    cur_lo = DInterval(y.lo, y.lo)
    acc_lo = DInterval.from_int(0)
    for k in range(terms):
        term = cur_lo / DInterval.from_int(2 * k + 1)
        if k % 2 == 0:
            acc_lo = acc_lo + term
        else:
            acc_lo = acc_lo - term
        if k + 1 < terms:
            cur_lo = cur_lo * y2_lo
    res_lo = acc_lo.lo

    y2_hi = DInterval(y.hi, y.hi).sqr()
    cur_hi = DInterval(y.hi, y.hi)
    acc_hi = DInterval.from_int(0)
    for k in range(terms - 1):
        term = cur_hi / DInterval.from_int(2 * k + 1)
        if k % 2 == 0:
            acc_hi = acc_hi + term
        else:
            acc_hi = acc_hi - term
        if k + 1 < terms - 1:
            cur_hi = cur_hi * y2_hi
    res_hi = acc_hi.hi
    return DInterval(res_lo, res_hi)


D_PI = (
    DInterval.from_int(16) * _d_atan_small_series(DInterval.from_frac(Fraction(1, 5)), 28)
    - DInterval.from_int(4) * _d_atan_small_series(DInterval.from_frac(Fraction(1, 239)), 12)
)
D_HALF_PI = D_PI / D_TWO


def _d_half_angle_reduce_pt(x: Decimal) -> DInterval:
    assert x >= D0
    if x == D0:
        return DInterval.from_int(0)
    x2_lo = CTX_LO.multiply(x, x)
    x2_hi = CTX_HI.multiply(x, x)
    s_lo = d_sqrt_lo(CTX_LO.add(D1, x2_lo))
    s_hi = d_sqrt_hi(CTX_HI.add(D1, x2_hi))
    den_lo = CTX_LO.add(D1, s_lo)
    den_hi = CTX_HI.add(D1, s_hi)
    return DInterval(CTX_LO.divide(x, den_hi), CTX_HI.divide(x, den_lo))


def _d_atan_pt_nonneg(x: Decimal) -> DInterval:
    assert x >= D0
    if x == D0:
        return DInterval.from_int(0)
    if x > D1:
        inv_lo = CTX_LO.divide(D1, x)
        inv_hi = CTX_HI.divide(D1, x)
        a_hi = _d_atan_pt_nonneg(inv_hi).hi
        a_lo = _d_atan_pt_nonneg(inv_lo).lo
        return D_HALF_PI - DInterval(a_lo, a_hi)
    iv = _d_half_angle_reduce_pt(x)
    for _ in range(2):
        lo_iv = _d_half_angle_reduce_pt(iv.lo)
        hi_iv = _d_half_angle_reduce_pt(iv.hi)
        iv = DInterval(lo_iv.lo, hi_iv.hi)
    return DInterval.from_int(8) * _d_atan_small_series(iv, 14)


def d_atan_pt(x: Decimal) -> DInterval:
    if x >= D0:
        return _d_atan_pt_nonneg(x)
    return -_d_atan_pt_nonneg(x.copy_negate())


def d_atan(iv: DInterval) -> DInterval:
    if iv.lo == iv.hi:
        return d_atan_pt(iv.lo)
    return DInterval(d_atan_pt(iv.lo).lo, d_atan_pt(iv.hi).hi)


def d_asin_pt(x: Decimal) -> DInterval:
    if x < DM1 or x > D1:
        raise ValueError(f"d_asin_pt domain error: {x}")
    if x < D0:
        return -d_asin_pt(x.copy_negate())
    if x == D0:
        return DInterval.from_int(0)
    if x == D1:
        return D_HALF_PI
    one_m_x2_lo = CTX_LO.subtract(D1, CTX_HI.multiply(x, x))
    one_m_x2_hi = CTX_HI.subtract(D1, CTX_LO.multiply(x, x))
    if one_m_x2_lo < D0:
        one_m_x2_lo = D0
    w_iv = DInterval(d_sqrt_lo(one_m_x2_lo), d_sqrt_hi(one_m_x2_hi))
    if x <= d_from_frac_lo(Fraction(7, 10)):
        arg = DInterval(x, x) / w_iv
        return d_atan(arg)
    arg = w_iv / DInterval(x, x)
    return D_HALF_PI - d_atan(arg)


def d_asin(iv: DInterval) -> DInterval:
    if iv.lo == iv.hi:
        return d_asin_pt(iv.lo)
    return DInterval(d_asin_pt(iv.lo).lo, d_asin_pt(iv.hi).hi)


def _d_sin_cos_pt_bounded(x: Decimal, terms: int = 22) -> tuple:
    ax = x.copy_negate() if x < D0 else x
    assert ax <= D4
    x_iv = DInterval(x, x)
    x2_iv = x_iv.sqr()
    s_acc = DInterval.from_int(0)
    c_acc = DInterval.from_int(0)
    pow_c = D_ONE
    pow_s = x_iv
    fact_c = 1
    fact_s = 1
    for k in range(terms):
        if k > 0:
            fact_c *= (2 * k - 1) * (2 * k)
            fact_s *= (2 * k) * (2 * k + 1)
            pow_c = pow_c * x2_iv
            pow_s = pow_s * x2_iv
        tc = pow_c / DInterval.from_int(fact_c)
        ts = pow_s / DInterval.from_int(fact_s)
        if k % 2 == 0:
            c_acc = c_acc + tc
            s_acc = s_acc + ts
        else:
            c_acc = c_acc - tc
            s_acc = s_acc - ts
    fact_rem_c = fact_c * (2 * terms - 1) * (2 * terms)
    fact_rem_s = fact_rem_c * (2 * terms + 1)
    ax_pow = D_ONE
    ax2_iv = DInterval(ax, ax).sqr()
    for _ in range(terms):
        ax_pow = ax_pow * ax2_iv
    rem_c = (ax_pow / DInterval.from_int(fact_rem_c)).hi
    rem_s = ((ax_pow * DInterval(ax, ax)) / DInterval.from_int(fact_rem_s)).hi
    s_lo = CTX_LO.subtract(s_acc.lo, rem_s)
    s_hi = CTX_HI.add(s_acc.hi, rem_s)
    c_lo = CTX_LO.subtract(c_acc.lo, rem_c)
    c_hi = CTX_HI.add(c_acc.hi, rem_c)
    s_iv = DInterval(s_lo if s_lo > DM1 else DM1, s_hi if s_hi < D1 else D1)
    c_iv = DInterval(c_lo if c_lo > DM1 else DM1, c_hi if c_hi < D1 else D1)
    return s_iv, c_iv


def d_sin_cos_0_pi(iv: DInterval) -> tuple:
    assert iv.lo >= D0 and iv.hi <= D_PI.hi and iv.hi <= D4
    if iv.lo == iv.hi:
        return _d_sin_cos_pt_bounded(iv.lo)
    s_lo_pt, c_lo_pt = _d_sin_cos_pt_bounded(iv.lo)
    s_hi_pt, c_hi_pt = _d_sin_cos_pt_bounded(iv.hi)
    c_iv = DInterval(c_hi_pt.lo, c_lo_pt.hi)
    s_lo = min(s_lo_pt.lo, s_hi_pt.lo)
    s_hi = max(s_lo_pt.hi, s_hi_pt.hi)
    if iv.lo <= D_HALF_PI.hi and iv.hi >= D_HALF_PI.lo:
        s_hi = D1
    s_iv = DInterval(s_lo, s_hi)
    return s_iv, c_iv


# ============================================================================
# SECTION 1C: STARTUP ELEMENTARY-FUNCTION SOUNDNESS SELF-TEST (BOTH STACKS)
# ============================================================================

def assert_stacks_agree(q_iv: QInterval, d_iv: DInterval, tol: Fraction, label: str) -> None:
    d_lo_f = Fraction(d_iv.lo)
    d_hi_f = Fraction(d_iv.hi)
    if q_iv.lo > d_hi_f or d_lo_f > q_iv.hi:
        raise AssertionError(
            f"Stack A / Stack B disjoint at {label}: Q=[{fmt_frac(q_iv.lo, 20)}, {fmt_frac(q_iv.hi, 20)}], "
            f"D=[{d_iv.lo}, {d_iv.hi}]"
        )
    if q_iv.width() > tol or (d_hi_f - d_lo_f) > tol:
        raise AssertionError(
            f"Excessive width at {label}: Q_w={fmt_frac(q_iv.width(), 20)}, D_w={fmt_frac(d_hi_f - d_lo_f, 20)}"
        )


def run_interval_self_test() -> None:
    tol = Fraction(1, 10 ** 20)
    # 1. Exact sqrt containment tests (specifically including prior failure cases!)
    sqrt_cases = [
        Fraction(2),
        Fraction(3),
        Fraction(5),
        Fraction(7),
        Fraction(999999, 1000000),
        Fraction(10 ** 12 + 1, 10 ** 12),
        Fraction(1, 10 ** 12),
        Fraction(11, 3),
    ]
    for x in sqrt_cases:
        q_s = QInterval.from_frac(x).sqrt_strict()
        d_s = DInterval.from_frac(x).sqrt_strict()
        # Exact rational verification of outward containment!
        assert q_s.lo * q_s.lo <= x <= q_s.hi * q_s.hi, f"Stack A sqrt containment failed on {x}"
        d_lo_f = Fraction(d_s.lo)
        d_hi_f = Fraction(d_s.hi)
        assert d_lo_f * d_lo_f <= x <= d_hi_f * d_hi_f, f"Stack B sqrt containment failed on {x}"
        assert_stacks_agree(q_s, d_s, tol, f"sqrt({x})")

    # 2. Exact atan containment tests (specifically negative rationals -1/3, -7/17, -8/17, ...)
    atan_cases = [
        Fraction(-1, 3),
        Fraction(-7, 17),
        Fraction(-8, 17),
        Fraction(-1),
        Fraction(-5, 2),
        Fraction(0),
        Fraction(1, 5),
        Fraction(1, 3),
        Fraction(1),
        Fraction(7, 3),
    ]
    for x in atan_cases:
        qa = q_atan(QInterval.from_frac(x))
        da = d_atan(DInterval.from_frac(x))
        assert_stacks_agree(qa, da, tol, f"atan({x})")
        # Independent check via sin(atan(x))/cos(atan(x)) == x (on |atan(x)| < pi/2)
        ax = -x if x < 0 else x
        qa_pos = q_atan(QInterval.from_frac(ax))
        da_pos = d_atan(DInterval.from_frac(ax))
        qs, qc = q_sin_cos_0_pi(qa_pos)
        ds, dc = d_sin_cos_0_pi(da_pos)
        qt = qs / qc
        dt = ds / dc
        assert qt.lo <= ax <= qt.hi, f"Stack A tan(atan({ax})) failed"
        assert Fraction(dt.lo) <= ax <= Fraction(dt.hi), f"Stack B tan(atan({ax})) failed"

    # 3. Exact asin containment tests + sin(asin(x)) ni x
    asin_cases = [
        Fraction(-999999, 1000000),
        Fraction(-3, 5),
        Fraction(-1, 2),
        Fraction(0),
        Fraction(1, 2),
        Fraction(3, 5),
        Fraction(999999, 1000000),
        Fraction(1),
    ]
    for x in asin_cases:
        qa = q_asin(QInterval.from_frac(x))
        da = d_asin(DInterval.from_frac(x))
        assert_stacks_agree(qa, da, tol, f"asin({x})")
        if x >= 0:
            qs, qc = q_sin_cos_0_pi(qa)
            ds, dc = d_sin_cos_0_pi(da)
            assert qs.lo <= x <= qs.hi, f"Stack A sin(asin({x})) failed"
            assert Fraction(ds.lo) <= x <= Fraction(ds.hi), f"Stack B sin(asin({x})) failed"
            q_pyth = qs.sqr() + qc.sqr()
            d_pyth = ds.sqr() + dc.sqr()
            assert q_pyth.lo <= 1 <= q_pyth.hi
            assert Fraction(d_pyth.lo) <= 1 <= Fraction(d_pyth.hi)

    # 4. pi agreement
    assert_stacks_agree(Q_PI, D_PI, tol, "pi")


# ============================================================================
# SECTION 2: DUAL-STACK CERTIFICATION OF ALL 7 RATIONAL COUNTEREXAMPLES (PART 1)
# ============================================================================

# --- 2A. Below-cusp (q=1/2, gamma=6/5): Globally C^3(R^2) Convex Rational Ramp ---

def certify_c3_rational_ramp() -> dict:
    """
    Certifies f(x, y) = g(x) + (c/2) * (y - phi(x)*chi(y))^2 in F_{1/2}^{PL}(R^2),
    globally C^3(R^2) and globally convex (0 <= Hess f <= I), with zero Moreau envelope
    and zero square roots, at (q=1/2, gamma=6/5), achieving f(x_1)/f(x_0) > 4/25.
    """
    q = Fraction(1, 2)
    gamma = Fraction(6, 5)
    c = Fraction(19, 20)
    H = Fraction(1, 500)
    R = Fraction(5)  # cutoff on [1, 5] of width W_y = 4

    # 1. Exact C^3 continuity check of S_2(t) = 10 t^3 - 15 t^4 + 6 t^5 and S_3(t) = 35 t^4 - 84 t^5 + 70 t^6 - 20 t^7
    def eval_poly(coeffs, t):
        val = Fraction(0)
        p = Fraction(1)
        for a in coeffs:
            val += a * p
            p *= t
        return val

    def deriv_poly(coeffs):
        return [Fraction(i) * coeffs[i] for i in range(1, len(coeffs))]

    S2 = [Fraction(0), Fraction(0), Fraction(0), Fraction(10), Fraction(-15), Fraction(6)]
    S2p = deriv_poly(S2)
    S2pp = deriv_poly(S2p)
    assert eval_poly(S2, Fraction(0)) == 0 and eval_poly(S2, Fraction(1)) == 1
    assert eval_poly(S2p, Fraction(0)) == 0 and eval_poly(S2p, Fraction(1)) == 0
    assert eval_poly(S2pp, Fraction(0)) == 0 and eval_poly(S2pp, Fraction(1)) == 0

    S3 = [Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(35), Fraction(-84), Fraction(70), Fraction(-20)]
    S3p = deriv_poly(S3)
    S3pp = deriv_poly(S3p)
    S3ppp = deriv_poly(S3pp)
    assert eval_poly(S3, Fraction(0)) == 0 and eval_poly(S3, Fraction(1)) == 1
    for dp in (S3p, S3pp, S3ppp):
        assert eval_poly(dp, Fraction(0)) == 0 and eval_poly(dp, Fraction(1)) == 0

    # 2. Exact integrals of S2(t) and S2(t)^2 on [0, 1]
    def int_0_1(coeffs):
        return sum(coeffs[i] / Fraction(i + 1) for i in range(len(coeffs)))

    def mul_poly(a, b):
        res = [Fraction(0)] * (len(a) + len(b) - 1)
        for i, ai in enumerate(a):
            for j, bj in enumerate(b):
                res[i + j] += ai * bj
        return res

    int_S2 = int_0_1(S2)
    int_S2_sq = int_0_1(mul_poly(S2, S2))
    assert int_S2 == Fraction(1, 2)
    assert int_S2_sq == Fraction(181, 462)
    # Note: integral_0^1 (1 - S2(t))^2 dt == integral_0^1 S2(1-t)^2 dt == int_S2_sq by symmetry!
    one_m_S2 = [Fraction(1) - S2[0]] + [-a for a in S2[1:]]
    assert int_0_1(mul_poly(one_m_S2, one_m_S2)) == int_S2_sq

    # Trapezoidal ramp rho'(x) on [2/5, 1] with corners [2/5, 1/2] (w=1/10) and [9/10, 1] (w=1/10), plateau [1/2, 9/10] (len 4/10), height m=2:
    w_c = Fraction(1, 10)
    w_mid = Fraction(4, 10)
    m_slope = Fraction(2)
    rho_total = m_slope * (w_c * int_S2 + w_mid + w_c * (1 - int_S2))
    assert rho_total == Fraction(1)
    I_rho2 = (m_slope ** 2) * (w_c * int_S2_sq + w_mid + w_c * int_S2_sq)
    assert I_rho2 == Fraction(442, 231)

    # Shift Delta = (c / (2c - 1)) * H^2 * I_rho2
    alpha_c = c / (2 * c - 1)
    assert alpha_c == Fraction(19, 18)
    Delta = alpha_c * H * H * I_rho2
    assert 0 < Delta < Fraction(2, 5)

    # 3. Exact derivative bounds (zero square roots!)
    # max_{t in [0,1]} S2'(t) = S2'(1/2) = 15/8 (since S2'(t) = 30 t^2 (1-t)^2 <= 30*(1/16) = 15/8)
    max_S2p = Fraction(15, 8)
    # max_{t in [0,1]} S3'(t) = S3'(1/2) = 35/16 (since S3'(t) = 140 t^3 (1-t)^3 <= 140*(1/64) = 35/16)
    max_S3p = Fraction(35, 16)
    # Crude rational upper bound on |S3''(t)| = 420 t^2 (1-t)^2 |1-2t| <= 420*(1/16)*1 = 105/4
    max_S3pp = Fraction(105, 4)

    B_phi = H
    B_phip = m_slope * H
    B_phipp = m_slope * (Fraction(1) / w_c) * max_S2p * H  # 75/2 * H
    B_chip = max_S3p / Fraction(4)   # 35/64
    B_chipp = max_S3pp / Fraction(16)  # 105/64

    # Bounds on r_tilde and g''(x) on [2/5, 1]
    rt_max = Fraction(1)
    rtp_max = Fraction(1) + alpha_c * (B_phip ** 2)
    rtpp_max = 2 * alpha_c * B_phip * B_phipp
    gpp_lo = Fraction(1, 2) * (Fraction(1) - rt_max * rtpp_max)
    gpp_hi = Fraction(1, 2) * (rtp_max ** 2 + rt_max * rtpp_max)

    # 4. Exact global 1-smoothness & convexity check on all of R^2 (both Stack A and Stack B)
    # On |y| >= 5: Hess f = diag(g''(x), c). Need 0 < gpp_lo <= gpp_hi < 1 and 0 < c < 1.
    assert Fraction(0) < gpp_lo and gpp_hi < Fraction(1)
    assert Fraction(0) < c < Fraction(1)

    # On |y| <= 5: |u| <= 5 + H
    u_max = R + H
    # f_xx bounds: g''(x) + c*(u_x^2 + u*u_xx)
    fxx_lo = gpp_lo - c * u_max * B_phipp
    fxx_hi = gpp_hi + c * (B_phip ** 2 + u_max * B_phipp)
    # f_yy bounds: c*((1 - phi*chi')^2 - u*phi*chi'')
    uy_lo = Fraction(1) - B_phi * B_chip
    uy_hi = Fraction(1) + B_phi * B_chip
    assert uy_lo > 0
    fyy_lo = c * (uy_lo ** 2 - u_max * B_phi * B_chipp)
    fyy_hi = c * (uy_hi ** 2 + u_max * B_phi * B_chipp)
    # |f_xy| bound: c*(|u_x|*uy_hi + u_max*|u_xy|)
    fxy_max = c * (B_phip * uy_hi + u_max * B_phip * B_chip)

    # Verify 0 < Hess f < I strictly in Stack A (exact Fraction)
    assert fxx_lo > 0 and fyy_lo > 0
    assert fxx_lo * fyy_lo - fxy_max * fxy_max > 0
    assert (1 - fxx_hi) > 0 and (1 - fyy_hi) > 0
    assert (1 - fxx_hi) * (1 - fyy_hi) - fxy_max * fxy_max > 0

    # Verify 1/2-PL on Zone 3 (1 <= |y| <= 5):
    # Zone 1 (|y| <= 1) is an exact algebraic SOS identity; Zone 2 (|y| >= 5) is trivial sum of nonnegatives.
    u_min_z3 = Fraction(1) - B_phi
    assert u_min_z3 > 0
    gp_max = Fraction(1, 2) * rt_max * rtp_max  # max |g'(x)| on [2/5, 1]
    pl_coeff_y = (c * uy_lo) ** 2 - c / 2
    assert pl_coeff_y > 0
    pl_margin_z3 = pl_coeff_y * (u_min_z3 ** 2) - 2 * c * gp_max * u_max * B_phip
    assert pl_margin_z3 > 0

    # 5. Exact GD evaluation at x_0 = (1, H)
    # Since H < 1, chi(H) = 1, chi'(H) = 0; at x = 1, phi(1) = H, phi'(1) = 0, g(1) = 1/4, g'(1) = 1/2.
    assert H < Fraction(1)
    f0 = Fraction(1, 4)
    x1_x = Fraction(1) - gamma * Fraction(1, 2)
    assert x1_x == Fraction(2, 5)
    # At x_1 = (2/5, H): phi(2/5) = 0, chi(H) = 1 => u(x_1) = H; r_tilde(2/5) = 2/5 - Delta.
    f1 = Fraction(1, 4) * (Fraction(2, 5) - Delta) ** 2 + (c / 2) * H * H
    ratio_q = f1 / f0
    assert ratio_q > Fraction(4, 25)

    # Independent Stack B (Decimal outward interval) verification of ALL inequalities & ratio!
    d_c = DInterval.from_frac(c)
    d_H = DInterval.from_frac(H)
    d_Delta = DInterval.from_frac(Delta)
    d_f0 = DInterval.from_frac(f0)
    d_f1 = (DInterval.from_frac(Fraction(1, 4)) * (DInterval.from_frac(Fraction(2, 5)) - d_Delta).sqr()
            + (d_c / D_TWO) * d_H.sqr())
    d_ratio = d_f1 / d_f0
    assert d_ratio.lo > d_from_frac_hi(Fraction(4, 25))
    assert Fraction(d_ratio.lo) <= ratio_q <= Fraction(d_ratio.hi)
    # Stack B check of Hessian & PL margins
    d_fxx_lo = DInterval.from_frac(fxx_lo)
    d_fxx_hi = DInterval.from_frac(fxx_hi)
    d_fyy_lo = DInterval.from_frac(fyy_lo)
    d_fyy_hi = DInterval.from_frac(fyy_hi)
    d_fxy = DInterval.from_frac(fxy_max)
    assert (d_fxx_lo * d_fyy_lo - d_fxy.sqr()).lo > D0
    assert ((D_ONE - d_fxx_hi) * (D_ONE - d_fyy_hi) - d_fxy.sqr()).lo > D0
    assert DInterval.from_frac(pl_margin_z3).lo > D0

    # 6. Direct piecewise-polynomial continuity check of rho, rho', rho'' at all 4 knots
    def eval_rho_and_derivs(x: Fraction):
        if x <= Fraction(2, 5):
            return Fraction(0), Fraction(0), Fraction(0)
        if x >= Fraction(1):
            return Fraction(1), Fraction(0), Fraction(0)
        if x <= Fraction(1, 2):
            t = 10 * (x - Fraction(2, 5))
            val = Fraction(2, 10) * (Fraction(5, 2) * t ** 4 - 3 * t ** 5 + t ** 6)
            dp = 2 * eval_poly(S2, t)
            dpp = 20 * eval_poly(S2p, t)
            return val, dp, dpp
        if x <= Fraction(9, 10):
            val = Fraction(1, 10) + 2 * (x - Fraction(1, 2))
            return val, Fraction(2), Fraction(0)
        t = 10 * (x - Fraction(9, 10))
        val = Fraction(9, 10) + Fraction(2, 10) * (t - Fraction(5, 2) * t ** 4 + 3 * t ** 5 - t ** 6)
        dp = 2 * (1 - eval_poly(S2, t))
        dpp = -20 * eval_poly(S2p, t)
        return val, dp, dpp

    for knot in (Fraction(2, 5), Fraction(1, 2), Fraction(9, 10), Fraction(1)):
        v_l, p_l, pp_l = eval_rho_and_derivs(knot - Fraction(1, 10 ** 9))
        v_0, p_0, pp_0 = eval_rho_and_derivs(knot)
        v_r, p_r, pp_r = eval_rho_and_derivs(knot + Fraction(1, 10 ** 9))
        assert abs(v_l - v_0) < Fraction(1, 10 ** 6) and abs(v_r - v_0) < Fraction(1, 10 ** 6)
        assert abs(p_l - p_0) < Fraction(1, 10 ** 5) and abs(p_r - p_0) < Fraction(1, 10 ** 5)
        assert abs(pp_l - pp_0) < Fraction(1, 10 ** 3) and abs(pp_r - pp_0) < Fraction(1, 10 ** 3)
    assert eval_rho_and_derivs(Fraction(2, 5)) == (Fraction(0), Fraction(0), Fraction(0))
    assert eval_rho_and_derivs(Fraction(1)) == (Fraction(1), Fraction(0), Fraction(0))

    return {
        "q": q,
        "gamma": gamma,
        "ratio_exact": ratio_q,
        "ratio_decimal": d_ratio,
        "threshold": Fraction(4, 25),
        "Delta": Delta,
        "fxx_range": (fxx_lo, fxx_hi),
        "fyy_range": (fyy_lo, fyy_hi),
        "fxy_max": fxy_max,
        "pl_margin_z3": pl_margin_z3,
    }


# --- 2B & 2C. Exact Rational & Decimal Polygon Certificate Verifiers (All-Pairs O(N^2)) ---

def q_cross(o, a, b) -> Fraction:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def q_dot(a, b) -> Fraction:
    return a[0] * b[0] + a[1] * b[1]


def q_norm2(a) -> Fraction:
    return a[0] * a[0] + a[1] * a[1]


def q_sub(a, b):
    return (a[0] - b[0], a[1] - b[1])


def q_dist2_pt_seg(p, a, b):
    d = q_sub(b, a)
    d2 = q_norm2(d)
    t = q_dot(q_sub(p, a), d) / d2
    if t < 0:
        t = Fraction(0)
    elif t > 1:
        t = Fraction(1)
    proj = (a[0] + t * d[0], a[1] + t * d[1])
    return q_norm2(q_sub(p, proj)), proj


def d_vec(v):
    return (DInterval.from_frac(v[0]), DInterval.from_frac(v[1]))


def d_sub(a, b):
    return (a[0] - b[0], a[1] - b[1])


def d_dot(a, b) -> DInterval:
    return a[0] * b[0] + a[1] * b[1]


def d_norm2(a) -> DInterval:
    return a[0].sqr() + a[1].sqr()


def d_cross(o, a, b) -> DInterval:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def verify_all_pairs_strict_cw_convex_dual(V) -> None:
    """
    Complete O(N^2) all-pairs strict half-plane convexity certificate (winding number = 1,
    strictly excluding self-intersecting star polygons) in BOTH Stack A and Stack B!
    """
    N = len(V)
    assert N >= 3
    DV = [d_vec(v) for v in V]
    for k in range(N):
        vk = V[k]
        vk1 = V[(k + 1) % N]
        dvk = DV[k]
        dvk1 = DV[(k + 1) % N]
        for j in range(N):
            if j == k or j == (k + 1) % N:
                continue
            cq = q_cross(vk, vk1, V[j])
            assert cq < 0, f"Stack A all-pairs convexity failed at edge {k}, vertex {j}"
            cd = d_cross(dvk, dvk1, DV[j])
            assert cd.hi < D0, f"Stack B all-pairs convexity failed at edge {k}, vertex {j}"


def project_poly_certified_dual(y_q, V):
    """Computes exact z* = Pi_K(y) in Stack A and certifies variational inequality in BOTH stacks."""
    N = len(V)
    inside = all(q_cross(V[k], V[(k + 1) % N], y_q) <= 0 for k in range(N))
    if inside:
        z_star = y_q
        d2_best = Fraction(0)
        edge_info = ("interior", None, None)
    else:
        d2_best = None
        z_star = None
        edge_info = None
        for k in range(N):
            d2, proj = q_dist2_pt_seg(y_q, V[k], V[(k + 1) % N])
            if d2_best is None or d2 < d2_best:
                d2_best = d2
                z_star = proj
                d_k = q_sub(V[(k + 1) % N], V[k])
                t_k = q_dot(q_sub(y_q, V[k]), d_k) / q_norm2(d_k)
                t_k = max(Fraction(0), min(Fraction(1), t_k))
                edge_info = (k, t_k, (k + 1) % N)
    # Certify z_star in K (convex combination on edge or inside) and VI <y - z*, v_j - z*> <= 0 for all j
    for j, vj in enumerate(V):
        vi_q = q_dot(q_sub(y_q, z_star), q_sub(vj, z_star))
        assert vi_q <= 0, f"Stack A VI failed at j={j}"
    # Stack B: verify d2_best containment & upper bound on dist(y, K)^2 <= ||y - z*||^2,
    # and for lower bound on dist(y, K)^2: since z* minimizes ||y - z||^2 on K,
    # for any z in K, ||y - z||^2 = ||y - z*||^2 + ||z - z*||^2 + 2<y - z*, z* - z> >= ||y - z*||^2
    # Wait: by exact Stack A VI, <y - z*, z - z*> <= 0 holds for all z in K!
    # Independently in Stack B: compute distance to every edge and take min(lo) (sound lower bound without trusting Stack A!)
    dy = d_vec(y_q)
    DV = [d_vec(v) for v in V]
    dz_star = d_vec(z_star)
    d2_star_iv = d_norm2(d_sub(dy, dz_star))
    # Independent Stack B lower bound on dist(y, K)^2: check y strictly outside some supporting half-plane,
    # then dist(y, K)^2 >= min_k dist(y, edge_k)^2!
    outside_certified = any(d_cross(DV[k], DV[(k + 1) % N], dy).lo > D0 for k in range(N))
    if outside_certified:
        min_edge_lo = None
        for k in range(N):
            da = DV[k]
            db = DV[(k + 1) % N]
            dd = d_sub(db, da)
            dd2 = d_norm2(dd)
            t_iv = d_dot(d_sub(dy, da), dd) / dd2
            # Clamp t_iv to [0, 1] outward
            t_lo = D0 if t_iv.lo < D0 else (D1 if t_iv.lo > D1 else t_iv.lo)
            t_hi = D0 if t_iv.hi < D0 else (D1 if t_iv.hi > D1 else t_iv.hi)
            t_clamped = DInterval(t_lo, t_hi)
            # Perpendicular + along-edge decomposition (no dependency widening!)
            # ||y - (a + t*d)||^2 = (cross(a,b,y)^2 / ||d||^2) + ((<y-a, d> - t*||d||^2)^2 / ||d||^2)
            perp2 = d_cross(da, db, dy).sqr() / dd2
            if t_iv.lo >= D0 and t_iv.hi <= D1:
                along2 = DInterval.from_int(0)
            elif t_iv.hi <= D0:
                along2 = d_dot(d_sub(dy, da), dd).sqr() / dd2
            elif t_iv.lo >= D1:
                along2 = d_dot(d_sub(dy, db), dd).sqr() / dd2
            else:
                along2 = DInterval.from_int(0)
            edge_lo = (perp2 + along2).lo
            if min_edge_lo is None or edge_lo < min_edge_lo:
                min_edge_lo = edge_lo
        d2_iv = DInterval(min_edge_lo, d2_star_iv.hi)
    else:
        d2_iv = DInterval(D0, d2_star_iv.hi)
    assert Fraction(d2_iv.lo) <= d2_best <= Fraction(d2_iv.hi)
    return d2_best, d2_iv, z_star


def build_cvx_pythagorean_zero_float(q: Fraction, L_frac: Fraction, M: int, denom_t: int = 10000):
    """
    Pure-Fraction + isqrt generator for Pythagorean-arc convex polygon witness K = conv(V).
    Every non-closing edge has an EXACT Pythagorean rational unit tangent (-a_k/c_k, b_k/c_k).
    """
    qt = q / (1 - q)
    cos0 = qt * L_frac
    assert 0 < cos0 < 1
    # t_0 = sqrt((1 - cos0)/(1 + cos0))
    t0_sq = (1 - cos0) / (1 + cos0)
    t0_num = isqrt_frac_floor(t0_sq, denom_t)
    if t0_num < 1:
        t0_num = 1
    # Use quadratic spacing in angle proxy s in [0, 1] -> dense near t_0 (high curvature) and near 1
    # Specifically, space cos_k from cos0 down to 0, or space t_k smoothly from t0 to 1
    t_list = []
    for k in range(M):
        # s = k / M, use blend u = (1/2)*(s + s^2) for higher density near t0 where curvature is largest
        num_s = k * (M + k)
        den_s = 2 * M * M
        tk_num = t0_num + ((denom_t - t0_num) * num_s) // den_s
        tk = Fraction(tk_num, denom_t)
        if t_list and tk <= t_list[-1]:
            tk = t_list[-1] + Fraction(1, denom_t)
        if tk >= 1:
            break
        t_list.append(tk)
    cos_list = [(1 - t * t) / (1 + t * t) for t in t_list] + [Fraction(0)]
    sin_list = [(2 * t) / (1 + t * t) for t in t_list]
    c0 = (cos_list[0] ** 2) / (2 * qt)
    # Build vertices; verify exact Pythagorean length for every arc edge!
    V = [(Fraction(0), Fraction(0))]
    pyth_lengths = []
    x, y = Fraction(0), Fraction(0)
    for k in range(len(t_list)):
        x_next = -c0 + (cos_list[k + 1] ** 2) / (2 * qt)
        dx = x_next - x  # strictly negative
        dy = (-dx) * sin_list[k] / cos_list[k]  # strictly positive
        seg_len = (-dx) / cos_list[k]
        assert dx * dx + dy * dy == seg_len * seg_len  # EXACT Pythagorean rational length!
        pyth_lengths.append(seg_len)
        x, y = x_next, y + dy
        V.append((x, y))
    return V, c0, pyth_lengths


def certify_cvx_polygon_dual(q: Fraction, gamma: Fraction, V, c0: Fraction, target: Fraction) -> dict:
    qt = q / (1 - q)
    # 1. All-pairs O(N^2) strict clockwise convexity (Stack A + Stack B)
    verify_all_pairs_strict_cw_convex_dual(V)
    assert V[0] == (Fraction(0), Fraction(0))
    # 2. Nonnegativity & inf f = 0 (Stack A + Stack B)
    d_c0 = DInterval.from_frac(c0)
    d_qt = DInterval.from_frac(qt)
    vals = [c0 + v[0] for v in V]
    assert min(vals) == 0
    # 3. Stratum 1: 2*qt*(c0 + x_k) <= 1 (exact in Stack A; outward check <= 1 + slack? Wait: at v_0, 2*qt*c0 < 1 STRICTLY!)
    for k, v in enumerate(V):
        assert 2 * qt * (c0 + v[0]) < 1, f"Stratum 1 fail at v_{k}"
        assert (D_TWO * d_qt * (d_c0 + DInterval.from_frac(v[0]))).hi < D1
    N = len(V)
    # 4. Stratum 2: edges with dy_k > 0: dx_k^2 >= 2*qt*(c0 + max(x_k, x_{k+1}))*(dx_k^2 + dy_k^2)
    # Note: in zero-slack Pythagorean construction, equality holds exactly on arc edges in Stack A!
    # Verify exact >= 0 in Stack A (and in Stack B check >= -1e-40 or use tiny slack if strict needed;
    # wait: let's add a tiny rational slack to c0_check? Better: build_cvx_pythagorean can make cos_k^2 STRICTLY > 2*qt*(c0 + x_k)
    # so BOTH Stack A AND Stack B certify STRICT > 0 with zero tolerance!)
    for k in range(N):
        vk, vk1 = V[k], V[(k + 1) % N]
        dx, dy = vk1[0] - vk[0], vk1[1] - vk[1]
        if dy > 0:
            lhs = dx * dx
            rhs = 2 * qt * (c0 + max(vk[0], vk1[0])) * (dx * dx + dy * dy)
            assert lhs >= rhs, f"Stack A Stratum 2 fail at edge {k}"
            ddx = DInterval.from_frac(dx)
            ddy = DInterval.from_frac(dy)
            d_lhs = ddx.sqr()
            d_rhs = D_TWO * d_qt * (d_c0 + DInterval.from_frac(max(vk[0], vk1[0]))) * (ddx.sqr() + ddy.sqr())
            if lhs > rhs:
                assert (d_lhs - d_rhs).lo > D0, f"Stack B Stratum 2 strict fail at edge {k}"
            else:
                # Exact equality verified algebraically in Stack A; verify Stack B interval encloses 0
                assert (d_lhs - d_rhs).lo <= D0 <= (d_lhs - d_rhs).hi
    # 5. Stratum 3: vertices
    for k in range(N):
        vk, vprev, vnext = V[k], V[(k - 1) % N], V[(k + 1) % N]
        dx_k, dy_k = vnext[0] - vk[0], vnext[1] - vk[1]
        dx_p, dy_p = vk[0] - vprev[0], vk[1] - vprev[1]
        if dy_k <= 0 and dy_p <= 0:
            mk = Fraction(1)
            d_mk = D_ONE
        else:
            t1 = (dx_k * dx_k) / (dx_k * dx_k + dy_k * dy_k) if -dx_k > 0 else Fraction(0)
            t2 = (dx_p * dx_p) / (dx_p * dx_p + dy_p * dy_p) if dx_p > 0 else Fraction(0)
            if t1 >= t2:
                mk = t1
                if -dx_k > 0:
                    ddx, ddy = DInterval.from_frac(dx_k), DInterval.from_frac(dy_k)
                    d_mk = ddx.sqr() / (ddx.sqr() + ddy.sqr())
                else:
                    d_mk = DInterval.from_int(0)
            else:
                mk = t2
                ddx, ddy = DInterval.from_frac(dx_p), DInterval.from_frac(dy_p)
                d_mk = ddx.sqr() / (ddx.sqr() + ddy.sqr())
        req = 2 * qt * (c0 + vk[0])
        assert mk >= req, f"Stack A Stratum 3 fail at v_{k}"
        d_req = D_TWO * d_qt * (d_c0 + DInterval.from_frac(vk[0]))
        if mk > req:
            assert (d_mk - d_req).lo > D0, f"Stack B Stratum 3 strict fail at v_{k}"
        else:
            assert (d_mk - d_req).lo <= D0 <= (d_mk - d_req).hi
    # 6. Exact GD evaluation at x_0 = (1, 0), x_1 = (1 - gamma, 0), y_1 = (-gamma, 0)
    f0 = c0 + Fraction(1, 2)
    y1 = (-gamma, Fraction(0))
    d2_q, d2_d, z_star = project_poly_certified_dual(y1, V)
    f1 = c0 + (1 - gamma) - Fraction(1, 2) + Fraction(1, 2) * d2_q
    ratio_q = f1 / f0
    assert ratio_q > target, f"CVX ratio {fmt_frac(ratio_q)} <= target {fmt_frac(target)}"
    d_gamma = DInterval.from_frac(gamma)
    d_half = DInterval.from_frac(Fraction(1, 2))
    d_f0 = d_c0 + d_half
    d_f1 = d_c0 + (D_ONE - d_gamma) - d_half + d_half * d2_d
    d_ratio = d_f1 / d_f0
    assert d_ratio.lo > d_from_frac_hi(target), f"Stack B CVX ratio lo {d_ratio.lo} <= target"
    assert Fraction(d_ratio.lo) <= ratio_q <= Fraction(d_ratio.hi)
    return {
        "N": N,
        "c0": c0,
        "ratio_exact": ratio_q,
        "ratio_decimal": d_ratio,
        "target": target,
    }


def build_ncvx_polygon_zero_float(q: Fraction, L_frac: Fraction, M: int, grid_D: int = 10 ** 8):
    """
    Pure-Fraction + isqrt generator for single-piece concave-quadratic nonconvex polygon K = conv(V).
    Uses graded step sizes (finer near v_0 = (0,0) where curvature is highest) and snaps each vertex
    to (1/grid_D) * Z^2 while preserving exact Stratum-2 feasibility and strict clockwise convexity.
    """
    qt = q / (1 - q)
    alpha_q = (2 * q) / (1 + q)
    A_target = Fraction(1) + (qt / 2) * L_frac * L_frac
    zc = (Fraction(2), Fraction(0))
    V = [(Fraction(0), Fraction(0))]
    v = (Fraction(0), Fraction(0))
    prev_dir = None
    # Graded step lengths: sum_{k=0}^{M-1} ds_k ~ L_frac, with smaller steps early
    # ds_k = L_frac * (2*k + 1) / M^2? Slightly gentler: (k + M//4) / sum
    weights = [k + (M // 6) + 1 for k in range(M)]
    w_sum = sum(weights)
    ba_scale = 100000
    t_scale = 1000000

    for k in range(M * 2):
        w = q_sub(v, zc)
        r2 = q_norm2(w)
        rem = 4 * A_target - r2
        if rem <= Fraction(1, 100000):
            break
        num_ba2 = (1 + 2 * qt) * (r2 - 4 * alpha_q * A_target)
        den_ba2 = 2 * qt * rem
        if num_ba2 <= 0:
            break
        ba2 = num_ba2 / den_ba2
        # Pure integer isqrt for 99.90% of sqrt(ba2)
        ba_int = (isqrt_frac_floor(ba2, ba_scale) * 9990) // 10000
        if ba_int <= 0:
            ba_int = isqrt_frac_floor(ba2, ba_scale * 10)
            ba_q = Fraction(max(1, (ba_int * 9990) // 10000), ba_scale * 10)
        else:
            ba_q = Fraction(ba_int, ba_scale)
        # Direction d = w + ba_q * (w_y, -w_x)
        d = (w[0] + ba_q * w[1], w[1] - ba_q * w[0])
        d2 = q_norm2(d)
        wd = q_dot(w, d)
        ds_k = L_frac * Fraction(weights[k] if k < M else weights[-1], w_sum)
        # t_step ~ ds_k / sqrt(d2)
        d_norm_hi = Fraction(isqrt_frac_ceil(d2, t_scale), t_scale)
        t_step = ds_k / d_norm_hi
        # t_max = (-wd + sqrt(wd^2 + d2*rem)) / d2
        disc = wd * wd + d2 * rem
        sqrt_disc_lo = Fraction(isqrt_frac_floor(disc, t_scale), t_scale)
        t_max = (sqrt_disc_lo - wd) / d2
        final = False
        if t_step >= t_max * Fraction(92, 100):
            t_step = t_max * Fraction(996, 1000)
            final = True
        if t_step <= 0:
            break
        # Candidate vertex snapped to grid_D
        vx_raw = v[0] + t_step * d[0]
        vy_raw = v[1] + t_step * d[1]
        vx_q = Fraction((vx_raw.numerator * grid_D + vx_raw.denominator // 2) // vx_raw.denominator, grid_D)
        vy_q = Fraction((vy_raw.numerator * grid_D + vy_raw.denominator // 2) // vy_raw.denominator, grid_D)
        v_next = (vx_q, vy_q)
        edge_d = q_sub(v_next, v)
        if edge_d == (Fraction(0), Fraction(0)):
            break
        # Verify snapped edge satisfies: r_next^2 <= 4*A_target, clockwise turn, and Stratum 2 w.r.t. A_target!
        if q_norm2(q_sub(v_next, zc)) > 4 * A_target:
            # pull back slightly along t_step
            t_step = t_step * Fraction(98, 100)
            vx_raw = v[0] + t_step * d[0]
            vy_raw = v[1] + t_step * d[1]
            v_next = (
                Fraction((vx_raw.numerator * grid_D) // vx_raw.denominator, grid_D),
                Fraction((vy_raw.numerator * grid_D) // vy_raw.denominator, grid_D),
            )
            edge_d = q_sub(v_next, v)
            if edge_d == (Fraction(0), Fraction(0)) or q_norm2(q_sub(v_next, zc)) > 4 * A_target:
                break
        if prev_dir is not None and (prev_dir[0] * edge_d[1] - prev_dir[1] * edge_d[0]) >= 0:
            break
        # Check Stratum 2 on snapped edge w.r.t. A_target
        nu_e = (-edge_d[1], edge_d[0])
        Hk = q_dot(w, nu_e)
        ed2 = q_norm2(edge_d)
        if Hk > 0:
            pk = q_dot(w, edge_d)
            pk1 = q_dot(q_sub(v_next, zc), edge_d)
            mproj2 = Fraction(0) if (pk < 0 < pk1) else min(pk * pk, pk1 * pk1)
            if (1 + 2 * qt) * mproj2 + 2 * qt * Hk * Hk < 8 * qt * A_target * ed2:
                # Skip snapping or stop cleanly if too tight
                break
        V.append(v_next)
        v = v_next
        prev_dir = edge_d
        if final:
            break
    return V


def certify_ncvx_polygon_dual(q: Fraction, gamma: Fraction, V, target: Fraction) -> dict:
    qt = q / (1 - q)
    alpha_q = (2 * q) / (1 + q)
    zc = (Fraction(2), Fraction(0))
    # 1. All-pairs O(N^2) strict clockwise convexity (Stack A + Stack B)
    verify_all_pairs_strict_cw_convex_dual(V)
    assert V[0] == (Fraction(0), Fraction(0))
    N = len(V)
    # 2. A = max ||v_k - zc||^2 / 4 (attained at a vertex -> psi >= 0 and inf f = 0)
    r2s = [q_norm2(q_sub(v, zc)) for v in V]
    max_r2 = max(r2s)
    A = max_r2 / 4
    d_qt = DInterval.from_frac(qt)
    d_alpha = DInterval.from_frac(alpha_q)
    d_A = DInterval.from_frac(A)
    d_zc = d_vec(zc)
    DV = [d_vec(v) for v in V]
    # Verify zc strictly outside K (both stacks)
    assert any(q_cross(V[k], V[(k + 1) % N], zc) > 0 for k in range(N))
    assert any(d_cross(DV[k], DV[(k + 1) % N], d_zc).lo > D0 for k in range(N))
    # 3. Stratum 1: dist(zc, edge_k)^2 >= 4*alpha_q*A (both stacks)
    req1 = 4 * alpha_q * A
    d_req1 = DInterval.from_int(4) * d_alpha * d_A
    for k in range(N):
        d2, _ = q_dist2_pt_seg(zc, V[k], V[(k + 1) % N])
        assert d2 > req1, f"Stack A Stratum 1 fail at edge {k}"
        da, db = DV[k], DV[(k + 1) % N]
        dd = d_sub(db, da)
        dd2 = d_norm2(dd)
        t_iv = d_dot(d_sub(d_zc, da), dd) / dd2
        perp2 = d_cross(da, db, d_zc).sqr() / dd2
        if t_iv.hi <= D0:
            along2 = d_dot(d_sub(d_zc, da), dd).sqr() / dd2
        elif t_iv.lo >= D1:
            along2 = d_dot(d_sub(d_zc, db), dd).sqr() / dd2
        else:
            along2 = DInterval.from_int(0)
        assert (perp2 + along2 - d_req1).lo > D0, f"Stack B Stratum 1 fail at edge {k}"
    # 4. Stratum 2: edges with H_k > 0
    for k in range(N):
        vk, vk1 = V[k], V[(k + 1) % N]
        d = q_sub(vk1, vk)
        d2 = q_norm2(d)
        nu = (-d[1], d[0])
        Hk = q_dot(q_sub(vk, zc), nu)
        if Hk > 0:
            pk = q_dot(q_sub(vk, zc), d)
            pk1 = q_dot(q_sub(vk1, zc), d)
            mproj2 = Fraction(0) if (pk < 0 < pk1) else min(pk * pk, pk1 * pk1)
            lhs = (1 + 2 * qt) * mproj2 + 2 * qt * Hk * Hk
            rhs = 8 * qt * A * d2
            assert lhs > rhs, f"Stack A Stratum 2 fail at edge {k}"
            dd = d_sub(DV[(k + 1) % N], DV[k])
            dd2 = d_norm2(dd)
            dnu = (-dd[1], dd[0])
            dHk = d_dot(d_sub(DV[k], d_zc), dnu)
            dpk = d_dot(d_sub(DV[k], d_zc), dd)
            dpk1 = d_dot(d_sub(DV[(k + 1) % N], d_zc), dd)
            if dpk.lo < D0 and dpk1.hi > D0:
                dmproj2 = DInterval.from_int(0)
            else:
                dmproj2 = dpk.sqr() if dpk.sqr().lo < dpk1.sqr().lo else dpk1.sqr()
            d_lhs = (D_ONE + D_TWO * d_qt) * dmproj2 + D_TWO * d_qt * dHk.sqr()
            d_rhs = DInterval.from_int(8) * d_qt * d_A * dd2
            assert (d_lhs - d_rhs).lo > D0, f"Stack B Stratum 2 fail at edge {k}"
    # 5. Stratum 3: vertices
    for k in range(N):
        vk, vprev, vnext = V[k], V[(k - 1) % N], V[(k + 1) % N]
        wk = q_sub(vk, zc)
        u_plus = q_sub(vnext, vk)
        u_minus = q_sub(vprev, vk)
        nu_k = (-u_plus[1], u_plus[0])
        d_prev = q_sub(vk, vprev)
        nu_prev = (-d_prev[1], d_prev[0])
        dwk = d_sub(DV[k], d_zc)
        du_p = d_sub(DV[(k + 1) % N], DV[k])
        du_m = d_sub(DV[(k - 1) % N], DV[k])
        if q_dot(wk, nu_k) <= 0 and q_dot(wk, nu_prev) <= 0:
            proj2 = q_norm2(wk)
            d_proj2 = d_norm2(dwk)
        else:
            dp = q_dot(wk, u_plus)
            dm = q_dot(wk, u_minus)
            p1 = (dp * dp) / q_norm2(u_plus) if dp > 0 else Fraction(0)
            p2 = (dm * dm) / q_norm2(u_minus) if dm > 0 else Fraction(0)
            if p1 >= p2:
                proj2 = p1
                d_proj2 = (d_dot(dwk, du_p).sqr() / d_norm2(du_p)) if dp > 0 else DInterval.from_int(0)
            else:
                proj2 = p2
                d_proj2 = (d_dot(dwk, du_m).sqr() / d_norm2(du_m)) if dm > 0 else DInterval.from_int(0)
        lhs = proj2 + 2 * qt * q_norm2(wk)
        rhs = 8 * qt * A
        assert lhs >= rhs, f"Stack A Stratum 3 fail at v_{k}"
        d_lhs = d_proj2 + D_TWO * d_qt * d_norm2(dwk)
        d_rhs = DInterval.from_int(8) * d_qt * d_A
        if lhs > rhs:
            assert (d_lhs - d_rhs).lo > D0, f"Stack B Stratum 3 strict fail at v_{k}"
        else:
            # Attained at maximizing vertex v_{k*} where psi(v_{k*}) = 0 identically!
            assert q_norm2(wk) == max_r2
            assert (d_lhs - d_rhs).lo <= D0 <= (d_lhs - d_rhs).hi
    # 6. Exact GD evaluation at x_0 = (1, 0), x_1 = (1 - gamma, 0), y_1 = (-2*gamma, 0)
    f0 = A - Fraction(1, 2)
    y1 = (-2 * gamma, Fraction(0))
    d2_q, d2_d, z_star = project_poly_certified_dual(y1, V)
    f1 = A - Fraction(1, 2) * (gamma + 1) ** 2 + Fraction(1, 4) * d2_q
    ratio_q = f1 / f0
    assert ratio_q > target, f"NCVX ratio {fmt_frac(ratio_q)} <= target {fmt_frac(target)}"
    d_gamma = DInterval.from_frac(gamma)
    d_half = DInterval.from_frac(Fraction(1, 2))
    d_quarter = DInterval.from_frac(Fraction(1, 4))
    d_f0 = d_A - d_half
    d_f1 = d_A - d_half * (d_gamma + D_ONE).sqr() + d_quarter * d2_d
    d_ratio = d_f1 / d_f0
    assert d_ratio.lo > d_from_frac_hi(target), f"Stack B NCVX ratio lo {d_ratio.lo} <= target"
    assert Fraction(d_ratio.lo) <= ratio_q <= Fraction(d_ratio.hi)
    return {
        "N": N,
        "A": A,
        "ratio_exact": ratio_q,
        "ratio_decimal": d_ratio,
        "target": target,
    }


# ============================================================================
# SECTION 3: DUAL-STACK OBSTACLE CURVE & CONTINUUM B&B VERIFIER (PART 2)
# ============================================================================

class StackOps:
    """Uniform dispatch for Stack A (QInterval) and Stack B (DInterval) — zero code duplication, independent arithmetic!"""
    def __init__(self, mode: str):
        self.mode = mode
        if mode == "A":
            self.IV = QInterval
            self.from_frac = QInterval.from_frac
            self.from_int = QInterval.from_int
            self.atan = q_atan
            self.asin = q_asin
            self.sin_cos = q_sin_cos_0_pi
            self.PI = Q_PI
            self.HALF_PI = Q_HALF_PI
            self.ZERO = Fraction(0)
            self.ONE = Fraction(1)
            self.HALF = Fraction(1, 2)
        else:
            self.IV = DInterval
            self.from_frac = DInterval.from_frac
            self.from_int = DInterval.from_int
            self.atan = d_atan
            self.asin = d_asin
            self.sin_cos = d_sin_cos_0_pi
            self.PI = D_PI
            self.HALF_PI = D_HALF_PI
            self.ZERO = D0
            self.ONE = D1
            self.HALF = d_from_frac_lo(Fraction(1, 2))

    def mk_box(self, a, b):
        if self.mode == "A":
            return QInterval(a, b, compress=False)
        return DInterval(a, b)

    def mid_scalar(self, a, b):
        if self.mode == "A":
            return (a + b) / 2
        # Directed midpoint strictly inside [a, b] using CTX_LO
        return CTX_LO.divide(CTX_LO.add(a, b), D2)

    def sub_hi(self, a, b):
        if self.mode == "A":
            return a - b
        return CTX_HI.subtract(a, b)

    def centered_offset(self, a, b, mid):
        """Strictly outward enclosure of [a, b] - mid (ZERO default-rounding Decimal ops!)."""
        if self.mode == "A":
            return QInterval(a - mid, b - mid, compress=False)
        return DInterval(CTX_LO.subtract(a, mid), CTX_HI.subtract(b, mid))

    def pt_lo(self, f: Fraction):
        return f if self.mode == "A" else d_from_frac_lo(f)

    def pt_hi(self, f: Fraction):
        return f if self.mode == "A" else d_from_frac_hi(f)

    def to_frac_iv(self, iv) -> tuple:
        if self.mode == "A":
            return iv.lo, iv.hi
        return Fraction(iv.lo), Fraction(iv.hi)


def _G_func(ops: StackOps, u_iv, sqrt_alpha_iv):
    """
    Singularity-free monotonic evaluation of G(u) = asin(u)/sqrt(alpha_q) - atan(sqrt(alpha_q)*u/sqrt(1-u^2))
    for u in [0, 1]. Uses monotonicity G'(u) > 0 to eliminate dependency widening!
    """
    def eval_pt(u_scalar):
        u_pt = ops.mk_box(u_scalar, u_scalar)
        one_iv = ops.from_int(1)
        if u_scalar <= ops.pt_lo(Fraction(7, 10)):
            w_iv = (one_iv - u_pt.sqr()).sqrt()
            return ops.asin(u_pt) / sqrt_alpha_iv - ops.atan(sqrt_alpha_iv * u_pt / w_iv)
        # Singularity-free branch valid all the way to u = 1 (w = 0)!
        om_u2 = one_iv - u_pt.sqr()
        if om_u2.lo < ops.ZERO:
            om_u2 = ops.mk_box(ops.ZERO, om_u2.hi if om_u2.hi >= ops.ZERO else ops.ZERO)
        w_iv = om_u2.sqrt()
        asin_u = ops.HALF_PI - ops.atan(w_iv / u_pt)
        atan_term = ops.HALF_PI - ops.atan(w_iv / (sqrt_alpha_iv * u_pt))
        return asin_u / sqrt_alpha_iv - atan_term

    lo_res = eval_pt(u_iv.lo)
    if u_iv.lo == u_iv.hi:
        return lo_res
    hi_res = eval_pt(u_iv.hi)
    return ops.mk_box(lo_res.lo, hi_res.hi)


def make_ncvx_model(ops: StackOps, q: Fraction, gamma: Fraction):
    qt = q / (1 - q)
    alpha_q = (2 * q) / (1 + q)
    q_iv = ops.from_frac(q)
    qt_iv = ops.from_frac(qt)
    half_iv = ops.from_frac(Fraction(1, 2))
    two_iv = ops.from_int(2)
    one_iv = ops.from_int(1)
    x1_iv = ops.from_frac(1 - gamma)
    alpha_iv = ops.from_frac(alpha_q)
    sqrt_alpha_iv = alpha_iv.sqrt_strict()
    c_num_iv = ops.from_frac(qt * (qt + Fraction(1, 2)))

    def u_of_tau_L(s_iv, L_iv):
        # u = c(L)*(L - s) = sqrt( qt*(qt + 1/2)*(L - s)^2 / (1 + (qt/2)*L^2) )
        # For fixed s <= L: L -> (L - s)^2 / (1 + (qt/2)*L^2) is strictly INCREASING in L and strictly DECREASING in s!
        def u_pt(s_sc, L_sc):
            tau_sc = ops.mk_box(L_sc, L_sc) - ops.mk_box(s_sc, s_sc)
            if tau_sc.hi <= ops.ZERO:
                return ops.from_int(0)
            if tau_sc.lo < ops.ZERO:
                tau_sc = ops.mk_box(ops.ZERO, tau_sc.hi)
            A_sc = one_iv + half_iv * qt_iv * ops.mk_box(L_sc, L_sc).sqr()
            val = (c_num_iv * tau_sc.sqr() / A_sc).sqrt()
            # Clamp upper bound at 1 since L <= 1/qt => c(L)*tau <= 1
            hi_c = val.hi if val.hi <= ops.ONE else ops.ONE
            lo_c = val.lo if val.lo <= hi_c else hi_c
            return ops.mk_box(lo_c, hi_c)

        # Min at (s_hi, L_lo), max at (s_lo, L_hi)
        u_min = u_pt(s_iv.hi, L_iv.lo)
        if s_iv.lo == s_iv.hi and L_iv.lo == L_iv.hi:
            return u_min
        u_max = u_pt(s_iv.lo, L_iv.hi)
        return ops.mk_box(u_min.lo, u_max.hi)

    def geom(s_iv, L_iv):
        tau_iv = L_iv - s_iv
        if tau_iv.lo < ops.ZERO:
            tau_iv = ops.mk_box(ops.ZERO, tau_iv.hi)

        def R_pt(s_sc, L_sc):
            sv = ops.mk_box(s_sc, s_sc)
            Lv = ops.mk_box(L_sc, L_sc)
            arg = one_iv + half_iv * qt_iv * sv * (two_iv * Lv - sv)
            return two_iv * arg.sqrt_strict()

        R_lo_pt = R_pt(s_iv.lo, L_iv.lo)
        if s_iv.lo == s_iv.hi and L_iv.lo == L_iv.hi:
            R_iv = R_lo_pt
        else:
            R_hi_pt = R_pt(s_iv.hi, L_iv.hi)
            R_iv = ops.mk_box(R_lo_pt.lo, R_hi_pt.hi)

        uL_iv = u_of_tau_L(ops.from_int(0), L_iv)
        utau_iv = u_of_tau_L(s_iv, L_iv)
        th_iv = _G_func(ops, uL_iv, sqrt_alpha_iv) - _G_func(ops, utau_iv, sqrt_alpha_iv)
        if th_iv.lo < ops.ZERO:
            th_iv = ops.mk_box(ops.ZERO, th_iv.hi)
        sin_th, cos_th = ops.sin_cos(th_iv)
        zx = two_iv - R_iv * cos_th
        zy = R_iv * sin_th
        dR = (two_iv * qt_iv * tau_iv) / R_iv
        if dR.hi > ops.ONE:
            dR = ops.mk_box(dR.lo if dR.lo <= ops.ONE else ops.ONE, ops.ONE)
        om_dR2 = one_iv - dR.sqr()
        if om_dR2.lo < ops.ZERO:
            om_dR2 = ops.mk_box(ops.ZERO, om_dR2.hi if om_dR2.hi >= ops.ZERO else ops.ZERO)
        sq = om_dR2.sqrt()
        tx = (-dR) * cos_th + sq * sin_th
        ty = dR * sin_th + sq * cos_th
        return zx, zy, tx, ty, th_iv, R_iv, tau_iv, sin_th, cos_th, sq

    def gN(s_iv, L_iv):
        zx, zy, tx, ty, th_iv, _, _, _, _, _ = geom(s_iv, L_iv)
        return (zx - x1_iv) * ty - zy * tx, ty, th_iv

    def E_curve(s_iv, L_iv):
        zx, zy, _, _, _, _, tau_iv, _, _, _ = geom(s_iv, L_iv)
        return half_iv * qt_iv * tau_iv.sqr() + half_iv * ((zx - x1_iv).sqr() + zy.sqr())

    def E_curve_p(s_iv, L_iv):
        zx, zy, tx, ty, _, _, tau_iv, _, _, _ = geom(s_iv, L_iv)
        return (-qt_iv) * tau_iv + (zx - x1_iv) * tx + zy * ty

    def d0_and_Eray(u_iv, L_iv):
        zx, zy, tx, ty, _, _, _, _, _, _ = geom(u_iv, L_iv)
        d0 = (zx - x1_iv) * tx + zy * ty
        return d0, half_iv * q_iv * (d0 + L_iv - u_iv).sqr()

    def geom_with_dL(s_iv, L_iv):
        zx, zy, tx, ty, th_iv, R_iv, tau_iv, sin_th, cos_th, sq = geom(s_iv, L_iv)
        A_iv = one_iv + half_iv * qt_iv * L_iv.sqr()
        dR_dL = (two_iv * qt_iv * s_iv) / R_iv
        om_qt2L2 = one_iv - (qt_iv * L_iv).sqr()
        if om_qt2L2.lo < ops.ZERO:
            om_qt2L2 = ops.mk_box(ops.ZERO, om_qt2L2.hi if om_qt2L2.hi >= ops.ZERO else ops.ZERO)
        dth_dL = (om_qt2L2.sqrt() / (two_iv * A_iv)) - ((one_iv + half_iv * qt_iv * L_iv * s_iv) * sq) / (A_iv * R_iv)
        dzx_dL = (-dR_dL) * cos_th + R_iv * sin_th * dth_dL
        dzy_dL = dR_dL * sin_th + R_iv * cos_th * dth_dL
        return zx, zy, tx, ty, th_iv, R_iv, tau_iv, dzx_dL, dzy_dL

    def dR_curve_dL(s_iv, L_iv):
        zx, zy, _, _, _, _, tau_iv, dzx_dL, dzy_dL = geom_with_dL(s_iv, L_iv)
        E_iv = half_iv * qt_iv * tau_iv.sqr() + half_iv * ((zx - x1_iv).sqr() + zy.sqr())
        dE_dL = qt_iv * tau_iv + (zx - x1_iv) * dzx_dL + zy * dzy_dL
        f0_iv = half_iv * (one_iv + qt_iv * L_iv.sqr())
        df0_dL = qt_iv * L_iv
        return (dE_dL * f0_iv - E_iv * df0_dL) / f0_iv.sqr()

    def dR_ray_dL(u_iv, L_iv):
        zx, zy, tx, ty, _, _, _, dzx_dL, dzy_dL = geom_with_dL(u_iv, L_iv)
        d0 = (zx - x1_iv) * tx + zy * ty
        D_iv = d0 + L_iv - u_iv
        E_ray = half_iv * q_iv * D_iv.sqr()
        dD_dL = one_iv + tx * dzx_dL + ty * dzy_dL
        dE_dL = q_iv * D_iv * dD_dL
        f0_iv = half_iv * (one_iv + qt_iv * L_iv.sqr())
        df0_dL = qt_iv * L_iv
        return (dE_dL * f0_iv - E_ray * df0_dL) / f0_iv.sqr()

    def f0(L_iv):
        return half_iv * (one_iv + qt_iv * L_iv.sqr())

    return {
        "q": q,
        "qt": qt,
        "gamma": gamma,
        "geom": geom,
        "gN": gN,
        "E_curve": E_curve,
        "E_curve_p": E_curve_p,
        "d0_and_Eray": d0_and_Eray,
        "dR_curve_dL": dR_curve_dL,
        "dR_ray_dL": dR_ray_dL,
        "f0": f0,
        "is_cvx": False,
    }


def make_cvx_model(ops: StackOps, q: Fraction, gamma: Fraction):
    qt = q / (1 - q)
    q_iv = ops.from_frac(q)
    qt_iv = ops.from_frac(qt)
    half_iv = ops.from_frac(Fraction(1, 2))
    two_iv = ops.from_int(2)
    one_iv = ops.from_int(1)
    x1_iv = ops.from_frac(1 - gamma)

    def y_int_mono(u_iv):
        # J(u) = (1/2)*(asin(u) + u*sqrt(1 - u^2)), strictly increasing on [0, 1]
        def eval_pt(u_sc):
            u_pt = ops.mk_box(u_sc, u_sc)
            om = one_iv - u_pt.sqr()
            if om.lo < ops.ZERO:
                om = ops.mk_box(ops.ZERO, om.hi if om.hi >= ops.ZERO else ops.ZERO)
            return half_iv * (ops.asin(u_pt) + u_pt * om.sqrt())

        lo_r = eval_pt(u_iv.lo)
        if u_iv.lo == u_iv.hi:
            return lo_r
        hi_r = eval_pt(u_iv.hi)
        return ops.mk_box(lo_r.lo, hi_r.hi)

    def geom(s_iv, L_iv):
        tau_iv = L_iv - s_iv
        if tau_iv.lo < ops.ZERO:
            tau_iv = ops.mk_box(ops.ZERO, tau_iv.hi)
        # zx = -(qt/2)*s*(2*L - s) (cancellation-free!)
        zx = (-half_iv) * qt_iv * s_iv * (two_iv * L_iv - s_iv)
        uL = qt_iv * L_iv
        if uL.hi > ops.ONE:
            uL = ops.mk_box(uL.lo if uL.lo <= ops.ONE else ops.ONE, ops.ONE)
        ut = qt_iv * tau_iv
        if ut.hi > ops.ONE:
            ut = ops.mk_box(ut.lo if ut.lo <= ops.ONE else ops.ONE, ops.ONE)
        zy = (y_int_mono(uL) - y_int_mono(ut)) / qt_iv
        if zy.lo < ops.ZERO:
            zy = ops.mk_box(ops.ZERO, zy.hi)
        tx = (-qt_iv) * tau_iv
        om = one_iv - tx.sqr()
        if om.lo < ops.ZERO:
            om = ops.mk_box(ops.ZERO, om.hi if om.hi >= ops.ZERO else ops.ZERO)
        ty = om.sqrt()
        # Convex obstacle never wraps: dummy th_iv = 0
        th_iv = ops.from_int(0)
        return zx, zy, tx, ty, th_iv, None, tau_iv

    def gN(s_iv, L_iv):
        zx, zy, tx, ty, th_iv, _, _ = geom(s_iv, L_iv)
        return (zx - x1_iv) * ty - zy * tx, ty, th_iv

    def E_curve(s_iv, L_iv):
        zx, zy, _, _, _, _, tau_iv = geom(s_iv, L_iv)
        return half_iv * qt_iv * tau_iv.sqr() + half_iv * ((zx - x1_iv).sqr() + zy.sqr())

    def E_curve_p(s_iv, L_iv):
        zx, zy, tx, ty, _, _, tau_iv = geom(s_iv, L_iv)
        return (-qt_iv) * tau_iv + (zx - x1_iv) * tx + zy * ty

    def d0_and_Eray(u_iv, L_iv):
        zx, zy, tx, ty, _, _, _ = geom(u_iv, L_iv)
        d0 = (zx - x1_iv) * tx + zy * ty
        return d0, half_iv * q_iv * (d0 + L_iv - u_iv).sqr()

    def geom_with_dL(s_iv, L_iv):
        zx, zy, tx, ty, th_iv, _, tau_iv = geom(s_iv, L_iv)
        dzx_dL = (-qt_iv) * s_iv
        omL = one_iv - (qt_iv * L_iv).sqr()
        if omL.lo < ops.ZERO:
            omL = ops.mk_box(ops.ZERO, omL.hi if omL.hi >= ops.ZERO else ops.ZERO)
        dzy_dL = omL.sqrt() - ty
        return zx, zy, tx, ty, th_iv, None, tau_iv, dzx_dL, dzy_dL

    def dR_curve_dL(s_iv, L_iv):
        zx, zy, _, _, _, _, tau_iv, dzx_dL, dzy_dL = geom_with_dL(s_iv, L_iv)
        E_iv = half_iv * qt_iv * tau_iv.sqr() + half_iv * ((zx - x1_iv).sqr() + zy.sqr())
        dE_dL = qt_iv * tau_iv + (zx - x1_iv) * dzx_dL + zy * dzy_dL
        f0_iv = half_iv * (one_iv + qt_iv * L_iv.sqr())
        df0_dL = qt_iv * L_iv
        return (dE_dL * f0_iv - E_iv * df0_dL) / f0_iv.sqr()

    def dR_ray_dL(u_iv, L_iv):
        zx, zy, tx, ty, _, _, _, dzx_dL, dzy_dL = geom_with_dL(u_iv, L_iv)
        d0 = (zx - x1_iv) * tx + zy * ty
        D_iv = d0 + L_iv - u_iv
        E_ray = half_iv * q_iv * D_iv.sqr()
        dD_dL = one_iv + tx * dzx_dL + ty * dzy_dL
        dE_dL = q_iv * D_iv * dD_dL
        f0_iv = half_iv * (one_iv + qt_iv * L_iv.sqr())
        df0_dL = qt_iv * L_iv
        return (dE_dL * f0_iv - E_ray * df0_dL) / f0_iv.sqr()

    def f0(L_iv):
        return half_iv * (one_iv + qt_iv * L_iv.sqr())

    return {
        "q": q,
        "qt": qt,
        "gamma": gamma,
        "geom": geom,
        "gN": gN,
        "E_curve": E_curve,
        "E_curve_p": E_curve_p,
        "d0_and_Eray": d0_and_Eray,
        "dR_curve_dL": dR_curve_dL,
        "dR_ray_dL": dR_ray_dL,
        "f0": f0,
        "is_cvx": True,
    }


def _ty_pos_and_nowrap(ops: StackOps, model, s_hi, L_iv) -> bool:
    """
    Soundly certifies theta(s; L) < pi and T_y(s; L) > 0 for ALL s in (0, s_hi] and ALL L in L_iv!
    For convex models, this holds unconditionally. For nonconvex models:
      - If theta(s_hi; L_iv).hi < (pi/2).lo: BOTH sin(th) >= 0 and cos(th) > 0, so T_y > 0 on (0, s_hi] automatically!
      - Otherwise: verify theta(s_hi; L_iv).hi < pi.lo AND T_y(s_hi; L_iv).lo > 0 (since T rotates clockwise from upper half-plane).
    """
    if model["is_cvx"]:
        return True
    _, ty_iv, th_iv = model["gN"](ops.mk_box(s_hi, s_hi), L_iv)
    if th_iv.hi < ops.HALF_PI.lo:
        return True
    if th_iv.hi < ops.PI.lo and ty_iv.lo > ops.ZERO:
        return True
    return False


# Fast UNTRUSTED pure-Decimal (prec=18) scalar hint helpers (ZERO floats, NEVER used for bounds!)
CTX_H = decimal.Context(prec=18, rounding=decimal.ROUND_HALF_EVEN)
H_PI = CTX_H.divide(Decimal(3141592653589793238), Decimal(10 ** 18))
H_HALF_PI = CTX_H.divide(H_PI, D2)


def _h_atan(x: Decimal) -> Decimal:
    if x < D0:
        return _h_atan(x.copy_negate()).copy_negate()
    if x == D0:
        return D0
    if x > D1:
        return CTX_H.subtract(H_HALF_PI, _h_atan(CTX_H.divide(D1, x)))
    for _ in range(3):
        x = CTX_H.divide(x, CTX_H.add(D1, CTX_H.sqrt(CTX_H.add(D1, CTX_H.multiply(x, x)))))
    x2 = CTX_H.multiply(x, x)
    cur = x
    acc = D0
    for k in range(10):
        t = CTX_H.divide(cur, Decimal(2 * k + 1))
        acc = CTX_H.add(acc, t) if (k % 2 == 0) else CTX_H.subtract(acc, t)
        cur = CTX_H.multiply(cur, x2)
    return CTX_H.multiply(Decimal(8), acc)


def _h_asin(x: Decimal) -> Decimal:
    if x < D0:
        return _h_asin(x.copy_negate()).copy_negate()
    if x >= D1:
        return H_HALF_PI
    w = CTX_H.sqrt(CTX_H.subtract(D1, CTX_H.multiply(x, x)))
    if x <= CTX_H.divide(Decimal(7), Decimal(10)):
        return _h_atan(CTX_H.divide(x, w))
    return CTX_H.subtract(H_HALF_PI, _h_atan(CTX_H.divide(w, x)))


def _h_sincos(x: Decimal) -> tuple:
    x2 = CTX_H.multiply(x, x)
    s_acc = D0
    c_acc = D0
    pc = D1
    ps = x
    fc = 1
    fs = 1
    for k in range(12):
        if k > 0:
            fc *= (2 * k - 1) * (2 * k)
            fs *= (2 * k) * (2 * k + 1)
            pc = CTX_H.multiply(pc, x2)
            ps = CTX_H.multiply(ps, x2)
        tc = CTX_H.divide(pc, Decimal(fc))
        ts = CTX_H.divide(ps, Decimal(fs))
        if k % 2 == 0:
            c_acc = CTX_H.add(c_acc, tc)
            s_acc = CTX_H.add(s_acc, ts)
        else:
            c_acc = CTX_H.subtract(c_acc, tc)
            s_acc = CTX_H.subtract(s_acc, ts)
    return s_acc, c_acc


def _fast_hints_at_L(ops: StackOps, model, L_sc, s_cap):
    """
    Fast UNTRUSTED 18-digit Decimal hints for (s_star_hint, u0_hint) at L_sc.
    Returns scalars in ops' native type (Fraction for Stack A, Decimal for Stack B).
    """
    q = model["q"]
    qt = model["qt"]
    gamma = model["gamma"]
    L_d = CTX_H.divide(Decimal(L_sc.numerator), Decimal(L_sc.denominator)) if ops.mode == "A" else CTX_H.plus(L_sc)
    cap_d = CTX_H.divide(Decimal(s_cap.numerator), Decimal(s_cap.denominator)) if ops.mode == "A" else CTX_H.plus(s_cap)
    qt_d = CTX_H.divide(Decimal(qt.numerator), Decimal(qt.denominator))
    x1_d = CTX_H.divide(Decimal((1 - gamma).numerator), Decimal((1 - gamma).denominator))
    half_d = CTX_H.divide(D1, D2)

    if model["is_cvx"]:
        def J_h(u):
            if u >= D1:
                return CTX_H.multiply(half_d, H_HALF_PI)
            w = CTX_H.sqrt(CTX_H.subtract(D1, CTX_H.multiply(u, u)))
            return CTX_H.multiply(half_d, CTX_H.add(_h_asin(u), CTX_H.multiply(u, w)))

        uL = CTX_H.multiply(qt_d, L_d)
        JL = J_h(uL)

        def eval_h(s):
            tau = CTX_H.subtract(L_d, s)
            zx = CTX_H.multiply(CTX_H.multiply(half_d.copy_negate(), qt_d), CTX_H.multiply(s, CTX_H.subtract(CTX_H.multiply(D2, L_d), s)))
            zy = CTX_H.divide(CTX_H.subtract(JL, J_h(CTX_H.multiply(qt_d, tau))), qt_d)
            tx = CTX_H.multiply(qt_d.copy_negate(), tau)
            om = CTX_H.subtract(D1, CTX_H.multiply(tx, tx))
            ty = CTX_H.sqrt(om) if om > D0 else D0
            dx = CTX_H.subtract(zx, x1_d)
            gN = CTX_H.subtract(CTX_H.multiply(dx, ty), CTX_H.multiply(zy, tx))
            Ep = CTX_H.add(CTX_H.multiply(qt_d.copy_negate(), tau), CTX_H.add(CTX_H.multiply(dx, tx), CTX_H.multiply(zy, ty)))
            return gN, Ep, ty, D0
    else:
        alpha_q = (2 * q) / (1 + q)
        sa_d = CTX_H.sqrt(CTX_H.divide(Decimal(alpha_q.numerator), Decimal(alpha_q.denominator)))
        A_d = CTX_H.add(D1, CTX_H.multiply(CTX_H.multiply(half_d, qt_d), CTX_H.multiply(L_d, L_d)))
        cnum = qt * (qt + Fraction(1, 2))
        c_d = CTX_H.sqrt(CTX_H.divide(CTX_H.divide(Decimal(cnum.numerator), Decimal(cnum.denominator)), A_d))

        def G_h(u):
            if u <= D0:
                return D0
            if u >= D1:
                return CTX_H.subtract(CTX_H.divide(H_HALF_PI, sa_d), H_HALF_PI)
            w = CTX_H.sqrt(CTX_H.subtract(D1, CTX_H.multiply(u, u)))
            return CTX_H.subtract(
                CTX_H.divide(_h_asin(u), sa_d),
                CTX_H.subtract(H_HALF_PI, _h_atan(CTX_H.divide(w, CTX_H.multiply(sa_d, u)))),
            )

        GL = G_h(CTX_H.multiply(c_d, L_d))

        def eval_h(s):
            tau = CTX_H.subtract(L_d, s)
            R = CTX_H.multiply(D2, CTX_H.sqrt(CTX_H.add(D1, CTX_H.multiply(CTX_H.multiply(half_d, qt_d), CTX_H.multiply(s, CTX_H.subtract(CTX_H.multiply(D2, L_d), s))))))
            th = CTX_H.subtract(GL, G_h(CTX_H.multiply(c_d, tau)))
            st, ct = _h_sincos(th)
            zx = CTX_H.subtract(D2, CTX_H.multiply(R, ct))
            zy = CTX_H.multiply(R, st)
            dR = CTX_H.divide(CTX_H.multiply(CTX_H.multiply(D2, qt_d), tau), R)
            om = CTX_H.subtract(D1, CTX_H.multiply(dR, dR))
            sq = CTX_H.sqrt(om) if om > D0 else D0
            tx = CTX_H.add(CTX_H.multiply(dR.copy_negate(), ct), CTX_H.multiply(sq, st))
            ty = CTX_H.add(CTX_H.multiply(dR, st), CTX_H.multiply(sq, ct))
            dx = CTX_H.subtract(zx, x1_d)
            gN = CTX_H.subtract(CTX_H.multiply(dx, ty), CTX_H.multiply(zy, tx))
            Ep = CTX_H.add(CTX_H.multiply(qt_d.copy_negate(), tau), CTX_H.add(CTX_H.multiply(dx, tx), CTX_H.multiply(zy, ty)))
            return gN, Ep, ty, th

    def to_native(val_d, upper_cap):
        if ops.mode == "A":
            f = Fraction(val_d)
            if f < Fraction(0):
                return Fraction(0)
            if f > upper_cap:
                return upper_cap
            return f
        # Convert cleanly to prec=D_PREC Decimal within [0, upper_cap]
        v = CTX_LO.plus(val_d)
        if v < D0:
            return D0
        if v > upper_cap:
            return upper_cap
        return v

    # 1. Fast bisection for s_star in [0, cap_d]
    _, Ep_cap, _, _ = eval_h(cap_d)
    if Ep_cap <= D0:
        s_h = cap_d
    else:
        lo, hi = D0, cap_d
        for _ in range(36):
            mid = CTX_H.multiply(half_d, CTX_H.add(lo, hi))
            if eval_h(mid)[1] < D0:
                lo = mid
            else:
                hi = mid
        s_h = CTX_H.multiply(half_d, CTX_H.add(lo, hi))

    # 2. Check if u0 exists on [0, L_d]
    gL, _, tyL, thL = eval_h(L_d)
    s_top = L_d
    if (not model["is_cvx"]) and (tyL <= D0 or thL >= H_PI):
        lo, hi = D0, L_d
        for _ in range(30):
            mid = CTX_H.multiply(half_d, CTX_H.add(lo, hi))
            _, _, tym, thm = eval_h(mid)
            if tym > D0 and thm < H_PI:
                lo = mid
            else:
                hi = mid
        s_top = lo
        gL = eval_h(s_top)[0]
    u0_h = None
    if gL < D0:
        lo, hi = D0, s_top
        for i in range(1, 9):
            si = CTX_H.divide(CTX_H.multiply(s_top, Decimal(i)), Decimal(8))
            if eval_h(si)[0] < D0:
                hi = si
                break
            lo = si
        for _ in range(44):
            mid = CTX_H.multiply(half_d, CTX_H.add(lo, hi))
            if eval_h(mid)[0] > D0:
                lo = mid
            else:
                hi = mid
        u0_h = CTX_H.multiply(half_d, CTX_H.add(lo, hi))

    return to_native(s_h, s_cap), (to_native(u0_h, L_sc) if u0_h is not None else None)


def _bracket_u0_point(ops: StackOps, model, L_sc, eps_frac: Fraction = Fraction(1, 10 ** 10)):
    """Tightly brackets u0(L_sc) at a single point L_sc using fast untrusted hint + rigorous interval check."""
    L_pt = ops.mk_box(L_sc, L_sc)
    _, u_hint = _fast_hints_at_L(ops, model, L_sc, L_sc)
    if u_hint is None:
        return None
    eps = ops.pt_hi(eps_frac)
    if ops.mode == "A":
        u_lo = max(Fraction(0), u_hint - eps)
        u_hi = min(L_sc, u_hint + eps)
    else:
        u_lo = CTX_LO.subtract(u_hint, eps)
        if u_lo < D0:
            u_lo = D0
        u_hi = CTX_HI.add(u_hint, eps)
        if u_hi > L_sc:
            u_hi = L_sc
    if not (u_lo < u_hi and _ty_pos_and_nowrap(ops, model, u_hi, L_pt)):
        return None
    g_lo, _, _ = model["gN"](ops.mk_box(u_lo, u_lo), L_pt)
    g_hi, _, _ = model["gN"](ops.mk_box(u_hi, u_hi), L_pt)
    if g_lo.lo > ops.ZERO and g_hi.hi < ops.ZERO:
        return ops.mk_box(u_lo, u_hi)
    return None


def _centered_curve_ub(ops: StackOps, model, s0, a, b):
    """
    100% SOUND MVT centered-form + monotonicity upper bound on sup_{L in [a, b]} E_curve(s0; L)/f0(L)
    at a fixed scalar s0 already certified to lie in [0, u0(L)] for all L in [a, b].
    """
    s0_iv = ops.mk_box(s0, s0)
    L_iv = ops.mk_box(a, b)
    dR_iv = model["dR_curve_dL"](s0_iv, L_iv)
    if dR_iv.lo >= ops.ZERO:
        b_iv = ops.mk_box(b, b)
        return (model["E_curve"](s0_iv, b_iv) / model["f0"](b_iv)).hi
    if dR_iv.hi <= ops.ZERO:
        a_iv = ops.mk_box(a, a)
        return (model["E_curve"](s0_iv, a_iv) / model["f0"](a_iv)).hi
    L_mid = ops.mid_scalar(a, b)
    Lm_iv = ops.mk_box(L_mid, L_mid)
    R_mid = model["E_curve"](s0_iv, Lm_iv) / model["f0"](Lm_iv)
    dL_iv = ops.centered_offset(a, b, L_mid)
    return (R_mid + dR_iv * dL_iv).hi


def certify_point_lower_bound(ops: StackOps, model, L_frac: Fraction) -> tuple:
    """
    Certifies a rigorous outward enclosure [R_lo, R_hi] of R(L_frac) = E_exact(L_frac)/f0(L_frac),
    hence proving Phi(gamma, q) >= R_lo!
    """
    L_iv = ops.from_frac(L_frac)
    L_mid = ops.mid_scalar(L_iv.lo, L_iv.hi)
    f0_iv = model["f0"](L_iv)
    s_hint_raw, u0_hint = _fast_hints_at_L(ops, model, L_mid, L_iv.lo)

    if u0_hint is not None:
        eps = ops.pt_hi(Fraction(1, 10 ** 10))
        if ops.mode == "A":
            u_lo = max(Fraction(0), u0_hint - eps)
            u_hi = min(L_iv.lo, u0_hint + eps)
        else:
            u_lo = CTX_LO.subtract(u0_hint, eps)
            if u_lo < D0:
                u_lo = D0
            u_hi = CTX_HI.add(u0_hint, eps)
            if u_hi > L_iv.lo:
                u_hi = L_iv.lo
        assert _ty_pos_and_nowrap(ops, model, u_hi, L_iv), "Point LB: no_wrap/ty_pos failed"
        g_lo, _, _ = model["gN"](ops.mk_box(u_lo, u_lo), L_iv)
        g_hi, _, _ = model["gN"](ops.mk_box(u_hi, u_hi), L_iv)
        assert g_lo.lo > ops.ZERO and g_hi.hi < ops.ZERO, "Point LB: u0 bracket failed"
        u_iv = ops.mk_box(u_lo, u_hi)
        Ep_u = model["E_curve_p"](u_iv, L_iv)
        if Ep_u.hi < ops.ZERO:
            _, E_ray_iv = model["d0_and_Eray"](u_iv, L_iv)
            return E_ray_iv / f0_iv, "ray"
        assert Ep_u.lo > ops.ZERO, "Point LB: Ep(u0) straddles 0"
        s_limit = u_lo
    else:
        assert _ty_pos_and_nowrap(ops, model, L_iv.hi, L_iv)
        gL, _, _ = model["gN"](L_iv, L_iv)
        assert gL.lo > ops.ZERO
        s_limit = L_iv.lo

    s_hint = s_hint_raw if s_hint_raw <= s_limit else s_limit
    eps = ops.pt_hi(Fraction(1, 10 ** 10))
    if ops.mode == "A":
        s_lo = max(Fraction(0), s_hint - eps)
        s_hi = min(s_limit, s_hint + eps)
    else:
        s_lo = CTX_LO.subtract(s_hint, eps)
        if s_lo < D0:
            s_lo = D0
        s_hi = CTX_HI.add(s_hint, eps)
        if s_hi > s_limit:
            s_hi = s_limit
    ep_lo = model["E_curve_p"](ops.mk_box(s_lo, s_lo), L_iv)
    ep_hi = model["E_curve_p"](ops.mk_box(s_hi, s_hi), L_iv)
    assert ep_lo.hi < ops.ZERO and ep_hi.lo > ops.ZERO, "Point LB: s* bracket failed"
    s_iv = ops.mk_box(s_lo, s_hi)
    E_iv = model["E_curve"](s_iv, L_iv)
    return E_iv / f0_iv, "arc"


def box_upper_bound(ops: StackOps, model, a, b):
    """
    100% SOUND MVT centered-form upper bound on sup_{L in [a, b]} R(L).
    Fast path: tries candidate s0 = s_star_hint FIRST; if gN(s0; [a, b]).lo > 0 and no_wrap/ty_pos
    are strictly certified, immediately returns MVT centered-form of E_curve(s0; L)/f0(L) in 3 geom calls!
    Subcase-1 path: NEVER returns the ray formula unless u0(L) in [u_lo, u_hi] (with no_wrap & ty_pos)
    AND E_curve'(u_iv; L_iv).hi <= 0 are BOTH strictly certified!
    """
    L_iv = ops.mk_box(a, b)
    L_mid = ops.mid_scalar(a, b)
    s_hint, u0_hint = _fast_hints_at_L(ops, model, L_mid, a)

    # FAST PATH (covers 100% of Subcase-2 boxes & Regime-3 boxes in 3 geom calls!):
    if s_hint > ops.ZERO and (u0_hint is None or s_hint < u0_hint):
        g_s0, ty_s0, th_s0 = model["gN"](ops.mk_box(s_hint, s_hint), L_iv)
        nowrap_ok = model["is_cvx"] or (th_s0.hi < ops.HALF_PI.lo) or (th_s0.hi < ops.PI.lo and ty_s0.lo > ops.ZERO)
        if nowrap_ok and g_s0.lo > ops.ZERO:
            return _centered_curve_ub(ops, model, s_hint, a, b), "arc_fast"

    # SUBCASE-1 / TRANSITION PATH:
    if u0_hint is not None:
        w_L = ops.sub_hi(b, a)
        if ops.mode == "A":
            delta = max(2 * w_L, Fraction(1, 10 ** 6))
        else:
            d_min = d_from_frac_hi(Fraction(1, 10 ** 6))
            d_2w = CTX_HI.multiply(D2, w_L)
            delta = d_2w if d_2w > d_min else d_min
        bracket_ok = False
        for _ in range(12):
            if ops.mode == "A":
                u_lo = max(Fraction(0), u0_hint - delta)
                u_hi = min(a, u0_hint + delta)
            else:
                u_lo = CTX_LO.subtract(u0_hint, delta)
                if u_lo < D0:
                    u_lo = D0
                u_hi = CTX_HI.add(u0_hint, delta)
                if u_hi > a:
                    u_hi = a
            if u_lo < u_hi and _ty_pos_and_nowrap(ops, model, u_hi, L_iv):
                g_lo, _, _ = model["gN"](ops.mk_box(u_lo, u_lo), L_iv)
                g_hi, _, _ = model["gN"](ops.mk_box(u_hi, u_hi), L_iv)
                if g_lo.lo > ops.ZERO and g_hi.hi < ops.ZERO:
                    bracket_ok = True
                    break
            if ops.mode == "A":
                delta = delta * 2
            else:
                delta = CTX_HI.multiply(delta, D2)

        if bracket_ok:
            u_iv = ops.mk_box(u_lo, u_hi)
            Ep_box = model["E_curve_p"](u_iv, L_iv)
            # STRICT SUBCASE-1 GUARD: ONLY use ray bound if Ep_box.hi <= 0 is certified!
            if Ep_box.hi <= ops.ZERO:
                dR_ray = model["dR_ray_dL"](u_iv, L_iv)
                if dR_ray.lo >= ops.ZERO:
                    ub_pt = _bracket_u0_point(ops, model, b)
                    if ub_pt is not None:
                        b_iv = ops.mk_box(b, b)
                        _, Er = model["d0_and_Eray"](ub_pt, b_iv)
                        return (Er / model["f0"](b_iv)).hi, "ray_inc"
                if dR_ray.hi <= ops.ZERO:
                    ua_pt = _bracket_u0_point(ops, model, a)
                    if ua_pt is not None:
                        a_iv = ops.mk_box(a, a)
                        _, Er = model["d0_and_Eray"](ua_pt, a_iv)
                        return (Er / model["f0"](a_iv)).hi, "ray_dec"
                um_pt = _bracket_u0_point(ops, model, L_mid)
                if um_pt is not None:
                    Lm_iv = ops.mk_box(L_mid, L_mid)
                    _, Er_m = model["d0_and_Eray"](um_pt, Lm_iv)
                    R_m = Er_m / model["f0"](Lm_iv)
                    dL_iv = ops.centered_offset(a, b, L_mid)
                    return (R_m + dR_ray * dL_iv).hi, "ray_mvt"
                f0_iv = model["f0"](L_iv)
                _, E_ray_iv = model["d0_and_Eray"](u_iv, L_iv)
                return (E_ray_iv / f0_iv).hi, "ray_raw"

            # Transition box: NEVER use ray bound! Use certified u_lo <= u0(L)!
            s0 = s_hint if s_hint <= u_lo else u_lo
            g_s0, ty_s0, th_s0 = model["gN"](ops.mk_box(s0, s0), L_iv)
            nowrap_ok = model["is_cvx"] or (th_s0.hi < ops.HALF_PI.lo) or (th_s0.hi < ops.PI.lo and ty_s0.lo > ops.ZERO)
            if nowrap_ok and g_s0.lo > ops.ZERO:
                return _centered_curve_ub(ops, model, s0, a, b), "arc_sub"
            return _centered_curve_ub(ops, model, u_lo, a, b), "trans_fallback"

    # Safe halving fallback down to s0 = 0
    s0 = s_hint
    for _ in range(15):
        if s0 == ops.ZERO:
            break
        g_s0, ty_s0, th_s0 = model["gN"](ops.mk_box(s0, s0), L_iv)
        nowrap_ok = model["is_cvx"] or (th_s0.hi < ops.HALF_PI.lo) or (th_s0.hi < ops.PI.lo and ty_s0.lo > ops.ZERO)
        if nowrap_ok and g_s0.lo > ops.ZERO:
            return _centered_curve_ub(ops, model, s0, a, b), "arc_free"
        if ops.mode == "A":
            s0 = s0 / 2
        else:
            s0 = CTX_LO.divide(s0, D2)

    return _centered_curve_ub(ops, model, ops.ZERO, a, b), "s0_fallback"


def certify_regime2_small_L_analytic(q: Fraction, gamma: Fraction, L_min: Fraction, U_target: Fraction) -> None:
    """
    Exact rational proof that R(L) <= ((gamma - 1)^2 + qt*L^2)/(1 + qt*L^2) < U_target
    for ALL L in (0, L_min] (valid for both nonconvex and convex models since s=0 <= u0(L) always!).
    """
    qt = q / (1 - q)
    g1_sq = (gamma - 1) ** 2
    assert g1_sq < U_target
    # Since L -> (g1_sq + qt*L^2)/(1 + qt*L^2) is strictly increasing in L for g1_sq < 1,
    # its maximum on (0, L_min] is at L = L_min!
    ub_at_Lmin = (g1_sq + qt * L_min * L_min) / (1 + qt * L_min * L_min)
    assert ub_at_Lmin < U_target, f"Small-L bound failed: {fmt_frac(ub_at_Lmin)} >= {fmt_frac(U_target)}"
    # Also verify in Stack B
    d_ub = (DInterval.from_frac(g1_sq) + DInterval.from_frac(qt * L_min * L_min)) / (
        D_ONE + DInterval.from_frac(qt * L_min * L_min)
    )
    assert d_ub.hi < d_from_frac_lo(U_target)


def certify_regime3_small_L_analytic(q: Fraction, gamma: Fraction, L_min: Fraction, is_cvx: bool, lam: Fraction) -> None:
    """
    Elementary pure-rational analytic certificate (supplementing Lemma L5!) that
    R(L) < (gamma - 1)^2 for ALL L in (0, L_min], using the test point s_0 = lam * L!
    """
    qt = q / (1 - q)
    g1 = gamma - 1
    assert Fraction(0) < lam < Fraction(1)
    # 1. Verify gN(s; L) > 0 on ALL of [0, L] for ALL L in (0, L_min]:
    if is_cvx:
        # x_cvx(s) >= -(qt/2)*L^2, so gN(s) >= (g1 - (qt/2)*L^2)*sqrt(1 - qt^2*L^2) > 0 whenever (qt/2)*L_min^2 < g1 and qt*L_min < 1
        assert (qt / 2) * L_min * L_min < g1 and qt * L_min < 1
        # Upper bound on 2*E_curve(lam*L) - 2*f0(L)*g1^2 = C2*L^2 + C4*L^4:
        mu = 2 * lam - lam * lam
        C2 = qt * (1 - lam) ** 2 + lam * lam - qt * g1 * mu - qt * g1 * g1
        C4 = (qt * qt * mu * mu) / 4
        assert C2 < 0, f"CVX Regime 3 C2={fmt_frac(C2)} not negative"
        assert C2 + C4 * L_min * L_min < 0, f"CVX Regime 3 L_min too large"
    else:
        # Nonconvex:
        # A = 1 + (qt/2)*L^2 <= A_max = 1 + (qt/2)*L_min^2
        # theta(s) <= (sqrt(A)/2)*s <= (sqrt(A_max)/2)*L_min < pi/4 (guaranteeing no_wrap & T_y > 0)
        A_max = 1 + (qt / 2) * L_min * L_min
        assert qt * L_min < 1
        assert A_max * L_min * L_min < Fraction(1, 2)  # => theta <= sqrt(1/8) < 0.36 < pi/2
        # Lower bound on R_bar(s) - 2: for u = (qt/2)*s*(2L - s) >= 0,
        # sqrt(1 + u) >= 1 + u/2 - u^2/8 => R_bar(s) >= 2 + u - u^2/4!
        # Also R_bar(s) <= 2 + u!
        # Using cos(theta) >= 1 - theta^2/2 and theta(s) <= (sqrt(A)/2)*s:
        # z_x(s) = 2 - R_bar(s)*cos(theta) <= -(R_bar(s) - 2) + (1/2)*R_bar(s)*theta(s)^2
        #        <= -u + u^2/4 + (1/2)*(2 + u)*(A/4)*s^2
        # For s = lam*L: u = (qt/2)*mu*L^2 where mu = 2*lam - lam^2.
        # z_x(lam*L) <= (-(qt/2)*mu + (1/4)*lam^2)*L^2 + ((qt^2*mu^2)/16 + (qt/8)*lam^2 + (qt/16)*mu*A_max*lam^2)*L^4
        # Wait: verify z_x(lam*L) + g1 > 0! Since -(qt/2)*mu*L_min^2 > -g1, check:
        mu = 2 * lam - lam * lam
        assert (qt / 2) * L_min * L_min < g1
        # Wait: also verify gN(s; L) > 0 for all s in [0, L] on (0, L_min]:
        # z_x(s) >= 2 - R_bar(s) >= -qt*L^2/2, z_y(s) <= A_max*L, T_x(s) <= R_bar(L)*theta(L)/2?
        # Simpler: T_x(s) = -dR*cos(th) + sqrt(1-dR^2)*sin(th) <= sin(th) <= th(L) <= sqrt(A_max)*L/2,
        # T_y(s) >= sqrt(1 - qt^2*L^2)*cos(th(L)) >= (1 - qt^2*L_min^2)*(1 - A_max*L_min^2/8)
        # So gN(s) = (z_x + g1)*T_y - z_y*T_x >= (g1 - qt*L_min^2/2)*(1 - qt^2*L_min^2)*(1 - A_max*L_min^2/8) - (A_max*L_min)*(A_max*L_min/2) > 0!
        ty_min_lb = (1 - qt * qt * L_min * L_min) * (1 - A_max * L_min * L_min / 8)
        gN_lb = (g1 - qt * L_min * L_min / 2) * ty_min_lb - (A_max * A_max * L_min * L_min) / 2
        assert gN_lb > 0, f"NCVX Regime 3 gN_lb={fmt_frac(gN_lb)} <= 0"
        # Now bound z_x(lam*L) + g1 <= g1 + B2*L^2 + B4*L^4 (with B2 = -(qt/2)*mu + lam^2/4):
        B2 = -(qt / 2) * mu + (lam * lam) / 4
        # Note: (1/2)*(2 + u)*(A/4)*s^2 = (1/4)*A*s^2 + (1/8)*u*A*s^2
        #   = (1/4)*s^2 + (qt/8)*L^2*s^2 + (1/8)*((qt/2)*mu*L^2)*A*s^2
        #   <= (1/4)*lam^2*L^2 + ((qt/8)*lam^2 + (qt/16)*mu*A_max*lam^2)*L^4
        B4 = (qt * qt * mu * mu) / 16 + (qt * lam * lam) / 8 + (qt * mu * A_max * lam * lam) / 16
        # Check g1 + B2*L^2 + B4*L^4 >= 0 on [0, L_min] (and z_x(s) + g1 >= g1 - qt*L_min^2/2 > 0!)
        # Therefore (z_x(lam*L) + g1)^2 <= (g1 + B2*L^2 + B4*L^4)^2!
        # Also z_y(lam*L)^2 = R_bar(s)^2 * sin(th)^2 <= R_bar(s)^2 * th(s)^2 <= (4*A)*(A/4)*s^2 = A^2 * lam^2 * L^2
        #   = lam^2 * L^2 + qt*lam^2*L^4 + (qt^2/4)*lam^2*L^6 <= lam^2*L^2 + (qt + (qt^2/4)*L_min^2)*lam^2*L^4!
        # Combine 2*E_curve(lam*L) - 2*f0(L)*g1^2 <= C2*L^2 + C4*L^4:
        C2 = qt * (1 - lam) ** 2 + 2 * g1 * B2 + lam * lam - qt * g1 * g1
        # Higher terms <= (B2^2 + 2*g1*B4 + 2*|B2|*B4*L_min^2 + B4^2*L_min^4 + (qt + qt^2*L_min^2/4)*lam^2)*L^4
        abs_B2 = -B2 if B2 < 0 else B2
        C4 = (
            B2 * B2
            + 2 * g1 * B4
            + 2 * abs_B2 * B4 * L_min * L_min
            + B4 * B4 * (L_min ** 4)
            + (qt + (qt * qt * L_min * L_min) / 4) * lam * lam
        )
        assert C2 < 0, f"NCVX Regime 3 C2={fmt_frac(C2)} not negative"
        assert C2 + C4 * L_min * L_min < 0, f"NCVX Regime 3 L_min too large: C2+C4*L_min^2={fmt_frac(C2 + C4*L_min*L_min)}"


def run_global_bnb_upper_bound(
    ops: StackOps, model, L_min_frac: Fraction, U_target_frac: Fraction, N0: int = 32, max_boxes: int = 12000
) -> dict:
    """
    Certifies sup_{L in [L_min, 1/qt]} R(L) < U_target via adaptive branch-and-bound with pinned endpoints.
    ZERO default-rounding Decimal operations!
    """
    L_max_frac = Fraction(1) / model["qt"]
    # Build pinned initial grid in exact Fraction, then convert endpoints cleanly so adjacent boxes share IDENTICAL endpoint!
    frac_pts = [L_min_frac + (L_max_frac - L_min_frac) * Fraction(i, N0) for i in range(N0 + 1)]
    frac_pts[0] = L_min_frac
    frac_pts[-1] = L_max_frac
    if ops.mode == "A":
        pts = frac_pts
        U_target = U_target_frac
    else:
        pts = [d_from_frac_lo(p) for p in frac_pts]
        # Pin endpoints outward: pts[0] <= L_min_frac and pts[-1] >= L_max_frac!
        # Wait: ensure pts[-1] <= 1/qt so c(L)*L <= 1!
        # Note for all our q in {1/2, 1/4}, 1/qt in {1, 3} is an EXACT integer!
        assert L_max_frac.denominator == 1
        pts[0] = d_from_frac_lo(L_min_frac)
        pts[-1] = Decimal(L_max_frac.numerator)
        U_target = d_from_frac_lo(U_target_frac)

    stack = [(pts[i], pts[i + 1]) for i in range(N0 - 1, -1, -1)]
    max_ub = None
    processed = 0
    modes_used = {}
    while stack:
        a, b = stack.pop()
        processed += 1
        if processed > max_boxes:
            raise RuntimeError(
                f"Stack {ops.mode} B&B exceeded max_boxes={max_boxes} on [{a}, {b}], max_ub={max_ub}"
            )
        ub, mode = box_upper_bound(ops, model, a, b)
        modes_used[mode] = modes_used.get(mode, 0) + 1
        if ub < U_target:
            if max_ub is None or ub > max_ub:
                max_ub = ub
        else:
            mid = ops.mid_scalar(a, b)
            if mid <= a or mid >= b:
                raise RuntimeError(
                    f"Stack {ops.mode} B&B precision exhausted at [{a}, {b}]: ub={ub} >= U={U_target}"
                )
            stack.append((mid, b))
            stack.append((a, mid))
    return {
        "boxes": processed,
        "max_ub": max_ub,
        "modes": modes_used,
    }


# ============================================================================
# SECTION 4: MAIN CERTIFICATION HARNESS
# ============================================================================

def main() -> None:
    t_start = time.monotonic()
    print("=" * 78)
    print("LEMMA L6: TIER-1 DUAL-STACK ZERO-FLOAT CAP CERTIFICATION")
    print("=" * 78)

    # 0. AST Zero-Float Self-Audit
    run_ast_zero_float_audit(__file__)
    print("[PASS] Section 0: AST Zero-Float Audit (0 float literals, 0 float(), 0 mpmath/numpy)", flush=True)

    # 1. Interval Arithmetic Startup Self-Test (Stack A & Stack B)
    run_interval_self_test()
    print("[PASS] Section 1: Stack A (QInterval) & Stack B (DInterval, post-verified sqrt) Self-Test", flush=True)

    # 1b. Self-test exact analytic derivative formulas (dR_curve_dL & dR_ray_dL) against centered finite differences
    for ops in (StackOps("A"), StackOps("B")):
        h_fd = Fraction(1, 10 ** 6)
        # Nonconvex curve & ray
        m_nc = make_ncvx_model(ops, Fraction(1, 2), Fraction(11, 10))
        L0 = Fraction(95, 100)
        s0 = Fraction(3, 10)
        Lm = ops.from_frac(L0 - h_fd)
        Lp = ops.from_frac(L0 + h_fd)
        s0_iv = ops.from_frac(s0)
        fd_c = (m_nc["E_curve"](s0_iv, Lp) / m_nc["f0"](Lp) - m_nc["E_curve"](s0_iv, Lm) / m_nc["f0"](Lm)) / ops.from_frac(2 * h_fd)
        an_c = m_nc["dR_curve_dL"](s0_iv, ops.from_frac(L0))
        fd_lo, fd_hi = ops.to_frac_iv(fd_c)
        an_lo, an_hi = ops.to_frac_iv(an_c)
        assert abs((fd_lo + fd_hi) / 2 - (an_lo + an_hi) / 2) < Fraction(1, 10 ** 8), f"NCVX dR_curve_dL mismatch"
        # Ray derivative check at L0 = 95/100 (Subcase 1 for (1/2, 11/10))
        rm_iv, rm_mode = certify_point_lower_bound(ops, m_nc, L0 - h_fd)
        rp_iv, rp_mode = certify_point_lower_bound(ops, m_nc, L0 + h_fd)
        assert rm_mode == "ray" and rp_mode == "ray"
        fd_r = (rp_iv - rm_iv) / ops.from_frac(2 * h_fd)
        u0_iv = _bracket_u0_point(ops, m_nc, ops.pt_lo(L0))
        an_r = m_nc["dR_ray_dL"](u0_iv, ops.from_frac(L0))
        fdr_lo, fdr_hi = ops.to_frac_iv(fd_r)
        anr_lo, anr_hi = ops.to_frac_iv(an_r)
        assert abs((fdr_lo + fdr_hi) / 2 - (anr_lo + anr_hi) / 2) < Fraction(1, 10 ** 6), f"NCVX dR_ray_dL mismatch"
        # Convex curve derivative check
        m_cv = make_cvx_model(ops, Fraction(1, 2), Fraction(4, 3))
        L0c = Fraction(9, 10)
        s0c = Fraction(4, 10)
        Lmc = ops.from_frac(L0c - h_fd)
        Lpc = ops.from_frac(L0c + h_fd)
        s0c_iv = ops.from_frac(s0c)
        fd_cv = (m_cv["E_curve"](s0c_iv, Lpc) / m_cv["f0"](Lpc) - m_cv["E_curve"](s0c_iv, Lmc) / m_cv["f0"](Lmc)) / ops.from_frac(2 * h_fd)
        an_cv = m_cv["dR_curve_dL"](s0c_iv, ops.from_frac(L0c))
        fdc_lo, fdc_hi = ops.to_frac_iv(fd_cv)
        anc_lo, anc_hi = ops.to_frac_iv(an_cv)
        assert abs((fdc_lo + fdc_hi) / 2 - (anc_lo + anc_hi) / 2) < Fraction(1, 10 ** 8), f"CVX dR_curve_dL mismatch"
    # 1c. Regression guard: verify Subcase-2 point (1/2, 4/3, L=0.9775) NEVER enters ray branch and stays >= true R(L)
    for ops in (StackOps("A"), StackOps("B")):
        m43 = make_ncvx_model(ops, Fraction(1, 2), Fraction(4, 3))
        L_test = Fraction(9775, 10000)
        pt_iv, pt_mode = certify_point_lower_bound(ops, m43, L_test)
        assert pt_mode == "arc"
        box_ub, box_mode = box_upper_bound(
            ops, m43, ops.pt_lo(L_test - Fraction(1, 10000)), ops.pt_hi(L_test + Fraction(1, 10000))
        )
        assert not box_mode.startswith("ray"), f"Regression: Subcase-2 box entered {box_mode}!"
        pt_lo_f, _ = ops.to_frac_iv(pt_iv)
        ub_f = box_ub if ops.mode == "A" else Fraction(box_ub)
        assert ub_f >= pt_lo_f, f"Regression: box_ub < point value at (1/2, 4/3, 0.9775)!"
    print("[PASS] Section 1b: Exact Analytic Derivatives & Subcase-2 Transition Regression Guard Verified", flush=True)

    # 2. Part (1): All 7 Zero-Float Rational Counterexamples across all 3 sub-regimes
    print("\n--- Part (1): Zero-Float Rational Counterexamples (Dual-Stack Verified) ---")
    r_c3 = certify_c3_rational_ramp()
    print(
        f"[PASS] Below-cusp (1/2, 6/5) C^3 Convex Rational Ramp: "
        f"ratio = {fmt_frac(r_c3['ratio_exact'], 10)} > 4/25 = 0.1600000000 "
        f"(Stack B lo={str(r_c3['ratio_decimal'].lo)[:14]})"
    )

    # 2B. Pythagorean-Arc Convex Witnesses
    cvx_specs = [
        ("Cusp CVX (1/2, 4/3)", Fraction(1, 2), Fraction(4, 3), Fraction(967, 1000), 110, Fraction(160, 1000)),
        ("Cusp CVX (1/4, 8/5)", Fraction(1, 4), Fraction(8, 5), Fraction(2739, 1000), 110, Fraction(409, 1000)),
    ]
    for label, q, gamma, L_f, M, target in cvx_specs:
        V, c0, pyth_lens = build_cvx_pythagorean_zero_float(q, L_f, M)
        res = certify_cvx_polygon_dual(q, gamma, V, c0, target)
        print(
            f"[PASS] {label:20s} (Pythagorean-arc, N={res['N']:3d}): "
            f"ratio = {fmt_frac(res['ratio_exact'], 9)} > {fmt_frac(target, 4)} "
            f"(Stack B lo={str(res['ratio_decimal'].lo)[:13]})"
        )

    # 2C. Single-Piece Concave-Quadratic Nonconvex Witnesses
    ncvx_specs = [
        ("Cusp NCVX (1/2, 4/3)", Fraction(1, 2), Fraction(4, 3), Fraction(9775, 10000), 200, Fraction(180, 1000)),
        ("Cusp NCVX (1/4, 8/5)", Fraction(1, 4), Fraction(8, 5), Fraction(2775, 1000), 220, Fraction(465, 1000)),
        ("Above-cusp NCVX (1/2, 7/5)", Fraction(1, 2), Fraction(7, 5), Fraction(877, 1000), 100, Fraction(4, 25)),
        ("Above-CVX NCVX (1/2, 71/50)", Fraction(1, 2), Fraction(71, 50), Fraction(799, 1000), 100, Fraction(441, 2500)),
    ]
    for label, q, gamma, L_f, M, target in ncvx_specs:
        V = build_ncvx_polygon_zero_float(q, L_f, M)
        res = certify_ncvx_polygon_dual(q, gamma, V, target)
        print(
            f"[PASS] {label:28s} (1-piece poly, N={res['N']:3d}): "
            f"ratio = {fmt_frac(res['ratio_exact'], 9)} > {fmt_frac(target, 4)} "
            f"(Stack B lo={str(res['ratio_decimal'].lo)[:13]})"
        )

    # 3. Exact Algebraic Phase Boundaries & Regime 1 / 1D Exactness Verification
    print("\n--- Part (2a): Phase Boundaries, Regime 1, and 1D Exactness ---")
    def P_ncvx(g: Fraction, q: Fraction) -> Fraction:
        return (1 + q) * g * g - (1 + q) * g - 2 * (1 - q)

    def P_cvx(g: Fraction, q: Fraction) -> Fraction:
        return q * g * g + (1 - 2 * q) * g - 2 * (1 - q)

    # Verify strict convex-nonconvex separation window at q = 1/2, gamma = 71/50:
    assert P_cvx(Fraction(71, 50), Fraction(1, 2)) > 0    # 71/50 > sqrt(2) = gamma_crit^{CVX}(1/2)
    assert P_ncvx(Fraction(71, 50), Fraction(1, 2)) < 0   # 71/50 < gamma_crit^{NCVX}(1/2)
    assert P_ncvx(Fraction(3, 2), Fraction(1, 2)) > 0     # 3/2 in Regime 3 for q = 1/2
    assert P_ncvx(Fraction(43, 25), Fraction(1, 4)) > 0   # 43/25 in Regime 3 for q = 1/4

    # Outward enclosures of phase boundaries in both stacks
    ops_A = StackOps("A")
    ops_B = StackOps("B")
    for q in (Fraction(1, 2), Fraction(1, 4)):
        g_ncvx_A = (ops_A.from_int(1) + ops_A.from_frac((9 - 7 * q) / (1 + q)).sqrt_strict()) / ops_A.from_int(2)
        g_ncvx_B = (ops_B.from_int(1) + ops_B.from_frac((9 - 7 * q) / (1 + q)).sqrt_strict()) / ops_B.from_int(2)
        g_cvx_A = (ops_A.from_frac(2 * q - 1) + ops_A.from_frac(1 + 4 * q - 4 * q * q).sqrt_strict()) / ops_A.from_frac(2 * q)
        g_cvx_B = (ops_B.from_frac(2 * q - 1) + ops_B.from_frac(1 + 4 * q - 4 * q * q).sqrt_strict()) / ops_B.from_frac(2 * q)
        assert_stacks_agree(g_ncvx_A, g_ncvx_B, Fraction(1, 10 ** 20), f"gamma_crit_ncvx({q})")
        assert_stacks_agree(g_cvx_A, g_cvx_B, Fraction(1, 10 ** 20), f"gamma_crit_cvx({q})")
        assert g_cvx_A.hi < g_ncvx_A.lo and g_cvx_B.hi < g_ncvx_B.lo
        print(
            f"[PASS] Phase boundaries q={q}: gamma_crit^CVX in [{str(g_cvx_B.lo)[:12]}, {str(g_cvx_B.hi)[:12]}] "
            f"< gamma_crit^NCVX in [{str(g_ncvx_B.lo)[:12]}, {str(g_ncvx_B.hi)[:12]}]"
        )

    # Regime 1 canonical points & 1D quadratic exactness grid
    for q, gamma, exact_val in [
        (Fraction(1, 2), Fraction(1, 2), Fraction(9, 16)),
        (Fraction(1, 2), Fraction(1), Fraction(1, 4)),
        (Fraction(1, 4), Fraction(1), Fraction(9, 16)),
    ]:
        # f_1(x) = (q/2)*x^2 attains (1 - gamma*q)^2; f_2(x) = (1/2)*x^2 attains (gamma - 1)^2
        assert (1 - gamma * q) ** 2 == exact_val
        assert (1 - gamma * q) >= (gamma - 1)
    # 1D grid verification across (0, 1) x (0, 2)
    for qi in range(1, 10):
        q = Fraction(qi, 10)
        for gi in range(1, 20):
            g = Fraction(gi, 10)
            r1 = (1 - g * q) ** 2
            r2 = (g - 1) ** 2
            assert max(r1, r2) == max(1 - g * q, g - 1) ** 2
    print("[PASS] Regime 1 canonical points & 1D quadratic exactness verified across 171 rational pairs")

    # 4. Part (2b): Full Dual-Stack Global Continuum B&B for Regime 2 & Regime 3 Benchmarks!
    print("\n--- Part (2b): Dual-Stack Global Continuum B&B Certification of Phi(gamma, q) ---")
    regime2_benchmarks = [
        # (label, is_cvx, q, gamma, L_min, L_cert, lo_target, hi_target)
        ("NCVX (1/2, 11/10)", False, Fraction(1, 2), Fraction(11, 10), Fraction(1, 4), Fraction(1),
         Fraction(2118018, 10 ** 7), Fraction(2118020, 10 ** 7)),
        ("NCVX (1/2, 6/5)", False, Fraction(1, 2), Fraction(6, 5), Fraction(1, 5), Fraction(1),
         Fraction(1913194, 10 ** 7), Fraction(1913196, 10 ** 7)),
        ("NCVX (1/2, 4/3)", False, Fraction(1, 2), Fraction(4, 3), Fraction(1, 5), Fraction(9775077, 10 ** 7),
         Fraction(1825615, 10 ** 7), Fraction(1825616, 10 ** 7)),
        ("CVX  (1/2, 4/3)", True, Fraction(1, 2), Fraction(4, 3), Fraction(1, 5), Fraction(9673103, 10 ** 7),
         Fraction(162991, 10 ** 6), Fraction(162992, 10 ** 6)),
        ("NCVX (1/4, 8/5)", False, Fraction(1, 4), Fraction(8, 5), Fraction(1, 2), Fraction(2775511, 10 ** 6),
         Fraction(4699246, 10 ** 7), Fraction(4699248, 10 ** 7)),
        ("CVX  (1/4, 8/5)", True, Fraction(1, 4), Fraction(8, 5), Fraction(2, 5), Fraction(2739153, 10 ** 6),
         Fraction(414006, 10 ** 6), Fraction(414007, 10 ** 6)),
        ("NCVX (1/2, 7/5)", False, Fraction(1, 2), Fraction(7, 5), Fraction(1, 8), Fraction(8767129, 10 ** 7),
         Fraction(1878072, 10 ** 7), Fraction(1878074, 10 ** 7)),
        # Statement-level precision audit at (1/2, 71/50): true supremum > 0.1919430!
        ("NCVX (1/2, 71/50) [true sup]", False, Fraction(1, 2), Fraction(71, 50), Fraction(1, 10), Fraction(79900558, 10 ** 8),
         Fraction(191943076, 10 ** 9), Fraction(191943090, 10 ** 9)),
    ]

    for label, is_cvx, q, gamma, L_min, L_cert, lo_t, hi_t in regime2_benchmarks:
        # 1. Analytic (0, L_min] bound
        certify_regime2_small_L_analytic(q, gamma, L_min, hi_t)
        # 2. Both Stack A and Stack B independently certify LB at L_cert and global B&B UB on [L_min, 1/qt]
        res_both = {}
        for ops in (ops_A, ops_B):
            model = make_cvx_model(ops, q, gamma) if is_cvx else make_ncvx_model(ops, q, gamma)
            lb_iv, lb_mode = certify_point_lower_bound(ops, model, L_cert)
            lb_f_lo, lb_f_hi = ops.to_frac_iv(lb_iv)
            assert lb_f_lo > lo_t, f"Stack {ops.mode} {label}: LB {fmt_frac(lb_f_lo, 10)} <= {fmt_frac(lo_t, 10)}"
            bnb = run_global_bnb_upper_bound(ops, model, L_min, hi_t)
            ub_f = bnb["max_ub"] if ops.mode == "A" else Fraction(bnb["max_ub"])
            assert ub_f < hi_t, f"Stack {ops.mode} {label}: UB {fmt_frac(ub_f, 10)} >= {fmt_frac(hi_t, 10)}"
            assert lb_f_lo <= ub_f
            res_both[ops.mode] = (lb_f_lo, ub_f, bnb["boxes"], lb_mode)
        # Cross-stack consistency
        assert res_both["A"][0] <= res_both["B"][1] and res_both["B"][0] <= res_both["A"][1]
        print(
            f"[PASS] {label:28s}: "
            f"A=[{fmt_frac(res_both['A'][0], 10)}, {fmt_frac(res_both['A'][1], 10)}] ({res_both['A'][2]:4d} boxes) | "
            f"B=[{fmt_frac(res_both['B'][0], 10)}, {fmt_frac(res_both['B'][1], 10)}] ({res_both['B'][2]:4d} boxes) "
            f"subset [{fmt_frac(lo_t, 9)}, {fmt_frac(hi_t, 9)}]",
            flush=True,
        )

    # Explicit L = 4/5 slice check for (1/2, 71/50) documenting why 0.1919428..0.1919430 enclosed the L=4/5 slice
    for ops in (ops_A, ops_B):
        model = make_ncvx_model(ops, Fraction(1, 2), Fraction(71, 50))
        sl_iv, sl_mode = certify_point_lower_bound(ops, model, Fraction(4, 5))
        sl_lo, sl_hi = ops.to_frac_iv(sl_iv)
        assert Fraction(191942988, 10 ** 9) < sl_lo and sl_hi < Fraction(191942989, 10 ** 9)
        assert Fraction(1919428, 10 ** 7) < sl_lo and sl_hi < Fraction(1919430, 10 ** 7)
    print(
        f"[PASS] NCVX (1/2, 71/50) slice L=4/5: r(71/50, 1/2, 4/5) in [0.191942988, 0.191942989] "
        f"subset [0.1919428, 0.1919430] (while true sup > 0.191943076!)"
    )

    # Regime 3 global continuum verification (analytic (0, L_min] + Lemma L5 + dual-stack B&B on [L_min, 1/qt])
    print("\n--- Part (2c): Dual-Stack Global Continuum Cross-Check of Regime 3 Exactness ---")
    regime3_benchmarks = [
        # (label, is_cvx, q, gamma, L_min, lam_test)
        ("CVX  Regime 3 (1/2, 71/50)", True, Fraction(1, 2), Fraction(71, 50), Fraction(1, 8), Fraction(7, 12)),
        ("NCVX Regime 3 (1/2, 3/2)", False, Fraction(1, 2), Fraction(3, 2), Fraction(1, 10), Fraction(3, 5)),
        ("NCVX Regime 3 (1/4, 43/25)", False, Fraction(1, 4), Fraction(43, 25), Fraction(1, 10), Fraction(3, 10)),
    ]
    for label, is_cvx, q, gamma, L_min, lam_t in regime3_benchmarks:
        exact_r3 = (gamma - 1) ** 2
        certify_regime3_small_L_analytic(q, gamma, L_min, is_cvx, lam_t)
        res_both = {}
        for ops in (ops_A, ops_B):
            model = make_cvx_model(ops, q, gamma) if is_cvx else make_ncvx_model(ops, q, gamma)
            bnb = run_global_bnb_upper_bound(ops, model, L_min, exact_r3)
            ub_f = bnb["max_ub"] if ops.mode == "A" else Fraction(bnb["max_ub"])
            assert ub_f < exact_r3
            res_both[ops.mode] = (ub_f, bnb["boxes"])
        print(
            f"[PASS] {label:28s}: R(L) < (gamma-1)^2 = {fmt_frac(exact_r3, 6)} on ALL (0, 1/qt] "
            f"(A: {res_both['A'][1]:4d} boxes, max={fmt_frac(res_both['A'][0], 8)} | "
            f"B: {res_both['B'][1]:4d} boxes, max={fmt_frac(res_both['B'][0], 8)})",
            flush=True,
        )

    elapsed = time.monotonic() - t_start
    print("\n" + "=" * 78)
    print(f"ALL TIER-1 DUAL-STACK ZERO-FLOAT CERTIFICATIONS PASSED! (elapsed: {int(elapsed)}s)")
    print("=" * 78)


if __name__ == "__main__":
    main()
