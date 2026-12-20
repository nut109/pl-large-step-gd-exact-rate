#!/usr/bin/env python3
"""
Independent Stack B Additive Extension Verifier (code/verify_cross_check_ext.py)
================================================================================
Tier-1 Dual-Stack Zero-Float Computer-Assisted Proof (CAP) — Stack B Extension.

Arithmetic Backend:
  - Pure Python stdlib decimal.Decimal ONLY (85-digit directed-rounding outward
    interval arithmetic ROUND_FLOOR / ROUND_CEILING).
  - ZERO IEEE-754 floats, ZERO math / fractions / numpy / scipy / sympy / mpmath
    imports, AST zero-float self-audit, global default-context traps on
    Inexact, Rounded, InvalidOperation, DivisionByZero, Overflow, Underflow.
  - Post-verified directed-rounding square root (never trusting Context.sqrt()
    rounding direction) and strictly outward-directed console formatting.

Independently certifies ALL L7 / L8 extension claims (exiting non-zero on ANY failure):
  - EXT_B_SUITE_0_SELF_AUDIT:
      AST zero-float audit + global default-context traps + 350-digit exact
      Decimal primitive verification (incl. pi, big rationals, sqrt, atan, asin,
      sin/cos, tan, and outward display formatters).
  - EXT_B_SUITE_1_L7_CONVEX_WITNESSES:
      1. Discrepancy-band convex polygon witness at (q=1/2, gamma=2827/2000)
         strictly beating (827/2000)^2 = 0.17098225 (Lemma 7.2 + 3-stratum Thm 7.3).
      2. Regime 2 ArcPlusRay convex polygon witness at (q=1/2, gamma=28/25)
         strictly beating 0.2016991 (PureArc) and 0.1936 (1D) (Lemma 7.2 +
         6-stratum L7 Part (3) Moreau potential + 1-strong-convexity KKT duality).
      3. Nonconvex polygon witness at (q=1/4, gamma=167/100) strictly beating
         (67/100)^2 = 0.4489 = rho_PL^{cvx}(167/100, 1/4) (all-pairs O(N^2)
         Lemma 7.2 + 3-stratum Theorem 7.4).
  - EXT_B_SUITE_2_L8_UNIVERSAL_CONSTANTS:
      Independent 85-digit outward DInterval enclosures (safeguarded Newton /
      bisection + rigorous IVT sign-change & monotonicity checks) of:
        u*, gamma_NCVX*(0+) = u* - 1, c_NCVX, v_s, gamma_split^{NCVX}(0+),
        alpha*(1/2), gamma_CVX*(1/2), rho_CVX*(1/2),
        alpha*(1/4), gamma_CVX*(1/4), rho_CVX*(1/4),
      PLUS global outward B&B on L in (0, 1/qt] proving
        Phi^{CVX}(gamma_CVX*(q), q) subset [rho_CVX*(q) - 1e-10, rho_CVX*(q) + 1e-10]
      for both q = 1/2 and q = 1/4. The B&B takes the R(L) formula and the test-point lemma
      as transcribed; its premise "chi > 0 on the arc before the test point / the u_d bracket /
      the s* bracket" is certified in-line at every use by an interval sweep
      (chi_positive_prefix; relies only on the Frenet sign relation chi' = -kappa*p, kappa > 0).
  - EXT_B_SUITE_3_L7_L8_ALGEBRA:
      Independent exact integer polynomial & formal power-series verification
      (zero external CAS) + 85-digit DInterval checks of L7 Branch A/B & Part 1-4
      identities, L8 Part 1.3 Step A/B inequalities, L8 Part 2 & Part 3 exact
      identities, and L8 q -> 0+ & q -> 1- symbolic asymptotic series.
"""

import ast
import decimal
from decimal import Decimal
import hashlib
import heapq
import os
import platform
import socket
import subprocess
import sys
import time


# =============================================================================
# 0. STRICT 85-DIGIT DIRECTED-ROUNDING DECIMAL SETUP & SELF-AUDIT
# =============================================================================

PREC = 85

_DEFAULT_CTX = decimal.getcontext()
_DEFAULT_CTX.prec = PREC
_DEFAULT_CTX.Emin = -999999
_DEFAULT_CTX.Emax = 999999
for _sig in (
    decimal.Inexact,
    decimal.Rounded,
    decimal.InvalidOperation,
    decimal.DivisionByZero,
    decimal.Overflow,
    decimal.Underflow,
):
    _DEFAULT_CTX.traps[_sig] = True

CTX_LO = decimal.Context(
    prec=PREC,
    rounding=decimal.ROUND_FLOOR,
    Emin=-999999,
    Emax=999999,
)
CTX_HI = decimal.Context(
    prec=PREC,
    rounding=decimal.ROUND_CEILING,
    Emin=-999999,
    Emax=999999,
)
for _c in (CTX_LO, CTX_HI):
    for _sig in (decimal.InvalidOperation, decimal.DivisionByZero, decimal.Overflow):
        _c.traps[_sig] = True

ZERO_D = Decimal(0)
ONE_D = Decimal(1)
TWO_D = Decimal(2)
NEG_ONE_D = Decimal(-1)

CHECKS_PASSED = 0


def fail(msg: str) -> None:
    print(f"[FAIL] {msg}", file=sys.stderr)
    sys.exit(1)


def check(cond: bool, msg: str) -> None:
    global CHECKS_PASSED
    if not cond:
        fail(msg)
    CHECKS_PASSED += 1


def ast_zero_float_self_audit(script_path: str) -> str:
    with open(script_path, "rb") as f:
        raw = f.read()
    sha256 = hashlib.sha256(raw).hexdigest()
    src = raw.decode("utf-8")
    tree = ast.parse(src, filename=script_path)

    forbidden_imports = {
        "math",
        "cmath",
        "fractions",
        "numpy",
        "scipy",
        "sympy",
        "mpmath",
        "torch",
        "flint",
        "cvxpy",
        "z3",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            fail(f"AST audit violation: float literal {node.value!r} at line {node.lineno}")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "float":
                fail(f"AST audit violation: call to float() at line {node.lineno}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in forbidden_imports:
                    fail(f"AST audit violation: forbidden import {alias.name!r} at line {node.lineno}")
        if isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in forbidden_imports:
                fail(f"AST audit violation: forbidden from-import {node.module!r} at line {node.lineno}")
    return sha256


class DInterval:
    """Closed outward interval [lo, hi] with 85-digit directed-rounding Decimals."""

    __slots__ = ("lo", "hi")

    def __init__(self, lo: Decimal, hi: Decimal) -> None:
        if not (isinstance(lo, Decimal) and isinstance(hi, Decimal)):
            fail(f"DInterval requires Decimal endpoints, got {type(lo)}, {type(hi)}")
        if not (lo.is_finite() and hi.is_finite()):
            fail(f"DInterval non-finite endpoints: [{lo}, {hi}]")
        if lo > hi:
            fail(f"DInterval inverted endpoints: lo={lo} > hi={hi}")
        self.lo = lo
        self.hi = hi

    def width(self) -> Decimal:
        return CTX_HI.subtract(self.hi, self.lo)

    def mid_dec(self) -> Decimal:
        m = CTX_LO.divide(CTX_LO.add(self.lo, self.hi), TWO_D)
        if m < self.lo:
            m = self.lo
        elif m > self.hi:
            m = self.hi
        return m

    def contains_zero(self) -> bool:
        return self.lo <= ZERO_D <= self.hi

    def __repr__(self) -> str:
        return f"[{self.lo}, {self.hi}]"


ZERO_IV = DInterval(ZERO_D, ZERO_D)
ONE_IV = DInterval(ONE_D, ONE_D)
TWO_IV = DInterval(TWO_D, TWO_D)
THREE_IV = DInterval(Decimal(3), Decimal(3))
HALF_IV = DInterval(Decimal("0.5"), Decimal("0.5"))
FOUR_IV = DInterval(Decimal(4), Decimal(4))


def fmt_lo(d: Decimal, places: int = 16) -> str:
    """Outward lower-bound fixed-point decimal string (ROUND_FLOOR, verified <= d)."""
    q = CTX_LO.quantize(d, Decimal("1e-" + str(places)))
    check(q <= d, f"fmt_lo outward violation: {q} > {d}")
    return format(q, "f")


def fmt_hi(d: Decimal, places: int = 16) -> str:
    """Outward upper-bound fixed-point decimal string (ROUND_CEILING, verified >= d)."""
    q = CTX_HI.quantize(d, Decimal("1e-" + str(places)))
    check(q >= d, f"fmt_hi outward violation: {q} < {d}")
    return format(q, "f")


def fmt_iv(iv: DInterval, places: int = 16) -> str:
    """Strictly outward fixed-point interval string '[floor(lo), ceil(hi)]'."""
    return f"[{fmt_lo(iv.lo, places)}, {fmt_hi(iv.hi, places)}]"


def fmt_hi_sci(d: Decimal, sig: int = 6) -> str:
    """Outward upper-bound scientific-notation string (ROUND_CEILING, verified >= d)."""
    ctx = decimal.Context(prec=sig, rounding=decimal.ROUND_CEILING, Emin=-999999, Emax=999999)
    q = ctx.plus(d)
    check(q >= d, f"fmt_hi_sci outward violation: {q} < {d}")
    return str(q)


def _int_to_dec_bounds(n: int) -> tuple[Decimal, Decimal]:
    if not isinstance(n, int):
        fail(f"Expected int, got {type(n)}")
    d = Decimal(n)
    lo = CTX_LO.plus(d)
    hi = CTX_HI.plus(d)
    check(lo <= d <= hi, f"_int_to_dec_bounds failed for {n}")
    return lo, hi


def iv_int(n: int) -> DInterval:
    lo, hi = _int_to_dec_bounds(n)
    return DInterval(lo, hi)


def iv_dec(d: Decimal) -> DInterval:
    lo = CTX_LO.plus(d)
    hi = CTX_HI.plus(d)
    check(lo <= d <= hi, f"iv_dec containment failed for {d}")
    return DInterval(lo, hi)


def iv_str(s: str) -> DInterval:
    return iv_dec(Decimal(s))


def iv_rat(p: int, q: int) -> DInterval:
    check(isinstance(p, int) and isinstance(q, int) and q != 0, f"Bad rational ({p}, {q})")
    if q < 0:
        p, q = -p, -q
    p_lo, p_hi = _int_to_dec_bounds(p)
    q_lo, q_hi = _int_to_dec_bounds(q)
    if p_lo == p_hi and q_lo == q_hi:
        lo = CTX_LO.divide(p_lo, q_lo)
        hi = CTX_HI.divide(p_hi, q_hi)
        return DInterval(lo, hi)
    return iv_div(DInterval(p_lo, p_hi), DInterval(q_lo, q_hi))


def iv_neg(a: DInterval) -> DInterval:
    return DInterval(a.hi.copy_negate(), a.lo.copy_negate())


def iv_abs(a: DInterval) -> DInterval:
    if a.lo >= ZERO_D:
        return a
    if a.hi <= ZERO_D:
        return iv_neg(a)
    return DInterval(ZERO_D, max(a.lo.copy_negate(), a.hi))


def iv_add(a: DInterval, b: DInterval) -> DInterval:
    return DInterval(CTX_LO.add(a.lo, b.lo), CTX_HI.add(a.hi, b.hi))


def iv_sub(a: DInterval, b: DInterval) -> DInterval:
    return DInterval(CTX_LO.subtract(a.lo, b.hi), CTX_HI.subtract(a.hi, b.lo))


def iv_mul(a: DInterval, b: DInterval) -> DInterval:
    alo, ahi, blo, bhi = a.lo, a.hi, b.lo, b.hi
    lo = min(
        CTX_LO.multiply(alo, blo),
        CTX_LO.multiply(alo, bhi),
        CTX_LO.multiply(ahi, blo),
        CTX_LO.multiply(ahi, bhi),
    )
    hi = max(
        CTX_HI.multiply(alo, blo),
        CTX_HI.multiply(alo, bhi),
        CTX_HI.multiply(ahi, blo),
        CTX_HI.multiply(ahi, bhi),
    )
    return DInterval(lo, hi)


def iv_div(a: DInterval, b: DInterval) -> DInterval:
    check(b.lo > ZERO_D or b.hi < ZERO_D, f"iv_div by interval containing zero: {b}")
    alo, ahi, blo, bhi = a.lo, a.hi, b.lo, b.hi
    lo = min(
        CTX_LO.divide(alo, blo),
        CTX_LO.divide(alo, bhi),
        CTX_LO.divide(ahi, blo),
        CTX_LO.divide(ahi, bhi),
    )
    hi = max(
        CTX_HI.divide(alo, blo),
        CTX_HI.divide(alo, bhi),
        CTX_HI.divide(ahi, blo),
        CTX_HI.divide(ahi, bhi),
    )
    return DInterval(lo, hi)


def iv_sqr(a: DInterval) -> DInterval:
    if a.lo >= ZERO_D:
        return DInterval(CTX_LO.multiply(a.lo, a.lo), CTX_HI.multiply(a.hi, a.hi))
    if a.hi <= ZERO_D:
        return DInterval(CTX_LO.multiply(a.hi, a.hi), CTX_HI.multiply(a.lo, a.lo))
    return DInterval(
        ZERO_D,
        max(CTX_HI.multiply(a.lo, a.lo), CTX_HI.multiply(a.hi, a.hi)),
    )


def iv_pow_int(a: DInterval, n: int) -> DInterval:
    check(n >= 0, f"Negative power {n}")
    if n == 0:
        return ONE_IV
    if n == 1:
        return a
    if n == 2:
        return iv_sqr(a)
    if n % 2 == 0:
        return iv_pow_int(iv_sqr(a), n // 2)

    def _pow_point_lo(x: Decimal, k: int) -> Decimal:
        if x >= ZERO_D:
            res = ONE_D
            base = x
            e = k
            while e > 0:
                if e & 1:
                    res = CTX_LO.multiply(res, base)
                e >>= 1
                if e:
                    base = CTX_LO.multiply(base, base)
            return res
        return _pow_point_hi(x.copy_negate(), k).copy_negate()

    def _pow_point_hi(x: Decimal, k: int) -> Decimal:
        if x >= ZERO_D:
            res = ONE_D
            base = x
            e = k
            while e > 0:
                if e & 1:
                    res = CTX_HI.multiply(res, base)
                e >>= 1
                if e:
                    base = CTX_HI.multiply(base, base)
            return res
        return _pow_point_lo(x.copy_negate(), k).copy_negate()

    return DInterval(_pow_point_lo(a.lo, n), _pow_point_hi(a.hi, n))


def iv_hull(a: DInterval, b: DInterval) -> DInterval:
    return DInterval(min(a.lo, b.lo), max(a.hi, b.hi))


def iv_intersect(a: DInterval, b: DInterval) -> DInterval:
    lo = max(a.lo, b.lo)
    hi = min(a.hi, b.hi)
    check(lo <= hi, f"Empty intersection of {a} and {b}")
    return DInterval(lo, hi)


def d_sqrt_lo(a: Decimal) -> Decimal:
    """Post-verified directed-rounding lower bound on sqrt(a) for a >= 0."""
    check(a >= ZERO_D, f"d_sqrt_lo negative input: {a}")
    if a == ZERO_D:
        return ZERO_D
    r = CTX_LO.sqrt(a)
    steps = 0
    while CTX_HI.multiply(r, r) > a:
        r = CTX_LO.next_minus(r)
        steps += 1
        check(steps <= 10, f"d_sqrt_lo did not converge for {a}")
    if r < ZERO_D:
        r = ZERO_D
    check(CTX_HI.multiply(r, r) <= a, f"d_sqrt_lo verification failed for {a}")
    return r


def d_sqrt_hi(a: Decimal) -> Decimal:
    """Post-verified directed-rounding upper bound on sqrt(a) for a >= 0."""
    check(a >= ZERO_D, f"d_sqrt_hi negative input: {a}")
    if a == ZERO_D:
        return ZERO_D
    r = CTX_HI.sqrt(a)
    steps = 0
    while CTX_LO.multiply(r, r) < a:
        r = CTX_HI.next_plus(r)
        steps += 1
        check(steps <= 10, f"d_sqrt_hi did not converge for {a}")
    check(CTX_LO.multiply(r, r) >= a, f"d_sqrt_hi verification failed for {a}")
    return r


def iv_sqrt(a: DInterval) -> DInterval:
    check(a.lo >= ZERO_D, f"iv_sqrt domain violation: {a}")
    return DInterval(d_sqrt_lo(a.lo), d_sqrt_hi(a.hi))


def iv_sqrt_clamped0(a: DInterval) -> DInterval:
    check(a.hi >= ZERO_D, f"iv_sqrt_clamped0 entirely negative: {a}")
    lo = a.lo if a.lo > ZERO_D else ZERO_D
    return DInterval(d_sqrt_lo(lo), d_sqrt_hi(a.hi))


# -----------------------------------------------------------------------------
# Rigorous 85-digit Transcendentals (atan, pi, asin, sin, cos, tan)
# -----------------------------------------------------------------------------

_ATAN_HALVINGS = 4
_ATAN_K = 21
_SIN_COS_K = 33
_THIN_TOL = Decimal("1e-65")

_INT_DECS = [Decimal(i) for i in range(4 * _ATAN_K + 10)]
_SC_C_DEN = [Decimal(1)] + [Decimal((2 * m - 1) * (2 * m)) for m in range(1, _SIN_COS_K + 2)]
_SC_S_DEN = [Decimal(1)] + [Decimal((2 * m) * (2 * m + 1)) for m in range(1, _SIN_COS_K + 2)]
_SCALE_ATAN = Decimal(1 << _ATAN_HALVINGS)


def _atan_point_01(x: Decimal) -> DInterval:
    check(ZERO_D <= x <= ONE_D, f"_atan_point_01 out of range: {x}")
    if x == ZERO_D:
        return ZERO_IV
    t_lo = x
    t_hi = x
    for _ in range(_ATAN_HALVINGS):
        den_hi = CTX_HI.add(ONE_D, d_sqrt_hi(CTX_HI.add(ONE_D, CTX_HI.multiply(t_lo, t_lo))))
        t_lo = CTX_LO.divide(t_lo, den_hi)
        den_lo = CTX_LO.add(ONE_D, d_sqrt_lo(CTX_LO.add(ONE_D, CTX_LO.multiply(t_hi, t_hi))))
        t_hi = CTX_HI.divide(t_hi, den_lo)

    t2_lo = CTX_LO.multiply(t_lo, t_lo)
    t2_hi = CTX_HI.multiply(t_hi, t_hi)
    p_lo = t_lo
    p_hi = t_hi
    s_lo = ZERO_D
    s_hi = ZERO_D
    for m in range(2 * _ATAN_K):
        d = _INT_DECS[2 * m + 1]
        tm_lo = CTX_LO.divide(p_lo, d)
        tm_hi = CTX_HI.divide(p_hi, d)
        if (m & 1) == 0:
            s_lo = CTX_LO.add(s_lo, tm_lo)
            s_hi = CTX_HI.add(s_hi, tm_hi)
        else:
            s_lo = CTX_LO.subtract(s_lo, tm_hi)
            s_hi = CTX_HI.subtract(s_hi, tm_lo)
        p_lo = CTX_LO.multiply(p_lo, t2_lo)
        p_hi = CTX_HI.multiply(p_hi, t2_hi)

    rem_hi = CTX_HI.divide(p_hi, _INT_DECS[4 * _ATAN_K + 1])
    s_hi = CTX_HI.add(s_hi, rem_hi)
    return DInterval(CTX_LO.multiply(_SCALE_ATAN, s_lo), CTX_HI.multiply(_SCALE_ATAN, s_hi))


def _compute_pi() -> DInterval:
    iv_1_5 = iv_rat(1, 5)
    iv_1_239 = iv_rat(1, 239)
    a5 = DInterval(_atan_point_01(iv_1_5.lo).lo, _atan_point_01(iv_1_5.hi).hi)
    a239 = DInterval(_atan_point_01(iv_1_239.lo).lo, _atan_point_01(iv_1_239.hi).hi)
    return iv_sub(iv_mul(iv_int(16), a5), iv_mul(iv_int(4), a239))


PI_IV = _compute_pi()
PI_HALF_IV = iv_div(PI_IV, TWO_IV)
PI_QUARTER_IV = iv_div(PI_IV, FOUR_IV)
TWO_PI_IV = iv_mul(TWO_IV, PI_IV)


def _atan_point(x: Decimal) -> DInterval:
    if x < ZERO_D:
        return iv_neg(_atan_point(x.copy_negate()))
    if x == ZERO_D:
        return ZERO_IV
    if x <= ONE_D:
        return _atan_point_01(x)
    inv = iv_div(ONE_IV, DInterval(x, x))
    check(inv.hi <= ONE_D, f"1/x > 1 for x={x}")
    atan_inv = DInterval(_atan_point_01(inv.lo).lo, _atan_point_01(inv.hi).hi)
    return iv_sub(PI_HALF_IV, atan_inv)


def iv_atan(a: DInterval) -> DInterval:
    if a.lo == a.hi:
        return _atan_point(a.lo)
    w = a.width()
    if w <= _THIN_TOL:
        r0 = _atan_point(a.lo)
        return DInterval(r0.lo, CTX_HI.add(r0.hi, w))
    return DInterval(_atan_point(a.lo).lo, _atan_point(a.hi).hi)


_ASIN_SPLIT = Decimal("0.7")


def _asin_point(x: Decimal) -> DInterval:
    check(NEG_ONE_D <= x <= ONE_D, f"_asin_point out of range: {x}")
    if x < ZERO_D:
        return iv_neg(_asin_point(x.copy_negate()))
    if x == ZERO_D:
        return ZERO_IV
    if x == ONE_D:
        return PI_HALF_IV
    one_m_x = DInterval(CTX_LO.subtract(ONE_D, x), CTX_HI.subtract(ONE_D, x))
    one_p_x = DInterval(CTX_LO.add(ONE_D, x), CTX_HI.add(ONE_D, x))
    rad = iv_sqrt(iv_mul(one_m_x, one_p_x))
    x_iv = DInterval(x, x)
    if x <= _ASIN_SPLIT:
        return iv_atan(iv_div(x_iv, rad))
    return iv_sub(PI_HALF_IV, iv_atan(iv_div(rad, x_iv)))


def iv_asin(a: DInterval) -> DInterval:
    check(a.lo >= NEG_ONE_D and a.hi <= ONE_D, f"iv_asin domain violation: {a}")
    if a.lo == a.hi:
        return _asin_point(a.lo)
    return DInterval(_asin_point(a.lo).lo, _asin_point(a.hi).hi)


def _clamp_unit(iv: DInterval) -> DInterval:
    lo = iv.lo if iv.lo > NEG_ONE_D else NEG_ONE_D
    hi = iv.hi if iv.hi < ONE_D else ONE_D
    check(lo <= hi, f"_clamp_unit empty for {iv}")
    return DInterval(lo, hi)


def _sin_cos_nonneg_r(r_lo: Decimal, r_hi: Decimal) -> tuple[DInterval, DInterval]:
    r2_lo = CTX_LO.multiply(r_lo, r_lo)
    r2_hi = CTX_HI.multiply(r_hi, r_hi)
    cos_lo, cos_hi = ONE_D, ONE_D
    sin_lo, sin_hi = r_lo, r_hi
    c_lo, c_hi = ONE_D, ONE_D
    s_lo, s_hi = r_lo, r_hi
    for m in range(1, _SIN_COS_K):
        dc = _SC_C_DEN[m]
        ds = _SC_S_DEN[m]
        c_lo = CTX_LO.divide(CTX_LO.multiply(c_lo, r2_lo), dc)
        c_hi = CTX_HI.divide(CTX_HI.multiply(c_hi, r2_hi), dc)
        s_lo = CTX_LO.divide(CTX_LO.multiply(s_lo, r2_lo), ds)
        s_hi = CTX_HI.divide(CTX_HI.multiply(s_hi, r2_hi), ds)
        if (m & 1) == 0:
            cos_lo = CTX_LO.add(cos_lo, c_lo)
            cos_hi = CTX_HI.add(cos_hi, c_hi)
            sin_lo = CTX_LO.add(sin_lo, s_lo)
            sin_hi = CTX_HI.add(sin_hi, s_hi)
        else:
            cos_lo = CTX_LO.subtract(cos_lo, c_hi)
            cos_hi = CTX_HI.subtract(cos_hi, c_lo)
            sin_lo = CTX_LO.subtract(sin_lo, s_hi)
            sin_hi = CTX_HI.subtract(sin_hi, s_lo)
    rem_c = CTX_HI.divide(CTX_HI.multiply(c_hi, r2_hi), _SC_C_DEN[_SIN_COS_K])
    rem_s = CTX_HI.divide(CTX_HI.multiply(s_hi, r2_hi), _SC_S_DEN[_SIN_COS_K])
    cos_r = _clamp_unit(DInterval(CTX_LO.subtract(cos_lo, rem_c), CTX_HI.add(cos_hi, rem_c)))
    sin_r = _clamp_unit(DInterval(CTX_LO.subtract(sin_lo, rem_s), CTX_HI.add(sin_hi, rem_s)))
    return sin_r, cos_r


def _sin_cos_point(x: Decimal) -> tuple[DInterval, DInterval]:
    q_iv = iv_div(DInterval(x, x), PI_HALF_IV)
    q_mid = q_iv.mid_dec()
    k = int(CTX_LO.to_integral_value(CTX_LO.add(q_mid, Decimal("0.5"))))
    r_iv = iv_sub(DInterval(x, x), iv_mul(iv_int(k), PI_HALF_IV))
    r_abs = max(r_iv.lo.copy_abs(), r_iv.hi.copy_abs())
    check(r_abs <= Decimal("0.85"), f"_sin_cos_point range reduction too wide: |r|={r_abs}")

    if r_iv.lo >= ZERO_D:
        sin_r, cos_r = _sin_cos_nonneg_r(r_iv.lo, r_iv.hi)
    elif r_iv.hi <= ZERO_D:
        sin_p, cos_r = _sin_cos_nonneg_r(r_iv.hi.copy_negate(), r_iv.lo.copy_negate())
        sin_r = iv_neg(sin_p)
    else:
        sp1, cp1 = _sin_cos_nonneg_r(ZERO_D, r_iv.hi)
        sp2, cp2 = _sin_cos_nonneg_r(ZERO_D, r_iv.lo.copy_negate())
        sin_r = iv_hull(sp1, iv_neg(sp2))
        cos_r = iv_hull(cp1, cp2)

    quad = k & 3
    if quad == 0:
        return sin_r, cos_r
    if quad == 1:
        return cos_r, iv_neg(sin_r)
    if quad == 2:
        return iv_neg(sin_r), iv_neg(cos_r)
    return iv_neg(cos_r), sin_r


def _interval_contains_int(iv: DInterval) -> bool:
    u_ceil = int(CTX_HI.to_integral_value(iv.lo))
    v_floor = int(CTX_LO.to_integral_value(iv.hi))
    return u_ceil <= v_floor


def iv_sin_cos(a: DInterval) -> tuple[DInterval, DInterval]:
    w = a.width()
    if w >= TWO_PI_IV.lo:
        unit = DInterval(NEG_ONE_D, ONE_D)
        return unit, unit
    sa, ca = _sin_cos_point(a.lo)
    if a.lo == a.hi:
        return sa, ca
    if w <= _THIN_TOL:
        s_iv = _clamp_unit(DInterval(CTX_LO.subtract(sa.lo, w), CTX_HI.add(sa.hi, w)))
        c_iv = _clamp_unit(DInterval(CTX_LO.subtract(ca.lo, w), CTX_HI.add(ca.hi, w)))
        return s_iv, c_iv
    sb, cb = _sin_cos_point(a.hi)
    s_lo = min(sa.lo, sb.lo)
    s_hi = max(sa.hi, sb.hi)
    c_lo = min(ca.lo, cb.lo)
    c_hi = max(ca.hi, cb.hi)

    a_over_pi = iv_div(a, PI_IV)
    if _interval_contains_int(iv_div(iv_sub(a_over_pi, HALF_IV), TWO_IV)):
        s_hi = ONE_D
    if _interval_contains_int(iv_div(iv_add(a_over_pi, HALF_IV), TWO_IV)):
        s_lo = NEG_ONE_D
    if _interval_contains_int(iv_div(a, TWO_PI_IV)):
        c_hi = ONE_D
    if _interval_contains_int(iv_div(iv_sub(a_over_pi, ONE_IV), TWO_IV)):
        c_lo = NEG_ONE_D

    return DInterval(s_lo, s_hi), DInterval(c_lo, c_hi)


def _tan_point(x: Decimal) -> DInterval:
    check(PI_HALF_IV.lo.copy_negate() < x < PI_HALF_IV.lo, f"_tan_point outside (-pi/2, pi/2): {x}")
    s, c = _sin_cos_point(x)
    check(c.lo > ZERO_D, f"_tan_point cos <= 0 at {x}: {c}")
    return iv_div(s, c)


def iv_tan(a: DInterval) -> DInterval:
    """Strictly monotone outward enclosure of tan(a) on (-pi/2, pi/2)."""
    check(PI_HALF_IV.lo.copy_negate() < a.lo and a.hi < PI_HALF_IV.lo, f"iv_tan domain violation: {a}")
    if a.lo == a.hi:
        return _tan_point(a.lo)
    return DInterval(_tan_point(a.lo).lo, _tan_point(a.hi).hi)


# =============================================================================
# SUITE 0: EXT_B_SUITE_0_SELF_AUDIT
# =============================================================================

def run_ext_b_suite_0_self_audit(script_path: str) -> str:
    print("--- [EXT_B_SUITE_0_SELF_AUDIT] AST Zero-Float Audit, Traps, & 350-Digit Primitive Audit ---")
    sha256 = ast_zero_float_self_audit(script_path)

    # Confirm global default-context traps are active
    for sig in (
        decimal.Inexact,
        decimal.Rounded,
        decimal.InvalidOperation,
        decimal.DivisionByZero,
        decimal.Overflow,
        decimal.Underflow,
    ):
        check(decimal.getcontext().traps[sig], f"Default Decimal trap {sig} not enabled")

    trapped = False
    try:
        _ = ONE_D / Decimal(3)
    except (decimal.Inexact, decimal.Rounded):
        trapped = True
    check(trapped, "Default Decimal context Inexact/Rounded trap NOT active!")

    # Verify pi to 80 digits
    pi_ref_lo = Decimal("3.14159265358979323846264338327950288419716939937510582097494459230781640628620899")
    pi_ref_hi = Decimal("3.14159265358979323846264338327950288419716939937510582097494459230781640628620900")
    check(PI_IV.lo <= pi_ref_hi and PI_IV.hi >= pi_ref_lo, f"PI_IV mismatch: {PI_IV}")
    check(PI_IV.width() < Decimal("1e-80"), f"PI_IV too wide: {PI_IV.width()}")

    # 350-digit exact Decimal verification context for rationals and post-verified sqrt
    v_ctx = decimal.Context(prec=350)
    big_p = 10**145 + 7
    big_q = 3 * 10**145 + 11
    r_iv = iv_rat(big_p, big_q)
    check(v_ctx.multiply(r_iv.lo, Decimal(big_q)) <= Decimal(big_p), "350-digit big_rat lo unsound")
    check(v_ctx.multiply(r_iv.hi, Decimal(big_q)) >= Decimal(big_p), "350-digit big_rat hi unsound")

    for val in (
        Decimal(0),
        Decimal(1),
        Decimal(2),
        Decimal(3),
        Decimal(4),
        Decimal(13),
        Decimal("0.99999999999999999999999999999999999999999999999999"),
        Decimal("1e-60"),
    ):
        s = iv_sqrt(DInterval(val, val))
        check(v_ctx.multiply(s.lo, s.lo) <= val <= v_ctx.multiply(s.hi, s.hi), f"350-digit sqrt unsound at {val}")

    # Verify atan, asin, sin, cos, tan identities
    at1 = iv_atan(ONE_IV)
    check(at1.lo <= PI_QUARTER_IV.hi and PI_QUARTER_IV.lo <= at1.hi, "atan(1) != pi/4")
    as_half = iv_asin(HALF_IV)
    pi6 = iv_div(PI_IV, iv_int(6))
    check(as_half.lo <= pi6.hi and pi6.lo <= as_half.hi, "asin(1/2) != pi/6")
    t_pi4 = iv_tan(PI_QUARTER_IV)
    check(t_pi4.lo <= ONE_D <= t_pi4.hi, f"tan(pi/4) does not contain 1: {t_pi4}")
    t_pi6_sq = iv_sqr(iv_tan(pi6))
    third = iv_rat(1, 3)
    check(t_pi6_sq.lo <= third.hi and third.lo <= t_pi6_sq.hi, f"tan(pi/6)^2 != 1/3: {t_pi6_sq}")
    x_test = DInterval(Decimal("0.4"), Decimal("0.4"))
    at_tan = iv_atan(iv_tan(x_test))
    check(at_tan.lo <= x_test.lo and x_test.hi <= at_tan.hi, f"atan(tan(0.4)) mismatch: {at_tan}")

    # Verify outward display formatters
    for iv_fmt in (PI_IV, iv_rat(-1, 3), iv_rat(2, 7)):
        s_lo = fmt_lo(iv_fmt.lo, 16)
        s_hi = fmt_hi(iv_fmt.hi, 16)
        check(Decimal(s_lo) <= iv_fmt.lo and iv_fmt.hi <= Decimal(s_hi), f"Outward fmt violation on {iv_fmt}")
    check(Decimal(fmt_hi_sci(PI_IV.width())) >= PI_IV.width(), "Outward fmt_hi_sci violation")

    print(
        f"  [PASS] EXT_B_SUITE_0_SELF_AUDIT: AST zero-float (0 floats, 0 ext libs), "
        f"traps active, 350-digit primitive audit (PI width<={fmt_hi_sci(PI_IV.width())})."
    )
    return sha256


# =============================================================================
# SHARED GEOMETRY & CONTINUUM ENGINE (L2/L4/L7/L8)
# =============================================================================

_G_SPLIT = Decimal("0.7")


def _G_point(u: Decimal, sqrt_aq: DInterval) -> DInterval:
    check(ZERO_D <= u <= ONE_D, f"_G_point out of range: {u}")
    if u == ZERO_D:
        return ZERO_IV
    if u == ONE_D:
        return iv_sub(iv_div(PI_HALF_IV, sqrt_aq), PI_HALF_IV)
    one_m_u = DInterval(CTX_LO.subtract(ONE_D, u), CTX_HI.subtract(ONE_D, u))
    one_p_u = DInterval(CTX_LO.add(ONE_D, u), CTX_HI.add(ONE_D, u))
    rad = iv_sqrt(iv_mul(one_m_u, one_p_u))
    u_iv = DInterval(u, u)
    if u <= _G_SPLIT:
        t1 = iv_div(iv_asin(u_iv), sqrt_aq)
        t2 = iv_atan(iv_div(iv_mul(sqrt_aq, u_iv), rad))
        return iv_sub(t1, t2)
    t1 = iv_div(iv_sub(PI_HALF_IV, iv_atan(iv_div(rad, u_iv))), sqrt_aq)
    t2 = iv_sub(PI_HALF_IV, iv_atan(iv_div(rad, iv_mul(sqrt_aq, u_iv))))
    return iv_sub(t1, t2)


def _G_iv(u_iv: DInterval, sqrt_aq: DInterval, aq: DInterval | None = None) -> DInterval:
    lo = u_iv.lo if u_iv.lo >= ZERO_D else ZERO_D
    hi = u_iv.hi if u_iv.hi <= ONE_D else ONE_D
    check(lo <= hi, f"_G_iv invalid clamped interval: {u_iv}")
    if lo == hi:
        return _G_point(lo, sqrt_aq)
    w = CTX_HI.subtract(hi, lo)
    if aq is not None and w <= _THIN_TOL:
        g0 = _G_point(lo, sqrt_aq)
        lip = CTX_HI.divide(ONE_D, CTX_LO.multiply(TWO_D, aq.lo))
        return DInterval(g0.lo, CTX_HI.add(g0.hi, CTX_HI.multiply(lip, w)))
    return DInterval(_G_point(lo, sqrt_aq).lo, _G_point(hi, sqrt_aq).hi)


def _J_point(u: Decimal) -> DInterval:
    check(ZERO_D <= u <= ONE_D, f"_J_point out of range: {u}")
    if u == ZERO_D:
        return ZERO_IV
    if u == ONE_D:
        return iv_mul(HALF_IV, PI_HALF_IV)
    one_m_u = DInterval(CTX_LO.subtract(ONE_D, u), CTX_HI.subtract(ONE_D, u))
    one_p_u = DInterval(CTX_LO.add(ONE_D, u), CTX_HI.add(ONE_D, u))
    rad = iv_sqrt(iv_mul(one_m_u, one_p_u))
    u_iv = DInterval(u, u)
    return iv_mul(HALF_IV, iv_add(iv_asin(u_iv), iv_mul(u_iv, rad)))


def _J_iv(u_iv: DInterval) -> DInterval:
    lo = u_iv.lo if u_iv.lo >= ZERO_D else ZERO_D
    hi = u_iv.hi if u_iv.hi <= ONE_D else ONE_D
    check(lo <= hi, f"_J_iv invalid: {u_iv}")
    return DInterval(_J_point(lo).lo, _J_point(hi).hi)


def p_ncvx_iv(gamma: DInterval, q: DInterval) -> DInterval:
    op = iv_add(ONE_IV, q)
    om = iv_sub(ONE_IV, q)
    return iv_sub(iv_sub(iv_mul(op, iv_sqr(gamma)), iv_mul(op, gamma)), iv_mul(TWO_IV, om))


def p_cvx_iv(gamma: DInterval, q: DInterval) -> DInterval:
    om = iv_sub(ONE_IV, q)
    c1 = iv_sub(ONE_IV, iv_mul(TWO_IV, q))
    return iv_sub(iv_add(iv_mul(q, iv_sqr(gamma)), iv_mul(c1, gamma)), iv_mul(TWO_IV, om))


def gamma_crit_cvx_iv(q: DInterval) -> DInterval:
    def _pt(q_d: Decimal) -> DInterval:
        qd = DInterval(q_d, q_d)
        om = iv_sub(ONE_IV, qd)
        disc = iv_add(ONE_IV, iv_mul(FOUR_IV, iv_mul(qd, om)))
        return iv_add(ONE_IV, iv_div(iv_mul(TWO_IV, om), iv_add(ONE_IV, iv_sqrt(disc))))

    return DInterval(_pt(q.hi).lo, _pt(q.lo).hi)


def gamma_crit_ncvx_iv(q: DInterval) -> DInterval:
    def _pt(q_d: Decimal) -> DInterval:
        qd = DInterval(q_d, q_d)
        num = iv_sub(iv_int(9), iv_mul(iv_int(7), qd))
        den = iv_add(ONE_IV, qd)
        return iv_div(iv_add(ONE_IV, iv_sqrt(iv_div(num, den))), TWO_IV)

    return DInterval(_pt(q.hi).lo, _pt(q.lo).hi)


class ProblemParams:
    """Exact 85-digit parameters supporting both exact rational and DInterval gamma."""

    def __init__(self, q_num: int, q_den: int, gamma_iv: DInterval, mode: str) -> None:
        check(mode in ("ncvx", "cvx"), f"Invalid mode: {mode}")
        self.q_num = q_num
        self.q_den = q_den
        self.mode = mode
        self.q = iv_rat(q_num, q_den)
        self.qt = iv_rat(q_num, q_den - q_num)
        self.half_qt = iv_mul(HALF_IV, self.qt)
        self.qt_coef = iv_mul(self.qt, iv_add(self.qt, HALF_IV))
        self.aq = iv_rat(2 * q_num, q_den + q_num)
        self.sqrt_aq = iv_sqrt(self.aq)
        self.gamma = gamma_iv
        self.gm1 = iv_sub(self.gamma, ONE_IV)
        self.x1x = iv_neg(self.gm1)
        self.L_max_iv = iv_rat(q_den - q_num, q_num)
        check(self.L_max_iv.lo == self.L_max_iv.hi, "Expecting exact 1/qt for q in {1/2, 1/4}")
        self.L_max = self.L_max_iv.lo
        # Cache of in-line 'chi > 0 on (0, s_cert] x [L_lo, L_hi]' certificates (see chi_positive_prefix):
        # (L_lo, L_hi) -> (s_cert, stuck)
        self.chi_cert: dict[tuple[Decimal, Decimal], tuple[Decimal, bool]] = {}


def _eval_u_tau_L(s_iv: DInterval, L_iv: DInterval, P: ProblemParams) -> DInterval:
    def _u_pt(s_d: Decimal, L_d: Decimal) -> DInterval:
        if s_d >= L_d:
            return ZERO_IV
        tau = DInterval(CTX_LO.subtract(L_d, s_d), CTX_HI.subtract(L_d, s_d))
        L_p = DInterval(L_d, L_d)
        A = iv_add(ONE_IV, iv_mul(P.half_qt, iv_sqr(L_p)))
        val2 = iv_div(iv_mul(P.qt_coef, iv_sqr(tau)), A)
        if val2.hi > ONE_D:
            val2 = DInterval(val2.lo if val2.lo <= ONE_D else ONE_D, ONE_D)
        return iv_sqrt_clamped0(val2)

    u_lo = _u_pt(s_iv.hi, L_iv.lo).lo
    u_hi = _u_pt(s_iv.lo, L_iv.hi).hi
    if u_lo > ONE_D:
        u_lo = ONE_D
    if u_hi > ONE_D:
        u_hi = ONE_D
    return DInterval(u_lo, u_hi)


def eval_curve_state(
    s_iv: DInterval,
    L_iv: DInterval,
    P: ProblemParams,
    need_derivs: bool = True,
    cached_G_uL: DInterval | None = None,
    cached_J_qtL: DInterval | None = None,
) -> dict[str, DInterval]:
    check(s_iv.lo >= ZERO_D and s_iv.hi <= L_iv.lo, f"s_iv={s_iv} outside [0, L_iv.lo={L_iv.lo}]")
    tau = iv_sub(L_iv, s_iv)
    f0 = iv_add(HALF_IV, iv_mul(P.half_qt, iv_sqr(L_iv)))

    if P.mode == "ncvx":
        def _Rbar_pt(s_d: Decimal, L_d: Decimal) -> DInterval:
            sd = DInterval(s_d, s_d)
            Ld = DInterval(L_d, L_d)
            arg = iv_add(ONE_IV, iv_mul(P.half_qt, iv_mul(sd, iv_sub(iv_mul(TWO_IV, Ld), sd))))
            return iv_mul(TWO_IV, iv_sqrt(arg))

        if s_iv.lo == s_iv.hi and L_iv.lo == L_iv.hi:
            Rbar = _Rbar_pt(s_iv.lo, L_iv.lo)
        else:
            Rbar = DInterval(_Rbar_pt(s_iv.lo, L_iv.lo).lo, _Rbar_pt(s_iv.hi, L_iv.hi).hi)
        Rp = iv_div(iv_mul(TWO_IV, iv_mul(P.qt, tau)), Rbar)
        Rp = DInterval(Rp.lo if Rp.lo >= ZERO_D else ZERO_D, Rp.hi if Rp.hi <= ONE_D else ONE_D)

        qtL = iv_mul(P.qt, L_iv)
        one_m_qtL = iv_sub(ONE_IV, qtL)
        if one_m_qtL.lo < ZERO_D:
            one_m_qtL = DInterval(ZERO_D, max(ZERO_D, one_m_qtL.hi))
        one_m_qtL2 = iv_mul(one_m_qtL, iv_add(ONE_IV, qtL))
        if s_iv.lo == s_iv.hi and L_iv.lo == L_iv.hi:
            s2Ls = iv_mul(s_iv, iv_sub(iv_mul(TWO_IV, L_iv), s_iv))
        else:
            s2Ls_lo = iv_mul(
                DInterval(s_iv.lo, s_iv.lo),
                iv_sub(iv_mul(TWO_IV, DInterval(L_iv.lo, L_iv.lo)), DInterval(s_iv.lo, s_iv.lo)),
            ).lo
            s2Ls_hi = iv_mul(
                DInterval(s_iv.hi, s_iv.hi),
                iv_sub(iv_mul(TWO_IV, DInterval(L_iv.hi, L_iv.hi)), DInterval(s_iv.hi, s_iv.hi)),
            ).hi
            s2Ls = DInterval(s2Ls_lo, s2Ls_hi)
        one_m_Rp2 = iv_div(iv_mul(FOUR_IV, iv_add(one_m_qtL2, iv_mul(P.qt_coef, s2Ls))), iv_sqr(Rbar))
        sqrt_1mRp2 = iv_sqrt_clamped0(one_m_Rp2)

        G_uL = cached_G_uL if cached_G_uL is not None else _G_iv(_eval_u_tau_L(ZERO_IV, L_iv, P), P.sqrt_aq, P.aq)
        u_tau = _eval_u_tau_L(s_iv, L_iv, P)
        alpha = iv_sub(G_uL, _G_iv(u_tau, P.sqrt_aq, P.aq))
        if alpha.lo < ZERO_D:
            alpha = DInterval(ZERO_D, max(ZERO_D, alpha.hi))
        Theta = iv_sub(alpha, iv_asin(Rp))

        sin_a, cos_a = iv_sin_cos(alpha)
        zx = iv_sub(TWO_IV, iv_mul(Rbar, cos_a))
        zy = iv_mul(Rbar, sin_a)
        Tx = iv_add(iv_neg(iv_mul(Rp, cos_a)), iv_mul(sqrt_1mRp2, sin_a))
        Ty = iv_add(iv_mul(Rp, sin_a), iv_mul(sqrt_1mRp2, cos_a))
        sigma_max = iv_mul(Rbar, sqrt_1mRp2)
        kappa = iv_div(iv_add(iv_mul(TWO_IV, P.qt), ONE_IV), sigma_max) if sigma_max.lo > ZERO_D else None

        if need_derivs:
            A_iv = iv_add(ONE_IV, iv_mul(P.half_qt, iv_sqr(L_iv)))
            dR_dL = iv_div(iv_mul(TWO_IV, iv_mul(P.qt, s_iv)), Rbar)
            t_a1 = iv_div(iv_sqrt_clamped0(one_m_qtL2), iv_mul(TWO_IV, A_iv))
            t_a2 = iv_div(
                iv_mul(iv_add(ONE_IV, iv_mul(P.half_qt, iv_mul(L_iv, s_iv))), sqrt_1mRp2),
                iv_mul(A_iv, Rbar),
            )
            da_dL = iv_sub(t_a1, t_a2)
            dzx_dL = iv_add(iv_neg(iv_mul(dR_dL, cos_a)), iv_mul(iv_mul(Rbar, sin_a), da_dL))
            dzy_dL = iv_add(iv_mul(dR_dL, sin_a), iv_mul(iv_mul(Rbar, cos_a), da_dL))
    else:
        if s_iv.lo == s_iv.hi and L_iv.lo == L_iv.hi:
            s2Ls = iv_mul(s_iv, iv_sub(iv_mul(TWO_IV, L_iv), s_iv))
        else:
            s2Ls_lo = iv_mul(
                DInterval(s_iv.lo, s_iv.lo),
                iv_sub(iv_mul(TWO_IV, DInterval(L_iv.lo, L_iv.lo)), DInterval(s_iv.lo, s_iv.lo)),
            ).lo
            s2Ls_hi = iv_mul(
                DInterval(s_iv.hi, s_iv.hi),
                iv_sub(iv_mul(TWO_IV, DInterval(L_iv.hi, L_iv.hi)), DInterval(s_iv.hi, s_iv.hi)),
            ).hi
            s2Ls = DInterval(s2Ls_lo, s2Ls_hi)
        zx = iv_neg(iv_mul(P.half_qt, s2Ls))

        qtL = iv_mul(P.qt, L_iv)
        qt_tau = iv_mul(P.qt, tau)
        J_qtL = cached_J_qtL if cached_J_qtL is not None else _J_iv(qtL)
        zy = iv_div(iv_sub(J_qtL, _J_iv(qt_tau)), P.qt)

        Tx = iv_neg(qt_tau)
        one_m_qtt = iv_sub(ONE_IV, qt_tau)
        if one_m_qtt.lo < ZERO_D:
            one_m_qtt = DInterval(ZERO_D, max(ZERO_D, one_m_qtt.hi))
        Ty = iv_sqrt_clamped0(iv_mul(one_m_qtt, iv_add(ONE_IV, qt_tau)))
        Theta = iv_sub(s_iv, L_iv)
        kappa = iv_div(P.qt, Ty) if Ty.lo > ZERO_D else None

        if need_derivs:
            one_m_qtL = iv_sub(ONE_IV, qtL)
            if one_m_qtL.lo < ZERO_D:
                one_m_qtL = DInterval(ZERO_D, max(ZERO_D, one_m_qtL.hi))
            sqrt_1m_qtL2 = iv_sqrt_clamped0(iv_mul(one_m_qtL, iv_add(ONE_IV, qtL)))
            dzx_dL = iv_neg(iv_mul(P.qt, s_iv))
            dzy_dL = iv_sub(sqrt_1m_qtL2, Ty)

    dx = iv_sub(zx, P.x1x)
    dy = zy
    chi = iv_sub(iv_mul(dx, Ty), iv_mul(dy, Tx))
    p = iv_add(iv_mul(dx, Tx), iv_mul(dy, Ty))
    dist2 = iv_add(iv_sqr(dx), iv_sqr(dy))
    E_curve = iv_add(iv_mul(P.half_qt, iv_sqr(tau)), iv_mul(HALF_IV, dist2))
    Ep_curve = iv_sub(p, iv_mul(P.qt, tau))
    R_curve = iv_div(E_curve, f0)
    D_ray = iv_add(p, tau)
    E_ray = iv_mul(iv_mul(HALF_IV, P.q), iv_sqr(D_ray))
    R_ray = iv_div(E_ray, f0)

    out: dict[str, DInterval] = {
        "zx": zx,
        "zy": zy,
        "Tx": Tx,
        "Ty": Ty,
        "Theta": Theta,
        "chi": chi,
        "p": p,
        "E_curve": E_curve,
        "Ep_curve": Ep_curve,
        "R_curve": R_curve,
        "E_ray": E_ray,
        "R_ray": R_ray,
    }
    if kappa is not None:
        out["kappa"] = kappa
    if need_derivs:
        df0 = iv_mul(P.qt, L_iv)
        f0_sq = iv_sqr(f0)
        dE_dL = iv_add(iv_mul(P.qt, tau), iv_add(iv_mul(dx, dzx_dL), iv_mul(dy, dzy_dL)))
        out["dR_curve_dL"] = iv_div(iv_sub(iv_mul(dE_dL, f0), iv_mul(E_curve, df0)), f0_sq)
        dD_dL = iv_add(ONE_IV, iv_add(iv_mul(dzx_dL, Tx), iv_mul(dzy_dL, Ty)))
        dE_ray_dL = iv_mul(P.q, iv_mul(D_ray, dD_dL))
        out["dR_ray_dL"] = iv_div(iv_sub(iv_mul(dE_ray_dL, f0), iv_mul(E_ray, df0)), f0_sq)
    return out


def _closed_form_s_cut(L_d: Decimal, P: ProblemParams) -> DInterval:
    L_iv = DInterval(L_d, L_d)
    A = iv_add(ONE_IV, iv_mul(P.half_qt, iv_sqr(L_iv)))
    c_iv = iv_sqrt(iv_div(P.qt_coef, A))
    uL = _eval_u_tau_L(ZERO_IV, L_iv, P)
    qtL = iv_mul(P.qt, L_iv)
    if qtL.hi > ONE_D:
        qtL = DInterval(qtL.lo if qtL.lo <= ONE_D else ONE_D, ONE_D)
    phi = iv_sub(iv_asin(uL), iv_mul(P.sqrt_aq, iv_asin(qtL)))
    sin_phi, _ = iv_sin_cos(phi)
    sc = iv_sub(L_iv, iv_div(sin_phi, c_iv))
    pad = Decimal("1e-30")
    lo = max(ZERO_D, CTX_LO.subtract(sc.lo, pad))
    hi = min(L_d, CTX_HI.add(sc.hi, pad))
    return DInterval(lo, hi)


# -----------------------------------------------------------------------------
# In-line certificate of the premise "chi > 0 on (0, s_end] x L_iv" (no detachment before s_end)
# -----------------------------------------------------------------------------

_CHI_SWEEP_MAX_DEPTH = 40    # a piece is never narrower than (swept length) / 2^40
_CHI_SWEEP_MAX_EVALS = 4096  # hard budget of interval curve evaluations per sweep
# "certified": certificate requests answered True (of which "reused" needed no new piece because a cached
# certified prefix on a containing L-box already covered them); "failed": requests answered False (the caller
# then falls back to another test point); "pieces": accepted pieces over all sweeps.
CHI_CERT_STATS = {"certified": 0, "reused": 0, "failed": 0, "pieces": 0}


def _chi_stats_delta(before: dict[str, int]) -> str:
    """PASS-line summary of the chi > 0 certificates issued since the snapshot `before`."""
    d = {k: CHI_CERT_STATS[k] - before[k] for k in CHI_CERT_STATS}
    return (f"chi>0 premise certified on {d['certified']} sweep{'' if d['certified'] == 1 else 's'} "
            f"({d['reused']} via cached prefix, {d['failed']} fallback{'' if d['failed'] == 1 else 's'})")


def _chi_p_closed_form_at_0(L_iv: DInterval, P: ProblemParams) -> tuple[DInterval, DInterval]:
    """
    Closed forms at s = 0 (both modes): z(0) = (0, 0) and T(0) = (-qt*L, sqrt(1 - qt^2 L^2)), hence
      chi(0; L) = (gamma - 1) * sqrt(1 - qt^2 L^2) >= 0   and   p(0; L) = -(gamma - 1) * qt * L.
    (NCVX: R_bar(0) = 2, alpha_bar(0) = 0, R_bar'(0) = qt*L; CVX: read off Tx = -qt*tau, Ty directly.)
    Requires L_iv.hi <= 1/qt (checked by the caller).
    """
    qtL = iv_mul(P.qt, L_iv)
    one_m_qtL = iv_sub(ONE_IV, qtL)
    if one_m_qtL.lo < ZERO_D:
        one_m_qtL = DInterval(ZERO_D, max(ZERO_D, one_m_qtL.hi))
    chi0 = iv_mul(P.gm1, iv_sqrt_clamped0(iv_mul(one_m_qtL, iv_add(ONE_IV, qtL))))
    p0 = iv_neg(iv_mul(P.gm1, qtL))
    return chi0, p0


def chi_positive_prefix(s_end: Decimal, L_iv: DInterval, P: ProblemParams) -> Decimal:
    """
    Returns s_cert in [0, s_end] such that, rigorously,
        chi(s; L) > 0  and  Theta(s; L) < 0   for ALL s in (0, s_cert] and ALL L in L_iv
    (for every gamma in P.gamma), i.e. (0, s_cert] lies on the pre-cut arc strictly before the first
    detachment point u_d(L) (the first zero of chi). s_cert == s_end iff the whole range is certified.

    This machine-checks the premise that was previously imported from the analytic lemma "chi has a
    single sign change on the pre-cut arc":
      (1) a test point s0 gives R(L) <= h(s0; L)/f0(L) only if s0 <= u_d(L);
      (2) a bracket chi(u_lo) > 0 > chi(u_hi) holds the FIRST zero of chi only if chi > 0 on (0, u_lo];
      (3) a bracketed root [s_lo, s_hi] of h' is the arc minimiser only if chi > 0 on (0, s_hi]
          (then h'' = 1 + qt + kappa*chi > 0 on [0, s_hi], so the root is unique and precedes detachment).

    Method: sweep [0, s_end] from left to right with adaptive bisection, keeping the invariant
    "chi(a; L) >= 0 for all L in L_iv" at the current left endpoint a. At a = 0 it holds by the closed
    form chi(0; L) = (gamma - 1)*sqrt(1 - qt^2 L^2) >= 0 (gamma > 1, L <= 1/qt), which is also compared
    against the interval evaluator at s = 0. A piece I = [a, b] is accepted iff the interval evaluation on
    I x L_iv gives Theta.hi < 0 (the piece is pre-cut) and one of
      (i)   chi(I x L_iv).lo > 0;
      (ii)  p(I x L_iv).hi < 0    [chi' = -kappa*p > 0 on the piece: chi(s) > chi(a) >= 0 for s in (a, b]];
      (iii) p(I x L_iv).lo >= 0 and chi({b} x L_iv).lo > 0   [chi' <= 0: chi(s) >= chi(b) > 0 on the piece].
    After an accepted piece the invariant holds at b with chi(b; L) > 0. Otherwise the piece is bisected
    (left half first); when the depth / evaluation budget is exhausted the sweep stops and the prefix
    certified so far is returned (NOT certified beyond it).

    Dependency: rules (ii)/(iii) use only the sign of chi' = <z - x1, N'> = -kappa*p, i.e. the Frenet
    relation N' = -kappa*T of the unit-speed curve with kappa > 0 (NCVX: kappa = (2*qt + 1)/(R_bar *
    sqrt(1 - R_bar'^2)); CVX: kappa = qt/T_y; both manifestly positive). The Frenet relations are derived
    symbolically from the curve definition in a separate script (code/derive_identities.py), not here.
    Rule (i) alone cannot work near s = 0 at L = 1/qt, where chi(0) = 0; rule (ii) covers that end
    (chi is continuous on [0, b] and C^1 on (0, b], which suffices although kappa -> infinity there).

    Certified prefixes are cached per L-box on P and reused: a certificate on an L-box holds on every
    sub-box and for every smaller s_end, and a sweep on a sub-box resumes from the cached prefix.
    """
    if s_end <= ZERO_D:
        return ZERO_D
    # Standing assumptions of the closed form at s = 0 and of the evaluator's domain.
    if not (P.gm1.lo > ZERO_D and ZERO_D < L_iv.lo and L_iv.hi <= P.L_max and s_end <= L_iv.lo):
        return ZERO_D

    key = (L_iv.lo, L_iv.hi)
    a0 = ZERO_D
    for (c_lo, c_hi), ent in P.chi_cert.items():
        if c_lo <= L_iv.lo and L_iv.hi <= c_hi and ent[0] > a0:
            a0 = ent[0]
    if a0 >= s_end:
        return s_end
    own = P.chi_cert.get(key)
    if own is not None and own[1] and own[0] >= a0:
        # An earlier sweep on this very L-box already got stuck at own[0] = a0: do not repeat it.
        return a0

    is_pt = L_iv.lo == L_iv.hi
    G_uL = _G_iv(_eval_u_tau_L(ZERO_IV, L_iv, P), P.sqrt_aq, P.aq) if P.mode == "ncvx" else None
    J_qtL = _J_iv(iv_mul(P.qt, L_iv)) if P.mode == "cvx" else None

    def _ev(a: Decimal, b: Decimal) -> dict[str, DInterval]:
        return eval_curve_state(DInterval(a, b), L_iv, P, need_derivs=False, cached_G_uL=G_uL, cached_J_qtL=J_qtL)

    if a0 == ZERO_D:
        # Base of the invariant: chi(0; L) >= 0 by the closed form; cross-check the closed forms against the
        # evaluator's own formulas at s = 0 (two enclosures of the same number must intersect).
        chi0, p0 = _chi_p_closed_form_at_0(L_iv, P)
        st0 = _ev(ZERO_D, ZERO_D)
        check(chi0.lo >= ZERO_D, f"closed-form chi(0) < 0 on L={L_iv}: {chi0}")
        check(st0["chi"].lo <= chi0.hi and chi0.lo <= st0["chi"].hi,
              f"chi(0) closed form {chi0} disagrees with evaluator {st0['chi']} on L={L_iv}")
        check(st0["p"].lo <= p0.hi and p0.lo <= st0["p"].hi,
              f"p(0) closed form {p0} disagrees with evaluator {st0['p']} on L={L_iv}")
        if is_pt:
            check(st0["zx"].contains_zero() and st0["zy"].contains_zero(), f"z(0) != 0 at L={L_iv}")

    s_cert = a0
    stuck = False
    evals = 0
    pieces = 0
    stack: list[tuple[Decimal, Decimal, int]] = [(a0, s_end, 0)]
    while stack:
        a, b, depth = stack.pop()
        st = _ev(a, b)
        evals += 1
        ok = False
        if st["Theta"].hi < ZERO_D:
            if st["chi"].lo > ZERO_D:
                ok = True  # rule (i)
            elif st["p"].hi < ZERO_D:
                ok = True  # rule (ii): chi increasing on the piece, chi(a) >= 0 by the invariant
            elif st["p"].lo >= ZERO_D:
                evals += 1
                ok = _ev(b, b)["chi"].lo > ZERO_D  # rule (iii): chi non-increasing on the piece, chi(b) > 0
        if ok:
            # LIFO order (left half pushed last) => pieces are accepted strictly left to right.
            check(a == s_cert, f"chi sweep order violated: a={a}, s_cert={s_cert}")
            s_cert = b
            pieces += 1
            continue
        m = CTX_LO.divide(CTX_LO.add(a, b), TWO_D)
        if depth >= _CHI_SWEEP_MAX_DEPTH or evals >= _CHI_SWEEP_MAX_EVALS or not (a < m < b):
            stuck = True
            break
        stack.append((m, b, depth + 1))
        stack.append((a, m, depth + 1))

    CHI_CERT_STATS["pieces"] += pieces
    check(stuck or s_cert == s_end, f"chi sweep ended at {s_cert} != s_end={s_end} without getting stuck")
    P.chi_cert[key] = (s_cert, stuck)
    return s_cert


def certify_chi_positive_upto(s_end: Decimal, L_iv: DInterval, P: ProblemParams) -> bool:
    """
    True iff chi(s; L) > 0 (and Theta(s; L) < 0) is rigorously certified for all s in (0, s_end] and all
    L in L_iv (see chi_positive_prefix). False means NOT certified: the caller must not use s_end.
    """
    if s_end <= ZERO_D:
        return True
    n_pieces = CHI_CERT_STATS["pieces"]
    ok = chi_positive_prefix(s_end, L_iv, P) >= s_end
    if ok:
        CHI_CERT_STATS["certified"] += 1
        if CHI_CERT_STATS["pieces"] == n_pieces:
            CHI_CERT_STATS["reused"] += 1
    else:
        CHI_CERT_STATS["failed"] += 1
    return ok


def eval_point_exact(
    L_d: Decimal,
    P: ProblemParams,
    tol: Decimal = Decimal("1e-24"),
    cache: dict[Decimal, dict] | None = None,
) -> dict:
    if cache is not None and L_d in cache:
        return cache[L_d]
    L_iv = DInterval(L_d, L_d)
    G_uL = _G_iv(_eval_u_tau_L(ZERO_IV, L_iv, P), P.sqrt_aq, P.aq) if P.mode == "ncvx" else None
    J_qtL = _J_iv(iv_mul(P.qt, L_iv)) if P.mode == "cvx" else None

    def _eval_s(s_d: Decimal) -> dict[str, DInterval]:
        return eval_curve_state(
            DInterval(s_d, s_d), L_iv, P, need_derivs=False, cached_G_uL=G_uL, cached_J_qtL=J_qtL
        )

    if P.mode == "ncvx":
        sc_iv = _closed_form_s_cut(L_d, P)
        s_cut_lo, s_cut_hi = sc_iv.lo, sc_iv.hi
        check(
            _eval_s(s_cut_lo)["Theta"].hi < ZERO_D and _eval_s(s_cut_hi)["Theta"].lo > ZERO_D,
            f"Closed-form s_cut verification failed at L={L_d}",
        )
    else:
        s_cut_lo = CTX_LO.subtract(L_d, Decimal("1e-35"))
        if s_cut_lo <= ZERO_D:
            s_cut_lo = CTX_LO.divide(L_d, TWO_D)
        s_cut_hi = L_d

    chi_at_cut = _eval_s(s_cut_lo)["chi"]
    has_ud = False
    u_iv = None
    if chi_at_cut.hi < ZERO_D:
        lo_u = CTX_LO.divide(s_cut_lo, Decimal(64))
        st_lo = _eval_s(lo_u)
        while st_lo["chi"].lo <= ZERO_D:
            lo_u = CTX_LO.divide(lo_u, Decimal(8))
            check(lo_u > Decimal("1e-60"), f"Failed to find positive chi near 0 at L={L_d}")
            st_lo = _eval_s(lo_u)
        hi_u = s_cut_lo
        x_cur = CTX_LO.divide(CTX_LO.add(lo_u, hi_u), TWO_D)
        for _ in range(80):
            if CTX_HI.subtract(hi_u, lo_u) <= tol:
                break
            st_c = _eval_s(x_cur)
            ch = st_c["chi"]
            if ch.lo > ZERO_D:
                lo_u = x_cur
            elif ch.hi < ZERO_D:
                hi_u = x_cur
            else:
                break
            span = CTX_HI.subtract(hi_u, lo_u)
            if span <= tol:
                break
            used_newton = False
            if "kappa" in st_c and st_c["p"].lo > ZERO_D:
                f_mid = ch.mid_dec()
                fp_mid = iv_neg(iv_mul(st_c["kappa"], st_c["p"])).mid_dec()
                if fp_mid < ZERO_D:
                    step = CTX_LO.divide(f_mid, fp_mid)
                    cand = CTX_LO.subtract(x_cur, step)
                    if step.copy_abs() <= CTX_LO.divide(tol, Decimal(4)):
                        b_lo = max(lo_u, CTX_LO.subtract(cand, CTX_LO.divide(tol, Decimal(3))))
                        b_hi = min(hi_u, CTX_HI.add(cand, CTX_LO.divide(tol, Decimal(3))))
                        if b_lo < b_hi:
                            if _eval_s(b_lo)["chi"].lo > ZERO_D and _eval_s(b_hi)["chi"].hi < ZERO_D:
                                lo_u, hi_u = b_lo, b_hi
                                break
                    margin = CTX_LO.multiply(span, Decimal("0.05"))
                    if CTX_HI.add(lo_u, margin) < cand < CTX_LO.subtract(hi_u, margin):
                        x_cur = cand
                        used_newton = True
            if not used_newton:
                x_cur = CTX_LO.divide(CTX_LO.add(lo_u, hi_u), TWO_D)
                if x_cur <= lo_u or x_cur >= hi_u:
                    break
        u_iv = DInterval(lo_u, hi_u)
        st_lo = _eval_s(lo_u)
        st_hi = _eval_s(hi_u)
        check(
            st_lo["chi"].lo > ZERO_D and st_hi["chi"].hi < ZERO_D and st_hi["Theta"].hi < ZERO_D,
            f"u_d bracket failed at L={L_d}",
        )
        # The bracket holds the FIRST zero u_d of chi only if chi > 0 on (0, lo_u]: certified in-line.
        check(
            certify_chi_positive_upto(lo_u, L_iv, P),
            f"chi > 0 on (0, u_lo={lo_u}] NOT certified at L={L_d}: [u_lo, u_hi] may miss the first zero of chi",
        )
        has_ud = True

    if has_ud and u_iv is not None:
        st_u = eval_curve_state(u_iv, L_iv, P, need_derivs=False, cached_G_uL=G_uL, cached_J_qtL=J_qtL)
        if st_u["Ep_curve"].hi <= ZERO_D:
            s_star_iv = iv_div(iv_sub(iv_add(iv_mul(P.qt, L_iv), u_iv), st_u["p"]), iv_add(ONE_IV, P.qt))
            res = {
                "regime": "ray",
                "R": st_u["R_ray"],
                "E": st_u["E_ray"],
                "u0": u_iv,
                "s_star": s_star_iv,
                "s_cut": DInterval(s_cut_lo, s_cut_hi),
            }
            if cache is not None:
                cache[L_d] = res
            return res

    u_upper = u_iv.lo if (has_ud and u_iv is not None) else s_cut_lo
    st_up = _eval_s(u_upper)
    if has_ud and u_iv is not None and st_up["Ep_curve"].lo <= ZERO_D:
        st_u = eval_curve_state(u_iv, L_iv, P, need_derivs=False, cached_G_uL=G_uL, cached_J_qtL=J_qtL)
        res = {
            "regime": "transition",
            "R": iv_hull(st_u["R_curve"], st_u["R_ray"]),
            "E": iv_hull(st_u["E_curve"], st_u["E_ray"]),
            "u0": u_iv,
            "s_star": u_iv,
            "s_cut": DInterval(s_cut_lo, s_cut_hi),
        }
        if cache is not None:
            cache[L_d] = res
        return res

    check(st_up["Ep_curve"].lo > ZERO_D, f"Ep_curve(u_upper) not positive at L={L_d}: {st_up['Ep_curve']}")
    lo_s = ZERO_D
    hi_s = u_upper
    x_cur = CTX_LO.divide(hi_s, TWO_D)
    for _ in range(80):
        if CTX_HI.subtract(hi_s, lo_s) <= tol:
            break
        st_c = _eval_s(x_cur)
        ep = st_c["Ep_curve"]
        if ep.hi < ZERO_D:
            lo_s = x_cur
        elif ep.lo > ZERO_D:
            hi_s = x_cur
        else:
            break
        span = CTX_HI.subtract(hi_s, lo_s)
        if span <= tol:
            break
        used_newton = False
        if "kappa" in st_c:
            f_mid = ep.mid_dec()
            fp_mid = iv_add(iv_add(ONE_IV, P.qt), iv_mul(st_c["kappa"], st_c["chi"])).mid_dec()
            if fp_mid > ZERO_D:
                step = CTX_LO.divide(f_mid, fp_mid)
                cand = CTX_LO.subtract(x_cur, step)
                if step.copy_abs() <= CTX_LO.divide(tol, Decimal(4)):
                    b_lo = max(lo_s, CTX_LO.subtract(cand, CTX_LO.divide(tol, Decimal(3))))
                    b_hi = min(hi_s, CTX_HI.add(cand, CTX_LO.divide(tol, Decimal(3))))
                    if b_lo < b_hi:
                        if _eval_s(b_lo)["Ep_curve"].hi < ZERO_D and _eval_s(b_hi)["Ep_curve"].lo > ZERO_D:
                            lo_s, hi_s = b_lo, b_hi
                            break
                margin = CTX_LO.multiply(span, Decimal("0.05"))
                if CTX_HI.add(lo_s, margin) < cand < CTX_LO.subtract(hi_s, margin):
                    x_cur = cand
                    used_newton = True
        if not used_newton:
            x_cur = CTX_LO.divide(CTX_LO.add(lo_s, hi_s), TWO_D)
            if x_cur <= lo_s or x_cur >= hi_s:
                break

    s_iv = DInterval(lo_s, hi_s)
    st_sl = _eval_s(lo_s)
    st_sh = _eval_s(hi_s)
    check(st_sl["Ep_curve"].hi < ZERO_D and st_sh["Ep_curve"].lo > ZERO_D, f"s* bracket failed at L={L_d}")
    check(st_sh["chi"].lo > ZERO_D and st_sh["Theta"].hi < ZERO_D, f"s* pre-cut check failed at L={L_d}")
    # [lo_s, hi_s] holds the arc minimiser only if chi > 0 on (0, hi_s] (h strictly convex on [0, hi_s], so the
    # root of h' is unique and no detachment precedes it): certified in-line.
    check(
        certify_chi_positive_upto(hi_s, L_iv, P),
        f"chi > 0 on (0, s*_hi={hi_s}] NOT certified at L={L_d}: the arc branch is not justified",
    )
    st_s = eval_curve_state(s_iv, L_iv, P, need_derivs=False, cached_G_uL=G_uL, cached_J_qtL=J_qtL)
    res = {
        "regime": "arc",
        "R": st_s["R_curve"],
        "E": st_s["E_curve"],
        "u0": s_iv,
        "s_star": s_iv,
        "s_cut": DInterval(s_cut_lo, s_cut_hi),
    }
    if cache is not None:
        cache[L_d] = res
    return res


def _arc_box_upper(s0_d: Decimal, L_iv: DInterval, L_m: Decimal, P: ProblemParams) -> Decimal | None:
    """
    Upper bound on sup_{L in L_iv} R(L) via a fixed test point s0 < min(u_d(L), s_cut(L)). For s0 > 0 the
    guard is certified in-line (chi > 0 and Theta < 0 on (0, s0] x L_iv, see chi_positive_prefix), not
    inferred from the signs at the single point s0. Returns None if the guard fails on L_iv.
    """
    if s0_d < ZERO_D or s0_d >= L_iv.lo:
        return None
    s0_iv = DInterval(s0_d, s0_d)
    st_box = eval_curve_state(s0_iv, L_iv, P)
    if s0_d > ZERO_D:
        if not (st_box["Theta"].hi < ZERO_D and st_box["chi"].lo > ZERO_D):
            return None
        # R(L) <= h(s0; L)/f0(L) needs s0 <= u_d(L) for every L in the box, i.e. chi > 0 on (0, s0] x L_iv.
        # Certified in-line; if the certificate fails this test point is NOT used (the caller tries another).
        if not certify_chi_positive_upto(s0_d, L_iv, P):
            return None
    dR = st_box["dR_curve_dL"]
    if dR.lo >= ZERO_D:
        return eval_curve_state(s0_iv, DInterval(L_iv.hi, L_iv.hi), P)["R_curve"].hi
    if dR.hi <= ZERO_D:
        return eval_curve_state(s0_iv, DInterval(L_iv.lo, L_iv.lo), P)["R_curve"].hi
    st_mid = eval_curve_state(s0_iv, DInterval(L_m, L_m), P)
    off = DInterval(CTX_LO.subtract(L_iv.lo, L_m), CTX_HI.subtract(L_iv.hi, L_m))
    mvt = iv_add(st_mid["R_curve"], iv_mul(dR, off))
    return min(mvt.hi, st_box["R_curve"].hi)


def _ray_box_upper(
    u_hint: DInterval,
    L_iv: DInterval,
    L_m: Decimal,
    R_mid: DInterval,
    P: ProblemParams,
    pt_cache: dict[Decimal, dict],
) -> Decimal | None:
    """
    Upper bound on sup_{L in L_iv} R(L) via the ray-regime envelope derivative. Guards on the whole box:
    chi(u_lo) > 0 > chi(u_hi), Theta(u_hi) < 0, chi > 0 on (0, u_lo] x L_iv (in-line certificate: the bracket
    holds the FIRST zero of chi), h' <= 0 and p > 0 on [u_lo, u_hi] x L_iv (ray regime; unique C^1 zero).
    """
    pt_a = eval_point_exact(L_iv.lo, P, tol=Decimal("1e-18"), cache=pt_cache)
    pt_b = eval_point_exact(L_iv.hi, P, tol=Decimal("1e-18"), cache=pt_cache)
    if pt_a["regime"] != "ray" or pt_b["regime"] != "ray":
        return None
    u_min = min(pt_a["u0"].lo, pt_b["u0"].lo, u_hint.lo)
    u_max = max(pt_a["u0"].hi, pt_b["u0"].hi, u_hint.hi)
    L_w = L_iv.width()
    u_span = CTX_HI.subtract(u_max, u_min)
    base_pad = max(u_span, L_w, Decimal("1e-16"))

    u_iv: DInterval | None = None
    for mult in (Decimal("0.25"), ONE_D, Decimal(3), Decimal(8), Decimal(25)):
        pad = CTX_HI.multiply(base_pad, mult)
        u_lo = CTX_LO.subtract(u_min, pad)
        u_hi = CTX_HI.add(u_max, pad)
        if not (ZERO_D < u_lo < u_hi < L_iv.lo):
            continue
        st_lo = eval_curve_state(DInterval(u_lo, u_lo), L_iv, P, need_derivs=False)
        if st_lo["chi"].lo <= ZERO_D:
            continue
        st_hi = eval_curve_state(DInterval(u_hi, u_hi), L_iv, P, need_derivs=False)
        if not (st_hi["Theta"].hi < ZERO_D and st_hi["chi"].hi < ZERO_D):
            continue
        # [u_lo, u_hi] holds the FIRST zero u_d(L) of chi for every L in the box only if chi > 0 on
        # (0, u_lo] x L_iv: certified in-line (a failed certificate rejects this bracket).
        if certify_chi_positive_upto(u_lo, L_iv, P):
            u_iv = DInterval(u_lo, u_hi)
            break
    if u_iv is None:
        return None

    st_box = eval_curve_state(u_iv, L_iv, P, need_derivs=True)
    if st_box["Ep_curve"].hi > ZERO_D:
        return None
    # p > 0 on [u_lo, u_hi] x L_iv: chi' = -kappa*p < 0, so chi is strictly decreasing in s on the bracket, its
    # zero u_d(L) is unique there and (implicit function theorem) C^1 in L, as the envelope derivative needs.
    if st_box["p"].lo <= ZERO_D:
        return None

    dR = st_box["dR_ray_dL"]
    if dR.lo >= ZERO_D:
        return pt_b["R"].hi
    if dR.hi <= ZERO_D:
        return pt_a["R"].hi
    off = DInterval(CTX_LO.subtract(L_iv.lo, L_m), CTX_HI.subtract(L_iv.hi, L_m))
    mvt = iv_add(R_mid, iv_mul(dR, off))
    return min(mvt.hi, st_box["R_ray"].hi)


def eval_box_sound(L_iv: DInterval, P: ProblemParams, pt_cache: dict[Decimal, dict]) -> tuple[Decimal, Decimal]:
    L_m = L_iv.mid_dec()
    pt_m = eval_point_exact(L_m, P, tol=Decimal("1e-20"), cache=pt_cache)
    lb = pt_m["R"].lo
    ub: Decimal | None = None

    if pt_m["regime"] == "ray":
        ub = _ray_box_upper(pt_m["u0"], L_iv, L_m, pt_m["R"], P, pt_cache)
        if ub is None:
            cand = min(pt_m["u0"].lo, CTX_LO.multiply(L_iv.lo, Decimal("0.999")))
            for scale in (Decimal("0.99"), Decimal("0.95"), Decimal("0.8"), Decimal("0.5"), ZERO_D):
                s0 = CTX_LO.multiply(cand, scale)
                ub = _arc_box_upper(s0, L_iv, L_m, P)
                if ub is not None:
                    break
    else:
        cand = min(pt_m["s_star"].mid_dec(), CTX_LO.multiply(L_iv.lo, Decimal("0.999")))
        for scale in (ONE_D, Decimal("0.995"), Decimal("0.95"), Decimal("0.8"), Decimal("0.5"), ZERO_D):
            s0 = CTX_LO.multiply(cand, scale)
            ub = _arc_box_upper(s0, L_iv, L_m, P)
            if ub is not None:
                break

    if ub is None:
        ub = _arc_box_upper(ZERO_D, L_iv, L_m, P)
        check(ub is not None, f"Fallback s0=0 failed on {L_iv}")
    check(lb <= ub, f"Box soundness bug on {L_iv}: lb={lb} > ub={ub}")
    return lb, ub


# =============================================================================
# SUITE 1: EXT_B_SUITE_1_L7_CONVEX_WITNESSES
# =============================================================================

def _cross_iv(ax: DInterval, ay: DInterval, bx: DInterval, by: DInterval) -> DInterval:
    return iv_sub(iv_mul(ax, by), iv_mul(ay, bx))


def _quantize_dec(d: Decimal, q_unit: Decimal) -> Decimal:
    return CTX_LO.quantize(d, q_unit)


def certify_strict_convex_polygon_lemma72(verts: list[tuple[Decimal, Decimal]], label: str) -> None:
    """All-pairs O(N^2) Lemma 7.2 strict convexity certificate: (v_{k+1}-v_k) x (v_j-v_k) < 0."""
    n = len(verts)
    check(n >= 3, f"{label}: N < 3")
    check(verts[0][0] == ZERO_D and verts[0][1] == ZERO_D, f"{label}: v_0 != (0,0)")

    # Exact integer scaling fast path when all vertices lie in (10^{-12} Z)^2 (zero rounding, zero floats)
    scale_d = Decimal("1000000000000")
    iverts: list[tuple[int, int]] = []
    exact_int_ok = True
    for xk, yk in verts:
        sx = CTX_LO.multiply(xk, scale_d)
        sy = CTX_LO.multiply(yk, scale_d)
        if sx != CTX_HI.multiply(xk, scale_d) or sy != CTX_HI.multiply(yk, scale_d):
            exact_int_ok = False
            break
        ix = int(CTX_LO.to_integral_value(sx))
        iy = int(CTX_LO.to_integral_value(sy))
        if Decimal(ix) != sx or Decimal(iy) != sy:
            exact_int_ok = False
            break
        iverts.append((ix, iy))

    if exact_int_ok:
        for k in range(n):
            xk, yk = iverts[k]
            k_next = (k + 1) % n
            xk1, yk1 = iverts[k_next]
            dx = xk1 - xk
            dy = yk1 - yk
            for j in range(n):
                if j == k or j == k_next:
                    continue
                xj, yj = iverts[j]
                cp = dx * (yj - yk) - dy * (xj - xk)
                check(cp < 0, f"{label}: Lemma 7.2 exact-int failed at edge k={k}, vertex j={j}: cross={cp}")
        return

    for k in range(n):
        xk, yk = verts[k]
        xk1, yk1 = verts[(k + 1) % n]
        dx = DInterval(CTX_LO.subtract(xk1, xk), CTX_HI.subtract(xk1, xk))
        dy = DInterval(CTX_LO.subtract(yk1, yk), CTX_HI.subtract(yk1, yk))
        k_next = (k + 1) % n
        for j in range(n):
            if j == k or j == k_next:
                continue
            xj, yj = verts[j]
            rx = DInterval(CTX_LO.subtract(xj, xk), CTX_HI.subtract(xj, xk))
            ry = DInterval(CTX_LO.subtract(yj, yk), CTX_HI.subtract(yj, yk))
            cp = _cross_iv(dx, dy, rx, ry)
            check(cp.hi < ZERO_D, f"{label}: Lemma 7.2 failed at edge k={k}, vertex j={j}: cross={cp}")


def _certify_dist_sq_to_polygon_lb_ub(
    verts: list[tuple[Decimal, Decimal]],
    y1x: DInterval,
    y1y: DInterval,
    label: str,
) -> DInterval:
    n = len(verts)
    best_ub = None
    best_lb = ZERO_D

    for k in range(n):
        xk, yk = verts[k]
        xk1, yk1 = verts[(k + 1) % n]
        vx = iv_dec(xk)
        vy = iv_dec(yk)
        dx = DInterval(CTX_LO.subtract(xk1, xk), CTX_HI.subtract(xk1, xk))
        dy = DInterval(CTX_LO.subtract(yk1, yk), CTX_HI.subtract(yk1, yk))
        dn2 = iv_add(iv_sqr(dx), iv_sqr(dy))
        num = iv_add(iv_mul(iv_sub(y1x, vx), dx), iv_mul(iv_sub(y1y, vy), dy))
        t_raw = iv_div(num, dn2).mid_dec()
        if t_raw < ZERO_D:
            t_d = ZERO_D
        elif t_raw > ONE_D:
            t_d = ONE_D
        else:
            t_d = t_raw
        t_iv = iv_dec(t_d)
        px = iv_add(vx, iv_mul(t_iv, dx))
        py = iv_add(vy, iv_mul(t_iv, dy))
        d2 = iv_add(iv_sqr(iv_sub(y1x, px)), iv_sqr(iv_sub(y1y, py)))
        if best_ub is None or d2.hi < best_ub:
            best_ub = d2.hi

        sep = iv_add(iv_mul(iv_neg(dy), iv_sub(y1x, vx)), iv_mul(dx, iv_sub(y1y, vy)))
        if sep.lo > ZERO_D:
            lb_edge = iv_div(iv_sqr(sep), dn2).lo
            if lb_edge > best_lb:
                best_lb = lb_edge

    for k in range(n):
        vx = iv_dec(verts[k][0])
        vy = iv_dec(verts[k][1])
        nx = iv_sub(y1x, vx)
        ny = iv_sub(y1y, vy)
        valid_vert = True
        for j in range(n):
            if j == k:
                continue
            rx = iv_sub(iv_dec(verts[j][0]), vx)
            ry = iv_sub(iv_dec(verts[j][1]), vy)
            dot = iv_add(iv_mul(nx, rx), iv_mul(ny, ry))
            if dot.hi > ZERO_D:
                valid_vert = False
                break
        if valid_vert:
            lb_v = iv_add(iv_sqr(nx), iv_sqr(ny)).lo
            if lb_v > best_lb:
                best_lb = lb_v

    check(best_ub is not None and best_lb <= best_ub, f"{label}: invalid dist^2 [{best_lb}, {best_ub}]")
    return DInterval(best_lb, best_ub)


def _cos_sin_pyth_dec(t: Decimal) -> tuple[Decimal, Decimal]:
    t2 = CTX_LO.multiply(t, t)
    den = CTX_LO.add(ONE_D, t2)
    c = CTX_LO.divide(CTX_LO.subtract(ONE_D, t2), den)
    s = CTX_LO.divide(CTX_LO.multiply(TWO_D, t), den)
    return c, s


def build_pythagorean_convex_polygon(
    q_num: int,
    q_den: int,
    t0_num: int,
    t0_den: int,
    tmax_num: int,
    tmax_den: int,
    m_steps: int,
    margin_num: int = 100001,
    margin_den: int = 100000,
    q_grid: Decimal = Decimal("1e-12"),
) -> tuple[list[tuple[Decimal, Decimal]], Decimal]:
    qt_iv = iv_rat(q_num, q_den - q_num)
    qt_d = iv_mul(qt_iv, iv_rat(margin_num, margin_den)).mid_dec()
    t0 = iv_rat(t0_num, t0_den).mid_dec()
    tmax = iv_rat(tmax_num, tmax_den).mid_dec()

    ts: list[Decimal] = []
    for k in range(m_steps):
        frac = CTX_LO.divide(Decimal(k), Decimal(m_steps - 1))
        tk = CTX_LO.add(t0, CTX_LO.multiply(frac, CTX_LO.subtract(tmax, t0)))
        ts.append(tk)

    c0_raw, _ = _cos_sin_pyth_dec(ts[0])
    two_qtd = CTX_LO.multiply(TWO_D, qt_d)
    c0_val = CTX_LO.divide(CTX_LO.multiply(c0_raw, c0_raw), two_qtd)

    verts: list[tuple[Decimal, Decimal]] = [(ZERO_D, ZERO_D)]
    xk = ZERO_D
    yk = ZERO_D
    for k in range(m_steps):
        ck, sk = _cos_sin_pyth_dec(ts[k])
        if k + 1 < m_steps:
            ck1, _ = _cos_sin_pyth_dec(ts[k + 1])
            xk1_raw = CTX_LO.add(c0_val.copy_negate(), CTX_LO.divide(CTX_LO.multiply(ck1, ck1), two_qtd))
        else:
            xk1_raw = c0_val.copy_negate()
        dx_raw = CTX_LO.subtract(xk1_raw, xk)
        dy_raw = CTX_LO.multiply(dx_raw.copy_negate(), CTX_LO.divide(sk, ck))
        xk1 = _quantize_dec(xk1_raw, q_grid)
        yk1 = _quantize_dec(CTX_LO.add(yk, dy_raw), q_grid)
        verts.append((xk1, yk1))
        xk, yk = xk1, yk1

    min_x = min(v[0] for v in verts)
    c0_exact = min_x.copy_negate()
    return verts, c0_exact


def certify_convex_polygon_witness(
    verts: list[tuple[Decimal, Decimal]],
    c0: Decimal,
    q_num: int,
    q_den: int,
    g_num: int,
    g_den: int,
    target_lo: Decimal,
    label: str,
) -> DInterval:
    """Coordinate-level 85-digit certification of pure-arc convex Moreau polygon (Thm 7.3 + Lemma 7.2)."""
    n = len(verts)
    qt = iv_rat(q_num, q_den - q_num)
    two_qt = iv_mul(TWO_IV, qt)
    g_iv = iv_rat(g_num, g_den)

    certify_strict_convex_polygon_lemma72(verts, label)

    vals_psi = [CTX_LO.add(c0, v[0]) for v in verts]
    for v, val_lo in zip(verts, vals_psi):
        val_hi = CTX_HI.add(c0, v[0])
        check(val_lo == val_hi and val_lo >= ZERO_D, f"{label}: c0 + x_k inexact or negative")
    check(min(vals_psi) == ZERO_D, f"{label}: min(c0 + x_k) != 0")

    for k, val in enumerate(vals_psi):
        rhs = iv_mul(two_qt, iv_dec(val))
        check(rhs.hi <= ONE_D, f"{label}: Stratum 1 failed at k={k}: {rhs}")

    edges: list[tuple[DInterval, DInterval, DInterval]] = []
    for k in range(n):
        xk, yk = verts[k]
        xk1, yk1 = verts[(k + 1) % n]
        dx = DInterval(CTX_LO.subtract(xk1, xk), CTX_HI.subtract(xk1, xk))
        dy = DInterval(CTX_LO.subtract(yk1, yk), CTX_HI.subtract(yk1, yk))
        dn2 = iv_add(iv_sqr(dx), iv_sqr(dy))
        check(dn2.lo > ZERO_D, f"{label}: degenerate edge {k}")
        edges.append((dx, dy, dn2))

    for k in range(n):
        dx, dy, dn2 = edges[k]
        if dy.hi > ZERO_D:
            mx = max(vals_psi[k], vals_psi[(k + 1) % n])
            lhs = iv_sqr(dx)
            rhs = iv_mul(two_qt, iv_mul(iv_dec(mx), dn2))
            check(lhs.lo >= rhs.hi, f"{label}: Stratum 2 failed at edge k={k}")

    for k in range(n):
        dx_k, dy_k, dn2_k = edges[k]
        dx_p, dy_p, dn2_p = edges[(k - 1) % n]
        val_k = vals_psi[k]
        if val_k == ZERO_D:
            continue
        rhs = iv_mul(two_qt, iv_dec(val_k))
        if dy_k.hi <= ZERO_D and dy_p.hi <= ZERO_D:
            m_k_lo = ONE_D
        else:
            t1_lo = iv_div(iv_sqr(iv_neg(dx_k)), dn2_k).lo if dx_k.hi < ZERO_D else ZERO_D
            t2_lo = iv_div(iv_sqr(dx_p), dn2_p).lo if dx_p.lo > ZERO_D else ZERO_D
            m_k_lo = max(t1_lo, t2_lo)
        check(m_k_lo >= rhs.hi, f"{label}: Stratum 3 failed at vertex k={k}")

    f0 = iv_add(iv_dec(c0), HALF_IV)
    dist_sq = _certify_dist_sq_to_polygon_lb_ub(verts, iv_neg(g_iv), ZERO_IV, label)
    f1 = iv_add(iv_sub(iv_add(iv_dec(c0), iv_sub(ONE_IV, g_iv)), HALF_IV), iv_mul(HALF_IV, dist_sq))
    ratio = iv_div(f1, f0)
    check(ratio.lo > target_lo, f"{label}: ratio {ratio} did not exceed target {target_lo}")
    return ratio


def build_arc_plus_ray_convex_polygon(
    q_num: int,
    q_den: int,
    t0_num: int,
    t0_den: int,
    tm_num: int,
    tm_den: int,
    m_steps: int,
    margin_num: int = 1000001,
    margin_den: int = 1000000,
    ray_shrink_str: str = "0.0018",
    q_grid: Decimal = Decimal("1e-12"),
) -> list[tuple[Decimal, Decimal]]:
    """
    Construct an explicit finite-decimal ArcPlusRay convex polygon V = (v_0, ..., v_m, v_{m+1}):
      - v_0 = (0, 0)
      - edges e_0..e_{m-1} approximate the convex obstacle arc up to detachment v_m = z_0
      - edge e_m = [v_m, v_{m+1}] is the tangent ray segment of length (1 - ray_shrink)*w_0/qt
        strictly < w_0/qt so that c_0 = -v_{m+1,1} - (qt/2)*ell_ray^2 <= c_0_design and
        ALL 6 strata of L7 Part (3)'s convex Moreau potential hold with strict positive margins.
    """
    qt_exact = iv_rat(q_num, q_den - q_num).mid_dec()
    qt_pad = iv_mul(iv_rat(q_num, q_den - q_num), iv_rat(margin_num, margin_den)).mid_dec()
    t0 = iv_rat(t0_num, t0_den).mid_dec()
    tm = iv_rat(tm_num, tm_den).mid_dec()

    ts: list[Decimal] = []
    for k in range(m_steps + 1):
        frac = CTX_LO.divide(Decimal(k), Decimal(m_steps))
        tk = CTX_LO.add(t0, CTX_LO.multiply(frac, CTX_LO.subtract(tm, t0)))
        ts.append(tk)

    c0_raw, _ = _cos_sin_pyth_dec(ts[0])
    two_qt_pad = CTX_LO.multiply(TWO_D, qt_pad)
    c0_design = CTX_LO.divide(CTX_LO.multiply(c0_raw, c0_raw), two_qt_pad)

    verts: list[tuple[Decimal, Decimal]] = [(ZERO_D, ZERO_D)]
    xk = ZERO_D
    yk = ZERO_D
    for k in range(m_steps):
        ck, sk = _cos_sin_pyth_dec(ts[k])
        ck1, _ = _cos_sin_pyth_dec(ts[k + 1])
        xk1_raw = CTX_LO.add(c0_design.copy_negate(), CTX_LO.divide(CTX_LO.multiply(ck1, ck1), two_qt_pad))
        dx_raw = CTX_LO.subtract(xk1_raw, xk)
        dy_raw = CTX_LO.multiply(dx_raw.copy_negate(), CTX_LO.divide(sk, ck))
        xk1 = _quantize_dec(xk1_raw, q_grid)
        yk1 = _quantize_dec(CTX_LO.add(yk, dy_raw), q_grid)
        verts.append((xk1, yk1))
        xk, yk = xk1, yk1

    # Tangent ray edge e_m from v_m = (xk, yk) along (-cm, sm)
    cm, sm = _cos_sin_pyth_dec(ts[m_steps])
    one_m_shrink = CTX_LO.subtract(ONE_D, Decimal(ray_shrink_str))
    ell_ray = CTX_LO.multiply(one_m_shrink, CTX_LO.divide(cm, qt_exact))
    x_end = _quantize_dec(CTX_LO.subtract(xk, CTX_LO.multiply(ell_ray, cm)), q_grid)
    y_end = _quantize_dec(CTX_LO.add(yk, CTX_LO.multiply(ell_ray, sm)), q_grid)
    verts.append((x_end, y_end))
    return verts


def certify_arc_plus_ray_convex_polygon(
    verts: list[tuple[Decimal, Decimal]],
    q_num: int,
    q_den: int,
    g_num: int,
    g_den: int,
    target_lo: Decimal,
    label: str,
) -> DInterval:
    """
    100% rigorous 85-digit DInterval certification of an explicit finite-decimal
    ArcPlusRay convex Moreau witness f in F_q^{PL,cvx}(R^2) (L7 Part (3) discretized):
      psi(v) = c0 + v_1 + (qt/2) * (<v - v_m, T_0>_+)^2 + iota_K(v),
      K = conv(v_0, ..., v_m, v_{m+1}),  T_0 = (v_{m+1} - v_m) / ||v_{m+1} - v_m||_2.
    Certifies:
      - All-pairs O(N^2) Lemma 7.2 strict convexity,
      - Nonnegativity & exact zero infimum psi(v_{m+1}) = 0,
      - All 6 strata of ||g||_2^2 >= 2*qt*psi(v) for all v in K and g in partial psi(v),
      - Exact f(e_1) = c0 + 1/2, grad f(e_1) = e_1,
      - Exact 1-strong-convexity KKT two-sided enclosure of f((1 - gamma)e_1).
    """
    n = len(verts)
    check(n >= 4, f"{label}: need at least 4 vertices")
    m = n - 2  # v_m = join point z_0, v_{m+1} = ray endpoint p_end
    qt = iv_rat(q_num, q_den - q_num)
    two_qt = iv_mul(TWO_IV, qt)
    g_iv = iv_rat(g_num, g_den)
    x1x = iv_sub(ONE_IV, g_iv)

    # 0. O(N^2) all-pairs strict convexity (Lemma 7.2) + half-plane bounds v_1 <= 0, v_2 >= 0
    certify_strict_convex_polygon_lemma72(verts, label)
    for k, (xk, yk) in enumerate(verts):
        check(xk <= ZERO_D and yk >= ZERO_D, f"{label}: vertex {k} outside {{x<=0, y>=0}}")

    # 1. Precompute edges and exact ray orthonormal frame {T0, N0}
    edges: list[tuple[DInterval, DInterval, DInterval]] = []
    for k in range(n):
        xk, yk = verts[k]
        xk1, yk1 = verts[(k + 1) % n]
        dx = DInterval(CTX_LO.subtract(xk1, xk), CTX_HI.subtract(xk1, xk))
        dy = DInterval(CTX_LO.subtract(yk1, yk), CTX_HI.subtract(yk1, yk))
        dn2 = iv_add(iv_sqr(dx), iv_sqr(dy))
        check(dn2.lo > ZERO_D, f"{label}: degenerate edge {k}")
        edges.append((dx, dy, dn2))

    dx_m, dy_m, dn2_m = edges[m]
    ell_ray = iv_sqrt(dn2_m)
    T0x = iv_div(dx_m, ell_ray)
    T0y = iv_div(dy_m, ell_ray)
    N0x = T0y
    N0y = iv_neg(T0x)
    w0 = iv_neg(T0x)  # -T0_1 > 0
    check(w0.lo > ZERO_D and N0x.lo > ZERO_D and N0y.lo > ZERO_D, f"{label}: bad ray frame signs")

    # Strict ray-length condition: qt * ell_ray < w0 => w0 - qt*ell_ray > 0 strictly
    w0_minus_qt_ell = iv_sub(w0, iv_mul(qt, ell_ray))
    check(w0_minus_qt_ell.lo > ZERO_D, f"{label}: ray too long: w0 - qt*ell = {w0_minus_qt_ell}")

    # 2. Exact c0 := -v_{m+1,1} - (qt/2)*ell_ray^2 so psi(v_{m+1}) == 0 identically
    vm_x = iv_dec(verts[m][0])
    vm_y = iv_dec(verts[m][1])
    vend_x = iv_dec(verts[m + 1][0])
    c0_iv = iv_sub(iv_neg(vend_x), iv_mul(iv_mul(HALF_IV, qt), dn2_m))
    check(c0_iv.lo > ZERO_D, f"{label}: c0 <= 0: {c0_iv}")

    # Check arc vertices v_0..v_{m-1} lie strictly in {t < 0} and all j != m, m+1 have sigma > 0
    for j in range(m):
        rx = iv_sub(iv_dec(verts[j][0]), vm_x)
        ry = iv_sub(iv_dec(verts[j][1]), vm_y)
        tj = iv_add(iv_mul(rx, T0x), iv_mul(ry, T0y))
        sigj = iv_add(iv_mul(rx, N0x), iv_mul(ry, N0y))
        check(tj.hi < ZERO_D, f"{label}: arc vertex {j} does not have t < 0: {tj}")
        check(sigj.lo > ZERO_D, f"{label}: arc vertex {j} does not have sigma > 0: {sigj}")

    # Check closing chord e_{m+1} = v_0 - v_{m+1} outward normal n_c = (-dy_{m+1}, dx_{m+1}) / ||e_{m+1}||
    dx_c, dy_c, dn2_c = edges[m + 1]
    len_c = iv_sqrt(dn2_c)
    ncx = iv_div(iv_neg(dy_c), len_c)
    ncy = iv_div(dx_c, len_c)
    dot_T0_nc = iv_add(iv_mul(T0x, ncx), iv_mul(T0y, ncy))
    dot_N0_nc = iv_add(iv_mul(N0x, ncx), iv_mul(N0y, ncy))
    check(
        ncx.lo > ZERO_D and ncy.lo > ZERO_D and dot_T0_nc.lo > ZERO_D and dot_N0_nc.lo > ZERO_D,
        f"{label}: closing chord normal checks failed",
    )

    # 3. Stratum 1 (Interior, both {t <= 0} and {t > 0} via exact t-cancellation + q_cut projection):
    # Requires 2*qt*c0 <= 1 (since v_1 <= 0 on K)
    check(iv_mul(two_qt, c0_iv).hi < ONE_D, f"{label}: Stratum 1 2*qt*c0 >= 1: {iv_mul(two_qt, c0_iv)}")

    # 4. Stratum 2 (Open arc edges e_0..e_{m-1}, all in {t <= 0}):
    for k in range(m):
        dx_k, dy_k, dn2_k = edges[k]
        check(dy_k.lo > ZERO_D and dx_k.hi < ZERO_D, f"{label}: arc edge {k} wrong orientation")
        mx_x = max(verts[k][0], verts[k + 1][0])
        lhs = iv_sqr(dx_k)
        rhs = iv_mul(two_qt, iv_mul(iv_add(c0_iv, iv_dec(mx_x)), dn2_k))
        check(lhs.lo >= rhs.hi, f"{label}: Stratum 2 failed at arc edge k={k}: {lhs} < {rhs}")

    # 5. Stratum 3 (Tangent ray edge [v_m, v_{m+1}) in {t >= 0, sigma = 0}):
    # (w0 - qt*t)^2 - 2*qt*psi(v_m + t*T0) === w0^2 - 2*qt*(c0 + v_{m,1}) === (w0 - qt*ell_ray)^2 > 0
    ray_margin = iv_sub(iv_sqr(w0), iv_mul(two_qt, iv_add(c0_iv, vm_x)))
    check(ray_margin.lo > ZERO_D, f"{label}: Stratum 3 ray margin failed: {ray_margin}")

    # 6. Stratum 4 (Open closing chord (v_{m+1}, v_0)): already certified by ncx > 0, <T0, nc> > 0, and Stratum 1.

    # 7. Stratum 5 (Vertices v_0..v_m, all with t_+ = 0):
    for k in range(m + 1):
        dx_k, dy_k, dn2_k = edges[k]
        dx_p, dy_p, dn2_p = edges[(k - 1) % n]
        rhs = iv_mul(two_qt, iv_add(c0_iv, iv_dec(verts[k][0])))
        if dy_k.hi <= ZERO_D and dy_p.hi <= ZERO_D:
            m_k_lo = ONE_D
        else:
            t1_lo = iv_div(iv_sqr(iv_neg(dx_k)), dn2_k).lo if dx_k.hi < ZERO_D else ZERO_D
            t2_lo = iv_div(iv_sqr(dx_p), dn2_p).lo if dx_p.lo > ZERO_D else ZERO_D
            m_k_lo = max(t1_lo, t2_lo)
        check(m_k_lo >= rhs.hi, f"{label}: Stratum 5 failed at vertex k={k}: {m_k_lo} < {rhs.hi}")

    # 8. Stratum 6 (Corner v_{m+1}): psi(v_{m+1}) == 0 identically (and psi >= 0 on K since w0 > qt*ell_ray).

    # 9. Exact evaluation of f(e_1) = c0 + 1/2 and 1-strong-convexity KKT enclosure of f(x_1)
    f0 = iv_add(c0_iv, HALF_IV)
    # Candidate minimizer v* = v_m + t_d * T0 along ray edge e_m solving <e_1 + v_m - x_1 + (1+qt)*t*T0, T0> = 0
    # Note e_1 - x_1 = gamma * e_1
    e1_p_vm_mx1_x = iv_add(g_iv, vm_x)
    e1_p_vm_mx1_y = vm_y
    dot_T = iv_add(iv_mul(e1_p_vm_mx1_x, T0x), iv_mul(e1_p_vm_mx1_y, T0y))
    t_star_iv = iv_div(iv_neg(dot_T), iv_add(ONE_IV, qt))
    t_d = t_star_iv.mid_dec()
    check(ZERO_D < t_d < ell_ray.lo, f"{label}: t*={t_d} not strictly inside (0, ell_ray={ell_ray.lo})")
    t_iv = iv_dec(t_d)

    vx = iv_add(vm_x, iv_mul(t_iv, T0x))
    vy = iv_add(vm_y, iv_mul(t_iv, T0y))
    # grad Q(v*) = e_1 + qt*t*T0 + (v* - x_1) = (gamma + vx + qt*t*T0x, vy + qt*t*T0y)
    gQx = iv_add(iv_add(g_iv, vx), iv_mul(iv_mul(qt, t_iv), T0x))
    gQy = iv_add(vy, iv_mul(iv_mul(qt, t_iv), T0y))
    gT = iv_add(iv_mul(gQx, T0x), iv_mul(gQy, T0y))
    gN = iv_add(iv_mul(gQx, N0x), iv_mul(gQy, N0y))
    check(gN.lo > ZERO_D, f"{label}: KKT normal multiplier gN <= 0: {gN}")

    # Q(v*) = c0 + vx + (qt/2)*t^2 + (1/2)*((vx - x1x)^2 + vy^2)
    Q_vstar = iv_add(
        iv_add(iv_add(c0_iv, vx), iv_mul(iv_mul(HALF_IV, qt), iv_sqr(t_iv))),
        iv_mul(HALF_IV, iv_add(iv_sqr(iv_sub(vx, x1x)), iv_sqr(vy))),
    )
    # By 1-strong convexity of Q and gN > 0, sigma >= 0 on K:
    #   Q(v*) - (1/2)*gT^2 <= min_{v in K} Q(v) = f(x_1) <= Q(v*).
    f1_lo = iv_sub(Q_vstar, iv_mul(HALF_IV, iv_sqr(gT))).lo
    f1_hi = Q_vstar.hi
    f1 = DInterval(f1_lo, f1_hi)
    ratio = iv_div(f1, f0)
    check(ratio.lo > target_lo, f"{label}: ratio {ratio} did not exceed target {target_lo}")
    return ratio


def build_nonconvex_polygon(
    q_num: int,
    q_den: int,
    L_str: str,
    n_target: int,
    pad_num: int = 100001,
    pad_den: int = 100000,
) -> list[tuple[Decimal, Decimal]]:
    qt = iv_rat(q_num, q_den - q_num).mid_dec()
    L = Decimal(L_str)
    A_target = CTX_LO.add(ONE_D, CTX_LO.multiply(CTX_LO.divide(qt, TWO_D), CTX_LO.multiply(L, L)))
    four_A_target = CTX_LO.multiply(Decimal(4), A_target)
    four_A_pad = CTX_LO.divide(CTX_LO.multiply(four_A_target, Decimal(pad_num)), Decimal(pad_den))
    step_h = CTX_LO.divide(L, Decimal(n_target))
    two_qt_p1 = CTX_LO.add(CTX_LO.multiply(TWO_D, qt), ONE_D)
    dtheta_cap = CTX_LO.divide(Decimal("2.5"), Decimal(n_target))
    h_min = CTX_LO.divide(step_h, Decimal(8))

    verts: list[tuple[Decimal, Decimal]] = [(ZERO_D, ZERO_D)]
    vx, vy = ZERO_D, ZERO_D
    two_qt = CTX_LO.multiply(TWO_D, qt)

    for _ in range(n_target * 3):
        wx = CTX_LO.subtract(vx, TWO_D)
        wy = vy
        r2 = CTX_LO.add(CTX_LO.multiply(wx, wx), CTX_LO.multiply(wy, wy))
        if r2 >= four_A_target:
            break
        gap = CTX_HI.subtract(four_A_pad, r2)
        check(gap > ZERO_D, "build_nonconvex_polygon exceeded A_pad")
        p_val = d_sqrt_hi(CTX_HI.multiply(two_qt, gap))
        h2 = CTX_LO.subtract(r2, CTX_HI.multiply(p_val, p_val))
        check(h2 > ZERO_D, "build_nonconvex_polygon p > r")
        h_val = d_sqrt_lo(h2)
        tx = CTX_LO.divide(CTX_LO.add(CTX_LO.multiply(p_val, wx), CTX_LO.multiply(h_val, wy)), r2)
        ty = CTX_LO.divide(CTX_LO.subtract(CTX_LO.multiply(p_val, wy), CTX_LO.multiply(h_val, wx)), r2)
        tnorm = d_sqrt_lo(CTX_LO.add(CTX_LO.multiply(tx, tx), CTX_LO.multiply(ty, ty)))
        tx = CTX_LO.divide(tx, tnorm)
        ty = CTX_LO.divide(ty, tnorm)

        h_curv = CTX_LO.divide(CTX_LO.multiply(dtheta_cap, h_val), two_qt_p1)
        hk = min(step_h, max(h_min, h_curv))

        nx = CTX_LO.add(vx, CTX_LO.multiply(hk, tx))
        ny = CTX_LO.add(vy, CTX_LO.multiply(hk, ty))
        nwx = CTX_LO.subtract(nx, TWO_D)
        nr2 = CTX_LO.add(CTX_LO.multiply(nwx, nwx), CTX_LO.multiply(ny, ny))
        if nr2 >= four_A_target:
            b_coef = CTX_LO.add(CTX_LO.multiply(wx, tx), CTX_LO.multiply(wy, ty))
            disc = CTX_LO.add(CTX_LO.multiply(b_coef, b_coef), CTX_LO.subtract(four_A_target, r2))
            t_hit = CTX_LO.subtract(d_sqrt_lo(disc), b_coef)
            if t_hit < CTX_LO.divide(hk, Decimal(4)):
                break
            nx = CTX_LO.add(vx, CTX_LO.multiply(t_hit, tx))
            ny = CTX_LO.add(vy, CTX_LO.multiply(t_hit, ty))
            vx = _quantize_dec(nx, Decimal("1e-8"))
            vy = _quantize_dec(ny, Decimal("1e-8"))
            verts.append((vx, vy))
            break
        vx = _quantize_dec(nx, Decimal("1e-8"))
        vy = _quantize_dec(ny, Decimal("1e-8"))
        verts.append((vx, vy))

    return verts


def certify_nonconvex_polygon_witness(
    verts: list[tuple[Decimal, Decimal]],
    q_num: int,
    q_den: int,
    g_num: int,
    g_den: int,
    target_lo: Decimal,
    label: str,
) -> DInterval:
    """Coordinate-level 85-digit certification of Theorem 7.4 (3-stratum) + all-pairs O(N^2) Lemma 7.2."""
    n = len(verts)
    qt = iv_rat(q_num, q_den - q_num)
    two_qt = iv_mul(TWO_IV, qt)
    one_p_2qt = iv_add(ONE_IV, two_qt)
    alpha_q = iv_rat(2 * q_num, q_den + q_num)
    g_iv = iv_rat(g_num, g_den)

    certify_strict_convex_polygon_lemma72(verts, label)

    ws: list[tuple[Decimal, Decimal, Decimal]] = []
    for xk, yk in verts:
        wx_lo = CTX_LO.subtract(xk, TWO_D)
        wx_hi = CTX_HI.subtract(xk, TWO_D)
        check(wx_lo == wx_hi, f"{label}: wx inexact")
        w2_lo = CTX_LO.add(CTX_LO.multiply(wx_lo, wx_lo), CTX_LO.multiply(yk, yk))
        w2_hi = CTX_HI.add(CTX_HI.multiply(wx_lo, wx_lo), CTX_HI.multiply(yk, yk))
        check(w2_lo == w2_hi, f"{label}: ||w_k||^2 inexact")
        ws.append((wx_lo, yk, w2_lo))

    four_A_exact = max(w[2] for w in ws)
    A_lo = CTX_LO.divide(four_A_exact, Decimal(4))
    A_hi = CTX_HI.divide(four_A_exact, Decimal(4))
    check(A_lo == A_hi, f"{label}: A = four_A/4 inexact")
    A_iv = DInterval(A_lo, A_hi)
    four_A_iv = DInterval(four_A_exact, four_A_exact)
    eight_qt_A = iv_mul(two_qt, four_A_iv)

    has_exterior = False
    edges: list[tuple[DInterval, DInterval, DInterval]] = []
    for k in range(n):
        xk, yk = verts[k]
        xk1, yk1 = verts[(k + 1) % n]
        dx = DInterval(CTX_LO.subtract(xk1, xk), CTX_HI.subtract(xk1, xk))
        dy = DInterval(CTX_LO.subtract(yk1, yk), CTX_HI.subtract(yk1, yk))
        dn2 = iv_add(iv_sqr(dx), iv_sqr(dy))
        check(dn2.lo > ZERO_D, f"{label}: degenerate edge {k}")
        edges.append((dx, dy, dn2))
        cp = _cross_iv(dx, dy, iv_neg(iv_dec(ws[k][0])), iv_neg(iv_dec(ws[k][1])))
        if cp.lo > ZERO_D:
            has_exterior = True
    check(has_exterior, f"{label}: Thm 7.4 exterior center z_c check failed")

    four_alpha_A = iv_mul(alpha_q, four_A_iv)
    for k in range(n):
        dx, dy, dn2 = edges[k]
        wxk = iv_dec(ws[k][0])
        wyk = iv_dec(ws[k][1])
        wxk1 = iv_dec(ws[(k + 1) % n][0])
        wyk1 = iv_dec(ws[(k + 1) % n][1])
        pk = iv_add(iv_mul(wxk, dx), iv_mul(wyk, dy))
        pkp = iv_add(iv_mul(wxk1, dx), iv_mul(wyk1, dy))
        Hk = iv_add(iv_mul(wxk, iv_neg(dy)), iv_mul(wyk, dx))
        if pk.lo >= ZERO_D:
            d2_lo = ws[k][2]
        elif pkp.hi <= ZERO_D:
            d2_lo = ws[(k + 1) % n][2]
        else:
            d2_lo = iv_div(iv_sqr(Hk), dn2).lo
        check(d2_lo >= four_alpha_A.hi, f"{label}: Thm 7.4 Stratum 1 failed at edge k={k}")

        if Hk.hi > ZERO_D:
            if pk.lo >= ZERO_D:
                m_proj_sq = iv_sqr(pk)
            elif pkp.hi <= ZERO_D:
                m_proj_sq = iv_sqr(pkp)
            else:
                m_proj_sq = ZERO_IV
            lhs = iv_add(iv_mul(one_p_2qt, m_proj_sq), iv_mul(two_qt, iv_sqr(Hk)))
            rhs = iv_mul(eight_qt_A, dn2)
            check(lhs.lo >= rhs.hi, f"{label}: Thm 7.4 Stratum 2 failed at edge k={k}")

    for k in range(n):
        wxk = iv_dec(ws[k][0])
        wyk = iv_dec(ws[k][1])
        w2_minus_4A = CTX_LO.subtract(ws[k][2], four_A_exact)
        check(w2_minus_4A == CTX_HI.subtract(ws[k][2], four_A_exact), f"{label}: w2 - 4A inexact")
        if w2_minus_4A == ZERO_D:
            continue
        dx_k, dy_k, dn2_k = edges[k]
        dx_p, dy_p, dn2_p = edges[(k - 1) % n]
        dot_nuk = iv_add(iv_mul(wxk, iv_neg(dy_k)), iv_mul(wyk, dx_k))
        dot_nup = iv_add(iv_mul(wxk, iv_neg(dy_p)), iv_mul(wyk, dx_p))
        if dot_nuk.hi <= ZERO_D and dot_nup.hi <= ZERO_D:
            Pk_lo = ws[k][2]
        else:
            dot_up = iv_add(iv_mul(wxk, dx_k), iv_mul(wyk, dy_k))
            dot_um = iv_add(iv_mul(wxk, iv_neg(dx_p)), iv_mul(wyk, iv_neg(dy_p)))
            t1 = iv_div(iv_sqr(dot_up), dn2_k).lo if dot_up.lo > ZERO_D else ZERO_D
            t2 = iv_div(iv_sqr(dot_um), dn2_p).lo if dot_um.lo > ZERO_D else ZERO_D
            Pk_lo = max(t1, t2)
        margin = iv_add(iv_dec(Pk_lo), iv_mul(two_qt, iv_dec(w2_minus_4A)))
        check(margin.lo >= ZERO_D, f"{label}: Thm 7.4 Stratum 3 failed at vertex k={k}")

    f0 = iv_sub(A_iv, HALF_IV)
    y1x = iv_neg(iv_mul(TWO_IV, g_iv))
    dist_sq = _certify_dist_sq_to_polygon_lb_ub(verts, y1x, ZERO_IV, label)
    f1 = iv_add(iv_sub(A_iv, iv_mul(HALF_IV, iv_sqr(iv_add(g_iv, ONE_IV)))), iv_mul(iv_rat(1, 4), dist_sq))
    ratio = iv_div(f1, f0)
    check(ratio.lo > target_lo, f"{label}: ratio {ratio} did not exceed target {target_lo}")
    return ratio


def run_ext_b_suite_1_l7_witnesses() -> dict[str, DInterval]:
    print("--- [EXT_B_SUITE_1_L7_CONVEX_WITNESSES] Discrepancy-Band CVX, ArcPlusRay CVX, & q=1/4 NCVX ---")
    out: dict[str, DInterval] = {}

    # 1. Discrepancy-band convex witness at (q=1/2, gamma=2827/2000) beating (827/2000)^2 = 0.17098225
    q_half = iv_rat(1, 2)
    g_disc = iv_rat(2827, 2000)
    p_cvx_disc = p_cvx_iv(g_disc, q_half)
    check(p_cvx_disc.hi < ZERO_D, f"P_cvx(2827/2000, 1/2) not negative: {p_cvx_disc}")
    gc_cvx_half = gamma_crit_cvx_iv(q_half)
    check(g_disc.hi < gc_cvx_half.lo, "2827/2000 not strictly below gamma_crit^CVX(1/2)")
    target_disc = iv_sqr(iv_rat(827, 2000))
    check(target_disc.lo == Decimal("0.17098225") and target_disc.hi == Decimal("0.17098225"), "Exact (827/2000)^2 check")
    v_disc, c0_disc = build_pythagorean_convex_polygon(
        1, 2, 79, 100, 915, 1000, 700, margin_num=1000001, margin_den=1000000, q_grid=Decimal("1e-12")
    )
    r_disc = certify_convex_polygon_witness(
        v_disc, c0_disc, 1, 2, 2827, 2000, target_disc.hi, "CVX_DISCREPANCY(1/2,2827/2000)"
    )
    out["witness_cvx_discrepancy_1_2_2827_2000"] = r_disc
    print(
        f"  [PASS] CVX Discrepancy-Band (1/2, 2827/2000) [N={len(v_disc)}]: "
        f"ratio in {fmt_iv(r_disc, 14)} > 0.17098225 = (827/2000)^2."
    )

    # 2. Regime 2 ArcPlusRay convex witness at (q=1/2, gamma=28/25) beating 0.2016991 (PureArc) and 0.1936 (1D)
    target_pure_arc = Decimal("0.2016991")
    target_1d_r2 = iv_sqr(iv_sub(ONE_IV, iv_mul(iv_rat(28, 25), q_half)))
    check(target_1d_r2.lo == Decimal("0.1936") and target_1d_r2.hi == Decimal("0.1936"), "Exact 1D 0.1936 check")
    v_ray = build_arc_plus_ray_convex_polygon(
        1, 2, 1, 50, 11, 25, 160, margin_num=1000001, margin_den=1000000, ray_shrink_str="0.0018"
    )
    r_ray = certify_arc_plus_ray_convex_polygon(
        v_ray, 1, 2, 28, 25, target_pure_arc, "CVX_ARCPLUSRAY(1/2,28/25)"
    )
    check(r_ray.lo > target_1d_r2.hi, "ArcPlusRay witness did not beat 1D 0.1936")
    out["witness_cvx_arc_plus_ray_1_2_28_25"] = r_ray
    print(
        f"  [PASS] CVX ArcPlusRay (1/2, 28/25) [N={len(v_ray)}]: "
        f"ratio in {fmt_iv(r_ray, 14)} > 0.2016991 (PureArc reference value: hard-coded, not computed here) > 0.1936 (1D)."
    )

    # 3. Nonconvex polygon witness at (q=1/4, gamma=167/100) beating (67/100)^2 = 0.4489 = rho_PL^{cvx}(167/100, 1/4)
    q_quarter = iv_rat(1, 4)
    g_167 = iv_rat(167, 100)
    check(p_cvx_iv(g_167, q_quarter).lo > ZERO_D, "P_cvx(167/100, 1/4) not positive")
    check(p_ncvx_iv(g_167, q_quarter).hi < ZERO_D, "P_ncvx(167/100, 1/4) not negative")
    target_167 = iv_sqr(iv_rat(67, 100))
    check(target_167.lo == Decimal("0.4489") and target_167.hi == Decimal("0.4489"), "Exact (67/100)^2 check")
    v_ncvx = build_nonconvex_polygon(1, 4, "2.20", 160, pad_num=100001, pad_den=100000)
    r_ncvx = certify_nonconvex_polygon_witness(
        v_ncvx, 1, 4, 167, 100, target_167.hi, "NCVX(1/4,167/100)"
    )
    out["witness_ncvx_1_4_167_100"] = r_ncvx
    print(
        f"  [PASS] NCVX Gap Witness (1/4, 167/100) [N={len(v_ncvx)}]: "
        f"ratio in {fmt_iv(r_ncvx, 14)} > 0.4489 = (67/100)^2 = rho_PL^cvx."
    )
    return out


# =============================================================================
# SUITE 2: EXT_B_SUITE_2_L8_UNIVERSAL_CONSTANTS
# =============================================================================

def certify_unique_monotone_root(
    f_fn,
    fp_fn,
    a_dec: Decimal,
    b_dec: Decimal,
    increasing: bool,
    tol: Decimal,
    label: str,
) -> DInterval:
    """
    Rigorous 85-digit safeguarded Newton-bisection root certifier:
      1. Proves strict monotonicity on the ENTIRE initial bracket [a, b] via fp_fn([a, b]).
      2. Proves opposite signs at initial endpoints a, b via f_fn.
      3. Contracts bracket to width <= tol via safeguarded Newton + bisection.
      4. Re-certifies opposite strict signs at final [lo, hi] via IVT.
    """
    check(a_dec < b_dec, f"{label}: invalid bracket [{a_dec}, {b_dec}]")
    fp_full = fp_fn(DInterval(a_dec, b_dec))
    if increasing:
        check(fp_full.lo > ZERO_D, f"{label}: derivative not strictly positive on [{a_dec},{b_dec}]: {fp_full}")
    else:
        check(fp_full.hi < ZERO_D, f"{label}: derivative not strictly negative on [{a_dec},{b_dec}]: {fp_full}")

    fa = f_fn(DInterval(a_dec, a_dec))
    fb = f_fn(DInterval(b_dec, b_dec))
    if increasing:
        check(fa.hi < ZERO_D and fb.lo > ZERO_D, f"{label}: IVT sign condition failed: f(a)={fa}, f(b)={fb}")
    else:
        check(fa.lo > ZERO_D and fb.hi < ZERO_D, f"{label}: IVT sign condition failed: f(a)={fa}, f(b)={fb}")

    lo, hi = a_dec, b_dec
    x_cur = DInterval(lo, hi).mid_dec()
    tol_third = CTX_LO.divide(tol, Decimal(3))
    for _ in range(260):
        span = CTX_HI.subtract(hi, lo)
        if span <= tol:
            break
        fx = f_fn(DInterval(x_cur, x_cur))
        if increasing:
            if fx.hi < ZERO_D:
                lo = x_cur
            elif fx.lo > ZERO_D:
                hi = x_cur
            else:
                b_lo = max(lo, CTX_LO.subtract(x_cur, tol_third))
                b_hi = min(hi, CTX_HI.add(x_cur, tol_third))
                if b_lo < b_hi and f_fn(DInterval(b_lo, b_lo)).hi < ZERO_D and f_fn(DInterval(b_hi, b_hi)).lo > ZERO_D:
                    lo, hi = b_lo, b_hi
                break
        else:
            if fx.lo > ZERO_D:
                lo = x_cur
            elif fx.hi < ZERO_D:
                hi = x_cur
            else:
                b_lo = max(lo, CTX_LO.subtract(x_cur, tol_third))
                b_hi = min(hi, CTX_HI.add(x_cur, tol_third))
                if b_lo < b_hi and f_fn(DInterval(b_lo, b_lo)).lo > ZERO_D and f_fn(DInterval(b_hi, b_hi)).hi < ZERO_D:
                    lo, hi = b_lo, b_hi
                break

        span = CTX_HI.subtract(hi, lo)
        if span <= tol:
            break

        # Safeguarded quadratic-convergence Newton step with two-sided bracket contraction
        used_newton = False
        fpx = fp_fn(DInterval(x_cur, x_cur))
        fp_mid = fpx.mid_dec()
        if (increasing and fp_mid > ZERO_D) or ((not increasing) and fp_mid < ZERO_D):
            step = CTX_LO.divide(fx.mid_dec(), fp_mid)
            cand = CTX_LO.subtract(x_cur, step)
            if lo < cand < hi:
                abs_step = step.copy_abs()
                # Attempt immediate tight two-sided contraction around cand once Newton step is small
                if abs_step <= Decimal("1e-5"):
                    pad = max(CTX_HI.multiply(abs_step, Decimal(16)), tol_third)
                    b_lo = max(lo, CTX_LO.subtract(cand, pad))
                    b_hi = min(hi, CTX_HI.add(cand, pad))
                    if b_lo < b_hi:
                        f_bl = f_fn(DInterval(b_lo, b_lo))
                        f_bh = f_fn(DInterval(b_hi, b_hi))
                        ok = (
                            (f_bl.hi < ZERO_D and f_bh.lo > ZERO_D)
                            if increasing
                            else (f_bl.lo > ZERO_D and f_bh.hi < ZERO_D)
                        )
                        if ok:
                            lo, hi = b_lo, b_hi
                            if CTX_HI.subtract(hi, lo) <= tol:
                                break
                x_cur = cand
                used_newton = True

        if not used_newton:
            x_cur = DInterval(lo, hi).mid_dec()
            if x_cur <= lo or x_cur >= hi:
                break

    # Final rigorous IVT sign certification
    f_lo = f_fn(DInterval(lo, lo))
    f_hi = f_fn(DInterval(hi, hi))
    if increasing:
        check(f_lo.hi < ZERO_D and f_hi.lo > ZERO_D, f"{label}: final IVT failed: f(lo)={f_lo}, f(hi)={f_hi}")
    else:
        check(f_lo.lo > ZERO_D and f_hi.hi < ZERO_D, f"{label}: final IVT failed: f(lo)={f_lo}, f(hi)={f_hi}")
    res = DInterval(lo, hi)
    check(res.width() <= tol, f"{label}: width {res.width()} > tol {tol}")
    return res


def certify_convex_global_bnb_at_opt(
    q_num: int,
    q_den: int,
    gamma_iv: DInterval,
    rho_star_iv: DInterval,
    L_star_iv: DInterval,
    L_min_str: str,
    window_tol_str: str,
    label: str,
    n_init: int = 16,
    max_boxes: int = 800,
) -> tuple[DInterval, int]:
    """
    Global outward B&B on ALL L in (0, 1/qt] proving
      Phi^{CVX}(gamma_CVX*(q), q) subset [rho_CVX*(q) - window_tol, rho_CVX*(q) + window_tol].
    Propagates the full outward DInterval gamma_iv (width ~1e-55) everywhere!
    """
    P = ProblemParams(q_num, q_den, gamma_iv, "cvx")
    L_min = Decimal(L_min_str)
    window_tol = Decimal(window_tol_str)
    target_lo = CTX_HI.subtract(rho_star_iv.hi, window_tol)
    target_hi = CTX_LO.add(rho_star_iv.lo, window_tol)
    check(target_lo < rho_star_iv.lo and rho_star_iv.hi < target_hi, f"{label}: rho_star wider than window")

    # 1. Analytic small-L cover on (0, L_min]: R(L) <= ((gamma-1)^2 + qt*L_min^2)/(1 + qt*L_min^2)
    qt_Lmin2 = iv_mul(P.qt, iv_sqr(DInterval(L_min, L_min)))
    small_L_ub = iv_div(iv_add(iv_sqr(P.gm1), qt_Lmin2), iv_add(ONE_IV, qt_Lmin2)).hi
    check(small_L_ub < target_lo, f"{label}: small_L_ub={small_L_ub} >= target_lo={target_lo}")

    # 2. Seed initial grid covering [L_min, L_max], including L_star midpoint as a sharp lower bound
    grid = [L_min]
    span = CTX_LO.subtract(P.L_max, L_min)
    for i in range(1, n_init):
        pt = CTX_LO.add(L_min, CTX_LO.divide(CTX_LO.multiply(span, Decimal(i)), Decimal(n_init)))
        check(grid[-1] < pt < P.L_max, f"{label}: bad grid point")
        grid.append(pt)
    grid.append(P.L_max)

    pt_cache: dict[Decimal, dict] = {}
    heap: list[tuple[Decimal, int, Decimal, Decimal, Decimal]] = []
    best_lo = ZERO_D
    pruned_max_ub = small_L_ub
    box_count = 0
    uid = 0

    # Evaluate exact L* saddle point for immediate sharp lower bound
    L_star_mid = L_star_iv.mid_dec()
    pt_star = eval_point_exact(L_star_mid, P, tol=Decimal("1e-24"), cache=pt_cache)
    if pt_star["R"].lo > best_lo:
        best_lo = pt_star["R"].lo

    for i in range(len(grid) - 1):
        a, b = grid[i], grid[i + 1]
        lb, ub = eval_box_sound(DInterval(a, b), P, pt_cache)
        box_count += 1
        if lb > best_lo:
            best_lo = lb
        uid += 1
        heapq.heappush(heap, (ub.copy_negate(), uid, a, b, ub))

    pt_end = eval_point_exact(P.L_max, P, tol=Decimal("1e-24"), cache=pt_cache)
    if pt_end["R"].lo > best_lo:
        best_lo = pt_end["R"].lo

    while heap and box_count < max_boxes:
        _, _, a, b, ub = heap[0]
        global_ub = max(ub, pruned_max_ub)
        if best_lo >= target_lo and global_ub <= target_hi:
            break
        heapq.heappop(heap)
        if ub <= best_lo:
            if ub > pruned_max_ub:
                pruned_max_ub = ub
            continue
        m = DInterval(a, b).mid_dec()
        check(a < m < b, f"{label}: cannot bisect [{a}, {b}]")
        for ca, cb in ((a, m), (m, b)):
            clb, cub = eval_box_sound(DInterval(ca, cb), P, pt_cache)
            box_count += 1
            if clb > best_lo:
                best_lo = clb
            if cub <= best_lo:
                if cub > pruned_max_ub:
                    pruned_max_ub = cub
            else:
                uid += 1
                heapq.heappush(heap, (cub.copy_negate(), uid, ca, cb, cub))

    rem_max = heap[0][4] if heap else ZERO_D
    cert_ub = max(rem_max, pruned_max_ub, best_lo)
    cert_iv = DInterval(best_lo, cert_ub)
    check(
        cert_iv.lo >= target_lo and cert_iv.hi <= target_hi,
        f"{label}: certified {cert_iv} outside [{target_lo}, {target_hi}] (boxes={box_count})",
    )
    check(
        cert_iv.lo <= rho_star_iv.hi and rho_star_iv.lo <= cert_iv.hi,
        f"{label}: certified B&B {cert_iv} disjoint from rho_CVX* {rho_star_iv}",
    )
    return cert_iv, box_count


def run_ext_b_suite_2_l8_constants() -> dict[str, DInterval]:
    print("--- [EXT_B_SUITE_2_L8_UNIVERSAL_CONSTANTS] 85-Digit L8 Universal Constants & Global B&B ---")
    root_tol = Decimal("1e-55")
    out: dict[str, DInterval] = {}

    # 1. u*: unique positive root of phi(u) = u/2 - 3/(2u) - 2*atan(u) + pi/2 = 0 on (14/5, 29/10)
    def phi_u(u: DInterval) -> DInterval:
        return iv_add(
            iv_sub(iv_sub(iv_div(u, TWO_IV), iv_div(THREE_IV, iv_mul(TWO_IV, u))), iv_mul(TWO_IV, iv_atan(u))),
            PI_HALF_IV,
        )

    def phip_u(u: DInterval) -> DInterval:
        u2 = iv_sqr(u)
        return iv_div(iv_add(iv_sqr(u2), THREE_IV), iv_mul(TWO_IV, iv_mul(u2, iv_add(ONE_IV, u2))))

    u_star = certify_unique_monotone_root(
        phi_u, phip_u, Decimal("2.8"), Decimal("2.9"), True, root_tol, "u_star"
    )
    gamma_ncvx_0 = iv_sub(u_star, ONE_IV)
    check(iv_rat(9, 5).hi < gamma_ncvx_0.lo and gamma_ncvx_0.hi < iv_rat(19, 10).lo, "gamma_NCVX*(0+) bracket")

    # c_NCVX = ((u*)^2 - 3)((u*)^2 + 1) / (2*(u*)^2) = (a* - 2 - 3/a*)/2, strictly increasing in u*
    def _c_ncvx_pt(u_d: Decimal) -> DInterval:
        a = iv_sqr(DInterval(u_d, u_d))
        return iv_div(iv_sub(iv_sub(a, TWO_IV), iv_div(THREE_IV, a)), TWO_IV)

    c_ncvx = DInterval(_c_ncvx_pt(u_star.lo).lo, _c_ncvx_pt(u_star.hi).hi)
    check(iv_rat(26741, 9800).hi < c_ncvx.lo and c_ncvx.hi < iv_rat(509081, 168200).lo, "c_NCVX L8 rational bracket")
    check(iv_rat(8, 3).hi < c_ncvx.lo and c_ncvx.hi < FOUR_IV.lo, "8/3 < c_NCVX < 4")

    out["u_star"] = u_star
    out["gamma_ncvx_star_0plus"] = gamma_ncvx_0
    out["c_ncvx"] = c_ncvx
    print(f"  [PASS] u*                   in {fmt_iv(u_star, 20)} (width<={fmt_hi_sci(u_star.width())})")
    print(f"  [PASS] gamma_NCVX*(0+)      in {fmt_iv(gamma_ncvx_0, 20)} (width<={fmt_hi_sci(gamma_ncvx_0.width())})")
    print(f"  [PASS] c_NCVX               in {fmt_iv(c_ncvx, 20)} (width<={fmt_hi_sci(c_ncvx.width())})")

    # 2. v_s: unique root in (0, pi/2) of h_s(v) = v - atan(2*v) = 0 (equiv tan(v) = 2*v)
    # On (0, 1/2]: h_s(0) = 0 and h_s'(v) = (4v^2 - 1)/(1 + 4v^2) < 0 on (0, 1/2), so h_s < 0 on (0, 1/2].
    # On [1/2, 3/2]: h_s'(v) > 0 strictly for v > 1/2; certify on [1, 3/2] and confirm h_s(1) < 0 < h_s(3/2).
    def hs_v(v: DInterval) -> DInterval:
        return iv_sub(v, iv_atan(iv_mul(TWO_IV, v)))

    def hsp_v(v: DInterval) -> DInterval:
        v2_4 = iv_mul(FOUR_IV, iv_sqr(v))
        return iv_div(iv_sub(v2_4, ONE_IV), iv_add(ONE_IV, v2_4))

    # Certify no root in (0.5, 1.0]: h_s is strictly increasing on [0.5, 1.0] and h_s(1.0) < 0,
    # while on (0, 0.5] h_s(0) = 0 and h_s' < 0 so h_s < 0 there too.
    check(hs_v(DInterval(Decimal("0.5"), Decimal("0.5"))).hi < ZERO_D, "h_s(1/2) >= 0")
    check(hs_v(ONE_IV).hi < ZERO_D, "h_s(1) >= 0")
    v_s = certify_unique_monotone_root(
        hs_v, hsp_v, ONE_D, Decimal("1.5"), True, root_tol, "v_s"
    )
    # Cross-check tan(v_s) - 2*v_s contains 0
    check(iv_sub(iv_tan(v_s), iv_mul(TWO_IV, v_s)).contains_zero(), "tan(v_s) - 2*v_s does not contain 0")

    # gamma_split^{NCVX}(0+) = sqrt(1 + 4*v_s^2) - 1 === sec(v_s) - 1
    g_split_a = iv_sub(iv_sqrt(iv_add(ONE_IV, iv_mul(FOUR_IV, iv_sqr(v_s)))), ONE_IV)
    _, cos_vs = iv_sin_cos(v_s)
    g_split_b = iv_sub(iv_div(ONE_IV, cos_vs), ONE_IV)
    g_split_0 = iv_intersect(g_split_a, g_split_b)
    check(ONE_D < g_split_0.lo and g_split_0.hi < gamma_ncvx_0.lo, "1 < gamma_split^NCVX(0+) < gamma_NCVX*(0+)")

    out["v_s"] = v_s
    out["gamma_split_ncvx_0plus"] = g_split_0
    print(f"  [PASS] v_s                  in {fmt_iv(v_s, 20)} (width<={fmt_hi_sci(v_s.width())})")
    print(f"  [PASS] gamma_split^NCVX(0+) in {fmt_iv(g_split_0, 20)} (width<={fmt_hi_sci(g_split_0.width())})")

    # 3. Convex optimal stepsizes & rates at q = 1/2 and q = 1/4, PLUS global B&B verification
    for q_num, q_den, q_tag, L_min_str in ((1, 2, "1_2", "0.05"), (1, 4, "1_4", "0.1")):
        q_iv = iv_rat(q_num, q_den)
        qt_iv = iv_rat(q_num, q_den - q_num)

        def g_alpha(a: DInterval, _qt: DInterval = qt_iv) -> DInterval:
            return iv_sub(iv_sub(PI_QUARTER_IV, a), iv_mul(_qt, iv_tan(a)))

        def gp_alpha(a: DInterval, _qt: DInterval = qt_iv) -> DInterval:
            _, ca = iv_sin_cos(a)
            sec2 = iv_div(ONE_IV, iv_sqr(ca))
            return iv_neg(iv_add(ONE_IV, iv_mul(_qt, sec2)))

        a_star = certify_unique_monotone_root(
            g_alpha, gp_alpha, Decimal("0.01"), Decimal("0.78"), False, root_tol, f"alpha_star_{q_tag}"
        )
        _, cos_2a = iv_sin_cos(iv_mul(TWO_IV, a_star))
        g_cvx_star = iv_add(ONE_IV, iv_div(cos_2a, iv_mul(TWO_IV, qt_iv)))
        t_a = iv_tan(a_star)
        rho_cvx_star = iv_sqr(t_a)
        _, cos_a = iv_sin_cos(a_star)
        L_star = iv_div(cos_a, qt_iv)

        # Verify L8 Part (1)(c) strict ordering: 1 < 2/(1+q) < gamma_CVX*(q) < gamma_crit^CVX(q) < 2 - q
        cusp = iv_div(TWO_IV, iv_add(ONE_IV, q_iv))
        gc_cvx = gamma_crit_cvx_iv(q_iv)
        upper = iv_sub(TWO_IV, q_iv)
        check(
            ONE_D < cusp.lo
            and cusp.hi < g_cvx_star.lo
            and g_cvx_star.hi < gc_cvx.lo
            and gc_cvx.hi < upper.lo,
            f"L8 strict ordering failed at q={q_num}/{q_den}",
        )

        # Global outward B&B on ALL L in (0, 1/qt] proving Phi^{CVX}(gamma_CVX*(q), q) within +-1e-10 of rho_CVX*(q)
        chi_stats_0 = dict(CHI_CERT_STATS)
        bnb_iv, nboxes = certify_convex_global_bnb_at_opt(
            q_num, q_den, g_cvx_star, rho_cvx_star, L_star, L_min_str, "1e-10", f"Phi_CVX_opt_q{q_tag}"
        )

        out[f"alpha_star_{q_tag}"] = a_star
        out[f"gamma_cvx_star_{q_tag}"] = g_cvx_star
        out[f"rho_cvx_star_{q_tag}"] = rho_cvx_star
        out[f"phi_cvx_bnb_opt_{q_tag}"] = bnb_iv

        print(f"  [PASS] q={q_num}/{q_den} alpha*       in {fmt_iv(a_star, 20)} (width<={fmt_hi_sci(a_star.width())})")
        print(f"  [PASS] q={q_num}/{q_den} gamma_CVX*   in {fmt_iv(g_cvx_star, 20)} (width<={fmt_hi_sci(g_cvx_star.width())})")
        print(f"  [PASS] q={q_num}/{q_den} rho_CVX*     in {fmt_iv(rho_cvx_star, 20)} (width<={fmt_hi_sci(rho_cvx_star.width())})")
        print(
            f"  [PASS] q={q_num}/{q_den} Phi^CVX B&B  in {fmt_iv(bnb_iv, 14)} "
            f"subset rho_CVX* +- 1e-10 (boxes={nboxes}; {_chi_stats_delta(chi_stats_0)})"
        )

    # Negative control of the in-line chi > 0 certificate used by the B&B above, at a known ray-regime point
    # (NCVX, q = 1/2, gamma = 11/10, L = 19/20): chi(u_hi) < 0 there, so the sweep must certify (0, u_lo]
    # (hard-checked inside eval_point_exact) and must REFUSE to reach u_hi.
    P_nc = ProblemParams(1, 2, iv_rat(11, 10), "ncvx")
    L_nc = Decimal("0.95")
    pt_nc = eval_point_exact(L_nc, P_nc, tol=Decimal("1e-26"))
    check(pt_nc["regime"] == "ray", f"chi>0 negative control: expected a ray point, got {pt_nc['regime']}")
    s_pref = chi_positive_prefix(pt_nc["u0"].hi, DInterval(L_nc, L_nc), P_nc)
    check(
        pt_nc["u0"].lo <= s_pref < pt_nc["u0"].hi,
        f"chi>0 certificate negative control failed: certified prefix {s_pref} vs u_d bracket {pt_nc['u0']}",
    )
    print(
        "  [PASS] chi>0 certificate negative control (NCVX 1/2, 11/10, L=0.95, ray): (0, u_lo] certified, "
        "s_end = u_hi beyond the first zero of chi refused."
    )

    return out


# =============================================================================
# SUITE 3: EXT_B_SUITE_3_L7_L8_ALGEBRA
# =============================================================================

def _int_gcd(a: int, b: int) -> int:
    a = -a if a < 0 else a
    b = -b if b < 0 else b
    while b:
        a, b = b, a % b
    return a


class ExactQ:
    """Pure-integer exact rational (num, den) with zero math/fractions imports."""

    __slots__ = ("n", "d")

    def __init__(self, n: int, d: int = 1) -> None:
        check(isinstance(n, int) and isinstance(d, int) and d != 0, f"Bad ExactQ({n}, {d})")
        if d < 0:
            n, d = -n, -d
        if n == 0:
            self.n = 0
            self.d = 1
        else:
            g = _int_gcd(n, d)
            self.n = n // g
            self.d = d // g

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ExactQ) and self.n == other.n and self.d == other.d

    def __lt__(self, other: "ExactQ") -> bool:
        return self.n * other.d < other.n * self.d

    def __le__(self, other: "ExactQ") -> bool:
        return self.n * other.d <= other.n * self.d

    def __add__(self, o: "ExactQ") -> "ExactQ":
        return ExactQ(self.n * o.d + o.n * self.d, self.d * o.d)

    def __sub__(self, o: "ExactQ") -> "ExactQ":
        return ExactQ(self.n * o.d - o.n * self.d, self.d * o.d)

    def __neg__(self) -> "ExactQ":
        return ExactQ(-self.n, self.d)

    def __mul__(self, o: "ExactQ") -> "ExactQ":
        return ExactQ(self.n * o.n, self.d * o.d)

    def __truediv__(self, o: "ExactQ") -> "ExactQ":
        check(o.n != 0, "ExactQ division by zero")
        return ExactQ(self.n * o.d, self.d * o.n)

    def __repr__(self) -> str:
        return f"{self.n}" if self.d == 1 else f"{self.n}/{self.d}"


Q0 = ExactQ(0)
Q1 = ExactQ(1)


class IntPoly:
    """Exact multivariate polynomial over Z represented as {exp_tuple: coeff}."""

    def __init__(self, terms: dict[tuple[int, ...], int], nvars: int) -> None:
        self.nvars = nvars
        self.terms = {k: v for k, v in terms.items() if v != 0}

    @staticmethod
    def const(c: int, nvars: int) -> "IntPoly":
        return IntPoly({(0,) * nvars: c} if c != 0 else {}, nvars)

    @staticmethod
    def var(idx: int, nvars: int) -> "IntPoly":
        e = [0] * nvars
        e[idx] = 1
        return IntPoly({tuple(e): 1}, nvars)

    def is_zero(self) -> bool:
        return len(self.terms) == 0

    def __add__(self, o: "IntPoly") -> "IntPoly":
        res = dict(self.terms)
        for k, v in o.terms.items():
            res[k] = res.get(k, 0) + v
        return IntPoly(res, self.nvars)

    def __sub__(self, o: "IntPoly") -> "IntPoly":
        res = dict(self.terms)
        for k, v in o.terms.items():
            res[k] = res.get(k, 0) - v
        return IntPoly(res, self.nvars)

    def __neg__(self) -> "IntPoly":
        return IntPoly({k: -v for k, v in self.terms.items()}, self.nvars)

    def __mul__(self, o: "IntPoly") -> "IntPoly":
        res: dict[tuple[int, ...], int] = {}
        for k1, v1 in self.terms.items():
            for k2, v2 in o.terms.items():
                k = tuple(a + b for a, b in zip(k1, k2))
                res[k] = res.get(k, 0) + v1 * v2
        return IntPoly(res, self.nvars)

    def pow(self, e: int) -> "IntPoly":
        res = IntPoly.const(1, self.nvars)
        base = self
        k = e
        while k > 0:
            if k & 1:
                res = res * base
            k >>= 1
            if k:
                base = base * base
        return res

    def mod_pythagorean(self, s_idx: int, c_idx: int) -> "IntPoly":
        """Reduce modulo s^2 = 1 - c^2 so s has degree <= 1 everywhere."""
        cur = dict(self.terms)
        changed = True
        while changed:
            changed = False
            nxt: dict[tuple[int, ...], int] = {}
            for exp, coeff in cur.items():
                if coeff == 0:
                    continue
                if exp[s_idx] >= 2:
                    changed = True
                    e1 = list(exp)
                    e1[s_idx] -= 2
                    t1 = tuple(e1)
                    nxt[t1] = nxt.get(t1, 0) + coeff
                    e2 = list(exp)
                    e2[s_idx] -= 2
                    e2[c_idx] += 2
                    t2 = tuple(e2)
                    nxt[t2] = nxt.get(t2, 0) - coeff
                else:
                    nxt[exp] = nxt.get(exp, 0) + coeff
            cur = nxt
        return IntPoly(cur, self.nvars)


def _fps_add(a: list[ExactQ], b: list[ExactQ], n: int) -> list[ExactQ]:
    return [a[i] + b[i] for i in range(n)]


def _fps_sub(a: list[ExactQ], b: list[ExactQ], n: int) -> list[ExactQ]:
    return [a[i] - b[i] for i in range(n)]


def _fps_mul(a: list[ExactQ], b: list[ExactQ], n: int) -> list[ExactQ]:
    res = [Q0] * n
    for i in range(n):
        if a[i].n == 0:
            continue
        for j in range(n - i):
            if b[j].n != 0:
                res[i + j] = res[i + j] + a[i] * b[j]
    return res


def _fps_inv(a: list[ExactQ], n: int) -> list[ExactQ]:
    check(a[0].n != 0, "FPS invert with zero constant term")
    inv0 = Q1 / a[0]
    res = [Q0] * n
    res[0] = inv0
    for k in range(1, n):
        s = Q0
        for j in range(1, k + 1):
            s = s + a[j] * res[k - j]
        res[k] = (-s) * inv0
    return res


def _fps_compose(f: list[ExactQ], g: list[ExactQ], n: int) -> list[ExactQ]:
    """Evaluate f(g(x)) mod x^n assuming g(0) == 0."""
    check(g[0].n == 0, "FPS compose requires g(0) == 0")
    res = [Q0] * n
    g_pow = [Q1] + [Q0] * (n - 1)
    for k in range(n):
        if f[k].n != 0:
            for i in range(n):
                res[i] = res[i] + f[k] * g_pow[i]
        if k + 1 < n:
            g_pow = _fps_mul(g_pow, g, n)
    return res


def _fps_sqrt(a: list[ExactQ], n: int) -> list[ExactQ]:
    """Square root of a(x) mod x^n when a[0] is a positive rational square (given a[0] = r0^2)."""
    # Find exact integer sqrt of num and den via Newton on integers
    def _isqrt_exact(m: int) -> int:
        check(m >= 0, "Negative _isqrt_exact")
        if m == 0:
            return 0
        x = m
        y = (x + 1) // 2
        while y < x:
            x = y
            y = (x + m // x) // 2
        check(x * x == m, f"{m} is not a perfect square")
        return x

    r0 = ExactQ(_isqrt_exact(a[0].n), _isqrt_exact(a[0].d))
    res = [Q0] * n
    res[0] = r0
    two_r0 = ExactQ(2) * r0
    for k in range(1, n):
        s = Q0
        for j in range(1, k):
            s = s + res[j] * res[k - j]
        res[k] = (a[k] - s) / two_r0
    # Self-verify res^2 == a mod x^n
    check(_fps_mul(res, res, n) == a[:n], "FPS sqrt self-verification failed")
    return res


def run_ext_b_suite_3_l7_l8_algebra() -> None:
    print("--- [EXT_B_SUITE_3_L7_L8_ALGEBRA] Exact L7 Step A/B & L8 q->0+ / q->1- Symbolic Algebra ---")

    # -------------------------------------------------------------------------
    # A. Exact Multivariate Integer Polynomial Identities (L7 Parts 1-4 & L8 Step A/B, Parts 1-3)
    # -------------------------------------------------------------------------
    # 1. L7 Part (1) Branch B quadratic completion:
    #    (1+qt)^2 * [qt*(L - s*)^2 + (R + s* - u)^2] - qt*(1+qt)*(R + L - u)^2 === 0
    #    where (1+qt)*s* = qt*L + u - R
    qt, L, u, R = (IntPoly.var(i, 4) for i in range(4))
    one4 = IntPoly.const(1, 4)
    op_qt = one4 + qt
    Lm_s_scaled = op_qt * L - (qt * L + u - R)  # = R + L - u
    R_p_s_mu_scaled = op_qt * R + (qt * L + u - R) - op_qt * u  # = qt*(R + L - u)
    id_l7_brb = qt * Lm_s_scaled.pow(2) + R_p_s_mu_scaled.pow(2) - qt * op_qt * (R + L - u).pow(2)
    check(id_l7_brb.is_zero(), "L7 Part (1) Branch B quadratic completion failed")

    # 2. L7 Part (2) Step 2.1 concave linearization: (1 - v*v0)^2 - (1 - v^2)*(1 - v0^2) === (v - v0)^2
    v, v0 = IntPoly.var(0, 2), IntPoly.var(1, 2)
    one2 = IntPoly.const(1, 2)
    id_l7_lin = (one2 - v * v0).pow(2) - (one2 - v.pow(2)) * (one2 - v0.pow(2)) - (v - v0).pow(2)
    check(id_l7_lin.is_zero(), "L7 Step 2.1 concave linearization identity failed")

    # 3. L7 Part (2) Step 2.4 involute front horizontal coordinate:
    #    2*p_1(u) = (-2*qt*L*u + qt*u^2) - 2*(s* - u)*qt*(L - u) === (-2*qt*L*s* + qt*s*^2) - qt*(s* - u)^2
    qt, L, u, ss = (IntPoly.var(i, 4) for i in range(4))
    two4 = IntPoly.const(2, 4)
    lhs_p1 = (-(two4 * qt * L * u) + qt * u.pow(2)) - two4 * (ss - u) * qt * (L - u)
    rhs_p1 = (-(two4 * qt * L * ss) + qt * ss.pow(2)) - qt * (ss - u).pow(2)
    check((lhs_p1 - rhs_p1).is_zero(), "L7 Step 2.4 involute front p_1(u) identity failed")

    # 4. L7 Part (3) t-cancellation in smooth-gradient PL margin M_cvx(v):
    #    (-qt*(L - u0 - t))^2 + ca^2 - 2*qt*((qt/2)*(L - u0 - t)^2 + sig*ca) === ca^2 - 2*qt*sig*ca
    qt, dLu, t_v, ca, sig = (IntPoly.var(i, 5) for i in range(5))
    two5 = IntPoly.const(2, 5)
    diff_Lu = dLu - t_v
    M_cvx_poly = (qt * diff_Lu).pow(2) + ca.pow(2) - (qt.pow(2) * diff_Lu.pow(2) + two5 * qt * sig * ca)
    check((M_cvx_poly - (ca.pow(2) - two5 * qt * sig * ca)).is_zero(), "L7 Part (3) t-cancellation failed")

    # 5. L7 Part (4) L->0+ quadratic expansion & beta_cvx identity:
    #    (2 - g)*(1 - q + g*q) - g*q === -(q*g^2 + (1 - 2*q)*g - 2*(1 - q)) = -P_cvx(g, q)
    g, q = IntPoly.var(0, 2), IntPoly.var(1, 2)
    two2 = IntPoly.const(2, 2)
    P_cvx_p = q * g.pow(2) + (one2 - two2 * q) * g - two2 * (one2 - q)
    lhs_beta = (two2 - g) * (one2 - q + g * q) - g * q
    check((lhs_beta + P_cvx_p).is_zero(), "L7 Part (4) beta_cvx / -P_cvx identity failed")
    #    and (1 - x)^2 - (1 - 2*x) === x^2
    x1 = IntPoly.var(0, 1)
    one1 = IntPoly.const(1, 1)
    two1 = IntPoly.const(2, 1)
    check(((one1 - x1).pow(2) - (one1 - two1 * x1) - x1.pow(2)).is_zero(), "L7 Part (4) remainder identity failed")

    # 6. L8 Part (1.3) Step A identities:
    #    6a. X(u) factorization (Eq 1.9): (1 - t^2)*(1 - (1 + t^2)*S) === (1 - S) - t^2*(1 - t^2*S)
    t_p, S_p = IntPoly.var(0, 2), IntPoly.var(1, 2)
    id_stepA_X = (one2 - t_p.pow(2)) * (one2 - (one2 + t_p.pow(2)) * S_p) - (
        (one2 - S_p) - t_p.pow(2) * (one2 - t_p.pow(2) * S_p)
    )
    check(id_stepA_X.is_zero(), "L8 Step A X(u) factorization identity failed")

    #    6b. W'(u) > 0 exact cubic identity: (p + 4*q0)^2*(p + q0) - q0*(3*p + 4*q0)^2 === p^3 > 0
    p_v, q0_v = IntPoly.var(0, 2), IntPoly.var(1, 2)
    three2 = IntPoly.const(3, 2)
    four2 = IntPoly.const(4, 2)
    id_stepA_W = (p_v + four2 * q0_v).pow(2) * (p_v + q0_v) - q0_v * (three2 * p_v + four2 * q0_v).pow(2) - p_v.pow(3)
    check(id_stepA_W.is_zero(), "L8 Step A W'(u) > 0 cubic identity failed")

    #    6c. chi_cvx(s_F) > 0 identity (Eq 1.11):
    #        (1 - (1+t^2)*su^2)*ct + (su*cu + t*su*ct)*(t*su) === cu*(cu*ct + t*su^2) mod (su^2 + cu^2 - 1)
    t_c, su, cu, ct = (IntPoly.var(i, 4) for i in range(4))
    lhs_chi = (one4 - (one4 + t_c.pow(2)) * su.pow(2)) * ct + (su * cu + t_c * su * ct) * (t_c * su)
    rhs_chi = cu * (cu * ct + t_c * su.pow(2))
    check((lhs_chi - rhs_chi).mod_pythagorean(1, 2).is_zero(), "L8 Step A chi_cvx(s_F) > 0 identity failed")

    # 7. L8 Part (1.1) strict ordering identity: (1 + x)*(1 + x^2 - 2*x) === (1 - x)*(1 - x^2)
    id_ord = (one1 + x1) * (one1 + x1.pow(2) - two1 * x1) - (one1 - x1) * (one1 - x1.pow(2))
    check(id_ord.is_zero(), "L8 Part (1.1) strict ordering polynomial identity failed")

    # 8. L8 Part (2.4) Nonconvex G_reg1'(w_1) > 0 (Eq 2.14) and M'(w_1) > 0 exact positive-coefficient identities
    a_v, tw = IntPoly.var(0, 2), IntPoly.var(1, 2)
    nine2 = IntPoly.const(9, 2)
    ten2 = IntPoly.const(10, 2)
    lhs_G = (a_v * (one2 + tw) - two2).pow(2) - four2 * tw * (a_v * (one2 + tw) - one2)
    rhs_G = (a_v - two2).pow(2) + (two2 * a_v * (a_v - four2) + four2) * tw + a_v * (a_v - four2) * tw.pow(2)
    check((lhs_G - rhs_G).is_zero(), "L8 Eq. (2.14) G_reg1'(w1) > 0 identity failed")

    lhs_M = (three2 * tw + one2).pow(2) * (a_v * (tw + one2) - one2) - tw * (a_v * tw + a_v - two2).pow(2)
    rhs_M = (
        a_v * (nine2 - a_v) * tw.pow(3)
        + (nine2 - a_v) * (two2 * a_v - one2) * tw.pow(2)
        + (ten2 - a_v) * (a_v - one2) * tw
        + (a_v - one2)
    )
    check((lhs_M - rhs_M).is_zero(), "L8 Part (2.4) M'(w1) > 0 identity failed")

    # 9. L8 Part (2.6) Well-conditioned Psi'(theta) = 4*theta*cos^2(theta) identity mod (s^2 + c^2 - 1)
    th, st, ct3 = (IntPoly.var(i, 3) for i in range(3))
    one3, two3, four3 = IntPoly.const(1, 3), IntPoly.const(2, 3), IntPoly.const(4, 3)
    psi_prime = -(four3 * ct3.pow(3) * st) + two3 * (th + st * ct3) * (one3 + ct3.pow(2) - st.pow(2))
    check((psi_prime - four3 * th * ct3.pow(2)).mod_pythagorean(1, 2).is_zero(), "L8 Psi'(theta) identity failed")

    # 10. L8 Part (3.1) gamma_split^NCVX(q) < 2/(1+q) algebraic identity:
    #     q*(2 + w)^2 - [4*q + 2*(1 - q) - (3*q + 2*(1 - q))*w^2] === 2*(w + 1)*((1 + q)*w - (1 - q))
    q_v, w_v = IntPoly.var(0, 2), IntPoly.var(1, 2)
    lhs_sp = q_v * (two2 + w_v).pow(2) - (
        four2 * q_v + two2 * (one2 - q_v) - (three2 * q_v + two2 * (one2 - q_v)) * w_v.pow(2)
    )
    rhs_sp = two2 * (w_v + one2) * ((one2 + q_v) * w_v - (one2 - q_v))
    check((lhs_sp - rhs_sp).is_zero(), "L8 Part (3.1) gamma_split^NCVX identity failed")

    # 11. L8 Part (3.4) Nonconvex Branch-B strict monotonicity T_rad^2 - T_lin^2 positive-sum identity:
    #     Clear denominator q^2 * (2q + (1-q)*lam^2)^2:
    #       2*f0 = (q + (1-q)*lam^2)/q,  2*A = (2q + (1-q)*lam^2)/q,
    #       R^2 - 4*w^2 = (2/q)*(2q + (1-q)*lam^2 - (1+q)*w^2),
    #       T_rad^2 = ((q + (1-q)*lam^2)^2 / (2q + (1-q)*lam^2)^2) * (2/q) * (2q + (1-q)*lam^2 - (1+q)*w^2) * (1 - lam^2)
    #       T_lin^2 = lam^2 * w^2 * (1 - lam^2)^2 * (1 - q)^2 / (2q + (1-q)*lam^2)^2
    #     Multiply by q*(2q + (1-q)*lam^2)^2 and check equals:
    #       (1 - lam^2)*(2q + (1-q)*lam^2)*[q*(1-lam^2)*(2q + 3*(1-q)*lam^2) + (lam^2 - w^2)*(q*(1+q) + lam^2*(1-q)*(2+q))]
    q3, lam3, w3 = (IntPoly.var(i, 3) for i in range(3))
    three3 = IntPoly.const(3, 3)
    omq = one3 - q3
    oml2 = one3 - lam3.pow(2)
    D3 = two3 * q3 + omq * lam3.pow(2)
    lhs_brb = two3 * (q3 + omq * lam3.pow(2)).pow(2) * (D3 - (one3 + q3) * w3.pow(2)) * oml2 - (
        q3 * lam3.pow(2) * w3.pow(2) * oml2.pow(2) * omq.pow(2)
    )
    rhs_brb = (
        oml2
        * D3
        * (
            q3 * oml2 * (two3 * q3 + three3 * omq * lam3.pow(2))
            + (lam3.pow(2) - w3.pow(2)) * (q3 * (one3 + q3) + lam3.pow(2) * omq * (two3 + q3))
        )
    )
    check((lhs_brb - rhs_brb).is_zero(), "L8 Part (3.4) Nonconvex Branch-B monotonicity identity failed")

    # 12. Direct 85-digit DInterval global verification of L8 Step A inequalities W(u) > 0, chi_cvx(s_F) > 0, D(u) <= 0
    #     across the ENTIRE interval u in [0, pi/2] (zero excluded window) at q = 1/2 and q = 1/4
    stepA_cover_counts: list[tuple[int, int, int, int, int, int]] = []
    for q_num, q_den in ((1, 2), (1, 4)):
        qt_iv = iv_rat(q_num, q_den - q_num)

        def _g_a(a: DInterval, _qt: DInterval = qt_iv) -> DInterval:
            return iv_sub(iv_sub(PI_QUARTER_IV, a), iv_mul(_qt, iv_tan(a)))

        def _gp_a(a: DInterval, _qt: DInterval = qt_iv) -> DInterval:
            _, ca = iv_sin_cos(a)
            return iv_neg(iv_add(ONE_IV, iv_mul(_qt, iv_div(ONE_IV, iv_sqr(ca)))))

        a_st = certify_unique_monotone_root(
            _g_a, _gp_a, Decimal("0.01"), Decimal("0.78"), False, Decimal("1e-50"), f"StepA_alpha_{q_num}_{q_den}"
        )
        t_iv = iv_tan(a_st)
        t2 = iv_sqr(t_iv)
        one_m_t2 = iv_sub(ONE_IV, t2)
        one_p_t2 = iv_add(ONE_IV, t2)
        u_st = iv_sub(PI_HALF_IV, a_st)
        # Rigorous interval COVER of the ENTIRE interval u in [0, pi/2] (superset: up to PI_HALF_IV.hi) with
        # ZERO excluded window, by adaptive bisection:
        #   (W')  2*qt*(1+t^2)*cos(theta)*W'(u) = A*cos(theta) + B > 0 and cos(theta) > 0   on [0, pi/2];
        #         with W(0) = 0 this gives W > 0 on (0, pi/2] (mean value theorem).
        #   (chi) chi_cvx(s_F) = X*cos(theta) + Y*sin(theta) > 0                             on [0, pi/2];
        #   (D)   D(u) = (X^2 + Y^2 - t^2)/2 < 0  on [0, u_left_end] and [u_right_start, pi/2];
        #   (D'') D''(u) = (g'(u)*W(u) + g(u)*W'(u))/qt < 0 on [u_left_end, u_right_start] containing u*
        #         (formula derived symbolically in code/derive_identities.py item L8A-D2). With the symbolic
        #         identities D(u*) = 0 and D'(u*) = 0 (also checked as 0-containing enclosures at u_st), strict
        #         concavity D'' < 0 certifies D(u) <= 0 on [u_left_end, u_right_start] (strictly < 0 for u != u*).
        def _stepA_box(ub: DInterval) -> dict[str, DInterval]:
            su, cu = iv_sin_cos(ub)
            th = iv_asin(iv_mul(t_iv, su))
            st, ct = iv_sin_cos(th)
            q0 = iv_mul(t2, iv_sqr(cu))
            A_b = iv_add(one_m_t2, iv_mul(FOUR_IV, q0))
            B_b = iv_neg(iv_mul(iv_mul(t_iv, cu), iv_add(iv_mul(THREE_IV, one_m_t2), iv_mul(FOUR_IV, q0))))
            X_b = iv_div(iv_mul(one_m_t2, iv_sub(iv_div(ONE_IV, one_p_t2), iv_sqr(su))), iv_mul(TWO_IV, qt_iv))
            Y_b = iv_div(iv_sub(iv_add(ub, iv_mul(su, cu)), iv_add(th, iv_mul(st, ct))), iv_mul(TWO_IV, qt_iv))
            W_b = iv_sub(
                Y_b,
                iv_div(
                    iv_mul(one_m_t2, iv_add(iv_mul(su, cu), iv_mul(st, ct))),
                    iv_mul(TWO_IV, iv_mul(qt_iv, one_p_t2)),
                ),
            )
            Wp_num = iv_add(iv_mul(A_b, ct), B_b)
            Wp_b = iv_div(Wp_num, iv_mul(TWO_IV, iv_mul(qt_iv, iv_mul(one_p_t2, ct))))
            g_b = iv_mul(cu, iv_sub(cu, iv_mul(t_iv, ct)))
            gp_b = iv_mul(
                su,
                iv_add(
                    iv_add(iv_neg(iv_mul(TWO_IV, cu)), iv_mul(t_iv, ct)),
                    iv_div(iv_mul(iv_mul(t_iv, t2), iv_sqr(cu)), ct),
                ),
            )
            Dp_b = iv_div(iv_mul(g_b, W_b), qt_iv)
            Dpp_b = iv_div(iv_add(iv_mul(gp_b, W_b), iv_mul(g_b, Wp_b)), qt_iv)
            return {
                "Wp_num": Wp_num,
                "ct": ct,
                "chi": iv_add(iv_mul(X_b, ct), iv_mul(Y_b, st)),
                "D": iv_mul(HALF_IV, iv_sub(iv_add(iv_sqr(X_b), iv_sqr(Y_b)), t2)),
                "Dp": Dp_b,
                "Dpp": Dpp_b,
            }

        def _stepA_cover(lo_d: Decimal, hi_d: Decimal, pred, what: str) -> int:
            n_boxes = 0
            stack_u: list[tuple[Decimal, Decimal, int]] = [(lo_d, hi_d, 0)]
            while stack_u:
                ua, ub, depth = stack_u.pop()
                if pred(_stepA_box(DInterval(ua, ub))):
                    n_boxes += 1
                    continue
                um_d = DInterval(ua, ub).mid_dec()
                check(depth < 60 and ua < um_d < ub and n_boxes + len(stack_u) < 200000,
                      f"L8 Step A cover of {what} failed on u-box [{ua}, {ub}] for q={q_num}/{q_den}")
                stack_u.append((um_d, ub, depth + 1))
                stack_u.append((ua, um_d, depth + 1))
            return n_boxes

        u_top = PI_HALF_IV.hi
        margin_u = Decimal("0.05")
        u_left_end = CTX_LO.subtract(u_st.lo, margin_u)
        u_right_start = CTX_HI.add(u_st.hi, margin_u)
        check(
            ZERO_D < u_left_end < u_st.lo and u_st.hi < u_right_start < PI_HALF_IV.lo,
            f"L8 Step A: u* +/- 1/20 invalid for q={q_num}/{q_den}",
        )
        n_wp = _stepA_cover(ZERO_D, u_top, lambda r: r["Wp_num"].lo > ZERO_D and r["ct"].lo > ZERO_D, "W' > 0")
        n_chi = _stepA_cover(ZERO_D, u_top, lambda r: r["chi"].lo > ZERO_D, "chi_cvx(s_F) > 0")
        n_dl = _stepA_cover(ZERO_D, u_left_end, lambda r: r["D"].hi < ZERO_D, "D < 0 left of u*")
        n_dpp = _stepA_cover(u_left_end, u_right_start, lambda r: r["Dpp"].hi < ZERO_D, "D'' < 0 on u* window")
        n_dr = _stepA_cover(u_right_start, u_top, lambda r: r["D"].hi < ZERO_D, "D < 0 right of u*")
        # D(u*) = 0 and D'(u*) = 0 as enclosures (exact vanishing derived symbolically in derive_identities.py)
        st_ust = _stepA_box(u_st)
        check(st_ust["D"].contains_zero(), f"L8 Step A: D(u*) enclosure excludes 0 for q={q_num}/{q_den}")
        check(st_ust["Dp"].contains_zero(), f"L8 Step A: D'(u*) enclosure excludes 0 for q={q_num}/{q_den}")
        stepA_cover_counts.append((q_num, q_den, n_wp, n_chi, n_dl + n_dr, n_dpp))

        # Exact endpoint L = L_max (u = pi/2, sin u = 1, cos u = 0, theta = asin(t), cos(theta) = sqrt(1 - t^2))
        th_end = iv_asin(t_iv)
        ct_end = iv_sqrt(one_m_t2)
        X_end = iv_neg(iv_div(iv_mul(t2, one_m_t2), iv_mul(TWO_IV, iv_mul(qt_iv, one_p_t2))))
        Y_end = iv_div(iv_sub(PI_HALF_IV, iv_add(th_end, iv_mul(t_iv, ct_end))), iv_mul(TWO_IV, qt_iv))
        W_end = iv_sub(Y_end, iv_div(iv_mul(one_m_t2, iv_mul(t_iv, ct_end)), iv_mul(TWO_IV, iv_mul(qt_iv, one_p_t2))))
        chi_end = iv_add(iv_mul(X_end, ct_end), iv_mul(Y_end, t_iv))
        D_end = iv_mul(HALF_IV, iv_sub(iv_add(iv_sqr(X_end), iv_sqr(Y_end)), t2))
        check(W_end.lo > ZERO_D and chi_end.lo > ZERO_D and D_end.hi < ZERO_D,
              f"L8 Step A endpoint u=pi/2 check failed for q={q_num}/{q_den}")

    # Scope note: for q in {1/2, 1/4} the cover above is rigorous on ALL of [0, pi/2] (zero excluded window):
    # W' > 0, chi_cvx(s_F) > 0, D < 0 outside [u* - 1/20, u* + 1/20], and D'' < 0 on [u* - 1/20, u* + 1/20]
    # (which with D(u*) = D'(u*) = 0 gives D(u) <= 0 everywhere on [0, pi/2], strict for u != u*). The statement
    # for every q in (0, 1) is the symbolic derivation in code/derive_identities.py plus elementary sign steps.
    cover_txt = "; ".join(
        f"q={qn}/{qd}: {nw} boxes (W'>0), {nc} boxes (chi>0), {nd} boxes (D<0 off u*), {nd2} boxes (D''<0 on u* window)"
        for qn, qd, nw, nc, nd, nd2 in stepA_cover_counts
    )
    print("  [PASS] 11 groups of exact multivariate Z-polynomial identities (L7 Parts 1-4 & L8 Step A/B, Parts 1-3; "
          "transcribed rearrangement steps) + FULL rigorous interval cover of L8 Step A on all of u in [0, pi/2] "
          f"(zero excluded window) for q in {{1/2, 1/4}}: W'(u) > 0 (hence W > 0 on (0, pi/2] since W(0) = 0), "
          f"chi_cvx(s_F) > 0, D(u) < 0 outside [u* - 1/20, u* + 1/20], and D''(u) < 0 on [u* - 1/20, u* + 1/20] "
          f"(with D(u*) = D'(u*) = 0, giving D <= 0 on all of [0, pi/2]) [{cover_txt}].")

    # -------------------------------------------------------------------------
    # B. Exact Rational Formal Power Series for L8 q -> 0+ and q = 1 - eps -> 1-
    # -------------------------------------------------------------------------
    # B1. L8 Eq. (2.1) exact integer rational verification for u* in (14/5, 29/10) and c_NCVX
    lhs_u_lo = (
        ExactQ(7, 5)
        - ExactQ(15, 28)
        + ExactQ(2) * (ExactQ(5, 14) - ExactQ(125, 8232) + ExactQ(3125, 2689120))
        - ExactQ(31415, 20000)
    )
    check(lhs_u_lo == ExactQ(-4078793, 201684000) and lhs_u_lo < Q0, f"L8 phi(14/5) bound mismatch: {lhs_u_lo}")
    lhs_u_hi = (
        ExactQ(29, 20)
        - ExactQ(15, 29)
        + ExactQ(2) * (ExactQ(10, 29) - ExactQ(1000, 73167))
        - ExactQ(11, 7)
    )
    check(lhs_u_hi == ExactQ(242261, 10243380) and Q0 < lhs_u_hi, f"L8 phi(29/10) bound mismatch: {lhs_u_hi}")
    a_lo = ExactQ(14, 5) * ExactQ(14, 5)
    a_hi = ExactQ(29, 10) * ExactQ(29, 10)
    c_lo_q = (a_lo - ExactQ(2) - ExactQ(3) / a_lo) / ExactQ(2)
    c_hi_q = (a_hi - ExactQ(2) - ExactQ(3) / a_hi) / ExactQ(2)
    check(c_lo_q == ExactQ(26741, 9800) and ExactQ(8, 3) < c_lo_q, f"L8 c_NCVX lower rational mismatch: {c_lo_q}")
    check(c_hi_q == ExactQ(509081, 168200) and c_hi_q < ExactQ(303, 100), f"L8 c_NCVX upper rational mismatch: {c_hi_q}")

    # B2. L8 q -> 0+ exact power series in Q[[q]] / (q^6):
    #     Solve F(q, delta) = (1 - q)*delta*(1 + tan(delta)) - q*(1 - tan(delta)) = 0
    N = 6
    tan_series = [Q0, Q1, Q0, ExactQ(1, 3), Q0, ExactQ(2, 15)]
    one_m_q = [Q1, -Q1, Q0, Q0, Q0, Q0]
    q_fps = [Q0, Q1, Q0, Q0, Q0, Q0]
    one_fps = [Q1, Q0, Q0, Q0, Q0, Q0]

    delta_s = [Q0] * N
    for deg in range(1, N):
        # Solve for delta_s[deg] using the coefficient of q^deg in (1-q)*delta*(1+tan(delta)) - q*(1-tan(delta)) = 0
        # Since coefficient of delta_s[deg] is 1, negate the residual with delta_s[deg]=0.
        td = _fps_compose(tan_series, delta_s, N)
        resid = _fps_sub(
            _fps_mul(_fps_mul(one_m_q, delta_s, N), _fps_add(one_fps, td, N), N),
            _fps_mul(q_fps, _fps_sub(one_fps, td, N), N),
            N,
        )
        delta_s[deg] = -resid[deg]

    # Verify residual vanishes identically mod q^6
    tan_delta = _fps_compose(tan_series, delta_s, N)
    resid_final = _fps_sub(
        _fps_mul(_fps_mul(one_m_q, delta_s, N), _fps_add(one_fps, tan_delta, N), N),
        _fps_mul(q_fps, _fps_sub(one_fps, tan_delta, N), N),
        N,
    )
    check(resid_final == [Q0] * N, f"L8 q->0+ implicit equation residual nonzero: {resid_final}")

    # Check exact coefficients from L8 Section 1.4:
    check(delta_s[:5] == [Q0, Q1, -Q1, ExactQ(3), ExactQ(-29, 3)], f"delta(q) series mismatch: {delta_s[:5]}")
    check(tan_delta[:5] == [Q0, Q1, -Q1, ExactQ(10, 3), ExactQ(-32, 3)], f"tan(delta) mismatch: {tan_delta[:5]}")
    tan_alpha = _fps_mul(_fps_sub(one_fps, tan_delta, N), _fps_inv(_fps_add(one_fps, tan_delta, N), N), N)
    check(tan_alpha[:4] == [Q1, ExactQ(-2), ExactQ(4), ExactQ(-38, 3)], f"tan(alpha) mismatch: {tan_alpha[:4]}")
    rho_cvx_s = _fps_mul(tan_alpha, tan_alpha, N)
    check(rho_cvx_s[:4] == [Q1, ExactQ(-4), ExactQ(12), ExactQ(-124, 3)], f"rho_CVX*(q) mismatch: {rho_cvx_s[:4]}")

    # gamma_CVX*(q) = 1 + ((1-q)/(2q)) * (2*tan(delta)/(1 + tan^2(delta))) = 1 + (1-q)*(tan(delta)/q)/(1 + tan^2(delta))
    td_over_q = tan_delta[1:] + [Q0]  # valid mod q^(N-1) = q^5
    sin2d_over_2q = _fps_mul(td_over_q, _fps_inv(_fps_add(one_fps, _fps_mul(tan_delta, tan_delta, N), N), N), N)
    gamma_cvx_s = _fps_add(one_fps, _fps_mul(one_m_q, sin2d_over_2q, N), N)
    check(gamma_cvx_s[:4] == [ExactQ(2), ExactQ(-2), ExactQ(10, 3), ExactQ(-10)], f"gamma_CVX*(q) mismatch: {gamma_cvx_s[:4]}")

    # B3. L8 Section 2.5 cusp 8/3 series in z = 1/w_1:
    #     z*u(z) = sqrt(9 + 8*z^2),  atan(z) - atan(1/u) = atan(z) - atan(z / (z*u))
    #     z*Delta = (z*u - 1) - z*(atan(z) - atan(1/u))
    #     H_1(2, 1/z) = [8*(z^2 + 1) - 2*(z*Delta)^2] / z^2 = 8/3 + (8/81)*z^2 + O(z^4)
    Nz = 6
    rad_z = [ExactQ(9), Q0, ExactQ(8), Q0, Q0, Q0]
    zu = _fps_sqrt(rad_z, Nz)
    check(zu[:5] == [ExactQ(3), Q0, ExactQ(4, 3), Q0, ExactQ(-8, 27)], f"z*u(z) mismatch: {zu[:5]}")
    atan_s = [Q0, Q1, Q0, ExactQ(-1, 3), Q0, ExactQ(1, 5)]
    z_fps = [Q0, Q1, Q0, Q0, Q0, Q0]
    inv_u = _fps_mul(z_fps, _fps_inv(zu, Nz), Nz)  # 1/u = z / (z*u)
    atan_diff = _fps_sub(_fps_compose(atan_s, z_fps, Nz), _fps_compose(atan_s, inv_u, Nz), Nz)
    check(atan_diff[:5] == [Q0, ExactQ(2, 3), Q0, ExactQ(-14, 81), Q0], f"atan(z)-atan(1/u) mismatch: {atan_diff[:5]}")
    z_Delta = _fps_sub(_fps_sub(zu, [Q1] + [Q0] * (Nz - 1), Nz), _fps_mul(z_fps, atan_diff, Nz), Nz)
    check(z_Delta[:5] == [ExactQ(2), Q0, ExactQ(2, 3), Q0, ExactQ(-10, 81)], f"z*Delta mismatch: {z_Delta[:5]}")
    num_H1 = _fps_sub([ExactQ(8), Q0, ExactQ(8), Q0, Q0, Q0], _fps_mul([ExactQ(2)] + [Q0] * (Nz - 1), _fps_mul(z_Delta, z_Delta, Nz), Nz), Nz)
    check(num_H1[0] == Q0 and num_H1[1] == Q0, f"H1 z^-2/z^-1 cancellation failed: {num_H1}")
    H1_z = num_H1[2:]  # coefficients of z^0, z^1, z^2, z^3
    check(H1_z[:3] == [ExactQ(8, 3), Q0, ExactQ(8, 81)], f"H1(2, 1/z) mismatch: {H1_z[:3]}")

    # B4. L8 q = 1 - eps -> 1- exact symbolic series in Q[P][[eps]] / (eps^8), where P = pi/4:
    #     Set Y(t) = tan(alpha) / P with t = P*eps? Even cleaner: write y(eps) = sum_{k=1}^7 c_k * P^k * eps^k!
    #     Notice y = P*eps + eps*(y - atan(y)) = P*eps + eps*(y^3/3 - y^5/5 + y^7/7 - ...).
    #     Check homogeneity! In y_bar(eps) where y = sum a_{k,j} P^j eps^k, let's solve directly in Q[P][[eps]]!
    #     Represent each coefficient of eps^k as a polynomial in P (list of ExactQ of length 8).
    Ne = 8

    def _p_add(u: list[ExactQ], v: list[ExactQ]) -> list[ExactQ]:
        return [u[i] + v[i] for i in range(Ne)]

    def _p_sub(u: list[ExactQ], v: list[ExactQ]) -> list[ExactQ]:
        return [u[i] - v[i] for i in range(Ne)]

    def _p_mul(u: list[ExactQ], v: list[ExactQ]) -> list[ExactQ]:
        res = [Q0] * Ne
        for i in range(Ne):
            if u[i].n == 0:
                continue
            for j in range(Ne - i):
                if v[j].n != 0:
                    res[i + j] = res[i + j] + u[i] * v[j]
        return res

    def _p_scale(u: list[ExactQ], c: ExactQ) -> list[ExactQ]:
        return [x * c for x in u]

    def _s_mul(A: list[list[ExactQ]], B: list[list[ExactQ]]) -> list[list[ExactQ]]:
        res = [[Q0] * Ne for _ in range(Ne)]
        for i in range(Ne):
            for j in range(Ne - i):
                res[i + j] = _p_add(res[i + j], _p_mul(A[i], B[j]))
        return res

    P_poly = [Q0, Q1] + [Q0] * (Ne - 2)  # P = pi / 4
    y_ser = [[Q0] * Ne for _ in range(Ne)]
    y_ser[1] = list(P_poly)  # y = P*eps + ...
    # Iterate fixed-point equation y = P*eps + eps*(y^3/3 - y^5/5 + y^7/7) 7 times -> exact mod eps^8
    for _ in range(7):
        y2 = _s_mul(y_ser, y_ser)
        y3 = _s_mul(y2, y_ser)
        y5 = _s_mul(y3, y2)
        y7 = _s_mul(y5, y2)
        nxt = [[Q0] * Ne for _ in range(Ne)]
        nxt[1] = list(P_poly)
        for k in range(1, Ne):
            term = _p_add(
                _p_sub(_p_scale(y3[k - 1], ExactQ(1, 3)), _p_scale(y5[k - 1], ExactQ(1, 5))),
                _p_scale(y7[k - 1], ExactQ(1, 7)),
            )
            nxt[k] = _p_add(nxt[k], term)
        y_ser = nxt

    # Verify exact coefficients of tan(alpha) in powers of pi (converting P^j = pi^j / 4^j):
    # tan(alpha) = (pi/4)*eps + (pi^3/192)*eps^4 - (pi^5/5120)*eps^6 + O(eps^7)
    def _expect_monomial(deg_p: int, coeff_in_pi: ExactQ) -> list[ExactQ]:
        # coeff_in_pi * pi^deg_p = (coeff_in_pi * 4^deg_p) * P^deg_p
        arr = [Q0] * Ne
        arr[deg_p] = coeff_in_pi * ExactQ(4 ** deg_p)
        return arr

    check(y_ser[0] == [Q0] * Ne, "y_ser[0] != 0")
    check(y_ser[1] == _expect_monomial(1, ExactQ(1, 4)), f"y_ser[1] mismatch: {y_ser[1]}")
    check(y_ser[2] == [Q0] * Ne and y_ser[3] == [Q0] * Ne, "y_ser[2..3] != 0")
    check(y_ser[4] == _expect_monomial(3, ExactQ(1, 192)), f"y_ser[4] mismatch: {y_ser[4]}")
    check(y_ser[5] == [Q0] * Ne, "y_ser[5] != 0")
    check(y_ser[6] == _expect_monomial(5, ExactQ(-1, 5120)), f"y_ser[6] mismatch: {y_ser[6]}")

    # Square and multiply by 4/eps^2: rho_CVX*(1 - eps) / (eps/2)^2 = 4*(y/eps)^2
    y_sq = _s_mul(y_ser, y_ser)
    ratio_1m = [_p_scale(y_sq[k + 2], ExactQ(4)) for k in range(6)]
    check(ratio_1m[0] == _expect_monomial(2, ExactQ(1, 4)), f"pi^2/4 leading term mismatch: {ratio_1m[0]}")
    check(ratio_1m[1] == [Q0] * Ne and ratio_1m[2] == [Q0] * Ne, "ratio_1m[1..2] != 0")
    check(ratio_1m[3] == _expect_monomial(4, ExactQ(1, 96)), f"pi^4/96 eps^3 term mismatch: {ratio_1m[3]}")
    check(ratio_1m[4] == [Q0] * Ne, "ratio_1m[4] != 0")
    check(ratio_1m[5] == _expect_monomial(6, ExactQ(-1, 2560)), f"-pi^6/2560 eps^5 term mismatch: {ratio_1m[5]}")

    # B5. MAIN phase-boundary series as q -> 0+ and q = 1 - eps -> 1-
    #     gamma_cusp(q) = 2/(1+q),  gamma_crit^CVX(q) = 1 + 2(1-q)/(1+sqrt(1+4q-4q^2)),
    #     gamma_crit^NCVX(q) = (1 + sqrt((9-7q)/(1+q)))/2
    N4 = 4
    one_p_q = [Q1, Q1, Q0, Q0]
    g_cusp_0 = _fps_mul([ExactQ(2), Q0, Q0, Q0], _fps_inv(one_p_q, N4), N4)
    check(g_cusp_0 == [ExactQ(2), ExactQ(-2), ExactQ(2), ExactQ(-2)], f"gamma_cusp(q->0+) mismatch: {g_cusp_0}")
    sq_cvx_0 = _fps_sqrt([Q1, ExactQ(4), ExactQ(-4), Q0], N4)
    g_cvx_0 = _fps_add(
        [Q1, Q0, Q0, Q0],
        _fps_mul([ExactQ(2), ExactQ(-2), Q0, Q0], _fps_inv(_fps_add([Q1, Q0, Q0, Q0], sq_cvx_0, N4), N4), N4),
        N4,
    )
    check(g_cvx_0 == [ExactQ(2), ExactQ(-2), ExactQ(4), ExactQ(-12)], f"gamma_crit^CVX(q->0+) mismatch: {g_cvx_0}")
    sq_ncvx_0 = _fps_sqrt(_fps_mul([ExactQ(9), ExactQ(-7), Q0, Q0], _fps_inv(one_p_q, N4), N4), N4)
    g_ncvx_0 = _fps_mul([ExactQ(1, 2), Q0, Q0, Q0], _fps_add([Q1, Q0, Q0, Q0], sq_ncvx_0, N4), N4)
    check(
        g_ncvx_0 == [ExactQ(2), ExactQ(-4, 3), ExactQ(20, 27), ExactQ(-164, 243)],
        f"gamma_crit^NCVX(q->0+) mismatch: {g_ncvx_0}",
    )

    # q = 1 - eps -> 1-
    two_m_e = [ExactQ(2), -Q1, Q0, Q0]
    g_cusp_1 = _fps_mul([ExactQ(2), Q0, Q0, Q0], _fps_inv(two_m_e, N4), N4)
    check(g_cusp_1 == [Q1, ExactQ(1, 2), ExactQ(1, 4), ExactQ(1, 8)], f"gamma_cusp(1-eps) mismatch: {g_cusp_1}")
    sq_cvx_1 = _fps_sqrt([Q1, ExactQ(4), ExactQ(-4), Q0], N4)
    g_cvx_1 = _fps_add(
        [Q1, Q0, Q0, Q0],
        _fps_mul([Q0, ExactQ(2), Q0, Q0], _fps_inv(_fps_add([Q1, Q0, Q0, Q0], sq_cvx_1, N4), N4), N4),
        N4,
    )
    check(g_cvx_1 == [Q1, Q1, -Q1, ExactQ(3)], f"gamma_crit^CVX(1-eps) mismatch: {g_cvx_1}")
    sq_ncvx_1 = _fps_sqrt(_fps_mul([ExactQ(2), ExactQ(7), Q0, Q0], _fps_inv(two_m_e, N4), N4), N4)
    g_ncvx_1 = _fps_mul([ExactQ(1, 2), Q0, Q0, Q0], _fps_add([Q1, Q0, Q0, Q0], sq_ncvx_1, N4), N4)
    check(g_ncvx_1 == [Q1, Q1, ExactQ(-1, 2), ExactQ(5, 4)], f"gamma_crit^NCVX(1-eps) mismatch: {g_ncvx_1}")

    # B6. Direct 85-digit DInterval asymptotic cross-check at q = 10^{-4} and eps = 10^{-3}
    #     Check q -> 0+ series at q = 1/10000
    q_tiny = iv_rat(1, 10000)
    qt_tiny = iv_rat(1, 9999)

    def _g_tiny(a: DInterval) -> DInterval:
        return iv_sub(iv_sub(PI_QUARTER_IV, a), iv_mul(qt_tiny, iv_tan(a)))

    def _gp_tiny(a: DInterval) -> DInterval:
        _, ca = iv_sin_cos(a)
        return iv_neg(iv_add(ONE_IV, iv_mul(qt_tiny, iv_div(ONE_IV, iv_sqr(ca)))))

    a_tiny = certify_unique_monotone_root(
        _g_tiny, _gp_tiny, Decimal("0.78"), Decimal("0.78539"), False, Decimal("1e-45"), "alpha_q_1e-4"
    )
    rho_tiny = iv_sqr(iv_tan(a_tiny))
    _, cos_2at = iv_sin_cos(iv_mul(TWO_IV, a_tiny))
    gam_tiny = iv_add(ONE_IV, iv_div(cos_2at, iv_mul(TWO_IV, qt_tiny)))
    rho_ser = iv_sub(
        iv_add(iv_sub(ONE_IV, iv_mul(FOUR_IV, q_tiny)), iv_mul(iv_int(12), iv_sqr(q_tiny))),
        iv_mul(iv_rat(124, 3), iv_pow_int(q_tiny, 3)),
    )
    gam_ser = iv_sub(
        iv_add(iv_sub(TWO_IV, iv_mul(TWO_IV, q_tiny)), iv_mul(iv_rat(10, 3), iv_sqr(q_tiny))),
        iv_mul(iv_int(10), iv_pow_int(q_tiny, 3)),
    )
    check(iv_abs(iv_sub(rho_tiny, rho_ser)).hi < Decimal("1e-13"), "q->0+ rho_CVX* numerical cross-check failed")
    check(iv_abs(iv_sub(gam_tiny, gam_ser)).hi < Decimal("1e-13"), "q->0+ gamma_CVX* numerical cross-check failed")

    #     Check q = 1 - eps -> 1- series at eps = 1/1000 (q = 999/1000)
    eps_t = iv_rat(1, 1000)
    qt_1m = iv_rat(999, 1)

    def _g_1m(a: DInterval) -> DInterval:
        return iv_sub(iv_sub(PI_QUARTER_IV, a), iv_mul(qt_1m, iv_tan(a)))

    def _gp_1m(a: DInterval) -> DInterval:
        _, ca = iv_sin_cos(a)
        return iv_neg(iv_add(ONE_IV, iv_mul(qt_1m, iv_div(ONE_IV, iv_sqr(ca)))))

    a_1m = certify_unique_monotone_root(
        _g_1m, _gp_1m, Decimal("0.0005"), Decimal("0.001"), False, Decimal("1e-45"), "alpha_eps_1e-3"
    )
    scaled_1m = iv_div(iv_sqr(iv_tan(a_1m)), iv_sqr(iv_div(eps_t, TWO_IV)))
    pi2 = iv_sqr(PI_IV)
    pi4 = iv_sqr(pi2)
    pi6 = iv_mul(pi4, pi2)
    ser_1m = iv_sub(
        iv_add(iv_div(pi2, FOUR_IV), iv_mul(iv_div(pi4, iv_int(96)), iv_pow_int(eps_t, 3))),
        iv_mul(iv_div(pi6, iv_int(2560)), iv_pow_int(eps_t, 5)),
    )
    check(iv_abs(iv_sub(scaled_1m, ser_1m)).hi < Decimal("1e-16"), "q->1- pi^2/4 series numerical cross-check failed")

    print(
        "  [PASS] Exact formal power series certified: L8 q->0+ (rho_CVX* = 1 - 4q + 12q^2 - 124/3 q^3, "
        "gamma_CVX* = 2 - 2q + 10/3 q^2 - 10q^3, cusp H1 = 8/3 + 8/81 z^2), "
        "L8 q->1- (pi^2/4 + pi^4/96 eps^3 - pi^6/2560 eps^5), L8 Eq. (2.1) rationals, MAIN boundaries, & 85-digit cross-checks."
    )


# =============================================================================
# MAIN ENTRYPOINT
# =============================================================================

def _git_head() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out if out else "N/A"
    except Exception:
        return "N/A"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    t0 = time.monotonic_ns()
    script_path = os.path.abspath(__file__)
    sha256 = ast_zero_float_self_audit(script_path)

    print("================================================================================")
    print("STACK B ADDITIVE EXTENSION VERIFIER (code/verify_cross_check_ext.py)")
    print("================================================================================")
    print(f"  Script      : {script_path}")
    print(f"  SHA-256     : {sha256}")
    print(f"  Host        : {socket.gethostname()}")
    print(f"  Platform    : {platform.platform()}")
    print(f"  Python      : {sys.version.splitlines()[0]}")
    print(f"  Git Commit  : {_git_head()}")
    print(f"  Backend     : Pure Python decimal.Decimal ({PREC}-digit ROUND_FLOOR / ROUND_CEILING)")
    print(f"  Float Audit : PASSED (0 float literals, 0 float() calls, 0 external math libs)")
    print("================================================================================")

    run_ext_b_suite_0_self_audit(script_path)
    witness_res = run_ext_b_suite_1_l7_witnesses()
    const_res = run_ext_b_suite_2_l8_constants()
    run_ext_b_suite_3_l7_l8_algebra()

    # Re-confirm default context traps stayed active throughout entire run
    check(
        decimal.getcontext().traps[decimal.Inexact] and decimal.getcontext().traps[decimal.Rounded],
        "Default Decimal context Inexact/Rounded traps were disabled during execution!",
    )

    print("--- [SUMMARY] Strictly Outward-Rounded Key Certified Intervals (16-dp / 20-dp) ---")
    for k, iv in witness_res.items():
        print(f"  {k:38s}: {fmt_iv(iv, 14)}")
    for k, iv in const_res.items():
        dp = 14 if "bnb" in k else 20
        print(f"  {k:38s}: {fmt_iv(iv, dp)}")

    elapsed_ms = (time.monotonic_ns() - t0) // 1_000_000
    sec = elapsed_ms // 1000
    rem = elapsed_ms % 1000
    print("================================================================================")
    print(
        f"ALL 4/4 STACK B EXTENSION SUITES PASSED "
        f"(0 failures, {CHECKS_PASSED} check() calls -- mostly interval-arithmetic guards "
        f"[nonzero divisor, sqrt post-verification, domain] and polygon cross-products, not theorem-level claims; "
        f"{sec}.{rem:03d}s)"
    )
    print("================================================================================")


if __name__ == "__main__":
    main()
