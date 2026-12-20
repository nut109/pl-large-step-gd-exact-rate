#!/usr/bin/env python3
"""
Independent Stack B Cross-Check Verifier (code/verify_cross_check.py)
======================================================================
Tier-1 Dual-Stack Zero-Float Computer-Assisted Proof (CAP) — Stack B.

Arithmetic Backend:
  - 85-digit directed-rounding decimal.Decimal outward interval arithmetic
    (ROUND_FLOOR / ROUND_CEILING), with ZERO IEEE-754 floats, ZERO math/fractions/
    numpy/scipy/sympy/mpmath imports, and global default-context traps on
    Inexact, Rounded, InvalidOperation, DivisionByZero, Overflow, Underflow.
  - Post-verified directed-rounding square root (never trusting Context.sqrt()
    rounding direction).
  - Rigorous outward-rounded atan, pi (Machin), asin, sin, cos with exact
    integral / Lagrange remainder bounds.

Independently certifies (from STATEMENT_LOCK.md & VERIFIED_LEMMAS.md):
  0. Provenance header, AST zero-float self-audit, & interval primitive self-tests.
  1. Exact phase boundaries (L5): gamma_crit^{CVX}(q), gamma_crit^{NCVX}(q),
     strict ordering 1 < 2/(1+q) < gamma_crit^{CVX} < gamma_crit^{NCVX} < 2-q,
     5-line algebraic upper bound identities, and Regime 1 exact benchmarks.
  2. Explicit coordinate-level certification of 7 rational d = 2 counterexamples
     across all three sub-regimes of (1, gamma_crit^{NCVX}(q)) (L6 Section 1):
       - Below cusp (q=1/2, gamma=6/5): direct C^3 convex rational ramp (Thm 1.1)
         with closed-form (hand-derived) Hessian/PL constant bounds AND a 9x10 point-grid
         evaluation (NOT an interval cover of the plane).
       - Cusp convex Pythagorean-arc polygons (Thm 1.3 + O(N^2) Lemma 1.2) at
         (q=1/2, gamma=4/3) [> 0.160 > 1/9] and (q=1/4, gamma=8/5) [> 0.409 > 9/25].
       - Single-piece concave-quadratic nonconvex polygons (Thm 1.4 + O(N^2)
         Lemma 1.2) at (1/2, 4/3) [> 0.180], (1/4, 8/5) [> 0.465], (1/2, 7/5)
         [> 0.160], and (1/2, 71/50) [> 0.1764 = Phi^{CVX}(71/50, 1/2)].
  3. Branch-and-Bound enclosures of sup_L R(L) at 8 Regime 2 benchmark points (full cover
     of L in (0, 1/qt]) and strict upper bounds R(L) < (gamma-1)^2 on [L_min, 1/qt] at
     3 Regime 3 points (the range (0, L_min) is covered analytically by Lemma L5, of which
     only the sign P > 0 is checked here), plus the L=4/5 slice at (q=1/2, gamma=71/50).
     These are conditional on the R(L) formulas of Thm 3.1 / Thm 5.1 and the test-point lemma,
     which are transcribed, not re-derived. The premise "chi > 0 on the arc before the test
     point / before the u_d bracket / before the s* bracket" (formerly imported from the
     single-sign-change lemma for chi) is NOT assumed any more: it is certified in-line at
     every use by an interval sweep (chi_positive_prefix), which relies only on the Frenet
     sign relation chi' = -kappa*p with kappa > 0; the per-line counts are printed.
     Regime 1 lines are closed-form arithmetic only.
  4. Independent directed-rounding verification of L2/L4 obstacle geometry,
     strict pre-cut ordering 0 < u_0 <= s* < s_cut < L, and L4 KKT/attainment
     identities at 8 sample points (non-trivial only at the ray-regime points; in the
     arc regime u_0 and s* are the same object), and the sign g*(1-q) > 0 used in the
     d=1 argument.

Exits with status 0 iff EVERY check passes; exits non-zero on ANY failure.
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

# Lock default context so ANY accidental uncontextualized inexact/rounding op crashes.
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
# Trap InvalidOperation / DivisionByZero / Overflow on directed contexts too.
for _c in (CTX_LO, CTX_HI):
    for _sig in (decimal.InvalidOperation, decimal.DivisionByZero, decimal.Overflow):
        _c.traps[_sig] = True

ZERO_D = Decimal(0)
ONE_D = Decimal(1)
TWO_D = Decimal(2)
NEG_ONE_D = Decimal(-1)


def fail(msg: str) -> None:
    print(f"[FAIL] {msg}", file=sys.stderr)
    sys.exit(1)


def check(cond: bool, msg: str) -> None:
    if not cond:
        fail(msg)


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
HALF_IV = DInterval(Decimal("0.5"), Decimal("0.5"))
FOUR_IV = DInterval(Decimal(4), Decimal(4))


def fmt_lo(d: Decimal, places: int = 14) -> str:
    """Outward lower-bound fixed-point decimal string (ROUND_FLOOR, verified <= d)."""
    q = CTX_LO.quantize(d, Decimal("1e-" + str(places)))
    check(q <= d, f"fmt_lo outward violation: {q} > {d}")
    return format(q, "f")


def fmt_hi(d: Decimal, places: int = 14) -> str:
    """Outward upper-bound fixed-point decimal string (ROUND_CEILING, verified >= d)."""
    q = CTX_HI.quantize(d, Decimal("1e-" + str(places)))
    check(q >= d, f"fmt_hi outward violation: {q} < {d}")
    return format(q, "f")


def fmt_iv(iv: DInterval, places: int = 14) -> str:
    """Strictly outward fixed-point interval string '[floor(lo), ceil(hi)]'."""
    return f"[{fmt_lo(iv.lo, places)}, {fmt_hi(iv.hi, places)}]"


def fmt_hi_sci(d: Decimal, sig: int = 6) -> str:
    """Outward upper-bound scientific-notation string (ROUND_CEILING, verified >= d)."""
    ctx = decimal.Context(prec=sig, rounding=decimal.ROUND_CEILING, Emin=-999999, Emax=999999)
    q = ctx.plus(d)
    check(q >= d, f"fmt_hi_sci outward violation: {q} < {d}")
    return str(q)


def _int_to_dec_bounds(n: int) -> tuple[Decimal, Decimal]:
    """Convert arbitrary Python int n to outward 85-digit (lo, hi) Decimals."""
    if not isinstance(n, int):
        fail(f"Expected int, got {type(n)}")
    d = Decimal(n)
    # Exact if <= PREC significant digits; otherwise integer-truncate outward.
    lo = CTX_LO.plus(d)
    hi = CTX_HI.plus(d)
    # Machine-verify exact inequality (Decimal comparison is always exact).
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
    """Outward 85-digit enclosure of exact rational p / q (q != 0)."""
    check(isinstance(p, int) and isinstance(q, int) and q != 0, f"Bad rational ({p}, {q})")
    if q < 0:
        p, q = -p, -q
    # Use exact integer scaling if p or q exceeds PREC digits to avoid any operand rounding.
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
    # Odd integer power is strictly monotone on R.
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
        # x < 0, odd k: x^k = -(|x|^k), so lower bound = -(upper bound of |x|^k)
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
    # Python Context.sqrt always rounds half-even; explicitly certify r^2 <= mul_hi(r, r) <= a.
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
    """Safe sqrt when mathematical argument is >= 0 and a.lo is tiny negative roundoff."""
    check(a.hi >= ZERO_D, f"iv_sqrt_clamped0 entirely negative: {a}")
    lo = a.lo if a.lo > ZERO_D else ZERO_D
    return DInterval(d_sqrt_lo(lo), d_sqrt_hi(a.hi))


# -----------------------------------------------------------------------------
# Rigorous 85-digit Transcendentals (atan, pi, asin, sin, cos)
# -----------------------------------------------------------------------------

_ATAN_HALVINGS = 4  # tan(pi/4) -> tan(pi/64) < 0.0492
_ATAN_K = 21        # 4K + 1 = 85; 0.05^85 / 85 < 1e-112 << 1e-85
_SIN_COS_K = 33     # degree 66/67; 0.85^66 / 66! < 1e-96 << 1e-85
_THIN_TOL = Decimal("1e-65")

_INT_DECS = [Decimal(i) for i in range(4 * _ATAN_K + 10)]
_SC_C_DEN = [Decimal(1)] + [Decimal((2 * m - 1) * (2 * m)) for m in range(1, _SIN_COS_K + 2)]
_SC_S_DEN = [Decimal(1)] + [Decimal((2 * m) * (2 * m + 1)) for m in range(1, _SIN_COS_K + 2)]
_SCALE_ATAN = Decimal(1 << _ATAN_HALVINGS)


def _atan_point_01(x: Decimal) -> DInterval:
    """Fast raw-Decimal outward enclosure of atan(x) for exact Decimal x in [0, 1]."""
    check(ZERO_D <= x <= ONE_D, f"_atan_point_01 out of range: {x}")
    if x == ZERO_D:
        return ZERO_IV
    t_lo = x
    t_hi = x
    # Apply monotone half-angle reduction h(t) = t / (1 + sqrt(1 + t^2)) 4 times.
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
    # Exact integral remainder identity:
    # atan(t) = sum_{m=0}^{2K-1} (-1)^m t^{2m+1}/(2m+1) + int_0^t u^{4K}/(1+u^2) du,
    # with remainder strictly in [0, t^{4K+1} / (4K+1)].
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


# Compute PI_IV via Machin's formula: pi = 16*atan(1/5) - 4*atan(1/239)
def _compute_pi() -> DInterval:
    iv_1_5 = iv_rat(1, 5)
    iv_1_239 = iv_rat(1, 239)
    a5 = DInterval(_atan_point_01(iv_1_5.lo).lo, _atan_point_01(iv_1_5.hi).hi)
    a239 = DInterval(_atan_point_01(iv_1_239.lo).lo, _atan_point_01(iv_1_239.hi).hi)
    return iv_sub(iv_mul(iv_int(16), a5), iv_mul(iv_int(4), a239))


PI_IV = _compute_pi()
PI_HALF_IV = iv_div(PI_IV, TWO_IV)
TWO_PI_IV = iv_mul(TWO_IV, PI_IV)


def _atan_point(x: Decimal) -> DInterval:
    """Outward enclosure of atan(x) for any finite Decimal x."""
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
    """Monotone outward enclosure of atan on DInterval a (with thin-interval Lipschitz shortcut)."""
    if a.lo == a.hi:
        return _atan_point(a.lo)
    w = a.width()
    if w <= _THIN_TOL:
        # 0 < atan'(x) = 1/(1 + x^2) <= 1 everywhere
        r0 = _atan_point(a.lo)
        return DInterval(r0.lo, CTX_HI.add(r0.hi, w))
    return DInterval(_atan_point(a.lo).lo, _atan_point(a.hi).hi)


_ASIN_SPLIT = Decimal("0.7")


def _asin_point(x: Decimal) -> DInterval:
    """Singularity-free outward enclosure of asin(x) for exact Decimal x in [-1, 1]."""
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
    """Fast raw-Decimal sin/cos Taylor + Lagrange remainder for 0 <= r_lo <= r_hi <= 0.85."""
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
    """Outward enclosure of (sin(x), cos(x)) for any finite Decimal x."""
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
        # 0 in r_iv: split into [0, r_hi] and [0, -r_lo] and hull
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
    """Outward enclosure of (sin(a), cos(a)) valid for ANY real DInterval a."""
    w = a.width()
    if w >= TWO_PI_IV.lo:
        unit = DInterval(NEG_ONE_D, ONE_D)
        return unit, unit
    sa, ca = _sin_cos_point(a.lo)
    if a.lo == a.hi:
        return sa, ca
    if w <= _THIN_TOL:
        # |sin'| <= 1, |cos'| <= 1 everywhere on R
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


def run_primitive_self_tests() -> None:
    print("--- [Suite 0] Directed-Rounding Interval Primitive Self-Tests ---")
    # Verify default context trap is active
    trapped = False
    try:
        _ = ONE_D / Decimal(3)
    except (decimal.Inexact, decimal.Rounded):
        trapped = True
    check(trapped, "Default Decimal context Inexact/Rounded trap NOT active!")

    # Verify pi to 80 digits against known reference
    pi_ref_lo = Decimal("3.14159265358979323846264338327950288419716939937510582097494459230781640628620899")
    pi_ref_hi = Decimal("3.14159265358979323846264338327950288419716939937510582097494459230781640628620900")
    check(PI_IV.lo <= pi_ref_hi and PI_IV.hi >= pi_ref_lo, f"PI_IV mismatch: {PI_IV}")
    check(PI_IV.width() < Decimal("1e-80"), f"PI_IV too wide: {PI_IV.width()}")

    # Verify 150-digit rational conversion containment
    big_p = 10**145 + 7
    big_q = 3 * 10**145 + 11
    r_iv = iv_rat(big_p, big_q)
    # Exact check: r_iv.lo * big_q <= big_p <= r_iv.hi * big_q (using integer cross-check)
    check(r_iv.lo < Decimal("0.3333333333333333333333333333334"), "big_rat lo sanity")
    check(r_iv.hi > Decimal("0.3333333333333333333333333333333"), "big_rat hi sanity")
    # Exact rational comparison using exact Decimal products at 300-digit verification context
    v_ctx = decimal.Context(prec=350)
    check(v_ctx.multiply(r_iv.lo, Decimal(big_q)) <= Decimal(big_p), "big_rat lo unsound")
    check(v_ctx.multiply(r_iv.hi, Decimal(big_q)) >= Decimal(big_p), "big_rat hi unsound")

    # Verify post-verified sqrt on near-squares & exact squares
    for val in [Decimal(0), Decimal(1), Decimal(2), Decimal(4), Decimal("0.99999999999999999999999999999999999999999999999999"), Decimal("1e-60")]:
        s = iv_sqrt(DInterval(val, val))
        check(v_ctx.multiply(s.lo, s.lo) <= val <= v_ctx.multiply(s.hi, s.hi), f"sqrt unsound at {val}")

    # Verify atan/asin/sin/cos identities
    at1 = iv_atan(ONE_IV)
    pi4 = iv_div(PI_IV, FOUR_IV)
    check(at1.lo <= pi4.hi and pi4.lo <= at1.hi, "atan(1) != pi/4")
    as_half = iv_asin(HALF_IV)
    pi6 = iv_div(PI_IV, iv_int(6))
    check(as_half.lo <= pi6.hi and pi6.lo <= as_half.hi, "asin(1/2) != pi/6")
    # Straddling-0 and negative sin/cos + Pythagorean identity sin^2 + cos^2 = 1
    for iv_test in [
        DInterval(Decimal("-0.3"), Decimal("0.4")),
        DInterval(Decimal("-2.0"), Decimal("2.0")),
        DInterval(Decimal("1.5"), Decimal("1.6")),
        PI_HALF_IV,
        PI_IV,
    ]:
        s_iv, c_iv = iv_sin_cos(iv_test)
        if iv_test.width() < Decimal("1e-50"):
            pyth = iv_add(iv_sqr(s_iv), iv_sqr(c_iv))
            check(pyth.lo <= ONE_D <= pyth.hi, f"sin^2+cos^2 failed at {iv_test}: {pyth}")
    s_strad, c_strad = iv_sin_cos(DInterval(Decimal("-0.1"), Decimal("0.1")))
    check(c_strad.hi == ONE_D, "cos over [-0.1, 0.1] must include 1")
    s_pi2, _ = iv_sin_cos(DInterval(Decimal("1.5"), Decimal("1.6")))
    check(s_pi2.hi == ONE_D, "sin over [1.5, 1.6] must include 1")

    # Verify outward-directed display formatters (D4 fix: floor for lo, ceiling for hi)
    for iv_fmt in (PI_IV, iv_rat(-1, 3), iv_rat(1, 7)):
        s_lo = fmt_lo(iv_fmt.lo, 14)
        s_hi = fmt_hi(iv_fmt.hi, 14)
        check(Decimal(s_lo) <= iv_fmt.lo and iv_fmt.hi <= Decimal(s_hi), f"Outward fmt violation on {iv_fmt}")
    check(Decimal(fmt_hi_sci(PI_IV.width())) >= PI_IV.width(), "Outward fmt_hi_sci violation")

    print(f"  [PASS] AST zero-float audit, default-context traps, {PREC}-digit DInterval primitives (PI width<={fmt_hi_sci(PI_IV.width())}).")


# =============================================================================
# 1. PHASE BOUNDARIES, STRICT ORDERING & REGIME 1 BENCHMARKS (LEMMA L5)
# =============================================================================

def p_ncvx_iv(gamma: DInterval, q: DInterval) -> DInterval:
    # (1 + q) gamma^2 - (1 + q) gamma - 2 (1 - q)
    op = iv_add(ONE_IV, q)
    om = iv_sub(ONE_IV, q)
    return iv_sub(iv_sub(iv_mul(op, iv_sqr(gamma)), iv_mul(op, gamma)), iv_mul(TWO_IV, om))


def p_cvx_iv(gamma: DInterval, q: DInterval) -> DInterval:
    # q gamma^2 + (1 - 2q) gamma - 2 (1 - q)
    om = iv_sub(ONE_IV, q)
    c1 = iv_sub(ONE_IV, iv_mul(TWO_IV, q))
    return iv_sub(iv_add(iv_mul(q, iv_sqr(gamma)), iv_mul(c1, gamma)), iv_mul(TWO_IV, om))


def _gamma_crit_ncvx_pt(q_d: Decimal) -> DInterval:
    q = DInterval(q_d, q_d)
    num = iv_sub(iv_int(9), iv_mul(iv_int(7), q))
    den = iv_add(ONE_IV, q)
    return iv_div(iv_add(ONE_IV, iv_sqrt(iv_div(num, den))), TWO_IV)


def gamma_crit_ncvx_iv(q: DInterval) -> DInterval:
    # Strictly decreasing in q on (0, 1) since (9 - 7q)/(1 + q) = 16/(1 + q) - 7
    return DInterval(_gamma_crit_ncvx_pt(q.hi).lo, _gamma_crit_ncvx_pt(q.lo).hi)


def _gamma_crit_cvx_pt(q_d: Decimal) -> DInterval:
    # Cancellation-free form: 1 + 2*(1 - q) / (1 + sqrt(1 + 4*q*(1 - q)))
    q = DInterval(q_d, q_d)
    om = iv_sub(ONE_IV, q)
    disc = iv_add(ONE_IV, iv_mul(iv_int(4), iv_mul(q, om)))
    return iv_add(ONE_IV, iv_div(iv_mul(TWO_IV, om), iv_add(ONE_IV, iv_sqrt(disc))))


def gamma_crit_cvx_iv(q: DInterval) -> DInterval:
    # Strictly decreasing in q on (0, 1) since dP_cvx/dq = (g-1)^2 + 1 > 0 and dP_cvx/dg > 0
    return DInterval(_gamma_crit_cvx_pt(q.hi).lo, _gamma_crit_cvx_pt(q.lo).hi)


def verify_phase_boundaries_and_regime1() -> None:
    print("--- [Suite 1] Exact Phase Boundaries, Strict Ordering (L5), & Regime 1 ---")
    # Canonical phase boundaries at q = 1/2 and q = 1/4
    q_half = iv_rat(1, 2)
    gc_cvx_half = gamma_crit_cvx_iv(q_half)
    gc_ncvx_half = gamma_crit_ncvx_iv(q_half)
    check(
        gc_cvx_half.lo > Decimal("1.4142135623") and gc_cvx_half.hi < Decimal("1.4142135624"),
        f"gamma_crit_cvx(1/2) enclosure mismatch: {gc_cvx_half}",
    )
    check(
        gc_ncvx_half.lo > Decimal("1.4574271077") and gc_ncvx_half.hi < Decimal("1.4574271078"),
        f"gamma_crit_ncvx(1/2) enclosure mismatch: {gc_ncvx_half}",
    )
    check(p_cvx_iv(gc_cvx_half, q_half).contains_zero(), "P_cvx root residual nonzero at q=1/2")
    check(p_ncvx_iv(gc_ncvx_half, q_half).contains_zero(), "P_ncvx root residual nonzero at q=1/2")

    q_quarter = iv_rat(1, 4)
    gc_cvx_q = gamma_crit_cvx_iv(q_quarter)
    gc_ncvx_q = gamma_crit_ncvx_iv(q_quarter)
    check(
        gc_cvx_q.lo > Decimal("1.6457513110") and gc_cvx_q.hi < Decimal("1.6457513111"),
        f"gamma_crit_cvx(1/4) enclosure mismatch: {gc_cvx_q}",
    )
    check(
        gc_ncvx_q.lo > Decimal("1.7041594578") and gc_ncvx_q.hi < Decimal("1.7041594579"),
        f"gamma_crit_ncvx(1/4) enclosure mismatch: {gc_ncvx_q}",
    )
    check(p_cvx_iv(gc_cvx_q, q_quarter).contains_zero(), "P_cvx root residual nonzero at q=1/4")
    check(p_ncvx_iv(gc_ncvx_q, q_quarter).contains_zero(), "P_ncvx root residual nonzero at q=1/4")

    # Verify strict gap separation at (q=1/2, gamma=71/50): gamma in (gamma_crit^CVX, gamma_crit^NCVX)
    g_71_50 = iv_rat(71, 50)
    p_cvx_71 = p_cvx_iv(g_71_50, q_half)
    p_ncvx_71 = p_ncvx_iv(g_71_50, q_half)
    check(p_cvx_71.lo == Decimal("0.0082") and p_cvx_71.hi == Decimal("0.0082"), f"P_cvx(71/50,1/2)={p_cvx_71}")
    check(p_ncvx_71.lo == Decimal("-0.1054") and p_ncvx_71.hi == Decimal("-0.1054"), f"P_ncvx(71/50,1/2)={p_ncvx_71}")
    check(gc_cvx_half.hi < g_71_50.lo and g_71_50.hi < gc_ncvx_half.lo, "71/50 not strictly between phase boundaries")

    # Exact integer polynomial coefficient verification of ALL L5 identities (valid on all of (0, 1))
    def poly_mul(a: list[int], b: list[int]) -> list[int]:
        res = [0] * (len(a) + len(b) - 1)
        for ia, ca in enumerate(a):
            for ib, cb in enumerate(b):
                res[ia + ib] += ca * cb
        return res

    def poly_sub(a: list[int], b: list[int]) -> list[int]:
        n = max(len(a), len(b))
        return [(a[i] if i < len(a) else 0) - (b[i] if i < len(b) else 0) for i in range(n)]

    # Identity 1: (9 - 7q)(1 + q) - (3 - q)^2 == 8q(1 - q)
    check(poly_sub(poly_mul([9, -7], [1, 1]), poly_mul([3, -1], [3, -1])) == [0, 8, -8], "L5 poly identity 1 failed")
    # Identity 2: (3 - 2q)^2(1 + q) - (9 - 7q) == 4q(1 - q)^2
    check(poly_sub(poly_mul(poly_mul([3, -2], [3, -2]), [1, 1]), [9, -7]) == [0, 4, -8, 4], "L5 poly identity 2 failed")
    # Identity 3: (1+q)^2 * P_cvx(2/(1+q), q) == 4q + 2(1-2q)(1+q) - 2(1-q)(1+q)^2 == -2q^2(1-q)
    t1 = [0, 4]
    t2 = poly_mul([2, -4], [1, 1])
    t3 = poly_mul([2, -2], poly_mul([1, 1], [1, 1]))
    # t1 + t2 - t3
    sum12 = [t1[i] + t2[i] if i < len(t1) else t2[i] for i in range(len(t2))]
    check(poly_sub(sum12, t3) == [0, 0, -2, 2], "L5 poly identity 3 (P_cvx at cusp) failed")
    # Identity 4: q*P_ncvx(g,q) - (1+q)*P_cvx(g,q) == (q-1)*((1+q)*g - 2) (checked coefficient-by-coefficient in g^2, g^1, g^0)
    # g^2: q(1+q) - (1+q)q == 0
    check(poly_sub(poly_mul([0, 1], [1, 1]), poly_mul([1, 1], [0, 1])) == [0, 0, 0], "L5 poly identity 4 (g^2) failed")
    # g^1: -q(1+q) - (1+q)(1-2q) == (q-1)(1+q)
    check(poly_sub(poly_mul([0, -1], [1, 1]), poly_mul([1, 1], [1, -2])) == poly_mul([-1, 1], [1, 1]), "L5 poly identity 4 (g^1) failed")
    # g^0: -2q(1-q) - (-2)(1+q)(1-q) == -2(q-1)
    check(poly_sub(poly_mul([0, -2], [1, -1]), poly_mul([-2, -2], [1, -1])) == [2, -2, 0], "L5 poly identity 4 (g^0) failed")
    # Identity 5: L5 5-line nonconvex numerator (2-g)*((1+q)*g + 1-q) - 2*g*q == -P_ncvx(g,q)
    # Check g^2, g^1, g^0 as polynomials in q:
    # g^2: -(1+q) == -(1+q); g^1: 2(1+q) - (1-q) - 2q = 1+q == +(1+q); g^0: 2(1-q) == +2(1-q)
    check(poly_sub(poly_sub([2, 2], [1, -1]), [0, 2]) == [1, 1], "L5 5-line nonconvex g^1 identity failed")
    # Identity 6: L5 5-line convex numerator (2-g)*(1 - q + g*q) - g*q == -P_cvx(g,q)
    # g^2: -q; g^1: 2q - (1-q) - q = 2q - 1 = -(1-2q); g^0: 2(1-q)
    check(poly_sub(poly_sub([0, 2], [1, -1]), [0, 1]) == [-1, 2], "L5 5-line convex g^1 identity failed")

    # Adaptive outward DInterval cover proving 1 < 2/(1+q) < gamma_crit^CVX(q) < gamma_crit^NCVX(q) < 2 - q
    # directly over ALL of [0.01, 0.99] (complementing the exact polynomial identities valid on all (0, 1))
    q_stack: list[tuple[Decimal, Decimal]] = [(Decimal("0.01"), Decimal("0.99"))]
    q_boxes = 0
    while q_stack:
        check(q_boxes < 5000, "Phase ordering adaptive cover exceeded 5000 boxes")
        qa, qb = q_stack.pop()
        q_iv = DInterval(qa, qb)
        cusp = iv_div(TWO_IV, iv_add(ONE_IV, q_iv))
        gc_c = gamma_crit_cvx_iv(q_iv)
        gc_n = gamma_crit_ncvx_iv(q_iv)
        upper = iv_sub(TWO_IV, q_iv)
        if ONE_D < cusp.lo and cusp.hi < gc_c.lo and gc_c.hi < gc_n.lo and gc_n.hi < upper.lo:
            q_boxes += 1
        else:
            qm = q_iv.mid_dec()
            check(qa < qm < qb, f"Phase ordering failed to separate on [{qa}, {qb}]")
            q_stack.append((qa, qm))
            q_stack.append((qm, qb))

    # Extreme tail point checks
    for q_num, q_den in [(1, 1000000), (999999, 1000000), (1, 100), (99, 100), (1, 3), (2, 3)]:
        q_iv = iv_rat(q_num, q_den)
        cusp = iv_div(TWO_IV, iv_add(ONE_IV, q_iv))
        gc_c = gamma_crit_cvx_iv(q_iv)
        gc_n = gamma_crit_ncvx_iv(q_iv)
        upper = iv_sub(TWO_IV, q_iv)
        check(ONE_D < cusp.lo and cusp.hi < gc_c.lo and gc_c.hi < gc_n.lo and gc_n.hi < upper.lo,
              f"Tail phase ordering failed at q={q_num}/{q_den}")

    # Regime 1 canonical exact benchmarks: Phi(gamma, q) = (1 - gamma*q)^2 for gamma in (0, 1]
    r1_cases = [
        ((1, 2), (1, 2), (9, 16)),
        ((1, 1), (1, 2), (1, 4)),
        ((1, 1), (1, 4), (9, 16)),
    ]
    for (gn, gd), (qn, qd), (en, ed) in r1_cases:
        g_iv = iv_rat(gn, gd)
        q_iv = iv_rat(qn, qd)
        val = iv_sqr(iv_sub(ONE_IV, iv_mul(g_iv, q_iv)))
        exp = iv_rat(en, ed)
        check(val.lo == exp.lo and val.hi == exp.hi, f"Regime 1 mismatch at ({gn}/{gd},{qn}/{qd}): {val} != {exp}")

    print(f"  [PASS] q=1/2: gamma_crit^CVX in {fmt_iv(gc_cvx_half, 14)}, "
          f"gamma_crit^NCVX in {fmt_iv(gc_ncvx_half, 14)}")
    print(f"  [PASS] q=1/4: gamma_crit^CVX in {fmt_iv(gc_cvx_q, 14)}, "
          f"gamma_crit^NCVX in {fmt_iv(gc_ncvx_q, 14)}")
    print("  [PASS] Phase ordering on q in [0.01, 0.99] (+6 tail points); Regime 1 closed form (1-gq)^2 "
          "arithmetic sanity at 3 points (prior-work rate, not certified here).")


# =============================================================================
# 2. EXPLICIT COORDINATE-LEVEL VERIFICATION OF ALL 7 RATIONAL d=2 WITNESSES
# =============================================================================

# --- 2.1 Below-cusp (q=1/2, gamma=6/5): Direct C^3 Convex Rational Ramp (Thm 1.1) ---

def _s2_poly(t: DInterval) -> tuple[DInterval, DInterval, DInterval]:
    """Return (S2(t), S2'(t), S2''(t)) for t in [0, 1]."""
    t2 = iv_sqr(t)
    t3 = iv_mul(t2, t)
    t4 = iv_sqr(t2)
    t5 = iv_mul(t4, t)
    om = iv_sub(ONE_IV, t)
    s2 = iv_add(iv_sub(iv_mul(iv_int(10), t3), iv_mul(iv_int(15), t4)), iv_mul(iv_int(6), t5))
    s2p = iv_mul(iv_int(30), iv_mul(t2, iv_sqr(om)))
    s2pp = iv_mul(iv_int(60), iv_mul(t, iv_mul(om, iv_sub(ONE_IV, iv_mul(TWO_IV, t)))))
    return s2, s2p, s2pp


def _s3_poly(t: DInterval) -> tuple[DInterval, DInterval, DInterval]:
    """Return (S3(t), S3'(t), S3''(t)) for t in [0, 1]."""
    t2 = iv_sqr(t)
    t3 = iv_mul(t2, t)
    t4 = iv_sqr(t2)
    t5 = iv_mul(t4, t)
    t6 = iv_mul(t4, t2)
    t7 = iv_mul(t6, t)
    om = iv_sub(ONE_IV, t)
    s3 = iv_sub(
        iv_add(iv_sub(iv_mul(iv_int(35), t4), iv_mul(iv_int(84), t5)), iv_mul(iv_int(70), t6)),
        iv_mul(iv_int(20), t7),
    )
    s3p = iv_mul(iv_int(140), iv_mul(t3, iv_pow_int(om, 3)))
    s3pp = iv_mul(iv_int(420), iv_mul(t2, iv_mul(iv_sqr(om), iv_sub(ONE_IV, iv_mul(TWO_IV, t)))))
    return s3, s3p, s3pp


def verify_witness_1_c3_ramp() -> None:
    print("--- [Suite 2.1] Below-Cusp (q=1/2, gamma=6/5) Direct C^3 Convex Rational Ramp (Thm 1.1) ---")
    c = iv_rat(19, 20)
    H = iv_rat(1, 500)
    # 1. Independently certify uniform derivative bounds on S2', S3', S3'' via interval cover of [0, 1]
    # Using exact identity t(1-t) = 1/4 - (t - 1/2)^2 in [0, 1/4] over 64 sub-intervals covering [0, 1]
    n_sub = 64
    for k in range(n_sub):
        t_iv = DInterval(iv_rat(k, n_sub).lo, iv_rat(k + 1, n_sub).hi)
        _, s2p, _ = _s2_poly(t_iv)
        _, s3p, _ = _s3_poly(t_iv)
        check(s2p.lo >= ZERO_D and s3p.lo >= ZERO_D, "Smoothstep derivative negative")
        v_iv = iv_sub(iv_rat(1, 4), iv_sqr(iv_sub(t_iv, HALF_IV)))
        check(v_iv.lo >= ZERO_D and v_iv.hi <= Decimal("0.25"), f"v_iv out of [0,1/4]: {v_iv}")
        check(iv_mul(iv_int(30), iv_sqr(v_iv)).hi <= iv_rat(15, 8).hi, "S2' bound failed")
        check(iv_mul(iv_int(140), iv_pow_int(v_iv, 3)).hi <= iv_rat(35, 16).hi, "S3' bound failed")
        check(iv_mul(iv_int(420), iv_mul(iv_sqr(v_iv), iv_abs(iv_sub(ONE_IV, iv_mul(TWO_IV, t_iv))))).hi <= iv_rat(105, 4).hi,
              "S3'' bound failed")

    # Verify exact C^2/C^3 boundary matching of S2 and S3 at t=0 and t=1
    for t_val, exp_val in [(ZERO_IV, ZERO_D), (ONE_IV, ONE_D)]:
        s2, s2p, s2pp = _s2_poly(t_val)
        s3, s3p, s3pp = _s3_poly(t_val)
        check(s2.lo == exp_val and s2.hi == exp_val and s2p.lo == ZERO_D and s2p.hi == ZERO_D and s2pp.lo == ZERO_D and s2pp.hi == ZERO_D,
              "S2 boundary matching failed")
        check(s3.lo == exp_val and s3.hi == exp_val and s3p.lo == ZERO_D and s3p.hi == ZERO_D and s3pp.lo == ZERO_D and s3pp.hi == ZERO_D,
              "S3 boundary matching failed")

    # 2. Exact integrals: int_0^1 S2(t) dt = 1/2, int_0^1 S2(t)^2 dt = 181/462
    # S2(t)^2 = (10 t^3 - 15 t^4 + 6 t^5)^2 = 100 t^6 - 300 t^7 + 345 t^8 - 180 t^9 + 36 t^10
    int_s2 = iv_add(iv_sub(iv_rat(10, 4), iv_rat(15, 5)), iv_rat(6, 6))
    check(int_s2.lo == Decimal("0.5") and int_s2.hi == Decimal("0.5"), f"int S2 != 1/2: {int_s2}")
    int_s2_sq = iv_add(
        iv_sub(iv_add(iv_sub(iv_rat(100, 7), iv_rat(300, 8)), iv_rat(345, 9)), iv_rat(180, 10)),
        iv_rat(36, 11),
    )
    ref_181_462 = iv_rat(181, 462)
    check(int_s2_sq.lo <= ref_181_462.hi and ref_181_462.lo <= int_s2_sq.hi, f"int S2^2 mismatch: {int_s2_sq} vs {ref_181_462}")
    # Exact integer check for 100/7 - 300/8 + 345/9 - 180/10 + 36/11 == 181/462
    # Common denom 7*8*9*10*11 = 55440
    num_check = 100 * 7920 - 300 * 6930 + 345 * 6160 - 180 * 5544 + 36 * 5040
    check(num_check * 462 == 181 * 55440, "Exact integer integral int S2^2 == 181/462 failed")

    # Delta = (19/18) * H^2 * (442/231) = 4199 / 519750000
    check(19 * 442 * 2079 == 4199 * 18 * 231, "Delta rational simplification failed")
    check(2079 * 500 * 500 == 519750000, "Delta denominator failed")
    delta_iv = iv_rat(4199, 519750000)
    check(ZERO_D < delta_iv.lo and delta_iv.hi < iv_rat(2, 5).lo, f"Delta not in (0, 2/5): {delta_iv}")

    # 3. Global uniform Hessian bounds 0 < nabla^2 f < I on all of R^2
    H2 = iv_sqr(H)
    gpp_min = iv_mul(HALF_IV, iv_sub(ONE_IV, iv_mul(iv_rat(475, 3), H2)))
    gpp_max = iv_mul(HALF_IV, iv_add(iv_sqr(iv_add(ONE_IV, iv_mul(iv_rat(38, 9), H2))), iv_mul(iv_rat(475, 3), H2)))
    check(gpp_min.lo > ZERO_D and gpp_max.hi < ONE_D, f"g'' not in (0,1): [{gpp_min.lo}, {gpp_max.hi}]")

    u_max = iv_add(iv_int(5), H)
    uy_min = iv_sub(ONE_IV, iv_mul(iv_rat(35, 64), H))
    uy_max = iv_add(ONE_IV, iv_mul(iv_rat(35, 64), H))
    fxx_min = iv_sub(gpp_min, iv_mul(c, iv_mul(u_max, iv_mul(iv_rat(75, 2), H))))
    fxx_max = iv_add(gpp_max, iv_mul(c, iv_add(iv_mul(FOUR_IV, H2), iv_mul(u_max, iv_mul(iv_rat(75, 2), H)))))
    fyy_min = iv_mul(c, iv_sub(iv_sqr(uy_min), iv_mul(u_max, iv_mul(iv_rat(105, 64), H))))
    fyy_max = iv_mul(c, iv_add(iv_sqr(uy_max), iv_mul(u_max, iv_mul(iv_rat(105, 64), H))))
    fxy_max = iv_mul(c, iv_add(iv_mul(TWO_IV, iv_mul(H, uy_max)), iv_mul(u_max, iv_mul(TWO_IV, iv_mul(H, iv_rat(35, 64))))))

    det_lo = iv_sub(iv_mul(fxx_min, fyy_min), iv_sqr(fxy_max))
    det_I_lo = iv_sub(iv_mul(iv_sub(ONE_IV, fxx_max), iv_sub(ONE_IV, fyy_max)), iv_sqr(fxy_max))
    check(fxx_min.lo > ZERO_D and fyy_min.lo > ZERO_D and det_lo.lo > ZERO_D,
          f"Global strict convexity failed: fxx_min={fxx_min.lo}, fyy_min={fyy_min.lo}, det={det_lo.lo}")
    check(fxx_max.hi < ONE_D and fyy_max.hi < ONE_D and det_I_lo.lo > ZERO_D,
          f"Global 1-smoothness failed: fxx_max={fxx_max.hi}, fyy_max={fyy_max.hi}, det(I-H)={det_I_lo.lo}")

    # 4. Global 1/2-PL check across all 3 zones
    # Zone 1: exact algebraic SOS identity (2c - 1 > 0 => c^2 - c/2 > 0)
    check(iv_sub(iv_sqr(c), iv_mul(HALF_IV, c)).lo > ZERO_D, "Zone 1/2 c > 1/2 failed")
    # Zone 3: (c^2 * uy_min^2 - c/2) * (1 - H)^2 - 2 c g'_max u_max (2H) > 0
    gp_max = iv_mul(HALF_IV, iv_add(ONE_IV, iv_mul(iv_rat(38, 9), H2)))
    z3_margin = iv_sub(
        iv_mul(iv_sub(iv_mul(iv_sqr(c), iv_sqr(uy_min)), iv_mul(HALF_IV, c)), iv_sqr(iv_sub(ONE_IV, H))),
        iv_mul(TWO_IV, iv_mul(c, iv_mul(gp_max, iv_mul(u_max, iv_mul(TWO_IV, H))))),
    )
    check(z3_margin.lo > ZERO_D, f"Zone 3 global 1/2-PL margin failed: {z3_margin}")

    # 5. Exact GD step at x0 = (1, H) with gamma = 6/5 -> x1 = (2/5, H)
    # Ratio = (2/5 - Delta)^2 + (19/10) H^2
    ratio = iv_add(iv_sqr(iv_sub(iv_rat(2, 5), delta_iv)), iv_mul(iv_rat(19, 10), H2))
    bound_1d = iv_rat(4, 25)
    check(ratio.lo > Decimal("0.160001136958") and ratio.lo > bound_1d.hi,
          f"C^3 ramp ratio did not beat target: {ratio}")

    # 6. Coordinate-level verification on explicit 2D grid covering [2/5, 1] x [-5, 5]
    # Directly compute phi(x), phi'(x), phi''(x), r_tilde(x), chi(y), chi'(y), chi''(y) at sample points
    def eval_ramp_point(x_d: Decimal, y_d: Decimal) -> tuple[DInterval, DInterval, DInterval, DInterval, DInterval, DInterval]:
        x_iv = DInterval(x_d, x_d)
        y_iv = DInterval(y_d, y_d)
        # Evaluate rho', rho'', and bounds on rho, r_tilde
        if x_d <= Decimal("0.4"):
            rho = ZERO_IV
            rhop = ZERO_IV
            rhopp = ZERO_IV
            rt = iv_sub(x_iv, delta_iv)
        elif x_d >= ONE_D:
            rho = ONE_IV
            rhop = ZERO_IV
            rhopp = ZERO_IV
            rt = x_iv
        else:
            # Compute exact polynomial antiderivatives on each of the 3 sub-intervals of [0.4, 1.0]
            if x_d <= Decimal("0.5"):
                t = iv_mul(iv_int(10), iv_sub(x_iv, iv_rat(2, 5)))
                s2, s2p, _ = _s2_poly(t)
                rhop = iv_mul(TWO_IV, s2)
                rhopp = iv_mul(iv_int(20), s2p)
                # int_0^t S2(u) du = (5/2)t^4 - 3 t^5 + t^6
                t2 = iv_sqr(t)
                t4 = iv_sqr(t2)
                int_s2_t = iv_add(iv_sub(iv_mul(iv_rat(5, 2), t4), iv_mul(iv_int(3), iv_mul(t4, t))), iv_mul(t4, t2))
                rho = iv_mul(iv_rat(1, 5), int_s2_t)
            elif x_d <= Decimal("0.9"):
                rhop = TWO_IV
                rhopp = ZERO_IV
                rho = iv_add(iv_rat(1, 10), iv_mul(TWO_IV, iv_sub(x_iv, HALF_IV)))
            else:
                t = iv_mul(iv_int(10), iv_sub(x_iv, iv_rat(9, 10)))
                s2, s2p, _ = _s2_poly(t)
                rhop = iv_mul(TWO_IV, iv_sub(ONE_IV, s2))
                rhopp = iv_neg(iv_mul(iv_int(20), s2p))
                t2 = iv_sqr(t)
                t4 = iv_sqr(t2)
                int_s2_t = iv_add(iv_sub(iv_mul(iv_rat(5, 2), t4), iv_mul(iv_int(3), iv_mul(t4, t))), iv_mul(t4, t2))
                rho = iv_add(iv_rat(9, 10), iv_mul(iv_rat(1, 5), iv_sub(t, int_s2_t)))
            # Bound r_tilde in [x - delta, x] (tight enough for coordinate-level cross-check)
            rt = DInterval(iv_sub(x_iv, delta_iv).lo, x_iv.hi)

        phi = iv_mul(H, rho)
        phip = iv_mul(H, rhop)
        phipp = iv_mul(H, rhopp)
        rtp = iv_add(ONE_IV, iv_mul(iv_rat(19, 18), iv_sqr(phip)))
        rtpp = iv_mul(iv_rat(19, 9), iv_mul(phip, phipp))
        g_val = iv_mul(iv_rat(1, 4), iv_sqr(rt))
        gp = iv_mul(HALF_IV, iv_mul(rt, rtp))
        gpp = iv_mul(HALF_IV, iv_add(iv_sqr(rtp), iv_mul(rt, rtpp)))

        ay = y_d.copy_abs()
        sgn = ONE_IV if y_d >= ZERO_D else DInterval(NEG_ONE_D, NEG_ONE_D)
        if ay <= ONE_D:
            chi, chip, chipp = ONE_IV, ZERO_IV, ZERO_IV
        elif ay >= Decimal(5):
            chi, chip, chipp = ZERO_IV, ZERO_IV, ZERO_IV
        else:
            ty = iv_div(iv_sub(DInterval(ay, ay), ONE_IV), FOUR_IV)
            s3, s3p, s3pp = _s3_poly(ty)
            chi = iv_sub(ONE_IV, s3)
            chip = iv_mul(sgn, iv_neg(iv_div(s3p, FOUR_IV)))
            chipp = iv_neg(iv_div(s3pp, iv_int(16)))

        u = iv_sub(y_iv, iv_mul(phi, chi))
        ux = iv_neg(iv_mul(phip, chi))
        uy = iv_sub(ONE_IV, iv_mul(phi, chip))
        uxx = iv_neg(iv_mul(phipp, chi))
        uxy = iv_neg(iv_mul(phip, chip))
        uyy = iv_neg(iv_mul(phi, chipp))

        f_val = iv_add(g_val, iv_mul(iv_mul(HALF_IV, c), iv_sqr(u)))
        fx = iv_add(gp, iv_mul(c, iv_mul(u, ux)))
        fy = iv_mul(c, iv_mul(u, uy))
        fxx = iv_add(gpp, iv_mul(c, iv_add(iv_sqr(ux), iv_mul(u, uxx))))
        fyy = iv_mul(c, iv_add(iv_sqr(uy), iv_mul(u, uyy)))
        fxy = iv_mul(c, iv_add(iv_mul(ux, uy), iv_mul(u, uxy)))
        return f_val, fx, fy, fxx, fyy, fxy

    # Direct coordinate verification at x0 = (1, H), x1 = (2/5, H), and minimizer (Delta, 0)
    f0, fx0, fy0, _, _, _ = eval_ramp_point(ONE_D, H.lo)
    check(f0.lo == Decimal("0.25") and f0.hi == Decimal("0.25"), f"f(x0) != 1/4: {f0}")
    check(fx0.lo == Decimal("0.5") and fx0.hi == Decimal("0.5") and fy0.lo == ZERO_D and fy0.hi == ZERO_D,
          f"grad f(x0) != (1/2, 0): ({fx0}, {fy0})")
    f1, _, _, _, _, _ = eval_ramp_point(Decimal("0.4"), H.lo)
    direct_ratio = iv_div(f1, f0)
    check(direct_ratio.lo > Decimal("0.160001136958"), f"Direct f(x1)/f(x0) failed: {direct_ratio}")

    # Dense coordinate check over grid in [0.3, 1.1] x [-5.5, 5.5]
    xs_test = [Decimal("0.3"), Decimal("0.4"), Decimal("0.45"), Decimal("0.5"), Decimal("0.7"),
               Decimal("0.9"), Decimal("0.95"), Decimal("1.0"), Decimal("1.1")]
    ys_test = [Decimal("-5.5"), Decimal("-3.0"), Decimal("-1.5"), Decimal("-1.0"), Decimal("0.0"),
               Decimal("0.002"), Decimal("1.0"), Decimal("1.5"), Decimal("3.0"), Decimal("5.5")]
    for xd in xs_test:
        for yd in ys_test:
            fv, fx, fy, fxx, fyy, fxy = eval_ramp_point(xd, yd)
            check(fv.lo >= ZERO_D, f"f < 0 at ({xd},{yd})")
            check(fxx.lo > ZERO_D and fyy.lo > ZERO_D and iv_sub(iv_mul(fxx, fyy), iv_sqr(fxy)).lo > ZERO_D,
                  f"Hessian not PD at ({xd},{yd})")
            check(fxx.hi < ONE_D and fyy.hi < ONE_D and iv_sub(iv_mul(iv_sub(ONE_IV, fxx), iv_sub(ONE_IV, fyy)), iv_sqr(fxy)).lo > ZERO_D,
                  f"I - Hessian not PD at ({xd},{yd})")
            pl_gap = iv_sub(iv_add(iv_sqr(fx), iv_sqr(fy)), fv)
            if xd <= Decimal("0.4") or xd >= ONE_D or yd.copy_abs() >= Decimal("1.5"):
                on_ridge = (xd <= Decimal("0.4") and yd == ZERO_D) or (xd >= ONE_D and yd == H.lo)
                if on_ridge:
                    check(pl_gap.contains_zero(), f"PL exact-ridge locus failed at ({xd},{yd}): {pl_gap}")
                else:
                    check(pl_gap.lo > ZERO_D, f"PL failed at ({xd},{yd}): {pl_gap}")

    print(f"  [PASS] C^3 rational ramp at (1/2, 6/5): global 0 < H < I, global 1/2-PL, "
          f"ratio in {fmt_iv(ratio, 14)} > 0.16.")


# --- 2.2 All-Pairs O(N^2) Strict Convexity Certificate (Lemma 1.2) ---

def _cross_iv(ax: DInterval, ay: DInterval, bx: DInterval, by: DInterval) -> DInterval:
    return iv_sub(iv_mul(ax, by), iv_mul(ay, bx))


def certify_strict_convex_polygon_lemma12(verts: list[tuple[Decimal, Decimal]], label: str) -> None:
    """Certify Lemma 1.2: ALL O(N^2) cross products (v_{k+1}-v_k) x (v_j-v_k) < 0 strictly."""
    n = len(verts)
    check(n >= 3, f"{label}: N < 3")
    check(verts[0][0] == ZERO_D and verts[0][1] == ZERO_D, f"{label}: v_0 != (0,0)")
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
            check(cp.hi < ZERO_D, f"{label}: Lemma 1.2 failed at edge k={k}, vertex j={j}: cross={cp}")


def _certify_dist_sq_to_polygon_lb_ub(
    verts: list[tuple[Decimal, Decimal]],
    y1x: DInterval,
    y1y: DInterval,
    label: str,
) -> DInterval:
    """
    Certify rigorous two-sided outward interval [dist_sq_lo, dist_sq_hi] for dist(y1, conv(V))^2
    using separating-hyperplane duality (for lower bound) and explicit feasible point in K (for upper bound).
    Assumes Lemma 1.2 already certified on verts.
    """
    n = len(verts)
    best_ub = None
    best_lb = ZERO_D

    # 1. Upper bound from closest point on every edge e_k (and vertices)
    for k in range(n):
        xk, yk = verts[k]
        xk1, yk1 = verts[(k + 1) % n]
        vx = iv_dec(xk)
        vy = iv_dec(yk)
        dx = DInterval(CTX_LO.subtract(xk1, xk), CTX_HI.subtract(xk1, xk))
        dy = DInterval(CTX_LO.subtract(yk1, yk), CTX_HI.subtract(yk1, yk))
        dn2 = iv_add(iv_sqr(dx), iv_sqr(dy))
        # Candidate projection parameter t in [0, 1]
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

        # Separating hyperplane lower bound from outward edge normal nu_k = (-dy, dx):
        # By Lemma 1.2, <nu_k, z - v_k> <= 0 for all z in K.
        # If <nu_k, y1 - v_k> > 0, then dist(y1, K)^2 >= <nu_k, y1 - v_k>^2 / ||nu_k||^2.
        sep = iv_add(iv_mul(iv_neg(dy), iv_sub(y1x, vx)), iv_mul(dx, iv_sub(y1y, vy)))
        if sep.lo > ZERO_D:
            lb_edge = iv_div(iv_sqr(sep), dn2).lo
            if lb_edge > best_lb:
                best_lb = lb_edge

    # 2. Also check vertex normal cone separation (in case closest point is a vertex v_k)
    for k in range(n):
        vx = iv_dec(verts[k][0])
        vy = iv_dec(verts[k][1])
        nx = iv_sub(y1x, vx)
        ny = iv_sub(y1y, vy)
        # Check if <y1 - v_k, v_j - v_k> <= 0 for all j != k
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

    check(best_ub is not None and best_lb <= best_ub, f"{label}: invalid dist^2 bounds [{best_lb}, {best_ub}]")
    return DInterval(best_lb, best_ub)


# --- 2.3 Pythagorean-Arc Convex Polygon Witnesses (Theorem 1.3) ---

def _quantize_dec(d: Decimal, q_unit: Decimal) -> Decimal:
    """Round Decimal to exact fixed-point grid q_unit * Z using CTX_LO."""
    return CTX_LO.quantize(d, q_unit)


def build_pythagorean_convex_polygon(
    q_num: int,
    q_den: int,
    t0_num: int,
    t0_den: int,
    tmax_num: int,
    tmax_den: int,
    m_steps: int,
    margin_num: int = 10001,
    margin_den: int = 10000,
) -> tuple[list[tuple[Decimal, Decimal]], Decimal]:
    """
    Construct an explicit finite-decimal polygon V in (10^{-10} Z)^2 and exact c0 > 0
    following Theorem 1.3's Pythagorean-arc construction with strict PL safety margin.
    """
    qt_iv = iv_rat(q_num, q_den - q_num)
    qt_d = iv_mul(qt_iv, iv_rat(margin_num, margin_den)).mid_dec()

    t0 = iv_rat(t0_num, t0_den).mid_dec()
    tmax = iv_rat(tmax_num, tmax_den).mid_dec()
    # Cosine and sine for half-angle t_k
    ts: list[Decimal] = []
    for k in range(m_steps):
        frac = CTX_LO.divide(Decimal(k), Decimal(m_steps - 1))
        tk = CTX_LO.add(t0, CTX_LO.multiply(frac, CTX_LO.subtract(tmax, t0)))
        ts.append(tk)

    def cos_sin_pyth(t: Decimal) -> tuple[Decimal, Decimal]:
        t2 = CTX_LO.multiply(t, t)
        den = CTX_LO.add(ONE_D, t2)
        c = CTX_LO.divide(CTX_LO.subtract(ONE_D, t2), den)
        s = CTX_LO.divide(CTX_LO.multiply(TWO_D, t), den)
        return c, s

    c0_raw, _ = cos_sin_pyth(ts[0])
    two_qtd = CTX_LO.multiply(TWO_D, qt_d)
    c0_val = CTX_LO.divide(CTX_LO.multiply(c0_raw, c0_raw), two_qtd)

    verts: list[tuple[Decimal, Decimal]] = [(ZERO_D, ZERO_D)]
    xk = ZERO_D
    yk = ZERO_D
    for k in range(m_steps):
        ck, sk = cos_sin_pyth(ts[k])
        if k + 1 < m_steps:
            ck1, _ = cos_sin_pyth(ts[k + 1])
            xk1_raw = CTX_LO.add(c0_val.copy_negate(), CTX_LO.divide(CTX_LO.multiply(ck1, ck1), two_qtd))
        else:
            # Final arc/tangent edge goes straight to x_M = -c0 along slope (-ck, sk)
            xk1_raw = c0_val.copy_negate()
        dx_raw = CTX_LO.subtract(xk1_raw, xk)  # < 0
        dy_raw = CTX_LO.multiply(dx_raw.copy_negate(), CTX_LO.divide(sk, ck))  # > 0
        xk1 = _quantize_dec(xk1_raw, Decimal("1e-10"))
        yk1 = _quantize_dec(CTX_LO.add(yk, dy_raw), Decimal("1e-10"))
        verts.append((xk1, yk1))
        xk, yk = xk1, yk1

    # Exact c0 = -min_k x_k = -x_M so min_k(c0 + x_k) == 0 EXACTLY in Decimal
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
    """Coordinate-level 85-digit DInterval certification of Theorem 1.3."""
    n = len(verts)
    qt = iv_rat(q_num, q_den - q_num)
    two_qt = iv_mul(TWO_IV, qt)
    g_iv = iv_rat(g_num, g_den)

    # 0. O(N^2) all-pairs strict convexity (Lemma 1.2)
    certify_strict_convex_polygon_lemma12(verts, label)

    # 1. Exact infimum zero: min_k (c0 + x_k) == 0
    vals_psi = [CTX_LO.add(c0, v[0]) for v in verts]
    # Verify addition was exact by checking CTX_HI agrees with CTX_LO
    for v, val_lo in zip(verts, vals_psi):
        val_hi = CTX_HI.add(c0, v[0])
        check(val_lo == val_hi and val_lo >= ZERO_D, f"{label}: c0 + x_k inexact or negative")
    check(min(vals_psi) == ZERO_D, f"{label}: min(c0 + x_k) != 0")

    # 2. Stratum 1 (Interior): 2*qt*(c0 + x_k) <= 1 for all k
    for k, val in enumerate(vals_psi):
        rhs = iv_mul(two_qt, iv_dec(val))
        check(rhs.hi <= ONE_D, f"{label}: Thm 1.3 Stratum 1 failed at k={k}: {rhs}")

    # Precompute edges d_k = v_{k+1} - v_k
    edges: list[tuple[DInterval, DInterval, DInterval]] = []
    for k in range(n):
        xk, yk = verts[k]
        xk1, yk1 = verts[(k + 1) % n]
        dx = DInterval(CTX_LO.subtract(xk1, xk), CTX_HI.subtract(xk1, xk))
        dy = DInterval(CTX_LO.subtract(yk1, yk), CTX_HI.subtract(yk1, yk))
        dn2 = iv_add(iv_sqr(dx), iv_sqr(dy))
        check(dn2.lo > ZERO_D, f"{label}: degenerate edge {k}")
        edges.append((dx, dy, dn2))

    # 3. Stratum 2 (Open edges): for every k with dy_k > 0, dx_k^2 >= 2*qt*(c0 + max(x_k, x_{k+1}))*(dx_k^2 + dy_k^2)
    for k in range(n):
        dx, dy, dn2 = edges[k]
        if dy.hi > ZERO_D:
            mx = max(vals_psi[k], vals_psi[(k + 1) % n])
            lhs = iv_sqr(dx)
            rhs = iv_mul(two_qt, iv_mul(iv_dec(mx), dn2))
            check(lhs.lo >= rhs.hi, f"{label}: Thm 1.3 Stratum 2 failed at edge k={k}: lhs={lhs} < rhs={rhs}")

    # 4. Stratum 3 (Vertices): m_k >= 2*qt*(c0 + x_k)
    for k in range(n):
        dx_k, dy_k, dn2_k = edges[k]
        dx_p, dy_p, dn2_p = edges[(k - 1) % n]
        val_k = vals_psi[k]
        if val_k == ZERO_D:
            # At minimizer vertex, rhs == 0 exactly and m_k >= 0 trivially
            continue
        rhs = iv_mul(two_qt, iv_dec(val_k))
        if dy_k.hi <= ZERO_D and dy_p.hi <= ZERO_D:
            m_k_lo = ONE_D
        else:
            # max( max(0, -dx_k)^2 / dn2_k, max(0, dx_{k-1})^2 / dn2_{k-1} )
            t1_lo = ZERO_D
            if dx_k.hi < ZERO_D:
                t1_lo = iv_div(iv_sqr(iv_neg(dx_k)), dn2_k).lo
            t2_lo = ZERO_D
            if dx_p.lo > ZERO_D:
                t2_lo = iv_div(iv_sqr(dx_p), dn2_p).lo
            m_k_lo = max(t1_lo, t2_lo)
        check(m_k_lo >= rhs.hi, f"{label}: Thm 1.3 Stratum 3 failed at vertex k={k}: m_k_lo={m_k_lo} < rhs={rhs.hi}")

    # 5. Evaluate f(x_0) = c0 + 1/2 and f(x_1) = c0 + (1 - gamma) - 1/2 + 1/2 dist((-gamma, 0), K)^2
    f0 = iv_add(iv_dec(c0), HALF_IV)
    dist_sq = _certify_dist_sq_to_polygon_lb_ub(verts, iv_neg(g_iv), ZERO_IV, label)
    f1 = iv_add(iv_sub(iv_add(iv_dec(c0), iv_sub(ONE_IV, g_iv)), HALF_IV), iv_mul(HALF_IV, dist_sq))
    ratio = iv_div(f1, f0)
    check(ratio.lo > target_lo, f"{label}: ratio {ratio} did not exceed target {target_lo}")
    return ratio


# --- 2.4 Single-Piece Concave-Quadratic Nonconvex Polygon Witnesses (Theorem 1.4) ---

def build_nonconvex_polygon(
    q_num: int,
    q_den: int,
    L_str: str,
    n_target: int,
    pad_num: int = 10002,
    pad_den: int = 10000,
) -> list[tuple[Decimal, Decimal]]:
    """
    Construct an explicit finite-decimal single-piece polygon V in (10^{-8} Z)^2
    via circumscribed Euler steps around the obstacle curve (Theorem 1.4).
    """
    qt = iv_rat(q_num, q_den - q_num).mid_dec()
    L = Decimal(L_str)
    # Target A = 1 + (qt/2) * L^2; padded A_pad = A * pad_num / pad_den for strict PL margin
    A_target = CTX_LO.add(ONE_D, CTX_LO.multiply(CTX_LO.divide(qt, TWO_D), CTX_LO.multiply(L, L)))
    four_A_target = CTX_LO.multiply(Decimal(4), A_target)
    four_A_pad = CTX_LO.divide(CTX_LO.multiply(four_A_target, Decimal(pad_num)), Decimal(pad_den))
    step_h = CTX_LO.divide(L, Decimal(n_target))
    # Curvature-adaptive step cap: dtheta / kappa = dtheta * H / (2*qt + 1)
    # Concentrates vertices near s=0 where kappa = (2*qt+1)/H is largest while keeping N ~ n_target.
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
        # Desired tangential component p = sqrt(2*qt*(4*A_pad - r^2))
        gap = CTX_HI.subtract(four_A_pad, r2)
        check(gap > ZERO_D, "build_nonconvex_polygon exceeded A_pad")
        p_val = d_sqrt_hi(CTX_HI.multiply(two_qt, gap))
        h2 = CTX_LO.subtract(r2, CTX_HI.multiply(p_val, p_val))
        check(h2 > ZERO_D, "build_nonconvex_polygon p > r")
        h_val = d_sqrt_lo(h2)
        # Outward radial unit vector er = (wx, wy)/r; clockwise-up unit vector et = (wy, -wx)/r
        # T = (p/r) * er + (h/r) * et = (p*wx + h*wy, p*wy - h*wx) / r^2
        tx = CTX_LO.divide(CTX_LO.add(CTX_LO.multiply(p_val, wx), CTX_LO.multiply(h_val, wy)), r2)
        ty = CTX_LO.divide(CTX_LO.subtract(CTX_LO.multiply(p_val, wy), CTX_LO.multiply(h_val, wx)), r2)
        tnorm = d_sqrt_lo(CTX_LO.add(CTX_LO.multiply(tx, tx), CTX_LO.multiply(ty, ty)))
        tx = CTX_LO.divide(tx, tnorm)
        ty = CTX_LO.divide(ty, tnorm)

        h_curv = CTX_LO.divide(CTX_LO.multiply(dtheta_cap, h_val), two_qt_p1)
        hk = min(step_h, max(h_min, h_curv))

        # Check if full step exceeds four_A_target; if so, solve exact quadratic for landing at four_A_target
        nx = CTX_LO.add(vx, CTX_LO.multiply(hk, tx))
        ny = CTX_LO.add(vy, CTX_LO.multiply(hk, ty))
        nwx = CTX_LO.subtract(nx, TWO_D)
        nr2 = CTX_LO.add(CTX_LO.multiply(nwx, nwx), CTX_LO.multiply(ny, ny))
        if nr2 >= four_A_target:
            # ||w + t T||^2 = r^2 + 2 t (w.T) + t^2 = four_A_target
            b_coef = CTX_LO.add(CTX_LO.multiply(wx, tx), CTX_LO.multiply(wy, ty))
            disc = CTX_LO.add(CTX_LO.multiply(b_coef, b_coef), CTX_LO.subtract(four_A_target, r2))
            t_hit = CTX_LO.subtract(d_sqrt_lo(disc), b_coef)
            if t_hit < CTX_LO.divide(hk, Decimal(4)):
                # Too close to previous vertex; stop here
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
    """Coordinate-level 85-digit DInterval certification of Theorem 1.4."""
    n = len(verts)
    qt = iv_rat(q_num, q_den - q_num)
    two_qt = iv_mul(TWO_IV, qt)
    one_p_2qt = iv_add(ONE_IV, two_qt)
    alpha_q = iv_rat(2 * q_num, q_den + q_num)
    g_iv = iv_rat(g_num, g_den)

    # 0. O(N^2) all-pairs strict convexity (Lemma 1.2)
    certify_strict_convex_polygon_lemma12(verts, label)

    # Exact w_k = v_k - (2, 0) and exact ||w_k||^2 in 10^{-16} Z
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

    # 1. Exterior center: z_c = (2,0) not in K => exists k with (v_{k+1}-v_k) x (z_c - v_k) > 0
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
        # z_c - v_k = -w_k
        cp = _cross_iv(dx, dy, iv_neg(iv_dec(ws[k][0])), iv_neg(iv_dec(ws[k][1])))
        if cp.lo > ZERO_D:
            has_exterior = True
    check(has_exterior, f"{label}: Thm 1.4(1) exterior center z_c check failed")

    # 2. Stratum 1 (Interior): dist(z_c, e_k)^2 >= 4 * alpha_q * A for all k
    four_alpha_A = iv_mul(alpha_q, four_A_iv)
    for k in range(n):
        dx, dy, dn2 = edges[k]
        wxk = iv_dec(ws[k][0])
        wyk = iv_dec(ws[k][1])
        wxk1 = iv_dec(ws[(k + 1) % n][0])
        wyk1 = iv_dec(ws[(k + 1) % n][1])
        # Closest point on segment [v_k, v_{k+1}] to z_c: minimize ||w_k + t d_k||^2 over t in [0, 1]
        # Derivative = 2 (p_k + t ||d_k||^2) where p_k = <w_k, d_k>, p_k' = <w_{k+1}, d_k>
        pk = iv_add(iv_mul(wxk, dx), iv_mul(wyk, dy))
        pkp = iv_add(iv_mul(wxk1, dx), iv_mul(wyk1, dy))
        # Outward normal nu_k = (-dy, dx); H_k = <w_k, nu_k>
        Hk = iv_add(iv_mul(wxk, iv_neg(dy)), iv_mul(wyk, dx))
        # Lower bound on dist(z_c, e_k)^2:
        # Always >= H_k^2 / ||d_k||^2, and if p_k >= 0 -> ||w_k||^2, if p_k' <= 0 -> ||w_{k+1}||^2
        if pk.lo >= ZERO_D:
            d2_lo = ws[k][2]
        elif pkp.hi <= ZERO_D:
            d2_lo = ws[(k + 1) % n][2]
        else:
            d2_lo = iv_div(iv_sqr(Hk), dn2).lo
        check(d2_lo >= four_alpha_A.hi, f"{label}: Thm 1.4 Stratum 1 failed at edge k={k}: d2_lo={d2_lo} < {four_alpha_A.hi}")

        # 3. Stratum 2 (Open edges): if H_k > 0, (1 + 2*qt)*m_proj^2 + 2*qt*H_k^2 >= 8*qt*A*||d_k||^2
        if Hk.hi > ZERO_D:
            if pk.lo >= ZERO_D:
                m_proj_sq = iv_sqr(pk)
            elif pkp.hi <= ZERO_D:
                m_proj_sq = iv_sqr(pkp)
            else:
                m_proj_sq = ZERO_IV
            lhs = iv_add(iv_mul(one_p_2qt, m_proj_sq), iv_mul(two_qt, iv_sqr(Hk)))
            rhs = iv_mul(eight_qt_A, dn2)
            check(lhs.lo >= rhs.hi, f"{label}: Thm 1.4 Stratum 2 failed at edge k={k}: lhs={lhs} < rhs={rhs}")

    # 4. Stratum 3 (Vertices): P_k + 2*qt*(||w_k||^2 - 4*A) >= 0
    for k in range(n):
        wxk = iv_dec(ws[k][0])
        wyk = iv_dec(ws[k][1])
        w2_minus_4A = CTX_LO.subtract(ws[k][2], four_A_exact)
        check(w2_minus_4A == CTX_HI.subtract(ws[k][2], four_A_exact), f"{label}: w2 - 4A inexact")
        if w2_minus_4A == ZERO_D:
            # At maximizing vertex, 2*qt*(||w_k||^2 - 4*A) == 0 and P_k >= 0 unconditionally
            continue
        dx_k, dy_k, dn2_k = edges[k]
        dx_p, dy_p, dn2_p = edges[(k - 1) % n]
        # Outward normals nu_k = (-dy_k, dx_k), nu_{k-1} = (-dy_{k-1}, dx_{k-1})
        dot_nuk = iv_add(iv_mul(wxk, iv_neg(dy_k)), iv_mul(wyk, dx_k))
        dot_nup = iv_add(iv_mul(wxk, iv_neg(dy_p)), iv_mul(wyk, dx_p))
        if dot_nuk.hi <= ZERO_D and dot_nup.hi <= ZERO_D:
            Pk_lo = ws[k][2]
        else:
            # u_+ = d_k, u_- = -d_{k-1}
            dot_up = iv_add(iv_mul(wxk, dx_k), iv_mul(wyk, dy_k))
            dot_um = iv_add(iv_mul(wxk, iv_neg(dx_p)), iv_mul(wyk, iv_neg(dy_p)))
            t1 = iv_div(iv_sqr(dot_up), dn2_k).lo if dot_up.lo > ZERO_D else ZERO_D
            t2 = iv_div(iv_sqr(dot_um), dn2_p).lo if dot_um.lo > ZERO_D else ZERO_D
            Pk_lo = max(t1, t2)
        margin = iv_add(iv_dec(Pk_lo), iv_mul(two_qt, iv_dec(w2_minus_4A)))
        check(margin.lo >= ZERO_D, f"{label}: Thm 1.4 Stratum 3 failed at vertex k={k}: margin={margin}")

    # 5. Evaluate f(x_0) = A - 1/2, y_1 = (-2*gamma, 0), f(x_1) = A - (1/2)*(gamma + 1)^2 + (1/4)*dist(y_1, K)^2
    f0 = iv_sub(A_iv, HALF_IV)
    y1x = iv_neg(iv_mul(TWO_IV, g_iv))
    dist_sq = _certify_dist_sq_to_polygon_lb_ub(verts, y1x, ZERO_IV, label)
    f1 = iv_add(iv_sub(A_iv, iv_mul(HALF_IV, iv_sqr(iv_add(g_iv, ONE_IV)))), iv_mul(iv_rat(1, 4), dist_sq))
    ratio = iv_div(f1, f0)
    check(ratio.lo > target_lo, f"{label}: ratio {ratio} did not exceed target {target_lo}")
    return ratio


def verify_all_7_rational_witnesses() -> None:
    # 1. Below-cusp C^3 convex rational ramp
    verify_witness_1_c3_ramp()

    # 2 & 3. Two Cusp Convex Pythagorean-Arc Witnesses (Theorem 1.3)
    print("--- [Suite 2.2] Cusp Convex Pythagorean-Arc Witnesses (Thm 1.3 + O(N^2) Lemma 1.2) ---")
    # (q=1/2, gamma=4/3): target > 0.160 > 1/9
    v_cvx_1, c0_1 = build_pythagorean_convex_polygon(1, 2, 1, 8, 2, 3, 110)
    r_cvx_1 = certify_convex_polygon_witness(v_cvx_1, c0_1, 1, 2, 4, 3, Decimal("0.160"), "CVX(1/2,4/3)")
    print(f"  [PASS] CVX (1/2, 4/3) [N={len(v_cvx_1)}]: ratio in {fmt_iv(r_cvx_1, 14)} > 0.160 > 1/9.")

    # (q=1/4, gamma=8/5): target > 0.409 > 9/25
    v_cvx_2, c0_2 = build_pythagorean_convex_polygon(1, 4, 1, 8, 2, 3, 110)
    r_cvx_2 = certify_convex_polygon_witness(v_cvx_2, c0_2, 1, 4, 8, 5, Decimal("0.409"), "CVX(1/4,8/5)")
    print(f"  [PASS] CVX (1/4, 8/5) [N={len(v_cvx_2)}]: ratio in {fmt_iv(r_cvx_2, 14)} > 0.409 > 9/25.")

    # 4, 5, 6, 7. Four Single-Piece Concave-Quadratic Nonconvex Witnesses (Theorem 1.4)
    print("--- [Suite 2.3] Single-Piece Concave-Quadratic Nonconvex Witnesses (Thm 1.4 + O(N^2) Lemma 1.2) ---")
    ncvx_specs = [
        (1, 2, 4, 3, "0.988", 200, Decimal("0.180"), "NCVX(1/2,4/3)"),
        (1, 4, 8, 5, "2.96", 220, Decimal("0.465"), "NCVX(1/4,8/5)"),
        (1, 2, 7, 5, "0.86", 120, Decimal("0.160"), "NCVX(1/2,7/5)"),
        (1, 2, 71, 50, "0.80", 120, Decimal("0.1764"), "NCVX(1/2,71/50)"),
    ]
    for qn, qd, gn, gd, L_str, n_t, target, label in ncvx_specs:
        verts = build_nonconvex_polygon(qn, qd, L_str, n_t, pad_num=100001, pad_den=100000)
        ratio = certify_nonconvex_polygon_witness(verts, qn, qd, gn, gd, target, label)
        print(f"  [PASS] {label} [N={len(verts)}]: ratio in {fmt_iv(ratio, 14)} > {target}.")


# =============================================================================
# 3. CONTINUUM OBSTACLE CURVES & GLOBAL BRANCH-AND-BOUND (LEMMA L6 SECTION 2)
# =============================================================================

_G_SPLIT = Decimal("0.7")


def _G_point(u: Decimal, sqrt_aq: DInterval) -> DInterval:
    """
    Singularity-free outward evaluation of
      G(u) = asin(u)/sqrt(alpha_q) - atan(sqrt(alpha_q) * u / sqrt(1 - u^2))
    for exact Decimal u in [0, 1]. Strictly increasing in u on [0, 1].
    """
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
    # u > 0.7: singularity-free form as u -> 1
    # G(u) = (pi/2 - atan(rad / u))/sqrt(aq) - (pi/2 - atan(rad / (sqrt(aq)*u)))
    t1 = iv_div(iv_sub(PI_HALF_IV, iv_atan(iv_div(rad, u_iv))), sqrt_aq)
    t2 = iv_sub(PI_HALF_IV, iv_atan(iv_div(rad, iv_mul(sqrt_aq, u_iv))))
    return iv_sub(t1, t2)


def _G_iv(u_iv: DInterval, sqrt_aq: DInterval, aq: DInterval | None = None) -> DInterval:
    """Monotone outward evaluation of G on u_iv subset [0, 1] (with thin-interval AM-GM bound)."""
    lo = u_iv.lo if u_iv.lo >= ZERO_D else ZERO_D
    hi = u_iv.hi if u_iv.hi <= ONE_D else ONE_D
    check(lo <= hi, f"_G_iv invalid clamped interval: {u_iv}")
    if lo == hi:
        return _G_point(lo, sqrt_aq)
    w = CTX_HI.subtract(hi, lo)
    if aq is not None and w <= _THIN_TOL:
        # 0 <= G'(u) <= sqrt(1 - aq) / (2*aq) < 1 / (2*aq) on [0, 1]
        g0 = _G_point(lo, sqrt_aq)
        lip = CTX_HI.divide(ONE_D, CTX_LO.multiply(TWO_D, aq.lo))
        return DInterval(g0.lo, CTX_HI.add(g0.hi, CTX_HI.multiply(lip, w)))
    return DInterval(_G_point(lo, sqrt_aq).lo, _G_point(hi, sqrt_aq).hi)


def _J_point(u: Decimal) -> DInterval:
    """Convex primitive J(u) = (1/2) * (asin(u) + u * sqrt(1 - u^2)), strictly increasing on [0, 1]."""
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


class ProblemParams:
    """Exact 85-digit parameters for a (q, gamma, mode) continuum benchmark."""

    def __init__(self, q_num: int, q_den: int, g_num: int, g_den: int, mode: str) -> None:
        check(mode in ("ncvx", "cvx"), f"Invalid mode: {mode}")
        self.q_num = q_num
        self.q_den = q_den
        self.g_num = g_num
        self.g_den = g_den
        self.mode = mode
        self.q = iv_rat(q_num, q_den)
        self.qt = iv_rat(q_num, q_den - q_num)
        self.half_qt = iv_mul(HALF_IV, self.qt)
        self.qt_coef = iv_mul(self.qt, iv_add(self.qt, HALF_IV))  # qt*(qt + 1/2)
        self.aq = iv_rat(2 * q_num, q_den + q_num)
        self.sqrt_aq = iv_sqrt(self.aq)
        self.gamma = iv_rat(g_num, g_den)
        self.gm1 = iv_sub(self.gamma, ONE_IV)
        self.x1x = iv_neg(self.gm1)  # 1 - gamma
        self.L_max_iv = iv_rat(q_den - q_num, q_num)  # outward enclosure of 1 / qt
        check(self.L_max_iv.lo > ZERO_D, f"Nonpositive L_max_iv: {self.L_max_iv}")
        self.L_max_lo = self.L_max_iv.lo              # guaranteed <= 1 / qt (safe for feasible point LBs)
        self.L_max_hi = self.L_max_iv.hi              # guaranteed >= 1 / qt (safe right end for endpoint-cap UBs)
        self.L_max = self.L_max_lo                    # feasible point <= 1 / qt
        # Cache of in-line 'chi > 0 on (0, s_cert] x [L_lo, L_hi]' certificates (see chi_positive_prefix):
        # (L_lo, L_hi) -> (s_cert, stuck)
        self.chi_cert: dict[tuple[Decimal, Decimal], tuple[Decimal, bool]] = {}


def _eval_u_tau_L(s_iv: DInterval, L_iv: DInterval, P: ProblemParams) -> DInterval:
    """
    Evaluate u(L - s; L) = sqrt( qt*(qt + 1/2)*(L - s)^2 / (1 + (qt/2)*L^2) ) in [0, 1].
    Exploits strict monotonicity: increasing in L, decreasing in s.
    """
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
    """
    Outward-rounded evaluation of obstacle curve geometry (and optional L-derivatives)
    on (s_iv, L_iv) with 0 <= s_iv <= L_iv <= 1/qt.
    """
    check(s_iv.lo >= ZERO_D and s_iv.hi <= L_iv.lo, f"s_iv={s_iv} must lie in [0, L_iv.lo={L_iv.lo}]")
    tau = iv_sub(L_iv, s_iv)
    f0 = iv_add(HALF_IV, iv_mul(P.half_qt, iv_sqr(L_iv)))

    if P.mode == "ncvx":
        # Cancellation-free R_bar(s; L) = 2 * sqrt(1 + (qt/2) * s * (2L - s)), monotone increasing in s and L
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

        # Cancellation-free 1 - Rp^2 = 4 * [(1 - qt*L)(1 + qt*L) + qt*(qt + 1/2)*s*(2L - s)] / Rbar^2
        qtL = iv_mul(P.qt, L_iv)
        one_m_qtL = iv_sub(ONE_IV, qtL)
        if one_m_qtL.lo < ZERO_D:
            one_m_qtL = DInterval(ZERO_D, max(ZERO_D, one_m_qtL.hi))
        one_m_qtL2 = iv_mul(one_m_qtL, iv_add(ONE_IV, qtL))
        if s_iv.lo == s_iv.hi and L_iv.lo == L_iv.hi:
            s2Ls = iv_mul(s_iv, iv_sub(iv_mul(TWO_IV, L_iv), s_iv))
        else:
            s2Ls_lo = iv_mul(DInterval(s_iv.lo, s_iv.lo), iv_sub(iv_mul(TWO_IV, DInterval(L_iv.lo, L_iv.lo)), DInterval(s_iv.lo, s_iv.lo))).lo
            s2Ls_hi = iv_mul(DInterval(s_iv.hi, s_iv.hi), iv_sub(iv_mul(TWO_IV, DInterval(L_iv.hi, L_iv.hi)), DInterval(s_iv.hi, s_iv.hi))).hi
            s2Ls = DInterval(s2Ls_lo, s2Ls_hi)
        one_m_Rp2 = iv_div(iv_mul(FOUR_IV, iv_add(one_m_qtL2, iv_mul(P.qt_coef, s2Ls))), iv_sqr(Rbar))
        sqrt_1mRp2 = iv_sqrt_clamped0(one_m_Rp2)

        # Polar angle alpha_bar(s; L) = G(u(L; L)) - G(u(L - s; L))
        G_uL = cached_G_uL if cached_G_uL is not None else _G_iv(_eval_u_tau_L(ZERO_IV, L_iv, P), P.sqrt_aq, P.aq)
        u_tau = _eval_u_tau_L(s_iv, L_iv, P)
        alpha = iv_sub(G_uL, _G_iv(u_tau, P.sqrt_aq, P.aq))
        if alpha.lo < ZERO_D:
            alpha = DInterval(ZERO_D, max(ZERO_D, alpha.hi))

        # Heading angle Theta(s; L) = alpha_bar(s; L) - asin(R_bar'(s; L)) (negative iff s < s_cut)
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
            s2Ls_lo = iv_mul(DInterval(s_iv.lo, s_iv.lo), iv_sub(iv_mul(TWO_IV, DInterval(L_iv.lo, L_iv.lo)), DInterval(s_iv.lo, s_iv.lo))).lo
            s2Ls_hi = iv_mul(DInterval(s_iv.hi, s_iv.hi), iv_sub(iv_mul(TWO_IV, DInterval(L_iv.hi, L_iv.hi)), DInterval(s_iv.hi, s_iv.hi))).hi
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
    """
    Exact closed-form outward enclosure of s_cut(L_d) from Lemma L4 Eq. (0.2):
      s_cut(L) = L - sin(asin(c*L) - sqrt(alpha_q)*asin(qt*L)) / c
    Verified explicitly via Theta(s_cut_lo) < 0 < Theta(s_cut_hi).
    """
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
    # Widen slightly to strictly bracket the root and certify Theta(lo) < 0 < Theta(hi)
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
    # Allowing L_iv.lo <= P.L_max_lo and L_iv.hi <= P.L_max_hi covers both normal boxes inside (0, 1/qt]
    # and the width-~1e-85 endpoint cap P.L_max_iv containing 1/qt when 1/qt is non-terminating in base 10.
    if not (P.gm1.lo > ZERO_D and ZERO_D < L_iv.lo <= P.L_max_lo and L_iv.hi <= P.L_max_hi and s_end <= L_iv.lo):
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
    """
    Fast, 100% certified two-sided enclosure of R(L_d), regime ('arc' or 'ray'), u_0, s*, s_cut
    at a single exact Decimal point L_d in (0, 1/qt], using closed-form s_cut and
    safeguarded Newton-bisection with rigorous IVT bracket certification.
    The branch selection is certified, not assumed: chi > 0 on (0, u_lo] (so the u_d bracket holds the
    FIRST zero of chi) in the ray / transition case and chi > 0 on (0, s*_hi] in the arc case are
    hard-checked through certify_chi_positive_upto.
    """
    if cache is not None and L_d in cache:
        return cache[L_d]
    L_iv = DInterval(L_d, L_d)

    # Precompute L-only constants once for this L_d
    G_uL = _G_iv(_eval_u_tau_L(ZERO_IV, L_iv, P), P.sqrt_aq, P.aq) if P.mode == "ncvx" else None
    J_qtL = _J_iv(iv_mul(P.qt, L_iv)) if P.mode == "cvx" else None

    def _eval_s(s_d: Decimal) -> dict[str, DInterval]:
        return eval_curve_state(DInterval(s_d, s_d), L_iv, P, need_derivs=False, cached_G_uL=G_uL, cached_J_qtL=J_qtL)

    # 1. Exact closed-form s_cut bracket (0 bisections!)
    if P.mode == "ncvx":
        sc_iv = _closed_form_s_cut(L_d, P)
        s_cut_lo, s_cut_hi = sc_iv.lo, sc_iv.hi
        check(_eval_s(s_cut_lo)["Theta"].hi < ZERO_D and _eval_s(s_cut_hi)["Theta"].lo > ZERO_D,
              f"Closed-form s_cut verification failed at L={L_d}: {sc_iv}")
    else:
        s_cut_lo = CTX_LO.subtract(L_d, Decimal("1e-35"))
        if s_cut_lo <= ZERO_D:
            s_cut_lo = CTX_LO.divide(L_d, TWO_D)
        s_cut_hi = L_d

    # 2. Check whether chi has a root u_d in (0, s_cut_lo) and find via safeguarded Newton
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
        st_hi = _eval_s(hi_u)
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
            # Safeguarded Newton step using exact chi' = -kappa * p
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
                    # If step is tiny, try jumping straight to certified tight bracket around cand!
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
        check(st_lo["chi"].lo > ZERO_D and st_hi["chi"].hi < ZERO_D and st_hi["Theta"].hi < ZERO_D,
              f"u_d bracket failed at L={L_d}")
        # The bracket holds the FIRST zero u_d of chi only if chi > 0 on (0, lo_u]: certified in-line.
        check(certify_chi_positive_upto(lo_u, L_iv, P),
              f"chi > 0 on (0, u_lo={lo_u}] NOT certified at L={L_d}: [u_lo, u_hi] may miss the first zero of chi")
        has_ud = True

    # 3. Determine Regime 2 (ray) vs Regime 1 (arc)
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

    # Otherwise Regime 1 (Pure Sphere / Arc): safeguarded Newton on Ep_curve(s) = 0 on [0, u_upper]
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
            # Exact Ep_curve'' = 1 + qt + kappa * chi > 1 + qt > 0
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
    check(st_sh["chi"].lo > ZERO_D and st_sh["Theta"].hi < ZERO_D, f"s* pre-cut/pre-detachment check failed at L={L_d}")
    # [lo_s, hi_s] holds the arc minimiser only if chi > 0 on (0, hi_s] (h strictly convex on [0, hi_s], so the
    # root of h' is unique and no detachment precedes it): certified in-line.
    check(certify_chi_positive_upto(hi_s, L_iv, P),
          f"chi > 0 on (0, s*_hi={hi_s}] NOT certified at L={L_d}: the arc branch is not justified")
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
    Sound upper bound on sup_{L in L_iv} R(L) via fixed s0 < min(u_d(L), s_cut(L)).
    For s0 > 0 the guard "s0 < u_d(L) and s0 < s_cut(L) for all L in L_iv" is certified in-line
    (chi > 0 and Theta < 0 on (0, s0] x L_iv, see chi_positive_prefix), not inferred from the signs
    at the single point s0. s0 = 0 needs no guard (z(0) lies on the curve for every L).
    Returns None if the guard fails on L_iv.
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
    Sound upper bound on sup_{L in L_iv} R(L) via Regime 2 (Ray) envelope derivative.
    Strictly checks ALL soundness guard conditions on the ENTIRE box L_iv before allowing ray formula:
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

    # Adaptively widen [u_lo, u_hi] by k * base_pad so chi(u_lo; L_iv).lo > 0 and chi(u_hi; L_iv).hi < 0
    # overcome O(L_w) interval wrapping while keeping u_iv width O(L_w).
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

    # Guard 4: Ep_curve([u_lo, u_hi]; L_iv).hi <= 0 proves Regime 2 holds everywhere on L_iv!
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
    """
    Compute a 100% sound (lb, ub) on sup_{L in L_iv} R(L).
    """
    L_m = L_iv.mid_dec()
    pt_m = eval_point_exact(L_m, P, tol=Decimal("1e-20"), cache=pt_cache)
    lb = pt_m["R"].lo
    ub: Decimal | None = None

    if pt_m["regime"] == "ray":
        ub = _ray_box_upper(pt_m["u0"], L_iv, L_m, pt_m["R"], P, pt_cache)
        if ub is None:
            # Transition / wide box: ray strictly forbidden! Use unconditionally sound arc fallback.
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


def eval_endpoint_cap_sound(P: ProblemParams, pt_cache: dict[Decimal, dict]) -> tuple[Decimal, Decimal]:
    """
    Sound (lb, ub) on sup_{L in [P.L_max_lo, 1/qt]} R(L).
    When 1/qt is an exact Decimal (P.L_max_lo == P.L_max_hi), returns the point enclosure at L = 1/qt.
    When 1/qt is non-terminating in base 10 (P.L_max_lo < 1/qt < P.L_max_hi, e.g. q = 9/10 with
    1/qt = 1/9), the lower bound comes from the feasible point P.L_max_lo <= 1/qt and the upper bound
    comes from direct interval enclosure over L_iv = P.L_max_iv (width ~1e-85), without evaluating any
    point beyond 1/qt or taking L-derivatives at the square-root boundary L = 1/qt.
    """
    pt_end = eval_point_exact(P.L_max_lo, P, tol=Decimal("1e-24"), cache=pt_cache)
    lb = pt_end["R"].lo
    if P.L_max_lo == P.L_max_hi:
        return lb, pt_end["R"].hi

    L_iv = P.L_max_iv
    ub: Decimal | None = None
    if pt_end["regime"] == "ray":
        u_min = pt_end["u0"].lo
        u_max = pt_end["u0"].hi
        for pad in (Decimal("1e-20"), Decimal("1e-12"), Decimal("1e-8"), Decimal("1e-5"), Decimal("1e-3")):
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
            if not certify_chi_positive_upto(u_lo, L_iv, P):
                continue
            st_box = eval_curve_state(DInterval(u_lo, u_hi), L_iv, P, need_derivs=False)
            if st_box["Ep_curve"].hi <= ZERO_D:
                ub = st_box["R_ray"].hi
                break

    if ub is None:
        cand = (
            pt_end["u0"].lo
            if pt_end["regime"] == "ray"
            else min(pt_end["s_star"].mid_dec(), CTX_LO.multiply(L_iv.lo, Decimal("0.999")))
        )
        for scale in (ONE_D, Decimal("0.999"), Decimal("0.99"), Decimal("0.95"), Decimal("0.8"), Decimal("0.5"), ZERO_D):
            s0 = CTX_LO.multiply(cand, scale)
            if s0 < ZERO_D or s0 >= L_iv.lo:
                continue
            st_box = eval_curve_state(DInterval(s0, s0), L_iv, P, need_derivs=False)
            if s0 == ZERO_D or (
                st_box["Theta"].hi < ZERO_D
                and st_box["chi"].lo > ZERO_D
                and certify_chi_positive_upto(s0, L_iv, P)
            ):
                ub = st_box["R_curve"].hi
                break

    if ub is None:
        ub = eval_curve_state(ZERO_IV, L_iv, P, need_derivs=False)["R_curve"].hi
    check(lb <= ub, f"Endpoint cap soundness bug on {L_iv}: lb={lb} > ub={ub}")
    return lb, ub


def certify_regime2_benchmark(
    q_num: int,
    q_den: int,
    g_num: int,
    g_den: int,
    mode: str,
    L_min_str: str,
    target_lo_str: str,
    target_hi_str: str,
    tol_str: str,
    label: str,
    n_init: int = 16,
    max_boxes: int = 800,
) -> tuple[DInterval, int]:
    """
    Certify global continuum enclosure Phi(gamma, q) in [cert_lo, cert_hi] over L in (0, 1/qt].
    """
    P = ProblemParams(q_num, q_den, g_num, g_den, mode)
    L_min = Decimal(L_min_str)
    target_lo = Decimal(target_lo_str)
    target_hi = Decimal(target_hi_str)
    tol = Decimal(tol_str)

    # 1. Analytic small-L coverage on (0, L_min]:
    # R(L) <= ((gamma - 1)^2 + qt * L_min^2) / (1 + qt * L_min^2)
    qt_Lmin2 = iv_mul(P.qt, iv_sqr(DInterval(L_min, L_min)))
    small_L_ub = iv_div(iv_add(iv_sqr(P.gm1), qt_Lmin2), iv_add(ONE_IV, qt_Lmin2)).hi
    check(small_L_ub < target_lo, f"{label}: small_L_ub={small_L_ub} >= target_lo={target_lo} (shrink L_min)")

    # 2. Pinned initial grid covering [L_min, L_max] with shared exact Decimal endpoints
    grid = [L_min]
    span = CTX_LO.subtract(P.L_max, L_min)
    for i in range(1, n_init):
        pt = CTX_LO.add(L_min, CTX_LO.divide(CTX_LO.multiply(span, Decimal(i)), Decimal(n_init)))
        check(grid[-1] < pt < P.L_max, f"{label}: bad grid point")
        grid.append(pt)
    grid.append(P.L_max)

    # Max-heap storing (-ub, box_id, a, b, ub)
    pt_cache: dict[Decimal, dict] = {}
    heap: list[tuple[Decimal, int, Decimal, Decimal, Decimal]] = []
    best_lo = ZERO_D
    pruned_max_ub = small_L_ub
    box_count = 0
    uid = 0

    for i in range(len(grid) - 1):
        a, b = grid[i], grid[i + 1]
        lb, ub = eval_box_sound(DInterval(a, b), P, pt_cache)
        box_count += 1
        if lb > best_lo:
            best_lo = lb
        uid += 1
        heapq.heappush(heap, (ub.copy_negate(), uid, a, b, ub))

    # Also cover the right endpoint [P.L_max_lo, 1/qt] (exact point or width-~1e-85 cap)
    cap_lb, cap_ub = eval_endpoint_cap_sound(P, pt_cache)
    if cap_lb > best_lo:
        best_lo = cap_lb
    if cap_ub > pruned_max_ub:
        pruned_max_ub = cap_ub

    while heap and box_count < max_boxes:
        neg_ub, _, a, b, ub = heap[0]
        global_ub = max(ub, pruned_max_ub)
        if best_lo >= target_lo and global_ub <= target_hi and CTX_HI.subtract(global_ub, best_lo) <= tol:
            break
        heapq.heappop(heap)
        if ub <= best_lo:
            if ub > pruned_max_ub:
                pruned_max_ub = ub
            continue
        m = DInterval(a, b).mid_dec()
        check(a < m < b, f"{label}: cannot bisect further [{a}, {b}]")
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
    check(cert_iv.lo >= target_lo and cert_iv.hi <= target_hi,
          f"{label}: certified {cert_iv} outside target [{target_lo}, {target_hi}] (boxes={box_count})")
    return cert_iv, box_count


def certify_regime3_benchmark(
    q_num: int,
    q_den: int,
    g_num: int,
    g_den: int,
    mode: str,
    L_min_str: str,
    label: str,
    n_init: int = 16,
    max_boxes: int = 600,
) -> tuple[Decimal, int]:
    """
    Certify Regime 3: Phi(gamma, q) = (gamma - 1)^2 via BOTH:
      (i) Lemma L5 exact polynomial certificate P(gamma, q) > 0 (covering ALL L in (0, 1/qt],
          and in particular (0, L_min]), AND
      (ii) Independent continuum B&B over [L_min, 1/qt] proving max R(L) < (gamma - 1)^2.
    """
    P = ProblemParams(q_num, q_den, g_num, g_den, mode)
    gm1_sq = iv_sqr(P.gm1)
    check(gm1_sq.lo == gm1_sq.hi, f"{label}: expect exact (gamma-1)^2")
    exact_val = gm1_sq.lo

    # (i) Lemma L5 exact algebraic certificate
    poly = p_ncvx_iv(P.gamma, P.q) if mode == "ncvx" else p_cvx_iv(P.gamma, P.q)
    check(poly.lo > ZERO_D, f"{label}: L5 polynomial not positive: {poly}")

    # (ii) Independent B&B cover of [L_min, L_max] proving R(L) < (gamma - 1)^2 strictly
    L_min = Decimal(L_min_str)
    grid = [L_min]
    span = CTX_LO.subtract(P.L_max, L_min)
    for i in range(1, n_init):
        grid.append(CTX_LO.add(L_min, CTX_LO.divide(CTX_LO.multiply(span, Decimal(i)), Decimal(n_init))))
    grid.append(P.L_max)

    pt_cache: dict[Decimal, dict] = {}
    _, cap_ub = eval_endpoint_cap_sound(P, pt_cache)
    check(cap_ub < exact_val, f"{label}: endpoint cap ub={cap_ub} not < {exact_val}")
    stack: list[tuple[Decimal, Decimal]] = [(grid[i], grid[i + 1]) for i in range(len(grid) - 1)]
    max_certified_ub = cap_ub
    box_count = 0

    while stack:
        check(box_count < max_boxes, f"{label}: exceeded max_boxes={max_boxes}")
        a, b = stack.pop()
        _, ub = eval_box_sound(DInterval(a, b), P, pt_cache)
        box_count += 1
        if ub < exact_val:
            if ub > max_certified_ub:
                max_certified_ub = ub
        else:
            m = DInterval(a, b).mid_dec()
            check(a < m < b, f"{label}: failed to separate below {exact_val} on [{a}, {b}]")
            stack.append((a, m))
            stack.append((m, b))

    check(max_certified_ub < exact_val, f"{label}: max_ub={max_certified_ub} not < {exact_val}")
    return max_certified_ub, box_count


def verify_continuum_benchmarks() -> None:
    print("--- [Suite 3] Global Continuum B&B Certification Across Regimes 2 & 3 (L6 Section 2) ---")
    # Regime 2 benchmarks
    r2_specs = [
        (1, 2, 11, 10, "ncvx", "0.05", "0.2118018", "0.2118020", "1e-8", "R2 NCVX (1/2, 11/10)"),
        (1, 2, 6, 5, "ncvx", "0.05", "0.1913194", "0.1913196", "1e-8", "R2 NCVX (1/2, 6/5)"),
        (1, 2, 4, 3, "ncvx", "0.05", "0.1825615", "0.1825616", "1e-8", "R2 NCVX (1/2, 4/3)"),
        (1, 2, 4, 3, "cvx", "0.05", "0.162991", "0.162992", "1e-7", "R2 CVX  (1/2, 4/3)"),
        (1, 4, 8, 5, "ncvx", "0.1", "0.4699246", "0.4699248", "1e-8", "R2 NCVX (1/4, 8/5)"),
        (1, 4, 8, 5, "cvx", "0.1", "0.414006", "0.414007", "1e-7", "R2 CVX  (1/4, 8/5)"),
        (1, 2, 7, 5, "ncvx", "0.05", "0.1878072", "0.1878074", "1e-8", "R2 NCVX (1/2, 7/5)"),
        (1, 2, 71, 50, "ncvx", "0.05", "0.191943076", "0.191943090", "1e-8", "R2 NCVX (1/2, 71/50) [true sup]"),
    ]
    results = {}
    chi_stats_suite = dict(CHI_CERT_STATS)
    for qn, qd, gn, gd, mode, Lmin, tlo, thi, tol, label in r2_specs:
        chi_stats_0 = dict(CHI_CERT_STATS)
        iv, nbox = certify_regime2_benchmark(qn, qd, gn, gd, mode, Lmin, tlo, thi, tol, label)
        results[label] = iv
        # Also verify strict separation over 1D quadratic bound max(1-gamma*q, gamma-1)^2
        g_iv = iv_rat(gn, gd)
        q_iv = iv_rat(qn, qd)
        b1d = max(iv_sqr(iv_sub(ONE_IV, iv_mul(g_iv, q_iv))).hi, iv_sqr(iv_sub(g_iv, ONE_IV)).hi)
        check(iv.lo > b1d, f"{label}: did not strictly exceed 1D bound {b1d}")
        print(f"  [PASS] {label:34s}: {fmt_iv(iv, 14)} (boxes={nbox}, 1D<={fmt_hi(b1d, 10)}; "
              f"{_chi_stats_delta(chi_stats_0)})")

    # Verify strict NCVX > CVX gap at cusps (1/2, 4/3) and (1/4, 8/5)
    check(results["R2 NCVX (1/2, 4/3)"].lo > results["R2 CVX  (1/2, 4/3)"].hi, "NCVX <= CVX at (1/2, 4/3)")
    check(results["R2 NCVX (1/4, 8/5)"].lo > results["R2 CVX  (1/4, 8/5)"].hi, "NCVX <= CVX at (1/4, 8/5)")

    # Separately certify the L = 4/5 rational slice at (q=1/2, gamma=71/50)
    P71 = ProblemParams(1, 2, 71, 50, "ncvx")
    chi_stats_0 = dict(CHI_CERT_STATS)
    pt_slice = eval_point_exact(Decimal("0.8"), P71, tol=Decimal("1e-26"))
    R_slice = pt_slice["R"]
    check(Decimal("0.1919428") <= R_slice.lo and R_slice.hi <= Decimal("0.1919430"),
          f"L=4/5 slice at (1/2, 71/50) outside [0.1919428, 0.1919430]: {R_slice}")
    check(results["R2 NCVX (1/2, 71/50) [true sup]"].lo > Decimal("0.1919430"),
          "True sup at (1/2, 71/50) must strictly exceed blueprint 0.1919430")
    print(f"  [PASS] NCVX (1/2, 71/50) L=4/5 slice    : {fmt_iv(R_slice, 14)} subset [0.1919428, 0.1919430] "
          f"({_chi_stats_delta(chi_stats_0)})")

    # Regime 3 benchmarks
    r3_specs = [
        (1, 2, 71, 50, "cvx", "0.02", "R3 CVX  (1/2, 71/50)", Decimal("0.1764")),
        (1, 2, 3, 2, "ncvx", "0.02", "R3 NCVX (1/2, 3/2)", Decimal("0.25")),
        (1, 4, 43, 25, "ncvx", "0.05", "R3 NCVX (1/4, 43/25)", Decimal("0.5184")),
    ]
    for qn, qd, gn, gd, mode, Lmin, label, exact_v in r3_specs:
        chi_stats_0 = dict(CHI_CERT_STATS)
        max_ub, nbox = certify_regime3_benchmark(qn, qd, gn, gd, mode, Lmin, label)
        disp_ub = fmt_hi(max_ub, 14)
        check(Decimal(disp_ub) < exact_v, f"{label}: outward displayed ub {disp_ub} >= exact {exact_v}")
        # NOTE: R(L) -> (gamma-1)^2 as L -> 0+, so sup_{L>0} R equals exact_v; the B&B bound below is
        # for the compact range [L_min, 1/qt] only. (0, L_min) rests on analytic Lemma L5 (P > 0 checked).
        print(f"  [PASS] {label:34s}: sup_{{L in [{Lmin}, 1/qt]}} R <= {disp_ub} < (gamma-1)^2 = {exact_v} "
              f"(boxes={nbox}; (0, {Lmin}) by Lemma L5, P>0; {_chi_stats_delta(chi_stats_0)})")

    # Certify strict NCVX > CVX at (1/2, 71/50)
    check(results["R2 NCVX (1/2, 71/50) [true sup]"].lo > Decimal("0.1764"), "NCVX <= CVX at (1/2, 71/50)")

    # The premise "chi > 0 on (0, s_end]" (no detachment before the test point / u_d bracket / s* bracket) is
    # machine-checked at every use above; a use whose certificate failed fell back to another test point.
    n_pieces = CHI_CERT_STATS["pieces"] - chi_stats_suite["pieces"]
    print(f"  [PASS] Suite 3 total: {_chi_stats_delta(chi_stats_suite)}; {n_pieces} accepted sweep pieces; "
          f"every arc/ray point evaluation and every box upper bound with s0 > 0 rests on a certified sweep.")


# =============================================================================
# 4. INDEPENDENT L2 / L4 GEOMETRY, KKT ATTAINMENT & 1D EXACTNESS AUDIT
# =============================================================================

def verify_l2_l4_and_1d_geometry() -> None:
    print("--- [Suite 4] Independent L2/L4 Obstacle Geometry, KKT Attainment, & 1D Exactness ---")
    # Test multiple (q, gamma, L) points spanning both Regime 1 (arc) and Regime 2 (ray)
    test_cases = [
        (1, 2, 11, 10, "0.95", "ray"),   # below cusp, Regime 2 detachment
        (1, 2, 6, 5, "0.97", "ray"),     # below cusp, Regime 2 detachment (L=0.90 is still arc)
        (1, 2, 4, 3, "0.90", "arc"),     # cusp
        (1, 2, 71, 50, "0.80", "arc"),   # above cusp, Regime 1 pure sphere
        (1, 4, 8, 5, "2.50", "arc"),     # q=1/4 cusp
        (1, 4, 6, 5, "2.80", "ray"),     # q=1/4 below cusp detachment
        (1, 2, 4, 3, "1.0", "arc"),      # exact boundary L = 1/qt = 1
        (1, 4, 8, 5, "3.0", "arc"),      # exact boundary L = 1/qt = 3
    ]
    chi_stats_0 = dict(CHI_CERT_STATS)
    n_neg = 0
    for qn, qd, gn, gd, L_str, expected_hint in test_cases:
        P = ProblemParams(qn, qd, gn, gd, "ncvx")
        L_d = Decimal(L_str)
        pt = eval_point_exact(L_d, P, tol=Decimal("1e-26"))
        check(pt["regime"] == expected_hint,
              f"Suite 4 regime label mismatch at ({qn}/{qd},{gn}/{gd},{L_str}): got {pt['regime']}, expected {expected_hint}")
        u0 = pt["u0"]
        s_star = pt["s_star"]
        s_cut = pt["s_cut"]

        # Negative control of the chi > 0 certificate at ray points: chi(u_0.hi) < 0, so the sweep must certify
        # (0, u_0.lo] and must REFUSE to reach u_0.hi (its certified prefix stops inside the u_d bracket).
        if pt["regime"] == "ray":
            s_pref = chi_positive_prefix(pt["u0"].hi, DInterval(L_d, L_d), P)
            check(pt["u0"].lo <= s_pref < pt["u0"].hi,
                  f"chi>0 certificate negative control failed at ({qn}/{qd},{gn}/{gd},{L_str}): prefix {s_pref}")
            n_neg += 1

        # Verify strict pre-cut ordering: 0 < u_0 <= s* < s_cut < L
        check(ZERO_D < u0.lo, f"u0 <= 0 at ({qn}/{qd},{gn}/{gd},{L_str})")
        check(u0.lo <= s_star.hi, f"u0 > s* at ({qn}/{qd},{gn}/{gd},{L_str})")
        check(s_star.hi < s_cut.lo, f"s* >= s_cut at ({qn}/{qd},{gn}/{gd},{L_str})")
        check(s_cut.hi < L_d, f"s_cut >= L at ({qn}/{qd},{gn}/{gd},{L_str})")

        # Verify unit speed, Frenet orthogonality, L4 projection identities & KKT at v* = z_0 + (s* - u_0) T_0
        st = eval_curve_state(u0, DInterval(L_d, L_d), P)
        # ||T||^2 == 1
        normT2 = iv_add(iv_sqr(st["Tx"]), iv_sqr(st["Ty"]))
        check(normT2.lo <= ONE_D <= normT2.hi, f"||T||^2 != 1: {normT2}")
        # T_x < 0, T_y > 0, N_x = T_y > 0
        check(st["Tx"].hi < ZERO_D and st["Ty"].lo > ZERO_D, f"Tangent signs wrong: T=({st['Tx']},{st['Ty']})")
        # L4 Eq (0.1): <2 e1 - z_0, T_0> == -2*qt*(L - u_0)
        v2mzx = iv_sub(TWO_IV, st["zx"])
        v2mzy = iv_neg(st["zy"])
        proj_T = iv_add(iv_mul(v2mzx, st["Tx"]), iv_mul(v2mzy, st["Ty"]))
        rhs_T = iv_neg(iv_mul(TWO_IV, iv_mul(P.qt, iv_sub(DInterval(L_d, L_d), u0))))
        check(proj_T.lo <= rhs_T.hi and rhs_T.lo <= proj_T.hi, f"L4 (0.1) T-projection failed: {proj_T} vs {rhs_T}")
        # L4 Eq (0.1): <2 e1 - z_0, N_0> = sigma_max > 0
        proj_N = iv_sub(iv_mul(v2mzx, st["Ty"]), iv_mul(v2mzy, st["Tx"]))
        check(proj_N.lo > ZERO_D, f"L4 (0.1) sigma_max <= 0: {proj_N}")

        # L4 KKT conditions at v* = z_0 + (s* - u_0) T_0:
        # <grad Q_0(v*), T_0> = Ep_curve(u_0) + (qt + 1)*(s* - u_0) == 0
        # <grad Q_0(v*), N_0> = chi(u_0) + (1/2)*sigma_max > 0
        kkt_T = iv_add(st["Ep_curve"], iv_mul(iv_add(P.qt, ONE_IV), iv_sub(s_star, u0)))
        kkt_N = iv_add(st["chi"], iv_mul(HALF_IV, proj_N))
        check(kkt_T.contains_zero(), f"L4 KKT <grad Q0, T0> != 0: {kkt_T}")
        check(kkt_N.lo > ZERO_D, f"L4 KKT <grad Q0, N0> <= 0: {kkt_N}")

        # Verify L4 exact attainment value Q(v*) == E_exact
        t_star = iv_sub(s_star, u0)
        vx = iv_add(st["zx"], iv_mul(t_star, st["Tx"]))
        vy = iv_add(st["zy"], iv_mul(t_star, st["Ty"]))
        Q_vstar = iv_add(
            iv_mul(P.half_qt, iv_sqr(iv_sub(DInterval(L_d, L_d), s_star))),
            iv_mul(HALF_IV, iv_add(iv_sqr(iv_sub(vx, P.x1x)), iv_sqr(vy))),
        )
        E_ex = pt["E"]
        check(Q_vstar.lo <= E_ex.hi and E_ex.lo <= Q_vstar.hi, f"L4 Q(v*) != E_exact: {Q_vstar} vs {E_ex}")

    # 1D exactness algebraic identity: max(|1 - g*q|, |g - 1|)^2 == max(1 - g*q, g - 1)^2 on (0,1) x (0,2)
    # Verified via factored cancellation-free gap g*(1 - q) > 0 on a 2D interval cover of [1e-4, 1-1e-4] x [1e-4, 2-1e-4]
    # PLUS direct unfactored point checks at every cell midpoint.
    nq, ng = 20, 40
    for iq in range(nq):
        q_iv = DInterval(iv_rat(iq, nq).lo if iq > 0 else Decimal("0.0001"),
                         iv_rat(iq + 1, nq).hi if iq + 1 < nq else Decimal("0.9999"))
        q_m = DInterval(q_iv.mid_dec(), q_iv.mid_dec())
        for ig in range(ng):
            g_iv = DInterval(iv_rat(2 * ig, ng).lo if ig > 0 else Decimal("0.0001"),
                             iv_rat(2 * (ig + 1), ng).hi if ig + 1 < ng else Decimal("1.9999"))
            g_m = DInterval(g_iv.mid_dec(), g_iv.mid_dec())
            # Exact algebraic identity:
            # - For g <= 1: (1 - g*q) - |g - 1| = (1 - g*q) - (1 - g) = g*(1 - q) > 0
            # - For g >= 1: (g - 1) - (-(1 - g*q)) = (g - 1) + (1 - g*q) = g*(1 - q) > 0
            gap_iv = iv_mul(g_iv, iv_sub(ONE_IV, q_iv))
            check(gap_iv.lo > ZERO_D, f"1D factored gap g*(1-q) <= 0 on {q_iv}x{g_iv}")
            a_m = iv_sub(ONE_IV, iv_mul(g_m, q_m))
            b_m = iv_sub(g_m, ONE_IV)
            if g_iv.hi <= ONE_D:
                check(a_m.lo > ZERO_D and iv_sub(a_m, iv_abs(b_m)).lo > ZERO_D,
                      f"1D direct point check failed for g<=1 at {q_m}x{g_m}")
            if g_iv.lo >= ONE_D:
                check(b_m.lo >= ZERO_D and iv_sub(b_m, iv_neg(a_m)).lo > ZERO_D,
                      f"1D direct point check failed for g>=1 at {q_m}x{g_m}")

    n_ray = sum(1 for case in test_cases if case[-1] == "ray")
    print(f"  [PASS] L2/L4 point checks at {len(test_cases)} samples ({n_ray} ray, {len(test_cases) - n_ray} arc; regime labels "
          f"asserted; KKT/attainment identities are non-trivial only at ray points) and d=1 sign g*(1-q)>0 passed; "
          f"{_chi_stats_delta(chi_stats_0)}; certificate refused s_end beyond u_d at {n_neg}/{n_ray} ray points.")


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
    print("STACK B INDEPENDENT DIRECTED-ROUNDING CROSS-CHECK VERIFIER (verify_cross_check.py)")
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

    run_primitive_self_tests()
    verify_phase_boundaries_and_regime1()
    verify_all_7_rational_witnesses()
    verify_continuum_benchmarks()
    verify_l2_l4_and_1d_geometry()

    # Re-confirm default context traps stayed active throughout entire run
    check(decimal.getcontext().traps[decimal.Inexact] and decimal.getcontext().traps[decimal.Rounded],
          "Default Decimal context Inexact/Rounded traps were disabled during execution!")

    elapsed_ms = (time.monotonic_ns() - t0) // 1_000_000
    sec = elapsed_ms // 1000
    rem = elapsed_ms % 1000
    print("================================================================================")
    print(f"ALL STACK B INDEPENDENT VERIFICATION SUITES PASSED (0 failures, {sec}.{rem:03d}s)")
    print("================================================================================")


if __name__ == "__main__":
    main()
