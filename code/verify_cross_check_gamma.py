#!/usr/bin/env python3
"""
Stack B add-on (code/verify_cross_check_gamma.py): extra-q branch and bound, minimum over gamma
================================================================================================
Second-arithmetic port of code/certify_gamma_opt.py (Stack A, exact Fraction / dyadic intervals)
to Stack B's 85-digit directed-rounding decimal.Decimal interval arithmetic. Pure stdlib, ZERO
floats. Everything geometric is IMPORTED from code/verify_cross_check.py (Stack B core):
ProblemParams, eval_curve_state, eval_point_exact and eval_box_sound, i.e. the same curve
evaluator, point certifier and box upper bounds as the core suites, in both modes ("ncvx" =
general class, "cvx" = convex class). In particular every box upper bound and every point
evaluation used here carries the in-line certificate "chi > 0 on (0, s_end]" of the core
(chi_positive_prefix), with the unconditional s0 = 0 bound as the last fallback inside
eval_box_sound; the certificate counts are printed on every line.

Three groups (select with argv: bench / cvx / ncvx; default all):

  (A) bench: enclosure of sup_{0 < L <= 1/qt} R(gamma, q, L) with NO pre-set acceptance band at
      (q, gamma) = (1/3, 13/10), (4/5, 11/10), (1/21, 3/2), (1/21, 19/10), general and convex
      class. Checks: width <= 1e-8, lower end above the 1D rate max{1 - gamma*q, gamma - 1}^2,
      general-class upper end below the Cortild-Ketels bound 1 - gamma*q*(3 - gamma - q), and
      convex <= general.

  (B) cvx: convex class, minimum over gamma. rho_cvx(., q) is convex in gamma and every extremizer
      at (gamma_i, L_i) gives the supporting line
          rho_cvx(gamma, q) >= [E_i + m_i*(gamma - gamma_i)] / f0_i     for all gamma,
      m_i = <prox(x1) - x1, e1> = z_x(s*) - x1_x on an arc point, = q*D*T_x(u_d) with
      D = p(u_d) + L - u_d on a ray point. Two lines at gamma_c -/+ delta with slopes of opposite
      sign plus a B&B upper bound at gamma_c enclose min_gamma rho_cvx and its argmin.
      q = 1/2, 1/4, 1/10. (q = 9/10 of Stack A is NOT covered here, see below.)

  (C) ncvx: general class, minimum over gamma. Parabola lower bound
          rho(gamma, q) >= [E_i + m_i*d - d^2/2] / f0_i,   d = gamma - gamma_i,
      swept left to right over [1, 2 - q] (each coverage step is checked by an outward-rounded
      inequality in reach()); outside [1, 2 - q] the known exact rates are >= (1 - q)^2, which is
      checked to exceed the optimum. With the B&B upper bound at gamma_c this encloses
      min_gamma rho(gamma, q). q = 1/2, 1/4, 1/10, 1/100.

The slopes m_i are computed from Stack B's own curve state (z_x, T_x, p) on Stack B's own
certified bracket of s* / u_d; nothing numerical is taken from Stack A. As an internal sanity
check each slope is also compared with a central finite difference of Stack B's own E_exact in
gamma (m_i = dE_exact/dgamma at fixed L by the envelope theorem; numerical check, tolerance 1e-7).

Cross-agreement with Stack A: the enclosures printed in logs/certify_gamma_opt.log are hard-coded
below (STACK_A_*), clearly as Stack A's values. Each Stack B enclosure is computed FIRST, with no
reference to them, and is then required to INTERSECT the Stack A enclosure (two enclosures of the
same number). This is a consistency check, not an acceptance band.

Not covered: Stack B's ProblemParams needs 1/qt = (1 - q)/q to be an exact Decimal (the B&B grid
ends exactly at L = 1/qt and the evaluator's domain is L <= 1/qt). This holds for q = 1/2, 1/4,
1/3, 4/5, 1/21, 1/10, 1/100 and fails for q = 9/10 (1/qt = 1/9), so the convex q = 9/10 case of
Stack A has no Stack B counterpart; one explicit line says so.

Scope: as in Stack A, the lower bounds of (B), (C) use the attainment half of Theorem MAIN and the
upper bounds the reachability half; given the theorem they are rigorous for the listed q only.

Exits 0 iff every check passes.
"""

import ast
import decimal
import hashlib
import heapq
import os
import sys
import time
from decimal import Decimal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verify_cross_check as B  # noqa: E402  (Stack B core: arithmetic, curve, B&B, chi > 0 certificate)

LO = B.CTX_LO
HI = B.CTX_HI
IV = B.DInterval
ZERO = B.ZERO_D
ONE = B.ONE_D
TWO = B.TWO_D
Q30 = Decimal("1e-30")
Q12 = Decimal("1e-12")
PT_TOL = Decimal("1e-24")


# ------------------------------------------------------------------------------------------------
# Stack A's printed enclosures (logs/certify_gamma_opt.log). Used ONLY after the Stack B enclosure
# has been computed, to check that the two enclosures intersect.
# ------------------------------------------------------------------------------------------------

STACK_A_BENCH = {
    # tag: ((Phi lo, Phi hi) general class, (Phi^CVX lo, Phi^CVX hi) convex class)
    "1_3_13_10": (("0.3645697863", "0.3645697927"), ("0.3449008956", "0.3449009022")),
    "4_5_11_10": (("0.0261990182", "0.0261990263"), ("0.0250986686", "0.0250986731")),
    "1_21_3_2": (("0.8773367986", "0.8773368037"), ("0.8638793649", "0.8638793716")),
    "1_21_19_10": (("0.8742528943", "0.8742529039"), ("0.8334161745", "0.8334161838")),
}
STACK_A_CVX_MIN = {
    # tag: ((min rho_cvx lo, hi), (argmin lo, hi))
    "1_2": (("0.1621094431", "0.1621094468"), ("1.36045414", "1.36055415")),
    "1_4": (("0.4129874123", "0.4129874187"), ("1.62311115", "1.62321116")),
    "1_10": (("0.6898639234", "0.6898639411"), ("1.82582256", "1.82592256")),
}
STACK_A_NCVX_MIN = {
    # tag: (min rho lo, hi)
    "1_2": ("0.1824931541", "0.1824931643"),
    "1_4": ("0.4686726949", "0.4686727051"),
    "1_10": ("0.7475056389", "0.7475056490"),
    "1_100": ("0.9717772919", "0.9717773021"),
}
# Stack B's OWN closed-form enclosures of Theorem L8 (logs/verify_cross_check_ext.log, EXT_B_SUITE_2):
# (gamma_CVX* lo, hi, rho_CVX* lo, hi)
STACK_B_EXT_CLOSED_FORM = {
    "1_2": ("1.36050414862614175944", "1.36050414862614175945",
            "0.16210944665005234397", "0.16210944665005234398"),
    "1_4": ("1.62316115532428891852", "1.62316115532428891853",
            "0.41298741853714059598", "0.41298741853714059599"),
}


# ------------------------------------------------------------------------------------------------
# Small helpers
# ------------------------------------------------------------------------------------------------

class Ledger:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0

    def record(self, name: str, ok: bool, detail: str) -> None:
        if ok:
            self.passed += 1
        else:
            self.failed += 1
        print(f"[{'PASS' if ok else 'FAIL'}] {name} | {detail}", flush=True)


HARD_FAIL = "hard check() failure inside the Stack B machinery (see the [FAIL] line on stderr)"


def fmt_s(t0_ns: int) -> str:
    ms = (time.monotonic_ns() - t0_ns) // 1_000_000
    return f"{ms // 1000}.{ms % 1000:03d}s"


def fmt_box(lo: Decimal, hi: Decimal, places: int) -> str:
    """Outward-rounded [lo, hi]."""
    return f"[{B.fmt_lo(lo, places)}, {B.fmt_hi(hi, places)}]"


def pow10(k: int) -> int:
    return int("1" + "0" * k)


def dec_to_rat(d: Decimal) -> tuple[int, int]:
    """Exact (numerator, denominator) of a finite Decimal."""
    sign, digits, exp = d.as_tuple()
    n = int("".join(str(x) for x in digits))
    if sign:
        n = -n
    if exp >= 0:
        return n * pow10(exp), 1
    return n, pow10(-exp)


def stack_b_supports_q(q_num: int, q_den: int) -> bool:
    """Stack B's ProblemParams needs 1/qt = (q_den - q_num)/q_num to be an exact 85-digit Decimal."""
    lm = B.iv_rat(q_den - q_num, q_num)
    return lm.lo == lm.hi


def make_params(q_num: int, q_den: int, gamma_d: Decimal, mode: str) -> "B.ProblemParams":
    g_num, g_den = dec_to_rat(gamma_d)
    P = B.ProblemParams(q_num, q_den, g_num, g_den, mode)
    B.check(P.gamma.lo == gamma_d and P.gamma.hi == gamma_d, f"gamma={gamma_d} is not carried exactly")
    B.check(P.gm1.lo > ZERO and P.gm1.hi < ONE, f"need 1 < gamma < 2, got {gamma_d}")
    return P


def chi_stats(before: dict[str, int]) -> str:
    d = {k: B.CHI_CERT_STATS[k] - before[k] for k in ("certified", "reused", "failed")}
    return (f"chi>0 premise certified on {d['certified']} sweeps "
            f"({d['reused']} via cached prefix, {d['failed']} fallbacks)")


def intersects(lo: Decimal, hi: Decimal, a_lo: str, a_hi: str) -> bool:
    return lo <= Decimal(a_hi) and Decimal(a_lo) <= hi


# ------------------------------------------------------------------------------------------------
# Point data: certified R(L), f0(L) and the gamma-slope of the extremizer at (gamma, L)
# ------------------------------------------------------------------------------------------------

def point_data(P: "B.ProblemParams", L_d: Decimal, cache: dict):
    """
    (R enclosure, f0 enclosure, slope enclosure m, regime) at the exact Decimal L_d, from Stack B's
    own certified point evaluation and its own curve state on the certified bracket:
      arc: prox(x1) = z(s*), s* in [s_lo, s_hi]:   m = z_x(s*) - x1_x;
      ray: chi(u_d) = 0, u_d in [u_lo, u_hi]:      m = q * D * T_x(u_d), D = p(u_d) + L - u_d.
    Returns slope None in the (never observed) 'transition' regime.
    """
    pt = B.eval_point_exact(L_d, P, tol=PT_TOL, cache=cache)
    L_iv = IV(L_d, L_d)
    f0 = B.iv_add(B.HALF_IV, B.iv_mul(P.half_qt, B.iv_sqr(L_iv)))
    reg = pt["regime"]
    slope = None
    if reg == "arc":
        br = pt["s_star"]
        st = B.eval_curve_state(br, L_iv, P, need_derivs=False)
        B.check(st["R_curve"].lo <= pt["R"].hi and pt["R"].lo <= st["R_curve"].hi, "arc state inconsistent with R")
        slope = B.iv_sub(st["zx"], P.x1x)
    elif reg == "ray":
        br = pt["u0"]
        st = B.eval_curve_state(br, L_iv, P, need_derivs=False)
        B.check(st["R_ray"].lo <= pt["R"].hi and pt["R"].lo <= st["R_ray"].hi, "ray state inconsistent with R")
        d_ray = B.iv_add(st["p"], B.iv_sub(L_iv, br))
        slope = B.iv_mul(P.q, B.iv_mul(d_ray, st["Tx"]))
    return pt["R"], f0, slope, reg


def slope_fd_check(P: "B.ProblemParams", L_d: Decimal, slope: "B.DInterval") -> bool:
    """
    Numerical sanity check of the slope inside Stack B: m = dE_exact/dgamma at fixed L (the curve does
    not depend on gamma; envelope theorem), compared with a central difference of Stack B's own
    certified E_exact at gamma -/+ 1e-9. Tolerance 1e-7 (the truncation error is O(1e-18)).
    """
    eta = Decimal("1e-9")
    g = P.gamma.lo
    e_pm = []
    for gg in (LO.subtract(g, eta), LO.add(g, eta)):
        Pp = make_params(P.q_num, P.q_den, gg, P.mode)
        e_pm.append(B.eval_point_exact(L_d, Pp, tol=PT_TOL)["E"])
    fd = B.iv_div(B.iv_sub(e_pm[1], e_pm[0]), IV(LO.multiply(TWO, eta), LO.multiply(TWO, eta)))
    diff = B.iv_abs(B.iv_sub(fd, slope))
    return diff.hi <= Decimal("1e-7")


def best_point(P: "B.ProblemParams", L_start: Decimal, cache: dict, rounds=(8, 64, 512, 4096)):
    """
    Heuristic search for a good L (ANY L in (0, 1/qt] gives a valid lower bound R(L) <= sup_L R);
    returns the certified point data at the best L found. NOT trusted for soundness.
    """
    L_max = P.L_max
    L_floor = LO.divide(L_max, Decimal(1 << 24))

    def clip(x: Decimal) -> Decimal:
        return LO.quantize(min(L_max, max(L_floor, x)), Q30)

    def val(x: Decimal) -> Decimal:
        return B.eval_point_exact(x, P, tol=PT_TOL, cache=cache)["R"].lo

    L0 = clip(L_start)
    for den in rounds:
        eta = LO.divide(L0, Decimal(den))
        x1, x2, x3 = clip(LO.subtract(L0, eta)), L0, clip(LO.add(L0, eta))
        cands = [x2, x1, x3]
        if x1 < x2 < x3:
            y1, y2, y3 = val(x1), val(x2), val(x3)
            d21 = LO.subtract(x2, x1)
            d23 = LO.subtract(x2, x3)
            e23 = LO.subtract(y2, y3)
            e21 = LO.subtract(y2, y1)
            num = LO.subtract(LO.multiply(LO.multiply(d21, d21), e23), LO.multiply(LO.multiply(d23, d23), e21))
            den_ = LO.subtract(LO.multiply(d21, e23), LO.multiply(d23, e21))
            if den_ != ZERO:
                xv = clip(LO.subtract(x2, LO.divide(num, LO.multiply(TWO, den_))))
                if x1 <= xv <= x3:
                    cands.append(xv)
        L0 = max(cands, key=val)
    r, f0, slope, reg = point_data(P, L0, cache)
    return L0, r, f0, slope, reg


# ------------------------------------------------------------------------------------------------
# Branch and bound for sup_L R(gamma, q, L) with no acceptance band
# ------------------------------------------------------------------------------------------------

def bnb_sup(q_num: int, q_den: int, gamma_d: Decimal, mode: str, tol: Decimal, L_start: Decimal | None = None,
            n_init: int = 16, max_boxes: int = 6000):
    """
    Certified enclosure [L_cert, U_cert] of sup_{0 < L <= 1/qt} R(gamma, q, L) with U - L <= tol, or None.
    Lower end: certified point values R(L).lo. Upper end: max over a cover of (0, 1/qt] by
      (0, L_min]: the unconditional s0 = 0 bound ((gamma-1)^2 + qt L^2)/(1 + qt L^2), increasing in L;
      [L_min, 1/qt]: Stack B's eval_box_sound on each box (chi > 0 certified in-line, s0 = 0 fallback).
    """
    P = make_params(q_num, q_den, gamma_d, mode)
    cache: dict = {}
    L_max = P.L_max
    L0 = L_start if L_start is not None else LO.divide(L_max, TWO)
    L_best, r_best, _, _, _ = best_point(P, L0, cache)
    L_cert = r_best.lo

    gm1_sq = B.iv_sqr(P.gm1)
    L_min = None
    u_small = None
    for k in range(4, 40):
        cand = LO.divide(L_max, Decimal(1 << k))
        qtc2 = B.iv_mul(P.qt, B.iv_sqr(IV(cand, cand)))
        us = B.iv_div(B.iv_add(gm1_sq, qtc2), B.iv_add(B.ONE_IV, qtc2)).hi
        if us <= L_cert:
            L_min, u_small = cand, us
            break
    if L_min is None:
        return None

    span = LO.subtract(L_max, L_min)
    pts = [L_min]
    for i in range(1, n_init):
        x = LO.add(L_min, LO.divide(LO.multiply(span, Decimal(i)), Decimal(n_init)))
        B.check(pts[-1] < x < L_max, "bad initial grid")
        pts.append(x)
    pts.append(L_max)

    heap: list = []
    boxes = 0

    def push(a: Decimal, b: Decimal) -> None:
        nonlocal boxes, L_cert, L_best
        lb, ub = B.eval_box_sound(IV(a, b), P, cache)
        boxes += 1
        if lb > L_cert:
            L_cert = lb
            L_best = IV(a, b).mid_dec()
        heapq.heappush(heap, (ub.copy_negate(), boxes, a, b, ub))

    for i in range(n_init):
        push(pts[i], pts[i + 1])
    while True:
        _, _, a, b, top_ub = heap[0]
        if HI.subtract(top_ub, L_cert) <= tol:
            break
        if boxes >= max_boxes:
            return None
        heapq.heappop(heap)
        m = IV(a, b).mid_dec()
        if not (a < m < b):
            return None
        push(a, m)
        push(m, b)
    U_cert = max(u_small, heap[0][4])
    return L_cert, U_cert, boxes, L_best, P


# ------------------------------------------------------------------------------------------------
# (A) Extra benchmarks
# ------------------------------------------------------------------------------------------------

def run_extra_benchmarks(ledger: Ledger) -> None:
    tol = Decimal("1e-8")
    specs = [
        ("1_3_13_10", 1, 3, "1.3"),
        ("4_5_11_10", 4, 5, "1.1"),
        ("1_21_3_2", 1, 21, "1.5"),
        ("1_21_19_10", 1, 21, "1.9"),
    ]
    for tag, qn, qd, g_str in specs:
        name = f"GAMMA_B_BENCH_Q_{tag}"
        t0 = time.monotonic_ns()
        st0 = dict(B.CHI_CERT_STATS)
        try:
            gamma_d = Decimal(g_str)
            res_n = bnb_sup(qn, qd, gamma_d, "ncvx", tol)
            res_c = bnb_sup(qn, qd, gamma_d, "cvx", tol)
            if res_n is None or res_c is None:
                ledger.record(name, False, "B&B did not converge")
                continue
            Ln, Un, bn, _, Pn = res_n
            Lc, Uc, bc, _, _ = res_c
            q_iv = Pn.q
            g_iv = Pn.gamma
            # 1D rate max{1 - gamma*q, gamma - 1}^2 and Cortild-Ketels bound 1 - gamma*q*(3 - gamma - q)
            a1 = B.iv_sqr(B.iv_sub(B.ONE_IV, B.iv_mul(g_iv, q_iv)))
            a2 = B.iv_sqr(Pn.gm1)
            d1_hi = max(a1.hi, a2.hi)
            ck = B.iv_sub(B.ONE_IV, B.iv_mul(B.iv_mul(g_iv, q_iv),
                                            B.iv_sub(B.iv_sub(B.iv_int(3), g_iv), q_iv)))
            ok = (
                HI.subtract(Un, Ln) <= tol and HI.subtract(Uc, Lc) <= tol
                and Ln > d1_hi and Lc > d1_hi
                and Un <= ck.lo
                and Lc <= Un
            )
            # Cross-agreement with Stack A (computed AFTER the Stack B enclosures above)
            (an_lo, an_hi), (ac_lo, ac_hi) = STACK_A_BENCH[tag]
            agree = intersects(Ln, Un, an_lo, an_hi) and intersects(Lc, Uc, ac_lo, ac_hi)
            det = (
                f"q={qn}/{qd}, gamma={g_str}: Phi in {fmt_box(Ln, Un, 10)} (boxes={bn}), "
                f"Phi^CVX in {fmt_box(Lc, Uc, 10)} (boxes={bc}); both > 1D {B.fmt_hi(d1_hi, 6)}, "
                f"NCVX <= CK {B.fmt_lo(ck.lo, 6)}, CVX <= NCVX; Stack A: Phi in [{an_lo}, {an_hi}], "
                f"Phi^CVX in [{ac_lo}, {ac_hi}], enclosures intersect: {agree}; {chi_stats(st0)}, {fmt_s(t0)}"
            )
            ledger.record(name, ok and agree, det)
        except SystemExit:
            ledger.record(name, False, HARD_FAIL)
        except (ArithmeticError, ValueError, KeyError, TypeError) as exc:
            ledger.record(name, False, f"exception {type(exc).__name__}: {exc}")


# ------------------------------------------------------------------------------------------------
# (B) Convex class: min over gamma by two supporting lines
# ------------------------------------------------------------------------------------------------

def certify_cvx_min(q_num: int, q_den: int, gamma_c: Decimal, delta: Decimal, closed_form=None):
    tol = Decimal("1e-10")
    res = bnb_sup(q_num, q_den, gamma_c, "cvx", tol)
    if res is None:
        return False, "B&B at gamma_c did not converge", None
    _, U_c, boxes, L_star, _ = res
    lines = []
    for gam in (LO.subtract(gamma_c, delta), LO.add(gamma_c, delta)):
        P = make_params(q_num, q_den, gam, "cvx")
        L_i, r, f0, slope, reg = best_point(P, L_star, {}, rounds=(64, 1024, 16384, 262144))
        if slope is None:
            return False, f"no slope available (regime {reg}) at gamma={gam}", None
        if not slope_fd_check(P, L_i, slope):
            return False, f"slope {slope} disagrees with the finite difference of E_exact at gamma={gam}", None
        lines.append((gam, r, B.iv_div(slope, f0), reg))
    (ga, ra, sa, rega), (gb, rb, sb, regb) = lines
    if not (sa.hi < ZERO < sb.lo):
        return False, f"slopes do not bracket the minimum: {sa.hi} / {sb.lo}", None
    # For gamma in [ga, gb]:  rho >= ra.lo + sa.lo*(gamma - ga)  (decreasing)  and
    #                         rho >= rb.lo + sb.hi*(gamma - gb)  (increasing).
    # For ANY gx in [ga, gb]: min over [ga, gb] of the max of the two is >= min(A(gx), B(gx)).
    num = LO.add(LO.subtract(rb.lo, ra.lo), LO.subtract(LO.multiply(sa.lo, ga), LO.multiply(sb.hi, gb)))
    gx = LO.quantize(LO.divide(num, LO.subtract(sa.lo, sb.hi)), Q30)
    if not (ga < gx < gb):
        return False, f"line intersection {gx} outside ({ga}, {gb})", None
    v_a = LO.add(ra.lo, LO.multiply(sa.lo, HI.subtract(gx, ga)))      # sa.lo < 0: round the factor up
    v_b = LO.add(rb.lo, LO.multiply(sb.hi, LO.subtract(gx, gb)))      # sb.hi > 0, factor < 0: round it down
    V = min(v_a, v_b)
    # Consistency: both lines are lower bounds of rho_cvx for ALL gamma, so at gamma_c they must not exceed U_c.
    at_c_a = LO.add(ra.lo, LO.multiply(sa.lo, HI.subtract(gamma_c, ga)))
    at_c_b = LO.add(rb.lo, LO.multiply(sb.hi, LO.subtract(gamma_c, gb)))
    if at_c_a > U_c or at_c_b > U_c:
        return False, f"supporting line exceeds the B&B upper bound at gamma_c: {at_c_a} / {at_c_b} > {U_c}", None
    ok = (
        V <= U_c
        and ra.lo > U_c and rb.lo > U_c       # every gamma outside (ga, gb) has rho > rho(gamma_c)
        and HI.subtract(U_c, V) <= Decimal("1e-7")
    )
    det = (
        f"q={q_num}/{q_den}: min_gamma rho_cvx in {fmt_box(V, U_c, 10)} (width {B.fmt_hi(HI.subtract(U_c, V), 12)}), "
        f"argmin in ({B.fmt_lo(ga, 8)}, {B.fmt_hi(gb, 8)}); supporting lines at gamma_c -/+ {delta} "
        f"({rega}/{regb}) with slopes < {B.fmt_hi(sa.hi, 8)} and > {B.fmt_lo(sb.lo, 8)} (finite-difference "
        f"check of both slopes passed), B&B at gamma_c boxes={boxes}"
    )
    if closed_form is not None:
        g_lo, g_hi, r_lo, r_hi = (Decimal(x) for x in closed_form)
        ok_cf = ga < g_lo and g_hi < gb and V <= r_lo and r_hi <= U_c
        ok = ok and ok_cf
        det += f"; Stack B ext closed-form gamma_CVX* and rho_CVX* = tan^2(alpha*) lie inside: {ok_cf}"
    return ok, det, (V, U_c, ga, gb)


def run_cvx_min(ledger: Ledger) -> None:
    specs = [
        ("1_2", 1, 2, "1.360504148626"),
        ("1_4", 1, 4, "1.623161155324"),
        ("1_10", 1, 10, "1.82587256"),
        ("9_10", 9, 10, "1.054874091"),
    ]
    for tag, qn, qd, gc_str in specs:
        name = f"GAMMA_B_CVX_MIN_OVER_GAMMA_Q_{tag}"
        if not stack_b_supports_q(qn, qd):
            print(f"[NOTE] {name} | NOT COVERED by Stack B: q={qn}/{qd} has 1/qt = {qd - qn}/{qn}, which is not "
                  f"an exact Decimal; Stack B's ProblemParams / B&B grid need the exact endpoint L = 1/qt. "
                  f"This case is certified by Stack A only (logs/certify_gamma_opt.log).", flush=True)
            continue
        t0 = time.monotonic_ns()
        st0 = dict(B.CHI_CERT_STATS)
        try:
            ok, det, encl = certify_cvx_min(qn, qd, Decimal(gc_str), Decimal("0.00005"),
                                            STACK_B_EXT_CLOSED_FORM.get(tag))
            if encl is not None:
                V, U_c, ga, gb = encl
                (a_lo, a_hi), (ag_lo, ag_hi) = STACK_A_CVX_MIN[tag]
                agree = intersects(V, U_c, a_lo, a_hi) and intersects(ga, gb, ag_lo, ag_hi)
                ok = ok and agree
                det += (f"; Stack A: min in [{a_lo}, {a_hi}], argmin in ({ag_lo}, {ag_hi}), "
                        f"enclosures intersect: {agree}")
            ledger.record(name, ok, f"{det}; {chi_stats(st0)}, {fmt_s(t0)}")
        except SystemExit:
            ledger.record(name, False, HARD_FAIL)
        except (ArithmeticError, ValueError, KeyError, TypeError) as exc:
            ledger.record(name, False, f"exception {type(exc).__name__}: {exc}")


# ------------------------------------------------------------------------------------------------
# (C) General class: min over gamma by a parabola sweep
# ------------------------------------------------------------------------------------------------

def parabola_lb(r_lo: Decimal, s: Decimal, f0_lo: Decimal, dd: Decimal) -> Decimal:
    """Rounded-down value of  r_lo + s*dd - dd^2/(2*f0_lo)  for dd >= 0, f0_lo > 0."""
    lin = LO.multiply(s, dd)
    quad = HI.divide(HI.multiply(dd, dd), LO.multiply(TWO, f0_lo))
    return LO.subtract(LO.add(r_lo, lin), quad)


def parabola_holds(r_lo: Decimal, s: Decimal, f0_lo: Decimal, T: Decimal, dd: Decimal) -> bool:
    """Outward-rounded test of  r_lo + s*dd - dd^2/(2*f0_lo) >= T."""
    return parabola_lb(r_lo, s, f0_lo, dd) >= T


def reach(r_lo: Decimal, s: Decimal, f0_lo: Decimal, T: Decimal) -> Decimal:
    """
    A certified D >= 0 with r_lo + s*d - d^2/(2*f0_lo) >= T for ALL d in [0, D]: the left side is
    concave in d and >= T at d = 0 (caller checks r_lo > T), so it suffices to test d = D.
    The candidate D comes from the closed-form positive root D* = f0_lo*(s + sqrt(s^2 + 2(r_lo - T)/f0_lo));
    soundness rests only on the outward-rounded test parabola_holds(D). As a redundancy check of that test
    against the closed form, the inequality must also FAIL just beyond the root (at 1.00001 * D*).
    """
    disc = LO.add(LO.multiply(s, s), LO.divide(LO.multiply(TWO, LO.subtract(r_lo, T)), f0_lo))
    root = LO.multiply(f0_lo, LO.add(s, B.d_sqrt_lo(disc)))
    if root <= ZERO:
        return ZERO
    beyond = HI.multiply(root, Decimal("1.00001"))
    B.check(not parabola_holds(r_lo, s, f0_lo, T, beyond),
            f"parabola inequality still holds beyond its closed-form root {root}: the two disagree")
    dd = LO.quantize(LO.multiply(root, Decimal("0.999999")), Q30)
    while dd > ZERO and not parabola_holds(r_lo, s, f0_lo, T, dd):
        dd = LO.quantize(LO.divide(dd, TWO), Q30)
    return max(dd, ZERO)


def certify_ncvx_min(q_num: int, q_den: int, gamma_c: Decimal, eps: Decimal):
    tol = Decimal("1e-10")
    res = bnb_sup(q_num, q_den, gamma_c, "ncvx", tol)
    if res is None:
        return False, "B&B at gamma_c did not converge", None
    L_c, U_c, boxes, L_star, P_c = res
    T = LO.subtract(L_c, eps)
    q_iv = P_c.q
    g_end = B.iv_sub(B.TWO_IV, q_iv).hi
    if not (B.iv_sqr(B.iv_sub(B.ONE_IV, q_iv)).lo > U_c):
        return False, "(1-q)^2 does not exceed the optimum; Phase I / III ends not excluded", None
    pos = ONE
    guess = Decimal("0.01")
    L_prev = L_star
    n_pts = 0
    n_retry = 0
    n_reg = {"arc": 0, "ray": 0}
    used: list = []
    while pos < g_end:
        gam = LO.add(pos, guess)
        if gam >= g_end:
            gam = LO.divide(LO.add(pos, g_end), TWO)
        gam = LO.quantize(gam, Q12)
        if not (pos < gam < g_end):
            return False, f"sweep stalled at gamma={pos}", None
        P = make_params(q_num, q_den, gam, "ncvx")
        L_i, r, f0, slope, reg = best_point(P, L_prev, {})
        n_pts += 1
        if slope is None:
            return False, f"no slope available (regime {reg}) at gamma={gam}", None
        if r.lo <= T:
            return False, f"R={r.lo} <= target at gamma={gam}", None
        if not slope_fd_check(P, L_i, slope):
            return False, f"slope {slope} disagrees with the finite difference of E_exact at gamma={gam}", None
        s = B.iv_div(slope, f0)
        # rho(gamma) >= R + s*d - d^2/(2 f0), d = gamma - gam; d = -D <= 0 uses -s.hi, d = +D >= 0 uses s.lo
        left = reach(r.lo, s.hi.copy_negate(), f0.lo, T)     # gamma in [gam - left, gam]
        right = reach(r.lo, s.lo, f0.lo, T)                  # gamma in [gam, gam + right]
        if HI.subtract(gam, left) > pos:
            guess = LO.divide(LO.subtract(gam, pos), TWO)
            n_retry += 1
            if n_retry > 4000 or guess < Decimal("1e-12"):
                return False, f"sweep could not cover gamma={pos}", None
            continue
        pos = LO.add(gam, right)
        guess = max(LO.multiply(right, Decimal("0.7")), Decimal("1e-9"))
        L_prev = L_i
        n_reg[reg] += 1
        used.append((gam, r.lo, s, f0.lo))
        if n_pts > 20000:
            return False, "too many sweep points", None
    # Consistency of every sweep parabola with the upper bound: each parabola is a lower bound of rho for ALL
    # gamma, so its (rounded-down) value at gamma_c must not exceed the B&B upper bound U_c >= rho(gamma_c).
    for gam, r_lo, s, f0_lo in used:
        if gam <= gamma_c:
            val_c = parabola_lb(r_lo, s.lo, f0_lo, LO.subtract(gamma_c, gam))
        else:
            val_c = parabola_lb(r_lo, s.hi.copy_negate(), f0_lo, LO.subtract(gam, gamma_c))
        if val_c > U_c:
            return False, (f"parabola from gamma={gam} gives rho(gamma_c) >= {val_c} > B&B upper bound {U_c}: "
                           f"lower and upper bounds contradict each other"), None
    c_lo = B.iv_div(B.iv_sub(B.ONE_IV, IV(U_c, U_c)), q_iv).lo
    c_hi = B.iv_div(B.iv_sub(B.ONE_IV, IV(T, T)), q_iv).hi
    det = (
        f"q={q_num}/{q_den}: min_gamma rho in {fmt_box(T, U_c, 10)}, i.e. (1 - min rho)/q in {fmt_box(c_lo, c_hi, 8)}; "
        f"upper end = B&B at gamma_c={gamma_c} (boxes={boxes}); lower end = parabola sweep of [1, {g_end}] with "
        f"{n_pts} points ({n_reg['arc']} arc / {n_reg['ray']} ray, {n_retry} retries; finite-difference check of every "
        f"slope passed; every parabola <= U_c at gamma_c), ends by (1-q)^2 > optimum"
    )
    return True, det, (T, U_c)


def run_ncvx_min(ledger: Ledger) -> None:
    specs = [
        ("1_2", 1, 2, "1.32358828"),
        ("1_4", 1, 4, "1.55049841"),
        ("1_10", 1, 10, "1.71649672"),
        ("1_100", 1, 100, "1.83051962"),
    ]
    for tag, qn, qd, gc_str in specs:
        name = f"GAMMA_B_NCVX_MIN_OVER_GAMMA_Q_{tag}"
        t0 = time.monotonic_ns()
        st0 = dict(B.CHI_CERT_STATS)
        try:
            ok, det, encl = certify_ncvx_min(qn, qd, Decimal(gc_str), Decimal("1e-8"))
            if encl is not None:
                T, U_c = encl
                a_lo, a_hi = STACK_A_NCVX_MIN[tag]
                agree = intersects(T, U_c, a_lo, a_hi)
                ok = ok and agree
                det += f"; Stack A: min in [{a_lo}, {a_hi}], enclosures intersect: {agree}"
            ledger.record(name, ok, f"{det}; {chi_stats(st0)}, {fmt_s(t0)}")
        except SystemExit:
            ledger.record(name, False, HARD_FAIL)
        except (ArithmeticError, ValueError, KeyError, TypeError) as exc:
            ledger.record(name, False, f"exception {type(exc).__name__}: {exc}")


# ------------------------------------------------------------------------------------------------
# Self-audit and entry point
# ------------------------------------------------------------------------------------------------

def zero_float_audit(path: str) -> tuple[bool, str]:
    """
    No float/complex literals, no float()/round()/pow()/complex names, no true division, no powers,
    no Decimal method that bypasses the directed contexts (sqrt/exp/ln/log10), imports limited to the
    stdlib modules below and the Stack B core.
    """
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    bad: list[str] = []
    allowed = {"ast", "hashlib", "heapq", "os", "sys", "time", "decimal", "verify_cross_check"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and type(node.value).__name__ in ("float", "complex"):
            bad.append(f"float literal at line {node.lineno}")
        elif isinstance(node, ast.Name) and node.id in ("float", "round", "pow", "complex"):
            bad.append(f"{node.id} at line {node.lineno}")
        elif isinstance(node, ast.Attribute) and node.attr in ("sqrt", "exp", "ln", "log10"):
            bad.append(f".{node.attr} at line {node.lineno}")
        elif isinstance(node, ast.Import):
            bad += [f"import {n.name}" for n in node.names if n.name.split(".")[0] not in allowed]
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] not in allowed:
            bad.append(f"from {node.module} import")
        elif isinstance(node, (ast.BinOp, ast.AugAssign)) and isinstance(node.op, (ast.Div, ast.Pow)):
            bad.append(f"true division or power at line {node.lineno}")
    ok = not bad
    return ok, ("0 float literals/calls, 0 true divisions, 0 powers; imports: stdlib + verify_cross_check only"
                if ok else "; ".join(bad))


def main() -> int:
    t0 = time.monotonic_ns()
    here = os.path.dirname(os.path.abspath(__file__))
    bar = "=" * 96
    print(bar)
    print("STACK B ADD-ON: EXTRA-q BRANCH AND BOUND, MIN OVER GAMMA (code/verify_cross_check_gamma.py)")
    print(bar)
    for fname in ("verify_cross_check_gamma.py", "verify_cross_check.py"):
        with open(os.path.join(here, fname), "rb") as fh:
            print(f"SHA-256     : {hashlib.sha256(fh.read()).hexdigest()}  code/{fname}")
    print(f"Python      : {sys.version.splitlines()[0]}")
    print(f"Backend     : Pure Python decimal.Decimal ({B.PREC}-digit ROUND_FLOOR / ROUND_CEILING), "
          f"curve / B&B / chi>0 certificate imported from code/verify_cross_check.py")
    print(bar, flush=True)

    ledger = Ledger()
    ok_ast, det_ast = zero_float_audit(os.path.join(here, "verify_cross_check_gamma.py"))
    try:
        B.ast_zero_float_self_audit(os.path.join(here, "verify_cross_check_gamma.py"))
        B.ast_zero_float_self_audit(os.path.join(here, "verify_cross_check.py"))
    except SystemExit:
        ok_ast = False
        det_ast += "; Stack B core AST audit failed"
    ledger.record("GAMMA_B_ZERO_FLOAT_AST_AUDIT", ok_ast, det_ast + "; Stack B core audit of this file and of the core passed")

    only = set(sys.argv[1:])
    unknown = only - {"bench", "cvx", "ncvx"}
    if unknown:
        print(f"[FAIL] unknown group(s): {sorted(unknown)} (use bench / cvx / ncvx)", file=sys.stderr)
        return 2
    if not only or "bench" in only:
        run_extra_benchmarks(ledger)
    if not only or "cvx" in only:
        run_cvx_min(ledger)
    if not only or "ncvx" in only:
        run_ncvx_min(ledger)

    # Default-context traps must still be armed (no bare inexact Decimal operation slipped through)
    ctx = decimal.getcontext()
    ledger.record("GAMMA_B_DECIMAL_TRAPS_ACTIVE", bool(ctx.traps[decimal.Inexact] and ctx.traps[decimal.Rounded]),
                  "default Decimal context still traps Inexact and Rounded")

    print(bar)
    print(f"{ledger.passed}/{ledger.passed + ledger.failed} checks passed")
    if ledger.failed == 0:
        print(f"ALL STACK B GAMMA SUITES PASSED (0 failures, {fmt_s(t0)})")
    else:
        print(f"STACK B GAMMA SUITES FAILED ({ledger.failed} failures, {fmt_s(t0)})")
    print(bar, flush=True)
    return 0 if ledger.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
