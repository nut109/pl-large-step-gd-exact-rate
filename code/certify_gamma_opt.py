#!/usr/bin/env python3
"""
Stack A add-on (code/certify_gamma_opt.py): machine checks of statements that were analytic-only.
==================================================================================================
Pure Python stdlib; exact `fractions.Fraction` + outward dyadic `QInterval` arithmetic imported
from code/certify_exact.py (no floats).  Three groups of checks:

  (A) Branch-and-bound enclosures of sup_L R(gamma, q, L) at parameters outside q in {1/2, 1/4}
      (q = 1/3, 4/5, 1/21 < 1/17, and the optimal-stepsize points at q = 1/10, 9/10, 1/100).
      No hard-coded acceptance band: the checks are enclosure width <= tol, lower end above the
      one-dimensional rate max{1-gamma*q, gamma-1}^2, upper end below the Cortild-Ketels bound
      1 - gamma*q*(3-gamma-q), and convex <= nonconvex.

  (B) Convex class, "minimum over gamma" (Theorem L8(1)).  For a convex 1-smooth f the map
      t -> f(x0 - t*grad f(x0)) is convex, so rho_cvx(., q) (a supremum of such maps divided by
      f(x0)) is convex in gamma, and every extremizer f_i of Theorems L4/L7 at (gamma_i, L_i) gives
      a supporting line valid for ALL gamma in (0, 2):
          rho_cvx(gamma, q) >= [E_i + m_i*(gamma - gamma_i)] / f0_i,
      where E_i = f_i(x1), f0_i = f_i(x0) = 1/2 + qt*L_i^2/2 and m_i = d/dgamma f_i(x0 - gamma*e1)
      = <prox(x1) - x1, e1> (f_i is a Moreau envelope, grad f_i(x) = x - prox(x), grad f_i(x0) = e1).
      On Branch A, prox(x1) = z(s*), so m_i = z_x(s*) - x1_x; on Branch B, prox(x1) - x1 = q*D*T(u_d),
      so m_i = q*D*T_x(u_d) with D = p(u_d) + L - u_d.  Two lines with slopes of opposite sign at
      gamma_c -/+ delta, together with a B&B upper bound at gamma_c, enclose BOTH the optimal rate
      min_gamma rho_cvx and the optimal stepsize (argmin within delta of gamma_c).

  (C) General (nonconvex) class, "minimum over gamma".  For a 1-smooth f, t -> f(x0 - t*g) has a
      |g|^2-Lipschitz derivative (|g| = 1 here), so
          rho(gamma, q) >= [E_i + m_i*(gamma - gamma_i) - (gamma - gamma_i)^2/2] / f0_i.
      A left-to-right sweep of [1, 2-q] with such parabolas proves rho(gamma, q) >= T on the whole
      interval; outside it the rate is (1-gamma*q)^2 resp. (gamma-1)^2 >= (1-q)^2 (Cortild-Ketels,
      exact).  With the B&B upper bound at gamma_c this encloses min_gamma rho(gamma, q), hence the
      speed-limit quotient (1 - min rho)/q, at q = 1/2, 1/4, 1/10, 1/100.

What this does and does not establish.  The lower bounds in (B), (C) use the attainment half of
Theorem MAIN (the extremizer f_i lies in the class, f_i(x1) = E_exact, and its prox point is the
minimiser on the arc / tangent ray); the upper bounds use the reachability half (rho <= Phi).
Given the theorem, (B) and (C) are rigorous for the listed q.  They are NOT a proof for all q,
and the limits q -> 0+ and q -> 1- of Theorem L8 remain analytic statements: the values printed
for q = 1/10, 1/100 and 9/10 are certified at those q only.

Exits 0 iff every check passes.
"""

import ast
import hashlib
import heapq
import os
import sys
from fractions import Fraction
from time import monotonic_ns

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import certify_exact as A  # noqa: E402

F0 = Fraction(0)
F1 = Fraction(1)
QI = A.QInterval


def dy(x: Fraction, bits: int = 44) -> Fraction:
    """Round down to a dyadic rational so that exact arithmetic stays small."""
    return A.floor_dyadic(x, bits)


# ------------------------------------------------------------------------------------------------
# Point data: certified R(L), f0(L) and the gamma-slope of the extremizer at (gamma, L)
# ------------------------------------------------------------------------------------------------

def point_data(geom: "A.CurveGeom", L: Fraction, tol_bits: int, hint: Fraction | None = None):
    """Return (R enclosure, f0 enclosure, slope enclosure m, regime, s_mid) at exact rational L."""
    r, reg, mid = geom.certify_point_L(L, tol_bits=tol_bits, s_hint=hint)
    br = geom.last_bracket
    assert br is not None
    L_iv = QI.pt(L)
    g = geom.eval_curve(br, L_iv)
    f0 = geom.f0(L_iv)
    if reg == "ARC":
        # prox(x1) = z(s*), s* in br
        slope = g["zx"] - geom.x1
    else:
        # chi(u_d) = 0, u_d in br: z(u_d) - x1 = p*T, ray minimiser t* gives prox(x1) - x1 = q*D*T
        D = g["p"] + L_iv - br
        slope = D * g["Tx"] * geom.q
    return r, f0, slope, reg, mid


def best_point(geom: "A.CurveGeom", L_start: Fraction, tol_bits: int, rounds=(8, 64, 512, 4096)):
    """
    Heuristic search for a good L (any L gives a valid lower bound R(L) <= Phi); returns the
    certified point data at the best L found.  NOT trusted for soundness.
    """
    L_max = geom.L_max
    L_floor = L_max / (1 << 24)

    def clip(x: Fraction) -> Fraction:
        return dy(min(L_max, max(L_floor, x)))

    cache: dict[Fraction, Fraction] = {}

    def val(x: Fraction) -> Fraction:
        if x not in cache:
            cache[x] = geom.certify_point_L(x, tol_bits=26)[0].lo
        return cache[x]

    L0 = clip(L_start)
    for den in rounds:
        eta = L0 / den
        cands = [L0, clip(L0 - eta), clip(L0 + eta)]
        x1, x2, x3 = cands[1], cands[0], cands[2]
        if x1 < x2 < x3:
            y1, y2, y3 = val(x1), val(x2), val(x3)
            num = (x2 - x1) ** 2 * (y2 - y3) - (x2 - x3) ** 2 * (y2 - y1)
            den_ = (x2 - x1) * (y2 - y3) - (x2 - x3) * (y2 - y1)
            if den_ != 0:
                xv = clip(x2 - num / (2 * den_))
                if x1 <= xv <= x3:
                    cands.append(xv)
        L0 = max(cands, key=val)
    r, f0, slope, reg, mid = point_data(geom, L0, tol_bits)
    return L0, r, f0, slope, reg, mid


# ------------------------------------------------------------------------------------------------
# Branch and bound for sup_L R(gamma, q, L) with no acceptance band
# ------------------------------------------------------------------------------------------------

def bnb_sup(q: Fraction, gamma: Fraction, convex: bool, tol: Fraction, L_start: Fraction | None = None,
            n_init: int = 16, max_boxes: int = 6000):
    """
    Certified enclosure [L_cert, U_cert] of sup_{0 < L <= 1/qt} R(gamma, q, L) with U - L <= tol.
    Every box upper bound is conditional only on the curve formulas: the premise chi > 0 on
    (0, s0] is certified in-line by CurveGeom.chi_positive_upto.
    """
    geom = A.CurveGeom(q, gamma, convex=convex)
    L_max = geom.L_max
    gm1_sq = (gamma - F1) ** 2
    L_best, r_best, _, _, _, _ = best_point(geom, L_start if L_start is not None else L_max / 2, 44)
    L_cert = r_best.lo
    # (0, L_min]: the s0 = 0 bound ((gamma-1)^2 + qt L^2)/(1 + qt L^2) is increasing in L
    L_min = None
    for k in range(4, 40):
        cand = L_max / (1 << k)
        u_small = (gm1_sq + geom.qt * cand * cand) / (F1 + geom.qt * cand * cand)
        if u_small <= L_cert:
            L_min = cand
            break
    if L_min is None:
        return None
    pts = [L_min + (L_max - L_min) * Fraction(i, n_init) for i in range(n_init + 1)]
    heap: list = []
    boxes = 0
    prev = None
    for i in range(n_init):
        ub, h = geom.box_upper_bound(pts[i], pts[i + 1], s_hint=prev)
        prev = h
        boxes += 1
        heapq.heappush(heap, (-ub, boxes, pts[i], pts[i + 1], h))
    while True:
        neg_ub, _, a, b, sh = heap[0]
        top_ub = -neg_ub
        if top_ub - L_cert <= tol:
            break
        if boxes >= max_boxes:
            return None
        heapq.heappop(heap)
        m = (a + b) / 2
        for (x, y) in ((a, m), (m, b)):
            ub, h = geom.box_upper_bound(x, y, s_hint=sh)
            boxes += 1
            heapq.heappush(heap, (-ub, boxes, x, y, h))
        r_m = geom.certify_point_L(m, tol_bits=44, s_hint=sh)[0]
        if r_m.lo > L_cert:
            L_cert = r_m.lo
            L_best = m
    U_cert = max(u_small, -heap[0][0])
    return L_cert, U_cert, boxes, L_best, geom


def d1_rate(q: Fraction, gamma: Fraction) -> Fraction:
    return max(F1 - gamma * q, gamma - F1) ** 2


def ck_bound(q: Fraction, gamma: Fraction) -> Fraction:
    return F1 - gamma * q * (3 - gamma - q)


# ------------------------------------------------------------------------------------------------
# (A) Extra benchmarks
# ------------------------------------------------------------------------------------------------

def run_extra_benchmarks(ledger: "A.CheckLedger") -> None:
    tol = Fraction(1, 10**8)
    specs = [
        ("1_3_13_10", Fraction(1, 3), Fraction(13, 10)),
        ("4_5_11_10", Fraction(4, 5), Fraction(11, 10)),
        ("1_21_3_2", Fraction(1, 21), Fraction(3, 2)),
        ("1_21_19_10", Fraction(1, 21), Fraction(19, 10)),
    ]
    for tag, q, gamma in specs:
        t0 = monotonic_ns()
        res_n = bnb_sup(q, gamma, False, tol)
        res_c = bnb_sup(q, gamma, True, tol)
        ok = res_n is not None and res_c is not None
        det = "B&B did not converge"
        if ok:
            Ln, Un, bn, _, gn = res_n
            Lc, Uc, bc, _, gc = res_c
            ok = (
                Un - Ln <= tol and Uc - Lc <= tol
                and Ln > d1_rate(q, gamma) and Lc > d1_rate(q, gamma)
                and Un <= ck_bound(q, gamma)
                and Lc <= Un
            )
            det = (
                f"q={q}, gamma={gamma}: Phi in {A.fmt_iv(Ln, Un, 10)} (boxes={bn}), "
                f"Phi^CVX in {A.fmt_iv(Lc, Uc, 10)} (boxes={bc}); both > 1D "
                f"{A.fmt_frac_dec(d1_rate(q, gamma), 6, 'nearest')}, NCVX <= CK "
                f"{A.fmt_frac_dec(ck_bound(q, gamma), 6, 'nearest')}, CVX <= NCVX; chi>0 premise certified on "
                f"{gn.chi_sweeps_ok + gc.chi_sweeps_ok} sweeps "
                f"({gn.chi_sweeps_failed + gc.chi_sweeps_failed} uncertified test points discarded), "
                f"{A.fmt_ms(monotonic_ns() - t0)}"
            )
        ledger.record(f"GAP_BENCH_Q_{tag}", ok, det)


# ------------------------------------------------------------------------------------------------
# (B) Convex class: min over gamma by two supporting lines
# ------------------------------------------------------------------------------------------------

def certify_cvx_min(q: Fraction, gamma_c: Fraction, delta: Fraction, closed_form=None):
    tol = Fraction(1, 10**10)
    res = bnb_sup(q, gamma_c, True, tol)
    if res is None:
        return False, "B&B at gamma_c did not converge", None
    L_c, U_c, boxes, L_star, _ = res
    lines = []
    for gam in (gamma_c - delta, gamma_c + delta):
        geom = A.CurveGeom(q, gam, convex=True)
        _, r, f0, slope, reg, _ = best_point(geom, L_star, 46, rounds=(64, 1024, 16384, 262144))
        lines.append((gam, r, slope / f0, reg))
    (ga, ra, sa, rega), (gb, rb, sb, regb) = lines
    if not (sa.hi < 0 < sb.lo):
        return False, f"slopes do not bracket the minimum: {sa.hi} / {sb.lo}", None
    # rho(gamma) >= ra.lo + sa.lo*(gamma - ga) for gamma >= ga ; >= rb.lo + sb.hi*(gamma - gb) for gamma <= gb
    gx = (rb.lo - ra.lo + sa.lo * ga - sb.hi * gb) / (sa.lo - sb.hi)
    V = ra.lo + sa.lo * (gx - ga)
    ok = (
        ga < gx < gb
        and V <= U_c
        and ra.lo > U_c and rb.lo > U_c      # every gamma outside (ga, gb) has rho > rho(gamma_c)
        and U_c - V <= Fraction(1, 10**7)
    )
    det = (
        f"q={q}: min_gamma rho_cvx in {A.fmt_iv(V, U_c, 10)} (width {A.fmt_frac_dec(U_c - V, 12, 'ceil')}), "
        f"argmin in ({A.fmt_frac_dec(ga, 8, 'floor')}, {A.fmt_frac_dec(gb, 8, 'ceil')}); supporting lines at gamma_c -/+ "
        f"{A.fmt_frac_dec(delta, 6, 'nearest')} ({rega}/{regb}) with slopes < {A.fmt_frac_dec(sa.hi, 8, 'ceil')} and "
        f"> {A.fmt_frac_dec(sb.lo, 8, 'floor')}, B&B at gamma_c boxes={boxes}"
    )
    if closed_form is not None:
        g_lo, g_hi, r_lo, r_hi = closed_form
        ok_cf = ga < g_lo and g_hi < gb and V <= r_lo and r_hi <= U_c
        ok = ok and ok_cf
        det += f"; closed-form gamma_CVX* and rho_CVX* = tan^2(alpha*) of Theorem L8 lie inside: {ok_cf}"
    return ok, det, (V, U_c)


def run_cvx_min(ledger: "A.CheckLedger") -> None:
    # Closed-form 20-digit enclosures (gamma_CVX*, rho_CVX*) taken from logs/verify_cross_check_ext.log
    cf_half = (
        Fraction("1.36050414862614175944"), Fraction("1.36050414862614175945"),
        Fraction("0.16210944665005234397"), Fraction("0.16210944665005234398"),
    )
    cf_quarter = (
        Fraction("1.62316115532428891852"), Fraction("1.62316115532428891853"),
        Fraction("0.41298741853714059598"), Fraction("0.41298741853714059599"),
    )
    specs = [
        ("1_2", Fraction(1, 2), Fraction("1.360504148626"), cf_half),
        ("1_4", Fraction(1, 4), Fraction("1.623161155324"), cf_quarter),
        ("1_10", Fraction(1, 10), Fraction("1.82587256"), None),
        ("9_10", Fraction(9, 10), Fraction("1.054874091"), None),
    ]
    for tag, q, gamma_c, cf in specs:
        t0 = monotonic_ns()
        ok, det, _ = certify_cvx_min(q, gamma_c, Fraction(1, 20000), cf)
        ledger.record(f"GAP_L8_CVX_MIN_OVER_GAMMA_Q_{tag}", ok, f"{det}, {A.fmt_ms(monotonic_ns() - t0)}")


# ------------------------------------------------------------------------------------------------
# (C) Nonconvex class: min over gamma by a parabola sweep
# ------------------------------------------------------------------------------------------------

def _reach(r_lo: Fraction, s: Fraction, f0_lo: Fraction, T: Fraction) -> Fraction:
    """Largest certified D >= 0 with r_lo + s*D - D^2/(2*f0_lo) >= T (concave in D; D = 0 holds)."""
    def holds(D: Fraction) -> bool:
        return r_lo + s * D - D * D / (2 * f0_lo) >= T
    disc = s * s + 2 * (r_lo - T) / f0_lo
    D = dy(f0_lo * (s + A.sqrt_lo(disc)) * Fraction(999999, 1000000), 60)
    while D > 0 and not holds(D):
        D = dy(D / 2, 60)
    return max(D, F0)


def certify_ncvx_min(q: Fraction, gamma_c: Fraction, eps: Fraction):
    tol = Fraction(1, 10**10)
    res = bnb_sup(q, gamma_c, False, tol)
    if res is None:
        return False, "B&B at gamma_c did not converge", None
    L_c, U_c, boxes, L_star, _ = res
    T = L_c - eps
    g_end = 2 - q
    if not ((F1 - q) ** 2 > U_c):
        return False, "(1-q)^2 does not exceed the optimum; Phase I / III ends not excluded", None
    pos = F1
    guess = Fraction(1, 100)
    L_prev = L_star
    n_pts = 0
    n_retry = 0
    while pos < g_end:
        gam = pos + guess
        if gam >= g_end:
            gam = (pos + g_end) / 2
        gam = dy(gam, 40)
        if not (pos < gam < g_end):
            return False, f"sweep stalled at gamma={pos}", None
        geom = A.CurveGeom(q, gam, convex=False)
        L_i, r, f0, slope, _, _ = best_point(geom, L_prev, 44)
        n_pts += 1
        if r.lo <= T:
            return False, f"R={r.lo} <= target at gamma={gam}", None
        s = slope / f0
        left = _reach(r.lo, -s.hi, f0.lo, T)     # gamma in [gam - left, gam]
        right = _reach(r.lo, s.lo, f0.lo, T)     # gamma in [gam, gam + right]
        if gam - left > pos:
            guess = (gam - pos) / 2
            n_retry += 1
            if n_retry > 4000 or guess < Fraction(1, 10**12):
                return False, f"sweep could not cover gamma={pos}", None
            continue
        pos = gam + right
        guess = max(right * Fraction(7, 10), Fraction(1, 10**9))
        L_prev = L_i
        if n_pts > 20000:
            return False, "too many sweep points", None
    c_lo = (F1 - U_c) / q
    c_hi = (F1 - T) / q
    det = (
        f"q={q}: min_gamma rho in {A.fmt_iv(T, U_c, 10)}, i.e. (1 - min rho)/q in {A.fmt_iv(c_lo, c_hi, 8)}; "
        f"upper end = B&B at gamma_c={A.fmt_frac_dec(gamma_c, 8, 'nearest')} (boxes={boxes}); lower end = parabola sweep of "
        f"[1, {g_end}] with {n_pts} points ({n_retry} retries), ends by (1-q)^2 > optimum"
    )
    return True, det, (T, U_c)


def run_ncvx_min(ledger: "A.CheckLedger") -> None:
    specs = [
        ("1_2", Fraction(1, 2), Fraction("1.32358828")),
        ("1_4", Fraction(1, 4), Fraction("1.55049841")),
        ("1_10", Fraction(1, 10), Fraction("1.71649672")),
        ("1_100", Fraction(1, 100), Fraction("1.83051962")),
    ]
    for tag, q, gamma_c in specs:
        t0 = monotonic_ns()
        ok, det, _ = certify_ncvx_min(q, gamma_c, Fraction(1, 10**8))
        ledger.record(f"GAP_L8_NCVX_MIN_OVER_GAMMA_Q_{tag}", ok, f"{det}, {A.fmt_ms(monotonic_ns() - t0)}")


def zero_float_audit(path: str) -> tuple[bool, str]:
    """No float/complex literals, no float()/round()/pow(), no int/int true division, no negative powers."""
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    bad: list[str] = []
    allowed = {"ast", "hashlib", "heapq", "os", "sys", "fractions", "time", "certify_exact"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and type(node.value).__name__ in ("float", "complex"):
            bad.append(f"float literal at line {node.lineno}")
        elif isinstance(node, ast.Name) and node.id in ("float", "round", "pow", "complex"):
            bad.append(f"{node.id} at line {node.lineno}")
        elif isinstance(node, ast.Import):
            bad += [f"import {n.name}" for n in node.names if n.name.split(".")[0] not in allowed]
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] not in allowed:
            bad.append(f"from {node.module} import")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            if all(isinstance(x, ast.Constant) and isinstance(x.value, int) for x in (node.left, node.right)):
                bad.append(f"int/int division at line {node.lineno}")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            r = node.right
            if not (isinstance(r, ast.Constant) and isinstance(r.value, int) and r.value >= 0):
                bad.append(f"non-literal or negative power at line {node.lineno}")
    return (not bad), ("0 float literals/calls, 0 int/int divisions, stdlib + certify_exact only" if not bad else "; ".join(bad))


def main() -> int:
    if not __debug__:
        print("[FAIL] refusing to run under python -O/-OO (assert statements would be stripped)", file=sys.stderr)
        return 2
    t0 = monotonic_ns()
    here = os.path.dirname(os.path.abspath(__file__))
    print("=" * 78)
    print("STACK A ADD-ON: EXTRA-q BRANCH AND BOUND, MIN OVER GAMMA (code/certify_gamma_opt.py)")
    print("=" * 78)
    for name in ("certify_gamma_opt.py", "certify_exact.py"):
        with open(os.path.join(here, name), "rb") as fh:
            print(f"SHA-256     : {hashlib.sha256(fh.read()).hexdigest()}  code/{name}")
    print(f"Python      : {sys.version.splitlines()[0]}")
    print("Backend     : Pure Python stdlib (fractions.Fraction, outward dyadic QInterval from certify_exact)")
    print("=" * 78, flush=True)
    ledger = A.CheckLedger()
    ok_ast, ast_det = zero_float_audit(os.path.join(here, "certify_gamma_opt.py"))
    ledger.record("GAP_ZERO_FLOAT_AST_AUDIT", ok_ast, ast_det)
    only = set(sys.argv[1:])
    if not only or "bench" in only:
        run_extra_benchmarks(ledger)
    if not only or "cvx" in only:
        run_cvx_min(ledger)
    if not only or "ncvx" in only:
        run_ncvx_min(ledger)
    passed, total = ledger.summary()
    print("=" * 78)
    print(f"FINAL SUMMARY: {passed}/{total} CHECKS PASSED in {A.fmt_ms(monotonic_ns() - t0)}")
    print("=" * 78, flush=True)
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
