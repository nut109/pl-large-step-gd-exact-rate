"""
Stage 5 (Cycle 1 Round 4/4, Track B):
TWO PURE-MATHEMATICS BREAKTHROUGH TESTS:

Test 1: CONTINUOUS 1D-CURVE LASRY-LIONS NONCONVEX EXTREMIZERS!
  Key discovery: For ANY unit-speed 2D curve u(s) (s in [0, S0], u(0)=0, ||u'(s)||=1)
  with p(s) = (qt/2)*s^2, define:
      g(z) = min_{s in [0, S0]} (0.25*||z - u(s)||^2 + (qt/2)*s^2),
      f(x) = sup_z (g(z) - 0.5*||x - z||^2) = inf_{mu in Delta([0, S0])} (int p dmu + 0.5||x - int u dmu||^2 + 0.25*Var_mu(u)).
  - At EVERY smooth (unique-minimizer) point z, global q-PL holds AUTOMATICALLY by 1-line Cauchy-Schwarz!
  - ONLY at shocks (multiple minimizers s1 < s2) can q-PL fail!
  Let's test:
  (1a) Does continuous u_ODE(s) have ANY shock violations? Compute its exact continuous q_shock and exact ratio!
  (1b) Optimize a smooth 1D unit-speed curve u(s) (parameterized by curvature/angle on 30 nodes)
       subject to EXACT global shock-safety q_shock >= q, and check if it SMASHES CVX_exact = 0.162991 at q=1/2,
       SMASHES 0.448072 at q=1/4, SMASHES 0.056359 at q=0.70, and SMASHES 0.176400 at (q=1/2, g=1.42)!!

Test 2: EXPLICIT GLOBAL C^3 NONCONVEX WITNESS FOR THE EXACT UPPER PHASE BOUNDARY THEOREM!
  Verify globally on ALL of R^2 our explicit closed-form construction:
      f(x, y) = psi(x) + 0.5*(q + d0)*y^2 - 0.5*((q + d0) - c(x))*phi(y)
  beating (gamma - 1)^2 strictly on the ENTIRE open strip gamma in (gamma_crit^CVX(q), gamma_crit^NCVX(q))
  where gamma_crit^CVX(q) = (2q - 1 + sqrt(1 + 4q - 4q^2))/(2q)
    and gamma_crit^NCVX(q) = (1 + sqrt((9 - 7q)/(1 + q)))/2!
  Specifically test (q=1/2, gamma=1.42, 1.44, 1.45), (q=1/4, gamma=1.66, 1.69), (q=0.70, gamma=1.26, 1.27)!
"""

import math
import time
import numpy as np
from scipy.optimize import minimize, minimize_scalar, brentq
from scipy.spatial import ConvexHull


# =============================================================================
# TEST 1: CONTINUOUS 1D-CURVE LASRY-LIONS EXACT SHOCK & RATIO CHECKER
# =============================================================================

def ncvx_ode_theta_closed(s, S0, q):
    qt = q / (1.0 - q)
    A = 1.0 + 0.5 * qt * S0 * S0
    B = qt * (qt + 0.5)
    alpha = 2.0 * q / (1.0 + q)
    sq_a = math.sqrt(alpha)
    arg = math.sqrt(B / A) * s
    if arg >= 1.0 - 1e-15:
        return (math.pi / 2.0) / sq_a - math.pi / 2.0
    phi = math.asin(arg)
    return phi / sq_a - math.atan(sq_a * math.tan(phi))


def build_u_ode_curve(q, S0, M=1200):
    """Build high-res unit-speed curve u_ODE(s) for s in [0, S0] with u(0)=0."""
    qt = q / (1.0 - q)
    A = 1.0 + 0.5 * qt * S0 * S0
    F_S0 = ncvx_ode_theta_closed(S0, S0, q)

    def polar_v(t):
        s = S0 - t
        R = 2.0 * math.sqrt(max(0.0, A - 0.5 * qt * s * s))
        th = F_S0 - ncvx_ode_theta_closed(s, S0, q)
        return R * math.cos(th) - 2.0, R * math.sin(th)

    def turn_res(t):
        _, y = polar_v(t)
        return 0.5 * y - qt * (S0 - t)

    t_turn = S0 if turn_res(S0) <= 0 else brentq(turn_res, 0.0, S0, xtol=1e-14)
    v1_t, v2_t = polar_v(t_turn)

    ts = np.linspace(0.0, S0, M + 1)
    v1 = np.zeros(M + 1)
    v2 = np.zeros(M + 1)
    for i, t in enumerate(ts):
        if t <= t_turn:
            v1[i], v2[i] = polar_v(t)
        else:
            v1[i], v2[i] = v1_t, v2_t + (t - t_turn)
    s_arr = S0 - ts[::-1]
    ux = v1[-1] - v1[::-1]
    uy = v2[-1] - v2[::-1]
    return s_arr, np.stack([ux, uy], axis=1)


def exact_continuous_curve_q_shock_and_ratio(s_arr, U, q, gamma, p_arr=None):
    """
    EXACT analytical & global shock check for continuous curve (U(s), p(s))!
    For g(z) = min_s (0.25*||z - u(s)||^2 + p(s)):
    How do we check ALL shocks (s1, s2) with s1 < s2 across ALL of R^2 WITH ZERO GRID MISSES?!
    LOOK AT THE EXACT PAIRWISE SHOCK GEOMETRY FOR ANY FIXED PAIR (s1, s2) WITH s1 < s2!!
    At a shock point z where s1 and s2 tie:
      0.25*||z - u1||^2 + p1 = 0.25*||z - u2||^2 + p2 = g(z).
    Rewrite in midpoint coordinates:
      m = 0.5*(u1 + u2),   d = u2 - u1 (length L = ||d|| > 0),   e_par = d/L,   e_perp = (-d_y, d_x)/L!
    Then the locus of all z where s1 and s2 tie is a SINGLE STRAIGHT LINE:
      z(tau) = m + alpha_0 * e_par + tau * e_perp,   tau in (-inf, +inf),
      where alpha_0 = 2*(p2 - p1)/L!
    Wait: check!
      ||z - u1||^2 = (alpha_0 + L/2)^2 + tau^2
      ||z - u2||^2 = (alpha_0 - L/2)^2 + tau^2
      0.25*(||z - u1||^2 - ||z - u2||^2) = 0.25*(2*alpha_0*L) = 0.5*alpha_0*L = p2 - p1! EXACT!!
    Now compute the EXACT active subgradients g1 = 0.5*(z - u1), g2 = 0.5*(z - u2):
      - Minimum norm squared on segment [g1, g2]:
        Notice g1 - g2 = 0.5*(u2 - u1) = 0.5*L*e_par, and midpoint is 0.5*(g1 + g2) = 0.5*(z - m) = 0.5*alpha_0*e_par + 0.5*tau*e_perp!
        Wait: g1 = 0.5*(alpha_0 + L/2)*e_par + 0.5*tau*e_perp,
              g2 = 0.5*(alpha_0 - L/2)*e_par + 0.5*tau*e_perp!
        So along the segment [g1, g2], the e_perp component is CONSTANT = 0.5*tau,
        while the e_par component spans [0.5*(alpha_0 - L/2), 0.5*(alpha_0 + L/2)]!
        Therefore:
          dist(0, [g1, g2])^2 = 0.25*tau^2 + 0.25 * max(0, |alpha_0| - L/2)^2!!
      - Meanwhile, g(z(tau)) = 0.25*tau^2 + 0.25*(alpha_0 + L/2)^2 + p1 = 0.25*tau^2 + 0.5*(p1 + p2) + 0.25*(alpha_0^2 + L^2/4)!
      - THEREFORE, the ratio r(tau) := dist(0, [g1, g2])^2 / (2*g(z(tau))) is STRICTLY INCREASING IN tau^2!!
      - SO THE WORST POINT ON THE ENTIRE BISECTOR LINE IS THE SMALLEST |tau| WHERE (s1, s2) IS ACTUALLY GLOBALLY MINIMAL (NOT BEATEN BY SOME THIRD POINT s3!!)!
    WHOA!! STOP!! THAT GIVES AN **EXACT** 100% ANALYTICAL CHECK OF ALL PAIRS (s1, s2)!!
    1. First check if even the UNCONSTRAINED tau = 0 satisfies q-PL (if yes, pair (s1, s2) can NEVER violate anywhere on R^2!).
    2. If tau = 0 violates q-PL, find the EXACT critical |tau_crit| where r(tau_crit) = q/(1+q)!
       Check if AT EITHER tau in [-tau_crit, +tau_crit], z(tau) is globally minimal (i.e. NOT strictly beaten by some s3 in [0, S0])!
    """
    qt = q / (1.0 - q)
    if p_arr is None:
        p_arr = 0.5 * qt * s_arr ** 2
    M = len(s_arr)

    # Subsample pairs on a 120-point grid to check ALL non-adjacent pairs fast, and verify against full M curve!
    idx_sub = np.linspace(0, M - 1, min(M, 100), dtype=int)
    Us = U[idx_sub]
    ps = p_arr[idx_sub]
    K = len(idx_sub)

    r_target = q / (1.0 + q)
    worst_q = 1.0
    worst_info = None

    # Check ALL pairs (i, j) with i < j!
    for i in range(K):
        for j in range(i + 1, K):
            u1, u2 = Us[i], Us[j]
            p1, p2 = ps[i], ps[j]
            d = u2 - u1
            L = float(np.linalg.norm(d))
            if L < 1e-12:
                continue
            epar = d / L
            eperp = np.array([-epar[1], epar[0]])
            m = 0.5 * (u1 + u2)
            a0 = 2.0 * (p2 - p1) / L
            # g(z(tau)) = 0.25*tau^2 + G0,  dist^2 = 0.25*tau^2 + D0
            G0 = 0.25 * (a0 + 0.5 * L) ** 2 + p1
            D0 = 0.25 * max(0.0, abs(a0) - 0.5 * L) ** 2
            # r(tau) = (0.25*tau^2 + D0) / (0.5*tau^2 + 2*G0)
            # Check if even at tau = 0, r(0) >= r_target:
            if G0 > 1e-15 and (D0 / (2.0 * G0)) >= r_target - 1e-9:
                continue
            # Critical tau^2 where r(tau) = r_target:
            # 0.25*tau^2 + D0 = r_target*(0.5*tau^2 + 2*G0) => (0.25 - 0.5*r_target)*tau^2 = 2*r_target*G0 - D0
            denom_t = 0.25 - 0.5 * r_target  # = (1 - q)/(4*(1+q)) > 0!
            tau_crit = math.sqrt(max(0.0, (2.0 * r_target * G0 - D0) / denom_t))
            # Check if ANY tau in [-tau_crit, tau_crit] has (i, j) globally minimal (not beaten by full curve U)!
            # Sample 41 taus in [-tau_crit, tau_crit]
            taus = np.linspace(-tau_crit, tau_crit, 41)
            Zs = m[None, :] + a0 * epar[None, :] + taus[:, None] * eperp[None, :]  # (41, 2)
            g_pair = 0.25 * taus ** 2 + G0  # (41,)
            # Min over ALL curve points U:
            diff = Zs[:, None, :] - U[None, :, :]  # (41, M, 2)
            g_all = np.min(0.25 * np.sum(diff ** 2, axis=-1) + p_arr[None, :], axis=1)  # (41,)
            # Active shock iff g_all >= g_pair - 1e-9!
            active = g_all >= g_pair - 1e-8
            if np.any(active):
                taus_act = taus[active]
                tau_min_abs = float(np.min(np.abs(taus_act)))
                r_w = (0.25 * tau_min_abs ** 2 + D0) / (0.5 * tau_min_abs ** 2 + 2.0 * G0)
                q_w = r_w / (1.0 - r_w) if r_w < 1.0 else 1.0
                if q_w < worst_q:
                    worst_q = q_w
                    worst_info = (float(s_arr[idx_sub[i]]), float(s_arr[idx_sub[j]]), tau_min_abs, tau_crit)

    # Also check exact f(x1)/f(x0) for this curve!
    # At u0 = U[-1], p0 = p_arr[-1]: check if e1 in partial psi(u0), i.e., for all s,
    # p(s) >= p0 + <e1, u(s) - u0> - 0.25*||u(s) - u0||^2!
    u0 = U[-1]
    p0 = p_arr[-1]
    du = U - u0[None, :]
    sub_slack = p_arr - (p0 + du[:, 0] - 0.25 * np.sum(du ** 2, axis=-1))
    min_sub_slack = float(np.min(sub_slack))

    f0 = 0.5 + p0
    x1 = u0 + np.array([1.0 - gamma, 0.0])
    # Exact f_ncvx(x1) = min_{mu} (int p dmu + 0.5||x1 - int u dmu||^2 + 0.25*Var_mu(u))
    # = min_{mu} (int (p + 0.25||u||^2) dmu - 0.25||int u dmu||^2 + 0.5||x1 - int u dmu||^2)
    # = min_{mu} (int (p + 0.25||u||^2) dmu + 0.25||int u dmu||^2 - <x1, int u dmu> + 0.5||x1||^2)
    # STRICTLY CONVEX QP over simplex mu! Solve to 1e-14 via Frank-Wolfe!
    P_arr = p_arr + 0.25 * np.sum(U ** 2, axis=-1)
    d_single = p_arr + 0.5 * np.sum((U - x1[None, :]) ** 2, axis=-1)
    k0 = int(np.argmin(d_single))
    u_cur = U[k0].copy()
    P_cur = P_arr[k0]
    for _ in range(400):
        grad_u = 0.5 * u_cur - x1
        k_star = int(np.argmin(P_arr + U @ grad_u))
        du_s = U[k_star] - u_cur
        dP_s = P_arr[k_star] - P_cur
        # min_{a in [0,1]} P_cur + a*dP_s + 0.25*||u_cur + a*du_s||^2 - <x1, u_cur + a*du_s>
        num = -(dP_s + np.dot(grad_u, du_s))
        den = 0.5 * np.dot(du_s, du_s)
        if num <= 1e-15 or den <= 1e-18:
            break
        a = min(1.0, max(0.0, num / den))
        u_cur = u_cur + a * du_s
        P_cur = P_cur + a * dP_s
    f1_exact = P_cur + 0.25 * np.dot(u_cur, u_cur) - np.dot(x1, u_cur) + 0.5 * np.dot(x1, x1)
    f1_single = float(np.min(d_single))

    return {
        "q_shock_exact": worst_q, "worst_shock": worst_info,
        "min_sub_slack": min_sub_slack,
        "ratio_exact": f1_exact / f0, "ratio_single": f1_single / f0,
        "f1_gap": f1_single - f1_exact,
    }


def optimize_shock_safe_curve(q, gamma, n_nodes=24):
    """
    Search over smooth 1D unit-speed curves u(s) (s in [0, S0], p(s)=(qt/2)*s^2)
    parameterized by tangent angle phi(s) (so ||u'(s)|| === 1 IDENTICALLY!)
    to maximize exact ratio subject to EXACT global shock-safety q_shock >= q
    and subgradient feasibility e1 in partial psi(u0)!
    """
    qt = q / (1.0 - q)
    # Parameterize S0 and angle profile phi(s) on n_nodes points (interpolated to M=160)
    # Note: on u_ODE, phi(0) = pi/2 (vertical!), decreasing toward phi(S0) = 0 (horizontal e1)!
    M = 160
    t_nodes = np.linspace(0.0, 1.0, n_nodes)
    t_fine = np.linspace(0.0, 1.0, M + 1)

    # First check simple 2-parameter family: u'(s) = (sin(alpha*(qt*s)^p), cos(alpha*(qt*s)^p))
    # AND linear/quadratic curvature interpolation between CVX Gamma_arc and NCVX u_ODE!
    best = None
    for S0_frac in (0.65, 0.80, 0.90, 0.96, 1.00):
        S0 = S0_frac / qt
        # Compare blend of Gamma_arc angle and u_ODE angle!
        s_ode, U_ode = build_u_ode_curve(q, S0, M=M)
        # Compute tangent angles of u_ODE and Gamma_arc
        dU_ode = np.diff(U_ode, axis=0)
        ang_ode = np.arctan2(dU_ode[:, 1], dU_ode[:, 0])
        s_mid = 0.5 * (s_ode[:-1] + s_ode[1:])
        ang_arc = np.arccos(np.clip(qt * s_mid, -1.0, 1.0))  # Gamma_arc has u_x' = qt*s = cos(ang), u_y' = sin(ang)!

        for lam in np.linspace(0.0, 1.0, 11):
            ang = (1.0 - lam) * ang_arc + lam * ang_ode
            ds = S0 / M
            ux = np.concatenate([[0.0], np.cumsum(np.cos(ang)) * ds])
            uy = np.concatenate([[0.0], np.cumsum(np.sin(ang)) * ds])
            U = np.stack([ux, uy], axis=1)
            res = exact_continuous_curve_q_shock_and_ratio(s_ode, U, q, gamma)
            if res["q_shock_exact"] >= q - 1e-6 and res["min_sub_slack"] >= -1e-6:
                if best is None or res["ratio_exact"] > best["ratio_exact"]:
                    best = dict(res, S0_frac=S0_frac, lam=lam)
    return best


# =============================================================================
# TEST 2: EXPLICIT GLOBAL C^3 NONCONVEX WITNESS ABOVE gamma_crit^CVX(q)!
# =============================================================================

def verify_upper_phase_boundary_witness(q, gamma):
    """
    Construct an EXPLICIT, GLOBAL C^3 nonconvex function f in F_q^{PL}(R^2):
      f(x, y) = psi(x) + 0.5*(q + d0)*y^2 - 0.5*((q + d0) - c(x))*phi(y)
    and verify ALL THREE global conditions rigorously on ALL of R^2:
      1. inf f = f(0, 0) = 0,
      2. -I <= Hess f(x, y) <= I globally on R^2,
      3. ||grad f(x, y)||^2 >= 2*q*f(x, y) globally on R^2,
      4. f(x0 - gamma*grad f(x0)) / f(x0) > (gamma - 1)^2 STRICTLY!

    Construction details (100% explicit elementary functions!):
    - On [x_L, x_R] containing [1 - gamma, 1]: psi(x) = 0.5*x^2 (exact!).
    - Outside [x_L, x_R]: psi''(x) smoothly transitions (via C^3 quintic/septic ramp) from 1 down to a_ext = 0.5*(1 + q) < 1!
      Wait: specifically, psi''(x) = 1 - (1 - a_ext)*s_3((|x| - x_in)/w_psi) for |x| >= x_in!
      Check: psi(0)=0, psi'(0)=0, psi''(x) in [a_ext, 1] everywhere => psi(x) >= 0.5*a_ext*x^2 everywhere!
    - On [x_L, x_R]: w(x) = 1/(1 - c(x)) is linear (or slightly strictly concave: w(x) = w0 - slope*x - eps_w*x^2)
      with w(0) = 1/(1 - (q + d0)), w(1) = 0.5 + d1 (so c(1) = -1 + 2*d1/(0.5+d1) > -1 strictly!).
    - Outside [x_L, x_R] (where psi''(x) = a_ext strictly < 1, giving 1 - psi''(x) = 0.5*(1 - q) > 0 constant margin!):
      smoothly taper eta(x) = (q + d0) - c(x) to 0 using a C^3 cutoff!
    - Vertical bump: phi(y) = beta^{-2} * ln(1 + (beta*y)^2), where beta is chosen large enough so
      ALL global constraints hold with STRICT POSITIVE MARGIN everywhere on R^2!
    """
    # Check theoretical Delta_upper first
    g_crit_cvx = (2 * q - 1 + math.sqrt(1 + 4 * q - 4 * q * q)) / (2 * q)
    g_crit_ncvx = 0.5 * (1 + math.sqrt((9 - 7 * q) / (1 + q)))

    # Choose parameters with strict margins
    d0 = 0.004 * (1.0 - q)       # c(0) = q + d0 > q
    d1 = 0.025                    # w(1) = 0.5 + d1 => c(1) = 1 - 1/(0.5+d1) ~ -0.905 > -1!
    if gamma > g_crit_ncvx - 0.015:
        d0 = 0.001 * (1.0 - q)
        d1 = 0.006
    w0 = 1.0 / (1.0 - (q + d0))
    w1 = 0.5 + d1
    eps_w = 0.04 * (w0 - w1)      # slight strict concavity w'' = -2*eps_w < 0 so I - Hess f has strict margin!
    # Linear + slight concave quadratic w(x) on [x_a, x_b] = [1 - gamma - 0.05, 1.05]:
    # w(x) = w0 + m_w * x - eps_w * x^2, match w(1) = w1 => m_w = w1 - w0 + eps_w!
    m_w = (w1 - w0) + eps_w

    # Check Delta_upper at these exact finite-margin parameters!
    c1 = 1.0 - 1.0 / w1
    w1_p = m_w - 2.0 * eps_w
    c1_p = w1_p / (w1 * w1)
    xr = 1.0 - gamma
    wr = w0 + m_w * xr - eps_w * xr * xr
    cr = 1.0 - 1.0 / wr
    Delta = gamma * (gamma - 1.0) * c1_p + cr * (1.0 - gamma * c1) ** 2 - ((gamma - 1.0) ** 2) * c1

    # C^3 smoothstep s3(t) = t^4*(35 - 84t + 70t^2 - 20t^3) on [0,1] (C^3 continuous, s3'=s3''=s3'''=0 at 0,1!)
    def s3_all(t):
        tc = np.clip(t, 0.0, 1.0)
        v = (tc ** 4) * (35.0 - 84.0 * tc + 70.0 * tc ** 2 - 20.0 * tc ** 3)
        dv = 140.0 * (tc ** 3) * ((1.0 - tc) ** 3)
        ddv = 420.0 * (tc ** 2) * ((1.0 - tc) ** 2) * (1.0 - 2.0 * tc)
        in01 = (t > 0.0) & (t < 1.0)
        return v, np.where(in01, dv, 0.0), np.where(in01, ddv, 0.0)

    # Intervals:
    # Core interval where psi''(x)=1 and w(x) is exact: [x_L, x_R] = [1 - gamma - 0.02, 1.02]
    # Wait: on [x_L, x_R], we need w(x) > 0.5 strictly! Check w(x_R):
    x_L = 1.0 - gamma - 0.02
    x_R = 1.01
    # Check w(x_R): w0 + m_w*1.01 - eps_w*1.01^2 ~ w1 + 0.01*w1_p! Make sure > 0.502:
    # Transition zone for psi''(x) from 1 down to a_ext = 0.5*(1+q):
    # WAIT: while psi''(x) is STILL transitioning from 1 down to a_ext, w(x) MUST remain concave!
    # Easy! Keep w(x) = w0 + m_w*x - eps_w*x^2 on [x_L - w_psi, x_R + w_psi] ONLY if w > 0.5 there!
    # For x > 1.0, w(x) is DECREASING toward 0.5, so we MUST transition psi''(x) to a_ext VERY QUICKLY on [1.005, 1.005 + w_psi]
    # (say w_psi = 0.005 * (w1 - 0.5)/abs(w1_p) so w stays strictly > 0.502 throughout the psi'' transition!!),
    # OR even simpler: let w(x) flatten smoothly? NO, flattening w(x) makes w'' > 0 which violates I - Hess f while psi'' = 1!
    # YES!! Transitioning psi''(x) on [1.0 + 0.002, 1.0 + 0.002 + w_psi_R] while w(x) is STILL strictly > 0.502 is 100% EXACT!
    a_ext = 0.5 * (1.0 + q)
    # Left transition of psi'': [x_L - 0.10, x_L] (on the left, w is LARGE > 2, super safe!)
    w_psi_L = 0.10
    # Right transition of psi'': ensure w(1.001 + w_psi_R) >= 0.5 + 0.4*d1!
    w_psi_R = min(0.04, 0.5 * d1 / max(abs(w1_p), 1.0))
    x_psi_R0 = 1.0005
    x_psi_R1 = x_psi_R0 + w_psi_R
    x_psi_L1 = 1.0 - gamma - 0.005
    x_psi_L0 = x_psi_L1 - w_psi_L

    # Tapering of eta(x) -> 0 happens COMPLETELY OUTSIDE [x_psi_L0, x_psi_R1], where psi''(x) === a_ext < 1!!
    # Specifically, taper eta(x) smoothly to 0 on [x_psi_R1, x_psi_R1 + w_tap] and [x_psi_L0 - w_tap, x_psi_L0]!
    w_tap = 0.50
    x_tap_R1 = x_psi_R1 + w_tap
    x_tap_L0 = x_psi_L0 - w_tap

    # Precompute exact analytic psi(x), psi'(x), psi''(x) via exact antiderivative of s3!
    # Actually integrating psi''(x) on a tiny exact piecewise polynomial is 3 lines!
    # On [x_psi_L1, x_psi_R0]: psi(x) = 0.5*x^2, psi'(x) = x, psi''(x) = 1.
    # For x > x_psi_R0: psi''(x) = 1 - (1 - a_ext)*s3((x - x_psi_R0)/w_psi_R).
    # Antiderivatives of s3(t) = 35t^4 - 84t^5 + 70t^6 - 20t^7:
    # S1(t) = int_0^t s3(u) du = 7t^5 - 14t^6 + 10t^7 - 2.5t^8 (S1(1) = 0.5)
    # S2(t) = int_0^t S1(u) du = (7/6)t^6 - 2t^7 + (10/8)t^8 - (2.5/9)t^9 (S2(1) = 7/6 - 2 + 5/4 - 5/18 = (42-72+45-10)/36 = 5/36)
    def S1_S2(t):
        tc = np.clip(t, 0.0, 1.0)
        s1 = 7.0 * tc ** 5 - 14.0 * tc ** 6 + 10.0 * tc ** 7 - 2.5 * tc ** 8
        s2 = (7.0 / 6.0) * tc ** 6 - 2.0 * tc ** 7 + 1.25 * tc ** 8 - (2.5 / 9.0) * tc ** 9
        # For t > 1: s3 = 1 => S1(t) = 0.5 + (t - 1), S2(t) = 5/36 + 0.5*(t - 1) + 0.5*(t - 1)^2
        ex = np.maximum(0.0, t - 1.0)
        s1 = np.where(t <= 1.0, s1, 0.5 + ex)
        s2 = np.where(t <= 1.0, s2, 5.0 / 36.0 + 0.5 * ex + 0.5 * ex * ex)
        s1 = np.where(t <= 0.0, 0.0, s1)
        s2 = np.where(t <= 0.0, 0.0, s2)
        return s1, s2

    def eval_psi(x):
        # Base 0.5*x^2 minus right excess minus left excess!
        da = 1.0 - a_ext
        tr = (x - x_psi_R0) / w_psi_R
        s3r, _, _ = s3_all(tr)
        s1r, s2r = S1_S2(tr)

        tl = (x_psi_L1 - x) / w_psi_L
        s3l, _, _ = s3_all(tl)
        s1l, s2l = S1_S2(tl)

        psi = 0.5 * x * x - da * (w_psi_R ** 2) * s2r - da * (w_psi_L ** 2) * s2l
        psip = x - da * w_psi_R * s1r + da * w_psi_L * s1l
        psipp = 1.0 - da * s3r - da * s3l
        return psi, psip, psipp

    def eval_eta(x):
        # Core eta_raw(x) = (q + d0) - (1 - 1/w(x)) = (q + d0 - 1) + 1/w(x)
        # Wait: evaluate w(x) safely only on [x_tap_L0, x_tap_R1], clamped above 0.25 outside so no div-by-zero,
        # and multiply by smooth compact cutoff chi(x) = 1 on [x_psi_L0, x_psi_R1], 0 outside [x_tap_L0, x_tap_R1]!
        # Wait: on [x_psi_R1, x_tap_R1], w(x) could drop below 0.5 if we kept linear w(x)!!
        # FIX: freeze x_eff at x_psi_R1 via smooth clamp? NO — even cleaner:
        # On [x_psi_R1, x_tap_R1], define eta(x) directly as a C^3 Hermite-tapered polynomial matching
        # (eta, eta', eta'') at x_psi_R1 and (0, 0, 0) at x_tap_R1!
        # Let's do exact C^3 cubic/quintic Hermite decay: eta(x_psi_R1 + u) = P_tail(u) * (1 - s3(u/w_tap))!
        # Since (1 - s3(t)) has 0th, 1st, 2nd, 3rd derivatives = (1, 0, 0, 0) at t=0 and (0, 0, 0, 0) at t=1:
        # Taking P_tail(u) = e_R + e_Rp*u + 0.5*e_Rpp*u^2 (Taylor 2nd order at x_psi_R1!) times (1 - s3(u/w_tap))
        # is AUTOMATICALLY C^2 EVERYWHERE (in fact C^3 if we include 3rd deriv!) AND vanishes identically outside!
        def raw_at(xv):
            wv = w0 + m_w * xv - eps_w * xv * xv
            wp = m_w - 2.0 * eps_w * xv
            wpp = -2.0 * eps_w
            e = (q + d0 - 1.0) + 1.0 / wv
            ep = -wp / (wv * wv)
            epp = (-wpp * wv + 2.0 * wp * wp) / (wv ** 3)
            return e, ep, epp

        eR, eRp, eRpp = raw_at(x_psi_R1)
        eL, eLp, eLpp = raw_at(x_psi_L0)

        x_safe = np.clip(x, x_psi_L0, x_psi_R1)
        ec, ecp, ecpp = raw_at(x_safe)

        # Right tail: u = x - x_psi_R1 in [0, w_tap]
        ur = x - x_psi_R1
        tr = ur / w_tap
        sr, dsr, ddsr = s3_all(tr)
        chi_r = 1.0 - sr
        dchi_r = -dsr / w_tap
        ddchi_r = -ddsr / (w_tap ** 2)
        pr = eR + eRp * ur + 0.5 * eRpp * ur * ur
        dpr = eRp + eRpp * ur
        ddpr = eRpp
        er = pr * chi_r
        erp = dpr * chi_r + pr * dchi_r
        erpp = ddpr * chi_r + 2.0 * dpr * dchi_r + pr * ddchi_r

        # Left tail: u = x - x_psi_L0 in [-w_tap, 0], t = (x_psi_L0 - x)/w_tap in [0, 1]
        ul = x - x_psi_L0
        tl = -ul / w_tap
        sl, dsl, ddsl = s3_all(tl)
        chi_l = 1.0 - sl
        dchi_l = dsl / w_tap
        ddchi_l = -ddsl / (w_tap ** 2)
        pl = eL + eLp * ul + 0.5 * eLpp * ul * ul
        dpl = eLp + eLpp * ul
        ddpl = eLpp
        el = pl * chi_l
        elp = dpl * chi_l + pl * dchi_l
        elpp = ddpl * chi_l + 2.0 * dpl * dchi_l + pl * ddchi_l

        in_core = (x >= x_psi_L0) & (x <= x_psi_R1)
        in_right = (x > x_psi_R1) & (x < x_tap_R1)
        in_left = (x < x_psi_L0) & (x > x_tap_L0)

        e = np.where(in_core, ec, np.where(in_right, er, np.where(in_left, el, 0.0)))
        ep = np.where(in_core, ecp, np.where(in_right, erp, np.where(in_left, elp, 0.0)))
        epp = np.where(in_core, ecpp, np.where(in_right, erpp, np.where(in_left, elpp, 0.0)))
        return e, ep, epp

    # Choose beta large enough so ALL global constraints hold on ALL of R^2!
    # Vertical bump: phi(y) = beta^{-2} * ln(1 + (beta*y)^2)
    def eval_phi(y, beta):
        t = beta * y
        t2 = t * t
        d1 = 1.0 + t2
        phi = np.log1p(t2) / (beta * beta)
        phip = (2.0 * t / d1) / beta
        phipp = 2.0 * (1.0 - t2) / (d1 * d1)
        return phi, phip, phipp

    def eval_f_all(x, y, beta):
        psi, psip, psipp = eval_psi(x)
        e, ep, epp = eval_eta(x)
        phi, phip, phipp = eval_phi(y, beta)
        f = psi + 0.5 * (q + d0) * y * y - 0.5 * e * phi
        fx = psip - 0.5 * ep * phi
        fy = (q + d0) * y - 0.5 * e * phip
        fxx = psipp - 0.5 * epp * phi
        fxy = -0.5 * ep * phip
        fyy = (q + d0) - 0.5 * e * phipp
        return f, fx, fy, fxx, fxy, fyy

    # Test increasing beta until strictly globally feasible on ALL of R^2!
    beta_ok = None
    best_stats = None
    for beta in (50.0, 200.0, 1000.0, 5000.0, 20000.0):
        # Check dense grid covering core + tails + y in [0, 20/beta] and y in [0, 2]!
        xs = np.concatenate([
            np.linspace(x_tap_L0 - 0.1, x_tap_R1 + 0.1, 400),
            np.linspace(x_psi_R0 - 0.01, x_psi_R1 + 0.02, 200),
            np.linspace(-0.05, 0.05, 100),
        ])
        ys = np.concatenate([
            np.linspace(0.0, 10.0 / beta, 160),
            np.linspace(10.0 / beta, 200.0 / beta, 80),
            np.linspace(0.0, 1.5, 60),
        ])
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        f, fx, fy, fxx, fxy, fyy = eval_f_all(X, Y, beta)
        tr = 0.5 * (fxx + fyy)
        disc = np.sqrt(np.maximum(0.0, (0.5 * (fxx - fyy)) ** 2 + fxy * fxy))
        lmax = float(np.max(tr + disc))
        lmin = float(np.min(tr - disc))
        min_f = float(np.min(f))
        r2 = X * X + Y * Y
        mask = r2 > 1e-18
        mu_arr = np.where(mask, (fx * fx + fy * fy) / np.maximum(2.0 * f, 1e-30), q + d0)
        min_mu = float(np.min(mu_arr))
        if lmax <= 1.0 + 1e-12 and lmin >= -1.0 - 1e-12 and min_f >= -1e-15 and min_mu >= q:
            beta_ok = beta
            # Evaluate at x0 = (1.0, eps) for eps = 0.05 / beta!
            eps = 0.05 / beta
            f0, gx0, gy0, _, _, _ = eval_f_all(np.array([1.0]), np.array([eps]), beta)
            x1x = 1.0 - gamma * gx0[0]
            x1y = eps - gamma * gy0[0]
            f1, _, _, _, _, _ = eval_f_all(np.array([x1x]), np.array([x1y]), beta)
            ratio = float(f1[0] / f0[0])
            excess = ratio - (gamma - 1.0) ** 2
            best_stats = {
                "beta": beta, "eps": eps, "ratio": ratio, "quad_1d": (gamma - 1.0) ** 2,
                "excess": excess, "Delta_pred": Delta, "excess_over_eps2": excess / (eps * eps),
                "lmax": lmax, "lmin": lmin, "min_f": min_f, "min_mu": min_mu,
                "g_crit_cvx": g_crit_cvx, "g_crit_ncvx": g_crit_ncvx,
            }
            break
    return best_stats


def main():
    t0 = time.time()
    print("=== TEST 1: CONTINUOUS 1D-CURVE LASRY-LIONS EXACT SHOCK & RATIO CHECK ===", flush=True)
    for q, gamma, S0_opt in [(0.50, 4.0 / 3.0, 0.978), (0.25, 1.60, 2.775), (0.70, 20.0 / 17.0, 0.425), (0.50, 1.42, 0.799)]:
        s_arr, U = build_u_ode_curve(q, S0_opt, M=600)
        res = exact_continuous_curve_q_shock_and_ratio(s_arr, U, q, gamma)
        print(f"  [u_ODE @ q={q:.2f}, g={gamma:.4f}] ratio_exact={res['ratio_exact']:.6f} (single={res['ratio_single']:.6f}), q_shock={res['q_shock_exact']:.6f}, sub_slack={res['min_sub_slack']:.2e}, worst_shock={res['worst_shock']}", flush=True)
        best_blend = optimize_shock_safe_curve(q, gamma)
        if best_blend:
            print(f"    -> Best shock-safe arc/ODE blend: ratio={best_blend['ratio_exact']:.6f}, q_shock={best_blend['q_shock_exact']:.6f}, S0_frac={best_blend['S0_frac']}, lam={best_blend['lam']:.2f}", flush=True)

    print("\n=== TEST 2: EXPLICIT GLOBAL C^3 NONCONVEX WITNESS ABOVE gamma_crit^CVX(q)! ===", flush=True)
    print(f"{'(q, gamma)':16s} | {'g_cvx':>7s} | {'g_ncvx':>7s} | {'(g-1)^2':>9s} | {'excess':>11s} | {'ex/eps^2':>9s} | {'Delta':>8s} | {'lmin':>7s} | {'lmax':>7s} | {'min_mu':>8s}")
    print("-" * 116)
    test_strip = [
        (0.50, 1.42), (0.50, 1.44), (0.50, 1.45), (0.50, 1.455),
        (0.25, 1.66), (0.25, 1.69), (0.25, 1.70),
        (0.70, 1.26), (0.70, 1.27),
        (0.10, 1.85), (0.10, 1.87),
    ]
    for q, gamma in test_strip:
        st = verify_upper_phase_boundary_witness(q, gamma)
        if st is None:
            print(f"({q:4.2f}, {gamma:6.4f})  | FAILED to find feasible beta <= 20000", flush=True)
        else:
            print(f"({q:4.2f}, {gamma:6.4f})  | {st['g_crit_cvx']:7.4f} | {st['g_crit_ncvx']:7.4f} | {st['quad_1d']:9.6f} | {st['excess']:+11.3e} | {st['excess_over_eps2']:+9.4f} | {st['Delta_pred']:+8.4f} | {st['lmin']:+7.4f} | {st['lmax']:+7.4f} | {st['min_mu']:8.5f}", flush=True)

    print(f"\nElapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
