import math
import random
import sympy as sp
import mpmath as mp
from scipy.optimize import brentq

print("============================================================", flush=True)
print("PART A: SYMPY EXACT SYMBOLIC VERIFICATION OF LEMMA L2", flush=True)
print("============================================================", flush=True)

q, L, s, tau, u, th = sp.symbols('q L s tau u th', positive=True)
qt = q / (1 - q)
A = 1 + sp.Rational(1, 2) * qt * L**2
alpha_q = 2 * q / (1 + q)
c_sq = qt * (qt + sp.Rational(1, 2)) / A
c = sp.sqrt(c_sq)

R_bar = 2 * sp.sqrt(A - sp.Rational(1, 2) * qt * (L - s)**2)
R_bar_tau = 2 * sp.sqrt(A - sp.Rational(1, 2) * qt * tau**2)

# 1. R_bar'(s) = 2*qt*(L - s) / R_bar(s)
Rp = sp.cancel(sp.diff(R_bar, s))
Rp_target = 2 * qt * (L - s) / R_bar
assert sp.simplify(Rp - Rp_target) == 0, "R_bar' mismatch!"
print("[PASS] 1a. R_bar'(s) === 2*qt*(L - s) / R_bar(s)", flush=True)

# 2. R_bar(s)*R_bar''(s) - (1 - R_bar'(s)^2) === -(2*qt + 1)
Rpp = sp.diff(Rp, s)
id_curv = sp.simplify(sp.together(R_bar * Rpp - (1 - Rp**2) + (2 * qt + 1)))
assert id_curv == 0, f"Curvature identity failed: {id_curv}"
print("[PASS] 1b. R_bar(s)*R_bar''(s) - (1 - R_bar'(s)^2) === -(2*qt + 1)", flush=True)

# 3. (dF/dtau)^2 === (1 - R_bar'(L - tau)^2) / R_bar(L - tau)^2
dF_dth = sp.trigsimp(sp.diff(th / sp.sqrt(alpha_q) - sp.atan(sp.sqrt(alpha_q) * sp.tan(th)), th))
dF_dth_expected = (1 - alpha_q) * sp.cos(th)**2 / (sp.sqrt(alpha_q) * (1 - (1 - alpha_q) * sp.sin(th)**2))
assert sp.trigsimp(dF_dth - dF_dth_expected) == 0, "dF/dtheta mismatch!"

dF_dtau_sq = sp.cancel((c_sq * (1 - alpha_q)**2 * (1 - u**2)) / (alpha_q * (1 - (1 - alpha_q) * u**2)**2)).subs(u**2, c_sq * tau**2)
Rp_tau = 2 * qt * tau / R_bar_tau
rhs_sq = sp.cancel((1 - Rp_tau**2) / R_bar_tau**2)
assert sp.cancel(dF_dtau_sq - rhs_sq) == 0, "dF/dtau^2 mismatch!"

F_u = sp.asin(u) / sp.sqrt(alpha_q) - sp.atan(sp.sqrt(alpha_q) * u / sp.sqrt(1 - u**2))
dF_du = sp.cancel(sp.diff(F_u, u))
dF_dtau_sq_direct = sp.cancel((c_sq * sp.together(dF_du)**2).subs(u, c * tau))
assert sp.cancel(dF_dtau_sq_direct - rhs_sq) == 0, "Direct dF/dtau^2 mismatch!"
print("[PASS] 1c. (dF/dtau)^2 === (1 - R_bar'(L - tau)^2) / R_bar(L - tau)^2", flush=True)

# 4. Unit speed, T'(s) = kappa(s) * N(s), N'(s) = -kappa(s) * T(s)
R_f = sp.Function('R')(s)
al_f = sp.Function('al')(s)
p_f = sp.diff(R_f, s)
w_f = sp.sqrt(1 - p_f**2)
zx = 2 - R_f * sp.cos(al_f)
zy = R_f * sp.sin(al_f)
Tx = sp.diff(zx, s).subs(sp.diff(al_f, s), w_f / R_f)
Ty = sp.diff(zy, s).subs(sp.diff(al_f, s), w_f / R_f)
assert sp.trigsimp(sp.expand(Tx**2 + Ty**2 - 1)) == 0, "Unit speed failed!"

dTx = sp.diff(Tx, s).subs(sp.diff(al_f, s), w_f / R_f).subs(sp.diff(R_f, s, 2), (1 - p_f**2 - (2 * qt + 1)) / R_f)
dTy = sp.diff(Ty, s).subs(sp.diff(al_f, s), w_f / R_f).subs(sp.diff(R_f, s, 2), (1 - p_f**2 - (2 * qt + 1)) / R_f)
kappa_f = (2 * qt + 1) / (R_f * w_f)
Nx, Ny = Ty, -Tx
assert sp.simplify(dTx - kappa_f * Nx) == 0, "T'_x != kappa * N_x"
assert sp.simplify(dTy - kappa_f * Ny) == 0, "T'_y != kappa * N_y"
dNx = sp.diff(Nx, s).subs(sp.diff(al_f, s), w_f / R_f).subs(sp.diff(R_f, s, 2), (1 - p_f**2 - (2 * qt + 1)) / R_f)
dNy = sp.diff(Ny, s).subs(sp.diff(al_f, s), w_f / R_f).subs(sp.diff(R_f, s, 2), (1 - p_f**2 - (2 * qt + 1)) / R_f)
assert sp.simplify(dNx + kappa_f * Tx) == 0, "N'_x != -kappa * T_x"
assert sp.simplify(dNy + kappa_f * Ty) == 0, "N'_y != -kappa * T_y"
print("[PASS] 1d. ||T||^2 = 1, T' = kappa*N, N' = -kappa*T with kappa = (2*qt+1)/(R*sqrt(1-R'^2))", flush=True)

# 5. nu'(s) = -(2*qt + R'^2*(2 - R'^2)) / (R^2 * (1 - R'^2)^(3/2)) < 0
nu_f = p_f / (R_f * w_f)
dnu_f = sp.diff(nu_f, s).subs(sp.diff(R_f, s, 2), (-2 * qt - p_f**2) / R_f)
dnu_target = -(2 * qt + p_f**2 * (2 - p_f**2)) / (R_f**2 * w_f**3)
assert sp.simplify(dnu_f - dnu_target) == 0, f"nu' mismatch: {sp.simplify(dnu_f - dnu_target)}"
print("[PASS] 1e. nu'(s) === -(2*qt + R'^2*(2 - R'^2)) / (R^2 * (1 - R'^2)^(3/2)) < 0 on (0, L]", flush=True)

# 6. Regime 2 exact objective algebraic identity
Rd_sym, ud_sym = sp.symbols('Rd ud', positive=True)
s_star_r2 = (qt * L + ud_sym - Rd_sym) / (1 + qt)
E_r2_a = sp.Rational(1, 2) * q * (Rd_sym + L - ud_sym)**2
E_r2_b = sp.Rational(1, 2) * qt * (L - s_star_r2)**2 + sp.Rational(1, 2) * (Rd_sym + s_star_r2 - ud_sym)**2
assert sp.simplify(E_r2_a - E_r2_b) == 0, "Regime 2 energy identity failed!"
print("[PASS] 3a. Regime 2 identity: (q/2)(R_d + L - u_d)^2 === (qt/2)(L - s*)^2 + (1/2)(R_d + s* - u_d)^2", flush=True)

# 7. Check cancellation-free algebraic identities used for stable evaluation:
# A - (qt/2)*(L-s)^2 === 1 + (qt/2)*s*(2*L - s)
assert sp.simplify((A - sp.Rational(1, 2) * qt * (L - s)**2) - (1 + sp.Rational(1, 2) * qt * s * (2 * L - s))) == 0
# 1 - c^2*(L-s)^2 === ((1 - qt^2*L^2) + qt*(qt + 1/2)*s*(2*L - s)) / A
assert sp.simplify((1 - c_sq * (L - s)**2) - ((1 - qt**2 * L**2) + qt * (qt + sp.Rational(1, 2)) * s * (2 * L - s)) / A) == 0
print("[PASS] 1f. Cancellation-free algebraic forms verified symbolically", flush=True)

print("\n============================================================", flush=True)
print("PART B: NUMERICAL FUZZING ACROSS ENTIRE PARAMETER DOMAIN", flush=True)
print("============================================================", flush=True)

class ObstacleCurve:
    def __init__(self, q_val, gamma_val, L_frac):
        # Parameterize L = L_frac / qt with L_frac in (0, 1] for zero cancellation at L = 1/qt
        self.q = q_val
        self.qt = q_val / (1.0 - q_val)
        self.gamma = gamma_val
        self.L_frac = L_frac
        self.L = L_frac / self.qt
        self.A = 1.0 + 0.5 * self.qt * self.L * self.L
        self.aq = 2.0 * q_val / (1.0 + q_val)
        self.sqrt_aq = math.sqrt(self.aq)
        self.c = math.sqrt(self.qt * (self.qt + 0.5) / self.A)
        self.one_minus_qtL_sq = max(0.0, (1.0 - L_frac) * (1.0 + L_frac))
        self.sqrt_1_m_cL2 = math.sqrt(self.one_minus_qtL_sq / self.A)
        self.cL = min(1.0, self.c * self.L)
        self.x1 = (1.0 - gamma_val, 0.0)

    def eval(self, s_val):
        tau_v = self.L - s_val
        s_term = s_val * (2.0 * self.L - s_val)
        R_sq_4 = 1.0 + 0.5 * self.qt * s_term
        R_v = 2.0 * math.sqrt(R_sq_4)
        Rp_v = 2.0 * self.qt * tau_v / R_v
        # Cancellation-free 1 - c^2 * tau^2 and w = sqrt(1 - Rp^2)
        num_1_m_ctau2 = self.one_minus_qtL_sq + self.qt * (self.qt + 0.5) * s_term
        sqrt_1_m_ctau2 = math.sqrt(max(0.0, num_1_m_ctau2 / self.A))
        w_v = math.sqrt(max(0.0, num_1_m_ctau2 / R_sq_4))
        c_tau = min(1.0, self.c * tau_v)

        # Cancellation-free alpha_bar(s) = F(L) - F(L - s)
        # Note: asin(cL) - asin(ctau) = atan2(sqrt(1-ctau^2), ctau) - atan2(sqrt(1-cL^2), cL)
        d_th = math.atan2(sqrt_1_m_ctau2, c_tau) - math.atan2(self.sqrt_1_m_cL2, self.cL)
        d_at = math.atan2(sqrt_1_m_ctau2, self.sqrt_aq * c_tau) - math.atan2(self.sqrt_1_m_cL2, self.sqrt_aq * self.cL)
        al_v = d_th / self.sqrt_aq - d_at

        psi_v = math.atan2(w_v, Rp_v)
        Phi_v = psi_v + al_v
        zx_v = 2.0 - R_v * math.cos(al_v)
        zy_v = R_v * math.sin(al_v)
        Tx_v = -math.cos(Phi_v)
        Ty_v = math.sin(Phi_v)
        Tx_pol = -Rp_v * math.cos(al_v) + w_v * math.sin(al_v)
        Ty_pol = Rp_v * math.sin(al_v) + w_v * math.cos(al_v)
        assert abs(Tx_v - Tx_pol) < 1e-12 and abs(Ty_v - Ty_pol) < 1e-12
        Nx_v = Ty_v
        Ny_v = -Tx_v
        dx = zx_v - self.x1[0]
        dy = zy_v - self.x1[1]
        eta_v = dx * Tx_v + dy * Ty_v
        chi_v = dx * Nx_v + dy * Ny_v
        dist = math.hypot(dx, dy)
        h_v = 0.5 * self.qt * tau_v * tau_v + 0.5 * (dx * dx + dy * dy)
        hp_v = -self.qt * tau_v + eta_v
        return {
            'R': R_v, 'Rp': Rp_v, 'w': w_v, 'al': al_v, 'psi': psi_v, 'Phi': Phi_v,
            'zx': zx_v, 'zy': zy_v, 'Tx': Tx_v, 'Ty': Ty_v, 'Nx': Nx_v, 'Ny': Ny_v,
            'eta': eta_v, 'chi': chi_v, 'dist': dist, 'h': h_v, 'hp': hp_v
        }

rng = random.Random(20261220)
samples = []

# 1. Targeted corner & boundary grid
q_grid = [1e-4, 0.005, 0.01, 0.05, 1/17 - 1e-4, 1/17, 1/17 + 1e-4, 0.1, 0.25, 0.5, 0.75, 0.95, 0.999]
for qv in q_grid:
    for L_frac in [1e-4, 0.01, 0.2, 0.5, 0.9, 0.999, 1.0]:
        for g_frac in [1e-4, 0.01, 0.2, 0.5, 0.8, 0.99, 1.0 - 1e-4]:
            gv = 1.0 + g_frac * (1.0 - qv)
            samples.append((qv, gv, L_frac))

# 2. Random stratified samples across log-scales
for _ in range(1500):
    r = rng.random()
    if r < 0.3:
        qv = 10 ** rng.uniform(-4.0, -1.0)
    elif r < 0.6:
        qv = 1.0 - 10 ** rng.uniform(-4.0, -1.0)
    else:
        qv = rng.uniform(0.01, 0.99)
    rL = rng.random()
    if rL < 0.15:
        L_frac = 1.0
    elif rL < 0.35:
        L_frac = 10 ** rng.uniform(-4.0, -0.5)
    else:
        L_frac = rng.uniform(0.01, 1.0)
    rg = rng.random()
    if rg < 0.2:
        g_frac = 10 ** rng.uniform(-5.0, -1.0)
    elif rg < 0.4:
        g_frac = 1.0 - 10 ** rng.uniform(-5.0, -1.0)
    else:
        g_frac = rng.uniform(0.001, 0.999)
    gv = 1.0 + g_frac * (1.0 - qv)
    samples.append((qv, gv, L_frac))

stats = {
    'total': 0,
    'regime1_no_ud': 0,
    'regime1_with_ud': 0,
    'regime2': 0,
    'multi_Tx_roots_on_0_L': 0,
    'q_ge_1_over_17_multi_Tx_roots': 0,
    'L_eq_Lmax_count': 0,
    'L_eq_Lmax_chi0_zero': 0,
    'min_u0': float('inf'),
    'min_sstar_minus_u0': float('inf'),
    'min_scut_minus_sstar': float('inf'),
    'min_L_minus_scut': float('inf'),
    'min_alpha_scut': float('inf'),
    'max_alpha_scut': 0.0,
    'min_Tx_neg_on_0_sstar': float('inf'),
    'min_Ty_on_0_sstar': float('inf'),
    'min_Nx_on_0_sstar': float('inf'),
    'max_y_scut_err': 0.0,
    'max_Rd_eta_err': 0.0,
    'max_E_r2_err': 0.0,
    'min_nu_drop': float('inf'),
    'min_h_pp_excess': float('inf'),
}

for (qv, gv, L_frac) in samples:
    stats['total'] += 1
    is_Lmax = (L_frac == 1.0)
    oc = ObstacleCurve(qv, gv, L_frac)
    Lv = oc.L

    # Check Part (1) monotonicity of R' and nu on grid in (0, L]
    grid_pts = [Lv * (i / 40.0) for i in range(1, 41)]
    prev_Rp = oc.eval(0.0)['Rp']
    assert abs(prev_Rp - L_frac) < 1e-13
    assert 0.0 < prev_Rp <= 1.0 + 1e-15
    prev_nu = None
    for sv in grid_pts:
        ev = oc.eval(sv)
        assert 0.0 <= ev['Rp'] < prev_Rp + 1e-15
        assert ev['Rp'] < 1.0
        prev_Rp = ev['Rp']
        nu_v = ev['Rp'] / (ev['R'] * ev['w'])
        if prev_nu is not None:
            drop = prev_nu - nu_v
            assert drop > 0.0, f"nu not strictly decreasing at q={qv}, L_frac={L_frac}, s={sv}"
            stats['min_nu_drop'] = min(stats['min_nu_drop'], drop)
        prev_nu = nu_v

    # Check Part (2): Unique s_cut in (0, L) with Phi(s_cut) = pi/2
    ev0 = oc.eval(0.0)
    evL = oc.eval(Lv)
    assert 0.0 <= ev0['Phi'] < math.pi / 2.0
    assert evL['Phi'] > math.pi / 2.0
    if evL['Phi'] > 1.5 * math.pi + 1e-12:
        stats['multi_Tx_roots_on_0_L'] += 1
        if qv >= 1.0 / 17.0 - 1e-15:
            stats['q_ge_1_over_17_multi_Tx_roots'] += 1

    t_cut = brentq(lambda tv: oc.eval(tv * Lv)['Phi'] - math.pi / 2.0, 0.0, 1.0, xtol=1e-15, rtol=1e-15)
    s_cut = t_cut * Lv
    assert 0.0 < s_cut < Lv
    stats['min_L_minus_scut'] = min(stats['min_L_minus_scut'], Lv - s_cut)
    ev_cut = oc.eval(s_cut)
    assert abs(ev_cut['Tx']) < 1e-10, f"Tx={ev_cut['Tx']} at q={qv}, L_frac={L_frac}, t_cut={t_cut}"
    assert abs(ev_cut['Ty'] - 1.0) < 1e-10
    assert abs(math.sin(ev_cut['al']) - ev_cut['Rp']) < 1e-10
    assert 0.0 < ev_cut['al'] < math.pi / 2.0
    stats['min_alpha_scut'] = min(stats['min_alpha_scut'], ev_cut['al'])
    stats['max_alpha_scut'] = max(stats['max_alpha_scut'], ev_cut['al'])
    y_cut_target = 2.0 * oc.qt * (Lv - s_cut)
    y_err = abs(ev_cut['zy'] - y_cut_target)
    assert y_err < 1e-9 * max(1.0, abs(y_cut_target)), f"y_err={y_err} at q={qv}, L_frac={L_frac}"
    stats['max_y_scut_err'] = max(stats['max_y_scut_err'], y_err)

    # Check Tx < 0 and Ty > 0 on (0, s_cut)
    for frac in [1e-6, 0.01, 0.1, 0.5, 0.9, 1.0 - 1e-6]:
        ev_m = oc.eval(frac * s_cut)
        assert ev_m['Tx'] < 0.0 and ev_m['Ty'] > 0.0

    # Check Part (3): chi on [0, s_cut]
    if is_Lmax:
        stats['L_eq_Lmax_count'] += 1
        assert abs(ev0['chi']) < 1e-15, f"Expected chi(0)=0 at L=1/qt, got {ev0['chi']}"
        stats['L_eq_Lmax_chi0_zero'] += 1
    else:
        assert ev0['chi'] > 0.0

    # Check chi is strictly positive near 0+
    ev_eps = oc.eval(1e-9 * s_cut)
    assert ev_eps['chi'] > 0.0, f"chi(0+) <= 0 at q={qv}, g={gv}, L_frac={L_frac}"

    # Verify at most 1 root of chi on (0, s_cut]
    chi_grid = [s_cut * (i / 60.0) for i in range(1, 61)]
    chi_vals = [oc.eval(sv)['chi'] for sv in chi_grid]
    sign_changes = sum(1 for a, b in zip(chi_vals[:-1], chi_vals[1:]) if a * b < 0.0)
    assert sign_changes <= 1, f"chi had {sign_changes} sign changes on (0, s_cut]!"

    if ev_cut['chi'] < 0.0:
        t_lo = 1e-9
        assert oc.eval(t_lo * s_cut)['chi'] > 0.0
        t_ud = brentq(lambda tv: oc.eval(tv * s_cut)['chi'], t_lo, 1.0, xtol=1e-15, rtol=1e-15)
        u_d = t_ud * s_cut
        ev_ud = oc.eval(u_d)
        R_d = ev_ud['dist']
        assert R_d > 0.0
        assert abs(ev_ud['eta'] - R_d) < 1e-9 * max(1.0, R_d)
        stats['max_Rd_eta_err'] = max(stats['max_Rd_eta_err'], abs(ev_ud['eta'] - R_d))
        for frac in [0.001, 0.25, 0.5, 0.999]:
            assert oc.eval(frac * u_d)['chi'] > 0.0
            assert oc.eval(u_d + frac * (s_cut - u_d))['chi'] < 0.0
        has_ud_open = True
    else:
        u_d = s_cut if abs(ev_cut['chi']) < 1e-14 else None
        R_d = None
        has_ud_open = False
        for frac in [0.001, 0.25, 0.5, 0.75, 0.999]:
            assert oc.eval(frac * s_cut)['chi'] > 0.0

    # Branch selection
    if has_ud_open and R_d <= oc.qt * (Lv - u_d):
        stats['regime2'] += 1
        u0 = u_d
        s_star = (oc.qt * Lv + u_d - R_d) / (1.0 + oc.qt)
        assert u_d - 1e-14 <= s_star < s_cut < Lv
        E_a = 0.5 * qv * (R_d + Lv - u_d)**2
        E_b = 0.5 * oc.qt * (Lv - s_star)**2 + 0.5 * (R_d + s_star - u_d)**2
        e_err = abs(E_a - E_b)
        assert e_err < 1e-11 * max(1.0, E_a)
        stats['max_E_r2_err'] = max(stats['max_E_r2_err'], e_err)
        assert ev_cut['zy'] < ev_ud['zy'] + (s_cut - u_d)
        assert ev_ud['zy'] <= R_d + 1e-15
    else:
        if has_ud_open:
            stats['regime1_with_ud'] += 1
            s_end = u_d
        else:
            stats['regime1_no_ud'] += 1
            s_end = s_cut
        assert ev0['hp'] < 0.0
        assert oc.eval(s_end)['hp'] > 0.0
        for frac in [0.01, 0.25, 0.5, 0.75, 0.99]:
            sv = frac * s_end
            ev_s = oc.eval(sv)
            kappa_s = (2.0 * oc.qt + 1.0) / (ev_s['R'] * ev_s['w'])
            hpp_excess = kappa_s * ev_s['chi']
            assert hpp_excess > 0.0
            stats['min_h_pp_excess'] = min(stats['min_h_pp_excess'], hpp_excess)
        t_star = brentq(lambda tv: oc.eval(tv * s_end)['hp'], 0.0, 1.0, xtol=1e-15, rtol=1e-15)
        s_star = t_star * s_end
        u0 = s_star
        assert 0.0 < u0 == s_star < s_end <= s_cut < Lv

    # Check unconditional strict pre-cut ordering & sign properties on (0, s*]
    assert 0.0 < u0 <= s_star + 1e-14 and s_star < s_cut < Lv
    stats['min_u0'] = min(stats['min_u0'], u0)
    stats['min_sstar_minus_u0'] = min(stats['min_sstar_minus_u0'], s_star - u0)
    stats['min_scut_minus_sstar'] = min(stats['min_scut_minus_sstar'], s_cut - s_star)

    ev_star = oc.eval(s_star)
    assert 0.0 < ev_star['al'] < math.pi / 2.0
    for frac in [1e-5, 0.1, 0.5, 1.0]:
        ev_k = oc.eval(frac * s_star)
        assert ev_k['Tx'] < 0.0 and ev_k['Ty'] > 0.0 and ev_k['Nx'] > 0.0
        stats['min_Tx_neg_on_0_sstar'] = min(stats['min_Tx_neg_on_0_sstar'], -ev_k['Tx'])
        stats['min_Ty_on_0_sstar'] = min(stats['min_Ty_on_0_sstar'], ev_k['Ty'])
        stats['min_Nx_on_0_sstar'] = min(stats['min_Nx_on_0_sstar'], ev_k['Nx'])

# Part C: 50-digit mpmath cross-check of the original F(tau) formula vs cancellation-free alpha_bar(s)
mp.mp.dps = 50
for (qv_s, Lf_s) in [("0.01", "0.99"), ("0.05", "1.0"), ("0.5", "0.7"), ("0.99", "0.5")]:
    qm = mp.mpf(qv_s)
    qtm = qm / (1 - qm)
    Lm = mp.mpf(Lf_s) / qtm
    Am = 1 + mp.mpf('0.5') * qtm * Lm**2
    aqm = 2 * qm / (1 + qm)
    cm = mp.sqrt(qtm * (qtm + mp.mpf('0.5')) / Am)
    def Fm(tm):
        um = cm * tm
        if um >= 1:
            return mp.pi / (2 * mp.sqrt(aqm)) - mp.pi / 2
        thm = mp.asin(um)
        return thm / mp.sqrt(aqm) - mp.atan(mp.sqrt(aqm) * mp.tan(thm))
    oc_f = ObstacleCurve(float(qv_s), 1.0 + 0.5 * (1.0 - float(qv_s)), float(Lf_s))
    for sf in [0.05, 0.3, 0.8]:
        sm = mp.mpf(str(sf)) * Lm
        al_mp = Fm(Lm) - Fm(Lm - sm)
        al_fl = oc_f.eval(float(sm))['al']
        assert abs(float(al_mp) - al_fl) < 1e-13, f"mpmath mismatch: {float(al_mp)} vs {al_fl}"
print("[PASS] Part C: 50-digit mpmath cross-check of F(tau) formula agrees to < 1e-13", flush=True)

print("\nFUZZ SUMMARY:", flush=True)
for k, v in stats.items():
    print(f"  {k}: {v}", flush=True)
print("ALL ASSERTIONS PASSED!", flush=True)
