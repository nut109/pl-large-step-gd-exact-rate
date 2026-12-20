import math
import sympy as sp
import numpy as np

print("=== 1. SymPy Exact Algebraic Identity Checks ===", flush=True)
q, L, s, tau = sp.symbols('q L s tau', positive=True)
qt = q / (1 - q)
A = 1 + sp.Rational(1, 2) * qt * L**2
alpha_q = 2 * q / (1 + q)
c_sq = qt * (qt + sp.Rational(1, 2)) / A
c = sp.sqrt(c_sq)

R_bar = 2 * sp.sqrt(A - sp.Rational(1, 2) * qt * (L - s)**2)
R_bar_tau = 2 * sp.sqrt(A - sp.Rational(1, 2) * qt * tau**2)

# Check R_bar' and R_bar''
Rp = sp.cancel(sp.diff(R_bar, s))
Rp_target = 2 * qt * (L - s) / R_bar
print("R_bar' - target =", sp.simplify(Rp - Rp_target), flush=True)

Rpp = sp.diff(Rp, s)
curv_id = sp.cancel(sp.together(R_bar * Rpp - (1 - Rp**2)))
print("R_bar * R_bar'' - (1 - R_bar'^2) + (2*qt+1) =", sp.simplify(curv_id + (2*qt + 1)), flush=True)

# Check (dF/dtau)^2 without hanging:
# F(tau) = asin(c*tau)/sqrt(alpha_q) - atan(sqrt(alpha_q)*tan(asin(c*tau)))
# Using tan(asin(u)) = u/sqrt(1-u^2), compute dF/du via chain rule symbolically
u = sp.symbols('u', positive=True)
# theta = asin(u), dtheta/du = 1/sqrt(1-u^2), tan(theta) = u/sqrt(1-u^2)
F_u_expr = sp.asin(u) / sp.sqrt(alpha_q) - sp.atan(sp.sqrt(alpha_q) * u / sp.sqrt(1 - u**2))
dF_du = sp.cancel(sp.diff(F_u_expr, u))
print("dF/du =", sp.factor(dF_du), flush=True)
# Square dF/dtau = c * dF/du, substitute u^2 = c_sq * tau^2
dF_dtau_sq = sp.cancel((c_sq * dF_du**2).subs(u**2, c_sq * tau**2))
# Also check by direct substitution u = c*tau in numerator/denominator
dF_dtau_sq_v2 = sp.cancel((c_sq * sp.together(dF_du)**2).subs(u, c * tau))
Rp_tau = 2 * qt * tau / R_bar_tau
rhs_sq = sp.cancel((1 - Rp_tau**2) / R_bar_tau**2)
print("(dF/dtau)^2 - (1 - R'^2)/R^2 =", sp.cancel(dF_dtau_sq_v2 - rhs_sq), flush=True)

# Verify tan(asin(u)) = u/sqrt(1-u^2) derivative match
th = sp.symbols('th', positive=True)
dF_dth = sp.trigsimp(sp.diff(th / sp.sqrt(alpha_q) - sp.atan(sp.sqrt(alpha_q) * sp.tan(th)), th))
print("dF/dth =", sp.factor(dF_dth), flush=True)
dF_dth_check = sp.trigsimp(dF_dth - (1 - alpha_q)*sp.cos(th)**2 / (sp.sqrt(alpha_q)*(1 - (1 - alpha_q)*sp.sin(th)**2)))
print("dF/dth check =", dF_dth_check, flush=True)

# Check nu'(s)
w = sp.sqrt(1 - Rp**2)
nu = Rp / (R_bar * w)
# Write nu^2 = Rp^2 / (R_bar^2 * (1 - Rp^2)), differentiate nu^2!
d_nu_sq = sp.factor(sp.cancel(sp.diff(Rp**2 / (R_bar**2 * (1 - Rp**2)), s)))
print("d(nu^2)/ds =", d_nu_sq, flush=True)

# Check T'(s) = kappa * N(s) using abstract R(s), alpha(s) satisfying R*R''-(1-R'^2)=-(2*qt+1) and alpha' = sqrt(1-R'^2)/R
R_f = sp.Function('R')(s)
al_f = sp.Function('al')(s)
p_f = sp.diff(R_f, s)
w_f = sp.sqrt(1 - p_f**2)
zx = 2 - R_f * sp.cos(al_f)
zy = R_f * sp.sin(al_f)
Tx = sp.diff(zx, s).subs(sp.diff(al_f, s), w_f / R_f)
Ty = sp.diff(zy, s).subs(sp.diff(al_f, s), w_f / R_f)
print("Tx^2 + Ty^2 - 1 =", sp.trigsimp(sp.expand(Tx**2 + Ty**2 - 1)), flush=True)

dTx = sp.diff(Tx, s).subs(sp.diff(al_f, s), w_f / R_f).subs(sp.diff(R_f, s, 2), (1 - p_f**2 - (2*qt + 1)) / R_f)
dTy = sp.diff(Ty, s).subs(sp.diff(al_f, s), w_f / R_f).subs(sp.diff(R_f, s, 2), (1 - p_f**2 - (2*qt + 1)) / R_f)
kappa_f = (2 * qt + 1) / (R_f * w_f)
print("dTx - kappa*Ty =", sp.simplify(dTx - kappa_f * Ty), flush=True)
print("dTy - kappa*(-Tx) =", sp.simplify(dTy - kappa_f * (-Tx)), flush=True)

print("\n=== 2. Check Small q & L = 1/qt Behavior for Part (2) and Part (3) ===", flush=True)
def eval_curve(q_val, L_val, s_val):
    qt_v = q_val / (1.0 - q_val)
    A_v = 1.0 + 0.5 * qt_v * L_val**2
    aq_v = 2.0 * q_val / (1.0 + q_val)
    c_v = math.sqrt(qt_v * (qt_v + 0.5) / A_v)
    def F_num(tv):
        u_v = c_v * tv
        if u_v >= 1.0 - 1e-15:
            return math.pi / (2.0 * math.sqrt(aq_v)) - math.pi / 2.0
        th_v = math.asin(u_v)
        return th_v / math.sqrt(aq_v) - math.atan(math.sqrt(aq_v) * math.tan(th_v))
    tau_v = L_val - s_val
    R_v = 2.0 * math.sqrt(A_v - 0.5 * qt_v * tau_v**2)
    Rp_v = 2.0 * qt_v * tau_v / R_v
    w_v = math.sqrt(max(0.0, 1.0 - Rp_v**2))
    al_v = F_num(L_val) - F_num(tau_v)
    zx_v = 2.0 - R_v * math.cos(al_v)
    zy_v = R_v * math.sin(al_v)
    Tx_v = -Rp_v * math.cos(al_v) + w_v * math.sin(al_v)
    Ty_v = Rp_v * math.sin(al_v) + w_v * math.cos(al_v)
    Phi_v = math.acos(min(1.0, max(-1.0, Rp_v))) + al_v
    return R_v, Rp_v, al_v, zx_v, zy_v, Tx_v, Ty_v, Phi_v

for q_val in [0.5, 0.1, 1/17 + 1e-3, 1/17 - 1e-3, 0.05, 0.01]:
    qt_v = q_val / (1.0 - q_val)
    for frac in [0.5, 0.99, 1.0]:
        L_v = frac / qt_v
        ss = np.linspace(0, L_v, 10001)
        Txs = []
        smr = []
        Phis = []
        als = []
        for sv in ss:
            R_v, Rp_v, al_v, zx_v, zy_v, Tx_v, Ty_v, Phi_v = eval_curve(q_val, L_v, sv)
            Txs.append(Tx_v)
            smr.append(math.sin(al_v) - Rp_v)
            Phis.append(Phi_v)
            als.append(al_v)
        Txs = np.array(Txs)
        smr = np.array(smr)
        tx_roots = np.where(Txs[:-1] * Txs[1:] < 0)[0]
        smr_roots = np.where(smr[:-1] * smr[1:] < 0)[0]
        print(f"q={q_val:.5f}, L/Lmax={frac:.2f}: alpha(L)={als[-1]:.4f}, Phi(L)={Phis[-1]/math.pi:.4f}*pi, #Tx_roots={len(tx_roots)}, #sin_eq_Rp_roots={len(smr_roots)}", flush=True)
        if len(tx_roots) > 1 or len(smr_roots) > 1:
            for idx in tx_roots:
                sv = 0.5*(ss[idx]+ss[idx+1])
                R_v, Rp_v, al_v, zx_v, zy_v, Tx_v, Ty_v, Phi_v = eval_curve(q_val, L_v, sv)
                print(f"   Tx=0 at s={sv:.6f} (s/L={sv/L_v:.4f}): alpha={al_v:.4f}, Phi/pi={Phi_v/math.pi:.4f}, Ty={Ty_v:.4f}, sin(al)-Rp={math.sin(al_v)-Rp_v:.4f}", flush=True)
            for idx in smr_roots:
                sv = 0.5*(ss[idx]+ss[idx+1])
                R_v, Rp_v, al_v, zx_v, zy_v, Tx_v, Ty_v, Phi_v = eval_curve(q_val, L_v, sv)
                print(f"   sin=Rp at s={sv:.6f} (s/L={sv/L_v:.4f}): alpha={al_v:.4f}, Phi/pi={Phi_v/math.pi:.4f}, Tx={Tx_v:.4f}, Ty={Ty_v:.4f}", flush=True)
