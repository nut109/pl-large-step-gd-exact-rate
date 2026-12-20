# Verified Lemmas Ledger (`01_ledger/VERIFIED_LEMMAS.md`)

> **Historical record.** This file was written by the automated pipeline that produced the manuscript, before the external review (`HISTORY.md`, Phases 6–9), and is kept unchanged below this notice. Status words such as `VERIFIED` / `PROVED & CERTIFIED`, script hashes, runtimes and check counts refer to the pre-review state. Notation may differ from the current `paper/main.tex`, where some symbols were renamed. The parts of these proofs that the paper only outlined are now written out, re-checked and in places corrected or replaced in `paper/appendix_proofs.tex`; where the two differ, the appendix is the current version. Current hashes are in `SHA256SUMS`; what is and is not machine-checked is listed in `README.md`, *Verification scope and known limitations*.

## L1: Moreau Equivalence and Proximal Curve Reduction

**Statement**: Fix q in (0, 1) and set qt := q/(1 - q) > 0. (1) Exact Moreau Equivalence (all d >= 1): A Frechet differentiable function f: R^d -> R belongs to F_q^{PL}(R^d) (inf f = 0, global 1-smoothness, global q-PL) if and only if there exists a proper lower semicontinuous function psi: R^d -> R U {+inf} such that: (i) psi_tilde(u) := psi(u) + (1/4)||u||_2^2 is closed proper convex; (ii) f(x) = inf_{u in R^d} {psi(u) + (1/2)||x - u||_2^2} for all x in R^d (equivalently f(x) = (1/2)||x||_2^2 - phi(x) where phi = (psi_tilde + (1/4)||.||_2^2)* is convex and 2-smooth with unique minimizer u(x) = grad phi(x) = x - grad f(x)); (iii) inf_{u in R^d} psi(u) = 0; and (iv) ||w - (1/2)u||_2^2 >= 2*qt*psi(u) for all u in dom(partial psi_tilde) and all w in partial psi_tilde(u). Moreover, f is additionally convex (f in F_q^{PL,cvx}(R^d)) iff psi itself is closed proper convex with ||g||_2^2 >= 2*qt*psi(u) for all g in partial psi(u). (2) Dimension-Free Proximal Curve Reduction: Let d >= 1, f in F_q^{PL}(R^d), gamma in (1, 2 - q), and x_0 in R^d with f(x_0) > 0. By translation, orthogonal rotation, and quadratic dilation, normalize u(x_0) = 0, grad f(x_0) = e_1, x_0 = e_1, and x_1 = x_0 - gamma*grad f(x_0) = (1 - gamma)e_1. Then psi_0 := psi(0) = f(x_0) - 1/2 in [0, 1/(2*qt)], so L := sqrt(2*psi_0/qt) in [0, 1/qt] satisfies f(x_0) = 1/2 + (qt/2)*L^2 and e_1 in partial psi_tilde(0). Iterating the discrete proximal scheme u_{k+1} = argmin_v {psi(v) + (1/(2*eta))||v - u_k||_2^2} for eta in (0, 1), proving the unconditional step bound ||u_k - u_{k+1}||_2 <= ((1 + eta^(1/3))/(1 - eta/4))*sqrt(2/qt)*(sqrt(psi(u_k)) - sqrt(psi(u_{k+1}))) and geometric decay psi(u_{k+1}) <= psi(u_k)/(1 + 2*qt*eta*(1 - eta/4)), passing to eta -> 0+ via Arzela-Ascoli and lower semicontinuity of psi, and projecting cylindrically via w(s) := (<z(s), e_1>, ||z(s) - <z(s), e_1>e_1||_2) yields a 1-Lipschitz planar curve w: [0, L] -> R x [0, +inf) with w(0) = (0, 0) satisfying: (a) Growing-Sphere Obstacle ||w(s) - 2*e_1||_2 >= R_bar(s) := 2*sqrt(1 + qt*L*s - (qt/2)*s^2) for all s in [0, L] (and in the convex subclass, the half-space obstacle w_1(s) <= -qt*L*s + (qt/2)*s^2); and (b) f(x_1) <= inf_{s in [0, L]} {(qt/2)*(L - s)^2 + (1/2)||w(s) - (1 - gamma)e_1||_2^2}. When L = 0, w(0) = 0 immediately gives f(x_1)/f(x_0) <= (gamma - 1)^2.

**Strategy**: Analytic / Spectral / Dual: Self-contained Fenchel-Moreau biconjugation and quadratic-upper-bound duality for Part (1) (covering general F_q^{PL}, uniqueness of psi, and the convex subclass F_q^{PL,cvx}); Moreau-Yosida continuous-parameter continuation v_k(tau) = prox_{tau*psi}(u_k) with geometric-partition telescoping for the sharp constant-1 unconditional step bound (implying the stated (1+eta^(1/3))/(1-eta/4) bound), exact strong-convexity descent and geometric decay, subgradient-velocity mesh-size vanishing, Arzela-Ascoli compactness + lower semicontinuity energy bound, and cylindrical projection for Part (2). Verified via remote adversarial script scripts/attack_L1_c1_r1.py (all 5 suites passed in 3.93s with zero violations across symbolic/mpmath identities, maximally-nonconvex tilted spherical-cap potentials hitting the Growing-Sphere Obstacle to 4.44e-16, vertical-tangent potentials with dom(partial psi_tilde) strictly smaller than dom(psi_tilde), nonsmooth convex kinks, extreme q/eta/L/d=1 regimes, and 1710 random nonconvex PL trials).

# Proof of Lemma L1: Moreau Equivalence and Proximal Curve Reduction

Fix $q \in (0, 1)$ and set $q_t := \frac{q}{1 - q} > 0$, so that $1 - q = \frac{1}{1 + q_t}$ and $q = \frac{q_t}{1 + q_t}$. Throughout, $\|\cdot\|_2$ and $\langle \cdot, \cdot \rangle$ denote the Euclidean norm and inner product on $\mathbb{R}^d$ (and on $\mathbb{R}^2$ after cylindrical projection, where $e_1 = (1, 0)$). For an extended-real-valued function $g : \mathbb{R}^d \to \mathbb{R} \cup \{+\infty\}$, let $\operatorname{dom}(g) := \{u \in \mathbb{R}^d : g(u) < +\infty\}$, $\operatorname{epi}(g) := \{(u, t) \in \mathbb{R}^d \times \mathbb{R} : g(u) \le t\}$, and $g^*(x) := \sup_{u \in \mathbb{R}^d}\{\langle x, u \rangle - g(u)\}$ denote its effective domain, epigraph, and Fenchel conjugate. When $g$ is convex, let $\partial g(u) := \{w \in \mathbb{R}^d : g(v) \ge g(u) + \langle w, v - u \rangle \;\forall\, v \in \mathbb{R}^d\}$ for $u \in \operatorname{dom}(g)$ (and $\partial g(u) := \emptyset$ for $u \notin \operatorname{dom}(g)$), with $\operatorname{dom}(\partial g) := \{u \in \mathbb{R}^d : \partial g(u) \neq \emptyset\}$.

---

## Preliminaries: Three Self-Contained Convex Analysis Lemmas

**Fact A (Affine minorant and Fenchel–Moreau biconjugation).** *Let $g : \mathbb{R}^d \to \mathbb{R} \cup \{+\infty\}$ be closed (lower semicontinuous), proper, and convex. Then:*
1. *$g$ admits a continuous affine minorant: there exist $b \in \mathbb{R}^d$ and $c \in \mathbb{R}$ such that $g(u) \ge \langle b, u \rangle + c$ for all $u \in \mathbb{R}^d$.*
2. *$g^{**}(u) = g(u)$ for all $u \in \mathbb{R}^d$.*

*Proof.* Since $g$ is closed, proper, and convex, $\operatorname{epi}(g) \subset \mathbb{R}^{d+1}$ is nonempty, closed, and convex. Pick any $u_1 \in \operatorname{dom}(g)$; then for every $x \in \mathbb{R}^d$, $g^*(x) \ge \langle x, u_1 \rangle - g(u_1) > -\infty$, so $g^*(x) \in \mathbb{R} \cup \{+\infty\}$. Moreover, for any $u_0 \in \mathbb{R}^d$ and any $x \in \mathbb{R}^d$, $g^*(x) \ge \langle x, u_0 \rangle - g(u_0)$ implies $\langle x, u_0 \rangle - g^*(x) \le g(u_0)$ (trivially if $g^*(x) = +\infty$ or $g(u_0) = +\infty$), whence $g^{**}(u_0) \le g(u_0)$ unconditionally.

Now fix any $u_0 \in \mathbb{R}^d$ and any $t_0 \in \mathbb{R}$ with $t_0 < g(u_0)$ (whether $g(u_0) < +\infty$ or $g(u_0) = +\infty$). Then $p := (u_0, t_0) \notin \operatorname{epi}(g)$. Let $\bar{p} = (\bar{u}, \bar{t}) \in \operatorname{epi}(g)$ be the unique Euclidean projection of $p$ onto the closed convex set $\operatorname{epi}(g)$. By the projection characterization,
$$\langle u_0 - \bar{u}, u - \bar{u} \rangle + (t_0 - \bar{t})(t - \bar{t}) \le 0 \qquad \forall\, (u, t) \in \operatorname{epi}(g). \tag{A.1}$$
Set $\alpha := \bar{t} - t_0$. Since $(\bar{u}, t) \in \operatorname{epi}(g)$ for all $t \ge \bar{t}$, taking $u = \bar{u}$ and $t \to +\infty$ in (A.1) yields $-\alpha \le 0$, so $\alpha \ge 0$.
- *Case $\alpha > 0$*: Set $x := \alpha^{-1}(u_0 - \bar{u}) \in \mathbb{R}^d$. Dividing (A.1) by $\alpha$ gives $t \ge \bar{t} + \langle x, u - \bar{u} \rangle$ for all $(u, t) \in \operatorname{epi}(g)$, hence $g(u) \ge \langle x, u \rangle + (\bar{t} - \langle x, \bar{u} \rangle)$ for all $u \in \mathbb{R}^d$. In particular, choosing $u_0 = u_1 \in \operatorname{dom}(g)$ and $t_0 = g(u_1) - 1$: if $\alpha = 0$, then $\bar{t} = t_0$ and testing $(u_1, g(u_1)) \in \operatorname{epi}(g)$ in (A.1) forces $\|u_1 - \bar{u}\|_2^2 \le 0 \implies \bar{u} = u_1$ and $\bar{t} = t_0 < g(u_1)$, contradicting $(\bar{u}, \bar{t}) \in \operatorname{epi}(g)$; thus $\alpha > 0$, proving (1). Moreover, for any $(u_0, t_0)$ with $\alpha > 0$, the affine minorant yields $g^*(x) \le \langle x, \bar{u} \rangle - \bar{t}$, so
  $$g^{**}(u_0) \ge \langle x, u_0 \rangle - g^*(x) \ge \bar{t} + \alpha^{-1}\|u_0 - \bar{u}\|_2^2 \ge \bar{t} = t_0 + \alpha > t_0.$$
- *Case $\alpha = 0$*: Then $\bar{t} = t_0$, so $p \neq \bar{p}$ forces $\|u_0 - \bar{u}\|_2 > 0$, and (A.1) gives $\langle u_0 - \bar{u}, u - \bar{u} \rangle \le 0$ for all $u \in \operatorname{dom}(g)$. Using an affine minorant $g(u) \ge \langle b, u \rangle + c$ from (1), define $x_M := b + M(u_0 - \bar{u})$ for $M > 0$. For all $u \in \operatorname{dom}(g)$,
  $$\langle x_M, u \rangle - g(u) = \big(\langle b, u \rangle - g(u)\big) + M\langle u_0 - \bar{u}, u \rangle \le -c + M\langle u_0 - \bar{u}, \bar{u} \rangle,$$
  so $g^*(x_M) \le M\langle u_0 - \bar{u}, \bar{u} \rangle - c$. Consequently,
  $$g^{**}(u_0) \ge \langle x_M, u_0 \rangle - g^*(x_M) \ge \langle b, u_0 \rangle + c + M\|u_0 - \bar{u}\|_2^2 \xrightarrow{M \to +\infty} +\infty,$$
  whence $g^{**}(u_0) = +\infty > t_0$.

Since $g^{**}(u_0) > t_0$ for every $t_0 < g(u_0)$ and $g^{**}(u_0) \le g(u_0)$, we conclude $g^{**}(u_0) = g(u_0)$ for all $u_0 \in \mathbb{R}^d$. $\square$

**Fact B (Subdifferential sum rule with a convex quadratic).** *Let $g : \mathbb{R}^d \to \mathbb{R} \cup \{+\infty\}$ be proper convex and $Q(v) := \frac{a}{2}\|v\|_2^2 + \langle b, v \rangle + c$ with $a \ge 0$, $b \in \mathbb{R}^d$, $c \in \mathbb{R}$. Then for every $u \in \operatorname{dom}(g)$,*
$$\partial(g + Q)(u) = \partial g(u) + \{a u + b\}.$$

*Proof.* Fix $u \in \operatorname{dom}(g)$.
- ($\supseteq$): If $w \in \partial g(u)$, then for all $v \in \mathbb{R}^d$, $g(v) \ge g(u) + \langle w, v - u \rangle$ and $Q(v) = Q(u) + \langle a u + b, v - u \rangle + \frac{a}{2}\|v - u\|_2^2 \ge Q(u) + \langle a u + b, v - u \rangle$; adding yields $w + a u + b \in \partial(g + Q)(u)$.
- ($\subseteq$): Conversely, suppose $y \in \partial(g + Q)(u)$. For any $v \notin \operatorname{dom}(g)$, $g(v) = +\infty \ge g(u) + \langle y - (a u + b), v - u \rangle$ holds trivially. For any $v \in \operatorname{dom}(g)$ and $t \in (0, 1]$, set $z := v - u$; then $u + t z = (1 - t)u + t v \in \operatorname{dom}(g)$ by convexity of $g$, and
  $$g(v) - g(u) \ge \frac{g(u + t z) - g(u)}{t} \ge \frac{\langle y, t z \rangle - \big(Q(u + t z) - Q(u)\big)}{t} = \langle y - (a u + b), z \rangle - \frac{a}{2} t \|z\|_2^2.$$
  Letting $t \to 0^+$ yields $g(v) \ge g(u) + \langle y - (a u + b), v - u \rangle$ for all $v \in \mathbb{R}^d$, so $y - (a u + b) \in \partial g(u)$. $\square$

**Fact C (Conjugate strong convexity from a quadratic upper bound).** *Let $\phi : \mathbb{R}^d \to \mathbb{R}$ be everywhere Fréchet differentiable and suppose there exists $M > 0$ such that*
$$\phi(y) \le \phi(x) + \langle \nabla \phi(x), y - x \rangle + \frac{M}{2}\|y - x\|_2^2 \qquad \forall\, x, y \in \mathbb{R}^d. \tag{C.1}$$
*Then $u \mapsto \phi^*(u) - \frac{1}{2M}\|u\|_2^2$ is convex on $\mathbb{R}^d$.*

*Proof.* Let $u_1, u_2 \in \mathbb{R}^d$ and $\lambda \in (0, 1)$, and set $u_\lambda := \lambda u_1 + (1 - \lambda) u_2$. If $u_1 \notin \operatorname{dom}(\phi^*)$ or $u_2 \notin \operatorname{dom}(\phi^*)$, the convexity inequality holds trivially because the right-hand side is $+\infty$. Assume $u_1, u_2 \in \operatorname{dom}(\phi^*)$. Fix any $x \in \mathbb{R}^d$ and set $v := \frac{1}{M}(u_1 - u_2)$, $x_1 := x + (1 - \lambda) v$, and $x_2 := x - \lambda v$, so $\lambda x_1 + (1 - \lambda) x_2 = x$. Then
$$\lambda \langle x_1, u_1 \rangle + (1 - \lambda)\langle x_2, u_2 \rangle = \langle x, u_\lambda \rangle + \lambda(1 - \lambda)\langle v, u_1 - u_2 \rangle.$$
Applying (C.1) at $(x, x_1)$ and $(x, x_2)$ and taking the $\lambda, (1 - \lambda)$ convex combination cancels the linear term and gives
$$\lambda \phi(x_1) + (1 - \lambda)\phi(x_2) \le \phi(x) + \frac{M}{2}\big(\lambda(1 - \lambda)^2 + (1 - \lambda)\lambda^2\big)\|v\|_2^2 = \phi(x) + \frac{M}{2}\lambda(1 - \lambda)\|v\|_2^2.$$
Using $\phi^*(u_i) \ge \langle x_i, u_i \rangle - \phi(x_i)$ ($i = 1, 2$) and $\langle v, u_1 - u_2 \rangle - \frac{M}{2}\|v\|_2^2 = \frac{1}{2M}\|u_1 - u_2\|_2^2$, we obtain
$$\lambda \phi^*(u_1) + (1 - \lambda)\phi^*(u_2) \ge \langle x, u_\lambda \rangle - \phi(x) + \frac{1}{2M}\lambda(1 - \lambda)\|u_1 - u_2\|_2^2.$$
Taking the supremum over $x \in \mathbb{R}^d$ yields
$$\lambda \phi^*(u_1) + (1 - \lambda)\phi^*(u_2) \ge \phi^*(u_\lambda) + \frac{1}{2M}\lambda(1 - \lambda)\|u_1 - u_2\|_2^2.$$
Subtracting $\frac{1}{2M}\big(\lambda\|u_1\|_2^2 + (1 - \lambda)\|u_2\|_2^2 - \|u_\lambda\|_2^2\big) = \frac{1}{2M}\lambda(1 - \lambda)\|u_1 - u_2\|_2^2$ rearranges to
$$\phi^*(u_\lambda) - \frac{1}{2M}\|u_\lambda\|_2^2 \le \lambda\!\left(\phi^*(u_1) - \frac{1}{2M}\|u_1\|_2^2\right) + (1 - \lambda)\!\left(\phi^*(u_2) - \frac{1}{2M}\|u_2\|_2^2\right). \qquad \square$$

---

## Proof of Part (1): Exact Moreau Equivalence (All $d \ge 1$)

### Forward Direction ($\Rightarrow$)
Assume $f \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^d)$, i.e., $f : \mathbb{R}^d \to \mathbb{R}$ is everywhere Fréchet differentiable with $\inf_{x \in \mathbb{R}^d} f(x) = 0$, $\|\nabla f(x) - \nabla f(y)\|_2 \le \|x - y\|_2$ for all $x, y \in \mathbb{R}^d$, and $\|\nabla f(x)\|_2^2 \ge 2 q f(x)$ for all $x \in \mathbb{R}^d$.

Define $\phi : \mathbb{R}^d \to \mathbb{R}$ by $\phi(x) := \frac{1}{2}\|x\|_2^2 - f(x)$. Then $\phi$ is everywhere Fréchet differentiable with $\nabla \phi(x) = x - \nabla f(x)$. For all $x, y \in \mathbb{R}^d$:
1. *Convexity of $\phi$*: By Cauchy–Schwarz and global $1$-smoothness of $f$,
   $$\langle \nabla \phi(x) - \nabla \phi(y), x - y \rangle = \|x - y\|_2^2 - \langle \nabla f(x) - \nabla f(y), x - y \rangle \ge \|x - y\|_2^2 - \|\nabla f(x) - \nabla f(y)\|_2\|x - y\|_2 \ge 0.$$
   Hence for every $x, y \in \mathbb{R}^d$, the differentiable function $t \mapsto \phi(x + t(y - x))$ has nondecreasing derivative on $\mathbb{R}$, so $\phi$ is convex.
2. *$2$-Smoothness of $\phi$*: By the triangle inequality, $\|\nabla \phi(x) - \nabla \phi(y)\|_2 \le \|x - y\|_2 + \|\nabla f(x) - \nabla f(y)\|_2 \le 2\|x - y\|_2$. In particular $\nabla \phi$ is continuous, so by the fundamental theorem of calculus along the segment $x + t(y - x)$ ($t \in [0, 1]$),
   $$\phi(y) - \phi(x) - \langle \nabla \phi(x), y - x \rangle = \int_0^1 \langle \nabla \phi(x + t(y - x)) - \nabla \phi(x), y - x \rangle\,dt \le \int_0^1 2 t \|y - x\|_2^2\,dt = \|y - x\|_2^2,$$
   so $\phi$ satisfies (C.1) with $M = 2$.

Define $h := \phi^* : \mathbb{R}^d \to \mathbb{R} \cup \{+\infty\}$, $\psi(u) := h(u) - \frac{1}{2}\|u\|_2^2$, and $\tilde{\psi}(u) := \psi(u) + \frac{1}{4}\|u\|_2^2 = h(u) - \frac{1}{4}\|u\|_2^2$.
- **Verification of (i)**: As a pointwise supremum of continuous affine functions $u \mapsto \langle x, u \rangle - \phi(x)$, $h$ is lower semicontinuous and satisfies $h(u) \ge \langle 0, u \rangle - \phi(0) = -\phi(0) > -\infty$ for all $u \in \mathbb{R}^d$. Moreover, for any $x \in \mathbb{R}^d$, setting $u(x) := \nabla \phi(x) = x - \nabla f(x)$, convexity of $\phi$ gives $\phi(y) \ge \phi(x) + \langle u(x), y - x \rangle$ for all $y \in \mathbb{R}^d$, hence
  $$h(u(x)) = \sup_{y \in \mathbb{R}^d}\{\langle y, u(x) \rangle - \phi(y)\} = \langle x, u(x) \rangle - \phi(x) \in \mathbb{R}. \tag{1.1}$$
  Thus $h$ is closed and proper. Since $-\frac{1}{2}\|\cdot\|_2^2$ and $-\frac{1}{4}\|\cdot\|_2^2$ are finite and continuous on $\mathbb{R}^d$, both $\psi$ and $\tilde{\psi}$ are proper and lower semicontinuous. By Fact C with $M = 2$, $\tilde{\psi}(u) = \phi^*(u) - \frac{1}{4}\|u\|_2^2$ is convex, so $\tilde{\psi}$ is closed proper convex.
- **Verification of (ii)**: For every $x, u \in \mathbb{R}^d$, $h(u) \ge \langle x, u \rangle - \phi(x)$ by definition of $h = \phi^*$, with equality at $u = u(x)$ by (1.1). Therefore
  $$\phi(x) = \sup_{u \in \mathbb{R}^d}\{\langle x, u \rangle - h(u)\} = h^*(x) = \left(\tilde{\psi} + \frac{1}{4}\|\cdot\|_2^2\right)^*(x),$$
  and consequently
  $$f(x) = \frac{1}{2}\|x\|_2^2 - \phi(x) = \inf_{u \in \mathbb{R}^d}\left\{h(u) - \langle x, u \rangle + \frac{1}{2}\|x\|_2^2\right\} = \inf_{u \in \mathbb{R}^d}\left\{\psi(u) + \frac{1}{2}\|x - u\|_2^2\right\}.$$
  Because $u \mapsto h(u) - \langle x, u \rangle = \tilde{\psi}(u) + \frac{1}{4}\|u\|_2^2 - \langle x, u \rangle$ is the sum of the convex function $\tilde{\psi}$ and a strictly convex quadratic, it is strictly convex on $\operatorname{dom}(\tilde{\psi})$, so $u(x) = \nabla \phi(x) = x - \nabla f(x)$ is the unique minimizer. Furthermore, minimality of $u(x)$ means $x \in \partial h(u(x))$, so by Fact B ($a = \frac{1}{2}$, $b = 0$) we have $x - \frac{1}{2} u(x) \in \partial \tilde{\psi}(u(x))$ for every $x \in \mathbb{R}^d$.
- **Verification of (iii)**: For every $x \in \mathbb{R}^d$, $f(x) = \inf_u \{\psi(u) + \frac{1}{2}\|x - u\|_2^2\} \ge \inf_u \psi(u)$, so $\inf_x f(x) \ge \inf_u \psi(u)$. Conversely, for every $u \in \mathbb{R}^d$, testing $u$ in $f(u)$ gives $f(u) \le \psi(u) + \frac{1}{2}\|u - u\|_2^2 = \psi(u)$, so $\inf_x f(x) \le \inf_u \psi(u)$. Hence $\inf_{u \in \mathbb{R}^d} \psi(u) = \inf_{x \in \mathbb{R}^d} f(x) = 0$.
- **Verification of (iv)**: Let $u \in \operatorname{dom}(\partial \tilde{\psi})$ and $w \in \partial \tilde{\psi}(u)$, and set $x := w + \frac{1}{2} u \in \mathbb{R}^d$. By Fact B applied to $h(v) = \tilde{\psi}(v) + \frac{1}{4}\|v\|_2^2$, we have $x = w + \frac{1}{2} u \in \partial h(u)$, so $h(v) - \langle x, v \rangle \ge h(u) - \langle x, u \rangle$ for all $v \in \mathbb{R}^d$. By uniqueness of the minimizer, $u = u(x) = x - \nabla f(x)$. Thus
  $$\nabla f(x) = x - u = w - \frac{1}{2} u, \qquad f(x) = \psi(u) + \frac{1}{2}\|x - u\|_2^2 = \psi(u) + \frac{1}{2}\left\|w - \frac{1}{2} u\right\|_2^2.$$
  Applying global $q$-PL at $x$ gives
  $$\left\|w - \frac{1}{2} u\right\|_2^2 = \|\nabla f(x)\|_2^2 \ge 2 q f(x) = 2 q \psi(u) + q\left\|w - \frac{1}{2} u\right\|_2^2 \iff (1 - q)\left\|w - \frac{1}{2} u\right\|_2^2 \ge 2 q \psi(u),$$
  and dividing by $1 - q > 0$ yields $\left\|w - \frac{1}{2} u\right\|_2^2 \ge 2 q_t \psi(u)$.

### Reverse Direction ($\Leftarrow$)
Assume there exists a proper lower semicontinuous function $\psi : \mathbb{R}^d \to \mathbb{R} \cup \{+\infty\}$ satisfying (i)–(iv) for $f : \mathbb{R}^d \to \mathbb{R}$.

Set $h(u) := \tilde{\psi}(u) + \frac{1}{4}\|u\|_2^2 = \psi(u) + \frac{1}{2}\|u\|_2^2$ and $\phi(x) := h^*(x) = \sup_{u \in \mathbb{R}^d}\{\langle x, u \rangle - h(u)\}$. Expanding $\frac{1}{2}\|x - u\|_2^2$ shows that (ii) is algebraically identical to $f(x) = \frac{1}{2}\|x\|_2^2 - \phi(x)$.
1. *Existence, uniqueness, and Fréchet differentiability*: By (i) and Fact A(1), $\tilde{\psi}$ admits an affine minorant $\tilde{\psi}(u) \ge \langle b, u \rangle + c$ for all $u \in \mathbb{R}^d$. For each fixed $x \in \mathbb{R}^d$, $G_x(v) := h(v) - \langle x, v \rangle = \tilde{\psi}(v) + \frac{1}{4}\|v\|_2^2 - \langle x, v \rangle$ is proper, lower semicontinuous, coercive ($G_x(v) \ge \frac{1}{4}\|v\|_2^2 + \langle b - x, v \rangle + c \to +\infty$ as $\|v\|_2 \to \infty$), and strictly convex on $\operatorname{dom}(\tilde{\psi})$. Hence $G_x$ attains its infimum at a unique minimizer $u(x) \in \operatorname{dom}(\tilde{\psi})$, so $\phi(x) = -G_x(u(x)) \in \mathbb{R}$ is finite everywhere and convex (as a pointwise supremum of affine functions), and $f(x) = \frac{1}{2}\|x\|_2^2 - \phi(x) \in \mathbb{R}$.

   Since $u(x)$ minimizes $G_x$, we have $x \in \partial h(u(x))$, so by Fact B, $w(x) := x - \frac{1}{2} u(x) \in \partial \tilde{\psi}(u(x))$. Therefore, for every $v \in \mathbb{R}^d$,
   $$h(v) = \tilde{\psi}(v) + \frac{1}{4}\|v\|_2^2 \ge \tilde{\psi}(u(x)) + \left\langle x - \frac{1}{2} u(x), v - u(x) \right\rangle + \frac{1}{4}\|u(x)\|_2^2 + \left\langle \frac{1}{2} u(x), v - u(x) \right\rangle + \frac{1}{4}\|v - u(x)\|_2^2$$
   $$= h(u(x)) + \langle x, v - u(x) \rangle + \frac{1}{4}\|v - u(x)\|_2^2. \tag{1.2}$$
   For any $y \in \mathbb{R}^d$, testing $v = u(x)$ in $\phi(y) = \sup_v\{\langle y, v \rangle - h(v)\}$ gives $\phi(y) \ge \langle y, u(x) \rangle - h(u(x)) = \phi(x) + \langle u(x), y - x \rangle$, while substituting (1.2) yields
   $$\phi(y) \le \sup_{v \in \mathbb{R}^d}\left\{\langle y, v \rangle - h(u(x)) - \langle x, v - u(x) \rangle - \frac{1}{4}\|v - u(x)\|_2^2\right\}$$
   $$= \phi(x) + \langle u(x), y - x \rangle + \sup_{v \in \mathbb{R}^d}\left\{\langle y - x, v - u(x) \rangle - \frac{1}{4}\|v - u(x)\|_2^2\right\} = \phi(x) + \langle u(x), y - x \rangle + \|y - x\|_2^2.$$
   Thus $0 \le \phi(y) - \phi(x) - \langle u(x), y - x \rangle \le \|y - x\|_2^2$ for all $x, y \in \mathbb{R}^d$, proving that $\phi$ is everywhere Fréchet differentiable with $\nabla \phi(x) = u(x)$. Consequently, $f(x) = \frac{1}{2}\|x\|_2^2 - \phi(x)$ is everywhere Fréchet differentiable with $\nabla f(x) = x - \nabla \phi(x) = x - u(x)$ (equivalently $u(x) = x - \nabla f(x)$).

2. *$2$-Smoothness of $\phi$ and global $1$-smoothness of $f$*: Applying (1.2) at $(x, v) = (x_1, u(x_2))$ and $(x, v) = (x_2, u(x_1))$ and summing the two inequalities cancels $h(u(x_1)) + h(u(x_2))$ and yields
   $$\langle x_1 - x_2, u(x_1) - u(x_2) \rangle \ge \frac{1}{2}\|u(x_1) - u(x_2)\|_2^2 \qquad \forall\, x_1, x_2 \in \mathbb{R}^d. \tag{1.3}$$
   By Cauchy–Schwarz, $\|\nabla \phi(x_1) - \nabla \phi(x_2)\|_2 = \|u(x_1) - u(x_2)\|_2 \le 2\|x_1 - x_2\|_2$, so $\phi$ is $2$-smooth. Expanding $\|\nabla f(x_1) - \nabla f(x_2)\|_2^2$ and substituting (1.3) gives
   $$\|\nabla f(x_1) - \nabla f(x_2)\|_2^2 = \|(x_1 - x_2) - (u(x_1) - u(x_2))\|_2^2 = \|x_1 - x_2\|_2^2 - 2\langle x_1 - x_2, u(x_1) - u(x_2) \rangle + \|u(x_1) - u(x_2)\|_2^2 \le \|x_1 - x_2\|_2^2,$$
   so $f$ is globally $1$-smooth.

3. *Infimum normalization and global $q$-PL*: As in the forward direction, $\inf_{x \in \mathbb{R}^d} f(x) = \inf_{u \in \mathbb{R}^d} \psi(u) = 0$ by (iii). For every $x \in \mathbb{R}^d$, $w(x) = x - \frac{1}{2} u(x) \in \partial \tilde{\psi}(u(x))$ satisfies $w(x) - \frac{1}{2} u(x) = x - u(x) = \nabla f(x)$ and $f(x) = \psi(u(x)) + \frac{1}{2}\|\nabla f(x)\|_2^2$. Applying (iv) at $(u(x), w(x))$ yields
   $$\|\nabla f(x)\|_2^2 = \left\|w(x) - \frac{1}{2} u(x)\right\|_2^2 \ge 2 q_t \psi(u(x)) = \frac{2 q}{1 - q}\left(f(x) - \frac{1}{2}\|\nabla f(x)\|_2^2\right),$$
   which rearranges to $(1 - q)\|\nabla f(x)\|_2^2 \ge 2 q f(x) - q\|\nabla f(x)\|_2^2$, i.e., $\|\nabla f(x)\|_2^2 \ge 2 q f(x)$. Hence $f \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^d)$.

### Uniqueness of $\psi$ and the Convex Subclass $\mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R}^d)$
Under (i)–(ii), $h = \tilde{\psi} + \frac{1}{4}\|\cdot\|_2^2$ is closed proper convex and satisfies $h^* = \phi = \frac{1}{2}\|\cdot\|_2^2 - f$. By Fact A(2), $h = h^{**} = \phi^*$, so $\psi(u) = \phi^*(u) - \frac{1}{2}\|u\|_2^2$ is uniquely determined by $f$.

- ($\Rightarrow$): Suppose $f \in \mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R}^d)$ (so $f \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^d)$ is additionally convex). For all $x, y \in \mathbb{R}^d$, convexity of $f$ gives $f(y) - f(x) - \langle \nabla f(x), y - x \rangle \ge 0$, whence
  $$\phi(y) - \phi(x) - \langle \nabla \phi(x), y - x \rangle = \frac{1}{2}\|y - x\|_2^2 - \big(f(y) - f(x) - \langle \nabla f(x), y - x \rangle\big) \le \frac{1}{2}\|y - x\|_2^2.$$
  Thus $\phi$ satisfies (C.1) with $M = 1$. By Fact C ($M = 1$), $\psi(u) = \phi^*(u) - \frac{1}{2}\|u\|_2^2$ is convex, and hence closed proper convex. By Fact B applied to $\tilde{\psi} = \psi + \frac{1}{4}\|\cdot\|_2^2$, $\partial \tilde{\psi}(u) = \partial \psi(u) + \frac{1}{2} u$ for all $u \in \operatorname{dom}(\psi)$, so $w \in \partial \tilde{\psi}(u) \iff g := w - \frac{1}{2} u \in \partial \psi(u)$. Therefore (iv) is equivalent to $\|g\|_2^2 \ge 2 q_t \psi(u)$ for all $u \in \operatorname{dom}(\partial \psi)$ and all $g \in \partial \psi(u)$.
- ($\Leftarrow$): Conversely, suppose $\psi$ is closed proper convex satisfying (ii)–(iii) and $\|g\|_2^2 \ge 2 q_t \psi(u)$ for all $u \in \operatorname{dom}(\partial \psi)$ and $g \in \partial \psi(u)$. Then $\tilde{\psi} = \psi + \frac{1}{4}\|\cdot\|_2^2$ is closed proper convex with $\partial \tilde{\psi}(u) = \partial \psi(u) + \frac{1}{2} u$ (Fact B), so (i) and (iv) hold and thus $f \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^d)$. Moreover, for any $x_1, x_2 \in \mathbb{R}^d$ and $\lambda \in [0, 1]$, setting $u_i := u(x_i)$, convexity of $\psi$ and of $\|\cdot\|_2^2$ yields
  $$f(\lambda x_1 + (1 - \lambda) x_2) \le \psi(\lambda u_1 + (1 - \lambda) u_2) + \frac{1}{2}\|\lambda(x_1 - u_1) + (1 - \lambda)(x_2 - u_2)\|_2^2$$
  $$\le \lambda\!\left(\psi(u_1) + \frac{1}{2}\|x_1 - u_1\|_2^2\right) + (1 - \lambda)\!\left(\psi(u_2) + \frac{1}{2}\|x_2 - u_2\|_2^2\right) = \lambda f(x_1) + (1 - \lambda) f(x_2).$$
  Hence $f$ is convex, so $f \in \mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R}^d)$. This completes Part (1).

---

## Proof of Part (2): Dimension-Free Proximal Curve Reduction

Let $d \ge 1$, $f \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^d)$, $\gamma \in (1, 2 - q)$, and $x_0 \in \mathbb{R}^d$ with $f(x_0) > 0$.

### Step 2.1: Normalization and the Degenerate Case $L = 0$
By global $q$-PL at $x_0$, $r := \|\nabla f(x_0)\|_2 \ge \sqrt{2 q f(x_0)} > 0$. Set $u_0^{\mathrm{orig}} := u(x_0) = x_0 - \nabla f(x_0)$, and choose an orthogonal matrix $Q \in O(d)$ such that $Q \nabla f(x_0) = r e_1$ (valid for all $d \ge 1$, taking $Q = \operatorname{sign}(f'(x_0)) \in \{\pm 1\}$ when $d = 1$ and extending $\nabla f(x_0)/r$ to an orthonormal basis when $d \ge 2$). Define $\hat{f} : \mathbb{R}^d \to \mathbb{R}$ by
$$\hat{f}(y) := \frac{1}{r^2} f\!\left(u_0^{\mathrm{orig}} + r Q^\top y\right).$$
Then $\nabla \hat{f}(y) = r^{-1} Q \nabla f(u_0^{\mathrm{orig}} + r Q^\top y)$, so $\inf \hat{f} = 0$, $\|\nabla \hat{f}(y) - \nabla \hat{f}(z)\|_2 \le r^{-1}\|r Q^\top(y - z)\|_2 = \|y - z\|_2$, and $\|\nabla \hat{f}(y)\|_2^2 = r^{-2}\|\nabla f(u_0^{\mathrm{orig}} + r Q^\top y)\|_2^2 \ge 2 q \hat{f}(y)$; hence $\hat{f} \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^d)$ (and $\hat{f}$ is convex iff $f$ is convex). Setting $\hat{x}_0 := e_1$, we have $u_0^{\mathrm{orig}} + r Q^\top \hat{x}_0 = u_0^{\mathrm{orig}} + \nabla f(x_0) = x_0$, so:
- $\nabla \hat{f}(\hat{x}_0) = r^{-1} Q \nabla f(x_0) = e_1$,
- $\hat{u}(\hat{x}_0) = \hat{x}_0 - \nabla \hat{f}(\hat{x}_0) = 0$,
- $\hat{x}_1 := \hat{x}_0 - \gamma \nabla \hat{f}(\hat{x}_0) = (1 - \gamma) e_1$, with $u_0^{\mathrm{orig}} + r Q^\top \hat{x}_1 = x_0 - \gamma \nabla f(x_0) = x_1$,
- $\hat{f}(\hat{x}_1) / \hat{f}(\hat{x}_0) = f(x_1) / f(x_0)$.

Relabeling $\hat{f}, \hat{x}_0, \hat{x}_1$ back to $f, x_0, x_1$, let $\psi$ be the unique Moreau potential of $f$ from Part (1), with $\tilde{\psi}(u) = \psi(u) + \frac{1}{4}\|u\|_2^2$. Since $u(e_1) = 0$, the optimality relation $x_0 - \frac{1}{2} u(x_0) \in \partial \tilde{\psi}(u(x_0))$ from Part (1) gives $e_1 \in \partial \tilde{\psi}(0)$ (and $e_1 \in \partial \psi(0)$ in the convex subclass, since $\partial \tilde{\psi}(0) = \partial \psi(0)$). Furthermore:
- $\psi_0 := \psi(0) = f(e_1) - \frac{1}{2}\|e_1 - 0\|_2^2 = f(x_0) - \frac{1}{2} \ge \inf_{u \in \mathbb{R}^d} \psi(u) = 0$.
- By Part (1)(iv) at $u = 0$ and $w = e_1 \in \partial \tilde{\psi}(0)$, $1 = \|e_1 - \frac{1}{2} \cdot 0\|_2^2 \ge 2 q_t \psi_0$, so $\psi_0 \in \left[0, \frac{1}{2 q_t}\right]$.
- Setting $L := \sqrt{\frac{2 \psi_0}{q_t}} \in \left[0, \frac{1}{q_t}\right]$, we have $\psi_0 = \frac{q_t}{2} L^2$ and $f(x_0) = \frac{1}{2} + \psi_0 = \frac{1}{2} + \frac{q_t}{2} L^2$.

**Degenerate case $L = 0$**: Here $\psi_0 = \psi(0) = 0$ and $f(x_0) = \frac{1}{2}$. The curve $w : [0, 0] \to \mathbb{R} \times [0, +\infty)$ defined by $w(0) := (0, 0)$ is trivially $1$-Lipschitz, satisfies (a) ($\|w(0) - 2 e_1\|_2 = 2 = \bar{R}(0)$, and $w_1(0) = 0 \le 0$ in the convex subclass), and by Part (1)(ii) tested at $u = 0$,
$$f(x_1) \le \psi(0) + \frac{1}{2}\|x_1 - 0\|_2^2 = 0 + \frac{1}{2}\|(1 - \gamma) e_1\|_2^2 = \frac{1}{2}(\gamma - 1)^2,$$
which verifies (b) and immediately gives $f(x_1) / f(x_0) \le (\gamma - 1)^2$.

---

### Step 2.2: Discrete Proximal Scheme, Geometric Decay, and Unconditional Step Bound ($L > 0$)
Assume $L > 0$ (so $\psi_0 > 0$). Fix $\eta \in (0, 1)$, initialize $u_0 := 0 \in \operatorname{dom}(\tilde{\psi})$, and consider the proximal iteration
$$u_{k+1} = \arg\min_{v \in \mathbb{R}^d}\left\{\psi(v) + \frac{1}{2\eta}\|v - u_k\|_2^2\right\} \qquad (k \ge 0).$$
More generally, for any fixed $u_k \in \operatorname{dom}(\tilde{\psi})$ and every $\tau \in (0, \eta]$ (note $\tau < 1 < 2$), rewrite the objective as
$$J_{k,\tau}(v) := \psi(v) + \frac{1}{2\tau}\|v - u_k\|_2^2 = \tilde{\psi}(v) + \left(\frac{1}{2\tau} - \frac{1}{4}\right)\|v\|_2^2 - \frac{1}{\tau}\langle u_k, v \rangle + \frac{1}{2\tau}\|u_k\|_2^2.$$
Since $\frac{1}{2\tau} - \frac{1}{4} = \frac{2 - \tau}{4\tau} > \frac{1}{4} > 0$, $J_{k,\tau}$ is closed, proper, coercive (by Fact A(1)), and strictly convex on $\operatorname{dom}(\tilde{\psi})$; hence $J_{k,\tau}$ admits a unique global minimizer $v_k(\tau) \in \operatorname{dom}(\tilde{\psi})$, and $u_{k+1} = v_k(\eta)$ is uniquely well-defined for all $k \ge 0$ by induction.

By first-order optimality $0 \in \partial J_{k,\tau}(v_k(\tau))$ and Fact B (with $a = \frac{1}{\tau} - \frac{1}{2} > 0$, $b = -\frac{1}{\tau} u_k$),
$$w_k(\tau) := \frac{1}{\tau}\big(u_k - v_k(\tau)\big) + \frac{1}{2} v_k(\tau) \in \partial \tilde{\psi}(v_k(\tau)) \qquad \forall\, \tau \in (0, \eta]. \tag{2.1}$$
Because $w_k(\tau) - \frac{1}{2} v_k(\tau) = \frac{1}{\tau}(u_k - v_k(\tau))$, condition (iv) of Part (1) gives
$$\frac{1}{\tau^2}\|u_k - v_k(\tau)\|_2^2 \ge 2 q_t \psi(v_k(\tau)) \qquad \forall\, \tau \in (0, \eta]. \tag{2.2}$$

#### Geometric Decay
Set $w_{k+1} := w_k(\eta) \in \partial \tilde{\psi}(u_{k+1})$. By convexity of $\tilde{\psi}$, $\tilde{\psi}(u_k) \ge \tilde{\psi}(u_{k+1}) + \langle w_{k+1}, u_k - u_{k+1} \rangle$, which expands to
$$\psi(u_k) + \frac{1}{4}\|u_k\|_2^2 \ge \psi(u_{k+1}) + \frac{1}{4}\|u_{k+1}\|_2^2 + \frac{1}{\eta}\|u_k - u_{k+1}\|_2^2 + \frac{1}{2}\langle u_{k+1}, u_k - u_{k+1} \rangle.$$
Using the exact algebraic identity
$$\frac{1}{4}\|u_{k+1}\|_2^2 - \frac{1}{4}\|u_k\|_2^2 + \frac{1}{2}\langle u_{k+1}, u_k - u_{k+1} \rangle = -\frac{1}{4}\|u_k - u_{k+1}\|_2^2,$$
we obtain the descent inequality
$$\psi(u_k) - \psi(u_{k+1}) \ge \left(\frac{1}{\eta} - \frac{1}{4}\right)\|u_k - u_{k+1}\|_2^2 = \frac{1 - \eta/4}{\eta}\|u_k - u_{k+1}\|_2^2. \tag{2.3}$$
Substituting (2.2) at $\tau = \eta$ (namely $\|u_k - u_{k+1}\|_2^2 \ge 2 q_t \eta^2 \psi(u_{k+1})$) into (2.3) gives
$$\psi(u_k) - \psi(u_{k+1}) \ge 2 q_t \eta\!\left(1 - \frac{\eta}{4}\right)\psi(u_{k+1}) \implies \psi(u_{k+1}) \le \frac{\psi(u_k)}{1 + 2 q_t \eta(1 - \eta/4)}. \tag{2.4}$$
Since $\eta \in (0, 1)$, $1 - \eta/4 > 3/4 > 0$, so $1 + 2 q_t \eta(1 - \eta/4) > 1$ and $\psi(u_k) \le \psi_0\big(1 + 2 q_t \eta(1 - \eta/4)\big)^{-k} \to 0$ as $k \to \infty$.

#### Unconditional Step Bound via Moreau–Yosida Continuation
We prove the sharp unconditional step bound
$$\|u_k - u_{k+1}\|_2 \le \sqrt{\frac{2}{q_t}}\left(\sqrt{\psi(u_k)} - \sqrt{\psi(u_{k+1})}\right) \qquad \forall\, k \ge 0,\; \forall\, \eta \in (0, 1). \tag{2.5}$$
Because $\sqrt{\psi(u_k)} - \sqrt{\psi(u_{k+1})} \ge 0$ by (2.3) and $0 < 1 - \eta/4 < 1 < 1 + \eta^{1/3}$ for every $\eta \in (0, 1)$, (2.5) immediately implies the stated unconditional step bound
$$\|u_k - u_{k+1}\|_2 \le \frac{1 + \eta^{1/3}}{1 - \eta/4}\sqrt{\frac{2}{q_t}}\left(\sqrt{\psi(u_k)} - \sqrt{\psi(u_{k+1})}\right). \tag{2.6}$$

*Proof of (2.5).* Fix $k \ge 0$. If $\psi(u_k) = 0$, then $J_{k,\eta}(u_k) = 0 < J_{k,\eta}(v)$ for all $v \neq u_k$ (since $\psi \ge 0$), so $u_{k+1} = u_k$ and (2.5) holds as $0 \le 0$. Assume now $\psi(u_k) > 0$. For $\tau \in (0, \eta]$, define
$$r(\tau) := \|v_k(\tau) - u_k\|_2 \ge 0, \qquad g(\tau) := \psi(v_k(\tau)) \ge 0.$$
Then $r(\eta) = \|u_k - u_{k+1}\|_2$, $g(\eta) = \psi(u_{k+1})$, and (2.2) states $r(\tau) \ge \tau\sqrt{2 q_t g(\tau)}$ for all $\tau \in (0, \eta]$. Moreover, $g(\tau) + \frac{1}{2\tau} r(\tau)^2 = J_{k,\tau}(v_k(\tau)) \le J_{k,\tau}(u_k) = \psi(u_k)$, whence
$$g(\tau) \le \psi(u_k) \qquad \text{and} \qquad r(\tau) \le \sqrt{2 \tau \psi(u_k)} \qquad \forall\, \tau \in (0, \eta]. \tag{2.7}$$
For any $0 < \tau_1 < \tau_2 \le \eta$, optimality of $v_k(\tau_1)$ for $J_{k,\tau_1}$ and of $v_k(\tau_2)$ for $J_{k,\tau_2}$ gives
$$g(\tau_1) + \frac{1}{2\tau_1} r(\tau_1)^2 \le g(\tau_2) + \frac{1}{2\tau_1} r(\tau_2)^2, \qquad g(\tau_2) + \frac{1}{2\tau_2} r(\tau_2)^2 \le g(\tau_1) + \frac{1}{2\tau_2} r(\tau_1)^2.$$
Summing yields $\frac{1}{2}(\frac{1}{\tau_1} - \frac{1}{\tau_2})(r(\tau_1)^2 - r(\tau_2)^2) \le 0$, so $r(\tau_1) \le r(\tau_2)$ ($r$ is nondecreasing on $(0, \eta]$). Rearranging the two inequalities gives
$$\frac{1}{2\tau_2}\big(r(\tau_2)^2 - r(\tau_1)^2\big) \le g(\tau_1) - g(\tau_2) \le \frac{1}{2\tau_1}\big(r(\tau_2)^2 - r(\tau_1)^2\big), \tag{2.8}$$
so $g$ is nonincreasing on $(0, \eta]$.

Next we verify continuity of $r$ and $g$ on $(0, \eta]$. For $0 < \tau_1 < \tau_2 \le \eta$, monotonicity of $\partial \tilde{\psi}$ gives $\langle w_k(\tau_1) - w_k(\tau_2), v_k(\tau_1) - v_k(\tau_2) \rangle \ge 0$. From (2.1),
$$w_k(\tau_1) - w_k(\tau_2) = \left(\frac{1}{\tau_1} - \frac{1}{\tau_2}\right)\big(u_k - v_k(\tau_1)\big) - \left(\frac{1}{\tau_2} - \frac{1}{2}\right)\big(v_k(\tau_1) - v_k(\tau_2)\big),$$
so Cauchy–Schwarz yields
$$\left(\frac{1}{\tau_2} - \frac{1}{2}\right)\|v_k(\tau_1) - v_k(\tau_2)\|_2^2 \le \left(\frac{1}{\tau_1} - \frac{1}{\tau_2}\right) r(\tau_1)\|v_k(\tau_1) - v_k(\tau_2)\|_2.$$
Since $\frac{1}{\tau_2} - \frac{1}{2} = \frac{2 - \tau_2}{2\tau_2} > 0$, we obtain (trivially if $v_k(\tau_1) = v_k(\tau_2)$, and after dividing by $\|v_k(\tau_1) - v_k(\tau_2)\|_2 > 0$ otherwise)
$$|r(\tau_2) - r(\tau_1)| \le \|v_k(\tau_1) - v_k(\tau_2)\|_2 \le \frac{2(\tau_2 - \tau_1)}{\tau_1(2 - \tau_2)} r(\tau_1).$$
Thus $r$ is locally Lipschitz (hence continuous) on $(0, \eta]$, and by (2.8) so is $g$.

Now consider two subcases:
- *Subcase 1*: $g(\tau) = 0$ for all $\tau \in (0, \eta]$. Then for every $\tau_1 \in (0, \eta)$, (2.8) gives $0 = g(\tau_1) - g(\eta) \ge \frac{1}{2\eta}(r(\eta)^2 - r(\tau_1)^2) \ge 0$, so $r(\eta) = r(\tau_1) \le \sqrt{2\tau_1 \psi(u_k)}$ by (2.7). Letting $\tau_1 \to 0^+$ yields $r(\eta) = 0$, and (2.5) holds trivially.
- *Subcase 2*: $\{\tau \in (0, \eta] : g(\tau) > 0\} \neq \emptyset$. Set $\tau_* := \sup\{\tau \in (0, \eta] : g(\tau) > 0\} \in (0, \eta]$. Since $g \ge 0$ is nonincreasing and continuous on $(0, \eta]$, we have $g(\tau) > 0$ for all $\tau \in (0, \tau_*)$. Moreover, if $\tau_* < \eta$, then $g(\tau) = 0$ for all $\tau \in (\tau_*, \eta]$, hence $g(\tau_*) = \lim_{\tau \to \tau_*^+} g(\tau) = 0 = g(\eta)$, and (2.8) gives $0 = g(\tau_*) - g(\eta) \ge \frac{1}{2\eta}(r(\eta)^2 - r(\tau_*)^2) \ge 0$, so $r(\tau_*) = r(\eta)$. In both cases ($\tau_* < \eta$ and $\tau_* = \eta$), we have $g(\tau_*) = g(\eta) = \psi(u_{k+1})$ and $r(\tau_*) = r(\eta) = \|u_k - u_{k+1}\|_2$.

  Fix arbitrary $0 < \varepsilon < \delta < \tau_*$ and any integer $N \ge 1$, and form the geometric partition $t_i := \varepsilon (\delta/\varepsilon)^{i/N}$ ($i = 0, 1, \dots, N$), so $\frac{t_i}{t_{i+1}} = (\varepsilon/\delta)^{1/N}$ for every $i$. For each $i \in \{0, \dots, N - 1\}$, we have $g(t_i) \ge g(t_{i+1}) > 0$ and $r(t_{i+1}) \ge r(t_i) \ge 0$. Combining (2.8) with $r(t_{i+1}) + r(t_i) \ge 2 r(t_i)$ and (2.2) at $\tau = t_i$ gives
  $$2\sqrt{g(t_i)}\left(\sqrt{g(t_i)} - \sqrt{g(t_{i+1})}\right) \ge \left(\sqrt{g(t_i)} + \sqrt{g(t_{i+1})}\right)\left(\sqrt{g(t_i)} - \sqrt{g(t_{i+1})}\right) = g(t_i) - g(t_{i+1})$$
  $$\ge \frac{r(t_{i+1}) + r(t_i)}{2 t_{i+1}}\big(r(t_{i+1}) - r(t_i)\big) \ge \frac{t_i}{t_{i+1}} \cdot \frac{r(t_i)}{t_i}\big(r(t_{i+1}) - r(t_i)\big) \ge \left(\frac{\varepsilon}{\delta}\right)^{1/N}\sqrt{2 q_t g(t_i)}\big(r(t_{i+1}) - r(t_i)\big).$$
  Dividing by $2\sqrt{g(t_i)} > 0$ and summing over $i = 0, \dots, N - 1$ telescopes to
  $$\sqrt{g(\varepsilon)} - \sqrt{g(\delta)} \ge \left(\frac{\varepsilon}{\delta}\right)^{1/N}\sqrt{\frac{q_t}{2}}\big(r(\delta) - r(\varepsilon)\big).$$
  Letting $N \to \infty$ gives $\sqrt{g(\varepsilon)} - \sqrt{g(\delta)} \ge \sqrt{\frac{q_t}{2}}(r(\delta) - r(\varepsilon))$. Applying (2.7) gives $\sqrt{\psi(u_k)} - \sqrt{g(\delta)} \ge \sqrt{\frac{q_t}{2}}(r(\delta) - \sqrt{2\varepsilon \psi(u_k)})$. Letting $\varepsilon \to 0^+$ yields $\sqrt{\psi(u_k)} - \sqrt{g(\delta)} \ge \sqrt{\frac{q_t}{2}} r(\delta)$ for all $\delta \in (0, \tau_*)$. Finally, letting $\delta \to \tau_*^-$ and invoking continuity of $g$ and $r$ at $\tau_* \in (0, \eta]$ gives
  $$\sqrt{\psi(u_k)} - \sqrt{\psi(u_{k+1})} = \sqrt{\psi(u_k)} - \sqrt{g(\tau_*)} \ge \sqrt{\frac{q_t}{2}} r(\tau_*) = \sqrt{\frac{q_t}{2}}\|u_k - u_{k+1}\|_2,$$
  completing the proof of (2.5) and (2.6). $\square$

---

### Step 2.3: Mesh-Size Decay, Piecewise Linear Interpolation, and Arzelà–Ascoli Limit
For each $\eta \in (0, 1)$, denote the proximal sequence by $\{u_k^{(\eta)}\}_{k \ge 0}$ with $u_0^{(\eta)} = 0$, and define the nondecreasing parameter grid
$$s_k^{(\eta)} := L - \sqrt{\frac{2 \psi(u_k^{(\eta)})}{q_t}} = \sqrt{\frac{2}{q_t}}\left(\sqrt{\psi_0} - \sqrt{\psi(u_k^{(\eta)})}\right) \in [0, L] \qquad (k \ge 0).$$
Then $s_0^{(\eta)} = 0$, $s_k^{(\eta)} \le s_{k+1}^{(\eta)} \le L$, $\psi(u_k^{(\eta)}) = \frac{q_t}{2}(L - s_k^{(\eta)})^2$, and $\lim_{k \to \infty} s_k^{(\eta)} = L$ by (2.4). Moreover, (2.5) reads
$$\|u_{k+1}^{(\eta)} - u_k^{(\eta)}\|_2 \le s_{k+1}^{(\eta)} - s_k^{(\eta)} \qquad \forall\, k \ge 0. \tag{2.9}$$

**Mesh-size convergence $\Delta(\eta) := \sup_{k \ge 0}(s_{k+1}^{(\eta)} - s_k^{(\eta)}) \to 0$ as $\eta \to 0^+$.** Set $w_0 := e_1 \in \partial \tilde{\psi}(u_0^{(\eta)})$ and $w_k := \frac{1}{\eta}(u_{k-1}^{(\eta)} - u_k^{(\eta)}) + \frac{1}{2} u_k^{(\eta)} \in \partial \tilde{\psi}(u_k^{(\eta)})$ for $k \ge 1$, and define $v_k := \|w_k - \frac{1}{2} u_k^{(\eta)}\|_2$ (so $v_0 = 1$ and $v_k = \frac{1}{\eta}\|u_{k-1}^{(\eta)} - u_k^{(\eta)}\|_2$ for $k \ge 1$). For every $k \ge 0$, monotonicity of $\partial \tilde{\psi}$ gives $\langle w_k - w_{k+1}, u_k^{(\eta)} - u_{k+1}^{(\eta)} \rangle \ge 0$. Since
$$w_k - w_{k+1} = \left(w_k - \frac{1}{2} u_k^{(\eta)}\right) - \left(\frac{1}{\eta} - \frac{1}{2}\right)\big(u_k^{(\eta)} - u_{k+1}^{(\eta)}\big),$$
we obtain $\left(\frac{1}{\eta} - \frac{1}{2}\right)\|u_k^{(\eta)} - u_{k+1}^{(\eta)}\|_2^2 \le v_k \|u_k^{(\eta)} - u_{k+1}^{(\eta)}\|_2$, hence $(1 - \frac{\eta}{2}) v_{k+1} \le v_k$ (trivially if $u_k^{(\eta)} = u_{k+1}^{(\eta)}$, and after dividing by $\|u_k^{(\eta)} - u_{k+1}^{(\eta)}\|_2 > 0$ otherwise). For all $\eta \in (0, 1)$, $(1 - \frac{\eta}{2})(1 + \eta) = 1 + \frac{\eta(1-\eta)}{2} > 1$, so $(1 - \frac{\eta}{2})^{-1} < 1 + \eta < e^\eta$, and induction yields $v_k \le e^{k\eta}$ for all $k \ge 0$.

Next, by convexity of $\tilde{\psi}$ and $w_k \in \partial \tilde{\psi}(u_k^{(\eta)})$,
$$\psi(u_{k+1}^{(\eta)}) + \frac{1}{4}\|u_{k+1}^{(\eta)}\|_2^2 \ge \psi(u_k^{(\eta)}) + \frac{1}{4}\|u_k^{(\eta)}\|_2^2 - \langle w_k, u_k^{(\eta)} - u_{k+1}^{(\eta)} \rangle,$$
which rearranges (using $\frac{1}{4}\|u_{k+1}\|_2^2 - \frac{1}{4}\|u_k\|_2^2 + \frac{1}{2}\langle u_k, u_k - u_{k+1} \rangle = \frac{1}{4}\|u_k - u_{k+1}\|_2^2$) to
$$\psi(u_k^{(\eta)}) - \psi(u_{k+1}^{(\eta)}) \le \left\langle w_k - \frac{1}{2} u_k^{(\eta)}, u_k^{(\eta)} - u_{k+1}^{(\eta)} \right\rangle + \frac{1}{4}\|u_k^{(\eta)} - u_{k+1}^{(\eta)}\|_2^2 \le \eta v_k v_{k+1} + \frac{\eta^2}{4} v_{k+1}^2 \le \frac{5}{4}\eta e^{2(k+1)\eta}.$$
Since $\sqrt{a} - \sqrt{b} \le \sqrt{a - b}$ for all $a \ge b \ge 0$, we obtain
$$s_{k+1}^{(\eta)} - s_k^{(\eta)} \le \sqrt{\frac{2}{q_t}\big(\psi(u_k^{(\eta)}) - \psi(u_{k+1}^{(\eta)})\big)} \le \sqrt{\frac{5\eta}{2 q_t}}\, e^{(k+1)\eta} \qquad \forall\, k \ge 0.$$
On the other hand, since $1 - \eta/4 > 3/4$ for $\eta \in (0, 1)$, (2.4) implies
$$s_{k+1}^{(\eta)} - s_k^{(\eta)} \le L - s_k^{(\eta)} = \sqrt{\frac{2\psi(u_k^{(\eta)})}{q_t}} \le L\left(1 + \frac{3}{2} q_t \eta\right)^{-k/2} \qquad \forall\, k \ge 0.$$
Given any $\varepsilon > 0$, choose $T > 0$ such that $L e^{-q_t T / 2} < \varepsilon$. For $k \eta \le T$ we have $(k+1)\eta < T + 1$ and hence $s_{k+1}^{(\eta)} - s_k^{(\eta)} \le \sqrt{\frac{5\eta}{2 q_t}} e^{T + 1}$; for $k \eta > T$ we have $s_{k+1}^{(\eta)} - s_k^{(\eta)} \le L(1 + \frac{3}{2} q_t \eta)^{-T/(2\eta)} \to L e^{-\frac{3}{4} q_t T} < L e^{-q_t T/2} < \varepsilon$ as $\eta \to 0^+$. Thus for all sufficiently small $\eta > 0$, both upper bounds are strictly less than $\varepsilon$, so $\Delta(\eta) = \sup_{k \ge 0}(s_{k+1}^{(\eta)} - s_k^{(\eta)}) < \varepsilon$; hence $\lim_{\eta \to 0^+} \Delta(\eta) = 0$.

**Piecewise linear interpolation and Arzelà–Ascoli.** By (2.9), $\sum_{k=0}^\infty \|u_{k+1}^{(\eta)} - u_k^{(\eta)}\|_2 \le \sum_{k=0}^\infty (s_{k+1}^{(\eta)} - s_k^{(\eta)}) = L < \infty$, so $u_\infty^{(\eta)} := \lim_{k \to \infty} u_k^{(\eta)} \in \mathbb{R}^d$ exists. Define $z^{(\eta)} : [0, L] \to \mathbb{R}^d$ by $z^{(\eta)}(L) := u_\infty^{(\eta)}$, and for each $s \in [0, L)$, letting $k \ge 0$ be the unique index with $s_k^{(\eta)} \le s < s_{k+1}^{(\eta)}$ (unique because $\{s_j^{(\eta)}\}$ is nondecreasing with $s_0^{(\eta)} = 0$ and $\lim_{j \to \infty} s_j^{(\eta)} = L$), set
$$z^{(\eta)}(s) := \frac{s_{k+1}^{(\eta)} - s}{s_{k+1}^{(\eta)} - s_k^{(\eta)}} u_k^{(\eta)} + \frac{s - s_k^{(\eta)}}{s_{k+1}^{(\eta)} - s_k^{(\eta)}} u_{k+1}^{(\eta)}.$$
Observe that $z^{(\eta)}(s_j^{(\eta)}) = u_j^{(\eta)}$ for every $j \ge 0$: if $s_j^{(\eta)} < L$ and $k \ge j$ is the largest index with $s_k^{(\eta)} = s_j^{(\eta)}$, then $s_{i+1}^{(\eta)} = s_i^{(\eta)} \implies u_{i+1}^{(\eta)} = u_i^{(\eta)}$ by (2.9) for $j \le i < k$, so $z^{(\eta)}(s_j^{(\eta)}) = u_k^{(\eta)} = u_j^{(\eta)}$; if $s_j^{(\eta)} = L$, then $s_i^{(\eta)} = L$ and hence $u_i^{(\eta)} = u_j^{(\eta)}$ for all $i \ge j$, so $z^{(\eta)}(L) = u_\infty^{(\eta)} = u_j^{(\eta)}$.

For any $0 \le s < t < L$, choosing $k \le m$ with $s_k^{(\eta)} \le s < s_{k+1}^{(\eta)}$ and $s_m^{(\eta)} \le t < s_{m+1}^{(\eta)}$, (2.9) and the triangle inequality across segments give $\|z^{(\eta)}(t) - z^{(\eta)}(s)\|_2 \le t - s$. Furthermore, $z^{(\eta)}$ is continuous at $s = L$: for $s \in [s_k^{(\eta)}, s_{k+1}^{(\eta)})$, $z^{(\eta)}(s)$ is a convex combination of $u_k^{(\eta)}$ and $u_{k+1}^{(\eta)}$, so
$$\|z^{(\eta)}(s) - z^{(\eta)}(L)\|_2 \le \max\big(\|u_k^{(\eta)} - u_\infty^{(\eta)}\|_2,\, \|u_{k+1}^{(\eta)} - u_\infty^{(\eta)}\|_2\big) \le \sum_{j=k}^\infty \|u_{j+1}^{(\eta)} - u_j^{(\eta)}\|_2 \le L - s_k^{(\eta)} \xrightarrow{s \to L^-} 0$$
(as $s \to L^-$ forces $s_{k+1}^{(\eta)} > s \to L$, and either $s_K^{(\eta)} = L$ for finite $K$—in which case $z^{(\eta)}(s) \to u_K^{(\eta)} = u_\infty^{(\eta)}$ on $[s_{K-1}^{(\eta)}, L)$—or $k \to \infty$ and $s_k^{(\eta)} \to L$). Passing to the limit $t \uparrow L$ yields
$$\|z^{(\eta)}(s) - z^{(\eta)}(t)\|_2 \le |s - t| \qquad \forall\, s, t \in [0, L],$$
with $z^{(\eta)}(0) = u_0^{(\eta)} = 0$ and $\|z^{(\eta)}(s)\|_2 \le s \le L$. Taking $\eta_m := \frac{1}{m + 1} \to 0^+$, the sequence $\{z^{(\eta_m)}\}_{m \ge 1} \subset C([0, L], \mathbb{R}^d)$ is uniformly bounded and equicontinuous. By the Arzelà–Ascoli theorem, passing to a subsequence (still denoted $\eta_m \to 0^+$), $z^{(\eta_m)}$ converges uniformly on $[0, L]$ to a continuous curve $z : [0, L] \to \mathbb{R}^d$. Passing to the limit yields $z(0) = 0$ and $\|z(s) - z(t)\|_2 \le |s - t|$ for all $s, t \in [0, L]$ ($z$ is $1$-Lipschitz).

**Energy bound via lower semicontinuity of $\psi$.** Fix any $s \in [0, L]$. For each $m \ge 1$, choose an index $k_m \ge 0$ such that $|s - s_{k_m}^{(\eta_m)}| \le \Delta(\eta_m) + \frac{1}{m}$ (if $s < L$, take the unique $k_m$ with $s_{k_m}^{(\eta_m)} \le s < s_{k_m + 1}^{(\eta_m)}$; if $s = L$, choose $k_m$ large enough that $L - s_{k_m}^{(\eta_m)} \le \frac{1}{m}$). Then $s_{k_m}^{(\eta_m)} \to s$ as $m \to \infty$, and
$$\|u_{k_m}^{(\eta_m)} - z(s)\|_2 \le \|z^{(\eta_m)}(s_{k_m}^{(\eta_m)}) - z^{(\eta_m)}(s)\|_2 + \|z^{(\eta_m)}(s) - z(s)\|_2 \le |s_{k_m}^{(\eta_m)} - s| + \|z^{(\eta_m)} - z\|_\infty \xrightarrow{m \to \infty} 0.$$
By lower semicontinuity of $\psi$,
$$\psi(z(s)) \le \liminf_{m \to \infty} \psi(u_{k_m}^{(\eta_m)}) = \liminf_{m \to \infty} \frac{q_t}{2}\left(L - s_{k_m}^{(\eta_m)}\right)^2 = \frac{q_t}{2}(L - s)^2 \qquad \forall\, s \in [0, L]. \tag{2.10}$$

---

### Step 2.4: Cylindrical Projection, Obstacles (a), and Upper Bound (b)
Define the cylindrical projection $w : [0, L] \to \mathbb{R} \times [0, +\infty)$ by
$$w(s) := \big(w_1(s),\, w_2(s)\big) := \Big(\langle z(s), e_1 \rangle,\; \big\|z(s) - \langle z(s), e_1 \rangle e_1\big\|_2\Big), \qquad s \in [0, L].$$
*(When $d = 1$, $z(s) - \langle z(s), e_1 \rangle e_1 = 0$, so $w(s) = (z(s), 0)$.)*
1. *Initial condition and $1$-Lipschitzness*: $w(0) = (0, 0)$ since $z(0) = 0$. Writing $z(s) = w_1(s) e_1 + z_\perp(s)$ with $z_\perp(s) \perp e_1$ and $w_2(s) = \|z_\perp(s)\|_2$, orthogonality and the reverse triangle inequality $\big|\|z_\perp(s)\|_2 - \|z_\perp(t)\|_2\big| \le \|z_\perp(s) - z_\perp(t)\|_2$ give, for all $s, t \in [0, L]$,
   $$\|w(s) - w(t)\|_2^2 = \big(w_1(s) - w_1(t)\big)^2 + \big(\|z_\perp(s)\|_2 - \|z_\perp(t)\|_2\big)^2 \le \big(w_1(s) - w_1(t)\big)^2 + \|z_\perp(s) - z_\perp(t)\|_2^2 = \|z(s) - z(t)\|_2^2 \le (s - t)^2,$$
   so $\|w(s) - w(t)\|_2 \le |s - t|$.
2. *Preservation of distances to the $e_1$-axis*: For every $\alpha \in \mathbb{R}$ and $s \in [0, L]$, identifying $e_1 = (1, 0)$ in $\mathbb{R}^2$,
   $$\|w(s) - \alpha e_1\|_2^2 = (w_1(s) - \alpha)^2 + w_2(s)^2 = \big(\langle z(s), e_1 \rangle - \alpha\big)^2 + \|z_\perp(s)\|_2^2 = \|z(s) - \alpha e_1\|_2^2. \tag{2.11}$$
3. *Proof of (a) (Growing-Sphere Obstacle and Convex Half-Space Obstacle)*: Since $e_1 \in \partial \tilde{\psi}(0)$ and $\tilde{\psi}(u) = \psi(u) + \frac{1}{4}\|u\|_2^2$ is convex, for every $s \in [0, L]$ we have $\tilde{\psi}(z(s)) \ge \tilde{\psi}(0) + \langle e_1, z(s) \rangle$, i.e.,
   $$\psi(z(s)) + \frac{1}{4}\|z(s)\|_2^2 \ge \psi_0 + \langle e_1, z(s) \rangle.$$
   Using $\psi_0 = \frac{q_t}{2} L^2$ and (2.10), multiplying by $4$, and adding $4$ to complete the square gives
   $$\|z(s) - 2 e_1\|_2^2 = \|z(s)\|_2^2 - 4\langle e_1, z(s) \rangle + 4 \ge 4 + 2 q_t\big(L^2 - (L - s)^2\big) = 4\left(1 + q_t L s - \frac{q_t}{2} s^2\right).$$
   Since $1 + q_t L s - \frac{q_t}{2} s^2 = 1 + q_t s(L - s/2) \ge 1 > 0$ on $[0, L]$, taking square roots and applying (2.11) with $\alpha = 2$ yields
   $$\|w(s) - 2 e_1\|_2 = \|z(s) - 2 e_1\|_2 \ge 2\sqrt{1 + q_t L s - \frac{q_t}{2} s^2} = \bar{R}(s) \qquad \forall\, s \in [0, L].$$
   In the convex subclass ($f \in \mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R}^d)$), $\psi$ itself is convex with $e_1 \in \partial \psi(0)$, so $\psi(z(s)) \ge \psi_0 + \langle e_1, z(s) \rangle$, and (2.10) directly yields
   $$w_1(s) = \langle z(s), e_1 \rangle \le \psi(z(s)) - \psi_0 \le \frac{q_t}{2}(L - s)^2 - \frac{q_t}{2} L^2 = -q_t L s + \frac{q_t}{2} s^2 \qquad \forall\, s \in [0, L].$$
4. *Proof of (b)*: Testing $u = z(s)$ in Part (1)(ii) at $x_1 = (1 - \gamma) e_1$ and applying (2.10) together with (2.11) at $\alpha = 1 - \gamma$, we obtain for every $s \in [0, L]$,
   $$f(x_1) = \inf_{u \in \mathbb{R}^d}\left\{\psi(u) + \frac{1}{2}\|x_1 - u\|_2^2\right\} \le \psi(z(s)) + \frac{1}{2}\|z(s) - (1 - \gamma) e_1\|_2^2 \le \frac{q_t}{2}(L - s)^2 + \frac{1}{2}\|w(s) - (1 - \gamma) e_1\|_2^2.$$
   Taking the infimum over $s \in [0, L]$ yields (b), completing the proof of Lemma L1. $\blacksquare$

---

## L2: Closed-Form Obstacle Curve and Critical Geometry

**Statement**: Fix q in (0, 1), qt = q/(1 - q), gamma in (1, 2 - q), and L in (0, 1/qt]. Set A := 1 + (qt/2)*L^2, alpha_q := 2*q/(1 + q) in (0, 1), and c := sqrt(qt*(qt + 1/2)/A). Define for s in [0, L] (tau = L - s): R_bar(s) := 2*sqrt(A - (qt/2)*(L - s)^2), F(tau) := arcsin(c*tau)/sqrt(alpha_q) - arctan(sqrt(alpha_q)*tan(arcsin(c*tau))), alpha_bar(s) := F(L) - F(L - s), and the unit-speed obstacle curve z_bar(s) := (2 - R_bar(s)*cos(alpha_bar(s)), R_bar(s)*sin(alpha_bar(s))) with unit tangent T(s) = z_bar'(s) and clockwise-inward unit normal N(s) = (T_y(s), -T_x(s)). Then: (1) Exact Algebraic Identities (SymPy-verified): 0 <= R_bar'(s) = 2*qt*(L - s)/R_bar(s) <= 1 (strictly decreasing on [0, L], < 1 on (0, L]); (dF/dtau)^2 === (1 - R_bar'(L - tau)^2)/R_bar(L - tau)^2 so alpha_bar'(s) = sqrt(1 - R_bar'(s)^2)/R_bar(s) > 0 on (0, L]; R_bar(s)*R_bar''(s) - (1 - R_bar'(s)^2) === -(2*qt + 1) < 0; T'(s) = kappa(s)*N(s) with signed curvature kappa(s) = (2*qt + 1)/(R_bar(s)*sqrt(1 - R_bar'(s)^2)) > 0 everywhere on (0, L]; and nu(s) := R_bar'(s)/(R_bar(s)*sqrt(1 - R_bar'(s)^2)) is strictly decreasing on (0, L]. (2) Unique Vertical Tangent: There is a unique s_cut in (0, L) with T_x(s_cut) = 0 (equivalently sin(alpha_bar(s_cut)) = R_bar'(s_cut)), satisfying alpha_bar(s_cut) in (0, pi/2), T_x(s) < 0 and T_y(s) > 0 on (0, s_cut), and y_bar(s_cut) = R_bar(s_cut)*R_bar'(s_cut) = 2*qt*(L - s_cut). (3) Well-Posed Two-Branch Exact Objective E_exact(gamma, q, L) and Strict Pre-Cut Ordering: Set x_1 := (1 - gamma, 0), h(s) := (qt/2)*(L - s)^2 + (1/2)||z_bar(s) - x_1||_2^2, and chi(u) := <z_bar(u) - x_1, N(u)>. On [0, s_cut], chi has at most one root u_d in (0, s_cut] (with chi > 0 on [0, u_d), chi < 0 on (u_d, s_cut], and <z_bar(u_d) - x_1, T(u_d)> = R_d := ||z_bar(u_d) - x_1||_2 > 0). Exactly one of two cases holds: [Regime 2 — Detachment/Tangent Ray] u_d in (0, s_cut) exists and R_d <= qt*(L - u_d), in which case set u_0 := u_d, s* := (qt*L + u_d - R_d)/(1 + qt) in [u_d, L), and E_exact(gamma, q, L) := (q/2)*(R_d + L - u_d)^2 = (qt/2)*(L - s*)^2 + (1/2)*(R_d + s* - u_d)^2; [Regime 1 — Pure Sphere] otherwise, h'(s) = -qt*(L - s) + <z_bar(s) - x_1, T(s)> has a unique root s* in (0, min(u_d, s_cut)) (taking min = s_cut when u_d does not exist), and set u_0 := s* and E_exact(gamma, q, L) := h(s*). In both regimes, 0 < u_0 <= s* < s_cut < L holds unconditionally (in Regime 2, assuming s* >= s_cut implies R_d + (s_cut - u_d) <= qt*(L - s_cut), contradicting 2*qt*(L - s_cut) = y_bar(s_cut) < y_bar(u_d) + (s_cut - u_d) <= R_d + (s_cut - u_d)), so alpha_bar(s*) in (0, pi/2) and T_x < 0, T_y > 0, N_x > 0 on all of (0, s*].

**Strategy**: Algebraic / Exact / Constructive (Candidate A, consolidated with Candidate B's explicit nu' quotient derivation, chi' < 0 monotonicity proof on (u_d, s_cut], and SymPy-verified g'' < 0 check for the post-s_cut wrap-around remark)

## Verified Proof of Lemma L2 (Closed-Form Obstacle Curve and Critical Geometry)

Fix $q \in (0, 1)$, $\tilde{q} := \frac{q}{1 - q} > 0$, $\gamma \in (1, 2 - q)$, and $L \in (0, 1/\tilde{q}]$. Observe the elementary parameter identities
$$1 + \tilde{q} = \frac{1}{1 - q}, \qquad \frac{\tilde{q}}{1 + \tilde{q}} = q, \qquad \frac{1}{1 + \tilde{q}} = 1 - q,$$
$$\alpha_q := \frac{2q}{1 + q} = \frac{2\tilde{q}}{2\tilde{q} + 1} \in (0, 1), \qquad 1 - \alpha_q = \frac{1 - q}{1 + q} = \frac{1}{2\tilde{q} + 1} \in (0, 1),$$
$$A := 1 + \frac{\tilde{q}}{2} L^2 > 1, \qquad c := \sqrt{\frac{\tilde{q}(\tilde{q} + 1/2)}{A}} = \sqrt{\frac{\tilde{q}(2\tilde{q} + 1)}{2A}} > 0.$$
Since $L \in (0, 1/\tilde{q}]$ and $\gamma \in (1, 2 - q)$, we have $\tilde{q} L \in (0, 1]$, $1 - (\tilde{q} L)^2 \ge 0$ (with equality if and only if $L = 1/\tilde{q}$), and $\gamma - 1 > 0$.

---

### Part (1): Domain Regularity and Exact Algebraic Identities

#### 1.1. Radius $\bar{R}(s)$ and its derivatives
For $s \in [0, L]$ and $\tau := L - s \in [0, L]$,
$$A - \frac{\tilde{q}}{2}\tau^2 = 1 + \frac{\tilde{q}}{2}(L^2 - \tau^2) = 1 + \frac{\tilde{q}}{2}s(2L - s) \ge 1 > 0,$$
with equality if and only if $s = 0$ ($\tau = L$). Hence $\bar{R}(s) := 2\sqrt{A - \frac{\tilde{q}}{2}(L - s)^2}$ belongs to $C^\infty([0, L])$ with $\bar{R}(s) \ge 2$ on $[0, L]$, $\bar{R}(0) = 2$, and $\bar{R}(L) = 2\sqrt{A} > 2$.

Differentiating $\bar{R}(s)^2 = 4A - 2\tilde{q}(L - s)^2$ once gives
$$2\bar{R}(s)\bar{R}'(s) = 4\tilde{q}(L - s) \implies \bar{R}'(s) = \frac{2\tilde{q}(L - s)}{\bar{R}(s)} \qquad \forall\, s \in [0, L].$$
Differentiating $\bar{R}(s)\bar{R}'(s) = 2\tilde{q}(L - s)$ a second time yields
$$\bar{R}'(s)^2 + \bar{R}(s)\bar{R}''(s) = -2\tilde{q} \qquad \forall\, s \in [0, L].$$
Two immediate consequences follow:
1. Subtracting $1$ from both sides gives the exact algebraic identity
   $$\bar{R}(s)\bar{R}''(s) - \bigl(1 - \bar{R}'(s)^2\bigr) = \bar{R}(s)\bar{R}''(s) + \bar{R}'(s)^2 - 1 \equiv -(2\tilde{q} + 1) < 0 \qquad \forall\, s \in [0, L].$$
2. Since $\bar{R}(s) \ge 2 > 0$ and $\tilde{q} > 0$, $\bar{R}''(s) = -\frac{2\tilde{q} + \bar{R}'(s)^2}{\bar{R}(s)} < 0$ everywhere on $[0, L]$. Thus $\bar{R}'$ is **strictly decreasing** on $[0, L]$. Since $\bar{R}'(L) = 0$ and $\bar{R}'(0) = \frac{2\tilde{q} L}{\bar{R}(0)} = \tilde{q} L \le 1$, we conclude
   $$0 = \bar{R}'(L) \le \bar{R}'(s) < \bar{R}'(0) = \tilde{q} L \le 1 \qquad \forall\, s \in (0, L],$$
   and $0 \le \bar{R}'(s) \le 1$ on $[0, L]$.

Furthermore, computing $1 - \bar{R}'(s)^2$ directly gives the cancellation-free factorization
$$\begin{aligned}
1 - \bar{R}'(s)^2 &= 1 - \frac{4\tilde{q}^2\tau^2}{\bar{R}(s)^2}
= \frac{4A - 2\tilde{q}\tau^2 - 4\tilde{q}^2\tau^2}{\bar{R}(s)^2}
= \frac{4A - 4\tilde{q}(\tilde{q} + \frac{1}{2})\tau^2}{\bar{R}(s)^2} \\
&= \frac{4A(1 - c^2\tau^2)}{\bar{R}(s)^2}
= \frac{4\bigl[1 - (\tilde{q}L)^2 + \tilde{q}(\tilde{q} + \frac{1}{2})s(2L - s)\bigr]}{\bar{R}(s)^2}.
\end{aligned}$$
Evaluating at $\tau = L$ ($s = 0$) gives $1 - c^2 L^2 = \frac{1 - (\tilde{q} L)^2}{A} \ge 0$, with equality if and only if $L = 1/\tilde{q}$. Consequently $0 \le c\tau < cL \le 1$ for all $\tau \in [0, L)$, and $cL = 1$ if and only if $L = 1/\tilde{q}$.

#### 1.2. Polar angle $F(\tau)$ and $\bar{\alpha}(s)$
For $\theta \in [0, \pi/2)$, define $G(\theta) := \frac{\theta}{\sqrt{\alpha_q}} - \arctan\bigl(\sqrt{\alpha_q}\tan\theta\bigr)$. Since $\alpha_q \in (0, 1)$, as $\theta \to (\pi/2)^-$ we have $\sqrt{\alpha_q}\tan\theta \to +\infty$, so $\arctan(\sqrt{\alpha_q}\tan\theta) \to \pi/2$. Thus $G$ has a removable singularity at $\theta = \pi/2$ and extends continuously to $[0, \pi/2]$ via $G(\pi/2) = \frac{\pi}{2}\bigl(\frac{1}{\sqrt{\alpha_q}} - 1\bigr)$. Equivalently, on all of $[0, L]$ with no singularity even at the boundary $L = 1/\tilde{q}$ (where $cL = 1$),
$$F(\tau) = \frac{\arcsin(c\tau)}{\sqrt{\alpha_q}} - \operatorname{atan2}\!\left(\sqrt{\alpha_q}\,c\tau,\; \sqrt{1 - c^2\tau^2}\right) = \frac{\arcsin(c\tau)}{\sqrt{\alpha_q}} - \arcsin\!\left(\frac{\sqrt{\alpha_q}\,c\tau}{\sqrt{1 - (1 - \alpha_q)c^2\tau^2}}\right)$$
with $F(0) = 0$ and $F \in C^0([0, L]) \cap C^\infty([0, L))$ (and $F \in C^\infty([0, L])$ whenever $L < 1/\tilde{q}$).

For $\theta \in [0, \pi/2)$, differentiating $G$ gives
$$G'(\theta) = \frac{1}{\sqrt{\alpha_q}} - \frac{\sqrt{\alpha_q}\sec^2\theta}{1 + \alpha_q\tan^2\theta} = \frac{1}{\sqrt{\alpha_q}} - \frac{\sqrt{\alpha_q}}{\cos^2\theta + \alpha_q\sin^2\theta} = \frac{(1 - \alpha_q)\cos^2\theta}{\sqrt{\alpha_q}\bigl(1 - (1 - \alpha_q)\sin^2\theta\bigr)}.$$
Substituting $\theta(\tau) = \arcsin(c\tau) \in [0, \pi/2)$ for $\tau \in [0, L)$ (where $\sin\theta = c\tau$, $\cos\theta = \sqrt{1 - c^2\tau^2} > 0$, and $\theta'(\tau) = \frac{c}{\sqrt{1 - c^2\tau^2}}$) yields
$$F'(\tau) = G'(\theta(\tau))\theta'(\tau) = \frac{c(1 - \alpha_q)}{\sqrt{\alpha_q}} \cdot \frac{\sqrt{1 - c^2\tau^2}}{1 - (1 - \alpha_q)c^2\tau^2}.$$
Using $\alpha_q = \frac{2\tilde{q}}{2\tilde{q} + 1}$, $1 - \alpha_q = \frac{1}{2\tilde{q} + 1}$, and $c^2 = \frac{\tilde{q}(2\tilde{q} + 1)}{2A}$, we simplify both factors:
$$(1 - \alpha_q)c^2 = \frac{\tilde{q}}{2A} \implies 1 - (1 - \alpha_q)c^2\tau^2 = 1 - \frac{\tilde{q}}{2A}\tau^2 = \frac{A - \frac{\tilde{q}}{2}\tau^2}{A} = \frac{\bar{R}(L - \tau)^2}{4A},$$
$$\frac{c^2(1 - \alpha_q)^2}{\alpha_q} = \frac{\tilde{q}(2\tilde{q} + 1)}{2A} \cdot \frac{1}{(2\tilde{q} + 1)^2} \cdot \frac{2\tilde{q} + 1}{2\tilde{q}} = \frac{1}{4A} \implies \frac{c(1 - \alpha_q)}{\sqrt{\alpha_q}} = \frac{1}{2\sqrt{A}}.$$
Since $2\sqrt{A}\sqrt{1 - c^2\tau^2} = \bar{R}(L - \tau)\sqrt{1 - \bar{R}'(L - \tau)^2}$ by Section 1.1, we obtain for all $\tau \in [0, L)$:
$$F'(\tau) = \frac{1}{2\sqrt{A}} \cdot \frac{\sqrt{1 - c^2\tau^2}}{\bar{R}(L - \tau)^2 / (4A)} = \frac{2\sqrt{A}\sqrt{1 - c^2\tau^2}}{\bar{R}(L - \tau)^2} = \frac{\sqrt{1 - \bar{R}'(L - \tau)^2}}{\bar{R}(L - \tau)} > 0.$$
Squaring gives the exact identity $\bigl(\frac{dF}{d\tau}\bigr)^2 \equiv \frac{1 - \bar{R}'(L - \tau)^2}{\bar{R}(L - \tau)^2}$. Moreover, $\lim_{\tau \to L^-} F'(\tau) = \frac{\sqrt{1 - (\tilde{q}L)^2}}{2} \ge 0$ exists and is finite; since $F \in C^0([0, L])$, the Mean Value Theorem gives $F \in C^1([0, L]) \cap C^\infty([0, L))$ with left-hand derivative $F'_-(L) = \frac{\sqrt{1 - (\tilde{q}L)^2}}{2} = \frac{\sqrt{1 - \bar{R}'(0)^2}}{\bar{R}(0)}$.

Consequently, $\bar{\alpha}(s) := F(L) - F(L - s)$ satisfies $\bar{\alpha} \in C^1([0, L]) \cap C^\infty((0, L])$, $\bar{\alpha}(0) = 0$, and
$$\bar{\alpha}'(s) = F'(L - s) = \frac{\sqrt{1 - \bar{R}'(s)^2}}{\bar{R}(s)} \qquad \forall\, s \in [0, L],$$
which is strictly positive everywhere on $(0, L]$ (and equals $\frac{\sqrt{1 - (\tilde{q}L)^2}}{2} \ge 0$ at $s = 0$). In particular, $\bar{\alpha}$ is strictly increasing on $[0, L]$.

#### 1.3. Unit speed, tangent angle $\Theta(s)$, Frenet frame, curvature $\kappa(s)$, and monotonicity of $\nu(s)$
The curve $\bar{z}(s) := (2 - \bar{R}(s)\cos\bar{\alpha}(s),\, \bar{R}(s)\sin\bar{\alpha}(s))$ belongs to $C^1([0, L]) \cap C^\infty((0, L])$ with $\bar{z}(0) = (0, 0)$. Differentiating with respect to $s$ and substituting $\bar{R}(s)\bar{\alpha}'(s) = \sqrt{1 - \bar{R}'(s)^2}$ yields, for all $s \in [0, L]$,
$$T_x(s) = -\bar{R}'(s)\cos\bar{\alpha}(s) + \sqrt{1 - \bar{R}'(s)^2}\sin\bar{\alpha}(s),$$
$$T_y(s) = \bar{R}'(s)\sin\bar{\alpha}(s) + \sqrt{1 - \bar{R}'(s)^2}\cos\bar{\alpha}(s).$$
Define $\psi(s) := \arcsin(\bar{R}'(s)) \in [0, \pi/2]$ and the tangent turning angle
$$\Theta(s) := \bar{\alpha}(s) - \psi(s) = \bar{\alpha}(s) - \arcsin(\bar{R}'(s)), \qquad s \in [0, L].$$
Because $\sin\psi(s) = \bar{R}'(s)$ and $\cos\psi(s) = \sqrt{1 - \bar{R}'(s)^2}$, the angle-difference formulas yield identically on $[0, L]$:
$$T(s) = \bigl(\sin\Theta(s),\; \cos\Theta(s)\bigr), \qquad N(s) := \bigl(T_y(s),\, -T_x(s)\bigr) = \bigl(\cos\Theta(s),\; -\sin\Theta(s)\bigr).$$
Hence $\|T(s)\|_2^2 = \sin^2\Theta(s) + \cos^2\Theta(s) = 1$ (unit speed on $[0, L]$), and $\{T(s), N(s)\}$ is an orthonormal basis of $\mathbb{R}^2$ for all $s \in [0, L]$, with $T, N \in C^0([0, L]) \cap C^\infty((0, L])$.

On $(0, L]$, $\bar{R}'(s) \in [0, 1)$, so $\psi, \Theta \in C^\infty((0, L])$ with
$$\Theta'(s) = \bar{\alpha}'(s) - \frac{\bar{R}''(s)}{\sqrt{1 - \bar{R}'(s)^2}} = \frac{\bigl(1 - \bar{R}'(s)^2\bigr) - \bar{R}(s)\bar{R}''(s)}{\bar{R}(s)\sqrt{1 - \bar{R}'(s)^2}} = \frac{2\tilde{q} + 1}{\bar{R}(s)\sqrt{1 - \bar{R}'(s)^2}} =: \kappa(s) > 0,$$
where we substituted $\bar{R}\bar{R}'' - (1 - \bar{R}'^2) = -(2\tilde{q} + 1)$. Differentiating $T$ and $N$ on $(0, L]$ immediately gives the Frenet equations
$$T'(s) = \Theta'(s)\bigl(\cos\Theta(s),\, -\sin\Theta(s)\bigr) = \kappa(s) N(s), \qquad N'(s) = -\kappa(s) T(s) \qquad \forall\, s \in (0, L].$$

Finally, for $\nu(s) := \frac{\bar{R}'(s)}{\bar{R}(s)\sqrt{1 - \bar{R}'(s)^2}}$ on $(0, L]$, write $r = \bar{R} \ge 2$, $p = \bar{R}' \in [0, 1)$, and $w = \sqrt{1 - p^2} > 0$, so $w' = -p p'/w$ and $r p' = -2\tilde{q} - p^2$. By the quotient rule,
$$\nu'(s) = \frac{p' r w - p\bigl(p w - r p p'/w\bigr)}{r^2 w^2} = \frac{r p'(w^2 + p^2) - p^2 w^2}{r^2 w^3} = \frac{\bar{R}(s)\bar{R}''(s) - \bar{R}'(s)^2\bigl(1 - \bar{R}'(s)^2\bigr)}{\bar{R}(s)^2\bigl(1 - \bar{R}'(s)^2\bigr)^{3/2}} = -\frac{2\tilde{q} + p^2(2 - p^2)}{r^2 w^3} < 0$$
for all $s \in (0, L]$, since $\tilde{q} > 0$ and $p \in [0, 1)$. Thus $\nu$ is strictly decreasing on $(0, L]$. This completes Part (1).

---

### Part (2): Unique First Vertical Tangent $s_{\mathrm{cut}}$

Since $\Theta \in C^0([0, L]) \cap C^\infty((0, L])$ satisfies $\Theta'(s) = \kappa(s) > 0$ on $(0, L]$, the Mean Value Theorem implies that $\Theta$ is **strictly increasing on $[0, L]$**. Its endpoint values are:
- $\Theta(0) = \bar{\alpha}(0) - \arcsin(\bar{R}'(0)) = -\arcsin(\tilde{q} L) \in [-\pi/2, 0)$ (since $0 < \tilde{q} L \le 1$);
- $\Theta(L) = \bar{\alpha}(L) - \arcsin(\bar{R}'(L)) = F(L) - 0 = \int_0^L F'(\tau)\,d\tau > 0$ (since $F \in C^1([0, L])$ with $F' > 0$ on $[0, L)$).

By the Intermediate Value Theorem and strict monotonicity of $\Theta$, there exists a **unique** $s_{\mathrm{cut}} \in (0, L)$ such that
$$\Theta(s_{\mathrm{cut}}) = 0 \iff \bar{\alpha}(s_{\mathrm{cut}}) = \psi(s_{\mathrm{cut}}) = \arcsin\!\bigl(\bar{R}'(s_{\mathrm{cut}})\bigr).$$
At $s = s_{\mathrm{cut}}$:
1. Since $s_{\mathrm{cut}} \in (0, L)$, we have $0 < \bar{R}'(s_{\mathrm{cut}}) < 1$, whence $\bar{\alpha}(s_{\mathrm{cut}}) = \arcsin(\bar{R}'(s_{\mathrm{cut}})) \in (0, \pi/2)$ and $\sin\bar{\alpha}(s_{\mathrm{cut}}) = \bar{R}'(s_{\mathrm{cut}})$.
2. $T(s_{\mathrm{cut}}) = (\sin 0, \cos 0) = (0, 1)$, so $T_x(s_{\mathrm{cut}}) = 0$ and $T_y(s_{\mathrm{cut}}) = 1$.
3. For every $s \in (0, s_{\mathrm{cut}})$, strict monotonicity of $\Theta$ gives
   $$-\frac{\pi}{2} \le \Theta(0) < \Theta(s) < \Theta(s_{\mathrm{cut}}) = 0 \implies \Theta(s) \in \left(-\frac{\pi}{2}, 0\right),$$
   and hence $T_x(s) = \sin\Theta(s) < 0$ and $T_y(s) = \cos\Theta(s) > 0$ on $(0, s_{\mathrm{cut}})$.
4. Conversely, for any $s \in (0, L)$ with $\bar{\alpha}(s) \in (0, \pi/2)$, both $\bar{\alpha}(s)$ and $\psi(s)$ lie in $(0, \pi/2)$, so $\Theta(s) = \bar{\alpha}(s) - \psi(s) \in (-\pi/2, \pi/2)$ and therefore
   $$T_x(s) = 0 \iff \sin\Theta(s) = 0 \iff \Theta(s) = 0 \iff \bar{\alpha}(s) = \psi(s) \iff \sin\bar{\alpha}(s) = \bar{R}'(s).$$
   Thus $s_{\mathrm{cut}}$ is the **unique** point in $(0, L)$ satisfying $T_x(s_{\mathrm{cut}}) = 0$ with $\bar{\alpha}(s_{\mathrm{cut}}) \in (0, \pi/2)$ (equivalently, the unique point in $(0, L)$ with $\sin\bar{\alpha}(s_{\mathrm{cut}}) = \bar{R}'(s_{\mathrm{cut}})$ and $\bar{\alpha}(s_{\mathrm{cut}}) \in (0, \pi/2)$; equivalently, the unique *first* vertical tangent in $(0, L)$, i.e. $T_x(s_{\mathrm{cut}}) = 0$ with $T_x < 0$ and $T_y > 0$ on $(0, s_{\mathrm{cut}})$).
5. Substituting $\sin\bar{\alpha}(s_{\mathrm{cut}}) = \bar{R}'(s_{\mathrm{cut}})$ into $\bar{y}(s) = \bar{R}(s)\sin\bar{\alpha}(s)$ yields
   $$\bar{y}(s_{\mathrm{cut}}) = \bar{R}(s_{\mathrm{cut}})\bar{R}'(s_{\mathrm{cut}}) = 2\tilde{q}(L - s_{\mathrm{cut}}).$$

*Scope & precision remark (global uniqueness past $s_{\mathrm{cut}}$):* Since $\Theta$ increases strictly from $\Theta(0) \in [-\pi/2, 0)$ to $\Theta(L) = F(L) \le F(1/\tilde{q}) = \frac{\pi}{2}\bigl(\alpha_q^{-1/2} - 1\bigr)$, the equation $T_x(s) = \sin\Theta(s) = 0$ has no other root on $(0, L)$ if and only if $F(L) \le \pi$ (which holds for all $L \in (0, 1/\tilde{q}]$ whenever $q \ge 1/17$). Moreover, when $F(L) \le \pi$, $g(s) := \sin\bar{\alpha}(s) - \bar{R}'(s)$ likewise has no root in $(s_{\mathrm{cut}}, L)$: on $\{\bar{\alpha} \le \pi/2\}$ it increases strictly past $0$, while at any root with $\bar{\alpha} \in (\pi/2, \pi)$ we have $g'(s) = (2\tilde{q} + 2\bar{R}'(s)^2 - 1)/\bar{R}(s)$ and $g''(s) = -4(2\tilde{q} + \bar{R}'(s)^2)\bar{R}'(s)/\bar{R}(s)^2 < 0$, which rules out both tangential touches from above and any subsequent upward crossing back to $g(L) = \sin F(L) \ge 0$. Conversely, when $q < 1/17$ and $F(L) > \pi$ (e.g. $q = 0.05$, $L = 1/\tilde{q} = 19$, where $F(L) \approx 3.5192 > \pi$), both $T_x(s) = 0$ (at $\Theta(s) = \pi$, with $\bar{\alpha} > \pi$ and $\sin\bar{\alpha} = -\bar{R}' < 0$) and $\sin\bar{\alpha}(s) = \bar{R}'(s)$ (with $\bar{\alpha} \in (\pi/2, \pi)$ and $T_x > 0$) acquire distinct additional roots strictly past $s_{\mathrm{cut}}$. Hence $s_{\mathrm{cut}}$ is unambiguously characterized for **all** $q \in (0, 1)$ and $L \in (0, 1/\tilde{q}]$ by $\Theta(s_{\mathrm{cut}}) = 0$ (equivalently $T_x(s_{\mathrm{cut}}) = 0$ with $\bar{\alpha}(s_{\mathrm{cut}}) \in (0, \pi/2)$, or $T_x(s_{\mathrm{cut}}) = 0$ with $T_x < 0, T_y > 0$ on $(0, s_{\mathrm{cut}})$), and all of Part (3) takes place strictly on $[0, s_{\mathrm{cut}}]$.

---

### Part (3): Well-Posed Two-Branch Exact Objective $E_{\mathrm{exact}}(\gamma, q, L)$ and Strict Pre-Cut Ordering

Set $x_1 := (1 - \gamma, 0)$, and define on $[0, L]$:
$$p(u) := \langle \bar{z}(u) - x_1,\; T(u) \rangle, \qquad \chi(u) := \langle \bar{z}(u) - x_1,\; N(u) \rangle.$$
Since $\bar{z}, T, N \in C^0([0, L]) \cap C^\infty((0, L])$, both $p$ and $\chi$ belong to $C^0([0, L]) \cap C^\infty((0, L])$, and by orthonormality of $\{T(u), N(u)\}$, $\|\bar{z}(u) - x_1\|_2^2 = p(u)^2 + \chi(u)^2$. Differentiating on $(0, L]$ using $\bar{z}' = T$, $T' = \kappa N$, and $N' = -\kappa T$ yields the exact coupled Frenet ODE:
$$p'(u) = \langle T(u), T(u) \rangle + \langle \bar{z}(u) - x_1, \kappa(u) N(u) \rangle = 1 + \kappa(u)\chi(u),$$
$$\chi'(u) = \langle T(u), N(u) \rangle + \langle \bar{z}(u) - x_1, -\kappa(u) T(u) \rangle = -\kappa(u) p(u).$$
At $u = 0$, $\bar{z}(0) - x_1 = (\gamma - 1, 0)$ (with $\gamma - 1 > 0$), $T(0) = (-\tilde{q} L, \sqrt{1 - (\tilde{q}L)^2})$, and $N(0) = (\sqrt{1 - (\tilde{q}L)^2}, \tilde{q} L)$, so
$$p(0) = -(\gamma - 1)\tilde{q} L < 0, \qquad \chi(0) = (\gamma - 1)\sqrt{1 - (\tilde{q} L)^2} \ge 0,$$
with $\chi(0) > 0$ for all $L \in (0, 1/\tilde{q})$ and $\chi(0) = 0$ at the exact boundary $L = 1/\tilde{q}$.

#### 3.1. Root structure of $\chi$ on $[0, s_{\mathrm{cut}}]$
Since $p \in C^0([0, L])$ and $p(0) < 0$, there exists $\delta \in (0, s_{\mathrm{cut}})$ such that $p(u) < 0$ for all $u \in [0, \delta]$. Then on $(0, \delta]$, $\chi'(u) = -\kappa(u) p(u) > 0$, so by the Mean Value Theorem $\chi$ is strictly increasing on $[0, \delta]$ and hence
$$\chi(u) > \chi(0) \ge 0 \qquad \forall\, u \in (0, \delta].$$
*(Boundary precision at $L = 1/\tilde{q}$: for $L \in (0, 1/\tilde{q})$, $\chi(0) > 0$ so $\chi > 0$ on $[0, \delta]$; at $L = 1/\tilde{q}$, $\chi(0) = 0$ is a boundary zero where $p(0) = -(\gamma - 1) < 0$, while $\chi > 0$ on $(0, \delta]$.)*

Now suppose the interior root set $Z := \{u \in (0, s_{\mathrm{cut}}] : \chi(u) = 0\}$ is nonempty. Since $\chi > 0$ on $(0, \delta]$, $Z \subset (\delta, s_{\mathrm{cut}}]$ is compact and nonempty, so $u_d := \min Z \in (\delta, s_{\mathrm{cut}}]$ exists, with $\chi(u) > 0$ for all $u \in (0, u_d)$ (and on $[0, u_d)$ when $L < 1/\tilde{q}$) and $\chi(u_d) = 0$.

- **Proof that $p(u_d) = R_d > 0$:** On $(0, u_d)$, $p'(u) = 1 + \kappa(u)\chi(u) > 1 > 0$, so by the Mean Value Theorem $p$ is strictly increasing on $[0, u_d]$. If $p(u_d) \le 0$, then $p(u) < 0$ on $(0, u_d)$, whence $\chi'(u) = -\kappa(u) p(u) > 0$ on $(0, u_d)$, giving by the Mean Value Theorem $\chi(u_d) > \chi(0) \ge 0$, contradicting $\chi(u_d) = 0$. Thus $p(u_d) > 0$. Since $\{T(u_d), N(u_d)\}$ is orthonormal and $\chi(u_d) = 0$,
  $$\bar{z}(u_d) - x_1 = p(u_d)\, T(u_d), \qquad p(u_d) = \langle \bar{z}(u_d) - x_1, T(u_d) \rangle = \|\bar{z}(u_d) - x_1\|_2 =: R_d > 0.$$
- **Proof that $\chi(u) < 0$ for all $u \in (u_d, s_{\mathrm{cut}}]$ (uniqueness of $u_d$):** Suppose $u_d < s_{\mathrm{cut}}$ and take any $u \in (u_d, s_{\mathrm{cut}}]$. By Part (2), $T_x(u_d) < 0$, so $\bar{x}(u_d) - (1 - \gamma) = R_d T_x(u_d) < 0$. Since $\bar{x}' = T_x < 0$ on $(0, s_{\mathrm{cut}})$, $\bar{x}(u) - (1 - \gamma) < \bar{x}(u_d) - (1 - \gamma) < 0$, while $T_x(u) \le 0$, $T_y(u) > 0$, and $\bar{y}(u) = \bar{R}(u)\sin\bar{\alpha}(u) > 0$ on $(u_d, s_{\mathrm{cut}}]$. Hence
  $$p(u) = \bigl(\bar{x}(u) - (1 - \gamma)\bigr)T_x(u) + \bar{y}(u) T_y(u) > 0 \implies \chi'(u) = -\kappa(u) p(u) < 0 \qquad \forall\, u \in (u_d, s_{\mathrm{cut}}],$$
  so $\chi$ is strictly decreasing on $[u_d, s_{\mathrm{cut}}]$ and therefore $\chi(u) < \chi(u_d) = 0$ for all $u \in (u_d, s_{\mathrm{cut}}]$. *(Equivalently, $\chi(u) = R_d \sin(\Theta(u_d) - \Theta(u)) + \int_{u_d}^u \sin(\Theta(t) - \Theta(u))\,dt < 0$ directly from $\Theta(t) - \Theta(u) \in (-\pi/2, 0)$.)* Thus $Z = \{u_d\}$, so $\chi$ has at most one root $u_d \in (0, s_{\mathrm{cut}}]$.

Notice also that if $u_d = s_{\mathrm{cut}}$, then since $T(s_{\mathrm{cut}}) = (0, 1)$ and $x_{1, y} = 0$, we automatically have
$$R_d = p(s_{\mathrm{cut}}) = \bar{y}(s_{\mathrm{cut}}) = 2\tilde{q}(L - s_{\mathrm{cut}}) > \tilde{q}(L - s_{\mathrm{cut}}) > 0.$$

#### 3.2. Well-posedness of the two complementary regimes and strict pre-cut ordering
The condition "$u_d \in (0, s_{\mathrm{cut}})$ exists and $R_d \le \tilde{q}(L - u_d)$" partitions all admissible $(q, \gamma, L)$ into two mutually exclusive and exhaustive cases:

**Case 1: Regime 2 (Detachment / Tangent Ray).**
Suppose $u_d \in (0, s_{\mathrm{cut}})$ exists and $R_d \le \tilde{q}(L - u_d)$. Set $u_0 := u_d > 0$ and
$$s^* := \frac{\tilde{q} L + u_d - R_d}{1 + \tilde{q}}.$$
Then:
1. $s^* \in [u_d, L)$, because
   $$s^* - u_d = \frac{\tilde{q}(L - u_d) - R_d}{1 + \tilde{q}} \ge 0, \qquad L - s^* = \frac{R_d + L - u_d}{1 + \tilde{q}} > 0.$$
2. Exact objective identity: using $\frac{1}{1 + \tilde{q}} = 1 - q$ and $\frac{\tilde{q}}{1 + \tilde{q}} = q$, we have $L - s^* = (1 - q)(R_d + L - u_d)$ and $R_d + s^* - u_d = \tilde{q}(L - s^*) = q(R_d + L - u_d)$, whence
   $$\frac{\tilde{q}}{2}(L - s^*)^2 + \frac{1}{2}(R_d + s^* - u_d)^2 = \frac{1}{2}\left[\frac{q}{1 - q}(1 - q)^2 + q^2\right](R_d + L - u_d)^2 = \frac{q}{2}(R_d + L - u_d)^2 =: E_{\mathrm{exact}}(\gamma, q, L).$$
3. Strict pre-cut inequality $s^* < s_{\mathrm{cut}}$: suppose for contradiction that $s^* \ge s_{\mathrm{cut}}$. Since $R_d + (s^* - u_d) = \tilde{q}(L - s^*)$, it follows that
   $$R_d + (s_{\mathrm{cut}} - u_d) \le R_d + (s^* - u_d) = \tilde{q}(L - s^*) \le \tilde{q}(L - s_{\mathrm{cut}}).$$
   On the other hand, on $(u_d, s_{\mathrm{cut}}) \subset (0, s_{\mathrm{cut}})$ we have $T_x(t) < 0$ and thus $T_y(t) = \sqrt{1 - T_x(t)^2} < 1$ strictly. Since $u_d < s_{\mathrm{cut}}$ and $\bar{y} \in C^1([0, L])$,
   $$\bar{y}(s_{\mathrm{cut}}) - \bar{y}(u_d) = \int_{u_d}^{s_{\mathrm{cut}}} T_y(t)\,dt < s_{\mathrm{cut}} - u_d.$$
   Moreover, since $x_1 = (1 - \gamma, 0)$ has zero $y$-coordinate, $\bar{y}(u_d) = |\bar{y}(u_d) - x_{1, y}| \le \|\bar{z}(u_d) - x_1\|_2 = R_d$. Combining with Part (2) gives
   $$2\tilde{q}(L - s_{\mathrm{cut}}) = \bar{y}(s_{\mathrm{cut}}) < \bar{y}(u_d) + (s_{\mathrm{cut}} - u_d) \le R_d + (s_{\mathrm{cut}} - u_d) \le \tilde{q}(L - s_{\mathrm{cut}}),$$
   contradicting $\tilde{q}(L - s_{\mathrm{cut}}) > 0$. Therefore $0 < u_0 = u_d \le s^* < s_{\mathrm{cut}} < L$.

**Case 2: Regime 1 (Pure Sphere).**
Otherwise (either $u_d$ does not exist, or $u_d = s_{\mathrm{cut}}$, or $u_d \in (0, s_{\mathrm{cut}})$ exists with $R_d > \tilde{q}(L - u_d)$), set $u_{\max} := \min(u_d, s_{\mathrm{cut}})$ when $u_d$ exists and $u_{\max} := s_{\mathrm{cut}}$ when $u_d$ does not exist. Then $u_{\max} \in (0, s_{\mathrm{cut}}]$ and $\chi(s) > 0$ for all $s \in (0, u_{\max})$.

The objective $h(s) := \frac{\tilde{q}}{2}(L - s)^2 + \frac{1}{2}\|\bar{z}(s) - x_1\|_2^2$ belongs to $C^1([0, L]) \cap C^\infty((0, L])$ with derivative
$$h'(s) = -\tilde{q}(L - s) + \langle \bar{z}(s) - x_1, T(s) \rangle = -\tilde{q}(L - s) + p(s) \in C^0([0, u_{\max}]) \cap C^\infty((0, u_{\max}]).$$
On $(0, u_{\max})$, differentiating again using $p' = 1 + \kappa\chi$, $\kappa > 0$, and $\chi > 0$ yields
$$h''(s) = \tilde{q} + p'(s) = 1 + \tilde{q} + \kappa(s)\chi(s) > 1 + \tilde{q} > 0.$$
By the Mean Value Theorem, $h'$ is **strictly increasing on $[0, u_{\max}]$**. Checking its endpoint signs:
- At $s = 0$: $h'(0) = -\tilde{q} L + p(0) = -\tilde{q} L - (\gamma - 1)\tilde{q} L = -\gamma \tilde{q} L < 0$.
- At $s = u_{\max}$:
  - If $u_d \in (0, s_{\mathrm{cut}})$ exists, failure of Regime 2 gives $R_d > \tilde{q}(L - u_d)$, so $h'(u_{\max}) = h'(u_d) = R_d - \tilde{q}(L - u_d) > 0$.
  - If $u_d$ does not exist or $u_d = s_{\mathrm{cut}}$, then $u_{\max} = s_{\mathrm{cut}}$; since $T(s_{\mathrm{cut}}) = (0, 1)$ and $x_{1, y} = 0$, $p(s_{\mathrm{cut}}) = \bar{y}(s_{\mathrm{cut}}) = 2\tilde{q}(L - s_{\mathrm{cut}})$, whence $h'(u_{\max}) = h'(s_{\mathrm{cut}}) = -\tilde{q}(L - s_{\mathrm{cut}}) + 2\tilde{q}(L - s_{\mathrm{cut}}) = \tilde{q}(L - s_{\mathrm{cut}}) > 0$.

By the Intermediate Value Theorem and strict monotonicity of $h'$ on $[0, u_{\max}]$, $h'$ has a **unique** root $s^* \in (0, u_{\max}) = (0, \min(u_d, s_{\mathrm{cut}}))$. Setting $u_0 := s^*$ and $E_{\mathrm{exact}}(\gamma, q, L) := h(s^*)$ gives $0 < u_0 = s^* < u_{\max} \le s_{\mathrm{cut}} < L$.

*(Interface continuity: along $R_d = \tilde{q}(L - u_d)$, both regimes coincide with $u_0 = s^* = u_d$ and $E_{\mathrm{exact}} = \frac{\tilde{q}(1 + \tilde{q})}{2}(L - u_d)^2 = \frac{q}{2}(R_d + L - u_d)^2$.)*

#### 3.3. Consequences of strict pre-cut ordering
In both regimes, $0 < u_0 \le s^* < s_{\mathrm{cut}} < L$ holds unconditionally. Since $\bar{\alpha}$ is strictly increasing on $[0, L]$ with $\bar{\alpha}(0) = 0$ and $\bar{\alpha}(s_{\mathrm{cut}}) \in (0, \pi/2)$, we have $\bar{\alpha}(s^*) \in (0, \pi/2)$. Since $(0, s^*] \subset (0, s_{\mathrm{cut}})$, Part (2) yields $\Theta(s) \in (-\pi/2, 0)$ for all $s \in (0, s^*]$, and therefore
$$T_x(s) = \sin\Theta(s) < 0, \qquad T_y(s) = \cos\Theta(s) > 0, \qquad N_x(s) = T_y(s) > 0 \qquad \forall\, s \in (0, s^*]. \qquad \square$$

---

## L3: All-Dimension Involute Reachability Upper Bound

**Statement**: For every q in (0, 1), gamma in (1, 2 - q), and L in (0, 1/qt], let u_0, s*, E_exact(gamma, q, L) be as in L2, and let w: [0, L] -> R x [0, +inf) be any 1-Lipschitz curve with w(0) = (0, 0) and ||w(s) - 2*e_1||_2 >= R_bar(s) for all s in [0, L]. (1) Polar-IBP Containment in Involute Exterior Omega: Writing w(s) = (2 - r(s)*cos(alpha(s)), r(s)*sin(alpha(s))) with alpha(0) = 0, the concave linearization alpha'(s) <= sqrt(1 - r'(s)^2)/R_bar(s) <= alpha_bar'(s) - nu(s)*(r'(s) - R_bar'(s)) a.e. and integration by parts on [delta, t] (letting delta -> 0+, justified even when R_bar'(0) = 1 since 0 <= r(delta) - R_bar(delta) = O(delta^2) while nu(delta) = O(delta^(-1/2))) prove alpha(t) <= alpha_bar(t) - nu(t)*(r(t) - R_bar(t)) <= alpha_bar(t) for all t in [0, s*]. Because R_bar and alpha_bar are strictly increasing and alpha_bar(s*) < pi/2, w(t) lies for all t in [0, s*] inside the closed involute-exterior domain Omega := Omega_I U Omega_II, where Omega_I := {lambda*(cos theta, sin theta) : lambda >= 0, theta in [theta_0, pi]} (T(0) = (cos theta_0, sin theta_0)) and Omega_II := {Phi(u, lambda) := z_bar(u) + lambda*T(u) : u in [0, s*], lambda >= 0} (globally diffeomorphically foliated on (0, s*) x (0, +inf) since kappa > 0 and tangent angle turns by < pi/2). (2) Eikonal Arrival-Time Bound via Leftward eps-Shift: Define T_arr(p) := ||p||_2 on Omega_I and T_arr(Phi(u, lambda)) := u + lambda on Omega_II. Then T_arr is continuous on Omega and C^1 on int(Omega) with grad T_arr(Phi(u, lambda)) = T(u), so ||grad T_arr(p)||_2 === 1 identically on int(Omega). Because T_x < 0 on (0, s*], for every eps > 0 the leftward-shifted curve w_eps(t) := w(t) - eps*e_1 stays in a compact subset of int(Omega) with ||w_eps'||_2 <= 1, giving T_arr(w_eps(s*)) <= T_arr(-eps*e_1) + s* = eps + s*; letting eps -> 0+ yields T_arr(w(s*)) <= s*, i.e., w(s*) in S(s*) := {p in Omega : T_arr(p) <= s* and ||p - 2*e_1||_2 >= R_bar(s*)}. (3) Boundary Maximization and All-d Upper Bound: By convexity of p -> ||p - x_1||_2^2, its maximum on compact S(s*) is attained on the four arcs of partial S(s*): the obstacle circle arc {r = R_bar(s*), alpha in [0, alpha_bar(s*)]} (maximized at z_bar(s*)), the x-axis segment [-s*, 2 - R_bar(s*)] x {0} (maximized at endpoints), the circular cap {||p||_2 = s*, theta in [theta_0, pi]} (maximized at s*T(0)), and the involute front p(u) = z_bar(u) + (s* - u)*T(u) (u in [0, s*]), where d/du ||p(u) - x_1||_2^2 = 2*(s* - u)*kappa(u)*chi(u) is >= 0 on [0, u_0] and <= 0 on [u_0, s*], hence uniquely maximized at u = u_0 with value R_targ(s*) := ||z_bar(u_0) - x_1||_2 + (s* - u_0). Thus f(x_1) <= (qt/2)*(L - s*)^2 + (1/2)*||w(s*) - x_1||_2^2 <= (qt/2)*(L - s*)^2 + (1/2)*R_targ(s*)^2 = E_exact(gamma, q, L). Consequently, for ALL d >= 1, ALL f in F_q^{PL}(R^d), and ALL x_0 in R^d with f(x_0) > 0, f(x_0 - gamma*grad f(x_0))/f(x_0) <= Phi(gamma, q) := sup_{L in [0, 1/qt]} E_exact(gamma, q, L) / (1/2 + (qt/2)*L^2).

**Strategy**: Candidate B (Analytic / Spectral / Dual) enhanced with explicit normalization from Candidate A and three minor polish fixes verified in our blind adversarial audit: (1) non-circular E'(s_vert) >= qt*(L - s_vert) proof from Candidate B (replacing Candidate A's circular Step-3 reference and mismatched E'(s_vert) expression when chi > 0 on (0, s_vert]); (2) radial fixed-angle extension of the witness curve w_alpha on [s*, L] in Step 3.1 so w_{alpha,2} >= 0 holds on all of [0, L] even when alpha_bar(L) > pi (which occurs for small q, e.g., alpha_bar(L) = 9.59 at q = 0.01, L = 1/qt); and (3) explicit verification that u > u_max(y) has no Phi-preimage, int(Omega_II) = Phi((0, s*) x (0, +inf)), and none of the four boundary arcs enters int(S(s*)). Remote 6-suite adversarial script scripts/attack_L3_c1_r1.py passed completely (exit code 0, 38.4s): 225 extreme 45-dps corners (0 failures), 80-dps C^1 seam gradient verification across R_+, R_-, and L_- incl. exact L = 1/qt (max dir deriv err 7.61e-30, grad norm err 0.0), continuous-time DOP853 optimal-control & 3D adversarial attacks (max IBP viol -2.27e-3, max Omega viol 0.0, max T_arr viol 1.33e-15, max dist viol 0.0), exhaustive S(s*) boundary/interior audit (max excess 5.55e-17), and L -> 0+ limit verification.

# Proof of Lemma L3 (All-Dimension Involute Reachability Upper Bound)

Fix $q \in (0, 1)$, $\tilde{q} := \frac{q}{1 - q} > 0$, $\gamma \in (1, 2 - q)$, and $L \in (0, 1/\tilde{q}]$. Following **Lemma L2**, define
$$A := 1 + \frac{\tilde{q}}{2} L^2 > 1, \qquad \alpha_q := \frac{2q}{1 + q} = \frac{2\tilde{q}}{2\tilde{q} + 1} \in (0, 1), \qquad c := \sqrt{\frac{\tilde{q}(\tilde{q} + \tfrac{1}{2})}{A}} > 0,$$
and for $s \in [0, L]$ with $\tau := L - s \in [0, L]$,
$$\bar{R}(s) := 2\sqrt{A - \frac{\tilde{q}}{2}\tau^2}, \qquad F(\tau) := \frac{\arcsin(c\tau)}{\sqrt{\alpha_q}} - \arctan\!\left(\frac{\sqrt{\alpha_q}\, c\tau}{\sqrt{1 - c^2\tau^2}}\right)$$
(with the continuous endpoint value $F(1/c) := \frac{\pi}{2\sqrt{\alpha_q}} - \frac{\pi}{2}$ when $L = 1/\tilde{q}$, where $cL = 1$),
$$\bar{\alpha}(s) := F(L) - F(L - s), \qquad \bar{z}(s) := \big(2 - \bar{R}(s)\cos\bar{\alpha}(s),\; \bar{R}(s)\sin\bar{\alpha}(s)\big), \qquad x_1 := (1 - \gamma, 0).$$

---

## 0. Preliminaries on the Verified L2 Obstacle Geometry

We summarize and self-containedly confirm the differential identities of $\bar{R}$, $\bar{\alpha}$, $\bar{z}$, $u_0$, and $s^*$ from **Lemma L2**:

1. **Radial obstacle function $\bar{R}$**: Differentiating $\bar{R}(s)^2 = 4A - 2\tilde{q}\tau^2$ ($\tau = L - s$, $\frac{d\tau}{ds} = -1$) on $[0, L]$ gives
   $$\bar{R}(0) = 2, \qquad \bar{R}'(s) = \frac{\tilde{q}\tau}{\sqrt{A - \frac{\tilde{q}}{2}\tau^2}} = \frac{2\tilde{q}\tau}{\bar{R}(s)}, \qquad \bar{R}(s)\bar{R}'(s) = 2\tilde{q}(L - s),$$
   $$\bar{R}''(s) = -\frac{\tilde{q} A}{\big(A - \frac{\tilde{q}}{2}\tau^2\big)^{3/2}} < 0.$$
   Thus $\bar{R} \in C^\infty([0, L])$ is strictly increasing and strictly concave, with $\bar{R}'(0) = \tilde{q} L \in (0, 1]$, $\bar{R}'(L) = 0$, and $\bar{R}'(s) \in (0, 1)$ strictly for all $s \in (0, L)$. Moreover,
   $$1 - \bar{R}'(s)^2 = \frac{A - \tilde{q}(\tilde{q} + \frac{1}{2})\tau^2}{A - \frac{\tilde{q}}{2}\tau^2} = \frac{A(1 - c^2\tau^2)}{A - \frac{\tilde{q}}{2}\tau^2},$$
   with $1 - c^2 L^2 = \frac{1 - \tilde{q}^2 L^2}{A} \ge 0$ (equality iff $L = 1/\tilde{q}$) and $1 - c^2\tau^2 > 0$ for all $s \in (0, L]$.

2. **Angular curve $\bar{\alpha}$ and Frenet frame $(T, N)$**: Using $1 - \alpha_q = \frac{1}{2\tilde{q} + 1}$, $(1 - \alpha_q)c^2 = \frac{\tilde{q}}{2A}$, and $\frac{c(1 - \alpha_q)}{\sqrt{\alpha_q}} = \frac{1}{2\sqrt{A}}$, differentiating $F(\tau)$ yields
   $$\bar{\alpha}'(s) = F'(\tau) = \frac{\sqrt{A}\sqrt{1 - c^2\tau^2}}{2\big(A - \frac{\tilde{q}}{2}\tau^2\big)} = \frac{\sqrt{1 - \bar{R}'(s)^2}}{\bar{R}(s)} > 0 \qquad \forall\, s \in (0, L].$$
   Hence $\bar{\alpha} \in C([0, L]) \cap C^\infty((0, L])$ is strictly increasing with $\bar{\alpha}(0) = 0$. Setting $\psi(s) := \arccos(\bar{R}'(s)) \in [0, \frac{\pi}{2}]$ (so $\cos\psi(s) = \bar{R}'(s)$ and $\sin\psi(s) = \sqrt{1 - \bar{R}'(s)^2} = \bar{R}(s)\bar{\alpha}'(s)$), the unit tangent $T(s) := \bar{z}'(s)$ satisfies
   $$T_x(s) = -\bar{R}'(s)\cos\bar{\alpha}(s) + \sqrt{1 - \bar{R}'(s)^2}\sin\bar{\alpha}(s) = -\cos\big(\psi(s) + \bar{\alpha}(s)\big) = \cos\theta(s),$$
   $$T_y(s) = \bar{R}'(s)\sin\bar{\alpha}(s) + \sqrt{1 - \bar{R}'(s)^2}\cos\bar{\alpha}(s) = \sin\big(\psi(s) + \bar{\alpha}(s)\big) = \sin\theta(s),$$
   where the tangent angle is
   $$\theta(s) := \pi - \arccos\big(\bar{R}'(s)\big) - \bar{\alpha}(s) = \frac{\pi}{2} + \arcsin\big(\bar{R}'(s)\big) - \bar{\alpha}(s).$$
   At $s = 0$, $\theta_0 := \theta(0) = \frac{\pi}{2} + \arcsin(\tilde{q} L) \in (\frac{\pi}{2}, \pi]$ (with $\theta_0 = \pi \iff L = 1/\tilde{q}$) and $T(0) = (-\tilde{q} L, \sqrt{1 - \tilde{q}^2 L^2})$. Differentiating $\theta(s)$ on $(0, L)$ gives
   $$\theta'(s) = \frac{\bar{R}(s)\bar{R}''(s) - (1 - \bar{R}'(s)^2)}{\bar{R}(s)\sqrt{1 - \bar{R}'(s)^2}} = -\frac{2\tilde{q} + 1}{2\sqrt{A}\sqrt{1 - c^2\tau^2}} = -\frac{c}{\sqrt{\alpha_q}\sqrt{1 - c^2\tau^2}} =: -\kappa(s) < 0,$$
   which extends continuously to $s = L$ as $\kappa(L) = \frac{c}{\sqrt{\alpha_q}} > 0$. Integrating from $L$ (where $\bar{R}'(L) = 0 \implies \theta(L) = \frac{\pi}{2} - F(L)$) gives $\theta(s) = \frac{\pi}{2} - F(L) + \frac{\arcsin(c\tau)}{\sqrt{\alpha_q}} \in C([0, L]) \cap C^\infty((0, L])$. With the unit normal $N(s) := (\sin\theta(s), -\cos\theta(s))$, the Frenet equations on $(0, L]$ are
   $$T'(s) = \kappa(s) N(s), \qquad N'(s) = -\kappa(s) T(s), \qquad \det[N(s), T(s)] = \sin^2\theta(s) + \cos^2\theta(s) = +1.$$

3. **Vertical-tangent time $s_{\mathrm{vert}}$ and sign structure on $[0, s^*]$**: Since $\theta$ is continuous and strictly decreasing on $[0, L]$ with $\theta(0) = \theta_0 > \frac{\pi}{2}$ and $\theta(L) = \frac{\pi}{2} - F(L) < \frac{\pi}{2}$, there is a unique $s_{\mathrm{vert}} \in (0, L)$ with $\theta(s_{\mathrm{vert}}) = \frac{\pi}{2}$. At $s = s_{\mathrm{vert}}$,
   $$\frac{\pi}{2} = \frac{\pi}{2} + \arcsin\big(\bar{R}'(s_{\mathrm{vert}})\big) - \bar{\alpha}(s_{\mathrm{vert}}) \implies \bar{\alpha}(s_{\mathrm{vert}}) = \arcsin\big(\bar{R}'(s_{\mathrm{vert}})\big) \in \big(0, \tfrac{\pi}{2}\big),$$
   whence
   $$\bar{z}_y(s_{\mathrm{vert}}) = \bar{R}(s_{\mathrm{vert}})\sin\bar{\alpha}(s_{\mathrm{vert}}) = \bar{R}(s_{\mathrm{vert}})\bar{R}'(s_{\mathrm{vert}}) = 2\tilde{q}(L - s_{\mathrm{vert}}).$$
   Set $\chi(u) := \langle \bar{z}(u) - x_1, N(u) \rangle$ and $\xi(u) := \langle \bar{z}(u) - x_1, T(u) \rangle$, which are continuous on $[0, L]$, $C^\infty$ on $(0, L]$, and satisfy on $(0, L]$:
   $$\chi'(u) = -\kappa(u)\xi(u), \qquad \xi'(u) = 1 + \kappa(u)\chi(u), \qquad \bar{z}_y(u) = \xi(u)\sin\theta(u) - \chi(u)\cos\theta(u).$$
   For all $u \in (0, s_{\mathrm{vert}}]$, $\theta(u) \in [\frac{\pi}{2}, \pi)$ (so $\sin\theta(u) > 0$, $\cos\theta(u) \le 0$) and $\bar{z}_y'(u) = \sin\theta(u) > 0$, so $\bar{z}_y(u) > 0$. Thus at any $u \in (0, s_{\mathrm{vert}}]$ with $\chi(u) \le 0$,
   $$\xi(u) = \frac{\bar{z}_y(u) + \chi(u)\cos\theta(u)}{\sin\theta(u)} \ge \frac{\bar{z}_y(u)}{\sin\theta(u)} > 0 \implies \chi'(u) = -\kappa(u)\xi(u) < 0.$$
   At $u = 0$, $\chi(0) = (\gamma - 1)\sin\theta_0 \ge 0$ and $\xi(0) = -(\gamma - 1)\tilde{q} L < 0$, so by continuity of $\xi$ there exists $\delta_0 > 0$ such that $\chi'(u) = -\kappa(u)\xi(u) > 0$ on $(0, \delta_0]$; by the Mean Value Theorem on $[\epsilon, u]$ and continuity of $\chi$ at $0$, $\chi(u) > \chi(0) \ge 0$ on $(0, \delta_0]$. Consequently $\chi$ has at most one zero on $(0, s_{\mathrm{vert}}]$. If a zero $u_{\mathrm{crit}} \in (0, s_{\mathrm{vert}}]$ exists, then $\chi > 0$ on $(0, u_{\mathrm{crit}})$, $\chi < 0$ on $(u_{\mathrm{crit}}, s_{\mathrm{vert}}]$, $\xi(u_{\mathrm{crit}}) = \|\bar{z}(u_{\mathrm{crit}}) - x_1\|_2 > 0$, and $\xi'(u) = 1 + \kappa(u)\chi(u) < 1$ on $(u_{\mathrm{crit}}, s_{\mathrm{vert}}]$, so
   $$\xi(s_{\mathrm{vert}}) < \|\bar{z}(u_{\mathrm{crit}}) - x_1\|_2 + (s_{\mathrm{vert}} - u_{\mathrm{crit}}).$$
   (If $\chi > 0$ on $(0, s_{\mathrm{vert}}]$, set $u_{\mathrm{crit}} := s_{\mathrm{vert}}$.) Defining $H(s) := \|\bar{z}(s) - x_1\|_2$ for $s \in [0, u_{\mathrm{crit}}]$ and $H(s) := \|\bar{z}(u_{\mathrm{crit}}) - x_1\|_2 + (s - u_{\mathrm{crit}})$ for $s \in [u_{\mathrm{crit}}, s_{\mathrm{vert}}]$, the energy $E(s) := \frac{\tilde{q}}{2}(L - s)^2 + \frac{1}{2}H(s)^2$ is $C^1$ on $[0, s_{\mathrm{vert}}]$ with
   $$E'(s) = \begin{cases} -\tilde{q}(L - s) + \xi(s), & s \in [0, u_{\mathrm{crit}}], \\ -\tilde{q}(L - s) + H(s), & s \in [u_{\mathrm{crit}}, s_{\mathrm{vert}}], \end{cases}$$
   and strictly convex on $[0, s_{\mathrm{vert}}]$ ($E'' = \tilde{q} + 1 + \kappa\chi > 0$ on $(0, u_{\mathrm{crit}})$ and $E'' = \tilde{q} + 1 > 0$ on $(u_{\mathrm{crit}}, s_{\mathrm{vert}}]$). Moreover, $E'(0) = -\tilde{q} L + \xi(0) = -\gamma \tilde{q} L < 0$, while at $s = s_{\mathrm{vert}}$, using $H(s_{\mathrm{vert}}) > \xi(s_{\mathrm{vert}})$ when $u_{\mathrm{crit}} < s_{\mathrm{vert}}$ (and $E'(s_{\mathrm{vert}}) = -\tilde{q}(L - s_{\mathrm{vert}}) + \xi(s_{\mathrm{vert}})$ when $u_{\mathrm{crit}} = s_{\mathrm{vert}}$),
   $$E'(s_{\mathrm{vert}}) \ge -\tilde{q}(L - s_{\mathrm{vert}}) + \xi(s_{\mathrm{vert}}) = -\tilde{q}(L - s_{\mathrm{vert}}) + \bar{z}_y(s_{\mathrm{vert}}) = +\tilde{q}(L - s_{\mathrm{vert}}) > 0.$$
   Hence the unique critical time $s^*$ of **Lemma L2** satisfies $0 < s^* < s_{\mathrm{vert}} < L$, and $u_0 := \min(u_{\mathrm{crit}}, s^*) \in (0, s^*]$ satisfies:
   - $\theta(s) \in [\theta(s^*), \theta_0] \subset (\frac{\pi}{2}, \pi]$ for all $s \in [0, s^*]$, so $T_x(s) = \cos\theta(s) < 0$ on $[0, s^*]$, $T_y(s) = \sin\theta(s) > 0$ on $(0, s^*]$, and the tangent angle turns by strictly less than $\frac{\pi}{2}$: $\theta_0 - \theta(s^*) < \pi - \frac{\pi}{2} = \frac{\pi}{2}$;
   - $\bar{\alpha}(s^*) < \bar{\alpha}(s_{\mathrm{vert}}) < \frac{\pi}{2}$;
   - $\chi(u) > 0$ on $(0, u_0)$, $\chi(u) < 0$ on $(u_0, s^*]$, and whenever $u_0 < s^*$ we have $\chi(u_0) = 0$ and $\xi(u_0) = \|\bar{z}(u_0) - x_1\|_2 > 0$.

---

## 1. Proof of Part (1): Polar-IBP Containment in the Involute Exterior $\Omega$

Let $w = (w_1, w_2) : [0, L] \to \mathbb{R} \times [0, +\infty)$ be any $1$-Lipschitz curve with $w(0) = (0, 0)$ and $\|w(s) - 2e_1\|_2 \ge \bar{R}(s)$ for all $s \in [0, L]$.

### Step 1.1: Polar representation and Lipschitz regularity
Define $r(s) := \|w(s) - 2e_1\|_2$ on $[0, L]$. By the reverse triangle inequality, $|r(s_1) - r(s_2)| \le \|w(s_1) - w(s_2)\|_2 \le |s_1 - s_2|$, so $r$ is $1$-Lipschitz on $[0, L]$ with $r(0) = 2 = \bar{R}(0)$ and $r(s) \ge \bar{R}(s) \ge 2$ for all $s \in [0, L]$.

Since $w_2(s) \ge 0$ and $r(s) \ge 2 > 0$, there is a unique angle $\alpha(s) \in [0, \pi]$ determined by
$$w(s) = \big(2 - r(s)\cos\alpha(s),\; r(s)\sin\alpha(s)\big), \qquad \alpha(0) = 0.$$
For any $s_1, s_2 \in [0, L]$, setting $r_i := r(s_i) \ge 2$ and $\alpha_i := \alpha(s_i) \in [0, \pi]$, we have $\frac{|\alpha_1 - \alpha_2|}{2} \in [0, \frac{\pi}{2}]$ and $\sin\phi \ge \frac{2}{\pi}\phi$ on $[0, \frac{\pi}{2}]$, so
$$\|w(s_1) - w(s_2)\|_2^2 = (r_1 - r_2)^2 + 4 r_1 r_2 \sin^2\!\left(\frac{\alpha_1 - \alpha_2}{2}\right) \ge 16 \left(\frac{|\alpha_1 - \alpha_2|}{\pi}\right)^2,$$
whence $|\alpha(s_1) - \alpha(s_2)| \le \frac{\pi}{4}\|w(s_1) - w(s_2)\|_2 \le \frac{\pi}{4}|s_1 - s_2|$. Thus $w_1, w_2, r, \alpha$ are all Lipschitz (hence absolutely continuous and a.e. differentiable by Rademacher's theorem) on $[0, L]$.

At every common differentiability point $s \in (0, L)$ of $w_1, w_2, r, \alpha$ (hence a.e. on $(0, L)$), differentiating $2 - w_1 = r\cos\alpha$ and $w_2 = r\sin\alpha$ yields
$$-w_1'(s) = r'(s)\cos\alpha(s) - r(s)\alpha'(s)\sin\alpha(s), \qquad w_2'(s) = r'(s)\sin\alpha(s) + r(s)\alpha'(s)\cos\alpha(s).$$
Squaring and summing gives $r'(s)^2 + r(s)^2\alpha'(s)^2 = \|w'(s)\|_2^2 \le 1$, so $|r'(s)| \le 1$ and, using $r(s) \ge \bar{R}(s) > 0$,
$$\alpha'(s) \le |\alpha'(s)| \le \frac{\sqrt{1 - r'(s)^2}}{r(s)} \le \frac{\sqrt{1 - r'(s)^2}}{\bar{R}(s)} \qquad \text{a.e. on } (0, L).$$

### Step 1.2: Concave linearization and integration by parts
For any $v \in [-1, 1]$ and $v_0 \in (-1, 1)$, we have $1 - v v_0 > 0$ and $(1 - v v_0)^2 - (1 - v^2)(1 - v_0^2) = (v - v_0)^2 \ge 0$; taking square roots and dividing by $\sqrt{1 - v_0^2} > 0$ gives the exact concave linearization
$$\sqrt{1 - v^2} \le \sqrt{1 - v_0^2} - \frac{v_0}{\sqrt{1 - v_0^2}}(v - v_0).$$
For $s \in (0, L)$, $\bar{R}'(s) \in (0, 1)$; applying this with $v = r'(s) \in [-1, 1]$, $v_0 = \bar{R}'(s)$ and dividing by $\bar{R}(s) > 0$ yields
$$\alpha'(s) \le \frac{\sqrt{1 - r'(s)^2}}{\bar{R}(s)} \le \bar{\alpha}'(s) - \nu(s)\big(r'(s) - \bar{R}'(s)\big) \qquad \text{a.e. on } (0, L),$$
where for $s \in (0, L)$ ($\tau = L - s \in (0, L)$),
$$\nu(s) := \frac{\bar{R}'(s)}{\bar{R}(s)\sqrt{1 - \bar{R}'(s)^2}} = \frac{\tilde{q}\tau}{2\sqrt{A}\sqrt{A - \frac{\tilde{q}}{2}\tau^2}\sqrt{1 - c^2\tau^2}} > 0.$$
Writing $\nu(s) = \tilde{\nu}(L - s)$, logarithmic differentiation on $\tau \in (0, 1/c)$ gives
$$\frac{\tilde{\nu}'(\tau)}{\tilde{\nu}(\tau)} = \frac{1}{\tau} + \frac{\tilde{q}\tau}{2(A - \frac{\tilde{q}}{2}\tau^2)} + \frac{c^2\tau}{1 - c^2\tau^2} > 0,$$
so $\nu \in C^\infty((0, L))$ is strictly decreasing, i.e., $\nu'(s) = -\tilde{\nu}'(L - s) < 0$ for all $s \in (0, L)$.

Set $h(s) := r(s) - \bar{R}(s) \ge 0$, which is Lipschitz on $[0, L]$ with $h(0) = 0$. Fix any $t \in (0, s^*]$ and any $\delta \in (0, t)$. Since $\alpha, \bar{\alpha}, h$ are Lipschitz on $[\delta, t]$ and $\nu \in C^\infty([\delta, t])$, integrating over $[\delta, t]$ and integrating by parts gives
$$\alpha(t) - \alpha(\delta) \le \bar{\alpha}(t) - \bar{\alpha}(\delta) - \int_\delta^t \nu(s) h'(s)\,ds = \bar{\alpha}(t) - \bar{\alpha}(\delta) - \nu(t) h(t) + \nu(\delta) h(\delta) + \int_\delta^t \nu'(s) h(s)\,ds.$$
Since $\nu'(s) < 0$ and $h(s) \ge 0$ on $[\delta, t]$, the last integral is $\le 0$, so
$$\alpha(t) - \alpha(\delta) \le \bar{\alpha}(t) - \bar{\alpha}(\delta) - \nu(t) h(t) + \nu(\delta) h(\delta).$$
Let $\delta \to 0^+$. By continuity, $\alpha(\delta) \to 0$ and $\bar{\alpha}(\delta) \to 0$. For the boundary term $\nu(\delta) h(\delta) \ge 0$:
- **Case $L < 1/\tilde{q}$** ($\bar{R}'(0) = \tilde{q} L < 1$, $cL < 1$): $\nu$ extends continuously to $[0, L)$ with finite value $\nu(0) = \frac{\tilde{q} L}{2\sqrt{1 - \tilde{q}^2 L^2}}$, while $h(\delta) \to h(0) = 0$, so $\nu(\delta) h(\delta) \to 0$.
- **Case $L = 1/\tilde{q}$** ($\bar{R}'(0) = 1$, $cL = 1$): Since $r$ is $1$-Lipschitz with $r(0) = 2$, $r(\delta) \le 2 + \delta$. Since $\bar{R}(0) = 2$, $\bar{R}'(0) = 1$, and $0 < -\bar{R}''(u) = \frac{\tilde{q} A}{(A - \frac{\tilde{q}}{2}(L - u)^2)^{3/2}} \le \tilde{q} A$ (as $A - \frac{\tilde{q}}{2}(L - u)^2 = \frac{1}{4}\bar{R}(u)^2 \ge 1$), Taylor's formula gives
  $$0 \le h(\delta) \le (2 + \delta) - \bar{R}(\delta) = \int_0^\delta \int_0^s \big(-\bar{R}''(u)\big)\,du\,ds \le \frac{\tilde{q} A}{2}\,\delta^2 = O(\delta^2).$$
  Meanwhile, for all $\delta \in (0, L/2]$, $1 - c^2(L - \delta)^2 = 1 - (1 - c\delta)^2 = c\delta(2 - c\delta) \ge c\delta$, $A - \frac{\tilde{q}}{2}(L - \delta)^2 \ge 1$, and $\tilde{q}(L - \delta) \le 1$, so
  $$0 < \nu(\delta) \le \frac{1}{2\sqrt{A c\delta}} = O(\delta^{-1/2}).$$
  Hence $0 \le \nu(\delta) h(\delta) \le \frac{\tilde{q}\sqrt{A}}{4\sqrt{c}}\,\delta^{3/2} \to 0$ as $\delta \to 0^+$.

Passing to the limit $\delta \to 0^+$ yields, for every $t \in (0, s^*]$,
$$0 \le \alpha(t) \le \bar{\alpha}(t) - \nu(t)\big(r(t) - \bar{R}(t)\big) \le \bar{\alpha}(t),$$
which also holds at $t = 0$ where $\alpha(0) = \bar{\alpha}(0) = 0$ and the product $\nu(t)(r(t) - \bar{R}(t))$ has continuous limit $0$ as $t \to 0^+$ in both cases.

### Step 1.3: Global diffeomorphic foliation of $\Phi$ and graph characterization of $\Omega$
Define the right boundary curve $\Gamma := \bar{z}([0, s^*]) \cup \{\bar{z}(s^*) + \lambda T(s^*) : \lambda \ge 0\}$. Since $\bar{z}_y(0) = 0$, $\bar{z}_y'(s) = \sin\theta(s) > 0$ on $(0, s^*]$, and $\sin\theta(s^*) > 0$, the $y$-coordinate increases strictly from $0$ to $+\infty$ along $\Gamma$. Hence $\Gamma$ is the graph $\{(X_\Gamma(y), y) : y \ge 0\}$ of the continuous function $X_\Gamma : [0, +\infty) \to (-\infty, 0]$ given by
$$X_\Gamma(y) := \begin{cases} \bar{z}_x\big(\bar{z}_y^{-1}(y)\big), & 0 \le y \le \bar{z}_y(s^*), \\ \bar{z}_x(s^*) + \cot\theta(s^*)\,\big(y - \bar{z}_y(s^*)\big), & y > \bar{z}_y(s^*). \end{cases}$$
On $(0, +\infty)$, $X_\Gamma$ is $C^1$ with $X_\Gamma'(y) = \cot\theta(u) < 0$ for $y = \bar{z}_y(u) \in (0, \bar{z}_y(s^*)]$ and $X_\Gamma'(y) = \cot\theta(s^*) < 0$ for $y > \bar{z}_y(s^*)$; hence $X_\Gamma$ is strictly decreasing on $[0, +\infty)$ with $X_\Gamma(0) = 0$.

Recall $\Omega_I := \{\lambda(\cos\theta, \sin\theta) : \lambda \ge 0,\; \theta \in [\theta_0, \pi]\}$, $\Omega_{II} := \{\Phi(u, \lambda) := \bar{z}(u) + \lambda T(u) : u \in [0, s^*],\; \lambda \ge 0\}$, and $\Omega := \Omega_I \cup \Omega_{II}$. We establish the global foliation properties of $\Phi$:
1. **Smoothness and positive Jacobian**: $\Phi$ is continuous on $[0, s^*] \times [0, +\infty)$ and $C^\infty$ on $(0, s^*) \times (0, +\infty)$, with $\partial_u \Phi(u, \lambda) = T(u) + \lambda\kappa(u) N(u)$ and $\partial_\lambda \Phi(u, \lambda) = T(u)$, so
   $$\det D\Phi(u, \lambda) = \det\!\big[T(u) + \lambda\kappa(u) N(u),\; T(u)\big] = \lambda\kappa(u)\det[N(u), T(u)] = +\lambda\kappa(u) > 0$$
   everywhere on $(0, s^*) \times (0, +\infty)$.
2. **Global injectivity and exact horizontal slices**: Fix $(x, y) \in \mathbb{R} \times [0, +\infty)$ and solve $\Phi(u, \lambda) = (x, y)$ with $(u, \lambda) \in [0, s^*] \times [0, +\infty)$.
   - *Case $y = 0$*: Since $\bar{z}_y(u) > 0$ and $\sin\theta(u) > 0$ for all $u \in (0, s^*]$, $\Phi_y(u, \lambda) = \bar{z}_y(u) + \lambda\sin\theta(u) = 0$ forces $u = 0$ and $\lambda\sin\theta_0 = 0$. If $L < 1/\tilde{q}$, $\sin\theta_0 > 0$ forces $\lambda = 0$ and $(x, y) = (0, 0)$; if $L = 1/\tilde{q}$, $\Phi(0, \lambda) = (-\lambda, 0)$, uniquely determining $\lambda = -x \ge 0$.
   - *Case $y > 0$*: Set $u_{\max}(y) := \bar{z}_y^{-1}(y)$ if $y \le \bar{z}_y(s^*)$ and $u_{\max}(y) := s^*$ if $y > \bar{z}_y(s^*)$. For any $u > u_{\max}(y)$ (possible when $y < \bar{z}_y(s^*)$), $\Phi_y(u, \lambda) \ge \bar{z}_y(u) > y$ for all $\lambda \ge 0$, so no solution has $u > u_{\max}(y)$. When $L = 1/\tilde{q}$, $\Phi_y(0, \lambda) = 0 \neq y$, so $u \in (0, u_{\max}(y)]$. For each $u \in (0, u_{\max}(y)]$ (and $u = 0$ when $L < 1/\tilde{q}$), $\Phi_y(u, \lambda) = y$ has the unique nonnegative solution $\lambda(u; y) = \frac{y - \bar{z}_y(u)}{\sin\theta(u)} \ge 0$, giving
     $$x(u; y) := \Phi_x\big(u, \lambda(u; y)\big) = \bar{z}_x(u) + \big(y - \bar{z}_y(u)\big)\cot\theta(u).$$
     Differentiating on $(0, u_{\max}(y))$ using $\bar{z}_x'(u) = \cos\theta(u)$, $\bar{z}_y'(u) = \sin\theta(u)$, and $\theta'(u) = -\kappa(u)$ gives
     $$\frac{\partial x(u; y)}{\partial u} = \cos\theta(u) - \sin\theta(u)\cot\theta(u) + \big(y - \bar{z}_y(u)\big)\frac{\kappa(u)}{\sin^2\theta(u)} = \big(y - \bar{z}_y(u)\big)\frac{\kappa(u)}{\sin^2\theta(u)} > 0.$$
     Hence $u \mapsto x(u; y)$ is strictly increasing on $(0, u_{\max}(y)]$ (and continuous at $0$ when $L < 1/\tilde{q}$), with $x(u_{\max}(y); y) = X_\Gamma(y)$ and $\lim_{u \to 0^+} x(u; y) = y\cot\theta_0$ if $L < 1/\tilde{q}$ (resp. $-\infty$ if $L = 1/\tilde{q}$, since $y - \bar{z}_y(u) \to y > 0$ and $\cot\theta(u) \to -\infty$).
   Therefore $\Phi$ is globally injective on $[0, s^*] \times [0, +\infty)$, $\Omega_I \cap \Omega_{II} = \{\Phi(0, \lambda) = \lambda T(0) : \lambda \ge 0\}$ (matching the horizontal slices $\Omega_I \cap \{Y = y\} = (-\infty, y\cot\theta_0] \times \{y\}$ for $y > 0$, $L < 1/\tilde{q}$, and $\Omega_I = (-\infty, 0] \times \{0\} \subset \Omega_{II}$ for $L = 1/\tilde{q}$), and
   $$\Omega = \Omega_I \cup \Omega_{II} = \big\{(x, y) \in \mathbb{R} \times [0, +\infty) : x \le X_\Gamma(y)\big\}.$$
3. **Properness and interior diffeomorphism**: Since $\bar{z}$ is unit-speed with $\bar{z}(0) = 0$, $\|\bar{z}(u)\|_2 \le u \le s^*$, so $\|\Phi(u, \lambda)\|_2 \ge \lambda - \|\bar{z}(u)\|_2 \ge \lambda - s^*$. Hence $\Phi : [0, s^*] \times [0, +\infty) \to \mathbb{R}^2$ is continuous, injective, and proper; thus $\Omega_{II}$ is closed and $\Phi^{-1} : \Omega_{II} \to [0, s^*] \times [0, +\infty)$ is continuous. By the Inverse Function Theorem, $\Omega_{II}^\circ := \Phi((0, s^*) \times (0, +\infty))$ is open in $\mathbb{R}^2$ and $\Phi$ is a $C^\infty$-diffeomorphism onto $\Omega_{II}^\circ$. Conversely, every boundary point of $[0, s^*] \times [0, +\infty)$ maps into $\partial\Omega_{II}$ (points with $u = s^*$ or $\lambda = 0$ lie on $\Gamma$, while points with $u = 0$ lie either on $\partial\Omega_I$ when $L < 1/\tilde{q}$ or on $\{y = 0\}$ when $L = 1/\tilde{q}$), so $\Omega_{II}^\circ = \operatorname{int}(\Omega_{II})$.

### Step 1.4: Proof that $w(t) \in \Omega$ for all $t \in [0, s^*]$
Fix $t \in [0, s^*]$ and write $(x, y) := w(t) = (2 - r\cos\alpha,\; r\sin\alpha)$, where $r = r(t) \ge \bar{R}(t)$ and $0 \le \alpha = \alpha(t) \le \bar{\alpha}(t) \le \bar{\alpha}(s^*) < \frac{\pi}{2}$.
- If $t = 0$, $w(0) = (0, 0) \in \Omega$.
- If $\alpha = 0$, then $y = 0$ and $x = 2 - r \le 2 - \bar{R}(t) \le 0 = X_\Gamma(0)$, so $w(t) \in \Omega$.
- Suppose $t \in (0, s^*]$ and $\alpha \in (0, \bar{\alpha}(t)] \subset (0, \frac{\pi}{2})$, so $y = r\sin\alpha > 0$.
  - **Case A ($0 < y \le \bar{z}_y(s^*)$)**: Let $u := \bar{z}_y^{-1}(y) \in (0, s^*]$, so $r\sin\alpha = y = \bar{R}(u)\sin\bar{\alpha}(u)$ and $X_\Gamma(y) = \bar{z}_x(u) = 2 - \bar{R}(u)\cos\bar{\alpha}(u)$.
    - If $u \le t$: since $\bar{R}$ is increasing, $r \ge \bar{R}(t) \ge \bar{R}(u)$, so $r\cos\alpha = \sqrt{r^2 - y^2} \ge \sqrt{\bar{R}(u)^2 - y^2} = \bar{R}(u)\cos\bar{\alpha}(u)$ (both cosines are positive), giving $x \le X_\Gamma(y)$.
    - If $u > t$: since $\bar{\alpha}$ is strictly increasing, $0 < \alpha \le \bar{\alpha}(t) < \bar{\alpha}(u) < \frac{\pi}{2}$, so $\cot\alpha > \cot\bar{\alpha}(u) > 0$, giving $r\cos\alpha = y\cot\alpha > y\cot\bar{\alpha}(u) = \bar{R}(u)\cos\bar{\alpha}(u)$ and hence $x < X_\Gamma(y)$.
  - **Case B ($y > \bar{z}_y(s^*)$)**: Since $0 < \alpha \le \bar{\alpha}(s^*) < \frac{\pi}{2}$, $\cot\alpha \ge \cot\bar{\alpha}(s^*)$, so $x = 2 - y\cot\alpha \le 2 - y\cot\bar{\alpha}(s^*)$. Using $\bar{z}_x(s^*) = 2 - \bar{z}_y(s^*)\cot\bar{\alpha}(s^*)$ and $\bar{\alpha}(s^*) + \theta(s^*) = \pi - \arccos(\bar{R}'(s^*))$, we obtain
    $$\big(2 - y\cot\bar{\alpha}(s^*)\big) - X_\Gamma(y) = -\big(y - \bar{z}_y(s^*)\big)\big(\cot\bar{\alpha}(s^*) + \cot\theta(s^*)\big) = -\big(y - \bar{z}_y(s^*)\big)\frac{\sqrt{1 - \bar{R}'(s^*)^2}}{\sin\bar{\alpha}(s^*)\sin\theta(s^*)} < 0,$$
    so $x < X_\Gamma(y)$.

Thus $w(t) \in \Omega$ for every $t \in [0, s^*]$, completing Part (1).

---

## 2. Proof of Part (2): Eikonal Arrival-Time Bound via Leftward $\varepsilon$-Shift

### Step 2.1: Continuity of $T_{\mathrm{arr}}$ on $\Omega$
Define $T_{\mathrm{arr}} : \Omega \to [0, +\infty)$ by $T_{\mathrm{arr}}(p) := \|p\|_2$ on $\Omega_I$ and $T_{\mathrm{arr}}(\Phi(u, \lambda)) := u + \lambda$ on $\Omega_{II}$. Both $\Omega_I$ and $\Omega_{II}$ are closed, $p \mapsto \|p\|_2$ is continuous on $\Omega_I$, and $p \mapsto u(p) + \lambda(p)$ is continuous on $\Omega_{II}$ by continuity of $\Phi^{-1}$. On the closed overlap $\Omega_I \cap \Omega_{II} = \{\Phi(0, \lambda) = \lambda T(0) : \lambda \ge 0\}$, both formulas equal $\lambda$. By the pasting lemma, $T_{\mathrm{arr}}$ is well-defined and continuous on $\Omega$.

### Step 2.2: $C^1$ Eikonal identity on $\operatorname{int}(\Omega)$ and its even reflection $\widetilde{\Omega}^\circ$
On $\operatorname{int}(\Omega_{II}) = \Phi((0, s^*) \times (0, +\infty))$, since $\Phi$ is a $C^\infty$-diffeomorphism, $T_{\mathrm{arr}}$ is $C^\infty$. Differentiating $T_{\mathrm{arr}}(\Phi(u, \lambda)) = u + \lambda$ with respect to $\lambda$ and $u$ gives
$$\langle \nabla T_{\mathrm{arr}}(\Phi(u, \lambda)),\; T(u) \rangle = 1, \qquad \langle \nabla T_{\mathrm{arr}}(\Phi(u, \lambda)),\; T(u) + \lambda\kappa(u) N(u) \rangle = 1.$$
Subtracting and dividing by $\lambda\kappa(u) > 0$ yields $\langle \nabla T_{\mathrm{arr}}(\Phi(u, \lambda)), N(u) \rangle = 0$; since $\{T(u), N(u)\}$ is orthonormal, $\nabla T_{\mathrm{arr}}(\Phi(u, \lambda)) = T(u)$ identically on $\operatorname{int}(\Omega_{II})$. On $\operatorname{int}(\Omega_I)$ (when $L < 1/\tilde{q}$), $T_{\mathrm{arr}}(p) = \|p\|_2$ is $C^\infty$ with $\nabla T_{\mathrm{arr}}(p) = p/\|p\|_2$.

Because a curve $w$ may touch the negative $x$-axis (in particular $w_\varepsilon(0) = (-\varepsilon, 0) \in \partial\Omega$, and in $d = 1$ we have $w_2 \equiv 0$; furthermore when $L = 1/\tilde{q}$, $\operatorname{int}(\Omega_I) = \emptyset$), we pass to the even reflection across $\{y = 0\}$:
$$\widetilde{\Omega}^\circ := \big\{(x, y) \in \mathbb{R}^2 : x < X_\Gamma(|y|)\big\}, \qquad \widetilde{T}_{\mathrm{arr}}(x, y) := T_{\mathrm{arr}}(x, |y|).$$
Since $y \mapsto X_\Gamma(|y|)$ is continuous on $\mathbb{R}$, $\widetilde{\Omega}^\circ$ is an open subset of $\mathbb{R}^2$ containing both $\operatorname{int}(\Omega) = \widetilde{\Omega}^\circ \cap \{y > 0\}$ and the entire open negative $x$-axis $(-\infty, 0) \times \{0\}$ (i.e., $\widetilde{\Omega}^\circ \cap (\mathbb{R} \times [0, +\infty))$ is the relative interior of $\Omega$ in $\mathbb{R} \times [0, +\infty)$), while $(0, 0) \notin \widetilde{\Omega}^\circ$ since $X_\Gamma(0) = 0$. Define $G : \widetilde{\Omega}^\circ \to S^1$ by
$$G(x, y) := \begin{cases} (x, y)/\|(x, y)\|_2, & y > 0,\; (x, y) \in \Omega_I, \\ T(u(x, y)), & y > 0,\; (x, y) \in \Omega_{II}, \\ \big(G_1(x, -y),\; -G_2(x, -y)\big), & y < 0, \\ (-1, 0), & y = 0,\; x < 0. \end{cases}$$
We verify $G \in C(\widetilde{\Omega}^\circ; \mathbb{R}^2)$:
- On $\{y > 0\} \cap \widetilde{\Omega}^\circ$, both formulas are continuous on the closed subsets $\Omega_I \cap \widetilde{\Omega}^\circ$ and $\Omega_{II} \cap \widetilde{\Omega}^\circ$ (by continuity of $\Phi^{-1}$ and $T$), and agree on $\{\lambda T(0) : \lambda > 0\}$ with value $T(0)$.
- As $(x, y) \to (x_0, 0)$ with $x_0 < 0$: if $L < 1/\tilde{q}$, then $(x, |y|) \in \Omega_I$ for small $|y|$ (since $x_0 < 0 = X_\Gamma(0)$ and $x < |y|\cot\theta_0$), so $G(x, y) = (x, y)/\sqrt{x^2 + y^2} \to (-1, 0)$; if $L = 1/\tilde{q}$, then $(x, |y|) \in \Omega_{II}$ approaches $(x_0, 0) = \Phi(0, -x_0)$, so by continuity of $\Phi^{-1}$, $u(x, |y|) \to 0^+$, whence $G(x, y) = (\cos\theta(u), \operatorname{sgn}(y)\sin\theta(u)) \to (\cos\pi, 0) = (-1, 0)$.

Let $\Sigma \subset \widetilde{\Omega}^\circ$ denote the seam locus: the two disjoint open rays $\{\lambda(\cos\theta_0, \pm\sin\theta_0) : \lambda > 0\}$ when $L < 1/\tilde{q}$, or the single open ray $\{(-\lambda, 0) : \lambda > 0\}$ when $L = 1/\tilde{q}$. On $\widetilde{\Omega}^\circ \setminus \Sigma$, $\widetilde{T}_{\mathrm{arr}}$ is $C^\infty$ with $\nabla \widetilde{T}_{\mathrm{arr}} = G$ (for $L < 1/\tilde{q}$, $\widetilde{T}_{\mathrm{arr}}(x, y) = \sqrt{x^2 + y^2}$ is $C^\infty$ on the open sector $\{x < |y|\cot\theta_0\}$, including across the negative $x$-axis). Along each open ray $\{\lambda v : \lambda > 0\} \subset \Sigma$ ($v \in S^1$), $\widetilde{T}_{\mathrm{arr}}(\lambda v) = \lambda$ and $G(\lambda v) = v$. Since $X_\Gamma(|y|) \le 0$ and $(0, 0) \notin \widetilde{\Omega}^\circ$, for any $p_0 \in \widetilde{\Omega}^\circ$ and any small $h \in \mathbb{R}^2$ with $[p_0, p_0 + h] \subset \widetilde{\Omega}^\circ$, the segment $t \mapsto p_0 + t h$ ($t \in [0, 1]$) either lies entirely inside one ray of $\Sigma$ (where $\widetilde{T}_{\mathrm{arr}}(p_0 + h) - \widetilde{T}_{\mathrm{arr}}(p_0) = \langle v, h \rangle = \int_0^1 \langle G(p_0 + t h), h \rangle\,dt$ directly) or meets $\Sigma$ in at most two points. Applying the Fundamental Theorem of Calculus on each open subinterval disjoint from $\Sigma$ and using continuity of $\widetilde{T}_{\mathrm{arr}}$ and $G$ across $\Sigma$ yields
$$\widetilde{T}_{\mathrm{arr}}(p_0 + h) - \widetilde{T}_{\mathrm{arr}}(p_0) = \int_0^1 \langle G(p_0 + t h),\; h \rangle\,dt = \langle G(p_0),\; h \rangle + o(\|h\|_2)$$
by continuity of $G$ at $p_0$. Hence $\widetilde{T}_{\mathrm{arr}} \in C^1(\widetilde{\Omega}^\circ)$ with $\nabla \widetilde{T}_{\mathrm{arr}} = G$ and $\|\nabla \widetilde{T}_{\mathrm{arr}}(p)\|_2 \equiv 1$ identically on $\widetilde{\Omega}^\circ$. In particular, $T_{\mathrm{arr}} \in C^1(\operatorname{int}(\Omega))$ with $\nabla T_{\mathrm{arr}}(\Phi(u, \lambda)) = T(u)$ and $\|\nabla T_{\mathrm{arr}}(p)\|_2 \equiv 1$ on $\operatorname{int}(\Omega)$.

### Step 2.3: Leftward $\varepsilon$-shift and arrival-time inequality
Fix any $\varepsilon > 0$ and define $w_\varepsilon(t) := w(t) - \varepsilon e_1$ for $t \in [0, s^*]$. By Part (1), $w(t) \in \Omega$ for all $t \in [0, s^*]$, so $w_2(t) \ge 0$ and
$$w_{1, \varepsilon}(t) = w_1(t) - \varepsilon \le X_\Gamma(w_2(t)) - \varepsilon < X_\Gamma(|w_2(t)|).$$
Thus $w_\varepsilon([0, s^*])$ is a compact subset of the open set $\widetilde{\Omega}^\circ$ (and also lies in $\Omega$ since $w_2(t) \ge 0$). Since $w_\varepsilon$ is $1$-Lipschitz ($\|w_\varepsilon'(t)\|_2 = \|w'(t)\|_2 \le 1$ a.e.) and $\widetilde{T}_{\mathrm{arr}} \in C^1(\widetilde{\Omega}^\circ)$ has $\|\nabla \widetilde{T}_{\mathrm{arr}}\|_2 \equiv 1$ on an open neighborhood of the compact set $w_\varepsilon([0, s^*])$, the composition $t \mapsto T_{\mathrm{arr}}(w_\varepsilon(t)) = \widetilde{T}_{\mathrm{arr}}(w_\varepsilon(t))$ is Lipschitz (hence absolutely continuous) on $[0, s^*]$ with
$$\frac{d}{dt} T_{\mathrm{arr}}(w_\varepsilon(t)) = \langle \nabla \widetilde{T}_{\mathrm{arr}}(w_\varepsilon(t)),\; w_\varepsilon'(t) \rangle \le \|\nabla \widetilde{T}_{\mathrm{arr}}(w_\varepsilon(t))\|_2 \, \|w_\varepsilon'(t)\|_2 \le 1 \qquad \text{a.e. on } [0, s^*].$$
Integrating from $0$ to $s^*$ and noting $w_\varepsilon(0) = -\varepsilon e_1 \in \Omega_I$ with $T_{\mathrm{arr}}(-\varepsilon e_1) = \varepsilon$ yields
$$T_{\mathrm{arr}}(w_\varepsilon(s^*)) \le T_{\mathrm{arr}}(-\varepsilon e_1) + s^* = \varepsilon + s^*.$$
Since $w_\varepsilon(s^*) \in \Omega$ converges to $w(s^*) \in \Omega$ as $\varepsilon \to 0^+$ and $T_{\mathrm{arr}}$ is continuous on $\Omega$, letting $\varepsilon \to 0^+$ gives $T_{\mathrm{arr}}(w(s^*)) \le s^*$. Combined with $w(s^*) \in \Omega$ and $\|w(s^*) - 2e_1\|_2 \ge \bar{R}(s^*)$, this proves
$$w(s^*) \in S(s^*) := \big\{p \in \Omega : T_{\mathrm{arr}}(p) \le s^* \text{ and } \|p - 2e_1\|_2 \ge \bar{R}(s^*)\big\}.$$

---

## 3. Proof of Part (3): Boundary Maximization and All-$d$ Upper Bound

### Step 3.1: Compactness and exact four-arc boundary characterization of $S(s^*)$
Since $\Omega$ is closed and $T_{\mathrm{arr}}, \|\cdot - 2e_1\|_2$ are continuous on $\Omega$, $S(s^*)$ is closed; it is nonempty since $\bar{z}(s^*) = \Phi(s^*, 0) \in S(s^*)$. Every $p \in S(s^*)$ satisfies $\|p\|_2 \le s^*$ (on $\Omega_I$, $\|p\|_2 = T_{\mathrm{arr}}(p) \le s^*$; on $\Omega_{II}$, $\|\bar{z}(u) + \lambda T(u)\|_2 \le \|\bar{z}(u)\|_2 + \lambda \le u + \lambda = T_{\mathrm{arr}}(p) \le s^*$), so $S(s^*)$ is compact.

Because $Q(p) := \|p - x_1\|_2^2$ is strictly convex on $\mathbb{R}^2$, it cannot attain a maximum in $\operatorname{int}(S(s^*))$ (if $p \pm \eta e_1 \in S(s^*)$ with $\eta > 0$, then $\frac{1}{2}(Q(p + \eta e_1) + Q(p - \eta e_1)) = Q(p) + \eta^2 > Q(p)$). Hence $\max_{p \in S(s^*)} Q(p) = \max_{p \in \partial S(s^*)} Q(p)$.

Every $p \in \partial S(s^*)$ lies in $S(s^*)$ and cannot satisfy all three strict conditions $p \in \operatorname{int}(\Omega)$, $T_{\mathrm{arr}}(p) < s^*$, and $\|p - 2e_1\|_2 > \bar{R}(s^*)$ simultaneously (their intersection is open and contained in $S(s^*)$). Thus $p$ lies in at least one of the three intersections below:

1. **$\partial\Omega \cap S(s^*)$**: From $\Omega = \{(x, y) : y \ge 0,\; x \le X_\Gamma(y)\}$, $\partial\Omega = ((-\infty, 0] \times \{0\}) \cup \bar{z}([0, s^*]) \cup \{\bar{z}(s^*) + \lambda T(s^*) : \lambda > 0\}$.
   - On $(-\infty, 0] \times \{0\}$, $T_{\mathrm{arr}}(x, 0) = -x \le s^*$ and $2 - x \ge \bar{R}(s^*)$ give the nondegenerate $x$-axis segment
     $$\Gamma_{\mathrm{axis}} := \big[-s^*,\; 2 - \bar{R}(s^*)\big] \times \{0\}$$
     (nondegenerate because $0 < \bar{R}'(s) < 1$ on $(0, s^*]$ gives $2 < \bar{R}(s^*) < 2 + s^*$, so $-s^* < 2 - \bar{R}(s^*) < 0$).
   - On $\bar{z}([0, s^*))$, $\|\bar{z}(u) - 2e_1\|_2 = \bar{R}(u) < \bar{R}(s^*)$, leaving only $\bar{z}(s^*)$.
   - On $\{\bar{z}(s^*) + \lambda T(s^*) : \lambda > 0\}$, $T_{\mathrm{arr}} = s^* + \lambda > s^*$, disjoint from $S(s^*)$.
2. **$\{p \in \Omega : T_{\mathrm{arr}}(p) = s^*\} \cap S(s^*)$**: Splitting by $\Omega = \Omega_I \cup \Omega_{II}$ yields the circular cap and involute front
   $$\Gamma_{\mathrm{cap}} := \big\{s^*(\cos\theta, \sin\theta) : \theta \in [\theta_0, \pi]\big\}, \qquad \Gamma_{\mathrm{inv}} := \big\{p(u) := \bar{z}(u) + (s^* - u) T(u) : u \in [0, s^*]\big\}$$
   (with $\Gamma_{\mathrm{cap}} = \{(-s^*, 0)\} = \{s^* T(0)\}$ when $\theta_0 = \pi$). Both lie entirely in $S(s^*)$: for $u \in (0, s^*)$, $p'(u) = (s^* - u)\kappa(u) N(u)$ and $\bar{z}(u) - 2e_1 = \bar{R}(u)(-\cos\bar{\alpha}(u), \sin\bar{\alpha}(u))$, so
   $$\frac{d}{du}\|p(u) - 2e_1\|_2^2 = 2(s^* - u)\kappa(u)\langle \bar{z}(u) - 2e_1, N(u) \rangle = -2(s^* - u)\kappa(u)\bar{R}(u)\sin\big(\bar{\alpha}(u) + \theta(u)\big) = -2(s^* - u)\kappa(u)\bar{R}(u)\sqrt{1 - \bar{R}'(u)^2} < 0,$$
   hence $\|p(u) - 2e_1\|_2 \ge \|p(s^*) - 2e_1\|_2 = \bar{R}(s^*)$ on $[0, s^*]$, and on $\Gamma_{\mathrm{cap}}$, $\|s^*(\cos\theta, \sin\theta) - 2e_1\|_2^2 = (s^*)^2 + 4 - 4 s^*\cos\theta \ge \|s^* T(0) - 2e_1\|_2^2 = \|p(0) - 2e_1\|_2^2 > \bar{R}(s^*)^2$.
3. **$\{p \in \Omega : \|p - 2e_1\|_2 = \bar{R}(s^*)\} \cap S(s^*)$**: Write $p = (2 - \bar{R}(s^*)\cos\alpha,\; \bar{R}(s^*)\sin\alpha)$ with $\alpha \in [0, \pi]$. If $\alpha \in (\bar{\alpha}(s^*), \pi - \bar{\alpha}(s^*)]$, then $y = \bar{R}(s^*)\sin\alpha \ge \bar{z}_y(s^*)$ and $x = 2 - \bar{R}(s^*)\cos\alpha > \bar{z}_x(s^*) = X_\Gamma(\bar{z}_y(s^*)) \ge X_\Gamma(y)$, so $p \notin \Omega$; if $\alpha \in (\pi - \bar{\alpha}(s^*), \pi] \subset (\frac{\pi}{2}, \pi]$, then $\cos\alpha < 0$ so $x > 2 > 0 = X_\Gamma(0) \ge X_\Gamma(y)$, so $p \notin \Omega$. Conversely, for every $\alpha \in [0, \bar{\alpha}(s^*)]$, define $w_\alpha : [0, L] \to \mathbb{R} \times [0, +\infty)$ with $c_\alpha := \alpha / \bar{\alpha}(s^*) \in [0, 1]$ by
   $$w_\alpha(t) := \begin{cases} \big(2 - \bar{R}(t)\cos(c_\alpha\bar{\alpha}(t)),\; \bar{R}(t)\sin(c_\alpha\bar{\alpha}(t))\big), & t \in [0, s^*], \\ \big(2 - \bar{R}(t)\cos\alpha,\; \bar{R}(t)\sin\alpha\big), & t \in [s^*, L]. \end{cases}$$
   Then $w_\alpha$ is continuous on $[0, L]$ with $w_\alpha(0) = (0, 0)$, $w_{\alpha, 2}(t) \ge 0$ everywhere (since $c_\alpha\bar{\alpha}(t) \le \alpha < \frac{\pi}{2}$ on $[0, s^*]$), $\|w_\alpha(t) - 2e_1\|_2 = \bar{R}(t)$ on $[0, L]$, and on $(0, s^*)$ we have $\|w_\alpha'(t)\|_2^2 = \bar{R}'(t)^2 + c_\alpha^2 \bar{R}(t)^2\bar{\alpha}'(t)^2 \le \bar{R}'(t)^2 + (1 - \bar{R}'(t)^2) = 1$, while on $(s^*, L)$ we have $\|w_\alpha'(t)\|_2 = \bar{R}'(t) < 1$; thus $w_\alpha$ is $1$-Lipschitz on $[0, L]$, so Part (2) gives $w_\alpha(s^*) = p \in S(s^*)$. Hence this boundary component is precisely the obstacle circle arc
   $$\Gamma_{\mathrm{arc}} := \big\{(2 - \bar{R}(s^*)\cos\alpha,\; \bar{R}(s^*)\sin\alpha) : \alpha \in [0, \bar{\alpha}(s^*)]\big\}.$$

Moreover, no point of $\Gamma_{\mathrm{axis}} \cup \Gamma_{\mathrm{cap}} \cup \Gamma_{\mathrm{inv}} \cup \Gamma_{\mathrm{arc}}$ lies in $\operatorname{int}(S(s^*))$ (moving downward leaves $\Omega$ along $\Gamma_{\mathrm{axis}}$, moving radially toward $2e_1$ decreases $\|\cdot - 2e_1\|_2$ below $\bar{R}(s^*)$ along $\Gamma_{\mathrm{arc}}$, and moving in direction $\nabla \widetilde{T}_{\mathrm{arr}}$ or outward from $\Omega$ increases $T_{\mathrm{arr}}$ above $s^*$ or leaves $\Omega$ along $\Gamma_{\mathrm{cap}} \cup \Gamma_{\mathrm{inv}}$). Therefore
$$\partial S(s^*) = \Gamma_{\mathrm{arc}} \cup \Gamma_{\mathrm{axis}} \cup \Gamma_{\mathrm{cap}} \cup \Gamma_{\mathrm{inv}}.$$

### Step 3.2: Exact maximization of $\|p - x_1\|_2^2$ on the four boundary arcs
Recall $x_1 = (1 - \gamma, 0)$ with $\gamma - 1 > 0$ and $\gamma + 1 > 0$:
1. **Obstacle circle arc $\Gamma_{\mathrm{arc}}$**: For $q(\alpha) = (2 - \bar{R}(s^*)\cos\alpha,\; \bar{R}(s^*)\sin\alpha)$ with $\alpha \in [0, \bar{\alpha}(s^*)] \subset [0, \frac{\pi}{2})$,
   $$\|q(\alpha) - x_1\|_2^2 = (\gamma + 1)^2 + \bar{R}(s^*)^2 - 2(\gamma + 1)\bar{R}(s^*)\cos\alpha,$$
   which is strictly increasing in $\alpha$ and hence uniquely maximized at $\alpha = \bar{\alpha}(s^*)$, i.e., at $q(\bar{\alpha}(s^*)) = \bar{z}(s^*) = p(s^*) \in \Gamma_{\mathrm{inv}}$.
2. **$x$-axis segment $\Gamma_{\mathrm{axis}}$**: On $[-s^*, 2 - \bar{R}(s^*)]$, $x \mapsto (x - (1 - \gamma))^2$ is strictly convex and hence maximized at one of its endpoints: $(2 - \bar{R}(s^*), 0) = q(0) \in \Gamma_{\mathrm{arc}}$ or $(-s^*, 0) \in \Gamma_{\mathrm{cap}}$.
3. **Circular cap $\Gamma_{\mathrm{cap}}$**: For $p = s^*(\cos\theta, \sin\theta)$ with $\theta \in [\theta_0, \pi] \subset (\frac{\pi}{2}, \pi]$,
   $$\|s^*(\cos\theta, \sin\theta) - (1 - \gamma, 0)\|_2^2 = (s^*)^2 + (\gamma - 1)^2 + 2 s^*(\gamma - 1)\cos\theta.$$
   Since $s^*(\gamma - 1) > 0$ and $\cos\theta$ is strictly decreasing on $[\theta_0, \pi]$, this is uniquely maximized at $\theta = \theta_0$, i.e., at $s^* T(0) = p(0) \in \Gamma_{\mathrm{inv}}$.
4. **Involute front $\Gamma_{\mathrm{inv}}$**: Because the maximizers over $\Gamma_{\mathrm{arc}}, \Gamma_{\mathrm{axis}}, \Gamma_{\mathrm{cap}}$ all lie on $\Gamma_{\mathrm{inv}}$, we have $\max_{p \in S(s^*)} \|p - x_1\|_2^2 = \max_{u \in [0, s^*]} \|p(u) - x_1\|_2^2$. The function $g(u) := \|p(u) - x_1\|_2^2$ is continuous on $[0, s^*]$ and $C^\infty$ on $(0, s^*]$. Using $p'(u) = (s^* - u)\kappa(u) N(u)$ and $\langle T(u), N(u) \rangle = 0$, we compute for all $u \in (0, s^*]$:
   $$g'(u) = 2\langle \bar{z}(u) + (s^* - u) T(u) - x_1,\; (s^* - u)\kappa(u) N(u) \rangle = 2(s^* - u)\kappa(u)\chi(u).$$
   By Section 0, $(s^* - u)\kappa(u) > 0$ on $(0, s^*)$, while $\chi(u) > 0$ on $(0, u_0)$ and $\chi(u) < 0$ on $(u_0, s^*)$ (the latter empty if $u_0 = s^*$). Thus $g'(u) > 0$ on $(0, u_0)$ and $g'(u) < 0$ on $(u_0, s^*)$; by continuity of $g$ on $[0, s^*]$ and the Mean Value Theorem, $g$ is strictly increasing on $[0, u_0]$ and strictly decreasing on $[u_0, s^*]$, hence **uniquely maximized on $[0, s^*]$ at $u = u_0$**. Evaluating $\|p(u_0) - x_1\|_2$:
   - If $u_0 = s^*$, then $p(u_0) = \bar{z}(s^*)$, so $\|p(u_0) - x_1\|_2 = \|\bar{z}(u_0) - x_1\|_2 + (s^* - u_0) = R_{\mathrm{targ}}(s^*)$.
   - If $u_0 < s^*$, then $\chi(u_0) = \langle \bar{z}(u_0) - x_1, N(u_0) \rangle = 0$ and $\xi(u_0) = \langle \bar{z}(u_0) - x_1, T(u_0) \rangle = \|\bar{z}(u_0) - x_1\|_2 > 0$, so $\bar{z}(u_0) - x_1 = \|\bar{z}(u_0) - x_1\|_2\,T(u_0)$, whence
     $$p(u_0) - x_1 = \big(\|\bar{z}(u_0) - x_1\|_2 + (s^* - u_0)\big) T(u_0) \implies \|p(u_0) - x_1\|_2 = \|\bar{z}(u_0) - x_1\|_2 + (s^* - u_0) = R_{\mathrm{targ}}(s^*).$$

Therefore $\|p - x_1\|_2 \le R_{\mathrm{targ}}(s^*)$ for all $p \in S(s^*)$, and in particular $\|w(s^*) - x_1\|_2 \le R_{\mathrm{targ}}(s^*)$.

### Step 3.3: All-dimension upper bound for every $f \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^d)$
Let $d \ge 1$ be any integer, $f \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^d)$, and $x_0 \in \mathbb{R}^d$ with $f(x_0) > 0$. By $q$-PL, $g_0 := \nabla f(x_0)$ satisfies $\lambda := \|g_0\|_2 \ge \sqrt{2q f(x_0)} > 0$. Choose $Q \in O(d)$ with $Q(g_0 / \lambda) = e_1$ (for $d = 1$, $Q = \operatorname{sign}(g_0) \in \{\pm 1\}$) and define
$$\tilde{f}(u) := \lambda^{-2} f\big(x_0 + \lambda Q^\top(u - e_1)\big), \qquad u \in \mathbb{R}^d.$$
Then $\tilde{f} \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^d)$ (preserving $\inf \tilde{f} = 0$, global $1$-smoothness, and global $q$-PL) with $\nabla \tilde{f}(e_1) = e_1$, $\tilde{f}(e_1) = \lambda^{-2} f(x_0)$, and $\tilde{f}((1 - \gamma)e_1) = \lambda^{-2} f(x_0 - \gamma g_0)$, preserving the contraction ratio. Dropping tildes, we assume without loss of generality that $x_0 = e_1$, $\nabla f(e_1) = e_1$, and $x_1 := x_0 - \gamma\nabla f(x_0) = (1 - \gamma)e_1$.

By global $1$-smoothness and $\inf f = 0$, $0 \le f(0) = f(e_1 - \nabla f(e_1)) \le f(e_1) - \frac{1}{2}$, while $q$-PL at $e_1$ gives $f(e_1) \le \frac{1}{2q} = \frac{1}{2} + \frac{1}{2\tilde{q}}$. Hence there is a unique $L \in [0, 1/\tilde{q}]$ such that
$$f(e_1) = \frac{1}{2} + \frac{\tilde{q}}{2} L^2.$$

- **Degenerate case $L = 0$**: Here $f(e_1) = \frac{1}{2}$, so $0 \le f(0) \le f(e_1) - \frac{1}{2} = 0$, forcing $f(0) = 0$ and (by differentiability and $f \ge 0$) $\nabla f(0) = 0$. Global $1$-smoothness at $0$ gives
  $$f(x_1) \le f(0) + \langle \nabla f(0), x_1 \rangle + \frac{1}{2}\|x_1\|_2^2 = \frac{1}{2}(\gamma - 1)^2 = E_{\mathrm{exact}}(\gamma, q, 0)$$
  (which coincides with $\lim_{L \to 0^+} E_{\mathrm{exact}}(\gamma, q, L) = \frac{1}{2}(\gamma - 1)^2$, since $0 < u_0 \le s^* < L \to 0$ and $\|\bar{z}(u_0)\|_2 \le u_0 \to 0$). Dividing by $f(e_1) = \frac{1}{2}$ yields
  $$\frac{f(x_1)}{f(e_1)} \le (\gamma - 1)^2 = \frac{E_{\mathrm{exact}}(\gamma, q, 0)}{\frac{1}{2} + \frac{\tilde{q}}{2}\cdot 0^2} \le \Phi(\gamma, q).$$

- **Main case $L \in (0, 1/\tilde{q}]$**: By **Lemma L1** (Moreau Equivalence and Proximal Curve Reduction), there exist a proper lower semicontinuous function $\psi : \mathbb{R}^d \to [0, +\infty]$ representing $f(x) = \inf_{y \in \mathbb{R}^d}\{\psi(y) + \frac{1}{2}\|x - y\|_2^2\}$ and a $1$-Lipschitz curve $z : [0, L] \to \mathbb{R}^d$ with $z(0) = 0$, $\psi(z(s)) \le \frac{\tilde{q}}{2}(L - s)^2$, and $\|z(s) - 2e_1\|_2 \ge \bar{R}(s)$ for all $s \in [0, L]$. Decomposing $z(s) = (z_1(s), z_\perp(s)) \in \mathbb{R} \times \mathbb{R}^{d-1}$ (with $z_\perp \equiv 0$ if $d = 1$), define the cylindrical projection $w : [0, L] \to \mathbb{R} \times [0, +\infty)$ by
  $$w(s) := \big(z_1(s),\; \|z_\perp(s)\|_2\big).$$
  By the reverse triangle inequality in $\mathbb{R}^{d-1}$, for all $s_1, s_2 \in [0, L]$,
  $$\|w(s_1) - w(s_2)\|_2^2 = \big(z_1(s_1) - z_1(s_2)\big)^2 + \big(\|z_\perp(s_1)\|_2 - \|z_\perp(s_2)\|_2\big)^2 \le \|z(s_1) - z(s_2)\|_2^2 \le |s_1 - s_2|^2,$$
  so $w$ is $1$-Lipschitz with $w(0) = (0, 0)$, $\|w(s) - (2, 0)\|_2 = \|z(s) - 2e_1\|_2 \ge \bar{R}(s)$ for all $s \in [0, L]$, and $\|w(s^*) - (1 - \gamma, 0)\|_2 = \|z(s^*) - x_1\|_2$. Applying Parts (1)–(3) to $w$ gives $w(s^*) \in S(s^*)$ and $\|w(s^*) - x_1\|_2 \le R_{\mathrm{targ}}(s^*)$, whence
  $$f(x_1) \le \psi(z(s^*)) + \frac{1}{2}\|z(s^*) - x_1\|_2^2 \le \frac{\tilde{q}}{2}(L - s^*)^2 + \frac{1}{2}\|w(s^*) - x_1\|_2^2 \le \frac{\tilde{q}}{2}(L - s^*)^2 + \frac{1}{2} R_{\mathrm{targ}}(s^*)^2 = E_{\mathrm{exact}}(\gamma, q, L).$$
  Dividing by $f(e_1) = \frac{1}{2} + \frac{\tilde{q}}{2} L^2$ yields
  $$\frac{f(x_0 - \gamma\nabla f(x_0))}{f(x_0)} = \frac{f(x_1)}{f(e_1)} \le \frac{E_{\mathrm{exact}}(\gamma, q, L)}{\frac{1}{2} + \frac{\tilde{q}}{2} L^2} \le \Phi(\gamma, q) := \sup_{L \in [0, 1/\tilde{q}]} \frac{E_{\mathrm{exact}}(\gamma, q, L)}{\frac{1}{2} + \frac{\tilde{q}}{2} L^2}.$$

This holds for all $d \ge 1$, all $f \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^d)$, and all $x_0 \in \mathbb{R}^d$ with $f(x_0) > 0$. $\blacksquare$

---

## L4: Unified 2D Closed-Form Extremizer Family

**Statement**: Fix any q in (0, 1), gamma in (1, 2 - q), and L in (0, 1/qt], with u_0 in (0, s_cut) and s* in [u_0, s_cut) as in L2; set z_0 := z_bar(u_0), T_0 := T(u_0), N_0 := N(u_0), and p_end := z_0 + (L - u_0)*T_0. Define the compact convex set K_{u_0} := conv(z_bar([0, u_0]) U [z_0, p_end]) subset {v in R^2 : v_1 <= 0, v_2 >= 0}, the closed proper convex function psi_tilde_{q, L, u_0}(v) := (qt/2)*L^2 + v_1 + ((2*qt + 1)/4)*(<v - z_0, T_0>_+)^2 + iota_{K_{u_0}}(v), psi_{q, L, u_0}(v) := psi_tilde_{q, L, u_0}(v) - (1/4)||v||_2^2, and f_{q, L, u_0}(x) := inf_{v in K_{u_0}} {psi_{q, L, u_0}(v) + (1/2)||x - v||_2^2}. Then: (1) Nonnegativity and Zero Infimum: Every v in K_{u_0} satisfies 0 <= sigma(v) := <v - z_0, N_0> < R_bar(u_0)*sqrt(1 - R_bar'(u_0)^2) = <2*e_1 - z_0, N_0> (since <2*e_1 - v, N_0> > 0 at v = 0 and v = p_end), yielding psi_{q, L, u_0}(v) >= 0 on K_{u_0} and psi_{q, L, u_0}(p_end) = 0, so inf psi_{q, L, u_0} = 0. (2) Global qt-PL on K_{u_0}: For every v in K_{u_0} and every w in partial psi_tilde_{q, L, u_0}(v), ||w - (1/2)v||_2^2 >= 2*qt*psi_{q, L, u_0}(v) holds everywhere: (a) on int(K_{u_0}) with t_+(v) := <v - z_0, T_0>_+ = 0, ||e_1 - (1/2)v||_2^2 - 2*qt*psi(v) = ((1 + 2*qt)/4)*||v - 2*e_1||_2^2 - 2*qt*(1 + (qt/2)*L^2) >= 1 - (qt*L)^2 >= 0 (as v_1 <= 0); (b) on int(K_{u_0}) with t_+(v) > 0, exact algebraic cancellation eliminates t_+(v) identically, equating the margin to its value at z_0 + sigma(v)*N_0 in K_{u_0} cap {t_+ = 0}, which is >= 1 - (qt*L)^2 >= 0; (c) on the curved arc z_bar((0, u_0)) and tangent segment [z_0, p_end], projecting w - (1/2)v onto -T(u) (resp. -T_0) yields exact equality <w - (1/2)v, -T> = qt*(L - s) = sqrt(2*qt*psi(v)); (d) on the closing chord (0, p_end) with outward normal n_c, <w_0 - (1/2)v, n_c> = <e_1, n_c> + ((2*qt + 1)/2)*t_+<T_0, n_c> > 0 (since <T_0, n_c> >= 0 and p_{end,y} > 0), so adding normal-cone vectors strictly increases ||w - (1/2)v||_2; (e) at the corner v = 0, every w = e_1 - a*N(0) + b*n_c (a, b >= 0) satisfies <w, -T(0)> = qt*L + b*<p_end, N(0)>/||p_end||_2 >= qt*L = sqrt(2*qt*psi_0). By L1, f_{q, L, u_0} in F_q^{PL}(R^2) globally. (3) Exact Attainment: e_1 in partial psi_tilde_{q, L, u_0}(0) gives f_{q, L, u_0}(e_1) = 1/2 + (qt/2)*L^2 and grad f_{q, L, u_0}(e_1) = e_1. At x_1 = (1 - gamma)e_1, the strictly convex objective Q(v) := psi_tilde_{q, L, u_0}(v) + (1/4)||v||_2^2 - <x_1, v> + (1/2)||x_1||_2^2 satisfies at v* := z_0 + (s* - u_0)*T_0 in K_{u_0}: <grad Q(v*), T_0> = 0 and <grad Q(v*), N_0> > 0, so v* uniquely minimizes Q on K_{u_0} and f_{q, L, u_0}(x_1) = Q(v*) = E_exact(gamma, q, L). (4) Exact Maximum Attainment Across (0, 1) x (1, 2 - q): Since L -> E_exact(gamma, q, L)/(1/2 + (qt/2)*L^2) is continuous on [0, 1/qt] (with L -> 0+ limit (gamma - 1)^2 attained by f(x) = (1/2)*x_1^2), the supremum Phi(gamma, q) is a maximum and is attained identically by an explicit f in F_q^{PL}(R^2) for every (q, gamma) in (0, 1) x (1, 2 - q).

**Strategy**: Algebraic / Exact / Constructive

# Proof of Lemma L4 (Unified 2D Closed-Form Extremizer Family)

Fix $q \in (0, 1)$, $\tilde{q} := \frac{q}{1 - q} > 0$, $\gamma \in (1, 2 - q)$, and $L \in (0, 1/\tilde{q}]$. Recall from Lemma L2 the constants
$$A := 1 + \frac{\tilde{q}}{2} L^2, \qquad \alpha_q := \frac{2q}{1 + q} = \frac{2\tilde{q}}{2\tilde{q} + 1} \in (0, 1), \qquad c := \sqrt{\frac{\tilde{q}(\tilde{q} + \tfrac{1}{2})}{A}},$$
satisfying $\alpha_q A = \frac{2\tilde{q} + (\tilde{q} L)^2}{2\tilde{q} + 1} \le 1$ and $0 < cL = \sqrt{\frac{\tilde{q}^2 L^2 + \frac{\tilde{q}}{2}L^2}{1 + \frac{\tilde{q}}{2}L^2}} \le 1$ (with equality $cL = 1$ if and only if $L = 1/\tilde{q}$), together with the radius and polar angle functions on $s \in [0, L]$ ($\tau := L - s$):
$$\bar{R}(s) := 2\sqrt{A - \frac{\tilde{q}}{2}(L - s)^2}, \qquad \bar{R}'(s) = \frac{2\tilde{q}(L - s)}{\bar{R}(s)} \in [0, 1],$$
$$F(\tau) := \frac{\arcsin(c\tau)}{\sqrt{\alpha_q}} - \operatorname{atan2}\!\left(\sqrt{\alpha_q}\, c\tau,\, \sqrt{1 - c^2\tau^2}\right), \qquad \theta(s) := F(L) - F(L - s),$$
where $\operatorname{atan2}(\sqrt{\alpha_q}\sin\phi, \cos\phi)$ agrees with $\arctan\!\left(\frac{\sqrt{\alpha_q} c\tau}{\sqrt{1 - c^2\tau^2}}\right)$ for $c\tau < 1$ and extends continuously to $\frac{\pi}{2}$ at $c\tau = 1$. Let $x_0 := e_1 = (1, 0)$ and $x_1 := (1 - \gamma)e_1$.

---

## 0. Geometric Preliminaries, Cutoff Bounds, and Exact Characterization of $K_{u_0}$

### 0.1 Moving Frame, Curvature, and Projections

In polar coordinates centered at $2e_1 = (2, 0)$ with orthonormal frame $u_r(\theta) := (-\cos\theta, \sin\theta)$ and $u_\theta(\theta) := (\sin\theta, \cos\theta)$ (so $u_r' = u_\theta$, $u_\theta' = -u_r$), the obstacle curve from L2 is
$$\bar{z}(s) = 2e_1 + \bar{R}(s) u_r(\theta(s)) = \big(2 - \bar{R}(s)\cos\theta(s),\; \bar{R}(s)\sin\theta(s)\big), \qquad s \in [0, L],$$
with $\bar{z}(0) = (0, 0)$ (since $\bar{R}(0) = 2$ and $\theta(0) = 0$). Using $1 - \alpha_q = \frac{1}{2\tilde{q} + 1}$, $\sqrt{\alpha_q} c = \frac{\tilde{q}}{\sqrt{A}}$, and
$$1 - \bar{R}'(s)^2 = \frac{A - \tilde{q}(\tilde{q} + \tfrac{1}{2})\tau^2}{A - \frac{\tilde{q}}{2}\tau^2} = \frac{A(1 - c^2\tau^2)}{A - \frac{\tilde{q}}{2}\tau^2},$$
we obtain for all $s \in (0, L]$ ($\tau = L - s$):
$$\sigma_{\max}(s) := \bar{R}(s)\sqrt{1 - \bar{R}'(s)^2} = 2\sqrt{A}\sqrt{1 - c^2\tau^2} > 0, \qquad F'(\tau) = \frac{\sqrt{1 - \bar{R}'(s)^2}}{\bar{R}(s)} = \theta'(s) > 0.$$
Define the incidence angle $\beta(s) := \arcsin(\bar{R}'(s)) = \operatorname{atan2}\!\left(\sqrt{\alpha_q}\, c\tau,\, \sqrt{1 - c^2\tau^2}\right) \in [0, \frac{\pi}{2}]$ (with $\beta(0) = \arcsin(\tilde{q} L) \in (0, \frac{\pi}{2}]$) and heading angle
$$\eta(s) := \theta(s) - \beta(s) = F(L) - \frac{\arcsin(c(L - s))}{\sqrt{\alpha_q}} = \frac{\arcsin(cL) - \arcsin(c(L - s))}{\sqrt{\alpha_q}} - \arcsin(\tilde{q} L).$$
Then $\eta \in C([0, L]) \cap C^\infty((0, L])$ is strictly increasing with curvature
$$\kappa(s) := \eta'(s) = \frac{c}{\sqrt{\alpha_q}\sqrt{1 - c^2(L - s)^2}} = \frac{2\tilde{q} + 1}{\sigma_{\max}(s)} > 0 \qquad (s \in (0, L]).$$
Since $\bar{z}'(s) = \bar{R}'(s) u_r(\theta(s)) + \sqrt{1 - \bar{R}'(s)^2}\, u_\theta(\theta(s))$ on $(0, L]$ and $\sin\beta = \bar{R}'$, $\cos\beta = \sqrt{1 - \bar{R}'^2}$, expanding $\sin(\theta - \beta)$ and $\cos(\theta - \beta)$ yields the unit tangent and clockwise-rotated unit normal
$$T(s) = \big(\sin\eta(s),\, \cos\eta(s)\big), \qquad N(s) := \big(T_2(s),\, -T_1(s)\big) = \big(\cos\eta(s),\, -\sin\eta(s)\big),$$
which satisfy $T(s) \perp N(s)$, $T'(s) = \kappa(s) N(s)$, $N'(s) = -\kappa(s) T(s)$ on $(0, L]$, and the polar representation
$$N(s) = -\sqrt{1 - \bar{R}'(s)^2}\, u_r(\theta(s)) + \bar{R}'(s)\, u_\theta(\theta(s)).$$
Because $T \in C([0, L]; \mathbb{R}^2)$ (even when $L = 1/\tilde{q}$, where $\eta(0) = -\frac{\pi}{2}$, $T(0) = (-1, 0)$, and $N(0) = (0, 1)$), the Fundamental Theorem of Calculus gives $\bar{z}(s) = \int_0^s T(r)\,dr$, so $\bar{z} \in C^1([0, L]; \mathbb{R}^2)$ with $\bar{z}'(s) = T(s)$ for all $s \in [0, L]$. Furthermore, from $2e_1 - \bar{z}(s) = -\bar{R}(s) u_r(\theta(s))$, we record the two exact projection identities valid for every $s \in [0, L]$:
$$\langle 2e_1 - \bar{z}(s),\, T(s) \rangle = -\bar{R}(s)\bar{R}'(s) = -2\tilde{q}(L - s), \qquad \langle 2e_1 - \bar{z}(s),\, N(s) \rangle = \bar{R}(s)\sqrt{1 - \bar{R}'(s)^2} = \sigma_{\max}(s). \tag{0.1}$$

### 0.2 Verification of $0 < u_0 \le s^* < s_{\mathrm{vert}} < L$

At $s = 0$, $\eta(0) = -\arcsin(\tilde{q} L) \in [-\frac{\pi}{2}, 0)$. At $s = L$, since $F(0) = 0$ and $F'(\tau) > 0$ on $(0, L)$, we have $\eta(L) = F(L) > 0$, while $\sqrt{\alpha_q} F(L) = \arcsin(cL) - \delta < \arcsin(cL) \le \frac{\pi}{2}$ where $\delta := \sqrt{\alpha_q}\arcsin(\tilde{q} L) > 0$. Because $\eta$ is continuous and strictly increasing on $[0, L]$, it has a unique zero $s_{\mathrm{vert}}(L) \in (0, L)$:
$$s_{\mathrm{vert}}(L) := L - \frac{\sin(\arcsin(cL) - \delta)}{c} = 2L\sin^2\!\left(\frac{\delta}{2}\right) + \frac{\sqrt{1 - c^2 L^2}}{c}\sin\delta \in (0, L), \tag{0.2}$$
where $\eta(s_{\mathrm{vert}}) = 0$, $T(s_{\mathrm{vert}}) = (0, 1)$, $N(s_{\mathrm{vert}}) = (1, 0)$, and $\theta(s_{\mathrm{vert}}) = \beta(s_{\mathrm{vert}})$, so
$$\bar{z}_2(s_{\mathrm{vert}}) = \bar{R}(s_{\mathrm{vert}})\sin\beta(s_{\mathrm{vert}}) = \bar{R}(s_{\mathrm{vert}})\bar{R}'(s_{\mathrm{vert}}) = 2\tilde{q}(L - s_{\mathrm{vert}}) > 0.$$

Define on $[0, s_{\mathrm{vert}}]$:
$$g(s) := \langle \bar{z}(s) - x_1, N(s) \rangle, \qquad d(s) := \langle \bar{z}(s) - x_1, T(s) \rangle, \qquad H(s) := \frac{\tilde{q}}{2}(L - s)^2 + \frac{1}{2}\|\bar{z}(s) - x_1\|_2^2.$$
Then $H'(s) = d(s) - \tilde{q}(L - s)$ on $[0, s_{\mathrm{vert}}]$, and on $(0, s_{\mathrm{vert}}]$ we have $g' = -\kappa d$, $d' = 1 + \kappa g$, and $H'' = (\tilde{q} + 1) + \kappa g$. At the endpoints:
- $g(0) = (\gamma - 1)\sqrt{1 - \tilde{q}^2 L^2} \ge 0$, $d(0) = -(\gamma - 1)\tilde{q} L < 0$, $H'(0) = -\gamma \tilde{q} L < 0$;
- $d(s_{\mathrm{vert}}) = \bar{z}_2(s_{\mathrm{vert}}) = 2\tilde{q}(L - s_{\mathrm{vert}}) > 0$ and $H'(s_{\mathrm{vert}}) = +\tilde{q}(L - s_{\mathrm{vert}}) > 0$.

For $s \in (0, \min(\gamma - 1, s_{\mathrm{vert}}))$, $\|\bar{z}(s)\|_2 \le s < \gamma - 1$ gives $\bar{z}_1(s) - (1 - \gamma) > 0$, while $\bar{z}_2(s) = \int_0^s \cos\eta(r)\,dr > 0$, $N_1(s) = \cos\eta(s) > 0$, and $N_2(s) = -\sin\eta(s) > 0$, so $g(s) > 0$. Suppose $g$ vanishes somewhere on $(0, s_{\mathrm{vert}}]$, and let $u_{\mathrm{tan}} := \inf\{s \in (0, s_{\mathrm{vert}}] : g(s) = 0\} \in (0, s_{\mathrm{vert}}]$. On $(0, u_{\mathrm{tan}})$, $g > 0$ implies $d' = 1 + \kappa g > 1$, so $d$ is strictly increasing on $[0, u_{\mathrm{tan}}]$. If we had $d(u_{\mathrm{tan}}) \le 0$, then $d(s) < 0$ and hence $g'(s) = -\kappa(s)d(s) > 0$ on $(0, u_{\mathrm{tan}})$, giving $g(u_{\mathrm{tan}}) > g(0) \ge 0$, a contradiction. Therefore $d(u_{\mathrm{tan}}) > 0$. For every $s \in (u_{\mathrm{tan}}, s_{\mathrm{vert}}]$, since $g(u_{\mathrm{tan}}) = 0$, we have $\bar{z}(s) - x_1 = d(u_{\mathrm{tan}}) T(u_{\mathrm{tan}}) + \int_{u_{\mathrm{tan}}}^s T(\tau)\,d\tau$, and because $0 < \eta(s) - \eta(\tau) < \frac{\pi}{2}$ for $\tau \in [u_{\mathrm{tan}}, s)$ gives $\langle T(\tau), N(s) \rangle = \sin(\eta(\tau) - \eta(s)) < 0$, dotting with $N(s)$ yields $g(s) < 0$.

Thus $g$ has at most one zero $u_{\mathrm{tan}}$ in $(0, s_{\mathrm{vert}})$, existing if and only if $g(s_{\mathrm{vert}}) < 0$. Setting $s_{\mathrm{end}} := u_{\mathrm{tan}}$ if $g(s_{\mathrm{vert}}) < 0$ and $s_{\mathrm{end}} := s_{\mathrm{vert}}$ otherwise, we have $g > 0$ on $(0, s_{\mathrm{end}})$, so $H'' \ge \tilde{q} + 1 > 0$ on $(0, s_{\mathrm{end}}]$. Since $H'(0) < 0$, this yields the exhaustive dichotomy of L2:
- **Arc regime** ($H'(s_{\mathrm{end}}) \ge 0$, which automatically holds if $g(s_{\mathrm{vert}}) \ge 0$ since $H'(s_{\mathrm{vert}}) > 0$): $u_0 \in (0, s_{\mathrm{end}}] \cap (0, s_{\mathrm{vert}})$ is the unique root of $H'(u_0) = 0$ on $[0, s_{\mathrm{end}}]$, $g(u_0) \ge 0$, and $s^* = u_0 \in (0, s_{\mathrm{vert}})$.
- **Tangent regime** ($g(s_{\mathrm{vert}}) < 0$ and $H'(u_{\mathrm{tan}}) < 0$): $u_0 = u_{\mathrm{tan}} \in (0, s_{\mathrm{vert}})$ satisfies $g(u_0) = 0$, $H'(u_0) < 0$, and $s^* = u_0 - \frac{H'(u_0)}{\tilde{q} + 1} > u_0$. Integrating $H'' = (\tilde{q} + 1) + \kappa g$ over $[u_0, s_{\mathrm{vert}}]$ (where $\kappa \in C^\infty([u_0, s_{\mathrm{vert}}])$ is positive, $g < 0$ on $(u_0, s_{\mathrm{vert}}]$, and $H'(s_{\mathrm{vert}}) = \tilde{q}(L - s_{\mathrm{vert}}) > 0$) gives
  $$-H'(u_0) = (\tilde{q} + 1)(s_{\mathrm{vert}} - u_0) + \int_{u_0}^{s_{\mathrm{vert}}} \kappa(s) g(s)\,ds - \tilde{q}(L - s_{\mathrm{vert}}) < (\tilde{q} + 1)(s_{\mathrm{vert}} - u_0),$$
  so $s^* < s_{\mathrm{vert}}$ strictly.

Hence in all cases (unconditionally on $[0, s_{\mathrm{vert}}]$, independent of whether L2 sets $s_{\mathrm{cut}} = s_{\mathrm{vert}}$ or larger):
$$0 < u_0 \le s^* < s_{\mathrm{vert}} < L, \qquad -\frac{\pi}{2} \le \eta(0) < \eta(u) \le \eta(u_0) < 0 \quad \forall\, u \in (0, u_0], \tag{0.3}$$
with
$$H'(u_0) + (\tilde{q} + 1)(s^* - u_0) = 0, \qquad g(u_0) \ge 0, \qquad E_{\mathrm{exact}}(\gamma, q, L) = \frac{\tilde{q}}{2}(L - s^*)^2 + \frac{1}{2}\|z_0 + (s^* - u_0)T_0 - x_1\|_2^2. \tag{0.4}$$
In particular, on $(0, u_0]$: $T_1(u) = \sin\eta(u) < 0$, $T_2(u) = \cos\eta(u) > 0$, $N_1(u) = \cos\eta(u) > 0$, and $N_2(u) = -\sin\eta(u) > 0$. Integrating $\bar{z}(u) = \int_0^u T(r)\,dr$ gives $\bar{z}_1(u) < 0$ and $\bar{z}_2(u) > 0$ on $(0, u_0]$. Since $p_{\mathrm{end}} = z_0 + (L - u_0)T_0$ with $L - u_0 > 0$, $T_{0,1} < 0$, $T_{0,2} > 0$, the compact set $\bar{z}([0, u_0]) \cup [z_0, p_{\mathrm{end}}]$ lies in the closed convex quadrant $\{v \in \mathbb{R}^2 : v_1 \le 0,\, v_2 \ge 0\}$, so its convex hull $K_{u_0}$ is nonempty, compact (by Carathéodory's theorem), convex, and satisfies
$$z_{0,1} < 0,\quad z_{0,2} > 0, \qquad p_{\mathrm{end},1} < 0,\quad p_{\mathrm{end},2} > 0, \qquad K_{u_0} \subset \{v \in \mathbb{R}^2 : v_1 \le 0,\, v_2 \ge 0\}. \tag{0.5}$$

### 0.3 Exact Boundary, Convex Inequality Representation, and Normal Cones of $K_{u_0}$

Define the $C^1$ unit-speed concatenation $\gamma_{\mathrm{bdy}} : [0, L] \to \mathbb{R}^2$ by $\gamma_{\mathrm{bdy}}(s) := \bar{z}(s)$ for $s \in [0, u_0]$ and $\gamma_{\mathrm{bdy}}(s) := z_0 + (s - u_0) T_0$ for $s \in [u_0, L]$, with nondecreasing heading angle $\eta_{\mathrm{bdy}}(s) := \eta(\min(s, u_0)) \in [-\frac{\pi}{2}, \eta(u_0)]$, tangent $T_{\mathrm{bdy}}(s) := (\sin\eta_{\mathrm{bdy}}(s), \cos\eta_{\mathrm{bdy}}(s))$, and normal $N_{\mathrm{bdy}}(s) := (\cos\eta_{\mathrm{bdy}}(s), -\sin\eta_{\mathrm{bdy}}(s))$.

For any $r, s \in [0, L]$, since $0 \le \eta(u_0) - \eta(0) < \frac{\pi}{2}$ and $\eta_{\mathrm{bdy}}$ is nondecreasing:
$$\langle \gamma_{\mathrm{bdy}}(r) - \gamma_{\mathrm{bdy}}(s),\, N_{\mathrm{bdy}}(s) \rangle = \int_s^r \sin\!\big(\eta_{\mathrm{bdy}}(\tau) - \eta_{\mathrm{bdy}}(s)\big)\,d\tau \ge 0,$$
with strict inequality whenever $r > s$ and $s < u_0$, or whenever $r < \min(s, u_0)$. Taking $(r, s) = (L, 0)$ and $(r, s) = (0, u_0)$ gives:
$$\langle p_{\mathrm{end}}, N(0) \rangle > 0, \qquad \sigma(0) := \langle 0 - z_0, N_0 \rangle = -\langle z_0, N_0 \rangle = -\langle p_{\mathrm{end}}, N_0 \rangle > 0. \tag{0.6}$$
Similarly, for every $u \in [0, u_0]$, since $0 \le \eta(u_0) - \eta(r) < \frac{\pi}{2}$ on $(0, u_0]$ gives $\cos(\eta(u_0) - \eta(r)) > 0$:
$$t(\bar{z}(u)) := \langle \bar{z}(u) - z_0,\, T_0 \rangle = -\int_u^{u_0} \cos\!\big(\eta(u_0) - \eta(r)\big)\,dr \le 0, \tag{0.7}$$
with strict inequality for $u \in [0, u_0)$. In particular, $\langle z_0, T_0 \rangle = -t(0) > 0$, so $t_+(0) = 0$ and $t_+(\bar{z}(u)) = 0$ for all $u \in [0, u_0]$.

Set $\ell_c := \|p_{\mathrm{end}}\|_2 > 0$, and define the orthonormal chord basis
$$e_c := \frac{p_{\mathrm{end}}}{\ell_c} = (\sin\eta_c, \cos\eta_c), \qquad n_c := \frac{(p_{\mathrm{end},2}, -p_{\mathrm{end},1})}{\ell_c} = (\cos\eta_c, -\sin\eta_c),$$
where $\eta_c \in (-\frac{\pi}{2}, 0)$ by (0.5). Direct computation from (0.6) gives
$$\langle p_{\mathrm{end}}, N(0) \rangle = \ell_c \sin(\eta_c - \eta(0)) > 0, \qquad \sigma(0) = -\langle p_{\mathrm{end}}, N_0 \rangle = \ell_c \sin(\eta(u_0) - \eta_c) > 0.$$
Since $\eta(0), \eta_c, \eta(u_0) \in [-\frac{\pi}{2}, 0)$, this forces the strict angle ordering
$$-\frac{\pi}{2} \le \eta(0) < \eta_c < \eta(u_0) < 0,$$
and therefore $|\eta_{\mathrm{bdy}}(s) - \eta_c| < \frac{\pi}{2}$ uniformly for all $s \in [0, L]$ (even when $L = 1/\tilde{q}$, where $\eta(0) = -\frac{\pi}{2}$ and $\eta_c > -\frac{\pi}{2}$). Consequently:
$$\langle T_0, n_c \rangle = \sin(\eta(u_0) - \eta_c) = \frac{-\langle p_{\mathrm{end}}, N_0 \rangle}{\ell_c} = \frac{\sigma(0)}{\ell_c} > 0, \qquad \langle N_0, n_c \rangle = \cos(\eta(u_0) - \eta_c) = \frac{\langle z_0, T_0 \rangle + (L - u_0)}{\ell_c} > 0. \tag{0.8}$$

In the orthonormal chord coordinates $(x_c, y_c) := (\langle v, e_c \rangle, \langle v, n_c \rangle)$:
- Along $\gamma_{\mathrm{bdy}}(s)$, $x_c'(s) = \cos(\eta_{\mathrm{bdy}}(s) - \eta_c) > 0$ on $[0, L]$, so $s \mapsto x_c(s)$ is a $C^1$ diffeomorphism from $[0, L]$ onto $[0, \ell_c]$.
- Thus $\gamma_{\mathrm{bdy}}([0, L])$ is the graph $y_c = \zeta(x_c)$ of a $C^1$ function $\zeta : [0, \ell_c] \to \mathbb{R}$ with $\zeta(0) = \zeta(\ell_c) = 0$ and $\zeta'(x_c(s)) = \tan(\eta_{\mathrm{bdy}}(s) - \eta_c)$. Since $\zeta'$ is continuous, strictly increasing on $[0, x_c(u_0)]$, constant on $[x_c(u_0), \ell_c]$, with $\zeta'(0) < 0$ and $\zeta'(\ell_c) > 0$, $\zeta$ is $C^1$ and convex on $[0, \ell_c]$ with $\zeta(x_c) < 0$ on $(0, \ell_c)$.
- Extend $\zeta$ to a finite $C^1$ convex function $\tilde{\zeta} : \mathbb{R} \to \mathbb{R}$ by affine tangent rays $\tilde{\zeta}(x_c) := \zeta'(0)x_c > 0$ for $x_c < 0$ and $\tilde{\zeta}(x_c) := \zeta'(\ell_c)(x_c - \ell_c) > 0$ for $x_c > \ell_c$.
- Set $g_1(v) := \tilde{\zeta}(\langle v, e_c \rangle) - \langle v, n_c \rangle$ and $g_2(v) := \langle v, n_c \rangle$, both $C^1$ and convex on $\mathbb{R}^2$, and $D := \{v \in \mathbb{R}^2 : g_1(v) \le 0,\; g_2(v) \le 0\}$. Any $v \in D$ has $\tilde{\zeta}(x_c) \le y_c \le 0$, which forces $x_c \in [0, \ell_c]$ and $\zeta(x_c) \le y_c \le 0$. Hence $D$ is compact, convex, contains $\gamma_{\mathrm{bdy}}([0, L])$, and every $v \in D$ is a convex combination of $x_c e_c + \zeta(x_c) n_c \in \gamma_{\mathrm{bdy}}([0, L])$ and $x_c e_c \in [0, p_{\mathrm{end}}] \subseteq \operatorname{conv}\{0, p_{\mathrm{end}}\} \subseteq K_{u_0}$. Therefore
  $$K_{u_0} = \{v \in \mathbb{R}^2 : g_1(v) \le 0 \text{ and } g_2(v) \le 0\}. \tag{0.9}$$

Slater's condition holds strictly at $v_{\mathrm{int}} := \frac{\ell_c}{2} e_c + \frac{1}{2}\zeta(\ell_c/2) n_c$, where $g_1(v_{\mathrm{int}}) = g_2(v_{\mathrm{int}}) = \frac{1}{2}\zeta(\ell_c/2) < 0$. Applying the normal-cone intersection and smooth convex sublevel rules (Rockafellar, *Convex Analysis*, Thm. 23.8, Cor. 23.7.1, Cor. 23.8.1) yields $N_{K_{u_0}}(v) = \operatorname{cone}\{\nabla g_i(v) : i \in \{1, 2\},\, g_i(v) = 0\}$ for every $v \in K_{u_0}$. Here $\nabla g_2(v) = n_c$, and at $v = \gamma_{\mathrm{bdy}}(s)$ ($s \in [0, L]$):
$$\nabla g_1(\gamma_{\mathrm{bdy}}(s)) = \tan(\eta_{\mathrm{bdy}}(s) - \eta_c) e_c - n_c = \frac{\sin(\eta_{\mathrm{bdy}}(s) - \eta_c) e_c - \cos(\eta_{\mathrm{bdy}}(s) - \eta_c) n_c}{\cos(\eta_{\mathrm{bdy}}(s) - \eta_c)} = \frac{-N_{\mathrm{bdy}}(s)}{\cos(\eta_{\mathrm{bdy}}(s) - \eta_c)} \in \mathbb{R}_{>0}(-N_{\mathrm{bdy}}(s)).$$
Thus $K_{u_0}$ partitions into six disjoint pieces with exact normal cones:
1. $\operatorname{int}(K_{u_0})$ ($g_1 < 0, g_2 < 0$): $N_{K_{u_0}}(v) = \{0\}$;
2. Open curved arc $\bar{z}((0, u_0))$ ($g_1 = 0, g_2 < 0$): $N_{K_{u_0}}(\bar{z}(u)) = \{-a N(u) : a \ge 0\}$;
3. Join point and half-open tangent segment $[z_0, p_{\mathrm{end}})$ ($g_1 = 0, g_2 < 0$, $C^1$ at $z_0$): $N_{K_{u_0}}(v) = \{-a N_0 : a \ge 0\}$;
4. Open closing chord $(0, p_{\mathrm{end}})$ ($g_1 < 0, g_2 = 0$): $N_{K_{u_0}}(v) = \{b n_c : b \ge 0\}$;
5. Corner $v = 0$ ($g_1 = 0, g_2 = 0$): $N_{K_{u_0}}(0) = \{-a N(0) + b n_c : a, b \ge 0\}$;
6. Corner $v = p_{\mathrm{end}}$ ($g_1 = 0, g_2 = 0$): $N_{K_{u_0}}(p_{\mathrm{end}}) = \{-a N_0 + b n_c : a, b \ge 0\}$.

Finally, write $\tilde{\psi}_{q, L, u_0}(v) = \phi(v) + \iota_{K_{u_0}}(v)$, where $\phi(v) := \frac{\tilde{q}}{2}L^2 + v_1 + \frac{2\tilde{q} + 1}{4}(t_+(v))^2$ and $t_+(v) := \langle v - z_0, T_0 \rangle_+$. Because $r \mapsto (r_+)^2$ is finite, convex, and $C^1$ on $\mathbb{R}$ with derivative $2r_+$, $\phi$ is finite, convex, and $C^1$ on $\mathbb{R}^2$ with gradient $w_0(v) := \nabla\phi(v) = e_1 + \frac{2\tilde{q} + 1}{2} t_+(v) T_0$. Since $K_{u_0}$ is nonempty, compact, and convex, $\tilde{\psi}_{q, L, u_0}$ is closed proper convex with $\operatorname{dom}(\tilde{\psi}_{q, L, u_0}) = K_{u_0}$, and by Rockafellar's sum rule (Thm. 23.8, as $\operatorname{dom}(\phi) = \mathbb{R}^2$):
$$\partial \tilde{\psi}_{q, L, u_0}(v) = w_0(v) + N_{K_{u_0}}(v), \qquad w_0(v) = e_1 + \frac{2\tilde{q} + 1}{2} t_+(v) T_0 \qquad \forall\, v \in K_{u_0}. \tag{0.10}$$

---

## Proof of (1): Nonnegativity and Zero Infimum

By (0.1), $\langle 2e_1 - z_0, N_0 \rangle = \bar{R}(u_0)\sqrt{1 - \bar{R}'(u_0)^2} = \sigma_{\max}(u_0) > 0$. Consider the affine function $\sigma(v) := \langle v - z_0, N_0 \rangle$. Along $\bar{z}([0, u_0])$, $\frac{d}{du}\sigma(\bar{z}(u)) = \sin(\eta(u) - \eta(u_0)) < 0$ for $u \in [0, u_0)$, so $\sigma(\bar{z}(u))$ decreases strictly from $\sigma(0) > 0$ down to $\sigma(z_0) = 0$; along $[z_0, p_{\mathrm{end}}]$, $\sigma(v) = 0$ identically. Because $\sigma$ is affine and $K_{u_0} = \operatorname{conv}(\bar{z}([0, u_0]) \cup [z_0, p_{\mathrm{end}}])$, every $v \in K_{u_0}$ satisfies
$$0 = \sigma(p_{\mathrm{end}}) \le \sigma(v) \le \sigma(0).$$
Equivalently, $\langle 2e_1 - v, N_0 \rangle = \sigma_{\max}(u_0) - \sigma(v)$ attains its minimum on $K_{u_0}$ at $v = 0$ and its maximum at $v = p_{\mathrm{end}}$. At $v = p_{\mathrm{end}}$, $\langle 2e_1 - p_{\mathrm{end}}, N_0 \rangle = \sigma_{\max}(u_0) > 0$; at $v = 0$, by (0.3), $\langle 2e_1 - 0, N_0 \rangle = 2 N_{0,1} = 2\cos\eta(u_0) > 0$. Thus $\sigma_{\max}(u_0) - \sigma(v) \ge 2 N_{0,1} > 0$, proving
$$0 \le \sigma(v) \le \sigma(0) < \bar{R}(u_0)\sqrt{1 - \bar{R}'(u_0)^2} = \langle 2e_1 - z_0, N_0 \rangle \qquad \forall\, v \in K_{u_0}. \tag{1.1}$$

To prove $\psi_{q, L, u_0}(v) \ge 0$ on $K_{u_0}$, note that $v_1 - \frac{1}{4}\|v\|_2^2 = 1 - \frac{1}{4}\|v - 2e_1\|_2^2$, so
$$\psi_{q, L, u_0}(v) = A - \frac{1}{4}\|v - 2e_1\|_2^2 + \frac{2\tilde{q} + 1}{4}\big(t_+(v)\big)^2 \qquad (v \in K_{u_0}).$$
Split $K_{u_0}$ into $K_{u_0}^+ := \{v \in K_{u_0} : t(v) \ge 0\}$ and $K_{u_0}^- := \{v \in K_{u_0} : t(v) \le 0\}$:
- **On $K_{u_0}^+$**: Write $v = z_0 + t T_0 + \sigma N_0$ with $t = t_+(v) \ge 0$ and $\sigma = \sigma(v) \in [0, \sigma_{\max}(u_0))$. Using $\|z_0 - 2e_1\|_2^2 = \bar{R}(u_0)^2 = 4A - 2\tilde{q}(L - u_0)^2$ and (0.1):
  $$\|v - 2e_1\|_2^2 = 4A - 2\tilde{q}(L - u_0)^2 + 4\tilde{q}(L - u_0)t - 2\sigma_{\max}(u_0)\sigma + t^2 + \sigma^2.$$
  Substituting into $\psi_{q, L, u_0}(v)$ (with $-\frac{1}{4}t^2 + \frac{2\tilde{q} + 1}{4}t^2 = \frac{\tilde{q}}{2}t^2$) yields the exact identity for all $t \ge 0$, $\sigma \in \mathbb{R}$:
  $$\psi_{q, L, u_0}(z_0 + t T_0 + \sigma N_0) = \frac{\tilde{q}}{2}(L - u_0 - t)^2 + \frac{1}{4}\sigma\big(2\sigma_{\max}(u_0) - \sigma\big). \tag{1.2}$$
  By (1.1), $2\sigma_{\max}(u_0) - \sigma > \sigma_{\max}(u_0) > 0$, so both terms in (1.2) are nonnegative on $K_{u_0}^+$, with equality if and only if $t = L - u_0$ and $\sigma = 0$, i.e., $v = p_{\mathrm{end}}$. In particular, $\psi_{q, L, u_0}(p_{\mathrm{end}}) = 0$.
- **On $K_{u_0}^-$**: Here $t_+(v) = 0$, so $\psi_{q, L, u_0}(v) = A - \frac{1}{4}\|v - 2e_1\|_2^2$ is continuous and strictly concave on the compact convex set $K_{u_0}^-$. Let $v_{\min} \in \arg\min_{v \in K_{u_0}^-} \psi_{q, L, u_0}(v)$. By strict concavity, $v_{\min}$ is an extreme point of $K_{u_0}^-$.
  - If $t(v_{\min}) = 0$, then $v_{\min} \in K_{u_0}^+$ with $t = 0$, so (1.2) gives $\psi_{q, L, u_0}(v_{\min}) \ge \frac{\tilde{q}}{2}(L - u_0)^2 > 0$.
  - If $t(v_{\min}) < 0$, then $v_{\min}$ lies in the open halfspace $\{t < 0\}$ and is therefore an extreme point of $K_{u_0}$ itself. Since $K_{u_0} = \operatorname{conv}(\bar{z}([0, u_0]) \cup \{p_{\mathrm{end}}\})$, Carathéodory's theorem implies $v_{\min} \in \bar{z}([0, u_0]) \cup \{p_{\mathrm{end}}\}$. Since $t(p_{\mathrm{end}}) = L - u_0 > 0$, we must have $v_{\min} = \bar{z}(u)$ for some $u \in [0, u_0]$, where $\psi_{q, L, u_0}(\bar{z}(u)) = A - \frac{1}{4}\bar{R}(u)^2 = \frac{\tilde{q}}{2}(L - u)^2 \ge \frac{\tilde{q}}{2}(L - u_0)^2 > 0$.

Therefore $\psi_{q, L, u_0}(v) \ge 0$ on $K_{u_0}$ (and $+\infty$ outside $K_{u_0}$) with $\psi_{q, L, u_0}(p_{\mathrm{end}}) = 0$, so $\inf_{\mathbb{R}^2} \psi_{q, L, u_0} = 0$.

---

## Proof of (2): Global $\tilde{q}$-PL on $K_{u_0}$ and $f_{q, L, u_0} \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^2)$

We prove $\|w - \frac{1}{2}v\|_2^2 \ge 2\tilde{q}\,\psi_{q, L, u_0}(v)$ for every $v \in K_{u_0}$ and every $w \in \partial \tilde{\psi}_{q, L, u_0}(v) = w_0(v) + N_{K_{u_0}}(v)$. Define the smooth-gradient PL margin $M(v) := \|w_0(v) - \frac{1}{2}v\|_2^2 - 2\tilde{q}\,\psi_{q, L, u_0}(v)$.

### (a) Points $v \in K_{u_0}$ with $t_+(v) = 0$ and $w = w_0(v) = e_1$ (covering $\operatorname{int}(K_{u_0}) \cap \{t_+ = 0\}$)

When $t_+(v) = 0$, $w_0(v) = e_1$, $\|e_1 - \frac{1}{2}v\|_2^2 = \frac{1}{4}\|v - 2e_1\|_2^2$, and $\psi_{q, L, u_0}(v) = A - \frac{1}{4}\|v - 2e_1\|_2^2$. Since every $v \in K_{u_0}$ has $v_1 \le 0$ by (0.5), $\|v - 2e_1\|_2^2 = (v_1 - 2)^2 + v_2^2 \ge 4$, and using $\tilde{q} L \le 1$:
$$M(v) = \frac{1 + 2\tilde{q}}{4}\|v - 2e_1\|_2^2 - 2\tilde{q}\!\left(1 + \frac{\tilde{q}}{2}L^2\right) \ge (1 + 2\tilde{q}) - 2\tilde{q} - (\tilde{q} L)^2 = 1 - (\tilde{q} L)^2 \ge 0. \tag{2.1}$$

### (b) Points $v \in K_{u_0}$ with $t_+(v) > 0$ and $w = w_0(v)$ (covering $\operatorname{int}(K_{u_0}) \cap \{t_+ > 0\}$)

Write $v = z_0 + t T_0 + \sigma N_0 \in K_{u_0}$ with $t = t_+(v) > 0$ and $\sigma = \sigma(v) \ge 0$. From (0.10) and (0.1):
$$w_0(v) - \frac{1}{2}v = \frac{1}{2}(2e_1 - z_0) + \tilde{q} t T_0 - \frac{1}{2}\sigma N_0 = -\tilde{q}(L - u_0 - t)T_0 + \frac{1}{2}\big(\sigma_{\max}(u_0) - \sigma\big) N_0.$$
Squaring and subtracting $2\tilde{q}\,\psi_{q, L, u_0}(v)$ via (1.2), the $t$-dependent term $\tilde{q}^2(L - u_0 - t)^2$ cancels identically:
$$M(v) = \frac{1}{4}\big(\sigma_{\max}(u_0) - \sigma\big)^2 - \frac{\tilde{q}}{2}\sigma\big(2\sigma_{\max}(u_0) - \sigma\big) = M(v_0), \qquad v_0 := z_0 + \sigma N_0. \tag{2.2}$$
We show $v_0 \in K_{u_0} \cap \{t_+ = 0\}$. By (0.7), $\langle z_0, T_0 \rangle > 0$, so with $\lambda_0 := \frac{\langle z_0, T_0 \rangle}{\langle z_0, T_0 \rangle + (L - u_0)} \in (0, 1)$, the point $q_{\mathrm{cut}} := \lambda_0 p_{\mathrm{end}} \in (0, p_{\mathrm{end}}) \subset K_{u_0}$ satisfies $t(q_{\mathrm{cut}}) = 0$ and $\sigma_{\mathrm{cut}} := \sigma(q_{\mathrm{cut}}) = (1 - \lambda_0)\sigma(0) > 0$, hence $q_{\mathrm{cut}} = z_0 + \sigma_{\mathrm{cut}} N_0$. Since $v \in K_{u_0}$ and $q_{\mathrm{cut}} \in [0, p_{\mathrm{end}}]$, we have $\langle v, n_c \rangle \le 0$ and $\langle q_{\mathrm{cut}}, n_c \rangle = 0$. Expanding $v - q_{\mathrm{cut}} = t T_0 + (\sigma - \sigma_{\mathrm{cut}}) N_0$ and using (0.8) gives
$$0 \ge \langle v - q_{\mathrm{cut}}, n_c \rangle = t \underbrace{\langle T_0, n_c \rangle}_{> 0} + (\sigma - \sigma_{\mathrm{cut}})\underbrace{\langle N_0, n_c \rangle}_{> 0} \implies 0 \le \sigma < \sigma_{\mathrm{cut}}.$$
By convexity of $K_{u_0}$, $v_0 = z_0 + \sigma N_0 \in [z_0, q_{\mathrm{cut}}) \subset K_{u_0} \cap \{t_+ = 0\}$. Applying (2.1) to $v_0$ yields
$$M(v) = M(v_0) \ge 1 - (\tilde{q} L)^2 \ge 0. \tag{2.3}$$

### (c) Curved arc $\bar{z}((0, u_0))$ and tangent segment $[z_0, p_{\mathrm{end}}]$

- **Curved arc $v = \bar{z}(u)$, $u \in (0, u_0)$**: By (0.7), $t_+(v) = 0$, so $w = e_1 - a N(u)$ ($a \ge 0$) and $\psi(v) = \frac{\tilde{q}}{2}(L - u)^2$. By $N(u) \perp T(u)$ and (0.1):
  $$\left\langle w - \frac{1}{2}\bar{z}(u),\, -T(u) \right\rangle = -\frac{1}{2}\langle 2e_1 - \bar{z}(u), T(u) \rangle = \tilde{q}(L - u) = \sqrt{2\tilde{q}\,\psi_{q, L, u_0}(\bar{z}(u))},$$
  so Cauchy–Schwarz ($\|-T(u)\|_2 = 1$) gives $\|w - \frac{1}{2}\bar{z}(u)\|_2^2 \ge 2\tilde{q}\,\psi_{q, L, u_0}(\bar{z}(u))$.
- **Half-open tangent segment $v = z_0 + t T_0$, $t = s - u_0 \in [0, L - u_0)$ (including $z_0$)**: Here $\sigma(v) = 0$, $t_+(v) = t$, $\psi(v) = \frac{\tilde{q}}{2}(L - s)^2$ by (1.2), and $w = w_0(v) - a N_0$ ($a \ge 0$). By $N_0 \perp T_0$:
  $$\left\langle w - \frac{1}{2}v,\, -T_0 \right\rangle = \left\langle w_0(v) - \frac{1}{2}v,\, -T_0 \right\rangle = \tilde{q}(L - u_0 - t) = \tilde{q}(L - s) = \sqrt{2\tilde{q}\,\psi_{q, L, u_0}(v)},$$
  and Cauchy–Schwarz again yields $\|w - \frac{1}{2}v\|_2^2 \ge 2\tilde{q}\,\psi_{q, L, u_0}(v)$.
- **Endpoint corner $v = p_{\mathrm{end}}$**: By Part (1), $\psi_{q, L, u_0}(p_{\mathrm{end}}) = 0$, so $\|w - \frac{1}{2}p_{\mathrm{end}}\|_2^2 \ge 0 = 2\tilde{q}\,\psi_{q, L, u_0}(p_{\mathrm{end}})$ holds trivially for every $w \in \partial \tilde{\psi}_{q, L, u_0}(p_{\mathrm{end}})$ (with $\langle w - \frac{1}{2}p_{\mathrm{end}}, -T_0 \rangle = 0$ on the $-N_0$ face $w = w_0(p_{\mathrm{end}}) - a N_0$).

### (d) Open closing chord $(0, p_{\mathrm{end}})$

For $v = \lambda p_{\mathrm{end}}$ ($\lambda \in (0, 1)$), $\langle v, n_c \rangle = 0$ and $w = w_0(v) + b n_c$ ($b \ge 0$). Using (0.5) ($n_{c,1} = p_{\mathrm{end},2}/\ell_c > 0$) and (0.8) ($\langle T_0, n_c \rangle > 0$):
$$\left\langle w_0(v) - \frac{1}{2}v,\, n_c \right\rangle = \langle w_0(v), n_c \rangle = \langle e_1, n_c \rangle + \frac{2\tilde{q} + 1}{2} t_+(v) \langle T_0, n_c \rangle > 0.$$
Expanding the squared norm and applying (2.1) (if $t_+(v) = 0$) or (2.3) (if $t_+(v) > 0$) gives
$$\left\|w - \frac{1}{2}v\right\|_2^2 = \left\|w_0(v) - \frac{1}{2}v\right\|_2^2 + 2b\left\langle w_0(v) - \frac{1}{2}v,\, n_c \right\rangle + b^2 \ge \left\|w_0(v) - \frac{1}{2}v\right\|_2^2 \ge 2\tilde{q}\,\psi_{q, L, u_0}(v),$$
strictly increasing for $b > 0$.

### (e) Corner $v = 0$

At $v = 0$, $t_+(0) = 0$, $\psi_0 := \psi_{q, L, u_0}(0) = \frac{\tilde{q}}{2}L^2$, and $\partial \tilde{\psi}_{q, L, u_0}(0) = \{e_1 - a N(0) + b n_c : a, b \ge 0\}$. Direct computation gives $\langle e_1, -T(0) \rangle = -T_1(0) = \tilde{q} L$, $\langle N(0), -T(0) \rangle = 0$, and
$$\langle n_c, -T(0) \rangle = \frac{-p_{\mathrm{end},2} T_1(0) + p_{\mathrm{end},1} T_2(0)}{\ell_c} = \frac{\langle p_{\mathrm{end}}, N(0) \rangle}{\|p_{\mathrm{end}}\|_2} > 0 \qquad (\text{by } (0.6)).$$
Hence for every $w = e_1 - a N(0) + b n_c$ ($a, b \ge 0$):
$$\left\|w - \frac{1}{2}\cdot 0\right\|_2 \ge \langle w, -T(0) \rangle = \tilde{q} L + b \frac{\langle p_{\mathrm{end}}, N(0) \rangle}{\|p_{\mathrm{end}}\|_2} \ge \tilde{q} L = \sqrt{2\tilde{q}\,\psi_0},$$
so $\|w - \frac{1}{2}\cdot 0\|_2^2 \ge 2\tilde{q}\,\psi_0$.

### Global Membership via Lemma L1

Since $\tilde{\psi}_{q, L, u_0} = \psi_{q, L, u_0} + \frac{1}{4}\|\cdot\|_2^2$ is closed proper convex on $\mathbb{R}^2$, $\inf \psi_{q, L, u_0} = 0$ by Part (1), and $\|w - \frac{1}{2}v\|_2^2 \ge 2\tilde{q}\,\psi_{q, L, u_0}(v)$ holds for every $v \in K_{u_0} = \operatorname{dom}(\partial \tilde{\psi}_{q, L, u_0})$ and every $w \in \partial \tilde{\psi}_{q, L, u_0}(v)$ by (a)–(e), Lemma L1 yields $f_{q, L, u_0} \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^2)$ globally. (Explicitly, $h := \tilde{\psi}_{q, L, u_0} + \frac{1}{4}\|\cdot\|_2^2$ is $\frac{1}{2}$-strongly convex, so $f_{q, L, u_0}(x) = \frac{1}{2}\|x\|_2^2 - h^*(x)$ is everywhere Fréchet differentiable with $1$-Lipschitz gradient $\nabla f(x) = x - v(x)$, $\inf f = \inf \psi = 0$, and at the unique minimizer $v = v(x) \in K_{u_0}$, $w := x - \frac{1}{2}v \in \partial \tilde{\psi}(v)$ satisfies $\nabla f(x) = w - \frac{1}{2}v$ and $f(x) = \psi(v) + \frac{1}{2}\|\nabla f(x)\|_2^2$, whence $\|\nabla f(x)\|_2^2 \ge 2\tilde{q}\psi(v) \iff \|\nabla f(x)\|_2^2 \ge 2q f(x)$.)

---

## Proof of (3): Exact Attainment

For any $x \in \mathbb{R}^2$, expanding $\frac{1}{2}\|x - v\|_2^2 - \frac{1}{4}\|v\|_2^2 = \frac{1}{4}\|v\|_2^2 - \langle x, v \rangle + \frac{1}{2}\|x\|_2^2$ gives
$$f_{q, L, u_0}(x) = \inf_{v \in K_{u_0}} \left\{\tilde{\psi}_{q, L, u_0}(v) + \frac{1}{4}\|v\|_2^2 - \langle x, v \rangle + \frac{1}{2}\|x\|_2^2\right\},$$
whose objective is $\frac{1}{2}$-strongly convex, so its unique minimizer $v(x) \in K_{u_0}$ is characterized by $x - \frac{1}{2}v(x) \in \partial \tilde{\psi}_{q, L, u_0}(v(x))$, and $\nabla f_{q, L, u_0}(x) = x - v(x)$.

1. **At $x_0 = e_1$**: Since $0 \in K_{u_0}$, $t_+(0) = 0$, and $0 \in N_{K_{u_0}}(0)$, we have $e_1 = w_0(0) + 0 \in \partial \tilde{\psi}_{q, L, u_0}(0)$. Thus $v(e_1) = 0$ is the unique minimizer, giving
   $$\nabla f_{q, L, u_0}(e_1) = e_1 - 0 = e_1, \qquad f_{q, L, u_0}(e_1) = \psi_{q, L, u_0}(0) + \frac{1}{2}\|e_1\|_2^2 = \frac{1}{2} + \frac{\tilde{q}}{2}L^2 > 0,$$
   and single GD step $x_0 - \gamma \nabla f_{q, L, u_0}(x_0) = (1 - \gamma)e_1 = x_1$.

2. **At $x_1 = (1 - \gamma)e_1$**: Write $Q(v) := Q_0(v) + \iota_{K_{u_0}}(v)$, where the smooth $\frac{1}{2}$-strongly convex part on $\mathbb{R}^2$ is
   $$Q_0(v) := \phi(v) + \frac{1}{4}\|v\|_2^2 - \langle x_1, v \rangle + \frac{1}{2}\|x_1\|_2^2 = \frac{\tilde{q}}{2}L^2 + \frac{1}{2}(\gamma - 1)^2 + \gamma v_1 + \frac{1}{4}\|v\|_2^2 + \frac{2\tilde{q} + 1}{4}\big(t_+(v)\big)^2,$$
   with gradient $\nabla Q_0(v) = \gamma e_1 + \frac{1}{2}v + \frac{2\tilde{q} + 1}{2} t_+(v) T_0$. At $v^* := z_0 + (s^* - u_0)T_0$, (0.3) gives $t^* := s^* - u_0 \in [0, s_{\mathrm{vert}} - u_0) \subset [0, L - u_0)$, so $v^* \in [z_0, p_{\mathrm{end}}) \subset K_{u_0}$ with $t_+(v^*) = t^*$ and $\sigma(v^*) = 0$. Using $\gamma e_1 + \frac{1}{2}z_0 = (z_0 - x_1) + \frac{1}{2}(2e_1 - z_0)$:
   $$\nabla Q_0(v^*) = (z_0 - x_1) + \frac{1}{2}(2e_1 - z_0) + (\tilde{q} + 1)(s^* - u_0) T_0.$$
   Projecting onto $\{T_0, N_0\}$ via (0.1) and substituting (0.4):
   $$\langle \nabla Q_0(v^*), T_0 \rangle = d(u_0) - \tilde{q}(L - u_0) + (\tilde{q} + 1)(s^* - u_0) = H'(u_0) + (\tilde{q} + 1)(s^* - u_0) = 0,$$
   $$\langle \nabla Q_0(v^*), N_0 \rangle = g(u_0) + \frac{1}{2}\sigma_{\max}(u_0) \ge \frac{1}{2}\sigma_{\max}(u_0) > 0.$$
   Therefore, for every $v \in K_{u_0}$, since $\langle v - v^*, N_0 \rangle = \sigma(v) \ge 0$ by (1.1),
   $$\langle \nabla Q_0(v^*),\, v - v^* \rangle = \langle \nabla Q_0(v^*), N_0 \rangle\,\sigma(v) \ge 0.$$
   By strict convexity of $Q_0$ on $K_{u_0}$, $v^*$ is the unique global minimizer of $Q$ on $K_{u_0}$, and by (1.2) and (0.4):
   $$f_{q, L, u_0}(x_1) = Q(v^*) = \psi_{q, L, u_0}(v^*) + \frac{1}{2}\|x_1 - v^*\|_2^2 = \frac{\tilde{q}}{2}(L - s^*)^2 + \frac{1}{2}\|z_0 + (s^* - u_0)T_0 - x_1\|_2^2 = E_{\mathrm{exact}}(\gamma, q, L).$$

---

## Proof of (4): Exact Maximum Attainment Across $(0, 1) \times (1, 2 - q)$

Fix $(q, \gamma) \in (0, 1) \times (1, 2 - q)$ and define $R : [0, 1/\tilde{q}] \to \mathbb{R}$ by $R(L) := \frac{E_{\mathrm{exact}}(\gamma, q, L)}{\frac{1}{2} + \frac{\tilde{q}}{2}L^2}$ for $L \in (0, 1/\tilde{q}]$ and $R(0) := (\gamma - 1)^2$.

### Step 4.1: Minimax Representation of $E_{\mathrm{exact}}(\gamma, q, L)$

For any $L \in (0, 1/\tilde{q}]$, $u \in [0, s_{\mathrm{vert}}(L)]$, and $s \in [0, L]$, let $\gamma_{L, u}(s) := \bar{z}_L(s)$ for $s \le u$ and $\gamma_{L, u}(s) := \bar{z}_L(u) + (s - u) T_L(u)$ for $s \ge u$, and set
$$\tilde{G}_L(u, s) := \frac{\tilde{q}}{2}(L - s)^2 + \frac{1}{2}\|\gamma_{L, u}(s) - x_1\|_2^2, \qquad \Phi_L(u) := \min_{s \in [0, L]} \tilde{G}_L(u, s).$$
We prove that uniformly across both regimes:
$$E_{\mathrm{exact}}(\gamma, q, L) = \max_{u \in [0, s_{\mathrm{vert}}(L)]} \Phi_L(u). \tag{4.1}$$
Fix $L$ and drop the subscript $L$. Note $\tilde{G}(u, s) = H(s)$ on $s \in [0, u]$, while on $s \in [u, L]$, $G(u, s) := \tilde{G}(u, s)$ is strictly convex quadratic in $s$ with $\frac{\partial G}{\partial s}(u, s) = H'(u) + (\tilde{q} + 1)(s - u)$ and $\frac{\partial G}{\partial u}(u, s) = (s - u)\kappa(u) g(u)$ (for $u > 0$, using $\bar{z}'(u) - T(u) = 0$ and $T'(u) = \kappa(u) N(u)$).
- For any $r \in [0, u_0]$: $g \ge 0$ on $[0, u_0]$ gives $d' = 1 + \kappa g \ge 1$ on $(0, u_0]$, so by the Mean Value Theorem $d(r) \ge d(0) + r = -(\gamma - 1)\tilde{q} L + r$. Since $\gamma < 2 - q$ implies $(\gamma - 1)\tilde{q} < q < 1$, we have $-d(r) < qL - r < L - r$, so whenever $H'(r) < 0$, the unconstrained minimizer $s^*(r) := r - \frac{H'(r)}{\tilde{q} + 1} = r + \frac{\tilde{q}(L - r) - d(r)}{\tilde{q} + 1}$ satisfies $r < s^*(r) < L$.
- On $(0, u_0)$ (both regimes): $H'(r) < 0$ and $g(r) > 0$, so $s^*(r) \in (r, L)$ and $\frac{d}{dr} G(r, s^*(r)) = \frac{\partial G}{\partial r}(r, s^*(r)) = (s^*(r) - r)\kappa(r) g(r) > 0$. By continuity on $[0, u_0]$ (note $s^*(0) = \gamma q L \in (0, L)$ and $s^*(u_0) = s^*$), every $u \in [0, u_0)$ satisfies $\Phi(u) \le G(u, s^*(u)) < G(u_0, s^*(u_0)) = E_{\mathrm{exact}}$.
- At $u = u_0$: $H' < 0$ on $[0, u_0)$ gives $\min_{s \in [0, u_0]} H(s) = H(u_0) = G(u_0, u_0) \ge \min_{s \in [u_0, L]} G(u_0, s) = G(u_0, s^*) = E_{\mathrm{exact}}$, so $\Phi(u_0) = E_{\mathrm{exact}}$.
- For $u \in (u_0, s_{\mathrm{vert}}]$:
  - In the **arc regime**, $u_0 \in [0, u]$, so $\Phi(u) \le \tilde{G}(u, u_0) = H(u_0) = E_{\mathrm{exact}}$.
  - In the **tangent regime**, $H'(u_0) < 0 < H'(s_{\mathrm{vert}})$, so $r_1 := \inf\{r \in (u_0, s_{\mathrm{vert}}] : H'(r) \ge 0\} \in (u_0, s_{\mathrm{vert}})$ has $H' < 0$ on $[u_0, r_1)$ and $H'(r_1) = 0$. For every $r \in [u_0, s_{\mathrm{vert}}]$, writing $\bar{z}(r) - x_1 = d(u_0)T(u_0) + \int_{u_0}^r T(\tau)\,d\tau$ and noting $\langle T(\tau), T(r) \rangle = \cos(\eta(r) - \eta(\tau)) > 0$ gives $d(r) > 0$, hence $s^*(r) \in (r, L)$ on $[u_0, r_1)$. Since $g(r) < 0$ on $(u_0, r_1]$, $\frac{d}{dr} G(r, s^*(r)) = (s^*(r) - r)\kappa(r) g(r) < 0$ on $(u_0, r_1)$, so $G(r, s^*(r)) < E_{\mathrm{exact}}$ for all $r \in (u_0, r_1]$. Thus $\Phi(u) \le G(u, s^*(u)) < E_{\mathrm{exact}}$ for $u \in (u_0, r_1]$, and for $u \in [r_1, s_{\mathrm{vert}}]$ we have $\Phi(u) \le \tilde{G}(u, r_1) = H(r_1) = G(r_1, s^*(r_1)) < E_{\mathrm{exact}}$.

This establishes (4.1).

### Step 4.2: Continuity on $[0, 1/\tilde{q}]$ and $L \to 0^+$ Limit

Consider the compact triangle $T_{\mathrm{tri}} := \{(L, s) \in \mathbb{R}^2 : 0 \le L \le 1/\tilde{q},\; 0 \le s \le L\}$. On $T_{\mathrm{tri}}$:
- $A(L) = 1 + \frac{\tilde{q}}{2}L^2 \ge 1$ and $c(L) = \sqrt{\frac{\tilde{q}(\tilde{q} + 1/2)}{A(L)}} > 0$ are continuous on $[0, 1/\tilde{q}]$, with $0 \le c(L)(L - s) \le c(L)L \le 1$ and $0 \le \tilde{q} L \le 1$;
- $\bar{R}_L(s) = 2\sqrt{1 + \frac{\tilde{q}}{2}(L^2 - (L - s)^2)} \ge 2$, $\beta_L(s) = \arcsin\!\left(\frac{2\tilde{q}(L - s)}{\bar{R}_L(s)}\right)$, and $\eta_L(s) = \frac{\arcsin(c(L)L) - \arcsin(c(L)(L - s))}{\sqrt{\alpha_q}} - \arcsin(\tilde{q} L)$ are jointly continuous on $T_{\mathrm{tri}}$ (with $\bar{R}_0(0) = 2$, $\beta_0(0) = \eta_0(0) = 0$);
- hence $\bar{z}_L(s) = (2 - \bar{R}_L(s)\cos(\eta_L(s) + \beta_L(s)),\, \bar{R}_L(s)\sin(\eta_L(s) + \beta_L(s)))$ and $T_L(s) = (\sin\eta_L(s), \cos\eta_L(s))$ are jointly continuous on $T_{\mathrm{tri}}$ (with $\bar{z}_0(0) = 0$);
- by the second formula in (0.2), $L \mapsto s_{\mathrm{vert}}(L)$ extends continuously to $[0, 1/\tilde{q}]$ with $0 \le s_{\mathrm{vert}}(L) \le L$ and $s_{\mathrm{vert}}(0) = 0$.

Reparameterizing $(u, s) = (\hat{u}\,s_{\mathrm{vert}}(L),\, \hat{s} L)$ for $(\hat{u}, \hat{s}) \in [0, 1]^2$, both $(L, \hat{u}\,s_{\mathrm{vert}}(L))$ and $(L, \hat{s} L)$ map the compact cube $[0, 1/\tilde{q}] \times [0, 1]^2$ continuously into $T_{\mathrm{tri}}$. By the pasting lemma along the coincidence set $\{\hat{s} L = \hat{u}\,s_{\mathrm{vert}}(L)\}$, $\Psi(L, \hat{u}, \hat{s}) := \tilde{G}_L(\hat{u}\,s_{\mathrm{vert}}(L), \hat{s} L)$ is jointly continuous on $[0, 1/\tilde{q}] \times [0, 1]^2$, with $\Psi(0, \hat{u}, \hat{s}) \equiv \frac{1}{2}\|0 - x_1\|_2^2 = \frac{1}{2}(\gamma - 1)^2$. By uniform continuity on this compact cube, for every $\varepsilon > 0$ there exists $\delta > 0$ such that $|L_1 - L_2| < \delta \implies |\Psi(L_1, \hat{u}, \hat{s}) - \Psi(L_2, \hat{u}, \hat{s})| < \varepsilon$ for all $(\hat{u}, \hat{s}) \in [0, 1]^2$. Taking $\min_{\hat{s} \in [0, 1]}$ and then $\max_{\hat{u} \in [0, 1]}$ preserves the $\varepsilon$-bound, proving that $L \mapsto \max_{\hat{u} \in [0, 1]} \min_{\hat{s} \in [0, 1]} \Psi(L, \hat{u}, \hat{s})$ is continuous on $[0, 1/\tilde{q}]$, coincides with $E_{\mathrm{exact}}(\gamma, q, L)$ for $L \in (0, 1/\tilde{q}]$ by (4.1), and has limit $\frac{1}{2}(\gamma - 1)^2$ as $L \to 0^+$ (also directly visible from $\|v^*\|_2 \le s^* < L \implies \|v^* - x_1\|_2 \to \gamma - 1$ and $\frac{\tilde{q}}{2}(L - s^*)^2 \le \frac{\tilde{q}}{2}L^2 \to 0$). Dividing by the strictly positive continuous denominator $\frac{1}{2} + \frac{\tilde{q}}{2}L^2 \ge \frac{1}{2}$ shows that $R$ is continuous on $[0, 1/\tilde{q}]$ with $\lim_{L \to 0^+} R(L) = (\gamma - 1)^2 = R(0)$.

### Step 4.3: Exact Maximum Attainment

By the Weierstrass Extreme Value Theorem, $\Phi(\gamma, q) = \sup_{L \in (0, 1/\tilde{q}]} R(L) = \max_{L \in [0, 1/\tilde{q}]} R(L)$ is attained at some $L^* \in [0, 1/\tilde{q}]$:
- If $L^* \in (0, 1/\tilde{q}]$, then by Parts (1)–(3) the explicit function $f_{q, L^*, u_0} \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^2)$ at $x_0 = e_1$ satisfies $f_{q, L^*, u_0}(e_1) = \frac{1}{2} + \frac{\tilde{q}}{2}(L^*)^2 > 0$, $\nabla f_{q, L^*, u_0}(e_1) = e_1$, and
  $$\frac{f_{q, L^*, u_0}\big(e_1 - \gamma \nabla f_{q, L^*, u_0}(e_1)\big)}{f_{q, L^*, u_0}(e_1)} = \frac{E_{\mathrm{exact}}(\gamma, q, L^*)}{\frac{1}{2} + \frac{\tilde{q}}{2}(L^*)^2} = R(L^*) = \Phi(\gamma, q).$$
- If $L^* = 0$, then the explicit quadratic $f(x_1, x_2) := \frac{1}{2} x_1^2$ satisfies $\inf_{\mathbb{R}^2} f = 0$, $\|\nabla f(x) - \nabla f(y)\|_2 = |x_1 - y_1| \le \|x - y\|_2$, and $\|\nabla f(x)\|_2^2 = x_1^2 = 2f(x) \ge 2q f(x)$ (as $q \in (0, 1)$), so $f \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^2)$; at $x_0 = e_1$, $f(e_1) = \frac{1}{2} > 0$, $\nabla f(e_1) = e_1$, and
  $$\frac{f(e_1 - \gamma \nabla f(e_1))}{f(e_1)} = (\gamma - 1)^2 = R(0) = \Phi(\gamma, q).$$

Thus $\Phi(\gamma, q)$ is a maximum attained identically by an explicit $f \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^2)$ for every $(q, \gamma) \in (0, 1) \times (1, 2 - q)$. $\blacksquare$

---

## L5: Exact Phase Boundaries and Global Separation

**Statement**: For every q in (0, 1), define the exact algebraic critical step sizes gamma_crit^{NCVX}(q) := (1 + sqrt((9 - 7*q)/(1 + q)))/2 and gamma_crit^{CVX}(q) := (2*q - 1 + sqrt(1 + 4*q - 4*q^2))/(2*q), which are the unique roots in (1, 2 - q) of P_{ncvx}(gamma, q) := (1 + q)*gamma^2 - (1 + q)*gamma - 2*(1 - q) = 0 and P_{cvx}(gamma, q) := q*gamma^2 + (1 - 2*q)*gamma - 2*(1 - q) = 0 respectively. Then for every q in (0, 1): (1) Strict Phase Ordering: 2/(1 + q) < gamma_crit^{CVX}(q) < gamma_crit^{NCVX}(q) < 2 - q holds strictly everywhere on (0, 1) (proved algebraically via q*P_{ncvx}(gamma_crit^{CVX}(q), q) = (q - 1)*((1 + q)*gamma_crit^{CVX}(q) - 2) < 0, (9 - 7*q)*(1 + q) - (3 - q)^2 = 8*q*(1 - q) > 0, and (3 - 2*q)^2*(1 + q) - (9 - 7*q) = 4*q*(1 - q)^2 > 0). (2) Exact 5-Line Algebraic Upper Bound Above gamma_crit: For all d >= 1, all f in F_q^{PL}(R^d), and all L in [0, 1/qt], eliminating X(s) from the growing-sphere obstacle ||w(s) - 2*e_1||_2^2 >= 4 + 4*qt*L*s - 2*qt*s^2 via X(s) <= (1/4)||w(s)||_2^2 - qt*L*s + (qt/2)*s^2 and substituting ||w(s)||_2^2 <= s^2 into f(x_1) <= (qt/2)*(L - s)^2 + (1/2)*(||w(s)||_2^2 + 2*(gamma - 1)*X(s) + (gamma - 1)^2) at s = 2*gamma*q*L/((1 + q)*gamma + 1 - q) in [0, L] yields the exact identity f(x_1) - (gamma - 1)^2*f(x_0) <= -gamma*q*L^2 / (2*(1 - q)*((1 + q)*gamma + 1 - q)) * P_{ncvx}(gamma, q) <= 0 for all gamma in [gamma_crit^{NCVX}(q), 2 - q), proving Phi(gamma, q) = (gamma - 1)^2 identically on [gamma_crit^{NCVX}(q), 2 - q). Analogously, in the convex subclass (dropping (1/4)||w(s)||_2^2 and evaluating at s = gamma*q*L/(1 - q + gamma*q)) yields f(x_1) - (gamma - 1)^2*f(x_0) <= -gamma*q*L^2 / (2*(1 - q)*(1 - q + gamma*q)) * P_{cvx}(gamma, q) <= 0, proving rho_PL^{cvx}(gamma, q) = (gamma - 1)^2 identically for all gamma in [gamma_crit^{CVX}(q), 2 - q). (3) Global Strict Separation on (1, gamma_crit^{NCVX}(q)) (Falsification of 1D Quadratic Formula): (a) For all gamma in (1, gamma_crit^{NCVX}(q)), the exact L -> 0+ expansion J(gamma, q, L) := E_exact(gamma, q, L)/(1/2 + (qt/2)*L^2) = (gamma - 1)^2 - gamma*q*P_{ncvx}(gamma, q)*L^2 / ((1 - q)*((1 + q)*gamma + 1 - q)) + O(L^4) has strictly positive L^2 coefficient, proving Phi(gamma, q) > (gamma - 1)^2 strictly; (b) For all gamma in (1, 2/(1 + q)], the explicit C^3 strictly convex 2D perturbation f_delta(x, y) = psi_0(x) + (q/2)*y^2 - (1/2)*phi(x)*eta(y) around x_0 = (a, b) as a -> 0+ (with s_3 ramp eta) stays globally in F_q^{PL,cvx}(R^2) subset F_q^{PL}(R^2) and attains leading O(a^2) excess Delta_max = gamma*(1 - q)*(gamma - 1) > 0 over (1 - gamma*q)^2, proving Phi(gamma, q) >= rho_PL^{cvx}(gamma, q) > (1 - gamma*q)^2 strictly. Hence Phi(gamma, q) > max{1 - gamma*q, gamma - 1}^2 strictly on the entire open region {(q, gamma) : q in (0, 1), gamma in (1, gamma_crit^{NCVX}(q))}, and rho_PL(gamma, q) > rho_PL^{cvx}(gamma, q) strictly for every q in (0, 1) on [gamma_crit^{CVX}(q), gamma_crit^{NCVX}(q)).

**Strategy**: Algebraic / Exact / Constructive

# Proof of Lemma L5 (Exact Phase Boundaries and Global Separation)

Fix $q \in (0, 1)$ and set $\tilde{q} := \frac{q}{1 - q} > 0$, so that $1 + \tilde{q} = \frac{1}{1 - q}$, $\frac{\tilde{q}}{1 + \tilde{q}} = q$, and $\frac{1}{1 + \tilde{q}} = 1 - q$. Define the quadratic polynomials in $\gamma$:
$$
P_{\mathrm{ncvx}}(\gamma, q) := (1 + q)\gamma^2 - (1 + q)\gamma - 2(1 - q),
\qquad
P_{\mathrm{cvx}}(\gamma, q) := q\gamma^2 + (1 - 2q)\gamma - 2(1 - q).
$$

---

## 0. Root Formulas, Monotonicity, and Uniqueness in $(1, 2 - q)$

1. **Nonconvex polynomial $P_{\mathrm{ncvx}}(\gamma, q)$**: Its leading coefficient is $1 + q > 0$ and its discriminant is
   $$
   \Delta_{\mathrm{ncvx}}(q) = (1 + q)^2 + 8(1 + q)(1 - q) = (1 + q)(9 - 7q) > 0,
   $$
   since $1 + q \in (1, 2)$ and $9 - 7q \in (2, 9)$. Its two real roots are
   $$
   \gamma_{\pm}^{\mathrm{NCVX}}(q) = \frac{(1 + q) \pm \sqrt{(1 + q)(9 - 7q)}}{2(1 + q)} = \frac{1 \pm \sqrt{\frac{9 - 7q}{1 + q}}}{2}.
   $$
   Because $\frac{9 - 7q}{1 + q} - 1 = \frac{8(1 - q)}{1 + q} > 0$, we have $\sqrt{\frac{9 - 7q}{1 + q}} > 1$, so $\gamma_{-}^{\mathrm{NCVX}}(q) < 0 < 1 < \gamma_{+}^{\mathrm{NCVX}}(q) =: \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q)$. Moreover, for all $\gamma \ge 1$,
   $$
   \frac{\partial P_{\mathrm{ncvx}}}{\partial \gamma}(\gamma, q) = (1 + q)(2\gamma - 1) > 0,
   $$
   so $P_{\mathrm{ncvx}}(\cdot, q)$ is strictly increasing on $[1, \infty)$ with $P_{\mathrm{ncvx}}(1, q) = -2(1 - q) < 0$.

2. **Convex polynomial $P_{\mathrm{cvx}}(\gamma, q)$**: Its leading coefficient is $q > 0$ and its discriminant is
   $$
   \Delta_{\mathrm{cvx}}(q) = (1 - 2q)^2 + 8q(1 - q) = 1 + 4q - 4q^2 = 1 + 4q(1 - q) > 1 > 0.
   $$
   Its two real roots are
   $$
   \gamma_{\pm}^{\mathrm{CVX}}(q) = \frac{2q - 1 \pm \sqrt{1 + 4q - 4q^2}}{2q}.
   $$
   Since the product of the roots is $-\frac{2(1 - q)}{q} < 0$, we have $\gamma_{-}^{\mathrm{CVX}}(q) < 0 < \gamma_{+}^{\mathrm{CVX}}(q) =: \gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q)$. For all $\gamma \ge 1$,
   $$
   \frac{\partial P_{\mathrm{cvx}}}{\partial \gamma}(\gamma, q) = 2q\gamma + 1 - 2q = 1 + 2q(\gamma - 1) > 0,
   $$
   so $P_{\mathrm{cvx}}(\cdot, q)$ is strictly increasing on $[1, \infty)$ with $P_{\mathrm{cvx}}(1, q) = -(1 - q) < 0$, hence $\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q) > 1$.

Once we prove Part (1) below (showing $\frac{2}{1 + q} < \gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q) < \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q) < 2 - q$), it follows immediately from $1 < \frac{2}{1 + q}$ and strict monotonicity on $[1, \infty)$ that $\gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q)$ and $\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q)$ are the **unique** roots in $(1, 2 - q)$ of $P_{\mathrm{ncvx}}(\gamma, q) = 0$ and $P_{\mathrm{cvx}}(\gamma, q) = 0$ respectively, and moreover:
- $P_{\mathrm{ncvx}}(\gamma, q) < 0$ for $\gamma \in [1, \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q))$ and $P_{\mathrm{ncvx}}(\gamma, q) \ge 0$ for $\gamma \in [\gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q), 2 - q)$;
- $P_{\mathrm{cvx}}(\gamma, q) < 0$ for $\gamma \in [1, \gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q))$ and $P_{\mathrm{cvx}}(\gamma, q) \ge 0$ for $\gamma \in [\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q), 2 - q)$.

---

## 1. Strict Phase Ordering

We prove $1 < \frac{2}{1 + q} < \gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q) < \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q) < 2 - q$ for every $q \in (0, 1)$ by exact polynomial identities:

1. **Proof of $1 < \frac{2}{1 + q} < \gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q)$**:
   Since $q \in (0, 1)$, $1 + q < 2$, so $\frac{2}{1 + q} > 1$. Evaluating $P_{\mathrm{cvx}}$ at $\gamma = \frac{2}{1 + q}$ gives
   $$
   P_{\mathrm{cvx}}\!\left(\frac{2}{1 + q}, q\right)
   = \frac{4q + 2(1 - 2q)(1 + q) - 2(1 - q)(1 + q)^2}{(1 + q)^2}
   = \frac{4q + (2 - 2q - 4q^2) - (2 + 2q - 2q^2 - 2q^3)}{(1 + q)^2}
   = -\frac{2q^2(1 - q)}{(1 + q)^2} < 0.
   $$
   Since $P_{\mathrm{cvx}}(\cdot, q)$ is strictly increasing on $[1, \infty)$ and $P_{\mathrm{cvx}}(\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q), q) = 0$ with $\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q) > 1$, we obtain
   $$
   \frac{2}{1 + q} < \gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q).
   $$

2. **Proof of $\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q) < \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q)$**:
   Expanding directly yields the exact polynomial identity
   $$
   \begin{aligned}
   q P_{\mathrm{ncvx}}(\gamma, q) - (1 + q) P_{\mathrm{cvx}}(\gamma, q)
   &= \big[q(1 + q)\gamma^2 - q(1 + q)\gamma - 2q(1 - q)\big]
    - \big[q(1 + q)\gamma^2 + (1 + q)(1 - 2q)\gamma - 2(1 + q)(1 - q)\big] \\
   &= (1 + q)(q - 1)\gamma + 2(1 - q) \\
   &= (q - 1)\big((1 + q)\gamma - 2\big).
   \end{aligned}
   $$
   Evaluating at $\gamma = \gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q)$, where $P_{\mathrm{cvx}}(\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q), q) = 0$, gives
   $$
   q P_{\mathrm{ncvx}}\!\left(\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q), q\right)
   = (q - 1)\Big((1 + q)\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q) - 2\Big) < 0,
   $$
   because $q - 1 < 0$ and $(1 + q)\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q) - 2 > 0$ by Step 1. Dividing by $q > 0$ gives $P_{\mathrm{ncvx}}(\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q), q) < 0$. By strict monotonicity of $P_{\mathrm{ncvx}}(\cdot, q)$ on $[1, \infty)$ and $P_{\mathrm{ncvx}}(\gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q), q) = 0$, it follows that
   $$
   \gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q) < \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q).
   $$
   *(We also record the direct radical certificate for $\frac{2}{1 + q} < \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q)$: since $\frac{4}{1 + q} - 1 = \frac{3 - q}{1 + q} > 0$, we have $\frac{2}{1 + q} < \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q) \iff \frac{3 - q}{1 + q} < \sqrt{\frac{9 - 7q}{1 + q}} \iff (3 - q)^2 < (9 - 7q)(1 + q)$, which holds strictly via the exact identity $(9 - 7q)(1 + q) - (3 - q)^2 = (9 + 2q - 7q^2) - (9 - 6q + q^2) = 8q(1 - q) > 0$.)*

3. **Proof of $\gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q) < 2 - q$**:
   Since $q \in (0, 1)$, we have $2(2 - q) - 1 = 3 - 2q > 1 > 0$. Therefore,
   $$
   \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q) < 2 - q
   \iff \sqrt{\frac{9 - 7q}{1 + q}} < 3 - 2q
   \iff 9 - 7q < (3 - 2q)^2(1 + q).
   $$
   Expanding directly gives the exact identity
   $$
   (3 - 2q)^2(1 + q) - (9 - 7q)
   = (9 - 12q + 4q^2)(1 + q) - (9 - 7q)
   = (9 - 3q - 8q^2 + 4q^3) - (9 - 7q)
   = 4q - 8q^2 + 4q^3
   = 4q(1 - q)^2 > 0
   $$
   for all $q \in (0, 1)$. Thus $\gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q) < 2 - q$, completing the strict chain
   $$
   1 < \frac{2}{1 + q} < \gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q) < \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q) < 2 - q \qquad \forall\, q \in (0, 1).
   $$

---

## 2. Exact 5-Line Algebraic Upper Bound Above $\gamma_{\mathrm{crit}}$

Let $d \ge 1$, $f \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^d)$, $\gamma \in (1, 2 - q)$, and $x_0 \in \mathbb{R}^d$ with $f(x_0) > 0$. By $q$-PL at $x_0$, $\|\nabla f(x_0)\|_2 \ge \sqrt{2q f(x_0)} > 0$. Using translation, orthogonal rotation, and quadratic dilation $\tilde{f}(x) := \lambda^{-2} f(\lambda x)$ (which preserve $\mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^d)$, its convex subclass $\mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R}^d)$, and the ratio $f(x_1)/f(x_0)$), normalize without loss of generality so that
$$
x_0 = 0, \qquad \nabla f(0) = e_1, \qquad x_1 := x_0 - \gamma \nabla f(x_0) = -\gamma e_1.
$$
By $1$-smoothness and $\inf f = 0$, $0 \le f(-e_1) \le f(0) - \frac{1}{2}\|\nabla f(0)\|_2^2 = f(0) - \frac{1}{2}$, while $q$-PL at $0$ gives $f(0) \le \frac{1}{2q} = \frac{1}{2} + \frac{1}{2\tilde{q}}$. Hence there exists a unique $L \in [0, 1/\tilde{q}]$ such that
$$
f(x_0) = \frac{1}{2} + \frac{\tilde{q}}{2} L^2.
$$

- **Degenerate boundary $L = 0$**: Then $f(0) = \frac{1}{2}$ and $0 \le f(-e_1) \le f(0) - \frac{1}{2} = 0$, so $f(-e_1) = 0$ and $\nabla f(-e_1) = 0$ (as $f \ge 0$ is differentiable). By $1$-smoothness at $-e_1$,
  $$
  f(x_1) = f(-\gamma e_1) \le \frac{1}{2}\|-\gamma e_1 - (-e_1)\|_2^2 = \frac{1}{2}(\gamma - 1)^2 = (\gamma - 1)^2 f(x_0),
  $$
  so both target inequalities below hold identically with $L = 0$.

- **Main regime $L \in (0, 1/\tilde{q}]$**: Let $g(x) := \frac{1}{2}\|x\|_2^2 - f(x)$, which is $C^{1,1}$ and convex on $\mathbb{R}^d$ (since $\|\nabla f(x) - \nabla f(y)\|_2 \le \|x - y\|_2$ implies $\langle \nabla g(x) - \nabla g(y), x - y \rangle \ge 0$), with $z_0 := \nabla g(0) = -e_1$ and $g^*(z_0) = \sup_{y \in \mathbb{R}^d}\{\langle z_0, y \rangle - g(y)\} = -g(0) = f(0)$. By **Lemma L1 (Moreau Equivalence and Proximal Curve Reduction)**, $f(x) = \inf_{z \in \mathbb{R}^d} \left\{\psi(z) + \frac{1}{2}\|x - z\|_2^2\right\}$ for all $x \in \mathbb{R}^d$ (where the canonical generator $\psi(z) := g^*(z) - \frac{1}{2}\|z\|_2^2$ satisfies $\psi(z) + \frac{1}{2}\|z\|_2^2 = g^*(z)$ — and indeed any $\psi$ with Moreau envelope $f$ satisfies $\psi(z) + \frac{1}{2}\|z\|_2^2 \ge g^*(z)$ everywhere), with $\psi(z_0) = f(0) - \frac{1}{2} = \frac{\tilde{q}}{2} L^2$, and there exists a $1$-Lipschitz curve $z(s) = -e_1 + w(s)$ ($s \in [0, L]$) with $w(0) = 0$ (hence $\|w(s)\|_2 \le s$ for all $s \in [0, L]$) and $\psi(z(s)) \le \frac{\tilde{q}}{2}(L - s)^2$ for all $s \in [0, L]$. Writing $X(s) := \langle w(s), e_1 \rangle$, evaluating the Moreau infimum at $x_1 = -\gamma e_1$ yields, for every $s \in [0, L]$,
  $$
  f(x_1) \le \psi(z(s)) + \frac{1}{2}\|x_1 - z(s)\|_2^2
  \le \frac{\tilde{q}}{2}(L - s)^2 + \frac{1}{2}\Big(\|w(s)\|_2^2 + 2(\gamma - 1)X(s) + (\gamma - 1)^2\Big).
  \tag{2.1}
  $$

### 2.1 Nonconvex Class $\mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^d)$

Since $f$ is $1$-smooth, $-\|x - y\|_2^2 \le \langle \nabla f(x) - \nabla f(y), x - y \rangle \le \|x - y\|_2^2$, hence $g(x) = \frac{1}{2}\|x\|_2^2 - f(x)$ satisfies $0 \le \langle \nabla g(x) - \nabla g(y), x - y \rangle \le 2\|x - y\|_2^2$. Integrating $\frac{d}{dt}g(ty) - \langle z_0, y \rangle = \frac{1}{t}\langle \nabla g(ty) - \nabla g(0), ty \rangle \le 2t\|y\|_2^2$ over $t \in [0, 1]$ gives $g(y) \le g(0) + \langle z_0, y \rangle + \|y\|_2^2$ for all $y \in \mathbb{R}^d$. Taking the Fenchel conjugate directly yields
$$
g^*(z) = \sup_{y \in \mathbb{R}^d}\{\langle z, y \rangle - g(y)\}
\ge \sup_{y \in \mathbb{R}^d}\big\{\langle z - z_0, y \rangle - g(0) - \|y\|_2^2\big\}
= g^*(z_0) + \frac{1}{4}\|z - z_0\|_2^2.
$$
Evaluating at $z = z(s) = -e_1 + w(s)$ with $\psi(z) + \frac{1}{2}\|z\|_2^2 \ge g^*(z)$ and $\psi(z_0) + \frac{1}{2}\|z_0\|_2^2 = g^*(z_0)$ gives
$$
\psi(z(s)) + \frac{1}{2} - X(s) + \frac{1}{2}\|w(s)\|_2^2 \ge \psi(z_0) + \frac{1}{2} + \frac{1}{4}\|w(s)\|_2^2,
$$
and using $\psi(z(s)) - \psi(z_0) \le \frac{\tilde{q}}{2}(L - s)^2 - \frac{\tilde{q}}{2} L^2 = -\tilde{q} L s + \frac{\tilde{q}}{2} s^2$ yields the growing-sphere obstacle (matching L1/L2):
$$
\|w(s) - 2e_1\|_2^2 = \|w(s)\|_2^2 - 4X(s) + 4 \ge 4 + 4\tilde{q} L s - 2\tilde{q} s^2
\iff
X(s) \le \frac{1}{4}\|w(s)\|_2^2 - \tilde{q} L s + \frac{\tilde{q}}{2} s^2.
\tag{2.2}
$$
Now perform the 5-line elimination for any $\gamma \in (1, 2 - q)$ (so $\gamma - 1 > 0$) and any $s \in [0, L]$:
1. Substitute (2.2) into (2.1):
   $$
   f(x_1) \le \frac{\tilde{q}}{2}(L - s)^2 + \frac{1}{2}(\gamma - 1)^2 + \frac{\gamma + 1}{4}\|w(s)\|_2^2 + (\gamma - 1)\left(-\tilde{q} L s + \frac{\tilde{q}}{2} s^2\right).
   $$
2. Substitute $\|w(s)\|_2^2 \le s^2$ (valid since $\frac{\gamma + 1}{4} > 0$) and subtract $(\gamma - 1)^2 f(x_0) = \frac{1}{2}(\gamma - 1)^2 + \frac{\tilde{q}}{2}(\gamma - 1)^2 L^2$ (canceling $\frac{1}{2}(\gamma - 1)^2$ identically):
   $$
   \begin{aligned}
   f(x_1) - (\gamma - 1)^2 f(x_0)
   &\le \left(\frac{\gamma + 1}{4} + \frac{\gamma \tilde{q}}{2}\right) s^2 - \gamma \tilde{q} L s + \frac{\tilde{q}}{2}\big(1 - (\gamma - 1)^2\big) L^2 \\
   &= \frac{(1 + q)\gamma + 1 - q}{4(1 - q)} s^2 - \frac{\gamma q}{1 - q} L s + \frac{\gamma q (2 - \gamma)}{2(1 - q)} L^2 =: Q(s) - (\gamma - 1)^2 f(x_0),
   \end{aligned}
   \tag{2.3}
   $$
   where we used $\frac{\gamma + 1}{4} + \frac{\gamma q}{2(1 - q)} = \frac{(\gamma + 1)(1 - q) + 2\gamma q}{4(1 - q)} = \frac{(1 + q)\gamma + 1 - q}{4(1 - q)}$ and $1 - (\gamma - 1)^2 = \gamma(2 - \gamma)$.
3. Let $D_{\mathrm{ncvx}} := (1 + q)\gamma + 1 - q > 0$ and evaluate (2.3) at the exact unconstrained minimizer
   $$
   s_{\mathrm{ncvx}} := \frac{2\gamma q L}{(1 + q)\gamma + 1 - q}.
   $$
   Since $\gamma > 1$, $q \in (0, 1)$, and $D_{\mathrm{ncvx}} - 2\gamma q = (1 - q)(\gamma + 1) > 0$, we have $s_{\mathrm{ncvx}} \in [0, L]$ for all $L \ge 0$.
4. Completing the square at $s = s_{\mathrm{ncvx}}$ yields the exact algebraic identity:
   $$
   \begin{aligned}
   f(x_1) - (\gamma - 1)^2 f(x_0)
   &\le \left(\frac{\gamma q (2 - \gamma)}{2(1 - q)} - \frac{\gamma^2 q^2}{(1 - q) D_{\mathrm{ncvx}}}\right) L^2 \\
   &= \frac{\gamma q L^2}{2(1 - q) D_{\mathrm{ncvx}}} \Big[(2 - \gamma)\big((1 + q)\gamma + 1 - q\big) - 2\gamma q\Big] \\
   &= \frac{\gamma q L^2}{2(1 - q) D_{\mathrm{ncvx}}} \Big[-(1 + q)\gamma^2 + (1 + q)\gamma + 2(1 - q)\Big] \\
   &= -\frac{\gamma q L^2}{2(1 - q)\big((1 + q)\gamma + 1 - q\big)} P_{\mathrm{ncvx}}(\gamma, q).
   \end{aligned}
   \tag{2.4}
   $$
5. For every $\gamma \in [\gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q), 2 - q)$, we have $P_{\mathrm{ncvx}}(\gamma, q) \ge 0$, while $\gamma q L^2 \ge 0$ and $2(1 - q) D_{\mathrm{ncvx}} > 0$; hence $f(x_1) \le (\gamma - 1)^2 f(x_0)$. Taking the supremum over all $d \ge 1$, $f \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^d)$, and $x_0$ with $f(x_0) > 0$ gives $\rho_{\mathrm{PL}}(\gamma, q) \le (\gamma - 1)^2$. Conversely, the 1D convex quadratic $f(x) = \frac{1}{2}x^2 \in \mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R}) \subset \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R})$ (satisfying $\inf f = 0$, $f'' \equiv 1$, and $(f'(x))^2 = 2f(x) \ge 2q f(x)$) attains $f(1 - \gamma)/f(1) = (\gamma - 1)^2$ at $x_0 = 1$. Combining with **Lemmas L3 and L4** (which establish $\Phi(\gamma, q) = \rho_{\mathrm{PL}}(\gamma, q)$), we conclude
   $$
   \Phi(\gamma, q) = \rho_{\mathrm{PL}}(\gamma, q) = (\gamma - 1)^2 \qquad \forall\, q \in (0, 1),\; \gamma \in [\gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q), 2 - q).
   $$

### 2.2 Convex Subclass $\mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R}^d)$

Now assume $f \in \mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R}^d)$ (convex, $1$-smooth, $q$-PL, $\inf f = 0$). Then $0 \le \langle \nabla f(x) - \nabla f(y), x - y \rangle \le \|x - y\|_2^2$, so $g(x) = \frac{1}{2}\|x\|_2^2 - f(x)$ satisfies $0 \le \langle \nabla g(x) - \nabla g(y), x - y \rangle \le \|x - y\|_2^2$. Integrating $\frac{d}{dt}g(ty) - \langle z_0, y \rangle = \frac{1}{t}\langle \nabla g(ty) - \nabla g(0), ty \rangle \le t\|y\|_2^2$ over $t \in [0, 1]$ gives $g(y) \le g(0) + \langle z_0, y \rangle + \frac{1}{2}\|y\|_2^2$ for all $y \in \mathbb{R}^d$. Taking the Fenchel conjugate yields
$$
g^*(z) \ge \sup_{y \in \mathbb{R}^d}\left\{\langle z - z_0, y \rangle - g(0) - \frac{1}{2}\|y\|_2^2\right\} = g^*(z_0) + \frac{1}{2}\|z - z_0\|_2^2.
$$
Evaluating at $z = z(s) = -e_1 + w(s)$ gives $\psi(z(s)) + \frac{1}{2} - X(s) + \frac{1}{2}\|w(s)\|_2^2 \ge \psi(z_0) + \frac{1}{2} + \frac{1}{2}\|w(s)\|_2^2$, dropping the $\frac{1}{4}\|w(s)\|_2^2$ term completely:
$$
X(s) \le \psi(z(s)) - \psi(z_0) \le -\tilde{q} L s + \frac{\tilde{q}}{2} s^2 \qquad \forall\, s \in [0, L].
\tag{2.5}
$$
Substituting (2.5) and $\|w(s)\|_2^2 \le s^2$ into (2.1) and subtracting $(\gamma - 1)^2 f(x_0)$ gives, for every $s \in [0, L]$,
$$
\begin{aligned}
f(x_1) - (\gamma - 1)^2 f(x_0)
&\le \left(\frac{1}{2} + \frac{\gamma \tilde{q}}{2}\right) s^2 - \gamma \tilde{q} L s + \frac{\tilde{q}}{2}\gamma(2 - \gamma) L^2 \\
&= \frac{1 - q + \gamma q}{2(1 - q)} s^2 - \frac{\gamma q}{1 - q} L s + \frac{\gamma q (2 - \gamma)}{2(1 - q)} L^2.
\end{aligned}
$$
Set $D_{\mathrm{cvx}} := 1 - q + \gamma q > 0$ and evaluate at $s_{\mathrm{cvx}} := \frac{\gamma q L}{1 - q + \gamma q}$. Since $D_{\mathrm{cvx}} - \gamma q = 1 - q > 0$, we have $s_{\mathrm{cvx}} \in [0, L]$, and direct substitution yields the exact identity
$$
\begin{aligned}
f(x_1) - (\gamma - 1)^2 f(x_0)
&\le \left(\frac{\gamma q (2 - \gamma)}{2(1 - q)} - \frac{\gamma^2 q^2}{2(1 - q) D_{\mathrm{cvx}}}\right) L^2 \\
&= \frac{\gamma q L^2}{2(1 - q) D_{\mathrm{cvx}}}\Big[(2 - \gamma)(1 - q + \gamma q) - \gamma q\Big] \\
&= \frac{\gamma q L^2}{2(1 - q) D_{\mathrm{cvx}}}\Big[-q\gamma^2 + (2q - 1)\gamma + 2(1 - q)\Big] \\
&= -\frac{\gamma q L^2}{2(1 - q)(1 - q + \gamma q)} P_{\mathrm{cvx}}(\gamma, q).
\end{aligned}
$$
For every $\gamma \in [\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q), 2 - q)$, we have $P_{\mathrm{cvx}}(\gamma, q) \ge 0$, hence $f(x_1)/f(x_0) \le (\gamma - 1)^2$. Combined with the 1D convex quadratic $f(x) = \frac{1}{2}x^2 \in \mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R})$, this proves
$$
\rho_{\mathrm{PL}}^{\mathrm{cvx}}(\gamma, q) = (\gamma - 1)^2 \qquad \forall\, q \in (0, 1),\; \gamma \in [\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q), 2 - q).
$$

---

## 3. Global Strict Separation on $(1, \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q))$

### 3(a). Exact $L \to 0^+$ Expansion of $J(\gamma, q, L)$ and Strict Separation Over $(\gamma - 1)^2$

Fix $q \in (0, 1)$ and $\gamma \in (1, 2 - q)$, and define
$$
\beta(\gamma, q) := -\frac{\gamma q P_{\mathrm{ncvx}}(\gamma, q)}{(1 - q)\big((1 + q)\gamma + 1 - q\big)},
\qquad
Q(s_{\mathrm{ncvx}}) := (\gamma - 1)^2\left(\frac{1}{2} + \frac{\tilde{q}}{2} L^2\right) + \frac{1}{2}\beta(\gamma, q) L^2.
$$

1. **Exact Upper Side**: By **Lemma L4**, for every $L \in (0, 1/\tilde{q}]$ there exists $f \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^2)$ normalized with $f(x_0) = \frac{1}{2} + \frac{\tilde{q}}{2} L^2$ attaining $f(x_1) = E_{\mathrm{exact}}(\gamma, q, L)$. Since inequality (2.4) was proved for **all** $\gamma \in (1, 2 - q)$, it applies to this extremizer and gives
   $$
   E_{\mathrm{exact}}(\gamma, q, L) \le Q(s_{\mathrm{ncvx}}) \qquad \forall\, L \in (0, 1/\tilde{q}].
   \tag{3.1}
   $$

2. **Exact Lower Side via the Obstacle Curve $\bar{z}$**: Let $L \in (0, L_{\max}(q))$ where $L_{\max}(q) := \min(1/\tilde{q},\, \pi/2)$. Recall from **Lemma L2** the quantities $A := 1 + \frac{\tilde{q}}{2} L^2$, $\alpha_q := \frac{2q}{1 + q} \in (0, 1)$, $c := \sqrt{\frac{\tilde{q}(\tilde{q} + 1/2)}{A}}$, and for $s \in [0, L]$ ($\tau := L - s$):
   $$
   R_{\mathrm{bar}}(s) := 2\sqrt{A - \frac{\tilde{q}}{2}\tau^2},
   \qquad
   \Psi(\tau) := \frac{\arcsin(c\tau)}{\sqrt{\alpha_q}} - \arctan\!\left(\frac{\sqrt{\alpha_q}\,c\tau}{\sqrt{1 - c^2\tau^2}}\right),
   \qquad
   \theta(s) := \Psi(L) - \Psi(L - s),
   $$
   together with the obstacle curve $\bar{z}(s) = (x(s), y(s)) := \big(2 - R_{\mathrm{bar}}(s)\cos\theta(s),\; R_{\mathrm{bar}}(s)\sin\theta(s)\big)$.
   We verify every hypothesis of **Lemma L3** for $w = \bar{z}$ on $(0, L_{\max}(q))$:
   - Since $L < 1/\tilde{q}$, $1 - c^2\tau^2 \ge 1 - c^2 L^2 = \frac{1 - \tilde{q}^2 L^2}{A} > 0$, so $\Psi$ is $C^\infty$ on $[0, L]$. Differentiating with $\varphi = \arcsin(c\tau)$ and using $\frac{c(1 - \alpha_q)}{\sqrt{\alpha_q}} = \frac{1}{2\sqrt{A}}$ and $(1 - \alpha_q) c^2 = \frac{\tilde{q}}{2A}$ gives
     $$
     \Psi'(\tau) = \frac{\sqrt{1 - c^2\tau^2}}{2\sqrt{A}\left(1 - \frac{\tilde{q}}{2A}\tau^2\right)} = \frac{2\sqrt{A}\sqrt{1 - c^2\tau^2}}{R_{\mathrm{bar}}(s)^2} > 0.
     $$
   - Since $\dot{R}_{\mathrm{bar}}(s) = \frac{2\tilde{q}\tau}{R_{\mathrm{bar}}(s)} \ge 0$ and $\dot{\theta}(s) = \Psi'(\tau)$, we have the exact unit-speed identity
     $$
     \|\dot{\bar{z}}(s)\|_2^2 = \dot{R}_{\mathrm{bar}}(s)^2 + R_{\mathrm{bar}}(s)^2\dot{\theta}(s)^2 = \frac{4\tilde{q}^2\tau^2 + 4A(1 - c^2\tau^2)}{R_{\mathrm{bar}}(s)^2} = \frac{4A - 2\tilde{q}\tau^2}{R_{\mathrm{bar}}(s)^2} = 1,
     $$
     so $\bar{z}$ is $1$-Lipschitz, $\bar{z}(0) = (2 - 2\cos 0,\, 2\sin 0) = (0, 0)$, and $\|\bar{z}(s) - 2e_1\|_2 = R_{\mathrm{bar}}(s)$ for all $s \in [0, L]$.
   - Observe that $L_{\max}(q) \le \sqrt{2/\tilde{q}}$ for all $\tilde{q} > 0$ (for $\tilde{q} \ge \frac{1}{2}$, $\frac{1}{\tilde{q}} \le \sqrt{\frac{2}{\tilde{q}}}$; for $\tilde{q} < \frac{1}{2}$, $\frac{\pi}{2} < 2 < \sqrt{\frac{2}{\tilde{q}}}$). Hence for all $u \in [0, L]$, $\frac{\tilde{q}}{2A} u^2 \le \frac{\tilde{q} L^2 / 2}{1 + \tilde{q} L^2 / 2} \le \frac{1}{2}$, so $1 - \frac{\tilde{q}}{2A} u^2 \ge \frac{1}{2}$ and $0 < \Psi'(u) \le \frac{1}{2 \cdot 1 \cdot (1/2)} = 1$. Therefore,
     $$
     0 \le \theta(s) \le \theta(L) = \int_0^L \Psi'(u)\,du \le L < \frac{\pi}{2} \qquad \forall\, s \in [0, L].
     $$
     Consequently, $y(s) = R_{\mathrm{bar}}(s)\sin\theta(s) \ge 0$ (so $\bar{z}([0, L]) \subset \mathbb{R} \times [0, +\infty)$), and furthermore
     $$
     \dot{y}(s) = \dot{R}_{\mathrm{bar}}(s)\sin\theta(s) + R_{\mathrm{bar}}(s)\dot{\theta}(s)\cos\theta(s) > 0 \qquad \forall\, s \in [0, L].
     $$

   Applying **Lemma L3** to $w = \bar{z}$ yields
   $$
   \min_{s \in [0, L]} h(s) \le E_{\mathrm{exact}}(\gamma, q, L),
   \qquad
   h(s) := \frac{\tilde{q}}{2}(L - s)^2 + \frac{1}{2}\|\bar{z}(s) + (\gamma - 1)e_1\|_2^2.
   \tag{3.2}
   $$
   Because $\|\bar{z}(s) - 2e_1\|_2^2 = R_{\mathrm{bar}}(s)^2 = 4 + 4\tilde{q} L s - 2\tilde{q} s^2$ holds with **equality**, we have the exact identity $x(s) = \frac{1}{4}\|\bar{z}(s)\|_2^2 - \tilde{q} L s + \frac{\tilde{q}}{2} s^2$. Substituting this into $h(s)$ and comparing with $Q(s)$ from (2.3) gives the **exact** identity
   $$
   h(s) = Q(s) - \frac{\gamma + 1}{4}\big(s^2 - \|\bar{z}(s)\|_2^2\big) \qquad \forall\, s \in [0, L].
   \tag{3.3}
   $$
   To bound $s^2 - \|\bar{z}(s)\|_2^2$, differentiate $x(t) = \frac{1}{4}\|\bar{z}(t)\|_2^2 - \tilde{q} L t + \frac{\tilde{q}}{2} t^2$ and use $\|\bar{z}(t)\|_2 \le t$, $\|\dot{\bar{z}}(t)\|_2 = 1$:
   $$
   |\dot{x}(t)| = \left|\frac{1}{2}\langle \bar{z}(t), \dot{\bar{z}}(t) \rangle - \tilde{q}(L - t)\right|
   \le \frac{1}{2} t + \tilde{q}(L - t)
   \le C_q L,
   \qquad C_q := \max\!\left(\frac{1}{2}, \tilde{q}\right).
   $$
   Note that $C_q L < 1$ on $(0, L_{\max}(q))$ (if $\tilde{q} \ge \frac{1}{2}$, $C_q L = \tilde{q} L < 1$; if $\tilde{q} < \frac{1}{2}$, $C_q L = \frac{1}{2} L < \frac{\pi}{4} < 1$). Since $\dot{y}(t) > 0$ and $\dot{x}(t)^2 + \dot{y}(t)^2 = 1$,
   $$
   \dot{y}(t) = \sqrt{1 - \dot{x}(t)^2} \ge 1 - \dot{x}(t)^2 \ge 1 - C_q^2 L^2 \qquad \forall\, t \in [0, L].
   $$
   Integrating over $[0, s]$ gives $y(s) \ge s(1 - C_q^2 L^2) \ge 0$, whence $\|\bar{z}(s)\|_2^2 \ge y(s)^2 \ge s^2(1 - C_q^2 L^2)^2 \ge s^2(1 - 2 C_q^2 L^2)$ and
   $$
   0 \le s^2 - \|\bar{z}(s)\|_2^2 \le 2 C_q^2 s^2 L^2 \le 2 C_q^2 L^4 \qquad \forall\, s \in [0, L].
   $$
   Substituting into (3.3) and taking $\min_{s \in [0, L]}$ (noting $\min_{s \in [0, L]} Q(s) = Q(s_{\mathrm{ncvx}})$), we combine with (3.1)–(3.2) to obtain the non-asymptotic two-sided sandwich:
   $$
   Q(s_{\mathrm{ncvx}}) - \frac{\gamma + 1}{2} C_q^2 L^4 \le E_{\mathrm{exact}}(\gamma, q, L) \le Q(s_{\mathrm{ncvx}})
   \qquad \forall\, L \in (0, L_{\max}(q)).
   $$

3. **Exact Expansion and Strict Separation**: Dividing by $\frac{1}{2} + \frac{\tilde{q}}{2} L^2 = \frac{1}{2}(1 + \tilde{q} L^2)$ yields
   $$
   (\gamma - 1)^2 + \frac{\beta(\gamma, q) L^2 - (\gamma + 1) C_q^2 L^4}{1 + \tilde{q} L^2}
   \le J(\gamma, q, L)
   \le (\gamma - 1)^2 + \frac{\beta(\gamma, q) L^2}{1 + \tilde{q} L^2}
   \qquad \forall\, L \in (0, L_{\max}(q)).
   $$
   Subtracting $(\gamma - 1)^2 + \beta(\gamma, q) L^2$ from all three expressions gives
   $$
   \left|J(\gamma, q, L) - \Big((\gamma - 1)^2 + \beta(\gamma, q) L^2\Big)\right|
   \le \big(|\beta(\gamma, q)|\tilde{q} + (\gamma + 1) C_q^2\big) L^4,
   $$
   which proves the exact $L \to 0^+$ expansion
   $$
   J(\gamma, q, L) = (\gamma - 1)^2 - \frac{\gamma q P_{\mathrm{ncvx}}(\gamma, q)}{(1 - q)\big((1 + q)\gamma + 1 - q\big)} L^2 + O(L^4).
   $$
   For every $\gamma \in (1, \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q))$, Part (0) gives $P_{\mathrm{ncvx}}(\gamma, q) < 0$, so $\beta(\gamma, q) > 0$. Choosing any
   $$
   L \in \left(0,\, \min\!\left(L_{\max}(q),\; \sqrt{\frac{\beta(\gamma, q)}{(\gamma + 1) C_q^2}}\right)\right)
   $$
   ensures $\beta(\gamma, q) L^2 - (\gamma + 1) C_q^2 L^4 > 0$, hence $J(\gamma, q, L) > (\gamma - 1)^2$ strictly. By **Lemmas L3 and L4**,
   $$
   \Phi(\gamma, q) = \rho_{\mathrm{PL}}(\gamma, q) \ge \sup_{L \in (0, 1/\tilde{q}]} J(\gamma, q, L) > (\gamma - 1)^2
   \qquad \forall\, q \in (0, 1),\; \gamma \in (1, \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q)).
   \tag{3.4}
   $$

---

### 3(b). Explicit $C^3$ Strictly Convex 2D Perturbation on $\left(1, \frac{2}{1 + q}\right]$

Fix any $q \in (0, 1)$ and any $\gamma \in \left(1, \frac{2}{1 + q}\right]$. Note that $0 < \gamma q \le \frac{2q}{1 + q} < 1$, so $1 - \gamma q > 0$, and define
$$
b := \frac{1}{\sqrt{q}} > 1,
\qquad
m_q := \min(q, 1 - q) > 0,
\qquad
\Delta_{\max} := \gamma(1 - q)(\gamma - 1) > 0.
$$

#### Construction of $f_\delta(x, y)$
Let $s_3 : \mathbb{R} \to [0, 1]$ be the standard $C^3$ septic smoothstep ramp:
$$
s_3(t) := \begin{cases}
0, & t \le 0, \\
35 t^4 - 84 t^5 + 70 t^6 - 20 t^7, & t \in (0, 1), \\
1, & t \ge 1.
\end{cases}
$$
Direct differentiation on $(0, 1)$ gives
$$
s_3'(t) = 140 t^3(1 - t)^3,
\qquad
s_3''(t) = 420 t^2(1 - t)^2(1 - 2t),
\qquad
s_3'''(t) = 840 t(1 - t)(1 - 5t + 5t^2).
$$
All three derivatives vanish at $t = 0$ and $t = 1$, and $s_3(0) = 0$, $s_3(1) = 1$, $s_3(\frac{1}{2}) = \frac{1}{2}$, so $s_3 \in C^3(\mathbb{R})$. Furthermore, by AM–GM on $t(1 - t) \le \frac{1}{4}$:
- $0 \le s_3'(t) \le s_3'\!\left(\frac{1}{2}\right) = \frac{35}{16} < 3$ for all $t \in \mathbb{R}$;
- Setting $v := t(1 - t) \in [0, \frac{1}{4}]$, $(s_3''(t))^2 = 420^2 v^4(1 - 4v) \le 420^2 \left(\frac{4v + (1 - 4v)}{5}\right)^5 = \frac{420^2}{3125} = \frac{7056}{125} < 64$, so $|s_3''(t)| < 8$ for all $t \in \mathbb{R}$.

Let $\Phi_0(u) := \frac{u^2}{1 + u^2} \in C^\infty(\mathbb{R})$. For all $u \in \mathbb{R}$:
- $0 \le \Phi_0(u) < 1$ and $u^2 = (1 + u^2)\Phi_0(u) \ge \Phi_0(u)$;
- $\Phi_0'(u) = \frac{2u}{(1 + u^2)^2}$ satisfies $u\Phi_0'(u) = \frac{2}{1 + u^2}\Phi_0(u) \le 2\Phi_0(u)$ and $|\Phi_0'(u)| \le \frac{1}{1 + u^2} \le 1$ (since $2|u| \le 1 + u^2$);
- $\Phi_0''(u) = \frac{2(1 - 3u^2)}{(1 + u^2)^3}$ satisfies $-\frac{1}{2} \le \Phi_0''(u) \le 2$ via the exact sum-of-squares identities
  $$
  2(1 - 3u^2) + \frac{1}{2}(1 + u^2)^3 = \frac{1}{2}(u^2 - 1)^2(u^2 + 5) \ge 0,
  \qquad
  2(1 + u^2)^3 - 2(1 - 3u^2) = 2u^2(6 + 3u^2 + u^4) \ge 0.
  $$

Now for any parameter $\delta \in \left(0, \frac{1 - q}{8}\right]$, define explicitly:
$$
M_\delta := (1 - \delta)(1 - q - \delta) - (2 - q - 2\delta)\delta = (1 - q) - (4 - 2q)\delta + 3\delta^2,
$$
$$
w := w(\delta) := \frac{70\sqrt{q}\,\delta}{32 M_\delta - 35 q \delta},
\qquad
y_0 := b - \frac{w}{2},
\qquad
r := r(\delta) := \frac{w}{4}\sqrt{\frac{m_q}{\delta}}.
$$
Check well-posedness on $\delta \in \left(0, \frac{1 - q}{8}\right]$:
- Since $4 - 2q < 4$, $M_\delta > (1 - q) - 4\delta \ge \frac{1 - q}{2} > 0$, and $32 M_\delta - 35 q \delta > 16(1 - q) - \frac{35}{8}(1 - q) = \frac{93}{8}(1 - q) > 8(1 - q) > 0$. Thus $w > 0$ and $r > 0$.
- Moreover, $w < \frac{70\sqrt{q}\cdot \frac{1 - q}{8}}{8(1 - q)} = \frac{35}{32}\sqrt{q} < 2\sqrt{q} < 2\gamma\sqrt{q} = 2\gamma q b$, so
  $$
  y_0 = b - \frac{w}{2} > (1 - \gamma q) b =: y_1 > 0.
  \tag{3.5}
  $$
- By construction of $w$, we have the exact identities
  $$
  q\left(b + \frac{w}{2}\right)\frac{35\delta}{16 w}
  = \frac{35\sqrt{q}\,\delta}{16 w} + \frac{35 q \delta}{32}
  = \frac{32 M_\delta - 35 q \delta}{32} + \frac{35 q \delta}{32}
  = M_\delta,
  \qquad
  q b \delta \frac{35}{16 w} = M_\delta - \frac{35}{32} q \delta.
  \tag{3.6}
  $$

Define $f_\delta : \mathbb{R}^2 \to \mathbb{R}$ by
$$
f_\delta(x, y) := \psi_0(x) + \frac{q}{2} y^2 - \frac{1}{2}\phi(x)\eta(y),
\qquad
\psi_0(x) := \frac{1 - \delta}{2} x^2,
\quad
\phi(x) := \delta r^2 \Phi_0\!\left(\frac{x}{r}\right) = \frac{\delta x^2}{1 + (x/r)^2},
\quad
\eta(y) := s_3\!\left(\frac{y - y_0}{w}\right).
$$

#### Verification that $f_\delta \in C^3(\mathbb{R}^2) \cap \mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R}^2) \subset \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^2)$ globally

1. **Regularity**: Since $\psi_0, \phi \in C^\infty(\mathbb{R})$ and $\eta \in C^3(\mathbb{R})$, we have $f_\delta \in C^3(\mathbb{R}^2)$.

2. **Global Strict Convexity and Global $1$-Smoothness ($0 \prec \nabla^2 f_\delta(x, y) \prec I_2$ on $\mathbb{R}^2$)**:
   Writing $u := x/r$, the Hessian of $f_\delta$ at any $(x, y) \in \mathbb{R}^2$ is
   $$
   \nabla^2 f_\delta(x, y) = \begin{pmatrix}
   (1 - \delta) - \frac{1}{2}\delta \Phi_0''(u)\eta(y) & -\frac{1}{2}\delta r \Phi_0'(u)\eta'(y) \\
   -\frac{1}{2}\delta r \Phi_0'(u)\eta'(y) & q - \frac{1}{2}\delta r^2 \Phi_0(u)\eta''(y)
   \end{pmatrix}.
   $$
   Using $\eta(y) \in [0, 1]$, $|\eta'(y)| \le \frac{35}{16 w} < \frac{3}{w}$, $|\eta''(y)| < \frac{8}{w^2}$, $-\frac{1}{2} \le \Phi_0''(u) \le 2$, $0 \le \Phi_0(u) < 1$, $|\Phi_0'(u)| \le 1$, and $\delta \le \frac{1 - q}{8} < \frac{1}{8}$:
   - $f_{\delta, xx} \in \left[1 - 2\delta,\, 1 - \frac{3}{4}\delta\right]$, so $f_{\delta, xx} > \frac{3}{4} > 0$ and $1 - f_{\delta, xx} \ge \frac{3}{4}\delta > 0$.
   - $|f_{\delta, yy} - q| \le \frac{4\delta r^2}{w^2} = \frac{m_q}{4}$, so $f_{\delta, yy} \ge q - \frac{m_q}{4} \ge \frac{3}{4} q > 0$ and $1 - f_{\delta, yy} \ge (1 - q) - \frac{m_q}{4} \ge \frac{3}{4}(1 - q) > 0$.
   - $f_{\delta, xy}^2 \le \frac{1}{4}\delta^2 r^2 \cdot 1 \cdot \frac{9}{w^2} = \frac{9}{64}\delta m_q$.
   - Therefore, everywhere on $\mathbb{R}^2$:
     $$
     \det(\nabla^2 f_\delta) \ge \frac{3}{4}\cdot\frac{3}{4} q - \frac{9}{64}\delta m_q \ge \frac{9}{16} q - \frac{9}{64} q = \frac{27}{64} q > 0,
     $$
     $$
     \det(I_2 - \nabla^2 f_\delta) \ge \frac{3\delta}{4}\cdot\frac{3}{4}(1 - q) - \frac{9}{64}\delta m_q \ge \frac{9}{16}\delta(1 - q) - \frac{9}{64}\delta(1 - q) = \frac{27}{64}\delta(1 - q) > 0.
     $$
   By Sylvester's criterion, $0 \prec \nabla^2 f_\delta(x, y) \prec I_2$ for every $(x, y) \in \mathbb{R}^2$. Hence $f_\delta$ is globally strictly convex, and by the vector-valued Fundamental Theorem of Calculus $\|\nabla f_\delta(p) - \nabla f_\delta(p')\|_2 \le \int_0^1 \|\nabla^2 f_\delta(p' + t(p - p'))\|_{\mathrm{op}} \|p - p'\|_2\,dt \le \|p - p'\|_2$ for all $p, p' \in \mathbb{R}^2$, so $f_\delta$ is globally $1$-smooth.

3. **Global Infimum Normalization**:
   Since $y_0 > 0$, we have $\eta(0) = \eta'(0) = 0$, while $\psi_0(0) = \psi_0'(0) = \phi(0) = \phi'(0) = 0$. Thus $f_\delta(0, 0) = 0$ and $\nabla f_\delta(0, 0) = (0, 0)$. By global strict convexity, $(0, 0)$ is the unique global minimizer and $\inf_{\mathbb{R}^2} f_\delta = 0$.

4. **Global $q$-PL Inequality**:
   For arbitrary $(x, y) \in \mathbb{R}^2$ (with $u = x/r$), we have
   $$
   \partial_x f_\delta(x, y) = r\left[(1 - \delta) u - \frac{\delta}{2}\Phi_0'(u)\eta(y)\right],
   \qquad
   \partial_y f_\delta(x, y) = q y - \frac{\delta r^2}{2}\Phi_0(u)\eta'(y).
   $$
   Expanding $\|\nabla f_\delta(x, y)\|_2^2 - 2q f_\delta(x, y)$ cancels $q^2 y^2$ identically:
   $$
   \begin{aligned}
   \|\nabla f_\delta(x, y)\|_2^2 - 2q f_\delta(x, y)
   &= r^2\Bigg[\left((1 - \delta)u - \frac{\delta}{2}\Phi_0'(u)\eta(y)\right)^2 - q(1 - \delta)u^2 + q\delta\Phi_0(u)\eta(y) - q y \delta \Phi_0(u)\eta'(y)\Bigg] \\
   &\quad + \frac{\delta^2 r^4}{4}\Phi_0(u)^2\eta'(y)^2.
   \end{aligned}
   $$
   Dropping the nonnegative terms $\frac{\delta^2 r^4}{4}\Phi_0(u)^2\eta'(y)^2$ and $\frac{\delta^2 r^2}{4}\Phi_0'(u)^2\eta(y)^2$, and using $(1 - \delta)(1 - q - \delta) > 0$, $u^2 \ge \Phi_0(u)$, $u\Phi_0'(u) \le 2\Phi_0(u)$, $2 - q - 2\delta > 0$, and $\eta(y) \in [0, 1]$, we obtain:
   $$
   \begin{aligned}
   \|\nabla f_\delta(x, y)\|_2^2 - 2q f_\delta(x, y)
   &\ge r^2\Big[(1 - \delta)(1 - q - \delta) u^2 - (1 - \delta)\delta u \Phi_0'(u)\eta(y) + q\delta\Phi_0(u)\eta(y) - q y \delta \Phi_0(u)\eta'(y)\Big] \\
   &\ge r^2\Big[(1 - \delta)(1 - q - \delta) - (2 - q - 2\delta)\delta\eta(y) - q y \delta \eta'(y)\Big]\Phi_0(u) \\
   &\ge r^2\big(M_\delta - q y \delta \eta'(y)\big)\Phi_0(u).
   \end{aligned}
   $$
   - If $y \notin [y_0, y_0 + w] = [b - w/2, b + w/2]$, then $\eta'(y) = 0$ and $M_\delta - q y \delta \eta'(y) = M_\delta > 0$.
   - If $y \in [b - w/2, b + w/2]$, then $0 < y \le b + \frac{w}{2}$ and $0 \le \eta'(y) \le \frac{35}{16 w}$, so by (3.6),
     $$
     q y \delta \eta'(y) \le q\left(b + \frac{w}{2}\right)\frac{35\delta}{16 w} = M_\delta.
     $$
   Since $\Phi_0(u) \ge 0$, we conclude $\|\nabla f_\delta(x, y)\|_2^2 \ge 2q f_\delta(x, y)$ for all $(x, y) \in \mathbb{R}^2$. Hence $f_\delta \in \mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R}^2) \subset \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^2)$ for every $\delta \in \left(0, \frac{1 - q}{8}\right]$.

#### Leading $O(a^2)$ Excess Around $x_0 = (a, b)$ as $a \to 0^+$

Fix $\delta \in \left(0, \frac{1 - q}{8}\right]$ and evaluate a single GD step from $x_0 = (a, b)$ as $a \to 0^+$. Set $g_0 := 1 - \delta$ and $g_1 := 1 - \frac{3}{2}\delta$. Using $\eta(b) = s_3(\frac{1}{2}) = \frac{1}{2}$, $\eta'(b) = \frac{35}{16 w}$, $\phi(a) = \delta a^2 + O(a^4)$, and $\phi'(a) = 2\delta a + O(a^3)$:
- $f_\delta(x_0) = \frac{q}{2} b^2 + \frac{1}{2} g_1 a^2 + O(a^4) = \frac{1}{2} + \frac{1}{2} g_1 a^2 + O(a^4) > 0$ for all sufficiently small $a > 0$;
- $\partial_x f_\delta(x_0) = g_1 a + O(a^3)$ and $\partial_y f_\delta(x_0) = q b - \frac{1}{2}\delta\eta'(b) a^2 + O(a^4)$;
- $x_1 = x_0 - \gamma \nabla f_\delta(x_0) = (x_{1,x}, x_{1,y})$ has
  $$
  x_{1,x} = (1 - \gamma g_1) a + O(a^3),
  \qquad
  x_{1,y} = (1 - \gamma q) b + \frac{\gamma}{2}\delta\eta'(b) a^2 + O(a^4) = y_1 + \frac{\gamma}{2}\delta\eta'(b) a^2 + O(a^4).
  $$
By (3.5), $y_1 < y_0$; hence for all sufficiently small $a > 0$, we have $x_{1,y} < y_0$ and therefore $\eta(x_{1,y}) = 0$ identically! Thus
$$
\begin{aligned}
f_\delta(x_1)
&= \frac{1 - \delta}{2} x_{1,x}^2 + \frac{q}{2} x_{1,y}^2 \\
&= \frac{q}{2}(1 - \gamma q)^2 b^2 + \frac{1}{2}\Big[g_0(1 - \gamma g_1)^2 + \gamma(1 - \gamma q)\big(q b \delta \eta'(b)\big)\Big] a^2 + O(a^4).
\end{aligned}
$$
Subtracting $(1 - \gamma q)^2 f_\delta(x_0) = \frac{q}{2}(1 - \gamma q)^2 b^2 + \frac{1}{2}(1 - \gamma q)^2 g_1 a^2 + O(a^4)$ and dividing by $f_\delta(x_0) = \frac{1}{2} + O(a^2)$ gives
$$
\frac{f_\delta(x_1)}{f_\delta(x_0)} = (1 - \gamma q)^2 + \Delta(\delta)\, a^2 + O(a^4) \qquad (a \to 0^+),
$$
where, using (3.6) ($q b \delta \eta'(b) = M_\delta - \frac{35}{32} q \delta = (1 - q) - (4 - \frac{29}{32} q)\delta + 3\delta^2$),
$$
\Delta(\delta) := (1 - \delta)\!\left(1 - \gamma + \frac{3}{2}\gamma\delta\right)^2 - (1 - \gamma q)^2\!\left(1 - \frac{3}{2}\delta\right) + \gamma(1 - \gamma q)\!\left(1 - q - \left(4 - \frac{29}{32} q\right)\delta + 3\delta^2\right).
$$
Taking $\delta \to 0^+$ yields the exact leading excess limit
$$
\lim_{\delta \to 0^+} \Delta(\delta)
= (\gamma - 1)^2 - (1 - \gamma q)^2 + \gamma(1 - \gamma q)(1 - q)
= (\gamma - 1)^2 - (1 - \gamma q)(1 - \gamma)
= \gamma(1 - q)(\gamma - 1) = \Delta_{\max} > 0.
$$
Explicitly, for every $\delta \in \left(0, \frac{1 - q}{8}\right]$, using $\gamma \in (1, 2)$ and $1 - \gamma q \in (0, 1)$:
- $(1 - \delta)\!\left(1 - \gamma + \frac{3}{2}\gamma\delta\right)^2 - (1 - \gamma)^2 = -(\gamma - 1)(4\gamma - 1)\delta + 3\gamma(\gamma - 1)\delta^2 + \frac{9}{4}\gamma^2\delta^2(1 - \delta) \ge -7\delta$;
- $-(1 - \gamma q)^2(-\frac{3}{2}\delta) = \frac{3}{2}(1 - \gamma q)^2\delta \ge 0$;
- $\gamma(1 - \gamma q)\!\left[-\left(4 - \frac{29}{32} q\right)\delta + 3\delta^2\right] \ge -2 \cdot 1 \cdot 4\delta = -8\delta$.

Summing gives $\Delta(\delta) \ge \Delta_{\max} - 15\delta$. In particular, choosing the explicit positive parameter $\delta := \frac{\Delta_{\max}}{30} = \frac{\gamma(1 - q)(\gamma - 1)}{30}$ satisfies $\delta < \frac{2(1 - q)}{30} = \frac{1 - q}{15} < \frac{1 - q}{8}$ and $\Delta(\delta) \ge \frac{1}{2}\Delta_{\max} > 0$. Therefore, for all sufficiently small $a > 0$,
$$
\Phi(\gamma, q) = \rho_{\mathrm{PL}}(\gamma, q) \ge \rho_{\mathrm{PL}}^{\mathrm{cvx}}(\gamma, q) \ge \frac{f_\delta(x_0 - \gamma \nabla f_\delta(x_0))}{f_\delta(x_0)} > (1 - \gamma q)^2 \qquad \forall\, q \in (0, 1),\; \gamma \in \left(1, \frac{2}{1 + q}\right].
\tag{3.7}
$$

---

### 3(c). Global Falsification of the 1D Quadratic Formula and Nonconvex-vs-Convex Separation

1. **Strict Separation on $\{(q, \gamma) : q \in (0, 1),\; \gamma \in (1, \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q))\}$**:
   For all $q \in (0, 1)$ and $\gamma \in (1, 2 - q)$, we have $\gamma - 1 > 0$ and $1 - \gamma q > 1 - (2 - q)q = (1 - q)^2 > 0$, so $\max\{1 - \gamma q, \gamma - 1\}^2 = \max\{(1 - \gamma q)^2, (\gamma - 1)^2\}$, with $(1 - \gamma q) - (\gamma - 1) = 2 - (1 + q)\gamma$.
   - If $\gamma \in \left(1, \frac{2}{1 + q}\right]$, then $\max\{1 - \gamma q, \gamma - 1\}^2 = (1 - \gamma q)^2$, and (3.7) yields $\Phi(\gamma, q) \ge \rho_{\mathrm{PL}}^{\mathrm{cvx}}(\gamma, q) > (1 - \gamma q)^2 = \max\{1 - \gamma q, \gamma - 1\}^2$.
   - If $\gamma \in \left(\frac{2}{1 + q}, \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q)\right)$ (nonempty by Part (1)), then $\max\{1 - \gamma q, \gamma - 1\}^2 = (\gamma - 1)^2$, and (3.4) yields $\Phi(\gamma, q) > (\gamma - 1)^2 = \max\{1 - \gamma q, \gamma - 1\}^2$.

   Hence $\Phi(\gamma, q) > \max\{1 - \gamma q, \gamma - 1\}^2$ strictly everywhere on $\{(q, \gamma) : q \in (0, 1),\; \gamma \in (1, \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q))\}$.

2. **Strict Nonconvex-vs-Convex Separation on $[\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q), \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q))$**:
   By Part (1), for every $q \in (0, 1)$ the interval $[\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q), \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q))$ is nonempty and contained in both $[\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q), 2 - q)$ and $(1, \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q))$. Combining Part (2) (convex subclass) and (3.4) (nonconvex class) yields
   $$
   \rho_{\mathrm{PL}}(\gamma, q) = \Phi(\gamma, q) > (\gamma - 1)^2 = \rho_{\mathrm{PL}}^{\mathrm{cvx}}(\gamma, q)
   \qquad \forall\, q \in (0, 1),\; \gamma \in \big[\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q),\, \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q)\big).
   $$
   $\square$

---

## L6: Zero-Float Rational Separation and Convex-Nonconvex Gap

**Statement**: Execute Tier-1 Dual-Stack Zero-Float certification (Stack A: pure-Python fractions.Fraction exact rational arithmetic with zero IEEE-754 floats; Stack B: independent high-precision directed-rounding decimal.Decimal outward interval arithmetic) verifying: (1) Zero-Float Rational Counterexamples Refuting the 1D Quadratic Rate across all three sub-regimes of (1, gamma_crit^{NCVX}(q)): certify explicit rational d = 2 witnesses in F_q^{PL}(R^2) (proving global 1-smoothness, inf f = 0, global q-PL, and strict inequality f(x_1)/f(x_0) > max{1 - gamma*q, gamma - 1}^2) below the cusp at (q=1/2, gamma=6/5) (strictly > 4/25 via C^3 rational ramp), at the cusp at (q=1/2, gamma=4/3) (strictly > 1/9 via Pythagorean-arc convex rational witness > 0.160 and rationalized nonconvex witness > 0.180) and (q=1/4, gamma=8/5) (strictly > 9/25 via Pythagorean-arc > 0.409 and nonconvex witness > 0.465), and strictly above the cusp at (q=1/2, gamma=7/5) (strictly > 4/25) and (q=1/2, gamma=71/50) (strictly > (21/50)^2 = 0.1764, strictly exceeding gamma_crit^{CVX}(1/2) = sqrt(2) and certifying strict nonconvex-vs-convex separation at a single rational point); (2) Dual-Stack Directed-Rounding Outward-Interval Verification of Exact Formula Phi(gamma, q) and Benchmarks: certify outward-rounded Decimal intervals for Phi(gamma, q) at canonical points across Regime 1, Regime 2, and Regime 3 (including Phi(4/3, 1/2) in [0.1825615, 0.1825616] vs convex [0.162991, 0.162992] vs 1/9; Phi(8/5, 1/4) in [0.4699246, 0.4699248] vs convex [0.414006, 0.414007] vs 9/25; Phi(71/50, 1/2) in [0.1919428, 0.1919430] vs convex exact (21/50)^2 = 0.1764; below-cusp Regime 2 detachment Phi(11/10, 1/2) in [0.2118018, 0.2118020] vs (9/20)^2 = 0.2025) and certify 1D exactness rho_PL^{(d=1)}(gamma, q) = max{1 - gamma*q, gamma - 1}^2 for all (q, gamma) in (0, 1) x (0, 2) (confirming d = 2 is the exact sharp dimension threshold).

**Strategy**: Candidate A (Algebraic / Exact / Constructive — scripts/fuzz_L6_c1_r2_a.py): Passed every adversarial check with zero flaws. Independent remote audit (scripts/attack_L6_c1_r2.py, exit 0, 84.7s) verified: (1) full end-to-end execution of scripts/fuzz_L6_c1_r2_a.py (55.2s) under BOTH decimal.Inexact and decimal.Rounded default-context traps with 0 traps triggered (whereas Candidate B's scripts/fuzz_L6_c1_r2_b.py failed under the trap at lines 593-594 where unary `-rem_c` / `-rem_s` silently rounded 30-digit Decimal remainder bounds inward to 28 digits under default ROUND_HALF_EVEN); (2) 0 containment errors on 150-digit Fraction/int, extreme near-square sqrt, negative/straddling atan/asin/sin_cos, and max observed theta.hi = 1.570796 < pi.lo; (3) independent from-scratch exact Fraction + 50,000-point R^2 verification of all 7 rational d=2 witnesses (C^3 ramp at (1/2,6/5), 2 convex Pythagorean-arc polygons, 4 single-piece nonconvex polygons); (4) independent 60-digit mpmath ground-truth confirmation of all Regime 1/2/3 benchmarks and adversarial B&B box soundness across 11 peak/transition/endpoint boxes, confirming that true continuum Phi(71/50, 1/2) = 0.19194307639874... lies in [0.1919430762, 0.1919430899] (+7.64e-8 above the blueprint's 0.1919430 which encloses the L=4/5 slice 0.1919429888...) while strictly separating from exact CVX (21/50)^2 = 0.1764; and (5) airtight 1D exactness proof (with a minor parenthetical wording polish applied to Lemma 1.2 in clean_verified_proof).

# Proof of Lemma L6 (Zero-Float Rational Separation and Convex–Nonconvex Gap)

We establish Lemma L6 in four sections:
- **Section 0** specifies the Tier-1 Dual-Stack Zero-Float certification architecture (`scripts/fuzz_L6_c1_r2_a.py`), documenting the exact outward-rounding invariants of Stack A (`fractions.Fraction` + `math.isqrt`) and Stack B (post-verified directed-rounding `decimal.Decimal` with global default-context `Inexact` trapping, independently audited under both `Inexact` and `Rounded` traps).
- **Section 1** proves three self-contained finite-certificate theorems (a globally $C^3(\mathbb{R}^2)$ convex rational ramp witness, an all-pairs $O(N^2)$ strict convex polygon theorem for Pythagorean-arc convex witnesses, and a single-piece concave-quadratic polygon theorem for nonconvex witnesses) and certifies seven explicit rational $d = 2$ counterexamples refuting $\max\{1 - \gamma q, \gamma - 1\}^2$ across all three sub-regimes of $(1, \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q))$, including strict nonconvex-vs-convex separation at the single rational point $(q, \gamma) = (1/2, 71/50)$.
- **Section 2** executes full Dual-Stack global continuum branch-and-bound (B&B) certification of $\Phi(\gamma, q)$ and $\Phi^{\mathrm{CVX}}(\gamma, q)$ over $L \in (0, 1/\tilde{q}]$ across Regimes 1, 2, and 3 (combining elementary analytic small-$L$ certificates on $(0, L_{\min}]$ and Lemma L5 with outward-rounded MVT centered-form B&B on $[L_{\min}, 1/\tilde{q}]$), including transparent resolution of the $+7.64 \times 10^{-8}$ statement-level precision discrepancy at $(q, \gamma) = (1/2, 71/50)$.
- **Section 3** proves exactness in dimension $d = 1$: $\rho_{\mathrm{PL}}^{(d=1)}(\gamma, q) = \max\{1 - \gamma q, \gamma - 1\}^2$ for all $(q, \gamma) \in (0, 1) \times (0, 2)$, confirming that $d = 2$ is the exact sharp dimension threshold.

Throughout, for $q \in (0, 1)$ we write $\tilde{q} := \frac{q}{1 - q} > 0$, $\alpha_q := \frac{2q}{1 + q} = \frac{2\tilde{q}}{1 + 2\tilde{q}} \in (0, 1)$, and denote the 2D cross product by $(a_1, a_2) \times (b_1, b_2) := a_1 b_2 - a_2 b_1$.

---

## 0. Tier-1 Dual-Stack Zero-Float Certification Architecture

All numerical, algebraic, geometric, and continuum inequalities below are certified independently by two completely separate zero-float arithmetic stacks in `scripts/fuzz_L6_c1_r2_a.py` (which enforces an AST startup self-audit proving 0 float literals, 0 `float()` calls, 0 non-`isqrt` `math.*` calls, and 0 imports of `mpmath`/`numpy`/`scipy`/`sympy`/`torch`/`cmath`):

1. **Stack A (`QInterval` — Pure Exact Rational + Integer `isqrt` Outward Intervals)**:
   Every interval $[l, u] \subset \mathbb{R}$ is stored as exact `fractions.Fraction` endpoints with $l \le u$. Outward dyadic compression at scale $S = 2^{96}$ uses exact integer floor/ceiling division:
   $$\lfloor p/q \rfloor_S := \frac{\lfloor p S / q \rfloor}{S} \le \frac{p}{q} \le \frac{-\lfloor -p S / q \rfloor}{S} =: \lceil p/q \rceil_S.$$
   Square roots of $r = p/q \ge 0$ are computed strictly outward via integer `isqrt`: with $n := \operatorname{isqrt}(\lfloor p S^2 / q \rfloor)$, we have $n^2 q \le p S^2$, so $(n/S)^2 \le r$; letting $n_+ := n$ if $n^2 q = p S^2$ and $n_+ := n + 1$ otherwise, the integer strict inequality $(n+1)^2 \ge \lfloor p S^2 / q \rfloor + 1 > p S^2 / q$ implies $(n_+/S)^2 \ge r$.
2. **Stack B (`DInterval` — Independent Directed-Rounding `decimal.Decimal` Outward Intervals)**:
   All arithmetic uses explicit 40-digit contexts `CTX_LO` (`ROUND_FLOOR`) and `CTX_HI` (`ROUND_CEILING`). Critically:
   - **Global Default-Context Inexact Trap**: Setting `decimal.getcontext().traps[decimal.Inexact] = True` (and verified end-to-end with `decimal.getcontext().traps[decimal.Rounded] = True`) guarantees that zero raw `Decimal` operations occur under the default 28-digit `ROUND_HALF_EVEN` context. Unary negation uses exact bit-level `Decimal.copy_negate()`. Every MVT offset $[a, b] - L_m$ uses `(CTX_LO.subtract(a, L_m), CTX_HI.subtract(b, L_m))`.
   - **Post-Verified Directed-Rounding Square Root**: Because Python's `decimal` module implements the General Decimal Arithmetic Specification in which `Context.sqrt()` unconditionally uses `ROUND_HALF_EVEN` regardless of `ROUND_FLOOR`/`ROUND_CEILING`, Stack B never trusts `Context.sqrt()` for rounding direction. Instead, `d_sqrt_lo(a)` initializes $r$ from `CTX_LO.sqrt(a)` and decrements `r = CTX_LO.next_minus(r)` until `CTX_HI.multiply(r, r) <= a` (certifying exact real $r^2 \le \operatorname{mul}_{\uparrow}(r, r) \le a \implies r \le \sqrt{a}$), and `d_sqrt_hi(a)` initializes $r$ from `CTX_HI.sqrt(a)` and increments `r = CTX_HI.next_plus(r)` until `CTX_LO.multiply(r, r) >= a` (certifying exact real $r^2 \ge \operatorname{mul}_{\downarrow}(r, r) \ge a \implies r \ge \sqrt{a}$).
3. **Transcendental Primitives & Independent Cross-Audit**:
   Both stacks independently implement monotonic outward `atan` (odd symmetry $\operatorname{atan}(-x) = -\operatorname{atan}(x)$, inversion $\frac{\pi}{2} - \operatorname{atan}(1/x)$ for $x > 1$, three outward half-angle reductions $x \mapsto \frac{x}{1 + \sqrt{1 + x^2}}$ into $[0, \tan(\pi/32)] \subset [0, 0.1]$, and strictly alternating Taylor partial sums), Machin's formula $\pi = 16\operatorname{atan}(1/5) - 4\operatorname{atan}(1/239)$, singularity-free `asin` ($\operatorname{atan}(x/\sqrt{1-x^2})$ for $x \le 7/10$, $\frac{\pi}{2} - \operatorname{atan}(\sqrt{1-x^2}/x)$ for $x \in (7/10, 1]$), and Lagrange-remainder-bounded `sin`/`cos` on $[0, \pi]$ (during full certification, $\max \theta_{\mathrm{hi}} \approx 1.5708 < \pi_{\mathrm{lo}}$). Startup self-tests and independent high-precision `mpmath` audits confirmed 0 containment errors across 150-digit rational conversions, extreme near-square roots, negative/straddling `atan`/`asin`, and `sin`/`cos` evaluations.

---

## 1. Zero-Float Rational $d = 2$ Counterexamples Across All Three Sub-Regimes

### 1.1 Below the Cusp at $(q = 1/2, \gamma = 6/5)$: Globally $C^3(\mathbb{R}^2)$ Convex Rational Ramp Witness

The 1D quadratic rate at $(q, \gamma) = (1/2, 6/5)$ (strictly below $\gamma_{\mathrm{cusp}}(1/2) = 4/3$) is $(1 - \frac{6}{5}\cdot\frac{1}{2})^2 = \frac{4}{25} = 0.16$.

**Theorem 1.1 (Direct Globally $C^3(\mathbb{R}^2)$ Convex Rational Ramp Counterexample).**
Fix exact rational parameters $c := \frac{19}{20}$, $H := \frac{1}{500}$, and $R := 5$. Let
$$S_2(t) := 10 t^3 - 15 t^4 + 6 t^5, \qquad S_3(t) := 35 t^4 - 84 t^5 + 70 t^6 - 20 t^7 \qquad (t \in [0, 1])$$
be the unique quintic $C^2$ and septic $C^3$ Hermite smoothsteps, satisfying $S_2(0)=S_2'(0)=S_2''(0)=0$, $S_2(1)=1$, $S_2'(1)=S_2''(1)=0$, and $S_3(0)=S_3^{(j)}(0)=0$, $S_3(1)=1$, $S_3^{(j)}(1)=0$ for $j \in \{1, 2, 3\}$. Define:
1. The trapezoidal $C^3(\mathbb{R})$ rational ramp $\rho(x) := \int_{2/5}^x \rho'(t)\, dt$ via the $C^2(\mathbb{R})$ piecewise polynomial
   $$\rho'(x) := \begin{cases} 0, & x \le \frac{2}{5}, \\ 2 S_2\big(10(x - \frac{2}{5})\big), & \frac{2}{5} \le x \le \frac{1}{2}, \\ 2, & \frac{1}{2} \le x \le \frac{9}{10}, \\ 2\big(1 - S_2\big(10(x - \frac{9}{10})\big)\big), & \frac{9}{10} \le x \le 1, \\ 0, & x \ge 1, \end{cases}$$
   and set $\phi(x) := H \rho(x)$.
2. The $C^3(\mathbb{R})$ rational function $g(x) := \frac{1}{4}\tilde{r}(x)^2$, where $\tilde{r}'(x) := 1 + \frac{c}{2c - 1}\phi'(x)^2 = 1 + \frac{19}{18}\phi'(x)^2$ and
   $$\tilde{r}(x) := 1 - \int_x^1 \tilde{r}'(t)\, dt = x - \frac{19}{18}\int_x^1 \phi'(t)^2\, dt.$$
3. The even $C^3(\mathbb{R})$ rational cutoff
   $$\chi(y) := \begin{cases} 1, & |y| \le 1, \\ 1 - S_3\!\left(\frac{|y| - 1}{4}\right), & 1 \le |y| \le 5, \\ 0, & |y| \ge 5. \end{cases}$$
Define $f : \mathbb{R}^2 \to \mathbb{R}$ directly (with zero Moreau envelopes and zero square roots) by
$$f(x, y) := g(x) + \frac{c}{2}\Big(y - \phi(x)\chi(y)\Big)^2.$$
Then $f \in C^3(\mathbb{R}^2)$ is **globally convex**, **globally $1$-smooth** ($0 \prec \nabla^2 f \prec I$ everywhere on $\mathbb{R}^2$), satisfies $\inf_{\mathbb{R}^2} f = 0$ and global $\frac{1}{2}$-PL ($\|\nabla f(x, y)\|_2^2 \ge f(x, y)$ for all $(x, y) \in \mathbb{R}^2$), and at $x_0 := (1, H) = (1, \frac{1}{500})$ one gradient step of $\gamma = \frac{6}{5}$ lands at $x_1 = (\frac{2}{5}, H)$ with exact rational ratio
$$\frac{f(x_1)}{f(x_0)} = \left(\frac{2}{5} - \Delta\right)^2 + \frac{19}{10} H^2 > 0.1600011369 > \frac{4}{25} = 0.16, \qquad \Delta := \frac{4199}{2079} H^2 = \frac{4199}{519750000}.$$

**Proof of Theorem 1.1.**
1. **Exact integrals & global $C^3(\mathbb{R}^2)$ regularity**: Since $\rho' \in C^2(\mathbb{R})$ (derivatives up to order 2 match at all four knots $\frac{2}{5}, \frac{1}{2}, \frac{9}{10}, 1$), we have $\rho, \phi \in C^3(\mathbb{R})$, $\tilde{r}' \in C^2(\mathbb{R})$, hence $\tilde{r}, g \in C^3(\mathbb{R})$; similarly $\chi \in C^3(\mathbb{R})$, so $f \in C^3(\mathbb{R}^2)$. Direct polynomial integration yields $\int_0^1 S_2(t)\, dt = \frac{1}{2}$ and $\int_0^1 S_2(t)^2\, dt = \int_0^1 (1 - S_2(t))^2\, dt = \frac{181}{462}$, hence:
   $$\rho(1) = 2\left(\frac{1}{10}\cdot\frac{1}{2} + \frac{4}{10} + \frac{1}{10}\cdot\frac{1}{2}\right) = 1, \qquad I_{\rho^2} := \int_{2/5}^1 \rho'(t)^2\, dt = 4\left(\frac{4}{10} + \frac{2}{10}\cdot\frac{181}{462}\right) = \frac{442}{231},$$
   and $\Delta = \frac{19}{18} H^2 \cdot \frac{442}{231} = \frac{4199}{2079} H^2 = \frac{4199}{519750000} \in (0, \frac{2}{5})$. Thus $\rho(x) = 0$ and $\tilde{r}(x) = x - \Delta$ for $x \le \frac{2}{5}$, while $\rho(x) = 1$ and $\tilde{r}(x) = x$ for $x \ge 1$.
2. **Infimum zero**: Clearly $f(x, y) = \frac{1}{4}\tilde{r}(x)^2 + \frac{c}{2}(y - \phi(x)\chi(y))^2 \ge 0$ everywhere on $\mathbb{R}^2$. Since $0 < \Delta < \frac{2}{5}$, at $(\Delta, 0)$ we have $\tilde{r}(\Delta) = 0$ and $\phi(\Delta) = 0$, giving $f(\Delta, 0) = 0$; hence $\inf_{\mathbb{R}^2} f = 0$.
3. **Exact uniform derivative bounds**: On $[0, 1]$, $S_2'(t) = 30 t^2(1-t)^2 \le 30\cdot\frac{1}{16} = \frac{15}{8}$, $S_3'(t) = 140 t^3(1-t)^3 \le \frac{35}{16}$, and $|S_3''(t)| = 420 t^2(1-t)^2 |1 - 2t| \le 420\cdot\frac{1}{16}\cdot 1 = \frac{105}{4}$. Therefore globally on $\mathbb{R}$:
   $$0 \le \phi(x) \le H, \quad 0 \le \phi'(x) \le 2H, \quad |\phi''(x)| \le \frac{75}{2} H, \quad 0 \le \chi(y) \le 1, \quad |\chi'(y)| \le \frac{35}{64}, \quad |\chi''(y)| \le \frac{105}{64}.$$
   Outside $[\frac{2}{5}, 1]$, $\tilde{r}' = 1, \tilde{r}'' = 0, g'' = \frac{1}{2}$. On $[\frac{2}{5}, 1]$, $0 < \tilde{r}(x) \le 1$, $1 \le \tilde{r}'(x) \le 1 + \frac{38}{9} H^2$, and $|\tilde{r}''(x)| = \frac{19}{9}\phi'(x)|\phi''(x)| \le \frac{475}{3} H^2$, so $g''(x) = \frac{1}{2}(\tilde{r}'(x)^2 + \tilde{r}(x)\tilde{r}''(x))$ satisfies globally on $\mathbb{R}$:
   $$g_{\min}'' := \frac{1}{2}\left(1 - \frac{475}{3} H^2\right) \le g''(x) \le \frac{1}{2}\left(\left(1 + \frac{38}{9} H^2\right)^2 + \frac{475}{3} H^2\right) =: g_{\max}'' \subset (0, 1).$$
4. **Global convexity & global $1$-smoothness ($0 \prec \nabla^2 f \prec I$)**:
   Set $u(x, y) := y - \phi(x)\chi(y)$.
   - *For $|y| \ge 5$*: $\chi = \chi' = \chi'' = 0$, so $\nabla^2 f(x, y) = \operatorname{diag}(g''(x), c)$ with $g''(x) \in [g_{\min}'', g_{\max}''] \subset (0, 1)$ and $c = \frac{19}{20} \in (0, 1)$.
   - *For $|y| \le 5$ (all $x \in \mathbb{R}$)*: $|u| \le 5 + H =: u_{\max}$, $u_x = -\phi'\chi$, $u_y = 1 - \phi\chi' \in [1 - \frac{35}{64}H, 1 + \frac{35}{64}H] =: [u_{y,\min}, u_{y,\max}]$, $u_{xx} = -\phi''\chi$, $u_{xy} = -\phi'\chi'$, $u_{yy} = -\phi\chi''$. Hence:
     $$f_{xx} = g'' + c(u_x^2 + u u_{xx}) \in \left[g_{\min}'' - c u_{\max}\frac{75}{2} H,\; g_{\max}'' + c\left(4 H^2 + u_{\max}\frac{75}{2}H\right)\right] =: [f_{xx,\min}, f_{xx,\max}],$$
     $$f_{yy} = c(u_y^2 + u u_{yy}) \in \left[c\left(u_{y,\min}^2 - u_{\max}\frac{105}{64}H\right),\; c\left(u_{y,\max}^2 + u_{\max}\frac{105}{64}H\right)\right] =: [f_{yy,\min}, f_{yy,\max}],$$
     $$|f_{xy}| = c|u_x u_y + u u_{xy}| \le c\left(2 H u_{y,\max} + u_{\max}\cdot 2 H \cdot \frac{35}{64}\right) =: f_{xy,\max}.$$
     Dual-stack exact verification at $H = \frac{1}{500}$ certifies $f_{xx,\min} > 0$, $f_{yy,\min} > 0$, $f_{xx,\min} f_{yy,\min} - f_{xy,\max}^2 > 0$, $1 - f_{xx,\max} > 0$, $1 - f_{yy,\max} > 0$, and $(1 - f_{xx,\max})(1 - f_{yy,\max}) - f_{xy,\max}^2 > 0$, proving $0 \prec \nabla^2 f(x, y) \prec I$ globally on $\mathbb{R}^2$.
5. **Global $\frac{1}{2}$-PL ($\|\nabla f(x, y)\|_2^2 \ge f(x, y)$ everywhere on $\mathbb{R}^2$)**:
   - *Zone 1 ($|y| \le 1$)*: Here $\chi(y) = 1$, $\chi'(y) = 0$, $f_x = g'(x) - c u \phi'(x)$, $f_y = c u$. Completing the square in $u$ gives the exact algebraic sum-of-squares identity (using $g'(x)^2 = \frac{1}{4}\tilde{r}(x)^2 \tilde{r}'(x)^2 = g(x)\tilde{r}'(x)^2$ and $\tilde{r}'(x)^2 = 1 + \frac{2c}{2c-1}\phi'(x)^2 + \left(\frac{c}{2c-1}\phi'(x)^2\right)^2$):
     $$\|\nabla f\|^2 - f = \left(c^2\phi'(x)^2 + c^2 - \frac{c}{2}\right)\left(u - \frac{c g'(x)\phi'(x)}{c^2\phi'(x)^2 + c^2 - c/2}\right)^2 + \frac{c(2c - 1)}{2\big(c^2\phi'(x)^2 + c^2 - c/2\big)} g(x)\left(\frac{c}{2c-1}\phi'(x)^2\right)^2 \ge 0.$$
   - *Zone 2 ($|y| \ge 5$)*: Here $\chi = \chi' = 0$, so $\|\nabla f\|^2 - f = (g'(x)^2 - g(x)) + (c^2 - \frac{c}{2}) y^2 \ge 0$ since $\tilde{r}'(x) \ge 1 \implies g'(x)^2 \ge g(x)$ and $c > \frac{1}{2}$.
   - *Zone 3 ($1 \le |y| \le 5$)*: Here $|u| \ge 1 - H > 0$ and $c^2 u_{y,\min}^2 - \frac{c}{2} > 0$. Outside $[\frac{2}{5}, 1]$, $\phi'(x) = 0$ so $\|\nabla f\|^2 - f = (g'^2 - g) + (c^2 u_y^2 - \frac{c}{2}) u^2 > 0$. On $[\frac{2}{5}, 1]$, $|g'(x)| = \frac{1}{2}\tilde{r}(x)\tilde{r}'(x) \le \frac{1}{2}(1 + \frac{38}{9} H^2) =: g_{\max}'$, so
     $$\|\nabla f\|^2 - f \ge \left(c^2 u_{y,\min}^2 - \frac{c}{2}\right)(1 - H)^2 - 2 c g_{\max}' u_{\max} (2 H) > 0,$$
     certified strictly positive in both Stack A and Stack B.
6. **Exact GD step at $x_0 = (1, H)$**: Since $H = \frac{1}{500} < 1$, $\chi(H) = 1, \chi'(H) = 0$, and at $x = 1$, $\phi(1) = H$, $\phi'(1) = 0$, $g(1) = \frac{1}{4}$, $g'(1) = \frac{1}{2}$. Thus $u(x_0) = 0$, $f(x_0) = \frac{1}{4}$, $\nabla f(x_0) = (\frac{1}{2}, 0)$, and $x_1 = (1, H) - \frac{6}{5}(\frac{1}{2}, 0) = (\frac{2}{5}, H)$. Since $\phi(\frac{2}{5}) = 0$, $u(x_1) = H$ and $g(\frac{2}{5}) = \frac{1}{4}(\frac{2}{5} - \Delta)^2$, yielding
   $$\frac{f(x_1)}{f(x_0)} = \left(\frac{2}{5} - \Delta\right)^2 + 2 c H^2 = \left(\frac{2}{5} - \Delta\right)^2 + \frac{19}{10} H^2 = 0.1600011369\dots > \frac{4}{25} = 0.16$$
   (Stack B outward lower bound $\ge 0.160001136958 > 0.16$). $\square$

---

### 1.2 Finite-Vertex Convex Polygon Certificates (All-Pairs $O(N^2)$ Winding-1 Condition)

To rule out self-intersecting star polygons (such as pentagrams, which have strictly negative consecutive cross products yet winding number $\ge 2$ and are nonconvex), we certify strict convexity via the complete all-pairs half-plane condition.

**Lemma 1.2 (Complete $O(N^2)$ All-Pairs Strict Convexity Certificate).**
Let $V = (v_0, \dots, v_{N-1}) \in (\mathbb{Q}^2)^N$ ($N \ge 3$) satisfy
$$\forall k \in \{0, \dots, N - 1\},\ \forall j \in \{0, \dots, N - 1\} \setminus \{k, (k+1)\bmod N\},\qquad (v_{(k+1)\bmod N} - v_k) \times (v_j - v_k) < 0.$$
Then $K := \operatorname{conv}\{v_0, \dots, v_{N-1}\}$ is a compact strictly convex simple polygon with clockwise boundary cycle $v_0 \to v_1 \to \dots \to v_{N-1} \to v_0$ (winding number $-1$), outward edge normals $\nu_k := (-(y_{(k+1)\bmod N} - y_k),\, x_{(k+1)\bmod N} - x_k)$ along $e_k := [v_k, v_{(k+1)\bmod N}]$, and normal cones:
$$N_K(z) = \begin{cases} \{0\}, & z \in \operatorname{int}(K), \\ \mathbb{R}_{\ge 0} \nu_k, & z \in \operatorname{relint}(e_k), \\ \operatorname{cone}\{\nu_{(k-1)\bmod N}, \nu_k\}, & z = v_k. \end{cases}$$

**Proof.** Set $d_k := v_{k+1} - v_k$ (indices modulo $N$) and $\vec{r}_j := v_j - v_0$ for $j = 1, \dots, N - 1$. For every $k$, $d_k \neq 0$ (else all cross products for $k$ would vanish) and $\langle \nu_k, z - v_k \rangle = d_k \times (z - v_k)$. Setting $k = 0$ gives $\vec{r}_1 \times \vec{r}_j < 0$ for all $j \in \{2, \dots, N - 1\}$, so every ray $\vec{r}_j$ ($j \ge 2$) lies strictly inside the open clockwise half-plane relative to $\vec{r}_1$ (polar angle $\theta_j \in (-\pi, 0)$ relative to $\theta_1 = 0$). For every $k \in \{1, \dots, N - 2\}$, setting $j = 0$ yields
$$\vec{r}_k \times \vec{r}_{k+1} = (v_{k+1} - v_k) \times (v_0 - v_k) < 0,$$
so $0 = \theta_1 > \theta_2 > \dots > \theta_{N-1} > -\pi$ strictly without wrapping around $-\pi$. Hence the triangles $\Delta_k := \operatorname{conv}\{v_0, v_k, v_{k+1}\}$ ($k = 1, \dots, N - 2$) have pairwise disjoint interiors, $\partial K = \bigcup_{k=0}^{N-1} e_k$ is a simple clockwise closed curve of winding number $-1$, and every vertex $v_j$ ($j \notin \{k, k+1\}$) lies strictly inside $H_k^- := \{z : \langle \nu_k, z - v_k \rangle \le 0\}$ with $K \cap \partial H_k^- = e_k$ and consecutive turns $d_{k-1} \times d_k = d_{k-1} \times (v_{k+1} - v_{k-1}) < 0$. The normal cone characterization follows directly from $K = \bigcap_{k=0}^{N-1} H_k^-$ with active facet indices $\emptyset$, $\{k\}$, and $\{k-1, k\}$ on $\operatorname{int}(K)$, $\operatorname{relint}(e_k)$, and $\{v_k\}$ respectively. $\square$

---

**Theorem 1.3 (Finite-Vertex Pythagorean-Arc Convex Witness Certificate — Cusp Convex Witnesses).**
Fix $q \in (0, 1)$, $\gamma \in (1, 2 - q)$, $c_0 \in \mathbb{Q}_{>0}$, and $V = (v_0, \dots, v_{N-1}) \in (\mathbb{Q}^2)^N$ with $v_0 = (0, 0)$ satisfying Lemma 1.2. Define the proper l.s.c. convex function $\psi(z) := c_0 + z_1 + \iota_K(z)$ on $K := \operatorname{conv}(V)$ and its Moreau envelope
$$f(x) := M_1(\psi)(x) = \inf_{z \in K}\left(c_0 + z_1 + \frac{1}{2}\|x - z\|_2^2\right) = c_0 + x_1 - \frac{1}{2} + \frac{1}{2}\operatorname{dist}(x - e_1, K)^2.$$
Suppose the following finite pure-rational checks hold:
1. *(Infimum zero)*: $\min_{0 \le k < N}(c_0 + x_k) = 0$.
2. *(Stratum 1 — Interior)*: $2\tilde{q}(c_0 + x_k) \le 1$ for all $k \in \{0, \dots, N-1\}$.
3. *(Stratum 2 — Open edges)*: For every $k$ with $dy_k := y_{k+1} - y_k > 0$, $dx_k^2 \ge 2\tilde{q}\big(c_0 + \max(x_k, x_{k+1})\big)(dx_k^2 + dy_k^2)$.
4. *(Stratum 3 — Vertices)*: For every $k$, defining $m_k := 1$ if $dy_k \le 0$ and $dy_{k-1} \le 0$, and $m_k := \max\!\left(\frac{\max(0, -dx_k)^2}{dx_k^2 + dy_k^2},\, \frac{\max(0, dx_{k-1})^2}{dx_{k-1}^2 + dy_{k-1}^2}\right)$ otherwise, we have $m_k \ge 2\tilde{q}(c_0 + x_k)$.

Then $f$ is **globally convex**, **globally $1$-smooth**, satisfies $\inf_{\mathbb{R}^2} f = 0$ and **global $q$-PL** on all of $\mathbb{R}^2$ (so $f \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^2)$). At $x_0 = (1, 0)$, $\nabla f(x_0) = e_1$, $f(x_0) = c_0 + \frac{1}{2}$, and $x_1 = (1 - \gamma, 0)$ satisfies $f(x_1) = c_0 + (1 - \gamma) - \frac{1}{2} + \frac{1}{2}\|y_1 - z^*\|_2^2$, where $y_1 := (-\gamma, 0)$ and $z^* \in K$ is certified as $\Pi_K(y_1)$ by $\langle y_1 - z^*, v_j - z^* \rangle \le 0$ for all $j$.

**Proof.** Because $\psi$ is proper l.s.c. convex, $f = M_1(\psi)$ is globally convex and $1$-smooth with $\nabla f(x) = x - \Pi_K(x - e_1)$ (cf. Lemma L1). Affinity of $z_1$ on $K$ implies $\min_K \psi = \min_k(c_0 + x_k) = 0$, giving $\inf_{\mathbb{R}^2} f = 0$. Setting $z = \Pi_K(x - e_1)$ and $\eta := x - e_1 - z \in N_K(z)$, we have $\nabla f(x) = e_1 + \eta$ and $f(x) = \psi(z) + \frac{1}{2}\|\nabla f(x)\|_2^2$, so $\|\nabla f(x)\|_2^2 \ge 2q f(x)$ holds for all $x \in \mathbb{R}^2$ iff
$$\forall z \in K,\qquad \min_{\eta \in N_K(z)} \|e_1 + \eta\|_2^2 = \|\Pi_{T_K(z)}(-e_1)\|_2^2 \ge 2\tilde{q}(c_0 + z_1)$$
by Moreau's cone decomposition ($T_K(z) = N_K(z)^\circ$).
- On $\operatorname{int}(K)$: $T_K(z) = \mathbb{R}^2$, giving $1 \ge 2\tilde{q}(c_0 + z_1)$, certified by (2) via affinity.
- On $\operatorname{relint}(e_k)$: $N_K(z) = \mathbb{R}_{\ge 0}\nu_k$ with $\langle e_1, \nu_k \rangle = -dy_k$. If $dy_k \le 0$, the minimum is at $\eta = 0$ (value $1$, covered by (2)); if $dy_k > 0$, the minimum is the squared projection onto $\mathbb{R} d_k$, equal to $\frac{dx_k^2}{dx_k^2 + dy_k^2}$, certified on all of $e_k$ by (3).
- At $v_k$: $T_K(v_k) = \operatorname{cone}\{u_+, u_-\} = \{t : \langle t, \nu_k \rangle \le 0,\ \langle t, \nu_{k-1} \rangle \le 0\}$ where $u_+ = d_k, u_- = -d_{k-1}$. If $-e_1 \in T_K(v_k)$ (i.e. $dy_k \le 0$ and $dy_{k-1} \le 0$), $\|\Pi_{T_K(v_k)}(-e_1)\|_2^2 = 1$; otherwise the projection onto the 2D cone lies on one of the two boundary rays $\mathbb{R}_{\ge 0} u_\pm$, giving $\|\Pi_{T_K(v_k)}(-e_1)\|_2^2 = \max(\frac{\max(0, \langle -e_1, u_+ \rangle)^2}{\|u_+\|^2}, \frac{\max(0, \langle -e_1, u_- \rangle)^2}{\|u_-\|^2}) = m_k$, certified by (4).
Finally, $x_0 - e_1 = (0, 0) = v_0 \in K \implies \Pi_K(x_0 - e_1) = 0 \implies \nabla f(x_0) = e_1$ and $f(x_0) = c_0 + \frac{1}{2}$, and $\langle y_1 - z^*, v_j - z^* \rangle \le 0$ for all $j$ implies $\langle y_1 - z^*, z - z^* \rangle \le 0$ for all $z \in K$, certifying $z^* = \Pi_K(y_1)$. $\square$

*Certified Pythagorean-Arc Convex Witnesses (`scripts/fuzz_L6_c1_r2_a.py`)*: Choosing rational half-angle parameters $0 < t_0 < \dots < t_{M-1} < 1$ with exact Pythagorean tangents $(\cos_k, \sin_k) = (\frac{1 - t_k^2}{1 + t_k^2}, \frac{2 t_k}{1 + t_k^2})$, $c_0 = \cos_0^2/(2\tilde{q})$, $x_{k+1} = -c_0 + \cos_{k+1}^2/(2\tilde{q})$ ($\cos_M = 0$), and $\Delta y_k = (-\Delta x_k)\sin_k/\cos_k$ makes every arc edge have exact rational Euclidean length $(-\Delta x_k)/\cos_k \in \mathbb{Q}$ and satisfy Stratum 2 identically. Dual-stack certification (Stack A exact `Fraction` + Stack B 40-digit `DInterval` including $O(N^2)$ all-pairs convexity):
- **Cusp $(q = 1/2, \gamma = 4/3)$** ($N = 111$ vertices): $f(x_1)/f(x_0) = 0.160623000\dots > 0.160 > 1/9$ (Stack B $\text{lo} = 0.16062300051$).
- **Cusp $(q = 1/4, \gamma = 8/5)$** ($N = 111$ vertices): $f(x_1)/f(x_0) = 0.411634761\dots > 0.409 > 9/25$ (Stack B $\text{lo} = 0.41163476194$).

---

**Theorem 1.4 (Finite-Vertex Single-Piece Concave-Quadratic Nonconvex Witness Certificate).**
Fix $q \in (0, 1)$, $\gamma \in (1, 2 - q)$, center $z_c := (2, 0) = 2 e_1$, and $V = (v_0, \dots, v_{N-1}) \in (\mathbb{Q}^2)^N$ with $v_0 = (0, 0)$ satisfying Lemma 1.2. Set $K := \operatorname{conv}(V)$ and $A := \frac{1}{4}\max_{0 \le k < N}\|v_k - z_c\|_2^2 \in \mathbb{Q}$. Define the $\frac{1}{2}$-weakly convex function $\psi(z) := A - \frac{1}{4}\|z - z_c\|_2^2 + \iota_K(z)$ and its Moreau envelope
$$f(x) := \inf_{z \in K}\left(A - \frac{1}{4}\|z - z_c\|_2^2 + \frac{1}{2}\|x - z\|_2^2\right) = A - \frac{1}{2}\|x - z_c\|_2^2 + \frac{1}{4}\operatorname{dist}(2x - z_c, K)^2.$$
Suppose the following finite pure-rational checks hold:
1. *(Exterior center)*: $(v_{(k+1)\bmod N} - v_k) \times (z_c - v_k) > 0$ for at least one $k$ (so $z_c \notin K$).
2. *(Stratum 1 — Interior)*: $\operatorname{dist}(z_c, e_k)^2 \ge 4\alpha_q A$ for all $k \in \{0, \dots, N-1\}$.
3. *(Stratum 2 — Open edges)*: For every $k$ with $H_k := \langle v_k - z_c, \nu_k \rangle > 0$, setting $p_k := \langle v_k - z_c, d_k \rangle$, $p_k' := \langle v_{k+1} - z_c, d_k \rangle$, and $m_{\mathrm{proj}, k}^2 := 0$ if $p_k < 0 < p_k'$ and $\min(p_k^2, (p_k')^2)$ otherwise, we have
   $$(1 + 2\tilde{q})\, m_{\mathrm{proj}, k}^2 + 2\tilde{q}\, H_k^2 \ge 8\tilde{q} A \|d_k\|_2^2.$$
4. *(Stratum 3 — Vertices)*: For every $k$, setting $w_k := v_k - z_c$, $u_+ := v_{k+1} - v_k$, $u_- := v_{k-1} - v_k$, and defining $P_k := \|w_k\|_2^2$ if $\langle w_k, \nu_k \rangle \le 0$ and $\langle w_k, \nu_{k-1} \rangle \le 0$, and $P_k := \max\!\left(\frac{\max(0, \langle w_k, u_+ \rangle)^2}{\|u_+\|_2^2},\, \frac{\max(0, \langle w_k, u_- \rangle)^2}{\|u_-\|_2^2}\right)$ otherwise, we have
   $$P_k + 2\tilde{q}\|w_k\|_2^2 \ge 8\tilde{q} A.$$

Then $f \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^2)$ (globally $1$-smooth, $\inf_{\mathbb{R}^2} f = 0$, and globally $q$-PL on all of $\mathbb{R}^2$). At $x_0 = (1, 0)$, $\nabla f(x_0) = e_1$, $f(x_0) = A - \frac{1}{2}$, and $x_1 = (1 - \gamma, 0)$ satisfies $f(x_1) = A - \frac{1}{2}(\gamma + 1)^2 + \frac{1}{4}\|y_1 - z^*\|_2^2$, where $y_1 := (-2\gamma, 0)$ and $z^* = \Pi_K(y_1)$ is certified by $\langle y_1 - z^*, v_j - z^* \rangle \le 0$ for all $j$.

**Proof.** Expanding squares verifies the exact algebraic identity $A - \frac{1}{4}\|z - z_c\|_2^2 + \frac{1}{2}\|x - z\|_2^2 = A - \frac{1}{2}\|x - z_c\|_2^2 + \frac{1}{4}\|2x - z_c - z\|_2^2$, so the unique minimizer is $z(x) = \Pi_K(2x - z_c)$ and $\nabla f(x) = x - \Pi_K(2x - z_c)$. For any $x, y \in \mathbb{R}^2$, setting $a = 2x - z_c, b = 2y - z_c$ ($a - b = 2(x - y)$), firm nonexpansiveness of $\Pi_K$ gives $\langle \Pi_K(a) - \Pi_K(b), a - b \rangle \ge \|\Pi_K(a) - \Pi_K(b)\|_2^2$, whence
$$\|\nabla f(x) - \nabla f(y)\|_2^2 = \|x - y\|_2^2 - \langle \Pi_K(a) - \Pi_K(b), a - b \rangle + \|\Pi_K(a) - \Pi_K(b)\|_2^2 \le \|x - y\|_2^2,$$
proving global $1$-smoothness. By convexity of $z \mapsto \|z - z_c\|_2^2$ on $K = \operatorname{conv}(V)$, $\max_{z \in K} \|z - z_c\|_2^2 = 4 A$ is attained at a vertex $v_{k^*}$, so $\psi \ge 0$ on $K$, $\psi(v_{k^*}) = 0$, and $\inf_{\mathbb{R}^2} f = 0$.
For global $q$-PL, write $y = 2x - z_c$, $z = \Pi_K(y) \in K$, $\eta = y - z \in N_K(z)$; then $\nabla f(x) = x - z = \frac{1}{2}(z_c - z + \eta)$ and $f(x) = \psi(z) + \frac{1}{2}\|\nabla f(x)\|_2^2$. Since every $(z, \eta)$ with $z \in K, \eta \in N_K(z)$ arises from $x = \frac{1}{2}(z + \eta + z_c)$, global $q$-PL holds iff
$$\forall z \in K,\qquad \min_{\eta \in N_K(z)} \|(z - z_c) - \eta\|_2^2 + 2\tilde{q}\|z - z_c\|_2^2 = \|\Pi_{T_K(z)}(z - z_c)\|_2^2 + 2\tilde{q}\|z - z_c\|_2^2 \ge 8\tilde{q} A.$$
- On $\operatorname{int}(K)$: $T_K(z) = \mathbb{R}^2$, giving $(1 + 2\tilde{q})\|z - z_c\|_2^2 \ge 8\tilde{q} A \iff \|z - z_c\|_2^2 \ge 4\alpha_q A$. Since $z_c \notin K$ by (1), $\operatorname{dist}(z_c, K)^2 = \min_k \operatorname{dist}(z_c, e_k)^2$, certified by (2).
- On $\operatorname{relint}(e_k)$: $\langle z - z_c, \nu_k \rangle = H_k$ is constant along $e_k$. If $H_k \le 0$, $z - z_c \in T_K(z)$ (covered by (2)); if $H_k > 0$, $\Pi_{T_K(z)}(z - z_c)$ is the orthogonal projection onto $\mathbb{R} d_k$, giving $\|\Pi_{T_K(z)}(z - z_c)\|_2^2 + 2\tilde{q}\|z - z_c\|_2^2 = \frac{(1 + 2\tilde{q})\langle z - z_c, d_k \rangle^2 + 2\tilde{q} H_k^2}{\|d_k\|_2^2}$. As $z(s) = v_k + s d_k$ traverses $[0, 1]$, $\langle z(s) - z_c, d_k \rangle$ increases linearly from $p_k$ to $p_k'$, so its square has minimum $m_{\mathrm{proj}, k}^2$, certified by (3).
- At $v_k$: Moreau's 2D cone projection gives $\|\Pi_{T_K(v_k)}(w_k)\|_2^2 = P_k$, certified by (4).
Finally, $2 x_0 - z_c = (0, 0) = v_0 \in K \implies z(x_0) = 0, \nabla f(x_0) = e_1, f(x_0) = A - \frac{1}{2}$, and $2 x_1 - z_c = (-2\gamma, 0) = y_1$. $\square$

*Certified Single-Piece Nonconvex Rational Witnesses (`scripts/fuzz_L6_c1_r2_a.py`)*: All four polygons have vertices in $10^{-8}\mathbb{Z}^2$ generated by pure `Fraction` + `isqrt` circumscribed Euler steps with zero seams, and pass Theorem 1.4 (including $O(N^2)$ all-pairs strict convexity and 3-stratum $q$-PL) in BOTH Stack A and Stack B:

| Sub-Regime & Witness | $(q, \gamma)$ | 1D Bound | Target | Certified Exact Ratio (Stack A) | Stack B Lower Bound | Vertices $N$ |
|---|---|---|---|---|---|---|
| Below-cusp $C^3$ convex ramp (Thm 1.1) | $(1/2, 6/5)$ | $4/25 = 0.16$ | $> 0.160$ | `0.1600011369...` | `0.160001136958` | direct $C^3$ |
| Cusp convex Pythagorean-arc (Thm 1.3) | $(1/2, 4/3)$ | $1/9 \approx 0.1111$ | $> 0.160$ | `0.160623000...` | `0.16062300051` | $111$ |
| Cusp nonconvex 1-piece poly (Thm 1.4) | $(1/2, 4/3)$ | $1/9 \approx 0.1111$ | $> 0.180$ | `0.180570424...` | `0.18057042471` | $198$ |
| Cusp convex Pythagorean-arc (Thm 1.3) | $(1/4, 8/5)$ | $9/25 = 0.36$ | $> 0.409$ | `0.411634761...` | `0.41163476194` | $111$ |
| Cusp nonconvex 1-piece poly (Thm 1.4) | $(1/4, 8/5)$ | $9/25 = 0.36$ | $> 0.465$ | `0.467208467...` | `0.46720846712` | $216$ |
| Above-cusp nonconvex 1-piece (Thm 1.4) | $(1/2, 7/5)$ | $4/25 = 0.16$ | $> 0.160$ | `0.184323574...` | `0.18432357481` | $98$ |
| Above-$\gamma_{\mathrm{crit}}^{\mathrm{CVX}}$ nonconvex (Thm 1.4) | $(1/2, 71/50)$ | $(21/50)^2 = 0.1764$ | $> 0.1764$ | `0.188811529...` | `0.18881152939` | $98$ |

At $(q, \gamma) = (1/2, 71/50)$, exact rational arithmetic verifies both $P_{\mathrm{cvx}}(71/50, 1/2) = \frac{1}{2}(\frac{71}{50})^2 - 1 = \frac{41}{5000} > 0$ (i.e., $71/50 > \sqrt{2} = \gamma_{\mathrm{crit}}^{\mathrm{CVX}}(1/2)$, where Lemma L5 proves $\Phi^{\mathrm{CVX}}(71/50, 1/2) = (21/50)^2 = 0.1764$) and $P_{\mathrm{ncvx}}(71/50, 1/2) = \frac{3}{2}(\frac{71}{50})^2 - \frac{3}{2}(\frac{71}{50}) - 1 = -\frac{527}{5000} < 0$ (i.e., $71/50 < \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(1/2)$). Thus the single rational witness above certifies strict nonconvex-vs-convex separation $0.188811529\dots > 0.1764 = \Phi^{\mathrm{CVX}}(71/50, 1/2)$.

---

## 2. Dual-Stack Directed-Rounding Outward-Interval Certification of $\Phi(\gamma, q)$ Across Regimes 1–3

### 2.1 Continuum Reduction and Sound Branch-and-Bound Formulation

By Lemmas L1–L5:
- **Regime 1 ($\gamma \in (0, 1]$)**: $\Phi(\gamma, q) = (1 - \gamma q)^2$ exactly (attained in $d = 1$ by $f_1(x) = \frac{q}{2} x^2$).
- **Regime 2 ($\gamma \in (1, \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q))$) and Regime 3 ($\gamma \in [\gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q), 2 - q)$)**:
  $$\Phi(\gamma, q) = \sup_{L \in (0, 1/\tilde{q}]} R(L), \qquad R(L) := \frac{E_{\mathrm{exact}}(\gamma, q, L)}{f_0(L)}, \qquad f_0(L) := \frac{1 + \tilde{q} L^2}{2},$$
  with the analogous convex formula $\Phi^{\mathrm{CVX}}(\gamma, q) = \sup_{L \in (0, 1/\tilde{q}]} R^{\mathrm{CVX}}(L)$ using the convex obstacle curve $\bar{z}_{\mathrm{cvx}}(s) = (-\frac{\tilde{q}}{2} s(2L - s),\, \frac{1}{\tilde{q}}[J(\tilde{q} L) - J(\tilde{q}(L - s))])$ where $J(u) = \frac{1}{2}(\arcsin u + u\sqrt{1 - u^2})$. By Lemma L5, $\Phi(\gamma, q) = (\gamma - 1)^2$ on Regime 3 and $\Phi^{\mathrm{CVX}}(\gamma, q) = (\gamma - 1)^2$ for $\gamma \in [\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q), 2 - q)$.

To certify rigorous global outward enclosures $\Phi(\gamma, q) \in [L_{\mathrm{cert}}, U_{\mathrm{cert}}]$ independently in **both Stack A (`QInterval`) and Stack B (`DInterval`)**:

1. **Singularity-Free & Cancellation-Free Curve Formulas**:
   Writing $R_{\bar{}}(s; L) = 2\sqrt{1 + \frac{\tilde{q}}{2} s(2L - s)}$ removes cancellation, and $u(\tau; L) = c(L)\tau = \sqrt{\frac{\tilde{q}(\tilde{q} + 1/2)(L - s)^2}{1 + (\tilde{q}/2) L^2}} \in [0, 1]$ is strictly increasing in $L$ (since $\partial_L \log[(L - s)^2/(1 + \frac{\tilde{q}}{2}L^2)] = \frac{2 + \tilde{q} L s}{(L - s)(1 + (\tilde{q}/2)L^2)} > 0$) and strictly decreasing in $s$. Monotonicity $G'(u) > 0$ of $G(u) := \frac{\arcsin u}{\sqrt{\alpha_q}} - \arctan\frac{\sqrt{\alpha_q} u}{\sqrt{1 - u^2}}$, combined with the singularity-free branch $G(u) = \frac{\pi/2 - \arctan(\sqrt{1-u^2}/u)}{\sqrt{\alpha_q}} - \big(\frac{\pi}{2} - \arctan\frac{\sqrt{1-u^2}}{\sqrt{\alpha_q} u}\big)$ for $u > \frac{7}{10}$, evaluates $\theta(s; L) = G(u(L; L)) - G(u(L-s; L))$ smoothly all the way to $L = 1/\tilde{q}$ ($u = 1$) with zero division by zero.
2. **Soundness of Point Lower Bounds and Box Upper Bounds**:
   - **No-Wrap & Positive-$T_y$ Guard**: Along $\bar{z}(s)$, $T(s) = \dot{R}_{\bar{}} e_r + \sqrt{1 - \dot{R}_{\bar{}}^2} e_\theta$ has unit tangent angle $\psi_T(s) = \frac{\pi}{2} + \alpha(s) - \theta(s) \in [\frac{\pi}{2} - \theta(s), \pi - \theta(s)]$, strictly decreasing from $\psi_T(0) \in (\frac{\pi}{2}, \pi]$. Hence whenever $\theta(s_0) < \frac{\pi}{2}$, or whenever $\theta(s_0) < \pi$ and $T_y(s_0) > 0$, we have $\psi_T(s) \in (0, \pi)$ and $T_y(s) > 0$ for all $s \in (0, s_0]$. Together with quasiconcavity of $g_N(s) = (\bar{z}(s) - x_1) \times T(s)$ on $[0, s_{\mathrm{cut}}]$ ($g_N'(s) = 0, g_N(s) \ge 0 \implies g_N''(s) = -\kappa(1 + \kappa g_N) < 0$), certifying `no_wrap`, `ty_pos`, and $g_N(s_0; [a, b]) > 0$ proves $s_0 < \min(u_0(L), L)$ for all $L \in [a, b]$.
   - **Arc-Regime Sound Upper Bound**: Whenever $s_0 \in [0, a]$ is certified to satisfy $s_0 < \min(u_0(L), L)$ on $[a, b]$ (or $s_0 = 0$), $E_{\mathrm{exact}}(L) \le E_{\mathrm{curve}}(s_0; L)$ holds unconditionally for all $L \in [a, b]$. We bound $\sup_{L \in [a, b]} E_{\mathrm{curve}}(s_0; L)/f_0(L)$ via the exact partial derivatives
     $$\frac{\partial R_{\bar{}}}{\partial L} = \frac{2\tilde{q} s_0}{R_{\bar{}}}, \qquad \frac{\partial \theta}{\partial L} = \frac{\sqrt{1 - \tilde{q}^2 L^2}}{2 A} - \frac{(1 + \frac{\tilde{q}}{2} L s_0)\sqrt{1 - \dot{R}_{\bar{}}^2}}{A R_{\bar{}}}$$
     (and $\frac{\partial \bar{z}_{\mathrm{cvx}, x}}{\partial L} = -\tilde{q} s_0$, $\frac{\partial \bar{z}_{\mathrm{cvx}, y}}{\partial L} = \sqrt{1 - \tilde{q}^2 L^2} - \sqrt{1 - \tilde{q}^2(L - s_0)^2}$ in the convex case) using monotonicity pruning and outward MVT centered form $R_{s_0}(L_m) + R_{s_0}'([a, b])([a, b] - L_m)$.
   - **Strict Subcase-1 (Ray) Guard**: The ray formula $E_{\mathrm{ray}}(L) = \frac{q}{2}(d_0(u_0(L); L) + L - u_0(L))^2$ is used **if and only if** both (i) a uniform bracket $u_0(L) \in u_{\mathrm{iv}} = [u_{\mathrm{lo}}, u_{\mathrm{hi}}] \subset (0, a)$ is certified on $[a, b]$ via `no_wrap`, `ty_pos`, $g_N(u_{\mathrm{lo}}) > 0$, $g_N(u_{\mathrm{hi}}) < 0$, and (ii) $E_{\mathrm{curve}}'(u_{\mathrm{iv}}; [a, b]).\mathrm{hi} \le 0$ is strictly certified (proving Subcase 1 on the entire box). In that case, since $\frac{d}{dL} T(u_0(L); L) \perp T(u_0(L); L)$ implies $\langle \bar{z}(u_0) - x_1, \frac{d}{dL} T(u_0) \rangle = 0$ via $g_N(u_0) = 0$, the exact envelope derivative is $\frac{d}{dL}(d_0(u_0(L); L) + L - u_0(L)) = 1 + \langle T(u_0), \frac{\partial \bar{z}}{\partial L}(u_0; L) \rangle$, enabling exact monotonicity pruning and outward MVT centered form. On any transition or Subcase-2 box where $E_{\mathrm{curve}}'(u_{\mathrm{iv}}; [a, b]).\mathrm{hi} > 0$, the ray branch is strictly forbidden and the verifier evaluates the unconditionally sound arc bound at a certified $s_0 \le u_{\mathrm{lo}}$.
   - **Small-$L$ Analytic Coverage on $(0, L_{\min}]$ & Pinned Grid on $[L_{\min}, 1/\tilde{q}]$**:
     - For every **Regime 2** benchmark, since $s_0 = 0 \le u_0(L)$ unconditionally, $R(L) \le \frac{(\gamma - 1)^2 + \tilde{q} L^2}{1 + \tilde{q} L^2} \le \frac{(\gamma - 1)^2 + \tilde{q} L_{\min}^2}{1 + \tilde{q} L_{\min}^2} < U_{\mathrm{target}}$ certifies $(0, L_{\min}]$ in one exact rational inequality.
     - For **Regime 3**, global exactness $\Phi(\gamma, q) = (\gamma - 1)^2$ on $(0, 1/\tilde{q}]$ is proved analytically by **Lemma L5**; in addition, `certify_regime3_small_L_analytic` independently proves $R(L) < (\gamma - 1)^2$ on $(0, L_{\min}]$ using elementary rational Taylor bounds at $s_0 = \lambda L$, and Dual-Stack B&B independently cross-checks $R(L) < (\gamma - 1)^2$ on $[L_{\min}, 1/\tilde{q}]$.
     - On $[L_{\min}, 1/\tilde{q}]$, initial partition endpoints are pinned explicitly with $p_0 \le L_{\min}$, $p_{N_0} = 1/\tilde{q}$ (exact integer $1$ or $3$), and shared interior endpoints so zero coverage gaps can occur.

### 2.2 Certified Benchmark Results (Stack A & Stack B Agreement)

- **Exact Phase Boundaries**:
  - $q = 1/2$: $\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(1/2) = \sqrt{2} \in [1.4142135623, 1.4142135624] < \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(1/2) = \frac{1 + \sqrt{11/3}}{2} \in [1.4574271077, 1.4574271078]$.
  - $q = 1/4$: $\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(1/4) \in [1.6457513110, 1.6457513111] < \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(1/4) \in [1.7041594578, 1.7041594579]$.
- **Regime 1 Canonical Benchmarks** (exact rational $\Phi(\gamma, q) = (1 - \gamma q)^2$):
  - $\Phi(1/2, 1/2) = 9/16 = 0.5625$, $\Phi(1, 1/2) = 1/4 = 0.25$, $\Phi(1, 1/4) = 9/16 = 0.5625$.
- **Regime 2 & Regime 3 Continuum Benchmarks** (both Stack A `QInterval` and Stack B `DInterval` execute full global continuum B&B over $[L_{\min}, 1/\tilde{q}]$ and certified point lower bounds at $L_{\mathrm{cert}}$):

| Benchmark | Regime & Type | 1D Quadratic | Stack A (`QInterval`) Certified Enclosure | Stack B (`DInterval`) Certified Enclosure | B&B Boxes (A / B) | Blueprint Target |
|---|---|---|---|---|---|---|
| $(q=1/2, \gamma=11/10)$ | R2 NCVX (below cusp) | $(9/20)^2 = 0.2025$ | `[0.2118019439, 0.2118019441]` | `[0.2118019439, 0.2118019441]` | 34 / 34 | $\subset [0.2118018, 0.2118020]$ |
| $(q=1/2, \gamma=6/5)$ | R2 NCVX (below cusp) | $4/25 = 0.16$ | `[0.1913194913, 0.1913194915]` | `[0.1913194913, 0.1913194915]` | 44 / 44 | $> 4/25$ |
| $(q=1/2, \gamma=4/3)$ | R2 NCVX (cusp) | $1/9 \approx 0.1111$ | `[0.1825615397, 0.1825615976]` | `[0.1825615397, 0.1825615976]` | 90 / 90 | $\subset [0.1825615, 0.1825616]$ |
| $(q=1/2, \gamma=4/3)$ | R2 CVX (cusp) | $1/9 \approx 0.1111$ | `[0.1629910112, 0.1629918629]` | `[0.1629910112, 0.1629918629]` | 78 / 78 | $\subset [0.162991, 0.162992]$ |
| $(q=1/4, \gamma=8/5)$ | R2 NCVX (cusp) | $9/25 = 0.36$ | `[0.4699246914, 0.4699247770]` | `[0.4699246914, 0.4699247770]` | 142 / 142 | $\subset [0.4699246, 0.4699248]$ |
| $(q=1/4, \gamma=8/5)$ | R2 CVX (cusp) | $9/25 = 0.36$ | `[0.4140062311, 0.4140068347]` | `[0.4140062311, 0.4140068347]` | 138 / 138 | $\subset [0.414006, 0.414007]$ |
| $(q=1/2, \gamma=7/5)$ | R2 NCVX (above cusp) | $4/25 = 0.16$ | `[0.1878072698, 0.1878073545]` | `[0.1878072698, 0.1878073545]` | 126 / 126 | $> 4/25$ |
| $(q=1/2, \gamma=71/50)$ | R2 NCVX (**true sup**) | $0.1764$ | `[0.1919430762, 0.1919430899]` | `[0.1919430762, 0.1919430899]` | 180 / 180 | *see remark below* |
| $(q=1/2, \gamma=71/50)$ | NCVX ($L = 4/5$ slice) | $0.1764$ | `[0.1919429888, 0.1919429889]` | `[0.1919429888, 0.1919429889]` | point | $\subset [0.1919428, 0.1919430]$ |
| $(q=1/2, \gamma=71/50)$ | R3 CVX (exact L5) | $(21/50)^2 = 0.1764$ | $\sup_{L \in (0, 1]} R^{\mathrm{CVX}} < 0.1764$ (`max=0.17636873`) | $\sup_{L \in (0, 1]} R^{\mathrm{CVX}} < 0.1764$ (`max=0.17636873`) | 42 / 42 | exact $0.1764$ |
| $(q=1/2, \gamma=3/2)$ | R3 NCVX (exact L5) | $(1/2)^2 = 0.25$ | $\sup_{L \in (0, 1]} R < 0.25$ (`max=0.24988634`) | $\sup_{L \in (0, 1]} R < 0.25$ (`max=0.24988634`) | 32 / 32 | exact $0.25$ |
| $(q=1/4, \gamma=43/25)$ | R3 NCVX (exact L5) | $(18/25)^2 = 0.5184$ | $\sup_{L \in (0, 3]} R < 0.5184$ (`max=0.51839679`) | $\sup_{L \in (0, 3]} R < 0.5184$ (`max=0.51839679`) | 58 / 58 | exact $0.5184$ |

> **Statement-Level Precision Remark for $\Phi(71/50, 1/2)$**: Both Stack A and Stack B (and independent 60-digit `mpmath` evaluation) certify that the true continuum supremum over $L \in (0, 1]$ at $(q, \gamma) = (1/2, 71/50)$ (attained at $L^* \approx 0.7990055788775$ in Subcase 2 with $s^* \approx 0.4489507787 < u_0 \approx 0.7964688051$, realized in $d = 2$ by Lemma L4) satisfies
> $$\Phi(71/50, 1/2) = 0.19194307639874\dots \in [0.1919430762,\, 0.1919430899] \subset [0.191943076,\, 0.191943090],$$
> strictly exceeding the blueprint's upper endpoint $0.1919430$ by $+7.64 \times 10^{-8}$. By contrast, the rational slice $L = 4/5$ evaluates to $r(71/50, 1/2, 4/5) \in [0.1919429888, 0.1919429889] \subset [0.1919428, 0.1919430]$. Thus the blueprint interval $[0.1919428, 0.1919430]$ encloses the $L = 4/5$ slice rather than the continuum supremum; the true certified continuum bracket is $[0.191943076, 0.191943090]$ (strictly separating $\Phi(71/50, 1/2) > 0.191943076 > 0.1764 = \Phi^{\mathrm{CVX}}(71/50, 1/2)$). All other benchmark intervals in Lemma L6 are verified strictly true.

---

## 3. Exactness in Dimension $d = 1$ (Sharp Dimension Threshold $d = 2$)

**Proposition 3.1 (1D Exactness for All $(q, \gamma) \in (0, 1) \times (0, 2)$).**
For every $q \in (0, 1)$ and every $\gamma \in (0, 2)$,
$$\rho_{\mathrm{PL}}^{(d=1)}(\gamma, q) := \sup\left\{\frac{f(x_0 - \gamma f'(x_0))}{f(x_0)} \;\middle|\; f \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}),\; x_0 \in \mathbb{R},\; f(x_0) > 0\right\} = \max\{1 - \gamma q,\, \gamma - 1\}^2.$$

**Proof.**
**Lower bound**: The quadratics $f_1(x) := \frac{q}{2} x^2$ and $f_2(x) := \frac{1}{2} x^2$ both belong to $\mathcal{F}_q^{\mathrm{PL}}(\mathbb{R})$ (globally $1$-smooth since $0 < q < 1$, $\inf f_i = 0$, and $(f_1')^2 = 2q f_1$, $(f_2')^2 = 2 f_2 \ge 2q f_2$). At $x_0 = 1$, they yield exact single-step contraction ratios
$$\frac{f_1(1 - \gamma q)}{f_1(1)} = (1 - \gamma q)^2, \qquad \frac{f_2(1 - \gamma)}{f_2(1)} = (\gamma - 1)^2.$$
Since $\gamma \in (0, 2)$ and $q \in (0, 1)$, we have $\max\{|1 - \gamma q|, |\gamma - 1|\} = \max\{1 - \gamma q, \gamma - 1\}$:
- If $\gamma \le 1$, then $1 - \gamma q > 1 - \gamma = |\gamma - 1| \ge 0$ and $1 - \gamma q > 0 \ge \gamma - 1$;
- If $\gamma > 1$, then $\gamma - 1 > 0$, while if $1 - \gamma q < 0$, then $|1 - \gamma q| = \gamma q - 1 < \gamma - 1$.
Hence $\max\{(1 - \gamma q)^2, (\gamma - 1)^2\} = \max\{1 - \gamma q, \gamma - 1\}^2$, proving $\rho_{\mathrm{PL}}^{(d=1)}(\gamma, q) \ge \max\{1 - \gamma q, \gamma - 1\}^2$.

**Upper bound**: Let $f \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R})$ and $x_0 \in \mathbb{R}$ with $f(x_0) > 0$. By $q$-PL, $f'(x_0)^2 \ge 2q f(x_0) > 0$, so $f'(x_0) \neq 0$. By translation ($x \mapsto x + x_0$), reflection ($x \mapsto -x$ if $f'(x_0) < 0$), and quadratic dilation ($\tilde{f}(x) := \lambda^{-2} f(\lambda x)$ with $\lambda = |f'(x_0)| > 0$), we may normalize without loss of generality to
$$x_0 = 0, \qquad f'(0) = 1, \qquad x_1 = -\gamma, \qquad \frac{1}{2} \le f(0) \le \frac{1}{2q},$$
where $f(0) \ge \frac{1}{2}$ follows from $0 \le f(-1) \le f(0) - f'(0) + \frac{1}{2} = f(0) - \frac{1}{2}$ (descent lemma for $1$-smoothness) and $f(0) \le \frac{1}{2q}$ is $q$-PL at $0$. We partition into two exhaustive cases on $[-\gamma, 0]$:

- **Case 1 ($\exists\, x^* \in [-\gamma, 0]$ with $f(x^*) = 0$)**:
  Since $f \ge 0$ everywhere and $f$ is differentiable, $x^*$ is a global minimizer, so $f'(x^*) = 0$. By global $1$-smoothness,
  $$1 = f'(0) - f'(x^*) \le |0 - x^*| = -x^*,$$
  so $-\gamma \le x^* \le -1$. (In particular, this case is vacuous for $\gamma < 1$, and for $\gamma = 1$ forces $x^* = -1 = -\gamma$, giving $f(-\gamma)/f(0) = 0 \le \max\{1 - \gamma q, \gamma - 1\}^2$.) Thus $\gamma \ge 1$ and $0 \le x^* - (-\gamma) = \gamma + x^* \le \gamma - 1$. Applying $1$-smoothness at $x^*$ (where $f(x^*) = f'(x^*) = 0$) yields
  $$f(-\gamma) \le f(x^*) + f'(x^*)(-\gamma - x^*) + \frac{1}{2}(-\gamma - x^*)^2 \le \frac{1}{2}(\gamma - 1)^2.$$
  Combining with $f(0) \ge \frac{1}{2}$ gives
  $$\frac{f(-\gamma)}{f(0)} \le (\gamma - 1)^2 \le \max\{1 - \gamma q,\, \gamma - 1\}^2.$$

- **Case 2 ($f(t) > 0$ for all $t \in [-\gamma, 0]$)**:
  By $q$-PL, $|f'(t)| \ge \sqrt{2q f(t)} > 0$ for every $t \in [-\gamma, 0]$. Since $f'$ is continuous ($1$-Lipschitz) and $f'(0) = 1 > 0$, the Intermediate Value Theorem forces $f'(t) > 0$ for all $t \in [-\gamma, 0]$, hence $f'(t) \ge \sqrt{2q f(t)}$ on $[-\gamma, 0]$. Define $g(t) := \sqrt{2 f(t)}$ on $[-\gamma, 0]$. Because $f$ is $C^1$ and strictly positive on $[-\gamma, 0]$, $g$ is $C^1$ on $[-\gamma, 0]$ with
  $$g'(t) = \frac{f'(t)}{\sqrt{2 f(t)}} \ge \sqrt{q} \qquad \forall t \in [-\gamma, 0].$$
  Integrating from $-\gamma$ to $0$ yields
  $$g(0) - g(-\gamma) = \int_{-\gamma}^0 g'(t)\, dt \ge \gamma\sqrt{q}.$$
  Since $0 < g(0) = \sqrt{2 f(0)} \le \frac{1}{\sqrt{q}}$ (from $q$-PL at $0$) and $g(-\gamma) > 0$, dividing by $g(0)$ gives
  $$0 < \frac{g(-\gamma)}{g(0)} \le 1 - \frac{\gamma\sqrt{q}}{g(0)} \le 1 - \gamma q.$$
  (Note that $g(-\gamma) > 0$ automatically implies $1 - \gamma q > 0$, so Case 2 cannot occur when $\gamma q \ge 1$.) Squaring both sides of $0 < g(-\gamma)/g(0) \le 1 - \gamma q$ gives
  $$\frac{f(-\gamma)}{f(0)} = \left(\frac{g(-\gamma)}{g(0)}\right)^2 \le (1 - \gamma q)^2 \le \max\{1 - \gamma q,\, \gamma - 1\}^2.$$

Combining the upper and lower bounds yields $\rho_{\mathrm{PL}}^{(d=1)}(\gamma, q) = \max\{1 - \gamma q, \gamma - 1\}^2$ for all $(q, \gamma) \in (0, 1) \times (0, 2)$. Together with the certified $d = 2$ strict separations in Section 1 across all three sub-regimes of $(1, \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q))$, this proves that $d = 2$ is the exact sharp dimension threshold for exceeding the 1D quadratic rate. $\blacksquare$

---

## L7: Exact Characterization of the Convex q-PL Subclass

**Statement**: Fix q in (0, 1), set qt := q/(1 - q) > 0, and let gamma in (1, 2 - q). Define rho_{PL}^{cvx}(gamma, q) := sup{f(x_0 - gamma*grad f(x_0))/f(x_0) : d >= 1, f in F_q^{PL,cvx}(R^d), x_0 in R^d, f(x_0) > 0}, the convex phase-boundary polynomial P_{cvx}(gamma, q) := q*gamma^2 + (1 - 2*q)*gamma - 2*(1 - q), and its unique root gamma_crit^{CVX}(q) := (2*q - 1 + sqrt(1 + 4*q - 4*q^2))/(2*q) in (2/(1 + q), 2 - q). (1) Convex Half-Space Obstacle Curve & Well-Posed Two-Branch Objective: For every L in (0, 1/qt], set alpha_L := arcsin(qt*L) in (0, pi/2] and alpha(s) := arcsin(qt*(L - s)) in [0, alpha_L] for s in [0, L]. The unit-speed convex obstacle curve z_bar_{cvx}(s) := (x_bar_{cvx}(s), y_bar_{cvx}(s)) with x_bar_{cvx}(s) := -qt*L*s + (qt/2)*s^2 = (sin^2(alpha(s)) - sin^2(alpha_L))/(2*qt) and y_bar_{cvx}(s) := (1/(2*qt))*[(alpha_L + sin(alpha_L)*cos(alpha_L)) - (alpha(s) + sin(alpha(s))*cos(alpha(s)))] lies in C^1([0, L]) cap C^inf((0, L]) (including at the exact endpoint L = 1/qt where alpha_L = pi/2, T_{cvx}(0) = (-1, 0), N_{cvx}(0) = (0, 1)), with unit tangent T_{cvx}(s) = (-sin(alpha(s)), cos(alpha(s))), clockwise-inward unit normal N_{cvx}(s) = (cos(alpha(s)), sin(alpha(s))), and positive curvature kappa_{cvx}(s) = qt/cos(alpha(s)) > 0 on (0, L]. Setting x_1 := (1 - gamma, 0), chi_{cvx}(u) := <z_bar_{cvx}(u) - x_1, N_{cvx}(u)>, p_{cvx}(u) := <z_bar_{cvx}(u) - x_1, T_{cvx}(u)>, and h_{cvx}(s) := (qt/2)*(L - s)^2 + (1/2)*||z_bar_{cvx}(s) - x_1||_2^2, chi_{cvx} has at most one root u_d in (0, L], existing in (0, L) iff chi_{cvx}(L) = gamma - 1 - (qt/2)*L^2 < 0 (with p_{cvx}(u_d) = R_d := ||z_bar_{cvx}(u_d) - x_1||_2 > 0, chi_{cvx} > 0 on (0, u_d), chi_{cvx} < 0 on (u_d, L]). Exactly one of two branches holds: [Branch B — Arc + Tangent-Ray Detachment] chi_{cvx}(L) < 0 and R_d <= qt*(L - u_d), where u_0 := u_d, s* := (qt*L + u_d - R_d)/(1 + qt) in [u_d, L), and E_{exact}^{cvx}(gamma, q, L) := (q/2)*(R_d + L - u_d)^2 = (qt/2)*(L - s*)^2 + (1/2)*(R_d + s* - u_d)^2; [Branch A — Pure-Arc] otherwise, setting u_{max} := u_d if chi_{cvx}(L) < 0 and u_{max} := L otherwise, h_{cvx}'(s) = -qt*(L - s) + p_{cvx}(s) has a unique root s* in (0, u_{max}), with u_0 := s* and E_{exact}^{cvx}(gamma, q, L) := h_{cvx}(s*). In both branches, 0 < u_0 <= s* < L holds unconditionally. (2) All-Dimension Involute Reachability Upper Bound: Starting from L1(2)(a)'s convex half-space obstacle w_1(s) <= -qt*L*s + (qt/2)*s^2, 1D concave linearization + IBP (handling L = 1/qt via 0 <= mu(delta)*h(delta) <= (sqrt(qt)/2)*delta^(3/2) -> 0), containment in the involute exterior Omega^{cvx}, the C^1 Eikonal arrival time T_{arr}^{cvx} with leftward eps-shift, and four-arc boundary maximization on S^{cvx}(s*) prove that for EVERY d >= 1, EVERY f in F_q^{PL,cvx}(R^d), and EVERY x_0 in R^d with f(x_0) > 0, f(x_0 - gamma*grad f(x_0))/f(x_0) <= Phi^{CVX}(gamma, q) := max_{L in [0, 1/qt]} R^{CVX}(gamma, q, L), where R^{CVX}(gamma, q, L) := E_{exact}^{cvx}(gamma, q, L)/(1/2 + (qt/2)*L^2) for L in (0, 1/qt] and R^{CVX}(gamma, q, 0) := (gamma - 1)^2. (3) Unified Explicit d = 2 Convex Extremizer Family: For every (q, gamma) in (0, 1) x (1, 2 - q) and L in (0, 1/qt], with z_0 := z_bar_{cvx}(u_0), T_0 := T_{cvx}(u_0), p_{end} := z_0 + (L - u_0)*T_0, K_{u_0}^{cvx} := conv(z_bar_{cvx}([0, u_0]) U [z_0, p_{end}]), and t_+(v) := <v - z_0, T_0>_+, the closed proper convex potential psi_{q, L, u_0}^{cvx}(v) := (qt/2)*L^2 + v_1 + (qt/2)*(t_+(v))^2 + iota_{K_{u_0}^{cvx}}(v) satisfies inf psi_{q, L, u_0}^{cvx} = 0 and ||g||_2^2 >= 2*qt*psi_{q, L, u_0}^{cvx}(v) for all v in dom(partial psi_{q, L, u_0}^{cvx}) and g in partial psi_{q, L, u_0}^{cvx}(v), so its Moreau envelope f_{q, L, u_0}^{cvx}(x) := inf_v {psi_{q, L, u_0}^{cvx}(v) + (1/2)*||x - v||_2^2} belongs globally to F_q^{PL,cvx}(R^2) (via L1(1)) and satisfies f(e_1) = 1/2 + (qt/2)*L^2, grad f(e_1) = e_1, and f((1 - gamma)*e_1) = E_{exact}^{cvx}(gamma, q, L). Moreover, L -> R^{CVX}(gamma, q, L) extends continuously to [0, 1/qt] via the exact minimax representation E_{exact}^{cvx}(gamma, q, L) = max_{u in [0, L]} min_{s in [0, L]} G_tilde_L^{cvx}(u, s), so rho_{PL}^{cvx}(gamma, q) = Phi^{CVX}(gamma, q) is attained identically in d = 2 (and every d >= 2). (4) Global Strict Separation on ALL of (1, gamma_crit^{CVX}(q)): Setting beta_{cvx}(gamma, q) := -(gamma*q*P_{cvx}(gamma, q))/((1 - q)*(1 - q + gamma*q)), for all L in (0, 1/qt], R^{CVX}(gamma, q, L) satisfies the exact expansion R^{CVX}(gamma, q, L) = (gamma - 1)^2 + beta_{cvx}(gamma, q)*L^2 + O(L^4) with explicit non-asymptotic remainder bound |R^{CVX}(gamma, q, L) - ((gamma - 1)^2 + beta_{cvx}(gamma, q)*L^2)| <= (|beta_{cvx}(gamma, q)|*qt + 2*qt^2)*L^4. Combined with L5(3)(b) on (1, 2/(1 + q)], this proves rho_{PL}^{cvx}(gamma, q) = Phi^{CVX}(gamma, q) > max{1 - gamma*q, gamma - 1}^2 strictly for ALL q in (0, 1) and ALL gamma in (1, gamma_crit^{CVX}(q)), while rho_{PL}^{cvx}(gamma, q) = Phi^{CVX}(gamma, q) = (gamma - 1)^2 identically on [gamma_crit^{CVX}(q), 2 - q) (L5(2)).

**Strategy**: Blind-Verified Analytic / Symbolic Closure

# Proof of Lemma L7 (Exact Characterization of the Convex $q$-PL Subclass $\mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R}^d)$)

Fix $q \in (0, 1)$, set $\tilde{q} := \frac{q}{1 - q} > 0$, and fix any step size $\gamma \in (1, 2 - q)$. Record the elementary parameter identities
$$
1 + \tilde{q} = \frac{1}{1 - q}, \qquad \frac{\tilde{q}}{1 + \tilde{q}} = q, \qquad \frac{1}{1 + \tilde{q}} = 1 - q,
$$
together with $\gamma - 1 \in (0, 1 - q)$, $1 - \gamma q > 1 - (2 - q)q = (1 - q)^2 > 0$, and $(\gamma - 1)\tilde{q} < q < 1$. Throughout, $\|\cdot\|_2$ and $\langle \cdot, \cdot \rangle$ denote the Euclidean norm and inner product on $\mathbb{R}^d$ (and on $\mathbb{R}^2$ after cylindrical projection, with $e_1 = (1, 0)$, $e_2 = (0, 1)$, $x_0 := e_1$, and $x_1 := (1 - \gamma) e_1 = (1 - \gamma, 0)$), and
$$
\rho_{\mathrm{PL}}^{\mathrm{cvx}}(\gamma, q) := \sup\left\{ \frac{f\big(x_0 - \gamma \nabla f(x_0)\big)}{f(x_0)} \;\middle|\; d \in \mathbb{Z}_{\ge 1},\; f \in \mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R}^d),\; x_0 \in \mathbb{R}^d,\; f(x_0) > 0 \right\}.
$$
Recall from **Lemma L5** the convex phase-boundary polynomial and critical step size:
$$
P_{\mathrm{cvx}}(\gamma, q) := q\gamma^2 + (1 - 2q)\gamma - 2(1 - q), \qquad \gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q) := \frac{2q - 1 + \sqrt{1 + 4q - 4q^2}}{2q} \in \left(\frac{2}{1 + q},\, 2 - q\right),
$$
satisfying $P_{\mathrm{cvx}}(\gamma, q) < 0$ for $\gamma \in (1, \gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q))$ and $P_{\mathrm{cvx}}(\gamma, q) \ge 0$ for $\gamma \in [\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q), 2 - q)$.

---

## Proof of Part (1): Convex Half-Space Obstacle Curve and Well-Posed Two-Branch Objective

Fix $L \in (0, 1/\tilde{q}]$, so $\tilde{q} L \in (0, 1]$ and $\alpha_L := \arcsin(\tilde{q} L) \in (0, \pi/2]$ (with $\alpha_L = \pi/2$ if and only if $L = 1/\tilde{q}$).

### 1.1. Curve Regularity, Frenet Frame, and Exact Endpoint Behavior at $L = 1/\tilde{q}$

For $s \in [0, L]$, set $\alpha(s) := \arcsin\big(\tilde{q}(L - s)\big) \in [0, \alpha_L]$. Then identically on $[0, L]$:
$$
\sin\alpha(s) = \tilde{q}(L - s) \in [0, \tilde{q} L] \subseteq [0, 1], \qquad \cos\alpha(s) = \sqrt{1 - \tilde{q}^2(L - s)^2} \in [\cos\alpha_L, 1] \subseteq [0, 1],
$$
with $\cos\alpha(s) > 0$ strictly for all $s \in (0, L]$, and $\cos\alpha(0) = \cos\alpha_L = \sqrt{1 - \tilde{q}^2 L^2} \ge 0$ (equal to $0$ if and only if $L = 1/\tilde{q}$). Hence $\alpha \in C^0([0, L]) \cap C^\infty((0, L])$ (and $\alpha \in C^\infty([0, L])$ whenever $L < 1/\tilde{q}$), strictly decreasing from $\alpha(0) = \alpha_L$ to $\alpha(L) = 0$, with
$$
\alpha'(s) = -\frac{\tilde{q}}{\sqrt{1 - \tilde{q}^2(L - s)^2}} = -\frac{\tilde{q}}{\cos\alpha(s)} < 0 \qquad \forall\, s \in (0, L].
$$

Define $\bar{z}_{\mathrm{cvx}}(s) := \big(\bar{x}_{\mathrm{cvx}}(s),\, \bar{y}_{\mathrm{cvx}}(s)\big)$ on $[0, L]$ by
$$
\bar{x}_{\mathrm{cvx}}(s) := -\tilde{q} L s + \frac{\tilde{q}}{2} s^2 = \frac{\tilde{q}^2(L - s)^2 - \tilde{q}^2 L^2}{2\tilde{q}} = \frac{\sin^2\alpha(s) - \sin^2\alpha_L}{2\tilde{q}},
$$
$$
\bar{y}_{\mathrm{cvx}}(s) := \int_0^s \sqrt{1 - \tilde{q}^2(L - t)^2}\,dt = \frac{1}{2\tilde{q}}\Big[(\alpha_L + \sin\alpha_L\cos\alpha_L) - \big(\alpha(s) + \sin\alpha(s)\cos\alpha(s)\big)\Big].
$$
To verify the closed-form evaluation of $\bar{y}_{\mathrm{cvx}}(s)$ (valid on all of $[0, L]$ including at the endpoint $L = 1/\tilde{q}$ where $\alpha_L = \pi/2$), note that $J(a) := a + \sin a \cos a$ satisfies $J'(a) = 1 + \cos^2 a - \sin^2 a = 2\cos^2 a$ on $[0, \pi/2]$. On $(0, L]$, differentiating $\frac{1}{2\tilde{q}}[J(\alpha_L) - J(\alpha(s))]$ gives
$$
\frac{d}{ds}\left(\frac{J(\alpha_L) - J(\alpha(s))}{2\tilde{q}}\right) = -\frac{2\cos^2\alpha(s)}{2\tilde{q}}\left(-\frac{\tilde{q}}{\cos\alpha(s)}\right) = \cos\alpha(s) = \sqrt{1 - \tilde{q}^2(L - s)^2},
$$
and both sides are continuous on $[0, L]$ and vanish at $s = 0$, so they agree identically on $[0, L]$. Because $t \mapsto \sqrt{1 - \tilde{q}^2(L - t)^2}$ is continuous on $[0, L]$ and $C^\infty$ on $(0, L]$, the Fundamental Theorem of Calculus gives $\bar{y}_{\mathrm{cvx}} \in C^1([0, L]) \cap C^\infty((0, L])$ with $\bar{y}_{\mathrm{cvx}}'(s) = \cos\alpha(s)$ on all of $[0, L]$ (including the one-sided derivative $\bar{y}_{\mathrm{cvx}}'(0) = \cos\alpha_L = 0$ at $L = 1/\tilde{q}$). Likewise $\bar{x}_{\mathrm{cvx}} \in C^\infty([0, L])$ with $\bar{x}_{\mathrm{cvx}}'(s) = -\tilde{q}(L - s) = -\sin\alpha(s)$ on $[0, L]$.

Thus $\bar{z}_{\mathrm{cvx}} \in C^1([0, L]; \mathbb{R}^2) \cap C^\infty((0, L]; \mathbb{R}^2)$ starts at $\bar{z}_{\mathrm{cvx}}(0) = (0, 0)$ and has unit tangent and clockwise-inward unit normal
$$
T_{\mathrm{cvx}}(s) := \bar{z}_{\mathrm{cvx}}'(s) = \big(-\sin\alpha(s),\; \cos\alpha(s)\big), \qquad N_{\mathrm{cvx}}(s) := \big(T_{\mathrm{cvx}, 2}(s),\, -T_{\mathrm{cvx}, 1}(s)\big) = \big(\cos\alpha(s),\; \sin\alpha(s)\big),
$$
belonging to $C^0([0, L]; \mathbb{R}^2) \cap C^\infty((0, L]; \mathbb{R}^2)$, with $\|T_{\mathrm{cvx}}(s)\|_2 = \|N_{\mathrm{cvx}}(s)\|_2 = 1$, $\langle T_{\mathrm{cvx}}(s), N_{\mathrm{cvx}}(s) \rangle = 0$, and $\det[N_{\mathrm{cvx}}(s), T_{\mathrm{cvx}}(s)] = \cos^2\alpha(s) + \sin^2\alpha(s) = +1$ for all $s \in [0, L]$. Differentiating on $(0, L]$ gives the Frenet equations
$$
T_{\mathrm{cvx}}'(s) = \kappa_{\mathrm{cvx}}(s)\, N_{\mathrm{cvx}}(s), \qquad N_{\mathrm{cvx}}'(s) = -\kappa_{\mathrm{cvx}}(s)\, T_{\mathrm{cvx}}(s), \qquad \kappa_{\mathrm{cvx}}(s) := -\alpha'(s) = \frac{\tilde{q}}{\cos\alpha(s)} > 0.
$$
Record the endpoint and strict interior signs:
- At $s = 0$: $T_{\mathrm{cvx}}(0) = (-\tilde{q} L, \sqrt{1 - \tilde{q}^2 L^2})$ and $N_{\mathrm{cvx}}(0) = (\sqrt{1 - \tilde{q}^2 L^2}, \tilde{q} L)$; in particular, at the exact endpoint $L = 1/\tilde{q}$ ($\alpha_L = \pi/2$), $T_{\mathrm{cvx}}(0) = (-1, 0)$ and $N_{\mathrm{cvx}}(0) = (0, 1)$, while $\kappa_{\mathrm{cvx}}(s) = \frac{\tilde{q}}{\sqrt{\tilde{q} s(2 - \tilde{q} s)}} \sim \sqrt{\frac{\tilde{q}}{2 s}} \in L^1([0, L])$ with $\int_0^s \kappa_{\mathrm{cvx}}(t)\,dt = \frac{\pi}{2} - \alpha(s) < \infty$.
- On $(0, L)$: $\alpha(s) \in (0, \alpha_L) \subseteq (0, \pi/2)$, so $T_{\mathrm{cvx}, 1}(s) = -\sin\alpha(s) < 0$, $T_{\mathrm{cvx}, 2}(s) = \cos\alpha(s) > 0$, $N_{\mathrm{cvx}, 1}(s) = \cos\alpha(s) > 0$, and $N_{\mathrm{cvx}, 2}(s) = \sin\alpha(s) > 0$. Integrating $\bar{z}_{\mathrm{cvx}}(s) = \int_0^s T_{\mathrm{cvx}}(t)\,dt$ gives $\bar{x}_{\mathrm{cvx}}(s) < 0$ and $\bar{y}_{\mathrm{cvx}}(s) > 0$ for all $s \in (0, L]$.
- At $s = L$: $\alpha(L) = 0$, so the unique vertical tangent occurs exactly at the endpoint $s = L$, where $T_{\mathrm{cvx}}(L) = (0, 1)$, $N_{\mathrm{cvx}}(L) = (1, 0)$, $\bar{x}_{\mathrm{cvx}}(L) = -\frac{\tilde{q}}{2}L^2 < 0$, and $\bar{y}_{\mathrm{cvx}}(L) = \frac{\alpha_L + \sin\alpha_L\cos\alpha_L}{2\tilde{q}} > 0$.

### 1.2. Root Structure of $\chi_{\mathrm{cvx}}$ on $[0, L]$

Define on $[0, L]$:
$$
p_{\mathrm{cvx}}(u) := \langle \bar{z}_{\mathrm{cvx}}(u) - x_1,\, T_{\mathrm{cvx}}(u) \rangle, \qquad \chi_{\mathrm{cvx}}(u) := \langle \bar{z}_{\mathrm{cvx}}(u) - x_1,\, N_{\mathrm{cvx}}(u) \rangle,
$$
$$
h_{\mathrm{cvx}}(s) := \frac{\tilde{q}}{2}(L - s)^2 + \frac{1}{2}\|\bar{z}_{\mathrm{cvx}}(s) - x_1\|_2^2.
$$
Then $p_{\mathrm{cvx}}, \chi_{\mathrm{cvx}} \in C^0([0, L]) \cap C^\infty((0, L])$ with $\|\bar{z}_{\mathrm{cvx}}(u) - x_1\|_2^2 = p_{\mathrm{cvx}}(u)^2 + \chi_{\mathrm{cvx}}(u)^2$, and $h_{\mathrm{cvx}} \in C^1([0, L]) \cap C^\infty((0, L])$. Using the Frenet equations on $(0, L]$ yields
$$
p_{\mathrm{cvx}}'(u) = 1 + \kappa_{\mathrm{cvx}}(u)\chi_{\mathrm{cvx}}(u), \qquad \chi_{\mathrm{cvx}}'(u) = -\kappa_{\mathrm{cvx}}(u) p_{\mathrm{cvx}}(u), \tag{1.1}
$$
$$
h_{\mathrm{cvx}}'(s) = -\tilde{q}(L - s) + p_{\mathrm{cvx}}(s) \quad (\forall\, s \in [0, L]), \qquad h_{\mathrm{cvx}}''(s) = 1 + \tilde{q} + \kappa_{\mathrm{cvx}}(s)\chi_{\mathrm{cvx}}(s) \quad (\forall\, s \in (0, L]). \tag{1.2}
$$
Evaluating at the endpoints $s = 0$ (where $\bar{z}_{\mathrm{cvx}}(0) - x_1 = (\gamma - 1, 0)$) and $s = L$:
$$
p_{\mathrm{cvx}}(0) = -(\gamma - 1)\tilde{q} L < 0, \qquad \chi_{\mathrm{cvx}}(0) = (\gamma - 1)\sqrt{1 - \tilde{q}^2 L^2} \ge 0, \qquad h_{\mathrm{cvx}}'(0) = -\gamma\tilde{q} L < 0,
$$
$$
p_{\mathrm{cvx}}(L) = \bar{y}_{\mathrm{cvx}}(L) > 0, \qquad \chi_{\mathrm{cvx}}(L) = \gamma - 1 - \frac{\tilde{q}}{2}L^2, \qquad h_{\mathrm{cvx}}'(L) = \bar{y}_{\mathrm{cvx}}(L) > 0.
$$

Because $p_{\mathrm{cvx}} \in C^0([0, L])$ and $p_{\mathrm{cvx}}(0) < 0$, there exists $\delta \in (0, L)$ such that $p_{\mathrm{cvx}}(u) < 0$ for all $u \in [0, \delta]$. By (1.1), $\chi_{\mathrm{cvx}}'(u) = -\kappa_{\mathrm{cvx}}(u) p_{\mathrm{cvx}}(u) > 0$ on $(0, \delta]$. For every $u \in (0, \delta]$, applying the Mean Value Theorem to $\chi_{\mathrm{cvx}} \in C^0([0, u]) \cap C^1((0, u))$ yields $\chi_{\mathrm{cvx}}(u) > \chi_{\mathrm{cvx}}(0) \ge 0$ (handling both $L < 1/\tilde{q}$, where $\chi_{\mathrm{cvx}}(0) > 0$, and the boundary $L = 1/\tilde{q}$, where $\chi_{\mathrm{cvx}}(0) = 0$ is a boundary zero while $\chi_{\mathrm{cvx}} > 0$ strictly on $(0, \delta]$).

Now consider the root set $Z_{\mathrm{cvx}} := \{u \in (0, L] : \chi_{\mathrm{cvx}}(u) = 0\}$. Suppose $Z_{\mathrm{cvx}} \neq \emptyset$. Since $\chi_{\mathrm{cvx}} > 0$ on $(0, \delta]$, $Z_{\mathrm{cvx}} \subset (\delta, L]$ is compact and nonempty, so $u_d := \min Z_{\mathrm{cvx}} \in (\delta, L]$ exists, with $\chi_{\mathrm{cvx}}(u) > 0$ for all $u \in (0, u_d)$ and $\chi_{\mathrm{cvx}}(u_d) = 0$.
1. **Strict positivity $p_{\mathrm{cvx}}(u_d) = R_d > 0$**: On $(0, u_d)$, $p_{\mathrm{cvx}}'(u) = 1 + \kappa_{\mathrm{cvx}}(u)\chi_{\mathrm{cvx}}(u) > 1 > 0$, so by the Mean Value Theorem $p_{\mathrm{cvx}}$ is strictly increasing on $[0, u_d]$. If $p_{\mathrm{cvx}}(u_d) \le 0$, then $p_{\mathrm{cvx}}(u) < 0$ and hence $\chi_{\mathrm{cvx}}'(u) > 0$ on $(0, u_d)$, yielding $\chi_{\mathrm{cvx}}(u_d) > \chi_{\mathrm{cvx}}(0) \ge 0$, contradicting $\chi_{\mathrm{cvx}}(u_d) = 0$. Therefore $p_{\mathrm{cvx}}(u_d) > 0$, and by orthonormality of $\{T_{\mathrm{cvx}}(u_d), N_{\mathrm{cvx}}(u_d)\}$ together with $\chi_{\mathrm{cvx}}(u_d) = 0$,
   $$
   \bar{z}_{\mathrm{cvx}}(u_d) - x_1 = R_d\, T_{\mathrm{cvx}}(u_d), \qquad R_d := \|\bar{z}_{\mathrm{cvx}}(u_d) - x_1\|_2 = p_{\mathrm{cvx}}(u_d) > 0.
   $$
2. **Strict sign past $u_d$ and exact existence criterion**: If $u_d < L$, then $T_{\mathrm{cvx}, 1}(u_d) = -\sin\alpha(u_d) < 0$ gives $\bar{x}_{\mathrm{cvx}}(u_d) - (1 - \gamma) = R_d T_{\mathrm{cvx}, 1}(u_d) < 0$. Because $\bar{x}_{\mathrm{cvx}}' = -\sin\alpha < 0$ on $(0, L)$, every $u \in (u_d, L]$ satisfies $\bar{x}_{\mathrm{cvx}}(u) - (1 - \gamma) < \bar{x}_{\mathrm{cvx}}(u_d) - (1 - \gamma) < 0$, while $T_{\mathrm{cvx}, 1}(u) = -\sin\alpha(u) \le 0$, $T_{\mathrm{cvx}, 2}(u) = \cos\alpha(u) > 0$, and $\bar{y}_{\mathrm{cvx}}(u) > 0$. Consequently,
   $$
   p_{\mathrm{cvx}}(u) = \big(\bar{x}_{\mathrm{cvx}}(u) - (1 - \gamma)\big) T_{\mathrm{cvx}, 1}(u) + \bar{y}_{\mathrm{cvx}}(u) T_{\mathrm{cvx}, 2}(u) > 0 \implies \chi_{\mathrm{cvx}}'(u) = -\kappa_{\mathrm{cvx}}(u) p_{\mathrm{cvx}}(u) < 0 \qquad \forall\, u \in (u_d, L]. \tag{1.3}
   $$
   Hence $\chi_{\mathrm{cvx}}$ is strictly decreasing on $[u_d, L]$, so $\chi_{\mathrm{cvx}}(u) < 0$ for all $u \in (u_d, L]$. In particular, $Z_{\mathrm{cvx}} = \{u_d\}$, and by the Intermediate Value Theorem:
   - $Z_{\mathrm{cvx}} \neq \emptyset$ if and only if $\chi_{\mathrm{cvx}}(L) = \gamma - 1 - \frac{\tilde{q}}{2}L^2 \le 0$;
   - the unique root satisfies $u_d \in (0, L)$ if and only if $\chi_{\mathrm{cvx}}(L) < 0$, and $u_d = L$ if and only if $\chi_{\mathrm{cvx}}(L) = 0$ (in which case $R_d = p_{\mathrm{cvx}}(L) = \bar{y}_{\mathrm{cvx}}(L) > 0 = \tilde{q}(L - L)$).

### 1.3. Well-Posed Two-Branch Objective $E_{\mathrm{exact}}^{\mathrm{cvx}}(\gamma, q, L)$ and Unconditional Ordering $0 < u_0 \le s^* < L$

The condition "$\chi_{\mathrm{cvx}}(L) < 0$ (so $u_d \in (0, L)$ exists) and $R_d \le \tilde{q}(L - u_d)$" partitions all $(q, \gamma, L) \in (0, 1) \times (1, 2 - q) \times (0, 1/\tilde{q}]$ into two mutually exclusive and exhaustive branches:

- **Branch B (Arc + Tangent-Ray Detachment)**: $\chi_{\mathrm{cvx}}(L) < 0$ and $R_d \le \tilde{q}(L - u_d)$ (equivalently $h_{\mathrm{cvx}}'(u_d) = R_d - \tilde{q}(L - u_d) \le 0$). Set $u_0 := u_d \in (0, L)$ and
  $$
  s^* := \frac{\tilde{q} L + u_d - R_d}{1 + \tilde{q}}.
  $$
  Then $s^* - u_d = \frac{\tilde{q}(L - u_d) - R_d}{1 + \tilde{q}} \ge 0$ and $L - s^* = \frac{R_d + L - u_d}{1 + \tilde{q}} > 0$ (as $R_d > 0$ and $u_d < L$), so $0 < u_0 \le s^* < L$ holds unconditionally. Using $\frac{1}{1 + \tilde{q}} = 1 - q$ and $\frac{\tilde{q}}{1 + \tilde{q}} = q$ gives $L - s^* = (1 - q)(R_d + L - u_d)$ and $R_d + s^* - u_d = \tilde{q}(L - s^*) = q(R_d + L - u_d)$, whence
  $$
  E_{\mathrm{exact}}^{\mathrm{cvx}}(\gamma, q, L) := \frac{q}{2}(R_d + L - u_d)^2 = \frac{\tilde{q}}{2}(L - s^*)^2 + \frac{1}{2}(R_d + s^* - u_d)^2 = \frac{\tilde{q}}{2}(L - s^*)^2 + \frac{1}{2}\big\|\bar{z}_{\mathrm{cvx}}(u_0) + (s^* - u_0) T_{\mathrm{cvx}}(u_0) - x_1\big\|_2^2.
  $$

- **Branch A (Pure-Arc)**: Either $\chi_{\mathrm{cvx}}(L) \ge 0$, or ($\chi_{\mathrm{cvx}}(L) < 0$ and $R_d > \tilde{q}(L - u_d)$). Set $u_{\max} := u_d \in (0, L)$ if $\chi_{\mathrm{cvx}}(L) < 0$, and $u_{\max} := L$ if $\chi_{\mathrm{cvx}}(L) \ge 0$. In either case $u_{\max} \in (0, L]$ and $\chi_{\mathrm{cvx}}(s) > 0$ for all $s \in (0, u_{\max})$. By (1.2), $h_{\mathrm{cvx}}''(s) = 1 + \tilde{q} + \kappa_{\mathrm{cvx}}(s)\chi_{\mathrm{cvx}}(s) > 1 + \tilde{q} > 0$ on $(0, u_{\max})$, so $h_{\mathrm{cvx}}'$ is strictly increasing on $[0, u_{\max}]$, with endpoint signs $h_{\mathrm{cvx}}'(0) = -\gamma\tilde{q} L < 0$ and $h_{\mathrm{cvx}}'(u_{\max}) > 0$ (equal to $R_d - \tilde{q}(L - u_d) > 0$ if $u_{\max} = u_d$, and to $\bar{y}_{\mathrm{cvx}}(L) > 0$ if $u_{\max} = L$). By the Intermediate Value Theorem and strict monotonicity, $h_{\mathrm{cvx}}'$ has a unique root $s^* \in (0, u_{\max}) \subseteq (0, L)$. Set $u_0 := s^*$ and
  $$
  E_{\mathrm{exact}}^{\mathrm{cvx}}(\gamma, q, L) := h_{\mathrm{cvx}}(s^*) = \frac{\tilde{q}}{2}(L - s^*)^2 + \frac{1}{2}\|\bar{z}_{\mathrm{cvx}}(s^*) - x_1\|_2^2.
  $$

*(Interface continuity: along $R_d = \tilde{q}(L - u_d)$, both branches agree identically with $u_0 = s^* = u_d$ and $E_{\mathrm{exact}}^{\mathrm{cvx}} = \frac{\tilde{q}(1 + \tilde{q})}{2}(L - u_d)^2 = \frac{q}{2}(R_d + L - u_d)^2$.)*

In both branches, $0 < u_0 \le s^* < L$ holds unconditionally, with the unified optimality identities
$$
h_{\mathrm{cvx}}'(u_0) + (1 + \tilde{q})(s^* - u_0) = 0, \qquad \chi_{\mathrm{cvx}}(u_0) \ge 0, \qquad \chi_{\mathrm{cvx}} > 0 \text{ on } (0, u_0), \qquad \chi_{\mathrm{cvx}} < 0 \text{ on } (u_0, s^*], \tag{1.4}
$$
$$
E_{\mathrm{exact}}^{\mathrm{cvx}}(\gamma, q, L) = \frac{\tilde{q}}{2}(L - s^*)^2 + \frac{1}{2}\big\|\bar{z}_{\mathrm{cvx}}(u_0) + (s^* - u_0) T_{\mathrm{cvx}}(u_0) - x_1\big\|_2^2, \tag{1.5}
$$
and for every $s \in (0, s^*]$, $\alpha(s) \in [\alpha(s^*), \alpha_L) \subset (0, \pi/2)$, so $T_{\mathrm{cvx}, 1}(s) < 0$, $T_{\mathrm{cvx}, 2}(s) > 0$, $N_{\mathrm{cvx}, 1}(s) > 0$, and $N_{\mathrm{cvx}, 2}(s) > 0$.

---

## Proof of Part (2): All-Dimension Involute Reachability Upper Bound

Fix any $L \in (0, 1/\tilde{q}]$ with $u_0, s^*, E_{\mathrm{exact}}^{\mathrm{cvx}}(\gamma, q, L)$ from Part (1), and let $w = (w_1, w_2) : [0, L] \to \mathbb{R} \times [0, +\infty)$ be any $1$-Lipschitz curve with $w(0) = (0, 0)$ satisfying the convex half-space obstacle
$$
w_1(s) \le \bar{x}_{\mathrm{cvx}}(s) = -\tilde{q} L s + \frac{\tilde{q}}{2} s^2 \qquad \forall\, s \in [0, L]. \tag{2.1}
$$

### Step 2.1: 1D Concave Linearization and Integration by Parts

Since $w$ is $1$-Lipschitz on $[0, L]$, both $w_1$ and $w_2$ are Lipschitz (hence absolutely continuous and a.e. differentiable by Rademacher's theorem) with $w_1'(s)^2 + w_2'(s)^2 \le 1$ a.e. on $(0, L)$, whence $|w_1'(s)| \le 1$ and $w_2'(s) \le |w_2'(s)| \le \sqrt{1 - w_1'(s)^2}$ a.e. on $(0, L)$.

For every $v \in [-1, 1]$ and $v_0 \in (-1, 1)$, we have $1 - v v_0 > 0$ and $(1 - v v_0)^2 - (1 - v^2)(1 - v_0^2) = (v - v_0)^2 \ge 0$; taking square roots and dividing by $\sqrt{1 - v_0^2} > 0$ yields the exact concave linearization
$$
\sqrt{1 - v^2} \le \sqrt{1 - v_0^2} - \frac{v_0}{\sqrt{1 - v_0^2}}(v - v_0).
$$
For $s \in (0, L)$, set $v_0 := \bar{x}_{\mathrm{cvx}}'(s) = -\sin\alpha(s) \in (-1, 0)$, so $\sqrt{1 - v_0^2} = \cos\alpha(s) = \bar{y}_{\mathrm{cvx}}'(s) > 0$ and $-\frac{v_0}{\sqrt{1 - v_0^2}} = \tan\alpha(s) =: \mu(s) > 0$. Setting $h(s) := \bar{x}_{\mathrm{cvx}}(s) - w_1(s) \ge 0$ (by (2.1)), we have $h$ Lipschitz on $[0, L]$ with $h(0) = 0$ and $w_1'(s) - \bar{x}_{\mathrm{cvx}}'(s) = -h'(s)$ a.e., so applying the linearization at $v = w_1'(s)$ gives
$$
w_2'(s) \le \bar{y}_{\mathrm{cvx}}'(s) - \mu(s)\, h'(s) \qquad \text{a.e. on } (0, L).
$$
On $(0, L)$, $\mu \in C^\infty((0, L))$ is strictly decreasing because
$$
\mu'(s) = \sec^2\alpha(s)\,\alpha'(s) = -\frac{\tilde{q}}{\cos^3\alpha(s)} < 0.
$$
Fix any $t \in (0, s^*]$ and any $\delta \in (0, t)$. Since $w_2, \bar{y}_{\mathrm{cvx}}, h$ are Lipschitz on $[\delta, t]$ and $\mu \in C^\infty([\delta, t])$, integrating over $[\delta, t]$ and integrating by parts gives
$$
w_2(t) - w_2(\delta) \le \bar{y}_{\mathrm{cvx}}(t) - \bar{y}_{\mathrm{cvx}}(\delta) - \int_\delta^t \mu(s) h'(s)\,ds
= \bar{y}_{\mathrm{cvx}}(t) - \bar{y}_{\mathrm{cvx}}(\delta) - \mu(t) h(t) + \mu(\delta) h(\delta) + \int_\delta^t \mu'(s) h(s)\,ds.
$$
Because $\mu'(s) < 0$ and $h(s) \ge 0$ on $[\delta, t]$, the last integral is $\le 0$, so
$$
w_2(t) - w_2(\delta) \le \bar{y}_{\mathrm{cvx}}(t) - \bar{y}_{\mathrm{cvx}}(\delta) - \mu(t) h(t) + \mu(\delta) h(\delta).
$$
Let $\delta \to 0^+$. By continuity, $w_2(\delta) \to 0$ and $\bar{y}_{\mathrm{cvx}}(\delta) \to 0$. For the nonnegative boundary term $\mu(\delta) h(\delta)$:
- **Case $L < 1/\tilde{q}$**: $\alpha_L < \pi/2$, so $\mu$ extends continuously to $[0, L)$ with finite value $\mu(0) = \tan\alpha_L$, while $h(\delta) \to h(0) = 0$; hence $\mu(\delta) h(\delta) \to 0$.
- **Case $L = 1/\tilde{q}$**: Here $\tilde{q} L = 1$ and $\bar{x}_{\mathrm{cvx}}(\delta) = -\delta + \frac{\tilde{q}}{2}\delta^2$. Because $w_1$ is $1$-Lipschitz with $w_1(0) = 0$, $w_1(\delta) \ge -\delta$, so
  $$
  0 \le h(\delta) = \bar{x}_{\mathrm{cvx}}(\delta) - w_1(\delta) \le \left(-\delta + \frac{\tilde{q}}{2}\delta^2\right) - (-\delta) = \frac{\tilde{q}}{2}\delta^2.
  $$
  Meanwhile, for all $\delta \in (0, \min(t, L/2)]$, $1 - \tilde{q}^2(L - \delta)^2 = 1 - (1 - \tilde{q}\delta)^2 = \tilde{q}\delta(2 - \tilde{q}\delta) \ge \tilde{q}\delta$ and $1 - \tilde{q}\delta \le 1$, so $0 < \mu(\delta) \le (\tilde{q}\delta)^{-1/2}$. Therefore
  $$
  0 \le \mu(\delta) h(\delta) \le \frac{\sqrt{\tilde{q}}}{2}\,\delta^{3/2} \xrightarrow{\delta \to 0^+} 0.
  $$

Passing to $\delta \to 0^+$ yields, for every $t \in (0, s^*]$,
$$
0 \le w_2(t) \le \bar{y}_{\mathrm{cvx}}(t) - \tan\alpha(t)\big(\bar{x}_{\mathrm{cvx}}(t) - w_1(t)\big) \le \bar{y}_{\mathrm{cvx}}(t) \le \bar{y}_{\mathrm{cvx}}(s^*), \tag{2.2}
$$
which also holds trivially at $t = 0$.

### Step 2.2: Global Diffeomorphic Foliation and Containment in $\Omega^{\mathrm{cvx}}$

Define the right boundary curve $\Gamma^{\mathrm{cvx}} := \bar{z}_{\mathrm{cvx}}([0, s^*]) \cup \{\bar{z}_{\mathrm{cvx}}(s^*) + \lambda T_{\mathrm{cvx}}(s^*) : \lambda \ge 0\}$. Because $\bar{y}_{\mathrm{cvx}}(0) = 0$, $\bar{y}_{\mathrm{cvx}}'(s) = \cos\alpha(s) > 0$ on $(0, s^*]$, and $T_{\mathrm{cvx}, 2}(s^*) = \cos\alpha(s^*) > 0$, $\Gamma^{\mathrm{cvx}}$ is the graph $\{(X_\Gamma^{\mathrm{cvx}}(y), y) : y \ge 0\}$ of the continuous strictly decreasing function $X_\Gamma^{\mathrm{cvx}} : [0, +\infty) \to (-\infty, 0]$ defined by
$$
X_\Gamma^{\mathrm{cvx}}(y) := \begin{cases}
\bar{x}_{\mathrm{cvx}}\big(\bar{y}_{\mathrm{cvx}}^{-1}(y)\big), & 0 \le y \le \bar{y}_{\mathrm{cvx}}(s^*), \\
\bar{x}_{\mathrm{cvx}}(s^*) - \tan\alpha(s^*)\,\big(y - \bar{y}_{\mathrm{cvx}}(s^*)\big), & y > \bar{y}_{\mathrm{cvx}}(s^*),
\end{cases}
$$
with $X_\Gamma^{\mathrm{cvx}}(0) = 0$. Set $\theta_0 := \frac{\pi}{2} + \alpha_L \in (\frac{\pi}{2}, \pi]$ (so $T_{\mathrm{cvx}}(0) = (\cos\theta_0, \sin\theta_0)$, with $\theta_0 = \pi \iff L = 1/\tilde{q}$), and define
$$
\Omega_I^{\mathrm{cvx}} := \big\{\lambda(\cos\theta, \sin\theta) : \lambda \ge 0,\; \theta \in [\theta_0, \pi]\big\}, \qquad
\Omega_{II}^{\mathrm{cvx}} := \big\{\Phi_{\mathrm{cvx}}(u, \lambda) := \bar{z}_{\mathrm{cvx}}(u) + \lambda T_{\mathrm{cvx}}(u) : u \in [0, s^*],\; \lambda \ge 0\big\},
$$
and $\Omega^{\mathrm{cvx}} := \Omega_I^{\mathrm{cvx}} \cup \Omega_{II}^{\mathrm{cvx}}$. We verify the exact foliation structure of $\Phi_{\mathrm{cvx}}$:
1. **Smoothness and positive Jacobian**: $\Phi_{\mathrm{cvx}}$ is continuous on $[0, s^*] \times [0, +\infty)$ and $C^\infty$ on $(0, s^*) \times (0, +\infty)$, with $\partial_u \Phi_{\mathrm{cvx}}(u, \lambda) = T_{\mathrm{cvx}}(u) + \lambda\kappa_{\mathrm{cvx}}(u) N_{\mathrm{cvx}}(u)$ and $\partial_\lambda \Phi_{\mathrm{cvx}}(u, \lambda) = T_{\mathrm{cvx}}(u)$, so
   $$
   \det D\Phi_{\mathrm{cvx}}(u, \lambda) = \lambda\kappa_{\mathrm{cvx}}(u)\det\big[N_{\mathrm{cvx}}(u), T_{\mathrm{cvx}}(u)\big] = +\lambda\kappa_{\mathrm{cvx}}(u) > 0 \qquad \forall\, (u, \lambda) \in (0, s^*) \times (0, +\infty).
   $$
2. **Global injectivity and horizontal slices**: Fix $(x, y) \in \mathbb{R} \times [0, +\infty)$ and solve $\Phi_{\mathrm{cvx}}(u, \lambda) = (x, y)$ with $(u, \lambda) \in [0, s^*] \times [0, +\infty)$.
   - *Case $y = 0$*: Since $\bar{y}_{\mathrm{cvx}}(u) > 0$ and $\cos\alpha(u) > 0$ for $u \in (0, s^*]$, $\Phi_{\mathrm{cvx}, 2}(u, \lambda) = 0$ forces $u = 0$ and $\lambda\cos\alpha_L = 0$. When $L < 1/\tilde{q}$, $\cos\alpha_L > 0 \implies \lambda = 0$ and $(x, y) = (0, 0)$; when $L = 1/\tilde{q}$, $\Phi_{\mathrm{cvx}}(0, \lambda) = (-\lambda, 0)$, uniquely determining $\lambda = -x \ge 0$.
   - *Case $y > 0$*: Set $u_{\max}(y) := \bar{y}_{\mathrm{cvx}}^{-1}(y)$ if $y \le \bar{y}_{\mathrm{cvx}}(s^*)$ and $u_{\max}(y) := s^*$ if $y > \bar{y}_{\mathrm{cvx}}(s^*)$. Any $u \in (u_{\max}(y), s^*]$ gives $\Phi_{\mathrm{cvx}, 2}(u, \lambda) \ge \bar{y}_{\mathrm{cvx}}(u) > y$; when $L = 1/\tilde{q}$, $\Phi_{\mathrm{cvx}, 2}(0, \lambda) = 0 \neq y$, so $u > 0$. For each $u \in (0, u_{\max}(y)]$ (and $u = 0$ when $L < 1/\tilde{q}$), $\Phi_{\mathrm{cvx}, 2}(u, \lambda) = y$ uniquely yields $\lambda(u; y) = \frac{y - \bar{y}_{\mathrm{cvx}}(u)}{\cos\alpha(u)} \ge 0$, with
     $$
     x(u; y) := \Phi_{\mathrm{cvx}, 1}\big(u, \lambda(u; y)\big) = \bar{x}_{\mathrm{cvx}}(u) - \big(y - \bar{y}_{\mathrm{cvx}}(u)\big)\tan\alpha(u).
     $$
     Differentiating on $(0, u_{\max}(y))$ using $\bar{x}_{\mathrm{cvx}}' = -\sin\alpha$, $\bar{y}_{\mathrm{cvx}}' = \cos\alpha$, and $\alpha' = -\kappa_{\mathrm{cvx}}$ gives
     $$
     \frac{\partial x(u; y)}{\partial u} = -\sin\alpha(u) + \cos\alpha(u)\tan\alpha(u) + \big(y - \bar{y}_{\mathrm{cvx}}(u)\big)\frac{\kappa_{\mathrm{cvx}}(u)}{\cos^2\alpha(u)} = \big(y - \bar{y}_{\mathrm{cvx}}(u)\big)\frac{\kappa_{\mathrm{cvx}}(u)}{\cos^2\alpha(u)} > 0.
     $$
     Thus $u \mapsto x(u; y)$ is strictly increasing on $(0, u_{\max}(y)]$ with $x(u_{\max}(y); y) = X_\Gamma^{\mathrm{cvx}}(y)$ and $\lim_{u \to 0^+} x(u; y) = -y\tan\alpha_L = y\cot\theta_0$ when $L < 1/\tilde{q}$ (resp. $-\infty$ when $L = 1/\tilde{q}$, since $y - \bar{y}_{\mathrm{cvx}}(u) \to y > 0$ and $\tan\alpha(u) \to +\infty$).

   Consequently $\Phi_{\mathrm{cvx}}$ is globally injective on $[0, s^*] \times [0, +\infty)$, proper (since $\|\Phi_{\mathrm{cvx}}(u, \lambda)\|_2 \ge \lambda - \|\bar{z}_{\mathrm{cvx}}(u)\|_2 \ge \lambda - s^*$), so $\Omega_{II}^{\mathrm{cvx}}$ is closed, $\Phi_{\mathrm{cvx}}^{-1} : \Omega_{II}^{\mathrm{cvx}} \to [0, s^*] \times [0, +\infty)$ is continuous, $\operatorname{int}(\Omega_{II}^{\mathrm{cvx}}) = \Phi_{\mathrm{cvx}}((0, s^*) \times (0, +\infty))$ is $C^\infty$-diffeomorphic to $(0, s^*) \times (0, +\infty)$, $\Omega_I^{\mathrm{cvx}} \cap \Omega_{II}^{\mathrm{cvx}} = \{\lambda T_{\mathrm{cvx}}(0) : \lambda \ge 0\}$, and
   $$
   \Omega^{\mathrm{cvx}} = \big\{(x, y) \in \mathbb{R} \times [0, +\infty) : x \le X_\Gamma^{\mathrm{cvx}}(y)\big\}.
   $$

3. **Immediate containment $w(t) \in \Omega^{\mathrm{cvx}}$ for all $t \in [0, s^*]$**: Fix any $t \in [0, s^*]$. By (2.2), $0 \le w_2(t) \le \bar{y}_{\mathrm{cvx}}(t) \le \bar{y}_{\mathrm{cvx}}(s^*)$. Since $\bar{y}_{\mathrm{cvx}}$ is strictly increasing on $[0, s^*]$ with $\bar{y}_{\mathrm{cvx}}(0) = 0$, there is a unique $u \in [0, t]$ with $\bar{y}_{\mathrm{cvx}}(u) = w_2(t)$, so $X_\Gamma^{\mathrm{cvx}}(w_2(t)) = \bar{x}_{\mathrm{cvx}}(u)$. Because $\bar{x}_{\mathrm{cvx}}' = -\sin\alpha < 0$ on $[0, s^*]$, $\bar{x}_{\mathrm{cvx}}$ is strictly decreasing on $[0, s^*]$, and $u \le t$ combined with (2.1) yields
   $$
   w_1(t) \le \bar{x}_{\mathrm{cvx}}(t) \le \bar{x}_{\mathrm{cvx}}(u) = X_\Gamma^{\mathrm{cvx}}\big(w_2(t)\big).
   $$
   Thus $w(t) \in \Omega^{\mathrm{cvx}}$ for every $t \in [0, s^*]$.

### Step 2.3: Eikonal Arrival-Time Bound via Leftward $\varepsilon$-Shift

Define $T_{\mathrm{arr}}^{\mathrm{cvx}} : \Omega^{\mathrm{cvx}} \to [0, +\infty)$ by $T_{\mathrm{arr}}^{\mathrm{cvx}}(p) := \|p\|_2$ on $\Omega_I^{\mathrm{cvx}}$ and $T_{\mathrm{arr}}^{\mathrm{cvx}}(\Phi_{\mathrm{cvx}}(u, \lambda)) := u + \lambda$ on $\Omega_{II}^{\mathrm{cvx}}$. Both closed pieces agree on their overlap $\Omega_I^{\mathrm{cvx}} \cap \Omega_{II}^{\mathrm{cvx}} = \{\lambda T_{\mathrm{cvx}}(0) : \lambda \ge 0\}$ with value $\lambda$, so $T_{\mathrm{arr}}^{\mathrm{cvx}}$ is continuous on $\Omega^{\mathrm{cvx}}$. On $\operatorname{int}(\Omega_{II}^{\mathrm{cvx}})$, differentiating $T_{\mathrm{arr}}^{\mathrm{cvx}}(\Phi_{\mathrm{cvx}}(u, \lambda)) = u + \lambda$ with respect to $\lambda$ and $u$ gives $\langle \nabla T_{\mathrm{arr}}^{\mathrm{cvx}}, T_{\mathrm{cvx}}(u) \rangle = 1$ and $\langle \nabla T_{\mathrm{arr}}^{\mathrm{cvx}}, T_{\mathrm{cvx}}(u) + \lambda\kappa_{\mathrm{cvx}}(u) N_{\mathrm{cvx}}(u) \rangle = 1$, hence $\nabla T_{\mathrm{arr}}^{\mathrm{cvx}}(\Phi_{\mathrm{cvx}}(u, \lambda)) = T_{\mathrm{cvx}}(u)$; on $\operatorname{int}(\Omega_I^{\mathrm{cvx}})$ (when $L < 1/\tilde{q}$), $\nabla T_{\mathrm{arr}}^{\mathrm{cvx}}(p) = p / \|p\|_2$.

To cover trajectories touching the negative $x$-axis (including $d = 1$ and $w_\varepsilon(0) = (-\varepsilon, 0)$) and the exact endpoint $L = 1/\tilde{q}$, pass to the even reflection across $\{y = 0\}$:
$$
\widetilde{\Omega}^{\mathrm{cvx},\circ} := \big\{(x, y) \in \mathbb{R}^2 : x < X_\Gamma^{\mathrm{cvx}}(|y|)\big\}, \qquad \widetilde{T}_{\mathrm{arr}}^{\mathrm{cvx}}(x, y) := T_{\mathrm{arr}}^{\mathrm{cvx}}(x, |y|).
$$
Then $\widetilde{\Omega}^{\mathrm{cvx},\circ}$ is open in $\mathbb{R}^2$, contains $\operatorname{int}(\Omega^{\mathrm{cvx}}) \cup ((-\infty, 0) \times \{0\})$, and excludes $(0, 0)$. Define $G_{\mathrm{cvx}} : \widetilde{\Omega}^{\mathrm{cvx},\circ} \to S^1$ by $G_{\mathrm{cvx}}(p) := p/\|p\|_2$ on $\Omega_I^{\mathrm{cvx}} \cap \{y > 0\}$, $G_{\mathrm{cvx}}(\Phi_{\mathrm{cvx}}(u, \lambda)) := T_{\mathrm{cvx}}(u)$ on $\Omega_{II}^{\mathrm{cvx}} \cap \{y > 0\}$, $G_{\mathrm{cvx}}(x, y) := (G_{\mathrm{cvx}, 1}(x, -y), -G_{\mathrm{cvx}, 2}(x, -y))$ for $y < 0$, and $G_{\mathrm{cvx}}(x, 0) := (-1, 0)$ for $x < 0$. By continuity of $\Phi_{\mathrm{cvx}}^{-1}$ and $T_{\mathrm{cvx}}$ (with $T_{\mathrm{cvx}}(u) \to (-1, 0)$ as $u \to 0^+$ when $L = 1/\tilde{q}$, and $(x, y)/\|(x, y)\|_2 \to (-1, 0)$ when $L < 1/\tilde{q}$), $G_{\mathrm{cvx}} \in C(\widetilde{\Omega}^{\mathrm{cvx},\circ}; S^1)$. On $\widetilde{\Omega}^{\mathrm{cvx},\circ} \setminus \Sigma$ (where the seam $\Sigma$ is $\{\lambda(\cos\theta_0, \pm\sin\theta_0) : \lambda > 0\}$ if $L < 1/\tilde{q}$ and $\{(-\lambda, 0) : \lambda > 0\}$ if $L = 1/\tilde{q}$), $\widetilde{T}_{\mathrm{arr}}^{\mathrm{cvx}}$ is $C^\infty$ with $\nabla \widetilde{T}_{\mathrm{arr}}^{\mathrm{cvx}} = G_{\mathrm{cvx}}$, while along each ray $\{\lambda v : \lambda > 0\} \subset \Sigma$ ($v \in S^1$) we have $\widetilde{T}_{\mathrm{arr}}^{\mathrm{cvx}}(\lambda v) = \lambda$ and $G_{\mathrm{cvx}}(\lambda v) = v$. Any small segment $[p_0, p_0 + h] \subset \widetilde{\Omega}^{\mathrm{cvx},\circ}$ either lies inside one ray of $\Sigma$ or intersects $\Sigma$ in at most two points; applying the Fundamental Theorem of Calculus on each open subinterval disjoint from $\Sigma$ and using continuity of $\widetilde{T}_{\mathrm{arr}}^{\mathrm{cvx}}$ and $G_{\mathrm{cvx}}$ yields
$$
\widetilde{T}_{\mathrm{arr}}^{\mathrm{cvx}}(p_0 + h) - \widetilde{T}_{\mathrm{arr}}^{\mathrm{cvx}}(p_0) = \int_0^1 \langle G_{\mathrm{cvx}}(p_0 + t h), h \rangle\,dt = \langle G_{\mathrm{cvx}}(p_0), h \rangle + o(\|h\|_2).
$$
Thus $\widetilde{T}_{\mathrm{arr}}^{\mathrm{cvx}} \in C^1(\widetilde{\Omega}^{\mathrm{cvx},\circ})$ with $\nabla \widetilde{T}_{\mathrm{arr}}^{\mathrm{cvx}} = G_{\mathrm{cvx}}$ and $\|\nabla \widetilde{T}_{\mathrm{arr}}^{\mathrm{cvx}}(p)\|_2 \equiv 1$ identically on $\widetilde{\Omega}^{\mathrm{cvx},\circ}$.

For any $\varepsilon > 0$, define the leftward-shifted $1$-Lipschitz curve $w_\varepsilon(t) := w(t) - \varepsilon e_1$ on $[0, s^*]$. Since $w(t) \in \Omega^{\mathrm{cvx}}$, we have $w_{1, \varepsilon}(t) = w_1(t) - \varepsilon \le X_\Gamma^{\mathrm{cvx}}(w_2(t)) - \varepsilon < X_\Gamma^{\mathrm{cvx}}(|w_2(t)|)$, so $w_\varepsilon([0, s^*])$ is a compact subset of $\widetilde{\Omega}^{\mathrm{cvx},\circ}$. Therefore $t \mapsto T_{\mathrm{arr}}^{\mathrm{cvx}}(w_\varepsilon(t)) = \widetilde{T}_{\mathrm{arr}}^{\mathrm{cvx}}(w_\varepsilon(t))$ is Lipschitz on $[0, s^*]$ with
$$
\frac{d}{dt} T_{\mathrm{arr}}^{\mathrm{cvx}}(w_\varepsilon(t)) = \langle \nabla \widetilde{T}_{\mathrm{arr}}^{\mathrm{cvx}}(w_\varepsilon(t)), w_\varepsilon'(t) \rangle \le \|\nabla \widetilde{T}_{\mathrm{arr}}^{\mathrm{cvx}}(w_\varepsilon(t))\|_2\, \|w_\varepsilon'(t)\|_2 \le 1 \qquad \text{a.e. on } [0, s^*].
$$
Integrating from $0$ to $s^*$ (with $w_\varepsilon(0) = (-\varepsilon, 0) \in \Omega_I^{\mathrm{cvx}}$ and $T_{\mathrm{arr}}^{\mathrm{cvx}}(-\varepsilon, 0) = \varepsilon$) gives $T_{\mathrm{arr}}^{\mathrm{cvx}}(w_\varepsilon(s^*)) \le \varepsilon + s^*$. Letting $\varepsilon \to 0^+$ and using continuity of $T_{\mathrm{arr}}^{\mathrm{cvx}}$ on $\Omega^{\mathrm{cvx}}$ yields $T_{\mathrm{arr}}^{\mathrm{cvx}}(w(s^*)) \le s^*$. Combined with $w(s^*) \in \Omega^{\mathrm{cvx}}$ and $w_1(s^*) \le \bar{x}_{\mathrm{cvx}}(s^*)$, this proves
$$
w(s^*) \in S^{\mathrm{cvx}}(s^*) := \big\{p = (p_1, p_2) \in \Omega^{\mathrm{cvx}} : T_{\mathrm{arr}}^{\mathrm{cvx}}(p) \le s^* \text{ and } p_1 \le \bar{x}_{\mathrm{cvx}}(s^*)\big\}.
$$

### Step 2.4: Four-Arc Boundary Maximization on $S^{\mathrm{cvx}}(s^*)$ and All-$d$ Upper Bound

$S^{\mathrm{cvx}}(s^*)$ is closed, nonempty ($\bar{z}_{\mathrm{cvx}}(s^*) \in S^{\mathrm{cvx}}(s^*)$), and bounded ($\|p\|_2 \le T_{\mathrm{arr}}^{\mathrm{cvx}}(p) \le s^*$), hence compact. Because $Q(p) := \|p - x_1\|_2^2$ is strictly convex on $\mathbb{R}^2$, its maximum over $S^{\mathrm{cvx}}(s^*)$ is attained on $\partial S^{\mathrm{cvx}}(s^*)$. Every $p \in \partial S^{\mathrm{cvx}}(s^*)$ lies in $S^{\mathrm{cvx}}(s^*)$ and violates at least one of the three open conditions $p \in \operatorname{int}(\Omega^{\mathrm{cvx}})$, $T_{\mathrm{arr}}^{\mathrm{cvx}}(p) < s^*$, $p_1 < \bar{x}_{\mathrm{cvx}}(s^*)$:
1. **$\partial\Omega^{\mathrm{cvx}} \cap S^{\mathrm{cvx}}(s^*)$**: Since $\partial\Omega^{\mathrm{cvx}} = ((-\infty, 0] \times \{0\}) \cup \bar{z}_{\mathrm{cvx}}([0, s^*]) \cup \{\bar{z}_{\mathrm{cvx}}(s^*) + \lambda T_{\mathrm{cvx}}(s^*) : \lambda > 0\}$, intersecting with $S^{\mathrm{cvx}}(s^*)$ discards $\bar{z}_{\mathrm{cvx}}([0, s^*))$ (where $\bar{x}_{\mathrm{cvx}}(u) > \bar{x}_{\mathrm{cvx}}(s^*)$) and $\{\lambda > 0\}$ (where $T_{\mathrm{arr}}^{\mathrm{cvx}} = s^* + \lambda > s^*$), leaving $\{\bar{z}_{\mathrm{cvx}}(s^*)\}$ and the nondegenerate $x$-axis segment $\Gamma_{\mathrm{axis}}^{\mathrm{cvx}} := [-s^*, \bar{x}_{\mathrm{cvx}}(s^*)] \times \{0\}$ (nondegenerate since $-1 < \bar{x}_{\mathrm{cvx}}' < 0$ on $(0, s^*]$ gives $-s^* < \bar{x}_{\mathrm{cvx}}(s^*) < 0$).
2. **$\{p \in \Omega^{\mathrm{cvx}} : T_{\mathrm{arr}}^{\mathrm{cvx}}(p) = s^*\} \cap S^{\mathrm{cvx}}(s^*)$**: Splitting by $\Omega^{\mathrm{cvx}} = \Omega_I^{\mathrm{cvx}} \cup \Omega_{II}^{\mathrm{cvx}}$ yields the circular cap and involute front
   $$
   \Gamma_{\mathrm{cap}}^{\mathrm{cvx}} := \big\{s^*(\cos\theta, \sin\theta) : \theta \in [\theta_0, \pi]\big\}, \qquad \Gamma_{\mathrm{inv}}^{\mathrm{cvx}} := \big\{p(u) := \bar{z}_{\mathrm{cvx}}(u) + (s^* - u) T_{\mathrm{cvx}}(u) : u \in [0, s^*]\big\}.
   $$
   Both lie entirely inside $S^{\mathrm{cvx}}(s^*)$: on $\Gamma_{\mathrm{inv}}^{\mathrm{cvx}}$, direct algebraic expansion gives
   $$
   p_1(u) = \left(-\tilde{q} L u + \frac{\tilde{q}}{2} u^2\right) - (s^* - u)\tilde{q}(L - u) = \bar{x}_{\mathrm{cvx}}(s^*) - \frac{\tilde{q}}{2}(s^* - u)^2 \le \bar{x}_{\mathrm{cvx}}(s^*),
   $$
   and on $\Gamma_{\mathrm{cap}}^{\mathrm{cvx}}$, $s^*\cos\theta \le s^*\cos\theta_0 = p_1(0) < \bar{x}_{\mathrm{cvx}}(s^*)$.
3. **$\{p \in \Omega^{\mathrm{cvx}} : p_1 = \bar{x}_{\mathrm{cvx}}(s^*)\} \cap S^{\mathrm{cvx}}(s^*)$**: For $p = (\bar{x}_{\mathrm{cvx}}(s^*), y) \in \Omega^{\mathrm{cvx}}$, strict monotonicity of $X_\Gamma^{\mathrm{cvx}}$ with $X_\Gamma^{\mathrm{cvx}}(\bar{y}_{\mathrm{cvx}}(s^*)) = \bar{x}_{\mathrm{cvx}}(s^*)$ forces $y \in [0, \bar{y}_{\mathrm{cvx}}(s^*)]$; conversely, for each $y \in [0, \bar{y}_{\mathrm{cvx}}(s^*)]$, setting $c := y / \bar{y}_{\mathrm{cvx}}(s^*) \in [0, 1]$, the $1$-Lipschitz curve $w_c(t) := (\bar{x}_{\mathrm{cvx}}(t), c\,\bar{y}_{\mathrm{cvx}}(t))$ satisfies $w_c(0) = (0, 0)$ and (2.1), so Step 2.3 gives $w_c(s^*) = (\bar{x}_{\mathrm{cvx}}(s^*), y) \in S^{\mathrm{cvx}}(s^*)$. Hence this boundary component is exactly the vertical segment $\Gamma_{\mathrm{vert}}^{\mathrm{cvx}} := \{\bar{x}_{\mathrm{cvx}}(s^*)\} \times [0, \bar{y}_{\mathrm{cvx}}(s^*)]$.

None of these four arcs enters $\operatorname{int}(S^{\mathrm{cvx}}(s^*))$ (moving downward leaves $\Omega^{\mathrm{cvx}}$ along $\Gamma_{\mathrm{axis}}^{\mathrm{cvx}}$, moving rightward violates $p_1 \le \bar{x}_{\mathrm{cvx}}(s^*)$ along $\Gamma_{\mathrm{vert}}^{\mathrm{cvx}}$, and moving along $+\nabla \widetilde{T}_{\mathrm{arr}}^{\mathrm{cvx}}$ increases $T_{\mathrm{arr}}^{\mathrm{cvx}}$ strictly above $s^*$ at any interior point of $\Omega^{\mathrm{cvx}}$ on $\Gamma_{\mathrm{cap}}^{\mathrm{cvx}} \cup \Gamma_{\mathrm{inv}}^{\mathrm{cvx}}$), so $\partial S^{\mathrm{cvx}}(s^*) = \Gamma_{\mathrm{vert}}^{\mathrm{cvx}} \cup \Gamma_{\mathrm{axis}}^{\mathrm{cvx}} \cup \Gamma_{\mathrm{cap}}^{\mathrm{cvx}} \cup \Gamma_{\mathrm{inv}}^{\mathrm{cvx}}$.

Now maximize $Q(p) = \|p - x_1\|_2^2$ on the four boundary arcs (recalling $x_1 = (1 - \gamma, 0)$ with $\gamma - 1 > 0$):
- On $\Gamma_{\mathrm{vert}}^{\mathrm{cvx}}$: $y \mapsto (\bar{x}_{\mathrm{cvx}}(s^*) + \gamma - 1)^2 + y^2$ is strictly increasing on $[0, \bar{y}_{\mathrm{cvx}}(s^*)]$, uniquely maximized at $\bar{z}_{\mathrm{cvx}}(s^*) = p(s^*) \in \Gamma_{\mathrm{inv}}^{\mathrm{cvx}}$.
- On $\Gamma_{\mathrm{axis}}^{\mathrm{cvx}}$: $x \mapsto (x + \gamma - 1)^2$ is strictly convex on $[-s^*, \bar{x}_{\mathrm{cvx}}(s^*)]$, maximized at $(\bar{x}_{\mathrm{cvx}}(s^*), 0) \in \Gamma_{\mathrm{vert}}^{\mathrm{cvx}}$ or $(-s^*, 0) \in \Gamma_{\mathrm{cap}}^{\mathrm{cvx}}$.
- On $\Gamma_{\mathrm{cap}}^{\mathrm{cvx}}$: $\|s^*(\cos\theta, \sin\theta) - x_1\|_2^2 = (s^*)^2 + (\gamma - 1)^2 + 2 s^*(\gamma - 1)\cos\theta$ is strictly decreasing on $[\theta_0, \pi] \subset (\pi/2, \pi]$ (degenerate to the singleton $\{(-s^*, 0)\}$ at $L = 1/\tilde{q}$), uniquely maximized at $s^* T_{\mathrm{cvx}}(0) = p(0) \in \Gamma_{\mathrm{inv}}^{\mathrm{cvx}}$.
- On $\Gamma_{\mathrm{inv}}^{\mathrm{cvx}}$: Set $g(u) := \|p(u) - x_1\|_2^2$, which belongs to $C^0([0, s^*]) \cap C^\infty((0, s^*])$. Since $p'(u) = (s^* - u)\kappa_{\mathrm{cvx}}(u) N_{\mathrm{cvx}}(u)$ and $T_{\mathrm{cvx}}(u) \perp N_{\mathrm{cvx}}(u)$, we obtain for all $u \in (0, s^*]$:
  $$
  g'(u) = 2\langle \bar{z}_{\mathrm{cvx}}(u) + (s^* - u) T_{\mathrm{cvx}}(u) - x_1,\; (s^* - u)\kappa_{\mathrm{cvx}}(u) N_{\mathrm{cvx}}(u) \rangle = 2(s^* - u)\kappa_{\mathrm{cvx}}(u)\chi_{\mathrm{cvx}}(u).
  $$
  By (1.4), $(s^* - u)\kappa_{\mathrm{cvx}}(u) > 0$ on $(0, s^*)$, while $\chi_{\mathrm{cvx}}(u) > 0$ on $(0, u_0)$ and $\chi_{\mathrm{cvx}}(u) < 0$ on $(u_0, s^*)$ (empty in Branch A). By continuity of $g$ and the Mean Value Theorem, $g$ is strictly increasing on $[0, u_0]$ and strictly decreasing on $[u_0, s^*]$, hence **uniquely maximized on $[0, s^*]$ at $u = u_0$**.

Therefore, for every $p \in S^{\mathrm{cvx}}(s^*)$—and in particular for $p = w(s^*)$—we have $\|w(s^*) - x_1\|_2^2 \le \|p(u_0) - x_1\|_2^2$, so by (1.5):
$$
\frac{\tilde{q}}{2}(L - s^*)^2 + \frac{1}{2}\|w(s^*) - x_1\|_2^2 \le \frac{\tilde{q}}{2}(L - s^*)^2 + \frac{1}{2}\big\|\bar{z}_{\mathrm{cvx}}(u_0) + (s^* - u_0) T_{\mathrm{cvx}}(u_0) - x_1\big\|_2^2 = E_{\mathrm{exact}}^{\mathrm{cvx}}(\gamma, q, L). \tag{2.3}
$$

**Conclusion for all $d \ge 1$**: Let $d \ge 1$, $f \in \mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R}^d)$, and $x_0 \in \mathbb{R}^d$ with $f(x_0) > 0$. By **Lemma L1(2)**, after translation, orthogonal rotation, and quadratic dilation (which preserve $\mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R}^d)$ and the ratio $f(x_0 - \gamma\nabla f(x_0))/f(x_0)$), we have $f(x_0) = \frac{1}{2} + \frac{\tilde{q}}{2}L^2$ for a unique $L \in [0, 1/\tilde{q}]$.
- If $L = 0$, Lemma L1(2) immediately gives $f(x_1)/f(x_0) \le (\gamma - 1)^2 =: R^{\mathrm{CVX}}(\gamma, q, 0)$.
- If $L \in (0, 1/\tilde{q}]$, Lemma L1(2) yields a $1$-Lipschitz planar curve $w : [0, L] \to \mathbb{R} \times [0, +\infty)$ with $w(0) = (0, 0)$ satisfying (2.1) and $f(x_1) \le \inf_{s \in [0, L]}\{\frac{\tilde{q}}{2}(L - s)^2 + \frac{1}{2}\|w(s) - x_1\|_2^2\}$. Evaluating at $s = s^*$ and applying (2.3) gives $f(x_1) \le E_{\mathrm{exact}}^{\mathrm{cvx}}(\gamma, q, L)$, whence
  $$
  \frac{f(x_0 - \gamma\nabla f(x_0))}{f(x_0)} \le \frac{E_{\mathrm{exact}}^{\mathrm{cvx}}(\gamma, q, L)}{\frac{1}{2} + \frac{\tilde{q}}{2}L^2} =: R^{\mathrm{CVX}}(\gamma, q, L) \le \sup_{L' \in [0, 1/\tilde{q}]} R^{\mathrm{CVX}}(\gamma, q, L').
  $$
Once Part (3) below proves continuity of $L \mapsto R^{\mathrm{CVX}}(\gamma, q, L)$ on $[0, 1/\tilde{q}]$ (without using Part (2)), this supremum is a maximum $\Phi^{\mathrm{CVX}}(\gamma, q) := \max_{L \in [0, 1/\tilde{q}]} R^{\mathrm{CVX}}(\gamma, q, L)$, proving Part (2).

---

## Proof of Part (3): Unified Explicit $d = 2$ Convex Extremizer Family and Maximum Attainment

Fix $(q, \gamma) \in (0, 1) \times (1, 2 - q)$ and $L \in (0, 1/\tilde{q}]$, with $0 < u_0 \le s^* < L$ from Part (1). Set $\alpha_0 := \alpha(u_0) \in (0, \pi/2)$, $z_0 := \bar{z}_{\mathrm{cvx}}(u_0)$, $T_0 := T_{\mathrm{cvx}}(u_0) = (-\sin\alpha_0, \cos\alpha_0)$, $N_0 := N_{\mathrm{cvx}}(u_0) = (\cos\alpha_0, \sin\alpha_0)$, and $p_{\mathrm{end}} := z_0 + (L - u_0) T_0$. Define
$$
K_{u_0}^{\mathrm{cvx}} := \operatorname{conv}\!\Big(\bar{z}_{\mathrm{cvx}}([0, u_0]) \cup [z_0, p_{\mathrm{end}}]\Big), \qquad t_+(v) := \langle v - z_0, T_0 \rangle_+,
$$
$$
\psi_{q, L, u_0}^{\mathrm{cvx}}(v) := \frac{\tilde{q}}{2}L^2 + v_1 + \frac{\tilde{q}}{2}\big(t_+(v)\big)^2 + \iota_{K_{u_0}^{\mathrm{cvx}}}(v), \qquad f_{q, L, u_0}^{\mathrm{cvx}}(x) := \inf_{v \in \mathbb{R}^2}\left\{\psi_{q, L, u_0}^{\mathrm{cvx}}(v) + \frac{1}{2}\|x - v\|_2^2\right\}.
$$

### 3.1. Exact Convex Representation and Six-Stratum Normal Cones of $K_{u_0}^{\mathrm{cvx}}$

Since $0 < u_0 < L$, on $(0, u_0]$ we have $T_{\mathrm{cvx}, 1} < 0$ and $T_{\mathrm{cvx}, 2} > 0$, hence $z_{0, 1} < 0$, $z_{0, 2} > 0$, $p_{\mathrm{end}, 1} = z_{0, 1} - (L - u_0)\sin\alpha_0 < 0$, and $p_{\mathrm{end}, 2} = z_{0, 2} + (L - u_0)\cos\alpha_0 > 0$. Therefore $\bar{z}_{\mathrm{cvx}}([0, u_0]) \cup [z_0, p_{\mathrm{end}}]$ is compact and contained in $\{v \in \mathbb{R}^2 : v_1 \le 0,\, v_2 \ge 0\}$, so its convex hull $K_{u_0}^{\mathrm{cvx}}$ is nonempty, compact (by Carathéodory's theorem), convex, and satisfies
$$
K_{u_0}^{\mathrm{cvx}} \subset \{v \in \mathbb{R}^2 : v_1 \le 0,\, v_2 \ge 0\}. \tag{3.1}
$$

Define the $C^1$ unit-speed boundary curve $\gamma_{\mathrm{bdy}}^{\mathrm{cvx}} : [0, L] \to \mathbb{R}^2$ by $\gamma_{\mathrm{bdy}}^{\mathrm{cvx}}(s) := \bar{z}_{\mathrm{cvx}}(s)$ on $[0, u_0]$ and $\gamma_{\mathrm{bdy}}^{\mathrm{cvx}}(s) := z_0 + (s - u_0) T_0$ on $[u_0, L]$, with nonincreasing angle $\alpha_{\mathrm{bdy}}(s) := \alpha(\min(s, u_0)) \in [\alpha_0, \alpha_L]$, tangent $T_{\mathrm{bdy}}(s) := (-\sin\alpha_{\mathrm{bdy}}(s), \cos\alpha_{\mathrm{bdy}}(s))$, and inward normal $N_{\mathrm{bdy}}(s) := (\cos\alpha_{\mathrm{bdy}}(s), \sin\alpha_{\mathrm{bdy}}(s))$. For every $r, s \in [0, L]$, since $\langle T_{\mathrm{bdy}}(\tau), N_{\mathrm{bdy}}(s) \rangle = \sin(\alpha_{\mathrm{bdy}}(s) - \alpha_{\mathrm{bdy}}(\tau))$ and $0 \le \alpha_L - \alpha_0 < \pi/2$ (note $\alpha_0 > 0$ even when $\alpha_L = \pi/2$):
$$
\langle \gamma_{\mathrm{bdy}}^{\mathrm{cvx}}(r) - \gamma_{\mathrm{bdy}}^{\mathrm{cvx}}(s),\, N_{\mathrm{bdy}}(s) \rangle = \int_s^r \sin\big(\alpha_{\mathrm{bdy}}(s) - \alpha_{\mathrm{bdy}}(\tau)\big)\,d\tau \ge 0, \tag{3.2}
$$
with strict inequality whenever $r > s$ and $s < u_0$, or whenever $r < \min(s, u_0)$. Taking $(r, s) = (L, 0)$ and $(r, s) = (0, u_0)$ yields
$$
\langle p_{\mathrm{end}}, N_{\mathrm{cvx}}(0) \rangle > 0, \qquad \sigma(0) := \langle 0 - z_0, N_0 \rangle = -\langle z_0, N_0 \rangle = -\langle p_{\mathrm{end}}, N_0 \rangle > 0, \tag{3.3}
$$
where $\sigma(v) := \langle v - z_0, N_0 \rangle$. Since $\sigma \ge 0$ on $\bar{z}_{\mathrm{cvx}}([0, u_0])$ by (3.2) and $\sigma \equiv 0$ on $[z_0, p_{\mathrm{end}}]$, affinity of $\sigma$ gives
$$
\sigma(v) = \langle v - z_0, N_0 \rangle \ge 0 \qquad \forall\, v \in K_{u_0}^{\mathrm{cvx}}. \tag{3.4}
$$
Similarly, setting $t(v) := \langle v - z_0, T_0 \rangle$, for every $u \in [0, u_0]$ we have $\alpha(\tau) - \alpha_0 \in [0, \pi/2)$ on $(0, u_0]$, so $\cos(\alpha(\tau) - \alpha_0) > 0$ on $(0, u_0]$ and
$$
t\big(\bar{z}_{\mathrm{cvx}}(u)\big) = -\int_u^{u_0} \cos\big(\alpha(\tau) - \alpha_0\big)\,d\tau \le 0, \tag{3.5}
$$
with strict inequality for $u \in [0, u_0)$. In particular, $\langle z_0, T_0 \rangle = -t(0) > 0$, so $t_+(\bar{z}_{\mathrm{cvx}}(u)) = 0$ for all $u \in [0, u_0]$.

Set $\ell_c := \|p_{\mathrm{end}}\|_2 > 0$ and define the orthonormal chord basis
$$
e_c := \frac{p_{\mathrm{end}}}{\ell_c} = (-\sin\alpha_c, \cos\alpha_c), \qquad n_c := \frac{(p_{\mathrm{end}, 2}, -p_{\mathrm{end}, 1})}{\ell_c} = (\cos\alpha_c, \sin\alpha_c),
$$
where $\alpha_c \in (0, \pi/2)$ because $p_{\mathrm{end}, 1} < 0$ and $p_{\mathrm{end}, 2} > 0$. By (3.3),
$$
\langle p_{\mathrm{end}}, N_{\mathrm{cvx}}(0) \rangle = \ell_c \sin(\alpha_L - \alpha_c) > 0, \qquad \sigma(0) = -\langle p_{\mathrm{end}}, N_0 \rangle = \ell_c \sin(\alpha_c - \alpha_0) > 0.
$$
Because $\alpha_0, \alpha_c \in (0, \pi/2)$ and $\alpha_L \in (0, \pi/2]$, this forces the strict angle ordering
$$
0 < \alpha_0 < \alpha_c < \alpha_L \le \frac{\pi}{2}. \tag{3.6}
$$
In particular, $|\alpha_{\mathrm{bdy}}(s) - \alpha_c| < \pi/2$ uniformly on $[0, L]$ (even at $L = 1/\tilde{q}$, where $\alpha_L = \pi/2$ and $\alpha_c > 0$), and
$$
\langle T_0, n_c \rangle = \sin(\alpha_c - \alpha_0) = \frac{\sigma(0)}{\ell_c} > 0, \qquad \langle N_0, n_c \rangle = \cos(\alpha_c - \alpha_0) = \frac{\langle z_0, T_0 \rangle + (L - u_0)}{\ell_c} > 0, \qquad n_{c, 1} = \cos\alpha_c > 0. \tag{3.7}
$$
In the orthonormal chord coordinates $(x_c, y_c) := (\langle v, e_c \rangle, \langle v, n_c \rangle)$, along $\gamma_{\mathrm{bdy}}^{\mathrm{cvx}}(s)$ we have $x_c'(s) = \cos(\alpha_{\mathrm{bdy}}(s) - \alpha_c) > 0$ and $y_c'(s) = \sin(\alpha_c - \alpha_{\mathrm{bdy}}(s))$, so $s \mapsto x_c(s)$ is a $C^1$ diffeomorphism from $[0, L]$ onto $[0, \ell_c]$, and $\gamma_{\mathrm{bdy}}^{\mathrm{cvx}}([0, L])$ is the graph $y_c = \zeta(x_c)$ of a $C^1$ function $\zeta : [0, \ell_c] \to \mathbb{R}$ with $\zeta(0) = \zeta(\ell_c) = 0$ and derivative $\zeta'(x_c(s)) = \tan(\alpha_c - \alpha_{\mathrm{bdy}}(s))$. Since $\alpha_c - \alpha_{\mathrm{bdy}}(s)$ is continuous, strictly increasing on $[0, u_0]$, and constant on $[u_0, L]$, with $\zeta'(0) = \tan(\alpha_c - \alpha_L) < 0$ and $\zeta'(\ell_c) = \tan(\alpha_c - \alpha_0) > 0$, $\zeta$ is $C^1$ and convex on $[0, \ell_c]$ with $\zeta(x_c) < 0$ on $(0, \ell_c)$. Extend $\zeta$ to a finite $C^1$ convex function $\tilde{\zeta} : \mathbb{R} \to \mathbb{R}$ by affine tangent rays $\tilde{\zeta}(x_c) := \zeta'(0) x_c > 0$ for $x_c < 0$ and $\tilde{\zeta}(x_c) := \zeta'(\ell_c)(x_c - \ell_c) > 0$ for $x_c > \ell_c$, and set $g_1(v) := \tilde{\zeta}(\langle v, e_c \rangle) - \langle v, n_c \rangle$ and $g_2(v) := \langle v, n_c \rangle$. Every $v$ with $g_1(v) \le 0$ and $g_2(v) \le 0$ satisfies $\tilde{\zeta}(x_c) \le y_c \le 0$, forcing $x_c \in [0, \ell_c]$ and expressing $v$ as a convex combination of $x_c e_c + \zeta(x_c) n_c \in \gamma_{\mathrm{bdy}}^{\mathrm{cvx}}([0, L])$ and $x_c e_c \in [0, p_{\mathrm{end}}] \subseteq K_{u_0}^{\mathrm{cvx}}$; conversely both $g_1 \le 0$ and $g_2 \le 0$ hold on $\gamma_{\mathrm{bdy}}^{\mathrm{cvx}}([0, L])$, so
$$
K_{u_0}^{\mathrm{cvx}} = \{v \in \mathbb{R}^2 : g_1(v) \le 0 \text{ and } g_2(v) \le 0\}.
$$
Slater's condition holds strictly at $v_{\mathrm{int}} := \frac{\ell_c}{2} e_c + \frac{1}{2}\zeta(\ell_c/2) n_c$ (where $g_1(v_{\mathrm{int}}) = g_2(v_{\mathrm{int}}) = \frac{1}{2}\zeta(\ell_c/2) < 0$). Moreover, $\nabla g_2(v) = n_c$, and along $\gamma_{\mathrm{bdy}}^{\mathrm{cvx}}(s)$:
$$
\nabla g_1\big(\gamma_{\mathrm{bdy}}^{\mathrm{cvx}}(s)\big) = \tan\big(\alpha_c - \alpha_{\mathrm{bdy}}(s)\big)\, e_c - n_c = \frac{\sin(\alpha_c - \alpha_{\mathrm{bdy}}(s)) e_c - \cos(\alpha_c - \alpha_{\mathrm{bdy}}(s)) n_c}{\cos(\alpha_c - \alpha_{\mathrm{bdy}}(s))} = \frac{-N_{\mathrm{bdy}}(s)}{\cos(\alpha_c - \alpha_{\mathrm{bdy}}(s))} \in \mathbb{R}_{>0}\big(-N_{\mathrm{bdy}}(s)\big)
$$
(verified componentwise via $-\sin(\alpha_c - a)\sin\alpha_c - \cos(\alpha_c - a)\cos\alpha_c = -\cos a$ and $\sin(\alpha_c - a)\cos\alpha_c - \cos(\alpha_c - a)\sin\alpha_c = -\sin a$). By the smooth convex sublevel and intersection normal-cone rules (Rockafellar, *Convex Analysis*, Thm. 23.8, Cor. 23.7.1, Cor. 23.8.1), $N_{K_{u_0}^{\mathrm{cvx}}}(v) = \operatorname{cone}\{\nabla g_i(v) : i \in \{1, 2\},\, g_i(v) = 0\}$, partitioning $K_{u_0}^{\mathrm{cvx}}$ into six disjoint strata:
1. $\operatorname{int}(K_{u_0}^{\mathrm{cvx}})$: $N_{K_{u_0}^{\mathrm{cvx}}}(v) = \{0\}$;
2. Open curved arc $\bar{z}_{\mathrm{cvx}}((0, u_0))$: $N_{K_{u_0}^{\mathrm{cvx}}}(\bar{z}_{\mathrm{cvx}}(u)) = \{-a N_{\mathrm{cvx}}(u) : a \ge 0\}$;
3. Join point and half-open tangent segment $[z_0, p_{\mathrm{end}})$: $N_{K_{u_0}^{\mathrm{cvx}}}(v) = \{-a N_0 : a \ge 0\}$;
4. Open closing chord $(0, p_{\mathrm{end}})$: $N_{K_{u_0}^{\mathrm{cvx}}}(v) = \{b n_c : b \ge 0\}$;
5. Corner $v = 0$: $N_{K_{u_0}^{\mathrm{cvx}}}(0) = \{-a N_{\mathrm{cvx}}(0) + b n_c : a, b \ge 0\}$;
6. Corner $v = p_{\mathrm{end}}$: $N_{K_{u_0}^{\mathrm{cvx}}}(p_{\mathrm{end}}) = \{-a N_0 + b n_c : a, b \ge 0\}$.

Write $\psi_{q, L, u_0}^{\mathrm{cvx}}(v) = \phi_{\mathrm{cvx}}(v) + \iota_{K_{u_0}^{\mathrm{cvx}}}(v)$, where $\phi_{\mathrm{cvx}}(v) := \frac{\tilde{q}}{2}L^2 + v_1 + \frac{\tilde{q}}{2}(t_+(v))^2$ is finite, convex, and $C^1$ on $\mathbb{R}^2$ with gradient $g_0(v) := \nabla \phi_{\mathrm{cvx}}(v) = e_1 + \tilde{q}\, t_+(v) T_0$. Since $K_{u_0}^{\mathrm{cvx}}$ is nonempty, compact, and convex, $\psi_{q, L, u_0}^{\mathrm{cvx}}$ is **closed proper convex** with $\operatorname{dom}(\psi_{q, L, u_0}^{\mathrm{cvx}}) = \operatorname{dom}(\partial \psi_{q, L, u_0}^{\mathrm{cvx}}) = K_{u_0}^{\mathrm{cvx}}$ and (by Rockafellar Thm. 23.8)
$$
\partial \psi_{q, L, u_0}^{\mathrm{cvx}}(v) = g_0(v) + N_{K_{u_0}^{\mathrm{cvx}}}(v), \qquad g_0(v) = e_1 + \tilde{q}\, t_+(v) T_0 \qquad \forall\, v \in K_{u_0}^{\mathrm{cvx}}. \tag{3.8}
$$

### 3.2. Nonnegativity and Zero Infimum $\inf \psi_{q, L, u_0}^{\mathrm{cvx}} = 0$

Write any $v \in K_{u_0}^{\mathrm{cvx}}$ in the orthonormal frame $\{T_0, N_0\}$ centered at $z_0$: $v = z_0 + t T_0 + \sigma N_0$, where $t = t(v)$ and $\sigma = \sigma(v) \ge 0$ (by (3.4)). Using $z_{0, 1} = -\frac{\tilde{q}}{2}L^2 + \frac{\tilde{q}}{2}(L - u_0)^2$, $T_{0, 1} = -\sin\alpha_0 = -\tilde{q}(L - u_0)$, and $N_{0, 1} = \cos\alpha_0 > 0$:
$$
\frac{\tilde{q}}{2}L^2 + v_1 = \frac{\tilde{q}}{2}(L - u_0)^2 - \tilde{q}(L - u_0) t + \sigma\cos\alpha_0.
$$
- **If $t \ge 0$**: $t_+(v) = t$, so completing the square gives the exact identity
  $$
  \psi_{q, L, u_0}^{\mathrm{cvx}}(z_0 + t T_0 + \sigma N_0) = \frac{\tilde{q}}{2}(L - u_0 - t)^2 + \sigma\cos\alpha_0 \ge 0, \tag{3.9}
  $$
  with equality if and only if $t = L - u_0$ and $\sigma = 0$, i.e., $v = p_{\mathrm{end}}$.
- **If $t \le 0$**: $t_+(v) = 0$, so $-\tilde{q}(L - u_0) t \ge 0$ and $\sigma\cos\alpha_0 \ge 0$ directly yield
  $$
  \psi_{q, L, u_0}^{\mathrm{cvx}}(v) = \frac{\tilde{q}}{2}(L - u_0)^2 + \tilde{q}(L - u_0)(-t) + \sigma\cos\alpha_0 \ge \frac{\tilde{q}}{2}(L - u_0)^2 > 0.
  $$

Hence $\psi_{q, L, u_0}^{\mathrm{cvx}}(v) \ge 0$ on $K_{u_0}^{\mathrm{cvx}}$ with unique zero $v = p_{\mathrm{end}}$, so $\inf_{\mathbb{R}^2} \psi_{q, L, u_0}^{\mathrm{cvx}} = 0$.

### 3.3. Global $\tilde{q}$-PL Verification Across All Six Strata and Membership $f_{q, L, u_0}^{\mathrm{cvx}} \in \mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R}^2)$

We prove $\|g\|_2^2 \ge 2\tilde{q}\,\psi_{q, L, u_0}^{\mathrm{cvx}}(v)$ for every $v \in K_{u_0}^{\mathrm{cvx}}$ and every $g \in \partial \psi_{q, L, u_0}^{\mathrm{cvx}}(v) = g_0(v) + N_{K_{u_0}^{\mathrm{cvx}}}(v)$. Define the smooth-gradient PL margin $M_{\mathrm{cvx}}(v) := \|g_0(v)\|_2^2 - 2\tilde{q}\,\psi_{q, L, u_0}^{\mathrm{cvx}}(v)$.

- **(a) Points $v \in K_{u_0}^{\mathrm{cvx}}$ with $t_+(v) = 0$ and $g = g_0(v) = e_1$**: By (3.1), $v_1 \le 0$, and $\tilde{q} L \le 1$, so
  $$
  M_{\mathrm{cvx}}(v) = 1 - 2\tilde{q}\!\left(\frac{\tilde{q}}{2}L^2 + v_1\right) = 1 - (\tilde{q} L)^2 - 2\tilde{q} v_1 \ge 1 - (\tilde{q} L)^2 \ge 0. \tag{3.10}
  $$
- **(b) Points $v \in K_{u_0}^{\mathrm{cvx}}$ with $t_+(v) > 0$ and $g = g_0(v)$**: Write $v = z_0 + t T_0 + \sigma N_0$ with $t = t_+(v) > 0$ and $\sigma = \sigma(v) \ge 0$. Decomposing $e_1 = -\tilde{q}(L - u_0) T_0 + \cos\alpha_0\, N_0$ gives $g_0(v) = -\tilde{q}(L - u_0 - t) T_0 + \cos\alpha_0\, N_0$. Squaring and subtracting $2\tilde{q}\,\psi_{q, L, u_0}^{\mathrm{cvx}}(v)$ via (3.9), the $t$-dependent term $\tilde{q}^2(L - u_0 - t)^2$ cancels identically:
  $$
  M_{\mathrm{cvx}}(v) = \cos^2\alpha_0 - 2\tilde{q}\,\sigma\cos\alpha_0 = 1 - \sin^2\alpha_0 - 2\tilde{q}\,\sigma\cos\alpha_0 = M_{\mathrm{cvx}}(v_0), \qquad v_0 := z_0 + \sigma N_0.
  $$
  Set $\lambda_0 := \frac{\langle z_0, T_0 \rangle}{\langle z_0, T_0 \rangle + (L - u_0)} \in (0, 1)$ (well-defined since $\langle z_0, T_0 \rangle > 0$ and $L - u_0 > 0$), and $q_{\mathrm{cut}} := \lambda_0 p_{\mathrm{end}} \in (0, p_{\mathrm{end}}) \subset K_{u_0}^{\mathrm{cvx}}$. Direct check gives $t(q_{\mathrm{cut}}) = 0$ and $\sigma_{\mathrm{cut}} := \sigma(q_{\mathrm{cut}}) = (1 - \lambda_0)\sigma(0) > 0$, so $q_{\mathrm{cut}} = z_0 + \sigma_{\mathrm{cut}} N_0$. Since $v \in K_{u_0}^{\mathrm{cvx}}$ satisfies $\langle v, n_c \rangle \le 0 = \langle q_{\mathrm{cut}}, n_c \rangle$, expanding $v - q_{\mathrm{cut}} = t T_0 + (\sigma - \sigma_{\mathrm{cut}}) N_0$ and using (3.7) yields
  $$
  0 \ge \langle v - q_{\mathrm{cut}}, n_c \rangle = t\underbrace{\langle T_0, n_c \rangle}_{> 0} + (\sigma - \sigma_{\mathrm{cut}})\underbrace{\langle N_0, n_c \rangle}_{> 0} \implies 0 \le \sigma < \sigma_{\mathrm{cut}}.
  $$
  By convexity of $K_{u_0}^{\mathrm{cvx}}$, $v_0 = z_0 + \sigma N_0 \in [z_0, q_{\mathrm{cut}}) \subset K_{u_0}^{\mathrm{cvx}} \cap \{t_+ = 0\}$. Applying (3.10) at $v_0$ yields
  $$
  M_{\mathrm{cvx}}(v) = M_{\mathrm{cvx}}(v_0) \ge 1 - (\tilde{q} L)^2 \ge 0. \tag{3.11}
  $$
  Together (a) and (b) cover Stratum 1 ($\operatorname{int}(K_{u_0}^{\mathrm{cvx}})$).
- **(c) Open curved arc $\bar{z}_{\mathrm{cvx}}((0, u_0))$ (Stratum 2)**: By (3.5), $t_+(\bar{z}_{\mathrm{cvx}}(u)) = 0$, $\psi(\bar{z}_{\mathrm{cvx}}(u)) = \frac{\tilde{q}}{2}(L - u)^2$, and $g = e_1 - a N_{\mathrm{cvx}}(u)$ ($a \ge 0$). Since $N_{\mathrm{cvx}}(u) \perp T_{\mathrm{cvx}}(u)$ and $\langle e_1, -T_{\mathrm{cvx}}(u) \rangle = \sin\alpha(u) = \tilde{q}(L - u)$, Cauchy–Schwarz gives
  $$
  \|g\|_2 \ge \langle g, -T_{\mathrm{cvx}}(u) \rangle = \tilde{q}(L - u) = \sqrt{2\tilde{q}\,\psi_{q, L, u_0}^{\mathrm{cvx}}(\bar{z}_{\mathrm{cvx}}(u))} \implies \|g\|_2^2 \ge 2\tilde{q}\,\psi_{q, L, u_0}^{\mathrm{cvx}}(\bar{z}_{\mathrm{cvx}}(u)).
  $$
- **(d) Join point and half-open tangent segment $[z_0, p_{\mathrm{end}})$ (Stratum 3)**: Here $v = z_0 + t T_0$ with $t = s - u_0 \in [0, L - u_0)$, $\sigma(v) = 0$, $\psi(v) = \frac{\tilde{q}}{2}(L - s)^2$ by (3.9), and $g = e_1 + \tilde{q} t T_0 - a N_0$ ($a \ge 0$). Since $N_0 \perp T_0$,
  $$
  \|g\|_2 \ge \langle g, -T_0 \rangle = \tilde{q}(L - u_0) - \tilde{q} t = \tilde{q}(L - s) = \sqrt{2\tilde{q}\,\psi_{q, L, u_0}^{\mathrm{cvx}}(v)} \implies \|g\|_2^2 \ge 2\tilde{q}\,\psi_{q, L, u_0}^{\mathrm{cvx}}(v).
  $$
- **(e) Open closing chord $(0, p_{\mathrm{end}})$ (Stratum 4)**: Here $g = g_0(v) + b n_c$ ($b \ge 0$). By (3.7), $\langle g_0(v), n_c \rangle = n_{c, 1} + \tilde{q}\, t_+(v)\langle T_0, n_c \rangle > 0$, so by (3.10) or (3.11):
  $$
  \|g\|_2^2 = \|g_0(v)\|_2^2 + 2 b\langle g_0(v), n_c \rangle + b^2 \ge \|g_0(v)\|_2^2 \ge 2\tilde{q}\,\psi_{q, L, u_0}^{\mathrm{cvx}}(v).
  $$
- **(f) Corner $v = 0$ (Stratum 5)**: Here $t_+(0) = 0$, $\psi(0) = \frac{\tilde{q}}{2}L^2$, and $g = e_1 - a N_{\mathrm{cvx}}(0) + b n_c$ ($a, b \ge 0$). Direct computation gives $\langle e_1, -T_{\mathrm{cvx}}(0) \rangle = \sin\alpha_L = \tilde{q} L$, $\langle N_{\mathrm{cvx}}(0), -T_{\mathrm{cvx}}(0) \rangle = 0$, and $\langle n_c, -T_{\mathrm{cvx}}(0) \rangle = \cos\alpha_c\sin\alpha_L - \sin\alpha_c\cos\alpha_L = \sin(\alpha_L - \alpha_c) > 0$ by (3.6). Thus
  $$
  \|g\|_2 \ge \langle g, -T_{\mathrm{cvx}}(0) \rangle = \tilde{q} L + b\sin(\alpha_L - \alpha_c) \ge \tilde{q} L = \sqrt{2\tilde{q}\,\psi_{q, L, u_0}^{\mathrm{cvx}}(0)} \implies \|g\|_2^2 \ge 2\tilde{q}\,\psi_{q, L, u_0}^{\mathrm{cvx}}(0).
  $$
- **(g) Corner $v = p_{\mathrm{end}}$ (Stratum 6)**: By Section 3.2, $\psi_{q, L, u_0}^{\mathrm{cvx}}(p_{\mathrm{end}}) = 0$, so $\|g\|_2^2 \ge 0 = 2\tilde{q}\,\psi_{q, L, u_0}^{\mathrm{cvx}}(p_{\mathrm{end}})$ holds trivially.

Since $\psi_{q, L, u_0}^{\mathrm{cvx}}$ is closed proper convex with $\inf \psi_{q, L, u_0}^{\mathrm{cvx}} = 0$ and $\|g\|_2^2 \ge 2\tilde{q}\,\psi_{q, L, u_0}^{\mathrm{cvx}}(v)$ for all $v \in K_{u_0}^{\mathrm{cvx}} = \operatorname{dom}(\partial \psi_{q, L, u_0}^{\mathrm{cvx}})$ and all $g \in \partial \psi_{q, L, u_0}^{\mathrm{cvx}}(v)$, **Lemma L1(1)** (convex subclass) proves $f_{q, L, u_0}^{\mathrm{cvx}} \in \mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R}^2)$ globally.

### 3.4. Exact Attainment at $x_0 = e_1$ and $x_1 = (1 - \gamma) e_1$

By **Lemma L1(1)**, for each $x \in \mathbb{R}^2$ the unique minimizer $v(x) \in K_{u_0}^{\mathrm{cvx}}$ of $v \mapsto \psi_{q, L, u_0}^{\mathrm{cvx}}(v) + \frac{1}{2}\|x - v\|_2^2$ is characterized by $x - v(x) \in \partial \psi_{q, L, u_0}^{\mathrm{cvx}}(v(x))$, and $\nabla f_{q, L, u_0}^{\mathrm{cvx}}(x) = x - v(x)$.
1. **At $x_0 = e_1$**: Since $0 \in K_{u_0}^{\mathrm{cvx}}$, $t_+(0) = 0$, and $0 \in N_{K_{u_0}^{\mathrm{cvx}}}(0)$, we have $e_1 - 0 = g_0(0) + 0 \in \partial \psi_{q, L, u_0}^{\mathrm{cvx}}(0)$. Hence $v(e_1) = 0$, $\nabla f_{q, L, u_0}^{\mathrm{cvx}}(e_1) = e_1$,
   $$
   f_{q, L, u_0}^{\mathrm{cvx}}(e_1) = \psi_{q, L, u_0}^{\mathrm{cvx}}(0) + \frac{1}{2}\|e_1\|_2^2 = \frac{1}{2} + \frac{\tilde{q}}{2}L^2 > 0,
   $$
   and $x_0 - \gamma\nabla f_{q, L, u_0}^{\mathrm{cvx}}(x_0) = (1 - \gamma)e_1 = x_1$.
2. **At $x_1 = (1 - \gamma)e_1$**: The smooth part $Q_0^{\mathrm{cvx}}(v) := \phi_{\mathrm{cvx}}(v) + \frac{1}{2}\|x_1 - v\|_2^2$ is $1$-strongly convex and $C^1$ on $\mathbb{R}^2$ with $\nabla Q_0^{\mathrm{cvx}}(v) = e_1 + \tilde{q}\, t_+(v) T_0 + (v - x_1)$. Set $v^* := z_0 + (s^* - u_0) T_0$. Since $0 \le s^* - u_0 < L - u_0$, we have $v^* \in [z_0, p_{\mathrm{end}}) \subset K_{u_0}^{\mathrm{cvx}}$ with $t_+(v^*) = s^* - u_0$ and $\sigma(v^*) = 0$. Evaluating $\nabla Q_0^{\mathrm{cvx}}(v^*) = e_1 + (z_0 - x_1) + (1 + \tilde{q})(s^* - u_0) T_0$ in the basis $\{T_0, N_0\}$ and applying (1.4):
   $$
   \langle \nabla Q_0^{\mathrm{cvx}}(v^*), T_0 \rangle = -\tilde{q}(L - u_0) + p_{\mathrm{cvx}}(u_0) + (1 + \tilde{q})(s^* - u_0) = h_{\mathrm{cvx}}'(u_0) + (1 + \tilde{q})(s^* - u_0) = 0,
   $$
   $$
   \langle \nabla Q_0^{\mathrm{cvx}}(v^*), N_0 \rangle = \cos\alpha_0 + \chi_{\mathrm{cvx}}(u_0) \ge \cos\alpha_0 > 0.
   $$
   Hence for every $v \in K_{u_0}^{\mathrm{cvx}}$, by (3.4), $\langle \nabla Q_0^{\mathrm{cvx}}(v^*), v - v^* \rangle = \langle \nabla Q_0^{\mathrm{cvx}}(v^*), N_0 \rangle\,\sigma(v) \ge 0$. By strict convexity of $Q_0^{\mathrm{cvx}}$ on $K_{u_0}^{\mathrm{cvx}}$, $v^*$ is the unique global minimizer, and by (3.9) and (1.5):
   $$
   f_{q, L, u_0}^{\mathrm{cvx}}(x_1) = Q_0^{\mathrm{cvx}}(v^*) = \frac{\tilde{q}}{2}(L - s^*)^2 + \frac{1}{2}\|z_0 + (s^* - u_0) T_0 - x_1\|_2^2 = E_{\mathrm{exact}}^{\mathrm{cvx}}(\gamma, q, L).
   $$

### 3.5. Minimax Representation, Continuity of $R^{\mathrm{CVX}}$ on $[0, 1/\tilde{q}]$, and Exact Attainment in $d = 2$

For $L \in (0, 1/\tilde{q}]$ and $(u, s) \in [0, L]^2$, define the unit-speed concatenation $\gamma_{L, u}^{\mathrm{cvx}}(s) := \bar{z}_{\mathrm{cvx}, L}(s)$ for $s \le u$ and $\gamma_{L, u}^{\mathrm{cvx}}(s) := \bar{z}_{\mathrm{cvx}, L}(u) + (s - u) T_{\mathrm{cvx}, L}(u)$ for $s \ge u$, and set
$$
\tilde{G}_L^{\mathrm{cvx}}(u, s) := \frac{\tilde{q}}{2}(L - s)^2 + \frac{1}{2}\|\gamma_{L, u}^{\mathrm{cvx}}(s) - x_1\|_2^2, \qquad \Phi_L^{\mathrm{cvx}}(u) := \min_{s \in [0, L]} \tilde{G}_L^{\mathrm{cvx}}(u, s).
$$
We verify the exact minimax representation
$$
E_{\mathrm{exact}}^{\mathrm{cvx}}(\gamma, q, L) = \max_{u \in [0, L]} \Phi_L^{\mathrm{cvx}}(u) \qquad \forall\, L \in (0, 1/\tilde{q}]. \tag{3.12}
$$
Fix $L$ and drop the subscript $L$. On $s \in [0, u]$, $\tilde{G}^{\mathrm{cvx}}(u, s) = h_{\mathrm{cvx}}(s)$; on $s \in [u, L]$, $G^{\mathrm{cvx}}(u, s) := \tilde{G}^{\mathrm{cvx}}(u, s)$ is strictly convex quadratic in $s$ with $\frac{\partial G^{\mathrm{cvx}}}{\partial s}(u, s) = h_{\mathrm{cvx}}'(u) + (1 + \tilde{q})(s - u)$ and $\frac{\partial G^{\mathrm{cvx}}}{\partial u}(u, s) = (s - u)\kappa_{\mathrm{cvx}}(u)\chi_{\mathrm{cvx}}(u)$ (for $u > 0$). Set $s^*(r) := r - \frac{h_{\mathrm{cvx}}'(r)}{1 + \tilde{q}} = r + \frac{\tilde{q}(L - r) - p_{\mathrm{cvx}}(r)}{1 + \tilde{q}}$.
- On $[0, u_0]$: $\chi_{\mathrm{cvx}} \ge 0$ gives $p_{\mathrm{cvx}}' = 1 + \kappa_{\mathrm{cvx}}\chi_{\mathrm{cvx}} \ge 1$ on $(0, u_0]$, so $p_{\mathrm{cvx}}(r) \ge p_{\mathrm{cvx}}(0) + r = -(\gamma - 1)\tilde{q} L + r > -q L + r > -(L - r)$ (since $(\gamma - 1)\tilde{q} < q < 1$), whence $L - s^*(r) = \frac{(L - r) + p_{\mathrm{cvx}}(r)}{1 + \tilde{q}} > 0$. On $(0, u_0)$ (both branches), $h_{\mathrm{cvx}}'(r) < 0$ and $\chi_{\mathrm{cvx}}(r) > 0$, so $s^*(r) \in (r, L)$ and $\frac{d}{dr} G^{\mathrm{cvx}}(r, s^*(r)) = (s^*(r) - r)\kappa_{\mathrm{cvx}}(r)\chi_{\mathrm{cvx}}(r) > 0$. By continuity on $[0, u_0]$ (note $s^*(0) = \gamma q L \in (0, L)$ since $\gamma q < (2 - q)q = 1 - (1 - q)^2 < 1$, and $s^*(u_0) = s^*$), every $u \in [0, u_0)$ satisfies $\Phi^{\mathrm{cvx}}(u) \le G^{\mathrm{cvx}}(u, s^*(u)) < G^{\mathrm{cvx}}(u_0, s^*) = E_{\mathrm{exact}}^{\mathrm{cvx}}$.
- At $u = u_0$: $h_{\mathrm{cvx}}' < 0$ on $[0, u_0)$ gives $\min_{s \in [0, u_0]} h_{\mathrm{cvx}}(s) = h_{\mathrm{cvx}}(u_0) = G^{\mathrm{cvx}}(u_0, u_0) \ge \min_{s \in [u_0, L]} G^{\mathrm{cvx}}(u_0, s) = G^{\mathrm{cvx}}(u_0, s^*) = E_{\mathrm{exact}}^{\mathrm{cvx}}$, so $\Phi^{\mathrm{cvx}}(u_0) = E_{\mathrm{exact}}^{\mathrm{cvx}}$.
- For $u \in (u_0, L]$:
  - If $h_{\mathrm{cvx}}'(u_0) = 0$ (Branch A, or the Branch A/B interface): $u_0 \in [0, u]$, so $\Phi^{\mathrm{cvx}}(u) \le \tilde{G}^{\mathrm{cvx}}(u, u_0) = h_{\mathrm{cvx}}(u_0) = E_{\mathrm{exact}}^{\mathrm{cvx}}$.
  - If $h_{\mathrm{cvx}}'(u_0) < 0$ (strict Branch B, where $u_0 = u_d \in (0, L)$): since $h_{\mathrm{cvx}}'(L) = \bar{y}_{\mathrm{cvx}}(L) > 0$, $r_1 := \inf\{r \in (u_0, L] : h_{\mathrm{cvx}}'(r) \ge 0\} \in (u_0, L)$ satisfies $h_{\mathrm{cvx}}' < 0$ on $[u_0, r_1)$ and $h_{\mathrm{cvx}}'(r_1) = 0$. By (1.3), $p_{\mathrm{cvx}}(r) > 0$ on $[u_0, L]$, so $L - s^*(r) = \frac{(L - r) + p_{\mathrm{cvx}}(r)}{1 + \tilde{q}} > 0$ and thus $s^*(r) \in (r, L)$ on $[u_0, r_1)$ (with $s^*(r_1) = r_1$). Because $\chi_{\mathrm{cvx}}(r) < 0$ on $(u_0, r_1]$, $\frac{d}{dr} G^{\mathrm{cvx}}(r, s^*(r)) = (s^*(r) - r)\kappa_{\mathrm{cvx}}(r)\chi_{\mathrm{cvx}}(r) < 0$ on $(u_0, r_1)$, yielding $G^{\mathrm{cvx}}(r, s^*(r)) < E_{\mathrm{exact}}^{\mathrm{cvx}}$ for all $r \in (u_0, r_1]$. Thus $\Phi^{\mathrm{cvx}}(u) \le G^{\mathrm{cvx}}(u, s^*(u)) < E_{\mathrm{exact}}^{\mathrm{cvx}}$ for $u \in (u_0, r_1]$, and $\Phi^{\mathrm{cvx}}(u) \le \tilde{G}^{\mathrm{cvx}}(u, r_1) = h_{\mathrm{cvx}}(r_1) = G^{\mathrm{cvx}}(r_1, s^*(r_1)) < E_{\mathrm{exact}}^{\mathrm{cvx}}$ for $u \in [r_1, L]$.

This establishes (3.12). Reparameterizing $(u, s) = (\hat{u} L, \hat{s} L)$ for $(\hat{u}, \hat{s}) \in [0, 1]^2$, the maps $(L, s) \mapsto \alpha_L(s) = \arcsin(\tilde{q}(L - s))$, $\bar{x}_{\mathrm{cvx}, L}(s)$, $\bar{y}_{\mathrm{cvx}, L}(s)$, and $T_{\mathrm{cvx}, L}(s)$ are all jointly continuous on the compact triangle $\{(L, s) : 0 \le L \le 1/\tilde{q},\, 0 \le s \le L\}$ (with $\tilde{q} > 0$ fixed, $\bar{z}_{\mathrm{cvx}, 0}(0) = (0, 0)$, $T_{\mathrm{cvx}, 0}(0) = (0, 1)$). By the pasting lemma along $\{\hat{s} = \hat{u}\}$, $\Psi^{\mathrm{cvx}}(L, \hat{u}, \hat{s}) := \tilde{G}_L^{\mathrm{cvx}}(\hat{u} L, \hat{s} L)$ is jointly continuous on the compact cube $[0, 1/\tilde{q}] \times [0, 1]^2$ with $\Psi^{\mathrm{cvx}}(0, \hat{u}, \hat{s}) \equiv \frac{1}{2}(\gamma - 1)^2$. By uniform continuity on this compact cube, $L \mapsto \max_{\hat{u} \in [0, 1]} \min_{\hat{s} \in [0, 1]} \Psi^{\mathrm{cvx}}(L, \hat{u}, \hat{s})$ is continuous on $[0, 1/\tilde{q}]$, coincides with $E_{\mathrm{exact}}^{\mathrm{cvx}}(\gamma, q, L)$ for $L \in (0, 1/\tilde{q}]$ by (3.12), and has limit $\frac{1}{2}(\gamma - 1)^2$ as $L \to 0^+$. Dividing by $\frac{1}{2} + \frac{\tilde{q}}{2} L^2 \ge \frac{1}{2}$ proves that $L \mapsto R^{\mathrm{CVX}}(\gamma, q, L)$ extends continuously to $[0, 1/\tilde{q}]$ with $R^{\mathrm{CVX}}(\gamma, q, 0) = (\gamma - 1)^2$.

By the Weierstrass Extreme Value Theorem, $\Phi^{\mathrm{CVX}}(\gamma, q) = \max_{L \in [0, 1/\tilde{q}]} R^{\mathrm{CVX}}(\gamma, q, L)$ is attained at some $L^* \in [0, 1/\tilde{q}]$:
- If $L^* \in (0, 1/\tilde{q}]$, then $f_{q, L^*, u_0}^{\mathrm{cvx}} \in \mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R}^2)$ at $x_0 = e_1$ attains $f(x_0 - \gamma\nabla f(x_0))/f(x_0) = R^{\mathrm{CVX}}(\gamma, q, L^*) = \Phi^{\mathrm{CVX}}(\gamma, q)$ by Sections 3.3–3.4.
- If $L^* = 0$, then $f(x_1, x_2) := \frac{1}{2}x_1^2 \in \mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R}^2)$ at $x_0 = e_1$ attains $f(e_1 - \gamma\nabla f(e_1))/f(e_1) = (\gamma - 1)^2 = R^{\mathrm{CVX}}(\gamma, q, 0) = \Phi^{\mathrm{CVX}}(\gamma, q)$.

Combining with Part (2) yields $\rho_{\mathrm{PL}}^{\mathrm{cvx}}(\gamma, q) = \Phi^{\mathrm{CVX}}(\gamma, q)$, attained identically in $d = 2$ (and in every $d \ge 2$ via the trivial lifting $F(x_1, \dots, x_d) := f(x_1, x_2) \in \mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R}^d)$).

---

## Proof of Part (4): Exact $L \to 0^+$ Expansion and Global Strict Separation on $(1, \gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q))$

Fix $q \in (0, 1)$ and $\gamma \in (1, 2 - q)$, and define
$$
\beta_{\mathrm{cvx}}(\gamma, q) := -\frac{\gamma q P_{\mathrm{cvx}}(\gamma, q)}{(1 - q)(1 - q + \gamma q)}, \qquad s_{\mathrm{cvx}} := \frac{\gamma q L}{1 - q + \gamma q} \in (0, L),
$$
together with the quadratic function (for $L \in (0, 1/\tilde{q}]$ and $s \in [0, L]$)
$$
Q_{\mathrm{cvx}}(s) := \frac{\tilde{q}}{2}(L - s)^2 + \frac{1}{2}\Big(s^2 + 2(\gamma - 1)\bar{x}_{\mathrm{cvx}}(s) + (\gamma - 1)^2\Big).
$$
Expanding with $\bar{x}_{\mathrm{cvx}}(s) = -\tilde{q} L s + \frac{\tilde{q}}{2}s^2$, $\tilde{q} = \frac{q}{1 - q}$, and $1 - (\gamma - 1)^2 = \gamma(2 - \gamma)$ gives
$$
Q_{\mathrm{cvx}}(s) - (\gamma - 1)^2\left(\frac{1}{2} + \frac{\tilde{q}}{2} L^2\right) = \frac{1 - q + \gamma q}{2(1 - q)} s^2 - \frac{\gamma q}{1 - q} L s + \frac{\gamma q(2 - \gamma)}{2(1 - q)} L^2.
$$
Its global minimum over $s \in \mathbb{R}$ is attained at $s = s_{\mathrm{cvx}} \in (0, L)$ (since $(1 - q + \gamma q) - \gamma q = 1 - q > 0$), with exact value
$$
\begin{aligned}
Q_{\mathrm{cvx}}(s_{\mathrm{cvx}}) - (\gamma - 1)^2\left(\frac{1}{2} + \frac{\tilde{q}}{2} L^2\right)
&= \frac{\gamma q L^2}{2(1 - q)(1 - q + \gamma q)}\Big[(2 - \gamma)(1 - q + \gamma q) - \gamma q\Big] \\
&= -\frac{\gamma q L^2}{2(1 - q)(1 - q + \gamma q)} P_{\mathrm{cvx}}(\gamma, q) = \frac{1}{2}\beta_{\mathrm{cvx}}(\gamma, q) L^2.
\end{aligned} \tag{4.1}
$$

We establish a global, non-asymptotic two-sided sandwich for $E_{\mathrm{exact}}^{\mathrm{cvx}}(\gamma, q, L)$ valid for **every** $L \in (0, 1/\tilde{q}]$:

1. **Exact Upper Side**: Consider the unit-speed curve $\gamma_{L, u_0}^{\mathrm{cvx}}$ from Section 3.5. Since $\gamma_{L, u_0}^{\mathrm{cvx}}(0) = (0, 0)$ and it is unit-speed, $\|\gamma_{L, u_0}^{\mathrm{cvx}}(s)\|_2 \le s$ for all $s \in [0, L]$. Moreover, $\gamma_{L, u_0, 1}^{\mathrm{cvx}}(s) = \bar{x}_{\mathrm{cvx}}(s)$ on $[0, u_0]$, while for $s \in [u_0, L]$,
   $$
   \gamma_{L, u_0, 1}^{\mathrm{cvx}}(s) = \bar{x}_{\mathrm{cvx}}(u_0) - \tilde{q}(L - u_0)(s - u_0) = \bar{x}_{\mathrm{cvx}}(s) - \frac{\tilde{q}}{2}(s - u_0)^2 \le \bar{x}_{\mathrm{cvx}}(s).
   $$
   Because $\gamma - 1 > 0$, we obtain $\tilde{G}_L^{\mathrm{cvx}}(u_0, s) \le Q_{\mathrm{cvx}}(s)$ for all $s \in [0, L]$. By Section 3.5, $E_{\mathrm{exact}}^{\mathrm{cvx}}(\gamma, q, L) = \Phi_L^{\mathrm{cvx}}(u_0) = \min_{s \in [0, L]} \tilde{G}_L^{\mathrm{cvx}}(u_0, s) \le \tilde{G}_L^{\mathrm{cvx}}(u_0, s_{\mathrm{cvx}})$, whence
   $$
   E_{\mathrm{exact}}^{\mathrm{cvx}}(\gamma, q, L) \le Q_{\mathrm{cvx}}(s_{\mathrm{cvx}}) \qquad \forall\, L \in (0, 1/\tilde{q}]. \tag{4.2}
   $$
   *(Alternatively, (4.2) follows in one line by applying Lemma L5, Section 2.2, to the Part (3) extremizer $f_{q, L, u_0}^{\mathrm{cvx}} \in \mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R}^2)$.)*

2. **Exact Lower Side**: Since $\bar{z}_{\mathrm{cvx}}(s^*) = p(s^*) \in S^{\mathrm{cvx}}(s^*)$, Step 2.4 gives $\|p(u_0) - x_1\|_2^2 = \max_{p \in S^{\mathrm{cvx}}(s^*)} \|p - x_1\|_2^2 \ge \|\bar{z}_{\mathrm{cvx}}(s^*) - x_1\|_2^2$, whence
   $$
   E_{\mathrm{exact}}^{\mathrm{cvx}}(\gamma, q, L) = \frac{\tilde{q}}{2}(L - s^*)^2 + \frac{1}{2}\|p(u_0) - x_1\|_2^2 \ge h_{\mathrm{cvx}}(s^*) \ge \min_{s \in [0, L]} h_{\mathrm{cvx}}(s).
   $$
   Comparing $h_{\mathrm{cvx}}(s)$ directly against $Q_{\mathrm{cvx}}(s)$ yields the exact identity
   $$
   h_{\mathrm{cvx}}(s) = Q_{\mathrm{cvx}}(s) - \frac{1}{2}\big(s^2 - \|\bar{z}_{\mathrm{cvx}}(s)\|_2^2\big) \qquad \forall\, s \in [0, L].
   $$
   For every $t \in [0, L]$, $a(t) := \tilde{q}^2(L - t)^2 \in [0, \tilde{q}^2 L^2] \subseteq [0, 1]$ satisfies $\sqrt{1 - a(t)} \ge 1 - a(t) \ge 1 - \tilde{q}^2 L^2 \ge 0$ (as $(1 - a)^2 = (1 - a) - a(1 - a) \le 1 - a$ on $[0, 1]$). Integrating $\bar{y}_{\mathrm{cvx}}'(t) = \sqrt{1 - a(t)}$ over $[0, s]$ gives $\bar{y}_{\mathrm{cvx}}(s) \ge s(1 - \tilde{q}^2 L^2) \ge 0$, so
   $$
   \|\bar{z}_{\mathrm{cvx}}(s)\|_2^2 \ge \bar{y}_{\mathrm{cvx}}(s)^2 \ge s^2(1 - \tilde{q}^2 L^2)^2 \ge s^2(1 - 2\tilde{q}^2 L^2) \implies 0 \le s^2 - \|\bar{z}_{\mathrm{cvx}}(s)\|_2^2 \le 2\tilde{q}^2 s^2 L^2 \le 2\tilde{q}^2 L^4.
   $$
   Therefore $h_{\mathrm{cvx}}(s) \ge Q_{\mathrm{cvx}}(s) - \tilde{q}^2 L^4 \ge Q_{\mathrm{cvx}}(s_{\mathrm{cvx}}) - \tilde{q}^2 L^4$ for all $s \in [0, L]$, giving
   $$
   Q_{\mathrm{cvx}}(s_{\mathrm{cvx}}) - \tilde{q}^2 L^4 \le E_{\mathrm{exact}}^{\mathrm{cvx}}(\gamma, q, L) \le Q_{\mathrm{cvx}}(s_{\mathrm{cvx}}) \qquad \forall\, L \in (0, 1/\tilde{q}]. \tag{4.3}
   $$

3. **Exact $L \to 0^+$ Expansion**: Dividing (4.3) by $\frac{1}{2} + \frac{\tilde{q}}{2} L^2 = \frac{1}{2}(1 + \tilde{q} L^2)$ and substituting (4.1) gives, for all $L \in (0, 1/\tilde{q}]$,
   $$
   (\gamma - 1)^2 + \frac{\beta_{\mathrm{cvx}}(\gamma, q) L^2 - 2\tilde{q}^2 L^4}{1 + \tilde{q} L^2}
   \le R^{\mathrm{CVX}}(\gamma, q, L)
   \le (\gamma - 1)^2 + \frac{\beta_{\mathrm{cvx}}(\gamma, q) L^2}{1 + \tilde{q} L^2}. \tag{4.4}
   $$
   Subtracting $(\gamma - 1)^2 + \beta_{\mathrm{cvx}}(\gamma, q) L^2$ from all three expressions gives the non-asymptotic remainder bound
   $$
   \left|R^{\mathrm{CVX}}(\gamma, q, L) - \Big((\gamma - 1)^2 + \beta_{\mathrm{cvx}}(\gamma, q) L^2\Big)\right|
   \le \big(|\beta_{\mathrm{cvx}}(\gamma, q)|\,\tilde{q} + 2\tilde{q}^2\big) L^4 \qquad \forall\, L \in (0, 1/\tilde{q}],
   $$
   which proves the exact $L \to 0^+$ expansion
   $$
   R^{\mathrm{CVX}}(\gamma, q, L) = (\gamma - 1)^2 - \frac{\gamma q P_{\mathrm{cvx}}(\gamma, q)}{(1 - q)(1 - q + \gamma q)} L^2 + O(L^4).
   $$

4. **Global Strict Separation on $(1, \gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q))$ and Collapse on $[\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q), 2 - q)$**:
   - **On $\gamma \in (1, \gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q))$**: By **Lemma L5(0)–(1)**, $1 < \frac{2}{1 + q} < \gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q) < 2 - q$ and $P_{\mathrm{cvx}}(\gamma, q) < 0$, so $\beta_{\mathrm{cvx}}(\gamma, q) > 0$. Choosing any $L \in \big(0, \min(1/\tilde{q},\, \sqrt{\beta_{\mathrm{cvx}}(\gamma, q)/(2\tilde{q}^2)})\big)$ makes $\beta_{\mathrm{cvx}}(\gamma, q) L^2 - 2\tilde{q}^2 L^4 > 0$ in (4.4), whence
     $$
     \rho_{\mathrm{PL}}^{\mathrm{cvx}}(\gamma, q) = \Phi^{\mathrm{CVX}}(\gamma, q) \ge R^{\mathrm{CVX}}(\gamma, q, L) > (\gamma - 1)^2 \qquad \forall\, \gamma \in (1, \gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q)).
     $$
     Since $1 - \gamma q > (1 - q)^2 > 0$ and $\gamma - 1 > 0$ on $(1, 2 - q)$, we have $\max\{1 - \gamma q, \gamma - 1\}^2 = \max\{(1 - \gamma q)^2, (\gamma - 1)^2\}$. Split $(1, \gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q))$ at the cusp $\gamma = \frac{2}{1 + q}$:
     - For $\gamma \in \left(\frac{2}{1 + q},\, \gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q)\right)$: $\gamma - 1 > 1 - \gamma q > 0$, so $\max\{1 - \gamma q, \gamma - 1\}^2 = (\gamma - 1)^2 < \Phi^{\mathrm{CVX}}(\gamma, q) = \rho_{\mathrm{PL}}^{\mathrm{cvx}}(\gamma, q)$.
     - For $\gamma \in \left(1,\, \frac{2}{1 + q}\right]$: $1 - \gamma q \ge \gamma - 1 > 0$, so $\max\{1 - \gamma q, \gamma - 1\}^2 = (1 - \gamma q)^2$. By **Lemma L5(3)(b)**, the explicit $C^3$ strictly convex 2D perturbation $f_\delta \in \mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R}^2)$ strictly exceeds $(1 - \gamma q)^2$, proving $\Phi^{\mathrm{CVX}}(\gamma, q) = \rho_{\mathrm{PL}}^{\mathrm{cvx}}(\gamma, q) > (1 - \gamma q)^2 = \max\{1 - \gamma q, \gamma - 1\}^2$.

     Therefore $\rho_{\mathrm{PL}}^{\mathrm{cvx}}(\gamma, q) = \Phi^{\mathrm{CVX}}(\gamma, q) > \max\{1 - \gamma q, \gamma - 1\}^2$ holds **strictly** on all of $(1, \gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q))$.
   - **On $\gamma \in [\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q), 2 - q)$**: Here $P_{\mathrm{cvx}}(\gamma, q) \ge 0$, so $\beta_{\mathrm{cvx}}(\gamma, q) \le 0$. By **Lemma L5(2)** (and directly from the upper inequality in (4.4), which yields $R^{\mathrm{CVX}}(\gamma, q, L) \le (\gamma - 1)^2 = R^{\mathrm{CVX}}(\gamma, q, 0)$ for all $L \in (0, 1/\tilde{q}]$),
     $$
     \rho_{\mathrm{PL}}^{\mathrm{cvx}}(\gamma, q) = \Phi^{\mathrm{CVX}}(\gamma, q) = (\gamma - 1)^2 \qquad \forall\, q \in (0, 1),\; \gamma \in [\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q), 2 - q).
     $$

This completes the proof of Lemma L7. $\blacksquare$

---

## L8: Exact Optimal Constant Stepsizes, Universal Speed Limit, and Regime-Split Identity

**Statement**: Fix q in (0, 1), qt := q/(1 - q) > 0, L_max := 1/qt = (1 - q)/q, alpha_q := 2*q/(1 + q) in (0, 1), and f_0(L) := 1/2 + (qt/2)*L^2. Let rho_PL(gamma, q) and rho_PL^{cvx}(gamma, q) denote the exact worst-case single-step GD contraction rates over F_q^{PL}(R^d) and F_q^{PL,cvx}(R^d), respectively (d >= 2 for attainment; upper bounds hold for all d >= 1).

(1) Exact Global Optimal Constant Stepsize for Convex q-PL (All q in (0, 1)):
Let alpha = alpha(q) in (0, pi/4) be the unique root of pi/4 - alpha = qt*tan(alpha), and define
  gamma_CVX*(q) := 1 + ((1 - q)/(2*q))*cos(2*alpha) = 1 + cos(2*alpha)/(2*qt),
  rho_CVX*(q) := tan^2(alpha),   L* := cos(alpha)/qt in (0, L_max).
(a) Global Saddle-Point Lower Bound: For every gamma in (0, 2), rho_PL^{cvx}(gamma, q) >= rho_CVX*(q) = tan^2(alpha), with strict inequality for every gamma != gamma_CVX*(q). Specifically, on [1, 2) a single explicit d = 2 convex Moreau extremizer f_* in F_q^{PL,cvx}(R^2) (independent of gamma) satisfies f_*((1 - gamma)e_1)/f_*(e_1) >= tan^2(alpha) + (cos^2(alpha)/(1 + cos^2(alpha)/qt))*(gamma - gamma_CVX*(q))^2; on (0, 1] the 1D quadratic f_q(x) = (q/2)*x_1^2 satisfies (1 - gamma*q)^2 >= (1 - q)^2 > tan^2(alpha).
(b) Global All-Dimension Upper Bound: For L in (0, L_max], let z_bar_{cvx}(s) = (-qt*L*s + (qt/2)*s^2, ((alpha_L + sin(alpha_L)*cos(alpha_L)) - (theta(s) + sin(theta(s))*cos(theta(s))))/(2*qt)) with alpha_L := arcsin(qt*L), theta(s) := arcsin(qt*(L - s)), T_{cvx}(s) = (-sin(theta(s)), cos(theta(s))), N_{cvx}(s) = (cos(theta(s)), sin(theta(s))) (and L = 0 convention alpha_0 := 0, theta(0) := 0, z_bar_{cvx}(0) := (0, 0), T_{cvx}(0) := (0, 1), N_{cvx}(0) := (1, 0)), and set E_arc(L, s) := (qt/2)*(L - s)^2 + (1/2)*||z_bar_{cvx}(s) - (1 - gamma_CVX*(q))*e_1||_2^2. Evaluating at the explicit test parameter s_F(L) := (1 - tan(alpha))*L via a self-contained convex Eikonal/involute bound proves f(x_0 - gamma_CVX*(q)*grad f(x_0))/f(x_0) <= E_arc(L, s_F(L))/f_0(L) <= tan^2(alpha) for all d >= 1, all f in F_q^{PL,cvx}(R^d), and all L in [0, L_max]. Consequently, min_{gamma in (0, 2)} rho_PL^{cvx}(gamma, q) = rho_PL^{cvx}(gamma_CVX*(q), q) = tan^2(alpha) with unique global minimizer gamma_CVX*(q).
(c) Strict Ordering and Exact Asymptotics: For all q in (0, 1), 1 < 2/(1 + q) < gamma_CVX*(q) < gamma_crit^{CVX}(q) < 2 - q. As q -> 0+, rho_CVX*(q) = 1 - 4*q + 12*q^2 - (124/3)*q^3 + O(q^4) (c_CVX = 4) and gamma_CVX*(q) = 2 - 2*q + (10/3)*q^2 - 10*q^3 + O(q^4). As q = 1 - eps -> 1-, rho_CVX*(1 - eps)/(eps/2)^2 = pi^2/4 + (pi^4/96)*eps^3 - (pi^6/2560)*eps^5 + O(eps^6).

(2) Universal Nonconvex q-PL Speed Limit (q -> 0+), Cusp 8/3 Limit, and Well-Conditioned pi^2/4 Limit:
Let u* in (14/5, 29/10) subset (2, 3) be the unique positive root of u/2 - 3/(2*u) - 2*arctan(u) + pi/2 = 0, and set c_NCVX := ((u*)^2 - 3)*((u*)^2 + 1)/(2*(u*)^2) in (26741/9800, 509081/168200) subset (8/3, 4).
(a) Universal Speed Limit & Optimal Stepsize Limit (q -> 0+): Uniformly over all gamma in (0, 2), rho_PL(gamma, q) >= 1 - c_NCVX*q + o(q), and at the fixed stepsize gamma* := u* - 1 in (1, 2), lim_{q -> 0+} (1 - Phi(gamma*, q))/q = c_NCVX (where Phi(gamma, q) := max_{L in [0, L_max]} E_exact(gamma, q, L)/f_0(L) = rho_PL(gamma, q) for gamma in (1, 2 - q) by L1-L4). Hence
  lim_{q -> 0+} (1 - inf_{gamma in (0, 2)} rho_PL(gamma, q))/q = c_NCVX < 4,
  lim_{q -> 0+} gamma_NCVX*(q) = u* - 1 < 2
for every (exact or o(q)-approximate) minimizer family gamma_NCVX*(q) in (0, 2).
(b) Strongly-Convex Cusp Degradation (q -> 0+): At gamma_c(q) := 2/(1 + q), lim_{q -> 0+} (1 - rho_PL(2/(1 + q), q))/q = 8/3 < c_NCVX.
(c) Well-Conditioned Limit (q = 1 - eps -> 1-): Both classes share the exact leading multiplier pi^2/4:
  lim_{eps -> 0+} rho_PL(2/(2 - eps), 1 - eps)/(eps/2)^2 = lim_{eps -> 0+} rho_PL^{cvx}(2/(2 - eps), 1 - eps)/(eps/2)^2 = pi^2/4.

(3) Exact Regime-Split & L-Detachment Identity (All q in (0, 1), Both Convex and Nonconvex):
For (gamma, L) in (1, 2 - q) x (0, L_max] with x_1 := (1 - gamma)*e_1, let R^{NCVX}(gamma, q, L) := E_exact(gamma, q, L)/f_0(L) be the nonconvex L2-L4 ratio (R^{NCVX}(gamma, q, 0) := (gamma - 1)^2), and let R^{CVX}(gamma, q, L) := E_exact^{cvx}(gamma, q, L)/f_0(L) be the analogous convex two-branch ratio along z_bar_{cvx} with s_cut^{cvx}(L) := L, chi_{cvx}(s) := <z_bar_{cvx}(s) - x_1, N_{cvx}(s)>, and h_{cvx}(s) := (qt/2)*(L - s)^2 + (1/2)*||z_bar_{cvx}(s) - x_1||_2^2 (taking E_exact^{cvx} := (q/2)*(R_d + L - u_d)^2 in Branch B where the unique root u_d in (0, L) of chi_{cvx} exists with R_d := ||z_bar_{cvx}(u_d) - x_1||_2 <= qt*(L - u_d), and E_exact^{cvx} := h_{cvx}(s*) at the unique root s* in (0, min(u_d, L)) of h_{cvx}' = 0 in Branch A otherwise, taking min(u_d, L) := L when u_d does not exist; R^{CVX}(gamma, q, 0) := (gamma - 1)^2):
(a) Exact Split Thresholds and Strict Ordering: At L = L_max, let psi_d in (0, pi/2) be the unique root of sin(2*psi)/(2*psi) = (1 - q)/(1 + q), and let theta_d in (0, (pi/2)*sqrt(alpha_q)) be the unique root of theta/sqrt(alpha_q) = arctan(2*tan(theta)/sqrt(alpha_q)). Define
  gamma_split^{CVX}(q) := 1 + sin^2(psi_d)/(2*qt) - cos^2(psi_d),
  gamma_split^{NCVX}(q) := sqrt(4 + 2/qt - (3 + 2/qt)*cos^2(theta_d)) - 1.
Then for every q in (0, 1),
  1 < gamma_split^{CVX}(q) < 2/(1 + q) < gamma_CVX*(q) < gamma_crit^{CVX}(q) < 2 - q,
  1 < gamma_split^{NCVX}(q) < 2/(1 + q) < gamma_crit^{NCVX}(q) < 2 - q,
and at L = L_max each class lies in strict Branch B (Tangent Ray) iff gamma in (1, gamma_split(q)), at the exact A/B interface iff gamma = gamma_split(q), and in strict Branch A (Pure Arc / Pure Sphere) iff gamma in (gamma_split(q), 2 - q).
(b) Global C^1 Regularity, Exact Boundary Derivative, and Identity gamma_detach(q) === gamma_split(q): For every gamma in (1, 2 - q), L |-> R(gamma, q, L) is C^1 on (0, L_max] (including across every interior A/B transition and every u_d(L_0) = s_cut(L_0) locus), with exact left-hand boundary derivative at L = L_max:
  partial_L^- R(gamma, q, L_max) = 2*q^3*D*(w_d - R_d) > 0       for gamma in (1, gamma_split(q)),
  partial_L^- R(gamma, q, L_max) = 0                              for gamma = gamma_split(q),
  partial_L^- R(gamma, q, L_max) = -2*q*chi(s*)*(qt/kappa(s*) + q*chi(s*)) < 0   for gamma in (gamma_split(q), 2 - q),
where in Branch B, w_d := qt*(L_max - u_d) in (0, 1) and D := R_d + L_max - u_d > 0, and in Branch A, s* in (0, s_cut(L_max)) is the unique Pure-Arc/Pure-Sphere stationary point with normal offset chi(s*) > 0 (chi_{cvx}(s*) in Convex; <z_bar(s*) - x_1, N(s*)> in Nonconvex) and obstacle curvature kappa(s*) > 0 (kappa_{cvx}(s*) = qt/cos(theta(s*)) in Convex; kappa(s*) = (2*qt + 1)/(R_bar(s*)*sqrt(1 - R_bar'(s*)^2)) in Nonconvex). Thus the boundary-stationarity threshold gamma_detach(q) coincides identically with gamma_split(q) for all q in (0, 1), and for all gamma in (gamma_split(q), 2 - q) every global maximizer L* in [0, L_max] detaches strictly (L* < L_max).
(c) Strict Branch-B Monotonicity: For both Convex and Nonconvex q-PL, partial_L R(gamma, q, L) > 0 strictly at every interior Branch-B point L in (0, L_max) (and at L = L_max^- for gamma < gamma_split(q)), so L |-> R(gamma, q, L) is strictly increasing on every subinterval of (0, L_max] contained in Branch B.

**Strategy**: Blind-Verified Analytic / Symbolic Closure

# Proof of Lemma L8: Exact Optimal Constant Stepsizes, Universal Speed Limit, Well-Conditioned $\pi^2/4$ Limit, and Regime-Split / $L$-Detachment Identity

Throughout, fix $q \in (0, 1)$ and set
$$\tilde{q} := \frac{q}{1 - q} > 0, \qquad L_{\max} := \frac{1}{\tilde{q}} = \frac{1 - q}{q}, \qquad \alpha_q := \frac{2q}{1 + q} = \frac{2\tilde{q}}{2\tilde{q} + 1} \in (0, 1), \qquad f_0(L) := \frac{1}{2} + \frac{\tilde{q}}{2} L^2.$$
Observe that $1 + \tilde{q} = \frac{1}{1 - q}$, $\frac{\tilde{q}}{1 + \tilde{q}} = q$, $\frac{1}{1 + \tilde{q}} = 1 - q$, $f_0(L_{\max}) = \frac{1}{2q}$, and $f_0'(L_{\max}) = \tilde{q} L_{\max} = 1$. Recall the exact worst-case single-step contraction rates for any fixed $d \ge 2$ (equivalently, taking the supremum over all $d \ge 1$; all upper bounds proved below hold for every $d \ge 1$) and $\gamma \in (0, 2)$:
$$\rho_{\mathrm{PL}}(\gamma, q) := \sup_{\substack{d \ge 1,\; f \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^d)\\ x_0 \in \mathbb{R}^d,\; f(x_0) > 0}} \frac{f\big(x_0 - \gamma\nabla f(x_0)\big)}{f(x_0)}, \qquad \rho_{\mathrm{PL}}^{\mathrm{cvx}}(\gamma, q) := \sup_{\substack{d \ge 1,\; f \in \mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R}^d)\\ x_0 \in \mathbb{R}^d,\; f(x_0) > 0}} \frac{f\big(x_0 - \gamma\nabla f(x_0)\big)}{f(x_0)},$$
where for $\gamma \in (1, 2 - q)$, **Lemmas L1–L4** prove $\rho_{\mathrm{PL}}(\gamma, q) = \Phi(\gamma, q) = \max_{L \in [0, L_{\max}]} R^{\mathrm{NCVX}}(\gamma, q, L)$ for all $d \ge 2$ (and $\le \Phi(\gamma, q)$ for $d = 1$), with $R^{\mathrm{NCVX}}(\gamma, q, L) := E_{\mathrm{exact}}(\gamma, q, L)/f_0(L)$ for $L \in (0, L_{\max}]$ and $R^{\mathrm{NCVX}}(\gamma, q, 0) := (\gamma - 1)^2$.

In the convex subclass, for any $L \in (0, L_{\max}]$ set $\alpha_L := \arcsin(\tilde{q} L) \in (0, \pi/2]$ and $\theta(s) := \arcsin(\tilde{q}(L - s)) \in [0, \alpha_L]$ on $s \in [0, L]$, and define the unit-speed convex half-space obstacle curve
$$\bar{z}_{\mathrm{cvx}}(s) = \big(\bar{x}_{\mathrm{cvx}}(s),\, \bar{y}_{\mathrm{cvx}}(s)\big) := \left(-\tilde{q} L s + \frac{\tilde{q}}{2} s^2,\; \frac{(\alpha_L + \sin\alpha_L\cos\alpha_L) - (\theta(s) + \sin\theta(s)\cos\theta(s))}{2\tilde{q}}\right), \tag{0.1}$$
with unit tangent $T_{\mathrm{cvx}}(s) = (-\sin\theta(s), \cos\theta(s))$, clockwise-inward unit normal $N_{\mathrm{cvx}}(s) = (\cos\theta(s), \sin\theta(s))$, and signed curvature $\kappa_{\mathrm{cvx}}(s) = -\theta'(s) = \frac{\tilde{q}}{\cos\theta(s)} > 0$ on $(0, L]$ (extending smoothly to $[0, L]$ whenever $L < L_{\max}$), satisfying $T_{\mathrm{cvx}}' = \kappa_{\mathrm{cvx}} N_{\mathrm{cvx}}$ and $N_{\mathrm{cvx}}' = -\kappa_{\mathrm{cvx}} T_{\mathrm{cvx}}$. At $L = 0$, we adopt the continuous endpoint convention $\alpha_0 := 0$, $\theta(0) := 0$, $\bar{z}_{\mathrm{cvx}}(0) := (0, 0)$, $T_{\mathrm{cvx}}(0) := (0, 1)$, and $N_{\mathrm{cvx}}(0) := (1, 0)$. For $\gamma \in (1, 2 - q)$, $x_1 := (1 - \gamma, 0)$, and $L \in (0, L_{\max}]$, set
$$p_{\mathrm{cvx}}(s) := \langle \bar{z}_{\mathrm{cvx}}(s) - x_1, T_{\mathrm{cvx}}(s) \rangle, \qquad \chi_{\mathrm{cvx}}(s) := \langle \bar{z}_{\mathrm{cvx}}(s) - x_1, N_{\mathrm{cvx}}(s) \rangle,$$
$$h_{\mathrm{cvx}}(s) := \frac{\tilde{q}}{2}(L - s)^2 + \frac{1}{2}\|\bar{z}_{\mathrm{cvx}}(s) - x_1\|_2^2.$$
Exactly as in **Lemma L2** (with $s_{\mathrm{cut}}^{\mathrm{cvx}}(L) := L$, where $T_{\mathrm{cvx}}(L) = (0, 1)$, $N_{\mathrm{cvx}}(L) = (1, 0)$, and $p_{\mathrm{cvx}}(L) = \bar{y}_{\mathrm{cvx}}(L) > 0$), $\chi_{\mathrm{cvx}}$ has at most one root $u_d \in (0, L]$ (with $\chi_{\mathrm{cvx}} > 0$ on $(0, u_d)$ and $\chi_{\mathrm{cvx}} < 0$ on $(u_d, L]$, and $p_{\mathrm{cvx}}(u_d) = R_d := \|\bar{z}_{\mathrm{cvx}}(u_d) - x_1\|_2 > 0$). Defining the two-branch exact convex objective $E_{\mathrm{exact}}^{\mathrm{cvx}}(\gamma, q, L)$ to be $\frac{q}{2}(R_d + L - u_d)^2$ when $u_d \in (0, L)$ exists and $R_d \le \tilde{q}(L - u_d)$ (Branch B / Tangent Ray), and $h_{\mathrm{cvx}}(s^*)$ at the unique root $s^* \in (0, u_{\max})$ of $h_{\mathrm{cvx}}'(s) = -\tilde{q}(L - s) + p_{\mathrm{cvx}}(s) = 0$ otherwise (Branch A / Pure Arc, where $u_{\max} := \min(u_d, L)$ if $u_d$ exists and $u_{\max} := L$ otherwise), we set $R^{\mathrm{CVX}}(\gamma, q, L) := E_{\mathrm{exact}}^{\mathrm{cvx}}(\gamma, q, L)/f_0(L)$ for $L \in (0, L_{\max}]$ and $R^{\mathrm{CVX}}(\gamma, q, 0) := (\gamma - 1)^2$. Notice that Part (1) below is completely self-contained from **Lemmas L1 and L5** alone, while Part (3) applies directly to the explicitly defined two-branch functionals $R^{\mathrm{CVX}}$ and $R^{\mathrm{NCVX}}$ (the latter coinciding with $\rho_{\mathrm{PL}}(\gamma, q)$ upon maximizing over $L \in [0, L_{\max}]$ by **Lemmas L1–L4**).

---

## Part 1: Exact Global Optimal Constant Stepsize for Convex $q$-PL (All $q \in (0, 1)$)

### 1.1. Existence, Uniqueness, and Exact Ordering of $\gamma_{\mathrm{CVX}}^*(q)$

Define $g(\alpha) := \frac{\pi}{4} - \alpha - \tilde{q}\tan\alpha$ on $[0, \pi/4]$. Since $g \in C^\infty([0, \pi/4])$, $g'(\alpha) = -1 - \tilde{q}\sec^2\alpha < 0$ everywhere on $[0, \pi/4]$, $g(0) = \frac{\pi}{4} > 0$, and $g(\pi/4) = -\tilde{q} < 0$, there is a **unique** root $\alpha = \alpha(q) \in (0, \pi/4)$ satisfying
$$\frac{\pi}{4} - \alpha = \tilde{q}\tan\alpha. \tag{1.1}$$
Set $t := \tan\alpha \in (0, 1)$, $\delta := \frac{\pi}{4} - \alpha \in (0, \pi/4)$, $\gamma_{\mathrm{CVX}}^*(q) := 1 + \frac{1 - q}{2q}\cos(2\alpha) = 1 + \frac{\cos(2\alpha)}{2\tilde{q}}$, $\rho_{\mathrm{CVX}}^*(q) := \tan^2\alpha = t^2$, and $L^* := \frac{\cos\alpha}{\tilde{q}} \in (0, L_{\max})$.

We prove the elementary strict inequalities
$$1 < \frac{2}{1 + q} < \gamma_{\mathrm{CVX}}^*(q) < 1 + \tan\alpha < 2 - q. \tag{1.2}$$
1. **$\frac{2}{1 + q} < \gamma_{\mathrm{CVX}}^*(q)$**: Since $\cos(2\alpha) = \sin(2\delta)$ and $\tan\alpha = \tan(\frac{\pi}{4} - \delta) = \frac{1 - \tan\delta}{1 + \tan\delta}$, equation (1.1) reads $2\tilde{q} = 2\delta\frac{1 + \tan\delta}{1 - \tan\delta}$. Using $\frac{2}{1 + q} = 1 + \frac{1}{1 + 2\tilde{q}}$, $\sin(2\delta) = \frac{2\tan\delta}{1 + \tan^2\delta}$, and $\cos(2\delta) = \frac{1 - \tan^2\delta}{1 + \tan^2\delta}$, we compute
   $$2\tilde{q}\big(1 - \sin(2\delta)\big) = 2\delta\,\frac{1 + \tan\delta}{1 - \tan\delta}\cdot\frac{(1 - \tan\delta)^2}{1 + \tan^2\delta} = 2\delta\,\frac{1 - \tan^2\delta}{1 + \tan^2\delta} = 2\delta\cos(2\delta),$$
   and hence
   $$\gamma_{\mathrm{CVX}}^*(q) - \frac{2}{1 + q} = \frac{\sin(2\delta)}{2\tilde{q}} - \frac{1}{1 + 2\tilde{q}} = \frac{\sin(2\delta)(1 + 2\tilde{q}) - 2\tilde{q}}{2\tilde{q}(1 + 2\tilde{q})} = \frac{\cos(2\delta)\big(\tan(2\delta) - 2\delta\big)}{2\tilde{q}(1 + 2\tilde{q})} > 0, \tag{1.3}$$
   because $2\delta \in (0, \pi/2)$ implies $\cos(2\delta) > 0$ and $\frac{d}{dx}(\tan x - x) = \tan^2 x > 0$ on $(0, \pi/2)$ gives $\tan(2\delta) > 2\delta$.
2. **$\gamma_{\mathrm{CVX}}^*(q) - 1 < \tan\alpha < 1 - q$**: By (1.1), $\tilde{q}\tan\alpha = \delta$, so
   $$\frac{\gamma_{\mathrm{CVX}}^*(q) - 1}{\tan\alpha} = \frac{\cos(2\alpha)}{2\tilde{q}\tan\alpha} = \frac{\sin(2\delta)}{2\delta} < 1, \tag{1.4}$$
   since $\sin x < x$ for all $x > 0$. Next, because $\frac{d}{d\alpha}(\tan\alpha - \alpha) = \tan^2\alpha > 0$ on $(0, \pi/4)$, the continuous function $\alpha \mapsto \tan\alpha + \frac{\pi}{4} - \alpha$ is strictly increasing on $[0, \pi/4]$ with value $1$ at $\alpha = \pi/4$; thus for $\alpha \in (0, \pi/4)$,
   $$(1 + \tilde{q})\tan\alpha = \tan\alpha + \left(\frac{\pi}{4} - \alpha\right) < 1 \implies \tan\alpha < \frac{1}{1 + \tilde{q}} = 1 - q.$$
   Combining these gives $0 < \gamma_{\mathrm{CVX}}^*(q) - 1 < \tan\alpha < 1 - q$, proving (1.2).

---

### 1.2. Global Saddle-Point Lower Bound for ALL $\gamma \in (0, 2)$

We construct a **single** explicit function $f_* \in \mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R}^2)$ (independent of $\gamma$) that enforces $\rho_{\mathrm{PL}}^{\mathrm{cvx}}(\gamma, q) \ge \tan^2\alpha$ for all $\gamma \in [1, 2)$ with strict inequality for $\gamma \neq \gamma_{\mathrm{CVX}}^*(q)$, and handle $\gamma \in (0, 1]$ via the 1D quadratic $f_q(x) = \frac{q}{2}x_1^2$.

**Construction of $f_*$.** Specialize the convex obstacle curve (0.1) to $L = L^* := \frac{\cos\alpha}{\tilde{q}} \in (0, L_{\max})$. Then $\alpha_{L^*} = \arcsin(\tilde{q} L^*) = \arcsin(\cos\alpha) = \frac{\pi}{2} - \alpha \in (\pi/4, \pi/2)$, so $\theta(s) = \arcsin(\tilde{q}(L^* - s)) \in [0, \frac{\pi}{2} - \alpha]$ and $\bar{z}_{\mathrm{cvx}} \in C^\infty([0, L^*])$ with strictly positive curvature $\kappa_{\mathrm{cvx}}(s) = \frac{\tilde{q}}{\cos\theta(s)} \in [\tilde{q}, \frac{\tilde{q}}{\sin\alpha}]$. Denote its endpoint by $p_{\mathrm{end}} := \bar{z}_{\mathrm{cvx}}(L^*) = (x_{\mathrm{end}}, y_{\mathrm{end}})$, where
$$x_{\mathrm{end}} = -\frac{\cos^2\alpha}{2\tilde{q}} < 0, \qquad y_{\mathrm{end}} = \frac{\frac{\pi}{2} - \alpha + \sin\alpha\cos\alpha}{2\tilde{q}} > 0,$$
and set the orthonormal chord basis $e_c := p_{\mathrm{end}}/\|p_{\mathrm{end}}\|_2$ ($e_{c,1} < 0$, $e_{c,2} > 0$) and $n_c := (y_{\mathrm{end}}, -x_{\mathrm{end}})/\|p_{\mathrm{end}}\|_2$ ($n_{c,1} > 0$, $n_{c,2} > 0$). Define the compact convex set, closed proper convex potential, and Moreau envelope:
$$K_* := \operatorname{conv}\!\big(\bar{z}_{\mathrm{cvx}}([0, L^*])\big), \qquad \psi_*(v) := \frac{\tilde{q}}{2}(L^*)^2 + v_1 + \iota_{K_*}(v), \qquad f_*(x) := \inf_{v \in K_*}\left\{\psi_*(v) + \frac{1}{2}\|x - v\|_2^2\right\}.$$

**Verification that $f_* \in \mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R}^2)$ via Lemma L1.**
1. *Exact boundary and normal cones of $K_*$*:
   - Along $\bar{z}_{\mathrm{cvx}}([0, L^*])$, $\langle T_{\mathrm{cvx}}(s), e_c \rangle = -\sin\theta(s) e_{c,1} + \cos\theta(s) e_{c,2} > 0$ on $[0, L^*]$, so $s \mapsto x_c(s) := \langle \bar{z}_{\mathrm{cvx}}(s), e_c \rangle$ is a smooth diffeomorphism from $[0, L^*]$ onto $[0, \|p_{\mathrm{end}}\|_2]$. Meanwhile $g_c(s) := \langle \bar{z}_{\mathrm{cvx}}(s), n_c \rangle$ satisfies $g_c(0) = g_c(L^*) = 0$ and
     $$g_c''(s) = \kappa_{\mathrm{cvx}}(s)\langle N_{\mathrm{cvx}}(s), n_c \rangle = \kappa_{\mathrm{cvx}}(s)\big(\cos\theta(s)\, n_{c,1} + \sin\theta(s)\, n_{c,2}\big) > 0 \qquad \forall\, s \in [0, L^*],$$
     so $g_c(s) < 0$ for all $s \in (0, L^*)$, and the chord-coordinate graph $y_c = \zeta(x_c) := g_c(x_c^{-1}(x_c))$ satisfies $\zeta''(x_c) = \frac{g_c''(s) x_c'(s) - g_c'(s) x_c''(s)}{x_c'(s)^3} = \frac{\kappa_{\mathrm{cvx}}(s)}{x_c'(s)^3} > 0$ identically (since $\det[T_{\mathrm{cvx}}; N_{\mathrm{cvx}}]\det[e_c, n_c] = (-1)(-1) = 1$). Moreover, for each fixed $u \in [0, L^*]$, $\sigma_u(s) := \langle \bar{z}_{\mathrm{cvx}}(s) - \bar{z}_{\mathrm{cvx}}(u), N_{\mathrm{cvx}}(u) \rangle$ satisfies $\sigma_u(u) = 0$ and $\sigma_u'(s) = \sin(\theta(u) - \theta(s))$ ($< 0$ for $s < u$, $> 0$ for $s > u$), so $\sigma_u(s) > 0$ for all $s \neq u$.
   - Writing $\bar{z}_{\mathrm{cvx}}([0, L^*])$ as a strictly convex $C^\infty$ graph $y_c = \zeta(x_c) \le 0$ over $x_c \in [0, \|p_{\mathrm{end}}\|_2]$ in chord coordinates $(x_c, y_c) = (\langle v, e_c \rangle, \langle v, n_c \rangle)$ (exactly as in **Lemma L4 Sec. 0.3**), we obtain $K_* = \{v \in \mathbb{R}^2 : \langle v, n_c \rangle \le 0,\; \langle v - \bar{z}_{\mathrm{cvx}}(u), N_{\mathrm{cvx}}(u) \rangle \ge 0 \;\forall\, u \in [0, L^*]\} \subset \{v \in \mathbb{R}^2 : -\frac{\tilde{q}}{2}(L^*)^2 \le v_1 \le 0,\; v_2 \ge 0\}$. Slater's condition holds on $\operatorname{int}(K_*)$, yielding the exact outward normal cones: $\mathcal{N}_{K_*}(v) = \{0\}$ on $\operatorname{int}(K_*)$, $\mathbb{R}_{\ge 0}(-N_{\mathrm{cvx}}(u))$ at $\bar{z}_{\mathrm{cvx}}(u)$ ($u \in (0, L^*)$), $\mathbb{R}_{\ge 0} n_c$ on $(0, p_{\mathrm{end}})$, $\operatorname{cone}\{-N_{\mathrm{cvx}}(0), n_c\}$ at $0$, and $\operatorname{cone}\{-N_{\mathrm{cvx}}(L^*), n_c\}$ at $p_{\mathrm{end}}$.
2. *Zero infimum*: Since $v_1 \ge -\frac{\tilde{q}}{2}(L^*)^2$ on $K_*$ with equality at $v = p_{\mathrm{end}}$, $\psi_*(v) \ge 0$ on $K_*$ and $\psi_*(p_{\mathrm{end}}) = 0$, so $\inf \psi_* = 0$.
3. *Global $\tilde{q}$-PL inequality $\|g\|_2^2 \ge 2\tilde{q}\psi_*(v)$ for all $v \in K_*$ and $g \in \partial \psi_*(v) = e_1 + \mathcal{N}_{K_*}(v)$*:
   Note that $v_1 \le 0$ on $K_*$ implies $2\tilde{q}\psi_*(v) = (\tilde{q} L^*)^2 + 2\tilde{q} v_1 \le \cos^2\alpha < 1 = \|e_1\|_2^2$. Checking all five strata:
   - $v \in \operatorname{int}(K_*)$: $g = e_1$, so $\|g\|_2^2 = 1 > \cos^2\alpha \ge 2\tilde{q}\psi_*(v)$.
   - $v = \bar{z}_{\mathrm{cvx}}(u)$ ($u \in (0, L^*)$): $g = e_1 - a N_{\mathrm{cvx}}(u)$ ($a \ge 0$). Projecting onto the unit vector $-T_{\mathrm{cvx}}(u) \perp N_{\mathrm{cvx}}(u)$ gives
     $$\|g\|_2 \ge \langle g, -T_{\mathrm{cvx}}(u) \rangle = \sin\theta(u) = \tilde{q}(L^* - u) = \sqrt{2\tilde{q}\psi_*(\bar{z}_{\mathrm{cvx}}(u))}.$$
   - $v \in (0, p_{\mathrm{end}})$: $g = e_1 + b n_c$ ($b \ge 0$). Since $\langle e_1, n_c \rangle = n_{c,1} > 0$, $\|g\|_2^2 = 1 + 2b n_{c,1} + b^2 \ge 1 > 2\tilde{q}\psi_*(v)$.
   - $v = p_{\mathrm{end}}$: $\psi_*(p_{\mathrm{end}}) = 0 \le \|g\|_2^2/(2\tilde{q})$ trivially.
   - $v = 0$: $g = e_1 - a N_{\mathrm{cvx}}(0) + b n_c$ ($a, b \ge 0$). Since $\langle n_c, -T_{\mathrm{cvx}}(0) \rangle = \frac{\langle p_{\mathrm{end}}, N_{\mathrm{cvx}}(0) \rangle}{\|p_{\mathrm{end}}\|_2} = \frac{\sigma_0(L^*)}{\|p_{\mathrm{end}}\|_2} > 0$, projecting onto $-T_{\mathrm{cvx}}(0)$ yields
     $$\|g\|_2 \ge \langle g, -T_{\mathrm{cvx}}(0) \rangle = \tilde{q} L^* + b\,\frac{\sigma_0(L^*)}{\|p_{\mathrm{end}}\|_2} \ge \tilde{q} L^* = \sqrt{2\tilde{q}\psi_*(0)}.$$
   By **Lemma L1 Part (1)** (convex subclass), $f_* \in \mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R}^2)$ globally.

**Evaluation at $x_0 = e_1$ and exact quadratic lower bound for ALL $\gamma \in [1, 2)$.**
Because $0 \in \mathcal{N}_{K_*}(0)$, we have $e_1 \in \partial \psi_*(0)$, so $v = 0$ uniquely minimizes $v \mapsto \psi_*(v) + \frac{1}{2}\|e_1 - v\|_2^2$ on $K_*$, giving
$$f_*(e_1) = \frac{1}{2} + \frac{\tilde{q}}{2}(L^*)^2 = \frac{1}{2} + \frac{\cos^2\alpha}{2\tilde{q}}, \qquad \nabla f_*(e_1) = e_1.$$
Let $s_* := L^* - \frac{\sin\alpha}{\tilde{q}} = \frac{\cos\alpha - \sin\alpha}{\tilde{q}} \in (0, L^*)$ be the unique point with $\theta(s_*) = \alpha$, and set $v_* := \bar{z}_{\mathrm{cvx}}(s_*) \in \partial K_*$, $T_* := T_{\mathrm{cvx}}(s_*) = (-\sin\alpha, \cos\alpha)$, $N_* := N_{\mathrm{cvx}}(s_*) = (\cos\alpha, \sin\alpha)$. Direct evaluation using $\alpha_{L^*} = \frac{\pi}{2} - \alpha$ and (1.1) yields the exact saddle coordinates:
$$v_{*,1} = \frac{\sin^2\alpha - \cos^2\alpha}{2\tilde{q}} = -\frac{\cos(2\alpha)}{2\tilde{q}} = -\big(\gamma_{\mathrm{CVX}}^*(q) - 1\big), \qquad v_{*,2} = \frac{\frac{\pi}{2} - 2\alpha}{2\tilde{q}} = \frac{\frac{\pi}{4} - \alpha}{\tilde{q}} = \tan\alpha. \tag{1.5}$$
For any $\gamma \in [1, 2)$, set $x_1(\gamma) := e_1 - \gamma e_1 = (1 - \gamma)e_1$ and $Q_\gamma(v) := \frac{\tilde{q}}{2}(L^*)^2 + v_1 + \frac{1}{2}\|v - x_1(\gamma)\|_2^2$, so $f_*(x_1(\gamma)) = \min_{v \in K_*} Q_\gamma(v)$. At $\gamma_* := \gamma_{\mathrm{CVX}}^*(q)$, (1.5) gives
$$\nabla Q_{\gamma_*}(v_*) = e_1 + v_* - (1 - \gamma_*)e_1 = \big(v_{*,1} + \gamma_*,\, v_{*,2}\big) = (1, \tan\alpha) = \sec\alpha\, N_*,$$
$$Q_{\gamma_*}(v_*) = \frac{\tilde{q}}{2}(L^* - s_*)^2 + \frac{1}{2}\big(0^2 + \tan^2\alpha\big) = \frac{\sin^2\alpha}{2\tilde{q}} + \frac{\tan^2\alpha}{2} = \tan^2\alpha \cdot f_*(e_1).$$
Now let $v \in K_*$ be arbitrary and write $v - v_* = \tau T_* + \sigma N_*$, where $\sigma := \langle v - v_*, N_* \rangle \ge 0$ (since $v \in K_*$). Then $v_1 - v_{*,1} = -\tau\sin\alpha + \sigma\cos\alpha$ and $\|v - v_*\|_2^2 = \tau^2 + \sigma^2$. Because $v_{*,1} + \gamma_* - 1 = 0$, the exact quadratic expansion of $Q_\gamma(v)$ around $v_*$ is
$$\begin{aligned}
Q_\gamma(v) &= Q_{\gamma_*}(v) + (\gamma - \gamma_*)(v_1 - v_{*,1}) + \frac{1}{2}(\gamma - \gamma_*)^2 \\
&= Q_{\gamma_*}(v_*) + \sigma\sec\alpha + \frac{1}{2}(\tau^2 + \sigma^2) + (\gamma - \gamma_*)(-\tau\sin\alpha + \sigma\cos\alpha) + \frac{1}{2}(\gamma - \gamma_*)^2 \\
&= Q_{\gamma_*}(v_*) + \frac{1}{2}\big(\tau - (\gamma - \gamma_*)\sin\alpha\big)^2 + \frac{1}{2}(\gamma - \gamma_*)^2\cos^2\alpha + \frac{1}{2}\sigma^2 + \sigma\cos\alpha\big(\sec^2\alpha + \gamma - \gamma_*\big).
\end{aligned}$$
For EVERY $\gamma \in [1, 2)$ (including $\gamma \in [2 - q, 2)$), we have $\sec^2\alpha = 1 + \tan^2\alpha > 1$, $\gamma \ge 1$, and $\gamma_* < 2 - q < 2$ by (1.2), whence $\sec^2\alpha + \gamma - \gamma_* > 1 + 1 - 2 = 0$. Since $\sigma \ge 0$ and $\cos\alpha > 0$, every remaining term is nonnegative, yielding for all $v \in K_*$:
$$Q_\gamma(v) \ge \tan^2\alpha \cdot f_*(e_1) + \frac{1}{2}\cos^2\alpha\,(\gamma - \gamma_*)^2.$$
Taking $\min_{v \in K_*}$ and dividing by $f_*(e_1) = \frac{1}{2}\big(1 + \frac{\cos^2\alpha}{\tilde{q}}\big)$ gives the **exact global quadratic lower bound** for all $\gamma \in [1, 2)$ (and for all $d \ge 2$ by embedding $f_*(x_1, x_2) + \frac{1}{2}\sum_{j=3}^d x_j^2 \in \mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R}^d)$):
$$\rho_{\mathrm{PL}}^{\mathrm{cvx}}(\gamma, q) \ge \frac{f_*(x_1(\gamma))}{f_*(e_1)} \ge \tan^2\alpha + \frac{\cos^2\alpha}{1 + \frac{\cos^2\alpha}{\tilde{q}}}(\gamma - \gamma_{\mathrm{CVX}}^*(q))^2 \ge \tan^2\alpha \qquad \forall\, \gamma \in [1, 2), \tag{1.6}$$
with strict inequality for every $\gamma \in [1, 2) \setminus \{\gamma_{\mathrm{CVX}}^*(q)\}$.

Finally, for $\gamma \in (0, 1]$, the 1D convex quadratic $f_q(x) := \frac{q}{2} x_1^2 \in \mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R}^d)$ attains at $x_0 = e_1$:
$$\rho_{\mathrm{PL}}^{\mathrm{cvx}}(\gamma, q) \ge (1 - \gamma q)^2 \ge (1 - q)^2 > \tan^2\alpha \qquad \forall\, \gamma \in (0, 1], \tag{1.7}$$
where the last strict inequality holds by (1.2) ($\tan\alpha < 1 - q$). Together, (1.6) and (1.7) establish $\rho_{\mathrm{PL}}^{\mathrm{cvx}}(\gamma, q) \ge \tan^2\alpha$ for **all** $\gamma \in (0, 2)$ with strict inequality for every $\gamma \neq \gamma_{\mathrm{CVX}}^*(q)$.

---

### 1.3. Global All-Dimension Upper Bound at $\gamma = \gamma_{\mathrm{CVX}}^*(q)$ Across All $L \in [0, L_{\max}]$

Fix $\gamma = \gamma_* := \gamma_{\mathrm{CVX}}^*(q) \in (1, 2 - q)$, $d \ge 1$, $f \in \mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R}^d)$, and $x_0 \in \mathbb{R}^d$ with $f(x_0) > 0$. By **Lemma L1 Part (2)**, normalizing to $x_0 = e_1$, $\nabla f(e_1) = e_1$, $x_1 = (1 - \gamma_*)e_1$, and $f(e_1) = f_0(L) = \frac{1}{2} + \frac{\tilde{q}}{2} L^2$ with $L \in [0, L_{\max}]$, there exists a $1$-Lipschitz planar curve $w : [0, L] \to \mathbb{R} \times [0, +\infty)$ with $w(0) = (0, 0)$ satisfying the half-space obstacle $w_1(s) \le \bar{x}_{\mathrm{cvx}}(s) = -\tilde{q} L s + \frac{\tilde{q}}{2} s^2$ and
$$f(x_1) \le \frac{\tilde{q}}{2}(L - s)^2 + \frac{1}{2}\|w(s) - x_1\|_2^2 \qquad \forall\, s \in [0, L]. \tag{1.8}$$
Define $E_{\mathrm{arc}}(L, s) := \frac{\tilde{q}}{2}(L - s)^2 + \frac{1}{2}\|\bar{z}_{\mathrm{cvx}}(s) - x_1\|_2^2$.
- **Edge case $L = 0$**: By L1 Part (2) and (1.4), $f(x_1)/f(x_0) \le (\gamma_* - 1)^2 = E_{\mathrm{arc}}(0, 0)/f_0(0) < \tan^2\alpha$.
- **Main case $L \in (0, L_{\max}]$**: Parameterize $\tilde{q} L = \sin u$ with $u := \alpha_L \in (0, \pi/2]$ (so $L = \frac{\sin u}{\tilde{q}}$), and evaluate (1.8) at the explicit test parameter
  $$s_F(L) := (1 - t) L \in (0, L), \qquad t := \tan\alpha \in (0, 1).$$
  Then $\sin\theta(s_F) = \tilde{q}(L - s_F) = t\sin u \in (0, t] \subset (0, 1)$. Because $t = \tan\alpha \in (0, 1)$, we have $0 < t\sin u < \sin u \le 1$, so the contact angle $\theta := \theta(s_F) = \arcsin(t\sin u)$ satisfies
  $$\theta = \theta(s_F) \in \big(0, \arcsin(t)\big] \subset \left(0, \frac{\pi}{2}\right), \qquad 0 < \theta < u, \qquad \cos\theta = \sqrt{1 - t^2\sin^2 u} \ge \sqrt{1 - t^2} > 0.$$

We prove the upper bound $f(x_1)/f_0(L) \le t^2 = \tan^2\alpha$ in two self-contained steps.

#### Step A: Exact Algebraic Bound $E_{\mathrm{arc}}(L, s_F) \le t^2 f_0(L)$ and Positivity $\chi_{\mathrm{cvx}}(s_F) > 0$
Write $E_{\mathrm{arc}}(L, s_F) = \frac{\sin^2\theta}{2\tilde{q}} + \frac{1}{2}\big(X(u)^2 + Y(u)^2\big)$, where
$$X(u) := \bar{x}_{\mathrm{cvx}}(s_F) + \gamma_* - 1 = \frac{\sin^2\theta - \sin^2 u + \cos(2\alpha)}{2\tilde{q}} = \frac{1 - t^2}{2\tilde{q}}\left(\frac{1}{1 + t^2} - \sin^2 u\right) = \frac{\cos^2 u - t^2\cos^2\theta}{2\tilde{q}(1 + t^2)}, \tag{1.9}$$
$$Y(u) := \bar{y}_{\mathrm{cvx}}(s_F) = \frac{(u + \sin u\cos u) - (\theta + \sin\theta\cos\theta)}{2\tilde{q}}.$$
(Here we used $\cos(2\alpha) = \frac{1 - t^2}{1 + t^2}$, $\sin^2\theta = t^2\sin^2 u$, and $\cos^2 u - t^2\cos^2\theta = (1 - \sin^2 u) - t^2(1 - t^2\sin^2 u) = (1 - t^2)(1 - (1 + t^2)\sin^2 u)$.)
Since $t^2 f_0(L) = \frac{t^2}{2} + \frac{t^2\sin^2 u}{2\tilde{q}} = \frac{t^2}{2} + \frac{\sin^2\theta}{2\tilde{q}}$, the potential term cancels identically:
$$D(u) := E_{\mathrm{arc}}(L, s_F) - t^2 f_0(L) = \frac{1}{2}\big(X(u)^2 + Y(u)^2 - t^2\big). \tag{1.10}$$
At $u_* := \frac{\pi}{2} - \alpha \in (\pi/4, \pi/2)$ (where $L = L^*$), $\sin u_* = \cos\alpha = (1 + t^2)^{-1/2}$ gives $X(u_*) = 0$, $\theta(u_*) = \alpha$, and $Y(u_*) = t$, hence $D(u_*) = 0$.

Differentiating on $(0, \pi/2)$ using $\frac{d\theta}{du} = \frac{t\cos u}{\cos\theta}$ gives $X'(u) = -\frac{1 - t^2}{\tilde{q}}\sin u\cos u$ and $Y'(u) = \frac{\cos u(\cos u - t\cos\theta)}{\tilde{q}}$. Substituting $X(u) = \frac{(\cos u - t\cos\theta)(\cos u + t\cos\theta)}{2\tilde{q}(1 + t^2)}$ factors $D'(u) = X(u)X'(u) + Y(u)Y'(u)$ identically as
$$D'(u) = \frac{\cos u(\cos u - t\cos\theta)}{\tilde{q}}\, W(u), \qquad W(u) := Y(u) - \frac{1 - t^2}{2\tilde{q}(1 + t^2)}\big(\sin u\cos u + \sin\theta\cos\theta\big).$$
Check the signs of the two factors on $(0, \pi/2)$:
1. Since $\cos u + t\cos\theta > 0$ on $(0, \pi/2)$, $\cos u - t\cos\theta$ has the exact sign of $\cos^2 u - t^2\cos^2\theta = (1 - t^4)(\cos^2\alpha - \sin^2 u)$: strictly positive on $(0, u_*)$, zero at $u = u_*$, and strictly negative on $(u_*, \pi/2)$.
2. For $W(u)$, note $W(0) = 0$ and
   $$2\tilde{q}\, W(u) = (u - \theta) + \frac{2 t^2}{1 + t^2}\sin u\cos u - \frac{2}{1 + t^2}\sin\theta\cos\theta.$$
   Differentiating w.r.t. $u \in (0, \pi/2)$ gives
   $$2\tilde{q}\, W'(u) = \frac{A\cos\theta + B}{(1 + t^2)\cos\theta}, \qquad A := (1 - t^2) + 4 t^2\cos^2 u > 0, \quad B := -t\cos u\big(3(1 - t^2) + 4 t^2\cos^2 u\big) < 0.$$
   Setting $p := 1 - t^2 > 0$ and $q_0 := t^2\cos^2 u > 0$, we have $\cos^2\theta = 1 - t^2(1 - \cos^2 u) = p + q_0$, $A = p + 4q_0$, and $B^2 = q_0(3p + 4q_0)^2$. By the exact polynomial identity
   $$A^2\cos^2\theta - B^2 = (p + 4q_0)^2(p + q_0) - q_0(3p + 4q_0)^2 \equiv p^3 = (1 - t^2)^3 > 0,$$
   it follows that $A\cos\theta > |B| = -B$, hence $W'(u) > 0$ for all $u \in (0, \pi/2)$. By the Mean Value Theorem, $W(u) > W(0) = 0$ for all $u \in (0, \pi/2]$ (extending to $u = \pi/2$ by continuity).

Consequently, $D'(u) > 0$ on $(0, u_*)$ and $D'(u) < 0$ on $(u_*, \pi/2)$, so $D(u) \le D(u_*) = 0$ for all $u \in (0, \pi/2]$ (with equality iff $u = u_*$, i.e., $L = L^*$). Thus $E_{\mathrm{arc}}(L, s_F) \le t^2 f_0(L)$ for every $L \in (0, L_{\max}]$.

Moreover, substituting the strict inequality $2\tilde{q}\, Y(u) > \frac{1 - t^2}{1 + t^2}(\sin u\cos u + \sin\theta\cos\theta)$ (which is $W(u) > 0$) and $\sin\theta = t\sin u > 0$ into $2\tilde{q}\,\chi_{\mathrm{cvx}}(s_F) = 2\tilde{q}\, X(u)\cos\theta + 2\tilde{q}\, Y(u)\sin\theta$ yields, for every $u \in (0, \pi/2]$ (including $u = \pi/2$, where $\cos u = 0$):
$$\begin{aligned}
2\tilde{q}\,\chi_{\mathrm{cvx}}(s_F) &> (1 - t^2)\left(\frac{1}{1 + t^2} - \sin^2 u\right)\cos\theta + \frac{1 - t^2}{1 + t^2}\big(\sin u\cos u + \sin\theta\cos\theta\big)\sin\theta \\
&= \frac{1 - t^2}{1 + t^2}\cos u\big(\cos u\cos\theta + t\sin^2 u\big) \ge 0.
\end{aligned} \tag{1.11}$$
Thus $\chi_{\mathrm{cvx}}(s_F) > 0$ strictly for all $L \in (0, L_{\max}]$. By the Frenet ODE $p_{\mathrm{cvx}}' = 1 + \kappa_{\mathrm{cvx}}\chi_{\mathrm{cvx}}$, $\chi_{\mathrm{cvx}}' = -\kappa_{\mathrm{cvx}} p_{\mathrm{cvx}}$ with $p_{\mathrm{cvx}}(0) = -(\gamma_* - 1)\sin u < 0$ and $\chi_{\mathrm{cvx}}(0) = (\gamma_* - 1)\cos u \ge 0$, $\chi_{\mathrm{cvx}}$ has at most one root $u_d \in (0, L]$ and is strictly negative on $(u_d, L]$ whenever $u_d$ exists (at the first root $u_d$, $p_{\mathrm{cvx}}(u_d) > 0$ gives $\bar{x}_{\mathrm{cvx}}(u_d) + \gamma_* - 1 = p_{\mathrm{cvx}}(u_d) T_{\mathrm{cvx},x}(u_d) < 0$ for $u_d < L$, whence $\bar{x}_{\mathrm{cvx}} + \gamma_* - 1 < 0$, $T_{\mathrm{cvx},x} \le 0$, $\bar{y}_{\mathrm{cvx}} > 0$, $T_{\mathrm{cvx},y} > 0$ give $p_{\mathrm{cvx}} > 0$ and $\chi_{\mathrm{cvx}}' < 0$ on $(u_d, L]$). Because $\chi_{\mathrm{cvx}}(s_F) > 0$, no root $u_d \le s_F$ can exist, so
$$\chi_{\mathrm{cvx}}(s) > 0 \qquad \forall\, s \in (0, s_F]. \tag{1.12}$$

#### Step B: Self-Contained Convex Eikonal / Involute Bound $\|w(s_F) - x_1\|_2 \le \|\bar{z}_{\mathrm{cvx}}(s_F) - x_1\|_2$
We prove that any $1$-Lipschitz curve $w = (w_1, w_2) : [0, L] \to \mathbb{R} \times [0, +\infty)$ with $w(0) = (0, 0)$ and $w_1(s) \le \bar{x}_{\mathrm{cvx}}(s)$ satisfies $\|w(s_F) - x_1\|_2 \le \|\bar{z}_{\mathrm{cvx}}(s_F) - x_1\|_2$:
1. *Cartesian IBP bound $w_2(t) \le \bar{y}_{\mathrm{cvx}}(t)$*: For a.e. $s \in (0, L)$, $(w_1')^2 + (w_2')^2 \le 1$; concavity of $r \mapsto \sqrt{1 - r^2}$ on $[-1, 1]$ linearized at $r_0 = \bar{x}_{\mathrm{cvx}}'(s) = -\sin\theta(s) \in (-1, 0)$ gives
   $$w_2'(s) \le \sqrt{1 - w_1'(s)^2} \le \cos\theta(s) + \tan\theta(s)\big(w_1'(s) - \bar{x}_{\mathrm{cvx}}'(s)\big) \qquad \text{a.e. } s \in (0, L).$$
   Fix $t \in (0, s_F]$ and $\delta \in (0, t)$. Integrating by parts on $[\delta, t]$ and using $\frac{d}{ds}\tan\theta(s) = -\frac{\tilde{q}}{\cos^3\theta(s)} < 0$ together with $w_1(s) - \bar{x}_{\mathrm{cvx}}(s) \le 0$ gives
   $$w_2(t) - w_2(\delta) \le \bar{y}_{\mathrm{cvx}}(t) - \bar{y}_{\mathrm{cvx}}(\delta) + \tan\theta(t)\big(w_1(t) - \bar{x}_{\mathrm{cvx}}(t)\big) - \tan\theta(\delta)\big(w_1(\delta) - \bar{x}_{\mathrm{cvx}}(\delta)\big).$$
   As $\delta \to 0^+$: if $L < L_{\max}$, $\tan\theta(0) < \infty$ and $w_1(\delta) - \bar{x}_{\mathrm{cvx}}(\delta) \to 0$; if $L = L_{\max}$ ($\tilde{q} L = 1$), $1$-Lipschitzness gives $w_1(\delta) \ge -\delta$ while $\bar{x}_{\mathrm{cvx}}(\delta) = -\delta + \frac{\tilde{q}}{2}\delta^2$, so $0 \le \bar{x}_{\mathrm{cvx}}(\delta) - w_1(\delta) \le \frac{\tilde{q}}{2}\delta^2$, whereas $\cos\theta(\delta) = \sqrt{2\tilde{q}\delta - \tilde{q}^2\delta^2} \ge \sqrt{\tilde{q}\delta}$ for small $\delta$, yielding $0 \le -\tan\theta(\delta)(w_1(\delta) - \bar{x}_{\mathrm{cvx}}(\delta)) \le \frac{\sqrt{\tilde{q}}}{2}\delta^{3/2} \to 0$. Letting $\delta \to 0^+$ yields $w_2(t) \le \bar{y}_{\mathrm{cvx}}(t) + \tan\theta(t)(w_1(t) - \bar{x}_{\mathrm{cvx}}(t)) \le \bar{y}_{\mathrm{cvx}}(t)$ for all $t \in [0, s_F]$.
2. *Convex involute foliation and arrival-time bound*: Let $\Gamma : [0, \bar{y}_{\mathrm{cvx}}(s_F)] \to [\bar{x}_{\mathrm{cvx}}(s_F), 0]$ be the continuous decreasing graph $\Gamma(\bar{y}_{\mathrm{cvx}}(s)) = \bar{x}_{\mathrm{cvx}}(s)$, extended linearly for $y > \bar{y}_{\mathrm{cvx}}(s_F)$ via $\Gamma_{\mathrm{ext}}(y) := \bar{x}_{\mathrm{cvx}}(s_F) - \tan\theta(s_F)(y - \bar{y}_{\mathrm{cvx}}(s_F))$, and define $\Omega^{\mathrm{cvx}} := \{(x, y) \in \mathbb{R} \times [0, \infty) : x \le \Gamma_{\mathrm{ext}}(y)\}$. For every $t \in [0, s_F]$, $0 \le w_2(t) \le \bar{y}_{\mathrm{cvx}}(t) \le \bar{y}_{\mathrm{cvx}}(s_F)$ gives a unique $u \in [0, t]$ with $\bar{y}_{\mathrm{cvx}}(u) = w_2(t)$, and monotonicity of $\bar{x}_{\mathrm{cvx}}$ yields $w_1(t) \le \bar{x}_{\mathrm{cvx}}(t) \le \bar{x}_{\mathrm{cvx}}(u) = \Gamma(w_2(t))$, so $w(t) \in \Omega^{\mathrm{cvx}}$.

   Define $\Omega_I^{\mathrm{cvx}} := \{\lambda(\cos\phi, \sin\phi) : \lambda \ge 0,\; \phi \in [\frac{\pi}{2} + \alpha_L, \pi]\}$ (the negative $x$-axis when $L = L_{\max}$) and $\Omega_{II}^{\mathrm{cvx}} := \{\Phi_{\mathrm{cvx}}(u, \lambda) := \bar{z}_{\mathrm{cvx}}(u) + \lambda T_{\mathrm{cvx}}(u) : u \in [0, s_F],\; \lambda \ge 0\}$. For each fixed $y > 0$, the ray $R_u = \{\Phi_{\mathrm{cvx}}(u, \lambda) : \lambda \ge 0\}$ ($u \in (0, u_{\max}(y)]$, where $u_{\max}(y) := \min(s_F, \bar{y}_{\mathrm{cvx}}^{-1}(y))$ if $y \le \bar{y}_{\mathrm{cvx}}(s_F)$ and $s_F$ otherwise) intersects $\{Y = y\}$ at $X_y(u) := \bar{x}_{\mathrm{cvx}}(u) - \tan\theta(u)(y - \bar{y}_{\mathrm{cvx}}(u))$, with derivative
   $$X_y'(u) = -\sin\theta(u) + \frac{\tilde{q}}{\cos^3\theta(u)}\big(y - \bar{y}_{\mathrm{cvx}}(u)\big) + \sin\theta(u) = \frac{\tilde{q}}{\cos^3\theta(u)}\big(y - \bar{y}_{\mathrm{cvx}}(u)\big) > 0$$
   for all $u \in (0, u_{\max}(y))$, rising strictly from $-y\tan\alpha_L$ ($-\infty$ if $L = L_{\max}$) to $\Gamma_{\mathrm{ext}}(y)$. Moreover, $\det[\partial_u\Phi_{\mathrm{cvx}}, \partial_\lambda\Phi_{\mathrm{cvx}}] = \lambda\kappa_{\mathrm{cvx}}(u)\det[N_{\mathrm{cvx}}(u), T_{\mathrm{cvx}}(u)] = \lambda\kappa_{\mathrm{cvx}}(u) > 0$. Hence $\Omega^{\mathrm{cvx}} = \Omega_I^{\mathrm{cvx}} \cup \Omega_{II}^{\mathrm{cvx}}$, with $(u, \lambda) \in (0, s_F) \times (0, \infty)$ uniquely and smoothly determined on $\operatorname{int}(\Omega_{II}^{\mathrm{cvx}})$. Defining $T_{\mathrm{arr}}(p) := \|p\|_2$ on $\Omega_I^{\mathrm{cvx}}$ and $T_{\mathrm{arr}}(\Phi_{\mathrm{cvx}}(u, \lambda)) := u + \lambda$ on $\Omega_{II}^{\mathrm{cvx}}$ yields a continuous function on $\Omega^{\mathrm{cvx}}$ whose even reflection $\widetilde{T}_{\mathrm{arr}}(x, y) := T_{\mathrm{arr}}(x, |y|)$ is $C^1$ on the open set $\widetilde{\Omega}^\circ := \{(x, y) : x < \Gamma_{\mathrm{ext}}(|y|)\}$ with $\nabla T_{\mathrm{arr}}(\Phi_{\mathrm{cvx}}(u, \lambda)) = T_{\mathrm{cvx}}(u)$ (matching $p/\|p\|_2$ across the ray seam $x = -y\tan\alpha_L$ when $L < L_{\max}$, and matching $(-1, 0)$ across $\{x < 0, y = 0\}$ when $L = L_{\max}$ since $y \to 0^+$ forces $\bar{y}_{\mathrm{cvx}}(u) \le y \to 0$, hence $u \to 0^+$, $\lambda \to -x_0$, and $T_{\mathrm{cvx}}(u) \to (-1, 0)$), so $\|\nabla \widetilde{T}_{\mathrm{arr}}\|_2 \equiv 1$ on $\widetilde{\Omega}^\circ$.

   For every $\varepsilon > 0$, $w_\varepsilon(t) := w(t) - \varepsilon e_1$ is $1$-Lipschitz and stays inside a compact subset of $\widetilde{\Omega}^\circ$, so $\widetilde{T}_{\mathrm{arr}}(w_\varepsilon(s_F)) \le \widetilde{T}_{\mathrm{arr}}(-\varepsilon e_1) + s_F = \varepsilon + s_F$; letting $\varepsilon \to 0^+$ gives $T_{\mathrm{arr}}(w(s_F)) \le s_F$. Thus $w(s_F)$ lies in the compact set
   $$S^{\mathrm{cvx}}(s_F) := \big\{p = (x, y) \in \Omega^{\mathrm{cvx}} : T_{\mathrm{arr}}(p) \le s_F,\; x \le \bar{x}_{\mathrm{cvx}}(s_F)\big\}$$
   (compact since $\|p\|_2 \le T_{\mathrm{arr}}(p) \le s_F$).
3. *Boundary maximization on $S^{\mathrm{cvx}}(s_F)$*: Every $p = (x, y) \in S^{\mathrm{cvx}}(s_F)$ satisfies $0 \le y \le \bar{y}_{\mathrm{cvx}}(s_F)$: on $\Omega_I^{\mathrm{cvx}}$, $y \le s_F\cos\alpha_L < \int_0^{s_F} \cos\theta(r)\,dr = \bar{y}_{\mathrm{cvx}}(s_F)$, and on $\Omega_{II}^{\mathrm{cvx}}$ with $u + \lambda \le s_F$, $y = \bar{y}_{\mathrm{cvx}}(u) + \lambda\cos\theta(u) \le \bar{y}_{\mathrm{cvx}}(u) + \int_u^{s_F} \cos\theta(r)\,dr = \bar{y}_{\mathrm{cvx}}(s_F)$ because $\cos\theta$ is strictly increasing. Since $\Gamma_{\mathrm{ext}}(y) = \Gamma(y) \ge \bar{x}_{\mathrm{cvx}}(s_F)$ for $y \in [0, \bar{y}_{\mathrm{cvx}}(s_F)]$, any $p \in S^{\mathrm{cvx}}(s_F)$ with $y > 0$, $x < \bar{x}_{\mathrm{cvx}}(s_F)$, and $T_{\mathrm{arr}}(p) < s_F$ has $y < \bar{y}_{\mathrm{cvx}}(s_F)$ and $x < \Gamma_{\mathrm{ext}}(y)$ and hence lies in $\operatorname{int}(S^{\mathrm{cvx}}(s_F))$. Because $p \mapsto \|p - x_1\|_2^2$ is strictly convex, its maximum on compact $S^{\mathrm{cvx}}(s_F)$ is attained on $\partial S^{\mathrm{cvx}}(s_F)$, which is covered by four arcs:
   - Vertical segment $\{\bar{x}_{\mathrm{cvx}}(s_F)\} \times [0, \bar{y}_{\mathrm{cvx}}(s_F)]$: maximized at $y = \bar{y}_{\mathrm{cvx}}(s_F)$, i.e., $\bar{z}_{\mathrm{cvx}}(s_F)$;
   - Horizontal segment $[-s_F, \bar{x}_{\mathrm{cvx}}(s_F)] \times \{0\}$: maximized at endpoints $(-s_F, 0)$ (which lies on the circular cap at $\phi = \pi$, or equals $p_{\mathrm{inv}}(0)$ when $L = L_{\max}$) or $(\bar{x}_{\mathrm{cvx}}(s_F), 0)$ (on the vertical segment);
   - Circular cap $\{s_F(\cos\phi, \sin\phi) : \phi \in [\frac{\pi}{2} + \alpha_L, \pi]\}$: $\|s_F(\cos\phi, \sin\phi) - (1 - \gamma_*, 0)\|_2^2 = s_F^2 + (\gamma_* - 1)^2 + 2 s_F(\gamma_* - 1)\cos\phi$ is strictly decreasing in $\phi \in [\frac{\pi}{2} + \alpha_L, \pi]$, hence maximized at $\phi = \frac{\pi}{2} + \alpha_L$, i.e., $s_F T_{\mathrm{cvx}}(0) = p_{\mathrm{inv}}(0)$;
   - Involute front $p_{\mathrm{inv}}(u) := \bar{z}_{\mathrm{cvx}}(u) + (s_F - u)T_{\mathrm{cvx}}(u)$ ($u \in [0, s_F]$): differentiating on $(0, s_F]$ using $p_{\mathrm{inv}}'(u) = (s_F - u)\kappa_{\mathrm{cvx}}(u) N_{\mathrm{cvx}}(u) \perp T_{\mathrm{cvx}}(u)$ and (1.12) gives
     $$\frac{d}{du}\|p_{\mathrm{inv}}(u) - x_1\|_2^2 = 2(s_F - u)\kappa_{\mathrm{cvx}}(u)\chi_{\mathrm{cvx}}(u) > 0 \qquad \forall\, u \in (0, s_F),$$
     so $\|p_{\mathrm{inv}}(u) - x_1\|_2^2$ is uniquely maximized at $u = s_F$, i.e., $p_{\mathrm{inv}}(s_F) = \bar{z}_{\mathrm{cvx}}(s_F)$.

Hence $\|w(s_F) - x_1\|_2 \le \|\bar{z}_{\mathrm{cvx}}(s_F) - x_1\|_2$, and substituting into (1.8) with Step A gives
$$\frac{f(x_1)}{f(x_0)} \le \frac{E_{\mathrm{arc}}(L, s_F)}{f_0(L)} \le \tan^2\alpha \qquad \forall\, L \in [0, L_{\max}].$$
Taking the supremum over all $d \ge 1$, $f \in \mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R}^d)$, and $x_0$ with $f(x_0) > 0$ yields $\rho_{\mathrm{PL}}^{\mathrm{cvx}}(\gamma_{\mathrm{CVX}}^*(q), q) \le \tan^2\alpha$. Combined with Section 1.2, we have proved for **all** $q \in (0, 1)$ and **all** $d \ge 2$:
$$\min_{\gamma \in (0, 2)} \rho_{\mathrm{PL}}^{\mathrm{cvx}}(\gamma, q) = \rho_{\mathrm{PL}}^{\mathrm{cvx}}\!\big(\gamma_{\mathrm{CVX}}^*(q), q\big) = \tan^2\alpha = \rho_{\mathrm{CVX}}^*(q),$$
with unique global minimizer $\gamma = \gamma_{\mathrm{CVX}}^*(q)$ (and $\rho_{\mathrm{PL}}^{\mathrm{cvx}}(\gamma_{\mathrm{CVX}}^*(q), q) \le \tan^2\alpha$ for $d = 1$ as well). Furthermore, since $(\gamma_{\mathrm{CVX}}^*(q) - 1)^2 < \tan^2\alpha = \rho_{\mathrm{PL}}^{\mathrm{cvx}}(\gamma_{\mathrm{CVX}}^*(q), q)$ by (1.4) whereas **Lemma L5 Part (2)** proves $\rho_{\mathrm{PL}}^{\mathrm{cvx}}(\gamma, q) = (\gamma - 1)^2$ for all $\gamma \in [\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q), 2 - q)$, it follows immediately that $\gamma_{\mathrm{CVX}}^*(q) < \gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q) < 2 - q$.

---

### 1.4. Exact Ill-Conditioned ($q \to 0^+$) and Well-Conditioned ($q = 1 - \varepsilon \to 1^-$) Asymptotics

1. **As $q \to 0^+$**: Recall $\delta = \frac{\pi}{4} - \alpha \in (0, \pi/4)$ satisfies $0 < \delta = \frac{q}{1 - q}\frac{1 - \tan\delta}{1 + \tan\delta} < \frac{q}{1 - q} \to 0$ and $F(q, \delta) := (1 - q)\delta(1 + \tan\delta) - q(1 - \tan\delta) = 0$. Since $F$ is real-analytic near $(0, 0)$ with $F(0, 0) = 0$ and $\partial_\delta F(0, 0) = 1 \neq 0$, the Analytic Implicit Function Theorem gives a convergent power series $\delta(q) = \sum_{k=1}^\infty d_k q^k$ near $q = 0$. Substituting $\tan\delta = \delta + \frac{1}{3}\delta^3 + O(\delta^5)$ and equating coefficients of $q^1, q^2, q^3, q^4$ yields
   $$\delta(q) = q - q^2 + 3 q^3 - \frac{29}{3} q^4 + O(q^5).$$
   Hence $\tan\delta = q - q^2 + \frac{10}{3} q^3 - \frac{32}{3} q^4 + O(q^5)$,
   $$\tan\alpha = \frac{1 - \tan\delta}{1 + \tan\delta} = 1 - 2q + 4 q^2 - \frac{38}{3} q^3 + O(q^4),$$
   $$\rho_{\mathrm{CVX}}^*(q) = \tan^2\alpha = 1 - 4q + 12 q^2 - \frac{124}{3} q^3 + O(q^4) \qquad (c_{\mathrm{CVX}} = 4),$$
   $$\gamma_{\mathrm{CVX}}^*(q) = 1 + \frac{1 - q}{2q}\sin(2\delta) = 2 - 2q + \frac{10}{3} q^2 - 10 q^3 + O(q^4).$$
2. **As $q = 1 - \varepsilon \to 1^-$ ($\varepsilon \in (0, 1)$)**: Equation (1.1) reads $H(\varepsilon, \alpha) := (1 - \varepsilon)\tan\alpha - \varepsilon(\frac{\pi}{4} - \alpha) = 0$, with global bound $0 < \alpha < \tan\alpha < \frac{\pi}{4}\frac{\varepsilon}{1 - \varepsilon} \to 0$. Since $H$ is real-analytic near $(0, 0)$ with $H(0, 0) = 0$ and $\partial_\alpha H(0, 0) = 1 \neq 0$, $\alpha(\varepsilon)$ is real-analytic near $\varepsilon = 0$. Rewriting (1.1) as $\tan\alpha = \frac{\pi}{4}\varepsilon + \varepsilon(\tan\alpha - \alpha)$ and using $\tan\alpha - \alpha = \tan\alpha - \arctan(\tan\alpha) = \frac{1}{3}\tan^3\alpha - \frac{1}{5}\tan^5\alpha + O(\varepsilon^7)$ gives by direct substitution:
   $$\tan\alpha = \frac{\pi}{4}\varepsilon + \frac{\pi^3}{192}\varepsilon^4 - \frac{\pi^5}{5120}\varepsilon^6 + O(\varepsilon^7),$$
   and squaring yields
   $$\frac{\rho_{\mathrm{CVX}}^*(1 - \varepsilon)}{(\varepsilon/2)^2} = \frac{4\tan^2\alpha}{\varepsilon^2} = \frac{\pi^2}{4} + \frac{\pi^4}{96}\varepsilon^3 - \frac{\pi^6}{2560}\varepsilon^5 + O(\varepsilon^6).$$

---

## Part 2: Universal Nonconvex $q$-PL Speed Limit ($q \to 0^+$), Cusp $8/3$ Limit, and Well-Conditioned $\pi^2/4$ Limit

### 2.1. Unique Root $u^*$ and Zero-Float Rational Brackets on $u^*$ and $c_{\mathrm{NCVX}}$

Define $\phi(u) := \frac{u}{2} - \frac{3}{2u} - 2\arctan u + \frac{\pi}{2} = \frac{u}{2} - \frac{3}{2u} + 2\arctan(1/u) - \frac{\pi}{2}$ on $(0, +\infty)$. Then
$$\phi'(u) = \frac{1}{2} + \frac{3}{2u^2} - \frac{2}{1 + u^2} = \frac{u^4 + 3}{2 u^2(1 + u^2)} > 0 \qquad \forall\, u > 0,$$
with $\lim_{u \to 0^+} \phi(u) = -\infty$ and $\lim_{u \to +\infty} \phi(u) = +\infty$. Thus $\phi$ has a **unique** positive root $u^* > 0$.

Using the alternating Taylor bounds $x - \frac{x^3}{3} < \arctan x < x - \frac{x^3}{3} + \frac{x^5}{5}$ for $x > 0$ and the classical rational bounds $\frac{31415}{10000} < \pi < \frac{22}{7}$, exact rational arithmetic gives:
$$\phi\!\left(\frac{14}{5}\right) < \frac{7}{5} - \frac{15}{28} + 2\!\left(\frac{5}{14} - \frac{125}{8232} + \frac{3125}{2689120}\right) - \frac{31415}{20000} = -\frac{4078793}{201684000} < 0,$$
$$\phi\!\left(\frac{29}{10}\right) > \frac{29}{20} - \frac{15}{29} + 2\!\left(\frac{10}{29} - \frac{1000}{73167}\right) - \frac{11}{7} = \frac{242261}{10243380} > 0.$$
Hence $\frac{14}{5} < u^* < \frac{29}{10}$ (so $u^* \in (2, 3)$ and $a^* := (u^*)^2 \in (\frac{196}{25}, \frac{841}{100}) = (7.84, 8.41) \subset (4, 9)$). Since $a \mapsto \frac{a - 2 - 3/a}{2}$ is strictly increasing on $(0, \infty)$, the constant $c_{\mathrm{NCVX}} := \frac{((u^*)^2 - 3)((u^*)^2 + 1)}{2(u^*)^2} = \frac{a^* - 2 - 3/a^*}{2}$ satisfies the exact rational bracket
$$\frac{8}{3} < \frac{26741}{9800} < c_{\mathrm{NCVX}} < \frac{509081}{168200} < \frac{303}{100} < \frac{7}{2} < 4. \tag{2.1}$$

---

### 2.2. Exact $q \to 0^+$ Involute Limit of the Nonconvex Obstacle Curve

Fix any $\lambda_{\min} \in (0, 1)$, $S > 0$, and let $\lambda \in [\lambda_{\min}, 1]$, $w_1 := \frac{\sqrt{1 - \lambda^2}}{\lambda} \in [0, \sqrt{\lambda_{\min}^{-2} - 1}]$ (so $\lambda = (1 + w_1^2)^{-1/2}$), and $L(q) := \lambda/\tilde{q}$. For all $q > 0$ small enough that $\tilde{q} \le 1$, $S < \lambda_{\min}/\tilde{q} \le L(q)$, $\frac{\tilde{q}}{2} S^2 \le \frac{1}{2}$, and $\tilde{q}(\frac{1}{2} + \tilde{q})S \le \frac{\lambda_{\min}}{2}$, the **Lemma L2** curve $\bar{z}_q(s)$ satisfies on $s \in [0, S]$:
$$\bar{R}_q(s) = 2\sqrt{1 + \lambda s - \frac{\tilde{q}}{2} s^2}, \qquad \bar{R}_q'(s) = \frac{\lambda - \tilde{q} s}{\sqrt{1 + \lambda s - \frac{\tilde{q}}{2} s^2}}, \qquad \bar{\alpha}_q'(s) = \frac{\sqrt{P_q(s)}}{2\big(1 + \lambda s - \frac{\tilde{q}}{2} s^2\big)},$$
where $P_q(s) := 1 - \lambda^2 + \lambda s + 2\lambda\tilde{q} s - \tilde{q}(\frac{1}{2} + \tilde{q})s^2$. Define the $q = 0$ limiting functions on $s \in [0, \infty)$:
$$R_0(s) := 2\sqrt{1 + \lambda s}, \qquad P_0(s) := 1 - \lambda^2 + \lambda s, \qquad v(s) := \frac{\sqrt{P_0(s)}}{\lambda} = \sqrt{w_1^2 + \frac{s}{\lambda}} \ge w_1,$$
so $1 + v(s)^2 = \frac{1 + \lambda s}{\lambda^2}$, $R_0(s) = 2\lambda\sqrt{1 + v(s)^2}$, and
$$\alpha_0(s) := \int_0^s \frac{\sqrt{P_0(r)}}{2(1 + \lambda r)}\,dr = \int_0^s \frac{v(r)}{2\lambda\big(1 + v(r)^2\big)}\,dr.$$
Evaluating this integral via the monotone change of variables $r = \lambda(v^2 - w_1^2)$, $dr = 2\lambda v\,dv$ on $v \in [w_1, v(s)]$ (nonsingular even at $\lambda = 1$, $w_1 = 0$, $r = 0$) yields
$$\alpha_0(s) = \int_{w_1}^{v(s)} \frac{v}{2\lambda(1 + v^2)} \cdot 2\lambda v\,dv = \int_{w_1}^{v(s)} \left(1 - \frac{1}{1 + v^2}\right)dv = \operatorname{inv}(v(s)) - \operatorname{inv}(w_1), \tag{2.2}$$
where $\operatorname{inv}(x) := x - \arctan x$.

**Uniform $O(q)$ convergence on $[\lambda_{\min}, 1] \times [0, S]$ (including $\lambda = 1, s = 0$).** Under our smallness thresholds on $q$, for all $\lambda \in [\lambda_{\min}, 1]$ and $r \in [0, S]$ we have $P_0(r) \ge \lambda r$, $P_q(r) \ge \frac{\lambda}{2} r$, and $|P_q(r) - P_0(r)| = \tilde{q} r\big|2\lambda - (\frac{1}{2} + \tilde{q})r\big| \le (2 + \frac{3}{2} S)\tilde{q} r$. Hence, for every $r \in (0, S]$ (and trivially at $r = 0$),
$$\big|\sqrt{P_q(r)} - \sqrt{P_0(r)}\big| = \frac{|P_q(r) - P_0(r)|}{\sqrt{P_q(r)} + \sqrt{P_0(r)}} \le \frac{(2 + \frac{3}{2}S)\tilde{q}\sqrt{r}}{\sqrt{\lambda_{\min}}}.$$
Because $1 + \lambda r - \frac{\tilde{q}}{2} r^2 \ge \frac{1}{2}$, it follows that $|\bar{\alpha}_q'(r) - \alpha_0'(r)| \le C(\lambda_{\min}, S)\, q$, $|\bar{R}_q'(r) - R_0'(r)| \le C(\lambda_{\min}, S)\, q$, and $|\sqrt{1 - \bar{R}_q'(r)^2} - \sqrt{1 - R_0'(r)^2}| \le C(\lambda_{\min}, S)\, q$ uniformly on $[\lambda_{\min}, 1] \times [0, S]$. By the chord-length inequality for $\psi_q := \arcsin(\bar{R}_q')$, $\psi_0 := \arcsin(R_0') \in [0, \pi/2]$,
$$|\psi_q(s) - \psi_0(s)| \le \frac{\pi}{2}\Big(|\bar{R}_q'(s) - R_0'(s)| + \big|\sqrt{1 - \bar{R}_q'(s)^2} - \sqrt{1 - R_0'(s)^2}\big|\Big) = O(q)$$
uniformly even at the corner $\lambda = 1, s = 0$. Integrating $\bar{\alpha}_q' - \alpha_0'$ over $[0, s]$ gives uniform $O(q)$ convergence of $\bar{R}_q \to R_0$, $\bar{\alpha}_q \to \alpha_0$, $\bar{z}_q \to z_0 := (2 - R_0\cos\alpha_0, R_0\sin\alpha_0)$, $\Theta_q \to \Theta_0$, $T_q \to T_0$, and $N_q \to N_0$ on $(\lambda, s) \in [\lambda_{\min}, 1] \times [0, S]$.

**Limiting geometry and exact Regime-1 slope $H_1(\gamma, w_1)$.** Set $\psi(v) := \arctan v \in [0, \pi/2)$ and $\phi(v) := \alpha_0(s) + \psi(v) = v - \operatorname{inv}(w_1)$. Since $R_0'(s) = (1 + v^2)^{-1/2} = \cos\psi(v)$, we have $\arcsin(R_0'(s)) = \frac{\pi}{2} - \psi(v)$ and hence
$$\Theta_0(s) = \phi(v) - \frac{\pi}{2}, \qquad T_0(s) = \big(-\cos\phi(v),\, \sin\phi(v)\big), \qquad N_0(s) = \big(\sin\phi(v),\, \cos\phi(v)\big). \tag{2.3}$$
Using $z_0(s) - x_1 = (1 + \gamma - R_0\cos\alpha_0, R_0\sin\alpha_0)$, $\alpha_0 = \phi - \psi$, and $R_0 = 2\lambda\sec\psi$, direct trigonometry gives
$$h_0'(s) := \lim_{q \to 0^+} h_q'(s) = -\lambda + \langle z_0(s) - x_1, T_0(s) \rangle = \lambda - (1 + \gamma)\cos\phi(v), \tag{2.4}$$
$$\chi_0(s) := \lim_{q \to 0^+} \chi_q(s) = \langle z_0(s) - x_1, N_0(s) \rangle = (1 + \gamma)\sin\phi(v) - 2\lambda v. \tag{2.5}$$
Moreover, $f_0(L(q)) = \frac{1}{2} + \frac{\lambda^2}{2\tilde{q}} = \frac{\lambda^2}{2q} + \frac{1 - \lambda^2}{2}$ exactly, and $\frac{\tilde{q}}{2}(L(q) - s)^2 = \frac{\lambda^2}{2\tilde{q}} - \lambda s + \frac{\tilde{q}}{2} s^2$, so expanding $\|\bar{z}_q(s) - x_1\|_2^2 = (1 + \gamma)^2 - 2(1 + \gamma)\bar{R}_q\cos\bar{\alpha}_q + \bar{R}_q^2$ yields
$$f_0(L(q)) - h_q(s) = (1 + \gamma)\bar{R}_q(s)\cos\bar{\alpha}_q(s) - \frac{1}{2}(1 + \gamma)^2 - \frac{3}{2} - \lambda s + \frac{\tilde{q}}{2} s^2. \tag{2.6}$$
At the unique root $s_0^*(\gamma, \lambda)$ of $h_0'(s) = 0$ with $\phi^* = \phi(v^*) \in (0, \pi/2)$, we have $\cos\phi^* = \frac{\lambda}{1 + \gamma}$, so setting
$$u(\gamma, w_1) := \tan\phi^* = \sqrt{(1 + \gamma)^2(1 + w_1^2) - 1} > w_1, \qquad \Delta(\gamma, w_1) := \operatorname{inv}(u) - \operatorname{inv}(w_1),$$
we obtain $\phi^* = \arctan u$, $v^* = \arctan u + \operatorname{inv}(w_1) = u - \Delta > w_1$, $s_0^*(\gamma, \lambda) = \lambda((v^*)^2 - w_1^2) > 0$, $\chi_0(s_0^*) = \lambda(u - 2v^*)$, and $R_0(s_0^*)\cos\alpha_0(s_0^*) = 2\lambda(\cos\phi^* + v^*\sin\phi^*) = \frac{2\lambda^2}{1 + \gamma}(1 + u v^*)$. Substituting into (2.6) and dividing by $q f_0(L(q)) = \frac{\lambda^2}{2} + O(q)$ yields
$$\lim_{q \to 0^+} \frac{1 - h_q(s_0^*)/f_0(L(q))}{q} = (u^2 - w_1^2) - 2(u - v^*)^2 = \gamma(\gamma + 2)(1 + w_1^2) - 2\Delta(\gamma, w_1)^2 =: H_1(\gamma, w_1). \tag{2.7}$$

---

### 2.3. Universal Lower Bound on $\rho_{\mathrm{PL}}(\gamma, q)$ for ALL $\gamma \in (0, 2)$ and Stability of $\gamma_{\mathrm{NCVX}}^*(q)$

Fix $\gamma^* := u^* - 1 \in (\frac{9}{5}, \frac{19}{10})$ and $\lambda^* := \frac{u^*}{\sqrt{1 + (u^*)^2}} \in (0, 1)$, so $w_1^* = \frac{1}{u^*}$ and $u(\gamma^*, w_1^*) = u^*$. Using $\phi(u^*) = 0$ (i.e., $-2\arctan u^* + \frac{\pi}{2} = \frac{3}{2u^*} - \frac{u^*}{2}$) and $\arctan(1/u^*) = \frac{\pi}{2} - \arctan u^*$, we obtain:
$$\Delta^* := \Delta(\gamma^*, 1/u^*) = u^* - \frac{1}{u^*} - 2\arctan u^* + \frac{\pi}{2} = \frac{1 + (u^*)^2}{2u^*}, \qquad v^* = u^* - \Delta^* = \frac{(u^*)^2 - 1}{2u^*},$$
$$H_1(\gamma^*, 1/u^*) = \frac{((u^*)^2 - 3)((u^*)^2 + 1)}{2(u^*)^2} = c_{\mathrm{NCVX}}, \qquad \chi_0(s_0^*) = \lambda^*(u^* - 2v^*) = \frac{1}{\sqrt{1 + (u^*)^2}} > 0,$$
and crucially,
$$R_0(s_0^*)\cos\alpha_0(s_0^*) = \frac{2(\lambda^*)^2}{u^*}(1 + u^* v^*) = u^* \implies z_{0,1}(s_0^*) + \gamma^* - 1 = (2 - u^*) + (u^* - 2) = 0. \tag{2.8}$$

Let $L_*(q) := \lambda^*/\tilde{q}$. Fix $\delta \in (0, s_0^*)$ small enough that $\Theta_0 < 0$ and $\chi_0 > 0$ on $[s_0^* - \delta, s_0^* + \delta]$ and $h_0'(s_0^* - \delta) < 0 < h_0'(s_0^* + \delta)$ (using $\chi_0(s_0^*) > 0$, $\Theta_0(s_0^*) = \arctan u^* - \frac{\pi}{2} < 0$, and $h_0''(s_0^*) > 0$). For all sufficiently small $q > 0$, we have $\gamma^* < 2 - q$, and by Section 2.2's uniform $O(q)$ convergence on $[0, s_0^* + \delta]$ we obtain $\Theta_q(s_0^* + \delta) < 0$ (hence $s_0^* + \delta < s_{\mathrm{cut}}(L_*(q))$), $\chi_q(s_0^* + \delta) > 0$ (hence $u_{\max}(q) > s_0^* + \delta$), and $h_q'(s_0^* - \delta) < 0 < h_q'(s_0^* + \delta)$; since $h_q'' \ge 1$ on $(0, u_{\max}(q))$, $h_q'(u_{\max}(q)) > 0$ excludes Regime 2, so $(\gamma^*, q, L_*(q))$ lies strictly in Regime 1 (Pure Sphere) with unique minimizer $u_0(q) = s^*(q) \in (s_0^* - \delta, s_0^* + \delta) \subset (0, u_{\max}(q))$ satisfying
$$|u_0(q) - s_0^*| \le |h_q'(s_0^*) - h_q'(u_0(q))| = |h_q'(s_0^*) - h_0'(s_0^*)| = O(q),$$
whence $z_{0,1} + \gamma^* - 1 = O(q)$ (where $z_0 := \bar{z}_q(u_0(q))$, $T_0 := T_q(u_0(q))$, $N_0 := N_q(u_0(q))$).

Let $f_q^* := f_{q, L_*(q), u_0(q)} \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^2)$ be the **single** L4 extremizer constructed for $(\gamma^*, q, L_*(q))$ (independent of $\gamma$, and embedding into $\mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^d)$ for all $d \ge 2$ via $+\frac{1}{2}\sum_{j=3}^d x_j^2$). By **Lemma L4**, $f_q^*(e_1) = f_0(L_*(q))$, $\nabla f_q^*(e_1) = e_1$, and for EVERY $\gamma \in [1, 2)$ (including $\gamma \ge 2 - q$), $f_q^*((1 - \gamma)e_1) = \min_{v \in K_q} Q_{\gamma, q}(v)$ where
$$Q_{\gamma, q}(v) := \frac{\tilde{q}}{2} L_*^2 + v_1 + \frac{2\tilde{q} + 1}{4}\big(\langle v - z_0, T_0 \rangle_+\big)^2 + \frac{1}{4}\|v\|_2^2 - (1 - \gamma) v_1 + \frac{1}{2}(1 - \gamma)^2.$$
At $\gamma = \gamma^*$, $z_0$ uniquely minimizes $Q_{\gamma^*, q}$ on $K_q$ with $Q_{\gamma^*, q}(z_0) = E_{\mathrm{exact}}(\gamma^*, q, L_*)$, $\langle \nabla Q_{\gamma^*, q}(z_0), T_0 \rangle = 0$, and $c_\sigma := \langle \nabla Q_{\gamma^*, q}(z_0), N_0 \rangle = \langle \gamma^* e_1 + \frac{1}{2} z_0, N_0 \rangle$. For any $v \in K_q$, write $v - z_0 = \tau T_0 + \sigma N_0$ with $\sigma = \langle v - z_0, N_0 \rangle \ge 0$. Dropping $\frac{2\tilde{q} + 1}{4}\tau_+^2 \ge 0$ and expanding around $z_0$ yields
$$\begin{aligned}
Q_{\gamma, q}(v) &= Q_{\gamma^*, q}(v) + (\gamma - \gamma^*)(v_1 + \gamma^* - 1) + \frac{1}{2}(\gamma - \gamma^*)^2 \\
&\ge Q_{\gamma^*, q}(z_0) + c_\sigma \sigma + \frac{1}{4}(\tau^2 + \sigma^2) + (\gamma - \gamma^*)(z_{0,1} + \gamma^* - 1 + \tau T_{0,x} + \sigma N_{0,x}) + \frac{1}{2}(\gamma - \gamma^*)^2 \\
&= E_{\mathrm{exact}}(\gamma^*, q, L_*) + (\gamma - \gamma^*)(z_{0,1} + \gamma^* - 1) + \frac{1}{4}\big(\tau + 2(\gamma - \gamma^*) T_{0,x}\big)^2 \\
&\quad + \left(\frac{1}{2} - T_{0,x}^2\right)(\gamma - \gamma^*)^2 + \frac{1}{4}\sigma^2 + \sigma\big(c_\sigma + (\gamma - \gamma^*) N_{0,x}\big).
\end{aligned} \tag{2.9}$$
Check the coefficients as $q \to 0^+$:
- Since $N_{0,x} > 0$, for all $\gamma \in [1, 2)$ we have $c_\sigma + (\gamma - \gamma^*) N_{0,x} \ge c_\sigma + (1 - \gamma^*) N_{0,x} = \langle e_1 + \frac{1}{2} z_0, N_0 \rangle =: c_{\sigma, 1}$. Using $c_\sigma = \chi_q(u_0) + \frac{1}{2}\bar{R}_q(u_0)\sqrt{1 - \bar{R}_q'(u_0)^2} \to \frac{\sqrt{1 + (u^*)^2}}{2}$ and $N_{0,x} \to \sin\phi^* = \frac{u^*}{\sqrt{1 + (u^*)^2}}$,
  $$\lim_{q \to 0^+} c_{\sigma, 1} = \frac{1 + (u^*)^2 - 2u^*(u^* - 2)}{2\sqrt{1 + (u^*)^2}} = \frac{5 - (u^* - 2)^2}{2\sqrt{1 + (u^*)^2}} > \frac{5 - (0.9)^2}{2\sqrt{10}} > 0.65 > 0.$$
- $\lim_{q \to 0^+} (\frac{1}{2} - T_{0,x}^2) = \frac{1}{2} - \cos^2\phi^* = \frac{(u^*)^2 - 1}{2((u^*)^2 + 1)} > 0.38 > \frac{1}{4}$.

Therefore, for all sufficiently small $q > 0$, every $\sigma$-term in (2.9) is $\ge 0$ and $\frac{1}{2} - T_{0,x}^2 \ge \frac{1}{4}$ for ALL $\gamma \in [1, 2)$. Taking $\min_{v \in K_q}$, dividing by $f_0(L_*(q)) = \frac{(\lambda^*)^2}{2q} + O(1)$, and using $z_{0,1} + \gamma^* - 1 = O(q)$ and $|\gamma - \gamma^*| \le 1$ gives, **uniformly over all $\gamma \in [1, 2)$**:
$$\frac{1 - \rho_{\mathrm{PL}}(\gamma, q)}{q} \le \frac{1 - f_q^*((1 - \gamma)e_1)/f_0(L_*(q))}{q} \le c_{\mathrm{NCVX}} - \frac{1}{2(\lambda^*)^2}(\gamma - \gamma^*)^2 + O(q). \tag{2.10}$$
Meanwhile, for all $\gamma \in (0, 1]$, the 1D quadratic $f_q(x) = \frac{q}{2} x_1^2 \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^d)$ satisfies
$$\frac{1 - \rho_{\mathrm{PL}}(\gamma, q)}{q} \le \frac{1 - (1 - \gamma q)^2}{q} = 2\gamma - \gamma^2 q \le 2 < c_{\mathrm{NCVX}}. \tag{2.11}$$
Combining (2.10) and (2.11) proves the universal upper bound on linear-rate slope
$$\limsup_{q \to 0^+} \sup_{\gamma \in (0, 2)} \frac{1 - \rho_{\mathrm{PL}}(\gamma, q)}{q} \le c_{\mathrm{NCVX}}, \tag{2.12}$$
equivalently $\rho_{\mathrm{PL}}(\gamma, q) \ge 1 - c_{\mathrm{NCVX}}\, q + o(q)$ uniformly for all $\gamma \in (0, 2)$.

---

### 2.4. Matching Achievability at $\gamma^* = u^* - 1$ and Exact Convergence $\gamma_{\mathrm{NCVX}}^*(q) \to u^* - 1$

We first record a direct consequence of **Lemma L2 Part (3)**:

**Universal Test-Point Bound.** *For any $(q, \gamma, L) \in (0, 1) \times (1, 2 - q) \times (0, L_{\max}]$ and any $s \in (0, s_{\mathrm{cut}}(L))$ with $\chi_q(s) > 0$ (or $s = s_{\mathrm{cut}}(L)$ when $\chi_q(s_{\mathrm{cut}}(L)) > 0$), we have $E_{\mathrm{exact}}(\gamma, q, L) \le h_q(s)$.*
*Proof.* Since $\chi_q$ has at most one root $u_d \in (0, s_{\mathrm{cut}}(L)]$ and $\chi_q < 0$ on $(u_d, s_{\mathrm{cut}}(L)]$, positivity $\chi_q(s) > 0$ implies $s \le u_{\max}$ (strictly $< u_{\max}$ if $s < s_{\mathrm{cut}}(L)$, and $u_{\max} = s_{\mathrm{cut}}(L)$ if $s = s_{\mathrm{cut}}(L)$). Because $h_q'' > 0$ on $(0, u_{\max})$, in Regime 1 $E_{\mathrm{exact}} = \min_{r \in [0, u_{\max}]} h_q(r) \le h_q(s)$; in Regime 2 $h_q'(u_d) = R_d - \tilde{q}(L - u_d) \le 0$ makes $h_q$ strictly decreasing on $[0, u_d]$, so $E_{\mathrm{exact}} = \min_{r \ge u_d}\{\frac{\tilde{q}}{2}(L - r)^2 + \frac{1}{2}(R_d + r - u_d)^2\} \le h_q(u_d) < h_q(s)$. $\square$

Now fix $\gamma^* = u^* - 1$, $a := (u^*)^2 \in (7.84, 8.41) \subset (4, 9)$, and consider $q \in (0, 0.01]$ (so $\gamma^* < 2 - q$). Partition $\lambda := \tilde{q} L \in [0, 1]$ into two regions:

1. **Small-$\lambda$ region $\lambda \in [0, 1/5]$**: By **Lemma L5** Eq. (2.4) (and L5 Eq. (3.1)), for every $\gamma \in (1, 2 - q)$ and $L \in [0, L_{\max}]$,
   $$f_0(L) - E_{\mathrm{exact}}(\gamma, q, L) \ge \big(1 - (\gamma - 1)^2\big) f_0(L) + \frac{\gamma q L^2}{2(1 - q)D_{\mathrm{ncvx}}} P_{\mathrm{ncvx}}(\gamma, q) = \frac{\gamma(2 - \gamma)}{2} + \frac{\gamma^2 q}{D_{\mathrm{ncvx}}}\tilde{q} L^2, \tag{2.13}$$
   where $D_{\mathrm{ncvx}} := (1 + q)\gamma + 1 - q > 0$. Dividing by $q f_0(L) = \frac{1}{2}(q + (1 - q)\lambda^2)$, dropping the nonnegative $\lambda^2$ numerator term, and using $\gamma^* \in (\frac{9}{5}, \frac{19}{10}) \implies \gamma^*(2 - \gamma^*) > \frac{19}{100}$ gives, for all $q \in (0, 0.01]$ and all $\lambda \in [0, 1/5]$,
   $$\frac{1 - R^{\mathrm{NCVX}}(\gamma^*, q, L)}{q} \ge \frac{\gamma^*(2 - \gamma^*)}{q + \lambda^2} > \frac{0.19}{0.01 + 0.04} = 3.8 > \frac{303}{100} > c_{\mathrm{NCVX}}.$$

2. **Main region $\lambda \in [1/5, 1]$ ($w_1 \in [0, \sqrt{24}]$)**:
   - *Strict positivity of $G_{\mathrm{reg1}}(w_1) := u(\gamma^*, w_1) - 2v^*(\gamma^*, w_1) = u - 2(\arctan u + w_1 - \arctan w_1)$ on $[0, \infty)$*:
     At $w_1 = 0$, $u(0) = \sqrt{a - 1} > \sqrt{7.84 - 1} > \frac{5}{2}$. Since $\frac{d}{dx}(x - 2\arctan x) = \frac{x^2 - 1}{x^2 + 1} > 0$ on $(1, \infty)$,
     $$G_{\mathrm{reg1}}(0) > \frac{5}{2} - 2\arctan\!\left(\frac{5}{2}\right) = \frac{5}{2} - \pi + 2\arctan\!\left(\frac{2}{5}\right) > \frac{5}{2} - \frac{22}{7} + 2\!\left(\frac{2}{5} - \frac{8}{375}\right) = \frac{601}{5250} > \frac{1}{10}.$$
     For $w_1 > 0$, setting $t_w := w_1^2 > 0$ and differentiating using $1 + u^2 = a(1 + t_w)$ gives
     $$G_{\mathrm{reg1}}'(w_1) = \frac{w_1}{(1 + t_w)u}\Big[\big(a(1 + t_w) - 2\big) - 2 w_1 u\Big] > 0,$$
     because $a(1 + t_w) - 2 > 2 > 0$ and the exact difference of squares has strictly positive coefficients for $a > 4$:
     $$\big(a(1 + t_w) - 2\big)^2 - 4 t_w\big(a(1 + t_w) - 1\big) \equiv (a - 2)^2 + \big(2a(a - 4) + 4\big) t_w + a(a - 4) t_w^2 > 0. \tag{2.14}$$
     Hence $G_{\mathrm{reg1}}(w_1) > \frac{1}{10}$ for all $w_1 \ge 0$.
   - *Global minimization of $H_1(\gamma^*, w_1)$ on $[0, \infty)$*:
     Differentiating (2.7) w.r.t. $w_1$ using $\frac{d\Delta}{dw_1} = \frac{w_1(u - w_1)}{1 + w_1^2}$ and $(a - 1)(1 + w_1^2) = u^2 - w_1^2$ yields
     $$\frac{\partial H_1}{\partial w_1}(\gamma^*, w_1) = \frac{2 w_1(u - w_1)}{1 + w_1^2}\, M(w_1), \qquad M(w_1) := 3 w_1 - u + 2(\arctan u - \arctan w_1).$$
     For $w_1 > 0$ ($t_w = w_1^2$),
     $$M'(w_1) = \frac{(3 t_w + 1)u - w_1\big(a(1 + t_w) - 2\big)}{(1 + t_w)u} > 0,$$
     because $(3 t_w + 1)u > 0$, $w_1(a(1 + t_w) - 2) > 0$, and the exact difference of squares has strictly positive coefficients for all $a \in (1, 9)$:
     $$(3 t_w + 1)^2\big(a(t_w + 1) - 1\big) - t_w(a t_w + a - 2)^2 \equiv a(9 - a) t_w^3 + (9 - a)(2a - 1) t_w^2 + (10 - a)(a - 1) t_w + (a - 1) > 0.$$
     Since $M(1/u^*) = -2\phi(u^*) = 0$ and $u > w_1$, $\partial_{w_1} H_1(\gamma^*, w_1)$ is strictly negative on $(0, 1/u^*)$ and strictly positive on $(1/u^*, \infty)$. Thus $H_1(\gamma^*, w_1) \ge H_1(\gamma^*, 1/u^*) = c_{\mathrm{NCVX}}$ for all $w_1 \ge 0$.
   - *Uniform convergence on $\lambda \in [1/5, 1]$*: On the compact interval $\lambda \in [1/5, 1]$, $s_0^*(\gamma^*, \lambda) = \lambda((v^*)^2 - w_1^2)$ lies in a compact subset $[s_{\min}, S_{\max}] \subset (0, \infty)$, $\Theta_0(s_0^*) = \arctan u(\gamma^*, w_1) - \frac{\pi}{2} \le -\delta_\Theta < 0$, and $\chi_0(s_0^*) = \lambda G_{\mathrm{reg1}}(w_1) \ge \frac{1}{50} > 0$. By Section 2.2's uniform $O(q)$ convergence on $[1/5, 1] \times [0, S_{\max}]$, for all sufficiently small $q > 0$ we have $0 < s_0^*(\gamma^*, \lambda) < s_{\mathrm{cut}}(\lambda/\tilde{q})$ and $\chi_q(s_0^*(\gamma^*, \lambda)) > 0$ uniformly over $\lambda \in [1/5, 1]$. The Universal Test-Point Bound therefore gives $E_{\mathrm{exact}}(\gamma^*, q, \lambda/\tilde{q}) \le h_q(s_0^*(\gamma^*, \lambda))$, whence uniformly over $\lambda \in [1/5, 1]$:
     $$\frac{1 - R^{\mathrm{NCVX}}(\gamma^*, q, \lambda/\tilde{q})}{q} \ge \frac{1 - h_q(s_0^*(\gamma^*, \lambda))/f_0(\lambda/\tilde{q})}{q} = H_1(\gamma^*, w_1) + O(q) \ge c_{\mathrm{NCVX}} + O(q).$$

Combining both regions yields $\liminf_{q \to 0^+} \frac{1 - \Phi(\gamma^*, q)}{q} \ge c_{\mathrm{NCVX}}$. Together with (2.12) and $\rho_{\mathrm{PL}}(\gamma^*, q) = \Phi(\gamma^*, q)$ (for small $q$), we conclude:
$$\lim_{q \to 0^+} \frac{1 - \inf_{\gamma \in (0, 2)} \rho_{\mathrm{PL}}(\gamma, q)}{q} = \lim_{q \to 0^+} \frac{1 - \Phi(\gamma^*, q)}{q} = c_{\mathrm{NCVX}} < 4.$$
Finally, for any family $\gamma_{\mathrm{NCVX}}^*(q) \in (0, 2)$ satisfying $\rho_{\mathrm{PL}}(\gamma_{\mathrm{NCVX}}^*(q), q) \le \inf_{\gamma \in (0, 2)} \rho_{\mathrm{PL}}(\gamma, q) + o(q) = 1 - c_{\mathrm{NCVX}}\, q + o(q)$, (2.11) excludes $(0, 1]$ for all small $q$ (as $2 < c_{\mathrm{NCVX}}$), and (2.10) gives $c_{\mathrm{NCVX}} + o(1) \le c_{\mathrm{NCVX}} - \frac{1}{2(\lambda^*)^2}(\gamma_{\mathrm{NCVX}}^*(q) - \gamma^*)^2 + O(q)$, forcing $\lim_{q \to 0^+} \gamma_{\mathrm{NCVX}}^*(q) = \gamma^* = u^* - 1 < 2$.

---

### 2.5. Exact Strongly-Convex Cusp Limit at $\gamma_c(q) := \frac{2}{1 + q}$ ($q \to 0^+$)

1. **Lower bound ($\ge \frac{8}{3}$)**: Substituting $\gamma = \gamma_c(q) = \frac{2}{1 + q}$ (where $\gamma_c(2 - \gamma_c) = \frac{4q}{(1 + q)^2}$ and $D_{\mathrm{ncvx}} = 3 - q$) into (2.13) and dividing by $q f_0(L) = \frac{q}{2}(1 + \tilde{q} L^2)$ gives, for every $q \in (0, 1)$ and every $L \in [0, L_{\max}]$,
   $$\frac{1 - R^{\mathrm{NCVX}}(\gamma_c(q), q, L)}{q} \ge \frac{\frac{4}{(1 + q)^2} + \frac{8}{(1 + q)^2(3 - q)}\tilde{q} L^2}{1 + \tilde{q} L^2} \ge \frac{8}{(1 + q)^2(3 - q)}$$
   (since $\frac{4}{(1 + q)^2} > \frac{8}{(1 + q)^2(3 - q)}$ as $3 - q > 2$). Taking $\inf_{L \in [0, L_{\max}]}$ and letting $q \to 0^+$ yields $\liminf_{q \to 0^+} \frac{1 - \rho_{\mathrm{PL}}(\gamma_c(q), q)}{q} \ge \frac{8}{3}$.
2. **Upper bound ($\le \frac{8}{3}$)**: Fix any $w_1 > 0$ and set $\lambda := (1 + w_1^2)^{-1/2} \in (0, 1)$. At $\gamma = 2$, $a = (1 + 2)^2 = 9 > 4$, so the same argument as in Section 2.4 (using $u(2, 0) = \sqrt{8} > \frac{5}{2}$ and (2.14)) gives $G_{\mathrm{reg1}}(2, w_1) > \frac{601}{5250} > 0$. Since $\gamma_c(q) = 2 + O(q)$, for all sufficiently small $q > 0$ the L2/L4 extremizer at $(\gamma_c(q), q, \lambda/\tilde{q})$ lies strictly in Regime 1 with $s^*(q) \to s_0^*(2, w_1)$, whence
   $$\limsup_{q \to 0^+} \frac{1 - \rho_{\mathrm{PL}}(\gamma_c(q), q)}{q} \le \lim_{q \to 0^+} \frac{1 - R^{\mathrm{NCVX}}(\gamma_c(q), q, \lambda/\tilde{q})}{q} = H_1(2, w_1) = 8(1 + w_1^2) - 2\Delta(2, w_1)^2.$$
   Setting $z := 1/w_1 \to 0^+$, we expand $u = \sqrt{9/z^2 + 8} = \frac{3}{z} + \frac{4}{3} z - \frac{8}{27} z^3 + O(z^5)$ and $\arctan u - \arctan w_1 = \arctan(z) - \arctan(1/u) = \frac{2}{3} z - \frac{14}{81} z^3 + O(z^5)$, giving $\Delta(2, w_1) = \frac{2}{z} + \frac{2}{3} z - \frac{10}{81} z^3 + O(z^5)$ and
   $$H_1(2, w_1) = \frac{8}{3} + \frac{8}{81} z^2 + O(z^4) \xrightarrow{w_1 \to +\infty} \frac{8}{3}.$$
   Letting $w_1 \to +\infty$ yields $\limsup_{q \to 0^+} \frac{1 - \rho_{\mathrm{PL}}(\gamma_c(q), q)}{q} \le \frac{8}{3}$. Thus $\lim_{q \to 0^+} \frac{1 - \rho_{\mathrm{PL}}(2/(1 + q), q)}{q} = \frac{8}{3} < c_{\mathrm{NCVX}}$.

---

### 2.6. Well-Conditioned Limit $q = 1 - \varepsilon \to 1^-$ ($\pi^2/4$ Multiplier)

Set $q = 1 - \varepsilon$ ($\varepsilon \in (0, 1/4)$), $\tilde{q} = \frac{1 - \varepsilon}{\varepsilon}$, and $\gamma_c := \frac{2}{1 + q} = \frac{2}{2 - \varepsilon} = 1 + \frac{\varepsilon}{2} + \frac{\varepsilon^2}{4} + O(\varepsilon^3)$.

1. **Lower bound ($\ge \frac{\pi^2}{4}$ for both classes)**: Since $\mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R}^d) \subset \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^d)$, Part (1) gives $\rho_{\mathrm{PL}}(\gamma_c, 1 - \varepsilon) \ge \rho_{\mathrm{PL}}^{\mathrm{cvx}}(\gamma_c, 1 - \varepsilon) \ge \rho_{\mathrm{CVX}}^*(1 - \varepsilon)$, so Section 1.4 immediately yields
   $$\liminf_{\varepsilon \to 0^+} \frac{\rho_{\mathrm{PL}}(\gamma_c, 1 - \varepsilon)}{(\varepsilon/2)^2} \ge \liminf_{\varepsilon \to 0^+} \frac{\rho_{\mathrm{PL}}^{\mathrm{cvx}}(\gamma_c, 1 - \varepsilon)}{(\varepsilon/2)^2} \ge \lim_{\varepsilon \to 0^+} \frac{\rho_{\mathrm{CVX}}^*(1 - \varepsilon)}{(\varepsilon/2)^2} = \frac{\pi^2}{4}.$$
2. **Upper bound ($\le \frac{\pi^2}{4}$ for Nonconvex, hence also for Convex)**: At $L = 0$, $R^{\mathrm{NCVX}}(\gamma_c, 1 - \varepsilon, 0)/(\varepsilon/2)^2 = \frac{4}{(2 - \varepsilon)^2} \to 1 < \frac{\pi^2}{4}$. For $L \in (0, L_{\max}]$, write $\lambda := \tilde{q} L = \sin\theta_L \in (0, 1]$ with $\theta_L \in (0, \pi/2]$ (so $L = \frac{\lambda\varepsilon}{1 - \varepsilon}$, $A = 1 + \frac{\lambda^2\varepsilon}{2(1 - \varepsilon)}$, $f_0(L) = \frac{1}{2}(1 + O(\varepsilon))$, and $1 - \alpha_q = \frac{\varepsilon}{2 - \varepsilon}$).

   From **Lemma L2 Sec. 1.2**, $G'(\phi) = \frac{(1 - \alpha_q)\cos^2\phi}{\sqrt{\alpha_q}(1 - (1 - \alpha_q)\sin^2\phi)} = \frac{\varepsilon}{2}\cos^2\phi\,(1 + O(\varepsilon))$ **uniformly** for all $\phi \in [0, \pi/2]$. Integrating from $\phi_1 := \arcsin(c(L - s))$ to $\phi_0 := \arcsin(c L)$ yields, uniformly over all $\lambda \in (0, 1]$ and $s \in [0, L]$:
   $$\bar{\alpha}(s) = \frac{\varepsilon}{4}\Big[\big(\phi_0 + \sin\phi_0\cos\phi_0\big) - \big(\phi_1 + \sin\phi_1\cos\phi_1\big)\Big]\big(1 + O(\varepsilon)\big). \tag{2.15}$$
   Since $\cos\phi_0 = \frac{\cos\theta_L}{\sqrt{A}}$ and $0 \le \sin\phi_0 - \sin\theta_L = cL - \lambda \le \frac{\lambda(1 - \lambda^2)\varepsilon}{2(1 - \varepsilon)}$, we have $0 \le \phi_0 - \theta_L \le \frac{cL - \lambda}{\cos\phi_0} \le \frac{\lambda\sqrt{1 - \lambda^2}\sqrt{A}}{2(1 - \varepsilon)}\varepsilon = O(\lambda\varepsilon)$ uniformly for all $\lambda \in (0, 1]$ (with $\phi_0 - \theta_L = 0$ at $\lambda = 1$). Consequently, at $s = s_{\mathrm{cut}}(L)$ where (by **Lemma L2/L4**, $\Theta(s) = (\phi_0 - \phi_1(s))/\sqrt{\alpha_q} - \theta_L = 0$) $\phi_1(s_{\mathrm{cut}}) = \phi_0 - \sqrt{\alpha_q}\,\theta_L = (\phi_0 - \theta_L) + (1 - \sqrt{\alpha_q})\theta_L = O(\lambda\varepsilon)$, we obtain $L - s_{\mathrm{cut}}(L) = L\frac{\sin\phi_1(s_{\mathrm{cut}})}{\sin\phi_0} = O(\varepsilon L)$ uniformly over $\lambda \in (0, 1]$.

   Define the uniform test point
   $$s_{\mathrm{test}}(L) := \begin{cases} s_{\mathrm{cut}}(L), & \lambda \in (0, 1/2], \\ (1 - \varepsilon^{3/4}) L, & \lambda \in (1/2, 1]. \end{cases}$$
   For all sufficiently small $\varepsilon > 0$:
   - On $\lambda \in (0, 1/2]$: $\bar{R}(s_{\mathrm{cut}}) = 2 + \frac{\lambda^2}{2}\varepsilon + O(\varepsilon^2)$ and $\bar{\alpha}(s_{\mathrm{cut}}) = O(\varepsilon)$, so $\chi(s_{\mathrm{cut}}) = \bar{x}(s_{\mathrm{cut}}) + \gamma_c - 1 = \frac{1 - \lambda^2}{2}\varepsilon + O(\varepsilon^2) \ge \frac{3}{8}\varepsilon + O(\varepsilon^2) > 0$.
   - On $\lambda \in (1/2, 1]$: $L - s_{\mathrm{cut}}(L) = O(\varepsilon L) < \varepsilon^{3/4} L$ gives $0 < s_{\mathrm{test}}(L) < s_{\mathrm{cut}}(L)$. Here $\phi_1(s_{\mathrm{test}}) = \arcsin(c\varepsilon^{3/4} L) = \lambda\varepsilon^{3/4} + O(\varepsilon^{7/4})$, so $\bar{R}'(s_{\mathrm{test}}) = \lambda\varepsilon^{3/4} + O(\varepsilon^{7/4})$, $N_y(s_{\mathrm{test}}) = -T_x(s_{\mathrm{test}}) = \lambda\varepsilon^{3/4} + O(\varepsilon)$, $\bar{y}(s_{\mathrm{test}}) = \frac{\varepsilon}{2}(\theta_L + \sin\theta_L\cos\theta_L) + O(\varepsilon^{7/4}) \ge c_0\varepsilon > 0$ (for $\lambda > 1/2$), and $\bar{x}(s_{\mathrm{test}}) + \gamma_c - 1 = \frac{1 - \lambda^2}{2}\varepsilon + O(\varepsilon^2) \ge -C_1\varepsilon^2$. Thus
     $$\chi(s_{\mathrm{test}}) = \big(\bar{x}(s_{\mathrm{test}}) + \gamma_c - 1\big) N_x(s_{\mathrm{test}}) + \bar{y}(s_{\mathrm{test}}) N_y(s_{\mathrm{test}}) \ge \frac{c_0}{2}\varepsilon^{7/4} - C_2\varepsilon^2 > 0$$
     uniformly over $\lambda \in (1/2, 1]$.

   By the Universal Test-Point Bound, $E_{\mathrm{exact}}(\gamma_c, 1 - \varepsilon, L) \le h(s_{\mathrm{test}}(L))$ uniformly for all $\lambda \in (0, 1]$. Evaluating the three terms of $h(s_{\mathrm{test}})$ and dividing by $f_0(L)(\varepsilon/2)^2 = \frac{\varepsilon^2}{8}(1 + O(\varepsilon))$:
   - Potential term: on $\lambda \in (1/2, 1]$, $\frac{\tilde{q}}{2}(L - s_{\mathrm{test}})^2 = \frac{\lambda^2}{2(1 - \varepsilon)}\varepsilon^{5/2}$, whose quotient by $f_0(L)(\varepsilon/2)^2$ equals $\frac{4\lambda^2}{1 - \varepsilon}\varepsilon^{1/2}(1 + O(\varepsilon)) = O(\varepsilon^{1/2})$ (and on $\lambda \in (0, 1/2]$, it is $O(\varepsilon)$);
   - Horizontal term: $\frac{1}{2}(\bar{x}(s_{\mathrm{test}}) + \gamma_c - 1)^2 / (f_0(L)(\varepsilon/2)^2) = (1 - \lambda^2)^2 + O(\varepsilon) = \cos^4\theta_L + O(\varepsilon)$;
   - Vertical term: $\frac{1}{2}\bar{y}(s_{\mathrm{test}})^2 / (f_0(L)(\varepsilon/2)^2) = (\theta_L + \sin\theta_L\cos\theta_L)^2 + O(\varepsilon^{3/4})$.

   Summing the three contributions yields uniformly over all $L \in (0, L_{\max}]$:
   $$\frac{R^{\mathrm{NCVX}}(\gamma_c, 1 - \varepsilon, L)}{(\varepsilon/2)^2} \le \frac{h(s_{\mathrm{test}}(L))}{f_0(L)(\varepsilon/2)^2} = \Psi(\theta_L) + O(\varepsilon^{1/2}), \qquad \Psi(\theta) := \cos^4\theta + (\theta + \sin\theta\cos\theta)^2. \tag{2.16}$$
   Since $\Psi'(\theta) = -4\cos^3\theta\sin\theta + 2(\theta + \sin\theta\cos\theta)(2\cos^2\theta) = 4\theta\cos^2\theta \ge 0$ for all $\theta \in [0, \pi/2]$, we have $\Psi(\theta_L) \le \Psi(\pi/2) = \frac{\pi^2}{4}$. Taking $\sup_{L \in [0, L_{\max}]}$ and letting $\varepsilon \to 0^+$ proves
   $$\limsup_{\varepsilon \to 0^+} \frac{\rho_{\mathrm{PL}}(\gamma_c, 1 - \varepsilon)}{(\varepsilon/2)^2} \le \frac{\pi^2}{4},$$
   completing the proof of the universal $\pi^2/4$ well-conditioned limit for both classes.

---

## Part 3: Exact Regime-Split & $L$-Detachment Identity ($\gamma_{\mathrm{detach}}(q) \equiv \gamma_{\mathrm{split}}(q)$)

Fix $q \in (0, 1)$, $\tilde{q} = \frac{q}{1 - q}$, $L_{\max} = 1/\tilde{q}$, $\alpha_q = \frac{2q}{1 + q}$.

### 3.1. Exact Closed-Form Thresholds $\gamma_{\mathrm{split}}^{\mathrm{CVX}}(q), \gamma_{\mathrm{split}}^{\mathrm{NCVX}}(q)$ and Strict Ordering

For either class and any $(q, \gamma, L)$ where $u_d(\gamma) \in (0, s_{\mathrm{cut}}(L))$ exists, the tangency condition $\bar{z}(u_d) - x_1 = R_d T(u_d)$ has $y$-component $\bar{y}(u_d) = R_d T_y(u_d)$ (since $x_{1, y} = 0$ and $T_y(u_d) > 0$), whence
$$R_d - \tilde{q}(L - u_d) = \frac{\Phi_{\mathrm{split}}(u_d)}{T_y(u_d)}, \qquad \Phi_{\mathrm{split}}(u) := \bar{y}(u) - \tilde{q}(L - u)\, T_y(u). \tag{3.1}$$
We specialize (3.1) to $L = L_{\max}$ for each class:

1. **Convex $q$-PL**: Set $\psi := \frac{\pi}{2} - \theta(u) \in (0, \pi/2)$ on $u \in (0, L_{\max})$, so $w := \tilde{q}(L_{\max} - u) = \cos\psi$, $\bar{x}_{\mathrm{cvx}}(u) = -\frac{\sin^2\psi}{2\tilde{q}}$, $\bar{y}_{\mathrm{cvx}}(u) = \frac{\psi - \sin\psi\cos\psi}{2\tilde{q}}$, $T_{\mathrm{cvx}}(u) = (-\cos\psi, \sin\psi)$, and $N_{\mathrm{cvx}}(u) = (\sin\psi, \cos\psi)$. Then
   $$\Phi_{\mathrm{split}}^{\mathrm{CVX}}(u) = \frac{\psi}{2\tilde{q}}\left(1 - (2\tilde{q} + 1)\frac{\sin(2\psi)}{2\psi}\right).$$
   Because $x \mapsto \frac{\sin x}{x}$ decreases strictly from $1$ to $0$ on $(0, \pi)$, there is a **unique** $\psi_d \in (0, \pi/2)$ solving $\frac{\sin(2\psi_d)}{2\psi_d} = \frac{1}{2\tilde{q} + 1} = \frac{1 - q}{1 + q}$, giving a unique root $u_d^* = \frac{1 - \cos\psi_d}{\tilde{q}} \in (0, L_{\max})$ of $\Phi_{\mathrm{split}}^{\mathrm{CVX}}$ with $\Phi_{\mathrm{split}}^{\mathrm{CVX}} < 0$ on $(0, u_d^*)$ and $> 0$ on $(u_d^*, L_{\max})$. Solving $\bar{x}_{\mathrm{cvx}}(u_d^*) + \gamma - 1 = w_d T_{\mathrm{cvx},x}(u_d^*)$ and substituting $2\tilde{q} = \frac{\psi_d - \sin\psi_d\cos\psi_d}{\sin\psi_d\cos\psi_d}$ yields
   $$\gamma_{\mathrm{split}}^{\mathrm{CVX}}(q) := 1 + \frac{\sin^2\psi_d}{2\tilde{q}} - \cos^2\psi_d = 1 + \cos\psi_d\,\frac{\sin\psi_d - \psi_d\cos\psi_d}{\psi_d - \sin\psi_d\cos\psi_d}. \tag{3.2}$$
   Since $\sin\psi_d - \psi_d\cos\psi_d > 0$ and $\psi_d - \sin\psi_d\cos\psi_d > 0$ on $(0, \pi/2)$, we have $\gamma_{\mathrm{split}}^{\mathrm{CVX}}(q) > 1$. Moreover, using $\frac{2}{1 + q} - 1 = \frac{1 - q}{1 + q} = \frac{\sin\psi_d\cos\psi_d}{\psi_d}$,
   $$\frac{2}{1 + q} - \gamma_{\mathrm{split}}^{\mathrm{CVX}}(q) = \cos\psi_d\left(\frac{\sin\psi_d}{\psi_d} - \frac{\sin\psi_d - \psi_d\cos\psi_d}{\psi_d - \sin\psi_d\cos\psi_d}\right) = \frac{\cos^2\psi_d\big(\psi_d^2 - \sin^2\psi_d\big)}{\psi_d\big(\psi_d - \sin\psi_d\cos\psi_d\big)} > 0.$$
   Combined with Part (1) and **Lemma L5**, this proves for all $q \in (0, 1)$:
   $$1 < \gamma_{\mathrm{split}}^{\mathrm{CVX}}(q) < \frac{2}{1 + q} < \gamma_{\mathrm{CVX}}^*(q) < \gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q) < 2 - q. \tag{3.3}$$

2. **Nonconvex $q$-PL**: At $L = L_{\max} = 1/\tilde{q}$, $A = 1 + \frac{1}{2\tilde{q}} = \frac{1}{\alpha_q}$ and $c = \tilde{q} = 1/L_{\max}$, so $c(L_{\max} - u) = \tilde{q}(L_{\max} - u) =: w \in (0, 1)$. Set $s_q := \sqrt{\alpha_q} \in (0, 1)$ and $\vartheta := \arccos w \in (0, \pi/2)$ (so $w = \cos\vartheta$, $\sqrt{1 - w^2} = \sin\vartheta$). Then $\bar{R}^2 = \frac{2(2\tilde{q} + 1 - w^2)}{\tilde{q}}$, $\bar{R}\sqrt{1 - \bar{R}'^2} = \sqrt{\bar{R}^2 - 4w^2} = \frac{2}{s_q}\sin\vartheta$, $\bar{R}\bar{R}' = 2\cos\vartheta$, $\Theta(u) = \frac{\vartheta}{s_q} - \frac{\pi}{2}$, and the first vertical tangent is $\vartheta_{\mathrm{cut}} = \frac{\pi}{2} s_q \in (0, \pi/2)$ (i.e., $w_{\mathrm{cut}} = \cos(\frac{\pi}{2} s_q)$). Setting $\beta := \frac{\vartheta}{s_q} \in (0, \pi/2)$, we have $T_x = -\cos\beta$, $T_y = \sin\beta$, and $\bar{\alpha} = \beta - \frac{\pi}{2} + \psi$ where $\sin\psi = \bar{R}' = \frac{2\cos\vartheta}{\bar{R}}$ and $\cos\psi = \frac{2\sin\vartheta}{s_q\bar{R}}$. Expanding $\bar{y}(u) = \bar{R}\sin(\beta - \frac{\pi}{2} + \psi)$ gives
   $$\Phi_{\mathrm{split}}^{\mathrm{NCVX}}(u) = \bar{y}(u) - w T_y(u) = \cos\vartheta\sin\beta - \frac{2}{s_q}\sin\vartheta\cos\beta = \cos\vartheta\cos\beta\left(\tan\beta - \frac{2\tan\vartheta}{s_q}\right). \tag{3.4}$$
   Thus on $\vartheta \in (0, \vartheta_{\mathrm{cut}})$, $\Phi_{\mathrm{split}}^{\mathrm{NCVX}}(u)$ has the exact sign of $h_{\mathrm{sp}}(\vartheta) := \frac{\vartheta}{s_q} - \arctan\!\left(\frac{2\tan\vartheta}{s_q}\right)$. Differentiating gives
   $$h_{\mathrm{sp}}'(\vartheta) = \frac{1}{s_q} - \frac{2 s_q(1 + \tan^2\vartheta)}{s_q^2 + 4\tan^2\vartheta} = \frac{2(2 - s_q^2)\tan^2\vartheta - s_q^2}{s_q(s_q^2 + 4\tan^2\vartheta)},$$
   which is strictly negative for $\tan^2\vartheta < \frac{s_q^2}{2(2 - s_q^2)}$ and strictly positive for $\tan^2\vartheta > \frac{s_q^2}{2(2 - s_q^2)}$ (noting that the unique turning point $\vartheta_{\min} := \arctan\!\big(\frac{s_q}{\sqrt{2(2 - s_q^2)}}\big)$ satisfies $\tan\vartheta_{\min} < \frac{s_q}{\sqrt{2}} < \frac{\pi}{2} s_q < \tan\vartheta_{\mathrm{cut}}$, so $\vartheta_{\min} \in (0, \vartheta_{\mathrm{cut}})$). Since $h_{\mathrm{sp}}(0) = 0$ and $h_{\mathrm{sp}}(\vartheta_{\mathrm{cut}}) = \frac{\pi}{2} - \arctan(\frac{2\tan(\frac{\pi}{2} s_q)}{s_q}) > 0$, $h_{\mathrm{sp}}$ has a **unique** root $\vartheta_d \in (0, \vartheta_{\mathrm{cut}})$, with $h_{\mathrm{sp}} < 0$ on $(0, \vartheta_d)$ and $h_{\mathrm{sp}} > 0$ on $(\vartheta_d, \vartheta_{\mathrm{cut}}]$. Equivalently, $u_d^* := \frac{1 - \cos\vartheta_d}{\tilde{q}} \in (0, s_{\mathrm{cut}}(L_{\max}))$ is the unique root of $\Phi_{\mathrm{split}}^{\mathrm{NCVX}}$ on $(0, s_{\mathrm{cut}}(L_{\max}))$ (with $\Phi_{\mathrm{split}}^{\mathrm{NCVX}} < 0$ on $(0, u_d^*)$ and $> 0$ on $(u_d^*, s_{\mathrm{cut}}(L_{\max})]$).

   Next, setting $w_d := \cos\vartheta_d$ and $\beta_d := \vartheta_d/s_q$, solving $1 + \gamma_{\mathrm{split}}^{\mathrm{NCVX}}(q) = 2 - \bar{x}(u_d^*) + w_d T_x(u_d^*) = \cos\vartheta_d\cos\beta_d + \frac{2}{s_q}\sin\vartheta_d\sin\beta_d > 0$ and adding $\Phi_{\mathrm{split}}^{\mathrm{NCVX}}(u_d^*)^2 = 0$ yields
   $$\big(1 + \gamma_{\mathrm{split}}^{\mathrm{NCVX}}(q)\big)^2 = \cos^2\vartheta_d + \frac{4}{\alpha_q}\sin^2\vartheta_d = 4 + \frac{2}{\tilde{q}} - \left(3 + \frac{2}{\tilde{q}}\right) w_d^2, \tag{3.5}$$
   i.e., $\gamma_{\mathrm{split}}^{\mathrm{NCVX}}(q) = \sqrt{4 + \frac{2}{\tilde{q}} - (3 + \frac{2}{\tilde{q}})w_d^2} - 1$.

   **Exact proof of $1 < \gamma_{\mathrm{split}}^{\mathrm{NCVX}}(q) < \frac{2}{1 + q} < \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q) < 2 - q$ for ALL $q \in (0, 1)$:**
   Define $\vartheta_1 := \arctan\!\left(\frac{\sqrt{3}\, s_q}{2\sqrt{1 - s_q^2}}\right)$ and $\vartheta_{\mathrm{targ}} := \arccos(1 - s_q^2)$ in $(0, \pi/2)$ (so $\cos\vartheta_{\mathrm{targ}} = 1 - \alpha_q = \frac{1 - q}{1 + q}$ and $\tan\vartheta_{\mathrm{targ}} = \frac{s_q\sqrt{2 - s_q^2}}{1 - s_q^2}$). Observe:
   - $\tan^2\vartheta_{\mathrm{targ}} - \tan^2\vartheta_1 = \frac{s_q^2(5 - s_q^2)}{4(1 - s_q^2)^2} > 0$, so $0 < \vartheta_1 < \vartheta_{\mathrm{targ}}$.
   - $\frac{d^2}{ds^2}\arccos(1 - s^2) = \frac{2s}{(2 - s^2)^{3/2}} > 0$ on $(0, 1)$, so $s \mapsto \arccos(1 - s^2)$ is strictly convex on $[0, 1]$ and agrees with the linear function $\frac{\pi}{2} s$ at $s = 0, 1$; hence $\vartheta_{\mathrm{targ}} < \frac{\pi}{2} s_q = \vartheta_{\mathrm{cut}}$.
   - Define $F_1(s) := \arctan\!\left(\frac{\sqrt{3}\, s}{2\sqrt{1 - s^2}}\right) - s\arctan\!\left(\frac{\sqrt{3}}{\sqrt{1 - s^2}}\right)$ and $F_2(s) := \arccos(1 - s^2) - s\arctan\!\left(\frac{2\sqrt{2 - s^2}}{1 - s^2}\right)$ on $(0, 1)$. Direct differentiation yields
     $$F_1''(s) = \frac{3\sqrt{3}\, s^3}{(1 - s^2)^{3/2}(4 - s^2)^2} > 0, \qquad F_2''(s) = -\frac{2s\big(9 - 2s^2 - s^4\big)}{(2 - s^2)^{3/2}(3 - s^2)^2} < 0 \qquad \forall\, s \in (0, 1).$$
     Since $F_1(0^+) = F_1(1^-) = 0$ and $F_2(0^+) = F_2(1^-) = 0$, strict convexity of $F_1$ gives $F_1(s_q) < 0$ and strict concavity of $F_2$ gives $F_2(s_q) > 0$.
   - Since $h_{\mathrm{sp}}(\vartheta_1) = F_1(s_q)/s_q < 0$ and $h_{\mathrm{sp}}(\vartheta_{\mathrm{targ}}) = F_2(s_q)/s_q > 0$ with $0 < \vartheta_1 < \vartheta_{\mathrm{targ}} < \vartheta_{\mathrm{cut}}$, the sign structure of $h_{\mathrm{sp}}$ forces $\vartheta_1 < \vartheta_d < \vartheta_{\mathrm{targ}} < \vartheta_{\mathrm{cut}}$.
   - From $\vartheta_d > \vartheta_1$: $\tan^2\vartheta_d > \frac{3\alpha_q}{4(1 - \alpha_q)} \iff \sin^2\vartheta_d > \frac{3\alpha_q}{4 - \alpha_q} \iff (1 + \gamma_{\mathrm{split}}^{\mathrm{NCVX}}(q))^2 > 4 \iff \gamma_{\mathrm{split}}^{\mathrm{NCVX}}(q) > 1$.
   - From $\vartheta_d < \vartheta_{\mathrm{targ}}$: $w_d = \cos\vartheta_d > \cos\vartheta_{\mathrm{targ}} = \frac{1 - q}{1 + q}$. Using the exact algebraic identity
     $$(2 + w)^2 - \left(4 + \frac{2}{\tilde{q}} - \left(3 + \frac{2}{\tilde{q}}\right)w^2\right) = \frac{2(w + 1)}{q}\big((1 + q)w - (1 - q)\big),$$
     evaluating at $w = \frac{1 - q}{1 + q}$ gives $4 + \frac{2}{\tilde{q}} - (3 + \frac{2}{\tilde{q}})(\frac{1 - q}{1 + q})^2 = (2 + \frac{1 - q}{1 + q})^2 = (1 + \frac{2}{1 + q})^2$. Strict decrease of (3.5) in $w_d$ therefore implies $\gamma_{\mathrm{split}}^{\mathrm{NCVX}}(q) < \frac{2}{1 + q}$, and **Lemma L5** completes
     $$1 < \gamma_{\mathrm{split}}^{\mathrm{NCVX}}(q) < \frac{2}{1 + q} < \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q) < 2 - q \qquad \forall\, q \in (0, 1). \tag{3.6}$$

3. **Exact Regime Trichotomy at $L = L_{\max}$ (Both Classes)**: For any $\gamma \in (1, 2 - q)$, $\chi_\gamma(u) = \chi_{\gamma_{\mathrm{split}}}(u) + (\gamma - \gamma_{\mathrm{split}}) N_x(u)$ with $N_x(u) > 0$ on $(0, s_{\mathrm{cut}}(L_{\max})]$ and $\chi_{\gamma_{\mathrm{split}}}(u_d^*) = 0$ (since $\bar{z}(u_d^*) - x_1(\gamma_{\mathrm{split}}) = w_d T(u_d^*) \perp N(u_d^*)$).
   - If $\gamma \in (1, \gamma_{\mathrm{split}}(q))$: $\chi_\gamma(u_d^*) < 0$, so by the single-root structure of $\chi_\gamma$, $u_d(\gamma) \in (0, u_d^*)$ exists; hence $\Phi_{\mathrm{split}}(u_d(\gamma)) < 0$, so $R_d(\gamma) < \tilde{q}(L_{\max} - u_d(\gamma))$ by (3.1) (**strict Branch B**).
   - If $\gamma = \gamma_{\mathrm{split}}(q)$: $u_d(\gamma) = u_d^*$ and $\Phi_{\mathrm{split}}(u_d^*) = 0$, so $R_d = \tilde{q}(L_{\max} - u_d^*)$ (**exact A/B interface**).
   - If $\gamma \in (\gamma_{\mathrm{split}}(q), 2 - q)$: $\chi_\gamma(u_d^*) > 0$, so either $u_d(\gamma)$ does not exist, or $u_d(\gamma) = s_{\mathrm{cut}}(L_{\max})$, or $u_d(\gamma) \in (u_d^*, s_{\mathrm{cut}}(L_{\max}))$ with $\Phi_{\mathrm{split}}(u_d(\gamma)) > 0 \implies R_d(\gamma) > \tilde{q}(L_{\max} - u_d(\gamma))$ (**strict Branch A**).

---

### 3.2. Exact $L$-Variations $\partial_L \bar{z}(s; L)$ and Boundary Identities at $L = L_{\max}$

Write $\lambda := \tilde{q} L \in (0, 1]$ and $w := \tilde{q}(L - s) \in (0, \lambda)$ for $s \in (0, L)$.

1. **Convex**: Differentiating (0.1) w.r.t. $L \in (0, L_{\max})$ gives $\partial_L \bar{x}_{\mathrm{cvx}}(s; L) = -\tilde{q} s = \sin\theta(s) - \sin\alpha_L$ and $\partial_L \bar{y}_{\mathrm{cvx}}(s; L) = \cos\alpha_L - \cos\theta(s)$, i.e., $\partial_L \bar{z}_{\mathrm{cvx}}(s; L) = T_{\mathrm{cvx}}(0) - T_{\mathrm{cvx}}(s)$, which extends continuously to $L = L_{\max}$ (giving the left-hand derivative $\partial_L^- \bar{z}_{\mathrm{cvx}}(s; L_{\max})$ by the Mean Value Theorem). Taking inner products with $T_{\mathrm{cvx}}(s)$ and $N_{\mathrm{cvx}}(s)$ yields:
   $$1 + \langle T_{\mathrm{cvx}}(s; L),\, \partial_L \bar{z}_{\mathrm{cvx}}(s; L) \rangle = \cos\big(\alpha_L - \theta(s)\big) = \lambda w + \sqrt{1 - \lambda^2}\sqrt{1 - w^2}, \tag{3.7}$$
   $$\langle N_{\mathrm{cvx}}(s; L),\, \partial_L \bar{z}_{\mathrm{cvx}}(s; L) \rangle = -\sin\big(\alpha_L - \theta(s)\big).$$
   At $L = L_{\max}$ ($\lambda = 1$, $\alpha_{L_{\max}} = \pi/2$):
   $$1 + \langle T_{\mathrm{cvx}}(s; L_{\max}),\, \partial_L^- \bar{z}_{\mathrm{cvx}}(s; L_{\max}) \rangle = w, \qquad \langle N_{\mathrm{cvx}}(s; L_{\max}),\, \partial_L^- \bar{z}_{\mathrm{cvx}}(s; L_{\max}) \rangle = -\cos\theta(s) = -\frac{\tilde{q}}{\kappa_{\mathrm{cvx}}(s; L_{\max})}.$$

2. **Nonconvex**: Define explicitly on $u \in [0, 1]$:
   $$G_0(u) := \frac{\arcsin u}{\sqrt{\alpha_q}} - \operatorname{atan2}\!\left(\sqrt{\alpha_q}\, u,\; \sqrt{1 - u^2}\right).$$
   Then $\bar{\alpha}(s; L) = G_0(c(L)L) - G_0(c(L)(L - s))$, where by **Lemma L2 Sec. 1.2**, $c(L) G_0'(c(L)\tau) = \frac{\sqrt{1 - \bar{R}'(L - \tau)^2}}{\bar{R}(L - \tau)}$ for $\tau \in [0, L)$. Differentiating $c(L) = \sqrt{\tilde{q}(\tilde{q} + \frac{1}{2})/A(L)}$ with $A(L) = 1 + \frac{\tilde{q}}{2} L^2$ gives $\frac{d}{dL}(c(L)L) = \frac{c(L)}{A(L)}$ and $\frac{d}{dL}(c(L)(L - s)) = \frac{c(L)(1 + \frac{\tilde{q}}{2} L s)}{A(L)}$, whence for $L \in (0, L_{\max})$ and $s \in (0, L)$:
   $$\partial_L \bar{R}(s; L) = \frac{2\tilde{q} s}{\bar{R}(s; L)}, \qquad \partial_L \bar{\alpha}(s; L) = \frac{\sqrt{1 - \lambda^2}}{2 A(L)} - \frac{1 + \frac{\tilde{q}}{2} L s}{A(L)}\cdot\frac{\sqrt{1 - \bar{R}'(s; L)^2}}{\bar{R}(s; L)}.$$
   Both derivatives extend continuously to $L = L_{\max}$ (giving $\partial_L^- \bar{z}(s; L_{\max})$ by the Mean Value Theorem). Using $\bar{R}^2 = 4 + \frac{2(\lambda^2 - w^2)}{\tilde{q}}$, $\bar{R}^2 - 4w^2 = \frac{2}{q}(2q + (1 - q)\lambda^2 - (1 + q)w^2)$, and $\partial_L \bar{z} = (\partial_L \bar{R})u_r + \bar{R}(\partial_L \bar{\alpha})u_\theta$ against $T = \bar{R}' u_r + \sqrt{1 - \bar{R}'^2}\, u_\theta$ and $N = -\sqrt{1 - \bar{R}'^2}\, u_r + \bar{R}' u_\theta$:
   $$1 + \langle T(s; L),\, \partial_L \bar{z}(s; L) \rangle = \underbrace{1 + \frac{4w(\lambda - w)}{\bar{R}^2} - \frac{1 + \frac{\tilde{q}}{2} L s}{A}\cdot\frac{\bar{R}^2 - 4w^2}{\bar{R}^2}}_{=\,\frac{\lambda w(1 + q)}{2q + (1 - q)\lambda^2}} + \frac{\sqrt{\bar{R}^2 - 4w^2}\,\sqrt{1 - \lambda^2}}{2 A}. \tag{3.8}$$
   At $L = L_{\max}$ ($\lambda = 1$, $A = \frac{2\tilde{q} + 1}{2\tilde{q}}$, $1 + \frac{\tilde{q}}{2}L_{\max} s = \frac{2\tilde{q} + 1 - w}{2\tilde{q}}$), the exact boundary identities match the convex case identically:
   $$1 + \langle T(s; L_{\max}),\, \partial_L^- \bar{z}(s; L_{\max}) \rangle = w, \tag{3.9}$$
   $$\langle N(s; L_{\max}),\, \partial_L^- \bar{z}(s; L_{\max}) \rangle = -\frac{\sqrt{1 - \bar{R}'^2}}{\bar{R}}\left[2(1 - w) + 2w\,\frac{2\tilde{q} + 1 - w}{2\tilde{q} + 1}\right] = -\frac{\tilde{q}\bar{R}\sqrt{1 - \bar{R}'^2}}{2\tilde{q} + 1} = -\frac{\tilde{q}}{\kappa(s; L_{\max})}. \tag{3.10}$$

---

### 3.3. Global $C^1$ Regularity on $(0, L_{\max}]$ and Exact Boundary Derivative $\partial_L^- R(\gamma, q, L_{\max})$

Fix $\gamma \in (1, 2 - q)$ and consider either class (with $s_{\mathrm{cut}}(L) := L$ for Convex and $s_{\mathrm{cut}}(L) \in (0, L)$ from L2 for Nonconvex). On $\mathcal{U} := \{(L, s) : L \in (0, L_{\max}],\; s \in (0, L)\}$, all geometric quantities $\bar{z}, T, N, \kappa, p, \chi, h'$ are $C^1$ up to the boundary $L = L_{\max}$ (for $s \in (0, L_{\max})$, $\bar{R}(s; L)$, $\bar{R}'(s; L) < 1$, $\theta(s; L) < \pi/2$, and $\kappa(s; L)$ are $C^\infty$ up to $L = L_{\max}$, while $\partial_L \bar{y}_{\mathrm{cvx}}$ and $\partial_L \bar{\alpha}$ extend continuously to $L = L_{\max}$ by Section 3.2; hence each extends to a $C^1$ map across $L = L_{\max}$ via the Whitney/Seeley reflection $F_{\mathrm{ext}}(L_{\max} + \tau, s) := 2 F(L_{\max}, s) - F(L_{\max} - \tau, s)$ for small $\tau > 0$, so the standard $C^1$ Implicit Function Theorem applies identically at $L_0 = L_{\max}$).

1. **Local Branch-A derivative**: At any $(L_0, s_0)$ with $0 < s_0 < s_{\mathrm{cut}}(L_0)$, $\chi(s_0; L_0) \ge 0$, and $h'(s_0; L_0) = 0$, we have $\partial_s h'(s_0; L_0) = 1 + \tilde{q} + \kappa(s_0; L_0)\chi(s_0; L_0) \ge 1 + \tilde{q} > 0$, yielding a unique local $C^1$ branch $s_A(L)$ with $h'(s_A(L); L) = 0$. Setting $E_A(L) := h(s_A(L); L)$ and $R_A(L) := E_A(L)/f_0(L)$, the Envelope Theorem ($\partial_s h = 0$) and $p(s_A; L) = \tilde{q}(L - s_A)$ give
   $$E_A'(L) = \tilde{q}(L - s_A)\big(1 + \langle T(s_A; L),\, \partial_L \bar{z}(s_A; L) \rangle\big) + \chi(s_A; L)\langle N(s_A; L),\, \partial_L \bar{z}(s_A; L) \rangle. \tag{3.11}$$
   At $L = L_{\max}$ (with $w := \tilde{q}(L_{\max} - s_A)$, $E_A(L_{\max}) = \frac{w^2}{2q} + \frac{1}{2}\chi^2$, $f_0(L_{\max}) = \frac{1}{2q}$, $f_0'(L_{\max}) = 1$), substituting (3.9)–(3.10) cancels $\frac{w^2}{2q}$ identically and yields
   $$R_A'(L_{\max}^-) = \frac{\big(w^2 - \frac{\tilde{q}\chi}{\kappa}\big)\frac{1}{2q} - \big(\frac{w^2}{2q} + \frac{1}{2}\chi^2\big)}{1/(4q^2)} = -2q\,\chi(s^*)\left(\frac{\tilde{q}}{\kappa(s^*)} + q\,\chi(s^*)\right). \tag{3.12}$$

2. **Local Branch-B derivative**: At any $(L_0, u_0)$ with $0 < u_0 < s_{\mathrm{cut}}(L_0)$ and $\chi(u_0; L_0) = 0$, we have $\partial_u \chi(u_0; L_0) = -\kappa(u_0; L_0) R_d(L_0) < 0$, yielding a unique local $C^1$ branch $u_B(L)$ with $\chi(u_B(L); L) = 0$. Setting $R_d(L) := p(u_B(L); L)$, $D(L) := R_d(L) + L - u_B(L)$, $E_B(L) := \frac{q}{2} D(L)^2$, and $R_B(L) := E_B(L)/f_0(L)$, differentiating $D(L)$ using $\partial_u p(u_B; L) = 1 + \kappa\chi = 1$ and $\langle \bar{z} - x_1, \partial_L T \rangle = R_d\langle T, \partial_L T \rangle = 0$ cancels $u_B'(L)$ identically:
   $$D'(L) = 1 + \langle T(u_B; L),\, \partial_L \bar{z}(u_B; L) \rangle, \qquad E_B'(L) = q D(L)\big(1 + \langle T(u_B; L),\, \partial_L \bar{z}(u_B; L) \rangle\big), \tag{3.13}$$
   $$R_B'(L) = \frac{q D(L)}{2 f_0(L)^2}\Big[2 f_0(L)\big(1 + \langle T(u_B; L),\, \partial_L \bar{z}(u_B; L) \rangle\big) - D(L)\,\tilde{q} L\Big]. \tag{3.14}$$
   At $L = L_{\max}$ ($f_0(L_{\max}) = \frac{1}{2q}$, $\tilde{q} L_{\max} = 1$, $w_d = \tilde{q}(L_{\max} - u_d)$, $D = R_d + w_d/\tilde{q}$), substituting (3.9) gives $2 f_0(L_{\max}) w_d - D = \frac{w_d}{q} - (R_d + \frac{1 - q}{q} w_d) = w_d - R_d$, hence
   $$R_B'(L_{\max}^-) = 2 q^3 D\,(w_d - R_d). \tag{3.15}$$

3. **$C^1$ regularity of $R(\gamma, q, \cdot)$ at EVERY $L_0 \in (0, L_{\max}]$**:
   - *Strict Branch B* ($u_d(L_0) \in (0, s_{\mathrm{cut}}(L_0))$ and $R_d(L_0) < \tilde{q}(L_0 - u_d(L_0))$): By continuity of $u_B(L) \in (0, s_{\mathrm{cut}}(L))$ and $R_d(L) < \tilde{q}(L - u_B(L))$, $R(L) = R_B(L)$ on a neighborhood of $L_0$ in $(0, L_{\max}]$, hence $C^1$ with $R'(L_0) = R_B'(L_0)$.
   - *Strict Branch A* (either $u_d(L_0)$ does not exist, or $u_d(L_0) = s_{\mathrm{cut}}(L_0)$, or $u_d(L_0) \in (0, s_{\mathrm{cut}}(L_0))$ with $R_d(L_0) > \tilde{q}(L_0 - u_d(L_0))$): Here $0 < s^*(L_0) < s_{\mathrm{cut}}(L_0)$, $h'(s^*(L_0); L_0) = 0$, and $\chi(s^*(L_0); L_0) > 0$. By continuity of the local $C^1$ branch $s_A(L)$, $s_{\mathrm{cut}}(L)$, and $\chi(s_A(L); L)$ on a neighborhood $I_1$ of $L_0$, we have $0 < s_A(L) < s_{\mathrm{cut}}(L)$ and $\chi(s_A(L); L) > 0$ for all $L \in I_1 \cap (0, L_{\max}]$. By the single-root structure of $\chi(\cdot; L)$ on $(0, s_{\mathrm{cut}}(L)]$, $\chi(s_A(L); L) > 0$ forces $\chi(\cdot; L) > 0$ on $(0, s_A(L)]$ and hence $u_{\max}(L) > s_A(L)$; strict convexity $h''(\cdot; L) = 1 + \tilde{q} + \kappa\chi > 0$ on $(0, u_{\max}(L))$ then yields $h'(u_{\max}(L); L) > h'(s_A(L); L) = 0$, which automatically excludes Branch B (since $h'(u_d(L); L) = R_d(L) - \tilde{q}(L - u_d(L)) > 0$ whenever $u_d(L) < s_{\mathrm{cut}}(L)$ exists) and uniquely identifies $s^*(L) = s_A(L)$ and $R(L) = R_A(L)$ on $I_1 \cap (0, L_{\max}]$. Hence $R$ is $C^1$ at $L_0$ with $R'(L_0) = R_A'(L_0)$.
   - *Exact A/B Interface* ($u_d(L_0) \in (0, s_{\mathrm{cut}}(L_0))$ and $R_d(L_0) = \tilde{q}(L_0 - u_d(L_0)) =: w_0$): Both local $C^1$ branches $s_A(L)$ and $u_B(L)$ exist on a common neighborhood $I_2 \cap (0, L_{\max}]$ with $s_A(L_0) = u_B(L_0) =: s_0$, $R_A(L_0) = R_B(L_0)$, and—since $\chi(s_0; L_0) = 0$ and $q D(L_0) = q(w_0 + w_0/\tilde{q}) = w_0$—exact equality of derivatives $E_A'(L_0) = E_B'(L_0)$ from (3.11) and (3.13), hence $R_A'(L_0) = R_B'(L_0)$. Choosing $\delta > 0$ so that $h''(\cdot; L) > 0$ on $[s_0 - \delta, s_0 + \delta]$ and shrinking $I_2$ so $s_A(L), u_B(L) \in (s_0 - \delta, s_0 + \delta) \subset (0, s_{\mathrm{cut}}(L))$, any $L \in I_2 \cap (0, L_{\max}]$ with $h'(u_B(L); L) > 0$ has $s_A(L) < u_B(L) = u_{\max}(L)$ (so $R(L) = R_A(L)$), while $h'(u_B(L); L) \le 0$ gives $R(L) = R_B(L)$. Because $R(L) \in \{R_A(L), R_B(L)\}$ and $R_A, R_B \in C^1$ match in value and first derivative at $L_0$, $R$ is differentiable at $L_0$ (left-differentiable at $L_0 = L_{\max}$) with $R'(L_0) = R_A'(L_0) = R_B'(L_0)$. Moreover, at every $L \in I_2 \cap (0, L_{\max}]$, whichever of the three exhaustive cases holds, $R'(L) \in \{R_A'(L), R_B'(L)\}$, both of which converge to $R'(L_0)$ as $L \to L_0$; hence $R'$ is continuous at $L_0$.

**Exact Regime-Split & $L$-Detachment Identity.** Combining Section 3.1 with (3.12) and (3.15) proves for BOTH Convex and Nonconvex $q$-PL and every $q \in (0, 1)$:
$$\partial_L^- R(\gamma, q, L_{\max}) = \begin{cases} 2 q^3 D\,(w_d - R_d) > 0, & \gamma \in \big(1, \gamma_{\mathrm{split}}(q)\big), \\ 0, & \gamma = \gamma_{\mathrm{split}}(q), \\ -2 q\,\chi(s^*)\!\left(\dfrac{\tilde{q}}{\kappa(s^*)} + q\,\chi(s^*)\right) < 0, & \gamma \in \big(\gamma_{\mathrm{split}}(q), 2 - q\big). \end{cases} \tag{3.16}$$
Hence $\gamma_{\mathrm{detach}}(q) \equiv \gamma_{\mathrm{split}}(q)$ identically for all $q \in (0, 1)$. For $0 < L < (1 - q)(\gamma - 1)$, the triangle inequality gives $R_d \ge \|x_1\|_2 - \|\bar{z}(u_d)\|_2 \ge \gamma - 1 - L > \tilde{q} L \ge \tilde{q}(L - u_d)$ whenever $u_d$ exists, excluding Branch B; hence both classes lie in Branch A with $0 < s^* < L$ and $\|\bar{z}(s^*)\|_2 \le s^* < L \to 0$, yielding $E_{\mathrm{exact}}(\gamma, q, L) = \frac{\tilde{q}}{2}(L - s^*)^2 + \frac{1}{2}\|\bar{z}(s^*) - x_1\|_2^2 \to \frac{1}{2}(\gamma - 1)^2$ and $R(\gamma, q, L) \to (\gamma - 1)^2 = R(\gamma, q, 0)$ as $L \to 0^+$ (and identically for $E_{\mathrm{exact}}^{\mathrm{cvx}}$ and $R^{\mathrm{CVX}}$). Therefore $R(\gamma, q, \cdot)$ is continuous on $[0, L_{\max}]$ and attains its maximum, and for every $\gamma \in (\gamma_{\mathrm{split}}(q), 2 - q)$ the strict inequality $\partial_L^- R(\gamma, q, L_{\max}) < 0$ forces every global maximizer $L^* \in \arg\max_{L \in [0, L_{\max}]} R(\gamma, q, L)$ to satisfy $L^* < L_{\max}$ strictly.

---

### 3.4. Strict Monotonicity of $L \mapsto R(\gamma, q, L)$ on the Entire Branch-B Region

At any Branch-B point $L \in (0, L_{\max})$ ($\lambda = \tilde{q} L \in (0, 1)$) where $u_d \in (0, s_{\mathrm{cut}}(L))$ and $R_d \le w := \tilde{q}(L - u_d) \in (0, \lambda)$, we have $D = R_d + w/\tilde{q} \le w(1 + 1/\tilde{q}) = w/q$. Substituting $D \le w/q$ into (3.14) gives
$$R'(\gamma, q, L) = R_B'(L) \ge \frac{q D}{2 f_0(L)^2}\, M_{\mathrm{ray}}(\lambda, w), \qquad M_{\mathrm{ray}}(\lambda, w) := 2 f_0(L)\big(1 + \langle T(u_d; L),\, \partial_L \bar{z}(u_d; L) \rangle\big) - \frac{w}{q}\lambda.$$
We verify $M_{\mathrm{ray}}(\lambda, w) > 0$ for all $q \in (0, 1)$ and all $0 < w < \lambda < 1$:
- **Convex**: Substituting $2 f_0(L) = 1 + \frac{\lambda^2}{\tilde{q}}$, $\frac{1}{q} = 1 + \frac{1}{\tilde{q}}$, and (3.7) yields
  $$M_{\mathrm{ray}}^{\mathrm{CVX}}(\lambda, w) = \frac{\sqrt{1 - \lambda^2}}{\tilde{q}}\Big[(\tilde{q} + \lambda^2)\sqrt{1 - w^2} - \lambda w\sqrt{1 - \lambda^2}\Big] > 0,$$
  since $0 < w < \lambda < 1$ implies $\sqrt{1 - w^2} > \sqrt{1 - \lambda^2} > 0$ and $\tilde{q} + \lambda^2 > \lambda^2 > \lambda w$.
- **Nonconvex**: Substituting $2 f_0(L) = \frac{q + (1 - q)\lambda^2}{q}$ and (3.8) yields $M_{\mathrm{ray}}^{\mathrm{NCVX}}(\lambda, w) = T_{\mathrm{rad}} - T_{\mathrm{lin}}$, where
  $$T_{\mathrm{lin}} := \frac{\lambda w(1 - \lambda^2)(1 - q)}{2q + (1 - q)\lambda^2} > 0, \qquad T_{\mathrm{rad}} := 2 f_0(L)\,\frac{\sqrt{\bar{R}^2 - 4 w^2}\,\sqrt{1 - \lambda^2}}{2 A} > 0.$$
  Direct algebraic expansion gives the exact positive-sum identity:
  $$T_{\mathrm{rad}}^2 - T_{\mathrm{lin}}^2 = \frac{1 - \lambda^2}{q\big(2q + (1 - q)\lambda^2\big)}\Big[q(1 - \lambda^2)\big(2q + 3(1 - q)\lambda^2\big) + (\lambda^2 - w^2)\big(q(1 + q) + \lambda^2(1 - q)(2 + q)\big)\Big] > 0,$$
  so $T_{\mathrm{rad}} > T_{\mathrm{lin}}$ and hence $M_{\mathrm{ray}}^{\mathrm{NCVX}}(\lambda, w) > 0$.

Therefore, in both Convex and Nonconvex $q$-PL, $R'(\gamma, q, L) > 0$ holds strictly at every interior Branch-B point $L \in (0, L_{\max})$ (and at $L = L_{\max}^-$ whenever $\gamma \in (1, \gamma_{\mathrm{split}}(q))$ by (3.16)), so $L \mapsto R(\gamma, q, L)$ is strictly increasing on every subinterval of $(0, L_{\max}]$ contained in Branch B. $\blacksquare$

---

## MAIN: Exact Worst-Case Single-Step PL Contraction Rate (Master Synthesis)

**Statement**: Fix q in (0, 1) and set tilde{q} := q/(1 - q) > 0, alpha_q := 2*q/(1 + q) in (0, 1), and omega_q := 1/sqrt(alpha_q) = sqrt((1 + q)/(2*q)) > 1. For every integer d >= 1, let F_q^{PL}(R^d) denote the class of everywhere Frechet differentiable functions f: R^d -> R satisfying inf_{x in R^d} f(x) = 0, global 1-smoothness ||grad f(x) - grad f(y)||_2 <= ||x - y||_2 for all x, y in R^d, and the global q-PL inequality ||grad f(x)||_2^2 >= 2*q*f(x) for all x in R^d; let F_q^{PL,cvx}(R^d) subset F_q^{PL}(R^d) denote its convex subclass. For every gamma in (0, 2), define the exact worst-case single-step gradient-descent contraction factor rho_PL(gamma, q) := sup{f(x_0 - gamma*grad f(x_0))/f(x_0) | d in Z_{>= 1}, f in F_q^{PL}(R^d), x_0 in R^d, f(x_0) > 0}, its dimension-d restriction rho_PL^{(d)}(gamma, q), and its convex restriction rho_PL^{cvx}(gamma, q).

For every (q, gamma) in (0, 1) x (1, 2 - q) and L in (0, 1/tilde{q}], let A(L) := 1 + (tilde{q}/2)*L^2, c(L) := sqrt(tilde{q}*(tilde{q} + 1/2)/A(L)), R_bar(s; L) := 2*sqrt(A(L) - (tilde{q}/2)*(L - s)^2), F_L(tau) := arcsin(c(L)*tau)/sqrt(alpha_q) - atan2(sqrt(alpha_q)*c(L)*tau, sqrt(1 - c(L)^2*tau^2)), alpha_bar(s; L) := F_L(L) - F_L(L - s), Delta_phi(s; L) := arcsin(c(L)*L) - arcsin(c(L)*(L - s)), and z_bar(s; L) := (2 - R_bar(s; L)*cos(alpha_bar(s; L)), R_bar(s; L)*sin(alpha_bar(s; L))) with unit tangent T(s; L), clockwise-inward unit normal N(s; L), heading angle Theta(s; L) := omega_q*Delta_phi(s; L) - arcsin(tilde{q}*L), and unique first vertical tangent s_cut(L) in (0, L) solving Theta(s_cut(L); L) = 0. With x_1 := (1 - gamma, 0), chi(u; L) := <z_bar(u; L) - x_1, N(u; L)>, h(s; L) := (tilde{q}/2)*(L - s)^2 + (1/2)*||z_bar(s; L) - x_1||_2^2, and u_d(L) denoting the unique root (if any) of chi(.; L) on (0, s_cut(L)] (with R_d(L) := ||z_bar(u_d(L); L) - x_1||_2), define E_exact(gamma, q, L) by: [Branch B — Detachment/Tangent Ray] if u_d(L) in (0, s_cut(L)) exists and R_d(L) <= tilde{q}*(L - u_d(L)), set u_0(L) := u_d(L), s*(L) := (tilde{q}*L + u_d(L) - R_d(L))/(1 + tilde{q}) in [u_d(L), s_cut(L)), and E_exact(gamma, q, L) := (q/2)*(R_d(L) + L - u_d(L))^2; [Branch A — Pure Sphere] otherwise, let s*(L) in (0, min(u_d(L), s_cut(L))) (taking the upper endpoint to be s_cut(L) when u_d(L) does not exist) be the unique root of h_s(s; L) = -tilde{q}*(L - s) + <z_bar(s; L) - x_1, T(s; L)> = 0, and set u_0(L) := s*(L) and E_exact(gamma, q, L) := h(s*(L); L). Extend continuously to L = 0 by E_exact(gamma, q, 0) := (1/2)*(gamma - 1)^2, and define R(gamma, q, L) := E_exact(gamma, q, L)/(1/2 + (tilde{q}/2)*L^2) on [0, 1/tilde{q}]. Then:

(I) Exact Variational Formula, All-d Upper Bound, and Exact d = 2 Attainment: For every (q, gamma) in (0, 1) x (1, 2 - q) and every integer d >= 2,
    rho_PL(gamma, q) = rho_PL^{(d)}(gamma, q) = Phi(gamma, q) := max_{L in [0, 1/tilde{q}]} E_exact(gamma, q, L)/(1/2 + (tilde{q}/2)*L^2).
Specifically: (1) for every d >= 1, every f in F_q^{PL}(R^d), and every x_0 in R^d with f(x_0) > 0, f(x_0 - gamma*grad f(x_0))/f(x_0) <= Phi(gamma, q) (Lemmas L1-L3); and (2) the maximum over L in [0, 1/tilde{q}] is attained at some L* in [0, 1/tilde{q}] and achieved identically by an explicit closed-form function f* in F_q^{PL}(R^2) (f_{q, L*, u_0(L*)} from Lemma L4 if L* > 0, or f*(x_1, x_2) = (1/2)*x_1^2 if L* = 0), lifting trivially to every d >= 2.

(II) Exact Three-Phase Structure Across gamma in (0, 2) and Algebraic Critical Boundaries: For every q in (0, 1), define the exact algebraic step sizes gamma_cusp(q) := 2/(1 + q), gamma_crit^{CVX}(q) := (2*q - 1 + sqrt(1 + 4*q - 4*q^2))/(2*q), and gamma_crit^{NCVX}(q) := (1 + sqrt((9 - 7*q)/(1 + q)))/2 (the unique roots in (1, 2 - q) of P_{cvx}(gamma, q) := q*gamma^2 + (1 - 2*q)*gamma - 2*(1 - q) = 0 and P_{ncvx}(gamma, q) := (1 + q)*gamma^2 - (1 + q)*gamma - 2*(1 - q) = 0, respectively). They satisfy the strict ordering 1 < gamma_cusp(q) < gamma_crit^{CVX}(q) < gamma_crit^{NCVX}(q) < 2 - q < 2 everywhere on (0, 1) and partition (0, 2) into exactly three phases:
  - Phase I (gamma in (0, 1]): rho_PL(gamma, q) = rho_PL^{cvx}(gamma, q) = (1 - gamma*q)^2 = max{1 - gamma*q, gamma - 1}^2.
  - Phase II (gamma in (1, gamma_crit^{NCVX}(q))): rho_PL(gamma, q) = Phi(gamma, q) > max{1 - gamma*q, gamma - 1}^2 strictly everywhere on this open phase, joining continuously to Phase I as gamma -> 1+ via (1 - gamma*q)^2 < Phi(gamma, q) <= (1 - (2 - gamma)*q)^2 and to Phase III as gamma -> gamma_crit^{NCVX}(q)- via (gamma - 1)^2 < Phi(gamma, q) <= (gamma - 1)^2 + gamma*(1 - q)*(-P_{ncvx}(gamma, q))/((1 + q)*gamma + 1 - q).
  - Phase III (gamma in [gamma_crit^{NCVX}(q), 2)): rho_PL(gamma, q) = rho_PL^{cvx}(gamma, q) = (gamma - 1)^2 = max{1 - gamma*q, gamma - 1}^2 (and in particular Phi(gamma, q) = (gamma - 1)^2 on [gamma_crit^{NCVX}(q), 2 - q), attained at L* = 0), while rho_PL^{cvx}(gamma, q) = (gamma - 1)^2 holds already on [gamma_crit^{CVX}(q), 2).

(III) Global Refutation of the 1D Quadratic Rate, Sharp Dimension Threshold d = 2, and Nonconvex-vs-Convex Separation:
  1. The 1D quadratic rate conjecture rho_PL(gamma, q) = max{1 - gamma*q, gamma - 1}^2 is FALSE across the entire open region {(q, gamma) in (0, 1) x (1, 2 - q) : gamma < gamma_crit^{NCVX}(q)} (including globally C^3(R^2) strictly convex counterexamples for all gamma in (1, 2/(1 + q)] and Tier-1 Dual-Stack zero-float rational d = 2 witnesses across all Phase II sub-regimes in Lemmas L5-L6), whereas it is EXACT in dimension d = 1 for all (q, gamma) in (0, 1) x (0, 2): rho_PL^{(1)}(gamma, q) = max{1 - gamma*q, gamma - 1}^2. Thus d = 2 is the exact sharp dimension threshold.
  2. Strict nonconvex-vs-convex separation holds for every q in (0, 1) across the entire nonempty interval [gamma_crit^{CVX}(q), gamma_crit^{NCVX}(q)): rho_PL(gamma, q) = Phi(gamma, q) > (gamma - 1)^2 = rho_PL^{cvx}(gamma, q), certified in zero-float rational arithmetic at (q, gamma) = (1/2, 71/50) where rho_PL^{cvx}(71/50, 1/2) = 0.1764 < 0.188811 < Phi(71/50, 1/2) in [0.1919430762, 0.1919430899].

(IV) Envelope-Theorem First-Order Characterization and Algebraic vs. Transcendental Structure: For every (q, gamma) in (0, 1) x (1, 2 - q), R(gamma, q, .) belongs to C^1([0, 1/tilde{q}]) with:
  1. Unified Envelope-Theorem derivative on (0, 1/tilde{q}) (including across Branch-A/Branch-B interfaces):
     dE_exact/dL = tilde{q}*(L - s*(L))*cos(Delta_phi(u_0(L); L)) - sqrt(alpha_q)*chi(u_0(L); L)*sin(Delta_phi(u_0(L); L)),
     dR/dL = 2*((1 + tilde{q}*L^2)*(dE_exact/dL) - 2*tilde{q}*L*E_exact)/(1 + tilde{q}*L^2)^2,
     simplifying in Branch B (with D(L) := R_d(L) + L - u_d(L)) to dE_exact/dL = q*D(L)*cos(Delta_phi(u_d(L); L)) and dR/dL = 2*q*D(L)*((1 + tilde{q}*L^2)*cos(Delta_phi(u_d(L); L)) - tilde{q}*L*D(L))/(1 + tilde{q}*L^2)^2 > 2*q*D(L)*(1 - (tilde{q}*L)^2)/(1 + tilde{q}*L^2)^2 > 0 strictly at every interior Branch-B point L in (0, 1/tilde{q}); with right-endpoint left-hand derivative R'_-(1/tilde{q}) = 2*q^3*D(1/tilde{q})*(1 - tilde{q}*u_d(1/tilde{q}) - R_d(1/tilde{q})) >= 0 when L = 1/tilde{q} lies in Branch B, and — setting s_* := s*(1/tilde{q}) in (0, 1/tilde{q}) and chi_s := chi(s_*; 1/tilde{q}) > 0 — R'_-(1/tilde{q}) = -2*q^2*chi_s*((sqrt(alpha_q)/q)*sqrt(tilde{q}*s_* * (2 - tilde{q}*s_*)) + chi_s) < 0 when L = 1/tilde{q} lies in strict Branch A; and, setting beta(gamma, q) := -gamma*q*P_{ncvx}(gamma, q)/((1 - q)*((1 + q)*gamma + 1 - q)), with left-endpoint expansion dR/dL = 2*beta(gamma, q)*L + O(L^3) -> 0 = R'_+(0) as L -> 0+.
  2. Exhaustive Maximizer Dichotomy & Exact Algebraic vs. Transcendental Reduction in Phase II (gamma in (1, gamma_crit^{NCVX}(q))): Every global maximizer L* > 0 is either:
     - [Type I — Boundary Detachment] L* = 1/tilde{q} in Branch B: the right endpoint L = 1/tilde{q} lies in Branch B (with R'_-(1/tilde{q}) >= 0, a necessary condition for Type I) if and only if gamma + 1 < 2*omega_q*sin(pi/(2*omega_q)) and the unique root phi_d in (0, pi/(2*omega_q)) of sin(omega_q*phi_d)/sin(phi_d) = 2*omega_q/(gamma + 1) satisfies cos(phi_d) <= (gamma + 1)*cos(omega_q*phi_d) — equivalently, gamma in (1, gamma_sat(q)] where gamma_sat(q) := cos(phi_sat)/cos(omega_q*phi_sat) - 1 with phi_sat in (0, pi/(2*omega_q)) uniquely solving tan(omega_q*phi_sat) = 2*omega_q*tan(phi_sat) — in which case R(gamma, q, 1/tilde{q}) = [(1 + q)*cos(phi_d) - q*(gamma + 1)*cos(omega_q*phi_d)]^2 (reducing to a scalar Chebyshev algebraic equation on rational-frequency slices omega_q in Q_{>1}, e.g. R(gamma, 1/7, 6) = ((gamma^2 + 2*gamma + 9)/(7*(gamma + 1)))^2 on (1, sqrt(6) - 1] and R(gamma, 1/17, 16) = (gamma + 7)^3/(289*(gamma + 1)) on (1, 3/2], and a scalar transcendental equation for irrational omega_q), and L* = 1/tilde{q} is constructively proved to be the unique global maximizer (attaining Phi(gamma, q) = R(gamma, q, 1/tilde{q})) for all gamma in (1, 1 + eps_glob(q)) for an explicit eps_glob(q) > 0; or
     - [Type II — Interior Pure-Sphere Stationary Maximizer] L* in (0, 1/tilde{q}) in strict Branch A solving the coupled two-variable stationary system {h_s(s*; L*) = 0, dR/dL(gamma, q, L*) = 0} (which reduces to a purely algebraic Chebyshev-radical coupled system in (L*, s*) on rational-frequency slices omega_q in Q_{>1}, and is a coupled transcendental system mixing incommensurable circular frequencies Delta_phi and omega_q*Delta_phi for irrational omega_q). Type II is necessarily forced (every global maximizer is of Type II) whenever L = 1/tilde{q} lies in strict Branch A — equivalently for all gamma in (gamma_sat(q), gamma_crit^{NCVX}(q)), where the universal threshold ordering 1 < 1 + eps_glob(q) <= gamma_sat(q) < 2/(1 + q) < gamma_crit^{CVX}(q) < gamma_crit^{NCVX}(q) < 2 - q holds for every q in (0, 1), proving that Type II is mandatory across all of [2/(1 + q), gamma_crit^{NCVX}(q)) and both Type I and Type II regimes are nonempty for every q in (0, 1).

**Strategy**: Blind-Verified Analytic / Symbolic Closure

# Proof of Master Theorem MAIN: Exact Worst-Case Single-Step PL Contraction Rate

Throughout, fix $q \in (0, 1)$ and set
$$
\tilde{q} := \frac{q}{1 - q} > 0, \qquad \alpha_q := \frac{2q}{1 + q} = \frac{2\tilde{q}}{2\tilde{q} + 1} \in (0, 1), \qquad \omega_q := \frac{1}{\sqrt{\alpha_q}} = \sqrt{\frac{1 + q}{2q}} > 1,
$$
so that $1 + \tilde{q} = \frac{1}{1 - q}$, $\frac{\tilde{q}}{1 + \tilde{q}} = q$, $\frac{1}{1 + \tilde{q}} = 1 - q$, $1 - \alpha_q = \frac{1}{2\tilde{q} + 1}$, and $\omega_q^2 = \frac{2\tilde{q} + 1}{2\tilde{q}}$.

---

## Section 0. Preliminaries and Exact Parameter-Geometric Setup

For any $(q, \gamma) \in (0, 1) \times (1, 2 - q)$ and any $L \in (0, 1/\tilde{q}]$, recall from **Lemma L2** the constants
$$
A(L) := 1 + \frac{\tilde{q}}{2} L^2 > 1, \qquad c(L) := \sqrt{\frac{\tilde{q}(\tilde{q} + \frac{1}{2})}{A(L)}} = \sqrt{\frac{\tilde{q}(2\tilde{q} + 1)}{2 A(L)}} > 0,
$$
satisfying $0 < c(L) L \le 1$, $1 - c(L)^2 L^2 = \frac{1 - (\tilde{q} L)^2}{A(L)} \ge 0$ (with equality if and only if $L = 1/\tilde{q}$), $\sqrt{\alpha_q}\, c(L) = \frac{\tilde{q}}{\sqrt{A(L)}}$, and $\frac{c(L)(1 - \alpha_q)}{\sqrt{\alpha_q}} = \frac{1}{2\sqrt{A(L)}}$. For $s \in [0, L]$ with $\tau := L - s \in [0, L]$, **Lemma L2** defines:
- Radius $\bar{R}(s; L) := 2\sqrt{A(L) - \frac{\tilde{q}}{2}(L - s)^2} = 2\sqrt{1 + \frac{\tilde{q}}{2} s(2L - s)} \ge 2$, with $\bar{R}_s(s; L) = \frac{2\tilde{q}\tau}{\bar{R}(s; L)} \in [0, 1]$ (strictly decreasing in $s$ on $[0, L]$, strictly in $(0, 1)$ on $(0, L)$) and $1 - \bar{R}_s(s; L)^2 = \frac{4 A(L)(1 - c(L)^2\tau^2)}{\bar{R}(s; L)^2}$;
- Phase advance $\Delta\phi(s; L) := \arcsin(c(L) L) - \arcsin(c(L)(L - s)) \in [0, \frac{\pi}{2}]$ (strictly in $(0, \frac{\pi}{2})$ for all $s \in (0, L)$ and all $L \in (0, 1/\tilde{q}]$);
- Polar angle $\bar{\alpha}(s; L) := F_L(L) - F_L(L - s)$ where $F_L(\tau) := \frac{\arcsin(c(L)\tau)}{\sqrt{\alpha_q}} - \operatorname{atan2}\!\big(\sqrt{\alpha_q}\, c(L)\tau,\, \sqrt{1 - c(L)^2\tau^2}\big)$ (continuous up to $c(L)\tau = 1$ with value $\frac{\pi}{2}(\omega_q - 1)$), satisfying $\bar{\alpha}_s(s; L) = \frac{\sqrt{1 - \bar{R}_s(s; L)^2}}{\bar{R}(s; L)} > 0$ on $(0, L]$;
- Unit-speed obstacle curve $\bar{z}(s; L) := \big(2 - \bar{R}(s; L)\cos\bar{\alpha}(s; L),\, \bar{R}(s; L)\sin\bar{\alpha}(s; L)\big) \in C^1([0, L]) \cap C^\infty((0, L])$ with $\bar{z}(0; L) = (0, 0)$;
- Tangent turning angle $\Theta(s; L) := \bar{\alpha}(s; L) - \arcsin(\bar{R}_s(s; L)) = \omega_q \Delta\phi(s; L) - \arcsin(\tilde{q} L)$ (using $\frac{\sqrt{\alpha_q} c\tau}{\sqrt{1 - c^2\tau^2}} = \frac{\bar{R}_s}{\sqrt{1 - \bar{R}_s^2}} = \tan(\arcsin\bar{R}_s)$ for $c\tau < 1$, extending continuously to $\frac{\pi}{2}$ at $c\tau = 1$), unit tangent $T(s; L) = (\sin\Theta(s; L), \cos\Theta(s; L))$, clockwise-inward unit normal $N(s; L) = (\cos\Theta(s; L), -\sin\Theta(s; L))$, and positive curvature $\kappa(s; L) = \Theta_s(s; L) = \frac{2\tilde{q} + 1}{\bar{R}(s; L)\sqrt{1 - \bar{R}_s(s; L)^2}} = \frac{c(L)}{\sqrt{\alpha_q}\sqrt{1 - c(L)^2\tau^2}} > 0$ on $(0, L]$;
- Unique first vertical tangent $s_{\mathrm{cut}}(L) \in (0, L)$ solving $\Theta(s_{\mathrm{cut}}(L); L) = 0$ (explicitly $s_{\mathrm{cut}}(L) = 2L\sin^2(\frac{\delta}{2}) + \frac{\sqrt{1 - c(L)^2 L^2}}{c(L)}\sin\delta$ with $\delta := \sqrt{\alpha_q}\arcsin(\tilde{q} L)$ from **Lemma L4** eq. (0.2)), with $\Theta(s; L) \in (-\frac{\pi}{2}, 0)$ and $T_x(s; L) < 0 < T_y(s; L) = N_x(s; L)$ on $(0, s_{\mathrm{cut}}(L))$, and $\bar{y}(s_{\mathrm{cut}}(L); L) = 2\tilde{q}(L - s_{\mathrm{cut}}(L))$.

Setting $x_1 := (1 - \gamma, 0)$, $p(u; L) := \langle \bar{z}(u; L) - x_1, T(u; L) \rangle$, $\chi(u; L) := \langle \bar{z}(u; L) - x_1, N(u; L) \rangle$, and $h(s; L) := \frac{\tilde{q}}{2}(L - s)^2 + \frac{1}{2}\|\bar{z}(s; L) - x_1\|_2^2$, **Lemma L2** proves that on $(0, s_{\mathrm{cut}}(L)]$, $\chi(\cdot; L)$ has at most one root $u_d(L)$ (with $\chi > 0$ on $(0, u_d(L))$, $\chi < 0$ on $(u_d(L), s_{\mathrm{cut}}(L)]$, and $p(u_d(L); L) = R_d(L) := \|\bar{z}(u_d(L); L) - x_1\|_2 > 0$), partitioning all $(q, \gamma, L) \in (0, 1) \times (1, 2 - q) \times (0, 1/\tilde{q}]$ into two exhaustive, mutually exclusive branches:
- **Branch B (Regime 2 — Detachment / Tangent Ray)**: $u_d(L) \in (0, s_{\mathrm{cut}}(L))$ exists and $R_d(L) \le \tilde{q}(L - u_d(L))$, with $u_0(L) := u_d(L)$, $s^*(L) := \frac{\tilde{q} L + u_d(L) - R_d(L)}{1 + \tilde{q}} \in [u_d(L), s_{\mathrm{cut}}(L))$, and $E_{\mathrm{exact}}(\gamma, q, L) := \frac{q}{2}(R_d(L) + L - u_d(L))^2$;
- **Branch A (Regime 1 — Pure Sphere)**: otherwise, $h_s(s; L) = -\tilde{q}(L - s) + p(s; L)$ has a unique root $s^*(L) \in (0, u_{\max}(L))$, where $u_{\max}(L) := \min(u_d(L), s_{\mathrm{cut}}(L))$ when $u_d(L)$ exists and $u_{\max}(L) := s_{\mathrm{cut}}(L)$ when $u_d(L)$ does not exist, with $u_0(L) := s^*(L)$ and $E_{\mathrm{exact}}(\gamma, q, L) := h(s^*(L); L)$.

In both branches, $0 < u_0(L) \le s^*(L) < s_{\mathrm{cut}}(L) < L$ holds unconditionally (**Lemma L2**). Define the ratio functional on $[0, 1/\tilde{q}]$ by
$$
R(\gamma, q, L) := \frac{E_{\mathrm{exact}}(\gamma, q, L)}{\frac{1}{2} + \frac{\tilde{q}}{2} L^2} \quad \text{for } L \in (0, 1/\tilde{q}], \qquad R(\gamma, q, 0) := (\gamma - 1)^2 \quad \text{(with } E_{\mathrm{exact}}(\gamma, q, 0) := \tfrac{1}{2}(\gamma - 1)^2\text{)}.
$$
By **Lemma L4** Step 4.2, $L \mapsto E_{\mathrm{exact}}(\gamma, q, L)$ and $L \mapsto R(\gamma, q, L)$ are continuous on the compact interval $[0, 1/\tilde{q}]$.

---

## Section 1. Proof of Part (I): Exact Variational Formula, All-$d$ Upper Bound, and $d = 2$ Attainment

Fix any $q \in (0, 1)$ and any $\gamma \in (1, 2 - q)$.

1. **Universal All-Dimension Upper Bound ($\rho_{\mathrm{PL}}(\gamma, q) \le \Phi(\gamma, q)$)**:
   Let $d \ge 1$, $f \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^d)$, and $x_0 \in \mathbb{R}^d$ with $f(x_0) > 0$. By **Lemma L1** Part (2), after translation, orthogonal rotation, and quadratic dilation (which leave $\mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^d)$ and the ratio $f(x_0 - \gamma\nabla f(x_0))/f(x_0)$ invariant), we may normalize to $x_0 = e_1$, $\nabla f(e_1) = e_1$, $u(e_1) = 0$, $x_1 = (1 - \gamma)e_1$, and $f(x_0) = \frac{1}{2} + \frac{\tilde{q}}{2} L^2$ for a unique $L \in [0, 1/\tilde{q}]$.
   - If $L = 0$, **Lemma L1** Part (2) yields $f(x_1)/f(x_0) \le (\gamma - 1)^2 = R(\gamma, q, 0) \le \max_{L' \in [0, 1/\tilde{q}]} R(\gamma, q, L') = \Phi(\gamma, q)$.
   - If $L \in (0, 1/\tilde{q}]$, **Lemma L1** Part (2) produces a $1$-Lipschitz planar curve $w : [0, L] \to \mathbb{R} \times [0, +\infty)$ with $w(0) = (0, 0)$, $\|w(s) - 2e_1\|_2 \ge \bar{R}(s; L)$ for all $s \in [0, L]$, and $f(x_1) \le \inf_{s \in [0, L]}\{\frac{\tilde{q}}{2}(L - s)^2 + \frac{1}{2}\|w(s) - x_1\|_2^2\}$. Applying **Lemma L3** to $w$ yields $f(x_1) \le E_{\mathrm{exact}}(\gamma, q, L)$, whence
     $$
     \frac{f(x_1)}{f(x_0)} \le \frac{E_{\mathrm{exact}}(\gamma, q, L)}{\frac{1}{2} + \frac{\tilde{q}}{2} L^2} = R(\gamma, q, L) \le \max_{L' \in [0, 1/\tilde{q}]} R(\gamma, q, L') = \Phi(\gamma, q).
     $$
   Taking the supremum over all $d \in \mathbb{Z}_{\ge 1}$, $f \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^d)$, and $x_0 \in \mathbb{R}^d$ with $f(x_0) > 0$ gives $\rho_{\mathrm{PL}}(\gamma, q) \le \Phi(\gamma, q)$.

2. **Exact Closed-Form Attainment in $d = 2$ and All $d \ge 2$ ($\rho_{\mathrm{PL}}^{(d)}(\gamma, q) \ge \Phi(\gamma, q)$)**:
   By **Lemma L4** Part (4), the continuous function $L \mapsto R(\gamma, q, L)$ on $[0, 1/\tilde{q}]$ attains its global maximum $\Phi(\gamma, q)$ at some $L^* \in [0, 1/\tilde{q}]$, and there exists an explicit closed-form function $f^* \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^2)$ (namely $f^* = f_{q, L^*, u_0(L^*)}$ from **Lemma L4** when $L^* > 0$, and $f^*(x_1, x_2) = \frac{1}{2} x_1^2$ when $L^* = 0$) satisfying $f^*(e_1) = \frac{1}{2} + \frac{\tilde{q}}{2}(L^*)^2 > 0$, $\nabla f^*(e_1) = e_1$, and
   $$
   \frac{f^*\big(e_1 - \gamma\nabla f^*(e_1)\big)}{f^*(e_1)} = R(\gamma, q, L^*) = \Phi(\gamma, q).
   $$
   Hence $\rho_{\mathrm{PL}}^{(2)}(\gamma, q) \ge \Phi(\gamma, q)$. For any integer $d \ge 2$, lifting $f^*$ trivially to $F(x_1, x_2, x_3, \dots, x_d) := f^*(x_1, x_2)$ gives $\inf_{\mathbb{R}^d} F = \inf_{\mathbb{R}^2} f^* = 0$, $\|\nabla F(x) - \nabla F(y)\|_2 = \|\nabla f^*(x_{1:2}) - \nabla f^*(y_{1:2})\|_2 \le \|x_{1:2} - y_{1:2}\|_2 \le \|x - y\|_2$, and $\|\nabla F(x)\|_2^2 = \|\nabla f^*(x_{1:2})\|_2^2 \ge 2q f^*(x_{1:2}) = 2q F(x)$, so $F \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^d)$ attains the identical contraction ratio $\Phi(\gamma, q)$ at $\tilde{x}_0 = e_1 \in \mathbb{R}^d$. Combining upper and lower bounds establishes
   $$
   \rho_{\mathrm{PL}}(\gamma, q) = \rho_{\mathrm{PL}}^{(d)}(\gamma, q) = \Phi(\gamma, q) = \max_{L \in [0, 1/\tilde{q}]} \frac{E_{\mathrm{exact}}(\gamma, q, L)}{\frac{1}{2} + \frac{\tilde{q}}{2} L^2} \qquad \forall\, (q, \gamma) \in (0, 1) \times (1, 2 - q),\; \forall\, d \ge 2.
   $$

---

## Section 2. Proof of Part (II): Exact Three-Phase Diagram Across $\gamma \in (0, 2)$ and Critical Boundaries

### 2.1. Critical Boundaries, Strict Ordering, and Asymptotics

For $q \in (0, 1)$, recall from **Lemma L5** the quadratic polynomials
$$
P_{\mathrm{ncvx}}(\gamma, q) := (1 + q)\gamma^2 - (1 + q)\gamma - 2(1 - q), \qquad P_{\mathrm{cvx}}(\gamma, q) := q\gamma^2 + (1 - 2q)\gamma - 2(1 - q),
$$
their unique roots in $(1, 2 - q)$,
$$
\gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q) := \frac{1 + \sqrt{\frac{9 - 7q}{1 + q}}}{2}, \qquad \gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q) := \frac{2q - 1 + \sqrt{1 + 4q - 4q^2}}{2q},
$$
and the cusp $\gamma_{\mathrm{cusp}}(q) := \frac{2}{1 + q}$ where $1 - \gamma q = \gamma - 1$. By **Lemma L5** Part (1),
$$
1 < \frac{2}{1 + q} < \gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q) < \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q) < 2 - q < 2 \qquad \forall\, q \in (0, 1).
$$
Direct Taylor expansion of the closed-form expressions yields the boundary asymptotics:
- As $q \to 0^+$:
  $$
  \gamma_{\mathrm{cusp}}(q) = 2 - 2q + 2q^2 + O(q^3), \qquad \gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q) = 2 - 2q + 4q^2 + O(q^3), \qquad \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q) = 2 - \frac{4}{3}q + \frac{20}{27}q^2 + O(q^3).
  $$
- As $q = 1 - \varepsilon \to 1^-$ ($\varepsilon \to 0^+$):
  $$
  \gamma_{\mathrm{cusp}}(1 - \varepsilon) = 1 + \frac{\varepsilon}{2} + \frac{\varepsilon^2}{4} + O(\varepsilon^3), \qquad \gamma_{\mathrm{crit}}^{\mathrm{CVX}}(1 - \varepsilon) = 1 + \varepsilon - \varepsilon^2 + O(\varepsilon^3), \qquad \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(1 - \varepsilon) = 1 + \varepsilon - \frac{\varepsilon^2}{2} + O(\varepsilon^3).
  $$
Thus the nonconvex-vs-convex separation window $[\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q), \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q))$ has exact leading width $\frac{2}{3} q + O(q^2)$ as $q \to 0^+$ and $\frac{1}{2}(1 - q)^2 + O((1 - q)^3)$ as $q \to 1^-$.

### 2.2. Phase I: $\gamma \in (0, 1]$ ($\rho_{\mathrm{PL}}(\gamma, q) = \rho_{\mathrm{PL}}^{\mathrm{cvx}}(\gamma, q) = (1 - \gamma q)^2$)

First note a $\gamma$-independence property of the Moreau proximal curve construction in **Lemma L1**: given any $d \ge 1$, $f \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^d)$, and $x_0 \in \mathbb{R}^d$ with $f(x_0) > 0$, normalize (as in **Lemma L1** Step 2.1) to $x_0 = e_1$, $\nabla f(e_1) = e_1$, $u(e_1) = 0$, $f(e_1) = \frac{1}{2} + \frac{\tilde{q}}{2} L^2$ with $L \in [0, 1/\tilde{q}]$. Applying **Lemma L1** Part (2) with any fixed auxiliary parameter $\gamma_0 \in (1, 2 - q)$ (e.g. $\gamma_0 = \frac{3 - q}{2}$) produces the Moreau potential $\psi$ (with $\tilde{\psi}(u) = \psi(u) + \frac{1}{4}\|u\|_2^2$ convex, $e_1 \in \partial \tilde{\psi}(0)$, and $e_1 \in \partial \psi(0)$ in the convex subclass), the $1$-Lipschitz limit curve $z : [0, L] \to \mathbb{R}^d$ with $z(0) = 0$ and $\psi(z(s)) \le \frac{\tilde{q}}{2}(L - s)^2$ for all $s \in [0, L]$, and its $1$-Lipschitz cylindrical projection $w : [0, L] \to \mathbb{R} \times [0, +\infty)$ with $w(0) = (0, 0)$ satisfying $\|w(s) - 2e_1\|_2 \ge \bar{R}(s; L)$ (and $w_1(s) \le -\tilde{q} L s + \frac{\tilde{q}}{2} s^2$ when $f \in \mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R}^d)$). Because $z$ and $w$ are independent of $\gamma$, testing $u = z(s)$ in **Lemma L1** Part (1)(ii) at $x_1 = (1 - \gamma)e_1$ for **any** $\gamma \in (0, 2)$ yields
$$
f\big((1 - \gamma)e_1\big) \le \psi(z(s)) + \frac{1}{2}\|z(s) - (1 - \gamma)e_1\|_2^2 \le \frac{\tilde{q}}{2}(L - s)^2 + \frac{1}{2}\|w(s) - (1 - \gamma)e_1\|_2^2 \qquad \forall\, s \in [0, L]. \tag{2.1}
$$

Now fix $\gamma \in (0, 1]$, so $1 - \gamma \ge 0$. Since $w$ is $1$-Lipschitz with $w(0) = (0, 0)$, the triangle inequality gives $\|w(s) - (1 - \gamma)e_1\|_2 \le \|w(s)\|_2 + (1 - \gamma) \le s + (1 - \gamma)$ for all $s \in [0, L]$. Substituting into (2.1) yields
$$
f(x_1) \le \min_{s \in [0, L]} \left\{\frac{\tilde{q}}{2}(L - s)^2 + \frac{1}{2}(s + 1 - \gamma)^2\right\}.
$$
The objective in $s$ is strictly convex with derivative $-\tilde{q}(L - s) + (s + 1 - \gamma) = (1 + \tilde{q}) s - \big(\tilde{q} L - (1 - \gamma)\big)$:
- If $L \in \big[0, \frac{1 - \gamma}{\tilde{q}}\big]$, then $\tilde{q} L \le 1 - \gamma$ (note $\frac{1 - \gamma}{\tilde{q}} < \frac{1}{\tilde{q}}$ since $\gamma > 0$), so the minimum on $[0, L]$ is attained at $s = 0$, giving $f(x_1) \le \frac{\tilde{q}}{2} L^2 + \frac{1}{2}(1 - \gamma)^2$.
- If $L \in \big[\frac{1 - \gamma}{\tilde{q}}, \frac{1}{\tilde{q}}\big]$, the unconstrained minimizer $s_0 := \frac{\tilde{q} L - (1 - \gamma)}{1 + \tilde{q}}$ lies in $[0, L]$ (strictly in $[0, L)$ whenever $L + 1 - \gamma > 0$, since $L - s_0 = \frac{L + 1 - \gamma}{1 + \tilde{q}} = (1 - q)(L + 1 - \gamma) > 0$, and $s_0 = L = 0$ when $\gamma = 1, L = 0$), with $s_0 + 1 - \gamma = q(L + 1 - \gamma)$, giving $f(x_1) \le \frac{q}{2}(L + 1 - \gamma)^2$.

Dividing by $f(x_0) = \frac{1}{2}(1 + \tilde{q} L^2)$ yields $f(x_1)/f(x_0) \le g_0(L)$, where $g_0 : [0, 1/\tilde{q}] \to \mathbb{R}$ is defined by
$$
g_0(L) := \begin{cases}
\dfrac{\tilde{q} L^2 + (1 - \gamma)^2}{1 + \tilde{q} L^2}, & L \in \left[0,\; \frac{1 - \gamma}{\tilde{q}}\right], \\[8pt]
\dfrac{q(L + 1 - \gamma)^2}{1 + \tilde{q} L^2}, & L \in \left[\frac{1 - \gamma}{\tilde{q}},\; \frac{1}{\tilde{q}}\right].
\end{cases}
$$
At the join $L = \frac{1 - \gamma}{\tilde{q}}$, both formulas equal $\frac{(1 - \gamma)^2(1 + 1/\tilde{q})}{1 + (1 - \gamma)^2/\tilde{q}} = \frac{q((1 - \gamma)/q)^2}{1 + (1 - \gamma)^2/\tilde{q}}$, so $g_0$ is continuous on $[0, 1/\tilde{q}]$. Differentiating on each open piece:
- When $\gamma < 1$, on $\big(0, \frac{1 - \gamma}{\tilde{q}}\big)$ we have $g_0'(L) = \frac{2\tilde{q} L(1 - (1 - \gamma)^2)}{(1 + \tilde{q} L^2)^2} > 0$ (since $0 < 1 - \gamma < 1$).
- On $\big(\frac{1 - \gamma}{\tilde{q}}, \frac{1}{\tilde{q}}\big]$, we have
  $$
  g_0'(L) = \frac{2q(L + 1 - \gamma)\big(1 - \tilde{q}(1 - \gamma) L\big)}{(1 + \tilde{q} L^2)^2} > 0,
  $$
  because $L + 1 - \gamma > 0$ strictly on $\big(\frac{1 - \gamma}{\tilde{q}}, \frac{1}{\tilde{q}}\big]$ (at the boundary $\gamma = 1, L = 0$, $L + 1 - \gamma = 0$ gives $g_0'(0) = 0$, whereas $g_0'(L) > 0$ everywhere on $(0, 1/\tilde{q}]$) and $\tilde{q}(1 - \gamma) L \le 1 - \gamma < 1$ so $1 - \tilde{q}(1 - \gamma) L \ge \gamma > 0$.

By the Mean Value Theorem on each subinterval, $g_0$ is strictly increasing on $[0, 1/\tilde{q}]$, attaining its unique maximum at $L = 1/\tilde{q}$ with value
$$
g_0\!\left(\frac{1}{\tilde{q}}\right) = \frac{q\left(\frac{1 - q}{q} + 1 - \gamma\right)^2}{1 + \frac{1 - q}{q}} = q^2\left(\frac{1 - \gamma q}{q}\right)^2 = (1 - \gamma q)^2.
$$
Conversely, the 1D convex quadratic $f_1(x) = \frac{q}{2} x^2 \in \mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R}) \subset \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R})$ attains $f_1(1 - \gamma q)/f_1(1) = (1 - \gamma q)^2$ at $x_0 = 1$. Hence
$$
\rho_{\mathrm{PL}}(\gamma, q) = \rho_{\mathrm{PL}}^{\mathrm{cvx}}(\gamma, q) = (1 - \gamma q)^2 = \max\{1 - \gamma q, \gamma - 1\}^2 \qquad \forall\, (q, \gamma) \in (0, 1) \times (0, 1].
$$

### 2.3. Phase II: $\gamma \in (1, \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q))$ (Strict Separation & Endpoint Continuity Sandwiches)

By Part (I) and **Lemma L5** Part (3), for every $q \in (0, 1)$ and every $\gamma \in (1, \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q))$:
$$
\rho_{\mathrm{PL}}(\gamma, q) = \Phi(\gamma, q) > \max\{1 - \gamma q,\, \gamma - 1\}^2.
$$
Moreover, $\Phi(\cdot, q)$ connects continuously to Phase I at $\gamma \to 1^+$ and to Phase III at $\gamma \to \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q)^-$ via two explicit non-asymptotic sandwiches:

1. **Left-edge continuity sandwich ($\gamma \to 1^+$)**: For any $\gamma \in (1, 2 - q)$ and any $L \in [0, 1/\tilde{q}]$, applying the identical triangle inequality $\|w(s) - (1 - \gamma)e_1\|_2 \le s + (\gamma - 1)$ in (2.1) (to the **Lemma L4** extremizer attaining $E_{\mathrm{exact}}(\gamma, q, L)$) yields the pointwise upper bound $R(\gamma, q, L) \le \tilde{h}_1(\gamma, q, L)$, where
   $$
   \tilde{h}_1(\gamma, q, L) := \begin{cases}
   \dfrac{\tilde{q} L^2 + (\gamma - 1)^2}{1 + \tilde{q} L^2}, & L \in \left[0,\; \frac{\gamma - 1}{\tilde{q}}\right], \\[8pt]
   \dfrac{q(L + \gamma - 1)^2}{1 + \tilde{q} L^2}, & L \in \left[\frac{\gamma - 1}{\tilde{q}},\; \frac{1}{\tilde{q}}\right]
   \end{cases}
   $$
   (well-defined because $\gamma < 2 - q \implies 0 < \gamma - 1 < 1 - q < 1 \implies \frac{\gamma - 1}{\tilde{q}} < \frac{1}{\tilde{q}}$). Just as for $g_0$, $\tilde{h}_1$ is continuous at $L = \frac{\gamma - 1}{\tilde{q}}$ and has strictly positive derivative $\frac{2\tilde{q} L(1 - (\gamma - 1)^2)}{(1 + \tilde{q} L^2)^2} > 0$ on $(0, \frac{\gamma - 1}{\tilde{q}})$ and $\frac{2q(L + \gamma - 1)(1 - \tilde{q}(\gamma - 1)L)}{(1 + \tilde{q} L^2)^2} > 0$ on $(\frac{\gamma - 1}{\tilde{q}}, \frac{1}{\tilde{q}}]$ (since $\tilde{q}(\gamma - 1)L \le \gamma - 1 < 1$). Thus $\tilde{h}_1$ is strictly increasing on $[0, 1/\tilde{q}]$ with maximum $\tilde{h}_1(\gamma, q, 1/\tilde{q}) = (1 - (2 - \gamma)q)^2$. Consequently, for all $\gamma \in (1, \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q))$,
   $$
   (1 - \gamma q)^2 < \Phi(\gamma, q) \le \big(1 - (2 - \gamma)q\big)^2 \xrightarrow{\gamma \to 1^+} (1 - q)^2 = \rho_{\mathrm{PL}}(1, q). \tag{2.2}
   $$

2. **Right-edge continuity sandwich ($\gamma \to \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q)^-$)**: By **Lemma L5** eqs. (2.4) and (3.1), for every $\gamma \in (1, \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q))$ and every $L \in [0, 1/\tilde{q}]$,
   $$
   R(\gamma, q, L) \le (\gamma - 1)^2 + \frac{\beta(\gamma, q)\, L^2}{1 + \tilde{q} L^2}, \qquad \beta(\gamma, q) := -\frac{\gamma q P_{\mathrm{ncvx}}(\gamma, q)}{(1 - q)\big((1 + q)\gamma + 1 - q\big)} > 0.
   $$
   Since $L \mapsto \frac{L^2}{1 + \tilde{q} L^2}$ is strictly increasing on $[0, 1/\tilde{q}]$ with maximum $\frac{(1/\tilde{q})^2}{1 + 1/\tilde{q}} = \frac{1}{\tilde{q}(1 + \tilde{q})} = \frac{(1 - q)^2}{q}$ at $L = 1/\tilde{q}$, taking $\max_{L \in [0, 1/\tilde{q}]}$ yields
   $$
   (\gamma - 1)^2 < \Phi(\gamma, q) \le (\gamma - 1)^2 + \frac{\gamma(1 - q)\big(-P_{\mathrm{ncvx}}(\gamma, q)\big)}{(1 + q)\gamma + 1 - q} \xrightarrow{\gamma \to \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q)^-} \big(\gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q) - 1\big)^2. \tag{2.3}
   $$

### 2.4. Phase III: $\gamma \in [\gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q), 2)$ (and Convex Phase III $[\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q), 2)$)

On $[\gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q), 2 - q)$, **Lemma L5** Part (2) proves $\Phi(\gamma, q) = \rho_{\mathrm{PL}}(\gamma, q) = (\gamma - 1)^2$, and on $[\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q), 2 - q)$ it proves $\rho_{\mathrm{PL}}^{\mathrm{cvx}}(\gamma, q) = (\gamma - 1)^2$. To extend both exact equalities to the full stability boundary $[2 - q, 2)$, observe that the 5-line algebraic elimination in **Lemma L5** Section 2 uses only (2.1) (proved above for ALL $\gamma \in (0, 2)$), the obstacles $w_1(s) \le \frac{1}{4}\|w(s)\|_2^2 - \tilde{q} L s + \frac{\tilde{q}}{2} s^2$ (nonconvex) and $w_1(s) \le -\tilde{q} L s + \frac{\tilde{q}}{2} s^2$ (convex), $\|w(s)\|_2 \le s$, $\gamma - 1 > 0$, and the evaluation times
$$
s_{\mathrm{ncvx}} = \frac{2\gamma q L}{(1 + q)\gamma + 1 - q} \in [0, L], \qquad s_{\mathrm{cvx}} = \frac{\gamma q L}{1 - q + \gamma q} \in [0, L]
$$
(both lying in $[0, L]$ for ALL $\gamma > 0$, since $(1 + q)\gamma + 1 - q - 2\gamma q = (1 - q)(\gamma + 1) > 0$ and $(1 - q + \gamma q) - \gamma q = 1 - q > 0$). Thus for ALL $\gamma \in (1, 2)$, every $d \ge 1$, and every $f \in \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^d)$ (resp. $\mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R}^d)$):
$$
f(x_1) - (\gamma - 1)^2 f(x_0) \le -\frac{\gamma q L^2}{2(1 - q)\big((1 + q)\gamma + 1 - q\big)} P_{\mathrm{ncvx}}(\gamma, q) \qquad \left(\text{resp. } -\frac{\gamma q L^2}{2(1 - q)(1 - q + \gamma q)} P_{\mathrm{cvx}}(\gamma, q)\right).
$$
Since $\partial_\gamma P_{\mathrm{ncvx}} = (1 + q)(2\gamma - 1) > 0$ and $\partial_\gamma P_{\mathrm{cvx}} = 1 + 2q(\gamma - 1) > 0$ on $[1, \infty)$ (explicitly, $P_{\mathrm{ncvx}}(2 - q, q) = P_{\mathrm{cvx}}(2 - q, q) = q(1 - q)^2 > 0$, $P_{\mathrm{ncvx}}(2, q) = 4q > 0$, $P_{\mathrm{cvx}}(2, q) = 2q > 0$), we have $P_{\mathrm{ncvx}}(\gamma, q) \ge 0$ on $[\gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q), 2)$ and $P_{\mathrm{cvx}}(\gamma, q) \ge 0$ on $[\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q), 2)$. Combined with attainment by the 1D convex quadratic $f_2(x) = \frac{1}{2} x^2$, this proves
$$
\rho_{\mathrm{PL}}(\gamma, q) = (\gamma - 1)^2 \quad \forall\, \gamma \in \big[\gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q), 2\big), \qquad \rho_{\mathrm{PL}}^{\mathrm{cvx}}(\gamma, q) = (\gamma - 1)^2 \quad \forall\, \gamma \in \big[\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q), 2\big).
$$
(Furthermore, for $\gamma \in [\gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q), 2)$, we have $\gamma > \frac{2}{1 + q} \implies \gamma - 1 > 1 - \gamma q$ and $\gamma - 1 > 0 > -(1 - \gamma q)$ whenever $\gamma q > 1$, since $\gamma - 1 - (\gamma q - 1) = \gamma(1 - q) > 0$; thus $(\gamma - 1)^2 = \max\{1 - \gamma q, \gamma - 1\}^2$ identically on Phase III.)

---

## Section 3. Proof of Part (III): Global Falsification of the 1D Quadratic Rate, Sharp Dimension Threshold $d = 2$, and Nonconvex-vs-Convex Separation

1. **Global Falsification Across the Entire Open Phase II**:
   By **Lemma L5** Part (3), for every $q \in (0, 1)$:
   - On $(1, \frac{2}{1 + q}]$, the explicit globally $C^3(\mathbb{R}^2)$ strictly convex family $f_\delta(x, y) = \frac{1 - \delta}{2} x^2 + \frac{q}{2} y^2 - \frac{1}{2}\phi(x)\eta(y) \in \mathcal{F}_q^{\mathrm{PL,cvx}}(\mathbb{R}^2) \subset \mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^2)$ (with $\delta = \frac{\gamma(1 - q)(\gamma - 1)}{30}$ and small $a > 0$ at $x_0 = (a, 1/\sqrt{q})$) achieves $f_\delta(x_1)/f_\delta(x_0) > (1 - \gamma q)^2 = \max\{1 - \gamma q, \gamma - 1\}^2$, proving $\rho_{\mathrm{PL}}(\gamma, q) \ge \rho_{\mathrm{PL}}^{\mathrm{cvx}}(\gamma, q) > (1 - \gamma q)^2$.
   - On $(1, \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q))$ (in particular on $(\frac{2}{1 + q}, \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q))$ where $\max\{1 - \gamma q, \gamma - 1\}^2 = (\gamma - 1)^2$), the exact small-$L$ expansion $R(\gamma, q, L) = (\gamma - 1)^2 + \beta(\gamma, q) L^2 + O(L^4)$ has $\beta(\gamma, q) > 0$, proving $\Phi(\gamma, q) > (\gamma - 1)^2$.
   Hence $\rho_{\mathrm{PL}}(\gamma, q) = \Phi(\gamma, q) > \max\{1 - \gamma q, \gamma - 1\}^2$ strictly everywhere on $\{(q, \gamma) \in (0, 1) \times (1, 2 - q) : \gamma < \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q)\}$.

2. **Sharp Dimension Threshold $d = 2$**:
   By **Lemma L6** Section 3 (Proposition 3.1), for every $(q, \gamma) \in (0, 1) \times (0, 2)$,
   $$
   \rho_{\mathrm{PL}}^{(1)}(\gamma, q) = \max\{1 - \gamma q,\, \gamma - 1\}^2.
   $$
   Contrasting this with Part (I) and Item 1 above shows that $\rho_{\mathrm{PL}}^{(1)}(\gamma, q) < \rho_{\mathrm{PL}}^{(2)}(\gamma, q) = \rho_{\mathrm{PL}}^{(d)}(\gamma, q) = \Phi(\gamma, q)$ for all $(q, \gamma) \in (0, 1) \times (1, \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q))$ and all $d \ge 2$. Thus $d = 2$ is the exact sharp dimension threshold for exceeding the 1D quadratic contraction rate.

3. **Strict Nonconvex-vs-Convex Separation**:
   For every $q \in (0, 1)$ and every $\gamma \in [\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q), \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q))$ (a nonempty interval by **Lemma L5** Part (1)), Section 2.4 gives $\rho_{\mathrm{PL}}^{\mathrm{cvx}}(\gamma, q) = (\gamma - 1)^2$ while Item 1 gives $\rho_{\mathrm{PL}}(\gamma, q) = \Phi(\gamma, q) > (\gamma - 1)^2$. Hence
   $$
   \rho_{\mathrm{PL}}(\gamma, q) = \Phi(\gamma, q) > (\gamma - 1)^2 = \rho_{\mathrm{PL}}^{\mathrm{cvx}}(\gamma, q) \qquad \forall\, q \in (0, 1),\; \forall\, \gamma \in \big[\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q),\, \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q)\big).
   $$

4. **Tier-1 Dual-Stack Zero-Float Rational Counterexamples and Certified Benchmarks**:
   **Lemma L6** certifies via Dual-Stack zero-float arithmetic (Stack A exact `fractions.Fraction` + `math.isqrt`; Stack B 40-digit directed-rounding `decimal.Decimal` under global `Inexact`/`Rounded` trapping) seven explicit rational $d = 2$ witnesses in $\mathcal{F}_q^{\mathrm{PL}}(\mathbb{R}^2)$ across every sub-regime of Phase II, together with global continuum enclosures for $\Phi(\gamma, q)$ and the convex obstacle-curve functional $\Phi^{\mathrm{CVX}}(\gamma, q)$:
   - *Below cusp* $(q = 1/2, \gamma = 6/5)$: globally $C^3(\mathbb{R}^2)$ convex rational ramp witness attains $> 0.1600011369 > 4/25 = 0.16$, while $\Phi(6/5, 1/2) \in [0.1913194913, 0.1913194915]$; and at $(q = 1/2, \gamma = 11/10)$, $\Phi(11/10, 1/2) \in [0.2118019439, 0.2118019441] > (9/20)^2 = 0.2025$.
   - *At cusp* $(q = 1/2, \gamma = 4/3)$: rational convex Pythagorean-arc witness proves $\rho_{\mathrm{PL}}^{\mathrm{cvx}}(4/3, 1/2) > 0.160623 > 1/9$ and rational single-piece nonconvex polygon proves $\rho_{\mathrm{PL}}(4/3, 1/2) > 0.180570$, while $\Phi(4/3, 1/2) \in [0.1825615397, 0.1825615976]$ and the certified convex obstacle-curve benchmark in **Lemma L6** satisfies $\Phi^{\mathrm{CVX}}(4/3, 1/2) \in [0.1629910112, 0.1629918629]$.
   - *At cusp* $(q = 1/4, \gamma = 8/5)$: rational convex Pythagorean-arc witness proves $\rho_{\mathrm{PL}}^{\mathrm{cvx}}(8/5, 1/4) > 0.411634 > 9/25 = 0.36$ and rational nonconvex polygon proves $\rho_{\mathrm{PL}}(8/5, 1/4) > 0.467208$, while $\Phi(8/5, 1/4) \in [0.4699246914, 0.4699247770]$ and the certified convex obstacle-curve benchmark in **Lemma L6** satisfies $\Phi^{\mathrm{CVX}}(8/5, 1/4) \in [0.4140062311, 0.4140068347]$.
   - *Above cusp* $(q = 1/2, \gamma = 7/5)$: rational nonconvex polygon attains $> 0.184323 > 4/25 = 0.16$, while $\Phi(7/5, 1/2) \in [0.1878072698, 0.1878073545]$.
   - *Above $\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(1/2) = \sqrt{2}$* at $(q = 1/2, \gamma = 71/50)$: **Lemma L5** proves the exact convex rate $\rho_{\mathrm{PL}}^{\mathrm{cvx}}(71/50, 1/2) = (21/50)^2 = 0.1764$, whereas **Lemma L6** certifies a single rational nonconvex $d = 2$ polygon attaining $> 0.188811 > 0.1764$ and certifies the true continuum supremum $\Phi(71/50, 1/2) \in [0.1919430762, 0.1919430899]$ (with the $L = 4/5$ slice at $[0.1919429888, 0.1919429889]$).

---

## Section 4. Proof of Part (IV): Exact Envelope-Theorem First-Order Characterization and Algebraic vs. Transcendental Reduction

### Proposition 4.1 (Exact Parameter-Sensitivity Formulas for the Obstacle Curve)

*For every $q \in (0, 1)$, $L \in (0, 1/\tilde{q})$, and $s \in (0, L)$ (writing $\tau := L - s$, $W_L := \sqrt{1 - (\tilde{q} L)^2} > 0$, $W_s := \sqrt{1 - \bar{R}_s(s; L)^2} > 0$):*
$$
\frac{\partial \bar{R}}{\partial L}(s; L) = \frac{2\tilde{q} s}{\bar{R}(s; L)}, \qquad
\frac{\partial \bar{\alpha}}{\partial L}(s; L) = \frac{W_L}{2 A(L)} - \frac{\big(1 + \frac{\tilde{q}}{2} L s\big) W_s}{A(L)\,\bar{R}(s; L)}, \tag{4.1}
$$
$$
\left\langle \frac{\partial \bar{z}}{\partial L}(s; L),\; T(s; L) \right\rangle = \cos\Delta\phi(s; L) - 1, \tag{4.2}
$$
$$
\left\langle \frac{\partial \bar{z}}{\partial L}(s; L),\; N(s; L) \right\rangle = -\sqrt{\alpha_q}\,\sin\Delta\phi(s; L), \tag{4.3a}
$$
$$
\frac{\partial \Theta}{\partial L}(s; L) = \frac{W_L}{2 A(L)} - \frac{1 + \frac{\tilde{q}}{2} L s}{A(L)}\,\kappa(s; L). \tag{4.3b}
$$

*Proof.*
1. Differentiating $\bar{R}(s; L)^2 = 4 + 2\tilde{q} s(2L - s)$ with respect to $L$ yields $2\bar{R}\bar{R}_L = 4\tilde{q} s$, proving the first identity in (4.1).
2. Write $\bar{\alpha}(s; L) = G(c(L) L) - G(c(L)\tau)$ where $G(u) := \frac{\arcsin u}{\sqrt{\alpha_q}} - \arctan\frac{\sqrt{\alpha_q} u}{\sqrt{1 - u^2}}$ on $[0, 1)$. From **Lemma L2** Section 1.2, $G'(u) = \frac{1 - \alpha_q}{\sqrt{\alpha_q}}\frac{\sqrt{1 - u^2}}{1 - (1 - \alpha_q) u^2}$, and evaluating at $u = c\tau$ (using $\frac{c(1 - \alpha_q)}{\sqrt{\alpha_q}} = \frac{1}{2\sqrt{A}}$, $1 - (1 - \alpha_q)c^2\tau^2 = \frac{\bar{R}^2}{4A}$, and $\sqrt{1 - c^2\tau^2} = \frac{\bar{R} W_s}{2\sqrt{A}}$) gives $G'(c\tau)\, c = \frac{W_s}{\bar{R}}$ (and at $\tau = L$, $G'(c L)\, c = \frac{W_L}{2}$). Since $A'(L) = \tilde{q} L$ and $c(L) \propto A(L)^{-1/2}$, we have $c'(L) = -\frac{\tilde{q} L}{2 A} c(L)$, whence
   $$
   \frac{d}{dL}\big(c(L) L\big) = c\left(1 - \frac{\tilde{q} L^2}{2 A}\right) = \frac{c}{A}, \qquad \frac{\partial}{\partial L}\big(c(L)(L - s)\big) = c\left(1 - \frac{\tilde{q} L(L - s)}{2 A}\right) = \frac{c\big(1 + \frac{\tilde{q}}{2} L s\big)}{A}.
   $$
   By the chain rule, $\bar{\alpha}_L = G'(c L)\frac{c}{A} - G'(c\tau)\frac{c(1 + \frac{\tilde{q}}{2} L s)}{A}$, yielding the second identity in (4.1).
3. In the orthonormal polar frame $u_r(\bar{\alpha}) = (-\cos\bar{\alpha}, \sin\bar{\alpha})$, $u_\theta(\bar{\alpha}) = (\sin\bar{\alpha}, \cos\bar{\alpha})$, we have $\bar{z}_L = \bar{R}_L u_r + \bar{R}\bar{\alpha}_L u_\theta$, $T = \bar{R}_s u_r + W_s u_\theta$, and $N = -W_s u_r + \bar{R}_s u_\theta$. Record the exact algebraic identity (using $s + \tau = L$ and $2L - s = L + \tau$):
   $$
   A s + \left(1 + \frac{\tilde{q}}{2} L s\right)\tau = \left(1 + \frac{\tilde{q}}{2} L^2\right) s + \tau + \frac{\tilde{q}}{2} L s \tau = L + \frac{\tilde{q}}{2} L s(L + \tau) = \frac{L}{4}\Big(4 + 2\tilde{q} s(2L - s)\Big) = \frac{L \bar{R}^2}{4}.
   $$
   - *Tangential projection (4.2)*: Substituting $W_s^2 = 1 - \bar{R}_s^2 = (\bar{R}^2 - 4\tilde{q}^2\tau^2)/\bar{R}^2$ and the shared identity above gives
     $$
     \begin{aligned}
     \langle \bar{z}_L, T \rangle = \bar{R}_L\bar{R}_s + \bar{R}\bar{\alpha}_L W_s
     &= \frac{\bar{R} W_s W_L}{2 A} + \frac{4\tilde{q}^2\tau\big[A s + (1 + \frac{\tilde{q}}{2} L s)\tau\big] - (1 + \frac{\tilde{q}}{2} L s)\bar{R}^2}{A \bar{R}^2} \\
     &= \frac{\bar{R} W_s W_L}{2 A} + \frac{\tilde{q}^2 L \tau - 1 - \frac{\tilde{q}}{2} L(L - \tau)}{A}
      = \frac{\bar{R} W_s W_L}{2 A} + \frac{\tilde{q}(\tilde{q} + \frac{1}{2}) L\tau}{A} - 1 \\
     &= \sqrt{1 - c^2\tau^2}\sqrt{1 - c^2 L^2} + (c L)(c\tau) - 1 = \cos\Delta\phi(s; L) - 1.
     \end{aligned}
     $$
   - *Normal projection (4.3a)*: Using the same shared identity and $\frac{\tilde{q}}{A} = \frac{\sqrt{\alpha_q} c}{\sqrt{A}}$,
     $$
     \begin{aligned}
     \langle \bar{z}_L, N \rangle = -\bar{R}_L W_s + \bar{R}\bar{\alpha}_L\bar{R}_s
     &= \frac{\tilde{q}\tau W_L}{A} - \frac{2\tilde{q} W_s}{A\bar{R}}\Big[A s + \left(1 + \frac{\tilde{q}}{2} L s\right)\tau\Big]
      = \frac{\tilde{q}\tau W_L}{A} - \frac{\tilde{q} L \bar{R} W_s}{2 A} \\
     &= \sqrt{\alpha_q}\Big((c\tau)\sqrt{1 - c^2 L^2} - (c L)\sqrt{1 - c^2\tau^2}\Big) = -\sqrt{\alpha_q}\,\sin\Delta\phi(s; L).
     \end{aligned}
     $$
4. *Heading-angle sensitivity (4.3b)*: Differentiating $\Theta(s; L) = \frac{\arcsin(cL) - \arcsin(c\tau)}{\sqrt{\alpha_q}} - \arcsin(\tilde{q} L)$ and using $\sqrt{1 - c^2 L^2} = \frac{W_L}{\sqrt{A}}$, $\frac{c}{\sqrt{\alpha_q}\sqrt{A}} = \frac{\tilde{q} + 1/2}{A}$, and $\frac{c}{\sqrt{\alpha_q}\sqrt{1 - c^2\tau^2}} = \kappa(s; L)$ yields exact pole cancellation at $W_L = 0$:
   $$
   \frac{\partial \Theta}{\partial L} = \frac{1}{W_L}\left(\frac{\tilde{q} + \frac{1}{2}}{A} - \tilde{q}\right) - \frac{1 + \frac{\tilde{q}}{2} L s}{A}\,\kappa(s; L) = \frac{1}{W_L}\cdot\frac{1 - (\tilde{q} L)^2}{2 A} - \frac{1 + \frac{\tilde{q}}{2} L s}{A}\,\kappa(s; L) = \frac{W_L}{2 A} - \frac{1 + \frac{\tilde{q}}{2} L s}{A}\,\kappa(s; L). \qquad \square
   $$

---

### Theorem 4.2 (Exact Unified Envelope-Theorem Derivative on $[0, 1/\tilde{q}]$)

*Fix $(q, \gamma) \in (0, 1) \times (1, 2 - q)$. Then $E_{\mathrm{exact}}(\gamma, q, \cdot)$ and $R(\gamma, q, \cdot)$ belong to $C^1([0, 1/\tilde{q}])$ (with one-sided derivatives at $0^+$ and $(1/\tilde{q})^-$), and satisfy:*

1. **Unified Formula on $(0, 1/\tilde{q})$ (including across Branch-A/Branch-B interfaces)**:
   $$
   \frac{\partial E_{\mathrm{exact}}}{\partial L}(\gamma, q, L) = \tilde{q}\big(L - s^*(L)\big)\cos\Delta\phi\big(u_0(L); L\big) - \sqrt{\alpha_q}\,\chi\big(u_0(L); L\big)\sin\Delta\phi\big(u_0(L); L\big), \tag{4.4}
   $$
   $$
   \frac{\partial R}{\partial L}(\gamma, q, L) = \frac{2\left[\big(1 + \tilde{q} L^2\big)\frac{\partial E_{\mathrm{exact}}}{\partial L}(\gamma, q, L) - 2\tilde{q} L\, E_{\mathrm{exact}}(\gamma, q, L)\right]}{\big(1 + \tilde{q} L^2\big)^2}. \tag{4.5}
   $$
   In Branch B ($u_0 = u_d$, $\chi(u_d; L) = 0$, $D(L) := R_d(L) + L - u_d(L)$), using $\tilde{q}(L - s^*) = q D(L)$, (4.4)–(4.5) simplify to
   $$
   \frac{\partial E_{\mathrm{exact}}}{\partial L}(\gamma, q, L) = q D(L)\cos\Delta\phi(u_d(L); L), \qquad \frac{\partial R}{\partial L}(\gamma, q, L) = \frac{2 q D(L)\Big[\big(1 + \tilde{q} L^2\big)\cos\Delta\phi(u_d(L); L) - \tilde{q} L\, D(L)\Big]}{\big(1 + \tilde{q} L^2\big)^2}. \tag{4.6}
   $$
2. **Exact Right-Endpoint Left-Hand Derivative at $L = (1/\tilde{q})^-$**:
   $$
   \left.\frac{\partial R}{\partial L}\right|_{L = (1/\tilde{q})^-} = \begin{cases}
   2 q^3 D\!\left(\frac{1}{\tilde{q}}\right)\Big(1 - \tilde{q} u_d\!\left(\frac{1}{\tilde{q}}\right) - R_d\!\left(\frac{1}{\tilde{q}}\right)\Big) \ge 0 & \text{if } L = \frac{1}{\tilde{q}} \text{ is in Branch B}, \\[8pt]
   -2 q^2 \chi_s\left(\dfrac{\sqrt{\alpha_q}}{q}\sqrt{\tilde{q} s_*\big(2 - \tilde{q} s_*\big)} + \chi_s\right) < 0 & \text{if } L = \frac{1}{\tilde{q}} \text{ is in strict Branch A},
   \end{cases} \tag{4.7}
   $$
   where $s_* := s^*(1/\tilde{q}) \in (0, 1/\tilde{q})$ and $\chi_s := \chi(s_*; 1/\tilde{q}) > 0$ in the strict Branch A case (and the Branch B derivative is strictly positive whenever $R_d(1/\tilde{q}) < 1 - \tilde{q} u_d(1/\tilde{q})$, vanishing only on the exact interface $R_d(1/\tilde{q}) = 1 - \tilde{q} u_d(1/\tilde{q})$).
3. **Exact Left-Endpoint Expansion as $L \to 0^+$**: Setting $\beta(\gamma, q) := -\frac{\gamma q P_{\mathrm{ncvx}}(\gamma, q)}{(1 - q)((1 + q)\gamma + 1 - q)}$,
   $$
   \frac{\partial R}{\partial L}(\gamma, q, L) = 2\beta(\gamma, q)\, L + O(L^3) \xrightarrow{L \to 0^+} 0 = R'_+(0).
   $$

*Proof.*
**Step 1 (Interior differentiability on $(0, 1/\tilde{q})$ across both branches and interfaces).**
Fix $L_0 \in (0, 1/\tilde{q})$. Because $\bar{z}, T, N, \chi, p, h_s$ are $C^\infty$ on $\{(s, L) : 0 < s < L < 1/\tilde{q}\}$ and $0 < u_0(L) \le s^*(L) < s_{\mathrm{cut}}(L) < L$, we distinguish three exhaustive cases:
- *Case 1 ($L_0$ lies in strict Branch A)*: Either (i) $\chi(s_{\mathrm{cut}}(L_0); L_0) > 0$, (ii) $\chi(s_{\mathrm{cut}}(L_0); L_0) = 0$ (i.e., $u_d(L_0) = s_{\mathrm{cut}}(L_0)$, where **Lemma L2** gives $R_d(L_0) = 2\tilde{q}(L_0 - s_{\mathrm{cut}}(L_0)) > \tilde{q}(L_0 - s_{\mathrm{cut}}(L_0))$ and $s^*(L_0) < s_{\mathrm{cut}}(L_0)$ strictly), or (iii) $u_d(L_0) \in (0, s_{\mathrm{cut}}(L_0))$ exists with $R_d(L_0) > \tilde{q}(L_0 - u_d(L_0))$. In all three subcases, a neighborhood $I$ of $L_0$ remains in strict Branch A: obvious by continuity in (i) and (iii) (via IFT on $\chi = 0$), while in (ii) $\chi(0; L_0) = (\gamma - 1)\sqrt{1 - (\tilde{q}L_0)^2} > 0$ and uniqueness of the root $u_d(L_0) = s_{\mathrm{cut}}(L_0)$ imply $\chi(\cdot; L_0) > 0$ on $[0, s_{\mathrm{cut}}(L_0) - \varepsilon]$ for every $\varepsilon \in (0, s_{\mathrm{cut}}(L_0))$, so by uniform continuity any emerging root $u_d(L) \in (0, s_{\mathrm{cut}}(L)]$ for $L$ near $L_0$ must converge to $s_{\mathrm{cut}}(L_0)$, where $R_d(L) \to 2\tilde{q}(L_0 - s_{\mathrm{cut}}(L_0)) > \tilde{q}(L_0 - s_{\mathrm{cut}}(L_0))$. At $(s^*(L_0), L_0)$, $h_s = 0$ and $h_{ss} = 1 + \tilde{q} + \kappa\chi > 1 + \tilde{q} > 0$, so by the Implicit Function Theorem $L \mapsto s^*(L)$ is $C^\infty$ on $I$ (and coincides with the unique root in $(0, u_{\max}(L))$ since $u_{\max}(L) \to u_{\max}(L_0) > s^*(L_0)$ in all three subcases). Differentiating $E_{\mathrm{exact}}(L) = h(s^*(L); L)$ using $h_s(s^*(L); L) = 0$, $\bar{z}(s^*; L) - x_1 = \tilde{q}(L - s^*) T(s^*; L) + \chi(s^*; L) N(s^*; L)$, and (4.2)–(4.3a) yields
  $$
  \frac{\partial E_{\mathrm{exact}}}{\partial L} = \frac{\partial h}{\partial L}(s^*; L) = \tilde{q}(L - s^*) + \tilde{q}(L - s^*)\big(\cos\Delta\phi - 1\big) - \sqrt{\alpha_q}\,\chi\sin\Delta\phi = \tilde{q}(L - s^*)\cos\Delta\phi - \sqrt{\alpha_q}\,\chi\sin\Delta\phi.
  $$
- *Case 2 ($L_0$ lies in strict Branch B)*: $u_d(L_0) \in (0, s_{\mathrm{cut}}(L_0))$ exists and $R_d(L_0) < \tilde{q}(L_0 - u_d(L_0))$. At $(u_d(L_0), L_0)$, $\chi = 0$ and $\partial_u \chi = -\kappa R_d < 0$, so by the Implicit Function Theorem $L \mapsto u_d(L)$ is $C^\infty$ on a neighborhood $I$ of $L_0$ contained in strict Branch B. Since $\bar{z}(u_d(L); L) - x_1 = R_d(L) T(u_d(L); L)$ with $R_d(L) > 0$, differentiating $R_d(L)^2 = \|\bar{z}(u_d(L); L) - x_1\|_2^2$ and using $\|T\|_2 = 1$ and (4.2) gives
  $$
  R_d'(L) = \left\langle T(u_d; L),\; u_d'(L) T(u_d; L) + \frac{\partial \bar{z}}{\partial L}(u_d; L) \right\rangle = u_d'(L) + \cos\Delta\phi(u_d; L) - 1,
  $$
  so $u_d'(L)$ cancels identically in $D'(L) = R_d'(L) + 1 - u_d'(L) = \cos\Delta\phi(u_d; L)$. Differentiating $E_{\mathrm{exact}}(L) = \frac{q}{2} D(L)^2$ yields (4.6), which agrees identically with (4.4) since $\chi(u_d; L) = 0$ and $\tilde{q}(L - s^*) = q D(L)$.
- *Case 3 ($L_0$ is a Branch-A/Branch-B interface)*: $u_d(L_0) \in (0, s_{\mathrm{cut}}(L_0))$ exists and $R_d(L_0) = \tilde{q}(L_0 - u_d(L_0))$. At $(u_d(L_0), L_0)$, BOTH $\partial_u \chi = -\kappa R_d < 0$ and $\partial_s h_s = 1 + \tilde{q} > 0$ are nonzero, so the Implicit Function Theorem produces two $C^\infty$ branches $u_d(L)$ and $s_A(L)$ on a neighborhood $I$ of $L_0$ with $u_d(L_0) = s_A(L_0)$, defining $C^\infty$ functions $E_B(L) := \frac{q}{2}(R_d(L) + L - u_d(L))^2$ and $E_A(L) := h(s_A(L); L)$. Shrinking $I$ so that for every $L \in I$ in strict Branch A the unique root $s^*(L) \in (0, u_d(L))$ of $h_s(\cdot; L) = 0$ lies inside the IFT uniqueness neighborhood of $u_d(L_0)$ (guaranteed because $h_s(s; L_0) < 0$ on $[0, u_d(L_0) - \delta]$ implies $h_s(s; L) < 0$ there for $L$ near $L_0$), we have $E_{\mathrm{exact}}(L) \in \{E_A(L), E_B(L)\}$ for all $L \in I$. Moreover, at $L = L_0$, $E_A(L_0) = E_B(L_0)$ and (since $\chi(u_d(L_0); L_0) = 0$ and $\tilde{q}(L_0 - u_d(L_0)) = q D(L_0)$) $E_A'(L_0) = E_B'(L_0) =: m_0$. Consequently, for every $L \in I \setminus \{L_0\}$,
  $$
  \left|\frac{E_{\mathrm{exact}}(L) - E_{\mathrm{exact}}(L_0)}{L - L_0} - m_0\right| \le \max_{j \in \{A, B\}} \left|\frac{E_j(L) - E_j(L_0)}{L - L_0} - m_0\right| \xrightarrow{L \to L_0} 0,
  $$
  proving that $E_{\mathrm{exact}}$ is differentiable at $L_0$ with derivative $m_0$ given by (4.4).

In all three cases, $u_0(L), s^*(L)$ are continuous on $(0, 1/\tilde{q})$, so the right-hand side of (4.4) is continuous on $(0, 1/\tilde{q})$. Applying the quotient rule to $R(L) = 2 E_{\mathrm{exact}}(L)/(1 + \tilde{q} L^2)$ yields (4.5) and $C^1((0, 1/\tilde{q}))$ regularity.

**Step 2 (Right-endpoint left-hand derivative at $L = (1/\tilde{q})^-$).**
First rule out any spurious root $u_d(L) \to 0^+$ despite $\chi(0; 1/\tilde{q}) = 0$: since $p(0; 1/\tilde{q}) = -(\gamma - 1) < 0$ and $p$ is jointly continuous on $T_{\mathrm{tri}} = \{0 \le s \le L \le 1/\tilde{q}\}$ (**Lemma L4** Step 4.2), there exist $\delta_1 \in (0, s_{\mathrm{cut}}(1/\tilde{q}))$ and $\eta_1 > 0$ such that $p(s; L) < 0$ for all $(s, L) \in [0, \delta_1] \times [1/\tilde{q} - \eta_1, 1/\tilde{q}]$; hence $\chi_s(s; L) = -\kappa(s; L) p(s; L) > 0$ on $(0, \delta_1]$ and by continuity up to $s = 0$, $\chi(s; L) > \chi(0; L) = (\gamma - 1)\sqrt{1 - (\tilde{q} L)^2} \ge 0$ on $(0, \delta_1]$, forcing $u_d(L) > \delta_1$ uniformly whenever $u_d(L)$ exists for $L \in [1/\tilde{q} - \eta_1, 1/\tilde{q}]$. Combining this uniform lower bound with joint continuity of $\bar{z}, T, N, \chi, p, h_s$ on $T_{\mathrm{tri}}$, continuity of $s_{\mathrm{cut}}$ on $[0, 1/\tilde{q}]$, strict sign change of $\chi$ across $u_d(1/\tilde{q})$ (when $u_d(1/\tilde{q}) \in (\delta_1, s_{\mathrm{cut}}(1/\tilde{q}))$), the same subcase-(ii) convergence $u_d(L) \to s_{\mathrm{cut}}(1/\tilde{q})$ when $u_d(1/\tilde{q}) = s_{\mathrm{cut}}(1/\tilde{q})$ (where $R_d = 2\tilde{q}(1/\tilde{q} - s_{\mathrm{cut}}) > \tilde{q}(1/\tilde{q} - s_{\mathrm{cut}})$), and strict monotonicity of $h_s$ on $[0, u_{\max}(1/\tilde{q})]$ gives $u_0(L) \to u_0(1/\tilde{q}) \in (0, s_{\mathrm{cut}}(1/\tilde{q}))$ and $s^*(L) \to s^*(1/\tilde{q})$ as $L \to (1/\tilde{q})^-$ across all cases (including if $L = 1/\tilde{q}$ is an interface point, where $u_d(1/\tilde{q}) - \varepsilon < s^*(L) < u_d(L) \to u_d(1/\tilde{q})$ along any Branch-A subsequence). At $L = 1/\tilde{q}$ we have $1 + \tilde{q} L^2 = \frac{1}{q}$, $\tilde{q} L = 1$, $A = \frac{1}{\alpha_q}$, $c = \tilde{q}$, $c L = 1$, and $c(L - s) = 1 - \tilde{q} s$, so $\Delta\phi(s; 1/\tilde{q}) = \arccos(1 - \tilde{q} s)$, $\cos\Delta\phi = 1 - \tilde{q} s = \tilde{q}(L - s)$, and $\sin\Delta\phi = \sqrt{\tilde{q} s(2 - \tilde{q} s)} > 0$. Passing to the limit $L \to (1/\tilde{q})^-$ in (4.5)–(4.6):
- *Branch B at $L = 1/\tilde{q}$*: Using $\frac{1}{q} - \frac{1}{\tilde{q}} = 1$ (and noting that at an interface point $\chi(u_d(1/\tilde{q}); 1/\tilde{q}) = 0$ makes both branches of (4.4)–(4.5) converge to $0$),
  $$
  \lim_{L \to (1/\tilde{q})^-} \frac{\partial R}{\partial L} = 2 q^3 D\left(\frac{1 - \tilde{q} u_d}{q} - R_d - \frac{1 - \tilde{q} u_d}{\tilde{q}}\right) = 2 q^3 D(1 - \tilde{q} u_d - R_d) \ge 0.
  $$
- *Strict Branch A at $L = 1/\tilde{q}$*: Here $E_{\mathrm{exact}} = \frac{\tilde{q}}{2}(1/\tilde{q} - s_*)^2 + \frac{1}{2}\big(\tilde{q}^2(1/\tilde{q} - s_*)^2 + \chi_s^2\big) = \frac{1}{2q}(1 - \tilde{q} s_*)^2 + \frac{1}{2}\chi_s^2$ and $\lim \partial_L E_{\mathrm{exact}} = (1 - \tilde{q} s_*)^2 - \sqrt{\alpha_q}\,\chi_s\sin\Delta\phi$. In $(1 + \tilde{q} L^2)\partial_L E_{\mathrm{exact}} - 2\tilde{q} L E_{\mathrm{exact}}$, the $(1 - \tilde{q} s_*)^2/q$ terms cancel identically, leaving $-\frac{\sqrt{\alpha_q}}{q}\chi_s\sin\Delta\phi - \chi_s^2$; multiplying by $2 q^2$ yields the strict Branch A line of (4.7).

Since $R \in C^0([0, 1/\tilde{q}]) \cap C^1((0, 1/\tilde{q}))$ and $\lim_{L \to (1/\tilde{q})^-} R'(L)$ exists and is finite, the Mean Value Theorem proves that the left-hand derivative $R'_-(1/\tilde{q})$ exists and equals (4.7).

**Step 3 (Left-endpoint expansion as $L \to 0^+$).**
For $L \in (0, \min(\gamma - 1, 1/\tilde{q}))$, every $s \in [0, s_{\mathrm{cut}}(L)]$ satisfies $\|\bar{z}(s; L)\|_2 \le s < \gamma - 1$, $N_x > 0$, $N_y \ge 0$, and $\bar{y} \ge 0$, so $\chi(s; L) \ge (\gamma - 1 - L)\sqrt{1 - (\tilde{q} L)^2} > 0$; thus $L$ lies in strict Branch A. Uniformly for $s \in [0, L]$ as $L \to 0^+$, $\Theta(0; L) = -\tilde{q} L + O(L^3)$ and $\kappa(s; L) = \frac{2\tilde{q} + 1}{2}(1 + O(L^2))$ give $\Theta(s; L) = -\tilde{q} L + (\tilde{q} + \frac{1}{2}) s + O(L^3)$, hence $T_x(s) = -\tilde{q} L + (\tilde{q} + \frac{1}{2}) s + O(L^3)$, $T_y(s) = 1 + O(L^2)$, $\bar{x}(s) = O(L^2)$, $\bar{y}(s) = s + O(L^3)$, $\chi(s; L) = (\gamma - 1) + O(L^2)$, and
$$
h_s(s; L) = -\gamma\tilde{q} L + \left(\frac{\gamma + 1}{2} + \gamma\tilde{q}\right) s + O(L^3) = 0 \implies s^*(L) = \frac{2\gamma q}{(1 + q)\gamma + 1 - q} L + O(L^3) = s_{\mathrm{ncvx}}(L) + O(L^3).
$$
Furthermore $\Delta\phi(s^*; L) = c(L) s^* + O(L^3)$ gives $\cos\Delta\phi = 1 + O(L^2)$ and $\sqrt{\alpha_q}\sin\Delta\phi = \tilde{q} s^* + O(L^3)$, while $E_{\mathrm{exact}}(L) = \frac{1}{2}(\gamma - 1)^2 + O(L^2)$. Substituting into (4.4)–(4.5) yields
$$
\frac{\partial R}{\partial L}(\gamma, q, L) = 2\tilde{q}\Big[\big(1 - (\gamma - 1)^2\big) L - \gamma s_{\mathrm{ncvx}}(L)\Big] + O(L^3) = 2\beta(\gamma, q)\, L + O(L^3).
$$
Hence $\lim_{L \to 0^+} R'(L) = 0$, and by the Mean Value Theorem $R'_+(0) = 0$, completing $R \in C^1([0, 1/\tilde{q}])$. $\square$

---

### Theorem 4.3 (Exhaustive Classification of Global Maximizers $L^*(\gamma, q)$ in Phase II)

*Fix $q \in (0, 1)$ and $\gamma \in (1, \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q))$. Then:*

1. **Strict Monotonicity on Interior Branch B**: *At every $L \in (0, 1/\tilde{q})$ lying in Branch B (including any interior Branch-A/Branch-B interface),*
   $$
   \frac{\partial R}{\partial L}(\gamma, q, L) > \frac{2 q D(L)\big(1 - (\tilde{q} L)^2\big)}{\big(1 + \tilde{q} L^2\big)^2} > 0.
   $$
2. **Exhaustive Two-Type Dichotomy**: *Every global maximizer $L^* \in [0, 1/\tilde{q}]$ of $R(\gamma, q, \cdot)$ satisfies $L^* > 0$ and is of exactly one of two types:*
   - **Type I (Boundary-Detachment Maximizer)**: *$L^* = 1/\tilde{q}$, lying in Branch B at the right endpoint with $R_d(1/\tilde{q}) \le 1 - \tilde{q} u_d(1/\tilde{q})$ and $R'_-(1/\tilde{q}) \ge 0$;*
   - **Type II (Interior Pure-Sphere Stationary Maximizer)**: *$L^* \in (0, 1/\tilde{q})$, lying strictly in Branch A ($\chi(s^*; L^*) > 0$), where $(L^*, s^*)$ satisfies the coupled two-variable first-order stationary system*
     $$
     \begin{cases}
     -\tilde{q}(L^* - s^*) + \big\langle \bar{z}(s^*; L^*) - x_1,\; T(s^*; L^*) \big\rangle = 0, \\[4pt]
     \big(1 + \tilde{q}(L^*)^2\big)\Big[\tilde{q}(L^* - s^*)\cos\Delta\phi(s^*; L^*) - \sqrt{\alpha_q}\,\chi(s^*; L^*)\sin\Delta\phi(s^*; L^*)\Big] = 2\tilde{q} L^* E_{\mathrm{exact}}(\gamma, q, L^*).
     \end{cases} \tag{4.8}
     $$
   *Moreover, whenever $L = 1/\tilde{q}$ lies in strict Branch A, Type II is necessarily forced (every global maximizer is of Type II).*
3. **Constructive Nonemptiness of Both Regimes & Universal Threshold Ordering**: *For every $q \in (0, 1)$, let $\phi_{\mathrm{sat}}(q) \in (0, \frac{\pi}{2\omega_q})$ be the unique solution of $\tan(\omega_q\phi) = 2\omega_q\tan\phi$, and define the exact right-endpoint Branch-B/Branch-A transition threshold*
   $$
   \gamma_{\mathrm{sat}}(q) := \frac{2\omega_q\sin\phi_{\mathrm{sat}}(q)}{\sin\big(\omega_q\phi_{\mathrm{sat}}(q)\big)} - 1 = \frac{\cos\phi_{\mathrm{sat}}(q)}{\cos\big(\omega_q\phi_{\mathrm{sat}}(q)\big)} - 1.
   $$
   *Then there exists an explicit constructive constant $\varepsilon_{\mathrm{glob}}(q) > 0$ such that:*
   $$
   1 < 1 + \varepsilon_{\mathrm{glob}}(q) \le \gamma_{\mathrm{sat}}(q) < \gamma_{\mathrm{cusp}}(q) = \frac{2}{1 + q} < \gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q) < \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q) < 2 - q.
   $$
   *For every $\gamma \in (1, 1 + \varepsilon_{\mathrm{glob}}(q))$, $L^* = 1/\tilde{q}$ is the **unique** global maximizer of $R(\gamma, q, \cdot)$ (Type I). Conversely, $L = 1/\tilde{q}$ lies in Branch B iff $\gamma \in (1, \gamma_{\mathrm{sat}}(q)]$ and in strict Branch A iff $\gamma \in (\gamma_{\mathrm{sat}}(q), 2 - q)$; in particular, for every $\gamma \in (\gamma_{\mathrm{sat}}(q), \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q))$ — which always contains the entire cusp-and-above sub-regime $[\frac{2}{1 + q}, \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q))$ — every global maximizer is necessarily of Type II.*

*Proof.*
**Proof of (1).** Let $L \in (0, 1/\tilde{q})$ lie in Branch B, so $u_d \in (0, s_{\mathrm{cut}}(L))$, $R_d \le \tilde{q}(L - u_d)$, and $D = R_d + L - u_d \le (1 + \tilde{q})(L - u_d)$. In (4.6), denote the bracket by $B(L) := (1 + \tilde{q} L^2)\cos\Delta\phi(u_d; L) - \tilde{q} L D$. Substituting $\cos\Delta\phi(u_d; L) = \frac{\bar{R}(u_d) W_s(u_d) W_L}{2 A} + c^2 L(L - u_d)$ (with $W_L = \sqrt{1 - (\tilde{q} L)^2} > 0$, $W_s(u_d) = \sqrt{1 - \bar{R}_s(u_d)^2} > 0$) and the exact algebraic cancellation
$$
\begin{aligned}
\big(1 + \tilde{q} L^2\big) c^2 L(L - u_d) - \tilde{q} L(1 + \tilde{q})(L - u_d)
&= \frac{\tilde{q} L(L - u_d)}{2 A}\Big[(1 + \tilde{q} L^2)(2\tilde{q} + 1) - (2 + \tilde{q} L^2)(1 + \tilde{q})\Big] \\
&= -\frac{\tilde{q} L(L - u_d)\big(1 - (\tilde{q} L)^2\big)}{2 A}
\end{aligned} \tag{4.9}
$$
yields
$$
B(L) \ge \frac{W_L}{2 A}\Big[\big(1 + \tilde{q} L^2\big)\bar{R}(u_d) W_s(u_d) - \tilde{q} L(L - u_d) W_L\Big].
$$
By **Lemma L2**, $\bar{R}(u_d) > 2$ and $\bar{R}_s(u_d) < \bar{R}_s(0) = \tilde{q} L$, so $W_s(u_d) > W_L > 0$. Also $0 < L - u_d < L$, so $\tilde{q} L(L - u_d) < \tilde{q} L^2$. Consequently,
$$
B(L) > \frac{W_L^2}{2 A}\Big[2\big(1 + \tilde{q} L^2\big) - \tilde{q} L^2\Big] = \frac{\big(1 - (\tilde{q} L)^2\big)\big(2 + \tilde{q} L^2\big)}{2 A} = 1 - (\tilde{q} L)^2 > 0,
$$
since $2 A = 2 + \tilde{q} L^2$. Plugging into (4.6) proves (1).

**Proof of (2).** Since $\gamma \in (1, \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q))$, **Lemma L5** Part (3) gives $\Phi(\gamma, q) > (\gamma - 1)^2 = R(\gamma, q, 0)$, so any global maximizer $L^*$ satisfies $L^* \in (0, 1/\tilde{q}]$. By Part (1), no interior point $L^* \in (0, 1/\tilde{q})$ can lie in Branch B or on a Branch-A/B interface (where $R'(L^*) > 0$). Thus either $L^* = 1/\tilde{q}$ (which by (4.7) cannot lie in strict Branch A since $R'_-(1/\tilde{q}) < 0$ there, forcing Type I), or $L^* \in (0, 1/\tilde{q})$ lies strictly in Branch A with $R'(L^*) = 0$, which together with $h_s(s^*; L^*) = 0$ is precisely (4.8) (Type II). Whenever $L = 1/\tilde{q}$ lies in strict Branch A, (4.7) gives $R'_-(1/\tilde{q}) < 0$, ruling out $L^* = 1/\tilde{q}$ and hence necessarily forcing every global maximizer to be of Type II.

**Proof of (3) — Part A (Constructive Type I Global Optimality on $(1, 1 + \varepsilon_{\mathrm{glob}}(q))$).**
Fix $q \in (0, 1)$ and set $L_{\max} := 1/\tilde{q} = (1 - q)/q$ and $L_1 := L_{\max}/2 = (1 - q)/(2q)$.
1. *Choice of $u_1$*: By **Lemma L4** eq. (0.2), $L \mapsto s_{\mathrm{cut}}(L)$ is continuous and strictly positive on the compact interval $[L_1, L_{\max}]$, so $s_{\min}(q) := \min_{L \in [L_1, L_{\max}]} s_{\mathrm{cut}}(L) > 0$. Set
   $$
   u_1 := \frac{1}{2}\min\!\left(s_{\min}(q),\; \frac{\tilde{q} L_1}{4(1 + \tilde{q})},\; \frac{1 - q}{2q}\!\left(1 - \frac{1}{\sqrt{1 + 3q}}\right)\right) > 0.
   $$
   Since $1 + \tilde{q} L_1^2 = 1 + \frac{1 - q}{4q} = \frac{1 + 3q}{4q}$, we have $\sqrt{\frac{1 + \tilde{q} L_1^2}{q}} = \frac{\sqrt{1 + 3q}}{2q}$, and $u_1 \le \frac{1 - q}{4q}(1 - \frac{1}{\sqrt{1 + 3q}})$ guarantees both $1 - q - q u_1 > 0$ and $(1 - q - q u_1)\sqrt{\frac{1 + \tilde{q} L_1^2}{q}} - L_1 \ge \frac{3(1 - q)}{8q}(\sqrt{1 + 3q} - 1) > 0$.
2. *Strict negativity of $\chi(s; L; \gamma = 1)$*: At $\gamma = 1$ ($x_1 = (0, 0)$), for every $L \in [L_1, L_{\max}]$ and every $s \in (0, s_{\mathrm{cut}}(L)]$, writing $\bar{z}(s; L) = \int_0^s T(r; L)\, dr$ and $\langle T(r; L), N(s; L) \rangle = \sin(\Theta(r; L) - \Theta(s; L))$ gives
   $$
   \chi(s; L; 1) := \langle \bar{z}(s; L), N(s; L) \rangle = \int_0^s \sin\big(\Theta(r; L) - \Theta(s; L)\big)\, dr.
   $$
   Since $\Theta(\cdot; L)$ is strictly increasing on $[0, s_{\mathrm{cut}}(L)]$ with $-\frac{\pi}{2} \le \Theta(0; L) < \Theta(r; L) < \Theta(s; L) \le \Theta(s_{\mathrm{cut}}(L); L) = 0$ for all $r \in (0, s)$, we have $\Theta(r; L) - \Theta(s; L) \in [-\frac{\pi}{2}, 0)$ for all $r \in [0, s)$, hence $\sin(\Theta(r; L) - \Theta(s; L)) < 0$ everywhere on $[0, s)$, proving $\chi(s; L; 1) < 0$. By compactness of $[L_1, L_{\max}]$ and $u_1 < s_{\min}(q)$,
   $$
   m_1(q) := -\max_{L \in [L_1, L_{\max}]} \chi(u_1; L; 1) > 0.
   $$
3. *Choice of $\varepsilon_{\mathrm{glob}}(q)$ and strict global maximality*: Define
   $$
   \varepsilon_{\mathrm{glob}}(q) := \min\!\left(\frac{m_1(q)}{2},\; \frac{\tilde{q} L_1}{4},\; 1 - q,\; (1 - q - q u_1)\sqrt{\frac{1 + \tilde{q} L_1^2}{q}} - L_1\right) > 0,
   $$
   and take any $\gamma \in (1, 1 + \varepsilon_{\mathrm{glob}}(q))$. Clearly $\gamma < 2 - q$.
   - *Half (a) (Right half $[L_1, L_{\max}]$)*: For every $L \in [L_1, L_{\max}]$, since $N_x(u_1; L) = \cos\Theta(u_1; L) \in (0, 1)$, $\chi(u_1; L; \gamma) = \chi(u_1; L; 1) + (\gamma - 1) N_x(u_1; L) \le -m_1(q) + \frac{m_1(q)}{2} < 0$. Because $\chi(0; L; \gamma) > 0$ for $L \in [L_1, L_{\max})$ while $\chi(s; L_{\max}; \gamma) > 0$ for small $s > 0$ (Theorem 4.2 Step 2), the unique root $u_d(L)$ exists and satisfies $0 < u_d(L) < u_1 < s_{\mathrm{cut}}(L)$. By unit speed ($\|\bar{z}(u_d; L)\|_2 \le u_d$), $R_d(L) \le u_d + (\gamma - 1) < u_1 + \varepsilon_{\mathrm{glob}}(q)$, whence
     $$
     R_d(L) + \tilde{q} u_d < (1 + \tilde{q}) u_1 + \varepsilon_{\mathrm{glob}}(q) \le \frac{\tilde{q} L_1}{8} + \frac{\tilde{q} L_1}{4} = \frac{3}{8}\tilde{q} L_1 < \tilde{q} L_1 \le \tilde{q} L.
     $$
     Thus every $L \in [L_1, L_{\max}]$ lies in strict Branch B. By Part (1) and (4.7), $R'(\gamma, q, L) > 0$ on $[L_1, L_{\max})$, so $R(\gamma, q, L) < R(\gamma, q, L_{\max})$ for all $L \in [L_1, L_{\max})$.
   - *Half (b) (Left half $[0, L_1]$)*: Since $\gamma - 1 < \frac{\tilde{q} L_1}{4} < \tilde{q} L_1$, $L_1$ lies in the second piece of $\tilde{h}_1$ from Section 2.3. Using monotonicity of $\tilde{h}_1$, the 4th term of $\varepsilon_{\mathrm{glob}}(q)$, and $R_d(L_{\max}) > 0$, $u_d(L_{\max}) < u_1$, every $L \in [0, L_1]$ satisfies
     $$
     R(\gamma, q, L) \le \tilde{h}_1(\gamma, q, L_1) = \frac{q(L_1 + \gamma - 1)^2}{1 + \tilde{q} L_1^2} < (1 - q - q u_1)^2 < q^2\big(R_d(L_{\max}) + L_{\max} - u_d(L_{\max})\big)^2 = R(\gamma, q, L_{\max}).
     $$
   Combining Halves (a) and (b) proves that $L^* = 1/\tilde{q}$ is the unique global maximizer (Type I), and since $R(\gamma, q, L_{\max}) > \tilde{h}_1(\gamma, q, L_1) > \tilde{h}_1(\gamma, q, 0) = (\gamma - 1)^2$, **Lemma L5** automatically confirms $\gamma < \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q)$.

**Proof of (3) — Part B (Exact Right-Endpoint Threshold $\gamma_{\mathrm{sat}}(q)$ and Universal Bound $\gamma_{\mathrm{sat}}(q) < \gamma_{\mathrm{cusp}}(q)$).**
At $L = 1/\tilde{q}$, recall $A = \omega_q^2$, $c = \tilde{q}$, $\phi := \Delta\phi(s; 1/\tilde{q}) = \arccos(1 - \tilde{q} s) \in (0, \frac{\pi}{2\omega_q})$ for $s \in (0, s_{\mathrm{cut}}(1/\tilde{q}))$ (since $\Theta(s; 1/\tilde{q}) = \omega_q\phi - \frac{\pi}{2}$ vanishes at $\phi_{\mathrm{cut}} = \frac{\pi}{2\omega_q}$), $\tilde{q}(L - s) = \cos\phi$, and $\sqrt{1 - c^2(L - s)^2} = \sin\phi$. Writing $\bar{z}(s) - x_1 = (\bar{z}(s) - 2e_1) + (\gamma + 1)e_1$ and substituting the exact projections from **Lemma L4** eq. (0.1) ($\langle \bar{z}(s) - 2e_1, T(s) \rangle = 2\tilde{q}(L - s) = 2\cos\phi$ and $\langle \bar{z}(s) - 2e_1, N(s) \rangle = -2\sqrt{A}\sqrt{1 - c^2\tau^2} = -2\omega_q\sin\phi$) together with $\langle e_1, T(s) \rangle = \sin\Theta = -\cos(\omega_q\phi)$ and $\langle e_1, N(s) \rangle = \cos\Theta = \sin(\omega_q\phi)$ gives identically for all $\phi \in (0, \frac{\pi}{2\omega_q}]$:
$$
\chi(s; 1/\tilde{q}) = (\gamma + 1)\sin(\omega_q\phi) - 2\omega_q\sin\phi, \qquad p(s; 1/\tilde{q}) = 2\cos\phi - (\gamma + 1)\cos(\omega_q\phi). \tag{4.10}
$$
Consider $F_\omega(\phi) := \frac{\sin(\omega\phi)}{\sin\phi}$ and $g_\omega(\phi) := \frac{\tan(\omega\phi)}{\tan\phi}$ on $(0, \frac{\pi}{2\omega})$ for $\omega = \omega_q > 1$:
- $F_\omega'(\phi) = \frac{\cos(\omega\phi)\cos\phi}{\sin^2\phi}(\omega\tan\phi - \tan(\omega\phi)) < 0$ (since $\frac{d}{d\phi}(\frac{\tan(\omega\phi)}{\omega} - \tan\phi) = \sec^2(\omega\phi) - \sec^2\phi > 0$ on $(0, \frac{\pi}{2\omega})$), decreasing strictly from $\omega$ (as $\phi \to 0^+$) to $\frac{1}{\sin(\pi/(2\omega))}$ (as $\phi \to \frac{\pi}{2\omega}^-$). Hence $\chi(s; 1/\tilde{q}) = 0$ has a (unique) root $\phi_d \in (0, \frac{\pi}{2\omega_q})$ — solving $\frac{\sin(\omega_q\phi_d)}{\sin\phi_d} = \frac{2\omega_q}{\gamma + 1}$ — if and only if $\gamma + 1 < 2\omega_q\sin(\frac{\pi}{2\omega_q})$, and $\gamma \mapsto \phi_d(\gamma)$ is strictly increasing.
- $(\log g_\omega)'(\phi) = \frac{2(\omega\sin(2\phi) - \sin(2\omega\phi))}{\sin(2\omega\phi)\sin(2\phi)} > 0$ because $0 < 2\phi < 2\omega\phi < \pi$ and $t \mapsto \frac{\sin t}{t}$ is strictly decreasing on $(0, \pi)$ (as $(t\cos t - \sin t)' = -t\sin t < 0$). Thus $g_\omega$ increases strictly from $\omega < 2\omega$ to $+\infty$ on $(0, \frac{\pi}{2\omega})$, yielding a unique root $\phi_{\mathrm{sat}}(q) \in (0, \frac{\pi}{2\omega_q})$ of $\tan(\omega_q\phi_{\mathrm{sat}}) = 2\omega_q\tan\phi_{\mathrm{sat}}$, with $\gamma_{\mathrm{sat}}(q) := \frac{2\omega_q\sin\phi_{\mathrm{sat}}}{\sin(\omega_q\phi_{\mathrm{sat}})} - 1 = \frac{\cos\phi_{\mathrm{sat}}}{\cos(\omega_q\phi_{\mathrm{sat}})} - 1 \in (1, 2\omega_q\sin(\frac{\pi}{2\omega_q}) - 1)$.
- At any root $\phi_d \in (0, \frac{\pi}{2\omega_q})$, $R_d = p(u_d; 1/\tilde{q}) \le \tilde{q}(1/\tilde{q} - u_d) = \cos\phi_d$ holds iff $\cos\phi_d \le (\gamma + 1)\cos(\omega_q\phi_d) = \frac{2\omega_q\sin\phi_d\cos(\omega_q\phi_d)}{\sin(\omega_q\phi_d)} \iff g_{\omega_q}(\phi_d) \le 2\omega_q \iff \phi_d \le \phi_{\mathrm{sat}}(q) \iff \gamma \le \gamma_{\mathrm{sat}}(q)$. Thus $L = 1/\tilde{q}$ lies in strict Branch B iff $\gamma \in (1, \gamma_{\mathrm{sat}}(q))$, on the interface iff $\gamma = \gamma_{\mathrm{sat}}(q)$, and in strict Branch A iff $\gamma \in (\gamma_{\mathrm{sat}}(q), 2 - q)$. Since Part A proved strict Branch B at $L = 1/\tilde{q}$ for all $\gamma \in (1, 1 + \varepsilon_{\mathrm{glob}}(q))$, we immediately have $1 + \varepsilon_{\mathrm{glob}}(q) \le \gamma_{\mathrm{sat}}(q)$.

To prove $\gamma_{\mathrm{sat}}(q) < \gamma_{\mathrm{cusp}}(q) = \frac{2}{1 + q}$ for all $q \in (0, 1)$, square and add $\sin(\omega_q\phi_{\mathrm{sat}}) = \frac{2\omega_q\sin\phi_{\mathrm{sat}}}{\gamma_{\mathrm{sat}} + 1}$ and $\cos(\omega_q\phi_{\mathrm{sat}}) = \frac{\cos\phi_{\mathrm{sat}}}{\gamma_{\mathrm{sat}} + 1}$:
$$
(\gamma_{\mathrm{sat}} + 1)^2 = 4\omega_q^2\sin^2\phi_{\mathrm{sat}} + \cos^2\phi_{\mathrm{sat}} = 4\omega_q^2 - (4\omega_q^2 - 1)\cos^2\phi_{\mathrm{sat}} \implies \cos^2\phi_{\mathrm{sat}} = \frac{4\omega_q^2 - (\gamma_{\mathrm{sat}} + 1)^2}{4\omega_q^2 - 1}.
$$
Using $\gamma_{\mathrm{cusp}} + 1 = 3 - \frac{1}{\omega_q^2}$ and the exact identity $4\omega_q^2 - \big(3 - \frac{1}{\omega_q^2}\big)^2 = \frac{(4\omega_q^2 - 1)(\omega_q^2 - 1)^2}{\omega_q^4}$, we have
$$
\gamma_{\mathrm{sat}}(q) < \gamma_{\mathrm{cusp}}(q) \iff \cos^2\phi_{\mathrm{sat}} > \left(1 - \frac{1}{\omega_q^2}\right)^2 \iff \phi_{\mathrm{sat}}(q) < \phi_* := \arccos\!\left(1 - \frac{1}{\omega_q^2}\right) = 2\arcsin\!\left(\frac{1}{\sqrt{2}\,\omega_q}\right).
$$
Set $y := \arcsin\big(\frac{1}{\sqrt{2}\,\omega_q}\big) \in (0, \frac{\pi}{4})$ and $t := \frac{\pi}{4} - y \in (0, \frac{\pi}{4})$. Then $\phi_* = 2y$, $\omega_q = \frac{1}{\sqrt{2}\sin y}$, and $\omega_q\phi_* = \frac{\sqrt{2}\, y}{\sin y}$. Since $(\frac{y}{\sin y})' = \frac{\sin y - y\cos y}{\sin^2 y} > 0$ on $(0, \frac{\pi}{4}]$, $\omega_q\phi_*$ increases strictly from $\sqrt{2}$ to $\frac{\pi}{2}$ on $(0, \frac{\pi}{4})$, so $\phi_* \in (0, \frac{\pi}{2\omega_q})$. By strict monotonicity of $g_{\omega_q}$,
$$
\phi_{\mathrm{sat}} < \phi_* \iff \tan(\omega_q\phi_*) > 2\omega_q\tan\phi_* \iff \cot(\omega_q\phi_*) < \frac{1}{2\omega_q}\cot\phi_* \iff \tan\big(u(y)\big) < k(t),
$$
where $u(y) := \frac{\pi}{2} - \frac{\sqrt{2}\, y}{\sin y} \in (0, \frac{\pi}{2} - \sqrt{2})$ and $k(t) := \frac{\cos(2y)}{2\sqrt{2}\cos y} = \frac{\sin(2t)}{2(\cos t + \sin t)} = \frac{\sin t \cos t}{\cos t + \sin t}$. We verify $\tan(u(y)) < k(t)$ on $y \in (0, \frac{\pi}{4})$ in three elementary steps:
1. *Strict convexity of $y/\sin y$*: $(y/\sin y)'' = \frac{y(1 + \cos^2 y) - \sin(2y)}{\sin^3 y} > 0$ on $(0, \frac{\pi}{4}]$, because the numerator vanishes at $y = 0$ and has derivative $\sin y(3\sin y - 2y\cos y) > 0$ on $(0, \frac{\pi}{4}]$ (since $(3\sin y - 2y\cos y)' = \cos y + 2y\sin y > 0$ on $(0, \frac{\pi}{4}]$). Hence the tangent at $y = \frac{\pi}{4}$ (with slope $2(1 - \frac{\pi}{4})$ for $\frac{\sqrt{2} y}{\sin y}$) gives $0 < u(y) < 2(1 - \frac{\pi}{4}) t$. Moreover, $u(y) < \frac{\pi}{2} - \sqrt{2} < \frac{3.15}{2} - 1.414 = 0.161 < \frac{1}{6}$.
2. *Tangent upper bound*: On $(0, \frac{1}{6})$, $\sin u < u$ and $\cos u > 1 - \frac{u^2}{2} > \frac{71}{72}$, so $\tan(u(y)) < \frac{72}{71} u(y) < \frac{144}{71}(1 - \frac{\pi}{4}) t$. Using $3.14 < \pi < 3.15$ and $\sqrt{2} > 1.41$,
   $$
   \frac{144}{71}\left(1 - \frac{\pi}{4}\right) < \frac{144}{71}\left(1 - \frac{3.14}{4}\right) = \frac{774}{1775} < \frac{47}{105} = \frac{1.41}{3.15} < \frac{\sqrt{2}}{\pi}
   $$
   (as $774 \cdot 105 = 81270 < 83425 = 47 \cdot 1775$), whence $\tan(u(y)) < \frac{\sqrt{2}}{\pi} t$.
3. *Strict concavity of $k(t)$*: Writing $s(t) := \sin t + \cos t \in (1, \sqrt{2}]$ on $(0, \frac{\pi}{4})$, we have $s''(t) = -s(t) < 0$ and $k(t) = \frac{s(t)^2 - 1}{2 s(t)} = \frac{1}{2}(s(t) - s(t)^{-1})$, so
   $$
   k''(t) = -\frac{1}{2}\!\left(1 + \frac{1}{s(t)^2}\right) s(t) - \frac{s'(t)^2}{s(t)^3} < 0 \qquad \forall\, t \in \left(0, \frac{\pi}{4}\right).
   $$
   Since $k(0) = 0$ and $k(\frac{\pi}{4}) = \frac{1}{2\sqrt{2}}$, strict concavity yields $k(t) > \frac{k(\pi/4)}{\pi/4}\, t = \frac{\sqrt{2}}{\pi} t > \tan(u(y))$ for all $t \in (0, \frac{\pi}{4})$.

Hence $\gamma_{\mathrm{sat}}(q) < \gamma_{\mathrm{cusp}}(q)$ for every $q \in (0, 1)$, completing Theorem 4.3. $\square$

---

### Proposition 4.4 (Type I Trigonometric Collapse, Rational-Frequency Algebraic Slices, and Algebraic vs. Transcendental Structure)

*Fix $q \in (0, 1)$ and $\gamma \in (1, 2 - q)$:*

1. **Exact Trigonometric Collapse at $L = 1/\tilde{q}$**: *Whenever $\gamma + 1 < 2\omega_q\sin(\frac{\pi}{2\omega_q})$ and the unique root $\phi_d \in (0, \frac{\pi}{2\omega_q})$ of*
   $$
   \frac{\sin(\omega_q \phi_d)}{\sin\phi_d} = \frac{2\omega_q}{\gamma + 1} \tag{4.11}
   $$
   *satisfies $\cos\phi_d \le (\gamma + 1)\cos(\omega_q\phi_d)$ (equivalently, $\gamma \in (1, \gamma_{\mathrm{sat}}(q)]$), $L = 1/\tilde{q}$ lies in Branch B and evaluates in closed trigonometric form to*
   $$
   R\!\left(\gamma, q, \frac{1}{\tilde{q}}\right) = \Big[(1 + q)\cos\phi_d - q(\gamma + 1)\cos(\omega_q\phi_d)\Big]^2 \tag{4.12}
   $$
   *(collapsing at $\gamma = \gamma_{\mathrm{sat}}(q)$ to $\cos^2\phi_{\mathrm{sat}}(q) = \frac{2(1 + q) - q(\gamma_{\mathrm{sat}}(q) + 1)^2}{2 + q}$). Whenever $L^* = 1/\tilde{q}$ is globally optimal — in particular for all $\gamma \in (1, 1 + \varepsilon_{\mathrm{glob}}(q))$ — $\Phi(\gamma, q)$ equals (4.12).*
2. **Exact Algebraic Reduction on Rational-Frequency Slices $\omega_q = m/n \in \mathbb{Q}_{>1}$**: *Writing $q = \frac{n^2}{2m^2 - n^2}$ ($\gcd(m, n) = 1$, $m > n \ge 1$), $\psi := \phi_d / n \in (0, \frac{\pi}{2m})$, and $x := \cos\psi$, (4.11)–(4.12) reduce to the exact Chebyshev polynomial system $U_{m - 1}(x) = \frac{2m}{n(\gamma + 1)} U_{n - 1}(x)$ and $R(\gamma, q, 1/\tilde{q}) = [(1 + q) T_n(x) - q(\gamma + 1) T_m(x)]^2$. In particular:*
   - *$q = \frac{1}{7}$ ($\omega_q = 2$, $1/\tilde{q} = 6$, $\gamma_{\mathrm{sat}}(1/7) = \sqrt{6} - 1$)*:
     $$
     R\!\left(\gamma, \frac{1}{7}, 6\right) = \left(\frac{\gamma^2 + 2\gamma + 9}{7(\gamma + 1)}\right)^2 \qquad \forall\, \gamma \in (1, \sqrt{6} - 1]; \tag{4.13}
     $$
   - *$q = \frac{1}{17}$ ($\omega_q = 3$, $1/\tilde{q} = 16$, $\gamma_{\mathrm{sat}}(1/17) = \frac{3}{2}$)*:
     $$
     R\!\left(\gamma, \frac{1}{17}, 16\right) = \frac{(\gamma + 7)^3}{289(\gamma + 1)} \qquad \forall\, \gamma \in \left(1, \frac{3}{2}\right]. \tag{4.14}
     $$
3. **Exact Algebraic vs. Transcendental Structure Across Both Phase II Types**: *Phases I and III are exact quadratic functions with quadratic-radical phase boundaries $\gamma_{\mathrm{crit}}^{\mathrm{CVX}}(q), \gamma_{\mathrm{crit}}^{\mathrm{NCVX}}(q)$. In Phase II:*
   - *On the dense rational-frequency slices $\omega_q = m/n \in \mathbb{Q}_{>1}$ ($q = \frac{n^2}{2m^2 - n^2}$), **both** Type I and Type II are purely algebraic: in Type I, (4.11)–(4.12) collapse to the scalar Chebyshev system above (explicitly rational in $\gamma$ for $\omega_q \in \{2, 3\}$); in Type II, on $s \in (0, s_{\mathrm{cut}}(L)]$, both $\cos\Delta\phi(s; L) = \sqrt{1 - c^2L^2}\sqrt{1 - c^2(L-s)^2} + c^2 L(L - s)$ and $\sin\Delta\phi(s; L) = cL\sqrt{1 - c^2(L-s)^2} - c(L-s)\sqrt{1 - c^2L^2}$ are radical algebraic in $(s, L)$, and $\psi := \Delta\phi(s; L)/n \in (0, \frac{\pi}{2m}]$ determines $x := \cos\psi \in [\cos(\frac{\pi}{2m}), 1)$ uniquely as the algebraic root of $T_n(x) = \cos\Delta\phi(s; L)$, whence $\cos(\omega_q\Delta\phi) = T_m(x)$, $\sin(\omega_q\Delta\phi) = U_{m-1}(x)\sqrt{1 - x^2}$, and via $\Theta = \omega_q\Delta\phi - \arcsin(\tilde{q}L)$ and $\bar{\alpha} = \Theta + \arcsin(\bar{R}_s)$ all four circular functions $\sin\Theta, \cos\Theta, \cos\bar{\alpha}, \sin\bar{\alpha}$ — and therefore $\bar{z}(s; L)$, $T(s; L)$, $N(s; L)$, $\chi(s; L)$, $h_s(s; L)$, and the entire coupled Type II stationary system (4.8) — are purely algebraic functions of $(s, L)$ (coupled nonlinear Chebyshev-radical algebraic equations in $(L^*, s^*)$, with zero transcendental functions remaining).*
   - *On irrational-frequency slices $\omega_q \notin \mathbb{Q}$ (including $q = 1/2$, $\omega_{1/2} = \sqrt{3/2}$, and $q = 1/4$, $\omega_{1/4} = \sqrt{5/2}$), both the Type I scalar equation (4.11) and the Type II coupled stationary system (4.8) mix incommensurable circular frequencies $\Delta\phi$ and $\omega_q\Delta\phi$ inside trigonometric functions and are genuinely transcendental functional equations (admitting no finite-degree algebraic elimination of $\cos(\omega_q\Delta\phi), \sin(\omega_q\Delta\phi)$ in terms of $\cos\Delta\phi, \sin\Delta\phi$); the closed-form 1D variational formula of Part (I) together with the Envelope-Theorem system (4.8) provides the exact analytical characterization of $\Phi(\gamma, q)$ across all $(q, \gamma) \in (0, 1) \times (1, 2 - q)$.*

*Proof.*
From (4.10) in Theorem 4.3(3), whenever $\gamma + 1 < 2\omega_q\sin(\frac{\pi}{2\omega_q})$ and $\cos\phi_d \le (\gamma + 1)\cos(\omega_q\phi_d)$ (shown equivalent to $\gamma \in (1, \gamma_{\mathrm{sat}}(q)]$ above), $L = 1/\tilde{q}$ lies in Branch B with $L - u_d = \frac{1 - q}{q}\cos\phi_d$, $R_d = 2\cos\phi_d - (\gamma + 1)\cos(\omega_q\phi_d)$, and $1/2 + (\tilde{q}/2)L^2 = 1/(2q)$. Substituting into $R(\gamma, q, 1/\tilde{q}) = q^2(R_d + L - u_d)^2$ yields
$$
q(R_d + L - u_d) = 2q\cos\phi_d - q(\gamma + 1)\cos(\omega_q\phi_d) + (1 - q)\cos\phi_d = (1 + q)\cos\phi_d - q(\gamma + 1)\cos(\omega_q\phi_d),
$$
proving (4.12). At $\gamma = \gamma_{\mathrm{sat}}(q)$, substituting $(\gamma_{\mathrm{sat}} + 1)\cos(\omega_q\phi_{\mathrm{sat}}) = \cos\phi_{\mathrm{sat}}$ gives $R(\gamma_{\mathrm{sat}}, q, 1/\tilde{q}) = \cos^2\phi_{\mathrm{sat}} = \frac{2(1 + q) - q(\gamma_{\mathrm{sat}} + 1)^2}{2 + q}$.

For $\omega_q = m/n$, $\sin(m\psi) = U_{m - 1}(\cos\psi)\sin\psi$, $\sin(n\psi) = U_{n - 1}(\cos\psi)\sin\psi$, $\cos(n\psi) = T_n(\cos\psi)$, and $\cos(m\psi) = T_m(\cos\psi)$ immediately yield the Chebyshev reduction in Part (2):
- At $q = 1/7$ ($\omega_q = 2$): $2\cos\phi_d = \frac{4}{\gamma + 1} \implies \cos\phi_d = \frac{2}{\gamma + 1}$, $\cos(2\phi_d) = \frac{8}{(\gamma + 1)^2} - 1$; existence $\gamma + 1 < 2\sqrt{2}$ and Branch B $(\gamma + 1)\cos(2\phi_d) - \cos\phi_d = \frac{6 - (\gamma + 1)^2}{\gamma + 1} \ge 0$ hold iff $\gamma \in (1, \sqrt{6} - 1]$; substituting into (4.12) gives $\big[\frac{8}{7}\frac{2}{\gamma + 1} - \frac{1}{7}(\frac{8}{\gamma + 1} - \gamma - 1)\big]^2 = \big(\frac{\gamma^2 + 2\gamma + 9}{7(\gamma + 1)}\big)^2$, proving (4.13).
- At $q = 1/17$ ($\omega_q = 3$): $4\cos^2\phi_d - 1 = \frac{6}{\gamma + 1} \implies \cos\phi_d = \frac{1}{2}\sqrt{\frac{\gamma + 7}{\gamma + 1}}$, $\cos(3\phi_d) = \frac{2(2 - \gamma)}{\gamma + 1}\cos\phi_d$; existence $\gamma + 1 < 3$ and Branch B $(\gamma + 1)\cos(3\phi_d) - \cos\phi_d = (3 - 2\gamma)\cos\phi_d \ge 0$ hold iff $\gamma \in (1, 3/2]$; substituting into (4.12) gives $\big(\frac{\gamma + 7}{17}\sqrt{\frac{\gamma + 7}{\gamma + 1}}\big)^2 = \frac{(\gamma + 7)^3}{289(\gamma + 1)}$, proving (4.14).

Finally, for Part (3), consider first rational $\omega_q = m/n \in \mathbb{Q}_{>1}$ and any $s \in (0, s_{\mathrm{cut}}(L)]$. Since $\Theta(s; L) = \omega_q\Delta\phi(s; L) - \arcsin(\tilde{q}L) \le 0$, we have $0 < \omega_q\Delta\phi(s; L) \le \arcsin(\tilde{q}L) \le \frac{\pi}{2}$, hence $\psi := \Delta\phi(s; L)/n = \omega_q\Delta\phi(s; L)/m \in (0, \frac{\pi}{2m}] \subset (0, \frac{\pi}{2n})$. Because $T_n(x) = \cos(n\arccos x)$ is strictly increasing on $[\cos(\frac{\pi}{2m}), 1] \subset [\cos(\frac{\pi}{n}), 1]$, $x = \cos\psi$ is the unique root in $[\cos(\frac{\pi}{2m}), 1)$ of $T_n(x) = \cos\Delta\phi(s; L) = \sqrt{1 - c(L)^2 L^2}\sqrt{1 - c(L)^2(L - s)^2} + c(L)^2 L(L - s)$, with $\sin\psi = \sqrt{1 - x^2}$ and $\sin\Delta\phi(s; L) = c(L)L\sqrt{1 - c(L)^2(L - s)^2} - c(L)(L - s)\sqrt{1 - c(L)^2 L^2}$. Then $\cos(\omega_q\Delta\phi) = T_m(x)$ and $\sin(\omega_q\Delta\phi) = U_{m-1}(x)\sqrt{1 - x^2}$, and the angle-addition formulas
$$
\sin\Theta = \sin(\omega_q\Delta\phi)\sqrt{1 - (\tilde{q} L)^2} - \cos(\omega_q\Delta\phi)\,(\tilde{q} L), \qquad
\cos\Theta = \cos(\omega_q\Delta\phi)\sqrt{1 - (\tilde{q} L)^2} + \sin(\omega_q\Delta\phi)\,(\tilde{q} L),
$$
$$
\cos\bar{\alpha} = \cos\Theta\sqrt{1 - \bar{R}_s^2} - \sin\Theta\,\bar{R}_s, \qquad
\sin\bar{\alpha} = \sin\Theta\sqrt{1 - \bar{R}_s^2} + \cos\Theta\,\bar{R}_s
$$
eliminate every inverse trigonometric and circular function identically from $\bar{z}(s; L)$, $T(s; L)$, $N(s; L)$, $\chi(s; L)$, $h(s; L)$, $h_s(s; L)$, and (4.8). Conversely, for irrational $\omega_q \notin \mathbb{Q}$, $\cos(\omega_q\phi)$ (and similarly $\sin(\omega_q\phi)$) cannot satisfy any nontrivial polynomial relation $P(\cos\phi, \cos(\omega_q\phi)) \equiv 0$ on a nonempty open interval: by analytic continuation to $\mathbb{C}$, choosing $\phi_0 \in \mathbb{R}$ with $P(\cos\phi_0, \cdot) \not\equiv 0$ and shifting $\phi_0 \mapsto \phi_0 + 2\pi k$ ($k \in \mathbb{Z}$) keeps $\cos\phi$ fixed while producing infinitely many distinct values $\{\cos(\omega_q(\phi_0 + 2\pi k)) : k \in \mathbb{Z}\}$ (each value is attained at most twice, since among any three distinct integers $k_1, k_2, k_3$ with equal cosines, two satisfy $2\pi(k_a - k_b)\omega_q \in 2\pi\mathbb{Z}$, contradicting $\omega_q \notin \mathbb{Q}$), contradicting $\deg_2 P < \infty$. Hence for $\omega_q \notin \mathbb{Q}$, no finite-degree algebraic elimination in terms of $\cos\Delta\phi, \sin\Delta\phi$ exists.

This completes the proof of Master Theorem **MAIN**. $\blacksquare$

---

