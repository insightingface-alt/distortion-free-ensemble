"""
Proposition F verification.
Scheme: n candidate keys; each generation draws rho ~ U(n), uses key K_rho with
POSITION-indexed seeds: u_t[v] = PRF(K_rho, t, v). Exponential-race decoder.
Detector knows the key set, not rho. Score at key rho: S_rho = sum_t -ln(1 - u_t^{(rho)}[y_t]).
Under H0 (or wrong key), u[y_t] ~ U(0,1) iid  =>  S_rho ~ Gamma(T, 1) exactly.
Detection: max_rho S_rho > t(n, T) with t = GammaInv(T, (1-alpha)^(1/n)).

F1 check: distinct outputs / collision rate across regenerations vs n.
F2 check: minimal T for >=90% power at alpha=1e-3, as a function of log2 n. Expect linear.
"""
import hashlib, numpy as np
from scipy.stats import gamma as gamma_dist

V, S, ALPHA_DIR = 200, 20, 2.0
ALPHA_FP = 1e-3

def _rng(*parts):
    h = hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(h, "big"))

def ctx_dist(model_seed, ctx):
    r = _rng(model_seed, "h", ctx)
    return r.choice(V, size=S, replace=False), r.dirichlet(np.full(S, ALPHA_DIR))

def pos_uniforms(key, t, support):
    """u for each candidate token at position t (position-indexed, content-free)"""
    return np.array([_rng("prf", key, t, int(v)).random() for v in support])

def gen_wm(model_seed, key, T, prompt):
    seq = list(prompt); us = []
    for t in range(T):
        sup, probs = ctx_dist(model_seed, tuple(seq[-3:]))
        u = pos_uniforms(key, t, sup)
        idx = int(np.argmax(np.log(np.maximum(u,1e-15))/probs))
        seq.append(int(sup[idx])); us.append(float(u[idx]))
    return seq[len(prompt):], np.array(us)

# ---------- F2: signal distribution (independent of n) ----------
M, TMAX = 300, 400
inc = np.zeros((M, TMAX))
for r in range(M):
    pr = list(_rng("p", r).integers(0, V, size=3))
    toks, us = gen_wm(f"m{r}", f"K{r}", TMAX, pr)
    inc[r] = -np.log(np.maximum(1e-15, 1.0 - us))
cum = np.cumsum(inc, axis=1)   # S_true after T tokens, M samples
mean_rate = float(inc.mean())  # per-token evidence (score units)
print(f"per-token score mean under WM: {mean_rate:.3f} (H0 mean = 1.0)")

def min_T_for_power(n, power=0.9):
    for T in range(2, TMAX+1):
        thr = gamma_dist.ppf((1-ALPHA_FP)**(1.0/n), a=T, scale=1.0)
        if np.mean(cum[:, T-1] > thr) >= power:
            return T
    return None

ns = [1, 4, 16, 64, 256, 1024, 4096]
Tstars = [min_T_for_power(n) for n in ns]
print("bits :", [int(np.log2(n)) for n in ns])
print("T*   :", Tstars)
# linear fit T* vs ln n
x = np.log(np.array(ns)); y = np.array(Tstars, dtype=float)
slope, intercept = np.polyfit(x, y, 1)
resid = y - (slope*x + intercept)
print(f"linear fit: T* = {slope:.2f}·ln n + {intercept:.1f}   max|resid| = {np.abs(resid).max():.2f}")

# ---------- F2 sanity: analytic threshold vs Monte-Carlo (n=16, T=40) ----------
n_s, T_s = 16, 40
mc = np.max(_rng("mc").gamma(shape=T_s, scale=1.0, size=(4000, n_s)), axis=1)
thr_a = gamma_dist.ppf((1-ALPHA_FP)**(1.0/n_s), a=T_s, scale=1.0)
print(f"analytic thr {thr_a:.2f} vs MC 99.9% {np.quantile(mc, 1-ALPHA_FP):.2f}")

# ---------- F1: diversity / collision across regenerations ----------
print("\nF1: regenerations with n candidate keys (fixed prompt, 40 tokens, R=400 regens)")
R, Tg = 400, 40
for n in [1, 4, 16, 64, 256]:
    outs = set(); rho_draw = _rng("rho", n)
    for i in range(R):
        rho = int(rho_draw.integers(0, n))
        toks, _ = gen_wm("mdiv", f"K{rho}", Tg, [1,2,3])
        outs.add(tuple(toks))
    exp_distinct = n*(1-(1-1/n)**R)  # occupancy expectation
    print(f"  n={n:4d}: distinct={len(outs):4d} (기대 {exp_distinct:6.1f})  충돌률≈{1-len(outs)/min(R,n) if n<R else 0:.3f}")
