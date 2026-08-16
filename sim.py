"""
Toy autoregressive model + distortion-free (Aaronson/Gumbel-style) watermark.
Question: does windowed hash seeding (seed = PRF(key, last-k tokens)) create
self-reinforcing repetition that true randomness does not?

Regimes:
  A "hard":   model order m == watermark window k  (same k-gram => same dist + same randomness)
  B "smooth": dist mostly determined by last 2 tokens (85%) + perturbation from last 5 (15%),
              watermark window k=2. Models the smoothness of real LMs in context.

Methods:
  random   : fresh RNG each step (baseline)
  wm       : r = PRF(key, last-k tokens); token = argmax log(u_i)/p_i  (distortion-free per fresh draw)
  wm_skip  : like wm, but if the k-gram already occurred in this sequence, fall back to fresh RNG
             (SynthID-style repeated-context skip). Tracks watermarked-step fraction.
"""
import hashlib
import numpy as np
from functools import lru_cache

V = 200          # vocab size
S = 20           # support size per context

# ---------- toy model ----------

def _rng_from(*parts):
    h = hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(h, "big"))

class ToyLM:
    def __init__(self, model_seed, alpha, regime):
        self.seed = model_seed
        self.alpha = alpha
        self.regime = regime  # 'hard' (m=3) or 'smooth'
        self._cache = {}

    def dist(self, seq_tail):
        """conditional distribution given enough trailing tokens.
        returns (support ndarray[S], probs ndarray[S])"""
        if self.regime == "hard":
            ctx = tuple(seq_tail[-3:])
            key = ("h", ctx)
            if key in self._cache:
                return self._cache[key]
            rng = _rng_from(self.seed, "h", ctx)
            support = rng.choice(V, size=S, replace=False)
            probs = rng.dirichlet(np.full(S, self.alpha))
            self._cache[key] = (support, probs)
            return support, probs
        else:  # smooth: support+base from last2, perturbation from last5
            c2 = tuple(seq_tail[-2:])
            c5 = tuple(seq_tail[-5:])
            key = ("s", c2, c5)
            if key in self._cache:
                return self._cache[key]
            k2 = ("base", c2)
            if k2 in self._cache:
                support, base = self._cache[k2]
            else:
                rng = _rng_from(self.seed, "s2", c2)
                support = rng.choice(V, size=S, replace=False)
                base = rng.dirichlet(np.full(S, self.alpha))
                self._cache[k2] = (support, base)
            rng5 = _rng_from(self.seed, "s5", c5)
            pert = rng5.dirichlet(np.full(S, self.alpha))
            probs = 0.85 * base + 0.15 * pert
            probs = probs / probs.sum()
            self._cache[key] = (support, probs)
            return support, probs

def prf_uniforms(wm_key, kgram, n=S):
    rng = _rng_from("prf", wm_key, kgram)
    return rng.random(n)

# ---------- generation ----------

def generate(model, T, method, wm_key, run_rng, prompt, k):
    seq = list(prompt)
    seen_kgrams = set(tuple(seq[i:i+k]) for i in range(len(seq)-k+1))
    n_wm_steps = 0
    n_steps = 0
    # collision bookkeeping: kgram -> last chosen next token
    last_next = {}
    collisions = 0
    repeats_on_collision = 0
    # theoretical repeat baseline accumulator (sum p^2 at collision steps)
    sum_p2_at_coll = 0.0
    for _ in range(T):
        support, probs = model.dist(seq)
        kg = tuple(seq[-k:])
        is_coll = kg in last_next
        use_wm = False
        if method == "random":
            u = run_rng.random(S)
        elif method == "wm":
            u = prf_uniforms(wm_key, kg); use_wm = True
        elif method == "wm_skip":
            if kg in seen_kgrams and is_coll:
                u = run_rng.random(S)
            else:
                u = prf_uniforms(wm_key, kg); use_wm = True
        idx = int(np.argmax(np.log(u) / probs))
        tok = int(support[idx])
        if is_coll:
            collisions += 1
            sum_p2_at_coll += float(np.sum(probs**2))
            if tok == last_next[kg]:
                repeats_on_collision += 1
        last_next[kg] = tok
        seq.append(tok)
        seen_kgrams.add(tuple(seq[-k:]))
        n_steps += 1
        n_wm_steps += int(use_wm)
    return dict(seq=seq, collisions=collisions,
                repeats=repeats_on_collision,
                p2=sum_p2_at_coll,
                wm_frac=n_wm_steps / max(n_steps, 1))

# ---------- metrics ----------

def distinct_n(seq, n):
    grams = [tuple(seq[i:i+n]) for i in range(len(seq)-n+1)]
    return len(set(grams)) / max(len(grams), 1)

def distinct_n_curve(seq, n, checkpoints):
    seen = set(); out = []
    grams = [tuple(seq[i:i+n]) for i in range(len(seq)-n+1)]
    cnt = 0
    cps = iter(checkpoints)
    nxt = next(cps, None)
    for i, g in enumerate(grams, 1):
        seen.add(g); cnt = i
        if nxt is not None and i >= nxt:
            out.append(len(seen)/cnt)
            nxt = next(cps, None)
    while len(out) < len(checkpoints):
        out.append(len(seen)/max(cnt,1))
    return out

def is_looping(seq, tail=200, max_period=400):
    a = seq[-tail:]
    for p in range(1, max_period+1):
        if len(seq) < tail + p: break
        b = seq[-tail-p:-p]
        if a == b:
            return True
    return False

def shared_ngram_coverage(t1, t2, n=6):
    """fraction of turn-2 tokens covered by an n-gram appearing verbatim in turn 1"""
    g1 = set(tuple(t1[i:i+n]) for i in range(len(t1)-n+1))
    covered = np.zeros(len(t2), dtype=bool)
    for i in range(len(t2)-n+1):
        if tuple(t2[i:i+n]) in g1:
            covered[i:i+n] = True
    return covered.mean() if len(t2) else 0.0

# ---------- experiments ----------

def exp_single(regime, k, alphas, T, N, methods=("random","wm","wm_skip")):
    checkpoints = [100,200,400,600,800,1000,1200]
    res = {}
    for alpha in alphas:
        for method in methods:
            rr = dict(coll=[], rep=[], p2=[], loop=[], d3=[], curve=[], wmfrac=[], first_coll=[])
            for r in range(N):
                model = ToyLM(model_seed=f"m{r}", alpha=alpha, regime=regime)
                run_rng = np.random.default_rng(10_000 + r)
                prompt_rng = np.random.default_rng(20_000 + r)
                prompt = list(prompt_rng.integers(0, V, size=6))
                out = generate(model, T, method, wm_key=f"key{r}", run_rng=run_rng,
                               prompt=prompt, k=k)
                seq = out["seq"]
                rr["coll"].append(out["collisions"])
                rr["rep"].append(out["repeats"]/out["collisions"] if out["collisions"] else np.nan)
                rr["p2"].append(out["p2"]/out["collisions"] if out["collisions"] else np.nan)
                rr["loop"].append(is_looping(seq))
                rr["d3"].append(distinct_n(seq, 3))
                rr["curve"].append(distinct_n_curve(seq, 3, checkpoints))
                rr["wmfrac"].append(out["wm_frac"])
            res[(alpha, method)] = {kk: (np.nanmean(vv, axis=0) if kk=="curve" else float(np.nanmean(vv))) for kk, vv in rr.items()}
    return res, checkpoints

def exp_multiturn(alpha, T1, T2, N, quote=True, key_mode="fixed"):
    """smooth regime, k=2. key_mode: fixed | per_turn ; returns mean cross-turn 6-gram coverage"""
    cov = {"random": [], "wm": []}
    for r in range(N):
        model = ToyLM(model_seed=f"mt{r}", alpha=alpha, regime="smooth")
        prompt_rng = np.random.default_rng(30_000 + r)
        prompt = list(prompt_rng.integers(0, V, size=6))
        for method in ("random","wm"):
            run_rng = np.random.default_rng(40_000 + r)
            key1 = f"K{r}"
            o1 = generate(model, T1, method, key1, run_rng, prompt, k=2)
            t1 = o1["seq"][len(prompt):]
            # user message: quotes 3 spans of length 4 from turn1 (+ a little noise)
            urng = np.random.default_rng(50_000 + r)
            if quote:
                spans = []
                for _ in range(3):
                    s = int(urng.integers(0, len(t1)-4))
                    spans.extend(t1[s:s+4])
                user = spans + list(urng.integers(0, V, size=4))
            else:
                user = list(urng.integers(0, V, size=16))
            ctx = o1["seq"] + user
            key2 = key1 if key_mode == "fixed" else f"K{r}b"
            o2 = generate(model, T2, method, key2, run_rng, ctx, k=2)
            t2 = o2["seq"][len(ctx):]
            cov[method].append(shared_ngram_coverage(t1, t2, n=6))
    return {m: float(np.mean(v)) for m, v in cov.items()}

def exp_sanity(alpha, n_keys=3000):
    """distortion-freeness across keys: TV distance of first-token dist (hard regime)"""
    model = ToyLM(model_seed="sanity", alpha=alpha, regime="hard")
    prompt = [1,2,3,4,5,6]
    support, probs = model.dist(prompt)
    # wm across keys
    counts_wm = np.zeros(S); counts_rd = np.zeros(S)
    rng = np.random.default_rng(0)
    for i in range(n_keys):
        u = prf_uniforms(f"sk{i}", tuple(prompt[-3:]))
        counts_wm[int(np.argmax(np.log(u)/probs))] += 1
        u2 = rng.random(S)
        counts_rd[int(np.argmax(np.log(u2)/probs))] += 1
    tv_wm = 0.5*np.abs(counts_wm/n_keys - probs).sum()
    tv_rd = 0.5*np.abs(counts_rd/n_keys - probs).sum()
    return float(tv_wm), float(tv_rd)

if __name__ == "__main__":
    import json, time
    t0 = time.time()
    out = {}

    out["sanity"] = {str(a): exp_sanity(a) for a in (0.3, 2.0)}
    print("sanity done", time.time()-t0)

    hard, cps = exp_single("hard", k=3, alphas=(0.05,0.3,2.0), T=1200, N=30)
    out["hard"] = {f"{a}|{m}": {kk:(list(map(float,vv)) if hasattr(vv,'__len__') else vv) for kk,vv in d.items()}
                   for (a,m), d in hard.items()}
    out["checkpoints"] = cps
    print("hard done", time.time()-t0)

    smooth, _ = exp_single("smooth", k=2, alphas=(0.3,2.0), T=1200, N=30)
    out["smooth"] = {f"{a}|{m}": {kk:(list(map(float,vv)) if hasattr(vv,'__len__') else vv) for kk,vv in d.items()}
                     for (a,m), d in smooth.items()}
    print("smooth done", time.time()-t0)

    out["multiturn"] = {
        "quote_fixedkey": exp_multiturn(2.0, 400, 400, 30, quote=True,  key_mode="fixed"),
        "quote_perturn":  exp_multiturn(2.0, 400, 400, 30, quote=True,  key_mode="per_turn"),
        "noquote_fixed":  exp_multiturn(2.0, 400, 400, 30, quote=False, key_mode="fixed"),
    }
    print("multiturn done", time.time()-t0)

    with open("/home/claude/wm_exp/results.json","w") as f:
        json.dump(out, f, indent=1)
    print("TOTAL", time.time()-t0)
