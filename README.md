# Distortion-Free Is an Ensemble Statement

**Fixed-key dynamics of LLM watermarking — an interactive research note.**
Six small results, a toy model, and in-browser demos on where the
"distortion-free" guarantee ends.

**Live note (interactive demos):** https://insightingface-alt.github.io/distortion-free-ensemble/
**Discussion (X):** https://x.com/blue_pill_x/status/2088989983550140827

## TL;DR

- The standard claim is right as far as it goes: per-step preservation composes by the chain rule, so averaged over keys a whole generation — even a whole conversation — is an ordinary sample (verified: TV gap 0.018–0.020 across 3,000 keys).
- But "distortion-free" quantifies over the ensemble of keys, and a user talks inside one fixed key, where generation is deterministic: same key + same prompt → byte-identical output; regeneration diversity is zero; self-consistency / best-of-n collapse.
- In windowed schemes a revisited k-gram replays its randomness. **Theorem C** gives the shared-noise agreement probability in closed form (disagreement ≤ 2·TV/(1+TV)); amplification over fresh dice is 2^H₂ — largest at exactly the high-entropy forks that carry the watermark (measured 0.047 → 0.998).
- With one fixed key, turn 2 echoed turn 1 at 45% verbatim with **zero quoting** — both turns flow on the same key-determined functional graph. Per-turn keys drop it to 0%.
- **Proposition F (new in v1.1)** proves the exchange rate behind every mitigation: injecting n-way generation-time randomness caps diversity at log₂ n bits and inflates the detector's evidence requirement by exactly ln n nats. Verified: minimum detectable length T* = 1.03·ln n + 6.7 across 12 injected bits (max residual 0.57 tokens).
- Net: {detectability, edit robustness, inter-generation diversity, practical distortion-freeness} trade off. One edge is now a theorem here (Prop F), one is known impossibility (Zhang et al.), one is quantified on the collision side (Theorems B–D). The full face remains open.

## Contents

- `index.html` — the note: six results with proofs, offline experiments, three in-browser demos (regeneration determinism, lock-in, multi-turn echo), references, citation block, changelog. Self-contained; KaTeX via CDN.
- `sim.py` — offline simulation behind the charted numbers (Theorems B–E).
- `propF.py` — verification of Proposition F (diversity–evidence exchange rate).

## Scope and prior work

Results concern schemes whose randomness is a function of (key, context window) — the deployed kind — plus the general exchange law (Prop F) for any scheme injecting generation-time randomness. Toy-model magnitudes do not transfer to real LLMs; the mechanisms do. That key collisions break strict distortion-freeness was observed by Wu et al. (arXiv:2406.02603); this note adds the closed-form agreement law, the multi-turn attractor phenomenon, and Proposition F. Section 08 of the note records the honest limits and the cost of each known mitigation.

## Cite

See the "How to cite" block in the note. DOI via Zenodo: forthcoming.

## Credits

BluePill (푸른알약), written in conversation with Claude Fable 5 (Anthropic), August 2026.
This note began as a response to Thariq's interactive explainer "Why Watermarking Doesn't Affect Quality."
Errors are ours; corrections welcome — open an issue.
