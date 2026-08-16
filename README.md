# Distortion-Free Is an Ensemble Statement

Inside one fixed key, a watermarked LLM is a deterministic dynamical system.
Four small theorems, a toy model, and interactive demos on what "distortion-free"
watermarking does — and doesn't — promise.

A reply to the interactive explainer *"Why Watermarking Doesn't Affect Quality."*

**Live page (interactive demos):** https://insightingface-alt.github.io/distortion-free-ensemble/
**Claude artifact version:** https://claude.ai/public/artifacts/02d62750-9526-4a9a-91bd-5509902fc2ca
**Discussion (X):** https://x.com/blue_pill_x/status/2088964206305648912

## TL;DR

- The explainer's per-step claim is correct, and it composes: averaged over keys, a whole generation — even a whole conversation — is an ordinary sample (verified here; TV gap 0.018–0.020 across 3,000 keys).
- But "distortion-free" quantifies over the ensemble of keys, and a user talks inside one fixed key, where generation is deterministic: same key + same prompt → byte-identical output, so regeneration diversity is zero and self-consistency / best-of-n collapse.
- In windowed schemes, a revisited k-gram replays its randomness. **Theorem C** gives the exact shared-noise agreement probability in closed form; disagreement ≤ 2·TV/(1+TV). Amplification over fresh dice is 2^H₂ — largest at exactly the high-entropy forks that carry the watermark (measured: 0.047 → 0.998).
- In the toy model, turn 2 echoed turn 1 at 45% verbatim with **zero quoting** — both turns flow on the same key-determined functional graph. Per-turn key rotation drops it to 0%, priced at detection (alignment search; every bit of entropy returned as diversity is a bit the detector must search).
- Net: {detectability, edit robustness, inter-generation diversity, practical distortion-freeness} form a trade-off set. No scheme maxes all four. "Zero quality loss" prices one axis of a four-axis object.

## Contents

- `index.html` — the full write-up: theorems with proofs, offline results, and three in-browser demos (regeneration determinism, lock-in, multi-turn echo). Self-contained single file; KaTeX loaded from CDN.
- `sim.py` — the offline simulation (Python + numpy) behind every charted number. `python3 sim.py` reproduces the results. Also embedded in full at the bottom of the page.

## Scope

The theorems concern schemes whose randomness is a function of (key, context window) — the deployed kind. Magnitudes from the toy model do not transfer to real LLMs; the mechanism does. Section 07 of the page records what the original objection got wrong, the honest limits of the toy, and the cost of each known mitigation (repeated-context skipping, key rotation / random offsets, entropy pooling).

## Credits

BluePill (푸른알약), built in conversation with Claude Fable 5 (Anthropic), August 2026.
Errors are ours; corrections welcome — open an issue.
