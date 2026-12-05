"""Early-stopping round-choice rules of the ES prereg (notes/early_stopping/PREREG.md §3), shared by the runner
(run_es.py, decides at run time) and the audit replay (replay_es.py, recomputes from stored arrays).

Every rule returns the chosen round T (1-based) of one bag child. Inputs:
- vl: the child's per-round validation loss (val_loss_ of the union fit, float64);
- s_base: the round at which today's rule (adaptive patience) stops; rules that model "what the library sees"
  use vl[:s_base] only;
- L, G: per-row validation losses on the grid G (|G| x n_va, rounds G <= len(vl)).
"""

from __future__ import annotations

import math

import numpy as np

UNION = (600, 0.3, 20)  # logging fit: patience max(600, round(0.3 (best-1) + 20)) >= today's rule everywhere
GATE_NVA, GATE_MINORITY = 300, 30
FIX_NVA, FIX_T = 100, 100
MIN_T = 50
UNI_TOL = 0.01
MCS_Z = 1.0
BAGT_B = 50
ARMS = ["ES_BASE", "ES_MCS50", "ES_FIX100", "ES_UNI", "ES_UNI_MIN50", "ES_MIN50", "ES_MCS75", "ES_BAGT", "ES_POOL"]


def grid(max_rounds: int = 10000) -> np.ndarray:
    """<= 150 rounds: every round 1..50, step 2 to 100, step 5 to 200, then 50 log-spaced rounds to max_rounds."""
    tail = np.unique(np.round(np.geomspace(200, max_rounds, 51)).astype(int))[1:]
    g = np.unique(np.r_[np.arange(1, 51), np.arange(52, 101, 2), np.arange(105, 201, 5), tail])
    assert len(g) <= 150, len(g)
    return g


def patience(rounds: int, rate: float, offset: int, best_iter: int) -> int:
    if rate == 0.0:
        return rounds
    best_round = float(best_iter - 1 if best_iter > 0 else 0)
    return max(rounds, max(0, int(math.floor(rate * best_round + float(offset) + 0.5))))


def replay(vl, rounds, rate, offset, start: int = 1):
    """(best_iter, stop_round, truncated) of the library rule (booster.cpp) on a recorded curve; rounds < start
    never count as best (their losses are skipped). truncated = the curve ended before the rule stopped."""
    best, best_iter, since = np.inf, 0, 0
    for i, v in enumerate(vl):
        if i + 1 < start:
            continue
        if v < best - 1e-12:
            best, best_iter, since = v, i + 1, 0
        else:
            since += 1
            if rounds > 0 and since >= patience(rounds, rate, offset, best_iter):
                return best_iter, i + 1, False
    return best_iter, len(vl), True


def is_gated(kind: str, n_va: int, minority: int) -> bool:
    return n_va < GATE_NVA or (kind == "clf" and minority < GATE_MINORITY)


def is_fix(kind: str, n_va: int, minority: int) -> bool:
    return n_va < FIX_NVA or (kind == "clf" and minority < GATE_MINORITY)


def _prefix_dec_sse(x):
    """sse[k] = SSE of the best non-increasing fit to x[:k], k = 0..n (incremental PAVA)."""
    blocks, tot, out = [], 0.0, [0.0]
    for v in x:
        s, q, c = v, v * v, 1
        while blocks and blocks[-1][0] / blocks[-1][2] < s / c:
            s2, q2, c2 = blocks.pop()
            tot -= q2 - s2 * s2 / c2
            s, q, c = s + s2, q + q2, c + c2
        blocks.append((s, q, c))
        tot += q - s * s / c
        out.append(tot)
    return np.array(out)


def _pava(x, increasing):
    y = x if increasing else -x
    blocks = []
    for v in y:
        s, c = v, 1
        while blocks and blocks[-1][0] / blocks[-1][1] > s / c:
            s2, c2 = blocks.pop()
            s, c = s + s2, c + c2
        blocks.append((s, c))
    f = np.concatenate([np.full(c, s / c) for s, c in blocks]) if blocks else np.array([])
    return f if increasing else -f


def unimodal_fit(x):
    """Least-squares unimodal (non-increasing then non-decreasing) fit; split point by minimum total SSE."""
    x = np.asarray(x, float)
    pre = _prefix_dec_sse(x)
    suf = _prefix_dec_sse(x[::-1])[::-1]
    m = int(np.argmin(pre + suf))
    return np.r_[_pava(x[:m], False), _pava(x[m:], True)]


def uni_pick(vl, stop, tol=UNI_TOL, start=1):
    """Middle round of the flat bottom {t : fit(t) <= min fit * (1 + tol)} of the unimodal fit of vl[start-1:stop]."""
    seg = np.asarray(vl[start - 1:stop], float)
    f = unimodal_fit(seg)
    idx = np.flatnonzero(f <= f.min() * (1 + tol) + 1e-15)
    return int((idx[0] + idx[-1]) // 2) + start


def mcs_pick(L, G, s_base, q):
    """Paired-z confidence set of grid rounds <= s_base vs the grid argmin (z <= 1); its lower q-quantile."""
    keep = G <= s_base
    Lk, Gk = L[keep].astype(np.float64), G[keep]
    m = Lk.mean(1)
    i0 = int(np.argmin(m))
    d = Lk - Lk[i0]
    n = Lk.shape[1]
    sd = d.std(1, ddof=1) if n > 1 else np.zeros(len(Gk))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(sd > 0, d.mean(1) / (sd / math.sqrt(n)), np.where(d.mean(1) <= 0, -np.inf, np.inf))
    c = np.sort(Gk[z <= MCS_Z])
    return int(np.quantile(c, q, method="lower"))


def bagt_pick(L, G, s_base, seed):
    """Median (lower) of the grid argmins over B bootstrap resamples of the validation rows."""
    keep = G <= s_base
    Lk, Gk = L[keep].astype(np.float64), G[keep]
    n = Lk.shape[1]
    rng = np.random.default_rng(seed)
    its = [Gk[int(np.argmin(Lk[:, rng.integers(0, n, n)].mean(1)))] for _ in range(BAGT_B)]
    return int(np.quantile(np.sort(its), 0.5, method="lower"))


def pool_pick(curves, adaptive):
    """One T for the bag: today's rule on the sum of the given children's curves (truncated to the shortest)."""
    n = min(len(c) for c in curves)
    return replay(np.sum([np.asarray(c[:n]) for c in curves], axis=0), *adaptive)[0]


def choose(arm, kind, vl, n_va, minority, adaptive, L=None, G=None, seed=0, pool_t=None):
    """(T, truncated) of one child under one arm. Ungated children always keep today's best iteration."""
    b, s, _ = replay(vl, *adaptive)
    if arm == "ES_BASE" or not is_gated(kind, n_va, minority):
        return b, False
    if arm == "ES_MIN50":
        t, _, tr = replay(vl, *adaptive, start=MIN_T)
        return t, tr
    if arm == "ES_FIX100":
        return (FIX_T, False) if is_fix(kind, n_va, minority) else (b, False)
    if arm == "ES_UNI":
        return uni_pick(vl, s), False
    if arm == "ES_UNI_MIN50":
        return uni_pick(vl, max(s, MIN_T + 1), start=MIN_T), False
    if arm == "ES_MCS50":
        return mcs_pick(L, G, s, 0.5), False
    if arm == "ES_MCS75":
        return mcs_pick(L, G, s, 0.75), False
    if arm == "ES_BAGT":
        return bagt_pick(L, G, s, seed), False
    if arm == "ES_POOL":
        return int(pool_t), False
    raise ValueError(arm)


def selfcheck():
    xx = np.r_[np.linspace(1, 0.5, 20), np.full(10, 0.5), np.linspace(0.5, 0.8, 20)]
    assert np.allclose(unimodal_fit(xx), xx)
    assert uni_pick(xx, len(xx), 0.0) == 25
    g = grid()
    assert g[0] == 1 and g[-1] == 10000 and len(g) <= 150
    # MCS on a flat curve picks the middle of the grid range; on a sharp V it stays near the minimum
    rng = np.random.default_rng(0)
    G = g[g <= 400]
    flat = rng.normal(0.5, 0.2, (len(G), 200)).astype(np.float32)
    assert mcs_pick(flat, G, 400, 0.5) > 20
    sharp = (np.abs(G - 100)[:, None] / 50.0 + rng.normal(0, 0.05, (len(G), 200))).astype(np.float32)
    assert abs(mcs_pick(sharp, G, 400, 0.5) - 100) <= 10
    assert abs(bagt_pick(sharp, G, 400, 1) - 100) <= 10
    return len(g)


if __name__ == "__main__":
    print("es_rules selfcheck ok, |G| =", selfcheck())
