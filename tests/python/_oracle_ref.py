"""A small, readable pure-numpy reference of miter's symmetric (oblivious) GBDT.

Scope (the "simplest configuration"): numeric features only, axis splits only (m_mult=0), no CTR,
no EFB, no bagging/feature_fraction, no early stopping, linear Q16 quantizer. Objectives: L2
regression, binary logloss, multiclass softmax (per-class trees, or the shared-structure layout).
Optional: sample weights, NaN, min_data_in_leaf, min_sum_hessian_in_leaf, min_gain_to_split,
max_depth, honest_min_depth (H3).

Conventions replicated from the C++ (miter 524cad7), with file:line pointers:
  quantizer  src/data/quantizer.cpp:46-66,180-197   lo/hi = type-7 quantiles 1e-4 / 1-1e-4 of finite
             values; u = clamp(floor((x-lo)*scale + 0.5), 0, 65534), NaN -> 65535
  binner     src/data/axis_binner.cpp:44-131        edges = strictly increasing ceil(np.quantile(u,
             i/max_bin)), i = 1..max_bin-1; bin(u) = #edges <= u; split "bin <= b" <=> u < edges[b]
  init       src/core/objective.cpp:93-235          mean / logit(mean) / centred log class priors
  grads      src/core/objective.cpp:237-476         float32 g,h; binary h = max(p(1-p),1e-16);
             multiclass h = w * max(2p(1-p),1e-16)
  level      src/core/symmetric_tree.cpp:487-...    one split per level, gain = sum over leaves of
             GL^2/(HL+lam) + GR^2/(HR+lam) - G^2/(H+lam)
  validity   src/core/symmetric_internal.hpp:204-436 per leaf: lc<=1 -> no term; empty side -> no
             term; side count < min_c -> whole candidate invalid; side hessian < min_h -> invalid
             unless that side's h <= 0 (or hr <= 1e-12*H), then no term; with lam = 0 and
             min_h = 0, a side with h <= 0 (or hr <= 1e-12*H) is empty too: no term
  choice     src/core/symmetric_axis.cpp:493-541    strict '>' : first feature, then lowest bin,
             NaN-left before NaN-right; extra "finite left | NaN right" candidate last
  leaf       src/core/symmetric_tree.cpp:1065-1070  lr * -G/(H+lam), 0 for empty leaves
  leaf ids   src/core/symmetric_tree.cpp:92         id = (id << 1) | (goes_left ? 0 : 1)
"""

from __future__ import annotations

import numpy as np

MASK = (1 << 64) - 1
NAN_CODE = 65535
MAX_CODE = 65534


# ---------------------------------------------------------------- data -----------------------------
def quantile7(sorted_vals, q):
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = int(np.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    a, b = sorted_vals[lo], sorted_vals[hi]
    return a if (a == b or frac == 0.0) else a + frac * (b - a)


def fit_quantizer(col):
    v = np.sort(col[np.isfinite(col)])
    if len(v) == 0:
        return (0.0, 0.0, True)
    lo, hi = quantile7(v, 1e-4), quantile7(v, 1.0 - 1e-4)
    if hi == lo:
        lo, hi = v[0], v[-1]
    if hi <= lo:
        return (lo, 0.0, True)
    return (lo, MAX_CODE / (hi - lo), False)


def encode(col, q):
    lo, scale, const = q
    out = np.empty(len(col), dtype=np.int64)
    for i, x in enumerate(col):
        if np.isnan(x):
            out[i] = NAN_CODE
        elif const:
            out[i] = 0
        else:
            v = (x - lo) * scale
            out[i] = (
                0
                if v <= 0
                else (
                    MAX_CODE
                    if v >= MAX_CODE
                    else int(min(max(np.floor(v + 0.5), 0), MAX_CODE))
                )
            )
    return out


def fit_binner(codes, max_bin=255):
    u = np.sort(codes[codes != NAN_CODE]).astype(np.float64)
    if len(np.unique(u)) <= 1:
        return np.zeros(0, dtype=np.int64)
    edges = []
    for i in range(1, max_bin):
        e = np.quantile(u, i * (1.0 / max_bin), method="linear")
        t = int(np.ceil(e))
        if not edges or t > edges[-1]:
            edges.append(t)
    return np.array(edges, dtype=np.int64)


class Data:
    def __init__(self, X, max_bin=255):
        self.n, self.p = X.shape
        self.q = [fit_quantizer(X[:, j]) for j in range(self.p)]
        self.codes = np.stack([encode(X[:, j], self.q[j]) for j in range(self.p)], 1)
        self.edges = [fit_binner(self.codes[:, j], max_bin) for j in range(self.p)]
        self.has_nan = [
            bool((self.codes[:, j] == NAN_CODE).any()) for j in range(self.p)
        ]
        self.nb = [len(e) + 1 if len(e) else 1 for e in self.edges]  # regular bins
        self.bins = np.zeros((self.n, self.p), dtype=np.int64)
        for j in range(self.p):
            c = self.codes[:, j]
            b = np.searchsorted(self.edges[j], c, side="right")
            self.bins[:, j] = np.where(c == NAN_CODE, self.nb[j], b)  # NaN bin = nb

    def transform_codes(self, X):
        return np.stack([encode(X[:, j], self.q[j]) for j in range(self.p)], 1)


# ---------------------------------------------------------------- objectives -----------------------
def sigmoid(z):
    return np.where(
        z >= 0,
        1.0 / (1.0 + np.exp(-np.abs(z))),
        np.exp(-np.abs(z)) / (1.0 + np.exp(-np.abs(z))),
    )


def init_score(obj, y, w):
    w1 = np.ones_like(y) if w is None else w
    # sequential sums, as objective.cpp:161-172 (one chunk for n <= kDetChunkRows)
    m = (
        float(np.cumsum(w1 * y)[-1] / np.cumsum(w1)[-1])
        if w is not None
        else float(np.cumsum(y)[-1] / len(y))
    )
    if obj == "reg":
        return m
    p0 = min(max(m, 1e-15), 1 - 1e-15)
    return float(np.log(p0 / (1 - p0)))


def mc_init(y, K, w):
    w1 = np.ones(len(y)) if w is None else w
    cw = np.array([w1[y == k].sum() for k in range(K)])
    ls = np.log(np.clip(cw / cw.sum(), 1e-15, 1.0))
    return ls - ls.mean()


def grads(obj, s, y, w):
    if obj == "reg":
        g = (s - y) if w is None else w * (s - y)
        h = np.ones_like(s) if w is None else w.copy()
    else:
        p = sigmoid(s)
        hh = np.maximum(p * (1 - p), 1e-16)
        g = (p - y) if w is None else w * (p - y)
        h = hh if w is None else w * hh
    return g.astype(np.float32), h.astype(np.float32)


def mc_grads(S, y, w):  # S: (K, n)
    z = S - S.max(0)
    e = np.exp(z)
    P = e / e.sum(0)
    K = S.shape[0]
    T = (np.arange(K)[:, None] == y[None, :]).astype(float)
    w1 = 1.0 if w is None else w[None, :]
    g = (w1 * (P - T)).astype(np.float32)
    h = (w1 * np.maximum(2 * P * (1 - P), 1e-16)).astype(np.float32)
    return g, h


# ---------------------------------------------------------------- RNG / hash -----------------------
def mix64(z):
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


class CounterRng:
    def __init__(self, seed, tree, node, cand, purpose):
        s = mix64(seed ^ 0x243F6A8885A308D3)
        for v in (tree, node, cand, purpose):
            s = mix64(s ^ v)
        self.state = 0x9E3779B97F4A7C15 if s == 0 else s
        self.spare = None

    def next_u64(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK
        return mix64(self.state)

    def uni(self):
        return ((self.next_u64() >> 11) + 0.5) * 2.0**-53

    def normal(self):
        if self.spare is not None:
            s, self.spare = self.spare, None
            return s
        u1, u2 = self.uni(), self.uni()
        r = np.sqrt(-2.0 * np.log(u1))
        th = 6.283185307179586476925286766559 * u2
        self.spare = r * np.sin(th)
        return r * np.cos(th)


def honest_in_b(seed, tree, row):
    z = (
        ((seed * 0x9E3779B97F4A7C15) & MASK)
        ^ (((tree + 0xE27E27) * 0xBF58476D1CE4E5B9) & MASK)
        ^ ((row * 0x94D049BB133111EB) & MASK)
    )
    z ^= z >> 30
    z = (z * 0xBF58476D1CE4E5B9) & MASK
    z ^= z >> 27
    z = (z * 0x94D049BB133111EB) & MASK
    z ^= z >> 31
    return (z & 1) == 1


# ---------------------------------------------------------------- tree -----------------------------
def leaf_term(gl, hl, gr, hr, ps, lam):
    return (gl * gl) / (hl + lam) + (gr * gr) / (hr + lam) - ps


def level_candidate_gain(left_g, left_h, left_c, G, H, C, ps, lam, min_h, min_c):
    """left_*: per-leaf sums of the left side. Returns (valid_any, bad, total)."""
    tot = 0.0
    anyv = False
    for lf in range(len(G)):
        lc = C[lf]
        if lc <= 1:
            continue
        c = left_c[lf]
        cr = lc - c
        if c <= 0 or cr <= 0:
            continue
        if c < min_c or cr < min_c:
            return anyv, True, tot
        h = left_h[lf]
        hr = H[lf] - h
        if h < min_h or hr < min_h:
            if h <= 0.0 or hr <= 1e-12 * H[lf]:
                continue
            return anyv, True, tot
        if lam <= 0.0 and min_h <= 0.0 and (h <= 0.0 or hr <= 1e-12 * H[lf]):
            continue  # no hessian on a side and no regulariser: the side counts as empty
        tot += leaf_term(left_g[lf], h, G[lf] - left_g[lf], hr, ps[lf], lam)
        anyv = True
    return anyv, False, tot


# ---------------------------------------------------------------- oblique (symmetric) --------------
def round_half_away(v):
    mag = np.floor(abs(v) + 0.5)
    return int(np.clip(-mag if v < 0 else mag, -16384, 16384))


def oblique_candidates(D, P, tree_index, level):
    """src/core/symmetric_oblique.cpp:745-790 + oblique.cpp:553-574: m = m_mult*ceil(sqrt(p_elig))
    candidates; RNG(seed, tree, level, j, 0): k = 2 + (u64 & 1), k distinct eligible features,
    Gaussian weights, quantized to int16 with max |w| = 2^14 (round half away from zero)."""
    elig = [f for f in range(D.p) if not D.q[f][2]]
    pe = len(elig)
    if P.get("m_mult", 0) <= 0 or pe < 2:
        return []
    m = P["m_mult"] * int(np.ceil(np.sqrt(pe)))
    out = []
    for j in range(m):
        rng = CounterRng(P["random_state"], tree_index, level, j, 0)
        k = P.get("k_proj", 0) or 2 + (rng.next_u64() & 1)
        k = min(k, pe, 8)
        if k < 2:
            out.append(None)
            continue
        picked = (
            list(range(pe)) if k >= pe else []
        )  # rng.hpp sample_k_distinct: no draws when k >= n
        while len(picked) < k:
            pick = rng.next_u64() % pe
            if pick not in picked:
                picked.append(pick)
        raw = [rng.normal() for _ in range(k)]
        wmax = max(abs(x) for x in raw)
        if not (wmax > 0):
            out.append(None)
            continue
        sc = 16384 / wmax
        out.append(([elig[i] for i in picked], [round_half_away(x * sc) for x in raw]))
    return out


def best_oblique(D, P, tree_index, level, leaf, gs, hs, G, H, C, ps, best_gain):
    lam, min_h, min_c, min_gain = (
        P["lambda_l2"],
        P["min_sum_hessian_in_leaf"],
        P["min_data_in_leaf"],
        P["min_gain_to_split"],
    )
    L = len(G)
    best = None
    for cand in oblique_candidates(D, P, tree_index, level):
        if cand is None:
            continue
        feats, w = cand
        cc = D.codes[:, feats] - 32768
        miss = (D.codes[:, feats] == NAN_CODE).any(1)
        proj = (cc * np.array(w, dtype=np.int64)).sum(1)
        if (~miss).sum() < 1:
            continue
        pmin, pmax = proj[~miss].min(), proj[~miss].max()
        has_miss = miss.any()
        if not (pmin < pmax or has_miss):
            continue
        rng_ = int(pmax - pmin + 1)
        b = np.where(miss, 64, ((proj - pmin) * 64) // rng_)
        idx = leaf * 65 + b
        hg = np.bincount(idx, gs, L * 65).reshape(L, 65)
        hh = np.bincount(idx, hs, L * 65).reshape(L, 65)
        hc = np.bincount(idx, None, L * 65).reshape(L, 65).astype(int)
        cg, ch, ccn = (
            np.cumsum(hg[:, :64], 1),
            np.cumsum(hh[:, :64], 1),
            np.cumsum(hc[:, :64], 1),
        )
        ng, nh, nc = hg[:, 64], hh[:, 64], hc[:, 64]

        def thr_of(bb, pmin=pmin, rng_=rng_):
            return int(pmin + ((bb + 1) * rng_ + 63) // 64)

        for bb in range(63):
            if has_miss:
                a_any, a_bad, a_tot = level_candidate_gain(
                    cg[:, bb] + ng,
                    ch[:, bb] + nh,
                    ccn[:, bb] + nc,
                    G,
                    H,
                    C,
                    ps,
                    lam,
                    min_h,
                    min_c,
                )
                if a_any and not a_bad and a_tot > min_gain and a_tot > best_gain:
                    best_gain = a_tot
                    best = (a_tot, feats, w, thr_of(bb), True)
            b_any, b_bad, b_tot = level_candidate_gain(
                cg[:, bb], ch[:, bb], ccn[:, bb], G, H, C, ps, lam, min_h, min_c
            )
            if b_any and not b_bad and b_tot > min_gain and b_tot > best_gain:
                best_gain = b_tot
                best = (b_tot, feats, w, thr_of(bb), None)
                best_b = bb
        if has_miss:
            b_any, b_bad, b_tot = level_candidate_gain(
                cg[:, 63], ch[:, 63], ccn[:, 63], G, H, C, ps, lam, min_h, min_c
            )
            if b_any and not b_bad and b_tot > min_gain and b_tot > best_gain:
                best_gain = b_tot
                best = (b_tot, feats, w, int(pmin + rng_), False)
        if (
            best is not None and best[4] is None
        ):  # no-NaN scan: NaN side = heavier hessian side
            if best[1] is feats:
                cum = ch[C > 0, best_b].sum()
                tot = H.sum()
                best = best[:4] + (bool(cum >= tot - cum),)
            else:
                best = best[:4] + (False,)
    return best


def grow_tree(D, g, h, P, tree_index):
    """g, h float32 arrays. Returns dict(levels=[...], leaf_values, leaf_ids)."""
    n = D.n
    lam, min_h, min_c, min_gain = (
        P["lambda_l2"],
        P["min_sum_hessian_in_leaf"],
        P["min_data_in_leaf"],
        P["min_gain_to_split"],
    )
    depth = min(max(P["max_depth"] if P["max_depth"] > 0 else 6, 1), 8)
    honest_from = P.get("honest", -1)
    g_ex = g.astype(np.float64)
    h_ex = h.astype(np.float64)
    if honest_from >= 0:
        inB = np.array(
            [honest_in_b(P["random_state"], tree_index, i) for i in range(n)]
        )
        gs = np.where(inB, 0.0, g_ex)
        hs = np.where(inB, 0.0, h_ex)
    else:
        inB = None
        gs, hs = g_ex, h_ex
    leaf = np.zeros(n, dtype=np.int64)
    levels = []
    for d in range(depth):
        if n < 2:
            break
        L = 1 << d
        G = np.bincount(leaf, gs, L)
        H = np.bincount(leaf, hs, L)
        C = np.bincount(leaf, None, L).astype(int)
        ps = np.where((C > 0) & (H + lam > 0), G * G / (H + lam), 0.0)
        best = None  # (gain, f, b, nan_left, final_nan)
        for f in range(D.p):
            nb = D.nb[f]
            hasn = D.has_nan[f]
            if nb < 2 and not hasn:
                continue
            bcol = D.bins[:, f]
            # per-leaf, per-bin sums (regular bins 0..nb-1, NaN bin nb)
            idx = leaf * (nb + 1) + bcol
            hg = np.bincount(idx, gs, L * (nb + 1)).reshape(L, nb + 1)
            hh = np.bincount(idx, hs, L * (nb + 1)).reshape(L, nb + 1)
            hc = np.bincount(idx, None, L * (nb + 1)).reshape(L, nb + 1).astype(int)
            cg, ch, cc = (
                np.cumsum(hg[:, :nb], 1),
                np.cumsum(hh[:, :nb], 1),
                np.cumsum(hc[:, :nb], 1),
            )
            ng, nh, nc = hg[:, nb], hh[:, nb], hc[:, nb]
            active_nan = hasn and nc[C > 0].sum() > 0
            cand_best = None

            def consider(gain, b, nl, fin, f=f):
                nonlocal cand_best
                if gain > min_gain and (cand_best is None or gain > cand_best[0]):
                    cand_best = (gain, f, b, nl, fin)

            for b in range(nb - 1):
                if active_nan:
                    a_any, a_bad, a_tot = level_candidate_gain(
                        cg[:, b] + ng,
                        ch[:, b] + nh,
                        cc[:, b] + nc,
                        G,
                        H,
                        C,
                        ps,
                        lam,
                        min_h,
                        min_c,
                    )
                    if a_any and not a_bad:
                        consider(a_tot, b, True, False)
                b_any, b_bad, b_tot = level_candidate_gain(
                    cg[:, b], ch[:, b], cc[:, b], G, H, C, ps, lam, min_h, min_c
                )
                if b_any and not b_bad:
                    consider(b_tot, b, False, False)
            if active_nan:
                T = nb - 1
                b_any, b_bad, b_tot = level_candidate_gain(
                    cg[:, T], ch[:, T], cc[:, T], G, H, C, ps, lam, min_h, min_c
                )
                if b_any and not b_bad:
                    consider(b_tot, T, False, True)
            if cand_best is not None and not active_nan:
                b = cand_best[2]
                cum_hl = ch[C > 0, b].sum()
                tot_h = H.sum()
                cand_best = cand_best[:3] + (bool(cum_hl >= tot_h - cum_hl), False)
            if cand_best is not None and (best is None or cand_best[0] > best[0]):
                best = cand_best
        obl = None
        if P.get("m_mult", 0) > 0:
            obl = best_oblique(D, P, tree_index, d, leaf, gs, hs, G, H, C, ps, -np.inf)
            if obl is not None and best is not None and not (obl[0] > best[0]):
                obl = None
        if best is None and obl is None:
            break
        if obl is not None:
            gain, feats, w, thr, nl = obl
            cc = D.codes[:, feats] - 32768
            miss = (D.codes[:, feats] == NAN_CODE).any(1)
            goes_left = np.where(
                miss, nl, (cc * np.array(w, dtype=np.int64)).sum(1) < thr
            )
            rec = dict(
                kind="oblique",
                features=feats,
                weights=w,
                threshold_i32=thr,
                nan_go_left=bool(nl),
                split_gain=gain,
            )
        else:
            gain, f, b, nl, fin = best
            thr = NAN_CODE if fin else int(D.edges[f][b])
            col = D.codes[:, f]
            goes_left = np.where(col == NAN_CODE, nl, col < thr)
            rec = dict(
                kind="axis",
                feature=f,
                threshold_u16=thr,
                nan_go_left=bool(nl),
                split_gain=gain,
                bin=b,
            )
        new_leaf = leaf * 2 + (~goes_left).astype(np.int64)
        if honest_from >= 0:

            def hscore(lf, nlv):
                ga = np.bincount(lf, gs, nlv)
                gb = np.bincount(lf, np.where(inB, g_ex, 0.0), nlv)
                hf = np.bincount(lf, h_ex, nlv)
                c = np.bincount(lf, None, nlv)
                m = (c > 0) & (hf + lam > 0)
                return float(
                    np.sum(np.where(m, ga * gb / np.where(m, hf + lam, 1.0), 0.0))
                )

            if d >= honest_from and hscore(new_leaf, 2 * L) - hscore(leaf, L) <= 0.0:
                break
        levels.append(rec)
        leaf = new_leaf
    L = 1 << len(levels)
    G = np.bincount(leaf, g_ex, L)
    H = np.bincount(leaf, h_ex, L)
    C = np.bincount(leaf, None, L)
    vals = np.where((C > 0) & (H + lam > 0), P["learning_rate"] * (-G / (H + lam)), 0.0)
    return dict(levels=levels, leaf_values=vals, leaf_ids=leaf)


def tree_leaf_ids(tree, codes):
    leaf = np.zeros(codes.shape[0], dtype=np.int64)
    for lv in tree["levels"]:
        if lv["kind"] == "oblique":
            cc = codes[:, lv["features"]] - 32768
            miss = (codes[:, lv["features"]] == NAN_CODE).any(1)
            gl = np.where(
                miss,
                lv["nan_go_left"],
                (cc * np.array(lv["weights"], dtype=np.int64)).sum(1)
                < lv["threshold_i32"],
            )
            leaf = leaf * 2 + (~gl).astype(np.int64)
            continue
        col = codes[:, lv["feature"]]
        gl = np.where(col == NAN_CODE, lv["nan_go_left"], col < lv["threshold_u16"])
        leaf = leaf * 2 + (~gl).astype(np.int64)
    return leaf


# ---------------------------------------------------------------- boosting -------------------------
def fit(X, y, obj, P, w=None, K=None, shared=None):
    D = Data(X, P.get("max_bin", 255))
    trees = []
    if obj != "mc":
        base = init_score(obj, y, w)
        s = np.full(D.n, base)
        for t in range(P["n_estimators"]):
            g, h = grads(obj, s, y, w)
            tr = grow_tree(D, g, h, P, t)
            s = s + tr["leaf_values"][tr["leaf_ids"]]
            trees.append(tr)
        return dict(D=D, base=base, trees=trees, train=s)
    K = int(y.max()) + 1 if K is None else K
    if shared is None:
        shared = K >= 4
    base = mc_init(y, K, w)
    S = np.repeat(base[:, None], D.n, 1)
    for t in range(P["n_estimators"]):
        g, h = mc_grads(S, y, w)
        if shared:
            rng = CounterRng(P["random_state"], t, 0, 0, 0x5E12)
            v = [rng.normal() for _ in range(K)]
            acc = np.zeros(D.n)
            for k in range(K):
                acc = acc + v[k] * g[k].astype(np.float64)
            sg = acc.astype(np.float32)
            sh = np.ones(D.n, np.float32) if w is None else w.astype(np.float32)
            tr = grow_tree(D, sg, sh, P, t * K)
            L = len(tr["leaf_values"])
            lid = tr["leaf_ids"]
            C = np.bincount(lid, None, L)
            LV = np.zeros((L, K))
            for k in range(K):
                Gk = np.bincount(lid, g[k].astype(np.float64), L)
                Hk = np.bincount(lid, h[k].astype(np.float64), L)
                LV[:, k] = np.where(
                    (C > 0) & (Hk + P["lambda_l2"] > 0),
                    P["learning_rate"] * (-Gk / (Hk + P["lambda_l2"])),
                    0.0,
                )
                S[k] += LV[lid, k]
            tr["leaf_values"] = LV.reshape(-1)
            trees.append(tr)
        else:
            for k in range(K):
                tr = grow_tree(D, g[k], h[k], P, t * K + k)
                S[k] += tr["leaf_values"][tr["leaf_ids"]]
                trees.append(tr)
    return dict(D=D, base=base, trees=trees, train=S.T.copy(), K=K, shared=shared)


def predict_raw(model, X):
    codes = model["D"].transform_codes(X)
    if "K" not in model:
        s = np.full(X.shape[0], model["base"])
        for tr in model["trees"]:
            s += tr["leaf_values"][tree_leaf_ids(tr, codes)]
        return s
    K = model["K"]
    S = np.repeat(np.asarray(model["base"])[None, :], X.shape[0], 0)
    if model["shared"]:
        for tr in model["trees"]:
            S += tr["leaf_values"].reshape(-1, K)[tree_leaf_ids(tr, codes)]
    else:
        for i, tr in enumerate(model["trees"]):
            S[:, i % K] += tr["leaf_values"][tree_leaf_ids(tr, codes)]
    return S
