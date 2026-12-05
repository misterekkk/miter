"""(Vendored unchanged from exp/early-stopping cc7fb46 benchmarks/early_stopping/report_stats.py for OSR.)

Reporting statistics of METHODOLOGY_v3 (reported next to the v2 median rule; they do not replace it).

Input: a per-problem vector `rel` (percent, negative = the arm is better than BASE).

- hodges_lehmann(rel): median of the Walsh averages (x_i + x_j) / 2, i <= j.
- wilcoxon_ci(rel, conf): distribution-free CI of the pseudo-median from the order statistics of the Walsh
  averages; exact signed-rank null distribution for n <= 400 (zeros kept, as in the Walsh-average construction).
- wilcoxon_p_less(rel): one-sided signed-rank p for "median < 0" (zeros dropped, exact for n <= 400 without ties,
  normal approximation with tie correction otherwise).
- bayes_signrank(rel, rope): Bayesian signed-rank test (Benavoli, Corani, Demsar, Zaffalon, JMLR 18, 2017; the
  baycomp construction): Dirichlet-process posterior with a pseudo-observation at 0 of weight `prior`;
  returns P(left), P(rope), P(right) (share of posterior samples in which that region has the largest mass) and
  the posterior means of the three masses. left = rel < -rope = "better by more than rope".
- nb_scale(d, n_test, n_train): Nadeau-Bengio corrected sd of J resampled paired differences,
  sqrt((1/J + n_test/n_train) * var(d)).
- pbo_cscv(perf, n_blocks): probability of backtest overfitting by combinatorially symmetric CV over problems
  (Bailey, Borwein, Lopez de Prado, Zhu 2017). perf: problems x candidates, lower is better (rel).
- summarize(rel, rope): all of the above in one dict.

    python report_stats.py selftest          # synthetic unit checks (seconds)
"""

from __future__ import annotations

import itertools
import math
import sys

import numpy as np


def walsh(x):
    x = np.asarray(x, float)
    i, j = np.triu_indices(len(x))
    return np.sort((x[i] + x[j]) / 2.0)


def hodges_lehmann(x):
    return float(np.median(walsh(x))) if len(x) else float("nan")


def _signrank_cdf(n):
    """cdf[k] = P(T+ <= k) under H0 for n untied nonzero observations (exact, by counting)."""
    m = n * (n + 1) // 2
    c = np.zeros(m + 1)
    c[0] = 1.0
    for r in range(1, n + 1):
        c[r:] = c[r:] + c[:-r].copy()
    c /= c.sum()
    return np.cumsum(c)


def wilcoxon_ci(x, conf=0.90):
    """Two-sided `conf` CI of the pseudo-median (HL) from Walsh-average order statistics."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return (float("nan"), float("nan"))
    w = walsh(x)
    m = len(w)
    a = (1 - conf) / 2
    if n <= 400:
        cdf = _signrank_cdf(n)
        k = int(np.searchsorted(cdf, a, side="right"))  # largest k with P(T <= k-1) <= a  -> k = #cdf entries <= a
    else:
        mu, sd = m / 2, math.sqrt(n * (n + 1) * (2 * n + 1) / 24)
        k = int(math.floor(mu - 0.5 - sd * _norm_ppf(1 - a)))
    k = max(k, 1)
    if k > m // 2:
        return (float(w[0]), float(w[-1]))
    return (float(w[k - 1]), float(w[m - k]))


def _norm_ppf(p):
    # Acklam-free: bisection on erf is enough here
    lo, hi = -10.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if 0.5 * (1 + math.erf(mid / math.sqrt(2))) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def wilcoxon_p_less(x):
    """One-sided p for H1: location < 0 (zeros dropped)."""
    x = np.asarray(x, float)
    x = x[x != 0]
    n = len(x)
    if n == 0:
        return 1.0
    a = np.abs(x)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(n)
    ranks[order] = np.arange(1, n + 1)
    # average ranks for ties
    _, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = sums[inv] / cnt[inv]
    t_plus = ranks[x > 0].sum()
    if n <= 400 and np.all(cnt == 1):
        cdf = _signrank_cdf(n)
        return float(cdf[int(round(t_plus))])
    mu = n * (n + 1) / 4
    var = n * (n + 1) * (2 * n + 1) / 24 - np.sum(cnt ** 3 - cnt) / 48
    z = (t_plus - mu + 0.5) / math.sqrt(var)  # continuity correction toward H0
    return float(0.5 * (1 + math.erf(z / math.sqrt(2))))


def bayes_signrank(x, rope=0.5, prior=0.5, nsamples=20000, seed=0):
    x = np.asarray(x, float)
    z = np.r_[0.0, x]
    s = z[:, None] + z[None, :]
    left, right = (s < -2 * rope).astype(float), (s > 2 * rope).astype(float)
    rng = np.random.default_rng(seed)
    w = rng.dirichlet(np.r_[prior, np.ones(len(x))], nsamples)
    th_l = np.einsum("si,ij,sj->s", w, left, w)
    th_r = np.einsum("si,ij,sj->s", w, right, w)
    th_0 = 1.0 - th_l - th_r
    th = np.stack([th_l, th_0, th_r], 1)
    win = np.bincount(th.argmax(1), minlength=3) / nsamples
    return dict(p_left=float(win[0]), p_rope=float(win[1]), p_right=float(win[2]),
                mean_left=float(th_l.mean()), mean_rope=float(th_0.mean()), mean_right=float(th_r.mean()))


def nb_scale(d, n_test, n_train):
    d = np.asarray(d, float)
    j = len(d)
    if j < 2:
        return float("nan")
    return float(math.sqrt((1.0 / j + n_test / n_train) * np.var(d, ddof=1)))


def pbo_cscv(perf, n_blocks=8, seed=0):
    """perf: (problems x candidates), lower is better. Problems are shuffled once (seed) into n_blocks blocks;
    for every half/half split the in-sample winner (lowest median) is ranked out of sample.
    Returns dict(pbo, n_splits, logits)."""
    perf = np.asarray(perf, float)
    n, c = perf.shape
    rng = np.random.default_rng(seed)
    blocks = np.array_split(rng.permutation(n), n_blocks)
    logits = []
    for comb in itertools.combinations(range(n_blocks), n_blocks // 2):
        ins = np.concatenate([blocks[b] for b in comb])
        oos = np.concatenate([blocks[b] for b in range(n_blocks) if b not in comb])
        win = int(np.argmin(np.median(perf[ins], 0)))
        m_oos = np.median(perf[oos], 0)
        # relative rank of the winner out of sample, 1 = best; omega in (0, 1), higher = better
        rank_better = np.sum(m_oos > m_oos[win]) + 0.5 * (np.sum(m_oos == m_oos[win]) - 1)
        omega = (rank_better + 1) / (c + 1)
        logits.append(math.log(omega / (1 - omega)))
    logits = np.array(logits)
    return dict(pbo=float(np.mean(logits <= 0)), n_splits=len(logits), logits=logits)


def summarize(rel, rope=0.5, conf=0.90):
    rel = np.asarray(rel, float)
    lo, hi = wilcoxon_ci(rel, conf)
    b = bayes_signrank(rel, rope)
    return dict(n=len(rel), n_nonzero=int(np.sum(rel != 0)), median=float(np.median(rel)),
                hl=hodges_lehmann(rel), wci_lo=lo, wci_hi=hi, p_wilcoxon_less=wilcoxon_p_less(rel),
                p_better_rope=b["p_left"], p_equiv_rope=b["p_rope"], p_worse_rope=b["p_right"],
                mass_better=b["mean_left"])


def fmt(s, conf=0.90):
    return (f"N {s['n']} (nonzero {s['n_nonzero']}) median {s['median']:+.2f}% | HL {s['hl']:+.2f}% "
            f"[{s['wci_lo']:+.2f}, {s['wci_hi']:+.2f}] ({int(conf * 100)}% Wilcoxon) p< {s['p_wilcoxon_less']:.3g} | "
            f"Bayes SR P(better >ROPE) {s['p_better_rope']:.2f} P(ROPE) {s['p_equiv_rope']:.2f} "
            f"P(worse) {s['p_worse_rope']:.2f}")


def _selftest():
    rng = np.random.default_rng(1)
    # 1. exact signed-rank cdf vs brute force (n = 8)
    n = 8
    tp = [sum(r + 1 for r in range(n) if (m >> r) & 1) for m in range(2 ** n)]
    brute = np.cumsum(np.bincount(tp, minlength=n * (n + 1) // 2 + 1)) / 2 ** n
    assert np.allclose(_signrank_cdf(n), brute), "signrank cdf"
    # 2. p-value vs brute force on untied data
    x = rng.normal(-0.3, 1, 8)
    rk = np.argsort(np.argsort(np.abs(x))) + 1
    t_obs = rk[x > 0].sum()
    assert abs(wilcoxon_p_less(x) - np.mean(np.array(tp) <= t_obs)) < 1e-12, "p exact"
    # 3. HL: shift recovered
    x = rng.normal(-2.0, 1.0, 60)
    assert abs(hodges_lehmann(x) + 2.0) < 0.4, hodges_lehmann(x)
    lo, hi = wilcoxon_ci(x, 0.90)
    assert lo < hodges_lehmann(x) < hi < 0, (lo, hi)
    # 4. coverage of the 90% CI on symmetric data (t3 errors, n = 25): ~0.90
    cov = np.mean([(lambda c: c[0] <= 0 <= c[1])(wilcoxon_ci(rng.standard_t(3, 25), 0.90)) for _ in range(1000)])
    assert 0.86 <= cov <= 0.95, cov
    # 5. type-I of the one-sided p at 0.05 under H0, n = 30: ~0.05 (conservative allowed)
    rej = np.mean([wilcoxon_p_less(rng.normal(0, 1, 30)) < 0.05 for _ in range(1000)])
    assert 0.02 <= rej <= 0.075, rej
    # 6. Bayesian signed-rank: clear gain, pure zeros, clear harm
    b = bayes_signrank(rng.normal(-3, 1, 40), rope=0.5, nsamples=4000)
    assert b["p_left"] > 0.99, b
    b = bayes_signrank(np.zeros(40), rope=0.5, nsamples=4000)
    assert b["p_rope"] == 1.0, b
    b = bayes_signrank(rng.normal(+3, 1, 40), rope=0.5, nsamples=4000)
    assert b["p_right"] > 0.99, b
    b = bayes_signrank(rng.normal(0, 0.1, 40), rope=0.5, nsamples=4000)
    assert b["p_rope"] > 0.95, b
    # 7. NB scale: J = 3, n_test/n_train = 0.5 -> sqrt((1/3 + 0.5) * var)
    assert abs(nb_scale([1.0, 2.0, 3.0], 50, 100) - math.sqrt((1 / 3 + 0.5) * 1.0)) < 1e-12
    # 8. PBO: identical candidates -> ~0.5; one truly better candidate -> ~0
    noise = rng.normal(0, 1, (64, 10))
    p = pbo_cscv(noise)["pbo"]
    assert 0.25 <= p <= 0.75, p
    good = noise.copy()
    good[:, 3] -= 3.0
    assert pbo_cscv(good)["pbo"] == 0.0
    # 9. summary runs on the gated-arm shape (many exact zeros)
    s = summarize(np.r_[np.zeros(30), rng.normal(-1, 1, 20)])
    print(fmt(s))
    print("SELFTEST_OK")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        _selftest()
