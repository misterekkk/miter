"""fit(groups=) M5 (research switch MITER_EXP_GT_M5, src/core/exp_re.hpp): the fitted group random
intercepts and how predictions use them.

The model is y ~ loss(F(x) + b_g), b_g ~ N(0, tau2). The trees hold F only; the fit reports, for
each training group, the posterior mode b_hat_g (the BLUP) and the posterior variance v_g =
Var(b_g | data), all on the link scale, at the F of the kept model (best_iteration_).

Prediction for a row of group g:
- regression: E[y | x, g] = F(x) + b_hat_g for a group seen in training, F(x) for a new group
  (its effect has mean 0). The BLUP is already the shrunken estimate (weight H_g / (H_g + lambda)
  on the group's own residual mean), so no further shrinkage is applied at predict time.
- classification: sigmoid / softmax(F(x) + b_hat_g) for a seen group, of F(x) for a new one (the
  plug-in). Integrating b out instead (E sigmoid(F + b), b ~ N(0, tau2) for a new group, with the
  early stopping scored on that same averaged probability) was tried on dev and was not better
  (G7 +7.8% vs the plug-in, 4/5 seeds worse): the Laplace / PQL tau2 of a binary GLMM is biased
  low, and the early stop on the plug-in already picks the F whose sigmoid is best for new groups.
- raw scores (``num_iteration`` aside) stay F + b_hat_g / F: the conditional link.

Temporal effects (MITER_EXP_GT_M5_AR=1, with fit(time=); regression and binary): when the groups
are periods (eras), a new group is usually a future period, and the latest level of the effects
says more about it than their mean 0. The effects are then read as a state-space series: each
group's level a at its mean time follows a stationary AR(1) (Ornstein-Uhlenbeck for irregular
gaps), a_t = rho^d a_s + e, Var a = s2, observed through the group's Newton mean residual at the
kept F (variance phi / sum w for regression, 1 / sum p(1 - p) for binary). rho and s2 are not
picked: the Kalman likelihood is evaluated on a grid (rho in [0, 1), log innovation variance) and
the forecast is the likelihood-weighted average (flat prior on the grid) of rho^k a_T|T, the
filtered last level carried k steps forward. iid groups put the weight near rho = 0, so a new
group gets ~0 (the plain M5); persistent levels put it near 1 (the last level). k = |t - t_last|
/ dt (dt the median gap between group times) from predict(time=), at least 1; without time= a
new group is one step ahead. Seen groups keep their BLUP.
"""

from __future__ import annotations

import json
import warnings
from typing import Any

import numpy as np
from numpy.typing import NDArray

_KEY = "_m5_group_effects"


def _label(v: Any) -> Any:
    return v.item() if hasattr(v, "item") else v


class GroupEffects:
    """labels (list), b and v of shape (G,) or (G, K) (multiclass), tau2 (one for all classes)."""

    def __init__(self, labels: list[Any], b: NDArray[np.float64], v: NDArray[np.float64], tau2: Any,
                 temporal: dict[str, Any] | None = None) -> None:
        self.labels = [_label(x) for x in labels]
        self.temporal = temporal
        self.b = np.asarray(b, dtype=np.float64)
        self.v = np.asarray(v, dtype=np.float64)
        self.tau2 = np.asarray(tau2, dtype=np.float64)
        self.index = {lab: i for i, lab in enumerate(self.labels)}

    @property
    def multiclass(self) -> bool:
        return self.b.ndim == 2

    def public(self) -> tuple[dict[Any, Any], Any]:
        eff = {lab: (self.b[i].copy() if self.multiclass else float(self.b[i])) for i, lab in enumerate(self.labels)}
        return eff, float(self.tau2)

    def row_offsets(self, groups: Any, n: int, time: Any = None) -> tuple[NDArray[np.float64], NDArray[np.float64], int]:
        """(mean, variance) of each row's effect (rows x K for multiclass), and the number of rows
        of seen groups. groups None: every row is a new group. With temporal effects a new group's
        mean is the forecast at its time (one step ahead without time)."""
        shape = (n, self.b.shape[1]) if self.multiclass else (n,)
        mu = np.zeros(shape)
        if self.temporal is not None:
            mu += temporal_forecast(self.temporal, time, n)
        s2 = np.broadcast_to(self.tau2, shape).astype(np.float64).copy()
        if groups is None:
            return mu, s2, 0
        idx = np.array([self.index.get(_label(g), -1) for g in groups], dtype=np.int64)
        seen = idx >= 0
        mu[seen] = self.b[idx[seen]]
        s2[seen] = self.v[idx[seen]]
        return mu, s2, int(seen.sum())

    # -- persistence in the model file (the estimator_params JSON, under one reserved key) --
    def to_json(self) -> dict[str, Any] | None:
        kinds = {type(x) for x in self.labels}
        if not kinds <= {int, str, float, bool}:
            warnings.warn(
                "group labels of types other than int / str / float / bool cannot be stored in the "
                "model file; save_model drops group_effects_ (pickle keeps them)",
                UserWarning,
                stacklevel=4,
            )
            return None
        out = {
            "labels": self.labels,
            "b": self.b.tolist(),
            "v": self.v.tolist(),
            "tau2": self.tau2.tolist(),
        }
        if self.temporal is not None:
            out["temporal"] = self.temporal
        return out

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> GroupEffects:
        return cls(list(d["labels"]), np.asarray(d["b"]), np.asarray(d["v"]), np.asarray(d["tau2"]),
                   d.get("temporal"))


# -- temporal effects (MITER_EXP_GT_M5_AR) ------------------------------------------------------

_RHO = np.r_[np.linspace(0.0, 0.975, 40), 0.99, 0.995, 0.999]


def group_series(F: NDArray[np.float64], y: NDArray[np.float64], sw: NDArray[np.float64],
                 gid: NDArray[Any], n_g: int, tv: NDArray[np.float64], binary: bool
                 ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Per group: mean time, the Newton mean residual at F (b = 0) and its sampling variance."""
    w = np.bincount(gid, weights=sw, minlength=n_g)
    t = np.bincount(gid, weights=sw * tv, minlength=n_g) / w
    if binary:
        p = 1.0 / (1.0 + np.exp(-F))
        h = np.bincount(gid, weights=sw * p * (1.0 - p), minlength=n_g)
        r = np.bincount(gid, weights=sw * (y - p), minlength=n_g) / h
        return t, r, 1.0 / h
    res = y - F
    r = np.bincount(gid, weights=sw * res, minlength=n_g) / w
    within = np.sum(sw * (res - r[gid]) ** 2) / max(np.sum(sw) - n_g, 1.0)
    return t, r, within / w


def match_labels(labels: list[Any], new: Any) -> tuple[NDArray[np.int64], int]:
    """Codes of the labels `new` against the training labels; unseen labels get codes after them.
    Returns (codes, total number of groups)."""
    index = {_label(x): i for i, x in enumerate(labels)}
    codes = np.empty(len(new), dtype=np.int64)
    for i, g in enumerate(new):
        codes[i] = index.setdefault(_label(g), len(index))
    return codes, len(index)


def temporal_fit(t: NDArray[np.float64], r: NDArray[np.float64], s2: NDArray[np.float64]) -> dict[str, Any]:
    """Kalman likelihood of the AR(1) level model on the (rho, log q) grid; the filtered last level
    of each grid point and its posterior weight (only weights above 1e-9 are kept)."""
    o = np.argsort(t, kind="stable")
    t, r, s2 = t[o], r[o], s2[o]
    gaps = np.diff(t)
    dt = float(np.median(gaps[gaps > 0])) if np.any(gaps > 0) else 1.0
    d = np.r_[0.0, gaps / dt]
    scale = float(np.var(r) + np.mean(s2)) + 1e-12
    q = scale * np.geomspace(1e-4, 10.0, 41)
    rho, qq = (g.ravel() for g in np.meshgrid(_RHO, q, indexing="ij"))
    stat = qq / (1.0 - rho * rho)  # stationary variance of the level
    a = np.zeros_like(rho)
    P = stat.copy()
    ll = np.zeros_like(rho)
    for i in range(len(r)):
        if i:
            ph = rho ** d[i]
            a = ph * a
            P = ph * ph * P + stat * (1.0 - ph * ph)
        S = P + s2[i]
        e = r[i] - a
        ll -= 0.5 * (np.log(2.0 * np.pi * S) + e * e / S)
        K = P / S
        a = a + K * e
        P = (1.0 - K) * P
    w = np.exp(ll - ll.max())
    w /= w.sum()
    keep = w > 1e-9
    return {"rho": rho[keep].tolist(), "level": a[keep].tolist(), "weight": (w[keep] / w[keep].sum()).tolist(),
            "t_last": float(t[-1]), "dt": dt,
            "rho_mean": float(np.sum(w * rho)), "level_mean": float(np.sum(w * a))}


def temporal_forecast(tp: dict[str, Any], time: Any, n: int) -> NDArray[np.float64]:
    """The likelihood-weighted mean of rho^k a_T|T for each row (k steps after the last group)."""
    if time is None:
        k = np.ones(n)
    else:
        from ._structure import time_to_float

        k = np.maximum(np.abs(time_to_float(np.asarray(time)) - tp["t_last"]) / tp["dt"], 1.0)
    rho = np.asarray(tp["rho"])
    out: NDArray[np.float64] = (np.asarray(tp["weight"]) * np.asarray(tp["level"]) * rho[None, :] ** k[:, None]).sum(1)
    return out


def store(estimator_params: str, eff: GroupEffects | None) -> str:
    """estimator_params JSON with the effects under the reserved key (unchanged when None)."""
    if eff is None:
        return estimator_params
    payload = eff.to_json()
    if payload is None:
        return estimator_params
    d = json.loads(estimator_params) if estimator_params else {}
    d[_KEY] = payload
    return json.dumps(d, sort_keys=True)


def load(estimator_params: str) -> GroupEffects | None:
    if not estimator_params:
        return None
    try:
        d = json.loads(estimator_params)
    except ValueError:
        return None
    if not isinstance(d, dict) or _KEY not in d:
        return None
    return GroupEffects.from_json(d[_KEY])


def resolve_groups(X: Any, groups: Any, n: int, name: str = "groups") -> Any:
    """predict(groups= / time=): an array-like of n values, or the name of a column of the DataFrame X."""
    if groups is None:
        return None
    if isinstance(groups, str) and hasattr(X, "columns"):
        if groups not in X.columns:
            raise ValueError(f"{name}={groups!r} is not a column of X")
        return np.asarray(X[groups])
    arr = np.asarray(groups, dtype=object).ravel()
    if arr.shape[0] != n:
        raise ValueError(f"{name} has {arr.shape[0]} values, expected {n} (one per row)")
    return arr
