"""MITER_EXP_BRD stop / step / stopv (research switches, off by default): the round controller of BRD v2.1 F8
against a numpy copy of the prototype's (notes/gemini_brd_v21/test_stop_f8.py, _run_fixed_or_incurr), and stopv:
the same stop beside a validation set's early stopping (whichever comes first)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from miter import MiterClassifier
from test_exp_brd_core import _BASE, _data, _env, _fit


def _log(kind: str, brd: str, path: Any, **kw: Any) -> list[dict[str, float]]:
    _fit(kind, brd, extra={"MITER_EXP_BRD_LOG": str(path)}, **kw)
    rows = []
    for line in path.read_text().splitlines():
        rows.append({k: float(v) for k, v in (t.split("=", 1) for t in line.split()[1:])})
    return rows


def _prototype(ev: list[float], q: list[float], lr: float, stop: bool, step: bool) -> tuple[list[float], int]:
    """test_stop_f8.py's controller on a given (evidence, posterior) sequence: the step used in each round and the
    number of rounds trained."""
    W = max(10, int(math.ceil(1.0 / lr)))
    lr_cur, streak, used = lr, 0, []
    for r in range(len(ev)):
        used.append(lr_cur)
        if r + 1 >= W:
            mean_ev = float(np.mean(ev[r + 1 - W : r + 1]))
            mean_q = float(np.mean(q[r + 1 - W : r + 1]))
            if stop:
                if mean_ev <= 0.0:
                    streak += 1
                    if streak >= W:
                        return used, r + 1
                else:
                    streak = 0
            if step:
                t = 1.0 + max(0.0, min(1.0, (mean_q - 0.5) / 0.4)) * max(0.0, min(1.0, mean_ev / 3.0))
                lr_cur = 0.9 * lr_cur + 0.1 * (lr * t)
    return used, len(ev)


@pytest.mark.parametrize(("kind", "brd"), [("bin", "core,step"), ("reg", "core,step"), ("mc3", "core,step"),
                                           ("noise", "core,stop"), ("bin", "core,stop,step")])
def test_controller_matches_prototype(kind: str, brd: str, tmp_path: Any) -> None:
    lr = 0.1
    rows = _log(kind, brd, tmp_path / "s.log", n_estimators=150, learning_rate=lr)
    ev = [r["ev"] for r in rows]
    q = [r["q"] for r in rows]
    used, n = _prototype(ev, q, lr, "stop" in brd, "step" in brd)
    assert n == len(rows)
    np.testing.assert_allclose([r["lr"] for r in rows], used, rtol=1e-5)  # the log prints 6 digits


def _fit_eval(brd: str, patience: int, **kw: Any) -> Any:
    X, y = _data("noise", n=1500)
    m = MiterClassifier(n_estimators=600, learning_rate=0.1, max_depth=6, lambda_l2=1.0, random_state=2, n_jobs=1,
                        early_stopping_rounds=patience, **kw)
    with _env({**_BASE, "MITER_EXP_BRD": brd}):
        m.fit(X[:1000], y[:1000], eval_set=[(X[1000:], y[1000:])])
    return m, X


def test_stop_is_inert_with_eval_set_but_stopv_acts() -> None:
    a, X = _fit_eval("core", 400)
    b, _ = _fit_eval("core,stop", 400)
    c, _ = _fit_eval("core,stopv", 400)
    np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))
    # pure noise: BRD's evidence stops the fit long before 400 rounds without a better validation loss
    assert len(c.val_loss_) < len(a.val_loss_)
    assert c.best_iteration_ <= len(c.val_loss_)


def test_stopv_without_eval_set_is_stop(tmp_path: Any) -> None:
    a = _fit("noise", "core,stop", n_estimators=300)
    b = _fit("noise", "core,stopv", n_estimators=300)
    assert a.best_iteration_ == b.best_iteration_
    X, _ = _data("noise")
    np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))
