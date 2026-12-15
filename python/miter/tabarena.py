"""miter as an AutoGluon / TabArena model (regression, binary, and native softmax multiclass).

Requires ``autogluon.tabular`` (and ``tabarena`` plus ``ConfigSpace`` for the config generators);
neither is a dependency of miter. Usage inside a TabArena experiment::

    from miter.tabarena import MiterModel, config_generator_v14

The current tuning space is ``generate_configs_miter_v14`` (``miter.tuning_space``, numpy only);
``generate_configs_miter`` and ``generate_configs_miter_v12`` are kept unchanged for past results.

Apart from the unseen-category mapping below, the wrapper adds nothing to miter's own behaviour:
categorical columns (pandas ``category``, as AutoGluon produces them; ``object`` columns are cast
to ``category``) go to miter's native K1 handling (and optional C++20 online ordered CTRs when configured), NaN stays NaN (miter handles
it natively), and TabArena's ``time_limit`` is forwarded to miter's ``time_limit``. Early stopping
uses the bagging fold's validation set with the patience AutoGluon gives its own GBDTs
(``early_stopping_rounds="adaptive"``, the default here, from
``get_early_stopping_rounds(..., strategy="adaptive")``: max(300 up to 10,000 training rows, else
max(20, 300 * 10,000 / n); round(0.3 * best round + 20))). An int gives a fixed patience.

Multiclass uses miter's native C++20 softmax objective (vector leaves).

Unseen categories (wrapper hyperparameter ``unseen_cat_to_nan``, default ``True``): at prediction,
a categorical value that no training row of this model had becomes NaN. AutoGluon's preprocessing
turns training levels seen once into NaN but passes the same values, and levels never seen, to the
test rows as their own category, which miter would treat as OTHER (absent at every split). With
the default both kinds follow the side miter learned for NaN, i.e. from the levels seen once
(Good-Turing: unseen levels behave like rare ones). The early-stopping validation rows get the
same mapping, so the best round is chosen under the mapping its predictions use (audit 2026-12-07
M6; this changes the round count only on folds whose validation rows hold such values). Training
rows and the trees grown are unchanged; ``False`` gives the previous models and predictions. Evidence: BeyondArena Lite, 28 tasks with
such test rows x 3 outer splits, median -0.000%, mean -0.21%, worst +0.07%, no task worse beyond
the noise band (notes: M1B_PREREG confirm, 2026-12-07).
"""

from __future__ import annotations

import os
import warnings
from typing import Any

import numpy as np
from autogluon.common.features.types import R_CATEGORY, R_FLOAT, R_INT, R_OBJECT
from autogluon.core.constants import BINARY, MULTICLASS, REGRESSION
from autogluon.core.models import AbstractModel

from miter.booster import _v4_unit_prior
from miter.tuning_space import generate_configs_miter_v14, named_configs_miter_v14

__all__ = [
    "MiterModel",
    "config_generator",
    "config_generator_v14",
    "generate_configs_miter",
    "generate_configs_miter_v12",
    "generate_configs_miter_v14",
    "named_configs_miter_v14",
]

def _seen_levels(X: Any) -> dict[str, Any]:
    """The values each categorical column takes in the training rows."""
    import pandas as pd

    return {c: pd.Index(X[c].dropna().unique().tolist()) for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)}


def _unseen_to_nan(X: Any, seen: dict[str, Any]) -> Any:
    """X with every categorical value absent from ``seen`` set to NaN (a copy only when needed)."""
    copied = False
    for c, levels in seen.items():
        if c not in X.columns:
            continue
        col = X[c]
        mask = col.notna().to_numpy() & ~col.isin(levels).to_numpy()
        if mask.any():
            if not copied:
                X = X.copy()
                copied = True
            X[c] = col.where(~mask)
    return X


_DEFAULTS: dict[str, Any] = {
    "n_estimators": 10000,
    "learning_rate": 0.05,
    "early_stopping_rounds": "adaptive",  # AutoGluon's patience for its GBDTs
    "k_proj": 0,
    "unseen_cat_to_nan": True,  # wrapper-only: categorical values unseen in training predict as NaN
}

# Hyperparameters forwarded to the estimator when present in a config (others are rejected).
_FORWARDED = (
    "n_estimators",
    "learning_rate",
    "num_leaves",
    "max_depth",
    "grow_policy",
    "min_data_in_leaf",
    "min_sum_hessian_in_leaf",
    "lambda_l2",
    "min_gain_to_split",
    "max_bin",
    "max_cat_to_onehot",
    "min_data_per_group",
    "max_categories",
    "cat_smooth",
    "cat_l2",
    "max_cat_threshold",
    "m_mult",
    "k_proj",
    "feature_fraction",
    "bagging_fraction",
    "extra_trees",
    "oblique_sample_rows",
    "efb",
    "quantizer",
    "multiclass_trees",
    "honest_min_depth",
    "max_ctr_complexity",
    "ctr_prior_weight",
    "ctr_n_permutations",
    "ctr_max_borders",
    "ctr_min_cardinality",
    "ctr_model_size_reg",
    "ctr_max_combo_partners",
    "ctr_combo_min_rows",
    "early_stopping_rate",
    "early_stopping_offset",
)


class MiterModel(AbstractModel):  # type: ignore[misc]
    ag_key = "MITER"
    ag_name = "Miter"

    def _set_default_params(self) -> None:
        for key, value in _DEFAULTS.items():
            self._set_default_param_value(key, value)

    @classmethod
    def supported_problem_types(cls) -> list[str]:
        return [REGRESSION, BINARY, MULTICLASS]

    def _get_default_auxiliary_params(self) -> dict[str, Any]:
        params: dict[str, Any] = super()._get_default_auxiliary_params()
        params.update(
            {
                "valid_raw_types": [R_INT, R_FLOAT, R_CATEGORY, R_OBJECT],
                "ignored_type_group_special": [],
            }
        )
        return params

    @staticmethod
    def _prep(X: Any) -> Any:
        import pandas as pd

        obj = [
            c
            for c in X.columns
            if not isinstance(X[c].dtype, pd.CategoricalDtype)
            and (pd.api.types.is_object_dtype(X[c].dtype) or pd.api.types.is_string_dtype(X[c].dtype))
        ]
        if obj:
            X = X.copy()
            for c in obj:
                X[c] = X[c].astype("category")
        return X

    @staticmethod
    def _early_stopping(value: Any, n_train: int) -> dict[str, Any]:
        """miter's early-stopping arguments for an int (fixed patience) or "adaptive" (AutoGluon's)."""
        if value != "adaptive":
            return {"early_stopping_rounds": value}
        from autogluon.core.models._utils import get_early_stopping_rounds
        from autogluon.core.utils.early_stopping import AdaptiveES

        es_cls, kw = get_early_stopping_rounds(num_rows_train=n_train, strategy="adaptive")
        es = es_cls(**kw)
        if not isinstance(es, AdaptiveES) or es.max_patience is not None:
            raise ValueError(f"unexpected AutoGluon early-stopping strategy: {es_cls.__name__} {kw}")
        return {
            "early_stopping_rounds": int(es.min_patience or 0),
            "early_stopping_rate": float(es.adaptive_rate),
            "early_stopping_offset": int(es.adaptive_offset),
        }

    def _estimator(
        self, params: dict[str, Any], *, has_val: bool, time_limit: float | None, n_jobs: int, n_train: int
    ) -> Any:
        from miter import MiterClassifier, MiterRegressor

        unknown = sorted(set(params) - set(_FORWARDED) - {"early_stopping_rounds"})
        if unknown:
            raise ValueError(f"Unknown miter hyperparameters: {unknown}")
        kwargs = {k: params[k] for k in _FORWARDED if k in params}
        cls = MiterRegressor if self.problem_type == REGRESSION else MiterClassifier
        est = cls(
            **kwargs,
            **(self._early_stopping(params.get("early_stopping_rounds"), n_train) if has_val
               else {"early_stopping_rounds": None}),
            # miter rejects a negative time_limit; AutoGluon's (rare) negative remaining time keeps
            # its old meaning here, no limit (0).
            time_limit=None if time_limit is None else max(float(time_limit), 0.0),
            n_jobs=n_jobs,
            random_state=int(self.random_seed or 0),
        )
        # AutoGluon keeps every bagged child in memory and predicts each one a few times (OOF,
        # then the test set): do not hold a built lignum predictor per child between calls.
        est._cache_predictor = False
        return est

    def _fit(
        self,
        X: Any,
        y: Any,
        X_val: Any = None,
        y_val: Any = None,
        time_limit: float | None = None,
        num_cpus: int = 1,
        sample_weight: Any = None,
        sample_weight_val: Any = None,
        **kwargs: Any,
    ) -> None:
        del kwargs
        # BOOST B5: AutoGluon's validation weights reach the early stopping (eval_sample_weight).
        w_val = None if sample_weight_val is None else np.asarray(sample_weight_val, dtype=np.float64)
        params = dict(self._get_model_params())
        if "lambda_l2" in params and _v4_unit_prior() and params.get("grow_policy", "symmetric") == "symmetric":
            # V4 is defined at lambda_l2 = 1 (owner 2026-12-16): a tuned value is not used under it.
            warnings.warn(
                f"miter: lambda_l2={params['lambda_l2']!r} is ignored under the V4 engine "
                "(MITER_EXP_BRD=units), which is defined at lambda_l2 = 1",
                UserWarning,
                stacklevel=2,
            )
            params.pop("lambda_l2")
        unseen_cat_to_nan = params.pop("unseen_cat_to_nan", True)
        if not isinstance(unseen_cat_to_nan, bool):
            raise ValueError(f"unseen_cat_to_nan={unseen_cat_to_nan!r}: expected True or False")
        X = self._prep(self.preprocess(X, is_train=True))
        self._seen_levels: dict[str, Any] | None = _seen_levels(X) if unseen_cat_to_nan else None
        has_val = X_val is not None
        if self.problem_type == MULTICLASS:
            y_arr = np.asarray(y, dtype=np.int64)
            # MiterClassifier drops rows of weight 0 before training, and with them a class seen
            # only in such rows: the classes of the model are those with positive weight.
            if sample_weight is not None:
                present = np.unique(y_arr[np.asarray(sample_weight, dtype=np.float64) > 0.0])
            else:
                present = np.unique(y_arr)
            n_total_classes = int(getattr(self, "num_classes", None) or (int(np.max(y_arr)) + 1))
            self.model = self._estimator(params, has_val=has_val, time_limit=time_limit, n_jobs=int(num_cpus), n_train=len(X))
            fit_kwargs: dict[str, Any] = {}
            if sample_weight is not None:
                fit_kwargs["sample_weight"] = sample_weight
            if has_val:
                Xv = self._prep_val(X_val)
                yv = np.asarray(y_val, dtype=np.int64)
                mask = np.isin(yv, present)
                if np.all(mask):
                    fit_kwargs["eval_set"] = [(Xv, yv)]
                    if w_val is not None:
                        fit_kwargs["eval_sample_weight"] = [w_val]
                elif np.any(mask):
                    Xv_sub = Xv.iloc[mask] if hasattr(Xv, "iloc") else Xv[mask]
                    fit_kwargs["eval_set"] = [(Xv_sub, yv[mask])]
                    if w_val is not None:
                        fit_kwargs["eval_sample_weight"] = [w_val[mask]]
                else:
                    warnings.warn(
                        "miter: no validation row belongs to a class of the training data; training "
                        f"without early stopping (up to n_estimators={self.model.n_estimators} rounds "
                        "or the time limit)",
                        UserWarning,
                        stacklevel=2,
                    )
                    self.model.set_params(early_stopping_rounds=None)
            self.model.fit(X, y_arr, **fit_kwargs)
            # Columns of predict_proba: the classes of the fitted model.
            classes = np.asarray(self.model.classes_, dtype=np.int64)
            if np.array_equal(classes, np.arange(n_total_classes)):
                self._present_classes: Any = None
            else:
                self._present_classes = classes
            self.params_trained["n_estimators"] = int(self.model.best_iteration_)
            self._predict_with_all_cores()
            return
        self.model = self._estimator(params, has_val=has_val, time_limit=time_limit, n_jobs=int(num_cpus), n_train=len(X))
        fit_kwargs = {}
        if sample_weight is not None:
            fit_kwargs["sample_weight"] = sample_weight
        if has_val:
            fit_kwargs["eval_set"] = [(self._prep_val(X_val), np.asarray(y_val, dtype=np.float64))]
            if w_val is not None:
                fit_kwargs["eval_sample_weight"] = [w_val]
        self.model.fit(X, np.asarray(y, dtype=np.float64), **fit_kwargs)
        self.params_trained["n_estimators"] = int(self.model.best_iteration_)
        self._predict_with_all_cores()

    def _predict_with_all_cores(self) -> None:
        """Fit used AutoGluon's num_cpus; predict with all cores, as AutoGluon predicts its other
        GBDTs (LightGBM, XGBoost, CatBoost). Predictions do not depend on the thread count, and
        the model file keeps the fit's n_jobs."""
        self.model.set_params(n_jobs=-1)

    def _prep_val(self, X_val: Any) -> Any:
        """The early-stopping rows, prepared as prediction rows are (unseen values to NaN)."""
        Xv = self._prep(self.preprocess(X_val))
        seen = getattr(self, "_seen_levels", None)
        return Xv if seen is None else _unseen_to_nan(Xv, seen)

    def _predict_proba(self, X: Any, **kwargs: Any) -> Any:
        X = self._prep(self.preprocess(X, **kwargs))
        seen = getattr(self, "_seen_levels", None)
        if seen is not None:
            X = _unseen_to_nan(X, seen)
        if self.problem_type == MULTICLASS:
            proba = self.model.predict_proba(X)
            present = getattr(self, "_present_classes", None)
            if present is None:
                return proba
            n_total = int(getattr(self, "num_classes", len(self.model.classes_)))
            full = np.zeros((len(X), n_total), dtype=np.float64)
            full[:, present] = proba
            return full
        if self.problem_type == REGRESSION:
            return self.model.predict(X)
        return self.model.predict_proba(X)[:, 1]  # AutoGluon expects P(class 1) for binary

    # AutoGluon >= 1.5 reads this; older versions call _get_default_resources below.
    default_resources_physical_cores_only = True

    def _get_default_resources(self) -> tuple[int, int]:
        # As AutoGluon's LightGBM, CatBoost and XGBoost models: all physical cores, no GPU. It is
        # the default when nothing else is set (for example sequential fold fitting); folds fitted
        # in parallel get their share of the cores from AutoGluon. It was 1, so miter fitted
        # single-threaded where the other GBDTs used every core. Models do not depend on it.
        return _physical_cpu_count(), 0

    def get_minimum_resources(self, is_gpu_available: bool = False) -> dict[str, int]:
        return {"num_cpus": 1, "num_gpus": 0}

    def _more_tags(self) -> dict[str, Any]:
        return {"valid_oof": True, "can_refit_full": True}


def _physical_cpu_count() -> int:
    """Physical CPU cores, as AutoGluon counts them for its GBDTs (at least 1)."""
    try:
        from autogluon.common.utils.resource_utils import ResourceManager
    except ImportError:
        return max(1, os.cpu_count() or 1)
    try:
        n = ResourceManager.get_cpu_count(only_physical_cores=True)
    except TypeError:  # older AutoGluon: no only_physical_cores argument
        n = ResourceManager.get_cpu_count_psutil(logical=False)  # None if psutil cannot tell
    return max(1, int(n or os.cpu_count() or 1))


def generate_configs_miter(num_random_configs: int = 200, seed: int = 1234) -> list[dict[str, Any]]:
    """Random configurations in the style of TabArena's LightGBM / CatBoost search spaces.

    The first configuration TabArena evaluates is the default (``manual_configs=[{}]``); these are
    the additional random ones for "tuned" and "tuned + ensembled" results.
    """
    from ConfigSpace import (
        Categorical,
        ConfigurationSpace,
        EqualsCondition,
        Float,
        Integer,
    )

    gp = Categorical("grow_policy", ["leafwise", "symmetric"])
    nl = Integer("num_leaves", (4, 128), log=True)
    md = Integer("max_depth", (4, 8))
    space = ConfigurationSpace(
        space=[
            Float("learning_rate", (1e-2, 1e-1), log=True),
            gp,
            nl,
            md,
            Integer("min_data_in_leaf", (1, 64), log=True),
            Float("lambda_l2", (1e-3, 10.0), log=True),
            Categorical("m_mult", [1, 2, 4]),
            Float("feature_fraction", (0.5, 1.0)),
            Categorical("extra_trees", [False, True]),
            Integer("min_data_per_group", (2, 100), log=True),
            Float("cat_l2", (5e-3, 10.0), log=True),
            Float("cat_smooth", (1e-3, 100.0), log=True),
            Integer("max_cat_to_onehot", (4, 64), log=True),
        ],
        seed=seed,
    )
    space.add([EqualsCondition(nl, gp, "leafwise"), EqualsCondition(md, gp, "symmetric")])
    configs = space.sample_configuration(num_random_configs)
    if num_random_configs == 1:
        configs = [configs]
    out = []
    for config in configs:
        out.append({k: v.item() if isinstance(v, np.generic) else v for k, v in dict(config).items() if v is not None})
    return out


def generate_configs_miter_v12(num_random_configs: int = 19, seed: int = 1234) -> list[dict[str, Any]]:
    """v1.2 search space adding ``quantizer`` and native C++ online ordered CTRs."""
    from ConfigSpace import (
        Categorical,
        ConfigurationSpace,
        EqualsCondition,
        Float,
        Integer,
    )

    gp = Categorical("grow_policy", ["leafwise", "symmetric"])
    nl = Integer("num_leaves", (4, 128), log=True)
    md = Integer("max_depth", (4, 8))
    mcc = Categorical("max_ctr_complexity", [0, -1])
    ctr_p = Categorical("ctr_n_permutations", [1, 4])
    ctr_pw = Float("ctr_prior_weight", (0.5, 5.0), log=True)
    ctr_reg = Float("ctr_model_size_reg", (0.1, 2.0), log=True)
    space = ConfigurationSpace(
        space=[
            Float("learning_rate", (1e-2, 1e-1), log=True),
            gp,
            nl,
            md,
            Integer("min_data_in_leaf", (1, 64), log=True),
            Float("lambda_l2", (1e-3, 10.0), log=True),
            Categorical("m_mult", [1, 2, 4]),
            Float("feature_fraction", (0.5, 1.0)),
            Categorical("extra_trees", [False, True]),
            Categorical("quantizer", ["linear", "auto", "quantile"]),
            mcc,
            ctr_p,
            ctr_pw,
            ctr_reg,
            Integer("min_data_per_group", (2, 100), log=True),
            Float("cat_l2", (5e-3, 10.0), log=True),
            Float("cat_smooth", (1e-3, 100.0), log=True),
            Integer("max_cat_to_onehot", (4, 64), log=True),
        ],
        seed=seed,
    )
    space.add(
        [
            EqualsCondition(nl, gp, "leafwise"),
            EqualsCondition(md, gp, "symmetric"),
            EqualsCondition(mcc, gp, "symmetric"),
            EqualsCondition(ctr_p, mcc, -1),
            EqualsCondition(ctr_pw, mcc, -1),
            EqualsCondition(ctr_reg, mcc, -1),
        ]
    )
    configs = space.sample_configuration(num_random_configs)
    if num_random_configs == 1:
        configs = [configs]
    out: list[dict[str, Any]] = []
    for config in configs:
        d = {k: v.item() if isinstance(v, np.generic) else v for k, v in dict(config).items() if v is not None}
        if d.get("max_ctr_complexity") == -1:
            d["max_ctr_complexity"] = "auto"
        out.append(d)
    return out


def config_generator(num_random_configs: int = 200) -> Any:
    """TabArena config generator: the default configuration plus ``num_random_configs`` random ones."""
    from tabarena.utils.config_utils import CustomAGConfigGenerator

    return CustomAGConfigGenerator(
        model_cls=MiterModel,
        search_space_func=lambda num_random_configs=num_random_configs: generate_configs_miter(num_random_configs),
        manual_configs=[{}],
    )


def config_generator_v14(num_random_configs: int = 200) -> Any:
    """TabArena config generator for space v14: the default configuration plus
    ``num_random_configs`` random ones (``miter.tuning_space``; 1/5 leaf-wise)."""
    from tabarena.utils.config_utils import CustomAGConfigGenerator

    return CustomAGConfigGenerator(
        model_cls=MiterModel,
        search_space_func=lambda num_random_configs=num_random_configs: generate_configs_miter_v14(num_random_configs),
        manual_configs=[{}],
    )
