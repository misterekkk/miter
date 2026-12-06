"""The stage-5 model class (module level, so AutoGluon can pickle it): the miter adapter whose fold
fits and predictions use MITER_FIT_THREADS threads instead of all physical cores (d0ec778). Models do
not depend on the thread count (the adapter's own guarantee); only the timings do."""

from __future__ import annotations

from miter.tabarena import MiterModel
from stage5_common import fit_threads


class MiterV14(MiterModel):
    ag_key = "MITER_V14"
    ag_name = "MiterV14"

    def _get_default_resources(self) -> tuple[int, int]:
        # SequentialLocalFoldFittingStrategy fits every fold with these resources.
        return fit_threads(), 0

    def _predict_with_all_cores(self) -> None:
        self.model.set_params(n_jobs=fit_threads())
