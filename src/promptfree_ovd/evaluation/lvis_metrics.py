"""Official LVIS bbox evaluation, including rare/common/frequent AP."""

from __future__ import annotations
import copy


def evaluate_lvis(gt_path: str, predictions: list[dict], max_dets: int = 300) -> dict:
    from lvis import LVIS, LVISResults, LVISEval

    gt = LVIS(gt_path)
    if predictions:
        dt = LVISResults(gt, copy.deepcopy(predictions), max_dets=max_dets)
    else:
        # LVISResults([]) indexes the first item in some official releases.
        dt = LVISResults.__new__(LVISResults)
        dt.__dict__.update(copy.deepcopy(gt.__dict__))
        dt.dataset["annotations"] = []
        dt._create_index()
    # LVIS 0.5.3 uses np.float, removed in NumPy 1.24. Give only its
    # accumulate function a compatibility namespace; do not mutate NumPy.
    import numpy as np
    import types

    class NumpyCompat:
        float = float

        def __getattr__(self, name):
            return getattr(np, name)

    cls = LVISEval
    if "float" not in np.__dict__ and "np" in LVISEval.accumulate.__globals__:
        original = LVISEval.accumulate
        namespace = {**original.__globals__, "np": NumpyCompat()}
        compatible = types.FunctionType(
            original.__code__, namespace, original.__name__, original.__defaults__, original.__closure__
        )

        class CompatibleLVISEval(LVISEval):
            accumulate = compatible

        cls = CompatibleLVISEval
    evaluator = cls(gt, dt, "bbox")
    evaluator.params.max_dets = max_dets
    evaluator.run()
    result = dict(evaluator.get_results())
    if not {"AP", "APr", "APc", "APf"} <= set(result):
        raise RuntimeError("LVIS API did not return required frequency metrics")
    # Normalize all official AP/AR values to fractions, consistent with COCO JSON.
    return {str(k): float(v) for k, v in result.items()}
