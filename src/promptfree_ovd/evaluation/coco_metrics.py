"""COCO AP uses official pycocotools; all JSON values are fractions."""

from .legacy_metrics import _run_cocoeval


def evaluate_coco(gt_path: str, predictions: list[dict]) -> dict:
    return _run_cocoeval(gt_path, predictions)
