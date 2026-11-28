"""Historical max-overlap diagnostics; not one-to-one AP matching."""

from .legacy_metrics import _compute_pred_records, _load_gt_img2gts


def evaluate_hallucinations(
    predictions: list[dict], gt_path: str, iou_thr: float = 0.5, curve_field: str = "score", ignore_crowd: int = 1
):
    n, img2gt, names = _load_gt_img2gts(gt_path, ignore_crowd)
    return _compute_pred_records(predictions, img2gt, names, n, iou_thr, curve_field)
