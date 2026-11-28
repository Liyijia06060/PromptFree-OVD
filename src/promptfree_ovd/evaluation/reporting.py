"""Structured benchmark and risk reports with explicit denominator provenance."""

from __future__ import annotations
from pathlib import Path
from .legacy_metrics import (
    _load_gt_img2gts,
    _compute_pred_records,
    _quantile_bins,
    _curve_by_quantiles,
    _topk_categories_by_hal,
    _write_csv,
)
from promptfree_ovd.utils.io import read_json, write_json, read_predictions


def evaluate(run_dir: str | Path, config: dict) -> dict:
    root = Path(run_dir)
    gt = root / "evaluation_gt.json"
    e = config["evaluation"]
    predictions = read_predictions(root / "pred_aligned.json", aligned=True)
    annotations = read_json(gt)
    image_ids = {int(x["id"]) for x in annotations["images"]}
    cat_ids = {int(x["id"]) for x in annotations["categories"]}
    if any(p["image_id"] not in image_ids or p["category_id"] not in cat_ids for p in predictions):
        raise ValueError("Predictions contain IDs outside evaluation scope")
    api = config["dataset_config"]["evaluator"]
    if api == "lvis":
        from .lvis_metrics import evaluate_lvis

        official = evaluate_lvis(str(gt), predictions, e["lvis_max_dets"])
    else:
        from .coco_metrics import evaluate_coco

        official = evaluate_coco(str(gt), predictions)
    n, img2gt, names = _load_gt_img2gts(str(gt), e["ignore_crowd"])
    records, hallu, counts = _compute_pred_records(predictions, img2gt, names, n, e["iou_thr"], e["curve_field"])
    bins = _quantile_bins(records, e["bins_field"], e["bins"], n)
    curve = _curve_by_quantiles(records, e["curve_field"], e["curve_n"], n)
    classes = _topk_categories_by_hal(counts, names, n, e["topk_cat"])
    # Raw-output risk also counts unmapped detections (category -1); localization HAL remains meaningful.
    raw = read_predictions(root / "open_words.json")
    mapped = {(p["image_id"], tuple(p["bbox"]), p["label"]): p["category_id"] for p in predictions}
    raw_with_ids = [{**p, "category_id": mapped.get((p["image_id"], tuple(p["bbox"]), p["label"]), -1)} for p in raw]
    _, raw_hallu, _ = _compute_pred_records(raw_with_ids, img2gt, names, n, e["iou_thr"], e["curve_field"])
    result = {
        "status": "measured_current_run",
        "official_api": api,
        api: official,
        "hallu": hallu,
        "raw_open_hallu": raw_hallu,
        "risk_scope": "hallu is aligned predictions (legacy); raw_open_hallu additionally includes unmapped predictions",
        "units": {"AP": "fraction", "HOR": "fraction", "FPPI": "HAL per evaluated image"},
        "evaluation_images": n,
        "settings": e,
        "bins": bins,
        "curve": curve,
        "class_top": classes,
    }
    write_json(root / "metrics.json", result)
    row = {"id": config["id"], "images": n, **official, **hallu}
    for name, rows in [("summary", [row]), ("bins", bins), ("curve", curve), ("class", classes)]:
        _write_csv(str(root / (name + ".csv")), rows, list(rows[0]) if rows else ["empty"])
    (root / "pred_records.jsonl").write_text(
        "".join(__import__("json").dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8"
    )
    (root / "report.txt").write_text(__import__("json").dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result
