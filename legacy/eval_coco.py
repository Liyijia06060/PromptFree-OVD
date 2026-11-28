# -*- coding: utf-8 -*-
"""
eval_coco.py

COCOeval (mAP/AR) + hallucination-aware metrics + structured exports.

Hallucination metrics (paper-style):
  - TP: max IoU with any GT of SAME category >= thr
  - MC: max IoU with any GT (any category) >= thr, but same-category < thr
  - HAL: max IoU with ANY GT < thr
  - HOR = HAL / Pred
  - FPPI = HAL / #Images (GT image count)

Outputs under --out_dir/<name>/:
  report.txt, summary.csv, bins.csv, curve.csv, class.csv, pred_records.jsonl, metrics.json
"""

import os
import io
import sys
import json
import glob
import csv
import argparse
from collections import defaultdict
from typing import Any, Dict, List, Tuple, Optional

import numpy as np

try:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
except Exception:
    COCO = None
    COCOeval = None


# ---------------- I/O helpers ----------------
def _ensure_dir(p: str) -> None:
    if p:
        os.makedirs(p, exist_ok=True)


def _read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _read_json_or_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        head = f.read(1)
        f.seek(0)
        if head == "[":
            data = json.load(f)
            return data if isinstance(data, list) else []
        out: List[Dict[str, Any]] = []
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                x = json.loads(line)
                if isinstance(x, dict):
                    out.append(x)
            except Exception:
                continue
        return out


def _write_text(path: str, s: str) -> None:
    _ensure_dir(os.path.dirname(os.path.abspath(path)))
    with open(path, "w", encoding="utf-8") as f:
        f.write(s)


def _write_csv(path: str, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    _ensure_dir(os.path.dirname(os.path.abspath(path)))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def _write_json(path: str, obj: Any) -> None:
    _ensure_dir(os.path.dirname(os.path.abspath(path)))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _write_jsonl(path: str, records: List[Dict[str, Any]]) -> None:
    _ensure_dir(os.path.dirname(os.path.abspath(path)))
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return float(default)


def _safe_int(x: Any, default: int = -1) -> int:
    try:
        return int(x)
    except Exception:
        return int(default)


# ---------------- geometry ----------------
def _iou_xywh(a: List[float], b: List[float]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax2 = ax + aw
    ay2 = ay + ah
    bx2 = bx + bw
    by2 = by + bh
    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0 else 0.0


def _size_bucket(area: float) -> str:
    if area < 32.0 * 32.0:
        return "s"
    if area < 96.0 * 96.0:
        return "m"
    return "l"


# ---------------- COCOeval ----------------
class _Silent:
    def __enter__(self):
        self._old = sys.stdout
        sys.stdout = io.StringIO()

    def __exit__(self, exc_type, exc, tb):
        sys.stdout = self._old


def _zero_coco_metrics() -> Dict[str, float]:
    keys = ["AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl"]
    return {k: 0.0 for k in keys}


def _run_cocoeval(gt_path: str, preds: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    Robust COCOeval: if preds empty, return zeros (avoid COCO.loadRes([]) crash in some envs).
    """
    if COCO is None or COCOeval is None:
        raise RuntimeError("pycocotools not available.")
    if not preds:
        return _zero_coco_metrics()

    with _Silent():
        coco_gt = COCO(gt_path)
        coco_dt = coco_gt.loadRes(preds)
        coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

    s = coco_eval.stats.tolist()
    keys = ["AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl"]
    return {k: float(v) for k, v in zip(keys, s)}


# ---------------- GT loading ----------------
def _load_gt_img2gts(
    gt_path: str,
    ignore_crowd: int = 1,
) -> Tuple[int, Dict[int, List[Tuple[List[float], int]]], Dict[int, str]]:
    gt = _read_json(gt_path)
    imgs = gt.get("images", [])
    anns = gt.get("annotations", [])
    cats = gt.get("categories", [])

    n_img = len(imgs)
    img2gts: Dict[int, List[Tuple[List[float], int]]] = defaultdict(list)

    for a in anns:
        if int(ignore_crowd) == 1 and int(a.get("iscrowd", 0)) == 1:
            continue
        iid = _safe_int(a.get("image_id", -1), -1)
        cid = _safe_int(a.get("category_id", -1), -1)
        bb = a.get("bbox", None)
        if iid < 0 or cid < 0:
            continue
        if isinstance(bb, list) and len(bb) == 4:
            img2gts[iid].append(([float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])], cid))

    catid2name = {int(c["id"]): str(c["name"]) for c in cats}
    return n_img, img2gts, catid2name


# ---------------- hallu metrics ----------------
_EXTRA_PRED_KEYS = [
    # align provenance
    "align_src", "align_clip_sim",

    # open label / debug
    "label", "size",

    # classic
    "objectness", "p1", "s80", "margin80", "margin_open",
    "open_top1", "open_top2", "open_top1_score", "open_top2_score",
    "neg_score", "neg_delta",

    # new yuan10-style (if present after align)
    "clip_p1", "score_geo",
    "open_top1_logit", "open_top2_logit", "margin_open_logit",
    "neg_max_logit", "neg_margin_logit",
    "coco80_id", "coco80_name", "coco80_pmax", "coco80_margin",
    "gate_score80", "gate_pass80", "gate_pass_open", "gate_pass_neg",
]


def _pick_field_value(p: Dict[str, Any], field: str) -> float:
    """
    Provide robust fallback chain so curve/bins won't be broken by missing fields.
    """
    if field in p:
        return _safe_float(p.get(field, 0.0), 0.0)
    # fallbacks
    if field == "objectness":
        if "objectness" in p:
            return _safe_float(p.get("objectness", 0.0), 0.0)
        if "score_geo" in p:
            return _safe_float(p.get("score_geo", 0.0), 0.0)
        return _safe_float(p.get("score", 0.0), 0.0)
    if field == "score_geo":
        if "score_geo" in p:
            return _safe_float(p.get("score_geo", 0.0), 0.0)
        return _safe_float(p.get("score", 0.0), 0.0)
    if field == "clip_p1":
        if "clip_p1" in p:
            return _safe_float(p.get("clip_p1", 0.0), 0.0)
        if "p1" in p:
            return _safe_float(p.get("p1", 0.0), 0.0)
        return _safe_float(p.get("score", 0.0), 0.0)
    if field == "coco80_pmax":
        if "coco80_pmax" in p:
            return _safe_float(p.get("coco80_pmax", 0.0), 0.0)
        return 0.0
    # default
    return _safe_float(p.get("score", 0.0), 0.0)


def _compute_pred_records(
    preds: List[Dict[str, Any]],
    img2gts: Dict[int, List[Tuple[List[float], int]]],
    catid2name: Dict[int, str],
    n_img: int,
    iou_thr: float,
    curve_field: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[int, Dict[str, int]]]:
    records: List[Dict[str, Any]] = []

    TP = MC = HAL = 0
    pred_s = pred_m = pred_l = 0
    hal_s = hal_m = hal_l = 0

    cat_counts: Dict[int, Dict[str, int]] = defaultdict(lambda: {"pred": 0, "tp": 0, "mc": 0, "hal": 0})

    for p in preds:
        try:
            iid = int(p["image_id"])
            cid = int(p["category_id"])
            bb = [float(x) for x in p["bbox"]]
            score = float(p.get("score", 0.0))
        except Exception:
            continue

        area = bb[2] * bb[3]
        size = _size_bucket(area)
        if size == "s":
            pred_s += 1
        elif size == "m":
            pred_m += 1
        else:
            pred_l += 1

        gts = img2gts.get(iid, [])
        iou_any = 0.0
        iou_same = 0.0
        for gbb, gcid in gts:
            iou = _iou_xywh(bb, gbb)
            if iou > iou_any:
                iou_any = iou
            if gcid == cid and iou > iou_same:
                iou_same = iou

        if iou_same >= iou_thr:
            outcome = "TP"
            TP += 1
            cat_counts[cid]["tp"] += 1
        elif iou_any >= iou_thr:
            outcome = "MC"
            MC += 1
            cat_counts[cid]["mc"] += 1
        else:
            outcome = "HAL"
            HAL += 1
            cat_counts[cid]["hal"] += 1
            if size == "s":
                hal_s += 1
            elif size == "m":
                hal_m += 1
            else:
                hal_l += 1

        cat_counts[cid]["pred"] += 1

        # curve value (ranking axis)
        rank_val = _pick_field_value(p, curve_field)

        rec = {
            "image_id": iid,
            "category_id": cid,
            "category_name": catid2name.get(cid, ""),
            "bbox": bb,
            "score": score,
            "curve_field": curve_field,
            "curve_val": float(rank_val),
            "outcome": outcome,
            "iou_any": float(iou_any),
            "iou_same": float(iou_same),
            "area": float(area),
            "size": size,
        }

        # attach some commonly used debug keys from pred (if present)
        for k in _EXTRA_PRED_KEYS:
            if k in p and k not in rec:
                v = p[k]
                # keep numeric as numeric if possible
                if isinstance(v, (int, float, np.number)):
                    rec[k] = _safe_float(v, 0.0) if not isinstance(v, int) else _safe_int(v, -1)
                else:
                    rec[k] = v

        # robust objectness for analysis convenience
        if "objectness" not in rec:
            rec["objectness"] = _pick_field_value(p, "objectness")

        records.append(rec)

    n_pred = len(records)
    hor = (HAL / n_pred) if n_pred else 0.0
    fppi = (HAL / n_img) if n_img else 0.0
    pred_per_img = (n_pred / n_img) if n_img else 0.0

    # share decomposition (sum = HOR)
    hor_s_share = (hal_s / n_pred) if n_pred else 0.0
    hor_m_share = (hal_m / n_pred) if n_pred else 0.0
    hor_l_share = (hal_l / n_pred) if n_pred else 0.0

    # per-scale rate
    hor_s = (hal_s / pred_s) if pred_s else 0.0
    hor_m = (hal_m / pred_m) if pred_m else 0.0
    hor_l = (hal_l / pred_l) if pred_l else 0.0

    hallu = {
        "n_pred": n_pred,
        "n_img": n_img,
        "pred_per_img": pred_per_img,
        "TP": TP,
        "MC": MC,
        "HAL": HAL,
        "HOR": hor,
        "FPPI": fppi,
        "pred_s": pred_s,
        "pred_m": pred_m,
        "pred_l": pred_l,
        "HALs": hal_s,
        "HALm": hal_m,
        "HALl": hal_l,
        "HORs_share": hor_s_share,
        "HORm_share": hor_m_share,
        "HORl_share": hor_l_share,
        "HORs": hor_s,
        "HORm": hor_m,
        "HORl": hor_l,
        "FPPI_s": (hal_s / n_img) if n_img else 0.0,
        "FPPI_m": (hal_m / n_img) if n_img else 0.0,
        "FPPI_l": (hal_l / n_img) if n_img else 0.0,
    }
    return records, hallu, cat_counts


# ---------------- bins / curve / class ----------------
def _quantile_bins(records: List[Dict[str, Any]], field: str, bins: int, n_img: int) -> List[Dict[str, Any]]:
    vals = [float(r.get(field, 0.0)) for r in records]
    if not vals:
        return []
    qs = np.linspace(0.0, 1.0, bins + 1)
    edges = np.quantile(vals, qs).tolist()
    edges[0] = float(min(vals))
    edges[-1] = float(max(vals))

    out: List[Dict[str, Any]] = []
    for i in range(bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == bins - 1:
            sel = [r for r in records if lo <= float(r.get(field, 0.0)) <= hi]
        else:
            sel = [r for r in records if lo <= float(r.get(field, 0.0)) < hi]

        pred = len(sel)
        hal = sum(1 for r in sel if r.get("outcome") == "HAL")
        out.append({
            "bin": i,
            "lo": lo,
            "hi": hi,
            "pred": int(pred),
            "hal": int(hal),
            "hor": float(hal / pred) if pred else 0.0,
            "pred_per_img": float(pred / n_img) if n_img else 0.0,
            "fppi": float(hal / n_img) if n_img else 0.0,
            "mean_val": float(np.mean([float(r.get(field, 0.0)) for r in sel])) if sel else 0.0,
        })
    return out


def _curve_by_quantiles(records: List[Dict[str, Any]], field: str, n_points: int, n_img: int) -> List[Dict[str, Any]]:
    vals = np.array([float(r.get(field, 0.0)) for r in records], dtype=np.float64)
    if vals.size == 0:
        return []
    qs = np.linspace(1.0, 0.0, n_points)
    thrs = np.quantile(vals, qs).tolist()

    out: List[Dict[str, Any]] = []
    for thr in thrs:
        thr = float(thr)
        sel = [r for r in records if float(r.get(field, 0.0)) >= thr]
        pred = len(sel)
        hal = sum(1 for r in sel if r.get("outcome") == "HAL")
        hal_s = sum(1 for r in sel if r.get("outcome") == "HAL" and r.get("size") == "s")
        hal_m = sum(1 for r in sel if r.get("outcome") == "HAL" and r.get("size") == "m")
        hal_l = sum(1 for r in sel if r.get("outcome") == "HAL" and r.get("size") == "l")

        out.append({
            "thr": thr,
            "pred": int(pred),
            "hal": int(hal),
            "hor": float(hal / pred) if pred else 0.0,
            "pred_per_img": float(pred / n_img) if n_img else 0.0,
            "fppi": float(hal / n_img) if n_img else 0.0,
            "hal_s": int(hal_s),
            "hal_m": int(hal_m),
            "hal_l": int(hal_l),
            "fppi_s": float(hal_s / n_img) if n_img else 0.0,
            "fppi_m": float(hal_m / n_img) if n_img else 0.0,
            "fppi_l": float(hal_l / n_img) if n_img else 0.0,
        })
    return out


def _topk_categories_by_hal(
    cat_counts: Dict[int, Dict[str, int]],
    catid2name: Dict[int, str],
    n_img: int,
    topk: int
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for cid, d in cat_counts.items():
        pred = int(d.get("pred", 0))
        tp = int(d.get("tp", 0))
        mc = int(d.get("mc", 0))
        hal = int(d.get("hal", 0))
        rows.append({
            "category_id": int(cid),
            "category_name": catid2name.get(int(cid), ""),
            "pred": pred,
            "tp": tp,
            "mc": mc,
            "hal": hal,
            "hor": float(hal / pred) if pred else 0.0,
            "fppi": float(hal / n_img) if n_img else 0.0,
        })
    rows.sort(key=lambda r: (-r["hal"], -r["pred"], r["category_id"]))
    return rows[:topk]


# ---------------- main ----------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True, help="aligned COCO det json (or glob)")
    ap.add_argument("--name", default="")
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--iou_thr", type=float, default=0.5)

    ap.add_argument("--eff", default="")
    ap.add_argument("--align_stats", default="")

    ap.add_argument("--bins", type=int, default=10)
    ap.add_argument("--curve_n", type=int, default=21)
    ap.add_argument(
        "--curve_field",
        default="objectness",
        choices=["score", "objectness", "score_geo", "clip_p1", "coco80_pmax", "curve_val"],
        help="ranking axis used by bins/curve. curve_val means use records['curve_val'] (same as curve_field at record time).",
    )

    ap.add_argument("--topk_cat", type=int, default=50)
    ap.add_argument("--dump_pred_records", type=int, default=1)
    ap.add_argument("--ignore_crowd", type=int, default=1)

    args = ap.parse_args()

    gt_path = os.path.abspath(args.gt)
    if not args.out_dir:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        args.out_dir = os.path.abspath(os.path.join(script_dir, "..", "outputs", "eval"))

    pred_pat = args.pred
    pred_files = sorted(glob.glob(pred_pat)) if any(ch in pred_pat for ch in "*?[]") else [pred_pat]
    if not pred_files:
        raise FileNotFoundError(pred_pat)

    n_img, img2gts, catid2name = _load_gt_img2gts(gt_path, ignore_crowd=int(args.ignore_crowd))
    eff = _read_json(args.eff) if args.eff else None
    align_stats = _read_json(args.align_stats) if args.align_stats else None

    for pred_path in pred_files:
        preds = _read_json_or_jsonl(pred_path)
        name = args.name.strip() or os.path.splitext(os.path.basename(pred_path))[0]
        run_dir = os.path.join(args.out_dir, name)
        _ensure_dir(run_dir)

        coco_metrics = _run_cocoeval(gt_path, preds)
        records, hallu, cat_counts = _compute_pred_records(
            preds, img2gts, catid2name, n_img,
            iou_thr=float(args.iou_thr),
            curve_field=str(args.curve_field),
        )

        # choose actual field for bins/curve
        # - if user passes curve_val, use the precomputed field (same semantics)
        field = "curve_val" if args.curve_field == "curve_val" else args.curve_field

        bins_rows = _quantile_bins(records, field=field, bins=int(args.bins), n_img=n_img)
        curve_rows = _curve_by_quantiles(records, field=field, n_points=int(args.curve_n), n_img=n_img)
        class_rows = _topk_categories_by_hal(cat_counts, catid2name, n_img=n_img, topk=int(args.topk_cat))

        summary_row: Dict[str, Any] = {"name": name, "curve_field": str(args.curve_field), "iou_thr": float(args.iou_thr)}
        summary_row.update(coco_metrics)
        summary_row.update(hallu)

        # text report
        report_lines: List[str] = []
        report_lines.append(f"@NAME {name}")
        report_lines.append("@COCO " + json.dumps(coco_metrics, ensure_ascii=False))
        report_lines.append("@HALLU " + json.dumps(hallu, ensure_ascii=False))
        report_lines.append(f"@SETTINGS {json.dumps({'curve_field': args.curve_field, 'bins': args.bins, 'curve_n': args.curve_n, 'ignore_crowd': args.ignore_crowd}, ensure_ascii=False)}")
        if align_stats:
            report_lines.append("@ALIGN " + json.dumps(align_stats, ensure_ascii=False))
        if eff:
            report_lines.append("@EFF " + json.dumps(eff, ensure_ascii=False))

        report_lines.append("")
        report_lines.append("== COCOeval ==")
        for k in ["AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl"]:
            report_lines.append(f"{k}: {coco_metrics.get(k, 0.0):.6f}")

        report_lines.append("")
        report_lines.append(f"== Hallucination metrics (IoU={args.iou_thr:.2f}) ==")
        for k in [
            "n_pred", "pred_per_img", "TP", "MC", "HAL", "HOR", "FPPI",
            "pred_s", "pred_m", "pred_l", "HALs", "HALm", "HALl",
            "HORs", "HORm", "HORl", "HORs_share", "HORm_share", "HORl_share",
            "FPPI_s", "FPPI_m", "FPPI_l"
        ]:
            report_lines.append(f"{k}: {hallu.get(k)}")

        _write_text(os.path.join(run_dir, "report.txt"), "\n".join(report_lines))

        _write_csv(os.path.join(run_dir, "summary.csv"), [summary_row], list(summary_row.keys()))

        _write_csv(
            os.path.join(run_dir, "bins.csv"),
            bins_rows,
            list(bins_rows[0].keys()) if bins_rows else ["bin", "lo", "hi", "pred", "hal", "hor", "pred_per_img", "fppi", "mean_val"]
        )
        _write_csv(
            os.path.join(run_dir, "curve.csv"),
            curve_rows,
            list(curve_rows[0].keys()) if curve_rows else ["thr", "pred", "hal", "hor", "pred_per_img", "fppi", "hal_s", "hal_m", "hal_l", "fppi_s", "fppi_m", "fppi_l"]
        )
        _write_csv(
            os.path.join(run_dir, "class.csv"),
            class_rows,
            list(class_rows[0].keys()) if class_rows else ["category_id", "category_name", "pred", "tp", "mc", "hal", "hor", "fppi"]
        )

        if int(args.dump_pred_records) == 1:
            _write_jsonl(os.path.join(run_dir, "pred_records.jsonl"), records)

        _write_json(os.path.join(run_dir, "metrics.json"), {
            "name": name,
            "gt": gt_path,
            "pred": os.path.abspath(pred_path),
            "settings": {
                "iou_thr": float(args.iou_thr),
                "curve_field": str(args.curve_field),
                "bins": int(args.bins),
                "curve_n": int(args.curve_n),
                "ignore_crowd": int(args.ignore_crowd),
            },
            "coco": coco_metrics,
            "hallu": hallu,
            "eff": eff,
            "align_stats": align_stats,
            "bins": bins_rows,
            "curve": curve_rows,
            "class_top": class_rows,
        })

        print(f"[OK] wrote: {run_dir}")


if __name__ == "__main__":
    main()
