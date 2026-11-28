# -*- coding: utf-8 -*-
"""
eval_lvis.py  (NEW)

Evaluate LVIS detection results (bbox) using the LVIS official API,
and compute the same hallucination / risk metrics as eval_coco.py.

Input pred format (LVIS det):
  [{"image_id": int, "category_id": int, "bbox": [x,y,w,h], "score": float}, ...]

Outputs under --out_dir/<name>/ (mirrors eval_coco.py):
  - report.txt
  - summary.csv
  - bins.csv              (quantile bins over --curve_field)
  - curve.csv             (risk-coverage curve over quantile thresholds)
  - class.csv             (top-K categories by HAL)
  - pred_records.jsonl    (optional, if --dump_pred_records=1)
  - metrics.json

Hallucination metrics (same definition as COCO script):
  - TP: max IoU with any GT of SAME category >= thr
  - MC: max IoU with any GT (any category) >= thr, but same-category < thr
  - HAL: max IoU with ANY GT < thr
  - HOR = HAL / Pred
  - FPPI = HAL / #Images (GT image count)
"""

import argparse
import csv
import glob
import json
import os
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import numpy as np


# ---------------- I/O helpers ----------------
def _ensure_dir(p: str) -> None:
    if p:
        os.makedirs(p, exist_ok=True)


def _write_text(path: str, text: str) -> None:
    _ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _write_json(path: str, obj: Any) -> None:
    _ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def _write_csv(path: str, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    _ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def _read_json(path: str) -> Any:
    if not path or (not os.path.isfile(path)):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _read_json_or_jsonl(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    s = raw.lstrip()
    if not s:
        return None
    if s[0] in "[{":
        return json.loads(raw)
    out = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        out.append(json.loads(line))
    return out


def _expand_pred_inputs(items: List[str]) -> List[str]:
    out: List[str] = []
    for it in items:
        if not it:
            continue
        if os.path.isdir(it):
            out += sorted(glob.glob(os.path.join(it, "*.json")))
        else:
            g = glob.glob(it)
            if g:
                out += sorted(g)
            else:
                out.append(it)

    seen = set()
    uniq = []
    for x in out:
        ax = os.path.abspath(x)
        if ax not in seen:
            seen.add(ax)
            uniq.append(ax)
    return uniq


# ---------------- geometry ----------------
def _to_int(x: Any, default: int = -1) -> int:
    try:
        return int(x)
    except Exception:
        return int(default)


def _iou_xywh(a: List[float], b: List[float]) -> float:
    ax, ay, aw, ah = map(float, a)
    bx, by, bw, bh = map(float, b)

    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh

    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter + 1e-9
    return float(inter / union)


def _size_bucket(area: float) -> str:
    # COCO-style buckets for diagnostics
    if area < 32.0 * 32.0:
        return "s"
    if area < 96.0 * 96.0:
        return "m"
    return "l"


def _build_img2gt(gt: Dict[str, Any]) -> Dict[int, List[Tuple[List[float], int]]]:
    img2gts = defaultdict(list)
    for a in gt.get("annotations", []):
        try:
            iid = int(a["image_id"])
            cid = int(a["category_id"])
            bb = a.get("bbox", None)
            if isinstance(bb, (list, tuple)) and len(bb) == 4:
                img2gts[iid].append((list(map(float, bb)), cid))
        except Exception:
            continue
    return img2gts


def _sanitize_preds(preds: Any, gt_img_id_set: set) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    info = {
        "total_in": 0, "kept": 0,
        "dropped_not_in_gt": 0, "bad_format": 0,
        "missing_score": 0, "extra_img_ids_sample": [],
    }
    if not isinstance(preds, list):
        return [], {**info, "bad_format": 1}

    info["total_in"] = len(preds)
    clean: List[Dict[str, Any]] = []
    extra_ids = set()

    for p in preds:
        if not isinstance(p, dict):
            info["bad_format"] += 1
            continue

        iid = _to_int(p.get("image_id", -1), -1)
        if iid not in gt_img_id_set:
            info["dropped_not_in_gt"] += 1
            if iid != -1:
                extra_ids.add(iid)
            continue

        cid = _to_int(p.get("category_id", -1), -1)
        bb = p.get("bbox", None)
        if not (isinstance(bb, (list, tuple)) and len(bb) == 4):
            info["bad_format"] += 1
            continue

        score = p.get("score", None)
        if score is None:
            info["missing_score"] += 1
            score = 0.0

        x, y, w, h = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
        if w <= 0 or h <= 0:
            info["bad_format"] += 1
            continue

        q = dict(p)
        q["image_id"] = iid
        q["category_id"] = cid
        q["bbox"] = [x, y, w, h]
        q["score"] = float(score)
        clean.append(q)

    info["kept"] = len(clean)
    if extra_ids:
        info["extra_img_ids_sample"] = sorted(list(extra_ids))[:10]
    return clean, info


# ---------------- hallucination + records ----------------
def _match_outcome_and_counts(
    preds: List[Dict[str, Any]],
    img2gts: Dict[int, List[Tuple[List[float], int]]],
    n_img: int,
    iou_thr: float,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[int, Dict[str, int]]]:
    """
    Returns:
      hallu dict (same keys as eval_coco.py),
      pred_records list,
      cat_counts: {catid: {pred,tp,mc,hal}}
    """
    n_img = max(1, int(n_img))
    cat_counts: Dict[int, Dict[str, int]] = defaultdict(lambda: {"pred": 0, "tp": 0, "mc": 0, "hal": 0})

    TP = MC = HAL = 0
    pred_s = pred_m = pred_l = 0
    hal_s = hal_m = hal_l = 0

    records: List[Dict[str, Any]] = []

    for p in preds:
        iid = _to_int(p.get("image_id", -1), -1)
        cid = _to_int(p.get("category_id", -1), -1)
        bb = p.get("bbox", None)
        if not (isinstance(bb, (list, tuple)) and len(bb) == 4):
            continue

        sc = float(p.get("score", 0.0))
        area = float(bb[2]) * float(bb[3])
        size = _size_bucket(area)

        if size == "s":
            pred_s += 1
        elif size == "m":
            pred_m += 1
        else:
            pred_l += 1

        gts = img2gts.get(iid, [])
        max_iou_any = 0.0
        max_iou_same = 0.0
        for gt_bb, gt_cid in gts:
            iou = _iou_xywh(bb, gt_bb)
            if iou > max_iou_any:
                max_iou_any = iou
            if gt_cid == cid and iou > max_iou_same:
                max_iou_same = iou

        if max_iou_same >= iou_thr:
            outcome = "TP"
            TP += 1
            cat_counts[cid]["tp"] += 1
        elif max_iou_any >= iou_thr:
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

        rec = {
            "image_id": iid,
            "category_id": cid,
            "score": sc,
            "curve_val": float(p.get("curve_val", sc)),
            "objectness": float(p.get("objectness", sc)),
            "outcome": outcome,
            "size": size,
        }
        records.append(rec)

    n_pred = len(preds)
    pred_per_img = float(n_pred / n_img) if n_img else 0.0
    hor = float(HAL / n_pred) if n_pred else 0.0
    fppi = float(HAL / n_img) if n_img else 0.0

    hal_total = max(1, HAL)
    hor_s_share = float(hal_s / hal_total)
    hor_m_share = float(hal_m / hal_total)
    hor_l_share = float(hal_l / hal_total)

    hor_s = float(hal_s / pred_s) if pred_s else 0.0
    hor_m = float(hal_m / pred_m) if pred_m else 0.0
    hor_l = float(hal_l / pred_l) if pred_l else 0.0

    hallu = {
        "n_pred": int(n_pred),
        "n_img": int(n_img),
        "pred_per_img": float(pred_per_img),

        "TP": int(TP),
        "MC": int(MC),
        "HAL": int(HAL),
        "HOR": float(hor),
        "FPPI": float(fppi),

        "pred_s": int(pred_s),
        "pred_m": int(pred_m),
        "pred_l": int(pred_l),

        "HALs": int(hal_s),
        "HALm": int(hal_m),
        "HALl": int(hal_l),

        "HORs_share": float(hor_s_share),
        "HORm_share": float(hor_m_share),
        "HORl_share": float(hor_l_share),

        "HORs": float(hor_s),
        "HORm": float(hor_m),
        "HORl": float(hor_l),

        "FPPI_s": float(hal_s / n_img) if n_img else 0.0,
        "FPPI_m": float(hal_m / n_img) if n_img else 0.0,
        "FPPI_l": float(hal_l / n_img) if n_img else 0.0,
    }
    return hallu, records, cat_counts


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
    topk: int,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for cid, d in cat_counts.items():
        pred = int(d.get("pred", 0))
        tp = int(d.get("tp", 0))
        mc = int(d.get("mc", 0))
        hal = int(d.get("hal", 0))
        hor = float(hal / pred) if pred else 0.0
        fppi = float(hal / n_img) if n_img else 0.0
        rows.append({
            "category_id": int(cid),
            "category": catid2name.get(int(cid), str(cid)),
            "pred": pred,
            "tp": tp,
            "mc": mc,
            "hal": hal,
            "hor": hor,
            "fppi": fppi,
        })
    rows.sort(key=lambda r: (-int(r.get("hal", 0)), -int(r.get("pred", 0))))
    return rows[: int(topk)]


# ---------------- LVIS official API ----------------
def _import_lvis_api():
    try:
        from lvis import LVIS, LVISEval, LVISResults
        return LVIS, LVISEval, LVISResults
    except Exception:
        try:
            from lvis.lvis import LVIS
            from lvis.eval import LVISEval
            from lvis.results import LVISResults
            return LVIS, LVISEval, LVISResults
        except Exception as e:
            raise RuntimeError(
                "LVIS API not found. Install it first:\n"
                "  pip install lvis\n"
                f"Original import error: {e}"
            )


def _as_percent(v: Any) -> float:
    try:
        x = float(v)
    except Exception:
        return float("nan")
    # LVIS API typically returns [0,1]
    if x <= 1.0000001:
        return x * 100.0
    return x


def _eval_lvis_metrics(gt_path: str, preds: List[Dict[str, Any]], iou_type: str = "bbox") -> Dict[str, float]:
    LVIS, LVISEval, LVISResults = _import_lvis_api()
    lvis_gt = LVIS(gt_path)
    lvis_dt = LVISResults(lvis_gt, preds)
    E = LVISEval(lvis_gt, lvis_dt, iou_type)

    if hasattr(E, "run"):
        E.run()
    else:
        E.evaluate()
        E.accumulate()
        if hasattr(E, "summarize"):
            E.summarize()

    if hasattr(E, "get_results"):
        res = E.get_results()
    else:
        res = {}
    out = {k: _as_percent(v) for k, v in res.items()} if isinstance(res, dict) else {}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True, help="GT LVIS instances json")
    ap.add_argument("--pred", nargs="+", required=True, help="pred json(s) / dir(s) / glob(s), LVIS det format")
    ap.add_argument("--name", required=True, help="run name (folder under out_dir)")
    ap.add_argument("--out_dir", required=True, help="base output dir (like eval_coco.py)")
    ap.add_argument("--iou_thr", type=float, default=0.5, help="IoU threshold for hallucination/TP/MC/HAL")
    ap.add_argument("--iou_type", default="bbox", choices=["bbox", "segm"])

    ap.add_argument("--bins", type=int, default=10)
    ap.add_argument("--curve_n", type=int, default=21)
    ap.add_argument("--curve_field", default="score", help="score/objectness/curve_val")
    ap.add_argument("--topk_cat", type=int, default=50)
    ap.add_argument("--dump_pred_records", type=int, default=0)

    ap.add_argument("--eff", default=None)
    ap.add_argument("--align_stats", default=None)
    ap.add_argument("--pred_open", default=None, help="open_words predictions json/jsonl, for top hallucinated labels")
    ap.add_argument("--topk_hallu", type=int, default=20)
    args = ap.parse_args()

    run_dir = os.path.join(args.out_dir, args.name)
    _ensure_dir(run_dir)

    gt_raw = _read_json(args.gt)
    if not isinstance(gt_raw, dict):
        raise RuntimeError("Failed to read GT json.")
    gt_img_ids = sorted([int(im["id"]) for im in gt_raw.get("images", []) if isinstance(im, dict) and "id" in im])
    gt_img_set = set(gt_img_ids)
    n_img = len(gt_img_ids)
    if n_img == 0:
        n_img = len({int(a["image_id"]) for a in gt_raw.get("annotations", []) if isinstance(a, dict) and "image_id" in a})
    n_img = max(1, int(n_img))

    catid2name = {int(c["id"]): str(c.get("name", c["id"])) for c in gt_raw.get("categories", []) if isinstance(c, dict) and "id" in c}

    img2gts = _build_img2gt(gt_raw)

    pred_files = _expand_pred_inputs(args.pred)
    if not pred_files:
        raise RuntimeError(f"No valid pred json found from --pred {args.pred}")

    preds_all: List[Dict[str, Any]] = []
    sanitize_infos = []
    for fp in pred_files:
        raw = _read_json_or_jsonl(fp)
        preds, info = _sanitize_preds(raw, gt_img_set)
        preds_all.extend(preds)
        sanitize_infos.append({"file": fp, **info})

    lvis_metrics = _eval_lvis_metrics(args.gt, preds_all, iou_type=str(args.iou_type))

    hallu, records, cat_counts = _match_outcome_and_counts(preds_all, img2gts, n_img=n_img, iou_thr=float(args.iou_thr))

    field = "curve_val" if str(args.curve_field) == "curve_val" else str(args.curve_field)
    bins_rows = _quantile_bins(records, field=field, bins=int(args.bins), n_img=n_img)
    curve_rows = _curve_by_quantiles(records, field=field, n_points=int(args.curve_n), n_img=n_img)
    class_rows = _topk_categories_by_hal(cat_counts, catid2name, n_img=n_img, topk=int(args.topk_cat))

    eff = _read_json(args.eff) if args.eff else None
    align_stats = _read_json(args.align_stats) if args.align_stats else None

    top_hallu_labels = None
    if args.pred_open:
        pred_open = _read_json_or_jsonl(args.pred_open)
        if isinstance(pred_open, list) and pred_open:
            from collections import Counter
            c = Counter()
            n_all = 0
            for p in pred_open:
                if not isinstance(p, dict):
                    continue
                iid = _to_int(p.get("image_id", -1), -1)
                bb = p.get("bbox", None)
                if iid < 0 or not (isinstance(bb, (list, tuple)) and len(bb) == 4):
                    continue
                label = str(p.get("label", "")).strip()
                if not label:
                    continue
                gts = img2gts.get(iid, [])
                max_iou_any = 0.0
                for gt_bb, _gt_cid in gts:
                    iou = _iou_xywh(bb, gt_bb)
                    if iou > max_iou_any:
                        max_iou_any = iou
                    if max_iou_any >= float(args.iou_thr):
                        break
                if max_iou_any < float(args.iou_thr):
                    c[label] += 1
                n_all += 1
            top = c.most_common(int(args.topk_hallu))
            top_hallu_labels = {
                "n_pred_open": int(n_all),
                "n_hallu_open": int(sum(c.values())),
                "top_hallu_labels": [{"label": k, "count": int(v)} for k, v in top],
            }

    summary_row: Dict[str, Any] = {"name": args.name, "curve_field": str(args.curve_field), "iou_thr": float(args.iou_thr)}
    summary_row.update(lvis_metrics)
    summary_row.update(hallu)

    lines: List[str] = []
    lines.append(f"@NAME {args.name}")
    lines.append(f"@GT   {os.path.abspath(args.gt)}")
    lines.append(f"@PRED {', '.join(pred_files)}")
    lines.append(f"@LVIS iou_type={args.iou_type}")
    lines.append(f"@HALLU iou_thr={float(args.iou_thr):.4f}  denom_images={n_img}")
    lines.append("")
    lines.append("== LVIS official metrics ==")
    if lvis_metrics:
        for k in sorted(lvis_metrics.keys()):
            lines.append(f"{k}: {lvis_metrics[k]}")
    else:
        lines.append("(empty; LVIS API returned no metrics dict)")
    lines.append("")
    lines.append("== Hallucination metrics ==")
    for k in [
        "n_pred","n_img","pred_per_img","TP","MC","HAL","HOR","FPPI",
        "pred_s","pred_m","pred_l","HALs","HALm","HALl",
        "HORs","HORm","HORl","HORs_share","HORm_share","HORl_share",
        "FPPI_s","FPPI_m","FPPI_l"
    ]:
        if k in hallu:
            lines.append(f"{k}: {hallu[k]}")
    lines.append("")

    if align_stats is not None:
        lines.append("== Alignment stats ==")
        for k in ["tool","map_mode","n_in","n_out","n_uniq_labels","n_mapped_labels","drop_unmapped","drop_low_sim","sim_thr"]:
            if k in align_stats:
                lines.append(f"{k}: {align_stats.get(k)}")
        lines.append("")

    if eff is not None:
        lines.append("== Efficiency ==")
        for k in ["n_images","n_written","n_kept","proposals_raw","roi_enc","tiny_enc","latency_ms","latency_samples_ms"]:
            if k in eff:
                lines.append(f"{k}: {eff.get(k)}")
        lines.append("")

    if top_hallu_labels is not None:
        lines.append("== Top hallucinated open labels (from pred_open; IoU<anyGT < thr) ==")
        lines.append(f"n_pred_open={top_hallu_labels.get('n_pred_open')}  n_hallu_open={top_hallu_labels.get('n_hallu_open')}")
        for i, it in enumerate(top_hallu_labels.get("top_hallu_labels", [])[:20], 1):
            lines.append(f"{i:02d}. {it.get('label')}  count={it.get('count')}")
        lines.append("")

    if sanitize_infos:
        lines.append("== Sanity / sanitize ==")
        for it in sanitize_infos:
            lines.append(f"{it.get('file')}: kept={it.get('kept')} total_in={it.get('total_in')} dropped_not_in_gt={it.get('dropped_not_in_gt')} bad_format={it.get('bad_format')} missing_score={it.get('missing_score')}")
        lines.append("")

    _write_text(os.path.join(run_dir, "report.txt"), "\n".join(lines))

    _write_csv(os.path.join(run_dir, "summary.csv"), [summary_row], list(summary_row.keys()))
    _write_csv(
        os.path.join(run_dir, "bins.csv"),
        bins_rows,
        list(bins_rows[0].keys()) if bins_rows else ["bin","lo","hi","pred","hal","hor","pred_per_img","fppi","mean_val"],
    )
    _write_csv(
        os.path.join(run_dir, "curve.csv"),
        curve_rows,
        list(curve_rows[0].keys()) if curve_rows else ["thr","pred","hal","hor","pred_per_img","fppi","hal_s","hal_m","hal_l","fppi_s","fppi_m","fppi_l"],
    )
    _write_csv(
        os.path.join(run_dir, "class.csv"),
        class_rows,
        list(class_rows[0].keys()) if class_rows else ["category_id","category","pred","tp","mc","hal","hor","fppi"],
    )

    if int(args.dump_pred_records) == 1:
        pr_path = os.path.join(run_dir, "pred_records.jsonl")
        with open(pr_path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    metrics_json = {
        "name": args.name,
        "gt": os.path.abspath(args.gt),
        "pred_files": pred_files,
        "lvis_metrics": lvis_metrics,
        "hallu": hallu,
        "curve_field": str(args.curve_field),
        "iou_thr": float(args.iou_thr),
        "bins": bins_rows,
        "curve": curve_rows,
        "topk_cat": int(args.topk_cat),
        "top_hallu_labels": top_hallu_labels,
        "align_stats": align_stats,
        "eff": eff,
        "sanitize": sanitize_infos,
    }
    _write_json(os.path.join(run_dir, "metrics.json"), metrics_json)

    print(f"[OK] wrote: {run_dir}")


if __name__ == "__main__":
    main()
