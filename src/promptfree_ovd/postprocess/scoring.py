"""Numerical kernel migrated from yuan10.py; legacy arithmetic and ordering retained."""

from __future__ import annotations
import numpy as np
from .nms import nms_xyxy_np
from promptfree_ovd.gating.coco_prototypes import COCO80_NAMES


def _size_bucket(area_px: float) -> str:
    if area_px < 32.0 * 32.0:
        return "s"
    if area_px < 96.0 * 96.0:
        return "m"
    return "l"


def write_detections(evidence: dict, keep, obj, s_80, boxes_xyxy, idx_sel, vocab_all: list[str], image_id: int, args):
    top1v = evidence["top1v"]
    top1i = evidence["top1i"]
    p1 = evidence["p1"]
    comp = evidence["comp"]
    margin_open_logit = evidence["margin_open_logit"]
    p80 = evidence["p80"]
    margin80 = evidence["margin80"]
    best80_idx = evidence["best80_idx"]
    max_neg = evidence["max_neg"]
    neg_margin_logit = evidence["neg_margin_logit"]
    out_score_thr = float(args.out_score_thr)
    rows_open = []
    for k, (x1, y1, x2, y2) in enumerate(boxes_xyxy[: len(p1)]):
        if not bool(keep[k].item()):
            continue

        # FINAL SCORE: keep consistent with old: score = clip_p1 * objectness
        score_open = float((p1[k].float() * obj[k].float()).item())
        if out_score_thr > 0.0 and score_open < out_score_thr:
            continue

        X = float(max(0.0, x1))
        Y = float(max(0.0, y1))
        Wb = float(max(1.0, x2 - x1))
        Hb = float(max(1.0, y2 - y1))
        bb = [X, Y, Wb, Hb]

        best_local = int(top1i[k].item())
        best_global = int(idx_sel[best_local].item())
        label = str(vocab_all[best_global])
        label_id = int(best_global)

        # debug fields
        area_k = float(Wb * Hb)
        size_k = _size_bucket(area_k)
        coco80_id = int(best80_idx[k].item())
        coco80_name = COCO80_NAMES[coco80_id] if 0 <= coco80_id < len(COCO80_NAMES) else ""
        neg_m = float(neg_margin_logit[k].item()) if neg_margin_logit is not None else None
        max_neg_k = float(max_neg[k].item()) if max_neg is not None else None

        # keep also xyxy for final NMS
        rows_open.append(
            (
                score_open,
                bb,
                [float(x1), float(y1), float(x2), float(y2)],
                {
                    "image_id": int(image_id),
                    "label": label,
                    "label_id": label_id,
                    "bbox": bb,
                    "score": float(score_open),
                    "objectness": float(obj[k].float().item()),
                    "clip_p1": float(p1[k].float().item()),
                    "p1": float(p1[k].float().item()),  # alias for convenience
                    "score_geo": float(np.sqrt(max(0.0, float(obj[k].float().item()) * float(p1[k].float().item())))),
                    "open_top1_logit": float(top1v[k].float().item()),
                    "open_comp_logit": float(comp[k].float().item()),
                    "margin_open_logit": float(margin_open_logit[k].float().item()),
                    "coco80_id": int(coco80_id),
                    "coco80_name": str(coco80_name),
                    "coco80_pmax": float(p80[k].float().item()),
                    "margin80": float(margin80[k].float().item()),
                    "gate_score80": float(s_80[k].float().item()),
                    "neg_max_logit": max_neg_k,
                    "neg_margin_logit": neg_m,
                    "size": str(size_k),
                },
            )
        )

    # sort by score desc
    rows_open.sort(key=lambda z: z[0], reverse=True)

    # final class-agnostic NMS
    if int(args.post_nms) == 1 and len(rows_open) > 1:
        boxes_n = np.array([r[2] for r in rows_open], dtype=np.float32)
        scores_n = np.array([r[0] for r in rows_open], dtype=np.float32)
        keep_idx = nms_xyxy_np(boxes_n, scores_n, float(args.post_nms_iou))
        if keep_idx.size > 0 and keep_idx.size < len(rows_open):
            rows_open = [rows_open[int(i)] for i in keep_idx.tolist()]

    rows_open = rows_open[: max(1, int(args.topdets))]

    return [r[3] for r in rows_open]
