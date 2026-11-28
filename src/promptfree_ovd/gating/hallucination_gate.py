"""Numerical kernel migrated from yuan10.py; legacy arithmetic and ordering retained."""

from __future__ import annotations
import numpy as np
import torch


def apply_gate(
    evidence: dict, boxes_xyxy, obj_scores, yolo_cls, yolo2co80_tensor, args, dev, rE, W_img: int, H_img: int
):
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

    def _is_small(area_px: torch.Tensor, area_ratio: torch.Tensor) -> torch.Tensor:
        if int(args.gsize_enable) != 1:
            return torch.zeros_like(area_px, dtype=torch.bool)
        if args.gsize_mode == "coco":
            thr_px = (32.0 * 32.0) * float(args.gsize_coco_scale)
            return area_px < thr_px
        return area_ratio < float(args.gsize_thr)

    obj = torch.as_tensor(obj_scores[: len(p1)], device=dev, dtype=rE.dtype)

    # box size for size-aware
    w_box = torch.clamp(
        torch.as_tensor(boxes_xyxy[: len(p1), 2] - boxes_xyxy[: len(p1), 0], device=dev, dtype=torch.float32), min=1.0
    )
    h_box = torch.clamp(
        torch.as_tensor(boxes_xyxy[: len(p1), 3] - boxes_xyxy[: len(p1), 1], device=dev, dtype=torch.float32), min=1.0
    )
    area_px = w_box * h_box
    area_ratio = area_px / max(1.0, float(W_img * H_img))
    small_mask = _is_small(area_px, area_ratio)

    # (optional) fused COCO80 score for gating
    w_geo = torch.full_like(area_px, float(args.geo_w), dtype=torch.float32, device=dev)
    if int(args.gsize_enable) == 1 and float(args.geo_small_boost) != 0.0:
        w_geo = torch.where(small_mask, torch.clamp(w_geo + float(args.geo_small_boost), 0.0, 1.0), w_geo)

    def fuse_geo(p, o, w, eps):
        p = torch.clamp(p.float(), float(eps), 1.0)
        o = torch.clamp(o.float(), float(eps), 1.0)
        return torch.exp(w * torch.log(p) + (1.0 - w) * torch.log(o))

    def fuse_harm(p, o, eps):
        p = torch.clamp(p.float(), float(eps), 1.0)
        o = torch.clamp(o.float(), float(eps), 1.0)
        return 2.0 / (1.0 / p + 1.0 / o)

    def fuse_min(p, o):
        return torch.minimum(p.float(), o.float())

    if args.score_mode == "clip":
        s_all = p80.float()
    elif args.score_mode == "obj":
        s_all = obj.float()
    else:
        s_all = fuse_geo(p80, obj, w_geo, float(args.geo_eps))

    if args.small_fuse == "harm":
        s_small = fuse_harm(p80, obj, float(args.geo_eps))
        s_80 = torch.where(small_mask, s_small, s_all)
    elif args.small_fuse == "min":
        s_small = fuse_min(p80, obj)
        s_80 = torch.where(small_mask, s_small, s_all)
    else:
        s_80 = s_all

    # YOLO-CLIP consistency (score-only on s_80)
    if float(args.yolo_cls_weight) > 0.0 and yolo2co80_tensor is not None and len(yolo_cls) >= len(best80_idx):
        alpha = float(args.yolo_cls_weight)
        ycls = torch.from_numpy(yolo_cls[: len(best80_idx)]).to(device=dev, dtype=torch.long)
        valid = (ycls >= 0) & (ycls < yolo2co80_tensor.numel())
        co80_from_yolo = torch.full_like(ycls, -1, device=dev)
        co80_from_yolo[valid] = yolo2co80_tensor[ycls[valid]]
        same = (co80_from_yolo >= 0) & (co80_from_yolo == best80_idx)
        diff = (co80_from_yolo >= 0) & (~same)
        w_align = torch.ones_like(s_80, dtype=torch.float32)
        w_align = torch.where(same, w_align * (1.0 + alpha), w_align)
        w_align = torch.where(diff, w_align * (1.0 - alpha), w_align)
        w_align = torch.clamp(w_align, 0.0, 1.5)
        s_80 = s_80 * w_align.to(s_80.dtype)

    # gate
    if int(args.gate_enable) == 1:
        if args.gate_mode == "open":
            if int(args.gsize_enable) == 1:
                gamma_box = torch.where(
                    small_mask,
                    torch.tensor(float(args.gsize_gamma), device=dev, dtype=top1v.dtype),
                    torch.tensor(float(args.gamma), device=dev, dtype=top1v.dtype),
                )
                delta_small = (
                    float(args.delta_m_s) if float(args.delta_m_s) > 0 else float(args.delta_m + args.gsize_delta)
                )
                delta_box = torch.where(
                    small_mask,
                    torch.tensor(delta_small, device=dev, dtype=top1v.dtype),
                    torch.tensor(float(args.delta_m), device=dev, dtype=top1v.dtype),
                )
                keep = (top1v >= gamma_box) & (margin_open_logit >= delta_box)
            else:
                keep = (top1v >= float(args.gamma)) & (margin_open_logit >= float(args.delta_m))
        else:
            # margin80/hybrid uses s_80 + margin80, with optional small overrides
            gs = float(args.gate_score_thr)
            gm = float(args.gate_margin_thr)
            if int(args.gsize_enable) == 1:
                gs_s = float(args.gate_score_thr_s) if float(args.gate_score_thr_s) > 0 else (gs + 0.01)
                gm_s = float(args.gate_margin_thr_s) if float(args.gate_margin_thr_s) > 0 else (gm + 0.01)
                thr_s = torch.where(small_mask, torch.tensor(gs_s, device=dev), torch.tensor(gs, device=dev))
                mar_s = torch.where(small_mask, torch.tensor(gm_s, device=dev), torch.tensor(gm, device=dev))
                base_keep = s_80 >= thr_s.to(s_80.dtype)
                margin_keep = margin80 >= mar_s.to(margin80.dtype)
            else:
                base_keep = s_80 >= gs
                margin_keep = margin80 >= gm

            if args.gate_mode == "margin80":
                keep = base_keep & margin_keep
            else:
                keep_open = margin_open_logit >= float(args.delta_m)
                keep = base_keep & margin_keep & keep_open
    else:
        keep = torch.ones_like(p80, dtype=torch.bool)

    # negative gate
    if int(args.neg_enable) == 1 and neg_margin_logit is not None:
        keep = keep & (neg_margin_logit >= float(args.neg_delta))

    return keep, obj, s_80
